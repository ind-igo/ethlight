//! Unified two-tier finalized backend combining Tier 1 local NVMe ([`NvmeTier`])
//! and Tier 2 S3 pack store ([`PackStore`]) (`docs/origin-spec.md` §5).
//!
//! Coherence & self-healing invariants:
//! - Every Tier 1 NVMe entry (both `PinnedStore` and `DiskLru`) is tagged with
//!   its authoritative Tier 2 [`PackPtr`].
//! - Reads compare the cached tag against `packs.subtree_ptr(key)` on every hit,
//!   so stale pre-commit / pre-crash / stale-depth entries can NEVER be served.
//! - Cache fills check that `packs.subtree_ptr(key)` is still equal to the
//!   fetched `PackPtr` before writing back.
//! - Any local NVMe corruption or I/O fault on read self-heals transparently
//!   from authoritative Tier 2 S3.

use crate::codec::{ContractMeta, SubtreeKey};
use crate::nvme::{NvmeTier, RebalancePlan};
use crate::packs::{EpochBatch, EpochFlushReport, PackStore};
use crate::store::{FinalizedBackend, ImmutableKind, ObjectStore, StoreError};
use alloy_primitives::{Bytes, B256};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Summary of executing a Pareto pin [`RebalancePlan`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RebalanceReport {
    pub demoted: Vec<B256>,
    pub promoted: Vec<B256>,
    pub bytes_freed: u64,
    pub bytes_pinned: u64,
}

/// Two-tier [`FinalizedBackend`] wiring Tier 1 [`NvmeTier`] in front of
/// Tier 2 [`PackStore<S>`].
pub struct TieredBackend<S: ObjectStore> {
    nvme: Arc<NvmeTier>,
    packs: Arc<PackStore<S>>,
    current_block: AtomicU64,
}

impl<S: ObjectStore> TieredBackend<S> {
    pub fn new(nvme: Arc<NvmeTier>, packs: Arc<PackStore<S>>) -> Self {
        let finalized = packs.manifest().finalized_number;
        Self {
            nvme,
            packs,
            current_block: AtomicU64::new(finalized),
        }
    }

    pub fn nvme(&self) -> &Arc<NvmeTier> {
        &self.nvme
    }

    pub fn packs(&self) -> &Arc<PackStore<S>> {
        &self.packs
    }

    /// Update the logical block height used for EWMA miss decay accounting.
    pub fn set_current_block(&self, block: u64) {
        self.current_block.fetch_max(block, Ordering::Relaxed);
    }

    /// Durably commit one finalized epoch to S3 Tier 2 first, then apply
    /// `PackPtr`-tagged write-through updates and tombstone invalidations to Tier 1 NVMe.
    ///
    /// If S3 CAS fencing fails (`StoreError::PreconditionFailed`) or any S3
    /// error occurs before commit, Tier 1 NVMe is left completely untouched.
    /// If any NVMe write-through fails after S3 commit, the affected key/contract
    /// is evicted/unpinned so stale data never lingers.
    pub fn commit_finalized_epoch(
        &self,
        batch: EpochBatch,
    ) -> Result<EpochFlushReport, StoreError> {
        let finalized_number = batch.finalized_number;
        let written_subtrees = batch.subtrees.clone();
        let deleted_subtrees = batch.deleted_subtrees.clone();
        let meta_updates = batch.contract_meta_updates.clone();

        // 1. Durable S3 commit (authoritative).
        let report = self.packs.flush_epoch(batch)?;
        self.set_current_block(finalized_number);

        // 2. Sync contract metadata (if a pinned contract changed PackDepth or was
        //    deleted, unpin first so stale-depth entries never collide).
        for (owner, meta_opt) in meta_updates {
            match meta_opt {
                Some(meta) => {
                    let prev_depth = self.nvme.contract_meta(&owner).map(|m| m.depth);
                    if prev_depth.is_some_and(|d| d != meta.depth) && self.nvme.is_pinned(owner) {
                        let _ = self.nvme.unpin_contract(owner);
                    }
                    self.nvme.upsert_contract_meta(
                        owner,
                        meta.depth,
                        meta.approx_leaves,
                        meta.approx_zstd_bytes,
                    );
                }
                None => {
                    if self.nvme.is_pinned(owner) {
                        let _ = self.nvme.unpin_contract(owner);
                    }
                    self.nvme.remove_contract_meta(&owner);
                }
            }
        }

        // 3. Invalidate deleted/tombstoned subtrees, then write-through updated subtrees
        //    tagged with their exact committed `PackPtr`.
        for key in &deleted_subtrees {
            self.nvme.remove_subtree(key);
        }
        for (key, zstd_blob) in &written_subtrees {
            let ptr = self.packs.subtree_ptr(key);
            if ptr.is_empty() {
                self.nvme.remove_subtree(key);
                continue;
            }
            if self.nvme.put_subtree_zstd_tagged(*key, ptr, zstd_blob).is_err() {
                // On any local NVMe write error, remove the stale entry immediately.
                self.nvme.remove_subtree(key);
            }
        }
        let _ = self.nvme.flush_metadata();

        Ok(report)
    }

    /// Execute a Pareto rebalance plan: demote evicted contracts from NVMe and
    /// promote newly selected contracts by fetching their active-depth subtrees
    /// from Tier 2 S3 with exact `PackPtr` tags.
    pub fn execute_rebalance(&self, plan: &RebalancePlan) -> Result<RebalanceReport, StoreError> {
        let mut report = RebalanceReport::default();

        for &owner in &plan.demote {
            let freed = self.nvme.unpin_contract(owner)?;
            report.demoted.push(owner);
            report.bytes_freed = report.bytes_freed.saturating_add(freed);
        }

        for &owner in &plan.promote {
            let Some(meta) = self.packs.contract_meta(&owner) else {
                continue;
            };
            self.nvme.upsert_contract_meta(
                owner,
                meta.depth,
                meta.approx_leaves,
                meta.approx_zstd_bytes,
            );
            let ptrs = self.packs.storage_ptrs_for_contract_at_depth(&owner, meta.depth);
            let mut entries: Vec<(u32, crate::codec::PackPtr, Vec<u8>)> =
                Vec::with_capacity(ptrs.len());
            for (key, _expected_ptr) in ptrs {
                if let SubtreeKey::Storage { prefix, .. } = key {
                    if let Some((fetched_ptr, blob)) = self.packs.get_subtree_zstd_with_ptr(&key)? {
                        entries.push((prefix, fetched_ptr, blob));
                    }
                }
            }
            if !entries.is_empty() {
                let stored = self.nvme.pin_contract_tagged(owner, meta.depth, entries)?;
                if stored > 0 && self.nvme.is_pinned(owner) {
                    report.promoted.push(owner);
                    report.bytes_pinned = report.bytes_pinned.saturating_add(stored);
                }
            }
        }

        self.nvme.flush_metadata()?;
        Ok(report)
    }
}

impl<S: ObjectStore> FinalizedBackend for TieredBackend<S> {
    fn get_subtree_zstd(&self, key: &SubtreeKey) -> Result<Option<Vec<u8>>, StoreError> {
        // 0. Consult authoritative Tier 2 PackPtr first.
        let expected_ptr = self.packs.subtree_ptr(key);
        if expected_ptr.is_empty() {
            return Ok(None);
        }

        // 1. Try Tier 1 local NVMe with exact `PackPtr` + BLAKE3 validation (0 S3 GETs on hit).
        match self.nvme.get_subtree_zstd_checked(key, expected_ptr) {
            Ok(Some(blob)) => return Ok(Some(blob)),
            Ok(None) => {}
            // Local NVMe is strictly a rebuildable accelerator: any corrupt or I/O
            // error evicts the local entry and heals transparently from S3.
            Err(_) => {
                self.nvme.remove_subtree(key);
            }
        }

        // 2. Cold miss -> strictly 1.0 paced Range GET from Tier 2 S3 PackStore.
        let Some((fetched_ptr, blob)) = self.packs.get_subtree_zstd_with_ptr(key)? else {
            return Ok(None);
        };

        if let SubtreeKey::Storage { owner, .. } = *key {
            // Sync authoritative contract size/depth before recording miss so
            // PinPlanner never scores a contract with a placeholder `approx_zstd_bytes = 0`.
            if let Some(meta) = self.packs.contract_meta(&owner) {
                self.nvme.upsert_contract_meta(
                    owner,
                    meta.depth,
                    meta.approx_leaves,
                    meta.approx_zstd_bytes,
                );
            }
            let block = self.current_block.load(Ordering::Relaxed);
            self.nvme.record_storage_miss(owner, block);
        }

        // Only populate Tier 1 NVMe if `fetched_ptr` is still authoritative.
        if self.packs.subtree_ptr(key) == fetched_ptr {
            let _ = self.nvme.put_subtree_zstd_tagged(*key, fetched_ptr, &blob);
        }
        Ok(Some(blob))
    }

    fn get_immutable(&self, kind: ImmutableKind, hash: &B256) -> Result<Option<Bytes>, StoreError> {
        self.packs.get_immutable(kind, hash)
    }

    fn contract_meta(&self, owner: &B256) -> Option<ContractMeta> {
        self.packs.contract_meta(owner)
    }
}
