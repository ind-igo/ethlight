//! Unified two-tier finalized backend combining Tier 1 local NVMe ([`NvmeTier`])
//! and Tier 2 S3 pack store ([`PackStore`]) (`docs/origin-spec.md` §5).
//!
//! Read path:
//! 1. Tier 1 local NVMe (`PinnedStore` → `acct_lru` / `cold_stor_lru`) — 0 S3 GETs.
//! 2. Tier 2 S3 `PackStore` — strictly 1.0 paced HTTP Range `GET`, followed by
//!    best-effort Tier 1 NVMe cache population and EWMA miss recording.
//!
//! Write path (`commit_finalized_epoch`):
//! 1. Durable atomic epoch flush to Tier 2 `PackStore` (CAS-fenced on `manifest.json`).
//! 2. Write-through update / invalidation on Tier 1 `NvmeTier` only AFTER S3 commit.

use crate::codec::{ContractMeta, SubtreeKey};
use crate::nvme::{NvmeError, NvmeTier, RebalancePlan};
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
    /// write-through updates and tombstone invalidations to Tier 1 NVMe.
    ///
    /// If S3 CAS fencing fails (`StoreError::PreconditionFailed`) or any S3
    /// error occurs before commit, Tier 1 NVMe is left completely untouched.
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
        //    deleted, unpin first so stale-depth prefixes never collide).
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
                }
            }
        }

        // 3. Invalidate deleted/tombstoned subtrees, then write-through updated subtrees.
        for key in &deleted_subtrees {
            self.nvme.remove_subtree(key);
        }
        for (key, zstd_blob) in &written_subtrees {
            // NVMe is strictly a rebuildable cache; best-effort write-through.
            let _ = self.nvme.put_subtree_zstd(*key, zstd_blob);
        }
        let _ = self.nvme.flush_metadata();

        Ok(report)
    }

    /// Execute a Pareto rebalance plan: demote evicted contracts from NVMe and
    /// promote newly selected contracts by fetching their subtrees from Tier 2 S3.
    pub fn execute_rebalance(&self, plan: &RebalancePlan) -> Result<RebalanceReport, StoreError> {
        let mut report = RebalanceReport::default();

        for &owner in &plan.demote {
            let freed = self.nvme.unpin_contract(owner)?;
            report.demoted.push(owner);
            report.bytes_freed = report.bytes_freed.saturating_add(freed);
        }

        for &owner in &plan.promote {
            let ptrs = self.packs.storage_ptrs_for_contract(&owner);
            let mut entries: Vec<(u32, Vec<u8>)> = Vec::with_capacity(ptrs.len());
            for (key, _ptr) in ptrs {
                if let SubtreeKey::Storage { prefix, .. } = key {
                    if let Some(blob) = self.packs.get_subtree_zstd(&key)? {
                        entries.push((prefix, blob));
                    }
                }
            }
            if !entries.is_empty() {
                let stored = self.nvme.pin_contract(owner, entries)?;
                report.promoted.push(owner);
                report.bytes_pinned = report.bytes_pinned.saturating_add(stored);
            }
        }

        self.nvme.flush_metadata()?;
        Ok(report)
    }
}

impl<S: ObjectStore> FinalizedBackend for TieredBackend<S> {
    fn get_subtree_zstd(&self, key: &SubtreeKey) -> Result<Option<Vec<u8>>, StoreError> {
        // 1. Try Tier 1 local NVMe first (0 S3 GETs on hit).
        match self.nvme.get_subtree_zstd(key) {
            Ok(Some(blob)) => return Ok(Some(blob)),
            Ok(None) => {}
            // Local NVMe is a rebuildable accelerator: treat corrupt local cache
            // entries as a miss and heal from authoritative Tier 2 S3.
            Err(NvmeError::Corrupt(_)) => {
                self.nvme.remove_subtree(key);
            }
            Err(e) => return Err(e.into()),
        }

        // 2. Cold miss -> strictly 1.0 paced Range GET from Tier 2 S3 PackStore.
        let blob_opt = self.packs.get_subtree_zstd(key)?;
        if let Some(ref blob) = blob_opt {
            if let SubtreeKey::Storage { owner, .. } = *key {
                let block = self.current_block.load(Ordering::Relaxed);
                self.nvme.record_storage_miss(owner, block);
            }
            let _ = self.nvme.put_subtree_zstd(*key, blob);
        }
        Ok(blob_opt)
    }

    fn get_immutable(&self, kind: ImmutableKind, hash: &B256) -> Result<Option<Bytes>, StoreError> {
        self.packs.get_immutable(kind, hash)
    }

    fn contract_meta(&self, owner: &B256) -> Option<ContractMeta> {
        self.packs
            .contract_meta(owner)
            .or_else(|| self.nvme.contract_meta(owner))
    }
}
