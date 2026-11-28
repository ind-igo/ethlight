//! Unified two-tier finalized backend combining Tier 1 local NVMe ([`NvmeTier`])
//! and Tier 2 S3 pack store ([`PackStore`]) (`docs/origin-spec.md` §5).
//!
//! Coherence & self-healing invariants:
//! - Every Tier 1 NVMe entry (both `PinnedStore` and `DiskLru`) is keyed by its
//!   immutable Tier 2 [`PackPtr`] content address, so stale pre-commit /
//!   pre-crash / stale-depth entries can NEVER be served or poison the cache.
//! - Callers holding a pinned [`FinalizedSnapshot`] pass `Some(ptr)` directly,
//!   achieving zero-race lookups even across concurrent epoch flushes and
//!   contract depth splits.
//! - Any local NVMe corruption or I/O fault on read evicts the corrupt `PackPtr`
//!   and self-heals transparently from authoritative Tier 2 S3.

use crate::codec::{ContractMeta, PackPtr, SubtreeKey};
use crate::nvme::{NvmeTier, RebalancePlan};
use crate::packs::{EpochBatch, EpochFlushReport, PackStore};
use crate::store::{FinalizedBackend, FinalizedSnapshot, ImmutableKind, ObjectStore, StoreError};
use alloy_primitives::{Bytes, B256};
use std::collections::HashMap;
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
        let finalized = packs.snapshot().finalized_number;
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

    /// Return the current immutable finalized snapshot from Tier 2 `PackStore`.
    pub fn snapshot(&self) -> Arc<FinalizedSnapshot> {
        self.packs.snapshot()
    }

    /// Update the logical block height used for EWMA miss decay accounting.
    pub fn set_current_block(&self, block: u64) {
        self.current_block.fetch_max(block, Ordering::Relaxed);
    }

    /// Durably commit one finalized epoch to S3 Tier 2 first, then update
    /// `PackPtr`-keyed Tier 1 NVMe caches from `prev_snap` -> `report.snapshot`.
    ///
    /// If S3 CAS fencing fails (`StoreError::PreconditionFailed`) or any S3
    /// error occurs before commit, Tier 1 NVMe is left completely untouched.
    /// If any pinned contract changes depth or fails to update on local NVMe,
    /// it is unpinned cleanly.
    pub fn commit_finalized_epoch(
        &self,
        batch: EpochBatch,
    ) -> Result<EpochFlushReport, StoreError> {
        let prev_snap = self.packs.snapshot();
        let written = batch.subtrees.clone();
        let deleted = batch.deleted_subtrees.clone();
        let meta_updates = batch.contract_meta_updates.clone();
        let fin_num = batch.finalized_number;

        // 1. Durable S3 commit (authoritative).
        let report = self.packs.flush_epoch(batch)?;
        self.set_current_block(fin_num);

        // 2. Unpin any deleted contracts or pinned contracts whose PackDepth changed.
        for (owner, meta_opt) in &meta_updates {
            match meta_opt {
                None => {
                    if self.nvme.is_pinned(*owner) {
                        let _ = self.nvme.unpin_contract(*owner);
                    }
                }
                Some(new_meta) => {
                    let prev_depth = prev_snap.contract_meta(owner).map(|m| m.depth);
                    if prev_depth.is_some_and(|d| d != new_meta.depth)
                        && self.nvme.is_pinned(*owner)
                    {
                        let _ = self.nvme.unpin_contract(*owner);
                    }
                }
            }
        }

        // 3. Collect per-owner updates for pinned contracts and write-through
        //    non-pinned blobs (keyed by immutable PackPtr -> cannot poison).
        let mut pinned_removals: HashMap<B256, Vec<PackPtr>> = HashMap::new();
        let mut pinned_additions: HashMap<B256, Vec<(PackPtr, &[u8])>> = HashMap::new();

        for key in &deleted {
            if let SubtreeKey::Storage { owner, .. } = *key {
                if self.nvme.is_pinned(owner) {
                    let old_ptr = prev_snap.subtree_ptr(key);
                    if !old_ptr.is_empty() {
                        pinned_removals.entry(owner).or_default().push(old_ptr);
                    }
                }
            }
        }

        // Collapse duplicate keys in `written` so the final blob for each key wins.
        let mut final_written: HashMap<SubtreeKey, &[u8]> = HashMap::with_capacity(written.len());
        for (key, blob) in &written {
            final_written.insert(*key, blob.as_slice());
        }

        for (key, zstd_blob) in final_written {
            let new_ptr = report.snapshot.subtree_ptr(&key);
            if new_ptr.is_empty() {
                continue;
            }
            if let SubtreeKey::Storage { owner, .. } = key {
                if self.nvme.is_pinned(owner) {
                    let old_ptr = prev_snap.subtree_ptr(&key);
                    if !old_ptr.is_empty() && old_ptr != new_ptr {
                        pinned_removals.entry(owner).or_default().push(old_ptr);
                    }
                    pinned_additions.entry(owner).or_default().push((new_ptr, zstd_blob));
                    continue;
                }
            }
            let _ = self.nvme.put_by_ptr(&key, new_ptr, zstd_blob);
        }

        let mut affected_pinned: Vec<B256> =
            pinned_removals.keys().chain(pinned_additions.keys()).copied().collect();
        affected_pinned.sort();
        affected_pinned.dedup();

        for owner in affected_pinned {
            let prev_depth = prev_snap.contract_meta(&owner).map(|m| m.depth);
            let new_depth = report.snapshot.contract_meta(&owner).map(|m| m.depth);
            let depth_changed = match (prev_depth, new_depth) {
                (Some(old_d), Some(new_d)) => old_d != new_d,
                (Some(_), None) => true,
                _ => false,
            };
            if depth_changed {
                let _ = self.nvme.unpin_contract(owner);
                continue;
            }
            let old_ptrs = pinned_removals.remove(&owner).unwrap_or_default();
            let new_entries = pinned_additions.remove(&owner).unwrap_or_default();
            if self.nvme.update_pinned_contract_ptrs(owner, &old_ptrs, &new_entries).is_err() {
                let _ = self.nvme.unpin_contract(owner);
            }
        }

        // 4. Best-effort flush of updated pinned index.
        let _ = self.nvme.flush_pinned();

        Ok(report)
    }

    /// Execute a Pareto rebalance plan against an explicit [`FinalizedSnapshot`]:
    /// demote evicted contracts from NVMe and promote newly selected contracts
    /// by fetching their active-depth `PackPtr`s from Tier 2 S3.
    pub fn execute_rebalance(
        &self,
        plan: &RebalancePlan,
        snap: &FinalizedSnapshot,
    ) -> Result<RebalanceReport, StoreError> {
        let mut report = RebalanceReport::default();

        for &owner in &plan.demote {
            let freed = self.nvme.unpin_contract(owner)?;
            report.demoted.push(owner);
            report.bytes_freed = report.bytes_freed.saturating_add(freed);
        }

        for &owner in &plan.promote {
            let Some(meta) = snap.contract_meta(&owner) else {
                continue;
            };
            let mut ptrs: Vec<(u32, PackPtr)> = snap
                .storage
                .iter()
                .filter(|((o, d, _), ptr)| *o == owner && *d == meta.depth && !ptr.is_empty())
                .map(|((_, _, prefix), ptr)| (*prefix, *ptr))
                .collect();
            ptrs.sort_by_key(|(prefix, _)| *prefix);

            let mut entries: Vec<(PackPtr, Vec<u8>)> = Vec::with_capacity(ptrs.len());
            for (_prefix, ptr) in ptrs {
                let blob = self.packs.get_range_by_ptr(ptr)?;
                entries.push((ptr, blob));
            }
            if !entries.is_empty() {
                let stored = self.nvme.pin_contract_ptrs(owner, entries)?;
                if stored > 0 && self.nvme.is_pinned(owner) {
                    report.promoted.push(owner);
                    report.bytes_pinned = report.bytes_pinned.saturating_add(stored);
                }
            }
        }

        self.nvme.flush_pinned()?;
        Ok(report)
    }
}

impl<S: ObjectStore> FinalizedBackend for TieredBackend<S> {
    fn get_subtree_zstd(
        &self,
        key: &SubtreeKey,
        ptr_opt: Option<PackPtr>,
    ) -> Result<Option<Vec<u8>>, StoreError> {
        let ptr = match ptr_opt {
            Some(p) => p,
            None => self.packs.subtree_ptr(key),
        };
        if ptr.is_empty() {
            return Ok(None);
        }

        // 1. Try Tier 1 local NVMe by immutable PackPtr (0 S3 GETs on hit).
        match self.nvme.get_by_ptr(key, ptr) {
            Ok(Some(blob)) => return Ok(Some(blob)),
            Ok(None) => {}
            // Local NVMe is strictly a rebuildable accelerator: evict corrupt entry
            // and heal transparently from authoritative Tier 2 S3.
            Err(_) => {
                self.nvme.remove_ptr(key, ptr);
            }
        }

        // 2. Cold miss -> strictly 1.0 paced Range GET from Tier 2 S3 PackStore.
        let blob = self.packs.get_range_by_ptr(ptr)?;

        if let SubtreeKey::Storage { owner, .. } = *key {
            let approx_zstd_bytes = self
                .packs
                .contract_meta(&owner)
                .map_or(blob.len() as u64, |m| m.approx_zstd_bytes);
            let block = self.current_block.load(Ordering::Relaxed);
            self.nvme.record_storage_miss(owner, approx_zstd_bytes, block);
        }

        // Immutable PackPtr key: populating NVMe can never race with newer commits.
        let _ = self.nvme.put_by_ptr(key, ptr, &blob);
        Ok(Some(blob))
    }

    fn get_immutable(
        &self,
        kind: ImmutableKind,
        hash: &B256,
        ptr_opt: Option<PackPtr>,
    ) -> Result<Option<Bytes>, StoreError> {
        if let Some(p) = ptr_opt {
            if !p.is_empty() {
                return self.packs.get_immutable_by_ptr(kind, hash, p).map(Some);
            }
        }
        self.packs.get_immutable(kind, hash, None)
    }

    fn contract_meta(&self, owner: &B256) -> Option<ContractMeta> {
        self.packs.contract_meta(owner)
    }
}
