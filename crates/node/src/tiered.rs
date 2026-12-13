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
use crate::nvme::{NvmeTier, RebalancePlan, MAX_PROMOTE_BYTES};
use crate::packs::{EpochBatch, EpochFlushReport, PackStore};
use crate::store::{FinalizedBackend, FinalizedSnapshot, ImmutableKind, ObjectStore, StoreError};
use alloy_primitives::{Bytes, B256};
use std::borrow::Cow;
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
        let fin_num = batch.finalized_number;

        // 1. Durable S3 commit (authoritative, borrowing `&batch` with zero blob clones).
        let report = self.packs.flush_epoch_ref(&batch)?;
        self.set_current_block(fin_num);

        // 2. Unpin any deleted contracts or pinned contracts whose PackDepth changed.
        for (owner, meta_opt) in &batch.contract_meta_updates {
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

        // Snapshot currently pinned owners once before the epoch loop so unpinned
        // subtrees never acquire the `PinnedStore` lock per entry.
        let pinned_owners = self.nvme.pinned_owners_set();

        // 3. Collect per-owner updates for pinned contracts (including GC relocations)
        //    and write-through non-pinned blobs (keyed by immutable PackPtr -> cannot poison).
        let mut pinned_removals: HashMap<B256, Vec<PackPtr>> = HashMap::new();
        let mut pinned_additions: HashMap<B256, Vec<(PackPtr, Cow<'_, [u8]>)>> = HashMap::new();

        for key in &batch.deleted_subtrees {
            if let SubtreeKey::Storage { owner, .. } = *key {
                if pinned_owners.contains(&owner) {
                    let old_ptr = prev_snap.subtree_ptr(key);
                    if !old_ptr.is_empty() {
                        pinned_removals.entry(owner).or_default().push(old_ptr);
                    }
                }
            }
        }

        // Collapse duplicate keys in `batch.subtrees` so the final blob for each key wins.
        let mut final_written: HashMap<SubtreeKey, &[u8]> =
            HashMap::with_capacity(batch.subtrees.len());
        for (key, blob) in &batch.subtrees {
            final_written.insert(*key, blob.as_slice());
        }

        for (key, zstd_blob) in final_written {
            let new_ptr = report.snapshot.subtree_ptr(&key);
            if new_ptr.is_empty() {
                continue;
            }
            if let SubtreeKey::Storage { owner, .. } = key {
                if pinned_owners.contains(&owner) {
                    let old_ptr = prev_snap.subtree_ptr(&key);
                    if !old_ptr.is_empty() && old_ptr != new_ptr {
                        pinned_removals.entry(owner).or_default().push(old_ptr);
                    }
                    pinned_additions
                        .entry(owner)
                        .or_default()
                        .push((new_ptr, Cow::Borrowed(zstd_blob)));
                    continue;
                }
            }
            let _ = self.nvme.put_by_ptr(&key, new_ptr, zstd_blob);
        }

        // Locally re-key pinned contracts' GC-relocated entries (zero S3 GETs) so
        // superseded `old_ptr`s never leak in `PinnedStore`.
        for &(key, old_ptr, new_ptr) in &report.gc_relocated {
            if let SubtreeKey::Storage { owner, .. } = key {
                if pinned_owners.contains(&owner) {
                    if !old_ptr.is_empty() && old_ptr != new_ptr {
                        pinned_removals.entry(owner).or_default().push(old_ptr);
                    }
                    if !new_ptr.is_empty() {
                        if let Ok(Some(blob)) = self.nvme.get_by_ptr(&key, old_ptr) {
                            pinned_additions
                                .entry(owner)
                                .or_default()
                                .push((new_ptr, Cow::Owned(blob)));
                        }
                    }
                }
            }
        }

        let mut affected_pinned: Vec<B256> =
            pinned_removals.keys().chain(pinned_additions.keys()).copied().collect();
        affected_pinned.sort();
        affected_pinned.dedup();

        for owner in affected_pinned {
            let old_ptrs = pinned_removals.remove(&owner).unwrap_or_default();
            let owned_additions = pinned_additions.remove(&owner).unwrap_or_default();
            let new_entries: Vec<(PackPtr, &[u8])> = owned_additions
                .iter()
                .map(|(ptr, cow)| (*ptr, cow.as_ref()))
                .collect();
            if self
                .nvme
                .update_pinned_contract_ptrs(owner, &old_ptrs, &new_entries)
                .is_err()
            {
                let _ = self.nvme.unpin_contract(owner);
            }
        }

        // 4. Best-effort flush of updated pinned index.
        let _ = self.nvme.flush_pinned();

        Ok(report)
    }

    /// Fetch the blobs of one contract from S3, in parallel once there are enough of them to
    /// matter: one request at a time would hold up the ingest thread for minutes.
    fn fetch_ptrs(
        &self,
        ptrs: &[(SubtreeKey, PackPtr)],
    ) -> Result<Vec<(PackPtr, Vec<u8>)>, StoreError> {
        let workers = (ptrs.len() / 32).clamp(1, 32);
        std::thread::scope(|scope| {
            let jobs: Vec<_> = ptrs
                .chunks(ptrs.len().div_ceil(workers).max(1))
                .map(|part| {
                    scope.spawn(move || {
                        part.iter()
                            .map(|&(_, ptr)| Ok((ptr, self.packs.get_range_by_ptr(ptr)?)))
                            .collect::<Result<Vec<_>, StoreError>>()
                    })
                })
                .collect();
            let mut entries = Vec::with_capacity(ptrs.len());
            for job in jobs {
                entries.extend(job.join().expect("S3 fetch thread panicked")?);
            }
            Ok(entries)
        })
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
            let ptrs = snap.storage_ptrs_for_owner_at_depth(&owner, meta.depth);
            let exact_bytes: u64 = ptrs.iter().map(|(_, p)| p.len as u64).sum();
            if exact_bytes == 0 {
                continue;
            }
            // Pre-check exact total byte footprint against the promotion size limit and the
            // remaining pin budget BEFORE issuing S3 GETs, updating stale `approx_zstd_bytes`
            // if over either.
            if exact_bytes > MAX_PROMOTE_BYTES
                || exact_bytes > self.nvme.remaining_pin_budget_for(owner)
            {
                self.nvme.update_approx_zstd_bytes(owner, exact_bytes);
                continue;
            }

            let entries = self.fetch_ptrs(&ptrs)?;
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

            // Only populate `PinnedStore` when `ptr` is still the live committed pointer
            // for `key`; an in-flight older `ReadView` missing on a superseded `old_ptr`
            // routes strictly to ephemeral `cold_stor_lru` so dead pointers never leak.
            if self.packs.subtree_ptr(key) == ptr {
                let _ = self.nvme.put_by_ptr(key, ptr, &blob);
            } else {
                let _ = self.nvme.put_cold_by_ptr(key, ptr, &blob);
            }
        } else {
            let _ = self.nvme.put_by_ptr(key, ptr, &blob);
        }
        Ok(Some(blob))
    }

    fn get_immutable(
        &self,
        kind: ImmutableKind,
        hash: &B256,
        ptr_opt: Option<PackPtr>,
    ) -> Result<Option<Bytes>, StoreError> {
        match ptr_opt {
            Some(p) if p.is_empty() => Ok(None),
            Some(p) => self.packs.get_immutable_by_ptr(kind, hash, p).map(Some),
            None => self.packs.get_immutable(kind, hash, None),
        }
    }

    fn contract_meta(&self, owner: &B256) -> Option<ContractMeta> {
        self.packs.contract_meta(owner)
    }

    fn s3_stats(&self) -> Option<(u64, u64, u64)> {
        self.packs.s3_stats()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::PackDepth;
    use crate::config::OriginConfig;
    use crate::nvme::gib_to_bytes;
    use crate::store::MemObjectStore;
    use std::sync::atomic::Ordering;
    use tempfile::tempdir;

    fn bytes_to_gib(bytes: u64) -> f64 {
        (bytes as f64) / (1024.0 * 1024.0 * 1024.0)
    }

    fn test_cfg(pin_budget_bytes: u64) -> OriginConfig {
        let mut cfg = OriginConfig::default();
        cfg.packs.zstd_level = 1;
        cfg.packs.checkpoint_every_epochs = 1;
        cfg.packs.gc_min_pack_mib = 0;
        cfg.packs.gc_live_ratio = 0.6;
        cfg.packs.gc_delete_delay_epochs = 1;
        cfg.nvme.pin_budget_gib = bytes_to_gib(pin_budget_bytes);
        cfg.nvme.acct_lru_gib = bytes_to_gib(64 * 1024);
        cfg.nvme.cold_stor_lru_gib = bytes_to_gib(64 * 1024);
        cfg.nvme.pin_promote_min_misses = 4.0;
        cfg
    }

    #[test]
    fn gc_relocation_rekeys_pinned_contract_locally_with_zero_s3_gets() {
        let dir = tempdir().unwrap();
        let mem = Arc::new(MemObjectStore::new());
        let cfg = test_cfg(64 * 1024);
        let packs = Arc::new(PackStore::new_sparse(mem.clone(), cfg.clone()));

        let owner = B256::repeat_byte(0x11);
        let k_keep = SubtreeKey::Storage { owner, depth: PackDepth::D1, prefix: 0 };
        let k_drop1 = SubtreeKey::Account(1);
        let k_drop2 = SubtreeKey::Account(2);

        let blob_keep = vec![0xaa; 512];
        let blob_drop1 = vec![0xbb; 1024];
        let blob_drop2 = vec![0xcc; 1024];

        // Epoch 1: write k_keep (512 B) + k_drop1 (1024 B) + k_drop2 (1024 B) into pack 1.
        let r1 = packs
            .flush_epoch(EpochBatch {
                finalized_number: 10,
                finalized_hash: B256::repeat_byte(0x01),
                subtrees: vec![
                    (k_keep, blob_keep.clone()),
                    (k_drop1, blob_drop1),
                    (k_drop2, blob_drop2),
                ],
                contract_meta_updates: vec![(owner, Some(ContractMeta::new(PackDepth::D1, 10, 512)))],
                ..Default::default()
            })
            .unwrap();
        let old_ptr = r1.snapshot.subtree_ptr(&k_keep);
        assert_eq!(old_ptr.pack_id, 1);

        let nvme = Arc::new(NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap());
        let tiered = TieredBackend::new(nvme.clone(), packs.clone());

        // Pin `owner` at `old_ptr`.
        assert_eq!(nvme.pin_contract_ptrs(owner, vec![(old_ptr, blob_keep.clone())]).unwrap(), 512);
        assert!(nvme.is_pinned(owner));
        assert_eq!(nvme.stats().pinned_bytes, 512);

        // Epoch 2: delete k_drop1 & k_drop2 -> pack 1 live_ratio drops to 512/2560 = 0.2 < 0.6 ->
        // PackStore GC relocates k_keep to pack 2!
        let r2 = tiered
            .commit_finalized_epoch(EpochBatch {
                finalized_number: 20,
                finalized_hash: B256::repeat_byte(0x02),
                deleted_subtrees: vec![k_drop1, k_drop2],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(r2.gc_rewritten_packs, vec![1]);
        assert_eq!(r2.gc_relocated.len(), 1);
        let (reloc_key, reloc_old, reloc_new) = r2.gc_relocated[0];
        assert_eq!(reloc_key, k_keep);
        assert_eq!(reloc_old, old_ptr);
        assert_ne!(reloc_new, old_ptr);
        assert_eq!(r2.snapshot.subtree_ptr(&k_keep), reloc_new);

        // Old ptr was removed from PinnedStore, new ptr was written locally, pinned_bytes did NOT bloat!
        assert_eq!(nvme.stats().pinned_bytes, 512);
        assert_eq!(nvme.get_by_ptr(&k_keep, old_ptr).unwrap(), None);

        // Reading k_keep at `reloc_new` hits PinnedStore with ZERO S3 GETs!
        mem.get_count.store(0, Ordering::SeqCst);
        let got = tiered.get_subtree_zstd(&k_keep, Some(reloc_new)).unwrap();
        assert_eq!(got, Some(blob_keep));
        assert_eq!(mem.get_count.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn stale_read_view_miss_does_not_reinsert_dead_ptr_into_pinned_store() {
        let dir = tempdir().unwrap();
        let mem = Arc::new(MemObjectStore::new());
        let cfg = test_cfg(64 * 1024);
        let packs = Arc::new(PackStore::new_sparse(mem.clone(), cfg.clone()));

        let owner = B256::repeat_byte(0x22);
        let key = SubtreeKey::Storage { owner, depth: PackDepth::D0, prefix: 0 };
        let blob_v1 = vec![0x11; 512];
        let blob_v2 = vec![0x22; 512];

        let r1 = packs
            .flush_epoch(EpochBatch {
                finalized_number: 10,
                subtrees: vec![(key, blob_v1.clone())],
                contract_meta_updates: vec![(owner, Some(ContractMeta::new(PackDepth::D0, 5, 512)))],
                ..Default::default()
            })
            .unwrap();
        let old_ptr = r1.snapshot.subtree_ptr(&key);

        let nvme = Arc::new(NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap());
        let tiered = TieredBackend::new(nvme.clone(), packs.clone());
        assert_eq!(nvme.pin_contract_ptrs(owner, vec![(old_ptr, blob_v1.clone())]).unwrap(), 512);

        // Epoch 2 updates `key` to `new_ptr` (removing `old_ptr` from PinnedStore; pack 1 still in S3).
        let r2 = tiered
            .commit_finalized_epoch(EpochBatch {
                finalized_number: 20,
                subtrees: vec![(key, blob_v2)],
                ..Default::default()
            })
            .unwrap();
        let new_ptr = r2.snapshot.subtree_ptr(&key);
        assert_ne!(old_ptr, new_ptr);
        assert_eq!(nvme.stats().pinned_bytes, 512);

        // In-flight old ReadView misses on superseded `old_ptr` and fetches it from S3.
        let got_old = tiered.get_subtree_zstd(&key, Some(old_ptr)).unwrap();
        assert_eq!(got_old, Some(blob_v1));

        // `PinnedStore` MUST NOT have re-inserted `old_ptr` (stays strictly 512 B);
        // `old_ptr` was routed to ephemeral `cold_stor_lru` instead.
        assert_eq!(nvme.stats().pinned_bytes, 512);
        assert_eq!(nvme.stats().cold_stor_lru_bytes, 512);
    }

    #[test]
    fn execute_rebalance_prechecks_exact_budget_and_updates_stale_approx_bytes() {
        let dir = tempdir().unwrap();
        let mem = Arc::new(MemObjectStore::new());
        let cfg = test_cfg(4096); // 4 KiB budget
        assert_eq!(gib_to_bytes(cfg.nvme.pin_budget_gib), 4096);
        let packs = Arc::new(PackStore::new_sparse(mem.clone(), cfg.clone()));

        let owner = B256::repeat_byte(0x33);
        let k0 = SubtreeKey::Storage { owner, depth: PackDepth::D1, prefix: 0 };
        let k1 = SubtreeKey::Storage { owner, depth: PackDepth::D1, prefix: 1 };

        // Actual storage subtrees sum to 6 KiB (> 4 KiB budget), while metadata claims stale 1 KiB!
        let r1 = packs
            .flush_epoch(EpochBatch {
                finalized_number: 10,
                subtrees: vec![(k0, vec![0xaa; 3072]), (k1, vec![0xbb; 3072])],
                contract_meta_updates: vec![(owner, Some(ContractMeta::new(PackDepth::D1, 10, 1024)))],
                ..Default::default()
            })
            .unwrap();

        let nvme = Arc::new(NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap());
        let tiered = TieredBackend::new(nvme.clone(), packs.clone());

        for _ in 0..10 {
            nvme.record_storage_miss(owner, 1024, 10);
        }
        let plan1 = nvme.plan_rebalance(Some(10));
        assert_eq!(plan1.promote, vec![owner]);

        // `execute_rebalance` pre-checks exact 6 KiB > 4 KiB BEFORE issuing ANY S3 GETs
        // and updates `pin_stats[owner].approx_zstd_bytes = 6144`.
        mem.get_count.store(0, Ordering::SeqCst);
        let rep = tiered.execute_rebalance(&plan1, &r1.snapshot).unwrap();
        assert_eq!(mem.get_count.load(Ordering::SeqCst), 0);
        assert!(rep.promoted.is_empty());
        assert!(!nvme.is_pinned(owner));
        assert_eq!(nvme.pin_stats(&owner).unwrap().approx_zstd_bytes, 6144);

        // Next `plan_rebalance` sees exact 6 KiB > 4 KiB and no longer loops scheduling `owner`,
        // even after further misses report the stale 1 KiB estimate again.
        nvme.record_storage_miss(owner, 1024, 11);
        let plan2 = nvme.plan_rebalance(Some(11));
        assert!(plan2.promote.is_empty());
    }

    #[test]
    fn rebalance_fetches_many_subtrees_in_parallel_and_never_plans_an_oversized_contract() {
        let dir = tempdir().unwrap();
        let mem = Arc::new(MemObjectStore::new());
        let cfg = test_cfg(2 * MAX_PROMOTE_BYTES); // the pin budget alone would allow `huge`
        let packs = Arc::new(PackStore::new_sparse(mem.clone(), cfg.clone()));

        // 200 subtrees: enough for the parallel path (6 workers).
        let owner = B256::repeat_byte(0x44);
        let subtrees: Vec<(SubtreeKey, Vec<u8>)> = (0..200u32)
            .map(|prefix| {
                (SubtreeKey::Storage { owner, depth: PackDepth::D2, prefix }, vec![prefix as u8; 64])
            })
            .collect();
        let r1 = packs
            .flush_epoch(EpochBatch {
                finalized_number: 10,
                subtrees: subtrees.clone(),
                contract_meta_updates: vec![(
                    owner,
                    Some(ContractMeta::new(PackDepth::D2, 200, 200 * 64)),
                )],
                ..Default::default()
            })
            .unwrap();

        let nvme = Arc::new(NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap());
        let tiered = TieredBackend::new(nvme.clone(), packs.clone());
        let huge = B256::repeat_byte(0x55);
        for _ in 0..10 {
            nvme.record_storage_miss(huge, MAX_PROMOTE_BYTES + 1, 10);
        }
        assert!(
            nvme.plan_rebalance(Some(10)).promote.is_empty(),
            "an oversized contract is not planned even as the only candidate"
        );
        for _ in 0..10 {
            nvme.record_storage_miss(owner, 200 * 64, 10);
        }
        let plan = nvme.plan_rebalance(Some(10));
        assert_eq!(plan.promote, vec![owner]);

        mem.get_count.store(0, Ordering::SeqCst);
        let rep = tiered.execute_rebalance(&plan, &r1.snapshot).unwrap();
        assert_eq!(mem.get_count.load(Ordering::SeqCst), 200);
        assert_eq!(rep.promoted, vec![owner]);
        assert_eq!(rep.bytes_pinned, 200 * 64);

        // Every blob landed under its own pointer: reads are served locally, byte for byte.
        mem.get_count.store(0, Ordering::SeqCst);
        for (key, blob) in &subtrees {
            assert_eq!(tiered.get_subtree_zstd(key, None).unwrap().as_ref(), Some(blob));
        }
        assert_eq!(mem.get_count.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn get_immutable_empty_ptr_returns_none_without_falling_through() {
        let dir = tempdir().unwrap();
        let mem = Arc::new(MemObjectStore::new());
        let cfg = test_cfg(16 * 1024);
        let packs = Arc::new(PackStore::new_sparse(mem.clone(), cfg.clone()));

        let code = Bytes::from_static(b"immutable-contract-bytecode");
        let code_hash = alloy_primitives::keccak256(&code);
        packs
            .flush_epoch(EpochBatch {
                finalized_number: 10,
                immutables: vec![(ImmutableKind::Bytecode, code_hash, code.clone())],
                ..Default::default()
            })
            .unwrap();

        let nvme = Arc::new(NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap());
        let tiered = TieredBackend::new(nvme, packs);

        mem.get_count.store(0, Ordering::SeqCst);
        assert_eq!(
            tiered.get_immutable(ImmutableKind::Bytecode, &code_hash, Some(PackPtr::EMPTY)).unwrap(),
            None
        );
        assert_eq!(mem.get_count.load(Ordering::SeqCst), 0);
        assert_eq!(
            tiered.get_immutable(ImmutableKind::Bytecode, &code_hash, None).unwrap(),
            Some(code)
        );
        assert_eq!(mem.get_count.load(Ordering::SeqCst), 1);
    }
}
