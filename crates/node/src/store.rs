//! Shared storage traits and versioned [`FinalizedSnapshot`] for `ethlight`.

use crate::codec::{ContractMeta, PackDepth, PackPtr, SubtreeKey, ACCOUNT_SUBTREE_COUNT};
use crate::disk_index::{
    decode_immutable_key, decode_pack_ptr_bytes, decode_storage_key, decode_upper_node,
    decode_upper_path, decode_upper_storage_key, encode_immutable_key, encode_storage_key,
    encode_upper_path, encode_upper_storage_key, upper_account_key, upper_storage_key,
    AccountPtrDisk, DiskIndexBundle, DiskSortedTable, UpperAccountDisk, UpperStorageDisk,
};
use alloy_primitives::{Bytes, B256};
use alloy_trie::Nibbles;
use parking_lot::RwLock;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Page count and entries per page for the lazy COW depth-6 account pointer table
/// (`4096 × 4096 = 16,777,216 = 2^24` entries; 32 KiB outer table, 48 KiB per populated page,
/// up to 201 MiB when fully populated on mainnet).
pub const ACCOUNT_PAGE_COUNT: usize = 4096;
pub const ACCOUNT_PAGE_SIZE: usize = ACCOUNT_SUBTREE_COUNT / ACCOUNT_PAGE_COUNT;

/// Errors returned by an S3-compatible [`ObjectStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreError {
    NotFound(String),
    /// Conditional write (`If-Match` / `If-None-Match`) failed — writer fenced!
    PreconditionFailed(String),
    /// Transient IO/HTTP/timeout error (surfaces as HTTP `503`).
    Backend(String),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::NotFound(k) => write!(f, "object not found: {k}"),
            StoreError::PreconditionFailed(m) => write!(f, "precondition failed: {m}"),
            StoreError::Backend(m) => write!(f, "object store backend error: {m}"),
        }
    }
}

impl std::error::Error for StoreError {}

/// Response from reading an object or byte range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectBytes {
    pub bytes: Vec<u8>,
    pub etag: String,
}

/// Minimal synchronous S3-compatible object store abstraction.
pub trait ObjectStore: Send + Sync {
    fn get_object(&self, key: &str) -> Result<ObjectBytes, StoreError>;
    /// Inclusive start, exclusive end (`offset .. offset + len`).
    fn get_range(&self, key: &str, offset: u64, len: u64) -> Result<Vec<u8>, StoreError>;
    /// Unconditional PUT, returning the new ETag.
    fn put_object(&self, key: &str, body: Vec<u8>) -> Result<String, StoreError>;
    /// Conditional PUT:
    /// - `if_match: None` → `If-None-Match: *` (create only if absent)
    /// - `if_match: Some(etag)` → `If-Match: <etag>` (CAS update)
    fn put_conditional(
        &self,
        key: &str,
        body: Vec<u8>,
        if_match: Option<&str>,
    ) -> Result<String, StoreError>;
    fn delete_object(&self, key: &str) -> Result<(), StoreError>;
    fn head_len(&self, key: &str) -> Result<u64, StoreError>;

    /// Stream an object directly to `dest` on disk without buffering the entire
    /// payload in RAM, returning the ETag.
    fn get_object_to_file(&self, key: &str, dest: &Path) -> Result<String, StoreError> {
        let obj = self.get_object(key)?;
        std::fs::write(dest, &obj.bytes)
            .map_err(|e| StoreError::Backend(format!("write {}: {e}", dest.display())))?;
        Ok(obj.etag)
    }

    /// Stream an unconditional PUT body directly from `src` on disk, returning the ETag.
    fn put_object_from_file(&self, key: &str, src: &Path) -> Result<String, StoreError> {
        let bytes = std::fs::read(src)
            .map_err(|e| StoreError::Backend(format!("read {}: {e}", src.display())))?;
        self.put_object(key, bytes)
    }

    /// Stream a conditional PUT body directly from `src` on disk, returning the ETag.
    fn put_conditional_from_file(
        &self,
        key: &str,
        src: &Path,
        if_match: Option<&str>,
    ) -> Result<String, StoreError> {
        let bytes = std::fs::read(src)
            .map_err(|e| StoreError::Backend(format!("read {}: {e}", src.display())))?;
        self.put_conditional(key, bytes, if_match)
    }

    /// Return `(gets, puts, errors)` telemetry counters for `/healthz`.
    fn stats(&self) -> (u64, u64, u64) {
        (0, 0, 0)
    }
}

/// Thread-safe in-memory [`ObjectStore`] for deterministic tests, kill-tests,
/// and crash-recovery verification.
#[derive(Default)]
pub struct MemObjectStore {
    inner: RwLock<HashMap<String, (Vec<u8>, String)>>,
    seq: AtomicU64,
    pub get_count: AtomicU64,
    pub put_count: AtomicU64,
}

impl MemObjectStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn keys(&self) -> Vec<String> {
        let mut ks: Vec<_> = self.inner.read().keys().cloned().collect();
        ks.sort();
        ks
    }

    fn next_etag(&self) -> String {
        let n = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        format!("\"etag-{n}\"")
    }
}

impl ObjectStore for MemObjectStore {
    fn get_object(&self, key: &str) -> Result<ObjectBytes, StoreError> {
        self.get_count.fetch_add(1, Ordering::Relaxed);
        let guard = self.inner.read();
        let (bytes, etag) = guard.get(key).ok_or_else(|| StoreError::NotFound(key.to_owned()))?;
        Ok(ObjectBytes { bytes: bytes.clone(), etag: etag.clone() })
    }

    fn get_range(&self, key: &str, offset: u64, len: u64) -> Result<Vec<u8>, StoreError> {
        self.get_count.fetch_add(1, Ordering::Relaxed);
        let guard = self.inner.read();
        let (bytes, _) = guard.get(key).ok_or_else(|| StoreError::NotFound(key.to_owned()))?;
        let start = offset as usize;
        let end = start.saturating_add(len as usize);
        if end > bytes.len() {
            return Err(StoreError::Backend(format!(
                "range {start}..{end} out of bounds for {key} (len {})",
                bytes.len()
            )));
        }
        Ok(bytes[start..end].to_vec())
    }

    fn put_object(&self, key: &str, body: Vec<u8>) -> Result<String, StoreError> {
        self.put_count.fetch_add(1, Ordering::Relaxed);
        let etag = self.next_etag();
        self.inner.write().insert(key.to_owned(), (body, etag.clone()));
        Ok(etag)
    }

    fn put_conditional(
        &self,
        key: &str,
        body: Vec<u8>,
        if_match: Option<&str>,
    ) -> Result<String, StoreError> {
        self.put_count.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.inner.write();
        match (if_match, guard.get(key)) {
            (None, Some(_)) => {
                return Err(StoreError::PreconditionFailed(format!("{key} already exists")));
            }
            (Some(expected), Some((_, actual))) if actual != expected => {
                return Err(StoreError::PreconditionFailed(format!(
                    "{key} etag mismatch: expected {expected}, actual {actual}"
                )));
            }
            (Some(expected), None) => {
                return Err(StoreError::PreconditionFailed(format!(
                    "{key} missing (expected etag {expected})"
                )));
            }
            _ => {}
        }
        let etag = self.next_etag();
        guard.insert(key.to_owned(), (body, etag.clone()));
        Ok(etag)
    }

    fn delete_object(&self, key: &str) -> Result<(), StoreError> {
        self.inner.write().remove(key);
        Ok(())
    }

    fn head_len(&self, key: &str) -> Result<u64, StoreError> {
        let guard = self.inner.read();
        let (bytes, _) = guard.get(key).ok_or_else(|| StoreError::NotFound(key.to_owned()))?;
        Ok(bytes.len() as u64)
    }

    fn stats(&self) -> (u64, u64, u64) {
        (
            self.get_count.load(Ordering::Relaxed),
            self.put_count.load(Ordering::Relaxed),
            0,
        )
    }
}

/// Kind of write-once immutable object stored in Tier 2 immutable packs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum ImmutableKind {
    Bytecode = 0,
    Header = 1,
    Bal = 2,
}

/// Lazy copy-on-write depth-6 account pointer table (`4096 × 4096` slots).
///
/// Unpopulated pages stay `None` (so unit tests and testnets use minimal RAM), while
/// populated pages provide O(1) direct array indexing and strictly sorted iteration.
#[derive(Clone)]
pub struct AccountPtrTable {
    pages: Vec<Option<Arc<Vec<PackPtr>>>>,
}

impl Default for AccountPtrTable {
    fn default() -> Self {
        Self::new()
    }
}

impl AccountPtrTable {
    pub fn new() -> Self {
        Self { pages: vec![None; ACCOUNT_PAGE_COUNT] }
    }

    #[inline]
    pub fn get(&self, prefix: u32) -> PackPtr {
        let idx = prefix as usize;
        let page = idx / ACCOUNT_PAGE_SIZE;
        let off = idx % ACCOUNT_PAGE_SIZE;
        self.pages
            .get(page)
            .and_then(|p| p.as_ref())
            .and_then(|p| p.get(off))
            .copied()
            .unwrap_or(PackPtr::EMPTY)
    }

    pub fn set(&mut self, prefix: u32, ptr: PackPtr) {
        let idx = prefix as usize;
        let page = idx / ACCOUNT_PAGE_SIZE;
        let off = idx % ACCOUNT_PAGE_SIZE;
        let Some(slot) = self.pages.get_mut(page) else {
            return;
        };
        match slot {
            None => {
                if !ptr.is_empty() {
                    let mut vec = vec![PackPtr::EMPTY; ACCOUNT_PAGE_SIZE];
                    vec[off] = ptr;
                    *slot = Some(Arc::new(vec));
                }
            }
            Some(arc) => {
                if arc[off] != ptr {
                    let vec = Arc::make_mut(arc);
                    vec[off] = ptr;
                }
            }
        }
    }

    pub fn live_count(&self) -> usize {
        self.pages
            .iter()
            .flatten()
            .map(|p| p.iter().filter(|ptr| !ptr.is_empty()).count())
            .sum()
    }

    /// Iterate live account pointers in strictly ascending `prefix` order.
    pub fn for_each_live(&self, mut f: impl FnMut(u32, PackPtr)) {
        for (pi, page_opt) in self.pages.iter().enumerate() {
            let Some(page) = page_opt else { continue };
            let base = (pi * ACCOUNT_PAGE_SIZE) as u32;
            for (off, &ptr) in page.iter().enumerate() {
                if !ptr.is_empty() {
                    f(base + off as u32, ptr);
                }
            }
        }
    }
}

/// Single immutable, versioned finalized state snapshot pinned inside `ReadView`.
///
/// Cloning is O(1) (`Arc` bump for optional NVMe [`DiskIndexBundle`] + persistent
/// `imbl::HashMap` delta overlays + lazy COW account pages).
/// In-flight readers holding an older `Arc<ReadView>` resolve `PackPtr`s,
/// `ContractMeta` (pack depths), and upper tries strictly from this snapshot,
/// eliminating TOCTOU races during epoch flushes, contract depth splits, and
/// checkpoint compactions.
#[derive(Clone)]
pub struct FinalizedSnapshot {
    pub manifest_seq: u64,
    pub finalized_number: u64,
    pub finalized_hash: B256,
    pub finalized_state_root: B256,
    /// `true` when backed by `PackStore` pointer tables (authoritative: an empty
    /// pointer means absent without hitting NVMe/S3); `false` for mock-backend unit tests.
    pub authoritative_ptrs: bool,
    /// Every account pointer, used only while there is no `disk_index.accounts` table.
    pub accounts: AccountPtrTable,
    /// Delta overlay over `disk_index.accounts`. `None` = tombstone.
    pub accounts_overlay: imbl::HashMap<u32, Option<PackPtr>>,
    /// Optional immutable NVMe disk-backed base pointer tables at the latest compacted checkpoint.
    pub disk_index: Option<Arc<DiskIndexBundle>>,
    /// Small delta overlay over `disk_index.storage` (or full in-RAM map when `disk_index` is `None`).
    /// `Some(ptr)` = live non-empty pointer; `None` = tombstone hiding any disk base entry.
    pub storage_overlay: imbl::HashMap<(B256, PackDepth, u32), Option<PackPtr>>,
    /// Small delta overlay over `disk_index.immutables` (or full in-RAM map when `disk_index` is `None`).
    /// `Some(ptr)` = live non-empty pointer; `None` = tombstone hiding any disk base entry.
    pub immutables_overlay: imbl::HashMap<(ImmutableKind, B256), Option<PackPtr>>,
    /// Structural metadata for split contracts (`depth >= PackDepth::D1`, <1% of contracts).
    /// Unsplit `PackDepth::D0` contracts are derived directly from `(owner, D0, 0)` in `storage`,
    /// eliminating the 22M+ row `meta.idx` table.
    pub split_contracts: imbl::HashMap<B256, ContractMeta>,
    /// Delta overlay over `disk_index.upper_account` (the whole upper account trie when
    /// `disk_index` is `None`). `None` = tombstone hiding any disk base entry.
    pub upper_account: imbl::HashMap<Nibbles, Option<Bytes>>,
    /// Owner-keyed delta overlay over `disk_index.upper_storage`, same convention.
    pub upper_storage: imbl::HashMap<B256, Arc<HashMap<Nibbles, Option<Bytes>>>>,
}

impl FinalizedSnapshot {
    /// Construct an empty authoritative snapshot for a fresh [`crate::packs::PackStore`].
    pub fn empty_authoritative() -> Self {
        Self {
            manifest_seq: 0,
            finalized_number: 0,
            finalized_hash: B256::ZERO,
            finalized_state_root: B256::ZERO,
            authoritative_ptrs: true,
            accounts: AccountPtrTable::new(),
            accounts_overlay: imbl::HashMap::new(),
            disk_index: None,
            storage_overlay: imbl::HashMap::new(),
            immutables_overlay: imbl::HashMap::new(),
            split_contracts: imbl::HashMap::new(),
            upper_account: imbl::HashMap::new(),
            upper_storage: imbl::HashMap::new(),
        }
    }

    /// Construct a lightweight snapshot from upper-trie maps (for unit tests using
    /// mock [`FinalizedBackend`]s without a `PackStore`).
    pub fn from_upper(
        finalized_number: u64,
        finalized_hash: B256,
        finalized_state_root: B256,
        upper_account: HashMap<Nibbles, Bytes>,
        upper_storage_flat: HashMap<(B256, Nibbles), Bytes>,
    ) -> Self {
        let mut ua = imbl::HashMap::new();
        for (p, b) in upper_account {
            ua.insert(p, Some(b));
        }
        let mut by_owner: HashMap<B256, HashMap<Nibbles, Option<Bytes>>> = HashMap::new();
        for ((owner, path), b) in upper_storage_flat {
            by_owner.entry(owner).or_default().insert(path, Some(b));
        }
        let mut us = imbl::HashMap::new();
        for (owner, map) in by_owner {
            us.insert(owner, Arc::new(map));
        }
        Self {
            manifest_seq: 0,
            finalized_number,
            finalized_hash,
            finalized_state_root,
            authoritative_ptrs: false,
            accounts: AccountPtrTable::new(),
            accounts_overlay: imbl::HashMap::new(),
            disk_index: None,
            storage_overlay: imbl::HashMap::new(),
            immutables_overlay: imbl::HashMap::new(),
            split_contracts: imbl::HashMap::new(),
            upper_account: ua,
            upper_storage: us,
        }
    }

    /// Replace the disk-backed base bundle and clear the delta overlays it now contains
    /// (`split_contracts` remains in RAM).
    pub fn install_disk_index(&mut self, bundle: Arc<DiskIndexBundle>) {
        if bundle.accounts.is_some() {
            self.accounts = AccountPtrTable::new();
        }
        self.disk_index = Some(bundle);
        self.accounts_overlay.clear();
        self.storage_overlay.clear();
        self.immutables_overlay.clear();
        self.upper_account.clear();
        self.upper_storage.clear();
    }

    /// Total bytes occupied on local NVMe by the active `DiskIndexBundle` (`idx/`).
    pub fn disk_index_bytes(&self) -> u64 {
        self.disk_index.as_ref().map_or(0, |b| b.total_bytes())
    }

    #[inline]
    fn accounts_disk(&self) -> Option<&AccountPtrDisk> {
        self.disk_index.as_ref().and_then(|b| b.accounts.as_deref())
    }

    pub fn account_ptr(&self, prefix: u32) -> PackPtr {
        let Some(disk) = self.accounts_disk() else {
            return self.accounts.get(prefix);
        };
        if let Some(entry) = self.accounts_overlay.get(&prefix) {
            return entry.unwrap_or(PackPtr::EMPTY);
        }
        match disk.get(&prefix.to_be_bytes()).and_then(|v| v.map(|v| decode_pack_ptr_bytes(&v)).transpose()) {
            Ok(ptr) => ptr.unwrap_or(PackPtr::EMPTY),
            Err(e) => {
                tracing::error!(error = %e, prefix, "NVMe account_ptr lookup failed");
                PackPtr::EMPTY
            }
        }
    }

    pub fn set_account_ptr(&mut self, prefix: u32, ptr: PackPtr) {
        if self.accounts_disk().is_some() {
            self.accounts_overlay.insert(prefix, (!ptr.is_empty()).then_some(ptr));
        } else {
            self.accounts.set(prefix, ptr);
        }
    }

    /// Stream every live account pointer in ascending `prefix` order.
    pub fn for_each_account_ptr(
        &self,
        mut f: impl FnMut(u32, PackPtr) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let Some(disk) = self.accounts_disk() else {
            let mut res = Ok(());
            self.accounts.for_each_live(|prefix, ptr| {
                if res.is_ok() {
                    res = f(prefix, ptr);
                }
            });
            return res;
        };
        let ov = self.accounts_overlay.iter().map(|(p, v)| (p.to_be_bytes(), *v)).collect();
        merge_disk_and_overlay(Some(disk), ov, decode_pack_ptr_bytes, |key, ptr| {
            if ptr.is_empty() { Ok(()) } else { f(u32::from_be_bytes(*key), ptr) }
        })
    }

    /// Exact live account pointer count.
    pub fn account_ptr_count(&self) -> Result<u64, StoreError> {
        match self.accounts_disk() {
            None => Ok(self.accounts.live_count() as u64),
            disk => overlay_adjusted_count(
                disk,
                self.accounts_overlay.iter().map(|(p, v)| (p.to_be_bytes(), *v)),
            ),
        }
    }

    pub fn storage_ptr(&self, owner: B256, depth: PackDepth, prefix: u32) -> PackPtr {
        if let Some(entry) = self.storage_overlay.get(&(owner, depth, prefix)) {
            return entry.unwrap_or(PackPtr::EMPTY);
        }
        if let Some(disk) = self.disk_index.as_ref().and_then(|b| b.storage.as_ref()) {
            match disk.get(owner, depth, prefix) {
                Ok(Some(ptr)) => return ptr,
                Ok(None) => return PackPtr::EMPTY,
                Err(e) => {
                    tracing::error!(error = %e, %owner, ?depth, prefix, "NVMe storage_ptr lookup failed");
                    return PackPtr::EMPTY;
                }
            }
        }
        PackPtr::EMPTY
    }

    pub fn set_storage_ptr(&mut self, owner: B256, depth: PackDepth, prefix: u32, ptr: PackPtr) {
        if ptr.is_empty() {
            self.remove_storage_ptr(owner, depth, prefix);
        } else {
            self.storage_overlay.insert((owner, depth, prefix), Some(ptr));
        }
    }

    pub fn remove_storage_ptr(&mut self, owner: B256, depth: PackDepth, prefix: u32) {
        if self.disk_index.as_ref().and_then(|b| b.storage.as_ref()).is_some() {
            self.storage_overlay.insert((owner, depth, prefix), None);
        } else {
            self.storage_overlay.remove(&(owner, depth, prefix));
        }
    }

    #[inline]
    pub fn subtree_ptr(&self, key: &SubtreeKey) -> PackPtr {
        match *key {
            SubtreeKey::Account(prefix) => self.account_ptr(prefix),
            SubtreeKey::Storage { owner, depth, prefix } => self.storage_ptr(owner, depth, prefix),
        }
    }

    pub fn set_subtree_ptr(&mut self, key: SubtreeKey, ptr: PackPtr) {
        match key {
            SubtreeKey::Account(prefix) => self.set_account_ptr(prefix, ptr),
            SubtreeKey::Storage { owner, depth, prefix } => {
                self.set_storage_ptr(owner, depth, prefix, ptr);
            }
        }
    }

    #[inline]
    pub fn immutable_ptr(&self, kind: ImmutableKind, hash: &B256) -> PackPtr {
        if let Some(entry) = self.immutables_overlay.get(&(kind, *hash)) {
            return entry.unwrap_or(PackPtr::EMPTY);
        }
        if let Some(disk) = self.disk_index.as_ref().and_then(|b| b.immutables.as_ref()) {
            match disk.get(kind, *hash) {
                Ok(Some(ptr)) => return ptr,
                Ok(None) => return PackPtr::EMPTY,
                Err(e) => {
                    tracing::error!(error = %e, ?kind, %hash, "NVMe immutable_ptr lookup failed");
                    return PackPtr::EMPTY;
                }
            }
        }
        PackPtr::EMPTY
    }

    pub fn set_immutable_ptr(&mut self, kind: ImmutableKind, hash: B256, ptr: PackPtr) {
        if ptr.is_empty() {
            self.remove_immutable_ptr(kind, hash);
        } else {
            self.immutables_overlay.insert((kind, hash), Some(ptr));
        }
    }

    pub fn remove_immutable_ptr(&mut self, kind: ImmutableKind, hash: B256) {
        if self.disk_index.as_ref().and_then(|b| b.immutables.as_ref()).is_some() {
            self.immutables_overlay.insert((kind, hash), None);
        } else {
            self.immutables_overlay.remove(&(kind, hash));
        }
    }

    #[inline]
    pub fn contract_meta(&self, owner: &B256) -> Option<ContractMeta> {
        if let Some(&meta) = self.split_contracts.get(owner) {
            return Some(meta);
        }
        let d0_ptr = self.storage_ptr(*owner, PackDepth::D0, 0);
        if !d0_ptr.is_empty() {
            Some(ContractMeta::new(PackDepth::D0, 1, d0_ptr.len as u64))
        } else {
            None
        }
    }

    pub fn set_contract_meta(&mut self, owner: B256, meta: ContractMeta) {
        if meta.depth == PackDepth::D0 {
            self.split_contracts.remove(&owner);
        } else {
            self.split_contracts.insert(owner, meta);
        }
    }

    pub fn remove_contract_meta(&mut self, owner: &B256) {
        self.split_contracts.remove(owner);
    }

    pub fn apply_contract_meta(&mut self, owner: B256, meta: Option<ContractMeta>) {
        match meta {
            Some(m) => self.set_contract_meta(owner, m),
            None => self.remove_contract_meta(&owner),
        }
    }

    /// Iterate all live storage subtree pointers for a single `owner` in sorted
    /// `(depth, prefix)` order using an O(log N + K) disk range scan merged with
    /// the small in-RAM delta overlay.
    pub fn for_each_storage_for_owner(
        &self,
        owner: &B256,
        mut f: impl FnMut(PackDepth, u32, PackPtr),
    ) {
        let mut ov: BTreeMap<(u8, u32), Option<PackPtr>> = BTreeMap::new();
        for (&(o, d, p), &val) in &self.storage_overlay {
            if o == *owner {
                ov.insert((d as u8, p), val);
            }
        }

        if let Some(disk) = self.disk_index.as_ref().and_then(|b| b.storage.as_ref()) {
            let mut ov_iter = ov.into_iter().peekable();
            let res = disk.for_owner(*owner, |depth, prefix, base_ptr| {
                let dk = (depth as u8, prefix);
                while let Some(&(ok, _)) = ov_iter.peek() {
                    if ok < dk {
                        let ((od, op), oval) = ov_iter.next().unwrap();
                        if let Some(ptr) = oval {
                            if !ptr.is_empty() {
                                if let Ok(pd) = PackDepth::from_u8(od) {
                                    f(pd, op, ptr);
                                }
                            }
                        }
                    } else {
                        break;
                    }
                }
                if ov_iter.peek().is_some_and(|&(ok, _)| ok == dk) {
                    let (_, oval) = ov_iter.next().unwrap();
                    if let Some(ptr) = oval {
                        if !ptr.is_empty() {
                            f(depth, prefix, ptr);
                        }
                    }
                } else if !base_ptr.is_empty() {
                    f(depth, prefix, base_ptr);
                }
                Ok(())
            });
            if let Err(e) = res {
                tracing::error!(error = %e, %owner, "NVMe storage range scan failed");
            }
            for ((od, op), oval) in ov_iter {
                if let Some(ptr) = oval {
                    if !ptr.is_empty() {
                        if let Ok(pd) = PackDepth::from_u8(od) {
                            f(pd, op, ptr);
                        }
                    }
                }
            }
        } else {
            for ((od, op), oval) in ov {
                if let Some(ptr) = oval {
                    if !ptr.is_empty() {
                        if let Ok(pd) = PackDepth::from_u8(od) {
                            f(pd, op, ptr);
                        }
                    }
                }
            }
        }
    }

    /// Return all live storage subtree pointers for `owner` in sorted `(depth, prefix)` order.
    pub fn storage_ptrs_for_owner(&self, owner: &B256) -> Vec<(SubtreeKey, PackPtr)> {
        let mut out = Vec::new();
        self.for_each_storage_for_owner(owner, |depth, prefix, ptr| {
            out.push((SubtreeKey::Storage { owner: *owner, depth, prefix }, ptr));
        });
        out
    }

    /// Return all live storage subtree pointers for `owner` matching `target_depth`.
    pub fn storage_ptrs_for_owner_at_depth(
        &self,
        owner: &B256,
        target_depth: PackDepth,
    ) -> Vec<(SubtreeKey, PackPtr)> {
        let mut out = Vec::new();
        self.for_each_storage_for_owner(owner, |depth, prefix, ptr| {
            if depth == target_depth {
                out.push((SubtreeKey::Storage { owner: *owner, depth, prefix }, ptr));
            }
        });
        out
    }

    /// Stream every live storage pointer in canonical sorted `(owner, depth, prefix)` order.
    pub fn for_each_storage_ptr(
        &self,
        mut f: impl FnMut((B256, PackDepth, u32), PackPtr) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let ov: Vec<([u8; 37], Option<PackPtr>)> = self
            .storage_overlay
            .iter()
            .map(|(&(o, d, p), &v)| (encode_storage_key(o, d, p), v))
            .collect();
        let disk = self
            .disk_index
            .as_ref()
            .and_then(|b| b.storage.as_ref())
            .map(|s| s.table());
        merge_disk_and_overlay(disk, ov, decode_pack_ptr_bytes, |key, ptr| {
            if ptr.is_empty() { Ok(()) } else { f(decode_storage_key(key)?, ptr) }
        })
    }

    /// Stream every live immutable pointer in canonical sorted `(kind, hash)` order.
    pub fn for_each_immutable_ptr(
        &self,
        mut f: impl FnMut((ImmutableKind, B256), PackPtr) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let ov: Vec<([u8; 33], Option<PackPtr>)> = self
            .immutables_overlay
            .iter()
            .map(|(&(k, h), &v)| (encode_immutable_key(k, h), v))
            .collect();
        let disk = self
            .disk_index
            .as_ref()
            .and_then(|b| b.immutables.as_ref())
            .map(|i| i.table());
        merge_disk_and_overlay(disk, ov, decode_pack_ptr_bytes, |key, ptr| {
            if ptr.is_empty() { Ok(()) } else { f(decode_immutable_key(key)?, ptr) }
        })
    }

    /// Stream every split contract (`depth >= PackDepth::D1`) in canonical sorted `owner` order.
    pub fn for_each_split_contract(
        &self,
        mut f: impl FnMut(B256, ContractMeta) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let mut entries: Vec<(B256, ContractMeta)> =
            self.split_contracts.iter().map(|(&o, &m)| (o, m)).collect();
        entries.sort_unstable_by_key(|(o, _)| *o);
        for (owner, meta) in entries {
            f(owner, meta)?;
        }
        Ok(())
    }

    /// Exact live storage pointer count in O(|overlay| log N) time.
    pub fn storage_ptr_count(&self) -> Result<u64, StoreError> {
        overlay_adjusted_count(
            self.disk_index
                .as_ref()
                .and_then(|b| b.storage.as_ref())
                .map(|s| s.table()),
            self.storage_overlay
                .iter()
                .map(|(&(o, d, p), &v)| (encode_storage_key(o, d, p), v)),
        )
    }

    /// Exact live immutable pointer count in O(|overlay| log N) time.
    pub fn immutable_ptr_count(&self) -> Result<u64, StoreError> {
        overlay_adjusted_count(
            self.disk_index
                .as_ref()
                .and_then(|b| b.immutables.as_ref())
                .map(|i| i.table()),
            self.immutables_overlay
                .iter()
                .map(|(&(k, h), &v)| (encode_immutable_key(k, h), v)),
        )
    }

    /// Exact count of split contracts (`depth >= PackDepth::D1`).
    pub fn split_contract_count(&self) -> usize {
        self.split_contracts.len()
    }

    fn upper_account_disk(&self) -> Option<&UpperAccountDisk> {
        self.disk_index.as_ref().and_then(|b| b.upper_account.as_deref())
    }

    fn upper_storage_disk(&self) -> Option<&UpperStorageDisk> {
        self.disk_index.as_ref().and_then(|b| b.upper_storage.as_deref())
    }

    pub fn upper_account_is_empty(&self) -> bool {
        // Tombstones are not nodes.
        self.upper_account.values().all(Option::is_none)
            && self.upper_account_disk().is_none_or(|d| d.is_empty())
    }

    /// One upper account trie node: the overlay first, then the disk table.
    pub fn upper_account_node(&self, path: &Nibbles) -> Result<Option<Bytes>, StoreError> {
        if let Some(entry) = self.upper_account.get(path) {
            return Ok(entry.clone());
        }
        match (self.upper_account_disk(), encode_upper_path(path)) {
            (Some(disk), Some(key)) => disk.get(&key)?.map(|v| decode_upper_node(&v)).transpose(),
            _ => Ok(None),
        }
    }

    /// Upsert (`Some`) or delete (`None`) one upper account trie node.
    pub fn set_upper_account_node(&mut self, path: Nibbles, node: Option<Bytes>) {
        if node.is_none() && self.upper_account_disk().is_none() {
            self.upper_account.remove(&path);
        } else {
            self.upper_account.insert(path, node);
        }
    }

    /// One upper storage trie node of `owner`: the overlay first, then the disk table.
    pub fn upper_storage_node(
        &self,
        owner: &B256,
        path: &Nibbles,
    ) -> Result<Option<Bytes>, StoreError> {
        if let Some(entry) = self.upper_storage.get(owner).and_then(|m| m.get(path)) {
            return Ok(entry.clone());
        }
        match (self.upper_storage_disk(), encode_upper_storage_key(*owner, path)) {
            (Some(disk), Some(key)) => disk.get(&key)?.map(|v| decode_upper_node(&v)).transpose(),
            _ => Ok(None),
        }
    }

    /// Upsert (`Some`) or delete (`None`) one upper storage node for `owner`, copy-on-writing
    /// only that owner's overlay map.
    pub fn set_upper_storage_node(&mut self, owner: B256, path: Nibbles, node: Option<Bytes>) {
        if node.is_some() || self.upper_storage_disk().is_some() {
            let inner = self.upper_storage.entry(owner).or_default();
            Arc::make_mut(inner).insert(path, node);
        } else if let Some(inner) = self.upper_storage.get_mut(&owner) {
            Arc::make_mut(inner).remove(&path);
            if inner.is_empty() {
                self.upper_storage.remove(&owner);
            }
        }
    }

    /// The whole upper storage trie of one contract (disk rows for `owner`, then its overlay).
    pub fn upper_storage_of(&self, owner: &B256) -> Result<HashMap<Nibbles, Bytes>, StoreError> {
        let mut out = HashMap::new();
        if let Some(disk) = self.upper_storage_disk() {
            let mut start = [0u8; 37];
            start[..32].copy_from_slice(owner.as_slice());
            disk.scan_from(&start, |key, val| {
                let (o, path) = decode_upper_storage_key(key);
                if o != *owner {
                    return Ok(false);
                }
                out.insert(path, decode_upper_node(val)?);
                Ok(true)
            })?;
        }
        for (path, node) in self.upper_storage.get(owner).into_iter().flat_map(|m| m.iter()) {
            match node {
                Some(bytes) => out.insert(*path, bytes.clone()),
                None => out.remove(path),
            };
        }
        Ok(out)
    }

    /// Stream every upper account trie node in path order.
    pub fn for_each_upper_account(
        &self,
        mut f: impl FnMut(Nibbles, Bytes) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let mut ov = Vec::with_capacity(self.upper_account.len());
        for (path, node) in &self.upper_account {
            ov.push((upper_account_key(path)?, node.clone()));
        }
        merge_disk_and_overlay(self.upper_account_disk(), ov, decode_upper_node, |key, node| {
            f(decode_upper_path(key), node)
        })
    }

    /// Stream every upper storage trie node in `(owner, path)` order.
    pub fn for_each_upper_storage(
        &self,
        mut f: impl FnMut(B256, Nibbles, Bytes) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let mut ov = Vec::new();
        for (owner, inner) in &self.upper_storage {
            for (path, node) in inner.iter() {
                ov.push((upper_storage_key(*owner, path)?, node.clone()));
            }
        }
        merge_disk_and_overlay(self.upper_storage_disk(), ov, decode_upper_node, |key, node| {
            let (owner, path) = decode_upper_storage_key(key);
            f(owner, path, node)
        })
    }
}

/// Merge a sorted disk table with its delta overlay, emitting live entries in key order.
/// An overlay entry replaces the disk record with the same key; `None` deletes it.
fn merge_disk_and_overlay<const K: usize, const V: usize, T>(
    disk: Option<&DiskSortedTable<K, V>>,
    mut ov: Vec<([u8; K], Option<T>)>,
    decode_val: impl Fn(&[u8; V]) -> Result<T, StoreError>,
    mut emit: impl FnMut(&[u8; K], T) -> Result<(), StoreError>,
) -> Result<(), StoreError> {
    ov.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let mut ov = ov.into_iter().peekable();
    let mut cur = disk.map(|d| d.cursor());
    let mut next_disk = match cur.as_mut() {
        Some(c) => c.next_record()?,
        None => None,
    };
    loop {
        let take_overlay = match (&next_disk, ov.peek()) {
            (None, None) => return Ok(()),
            (Some(_), None) => false,
            (None, Some(_)) => true,
            (Some((dk, _)), Some((ok, _))) => ok <= dk,
        };
        if take_overlay {
            let (key, val) = ov.next().unwrap();
            if next_disk.as_ref().is_some_and(|(dk, _)| *dk == key) {
                next_disk = cur.as_mut().unwrap().next_record()?;
            }
            if let Some(val) = val {
                emit(&key, val)?;
            }
        } else {
            let (dk, dv) = next_disk.take().unwrap();
            emit(&dk, decode_val(&dv)?)?;
            next_disk = cur.as_mut().unwrap().next_record()?;
        }
    }
}

fn overlay_adjusted_count<const K: usize>(
    disk: Option<&DiskSortedTable<K, 12>>,
    overlay: impl Iterator<Item = ([u8; K], Option<PackPtr>)>,
) -> Result<u64, StoreError> {
    if let Some(disk) = disk {
        let mut count = disk.record_count();
        for (key_bytes, val) in overlay {
            let in_base = match disk.get(&key_bytes)? {
                Some(raw) => !decode_pack_ptr_bytes(&raw)?.is_empty(),
                None => false,
            };
            let is_live = val.is_some_and(|p| !p.is_empty());
            match (in_base, is_live) {
                (false, true) => count += 1,
                (true, false) => count = count.saturating_sub(1),
                _ => {}
            }
        }
        Ok(count)
    } else {
        Ok(overlay.filter(|(_, v)| v.is_some_and(|p| !p.is_empty())).count() as u64)
    }
}

/// Abstract finalized cold+hot backing store consumed by `state.rs`.
pub trait FinalizedBackend: Send + Sync {
    /// Fetch a finalized zstd-encoded subtree blob.
    ///
    /// When `ptr` is `Some(p)`, the backend resolves `p` directly (immutable
    /// content address in `PackPtr`-keyed NVMe or paced S3 Range GET) without
    /// consulting any live mutable index.
    fn get_subtree_zstd(
        &self,
        key: &SubtreeKey,
        ptr: Option<PackPtr>,
    ) -> Result<Option<Vec<u8>>, StoreError>;

    /// Fetch an immutable finalized blob (bytecode, header, or BAL) by hash
    /// (using `ptr` directly when provided from the pinned `FinalizedSnapshot`).
    fn get_immutable(
        &self,
        kind: ImmutableKind,
        hash: &B256,
        ptr: Option<PackPtr>,
    ) -> Result<Option<Bytes>, StoreError>;

    /// Fallback contract metadata lookup when a unit-test `ReadView` has
    /// `authoritative_ptrs == false`.
    fn contract_meta(&self, owner: &B256) -> Option<ContractMeta>;

    /// Optional live `(s3_gets, s3_puts, s3_errors)` counters from the underlying
    /// object store, surfaced directly on `/healthz`.
    fn s3_stats(&self) -> Option<(u64, u64, u64)> {
        None
    }
}

impl<B: FinalizedBackend + ?Sized> FinalizedBackend for Arc<B> {
    fn get_subtree_zstd(
        &self,
        key: &SubtreeKey,
        ptr: Option<PackPtr>,
    ) -> Result<Option<Vec<u8>>, StoreError> {
        (**self).get_subtree_zstd(key, ptr)
    }

    fn get_immutable(
        &self,
        kind: ImmutableKind,
        hash: &B256,
        ptr: Option<PackPtr>,
    ) -> Result<Option<Bytes>, StoreError> {
        (**self).get_immutable(kind, hash, ptr)
    }

    fn contract_meta(&self, owner: &B256) -> Option<ContractMeta> {
        (**self).contract_meta(owner)
    }

    fn s3_stats(&self) -> Option<(u64, u64, u64)> {
        (**self).s3_stats()
    }
}
