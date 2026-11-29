//! Shared storage traits and versioned [`FinalizedSnapshot`] for `ethlight-bal`.

use crate::codec::{ContractMeta, PackDepth, PackPtr, SubtreeKey, ACCOUNT_SUBTREE_COUNT};
use crate::disk_index::{
    decode_contract_meta_bytes, decode_immutable_key, decode_pack_ptr_bytes, decode_storage_key,
    encode_immutable_key, encode_storage_key, DiskIndexBundle,
};
use alloy_primitives::{Bytes, B256};
use alloy_trie::Nibbles;
use parking_lot::RwLock;
use std::cmp::Ordering as CmpOrdering;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Page count and entries per page for the COW dense depth-6 account pointer table
/// (`256 × 65,536 = 16,777,216 = 2^24` entries, 201 MiB total).
pub const ACCOUNT_PAGE_COUNT: usize = 256;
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

/// Copy-on-write depth-6 account pointer table.
///
/// - `Dense`: 256 COW pages × 65,536 `PackPtr`s (201 MiB total). Cloning is O(1)
///   (256 `Arc` bumps); mutating copies only touched pages.
/// - `Sparse`: persistent `imbl::HashMap` for Sepolia/tests (O(1) snapshot clone).
#[derive(Clone)]
pub enum AccountPtrTable {
    Dense(Vec<Arc<Vec<PackPtr>>>),
    Sparse(imbl::HashMap<u32, PackPtr>),
}

impl AccountPtrTable {
    pub fn new_dense() -> Self {
        let empty_page = Arc::new(vec![PackPtr::EMPTY; ACCOUNT_PAGE_SIZE]);
        Self::Dense(vec![empty_page; ACCOUNT_PAGE_COUNT])
    }

    pub fn new_sparse() -> Self {
        Self::Sparse(imbl::HashMap::new())
    }

    pub fn is_dense(&self) -> bool {
        matches!(self, Self::Dense(_))
    }

    #[inline]
    pub fn get(&self, prefix: u32) -> PackPtr {
        match self {
            Self::Dense(pages) => {
                let idx = prefix as usize;
                let page = idx / ACCOUNT_PAGE_SIZE;
                let off = idx % ACCOUNT_PAGE_SIZE;
                pages.get(page).and_then(|p| p.get(off)).copied().unwrap_or(PackPtr::EMPTY)
            }
            Self::Sparse(map) => map.get(&prefix).copied().unwrap_or(PackPtr::EMPTY),
        }
    }

    pub fn set(&mut self, prefix: u32, ptr: PackPtr) {
        match self {
            Self::Dense(pages) => {
                let idx = prefix as usize;
                let page = idx / ACCOUNT_PAGE_SIZE;
                let off = idx % ACCOUNT_PAGE_SIZE;
                if let Some(slot) = pages.get_mut(page) {
                    if slot[off] != ptr {
                        let vec = Arc::make_mut(slot);
                        vec[off] = ptr;
                    }
                }
            }
            Self::Sparse(map) => {
                if ptr.is_empty() {
                    map.remove(&prefix);
                } else {
                    map.insert(prefix, ptr);
                }
            }
        }
    }

    pub fn live_count(&self) -> usize {
        match self {
            Self::Dense(pages) => {
                pages.iter().map(|p| p.iter().filter(|ptr| !ptr.is_empty()).count()).sum()
            }
            Self::Sparse(map) => map.len(),
        }
    }

    pub fn for_each_live(&self, mut f: impl FnMut(u32, PackPtr)) {
        match self {
            Self::Dense(pages) => {
                for (pi, page) in pages.iter().enumerate() {
                    let base = (pi * ACCOUNT_PAGE_SIZE) as u32;
                    for (off, &ptr) in page.iter().enumerate() {
                        if !ptr.is_empty() {
                            f(base + off as u32, ptr);
                        }
                    }
                }
            }
            Self::Sparse(map) => {
                for (&prefix, &ptr) in map {
                    if !ptr.is_empty() {
                        f(prefix, ptr);
                    }
                }
            }
        }
    }
}

/// Single immutable, versioned finalized state snapshot pinned inside `ReadView`.
///
/// Cloning is O(1) (`Arc` bump for optional NVMe [`DiskIndexBundle`] + persistent
/// `imbl::HashMap` delta overlays + 256 COW account pages).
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
    pub accounts: AccountPtrTable,
    /// Optional immutable NVMe disk-backed base pointer tables at the latest compacted checkpoint.
    pub disk_index: Option<Arc<DiskIndexBundle>>,
    /// Small delta overlay over `disk_index.storage` (or full in-RAM map when `disk_index` is `None`).
    /// `Some(ptr)` = live non-empty pointer; `None` = tombstone hiding any disk base entry.
    pub storage_overlay: imbl::HashMap<(B256, PackDepth, u32), Option<PackPtr>>,
    /// Small delta overlay over `disk_index.immutables` (or full in-RAM map when `disk_index` is `None`).
    /// `Some(ptr)` = live non-empty pointer; `None` = tombstone hiding any disk base entry.
    pub immutables_overlay: imbl::HashMap<(ImmutableKind, B256), Option<PackPtr>>,
    /// Small delta overlay over `disk_index.contract_meta` (or full in-RAM map when `disk_index` is `None`).
    /// `Some(meta)` = live metadata; `None` = tombstone hiding any disk base entry.
    pub contract_meta_overlay: imbl::HashMap<B256, Option<ContractMeta>>,
    pub upper_account: imbl::HashMap<Nibbles, Bytes>,
    /// Owner-keyed upper storage tries for O(1) per-contract lookup & COW update.
    pub upper_storage: imbl::HashMap<B256, Arc<HashMap<Nibbles, Bytes>>>,
}

impl FinalizedSnapshot {
    /// Construct an empty authoritative snapshot for a fresh [`crate::packs::PackStore`].
    pub fn empty_authoritative(dense_accounts: bool) -> Self {
        Self {
            manifest_seq: 0,
            finalized_number: 0,
            finalized_hash: B256::ZERO,
            finalized_state_root: B256::ZERO,
            authoritative_ptrs: true,
            accounts: if dense_accounts {
                AccountPtrTable::new_dense()
            } else {
                AccountPtrTable::new_sparse()
            },
            disk_index: None,
            storage_overlay: imbl::HashMap::new(),
            immutables_overlay: imbl::HashMap::new(),
            contract_meta_overlay: imbl::HashMap::new(),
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
            ua.insert(p, b);
        }
        let mut by_owner: HashMap<B256, HashMap<Nibbles, Bytes>> = HashMap::new();
        for ((owner, path), b) in upper_storage_flat {
            by_owner.entry(owner).or_default().insert(path, b);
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
            accounts: AccountPtrTable::new_sparse(),
            disk_index: None,
            storage_overlay: imbl::HashMap::new(),
            immutables_overlay: imbl::HashMap::new(),
            contract_meta_overlay: imbl::HashMap::new(),
            upper_account: ua,
            upper_storage: us,
        }
    }

    /// Replace the disk-backed base bundle and clear all delta overlays (used on
    /// checkpoint recovery or post-compaction swap).
    pub fn install_disk_index(&mut self, bundle: Arc<DiskIndexBundle>) {
        self.disk_index = Some(bundle);
        self.storage_overlay.clear();
        self.immutables_overlay.clear();
        self.contract_meta_overlay.clear();
    }

    #[inline]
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
            SubtreeKey::Account(prefix) => self.accounts.get(prefix),
            SubtreeKey::Storage { owner, depth, prefix } => self.storage_ptr(owner, depth, prefix),
        }
    }

    pub fn set_subtree_ptr(&mut self, key: SubtreeKey, ptr: PackPtr) {
        match key {
            SubtreeKey::Account(prefix) => self.accounts.set(prefix, ptr),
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
        if let Some(entry) = self.contract_meta_overlay.get(owner) {
            return *entry;
        }
        if let Some(disk) = self.disk_index.as_ref().and_then(|b| b.contract_meta.as_ref()) {
            match disk.get(*owner) {
                Ok(meta) => return meta,
                Err(e) => {
                    tracing::error!(error = %e, %owner, "NVMe contract_meta lookup failed");
                    return None;
                }
            }
        }
        None
    }

    pub fn set_contract_meta(&mut self, owner: B256, meta: ContractMeta) {
        self.contract_meta_overlay.insert(owner, Some(meta));
    }

    pub fn remove_contract_meta(&mut self, owner: &B256) {
        if self.disk_index.as_ref().and_then(|b| b.contract_meta.as_ref()).is_some() {
            self.contract_meta_overlay.insert(*owner, None);
        } else {
            self.contract_meta_overlay.remove(owner);
        }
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
        let mut ov: Vec<([u8; 37], Option<PackPtr>)> = self
            .storage_overlay
            .iter()
            .map(|(&(o, d, p), &v)| (encode_storage_key(o, d, p), v))
            .collect();
        ov.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        if let Some(disk) = self.disk_index.as_ref().and_then(|b| b.storage.as_ref()) {
            let mut cur = disk.cursor();
            let mut next_disk = cur.next_record()?;
            let mut oi = 0usize;
            while next_disk.is_some() || oi < ov.len() {
                match (&next_disk, ov.get(oi)) {
                    (Some((dk, dv)), Some((ok, _))) => match dk.cmp(ok) {
                        CmpOrdering::Less => {
                            let key = decode_storage_key(dk)?;
                            let ptr = decode_pack_ptr_bytes(dv)?;
                            if !ptr.is_empty() {
                                f(key, ptr)?;
                            }
                            next_disk = cur.next_record()?;
                        }
                        CmpOrdering::Equal => {
                            let (ok_bytes, oval) = ov[oi];
                            if let Some(ptr) = oval {
                                if !ptr.is_empty() {
                                    f(decode_storage_key(&ok_bytes)?, ptr)?;
                                }
                            }
                            oi += 1;
                            next_disk = cur.next_record()?;
                        }
                        CmpOrdering::Greater => {
                            let (ok_bytes, oval) = ov[oi];
                            if let Some(ptr) = oval {
                                if !ptr.is_empty() {
                                    f(decode_storage_key(&ok_bytes)?, ptr)?;
                                }
                            }
                            oi += 1;
                        }
                    },
                    (Some((dk, dv)), None) => {
                        let key = decode_storage_key(dk)?;
                        let ptr = decode_pack_ptr_bytes(dv)?;
                        if !ptr.is_empty() {
                            f(key, ptr)?;
                        }
                        next_disk = cur.next_record()?;
                    }
                    (None, Some(&(ok_bytes, oval))) => {
                        if let Some(ptr) = oval {
                            if !ptr.is_empty() {
                                f(decode_storage_key(&ok_bytes)?, ptr)?;
                            }
                        }
                        oi += 1;
                    }
                    (None, None) => break,
                }
            }
        } else {
            for (ok_bytes, oval) in ov {
                if let Some(ptr) = oval {
                    if !ptr.is_empty() {
                        f(decode_storage_key(&ok_bytes)?, ptr)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Stream every live immutable pointer in canonical sorted `(kind, hash)` order.
    pub fn for_each_immutable_ptr(
        &self,
        mut f: impl FnMut((ImmutableKind, B256), PackPtr) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let mut ov: Vec<([u8; 33], Option<PackPtr>)> = self
            .immutables_overlay
            .iter()
            .map(|(&(k, h), &v)| (encode_immutable_key(k, h), v))
            .collect();
        ov.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        if let Some(disk) = self.disk_index.as_ref().and_then(|b| b.immutables.as_ref()) {
            let mut cur = disk.cursor();
            let mut next_disk = cur.next_record()?;
            let mut oi = 0usize;
            while next_disk.is_some() || oi < ov.len() {
                match (&next_disk, ov.get(oi)) {
                    (Some((dk, dv)), Some((ok, _))) => match dk.cmp(ok) {
                        CmpOrdering::Less => {
                            let key = decode_immutable_key(dk)?;
                            let ptr = decode_pack_ptr_bytes(dv)?;
                            if !ptr.is_empty() {
                                f(key, ptr)?;
                            }
                            next_disk = cur.next_record()?;
                        }
                        CmpOrdering::Equal => {
                            let (ok_bytes, oval) = ov[oi];
                            if let Some(ptr) = oval {
                                if !ptr.is_empty() {
                                    f(decode_immutable_key(&ok_bytes)?, ptr)?;
                                }
                            }
                            oi += 1;
                            next_disk = cur.next_record()?;
                        }
                        CmpOrdering::Greater => {
                            let (ok_bytes, oval) = ov[oi];
                            if let Some(ptr) = oval {
                                if !ptr.is_empty() {
                                    f(decode_immutable_key(&ok_bytes)?, ptr)?;
                                }
                            }
                            oi += 1;
                        }
                    },
                    (Some((dk, dv)), None) => {
                        let key = decode_immutable_key(dk)?;
                        let ptr = decode_pack_ptr_bytes(dv)?;
                        if !ptr.is_empty() {
                            f(key, ptr)?;
                        }
                        next_disk = cur.next_record()?;
                    }
                    (None, Some(&(ok_bytes, oval))) => {
                        if let Some(ptr) = oval {
                            if !ptr.is_empty() {
                                f(decode_immutable_key(&ok_bytes)?, ptr)?;
                            }
                        }
                        oi += 1;
                    }
                    (None, None) => break,
                }
            }
        } else {
            for (ok_bytes, oval) in ov {
                if let Some(ptr) = oval {
                    if !ptr.is_empty() {
                        f(decode_immutable_key(&ok_bytes)?, ptr)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Stream every live contract metadata entry in canonical sorted `owner` order.
    pub fn for_each_contract_meta(
        &self,
        mut f: impl FnMut(B256, ContractMeta) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let mut ov: Vec<([u8; 32], Option<ContractMeta>)> = self
            .contract_meta_overlay
            .iter()
            .map(|(&o, &v)| (*o.as_ref(), v))
            .collect();
        ov.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        if let Some(disk) = self.disk_index.as_ref().and_then(|b| b.contract_meta.as_ref()) {
            let mut cur = disk.cursor();
            let mut next_disk = cur.next_record()?;
            let mut oi = 0usize;
            while next_disk.is_some() || oi < ov.len() {
                match (&next_disk, ov.get(oi)) {
                    (Some((dk, dv)), Some((ok, _))) => match dk.cmp(ok) {
                        CmpOrdering::Less => {
                            let owner = B256::from(*dk);
                            let meta = decode_contract_meta_bytes(dv)?;
                            f(owner, meta)?;
                            next_disk = cur.next_record()?;
                        }
                        CmpOrdering::Equal => {
                            let (ok_bytes, oval) = ov[oi];
                            if let Some(meta) = oval {
                                f(B256::from(ok_bytes), meta)?;
                            }
                            oi += 1;
                            next_disk = cur.next_record()?;
                        }
                        CmpOrdering::Greater => {
                            let (ok_bytes, oval) = ov[oi];
                            if let Some(meta) = oval {
                                f(B256::from(ok_bytes), meta)?;
                            }
                            oi += 1;
                        }
                    },
                    (Some((dk, dv)), None) => {
                        let owner = B256::from(*dk);
                        let meta = decode_contract_meta_bytes(dv)?;
                        f(owner, meta)?;
                        next_disk = cur.next_record()?;
                    }
                    (None, Some(&(ok_bytes, oval))) => {
                        if let Some(meta) = oval {
                            f(B256::from(ok_bytes), meta)?;
                        }
                        oi += 1;
                    }
                    (None, None) => break,
                }
            }
        } else {
            for (ok_bytes, oval) in ov {
                if let Some(meta) = oval {
                    f(B256::from(ok_bytes), meta)?;
                }
            }
        }
        Ok(())
    }

    /// Exact live storage pointer count in O(|overlay| log N) time.
    pub fn storage_ptr_count(&self) -> Result<u64, StoreError> {
        if let Some(disk) = self.disk_index.as_ref().and_then(|b| b.storage.as_ref()) {
            let mut count = disk.record_count();
            for (&(owner, depth, prefix), &val) in &self.storage_overlay {
                let in_base = disk.get(owner, depth, prefix)?.is_some();
                let is_live = val.is_some_and(|p| !p.is_empty());
                match (in_base, is_live) {
                    (false, true) => count += 1,
                    (true, false) => count = count.saturating_sub(1),
                    _ => {}
                }
            }
            Ok(count)
        } else {
            Ok(self
                .storage_overlay
                .values()
                .filter(|v| v.is_some_and(|p| !p.is_empty()))
                .count() as u64)
        }
    }

    /// Exact live immutable pointer count in O(|overlay| log N) time.
    pub fn immutable_ptr_count(&self) -> Result<u64, StoreError> {
        if let Some(disk) = self.disk_index.as_ref().and_then(|b| b.immutables.as_ref()) {
            let mut count = disk.record_count();
            for (&(kind, hash), &val) in &self.immutables_overlay {
                let in_base = disk.get(kind, hash)?.is_some();
                let is_live = val.is_some_and(|p| !p.is_empty());
                match (in_base, is_live) {
                    (false, true) => count += 1,
                    (true, false) => count = count.saturating_sub(1),
                    _ => {}
                }
            }
            Ok(count)
        } else {
            Ok(self
                .immutables_overlay
                .values()
                .filter(|v| v.is_some_and(|p| !p.is_empty()))
                .count() as u64)
        }
    }

    /// Exact live contract metadata count in O(|overlay| log N) time.
    pub fn contract_meta_count(&self) -> Result<u64, StoreError> {
        if let Some(disk) = self.disk_index.as_ref().and_then(|b| b.contract_meta.as_ref()) {
            let mut count = disk.record_count();
            for (&owner, &val) in &self.contract_meta_overlay {
                let in_base = disk.get(owner)?.is_some();
                let is_live = val.is_some();
                match (in_base, is_live) {
                    (false, true) => count += 1,
                    (true, false) => count = count.saturating_sub(1),
                    _ => {}
                }
            }
            Ok(count)
        } else {
            Ok(self.contract_meta_overlay.values().filter(|v| v.is_some()).count() as u64)
        }
    }

    #[inline]
    pub fn upper_account_node(&self, path: &Nibbles) -> Option<&Bytes> {
        self.upper_account.get(path)
    }

    #[inline]
    pub fn upper_storage_node(&self, owner: &B256, path: &Nibbles) -> Option<&Bytes> {
        self.upper_storage.get(owner).and_then(|m| m.get(path))
    }

    /// Upsert or delete one upper storage node for `owner`, copy-on-writing only
    /// that single owner's inner map (and skipping cloning on no-ops or when the
    /// `Arc` is uniquely owned). Returns the previous bytes (if overwritten).
    pub fn apply_upper_storage_update(
        &mut self,
        owner: B256,
        path: Nibbles,
        val: Option<Bytes>,
    ) -> Option<Bytes> {
        match val {
            Some(bytes) => {
                if let Some(existing) = self.upper_storage.get(&owner) {
                    if existing.get(&path) == Some(&bytes) {
                        return None;
                    }
                }
                if let Some(arc) = self.upper_storage.get_mut(&owner) {
                    Arc::make_mut(arc).insert(path, bytes)
                } else {
                    let mut inner = HashMap::with_capacity(1);
                    inner.insert(path, bytes);
                    self.upper_storage.insert(owner, Arc::new(inner));
                    None
                }
            }
            None => {
                if !self
                    .upper_storage
                    .get(&owner)
                    .is_some_and(|m| m.contains_key(&path))
                {
                    return None;
                }
                let prev = {
                    let arc = self.upper_storage.get_mut(&owner)?;
                    Arc::make_mut(arc).remove(&path)
                };
                if self.upper_storage.get(&owner).is_some_and(|m| m.is_empty()) {
                    self.upper_storage.remove(&owner);
                }
                prev
            }
        }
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
