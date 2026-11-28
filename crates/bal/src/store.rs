//! Shared storage traits and versioned [`FinalizedSnapshot`] for `ethlight-bal`.

use crate::codec::{ContractMeta, PackDepth, PackPtr, SubtreeKey, ACCOUNT_SUBTREE_COUNT};
use alloy_primitives::{Bytes, B256};
use alloy_trie::Nibbles;
use parking_lot::RwLock;
use std::collections::HashMap;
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
/// Cloning is O(1) (persistent `imbl::HashMap`s + 256 COW account pages).
/// In-flight readers holding an older `Arc<ReadView>` resolve `PackPtr`s,
/// `ContractMeta` (pack depths), and upper tries strictly from this snapshot,
/// eliminating TOCTOU races during epoch flushes and contract depth splits.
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
    pub storage: imbl::HashMap<(B256, PackDepth, u32), PackPtr>,
    pub immutables: imbl::HashMap<(ImmutableKind, B256), PackPtr>,
    pub contract_meta: imbl::HashMap<B256, ContractMeta>,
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
            storage: imbl::HashMap::new(),
            immutables: imbl::HashMap::new(),
            contract_meta: imbl::HashMap::new(),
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
            storage: imbl::HashMap::new(),
            immutables: imbl::HashMap::new(),
            contract_meta: imbl::HashMap::new(),
            upper_account: ua,
            upper_storage: us,
        }
    }

    #[inline]
    pub fn subtree_ptr(&self, key: &SubtreeKey) -> PackPtr {
        match *key {
            SubtreeKey::Account(prefix) => self.accounts.get(prefix),
            SubtreeKey::Storage { owner, depth, prefix } => {
                self.storage.get(&(owner, depth, prefix)).copied().unwrap_or(PackPtr::EMPTY)
            }
        }
    }

    pub fn set_subtree_ptr(&mut self, key: SubtreeKey, ptr: PackPtr) {
        match key {
            SubtreeKey::Account(prefix) => self.accounts.set(prefix, ptr),
            SubtreeKey::Storage { owner, depth, prefix } => {
                if ptr.is_empty() {
                    self.storage.remove(&(owner, depth, prefix));
                } else {
                    self.storage.insert((owner, depth, prefix), ptr);
                }
            }
        }
    }

    #[inline]
    pub fn immutable_ptr(&self, kind: ImmutableKind, hash: &B256) -> PackPtr {
        self.immutables.get(&(kind, *hash)).copied().unwrap_or(PackPtr::EMPTY)
    }

    #[inline]
    pub fn contract_meta(&self, owner: &B256) -> Option<ContractMeta> {
        self.contract_meta.get(owner).copied()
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
    /// that single owner's inner map. Returns the previous bytes (if overwritten).
    pub fn apply_upper_storage_update(
        &mut self,
        owner: B256,
        path: Nibbles,
        val: Option<Bytes>,
    ) -> Option<Bytes> {
        match val {
            Some(bytes) => {
                let mut inner = self
                    .upper_storage
                    .get(&owner)
                    .map(|a| (**a).clone())
                    .unwrap_or_default();
                let prev = if inner.get(&path) == Some(&bytes) {
                    None
                } else {
                    inner.insert(path, bytes)
                };
                self.upper_storage.insert(owner, Arc::new(inner));
                prev
            }
            None => {
                let existing = self.upper_storage.get(&owner)?;
                if !existing.contains_key(&path) {
                    return None;
                }
                let mut inner = (**existing).clone();
                let prev = inner.remove(&path);
                if inner.is_empty() {
                    self.upper_storage.remove(&owner);
                } else {
                    self.upper_storage.insert(owner, Arc::new(inner));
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
}
