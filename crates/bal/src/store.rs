//! Shared storage traits for M2 (`packs`, `nvme`, `state`, `http`).

use crate::codec::{ContractMeta, SubtreeKey};
use alloy_primitives::{Bytes, B256};
use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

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
    /// Optional fault injection: fail the Nth call or specific key prefix.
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

/// Abstract finalized cold+hot backing store consumed by `state.rs`.
///
/// Implemented by combining `packs::PackStore` (Tier 2 S3) + `nvme::NvmeTier`
/// (Tier 1 local cache/pins), or by an in-memory stub in unit tests.
pub trait FinalizedBackend: Send + Sync {
    /// Fetch a finalized zstd-encoded subtree blob (checking Tier 1 NVMe, then
    /// Tier 2 S3). Returns `Ok(None)` if the subtree has no finalized entry.
    fn get_subtree_zstd(&self, key: &SubtreeKey) -> Result<Option<Vec<u8>>, StoreError>;

    /// Fetch an immutable finalized blob (bytecode, header, or BAL) by hash.
    fn get_immutable(&self, kind: ImmutableKind, hash: &B256) -> Result<Option<Bytes>, StoreError>;

    /// Optional contract metadata lookup for storage pack depth.
    fn contract_meta(&self, owner: &B256) -> Option<ContractMeta>;
}

impl<B: FinalizedBackend + ?Sized> FinalizedBackend for std::sync::Arc<B> {
    fn get_subtree_zstd(&self, key: &SubtreeKey) -> Result<Option<Vec<u8>>, StoreError> {
        (**self).get_subtree_zstd(key)
    }

    fn get_immutable(&self, kind: ImmutableKind, hash: &B256) -> Result<Option<Bytes>, StoreError> {
        (**self).get_immutable(kind, hash)
    }

    fn contract_meta(&self, owner: &B256) -> Option<ContractMeta> {
        (**self).contract_meta(owner)
    }
}

/// Kind of write-once immutable object stored in Tier 2 immutable packs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum ImmutableKind {
    Bytecode = 0,
    Header = 1,
    Bal = 2,
}
