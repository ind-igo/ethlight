//! Tier 1 local NVMe engine: Pareto contract pinner + split byte-bounded LRU
//! (`docs/origin-spec.md` §5.2, §9).
//!
//! Local NVMe is strictly a rebuildable accelerator: S3 holds the authoritative
//! finalized state, and every NVMe budget knob can be changed on restart
//! without re-bootstrapping S3.
//!
//! Layout inside the configured NVMe directory:
//! - `pinned.db` + `pinned.idx`: persistent Pareto-pinned contract subtrees
//!   keyed by `(owner: B256, prefix: u32)`.
//! - `meta.json`: persisted per-contract EWMA miss metadata so restart budget
//!   enforcement ranks pinned contracts accurately.
//! - `acct_lru/`: segmented disk-backed LRU for depth-6 account subtrees.
//! - `cold_stor_lru/`: segmented disk-backed LRU for unpinned storage subtrees.

use crate::codec::{ContractMeta, PackDepth, PackPtr, SubtreeKey};
use crate::config::NvmeConfig;
use crate::store::StoreError;
use alloy_primitives::B256;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::hash::Hash;
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
const PINNED_INDEX_MAGIC: [u8; 4] = *b"ELPI";
const PINNED_INDEX_VERSION: u16 = 2;
const RECORD_CHECKSUM_LEN: usize = 32;
const TAG_HEADER_LEN: usize = 12 + 32; // PackPtr(12) + BLAKE3(32)
const PINNED_COMPACT_MIN_BYTES: u64 = 16 * 1024 * 1024;
const LRU_MIN_SEGMENT_BYTES: u64 = 4 * 1024;
const LRU_MAX_SEGMENT_BYTES: u64 = 64 * 1024 * 1024;

/// Errors returned by the Tier 1 local NVMe engine.
#[derive(Debug)]
pub enum NvmeError {
    Io(io::Error),
    Corrupt(String),
    InvalidConfig(String),
}

impl fmt::Display for NvmeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NvmeError::Io(e) => write!(f, "nvme io error: {e}"),
            NvmeError::Corrupt(m) => write!(f, "nvme corrupt data: {m}"),
            NvmeError::InvalidConfig(m) => write!(f, "nvme invalid config: {m}"),
        }
    }
}

impl std::error::Error for NvmeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            NvmeError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for NvmeError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<NvmeError> for StoreError {
    fn from(e: NvmeError) -> Self {
        StoreError::Backend(e.to_string())
    }
}

/// Convert a GiB floating-point budget to an exact byte count.
///
/// Non-positive or non-finite values map to `0` (disabling the tier).
pub fn gib_to_bytes(gib: f64) -> u64 {
    if !gib.is_finite() || gib <= 0.0 {
        return 0;
    }
    let bytes = (gib * GIB_F64).round();
    if bytes >= u64::MAX as f64 {
        u64::MAX
    } else {
        bytes as u64
    }
}

/// Stateless positional read helper (avoids disturbing the file write cursor).
#[cfg(unix)]
fn read_exact_at_pos(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(not(unix))]
fn read_exact_at_pos(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<()> {
    use std::io::Read;
    let mut handle = file.try_clone()?;
    handle.seek(SeekFrom::Start(offset))?;
    handle.read_exact(buf)
}

/// Atomically write `bytes` to `path` via `<path>.tmp` + `sync_all` + `rename`.
fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), NvmeError> {
    let tmp = tmp_path_for(path);
    let mut file = OpenOptions::new().create(true).write(true).truncate(true).open(&tmp)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&tmp, path)?;
    Ok(())
}

fn tmp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

// ============================================================================
// 1. Split Byte-Bounded Disk-Backed LRU (`DiskLru`)
// ============================================================================

/// Key for unpinned storage subtrees in the cold-storage LRU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StorageLruKey {
    pub owner: B256,
    pub depth: PackDepth,
    pub prefix: u32,
}

#[derive(Debug, Clone, Copy)]
struct BlobLoc {
    seg_id: u32,
    offset: u64,
    len: u32,
}

struct LruNode<K> {
    key: K,
    loc: BlobLoc,
    prev: Option<usize>,
    next: Option<usize>,
}

struct Segment {
    id: u32,
    path: PathBuf,
    file: File,
    write_pos: u64,
    live_bytes: u64,
}

/// Byte-bounded, disk-backed LRU cache using a segmented append log and an
/// O(1) arena-backed doubly-linked list index in RAM.
///
/// Eviction enforces `used_bytes() <= budget_bytes()` strictly on every insert
/// or update. Dead segments are deleted as soon as their `live_bytes` reach 0,
/// and fragmented segments are compacted automatically when disk overhead grows.
pub struct DiskLru<K: Eq + Hash + Clone> {
    dir: PathBuf,
    prefix: String,
    budget_bytes: u64,
    segment_target_bytes: u64,
    used_bytes: u64,
    total_disk_bytes: u64,
    next_seg_id: u32,
    active_seg_id: Option<u32>,
    segments: HashMap<u32, Segment>,
    map: HashMap<K, usize>,
    nodes: Vec<Option<LruNode<K>>>,
    free_slots: Vec<usize>,
    head: Option<usize>, // MRU
    tail: Option<usize>, // LRU
}

impl<K: Eq + Hash + Clone> DiskLru<K> {
    /// Open (and clean) a segmented disk-backed LRU in `dir` with exact byte budget.
    pub fn open(
        dir: impl AsRef<Path>,
        prefix: impl Into<String>,
        budget_bytes: u64,
    ) -> Result<Self, NvmeError> {
        let dir = dir.as_ref().to_path_buf();
        let prefix = prefix.into();
        fs::create_dir_all(&dir)?;

        // Clean up any leftover ephemeral segment files from prior runs.
        let seg_prefix = format!("{prefix}_seg_");
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else { continue };
            if name_str.starts_with(&seg_prefix) && name_str.ends_with(".log") {
                let _ = fs::remove_file(entry.path());
            }
        }

        let segment_target_bytes = compute_segment_target(budget_bytes);

        Ok(Self {
            dir,
            prefix,
            budget_bytes,
            segment_target_bytes,
            used_bytes: 0,
            total_disk_bytes: 0,
            next_seg_id: 1,
            active_seg_id: None,
            segments: HashMap::new(),
            map: HashMap::new(),
            nodes: Vec::new(),
            free_slots: Vec::new(),
            head: None,
            tail: None,
        })
    }

    /// Configured exact byte budget.
    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    /// Exact sum of live blob payload bytes currently stored.
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Total on-disk bytes across all currently open segment files.
    pub fn disk_bytes(&self) -> u64 {
        self.total_disk_bytes
    }

    /// Number of live cached entries.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Check presence without updating recency.
    pub fn contains_key(&self, key: &K) -> bool {
        self.map.contains_key(key)
    }

    /// Fetch a blob by key, promoting it to MRU on hit.
    pub fn get(&mut self, key: &K) -> Result<Option<Vec<u8>>, NvmeError> {
        let Some(&idx) = self.map.get(key) else {
            return Ok(None);
        };
        let loc = self.nodes[idx].as_ref().expect("live lru slot").loc;
        let seg = self.segments.get(&loc.seg_id).ok_or_else(|| {
            NvmeError::Corrupt(format!("missing lru segment {}", loc.seg_id))
        })?;

        let mut buf = vec![0u8; loc.len as usize];
        if loc.len > 0 {
            read_exact_at_pos(&seg.file, loc.offset, &mut buf)?;
        }

        self.move_to_front(idx);
        Ok(Some(buf))
    }

    /// Insert or update a blob under `key`, evicting LRU entries as needed so
    /// `used_bytes() <= budget_bytes()` always holds.
    ///
    /// Returns `Ok(true)` if the blob was stored, or `Ok(false)` if the budget
    /// is `0` or the blob alone exceeds `budget_bytes`.
    pub fn put(&mut self, key: K, blob: &[u8]) -> Result<bool, NvmeError> {
        let len_u32 = u32::try_from(blob.len()).map_err(|_| {
            NvmeError::InvalidConfig(format!("lru blob exceeds u32::MAX ({} bytes)", blob.len()))
        })?;
        let len = len_u32 as u64;

        if self.budget_bytes == 0 || len > self.budget_bytes {
            self.remove(&key);
            return Ok(false);
        }

        // Remove any previous value for `key` first so its space is reclaimed
        // before deciding whether anything else must be evicted.
        if self.map.contains_key(&key) {
            self.remove(&key);
        }

        while self.used_bytes.saturating_add(len) > self.budget_bytes {
            if !self.evict_tail() {
                break;
            }
        }

        let loc = self.append_blob(blob, len_u32)?;
        self.insert_front(key, loc);
        self.used_bytes += len;

        self.maybe_compact()?;
        Ok(true)
    }

    /// Remove a specific key from the LRU if present.
    pub fn remove(&mut self, key: &K) -> bool {
        let Some(idx) = self.map.remove(key) else {
            return false;
        };
        let node = self.unlink_and_free(idx);
        self.release_loc(node.loc);
        true
    }

    /// Remove all entries and delete all segment files.
    pub fn clear(&mut self) {
        self.map.clear();
        self.nodes.clear();
        self.free_slots.clear();
        self.head = None;
        self.tail = None;
        self.used_bytes = 0;
        self.total_disk_bytes = 0;
        self.active_seg_id = None;
        for (_, seg) in self.segments.drain() {
            drop(seg.file);
            let _ = fs::remove_file(&seg.path);
        }
    }

    fn append_blob(&mut self, blob: &[u8], len: u32) -> Result<BlobLoc, NvmeError> {
        let need_new_seg = match self.active_seg_id.and_then(|id| self.segments.get(&id)) {
            None => true,
            Some(seg) => {
                seg.write_pos > 0
                    && seg.write_pos.saturating_add(len as u64) > self.segment_target_bytes
            }
        };

        if need_new_seg {
            self.roll_segment()?;
        }

        let seg_id = self.active_seg_id.expect("active segment initialized");
        let seg = self.segments.get_mut(&seg_id).expect("active segment present");
        let offset = seg.write_pos;
        if !blob.is_empty() {
            seg.file.seek(SeekFrom::Start(offset))?;
            seg.file.write_all(blob)?;
        }
        seg.write_pos += len as u64;
        seg.live_bytes += len as u64;
        self.total_disk_bytes += len as u64;

        Ok(BlobLoc { seg_id, offset, len })
    }

    fn roll_segment(&mut self) -> Result<(), NvmeError> {
        // If the previous active segment already has 0 live bytes, delete it now.
        if let Some(old_id) = self.active_seg_id.take() {
            self.reap_if_dead(old_id);
        }

        let id = self.next_seg_id;
        self.next_seg_id = self.next_seg_id.wrapping_add(1).max(1);
        let path = self.dir.join(format!("{}_seg_{id:08x}.log", self.prefix));
        let file = OpenOptions::new().create(true).read(true).write(true).truncate(true).open(&path)?;

        self.segments.insert(id, Segment { id, path, file, write_pos: 0, live_bytes: 0 });
        self.active_seg_id = Some(id);
        Ok(())
    }

    fn release_loc(&mut self, loc: BlobLoc) {
        self.used_bytes = self.used_bytes.saturating_sub(loc.len as u64);
        if let Some(seg) = self.segments.get_mut(&loc.seg_id) {
            seg.live_bytes = seg.live_bytes.saturating_sub(loc.len as u64);
        }
        if self.active_seg_id != Some(loc.seg_id) {
            self.reap_if_dead(loc.seg_id);
        }
    }

    fn reap_if_dead(&mut self, seg_id: u32) {
        let is_dead = self.segments.get(&seg_id).is_some_and(|s| s.live_bytes == 0);
        if is_dead {
            if let Some(seg) = self.segments.remove(&seg_id) {
                self.total_disk_bytes = self.total_disk_bytes.saturating_sub(seg.write_pos);
                drop(seg.file);
                let _ = fs::remove_file(&seg.path);
            }
        }
    }

    fn maybe_compact(&mut self) -> Result<(), NvmeError> {
        let compact_trigger = self
            .budget_bytes
            .saturating_mul(2)
            .max(self.segment_target_bytes.saturating_mul(4));
        if self.total_disk_bytes <= compact_trigger {
            return Ok(());
        }

        // Pick the non-active segment with the lowest live ratio (< 50% live).
        let victim_id = self
            .segments
            .values()
            .filter(|s| Some(s.id) != self.active_seg_id && s.write_pos > 0)
            .filter(|s| s.live_bytes.saturating_mul(2) < s.write_pos)
            .min_by(|a, b| {
                let ra = (a.live_bytes as f64) / (a.write_pos as f64);
                let rb = (b.live_bytes as f64) / (b.write_pos as f64);
                ra.total_cmp(&rb).then_with(|| a.id.cmp(&b.id))
            })
            .map(|s| s.id);

        let Some(victim_id) = victim_id else {
            return Ok(());
        };

        // Collect all live node indices pointing into `victim_id`.
        let mut live_indices = Vec::new();
        let mut cur = self.head;
        while let Some(idx) = cur {
            let node = self.nodes[idx].as_ref().expect("live lru slot");
            if node.loc.seg_id == victim_id {
                live_indices.push(idx);
            }
            cur = node.next;
        }

        for idx in live_indices {
            let old_loc = self.nodes[idx].as_ref().expect("live lru slot").loc;
            let mut buf = vec![0u8; old_loc.len as usize];
            if old_loc.len > 0 {
                let seg = self.segments.get(&victim_id).expect("victim segment present");
                read_exact_at_pos(&seg.file, old_loc.offset, &mut buf)?;
            }
            let new_loc = self.append_blob(&buf, old_loc.len)?;
            if let Some(node) = self.nodes[idx].as_mut() {
                node.loc = new_loc;
            }
            if let Some(seg) = self.segments.get_mut(&victim_id) {
                seg.live_bytes = seg.live_bytes.saturating_sub(old_loc.len as u64);
            }
        }

        self.reap_if_dead(victim_id);
        Ok(())
    }

    fn insert_front(&mut self, key: K, loc: BlobLoc) {
        let idx = if let Some(slot) = self.free_slots.pop() {
            slot
        } else {
            self.nodes.push(None);
            self.nodes.len() - 1
        };

        let old_head = self.head;
        self.nodes[idx] = Some(LruNode { key: key.clone(), loc, prev: None, next: old_head });
        if let Some(h) = old_head {
            self.nodes[h].as_mut().expect("head slot").prev = Some(idx);
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
        self.map.insert(key, idx);
    }

    fn move_to_front(&mut self, idx: usize) {
        if self.head == Some(idx) {
            return;
        }
        let (prev, next) = {
            let node = self.nodes[idx].as_ref().expect("live lru slot");
            (node.prev, node.next)
        };

        if let Some(p) = prev {
            self.nodes[p].as_mut().expect("prev slot").next = next;
        }
        if let Some(n) = next {
            self.nodes[n].as_mut().expect("next slot").prev = prev;
        } else {
            self.tail = prev;
        }

        let old_head = self.head;
        {
            let node = self.nodes[idx].as_mut().expect("live lru slot");
            node.prev = None;
            node.next = old_head;
        }
        if let Some(h) = old_head {
            self.nodes[h].as_mut().expect("head slot").prev = Some(idx);
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
    }

    fn evict_tail(&mut self) -> bool {
        let Some(tail_idx) = self.tail else {
            return false;
        };
        let node = self.unlink_and_free(tail_idx);
        self.map.remove(&node.key);
        self.release_loc(node.loc);
        true
    }

    fn unlink_and_free(&mut self, idx: usize) -> LruNode<K> {
        let node = self.nodes[idx].take().expect("live lru slot");
        match node.prev {
            Some(p) => self.nodes[p].as_mut().expect("prev slot").next = node.next,
            None => self.head = node.next,
        }
        match node.next {
            Some(n) => self.nodes[n].as_mut().expect("next slot").prev = node.prev,
            None => self.tail = node.prev,
        }
        self.free_slots.push(idx);
        node
    }
}

fn compute_segment_target(budget_bytes: u64) -> u64 {
    if budget_bytes == 0 {
        return LRU_MIN_SEGMENT_BYTES;
    }
    let quarter = budget_bytes / 4;
    if budget_bytes < LRU_MIN_SEGMENT_BYTES {
        budget_bytes.max(512)
    } else {
        quarter.clamp(LRU_MIN_SEGMENT_BYTES, LRU_MAX_SEGMENT_BYTES)
    }
}

// ============================================================================
// 2. Persistent Pareto-Pinned Hot Contract Store (`PinnedStore`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PinnedLoc {
    offset: u64,
    len: u32,
    ptr: PackPtr,
}

#[derive(Debug)]
struct PinnedContract {
    depth: PackDepth,
    entries: HashMap<u32, PinnedLoc>,
    bytes: u64,
}

impl Default for PinnedContract {
    fn default() -> Self {
        Self {
            depth: PackDepth::D0,
            entries: HashMap::new(),
            bytes: 0,
        }
    }
}

fn pinned_record_checksum(owner: B256, depth: PackDepth, prefix: u32, blob: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(owner.as_slice());
    h.update(&[depth as u8]);
    h.update(&prefix.to_le_bytes());
    h.update(blob);
    *h.finalize().as_bytes()
}

/// Persistent local store of zstd-compressed bottom storage subtrees for
/// Pareto-pinned contracts, backed by `pinned.db` and an atomic `pinned.idx`
/// checksummed with BLAKE3.
pub struct PinnedStore {
    db_path: PathBuf,
    idx_path: PathBuf,
    db_file: File,
    write_pos: u64,
    contracts: HashMap<B256, PinnedContract>,
    used_bytes: u64,
    dirty: bool,
}

impl PinnedStore {
    /// Open or initialize `pinned.db` + `pinned.idx` inside `dir`.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, NvmeError> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;

        let db_path = dir.join("pinned.db");
        let idx_path = dir.join("pinned.idx");

        let db_file = OpenOptions::new().create(true).read(true).write(true).open(&db_path)?;

        if !idx_path.exists() {
            // Fresh or wiped index: truncate data file to 0 cleanly.
            db_file.set_len(0)?;
            db_file.sync_all()?;
            return Ok(Self {
                db_path,
                idx_path,
                db_file,
                write_pos: 0,
                contracts: HashMap::new(),
                used_bytes: 0,
                dirty: false,
            });
        }

        let actual_db_len = db_file.metadata()?.len();
        let (db_file_len, contracts, used_bytes) = load_pinned_index(&idx_path, actual_db_len)?;

        // Discard any uncommitted trailing bytes from an interrupted append.
        if actual_db_len > db_file_len {
            db_file.set_len(db_file_len)?;
            db_file.sync_all()?;
        }

        Ok(Self {
            db_path,
            idx_path,
            db_file,
            write_pos: db_file_len,
            contracts,
            used_bytes,
            dirty: false,
        })
    }

    /// Exact sum of zstd payload bytes across all currently pinned subtrees.
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Total on-disk bytes occupied by `pinned.db` (including framing/dead space).
    pub fn disk_bytes(&self) -> u64 {
        self.write_pos
    }

    /// Number of currently pinned contracts.
    pub fn pinned_count(&self) -> usize {
        self.contracts.len()
    }

    /// Whether `owner` is currently pinned.
    pub fn is_pinned(&self, owner: B256) -> bool {
        self.contracts.contains_key(&owner)
    }

    /// Stored payload bytes for a pinned contract (`0` if unpinned or empty).
    pub fn contract_bytes(&self, owner: B256) -> u64 {
        self.contracts.get(&owner).map_or(0, |c| c.bytes)
    }

    /// Sorted list of all currently pinned contract owners.
    pub fn pinned_owners(&self) -> Vec<B256> {
        let mut owners: Vec<B256> = self.contracts.keys().copied().collect();
        owners.sort();
        owners
    }

    /// Pin (or replace) a contract with its complete set of `(prefix, zstd_blob)`
    /// bottom subtrees, persisting the index atomically.
    ///
    /// Returns the total payload bytes stored for `owner`.
    pub fn pin_contract<I, B>(&mut self, owner: B256, entries: I) -> Result<u64, NvmeError>
    where
        I: IntoIterator<Item = (u32, B)>,
        B: AsRef<[u8]>,
    {
        self.pin_contract_tagged(
            owner,
            PackDepth::D0,
            entries.into_iter().map(|(prefix, b)| (prefix, PackPtr::EMPTY, b)),
        )
    }

    /// Pin (or replace) a contract with explicit [`PackDepth`] and authoritative
    /// [`PackPtr`] tags for coherence verification against Tier 2 S3.
    pub fn pin_contract_tagged<I, B>(
        &mut self,
        owner: B256,
        depth: PackDepth,
        entries: I,
    ) -> Result<u64, NvmeError>
    where
        I: IntoIterator<Item = (u32, PackPtr, B)>,
        B: AsRef<[u8]>,
    {
        let mut new_contract = PinnedContract {
            depth,
            entries: HashMap::new(),
            bytes: 0,
        };
        for (prefix, ptr, blob_ref) in entries {
            let blob = blob_ref.as_ref();
            let loc = self.append_record(owner, depth, prefix, ptr, blob)?;
            if let Some(prev) = new_contract.entries.insert(prefix, loc) {
                new_contract.bytes = new_contract.bytes.saturating_sub(prev.len as u64);
            }
            new_contract.bytes += loc.len as u64;
        }

        if let Some(old) = self.contracts.insert(owner, new_contract) {
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
        }
        let stored = self.contracts[&owner].bytes;
        self.used_bytes += stored;
        self.dirty = true;

        self.maybe_compact()?;
        self.flush()?;
        Ok(stored)
    }

    /// Unpin a contract and release its entries, persisting the updated index
    /// BEFORE truncating `pinned.db` (crash-safe ordering).
    ///
    /// Returns the number of payload bytes freed (`0` if not pinned).
    pub fn unpin_contract(&mut self, owner: B256) -> Result<u64, NvmeError> {
        let Some(old) = self.contracts.remove(&owner) else {
            return Ok(0);
        };
        self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
        self.dirty = true;

        if self.used_bytes == 0 && self.write_pos > 0 {
            self.write_pos = 0;
            self.flush()?;
            self.db_file.set_len(0)?;
            self.db_file.sync_all()?;
        } else {
            self.maybe_compact()?;
            self.flush()?;
        }
        Ok(old.bytes)
    }

    /// Fetch a pinned subtree blob by `(owner, prefix)`, verifying its keyed BLAKE3 checksum.
    pub fn get(&self, owner: B256, prefix: u32) -> Result<Option<Vec<u8>>, NvmeError> {
        let Some(contract) = self.contracts.get(&owner) else {
            return Ok(None);
        };
        self.get_for_depth(owner, contract.depth, prefix).map(|o| o.map(|(_, b)| b))
    }

    /// Fetch a pinned subtree blob by `(owner, depth, prefix)`, returning its stored
    /// [`PackPtr`] tag alongside the checksum-verified payload.
    pub fn get_for_depth(
        &self,
        owner: B256,
        depth: PackDepth,
        prefix: u32,
    ) -> Result<Option<(PackPtr, Vec<u8>)>, NvmeError> {
        let Some(contract) = self.contracts.get(&owner) else {
            return Ok(None);
        };
        if contract.depth != depth {
            return Ok(None);
        }
        let Some(&loc) = contract.entries.get(&prefix) else {
            return Ok(None);
        };

        let total = RECORD_CHECKSUM_LEN + (loc.len as usize);
        let mut buf = vec![0u8; total];
        read_exact_at_pos(&self.db_file, loc.offset, &mut buf)?;

        let expected = &buf[..RECORD_CHECKSUM_LEN];
        let payload = &buf[RECORD_CHECKSUM_LEN..];
        let actual = pinned_record_checksum(owner, depth, prefix, payload);
        if &actual != expected {
            return Err(NvmeError::Corrupt(format!(
                "pinned.db checksum mismatch for owner={owner} depth={depth:?} prefix={prefix:#x}"
            )));
        }

        Ok(Some((loc.ptr, payload.to_vec())))
    }

    /// Update a subtree in place if `owner` is currently pinned.
    pub fn put_if_pinned(
        &mut self,
        owner: B256,
        prefix: u32,
        blob: &[u8],
    ) -> Result<bool, NvmeError> {
        let Some(depth) = self.contracts.get(&owner).map(|c| c.depth) else {
            return Ok(false);
        };
        self.put_if_pinned_tagged(owner, depth, prefix, PackPtr::EMPTY, blob)
    }

    /// Update a subtree in place with authoritative [`PackPtr`] tag if `owner`
    /// is currently pinned at `depth`.
    pub fn put_if_pinned_tagged(
        &mut self,
        owner: B256,
        depth: PackDepth,
        prefix: u32,
        ptr: PackPtr,
        blob: &[u8],
    ) -> Result<bool, NvmeError> {
        let Some(cur_depth) = self.contracts.get(&owner).map(|c| c.depth) else {
            return Ok(false);
        };
        if cur_depth != depth {
            return Ok(false);
        }

        let loc = self.append_record(owner, depth, prefix, ptr, blob)?;
        let contract = self.contracts.get_mut(&owner).expect("pinned contract checked");
        if let Some(prev) = contract.entries.insert(prefix, loc) {
            contract.bytes = contract.bytes.saturating_sub(prev.len as u64);
            self.used_bytes = self.used_bytes.saturating_sub(prev.len as u64);
        }
        contract.bytes += loc.len as u64;
        self.used_bytes += loc.len as u64;
        self.dirty = true;

        self.maybe_compact()?;
        Ok(true)
    }

    /// Remove a single prefix entry from a pinned contract (e.g. when a storage
    /// subtree becomes empty and is tombstoned in a finalized epoch flush).
    pub fn remove_if_pinned(&mut self, owner: B256, prefix: u32) -> bool {
        let Some(contract) = self.contracts.get_mut(&owner) else {
            return false;
        };
        if let Some(prev) = contract.entries.remove(&prefix) {
            contract.bytes = contract.bytes.saturating_sub(prev.len as u64);
            self.used_bytes = self.used_bytes.saturating_sub(prev.len as u64);
            self.dirty = true;
            true
        } else {
            false
        }
    }

    /// Enforce a new pin byte budget (e.g. when `pin_budget_gib` is lowered on restart),
    /// dropping the lowest-scoring pinned contracts until `used_bytes <= new_budget_bytes`.
    ///
    /// When `new_budget_bytes == 0`, all pinned contracts are dropped.
    /// Updates `meta.pinned` in `contracts` and returns the dropped owners.
    pub fn apply_budget_change(
        &mut self,
        new_budget_bytes: u64,
        contracts: &mut HashMap<B256, ContractMeta>,
    ) -> Result<Vec<B256>, NvmeError> {
        // Reconcile `pinned` flags in metadata with actual on-disk pinned set first.
        for (owner, meta) in contracts.iter_mut() {
            meta.pinned = self.contracts.contains_key(owner);
        }

        if new_budget_bytes == 0 {
            let mut dropped = self.pinned_owners();
            dropped.sort_by(|a, b| {
                let sa = contracts.get(a).map_or(0.0, ContractMeta::pin_score);
                let sb = contracts.get(b).map_or(0.0, ContractMeta::pin_score);
                sa.total_cmp(&sb).then_with(|| a.cmp(b))
            });
            for owner in &dropped {
                self.contracts.remove(owner);
                if let Some(meta) = contracts.get_mut(owner) {
                    meta.pinned = false;
                }
            }
            self.used_bytes = 0;
            if self.write_pos > 0 {
                self.write_pos = 0;
                self.dirty = true;
                self.flush()?;
                self.db_file.set_len(0)?;
                self.db_file.sync_all()?;
            } else if !dropped.is_empty() || self.dirty {
                self.dirty = true;
                self.flush()?;
            }
            return Ok(dropped);
        }

        if self.used_bytes <= new_budget_bytes {
            return Ok(Vec::new());
        }

        // Rank pinned contracts from lowest score to highest score.
        let mut ranked: Vec<(B256, f64)> = self
            .contracts
            .keys()
            .map(|owner| {
                let score = contracts.get(owner).map_or(0.0, ContractMeta::pin_score);
                (*owner, score)
            })
            .collect();
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let mut dropped = Vec::new();
        for (owner, _) in ranked {
            if self.used_bytes <= new_budget_bytes {
                break;
            }
            if let Some(old) = self.contracts.remove(&owner) {
                self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
                if let Some(meta) = contracts.get_mut(&owner) {
                    meta.pinned = false;
                }
                dropped.push(owner);
                self.dirty = true;
            }
        }

        if self.used_bytes == 0 && self.write_pos > 0 {
            self.write_pos = 0;
            self.dirty = true;
            self.flush()?;
            self.db_file.set_len(0)?;
            self.db_file.sync_all()?;
            return Ok(dropped);
        } else if !dropped.is_empty() {
            self.compact()?;
            return Ok(dropped);
        }

        if self.dirty {
            self.flush()?;
        }
        Ok(dropped)
    }

    /// Persist `pinned.db` and atomically write `pinned.idx`.
    pub fn flush(&mut self) -> Result<(), NvmeError> {
        self.db_file.sync_all()?;
        let encoded = encode_pinned_index(self.write_pos, &self.contracts);
        atomic_write(&self.idx_path, &encoded)?;
        self.dirty = false;
        Ok(())
    }

    /// Rewrite `pinned.db` keeping only live entries and atomically swap both
    /// `pinned.db` and `pinned.idx`.
    pub fn compact(&mut self) -> Result<(), NvmeError> {
        let tmp_db = tmp_path_for(&self.db_path);
        let mut new_file =
            OpenOptions::new().create(true).read(true).write(true).truncate(true).open(&tmp_db)?;
        let mut new_pos: u64 = 0;
        let mut new_contracts: HashMap<B256, PinnedContract> =
            HashMap::with_capacity(self.contracts.len());

        let mut owners: Vec<B256> = self.contracts.keys().copied().collect();
        owners.sort();

        for owner in owners {
            let old_contract = &self.contracts[&owner];
            let mut new_c = PinnedContract {
                depth: old_contract.depth,
                entries: HashMap::with_capacity(old_contract.entries.len()),
                bytes: 0,
            };
            let mut prefixes: Vec<u32> = old_contract.entries.keys().copied().collect();
            prefixes.sort();

            for prefix in prefixes {
                let loc = old_contract.entries[&prefix];
                let total = RECORD_CHECKSUM_LEN + (loc.len as usize);
                let mut buf = vec![0u8; total];
                read_exact_at_pos(&self.db_file, loc.offset, &mut buf)?;
                new_file.write_all(&buf)?;
                new_c.entries.insert(prefix, PinnedLoc { offset: new_pos, len: loc.len, ptr: loc.ptr });
                new_c.bytes += loc.len as u64;
                new_pos += total as u64;
            }
            new_contracts.insert(owner, new_c);
        }

        new_file.sync_all()?;
        drop(new_file);
        fs::rename(&tmp_db, &self.db_path)?;

        self.db_file = OpenOptions::new().read(true).write(true).open(&self.db_path)?;
        self.write_pos = new_pos;
        self.contracts = new_contracts;

        let encoded = encode_pinned_index(self.write_pos, &self.contracts);
        atomic_write(&self.idx_path, &encoded)?;
        self.dirty = false;
        Ok(())
    }

    fn append_record(
        &mut self,
        owner: B256,
        depth: PackDepth,
        prefix: u32,
        ptr: PackPtr,
        blob: &[u8],
    ) -> Result<PinnedLoc, NvmeError> {
        let len = u32::try_from(blob.len()).map_err(|_| {
            NvmeError::InvalidConfig(format!("pinned blob exceeds u32::MAX ({} bytes)", blob.len()))
        })?;
        let hash = pinned_record_checksum(owner, depth, prefix, blob);
        let offset = self.write_pos;
        self.db_file.seek(SeekFrom::Start(offset))?;
        self.db_file.write_all(&hash)?;
        if !blob.is_empty() {
            self.db_file.write_all(blob)?;
        }
        self.write_pos += (RECORD_CHECKSUM_LEN + blob.len()) as u64;
        Ok(PinnedLoc { offset, len, ptr })
    }

    fn maybe_compact(&mut self) -> Result<(), NvmeError> {
        let live_with_framing = self.used_bytes.saturating_add(
            (self.contracts.values().map(|c| c.entries.len() as u64).sum::<u64>())
                .saturating_mul(RECORD_CHECKSUM_LEN as u64),
        );
        if self.write_pos > PINNED_COMPACT_MIN_BYTES
            && self.write_pos > live_with_framing.saturating_mul(2)
        {
            self.compact()?;
        }
        Ok(())
    }
}

impl Drop for PinnedStore {
    fn drop(&mut self) {
        if self.dirty {
            let _ = self.flush();
        }
    }
}

fn encode_pinned_index(db_file_len: u64, contracts: &HashMap<B256, PinnedContract>) -> Vec<u8> {
    let mut owners: Vec<B256> = contracts.keys().copied().collect();
    owners.sort();

    let total_entries: usize = contracts.values().map(|c| c.entries.len()).sum();
    let mut out = Vec::with_capacity(20 + owners.len() * 37 + total_entries * 28 + 32);
    out.extend_from_slice(&PINNED_INDEX_MAGIC);
    out.extend_from_slice(&PINNED_INDEX_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&db_file_len.to_le_bytes());
    out.extend_from_slice(&(owners.len() as u32).to_le_bytes());

    for owner in owners {
        let c = &contracts[&owner];
        out.extend_from_slice(owner.as_slice());
        out.push(c.depth as u8);
        out.extend_from_slice(&(c.entries.len() as u32).to_le_bytes());
        let mut prefixes: Vec<u32> = c.entries.keys().copied().collect();
        prefixes.sort();
        for prefix in prefixes {
            let loc = c.entries[&prefix];
            out.extend_from_slice(&prefix.to_le_bytes());
            out.extend_from_slice(&loc.offset.to_le_bytes());
            out.extend_from_slice(&loc.len.to_le_bytes());
            out.extend_from_slice(&loc.ptr.pack_id.to_le_bytes());
            out.extend_from_slice(&loc.ptr.offset.to_le_bytes());
            out.extend_from_slice(&loc.ptr.len.to_le_bytes());
        }
    }

    let hash = blake3::hash(&out);
    out.extend_from_slice(hash.as_bytes());
    out
}

fn load_pinned_index(
    idx_path: &Path,
    actual_db_len: u64,
) -> Result<(u64, HashMap<B256, PinnedContract>, u64), NvmeError> {
    let raw = fs::read(idx_path)?;
    if raw.len() < 20 + 32 {
        return Err(NvmeError::Corrupt(format!("pinned.idx truncated ({} bytes)", raw.len())));
    }

    let body_len = raw.len() - 32;
    let body = &raw[..body_len];
    let stored_hash = &raw[body_len..];
    if blake3::hash(body).as_bytes() != stored_hash {
        return Err(NvmeError::Corrupt("pinned.idx blake3 checksum mismatch".into()));
    }

    let mut pos = 0usize;
    if &body[pos..pos + 4] != PINNED_INDEX_MAGIC.as_slice() {
        return Err(NvmeError::Corrupt("pinned.idx bad magic".into()));
    }
    pos += 4;

    let version = u16::from_le_bytes([body[pos], body[pos + 1]]);
    if version != PINNED_INDEX_VERSION {
        return Err(NvmeError::Corrupt(format!("pinned.idx unsupported version {version}")));
    }
    pos += 4; // version (2) + reserved (2)

    let db_file_len = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap());
    pos += 8;
    if db_file_len > actual_db_len {
        return Err(NvmeError::Corrupt(format!(
            "pinned.idx expects pinned.db len {db_file_len}, actual {actual_db_len}"
        )));
    }

    let contract_count = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;

    let max_possible_contracts = (body.len() - pos) / 37;
    if contract_count > max_possible_contracts {
        return Err(NvmeError::Corrupt(format!(
            "pinned.idx contract_count {contract_count} exceeds body bounds"
        )));
    }

    let mut contracts = HashMap::with_capacity(contract_count);
    let mut used_bytes: u64 = 0;

    for _ in 0..contract_count {
        if pos + 37 > body.len() {
            return Err(NvmeError::Corrupt("pinned.idx truncated contract header".into()));
        }
        let owner = B256::from_slice(&body[pos..pos + 32]);
        pos += 32;
        let depth = PackDepth::from_u8(body[pos])
            .map_err(|e| NvmeError::Corrupt(format!("pinned.idx bad depth: {e}")))?;
        pos += 1;
        let entry_count = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;

        let needed = entry_count
            .checked_mul(28)
            .ok_or_else(|| NvmeError::Corrupt("pinned.idx entry_count overflow".into()))?;
        if pos + needed > body.len() {
            return Err(NvmeError::Corrupt("pinned.idx truncated entry table".into()));
        }

        let mut c = PinnedContract {
            depth,
            entries: HashMap::with_capacity(entry_count),
            bytes: 0,
        };
        for _ in 0..entry_count {
            let prefix = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap());
            let offset = u64::from_le_bytes(body[pos + 4..pos + 12].try_into().unwrap());
            let len = u32::from_le_bytes(body[pos + 12..pos + 16].try_into().unwrap());
            let pack_id = u32::from_le_bytes(body[pos + 16..pos + 20].try_into().unwrap());
            let ptr_offset = u32::from_le_bytes(body[pos + 20..pos + 24].try_into().unwrap());
            let ptr_len = u32::from_le_bytes(body[pos + 24..pos + 28].try_into().unwrap());
            pos += 28;

            let end = offset
                .checked_add(RECORD_CHECKSUM_LEN as u64)
                .and_then(|v| v.checked_add(len as u64))
                .ok_or_else(|| NvmeError::Corrupt("pinned.idx entry offset overflow".into()))?;
            if end > db_file_len {
                return Err(NvmeError::Corrupt(format!(
                    "pinned.idx entry out of bounds ({end} > {db_file_len})"
                )));
            }

            c.entries.insert(
                prefix,
                PinnedLoc {
                    offset,
                    len,
                    ptr: PackPtr { pack_id, offset: ptr_offset, len: ptr_len },
                },
            );
            c.bytes += len as u64;
        }
        used_bytes += c.bytes;
        contracts.insert(owner, c);
    }

    if pos != body.len() {
        return Err(NvmeError::Corrupt("pinned.idx trailing garbage".into()));
    }

    Ok((db_file_len, contracts, used_bytes))
}

// ============================================================================
// 3. EWMA Miss-Density Tracker & Pareto Rebalance Planner (`PinPlanner`)
// ============================================================================

/// Action plan emitted by [`PinPlanner::plan_rebalance`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RebalancePlan {
    pub promote: Vec<B256>,
    pub demote: Vec<B256>,
}

/// Stateless EWMA miss-density tracker and Pareto contract-pinning planner
/// (`docs/origin-spec.md` §5.2, §9).
pub struct PinPlanner;

impl PinPlanner {
    /// Decay `meta.ewma_misses` forward from `meta.ewma_last_block` to `block`
    /// using `decay = 0.5_f64.powf(delta_blocks / half_life)`.
    pub fn decay_ewma(meta: &mut ContractMeta, block: u64, half_life_blocks: u64) {
        if block > meta.ewma_last_block {
            if meta.ewma_misses > 0.0 {
                if half_life_blocks == 0 {
                    meta.ewma_misses = 0.0;
                } else {
                    let delta = (block - meta.ewma_last_block) as f64;
                    let decay = 0.5_f64.powf(delta / (half_life_blocks as f64));
                    meta.ewma_misses *= decay;
                }
            }
            meta.ewma_last_block = block;
        }
    }

    /// Decay all contracts' EWMA counters to `block` (e.g. at an epoch boundary).
    pub fn decay_all(
        contracts: &mut HashMap<B256, ContractMeta>,
        block: u64,
        half_life_blocks: u64,
    ) {
        for meta in contracts.values_mut() {
            Self::decay_ewma(meta, block, half_life_blocks);
        }
    }

    /// Record one storage subtree miss for `meta` at `block`.
    pub fn record_miss(meta: &mut ContractMeta, block: u64, half_life_blocks: u64) {
        Self::record_misses(meta, block, 1.0, half_life_blocks);
    }

    /// Record `count` storage subtree misses for `meta` at `block`.
    pub fn record_misses(meta: &mut ContractMeta, block: u64, count: f64, half_life_blocks: u64) {
        Self::decay_ewma(meta, block, half_life_blocks);
        meta.ewma_misses += count;
    }

    /// Compute the next set of contracts to promote into and demote out of
    /// `PinnedStore`, ranking strictly by `ContractMeta::pin_score()`.
    ///
    /// Honors:
    /// - `pin_budget_gib == 0.0` (disables pinning; demotes all pinned contracts),
    /// - `pin_promote_min_misses` (cold eligibility floor),
    /// - `pin_hysteresis` (required score multiplier over every evicted pinned contract),
    /// - `pin_max_concurrent_jobs` (cap on promotions per rebalance).
    pub fn plan_rebalance(
        cfg: &NvmeConfig,
        contracts: &HashMap<B256, ContractMeta>,
        used_pin_bytes: u64,
    ) -> RebalancePlan {
        let budget_bytes = gib_to_bytes(cfg.pin_budget_gib);

        // Gather currently pinned contracts sorted ascending by score (lowest first).
        let mut pinned: Vec<(B256, ContractMeta)> =
            contracts.iter().filter(|(_, m)| m.pinned).map(|(&k, &m)| (k, m)).collect();
        pinned.sort_by(|a, b| a.1.pin_score().total_cmp(&b.1.pin_score()).then_with(|| a.0.cmp(&b.0)));

        // Pinning disabled: demote everything currently pinned.
        if budget_bytes == 0 {
            return RebalancePlan {
                promote: Vec::new(),
                demote: pinned.into_iter().map(|(owner, _)| owner).collect(),
            };
        }

        let mut plan = RebalancePlan::default();
        let mut sim_used = used_pin_bytes;

        // First, if currently over budget, shed the lowest-scoring pinned contracts.
        while sim_used > budget_bytes && !pinned.is_empty() {
            let (owner, meta) = pinned.remove(0);
            plan.demote.push(owner);
            sim_used = if pinned.is_empty() {
                0
            } else {
                sim_used.saturating_sub(meta.approx_zstd_bytes)
            };
        }

        if cfg.pin_max_concurrent_jobs == 0 {
            return plan;
        }

        // Gather eligible unpinned promotion candidates sorted descending by score.
        let mut candidates: Vec<(B256, ContractMeta)> = contracts
            .iter()
            .filter(|(_, m)| {
                !m.pinned
                    && m.ewma_misses >= cfg.pin_promote_min_misses
                    && m.approx_zstd_bytes <= budget_bytes
                    && m.pin_score() > 0.0
                    && m.pin_score().is_finite()
            })
            .map(|(&k, &m)| (k, m))
            .collect();
        candidates.sort_by(|a, b| {
            b.1.pin_score().total_cmp(&a.1.pin_score()).then_with(|| a.0.cmp(&b.0))
        });

        let hysteresis = if cfg.pin_hysteresis.is_finite() && cfg.pin_hysteresis > 0.0 {
            cfg.pin_hysteresis
        } else {
            1.0
        };

        for (cand_owner, cand_meta) in candidates {
            if plan.promote.len() >= cfg.pin_max_concurrent_jobs {
                break;
            }
            let cand_size = cand_meta.approx_zstd_bytes;
            let cand_score = cand_meta.pin_score();

            // Free pin budget available: promote without eviction.
            if sim_used.saturating_add(cand_size) <= budget_bytes {
                plan.promote.push(cand_owner);
                sim_used = sim_used.saturating_add(cand_size);
                continue;
            }

            // Otherwise, find the minimal lowest-scoring victim prefix in `pinned`
            // where `cand_score >= victim.score * hysteresis` for every evicted victim.
            let mut freed: u64 = 0;
            let mut evict_count: usize = 0;
            let mut feasible = false;

            for (_, victim_meta) in &pinned {
                let required = victim_meta.pin_score() * hysteresis;
                if cand_score < required {
                    break;
                }
                evict_count += 1;
                freed = freed.saturating_add(victim_meta.approx_zstd_bytes);
                let remaining = if evict_count == pinned.len() {
                    0
                } else {
                    sim_used.saturating_sub(freed)
                };
                if remaining.saturating_add(cand_size) <= budget_bytes {
                    feasible = true;
                    break;
                }
            }

            if feasible {
                let evicted: Vec<_> = pinned.drain(..evict_count).collect();
                for (owner, _) in evicted {
                    plan.demote.push(owner);
                }
                let remaining = if pinned.is_empty() { 0 } else { sim_used.saturating_sub(freed) };
                sim_used = remaining.saturating_add(cand_size);
                plan.promote.push(cand_owner);
            }
        }

        plan
    }
}

// ============================================================================
// 4. Unified Tier 1 Local NVMe Store (`NvmeTier`)
// ============================================================================

/// Runtime statistics snapshot for observability (`/healthz`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvmeStats {
    pub pinned_contracts: usize,
    pub pinned_bytes: u64,
    pub acct_lru_entries: usize,
    pub acct_lru_bytes: u64,
    pub cold_stor_lru_entries: usize,
    pub cold_stor_lru_bytes: u64,
    pub pinned_hits: u64,
    pub acct_lru_hits: u64,
    pub cold_stor_lru_hits: u64,
    pub misses: u64,
}

/// Unified Tier 1 Local NVMe engine combining:
/// - persistent Pareto-pinned hot contract store (`PinnedStore`),
/// - isolated account subtree LRU (`DiskLru<u32>`),
/// - isolated cold-storage subtree LRU (`DiskLru<StorageLruKey>`),
/// - EWMA miss-density metadata + `PinPlanner`.
///
/// Lock acquisition order (when holding more than one lock):
/// `pinned` -> `contracts` -> `acct_lru` -> `cold_stor_lru`.
pub struct NvmeTier {
    config: NvmeConfig,
    meta_path: PathBuf,
    pinned: Mutex<PinnedStore>,
    acct_lru: Mutex<DiskLru<u32>>,
    cold_stor_lru: Mutex<DiskLru<StorageLruKey>>,
    contracts: Mutex<HashMap<B256, ContractMeta>>,
    pinned_hits: AtomicU64,
    acct_lru_hits: AtomicU64,
    cold_stor_lru_hits: AtomicU64,
    misses: AtomicU64,
}

impl NvmeTier {
    /// Open or initialize the Tier 1 NVMe directory under `dir` with `config`.
    ///
    /// Persisted `pinned.db` + `meta.json` survive clean restarts. If
    /// `config.pin_budget_gib` was lowered since the previous run (or set to
    /// `0.0`), the lowest-scoring pinned contracts are dropped immediately.
    pub fn open(dir: impl AsRef<Path>, config: NvmeConfig) -> Result<Self, NvmeError> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;

        let meta_path = dir.join("meta.json");
        let mut contracts: HashMap<B256, ContractMeta> = if meta_path.exists() {
            match fs::read(&meta_path)
                .ok()
                .and_then(|raw| serde_json::from_slice(&raw).ok())
            {
                Some(parsed) => parsed,
                None => {
                    // NVMe is strictly a rebuildable cache: wipe corrupt meta.json on open.
                    let _ = fs::remove_file(&meta_path);
                    HashMap::new()
                }
            }
        } else {
            HashMap::new()
        };

        let mut pinned = match PinnedStore::open(dir) {
            Ok(p) => p,
            Err(NvmeError::Corrupt(_)) => {
                // Wipe torn/corrupt local pinned cache and rebuild cleanly from S3.
                let _ = fs::remove_file(dir.join("pinned.idx"));
                let _ = fs::remove_file(dir.join("pinned.db"));
                for meta in contracts.values_mut() {
                    meta.pinned = false;
                }
                PinnedStore::open(dir)?
            }
            Err(e) => return Err(e),
        };
        let pin_budget_bytes = gib_to_bytes(config.pin_budget_gib);
        let dropped = pinned.apply_budget_change(pin_budget_bytes, &mut contracts)?;

        // Ensure every surviving pinned contract has an entry in `contracts`.
        for owner in pinned.pinned_owners() {
            let bytes = pinned.contract_bytes(owner);
            let entry = contracts
                .entry(owner)
                .or_insert_with(|| ContractMeta::new(PackDepth::D0, 0, bytes));
            entry.pinned = true;
            if entry.approx_zstd_bytes == 0 && bytes > 0 {
                entry.approx_zstd_bytes = bytes;
            }
        }

        if !dropped.is_empty() {
            let encoded = serde_json::to_vec(&contracts)
                .map_err(|e| NvmeError::Corrupt(format!("serialize meta.json: {e}")))?;
            atomic_write(&meta_path, &encoded)?;
        }

        let acct_lru =
            DiskLru::open(dir.join("acct_lru"), "acct", gib_to_bytes(config.acct_lru_gib))?;
        let cold_stor_lru = DiskLru::open(
            dir.join("cold_stor_lru"),
            "stor",
            gib_to_bytes(config.cold_stor_lru_gib),
        )?;

        Ok(Self {
            config,
            meta_path,
            pinned: Mutex::new(pinned),
            acct_lru: Mutex::new(acct_lru),
            cold_stor_lru: Mutex::new(cold_stor_lru),
            contracts: Mutex::new(contracts),
            pinned_hits: AtomicU64::new(0),
            acct_lru_hits: AtomicU64::new(0),
            cold_stor_lru_hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    pub fn config(&self) -> &NvmeConfig {
        &self.config
    }

    /// Look up a zstd-compressed bottom subtree in Tier 1 NVMe, validating that
    /// its stored [`PackPtr`] tag matches `expected_ptr` and verifying integrity.
    ///
    /// Stale entries from an older S3 `PackPtr` are treated as misses so a
    /// reader can never observe pre-commit / pre-crash state.
    pub fn get_subtree_zstd_checked(
        &self,
        key: &SubtreeKey,
        expected_ptr: PackPtr,
    ) -> Result<Option<Vec<u8>>, NvmeError> {
        match *key {
            SubtreeKey::Account(prefix) => {
                let raw = self.acct_lru.lock().get(&prefix)?;
                match raw {
                    Some(framed) => match decode_tagged_lru_blob(&framed, expected_ptr) {
                        Ok(Some(blob)) => {
                            self.acct_lru_hits.fetch_add(1, Ordering::Relaxed);
                            Ok(Some(blob))
                        }
                        Ok(None) => {
                            self.misses.fetch_add(1, Ordering::Relaxed);
                            Ok(None)
                        }
                        Err(e) => {
                            self.acct_lru.lock().remove(&prefix);
                            Err(e)
                        }
                    },
                    None => {
                        self.misses.fetch_add(1, Ordering::Relaxed);
                        Ok(None)
                    }
                }
            }
            SubtreeKey::Storage { owner, depth, prefix } => {
                if let Some((ptr, blob)) = self.pinned.lock().get_for_depth(owner, depth, prefix)? {
                    if ptr == expected_ptr {
                        self.pinned_hits.fetch_add(1, Ordering::Relaxed);
                        return Ok(Some(blob));
                    }
                    self.misses.fetch_add(1, Ordering::Relaxed);
                    return Ok(None);
                }
                let lru_key = StorageLruKey { owner, depth, prefix };
                let raw = self.cold_stor_lru.lock().get(&lru_key)?;
                match raw {
                    Some(framed) => match decode_tagged_lru_blob(&framed, expected_ptr) {
                        Ok(Some(blob)) => {
                            self.cold_stor_lru_hits.fetch_add(1, Ordering::Relaxed);
                            Ok(Some(blob))
                        }
                        Ok(None) => {
                            self.misses.fetch_add(1, Ordering::Relaxed);
                            Ok(None)
                        }
                        Err(e) => {
                            self.cold_stor_lru.lock().remove(&lru_key);
                            Err(e)
                        }
                    },
                    None => {
                        self.misses.fetch_add(1, Ordering::Relaxed);
                        Ok(None)
                    }
                }
            }
        }
    }

    /// Insert or update a zstd-compressed bottom subtree in Tier 1 NVMe tagged
    /// with its authoritative [`PackPtr`] and checksummed for bit-rot protection.
    pub fn put_subtree_zstd_tagged(
        &self,
        key: SubtreeKey,
        ptr: PackPtr,
        blob: &[u8],
    ) -> Result<(), NvmeError> {
        match key {
            SubtreeKey::Account(prefix) => {
                let framed = encode_tagged_lru_blob(ptr, blob);
                self.acct_lru.lock().put(prefix, &framed)?;
            }
            SubtreeKey::Storage { owner, depth, prefix } => {
                let updated_pin =
                    self.pinned.lock().put_if_pinned_tagged(owner, depth, prefix, ptr, blob)?;
                if updated_pin {
                    self.cold_stor_lru.lock().remove(&StorageLruKey { owner, depth, prefix });
                } else {
                    let framed = encode_tagged_lru_blob(ptr, blob);
                    self.cold_stor_lru
                        .lock()
                        .put(StorageLruKey { owner, depth, prefix }, &framed)?;
                }
            }
        }
        Ok(())
    }

    /// Remove tracked contract metadata when a contract is deleted in Tier 2 S3.
    pub fn remove_contract_meta(&self, owner: &B256) {
        self.contracts.lock().remove(owner);
    }

    /// Pin a contract's complete bottom subtrees with explicit [`PackDepth`] and
    /// authoritative [`PackPtr`] tags, enforcing `pin_budget_gib`.
    pub fn pin_contract_tagged<I, B>(
        &self,
        owner: B256,
        depth: PackDepth,
        entries: I,
    ) -> Result<u64, NvmeError>
    where
        I: IntoIterator<Item = (u32, PackPtr, B)>,
        B: AsRef<[u8]>,
    {
        let budget = gib_to_bytes(self.config.pin_budget_gib);
        if budget == 0 {
            return Ok(0);
        }
        let collected: Vec<(u32, PackPtr, Vec<u8>)> =
            entries.into_iter().map(|(p, ptr, b)| (p, ptr, b.as_ref().to_vec())).collect();
        let incoming_bytes: u64 = collected.iter().map(|(_, _, b)| b.len() as u64).sum();
        let mut pinned = self.pinned.lock();
        let cur_other_bytes = pinned.used_bytes().saturating_sub(pinned.contract_bytes(owner));
        if cur_other_bytes.saturating_add(incoming_bytes) > budget {
            return Ok(0);
        }
        let stored = pinned.pin_contract_tagged(owner, depth, collected)?;
        let mut contracts = self.contracts.lock();
        let meta = contracts
            .entry(owner)
            .or_insert_with(|| ContractMeta::new(depth, 0, stored));
        meta.depth = depth;
        meta.pinned = true;
        if stored > 0 {
            meta.approx_zstd_bytes = stored;
        }
        Ok(stored)
    }

    /// Look up a zstd-compressed bottom subtree in Tier 1 NVMe.
    ///
    /// - Account subtrees consult `acct_lru`.
    /// - Storage subtrees consult `PinnedStore` first, then `cold_stor_lru`.
    pub fn get_subtree_zstd(&self, key: &SubtreeKey) -> Result<Option<Vec<u8>>, NvmeError> {
        match *key {
            SubtreeKey::Account(prefix) => {
                let hit = self.acct_lru.lock().get(&prefix)?;
                if hit.is_some() {
                    self.acct_lru_hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.misses.fetch_add(1, Ordering::Relaxed);
                }
                Ok(hit)
            }
            SubtreeKey::Storage { owner, depth, prefix } => {
                if let Some(blob) = self.pinned.lock().get(owner, prefix)? {
                    self.pinned_hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(Some(blob));
                }
                let hit = self.cold_stor_lru.lock().get(&StorageLruKey { owner, depth, prefix })?;
                if hit.is_some() {
                    self.cold_stor_lru_hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.misses.fetch_add(1, Ordering::Relaxed);
                }
                Ok(hit)
            }
        }
    }

    /// Insert or update a zstd-compressed bottom subtree in Tier 1 NVMe.
    ///
    /// - Account subtrees are inserted into `acct_lru`.
    /// - Storage subtrees update `PinnedStore` if the contract is pinned,
    ///   otherwise they are inserted into `cold_stor_lru`.
    pub fn put_subtree_zstd(&self, key: SubtreeKey, blob: &[u8]) -> Result<(), NvmeError> {
        match key {
            SubtreeKey::Account(prefix) => {
                self.acct_lru.lock().put(prefix, blob)?;
            }
            SubtreeKey::Storage { owner, depth, prefix } => {
                let updated_pin = self.pinned.lock().put_if_pinned(owner, prefix, blob)?;
                if updated_pin {
                    self.cold_stor_lru.lock().remove(&StorageLruKey { owner, depth, prefix });
                } else {
                    self.cold_stor_lru.lock().put(StorageLruKey { owner, depth, prefix }, blob)?;
                }
            }
        }
        Ok(())
    }

    /// Remove a deleted/tombstoned bottom subtree from Tier 1 NVMe.
    pub fn remove_subtree(&self, key: &SubtreeKey) {
        match *key {
            SubtreeKey::Account(prefix) => {
                self.acct_lru.lock().remove(&prefix);
            }
            SubtreeKey::Storage { owner, depth, prefix } => {
                self.pinned.lock().remove_if_pinned(owner, prefix);
                self.cold_stor_lru.lock().remove(&StorageLruKey { owner, depth, prefix });
            }
        }
    }

    /// Record a storage subtree cache miss for `owner` at `block`, updating its
    /// EWMA miss counter using `config.pin_ewma_half_life_blocks`.
    pub fn record_storage_miss(&self, owner: B256, block: u64) {
        let mut contracts = self.contracts.lock();
        let meta = contracts
            .entry(owner)
            .or_insert_with(|| ContractMeta::new(PackDepth::D0, 0, 0));
        PinPlanner::record_miss(meta, block, self.config.pin_ewma_half_life_blocks);
    }

    /// Update structural contract metadata (`depth`, `approx_leaves`,
    /// `approx_zstd_bytes`) while preserving EWMA counters and pin state.
    pub fn upsert_contract_meta(
        &self,
        owner: B256,
        depth: PackDepth,
        approx_leaves: u64,
        approx_zstd_bytes: u64,
    ) {
        let mut contracts = self.contracts.lock();
        match contracts.get_mut(&owner) {
            Some(meta) => {
                meta.depth = depth;
                meta.approx_leaves = approx_leaves;
                meta.approx_zstd_bytes = approx_zstd_bytes;
            }
            None => {
                contracts.insert(owner, ContractMeta::new(depth, approx_leaves, approx_zstd_bytes));
            }
        }
    }

    /// Replace or insert the full [`ContractMeta`] for `owner`.
    pub fn set_contract_meta(&self, owner: B256, meta: ContractMeta) {
        self.contracts.lock().insert(owner, meta);
    }

    /// Read tracked [`ContractMeta`] for `owner`.
    pub fn contract_meta(&self, owner: &B256) -> Option<ContractMeta> {
        self.contracts.lock().get(owner).copied()
    }

    /// Pin a contract's complete bottom subtrees into `PinnedStore`.
    ///
    /// When `config.pin_budget_gib <= 0.0`, pinning is disabled and this is a
    /// no-op returning `Ok(0)`.
    pub fn pin_contract<I, B>(&self, owner: B256, entries: I) -> Result<u64, NvmeError>
    where
        I: IntoIterator<Item = (u32, B)>,
        B: AsRef<[u8]>,
    {
        if gib_to_bytes(self.config.pin_budget_gib) == 0 {
            return Ok(0);
        }
        let mut pinned = self.pinned.lock();
        let stored = pinned.pin_contract(owner, entries)?;
        let mut contracts = self.contracts.lock();
        let meta = contracts
            .entry(owner)
            .or_insert_with(|| ContractMeta::new(PackDepth::D0, 0, stored));
        meta.pinned = true;
        if meta.approx_zstd_bytes == 0 || stored > 0 {
            meta.approx_zstd_bytes = stored;
        }
        Ok(stored)
    }

    /// Unpin a contract from `PinnedStore` and clear its `pinned` flag.
    pub fn unpin_contract(&self, owner: B256) -> Result<u64, NvmeError> {
        let mut pinned = self.pinned.lock();
        let freed = pinned.unpin_contract(owner)?;
        if let Some(meta) = self.contracts.lock().get_mut(&owner) {
            meta.pinned = false;
        }
        Ok(freed)
    }

    /// Whether `owner` is currently pinned in `PinnedStore`.
    pub fn is_pinned(&self, owner: B256) -> bool {
        self.pinned.lock().is_pinned(owner)
    }

    /// Compute a Pareto pin rebalance plan, optionally decaying all contracts'
    /// EWMA counters to `current_block` first.
    pub fn plan_rebalance(&self, current_block: Option<u64>) -> RebalancePlan {
        let used_pin_bytes = self.pinned.lock().used_bytes();
        let mut contracts = self.contracts.lock();
        if let Some(block) = current_block {
            PinPlanner::decay_all(&mut contracts, block, self.config.pin_ewma_half_life_blocks);
        }
        PinPlanner::plan_rebalance(&self.config, &contracts, used_pin_bytes)
    }

    /// Flush `pinned.db`, `pinned.idx`, and `meta.json` durably to disk.
    pub fn flush_metadata(&self) -> Result<(), NvmeError> {
        let mut pinned = self.pinned.lock();
        pinned.flush()?;
        let contracts = self.contracts.lock();
        let encoded = serde_json::to_vec(&*contracts)
            .map_err(|e| NvmeError::Corrupt(format!("serialize meta.json: {e}")))?;
        atomic_write(&self.meta_path, &encoded)?;
        Ok(())
    }

    /// Current NVMe tier usage and hit/miss counters.
    pub fn stats(&self) -> NvmeStats {
        let (pinned_contracts, pinned_bytes) = {
            let p = self.pinned.lock();
            (p.pinned_count(), p.used_bytes())
        };
        let (acct_lru_entries, acct_lru_bytes) = {
            let a = self.acct_lru.lock();
            (a.len(), a.used_bytes())
        };
        let (cold_stor_lru_entries, cold_stor_lru_bytes) = {
            let s = self.cold_stor_lru.lock();
            (s.len(), s.used_bytes())
        };
        NvmeStats {
            pinned_contracts,
            pinned_bytes,
            acct_lru_entries,
            acct_lru_bytes,
            cold_stor_lru_entries,
            cold_stor_lru_bytes,
            pinned_hits: self.pinned_hits.load(Ordering::Relaxed),
            acct_lru_hits: self.acct_lru_hits.load(Ordering::Relaxed),
            cold_stor_lru_hits: self.cold_stor_lru_hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
        }
    }
}

fn encode_tagged_lru_blob(ptr: PackPtr, blob: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(TAG_HEADER_LEN + blob.len());
    out.extend_from_slice(&ptr.pack_id.to_le_bytes());
    out.extend_from_slice(&ptr.offset.to_le_bytes());
    out.extend_from_slice(&ptr.len.to_le_bytes());
    let hash = blake3::hash(blob);
    out.extend_from_slice(hash.as_bytes());
    out.extend_from_slice(blob);
    out
}

fn decode_tagged_lru_blob(
    framed: &[u8],
    expected_ptr: PackPtr,
) -> Result<Option<Vec<u8>>, NvmeError> {
    if framed.len() < TAG_HEADER_LEN {
        return Err(NvmeError::Corrupt("truncated tagged lru blob".into()));
    }
    let ptr = PackPtr {
        pack_id: u32::from_le_bytes(framed[0..4].try_into().unwrap()),
        offset: u32::from_le_bytes(framed[4..8].try_into().unwrap()),
        len: u32::from_le_bytes(framed[8..12].try_into().unwrap()),
    };
    if ptr != expected_ptr {
        return Ok(None);
    }
    let expected_hash = &framed[12..TAG_HEADER_LEN];
    let payload = &framed[TAG_HEADER_LEN..];
    if blake3::hash(payload).as_bytes() != expected_hash {
        return Err(NvmeError::Corrupt("tagged lru blob blake3 checksum mismatch".into()));
    }
    Ok(Some(payload.to_vec()))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn bytes_to_gib(bytes: u64) -> f64 {
        (bytes as f64) / GIB_F64
    }

    fn owner(byte: u8) -> B256 {
        B256::repeat_byte(byte)
    }

    #[test]
    fn disk_lru_exact_byte_budget_and_recency() {
        let dir = tempdir().unwrap();
        let mut lru: DiskLru<u32> = DiskLru::open(dir.path(), "acct", 1000).unwrap();

        // Insert 3 × 300 B = 900 B <= 1000 B.
        assert!(lru.put(1, &vec![0x11; 300]).unwrap());
        assert!(lru.put(2, &vec![0x22; 300]).unwrap());
        assert!(lru.put(3, &vec![0x33; 300]).unwrap());
        assert_eq!(lru.used_bytes(), 900);
        assert_eq!(lru.len(), 3);

        // Touch key 1 so key 2 becomes the LRU victim.
        assert_eq!(lru.get(&1).unwrap().unwrap(), vec![0x11; 300]);

        // Inserting key 4 (300 B) exceeds 1000 B -> must evict key 2, keeping 1, 3, 4.
        assert!(lru.put(4, &vec![0x44; 300]).unwrap());
        assert_eq!(lru.used_bytes(), 900);
        assert!(lru.get(&2).unwrap().is_none());
        assert_eq!(lru.get(&1).unwrap().unwrap(), vec![0x11; 300]);
        assert_eq!(lru.get(&3).unwrap().unwrap(), vec![0x33; 300]);
        assert_eq!(lru.get(&4).unwrap().unwrap(), vec![0x44; 300]);

        // Overwriting key 4 with a 600 B blob forces eviction of 1 (LRU after touching 1,3,4 -> 1 is LRU).
        assert!(lru.put(4, &vec![0x45; 600]).unwrap());
        assert!(lru.used_bytes() <= 1000);
        assert_eq!(lru.used_bytes(), 900);
        assert!(lru.get(&1).unwrap().is_none());
        assert_eq!(lru.get(&3).unwrap().unwrap(), vec![0x33; 300]);
        assert_eq!(lru.get(&4).unwrap().unwrap(), vec![0x45; 600]);

        // Single blob larger than budget is rejected without evicting existing entries.
        assert!(!lru.put(99, &vec![0x99; 1001]).unwrap());
        assert_eq!(lru.used_bytes(), 900);
        assert_eq!(lru.len(), 2);

        // Exact boundary fit: 100 B brings total to exactly 1000 B.
        assert!(lru.put(5, &vec![0x55; 100]).unwrap());
        assert_eq!(lru.used_bytes(), 1000);
        assert_eq!(lru.len(), 3);
    }

    #[test]
    fn disk_lru_reclaims_segments_and_compacts_under_churn() {
        let dir = tempdir().unwrap();
        let budget = 8 * 1024;
        let mut lru: DiskLru<u32> = DiskLru::open(dir.path(), "churn", budget).unwrap();

        // Pin one hot key by touching it periodically while churning cold keys.
        lru.put(0, &vec![0xaa; 1024]).unwrap();
        for i in 1..200u32 {
            if i % 5 == 0 {
                assert_eq!(lru.get(&0).unwrap().unwrap(), vec![0xaa; 1024]);
            }
            lru.put(i, &vec![(i & 0xff) as u8; 1024]).unwrap();
            assert!(lru.used_bytes() <= budget);
        }

        // Hot key survived and on-disk footprint stayed bounded via segment reaping/compaction.
        assert_eq!(lru.get(&0).unwrap().unwrap(), vec![0xaa; 1024]);
        assert!(lru.disk_bytes() <= budget * 4, "disk_bytes={} grew unbounded", lru.disk_bytes());
    }

    #[test]
    fn acct_and_cold_storage_lru_are_strictly_isolated() {
        let dir = tempdir().unwrap();
        let cfg = NvmeConfig {
            pin_budget_gib: 0.0,
            acct_lru_gib: bytes_to_gib(4096),
            cold_stor_lru_gib: bytes_to_gib(2048),
            ..NvmeConfig::default()
        };
        let nvme = NvmeTier::open(dir.path(), cfg).unwrap();

        // Populate account LRU to full 4096 B (4 × 1024 B).
        for p in 0..4u32 {
            nvme.put_subtree_zstd(SubtreeKey::Account(p), &vec![p as u8; 1024]).unwrap();
        }
        assert_eq!(nvme.stats().acct_lru_bytes, 4096);

        // Flood cold-storage LRU with 50 × 512 B = 25 KiB of unpinned storage subtrees.
        for i in 0..50u32 {
            let key = SubtreeKey::Storage { owner: owner(0x55), depth: PackDepth::D4, prefix: i };
            nvme.put_subtree_zstd(key, &vec![(i & 0xff) as u8; 512]).unwrap();
        }

        // Cold storage LRU stayed strictly within its 2048 B budget...
        let st = nvme.stats();
        assert_eq!(st.cold_stor_lru_bytes, 2048);
        assert_eq!(st.cold_stor_lru_entries, 4);

        // ...and ZERO hot account subtrees were evicted!
        assert_eq!(st.acct_lru_bytes, 4096);
        assert_eq!(st.acct_lru_entries, 4);
        for p in 0..4u32 {
            let got = nvme.get_subtree_zstd(&SubtreeKey::Account(p)).unwrap();
            assert_eq!(got, Some(vec![p as u8; 1024]));
        }
    }

    #[test]
    fn ewma_decay_and_hysteresis_swap_policy() {
        let half_life = 1800u64;
        let mut meta = ContractMeta::new(PackDepth::D2, 100, 8192);
        PinPlanner::record_misses(&mut meta, 1000, 16.0, half_life);
        assert!((meta.ewma_misses - 16.0).abs() < 1e-12);

        // After exactly one half-life (1800 blocks), EWMA halves before adding the new miss.
        PinPlanner::record_miss(&mut meta, 2800, half_life);
        assert!((meta.ewma_misses - 9.0).abs() < 1e-9);
        assert_eq!(meta.ewma_last_block, 2800);

        // After another half-life with no misses, pure decay halves again.
        PinPlanner::decay_ewma(&mut meta, 4600, half_life);
        assert!((meta.ewma_misses - 4.5).abs() < 1e-9);

        // Test 1.5x hysteresis swap when pin budget is full.
        let cfg = NvmeConfig {
            pin_budget_gib: bytes_to_gib(8192),
            pin_promote_min_misses: 8.0,
            pin_hysteresis: 1.5,
            pin_max_concurrent_jobs: 1,
            ..NvmeConfig::default()
        };

        let pinned_a = owner(0x01);
        let cand_b = owner(0x02);

        let mut contracts = HashMap::new();
        let mut ma = ContractMeta::new(PackDepth::D2, 100, 8192);
        ma.pinned = true;
        ma.ewma_misses = 10.0; // score = 10 / 8192
        contracts.insert(pinned_a, ma);

        // Candidate at 1.49x score -> MUST NOT swap.
        let mut mb = ContractMeta::new(PackDepth::D2, 100, 8192);
        mb.ewma_misses = 14.9;
        contracts.insert(cand_b, mb);
        let plan_no_swap = PinPlanner::plan_rebalance(&cfg, &contracts, 8192);
        assert!(plan_no_swap.promote.is_empty());
        assert!(plan_no_swap.demote.is_empty());

        // Candidate at exactly 1.5x score -> swaps!
        contracts.get_mut(&cand_b).unwrap().ewma_misses = 15.0;
        let plan_swap = PinPlanner::plan_rebalance(&cfg, &contracts, 8192);
        assert_eq!(plan_swap.promote, vec![cand_b]);
        assert_eq!(plan_swap.demote, vec![pinned_a]);

        // Candidate below `pin_promote_min_misses` -> NOT promoted even with free budget.
        let mut contracts_free = HashMap::new();
        let mut mc = ContractMeta::new(PackDepth::D0, 10, 4096);
        mc.ewma_misses = 7.9;
        contracts_free.insert(cand_b, mc);
        let plan_below_min = PinPlanner::plan_rebalance(&cfg, &contracts_free, 0);
        assert!(plan_below_min.promote.is_empty());

        // Candidate meeting `pin_promote_min_misses` with free budget -> promoted without demotion.
        contracts_free.get_mut(&cand_b).unwrap().ewma_misses = 8.0;
        let plan_free = PinPlanner::plan_rebalance(&cfg, &contracts_free, 0);
        assert_eq!(plan_free.promote, vec![cand_b]);
        assert!(plan_free.demote.is_empty());
    }

    #[test]
    fn pin_planner_respects_max_concurrent_jobs_and_density_ranking() {
        let cfg = NvmeConfig {
            pin_budget_gib: bytes_to_gib(64 * 1024),
            pin_promote_min_misses: 8.0,
            pin_hysteresis: 1.5,
            pin_max_concurrent_jobs: 2,
            ..NvmeConfig::default()
        };

        let mut contracts = HashMap::new();
        // Big contract: 100 misses / 40 KiB = 0.00244 misses/B
        let big = owner(0x10);
        let mut m_big = ContractMeta::new(PackDepth::D4, 1000, 40 * 1024);
        m_big.ewma_misses = 100.0;
        contracts.insert(big, m_big);

        // Tiny dense contract 1: 20 misses / 4 KiB = 0.00488 misses/B (highest density!)
        let dense1 = owner(0x11);
        let mut m_d1 = ContractMeta::new(PackDepth::D0, 50, 4096);
        m_d1.ewma_misses = 20.0;
        contracts.insert(dense1, m_d1);

        // Medium dense contract 2: 30 misses / 8 KiB = 0.00366 misses/B (2nd density)
        let dense2 = owner(0x12);
        let mut m_d2 = ContractMeta::new(PackDepth::D2, 100, 8192);
        m_d2.ewma_misses = 30.0;
        contracts.insert(dense2, m_d2);

        let plan = PinPlanner::plan_rebalance(&cfg, &contracts, 0);
        // Must pick top 2 by miss density (not raw misses) and respect max_concurrent_jobs = 2.
        assert_eq!(plan.promote, vec![dense1, dense2]);
        assert!(plan.demote.is_empty());
    }

    #[test]
    fn pinned_store_persists_across_clean_restart() {
        let dir = tempdir().unwrap();
        let cfg = NvmeConfig {
            pin_budget_gib: bytes_to_gib(64 * 1024),
            acct_lru_gib: bytes_to_gib(8 * 1024),
            cold_stor_lru_gib: bytes_to_gib(8 * 1024),
            ..NvmeConfig::default()
        };

        let c1 = owner(0xaa);
        let c2 = owner(0xbb);

        {
            let nvme = NvmeTier::open(dir.path(), cfg.clone()).unwrap();
            nvme.pin_contract(c1, vec![(0, b"blob-c1-0".to_vec()), (7, b"blob-c1-7".to_vec())])
                .unwrap();
            nvme.pin_contract(c2, vec![(3, b"blob-c2-3".to_vec())]).unwrap();

            // Update a pinned subtree in-place via `put_subtree_zstd`.
            nvme.put_subtree_zstd(
                SubtreeKey::Storage { owner: c1, depth: PackDepth::D2, prefix: 7 },
                b"blob-c1-7-updated",
            )
            .unwrap();
            nvme.record_storage_miss(c1, 500);
            nvme.flush_metadata().unwrap();
        } // clean drop

        // Reopen on the same directory and verify all pinned data & metadata survived.
        let nvme = NvmeTier::open(dir.path(), cfg).unwrap();
        assert!(nvme.is_pinned(c1));
        assert!(nvme.is_pinned(c2));
        assert_eq!(
            nvme.get_subtree_zstd(&SubtreeKey::Storage {
                owner: c1,
                depth: PackDepth::D2,
                prefix: 0,
            })
            .unwrap(),
            Some(b"blob-c1-0".to_vec())
        );
        assert_eq!(
            nvme.get_subtree_zstd(&SubtreeKey::Storage {
                owner: c1,
                depth: PackDepth::D2,
                prefix: 7,
            })
            .unwrap(),
            Some(b"blob-c1-7-updated".to_vec())
        );
        assert_eq!(
            nvme.get_subtree_zstd(&SubtreeKey::Storage {
                owner: c2,
                depth: PackDepth::D2,
                prefix: 3,
            })
            .unwrap(),
            Some(b"blob-c2-3".to_vec())
        );
        let meta_c1 = nvme.contract_meta(&c1).unwrap();
        assert!(meta_c1.pinned);
        assert!((meta_c1.ewma_misses - 1.0).abs() < 1e-12);
    }

    #[test]
    fn lowering_pin_budget_on_restart_drops_lowest_scoring_contracts() {
        let dir = tempdir().unwrap();
        let low = owner(0x01);
        let mid = owner(0x02);
        let high = owner(0x03);

        // Run 1: generous 30 KiB budget holds all three 8 KiB contracts (24 KiB used).
        {
            let cfg = NvmeConfig {
                pin_budget_gib: bytes_to_gib(30 * 1024),
                acct_lru_gib: bytes_to_gib(4096),
                cold_stor_lru_gib: bytes_to_gib(4096),
                ..NvmeConfig::default()
            };
            let nvme = NvmeTier::open(dir.path(), cfg).unwrap();
            nvme.pin_contract(low, vec![(0, vec![0x01; 8192])]).unwrap();
            nvme.pin_contract(mid, vec![(0, vec![0x02; 8192])]).unwrap();
            nvme.pin_contract(high, vec![(0, vec![0x03; 8192])]).unwrap();

            // Record distinct miss rates so scores are strictly ordered: low < mid < high.
            for _ in 0..2 {
                nvme.record_storage_miss(low, 100);
            }
            for _ in 0..10 {
                nvme.record_storage_miss(mid, 100);
            }
            for _ in 0..50 {
                nvme.record_storage_miss(high, 100);
            }
            nvme.flush_metadata().unwrap();
            assert_eq!(nvme.stats().pinned_bytes, 24 * 1024);
        }

        // Run 2: restart with budget lowered to 16 KiB -> must drop `low`, keep `mid` + `high`.
        {
            let cfg_smaller = NvmeConfig {
                pin_budget_gib: bytes_to_gib(16 * 1024),
                acct_lru_gib: bytes_to_gib(4096),
                cold_stor_lru_gib: bytes_to_gib(4096),
                ..NvmeConfig::default()
            };
            let nvme = NvmeTier::open(dir.path(), cfg_smaller).unwrap();
            assert!(!nvme.is_pinned(low));
            assert!(nvme.is_pinned(mid));
            assert!(nvme.is_pinned(high));
            assert_eq!(nvme.stats().pinned_bytes, 16 * 1024);
            assert!(!nvme.contract_meta(&low).unwrap().pinned);
            assert!(nvme.contract_meta(&mid).unwrap().pinned);
            assert!(nvme.contract_meta(&high).unwrap().pinned);

            // Surviving pinned data reads back intact; dropped contract misses.
            assert!(nvme
                .get_subtree_zstd(&SubtreeKey::Storage {
                    owner: low,
                    depth: PackDepth::D0,
                    prefix: 0,
                })
                .unwrap()
                .is_none());
            assert_eq!(
                nvme.get_subtree_zstd(&SubtreeKey::Storage {
                    owner: mid,
                    depth: PackDepth::D0,
                    prefix: 0,
                })
                .unwrap(),
                Some(vec![0x02; 8192])
            );
            assert_eq!(
                nvme.get_subtree_zstd(&SubtreeKey::Storage {
                    owner: high,
                    depth: PackDepth::D0,
                    prefix: 0,
                })
                .unwrap(),
                Some(vec![0x03; 8192])
            );
        }

        // Run 3: restart with budget lowered further to 8 KiB -> must drop `mid`, keep only `high`.
        {
            let cfg_tiny = NvmeConfig {
                pin_budget_gib: bytes_to_gib(8 * 1024),
                acct_lru_gib: bytes_to_gib(4096),
                cold_stor_lru_gib: bytes_to_gib(4096),
                ..NvmeConfig::default()
            };
            let nvme = NvmeTier::open(dir.path(), cfg_tiny).unwrap();
            assert!(!nvme.is_pinned(low));
            assert!(!nvme.is_pinned(mid));
            assert!(nvme.is_pinned(high));
            assert_eq!(nvme.stats().pinned_bytes, 8 * 1024);
        }
    }

    #[test]
    fn pin_budget_zero_disables_pinning_and_clears_existing_pins() {
        let dir = tempdir().unwrap();
        let c1 = owner(0xde);
        let c2 = owner(0xad);

        // First pin a contract with non-zero budget.
        {
            let cfg = NvmeConfig {
                pin_budget_gib: bytes_to_gib(16 * 1024),
                acct_lru_gib: bytes_to_gib(4096),
                cold_stor_lru_gib: bytes_to_gib(4096),
                ..NvmeConfig::default()
            };
            let nvme = NvmeTier::open(dir.path(), cfg).unwrap();
            nvme.pin_contract(c1, vec![(0, vec![0xde; 4096])]).unwrap();
            nvme.flush_metadata().unwrap();
            assert!(nvme.is_pinned(c1));
        }

        // Restart with pin_budget_gib == 0.0 -> drops existing pins and disables new pins.
        let cfg_zero = NvmeConfig {
            pin_budget_gib: 0.0,
            acct_lru_gib: bytes_to_gib(4096),
            cold_stor_lru_gib: bytes_to_gib(4096),
            ..NvmeConfig::default()
        };
        let nvme = NvmeTier::open(dir.path(), cfg_zero.clone()).unwrap();
        assert!(!nvme.is_pinned(c1));
        assert_eq!(nvme.stats().pinned_contracts, 0);
        assert_eq!(nvme.stats().pinned_bytes, 0);

        // Attempting to pin is a no-op when budget is 0.
        assert_eq!(nvme.pin_contract(c2, vec![(0, vec![0xad; 1024])]).unwrap(), 0);
        assert!(!nvme.is_pinned(c2));

        // PinPlanner also refuses promotions and schedules demotion of any pinned contract.
        let mut contracts = HashMap::new();
        let mut m1 = ContractMeta::new(PackDepth::D0, 10, 4096);
        m1.pinned = true;
        m1.ewma_misses = 100.0;
        contracts.insert(c1, m1);

        let mut m2 = ContractMeta::new(PackDepth::D0, 10, 4096);
        m2.ewma_misses = 500.0;
        contracts.insert(c2, m2);

        let plan = PinPlanner::plan_rebalance(&cfg_zero, &contracts, 4096);
        assert!(plan.promote.is_empty());
        assert_eq!(plan.demote, vec![c1]);

        // Unpinned storage still routes cleanly through cold_stor_lru.
        let sk = SubtreeKey::Storage { owner: c2, depth: PackDepth::D0, prefix: 0 };
        nvme.put_subtree_zstd(sk, b"cold-storage-blob").unwrap();
        assert_eq!(nvme.get_subtree_zstd(&sk).unwrap(), Some(b"cold-storage-blob".to_vec()));
    }

    #[test]
    fn pinned_store_detects_corrupt_data_and_unpin_frees_space() {
        let dir = tempdir().unwrap();
        let c1 = owner(0x77);
        let mut store = PinnedStore::open(dir.path()).unwrap();
        let stored = store.pin_contract(c1, vec![(1, b"payload-one".to_vec())]).unwrap();
        assert_eq!(stored, 11);
        assert_eq!(store.get(c1, 1).unwrap(), Some(b"payload-one".to_vec()));

        // Flip a byte inside pinned.db payload -> checksum error on read.
        let db_path = dir.path().join("pinned.db");
        let mut raw = fs::read(&db_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        fs::write(&db_path, &raw).unwrap();
        assert!(matches!(store.get(c1, 1), Err(NvmeError::Corrupt(_))));

        // Unpin resets pinned.db length to 0 when last contract is removed.
        let freed = store.unpin_contract(c1).unwrap();
        assert_eq!(freed, 11);
        assert_eq!(store.used_bytes(), 0);
        assert_eq!(store.disk_bytes(), 0);
        assert_eq!(fs::metadata(&db_path).unwrap().len(), 0);
    }

    #[test]
    fn pinned_store_rejects_corrupt_index_and_compacts_dead_space() {
        let dir = tempdir().unwrap();
        let c1 = owner(0x31);
        let c2 = owner(0x32);
        {
            let mut store = PinnedStore::open(dir.path()).unwrap();
            store.pin_contract(c1, vec![(0, vec![0x11; 2048])]).unwrap();
            store.pin_contract(c2, vec![(0, vec![0x22; 2048])]).unwrap();
            for v in 0..10u8 {
                assert!(store.put_if_pinned(c1, 0, &vec![v; 2048]).unwrap());
            }
            let before_compact = store.disk_bytes();
            store.compact().unwrap();
            let after_compact = store.disk_bytes();
            assert!(
                after_compact < before_compact,
                "expected compact to reclaim dead space: before={before_compact} after={after_compact}"
            );
            assert_eq!(store.get(c1, 0).unwrap(), Some(vec![9u8; 2048]));
            assert_eq!(store.get(c2, 0).unwrap(), Some(vec![0x22; 2048]));
        }

        // Corrupt pinned.idx -> open returns Corrupt.
        let idx_path = dir.path().join("pinned.idx");
        let mut raw = fs::read(&idx_path).unwrap();
        raw[0] ^= 0xff;
        fs::write(&idx_path, &raw).unwrap();
        assert!(matches!(PinnedStore::open(dir.path()), Err(NvmeError::Corrupt(_))));
    }

    #[test]
    fn pin_planner_multi_victim_hysteresis_and_nvme_thread_safety() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<NvmeTier>();

        let cfg = NvmeConfig {
            pin_budget_gib: bytes_to_gib(16 * 1024),
            pin_promote_min_misses: 8.0,
            pin_hysteresis: 1.5,
            pin_max_concurrent_jobs: 1,
            ..NvmeConfig::default()
        };

        let a = owner(0xa1);
        let b = owner(0xa2);
        let big = owner(0xa3);

        let mut contracts = HashMap::new();
        let mut ma = ContractMeta::new(PackDepth::D2, 100, 8192);
        ma.pinned = true;
        ma.ewma_misses = 8.0; // score = 8 / 8192 = 1 / 1024
        contracts.insert(a, ma);

        let mut mb = ContractMeta::new(PackDepth::D2, 100, 8192);
        mb.pinned = true;
        mb.ewma_misses = 16.0; // score = 16 / 8192 = 2 / 1024
        contracts.insert(b, mb);

        // `big` needs 16 KiB (must evict BOTH a and b). At score = 2.5 / 1024 (ewma = 40),
        // it beats `a` by 2.5x but only beats `b` by 1.25x < 1.5x -> must NOT swap.
        let mut m_big = ContractMeta::new(PackDepth::D4, 400, 16384);
        m_big.ewma_misses = 40.0;
        contracts.insert(big, m_big);
        let plan_no = PinPlanner::plan_rebalance(&cfg, &contracts, 16384);
        assert!(plan_no.promote.is_empty());
        assert!(plan_no.demote.is_empty());

        // At score = 3.0 / 1024 (ewma = 48), it beats BOTH `a` and `b` by >= 1.5x -> swaps both!
        contracts.get_mut(&big).unwrap().ewma_misses = 48.0;
        let plan_yes = PinPlanner::plan_rebalance(&cfg, &contracts, 16384);
        assert_eq!(plan_yes.promote, vec![big]);
        assert_eq!(plan_yes.demote, vec![a, b]);
    }
}
