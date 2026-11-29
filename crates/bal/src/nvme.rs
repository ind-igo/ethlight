//! Tier 1 local NVMe engine: Pareto contract pinner + split byte-bounded LRU
//! (`docs/origin-spec.md` §5.2, §9).
//!
//! Local NVMe is strictly a rebuildable accelerator: S3 holds the authoritative
//! finalized state, and every NVMe budget knob can be changed on restart
//! without re-bootstrapping S3.
//!
//! All NVMe caches are keyed by immutable [`PackPtr`] content addresses, making
//! stale-read poisoning impossible by construction. A `deployment_id: B256`
//! stamp in `pinned.idx` v3 guards against bucket wipe/re-bootstrap where
//! `pack_id` restarts at 1.
//!
//! Layout inside the configured NVMe directory:
//! - `pinned.db` + `pinned.idx`: persistent Pareto-pinned contract subtrees
//!   keyed by `(owner: B256, ptr: PackPtr)`.
//! - `acct_lru/`: segmented disk-backed LRU (`DiskLru<PackPtr>`) for depth-6
//!   account subtrees, BLAKE3-checksummed per record.
//! - `cold_stor_lru/`: segmented disk-backed LRU (`DiskLru<PackPtr>`) for
//!   unpinned storage subtrees, BLAKE3-checksummed per record.
//!
//! Host-local [`PinStats`] live strictly in RAM (seeded from `pinned.idx` on
//! startup) and prune negligible unpinned entries (`ewma_misses < 0.01`) during
//! decay/rebalance.

use crate::codec::{PackPtr, PinStats, SubtreeKey};
use crate::config::NvmeConfig;
use crate::store::StoreError;
use alloy_primitives::B256;
use parking_lot::{Mutex, RwLock};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::hash::Hash;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
const PINNED_INDEX_MAGIC: [u8; 4] = *b"ELPI";
const PINNED_INDEX_VERSION_V3: u16 = 3;
const PINNED_INDEX_VERSION: u16 = 4;
const PINNED_INDEX_V3_HEADER_LEN: usize = 4 + 2 + 2 + 32 + 8 + 4; // 52 B
const PINNED_INDEX_HEADER_LEN: usize = 4 + 2 + 2 + 32 + 8 + 8 + 4; // 60 B (adds db_gen: u64)
const PINNED_CONTRACT_HEADER_LEN: usize = 32 + 4; // 36 B
const PINNED_ENTRY_LEN: usize = 4 + 4 + 4 + 8 + 4; // 24 B
const RECORD_CHECKSUM_LEN: usize = 32;
const PINNED_COMPACT_MIN_BYTES: u64 = 16 * 1024 * 1024;
const LRU_MIN_SEGMENT_BYTES: u64 = 4 * 1024;
const LRU_MAX_SEGMENT_BYTES: u64 = 64 * 1024 * 1024;
const EWMA_PRUNE_THRESHOLD: f64 = 0.01;

/// Errors returned by the Tier 1 local NVMe engine.
#[derive(Debug)]
pub enum NvmeError {
    Io(io::Error),
    Corrupt(String),
    DeploymentMismatch { expected: B256, found: B256 },
    InvalidConfig(String),
}

impl fmt::Display for NvmeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NvmeError::Io(e) => write!(f, "nvme io error: {e}"),
            NvmeError::Corrupt(m) => write!(f, "nvme corrupt data: {m}"),
            NvmeError::DeploymentMismatch { expected, found } => write!(
                f,
                "nvme deployment_id mismatch: expected {expected:#x}, found {found:#x}"
            ),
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

/// Fsync the parent directory of `path` so file creation/rename metadata is durable on crash.
fn sync_parent_dir(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let dir = File::open(parent)?;
            dir.sync_all()?;
        }
    }
    Ok(())
}

/// Atomically write `bytes` to `path` via `<path>.tmp` + `sync_all` + `rename` + parent dir fsync.
fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), NvmeError> {
    let tmp = tmp_path_for(path);
    let mut file = OpenOptions::new().create(true).write(true).truncate(true).open(&tmp)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&tmp, path)?;
    sync_parent_dir(path)?;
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

/// Key trait for [`DiskLru`] enabling keyed BLAKE3 integrity framing per record.
pub trait LruKey: Eq + Hash + Clone {
    /// Feed canonical key bytes into the record checksum hasher.
    fn update_hasher(&self, hasher: &mut blake3::Hasher);
}

impl LruKey for PackPtr {
    fn update_hasher(&self, hasher: &mut blake3::Hasher) {
        hasher.update(&self.pack_id.to_le_bytes());
        hasher.update(&self.offset.to_le_bytes());
        hasher.update(&self.len.to_le_bytes());
    }
}

fn lru_record_checksum<K: LruKey>(key: &K, blob: &[u8]) -> [u8; RECORD_CHECKSUM_LEN] {
    let mut h = blake3::Hasher::new();
    key.update_hasher(&mut h);
    h.update(blob);
    *h.finalize().as_bytes()
}

#[inline]
const fn lru_record_disk_bytes(payload_len: u32) -> u64 {
    (RECORD_CHECKSUM_LEN as u64) + (payload_len as u64)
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
/// Every on-disk record is framed as `[blake3(key || blob): 32 B][blob]` so
/// local NVMe bit-rot is detected on every read. Eviction enforces
/// `used_bytes() <= budget_bytes()` strictly on every insert or update.
pub struct DiskLru<K: LruKey> {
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

impl<K: LruKey> DiskLru<K> {
    /// Open (and clean) a segmented disk-backed LRU in `dir` with exact payload byte budget.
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

    /// Configured exact payload byte budget.
    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    /// Exact sum of live blob payload bytes currently stored.
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Total on-disk bytes across all currently open segment files (including checksum framing).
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

    /// Fetch a blob by key, verifying its keyed BLAKE3 checksum and promoting it to MRU on hit.
    ///
    /// On checksum mismatch or read fault, the corrupt entry is evicted before returning `Err`.
    pub fn get(&mut self, key: &K) -> Result<Option<Vec<u8>>, NvmeError> {
        let Some(&idx) = self.map.get(key) else {
            return Ok(None);
        };
        let loc = self.nodes[idx].as_ref().expect("live lru slot").loc;
        let Some(seg) = self.segments.get(&loc.seg_id) else {
            self.remove(key);
            return Err(NvmeError::Corrupt(format!("missing lru segment {}", loc.seg_id)));
        };

        let total = RECORD_CHECKSUM_LEN + (loc.len as usize);
        let mut buf = vec![0u8; total];
        if let Err(e) = read_exact_at_pos(&seg.file, loc.offset, &mut buf) {
            self.remove(key);
            return Err(NvmeError::Io(e));
        }

        let stored_hash = &buf[..RECORD_CHECKSUM_LEN];
        let payload = &buf[RECORD_CHECKSUM_LEN..];
        let actual_hash = lru_record_checksum(key, payload);
        if actual_hash.as_slice() != stored_hash {
            self.remove(key);
            return Err(NvmeError::Corrupt("lru record blake3 checksum mismatch".into()));
        }

        self.move_to_front(idx);
        Ok(Some(payload.to_vec()))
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

        let hash = lru_record_checksum(&key, blob);
        let loc = self.append_framed(&hash, blob, len_u32)?;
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

    fn append_framed(
        &mut self,
        checksum: &[u8; RECORD_CHECKSUM_LEN],
        blob: &[u8],
        len: u32,
    ) -> Result<BlobLoc, NvmeError> {
        let record_bytes = lru_record_disk_bytes(len);
        let need_new_seg = match self.active_seg_id.and_then(|id| self.segments.get(&id)) {
            None => true,
            Some(seg) => {
                seg.write_pos > 0
                    && seg.write_pos.saturating_add(record_bytes) > self.segment_target_bytes
            }
        };

        if need_new_seg {
            self.roll_segment()?;
        }

        let seg_id = self.active_seg_id.expect("active segment initialized");
        let seg = self.segments.get_mut(&seg_id).expect("active segment present");
        let offset = seg.write_pos;
        seg.file.seek(SeekFrom::Start(offset))?;
        seg.file.write_all(checksum)?;
        if !blob.is_empty() {
            seg.file.write_all(blob)?;
        }
        seg.write_pos += record_bytes;
        seg.live_bytes += record_bytes;
        self.total_disk_bytes += record_bytes;

        Ok(BlobLoc { seg_id, offset, len })
    }

    fn append_raw_frame(&mut self, frame: &[u8], len: u32) -> Result<BlobLoc, NvmeError> {
        debug_assert_eq!(frame.len(), RECORD_CHECKSUM_LEN + len as usize);
        let record_bytes = frame.len() as u64;
        let need_new_seg = match self.active_seg_id.and_then(|id| self.segments.get(&id)) {
            None => true,
            Some(seg) => {
                seg.write_pos > 0
                    && seg.write_pos.saturating_add(record_bytes) > self.segment_target_bytes
            }
        };

        if need_new_seg {
            self.roll_segment()?;
        }

        let seg_id = self.active_seg_id.expect("active segment initialized");
        let seg = self.segments.get_mut(&seg_id).expect("active segment present");
        let offset = seg.write_pos;
        seg.file.seek(SeekFrom::Start(offset))?;
        seg.file.write_all(frame)?;
        seg.write_pos += record_bytes;
        seg.live_bytes += record_bytes;
        self.total_disk_bytes += record_bytes;

        Ok(BlobLoc { seg_id, offset, len })
    }

    fn roll_segment(&mut self) -> Result<(), NvmeError> {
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
        let record_bytes = lru_record_disk_bytes(loc.len);
        if let Some(seg) = self.segments.get_mut(&loc.seg_id) {
            seg.live_bytes = seg.live_bytes.saturating_sub(record_bytes);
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
            let frame_len = RECORD_CHECKSUM_LEN + (old_loc.len as usize);
            let mut frame = vec![0u8; frame_len];
            {
                let seg = self.segments.get(&victim_id).expect("victim segment present");
                read_exact_at_pos(&seg.file, old_loc.offset, &mut frame)?;
            }
            let new_loc = self.append_raw_frame(&frame, old_loc.len)?;
            if let Some(node) = self.nodes[idx].as_mut() {
                node.loc = new_loc;
            }
            if let Some(seg) = self.segments.get_mut(&victim_id) {
                seg.live_bytes = seg.live_bytes.saturating_sub(frame_len as u64);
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
}

#[derive(Debug, Default)]
struct PinnedContract {
    entries: HashMap<PackPtr, PinnedLoc>,
    bytes: u64,
    /// Lock-free hit counter credited into `PinStats::ewma_misses` during `plan_rebalance`.
    pending_hits: AtomicU64,
}

fn db_path_for_gen(dir: &Path, db_gen: u64) -> PathBuf {
    if db_gen == 0 {
        dir.join("pinned.db")
    } else {
        dir.join(format!("pinned.{db_gen}.db"))
    }
}

fn is_pinned_db_filename(name: &str) -> bool {
    name == "pinned.db"
        || name == "pinned.db.tmp"
        || (name.starts_with("pinned.") && (name.ends_with(".db") || name.ends_with(".db.tmp")))
}

/// Remove any stale `pinned*.db` / `*.tmp` files in `dir` other than `active_db_gen`.
fn cleanup_stale_pinned_dbs(dir: &Path, active_db_gen: u64) {
    let active_name = db_path_for_gen(dir, active_db_gen)
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::to_owned);
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else { continue };
        if is_pinned_db_filename(name_str) && active_name.as_deref() != Some(name_str) {
            let _ = fs::remove_file(entry.path());
        } else if name_str == "pinned.idx.tmp" {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Remove `pinned.idx` and all `pinned*.db` files in `dir` (used on wipe/re-bootstrap).
fn cleanup_all_pinned_files(dir: &Path) {
    let _ = fs::remove_file(dir.join("pinned.idx"));
    let _ = fs::remove_file(dir.join("pinned.idx.tmp"));
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else { continue };
        if is_pinned_db_filename(name_str) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

fn pinned_record_checksum(owner: B256, ptr: PackPtr, blob: &[u8]) -> [u8; RECORD_CHECKSUM_LEN] {
    let mut h = blake3::Hasher::new();
    h.update(owner.as_slice());
    h.update(&ptr.pack_id.to_le_bytes());
    h.update(&ptr.offset.to_le_bytes());
    h.update(&ptr.len.to_le_bytes());
    h.update(blob);
    *h.finalize().as_bytes()
}

/// Persistent local store of zstd-compressed bottom storage subtrees for
/// Pareto-pinned contracts, keyed by immutable [`PackPtr`] and backed by
/// generation-versioned `pinned.<gen>.db` (legacy `pinned.db` for gen 0) +
/// an atomic `pinned.idx` v4 index stamped with `deployment_id` and `db_gen`.
pub struct PinnedStore {
    deployment_id: B256,
    dir: PathBuf,
    db_gen: u64,
    db_path: PathBuf,
    idx_path: PathBuf,
    db_file: File,
    write_pos: u64,
    contracts: HashMap<B256, PinnedContract>,
    used_bytes: u64,
    dirty: bool,
}

impl PinnedStore {
    /// Open or initialize `pinned.db` / `pinned.<gen>.db` + `pinned.idx` inside `dir` for `deployment_id`.
    pub fn open(dir: impl AsRef<Path>, deployment_id: B256) -> Result<Self, NvmeError> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;

        let idx_path = dir.join("pinned.idx");

        if !idx_path.exists() {
            let db_gen = 0u64;
            let db_path = db_path_for_gen(&dir, db_gen);
            let db_file =
                OpenOptions::new().create(true).read(true).write(true).open(&db_path)?;
            db_file.set_len(0)?;
            db_file.sync_all()?;
            cleanup_stale_pinned_dbs(&dir, db_gen);
            return Ok(Self {
                deployment_id,
                dir,
                db_gen,
                db_path,
                idx_path,
                db_file,
                write_pos: 0,
                contracts: HashMap::new(),
                used_bytes: 0,
                dirty: false,
            });
        }

        // Parse & verify `pinned.idx` FIRST to determine which generation `pinned.<gen>.db` is authoritative.
        let (db_gen, db_file_len, contracts, used_bytes) =
            load_pinned_index(&idx_path, deployment_id)?;
        let db_path = db_path_for_gen(&dir, db_gen);
        let db_file = match OpenOptions::new().read(true).write(true).open(&db_path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if db_file_len == 0 && contracts.is_empty() {
                    let f = OpenOptions::new().create(true).read(true).write(true).open(&db_path)?;
                    f.sync_all()?;
                    f
                } else {
                    return Err(NvmeError::Corrupt(format!(
                        "pinned.idx references missing db file {}",
                        db_path.display()
                    )));
                }
            }
            Err(e) => return Err(NvmeError::Io(e)),
        };

        let actual_db_len = db_file.metadata()?.len();
        if db_file_len > actual_db_len {
            return Err(NvmeError::Corrupt(format!(
                "pinned.idx expects {} len {db_file_len}, actual {actual_db_len}",
                db_path.display()
            )));
        }

        // Discard any uncommitted trailing bytes from an interrupted append.
        if actual_db_len > db_file_len {
            db_file.set_len(db_file_len)?;
            db_file.sync_all()?;
        }

        // Reclaim any orphaned generation db files left behind by a crash during compaction.
        cleanup_stale_pinned_dbs(&dir, db_gen);

        Ok(Self {
            deployment_id,
            dir,
            db_gen,
            db_path,
            idx_path,
            db_file,
            write_pos: db_file_len,
            contracts,
            used_bytes,
            dirty: false,
        })
    }

    /// Active data-file generation (`0` = legacy `pinned.db`, `>= 1` = `pinned.<gen>.db`).
    pub fn db_gen(&self) -> u64 {
        self.db_gen
    }

    /// Active data-file path on disk.
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Deployment stamp bound to this `PinnedStore`.
    pub fn deployment_id(&self) -> B256 {
        self.deployment_id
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

    /// Pin (or replace) a contract with its complete set of `(PackPtr, zstd_blob)`
    /// bottom subtrees, persisting `pinned.idx` atomically.
    ///
    /// Returns the total payload bytes stored for `owner`.
    pub fn pin_contract_ptrs<I, B>(&mut self, owner: B256, entries: I) -> Result<u64, NvmeError>
    where
        I: IntoIterator<Item = (PackPtr, B)>,
        B: AsRef<[u8]>,
    {
        let start_pos = self.write_pos;
        let mut new_contract = PinnedContract::default();

        for (ptr, blob_ref) in entries {
            if ptr.is_empty() {
                continue;
            }
            let blob = blob_ref.as_ref();
            let loc = match self.append_record(owner, ptr, blob) {
                Ok(loc) => loc,
                Err(e) => {
                    self.write_pos = start_pos;
                    return Err(e);
                }
            };
            if let Some(prev) = new_contract.entries.insert(ptr, loc) {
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

    /// Whether `owner` has `ptr` stored.
    pub fn contains_ptr(&self, owner: B256, ptr: PackPtr) -> bool {
        self.contracts.get(&owner).is_some_and(|c| c.entries.contains_key(&ptr))
    }

    /// Compute the exact `(new_total_used_bytes, new_contract_bytes)` that would result
    /// from applying `remove` + `add` to pinned `owner`, or `None` if `owner` is not pinned.
    pub fn projected_update_bytes(
        &self,
        owner: B256,
        remove: &[PackPtr],
        add: &[(PackPtr, &[u8])],
    ) -> Option<(u64, u64)> {
        let contract = self.contracts.get(&owner)?;
        let mut removed: HashSet<PackPtr> = HashSet::with_capacity(remove.len());
        let mut delta_sub: u64 = 0;
        for &p in remove {
            if removed.insert(p) {
                if let Some(loc) = contract.entries.get(&p) {
                    delta_sub = delta_sub.saturating_add(loc.len as u64);
                }
            }
        }
        let mut added: HashMap<PackPtr, u64> = HashMap::with_capacity(add.len());
        for &(p, blob) in add {
            if !p.is_empty() {
                added.insert(p, blob.len() as u64);
            }
        }
        let mut delta_add: u64 = 0;
        for (&p, &new_len) in &added {
            if !removed.contains(&p) {
                if let Some(loc) = contract.entries.get(&p) {
                    delta_sub = delta_sub.saturating_add(loc.len as u64);
                }
            }
            delta_add = delta_add.saturating_add(new_len);
        }
        let new_contract_bytes = contract
            .bytes
            .saturating_sub(delta_sub)
            .saturating_add(delta_add);
        let new_total_bytes = self
            .used_bytes
            .saturating_sub(delta_sub)
            .saturating_add(delta_add);
        Some((new_total_bytes, new_contract_bytes))
    }

    /// Drain lock-free per-owner hit counters accumulated since the last rebalance,
    /// returning `(owner, hits, exact_contract_bytes)` for every pinned contract.
    fn drain_pending_hits(&self) -> Vec<(B256, u64, u64)> {
        self.contracts
            .iter()
            .map(|(&owner, c)| (owner, c.pending_hits.swap(0, Ordering::Relaxed), c.bytes))
            .collect()
    }

    /// Fetch a pinned subtree blob by `(owner, ptr)`, verifying its keyed BLAKE3 checksum
    /// and recording a lock-free hit toward `owner`'s EWMA activity counter.
    pub fn get(&self, owner: B256, ptr: PackPtr) -> Result<Option<Vec<u8>>, NvmeError> {
        if ptr.is_empty() {
            return Ok(None);
        }
        let Some(contract) = self.contracts.get(&owner) else {
            return Ok(None);
        };
        let Some(&loc) = contract.entries.get(&ptr) else {
            return Ok(None);
        };

        let total = RECORD_CHECKSUM_LEN + (loc.len as usize);
        let mut buf = vec![0u8; total];
        read_exact_at_pos(&self.db_file, loc.offset, &mut buf)?;

        let expected = &buf[..RECORD_CHECKSUM_LEN];
        let payload = &buf[RECORD_CHECKSUM_LEN..];
        let actual = pinned_record_checksum(owner, ptr, payload);
        if &actual != expected {
            return Err(NvmeError::Corrupt(format!(
                "pinned.db checksum mismatch for owner={owner} ptr={ptr:?}"
            )));
        }

        contract.pending_hits.fetch_add(1, Ordering::Relaxed);
        Ok(Some(payload.to_vec()))
    }

    /// Append a subtree under `(owner, ptr)` if `owner` is currently pinned.
    pub fn put_if_pinned(
        &mut self,
        owner: B256,
        ptr: PackPtr,
        blob: &[u8],
    ) -> Result<bool, NvmeError> {
        if ptr.is_empty() {
            return Ok(false);
        }
        let Some(already_present) =
            self.contracts.get(&owner).map(|c| c.entries.contains_key(&ptr))
        else {
            return Ok(false);
        };
        if already_present {
            return Ok(true);
        }

        let loc = self.append_record(owner, ptr, blob)?;
        let contract = self.contracts.get_mut(&owner).expect("pinned contract checked");
        if let Some(prev) = contract.entries.insert(ptr, loc) {
            contract.bytes = contract.bytes.saturating_sub(prev.len as u64);
            self.used_bytes = self.used_bytes.saturating_sub(prev.len as u64);
        }
        contract.bytes += loc.len as u64;
        self.used_bytes += loc.len as u64;
        self.dirty = true;

        self.maybe_compact()?;
        Ok(true)
    }

    /// Atomically remove superseded `PackPtr`s and append new `PackPtr`s for a
    /// pinned contract.
    ///
    /// Returns `Ok(false)` if `owner` is not currently pinned. If any write
    /// fails before completion, in-memory contract entries remain untouched and
    /// `Err` is returned (the caller may unpin `owner`).
    pub fn update_contract_ptrs(
        &mut self,
        owner: B256,
        remove: &[PackPtr],
        add: &[(PackPtr, &[u8])],
    ) -> Result<bool, NvmeError> {
        if !self.contracts.contains_key(&owner) {
            return Ok(false);
        }

        let start_pos = self.write_pos;
        let mut appended: Vec<(PackPtr, PinnedLoc)> = Vec::with_capacity(add.len());

        for &(ptr, blob) in add {
            if ptr.is_empty() {
                continue;
            }
            let loc = match self.append_record(owner, ptr, blob) {
                Ok(loc) => loc,
                Err(e) => {
                    self.write_pos = start_pos;
                    return Err(e);
                }
            };
            appended.push((ptr, loc));
        }

        let contract = self.contracts.get_mut(&owner).expect("pinned contract checked");
        for &old_ptr in remove {
            if let Some(prev) = contract.entries.remove(&old_ptr) {
                contract.bytes = contract.bytes.saturating_sub(prev.len as u64);
                self.used_bytes = self.used_bytes.saturating_sub(prev.len as u64);
                self.dirty = true;
            }
        }
        for (new_ptr, loc) in appended {
            if let Some(prev) = contract.entries.insert(new_ptr, loc) {
                contract.bytes = contract.bytes.saturating_sub(prev.len as u64);
                self.used_bytes = self.used_bytes.saturating_sub(prev.len as u64);
            }
            contract.bytes += loc.len as u64;
            self.used_bytes += loc.len as u64;
            self.dirty = true;
        }

        self.maybe_compact()?;
        Ok(true)
    }

    /// Remove a single `PackPtr` entry from a pinned contract.
    pub fn remove_ptr(&mut self, owner: B256, ptr: PackPtr) -> bool {
        let Some(contract) = self.contracts.get_mut(&owner) else {
            return false;
        };
        if let Some(prev) = contract.entries.remove(&ptr) {
            contract.bytes = contract.bytes.saturating_sub(prev.len as u64);
            self.used_bytes = self.used_bytes.saturating_sub(prev.len as u64);
            self.dirty = true;
            true
        } else {
            false
        }
    }

    /// Drop `owner` from in-memory maps without disk I/O (fallback if `unpin_contract` fails).
    fn force_remove_in_memory(&mut self, owner: B256) {
        if let Some(old) = self.contracts.remove(&owner) {
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
            self.dirty = true;
        }
    }

    /// Enforce a new pin byte budget (e.g. when `pin_budget_gib` is lowered on restart),
    /// dropping the lowest-scoring pinned contracts until `used_bytes <= new_budget_bytes`.
    ///
    /// When `new_budget_bytes == 0`, all pinned contracts are dropped.
    /// Updates `stats.pinned` in `pin_stats` and returns the dropped owners.
    pub fn apply_budget_change(
        &mut self,
        new_budget_bytes: u64,
        pin_stats: &mut HashMap<B256, PinStats>,
    ) -> Result<Vec<B256>, NvmeError> {
        for (owner, st) in pin_stats.iter_mut() {
            st.pinned = self.contracts.contains_key(owner);
        }

        if new_budget_bytes == 0 {
            let mut dropped = self.pinned_owners();
            dropped.sort_by(|a, b| {
                let sa = pin_stats.get(a).map_or(0.0, PinStats::pin_score);
                let sb = pin_stats.get(b).map_or(0.0, PinStats::pin_score);
                sa.total_cmp(&sb).then_with(|| a.cmp(b))
            });
            for owner in &dropped {
                self.contracts.remove(owner);
                if let Some(st) = pin_stats.get_mut(owner) {
                    st.pinned = false;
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

        let mut ranked: Vec<(B256, f64)> = self
            .contracts
            .keys()
            .map(|owner| {
                let score = pin_stats.get(owner).map_or(0.0, PinStats::pin_score);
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
                if let Some(st) = pin_stats.get_mut(&owner) {
                    st.pinned = false;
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

    /// Persist active `pinned.<gen>.db` and atomically write `pinned.idx` v4.
    pub fn flush(&mut self) -> Result<(), NvmeError> {
        self.db_file.sync_all()?;
        let encoded =
            encode_pinned_index(self.deployment_id, self.db_gen, self.write_pos, &self.contracts);
        atomic_write(&self.idx_path, &encoded)?;
        self.dirty = false;
        Ok(())
    }

    /// Rewrite live entries into a new generation file `pinned.<gen+1>.db`,
    /// `sync_all()` + parent-dir fsync, atomically publish `pinned.idx` v4 pointing
    /// to `<gen+1>`, and only then unlink the old `pinned.<gen>.db`.
    ///
    /// A crash at any point leaves `pinned.idx` paired exclusively with its exact
    /// matching generation DB file.
    pub fn compact(&mut self) -> Result<(), NvmeError> {
        let next_gen = self.db_gen.checked_add(1).ok_or_else(|| {
            NvmeError::InvalidConfig("pinned.db generation counter overflow".into())
        })?;
        let new_db_path = db_path_for_gen(&self.dir, next_gen);
        let new_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&new_db_path)?;
        let mut new_pos: u64 = 0;
        let mut new_contracts: HashMap<B256, PinnedContract> =
            HashMap::with_capacity(self.contracts.len());

        let mut owners: Vec<B256> = self.contracts.keys().copied().collect();
        owners.sort();

        {
            let mut bw = BufWriter::with_capacity(256 * 1024, &new_file);
            for owner in owners {
                let old_contract = &self.contracts[&owner];
                let mut new_c = PinnedContract {
                    entries: HashMap::with_capacity(old_contract.entries.len()),
                    bytes: 0,
                    pending_hits: AtomicU64::new(
                        old_contract.pending_hits.load(Ordering::Relaxed),
                    ),
                };
                let mut ptrs: Vec<PackPtr> = old_contract.entries.keys().copied().collect();
                ptrs.sort_by_key(|p| (p.pack_id, p.offset, p.len));

                for ptr in ptrs {
                    let loc = old_contract.entries[&ptr];
                    let total = RECORD_CHECKSUM_LEN + (loc.len as usize);
                    let mut buf = vec![0u8; total];
                    read_exact_at_pos(&self.db_file, loc.offset, &mut buf)?;
                    bw.write_all(&buf)?;
                    new_c.entries.insert(ptr, PinnedLoc { offset: new_pos, len: loc.len });
                    new_c.bytes += loc.len as u64;
                    new_pos += total as u64;
                }
                new_contracts.insert(owner, new_c);
            }
            bw.flush()?;
        }

        // 1. Ensure `pinned.<gen+1>.db` data and directory entry are durable BEFORE flipping `pinned.idx`.
        new_file.sync_all()?;
        sync_parent_dir(&new_db_path)?;

        // 2. Atomically publish `pinned.idx` v4 referencing `next_gen`.
        let encoded = encode_pinned_index(self.deployment_id, next_gen, new_pos, &new_contracts);
        atomic_write(&self.idx_path, &encoded)?;

        // 3. Swap active handles and unlink the superseded generation file.
        let old_db_path = std::mem::replace(&mut self.db_path, new_db_path);
        self.db_gen = next_gen;
        self.db_file = new_file;
        self.write_pos = new_pos;
        self.contracts = new_contracts;
        self.dirty = false;

        if old_db_path != self.db_path {
            let _ = fs::remove_file(&old_db_path);
        }
        Ok(())
    }

    fn append_record(
        &mut self,
        owner: B256,
        ptr: PackPtr,
        blob: &[u8],
    ) -> Result<PinnedLoc, NvmeError> {
        let len = u32::try_from(blob.len()).map_err(|_| {
            NvmeError::InvalidConfig(format!("pinned blob exceeds u32::MAX ({} bytes)", blob.len()))
        })?;
        let hash = pinned_record_checksum(owner, ptr, blob);
        let offset = self.write_pos;
        self.db_file.seek(SeekFrom::Start(offset))?;
        self.db_file.write_all(&hash)?;
        if !blob.is_empty() {
            self.db_file.write_all(blob)?;
        }
        self.write_pos += (RECORD_CHECKSUM_LEN + blob.len()) as u64;
        Ok(PinnedLoc { offset, len })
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

fn encode_pinned_index(
    deployment_id: B256,
    db_gen: u64,
    db_file_len: u64,
    contracts: &HashMap<B256, PinnedContract>,
) -> Vec<u8> {
    let mut owners: Vec<B256> = contracts.keys().copied().collect();
    owners.sort();

    let total_entries: usize = contracts.values().map(|c| c.entries.len()).sum();
    let mut out = Vec::with_capacity(
        PINNED_INDEX_HEADER_LEN
            + owners.len() * PINNED_CONTRACT_HEADER_LEN
            + total_entries * PINNED_ENTRY_LEN
            + RECORD_CHECKSUM_LEN,
    );
    out.extend_from_slice(&PINNED_INDEX_MAGIC);
    out.extend_from_slice(&PINNED_INDEX_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(deployment_id.as_slice());
    out.extend_from_slice(&db_gen.to_le_bytes());
    out.extend_from_slice(&db_file_len.to_le_bytes());
    out.extend_from_slice(&(owners.len() as u32).to_le_bytes());

    for owner in owners {
        let c = &contracts[&owner];
        out.extend_from_slice(owner.as_slice());
        out.extend_from_slice(&(c.entries.len() as u32).to_le_bytes());
        let mut ptrs: Vec<PackPtr> = c.entries.keys().copied().collect();
        ptrs.sort_by_key(|p| (p.pack_id, p.offset, p.len));
        for ptr in ptrs {
            let loc = c.entries[&ptr];
            out.extend_from_slice(&ptr.pack_id.to_le_bytes());
            out.extend_from_slice(&ptr.offset.to_le_bytes());
            out.extend_from_slice(&ptr.len.to_le_bytes());
            out.extend_from_slice(&loc.offset.to_le_bytes());
            out.extend_from_slice(&loc.len.to_le_bytes());
        }
    }

    let hash = blake3::hash(&out);
    out.extend_from_slice(hash.as_bytes());
    out
}

fn load_pinned_index(
    idx_path: &Path,
    expected_deployment_id: B256,
) -> Result<(u64, u64, HashMap<B256, PinnedContract>, u64), NvmeError> {
    let raw = fs::read(idx_path)?;
    if raw.len() < PINNED_INDEX_V3_HEADER_LEN + RECORD_CHECKSUM_LEN {
        return Err(NvmeError::Corrupt(format!("pinned.idx truncated ({} bytes)", raw.len())));
    }

    let body_len = raw.len() - RECORD_CHECKSUM_LEN;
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
    if version != PINNED_INDEX_VERSION && version != PINNED_INDEX_VERSION_V3 {
        return Err(NvmeError::Corrupt(format!("pinned.idx unsupported version {version}")));
    }
    if version == PINNED_INDEX_VERSION && body.len() < PINNED_INDEX_HEADER_LEN {
        return Err(NvmeError::Corrupt(format!(
            "pinned.idx v{version} truncated header ({} bytes)",
            body.len()
        )));
    }
    pos += 4; // version (2) + reserved (2)

    let found_deployment_id = B256::from_slice(&body[pos..pos + 32]);
    pos += 32;
    if found_deployment_id != expected_deployment_id {
        return Err(NvmeError::DeploymentMismatch {
            expected: expected_deployment_id,
            found: found_deployment_id,
        });
    }

    let db_gen = if version == PINNED_INDEX_VERSION {
        let g = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap());
        pos += 8;
        g
    } else {
        // Legacy v3 index always references `pinned.db` (generation 0).
        0
    };

    let db_file_len = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap());
    pos += 8;

    let contract_count = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;

    let max_possible_contracts = (body.len() - pos) / PINNED_CONTRACT_HEADER_LEN;
    if contract_count > max_possible_contracts {
        return Err(NvmeError::Corrupt(format!(
            "pinned.idx contract_count {contract_count} exceeds body bounds"
        )));
    }

    let mut contracts = HashMap::with_capacity(contract_count);
    let mut used_bytes: u64 = 0;

    for _ in 0..contract_count {
        if pos + PINNED_CONTRACT_HEADER_LEN > body.len() {
            return Err(NvmeError::Corrupt("pinned.idx truncated contract header".into()));
        }
        let owner = B256::from_slice(&body[pos..pos + 32]);
        pos += 32;
        let entry_count = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;

        let needed = entry_count
            .checked_mul(PINNED_ENTRY_LEN)
            .ok_or_else(|| NvmeError::Corrupt("pinned.idx entry_count overflow".into()))?;
        if pos + needed > body.len() {
            return Err(NvmeError::Corrupt("pinned.idx truncated entry table".into()));
        }

        let mut c = PinnedContract {
            entries: HashMap::with_capacity(entry_count),
            bytes: 0,
            pending_hits: AtomicU64::new(0),
        };
        for _ in 0..entry_count {
            let pack_id = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap());
            let ptr_offset = u32::from_le_bytes(body[pos + 4..pos + 8].try_into().unwrap());
            let ptr_len = u32::from_le_bytes(body[pos + 8..pos + 12].try_into().unwrap());
            let db_offset = u64::from_le_bytes(body[pos + 12..pos + 20].try_into().unwrap());
            let len = u32::from_le_bytes(body[pos + 20..pos + 24].try_into().unwrap());
            pos += PINNED_ENTRY_LEN;

            let ptr = PackPtr { pack_id, offset: ptr_offset, len: ptr_len };
            if ptr.is_empty() {
                return Err(NvmeError::Corrupt("pinned.idx contains empty PackPtr".into()));
            }

            let end = db_offset
                .checked_add(RECORD_CHECKSUM_LEN as u64)
                .and_then(|v| v.checked_add(len as u64))
                .ok_or_else(|| NvmeError::Corrupt("pinned.idx entry offset overflow".into()))?;
            if end > db_file_len {
                return Err(NvmeError::Corrupt(format!(
                    "pinned.idx entry out of bounds ({end} > {db_file_len})"
                )));
            }

            if let Some(prev) = c.entries.insert(ptr, PinnedLoc { offset: db_offset, len }) {
                c.bytes = c.bytes.saturating_sub(prev.len as u64);
            }
            c.bytes += len as u64;
        }
        used_bytes += c.bytes;
        if let Some(prev_c) = contracts.insert(owner, c) {
            used_bytes = used_bytes.saturating_sub(prev_c.bytes);
        }
    }

    if pos != body.len() {
        return Err(NvmeError::Corrupt("pinned.idx trailing garbage".into()));
    }

    Ok((db_gen, db_file_len, contracts, used_bytes))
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
    /// Decay `stats.ewma_misses` forward from `stats.ewma_last_block` to `block`
    /// using `decay = 0.5_f64.powf(delta_blocks / half_life)`.
    ///
    /// When `stats.ewma_last_block == 0` (e.g. a pin seeded on startup before
    /// the first live block is observed), anchors `ewma_last_block = block`
    /// without decaying the seeded value across `block - 0`.
    pub fn decay_ewma(stats: &mut PinStats, block: u64, half_life_blocks: u64) {
        if block > stats.ewma_last_block {
            if stats.ewma_last_block > 0 && stats.ewma_misses > 0.0 {
                if half_life_blocks == 0 {
                    stats.ewma_misses = 0.0;
                } else {
                    let delta = (block - stats.ewma_last_block) as f64;
                    let decay = 0.5_f64.powf(delta / (half_life_blocks as f64));
                    stats.ewma_misses *= decay;
                }
            }
            stats.ewma_last_block = block;
        }
    }

    /// Decay all contracts' EWMA counters to `block` and prune unpinned entries
    /// whose EWMA has decayed below `0.01`.
    pub fn decay_all(
        contracts: &mut HashMap<B256, PinStats>,
        block: u64,
        half_life_blocks: u64,
    ) {
        for st in contracts.values_mut() {
            Self::decay_ewma(st, block, half_life_blocks);
        }
        Self::prune_negligible(contracts);
    }

    /// Remove unpinned entries whose `ewma_misses < 0.01` to bound RAM usage.
    pub fn prune_negligible(contracts: &mut HashMap<B256, PinStats>) {
        contracts.retain(|_, st| st.pinned || st.ewma_misses >= EWMA_PRUNE_THRESHOLD);
    }

    /// Record one storage subtree miss for `stats` at `block`.
    pub fn record_miss(stats: &mut PinStats, block: u64, half_life_blocks: u64) {
        Self::record_misses(stats, block, 1.0, half_life_blocks);
    }

    /// Record `count` storage subtree misses for `stats` at `block`.
    pub fn record_misses(stats: &mut PinStats, block: u64, count: f64, half_life_blocks: u64) {
        Self::decay_ewma(stats, block, half_life_blocks);
        stats.ewma_misses += count;
    }

    /// Compute the next set of contracts to promote into and demote out of
    /// `PinnedStore`, ranking strictly by `PinStats::pin_score()`.
    ///
    /// Honors:
    /// - `pin_budget_gib == 0.0` (disables pinning; demotes all pinned contracts),
    /// - `pin_promote_min_misses` (cold eligibility floor),
    /// - `pin_hysteresis` (required score multiplier over every evicted pinned contract),
    /// - `pin_max_concurrent_jobs` (cap on promotions per rebalance).
    pub fn plan_rebalance(
        cfg: &NvmeConfig,
        contracts: &HashMap<B256, PinStats>,
        used_pin_bytes: u64,
    ) -> RebalancePlan {
        let budget_bytes = gib_to_bytes(cfg.pin_budget_gib);

        // Gather currently pinned contracts sorted ascending by score (lowest first).
        let mut pinned: Vec<(B256, PinStats)> =
            contracts.iter().filter(|(_, s)| s.pinned).map(|(&k, &s)| (k, s)).collect();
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
            let (owner, st) = pinned.remove(0);
            plan.demote.push(owner);
            sim_used = if pinned.is_empty() {
                0
            } else {
                sim_used.saturating_sub(st.approx_zstd_bytes)
            };
        }

        if cfg.pin_max_concurrent_jobs == 0 {
            return plan;
        }

        // Gather eligible unpinned promotion candidates sorted descending by score.
        let mut candidates: Vec<(B256, PinStats)> = contracts
            .iter()
            .filter(|(_, s)| {
                !s.pinned
                    && s.ewma_misses >= cfg.pin_promote_min_misses
                    && s.approx_zstd_bytes <= budget_bytes
                    && s.pin_score() > 0.0
                    && s.pin_score().is_finite()
            })
            .map(|(&k, &s)| (k, s))
            .collect();
        candidates.sort_by(|a, b| {
            b.1.pin_score().total_cmp(&a.1.pin_score()).then_with(|| a.0.cmp(&b.0))
        });

        let hysteresis = if cfg.pin_hysteresis.is_finite() && cfg.pin_hysteresis > 0.0 {
            cfg.pin_hysteresis
        } else {
            1.0
        };

        let mut promoted_bytes: u64 = 0;

        for (cand_owner, cand_stats) in candidates {
            if plan.promote.len() >= cfg.pin_max_concurrent_jobs {
                break;
            }
            let cand_size = cand_stats.approx_zstd_bytes;
            let cand_score = cand_stats.pin_score();

            // Free pin budget available: promote without eviction.
            if sim_used.saturating_add(cand_size) <= budget_bytes {
                plan.promote.push(cand_owner);
                sim_used = sim_used.saturating_add(cand_size);
                promoted_bytes = promoted_bytes.saturating_add(cand_size);
                continue;
            }

            // Otherwise, find the minimal lowest-scoring victim prefix in `pinned`
            // where `cand_score >= victim.score * hysteresis` for every evicted victim.
            let mut freed: u64 = 0;
            let mut evict_count: usize = 0;
            let mut feasible = false;

            for (_, victim_stats) in &pinned {
                let required = victim_stats.pin_score() * hysteresis;
                if cand_score < required {
                    break;
                }
                evict_count += 1;
                freed = freed.saturating_add(victim_stats.approx_zstd_bytes);
                let remaining = if evict_count == pinned.len() {
                    promoted_bytes
                } else {
                    sim_used.saturating_sub(freed).max(promoted_bytes)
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
                let remaining = if pinned.is_empty() {
                    promoted_bytes
                } else {
                    sim_used.saturating_sub(freed).max(promoted_bytes)
                };
                sim_used = remaining.saturating_add(cand_size);
                promoted_bytes = promoted_bytes.saturating_add(cand_size);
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
/// - persistent `PackPtr`-keyed Pareto-pinned hot contract store (`PinnedStore`),
/// - isolated `PackPtr`-keyed account subtree LRU (`DiskLru<PackPtr>`),
/// - isolated `PackPtr`-keyed cold-storage subtree LRU (`DiskLru<PackPtr>`),
/// - RAM-only EWMA miss-density stats (`PinStats`) + `PinPlanner`.
///
/// Lock acquisition order (when holding more than one lock):
/// `pinned` -> `pin_stats` -> `acct_lru` -> `cold_stor_lru`.
pub struct NvmeTier {
    config: NvmeConfig,
    deployment_id: B256,
    pinned: RwLock<PinnedStore>,
    acct_lru: Mutex<DiskLru<PackPtr>>,
    cold_stor_lru: Mutex<DiskLru<PackPtr>>,
    pin_stats: Mutex<HashMap<B256, PinStats>>,
    pinned_hits: AtomicU64,
    acct_lru_hits: AtomicU64,
    cold_stor_lru_hits: AtomicU64,
    misses: AtomicU64,
}

impl NvmeTier {
    /// Open or initialize the Tier 1 NVMe directory under `dir` with `config`
    /// and S3 bucket `deployment_id`.
    ///
    /// On `pinned.idx` corruption or `deployment_id` mismatch (e.g. bucket wiped
    /// and re-bootstrapped), `pinned.idx` and all `pinned*.db` files are wiped
    /// and rebuilt cleanly empty. Local `PinStats` live in RAM only, seeded from
    /// surviving contracts in `pinned.idx` with a floor of `pin_promote_min_misses.max(1.0)`
    /// so restarted pins do not immediately decay to score 0 and thrash.
    pub fn open(
        dir: impl AsRef<Path>,
        config: NvmeConfig,
        deployment_id: B256,
    ) -> Result<Self, NvmeError> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;

        let mut pinned = match PinnedStore::open(dir, deployment_id) {
            Ok(p) => p,
            Err(NvmeError::Corrupt(_) | NvmeError::DeploymentMismatch { .. }) => {
                // Wipe corrupt or cross-deployment local pinned cache and rebuild cleanly.
                cleanup_all_pinned_files(dir);
                PinnedStore::open(dir, deployment_id)?
            }
            Err(e) => return Err(e),
        };

        // Seed RAM-only PinStats from surviving pinned contracts with an EWMA floor
        // so restarted pins retain meaningful score until live hits accumulate.
        let seed_ewma = if config.pin_promote_min_misses.is_finite() {
            config.pin_promote_min_misses.max(1.0)
        } else {
            1.0
        };
        let mut pin_stats = HashMap::new();
        for owner in pinned.pinned_owners() {
            let bytes = pinned.contract_bytes(owner);
            let mut st = PinStats::new(bytes);
            st.pinned = true;
            st.ewma_misses = seed_ewma;
            pin_stats.insert(owner, st);
        }

        // Enforce configured pin budget immediately on restart.
        let pin_budget_bytes = gib_to_bytes(config.pin_budget_gib);
        pinned.apply_budget_change(pin_budget_bytes, &mut pin_stats)?;
        pin_stats.retain(|_, st| st.pinned);

        let acct_lru =
            DiskLru::open(dir.join("acct_lru"), "acct", gib_to_bytes(config.acct_lru_gib))?;
        let cold_stor_lru = DiskLru::open(
            dir.join("cold_stor_lru"),
            "stor",
            gib_to_bytes(config.cold_stor_lru_gib),
        )?;

        Ok(Self {
            config,
            deployment_id,
            pinned: RwLock::new(pinned),
            acct_lru: Mutex::new(acct_lru),
            cold_stor_lru: Mutex::new(cold_stor_lru),
            pin_stats: Mutex::new(pin_stats),
            pinned_hits: AtomicU64::new(0),
            acct_lru_hits: AtomicU64::new(0),
            cold_stor_lru_hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    pub fn config(&self) -> &NvmeConfig {
        &self.config
    }

    pub fn deployment_id(&self) -> B256 {
        self.deployment_id
    }

    /// Look up a zstd-compressed bottom subtree by its immutable [`PackPtr`].
    ///
    /// - `SubtreeKey::Account` consults `acct_lru`.
    /// - `SubtreeKey::Storage { owner, .. }` consults `PinnedStore` under a shared
    ///   read lock first, then `cold_stor_lru`.
    pub fn get_by_ptr(
        &self,
        key: &SubtreeKey,
        ptr: PackPtr,
    ) -> Result<Option<Vec<u8>>, NvmeError> {
        if ptr.is_empty() {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        match *key {
            SubtreeKey::Account(_) => {
                let hit = self.acct_lru.lock().get(&ptr)?;
                if hit.is_some() {
                    self.acct_lru_hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.misses.fetch_add(1, Ordering::Relaxed);
                }
                Ok(hit)
            }
            SubtreeKey::Storage { owner, .. } => {
                if let Some(blob) = self.pinned.read().get(owner, ptr)? {
                    self.pinned_hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(Some(blob));
                }
                let hit = self.cold_stor_lru.lock().get(&ptr)?;
                if hit.is_some() {
                    self.cold_stor_lru_hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.misses.fetch_add(1, Ordering::Relaxed);
                }
                Ok(hit)
            }
        }
    }

    /// Insert a zstd-compressed bottom subtree keyed by its immutable [`PackPtr`].
    ///
    /// - `SubtreeKey::Account` writes to `acct_lru`.
    /// - `SubtreeKey::Storage { owner, .. }` writes to `PinnedStore` if `owner` is
    ///   pinned and within `pin_budget_gib`, else `cold_stor_lru`.
    pub fn put_by_ptr(
        &self,
        key: &SubtreeKey,
        ptr: PackPtr,
        blob: &[u8],
    ) -> Result<(), NvmeError> {
        if ptr.is_empty() {
            return Ok(());
        }
        match *key {
            SubtreeKey::Account(_) => {
                self.acct_lru.lock().put(ptr, blob)?;
            }
            SubtreeKey::Storage { owner, .. } => {
                // Fast path: check under shared read lock so unpinned storage fills
                // never contend with concurrent pinned reads.
                if !self.pinned.read().is_pinned(owner) {
                    self.cold_stor_lru.lock().put(ptr, blob)?;
                    return Ok(());
                }
                let budget = gib_to_bytes(self.config.pin_budget_gib);
                let updated_pin = {
                    let mut pinned = self.pinned.write();
                    if !pinned.is_pinned(owner) {
                        false
                    } else if pinned.contains_ptr(owner, ptr) {
                        true
                    } else if budget == 0
                        || pinned.used_bytes().saturating_add(blob.len() as u64) > budget
                    {
                        false
                    } else {
                        let updated = pinned.put_if_pinned(owner, ptr, blob)?;
                        if updated {
                            let new_bytes = pinned.contract_bytes(owner);
                            if let Some(st) = self.pin_stats.lock().get_mut(&owner) {
                                st.approx_zstd_bytes = new_bytes;
                            }
                        }
                        updated
                    }
                };
                if updated_pin {
                    self.cold_stor_lru.lock().remove(&ptr);
                } else {
                    self.cold_stor_lru.lock().put(ptr, blob)?;
                }
            }
        }
        Ok(())
    }

    /// Insert a zstd-compressed bottom subtree strictly into the ephemeral LRU
    /// (`acct_lru` or `cold_stor_lru`), bypassing `PinnedStore`.
    ///
    /// Used when an in-flight older `ReadView` misses on a superseded `PackPtr`
    /// so dead pointers can never be re-inserted into `PinnedStore`.
    pub fn put_cold_by_ptr(
        &self,
        key: &SubtreeKey,
        ptr: PackPtr,
        blob: &[u8],
    ) -> Result<(), NvmeError> {
        if ptr.is_empty() {
            return Ok(());
        }
        match *key {
            SubtreeKey::Account(_) => {
                self.acct_lru.lock().put(ptr, blob)?;
            }
            SubtreeKey::Storage { .. } => {
                self.cold_stor_lru.lock().put(ptr, blob)?;
            }
        }
        Ok(())
    }

    /// Remove a specific [`PackPtr`] entry from Tier 1 NVMe (e.g. after detecting bit-rot).
    pub fn remove_ptr(&self, key: &SubtreeKey, ptr: PackPtr) {
        if ptr.is_empty() {
            return;
        }
        match *key {
            SubtreeKey::Account(_) => {
                self.acct_lru.lock().remove(&ptr);
            }
            SubtreeKey::Storage { owner, .. } => {
                if self.pinned.read().is_pinned(owner) {
                    self.pinned.write().remove_ptr(owner, ptr);
                }
                self.cold_stor_lru.lock().remove(&ptr);
            }
        }
    }

    /// Pin a contract's complete bottom subtrees keyed by [`PackPtr`], strictly
    /// enforcing `config.pin_budget_gib`.
    ///
    /// Returns `Ok(0)` without pinning if `pin_budget_gib == 0` or the contract
    /// would exceed the configured budget (updating `pin_stats[owner].approx_zstd_bytes`
    /// with the exact byte footprint so `PinPlanner` does not loop on stale estimates).
    pub fn pin_contract_ptrs<I, B>(&self, owner: B256, entries: I) -> Result<u64, NvmeError>
    where
        I: IntoIterator<Item = (PackPtr, B)>,
        B: AsRef<[u8]>,
    {
        let budget = gib_to_bytes(self.config.pin_budget_gib);
        if budget == 0 {
            return Ok(0);
        }

        // Deduplicate by PackPtr (last wins) and skip empty pointers so budget accounting is exact.
        let mut dedup: HashMap<PackPtr, Vec<u8>> = HashMap::new();
        for (ptr, blob) in entries {
            if !ptr.is_empty() {
                dedup.insert(ptr, blob.as_ref().to_vec());
            }
        }
        let incoming_bytes: u64 = dedup.values().map(|b| b.len() as u64).sum();
        let ptrs: Vec<PackPtr> = dedup.keys().copied().collect();

        let stored = {
            let mut pinned = self.pinned.write();
            let cur_other_bytes = pinned.used_bytes().saturating_sub(pinned.contract_bytes(owner));
            if cur_other_bytes.saturating_add(incoming_bytes) > budget {
                if incoming_bytes > 0 {
                    if let Some(st) = self.pin_stats.lock().get_mut(&owner) {
                        st.approx_zstd_bytes = incoming_bytes;
                    }
                }
                return Ok(0);
            }
            let stored = pinned.pin_contract_ptrs(owner, dedup)?;
            let mut pin_stats = self.pin_stats.lock();
            let st = pin_stats.entry(owner).or_insert_with(|| PinStats::new(stored));
            st.pinned = true;
            if stored > 0 {
                st.approx_zstd_bytes = stored;
            }
            stored
        };

        // Reclaim any duplicate cold-storage LRU entries for newly pinned pointers.
        if !ptrs.is_empty() {
            let mut cold = self.cold_stor_lru.lock();
            for ptr in ptrs {
                cold.remove(&ptr);
            }
        }

        Ok(stored)
    }

    /// Atomically remove superseded [`PackPtr`]s and append new [`PackPtr`]s
    /// for a pinned contract while enforcing `config.pin_budget_gib`.
    ///
    /// Returns `Ok(false)` if `owner` is not pinned or if the update would cause
    /// `PinnedStore` to exceed `pin_budget_gib` (in which case `owner` is cleanly
    /// unpinned and its `approx_zstd_bytes` is updated). If any write fails, `owner`
    /// is unpinned cleanly before returning `Err`.
    pub fn update_pinned_contract_ptrs(
        &self,
        owner: B256,
        remove: &[PackPtr],
        add: &[(PackPtr, &[u8])],
    ) -> Result<bool, NvmeError> {
        let budget = gib_to_bytes(self.config.pin_budget_gib);
        let updated = {
            let mut pinned = self.pinned.write();
            let Some((projected_total, projected_contract)) =
                pinned.projected_update_bytes(owner, remove, add)
            else {
                return Ok(false);
            };
            if budget == 0 || projected_total > budget {
                if pinned.unpin_contract(owner).is_err() {
                    pinned.force_remove_in_memory(owner);
                }
                if let Some(st) = self.pin_stats.lock().get_mut(&owner) {
                    st.pinned = false;
                    if projected_contract > 0 {
                        st.approx_zstd_bytes = projected_contract;
                    }
                }
                return Ok(false);
            }
            match pinned.update_contract_ptrs(owner, remove, add) {
                Ok(updated) => {
                    if updated {
                        let new_bytes = pinned.contract_bytes(owner);
                        if let Some(st) = self.pin_stats.lock().get_mut(&owner) {
                            st.approx_zstd_bytes = new_bytes;
                        }
                    }
                    updated
                }
                Err(e) => {
                    if pinned.unpin_contract(owner).is_err() {
                        pinned.force_remove_in_memory(owner);
                    }
                    if let Some(st) = self.pin_stats.lock().get_mut(&owner) {
                        st.pinned = false;
                    }
                    return Err(e);
                }
            }
        };

        if updated && !add.is_empty() {
            let mut cold = self.cold_stor_lru.lock();
            for &(ptr, _) in add {
                cold.remove(&ptr);
            }
        }

        Ok(updated)
    }

    /// Unpin a contract from `PinnedStore` and clear its `pinned` flag in RAM.
    pub fn unpin_contract(&self, owner: B256) -> Result<u64, NvmeError> {
        let mut pinned = self.pinned.write();
        let freed = pinned.unpin_contract(owner)?;
        if let Some(st) = self.pin_stats.lock().get_mut(&owner) {
            st.pinned = false;
        }
        Ok(freed)
    }

    /// Whether `owner` is currently pinned in `PinnedStore`.
    pub fn is_pinned(&self, owner: B256) -> bool {
        self.pinned.read().is_pinned(owner)
    }

    /// Snapshot the current set of pinned contract owners under a single shared read lock.
    pub fn pinned_owners_set(&self) -> HashSet<B256> {
        self.pinned.read().contracts.keys().copied().collect()
    }

    /// Remaining pin byte budget available for pinning or replacing `owner`.
    pub fn remaining_pin_budget_for(&self, owner: B256) -> u64 {
        let budget = gib_to_bytes(self.config.pin_budget_gib);
        let pinned = self.pinned.read();
        let cur_other_bytes = pinned.used_bytes().saturating_sub(pinned.contract_bytes(owner));
        budget.saturating_sub(cur_other_bytes)
    }

    /// Update `pin_stats[owner].approx_zstd_bytes` when exact byte footprint is observed.
    pub fn update_approx_zstd_bytes(&self, owner: B256, actual_bytes: u64) {
        if actual_bytes == 0 {
            return;
        }
        if let Some(st) = self.pin_stats.lock().get_mut(&owner) {
            st.approx_zstd_bytes = actual_bytes;
        }
    }

    /// Record a storage subtree cache miss for `owner` at `block`, updating its
    /// RAM-only EWMA miss counter and approximate byte footprint.
    pub fn record_storage_miss(&self, owner: B256, approx_zstd_bytes: u64, block: u64) {
        let mut pin_stats = self.pin_stats.lock();
        let st = pin_stats.entry(owner).or_insert_with(|| PinStats::new(approx_zstd_bytes));
        if approx_zstd_bytes > 0 {
            st.approx_zstd_bytes = approx_zstd_bytes;
        }
        PinPlanner::record_miss(st, block, self.config.pin_ewma_half_life_blocks);
    }

    /// Replace or insert the RAM-only [`PinStats`] for `owner`.
    pub fn set_pin_stats(&self, owner: B256, stats: PinStats) {
        self.pin_stats.lock().insert(owner, stats);
    }

    /// Read tracked [`PinStats`] for `owner`.
    pub fn pin_stats(&self, owner: &B256) -> Option<PinStats> {
        self.pin_stats.lock().get(owner).copied()
    }

    /// Compute a Pareto pin rebalance plan, draining lock-free `PinnedStore` hit
    /// counters into `pin_stats`, syncing exact pinned byte sizes, decaying all
    /// contracts' EWMA counters to `current_block`, and pruning unpinned entries
    /// with `ewma_misses < 0.01`, ranking strictly by `PinStats::pin_score()`.
    pub fn plan_rebalance(&self, current_block: Option<u64>) -> RebalancePlan {
        let pinned = self.pinned.read();
        let used_pin_bytes = pinned.used_bytes();
        let drained_hits = pinned.drain_pending_hits();
        let mut pin_stats = self.pin_stats.lock();

        for (owner, hits, actual_bytes) in drained_hits {
            let st = pin_stats.entry(owner).or_insert_with(|| PinStats::new(actual_bytes));
            st.pinned = true;
            if actual_bytes > 0 {
                st.approx_zstd_bytes = actual_bytes;
            }
            if hits > 0 {
                if let Some(block) = current_block {
                    PinPlanner::record_misses(
                        st,
                        block,
                        hits as f64,
                        self.config.pin_ewma_half_life_blocks,
                    );
                } else {
                    st.ewma_misses += hits as f64;
                }
            }
        }

        if let Some(block) = current_block {
            PinPlanner::decay_all(&mut pin_stats, block, self.config.pin_ewma_half_life_blocks);
        } else {
            PinPlanner::prune_negligible(&mut pin_stats);
        }
        PinPlanner::plan_rebalance(&self.config, &pin_stats, used_pin_bytes)
    }

    /// Flush active `pinned.<gen>.db` and `pinned.idx` durably to disk.
    pub fn flush_pinned(&self) -> Result<(), NvmeError> {
        self.pinned.write().flush()
    }

    /// Current NVMe tier usage and hit/miss counters.
    pub fn stats(&self) -> NvmeStats {
        let (pinned_contracts, pinned_bytes) = {
            let p = self.pinned.read();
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

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::PackDepth;
    use tempfile::tempdir;

    fn bytes_to_gib(bytes: u64) -> f64 {
        (bytes as f64) / GIB_F64
    }

    fn owner(byte: u8) -> B256 {
        B256::repeat_byte(byte)
    }

    fn dep(byte: u8) -> B256 {
        B256::repeat_byte(byte)
    }

    fn ptr(pack_id: u32, offset: u32, len: u32) -> PackPtr {
        PackPtr { pack_id, offset, len }
    }

    #[test]
    fn disk_lru_exact_byte_budget_recency_and_bit_rot_detection() {
        let dir = tempdir().unwrap();
        let mut lru: DiskLru<PackPtr> = DiskLru::open(dir.path(), "acct", 1000).unwrap();

        let p1 = ptr(1, 0, 300);
        let p2 = ptr(1, 300, 300);
        let p3 = ptr(1, 600, 300);
        let p4 = ptr(1, 900, 300);
        let p5 = ptr(1, 1200, 100);
        let p_big = ptr(1, 1300, 1001);

        // Insert 3 × 300 B = 900 B <= 1000 B.
        assert!(lru.put(p1, &vec![0x11; 300]).unwrap());
        assert!(lru.put(p2, &vec![0x22; 300]).unwrap());
        assert!(lru.put(p3, &vec![0x33; 300]).unwrap());
        assert_eq!(lru.used_bytes(), 900);
        assert_eq!(lru.len(), 3);

        // Touch p1 so p2 becomes the LRU victim.
        assert_eq!(lru.get(&p1).unwrap().unwrap(), vec![0x11; 300]);

        // Inserting p4 (300 B) exceeds 1000 B -> evicts p2, keeping p1, p3, p4.
        assert!(lru.put(p4, &vec![0x44; 300]).unwrap());
        assert_eq!(lru.used_bytes(), 900);
        assert!(lru.get(&p2).unwrap().is_none());
        assert_eq!(lru.get(&p1).unwrap().unwrap(), vec![0x11; 300]);
        assert_eq!(lru.get(&p3).unwrap().unwrap(), vec![0x33; 300]);
        assert_eq!(lru.get(&p4).unwrap().unwrap(), vec![0x44; 300]);

        // Overwriting p4 with a 600 B blob forces eviction of p1 (LRU after touching p1, p3, p4).
        assert!(lru.put(p4, &vec![0x45; 600]).unwrap());
        assert_eq!(lru.used_bytes(), 900);
        assert!(lru.get(&p1).unwrap().is_none());
        assert_eq!(lru.get(&p3).unwrap().unwrap(), vec![0x33; 300]);
        assert_eq!(lru.get(&p4).unwrap().unwrap(), vec![0x45; 600]);

        // Single blob larger than budget is rejected without evicting existing entries.
        assert!(!lru.put(p_big, &vec![0x99; 1001]).unwrap());
        assert_eq!(lru.used_bytes(), 900);
        assert_eq!(lru.len(), 2);

        // Exact boundary fit: 100 B brings total to exactly 1000 B.
        assert!(lru.put(p5, &vec![0x55; 100]).unwrap());
        assert_eq!(lru.used_bytes(), 1000);
        assert_eq!(lru.len(), 3);

        // Bit-rot detection: corrupt the last byte of the segment file holding p5 -> Corrupt + evicted.
        let mut seg_paths: Vec<PathBuf> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("log"))
            .collect();
        seg_paths.sort();
        let active_seg = seg_paths.last().unwrap();
        let mut raw = fs::read(active_seg).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        fs::write(active_seg, &raw).unwrap();

        assert!(matches!(lru.get(&p5), Err(NvmeError::Corrupt(_))));
        // Corrupt entry was evicted automatically, so subsequent lookup is a clean miss.
        assert!(lru.get(&p5).unwrap().is_none());
        assert_eq!(lru.used_bytes(), 900);
    }

    #[test]
    fn disk_lru_reclaims_segments_and_compacts_under_churn() {
        let dir = tempdir().unwrap();
        let budget = 8 * 1024;
        let mut lru: DiskLru<PackPtr> = DiskLru::open(dir.path(), "churn", budget).unwrap();

        let hot = ptr(1, 0, 1024);
        lru.put(hot, &vec![0xaa; 1024]).unwrap();
        for i in 1..200u32 {
            if i % 5 == 0 {
                assert_eq!(lru.get(&hot).unwrap().unwrap(), vec![0xaa; 1024]);
            }
            let k = ptr(1, i * 1024, 1024);
            lru.put(k, &vec![(i & 0xff) as u8; 1024]).unwrap();
            assert!(lru.used_bytes() <= budget);
        }

        // Hot key survived compaction with intact checksum, and disk footprint stayed bounded.
        assert_eq!(lru.get(&hot).unwrap().unwrap(), vec![0xaa; 1024]);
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
        let nvme = NvmeTier::open(dir.path(), cfg, dep(0x01)).unwrap();

        // Populate account LRU to full 4096 B (4 × 1024 B).
        for p in 0..4u32 {
            let pp = ptr(1, p * 1024, 1024);
            nvme.put_by_ptr(&SubtreeKey::Account(p), pp, &vec![p as u8; 1024]).unwrap();
        }
        assert_eq!(nvme.stats().acct_lru_bytes, 4096);

        // Flood cold-storage LRU with 50 × 512 B = 25 KiB of unpinned storage subtrees.
        for i in 0..50u32 {
            let key = SubtreeKey::Storage { owner: owner(0x55), depth: PackDepth::D4, prefix: i };
            let pp = ptr(2, i * 512, 512);
            nvme.put_by_ptr(&key, pp, &vec![(i & 0xff) as u8; 512]).unwrap();
        }

        // Cold storage LRU stayed strictly within its 2048 B budget...
        let st = nvme.stats();
        assert_eq!(st.cold_stor_lru_bytes, 2048);
        assert_eq!(st.cold_stor_lru_entries, 4);

        // ...and ZERO hot account subtrees were evicted!
        assert_eq!(st.acct_lru_bytes, 4096);
        assert_eq!(st.acct_lru_entries, 4);
        for p in 0..4u32 {
            let pp = ptr(1, p * 1024, 1024);
            let got = nvme.get_by_ptr(&SubtreeKey::Account(p), pp).unwrap();
            assert_eq!(got, Some(vec![p as u8; 1024]));
        }
    }

    #[test]
    fn ewma_decay_pruning_and_hysteresis_swap_policy() {
        let half_life = 1800u64;
        let mut st = PinStats::new(8192);
        PinPlanner::record_misses(&mut st, 1000, 16.0, half_life);
        assert!((st.ewma_misses - 16.0).abs() < 1e-12);

        // After exactly one half-life (1800 blocks), EWMA halves before adding the new miss.
        PinPlanner::record_miss(&mut st, 2800, half_life);
        assert!((st.ewma_misses - 9.0).abs() < 1e-9);
        assert_eq!(st.ewma_last_block, 2800);

        // After another half-life with no misses, pure decay halves again.
        PinPlanner::decay_ewma(&mut st, 4600, half_life);
        assert!((st.ewma_misses - 4.5).abs() < 1e-9);

        // Decay pruning: unpinned entries with ewma_misses < 0.01 are pruned, pinned entries kept.
        let mut map = HashMap::new();
        let cold_stale = owner(0x91);
        let cold_active = owner(0x92);
        let pinned_quiet = owner(0x93);

        let mut s_stale = PinStats::new(4096);
        PinPlanner::record_misses(&mut s_stale, 100, 1.0, half_life);
        map.insert(cold_stale, s_stale);

        let mut s_active = PinStats::new(4096);
        PinPlanner::record_misses(&mut s_active, 100, 1000.0, half_life);
        map.insert(cold_active, s_active);

        let mut s_pinned = PinStats::new(4096);
        s_pinned.pinned = true;
        PinPlanner::record_misses(&mut s_pinned, 100, 0.5, half_life);
        map.insert(pinned_quiet, s_pinned);

        // Advance 10 half-lives (2^-10 ~= 0.000976): cold_stale < 0.01 (pruned),
        // cold_active ~= 0.976 (kept), pinned_quiet < 0.01 but pinned (kept).
        PinPlanner::decay_all(&mut map, 100 + 10 * half_life, half_life);
        assert!(!map.contains_key(&cold_stale));
        assert!(map.contains_key(&cold_active));
        assert!(map.contains_key(&pinned_quiet));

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
        let mut sa = PinStats::new(8192);
        sa.pinned = true;
        sa.ewma_misses = 10.0; // score = 10 / 8192
        contracts.insert(pinned_a, sa);

        // Candidate at 1.49x score -> MUST NOT swap.
        let mut sb = PinStats::new(8192);
        sb.ewma_misses = 14.9;
        contracts.insert(cand_b, sb);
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
        let mut sc = PinStats::new(4096);
        sc.ewma_misses = 7.9;
        contracts_free.insert(cand_b, sc);
        let plan_below_min = PinPlanner::plan_rebalance(&cfg, &contracts_free, 0);
        assert!(plan_below_min.promote.is_empty());

        // Candidate meeting `pin_promote_min_misses` with free budget -> promoted without demotion.
        contracts_free.get_mut(&cand_b).unwrap().ewma_misses = 8.0;
        let plan_free = PinPlanner::plan_rebalance(&cfg, &contracts_free, 0);
        assert_eq!(plan_free.promote, vec![cand_b]);
        assert!(plan_free.demote.is_empty());

        // End-to-end NvmeTier::plan_rebalance prunes stale unpinned entries from RAM.
        let dir = tempdir().unwrap();
        let nvme = NvmeTier::open(dir.path(), cfg, dep(0x07)).unwrap();
        nvme.record_storage_miss(cold_stale, 4096, 100);
        assert!(nvme.pin_stats(&cold_stale).is_some());
        let _ = nvme.plan_rebalance(Some(100 + 10 * half_life));
        assert!(nvme.pin_stats(&cold_stale).is_none());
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
        let big = owner(0x10);
        let mut s_big = PinStats::new(40 * 1024);
        s_big.ewma_misses = 100.0;
        contracts.insert(big, s_big);

        let dense1 = owner(0x11);
        let mut s_d1 = PinStats::new(4096);
        s_d1.ewma_misses = 20.0;
        contracts.insert(dense1, s_d1);

        let dense2 = owner(0x12);
        let mut s_d2 = PinStats::new(8192);
        s_d2.ewma_misses = 30.0;
        contracts.insert(dense2, s_d2);

        let plan = PinPlanner::plan_rebalance(&cfg, &contracts, 0);
        assert_eq!(plan.promote, vec![dense1, dense2]);
        assert!(plan.demote.is_empty());
    }

    #[test]
    fn pinned_store_persists_across_clean_restart_and_wipes_on_deployment_mismatch() {
        let dir = tempdir().unwrap();
        let cfg = NvmeConfig {
            pin_budget_gib: bytes_to_gib(64 * 1024),
            acct_lru_gib: bytes_to_gib(8 * 1024),
            cold_stor_lru_gib: bytes_to_gib(8 * 1024),
            ..NvmeConfig::default()
        };

        let c1 = owner(0xaa);
        let c2 = owner(0xbb);
        let dep1 = dep(0x11);
        let dep2 = dep(0x22);

        let p_c1_0 = ptr(1, 16, 9);
        let p_c1_7 = ptr(1, 25, 9);
        let p_c1_7_v2 = ptr(2, 16, 17);
        let p_c2_3 = ptr(1, 34, 9);

        {
            let nvme = NvmeTier::open(dir.path(), cfg.clone(), dep1).unwrap();
            nvme.pin_contract_ptrs(
                c1,
                vec![(p_c1_0, b"blob-c1-0".to_vec()), (p_c1_7, b"blob-c1-7".to_vec())],
            )
            .unwrap();
            nvme.pin_contract_ptrs(c2, vec![(p_c2_3, b"blob-c2-3".to_vec())]).unwrap();

            // Atomically replace superseded PackPtr p_c1_7 with p_c1_7_v2.
            assert!(nvme
                .update_pinned_contract_ptrs(c1, &[p_c1_7], &[(p_c1_7_v2, b"blob-c1-7-updated")])
                .unwrap());
            nvme.flush_pinned().unwrap();

            // No meta.json file is ever created.
            assert!(!dir.path().join("meta.json").exists());
        }

        // Reopen with same deployment_id: all pinned data survives and pin_stats is seeded.
        {
            let nvme = NvmeTier::open(dir.path(), cfg.clone(), dep1).unwrap();
            assert!(nvme.is_pinned(c1));
            assert!(nvme.is_pinned(c2));
            let sk_c1 = SubtreeKey::Storage { owner: c1, depth: PackDepth::D2, prefix: 0 };
            let sk_c2 = SubtreeKey::Storage { owner: c2, depth: PackDepth::D2, prefix: 3 };

            assert_eq!(nvme.get_by_ptr(&sk_c1, p_c1_0).unwrap(), Some(b"blob-c1-0".to_vec()));
            assert_eq!(nvme.get_by_ptr(&sk_c1, p_c1_7).unwrap(), None);
            assert_eq!(
                nvme.get_by_ptr(&sk_c1, p_c1_7_v2).unwrap(),
                Some(b"blob-c1-7-updated".to_vec())
            );
            assert_eq!(nvme.get_by_ptr(&sk_c2, p_c2_3).unwrap(), Some(b"blob-c2-3".to_vec()));

            let st_c1 = nvme.pin_stats(&c1).unwrap();
            assert!(st_c1.pinned);
            assert_eq!(st_c1.approx_zstd_bytes, 9 + 17);
            assert_eq!(st_c1.ewma_misses, cfg.pin_promote_min_misses.max(1.0));
        }

        // Reopen with DIFFERENT deployment_id -> wipes pinned.idx + pinned.db cleanly empty!
        {
            let nvme = NvmeTier::open(dir.path(), cfg, dep2).unwrap();
            assert!(!nvme.is_pinned(c1));
            assert!(!nvme.is_pinned(c2));
            assert_eq!(nvme.stats().pinned_contracts, 0);
            assert_eq!(nvme.stats().pinned_bytes, 0);
            let sk_c1 = SubtreeKey::Storage { owner: c1, depth: PackDepth::D2, prefix: 0 };
            assert_eq!(nvme.get_by_ptr(&sk_c1, p_c1_0).unwrap(), None);

            // Can pin fresh data under dep2 cleanly.
            let stored = nvme.pin_contract_ptrs(c1, vec![(p_c1_0, b"fresh-dep2".to_vec())]).unwrap();
            assert_eq!(stored, 10);
            assert_eq!(nvme.get_by_ptr(&sk_c1, p_c1_0).unwrap(), Some(b"fresh-dep2".to_vec()));
        }
    }

    #[test]
    fn pin_contract_ptrs_enforces_budget_and_restart_budget_lowering() {
        let dir = tempdir().unwrap();
        let c1 = owner(0x01);
        let c2 = owner(0x02);
        let c3 = owner(0x03);
        let c4 = owner(0x04);
        let d = dep(0x42);

        // Run 1: 24 KiB budget fits 3 × 8 KiB contracts, rejects 4th contract over budget.
        {
            let cfg = NvmeConfig {
                pin_budget_gib: bytes_to_gib(24 * 1024),
                acct_lru_gib: bytes_to_gib(4096),
                cold_stor_lru_gib: bytes_to_gib(4096),
                ..NvmeConfig::default()
            };
            let nvme = NvmeTier::open(dir.path(), cfg, d).unwrap();
            assert_eq!(
                nvme.pin_contract_ptrs(c1, vec![(ptr(1, 0, 8192), vec![0x01; 8192])]).unwrap(),
                8192
            );
            assert_eq!(
                nvme.pin_contract_ptrs(c2, vec![(ptr(1, 8192, 8192), vec![0x02; 8192])]).unwrap(),
                8192
            );
            assert_eq!(
                nvme.pin_contract_ptrs(c3, vec![(ptr(1, 16384, 8192), vec![0x03; 8192])]).unwrap(),
                8192
            );
            // 4th contract exceeds 24 KiB budget -> rejected with Ok(0), not pinned.
            assert_eq!(
                nvme.pin_contract_ptrs(c4, vec![(ptr(1, 24576, 8192), vec![0x04; 8192])]).unwrap(),
                0
            );
            assert!(!nvme.is_pinned(c4));
            assert_eq!(nvme.stats().pinned_bytes, 24 * 1024);
        }

        // Run 2: restart with budget lowered to 16 KiB -> drops 1 contract, keeps 2 intact.
        {
            let cfg_smaller = NvmeConfig {
                pin_budget_gib: bytes_to_gib(16 * 1024),
                acct_lru_gib: bytes_to_gib(4096),
                cold_stor_lru_gib: bytes_to_gib(4096),
                ..NvmeConfig::default()
            };
            let nvme = NvmeTier::open(dir.path(), cfg_smaller, d).unwrap();
            assert_eq!(nvme.stats().pinned_contracts, 2);
            assert_eq!(nvme.stats().pinned_bytes, 16 * 1024);
            // Deterministic tie-break drops c1, keeps c2 and c3.
            assert!(!nvme.is_pinned(c1));
            assert!(nvme.is_pinned(c2));
            assert!(nvme.is_pinned(c3));

            let sk2 = SubtreeKey::Storage { owner: c2, depth: PackDepth::D0, prefix: 0 };
            let sk3 = SubtreeKey::Storage { owner: c3, depth: PackDepth::D0, prefix: 0 };
            assert_eq!(
                nvme.get_by_ptr(&sk2, ptr(1, 8192, 8192)).unwrap(),
                Some(vec![0x02; 8192])
            );
            assert_eq!(
                nvme.get_by_ptr(&sk3, ptr(1, 16384, 8192)).unwrap(),
                Some(vec![0x03; 8192])
            );
        }
    }

    #[test]
    fn pin_budget_zero_disables_pinning_and_clears_existing_pins() {
        let dir = tempdir().unwrap();
        let c1 = owner(0xde);
        let c2 = owner(0xad);
        let d = dep(0x99);

        {
            let cfg = NvmeConfig {
                pin_budget_gib: bytes_to_gib(16 * 1024),
                acct_lru_gib: bytes_to_gib(4096),
                cold_stor_lru_gib: bytes_to_gib(4096),
                ..NvmeConfig::default()
            };
            let nvme = NvmeTier::open(dir.path(), cfg, d).unwrap();
            nvme.pin_contract_ptrs(c1, vec![(ptr(1, 0, 4096), vec![0xde; 4096])]).unwrap();
            nvme.flush_pinned().unwrap();
            assert!(nvme.is_pinned(c1));
        }

        let cfg_zero = NvmeConfig {
            pin_budget_gib: 0.0,
            acct_lru_gib: bytes_to_gib(4096),
            cold_stor_lru_gib: bytes_to_gib(4096),
            ..NvmeConfig::default()
        };
        let nvme = NvmeTier::open(dir.path(), cfg_zero.clone(), d).unwrap();
        assert!(!nvme.is_pinned(c1));
        assert_eq!(nvme.stats().pinned_contracts, 0);
        assert_eq!(nvme.stats().pinned_bytes, 0);

        // Attempting to pin is a no-op when budget is 0.
        assert_eq!(
            nvme.pin_contract_ptrs(c2, vec![(ptr(1, 0, 1024), vec![0xad; 1024])]).unwrap(),
            0
        );
        assert!(!nvme.is_pinned(c2));

        // PinPlanner schedules demotion of any pinned contract when budget is 0.
        let mut contracts = HashMap::new();
        let mut s1 = PinStats::new(4096);
        s1.pinned = true;
        s1.ewma_misses = 100.0;
        contracts.insert(c1, s1);

        let mut s2 = PinStats::new(4096);
        s2.ewma_misses = 500.0;
        contracts.insert(c2, s2);

        let plan = PinPlanner::plan_rebalance(&cfg_zero, &contracts, 4096);
        assert!(plan.promote.is_empty());
        assert_eq!(plan.demote, vec![c1]);

        // Unpinned storage still routes cleanly through cold_stor_lru.
        let sk = SubtreeKey::Storage { owner: c2, depth: PackDepth::D0, prefix: 0 };
        let p = ptr(2, 0, 17);
        nvme.put_by_ptr(&sk, p, b"cold-storage-blob").unwrap();
        assert_eq!(nvme.get_by_ptr(&sk, p).unwrap(), Some(b"cold-storage-blob".to_vec()));
    }

    #[test]
    fn pinned_store_detects_bit_rot_and_unpin_frees_space() {
        let dir = tempdir().unwrap();
        let c1 = owner(0x77);
        let p1 = ptr(1, 16, 11);
        let mut store = PinnedStore::open(dir.path(), dep(0x05)).unwrap();
        let stored = store.pin_contract_ptrs(c1, vec![(p1, b"payload-one".to_vec())]).unwrap();
        assert_eq!(stored, 11);
        assert_eq!(store.get(c1, p1).unwrap(), Some(b"payload-one".to_vec()));

        // Flip a byte inside pinned.db payload -> keyed BLAKE3 error on read.
        let db_path = dir.path().join("pinned.db");
        let mut raw = fs::read(&db_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        fs::write(&db_path, &raw).unwrap();
        assert!(matches!(store.get(c1, p1), Err(NvmeError::Corrupt(_))));

        // Unpin resets pinned.db length to 0 when last contract is removed.
        let freed = store.unpin_contract(c1).unwrap();
        assert_eq!(freed, 11);
        assert_eq!(store.used_bytes(), 0);
        assert_eq!(store.disk_bytes(), 0);
        assert_eq!(fs::metadata(&db_path).unwrap().len(), 0);
    }

    #[test]
    fn pinned_store_rejects_corrupt_index_deployment_mismatch_and_compacts() {
        let dir = tempdir().unwrap();
        let c1 = owner(0x31);
        let c2 = owner(0x32);
        let d1 = dep(0xaa);
        let d2 = dep(0xbb);

        let p_c2 = ptr(1, 0, 2048);
        let mut last_c1 = ptr(1, 2048, 2048);
        {
            let mut store = PinnedStore::open(dir.path(), d1).unwrap();
            store.pin_contract_ptrs(c1, vec![(last_c1, vec![0x11; 2048])]).unwrap();
            store.pin_contract_ptrs(c2, vec![(p_c2, vec![0x22; 2048])]).unwrap();
            for v in 1..=10u32 {
                let next_ptr = ptr(1 + v, 0, 2048);
                assert!(store
                    .update_contract_ptrs(c1, &[last_c1], &[(next_ptr, &vec![v as u8; 2048])])
                    .unwrap());
                last_c1 = next_ptr;
            }
            let before_compact = store.disk_bytes();
            store.compact().unwrap();
            let after_compact = store.disk_bytes();
            assert!(
                after_compact < before_compact,
                "expected compact to reclaim dead space: before={before_compact} after={after_compact}"
            );
            assert_eq!(store.get(c1, last_c1).unwrap(), Some(vec![10u8; 2048]));
            assert_eq!(store.get(c2, p_c2).unwrap(), Some(vec![0x22; 2048]));
        }

        // Wrong deployment_id -> DeploymentMismatch on direct PinnedStore::open.
        assert!(matches!(
            PinnedStore::open(dir.path(), d2),
            Err(NvmeError::DeploymentMismatch { expected, found }) if expected == d2 && found == d1
        ));

        // Corrupt pinned.idx -> Corrupt on direct PinnedStore::open, auto-wiped by NvmeTier::open.
        let idx_path = dir.path().join("pinned.idx");
        let mut raw = fs::read(&idx_path).unwrap();
        raw[0] ^= 0xff;
        fs::write(&idx_path, &raw).unwrap();
        assert!(matches!(PinnedStore::open(dir.path(), d1), Err(NvmeError::Corrupt(_))));

        let nvme = NvmeTier::open(dir.path(), NvmeConfig::default(), d1).unwrap();
        assert_eq!(nvme.stats().pinned_contracts, 0);
        assert_eq!(nvme.stats().pinned_bytes, 0);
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
        let mut sa = PinStats::new(8192);
        sa.pinned = true;
        sa.ewma_misses = 8.0; // score = 8 / 8192 = 1 / 1024
        contracts.insert(a, sa);

        let mut sb = PinStats::new(8192);
        sb.pinned = true;
        sb.ewma_misses = 16.0; // score = 16 / 8192 = 2 / 1024
        contracts.insert(b, sb);

        // `big` needs 16 KiB (must evict BOTH a and b). At score = 2.5 / 1024 (ewma = 40),
        // it beats `a` by 2.5x but only beats `b` by 1.25x < 1.5x -> must NOT swap.
        let mut s_big = PinStats::new(16384);
        s_big.ewma_misses = 40.0;
        contracts.insert(big, s_big);
        let plan_no = PinPlanner::plan_rebalance(&cfg, &contracts, 16384);
        assert!(plan_no.promote.is_empty());
        assert!(plan_no.demote.is_empty());

        // At score = 3.0 / 1024 (ewma = 48), it beats BOTH `a` and `b` by >= 1.5x -> swaps both!
        contracts.get_mut(&big).unwrap().ewma_misses = 48.0;
        let plan_yes = PinPlanner::plan_rebalance(&cfg, &contracts, 16384);
        assert_eq!(plan_yes.promote, vec![big]);
        assert_eq!(plan_yes.demote, vec![a, b]);
    }

    #[test]
    fn pinned_hits_credit_ewma_and_restarted_pins_do_not_thrash() {
        let dir = tempdir().unwrap();
        let cfg = NvmeConfig {
            pin_budget_gib: bytes_to_gib(8192),
            pin_promote_min_misses: 8.0,
            pin_hysteresis: 1.5,
            pin_ewma_half_life_blocks: 100,
            pin_max_concurrent_jobs: 1,
            ..NvmeConfig::default()
        };
        let d = dep(0x51);
        let hot = owner(0x01);
        let cold = owner(0x02);
        let hot_ptr = ptr(1, 16, 8192);
        let hot_key = SubtreeKey::Storage { owner: hot, depth: PackDepth::D0, prefix: 0 };

        {
            let nvme = NvmeTier::open(dir.path(), cfg.clone(), d).unwrap();
            assert_eq!(nvme.pin_contract_ptrs(hot, vec![(hot_ptr, vec![0xaa; 8192])]).unwrap(), 8192);

            // Simulate 5 half-lives passing while `hot` serves 40 pinned hits.
            for _ in 0..40 {
                assert_eq!(nvme.get_by_ptr(&hot_key, hot_ptr).unwrap(), Some(vec![0xaa; 8192]));
            }
            // A cold contract records 10 misses (above pin_promote_min_misses = 8).
            for _ in 0..10 {
                nvme.record_storage_miss(cold, 8192, 600);
            }

            let plan = nvme.plan_rebalance(Some(600));
            assert!(
                plan.demote.is_empty() && plan.promote.is_empty(),
                "hot pinned contract with 40 hits must not be evicted by 10-miss cold contract: {plan:?}"
            );
            let hot_st = nvme.pin_stats(&hot).unwrap();
            assert!(hot_st.ewma_misses >= 40.0, "expected pinned hits credited, got {}", hot_st.ewma_misses);
            nvme.flush_pinned().unwrap();
        }

        // Restart at a high live block height (e.g. mainnet 22_000_000): seeded pin must NOT
        // immediately decay to 0 and get evicted by an 8-miss cold contract.
        {
            let nvme = NvmeTier::open(dir.path(), cfg, d).unwrap();
            assert!(nvme.is_pinned(hot));
            for _ in 0..8 {
                nvme.record_storage_miss(cold, 8192, 22_000_000);
            }
            let plan = nvme.plan_rebalance(Some(22_000_000));
            assert!(
                plan.demote.is_empty() && plan.promote.is_empty(),
                "restarted pinned contract must retain seeded floor without thrashing: {plan:?}"
            );
            let hot_st = nvme.pin_stats(&hot).unwrap();
            assert!((hot_st.ewma_misses - 8.0).abs() < 1e-9);
            assert_eq!(hot_st.ewma_last_block, 22_000_000);
        }
    }

    #[test]
    fn plan_rebalance_multi_job_evict_all_respects_promoted_bytes() {
        let cfg = NvmeConfig {
            pin_budget_gib: bytes_to_gib(16 * 1024),
            pin_promote_min_misses: 8.0,
            pin_hysteresis: 1.5,
            pin_max_concurrent_jobs: 2,
            ..NvmeConfig::default()
        };

        let p1 = owner(0x01);
        let p2 = owner(0x02);
        let c1 = owner(0x11);
        let c2 = owner(0x12);

        let mut contracts = HashMap::new();
        let mut sp1 = PinStats::new(4096);
        sp1.pinned = true;
        sp1.ewma_misses = 8.0;
        contracts.insert(p1, sp1);

        let mut sp2 = PinStats::new(4096);
        sp2.pinned = true;
        sp2.ewma_misses = 8.0;
        contracts.insert(p2, sp2);

        // c1 (8 KiB) fits in free budget (8 KiB used + 8 KiB = 16 KiB).
        let mut sc1 = PinStats::new(8192);
        sc1.ewma_misses = 200.0;
        contracts.insert(c1, sc1);

        // c2 (10 KiB) CANNOT fit alongside c1 (8 KiB) even if both p1 and p2 are evicted (18 > 16).
        let mut sc2 = PinStats::new(10 * 1024);
        sc2.ewma_misses = 200.0;
        contracts.insert(c2, sc2);

        let plan_no_overcommit = PinPlanner::plan_rebalance(&cfg, &contracts, 8192);
        assert_eq!(plan_no_overcommit.promote, vec![c1]);
        assert!(plan_no_overcommit.demote.is_empty());

        // When c2 is 8 KiB, evicting p1 + p2 leaves 8 KiB (promoted_bytes) + 8 KiB = 16 KiB -> fits!
        contracts.get_mut(&c2).unwrap().approx_zstd_bytes = 8192;
        let plan_fits = PinPlanner::plan_rebalance(&cfg, &contracts, 8192);
        assert_eq!(plan_fits.promote, vec![c1, c2]);
        assert_eq!(plan_fits.demote, vec![p1, p2]);
    }

    #[test]
    fn pinned_store_atomic_compact_crash_safety_and_legacy_v3_open() {
        let dir = tempdir().unwrap();
        let d = dep(0x66);
        let c1 = owner(0x41);
        let c2 = owner(0x42);
        let p1 = ptr(1, 0, 1024);
        let p2 = ptr(2, 0, 1024);
        let p3 = ptr(3, 0, 1024);

        // 1. Initial write creates gen 0 (`pinned.db`), compaction advances to gen 1 (`pinned.1.db`).
        {
            let mut store = PinnedStore::open(dir.path(), d).unwrap();
            assert_eq!(store.db_gen(), 0);
            store.pin_contract_ptrs(c1, vec![(p1, vec![0x11; 1024])]).unwrap();
            store.pin_contract_ptrs(c2, vec![(p2, vec![0x22; 1024])]).unwrap();
            store.update_contract_ptrs(c1, &[p1], &[(p3, &vec![0x33; 1024])]).unwrap();
            store.compact().unwrap();
            assert_eq!(store.db_gen(), 1);
            assert!(dir.path().join("pinned.1.db").exists());
            assert!(!dir.path().join("pinned.db").exists());
        }

        // 2. Simulate crash mid-compaction: truncated orphan `pinned.2.db` left behind while
        //    `pinned.idx` still points to gen 1 -> reopen MUST keep gen 1 intact and clean orphan.
        fs::write(dir.path().join("pinned.2.db"), b"partial-crash-data").unwrap();
        {
            let mut store = PinnedStore::open(dir.path(), d).unwrap();
            assert_eq!(store.db_gen(), 1);
            assert!(!dir.path().join("pinned.2.db").exists());
            assert_eq!(store.get(c1, p3).unwrap(), Some(vec![0x33; 1024]));
            assert_eq!(store.get(c2, p2).unwrap(), Some(vec![0x22; 1024]));

            // 3. Compact to gen 2, then simulate crash right before unlinking old `pinned.1.db`.
            store.compact().unwrap();
            assert_eq!(store.db_gen(), 2);
            assert!(dir.path().join("pinned.2.db").exists());
        }
        fs::write(dir.path().join("pinned.1.db"), b"old-gen-leftover").unwrap();
        {
            let store = PinnedStore::open(dir.path(), d).unwrap();
            assert_eq!(store.db_gen(), 2);
            assert!(!dir.path().join("pinned.1.db").exists());
            assert_eq!(store.get(c1, p3).unwrap(), Some(vec![0x33; 1024]));
            assert_eq!(store.get(c2, p2).unwrap(), Some(vec![0x22; 1024]));
        }

        // 4. Backward compatibility: open a legacy v3 `pinned.idx` + `pinned.db`.
        let legacy_dir = tempdir().unwrap();
        let payload = b"legacy-v3-blob";
        let hash = pinned_record_checksum(c1, p1, payload);
        let mut db_bytes = Vec::new();
        db_bytes.extend_from_slice(&hash);
        db_bytes.extend_from_slice(payload);
        fs::write(legacy_dir.path().join("pinned.db"), &db_bytes).unwrap();

        let mut v3_idx = Vec::new();
        v3_idx.extend_from_slice(&PINNED_INDEX_MAGIC);
        v3_idx.extend_from_slice(&PINNED_INDEX_VERSION_V3.to_le_bytes());
        v3_idx.extend_from_slice(&0u16.to_le_bytes());
        v3_idx.extend_from_slice(d.as_slice());
        v3_idx.extend_from_slice(&(db_bytes.len() as u64).to_le_bytes());
        v3_idx.extend_from_slice(&1u32.to_le_bytes());
        v3_idx.extend_from_slice(c1.as_slice());
        v3_idx.extend_from_slice(&1u32.to_le_bytes());
        v3_idx.extend_from_slice(&p1.pack_id.to_le_bytes());
        v3_idx.extend_from_slice(&p1.offset.to_le_bytes());
        v3_idx.extend_from_slice(&p1.len.to_le_bytes());
        v3_idx.extend_from_slice(&0u64.to_le_bytes());
        v3_idx.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        let idx_hash = blake3::hash(&v3_idx);
        v3_idx.extend_from_slice(idx_hash.as_bytes());
        fs::write(legacy_dir.path().join("pinned.idx"), &v3_idx).unwrap();

        let mut legacy_store = PinnedStore::open(legacy_dir.path(), d).unwrap();
        assert_eq!(legacy_store.db_gen(), 0);
        assert_eq!(legacy_store.get(c1, p1).unwrap(), Some(payload.to_vec()));
        legacy_store.compact().unwrap();
        assert_eq!(legacy_store.db_gen(), 1);
        assert_eq!(legacy_store.get(c1, p1).unwrap(), Some(payload.to_vec()));
    }

    #[test]
    fn pinned_store_budget_enforced_in_put_if_pinned_and_update() {
        let dir = tempdir().unwrap();
        let cfg = NvmeConfig {
            pin_budget_gib: bytes_to_gib(6144),
            acct_lru_gib: bytes_to_gib(4096),
            cold_stor_lru_gib: bytes_to_gib(8192),
            ..NvmeConfig::default()
        };
        let nvme = NvmeTier::open(dir.path(), cfg, dep(0x73)).unwrap();
        let c = owner(0x55);
        let p1 = ptr(1, 0, 4096);
        let p2 = ptr(1, 4096, 4096);
        let p3 = ptr(2, 0, 8192);
        let sk = SubtreeKey::Storage { owner: c, depth: PackDepth::D1, prefix: 0 };

        assert_eq!(nvme.pin_contract_ptrs(c, vec![(p1, vec![0x11; 4096])]).unwrap(), 4096);
        assert_eq!(nvme.stats().pinned_bytes, 4096);

        // `put_by_ptr` of another 4 KiB blob would reach 8 KiB > 6 KiB budget -> must NOT
        // grow PinnedStore past budget, and instead routes to cold_stor_lru.
        nvme.put_by_ptr(&sk, p2, &vec![0x22; 4096]).unwrap();
        assert_eq!(nvme.stats().pinned_bytes, 4096);
        assert_eq!(nvme.stats().cold_stor_lru_bytes, 4096);
        assert_eq!(nvme.get_by_ptr(&sk, p2).unwrap(), Some(vec![0x22; 4096]));

        // `update_pinned_contract_ptrs` growing contract to 8 KiB > 6 KiB budget -> cleanly
        // unpins contract and updates `approx_zstd_bytes` to 8192.
        assert!(!nvme
            .update_pinned_contract_ptrs(c, &[p1], &[(p3, &vec![0x33; 8192])])
            .unwrap());
        assert!(!nvme.is_pinned(c));
        assert_eq!(nvme.stats().pinned_bytes, 0);
        assert_eq!(nvme.pin_stats(&c).unwrap().approx_zstd_bytes, 8192);
    }
}
