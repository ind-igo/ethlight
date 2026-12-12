//! Low-RAM NVMe disk-backed sorted pointer tables and external merge-sort
//! for `ethlight`.
//!
//! Uses pure-std `std::os::unix::fs::FileExt::read_exact_at` (`pread`) with
//! zero `unsafe` code so the OS page cache handles hot/cold eviction cleanly
//! without heap RSS bloat or `mmap`/`SIGBUS` hazards.

#![forbid(unsafe_code)]

use crate::codec::{ContractMeta, PackDepth, PackPtr};
use crate::store::{AccountPtrTable, ImmutableKind, StoreError};
use alloy_primitives::{Bytes, B256};
use alloy_trie::Nibbles;
use serde::{Deserialize, Serialize};
use std::cmp::{Ordering as CmpOrdering, Reverse};
use std::collections::BinaryHeap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

/// Magic bytes for on-disk sorted index files (`ELIX`).
pub const DISK_INDEX_MAGIC: [u8; 4] = *b"ELIX";
/// On-disk sorted index format version.
pub const DISK_INDEX_VERSION: u16 = 1;
/// Fixed header length in bytes:
/// `magic(4) + version(2) + key_len(2) + val_len(2) + stride(2) + reserved(4) + record_count(8) + reserved2(8)`.
pub const DISK_INDEX_HEADER_LEN: usize = 32;
/// Fixed BLAKE3 trailer length (checksum over header + fencepost table).
pub const DISK_INDEX_TRAILER_LEN: usize = 32;
/// Default fencepost stride (1 key in RAM every 256 sorted records).
pub const DEFAULT_FENCEPOST_STRIDE: u16 = 256;

/// Default RAM budget for one [`ExternalSorter`] spill buffer (64 MiB).
pub const DEFAULT_SORTER_MEM_BYTES: usize = 64 * 1024 * 1024;
/// Maximum open sorted run files merged in a single k-way merge pass.
const MAX_MERGE_FANIN: usize = 128;
/// Number of records buffered per sequential cursor read.
const CURSOR_CHUNK_RECORDS: usize = 4096;

/// Magic bytes for the local warm-restart upper-trie + account-table cache (`ELUP`).
const UPPER_CACHE_MAGIC: [u8; 4] = *b"ELUP";
const UPPER_CACHE_VERSION: u16 = 3;
/// Active generation metadata filename inside `<nvme_dir>/idx/`.
pub const ACTIVE_META_FILENAME: &str = "active.meta";
const ACTIVE_META_VERSION: u32 = 3;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_temp_id() -> u64 {
    TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
}

#[cfg(unix)]
pub(crate) fn read_exact_at_file(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    file.read_exact_at(buf, offset)
}

#[cfg(not(unix))]
pub(crate) fn read_exact_at_file(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)
}

// ============================================================================
// DiskSortedTable<KEY_LEN, VAL_LEN>
// ============================================================================

/// Read-only sorted fixed-record disk table backed by `pread` (`FileExt::read_exact_at`)
/// plus an in-RAM sparse fencepost array (1 key every `stride` records).
pub struct DiskSortedTable<const KEY_LEN: usize, const VAL_LEN: usize> {
    file: Arc<File>,
    path: PathBuf,
    record_count: u64,
    stride: usize,
    fenceposts: Vec<[u8; KEY_LEN]>,
}

impl<const KEY_LEN: usize, const VAL_LEN: usize> std::fmt::Debug
    for DiskSortedTable<KEY_LEN, VAL_LEN>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiskSortedTable")
            .field("path", &self.path)
            .field("record_count", &self.record_count)
            .field("stride", &self.stride)
            .field("fenceposts", &self.fenceposts.len())
            .finish()
    }
}

impl<const KEY_LEN: usize, const VAL_LEN: usize> DiskSortedTable<KEY_LEN, VAL_LEN> {
    const REC_LEN: usize = KEY_LEN + VAL_LEN;

    /// Open and validate an existing `.idx` table, loading only its sparse fencepost
    /// array into RAM and verifying the BLAKE3 header+fencepost trailer.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)
            .map_err(|e| StoreError::Backend(format!("open disk index {}: {e}", path.display())))?;
        let file_len = file
            .metadata()
            .map_err(|e| StoreError::Backend(format!("stat disk index {}: {e}", path.display())))?
            .len();

        let min_len = (DISK_INDEX_HEADER_LEN + DISK_INDEX_TRAILER_LEN) as u64;
        if file_len < min_len {
            return Err(StoreError::Backend(format!(
                "disk index {} truncated ({file_len} bytes)",
                path.display()
            )));
        }

        let mut header = [0u8; DISK_INDEX_HEADER_LEN];
        read_exact_at_file(&file, &mut header, 0)
            .map_err(|e| StoreError::Backend(format!("read header {}: {e}", path.display())))?;

        if header[0..4] != DISK_INDEX_MAGIC {
            return Err(StoreError::Backend(format!(
                "invalid disk index magic in {}",
                path.display()
            )));
        }
        let version = u16::from_le_bytes([header[4], header[5]]);
        if version != DISK_INDEX_VERSION {
            return Err(StoreError::Backend(format!(
                "unsupported disk index version {version} in {}",
                path.display()
            )));
        }
        let key_len = u16::from_le_bytes([header[6], header[7]]) as usize;
        let val_len = u16::from_le_bytes([header[8], header[9]]) as usize;
        if key_len != KEY_LEN || val_len != VAL_LEN {
            return Err(StoreError::Backend(format!(
                "disk index {} record shape mismatch: file ({key_len}, {val_len}) vs expected ({KEY_LEN}, {VAL_LEN})",
                path.display()
            )));
        }
        let stride = u16::from_le_bytes([header[10], header[11]]) as usize;
        if stride == 0 {
            return Err(StoreError::Backend(format!(
                "disk index {} has zero stride",
                path.display()
            )));
        }
        let record_count = u64::from_le_bytes(header[16..24].try_into().unwrap());
        let expected_fenceposts = if record_count == 0 {
            0usize
        } else {
            usize::try_from(record_count.div_ceil(stride as u64)).map_err(|_| {
                StoreError::Backend(format!("fencepost count overflow in {}", path.display()))
            })?
        };

        let records_bytes = record_count
            .checked_mul(Self::REC_LEN as u64)
            .ok_or_else(|| StoreError::Backend("disk index byte size overflow".into()))?;
        let fencepost_bytes = (expected_fenceposts as u64)
            .checked_mul(KEY_LEN as u64)
            .ok_or_else(|| StoreError::Backend("disk index fencepost size overflow".into()))?;
        let fencepost_offset = (DISK_INDEX_HEADER_LEN as u64)
            .checked_add(records_bytes)
            .ok_or_else(|| StoreError::Backend("disk index offset overflow".into()))?;
        let trailer_offset = fencepost_offset
            .checked_add(fencepost_bytes)
            .ok_or_else(|| StoreError::Backend("disk index trailer offset overflow".into()))?;
        let expected_file_len = trailer_offset
            .checked_add(DISK_INDEX_TRAILER_LEN as u64)
            .ok_or_else(|| StoreError::Backend("disk index file len overflow".into()))?;

        if file_len != expected_file_len {
            return Err(StoreError::Backend(format!(
                "disk index {} size mismatch: actual {file_len}, expected {expected_file_len}",
                path.display()
            )));
        }

        let mut fp_raw = vec![0u8; fencepost_bytes as usize];
        if !fp_raw.is_empty() {
            read_exact_at_file(&file, &mut fp_raw, fencepost_offset).map_err(|e| {
                StoreError::Backend(format!("read fenceposts {}: {e}", path.display()))
            })?;
        }

        let mut trailer = [0u8; DISK_INDEX_TRAILER_LEN];
        read_exact_at_file(&file, &mut trailer, trailer_offset)
            .map_err(|e| StoreError::Backend(format!("read trailer {}: {e}", path.display())))?;

        let mut hasher = blake3::Hasher::new();
        hasher.update(&header);
        hasher.update(&fp_raw);
        if hasher.finalize().as_bytes() != &trailer {
            return Err(StoreError::Backend(format!(
                "disk index {} BLAKE3 checksum mismatch",
                path.display()
            )));
        }

        let mut fenceposts = Vec::with_capacity(expected_fenceposts);
        for chunk in fp_raw.chunks_exact(KEY_LEN) {
            let mut k = [0u8; KEY_LEN];
            k.copy_from_slice(chunk);
            if let Some(prev) = fenceposts.last() {
                if prev >= &k {
                    return Err(StoreError::Backend(format!(
                        "disk index {} fenceposts not strictly sorted",
                        path.display()
                    )));
                }
            }
            fenceposts.push(k);
        }

        Ok(Self {
            file: Arc::new(file),
            path,
            record_count,
            stride,
            fenceposts,
        })
    }

    pub fn record_count(&self) -> u64 {
        self.record_count
    }

    pub fn is_empty(&self) -> bool {
        self.record_count == 0
    }

    pub fn fencepost_count(&self) -> usize {
        self.fenceposts.len()
    }

    pub fn stride(&self) -> usize {
        self.stride
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Exact-key lookup: in-RAM binary search on fenceposts → at most ONE `pread`
    /// of a single `stride`-record block → in-block binary search.
    pub fn get(&self, key: &[u8; KEY_LEN]) -> Result<Option<[u8; VAL_LEN]>, StoreError> {
        if self.record_count == 0 {
            return Ok(None);
        }
        let block_idx = match self.fenceposts.binary_search(key) {
            Ok(idx) => {
                // Exact match on block's first record -> read just its value bytes.
                let rec_idx = (idx as u64) * (self.stride as u64);
                let val_off = (DISK_INDEX_HEADER_LEN as u64)
                    + rec_idx * (Self::REC_LEN as u64)
                    + (KEY_LEN as u64);
                let mut val = [0u8; VAL_LEN];
                read_exact_at_file(&self.file, &mut val, val_off).map_err(|e| {
                    StoreError::Backend(format!("pread {} at {val_off}: {e}", self.path.display()))
                })?;
                return Ok(Some(val));
            }
            Err(0) => return Ok(None),
            Err(ins) => ins - 1,
        };

        let start_rec = (block_idx as u64) * (self.stride as u64);
        let end_rec = (start_rec + self.stride as u64).min(self.record_count);
        let count = (end_rec - start_rec) as usize;
        let byte_len = count * Self::REC_LEN;
        let byte_off = (DISK_INDEX_HEADER_LEN as u64) + start_rec * (Self::REC_LEN as u64);

        // Fast path: stack buffer for standard block sizes (<= 16 KiB, zero heap alloc).
        let mut stack_buf = [0u8; 16_384];
        let mut heap_buf: Vec<u8>;
        let block: &mut [u8] = if byte_len <= stack_buf.len() {
            &mut stack_buf[..byte_len]
        } else {
            heap_buf = vec![0u8; byte_len];
            &mut heap_buf
        };

        read_exact_at_file(&self.file, block, byte_off).map_err(|e| {
            StoreError::Backend(format!("pread {} at {byte_off}: {e}", self.path.display()))
        })?;

        // Binary search records within the block (skip index 0 since fenceposts[block_idx] < key).
        let mut lo = 1usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let off = mid * Self::REC_LEN;
            let mid_key = &block[off..off + KEY_LEN];
            match mid_key.cmp(key.as_slice()) {
                CmpOrdering::Equal => {
                    let mut val = [0u8; VAL_LEN];
                    val.copy_from_slice(&block[off + KEY_LEN..off + Self::REC_LEN]);
                    return Ok(Some(val));
                }
                CmpOrdering::Less => lo = mid + 1,
                CmpOrdering::Greater => hi = mid,
            }
        }
        Ok(None)
    }

    /// Scan records starting at the first key `>= start_key`, invoking `f` for each record
    /// until `f` returns `Ok(false)` or the table ends.
    pub fn scan_from(
        &self,
        start_key: &[u8; KEY_LEN],
        mut f: impl FnMut(&[u8; KEY_LEN], &[u8; VAL_LEN]) -> Result<bool, StoreError>,
    ) -> Result<(), StoreError> {
        if self.record_count == 0 {
            return Ok(());
        }
        let pos = self.fenceposts.partition_point(|k| k < start_key);
        let mut block_idx = pos.saturating_sub(1);
        let mut block_buf = vec![0u8; self.stride * Self::REC_LEN];
        let mut first_block = true;

        while block_idx < self.fenceposts.len() {
            let start_rec = (block_idx as u64) * (self.stride as u64);
            let end_rec = (start_rec + self.stride as u64).min(self.record_count);
            let count = (end_rec - start_rec) as usize;
            let byte_len = count * Self::REC_LEN;
            let byte_off = (DISK_INDEX_HEADER_LEN as u64) + start_rec * (Self::REC_LEN as u64);

            read_exact_at_file(&self.file, &mut block_buf[..byte_len], byte_off).map_err(|e| {
                StoreError::Backend(format!(
                    "pread scan {} at {byte_off}: {e}",
                    self.path.display()
                ))
            })?;

            let start_in_block = if first_block {
                first_block = false;
                let mut lo = 0usize;
                let mut hi = count;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let off = mid * Self::REC_LEN;
                    if &block_buf[off..off + KEY_LEN] < start_key.as_slice() {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                lo
            } else {
                0
            };

            for i in start_in_block..count {
                let off = i * Self::REC_LEN;
                let mut k = [0u8; KEY_LEN];
                k.copy_from_slice(&block_buf[off..off + KEY_LEN]);
                let mut v = [0u8; VAL_LEN];
                v.copy_from_slice(&block_buf[off + KEY_LEN..off + Self::REC_LEN]);
                if !f(&k, &v)? {
                    return Ok(());
                }
            }

            block_idx += 1;
        }
        Ok(())
    }

    /// Create a buffered sequential streaming cursor over all records in sorted order.
    pub fn cursor(&self) -> DiskTableCursor<'_, KEY_LEN, VAL_LEN> {
        DiskTableCursor {
            table: self,
            next_rec: 0,
            buf: Vec::new(),
            buf_pos: 0,
            buf_len: 0,
        }
    }

    /// Iterate over every `(key, val)` in sorted order using large sequential reads.
    pub fn for_each(
        &self,
        mut f: impl FnMut(&[u8; KEY_LEN], &[u8; VAL_LEN]) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let mut cur = self.cursor();
        while let Some((k, v)) = cur.next_record()? {
            f(&k, &v)?;
        }
        Ok(())
    }
}

/// Sequential buffered streaming cursor over a [`DiskSortedTable`].
pub struct DiskTableCursor<'a, const KEY_LEN: usize, const VAL_LEN: usize> {
    table: &'a DiskSortedTable<KEY_LEN, VAL_LEN>,
    next_rec: u64,
    buf: Vec<u8>,
    buf_pos: usize,
    buf_len: usize,
}

impl<const KEY_LEN: usize, const VAL_LEN: usize> DiskTableCursor<'_, KEY_LEN, VAL_LEN> {
    const REC_LEN: usize = KEY_LEN + VAL_LEN;

    pub fn next_record(&mut self) -> Result<Option<([u8; KEY_LEN], [u8; VAL_LEN])>, StoreError> {
        if self.buf_pos >= self.buf_len {
            if self.next_rec >= self.table.record_count {
                return Ok(None);
            }
            let remaining = self.table.record_count - self.next_rec;
            let take = remaining.min(CURSOR_CHUNK_RECORDS as u64) as usize;
            let byte_len = take * Self::REC_LEN;
            if self.buf.len() < byte_len {
                self.buf.resize(byte_len, 0);
            }
            let byte_off =
                (DISK_INDEX_HEADER_LEN as u64) + self.next_rec * (Self::REC_LEN as u64);
            read_exact_at_file(&self.table.file, &mut self.buf[..byte_len], byte_off).map_err(
                |e| {
                    StoreError::Backend(format!(
                        "pread cursor {} at {byte_off}: {e}",
                        self.table.path.display()
                    ))
                },
            )?;
            self.next_rec += take as u64;
            self.buf_pos = 0;
            self.buf_len = byte_len;
        }
        let off = self.buf_pos;
        let mut k = [0u8; KEY_LEN];
        k.copy_from_slice(&self.buf[off..off + KEY_LEN]);
        let mut v = [0u8; VAL_LEN];
        v.copy_from_slice(&self.buf[off + KEY_LEN..off + Self::REC_LEN]);
        self.buf_pos += Self::REC_LEN;
        Ok(Some((k, v)))
    }
}

// ============================================================================
// SortedTableWriter<KEY_LEN, VAL_LEN> (Single-Pass Streaming Builder)
// ============================================================================

/// Streams strictly sorted `(key, val)` records directly into an atomic `.idx` file,
/// building sparse fenceposts and the BLAKE3 header+fencepost trailer on the fly.
pub struct SortedTableWriter<const KEY_LEN: usize, const VAL_LEN: usize> {
    tmp_path: PathBuf,
    final_path: PathBuf,
    writer: Option<BufWriter<File>>,
    stride: u16,
    record_count: u64,
    last_key: Option<[u8; KEY_LEN]>,
    fenceposts: Vec<[u8; KEY_LEN]>,
}

impl<const KEY_LEN: usize, const VAL_LEN: usize> SortedTableWriter<KEY_LEN, VAL_LEN> {
    pub fn create(final_path: impl AsRef<Path>, stride: u16) -> Result<Self, StoreError> {
        if stride == 0 {
            return Err(StoreError::Backend("disk index stride must be > 0".into()));
        }
        let final_path = final_path.as_ref().to_path_buf();
        if let Some(parent) = final_path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                StoreError::Backend(format!("create index dir {}: {e}", parent.display()))
            })?;
        }
        let tmp_name = format!(
            "tmp_idx_{}_{}.part",
            std::process::id(),
            next_temp_id()
        );
        let tmp_path = final_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(tmp_name);
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)
            .map_err(|e| {
                StoreError::Backend(format!("create temp index {}: {e}", tmp_path.display()))
            })?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        writer
            .write_all(&[0u8; DISK_INDEX_HEADER_LEN])
            .map_err(|e| StoreError::Backend(format!("write placeholder header: {e}")))?;

        Ok(Self {
            tmp_path,
            final_path,
            writer: Some(writer),
            stride,
            record_count: 0,
            last_key: None,
            fenceposts: Vec::new(),
        })
    }

    /// Append one record in strictly increasing key order.
    pub fn push_sorted(
        &mut self,
        key: &[u8; KEY_LEN],
        val: &[u8; VAL_LEN],
    ) -> Result<(), StoreError> {
        if let Some(prev) = &self.last_key {
            if key <= prev {
                return Err(StoreError::Backend(
                    "SortedTableWriter received out-of-order or duplicate key".into(),
                ));
            }
        }
        if self.record_count.is_multiple_of(self.stride as u64) {
            self.fenceposts.push(*key);
        }
        let w = self.writer.as_mut().expect("writer active");
        w.write_all(key)
            .map_err(|e| StoreError::Backend(format!("write index key: {e}")))?;
        w.write_all(val)
            .map_err(|e| StoreError::Backend(format!("write index val: {e}")))?;
        self.last_key = Some(*key);
        self.record_count += 1;
        Ok(())
    }

    /// Flush records, append fenceposts + header + BLAKE3 trailer, atomically rename,
    /// and open the resulting [`DiskSortedTable`].
    pub fn finish(mut self) -> Result<DiskSortedTable<KEY_LEN, VAL_LEN>, StoreError> {
        let mut w = self.writer.take().expect("writer active");

        let mut header = [0u8; DISK_INDEX_HEADER_LEN];
        header[0..4].copy_from_slice(&DISK_INDEX_MAGIC);
        header[4..6].copy_from_slice(&DISK_INDEX_VERSION.to_le_bytes());
        header[6..8].copy_from_slice(&(KEY_LEN as u16).to_le_bytes());
        header[8..10].copy_from_slice(&(VAL_LEN as u16).to_le_bytes());
        header[10..12].copy_from_slice(&self.stride.to_le_bytes());
        header[16..24].copy_from_slice(&self.record_count.to_le_bytes());

        let mut hasher = blake3::Hasher::new();
        hasher.update(&header);
        for fp in &self.fenceposts {
            w.write_all(fp)
                .map_err(|e| StoreError::Backend(format!("write fenceposts: {e}")))?;
            hasher.update(fp);
        }
        let digest = hasher.finalize();
        w.write_all(digest.as_bytes())
            .map_err(|e| StoreError::Backend(format!("write index trailer: {e}")))?;
        w.flush()
            .map_err(|e| StoreError::Backend(format!("flush index: {e}")))?;

        let mut file = w
            .into_inner()
            .map_err(|e| StoreError::Backend(format!("finish index writer: {e}")))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|e| StoreError::Backend(format!("seek header: {e}")))?;
        file.write_all(&header)
            .map_err(|e| StoreError::Backend(format!("write header: {e}")))?;
        file.sync_all()
            .map_err(|e| StoreError::Backend(format!("sync index {}: {e}", self.tmp_path.display())))?;
        drop(file);

        fs::rename(&self.tmp_path, &self.final_path).map_err(|e| {
            StoreError::Backend(format!(
                "rename {} -> {}: {e}",
                self.tmp_path.display(),
                self.final_path.display()
            ))
        })?;
        DiskSortedTable::open(&self.final_path)
    }
}

impl<const KEY_LEN: usize, const VAL_LEN: usize> Drop for SortedTableWriter<KEY_LEN, VAL_LEN> {
    fn drop(&mut self) {
        if self.writer.is_some() {
            self.writer.take();
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

// ============================================================================
// ExternalSorter<KEY_LEN, VAL_LEN>
// ============================================================================

/// Bounded-RAM external merge-sorter for arbitrarily many fixed-size `(key, val)`
/// records. Spills sorted runs to temporary files in `tmp_dir` and k-way merges
/// them into a final [`DiskSortedTable`] with last-write-wins deduplication.
pub struct ExternalSorter<const KEY_LEN: usize, const VAL_LEN: usize> {
    tmp_dir: PathBuf,
    label: String,
    max_records: usize,
    buf: Vec<([u8; KEY_LEN], [u8; VAL_LEN])>,
    runs: Vec<PathBuf>,
}

impl<const KEY_LEN: usize, const VAL_LEN: usize> ExternalSorter<KEY_LEN, VAL_LEN> {
    const REC_LEN: usize = KEY_LEN + VAL_LEN;

    pub fn new(
        tmp_dir: impl AsRef<Path>,
        label: impl Into<String>,
        max_mem_bytes: usize,
    ) -> Result<Self, StoreError> {
        let tmp_dir = tmp_dir.as_ref().to_path_buf();
        fs::create_dir_all(&tmp_dir).map_err(|e| {
            StoreError::Backend(format!("create sorter dir {}: {e}", tmp_dir.display()))
        })?;
        let max_records = (max_mem_bytes / Self::REC_LEN.max(1)).max(16);
        Ok(Self {
            tmp_dir,
            label: label.into(),
            max_records,
            buf: Vec::new(),
            runs: Vec::new(),
        })
    }

    pub fn push(
        &mut self,
        key: [u8; KEY_LEN],
        val: [u8; VAL_LEN],
    ) -> Result<(), StoreError> {
        self.buf.push((key, val));
        if self.buf.len() >= self.max_records {
            self.spill_run()?;
        }
        Ok(())
    }

    fn sort_and_dedup_buf(&mut self) {
        // Stable sort preserves insertion order for duplicate keys so the last-inserted wins.
        self.buf.sort_by(|a, b| a.0.cmp(&b.0));
        if self.buf.len() <= 1 {
            return;
        }
        let mut write = 0usize;
        for read in 0..self.buf.len() {
            if write > 0 && self.buf[write - 1].0 == self.buf[read].0 {
                // Overwrite previous duplicate with the newer record.
                self.buf[write - 1] = self.buf[read];
            } else {
                self.buf[write] = self.buf[read];
                write += 1;
            }
        }
        self.buf.truncate(write);
    }

    fn spill_run(&mut self) -> Result<(), StoreError> {
        if self.buf.is_empty() {
            return Ok(());
        }
        self.sort_and_dedup_buf();
        let run_path = self.tmp_dir.join(format!(
            "tmp_run_{}_{}_{}.run",
            self.label,
            std::process::id(),
            next_temp_id()
        ));
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&run_path)
            .map_err(|e| StoreError::Backend(format!("create run {}: {e}", run_path.display())))?;
        let mut w = BufWriter::with_capacity(256 * 1024, file);
        for (k, v) in &self.buf {
            w.write_all(k)
                .map_err(|e| StoreError::Backend(format!("write run key: {e}")))?;
            w.write_all(v)
                .map_err(|e| StoreError::Backend(format!("write run val: {e}")))?;
        }
        w.flush()
            .map_err(|e| StoreError::Backend(format!("flush run: {e}")))?;
        self.buf.clear();
        self.runs.push(run_path);
        Ok(())
    }

    /// Sort remaining buffered records, k-way merge all spilled runs into `final_path`
    /// with default fencepost stride, clean up all temp runs, and open the table.
    pub fn finish(
        self,
        final_path: impl AsRef<Path>,
    ) -> Result<DiskSortedTable<KEY_LEN, VAL_LEN>, StoreError> {
        self.finish_with_stride(final_path, DEFAULT_FENCEPOST_STRIDE)
    }

    /// Same as [`Self::finish`] with an explicit fencepost stride (useful for tests).
    pub fn finish_with_stride(
        mut self,
        final_path: impl AsRef<Path>,
        stride: u16,
    ) -> Result<DiskSortedTable<KEY_LEN, VAL_LEN>, StoreError> {
        let final_path = final_path.as_ref();

        // Fast path: everything fit in RAM without spilling any run files.
        if self.runs.is_empty() {
            self.sort_and_dedup_buf();
            let mut writer = SortedTableWriter::<KEY_LEN, VAL_LEN>::create(final_path, stride)?;
            for (k, v) in &self.buf {
                writer.push_sorted(k, v)?;
            }
            self.buf.clear();
            self.buf.shrink_to_fit();
            return writer.finish();
        }

        // Spill any remaining in-RAM records and release the large RAM buffer before merge.
        self.spill_run()?;
        self.buf.shrink_to_fit();

        // Multi-pass merge if run count exceeds MAX_MERGE_FANIN so we stay well below ulimit -n.
        while self.runs.len() > MAX_MERGE_FANIN {
            let mut next_runs = Vec::with_capacity(self.runs.len().div_ceil(MAX_MERGE_FANIN));
            let old_runs = std::mem::take(&mut self.runs);
            for chunk in old_runs.chunks(MAX_MERGE_FANIN) {
                if chunk.len() == 1 {
                    next_runs.push(chunk[0].clone());
                    continue;
                }
                let merged_path = self.tmp_dir.join(format!(
                    "tmp_merge_{}_{}_{}.run",
                    self.label,
                    std::process::id(),
                    next_temp_id()
                ));
                let file = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&merged_path)
                    .map_err(|e| {
                        StoreError::Backend(format!("create merged run {}: {e}", merged_path.display()))
                    })?;
                let mut w = BufWriter::with_capacity(256 * 1024, file);
                merge_runs::<KEY_LEN, VAL_LEN>(chunk, |k, v| {
                    w.write_all(k)
                        .map_err(|e| StoreError::Backend(format!("write merged key: {e}")))?;
                    w.write_all(v)
                        .map_err(|e| StoreError::Backend(format!("write merged val: {e}")))?;
                    Ok(())
                })?;
                w.flush()
                    .map_err(|e| StoreError::Backend(format!("flush merged run: {e}")))?;
                for p in chunk {
                    let _ = fs::remove_file(p);
                }
                next_runs.push(merged_path);
            }
            self.runs = next_runs;
        }

        let mut writer = SortedTableWriter::<KEY_LEN, VAL_LEN>::create(final_path, stride)?;
        merge_runs::<KEY_LEN, VAL_LEN>(&self.runs, |k, v| writer.push_sorted(k, v))?;
        let table = writer.finish()?;

        // Clean up temp runs explicitly (Drop also guards errors).
        for p in self.runs.drain(..) {
            let _ = fs::remove_file(p);
        }
        Ok(table)
    }
}

impl<const KEY_LEN: usize, const VAL_LEN: usize> Drop for ExternalSorter<KEY_LEN, VAL_LEN> {
    fn drop(&mut self) {
        for p in &self.runs {
            let _ = fs::remove_file(p);
        }
    }
}

#[derive(Eq, PartialEq)]
struct MergeHeapItem<const KEY_LEN: usize, const VAL_LEN: usize> {
    key: [u8; KEY_LEN],
    run_idx: usize,
    val: [u8; VAL_LEN],
}

impl<const KEY_LEN: usize, const VAL_LEN: usize> Ord for MergeHeapItem<KEY_LEN, VAL_LEN> {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        // Min-heap via Reverse wrapper: smaller key first; for equal keys, HIGHER run_idx
        // (newer run) first so last-write-wins deduplication drops older entries cleanly.
        self.key
            .cmp(&other.key)
            .then_with(|| other.run_idx.cmp(&self.run_idx))
    }
}

impl<const KEY_LEN: usize, const VAL_LEN: usize> PartialOrd for MergeHeapItem<KEY_LEN, VAL_LEN> {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

fn read_run_record<const KEY_LEN: usize, const VAL_LEN: usize>(
    r: &mut BufReader<File>,
) -> Result<Option<([u8; KEY_LEN], [u8; VAL_LEN])>, StoreError> {
    let mut k = [0u8; KEY_LEN];
    let mut read = 0usize;
    while read < KEY_LEN {
        match r.read(&mut k[read..]) {
            Ok(0) if read == 0 => return Ok(None),
            Ok(0) => {
                return Err(StoreError::Backend(
                    "truncated key in external sort run file".into(),
                ));
            }
            Ok(n) => read += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(StoreError::Backend(format!("read run key: {e}"))),
        }
    }
    let mut v = [0u8; VAL_LEN];
    r.read_exact(&mut v)
        .map_err(|e| StoreError::Backend(format!("read run val: {e}")))?;
    Ok(Some((k, v)))
}

fn merge_runs<const KEY_LEN: usize, const VAL_LEN: usize>(
    run_paths: &[PathBuf],
    mut emit: impl FnMut(&[u8; KEY_LEN], &[u8; VAL_LEN]) -> Result<(), StoreError>,
) -> Result<(), StoreError> {
    let mut readers: Vec<BufReader<File>> = Vec::with_capacity(run_paths.len());
    let mut heap: BinaryHeap<Reverse<MergeHeapItem<KEY_LEN, VAL_LEN>>> =
        BinaryHeap::with_capacity(run_paths.len());

    for (idx, path) in run_paths.iter().enumerate() {
        let f = File::open(path)
            .map_err(|e| StoreError::Backend(format!("open run {}: {e}", path.display())))?;
        let mut reader = BufReader::with_capacity(32 * 1024, f);
        if let Some((key, val)) = read_run_record::<KEY_LEN, VAL_LEN>(&mut reader)? {
            heap.push(Reverse(MergeHeapItem { key, run_idx: idx, val }));
        }
        readers.push(reader);
    }

    let mut last_emitted: Option<[u8; KEY_LEN]> = None;
    while let Some(Reverse(item)) = heap.pop() {
        if let Some((next_k, next_v)) =
            read_run_record::<KEY_LEN, VAL_LEN>(&mut readers[item.run_idx])?
        {
            heap.push(Reverse(MergeHeapItem {
                key: next_k,
                run_idx: item.run_idx,
                val: next_v,
            }));
        }
        if last_emitted.as_ref() == Some(&item.key) {
            continue;
        }
        emit(&item.key, &item.val)?;
        last_emitted = Some(item.key);
    }
    Ok(())
}

// ============================================================================
// Concrete Key / Value Codecs & Table Wrappers
// ============================================================================

/// Encode `(owner, depth, prefix)` into 37-byte big-endian sortable key.
#[inline]
pub fn encode_storage_key(owner: B256, depth: PackDepth, prefix: u32) -> [u8; 37] {
    let mut out = [0u8; 37];
    out[0..32].copy_from_slice(owner.as_slice());
    out[32] = depth as u8;
    out[33..37].copy_from_slice(&prefix.to_be_bytes());
    out
}

/// Decode a 37-byte storage table key back into `(owner, depth, prefix)`.
#[inline]
pub fn decode_storage_key(key: &[u8; 37]) -> Result<(B256, PackDepth, u32), StoreError> {
    let owner = B256::from_slice(&key[0..32]);
    let depth = PackDepth::from_u8(key[32]).map_err(StoreError::Backend)?;
    let prefix = u32::from_be_bytes([key[33], key[34], key[35], key[36]]);
    Ok((owner, depth, prefix))
}

/// Largest upper-trie node: a branch of 16 child hashes.
pub const MAX_UPPER_NODE_LEN: usize = 532;
/// Upper-trie paths are shorter than the deepest pack depth (6 nibbles).
pub const MAX_UPPER_PATH_LEN: usize = 5;
/// Node tables use short blocks: a point lookup reads at most `stride` ~540-byte records.
pub const UPPER_FENCEPOST_STRIDE: u16 = 16;

/// A node record's value: `len: u16 LE`, the RLP zero-padded, then 4 checksum bytes.
pub const UPPER_VAL_LEN: usize = 2 + MAX_UPPER_NODE_LEN + 4;

/// Upper account trie nodes on disk: `path -> node`.
pub type UpperAccountDisk = DiskSortedTable<5, UPPER_VAL_LEN>;
/// Upper storage trie nodes on disk: `(owner, path) -> node`.
pub type UpperStorageDisk = DiskSortedTable<37, UPPER_VAL_LEN>;

/// Encode an upper-trie path as a fixed key whose byte order is the nibble-path order:
/// `nibble + 1` per byte, zero-padded. `None` if the path is too long to be an upper path.
pub fn encode_upper_path(path: &Nibbles) -> Option<[u8; MAX_UPPER_PATH_LEN]> {
    if path.len() > MAX_UPPER_PATH_LEN {
        return None;
    }
    let mut key = [0u8; MAX_UPPER_PATH_LEN];
    for (i, slot) in key.iter_mut().enumerate().take(path.len()) {
        *slot = path.get_unchecked(i) + 1;
    }
    Some(key)
}

pub fn decode_upper_path(key: &[u8]) -> Nibbles {
    let nibbles: Vec<u8> = key.iter().take_while(|&&b| b != 0).map(|b| b - 1).collect();
    Nibbles::from_nibbles_unchecked(nibbles)
}

pub fn encode_upper_storage_key(owner: B256, path: &Nibbles) -> Option<[u8; 37]> {
    let mut key = [0u8; 37];
    key[..32].copy_from_slice(owner.as_slice());
    key[32..].copy_from_slice(&encode_upper_path(path)?);
    Some(key)
}

/// The table key of an upper account node that is being written (a long path is an error).
pub fn upper_account_key(path: &Nibbles) -> Result<[u8; MAX_UPPER_PATH_LEN], StoreError> {
    encode_upper_path(path)
        .ok_or_else(|| StoreError::Backend(format!("upper trie path too long: {path:?}")))
}

/// The table key of an upper storage node that is being written (a long path is an error).
pub fn upper_storage_key(owner: B256, path: &Nibbles) -> Result<[u8; 37], StoreError> {
    encode_upper_storage_key(owner, path)
        .ok_or_else(|| StoreError::Backend(format!("upper trie path too long: {path:?}")))
}

pub fn decode_upper_storage_key(key: &[u8; 37]) -> (B256, Nibbles) {
    (B256::from_slice(&key[..32]), decode_upper_path(&key[32..]))
}

/// Encode one trie node as a fixed-size table value.
pub fn encode_upper_node(node: &[u8]) -> Result<[u8; UPPER_VAL_LEN], StoreError> {
    if node.is_empty() || node.len() > MAX_UPPER_NODE_LEN {
        return Err(StoreError::Backend(format!("upper trie node of {} bytes", node.len())));
    }
    let mut val = [0u8; UPPER_VAL_LEN];
    val[..2].copy_from_slice(&(node.len() as u16).to_le_bytes());
    val[2..2 + node.len()].copy_from_slice(node);
    val[UPPER_VAL_LEN - 4..].copy_from_slice(&blake3::hash(node).as_bytes()[..4]);
    Ok(val)
}

/// Decode a table value, checking it against its checksum: the table file itself only
/// checksums its header, and a damaged node must not be copied into the next checkpoint.
pub fn decode_upper_node(val: &[u8; UPPER_VAL_LEN]) -> Result<Bytes, StoreError> {
    let len = u16::from_le_bytes([val[0], val[1]]) as usize;
    let node = val.get(2..2 + len).filter(|_| len != 0 && len <= MAX_UPPER_NODE_LEN);
    match node {
        Some(node) if blake3::hash(node).as_bytes()[..4] == val[UPPER_VAL_LEN - 4..] => {
            Ok(Bytes::copy_from_slice(node))
        }
        _ => Err(StoreError::Backend("corrupt upper trie node on disk".into())),
    }
}

/// Encode `PackPtr` into 12 little-endian bytes.
#[inline]
pub fn encode_pack_ptr_bytes(ptr: PackPtr) -> [u8; 12] {
    let mut out = [0u8; 12];
    out[0..4].copy_from_slice(&ptr.pack_id.to_le_bytes());
    out[4..8].copy_from_slice(&ptr.offset.to_le_bytes());
    out[8..12].copy_from_slice(&ptr.len.to_le_bytes());
    out
}

/// Decode 12 little-endian bytes into `PackPtr`.
#[inline]
pub fn decode_pack_ptr_bytes(val: &[u8; 12]) -> Result<PackPtr, StoreError> {
    let pack_id = u32::from_le_bytes([val[0], val[1], val[2], val[3]]);
    let offset = u32::from_le_bytes([val[4], val[5], val[6], val[7]]);
    let len = u32::from_le_bytes([val[8], val[9], val[10], val[11]]);
    if (pack_id == 0 && (offset != 0 || len != 0)) || (pack_id != 0 && len == 0) {
        return Err(StoreError::Backend(format!(
            "corrupt PackPtr in disk index: pack_id={pack_id} offset={offset} len={len}"
        )));
    }
    Ok(PackPtr { pack_id, offset, len })
}

/// Encode `ContractMeta` losslessly into 17 bytes (`depth: u8, approx_leaves: u64, approx_zstd_bytes: u64`).
#[inline]
pub fn encode_contract_meta_bytes(meta: ContractMeta) -> [u8; 17] {
    let mut out = [0u8; 17];
    out[0] = meta.depth as u8;
    out[1..9].copy_from_slice(&meta.approx_leaves.to_le_bytes());
    out[9..17].copy_from_slice(&meta.approx_zstd_bytes.to_le_bytes());
    out
}

/// Decode 17 bytes into `ContractMeta`.
#[inline]
pub fn decode_contract_meta_bytes(val: &[u8; 17]) -> Result<ContractMeta, StoreError> {
    let depth = PackDepth::from_u8(val[0]).map_err(StoreError::Backend)?;
    let approx_leaves = u64::from_le_bytes(val[1..9].try_into().unwrap());
    let approx_zstd_bytes = u64::from_le_bytes(val[9..17].try_into().unwrap());
    Ok(ContractMeta {
        depth,
        approx_leaves,
        approx_zstd_bytes,
    })
}

/// Encode `(kind, hash)` into 33-byte sortable immutable key.
#[inline]
pub fn encode_immutable_key(kind: ImmutableKind, hash: B256) -> [u8; 33] {
    let mut out = [0u8; 33];
    out[0] = kind as u8;
    out[1..33].copy_from_slice(hash.as_slice());
    out
}

/// Decode a 33-byte immutable table key back into `(kind, hash)`.
#[inline]
pub fn decode_immutable_key(key: &[u8; 33]) -> Result<(ImmutableKind, B256), StoreError> {
    let kind = match key[0] {
        0 => ImmutableKind::Bytecode,
        1 => ImmutableKind::Header,
        2 => ImmutableKind::Bal,
        v => return Err(StoreError::Backend(format!("invalid immutable kind {v}"))),
    };
    let hash = B256::from_slice(&key[1..33]);
    Ok((kind, hash))
}

/// Disk-backed sorted storage subtree pointer table (`37B key + 12B val = 49B/rec`).
#[derive(Debug)]
pub struct StoragePtrDisk {
    table: DiskSortedTable<37, 12>,
}

impl StoragePtrDisk {
    pub fn from_table(table: DiskSortedTable<37, 12>) -> Self {
        Self { table }
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        Ok(Self {
            table: DiskSortedTable::open(path)?,
        })
    }

    pub fn record_count(&self) -> u64 {
        self.table.record_count()
    }

    pub fn path(&self) -> &Path {
        self.table.path()
    }

    pub fn get(
        &self,
        owner: B256,
        depth: PackDepth,
        prefix: u32,
    ) -> Result<Option<PackPtr>, StoreError> {
        let key = encode_storage_key(owner, depth, prefix);
        match self.table.get(&key)? {
            Some(val) => Ok(Some(decode_pack_ptr_bytes(&val)?)),
            None => Ok(None),
        }
    }

    /// O(log N + K) range scan yielding all storage pointers for `owner` in sorted
    /// `(depth, prefix)` order.
    pub fn for_owner(
        &self,
        owner: B256,
        mut f: impl FnMut(PackDepth, u32, PackPtr) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let start_key = encode_storage_key(owner, PackDepth::D0, 0);
        let owner_bytes = owner.as_slice();
        self.table.scan_from(&start_key, |k, v| {
            if &k[0..32] != owner_bytes {
                return Ok(false);
            }
            let (_, depth, prefix) = decode_storage_key(k)?;
            let ptr = decode_pack_ptr_bytes(v)?;
            if !ptr.is_empty() {
                f(depth, prefix, ptr)?;
            }
            Ok(true)
        })
    }

    pub fn cursor(&self) -> DiskTableCursor<'_, 37, 12> {
        self.table.cursor()
    }

    pub fn table(&self) -> &DiskSortedTable<37, 12> {
        &self.table
    }
}

/// Disk-backed sorted immutable pointer table (`33B key + 12B val = 45B/rec`).
#[derive(Debug)]
pub struct ImmutablePtrDisk {
    table: DiskSortedTable<33, 12>,
}

impl ImmutablePtrDisk {
    pub fn from_table(table: DiskSortedTable<33, 12>) -> Self {
        Self { table }
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        Ok(Self {
            table: DiskSortedTable::open(path)?,
        })
    }

    pub fn record_count(&self) -> u64 {
        self.table.record_count()
    }

    pub fn path(&self) -> &Path {
        self.table.path()
    }

    pub fn get(&self, kind: ImmutableKind, hash: B256) -> Result<Option<PackPtr>, StoreError> {
        let key = encode_immutable_key(kind, hash);
        match self.table.get(&key)? {
            Some(val) => Ok(Some(decode_pack_ptr_bytes(&val)?)),
            None => Ok(None),
        }
    }

    pub fn cursor(&self) -> DiskTableCursor<'_, 33, 12> {
        self.table.cursor()
    }

    pub fn table(&self) -> &DiskSortedTable<33, 12> {
        &self.table
    }
}

// ============================================================================
// DiskIndexBundle + Warm-Restart Persistence (`active.meta` + `upper.bin`)
// ============================================================================

/// Persisted metadata stamp in `<nvme_dir>/idx/active.meta` identifying the
/// currently active NVMe index generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveIndexMeta {
    pub version: u32,
    pub deployment_id: B256,
    pub checkpoint_seq: u64,
    pub storage_file: String,
    pub immutables_file: String,
    pub upper_account_file: String,
    pub upper_storage_file: String,
    /// Account pointers and split-contract metadata, loaded into RAM at startup.
    pub upper_file: String,
}

impl ActiveIndexMeta {
    pub fn for_generation(deployment_id: B256, checkpoint_seq: u64) -> Self {
        Self {
            version: ACTIVE_META_VERSION,
            deployment_id,
            checkpoint_seq,
            storage_file: format!("ckpt_{checkpoint_seq:08x}_storage.idx"),
            immutables_file: format!("ckpt_{checkpoint_seq:08x}_imm.idx"),
            upper_account_file: format!("ckpt_{checkpoint_seq:08x}_upper_account.idx"),
            upper_storage_file: format!("ckpt_{checkpoint_seq:08x}_upper_storage.idx"),
            upper_file: format!("ckpt_{checkpoint_seq:08x}_upper.bin"),
        }
    }
}

/// Immutable generation bundle of disk-backed pointer tables pinned inside
/// [`crate::store::FinalizedSnapshot`].
///
/// Old generations remain readable while any pinned `Arc<ReadView>` holds them.
/// Once superseded by a newer checkpoint compaction (`mark_superseded`), its
/// backing files are automatically unlinked when the last `Arc<DiskIndexBundle>` drops.
#[derive(Debug)]
pub struct DiskIndexBundle {
    pub storage: Option<Arc<StoragePtrDisk>>,
    pub immutables: Option<Arc<ImmutablePtrDisk>>,
    pub upper_account: Option<Arc<UpperAccountDisk>>,
    pub upper_storage: Option<Arc<UpperStorageDisk>>,
    pub deployment_id: B256,
    pub checkpoint_seq: u64,
    total_bytes: u64,
    owned_files: Vec<PathBuf>,
    unlink_on_drop: AtomicBool,
}

impl DiskIndexBundle {
    pub fn new(
        storage: Option<Arc<StoragePtrDisk>>,
        immutables: Option<Arc<ImmutablePtrDisk>>,
        upper_account: Option<Arc<UpperAccountDisk>>,
        upper_storage: Option<Arc<UpperStorageDisk>>,
        deployment_id: B256,
        checkpoint_seq: u64,
        owned_files: Vec<PathBuf>,
    ) -> Self {
        let total_bytes: u64 = owned_files
            .iter()
            .filter_map(|p| fs::metadata(p).ok().map(|m| m.len()))
            .sum();
        Self {
            storage,
            immutables,
            upper_account,
            upper_storage,
            deployment_id,
            checkpoint_seq,
            total_bytes,
            owned_files,
            unlink_on_drop: AtomicBool::new(false),
        }
    }

    /// Open an existing generation described by `meta` in `idx_dir`.
    pub fn open_from_meta(idx_dir: &Path, meta: &ActiveIndexMeta) -> Result<Self, StoreError> {
        let storage_path = idx_dir.join(&meta.storage_file);
        let imm_path = idx_dir.join(&meta.immutables_file);
        let upper_account_path = idx_dir.join(&meta.upper_account_file);
        let upper_storage_path = idx_dir.join(&meta.upper_storage_file);
        let upper_path = idx_dir.join(&meta.upper_file);

        let storage = Arc::new(StoragePtrDisk::open(&storage_path)?);
        let immutables = Arc::new(ImmutablePtrDisk::open(&imm_path)?);
        let upper_account = Arc::new(UpperAccountDisk::open(&upper_account_path)?);
        let upper_storage = Arc::new(UpperStorageDisk::open(&upper_storage_path)?);

        Ok(Self::new(
            Some(storage),
            Some(immutables),
            Some(upper_account),
            Some(upper_storage),
            meta.deployment_id,
            meta.checkpoint_seq,
            vec![storage_path, imm_path, upper_account_path, upper_storage_path, upper_path],
        ))
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Mark this generation as superseded by a newer committed generation.
    /// Its files will be unlinked once the last `Arc<DiskIndexBundle>` drops.
    pub fn mark_superseded(&self) {
        self.unlink_on_drop.store(true, Ordering::Release);
    }

    pub fn owned_files(&self) -> &[PathBuf] {
        &self.owned_files
    }
}

impl Drop for DiskIndexBundle {
    fn drop(&mut self) {
        if self.unlink_on_drop.load(Ordering::Acquire) {
            for path in &self.owned_files {
                let _ = fs::remove_file(path);
            }
        }
    }
}

/// Atomically persist `<idx_dir>/active.meta`.
pub fn save_active_meta(idx_dir: &Path, meta: &ActiveIndexMeta) -> Result<(), StoreError> {
    fs::create_dir_all(idx_dir)
        .map_err(|e| StoreError::Backend(format!("create idx dir {}: {e}", idx_dir.display())))?;
    let json = serde_json::to_vec_pretty(meta)
        .map_err(|e| StoreError::Backend(format!("serialize active.meta: {e}")))?;
    let tmp_path = idx_dir.join(format!(
        "tmp_active_meta_{}_{}.json",
        std::process::id(),
        next_temp_id()
    ));
    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)
        .map_err(|e| StoreError::Backend(format!("create {}: {e}", tmp_path.display())))?;
    f.write_all(&json)
        .map_err(|e| StoreError::Backend(format!("write {}: {e}", tmp_path.display())))?;
    f.sync_all()
        .map_err(|e| StoreError::Backend(format!("sync {}: {e}", tmp_path.display())))?;
    drop(f);
    let final_path = idx_dir.join(ACTIVE_META_FILENAME);
    fs::rename(&tmp_path, &final_path).map_err(|e| {
        StoreError::Backend(format!(
            "rename {} -> {}: {e}",
            tmp_path.display(),
            final_path.display()
        ))
    })
}

/// Read and parse `<idx_dir>/active.meta` if present and valid.
pub fn load_active_meta(idx_dir: &Path) -> Option<ActiveIndexMeta> {
    let raw = fs::read(idx_dir.join(ACTIVE_META_FILENAME)).ok()?;
    let meta: ActiveIndexMeta = serde_json::from_slice(&raw).ok()?;
    if meta.version != ACTIVE_META_VERSION {
        return None;
    }
    Some(meta)
}

/// Remove any leftover `tmp_*` or stale `ckpt_*` files in `idx_dir` not referenced
/// by `active`. Safe to call on startup before any older `ReadView` exists.
pub fn cleanup_unreferenced_files(idx_dir: &Path, active: Option<&ActiveIndexMeta>) {
    let Ok(entries) = fs::read_dir(idx_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str == ACTIVE_META_FILENAME {
            continue;
        }
        let is_active = active.is_some_and(|m| {
            name_str == m.storage_file
                || name_str == m.immutables_file
                || name_str == m.upper_account_file
                || name_str == m.upper_storage_file
                || name_str == m.upper_file
        });
        if !is_active && (name_str.starts_with("tmp_") || name_str.starts_with("ckpt_")) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Save `accounts` and `split_contracts` into a compact checksummed local file so warm
/// restarts load them without re-downloading the checkpoint from R2.
pub fn save_upper_cache(
    path: &Path,
    deployment_id: B256,
    checkpoint_seq: u64,
    accounts: &AccountPtrTable,
    split_contracts: &imbl::HashMap<B256, ContractMeta>,
) -> Result<(), StoreError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            StoreError::Backend(format!("create upper cache dir {}: {e}", parent.display()))
        })?;
    }
    let tmp_path = path.parent().unwrap_or_else(|| Path::new(".")).join(format!(
        "tmp_upper_{}_{}.bin",
        std::process::id(),
        next_temp_id()
    ));
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)
        .map_err(|e| StoreError::Backend(format!("create {}: {e}", tmp_path.display())))?;
    let mut w = HashingWriter::new(BufWriter::with_capacity(256 * 1024, file));

    // Header: magic(4) + version(2) + reserved(2) + deployment_id(32) + checkpoint_seq(8)
    w.write_all(&UPPER_CACHE_MAGIC)?;
    w.write_all(&UPPER_CACHE_VERSION.to_le_bytes())?;
    w.write_all(&0u16.to_le_bytes())?;
    w.write_all(deployment_id.as_slice())?;
    w.write_all(&checkpoint_seq.to_le_bytes())?;

    // Accounts
    let acct_count = u32::try_from(accounts.live_count())
        .map_err(|_| StoreError::Backend("upper cache account count exceeds u32::MAX".into()))?;
    w.write_all(&acct_count.to_le_bytes())?;
    let mut acct_err: Option<StoreError> = None;
    accounts.for_each_live(|prefix, ptr| {
        if acct_err.is_some() {
            return;
        }
        let mut rec = [0u8; 16];
        rec[0..4].copy_from_slice(&prefix.to_le_bytes());
        rec[4..16].copy_from_slice(&encode_pack_ptr_bytes(ptr));
        if let Err(e) = w.write_all(&rec) {
            acct_err = Some(e);
        }
    });
    if let Some(e) = acct_err {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    // Split contracts (`depth >= D1`)
    let split_count = u32::try_from(split_contracts.len())
        .map_err(|_| StoreError::Backend("split_contracts count exceeds u32::MAX".into()))?;
    w.write_all(&split_count.to_le_bytes())?;
    for (&owner, &meta) in split_contracts {
        let mut rec = [0u8; 49];
        rec[0..32].copy_from_slice(owner.as_slice());
        rec[32..49].copy_from_slice(&encode_contract_meta_bytes(meta));
        w.write_all(&rec)?;
    }

    let (mut bw, digest) = w.finish();
    bw.write_all(digest.as_bytes())
        .map_err(|e| StoreError::Backend(format!("write upper cache trailer: {e}")))?;
    bw.flush()
        .map_err(|e| StoreError::Backend(format!("flush upper cache: {e}")))?;
    let file = bw
        .into_inner()
        .map_err(|e| StoreError::Backend(format!("finish upper cache: {e}")))?;
    file.sync_all()
        .map_err(|e| StoreError::Backend(format!("sync {}: {e}", tmp_path.display())))?;
    drop(file);

    fs::rename(&tmp_path, path).map_err(|e| {
        StoreError::Backend(format!(
            "rename {} -> {}: {e}",
            tmp_path.display(),
            path.display()
        ))
    })
}

/// Load and BLAKE3-verify `accounts` and `split_contracts` from a warm-restart `upper.bin`
/// cache file.
pub fn load_upper_cache(
    path: &Path,
    expected_deployment_id: B256,
    expected_checkpoint_seq: u64,
) -> Result<(AccountPtrTable, imbl::HashMap<B256, ContractMeta>), StoreError> {
    let file = File::open(path)
        .map_err(|e| StoreError::Backend(format!("open upper cache {}: {e}", path.display())))?;
    let total_len = file
        .metadata()
        .map_err(|e| StoreError::Backend(format!("stat upper cache {}: {e}", path.display())))?
        .len();
    let min_len = 48u64 + 32u64;
    if total_len < min_len {
        return Err(StoreError::Backend(format!(
            "upper cache {} truncated ({total_len} bytes)",
            path.display()
        )));
    }

    let body_len = total_len - 32;
    let mut expected_hash = [0u8; 32];
    read_exact_at_file(&file, &mut expected_hash, body_len)
        .map_err(|e| StoreError::Backend(format!("read upper cache trailer: {e}")))?;

    let mut r = HashingReader::new(BufReader::with_capacity(256 * 1024, file.take(body_len)));

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if magic != UPPER_CACHE_MAGIC {
        return Err(StoreError::Backend("invalid upper cache magic".into()));
    }
    let version = r.read_u16()?;
    if version != UPPER_CACHE_VERSION {
        return Err(StoreError::Backend(format!(
            "unsupported upper cache version {version}"
        )));
    }
    let _reserved = r.read_u16()?;
    let deployment_id = r.read_b256()?;
    let checkpoint_seq = r.read_u64()?;
    if deployment_id != expected_deployment_id || checkpoint_seq != expected_checkpoint_seq {
        return Err(StoreError::Backend(format!(
            "upper cache stamp mismatch: got ({deployment_id}, {checkpoint_seq}), expected ({expected_deployment_id}, {expected_checkpoint_seq})"
        )));
    }

    let mut accounts = AccountPtrTable::new();
    let acct_n = r.read_u32()? as usize;
    for _ in 0..acct_n {
        let mut rec = [0u8; 16];
        r.read_exact(&mut rec)?;
        let prefix = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
        let mut ptr_bytes = [0u8; 12];
        ptr_bytes.copy_from_slice(&rec[4..16]);
        let ptr = decode_pack_ptr_bytes(&ptr_bytes)?;
        accounts.set(prefix, ptr);
    }

    let split_n = r.read_u32()? as usize;
    let mut split_contracts = imbl::HashMap::new();
    for _ in 0..split_n {
        let owner = r.read_b256()?;
        let mut meta_bytes = [0u8; 17];
        r.read_exact(&mut meta_bytes)?;
        let meta = decode_contract_meta_bytes(&meta_bytes)?;
        if meta.depth != PackDepth::D0 {
            split_contracts.insert(owner, meta);
        }
    }

    // Ensure exact EOF of body before verifying BLAKE3.
    let mut trailing = [0u8; 1];
    if r.read_some(&mut trailing)? != 0 {
        return Err(StoreError::Backend("trailing bytes in upper cache".into()));
    }
    if r.finalize().as_bytes() != &expected_hash {
        return Err(StoreError::Backend(
            "upper cache BLAKE3 checksum mismatch".into(),
        ));
    }

    Ok((accounts, split_contracts))
}

struct HashingWriter<W: Write> {
    inner: W,
    hasher: blake3::Hasher,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: blake3::Hasher::new(),
        }
    }

    fn write_all(&mut self, buf: &[u8]) -> Result<(), StoreError> {
        self.hasher.update(buf);
        self.inner
            .write_all(buf)
            .map_err(|e| StoreError::Backend(format!("write upper cache: {e}")))
    }

    fn finish(self) -> (W, blake3::Hash) {
        (self.inner, self.hasher.finalize())
    }
}

struct HashingReader<R: Read> {
    inner: R,
    hasher: blake3::Hasher,
}

impl<R: Read> HashingReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: blake3::Hasher::new(),
        }
    }

    fn read_some(&mut self, buf: &mut [u8]) -> Result<usize, StoreError> {
        let n = self
            .inner
            .read(buf)
            .map_err(|e| StoreError::Backend(format!("read upper cache: {e}")))?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), StoreError> {
        self.inner
            .read_exact(buf)
            .map_err(|e| StoreError::Backend(format!("read upper cache: {e}")))?;
        self.hasher.update(buf);
        Ok(())
    }

    fn read_u16(&mut self) -> Result<u16, StoreError> {
        let mut b = [0u8; 2];
        self.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32, StoreError> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, StoreError> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_b256(&mut self) -> Result<B256, StoreError> {
        let mut b = [0u8; 32];
        self.read_exact(&mut b)?;
        Ok(B256::from(b))
    }

    fn finalize(self) -> blake3::Hash {
        self.hasher.finalize()
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_primitives::keccak256;
    use std::collections::HashMap;

    #[test]
    fn external_sorter_spills_merges_dedups_and_fencepost_lookups() {
        let dir = tempfile::tempdir().unwrap();
        // Tiny 2 KiB RAM budget forces ~40+ spilled runs for 2,000 records.
        let mut sorter = ExternalSorter::<37, 12>::new(dir.path(), "stor", 2048).unwrap();

        let mut expected = HashMap::new();
        for i in (0..2_000u32).rev() {
            let owner = keccak256(format!("owner-{}", i % 17).as_bytes());
            let depth = PackDepth::from_u8((i % 7) as u8).unwrap();
            let prefix = i % depth.max_buckets();
            let key = encode_storage_key(owner, depth, prefix);
            let ptr = PackPtr {
                pack_id: (i % 100) + 1,
                offset: 16 + i * 10,
                len: 64 + (i % 500),
            };
            sorter.push(key, encode_pack_ptr_bytes(ptr)).unwrap();
            expected.insert((owner, depth, prefix), ptr);
        }
        // Push overwriting duplicates for several keys to verify last-write-wins across runs.
        for i in 0..50u32 {
            let owner = keccak256(format!("owner-{}", i % 17).as_bytes());
            let depth = PackDepth::from_u8((i % 7) as u8).unwrap();
            let prefix = i % depth.max_buckets();
            let key = encode_storage_key(owner, depth, prefix);
            let new_ptr = PackPtr {
                pack_id: 999,
                offset: 1000 + i,
                len: 777,
            };
            sorter.push(key, encode_pack_ptr_bytes(new_ptr)).unwrap();
            expected.insert((owner, depth, prefix), new_ptr);
        }

        let idx_path = dir.path().join("ckpt_00000001_storage.idx");
        let table = sorter.finish_with_stride(&idx_path, 32).unwrap();
        let disk = StoragePtrDisk::from_table(table);
        assert_eq!(disk.record_count(), expected.len() as u64);

        // Verify all temp run files were deleted.
        let remaining_temps: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_str().unwrap_or("").starts_with("tmp_"))
            .collect();
        assert!(remaining_temps.is_empty(), "temp runs leaked: {remaining_temps:?}");

        // Verify every present key.
        for (&(owner, depth, prefix), &ptr) in &expected {
            assert_eq!(disk.get(owner, depth, prefix).unwrap(), Some(ptr));
        }
        // Verify absent keys (before min, between keys, after max).
        assert_eq!(disk.get(B256::ZERO, PackDepth::D0, 0).unwrap(), None);
        assert_eq!(disk.get(B256::repeat_byte(0xff), PackDepth::D6, 0).unwrap(), None);

        // Verify owner range scan returns exact sorted subset for each owner.
        for o_idx in 0..17u32 {
            let owner = keccak256(format!("owner-{o_idx}").as_bytes());
            let mut got = Vec::new();
            disk.for_owner(owner, |d, p, ptr| {
                got.push((d, p, ptr));
                Ok(())
            })
            .unwrap();
            let mut exp: Vec<_> = expected
                .iter()
                .filter(|((o, _, _), _)| *o == owner)
                .map(|((_, d, p), ptr)| (*d, *p, *ptr))
                .collect();
            exp.sort_by_key(|(d, p, _)| (*d as u8, *p));
            assert_eq!(got, exp);
        }

        // Reopen from disk and check corruption detection.
        let reopened = StoragePtrDisk::open(&idx_path).unwrap();
        assert_eq!(reopened.record_count(), expected.len() as u64);

        let mut bytes = fs::read(&idx_path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        fs::write(&idx_path, &bytes).unwrap();
        assert!(StoragePtrDisk::open(&idx_path).is_err());
    }

    #[test]
    fn immutable_disk_roundtrip_and_upper_cache() {
        let dir = tempfile::tempdir().unwrap();

        let mut imm_sorter = ExternalSorter::<33, 12>::new(dir.path(), "imm", 4096).unwrap();

        let mut exp_split = imbl::HashMap::new();
        let mut exp_imm = HashMap::new();
        for i in 0..300u64 {
            let owner = keccak256(i.to_be_bytes());
            let depth = PackDepth::from_u8(((i % 6) + 1) as u8).unwrap();
            let cm = ContractMeta::new(depth, 1_000_000_000_000 + i, 9_000_000_000_000 + i * 3);
            exp_split.insert(owner, cm);

            let kind = match i % 3 {
                0 => ImmutableKind::Bytecode,
                1 => ImmutableKind::Header,
                _ => ImmutableKind::Bal,
            };
            let ptr = PackPtr {
                pack_id: 2,
                offset: 16 + (i as u32) * 32,
                len: 20,
            };
            imm_sorter
                .push(encode_immutable_key(kind, owner), encode_pack_ptr_bytes(ptr))
                .unwrap();
            exp_imm.insert((kind, owner), ptr);
        }

        let dep_id = B256::repeat_byte(0xab);
        let active = ActiveIndexMeta::for_generation(dep_id, 5);
        let stor_w = SortedTableWriter::<37, 12>::create(
            dir.path().join(&active.storage_file),
            DEFAULT_FENCEPOST_STRIDE,
        )
        .unwrap();
        let _ = stor_w.finish().unwrap();
        let imm_disk = ImmutablePtrDisk::from_table(
            imm_sorter.finish(dir.path().join(&active.immutables_file)).unwrap(),
        );

        for (&(k, h), &p) in &exp_imm {
            assert_eq!(imm_disk.get(k, h).unwrap(), Some(p));
        }

        // Upper-trie node tables: every path of up to 2 nibbles plus the longest one, written
        // in `Nibbles` order, which must also be the byte order of the encoded keys.
        let mut paths = vec![Nibbles::default(), Nibbles::from_nibbles([15, 15, 15, 15, 15])];
        for a in 0..16u8 {
            paths.push(Nibbles::from_nibbles([a]));
            paths.extend((0..16u8).map(|b| Nibbles::from_nibbles([a, b])));
        }
        paths.sort();
        let node_of = |p: &Nibbles| Bytes::from(vec![p.len() as u8 + 1; 1 + p.len() * 100]);
        let mut ua_w = SortedTableWriter::<5, UPPER_VAL_LEN>::create(
            dir.path().join(&active.upper_account_file),
            UPPER_FENCEPOST_STRIDE,
        )
        .unwrap();
        for p in &paths {
            let key = encode_upper_path(p).unwrap();
            assert_eq!(decode_upper_path(&key), *p);
            ua_w.push_sorted(&key, &encode_upper_node(&node_of(p)).unwrap()).unwrap();
        }
        let ua_disk = ua_w.finish().unwrap();
        for p in &paths {
            let val = ua_disk.get(&encode_upper_path(p).unwrap()).unwrap().unwrap();
            assert_eq!(decode_upper_node(&val).unwrap(), node_of(p));
        }
        assert_eq!(ua_disk.get(&encode_upper_path(&Nibbles::from_nibbles([1, 2, 3])).unwrap()).unwrap(), None);
        assert!(encode_upper_path(&Nibbles::from_nibbles([0; 6])).is_none());
        assert!(encode_upper_node(&[0u8; MAX_UPPER_NODE_LEN + 1]).is_err());
        assert!(encode_upper_node(&[]).is_err());
        let mut val = encode_upper_node(&[7u8; MAX_UPPER_NODE_LEN]).unwrap();
        assert_eq!(decode_upper_node(&val).unwrap().len(), MAX_UPPER_NODE_LEN);
        val[300] ^= 1;
        assert!(decode_upper_node(&val).is_err(), "a flipped bit in a node is detected");
        let us_w = SortedTableWriter::<37, UPPER_VAL_LEN>::create(
            dir.path().join(&active.upper_storage_file),
            UPPER_FENCEPOST_STRIDE,
        )
        .unwrap();
        let _ = us_w.finish().unwrap();

        // Save and reload upper cache + active.meta + bundle.
        let mut accts = AccountPtrTable::new();
        accts.set(42, PackPtr { pack_id: 1, offset: 16, len: 100 });

        let upper_path = dir.path().join(&active.upper_file);
        save_upper_cache(&upper_path, dep_id, 5, &accts, &exp_split).unwrap();
        save_active_meta(dir.path(), &active).unwrap();

        let loaded_meta = load_active_meta(dir.path()).unwrap();
        assert_eq!(loaded_meta, active);
        let bundle = DiskIndexBundle::open_from_meta(dir.path(), &loaded_meta).unwrap();
        assert_eq!(bundle.immutables.as_ref().unwrap().record_count(), 300);
        assert!(bundle.total_bytes() > 0);

        let (accts2, split2) = load_upper_cache(&upper_path, dep_id, 5).unwrap();
        assert_eq!(accts2.get(42), PackPtr { pack_id: 1, offset: 16, len: 100 });
        assert_eq!(split2.len(), 300);
        for (&o, &cm) in &exp_split {
            assert_eq!(split2.get(&o), Some(&cm));
        }
        assert_eq!(bundle.upper_account.as_ref().unwrap().record_count(), paths.len() as u64);
        // Wrong deployment_id must fail cleanly.
        assert!(load_upper_cache(&upper_path, B256::repeat_byte(0xcd), 5).is_err());

        // Superseded bundle unlinks its files when dropped.
        bundle.mark_superseded();
        drop(bundle);
        assert!(!dir.path().join(&active.immutables_file).exists());
        assert!(!dir.path().join(&active.upper_account_file).exists());
        assert!(!upper_path.exists());
    }
}
