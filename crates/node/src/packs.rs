//! Direct-offset S3 pack store (`docs/origin-spec.md` §5.1, §9).
//!
//! Durable finalized state stored as immutable append-only pack files in any
//! S3-compatible [`ObjectStore`], indexed in RAM by 12-byte [`PackPtr`]s so
//! every cold miss performs strictly 1.0 HTTP Range `GET`.
//!
//! Key layout:
//! - `packs/<pack_id:08x>.pack`     — immutable pack file (`ELPK` v1, zstd footer + 48 B BLAKE3 trailer)
//! - `checkpoints/<seq:08x>.ckpt`   — periodic zstd-compressed pointer-index + upper-trie checkpoint (`ELCK` v1)
//! - `manifests/<seq:08x>.json`     — immutable per-epoch manifest history
//! - `manifest.json`                — single-writer head pointer, CAS-fenced via `If-Match` / `If-None-Match`

use crate::codec::{ContractMeta, PackDepth, PackPtr, SubtreeKey, ACCOUNT_SUBTREE_COUNT};
use crate::config::{OriginConfig, S3Config};
use crate::disk_index::{
    cleanup_unreferenced_files, encode_contract_meta_bytes, encode_immutable_key,
    encode_pack_ptr_bytes, encode_storage_key, load_active_meta, load_upper_cache,
    encode_upper_node, read_exact_at_file, upper_account_key, upper_storage_key,
    save_active_meta, save_upper_cache, ActiveIndexMeta, DiskIndexBundle, ExternalSorter,
    ImmutablePtrDisk, SortedTableWriter, StoragePtrDisk, DEFAULT_FENCEPOST_STRIDE,
    DEFAULT_SORTER_MEM_BYTES, UPPER_FENCEPOST_STRIDE, UPPER_VAL_LEN,
};
use crate::store::{FinalizedBackend, FinalizedSnapshot, ImmutableKind, ObjectStore, StoreError};
use alloy_primitives::{Bytes, B256};
use alloy_trie::Nibbles;
use parking_lot::{Condvar, Mutex, RwLock};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

// ============================================================================
// Constants & Object Keys
// ============================================================================

/// Pack file header magic (`ELPK`).
pub const PACK_MAGIC: [u8; 4] = *b"ELPK";
/// Current pack file wire format version.
pub const PACK_VERSION: u16 = 1;
/// Fixed pack header length in bytes: `magic(4) + version(2) + kind(2) + epoch_block(8)`.
pub const PACK_HEADER_LEN: usize = 16;
/// Fixed pack trailer length in bytes: `footer_offset(8) + footer_len(4) + reserved(4) + blake3(32)`.
pub const PACK_TRAILER_LEN: usize = 48;

/// Checkpoint file header magic (`ELCK`).
pub const CHECKPOINT_MAGIC: [u8; 4] = *b"ELCK";
/// Legacy v1 checkpoint version (accepted on read, automatically upgraded to v2 on next write).
const CHECKPOINT_VERSION_V1: u16 = 1;
/// Current checkpoint wire format version (section 4 stores only `depth >= D1` split contracts).
pub const CHECKPOINT_VERSION: u16 = 2;
/// Fixed checkpoint header length in bytes: `magic(4) + version(2) + flags(2) + seq(8) + compressed_len(8)`.
pub const CHECKPOINT_HEADER_LEN: usize = 24;
/// Fixed checkpoint trailer length in bytes: `blake3(32)`.
pub const CHECKPOINT_TRAILER_LEN: usize = 32;

/// Head manifest object key (CAS-fenced via conditional PUT).
pub const MANIFEST_KEY: &str = "manifest.json";

/// S3 object key for pack `pack_id`.
pub fn pack_key(pack_id: u32) -> String {
    format!("packs/{pack_id:08x}.pack")
}

/// S3 object key for checkpoint `seq`.
pub fn checkpoint_key(seq: u64) -> String {
    format!("checkpoints/{seq:08x}.ckpt")
}

/// S3 object key for immutable manifest snapshot `seq`.
pub fn versioned_manifest_key(seq: u64) -> String {
    format!("manifests/{seq:08x}.json")
}

// ============================================================================
// Pack Wire Format
// ============================================================================

/// Kind of data stored inside a pack file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u16)]
pub enum PackKind {
    /// Mutable finalized bottom subtrees (eligible for generational GC).
    Mutable = 0,
    /// Write-once immutable blobs (bytecode, headers, BALs — never GC'd).
    Immutable = 1,
}

impl PackKind {
    pub fn from_u16(v: u16) -> Result<Self, StoreError> {
        match v {
            0 => Ok(Self::Mutable),
            1 => Ok(Self::Immutable),
            _ => Err(StoreError::Backend(format!("invalid pack kind: {v}"))),
        }
    }
}

/// Parsed 16-byte pack header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackHeader {
    pub version: u16,
    pub kind: PackKind,
    pub epoch_block: u64,
}

/// Parsed 48-byte pack trailer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackTrailer {
    pub footer_offset: u64,
    pub footer_len: u32,
    pub reserved: u32,
    pub blake3_footer: [u8; 32],
}

/// Key identifying one entry in a pack footer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PackEntryKey {
    Subtree(SubtreeKey),
    Immutable { kind: ImmutableKind, hash: B256 },
}

/// Single entry inside a pack footer.
///
/// `offset == 0 && len == 0` encodes a logical deletion (tombstone) so footer
/// replay during crash recovery removes keys deleted since the last checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackFooterEntry {
    pub key: PackEntryKey,
    pub offset: u32,
    pub len: u32,
}

impl PackFooterEntry {
    pub const fn is_tombstone(&self) -> bool {
        self.len == 0
    }
}

/// Decoded pack footer.
#[derive(Debug, Clone, PartialEq)]
pub struct PackFooter {
    pub entries: Vec<PackFooterEntry>,
    /// Contract metadata upserts/deletions persisted atomically with a mutable pack.
    pub contract_meta_updates: Vec<(B256, Option<ContractMeta>)>,
    /// Upper account trie node upserts/deletions persisted atomically with a mutable pack.
    pub upper_account_updates: Vec<(Nibbles, Option<Bytes>)>,
    /// Upper storage trie node upserts/deletions persisted atomically with a mutable pack.
    pub upper_storage_updates: Vec<((B256, Nibbles), Option<Bytes>)>,
}

/// Fully validated in-memory representation of a pack file.
#[derive(Debug, Clone)]
pub struct DecodedPack {
    pub header: PackHeader,
    pub footer: PackFooter,
    pub trailer: PackTrailer,
    pub bytes: Vec<u8>,
}

impl DecodedPack {
    /// Return the exact raw slice for a non-tombstone footer entry.
    pub fn entry_slice(&self, entry: &PackFooterEntry) -> Option<&[u8]> {
        if entry.is_tombstone() {
            return None;
        }
        let start = entry.offset as usize;
        let end = start.checked_add(entry.len as usize)?;
        self.bytes.get(start..end)
    }
}

/// Builder for encoding an immutable `ELPK` v1 pack file into `W`: a `Vec<u8>` in memory, or a
/// file so the pack never has to fit in RAM.
pub struct PackBuilder<W: Write = Vec<u8>> {
    kind: PackKind,
    zstd_level: i32,
    sink: W,
    /// Bytes written to `sink` so far (the next blob's offset).
    len: u64,
    entries: Vec<PackFooterEntry>,
    contract_meta_updates: Vec<(B256, Option<ContractMeta>)>,
    upper_account_updates: Vec<(Nibbles, Option<Bytes>)>,
    upper_storage_updates: Vec<((B256, Nibbles), Option<Bytes>)>,
    payload_bytes: u64,
}

fn pack_io_err(e: std::io::Error) -> StoreError {
    StoreError::Backend(format!("write pack: {e}"))
}

impl PackBuilder {
    pub fn new(kind: PackKind, epoch_block: u64, zstd_level: i32) -> Self {
        Self::with_sink(Vec::new(), kind, epoch_block, zstd_level)
            .expect("writing to a Vec cannot fail")
    }
}

impl PackBuilder<BufWriter<File>> {
    /// Build the pack in a new file at `path`.
    pub fn create(
        path: &Path,
        kind: PackKind,
        epoch_block: u64,
        zstd_level: i32,
    ) -> Result<Self, StoreError> {
        let file = File::create(path)
            .map_err(|e| StoreError::Backend(format!("create {}: {e}", path.display())))?;
        Self::with_sink(BufWriter::new(file), kind, epoch_block, zstd_level)
    }
}

impl<W: Write> PackBuilder<W> {
    fn with_sink(
        mut sink: W,
        kind: PackKind,
        epoch_block: u64,
        zstd_level: i32,
    ) -> Result<Self, StoreError> {
        let mut header = [0u8; PACK_HEADER_LEN];
        header[0..4].copy_from_slice(&PACK_MAGIC);
        header[4..6].copy_from_slice(&PACK_VERSION.to_le_bytes());
        header[6..8].copy_from_slice(&(kind as u16).to_le_bytes());
        header[8..16].copy_from_slice(&epoch_block.to_le_bytes());
        sink.write_all(&header).map_err(pack_io_err)?;
        Ok(Self {
            kind,
            zstd_level,
            sink,
            len: PACK_HEADER_LEN as u64,
            entries: Vec::new(),
            contract_meta_updates: Vec::new(),
            upper_account_updates: Vec::new(),
            upper_storage_updates: Vec::new(),
            payload_bytes: 0,
        })
    }

    /// Append a non-empty blob and return its `(offset, len)` inside the pack.
    pub fn push_blob(&mut self, key: PackEntryKey, blob: &[u8]) -> Result<(u32, u32), StoreError> {
        validate_entry_key(self.kind, &key)?;
        if blob.is_empty() {
            return Err(StoreError::Backend(
                "cannot push empty blob into pack (len=0 is reserved for tombstones)".into(),
            ));
        }
        let offset_u64 = self.len;
        let len_u64 = blob.len() as u64;
        let end_u64 = offset_u64
            .checked_add(len_u64)
            .ok_or_else(|| StoreError::Backend("pack byte length overflow".into()))?;
        if end_u64 > u32::MAX as u64 {
            return Err(StoreError::Backend(format!(
                "pack payload exceeds 4 GiB u32 offset limit ({end_u64} bytes)"
            )));
        }
        let offset = offset_u64 as u32;
        let len = len_u64 as u32;
        self.sink.write_all(blob).map_err(pack_io_err)?;
        self.len = end_u64;
        self.entries.push(PackFooterEntry { key, offset, len });
        self.payload_bytes += len_u64;
        Ok((offset, len))
    }

    /// Record a tombstone (logical deletion) in the footer without payload bytes.
    pub fn push_tombstone(&mut self, key: PackEntryKey) -> Result<(), StoreError> {
        validate_entry_key(self.kind, &key)?;
        self.entries.push(PackFooterEntry { key, offset: 0, len: 0 });
        Ok(())
    }

    /// Record a contract metadata upsert or deletion in a mutable pack footer.
    pub fn push_contract_meta(
        &mut self,
        owner: B256,
        meta: Option<ContractMeta>,
    ) -> Result<(), StoreError> {
        if self.kind != PackKind::Mutable {
            return Err(StoreError::Backend(
                "contract metadata updates are only valid in mutable packs".into(),
            ));
        }
        self.contract_meta_updates.push((owner, meta));
        Ok(())
    }

    /// Record an upper account trie node upsert or deletion in a mutable pack footer.
    pub fn push_upper_account(
        &mut self,
        path: Nibbles,
        rlp: Option<Bytes>,
    ) -> Result<(), StoreError> {
        if self.kind != PackKind::Mutable {
            return Err(StoreError::Backend(
                "upper account updates are only valid in mutable packs".into(),
            ));
        }
        self.upper_account_updates.push((path, rlp));
        Ok(())
    }

    /// Record an upper storage trie node upsert or deletion in a mutable pack footer.
    pub fn push_upper_storage(
        &mut self,
        key: (B256, Nibbles),
        rlp: Option<Bytes>,
    ) -> Result<(), StoreError> {
        if self.kind != PackKind::Mutable {
            return Err(StoreError::Backend(
                "upper storage updates are only valid in mutable packs".into(),
            ));
        }
        self.upper_storage_updates.push((key, rlp));
        Ok(())
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn payload_bytes(&self) -> u64 {
        self.payload_bytes
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
            && self.contract_meta_updates.is_empty()
            && self.upper_account_updates.is_empty()
            && self.upper_storage_updates.is_empty()
    }

    /// Finalize the pack by appending the zstd-compressed footer and 48-byte BLAKE3 trailer.
    ///
    /// Returns `(sink, payload_bytes, entries)`; the sink is flushed and holds the whole pack.
    pub fn finish(mut self) -> Result<(W, u64, Vec<PackFooterEntry>), StoreError> {
        let footer_raw = encode_footer_raw(
            &self.entries,
            &self.contract_meta_updates,
            &self.upper_account_updates,
            &self.upper_storage_updates,
        )?;
        let footer_zstd = zstd::stream::encode_all(Cursor::new(footer_raw), self.zstd_level)
            .map_err(|e| StoreError::Backend(format!("zstd encode pack footer: {e}")))?;

        let footer_offset = self.len;
        let footer_len = u32::try_from(footer_zstd.len())
            .map_err(|_| StoreError::Backend("compressed pack footer exceeds u32::MAX".into()))?;
        let blake3_footer = *blake3::hash(&footer_zstd).as_bytes();

        // 48-byte trailer: [footer_offset: u64][footer_len: u32][reserved: u32][blake3_footer: 32 B]
        let mut trailer = [0u8; PACK_TRAILER_LEN];
        trailer[0..8].copy_from_slice(&footer_offset.to_le_bytes());
        trailer[8..12].copy_from_slice(&footer_len.to_le_bytes());
        trailer[16..48].copy_from_slice(&blake3_footer);
        self.sink.write_all(&footer_zstd).map_err(pack_io_err)?;
        self.sink.write_all(&trailer).map_err(pack_io_err)?;
        self.sink.flush().map_err(pack_io_err)?;
        Ok((self.sink, self.payload_bytes, self.entries))
    }
}

/// Decode and validate a 16-byte pack header.
pub fn decode_pack_header(bytes: &[u8]) -> Result<PackHeader, StoreError> {
    if bytes.len() != PACK_HEADER_LEN {
        return Err(StoreError::Backend(format!(
            "pack header wrong length: expected {PACK_HEADER_LEN}, got {}",
            bytes.len()
        )));
    }
    if bytes[0..4] != PACK_MAGIC {
        return Err(StoreError::Backend(format!(
            "invalid pack magic: expected {:?}, got {:?}",
            PACK_MAGIC,
            &bytes[0..4]
        )));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != PACK_VERSION {
        return Err(StoreError::Backend(format!(
            "unsupported pack version: expected {PACK_VERSION}, got {version}"
        )));
    }
    let kind = PackKind::from_u16(u16::from_le_bytes([bytes[6], bytes[7]]))?;
    let epoch_block = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    Ok(PackHeader { version, kind, epoch_block })
}

/// Decode and validate a 48-byte pack trailer against the total pack file length.
pub fn decode_pack_trailer(bytes: &[u8], total_pack_len: u64) -> Result<PackTrailer, StoreError> {
    if total_pack_len < (PACK_HEADER_LEN + PACK_TRAILER_LEN) as u64 {
        return Err(StoreError::Backend(format!(
            "pack truncated: {total_pack_len} bytes < minimum {}",
            PACK_HEADER_LEN + PACK_TRAILER_LEN
        )));
    }
    if bytes.len() != PACK_TRAILER_LEN {
        return Err(StoreError::Backend(format!(
            "pack trailer wrong length: expected {PACK_TRAILER_LEN}, got {}",
            bytes.len()
        )));
    }
    let footer_offset = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let footer_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let reserved = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    if reserved != 0 {
        return Err(StoreError::Backend(format!(
            "corrupt pack trailer: non-zero reserved field {reserved:#x}"
        )));
    }
    if footer_offset < PACK_HEADER_LEN as u64 {
        return Err(StoreError::Backend(format!(
            "corrupt pack trailer: footer_offset {footer_offset} overlaps header"
        )));
    }
    let expected_trailer_start = total_pack_len - PACK_TRAILER_LEN as u64;
    let footer_end = footer_offset.checked_add(footer_len as u64).ok_or_else(|| {
        StoreError::Backend("corrupt pack trailer: footer_offset + footer_len overflow".into())
    })?;
    if footer_end != expected_trailer_start {
        return Err(StoreError::Backend(format!(
            "corrupt pack trailer: footer ends at {footer_end}, expected {expected_trailer_start}"
        )));
    }
    let mut blake3_footer = [0u8; 32];
    blake3_footer.copy_from_slice(&bytes[16..48]);
    Ok(PackTrailer { footer_offset, footer_len, reserved, blake3_footer })
}

/// Verify BLAKE3 checksum of compressed footer bytes, decompress, and validate all entries.
pub fn decode_pack_footer(
    header: &PackHeader,
    trailer: &PackTrailer,
    footer_zstd: &[u8],
) -> Result<PackFooter, StoreError> {
    if footer_zstd.len() != trailer.footer_len as usize {
        return Err(StoreError::Backend(format!(
            "pack footer length mismatch: expected {}, got {}",
            trailer.footer_len,
            footer_zstd.len()
        )));
    }
    let actual_hash = *blake3::hash(footer_zstd).as_bytes();
    if actual_hash != trailer.blake3_footer {
        return Err(StoreError::Backend(format!(
            "pack footer BLAKE3 mismatch: expected {}, got {}",
            hex32(&trailer.blake3_footer),
            hex32(&actual_hash)
        )));
    }
    let raw = crate::trie_util::decode_zstd_bounded(footer_zstd, 256 * 1024 * 1024, "pack footer")
        .map_err(StoreError::Backend)?;
    decode_footer_raw(header.kind, trailer.footer_offset, &raw)
}

/// Decode and fully validate a complete in-memory pack file.
pub fn decode_pack(bytes: Vec<u8>) -> Result<DecodedPack, StoreError> {
    let total_len = bytes.len() as u64;
    if bytes.len() < PACK_HEADER_LEN + PACK_TRAILER_LEN {
        return Err(StoreError::Backend(format!(
            "pack truncated ({} bytes)",
            bytes.len()
        )));
    }
    let header = decode_pack_header(&bytes[..PACK_HEADER_LEN])?;
    let trailer = decode_pack_trailer(&bytes[bytes.len() - PACK_TRAILER_LEN..], total_len)?;
    let f_start = trailer.footer_offset as usize;
    let f_end = f_start + trailer.footer_len as usize;
    let footer = decode_pack_footer(&header, &trailer, &bytes[f_start..f_end])?;
    Ok(DecodedPack { header, footer, trailer, bytes })
}

/// Fetch and validate only the header, trailer, and footer of a remote pack using range GETs.
pub fn read_pack_footer_remote<S: ObjectStore + ?Sized>(
    store: &S,
    pack_id: u32,
) -> Result<(PackHeader, PackFooter, PackTrailer), StoreError> {
    let key = pack_key(pack_id);
    let total_len = store.head_len(&key)?;
    if total_len < (PACK_HEADER_LEN + PACK_TRAILER_LEN) as u64 {
        return Err(StoreError::Backend(format!(
            "pack {key} truncated ({total_len} bytes)"
        )));
    }
    let header_bytes = store.get_range(&key, 0, PACK_HEADER_LEN as u64)?;
    let header = decode_pack_header(&header_bytes)?;
    let trailer_bytes =
        store.get_range(&key, total_len - PACK_TRAILER_LEN as u64, PACK_TRAILER_LEN as u64)?;
    let trailer = decode_pack_trailer(&trailer_bytes, total_len)?;
    let footer_zstd = store.get_range(&key, trailer.footer_offset, trailer.footer_len as u64)?;
    let footer = decode_pack_footer(&header, &trailer, &footer_zstd)?;
    Ok((header, footer, trailer))
}

/// Read and validate the header and footer of a pack file on local disk.
fn read_pack_footer_file(file: &File) -> Result<(PackHeader, PackFooter), StoreError> {
    let io = |e: std::io::Error| StoreError::Backend(format!("read pack file: {e}"));
    let total_len = file.metadata().map_err(io)?.len();
    if total_len < (PACK_HEADER_LEN + PACK_TRAILER_LEN) as u64 {
        return Err(StoreError::Backend(format!("pack file truncated ({total_len} bytes)")));
    }
    let mut header_bytes = [0u8; PACK_HEADER_LEN];
    read_exact_at_file(file, &mut header_bytes, 0).map_err(io)?;
    let header = decode_pack_header(&header_bytes)?;
    let mut trailer_bytes = [0u8; PACK_TRAILER_LEN];
    read_exact_at_file(file, &mut trailer_bytes, total_len - PACK_TRAILER_LEN as u64).map_err(io)?;
    let trailer = decode_pack_trailer(&trailer_bytes, total_len)?;
    let mut footer_zstd = vec![0u8; trailer.footer_len as usize];
    read_exact_at_file(file, &mut footer_zstd, trailer.footer_offset).map_err(io)?;
    let footer = decode_pack_footer(&header, &trailer, &footer_zstd)?;
    Ok((header, footer))
}

fn validate_entry_key(pack_kind: PackKind, key: &PackEntryKey) -> Result<(), StoreError> {
    match (pack_kind, key) {
        (PackKind::Mutable, PackEntryKey::Subtree(sk)) => validate_subtree_key(sk),
        (PackKind::Immutable, PackEntryKey::Immutable { .. }) => Ok(()),
        (PackKind::Mutable, PackEntryKey::Immutable { .. }) => Err(StoreError::Backend(
            "immutable entry key not allowed in mutable pack".into(),
        )),
        (PackKind::Immutable, PackEntryKey::Subtree(_)) => Err(StoreError::Backend(
            "subtree entry key not allowed in immutable pack".into(),
        )),
    }
}

fn validate_subtree_key(key: &SubtreeKey) -> Result<(), StoreError> {
    match key {
        SubtreeKey::Account(prefix) => {
            if (*prefix as usize) >= ACCOUNT_SUBTREE_COUNT {
                return Err(StoreError::Backend(format!(
                    "account subtree prefix {prefix} out of bounds (< {ACCOUNT_SUBTREE_COUNT})"
                )));
            }
            Ok(())
        }
        SubtreeKey::Storage { depth, prefix, .. } => {
            let max_exclusive = depth.max_buckets();
            if *prefix >= max_exclusive {
                return Err(StoreError::Backend(format!(
                    "storage subtree prefix {prefix} out of bounds for depth {depth:?} (< {max_exclusive})"
                )));
            }
            Ok(())
        }
    }
}

fn immutable_kind_from_u8(v: u8) -> Result<ImmutableKind, StoreError> {
    match v {
        0 => Ok(ImmutableKind::Bytecode),
        1 => Ok(ImmutableKind::Header),
        2 => Ok(ImmutableKind::Bal),
        _ => Err(StoreError::Backend(format!("invalid immutable kind: {v}"))),
    }
}

fn encode_footer_raw(
    entries: &[PackFooterEntry],
    contract_meta_updates: &[(B256, Option<ContractMeta>)],
    upper_account_updates: &[(Nibbles, Option<Bytes>)],
    upper_storage_updates: &[((B256, Nibbles), Option<Bytes>)],
) -> Result<Vec<u8>, StoreError> {
    let entry_count = u32::try_from(entries.len())
        .map_err(|_| StoreError::Backend("pack footer entry count exceeds u32::MAX".into()))?;
    let meta_count = u32::try_from(contract_meta_updates.len())
        .map_err(|_| StoreError::Backend("pack footer meta count exceeds u32::MAX".into()))?;
    let ua_count = u32::try_from(upper_account_updates.len())
        .map_err(|_| StoreError::Backend("pack footer upper account count exceeds u32::MAX".into()))?;
    let us_count = u32::try_from(upper_storage_updates.len())
        .map_err(|_| StoreError::Backend("pack footer upper storage count exceeds u32::MAX".into()))?;

    let mut out = Vec::with_capacity(16 + entries.len() * 16 + contract_meta_updates.len() * 48);
    out.extend_from_slice(&entry_count.to_le_bytes());
    for e in entries {
        match e.key {
            PackEntryKey::Subtree(SubtreeKey::Account(prefix)) => {
                out.push(0u8);
                out.extend_from_slice(&prefix.to_le_bytes());
            }
            PackEntryKey::Subtree(SubtreeKey::Storage { owner, depth, prefix }) => {
                out.push(1u8);
                out.extend_from_slice(owner.as_slice());
                out.push(depth as u8);
                out.extend_from_slice(&prefix.to_le_bytes());
            }
            PackEntryKey::Immutable { kind, hash } => {
                out.push(2u8);
                out.push(kind as u8);
                out.extend_from_slice(hash.as_slice());
            }
        }
        out.extend_from_slice(&e.offset.to_le_bytes());
        out.extend_from_slice(&e.len.to_le_bytes());
    }
    out.extend_from_slice(&meta_count.to_le_bytes());
    for (owner, meta) in contract_meta_updates {
        out.extend_from_slice(owner.as_slice());
        match meta {
            None => out.push(0u8),
            Some(m) => {
                out.push(1u8);
                encode_contract_meta(&mut out, m);
            }
        }
    }
    out.extend_from_slice(&ua_count.to_le_bytes());
    for (path, val) in upper_account_updates {
        encode_nibbles(&mut out, path)?;
        match val {
            None => out.push(0u8),
            Some(b) => {
                out.push(1u8);
                encode_bytes(&mut out, b)?;
            }
        }
    }
    out.extend_from_slice(&us_count.to_le_bytes());
    for ((owner, path), val) in upper_storage_updates {
        out.extend_from_slice(owner.as_slice());
        encode_nibbles(&mut out, path)?;
        match val {
            None => out.push(0u8),
            Some(b) => {
                out.push(1u8);
                encode_bytes(&mut out, b)?;
            }
        }
    }
    Ok(out)
}

fn decode_footer_raw(
    pack_kind: PackKind,
    footer_offset: u64,
    raw: &[u8],
) -> Result<PackFooter, StoreError> {
    let mut r = BinReader::new(raw);
    let entry_count = r.read_u32()? as usize;
    let mut entries = Vec::with_capacity(entry_count.min(65_536));
    for _ in 0..entry_count {
        let tag = r.read_u8()?;
        let key = match tag {
            0 => PackEntryKey::Subtree(SubtreeKey::Account(r.read_u32()?)),
            1 => {
                let owner = r.read_b256()?;
                let depth = PackDepth::from_u8(r.read_u8()?).map_err(StoreError::Backend)?;
                let prefix = r.read_u32()?;
                PackEntryKey::Subtree(SubtreeKey::Storage { owner, depth, prefix })
            }
            2 => {
                let kind = immutable_kind_from_u8(r.read_u8()?)?;
                let hash = r.read_b256()?;
                PackEntryKey::Immutable { kind, hash }
            }
            _ => return Err(StoreError::Backend(format!("invalid footer entry tag: {tag}"))),
        };
        validate_entry_key(pack_kind, &key)?;
        let offset = r.read_u32()?;
        let len = r.read_u32()?;
        if len == 0 {
            if offset != 0 {
                return Err(StoreError::Backend(format!(
                    "corrupt tombstone entry: len=0 but offset={offset}"
                )));
            }
        } else {
            if (offset as u64) < PACK_HEADER_LEN as u64 {
                return Err(StoreError::Backend(format!(
                    "corrupt footer entry: offset {offset} overlaps pack header"
                )));
            }
            let end = (offset as u64) + (len as u64);
            if end > footer_offset {
                return Err(StoreError::Backend(format!(
                    "corrupt footer entry: slice {offset}..{end} extends past footer_offset {footer_offset}"
                )));
            }
        }
        entries.push(PackFooterEntry { key, offset, len });
    }

    let meta_count = r.read_u32()? as usize;
    if meta_count > 0 && pack_kind != PackKind::Mutable {
        return Err(StoreError::Backend(
            "contract metadata updates present in immutable pack".into(),
        ));
    }
    let mut contract_meta_updates = Vec::with_capacity(meta_count.min(4096));
    for _ in 0..meta_count {
        let owner = r.read_b256()?;
        let present = r.read_u8()?;
        let meta = match present {
            0 => None,
            1 => Some(decode_contract_meta(&mut r)?),
            _ => {
                return Err(StoreError::Backend(format!(
                    "invalid contract_meta presence byte: {present}"
                )));
            }
        };
        contract_meta_updates.push((owner, meta));
    }

    let mut upper_account_updates = Vec::new();
    let mut upper_storage_updates = Vec::new();
    if r.pos < raw.len() {
        let ua_count = r.read_u32()? as usize;
        if ua_count > 0 && pack_kind != PackKind::Mutable {
            return Err(StoreError::Backend(
                "upper account updates present in immutable pack".into(),
            ));
        }
        upper_account_updates.reserve(ua_count.min(4096));
        for _ in 0..ua_count {
            let path = decode_nibbles(&mut r)?;
            let present = r.read_u8()?;
            let val = match present {
                0 => None,
                1 => Some(decode_bytes(&mut r)?),
                _ => {
                    return Err(StoreError::Backend(format!(
                        "invalid upper_account presence byte: {present}"
                    )));
                }
            };
            upper_account_updates.push((path, val));
        }

        let us_count = r.read_u32()? as usize;
        if us_count > 0 && pack_kind != PackKind::Mutable {
            return Err(StoreError::Backend(
                "upper storage updates present in immutable pack".into(),
            ));
        }
        upper_storage_updates.reserve(us_count.min(4096));
        for _ in 0..us_count {
            let owner = r.read_b256()?;
            let path = decode_nibbles(&mut r)?;
            let present = r.read_u8()?;
            let val = match present {
                0 => None,
                1 => Some(decode_bytes(&mut r)?),
                _ => {
                    return Err(StoreError::Backend(format!(
                        "invalid upper_storage presence byte: {present}"
                    )));
                }
            };
            upper_storage_updates.push(((owner, path), val));
        }
    }

    r.ensure_eof("pack footer")?;
    Ok(PackFooter {
        entries,
        contract_meta_updates,
        upper_account_updates,
        upper_storage_updates,
    })
}

// ============================================================================
// Manifest & PackMeta
// ============================================================================

/// Live-byte and lifecycle metadata for a single pack file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackMeta {
    pub pack_id: u32,
    pub total_bytes: u64,
    pub live_bytes: u64,
    pub kind: PackKind,
    /// Manifest epoch `seq` at which generational GC retired this pack.
    /// `None` while active; `Some(seq)` while awaiting delayed deletion.
    #[serde(default)]
    pub retired_at_epoch: Option<u64>,
    /// Unix timestamp (seconds) at which generational GC retired this pack.
    /// `0` while active or for legacy manifests serialized before this field existed.
    #[serde(default)]
    pub retired_at_unix: u64,
}

impl PackMeta {
    /// Fraction of payload bytes in this pack that are still referenced.
    pub fn live_ratio(&self) -> f64 {
        if self.total_bytes == 0 {
            0.0
        } else {
            (self.live_bytes as f64) / (self.total_bytes as f64)
        }
    }
}

/// Generate a CSPRNG 256-bit deployment stamp persisted in [`Manifest::deployment_id`]
/// so wiping S3 and re-bootstrapping the exact same block always invalidates stale local NVMe caches.
pub fn generate_deployment_id() -> B256 {
    let mut os_bytes = [0u8; 32];
    let got_urandom = File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut os_bytes))
        .is_ok();

    let mut h = blake3::Hasher::new();
    h.update(b"ethlight-deployment-id-v2");
    if got_urandom {
        h.update(&os_bytes);
    }

    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    h.update(&seq.to_le_bytes());
    h.update(&std::process::id().to_le_bytes());
    if let Ok(dur) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        h.update(&dur.as_nanos().to_le_bytes());
    }
    for i in 0..4u64 {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        let rs = RandomState::new();
        let mut rh = rs.build_hasher();
        rh.write_u64(i);
        rh.write_u64(seq);
        h.update(&rh.finish().to_le_bytes());
    }

    let out = B256::from(*h.finalize().as_bytes());
    if out.is_zero() {
        B256::repeat_byte(1)
    } else {
        out
    }
}

fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Authoritative cluster state committed atomically via `manifest.json` CAS.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    /// Monotonically increasing epoch/manifest sequence number.
    pub seq: u64,
    /// Deterministic deployment stamp generated once on first commit (`seq == 1`)
    /// so local NVMe caches detect bucket wipes and re-bootstraps.
    #[serde(default)]
    pub deployment_id: B256,
    pub finalized_number: u64,
    pub finalized_hash: B256,
    pub finalized_state_root: B256,
    /// Sequence number of the latest durable checkpoint (`checkpoints/<seq:08x>.ckpt`).
    pub latest_checkpoint_seq: Option<u64>,
    /// Next pack ID to allocate (`>= 1`; `0` is reserved for [`PackPtr::EMPTY`]).
    pub next_pack_id: u32,
    /// Active packs and retired packs awaiting delayed deletion.
    pub active_packs: Vec<PackMeta>,
    /// Pack IDs written after `latest_checkpoint_seq` whose footers must be replayed on recovery.
    pub packs_since_checkpoint: Vec<u32>,
}

impl Default for Manifest {
    fn default() -> Self {
        Self {
            seq: 0,
            deployment_id: B256::ZERO,
            finalized_number: 0,
            finalized_hash: B256::ZERO,
            finalized_state_root: B256::ZERO,
            latest_checkpoint_seq: None,
            next_pack_id: 1,
            active_packs: Vec::new(),
            packs_since_checkpoint: Vec::new(),
        }
    }
}

// ============================================================================
// Unified Streaming Checkpoint Wire Format (`ELCK` v1/v2)
// ============================================================================

/// RAII guard that removes a temporary file on drop (even on error/unwind).
struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

static CKPT_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_ckpt_temp_path(idx_dir: &Path, tag: &str) -> PathBuf {
    let n = CKPT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    idx_dir.join(format!("tmp_ckpt_{tag}_{}_{n}.ckpt", std::process::id()))
}

struct StreamBinReader<R: Read> {
    inner: R,
}

impl<R: Read> StreamBinReader<R> {
    fn new(inner: R) -> Self {
        Self { inner }
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), StoreError> {
        self.inner
            .read_exact(buf)
            .map_err(|e| StoreError::Backend(format!("stream checkpoint read: {e}")))
    }

    fn read_u8(&mut self) -> Result<u8, StoreError> {
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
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

    fn read_pack_ptr(&mut self) -> Result<PackPtr, StoreError> {
        let pack_id = self.read_u32()?;
        let offset = self.read_u32()?;
        let len = self.read_u32()?;
        if (pack_id == 0 && (offset != 0 || len != 0)) || (pack_id != 0 && len == 0) {
            return Err(StoreError::Backend(format!(
                "corrupt PackPtr in checkpoint: pack_id={pack_id} offset={offset} len={len}"
            )));
        }
        Ok(PackPtr { pack_id, offset, len })
    }

    fn read_contract_meta(&mut self) -> Result<ContractMeta, StoreError> {
        let depth = PackDepth::from_u8(self.read_u8()?).map_err(StoreError::Backend)?;
        let approx_leaves = self.read_u64()?;
        let approx_zstd_bytes = self.read_u64()?;
        Ok(ContractMeta { depth, approx_leaves, approx_zstd_bytes })
    }

    fn read_nibbles(&mut self) -> Result<Nibbles, StoreError> {
        let len = self.read_u16()? as usize;
        if len > 64 {
            return Err(StoreError::Backend(format!(
                "corrupt nibble len {len} in checkpoint"
            )));
        }
        let mut buf = vec![0u8; len];
        self.read_exact(&mut buf)?;
        if buf.iter().any(|&b| b >= 16) {
            return Err(StoreError::Backend("corrupt nibble value >= 16 in checkpoint".into()));
        }
        Ok(Nibbles::from_nibbles_unchecked(buf))
    }

    fn read_bytes(&mut self) -> Result<Bytes, StoreError> {
        let len = self.read_u32()? as usize;
        if len > 64 * 1024 * 1024 {
            return Err(StoreError::Backend(format!(
                "corrupt checkpoint bytes len {len}"
            )));
        }
        let mut buf = vec![0u8; len];
        self.read_exact(&mut buf)?;
        Ok(Bytes::from(buf))
    }

    fn ensure_eof(&mut self, what: &str) -> Result<(), StoreError> {
        let mut extra = [0u8; 1];
        let n = self
            .inner
            .read(&mut extra)
            .map_err(|e| StoreError::Backend(format!("stream checkpoint eof check: {e}")))?;
        if n != 0 {
            return Err(StoreError::Backend(format!("trailing bytes in {what}")));
        }
        Ok(())
    }
}

/// Verify an `ELCK` v1/v2 header + streaming BLAKE3 trailer on `reader` (`total_len` bytes)
/// and return the compressed body length ready to stream from `CHECKPOINT_HEADER_LEN`.
fn verify_checkpoint_envelope<R: Read + Seek>(
    reader: &mut R,
    total_len: u64,
    expected_seq: u64,
) -> Result<u64, StoreError> {
    let min_len = (CHECKPOINT_HEADER_LEN + CHECKPOINT_TRAILER_LEN) as u64;
    if total_len < min_len {
        return Err(StoreError::Backend(format!(
            "checkpoint truncated ({total_len} bytes)"
        )));
    }
    let body_end = total_len - CHECKPOINT_TRAILER_LEN as u64;

    reader
        .seek(SeekFrom::Start(0))
        .map_err(|e| StoreError::Backend(format!("seek checkpoint start: {e}")))?;
    let mut header = [0u8; CHECKPOINT_HEADER_LEN];
    reader
        .read_exact(&mut header)
        .map_err(|e| StoreError::Backend(format!("read checkpoint header: {e}")))?;
    if header[0..4] != CHECKPOINT_MAGIC {
        return Err(StoreError::Backend("invalid checkpoint magic".into()));
    }
    let version = u16::from_le_bytes([header[4], header[5]]);
    if version != CHECKPOINT_VERSION && version != CHECKPOINT_VERSION_V1 {
        return Err(StoreError::Backend(format!(
            "unsupported checkpoint version {version}"
        )));
    }
    let flags = u16::from_le_bytes([header[6], header[7]]);
    if flags != 0 {
        return Err(StoreError::Backend(format!(
            "unsupported checkpoint flags {flags:#x}"
        )));
    }
    let seq = u64::from_le_bytes(header[8..16].try_into().unwrap());
    if seq != expected_seq {
        return Err(StoreError::Backend(format!(
            "checkpoint seq mismatch: expected {expected_seq}, got {seq}"
        )));
    }
    let compressed_len = u64::from_le_bytes(header[16..24].try_into().unwrap());
    let actual_compressed_len = body_end - CHECKPOINT_HEADER_LEN as u64;
    if compressed_len != actual_compressed_len {
        return Err(StoreError::Backend(format!(
            "checkpoint compressed_len mismatch: header {compressed_len}, actual {actual_compressed_len}"
        )));
    }

    let mut hasher = blake3::Hasher::new();
    hasher.update(&header);
    let mut hash_buf = [0u8; 64 * 1024];
    let mut remaining = actual_compressed_len;
    while remaining > 0 {
        let to_read = (remaining as usize).min(hash_buf.len());
        reader
            .read_exact(&mut hash_buf[..to_read])
            .map_err(|e| StoreError::Backend(format!("hash checkpoint body: {e}")))?;
        hasher.update(&hash_buf[..to_read]);
        remaining -= to_read as u64;
    }
    let mut expected_hash = [0u8; CHECKPOINT_TRAILER_LEN];
    reader
        .read_exact(&mut expected_hash)
        .map_err(|e| StoreError::Backend(format!("read checkpoint trailer: {e}")))?;
    if hasher.finalize().as_bytes() != &expected_hash {
        return Err(StoreError::Backend("checkpoint BLAKE3 checksum mismatch".into()));
    }

    reader
        .seek(SeekFrom::Start(CHECKPOINT_HEADER_LEN as u64))
        .map_err(|e| StoreError::Backend(format!("seek checkpoint body: {e}")))?;
    Ok(compressed_len)
}

/// Streaming reader for the sections of an `ELCK` v1/v2 checkpoint payload. The sections
/// must be read in file order: accounts, storage, immutables, split contracts, upper account,
/// upper storage, then [`Self::finish`].
struct CheckpointSections<R: Read>(StreamBinReader<R>);

impl<R: Read> CheckpointSections<R> {
    fn accounts(
        &mut self,
        mut f: impl FnMut(u32, PackPtr) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let r = &mut self.0;
        for _ in 0..r.read_u32()? {
            let prefix = r.read_u32()?;
            validate_subtree_key(&SubtreeKey::Account(prefix))?;
            let ptr = r.read_pack_ptr()?;
            if !ptr.is_empty() {
                f(prefix, ptr)?;
            }
        }
        Ok(())
    }

    fn storage(
        &mut self,
        mut f: impl FnMut(B256, PackDepth, u32, PackPtr) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let r = &mut self.0;
        for _ in 0..r.read_u32()? {
            let owner = r.read_b256()?;
            let depth = PackDepth::from_u8(r.read_u8()?).map_err(StoreError::Backend)?;
            let prefix = r.read_u32()?;
            validate_subtree_key(&SubtreeKey::Storage { owner, depth, prefix })?;
            let ptr = r.read_pack_ptr()?;
            if !ptr.is_empty() {
                f(owner, depth, prefix, ptr)?;
            }
        }
        Ok(())
    }

    fn immutables(
        &mut self,
        mut f: impl FnMut(ImmutableKind, B256, PackPtr) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let r = &mut self.0;
        for _ in 0..r.read_u32()? {
            let kind = immutable_kind_from_u8(r.read_u8()?)?;
            let hash = r.read_b256()?;
            let ptr = r.read_pack_ptr()?;
            if !ptr.is_empty() {
                f(kind, hash, ptr)?;
            }
        }
        Ok(())
    }

    /// v1 checkpoints also include D0 rows, which `set_contract_meta` skips since D0
    /// contracts derive metadata directly from `(owner, D0, 0)` in `storage`.
    fn split_contracts(&mut self, snap: &mut FinalizedSnapshot) -> Result<(), StoreError> {
        let r = &mut self.0;
        for _ in 0..r.read_u32()? {
            let owner = r.read_b256()?;
            let meta = r.read_contract_meta()?;
            snap.set_contract_meta(owner, meta);
        }
        Ok(())
    }

    fn upper_account(
        &mut self,
        mut f: impl FnMut(Nibbles, Bytes) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let r = &mut self.0;
        for _ in 0..r.read_u32()? {
            let path = r.read_nibbles()?;
            f(path, r.read_bytes()?)?;
        }
        Ok(())
    }

    fn upper_storage(
        &mut self,
        mut f: impl FnMut(B256, Nibbles, Bytes) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let r = &mut self.0;
        for _ in 0..r.read_u32()? {
            let owner = r.read_b256()?;
            let path = r.read_nibbles()?;
            f(owner, path, r.read_bytes()?)?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<(), StoreError> {
        self.0.ensure_eof("checkpoint")
    }
}

/// Stream-verify and stream-decode an `ELCK` v1/v2 checkpoint file on disk directly into
/// NVMe disk-backed sorted tables (`<idx_dir>/ckpt_<seq:08x>_*.idx` + `upper.bin` +
/// `active.meta`) using bounded RAM (one ~64 MiB sorter buffer at a time).
pub fn decode_checkpoint_file_to_disk_index(
    ckpt_path: &Path,
    expected_seq: u64,
    deployment_id: B256,
    idx_dir: &Path,
    sorter_mem_bytes: usize,
) -> Result<(FinalizedSnapshot, ActiveIndexMeta), StoreError> {
    fs::create_dir_all(idx_dir)
        .map_err(|e| StoreError::Backend(format!("create idx dir {}: {e}", idx_dir.display())))?;

    let mut file = File::open(ckpt_path)
        .map_err(|e| StoreError::Backend(format!("open checkpoint {}: {e}", ckpt_path.display())))?;
    let file_len = file
        .metadata()
        .map_err(|e| StoreError::Backend(format!("stat checkpoint {}: {e}", ckpt_path.display())))?
        .len();
    let compressed_len = verify_checkpoint_envelope(&mut file, file_len, expected_seq)?;

    let limited = BufReader::with_capacity(256 * 1024, file.take(compressed_len));
    let decoder = zstd::stream::read::Decoder::new(limited)
        .map_err(|e| StoreError::Backend(format!("init zstd checkpoint decoder: {e}")))?;
    let mut sections =
        CheckpointSections(StreamBinReader::new(BufReader::with_capacity(256 * 1024, decoder)));

    let active = ActiveIndexMeta::for_generation(deployment_id, expected_seq);
    let mut snap = FinalizedSnapshot::empty_authoritative();

    let accounts_path = idx_dir.join(&active.accounts_file);
    let mut sorter = ExternalSorter::<4, 12>::new(idx_dir, "accounts", sorter_mem_bytes)?;
    sections.accounts(|prefix, ptr| sorter.push(prefix.to_be_bytes(), encode_pack_ptr_bytes(ptr)))?;
    let accounts_disk = Arc::new(sorter.finish(&accounts_path)?);

    let storage_path = idx_dir.join(&active.storage_file);
    let mut sorter = ExternalSorter::<37, 12>::new(idx_dir, "storage", sorter_mem_bytes)?;
    sections.storage(|owner, depth, prefix, ptr| {
        sorter.push(encode_storage_key(owner, depth, prefix), encode_pack_ptr_bytes(ptr))
    })?;
    let storage_disk = Arc::new(StoragePtrDisk::from_table(sorter.finish(&storage_path)?));

    let imm_path = idx_dir.join(&active.immutables_file);
    let mut sorter = ExternalSorter::<33, 12>::new(idx_dir, "imm", sorter_mem_bytes)?;
    sections.immutables(|kind, hash, ptr| {
        sorter.push(encode_immutable_key(kind, hash), encode_pack_ptr_bytes(ptr))
    })?;
    let imm_disk = Arc::new(ImmutablePtrDisk::from_table(sorter.finish(&imm_path)?));

    sections.split_contracts(&mut snap)?;

    let upper_account_path = idx_dir.join(&active.upper_account_file);
    let mut sorter = ExternalSorter::<5, UPPER_VAL_LEN>::new(idx_dir, "upper_account", sorter_mem_bytes)?;
    sections.upper_account(|path, node| {
        sorter.push(upper_account_key(&path)?, encode_upper_node(&node)?)
    })?;
    let upper_account_disk =
        Arc::new(sorter.finish_with_stride(&upper_account_path, UPPER_FENCEPOST_STRIDE)?);

    let upper_storage_path = idx_dir.join(&active.upper_storage_file);
    let mut sorter = ExternalSorter::<37, UPPER_VAL_LEN>::new(idx_dir, "upper_storage", sorter_mem_bytes)?;
    sections.upper_storage(|owner, path, node| {
        sorter.push(upper_storage_key(owner, &path)?, encode_upper_node(&node)?)
    })?;
    let upper_storage_disk =
        Arc::new(sorter.finish_with_stride(&upper_storage_path, UPPER_FENCEPOST_STRIDE)?);
    sections.finish()?;

    let upper_path = idx_dir.join(&active.upper_file);
    save_upper_cache(&upper_path, deployment_id, expected_seq, &snap.split_contracts)?;
    save_active_meta(idx_dir, &active)?;

    let bundle = Arc::new(DiskIndexBundle::new(
        Some(storage_disk),
        Some(imm_disk),
        Some(accounts_disk),
        Some(upper_account_disk),
        Some(upper_storage_disk),
        deployment_id,
        expected_seq,
        vec![
            storage_path,
            imm_path,
            accounts_path,
            upper_account_path,
            upper_storage_path,
            upper_path,
        ],
    ));
    snap.install_disk_index(bundle);
    Ok((snap, active))
}

/// Stream-verify and decode an in-memory `ELCK` v1/v2 checkpoint into a [`FinalizedSnapshot`].
pub fn decode_checkpoint_snapshot_bytes(
    bytes: &[u8],
    expected_seq: u64,
) -> Result<FinalizedSnapshot, StoreError> {
    let mut cursor = Cursor::new(bytes);
    let compressed_len =
        verify_checkpoint_envelope(&mut cursor, bytes.len() as u64, expected_seq)?;
    let limited = cursor.take(compressed_len);
    let decoder = zstd::stream::read::Decoder::new(limited)
        .map_err(|e| StoreError::Backend(format!("init zstd checkpoint decoder: {e}")))?;
    let mut sections =
        CheckpointSections(StreamBinReader::new(BufReader::with_capacity(64 * 1024, decoder)));

    // A snapshot without a disk index: every section lands in its in-memory map.
    let mut snap = FinalizedSnapshot::empty_authoritative();
    sections.accounts(|prefix, ptr| {
        snap.set_account_ptr(prefix, ptr);
        Ok(())
    })?;
    sections.storage(|owner, depth, prefix, ptr| {
        snap.set_storage_ptr(owner, depth, prefix, ptr);
        Ok(())
    })?;
    sections.immutables(|kind, hash, ptr| {
        snap.set_immutable_ptr(kind, hash, ptr);
        Ok(())
    })?;
    sections.split_contracts(&mut snap)?;
    sections.upper_account(|path, node| {
        snap.set_upper_account_node(path, Some(node));
        Ok(())
    })?;
    sections.upper_storage(|owner, path, node| {
        snap.set_upper_storage_node(owner, path, Some(node));
        Ok(())
    })?;
    sections.finish()?;
    Ok(snap)
}

/// Shared streaming encoder writing a [`FinalizedSnapshot`] as `ELCK` v2 into any
/// `Read + Write + Seek` sink (`File` on disk or `Cursor<Vec<u8>>` in memory).
fn encode_checkpoint_snapshot_stream<W: Read + Write + Seek>(
    seq: u64,
    snap: &FinalizedSnapshot,
    zstd_level: i32,
    sink: &mut W,
) -> Result<(), StoreError> {
    sink.write_all(&[0u8; CHECKPOINT_HEADER_LEN])
        .map_err(|e| StoreError::Backend(format!("write ckpt placeholder header: {e}")))?;

    {
        let bw = BufWriter::with_capacity(256 * 1024, &mut *sink);
        let mut enc = zstd::stream::write::Encoder::new(bw, zstd_level)
            .map_err(|e| StoreError::Backend(format!("init zstd ckpt encoder: {e}")))?;

        let write_all = |enc: &mut zstd::stream::write::Encoder<'_, BufWriter<&mut W>>,
                         data: &[u8]|
         -> Result<(), StoreError> {
            enc.write_all(data)
                .map_err(|e| StoreError::Backend(format!("zstd write ckpt: {e}")))
        };

        // 1. accounts (strictly sorted by prefix)
        let acct_count = u32_checked(snap.account_ptr_count()? as usize, "checkpoint accounts")?;
        write_all(&mut enc, &acct_count.to_le_bytes())?;
        let mut emitted_acct = 0u64;
        snap.for_each_account_ptr(|prefix, ptr| {
            let mut rec = [0u8; 16];
            rec[0..4].copy_from_slice(&prefix.to_le_bytes());
            rec[4..16].copy_from_slice(&encode_pack_ptr_bytes(ptr));
            write_all(&mut enc, &rec)?;
            emitted_acct += 1;
            Ok(())
        })?;
        if emitted_acct != acct_count as u64 {
            return Err(StoreError::Backend(format!(
                "checkpoint accounts count mismatch: header {acct_count}, emitted {emitted_acct}"
            )));
        }

        // 2. storage (canonical sorted by (owner, depth, prefix); wire prefix is LE)
        let stor_count = u32_checked(snap.storage_ptr_count()? as usize, "checkpoint storage")?;
        write_all(&mut enc, &stor_count.to_le_bytes())?;
        let mut emitted_stor = 0u64;
        snap.for_each_storage_ptr(|(owner, depth, prefix), ptr| {
            let mut rec = [0u8; 49];
            rec[0..32].copy_from_slice(owner.as_slice());
            rec[32] = depth as u8;
            rec[33..37].copy_from_slice(&prefix.to_le_bytes());
            rec[37..49].copy_from_slice(&encode_pack_ptr_bytes(ptr));
            write_all(&mut enc, &rec)?;
            emitted_stor += 1;
            Ok(())
        })?;
        if emitted_stor != stor_count as u64 {
            return Err(StoreError::Backend(format!(
                "checkpoint storage count mismatch: header {stor_count}, emitted {emitted_stor}"
            )));
        }

        // 3. immutables (canonical sorted by (kind, hash))
        let imm_count = u32_checked(snap.immutable_ptr_count()? as usize, "checkpoint immutables")?;
        write_all(&mut enc, &imm_count.to_le_bytes())?;
        let mut emitted_imm = 0u64;
        snap.for_each_immutable_ptr(|(kind, hash), ptr| {
            let mut rec = [0u8; 45];
            rec[0] = kind as u8;
            rec[1..33].copy_from_slice(hash.as_slice());
            rec[33..45].copy_from_slice(&encode_pack_ptr_bytes(ptr));
            write_all(&mut enc, &rec)?;
            emitted_imm += 1;
            Ok(())
        })?;
        if emitted_imm != imm_count as u64 {
            return Err(StoreError::Backend(format!(
                "checkpoint immutables count mismatch: header {imm_count}, emitted {emitted_imm}"
            )));
        }

        // 4. split_contracts (`depth >= D1`, canonical sorted by owner)
        let split_count = u32_checked(snap.split_contract_count(), "checkpoint split_contracts")?;
        write_all(&mut enc, &split_count.to_le_bytes())?;
        let mut emitted_split = 0usize;
        snap.for_each_split_contract(|owner, meta| {
            let mut rec = [0u8; 49];
            rec[0..32].copy_from_slice(owner.as_slice());
            rec[32..49].copy_from_slice(&encode_contract_meta_bytes(meta));
            write_all(&mut enc, &rec)?;
            emitted_split += 1;
            Ok(())
        })?;
        if emitted_split != split_count as usize {
            return Err(StoreError::Backend(format!(
                "checkpoint split_contracts count mismatch: header {split_count}, emitted {emitted_split}"
            )));
        }

        // 5. upper_account (canonical sorted by nibbles). The node tables are streamed from
        //    disk, so a first pass counts the live nodes for the section header.
        let mut ua_count = 0usize;
        snap.for_each_upper_account(|_, _| {
            ua_count += 1;
            Ok(())
        })?;
        write_all(&mut enc, &u32_checked(ua_count, "checkpoint upper_account")?.to_le_bytes())?;
        let mut tmp_buf = Vec::new();
        snap.for_each_upper_account(|nibbles, val| {
            tmp_buf.clear();
            encode_nibbles(&mut tmp_buf, &nibbles)?;
            encode_bytes(&mut tmp_buf, &val)?;
            write_all(&mut enc, &tmp_buf)
        })?;

        // 6. upper_storage (canonical sorted by (owner, nibbles))
        let mut us_count = 0usize;
        snap.for_each_upper_storage(|_, _, _| {
            us_count += 1;
            Ok(())
        })?;
        write_all(&mut enc, &u32_checked(us_count, "checkpoint upper_storage")?.to_le_bytes())?;
        snap.for_each_upper_storage(|owner, nibbles, val| {
            tmp_buf.clear();
            tmp_buf.extend_from_slice(owner.as_slice());
            encode_nibbles(&mut tmp_buf, &nibbles)?;
            encode_bytes(&mut tmp_buf, &val)?;
            write_all(&mut enc, &tmp_buf)
        })?;

        let mut bw = enc
            .finish()
            .map_err(|e| StoreError::Backend(format!("finish zstd ckpt encoder: {e}")))?;
        bw.flush()
            .map_err(|e| StoreError::Backend(format!("flush ckpt sink: {e}")))?;
    }

    let body_end = sink
        .stream_position()
        .map_err(|e| StoreError::Backend(format!("tell ckpt sink: {e}")))?;
    let compressed_len = body_end - CHECKPOINT_HEADER_LEN as u64;

    let mut header = [0u8; CHECKPOINT_HEADER_LEN];
    header[0..4].copy_from_slice(&CHECKPOINT_MAGIC);
    header[4..6].copy_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
    header[6..8].copy_from_slice(&0u16.to_le_bytes());
    header[8..16].copy_from_slice(&seq.to_le_bytes());
    header[16..24].copy_from_slice(&compressed_len.to_le_bytes());

    sink.seek(SeekFrom::Start(0))
        .map_err(|e| StoreError::Backend(format!("seek ckpt header: {e}")))?;
    sink.write_all(&header)
        .map_err(|e| StoreError::Backend(format!("write ckpt header: {e}")))?;

    sink.seek(SeekFrom::Start(0))
        .map_err(|e| StoreError::Backend(format!("seek ckpt for hash: {e}")))?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    let mut remaining = body_end;
    while remaining > 0 {
        let to_read = (remaining as usize).min(buf.len());
        sink.read_exact(&mut buf[..to_read])
            .map_err(|e| StoreError::Backend(format!("hash encoded ckpt: {e}")))?;
        hasher.update(&buf[..to_read]);
        remaining -= to_read as u64;
    }
    let digest = hasher.finalize();
    sink.write_all(digest.as_bytes())
        .map_err(|e| StoreError::Backend(format!("write ckpt trailer: {e}")))?;
    sink.flush()
        .map_err(|e| StoreError::Backend(format!("flush encoded ckpt: {e}")))?;
    Ok(())
}

/// Stream-encode a [`FinalizedSnapshot`] directly to an `ELCK` v2 file on disk
/// without buffering the full tables or compressed body in RAM.
pub fn encode_checkpoint_snapshot_to_file(
    seq: u64,
    snap: &FinalizedSnapshot,
    zstd_level: i32,
    out_path: &Path,
) -> Result<(), StoreError> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            StoreError::Backend(format!("create checkpoint dir {}: {e}", parent.display()))
        })?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(true)
        .open(out_path)
        .map_err(|e| StoreError::Backend(format!("create {}: {e}", out_path.display())))?;
    encode_checkpoint_snapshot_stream(seq, snap, zstd_level, &mut file)
}

/// Encode a [`FinalizedSnapshot`] to an in-memory `ELCK` v2 byte vector using the
/// unified streaming encoder.
pub fn encode_checkpoint_snapshot_bytes(
    seq: u64,
    snap: &FinalizedSnapshot,
    zstd_level: i32,
) -> Result<Vec<u8>, StoreError> {
    let mut cursor = Cursor::new(Vec::new());
    encode_checkpoint_snapshot_stream(seq, snap, zstd_level, &mut cursor)?;
    Ok(cursor.into_inner())
}

fn rewrite_checkpoint_seq_stream<W: Read + Write + Seek>(
    sink: &mut W,
    total_len: u64,
    new_seq: u64,
) -> Result<(), StoreError> {
    let body_end = total_len
        .checked_sub(CHECKPOINT_TRAILER_LEN as u64)
        .filter(|&end| end >= CHECKPOINT_HEADER_LEN as u64)
        .ok_or_else(|| StoreError::Backend("ckpt truncated during seq rewrite".into()))?;

    sink.seek(SeekFrom::Start(8))
        .map_err(|e| StoreError::Backend(format!("seek ckpt seq: {e}")))?;
    sink.write_all(&new_seq.to_le_bytes())
        .map_err(|e| StoreError::Backend(format!("write ckpt seq: {e}")))?;

    sink.seek(SeekFrom::Start(0))
        .map_err(|e| StoreError::Backend(format!("seek ckpt rehash: {e}")))?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    let mut remaining = body_end;
    while remaining > 0 {
        let to_read = (remaining as usize).min(buf.len());
        sink.read_exact(&mut buf[..to_read])
            .map_err(|e| StoreError::Backend(format!("rehash ckpt: {e}")))?;
        hasher.update(&buf[..to_read]);
        remaining -= to_read as u64;
    }
    let digest = hasher.finalize();
    sink.write_all(digest.as_bytes())
        .map_err(|e| StoreError::Backend(format!("rewrite ckpt trailer: {e}")))?;
    sink.flush()
        .map_err(|e| StoreError::Backend(format!("flush rewritten ckpt: {e}")))?;
    Ok(())
}

/// Update the `seq` field in an already-encoded in-memory `ELCK` checkpoint.
fn rewrite_checkpoint_bytes_seq(bytes: &mut [u8], new_seq: u64) -> Result<(), StoreError> {
    let total_len = bytes.len() as u64;
    let mut cursor = Cursor::new(bytes);
    rewrite_checkpoint_seq_stream(&mut cursor, total_len, new_seq)
}

/// Update the `seq` field in an already-encoded `ELCK` checkpoint file in place.
fn rewrite_checkpoint_file_seq(path: &Path, new_seq: u64) -> Result<(), StoreError> {
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| StoreError::Backend(format!("reopen ckpt {}: {e}", path.display())))?;
    let total_len = file
        .metadata()
        .map_err(|e| StoreError::Backend(format!("stat ckpt {}: {e}", path.display())))?
        .len();
    rewrite_checkpoint_seq_stream(&mut file, total_len, new_seq)
}

/// Compact a [`FinalizedSnapshot`] (base `DiskIndexBundle` + in-RAM delta overlays)
/// into a fresh NVMe generation (`ckpt_<seq:08x>_*.idx` + `upper.bin` + `active.meta`)
/// in a single streaming pass with zero temp sort runs.
pub fn compact_snapshot_to_disk_index(
    idx_dir: &Path,
    deployment_id: B256,
    checkpoint_seq: u64,
    snap: &FinalizedSnapshot,
) -> Result<Arc<DiskIndexBundle>, StoreError> {
    fs::create_dir_all(idx_dir)
        .map_err(|e| StoreError::Backend(format!("create idx dir {}: {e}", idx_dir.display())))?;
    let active = ActiveIndexMeta::for_generation(deployment_id, checkpoint_seq);

    let storage_path = idx_dir.join(&active.storage_file);
    let mut stor_w = SortedTableWriter::<37, 12>::create(&storage_path, DEFAULT_FENCEPOST_STRIDE)?;
    snap.for_each_storage_ptr(|(owner, depth, prefix), ptr| {
        let k = encode_storage_key(owner, depth, prefix);
        let v = encode_pack_ptr_bytes(ptr);
        stor_w.push_sorted(&k, &v)
    })?;
    let storage_disk = Arc::new(StoragePtrDisk::from_table(stor_w.finish()?));

    let imm_path = idx_dir.join(&active.immutables_file);
    let mut imm_w = SortedTableWriter::<33, 12>::create(&imm_path, DEFAULT_FENCEPOST_STRIDE)?;
    snap.for_each_immutable_ptr(|(kind, hash), ptr| {
        let k = encode_immutable_key(kind, hash);
        let v = encode_pack_ptr_bytes(ptr);
        imm_w.push_sorted(&k, &v)
    })?;
    let imm_disk = Arc::new(ImmutablePtrDisk::from_table(imm_w.finish()?));

    let accounts_path = idx_dir.join(&active.accounts_file);
    let mut acct_w = SortedTableWriter::<4, 12>::create(&accounts_path, DEFAULT_FENCEPOST_STRIDE)?;
    snap.for_each_account_ptr(|prefix, ptr| {
        acct_w.push_sorted(&prefix.to_be_bytes(), &encode_pack_ptr_bytes(ptr))
    })?;
    let accounts_disk = Arc::new(acct_w.finish()?);

    let upper_account_path = idx_dir.join(&active.upper_account_file);
    let mut ua_w =
        SortedTableWriter::<5, UPPER_VAL_LEN>::create(&upper_account_path, UPPER_FENCEPOST_STRIDE)?;
    snap.for_each_upper_account(|path, node| {
        ua_w.push_sorted(&upper_account_key(&path)?, &encode_upper_node(&node)?)
    })?;
    let upper_account_disk = Arc::new(ua_w.finish()?);

    let upper_storage_path = idx_dir.join(&active.upper_storage_file);
    let mut us_w =
        SortedTableWriter::<37, UPPER_VAL_LEN>::create(&upper_storage_path, UPPER_FENCEPOST_STRIDE)?;
    snap.for_each_upper_storage(|owner, path, node| {
        us_w.push_sorted(&upper_storage_key(owner, &path)?, &encode_upper_node(&node)?)
    })?;
    let upper_storage_disk = Arc::new(us_w.finish()?);

    let upper_path = idx_dir.join(&active.upper_file);
    save_upper_cache(&upper_path, deployment_id, checkpoint_seq, &snap.split_contracts)?;
    save_active_meta(idx_dir, &active)?;

    Ok(Arc::new(DiskIndexBundle::new(
        Some(storage_disk),
        Some(imm_disk),
        Some(accounts_disk),
        Some(upper_account_disk),
        Some(upper_storage_disk),
        deployment_id,
        checkpoint_seq,
        vec![
            storage_path,
            imm_path,
            accounts_path,
            upper_account_path,
            upper_storage_path,
            upper_path,
        ],
    )))
}

// ============================================================================
// Snapshot Helpers
// ============================================================================

struct PackStoreState {
    snapshot: Arc<FinalizedSnapshot>,
    manifest: Manifest,
    manifest_etag: Option<String>,
    /// In-memory hint advancing past previously uploaded orphan pack IDs across retries.
    next_pack_id_hint: u32,
    /// In-memory hint advancing past previously uploaded orphan manifest/checkpoint seqs across retries.
    next_seq_hint: u64,
}

impl PackStoreState {
    fn empty() -> Self {
        Self {
            snapshot: Arc::new(FinalizedSnapshot::empty_authoritative()),
            manifest: Manifest::default(),
            manifest_etag: None,
            next_pack_id_hint: 1,
            next_seq_hint: 1,
        }
    }
}

/// Apply a batch of owner-keyed upper-storage updates to `snap`, leveraging
/// [`FinalizedSnapshot::apply_upper_storage_update`]'s `Arc::make_mut` + no-op fast path.
fn apply_upper_storage_batch(
    snap: &mut FinalizedSnapshot,
    updates: impl IntoIterator<Item = ((B256, Nibbles), Option<Bytes>)>,
) {
    for ((owner, path), val) in updates {
        snap.set_upper_storage_node(owner, path, val);
    }
}

// ============================================================================
// Paced S3 Limiter (Semaphore + Optional Token Bucket)
// ============================================================================

/// Runtime telemetry from [`S3Pacer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PacerStats {
    pub total_requests: u64,
    pub in_flight: usize,
    pub peak_in_flight: usize,
}

struct TokenBucket {
    tokens: f64,
    capacity: f64,
    last_refill: Instant,
}

/// Enforces `S3Config::max_in_flight` (concurrency semaphore) and optional
/// `S3Config::max_rps` (token bucket when `> 0`) on S3 range GETs.
pub struct S3Pacer {
    max_in_flight: usize,
    max_rps: u32,
    in_flight_mu: Mutex<usize>,
    slot_available: Condvar,
    bucket: Mutex<TokenBucket>,
    total_requests: AtomicU64,
    in_flight_now: AtomicUsize,
    peak_in_flight: AtomicUsize,
}

impl S3Pacer {
    pub fn new(cfg: &S3Config) -> Self {
        let max_in_flight = cfg.max_in_flight.max(1);
        let max_rps = cfg.max_rps;
        // 100 ms burst window (at least 1 token so the first request never sleeps).
        let capacity = if max_rps == 0 {
            1.0
        } else {
            ((max_rps as f64) * 0.1).max(1.0)
        };
        Self {
            max_in_flight,
            max_rps,
            in_flight_mu: Mutex::new(0),
            slot_available: Condvar::new(),
            bucket: Mutex::new(TokenBucket {
                tokens: capacity,
                capacity,
                last_refill: Instant::now(),
            }),
            total_requests: AtomicU64::new(0),
            in_flight_now: AtomicUsize::new(0),
            peak_in_flight: AtomicUsize::new(0),
        }
    }

    /// Acquire a token (if `max_rps > 0`) and an in-flight concurrency permit.
    pub fn acquire(&self) -> PacerPermit<'_> {
        self.wait_for_token();
        let current = {
            let mut active = self.in_flight_mu.lock();
            while *active >= self.max_in_flight {
                self.slot_available.wait(&mut active);
            }
            *active += 1;
            let current = *active;
            self.in_flight_now.store(current, Ordering::Relaxed);
            current
        };

        self.total_requests.fetch_add(1, Ordering::Relaxed);
        let mut peak = self.peak_in_flight.load(Ordering::Relaxed);
        while current > peak {
            match self.peak_in_flight.compare_exchange_weak(
                peak,
                current,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => peak = actual,
            }
        }
        PacerPermit { pacer: self }
    }

    pub fn stats(&self) -> PacerStats {
        PacerStats {
            total_requests: self.total_requests.load(Ordering::Relaxed),
            in_flight: self.in_flight_now.load(Ordering::Relaxed),
            peak_in_flight: self.peak_in_flight.load(Ordering::Relaxed),
        }
    }

    fn wait_for_token(&self) {
        if self.max_rps == 0 {
            return;
        }
        let rate = self.max_rps as f64;
        // Reserve a token slot under the bucket lock so concurrent callers
        // sleep to distinct target times instead of waking in a thundering herd.
        let sleep_dur = {
            let mut tb = self.bucket.lock();
            let now = Instant::now();
            let elapsed = now.saturating_duration_since(tb.last_refill).as_secs_f64();
            if elapsed > 0.0 {
                tb.tokens = (tb.tokens + elapsed * rate).min(tb.capacity);
                tb.last_refill = now;
            }
            tb.tokens -= 1.0;
            if tb.tokens >= 0.0 {
                None
            } else {
                Some(Duration::from_secs_f64((-tb.tokens) / rate))
            }
        };
        if let Some(dur) = sleep_dur {
            std::thread::sleep(dur);
        }
    }

    fn release(&self) {
        let mut active = self.in_flight_mu.lock();
        *active = active.saturating_sub(1);
        let current = *active;
        self.in_flight_now.store(current, Ordering::Relaxed);
        self.slot_available.notify_one();
    }
}

/// RAII concurrency permit released automatically on drop (including panic unwind).
pub struct PacerPermit<'a> {
    pacer: &'a S3Pacer,
}

impl Drop for PacerPermit<'_> {
    fn drop(&mut self) {
        self.pacer.release();
    }
}

// ============================================================================
// PackStore<S>
// ============================================================================

/// Coalesced finalized epoch mutations submitted to [`PackStore::flush_epoch`].
#[derive(Debug, Clone, Default)]
pub struct EpochBatch {
    pub finalized_number: u64,
    pub finalized_hash: B256,
    pub finalized_state_root: B256,
    /// Mutated bottom subtrees (already zstd-encoded [`crate::codec::SubtreeBlob`] bytes).
    pub subtrees: Vec<(SubtreeKey, Vec<u8>)>,
    /// Deleted/emptied bottom subtrees (e.g. after contract split/merge or empty-account removal).
    pub deleted_subtrees: Vec<SubtreeKey>,
    /// New write-once immutable blobs (raw bytecode, RLP header, or raw RLP BAL).
    pub immutables: Vec<(ImmutableKind, B256, Bytes)>,
    /// Contract metadata upserts (`Some`) or removals (`None`).
    pub contract_meta_updates: Vec<(B256, Option<ContractMeta>)>,
    /// Optional upper account trie updates persisted in checkpoints.
    pub upper_account_updates: Vec<(Nibbles, Option<Bytes>)>,
    /// Optional upper storage trie updates persisted in checkpoints.
    pub upper_storage_updates: Vec<((B256, Nibbles), Option<Bytes>)>,
}

/// Summary of work performed during [`PackStore::flush_epoch`].
#[derive(Clone)]
pub struct EpochFlushReport {
    pub manifest_seq: u64,
    pub mutable_pack_id: Option<u32>,
    pub immutable_pack_id: Option<u32>,
    pub checkpoint_seq: Option<u64>,
    pub gc_rewritten_packs: Vec<u32>,
    pub gc_relocated_entries: usize,
    /// `(key, old_ptr, new_ptr)` for every subtree relocated by generational GC
    /// during this epoch, enabling local Tier 1 NVMe re-keying with zero S3 GETs.
    pub gc_relocated: Vec<(SubtreeKey, PackPtr, PackPtr)>,
    pub gc_deleted_packs: Vec<u32>,
    /// Newly committed immutable [`FinalizedSnapshot`] after this epoch.
    pub snapshot: Arc<FinalizedSnapshot>,
}

impl PartialEq for EpochFlushReport {
    fn eq(&self, other: &Self) -> bool {
        self.manifest_seq == other.manifest_seq
            && self.mutable_pack_id == other.mutable_pack_id
            && self.immutable_pack_id == other.immutable_pack_id
            && self.checkpoint_seq == other.checkpoint_seq
            && self.gc_rewritten_packs == other.gc_rewritten_packs
            && self.gc_relocated_entries == other.gc_relocated_entries
            && self.gc_relocated == other.gc_relocated
            && self.gc_deleted_packs == other.gc_deleted_packs
            && (Arc::ptr_eq(&self.snapshot, &other.snapshot)
                || (self.snapshot.manifest_seq == other.snapshot.manifest_seq
                    && self.snapshot.finalized_hash == other.snapshot.finalized_hash
                    && self.snapshot.finalized_state_root == other.snapshot.finalized_state_root))
    }
}

impl Eq for EpochFlushReport {}

impl std::fmt::Debug for EpochFlushReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EpochFlushReport")
            .field("manifest_seq", &self.manifest_seq)
            .field("mutable_pack_id", &self.mutable_pack_id)
            .field("immutable_pack_id", &self.immutable_pack_id)
            .field("checkpoint_seq", &self.checkpoint_seq)
            .field("gc_rewritten_packs", &self.gc_rewritten_packs)
            .field("gc_relocated_entries", &self.gc_relocated_entries)
            .field("gc_relocated_len", &self.gc_relocated.len())
            .field("gc_deleted_packs", &self.gc_deleted_packs)
            .field("snapshot_seq", &self.snapshot.manifest_seq)
            .finish()
    }
}

/// Default wall-clock grace window (seconds) before physically deleting retired
/// packs in production (`idx_dir.is_some()`), protecting concurrent `ReadView`s
/// and read replicas during fast catch-up.
pub const DEFAULT_GC_DELETE_GRACE_SECS: u64 = 600;

/// Direct-offset S3 pack store holding finalized state and RAM/NVMe pointer tables.
pub struct PackStore<S: ObjectStore> {
    store: Arc<S>,
    config: OriginConfig,
    pacer: S3Pacer,
    idx_dir: Option<PathBuf>,
    gc_grace_secs: u64,
    state: RwLock<PackStoreState>,
    write_lock: Mutex<()>,
}

impl<S: ObjectStore> PackStore<S> {
    /// Create a fresh empty pack store using the lazy-paged COW account table.
    pub fn new(store: Arc<S>, config: OriginConfig) -> Self {
        Self::new_inner(store, config, None)
    }

    /// Alias of [`PackStore::new`] retained for test readability.
    pub fn new_sparse(store: Arc<S>, config: OriginConfig) -> Self {
        Self::new(store, config)
    }

    /// Create a fresh empty pack store with an optional NVMe disk-index directory for
    /// streaming checkpoint compaction.
    pub fn new_with_index_dir(
        store: Arc<S>,
        config: OriginConfig,
        idx_dir: Option<&Path>,
    ) -> Self {
        Self::new_inner(store, config, idx_dir.map(Path::to_path_buf))
    }

    /// Override the wall-clock GC deletion grace window (seconds).
    pub fn with_gc_grace_secs(mut self, secs: u64) -> Self {
        self.gc_grace_secs = secs;
        self
    }

    fn new_inner(
        store: Arc<S>,
        config: OriginConfig,
        idx_dir: Option<PathBuf>,
    ) -> Self {
        let pacer = S3Pacer::new(&config.s3);
        let gc_grace_secs = if idx_dir.is_some() { DEFAULT_GC_DELETE_GRACE_SECS } else { 0 };
        Self {
            store,
            config,
            pacer,
            idx_dir,
            gc_grace_secs,
            state: RwLock::new(PackStoreState::empty()),
            write_lock: Mutex::new(()),
        }
    }

    /// Recover full finalized state from S3:
    /// `manifest.json` → latest `checkpoints/<seq>.ckpt` → replay footers of `packs_since_checkpoint`.
    pub fn recover(store: Arc<S>, config: OriginConfig) -> Result<Self, StoreError> {
        Self::recover_with_index_dir(store, config, None)
    }

    /// Alias of [`PackStore::recover`] retained for test readability.
    pub fn recover_sparse(store: Arc<S>, config: OriginConfig) -> Result<Self, StoreError> {
        Self::recover(store, config)
    }

    /// Recover finalized state from S3 with optional low-RAM NVMe disk-backed pointer tables
    /// in `idx_dir`.
    pub fn recover_with_index_dir(
        store: Arc<S>,
        config: OriginConfig,
        idx_dir: Option<&Path>,
    ) -> Result<Self, StoreError> {
        let manifest_obj = store.get_object(MANIFEST_KEY)?;
        let manifest: Manifest = serde_json::from_slice(&manifest_obj.bytes)
            .map_err(|e| StoreError::Backend(format!("parse {MANIFEST_KEY}: {e}")))?;

        let mut snap = FinalizedSnapshot::empty_authoritative();

        if let Some(ckpt_seq) = manifest.latest_checkpoint_seq {
            if let Some(dir) = idx_dir {
                fs::create_dir_all(dir).map_err(|e| {
                    StoreError::Backend(format!("create idx dir {}: {e}", dir.display()))
                })?;

                let mut warm_loaded = false;
                if let Some(meta) = load_active_meta(dir) {
                    if meta.deployment_id == manifest.deployment_id
                        && meta.checkpoint_seq == ckpt_seq
                    {
                        match (
                            DiskIndexBundle::open_from_meta(dir, &meta),
                            load_upper_cache(
                                &dir.join(&meta.upper_file),
                                manifest.deployment_id,
                                ckpt_seq,
                            ),
                        ) {
                            (Ok(bundle), Ok(split_contracts)) => {
                                tracing::info!(
                                    deployment_id = %manifest.deployment_id,
                                    checkpoint_seq = ckpt_seq,
                                    storage_ptrs = bundle.storage.as_ref().map_or(0, |t| t.record_count()),
                                    split_contracts = split_contracts.len(),
                                    immutables = bundle.immutables.as_ref().map_or(0, |t| t.record_count()),
                                    "loaded existing NVMe disk index (warm restart)"
                                );
                                cleanup_unreferenced_files(dir, Some(&meta));
                                snap.split_contracts = split_contracts;
                                snap.install_disk_index(Arc::new(bundle));
                                warm_loaded = true;
                            }
                            (bundle_res, upper_res) => {
                                tracing::warn!(
                                    bundle_err = ?bundle_res.err(),
                                    upper_err = ?upper_res.err(),
                                    "existing NVMe disk index corrupt or incomplete; rebuilding from S3 checkpoint"
                                );
                            }
                        }
                    } else {
                        tracing::info!(
                            disk_deployment_id = %meta.deployment_id,
                            manifest_deployment_id = %manifest.deployment_id,
                            disk_ckpt_seq = meta.checkpoint_seq,
                            manifest_ckpt_seq = ckpt_seq,
                            "NVMe disk index stamp mismatch; rebuilding from S3 checkpoint"
                        );
                    }
                }

                if !warm_loaded {
                    let _ = fs::remove_file(dir.join(crate::disk_index::ACTIVE_META_FILENAME));
                    cleanup_unreferenced_files(dir, None);

                    let tmp_ckpt = TempFileGuard::new(next_ckpt_temp_path(dir, "dl"));
                    let ckpt_key = checkpoint_key(ckpt_seq);
                    tracing::info!(
                        key = %ckpt_key,
                        dest = %tmp_ckpt.path().display(),
                        "streaming checkpoint from S3 to NVMe disk index..."
                    );
                    store.get_object_to_file(&ckpt_key, tmp_ckpt.path())?;
                    let (decoded_snap, _active) = decode_checkpoint_file_to_disk_index(
                        tmp_ckpt.path(),
                        ckpt_seq,
                        manifest.deployment_id,
                        dir,
                        DEFAULT_SORTER_MEM_BYTES,
                    )?;
                    drop(tmp_ckpt);
                    snap = decoded_snap;
                }
            } else {
                let ckpt_obj = store.get_object(&checkpoint_key(ckpt_seq))?;
                snap = decode_checkpoint_snapshot_bytes(&ckpt_obj.bytes, ckpt_seq)?;
            }
        } else if let Some(dir) = idx_dir {
            let _ = fs::create_dir_all(dir);
            let _ = fs::remove_file(dir.join(crate::disk_index::ACTIVE_META_FILENAME));
            cleanup_unreferenced_files(dir, None);
        }

        for &pack_id in &manifest.packs_since_checkpoint {
            let (_header, footer, _trailer) = read_pack_footer_remote(&*store, pack_id)?;
            for entry in footer.entries {
                let ptr = if entry.is_tombstone() {
                    PackPtr::EMPTY
                } else {
                    PackPtr { pack_id, offset: entry.offset, len: entry.len }
                };
                match entry.key {
                    PackEntryKey::Subtree(sk) => {
                        snap.set_subtree_ptr(sk, ptr);
                    }
                    PackEntryKey::Immutable { kind, hash } => {
                        snap.set_immutable_ptr(kind, hash, ptr);
                    }
                }
            }
            for (owner, meta) in footer.contract_meta_updates {
                snap.apply_contract_meta(owner, meta);
            }
            for (path, val) in footer.upper_account_updates {
                snap.set_upper_account_node(path, val);
            }
            apply_upper_storage_batch(&mut snap, footer.upper_storage_updates);
        }

        snap.manifest_seq = manifest.seq;
        snap.finalized_number = manifest.finalized_number;
        snap.finalized_hash = manifest.finalized_hash;
        snap.finalized_state_root = manifest.finalized_state_root;
        snap.authoritative_ptrs = true;

        let pacer = S3Pacer::new(&config.s3);
        let gc_grace_secs = if idx_dir.is_some() { DEFAULT_GC_DELETE_GRACE_SECS } else { 0 };
        let next_pack_id_hint = manifest.next_pack_id.max(1);
        let next_seq_hint = manifest.seq.saturating_add(1);
        Ok(Self {
            store,
            config,
            pacer,
            idx_dir: idx_dir.map(Path::to_path_buf),
            gc_grace_secs,
            state: RwLock::new(PackStoreState {
                snapshot: Arc::new(snap),
                manifest,
                manifest_etag: Some(manifest_obj.etag),
                next_pack_id_hint,
                next_seq_hint,
            }),
            write_lock: Mutex::new(()),
        })
    }

    pub fn store(&self) -> &Arc<S> {
        &self.store
    }

    pub fn config(&self) -> &OriginConfig {
        &self.config
    }

    /// O(1) immutable handle to the latest committed [`FinalizedSnapshot`].
    pub fn snapshot(&self) -> Arc<FinalizedSnapshot> {
        Arc::clone(&self.state.read().snapshot)
    }

    /// Deterministic deployment stamp persisted in `manifest.json`.
    pub fn deployment_id(&self) -> B256 {
        self.state.read().manifest.deployment_id
    }

    pub fn manifest(&self) -> Manifest {
        self.state.read().manifest.clone()
    }

    pub fn manifest_etag(&self) -> Option<String> {
        self.state.read().manifest_etag.clone()
    }

    pub fn pacer_stats(&self) -> PacerStats {
        self.pacer.stats()
    }

    pub fn subtree_ptr(&self, key: &SubtreeKey) -> PackPtr {
        self.state.read().snapshot.subtree_ptr(key)
    }

    pub fn immutable_ptr(&self, kind: ImmutableKind, hash: &B256) -> PackPtr {
        self.state.read().snapshot.immutable_ptr(kind, hash)
    }

    pub fn contract_meta(&self, owner: &B256) -> Option<ContractMeta> {
        self.state.read().snapshot.contract_meta(owner)
    }

    pub fn upper_account_snapshot(&self) -> HashMap<Nibbles, Bytes> {
        let mut out = HashMap::new();
        self.snapshot()
            .for_each_upper_account(|path, node| {
                out.insert(path, node);
                Ok(())
            })
            .expect("read upper account trie");
        out
    }

    pub fn upper_storage_snapshot(&self) -> HashMap<(B256, Nibbles), Bytes> {
        let mut out = HashMap::new();
        self.snapshot()
            .for_each_upper_storage(|owner, path, node| {
                out.insert((owner, path), node);
                Ok(())
            })
            .expect("read upper storage tries");
        out
    }

    pub fn storage_ptrs_for_contract(&self, owner: &B256) -> Vec<(SubtreeKey, PackPtr)> {
        self.snapshot().storage_ptrs_for_owner(owner)
    }

    /// Return all live storage subtree pointers for `owner` matching `depth`.
    pub fn storage_ptrs_for_contract_at_depth(
        &self,
        owner: &B256,
        target_depth: PackDepth,
    ) -> Vec<(SubtreeKey, PackPtr)> {
        self.snapshot().storage_ptrs_for_owner_at_depth(owner, target_depth)
    }

    /// Fetch raw compressed pack bytes directly by immutable [`PackPtr`] using strictly 1.0
    /// paced `ObjectStore::get_range`.
    pub fn get_range_by_ptr(&self, ptr: PackPtr) -> Result<Vec<u8>, StoreError> {
        if ptr.is_empty() {
            return Err(StoreError::Backend("cannot read range for empty PackPtr".into()));
        }
        self.get_range_checked(ptr)
    }

    /// Fetch and decompress an immutable finalized blob directly by [`PackPtr`] using strictly
    /// 1.0 paced `ObjectStore::get_range`.
    pub fn get_immutable_by_ptr(
        &self,
        kind: ImmutableKind,
        hash: &B256,
        ptr: PackPtr,
    ) -> Result<Bytes, StoreError> {
        if ptr.is_empty() {
            return Err(StoreError::Backend(format!(
                "cannot read immutable {kind:?} {hash:#x} for empty PackPtr"
            )));
        }
        let compressed = self.get_range_checked(ptr)?;
        let raw = crate::trie_util::decode_zstd_bounded(
            &compressed,
            64 * 1024 * 1024,
            &format!("immutable {kind:?} {hash:#x}"),
        )
        .map_err(StoreError::Backend)?;
        Ok(Bytes::from(raw))
    }

    /// Fetch a finalized zstd-encoded subtree blob along with the exact authoritative
    /// [`PackPtr`] it was read from (enabling coherence-checked Tier 1 cache fills).
    pub fn get_subtree_zstd_with_ptr(
        &self,
        key: &SubtreeKey,
    ) -> Result<Option<(PackPtr, Vec<u8>)>, StoreError> {
        let ptr = self.subtree_ptr(key);
        if ptr.is_empty() {
            return Ok(None);
        }
        let bytes = self.get_range_checked(ptr)?;
        Ok(Some((ptr, bytes)))
    }

    /// Fetch a finalized zstd-encoded subtree blob with strictly 1.0 paced `ObjectStore::get_range`.
    pub fn get_subtree_zstd(&self, key: &SubtreeKey) -> Result<Option<Vec<u8>>, StoreError> {
        Ok(self.get_subtree_zstd_with_ptr(key)?.map(|(_, b)| b))
    }

    /// Fetch an immutable finalized blob (bytecode, header, or BAL) with strictly 1.0 paced
    /// `ObjectStore::get_range`, decompressing the zstd payload.
    pub fn get_immutable(
        &self,
        kind: ImmutableKind,
        hash: &B256,
    ) -> Result<Option<Bytes>, StoreError> {
        let ptr = self.immutable_ptr(kind, hash);
        if ptr.is_empty() {
            return Ok(None);
        }
        Ok(Some(self.get_immutable_by_ptr(kind, hash, ptr)?))
    }

    /// Upload a staged immutable pack file with `If-None-Match: *` without modifying
    /// `manifest.json` (used by streaming `bootstrap.rs` export before [`Self::commit_bootstrap`]).
    pub fn upload_staged_pack(&self, pack_id: u32, pack_bytes: Vec<u8>) -> Result<(), StoreError> {
        if pack_id == 0 {
            return Err(StoreError::Backend(
                "pack_id 0 is reserved for PackPtr::EMPTY".into(),
            ));
        }
        self.store.put_conditional(&pack_key(pack_id), pack_bytes, None)?;
        Ok(())
    }

    /// Atomically finalize a streaming bootstrap export: writes `checkpoints/<seq:08x>.ckpt`,
    /// `manifests/<seq:08x>.json`, and CAS-commits `manifest.json` once at the end.
    pub fn commit_bootstrap(
        &self,
        mut manifest: Manifest,
        mut snapshot: FinalizedSnapshot,
    ) -> Result<Arc<FinalizedSnapshot>, StoreError> {
        let _writer_guard = self.write_lock.lock();

        {
            let st = self.state.read();
            if st.manifest.seq != 0 || st.manifest_etag.is_some() {
                return Err(StoreError::PreconditionFailed(format!(
                    "commit_bootstrap requires an empty PackStore (already at seq {})",
                    st.manifest.seq
                )));
            }
        }

        let seq = if manifest.seq == 0 { 1 } else { manifest.seq };
        manifest.seq = seq;
        manifest.latest_checkpoint_seq = Some(seq);
        manifest.packs_since_checkpoint.clear();
        let min_next_pack_id = manifest
            .active_packs
            .iter()
            .map(|m| m.pack_id)
            .max()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or_else(|| StoreError::Backend("pack_id u32 overflow in commit_bootstrap".into()))?;
        if manifest.next_pack_id < min_next_pack_id {
            manifest.next_pack_id = min_next_pack_id;
        }
        if manifest.deployment_id.is_zero() {
            manifest.deployment_id = generate_deployment_id();
        }

        snapshot.manifest_seq = seq;
        snapshot.finalized_number = manifest.finalized_number;
        snapshot.finalized_hash = manifest.finalized_hash;
        snapshot.finalized_state_root = manifest.finalized_state_root;
        snapshot.authoritative_ptrs = true;

        let tmp_dir = self
            .idx_dir
            .clone()
            .unwrap_or_else(std::env::temp_dir);
        let guard = TempFileGuard::new(next_ckpt_temp_path(&tmp_dir, "boot"));
        encode_checkpoint_snapshot_to_file(seq, &snapshot, self.config.packs.zstd_level, guard.path())?;
        self.store
            .put_conditional_from_file(&checkpoint_key(seq), guard.path(), None)?;
        drop(guard);

        let manifest_json = serde_json::to_vec_pretty(&manifest)
            .map_err(|e| StoreError::Backend(format!("serialize bootstrap manifest: {e}")))?;
        self.store
            .put_conditional(&versioned_manifest_key(seq), manifest_json.clone(), None)?;

        let new_etag = self.commit_manifest_cas(&manifest_json, None)?;

        let committed_snap = Arc::new(snapshot);
        {
            let mut st = self.state.write();
            st.snapshot = Arc::clone(&committed_snap);
            st.next_pack_id_hint = manifest.next_pack_id.max(1);
            st.next_seq_hint = manifest.seq.saturating_add(1);
            st.manifest = manifest;
            st.manifest_etag = Some(new_etag);
        }
        Ok(committed_snap)
    }

    fn get_range_checked(&self, ptr: PackPtr) -> Result<Vec<u8>, StoreError> {
        let key = pack_key(ptr.pack_id);
        let _permit = self.pacer.acquire();
        let bytes = match self.store.get_range(&key, ptr.offset as u64, ptr.len as u64) {
            Ok(b) => b,
            // A missing pack for a known PackPtr is a backend/integrity fault, never a 404.
            Err(StoreError::NotFound(m)) => {
                return Err(StoreError::Backend(format!(
                    "referenced pack missing in store ({key}): {m}"
                )));
            }
            Err(e) => return Err(e),
        };
        if bytes.len() != ptr.len as usize {
            return Err(StoreError::Backend(format!(
                "short range read from {key} at {}: expected {} B, got {} B",
                ptr.offset,
                ptr.len,
                bytes.len()
            )));
        }
        Ok(bytes)
    }

    /// Flush one finalized epoch to S3:
    /// 1. Coalesce mutations and update live-byte accounting on superseded pointers.
    /// 2. Identify and rewrite GC-eligible mutable packs not in `packs_since_checkpoint`
    ///    (`live_bytes == 0` or `live_ratio < gc_live_ratio` with `total_bytes >= gc_min_pack_mib`).
    /// 3. Upload at most 1 mutable pack and (if new immutables exist) 1 immutable pack.
    /// 4. Write a zstd checkpoint every `checkpoint_every_epochs`.
    /// 5. Write `manifests/<seq:08x>.json` and CAS-commit `manifest.json` via `put_conditional`.
    ///    On `StoreError::PreconditionFailed` (split-brain fence) or any failure before commit,
    ///    in-memory state is untouched and no packs are deleted.
    /// 6. Physically delete retired packs whose `gc_delete_delay_epochs` and wall-clock grace
    ///    window have elapsed.
    pub fn flush_epoch(&self, batch: EpochBatch) -> Result<EpochFlushReport, StoreError> {
        self.flush_epoch_ref(&batch)
    }

    /// Borrowed variant of [`Self::flush_epoch`] that avoids cloning `batch.subtrees`.
    pub fn flush_epoch_ref(&self, batch: &EpochBatch) -> Result<EpochFlushReport, StoreError> {
        let _writer_guard = self.write_lock.lock();

        // Validate & deduplicate batch entries; reject overlapping write + delete for the same key.
        let deleted_set: HashSet<SubtreeKey> = batch.deleted_subtrees.iter().copied().collect();
        let mut subtree_writes: Vec<(SubtreeKey, &[u8])> = Vec::new();
        {
            let mut dedup: HashMap<SubtreeKey, &[u8]> = HashMap::new();
            for (k, v) in &batch.subtrees {
                validate_subtree_key(k)?;
                if deleted_set.contains(k) {
                    return Err(StoreError::Backend(format!(
                        "EpochBatch contains overlapping write and delete for subtree {k:?}"
                    )));
                }
                dedup.insert(*k, v.as_slice());
            }
            for k in &deleted_set {
                validate_subtree_key(k)?;
            }
            subtree_writes.extend(dedup);
        }
        subtree_writes.sort_by_key(|(k, _)| subtree_sort_key(k));

        let mut deleted_keys: Vec<SubtreeKey> = deleted_set.into_iter().collect();
        deleted_keys.sort_by_key(subtree_sort_key);

        let mut meta_updates_map: HashMap<B256, Option<ContractMeta>> = HashMap::new();
        for &(owner, meta) in &batch.contract_meta_updates {
            meta_updates_map.insert(owner, meta);
        }
        let mut upper_acct_map: HashMap<Nibbles, Option<Bytes>> = HashMap::new();
        for (path, val) in &batch.upper_account_updates {
            upper_acct_map.insert(*path, val.clone());
        }
        let mut upper_stor_map: HashMap<(B256, Nibbles), Option<Bytes>> = HashMap::new();
        for (key, val) in &batch.upper_storage_updates {
            upper_stor_map.insert(*key, val.clone());
        }

        // Snapshot committed state in O(1) without holding the lock during S3 IO.
        let (prev_snapshot, prev_manifest, prev_etag, prev_pack_id_hint, prev_seq_hint) = {
            let st = self.state.read();
            (
                Arc::clone(&st.snapshot),
                st.manifest.clone(),
                st.manifest_etag.clone(),
                st.next_pack_id_hint,
                st.next_seq_hint,
            )
        };

        // Reject non-monotonic finalized block numbers after the initial commit.
        if prev_manifest.seq > 0
            && batch.finalized_number < prev_manifest.finalized_number
            && batch.finalized_hash != prev_manifest.finalized_hash
        {
            return Err(StoreError::Backend(format!(
                "non-monotonic finalized_number: batch {} < manifest {} (seq {})",
                batch.finalized_number, prev_manifest.finalized_number, prev_manifest.seq
            )));
        }

        let mut staged_packs = prev_manifest.active_packs.clone();
        let mut staged_packs_since_ckpt = prev_manifest.packs_since_checkpoint.clone();
        let psc_set: HashSet<u32> = staged_packs_since_ckpt.iter().copied().collect();
        let pack_pos: HashMap<u32, usize> = staged_packs
            .iter()
            .enumerate()
            .map(|(i, m)| (m.pack_id, i))
            .collect();

        let mut mutated_keys: HashSet<SubtreeKey> = HashSet::new();
        for (k, _) in &subtree_writes {
            mutated_keys.insert(*k);
            let old_ptr = prev_snapshot.subtree_ptr(k);
            dec_live_bytes(&mut staged_packs, &pack_pos, old_ptr);
        }

        let mut effective_deletes = Vec::new();
        for &k in &deleted_keys {
            let old_ptr = prev_snapshot.subtree_ptr(&k);
            if !old_ptr.is_empty() {
                mutated_keys.insert(k);
                dec_live_bytes(&mut staged_packs, &pack_pos, old_ptr);
                effective_deletes.push(k);
            }
        }

        // Filter immutable blobs: write-once, skip anything already present or duplicated.
        let mut seen_imm: HashSet<(ImmutableKind, B256)> = HashSet::new();
        let mut new_immutables: Vec<(ImmutableKind, B256, &Bytes)> = Vec::new();
        for (kind, hash, bytes) in &batch.immutables {
            if !prev_snapshot.immutable_ptr(*kind, hash).is_empty() {
                continue;
            }
            if seen_imm.insert((*kind, *hash)) {
                new_immutables.push((*kind, *hash, bytes));
            }
        }

        // Identify GC-eligible mutable packs after accounting for this epoch's overwrites.
        // Skip any pack still in `packs_since_checkpoint` so its tombstones, contract metadata,
        // and upper-trie updates are already durable in the latest checkpoint.
        // Always reclaim completely dead packs (`live_bytes == 0`, including `total_bytes == 0`
        // metadata/tombstone-only packs once checkpointed), and prioritize live candidates by
        // lowest `live_ratio` first under the per-epoch relocation cap.
        const MAX_GC_RELOCATE_BYTES: u64 = 512 * 1024 * 1024;
        let min_pack_bytes = self.config.packs.gc_min_pack_mib.saturating_mul(1024 * 1024);
        let mut gc_candidates: Vec<(u32, u64)> = Vec::new();
        let mut live_candidates: Vec<(f64, u32, u64)> = Vec::new();
        for m in &staged_packs {
            if m.kind != PackKind::Mutable
                || m.retired_at_epoch.is_some()
                || psc_set.contains(&m.pack_id)
            {
                continue;
            }
            if m.live_bytes == 0 {
                gc_candidates.push((m.pack_id, 0));
            } else if m.total_bytes >= min_pack_bytes
                && (m.live_bytes as f64)
                    < (m.total_bytes as f64) * self.config.packs.gc_live_ratio
            {
                live_candidates.push((m.live_ratio(), m.pack_id, m.live_bytes));
            }
        }
        live_candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut relocated_budget_used: u64 = 0;
        for (_, pack_id, live_bytes) in live_candidates {
            if relocated_budget_used.saturating_add(live_bytes) <= MAX_GC_RELOCATE_BYTES {
                relocated_budget_used = relocated_budget_used.saturating_add(live_bytes);
                gc_candidates.push((pack_id, live_bytes));
            }
        }

        let logical_next_seq = prev_manifest.seq + 1;
        let start_seq = logical_next_seq.max(prev_seq_hint);
        let mut next_pack_id = prev_manifest.next_pack_id.max(prev_pack_id_hint).max(1);
        let now_unix = now_unix_secs();

        // O(1) COW snapshot clone for staging this epoch's committed state.
        let mut next_snap = (*prev_snapshot).clone();

        // The new mutable pack is built in a temp file, so neither it nor the packs being
        // collected have to fit in RAM. Stale `tmp_` files are removed at startup.
        let tmp_dir = self.idx_dir.clone().unwrap_or_else(std::env::temp_dir);
        let mutable_tmp = TempFileGuard::new(next_ckpt_temp_path(&tmp_dir, "pack"));
        let mut builder = PackBuilder::create(
            mutable_tmp.path(),
            PackKind::Mutable,
            batch.finalized_number,
            self.config.packs.zstd_level,
        )?;
        // `(key, old pointer if relocated by GC, offset, len)` of every blob in the new pack.
        let mut written_ptrs: Vec<(SubtreeKey, Option<PackPtr>, u32, u32)> =
            Vec::with_capacity(subtree_writes.len());
        for (sk, blob) in subtree_writes {
            let (offset, len) = builder.push_blob(PackEntryKey::Subtree(sk), blob)?;
            written_ptrs.push((sk, None, offset, len));
        }

        // Step 1: Generational GC — download each live candidate pack to disk and copy its
        // surviving entries into the new pack.
        let mut gc_rewritten_packs: Vec<u32> = Vec::new();
        let mut gc_relocated_entries: usize = 0;
        let mut buf = Vec::new();

        for (gc_pack_id, gc_live_bytes) in gc_candidates {
            if gc_live_bytes > 0 {
                let gc_tmp = TempFileGuard::new(next_ckpt_temp_path(&tmp_dir, "gc"));
                self.store.get_object_to_file(&pack_key(gc_pack_id), gc_tmp.path())?;
                let file = File::open(gc_tmp.path())
                    .map_err(|e| StoreError::Backend(format!("open GC pack {gc_pack_id}: {e}")))?;
                let (header, footer) = read_pack_footer_file(&file)?;
                if header.kind != PackKind::Mutable {
                    return Err(StoreError::Backend(format!(
                        "GC candidate pack {gc_pack_id} is not mutable"
                    )));
                }
                for entry in &footer.entries {
                    if let PackEntryKey::Subtree(sk) = entry.key {
                        if mutated_keys.contains(&sk) || entry.is_tombstone() {
                            continue;
                        }
                        let cur = prev_snapshot.subtree_ptr(&sk);
                        if cur.pack_id == gc_pack_id
                            && cur.offset == entry.offset
                            && cur.len == entry.len
                        {
                            buf.resize(entry.len as usize, 0);
                            read_exact_at_file(&file, &mut buf, entry.offset as u64).map_err(
                                |e| StoreError::Backend(format!("read GC pack {gc_pack_id}: {e}")),
                            )?;
                            let (offset, len) =
                                builder.push_blob(PackEntryKey::Subtree(sk), &buf)?;
                            written_ptrs.push((sk, Some(cur), offset, len));
                            gc_relocated_entries += 1;
                        }
                    }
                }
            }

            if let Some(&idx) = pack_pos.get(&gc_pack_id) {
                staged_packs[idx].retired_at_epoch = Some(start_seq);
                staged_packs[idx].retired_at_unix = now_unix;
                staged_packs[idx].live_bytes = 0;
            }
            gc_rewritten_packs.push(gc_pack_id);
        }

        // Apply metadata & upper-trie updates to the staged COW snapshot.
        for (&owner, &meta) in &meta_updates_map {
            next_snap.apply_contract_meta(owner, meta);
        }
        for (path, val) in &upper_acct_map {
            next_snap.set_upper_account_node(*path, val.clone());
        }
        apply_upper_storage_batch(
            &mut next_snap,
            upper_stor_map.iter().map(|(&k, v)| (k, v.clone())),
        );

        // Step 2: Finish & upload the mutable pack (if non-empty) using If-None-Match: *
        // so a fenced/zombie writer can NEVER overwrite a live writer's committed pack.
        let mut mutable_pack_id: Option<u32> = None;
        let mut gc_relocated: Vec<(SubtreeKey, PackPtr, PackPtr)> = Vec::new();
        if !written_ptrs.is_empty()
            || !effective_deletes.is_empty()
            || !meta_updates_map.is_empty()
            || !upper_acct_map.is_empty()
            || !upper_stor_map.is_empty()
        {
            for sk in effective_deletes {
                builder.push_tombstone(PackEntryKey::Subtree(sk))?;
                next_snap.set_subtree_ptr(sk, PackPtr::EMPTY);
            }
            let mut sorted_meta: Vec<_> = meta_updates_map.into_iter().collect();
            sorted_meta.sort_by_key(|(o, _)| *o);
            for (owner, meta) in sorted_meta {
                builder.push_contract_meta(owner, meta)?;
            }
            let mut sorted_ua: Vec<_> = upper_acct_map.into_iter().collect();
            sorted_ua.sort_by(|(a, _), (b, _)| a.cmp(b));
            for (path, val) in sorted_ua {
                builder.push_upper_account(path, val)?;
            }
            let mut sorted_us: Vec<_> = upper_stor_map.into_iter().collect();
            sorted_us.sort_by(|(a, _), (b, _)| a.cmp(b));
            for (key, val) in sorted_us {
                builder.push_upper_storage(key, val)?;
            }

            let (_, payload_bytes, _entries) = builder.finish()?;
            let pid =
                self.put_pack_unique(&mut next_pack_id, mutable_tmp.path(), prev_etag.as_deref())?;
            for (sk, old_ptr_opt, offset, len) in written_ptrs {
                let new_ptr = PackPtr { pack_id: pid, offset, len };
                next_snap.set_subtree_ptr(sk, new_ptr);
                if let Some(old_ptr) = old_ptr_opt {
                    gc_relocated.push((sk, old_ptr, new_ptr));
                }
            }

            staged_packs.push(PackMeta {
                pack_id: pid,
                total_bytes: payload_bytes,
                live_bytes: payload_bytes,
                kind: PackKind::Mutable,
                retired_at_epoch: None,
                retired_at_unix: 0,
            });
            staged_packs_since_ckpt.push(pid);
            mutable_pack_id = Some(pid);
        }
        drop(mutable_tmp); // free the disk before the checkpoint writes its own temp file

        // Step 3: Build & upload immutable pack (if new immutables exist) using If-None-Match: *.
        let mut immutable_pack_id: Option<u32> = None;
        if !new_immutables.is_empty() {
            let immutable_tmp = TempFileGuard::new(next_ckpt_temp_path(&tmp_dir, "pack"));
            let mut builder = PackBuilder::create(
                immutable_tmp.path(),
                PackKind::Immutable,
                batch.finalized_number,
                self.config.packs.zstd_level,
            )?;
            let mut written_imm: Vec<((ImmutableKind, B256), u32, u32)> = Vec::new();
            for (kind, hash, raw) in new_immutables {
                let compressed = zstd::stream::encode_all(
                    Cursor::new(raw.as_ref()),
                    self.config.packs.zstd_level,
                )
                .map_err(|e| StoreError::Backend(format!("zstd encode immutable: {e}")))?;
                let (offset, len) =
                    builder.push_blob(PackEntryKey::Immutable { kind, hash }, &compressed)?;
                written_imm.push(((kind, hash), offset, len));
            }

            let (_, payload_bytes, _entries) = builder.finish()?;
            let pid = self.put_pack_unique(
                &mut next_pack_id,
                immutable_tmp.path(),
                prev_etag.as_deref(),
            )?;
            for ((kind, hash), offset, len) in written_imm {
                next_snap.set_immutable_ptr(kind, hash, PackPtr { pack_id: pid, offset, len });
            }

            staged_packs.push(PackMeta {
                pack_id: pid,
                total_bytes: payload_bytes,
                live_bytes: payload_bytes,
                kind: PackKind::Immutable,
                retired_at_epoch: None,
                retired_at_unix: 0,
            });
            staged_packs_since_ckpt.push(pid);
            immutable_pack_id = Some(pid);
        }

        // Step 4: Identify retired packs whose epoch delay AND wall-clock grace have elapsed.
        let psc_after: HashSet<u32> = staged_packs_since_ckpt.iter().copied().collect();
        let delay = self.config.packs.gc_delete_delay_epochs.max(1);
        let mut packs_to_delete: Vec<u32> = Vec::new();
        staged_packs.retain(|m| {
            if let Some(retired_at) = m.retired_at_epoch {
                let epoch_ok = logical_next_seq.saturating_sub(retired_at) >= delay;
                let grace_ok = self.gc_grace_secs == 0
                    || m.retired_at_unix == 0
                    || now_unix.saturating_sub(m.retired_at_unix) >= self.gc_grace_secs;
                if epoch_ok && grace_ok && !psc_after.contains(&m.pack_id) {
                    packs_to_delete.push(m.pack_id);
                    return false;
                }
            }
            true
        });

        // Step 5 & 6: Periodic zstd checkpoint + immutable versioned manifest (both If-None-Match: *).
        let ckpt_every = self.config.packs.checkpoint_every_epochs;
        let epochs_since_ckpt = prev_manifest
            .latest_checkpoint_seq
            .map_or(logical_next_seq, |c| logical_next_seq.saturating_sub(c));
        let should_checkpoint = ckpt_every > 0 && epochs_since_ckpt >= ckpt_every;

        let retired_this_epoch: HashSet<u32> = gc_rewritten_packs.iter().copied().collect();

        let deployment_id = if !prev_manifest.deployment_id.is_zero() {
            prev_manifest.deployment_id
        } else if prev_manifest.seq == 0 {
            generate_deployment_id()
        } else {
            B256::ZERO
        };

        let mut streaming_ckpt_file: Option<TempFileGuard> = None;
        let mut in_mem_ckpt_bytes: Option<Vec<u8>> = None;
        let mut ckpt_encoded_seq: u64 = 0;

        let (final_seq, new_manifest, manifest_json, checkpoint_seq) = {
            let mut seq = start_seq;

            // Probe `versioned_manifest_key(seq)` (and `checkpoint_key(seq)`) BEFORE
            // encoding/uploading a checkpoint so an orphan manifest never orphans a
            // freshly uploaded multi-GB checkpoint.
            if should_checkpoint && self.seq_slot_occupied(seq, true)? {
                self.check_not_fenced(prev_etag.as_deref())?;
                seq = self.probe_free_seq(seq.saturating_add(1), true)?;
                self.bump_seq_hint(seq);
            }

            let mut round = 0usize;
            loop {
                round += 1;
                if round > 64 {
                    return Err(StoreError::Backend(
                        "exceeded retry budget allocating unique manifest/checkpoint seq".into(),
                    ));
                }

                // Keep retired_at_epoch in sync if we bumped seq past an orphan.
                if seq != start_seq && !retired_this_epoch.is_empty() {
                    for m in &mut staged_packs {
                        if retired_this_epoch.contains(&m.pack_id) {
                            m.retired_at_epoch = Some(seq);
                        }
                    }
                }

                let mut latest_ckpt = prev_manifest.latest_checkpoint_seq;
                let mut psc_for_manifest = staged_packs_since_ckpt.clone();
                let mut ckpt_seq_out = None;

                if should_checkpoint {
                    // Encode checkpoint lazily once on the first free `seq`; on subsequent
                    // race retries only rewrite the 8-byte seq + 32-byte BLAKE3 trailer.
                    if let Some(ref dir) = self.idx_dir {
                        if streaming_ckpt_file.is_none() {
                            let guard = TempFileGuard::new(next_ckpt_temp_path(dir, "enc"));
                            encode_checkpoint_snapshot_to_file(
                                seq,
                                &next_snap,
                                self.config.packs.zstd_level,
                                guard.path(),
                            )?;
                            streaming_ckpt_file = Some(guard);
                            ckpt_encoded_seq = seq;
                        } else if seq != ckpt_encoded_seq {
                            let path = streaming_ckpt_file.as_ref().unwrap().path();
                            rewrite_checkpoint_file_seq(path, seq)?;
                            ckpt_encoded_seq = seq;
                        }
                        let path = streaming_ckpt_file.as_ref().unwrap().path();
                        match self.store.put_conditional_from_file(&checkpoint_key(seq), path, None)
                        {
                            Ok(_) => {
                                self.bump_seq_hint(seq.saturating_add(1));
                                latest_ckpt = Some(seq);
                                psc_for_manifest.clear();
                                ckpt_seq_out = Some(seq);
                            }
                            Err(StoreError::PreconditionFailed(_)) => {
                                self.check_not_fenced(prev_etag.as_deref())?;
                                seq = self.probe_free_seq(seq.saturating_add(1), true)?;
                                self.bump_seq_hint(seq);
                                continue;
                            }
                            Err(e) => return Err(e),
                        }
                    } else {
                        if in_mem_ckpt_bytes.is_none() {
                            in_mem_ckpt_bytes = Some(encode_checkpoint_snapshot_bytes(
                                seq,
                                &next_snap,
                                self.config.packs.zstd_level,
                            )?);
                            ckpt_encoded_seq = seq;
                        } else if seq != ckpt_encoded_seq {
                            rewrite_checkpoint_bytes_seq(
                                in_mem_ckpt_bytes.as_mut().unwrap(),
                                seq,
                            )?;
                            ckpt_encoded_seq = seq;
                        }
                        let bytes = in_mem_ckpt_bytes.as_ref().unwrap().clone();
                        match self.store.put_conditional(&checkpoint_key(seq), bytes, None) {
                            Ok(_) => {
                                self.bump_seq_hint(seq.saturating_add(1));
                                latest_ckpt = Some(seq);
                                psc_for_manifest.clear();
                                ckpt_seq_out = Some(seq);
                            }
                            Err(StoreError::PreconditionFailed(_)) => {
                                self.check_not_fenced(prev_etag.as_deref())?;
                                seq = self.probe_free_seq(seq.saturating_add(1), true)?;
                                self.bump_seq_hint(seq);
                                continue;
                            }
                            Err(e) => return Err(e),
                        }
                    }
                }

                let candidate = Manifest {
                    seq,
                    deployment_id,
                    finalized_number: batch.finalized_number,
                    finalized_hash: batch.finalized_hash,
                    finalized_state_root: batch.finalized_state_root,
                    latest_checkpoint_seq: latest_ckpt,
                    next_pack_id,
                    active_packs: staged_packs.clone(),
                    packs_since_checkpoint: psc_for_manifest,
                };
                let json = serde_json::to_vec_pretty(&candidate)
                    .map_err(|e| StoreError::Backend(format!("serialize manifest: {e}")))?;

                match self.store.put_conditional(&versioned_manifest_key(seq), json.clone(), None) {
                    Ok(_) => {
                        self.bump_seq_hint(seq.saturating_add(1));
                        break (seq, candidate, json, ckpt_seq_out);
                    }
                    Err(StoreError::PreconditionFailed(_)) => {
                        self.check_not_fenced(prev_etag.as_deref())?;
                        seq = self.probe_free_seq(seq.saturating_add(1), should_checkpoint)?;
                        self.bump_seq_hint(seq);
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            }
        };
        drop(streaming_ckpt_file);
        drop(in_mem_ckpt_bytes);

        let new_etag = self.commit_manifest_cas(&manifest_json, prev_etag.as_deref())?;

        // Compact NVMe disk index + overlays into a fresh generation after a checkpoint
        // commits so in-RAM overlays stay bounded forever while old pinned `ReadView`s
        // retain their previous generation's files cleanly until dropped.
        let mut superseded_bundle: Option<Arc<DiskIndexBundle>> = None;
        if let (Some(ckpt_seq), Some(dir)) = (checkpoint_seq, &self.idx_dir) {
            match compact_snapshot_to_disk_index(dir, deployment_id, ckpt_seq, &next_snap) {
                Ok(new_bundle) => {
                    superseded_bundle = next_snap.disk_index.clone();
                    next_snap.install_disk_index(new_bundle);
                }
                Err(e) => {
                    tracing::warn!(
                        checkpoint_seq = ckpt_seq,
                        error = %e,
                        "NVMe disk index compaction failed after S3 checkpoint commit; retaining overlays"
                    );
                }
            }
        }

        // Commit point passed: swap immutable snapshot + manifest atomically.
        next_snap.manifest_seq = final_seq;
        next_snap.finalized_number = batch.finalized_number;
        next_snap.finalized_hash = batch.finalized_hash;
        next_snap.finalized_state_root = batch.finalized_state_root;
        next_snap.authoritative_ptrs = true;
        let committed_snap = Arc::new(next_snap);
        {
            let mut st = self.state.write();
            st.snapshot = Arc::clone(&committed_snap);
            st.next_pack_id_hint = new_manifest.next_pack_id.max(1);
            st.next_seq_hint = final_seq.saturating_add(1);
            st.manifest = new_manifest;
            st.manifest_etag = Some(new_etag);
        }
        if let Some(old_bundle) = superseded_bundle {
            old_bundle.mark_superseded();
        }

        // Step 7: Physically delete expired retired packs (best-effort after manifest commit).
        let mut gc_deleted_packs = Vec::new();
        for pid in packs_to_delete {
            match self.store.delete_object(&pack_key(pid)) {
                Ok(()) | Err(StoreError::NotFound(_)) => gc_deleted_packs.push(pid),
                Err(_) => {
                    // Already unreferenced by `manifest.json`; leave as harmless orphan.
                }
            }
        }

        // Step 8: Delete the checkpoint this flush superseded (best-effort). Recovery only ever
        // reads the manifest's latest checkpoint, and each one is several GiB.
        // shortcut: a crash between the manifest commit and this delete leaves that one
        // checkpoint in the bucket for good; sweep `checkpoints/` on recovery if that adds up.
        if let (Some(_), Some(old)) = (checkpoint_seq, prev_manifest.latest_checkpoint_seq) {
            match self.store.delete_object(&checkpoint_key(old)) {
                Ok(()) | Err(StoreError::NotFound(_)) => {}
                Err(e) => tracing::warn!(
                    checkpoint_seq = old,
                    error = %e,
                    "could not delete the superseded checkpoint; it stays in the bucket"
                ),
            }
        }

        Ok(EpochFlushReport {
            manifest_seq: final_seq,
            mutable_pack_id,
            immutable_pack_id,
            checkpoint_seq,
            gc_rewritten_packs,
            gc_relocated_entries,
            gc_relocated,
            gc_deleted_packs,
            snapshot: committed_snap,
        })
    }

    /// CAS-commit `manifest.json`, recovering from ambiguous network failures or retry-induced
    /// `PreconditionFailed` when a re-GET confirms our exact manifest bytes landed on S3.
    fn commit_manifest_cas(
        &self,
        manifest_json: &[u8],
        prev_etag: Option<&str>,
    ) -> Result<String, StoreError> {
        match self.store.put_conditional(MANIFEST_KEY, manifest_json.to_vec(), prev_etag) {
            Ok(etag) => Ok(etag),
            Err(err @ (StoreError::Backend(_) | StoreError::PreconditionFailed(_))) => {
                match self.store.get_object(MANIFEST_KEY) {
                    Ok(obj) if obj.bytes == manifest_json => Ok(obj.etag),
                    _ => Err(err),
                }
            }
            Err(e) => Err(e),
        }
    }

    fn bump_pack_id_hint(&self, next_id: u32) {
        let mut st = self.state.write();
        if next_id > st.next_pack_id_hint {
            st.next_pack_id_hint = next_id;
        }
    }

    fn bump_seq_hint(&self, next_seq: u64) {
        let mut st = self.state.write();
        if next_seq > st.next_seq_hint {
            st.next_seq_hint = next_seq;
        }
    }

    fn pack_exists(&self, pid: u32) -> Result<bool, StoreError> {
        match self.store.head_len(&pack_key(pid)) {
            Ok(_) => Ok(true),
            Err(StoreError::NotFound(_)) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Find the smallest unoccupied `pack_id >= start` via lightweight `head_len`
    /// exponential gallop + binary search (O(log(orphans)) HEADs, zero body uploads).
    fn probe_free_pack_id(&self, start: u32) -> Result<u32, StoreError> {
        let found = probe_first_free(start as u64, u32::MAX as u64, "pack_id u32", |cand| {
            self.pack_exists(cand as u32)
        })?;
        Ok(found as u32)
    }

    fn seq_slot_occupied(&self, seq: u64, check_ckpt: bool) -> Result<bool, StoreError> {
        match self.store.head_len(&versioned_manifest_key(seq)) {
            Ok(_) => return Ok(true),
            Err(StoreError::NotFound(_)) => {}
            Err(e) => return Err(e),
        }
        if check_ckpt {
            match self.store.head_len(&checkpoint_key(seq)) {
                Ok(_) => return Ok(true),
                Err(StoreError::NotFound(_)) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(false)
    }

    /// Find the smallest unoccupied `seq >= start` via lightweight `head_len`
    /// exponential gallop + binary search (O(log(orphans)) HEADs, zero body uploads).
    fn probe_free_seq(&self, start: u64, check_ckpt: bool) -> Result<u64, StoreError> {
        probe_first_free(start, u64::MAX, "manifest seq u64", |cand| {
            self.seq_slot_occupied(cand, check_ckpt)
        })
    }

    /// Upload an immutable pack with `If-None-Match: *`. If the key already exists,
    /// check whether another writer advanced `manifest.json` (fail loudly with
    /// [`StoreError::PreconditionFailed`]); otherwise probe the next free `pack_id`
    /// using lightweight `head_len` galloping before uploading the pack body again.
    fn put_pack_unique(
        &self,
        next_pack_id: &mut u32,
        pack_file: &Path,
        prev_etag: Option<&str>,
    ) -> Result<u32, StoreError> {
        for _ in 0..64 {
            let pid = *next_pack_id;
            let after_pid = pid
                .checked_add(1)
                .ok_or_else(|| StoreError::Backend("pack_id u32 overflow".into()))?;
            match self.store.put_conditional_from_file(&pack_key(pid), pack_file, None) {
                Ok(_) => {
                    *next_pack_id = after_pid;
                    self.bump_pack_id_hint(after_pid);
                    return Ok(pid);
                }
                Err(StoreError::PreconditionFailed(_)) => {
                    self.check_not_fenced(prev_etag)?;
                    let free_pid = self.probe_free_pack_id(after_pid)?;
                    *next_pack_id = free_pid;
                    self.bump_pack_id_hint(free_pid);
                }
                Err(e) => return Err(e),
            }
        }
        Err(StoreError::Backend("exceeded retry budget allocating unique pack_id".into()))
    }

    /// Verify `manifest.json` has not been created/advanced by a competing writer.
    fn check_not_fenced(&self, expected_etag: Option<&str>) -> Result<(), StoreError> {
        match (expected_etag, self.store.get_object(MANIFEST_KEY)) {
            (None, Err(StoreError::NotFound(_))) => Ok(()),
            (None, Ok(_)) => Err(StoreError::PreconditionFailed(
                "fenced: manifest.json already created by another writer".into(),
            )),
            (Some(exp), Ok(obj)) if obj.etag == exp => Ok(()),
            (Some(exp), Ok(obj)) => Err(StoreError::PreconditionFailed(format!(
                "fenced: manifest.json etag changed from {exp} to {}",
                obj.etag
            ))),
            (Some(exp), Err(StoreError::NotFound(_))) => Err(StoreError::PreconditionFailed(
                format!("fenced: manifest.json missing (expected etag {exp})"),
            )),
            (_, Err(e)) => Err(e),
        }
    }
}

fn probe_first_free(
    start: u64,
    max: u64,
    label: &str,
    occupied: impl Fn(u64) -> Result<bool, StoreError>,
) -> Result<u64, StoreError> {
    if !occupied(start)? {
        return Ok(start);
    }
    let mut lo = start;
    let mut step: u64 = 1;
    let mut hi = loop {
        if lo >= max {
            return Err(StoreError::Backend(format!("{label} space exhausted")));
        }
        let cand = lo.saturating_add(step).min(max);
        if !occupied(cand)? {
            break cand;
        }
        lo = cand;
        step = step.saturating_mul(2).max(1);
    };
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if occupied(mid)? {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(hi)
}

impl<S: ObjectStore> FinalizedBackend for PackStore<S> {
    fn get_subtree_zstd(
        &self,
        key: &SubtreeKey,
        ptr: Option<PackPtr>,
    ) -> Result<Option<Vec<u8>>, StoreError> {
        match ptr {
            Some(p) if p.is_empty() => Ok(None),
            Some(p) => Ok(Some(self.get_range_by_ptr(p)?)),
            None => PackStore::get_subtree_zstd(self, key),
        }
    }

    fn get_immutable(
        &self,
        kind: ImmutableKind,
        hash: &B256,
        ptr: Option<PackPtr>,
    ) -> Result<Option<Bytes>, StoreError> {
        match ptr {
            Some(p) if p.is_empty() => Ok(None),
            Some(p) => Ok(Some(self.get_immutable_by_ptr(kind, hash, p)?)),
            None => PackStore::get_immutable(self, kind, hash),
        }
    }

    fn contract_meta(&self, owner: &B256) -> Option<ContractMeta> {
        PackStore::contract_meta(self, owner)
    }

    fn s3_stats(&self) -> Option<(u64, u64, u64)> {
        Some(self.store.stats())
    }
}

// ============================================================================
// Internal Binary Encoding Helpers
// ============================================================================

fn dec_live_bytes(packs: &mut [PackMeta], pack_pos: &HashMap<u32, usize>, ptr: PackPtr) {
    if ptr.is_empty() {
        return;
    }
    if let Some(&idx) = pack_pos.get(&ptr.pack_id) {
        packs[idx].live_bytes = packs[idx].live_bytes.saturating_sub(ptr.len as u64);
    }
}

fn subtree_sort_key(k: &SubtreeKey) -> (u8, B256, u8, u32) {
    match k {
        SubtreeKey::Account(p) => (0, B256::ZERO, 0, *p),
        SubtreeKey::Storage { owner, depth, prefix } => (1, *owner, *depth as u8, *prefix),
    }
}

fn u32_checked(len: usize, label: &str) -> Result<u32, StoreError> {
    u32::try_from(len).map_err(|_| StoreError::Backend(format!("{label} count exceeds u32::MAX")))
}

fn encode_contract_meta(out: &mut Vec<u8>, m: &ContractMeta) {
    out.push(m.depth as u8);
    out.extend_from_slice(&m.approx_leaves.to_le_bytes());
    out.extend_from_slice(&m.approx_zstd_bytes.to_le_bytes());
}

fn decode_contract_meta(r: &mut BinReader<'_>) -> Result<ContractMeta, StoreError> {
    let depth = PackDepth::from_u8(r.read_u8()?).map_err(StoreError::Backend)?;
    let approx_leaves = r.read_u64()?;
    let approx_zstd_bytes = r.read_u64()?;
    Ok(ContractMeta { depth, approx_leaves, approx_zstd_bytes })
}

fn encode_nibbles(out: &mut Vec<u8>, n: &Nibbles) -> Result<(), StoreError> {
    let bytes = n.to_vec();
    let len = u16::try_from(bytes.len())
        .map_err(|_| StoreError::Backend("nibbles length exceeds u16::MAX".into()))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&bytes);
    Ok(())
}

fn decode_nibbles(r: &mut BinReader<'_>) -> Result<Nibbles, StoreError> {
    let len = r.read_u16()? as usize;
    let slice = r.read_exact(len)?;
    if slice.iter().any(|&b| b >= 16) {
        return Err(StoreError::Backend("corrupt nibble value >= 16 in checkpoint".into()));
    }
    Ok(Nibbles::from_nibbles_unchecked(slice))
}

fn encode_bytes(out: &mut Vec<u8>, b: &Bytes) -> Result<(), StoreError> {
    let len = u32_checked(b.len(), "checkpoint bytes")?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(b.as_ref());
    Ok(())
}

fn decode_bytes(r: &mut BinReader<'_>) -> Result<Bytes, StoreError> {
    let len = r.read_u32()? as usize;
    let slice = r.read_exact(len)?;
    Ok(Bytes::copy_from_slice(slice))
}

fn hex32(b: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for byte in b {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{byte:02x}");
    }
    s
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], StoreError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| StoreError::Backend("binary reader offset overflow".into()))?;
        if end > self.buf.len() {
            return Err(StoreError::Backend(format!(
                "unexpected EOF: needed {n} bytes at {}, len {}",
                self.pos,
                self.buf.len()
            )));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, StoreError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, StoreError> {
        Ok(u16::from_le_bytes(self.read_exact(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32, StoreError> {
        Ok(u32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, StoreError> {
        Ok(u64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }

    fn read_b256(&mut self) -> Result<B256, StoreError> {
        Ok(B256::from_slice(self.read_exact(32)?))
    }

    fn ensure_eof(&self, what: &str) -> Result<(), StoreError> {
        if self.pos != self.buf.len() {
            return Err(StoreError::Backend(format!(
                "trailing {} bytes in {what}",
                self.buf.len() - self.pos
            )));
        }
        Ok(())
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::SubtreeBlob;
    use crate::store::{MemObjectStore, ObjectBytes};
    use alloy_primitives::keccak256;

    fn make_subtree_zstd(tag: &str) -> Vec<u8> {
        let n0 = Bytes::from(format!("root-node-{tag}-padding-to-exceed-32-bytes-easily").into_bytes());
        let n1 = Bytes::from(format!("leaf-node-{tag}").into_bytes());
        let blob = SubtreeBlob::new(keccak256(&n0), vec![n0, n1]);
        blob.encode_zstd(1).unwrap()
    }

    fn test_config() -> OriginConfig {
        let mut cfg = OriginConfig::default();
        cfg.packs.zstd_level = 1;
        cfg.packs.checkpoint_every_epochs = 4;
        cfg.packs.gc_live_ratio = 0.50;
        cfg.packs.gc_min_pack_mib = 0; // allow small test packs to trigger GC
        cfg.packs.gc_delete_delay_epochs = 1;
        cfg
    }

    /// Fault-injecting wrapper around [`MemObjectStore`] for deterministic crash-boundary
    /// and concurrency/RPS tests.
    struct FaultyStore {
        inner: Arc<MemObjectStore>,
        fail_put_prefix: Mutex<Option<String>>,
        fail_cond_key: Mutex<Option<String>>,
        fail_delete: Mutex<bool>,
        range_delay: Duration,
        in_flight: AtomicUsize,
        max_observed_in_flight: AtomicUsize,
    }

    impl FaultyStore {
        fn new(inner: Arc<MemObjectStore>) -> Self {
            Self {
                inner,
                fail_put_prefix: Mutex::new(None),
                fail_cond_key: Mutex::new(None),
                fail_delete: Mutex::new(false),
                range_delay: Duration::ZERO,
                in_flight: AtomicUsize::new(0),
                max_observed_in_flight: AtomicUsize::new(0),
            }
        }

        fn with_range_delay(inner: Arc<MemObjectStore>, delay: Duration) -> Self {
            let mut s = Self::new(inner);
            s.range_delay = delay;
            s
        }

        fn set_fail_put_prefix(&self, prefix: Option<&str>) {
            *self.fail_put_prefix.lock() = prefix.map(str::to_owned);
        }

        fn set_fail_cond_key(&self, key: Option<&str>) {
            *self.fail_cond_key.lock() = key.map(str::to_owned);
        }

        fn set_fail_delete(&self, fail: bool) {
            *self.fail_delete.lock() = fail;
        }
    }

    impl ObjectStore for FaultyStore {
        fn get_object(&self, key: &str) -> Result<ObjectBytes, StoreError> {
            self.inner.get_object(key)
        }

        fn get_range(&self, key: &str, offset: u64, len: u64) -> Result<Vec<u8>, StoreError> {
            let cur = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            let mut max = self.max_observed_in_flight.load(Ordering::SeqCst);
            while cur > max {
                match self.max_observed_in_flight.compare_exchange_weak(
                    max,
                    cur,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => break,
                    Err(actual) => max = actual,
                }
            }
            if !self.range_delay.is_zero() {
                std::thread::sleep(self.range_delay);
            }
            let res = self.inner.get_range(key, offset, len);
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            res
        }

        fn put_object(&self, key: &str, body: Vec<u8>) -> Result<String, StoreError> {
            if let Some(prefix) = self.fail_put_prefix.lock().as_deref() {
                if key.starts_with(prefix) {
                    return Err(StoreError::Backend(format!("injected crash on PUT {key}")));
                }
            }
            self.inner.put_object(key, body)
        }

        fn put_conditional(
            &self,
            key: &str,
            body: Vec<u8>,
            if_match: Option<&str>,
        ) -> Result<String, StoreError> {
            if let Some(prefix) = self.fail_put_prefix.lock().as_deref() {
                if key.starts_with(prefix) {
                    return Err(StoreError::Backend(format!("injected crash on PUT {key}")));
                }
            }
            if let Some(target) = self.fail_cond_key.lock().as_deref() {
                if key == target {
                    return Err(StoreError::Backend(format!("injected crash on CAS PUT {key}")));
                }
            }
            self.inner.put_conditional(key, body, if_match)
        }

        fn delete_object(&self, key: &str) -> Result<(), StoreError> {
            if *self.fail_delete.lock() {
                return Err(StoreError::Backend(format!("injected crash on DELETE {key}")));
            }
            self.inner.delete_object(key)
        }

        fn head_len(&self, key: &str) -> Result<u64, StoreError> {
            self.inner.head_len(key)
        }
    }

    #[test]
    fn pack_encode_decode_and_corruption_rejection() {
        let owner = B256::repeat_byte(0x42);
        let k_acc = PackEntryKey::Subtree(SubtreeKey::Account(0x00ab_cdef));
        let k_stor = PackEntryKey::Subtree(SubtreeKey::Storage {
            owner,
            depth: PackDepth::D4,
            prefix: 0x1234,
        });
        let k_tomb = PackEntryKey::Subtree(SubtreeKey::Account(7));
        let b_acc = make_subtree_zstd("acc-1");
        let b_stor = make_subtree_zstd("stor-1");
        let meta = ContractMeta::new(PackDepth::D4, 50_000, 128_000);

        let mut builder = PackBuilder::new(PackKind::Mutable, 1_000, 1);
        let (o1, l1) = builder.push_blob(k_acc, &b_acc).unwrap();
        let (o2, l2) = builder.push_blob(k_stor, &b_stor).unwrap();
        builder.push_tombstone(k_tomb).unwrap();
        builder.push_contract_meta(owner, Some(meta)).unwrap();
        // Reject immutable entry in mutable pack.
        assert!(builder
            .push_blob(
                PackEntryKey::Immutable { kind: ImmutableKind::Bytecode, hash: B256::ZERO },
                b"xyz",
            )
            .is_err());

        let (pack_bytes, payload_bytes, entries) = builder.finish().unwrap();
        assert_eq!(payload_bytes, (b_acc.len() + b_stor.len()) as u64);
        assert_eq!(entries.len(), 3);
        assert_eq!(o1, PACK_HEADER_LEN as u32);
        assert_eq!(l1, b_acc.len() as u32);
        assert_eq!(o2, o1 + l1);
        assert_eq!(l2, b_stor.len() as u32);

        // Clean decode succeeds and extracts exact slices.
        let dec = decode_pack(pack_bytes.clone()).unwrap();
        assert_eq!(dec.header.version, PACK_VERSION);
        assert_eq!(dec.header.kind, PackKind::Mutable);
        assert_eq!(dec.header.epoch_block, 1_000);
        assert_eq!(dec.footer.entries.len(), 3);
        assert_eq!(dec.entry_slice(&dec.footer.entries[0]).unwrap(), b_acc.as_slice());
        assert_eq!(dec.entry_slice(&dec.footer.entries[1]).unwrap(), b_stor.as_slice());
        assert!(dec.footer.entries[2].is_tombstone());
        assert_eq!(dec.footer.contract_meta_updates, vec![(owner, Some(meta))]);

        // 1. Truncated pack rejected.
        assert!(decode_pack(pack_bytes[..32].to_vec()).is_err());

        // 2. Bad magic rejected.
        let mut bad_magic = pack_bytes.clone();
        bad_magic[0] = b'X';
        assert!(decode_pack(bad_magic).is_err());

        // 3. Bad version rejected.
        let mut bad_ver = pack_bytes.clone();
        bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert!(decode_pack(bad_ver).is_err());

        // 4. Bad kind rejected.
        let mut bad_kind = pack_bytes.clone();
        bad_kind[6..8].copy_from_slice(&9u16.to_le_bytes());
        assert!(decode_pack(bad_kind).is_err());

        // 5. Non-zero reserved field in trailer rejected.
        let mut bad_reserved = pack_bytes.clone();
        let res_pos = bad_reserved.len() - PACK_TRAILER_LEN + 12;
        bad_reserved[res_pos..res_pos + 4].copy_from_slice(&1u32.to_le_bytes());
        assert!(decode_pack(bad_reserved).is_err());

        // 6. Corrupt footer_offset rejected.
        let mut bad_off = pack_bytes.clone();
        let off_pos = bad_off.len() - PACK_TRAILER_LEN;
        bad_off[off_pos..off_pos + 8].copy_from_slice(&4u64.to_le_bytes());
        assert!(decode_pack(bad_off).is_err());

        // 7. Bit-flip in compressed footer rejected by BLAKE3.
        let mut bad_footer = pack_bytes.clone();
        let flip_idx = dec.trailer.footer_offset as usize;
        bad_footer[flip_idx] ^= 0xff;
        let err = decode_pack(bad_footer).unwrap_err();
        assert!(err.to_string().contains("BLAKE3"), "unexpected err: {err}");

        // 8. Bit-flip in trailer BLAKE3 hash rejected.
        let mut bad_hash = pack_bytes.clone();
        let last = bad_hash.len() - 1;
        bad_hash[last] ^= 0x01;
        let err = decode_pack(bad_hash).unwrap_err();
        assert!(err.to_string().contains("BLAKE3"), "unexpected err: {err}");
    }

    #[test]
    fn conditional_put_split_brain_fencing() {
        let mem = Arc::new(MemObjectStore::new());
        let cfg = test_config();

        // Two fresh writers race to create initial `manifest.json` (`If-None-Match: *`).
        let w1 = PackStore::new_sparse(mem.clone(), cfg.clone());
        let w2 = PackStore::new_sparse(mem.clone(), cfg.clone());

        let k1 = SubtreeKey::Account(1);
        let b1 = make_subtree_zstd("w1-e1");
        let rep1 = w1
            .flush_epoch(EpochBatch {
                finalized_number: 64,
                finalized_hash: B256::repeat_byte(0x01),
                finalized_state_root: B256::repeat_byte(0x11),
                subtrees: vec![(k1, b1.clone())],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rep1.manifest_seq, 1);

        // Second fresh writer must fail loudly with PreconditionFailed.
        let err = w2
            .flush_epoch(EpochBatch {
                finalized_number: 64,
                subtrees: vec![(k1, make_subtree_zstd("w2-e1"))],
                ..Default::default()
            })
            .unwrap_err();
        assert!(matches!(err, StoreError::PreconditionFailed(_)), "got {err:?}");
        // Fenced writer did not corrupt its in-memory state.
        assert_eq!(w2.manifest().seq, 0);
        assert!(w2.subtree_ptr(&k1).is_empty());

        // Now recover a stale writer at seq=1, advance w1 to seq=2, and confirm stale writer is fenced.
        let stale = PackStore::recover_sparse(mem.clone(), cfg.clone()).unwrap();
        assert_eq!(stale.manifest().seq, 1);

        let b2 = make_subtree_zstd("w1-e2");
        w1.flush_epoch(EpochBatch {
            finalized_number: 128,
            finalized_hash: B256::repeat_byte(0x02),
            finalized_state_root: B256::repeat_byte(0x22),
            subtrees: vec![(k1, b2.clone())],
            ..Default::default()
        })
        .unwrap();

        let err2 = stale
            .flush_epoch(EpochBatch {
                finalized_number: 128,
                subtrees: vec![(k1, make_subtree_zstd("stale-e2"))],
                ..Default::default()
            })
            .unwrap_err();
        assert!(matches!(err2, StoreError::PreconditionFailed(_)), "got {err2:?}");
        // Stale writer still points to seq=1, while S3 head has w1's seq=2.
        assert_eq!(stale.manifest().seq, 1);
        assert_eq!(w1.get_subtree_zstd(&k1).unwrap().unwrap(), b2);
        let recovered = PackStore::recover_sparse(mem, cfg).unwrap();
        assert_eq!(recovered.manifest().seq, 2);
        assert_eq!(recovered.get_subtree_zstd(&k1).unwrap().unwrap(), b2);
    }

    #[test]
    fn a_new_checkpoint_deletes_the_one_it_supersedes() {
        let mem = Arc::new(MemObjectStore::new());
        let mut cfg = test_config();
        cfg.packs.checkpoint_every_epochs = 2;
        let writer = PackStore::new_sparse(mem.clone(), cfg.clone());
        let key = SubtreeKey::Account(7);
        let checkpoints = || -> Vec<String> {
            let mut keys: Vec<String> =
                mem.keys().into_iter().filter(|k| k.starts_with("checkpoints/")).collect();
            keys.sort();
            keys
        };

        let mut last = Vec::new();
        for epoch in 1..=5u64 {
            last = make_subtree_zstd(&format!("v{epoch}"));
            let rep = writer
                .flush_epoch(EpochBatch {
                    finalized_number: epoch * 64,
                    subtrees: vec![(key, last.clone())],
                    ..Default::default()
                })
                .unwrap();
            // Checkpoints land on epochs 2 and 4; an epoch without one deletes nothing.
            let latest = writer.manifest().latest_checkpoint_seq;
            assert_eq!(rep.checkpoint_seq.is_some(), epoch % 2 == 0);
            assert_eq!(checkpoints(), latest.map(checkpoint_key).into_iter().collect::<Vec<_>>());
        }
        assert_eq!(writer.manifest().latest_checkpoint_seq, Some(4));

        // The one checkpoint left is all a cold recovery needs.
        let rec = PackStore::recover_sparse(mem.clone(), cfg).unwrap();
        assert_eq!(rec.manifest().seq, 5);
        assert_eq!(rec.get_subtree_zstd(&key).unwrap().unwrap(), last);
    }

    #[test]
    fn crash_recovery_at_every_commit_boundary() {
        let mem = Arc::new(MemObjectStore::new());
        let faulty = Arc::new(FaultyStore::new(mem.clone()));
        let mut cfg = test_config();
        cfg.packs.checkpoint_every_epochs = 2;

        let owner = B256::repeat_byte(0xaa);
        let k_acc1 = SubtreeKey::Account(10);
        let k_acc2 = SubtreeKey::Account(20);
        let k_stor = SubtreeKey::Storage { owner, depth: PackDepth::D2, prefix: 0x55 };
        let code_bytes = Bytes::from_static(b"\x60\x80\x60\x40\x52bytecode-payload");
        let code_hash = keccak256(&code_bytes);
        let hdr_bytes = Bytes::from_static(b"rlp-header-block-64");
        let hdr_hash = keccak256(&hdr_bytes);
        let meta1 = ContractMeta::new(PackDepth::D2, 400, 12_000);
        let upper_k = Nibbles::from_nibbles_unchecked([0x0a, 0x0b]);
        let upper_v = Bytes::from_static(b"upper-node-value");

        let writer = PackStore::new_sparse(faulty.clone(), cfg.clone());

        // Epoch 1 commits cleanly (no checkpoint yet; packs_since_checkpoint = [1, 2]).
        let b_acc1_v1 = make_subtree_zstd("acc1-v1");
        let b_stor_v1 = make_subtree_zstd("stor-v1");
        let rep1 = writer
            .flush_epoch(EpochBatch {
                finalized_number: 64,
                finalized_hash: B256::repeat_byte(1),
                finalized_state_root: B256::repeat_byte(10),
                subtrees: vec![(k_acc1, b_acc1_v1.clone()), (k_stor, b_stor_v1.clone())],
                immutables: vec![(ImmutableKind::Bytecode, code_hash, code_bytes.clone())],
                contract_meta_updates: vec![(owner, Some(meta1))],
                upper_account_updates: vec![(upper_k.clone(), Some(upper_v.clone()))],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rep1.manifest_seq, 1);
        assert!(rep1.checkpoint_seq.is_none());

        // --- Boundary 1: Crash AFTER pack PUT + checkpoint PUT, BEFORE manifest.json CAS ---
        faulty.set_fail_cond_key(Some(MANIFEST_KEY));
        let err = writer
            .flush_epoch(EpochBatch {
                finalized_number: 128,
                subtrees: vec![(k_acc2, make_subtree_zstd("crashed-before-cas"))],
                immutables: vec![(ImmutableKind::Header, hdr_hash, hdr_bytes.clone())],
                ..Default::default()
            })
            .unwrap_err();
        assert!(matches!(err, StoreError::Backend(_)));
        // Orphan pack & orphan checkpoint were uploaded to S3, but manifest.json stayed at seq=1.
        assert!(mem.keys().iter().any(|k| k == &checkpoint_key(2)));

        let rec1 = PackStore::recover_sparse(mem.clone(), cfg.clone()).unwrap();
        assert_eq!(rec1.manifest().seq, 1);
        assert_eq!(rec1.get_subtree_zstd(&k_acc1).unwrap().unwrap(), b_acc1_v1);
        assert_eq!(rec1.get_subtree_zstd(&k_stor).unwrap().unwrap(), b_stor_v1);
        assert!(rec1.get_subtree_zstd(&k_acc2).unwrap().is_none());
        assert_eq!(
            rec1.get_immutable(ImmutableKind::Bytecode, &code_hash).unwrap().unwrap(),
            code_bytes
        );
        assert!(rec1.get_immutable(ImmutableKind::Header, &hdr_hash).unwrap().is_none());
        assert_eq!(rec1.contract_meta(&owner), Some(meta1));

        // --- Boundary 2: Crash during checkpoint PUT (after packs uploaded) ---
        faulty.set_fail_cond_key(None);
        faulty.set_fail_put_prefix(Some("checkpoints/"));
        assert!(writer
            .flush_epoch(EpochBatch {
                finalized_number: 128,
                subtrees: vec![(k_acc2, make_subtree_zstd("crashed-at-ckpt"))],
                ..Default::default()
            })
            .is_err());
        let rec2 = PackStore::recover_sparse(mem.clone(), cfg.clone()).unwrap();
        assert_eq!(rec2.manifest().seq, 1);
        assert!(rec2.get_subtree_zstd(&k_acc2).unwrap().is_none());

        // --- Boundary 3: Crash during versioned manifest PUT ---
        faulty.set_fail_put_prefix(Some("manifests/"));
        assert!(writer
            .flush_epoch(EpochBatch {
                finalized_number: 128,
                subtrees: vec![(k_acc2, make_subtree_zstd("crashed-at-ver-manifest"))],
                ..Default::default()
            })
            .is_err());
        assert_eq!(PackStore::recover_sparse(mem.clone(), cfg.clone()).unwrap().manifest().seq, 1);

        // Clear faults: Epoch 2 succeeds, skipping orphan pack/checkpoint/manifest keys cleanly
        // without overwriting them, and writes a fresh durable checkpoint.
        faulty.set_fail_put_prefix(None);
        let b_acc2_v1 = make_subtree_zstd("acc2-v1");
        let rep2 = writer
            .flush_epoch(EpochBatch {
                finalized_number: 128,
                finalized_hash: B256::repeat_byte(2),
                finalized_state_root: B256::repeat_byte(20),
                subtrees: vec![(k_acc2, b_acc2_v1.clone())],
                immutables: vec![(ImmutableKind::Header, hdr_hash, hdr_bytes.clone())],
                ..Default::default()
            })
            .unwrap();
        assert!(rep2.manifest_seq >= 2);
        assert_eq!(rep2.checkpoint_seq, Some(rep2.manifest_seq));
        assert!(writer.manifest().packs_since_checkpoint.is_empty());

        // Next epoch (post-checkpoint): updates k_acc1, deletes k_stor, adds BAL immutable.
        let b_acc1_v2 = make_subtree_zstd("acc1-v2");
        let bal_bytes = Bytes::from_static(b"raw-rlp-bal-block-192");
        let bal_hash = keccak256(&bal_bytes);
        let rep3 = writer
            .flush_epoch(EpochBatch {
                finalized_number: 192,
                finalized_hash: B256::repeat_byte(3),
                finalized_state_root: B256::repeat_byte(30),
                subtrees: vec![(k_acc1, b_acc1_v2.clone())],
                deleted_subtrees: vec![k_stor],
                immutables: vec![(ImmutableKind::Bal, bal_hash, bal_bytes.clone())],
                contract_meta_updates: vec![(owner, None)],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rep3.manifest_seq, rep2.manifest_seq + 1);
        assert!(rep3.checkpoint_seq.is_none());
        assert_eq!(writer.manifest().packs_since_checkpoint.len(), 2);

        // Recover: loads latest checkpoint + replays footers of post-checkpoint packs.
        let rec3 = PackStore::recover_sparse(mem.clone(), cfg.clone()).unwrap();
        assert_eq!(rec3.manifest().seq, rep3.manifest_seq);
        assert_eq!(rec3.manifest().finalized_number, 192);
        assert_eq!(rec3.get_subtree_zstd(&k_acc1).unwrap().unwrap(), b_acc1_v2);
        assert_eq!(rec3.get_subtree_zstd(&k_acc2).unwrap().unwrap(), b_acc2_v1);
        assert!(rec3.get_subtree_zstd(&k_stor).unwrap().is_none());
        assert_eq!(rec3.contract_meta(&owner), None);
        assert_eq!(rec3.upper_account_snapshot().get(&upper_k), Some(&upper_v));
        assert_eq!(
            rec3.get_immutable(ImmutableKind::Bytecode, &code_hash).unwrap().unwrap(),
            code_bytes
        );
        assert_eq!(
            rec3.get_immutable(ImmutableKind::Header, &hdr_hash).unwrap().unwrap(),
            hdr_bytes
        );
        assert_eq!(rec3.get_immutable(ImmutableKind::Bal, &bal_hash).unwrap().unwrap(), bal_bytes);

        // Corrupt a pack footer in `packs_since_checkpoint`: recovery MUST fail on BLAKE3 check!
        let last_pack_id = *rec3.manifest().packs_since_checkpoint.last().unwrap();
        let last_key = pack_key(last_pack_id);
        let mut raw_pack = mem.get_object(&last_key).unwrap().bytes;
        let corrupt_pos = raw_pack.len() - PACK_TRAILER_LEN - 2;
        raw_pack[corrupt_pos] ^= 0xff;
        mem.put_object(&last_key, raw_pack).unwrap();
        let err = PackStore::recover_sparse(mem, cfg).err().expect("must fail on corrupt footer");
        assert!(err.to_string().contains("BLAKE3"), "got {err}");
    }

    #[test]
    fn pack_built_in_a_file_matches_pack_built_in_memory() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("p.pack");
        let mut mem = PackBuilder::new(PackKind::Mutable, 7, 1);
        let mut file = PackBuilder::create(&path, PackKind::Mutable, 7, 1).unwrap();
        for i in 0..3u32 {
            let blob = make_subtree_zstd(&format!("blob-{i}"));
            let at = mem.push_blob(PackEntryKey::Subtree(SubtreeKey::Account(i)), &blob).unwrap();
            assert_eq!(file.push_blob(PackEntryKey::Subtree(SubtreeKey::Account(i)), &blob).unwrap(), at);
        }
        mem.push_tombstone(PackEntryKey::Subtree(SubtreeKey::Account(9))).unwrap();
        file.push_tombstone(PackEntryKey::Subtree(SubtreeKey::Account(9))).unwrap();
        let (bytes, payload, _) = mem.finish().unwrap();
        assert_eq!(file.finish().unwrap().1, payload);
        assert_eq!(std::fs::read(&path).unwrap(), bytes);

        // The on-disk footer reader agrees with the in-memory decoder.
        let (header, footer) = read_pack_footer_file(&File::open(&path).unwrap()).unwrap();
        let decoded = decode_pack(bytes).unwrap();
        assert_eq!(header, decoded.header);
        assert_eq!(footer.entries, decoded.footer.entries);
    }

    #[test]
    fn gc_streams_live_entries_of_mixed_sizes_and_leaves_no_temp_files() {
        let dir = tempfile::tempdir().unwrap();
        let mem = Arc::new(MemObjectStore::new());
        let mut cfg = test_config();
        cfg.packs.checkpoint_every_epochs = 1; // every pack is checkpointed, so GC-eligible
        let store = PackStore::new_with_index_dir(mem, cfg, Some(dir.path()));
        let key = SubtreeKey::Account;
        // Longer tags give bigger blobs, so the three survivors differ in length.
        let blob = |i: u32| make_subtree_zstd(&(0..=i * 9).map(|j| j.to_string()).collect::<String>());
        assert!(blob(0).len() < blob(1).len() && blob(1).len() < blob(2).len());
        let flush = |finalized_number, subtrees| {
            store.flush_epoch(EpochBatch { finalized_number, subtrees, ..Default::default() }).unwrap()
        };

        // Pack 1 holds 10 subtrees; overwriting the 7 largest leaves it well under 50% live,
        // so the same flush collects it.
        let p1 = flush(64, (0..10).map(|i| (key(i), blob(i))).collect()).mutable_pack_id.unwrap();
        let rep = flush(128, (3..10).map(|i| (key(i), make_subtree_zstd("new"))).collect());
        assert_eq!(rep.gc_rewritten_packs, vec![p1]);
        assert_eq!(rep.gc_relocated_entries, 3);

        // Each survivor moved to the new pack with its exact bytes.
        for i in 0..3 {
            let ptr = store.subtree_ptr(&key(i));
            assert_eq!(Some(ptr.pack_id), rep.mutable_pack_id);
            assert_eq!(store.get_range_by_ptr(ptr).unwrap(), blob(i));
        }
        let leftovers = fs::read_dir(dir.path())
            .unwrap()
            .filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().starts_with("tmp_"))
            .count();
        assert_eq!(leftovers, 0);
    }

    #[test]
    fn generational_gc_reclamation_delayed_delete_and_mid_gc_recovery() {
        let mem = Arc::new(MemObjectStore::new());
        let faulty = Arc::new(FaultyStore::new(mem.clone()));
        let mut cfg = test_config();
        cfg.packs.checkpoint_every_epochs = 100;
        cfg.packs.gc_live_ratio = 0.50;
        cfg.packs.gc_min_pack_mib = 0;
        cfg.packs.gc_delete_delay_epochs = 1;

        let store = PackStore::new_sparse(faulty.clone(), cfg.clone());

        // Epoch 1: write 10 equal-sized mutable subtrees (pack 1) + 1 immutable blob (pack 2).
        let mut initial_subtrees = Vec::new();
        for i in 0..10u32 {
            initial_subtrees.push((SubtreeKey::Account(i), make_subtree_zstd(&format!("e1-{i:02}"))));
        }
        let imm_bytes = Bytes::from_static(b"immutable-contract-code-never-gcd");
        let imm_hash = keccak256(&imm_bytes);

        let rep1 = store
            .flush_epoch(EpochBatch {
                finalized_number: 64,
                subtrees: initial_subtrees.clone(),
                immutables: vec![(ImmutableKind::Bytecode, imm_hash, imm_bytes.clone())],
                ..Default::default()
            })
            .unwrap();
        let p1 = rep1.mutable_pack_id.unwrap();
        let p_imm = rep1.immutable_pack_id.unwrap();
        assert_eq!(p1, 1);
        assert_eq!(p_imm, 2);

        // Epoch 2 (with checkpoint_every_epochs = 1 so pack 1 leaves `packs_since_checkpoint`):
        // overwrite only 4 of 10 entries -> pack 1 stays at ~60% live (>= 50%), NO GC!
        let mut ckpt_cfg = cfg.clone();
        ckpt_cfg.packs.checkpoint_every_epochs = 1;
        let store = PackStore::recover_sparse(faulty.clone(), ckpt_cfg).unwrap();
        let mut e2_writes = Vec::new();
        for i in 0..4u32 {
            e2_writes.push((SubtreeKey::Account(i), make_subtree_zstd(&format!("e2-{i:02}"))));
        }
        let rep2 = store
            .flush_epoch(EpochBatch {
                finalized_number: 128,
                subtrees: e2_writes.clone(),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rep2.checkpoint_seq, Some(2));
        assert!(store.manifest().packs_since_checkpoint.is_empty());
        assert!(rep2.gc_rewritten_packs.is_empty());
        assert!(rep2.gc_deleted_packs.is_empty());
        let p1_meta = store.manifest().active_packs.into_iter().find(|m| m.pack_id == p1).unwrap();
        assert!(p1_meta.live_ratio() >= 0.50);
        assert!(p1_meta.retired_at_epoch.is_none());

        // Epoch 3 (now pack 1 is checkpointed and eligible for GC):
        // overwrite 2 more entries (4, 5) AND delete entry 6 -> pack 1 drops to 30% live!
        // GC must rewrite pack 1's 3 surviving entries (7, 8, 9) into the new pack, mark pack 1
        // retired_at_epoch = Some(3), and NOT delete pack 1 yet (gc_delete_delay_epochs = 1).
        let store = PackStore::recover_sparse(faulty.clone(), cfg.clone()).unwrap();
        let e3_writes = vec![
            (SubtreeKey::Account(4), make_subtree_zstd("e3-04")),
            (SubtreeKey::Account(5), make_subtree_zstd("e3-05")),
        ];
        let old_ptr_7 = store.subtree_ptr(&SubtreeKey::Account(7));
        assert_eq!(old_ptr_7.pack_id, p1);

        let rep3 = store
            .flush_epoch(EpochBatch {
                finalized_number: 192,
                subtrees: e3_writes.clone(),
                deleted_subtrees: vec![SubtreeKey::Account(6)],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rep3.gc_rewritten_packs, vec![p1]);
        assert_eq!(rep3.gc_relocated_entries, 3);
        assert!(rep3.gc_deleted_packs.is_empty());
        // Pack 1 MUST still exist in S3 for in-flight ReadView safety!
        assert!(mem.head_len(&pack_key(p1)).is_ok());
        // Old PackPtr still readable directly from S3 while retired!
        let still_readable = store.get_range_by_ptr(old_ptr_7).unwrap();
        assert_eq!(still_readable, initial_subtrees[7].1);
        // New pointer for entry 7 now lives in the newly written pack.
        let new_ptr_7 = store.subtree_ptr(&SubtreeKey::Account(7));
        let p3 = rep3.mutable_pack_id.unwrap();
        assert_eq!(new_ptr_7.pack_id, p3);

        // Simulate crash mid-GC right after retirement (before delayed delete) and recover!
        let rec_mid_gc = PackStore::recover_sparse(faulty.clone(), cfg.clone()).unwrap();
        let p1_rec_meta =
            rec_mid_gc.manifest().active_packs.into_iter().find(|m| m.pack_id == p1).unwrap();
        assert_eq!(p1_rec_meta.retired_at_epoch, Some(3));
        assert_eq!(rec_mid_gc.get_subtree_zstd(&SubtreeKey::Account(7)).unwrap().unwrap(), initial_subtrees[7].1);
        assert!(rec_mid_gc.get_subtree_zstd(&SubtreeKey::Account(6)).unwrap().is_none());

        // Epoch 4 on recovered store (with delete failure first, then normal check):
        // Verify even if DELETE crashes after manifest commit, recovery is 100% consistent.
        faulty.set_fail_delete(true);
        let mut ckpt4_cfg = cfg.clone();
        ckpt4_cfg.packs.checkpoint_every_epochs = 1;
        let rec_mid_gc = PackStore::recover_sparse(faulty.clone(), ckpt4_cfg).unwrap();
        let rep4 = rec_mid_gc
            .flush_epoch(EpochBatch { finalized_number: 256, ..Default::default() })
            .unwrap();
        // Pack 1 removed from manifest even though DELETE failed; checkpoint clears p3 from psc.
        assert!(rep4.gc_deleted_packs.is_empty());
        assert!(!rec_mid_gc.manifest().active_packs.iter().any(|m| m.pack_id == p1));
        assert!(rec_mid_gc.manifest().packs_since_checkpoint.is_empty());

        // Now verify normal delayed deletion path on a second GC cycle (dead pack live_bytes == 0)!
        faulty.set_fail_delete(false);
        // Overwrite all 5 entries in p3 (4, 5, 7, 8, 9) so p3 drops to 0% live and retires at seq 5.
        let rep5 = rec_mid_gc
            .flush_epoch(EpochBatch {
                finalized_number: 320,
                subtrees: [4u32, 5, 7, 8, 9]
                    .into_iter()
                    .map(|i| (SubtreeKey::Account(i), make_subtree_zstd(&format!("e5-{i:02}"))))
                    .collect(),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rep5.gc_rewritten_packs, vec![p3]);
        assert_eq!(rep5.gc_relocated_entries, 0);
        assert!(mem.head_len(&pack_key(p3)).is_ok());

        // Epoch 6: delayed delete removes p3 physically from S3!
        let rep6 = rec_mid_gc
            .flush_epoch(EpochBatch { finalized_number: 384, ..Default::default() })
            .unwrap();
        assert_eq!(rep6.gc_deleted_packs, vec![p3]);
        assert!(matches!(mem.head_len(&pack_key(p3)), Err(StoreError::NotFound(_))));
        // Immutable pack p_imm was NEVER GC'd or deleted!
        assert!(mem.head_len(&pack_key(p_imm)).is_ok());

        // Full recovery after physical deletion of p3 restores every key accurately!
        let rec_final = PackStore::recover_sparse(mem, cfg).unwrap();
        assert!(rec_final.get_subtree_zstd(&SubtreeKey::Account(6)).unwrap().is_none());
        assert_eq!(
            rec_final.get_subtree_zstd(&SubtreeKey::Account(0)).unwrap().unwrap(),
            e2_writes[0].1
        );
        assert_eq!(
            rec_final.get_subtree_zstd(&SubtreeKey::Account(7)).unwrap().unwrap(),
            make_subtree_zstd("e5-07")
        );
        assert_eq!(
            rec_final.get_immutable(ImmutableKind::Bytecode, &imm_hash).unwrap().unwrap(),
            imm_bytes
        );
    }

    #[test]
    fn gc_skips_packs_since_checkpoint_preserving_tombstones() {
        let mem = Arc::new(MemObjectStore::new());
        let mut cfg = test_config();
        cfg.packs.checkpoint_every_epochs = 1; // write checkpoint at epoch 1
        cfg.packs.gc_min_pack_mib = 0;
        cfg.packs.gc_delete_delay_epochs = 1;

        let store = PackStore::new_sparse(mem.clone(), cfg.clone());
        let k1 = SubtreeKey::Account(1);
        let k2 = SubtreeKey::Account(2);
        let k3 = SubtreeKey::Account(3);
        let k4 = SubtreeKey::Account(4);

        // Epoch 1 (checkpointed): k1 and k2 exist in checkpoint 1.
        let b1 = make_subtree_zstd("k1");
        let b2 = make_subtree_zstd("k2");
        let rep1 = store
            .flush_epoch(EpochBatch {
                finalized_number: 64,
                subtrees: vec![(k1, b1), (k2, b2.clone())],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rep1.checkpoint_seq, Some(1));

        // Disable further checkpoints so pack 2 stays in `packs_since_checkpoint`.
        let mut cfg_no_ckpt = cfg.clone();
        cfg_no_ckpt.packs.checkpoint_every_epochs = 100;
        let store = PackStore::recover_sparse(mem.clone(), cfg_no_ckpt.clone()).unwrap();

        // Epoch 2 (pack 2): delete k1 (tombstone!), insert k3, k4.
        let b3 = make_subtree_zstd("k3-v1");
        let b4 = make_subtree_zstd("k4-v1");
        let rep2 = store
            .flush_epoch(EpochBatch {
                finalized_number: 128,
                subtrees: vec![(k3, b3), (k4, b4.clone())],
                deleted_subtrees: vec![k1],
                ..Default::default()
            })
            .unwrap();
        let p2 = rep2.mutable_pack_id.unwrap();

        // Epoch 3 (pack 3): overwrite k3 AND k4 -> pack 2 drops to 0% live, but because it is
        // still in `packs_since_checkpoint` (carrying k1's tombstone), Tier A7 GC skips it!
        let b3_v2 = make_subtree_zstd("k3-v2");
        let b4_v2 = make_subtree_zstd("k4-v2");
        let rep3 = store
            .flush_epoch(EpochBatch {
                finalized_number: 192,
                subtrees: vec![(k3, b3_v2.clone()), (k4, b4_v2.clone())],
                ..Default::default()
            })
            .unwrap();
        assert!(rep3.gc_rewritten_packs.is_empty(), "must skip packs in packs_since_checkpoint");
        assert!(store.manifest().packs_since_checkpoint.contains(&p2));

        // Recover before checkpoint: pack 2's tombstone still replays so k1 never resurrects!
        let rec_before = PackStore::recover_sparse(mem.clone(), cfg.clone()).unwrap();
        assert!(rec_before.get_subtree_zstd(&k1).unwrap().is_none());

        // Epoch 4 (with checkpoint_every_epochs = 1): checkpoint captures k1's deletion and clears psc.
        let rep4 = rec_before
            .flush_epoch(EpochBatch { finalized_number: 256, ..Default::default() })
            .unwrap();
        assert!(rep4.checkpoint_seq.is_some());
        assert!(rec_before.manifest().packs_since_checkpoint.is_empty());

        // Epoch 5: now pack 2 (live_bytes == 0 and no longer in psc) IS GC-retired!
        let rep5 = rec_before
            .flush_epoch(EpochBatch { finalized_number: 320, ..Default::default() })
            .unwrap();
        assert_eq!(rep5.gc_rewritten_packs, vec![p2]);

        // Epoch 6: delayed delete removes pack 2 physically from S3!
        let rep6 = rec_before
            .flush_epoch(EpochBatch { finalized_number: 384, ..Default::default() })
            .unwrap();
        assert_eq!(rep6.gc_deleted_packs, vec![p2]);
        assert!(matches!(mem.head_len(&pack_key(p2)), Err(StoreError::NotFound(_))));

        // Recover after physical deletion: k1 MUST stay deleted!
        let rec = PackStore::recover_sparse(mem, cfg_no_ckpt).unwrap();
        assert!(rec.get_subtree_zstd(&k1).unwrap().is_none(), "k1 must not resurrect after GC");
        assert_eq!(rec.get_subtree_zstd(&k2).unwrap().unwrap(), b2);
        assert_eq!(rec.get_subtree_zstd(&k3).unwrap().unwrap(), b3_v2);
        assert_eq!(rec.get_subtree_zstd(&k4).unwrap().unwrap(), b4_v2);
    }

    #[test]
    fn ambiguous_cas_commit_recovers_on_backend_and_precondition_failed() {
        /// Faulty store that actually commits `manifest.json` on CAS PUT, then returns an
        /// injected error (`Backend` or `PreconditionFailed`) to simulate lost response / retry 412.
        struct AmbiguousCasStore {
            inner: Arc<MemObjectStore>,
            inject_after_commit: Mutex<Option<StoreError>>,
        }

        impl ObjectStore for AmbiguousCasStore {
            fn get_object(&self, key: &str) -> Result<ObjectBytes, StoreError> {
                self.inner.get_object(key)
            }
            fn get_range(&self, key: &str, offset: u64, len: u64) -> Result<Vec<u8>, StoreError> {
                self.inner.get_range(key, offset, len)
            }
            fn put_object(&self, key: &str, body: Vec<u8>) -> Result<String, StoreError> {
                self.inner.put_object(key, body)
            }
            fn put_conditional(
                &self,
                key: &str,
                body: Vec<u8>,
                if_match: Option<&str>,
            ) -> Result<String, StoreError> {
                let etag = self.inner.put_conditional(key, body, if_match)?;
                if key == MANIFEST_KEY {
                    if let Some(err) = self.inject_after_commit.lock().take() {
                        return Err(err);
                    }
                }
                Ok(etag)
            }
            fn delete_object(&self, key: &str) -> Result<(), StoreError> {
                self.inner.delete_object(key)
            }
            fn head_len(&self, key: &str) -> Result<u64, StoreError> {
                self.inner.head_len(key)
            }
        }

        let mem = Arc::new(MemObjectStore::new());
        let amb = Arc::new(AmbiguousCasStore {
            inner: mem.clone(),
            inject_after_commit: Mutex::new(Some(StoreError::Backend("timeout after commit".into()))),
        });
        let store = PackStore::new_sparse(amb.clone(), test_config());

        // Case 1: Backend error after S3 actually wrote our manifest -> treated as success!
        let k1 = SubtreeKey::Account(1);
        let b1 = make_subtree_zstd("amb-1");
        let rep1 = store
            .flush_epoch(EpochBatch {
                finalized_number: 64,
                finalized_hash: B256::repeat_byte(0x11),
                finalized_state_root: B256::repeat_byte(0x22),
                subtrees: vec![(k1, b1.clone())],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rep1.manifest_seq, 1);
        assert_ne!(store.deployment_id(), B256::ZERO);
        let dep_id = store.deployment_id();

        // Case 2: PreconditionFailed (e.g., retry 412 after earlier attempt committed) -> treated as success!
        *amb.inject_after_commit.lock() =
            Some(StoreError::PreconditionFailed("412 on retry after commit".into()));
        let b2 = make_subtree_zstd("amb-2");
        let rep2 = store
            .flush_epoch(EpochBatch {
                finalized_number: 128,
                finalized_hash: B256::repeat_byte(0x33),
                finalized_state_root: B256::repeat_byte(0x44),
                subtrees: vec![(k1, b2.clone())],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rep2.manifest_seq, 2);
        assert_eq!(store.deployment_id(), dep_id);
        assert_eq!(store.get_subtree_zstd(&k1).unwrap().unwrap(), b2);
        assert_eq!(rep1.snapshot.manifest_seq, 1);
        assert_eq!(rep2.snapshot.manifest_seq, 2);
        assert_ne!(rep1.snapshot.subtree_ptr(&k1), rep2.snapshot.subtree_ptr(&k1));
    }

    #[test]
    fn non_monotonic_finalized_number_rejected() {
        let mem = Arc::new(MemObjectStore::new());
        let store = PackStore::new_sparse(mem, test_config());
        store
            .flush_epoch(EpochBatch {
                finalized_number: 128,
                finalized_hash: B256::repeat_byte(0xaa),
                finalized_state_root: B256::repeat_byte(0xbb),
                subtrees: vec![(SubtreeKey::Account(1), make_subtree_zstd("b128"))],
                ..Default::default()
            })
            .unwrap();

        let err = store
            .flush_epoch(EpochBatch {
                finalized_number: 64,
                finalized_hash: B256::repeat_byte(0xcc),
                finalized_state_root: B256::repeat_byte(0xdd),
                subtrees: vec![(SubtreeKey::Account(2), make_subtree_zstd("b64"))],
                ..Default::default()
            })
            .unwrap_err();
        assert!(matches!(err, StoreError::Backend(_)), "got {err:?}");
        assert_eq!(store.manifest().seq, 1);
    }

    #[test]
    fn streaming_bootstrap_upload_staged_pack_and_commit_bootstrap() {
        let mem = Arc::new(MemObjectStore::new());
        let cfg = test_config();
        let store = PackStore::new_sparse(mem.clone(), cfg.clone());

        let owner = B256::repeat_byte(0x55);
        let k_acc = SubtreeKey::Account(42);
        let k_stor = SubtreeKey::Storage { owner, depth: PackDepth::D3, prefix: 0x0abc };
        let b_acc = make_subtree_zstd("boot-acc");
        let b_stor = make_subtree_zstd("boot-stor");
        let code = Bytes::from_static(b"\x60\x00\x60\x00bytecode");
        let code_hash = keccak256(&code);
        let code_zstd = zstd::stream::encode_all(Cursor::new(code.as_ref()), 1).unwrap();

        // Build and upload staged mutable pack (id=1) + immutable pack (id=2).
        let mut mut_builder = PackBuilder::new(PackKind::Mutable, 1_000, 1);
        let (acc_off, acc_len) = mut_builder.push_blob(PackEntryKey::Subtree(k_acc), &b_acc).unwrap();
        let (st_off, st_len) = mut_builder.push_blob(PackEntryKey::Subtree(k_stor), &b_stor).unwrap();
        let (mut_bytes, mut_payload, _) = mut_builder.finish().unwrap();
        store.upload_staged_pack(1, mut_bytes).unwrap();

        let mut imm_builder = PackBuilder::new(PackKind::Immutable, 1_000, 1);
        let (c_off, c_len) = imm_builder
            .push_blob(PackEntryKey::Immutable { kind: ImmutableKind::Bytecode, hash: code_hash }, &code_zstd)
            .unwrap();
        let (imm_bytes, imm_payload, _) = imm_builder.finish().unwrap();
        store.upload_staged_pack(2, imm_bytes).unwrap();

        // Manifest must not exist until commit_bootstrap!
        assert!(matches!(mem.get_object(MANIFEST_KEY), Err(StoreError::NotFound(_))));

        let mut snap = FinalizedSnapshot::empty_authoritative();
        snap.set_subtree_ptr(k_acc, PackPtr { pack_id: 1, offset: acc_off, len: acc_len });
        snap.set_subtree_ptr(k_stor, PackPtr { pack_id: 1, offset: st_off, len: st_len });
        snap.set_immutable_ptr(
            ImmutableKind::Bytecode,
            code_hash,
            PackPtr { pack_id: 2, offset: c_off, len: c_len },
        );
        let meta = ContractMeta::new(PackDepth::D3, 1_000, 40_000);
        snap.set_contract_meta(owner, meta);
        let upper_path = Nibbles::from_nibbles_unchecked([0x01, 0x02]);
        let upper_val = Bytes::from_static(b"upper-stor-node");
        snap.set_upper_storage_node(owner, upper_path, Some(upper_val.clone()));

        let manifest = Manifest {
            seq: 1,
            deployment_id: B256::ZERO,
            finalized_number: 1_000,
            finalized_hash: B256::repeat_byte(0x10),
            finalized_state_root: B256::repeat_byte(0x20),
            latest_checkpoint_seq: None,
            next_pack_id: 3,
            active_packs: vec![
                PackMeta {
                    pack_id: 1,
                    total_bytes: mut_payload,
                    live_bytes: mut_payload,
                    kind: PackKind::Mutable,
                    retired_at_epoch: None,
                    retired_at_unix: 0,
                },
                PackMeta {
                    pack_id: 2,
                    total_bytes: imm_payload,
                    live_bytes: imm_payload,
                    kind: PackKind::Immutable,
                    retired_at_epoch: None,
                    retired_at_unix: 0,
                },
            ],
            packs_since_checkpoint: Vec::new(),
        };

        let committed = store.commit_bootstrap(manifest, snap).unwrap();
        let dep_id = store.deployment_id();
        assert!(!dep_id.is_zero(), "bootstrap must generate a non-zero CSPRNG deployment_id");
        assert_eq!(committed.manifest_seq, 1);
        assert_eq!(committed.finalized_number, 1_000);
        assert_eq!(store.manifest().latest_checkpoint_seq, Some(1));

        // Recover fresh PackStore from S3 and verify everything!
        let rec = PackStore::recover_sparse(mem, cfg).unwrap();
        assert_eq!(rec.deployment_id(), dep_id);
        assert_eq!(rec.get_subtree_zstd(&k_acc).unwrap().unwrap(), b_acc);
        assert_eq!(rec.get_subtree_zstd(&k_stor).unwrap().unwrap(), b_stor);
        assert_eq!(
            rec.get_immutable(ImmutableKind::Bytecode, &code_hash).unwrap().unwrap(),
            code
        );
        assert_eq!(rec.contract_meta(&owner), Some(meta));
        assert_eq!(rec.snapshot().upper_storage_node(&owner, &upper_path).unwrap(), Some(upper_val));
    }

    #[test]
    fn s3_concurrency_and_rps_pacing_and_single_range_get() {
        let mem = Arc::new(MemObjectStore::new());
        let delayed = Arc::new(FaultyStore::with_range_delay(mem.clone(), Duration::from_millis(15)));

        let mut cfg = test_config();
        cfg.s3.max_in_flight = 3;
        cfg.s3.max_rps = 0;

        let store = Arc::new(PackStore::new_sparse(delayed.clone(), cfg));
        let mut subtrees = Vec::new();
        for i in 0..12u32 {
            subtrees.push((SubtreeKey::Account(i), make_subtree_zstd(&format!("pace-{i}"))));
        }
        let imm = Bytes::from_static(b"paced-immutable-blob");
        let imm_hash = keccak256(&imm);
        store
            .flush_epoch(EpochBatch {
                finalized_number: 64,
                subtrees: subtrees.clone(),
                immutables: vec![(ImmutableKind::Bytecode, imm_hash, imm.clone())],
                ..Default::default()
            })
            .unwrap();

        // Reset get_count and verify strictly 1.0 get_range per hit, 0 per absent key.
        mem.get_count.store(0, Ordering::SeqCst);
        assert!(store.get_subtree_zstd(&SubtreeKey::Account(999), None).unwrap().is_none());
        assert_eq!(mem.get_count.load(Ordering::SeqCst), 0);
        assert_eq!(
            store.get_subtree_zstd(&SubtreeKey::Account(0), None).unwrap().unwrap(),
            subtrees[0].1
        );
        assert_eq!(mem.get_count.load(Ordering::SeqCst), 1);
        assert_eq!(
            store.get_immutable(ImmutableKind::Bytecode, &imm_hash, None).unwrap().unwrap(),
            imm
        );
        assert_eq!(mem.get_count.load(Ordering::SeqCst), 2);

        // Concurrent fan-out: 12 threads, capped strictly at max_in_flight = 3.
        delayed.max_observed_in_flight.store(0, Ordering::SeqCst);
        mem.get_count.store(0, Ordering::SeqCst);
        std::thread::scope(|s| {
            for i in 0..12u32 {
                let st = store.clone();
                let expected = subtrees[i as usize].1.clone();
                s.spawn(move || {
                    let got = st.get_subtree_zstd(&SubtreeKey::Account(i), None).unwrap().unwrap();
                    assert_eq!(got, expected);
                });
            }
        });
        assert_eq!(mem.get_count.load(Ordering::SeqCst), 12);
        let max_obs = delayed.max_observed_in_flight.load(Ordering::SeqCst);
        assert!(max_obs <= 3, "exceeded max_in_flight=3: observed {max_obs}");
        assert!(max_obs >= 2, "expected concurrent execution up to cap, observed {max_obs}");
        assert!(store.pacer_stats().peak_in_flight <= 3);
        assert_eq!(store.pacer_stats().in_flight, 0);

        // Token-bucket RPS pacing test: max_rps = 50 (burst = 5 tokens), 15 requests -> >= 150ms.
        let mut rps_cfg = test_config();
        rps_cfg.s3.max_in_flight = 16;
        rps_cfg.s3.max_rps = 50;
        let rps_store = PackStore::recover_sparse(mem.clone(), rps_cfg).unwrap();
        let start = Instant::now();
        for i in 0..15u32 {
            let got = rps_store.get_subtree_zstd(&SubtreeKey::Account(i % 12)).unwrap().unwrap();
            assert_eq!(got, subtrees[(i % 12) as usize].1);
        }
        let elapsed = start.elapsed();
        assert!(
            elapsed >= Duration::from_millis(150),
            "token bucket failed to pace 15 reqs at 50 rps (elapsed {elapsed:?})"
        );
    }

    #[test]
    fn paged_table_roundtrip_and_finalized_backend_trait() {
        use alloy_primitives::keccak256;
        let mem = Arc::new(MemObjectStore::new());
        let mut cfg = test_config();
        cfg.packs.checkpoint_every_epochs = 1;

        let store = PackStore::new(mem.clone(), cfg.clone());
        let k_acc = SubtreeKey::Account(0x0012_3456);
        let owner = B256::repeat_byte(0x77);
        let k_stor = SubtreeKey::Storage { owner, depth: PackDepth::D5, prefix: 0x0abcde };
        let b_acc = make_subtree_zstd("dense-acc");
        let b_stor = make_subtree_zstd("dense-stor");
        let meta = ContractMeta::new(PackDepth::D5, 12_000, 102_400);
        let imm = Bytes::from_static(b"dense-immutable");
        let imm_hash = keccak256(&imm);

        store
            .flush_epoch(EpochBatch {
                finalized_number: 64,
                subtrees: vec![(k_acc, b_acc.clone()), (k_stor, b_stor.clone())],
                immutables: vec![(ImmutableKind::Bytecode, imm_hash, imm.clone())],
                contract_meta_updates: vec![(owner, Some(meta))],
                ..Default::default()
            })
            .unwrap();

        let rec = PackStore::recover(mem, cfg).unwrap();
        let snap = rec.snapshot();
        let acc_ptr = snap.subtree_ptr(&k_acc);
        let imm_ptr = snap.immutable_ptr(ImmutableKind::Bytecode, &imm_hash);
        let backend: &dyn FinalizedBackend = &rec;
        assert_eq!(backend.get_subtree_zstd(&k_acc, None).unwrap().unwrap(), b_acc);
        assert_eq!(backend.get_subtree_zstd(&k_acc, Some(acc_ptr)).unwrap().unwrap(), b_acc);
        assert!(backend.get_subtree_zstd(&k_acc, Some(PackPtr::EMPTY)).unwrap().is_none());
        assert_eq!(backend.get_subtree_zstd(&k_stor, None).unwrap().unwrap(), b_stor);
        assert_eq!(
            backend.get_immutable(ImmutableKind::Bytecode, &imm_hash, Some(imm_ptr)).unwrap().unwrap(),
            imm
        );
        assert_eq!(backend.contract_meta(&owner), Some(meta));
        assert!(backend.get_subtree_zstd(&SubtreeKey::Account(0), None).unwrap().is_none());
    }

    #[test]
    fn streaming_checkpoint_elck_v1_upgrade_and_v2_roundtrip() {
        use alloy_primitives::keccak256;
        let dir = tempfile::tempdir().unwrap();
        let owner_a = keccak256(b"owner-a");
        let owner_b = keccak256(b"owner-b");
        let code_hash = keccak256(b"bytecode-1");
        let hdr_hash = keccak256(b"header-1");

        // Build a synthetic ELCK v1 checkpoint containing BOTH a D0 contract (owner_a)
        // and a D4 split contract (owner_b) in section 4, proving zero-downtime R2 upgrade.
        let mut raw_v1 = Vec::new();
        raw_v1.extend_from_slice(&2u32.to_le_bytes());
        for (prefix, ptr) in [
            (1u32, PackPtr { pack_id: 1, offset: 16, len: 100 }),
            (4096u32, PackPtr { pack_id: 1, offset: 116, len: 250 }),
        ] {
            raw_v1.extend_from_slice(&prefix.to_le_bytes());
            raw_v1.extend_from_slice(&encode_pack_ptr_bytes(ptr));
        }
        let mut stor_entries = vec![
            ((owner_a, PackDepth::D0, 0u32), PackPtr { pack_id: 2, offset: 16, len: 80 }),
            ((owner_b, PackDepth::D4, 0x00ff), PackPtr { pack_id: 2, offset: 186, len: 95 }),
            ((owner_b, PackDepth::D4, 0x1234), PackPtr { pack_id: 2, offset: 96, len: 90 }),
        ];
        stor_entries.sort_by_key(|((o, d, p), _)| (*o, *d, *p));
        raw_v1.extend_from_slice(&(stor_entries.len() as u32).to_le_bytes());
        for ((owner, depth, prefix), ptr) in &stor_entries {
            raw_v1.extend_from_slice(owner.as_slice());
            raw_v1.push(*depth as u8);
            raw_v1.extend_from_slice(&prefix.to_le_bytes());
            raw_v1.extend_from_slice(&encode_pack_ptr_bytes(*ptr));
        }
        let mut imm_entries = vec![
            ((ImmutableKind::Bytecode, code_hash), PackPtr { pack_id: 3, offset: 16, len: 42 }),
            ((ImmutableKind::Header, hdr_hash), PackPtr { pack_id: 3, offset: 58, len: 120 }),
        ];
        imm_entries.sort_by_key(|((k, h), _)| (*k as u8, *h));
        raw_v1.extend_from_slice(&(imm_entries.len() as u32).to_le_bytes());
        for ((kind, hash), ptr) in &imm_entries {
            raw_v1.push(*kind as u8);
            raw_v1.extend_from_slice(hash.as_slice());
            raw_v1.extend_from_slice(&encode_pack_ptr_bytes(*ptr));
        }
        raw_v1.extend_from_slice(&2u32.to_le_bytes());
        raw_v1.extend_from_slice(owner_a.as_slice());
        encode_contract_meta(&mut raw_v1, &ContractMeta::new(PackDepth::D0, 12, 80));
        raw_v1.extend_from_slice(owner_b.as_slice());
        let meta_b = ContractMeta::new(PackDepth::D4, 98_765_432_100, 123_456_789_000);
        encode_contract_meta(&mut raw_v1, &meta_b);
        raw_v1.extend_from_slice(&1u32.to_le_bytes());
        encode_nibbles(&mut raw_v1, &Nibbles::from_nibbles([1, 2, 3])).unwrap();
        encode_bytes(&mut raw_v1, &Bytes::from_static(b"ua-rlp")).unwrap();
        raw_v1.extend_from_slice(&1u32.to_le_bytes());
        raw_v1.extend_from_slice(owner_b.as_slice());
        encode_nibbles(&mut raw_v1, &Nibbles::from_nibbles([0xa])).unwrap();
        encode_bytes(&mut raw_v1, &Bytes::from_static(b"us-rlp-1")).unwrap();

        let comp_v1 = zstd::stream::encode_all(Cursor::new(raw_v1), 1).unwrap();
        let mut legacy_bytes = Vec::new();
        legacy_bytes.extend_from_slice(&CHECKPOINT_MAGIC);
        legacy_bytes.extend_from_slice(&CHECKPOINT_VERSION_V1.to_le_bytes());
        legacy_bytes.extend_from_slice(&0u16.to_le_bytes());
        legacy_bytes.extend_from_slice(&7u64.to_le_bytes());
        legacy_bytes.extend_from_slice(&(comp_v1.len() as u64).to_le_bytes());
        legacy_bytes.extend_from_slice(&comp_v1);
        let v1_digest = blake3::hash(&legacy_bytes);
        legacy_bytes.extend_from_slice(v1_digest.as_bytes());

        let legacy_path = dir.path().join("legacy_v1.ckpt");
        fs::write(&legacy_path, &legacy_bytes).unwrap();

        let dep_id = B256::repeat_byte(0x42);
        let idx_dir = dir.path().join("idx");
        let (snap, _active) =
            decode_checkpoint_file_to_disk_index(&legacy_path, 7, dep_id, &idx_dir, 2048).unwrap();

        assert!(snap.disk_index.is_some());
        assert_eq!(snap.storage_ptr_count().unwrap(), 3);
        assert_eq!(snap.immutable_ptr_count().unwrap(), 2);
        assert_eq!(snap.split_contract_count(), 1, "only D4 contract stored in split_contracts");
        assert_eq!(snap.contract_meta(&owner_a), Some(ContractMeta::new(PackDepth::D0, 1, 80)));
        assert_eq!(snap.contract_meta(&owner_b), Some(meta_b));
        assert_eq!(snap.account_ptr(4096), PackPtr { pack_id: 1, offset: 116, len: 250 });

        // 2. Streaming encode from disk-backed snapshot writes ELCK v2 -> decode_checkpoint_snapshot_bytes!
        let stream_path = dir.path().join("streamed_v2.ckpt");
        encode_checkpoint_snapshot_to_file(7, &snap, 1, &stream_path).unwrap();
        let streamed_bytes = fs::read(&stream_path).unwrap();
        assert_eq!(u16::from_le_bytes([streamed_bytes[4], streamed_bytes[5]]), CHECKPOINT_VERSION);
        let decoded = decode_checkpoint_snapshot_bytes(&streamed_bytes, 7).unwrap();

        assert_eq!(decoded.account_ptr(1), PackPtr { pack_id: 1, offset: 16, len: 100 });
        assert_eq!(decoded.account_ptr(4096), PackPtr { pack_id: 1, offset: 116, len: 250 });
        assert_eq!(decoded.storage_ptr_count().unwrap(), 3);
        assert_eq!(decoded.immutable_ptr_count().unwrap(), 2);
        assert_eq!(decoded.split_contract_count(), 1);
        assert_eq!(decoded.contract_meta(&owner_a), Some(ContractMeta::new(PackDepth::D0, 1, 80)));
        assert_eq!(decoded.contract_meta(&owner_b), Some(meta_b));

        // 3. In-place seq rewrite updates header + BLAKE3 trailer validly.
        rewrite_checkpoint_file_seq(&stream_path, 9).unwrap();
        let rewritten = fs::read(&stream_path).unwrap();
        let decoded9 = decode_checkpoint_snapshot_bytes(&rewritten, 9).unwrap();
        assert_eq!(decoded9.storage_ptr_count().unwrap(), 3);
        assert_eq!(decoded9.contract_meta(&owner_b), Some(meta_b));
    }

    #[test]
    fn account_ptrs_and_upper_tries_on_disk_survive_updates_restart_compaction_and_rebuild() {
        use alloy_primitives::keccak256;
        let dir = tempfile::tempdir().unwrap();
        let idx_dir = dir.path().join("idx");
        let mem = Arc::new(MemObjectStore::new());
        let mut cfg = test_config();
        cfg.packs.checkpoint_every_epochs = 2;

        let node = |tag: &str| Bytes::from(format!("node-{tag}").into_bytes());
        let path = |n: &[u8]| Nibbles::from_nibbles_unchecked(n);
        let (owner_a, owner_b, owner_c) =
            (keccak256(b"contract-a"), keccak256(b"contract-b"), keccak256(b"contract-c"));
        let (acct_lo, acct_hi) = (SubtreeKey::Account(7), SubtreeKey::Account(0x00ab_cdef));
        let acct_ptrs =
            |s: &PackStore<MemObjectStore>| (s.subtree_ptr(&acct_lo), s.subtree_ptr(&acct_hi));
        let epoch = |n: u8| EpochBatch {
            finalized_number: 100 + 32 * n as u64,
            finalized_hash: B256::repeat_byte(n),
            finalized_state_root: B256::repeat_byte(0x10 + n),
            ..Default::default()
        };

        // Epochs 1-2 (in-memory writer) end in checkpoint 2.
        let writer = PackStore::new_sparse(mem.clone(), cfg.clone());
        writer
            .flush_epoch(EpochBatch {
                subtrees: vec![
                    (acct_lo, make_subtree_zstd("acct-lo")),
                    (acct_hi, make_subtree_zstd("acct-hi")),
                ],
                upper_account_updates: vec![
                    (path(&[]), Some(node("root"))),
                    (path(&[1]), Some(node("1"))),
                    (path(&[1, 2]), Some(node("12"))),
                ],
                upper_storage_updates: vec![
                    ((owner_a, path(&[])), Some(node("a-root"))),
                    ((owner_a, path(&[3])), Some(node("a-3"))),
                    ((owner_b, path(&[])), Some(node("b-root"))),
                ],
                ..epoch(1)
            })
            .unwrap();
        assert_eq!(writer.flush_epoch(epoch(2)).unwrap().checkpoint_seq, Some(2));
        let mut want_account = writer.upper_account_snapshot();
        let mut want_storage = writer.upper_storage_snapshot();
        assert_eq!((want_account.len(), want_storage.len()), (3, 3));
        let ptrs_v1 = acct_ptrs(&writer);
        assert!(!ptrs_v1.0.is_empty() && !ptrs_v1.1.is_empty());

        // Cold rebuild from the checkpoint: every node is in a disk table, none in RAM.
        let rec = PackStore::recover_with_index_dir(mem.clone(), cfg.clone(), Some(&idx_dir)).unwrap();
        let pinned = rec.snapshot();
        assert!(pinned.upper_account.is_empty() && pinned.upper_storage.is_empty());
        assert!(pinned.accounts_overlay.is_empty() && pinned.accounts.live_count() == 0);
        assert_eq!(pinned.disk_index.as_ref().unwrap().upper_account.as_ref().unwrap().record_count(), 3);
        assert_eq!(pinned.disk_index.as_ref().unwrap().accounts.as_ref().unwrap().record_count(), 2);
        assert_eq!(acct_ptrs(&rec), ptrs_v1);
        assert_eq!(rec.upper_account_snapshot(), want_account);
        assert_eq!(rec.upper_storage_snapshot(), want_storage);
        assert_eq!(pinned.upper_account_node(&path(&[1, 2])).unwrap(), Some(node("12")));
        assert_eq!(pinned.upper_account_node(&path(&[1, 3])).unwrap(), None);

        // Epoch 3 changes, deletes and adds nodes and account pointers over the disk tables.
        rec.flush_epoch(EpochBatch {
            subtrees: vec![
                (acct_lo, make_subtree_zstd("acct-lo-v2")),
                (SubtreeKey::Account(256), make_subtree_zstd("acct-new")),
            ],
            deleted_subtrees: vec![acct_hi],
            upper_account_updates: vec![
                (path(&[1]), Some(node("1-v2"))),
                (path(&[1, 2]), None),
                (path(&[2]), Some(node("2"))),
            ],
            upper_storage_updates: vec![
                ((owner_a, path(&[3])), None),
                ((owner_b, path(&[])), Some(node("b-root-v2"))),
                ((owner_c, path(&[])), Some(node("c-root"))),
            ],
            ..epoch(3)
        })
        .unwrap();
        want_account.insert(path(&[1]), node("1-v2"));
        want_account.remove(&path(&[1, 2]));
        want_account.insert(path(&[2]), node("2"));
        want_storage.remove(&(owner_a, path(&[3])));
        want_storage.insert((owner_b, path(&[])), node("b-root-v2"));
        want_storage.insert((owner_c, path(&[])), node("c-root"));
        let live = rec.snapshot();
        let ptrs_v2 = acct_ptrs(&rec);
        assert!(!ptrs_v2.0.is_empty() && ptrs_v2.0 != ptrs_v1.0 && ptrs_v2.1.is_empty());
        assert_eq!((pinned.subtree_ptr(&acct_lo), pinned.subtree_ptr(&acct_hi)), ptrs_v1);
        assert_eq!(rec.upper_account_snapshot(), want_account);
        assert_eq!(rec.upper_storage_snapshot(), want_storage);
        assert_eq!(live.upper_account_node(&path(&[1, 2])).unwrap(), None);
        assert_eq!(live.upper_storage_node(&owner_a, &path(&[3])).unwrap(), None);
        assert_eq!(
            live.upper_storage_of(&owner_a).unwrap(),
            HashMap::from([(path(&[]), node("a-root"))])
        );
        assert_eq!(live.upper_storage_of(&owner_c).unwrap().len(), 1);
        // A view pinned before the epoch still reads the old nodes.
        assert_eq!(pinned.upper_account_node(&path(&[1, 2])).unwrap(), Some(node("12")));
        assert_eq!(pinned.upper_storage_node(&owner_a, &path(&[3])).unwrap(), Some(node("a-3")));

        // Warm restart replays epoch 3 over the same disk tables.
        let warm = PackStore::recover_with_index_dir(mem.clone(), cfg.clone(), Some(&idx_dir)).unwrap();
        assert_eq!(acct_ptrs(&warm), ptrs_v2);
        assert_eq!(warm.upper_account_snapshot(), want_account);
        assert_eq!(warm.upper_storage_snapshot(), want_storage);

        // Epoch 4 brings back a deleted node, empties a contract, then writes checkpoint 4
        // from disk + overlay and compacts both into new tables.
        let r4 = rec
            .flush_epoch(EpochBatch {
                upper_account_updates: vec![(path(&[1, 2]), Some(node("12-v2")))],
                upper_storage_updates: vec![((owner_b, path(&[])), None)],
                ..epoch(4)
            })
            .unwrap();
        want_account.insert(path(&[1, 2]), node("12-v2"));
        want_storage.remove(&(owner_b, path(&[])));
        assert_eq!(r4.checkpoint_seq, Some(4));
        assert!(r4.snapshot.upper_storage_of(&owner_b).unwrap().is_empty());
        assert!(r4.snapshot.upper_account.is_empty() && r4.snapshot.upper_storage.is_empty());
        assert!(r4.snapshot.accounts_overlay.is_empty());
        assert_eq!(r4.snapshot.disk_index.as_ref().unwrap().accounts.as_ref().unwrap().record_count(), 2);
        assert_eq!(acct_ptrs(&rec), ptrs_v2);
        assert_eq!(rec.upper_account_snapshot(), want_account);
        assert_eq!(rec.upper_storage_snapshot(), want_storage);

        // Warm restart from the tables that compaction wrote (1 GET: the manifest).
        let gets = mem.get_count.load(Ordering::Relaxed);
        let warm = PackStore::recover_with_index_dir(mem.clone(), cfg.clone(), Some(&idx_dir)).unwrap();
        assert_eq!(mem.get_count.load(Ordering::Relaxed) - gets, 1);
        assert_eq!(acct_ptrs(&warm), ptrs_v2);
        assert_eq!(warm.upper_account_snapshot(), want_account);
        assert_eq!(warm.upper_storage_snapshot(), want_storage);

        // Checkpoint 4 decodes to the same tries in memory and into a fresh disk index.
        let in_memory = PackStore::recover_sparse(mem.clone(), cfg.clone()).unwrap();
        assert_eq!(acct_ptrs(&in_memory), ptrs_v2);
        assert_eq!(in_memory.upper_account_snapshot(), want_account);
        assert_eq!(in_memory.upper_storage_snapshot(), want_storage);
        let rebuilt_dir = dir.path().join("idx2");
        let rebuilt = PackStore::recover_with_index_dir(mem.clone(), cfg.clone(), Some(&rebuilt_dir)).unwrap();
        assert!(rebuilt.snapshot().upper_account.is_empty());
        assert_eq!(acct_ptrs(&rebuilt), ptrs_v2);
        assert_eq!(
            rebuilt.subtree_ptr(&SubtreeKey::Account(256)),
            rec.subtree_ptr(&SubtreeKey::Account(256))
        );
        assert!(!rebuilt.subtree_ptr(&SubtreeKey::Account(256)).is_empty());
        assert_eq!(rebuilt.upper_account_snapshot(), want_account);
        assert_eq!(rebuilt.upper_storage_snapshot(), want_storage);

        // A table whose trailer does not match is not trusted on restart: the index is
        // rebuilt from S3 (damage inside a node is caught by that node's own checksum).
        let table = rebuilt_dir.join(&load_active_meta(&rebuilt_dir).unwrap().upper_account_file);
        drop(rebuilt);
        let mut bytes = fs::read(&table).unwrap();
        *bytes.last_mut().unwrap() ^= 0xff;
        fs::write(&table, &bytes).unwrap();
        let healed = PackStore::recover_with_index_dir(mem.clone(), cfg, Some(&rebuilt_dir)).unwrap();
        assert_eq!(healed.upper_account_snapshot(), want_account);
        assert_eq!(healed.upper_storage_snapshot(), want_storage);
    }

    #[test]
    fn disk_index_warm_restart_mismatch_rebuild_and_pinned_compaction_isolation() {
        use alloy_primitives::keccak256;
        let dir = tempfile::tempdir().unwrap();
        let idx_dir = dir.path().join("idx");
        let mem = Arc::new(MemObjectStore::new());
        let mut cfg = test_config();
        cfg.packs.checkpoint_every_epochs = 2;

        let owner_a = keccak256(b"contract-a");
        let owner_b = keccak256(b"contract-b");
        let k_a0 = SubtreeKey::Storage { owner: owner_a, depth: PackDepth::D0, prefix: 0 };
        let k_b0 = SubtreeKey::Storage { owner: owner_b, depth: PackDepth::D1, prefix: 0 };
        let k_b1 = SubtreeKey::Storage { owner: owner_b, depth: PackDepth::D1, prefix: 1 };
        let code1 = Bytes::from_static(b"code-v1");
        let code1_hash = keccak256(&code1);

        // Build initial state through epoch 2 (triggers checkpoint seq=2).
        let writer = PackStore::new_sparse(mem.clone(), cfg.clone());
        writer
            .flush_epoch(EpochBatch {
                finalized_number: 100,
                finalized_hash: B256::repeat_byte(0x01),
                finalized_state_root: B256::repeat_byte(0x11),
                subtrees: vec![
                    (k_a0, make_subtree_zstd("a0-v1")),
                    (k_b0, make_subtree_zstd("b0-v1")),
                ],
                immutables: vec![(ImmutableKind::Bytecode, code1_hash, code1.clone())],
                contract_meta_updates: vec![
                    (owner_a, Some(ContractMeta::new(PackDepth::D0, 5, 100))),
                    (owner_b, Some(ContractMeta::new(PackDepth::D1, 50, 500))),
                ],
                ..Default::default()
            })
            .unwrap();
        let r2 = writer
            .flush_epoch(EpochBatch {
                finalized_number: 132,
                finalized_hash: B256::repeat_byte(0x02),
                finalized_state_root: B256::repeat_byte(0x12),
                subtrees: vec![(k_b1, make_subtree_zstd("b1-v1"))],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(r2.checkpoint_seq, Some(2));

        // 1. Cold recover with idx_dir downloads manifest.json + checkpoints/00000002.ckpt (2 GETs).
        let gets_before_cold = mem.get_count.load(Ordering::Relaxed);
        let rec1 = PackStore::recover_with_index_dir(mem.clone(), cfg.clone(), Some(&idx_dir)).unwrap();
        assert_eq!(mem.get_count.load(Ordering::Relaxed) - gets_before_cold, 2);
        assert!(rec1.snapshot().disk_index.is_some());
        assert_eq!(rec1.storage_ptrs_for_contract(&owner_b).len(), 2);

        // 2. Warm restart against same idx_dir skips R2 checkpoint download (ONLY 1 GET for manifest.json!).
        let gets_before_warm = mem.get_count.load(Ordering::Relaxed);
        let rec2 = PackStore::recover_with_index_dir(mem.clone(), cfg.clone(), Some(&idx_dir)).unwrap();
        assert_eq!(mem.get_count.load(Ordering::Relaxed) - gets_before_warm, 1);
        assert_eq!(rec2.snapshot().contract_meta(&owner_a).unwrap().depth, PackDepth::D0);
        assert_eq!(rec2.snapshot().contract_meta(&owner_b).unwrap().depth, PackDepth::D1);
        assert_eq!(rec2.snapshot().immutable_ptr(ImmutableKind::Bytecode, &code1_hash), rec1.snapshot().immutable_ptr(ImmutableKind::Bytecode, &code1_hash));

        // 3. Deployment ID mismatch in active.meta forces clean rebuild from S3.
        let mut bad_meta = load_active_meta(&idx_dir).unwrap();
        bad_meta.deployment_id = B256::repeat_byte(0xff);
        save_active_meta(&idx_dir, &bad_meta).unwrap();
        let gets_before_rebuild = mem.get_count.load(Ordering::Relaxed);
        let rec3 = PackStore::recover_with_index_dir(mem.clone(), cfg.clone(), Some(&idx_dir)).unwrap();
        assert_eq!(mem.get_count.load(Ordering::Relaxed) - gets_before_rebuild, 2);
        assert_eq!(
            load_active_meta(&idx_dir).unwrap().deployment_id,
            rec3.deployment_id()
        );

        // 4. Pin snapshot at gen 2 (seq=2), then apply tombstones + updates + compact at seq=4!
        let pinned_v2 = rec3.snapshot();
        let gen2_files: Vec<PathBuf> = pinned_v2
            .disk_index
            .as_ref()
            .unwrap()
            .owned_files()
            .to_vec();
        let orig_a0_ptr = pinned_v2.subtree_ptr(&k_a0);
        assert!(!orig_a0_ptr.is_empty());

        // Epoch 3 (overlay delta + tombstone deleting k_a0 and owner_a contract_meta).
        let r3 = rec3
            .flush_epoch(EpochBatch {
                finalized_number: 164,
                finalized_hash: B256::repeat_byte(0x03),
                finalized_state_root: B256::repeat_byte(0x13),
                deleted_subtrees: vec![k_a0],
                contract_meta_updates: vec![
                    (owner_a, None),
                    (owner_b, Some(ContractMeta::new(PackDepth::D2, 500, 5_000))),
                ],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(r3.checkpoint_seq, None);
        // Live snapshot sees tombstones; pinned_v2 STILL sees original values!
        assert!(r3.snapshot.subtree_ptr(&k_a0).is_empty());
        assert_eq!(r3.snapshot.contract_meta(&owner_a), None);
        assert_eq!(r3.snapshot.contract_meta(&owner_b).unwrap().depth, PackDepth::D2);
        assert_eq!(pinned_v2.subtree_ptr(&k_a0), orig_a0_ptr);
        assert_eq!(pinned_v2.contract_meta(&owner_a).unwrap().depth, PackDepth::D0);
        assert_eq!(pinned_v2.contract_meta(&owner_b).unwrap().depth, PackDepth::D1);

        // Epoch 4 triggers streaming checkpoint encode + NVMe compaction to gen 4!
        let k_b2 = SubtreeKey::Storage { owner: owner_b, depth: PackDepth::D2, prefix: 0x05 };
        let r4 = rec3
            .flush_epoch(EpochBatch {
                finalized_number: 196,
                finalized_hash: B256::repeat_byte(0x04),
                finalized_state_root: B256::repeat_byte(0x14),
                subtrees: vec![(k_b2, make_subtree_zstd("b2-v2"))],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(r4.checkpoint_seq, Some(4));
        assert!(r4.snapshot.storage_overlay.is_empty(), "overlays compacted away");
        assert!(r4.snapshot.immutables_overlay.is_empty());
        assert_eq!(r4.snapshot.disk_index.as_ref().unwrap().checkpoint_seq, 4);

        // While pinned_v2 is still alive, gen 2 files stay readable and untouched!
        for p in &gen2_files {
            assert!(p.exists(), "gen 2 file {} unlinked prematurely", p.display());
        }
        assert_eq!(pinned_v2.subtree_ptr(&k_a0), orig_a0_ptr);
        assert_eq!(pinned_v2.contract_meta(&owner_a).unwrap().depth, PackDepth::D0);

        // Live gen 4 sees compacted state cleanly.
        assert!(r4.snapshot.subtree_ptr(&k_a0).is_empty());
        assert!(!r4.snapshot.subtree_ptr(&k_b2).is_empty());
        assert_eq!(r4.snapshot.contract_meta(&owner_a), None);
        assert_eq!(r4.snapshot.contract_meta(&owner_b).unwrap().depth, PackDepth::D2);

        // Drop all references to gen 2 (rec1, rec2, r3, pinned_v2) -> gen 2 files unlinked!
        drop(rec1);
        drop(rec2);
        drop(r3);
        drop(pinned_v2);
        for p in &gen2_files {
            assert!(!p.exists(), "superseded gen 2 file {} was not cleaned up", p.display());
        }
        // Gen 4 files remain alive and warm-restart cleanly!
        let rec4 = PackStore::recover_with_index_dir(mem.clone(), cfg, Some(&idx_dir)).unwrap();
        assert_eq!(rec4.snapshot().contract_meta(&owner_a), None);
        assert_eq!(rec4.snapshot().contract_meta(&owner_b).unwrap().depth, PackDepth::D2);
        assert!(!rec4.snapshot().subtree_ptr(&k_b2).is_empty());
    }

    #[test]
    fn orphan_pack_and_manifest_gallop_past_more_than_64_orphans() {
        let mem = Arc::new(MemObjectStore::new());
        // Pre-populate 120 orphan packs and 100 orphan versioned manifests (far past the old 64 cap!).
        for pid in 1..=120u32 {
            mem.put_object(&pack_key(pid), b"orphan-pack".to_vec()).unwrap();
        }
        for seq in 1..=100u64 {
            mem.put_object(&versioned_manifest_key(seq), b"{}".to_vec()).unwrap();
        }

        let mut cfg = test_config();
        cfg.packs.checkpoint_every_epochs = 1;
        let store = PackStore::new_sparse(mem.clone(), cfg.clone());

        let k = SubtreeKey::Account(7);
        let blob = make_subtree_zstd("past-120-orphans");
        let rep = store
            .flush_epoch(EpochBatch {
                finalized_number: 64,
                finalized_hash: B256::repeat_byte(0x01),
                finalized_state_root: B256::repeat_byte(0x02),
                subtrees: vec![(k, blob.clone())],
                ..Default::default()
            })
            .unwrap();

        assert_eq!(rep.mutable_pack_id, Some(121));
        assert_eq!(rep.manifest_seq, 101);
        assert_eq!(rep.checkpoint_seq, Some(101));
        // Because `versioned_manifest_key(seq)` was probed BEFORE checkpoint upload,
        // NO orphan checkpoints were uploaded at seq 1..=100!
        assert!(matches!(mem.head_len(&checkpoint_key(1)), Err(StoreError::NotFound(_))));
        assert!(matches!(mem.head_len(&checkpoint_key(100)), Err(StoreError::NotFound(_))));
        assert!(mem.head_len(&checkpoint_key(101)).is_ok());

        // Recovery from S3 succeeds cleanly.
        let rec = PackStore::recover_sparse(mem, cfg).unwrap();
        assert_eq!(rec.manifest().seq, 101);
        assert_eq!(rec.get_subtree_zstd(&k).unwrap().unwrap(), blob);
    }

    #[test]
    fn csprng_deployment_id_gc_wall_clock_grace_and_zero_byte_pack_gc() {
        // 1. Two independent bootstraps of the exact same anchor block must get distinct deployment_ids.
        let cfg = test_config();
        let mem_a = Arc::new(MemObjectStore::new());
        let mem_b = Arc::new(MemObjectStore::new());
        let sa = PackStore::new_sparse(mem_a, cfg.clone());
        let sb = PackStore::new_sparse(mem_b, cfg.clone());
        let batch = EpochBatch {
            finalized_number: 100,
            finalized_hash: B256::repeat_byte(0xaa),
            finalized_state_root: B256::repeat_byte(0xbb),
            subtrees: vec![(SubtreeKey::Account(1), make_subtree_zstd("same-anchor"))],
            ..Default::default()
        };
        sa.flush_epoch(batch.clone()).unwrap();
        sb.flush_epoch(batch).unwrap();
        assert!(!sa.deployment_id().is_zero());
        assert!(!sb.deployment_id().is_zero());
        assert_ne!(sa.deployment_id(), sb.deployment_id());

        // 2. Legacy PackMeta JSON without `retired_at_unix` deserializes cleanly with default 0.
        let legacy_json =
            r#"{"pack_id":7,"total_bytes":100,"live_bytes":50,"kind":"Mutable","retired_at_epoch":null}"#;
        let parsed: PackMeta = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(parsed.pack_id, 7);
        assert_eq!(parsed.retired_at_unix, 0);

        // 3. Wall-clock GC grace holds back deletion even after `gc_delete_delay_epochs` elapses.
        let mem_grace = Arc::new(MemObjectStore::new());
        let mut gcfg = test_config();
        gcfg.packs.checkpoint_every_epochs = 1;
        gcfg.packs.gc_delete_delay_epochs = 1;
        gcfg.packs.gc_min_pack_mib = 0;
        let store_grace = PackStore::new_sparse(mem_grace.clone(), gcfg.clone()).with_gc_grace_secs(600);
        let k1 = SubtreeKey::Account(1);
        store_grace
            .flush_epoch(EpochBatch {
                finalized_number: 10,
                subtrees: vec![(k1, make_subtree_zstd("v1"))],
                ..Default::default()
            })
            .unwrap();
        // Epoch 2 overwrites k1 -> pack 1 has live_bytes == 0 and is retired with retired_at_unix > 0.
        let r2 = store_grace
            .flush_epoch(EpochBatch {
                finalized_number: 20,
                subtrees: vec![(k1, make_subtree_zstd("v2"))],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(r2.gc_rewritten_packs, vec![1]);
        assert!(store_grace
            .manifest()
            .active_packs
            .iter()
            .find(|m| m.pack_id == 1)
            .unwrap()
            .retired_at_unix
            > 0);
        // Epoch 3 (delay=1 satisfied, but 600s grace NOT elapsed) -> pack 1 MUST NOT be deleted yet!
        let r3 = store_grace
            .flush_epoch(EpochBatch { finalized_number: 30, ..Default::default() })
            .unwrap();
        assert!(r3.gc_deleted_packs.is_empty());
        assert!(mem_grace.head_len(&pack_key(1)).is_ok());

        // 4. A `total_bytes == 0` metadata-only mutable pack IS retired & deleted once checkpointed.
        let mem_zero = Arc::new(MemObjectStore::new());
        let store_zero = PackStore::new_sparse(mem_zero.clone(), gcfg);
        let r_meta = store_zero
            .flush_epoch(EpochBatch {
                finalized_number: 10,
                contract_meta_updates: vec![(
                    B256::repeat_byte(0x42),
                    Some(ContractMeta::new(PackDepth::D0, 1, 64)),
                )],
                ..Default::default()
            })
            .unwrap();
        let meta_pid = r_meta.mutable_pack_id.unwrap();
        assert_eq!(store_zero.manifest().active_packs[0].total_bytes, 0);
        // Epoch 1 checkpointed -> meta_pid is no longer in `packs_since_checkpoint`, so epoch 2 retires it.
        let r_retire = store_zero
            .flush_epoch(EpochBatch { finalized_number: 20, ..Default::default() })
            .unwrap();
        assert_eq!(r_retire.gc_rewritten_packs, vec![meta_pid]);
        // Epoch 3 deletes retired zero-byte pack.
        let r_del = store_zero
            .flush_epoch(EpochBatch { finalized_number: 30, ..Default::default() })
            .unwrap();
        assert_eq!(r_del.gc_deleted_packs, vec![meta_pid]);
        assert!(matches!(mem_zero.head_len(&pack_key(meta_pid)), Err(StoreError::NotFound(_))));
    }
}
