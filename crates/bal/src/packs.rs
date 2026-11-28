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
use crate::store::{FinalizedBackend, FinalizedSnapshot, ImmutableKind, ObjectStore, StoreError};
use alloy_primitives::{keccak256, Bytes, B256};
use alloy_trie::Nibbles;
use parking_lot::{Condvar, Mutex, RwLock};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::io::Cursor;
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
/// Current checkpoint wire format version.
pub const CHECKPOINT_VERSION: u16 = 1;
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

/// Builder for encoding an immutable `ELPK` v1 pack file.
pub struct PackBuilder {
    kind: PackKind,
    epoch_block: u64,
    zstd_level: i32,
    buf: Vec<u8>,
    entries: Vec<PackFooterEntry>,
    contract_meta_updates: Vec<(B256, Option<ContractMeta>)>,
    upper_account_updates: Vec<(Nibbles, Option<Bytes>)>,
    upper_storage_updates: Vec<((B256, Nibbles), Option<Bytes>)>,
    payload_bytes: u64,
}

impl PackBuilder {
    pub fn new(kind: PackKind, epoch_block: u64, zstd_level: i32) -> Self {
        let mut buf = Vec::with_capacity(PACK_HEADER_LEN);
        buf.extend_from_slice(&PACK_MAGIC);
        buf.extend_from_slice(&PACK_VERSION.to_le_bytes());
        buf.extend_from_slice(&(kind as u16).to_le_bytes());
        buf.extend_from_slice(&epoch_block.to_le_bytes());
        Self {
            kind,
            epoch_block,
            zstd_level,
            buf,
            entries: Vec::new(),
            contract_meta_updates: Vec::new(),
            upper_account_updates: Vec::new(),
            upper_storage_updates: Vec::new(),
            payload_bytes: 0,
        }
    }

    /// Append a non-empty blob and return its `(offset, len)` inside the pack.
    pub fn push_blob(&mut self, key: PackEntryKey, blob: &[u8]) -> Result<(u32, u32), StoreError> {
        validate_entry_key(self.kind, &key)?;
        if blob.is_empty() {
            return Err(StoreError::Backend(
                "cannot push empty blob into pack (len=0 is reserved for tombstones)".into(),
            ));
        }
        let offset_u64 = self.buf.len() as u64;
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
        self.buf.extend_from_slice(blob);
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
    /// Returns `(pack_bytes, payload_bytes, entries)`.
    pub fn finish(mut self) -> Result<(Vec<u8>, u64, Vec<PackFooterEntry>), StoreError> {
        let footer_raw = encode_footer_raw(
            &self.entries,
            &self.contract_meta_updates,
            &self.upper_account_updates,
            &self.upper_storage_updates,
        )?;
        let footer_zstd = zstd::stream::encode_all(Cursor::new(footer_raw), self.zstd_level)
            .map_err(|e| StoreError::Backend(format!("zstd encode pack footer: {e}")))?;

        let footer_offset = self.buf.len() as u64;
        let footer_len = u32::try_from(footer_zstd.len())
            .map_err(|_| StoreError::Backend("compressed pack footer exceeds u32::MAX".into()))?;
        let blake3_footer = *blake3::hash(&footer_zstd).as_bytes();

        self.buf.extend_from_slice(&footer_zstd);
        // 48-byte trailer: [footer_offset: u64][footer_len: u32][reserved: u32][blake3_footer: 32 B]
        self.buf.extend_from_slice(&footer_offset.to_le_bytes());
        self.buf.extend_from_slice(&footer_len.to_le_bytes());
        self.buf.extend_from_slice(&0u32.to_le_bytes());
        self.buf.extend_from_slice(&blake3_footer);

        // Self-check invariant in debug builds.
        debug_assert_eq!(self.buf.len() as u64, footer_offset + footer_len as u64 + PACK_TRAILER_LEN as u64);
        let _ = self.epoch_block;
        Ok((self.buf, self.payload_bytes, self.entries))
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
}

impl PackMeta {
    /// Fraction of payload bytes in this pack that are still referenced.
    pub fn live_ratio(&self) -> f64 {
        if self.total_bytes == 0 {
            1.0
        } else {
            (self.live_bytes as f64) / (self.total_bytes as f64)
        }
    }
}

/// Compute the deterministic deployment stamp persisted in [`Manifest::deployment_id`].
pub fn compute_deployment_id(
    finalized_hash: B256,
    finalized_state_root: B256,
    finalized_number: u64,
) -> B256 {
    let mut buf = [0u8; 32 + 32 + 8];
    buf[0..32].copy_from_slice(finalized_hash.as_slice());
    buf[32..64].copy_from_slice(finalized_state_root.as_slice());
    buf[64..72].copy_from_slice(&finalized_number.to_be_bytes());
    keccak256(buf)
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
// Checkpoint Wire Format
// ============================================================================

/// Decoded contents of a pointer-index + upper-trie checkpoint.
#[derive(Debug, Clone)]
pub struct CheckpointData {
    pub seq: u64,
    pub accounts: Vec<(u32, PackPtr)>,
    pub storage: Vec<((B256, PackDepth, u32), PackPtr)>,
    pub immutables: Vec<((ImmutableKind, B256), PackPtr)>,
    pub contract_meta: Vec<(B256, ContractMeta)>,
    pub upper_account: Vec<(Nibbles, Bytes)>,
    pub upper_storage: Vec<((B256, Nibbles), Bytes)>,
}

/// Encode a checkpoint with `ELCK` v1 header, zstd body, and 32-byte BLAKE3 trailer.
pub fn encode_checkpoint(data: &CheckpointData, zstd_level: i32) -> Result<Vec<u8>, StoreError> {
    let mut raw = Vec::new();
    raw.extend_from_slice(&u32_checked(data.accounts.len(), "checkpoint accounts")?.to_le_bytes());
    for &(prefix, ptr) in &data.accounts {
        raw.extend_from_slice(&prefix.to_le_bytes());
        encode_pack_ptr(&mut raw, ptr);
    }

    raw.extend_from_slice(&u32_checked(data.storage.len(), "checkpoint storage")?.to_le_bytes());
    for &((owner, depth, prefix), ptr) in &data.storage {
        raw.extend_from_slice(owner.as_slice());
        raw.push(depth as u8);
        raw.extend_from_slice(&prefix.to_le_bytes());
        encode_pack_ptr(&mut raw, ptr);
    }

    raw.extend_from_slice(
        &u32_checked(data.immutables.len(), "checkpoint immutables")?.to_le_bytes(),
    );
    for &((kind, hash), ptr) in &data.immutables {
        raw.push(kind as u8);
        raw.extend_from_slice(hash.as_slice());
        encode_pack_ptr(&mut raw, ptr);
    }

    raw.extend_from_slice(
        &u32_checked(data.contract_meta.len(), "checkpoint contract_meta")?.to_le_bytes(),
    );
    for &(owner, meta) in &data.contract_meta {
        raw.extend_from_slice(owner.as_slice());
        encode_contract_meta(&mut raw, &meta);
    }

    raw.extend_from_slice(
        &u32_checked(data.upper_account.len(), "checkpoint upper_account")?.to_le_bytes(),
    );
    for (nibbles, val) in &data.upper_account {
        encode_nibbles(&mut raw, nibbles)?;
        encode_bytes(&mut raw, val)?;
    }

    raw.extend_from_slice(
        &u32_checked(data.upper_storage.len(), "checkpoint upper_storage")?.to_le_bytes(),
    );
    for ((owner, nibbles), val) in &data.upper_storage {
        raw.extend_from_slice(owner.as_slice());
        encode_nibbles(&mut raw, nibbles)?;
        encode_bytes(&mut raw, val)?;
    }

    let compressed = zstd::stream::encode_all(Cursor::new(raw), zstd_level)
        .map_err(|e| StoreError::Backend(format!("zstd encode checkpoint: {e}")))?;

    let mut out = Vec::with_capacity(
        CHECKPOINT_HEADER_LEN + compressed.len() + CHECKPOINT_TRAILER_LEN,
    );
    out.extend_from_slice(&CHECKPOINT_MAGIC);
    out.extend_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&data.seq.to_le_bytes());
    out.extend_from_slice(&(compressed.len() as u64).to_le_bytes());
    out.extend_from_slice(&compressed);
    let digest = blake3::hash(&out);
    out.extend_from_slice(digest.as_bytes());
    Ok(out)
}

/// Decode and validate a checkpoint (`ELCK` v1, seq match, BLAKE3 checksum).
pub fn decode_checkpoint(bytes: &[u8], expected_seq: u64) -> Result<CheckpointData, StoreError> {
    if bytes.len() < CHECKPOINT_HEADER_LEN + CHECKPOINT_TRAILER_LEN {
        return Err(StoreError::Backend(format!(
            "checkpoint truncated ({} bytes)",
            bytes.len()
        )));
    }
    let body_end = bytes.len() - CHECKPOINT_TRAILER_LEN;
    let expected_hash = &bytes[body_end..];
    let actual_hash = blake3::hash(&bytes[..body_end]);
    if actual_hash.as_bytes() != expected_hash {
        return Err(StoreError::Backend("checkpoint BLAKE3 checksum mismatch".into()));
    }
    if bytes[0..4] != CHECKPOINT_MAGIC {
        return Err(StoreError::Backend("invalid checkpoint magic".into()));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != CHECKPOINT_VERSION {
        return Err(StoreError::Backend(format!(
            "unsupported checkpoint version {version}"
        )));
    }
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    if flags != 0 {
        return Err(StoreError::Backend(format!(
            "unsupported checkpoint flags {flags:#x}"
        )));
    }
    let seq = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    if seq != expected_seq {
        return Err(StoreError::Backend(format!(
            "checkpoint seq mismatch: expected {expected_seq}, got {seq}"
        )));
    }
    let compressed_len = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    let actual_compressed_len = (body_end - CHECKPOINT_HEADER_LEN) as u64;
    if compressed_len != actual_compressed_len {
        return Err(StoreError::Backend(format!(
            "checkpoint compressed_len mismatch: header {compressed_len}, actual {actual_compressed_len}"
        )));
    }

    let raw = crate::trie_util::decode_zstd_bounded(
        &bytes[CHECKPOINT_HEADER_LEN..body_end],
        8 * 1024 * 1024 * 1024,
        "checkpoint",
    )
    .map_err(StoreError::Backend)?;
    let mut r = BinReader::new(&raw);

    let acct_n = r.read_u32()? as usize;
    let mut accounts = Vec::with_capacity(acct_n.min(65_536));
    for _ in 0..acct_n {
        let prefix = r.read_u32()?;
        validate_subtree_key(&SubtreeKey::Account(prefix))?;
        let ptr = decode_pack_ptr(&mut r)?;
        accounts.push((prefix, ptr));
    }

    let stor_n = r.read_u32()? as usize;
    let mut storage = Vec::with_capacity(stor_n.min(65_536));
    for _ in 0..stor_n {
        let owner = r.read_b256()?;
        let depth = PackDepth::from_u8(r.read_u8()?).map_err(StoreError::Backend)?;
        let prefix = r.read_u32()?;
        validate_subtree_key(&SubtreeKey::Storage { owner, depth, prefix })?;
        let ptr = decode_pack_ptr(&mut r)?;
        storage.push(((owner, depth, prefix), ptr));
    }

    let imm_n = r.read_u32()? as usize;
    let mut immutables = Vec::with_capacity(imm_n.min(65_536));
    for _ in 0..imm_n {
        let kind = immutable_kind_from_u8(r.read_u8()?)?;
        let hash = r.read_b256()?;
        let ptr = decode_pack_ptr(&mut r)?;
        immutables.push(((kind, hash), ptr));
    }

    let meta_n = r.read_u32()? as usize;
    let mut contract_meta = Vec::with_capacity(meta_n.min(4096));
    for _ in 0..meta_n {
        let owner = r.read_b256()?;
        let meta = decode_contract_meta(&mut r)?;
        contract_meta.push((owner, meta));
    }

    let ua_n = r.read_u32()? as usize;
    let mut upper_account = Vec::with_capacity(ua_n.min(4096));
    for _ in 0..ua_n {
        let nibbles = decode_nibbles(&mut r)?;
        let val = decode_bytes(&mut r)?;
        upper_account.push((nibbles, val));
    }

    let us_n = r.read_u32()? as usize;
    let mut upper_storage = Vec::with_capacity(us_n.min(4096));
    for _ in 0..us_n {
        let owner = r.read_b256()?;
        let nibbles = decode_nibbles(&mut r)?;
        let val = decode_bytes(&mut r)?;
        upper_storage.push(((owner, nibbles), val));
    }

    r.ensure_eof("checkpoint")?;
    Ok(CheckpointData {
        seq,
        accounts,
        storage,
        immutables,
        contract_meta,
        upper_account,
        upper_storage,
    })
}

// ============================================================================
// Snapshot Helpers
// ============================================================================

struct PackStoreState {
    snapshot: Arc<FinalizedSnapshot>,
    manifest: Manifest,
    manifest_etag: Option<String>,
}

impl PackStoreState {
    fn empty(dense_accounts: bool) -> Self {
        Self {
            snapshot: Arc::new(FinalizedSnapshot::empty_authoritative(dense_accounts)),
            manifest: Manifest::default(),
            manifest_etag: None,
        }
    }
}

/// Build a canonical sorted [`CheckpointData`] directly from a [`FinalizedSnapshot`].
fn checkpoint_from_snapshot(seq: u64, snap: &FinalizedSnapshot) -> CheckpointData {
    let mut accounts = Vec::with_capacity(snap.accounts.live_count());
    snap.accounts.for_each_live(|prefix, ptr| accounts.push((prefix, ptr)));
    if !snap.accounts.is_dense() {
        accounts.sort_unstable_by_key(|(p, _)| *p);
    }

    let mut storage: Vec<((B256, PackDepth, u32), PackPtr)> = snap
        .storage
        .iter()
        .filter(|(_, ptr)| !ptr.is_empty())
        .map(|(&k, &ptr)| (k, ptr))
        .collect();
    storage.sort_unstable_by_key(|((o, d, p), _)| (*o, *d, *p));

    let mut immutables: Vec<((ImmutableKind, B256), PackPtr)> = snap
        .immutables
        .iter()
        .filter(|(_, ptr)| !ptr.is_empty())
        .map(|(&k, &ptr)| (k, ptr))
        .collect();
    immutables.sort_unstable_by_key(|((k, h), _)| (*k as u8, *h));

    let mut contract_meta: Vec<(B256, ContractMeta)> =
        snap.contract_meta.iter().map(|(&o, &m)| (o, m)).collect();
    contract_meta.sort_unstable_by_key(|(o, _)| *o);

    let mut upper_account: Vec<(Nibbles, Bytes)> =
        snap.upper_account.iter().map(|(p, b)| (*p, b.clone())).collect();
    upper_account.sort_by(|(a, _), (b, _)| a.cmp(b));

    let mut upper_storage: Vec<((B256, Nibbles), Bytes)> = Vec::new();
    for (&owner, inner) in &snap.upper_storage {
        for (path, val) in inner.iter() {
            upper_storage.push(((owner, *path), val.clone()));
        }
    }
    upper_storage.sort_by(|((ao, an), _), ((bo, bn), _)| ao.cmp(bo).then(an.cmp(bn)));

    CheckpointData {
        seq,
        accounts,
        storage,
        immutables,
        contract_meta,
        upper_account,
        upper_storage,
    }
}

/// Apply a batch of owner-keyed upper-storage updates to `snap`, delegating single-entry
/// updates to [`FinalizedSnapshot::apply_upper_storage_update`] and coalescing multi-entry
/// updates per owner to avoid O(N^2) inner-map cloning on large checkpoints or splits.
fn apply_upper_storage_batch(
    snap: &mut FinalizedSnapshot,
    updates: impl IntoIterator<Item = ((B256, Nibbles), Option<Bytes>)>,
) {
    let mut by_owner: HashMap<B256, Vec<(Nibbles, Option<Bytes>)>> = HashMap::new();
    for ((owner, path), val) in updates {
        by_owner.entry(owner).or_default().push((path, val));
    }
    for (owner, entries) in by_owner {
        if entries.len() == 1 {
            let (path, val) = entries.into_iter().next().unwrap();
            snap.apply_upper_storage_update(owner, path, val);
        } else {
            let mut inner = snap
                .upper_storage
                .get(&owner)
                .map(|a| (**a).clone())
                .unwrap_or_default();
            for (path, val) in entries {
                match val {
                    Some(bytes) => {
                        inner.insert(path, bytes);
                    }
                    None => {
                        inner.remove(&path);
                    }
                }
            }
            if inner.is_empty() {
                snap.upper_storage.remove(&owner);
            } else {
                snap.upper_storage.insert(owner, Arc::new(inner));
            }
        }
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
        let mut active = self.in_flight_mu.lock();
        while *active >= self.max_in_flight {
            self.slot_available.wait(&mut active);
        }
        *active += 1;
        let current = *active;
        drop(active);

        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.in_flight_now.store(current, Ordering::Relaxed);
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
        loop {
            let sleep_dur = {
                let mut tb = self.bucket.lock();
                let now = Instant::now();
                let elapsed = now.saturating_duration_since(tb.last_refill).as_secs_f64();
                if elapsed > 0.0 {
                    tb.tokens = (tb.tokens + elapsed * rate).min(tb.capacity);
                    tb.last_refill = now;
                }
                if tb.tokens >= 1.0 {
                    tb.tokens -= 1.0;
                    return;
                }
                Duration::from_secs_f64((1.0 - tb.tokens) / rate)
            };
            std::thread::sleep(sleep_dur);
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
            .field("gc_deleted_packs", &self.gc_deleted_packs)
            .field("snapshot_seq", &self.snapshot.manifest_seq)
            .finish()
    }
}

/// Direct-offset S3 pack store holding finalized state and RAM pointer tables.
pub struct PackStore<S: ObjectStore> {
    store: Arc<S>,
    config: OriginConfig,
    pacer: S3Pacer,
    state: RwLock<PackStoreState>,
    write_lock: Mutex<()>,
}

impl<S: ObjectStore> PackStore<S> {
    /// Create a fresh empty pack store using the production 201 MiB dense account table.
    pub fn new_dense(store: Arc<S>, config: OriginConfig) -> Self {
        Self::new_inner(store, config, true)
    }

    /// Create a fresh empty pack store using a sparse account table (ideal for fast unit tests).
    pub fn new_sparse(store: Arc<S>, config: OriginConfig) -> Self {
        Self::new_inner(store, config, false)
    }

    fn new_inner(store: Arc<S>, config: OriginConfig, dense_accounts: bool) -> Self {
        let pacer = S3Pacer::new(&config.s3);
        Self {
            store,
            config,
            pacer,
            state: RwLock::new(PackStoreState::empty(dense_accounts)),
            write_lock: Mutex::new(()),
        }
    }

    /// Recover full finalized state from S3 into a production dense account table:
    /// `manifest.json` → latest `checkpoints/<seq>.ckpt` → replay footers of `packs_since_checkpoint`
    /// (validating every header, trailer, and BLAKE3 checksum).
    pub fn recover(store: Arc<S>, config: OriginConfig) -> Result<Self, StoreError> {
        Self::recover_inner(store, config, true)
    }

    /// Same as [`PackStore::recover`], using a sparse account table for fast unit tests.
    pub fn recover_sparse(store: Arc<S>, config: OriginConfig) -> Result<Self, StoreError> {
        Self::recover_inner(store, config, false)
    }

    fn recover_inner(
        store: Arc<S>,
        config: OriginConfig,
        dense_accounts: bool,
    ) -> Result<Self, StoreError> {
        let manifest_obj = store.get_object(MANIFEST_KEY)?;
        let manifest: Manifest = serde_json::from_slice(&manifest_obj.bytes)
            .map_err(|e| StoreError::Backend(format!("parse {MANIFEST_KEY}: {e}")))?;

        let mut snap = FinalizedSnapshot::empty_authoritative(dense_accounts);

        if let Some(ckpt_seq) = manifest.latest_checkpoint_seq {
            let ckpt_obj = store.get_object(&checkpoint_key(ckpt_seq))?;
            let ckpt = decode_checkpoint(&ckpt_obj.bytes, ckpt_seq)?;
            for (prefix, ptr) in ckpt.accounts {
                snap.accounts.set(prefix, ptr);
            }
            for (k, ptr) in ckpt.storage {
                if !ptr.is_empty() {
                    snap.storage.insert(k, ptr);
                }
            }
            for (k, ptr) in ckpt.immutables {
                if !ptr.is_empty() {
                    snap.immutables.insert(k, ptr);
                }
            }
            for (owner, meta) in ckpt.contract_meta {
                snap.contract_meta.insert(owner, meta);
            }
            for (k, v) in ckpt.upper_account {
                snap.upper_account.insert(k, v);
            }
            apply_upper_storage_batch(
                &mut snap,
                ckpt.upper_storage.into_iter().map(|(k, v)| (k, Some(v))),
            );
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
                        if ptr.is_empty() {
                            snap.immutables.remove(&(kind, hash));
                        } else {
                            snap.immutables.insert((kind, hash), ptr);
                        }
                    }
                }
            }
            for (owner, meta) in footer.contract_meta_updates {
                match meta {
                    Some(m) => {
                        snap.contract_meta.insert(owner, m);
                    }
                    None => {
                        snap.contract_meta.remove(&owner);
                    }
                }
            }
            for (path, val) in footer.upper_account_updates {
                match val {
                    Some(b) => {
                        snap.upper_account.insert(path, b);
                    }
                    None => {
                        snap.upper_account.remove(&path);
                    }
                }
            }
            apply_upper_storage_batch(&mut snap, footer.upper_storage_updates);
        }

        snap.manifest_seq = manifest.seq;
        snap.finalized_number = manifest.finalized_number;
        snap.finalized_hash = manifest.finalized_hash;
        snap.finalized_state_root = manifest.finalized_state_root;
        snap.authoritative_ptrs = true;

        let pacer = S3Pacer::new(&config.s3);
        Ok(Self {
            store,
            config,
            pacer,
            state: RwLock::new(PackStoreState {
                snapshot: Arc::new(snap),
                manifest,
                manifest_etag: Some(manifest_obj.etag),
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
        self.state
            .read()
            .snapshot
            .upper_account
            .iter()
            .map(|(p, b)| (*p, b.clone()))
            .collect()
    }

    pub fn upper_storage_snapshot(&self) -> HashMap<(B256, Nibbles), Bytes> {
        let snap = self.snapshot();
        let mut out = HashMap::new();
        for (&owner, inner) in &snap.upper_storage {
            for (path, val) in inner.iter() {
                out.insert((owner, *path), val.clone());
            }
        }
        out
    }

    pub fn all_contract_meta(&self) -> HashMap<B256, ContractMeta> {
        self.state
            .read()
            .snapshot
            .contract_meta
            .iter()
            .map(|(&o, &m)| (o, m))
            .collect()
    }

    pub fn storage_ptrs_for_contract(&self, owner: &B256) -> Vec<(SubtreeKey, PackPtr)> {
        let snap = self.snapshot();
        snap.storage
            .iter()
            .filter_map(|(&(o, depth, prefix), &ptr)| {
                (o == *owner && !ptr.is_empty())
                    .then_some((SubtreeKey::Storage { owner: o, depth, prefix }, ptr))
            })
            .collect()
    }

    /// Return all live storage subtree pointers for `owner` matching `depth`.
    pub fn storage_ptrs_for_contract_at_depth(
        &self,
        owner: &B256,
        target_depth: PackDepth,
    ) -> Vec<(SubtreeKey, PackPtr)> {
        let snap = self.snapshot();
        snap.storage
            .iter()
            .filter_map(|(&(o, depth, prefix), &ptr)| {
                (o == *owner && depth == target_depth && !ptr.is_empty())
                    .then_some((SubtreeKey::Storage { owner: o, depth, prefix }, ptr))
            })
            .collect()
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
            manifest.deployment_id = compute_deployment_id(
                manifest.finalized_hash,
                manifest.finalized_state_root,
                manifest.finalized_number,
            );
        }

        snapshot.manifest_seq = seq;
        snapshot.finalized_number = manifest.finalized_number;
        snapshot.finalized_hash = manifest.finalized_hash;
        snapshot.finalized_state_root = manifest.finalized_state_root;
        snapshot.authoritative_ptrs = true;

        let ckpt_data = checkpoint_from_snapshot(seq, &snapshot);
        let ckpt_bytes = encode_checkpoint(&ckpt_data, self.config.packs.zstd_level)?;
        self.store.put_conditional(&checkpoint_key(seq), ckpt_bytes, None)?;

        let manifest_json = serde_json::to_vec_pretty(&manifest)
            .map_err(|e| StoreError::Backend(format!("serialize bootstrap manifest: {e}")))?;
        self.store
            .put_conditional(&versioned_manifest_key(seq), manifest_json.clone(), None)?;

        let new_etag = self.commit_manifest_cas(&manifest_json, None)?;

        let committed_snap = Arc::new(snapshot);
        {
            let mut st = self.state.write();
            st.snapshot = Arc::clone(&committed_snap);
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
    /// 6. Physically delete retired packs whose `gc_delete_delay_epochs` has elapsed.
    pub fn flush_epoch(&self, batch: EpochBatch) -> Result<EpochFlushReport, StoreError> {
        let _writer_guard = self.write_lock.lock();

        // Validate & deduplicate batch entries; reject overlapping write + delete for the same key.
        let deleted_set: HashSet<SubtreeKey> = batch.deleted_subtrees.into_iter().collect();
        let mut subtree_writes: Vec<(SubtreeKey, Vec<u8>)> = Vec::new();
        {
            let mut dedup: HashMap<SubtreeKey, Vec<u8>> = HashMap::new();
            for (k, v) in batch.subtrees {
                validate_subtree_key(&k)?;
                if deleted_set.contains(&k) {
                    return Err(StoreError::Backend(format!(
                        "EpochBatch contains overlapping write and delete for subtree {k:?}"
                    )));
                }
                dedup.insert(k, v);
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
        for (owner, meta) in batch.contract_meta_updates {
            meta_updates_map.insert(owner, meta);
        }
        let mut upper_acct_map: HashMap<Nibbles, Option<Bytes>> = HashMap::new();
        for (path, val) in batch.upper_account_updates {
            upper_acct_map.insert(path, val);
        }
        let mut upper_stor_map: HashMap<(B256, Nibbles), Option<Bytes>> = HashMap::new();
        for (key, val) in batch.upper_storage_updates {
            upper_stor_map.insert(key, val);
        }

        // Snapshot committed state in O(1) without holding the lock during S3 IO.
        let (prev_snapshot, prev_manifest, prev_etag) = {
            let st = self.state.read();
            (
                Arc::clone(&st.snapshot),
                st.manifest.clone(),
                st.manifest_etag.clone(),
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
        let mut new_immutables: Vec<(ImmutableKind, B256, Bytes)> = Vec::new();
        for (kind, hash, bytes) in batch.immutables {
            if !prev_snapshot.immutable_ptr(kind, &hash).is_empty() {
                continue;
            }
            if seen_imm.insert((kind, hash)) {
                new_immutables.push((kind, hash, bytes));
            }
        }

        // Identify GC-eligible mutable packs after accounting for this epoch's overwrites.
        // Tier A7: skip any pack still in `packs_since_checkpoint` so its tombstones,
        // contract metadata, and upper-trie updates are already durable in the latest checkpoint.
        // Still reclaim completely dead packs (`live_bytes == 0`) once they leave
        // `packs_since_checkpoint`, and bound total relocated bytes per epoch.
        const MAX_GC_RELOCATE_BYTES: u64 = 512 * 1024 * 1024;
        let min_pack_bytes = self.config.packs.gc_min_pack_mib.saturating_mul(1024 * 1024);
        let mut relocated_budget_used: u64 = 0;
        let mut gc_candidates: Vec<(u32, u64)> = Vec::new();
        for m in &staged_packs {
            if m.kind != PackKind::Mutable
                || m.retired_at_epoch.is_some()
                || m.total_bytes == 0
                || psc_set.contains(&m.pack_id)
            {
                continue;
            }
            let is_dead = m.live_bytes == 0;
            let below_ratio = m.total_bytes >= min_pack_bytes
                && (m.live_bytes as f64)
                    < (m.total_bytes as f64) * self.config.packs.gc_live_ratio;
            if is_dead {
                gc_candidates.push((m.pack_id, 0));
            } else if below_ratio
                && relocated_budget_used.saturating_add(m.live_bytes) <= MAX_GC_RELOCATE_BYTES
            {
                relocated_budget_used = relocated_budget_used.saturating_add(m.live_bytes);
                gc_candidates.push((m.pack_id, m.live_bytes));
            }
        }

        let new_seq = prev_manifest.seq + 1;
        let mut next_pack_id = prev_manifest.next_pack_id;

        // O(1) COW snapshot clone for staging this epoch's committed state.
        let mut next_snap = (*prev_snapshot).clone();

        // Step 1: Generational GC — stream each live candidate pack once and relocate surviving entries.
        let mut gc_relocated_subtrees: Vec<(SubtreeKey, Vec<u8>)> = Vec::new();
        let mut gc_rewritten_packs: Vec<u32> = Vec::new();
        let mut gc_relocated_entries: usize = 0;

        for (gc_pack_id, gc_live_bytes) in gc_candidates {
            if gc_live_bytes > 0 {
                let pack_obj = self.store.get_object(&pack_key(gc_pack_id))?;
                let decoded = decode_pack(pack_obj.bytes)?;
                if decoded.header.kind != PackKind::Mutable {
                    return Err(StoreError::Backend(format!(
                        "GC candidate pack {gc_pack_id} is not mutable"
                    )));
                }
                for entry in &decoded.footer.entries {
                    if let PackEntryKey::Subtree(sk) = entry.key {
                        if mutated_keys.contains(&sk) || entry.is_tombstone() {
                            continue;
                        }
                        let cur = prev_snapshot.subtree_ptr(&sk);
                        if cur.pack_id == gc_pack_id
                            && cur.offset == entry.offset
                            && cur.len == entry.len
                        {
                            let slice = decoded.entry_slice(entry).ok_or_else(|| {
                                StoreError::Backend(format!(
                                    "GC entry out of bounds in pack {gc_pack_id}"
                                ))
                            })?;
                            gc_relocated_subtrees.push((sk, slice.to_vec()));
                            gc_relocated_entries += 1;
                        }
                    }
                }
            }

            if let Some(meta) = staged_packs.iter_mut().find(|m| m.pack_id == gc_pack_id) {
                meta.retired_at_epoch = Some(new_seq);
                meta.live_bytes = 0;
            }
            gc_rewritten_packs.push(gc_pack_id);
        }

        // Apply metadata & upper-trie updates to the staged COW snapshot.
        for (&owner, &meta) in &meta_updates_map {
            match meta {
                Some(m) => {
                    next_snap.contract_meta.insert(owner, m);
                }
                None => {
                    next_snap.contract_meta.remove(&owner);
                }
            }
        }
        for (path, val) in &upper_acct_map {
            match val {
                Some(b) => {
                    next_snap.upper_account.insert(*path, b.clone());
                }
                None => {
                    next_snap.upper_account.remove(path);
                }
            }
        }
        apply_upper_storage_batch(
            &mut next_snap,
            upper_stor_map.iter().map(|(&k, v)| (k, v.clone())),
        );

        // Step 2: Build & upload mutable pack (if non-empty) using If-None-Match: *
        // so a fenced/zombie writer can NEVER overwrite a live writer's committed pack.
        let mut mutable_pack_id: Option<u32> = None;
        if !subtree_writes.is_empty()
            || !gc_relocated_subtrees.is_empty()
            || !effective_deletes.is_empty()
            || !meta_updates_map.is_empty()
            || !upper_acct_map.is_empty()
            || !upper_stor_map.is_empty()
        {
            let mut builder = PackBuilder::new(
                PackKind::Mutable,
                batch.finalized_number,
                self.config.packs.zstd_level,
            );
            let mut written_ptrs: Vec<(SubtreeKey, u32, u32)> = Vec::new();
            for (sk, blob) in subtree_writes.into_iter().chain(gc_relocated_subtrees) {
                let (offset, len) = builder.push_blob(PackEntryKey::Subtree(sk), &blob)?;
                written_ptrs.push((sk, offset, len));
            }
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

            let (pack_bytes, payload_bytes, _entries) = builder.finish()?;
            let pid = self.put_pack_unique(&mut next_pack_id, pack_bytes, prev_etag.as_deref())?;
            for (sk, offset, len) in written_ptrs {
                next_snap.set_subtree_ptr(sk, PackPtr { pack_id: pid, offset, len });
            }

            staged_packs.push(PackMeta {
                pack_id: pid,
                total_bytes: payload_bytes,
                live_bytes: payload_bytes,
                kind: PackKind::Mutable,
                retired_at_epoch: None,
            });
            staged_packs_since_ckpt.push(pid);
            mutable_pack_id = Some(pid);
        }

        // Step 3: Build & upload immutable pack (if new immutables exist) using If-None-Match: *.
        let mut immutable_pack_id: Option<u32> = None;
        if !new_immutables.is_empty() {
            let mut builder = PackBuilder::new(
                PackKind::Immutable,
                batch.finalized_number,
                self.config.packs.zstd_level,
            );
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

            let (pack_bytes, payload_bytes, _entries) = builder.finish()?;
            let pid = self.put_pack_unique(&mut next_pack_id, pack_bytes, prev_etag.as_deref())?;
            for (k, offset, len) in written_imm {
                next_snap.immutables.insert(k, PackPtr { pack_id: pid, offset, len });
            }

            staged_packs.push(PackMeta {
                pack_id: pid,
                total_bytes: payload_bytes,
                live_bytes: payload_bytes,
                kind: PackKind::Immutable,
                retired_at_epoch: None,
            });
            staged_packs_since_ckpt.push(pid);
            immutable_pack_id = Some(pid);
        }

        // Step 4: Identify retired packs whose delayed-delete window has elapsed.
        let psc_after: HashSet<u32> = staged_packs_since_ckpt.iter().copied().collect();
        let delay = self.config.packs.gc_delete_delay_epochs;
        let mut packs_to_delete: Vec<u32> = Vec::new();
        staged_packs.retain(|m| {
            if let Some(retired_at) = m.retired_at_epoch {
                if new_seq.saturating_sub(retired_at) >= delay && !psc_after.contains(&m.pack_id) {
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
            .map_or(new_seq, |c| new_seq.saturating_sub(c));
        let should_checkpoint = ckpt_every > 0 && epochs_since_ckpt >= ckpt_every;
        let mut cached_ckpt_data =
            should_checkpoint.then(|| checkpoint_from_snapshot(new_seq, &next_snap));
        let retired_this_epoch: HashSet<u32> = gc_rewritten_packs.iter().copied().collect();

        let deployment_id = if !prev_manifest.deployment_id.is_zero() {
            prev_manifest.deployment_id
        } else if prev_manifest.seq == 0 {
            compute_deployment_id(
                batch.finalized_hash,
                batch.finalized_state_root,
                batch.finalized_number,
            )
        } else {
            B256::ZERO
        };

        let (final_seq, new_manifest, manifest_json, checkpoint_seq) = {
            let mut seq = new_seq;
            let mut attempt = 0usize;
            loop {
                attempt += 1;
                if attempt > 64 {
                    return Err(StoreError::Backend(
                        "exceeded retry budget allocating unique manifest/checkpoint seq".into(),
                    ));
                }

                // Keep retired_at_epoch in sync if we bumped seq past an orphan.
                if seq != new_seq && !retired_this_epoch.is_empty() {
                    for m in &mut staged_packs {
                        if retired_this_epoch.contains(&m.pack_id) {
                            m.retired_at_epoch = Some(seq);
                        }
                    }
                }

                let mut latest_ckpt = prev_manifest.latest_checkpoint_seq;
                let mut psc_for_manifest = staged_packs_since_ckpt.clone();
                let mut ckpt_seq_out = None;

                if let Some(ref mut ckpt_data) = cached_ckpt_data {
                    ckpt_data.seq = seq;
                    let ckpt_bytes = encode_checkpoint(ckpt_data, self.config.packs.zstd_level)?;
                    match self.store.put_conditional(&checkpoint_key(seq), ckpt_bytes, None) {
                        Ok(_) => {
                            latest_ckpt = Some(seq);
                            psc_for_manifest.clear();
                            ckpt_seq_out = Some(seq);
                        }
                        Err(StoreError::PreconditionFailed(_)) => {
                            self.check_not_fenced(prev_etag.as_deref())?;
                            seq += 1;
                            continue;
                        }
                        Err(e) => return Err(e),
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
                    Ok(_) => break (seq, candidate, json, ckpt_seq_out),
                    Err(StoreError::PreconditionFailed(_)) => {
                        self.check_not_fenced(prev_etag.as_deref())?;
                        seq += 1;
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            }
        };

        let new_etag = self.commit_manifest_cas(&manifest_json, prev_etag.as_deref())?;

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
            st.manifest = new_manifest;
            st.manifest_etag = Some(new_etag);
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

        Ok(EpochFlushReport {
            manifest_seq: final_seq,
            mutable_pack_id,
            immutable_pack_id,
            checkpoint_seq,
            gc_rewritten_packs,
            gc_relocated_entries,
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

    /// Upload an immutable pack with `If-None-Match: *`. If the key already exists,
    /// check whether another writer advanced `manifest.json` (fail loudly with
    /// [`StoreError::PreconditionFailed`]); otherwise skip the dead orphan pack ID.
    fn put_pack_unique(
        &self,
        next_pack_id: &mut u32,
        pack_bytes: Vec<u8>,
        prev_etag: Option<&str>,
    ) -> Result<u32, StoreError> {
        for _ in 0..64 {
            let pid = *next_pack_id;
            *next_pack_id = pid
                .checked_add(1)
                .ok_or_else(|| StoreError::Backend("pack_id u32 overflow".into()))?;
            match self.store.put_conditional(&pack_key(pid), pack_bytes.clone(), None) {
                Ok(_) => return Ok(pid),
                Err(StoreError::PreconditionFailed(_)) => {
                    self.check_not_fenced(prev_etag)?;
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

fn encode_pack_ptr(out: &mut Vec<u8>, ptr: PackPtr) {
    out.extend_from_slice(&ptr.pack_id.to_le_bytes());
    out.extend_from_slice(&ptr.offset.to_le_bytes());
    out.extend_from_slice(&ptr.len.to_le_bytes());
}

fn decode_pack_ptr(r: &mut BinReader<'_>) -> Result<PackPtr, StoreError> {
    let pack_id = r.read_u32()?;
    let offset = r.read_u32()?;
    let len = r.read_u32()?;
    if (pack_id == 0 && (offset != 0 || len != 0)) || (pack_id != 0 && len == 0) {
        return Err(StoreError::Backend(format!(
            "corrupt PackPtr in checkpoint: pack_id={pack_id} offset={offset} len={len}"
        )));
    }
    Ok(PackPtr { pack_id, offset, len })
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

        let mut snap = FinalizedSnapshot::empty_authoritative(false);
        snap.set_subtree_ptr(k_acc, PackPtr { pack_id: 1, offset: acc_off, len: acc_len });
        snap.set_subtree_ptr(k_stor, PackPtr { pack_id: 1, offset: st_off, len: st_len });
        snap.immutables.insert(
            (ImmutableKind::Bytecode, code_hash),
            PackPtr { pack_id: 2, offset: c_off, len: c_len },
        );
        let meta = ContractMeta::new(PackDepth::D3, 1_000, 40_000);
        snap.contract_meta.insert(owner, meta);
        let upper_path = Nibbles::from_nibbles_unchecked([0x01, 0x02]);
        let upper_val = Bytes::from_static(b"upper-stor-node");
        snap.apply_upper_storage_update(owner, upper_path, Some(upper_val.clone()));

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
                },
                PackMeta {
                    pack_id: 2,
                    total_bytes: imm_payload,
                    live_bytes: imm_payload,
                    kind: PackKind::Immutable,
                    retired_at_epoch: None,
                },
            ],
            packs_since_checkpoint: Vec::new(),
        };

        let committed = store.commit_bootstrap(manifest, snap).unwrap();
        let expected_dep_id =
            compute_deployment_id(B256::repeat_byte(0x10), B256::repeat_byte(0x20), 1_000);
        assert_eq!(store.deployment_id(), expected_dep_id);
        assert_eq!(committed.manifest_seq, 1);
        assert_eq!(committed.finalized_number, 1_000);
        assert_eq!(store.manifest().latest_checkpoint_seq, Some(1));

        // Recover fresh PackStore from S3 and verify everything!
        let rec = PackStore::recover_sparse(mem, cfg).unwrap();
        assert_eq!(rec.deployment_id(), expected_dep_id);
        assert_eq!(rec.get_subtree_zstd(&k_acc).unwrap().unwrap(), b_acc);
        assert_eq!(rec.get_subtree_zstd(&k_stor).unwrap().unwrap(), b_stor);
        assert_eq!(
            rec.get_immutable(ImmutableKind::Bytecode, &code_hash).unwrap().unwrap(),
            code
        );
        assert_eq!(rec.contract_meta(&owner), Some(meta));
        assert_eq!(rec.snapshot().upper_storage_node(&owner, &upper_path), Some(&upper_val));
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
    fn dense_table_roundtrip_and_finalized_backend_trait() {
        let mem = Arc::new(MemObjectStore::new());
        let mut cfg = test_config();
        cfg.packs.checkpoint_every_epochs = 1;

        let store = PackStore::new_dense(mem.clone(), cfg.clone());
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
}
