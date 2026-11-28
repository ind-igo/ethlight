//! Shared storage/wire types for `ethlight-bal` (`docs/origin-spec.md` §4–§5).

use alloy_primitives::{keccak256, Bytes, B256};
use serde::{Deserialize, Serialize};
use std::io::Cursor;

/// Current on-disk packed subtree blob format version.
pub const SUBTREE_BLOB_VERSION: u8 = 1;

/// Number of depth-6 account subtree slots (`16^6`).
pub const ACCOUNT_SUBTREE_COUNT: usize = 1 << 24;

/// Adaptive storage pack depth in nibbles (`0..=6`).
///
/// Allowing every nibble depth `0..=6` narrows the bucket-count step from 256×
/// down to 16× so upper-trie RAM stays tight while bottom blobs stay compact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum PackDepth {
    D0 = 0,
    D1 = 1,
    D2 = 2,
    D3 = 3,
    D4 = 4,
    D5 = 5,
    D6 = 6,
}

impl PackDepth {
    pub const fn nibbles(self) -> usize {
        self as usize
    }

    pub const fn max_buckets(self) -> u32 {
        1u32 << (4 * (self as u32))
    }

    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::D0),
            1 => Ok(Self::D1),
            2 => Ok(Self::D2),
            3 => Ok(Self::D3),
            4 => Ok(Self::D4),
            5 => Ok(Self::D5),
            6 => Ok(Self::D6),
            _ => Err(format!("invalid pack depth: {v}")),
        }
    }

    /// Extract the packed prefix integer (big-endian nibbles) for a hashed key.
    pub fn prefix_of(self, hashed_key: &B256) -> u32 {
        match self {
            Self::D0 => 0,
            Self::D1 => (hashed_key[0] >> 4) as u32,
            Self::D2 => hashed_key[0] as u32,
            Self::D3 => ((hashed_key[0] as u32) << 4) | ((hashed_key[1] >> 4) as u32),
            Self::D4 => ((hashed_key[0] as u32) << 8) | (hashed_key[1] as u32),
            Self::D5 => {
                ((hashed_key[0] as u32) << 12)
                    | ((hashed_key[1] as u32) << 4)
                    | ((hashed_key[2] >> 4) as u32)
            }
            Self::D6 => {
                ((hashed_key[0] as u32) << 16)
                    | ((hashed_key[1] as u32) << 8)
                    | (hashed_key[2] as u32)
            }
        }
    }
}

/// Identifier of one packed bottom subtree stored in S3 packs / local NVMe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SubtreeKey {
    /// Depth-6 account subtree (`prefix` in `0..16_777_216`).
    Account(u32),
    /// Contract storage subtree (`owner = keccak256(address)`, prefix of `keccak256(slot)`).
    Storage { owner: B256, depth: PackDepth, prefix: u32 },
}

impl SubtreeKey {
    pub fn account_for_owner(owner: &B256) -> Self {
        Self::Account(PackDepth::D6.prefix_of(owner))
    }

    pub fn storage_for(owner: B256, depth: PackDepth, hashed_slot: &B256) -> Self {
        Self::Storage { owner, depth, prefix: depth.prefix_of(hashed_slot) }
    }
}

/// Direct offset pointer into an immutable S3 pack file (`packs/<pack_id:08x>.pack`).
///
/// 12 bytes fixed size → 201 MiB flat array for all `2^24` depth-6 account slots.
/// Within a single bucket deployment, a non-empty `PackPtr` is an **immutable
/// content address** (pack IDs are monotonically allocated with `If-None-Match: *`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
pub struct PackPtr {
    /// 1-based pack file identifier (`0` means absent/empty).
    pub pack_id: u32,
    /// Byte offset inside the pack file (up to 4 GiB per pack).
    pub offset: u32,
    /// Compressed byte length.
    pub len: u32,
}

impl PackPtr {
    pub const EMPTY: Self = Self { pack_id: 0, offset: 0, len: 0 };

    pub const fn is_empty(self) -> bool {
        self.pack_id == 0
    }
}

/// Durable per-contract structural metadata persisted in S3 packs & checkpoints.
///
/// Local NVMe pinning/EWMA statistics live separately in [`PinStats`] so
/// host-local cache telemetry never pollutes S3 packs or checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractMeta {
    pub depth: PackDepth,
    pub approx_leaves: u64,
    pub approx_zstd_bytes: u64,
}

impl ContractMeta {
    pub const fn new(depth: PackDepth, approx_leaves: u64, approx_zstd_bytes: u64) -> Self {
        Self { depth, approx_leaves, approx_zstd_bytes }
    }
}

/// Host-local Pareto pinning & EWMA miss-density statistics tracked in [`crate::nvme::NvmeTier`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct PinStats {
    pub pinned: bool,
    pub approx_zstd_bytes: u64,
    pub ewma_misses: f64,
    pub ewma_last_block: u64,
}

impl PinStats {
    pub const fn new(approx_zstd_bytes: u64) -> Self {
        Self {
            pinned: false,
            approx_zstd_bytes,
            ewma_misses: 0.0,
            ewma_last_block: 0,
        }
    }

    /// Miss-density score (`misses / byte`) used by the Pareto contract pinner.
    pub fn pin_score(&self) -> f64 {
        self.ewma_misses / (self.approx_zstd_bytes.max(4096) as f64)
    }
}

/// Packed bottom subtree payload stored in S3 packs and local NVMe.
///
/// Contains the subtree root hash plus the RLP list of raw MPT nodes in
/// canonical level/path order (matching `ethlight-tile`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubtreeBlob {
    pub root_hash: B256,
    pub nodes: Vec<Bytes>,
}

/// Default upper bound on decompressed subtree blob size (4 MiB) to guard
/// against corrupted/malicious zstd decompression bombs.
pub const MAX_SUBTREE_RAW_BYTES: usize = 4 * 1024 * 1024;

impl SubtreeBlob {
    pub fn new(root_hash: B256, nodes: Vec<Bytes>) -> Self {
        Self { root_hash, nodes }
    }

    /// Encode as `[version: 1 B][root_hash: 32 B][rlp(nodes)]`, zstd-compressed.
    pub fn encode_zstd(&self, level: i32) -> Result<Vec<u8>, String> {
        let rlp = alloy_rlp::encode(&self.nodes);
        let mut raw = Vec::with_capacity(1 + 32 + rlp.len());
        raw.push(SUBTREE_BLOB_VERSION);
        raw.extend_from_slice(self.root_hash.as_slice());
        raw.extend_from_slice(&rlp);
        zstd::stream::encode_all(Cursor::new(raw), level)
            .map_err(|e| format!("zstd encode subtree: {e}"))
    }

    /// Decompress and decode with a bounded decompression limit (`MAX_SUBTREE_RAW_BYTES`),
    /// verifying the version byte and that the first node hashes to `root_hash`.
    /// Rejects empty node lists.
    pub fn decode_zstd(compressed: &[u8]) -> Result<Self, String> {
        Self::decode_zstd_bounded(compressed, None, MAX_SUBTREE_RAW_BYTES)
    }

    /// Decompress and decode with an explicit `expected_root` hash check and
    /// `max_raw_bytes` cap against decompression bombs.
    pub fn decode_zstd_checked(
        compressed: &[u8],
        expected_root: B256,
        max_raw_bytes: usize,
    ) -> Result<Self, String> {
        Self::decode_zstd_bounded(compressed, Some(expected_root), max_raw_bytes)
    }

    fn decode_zstd_bounded(
        compressed: &[u8],
        expected_root: Option<B256>,
        max_raw_bytes: usize,
    ) -> Result<Self, String> {
        let raw = crate::trie_util::decode_zstd_bounded(compressed, max_raw_bytes, "subtree blob")?;
        if raw.len() < 33 {
            return Err(format!("subtree blob truncated ({} bytes)", raw.len()));
        }
        if raw[0] != SUBTREE_BLOB_VERSION {
            return Err(format!("unsupported subtree blob version {}", raw[0]));
        }
        let root_hash = B256::from_slice(&raw[1..33]);
        if let Some(exp) = expected_root {
            if root_hash != exp {
                return Err(format!(
                    "subtree blob root_hash mismatch: got {root_hash:#x}, expected {exp:#x}"
                ));
            }
        }
        let nodes: Vec<Bytes> = alloy_rlp::decode_exact(&raw[33..])
            .map_err(|e| format!("subtree blob rlp: {e}"))?;
        let Some(first) = nodes.first() else {
            return Err("subtree blob has empty node list".into());
        };
        let actual = keccak256(first);
        if actual != root_hash {
            return Err(format!(
                "subtree blob root mismatch: first node hashes to {actual}, header says {root_hash}"
            ));
        }
        Ok(Self { root_hash, nodes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_ptr_is_12_bytes() {
        assert_eq!(std::mem::size_of::<PackPtr>(), 12);
        assert!(PackPtr::EMPTY.is_empty());
    }

    #[test]
    fn subtree_blob_roundtrip_and_root_check() {
        let n0 = Bytes::from_static(b"root-node-payload-at-least-32-bytes-long");
        let n1 = Bytes::from_static(b"child-node-payload");
        let root = keccak256(&n0);
        let blob = SubtreeBlob::new(root, vec![n0.clone(), n1.clone()]);

        let enc = blob.encode_zstd(3).unwrap();
        let dec = SubtreeBlob::decode_zstd(&enc).unwrap();
        assert_eq!(dec, blob);

        // Wrong root hash is rejected on decode.
        let bad = SubtreeBlob::new(B256::repeat_byte(0xff), vec![n0]);
        let bad_enc = bad.encode_zstd(3).unwrap();
        assert!(SubtreeBlob::decode_zstd(&bad_enc).is_err());
    }

    #[test]
    fn prefix_extraction_matches_all_depths() {
        let mut h = B256::ZERO;
        h[0] = 0xab;
        h[1] = 0xcd;
        h[2] = 0xef;
        assert_eq!(PackDepth::D0.prefix_of(&h), 0);
        assert_eq!(PackDepth::D1.prefix_of(&h), 0xa);
        assert_eq!(PackDepth::D2.prefix_of(&h), 0xab);
        assert_eq!(PackDepth::D3.prefix_of(&h), 0xabc);
        assert_eq!(PackDepth::D4.prefix_of(&h), 0xabcd);
        assert_eq!(PackDepth::D5.prefix_of(&h), 0xabcde);
        assert_eq!(PackDepth::D6.prefix_of(&h), 0xabcdef);
    }
}
