//! Deduplicated trie, nibble-prefix, and bounded zstd helpers shared across
//! `codec`, `packs`, `state`, `ingest`, and `bootstrap`.

use crate::codec::PackDepth;
use alloy_primitives::{keccak256, Bytes, B256};
use alloy_trie::Nibbles;
use std::collections::{HashMap, VecDeque};
use std::io::{Cursor, Read};

/// Default target leaves per bottom storage subtree bucket.
///
/// Measured across 28.9M mainnet contracts (~1.58B slots) in `/Users/indigo/reth/data`:
/// targeting `<= 512` slots per bucket across nibble depths `D0..=D5` cuts total
/// mainnet storage RAM (upper trie + pointer table) from 27.3 GiB (even-only `0/2/4/6`
/// at 150/bucket) down to ~2.71 GiB (`425 MiB` upper + `2.29 GiB` ptrs), while
/// capping even 203M-slot XEN at ~193 slots/bucket (~7 KiB zstd).
pub const TARGET_STORAGE_LEAVES_PER_BUCKET: u64 = 512;

/// Maximum adaptive storage pack depth (`D5` = 1,048,576 buckets).
pub const MAX_STORAGE_PACK_DEPTH: PackDepth = PackDepth::D5;

/// Choose the adaptive storage [`PackDepth`] for a contract with `leaf_count`
/// storage slots, targeting `<= TARGET_STORAGE_LEAVES_PER_BUCKET` leaves per
/// bottom subtree across depths `D0..=D5`.
pub fn choose_storage_pack_depth(leaf_count: u64) -> PackDepth {
    let candidates = [
        PackDepth::D0,
        PackDepth::D1,
        PackDepth::D2,
        PackDepth::D3,
        PackDepth::D4,
        MAX_STORAGE_PACK_DEPTH,
    ];
    for depth in candidates {
        let cap = (depth.max_buckets() as u64).saturating_mul(TARGET_STORAGE_LEAVES_PER_BUCKET);
        if leaf_count <= cap {
            return depth;
        }
    }
    MAX_STORAGE_PACK_DEPTH
}

/// Extract the leading `depth_nibbles` of `path` as a big-endian `u32` prefix.
/// Returns `None` if `path.len() < depth_nibbles`.
pub fn nibbles_prefix_u32(path: &Nibbles, depth_nibbles: usize) -> Option<u32> {
    if path.len() < depth_nibbles {
        return None;
    }
    let mut prefix: u32 = 0;
    for i in 0..depth_nibbles {
        prefix = (prefix << 4) | (path.get_unchecked(i) as u32);
    }
    Some(prefix)
}

/// Inverse of [`nibbles_prefix_u32`]: reconstruct a `depth_nibbles`-long `Nibbles`.
pub fn prefix_to_nibbles(prefix: u32, depth_nibbles: usize) -> Nibbles {
    let mut out = Nibbles::default();
    for i in 0..depth_nibbles {
        let shift = (depth_nibbles - 1 - i) * 4;
        out.push(((prefix >> shift) & 0x0f) as u8);
    }
    out
}

/// Decompress a zstd stream enforcing a hard `max_bytes` decompressed ceiling.
pub fn decode_zstd_bounded(
    compressed: &[u8],
    max_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, String> {
    let decoder = zstd::stream::read::Decoder::new(Cursor::new(compressed))
        .map_err(|e| format!("zstd init {label}: {e}"))?;
    let mut out = Vec::new();
    decoder
        .take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut out)
        .map_err(|e| format!("zstd decode {label}: {e}"))?;
    if out.len() > max_bytes {
        return Err(format!("{label} decompressed payload exceeds {max_bytes} byte limit"));
    }
    Ok(out)
}

/// Locate the unique bottom-subtree root `(child_path, child_hash)` inside
/// bucket `prefix` (of depth `depth`) referenced by an upper-trie ancestor in
/// `upper`. Handles sparse tries where an upper `Extension` crosses `depth`.
pub fn find_subtree_root_in_upper(
    upper: &HashMap<Nibbles, Bytes>,
    depth: PackDepth,
    prefix: u32,
    expected_hash: Option<B256>,
) -> Option<(Nibbles, B256)> {
    let depth_nibbles = depth.nibbles();
    if depth_nibbles == 0 {
        return None;
    }
    let prefix_nib = prefix_to_nibbles(prefix, depth_nibbles);
    for len in 0..depth_nibbles {
        let anc = prefix_nib.slice(..len);
        let Some(rlp) = upper.get(&anc) else { continue };
        let Ok(kids) = ethlight_tile::children(&anc, rlp) else { continue };
        for (child_path, child_hash) in kids {
            if nibbles_prefix_u32(&child_path, depth_nibbles) == Some(prefix)
                && (expected_hash.is_none() || expected_hash == Some(child_hash))
            {
                return Some((child_path, child_hash));
            }
        }
    }
    None
}

/// Walk a decoded `SubtreeBlob` node map via BFS from `(root_path, root_hash)`
/// and populate `out_by_path: HashMap<Nibbles, (B256, Bytes)>`.
pub fn index_subtree_by_path(
    root_path: Nibbles,
    root_hash: B256,
    nodes_by_hash: &HashMap<B256, Bytes>,
    out_by_path: &mut HashMap<Nibbles, (B256, Bytes)>,
) -> Result<(), String> {
    let mut q = VecDeque::new();
    q.push_back((root_path, root_hash));
    while let Some((path, hash)) = q.pop_front() {
        let rlp = nodes_by_hash
            .get(&hash)
            .ok_or_else(|| format!("missing node {hash:#x} at path {path:?} in subtree blob"))?;
        if keccak256(rlp) != hash {
            return Err(format!("corrupt node {hash:#x} at path {path:?} in subtree blob"));
        }
        if out_by_path.contains_key(&path) {
            continue;
        }
        let kids = ethlight_tile::children(&path, rlp)
            .map_err(|e| format!("decode children of {hash:#x} at {path:?}: {e}"))?;
        out_by_path.insert(path, (hash, rlp.clone()));
        for kid in kids {
            q.push_back(kid);
        }
    }
    Ok(())
}

/// Collect reachable nodes in canonical BFS order (matching `ethlight-tile`)
/// starting at `(root_path, root_hash)`.
pub fn collect_canonical_bfs(
    live_by_path: &HashMap<Nibbles, (B256, Bytes)>,
    root_path: Nibbles,
    root_hash: B256,
) -> Result<Vec<Bytes>, String> {
    let mut out = Vec::new();
    let mut q = VecDeque::new();
    q.push_back((root_path, root_hash));
    while let Some((path, hash)) = q.pop_front() {
        let (stored_hash, rlp) = live_by_path
            .get(&path)
            .ok_or_else(|| format!("missing live node {hash:#x} at {path:?}"))?;
        if *stored_hash != hash {
            return Err(format!(
                "hash mismatch at {path:?}: expected {hash:#x}, got {stored_hash:#x}"
            ));
        }
        out.push(rlp.clone());
        let kids = ethlight_tile::children(&path, rlp)
            .map_err(|e| format!("decode children at {path:?}: {e}"))?;
        for kid in kids {
            q.push_back(kid);
        }
    }
    Ok(out)
}
