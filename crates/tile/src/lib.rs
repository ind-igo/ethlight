//! ethlight tiles (`docs/design.md` §3, §6, §7).
//!
//! A tile is an RLP list of raw trie nodes: the tile's root, then whole
//! levels under it, as many as fit in `max` bytes of node data. A level is
//! one hop between hashed nodes, and within a level nodes are in path order
//! (parent order, then nibble). Nothing else is left to choose, so every
//! origin builds the same bytes for the same hash.

use alloy_primitives::{keccak256, Bytes, B256};
use alloy_trie::{nodes::TrieNode, Nibbles, EMPTY_ROOT_HASH};
use std::borrow::Cow;
use std::collections::HashMap;

/// B in the spec: the most node bytes a tile holds, its root included
/// (the root alone always fits).
pub const MAX_TILE: usize = 16 * 1024;
/// The smallest hashed trie node: anything shorter is embedded.
pub const MIN_NODE: usize = 32;
/// How many references [`build`] asks a source for at once, so it can stop
/// partway through a level that overflows.
const CHUNK: usize = 16;
/// The largest hashed trie node: a branch of 16 hash references
/// (16 × 33 + an empty value + a 3-byte list header).
pub const MAX_NODE: usize = 532;

/// A hashed child reference: the child's position and hash.
pub type Ref = (Nibbles, B256);

/// The hashed children of the node at `at`, in nibble order. An embedded
/// child (under 32 bytes) can't hold a 33-byte reference, so nothing under
/// it is hashed.
pub fn children(at: &Nibbles, node: &[u8]) -> Result<Vec<Ref>, alloy_rlp::Error> {
    Ok(match alloy_rlp::decode_exact::<TrieNode>(node)? {
        TrieNode::Branch(b) => {
            let mut out = Vec::new();
            for (i, c) in b.as_ref().children() {
                if let Some(h) = c.and_then(|c| c.as_hash()) {
                    if at.len() >= 64 {
                        return Err(alloy_rlp::Error::Custom("trie path exceeds 64 nibbles"));
                    }
                    let mut p = *at;
                    p.push(i);
                    out.push((p, h));
                }
            }
            out
        }
        TrieNode::Extension(e) => match e.child.as_hash() {
            Some(h) => {
                if at.len().saturating_add(e.key.len()) > 64 {
                    return Err(alloy_rlp::Error::Custom("trie path exceeds 64 nibbles"));
                }
                vec![(at.join(&e.key), h)]
            }
            None => vec![],
        },
        TrieNode::Leaf(_) | TrieNode::EmptyRoot => vec![],
    })
}

/// Error returned by a [`Source`] when the underlying storage/network backend
/// fails (distinct from a node simply being absent, which is `Ok(None)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceError {
    Backend(String),
}

impl std::fmt::Display for SourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SourceError::Backend(msg) => write!(f, "source backend error: {msg}"),
        }
    }
}

impl std::error::Error for SourceError {}

/// Where an origin finds nodes: by position, checked against the hash.
pub trait Source {
    /// The nodes of one level, in order: for each reference, the node at
    /// its path if this source has one there. [`build`] checks the hashes,
    /// so a source may return a different node at the same path.
    ///
    /// Backend/IO failures must return `Err(SourceError::Backend(_))` rather
    /// than `Ok(None)` so HTTP servers can distinguish `503` from `404`.
    fn nodes(&self, level: &[Ref]) -> Result<Vec<Option<Vec<u8>>>, SourceError>;
}

#[derive(Debug)]
pub enum BuildError {
    /// The source has no node with this hash at this position.
    Missing(Nibbles, B256),
    Decode(alloy_rlp::Error),
    /// The underlying storage/network backend failed while fetching a level.
    Backend(String),
}

impl From<alloy_rlp::Error> for BuildError {
    fn from(e: alloy_rlp::Error) -> Self {
        BuildError::Decode(e)
    }
}

impl From<SourceError> for BuildError {
    fn from(e: SourceError) -> Self {
        match e {
            SourceError::Backend(msg) => BuildError::Backend(msg),
        }
    }
}

#[derive(Debug)]
pub struct Tile {
    pub nodes: Vec<Vec<u8>>,
    /// The hashed children just below the last level: the next tiles' roots.
    pub below: Vec<Ref>,
}

impl Tile {
    pub fn bytes(&self) -> usize {
        self.nodes.iter().map(Vec::len).sum()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.bytes().saturating_add(self.nodes.len() * 3).saturating_add(4));
        alloy_rlp::encode_list::<Vec<u8>, [u8]>(&self.nodes, &mut out);
        out
    }
}

/// The tile rooted at `root`, found at position `at`: the root, then whole
/// levels while the tile's node bytes stay within `max`.
pub fn build(src: &impl Source, at: Nibbles, root: B256, max: usize) -> Result<Tile, BuildError> {
    let mut nodes = Vec::new();
    let mut bytes = 0usize;
    let mut level = vec![(at, root)];
    loop {
        // A level that can't fit even at its smallest isn't read at all.
        if !nodes.is_empty() && bytes.saturating_add(level.len().saturating_mul(MIN_NODE)) > max {
            return Ok(Tile { nodes, below: level });
        }
        let mut got = Vec::with_capacity(level.len());
        let mut add = 0usize;
        for (chunk_idx, chunk) in level.chunks(CHUNK).enumerate() {
            let ns = src.nodes(chunk)?;
            if ns.len() != chunk.len() {
                return Err(BuildError::Backend(format!(
                    "source returned {} nodes for {} references",
                    ns.len(),
                    chunk.len()
                )));
            }
            let processed_before = chunk_idx * CHUNK;
            for (off, ((p, h), n)) in chunk.iter().zip(ns).enumerate() {
                let n = n.filter(|n| keccak256(n) == *h).ok_or(BuildError::Missing(*p, *h))?;
                add = add.saturating_add(n.len());
                got.push(n);
                let remaining = level.len().saturating_sub(processed_before + off + 1);
                // Stop reading as soon as the remaining level can't possibly fit.
                if !nodes.is_empty()
                    && bytes
                        .saturating_add(add)
                        .saturating_add(remaining.saturating_mul(MIN_NODE))
                        > max
                {
                    return Ok(Tile { nodes, below: level });
                }
            }
        }
        let mut next = Vec::new();
        for ((p, _), n) in level.iter().zip(&got) {
            next.extend(children(p, n)?);
        }
        bytes = bytes.saturating_add(add);
        nodes.extend(got);
        if next.is_empty() {
            return Ok(Tile { nodes, below: next });
        }
        level = next;
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum CheckError {
    Decode,
    Empty,
    /// The node at this index isn't the next one the levels call for.
    WrongNode(usize),
    /// The tile ends partway through a level.
    PartialLevel,
    /// Nodes after the subtree ended.
    Extra,
    TooBig,
    /// The next level would have fit even at its largest: cut short.
    Truncated,
}

/// The check before caching (§6): the tile is exactly whole levels under
/// `hash`, in order, within `max`, and not cut short. It can't see the
/// next level's real size, so it rejects only cuts the next level would
/// fit into even if every node were [`MAX_NODE`] bytes. Returns the nodes.
pub fn check(hash: &B256, tile: &[u8], max: usize) -> Result<Vec<Bytes>, CheckError> {
    // Enforce an upfront wire-size cap before allocating `Vec<Bytes>`.
    // Worst-case RLP framing overhead per >=32B node is 2/56 (< 1/16) plus
    // outer list header; a single root node is capped at `max.max(MAX_NODE)`.
    let cap = max.max(MAX_NODE);
    let wire_cap = cap.saturating_add(cap / 16).saturating_add(64);
    if tile.len() > wire_cap {
        return Err(CheckError::TooBig);
    }
    let nodes: Vec<Bytes> = alloy_rlp::decode_exact(tile).map_err(|_| CheckError::Decode)?;
    if nodes.is_empty() {
        return Err(CheckError::Empty);
    }
    let mut level = vec![(Nibbles::default(), *hash)];
    let (mut i, mut bytes) = (0usize, 0usize);
    while i < nodes.len() {
        if level.is_empty() {
            return Err(CheckError::Extra);
        }
        if i.saturating_add(level.len()) > nodes.len() {
            return Err(CheckError::PartialLevel);
        }
        let mut next = Vec::new();
        for (p, h) in &level {
            let n = &nodes[i];
            if keccak256(n) != *h {
                return Err(CheckError::WrongNode(i));
            }
            bytes = bytes.saturating_add(n.len());
            next.extend(children(p, n).map_err(|_| CheckError::Decode)?);
            i += 1;
        }
        level = next;
    }
    if nodes.len() == 1 {
        if bytes > cap {
            return Err(CheckError::TooBig);
        }
    } else if bytes > max {
        return Err(CheckError::TooBig);
    }
    if !level.is_empty() && bytes.saturating_add(level.len().saturating_mul(MAX_NODE)) <= max {
        return Err(CheckError::Truncated);
    }
    Ok(nodes)
}

#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Present(Vec<u8>),
    Absent,
    /// The walk needs the node at this position with this hash.
    Missing(Nibbles, B256),
}

/// Walk `key` from `root`. `get` must return only nodes that hash to the
/// hash asked for (a [`Cache`] does), so every node used is verified.
pub fn walk<'a>(root: B256, key: &Nibbles, get: impl Fn(&B256) -> Option<&'a [u8]>) -> Result<Outcome, alloy_rlp::Error> {
    if root == EMPTY_ROOT_HASH {
        return Ok(Outcome::Absent);
    }
    let mut at = Nibbles::default();
    let Some(mut node) = get(&root).map(Cow::Borrowed) else {
        return Ok(Outcome::Missing(at, root));
    };
    loop {
        let rest = key.slice(at.len()..);
        let child = match alloy_rlp::decode_exact::<TrieNode>(&node)? {
            TrieNode::Leaf(l) => return Ok(if l.key == rest { Outcome::Present(l.value) } else { Outcome::Absent }),
            TrieNode::EmptyRoot => return Ok(Outcome::Absent),
            TrieNode::Extension(e) => {
                if !rest.starts_with(&e.key) {
                    return Ok(Outcome::Absent);
                }
                at = at.join(&e.key);
                e.child
            }
            TrieNode::Branch(b) => {
                // State tries have fixed-length keys: branches hold no values.
                let Some(nib) = rest.get(0) else { return Ok(Outcome::Absent) };
                let Some(c) = b.as_ref().children().find(|(i, _)| *i == nib).and_then(|(_, c)| c.cloned()) else {
                    return Ok(Outcome::Absent);
                };
                at.push(nib);
                c
            }
        };
        node = match child.as_hash() {
            Some(h) => match get(&h) {
                Some(n) => Cow::Borrowed(n),
                None => return Ok(Outcome::Missing(at, h)),
            },
            // Embedded: the reference is the node's own RLP.
            None => Cow::Owned(child.to_vec()),
        };
    }
}

/// The client's nodes from every tile it has fetched, by hash. A node named
/// by its hash is valid in every state that contains it, so the cache
/// outlives blocks.
#[derive(Default)]
pub struct Cache(HashMap<B256, Bytes>);

impl Cache {
    pub fn insert(&mut self, nodes: impl IntoIterator<Item = Bytes>) {
        for n in nodes {
            self.0.insert(keccak256(&n), n);
        }
    }

    pub fn get(&self, h: &B256) -> Option<&[u8]> {
        self.0.get(h).map(|n| &n[..])
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[derive(Debug)]
pub enum ReadError {
    /// No source returned the tile at this position.
    Fetch(Nibbles, B256),
    Check(Nibbles, B256, CheckError),
    Decode(alloy_rlp::Error),
}

/// Read `key` under `root`, fetching and checking the tile under each
/// node the cache lacks. `fetch(position, hash)` returns a tile's bytes.
pub fn read(
    root: B256,
    key: &Nibbles,
    cache: &mut Cache,
    max: usize,
    mut fetch: impl FnMut(&Nibbles, &B256) -> Option<Vec<u8>>,
) -> Result<Outcome, ReadError> {
    loop {
        match walk(root, key, |h| cache.get(h)).map_err(ReadError::Decode)? {
            Outcome::Missing(p, h) => {
                let t = fetch(&p, &h).ok_or(ReadError::Fetch(p, h))?;
                let nodes = check(&h, &t, max).map_err(|e| ReadError::Check(p, h, e))?;
                cache.insert(nodes);
            }
            o => return Ok(o),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_trie::{proof::ProofRetainer, HashBuilder};

    /// A trie over `keys` (any length, none a prefix of another), its
    /// nodes by position.
    fn trie(mut leaves: Vec<(Vec<u8>, Vec<u8>)>) -> (B256, HashMap<Nibbles, Vec<u8>>) {
        leaves.sort();
        let targets = leaves.iter().map(|(k, _)| Nibbles::unpack(k));
        let mut hb = HashBuilder::default().with_proof_retainer(ProofRetainer::from_iter(targets));
        for (k, v) in &leaves {
            hb.add_leaf(Nibbles::unpack(k), v);
        }
        let root = hb.root();
        let nodes = hb.take_proof_nodes().into_nodes_sorted().into_iter().map(|(p, n)| (p, n.to_vec())).collect();
        (root, nodes)
    }

    impl Source for HashMap<Nibbles, Vec<u8>> {
        fn nodes(&self, level: &[Ref]) -> Result<Vec<Option<Vec<u8>>>, SourceError> {
            Ok(level.iter().map(|(p, _)| self.get(p).cloned()).collect())
        }
    }

    fn hashed(n: u32, value: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
        (0..n).map(|i| (keccak256(i.to_be_bytes()).to_vec(), vec![7; value])).collect()
    }

    /// Two-byte keys and one-byte values: leaves and small branches are
    /// embedded in their parents.
    fn short(n: u16) -> Vec<(Vec<u8>, Vec<u8>)> {
        (0..n).map(|i| ((i.wrapping_mul(40_503)).to_be_bytes().to_vec(), vec![1])).collect()
    }

    fn reads_all(leaves: Vec<(Vec<u8>, Vec<u8>)>, absent: &[u8]) {
        let (root, nodes) = trie(leaves.clone());
        for max in [600, 4096, MAX_TILE, 1 << 20] {
            let mut cache = Cache::default();
            let mut tiles = 0;
            let mut fetch = |p: &Nibbles, h: &B256| {
                tiles += 1;
                Some(build(&nodes, *p, *h, max).unwrap().encode())
            };
            for (k, v) in &leaves {
                let o = read(root, &Nibbles::unpack(k), &mut cache, max, &mut fetch).unwrap();
                assert_eq!(o, Outcome::Present(v.clone()), "max {max}");
            }
            let o = read(root, &Nibbles::unpack(absent), &mut cache, max, &mut fetch).unwrap();
            assert_eq!(o, Outcome::Absent);
            if max == 1 << 20 {
                assert_eq!(tiles, 1, "a big enough tile is the whole trie");
            }
        }
    }

    #[test]
    fn reads_every_key_and_proves_absence() {
        reads_all(hashed(500, 40), keccak256(u32::MAX.to_be_bytes()).as_slice());
    }

    #[test]
    fn reads_through_embedded_nodes() {
        let leaves = short(300);
        let (_, nodes) = trie(leaves.clone());
        assert!(nodes.values().any(|n| n.len() < 32), "fixture has embedded nodes");
        reads_all(leaves, &[0xff, 0xfe]);
    }

    #[test]
    fn check_accepts_built_tiles_and_rejects_bad_ones() {
        let (root, nodes) = trie(hashed(2000, 40));
        let t = build(&nodes, Nibbles::default(), root, MAX_TILE).unwrap();
        assert!(t.nodes.len() > 1 && !t.below.is_empty());
        assert_eq!(check(&root, &t.encode(), MAX_TILE).unwrap().len(), t.nodes.len());

        let enc = |v: &[Vec<u8>]| alloy_rlp::encode(v.iter().cloned().map(Bytes::from).collect::<Vec<_>>());
        // Only the root, when a whole level would have fit.
        assert_eq!(check(&root, &enc(&t.nodes[..1]), MAX_TILE), Err(CheckError::Truncated));
        // Partway through a level.
        assert_eq!(check(&root, &enc(&t.nodes[..t.nodes.len() - 1]), MAX_TILE), Err(CheckError::PartialLevel));
        // Out of order.
        let mut swapped = t.nodes.clone();
        swapped.swap(1, 2);
        assert_eq!(check(&root, &enc(&swapped), MAX_TILE), Err(CheckError::WrongNode(1)));
        // A built tile checked against a smaller limit.
        assert_eq!(check(&root, &t.encode(), 4096), Err(CheckError::TooBig));
        // Wrong hash, junk.
        assert_eq!(check(&B256::ZERO, &t.encode(), MAX_TILE), Err(CheckError::WrongNode(0)));
        assert_eq!(check(&root, b"junk", MAX_TILE), Err(CheckError::Decode));

        // A whole small trie: nothing below, nothing after it allowed.
        let (root, nodes) = trie(hashed(5, 40));
        let t = build(&nodes, Nibbles::default(), root, MAX_TILE).unwrap();
        assert!(t.below.is_empty());
        let mut extra = t.nodes.clone();
        extra.push(t.nodes[0].clone());
        assert_eq!(check(&root, &enc(&extra), MAX_TILE), Err(CheckError::Extra));
    }

    #[test]
    fn build_reads_nothing_it_does_not_need() {
        // The root alone fills the tile: its children are never asked for.
        let (root, nodes) = trie(hashed(200, 40));
        let r = nodes[&Nibbles::default()].clone();
        let only_root: HashMap<Nibbles, Vec<u8>> = [(Nibbles::default(), r.clone())].into();
        let t = build(&only_root, Nibbles::default(), root, r.len()).unwrap();
        assert_eq!(t.nodes, vec![r]);
        assert_eq!(check(&root, &t.encode(), t.bytes()).unwrap().len(), 1);
    }

    #[test]
    fn build_reports_a_missing_or_wrong_node() {
        let (root, mut nodes) = trie(hashed(200, 40));
        let t = build(&nodes, Nibbles::default(), root, 600).unwrap();
        let (p, _) = t.below[0];
        nodes.insert(p, vec![0xc0]);
        let (p, h) = t.below[0];
        assert!(matches!(build(&nodes, p, h, 600), Err(BuildError::Missing(..))));
    }

    #[test]
    fn build_propagates_backend_errors_separately_from_missing() {
        struct FailingSource;
        impl Source for FailingSource {
            fn nodes(&self, _level: &[Ref]) -> Result<Vec<Option<Vec<u8>>>, SourceError> {
                Err(SourceError::Backend("s3 timeout".into()))
            }
        }
        let err = build(&FailingSource, Nibbles::default(), B256::repeat_byte(1), MAX_TILE).unwrap_err();
        assert!(matches!(err, BuildError::Backend(msg) if msg.contains("s3 timeout")));
    }

    #[test]
    fn check_rejects_paths_over_64_nibbles_oversized_single_node_and_trailing_garbage() {
        use alloy_rlp::Encodable;
        use alloy_trie::nodes::{BranchNode, ExtensionNode, LeafNode, RlpNode};
        use alloy_trie::TrieMask;

        let enc_list = |ns: &[Vec<u8>]| {
            let mut out = Vec::new();
            alloy_rlp::encode_list::<Vec<u8>, [u8]>(ns, &mut out);
            out
        };

        // 1. 64-nibble Extension -> Branch with hashed child (previously OOB write / UB in release!).
        let mut branch_raw = Vec::new();
        let mut mask = TrieMask::default();
        mask.set_bit(0);
        mask.set_bit(1);
        BranchNode::new(
            vec![RlpNode::word_rlp(&B256::repeat_byte(0xaa)), RlpNode::word_rlp(&B256::repeat_byte(0xbb))],
            mask,
        )
        .encode(&mut branch_raw);
        let branch_hash = keccak256(&branch_raw);

        let mut ext64_raw = Vec::new();
        ExtensionNode::new(Nibbles::unpack([0x12u8; 32]), RlpNode::word_rlp(&branch_hash))
            .encode(&mut ext64_raw);
        let ext64_hash = keccak256(&ext64_raw);

        let tile_ext64 = enc_list(&[ext64_raw, branch_raw]);
        assert_eq!(check(&ext64_hash, &tile_ext64, MAX_TILE), Err(CheckError::Decode));

        // 2. Two 33-nibble Extensions (33 + 33 = 66 > 64 -> previously panicked in Nibbles::join!).
        let nib33 = Nibbles::from_nibbles([1u8; 33]);
        let mut ext_child_raw = Vec::new();
        ExtensionNode::new(nib33, RlpNode::word_rlp(&B256::repeat_byte(0xcc)))
            .encode(&mut ext_child_raw);
        let ext_child_hash = keccak256(&ext_child_raw);

        let mut ext_root_raw = Vec::new();
        ExtensionNode::new(nib33, RlpNode::word_rlp(&ext_child_hash)).encode(&mut ext_root_raw);
        let ext_root_hash = keccak256(&ext_root_raw);

        let tile_ext66 = enc_list(&[ext_root_raw, ext_child_raw]);
        assert_eq!(check(&ext_root_hash, &tile_ext66, MAX_TILE), Err(CheckError::Decode));

        // 3. Oversized 1-node Leaf tile (both above wire_cap and between max and wire_cap).
        for leaf_val_len in [MAX_TILE + 64, MAX_TILE * 4] {
            let mut big_leaf = Vec::new();
            LeafNode::new(Nibbles::from_nibbles([1, 2]), vec![0xab; leaf_val_len])
                .encode(&mut big_leaf);
            let big_hash = keccak256(&big_leaf);
            let big_tile = enc_list(&[big_leaf]);
            assert_eq!(check(&big_hash, &big_tile, MAX_TILE), Err(CheckError::TooBig));
        }

        // 4. Trailing garbage bytes after a valid TrieNode must fail `children` and `walk`.
        let mut leaf_raw = Vec::new();
        LeafNode::new(Nibbles::from_nibbles([1, 2]), vec![0x42; 40]).encode(&mut leaf_raw);
        let mut padded = leaf_raw;
        padded.push(0x00);
        assert!(children(&Nibbles::default(), &padded).is_err());
        let padded_hash = keccak256(&padded);
        assert!(walk(padded_hash, &Nibbles::from_nibbles([1, 2]), |h| {
            (*h == padded_hash).then_some(padded.as_slice())
        })
        .is_err());
    }
}
