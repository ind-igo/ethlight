//! Verified in-memory client store for Merkle tiles, contract bytecodes, and
//! execution headers (`docs/design.md` §6).
//!
//! Every ingested byte is cryptographically verified against a caller-supplied
//! hash or state root before entering the cache:
//! - Tiles via [`ethlight_tile::check`] against `expected_root`
//! - Bytecodes via `keccak256(code) == expected_code_hash`
//! - Headers via [`alloy_consensus::Header::decode_sealed`] against `expected_block_hash`

use alloy_consensus::Header;
use alloy_eips::eip2935::{HISTORY_SERVE_WINDOW, HISTORY_STORAGE_ADDRESS};
use alloy_primitives::{keccak256, Address, Bytes, Sealed, B256, KECCAK256_EMPTY, U256};
use alloy_rlp::Decodable;
use alloy_rpc_types_eth::{EIP1186AccountProofResponse, EIP1186StorageProof};
use alloy_serde::storage::JsonStorageKey;
use alloy_trie::{nodes::TrieNode, Nibbles, TrieAccount, EMPTY_ROOT_HASH};
use ethlight_tile::{check, walk, Cache, Outcome, MAX_TILE};
use evm2::bytecode::Bytecode;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::fmt;

/// Default node/bytecode/header cache bounds before resetting older transient caches.
pub const DEFAULT_MAX_CACHED_NODES: usize = 131_072;
pub const DEFAULT_MAX_CACHED_CODES: usize = 4_096;
pub const DEFAULT_MAX_CACHED_HEADERS: usize = 1_024;

/// Format a [`Nibbles`] prefix for `/v1/a/<prefix>/<hash>` or `/v1/s/<owner>/<prefix>/<hash>`.
pub fn format_nibbles_prefix(p: &Nibbles) -> String {
    if p.is_empty() {
        return "-".into();
    }
    (0..p.len())
        .map(|i| char::from_digit(p.get_unchecked(i) as u32, 16).unwrap())
        .collect()
}

/// Parse a `"-"` or lowercase/uppercase hex nibble string into [`Nibbles`].
pub fn parse_nibbles_prefix(s: &str) -> Result<Nibbles, String> {
    if s == "-" || s.is_empty() {
        return Ok(Nibbles::default());
    }
    if s.len() > 64 {
        return Err("nibble prefix exceeds 64 nibbles".into());
    }
    let mut nibs = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let d = ch
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex nibble '{ch}'"))? as u8;
        nibs.push(d);
    }
    Ok(Nibbles::from_nibbles_unchecked(nibs))
}

/// Content-addressed static `/v1/*` resource required to advance a verified read or EVM pass.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FetchNeed {
    AccountTile {
        prefix: String,
        hash: B256,
    },
    StorageTile {
        owner: B256,
        prefix: String,
        hash: B256,
    },
    Bytecode {
        code_hash: B256,
    },
    Header {
        block_hash: B256,
    },
}

impl FetchNeed {
    pub fn account_tile(prefix: &Nibbles, hash: B256) -> Self {
        Self::AccountTile { prefix: format_nibbles_prefix(prefix), hash }
    }

    pub fn storage_tile(owner: B256, prefix: &Nibbles, hash: B256) -> Self {
        Self::StorageTile { owner, prefix: format_nibbles_prefix(prefix), hash }
    }

    /// Relative `/v1/...` origin URL path (identical across every `ethlight` origin & CDN).
    pub fn v1_path(&self) -> String {
        match self {
            Self::AccountTile { prefix, hash } => format!("/v1/a/{prefix}/{hash:x}"),
            Self::StorageTile { owner, prefix, hash } => {
                format!("/v1/s/{owner:x}/{prefix}/{hash:x}")
            }
            Self::Bytecode { code_hash } => format!("/v1/c/{code_hash:x}"),
            Self::Header { block_hash } => format!("/v1/h/{block_hash:x}"),
        }
    }
}

/// Result of one sans-I/O step against [`VerifiedStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step<T> {
    Ready(T),
    Need(Vec<FetchNeed>),
}

/// Errors produced when verifying untrusted origin bytes or decoding verified RLP state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvmError {
    TileCheck { expected_root: B256, err: String },
    CodeHashMismatch { expected: B256, actual: B256 },
    HeaderHashMismatch { expected: B256, actual: B256 },
    HeaderDecode(String),
    TrieDecode(String),
    InvalidParams(String),
    ExecutionReverted { message: String, data: Bytes },
    ExecutionHalted { reason: String, gas_used: u64 },
    BlockOutOfRange { requested: u64, anchor: u64 },
}

impl fmt::Display for EvmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TileCheck { expected_root, err } => {
                write!(f, "tile under {expected_root:#x} failed verification: {err}")
            }
            Self::CodeHashMismatch { expected, actual } => {
                write!(f, "bytecode hash mismatch: expected {expected:#x}, got {actual:#x}")
            }
            Self::HeaderHashMismatch { expected, actual } => {
                write!(f, "header hash mismatch: expected {expected:#x}, got {actual:#x}")
            }
            Self::HeaderDecode(msg) => write!(f, "header RLP decode error: {msg}"),
            Self::TrieDecode(msg) => write!(f, "trie RLP decode error: {msg}"),
            Self::InvalidParams(msg) => write!(f, "invalid transaction/override params: {msg}"),
            Self::ExecutionReverted { message, .. } => write!(f, "{message}"),
            Self::ExecutionHalted { reason, .. } => write!(f, "execution halted: {reason}"),
            Self::BlockOutOfRange { requested, anchor } => {
                write!(
                    f,
                    "block {requested} is outside verified history window of anchor block {anchor}"
                )
            }
        }
    }
}

impl std::error::Error for EvmError {}

/// Hash-verified execution block header stored in [`VerifiedStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedBlock {
    pub hash: B256,
    pub header: Header,
    pub raw_len: usize,
}

impl VerifiedBlock {
    pub fn sealed(&self) -> Sealed<Header> {
        Sealed::new_unchecked(self.header.clone(), self.hash)
    }
}

/// In-memory verified cache of trie nodes, bytecodes, and block headers.
///
/// Safe to share across blocks and calls: every entry is keyed and verified by
/// its cryptographic hash (`keccak256`).
pub struct VerifiedStore {
    tiles: Cache,
    codes: HashMap<B256, Bytecode>,
    headers: HashMap<B256, VerifiedBlock>,
    max_nodes: usize,
    max_codes: usize,
    max_headers: usize,
}

impl Default for VerifiedStore {
    fn default() -> Self {
        Self::new()
    }
}

impl VerifiedStore {
    pub fn new() -> Self {
        Self {
            tiles: Cache::default(),
            codes: HashMap::new(),
            headers: HashMap::new(),
            max_nodes: DEFAULT_MAX_CACHED_NODES,
            max_codes: DEFAULT_MAX_CACHED_CODES,
            max_headers: DEFAULT_MAX_CACHED_HEADERS,
        }
    }

    pub fn with_limits(max_nodes: usize, max_codes: usize, max_headers: usize) -> Self {
        Self {
            tiles: Cache::default(),
            codes: HashMap::new(),
            headers: HashMap::new(),
            max_nodes: max_nodes.max(256),
            max_codes: max_codes.max(64),
            max_headers: max_headers.max(64),
        }
    }

    pub fn clear(&mut self) {
        self.tiles = Cache::default();
        self.codes.clear();
        self.headers.clear();
    }

    pub fn cached_node_count(&self) -> usize {
        self.tiles.len()
    }

    pub fn cached_code_count(&self) -> usize {
        self.codes.len()
    }

    pub fn cached_header_count(&self) -> usize {
        self.headers.len()
    }

    pub fn has_node(&self, hash: &B256) -> bool {
        self.tiles.get(hash).is_some()
    }

    pub fn get_node(&self, hash: &B256) -> Option<&[u8]> {
        self.tiles.get(hash)
    }

    pub fn get_code(&self, code_hash: &B256) -> Option<&Bytecode> {
        if *code_hash == KECCAK256_EMPTY {
            return None;
        }
        self.codes.get(code_hash)
    }

    pub fn get_header(&self, block_hash: &B256) -> Option<&VerifiedBlock> {
        self.headers.get(block_hash)
    }

    /// Verify a raw Merkle tile against `expected_root` via [`ethlight_tile::check`]
    /// and insert all verified trie nodes into the cache.
    pub fn ingest_tile(&mut self, expected_root: B256, raw_tile: &[u8]) -> Result<usize, EvmError> {
        let nodes = check(&expected_root, raw_tile, MAX_TILE).map_err(|e| EvmError::TileCheck {
            expected_root,
            err: format!("{e:?}"),
        })?;
        if self.tiles.len().saturating_add(nodes.len()) > self.max_nodes {
            self.tiles = Cache::default();
        }
        let count = nodes.len();
        self.tiles.insert(nodes);
        Ok(count)
    }

    /// Verify raw contract bytecode against `expected_hash` and cache its decoded [`Bytecode`].
    pub fn ingest_code(&mut self, expected_hash: B256, raw_code: Bytes) -> Result<(), EvmError> {
        if expected_hash == KECCAK256_EMPTY && raw_code.is_empty() {
            return Ok(());
        }
        let actual = keccak256(&raw_code);
        if actual != expected_hash {
            return Err(EvmError::CodeHashMismatch { expected: expected_hash, actual });
        }
        if self.codes.len() >= self.max_codes && !self.codes.contains_key(&expected_hash) {
            self.codes.clear();
        }
        let bc = Bytecode::from_stored(raw_code);
        bc.seed_hash(expected_hash);
        self.codes.insert(expected_hash, bc);
        Ok(())
    }

    /// Verify a canonical RLP-encoded execution header against `expected_hash` and cache it.
    pub fn ingest_header(
        &mut self,
        expected_hash: B256,
        raw_header: &[u8],
    ) -> Result<&VerifiedBlock, EvmError> {
        let actual = keccak256(raw_header);
        if actual != expected_hash {
            return Err(EvmError::HeaderHashMismatch { expected: expected_hash, actual });
        }
        let mut slice = raw_header;
        let header =
            Header::decode(&mut slice).map_err(|e| EvmError::HeaderDecode(e.to_string()))?;
        if !slice.is_empty() {
            return Err(EvmError::HeaderDecode(format!(
                "trailing {} bytes after RLP header",
                slice.len()
            )));
        }
        if self.headers.len() >= self.max_headers && !self.headers.contains_key(&expected_hash) {
            self.headers.clear();
        }
        let vb = VerifiedBlock { hash: expected_hash, header, raw_len: raw_header.len() };
        Ok(self.headers.entry(expected_hash).or_insert(vb))
    }

    /// Read and RLP-decode an account leaf under `state_root` (sans-I/O).
    pub fn read_account(
        &self,
        state_root: B256,
        address: Address,
    ) -> Result<Step<Option<TrieAccount>>, EvmError> {
        let key = Nibbles::unpack(keccak256(address));
        match walk(state_root, &key, |h| self.tiles.get(h))
            .map_err(|e| EvmError::TrieDecode(e.to_string()))?
        {
            Outcome::Present(rlp) => {
                let acct = alloy_rlp::decode_exact::<TrieAccount>(&rlp)
                    .map_err(|e| EvmError::TrieDecode(e.to_string()))?;
                Ok(Step::Ready(Some(acct)))
            }
            Outcome::Absent => Ok(Step::Ready(None)),
            Outcome::Missing(at, hash) => {
                Ok(Step::Need(vec![FetchNeed::account_tile(&at, hash)]))
            }
        }
    }

    /// Read a 256-bit storage slot of `address` under `state_root` (sans-I/O).
    pub fn read_storage(
        &self,
        state_root: B256,
        address: Address,
        slot: U256,
    ) -> Result<Step<U256>, EvmError> {
        let acct = match self.read_account(state_root, address)? {
            Step::Ready(Some(a)) => a,
            Step::Ready(None) => return Ok(Step::Ready(U256::ZERO)),
            Step::Need(needs) => return Ok(Step::Need(needs)),
        };
        if acct.storage_root == EMPTY_ROOT_HASH {
            return Ok(Step::Ready(U256::ZERO));
        }
        self.read_storage_under_root(keccak256(address), acct.storage_root, slot)
    }

    /// Read a 256-bit storage slot directly under a known `storage_root`.
    pub fn read_storage_under_root(
        &self,
        owner: B256,
        storage_root: B256,
        slot: U256,
    ) -> Result<Step<U256>, EvmError> {
        if storage_root == EMPTY_ROOT_HASH {
            return Ok(Step::Ready(U256::ZERO));
        }
        let slot_key = Nibbles::unpack(keccak256(slot.to_be_bytes::<32>()));
        match walk(storage_root, &slot_key, |h| self.tiles.get(h))
            .map_err(|e| EvmError::TrieDecode(e.to_string()))?
        {
            Outcome::Present(rlp) => {
                let val = alloy_rlp::decode_exact::<U256>(&rlp)
                    .map_err(|e| EvmError::TrieDecode(e.to_string()))?;
                Ok(Step::Ready(val))
            }
            Outcome::Absent => Ok(Step::Ready(U256::ZERO)),
            Outcome::Missing(at, hash) => {
                Ok(Step::Need(vec![FetchNeed::storage_tile(owner, &at, hash)]))
            }
        }
    }

    /// Read verified contract bytecode for `address` under `state_root` (sans-I/O).
    pub fn read_code(&self, state_root: B256, address: Address) -> Result<Step<Bytes>, EvmError> {
        let acct = match self.read_account(state_root, address)? {
            Step::Ready(Some(a)) => a,
            Step::Ready(None) => return Ok(Step::Ready(Bytes::new())),
            Step::Need(needs) => return Ok(Step::Need(needs)),
        };
        if acct.code_hash == KECCAK256_EMPTY {
            return Ok(Step::Ready(Bytes::new()));
        }
        match self.codes.get(&acct.code_hash) {
            Some(bc) => Ok(Step::Ready(bc.original_bytes())),
            None => Ok(Step::Need(vec![FetchNeed::Bytecode { code_hash: acct.code_hash }])),
        }
    }

    /// Construct a full EIP-1186 Merkle proof (`eth_getProof`) for `address` and `keys`
    /// purely from verified tiles in [`VerifiedStore`].
    pub fn read_proof(
        &self,
        state_root: B256,
        address: Address,
        keys: &[JsonStorageKey],
    ) -> Result<Step<EIP1186AccountProofResponse>, EvmError> {
        let owner = keccak256(address);
        let acct_key = Nibbles::unpack(owner);
        let (acct_outcome, account_proof) = match self.walk_with_proof(state_root, &acct_key)? {
            ProofWalk::Done(outcome, proof) => (outcome, proof),
            ProofWalk::Missing(at, hash) => {
                return Ok(Step::Need(vec![FetchNeed::account_tile(&at, hash)]));
            }
        };

        let acct = match acct_outcome {
            Some(rlp) => Some(
                alloy_rlp::decode_exact::<TrieAccount>(&rlp)
                    .map_err(|e| EvmError::TrieDecode(e.to_string()))?,
            ),
            None => None,
        };

        let (nonce, balance, storage_hash, code_hash) = match acct {
            Some(a) => (a.nonce, a.balance, a.storage_root, a.code_hash),
            None => (0, U256::ZERO, EMPTY_ROOT_HASH, KECCAK256_EMPTY),
        };

        let mut needs = BTreeSet::new();
        let mut storage_proof = Vec::with_capacity(keys.len());
        for key in keys {
            if storage_hash == EMPTY_ROOT_HASH {
                storage_proof.push(EIP1186StorageProof {
                    key: *key,
                    value: U256::ZERO,
                    proof: Vec::new(),
                });
                continue;
            }
            let slot_nibbles = Nibbles::unpack(keccak256(key.as_b256()));
            match self.walk_with_proof(storage_hash, &slot_nibbles)? {
                ProofWalk::Done(val_rlp, proof) => {
                    let value = match val_rlp {
                        Some(rlp) => alloy_rlp::decode_exact::<U256>(&rlp)
                            .map_err(|e| EvmError::TrieDecode(e.to_string()))?,
                        None => U256::ZERO,
                    };
                    storage_proof.push(EIP1186StorageProof { key: *key, value, proof });
                }
                ProofWalk::Missing(at, hash) => {
                    needs.insert(FetchNeed::storage_tile(owner, &at, hash));
                }
            }
        }

        if !needs.is_empty() {
            return Ok(Step::Need(needs.into_iter().collect()));
        }

        Ok(Step::Ready(EIP1186AccountProofResponse {
            address,
            balance,
            code_hash,
            nonce,
            storage_hash,
            account_proof,
            storage_proof,
        }))
    }

    /// Resolve a recent historical block number (`target_number <= anchor.header.number`)
    /// to its verified block hash using `parent_hash` or EIP-2935 history storage (`8,191` blocks).
    pub fn resolve_recent_block_hash(
        &self,
        anchor_hash: B256,
        target_number: u64,
    ) -> Result<Step<B256>, EvmError> {
        let Some(anchor) = self.headers.get(&anchor_hash) else {
            return Ok(Step::Need(vec![FetchNeed::Header { block_hash: anchor_hash }]));
        };
        let anchor_num = anchor.header.number;
        if target_number > anchor_num {
            return Err(EvmError::BlockOutOfRange {
                requested: target_number,
                anchor: anchor_num,
            });
        }
        if target_number == anchor_num {
            return Ok(Step::Ready(anchor.hash));
        }
        if target_number + 1 == anchor_num {
            return Ok(Step::Ready(anchor.header.parent_hash));
        }
        let distance = anchor_num - target_number;
        if distance <= HISTORY_SERVE_WINDOW as u64 && anchor.header.requests_hash.is_some() {
            // Post-Prague EIP-2935 ring buffer stores the last 8,191 block hashes directly in state.
            let ring_slot = U256::from(target_number % (HISTORY_SERVE_WINDOW as u64));
            match self.read_storage(
                anchor.header.state_root,
                HISTORY_STORAGE_ADDRESS,
                ring_slot,
            )? {
                Step::Ready(word) if !word.is_zero() => {
                    return Ok(Step::Ready(B256::from(word.to_be_bytes::<32>())));
                }
                Step::Ready(_) => {}
                Step::Need(needs) => return Ok(Step::Need(needs)),
            }
        }
        if distance > 256 {
            return Err(EvmError::BlockOutOfRange {
                requested: target_number,
                anchor: anchor_num,
            });
        }
        // Fallback for pre-Prague blocks within 256 headers: walk parent_hash links.
        let mut cur = anchor;
        while cur.header.number > target_number {
            if cur.header.number == target_number + 1 {
                return Ok(Step::Ready(cur.header.parent_hash));
            }
            let parent_hash = cur.header.parent_hash;
            let Some(parent) = self.headers.get(&parent_hash) else {
                return Ok(Step::Need(vec![FetchNeed::Header { block_hash: parent_hash }]));
            };
            cur = parent;
        }
        Ok(Step::Ready(cur.hash))
    }

    fn walk_with_proof(
        &self,
        root: B256,
        key: &Nibbles,
    ) -> Result<ProofWalk, EvmError> {
        if root == EMPTY_ROOT_HASH {
            return Ok(ProofWalk::Done(None, Vec::new()));
        }
        let mut at = Nibbles::default();
        let Some(first) = self.tiles.get(&root) else {
            return Ok(ProofWalk::Missing(at, root));
        };
        let mut proof = vec![Bytes::copy_from_slice(first)];
        let mut node: Cow<'_, [u8]> = Cow::Borrowed(first);

        loop {
            let rest = key.slice(at.len()..);
            let child = match alloy_rlp::decode_exact::<TrieNode>(&node)
                .map_err(|e| EvmError::TrieDecode(e.to_string()))?
            {
                TrieNode::Leaf(l) => {
                    let val = if l.key == rest { Some(l.value) } else { None };
                    return Ok(ProofWalk::Done(val, proof));
                }
                TrieNode::EmptyRoot => return Ok(ProofWalk::Done(None, proof)),
                TrieNode::Extension(e) => {
                    if !rest.starts_with(&e.key) {
                        return Ok(ProofWalk::Done(None, proof));
                    }
                    at = at.join(&e.key);
                    e.child
                }
                TrieNode::Branch(b) => {
                    let Some(nib) = rest.get(0) else {
                        return Ok(ProofWalk::Done(None, proof));
                    };
                    let Some(c) = b
                        .as_ref()
                        .children()
                        .find(|(i, _)| *i == nib)
                        .and_then(|(_, c)| c.cloned())
                    else {
                        return Ok(ProofWalk::Done(None, proof));
                    };
                    at.push(nib);
                    c
                }
            };
            node = match child.as_hash() {
                Some(h) => match self.tiles.get(&h) {
                    Some(n) => {
                        proof.push(Bytes::copy_from_slice(n));
                        Cow::Borrowed(n)
                    }
                    None => return Ok(ProofWalk::Missing(at, h)),
                },
                None => Cow::Owned(child.to_vec()),
            };
        }
    }
}

enum ProofWalk {
    Done(Option<Vec<u8>>, Vec<Bytes>),
    Missing(Nibbles, B256),
}
