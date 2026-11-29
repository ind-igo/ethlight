//! Bootstrap state export and full S3 snapshot verification (`docs/origin-spec.md` §5.1, §10).
//!
//! Provides:
//! - [`StateSnapshotSource`] — provider-agnostic streaming state source trait (plus
//!   [`MemSnapshotSource`] for tests/synthetic state and optional `reth-export`
//!   [`RethSnapshotSource`] for frozen `reth` datadirs).
//! - [`choose_storage_pack_depth`] — re-exported adaptive per-contract storage pack depth
//!   selector (`PackDepth::D0..=D5`).
//! - [`export_snapshot`] — true O(1)-bucket-RAM streaming MPT export that builds storage +
//!   account MPTs in sorted-key post-order, stages rolling ~1 GiB packs via
//!   [`PackStore::upload_staged_pack`], verifies `state_root`, anchor header RLP, and all
//!   referenced bytecodes, and atomically commits `manifest.json` ONCE at the end via
//!   [`PackStore::commit_bootstrap`].
//! - [`verify_snapshot`] — O(1)-memory full S3 verification recovering [`PackStore`],
//!   decoding and verifying the anchor header RLP (`hash`, `number`, `state_root`), walking
//!   the ENTIRE account trie and EVERY contract's storage trie with a 1-entry subtree cache,
//!   requiring `ContractMeta` for every non-empty storage trie, recomputing every root, and
//!   verifying every referenced contract bytecode.

use crate::codec::{
    ContractMeta, PackDepth, PackPtr, SubtreeBlob, SubtreeKey, MAX_SUBTREE_RAW_BYTES,
};
use crate::config::OriginConfig;
use crate::packs::{Manifest, PackBuilder, PackEntryKey, PackKind, PackMeta, PackStore};
use crate::store::{FinalizedSnapshot, ImmutableKind, ObjectStore, StoreError};
use crate::trie_util::{
    collect_canonical_bfs, nibbles_prefix_u32, TARGET_STORAGE_LEAVES_PER_BUCKET,
};
use alloy_primitives::{keccak256, Address, Bytes, B256, B64, KECCAK256_EMPTY, U256};
use alloy_rlp::{Decodable, Encodable, Header as RlpHeader};
use alloy_trie::{
    nodes::{BranchNode, ExtensionNode, LeafNode, RlpNode, TrieNode},
    HashBuilder, Nibbles, TrieAccount, TrieMask, EMPTY_ROOT_HASH,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

pub use crate::trie_util::choose_storage_pack_depth;

/// Target payload size per S3 pack during bootstrap exports (~1 GiB).
pub const TARGET_BOOTSTRAP_PACK_BYTES: usize = 1024 * 1024 * 1024;

// ============================================================================
// Errors
// ============================================================================

/// Errors produced during bootstrap export or full S3 snapshot verification.
#[derive(Debug)]
pub enum BootstrapError {
    /// Source I/O or database/provider error.
    Source(String),
    /// Trie construction, RLP decoding, or subtree encoding error.
    Trie(String),
    /// Underlying S3 / [`PackStore`] error.
    Store(StoreError),
    /// Snapshot source violated required invariants (e.g. unsorted keys, invalid header, missing meta).
    InvalidSnapshot(String),
    /// Recomputed account trie root did not match expected `state_root`.
    StateRootMismatch { expected: B256, actual: B256 },
    /// Recomputed contract storage root did not match account's `storage_root`.
    StorageRootMismatch { owner: B256, expected: B256, actual: B256 },
    /// Corrupt trie node or corrupt packed subtree blob detected.
    CorruptNode {
        owner: Option<B256>,
        path: Nibbles,
        expected: B256,
        actual: B256,
        reason: String,
    },
    /// Referenced bottom subtree blob is missing from S3.
    MissingSubtree { key: SubtreeKey, path: Nibbles, expected: B256 },
    /// Referenced upper trie node is missing from the recovered checkpoint.
    MissingNode { owner: Option<B256>, path: Nibbles, expected: B256 },
    /// Referenced contract bytecode is missing.
    MissingBytecode { code_hash: B256 },
    /// Bytecode bytes do not hash to their declared `code_hash`.
    CorruptBytecode { expected: B256, actual: B256 },
    /// Anchor block header is missing from S3.
    MissingHeader { block_hash: B256 },
    /// Anchor block header bytes do not hash to `block_hash` (or differ from expected hash).
    CorruptHeader { expected: B256, actual: B256 },
}

impl std::fmt::Display for BootstrapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BootstrapError::Source(m) => write!(f, "snapshot source error: {m}"),
            BootstrapError::Trie(m) => write!(f, "trie/rlp error: {m}"),
            BootstrapError::Store(e) => write!(f, "store error: {e}"),
            BootstrapError::InvalidSnapshot(m) => write!(f, "invalid snapshot: {m}"),
            BootstrapError::StateRootMismatch { expected, actual } => {
                write!(f, "state root mismatch: expected {expected:#x}, got {actual:#x}")
            }
            BootstrapError::StorageRootMismatch { owner, expected, actual } => {
                write!(
                    f,
                    "storage root mismatch for {owner:#x}: expected {expected:#x}, got {actual:#x}"
                )
            }
            BootstrapError::CorruptNode { owner, path, expected, actual, reason } => match owner {
                None => write!(
                    f,
                    "corrupt account node at {path:?} (expected {expected:#x}, actual {actual:#x}): {reason}"
                ),
                Some(o) => write!(
                    f,
                    "corrupt storage node for {o:#x} at {path:?} (expected {expected:#x}, actual {actual:#x}): {reason}"
                ),
            },
            BootstrapError::MissingSubtree { key, path, expected } => {
                write!(f, "missing subtree {key:?} for node at {path:?} ({expected:#x})")
            }
            BootstrapError::MissingNode { owner, path, expected } => match owner {
                None => write!(f, "missing upper account node at {path:?} ({expected:#x})"),
                Some(o) => {
                    write!(f, "missing upper storage node for {o:#x} at {path:?} ({expected:#x})")
                }
            },
            BootstrapError::MissingBytecode { code_hash } => {
                write!(f, "missing contract bytecode {code_hash:#x}")
            }
            BootstrapError::CorruptBytecode { expected, actual } => {
                write!(f, "corrupt bytecode: expected {expected:#x}, got {actual:#x}")
            }
            BootstrapError::MissingHeader { block_hash } => {
                write!(f, "missing anchor header {block_hash:#x}")
            }
            BootstrapError::CorruptHeader { expected, actual } => {
                write!(f, "corrupt anchor header: expected {expected:#x}, got {actual:#x}")
            }
        }
    }
}

impl std::error::Error for BootstrapError {}

impl From<StoreError> for BootstrapError {
    fn from(e: StoreError) -> Self {
        BootstrapError::Store(e)
    }
}

// ============================================================================
// StateSnapshotSource & MemSnapshotSource
// ============================================================================

/// Minimal account fields yielded by a [`StateSnapshotSource`].
///
/// The account's `storage_root` is computed directly from
/// [`StateSnapshotSource::contract_storage`] during export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotAccount {
    pub nonce: u64,
    pub balance: U256,
    pub code_hash: B256,
}

impl SnapshotAccount {
    pub fn eoa(nonce: u64, balance: U256) -> Self {
        Self { nonce, balance, code_hash: KECCAK256_EMPTY }
    }
}

/// Provider-agnostic read-only snapshot of Ethereum state at a finalized block.
pub trait StateSnapshotSource {
    fn block_number(&self) -> u64;
    fn block_hash(&self) -> B256;
    fn state_root(&self) -> B256;
    fn raw_header(&self) -> Bytes;

    /// Yields `(hashed_address, SnapshotAccount)` in strictly ascending order of
    /// `hashed_address = keccak256(address)`.
    fn accounts(
        &self,
    ) -> Result<
        Box<dyn Iterator<Item = Result<(B256, SnapshotAccount), BootstrapError>> + '_>,
        BootstrapError,
    >;

    /// Yields `(hashed_slot, non_zero_value)` in strictly ascending order of
    /// `hashed_slot = keccak256(slot)` for contract `owner = keccak256(address)`.
    fn contract_storage(
        &self,
        owner: B256,
    ) -> Result<Box<dyn Iterator<Item = Result<(B256, U256), BootstrapError>> + '_>, BootstrapError>;

    /// Yields `(code_hash, bytecode)` pairs for all deployed contract bytecodes.
    fn bytecodes(
        &self,
    ) -> Result<Box<dyn Iterator<Item = Result<(B256, Bytes), BootstrapError>> + '_>, BootstrapError>;
}

/// Encode a canonical 15-field Ethereum RLP execution header carrying `number`
/// and `state_root` (valid for [`ethlight_head::verify_rlp_header`]).
pub fn encode_minimal_rlp_header(number: u64, state_root: B256) -> Bytes {
    let mut payload = Vec::with_capacity(512);
    B256::ZERO.encode(&mut payload); // 0: parent_hash
    B256::ZERO.encode(&mut payload); // 1: ommers_hash
    Address::ZERO.encode(&mut payload); // 2: beneficiary
    state_root.encode(&mut payload); // 3: state_root
    EMPTY_ROOT_HASH.encode(&mut payload); // 4: transactions_root
    EMPTY_ROOT_HASH.encode(&mut payload); // 5: receipts_root
    [0u8; 256].as_slice().encode(&mut payload); // 6: logs_bloom
    U256::ZERO.encode(&mut payload); // 7: difficulty
    number.encode(&mut payload); // 8: number
    30_000_000u64.encode(&mut payload); // 9: gas_limit
    0u64.encode(&mut payload); // 10: gas_used
    (1_700_000_000u64.saturating_add(number.saturating_mul(12))).encode(&mut payload); // 11: timestamp
    b"".as_slice().encode(&mut payload); // 12: extra_data
    B256::ZERO.encode(&mut payload); // 13: mix_hash
    B64::ZERO.encode(&mut payload); // 14: nonce

    let mut out = Vec::with_capacity(payload.len() + 4);
    RlpHeader { list: true, payload_length: payload.len() }.encode(&mut out);
    out.extend_from_slice(&payload);
    Bytes::from(out)
}

/// In-memory [`StateSnapshotSource`] for deterministic unit tests and synthetic state generation.
#[derive(Debug, Clone)]
pub struct MemSnapshotSource {
    pub block_number: u64,
    pub block_hash: B256,
    pub state_root: B256,
    pub raw_header: Bytes,
    pub accounts: BTreeMap<B256, SnapshotAccount>,
    pub storage: BTreeMap<B256, BTreeMap<B256, U256>>,
    pub bytecodes: BTreeMap<B256, Bytes>,
}

impl MemSnapshotSource {
    /// Create an empty snapshot at `block_number` with `block_hash = keccak256(&raw_header)`
    /// and `state_root = EMPTY_ROOT_HASH`.
    pub fn new(block_number: u64, raw_header: Bytes) -> Self {
        let block_hash = keccak256(&raw_header);
        Self {
            block_number,
            block_hash,
            state_root: EMPTY_ROOT_HASH,
            raw_header,
            accounts: BTreeMap::new(),
            storage: BTreeMap::new(),
            bytecodes: BTreeMap::new(),
        }
    }

    /// Create an empty snapshot at `block_number` with a valid canonical RLP header
    /// matching `block_number` and `EMPTY_ROOT_HASH`.
    pub fn new_synthetic(block_number: u64) -> Self {
        let raw_header = encode_minimal_rlp_header(block_number, EMPTY_ROOT_HASH);
        Self::new(block_number, raw_header)
    }

    /// Override `state_root` explicitly AND rebuild the synthetic RLP header to carry it
    /// (useful for testing `StateRootMismatch` rejection during export).
    pub fn set_state_root(&mut self, state_root: B256) {
        self.state_root = state_root;
        self.raw_header = encode_minimal_rlp_header(self.block_number, state_root);
        self.block_hash = keccak256(&self.raw_header);
    }

    /// Override `raw_header` and `block_hash` directly (for testing corrupt/mismatched headers).
    pub fn set_raw_header(&mut self, raw_header: Bytes) {
        self.block_hash = keccak256(&raw_header);
        self.raw_header = raw_header;
    }

    /// Insert an account directly by its hashed address (`owner = keccak256(address)`).
    pub fn insert_account(&mut self, owner: B256, account: SnapshotAccount) {
        self.accounts.insert(owner, account);
    }

    /// Insert an EOA by raw Ethereum `address`, returning its hashed `owner`.
    pub fn insert_eoa(&mut self, address: Address, nonce: u64, balance: U256) -> B256 {
        let owner = keccak256(address);
        self.accounts.insert(owner, SnapshotAccount::eoa(nonce, balance));
        owner
    }

    /// Insert (or remove if zero) a single hashed storage slot for `owner`.
    pub fn insert_storage(&mut self, owner: B256, hashed_slot: B256, value: U256) {
        if value.is_zero() {
            if let Some(slots) = self.storage.get_mut(&owner) {
                slots.remove(&hashed_slot);
                if slots.is_empty() {
                    self.storage.remove(&owner);
                }
            }
        } else {
            self.storage.entry(owner).or_default().insert(hashed_slot, value);
        }
    }

    /// Register contract bytecode and return its `code_hash`.
    pub fn insert_bytecode(&mut self, bytecode: Bytes) -> B256 {
        if bytecode.is_empty() {
            return KECCAK256_EMPTY;
        }
        let code_hash = keccak256(&bytecode);
        self.bytecodes.insert(code_hash, bytecode);
        code_hash
    }

    /// Insert a contract account with optional bytecode and hashed storage slots,
    /// returning its hashed `owner`.
    pub fn insert_contract(
        &mut self,
        address: Address,
        nonce: u64,
        balance: U256,
        bytecode: Bytes,
        slots: impl IntoIterator<Item = (B256, U256)>,
    ) -> B256 {
        let owner = keccak256(address);
        let code_hash = self.insert_bytecode(bytecode);
        self.accounts.insert(owner, SnapshotAccount { nonce, balance, code_hash });
        for (hashed_slot, value) in slots {
            self.insert_storage(owner, hashed_slot, value);
        }
        owner
    }

    /// Compute the canonical Ethereum `state_root` of the current accounts and storage.
    pub fn compute_state_root(&self) -> B256 {
        if self.accounts.is_empty() {
            return EMPTY_ROOT_HASH;
        }
        let mut acct_hb = HashBuilder::default();
        for (&owner, &acc) in &self.accounts {
            let storage_root = match self.storage.get(&owner) {
                Some(slots) if !slots.is_empty() => {
                    let mut stor_hb = HashBuilder::default();
                    for (&hslot, &val) in slots {
                        if !val.is_zero() {
                            let enc = alloy_rlp::encode(val);
                            stor_hb.add_leaf(Nibbles::unpack(hslot), &enc);
                        }
                    }
                    stor_hb.root()
                }
                _ => EMPTY_ROOT_HASH,
            };
            let trie_acc = TrieAccount {
                nonce: acc.nonce,
                balance: acc.balance,
                storage_root,
                code_hash: acc.code_hash,
            };
            let enc = alloy_rlp::encode(&trie_acc);
            acct_hb.add_leaf(Nibbles::unpack(owner), &enc);
        }
        acct_hb.root()
    }

    /// Recompute `self.state_root` and refresh `raw_header` + `block_hash` to match.
    pub fn finalize_state_root(&mut self) -> B256 {
        let root = self.compute_state_root();
        self.set_state_root(root);
        root
    }

    /// Builder variant of [`MemSnapshotSource::finalize_state_root`].
    pub fn with_computed_state_root(mut self) -> Self {
        self.finalize_state_root();
        self
    }
}

impl StateSnapshotSource for MemSnapshotSource {
    fn block_number(&self) -> u64 {
        self.block_number
    }

    fn block_hash(&self) -> B256 {
        self.block_hash
    }

    fn state_root(&self) -> B256 {
        self.state_root
    }

    fn raw_header(&self) -> Bytes {
        self.raw_header.clone()
    }

    fn accounts(
        &self,
    ) -> Result<
        Box<dyn Iterator<Item = Result<(B256, SnapshotAccount), BootstrapError>> + '_>,
        BootstrapError,
    > {
        Ok(Box::new(self.accounts.iter().map(|(&k, &v)| Ok((k, v)))))
    }

    fn contract_storage(
        &self,
        owner: B256,
    ) -> Result<Box<dyn Iterator<Item = Result<(B256, U256), BootstrapError>> + '_>, BootstrapError>
    {
        match self.storage.get(&owner) {
            Some(slots) => Ok(Box::new(slots.iter().map(|(&k, &v)| Ok((k, v))))),
            None => Ok(Box::new(std::iter::empty())),
        }
    }

    fn bytecodes(
        &self,
    ) -> Result<Box<dyn Iterator<Item = Result<(B256, Bytes), BootstrapError>> + '_>, BootstrapError>
    {
        Ok(Box::new(self.bytecodes.iter().map(|(&h, b)| Ok((h, b.clone())))))
    }
}

// ============================================================================
// Export & Verify Reports
// ============================================================================

/// Summary returned by [`export_snapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportReport {
    pub block_number: u64,
    pub block_hash: B256,
    pub state_root: B256,
    /// Total accounts written to the account trie.
    pub accounts_exported: u64,
    /// Accounts with non-empty storage tries exported (`storage_root != EMPTY_ROOT_HASH`).
    pub contracts_exported: u64,
    /// Number of depth-6 account bottom [`SubtreeBlob`]s written to S3.
    pub account_subtrees: u64,
    /// Number of contract storage bottom [`SubtreeBlob`]s written to S3.
    pub storage_subtrees: u64,
    /// Number of unique non-empty contract bytecodes written to S3.
    pub bytecodes_exported: u64,
    /// Final committed manifest sequence number (`manifest.json`).
    pub manifest_seq: u64,
}

/// Summary returned by [`verify_snapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyReport {
    pub block_number: u64,
    pub block_hash: B256,
    pub state_root: B256,
    /// Total hashed account trie nodes (upper + bottom subtrees) verified.
    pub account_nodes_verified: u64,
    /// Total hashed storage trie nodes (upper + bottom subtrees) verified across all contracts.
    pub storage_nodes_verified: u64,
    /// Total account leaves decoded and verified.
    pub accounts_verified: u64,
    /// Total contracts with non-empty storage verified (`storage_root != EMPTY_ROOT_HASH`).
    pub contracts_verified: u64,
    /// Total unique non-empty contract bytecodes fetched and hash-verified.
    pub bytecodes_verified: u64,
}

// ============================================================================
// Exact O(64)-Stack Streaming Sorted-Key MPT Emitter & Subtree Splitter
// ============================================================================

struct BranchFrame {
    path: Nibbles,
    children: [Option<RlpNode>; 16],
}

impl BranchFrame {
    fn new(path: Nibbles) -> Self {
        Self { path, children: std::array::from_fn(|_| None) }
    }
}

fn common_prefix_len(a: &Nibbles, b: &Nibbles) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i < n && a.get_unchecked(i) == b.get_unchecked(i) {
        i += 1;
    }
    i
}

fn build_branch_node(children: [Option<RlpNode>; 16]) -> TrieNode {
    let mut stack = Vec::with_capacity(16);
    let mut mask = TrieMask::default();
    for (nib, child) in children.into_iter().enumerate() {
        if let Some(rlp_node) = child {
            mask.set_bit(nib as u8);
            stack.push(rlp_node);
        }
    }
    TrieNode::Branch(BranchNode::new(stack, mask))
}

/// Exact streaming sorted-key Ethereum MPT builder.
///
/// Consumes strictly ascending 64-nibble keys and emits every hashed
/// (non-embedded) trie node `(path, hash, raw_rlp)` ONCE in strict post-order
/// (children before parents), using O(64) stack memory regardless of trie size.
///
/// Non-root nodes with `rlp.len() < 32` are embedded directly into their parent
/// per Ethereum Yellow Paper Appendix D; the root node at `path = ""` is always
/// hashed and emitted.
struct StreamingMptEmitter {
    stack: Vec<BranchFrame>,
    pending: Option<(Nibbles, Vec<u8>)>,
}

impl StreamingMptEmitter {
    fn new() -> Self {
        Self { stack: Vec::with_capacity(16), pending: None }
    }

    fn emit_child<F>(
        path: Nibbles,
        node: TrieNode,
        on_node: &mut F,
    ) -> Result<RlpNode, BootstrapError>
    where
        F: FnMut(Nibbles, B256, Bytes) -> Result<(), BootstrapError>,
    {
        let rlp = alloy_rlp::encode(&node);
        if rlp.len() < 32 {
            Ok(RlpNode::from_raw(&rlp).expect("rlp < 32 bytes fits in RlpNode"))
        } else {
            let hash = keccak256(&rlp);
            on_node(path, hash, Bytes::from(rlp))?;
            Ok(RlpNode::word_rlp(&hash))
        }
    }

    fn attach_leaf<F>(
        &mut self,
        key: Nibbles,
        value: Vec<u8>,
        on_node: &mut F,
    ) -> Result<(), BootstrapError>
    where
        F: FnMut(Nibbles, B256, Bytes) -> Result<(), BootstrapError>,
    {
        let top_depth = self.stack.last().expect("branch frame must exist").path.len();
        let slot = key.get_unchecked(top_depth);
        let leaf_path = key.slice(..top_depth + 1);
        let leaf_node = TrieNode::Leaf(LeafNode::new(key.slice(top_depth + 1..), value));
        let leaf_ref = Self::emit_child(leaf_path, leaf_node, on_node)?;
        self.stack.last_mut().expect("branch frame must exist").children[slot as usize] =
            Some(leaf_ref);
        Ok(())
    }

    fn collapse_above<F>(
        &mut self,
        target_depth: usize,
        on_node: &mut F,
    ) -> Result<(), BootstrapError>
    where
        F: FnMut(Nibbles, B256, Bytes) -> Result<(), BootstrapError>,
    {
        while self.stack.last().is_some_and(|f| f.path.len() > target_depth) {
            let frame = self.stack.pop().expect("checked non-empty");
            let branch_node = build_branch_node(frame.children);
            let branch_ref = Self::emit_child(frame.path, branch_node, on_node)?;

            let parent_depth =
                self.stack.last().map_or(0, |f| f.path.len()).max(target_depth);
            if self.stack.last().is_none_or(|f| f.path.len() < parent_depth) {
                self.stack.push(BranchFrame::new(frame.path.slice(..parent_depth)));
            }
            let parent_depth = self.stack.last().expect("parent frame exists").path.len();
            let slot = frame.path.get_unchecked(parent_depth);
            let slot_path = frame.path.slice(..parent_depth + 1);
            let child_ref = if frame.path.len() > parent_depth + 1 {
                let ext_key = frame.path.slice(parent_depth + 1..);
                let ext_node = TrieNode::Extension(ExtensionNode::new(ext_key, branch_ref));
                Self::emit_child(slot_path, ext_node, on_node)?
            } else {
                branch_ref
            };
            self.stack.last_mut().expect("parent frame exists").children[slot as usize] =
                Some(child_ref);
        }
        Ok(())
    }

    fn add_leaf<F>(
        &mut self,
        key: Nibbles,
        value: Vec<u8>,
        on_node: &mut F,
    ) -> Result<(), BootstrapError>
    where
        F: FnMut(Nibbles, B256, Bytes) -> Result<(), BootstrapError>,
    {
        if key.len() != 64 {
            return Err(BootstrapError::Trie(format!(
                "streaming MPT key length {} != 64",
                key.len()
            )));
        }
        let Some((cur_key, cur_val)) = self.pending.replace((key, value)) else {
            return Ok(());
        };
        if key <= cur_key {
            return Err(BootstrapError::InvalidSnapshot(format!(
                "MPT keys not strictly ascending: {key:?} after {cur_key:?}"
            )));
        }
        let lcp = common_prefix_len(&cur_key, &key);
        if self.stack.last().is_none_or(|f| f.path.len() < lcp) {
            self.stack.push(BranchFrame::new(cur_key.slice(..lcp)));
        }
        self.attach_leaf(cur_key, cur_val, on_node)?;
        self.collapse_above(lcp, on_node)?;
        Ok(())
    }

    fn finish<F>(mut self, on_node: &mut F) -> Result<B256, BootstrapError>
    where
        F: FnMut(Nibbles, B256, Bytes) -> Result<(), BootstrapError>,
    {
        let Some((last_key, last_val)) = self.pending.take() else {
            return Ok(EMPTY_ROOT_HASH);
        };
        if self.stack.is_empty() {
            let root_node = TrieNode::Leaf(LeafNode::new(last_key, last_val));
            let rlp = alloy_rlp::encode(&root_node);
            let hash = keccak256(&rlp);
            on_node(Nibbles::default(), hash, Bytes::from(rlp))?;
            return Ok(hash);
        }

        self.attach_leaf(last_key, last_val, on_node)?;
        let bottom_depth = self.stack[0].path.len();
        self.collapse_above(bottom_depth, on_node)?;
        debug_assert_eq!(self.stack.len(), 1);

        let frame = self.stack.pop().expect("bottom frame exists");
        let branch_node = build_branch_node(frame.children);
        if frame.path.is_empty() {
            let rlp = alloy_rlp::encode(&branch_node);
            let hash = keccak256(&rlp);
            on_node(Nibbles::default(), hash, Bytes::from(rlp))?;
            Ok(hash)
        } else {
            let branch_ref = Self::emit_child(frame.path, branch_node, on_node)?;
            let ext_node = TrieNode::Extension(ExtensionNode::new(frame.path, branch_ref));
            let rlp = alloy_rlp::encode(&ext_node);
            let hash = keccak256(&rlp);
            on_node(Nibbles::default(), hash, Bytes::from(rlp))?;
            Ok(hash)
        }
    }
}

/// Receives post-order hashed trie nodes from [`StreamingMptEmitter`], retains
/// only upper-trie nodes (`path.len() < depth`), and flushes each completed
/// bottom `prefix` bucket immediately as a canonical BFS zstd [`SubtreeBlob`].
struct StreamingTrieSink {
    depth: PackDepth,
    zstd_level: i32,
    upper: HashMap<Nibbles, Bytes>,
    current_prefix: Option<u32>,
    current_bucket: HashMap<Nibbles, (B256, Bytes)>,
    current_root: Option<(Nibbles, B256)>,
    subtrees_emitted: u64,
    total_zstd_bytes: u64,
}

impl StreamingTrieSink {
    fn new(depth: PackDepth, zstd_level: i32) -> Self {
        Self {
            depth,
            zstd_level,
            upper: HashMap::new(),
            current_prefix: None,
            current_bucket: HashMap::new(),
            current_root: None,
            subtrees_emitted: 0,
            total_zstd_bytes: 0,
        }
    }

    fn on_node<F>(
        &mut self,
        path: Nibbles,
        hash: B256,
        rlp: Bytes,
        on_subtree: &mut F,
    ) -> Result<(), BootstrapError>
    where
        F: FnMut(u32, Vec<u8>) -> Result<(), BootstrapError>,
    {
        let depth_nibbles = self.depth.nibbles();
        if path.len() < depth_nibbles {
            self.upper.insert(path, rlp);
            return Ok(());
        }
        let prefix = nibbles_prefix_u32(&path, depth_nibbles)
            .expect("path.len() >= depth_nibbles guarantees prefix");
        if self.current_prefix != Some(prefix) {
            self.flush_current_bucket(on_subtree)?;
            self.current_prefix = Some(prefix);
        }
        self.current_bucket.insert(path, (hash, rlp));
        // Post-order emission guarantees the last node emitted for a prefix is
        // the unique entry-point root of that bottom subtree bucket.
        self.current_root = Some((path, hash));
        Ok(())
    }

    fn flush_current_bucket<F>(&mut self, on_subtree: &mut F) -> Result<(), BootstrapError>
    where
        F: FnMut(u32, Vec<u8>) -> Result<(), BootstrapError>,
    {
        let Some(prefix) = self.current_prefix.take() else {
            return Ok(());
        };
        let Some((root_path, root_hash)) = self.current_root.take() else {
            return Ok(());
        };
        let bucket = std::mem::take(&mut self.current_bucket);
        let nodes =
            collect_canonical_bfs(&bucket, root_path, root_hash).map_err(BootstrapError::Trie)?;
        if nodes.len() != bucket.len() {
            return Err(BootstrapError::Trie(format!(
                "bottom subtree bucket {prefix:#x} has unreachable nodes ({} reachable vs {} emitted)",
                nodes.len(),
                bucket.len()
            )));
        }
        let blob = SubtreeBlob::new(root_hash, nodes);
        let encoded = blob.encode_zstd(self.zstd_level).map_err(BootstrapError::Trie)?;
        self.total_zstd_bytes = self.total_zstd_bytes.saturating_add(encoded.len() as u64);
        self.subtrees_emitted += 1;
        on_subtree(prefix, encoded)
    }
}

/// Rolling pack writer that stages ~`target_pack_bytes` packs directly into S3
/// via [`PackStore::upload_staged_pack`] without touching `manifest.json`.
struct RollingPackWriter<'a, S: ObjectStore> {
    pack_store: &'a PackStore<S>,
    kind: PackKind,
    block_number: u64,
    zstd_level: i32,
    target_pack_bytes: usize,
    cur: Option<(u32, PackBuilder)>,
}

impl<'a, S: ObjectStore> RollingPackWriter<'a, S> {
    fn new(
        pack_store: &'a PackStore<S>,
        kind: PackKind,
        block_number: u64,
        zstd_level: i32,
        target_pack_bytes: usize,
    ) -> Self {
        Self {
            pack_store,
            kind,
            block_number,
            zstd_level,
            target_pack_bytes: target_pack_bytes.max(1),
            cur: None,
        }
    }

    fn push_blob(
        &mut self,
        next_pack_id: &mut u32,
        active_packs: &mut Vec<PackMeta>,
        key: PackEntryKey,
        blob: &[u8],
    ) -> Result<PackPtr, BootstrapError> {
        let should_flush = match &self.cur {
            Some((_, builder)) => {
                !builder.is_empty()
                    && (builder.payload_bytes() as usize).saturating_add(blob.len())
                        > self.target_pack_bytes
            }
            None => false,
        };
        if should_flush {
            self.flush_active(active_packs)?;
        }

        if self.cur.is_none() {
            let id = *next_pack_id;
            *next_pack_id = next_pack_id
                .checked_add(1)
                .ok_or_else(|| BootstrapError::Trie("pack_id overflow during bootstrap".into()))?;
            self.cur = Some((id, PackBuilder::new(self.kind, self.block_number, self.zstd_level)));
        }

        let (pack_id, builder) = self.cur.as_mut().expect("initialized above");
        let (offset, len) = builder.push_blob(key, blob)?;
        let ptr = PackPtr { pack_id: *pack_id, offset, len };

        if (builder.payload_bytes() as usize) >= self.target_pack_bytes {
            self.flush_active(active_packs)?;
        }
        Ok(ptr)
    }

    fn flush_active(&mut self, active_packs: &mut Vec<PackMeta>) -> Result<(), BootstrapError> {
        let Some((pack_id, builder)) = self.cur.take() else {
            return Ok(());
        };
        if builder.is_empty() {
            return Ok(());
        }
        let (pack_bytes, payload_bytes, _entries) = builder.finish()?;
        self.pack_store.upload_staged_pack(pack_id, pack_bytes)?;
        active_packs.push(PackMeta {
            pack_id,
            total_bytes: payload_bytes,
            live_bytes: payload_bytes,
            kind: self.kind,
            retired_at_epoch: None,
            retired_at_unix: 0,
        });
        Ok(())
    }
}

// ============================================================================
// Bootstrap Export Pipeline (Streaming, O(1)-Bucket RAM, Single Atomic Commit)
// ============================================================================

fn record_subtree_blob<S: ObjectStore>(
    writer: &mut RollingPackWriter<'_, S>,
    next_pack_id: &mut u32,
    active_packs: &mut Vec<PackMeta>,
    snapshot: &mut FinalizedSnapshot,
    key: SubtreeKey,
    encoded: &[u8],
) -> Result<(), BootstrapError> {
    let ptr = writer.push_blob(next_pack_id, active_packs, PackEntryKey::Subtree(key), encoded)?;
    snapshot.set_subtree_ptr(key, ptr);
    Ok(())
}

/// Export a complete verified state snapshot from `source` into S3 via [`PackStore`].
///
/// Guarantees:
/// - Validates the anchor header RLP (`keccak256 == block_hash`, `number`, `state_root`),
///   recomputes every contract's `storage_root` and the full account `state_root`, and
///   hash-verifies every referenced bytecode BEFORE committing `manifest.json`.
/// - Streams storage and account tries through [`StreamingMptEmitter`] in O(64)-stack /
///   O(1)-bucket RAM, staging rolling ~1 GiB packs via [`PackStore::upload_staged_pack`].
/// - Commits the initial checkpoint + `manifest.json` ONCE atomically at the very end via
///   [`PackStore::commit_bootstrap`], so a mid-export crash never leaves a partial manifest.
pub fn export_snapshot<S: ObjectStore, Src: StateSnapshotSource>(
    store: Arc<S>,
    config: OriginConfig,
    source: &Src,
    dense_accounts: bool,
) -> Result<ExportReport, BootstrapError> {
    export_snapshot_with_pack_target(
        store,
        config,
        source,
        dense_accounts,
        TARGET_BOOTSTRAP_PACK_BYTES,
    )
}

/// Configurable-pack-size variant of [`export_snapshot`] (primarily for tests
/// exercising multi-pack rolling staging without gigabytes of synthetic data).
pub fn export_snapshot_with_pack_target<S: ObjectStore, Src: StateSnapshotSource>(
    store: Arc<S>,
    config: OriginConfig,
    source: &Src,
    dense_accounts: bool,
    target_pack_bytes: usize,
) -> Result<ExportReport, BootstrapError> {
    let block_number = source.block_number();
    let block_hash = source.block_hash();
    let expected_state_root = source.state_root();
    let raw_header = source.raw_header();

    if raw_header.is_empty() {
        return Err(BootstrapError::InvalidSnapshot("anchor raw_header is empty".into()));
    }
    let actual_header_hash = keccak256(&raw_header);
    if actual_header_hash != block_hash {
        return Err(BootstrapError::CorruptHeader {
            expected: block_hash,
            actual: actual_header_hash,
        });
    }
    let decoded_header = ethlight_head::verify_rlp_header(&raw_header, block_hash)
        .map_err(|e| BootstrapError::InvalidSnapshot(format!("invalid anchor header RLP: {e}")))?;
    if decoded_header.number != block_number {
        return Err(BootstrapError::InvalidSnapshot(format!(
            "anchor header number {} != source block_number {block_number}",
            decoded_header.number
        )));
    }
    if decoded_header.state_root != expected_state_root {
        return Err(BootstrapError::InvalidSnapshot(format!(
            "anchor header state_root {:#x} != source state_root {expected_state_root:#x}",
            decoded_header.state_root
        )));
    }

    // Preflight: fail fast if the target bucket already holds a live `manifest.json`
    // so an accidental re-run does not burn hours of upload bandwidth before CAS fails.
    match store.head_len(crate::packs::MANIFEST_KEY) {
        Ok(_) => {
            return Err(BootstrapError::Store(StoreError::PreconditionFailed(format!(
                "{} already exists in target bucket; refusing to overwrite existing snapshot",
                crate::packs::MANIFEST_KEY
            ))));
        }
        Err(StoreError::NotFound(_)) => {}
        Err(e) => return Err(BootstrapError::Store(e)),
    }

    let zstd_level = config.packs.zstd_level;
    let pack_store = if dense_accounts {
        PackStore::new_dense(store, config)
    } else {
        PackStore::new_sparse(store, config)
    };

    let mut snapshot = FinalizedSnapshot::empty_authoritative(dense_accounts);
    snapshot.manifest_seq = 1;
    snapshot.finalized_number = block_number;
    snapshot.finalized_hash = block_hash;
    snapshot.finalized_state_root = expected_state_root;

    let mut next_pack_id: u32 = 1;
    let mut active_packs: Vec<PackMeta> = Vec::new();
    let mut mut_writer = RollingPackWriter::new(
        &pack_store,
        PackKind::Mutable,
        block_number,
        zstd_level,
        target_pack_bytes,
    );

    let mut referenced_code_hashes: HashSet<B256> = HashSet::new();
    let mut accounts_exported: u64 = 0;
    let mut contracts_exported: u64 = 0;
    let mut storage_subtrees: u64 = 0;
    let mut legacy_empty_accounts: u64 = 0;

    // Reusable small-contract buffer (at most D0 cap = 256 slots, ~16 KiB) so
    // 99.9% of contracts finish in a single cursor pass without a second seek.
    let small_cap = TARGET_STORAGE_LEAVES_PER_BUCKET as usize;
    let mut small_storage_buf: Vec<(B256, Vec<u8>)> = Vec::with_capacity(small_cap);

    // Account streaming sink + emitter (zero closure borrow conflicts).
    let mut acct_sink = StreamingTrieSink::new(PackDepth::D6, zstd_level);
    let mut acct_emitter = StreamingMptEmitter::new();

    let mut prev_owner: Option<B256> = None;
    for item in source.accounts()? {
        let (owner, acc) = item?;
        if let Some(prev) = prev_owner {
            if owner <= prev {
                return Err(BootstrapError::InvalidSnapshot(format!(
                    "accounts iterator not strictly ascending: {owner:#x} after {prev:#x}"
                )));
            }
        }
        prev_owner = Some(owner);

        // Stream contract storage without ever holding a giant `Vec` in RAM:
        // - Pass 1 buffers up to 256 non-zero slots (D0); if a 257th arrives,
        //   it immediately drops the buffer, finishes counting leaves in O(1) RAM,
        //   chooses `depth`, and runs Pass 2 streaming directly into `mut_writer`.
        small_storage_buf.clear();
        let mut leaf_count: u64 = 0;
        let mut overflowed_small = false;
        let mut prev_slot: Option<B256> = None;

        for slot_item in source.contract_storage(owner)? {
            let (hashed_slot, value) = slot_item?;
            if let Some(prev) = prev_slot {
                if hashed_slot <= prev {
                    return Err(BootstrapError::InvalidSnapshot(format!(
                        "storage iterator for {owner:#x} not strictly ascending: {hashed_slot:#x} after {prev:#x}"
                    )));
                }
            }
            prev_slot = Some(hashed_slot);
            if value.is_zero() {
                continue;
            }
            leaf_count += 1;
            if !overflowed_small {
                if small_storage_buf.len() < small_cap {
                    small_storage_buf.push((hashed_slot, alloy_rlp::encode(value)));
                } else {
                    small_storage_buf.clear();
                    overflowed_small = true;
                }
            }
        }

        let storage_root = if leaf_count == 0 {
            EMPTY_ROOT_HASH
        } else {
            let depth = choose_storage_pack_depth(leaf_count);
            let mut stor_sink = StreamingTrieSink::new(depth, zstd_level);
            let mut stor_emitter = StreamingMptEmitter::new();
            let mut on_stor_subtree = |prefix: u32, encoded: Vec<u8>| {
                record_subtree_blob(
                    &mut mut_writer,
                    &mut next_pack_id,
                    &mut active_packs,
                    &mut snapshot,
                    SubtreeKey::Storage { owner, depth, prefix },
                    &encoded,
                )
            };
            let mut on_stor_node = |path: Nibbles, hash: B256, rlp: Bytes| {
                stor_sink.on_node(path, hash, rlp, &mut on_stor_subtree)
            };

            if !overflowed_small {
                for (hashed_slot, rlp_val) in small_storage_buf.drain(..) {
                    stor_emitter.add_leaf(
                        Nibbles::unpack(hashed_slot),
                        rlp_val,
                        &mut on_stor_node,
                    )?;
                }
            } else {
                for slot_item in source.contract_storage(owner)? {
                    let (hashed_slot, value) = slot_item?;
                    if value.is_zero() {
                        continue;
                    }
                    stor_emitter.add_leaf(
                        Nibbles::unpack(hashed_slot),
                        alloy_rlp::encode(value),
                        &mut on_stor_node,
                    )?;
                }
            }
            let root = stor_emitter.finish(&mut on_stor_node)?;
            drop(on_stor_node);
            stor_sink.flush_current_bucket(&mut on_stor_subtree)?;
            drop(on_stor_subtree);

            storage_subtrees = storage_subtrees.saturating_add(stor_sink.subtrees_emitted);
            if !stor_sink.upper.is_empty() {
                snapshot.upper_storage.insert(owner, Arc::new(stor_sink.upper));
            }
            snapshot.set_contract_meta(
                owner,
                ContractMeta::new(depth, leaf_count, stor_sink.total_zstd_bytes),
            );
            contracts_exported += 1;
            root
        };

        let trie_acc = TrieAccount {
            nonce: acc.nonce,
            balance: acc.balance,
            storage_root,
            code_hash: acc.code_hash,
        };

        if trie_acc.nonce == 0
            && trie_acc.balance.is_zero()
            && trie_acc.code_hash == KECCAK256_EMPTY
            && trie_acc.storage_root == EMPTY_ROOT_HASH
        {
            legacy_empty_accounts += 1;
        }

        if trie_acc.code_hash != KECCAK256_EMPTY {
            referenced_code_hashes.insert(trie_acc.code_hash);
        }

        let mut on_acct_subtree = |prefix: u32, encoded: Vec<u8>| {
            record_subtree_blob(
                &mut mut_writer,
                &mut next_pack_id,
                &mut active_packs,
                &mut snapshot,
                SubtreeKey::Account(prefix),
                &encoded,
            )
        };
        let mut on_acct_node = |path: Nibbles, hash: B256, rlp: Bytes| {
            acct_sink.on_node(path, hash, rlp, &mut on_acct_subtree)
        };
        acct_emitter.add_leaf(
            Nibbles::unpack(owner),
            alloy_rlp::encode(&trie_acc),
            &mut on_acct_node,
        )?;
        accounts_exported += 1;
    }

    if legacy_empty_accounts > 0 {
        tracing::warn!(
            block_number,
            legacy_empty_accounts,
            "bootstrap source contains EIP-161 empty accounts"
        );
    }

    let recomputed_state_root = {
        let mut on_acct_subtree = |prefix: u32, encoded: Vec<u8>| {
            record_subtree_blob(
                &mut mut_writer,
                &mut next_pack_id,
                &mut active_packs,
                &mut snapshot,
                SubtreeKey::Account(prefix),
                &encoded,
            )
        };
        let mut on_acct_node = |path: Nibbles, hash: B256, rlp: Bytes| {
            acct_sink.on_node(path, hash, rlp, &mut on_acct_subtree)
        };
        let root = acct_emitter.finish(&mut on_acct_node)?;
        drop(on_acct_node);
        acct_sink.flush_current_bucket(&mut on_acct_subtree)?;
        root
    };
    let account_subtrees = acct_sink.subtrees_emitted;

    // Verify `state_root` BEFORE finalizing packs or committing `manifest.json`!
    if recomputed_state_root != expected_state_root {
        return Err(BootstrapError::StateRootMismatch {
            expected: expected_state_root,
            actual: recomputed_state_root,
        });
    }

    for (path, bytes) in acct_sink.upper {
        snapshot.upper_account.insert(path, bytes);
    }

    // Stream anchor header and bytecodes into rolling immutable packs, zstd-compressed
    // to match `PackStore::get_immutable_by_ptr` and verifying every hash.
    let mut imm_writer = RollingPackWriter::new(
        &pack_store,
        PackKind::Immutable,
        block_number,
        zstd_level,
        target_pack_bytes,
    );
    let header_zstd = zstd::stream::encode_all(std::io::Cursor::new(raw_header.as_ref()), zstd_level)
        .map_err(|e| BootstrapError::Store(StoreError::Backend(format!("zstd encode header: {e}"))))?;
    let header_ptr = imm_writer.push_blob(
        &mut next_pack_id,
        &mut active_packs,
        PackEntryKey::Immutable { kind: ImmutableKind::Header, hash: block_hash },
        &header_zstd,
    )?;
    snapshot.set_immutable_ptr(ImmutableKind::Header, block_hash, header_ptr);

    let mut seen_codes: HashSet<B256> = HashSet::new();
    let mut bytecodes_exported: u64 = 0;
    for item in source.bytecodes()? {
        let (code_hash, bytecode) = item?;
        if bytecode.is_empty() {
            if code_hash != KECCAK256_EMPTY {
                return Err(BootstrapError::CorruptBytecode {
                    expected: code_hash,
                    actual: KECCAK256_EMPTY,
                });
            }
            continue;
        }
        let actual = keccak256(&bytecode);
        if actual != code_hash {
            return Err(BootstrapError::CorruptBytecode { expected: code_hash, actual });
        }
        if seen_codes.insert(code_hash) {
            let code_zstd =
                zstd::stream::encode_all(std::io::Cursor::new(bytecode.as_ref()), zstd_level)
                    .map_err(|e| {
                        BootstrapError::Store(StoreError::Backend(format!(
                            "zstd encode bytecode: {e}"
                        )))
                    })?;
            let ptr = imm_writer.push_blob(
                &mut next_pack_id,
                &mut active_packs,
                PackEntryKey::Immutable { kind: ImmutableKind::Bytecode, hash: code_hash },
                &code_zstd,
            )?;
            snapshot.set_immutable_ptr(ImmutableKind::Bytecode, code_hash, ptr);
            bytecodes_exported += 1;
        }
    }

    for &code_hash in &referenced_code_hashes {
        if !seen_codes.contains(&code_hash) {
            return Err(BootstrapError::MissingBytecode { code_hash });
        }
    }

    // Flush remaining staged packs now that every root and bytecode has verified.
    mut_writer.flush_active(&mut active_packs)?;
    imm_writer.flush_active(&mut active_packs)?;

    // Single atomic final manifest + checkpoint commit.
    let mut manifest = Manifest::default();
    manifest.seq = 1;
    manifest.finalized_number = block_number;
    manifest.finalized_hash = block_hash;
    manifest.finalized_state_root = recomputed_state_root;
    manifest.latest_checkpoint_seq = Some(1);
    manifest.next_pack_id = next_pack_id;
    manifest.active_packs = active_packs;
    manifest.packs_since_checkpoint = Vec::new();

    pack_store.commit_bootstrap(manifest, snapshot)?;

    Ok(ExportReport {
        block_number,
        block_hash,
        state_root: recomputed_state_root,
        accounts_exported,
        contracts_exported,
        account_subtrees,
        storage_subtrees,
        bytecodes_exported,
        manifest_seq: 1,
    })
}

// ============================================================================
// O(1)-Memory Full S3 Snapshot Verification Pipeline
// ============================================================================

/// Recover [`PackStore`] from S3 and exhaustively verify the entire snapshot
/// using strictly O(1) subtree cache memory:
/// 1. Recovers `manifest.json` + checkpoint + any `packs_since_checkpoint`.
/// 2. Asserts `manifest.finalized_hash == expected_block_hash` if provided.
/// 3. Fetches, hash-verifies, and RLP-decodes the anchor header (`ImmutableKind::Header`),
///    checking `decoded.state_root == manifest.finalized_state_root` and
///    `decoded.number == manifest.finalized_number`.
/// 4. Walks the ENTIRE account trie from `manifest.finalized_state_root` (upper + every
///    referenced depth-6 [`SubtreeBlob`] in S3 via a 1-entry cache), checking every node hash,
///    embedded node, and canonical account RLP, and recomputing `state_root`.
/// 5. For every account with `storage_root != EMPTY_ROOT_HASH`: requires `ContractMeta`,
///    walks its ENTIRE storage trie at `meta.depth` (1-entry cache), cross-checks leaf count,
///    and recomputes `storage_root`.
/// 6. For every account with `code_hash != KECCAK256_EMPTY`: fetches its bytecode from S3
///    and asserts `keccak256(code) == code_hash`.
pub fn verify_snapshot<S: ObjectStore>(
    store: Arc<S>,
    config: OriginConfig,
    dense_accounts: bool,
    expected_block_hash: Option<B256>,
) -> Result<VerifyReport, BootstrapError> {
    let pack_store = if dense_accounts {
        PackStore::recover(store, config)?
    } else {
        PackStore::recover_sparse(store, config)?
    };
    let manifest = pack_store.manifest();
    let snap = pack_store.snapshot();
    let block_number = manifest.finalized_number;
    let block_hash = manifest.finalized_hash;
    let state_root = manifest.finalized_state_root;

    if let Some(exp) = expected_block_hash {
        if block_hash != exp {
            return Err(BootstrapError::CorruptHeader { expected: exp, actual: block_hash });
        }
    }

    // 1. Fetch, hash-verify, and RLP-decode the anchor header.
    let header_ptr = snap.immutable_ptr(ImmutableKind::Header, &block_hash);
    if header_ptr.is_empty() {
        return Err(BootstrapError::MissingHeader { block_hash });
    }
    let raw_header =
        pack_store.get_immutable_by_ptr(ImmutableKind::Header, &block_hash, header_ptr)?;
    let actual_header_hash = keccak256(&raw_header);
    if actual_header_hash != block_hash {
        return Err(BootstrapError::CorruptHeader {
            expected: block_hash,
            actual: actual_header_hash,
        });
    }
    let decoded_header = ethlight_head::verify_rlp_header(&raw_header, block_hash)
        .map_err(|e| BootstrapError::InvalidSnapshot(format!("anchor header RLP invalid: {e}")))?;
    if decoded_header.state_root != state_root {
        return Err(BootstrapError::StateRootMismatch {
            expected: decoded_header.state_root,
            actual: state_root,
        });
    }
    if decoded_header.number != block_number {
        return Err(BootstrapError::InvalidSnapshot(format!(
            "anchor header number {} != manifest finalized_number {block_number}",
            decoded_header.number
        )));
    }

    let mut acct_hb = HashBuilder::default();
    let mut prev_acct_key: Option<Nibbles> = None;
    let mut accounts_verified: u64 = 0;
    let mut contracts_verified: u64 = 0;
    let mut storage_nodes_verified: u64 = 0;
    let mut verified_bytecodes: HashSet<B256> = HashSet::new();

    // 2. Walk the entire account trie in canonical ascending nibble order (1-entry cache).
    let account_nodes_verified = walk_and_verify_trie(
        &pack_store,
        &snap,
        None,
        state_root,
        PackDepth::D6,
        &|p| snap.upper_account_node(p).cloned(),
        &mut |full_key, leaf_rlp| {
            if let Some(prev) = prev_acct_key {
                if full_key <= prev {
                    return Err(BootstrapError::Trie(format!(
                        "account trie keys out of order: {full_key:?} after {prev:?}"
                    )));
                }
            }
            prev_acct_key = Some(full_key);

            let owner = nibbles_to_b256(&full_key)?;
            let account = TrieAccount::decode(&mut &leaf_rlp[..]).map_err(|e| {
                BootstrapError::Trie(format!("decode account leaf for {owner:#x}: {e}"))
            })?;
            let canonical_rlp = alloy_rlp::encode(&account);
            if canonical_rlp != leaf_rlp {
                return Err(BootstrapError::Trie(format!(
                    "non-canonical account leaf RLP for {owner:#x}"
                )));
            }

            acct_hb.add_leaf(full_key, &leaf_rlp);
            accounts_verified += 1;

            // 3. Verify complete storage trie if non-empty (requiring ContractMeta!).
            if account.storage_root != EMPTY_ROOT_HASH {
                let meta = snap.contract_meta(&owner).ok_or_else(|| {
                    BootstrapError::InvalidSnapshot(format!(
                        "missing ContractMeta for contract {owner:#x} (storage_root {:#x})",
                        account.storage_root
                    ))
                })?;
                if meta.approx_leaves == 0 {
                    return Err(BootstrapError::InvalidSnapshot(format!(
                        "ContractMeta for {owner:#x} has approx_leaves == 0 despite non-empty storage_root {:#x}",
                        account.storage_root
                    )));
                }

                let mut stor_hb = HashBuilder::default();
                let mut prev_slot_key: Option<Nibbles> = None;
                let mut walked_leaves: u64 = 0;

                let stor_nodes = walk_and_verify_trie(
                    &pack_store,
                    &snap,
                    Some(owner),
                    account.storage_root,
                    meta.depth,
                    &|p| snap.upper_storage_node(&owner, p).cloned(),
                    &mut |slot_key, slot_rlp| {
                        if let Some(prev) = prev_slot_key {
                            if slot_key <= prev {
                                return Err(BootstrapError::Trie(format!(
                                    "storage trie keys out of order for {owner:#x}: {slot_key:?} after {prev:?}"
                                )));
                            }
                        }
                        prev_slot_key = Some(slot_key);

                        let val = U256::decode(&mut &slot_rlp[..]).map_err(|e| {
                            BootstrapError::Trie(format!(
                                "decode storage leaf for {owner:#x} at {slot_key:?}: {e}"
                            ))
                        })?;
                        if val.is_zero() {
                            return Err(BootstrapError::Trie(format!(
                                "illegal zero storage leaf in trie for {owner:#x} at {slot_key:?}"
                            )));
                        }
                        if alloy_rlp::encode(val) != slot_rlp {
                            return Err(BootstrapError::Trie(format!(
                                "non-canonical storage leaf RLP for {owner:#x} at {slot_key:?}"
                            )));
                        }
                        stor_hb.add_leaf(slot_key, &slot_rlp);
                        walked_leaves += 1;
                        Ok(())
                    },
                )?;

                let recomputed_storage_root = stor_hb.root();
                if recomputed_storage_root != account.storage_root {
                    return Err(BootstrapError::StorageRootMismatch {
                        owner,
                        expected: account.storage_root,
                        actual: recomputed_storage_root,
                    });
                }
                if walked_leaves == 0 {
                    return Err(BootstrapError::InvalidSnapshot(format!(
                        "walked 0 storage leaves for {owner:#x} despite non-empty storage_root"
                    )));
                }
                if manifest.seq == 1 && meta.approx_leaves != walked_leaves {
                    return Err(BootstrapError::InvalidSnapshot(format!(
                        "ContractMeta approx_leaves {} != walked {} for {owner:#x} at bootstrap seq=1",
                        meta.approx_leaves, walked_leaves
                    )));
                }

                storage_nodes_verified += stor_nodes;
                contracts_verified += 1;
            }

            // 4. Verify contract bytecode if non-empty.
            if account.code_hash != KECCAK256_EMPTY && verified_bytecodes.insert(account.code_hash)
            {
                let code_ptr = snap.immutable_ptr(ImmutableKind::Bytecode, &account.code_hash);
                if code_ptr.is_empty() {
                    return Err(BootstrapError::MissingBytecode { code_hash: account.code_hash });
                }
                let code = pack_store.get_immutable_by_ptr(
                    ImmutableKind::Bytecode,
                    &account.code_hash,
                    code_ptr,
                )?;
                let actual = keccak256(&code);
                if actual != account.code_hash {
                    return Err(BootstrapError::CorruptBytecode {
                        expected: account.code_hash,
                        actual,
                    });
                }
            }

            Ok(())
        },
    )?;

    let recomputed_state_root = acct_hb.root();
    if recomputed_state_root != state_root {
        return Err(BootstrapError::StateRootMismatch {
            expected: state_root,
            actual: recomputed_state_root,
        });
    }

    Ok(VerifyReport {
        block_number,
        block_hash,
        state_root,
        account_nodes_verified,
        storage_nodes_verified,
        accounts_verified,
        contracts_verified,
        bytecodes_verified: verified_bytecodes.len() as u64,
    })
}

// ============================================================================
// O(1)-Cache Exhaustive Trie Walker
// ============================================================================

/// 1-entry subtree cache: DFS visits nibble prefixes in strictly ascending order,
/// so each bottom subtree is fetched at most once and memory is strictly O(1).
type OneEntrySubtreeCache = Option<(u32, HashMap<B256, Bytes>)>;

/// Exhaustively walk a trie from `expected_root`, verifying every hashed node (upper and
/// bottom S3 subtrees) and every embedded node, invoking `on_leaf` in ascending key order.
fn walk_and_verify_trie<S, U, F>(
    pack_store: &PackStore<S>,
    snap: &FinalizedSnapshot,
    owner: Option<B256>,
    expected_root: B256,
    pack_depth: PackDepth,
    upper_lookup: &U,
    on_leaf: &mut F,
) -> Result<u64, BootstrapError>
where
    S: ObjectStore,
    U: Fn(&Nibbles) -> Option<Bytes>,
    F: FnMut(Nibbles, Vec<u8>) -> Result<(), BootstrapError>,
{
    if expected_root == EMPTY_ROOT_HASH {
        return Ok(0);
    }

    let mut subtree_cache: OneEntrySubtreeCache = None;
    let mut nodes_verified: u64 = 0;

    walk_hashed_node(
        pack_store,
        snap,
        owner,
        Nibbles::default(),
        expected_root,
        pack_depth,
        upper_lookup,
        &mut subtree_cache,
        &mut nodes_verified,
        on_leaf,
    )?;

    Ok(nodes_verified)
}

#[allow(clippy::too_many_arguments)]
fn walk_hashed_node<S, U, F>(
    pack_store: &PackStore<S>,
    snap: &FinalizedSnapshot,
    owner: Option<B256>,
    path: Nibbles,
    expected_hash: B256,
    pack_depth: PackDepth,
    upper_lookup: &U,
    subtree_cache: &mut OneEntrySubtreeCache,
    nodes_verified: &mut u64,
    on_leaf: &mut F,
) -> Result<(), BootstrapError>
where
    S: ObjectStore,
    U: Fn(&Nibbles) -> Option<Bytes>,
    F: FnMut(Nibbles, Vec<u8>) -> Result<(), BootstrapError>,
{
    if path.len() > 64 {
        return Err(BootstrapError::CorruptNode {
            owner,
            path,
            expected: expected_hash,
            actual: B256::ZERO,
            reason: "trie path exceeds 64 nibbles".into(),
        });
    }

    let depth_nibbles = pack_depth.nibbles();
    let raw: Bytes = if path.len() < depth_nibbles {
        let bytes = upper_lookup(&path).ok_or(BootstrapError::MissingNode {
            owner,
            path,
            expected: expected_hash,
        })?;
        let actual = keccak256(&bytes);
        if actual != expected_hash {
            return Err(BootstrapError::CorruptNode {
                owner,
                path,
                expected: expected_hash,
                actual,
                reason: "upper trie node hash mismatch".into(),
            });
        }
        bytes
    } else {
        let prefix = nibbles_prefix_u32(&path, depth_nibbles)
            .expect("path.len() >= depth_nibbles guarantees prefix");
        let key = match owner {
            None => SubtreeKey::Account(prefix),
            Some(o) => SubtreeKey::Storage { owner: o, depth: pack_depth, prefix },
        };

        let cache_hit = subtree_cache.as_ref().is_some_and(|(p, _)| *p == prefix);
        if !cache_hit {
            let ptr = snap.subtree_ptr(&key);
            if ptr.is_empty() {
                return Err(BootstrapError::MissingSubtree { key, path, expected: expected_hash });
            }
            let zstd_bytes = pack_store.get_range_by_ptr(ptr)?;
            let blob = SubtreeBlob::decode_zstd_checked(
                &zstd_bytes,
                expected_hash,
                MAX_SUBTREE_RAW_BYTES,
            )
            .map_err(|reason| BootstrapError::CorruptNode {
                owner,
                path,
                expected: expected_hash,
                actual: B256::ZERO,
                reason: format!("corrupt subtree blob {key:?}: {reason}"),
            })?;
            let mut node_map = HashMap::with_capacity(blob.nodes.len());
            for node in blob.nodes {
                node_map.insert(keccak256(&node), node);
            }
            *subtree_cache = Some((prefix, node_map));
        }

        let (_, node_map) = subtree_cache.as_ref().expect("populated above");
        let bytes = node_map.get(&expected_hash).cloned().ok_or_else(|| {
            BootstrapError::CorruptNode {
                owner,
                path,
                expected: expected_hash,
                actual: B256::ZERO,
                reason: format!("referenced node {expected_hash:#x} missing from subtree {key:?}"),
            }
        })?;
        let actual = keccak256(&bytes);
        if actual != expected_hash {
            return Err(BootstrapError::CorruptNode {
                owner,
                path,
                expected: expected_hash,
                actual,
                reason: format!("bottom node hash mismatch in subtree {key:?}"),
            });
        }
        bytes
    };

    *nodes_verified += 1;

    let decoded = TrieNode::decode(&mut &raw[..]).map_err(|e| BootstrapError::CorruptNode {
        owner,
        path,
        expected: expected_hash,
        actual: keccak256(&raw),
        reason: format!("invalid MPT node RLP: {e}"),
    })?;

    visit_decoded_node(
        pack_store,
        snap,
        owner,
        path,
        expected_hash,
        decoded,
        pack_depth,
        upper_lookup,
        subtree_cache,
        nodes_verified,
        on_leaf,
    )
}

#[allow(clippy::too_many_arguments)]
fn visit_decoded_node<S, U, F>(
    pack_store: &PackStore<S>,
    snap: &FinalizedSnapshot,
    owner: Option<B256>,
    path: Nibbles,
    parent_hash: B256,
    node: TrieNode,
    pack_depth: PackDepth,
    upper_lookup: &U,
    subtree_cache: &mut OneEntrySubtreeCache,
    nodes_verified: &mut u64,
    on_leaf: &mut F,
) -> Result<(), BootstrapError>
where
    S: ObjectStore,
    U: Fn(&Nibbles) -> Option<Bytes>,
    F: FnMut(Nibbles, Vec<u8>) -> Result<(), BootstrapError>,
{
    match node {
        TrieNode::EmptyRoot => Err(BootstrapError::CorruptNode {
            owner,
            path,
            expected: parent_hash,
            actual: EMPTY_ROOT_HASH,
            reason: "unexpected EmptyRoot node inside non-empty trie".into(),
        }),
        TrieNode::Leaf(leaf) => {
            let full_key = path.join(&leaf.key);
            if full_key.len() != 64 {
                return Err(BootstrapError::CorruptNode {
                    owner,
                    path,
                    expected: parent_hash,
                    actual: parent_hash,
                    reason: format!("leaf key length {} != 64", full_key.len()),
                });
            }
            on_leaf(full_key, leaf.value)
        }
        TrieNode::Extension(ext) => {
            if ext.key.is_empty() {
                return Err(BootstrapError::CorruptNode {
                    owner,
                    path,
                    expected: parent_hash,
                    actual: parent_hash,
                    reason: "extension node has empty key".into(),
                });
            }
            let child_path = path.join(&ext.key);
            if child_path.len() > 64 {
                return Err(BootstrapError::CorruptNode {
                    owner,
                    path: child_path,
                    expected: parent_hash,
                    actual: parent_hash,
                    reason: "extension child path exceeds 64 nibbles".into(),
                });
            }
            match ext.child.as_hash() {
                Some(h) => walk_hashed_node(
                    pack_store,
                    snap,
                    owner,
                    child_path,
                    h,
                    pack_depth,
                    upper_lookup,
                    subtree_cache,
                    nodes_verified,
                    on_leaf,
                ),
                None => {
                    if ext.child.len() >= 32 {
                        return Err(BootstrapError::CorruptNode {
                            owner,
                            path: child_path,
                            expected: parent_hash,
                            actual: parent_hash,
                            reason: format!(
                                "invalid embedded extension child length {}",
                                ext.child.len()
                            ),
                        });
                    }
                    let embedded = TrieNode::decode(&mut ext.child.as_slice()).map_err(|e| {
                        BootstrapError::CorruptNode {
                            owner,
                            path: child_path,
                            expected: parent_hash,
                            actual: parent_hash,
                            reason: format!("invalid embedded extension child RLP: {e}"),
                        }
                    })?;
                    visit_decoded_node(
                        pack_store,
                        snap,
                        owner,
                        child_path,
                        parent_hash,
                        embedded,
                        pack_depth,
                        upper_lookup,
                        subtree_cache,
                        nodes_verified,
                        on_leaf,
                    )
                }
            }
        }
        TrieNode::Branch(branch) => {
            let mut child_count = 0usize;
            for (nib, child_opt) in branch.as_ref().children() {
                let Some(child) = child_opt else { continue };
                child_count += 1;
                let mut child_path = path;
                child_path.push(nib);
                if child_path.len() > 64 {
                    return Err(BootstrapError::CorruptNode {
                        owner,
                        path: child_path,
                        expected: parent_hash,
                        actual: parent_hash,
                        reason: "branch child path exceeds 64 nibbles".into(),
                    });
                }
                match child.as_hash() {
                    Some(h) => walk_hashed_node(
                        pack_store,
                        snap,
                        owner,
                        child_path,
                        h,
                        pack_depth,
                        upper_lookup,
                        subtree_cache,
                        nodes_verified,
                        on_leaf,
                    )?,
                    None => {
                        if child.len() >= 32 {
                            return Err(BootstrapError::CorruptNode {
                                owner,
                                path: child_path,
                                expected: parent_hash,
                                actual: parent_hash,
                                reason: format!(
                                    "invalid embedded branch child length {}",
                                    child.len()
                                ),
                            });
                        }
                        let embedded =
                            TrieNode::decode(&mut child.as_slice()).map_err(|e| {
                                BootstrapError::CorruptNode {
                                    owner,
                                    path: child_path,
                                    expected: parent_hash,
                                    actual: parent_hash,
                                    reason: format!("invalid embedded branch child RLP: {e}"),
                                }
                            })?;
                        visit_decoded_node(
                            pack_store,
                            snap,
                            owner,
                            child_path,
                            parent_hash,
                            embedded,
                            pack_depth,
                            upper_lookup,
                            subtree_cache,
                            nodes_verified,
                            on_leaf,
                        )?;
                    }
                }
            }
            if child_count < 2 {
                return Err(BootstrapError::CorruptNode {
                    owner,
                    path,
                    expected: parent_hash,
                    actual: parent_hash,
                    reason: format!("branch node has fewer than 2 children ({child_count})"),
                });
            }
            Ok(())
        }
    }
}

fn nibbles_to_b256(nibbles: &Nibbles) -> Result<B256, BootstrapError> {
    if nibbles.len() != 64 {
        return Err(BootstrapError::Trie(format!(
            "expected 64-nibble key, got {}",
            nibbles.len()
        )));
    }
    let packed = nibbles.pack();
    if packed.len() != 32 {
        return Err(BootstrapError::Trie(format!(
            "packed 64-nibble key had {} bytes",
            packed.len()
        )));
    }
    Ok(B256::from_slice(&packed))
}

// ============================================================================
// Optional Streaming Reth Datadir Adapter (`--features reth-export`)
// ============================================================================

#[cfg(feature = "reth-export")]
mod reth_adapter {
    use super::{BootstrapError, SnapshotAccount, StateSnapshotSource};
    use alloy_primitives::{keccak256, Bytes, B256, U256};
    use reth_ethereum::{
        provider::{
            db::{
                cursor::{DbCursorRO, DbDupCursorRO},
                database::Database,
                mdbx::DatabaseArguments,
                open_db_read_only, tables,
                transaction::DbTx,
                DatabaseEnv,
            },
            providers::StaticFileProvider,
        },
        storage::HeaderProvider,
        EthPrimitives,
    };
    use std::collections::VecDeque;
    use std::path::Path;
    use std::sync::Arc;

    /// Rows buffered per short-lived MDBX cursor chunk (< 1 MiB RAM).
    const RETH_CHUNK_SIZE: usize = 4_096;
    /// Bytecodes buffered per chunk (256 × <=24 KiB <= 6 MiB RAM).
    const RETH_BYTECODE_CHUNK_SIZE: usize = 256;

    /// Read-only streaming [`StateSnapshotSource`] backed by a frozen `reth` datadir.
    ///
    /// Opens `<datadir>/db` (MDBX read-only) and `<datadir>/static_files` at the
    /// finalized tip block recorded in the `Finish` stage checkpoint (or an explicit
    /// `block_number` that matches the frozen database head). Iterators stream in
    /// bounded chunks directly from MDBX cursors with O(1) memory overhead.
    pub struct RethSnapshotSource {
        db: Arc<DatabaseEnv>,
        block_number: u64,
        block_hash: B256,
        state_root: B256,
        raw_header: Bytes,
    }

    impl RethSnapshotSource {
        /// Open a frozen `reth` datadir read-only.
        ///
        /// If `expected_block` is `Some(n)`, asserts that the database's `Finish` stage
        /// checkpoint matches `n` (since `HashedAccounts` / `HashedStorages` represent
        /// the database tip state).
        pub fn open(
            datadir: impl AsRef<Path>,
            expected_block: Option<u64>,
        ) -> Result<Self, BootstrapError> {
            Self::open_with_header_rlp(datadir, expected_block, None)
        }

        /// Open a frozen `reth` datadir read-only, optionally supplying the verified
        /// canonical RLP execution header directly (allows exporting from `db/mdbx.dat`
        /// alone without extracting `static_files/`).
        pub fn open_with_header_rlp(
            datadir: impl AsRef<Path>,
            expected_block: Option<u64>,
            header_rlp: Option<Bytes>,
        ) -> Result<Self, BootstrapError> {
            let datadir = datadir.as_ref();
            let db = open_db_read_only(datadir.join("db"), DatabaseArguments::default())
                .map_err(|e| BootstrapError::Source(format!("open reth db: {e}")))?;

            let tx = db
                .tx()
                .map_err(|e| BootstrapError::Source(format!("begin reth ro tx: {e}")))?;

            let finish_block = tx
                .get::<tables::StageCheckpoints>("Finish".to_owned())
                .map_err(|e| BootstrapError::Source(format!("read Finish checkpoint: {e}")))?
                .map(|c| c.block_number);

            let tip = finish_block.ok_or_else(|| {
                BootstrapError::Source("reth Finish stage checkpoint not found".into())
            })?;
            if let Some(req) = expected_block {
                if req != tip {
                    return Err(BootstrapError::InvalidSnapshot(format!(
                        "requested block {req} does not match frozen reth tip {tip}"
                    )));
                }
            }
            let block_number = tip;

            let (raw_header, block_hash, state_root) = if let Some(raw) = header_rlp {
                let hash = keccak256(&raw);
                let verified = ethlight_head::verify_rlp_header(&raw, hash).map_err(|e| {
                    BootstrapError::InvalidSnapshot(format!("invalid supplied header RLP: {e}"))
                })?;
                if verified.number != block_number {
                    return Err(BootstrapError::InvalidSnapshot(format!(
                        "supplied header block {} does not match frozen reth tip {block_number}",
                        verified.number
                    )));
                }
                (raw, hash, verified.state_root)
            } else {
                let sf_dir = datadir.join("static_files");
                let sf_header = if sf_dir.exists() {
                    let sf = StaticFileProvider::<EthPrimitives>::read_only(sf_dir)
                        .map_err(|e| BootstrapError::Source(format!("open reth static_files: {e}")))?;
                    sf.header_by_number(block_number).map_err(|e| {
                        BootstrapError::Source(format!("read header {block_number}: {e}"))
                    })?
                } else {
                    None
                };
                let header = sf_header
                    .or_else(|| tx.get::<tables::Headers>(block_number).ok().flatten())
                    .ok_or_else(|| {
                        BootstrapError::Source(format!(
                            "header {block_number} not found in reth (pass --header-rlp or --beacon/--beacon-slot/--expect-block-hash when exporting from db/mdbx.dat alone)"
                        ))
                    })?;
                let raw = Bytes::from(alloy_rlp::encode(&header));
                let hash = keccak256(&raw);
                let root = header.state_root;
                (raw, hash, root)
            };
            drop(tx);

            Ok(Self { db: Arc::new(db), block_number, block_hash, state_root, raw_header })
        }
    }

    struct RethAccountsIter<'a> {
        db: &'a DatabaseEnv,
        last_key: Option<B256>,
        done: bool,
        buf: VecDeque<(B256, SnapshotAccount)>,
    }

    impl<'a> RethAccountsIter<'a> {
        fn new(db: &'a DatabaseEnv) -> Self {
            Self {
                db,
                last_key: None,
                done: false,
                buf: VecDeque::with_capacity(RETH_CHUNK_SIZE),
            }
        }

        fn refill(&mut self) -> Result<(), BootstrapError> {
            let tx = self
                .db
                .tx()
                .map_err(|e| BootstrapError::Source(format!("reth tx for accounts: {e}")))?;
            let mut cur = tx
                .cursor_read::<tables::HashedAccounts>()
                .map_err(|e| BootstrapError::Source(format!("reth HashedAccounts cursor: {e}")))?;

            let mut item = match self.last_key {
                None => cur
                    .first()
                    .map_err(|e| BootstrapError::Source(format!("HashedAccounts first: {e}")))?,
                Some(prev) => {
                    let found = cur
                        .seek(prev)
                        .map_err(|e| BootstrapError::Source(format!("HashedAccounts seek: {e}")))?;
                    match found {
                        Some((k, _)) if k == prev => cur
                            .next()
                            .map_err(|e| BootstrapError::Source(format!("HashedAccounts next: {e}")))?,
                        other => other,
                    }
                }
            };

            let mut count = 0usize;
            while let Some((hashed_addr, acc)) = item {
                self.last_key = Some(hashed_addr);
                self.buf.push_back((
                    hashed_addr,
                    SnapshotAccount {
                        nonce: acc.nonce,
                        balance: acc.balance,
                        code_hash: acc.get_bytecode_hash(),
                    },
                ));
                count += 1;
                if count >= RETH_CHUNK_SIZE {
                    return Ok(());
                }
                item = cur
                    .next()
                    .map_err(|e| BootstrapError::Source(format!("HashedAccounts next: {e}")))?;
            }
            self.done = true;
            Ok(())
        }
    }

    impl Iterator for RethAccountsIter<'_> {
        type Item = Result<(B256, SnapshotAccount), BootstrapError>;

        fn next(&mut self) -> Option<Self::Item> {
            if let Some(item) = self.buf.pop_front() {
                return Some(Ok(item));
            }
            if self.done {
                return None;
            }
            if let Err(e) = self.refill() {
                self.done = true;
                return Some(Err(e));
            }
            self.buf.pop_front().map(Ok)
        }
    }

    struct RethStorageIter<'a> {
        db: &'a DatabaseEnv,
        owner: B256,
        last_subkey: Option<B256>,
        done: bool,
        buf: VecDeque<(B256, U256)>,
    }

    impl<'a> RethStorageIter<'a> {
        fn open(db: &'a DatabaseEnv, owner: B256) -> Result<Option<Self>, BootstrapError> {
            let tx = db
                .tx()
                .map_err(|e| BootstrapError::Source(format!("reth tx for storage: {e}")))?;
            let mut cur = tx
                .cursor_dup_read::<tables::HashedStorages>()
                .map_err(|e| BootstrapError::Source(format!("reth HashedStorages cursor: {e}")))?;
            let mut item = cur
                .seek_exact(owner)
                .map_err(|e| BootstrapError::Source(format!("HashedStorages seek_exact: {e}")))?;
            if item.is_none() {
                return Ok(None);
            }

            let mut buf = VecDeque::new();
            let mut last_subkey = None;
            let mut seen = 0usize;
            while let Some((_, entry)) = item {
                last_subkey = Some(entry.key);
                if !entry.value.is_zero() {
                    buf.push_back((entry.key, entry.value));
                }
                seen += 1;
                if seen >= RETH_CHUNK_SIZE {
                    return Ok(Some(Self { db, owner, last_subkey, done: false, buf }));
                }
                item = cur
                    .next_dup()
                    .map_err(|e| BootstrapError::Source(format!("HashedStorages next_dup: {e}")))?;
            }
            Ok(Some(Self { db, owner, last_subkey, done: true, buf }))
        }

        fn refill(&mut self) -> Result<(), BootstrapError> {
            let Some(prev_subkey) = self.last_subkey else {
                self.done = true;
                return Ok(());
            };
            let tx = self
                .db
                .tx()
                .map_err(|e| BootstrapError::Source(format!("reth tx for storage: {e}")))?;
            let mut cur = tx
                .cursor_dup_read::<tables::HashedStorages>()
                .map_err(|e| BootstrapError::Source(format!("reth HashedStorages cursor: {e}")))?;

            let mut item = match cur
                .seek_by_key_subkey(self.owner, prev_subkey)
                .map_err(|e| BootstrapError::Source(format!("HashedStorages seek_subkey: {e}")))?
            {
                Some(entry) if entry.key == prev_subkey => cur
                    .next_dup()
                    .map_err(|e| BootstrapError::Source(format!("HashedStorages next_dup: {e}")))?,
                Some(entry) => Some((self.owner, entry)),
                None => None,
            };

            let mut seen = 0usize;
            while let Some((_, entry)) = item {
                self.last_subkey = Some(entry.key);
                if !entry.value.is_zero() {
                    self.buf.push_back((entry.key, entry.value));
                }
                seen += 1;
                if seen >= RETH_CHUNK_SIZE {
                    return Ok(());
                }
                item = cur
                    .next_dup()
                    .map_err(|e| BootstrapError::Source(format!("HashedStorages next_dup: {e}")))?;
            }
            self.done = true;
            Ok(())
        }
    }

    impl Iterator for RethStorageIter<'_> {
        type Item = Result<(B256, U256), BootstrapError>;

        fn next(&mut self) -> Option<Self::Item> {
            loop {
                if let Some(item) = self.buf.pop_front() {
                    return Some(Ok(item));
                }
                if self.done {
                    return None;
                }
                if let Err(e) = self.refill() {
                    self.done = true;
                    return Some(Err(e));
                }
            }
        }
    }

    struct RethBytecodesIter<'a> {
        db: &'a DatabaseEnv,
        last_hash: Option<B256>,
        done: bool,
        buf: VecDeque<(B256, Bytes)>,
    }

    impl<'a> RethBytecodesIter<'a> {
        fn new(db: &'a DatabaseEnv) -> Self {
            Self {
                db,
                last_hash: None,
                done: false,
                buf: VecDeque::with_capacity(RETH_BYTECODE_CHUNK_SIZE),
            }
        }

        fn refill(&mut self) -> Result<(), BootstrapError> {
            let tx = self
                .db
                .tx()
                .map_err(|e| BootstrapError::Source(format!("reth tx for bytecodes: {e}")))?;
            let mut cur = tx
                .cursor_read::<tables::Bytecodes>()
                .map_err(|e| BootstrapError::Source(format!("reth Bytecodes cursor: {e}")))?;

            let mut item = match self.last_hash {
                None => cur
                    .first()
                    .map_err(|e| BootstrapError::Source(format!("Bytecodes first: {e}")))?,
                Some(prev) => {
                    let found = cur
                        .seek(prev)
                        .map_err(|e| BootstrapError::Source(format!("Bytecodes seek: {e}")))?;
                    match found {
                        Some((k, _)) if k == prev => cur
                            .next()
                            .map_err(|e| BootstrapError::Source(format!("Bytecodes next: {e}")))?,
                        other => other,
                    }
                }
            };

            let mut count = 0usize;
            while let Some((code_hash, code)) = item {
                self.last_hash = Some(code_hash);
                self.buf.push_back((code_hash, code.original_bytes()));
                count += 1;
                if count >= RETH_BYTECODE_CHUNK_SIZE {
                    return Ok(());
                }
                item = cur
                    .next()
                    .map_err(|e| BootstrapError::Source(format!("Bytecodes next: {e}")))?;
            }
            self.done = true;
            Ok(())
        }
    }

    impl Iterator for RethBytecodesIter<'_> {
        type Item = Result<(B256, Bytes), BootstrapError>;

        fn next(&mut self) -> Option<Self::Item> {
            if let Some(item) = self.buf.pop_front() {
                return Some(Ok(item));
            }
            if self.done {
                return None;
            }
            if let Err(e) = self.refill() {
                self.done = true;
                return Some(Err(e));
            }
            self.buf.pop_front().map(Ok)
        }
    }

    impl StateSnapshotSource for RethSnapshotSource {
        fn block_number(&self) -> u64 {
            self.block_number
        }

        fn block_hash(&self) -> B256 {
            self.block_hash
        }

        fn state_root(&self) -> B256 {
            self.state_root
        }

        fn raw_header(&self) -> Bytes {
            self.raw_header.clone()
        }

        fn accounts(
            &self,
        ) -> Result<
            Box<dyn Iterator<Item = Result<(B256, SnapshotAccount), BootstrapError>> + '_>,
            BootstrapError,
        > {
            Ok(Box::new(RethAccountsIter::new(&self.db)))
        }

        fn contract_storage(
            &self,
            owner: B256,
        ) -> Result<
            Box<dyn Iterator<Item = Result<(B256, U256), BootstrapError>> + '_>,
            BootstrapError,
        > {
            match RethStorageIter::open(&self.db, owner)? {
                Some(iter) => Ok(Box::new(iter)),
                None => Ok(Box::new(std::iter::empty())),
            }
        }

        fn bytecodes(
            &self,
        ) -> Result<
            Box<dyn Iterator<Item = Result<(B256, Bytes), BootstrapError>> + '_>,
            BootstrapError,
        > {
            Ok(Box::new(RethBytecodesIter::new(&self.db)))
        }
    }
}

#[cfg(feature = "reth-export")]
pub use reth_adapter::RethSnapshotSource;

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packs::{checkpoint_key, decode_checkpoint, encode_checkpoint, pack_key};
    use crate::state::{BalState, ReadView};
    use crate::store::MemObjectStore;
    use alloy_trie::proof::ProofRetainer;
    use ethlight_tile::{build as build_tile, read as read_tile, Cache, Outcome, MAX_TILE};
    use std::sync::atomic::Ordering;

    fn test_config() -> OriginConfig {
        let mut cfg = OriginConfig::default();
        cfg.packs.zstd_level = 1;
        cfg.packs.checkpoint_every_epochs = 24;
        cfg
    }

    fn hashed_slot(tag: u64) -> B256 {
        keccak256(tag.to_be_bytes())
    }

    /// Reference `alloy_trie::HashBuilder` + `ProofRetainer` builder used by
    /// differential tests to assert bit-for-bit MPT equivalence.
    fn reference_hash_builder(leaves: &[(B256, Vec<u8>)]) -> (B256, BTreeMap<Nibbles, Bytes>) {
        if leaves.is_empty() {
            return (EMPTY_ROOT_HASH, BTreeMap::new());
        }
        let targets = leaves.iter().map(|(k, _)| Nibbles::unpack(*k));
        let mut hb = HashBuilder::default().with_proof_retainer(ProofRetainer::from_iter(targets));
        for (k, v) in leaves {
            hb.add_leaf(Nibbles::unpack(*k), v);
        }
        let root = hb.root();
        let nodes = hb
            .take_proof_nodes()
            .into_nodes_sorted()
            .into_iter()
            .filter(|(p, n)| p.is_empty() || n.len() >= 32)
            .collect();
        (root, nodes)
    }

    fn assert_streaming_matches_reference(leaves: &[(B256, Vec<u8>)], label: &str) {
        let (ref_root, ref_nodes) = reference_hash_builder(leaves);

        let mut emitted: BTreeMap<Nibbles, Bytes> = BTreeMap::new();
        let mut emitter = StreamingMptEmitter::new();
        let mut on_node = |path: Nibbles, hash: B256, rlp: Bytes| {
            assert_eq!(keccak256(&rlp), hash, "{label}: emitted hash mismatch at {path:?}");
            assert!(
                emitted.insert(path, rlp).is_none(),
                "{label}: duplicate emitted node at {path:?}"
            );
            Ok(())
        };
        for (k, v) in leaves {
            emitter.add_leaf(Nibbles::unpack(*k), v.clone(), &mut on_node).unwrap();
        }
        let stream_root = emitter.finish(&mut on_node).unwrap();

        assert_eq!(stream_root, ref_root, "{label}: root mismatch");
        assert_eq!(emitted, ref_nodes, "{label}: emitted hashed node set mismatch");

        // Also verify StreamingTrieSink across multiple pack depths produces
        // valid canonical SubtreeBlobs covering every bottom prefix cleanly.
        for depth in [PackDepth::D0, PackDepth::D1, PackDepth::D2, PackDepth::D4, PackDepth::D6] {
            let mut buckets: BTreeMap<u32, SubtreeBlob> = BTreeMap::new();
            let mut sink = StreamingTrieSink::new(depth, 1);
            let mut on_sub = |prefix: u32, zstd_bytes: Vec<u8>| {
                let blob = SubtreeBlob::decode_zstd(&zstd_bytes).unwrap();
                assert!(
                    buckets.insert(prefix, blob).is_none(),
                    "{label} ({depth:?}): duplicate bucket {prefix:#x}"
                );
                Ok(())
            };
            let mut on_n =
                |p: Nibbles, h: B256, r: Bytes| sink.on_node(p, h, r, &mut on_sub);
            let mut em2 = StreamingMptEmitter::new();
            for (k, v) in leaves {
                em2.add_leaf(Nibbles::unpack(*k), v.clone(), &mut on_n).unwrap();
            }
            let root2 = em2.finish(&mut on_n).unwrap();
            drop(on_n);
            sink.flush_current_bucket(&mut on_sub).unwrap();
            drop(on_sub);
            assert_eq!(root2, ref_root, "{label} ({depth:?}): sink root mismatch");

            // Total unique hashed nodes across upper + all bottom subtrees must equal ref_nodes.len().
            let bottom_nodes: usize = buckets.values().map(|b| b.nodes.len()).sum();
            assert_eq!(
                sink.upper.len() + bottom_nodes,
                ref_nodes.len(),
                "{label} ({depth:?}): total split node count mismatch"
            );
        }
    }

    /// Build a rich synthetic snapshot exercising:
    /// - Regular EOAs
    /// - Three accounts colliding on the first 6 nibbles (`0xabcdef...`) -> depth-6 account subtree
    /// - A contract with bytecode and empty storage
    /// - A `PackDepth::D0` contract (24 storage slots + bytecode)
    /// - A `PackDepth::D1` contract (300 storage slots in `257..=4096` + bytecode)
    /// - A second `D0` contract sharing the exact same bytecode (verifies deduplication)
    fn rich_snapshot() -> (
        MemSnapshotSource,
        Vec<(B256, SnapshotAccount)>,
        B256,
        Vec<(B256, U256)>,
        B256,
        Vec<(B256, U256)>,
    ) {
        let mut src = MemSnapshotSource::new_synthetic(42_000);

        // 1. Regular EOAs
        for i in 1u8..=8 {
            let addr = Address::repeat_byte(i);
            src.insert_eoa(addr, i as u64, U256::from(i as u64 * 1_000_000));
        }

        // 2. Colliding accounts sharing 6-nibble prefix `0xabcdef` -> forces depth-6 account subtree!
        let mut owner_c1 = B256::repeat_byte(0x11);
        owner_c1[0] = 0xab;
        owner_c1[1] = 0xcd;
        owner_c1[2] = 0xef;
        owner_c1[3] = 0x01;
        src.insert_account(owner_c1, SnapshotAccount::eoa(7, U256::from(77_777u64)));

        let mut owner_c2 = B256::repeat_byte(0x22);
        owner_c2[0] = 0xab;
        owner_c2[1] = 0xcd;
        owner_c2[2] = 0xef;
        owner_c2[3] = 0x02;
        src.insert_account(owner_c2, SnapshotAccount::eoa(9, U256::from(99_999u64)));

        let mut owner_c3 = B256::repeat_byte(0x33);
        owner_c3[0] = 0xab;
        owner_c3[1] = 0xcd;
        owner_c3[2] = 0xef;
        owner_c3[3] = 0x01;
        owner_c3[4] = 0x99;
        src.insert_account(owner_c3, SnapshotAccount::eoa(11, U256::from(111_111u64)));

        // 3. Code-only contract (empty storage)
        let code_empty_stor = Bytes::from_static(&[0x60, 0x00, 0x60, 0x00, 0xf3]);
        src.insert_contract(
            Address::repeat_byte(0x40),
            1,
            U256::ZERO,
            code_empty_stor,
            std::iter::empty(),
        );

        // 4. D0 contract (24 slots <= 256)
        let code_d0 =
            Bytes::from_static(&[0x60, 0x42, 0x60, 0x00, 0x52, 0x60, 0x20, 0x60, 0x00, 0xf3]);
        let d0_slots: Vec<(B256, U256)> = (1u64..=24)
            .map(|i| (hashed_slot(10_000 + i), U256::from(i * 12345 + 1)))
            .collect();
        let d0_owner = src.insert_contract(
            Address::repeat_byte(0x50),
            2,
            U256::from(5_000u64),
            code_d0.clone(),
            d0_slots.clone(),
        );

        // 5. Second D0 contract sharing `code_d0` (tests bytecode deduplication!)
        let d0_dup_slots: Vec<(B256, U256)> = (1u64..=5)
            .map(|i| (hashed_slot(20_000 + i), U256::from(i * 999)))
            .collect();
        src.insert_contract(
            Address::repeat_byte(0x51),
            1,
            U256::from(100u64),
            code_d0,
            d0_dup_slots,
        );

        // 6. D1 contract (540 slots in 513..=8192)
        let code_d1 = Bytes::from_static(&[0x60, 0x01, 0x60, 0x02, 0x01, 0x00, 0xfe]);
        let d1_slots: Vec<(B256, U256)> = (1u64..=540)
            .map(|i| (hashed_slot(30_000 + i), U256::from(i * 77_777 + 3)))
            .collect();
        let d1_owner = src.insert_contract(
            Address::repeat_byte(0x60),
            4,
            U256::from(10_000u64),
            code_d1,
            d1_slots.clone(),
        );

        src.finalize_state_root();

        let all_accounts: Vec<(B256, SnapshotAccount)> =
            src.accounts.iter().map(|(&k, &v)| (k, v)).collect();
        (src, all_accounts, d0_owner, d0_slots, d1_owner, d1_slots)
    }

    #[test]
    fn choose_storage_pack_depth_boundaries() {
        assert_eq!(choose_storage_pack_depth(0), PackDepth::D0);
        assert_eq!(choose_storage_pack_depth(1), PackDepth::D0);
        assert_eq!(choose_storage_pack_depth(512), PackDepth::D0);
        assert_eq!(choose_storage_pack_depth(513), PackDepth::D1);
        assert_eq!(choose_storage_pack_depth(8_192), PackDepth::D1);
        assert_eq!(choose_storage_pack_depth(8_193), PackDepth::D2);
        assert_eq!(choose_storage_pack_depth(131_072), PackDepth::D2);
        assert_eq!(choose_storage_pack_depth(131_073), PackDepth::D3);
        assert_eq!(choose_storage_pack_depth(2_097_152), PackDepth::D3);
        assert_eq!(choose_storage_pack_depth(2_097_153), PackDepth::D4);
        assert_eq!(choose_storage_pack_depth(33_554_432), PackDepth::D4);
        assert_eq!(choose_storage_pack_depth(33_554_433), PackDepth::D5);
        assert_eq!(choose_storage_pack_depth(250_000_000), PackDepth::D5);
    }

    #[test]
    fn streaming_mpt_emitter_matches_hash_builder_differential() {
        // 1. Empty trie
        assert_streaming_matches_reference(&[], "empty");

        // 2. Single short leaf and single long leaf
        assert_streaming_matches_reference(
            &[(B256::repeat_byte(0x42), alloy_rlp::encode(U256::from(1u64)))],
            "single-short",
        );
        assert_streaming_matches_reference(
            &[(B256::repeat_byte(0x42), vec![0xaa; 80])],
            "single-long",
        );

        // 3. Embedded-node torture: keys colliding on 63 nibbles (producing <32 B
        //    embedded leaves AND <32 B embedded branch AND embedded extension!).
        let mut emb = BTreeMap::new();
        let mut k0 = B256::repeat_byte(0xaa);
        k0[31] = 0xa0;
        let mut k1 = B256::repeat_byte(0xaa);
        k1[31] = 0xa1;
        emb.insert(k0, alloy_rlp::encode(U256::from(1u64)));
        emb.insert(k1, alloy_rlp::encode(U256::from(2u64)));
        let emb_vec: Vec<_> = emb.iter().map(|(k, v)| (*k, v.clone())).collect();
        assert_streaming_matches_reference(&emb_vec, "embedded-63-nibble-pair");

        // Add another pair at 62-nibble collision (extension -> embedded branch -> embedded leaves!)
        let mut k2 = B256::repeat_byte(0xaa);
        k2[31] = 0xb0;
        let mut k3 = B256::repeat_byte(0xaa);
        k3[31] = 0xb1;
        emb.insert(k2, alloy_rlp::encode(U256::from(3u64)));
        emb.insert(k3, alloy_rlp::encode(U256::from(4u64)));
        // Plus an unrelated distant key to force a root branch + deep extension chain!
        emb.insert(B256::repeat_byte(0x01), alloy_rlp::encode(U256::from(9u64)));
        let emb_vec2: Vec<_> = emb.into_iter().collect();
        assert_streaming_matches_reference(&emb_vec2, "embedded-deep-chain");

        // 4. All 16 root nibbles populated + shared prefix clusters at depths 1, 2, 5, 6, 7.
        let mut structured = BTreeMap::new();
        for n in 0u8..16 {
            let mut k = B256::ZERO;
            k[0] = n << 4;
            structured.insert(k, alloy_rlp::encode(U256::from(n as u64 + 1)));
        }
        for i in 0u8..20 {
            let mut k = B256::repeat_byte(0x55);
            k[0] = 0x12;
            k[1] = 0x34;
            k[2] = 0x56;
            k[3] = i;
            structured.insert(k, vec![i; (i as usize % 40) + 1]);
        }
        let struct_vec: Vec<_> = structured.into_iter().collect();
        assert_streaming_matches_reference(&struct_vec, "structured-collisions");

        // 5. Large pseudo-random 600-leaf trie (mixed short and long values).
        let mut random = BTreeMap::new();
        for i in 0u64..600 {
            let k = keccak256(i.to_be_bytes());
            let v = if i % 3 == 0 {
                alloy_rlp::encode(U256::from(i + 1))
            } else {
                let mut payload = Vec::with_capacity(48);
                payload.extend_from_slice(keccak256((i + 10_000).to_be_bytes()).as_slice());
                payload.extend_from_slice(&i.to_be_bytes());
                payload
            };
            random.insert(k, v);
        }
        let rand_vec: Vec<_> = random.into_iter().collect();
        assert_streaming_matches_reference(&rand_vec, "random-600");
    }

    #[test]
    fn export_and_verify_empty_state_snapshot() {
        let store = Arc::new(MemObjectStore::new());
        let src = MemSnapshotSource::new_synthetic(0);
        assert_eq!(src.state_root(), EMPTY_ROOT_HASH);

        let exp = export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap();
        assert_eq!(exp.block_number, 0);
        assert_eq!(exp.block_hash, src.block_hash());
        assert_eq!(exp.state_root, EMPTY_ROOT_HASH);
        assert_eq!(exp.accounts_exported, 0);
        assert_eq!(exp.contracts_exported, 0);
        assert_eq!(exp.account_subtrees, 0);
        assert_eq!(exp.storage_subtrees, 0);
        assert_eq!(exp.bytecodes_exported, 0);
        assert_eq!(exp.manifest_seq, 1);

        let ver =
            verify_snapshot(Arc::clone(&store), test_config(), false, Some(src.block_hash()))
                .unwrap();
        assert_eq!(ver.block_number, 0);
        assert_eq!(ver.block_hash, src.block_hash());
        assert_eq!(ver.state_root, EMPTY_ROOT_HASH);
        assert_eq!(ver.account_nodes_verified, 0);
        assert_eq!(ver.storage_nodes_verified, 0);
        assert_eq!(ver.accounts_verified, 0);
        assert_eq!(ver.contracts_verified, 0);
        assert_eq!(ver.bytecodes_verified, 0);
    }

    #[test]
    fn export_and_verify_roundtrip_eoa_d0_d1_and_empty_account_check() {
        let (mut src, _, d0_owner, _, d1_owner, _) = rich_snapshot();

        // Also insert an explicit legacy EIP-161 empty account to verify bootstrap handles it
        // faithfully without breaking state_root or verification.
        let legacy_empty_owner = keccak256(Address::repeat_byte(0xfe));
        src.insert_account(legacy_empty_owner, SnapshotAccount::eoa(0, U256::ZERO));
        src.finalize_state_root();

        let store = Arc::new(MemObjectStore::new());
        let exp = export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap();

        // 8 EOAs + 3 colliding EOAs + 1 code-only + 2 D0 contracts + 1 D1 contract + 1 legacy empty = 16
        assert_eq!(exp.accounts_exported, 16);
        assert_eq!(exp.contracts_exported, 3);
        assert_eq!(exp.account_subtrees, 1);
        assert!(
            exp.storage_subtrees > 2,
            "expected D1 storage subtrees, got {}",
            exp.storage_subtrees
        );
        assert_eq!(exp.bytecodes_exported, 3);
        assert_eq!(exp.manifest_seq, 1);

        let ps = PackStore::recover_sparse(Arc::clone(&store), test_config()).unwrap();
        let manifest = ps.manifest();
        let snap = ps.snapshot();
        assert_eq!(manifest.latest_checkpoint_seq, Some(1));
        assert!(manifest.packs_since_checkpoint.is_empty());
        assert_eq!(snap.contract_meta(&d0_owner).unwrap().depth, PackDepth::D0);
        assert_eq!(snap.contract_meta(&d0_owner).unwrap().approx_leaves, 24);
        assert_eq!(snap.contract_meta(&d1_owner).unwrap().depth, PackDepth::D1);
        assert_eq!(snap.contract_meta(&d1_owner).unwrap().approx_leaves, 540);
        assert!(!snap.upper_account.is_empty());
        assert!(snap.upper_storage.contains_key(&d1_owner));
        assert!(!snap.upper_storage.contains_key(&d0_owner));

        let ver =
            verify_snapshot(Arc::clone(&store), test_config(), false, Some(src.block_hash()))
                .unwrap();
        assert_eq!(ver.block_number, exp.block_number);
        assert_eq!(ver.block_hash, exp.block_hash);
        assert_eq!(ver.state_root, exp.state_root);
        assert_eq!(ver.accounts_verified, exp.accounts_exported);
        assert_eq!(ver.contracts_verified, exp.contracts_exported);
        assert_eq!(ver.bytecodes_verified, exp.bytecodes_exported);
        assert!(ver.account_nodes_verified > 0);
        assert!(ver.storage_nodes_verified > 0);
    }

    #[test]
    fn export_rolling_multi_pack_staging_commits_single_manifest_and_verifies() {
        let (src, _, _, _, _, _) = rich_snapshot();
        let store = Arc::new(MemObjectStore::new());

        // Force tiny 1 KiB packs so rolling staging emits multiple mutable packs
        // AND commits manifest.json strictly once at seq=1.
        let exp = export_snapshot_with_pack_target(
            Arc::clone(&store),
            test_config(),
            &src,
            false,
            1024,
        )
        .unwrap();
        assert_eq!(exp.manifest_seq, 1);

        let ps = PackStore::recover_sparse(Arc::clone(&store), test_config()).unwrap();
        let manifest = ps.manifest();
        let mut_pack_count = manifest
            .active_packs
            .iter()
            .filter(|p| p.kind == PackKind::Mutable)
            .count();
        assert!(
            mut_pack_count >= 2,
            "expected rolling multi-pack export to produce >=2 mutable packs, got {mut_pack_count}"
        );
        assert_eq!(manifest.seq, 1);
        assert_eq!(manifest.latest_checkpoint_seq, Some(1));
        assert!(manifest.packs_since_checkpoint.is_empty());

        let ver =
            verify_snapshot(Arc::clone(&store), test_config(), false, Some(src.block_hash()))
                .unwrap();
        assert_eq!(ver.accounts_verified, exp.accounts_exported);
        assert_eq!(ver.contracts_verified, exp.contracts_exported);
        assert_eq!(ver.bytecodes_verified, exp.bytecodes_exported);
    }

    #[test]
    fn exported_state_serves_verifiable_tiles_via_bal_state() {
        let (src, all_accounts, d0_owner, d0_slots, d1_owner, d1_slots) = rich_snapshot();
        let store = Arc::new(MemObjectStore::new());
        let cfg = test_config();

        let exp = export_snapshot(Arc::clone(&store), cfg.clone(), &src, false).unwrap();

        let pack_store = PackStore::recover_sparse(Arc::clone(&store), cfg.clone()).unwrap();
        let view = ReadView::from_snapshot(pack_store.snapshot());
        let state = BalState::new(pack_store, cfg, view);

        assert_eq!(state.get_header(&exp.block_hash).unwrap(), Some(src.raw_header()));
        for (ch, code) in &src.bytecodes {
            assert_eq!(state.get_bytecode(ch).unwrap(), Some(code.clone()));
        }

        for max_tile in [600usize, MAX_TILE] {
            let mut cache = Cache::default();
            let acct_src = state.tile_source(None);

            for &(owner, expected_acc) in &all_accounts {
                let outcome = read_tile(
                    exp.state_root,
                    &Nibbles::unpack(owner),
                    &mut cache,
                    max_tile,
                    |p, h| Some(build_tile(&acct_src, *p, *h, max_tile).unwrap().encode()),
                )
                .unwrap();
                let Outcome::Present(leaf_rlp) = outcome else {
                    panic!("expected account {owner:#x} to be present (max_tile={max_tile})");
                };
                let decoded = TrieAccount::decode(&mut &leaf_rlp[..]).unwrap();
                assert_eq!(decoded.nonce, expected_acc.nonce);
                assert_eq!(decoded.balance, expected_acc.balance);
                assert_eq!(decoded.code_hash, expected_acc.code_hash);

                if owner == d0_owner || owner == d1_owner {
                    let slots = if owner == d0_owner { &d0_slots } else { &d1_slots };
                    let stor_src = state.tile_source(Some(owner));
                    for &(hslot, val) in slots {
                        let s_out = read_tile(
                            decoded.storage_root,
                            &Nibbles::unpack(hslot),
                            &mut cache,
                            max_tile,
                            |p, h| Some(build_tile(&stor_src, *p, *h, max_tile).unwrap().encode()),
                        )
                        .unwrap();
                        assert_eq!(
                            s_out,
                            Outcome::Present(alloy_rlp::encode(val)),
                            "storage slot {hslot:#x} mismatch for {owner:#x} (max_tile={max_tile})"
                        );
                    }
                    let missing_slot = hashed_slot(999_999);
                    let s_abs = read_tile(
                        decoded.storage_root,
                        &Nibbles::unpack(missing_slot),
                        &mut cache,
                        max_tile,
                        |p, h| Some(build_tile(&stor_src, *p, *h, max_tile).unwrap().encode()),
                    )
                    .unwrap();
                    assert_eq!(s_abs, Outcome::Absent);
                }
            }

            let missing_acct = keccak256(Address::repeat_byte(0xdd));
            let abs = read_tile(
                exp.state_root,
                &Nibbles::unpack(missing_acct),
                &mut cache,
                max_tile,
                |p, h| Some(build_tile(&acct_src, *p, *h, max_tile).unwrap().encode()),
            )
            .unwrap();
            assert_eq!(abs, Outcome::Absent);
        }
    }

    #[test]
    fn tamper_corrupt_byte_in_mutable_pack_subtree_fails_verify() {
        let (src, _, d0_owner, _, _, _) = rich_snapshot();

        // Test 1: corrupt 1 byte inside a depth-6 account subtree blob in S3.
        {
            let store = Arc::new(MemObjectStore::new());
            export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap();

            let ps = PackStore::recover_sparse(Arc::clone(&store), test_config()).unwrap();
            let ptr = ps.snapshot().subtree_ptr(&SubtreeKey::Account(0x00ab_cdef));
            assert!(!ptr.is_empty(), "expected depth-6 account subtree at 0xabcdef");

            let key = pack_key(ptr.pack_id);
            let mut obj = store.get_object(&key).unwrap();
            let flip_at = ptr.offset as usize + (ptr.len as usize / 2);
            obj.bytes[flip_at] ^= 0x01;
            store.put_object(&key, obj.bytes).unwrap();

            let err =
                verify_snapshot(Arc::clone(&store), test_config(), false, None).unwrap_err();
            assert!(
                matches!(
                    err,
                    BootstrapError::CorruptNode { owner: None, .. } | BootstrapError::Store(_)
                ),
                "unexpected error for corrupt account subtree: {err:?}"
            );
        }

        // Test 2: corrupt 1 byte inside a D0 storage subtree blob in S3.
        {
            let store = Arc::new(MemObjectStore::new());
            export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap();

            let ps = PackStore::recover_sparse(Arc::clone(&store), test_config()).unwrap();
            let ptr = ps.snapshot().subtree_ptr(&SubtreeKey::Storage {
                owner: d0_owner,
                depth: PackDepth::D0,
                prefix: 0,
            });
            assert!(!ptr.is_empty(), "expected D0 storage subtree");

            let key = pack_key(ptr.pack_id);
            let mut obj = store.get_object(&key).unwrap();
            let flip_at = ptr.offset as usize + (ptr.len as usize / 2);
            obj.bytes[flip_at] ^= 0xff;
            store.put_object(&key, obj.bytes).unwrap();

            let err =
                verify_snapshot(Arc::clone(&store), test_config(), false, None).unwrap_err();
            assert!(
                matches!(
                    err,
                    BootstrapError::CorruptNode { owner: Some(o), .. } if o == d0_owner
                ) || matches!(err, BootstrapError::Store(_)),
                "unexpected error for corrupt storage subtree: {err:?}"
            );
        }
    }

    #[test]
    fn tamper_corrupt_or_missing_bytecode_fails_verify() {
        let (src, _, _, _, _, _) = rich_snapshot();
        let target_code_hash = *src.bytecodes.keys().next().unwrap();

        // Subcase A: corrupt 1 byte in the immutable pack's bytecode payload in S3.
        {
            let store = Arc::new(MemObjectStore::new());
            export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap();

            let ps = PackStore::recover_sparse(Arc::clone(&store), test_config()).unwrap();
            let ptr = ps.snapshot().immutable_ptr(ImmutableKind::Bytecode, &target_code_hash);
            assert!(!ptr.is_empty());

            let key = pack_key(ptr.pack_id);
            let mut obj = store.get_object(&key).unwrap();
            let flip_at = ptr.offset as usize + (ptr.len as usize / 2);
            obj.bytes[flip_at] ^= 0x55;
            store.put_object(&key, obj.bytes).unwrap();

            let err =
                verify_snapshot(Arc::clone(&store), test_config(), false, None).unwrap_err();
            assert!(
                matches!(
                    err,
                    BootstrapError::Store(_) | BootstrapError::CorruptBytecode { .. }
                ),
                "unexpected error for corrupt bytecode bytes: {err:?}"
            );
        }

        // Subcase B: remove bytecode index entry from checkpoint -> MissingBytecode!
        {
            let store = Arc::new(MemObjectStore::new());
            export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap();

            let ps = PackStore::recover_sparse(Arc::clone(&store), test_config()).unwrap();
            let ckpt_seq = ps.manifest().latest_checkpoint_seq.unwrap();
            let ckpt_key = checkpoint_key(ckpt_seq);
            let ckpt_obj = store.get_object(&ckpt_key).unwrap();
            let mut ckpt = decode_checkpoint(&ckpt_obj.bytes, ckpt_seq).unwrap();
            ckpt.immutables.retain(|&((kind, hash), _)| {
                !(kind == ImmutableKind::Bytecode && hash == target_code_hash)
            });
            let reencoded = encode_checkpoint(&ckpt, 1).unwrap();
            store.put_object(&ckpt_key, reencoded).unwrap();

            let err =
                verify_snapshot(Arc::clone(&store), test_config(), false, None).unwrap_err();
            assert!(
                matches!(err, BootstrapError::MissingBytecode { code_hash } if code_hash == target_code_hash),
                "expected MissingBytecode, got: {err:?}"
            );
        }

        // Subcase C: point bytecode PackPtr at header -> CorruptBytecode!
        {
            let store = Arc::new(MemObjectStore::new());
            export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap();

            let ps = PackStore::recover_sparse(Arc::clone(&store), test_config()).unwrap();
            let header_ptr = ps.snapshot().immutable_ptr(ImmutableKind::Header, &src.block_hash());
            let ckpt_seq = ps.manifest().latest_checkpoint_seq.unwrap();
            let ckpt_key = checkpoint_key(ckpt_seq);
            let ckpt_obj = store.get_object(&ckpt_key).unwrap();
            let mut ckpt = decode_checkpoint(&ckpt_obj.bytes, ckpt_seq).unwrap();
            for ((kind, hash), ptr) in &mut ckpt.immutables {
                if *kind == ImmutableKind::Bytecode && *hash == target_code_hash {
                    *ptr = header_ptr;
                }
            }
            let reencoded = encode_checkpoint(&ckpt, 1).unwrap();
            store.put_object(&ckpt_key, reencoded).unwrap();

            let err =
                verify_snapshot(Arc::clone(&store), test_config(), false, None).unwrap_err();
            assert!(
                matches!(
                    err,
                    BootstrapError::CorruptBytecode { expected, actual }
                        if expected == target_code_hash && actual == src.block_hash()
                ),
                "expected CorruptBytecode, got: {err:?}"
            );
        }
    }

    #[test]
    fn verify_rejects_header_number_state_root_expected_hash_and_missing_contract_meta() {
        let (src, _, d0_owner, _, _, _) = rich_snapshot();

        // Subcase 1: expected_block_hash mismatch
        {
            let store = Arc::new(MemObjectStore::new());
            export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap();
            let wrong_hash = B256::repeat_byte(0x99);
            let err =
                verify_snapshot(Arc::clone(&store), test_config(), false, Some(wrong_hash))
                    .unwrap_err();
            assert!(
                matches!(err, BootstrapError::CorruptHeader { expected, actual } if expected == wrong_hash && actual == src.block_hash()),
                "expected CorruptHeader for expected_block_hash mismatch, got: {err:?}"
            );
        }

        // Subcase 2: anchor header number mismatch vs manifest.finalized_number
        {
            let store = Arc::new(MemObjectStore::new());
            export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap();

            let m_obj = store.get_object(crate::packs::MANIFEST_KEY).unwrap();
            let mut manifest: Manifest = serde_json::from_slice(&m_obj.bytes).unwrap();
            manifest.finalized_number += 1;
            store
                .put_object(crate::packs::MANIFEST_KEY, serde_json::to_vec(&manifest).unwrap())
                .unwrap();

            let err =
                verify_snapshot(Arc::clone(&store), test_config(), false, None).unwrap_err();
            assert!(
                matches!(err, BootstrapError::InvalidSnapshot(ref msg) if msg.contains("anchor header number")),
                "expected InvalidSnapshot for header number mismatch, got: {err:?}"
            );
        }

        // Subcase 3: anchor header state_root mismatch vs manifest.finalized_state_root
        {
            let store = Arc::new(MemObjectStore::new());
            export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap();

            let m_obj = store.get_object(crate::packs::MANIFEST_KEY).unwrap();
            let mut manifest: Manifest = serde_json::from_slice(&m_obj.bytes).unwrap();
            manifest.finalized_state_root = B256::repeat_byte(0x77);
            store
                .put_object(crate::packs::MANIFEST_KEY, serde_json::to_vec(&manifest).unwrap())
                .unwrap();

            let err =
                verify_snapshot(Arc::clone(&store), test_config(), false, None).unwrap_err();
            assert!(
                matches!(err, BootstrapError::StateRootMismatch { expected, actual }
                    if expected == src.state_root() && actual == B256::repeat_byte(0x77)),
                "expected StateRootMismatch for header/manifest state_root mismatch, got: {err:?}"
            );
        }

        // Subcase 4: missing ContractMeta in checkpoint for a contract with non-empty storage
        {
            let store = Arc::new(MemObjectStore::new());
            export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap();

            let ps = PackStore::recover_sparse(Arc::clone(&store), test_config()).unwrap();
            let ckpt_seq = ps.manifest().latest_checkpoint_seq.unwrap();
            let ckpt_key = checkpoint_key(ckpt_seq);
            let ckpt_obj = store.get_object(&ckpt_key).unwrap();
            let mut ckpt = decode_checkpoint(&ckpt_obj.bytes, ckpt_seq).unwrap();
            ckpt.contract_meta.retain(|&(owner, _)| owner != d0_owner);
            let reencoded = encode_checkpoint(&ckpt, 1).unwrap();
            store.put_object(&ckpt_key, reencoded).unwrap();

            let err =
                verify_snapshot(Arc::clone(&store), test_config(), false, None).unwrap_err();
            assert!(
                matches!(err, BootstrapError::InvalidSnapshot(ref msg) if msg.contains("missing ContractMeta")),
                "expected InvalidSnapshot for missing ContractMeta, got: {err:?}"
            );
        }
    }

    #[test]
    fn export_refuses_to_write_anything_on_state_root_mismatch() {
        let (mut src, _, _, _, _, _) = rich_snapshot();
        let real_root = src.state_root();
        let wrong_root = B256::repeat_byte(0xde);
        assert_ne!(real_root, wrong_root);
        src.set_state_root(wrong_root);

        let store = Arc::new(MemObjectStore::new());
        let err = export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap_err();
        assert!(
            matches!(
                err,
                BootstrapError::StateRootMismatch { expected, actual }
                    if expected == wrong_root && actual == real_root
            ),
            "expected StateRootMismatch, got: {err:?}"
        );
        assert!(store.keys().is_empty(), "S3 store must remain completely untouched on mismatch");
        assert_eq!(store.put_count.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn export_preflight_fails_fast_when_manifest_already_exists() {
        let (src, _, _, _, _, _) = rich_snapshot();
        let store = Arc::new(MemObjectStore::new());
        export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap();

        let puts_before = store.put_count.load(Ordering::Relaxed);
        let keys_before = store.keys();

        // Re-running export against a bucket that already has manifest.json must
        // fail immediately without uploading any staged packs (even with tiny pack target).
        let err =
            export_snapshot_with_pack_target(Arc::clone(&store), test_config(), &src, false, 64)
                .unwrap_err();
        assert!(
            matches!(err, BootstrapError::Store(StoreError::PreconditionFailed(_))),
            "expected PreconditionFailed from preflight manifest check, got: {err:?}"
        );
        assert_eq!(
            store.put_count.load(Ordering::Relaxed),
            puts_before,
            "preflight failure must perform zero S3 PUTs"
        );
        assert_eq!(store.keys(), keys_before);
    }
}
