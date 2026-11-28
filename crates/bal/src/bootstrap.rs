//! Bootstrap state export and full S3 snapshot verification (`docs/origin-spec.md` §5.1, §10).
//!
//! Provides:
//! - [`StateSnapshotSource`] — provider-agnostic streaming state source trait (plus
//!   [`MemSnapshotSource`] for tests/synthetic state and optional `reth-export`
//!   [`RethSnapshotSource`] for frozen `reth` datadirs).
//! - [`choose_storage_pack_depth`] — adaptive per-contract storage pack depth selector.
//! - [`export_snapshot`] — builds and verifies storage + account MPTs against `state_root`
//!   before writing anything to S3, splits upper tries and zstd-encoded bottom [`SubtreeBlob`]s,
//!   packs immutable header + bytecodes, and commits an initial checkpoint + `manifest.json`.
//! - [`verify_snapshot`] — recovers [`PackStore`] from S3, verifies the anchor header, walks
//!   the ENTIRE account trie and EVERY contract's storage trie (upper + every S3 subtree),
//!   recomputes every storage root and the account `state_root`, and verifies every referenced
//!   contract bytecode.

use crate::codec::{ContractMeta, PackDepth, SubtreeBlob, SubtreeKey};
use crate::config::OriginConfig;
use crate::packs::{EpochBatch, PackStore};
use crate::store::{ImmutableKind, ObjectStore, StoreError};
use alloy_primitives::{keccak256, Address, Bytes, B256, KECCAK256_EMPTY, U256};
use alloy_rlp::Decodable;
use alloy_trie::{
    nodes::TrieNode, proof::ProofRetainer, HashBuilder, Nibbles, TrieAccount, EMPTY_ROOT_HASH,
};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;

/// Target payload size per S3 pack during large bootstrap exports (~1 GiB).
const TARGET_BOOTSTRAP_PACK_BYTES: usize = 1024 * 1024 * 1024;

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
    /// Snapshot source violated required invariants (e.g. unsorted keys).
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
    /// Anchor block header bytes do not hash to `block_hash`.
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

    /// Override `state_root` explicitly (useful for testing mismatch rejection).
    pub fn set_state_root(&mut self, state_root: B256) {
        self.state_root = state_root;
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

    /// Recompute and set `self.state_root` from the inserted accounts and storage.
    pub fn finalize_state_root(&mut self) -> B256 {
        let root = self.compute_state_root();
        self.state_root = root;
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
// Adaptive Storage Pack Depth Selector
// ============================================================================

/// Select the initial storage [`PackDepth`] for a contract based on its storage
/// leaf count (`docs/origin-spec.md` §4.3, §5.1):
/// - `< 256` leaves → [`PackDepth::D0`]
/// - `256 .. 4_096` leaves → [`PackDepth::D2`]
/// - `4_096 .. 65_536` leaves → [`PackDepth::D4`]
/// - `>= 65_536` leaves → [`PackDepth::D6`]
pub fn choose_storage_pack_depth(leaf_count: u64) -> PackDepth {
    if leaf_count < 256 {
        PackDepth::D0
    } else if leaf_count < 4_096 {
        PackDepth::D2
    } else if leaf_count < 65_536 {
        PackDepth::D4
    } else {
        PackDepth::D6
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
// Bootstrap Export Pipeline
// ============================================================================

/// Export a complete verified state snapshot from `source` into S3 via [`PackStore`].
///
/// Guarantees:
/// - Recomputes every contract's `storage_root` and the full account `state_root` and
///   validates `raw_header` + all referenced bytecodes **before** writing any object to S3.
/// - Splits every trie into upper nodes (`path.len() < depth`) and zstd-encoded bottom
///   [`SubtreeBlob`]s (`path.len() >= depth`) in canonical `ethlight-tile` level/path order.
/// - Commits an initial durable checkpoint (`latest_checkpoint_seq = Some(manifest_seq)`)
///   and CAS-commits `manifest.json`.
pub fn export_snapshot<S: ObjectStore, Src: StateSnapshotSource>(
    store: Arc<S>,
    config: OriginConfig,
    source: &Src,
    dense_accounts: bool,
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

    let zstd_level = config.packs.zstd_level;

    let mut account_leaves: Vec<(B256, Vec<u8>)> = Vec::new();
    let mut upper_storage_updates: Vec<((B256, Nibbles), Option<Bytes>)> = Vec::new();
    let mut subtrees: Vec<(SubtreeKey, Vec<u8>)> = Vec::new();
    let mut contract_meta_updates: Vec<(B256, Option<ContractMeta>)> = Vec::new();
    let mut referenced_code_hashes: HashSet<B256> = HashSet::new();

    let mut accounts_exported: u64 = 0;
    let mut contracts_exported: u64 = 0;
    let mut storage_subtrees: u64 = 0;
    let mut legacy_empty_accounts: u64 = 0;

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

        // Stream and build this account's storage trie (if non-empty).
        let mut storage_leaves: Vec<(B256, Vec<u8>)> = Vec::new();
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
            storage_leaves.push((hashed_slot, alloy_rlp::encode(value)));
        }

        let storage_root = if storage_leaves.is_empty() {
            EMPTY_ROOT_HASH
        } else {
            let leaf_count = storage_leaves.len() as u64;
            let depth = choose_storage_pack_depth(leaf_count);
            let built = build_and_split_trie(&storage_leaves, depth)?;

            for (path, bytes) in built.upper {
                upper_storage_updates.push(((owner, path), Some(bytes)));
            }

            let mut approx_zstd_bytes: u64 = 0;
            for (prefix, blob) in built.subtrees {
                let encoded = blob.encode_zstd(zstd_level).map_err(BootstrapError::Trie)?;
                approx_zstd_bytes = approx_zstd_bytes.saturating_add(encoded.len() as u64);
                subtrees.push((SubtreeKey::Storage { owner, depth, prefix }, encoded));
                storage_subtrees += 1;
            }

            contract_meta_updates
                .push((owner, Some(ContractMeta::new(depth, leaf_count, approx_zstd_bytes))));
            contracts_exported += 1;
            built.root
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

        account_leaves.push((owner, alloy_rlp::encode(&trie_acc)));
        accounts_exported += 1;
    }

    if legacy_empty_accounts > 0 {
        tracing::warn!(
            block_number,
            legacy_empty_accounts,
            "bootstrap source contains EIP-161 empty accounts"
        );
    }

    // Build account trie and verify `state_root` BEFORE writing anything to S3.
    let built_accounts = build_and_split_trie(&account_leaves, PackDepth::D6)?;
    if built_accounts.root != expected_state_root {
        return Err(BootstrapError::StateRootMismatch {
            expected: expected_state_root,
            actual: built_accounts.root,
        });
    }

    // Collect and hash-verify all bytecodes before writing anything to S3.
    let mut immutables: Vec<(ImmutableKind, B256, Bytes)> =
        vec![(ImmutableKind::Header, block_hash, raw_header)];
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
            immutables.push((ImmutableKind::Bytecode, code_hash, bytecode));
            bytecodes_exported += 1;
        }
    }

    for &code_hash in &referenced_code_hashes {
        if !seen_codes.contains(&code_hash) {
            return Err(BootstrapError::MissingBytecode { code_hash });
        }
    }

    // Split account trie into upper_account (< 6 nibbles) and depth-6 bottom SubtreeBlobs.
    let upper_account_updates: Vec<(Nibbles, Option<Bytes>)> =
        built_accounts.upper.into_iter().map(|(p, b)| (p, Some(b))).collect();

    let mut account_subtrees: u64 = 0;
    for (prefix, blob) in built_accounts.subtrees {
        let encoded = blob.encode_zstd(zstd_level).map_err(BootstrapError::Trie)?;
        subtrees.push((SubtreeKey::Account(prefix), encoded));
        account_subtrees += 1;
    }

    // Flush to S3 via `PackStore::flush_epoch`, forcing a durable checkpoint on the
    // bootstrap commit (`checkpoint_every_epochs = 1`). Split into ~1 GiB packs only if
    // the dataset exceeds `TARGET_BOOTSTRAP_PACK_BYTES`.
    let manifest_seq = flush_bootstrap_to_store(
        store,
        config,
        dense_accounts,
        block_number,
        block_hash,
        built_accounts.root,
        subtrees,
        immutables,
        contract_meta_updates,
        upper_account_updates,
        upper_storage_updates,
    )?;

    Ok(ExportReport {
        block_number,
        block_hash,
        state_root: built_accounts.root,
        accounts_exported,
        contracts_exported,
        account_subtrees,
        storage_subtrees,
        bytecodes_exported,
        manifest_seq,
    })
}

#[allow(clippy::too_many_arguments)]
fn flush_bootstrap_to_store<S: ObjectStore>(
    store: Arc<S>,
    config: OriginConfig,
    dense_accounts: bool,
    block_number: u64,
    block_hash: B256,
    state_root: B256,
    subtrees: Vec<(SubtreeKey, Vec<u8>)>,
    immutables: Vec<(ImmutableKind, B256, Bytes)>,
    contract_meta_updates: Vec<(B256, Option<ContractMeta>)>,
    upper_account_updates: Vec<(Nibbles, Option<Bytes>)>,
    upper_storage_updates: Vec<((B256, Nibbles), Option<Bytes>)>,
) -> Result<u64, BootstrapError> {
    let total_subtree_bytes: usize = subtrees.iter().map(|(_, b)| b.len()).sum();
    let total_imm_bytes: usize = immutables.iter().map(|(_, _, b)| b.len()).sum();

    // Fast path: everything fits in a single mutable pack + single immutable pack.
    if total_subtree_bytes <= TARGET_BOOTSTRAP_PACK_BYTES
        && total_imm_bytes <= TARGET_BOOTSTRAP_PACK_BYTES
    {
        let mut export_cfg = config;
        export_cfg.packs.checkpoint_every_epochs = 1;
        let pack_store = if dense_accounts {
            PackStore::new_dense(store, export_cfg)
        } else {
            PackStore::new_sparse(store, export_cfg)
        };
        let report = pack_store.flush_epoch(EpochBatch {
            finalized_number: block_number,
            finalized_hash: block_hash,
            finalized_state_root: state_root,
            subtrees,
            deleted_subtrees: Vec::new(),
            immutables,
            contract_meta_updates,
            upper_account_updates,
            upper_storage_updates,
        })?;
        return Ok(report.manifest_seq);
    }

    // Large dataset path: chunk mutable subtrees and immutables into ~1 GiB packs,
    // flushing intermediate chunks without checkpointing, then writing the final
    // checkpoint + upper tries on the last commit.
    let mut subtree_chunks: Vec<Vec<(SubtreeKey, Vec<u8>)>> = Vec::new();
    let mut cur_chunk = Vec::new();
    let mut cur_bytes = 0usize;
    for entry in subtrees {
        let len = entry.1.len();
        if !cur_chunk.is_empty() && cur_bytes + len > TARGET_BOOTSTRAP_PACK_BYTES {
            subtree_chunks.push(std::mem::take(&mut cur_chunk));
            cur_bytes = 0;
        }
        cur_bytes += len;
        cur_chunk.push(entry);
    }
    if !cur_chunk.is_empty() {
        subtree_chunks.push(cur_chunk);
    }

    let mut imm_chunks: Vec<Vec<(ImmutableKind, B256, Bytes)>> = Vec::new();
    let mut cur_imm = Vec::new();
    let mut cur_imm_bytes = 0usize;
    for entry in immutables {
        let len = entry.2.len();
        if !cur_imm.is_empty() && cur_imm_bytes + len > TARGET_BOOTSTRAP_PACK_BYTES {
            imm_chunks.push(std::mem::take(&mut cur_imm));
            cur_imm_bytes = 0;
        }
        cur_imm_bytes += len;
        cur_imm.push(entry);
    }
    if !cur_imm.is_empty() {
        imm_chunks.push(cur_imm);
    }

    let total_batches = subtree_chunks.len().max(imm_chunks.len()).max(1);
    let mut s_iter = subtree_chunks.into_iter();
    let mut i_iter = imm_chunks.into_iter();

    // Intermediate chunks with checkpointing disabled (`checkpoint_every_epochs = 0`).
    let mut inter_cfg = config.clone();
    inter_cfg.packs.checkpoint_every_epochs = 0;
    let inter_store = if dense_accounts {
        PackStore::new_dense(Arc::clone(&store), inter_cfg)
    } else {
        PackStore::new_sparse(Arc::clone(&store), inter_cfg)
    };
    for _ in 0..total_batches.saturating_sub(1) {
        inter_store.flush_epoch(EpochBatch {
            finalized_number: block_number,
            finalized_hash: block_hash,
            finalized_state_root: state_root,
            subtrees: s_iter.next().unwrap_or_default(),
            deleted_subtrees: Vec::new(),
            immutables: i_iter.next().unwrap_or_default(),
            contract_meta_updates: Vec::new(),
            upper_account_updates: Vec::new(),
            upper_storage_updates: Vec::new(),
        })?;
    }
    drop(inter_store);

    // Final chunk: recover with `checkpoint_every_epochs = 1` and commit upper tries + metadata.
    let mut final_cfg = config;
    final_cfg.packs.checkpoint_every_epochs = 1;
    let final_store = if dense_accounts {
        PackStore::recover(store, final_cfg)?
    } else {
        PackStore::recover_sparse(store, final_cfg)?
    };
    let report = final_store.flush_epoch(EpochBatch {
        finalized_number: block_number,
        finalized_hash: block_hash,
        finalized_state_root: state_root,
        subtrees: s_iter.next().unwrap_or_default(),
        deleted_subtrees: Vec::new(),
        immutables: i_iter.next().unwrap_or_default(),
        contract_meta_updates,
        upper_account_updates,
        upper_storage_updates,
    })?;
    Ok(report.manifest_seq)
}

// ============================================================================
// Full S3 Snapshot Verification Pipeline
// ============================================================================

/// Recover [`PackStore`] from S3 and exhaustively verify the entire snapshot:
/// 1. Recovers `manifest.json` + checkpoint + any `packs_since_checkpoint`.
/// 2. Fetches and hash-verifies the anchor header (`ImmutableKind::Header`).
/// 3. Walks the ENTIRE account trie from `manifest.finalized_state_root` (upper + every
///    referenced depth-6 [`SubtreeBlob`] in S3), checking every node hash, embedded node,
///    and canonical account RLP, and recomputing the account `state_root`.
/// 4. For every account with `storage_root != EMPTY_ROOT_HASH`: walks its ENTIRE storage
///    trie from `upper_storage` + every referenced S3 storage [`SubtreeBlob`], checking
///    every node hash and recomputing `storage_root`.
/// 5. For every account with `code_hash != KECCAK256_EMPTY`: fetches its bytecode from S3
///    and asserts `keccak256(code) == code_hash`.
pub fn verify_snapshot<S: ObjectStore>(
    store: Arc<S>,
    config: OriginConfig,
    dense_accounts: bool,
) -> Result<VerifyReport, BootstrapError> {
    let pack_store = if dense_accounts {
        PackStore::recover(store, config)?
    } else {
        PackStore::recover_sparse(store, config)?
    };
    let manifest = pack_store.manifest();
    let block_number = manifest.finalized_number;
    let block_hash = manifest.finalized_hash;
    let state_root = manifest.finalized_state_root;

    // 1. Fetch & hash-verify anchor header.
    let raw_header = pack_store
        .get_immutable(ImmutableKind::Header, &block_hash)?
        .ok_or(BootstrapError::MissingHeader { block_hash })?;
    let actual_header_hash = keccak256(&raw_header);
    if actual_header_hash != block_hash {
        return Err(BootstrapError::CorruptHeader {
            expected: block_hash,
            actual: actual_header_hash,
        });
    }

    let upper_account = pack_store.upper_account_snapshot();
    let upper_storage = pack_store.upper_storage_snapshot();
    let contract_meta = pack_store.all_contract_meta();

    let mut acct_hb = HashBuilder::default();
    let mut prev_acct_key: Option<Nibbles> = None;
    let mut accounts_verified: u64 = 0;
    let mut contracts_verified: u64 = 0;
    let mut storage_nodes_verified: u64 = 0;
    let mut verified_bytecodes: HashSet<B256> = HashSet::new();

    // 2. Walk the entire account trie in canonical ascending nibble order.
    let account_nodes_verified = walk_and_verify_trie(
        &pack_store,
        None,
        state_root,
        PackDepth::D6,
        &|p| upper_account.get(p).cloned(),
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

            // 3. Verify complete storage trie if non-empty.
            if account.storage_root != EMPTY_ROOT_HASH {
                let stor_depth = contract_meta.get(&owner).map_or(PackDepth::D0, |m| m.depth);
                let mut stor_hb = HashBuilder::default();
                let mut prev_slot_key: Option<Nibbles> = None;

                let stor_nodes = walk_and_verify_trie(
                    &pack_store,
                    Some(owner),
                    account.storage_root,
                    stor_depth,
                    &|p| upper_storage.get(&(owner, *p)).cloned(),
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

                storage_nodes_verified += stor_nodes;
                contracts_verified += 1;
            }

            // 4. Verify contract bytecode if non-empty.
            if account.code_hash != KECCAK256_EMPTY && verified_bytecodes.insert(account.code_hash)
            {
                let code = pack_store
                    .get_immutable(ImmutableKind::Bytecode, &account.code_hash)?
                    .ok_or(BootstrapError::MissingBytecode { code_hash: account.code_hash })?;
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
// Trie Build, Split, and Full-Walk Helpers
// ============================================================================

struct BuiltTrie {
    root: B256,
    upper: Vec<(Nibbles, Bytes)>,
    subtrees: Vec<(u32, SubtreeBlob)>,
}

/// Build an Ethereum MPT from strictly ascending `(B256, rlp_value)` leaves and split
/// its reachable hashed nodes into `upper` (`path.len() < depth`) and bottom
/// [`SubtreeBlob`]s (`path.len() >= depth`, in canonical `ethlight-tile` level/path order).
fn build_and_split_trie(
    leaves: &[(B256, Vec<u8>)],
    depth: PackDepth,
) -> Result<BuiltTrie, BootstrapError> {
    if leaves.is_empty() {
        return Ok(BuiltTrie { root: EMPTY_ROOT_HASH, upper: Vec::new(), subtrees: Vec::new() });
    }

    let targets = leaves.iter().map(|(k, _)| Nibbles::unpack(*k));
    let mut hb = HashBuilder::default().with_proof_retainer(ProofRetainer::from_iter(targets));
    for (k, v) in leaves {
        hb.add_leaf(Nibbles::unpack(*k), v);
    }
    let root = hb.root();
    let all_nodes: HashMap<Nibbles, Bytes> =
        hb.take_proof_nodes().into_nodes_sorted().into_iter().collect();

    let depth_nibbles = depth.nibbles();
    let mut upper: Vec<(Nibbles, Bytes)> = Vec::new();
    let mut subtrees: BTreeMap<u32, SubtreeBlob> = BTreeMap::new();
    let mut queue: VecDeque<(Nibbles, B256)> = VecDeque::new();
    queue.push_back((Nibbles::default(), root));

    while let Some((path, expected_hash)) = queue.pop_front() {
        let rlp = all_nodes.get(&path).ok_or_else(|| {
            BootstrapError::Trie(format!(
                "missing retained trie node at {path:?} ({expected_hash:#x})"
            ))
        })?;
        let actual = keccak256(rlp);
        if actual != expected_hash {
            return Err(BootstrapError::Trie(format!(
                "retained trie node hash mismatch at {path:?}: expected {expected_hash:#x}, got {actual:#x}"
            )));
        }

        if path.len() < depth_nibbles {
            let children = ethlight_tile::children(&path, rlp)
                .map_err(|e| BootstrapError::Trie(format!("decode node at {path:?}: {e}")))?;
            upper.push((path, rlp.clone()));
            for child in children {
                queue.push_back(child);
            }
        } else {
            // Unique hashed entry-point for this `depth`-nibble prefix.
            let prefix = nibbles_prefix_u32(&path, depth_nibbles);
            let blob = collect_subtree_bfs(&all_nodes, path, expected_hash)?;
            if subtrees.insert(prefix, blob).is_some() {
                return Err(BootstrapError::Trie(format!(
                    "duplicate bottom subtree entry-point for depth {depth:?} prefix {prefix:#x}"
                )));
            }
        }
    }

    Ok(BuiltTrie { root, upper, subtrees: subtrees.into_iter().collect() })
}

/// Collect a complete bottom subtree in canonical `ethlight-tile` BFS (level/path) order.
fn collect_subtree_bfs(
    all_nodes: &HashMap<Nibbles, Bytes>,
    root_path: Nibbles,
    root_hash: B256,
) -> Result<SubtreeBlob, BootstrapError> {
    let mut nodes: Vec<Bytes> = Vec::new();
    let mut level: Vec<(Nibbles, B256)> = vec![(root_path, root_hash)];

    while !level.is_empty() {
        let mut next: Vec<(Nibbles, B256)> = Vec::new();
        for (path, expected_hash) in level {
            let rlp = all_nodes.get(&path).ok_or_else(|| {
                BootstrapError::Trie(format!(
                    "missing retained bottom node at {path:?} ({expected_hash:#x})"
                ))
            })?;
            let actual = keccak256(rlp);
            if actual != expected_hash {
                return Err(BootstrapError::Trie(format!(
                    "retained bottom node hash mismatch at {path:?}: expected {expected_hash:#x}, got {actual:#x}"
                )));
            }
            let children = ethlight_tile::children(&path, rlp)
                .map_err(|e| BootstrapError::Trie(format!("decode bottom node at {path:?}: {e}")))?;
            next.extend(children);
            nodes.push(rlp.clone());
        }
        level = next;
    }

    Ok(SubtreeBlob::new(root_hash, nodes))
}

/// Exhaustively walk a trie from `expected_root`, verifying every hashed node (upper and
/// bottom S3 subtrees) and every embedded node, invoking `on_leaf` in ascending key order.
fn walk_and_verify_trie<S, U, F>(
    pack_store: &PackStore<S>,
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

    let mut subtree_cache: HashMap<u32, HashMap<B256, Bytes>> = HashMap::new();
    let mut nodes_verified: u64 = 0;

    walk_hashed_node(
        pack_store,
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
    owner: Option<B256>,
    path: Nibbles,
    expected_hash: B256,
    pack_depth: PackDepth,
    upper_lookup: &U,
    subtree_cache: &mut HashMap<u32, HashMap<B256, Bytes>>,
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
        let prefix = nibbles_prefix_u32(&path, depth_nibbles);
        let key = match owner {
            None => SubtreeKey::Account(prefix),
            Some(o) => SubtreeKey::Storage { owner: o, depth: pack_depth, prefix },
        };

        if !subtree_cache.contains_key(&prefix) {
            let zstd_bytes = pack_store.get_subtree_zstd(&key)?.ok_or(
                BootstrapError::MissingSubtree { key, path, expected: expected_hash },
            )?;
            let blob = SubtreeBlob::decode_zstd(&zstd_bytes).map_err(|reason| {
                BootstrapError::CorruptNode {
                    owner,
                    path,
                    expected: expected_hash,
                    actual: B256::ZERO,
                    reason: format!("corrupt subtree blob {key:?}: {reason}"),
                }
            })?;
            if blob.root_hash != expected_hash {
                return Err(BootstrapError::CorruptNode {
                    owner,
                    path,
                    expected: expected_hash,
                    actual: blob.root_hash,
                    reason: format!("subtree {key:?} root_hash mismatch"),
                });
            }
            let mut node_map = HashMap::with_capacity(blob.nodes.len());
            for node in blob.nodes {
                node_map.insert(keccak256(&node), node);
            }
            subtree_cache.insert(prefix, node_map);
        }

        let node_map = subtree_cache.get(&prefix).expect("inserted above");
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
    owner: Option<B256>,
    path: Nibbles,
    parent_hash: B256,
    node: TrieNode,
    pack_depth: PackDepth,
    upper_lookup: &U,
    subtree_cache: &mut HashMap<u32, HashMap<B256, Bytes>>,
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

fn nibbles_prefix_u32(path: &Nibbles, depth_nibbles: usize) -> u32 {
    debug_assert!(path.len() >= depth_nibbles);
    let mut prefix: u32 = 0;
    for i in 0..depth_nibbles {
        prefix = (prefix << 4) | (path.get_unchecked(i) as u32);
    }
    prefix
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
// Optional Reth Datadir Adapter (`--features reth-export`)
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
    use std::path::Path;
    use std::sync::Arc;

    /// Read-only [`StateSnapshotSource`] backed by a frozen `reth` datadir.
    ///
    /// Opens `<datadir>/db` (MDBX read-only) and `<datadir>/static_files` at the
    /// finalized tip block recorded in the `Finish` stage checkpoint (or an explicit
    /// `block_number` that matches the frozen database head).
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
            let datadir = datadir.as_ref();
            let db = open_db_read_only(datadir.join("db"), DatabaseArguments::default())
                .map_err(|e| BootstrapError::Source(format!("open reth db: {e}")))?;
            let sf = StaticFileProvider::<EthPrimitives>::read_only(datadir.join("static_files"))
                .map_err(|e| BootstrapError::Source(format!("open reth static_files: {e}")))?;

            let tx = db
                .tx()
                .map_err(|e| BootstrapError::Source(format!("begin reth ro tx: {e}")))?;

            let finish_block = tx
                .get::<tables::StageCheckpoints>("Finish".to_owned())
                .map_err(|e| BootstrapError::Source(format!("read Finish checkpoint: {e}")))?
                .map(|c| c.block_number);

            let block_number = match (expected_block, finish_block) {
                (Some(req), Some(tip)) if req != tip => {
                    return Err(BootstrapError::InvalidSnapshot(format!(
                        "requested block {req} does not match frozen reth tip {tip}"
                    )));
                }
                (Some(req), _) => req,
                (None, Some(tip)) => tip,
                (None, None) => {
                    return Err(BootstrapError::Source(
                        "reth Finish stage checkpoint not found".into(),
                    ));
                }
            };

            let header = sf
                .header_by_number(block_number)
                .map_err(|e| BootstrapError::Source(format!("read header {block_number}: {e}")))?
                .or_else(|| tx.get::<tables::Headers>(block_number).ok().flatten())
                .ok_or_else(|| {
                    BootstrapError::Source(format!("header {block_number} not found in reth"))
                })?;

            let raw_header = Bytes::from(alloy_rlp::encode(&header));
            let block_hash = keccak256(&raw_header);
            let state_root = header.state_root;
            drop(tx);

            Ok(Self { db: Arc::new(db), block_number, block_hash, state_root, raw_header })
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
            let tx = self
                .db
                .tx()
                .map_err(|e| BootstrapError::Source(format!("reth tx for accounts: {e}")))?;
            let mut cur = tx
                .cursor_read::<tables::HashedAccounts>()
                .map_err(|e| BootstrapError::Source(format!("reth HashedAccounts cursor: {e}")))?;
            let mut out = Vec::new();
            let mut item = cur
                .first()
                .map_err(|e| BootstrapError::Source(format!("HashedAccounts first: {e}")))?;
            while let Some((hashed_addr, acc)) = item {
                out.push((
                    hashed_addr,
                    SnapshotAccount {
                        nonce: acc.nonce,
                        balance: acc.balance,
                        code_hash: acc.get_bytecode_hash(),
                    },
                ));
                item = cur
                    .next()
                    .map_err(|e| BootstrapError::Source(format!("HashedAccounts next: {e}")))?;
            }
            Ok(Box::new(out.into_iter().map(Ok)))
        }

        fn contract_storage(
            &self,
            owner: B256,
        ) -> Result<
            Box<dyn Iterator<Item = Result<(B256, U256), BootstrapError>> + '_>,
            BootstrapError,
        > {
            let tx = self
                .db
                .tx()
                .map_err(|e| BootstrapError::Source(format!("reth tx for storage: {e}")))?;
            let mut cur = tx
                .cursor_dup_read::<tables::HashedStorages>()
                .map_err(|e| BootstrapError::Source(format!("reth HashedStorages cursor: {e}")))?;
            let mut out = Vec::new();
            let mut item = cur
                .seek_exact(owner)
                .map_err(|e| BootstrapError::Source(format!("HashedStorages seek_exact: {e}")))?;
            while let Some((_, entry)) = item {
                if !entry.value.is_zero() {
                    out.push((entry.key, entry.value));
                }
                item = cur
                    .next_dup()
                    .map_err(|e| BootstrapError::Source(format!("HashedStorages next_dup: {e}")))?;
            }
            Ok(Box::new(out.into_iter().map(Ok)))
        }

        fn bytecodes(
            &self,
        ) -> Result<
            Box<dyn Iterator<Item = Result<(B256, Bytes), BootstrapError>> + '_>,
            BootstrapError,
        > {
            let tx = self
                .db
                .tx()
                .map_err(|e| BootstrapError::Source(format!("reth tx for bytecodes: {e}")))?;
            let mut cur = tx
                .cursor_read::<tables::Bytecodes>()
                .map_err(|e| BootstrapError::Source(format!("reth Bytecodes cursor: {e}")))?;
            let mut out = Vec::new();
            let mut item = cur
                .first()
                .map_err(|e| BootstrapError::Source(format!("Bytecodes first: {e}")))?;
            while let Some((code_hash, code)) = item {
                out.push((code_hash, code.original_bytes()));
                item = cur
                    .next()
                    .map_err(|e| BootstrapError::Source(format!("Bytecodes next: {e}")))?;
            }
            Ok(Box::new(out.into_iter().map(Ok)))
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
    use crate::codec::PackPtr;
    use crate::packs::{checkpoint_key, decode_checkpoint, encode_checkpoint, pack_key};
    use crate::state::{BalState, ReadView};
    use crate::store::MemObjectStore;
    use ethlight_tile::{build as build_tile, read as read_tile, Cache, Outcome, MAX_TILE};
    use std::sync::atomic::Ordering;

    fn test_config() -> OriginConfig {
        let mut cfg = OriginConfig::default();
        cfg.packs.zstd_level = 1;
        cfg.packs.checkpoint_every_epochs = 24; // export_snapshot must force checkpointing!
        cfg
    }

    fn hashed_slot(tag: u64) -> B256 {
        keccak256(tag.to_be_bytes())
    }

    /// Build a rich synthetic snapshot exercising:
    /// - Regular EOAs
    /// - Two accounts colliding on the first 6 nibbles (`0xabcdef...`) so depth-6 account
    ///   bottom `SubtreeBlob`s are generated and exercised
    /// - A contract with bytecode and empty storage
    /// - A `PackDepth::D0` contract (24 storage slots + bytecode)
    /// - A `PackDepth::D2` contract (300 storage slots >= 256 + bytecode, producing both
    ///   `upper_storage` nodes and multiple `D2` bottom storage subtrees)
    /// - A second `D0` contract sharing the exact same bytecode (verifies deduplication)
    fn rich_snapshot() -> (
        MemSnapshotSource,
        Vec<(B256, SnapshotAccount)>,
        B256,
        Vec<(B256, U256)>,
        B256,
        Vec<(B256, U256)>,
    ) {
        let raw_header = Bytes::from_static(b"ethlight-bootstrap-anchor-header-block-42000");
        let mut src = MemSnapshotSource::new(42_000, raw_header);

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

        // Third colliding account deeper under `0xabcdef01...` to force multi-level depth-6 subtree.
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

        // 4. D0 contract (24 slots < 256)
        let code_d0 = Bytes::from_static(&[0x60, 0x42, 0x60, 0x00, 0x52, 0x60, 0x20, 0x60, 0x00, 0xf3]);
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

        // 6. D2 contract (300 slots >= 256, < 4096)
        let code_d2 = Bytes::from_static(&[0x60, 0x01, 0x60, 0x02, 0x01, 0x00, 0xfe]);
        let d2_slots: Vec<(B256, U256)> = (1u64..=300)
            .map(|i| (hashed_slot(30_000 + i), U256::from(i * 77_777 + 3)))
            .collect();
        let d2_owner = src.insert_contract(
            Address::repeat_byte(0x60),
            4,
            U256::from(10_000u64),
            code_d2,
            d2_slots.clone(),
        );

        src.finalize_state_root();

        let all_accounts: Vec<(B256, SnapshotAccount)> =
            src.accounts.iter().map(|(&k, &v)| (k, v)).collect();
        (src, all_accounts, d0_owner, d0_slots, d2_owner, d2_slots)
    }

    #[test]
    fn choose_storage_pack_depth_boundaries() {
        assert_eq!(choose_storage_pack_depth(0), PackDepth::D0);
        assert_eq!(choose_storage_pack_depth(1), PackDepth::D0);
        assert_eq!(choose_storage_pack_depth(255), PackDepth::D0);
        assert_eq!(choose_storage_pack_depth(256), PackDepth::D2);
        assert_eq!(choose_storage_pack_depth(4_095), PackDepth::D2);
        assert_eq!(choose_storage_pack_depth(4_096), PackDepth::D4);
        assert_eq!(choose_storage_pack_depth(65_535), PackDepth::D4);
        assert_eq!(choose_storage_pack_depth(65_536), PackDepth::D6);
        assert_eq!(choose_storage_pack_depth(10_000_000), PackDepth::D6);
    }

    #[test]
    fn export_and_verify_empty_state_snapshot() {
        let store = Arc::new(MemObjectStore::new());
        let src = MemSnapshotSource::new(0, Bytes::from_static(b"genesis-empty-header"));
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

        let ver = verify_snapshot(Arc::clone(&store), test_config(), false).unwrap();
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
    fn export_and_verify_roundtrip_eoa_d0_d2_and_empty_account_check() {
        let (mut src, _, d0_owner, _, d2_owner, _) = rich_snapshot();

        // Also insert an explicit legacy EIP-161 empty account to verify bootstrap handles it
        // faithfully without breaking state_root or verification.
        let legacy_empty_owner = keccak256(Address::repeat_byte(0xfe));
        src.insert_account(legacy_empty_owner, SnapshotAccount::eoa(0, U256::ZERO));
        src.finalize_state_root();

        let store = Arc::new(MemObjectStore::new());
        let exp = export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap();

        // 8 EOAs + 3 colliding EOAs + 1 code-only + 2 D0 contracts + 1 D2 contract + 1 legacy empty = 16
        assert_eq!(exp.accounts_exported, 16);
        // 2 D0 contracts + 1 D2 contract have non-empty storage
        assert_eq!(exp.contracts_exported, 3);
        // 3 colliding accounts share 0xabcdef prefix -> 1 depth-6 account subtree
        assert_eq!(exp.account_subtrees, 1);
        // 2 D0 subtrees (1 each) + many D2 subtrees
        assert!(exp.storage_subtrees > 2, "expected D2 storage subtrees, got {}", exp.storage_subtrees);
        // 3 unique non-empty bytecodes (code_empty_stor, code_d0 deduplicated, code_d2)
        assert_eq!(exp.bytecodes_exported, 3);
        assert_eq!(exp.manifest_seq, 1);

        // Verify PackStore recovered cleanly with initial checkpoint + expected PackDepths.
        let ps = PackStore::recover_sparse(Arc::clone(&store), test_config()).unwrap();
        let manifest = ps.manifest();
        assert_eq!(manifest.latest_checkpoint_seq, Some(1));
        assert!(manifest.packs_since_checkpoint.is_empty());
        assert_eq!(ps.all_contract_meta()[&d0_owner].depth, PackDepth::D0);
        assert_eq!(ps.all_contract_meta()[&d2_owner].depth, PackDepth::D2);
        assert!(!ps.upper_account_snapshot().is_empty());
        assert!(ps.upper_storage_snapshot().keys().any(|(o, _)| *o == d2_owner));
        assert!(!ps.upper_storage_snapshot().keys().any(|(o, _)| *o == d0_owner));

        // Exhaustive verification must pass with exact matching counts.
        let ver = verify_snapshot(Arc::clone(&store), test_config(), false).unwrap();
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
    fn exported_state_serves_verifiable_tiles_via_bal_state() {
        let (src, all_accounts, d0_owner, d0_slots, d2_owner, d2_slots) = rich_snapshot();
        let store = Arc::new(MemObjectStore::new());
        let cfg = test_config();

        let exp = export_snapshot(Arc::clone(&store), cfg.clone(), &src, false).unwrap();

        // Recover PackStore and mount directly into BalState.
        let pack_store = PackStore::recover_sparse(Arc::clone(&store), cfg.clone()).unwrap();
        let manifest = pack_store.manifest();
        let view = ReadView::new(
            manifest.finalized_number,
            manifest.finalized_hash,
            manifest.finalized_state_root,
            pack_store.upper_account_snapshot(),
            pack_store.upper_storage_snapshot(),
        );
        let state = BalState::new(pack_store, cfg, view);

        // Verify anchor header and every deployed bytecode through BalState.
        assert_eq!(state.get_header(&exp.block_hash).unwrap(), Some(src.raw_header()));
        for (ch, code) in &src.bytecodes {
            assert_eq!(state.get_bytecode(ch).unwrap(), Some(code.clone()));
        }

        // Walk & verify EVERY account and EVERY storage slot (D0 + D2) using ethlight_tile::read
        // under both MAX_TILE and a tight 600-byte tile limit to exercise multi-tile traversal.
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

                // If this is the D0 or D2 contract, verify every single storage slot via tiles.
                if owner == d0_owner || owner == d2_owner {
                    let slots = if owner == d0_owner { &d0_slots } else { &d2_slots };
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
                    // Prove absence of a non-existent storage slot.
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

            // Prove absence of a non-existent account.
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
            let ptr = ps.subtree_ptr(&SubtreeKey::Account(0x00ab_cdef));
            assert!(!ptr.is_empty(), "expected depth-6 account subtree at 0xabcdef");

            let key = pack_key(ptr.pack_id);
            let mut obj = store.get_object(&key).unwrap();
            let flip_at = ptr.offset as usize + (ptr.len as usize / 2);
            obj.bytes[flip_at] ^= 0x01;
            store.put_object(&key, obj.bytes).unwrap();

            let err = verify_snapshot(Arc::clone(&store), test_config(), false).unwrap_err();
            assert!(
                matches!(err, BootstrapError::CorruptNode { owner: None, .. } | BootstrapError::Store(_)),
                "unexpected error for corrupt account subtree: {err:?}"
            );
        }

        // Test 2: corrupt 1 byte inside a D0 storage subtree blob in S3.
        {
            let store = Arc::new(MemObjectStore::new());
            export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap();

            let ps = PackStore::recover_sparse(Arc::clone(&store), test_config()).unwrap();
            let ptr = ps.subtree_ptr(&SubtreeKey::Storage {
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

            let err = verify_snapshot(Arc::clone(&store), test_config(), false).unwrap_err();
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
            let ptr = ps.immutable_ptr(ImmutableKind::Bytecode, &target_code_hash);
            assert!(!ptr.is_empty());

            let key = pack_key(ptr.pack_id);
            let mut obj = store.get_object(&key).unwrap();
            let flip_at = ptr.offset as usize + (ptr.len as usize / 2);
            obj.bytes[flip_at] ^= 0x55;
            store.put_object(&key, obj.bytes).unwrap();

            let err = verify_snapshot(Arc::clone(&store), test_config(), false).unwrap_err();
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
            ckpt.immutables
                .retain(|&((kind, hash), _)| !(kind == ImmutableKind::Bytecode && hash == target_code_hash));
            let reencoded = encode_checkpoint(&ckpt, 1).unwrap();
            store.put_object(&ckpt_key, reencoded).unwrap();

            let err = verify_snapshot(Arc::clone(&store), test_config(), false).unwrap_err();
            assert!(
                matches!(err, BootstrapError::MissingBytecode { code_hash } if code_hash == target_code_hash),
                "expected MissingBytecode, got: {err:?}"
            );
        }

        // Subcase C: point bytecode PackPtr at a different immutable entry (valid zstd, wrong bytes)
        // -> CorruptBytecode!
        {
            let store = Arc::new(MemObjectStore::new());
            export_snapshot(Arc::clone(&store), test_config(), &src, false).unwrap();

            let ps = PackStore::recover_sparse(Arc::clone(&store), test_config()).unwrap();
            let header_ptr: PackPtr = ps.immutable_ptr(ImmutableKind::Header, &src.block_hash());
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

            let err = verify_snapshot(Arc::clone(&store), test_config(), false).unwrap_err();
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
}
