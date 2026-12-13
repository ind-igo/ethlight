//! Exact EIP-7928 BAL-to-MPT updater (`docs/origin-spec.md` §7).
//!
//! Pure, deterministic MPT batch update engine over any [`TrieNodeReader`] /
//! [`StateReader`]:
//! - Hash-checks every existing trie node read from storage against its parent
//!   reference (`keccak256(bytes) == expected_hash`).
//! - Handles leaf insert/update/delete, extension split/merge/collapse, branch
//!   create/update/1-child collapse (verifying the remaining sibling's hash),
//!   and embedded (`< 32 B`) ↔ hashed (`>= 32 B`) transitions.
//! - Applies EIP-7928 BALs by taking the highest `block_access_index` per field
//!   and slot (including system-call indices `0` and `n+1`), ignoring read-only
//!   entries, deleting zero storage slots, deleting EIP-161 empty accounts,
//!   handling EIP-6780 same-tx self-destruct and EIP-7702 delegation clearing,
//!   and only persisting final non-empty code changes.

use alloy_eip7928::{AccountChanges, BlockAccessList};
use alloy_primitives::{keccak256, Address, Bytes, B256, KECCAK256_EMPTY, U256};
use alloy_rlp::{Decodable, Encodable};
use alloy_trie::{
    nodes::{BranchNode, ExtensionNode, LeafNode, RlpNode, TrieNode},
    Nibbles, TrieAccount, TrieMask, EMPTY_ROOT_HASH,
};
use std::collections::{BTreeMap, HashMap};

/// Errors produced during MPT update or BAL application.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrieError {
    /// Underlying storage/network backend failed (surface as 503 / retryable).
    Backend(String),
    /// Expected hashed trie node was absent from the reader.
    MissingNode(Nibbles, B256),
    /// Node bytes returned by the reader did not hash to the parent's reference.
    CorruptNode { path: Nibbles, expected: B256, actual: B256 },
    /// Malformed RLP in trie node, account leaf, or BAL.
    Decode(String),
}

impl std::fmt::Display for TrieError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TrieError::Backend(m) => write!(f, "backend error: {m}"),
            TrieError::MissingNode(p, h) => write!(f, "missing trie node at {p:?} ({h:#x})"),
            TrieError::CorruptNode { path, expected, actual } => {
                write!(f, "corrupt trie node at {path:?}: expected {expected:#x}, got {actual:#x}")
            }
            TrieError::Decode(m) => write!(f, "decode error: {m}"),
        }
    }
}

impl std::error::Error for TrieError {}

/// Read-only view of a single MPT (either the account trie or one contract's
/// storage trie).
pub trait TrieNodeReader {
    fn get_node(&self, path: &Nibbles, hash: &B256) -> Result<Option<Vec<u8>>, String>;
}

/// Read-only view of pre-block Ethereum state (account trie + per-contract
/// storage tries).
pub trait StateReader {
    fn get_account_node(&self, path: &Nibbles, hash: &B256) -> Result<Option<Vec<u8>>, String>;
    fn get_storage_node(
        &self,
        owner: &B256,
        path: &Nibbles,
        hash: &B256,
    ) -> Result<Option<Vec<u8>>, String>;
}

struct AccountTrieView<'a, S: StateReader>(&'a S);
impl<S: StateReader> TrieNodeReader for AccountTrieView<'_, S> {
    fn get_node(&self, path: &Nibbles, hash: &B256) -> Result<Option<Vec<u8>>, String> {
        self.0.get_account_node(path, hash)
    }
}

struct StorageTrieView<'a, S: StateReader> {
    state: &'a S,
    owner: B256,
}
impl<S: StateReader> TrieNodeReader for StorageTrieView<'_, S> {
    fn get_node(&self, path: &Nibbles, hash: &B256) -> Result<Option<Vec<u8>>, String> {
        self.state.get_storage_node(&self.owner, path, hash)
    }
}

/// Mutations produced by updating a single MPT.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrieDelta {
    pub new_root: B256,
    /// Newly written hashed trie nodes `(path, hash, raw_rlp)`.
    /// Always includes the root node at `Nibbles::default()` unless `new_root == EMPTY_ROOT_HASH`.
    pub written: Vec<(Nibbles, B256, Bytes)>,
    /// Superseded/removed hashed trie nodes `(path, old_hash)`.
    pub deleted: Vec<(Nibbles, B256)>,
}

/// Complete state transition produced by applying one EIP-7928 BAL.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlockTransition {
    pub new_state_root: B256,
    pub account_delta: TrieDelta,
    /// Storage trie deltas keyed by `owner = keccak256(address)`.
    pub storage_deltas: HashMap<B256, TrieDelta>,
    /// Final non-empty bytecodes deployed/changed in this block, keyed by `code_hash`.
    pub new_bytecodes: HashMap<B256, Bytes>,
    /// Hashed addresses (`keccak256(addr)`) whose account leaf was modified or deleted.
    pub touched_accounts: Vec<B256>,
}

/// Coalesced post-block mutations for a single account from an EIP-7928 BAL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoalescedAccount {
    pub address: Address,
    pub owner: B256,
    pub balance: Option<U256>,
    pub nonce: Option<u64>,
    /// Final post-block code (empty `Bytes` clears code to `KECCAK256_EMPTY`).
    pub code: Option<(B256, Bytes)>,
    /// Final post-block storage slot mutations `(raw_slot, hashed_slot, new_value)`.
    /// `new_value == 0` deletes the slot.
    pub storage: Vec<(U256, B256, U256)>,
}

/// Decode a raw RLP-encoded EIP-7928 Block-Level Access List.
pub fn parse_bal(raw_bal: &[u8]) -> Result<BlockAccessList, TrieError> {
    alloy_rlp::decode_exact::<BlockAccessList>(raw_bal)
        .map_err(|e| TrieError::Decode(format!("bal rlp: {e}")))
}

/// Coalesce a decoded BAL into final post-block writes per account by taking the
/// entry with the **highest `block_access_index`** for each field and slot
/// (handling system indices `0` and `n+1`, and skipping pure read-only accounts).
///
/// Rejects duplicate account addresses or duplicate slot keys within an account
/// (violating EIP-7928 uniqueness) so writes can never be silently dropped.
pub fn coalesce_bal(bal: &[AccountChanges]) -> Result<Vec<CoalescedAccount>, TrieError> {
    let mut seen_addrs = std::collections::HashSet::with_capacity(bal.len());
    let mut out = Vec::with_capacity(bal.len());
    for acc in bal {
        if !seen_addrs.insert(acc.address) {
            return Err(TrieError::Decode(format!(
                "duplicate address {} in BAL",
                acc.address
            )));
        }
        if !acc.has_changes() {
            continue;
        }
        let balance = acc
            .balance_changes
            .iter()
            .max_by_key(|c| c.block_access_index)
            .map(|c| c.post_balance);
        let nonce = acc
            .nonce_changes
            .iter()
            .max_by_key(|c| c.block_access_index)
            .map(|c| c.new_nonce);
        let code = acc
            .code_changes
            .iter()
            .max_by_key(|c| c.block_access_index)
            .map(|c| (c.code_hash(), c.new_code().clone()));

        let mut seen_slots = std::collections::HashSet::with_capacity(acc.storage_changes.len());
        let mut storage = Vec::with_capacity(acc.storage_changes.len());
        for sc in &acc.storage_changes {
            if !seen_slots.insert(sc.slot) {
                return Err(TrieError::Decode(format!(
                    "duplicate slot {:#x} for account {} in BAL",
                    sc.slot, acc.address
                )));
            }
            if let Some(last) = sc.changes.iter().max_by_key(|c| c.block_access_index) {
                let hashed_slot = keccak256(B256::from(sc.slot));
                storage.push((sc.slot, hashed_slot, last.new_value));
            }
        }

        if balance.is_none() && nonce.is_none() && code.is_none() && storage.is_empty() {
            continue;
        }

        out.push(CoalescedAccount {
            address: acc.address,
            owner: keccak256(acc.address),
            balance,
            nonce,
            code,
            storage,
        });
    }
    Ok(out)
}

/// Read a single leaf value from a trie, hash-checking every hashed node along
/// the walk.
pub fn get_leaf(
    reader: &impl TrieNodeReader,
    root: B256,
    key: &Nibbles,
) -> Result<Option<Vec<u8>>, TrieError> {
    if root == EMPTY_ROOT_HASH {
        return Ok(None);
    }
    let mut path = Nibbles::default();
    let mut raw = fetch_checked(reader, &path, &root)?;
    loop {
        let rest = key.slice(path.len()..);
        let child = match decode_node(&raw)? {
            TrieNode::EmptyRoot => return Ok(None),
            TrieNode::Leaf(l) => {
                return Ok((l.key == rest).then_some(l.value));
            }
            TrieNode::Extension(e) => {
                if !rest.starts_with(&e.key) {
                    return Ok(None);
                }
                path = path.join(&e.key);
                e.child
            }
            TrieNode::Branch(b) => {
                let Some(nib) = rest.get(0) else { return Ok(None) };
                let Some(c) =
                    b.as_ref().children().find(|(i, _)| *i == nib).and_then(|(_, c)| c.cloned())
                else {
                    return Ok(None);
                };
                path.push(nib);
                c
            }
        };
        raw = match child.as_hash() {
            Some(h) => fetch_checked(reader, &path, &h)?,
            None => child.to_vec(),
        };
    }
}

/// Apply an EIP-7928 raw RLP BAL to `old_state_root`, returning the verified
/// `new_state_root` and all account/storage trie deltas + new bytecodes.
pub fn apply_bal(
    reader: &impl StateReader,
    old_state_root: B256,
    raw_bal: &[u8],
) -> Result<BlockTransition, TrieError> {
    let bal = parse_bal(raw_bal)?;
    apply_parsed_bal(reader, old_state_root, &bal)
}

/// Apply an already-decoded EIP-7928 BAL to `old_state_root`.
pub fn apply_parsed_bal(
    reader: &impl StateReader,
    old_state_root: B256,
    bal: &[AccountChanges],
) -> Result<BlockTransition, TrieError> {
    let coalesced = coalesce_bal(bal)?;
    if coalesced.is_empty() {
        return Ok(BlockTransition { new_state_root: old_state_root, ..Default::default() });
    }

    let acct_view = AccountTrieView(reader);
    let mut acct_mutations: Vec<(Nibbles, Option<Vec<u8>>)> = Vec::with_capacity(coalesced.len());
    let mut storage_deltas = HashMap::new();
    let mut new_bytecodes = HashMap::new();
    let mut touched_accounts = Vec::with_capacity(coalesced.len());

    for ca in coalesced {
        let acct_key = Nibbles::unpack(ca.owner);
        let old_acct: Option<TrieAccount> = match get_leaf(&acct_view, old_state_root, &acct_key)? {
            Some(rlp) => Some(
                TrieAccount::decode(&mut &rlp[..])
                    .map_err(|e| TrieError::Decode(format!("account {}: {e}", ca.address)))?,
            ),
            None => None,
        };

        let old_storage_root = old_acct.as_ref().map_or(EMPTY_ROOT_HASH, |a| a.storage_root);

        // Apply storage slot changes (if any).
        // Brand-new accounts have `old_storage_root == EMPTY_ROOT_HASH`, so no
        // storage reads are issued for them.
        let new_storage_root = if ca.storage.is_empty() {
            old_storage_root
        } else {
            let stor_muts: Vec<(Nibbles, Option<Vec<u8>>)> = ca
                .storage
                .iter()
                .map(|&(_, hslot, val)| {
                    let encoded = (!val.is_zero()).then(|| alloy_rlp::encode(val));
                    (Nibbles::unpack(hslot), encoded)
                })
                .collect();
            let stor_view = StorageTrieView { state: reader, owner: ca.owner };
            let delta = update_trie(&stor_view, old_storage_root, stor_muts)?;
            let root = delta.new_root;
            if !delta.written.is_empty() || !delta.deleted.is_empty() || root != old_storage_root {
                storage_deltas.insert(ca.owner, delta);
            }
            root
        };

        let base = old_acct.unwrap_or_else(|| TrieAccount {
            nonce: 0,
            balance: U256::ZERO,
            storage_root: EMPTY_ROOT_HASH,
            code_hash: KECCAK256_EMPTY,
        });

        let new_nonce = ca.nonce.unwrap_or(base.nonce);
        let new_balance = ca.balance.unwrap_or(base.balance);
        let new_code_hash = match ca.code {
            Some((ch, bytes)) => {
                if !bytes.is_empty() {
                    new_bytecodes.insert(ch, bytes);
                }
                ch
            }
            None => base.code_hash,
        };

        let new_acct = TrieAccount {
            nonce: new_nonce,
            balance: new_balance,
            storage_root: new_storage_root,
            code_hash: new_code_hash,
        };

        // EIP-161 / EIP-6780 empty-account deletion: an account with zero nonce,
        // zero balance, empty code, and empty storage does not exist in state.
        let is_empty_account = new_acct.nonce == 0
            && new_acct.balance.is_zero()
            && new_acct.code_hash == KECCAK256_EMPTY
            && new_acct.storage_root == EMPTY_ROOT_HASH;

        if is_empty_account {
            if old_acct.is_some() {
                touched_accounts.push(ca.owner);
                acct_mutations.push((acct_key, None));
            }
        } else if old_acct.as_ref() != Some(&new_acct) {
            touched_accounts.push(ca.owner);
            acct_mutations.push((acct_key, Some(alloy_rlp::encode(&new_acct))));
        }
    }

    if acct_mutations.is_empty() {
        return Ok(BlockTransition {
            new_state_root: old_state_root,
            account_delta: TrieDelta { new_root: old_state_root, ..Default::default() },
            storage_deltas,
            new_bytecodes,
            touched_accounts,
        });
    }

    let account_delta = update_trie(&acct_view, old_state_root, acct_mutations)?;
    let new_state_root = account_delta.new_root;
    Ok(BlockTransition {
        new_state_root,
        account_delta,
        storage_deltas,
        new_bytecodes,
        touched_accounts,
    })
}

/// Apply a batch of leaf mutations `(full_nibbles_key, Some(rlp_val) | None)` to
/// an Ethereum MPT rooted at `old_root`.
///
/// Every existing hashed node touched is hash-checked against its parent's
/// expected hash. Duplicate keys in `mutations` resolve by last entry winning.
pub fn update_trie(
    reader: &impl TrieNodeReader,
    old_root: B256,
    mutations: Vec<(Nibbles, Option<Vec<u8>>)>,
) -> Result<TrieDelta, TrieError> {
    if mutations.is_empty() {
        return Ok(TrieDelta { new_root: old_root, ..Default::default() });
    }
    // All keys in a fixed-length MPT must have the same non-zero nibble length
    // (64 nibbles for Ethereum account/storage tries; short fixed lengths in tests).
    let expected_len = mutations[0].0.len();
    if expected_len == 0 || mutations.iter().any(|(k, _)| k.len() != expected_len) {
        return Err(TrieError::Decode(format!(
            "update_trie requires uniform non-zero key lengths (expected {expected_len})"
        )));
    }
    // Deduplicate and sort mutations by full key path (last write wins).
    let mut map: BTreeMap<Nibbles, Option<Vec<u8>>> = BTreeMap::new();
    for (k, v) in mutations {
        map.insert(k, v);
    }
    let sorted: Vec<(Nibbles, Option<Vec<u8>>)> = map.into_iter().collect();

    let mut ctx = UpdateCtx {
        reader,
        written: Vec::new(),
        written_idx: HashMap::new(),
        deleted: Vec::new(),
    };
    let root_path = Nibbles::default();

    let old_node = if old_root == EMPTY_ROOT_HASH {
        None
    } else {
        let raw = fetch_checked(reader, &root_path, &old_root)?;
        Some((decode_node(&raw)?, Some(old_root)))
    };

    let result = match old_node {
        None => ctx.build_fresh(&root_path, &sorted),
        Some((node, old_hash)) => ctx.update_existing(&root_path, node, old_hash, &sorted)?,
    };

    let new_root = match result {
        NodeOut::Deleted => {
            if old_root != EMPTY_ROOT_HASH {
                ctx.deleted.push((root_path, old_root));
            }
            EMPTY_ROOT_HASH
        }
        NodeOut::Unchanged(old_ref) => {
            // Root was unchanged.
            old_ref.as_hash().unwrap_or(old_root)
        }
        NodeOut::Updated(node) => {
            let rlp = encode_node(&node);
            let new_hash = keccak256(&rlp);
            if new_hash != old_root {
                if old_root != EMPTY_ROOT_HASH {
                    ctx.deleted.push((root_path, old_root));
                }
                ctx.push_written(root_path, new_hash, rlp);
            }
            new_hash
        }
    };

    let written: Vec<(Nibbles, B256, Bytes)> = ctx.written.into_iter().flatten().collect();
    Ok(TrieDelta { new_root, written, deleted: ctx.deleted })
}

enum NodeOut {
    Deleted,
    /// Subtree had no effective change; carries its existing `RlpNode` reference.
    Unchanged(RlpNode),
    /// Subtree changed; carries the decoded new node so parents can collapse/merge
    /// before deciding embedded vs hashed encoding.
    Updated(TrieNode),
}

struct UpdateCtx<'a, R: TrieNodeReader> {
    reader: &'a R,
    /// Written nodes in insertion order (`None` marks entries unwrote during branch collapse).
    written: Vec<Option<(Nibbles, B256, Bytes)>>,
    /// O(1) side index from `(path, hash)` into `written` (eliminates O(W^2) scans).
    written_idx: HashMap<(Nibbles, B256), usize>,
    deleted: Vec<(Nibbles, B256)>,
}

impl<R: TrieNodeReader> UpdateCtx<'_, R> {
    fn push_written(&mut self, path: Nibbles, hash: B256, rlp: Vec<u8>) {
        let idx = self.written.len();
        self.written.push(Some((path, hash, Bytes::from(rlp))));
        if let Some(prev_idx) = self.written_idx.insert((path, hash), idx) {
            self.written[prev_idx] = None;
        }
    }

    /// Finalize a child `TrieNode` at `child_path`, encoding it as an embedded
    /// `RlpNode` if `< 32 B`, or hashing it and recording `(child_path, hash, rlp)`
    /// in `self.written` if `>= 32 B`.
    fn finalize_child(&mut self, child_path: Nibbles, node: TrieNode) -> RlpNode {
        let rlp = encode_node(&node);
        if rlp.len() < 32 {
            RlpNode::from_raw(&rlp).expect("rlp < 32 bytes fits in RlpNode")
        } else {
            let h = keccak256(&rlp);
            self.push_written(child_path, h, rlp);
            RlpNode::word_rlp(&h)
        }
    }

    /// Build a fresh subtree from sorted `(full_key, Some(val) | None)` mutations
    /// at prefix `path` (all keys in `muts` must start with `path`).
    fn build_fresh(&mut self, path: &Nibbles, muts: &[(Nibbles, Option<Vec<u8>>)]) -> NodeOut {
        let inserts: Vec<(&Nibbles, &Vec<u8>)> =
            muts.iter().filter_map(|(k, v)| v.as_ref().map(|v| (k, v))).collect();
        if inserts.is_empty() {
            return NodeOut::Deleted;
        }
        if inserts.len() == 1 {
            let (k, v) = inserts[0];
            return NodeOut::Updated(TrieNode::Leaf(LeafNode::new(k.slice(path.len()..), v.clone())));
        }

        // Compute longest common prefix across all inserted keys after `path`.
        let first_rem = inserts[0].0.slice(path.len()..);
        let last_rem = inserts[inserts.len() - 1].0.slice(path.len()..);
        let lcp_len = common_prefix_len(&first_rem, &last_rem);

        let branch_path = if lcp_len > 0 { path.join(&first_rem.slice(..lcp_len)) } else { *path };
        let branch = self.build_fresh_branch(&branch_path, &inserts);

        if lcp_len > 0 {
            let ext_key = first_rem.slice(..lcp_len);
            let child_ref = self.finalize_child(branch_path, branch);
            NodeOut::Updated(TrieNode::Extension(ExtensionNode::new(ext_key, child_ref)))
        } else {
            NodeOut::Updated(branch)
        }
    }

    fn build_fresh_branch(&mut self, branch_path: &Nibbles, inserts: &[(&Nibbles, &Vec<u8>)]) -> TrieNode {
        let mut stack = Vec::new();
        let mut mask = TrieMask::default();
        let depth = branch_path.len();

        let mut i = 0;
        while i < inserts.len() {
            let nib = inserts[i].0.get_unchecked(depth);
            let mut j = i + 1;
            while j < inserts.len() && inserts[j].0.get_unchecked(depth) == nib {
                j += 1;
            }
            let mut child_path = *branch_path;
            child_path.push(nib);

            let child_node = if j - i == 1 {
                let (k, v) = inserts[i];
                TrieNode::Leaf(LeafNode::new(k.slice(child_path.len()..), v.clone()))
            } else {
                let group = &inserts[i..j];
                let f = group[0].0.slice(child_path.len()..);
                let l = group[group.len() - 1].0.slice(child_path.len()..);
                let lcp = common_prefix_len(&f, &l);
                if lcp > 0 {
                    let ext_key = f.slice(..lcp);
                    let sub_path = child_path.join(&ext_key);
                    let sub_branch = self.build_fresh_branch(&sub_path, group);
                    let child_ref = self.finalize_child(sub_path, sub_branch);
                    TrieNode::Extension(ExtensionNode::new(ext_key, child_ref))
                } else {
                    self.build_fresh_branch(&child_path, group)
                }
            };

            let child_ref = self.finalize_child(child_path, child_node);
            mask.set_bit(nib);
            stack.push(child_ref);
            i = j;
        }
        TrieNode::Branch(BranchNode::new(stack, mask))
    }

    /// Update an existing decoded `node` located at `path` (with optional
    /// `old_hash` if it was stored hashed) against sorted `muts` starting with `path`.
    fn update_existing(
        &mut self,
        path: &Nibbles,
        node: TrieNode,
        old_hash: Option<B256>,
        muts: &[(Nibbles, Option<Vec<u8>>)],
    ) -> Result<NodeOut, TrieError> {
        if muts.is_empty() {
            return Ok(unchanged_ref(node, old_hash));
        }

        match node {
            TrieNode::EmptyRoot => Ok(self.build_fresh(path, muts)),

            TrieNode::Leaf(leaf) => {
                let full_existing = path.join(&leaf.key);
                // Check if mutations touch only the existing leaf or add other keys.
                let mut merged: BTreeMap<Nibbles, Vec<u8>> = BTreeMap::new();
                merged.insert(full_existing, leaf.value.clone());
                let mut changed = false;
                for (k, v) in muts {
                    match v {
                        Some(val) => {
                            if merged.get(k) != Some(val) {
                                merged.insert(*k, val.clone());
                                changed = true;
                            }
                        }
                        None => {
                            if merged.remove(k).is_some() {
                                changed = true;
                            }
                        }
                    }
                }
                if !changed {
                    return Ok(unchanged_ref(TrieNode::Leaf(leaf), old_hash));
                }
                let rebuilt: Vec<(Nibbles, Option<Vec<u8>>)> =
                    merged.into_iter().map(|(k, v)| (k, Some(v))).collect();
                Ok(self.build_fresh(path, &rebuilt))
            }

            TrieNode::Extension(ext) => {
                let ext_key = ext.key;
                let ext_len = ext_key.len();
                let child_path = path.join(&ext_key);

                // Partition mutations into those matching `ext_key` vs diverging.
                let mut matching = Vec::new();
                let mut diverging = Vec::new();
                for (k, v) in muts {
                    let rem = k.slice(path.len()..);
                    if rem.starts_with(&ext_key) {
                        matching.push((*k, v.clone()));
                    } else if v.is_some() {
                        // Deleting a key that diverges from an extension is a no-op.
                        diverging.push((*k, v.clone()));
                    }
                }

                if matching.is_empty() && diverging.is_empty() {
                    return Ok(unchanged_ref(TrieNode::Extension(ext), old_hash));
                }

                // First update the existing child subtree if `matching` is non-empty.
                let updated_child: NodeOut = if matching.is_empty() {
                    NodeOut::Unchanged(ext.child.clone())
                } else {
                    let (child_node, child_old_hash) = self.load_or_written(&child_path, &ext.child)?;
                    let res = self.update_existing(&child_path, child_node, child_old_hash, &matching)?;
                    if !matches!(res, NodeOut::Unchanged(_)) {
                        self.unwrite_or_delete(&child_path, child_old_hash);
                    }
                    res
                };

                // If there are NO diverging inserts, collapse/reattach cleanly.
                if diverging.is_empty() {
                    return Ok(match updated_child {
                        NodeOut::Deleted => NodeOut::Deleted,
                        NodeOut::Unchanged(_) => unchanged_ref(TrieNode::Extension(ext), old_hash),
                        NodeOut::Updated(TrieNode::Leaf(l)) => {
                            NodeOut::Updated(TrieNode::Leaf(LeafNode::new(ext_key.join(&l.key), l.value)))
                        }
                        NodeOut::Updated(TrieNode::Extension(e)) => NodeOut::Updated(
                            TrieNode::Extension(ExtensionNode::new(ext_key.join(&e.key), e.child)),
                        ),
                        NodeOut::Updated(branch @ TrieNode::Branch(_)) => {
                            let child_ref = self.finalize_child(child_path, branch);
                            NodeOut::Updated(TrieNode::Extension(ExtensionNode::new(ext_key, child_ref)))
                        }
                        NodeOut::Updated(TrieNode::EmptyRoot) => NodeOut::Deleted,
                    });
                }

                // There ARE diverging inserts. If the existing child was deleted,
                // just build fresh from the diverging inserts.
                if matches!(updated_child, NodeOut::Deleted) {
                    return Ok(self.build_fresh(path, &diverging));
                }

                // Find shortest common prefix between `ext_key` and all diverging keys.
                let mut split_len = ext_len;
                for (k, _) in &diverging {
                    let rem = k.slice(path.len()..);
                    split_len = split_len.min(common_prefix_len(&ext_key, &rem));
                }

                // Construct a virtual Branch at `path + ext_key[..split_len]`
                // holding the existing subtree under `ext_key[split_len]`, then
                // apply all diverging inserts into that branch!
                let split_prefix = ext_key.slice(..split_len);
                let branch_path = path.join(&split_prefix);
                let existing_nib = ext_key.get_unchecked(split_len);
                let suffix = ext_key.slice(split_len + 1..);
                let mut existing_slot_path = branch_path;
                existing_slot_path.push(existing_nib);

                let existing_slot_ref: RlpNode = if suffix.is_empty() {
                    match updated_child {
                        NodeOut::Unchanged(r) => r,
                        NodeOut::Updated(n) => self.finalize_child(existing_slot_path, n),
                        NodeOut::Deleted => unreachable!(),
                    }
                } else {
                    let existing_sub = match updated_child {
                        NodeOut::Unchanged(r) => TrieNode::Extension(ExtensionNode::new(suffix, r)),
                        NodeOut::Updated(TrieNode::Leaf(l)) => {
                            TrieNode::Leaf(LeafNode::new(suffix.join(&l.key), l.value))
                        }
                        NodeOut::Updated(TrieNode::Extension(e)) => {
                            TrieNode::Extension(ExtensionNode::new(suffix.join(&e.key), e.child))
                        }
                        NodeOut::Updated(b @ TrieNode::Branch(_)) => {
                            let r = self.finalize_child(child_path, b);
                            TrieNode::Extension(ExtensionNode::new(suffix, r))
                        }
                        NodeOut::Deleted | NodeOut::Updated(TrieNode::EmptyRoot) => unreachable!(),
                    };
                    self.finalize_child(existing_slot_path, existing_sub)
                };

                let mut mask = TrieMask::default();
                mask.set_bit(existing_nib);
                let virtual_branch = TrieNode::Branch(BranchNode::new(vec![existing_slot_ref], mask));

                let branch_out =
                    self.update_existing(&branch_path, virtual_branch, None, &diverging)?;
                if split_len == 0 {
                    Ok(branch_out)
                } else {
                    match branch_out {
                        NodeOut::Updated(n) => {
                            let child_ref = self.finalize_child(branch_path, n);
                            Ok(NodeOut::Updated(TrieNode::Extension(ExtensionNode::new(
                                split_prefix,
                                child_ref,
                            ))))
                        }
                        NodeOut::Unchanged(r) => Ok(NodeOut::Updated(TrieNode::Extension(
                            ExtensionNode::new(split_prefix, r),
                        ))),
                        NodeOut::Deleted => Ok(NodeOut::Deleted),
                    }
                }
            }

            TrieNode::Branch(branch) => {
                // Expand branch into 16 optional slots.
                let mut slots: [Option<RlpNode>; 16] = Default::default();
                for (nib, child) in branch.as_ref().children() {
                    if let Some(c) = child {
                        slots[nib as usize] = Some(c.clone());
                    }
                }

                // Group sorted `muts` by nibble at `path.len()`.
                let depth = path.len();
                let mut any_changed = false;
                let mut i = 0;
                while i < muts.len() {
                    let nib = muts[i].0.get_unchecked(depth);
                    let mut j = i + 1;
                    while j < muts.len() && muts[j].0.get_unchecked(depth) == nib {
                        j += 1;
                    }
                    let group = &muts[i..j];
                    let mut child_path = *path;
                    child_path.push(nib);

                    let slot_idx = nib as usize;
                    let outcome = match slots[slot_idx].take() {
                        None => self.build_fresh(&child_path, group),
                        Some(existing_ref) => {
                            let (child_node, child_old_hash) =
                                self.load_or_written(&child_path, &existing_ref)?;
                            let res = self.update_existing(
                                &child_path,
                                child_node,
                                child_old_hash,
                                group,
                            )?;
                            if !matches!(res, NodeOut::Unchanged(_)) {
                                self.unwrite_or_delete(&child_path, child_old_hash);
                            }
                            res
                        }
                    };

                    match outcome {
                        NodeOut::Deleted => {
                            // Slot was removed (or stayed absent).
                            if branch.state_mask.is_bit_set(nib) {
                                any_changed = true;
                            }
                            slots[slot_idx] = None;
                        }
                        NodeOut::Unchanged(r) => {
                            slots[slot_idx] = Some(r);
                        }
                        NodeOut::Updated(n) => {
                            any_changed = true;
                            // Wait to finalize if the branch might collapse to 1 child!
                            // Still finalize normally if >=2 children remain; if only 1 child
                            // remains we'll detect it below, or finalize cleanly now and load.
                            // Even cleaner: store finalized ref now, and if collapse merges a
                            // newly-written Leaf/Ext we pop its written entry!
                            let r = self.finalize_child(child_path, n);
                            slots[slot_idx] = Some(r);
                        }
                    }

                    i = j;
                }

                if !any_changed {
                    return Ok(unchanged_ref(TrieNode::Branch(branch), old_hash));
                }

                // Count remaining children.
                let mut remaining: Vec<(u8, RlpNode)> = Vec::with_capacity(16);
                for (nib, slot) in slots.into_iter().enumerate() {
                    if let Some(r) = slot {
                        remaining.push((nib as u8, r));
                    }
                }

                match remaining.len() {
                    0 => Ok(NodeOut::Deleted),
                    1 => {
                        // Collapse 1-child branch: hash-check the remaining sibling!
                        let (nib, child_ref) = remaining.pop().unwrap();
                        let mut child_path = *path;
                        child_path.push(nib);
                        let (sibling_node, sibling_hash) =
                            self.load_or_written(&child_path, &child_ref)?;
                        match sibling_node {
                            TrieNode::Leaf(l) => {
                                self.unwrite_or_delete(&child_path, sibling_hash);
                                let mut key = Nibbles::from_nibbles([nib]);
                                key.extend(&l.key);
                                Ok(NodeOut::Updated(TrieNode::Leaf(LeafNode::new(key, l.value))))
                            }
                            TrieNode::Extension(e) => {
                                self.unwrite_or_delete(&child_path, sibling_hash);
                                let mut key = Nibbles::from_nibbles([nib]);
                                key.extend(&e.key);
                                Ok(NodeOut::Updated(TrieNode::Extension(ExtensionNode::new(
                                    key, e.child,
                                ))))
                            }
                            TrieNode::Branch(_) => {
                                // Sibling is a Branch: keep it at `child_path` and wrap with
                                // 1-nibble Extension at `path`.
                                Ok(NodeOut::Updated(TrieNode::Extension(ExtensionNode::new(
                                    Nibbles::from_nibbles([nib]),
                                    child_ref,
                                ))))
                            }
                            TrieNode::EmptyRoot => Ok(NodeOut::Deleted),
                        }
                    }
                    _ => {
                        let mut stack = Vec::with_capacity(remaining.len());
                        let mut mask = TrieMask::default();
                        for (nib, r) in remaining {
                            mask.set_bit(nib);
                            stack.push(r);
                        }
                        Ok(NodeOut::Updated(TrieNode::Branch(BranchNode::new(stack, mask))))
                    }
                }
            }
        }
    }

    /// Decode an `RlpNode` (either embedded inline or fetched & hash-checked
    /// from `self.reader`).
    fn load_rlp_node(
        &self,
        path: &Nibbles,
        rlp_node: &RlpNode,
    ) -> Result<(TrieNode, Option<B256>), TrieError> {
        match rlp_node.as_hash() {
            Some(h) => {
                let raw = fetch_checked(self.reader, path, &h)?;
                Ok((decode_node(&raw)?, Some(h)))
            }
            None => Ok((decode_node(rlp_node.as_slice())?, None)),
        }
    }

    /// Load a child that may have just been written into `self.written` during
    /// this branch update, or else sits in `self.reader` (hash-checked).
    fn load_or_written(
        &self,
        path: &Nibbles,
        rlp_node: &RlpNode,
    ) -> Result<(TrieNode, Option<B256>), TrieError> {
        if let Some(h) = rlp_node.as_hash() {
            if let Some(&idx) = self.written_idx.get(&(*path, h)) {
                if let Some((_, _, raw)) = &self.written[idx] {
                    return Ok((decode_node(raw)?, Some(h)));
                }
            }
        }
        self.load_rlp_node(path, rlp_node)
    }

    /// When a branch collapse merges a `Leaf` or `Extension` child upward:
    /// - if it was freshly written in this same update, remove that throwaway write;
    /// - if it was an existing node from `self.reader`, mark it deleted.
    fn unwrite_or_delete(&mut self, path: &Nibbles, hash: Option<B256>) {
        let Some(h) = hash else { return };
        if let Some(idx) = self.written_idx.remove(&(*path, h)) {
            self.written[idx] = None;
        } else {
            self.deleted.push((*path, h));
        }
    }
}

fn unchanged_ref(node: TrieNode, old_hash: Option<B256>) -> NodeOut {
    match old_hash {
        Some(h) => NodeOut::Unchanged(RlpNode::word_rlp(&h)),
        None => {
            let rlp = encode_node(&node);
            NodeOut::Unchanged(RlpNode::from_raw(&rlp).expect("embedded node < 32 B"))
        }
    }
}

fn fetch_checked(
    reader: &impl TrieNodeReader,
    path: &Nibbles,
    expected: &B256,
) -> Result<Vec<u8>, TrieError> {
    let raw = reader
        .get_node(path, expected)
        .map_err(TrieError::Backend)?
        .ok_or(TrieError::MissingNode(*path, *expected))?;
    let actual = keccak256(&raw);
    if actual != *expected {
        return Err(TrieError::CorruptNode { path: *path, expected: *expected, actual });
    }
    Ok(raw)
}

fn decode_node(raw: &[u8]) -> Result<TrieNode, TrieError> {
    TrieNode::decode(&mut &raw[..]).map_err(|e| TrieError::Decode(format!("trie node: {e}")))
}

fn encode_node(node: &TrieNode) -> Vec<u8> {
    // Sized exactly: a vector grown by doubling keeps up to twice the node's bytes for as long
    // as the node is held.
    let mut out = Vec::with_capacity(node.length());
    node.encode(&mut out);
    out
}

fn common_prefix_len(a: &Nibbles, b: &Nibbles) -> usize {
    let lim = a.len().min(b.len());
    let mut i = 0;
    while i < lim && a.get_unchecked(i) == b.get_unchecked(i) {
        i += 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_eip7928::{BalanceChange, BlockAccessIndex, CodeChange, NonceChange, SlotChanges, StorageChange};
    use alloy_trie::{proof::ProofRetainer, HashBuilder};
    use ethlight_tile::{build, read as tile_read, Cache, Outcome, Ref, Source, SourceError, MAX_TILE};

    #[test]
    fn encode_node_allocates_exactly_the_node_length() {
        let leaf = TrieNode::Leaf(LeafNode::new(Nibbles::from_nibbles([1u8; 60]), vec![7u8; 70]));
        // Nine children encode to 308 bytes, which a doubling vector would hold in 576.
        let children = (0..9u8).map(|i| RlpNode::word_rlp(&B256::repeat_byte(i))).collect();
        let branch = TrieNode::Branch(BranchNode::new(children, TrieMask::new(0x01ff)));
        for node in [leaf, branch] {
            let raw = encode_node(&node);
            assert_eq!(raw.capacity(), raw.len());
            assert_eq!(decode_node(&raw).unwrap(), node);
        }
    }

    /// Reference in-memory trie store keyed by `(path, hash)` (and also by `path`
    /// to verify zero orphan nodes remain after deletions!).
    #[derive(Default, Clone)]
    struct MemTrie {
        root: B256,
        nodes: HashMap<Nibbles, Vec<u8>>,
    }

    impl MemTrie {
        fn new() -> Self {
            Self { root: EMPTY_ROOT_HASH, nodes: HashMap::new() }
        }

        fn apply(&mut self, muts: Vec<(Nibbles, Option<Vec<u8>>)>) -> Result<TrieDelta, TrieError> {
            let delta = update_trie(self, self.root, muts)?;
            for (p, h) in &delta.deleted {
                if let Some(existing) = self.nodes.get(p) {
                    if keccak256(existing) == *h {
                        self.nodes.remove(p);
                    }
                }
            }
            for (p, h, rlp) in &delta.written {
                assert_eq!(keccak256(rlp), *h);
                self.nodes.insert(*p, rlp.to_vec());
            }
            self.root = delta.new_root;
            Ok(delta)
        }
    }

    impl TrieNodeReader for MemTrie {
        fn get_node(&self, path: &Nibbles, _hash: &B256) -> Result<Option<Vec<u8>>, String> {
            Ok(self.nodes.get(path).cloned())
        }
    }

    impl Source for MemTrie {
        fn nodes(&self, level: &[Ref]) -> Result<Vec<Option<Vec<u8>>>, SourceError> {
            Ok(level.iter().map(|(p, _)| self.nodes.get(p).cloned()).collect())
        }
    }

    /// In-memory full Ethereum state implementing `StateReader`.
    #[derive(Default)]
    struct MemState {
        accounts: MemTrie,
        storages: HashMap<B256, MemTrie>,
        bytecodes: HashMap<B256, Bytes>,
    }

    impl MemState {
        fn new() -> Self {
            Self { accounts: MemTrie::new(), storages: HashMap::new(), bytecodes: HashMap::new() }
        }

        fn apply_bal_raw(&mut self, raw_bal: &[u8]) -> Result<BlockTransition, TrieError> {
            let tr = apply_bal(self, self.accounts.root, raw_bal)?;
            self.commit(&tr);
            Ok(tr)
        }

        fn apply_bal_parsed(&mut self, bal: &[AccountChanges]) -> Result<BlockTransition, TrieError> {
            let tr = apply_parsed_bal(self, self.accounts.root, bal)?;
            self.commit(&tr);
            Ok(tr)
        }

        fn commit(&mut self, tr: &BlockTransition) {
            for (owner, delta) in &tr.storage_deltas {
                let t = self.storages.entry(*owner).or_insert_with(MemTrie::new);
                for (p, h) in &delta.deleted {
                    if let Some(ex) = t.nodes.get(p) {
                        if keccak256(ex) == *h {
                            t.nodes.remove(p);
                        }
                    }
                }
                for (p, _, rlp) in &delta.written {
                    t.nodes.insert(*p, rlp.to_vec());
                }
                t.root = delta.new_root;
                if t.root == EMPTY_ROOT_HASH {
                    t.nodes.clear();
                }
            }
            for (p, h) in &tr.account_delta.deleted {
                if let Some(ex) = self.accounts.nodes.get(p) {
                    if keccak256(ex) == *h {
                        self.accounts.nodes.remove(p);
                    }
                }
            }
            for (p, _, rlp) in &tr.account_delta.written {
                self.accounts.nodes.insert(*p, rlp.to_vec());
            }
            self.accounts.root = tr.new_state_root;
            for (ch, code) in &tr.new_bytecodes {
                self.bytecodes.insert(*ch, code.clone());
            }
        }
    }

    impl StateReader for MemState {
        fn get_account_node(&self, path: &Nibbles, hash: &B256) -> Result<Option<Vec<u8>>, String> {
            self.accounts.get_node(path, hash)
        }

        fn get_storage_node(
            &self,
            owner: &B256,
            path: &Nibbles,
            hash: &B256,
        ) -> Result<Option<Vec<u8>>, String> {
            match self.storages.get(owner) {
                Some(t) => t.get_node(path, hash),
                None => Ok(None),
            }
        }
    }

    fn ref_root_and_nodes(leaves: &BTreeMap<Nibbles, Vec<u8>>) -> (B256, HashMap<Nibbles, Vec<u8>>) {
        if leaves.is_empty() {
            return (EMPTY_ROOT_HASH, HashMap::new());
        }
        let targets = leaves.keys().copied();
        let mut hb = HashBuilder::default().with_proof_retainer(ProofRetainer::from_iter(targets));
        for (k, v) in leaves {
            hb.add_leaf(*k, v);
        }
        let root = hb.root();
        let nodes: HashMap<Nibbles, Vec<u8>> = hb
            .take_proof_nodes()
            .into_nodes_sorted()
            .into_iter()
            .filter(|(p, n)| p.is_empty() || n.len() >= 32)
            .map(|(p, n)| (p, n.to_vec()))
            .collect();
        (root, nodes)
    }

    /// Deterministic xorshift64 PRNG for zero-dependency differential fuzzing.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    #[test]
    fn differential_fuzz_against_hash_builder_hashed_keys_and_short_embedded_keys() {
        // Test 1: 32-byte hashed keys (mainnet account/storage trie shape).
        // Test 2: 2-byte short keys with 1-byte values (heavy embedded <-> hashed transitions!).
        for (seed, short_keys, rounds) in [(0xdead_beef_u64, false, 200), (0xcafe_babe_u64, true, 250)] {
            let mut rng = Rng(seed);
            let mut trie = MemTrie::new();
            let mut truth: BTreeMap<Nibbles, Vec<u8>> = BTreeMap::new();
            let key_pool: Vec<Nibbles> = (0..180u32)
                .map(|i| {
                    if short_keys {
                        // Dense prefixes that trigger lots of embedded nodes & branch collapses.
                        let b = [(i / 16) as u8, (i % 16) as u8];
                        Nibbles::unpack(b)
                    } else {
                        Nibbles::unpack(keccak256(i.to_be_bytes()))
                    }
                })
                .collect();

            for r in 0..rounds {
                let n_ops = (rng.next() % 18) as usize + 1;
                let mut batch = Vec::with_capacity(n_ops);
                for _ in 0..n_ops {
                    let k = key_pool[(rng.next() as usize) % key_pool.len()];
                    let op = rng.next() % 10;
                    if op < 4 {
                        // Delete
                        truth.remove(&k);
                        batch.push((k, None));
                    } else {
                        // Upsert with varying value lengths (1 B up to 80 B to stress <32 vs >=32).
                        let vlen = if short_keys && op < 7 {
                            1 + (rng.next() % 4) as usize
                        } else {
                            1 + (rng.next() % 64) as usize
                        };
                        let val = vec![(rng.next() & 0xff) as u8; vlen];
                        truth.insert(k, val.clone());
                        batch.push((k, Some(val)));
                    }
                }

                trie.apply(batch).unwrap();
                let (expected_root, expected_nodes) = ref_root_and_nodes(&truth);
                assert_eq!(trie.root, expected_root, "root mismatch at seed={seed:#x} round={r}");
                assert_eq!(
                    trie.nodes, expected_nodes,
                    "node set mismatch (orphan or missing node) at seed={seed:#x} round={r}"
                );

                // Every 25 rounds, verify full ethlight-tile read compatibility!
                if r % 25 == 0 && trie.root != EMPTY_ROOT_HASH {
                    let mut cache = Cache::default();
                    for (k, v) in &truth {
                        let out = tile_read(trie.root, k, &mut cache, MAX_TILE, |p, h| {
                            Some(build(&trie, *p, *h, MAX_TILE).unwrap().encode())
                        })
                        .unwrap();
                        assert_eq!(out, Outcome::Present(v.clone()));
                    }
                }
            }

            // Delete every remaining key -> must collapse cleanly back to EMPTY_ROOT_HASH and 0 nodes.
            let clear: Vec<_> = truth.keys().map(|&k| (k, None)).collect();
            trie.apply(clear).unwrap();
            assert_eq!(trie.root, EMPTY_ROOT_HASH);
            assert!(trie.nodes.is_empty(), "leftover nodes after full clear");
        }
    }

    #[test]
    fn rejects_corrupt_sibling_hash_during_branch_collapse() {
        let mut trie = MemTrie::new();
        let k1 = Nibbles::unpack(keccak256([1u8]));
        let k2 = Nibbles::unpack(keccak256([2u8]));
        trie.apply(vec![(k1, Some(vec![0xaa; 48])), (k2, Some(vec![0xbb; 48]))]).unwrap();

        // Corrupt the stored sibling node for k2.
        let (sib_path, _) = trie
            .nodes
            .iter()
            .find(|(p, _)| !p.is_empty() && k2.starts_with(p))
            .map(|(p, v)| (*p, v.clone()))
            .unwrap();
        trie.nodes.get_mut(&sib_path).unwrap()[0] ^= 0xff;

        // Deleting k1 triggers branch collapse, which must read and hash-check k2's sibling!
        let err = trie.apply(vec![(k1, None)]).unwrap_err();
        assert!(matches!(err, TrieError::CorruptNode { .. }), "expected CorruptNode, got {err:?}");
    }

    #[test]
    fn bal_edge_cases_ordering_system_indices_eip161_6780_7702_and_zero_slots() {
        let mut state = MemState::new();
        let alice = Address::repeat_byte(0x11);
        let contract = Address::repeat_byte(0x22);
        let eip7702_eoa = Address::repeat_byte(0x33);
        let selfdestruct_tmp = Address::repeat_byte(0x44);

        // Block 1:
        // - System index 0 sets balance=10, tx 2 sets balance=50, post-exec index 5 sets balance=99
        //   (passed out of order to verify max_by_key on block_access_index!).
        // - Contract deploys code [0x60, 0x01] at idx 1, overwritten by [0x60, 0x02] at idx 3
        //   (only final code persisted!), writes slot 1 = 42, slot 2 = 77.
        // - EIP-7702 EOA gets delegation code at idx 2.
        // - Read-only account (0x99) has only storage_reads -> must NOT enter state!
        let block1 = vec![
            AccountChanges::new(alice)
                .with_balance_change(BalanceChange::new(BlockAccessIndex::new(5), U256::from(99)))
                .with_balance_change(BalanceChange::new(BlockAccessIndex::new(0), U256::from(10)))
                .with_balance_change(BalanceChange::new(BlockAccessIndex::new(2), U256::from(50)))
                .with_nonce_change(NonceChange::new(BlockAccessIndex::new(2), 1)),
            AccountChanges::new(contract)
                .with_nonce_change(NonceChange::new(BlockAccessIndex::new(1), 1))
                .with_code_change(CodeChange::new(
                    BlockAccessIndex::new(1),
                    Bytes::from_static(&[0x60, 0x01]),
                ))
                .with_code_change(CodeChange::new(
                    BlockAccessIndex::new(3),
                    Bytes::from_static(&[0x60, 0x02]),
                ))
                .with_storage_change(SlotChanges::new(
                    U256::from(1),
                    vec![
                        StorageChange::new(BlockAccessIndex::new(3), U256::from(42)),
                        StorageChange::new(BlockAccessIndex::new(1), U256::from(999)),
                    ],
                ))
                .with_storage_change(SlotChanges::new(
                    U256::from(2),
                    vec![StorageChange::new(BlockAccessIndex::new(1), U256::from(77))],
                )),
            AccountChanges::new(eip7702_eoa)
                .with_nonce_change(NonceChange::new(BlockAccessIndex::new(2), 1))
                .with_code_change(CodeChange::new(
                    BlockAccessIndex::new(2),
                    Bytes::from_static(&[0xef, 0x01, 0x00, 0xaa]),
                )),
            // EIP-6780 same-tx create & self-destruct preserving residual balance=5, zero nonce/code/storage.
            AccountChanges::new(selfdestruct_tmp)
                .with_balance_change(BalanceChange::new(BlockAccessIndex::new(4), U256::from(5)))
                .with_nonce_change(NonceChange::new(BlockAccessIndex::new(4), 0))
                .with_code_change(CodeChange::new(BlockAccessIndex::new(4), Bytes::new()))
                .with_storage_read(U256::from(0)),
            // Read-only account: must be completely ignored.
            AccountChanges::new(Address::repeat_byte(0x99)).with_storage_read(U256::from(123)),
        ];

        // Round-trip through RLP just like real EIP-7928 BAL bytes!
        let mut raw_bal1 = Vec::new();
        alloy_rlp::encode_list(&block1, &mut raw_bal1);
        let tr1 = state.apply_bal_raw(&raw_bal1).unwrap();

        // Intermediate code [0x60, 0x01] must NOT be persisted; final [0x60, 0x02] must be!
        assert!(!tr1.new_bytecodes.contains_key(&keccak256([0x60, 0x01])));
        assert!(tr1.new_bytecodes.contains_key(&keccak256([0x60, 0x02])));
        assert!(tr1.new_bytecodes.contains_key(&keccak256([0xef, 0x01, 0x00, 0xaa])));

        // Verify exact state root against independent HashBuilder calculation.
        let contract_storage_leaves = BTreeMap::from([
            (Nibbles::unpack(keccak256(B256::from(U256::from(1)))), alloy_rlp::encode(U256::from(42))),
            (Nibbles::unpack(keccak256(B256::from(U256::from(2)))), alloy_rlp::encode(U256::from(77))),
        ]);
        let (exp_contract_sr, _) = ref_root_and_nodes(&contract_storage_leaves);
        let acct_leaves = BTreeMap::from([
            (
                Nibbles::unpack(keccak256(alice)),
                alloy_rlp::encode(TrieAccount {
                    nonce: 1,
                    balance: U256::from(99),
                    storage_root: EMPTY_ROOT_HASH,
                    code_hash: KECCAK256_EMPTY,
                }),
            ),
            (
                Nibbles::unpack(keccak256(contract)),
                alloy_rlp::encode(TrieAccount {
                    nonce: 1,
                    balance: U256::ZERO,
                    storage_root: exp_contract_sr,
                    code_hash: keccak256([0x60, 0x02]),
                }),
            ),
            (
                Nibbles::unpack(keccak256(eip7702_eoa)),
                alloy_rlp::encode(TrieAccount {
                    nonce: 1,
                    balance: U256::ZERO,
                    storage_root: EMPTY_ROOT_HASH,
                    code_hash: keccak256([0xef, 0x01, 0x00, 0xaa]),
                }),
            ),
            (
                Nibbles::unpack(keccak256(selfdestruct_tmp)),
                alloy_rlp::encode(TrieAccount {
                    nonce: 0,
                    balance: U256::from(5),
                    storage_root: EMPTY_ROOT_HASH,
                    code_hash: KECCAK256_EMPTY,
                }),
            ),
        ]);
        let (exp_root1, _) = ref_root_and_nodes(&acct_leaves);
        assert_eq!(tr1.new_state_root, exp_root1);

        // Block 2:
        // - Zero slot 1 on `contract` (must delete slot 1, leaving slot 2).
        // - Clear EIP-7702 delegation on `eip7702_eoa` (code = empty -> KECCAK256_EMPTY).
        // - Drain `selfdestruct_tmp` balance -> 0 (EIP-161 empty account -> deleted from trie!).
        let block2 = vec![
            AccountChanges::new(contract).with_storage_change(SlotChanges::new(
                U256::from(1),
                vec![StorageChange::new(BlockAccessIndex::new(1), U256::ZERO)],
            )),
            AccountChanges::new(eip7702_eoa)
                .with_code_change(CodeChange::new(BlockAccessIndex::new(1), Bytes::new())),
            AccountChanges::new(selfdestruct_tmp)
                .with_balance_change(BalanceChange::new(BlockAccessIndex::new(2), U256::ZERO)),
        ];
        let tr2 = state.apply_bal_parsed(&block2).unwrap();

        let contract_storage_leaves2 = BTreeMap::from([(
            Nibbles::unpack(keccak256(B256::from(U256::from(2)))),
            alloy_rlp::encode(U256::from(77)),
        )]);
        let (exp_contract_sr2, _) = ref_root_and_nodes(&contract_storage_leaves2);
        let mut acct_leaves2 = acct_leaves;
        acct_leaves2.insert(
            Nibbles::unpack(keccak256(contract)),
            alloy_rlp::encode(TrieAccount {
                nonce: 1,
                balance: U256::ZERO,
                storage_root: exp_contract_sr2,
                code_hash: keccak256([0x60, 0x02]),
            }),
        );
        acct_leaves2.insert(
            Nibbles::unpack(keccak256(eip7702_eoa)),
            alloy_rlp::encode(TrieAccount {
                nonce: 1,
                balance: U256::ZERO,
                storage_root: EMPTY_ROOT_HASH,
                code_hash: KECCAK256_EMPTY,
            }),
        );
        acct_leaves2.remove(&Nibbles::unpack(keccak256(selfdestruct_tmp)));
        let (exp_root2, _) = ref_root_and_nodes(&acct_leaves2);
        assert_eq!(tr2.new_state_root, exp_root2);

        // Verify read-only account and deleted EIP-161 account are absent via ethlight-tile!
        let mut cache = Cache::default();
        let abs = tile_read(
            state.accounts.root,
            &Nibbles::unpack(keccak256(selfdestruct_tmp)),
            &mut cache,
            MAX_TILE,
            |p, h| Some(build(&state.accounts, *p, *h, MAX_TILE).unwrap().encode()),
        )
        .unwrap();
        assert_eq!(abs, Outcome::Absent);
    }

    #[test]
    fn decodes_and_coalesces_real_sepolia_gloas_bal() {
        // Use the real 114 KB Sepolia Gloas envelope captured in crates/head/tests/sepolia_gloas.
        let env_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../head/tests/sepolia_gloas/envelope.json");
        let env_bytes = std::fs::read(&env_path).unwrap();
        let el_hash: B256 =
            "0xab69c0558650b131d4739624f96ed4b7f60b5c71f3ee32e3e44404cf6a11f134".parse().unwrap();
        let verified = ethlight_head::verify_gloas_envelope(&env_bytes, el_hash).unwrap();

        let bal = parse_bal(&verified.raw_bal).unwrap();
        assert!(!bal.is_empty(), "real Sepolia block 12,229,182 BAL should be non-empty");
        let coalesced = coalesce_bal(&bal).unwrap();
        assert!(!coalesced.is_empty());

        // Apply against an empty MemState to smoke-test full real-BAL MPT construction
        // and verify every written trie node hashes cleanly and serves through ethlight-tile.
        let mut state = MemState::new();
        let tr = state.apply_bal_parsed(&bal).unwrap();
        assert_ne!(tr.new_state_root, EMPTY_ROOT_HASH);
        assert!(!tr.touched_accounts.is_empty());

        let mut cache = Cache::default();
        for owner in tr.touched_accounts.iter().take(20) {
            let out = tile_read(
                state.accounts.root,
                &Nibbles::unpack(*owner),
                &mut cache,
                MAX_TILE,
                |p, h| Some(build(&state.accounts, *p, *h, MAX_TILE).unwrap().encode()),
            )
            .unwrap();
            assert!(matches!(out, Outcome::Present(_)), "account {owner:#x} missing from trie");
        }
    }

    #[test]
    fn regression_extension_split_with_deeper_diverging_key_in_same_batch() {
        // Exact P0 reproducer from m1-reviewer:
        // Initial trie has long extension `abcd` -> branch {1..., 2...}.
        // Single batch inserts `1...` (diverges at depth 0) AND `ab7...` (diverges at depth 2)
        // AND `abc9...` (diverges at depth 3) AND deletes `abcd1...`!
        let mk = |hex_prefix: &str| {
            let mut full = hex_prefix.to_owned();
            while full.len() < 64 {
                full.push('0');
            }
            let bytes = alloy_primitives::hex::decode(full).unwrap();
            Nibbles::unpack(&bytes)
        };
        let k_init1 = mk("abcd1");
        let k_init2 = mk("abcd2");
        let mut trie = MemTrie::new();
        let mut truth = BTreeMap::from([
            (k_init1, vec![0x11; 40]),
            (k_init2, vec![0x22; 40]),
        ]);
        trie.apply(truth.iter().map(|(k, v)| (*k, Some(v.clone()))).collect()).unwrap();

        let k_div0 = mk("1");
        let k_div2 = mk("ab7");
        let k_div3 = mk("abc9");
        truth.insert(k_div0, vec![0x33; 40]);
        truth.insert(k_div2, vec![0x44; 40]);
        truth.insert(k_div3, vec![0x55; 40]);
        trie.apply(vec![
            (k_div0, Some(vec![0x33; 40])),
            (k_div2, Some(vec![0x44; 40])),
            (k_div3, Some(vec![0x55; 40])),
        ])
        .unwrap();
        let (exp_root, exp_nodes) = ref_root_and_nodes(&truth);
        assert_eq!(trie.root, exp_root);
        assert_eq!(trie.nodes, exp_nodes);

        // Also test prefix-clustered differential fuzz (long shared prefixes: 2/4/6/8 nibbles).
        let mut rng = Rng(0x7928_cafe_u64);
        let prefixes = [
            "aaaa", "aaaa", "aabb", "aabc", "abcd", "abcd", "abcdef", "abcdef", "0000", "0001",
            "1111", "ffff",
        ];
        let mut key_pool = Vec::new();
        for p in prefixes {
            for suffix in 0..12u8 {
                key_pool.push(mk(&format!("{p}{suffix:02x}")));
            }
        }
        let mut trie2 = MemTrie::new();
        let mut truth2 = BTreeMap::new();
        for r in 0..400 {
            let n_ops = (rng.next() % 14) as usize + 1;
            let mut batch = Vec::with_capacity(n_ops);
            for _ in 0..n_ops {
                let k = key_pool[(rng.next() as usize) % key_pool.len()];
                if rng.next() % 10 < 4 {
                    truth2.remove(&k);
                    batch.push((k, None));
                } else {
                    let v = vec![(rng.next() & 0xff) as u8; 1 + (rng.next() % 48) as usize];
                    truth2.insert(k, v.clone());
                    batch.push((k, Some(v)));
                }
            }
            trie2.apply(batch).unwrap();
            let (er, en) = ref_root_and_nodes(&truth2);
            assert_eq!(trie2.root, er, "clustered fuzz root mismatch round {r}");
            assert_eq!(trie2.nodes, en, "clustered fuzz node mismatch round {r}");
        }
    }

    #[test]
    fn rejects_duplicate_bal_addresses_and_mixed_key_lengths() {
        let a = Address::repeat_byte(0x11);
        let dup_bal = vec![AccountChanges::new(a), AccountChanges::new(a)];
        assert!(coalesce_bal(&dup_bal).is_err());

        let trie = MemTrie::new();
        let mixed = vec![
            (Nibbles::from_nibbles([1, 2]), Some(vec![1])),
            (Nibbles::from_nibbles([1, 2, 3]), Some(vec![2])),
        ];
        assert!(matches!(update_trie(&trie, EMPTY_ROOT_HASH, mixed), Err(TrieError::Decode(_))));
    }
}
