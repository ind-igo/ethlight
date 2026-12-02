//! Sans-I/O EVM execution (`eth_call`, `eth_estimateGas`, `eth_createAccessList`)
//! over verified Merkle tiles using `evm2` and `alloy`.

use crate::store::{EvmError, FetchNeed, Step, VerifiedBlock, VerifiedStore};
use alloy_consensus::{
    transaction::{Recovered, TxEip4844Variant},
    Header, TxEip1559, TxEip2930, TxEip4844, TxEip7702, TxLegacy, TxType,
};
use alloy_eips::{eip2930::AccessList, eip7840::BlobParams};
use alloy_hardforks::{EthereumChainHardforks, EthereumHardforks};
use alloy_primitives::{keccak256, Address, Bytes, TxKind, B256, KECCAK256_EMPTY, U256};
use alloy_rpc_types_eth::{state::StateOverride, AccessListResult, TransactionRequest};
use alloy_trie::{Nibbles, TrieAccount, EMPTY_ROOT_HASH};
use ethlight_tile::{walk, Outcome};
use evm2::{
    bytecode::Bytecode,
    env::BlockEnv,
    ethereum::{ethereum_tx_registry, LazyTxEip7702, TxEnvelope},
    evm::{CacheDB, DatabaseRef, DbRef},
    interpreter::Word,
    precompile::PrecompileProvider,
    registry::HandlerError,
    AccountInfo, BaseEvmTypes, Evm, EvmFeatures, ExecutionConfig, Precompiles, SpecId, TxResult,
    Version,
};
use evm2_inspectors::access_list::AccessListInspector;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::fmt;

/// Default upper bound (`50M` gas) for `eth_call` when `req.gas` is omitted.
pub const DEFAULT_CALL_GAS_CAP: u64 = 50_000_000;

/// Output of a completed `eth_call` simulation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CallOutput {
    pub output: Bytes,
    pub gas_used: u64,
    pub reverted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revert_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub halt_reason: Option<String>,
}

/// Determine the active [`SpecId`] and [`BlobParams`] for `(chain_id, header)`.
pub fn spec_and_blob_params(chain_id: u64, header: &Header) -> (SpecId, Option<BlobParams>) {
    let ts = header.timestamp;
    let forks_opt = match chain_id {
        1 => Some(EthereumChainHardforks::mainnet()),
        11_155_111 => Some(EthereumChainHardforks::sepolia()),
        _ => None,
    };

    if let Some(forks) = forks_opt {
        if header.amsterdam_active() || forks.is_amsterdam_active_at_timestamp(ts) {
            return (SpecId::AMSTERDAM, Some(BlobParams::bpo2()));
        }
        if forks.is_bpo2_active_at_timestamp(ts) {
            return (SpecId::OSAKA, Some(BlobParams::bpo2()));
        }
        if forks.is_bpo1_active_at_timestamp(ts) {
            return (SpecId::OSAKA, Some(BlobParams::bpo1()));
        }
        if forks.is_osaka_active_at_timestamp(ts) {
            return (SpecId::OSAKA, Some(BlobParams::osaka()));
        }
        if forks.is_prague_active_at_timestamp(ts) {
            return (SpecId::PRAGUE, Some(BlobParams::prague()));
        }
        if forks.is_cancun_active_at_timestamp(ts) {
            return (SpecId::CANCUN, Some(BlobParams::cancun()));
        }
        if forks.is_shanghai_active_at_timestamp(ts) {
            return (SpecId::SHANGHAI, None);
        }
        return (SpecId::MERGE, None);
    }

    // Generic / custom chain detection from consensus header fields.
    if header.amsterdam_active() || header.slot_number.is_some() {
        (SpecId::AMSTERDAM, Some(BlobParams::bpo2()))
    } else if header.requests_hash.is_some() {
        (SpecId::OSAKA, Some(BlobParams::bpo2()))
    } else if header.excess_blob_gas.is_some() {
        (SpecId::CANCUN, Some(BlobParams::cancun()))
    } else if header.withdrawals_root.is_some() {
        (SpecId::SHANGHAI, None)
    } else {
        (SpecId::OSAKA, None)
    }
}

/// Compute the current block's `blob_basefee` (`>= 1` wei) from `header` and `blob_params`.
pub fn calc_header_blob_fee(header: &Header, blob_params: Option<BlobParams>) -> u128 {
    match (header.excess_blob_gas, blob_params) {
        (Some(excess), Some(params)) => params.calc_blob_fee(excess),
        _ => 1,
    }
}

/// Build [`BlockEnv`] from a verified consensus [`Header`].
pub fn build_block_env(
    header: &Header,
    blob_params: Option<BlobParams>,
    zero_basefee: bool,
) -> BlockEnv<BaseEvmTypes> {
    let mut env = BlockEnv::<BaseEvmTypes>::default();
    env.number = U256::from(header.number);
    env.beneficiary = header.beneficiary;
    env.timestamp = U256::from(header.timestamp);
    env.gas_limit = U256::from(header.gas_limit);
    env.basefee = if zero_basefee {
        U256::ZERO
    } else {
        U256::from(header.base_fee_per_gas.unwrap_or_default())
    };
    env.difficulty = header.difficulty;
    env.prevrandao = U256::from_be_bytes(header.mix_hash.0);
    env.blob_basefee = if zero_basefee {
        U256::ONE
    } else {
        U256::from(calc_header_blob_fee(header, blob_params))
    };
    env.slot_num = U256::from(header.slot_number.unwrap_or_default());
    env
}

/// Format a human-readable revert message from raw EVM revert bytes.
pub fn format_revert_message(output: &[u8]) -> String {
    match alloy_sol_types::decode_revert_reason(output) {
        Some(reason) => {
            let clean = reason.strip_prefix("revert: ").unwrap_or(&reason);
            format!("execution reverted: {clean}")
        }
        None => "execution reverted".into(),
    }
}

#[derive(Debug)]
enum DbLookupError {
    Missing,
    Decode(String),
}

impl fmt::Display for DbLookupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing => write!(f, "missing verified tile or bytecode"),
            Self::Decode(msg) => write!(f, "trie/RLP decode error: {msg}"),
        }
    }
}

impl std::error::Error for DbLookupError {}

/// Maximum distinct missing tiles/bytecodes collected speculatively in one EVM pass
/// before halting early to fetch them in parallel.
const MAX_SPECULATIVE_MISSES_PER_PASS: usize = 64;

/// Read-only `evm2` database view over [`VerifiedStore`] at one verified block.
///
/// Records missing tiles/bytecodes/headers encountered during execution and returns
/// speculative placeholder values (`None` / `Bytecode::new()` / `U256::ZERO`) up to
/// [`MAX_SPECULATIVE_MISSES_PER_PASS`] so multi-contract calls (e.g. `Multicall3`)
/// discover all parallel dependencies per round. Any pass with `!missing.is_empty()`
/// is unconditionally discarded and converted to `Step::Need(missing)`.
struct TileDbRef<'a> {
    store: &'a VerifiedStore,
    block: &'a VerifiedBlock,
    accounts: RefCell<HashMap<Address, Option<TrieAccount>>>,
    missing: RefCell<BTreeSet<FetchNeed>>,
}

impl<'a> TileDbRef<'a> {
    fn new(store: &'a VerifiedStore, block: &'a VerifiedBlock) -> Self {
        Self {
            store,
            block,
            accounts: RefCell::new(HashMap::new()),
            missing: RefCell::new(BTreeSet::new()),
        }
    }

    fn take_missing(&self) -> Vec<FetchNeed> {
        std::mem::take(&mut *self.missing.borrow_mut())
            .into_iter()
            .collect()
    }

    fn record_miss(&self, need: FetchNeed) -> Result<(), DbLookupError> {
        let mut m = self.missing.borrow_mut();
        m.insert(need);
        if m.len() >= MAX_SPECULATIVE_MISSES_PER_PASS {
            Err(DbLookupError::Missing)
        } else {
            Ok(())
        }
    }

    fn record_misses(&self, needs: impl IntoIterator<Item = FetchNeed>) -> Result<(), DbLookupError> {
        let mut m = self.missing.borrow_mut();
        m.extend(needs);
        if m.len() >= MAX_SPECULATIVE_MISSES_PER_PASS {
            Err(DbLookupError::Missing)
        } else {
            Ok(())
        }
    }

    fn resolve_trie_account(&self, address: &Address) -> Result<Option<TrieAccount>, DbLookupError> {
        if let Some(cached) = self.accounts.borrow().get(address) {
            return Ok(*cached);
        }
        let key = Nibbles::unpack(keccak256(address));
        match walk(self.block.header.state_root, &key, |h| self.store.get_node(h))
            .map_err(|e| DbLookupError::Decode(e.to_string()))?
        {
            Outcome::Present(rlp) => {
                let acct = alloy_rlp::decode_exact::<TrieAccount>(&rlp)
                    .map_err(|e| DbLookupError::Decode(e.to_string()))?;
                self.accounts.borrow_mut().insert(*address, Some(acct));
                Ok(Some(acct))
            }
            Outcome::Absent => {
                self.accounts.borrow_mut().insert(*address, None);
                Ok(None)
            }
            Outcome::Missing(at, hash) => {
                self.record_miss(FetchNeed::account_tile(&at, hash))?;
                Ok(None)
            }
        }
    }
}

impl DatabaseRef for TileDbRef<'_> {
    type Error = DbLookupError;

    fn is_fatal(_error: &Self::Error) -> bool {
        true
    }

    fn get_account(&self, address: &Address) -> Result<Option<AccountInfo>, Self::Error> {
        let Some(acct) = self.resolve_trie_account(address)? else {
            return Ok(None);
        };
        let code = if acct.code_hash == KECCAK256_EMPTY {
            Some(Bytecode::new())
        } else {
            match self.store.get_code(&acct.code_hash) {
                Some(bc) => Some(bc.clone()),
                None => {
                    self.record_miss(FetchNeed::Bytecode { code_hash: acct.code_hash })?;
                    Some(Bytecode::new())
                }
            }
        };
        Ok(Some(AccountInfo::new(acct.balance, acct.nonce, acct.code_hash, code)))
    }

    fn get_code_by_hash(&self, code_hash: &B256) -> Result<Bytecode, Self::Error> {
        if *code_hash == KECCAK256_EMPTY {
            return Ok(Bytecode::new());
        }
        match self.store.get_code(code_hash) {
            Some(bc) => Ok(bc.clone()),
            None => {
                self.record_miss(FetchNeed::Bytecode { code_hash: *code_hash })?;
                Ok(Bytecode::new())
            }
        }
    }

    fn get_storage(&self, address: &Address, key: &Word) -> Result<Word, Self::Error> {
        let Some(acct) = self.resolve_trie_account(address)? else {
            return Ok(U256::ZERO);
        };
        if acct.storage_root == EMPTY_ROOT_HASH {
            return Ok(U256::ZERO);
        }
        let owner = keccak256(address);
        let slot_key = Nibbles::unpack(keccak256(key.to_be_bytes::<32>()));
        match walk(acct.storage_root, &slot_key, |h| self.store.get_node(h))
            .map_err(|e| DbLookupError::Decode(e.to_string()))?
        {
            Outcome::Present(rlp) => alloy_rlp::decode_exact::<U256>(&rlp)
                .map_err(|e| DbLookupError::Decode(e.to_string())),
            Outcome::Absent => Ok(U256::ZERO),
            Outcome::Missing(at, hash) => {
                self.record_miss(FetchNeed::storage_tile(owner, &at, hash))?;
                Ok(U256::ZERO)
            }
        }
    }

    fn get_block_hash(&self, number: &Word) -> Result<B256, Self::Error> {
        let Ok(target) = u64::try_from(*number) else {
            return Ok(B256::ZERO);
        };
        match self.store.resolve_recent_block_hash(self.block.hash, target) {
            Ok(Step::Ready(hash)) => Ok(hash),
            Ok(Step::Need(needs)) => {
                self.record_misses(needs)?;
                Ok(B256::ZERO)
            }
            Err(EvmError::BlockOutOfRange { .. }) => Ok(B256::ZERO),
            Err(e) => Err(DbLookupError::Decode(e.to_string())),
        }
    }
}

fn check_prewarm_addr(
    store: &VerifiedStore,
    state_root: B256,
    needs: &mut BTreeSet<FetchNeed>,
    addr: Address,
    need_code: bool,
    skip_acct: bool,
) -> Result<(), EvmError> {
    if skip_acct {
        return Ok(());
    }
    match store.read_account(state_root, addr)? {
        Step::Ready(Some(acct)) => {
            if need_code
                && acct.code_hash != KECCAK256_EMPTY
                && store.get_code(&acct.code_hash).is_none()
            {
                needs.insert(FetchNeed::Bytecode { code_hash: acct.code_hash });
            }
        }
        Step::Ready(None) => {}
        Step::Need(n) => needs.extend(n),
    }
    Ok(())
}

/// Pre-scan `from`, `to`, `access_list`, and `overrides` to batch parallel tile/code fetches
/// in a single round before running the EVM.
fn collect_prewarm_needs(
    store: &VerifiedStore,
    state_root: B256,
    req: &TransactionRequest,
    overrides: Option<&StateOverride>,
) -> Result<Vec<FetchNeed>, EvmError> {
    let mut needs = BTreeSet::new();

    if let Some(from) = req.from {
        check_prewarm_addr(store, state_root, &mut needs, from, false, false)?;
    }
    if let Some(TxKind::Call(to)) = req.to {
        let code_overridden = overrides
            .and_then(|o| o.get(&to))
            .is_some_and(|ovr| ovr.code.is_some());
        check_prewarm_addr(store, state_root, &mut needs, to, !code_overridden, false)?;
    }
    if let Some(al) = &req.access_list {
        for item in &al.0 {
            let ovr = overrides.and_then(|o| o.get(&item.address));
            let state_wiped = ovr.is_some_and(|a| a.state.is_some());
            match store.read_account(state_root, item.address)? {
                Step::Ready(Some(acct)) => {
                    if !state_wiped && acct.storage_root != EMPTY_ROOT_HASH {
                        let owner = keccak256(item.address);
                        for slot_b256 in &item.storage_keys {
                            let overridden_slot = ovr
                                .and_then(|a| a.state_diff.as_ref())
                                .is_some_and(|m| m.contains_key(slot_b256));
                            if overridden_slot {
                                continue;
                            }
                            let slot_u256 = U256::from_be_bytes(slot_b256.0);
                            if let Step::Need(n) =
                                store.read_storage_under_root(owner, acct.storage_root, slot_u256)?
                            {
                                needs.extend(n);
                            }
                        }
                    }
                }
                Step::Ready(None) => {}
                Step::Need(n) => needs.extend(n),
            }
        }
    }
    if let Some(ovrs) = overrides {
        for (&addr, ovr) in ovrs {
            let full_acct_replaced =
                ovr.balance.is_some() && ovr.nonce.is_some() && ovr.code.is_some();
            check_prewarm_addr(
                store,
                state_root,
                &mut needs,
                addr,
                ovr.code.is_none(),
                full_acct_replaced,
            )?;
        }
    }

    Ok(needs.into_iter().collect())
}

/// Convert an Alloy [`TransactionRequest`] into a [`Recovered<TxEnvelope>`] plus a flag
/// indicating whether caller omitted gas prices (`zero_basefee == true`).
pub fn tx_request_to_recovered(
    req: &TransactionRequest,
    chain_id: u64,
    block_base_fee: u64,
    default_gas_limit: u64,
) -> Result<(Recovered<TxEnvelope>, bool), EvmError> {
    let input = req
        .input
        .clone()
        .try_into_unique_input()
        .map_err(|e| EvmError::InvalidParams(e.to_string()))?
        .unwrap_or_default();
    let caller = req.from.unwrap_or_default();
    let to = req.to.unwrap_or(TxKind::Create);
    let value = req.value.unwrap_or_default();
    let nonce = req.nonce.unwrap_or(0);
    let tx_chain_id = req.chain_id.unwrap_or(chain_id);
    let gas_limit = req.gas.unwrap_or(default_gas_limit);
    let access_list = req.access_list.clone().unwrap_or_default();

    if req.gas_price.is_some()
        && (req.max_fee_per_gas.is_some() || req.max_priority_fee_per_gas.is_some())
    {
        return Err(EvmError::InvalidParams(
            "cannot specify both `gasPrice` and EIP-1559 fee fields".into(),
        ));
    }

    let has_explicit_fee = req.gas_price.is_some()
        || req.max_fee_per_gas.is_some()
        || req.max_priority_fee_per_gas.is_some();

    if let (Some(max_fee), Some(prio)) = (req.max_fee_per_gas, req.max_priority_fee_per_gas) {
        if prio > max_fee {
            return Err(EvmError::InvalidParams(format!(
                "maxPriorityFeePerGas ({prio}) > maxFeePerGas ({max_fee})"
            )));
        }
    }

    let prio_fee = req.max_priority_fee_per_gas.unwrap_or(0);
    let max_fee = match (req.gas_price, req.max_fee_per_gas) {
        (Some(gp), _) => gp,
        (None, Some(mf)) => mf,
        (None, None) if has_explicit_fee => (block_base_fee as u128).saturating_add(prio_fee),
        (None, None) => 0,
    };
    let zero_basefee = max_fee == 0 && prio_fee == 0;

    let tx_type = match req.transaction_type {
        Some(t) => TxType::try_from(t)
            .map_err(|_| EvmError::InvalidParams(format!("unsupported transaction type {t}")))?,
        None => req.minimal_tx_type(),
    };

    let envelope = match tx_type {
        TxType::Legacy => TxEnvelope::Legacy(TxLegacy {
            chain_id: req.chain_id,
            nonce,
            gas_price: max_fee,
            gas_limit,
            to,
            value,
            input,
        }),
        TxType::Eip2930 => TxEnvelope::Eip2930(TxEip2930 {
            chain_id: tx_chain_id,
            nonce,
            gas_price: max_fee,
            gas_limit,
            to,
            value,
            access_list,
            input,
        }),
        TxType::Eip1559 => TxEnvelope::Eip1559(TxEip1559 {
            chain_id: tx_chain_id,
            nonce,
            gas_limit,
            max_fee_per_gas: max_fee,
            max_priority_fee_per_gas: prio_fee.min(max_fee),
            to,
            value,
            access_list,
            input,
        }),
        TxType::Eip4844 => {
            let TxKind::Call(target) = to else {
                return Err(EvmError::InvalidParams(
                    "EIP-4844 transaction cannot be contract creation".into(),
                ));
            };
            let blob_hashes = req.blob_versioned_hashes.clone().unwrap_or_default();
            TxEnvelope::Eip4844(TxEip4844Variant::TxEip4844(TxEip4844 {
                chain_id: tx_chain_id,
                nonce,
                gas_limit,
                max_fee_per_gas: max_fee,
                max_priority_fee_per_gas: prio_fee.min(max_fee),
                to: target,
                value,
                access_list,
                blob_versioned_hashes: blob_hashes,
                max_fee_per_blob_gas: req.max_fee_per_blob_gas.unwrap_or(0),
                input,
            }))
        }
        TxType::Eip7702 => {
            let TxKind::Call(target) = to else {
                return Err(EvmError::InvalidParams(
                    "EIP-7702 transaction cannot be contract creation".into(),
                ));
            };
            let auth_list = req.authorization_list.clone().unwrap_or_default();
            TxEnvelope::Eip7702(LazyTxEip7702::from(TxEip7702 {
                chain_id: tx_chain_id,
                nonce,
                gas_limit,
                max_fee_per_gas: max_fee,
                max_priority_fee_per_gas: prio_fee.min(max_fee),
                to: target,
                value,
                access_list,
                authorization_list: auth_list,
                input,
            }))
        }
    };

    Ok((Recovered::new_unchecked(envelope, caller), zero_basefee))
}

fn prepare_call_version(
    spec_id: SpecId,
    chain_id: u64,
    zero_blob_fee: bool,
    relax_gas_cap: bool,
) -> Version {
    let mut version = Version::new(spec_id);
    version.chain_id = chain_id;
    version.features.remove(
        EvmFeatures::NONCE_CHECK
            | EvmFeatures::EIP3607
            | EvmFeatures::BASE_FEE_CHECK
            | EvmFeatures::BLOCK_GAS_LIMIT_CHECK
            | EvmFeatures::FEE_CHARGE
            | EvmFeatures::BALANCE_CHECK
            | EvmFeatures::BALANCE_TOP_UP,
    );
    if zero_blob_fee {
        version.features.remove(EvmFeatures::BLOB_BASE_FEE_CHECK);
    }
    if relax_gas_cap {
        version.tx_gas_limit_cap = u64::MAX;
        version.tx_total_gas_cap = u64::MAX;
    }
    version
}

fn apply_state_overrides<'a>(
    overrides: &StateOverride,
    tile_db: &TileDbRef<'a>,
    db: &mut CacheDB<DbRef<&'a TileDbRef<'a>>>,
    precompile_moves: &mut Vec<(Address, Address)>,
) -> Result<(), EvmError> {
    for (&address, ovr) in overrides {
        if ovr.state.is_some() && ovr.state_diff.is_some() {
            return Err(EvmError::InvalidParams(format!(
                "account {address:#x} cannot specify both `state` and `stateDiff`"
            )));
        }
        if let Some(dest) = ovr.move_precompile_to {
            precompile_moves.push((address, dest));
        }

        let need_base = !(ovr.balance.is_some() && ovr.nonce.is_some() && ovr.code.is_some());
        let mut acct = if need_base {
            match tile_db.resolve_trie_account(&address) {
                Ok(Some(ta)) => {
                    let code = if ovr.code.is_some() || ta.code_hash == KECCAK256_EMPTY {
                        Some(Bytecode::new())
                    } else {
                        match tile_db.store.get_code(&ta.code_hash) {
                            Some(bc) => Some(bc.clone()),
                            None => {
                                let _ = tile_db
                                    .record_miss(FetchNeed::Bytecode { code_hash: ta.code_hash });
                                Some(Bytecode::new())
                            }
                        }
                    };
                    AccountInfo::new(ta.balance, ta.nonce, ta.code_hash, code)
                }
                Ok(None) | Err(DbLookupError::Missing) => AccountInfo::default(),
                Err(DbLookupError::Decode(msg)) => return Err(EvmError::TrieDecode(msg)),
            }
        } else {
            AccountInfo::default()
        };

        if let Some(nonce) = ovr.nonce {
            acct.nonce = nonce;
        }
        if let Some(balance) = ovr.balance {
            acct.balance = balance;
        }
        if let Some(code) = &ovr.code {
            let bc = Bytecode::new_raw_checked(code.clone())
                .map_err(|e| EvmError::InvalidParams(format!("invalid override bytecode: {e}")))?;
            acct.set_code(bc);
        }

        db.insert_account_info(&address, acct);

        if let Some(state) = &ovr.state {
            db.cache.storage.entry(address).or_default().wipe();
            for (slot, val) in state {
                db.insert_account_storage(
                    &address,
                    &U256::from_be_bytes(slot.0),
                    &U256::from_be_bytes(val.0),
                );
            }
        } else if let Some(state_diff) = &ovr.state_diff {
            for (slot, val) in state_diff {
                db.insert_account_storage(
                    &address,
                    &U256::from_be_bytes(slot.0),
                    &U256::from_be_bytes(val.0),
                );
            }
        }
    }
    Ok(())
}

fn map_handler_error(err: HandlerError, tile_db: &TileDbRef<'_>) -> Result<Step<TxResult>, EvmError> {
    let missing = tile_db.take_missing();
    if !missing.is_empty() {
        return Ok(Step::Need(missing));
    }
    match err {
        HandlerError::Database(db_err) => {
            if let Some(DbLookupError::Decode(msg)) = db_err.downcast_ref::<DbLookupError>() {
                Err(EvmError::TrieDecode(msg.clone()))
            } else {
                Err(EvmError::TrieDecode(db_err.to_string()))
            }
        }
        other => Err(EvmError::InvalidParams(other.to_string())),
    }
}

fn run_single_evm_pass(
    store: &VerifiedStore,
    block: &VerifiedBlock,
    chain_id: u64,
    req: &TransactionRequest,
    overrides: Option<&StateOverride>,
    relax_gas_cap: bool,
    default_gas_limit: u64,
    inspector: Option<&mut AccessListInspector>,
) -> Result<Step<TxResult>, EvmError> {
    let prewarm = collect_prewarm_needs(store, block.header.state_root, req, overrides)?;
    if !prewarm.is_empty() {
        return Ok(Step::Need(prewarm));
    }

    let (spec_id, blob_params) = spec_and_blob_params(chain_id, &block.header);
    let base_fee = block.header.base_fee_per_gas.unwrap_or_default();
    let (recovered_tx, zero_basefee) =
        tx_request_to_recovered(req, chain_id, base_fee, default_gas_limit)?;
    let zero_blob_fee = req.max_fee_per_blob_gas.unwrap_or(0) == 0;

    let version = prepare_call_version(spec_id, chain_id, zero_blob_fee, relax_gas_cap);
    let block_env = build_block_env(&block.header, blob_params, zero_basefee);
    let exec_cfg = ExecutionConfig::<BaseEvmTypes>::for_spec_and_version(spec_id, version);

    let tile_db = TileDbRef::new(store, block);
    let mut cache_db = CacheDB::new(DbRef::new(&tile_db));
    let mut precompile_moves = Vec::new();
    if let Some(ovrs) = overrides {
        if let Err(e) = apply_state_overrides(ovrs, &tile_db, &mut cache_db, &mut precompile_moves)
        {
            let missing = tile_db.take_missing();
            if !missing.is_empty() {
                return Ok(Step::Need(missing));
            }
            return Err(e);
        }
        let missing = tile_db.take_missing();
        if !missing.is_empty() {
            return Ok(Step::Need(missing));
        }
    }

    let mut precompiles = Precompiles::base(spec_id);
    if !precompile_moves.is_empty() {
        precompiles
            .move_precompiles(&precompile_moves)
            .map_err(|e| EvmError::InvalidParams(format!("movePrecompileTo failed: {e}")))?;
    }

    let mut evm = Evm::<BaseEvmTypes>::new_with_execution_config(
        exec_cfg,
        spec_id,
        block_env,
        ethereum_tx_registry(spec_id),
        &mut cache_db,
        precompiles,
    );

    let res = match inspector {
        Some(insp) => evm
            .transact_with_inspector(&recovered_tx, insp)
            .map(|ex| ex.discard()),
        None => evm.call_tx(&recovered_tx),
    };

    match res {
        Ok(tx_res) => {
            let missing = tile_db.take_missing();
            if !missing.is_empty() {
                // Any pass that recorded speculative misses MUST discard `tx_res` and fetch first.
                return Ok(Step::Need(missing));
            }
            Ok(Step::Ready(tx_res))
        }
        Err(err) => map_handler_error(err, &tile_db),
    }
}

/// Execute one sans-I/O step of `eth_call`.
///
/// Note: returns [`CallOutput`] for both successful calls and reverts/halts so callers
/// (both JSON-RPC `code: 3` and browser UIs) can inspect `reverted`, `output`, and `gas_used`.
pub fn call_step(
    store: &VerifiedStore,
    chain_id: u64,
    block_hash: B256,
    req: &TransactionRequest,
    overrides: Option<&StateOverride>,
) -> Result<Step<CallOutput>, EvmError> {
    let Some(block) = store.get_header(&block_hash) else {
        return Ok(Step::Need(vec![FetchNeed::Header { block_hash }]));
    };
    let tx_res = match run_single_evm_pass(
        store,
        block,
        chain_id,
        req,
        overrides,
        true,
        DEFAULT_CALL_GAS_CAP,
        None,
    )? {
        Step::Ready(r) => r,
        Step::Need(needs) => return Ok(Step::Need(needs)),
    };

    let gas_used = tx_res.tx_gas_used();
    if tx_res.is_success() {
        Ok(Step::Ready(CallOutput {
            output: tx_res.output,
            gas_used,
            reverted: false,
            revert_reason: None,
            halt_reason: None,
        }))
    } else if tx_res.is_revert() {
        let reason = format_revert_message(&tx_res.output);
        Ok(Step::Ready(CallOutput {
            output: tx_res.output,
            gas_used,
            reverted: true,
            revert_reason: Some(reason),
            halt_reason: None,
        }))
    } else {
        Ok(Step::Ready(CallOutput {
            output: Bytes::new(),
            gas_used,
            reverted: true,
            revert_reason: None,
            halt_reason: Some(format!("{:?}", tx_res.stop)),
        }))
    }
}

/// Execute one sans-I/O step of `eth_createAccessList` (stabilizing the access list
/// across fixed-point iterations just like Geth/Reth).
pub fn create_access_list_step(
    store: &VerifiedStore,
    chain_id: u64,
    block_hash: B256,
    req: &TransactionRequest,
    overrides: Option<&StateOverride>,
) -> Result<Step<AccessListResult>, EvmError> {
    let Some(block) = store.get_header(&block_hash) else {
        return Ok(Step::Need(vec![FetchNeed::Header { block_hash }]));
    };
    let (spec_id, _) = spec_and_blob_params(chain_id, &block.header);
    let tmp_ver = Version::new(spec_id);
    let max_cap = if tmp_ver.feature(EvmFeatures::EIP8037) {
        tmp_ver.tx_total_gas_cap
    } else {
        tmp_ver.tx_gas_limit_cap
    };
    let default_gas = block.header.gas_limit.min(max_cap).min(DEFAULT_CALL_GAS_CAP);

    let mut current_list: AccessList = req.access_list.clone().unwrap_or_default();
    let mut tx_req = req.clone();

    for _ in 0..4 {
        tx_req.access_list = Some(current_list.clone());
        let (probe_tx, _) = tx_request_to_recovered(&tx_req, chain_id, 0, default_gas)?;
        let mut inspector = AccessListInspector::new(current_list.clone())
            .with_excluded_from_tx(probe_tx.inner(), tx_req.chain_id.unwrap_or(chain_id));

        let tx_res = match run_single_evm_pass(
            store,
            block,
            chain_id,
            &tx_req,
            overrides,
            false,
            default_gas,
            Some(&mut inspector),
        )? {
            Step::Ready(r) => r,
            Step::Need(needs) => return Ok(Step::Need(needs)),
        };

        let next_list = inspector.into_access_list();
        if next_list == current_list || !tx_res.is_success() {
            let error = if tx_res.is_success() {
                None
            } else if tx_res.is_revert() {
                Some(format_revert_message(&tx_res.output))
            } else {
                Some(format!("execution halted: {:?}", tx_res.stop))
            };
            return Ok(Step::Ready(AccessListResult {
                access_list: next_list,
                gas_used: U256::from(tx_res.tx_gas_used()),
                error,
            }));
        }
        current_list = next_list;
    }

    // Final gas measurement pass with stabilized list.
    tx_req.access_list = Some(current_list.clone());
    let tx_res = match run_single_evm_pass(
        store,
        block,
        chain_id,
        &tx_req,
        overrides,
        false,
        default_gas,
        None,
    )? {
        Step::Ready(r) => r,
        Step::Need(needs) => return Ok(Step::Need(needs)),
    };
    let error = if tx_res.is_success() {
        None
    } else if tx_res.is_revert() {
        Some(format_revert_message(&tx_res.output))
    } else {
        Some(format!("execution halted: {:?}", tx_res.stop))
    };
    Ok(Step::Ready(AccessListResult {
        access_list: current_list,
        gas_used: U256::from(tx_res.tx_gas_used()),
        error,
    }))
}

/// Execute one sans-I/O step of `eth_estimateGas`.
///
/// Once the initial upper-bound pass warms [`VerifiedStore`], binary-searching `[lo, hi]`
/// executes purely in memory with zero extra network round trips.
pub fn estimate_gas_step(
    store: &VerifiedStore,
    chain_id: u64,
    block_hash: B256,
    req: &TransactionRequest,
    overrides: Option<&StateOverride>,
) -> Result<Step<u64>, EvmError> {
    let Some(block) = store.get_header(&block_hash) else {
        return Ok(Step::Need(vec![FetchNeed::Header { block_hash }]));
    };

    let (spec_id, _) = spec_and_blob_params(chain_id, &block.header);
    let tmp_ver = Version::new(spec_id);
    let protocol_cap = if tmp_ver.feature(EvmFeatures::EIP8037) {
        tmp_ver.tx_total_gas_cap
    } else {
        tmp_ver.tx_gas_limit_cap
    };
    let max_gas = match req.gas {
        Some(g) => g.min(protocol_cap),
        None => block.header.gas_limit.min(protocol_cap).min(DEFAULT_CALL_GAS_CAP),
    };

    let mut probe = req.clone();
    probe.gas = Some(max_gas);

    let hi_res = match run_single_evm_pass(
        store,
        block,
        chain_id,
        &probe,
        overrides,
        false,
        max_gas,
        None,
    )? {
        Step::Ready(r) => r,
        Step::Need(needs) => return Ok(Step::Need(needs)),
    };

    if !hi_res.is_success() {
        if hi_res.is_revert() {
            return Err(EvmError::ExecutionReverted {
                message: format_revert_message(&hi_res.output),
                data: hi_res.output,
            });
        }
        return Err(EvmError::ExecutionHalted {
            reason: format!("{:?}", hi_res.stop),
            gas_used: hi_res.tx_gas_used(),
        });
    }

    let mut lo = hi_res.tx_gas_used().max(hi_res.floor_gas).saturating_sub(1);
    let mut hi = max_gas;

    // Optimistic pivot based on peak `total_gas_spent` + EIP-150 63/64 call stipend margin.
    let optimistic = hi_res
        .total_gas_spent
        .saturating_add(hi_res.total_gas_spent / 63)
        .saturating_add(2_300);
    if optimistic > lo && optimistic < hi {
        probe.gas = Some(optimistic);
        match run_single_evm_pass(store, block, chain_id, &probe, overrides, false, max_gas, None)?
        {
            Step::Ready(r) if r.is_success() => hi = optimistic,
            Step::Need(needs) => return Ok(Step::Need(needs)),
            Step::Ready(_) => lo = optimistic,
        }
    }

    // Binary search until within ~0.5% or 64 gas (matching Geth/Reth precision & speed).
    while hi.saturating_sub(lo) > 1 {
        if (hi - lo) as f64 / (hi as f64) < 0.005 && (hi - lo) <= 512 {
            break;
        }
        let mid = lo + (hi - lo) / 2;
        probe.gas = Some(mid);
        match run_single_evm_pass(store, block, chain_id, &probe, overrides, false, max_gas, None)?
        {
            Step::Ready(r) if r.is_success() => hi = mid,
            Step::Need(needs) => return Ok(Step::Need(needs)),
            Step::Ready(_) => lo = mid,
        }
    }

    Ok(Step::Ready(hi))
}
