//! Pure JSON-RPC 2.0 router and multi-threaded `tiny_http` server for `ethlight-rpc`.

use crate::client::{ClientError, HeadSnapshot, OriginTransport, VerifiedRpcEngine};
use alloy_eips::eip1559::BaseFeeParams;
use alloy_json_rpc::{ErrorPayload, Id, Response, ResponsePayload};
use alloy_primitives::{Address, Bytes, B256, U128, U256, U64};
use alloy_rpc_types_eth::{
    state::StateOverride, Block, BlockId, BlockNumberOrTag, BlockTransactions, FeeHistory,
    Header as RpcHeader, Transaction, TransactionRequest,
};
use alloy_serde::storage::JsonStorageKey;
use alloy_trie::EMPTY_ROOT_HASH;
use ethlight_evm::{
    calc_header_blob_fee, call_step, create_access_list_step, estimate_gas_step,
    spec_and_blob_params, VerifiedBlock,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::value::{to_raw_value, RawValue};
use std::borrow::Cow;
use std::io;
use std::net::SocketAddr;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

pub const DEFAULT_PRIORITY_FEE_WEI: u128 = 1_000_000_000; // 1 gwei
pub const MAX_BATCH_REQUESTS: usize = 64;

#[derive(Default)]
enum RpcIdField {
    #[default]
    Missing,
    Present(Id),
}

impl<'de> Deserialize<'de> for RpcIdField {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Id::deserialize(deserializer).map(RpcIdField::Present)
    }
}

#[derive(Deserialize)]
struct IncomingRequest {
    jsonrpc: String,
    method: String,
    #[serde(default)]
    params: Option<Box<RawValue>>,
    #[serde(default)]
    id: RpcIdField,
}

#[derive(Serialize)]
struct OutgoingError<'a> {
    code: i64,
    message: Cow<'a, str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<&'a RawValue>,
}

#[derive(Serialize)]
struct OutgoingResponse<'a> {
    jsonrpc: &'static str,
    id: &'a Id,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<&'a RawValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<OutgoingError<'a>>,
}

fn serialize_response(resp: &Response) -> String {
    let out = match &resp.payload {
        ResponsePayload::Success(val) => OutgoingResponse {
            jsonrpc: "2.0",
            id: &resp.id,
            result: Some(val.as_ref()),
            error: None,
        },
        ResponsePayload::Failure(err) => OutgoingResponse {
            jsonrpc: "2.0",
            id: &resp.id,
            result: None,
            error: Some(OutgoingError {
                code: err.code,
                message: Cow::Borrowed(err.message.as_ref()),
                data: err.data.as_deref(),
            }),
        },
    };
    serde_json::to_string(&out).unwrap_or_else(|_| {
        r#"{"jsonrpc":"2.0","id":null,"error":{"code":-32603,"message":"internal serialize error"}}"#
            .into()
    })
}

/// Handle a raw JSON-RPC 2.0 HTTP POST payload (single object or batch array).
/// Returns `None` for pure JSON-RPC notifications that produce no response body.
pub fn handle_json_rpc_bytes<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    body: &[u8],
) -> Option<Vec<u8>> {
    let trimmed_first = body.iter().copied().find(|b| !b.is_ascii_whitespace());
    if trimmed_first == Some(b'[') {
        let items: Vec<serde_json::Value> = match serde_json::from_slice(body) {
            Ok(r) => r,
            Err(_) => {
                let err = Response::parse_error(Id::None);
                return Some(serialize_response(&err).into_bytes());
            }
        };
        if items.is_empty() || items.len() > MAX_BATCH_REQUESTS {
            let err = Response::invalid_request(Id::None);
            return Some(serialize_response(&err).into_bytes());
        }
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            match serde_json::from_value::<IncomingRequest>(item) {
                Ok(req) => {
                    if let Some(resp) = dispatch_one(engine, req) {
                        out.push(serialize_response(&resp));
                    }
                }
                Err(_) => {
                    let err = Response::invalid_request(Id::None);
                    out.push(serialize_response(&err));
                }
            }
        }
        if out.is_empty() {
            None
        } else {
            Some(format!("[{}]", out.join(",")).into_bytes())
        }
    } else {
        let val: serde_json::Value = match serde_json::from_slice(body) {
            Ok(v) => v,
            Err(_) => {
                let err = Response::parse_error(Id::None);
                return Some(serialize_response(&err).into_bytes());
            }
        };
        let req: IncomingRequest = match serde_json::from_value(val) {
            Ok(r) => r,
            Err(_) => {
                let err = Response::invalid_request(Id::None);
                return Some(serialize_response(&err).into_bytes());
            }
        };
        let resp = dispatch_one(engine, req)?;
        Some(serialize_response(&resp).into_bytes())
    }
}

fn dispatch_one<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    req: IncomingRequest,
) -> Option<Response> {
    let RpcIdField::Present(id) = req.id else {
        return None;
    };
    if req.jsonrpc != "2.0" {
        return Some(Response::invalid_request(id));
    }

    let params = req.params.as_deref();
    let res = match req.method.as_str() {
        "web3_clientVersion" => ok_json(&"ethlight-rpc/0.1.0"),
        "eth_chainId" => ok_json(&U64::from(engine.cfg.chain_id)),
        "net_version" => ok_json(&engine.cfg.chain_id.to_string()),
        "eth_syncing" => match engine.raw_head_snapshot() {
            Some(snap) if !engine.is_head_stale(&snap) => ok_json(&false),
            Some(snap) => ok_json(&serde_json::json!({
                "startingBlock": U64::from(snap.finalized_number),
                "currentBlock": U64::from(snap.safe_number),
                "highestBlock": U64::from(snap.latest_number),
            })),
            None => ok_json(&true),
        },
        "eth_blockNumber" => engine
            .head_snapshot()
            .and_then(|h| ok_json(&U64::from(h.latest_number))),
        "eth_maxPriorityFeePerGas" => ok_json(&U128::from(DEFAULT_PRIORITY_FEE_WEI)),
        "eth_gasPrice" => handle_gas_price(engine),
        "eth_blobBaseFee" => handle_blob_base_fee(engine),
        "eth_feeHistory" => handle_fee_history(engine, params),
        "eth_getBlockByNumber" => handle_get_block_by_number(engine, params),
        "eth_getBlockByHash" => handle_get_block_by_hash(engine, params),
        "eth_getBalance" => handle_get_balance(engine, params),
        "eth_getTransactionCount" => handle_get_tx_count(engine, params),
        "eth_getCode" => handle_get_code(engine, params),
        "eth_getStorageAt" => handle_get_storage_at(engine, params),
        "eth_getProof" => handle_get_proof(engine, params),
        "eth_call" => handle_call(engine, params),
        "eth_estimateGas" => handle_estimate_gas(engine, params),
        "eth_createAccessList" => handle_create_access_list(engine, params),
        "eth_sendRawTransaction" => handle_send_raw_tx(engine, params),
        _ => return Some(Response::method_not_found(id)),
    };

    Some(match res {
        Ok(raw) => Response { id, payload: ResponsePayload::Success(raw) },
        Err(err) => Response { id, payload: ResponsePayload::Failure(client_err_to_rpc(err)) },
    })
}

fn ok_json<S: Serialize>(val: &S) -> Result<Box<RawValue>, ClientError> {
    to_raw_value(val).map_err(|e| ClientError::Verification(format!("json encode: {e}")))
}

fn client_err_to_rpc(err: ClientError) -> ErrorPayload {
    match err {
        ClientError::NotSynced => ErrorPayload {
            code: -32000,
            message: "light client head is still bootstrapping".into(),
            data: None,
        },
        ClientError::UnknownBlock => ErrorPayload {
            code: -32001,
            message: "unknown or out-of-window block".into(),
            data: None,
        },
        ClientError::InvalidParams(msg) => ErrorPayload {
            code: -32602,
            message: msg.into(),
            data: None,
        },
        ClientError::ExecutionReverted { message, data } => ErrorPayload {
            code: 3,
            message: message.into(),
            data: to_raw_value(&data).ok(),
        },
        ClientError::ExecutionHalted(msg) => ErrorPayload {
            code: -32000,
            message: msg.into(),
            data: None,
        },
        ClientError::Transport(msg) => ErrorPayload {
            code: -32603,
            message: format!("origin fetch error: {msg}").into(),
            data: None,
        },
        ClientError::Verification(msg) => ErrorPayload {
            code: -32603,
            message: format!("cryptographic verification failed: {msg}").into(),
            data: None,
        },
    }
}

/// Parse positional JSON-RPC array parameters `[p0, p1, ...]`, allowing trailing optional
/// parameters to be omitted by callers (e.g. `[tx]` vs `[tx, "latest"]` vs `[tx, "latest", ovr]`).
fn parse_params_vec(params: Option<&RawValue>) -> Result<Vec<serde_json::Value>, ClientError> {
    let Some(raw) = params else {
        return Ok(Vec::new());
    };
    let v: serde_json::Value =
        serde_json::from_str(raw.get()).map_err(|e| ClientError::InvalidParams(e.to_string()))?;
    match v {
        serde_json::Value::Array(arr) => Ok(arr),
        serde_json::Value::Null => Ok(Vec::new()),
        _ => Err(ClientError::InvalidParams("JSON-RPC params must be an array".into())),
    }
}

fn parse_arg<D: DeserializeOwned>(
    args: &[serde_json::Value],
    idx: usize,
    name: &str,
) -> Result<D, ClientError> {
    let val = args
        .get(idx)
        .ok_or_else(|| ClientError::InvalidParams(format!("missing required parameter `{name}`")))?;
    serde_json::from_value(val.clone())
        .map_err(|e| ClientError::InvalidParams(format!("invalid `{name}`: {e}")))
}

fn parse_opt_arg<D: DeserializeOwned>(
    args: &[serde_json::Value],
    idx: usize,
    name: &str,
) -> Result<Option<D>, ClientError> {
    match args.get(idx) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(val) => serde_json::from_value(val.clone())
            .map(Some)
            .map_err(|e| ClientError::InvalidParams(format!("invalid `{name}`: {e}"))),
    }
}

/// Resolve a [`BlockId`] (defaulting to `Latest`) to a verified [`VerifiedBlock`].
fn resolve_block<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    block_id: Option<BlockId>,
) -> Result<VerifiedBlock, ClientError> {
    let heads = engine.head_snapshot()?;
    match block_id.unwrap_or(BlockId::Number(BlockNumberOrTag::Latest)) {
        BlockId::Number(tag) => resolve_tag(engine, &heads, tag),
        BlockId::Hash(rpc_hash) => {
            let blk = engine.ensure_header(rpc_hash.block_hash)?;
            if rpc_hash.require_canonical.unwrap_or(false) {
                // Anchor canonical verification on BLS-signed `safe_hash` whenever possible!
                let anchor = if blk.header.number <= heads.safe_number {
                    heads.safe_hash
                } else {
                    heads.latest_hash
                };
                let canon_hash = engine.drive_step(|store| {
                    store.resolve_recent_block_hash(anchor, blk.header.number)
                })?;
                if canon_hash != rpc_hash.block_hash {
                    return Err(ClientError::UnknownBlock);
                }
            }
            Ok(blk)
        }
    }
}

fn resolve_tag<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    heads: &HeadSnapshot,
    tag: BlockNumberOrTag,
) -> Result<VerifiedBlock, ClientError> {
    let target_hash = match tag {
        BlockNumberOrTag::Latest | BlockNumberOrTag::Pending => heads.latest_hash,
        BlockNumberOrTag::Safe => heads.safe_hash,
        BlockNumberOrTag::Finalized => heads.finalized_hash,
        BlockNumberOrTag::Earliest => {
            return engine
                .drive_step(|s| s.resolve_recent_block_hash(heads.safe_hash, 0))
                .and_then(|h| engine.ensure_header(h));
        }
        BlockNumberOrTag::Number(n) => {
            if n == heads.safe_number {
                heads.safe_hash
            } else if n == heads.finalized_number {
                heads.finalized_hash
            } else if n < heads.safe_number {
                // Anchor all `n < safe_number` lookups on the sync-committee-signed `safe_hash`!
                engine.drive_step(|s| s.resolve_recent_block_hash(heads.safe_hash, n))?
            } else if n == heads.latest_number {
                heads.latest_hash
            } else {
                engine.drive_step(|s| s.resolve_recent_block_hash(heads.latest_hash, n))?
            }
        }
    };
    engine.ensure_header(target_hash)
}

fn handle_gas_price<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
) -> Result<Box<RawValue>, ClientError> {
    let blk = resolve_block(engine, None)?;
    let base = blk.header.base_fee_per_gas.unwrap_or_default() as u128;
    ok_json(&U128::from(base.saturating_add(DEFAULT_PRIORITY_FEE_WEI)))
}

fn handle_blob_base_fee<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
) -> Result<Box<RawValue>, ClientError> {
    let blk = resolve_block(engine, None)?;
    let (_, blob_params) = spec_and_blob_params(engine.cfg.chain_id, &blk.header);
    let fee = calc_header_blob_fee(&blk.header, blob_params);
    ok_json(&U128::from(fee))
}

fn handle_fee_history<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    params: Option<&RawValue>,
) -> Result<Box<RawValue>, ClientError> {
    let args = parse_params_vec(params)?;
    let count_u64: U64 = parse_arg(&args, 0, "blockCount")?;
    let newest_tag: BlockNumberOrTag = parse_arg(&args, 1, "newestBlock")?;
    let reward_pcts: Option<Vec<f64>> = parse_opt_arg(&args, 2, "rewardPercentiles")?;

    let count = count_u64.to::<u64>().min(1024) as usize;
    if count == 0 {
        return ok_json(&FeeHistory::default());
    }

    let heads = engine.head_snapshot()?;
    let newest = resolve_tag(engine, &heads, newest_tag)?;
    let oldest_num = newest.header.number.saturating_sub((count - 1) as u64);
    let actual_count = (newest.header.number - oldest_num + 1) as usize;

    let mut blocks = Vec::with_capacity(actual_count);
    for n in oldest_num..=newest.header.number {
        blocks.push(resolve_tag(engine, &heads, BlockNumberOrTag::Number(n))?);
    }

    let mut base_fee_per_gas = Vec::with_capacity(actual_count + 1);
    let mut gas_used_ratio = Vec::with_capacity(actual_count);
    let mut base_fee_per_blob_gas = Vec::with_capacity(actual_count + 1);
    let mut blob_gas_used_ratio = Vec::with_capacity(actual_count);

    for blk in &blocks {
        let h = &blk.header;
        base_fee_per_gas.push(h.base_fee_per_gas.unwrap_or_default() as u128);
        let ratio = if h.gas_limit > 0 {
            (h.gas_used as f64) / (h.gas_limit as f64)
        } else {
            0.0
        };
        gas_used_ratio.push(ratio);

        let (_, bp) = spec_and_blob_params(engine.cfg.chain_id, h);
        base_fee_per_blob_gas.push(calc_header_blob_fee(h, bp));
        let max_blob = bp.map(|p| p.max_blob_gas_per_block()).unwrap_or(0);
        let b_ratio = match (h.blob_gas_used, max_blob) {
            (Some(used), m) if m > 0 => (used as f64) / (m as f64),
            _ => 0.0,
        };
        blob_gas_used_ratio.push(b_ratio);
    }

    let last_h = &blocks.last().unwrap().header;
    base_fee_per_gas.push(
        last_h
            .next_block_base_fee(BaseFeeParams::ethereum())
            .unwrap_or_default() as u128,
    );
    let (_, last_bp) = spec_and_blob_params(engine.cfg.chain_id, last_h);
    let next_blob_fee = match last_bp.and_then(|p| last_h.next_block_excess_blob_gas(p).map(|ex| (p, ex))) {
        Some((p, next_excess)) => p.calc_blob_fee(next_excess),
        None => 0,
    };
    base_fee_per_blob_gas.push(next_blob_fee);

    let reward = reward_pcts.map(|pcts| {
        vec![vec![DEFAULT_PRIORITY_FEE_WEI; pcts.len()]; actual_count]
    });

    ok_json(&FeeHistory {
        base_fee_per_gas,
        gas_used_ratio,
        base_fee_per_blob_gas,
        blob_gas_used_ratio,
        oldest_block: oldest_num,
        reward,
    })
}

fn build_rpc_block(blk: &VerifiedBlock, hydrated: bool) -> Result<Block<Transaction>, ClientError> {
    if hydrated && blk.header.transactions_root != EMPTY_ROOT_HASH {
        return Err(ClientError::InvalidParams(
            "full transaction bodies (`hydrated = true`) are not served by state-only ethlight origins; request `false` for verified block headers".into(),
        ));
    }
    let rpc_header = RpcHeader::from_consensus(
        blk.sealed(),
        Some(U256::ZERO),
        Some(U256::from(blk.raw_len)),
    );
    let transactions = if hydrated {
        BlockTransactions::Full(Vec::new())
    } else {
        BlockTransactions::Hashes(Vec::new())
    };
    Ok(Block {
        header: rpc_header,
        uncles: Vec::new(),
        transactions,
        withdrawals: blk.header.withdrawals_root.map(|_| Default::default()),
    })
}

fn handle_get_block_by_number<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    params: Option<&RawValue>,
) -> Result<Box<RawValue>, ClientError> {
    let args = parse_params_vec(params)?;
    let tag: BlockNumberOrTag = parse_arg(&args, 0, "blockNumber")?;
    let hydrated: bool = parse_opt_arg(&args, 1, "hydrated")?.unwrap_or(false);
    let heads = engine.head_snapshot()?;
    match resolve_tag(engine, &heads, tag) {
        Ok(blk) => ok_json(&Some(build_rpc_block(&blk, hydrated)?)),
        Err(ClientError::UnknownBlock) => ok_json(&Option::<Block<Transaction>>::None),
        Err(e) => Err(e),
    }
}

fn handle_get_block_by_hash<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    params: Option<&RawValue>,
) -> Result<Box<RawValue>, ClientError> {
    let args = parse_params_vec(params)?;
    let hash: B256 = parse_arg(&args, 0, "blockHash")?;
    let hydrated: bool = parse_opt_arg(&args, 1, "hydrated")?.unwrap_or(false);
    match engine.ensure_header(hash) {
        Ok(blk) => ok_json(&Some(build_rpc_block(&blk, hydrated)?)),
        Err(ClientError::UnknownBlock) => ok_json(&Option::<Block<Transaction>>::None),
        Err(e) => Err(e),
    }
}

fn handle_get_balance<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    params: Option<&RawValue>,
) -> Result<Box<RawValue>, ClientError> {
    let args = parse_params_vec(params)?;
    let addr: Address = parse_arg(&args, 0, "address")?;
    let block_id: Option<BlockId> = parse_opt_arg(&args, 1, "block")?;
    let blk = resolve_block(engine, block_id)?;
    let acct = engine.drive_step(|s| s.read_account(blk.header.state_root, addr))?;
    let bal = acct.map(|a| a.balance).unwrap_or_default();
    ok_json(&bal)
}

fn handle_get_tx_count<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    params: Option<&RawValue>,
) -> Result<Box<RawValue>, ClientError> {
    let args = parse_params_vec(params)?;
    let addr: Address = parse_arg(&args, 0, "address")?;
    let block_id: Option<BlockId> = parse_opt_arg(&args, 1, "block")?;
    let blk = resolve_block(engine, block_id)?;
    let acct = engine.drive_step(|s| s.read_account(blk.header.state_root, addr))?;
    let nonce = acct.map(|a| a.nonce).unwrap_or(0);
    ok_json(&U64::from(nonce))
}

fn handle_get_code<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    params: Option<&RawValue>,
) -> Result<Box<RawValue>, ClientError> {
    let args = parse_params_vec(params)?;
    let addr: Address = parse_arg(&args, 0, "address")?;
    let block_id: Option<BlockId> = parse_opt_arg(&args, 1, "block")?;
    let blk = resolve_block(engine, block_id)?;
    let code = engine.drive_step(|s| s.read_code(blk.header.state_root, addr))?;
    ok_json(&code)
}

fn handle_get_storage_at<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    params: Option<&RawValue>,
) -> Result<Box<RawValue>, ClientError> {
    let args = parse_params_vec(params)?;
    let addr: Address = parse_arg(&args, 0, "address")?;
    let key: JsonStorageKey = parse_arg(&args, 1, "position")?;
    let block_id: Option<BlockId> = parse_opt_arg(&args, 2, "block")?;
    let blk = resolve_block(engine, block_id)?;
    let slot = U256::from_be_bytes(key.as_b256().0);
    let val = engine.drive_step(|s| s.read_storage(blk.header.state_root, addr, slot))?;
    ok_json(&B256::from(val.to_be_bytes::<32>()))
}

fn handle_get_proof<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    params: Option<&RawValue>,
) -> Result<Box<RawValue>, ClientError> {
    let args = parse_params_vec(params)?;
    let addr: Address = parse_arg(&args, 0, "address")?;
    let keys: Vec<JsonStorageKey> = parse_arg(&args, 1, "storageKeys")?;
    let block_id: Option<BlockId> = parse_opt_arg(&args, 2, "block")?;
    let blk = resolve_block(engine, block_id)?;
    let proof = engine.drive_step(|s| s.read_proof(blk.header.state_root, addr, &keys))?;
    ok_json(&proof)
}

fn handle_call<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    params: Option<&RawValue>,
) -> Result<Box<RawValue>, ClientError> {
    let args = parse_params_vec(params)?;
    let tx: TransactionRequest = parse_arg(&args, 0, "transaction")?;
    let block_id: Option<BlockId> = parse_opt_arg(&args, 1, "block")?;
    let overrides: Option<StateOverride> = parse_opt_arg(&args, 2, "stateOverrides")?;
    let blk = resolve_block(engine, block_id)?;

    let out = engine.drive_step(|s| {
        call_step(s, engine.cfg.chain_id, blk.hash, &tx, overrides.as_ref())
    })?;
    if out.reverted {
        if let Some(reason) = out.revert_reason {
            return Err(ClientError::ExecutionReverted { message: reason, data: out.output });
        }
        return Err(ClientError::ExecutionHalted(format!(
            "execution halted: {}",
            out.halt_reason.unwrap_or_else(|| "halt".into())
        )));
    }
    ok_json(&out.output)
}

fn handle_estimate_gas<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    params: Option<&RawValue>,
) -> Result<Box<RawValue>, ClientError> {
    let args = parse_params_vec(params)?;
    let tx: TransactionRequest = parse_arg(&args, 0, "transaction")?;
    let block_id: Option<BlockId> = parse_opt_arg(&args, 1, "block")?;
    let overrides: Option<StateOverride> = parse_opt_arg(&args, 2, "stateOverrides")?;
    let blk = resolve_block(engine, block_id)?;

    let gas = engine.drive_step(|s| {
        estimate_gas_step(s, engine.cfg.chain_id, blk.hash, &tx, overrides.as_ref())
    })?;
    ok_json(&U64::from(gas))
}

fn handle_create_access_list<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    params: Option<&RawValue>,
) -> Result<Box<RawValue>, ClientError> {
    let args = parse_params_vec(params)?;
    let tx: TransactionRequest = parse_arg(&args, 0, "transaction")?;
    let block_id: Option<BlockId> = parse_opt_arg(&args, 1, "block")?;
    let overrides: Option<StateOverride> = parse_opt_arg(&args, 2, "stateOverrides")?;
    let blk = resolve_block(engine, block_id)?;

    let res = engine.drive_step(|s| {
        create_access_list_step(s, engine.cfg.chain_id, blk.hash, &tx, overrides.as_ref())
    })?;
    ok_json(&res)
}

fn handle_send_raw_tx<T: OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    params: Option<&RawValue>,
) -> Result<Box<RawValue>, ClientError> {
    let args = parse_params_vec(params)?;
    let raw_tx: Bytes = parse_arg(&args, 0, "rawTx")?;
    let Some(send_url) = &engine.cfg.send_rpc else {
        return Err(ClientError::InvalidParams(
            "eth_sendRawTransaction requires `--send-rpc <upstream-url>` on ethlight-rpc".into(),
        ));
    };
    let forward_body = serde_json::to_vec(&serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "eth_sendRawTransaction",
        "params": [raw_tx],
    }))
    .map_err(|e| ClientError::Verification(e.to_string()))?;
    let resp_bytes = engine
        .transport
        .post_json(send_url, &forward_body)
        .map_err(ClientError::Transport)?;
    let v: serde_json::Value =
        serde_json::from_slice(&resp_bytes).map_err(|e| ClientError::Transport(e.to_string()))?;
    if let Some(err) = v.get("error") {
        return Err(ClientError::Transport(format!("upstream send_rpc error: {err}")));
    }
    let res = v
        .get("result")
        .ok_or_else(|| ClientError::Transport("missing `result` from upstream send_rpc".into()))?;
    to_raw_value(res).map_err(|e| ClientError::Transport(e.to_string()))
}

/// Running multi-threaded JSON-RPC HTTP server handle.
pub struct RpcServerHandle {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    server: Arc<tiny_http::Server>,
    workers: Vec<JoinHandle<()>>,
}

impl RpcServerHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn shutdown(mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        for _ in 0..self.workers.len() {
            self.server.unblock();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

impl Drop for RpcServerHandle {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        for _ in 0..self.workers.len() {
            self.server.unblock();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn cors_headers() -> Vec<tiny_http::Header> {
    vec![
        tiny_http::Header::from_bytes("Access-Control-Allow-Origin", "*").unwrap(),
        tiny_http::Header::from_bytes("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
            .unwrap(),
        tiny_http::Header::from_bytes(
            "Access-Control-Allow-Headers",
            "Content-Type, Authorization",
        )
        .unwrap(),
    ]
}

/// Spawn a multi-threaded JSON-RPC HTTP server bound to `listen_addr`.
pub fn spawn_rpc_server<T: OriginTransport + 'static>(
    engine: Arc<VerifiedRpcEngine<T>>,
    listen_addr: SocketAddr,
    worker_threads: usize,
) -> io::Result<RpcServerHandle> {
    let server = Arc::new(
        tiny_http::Server::http(listen_addr)
            .map_err(|e| io::Error::other(format!("bind {listen_addr}: {e}")))?,
    );
    let actual_addr = server
        .server_addr()
        .to_ip()
        .ok_or_else(|| io::Error::other("non-IP listen address"))?;
    let shutdown = Arc::new(AtomicBool::new(false));
    let n_workers = worker_threads.max(2);
    let mut workers = Vec::with_capacity(n_workers);

    for idx in 0..n_workers {
        let srv = Arc::clone(&server);
        let eng = Arc::clone(&engine);
        let stop = Arc::clone(&shutdown);
        let handle = thread::Builder::new()
            .name(format!("ethlight-rpc-{idx}"))
            .stack_size(16 * 1024 * 1024)
            .spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let Ok(mut req) = srv.recv() else {
                        break;
                    };
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let method = req.method().as_str().to_ascii_uppercase();
                    let url = req.url().to_string();

                    if method == "OPTIONS" {
                        let mut resp = tiny_http::Response::empty(204);
                        for h in cors_headers() {
                            resp.add_header(h);
                        }
                        let _ = req.respond(resp);
                        continue;
                    }

                    if method == "GET" && (url == "/" || url == "/healthz") {
                        let body = match eng.head_snapshot() {
                            Ok(h) => {
                                let store = eng.store.read();
                                serde_json::to_vec(&serde_json::json!({
                                    "status": "ok",
                                    "chain_id": eng.cfg.chain_id,
                                    "latest_block": h.latest_number,
                                    "latest_hash": h.latest_hash,
                                    "safe_block": h.safe_number,
                                    "safe_hash": h.safe_hash,
                                    "finalized_block": h.finalized_number,
                                    "finalized_hash": h.finalized_hash,
                                    "participants": h.participants,
                                    "cached_nodes": store.cached_node_count(),
                                    "cached_codes": store.cached_code_count(),
                                }))
                                .unwrap_or_default()
                            }
                            Err(_) => br#"{"status":"bootstrapping"}"#.to_vec(),
                        };
                        let mut resp = tiny_http::Response::from_data(body).with_status_code(200);
                        resp.add_header(
                            tiny_http::Header::from_bytes("Content-Type", "application/json")
                                .unwrap(),
                        );
                        for h in cors_headers() {
                            resp.add_header(h);
                        }
                        let _ = req.respond(resp);
                        continue;
                    }

                    if method != "POST" {
                        let mut resp = tiny_http::Response::empty(405);
                        for h in cors_headers() {
                            resp.add_header(h);
                        }
                        let _ = req.respond(resp);
                        continue;
                    }

                    let mut body = Vec::new();
                    if req
                        .as_reader()
                        .take(4 * 1024 * 1024)
                        .read_to_end(&mut body)
                        .is_err()
                    {
                        let _ = req.respond(tiny_http::Response::empty(400));
                        continue;
                    }

                    let outcome = catch_unwind(AssertUnwindSafe(|| {
                        handle_json_rpc_bytes(&eng, &body)
                    }));

                    match outcome {
                        Ok(Some(resp_bytes)) => {
                            let mut resp =
                                tiny_http::Response::from_data(resp_bytes).with_status_code(200);
                            resp.add_header(
                                tiny_http::Header::from_bytes("Content-Type", "application/json")
                                    .unwrap(),
                            );
                            for h in cors_headers() {
                                resp.add_header(h);
                            }
                            let _ = req.respond(resp);
                        }
                        Ok(None) => {
                            let mut resp = tiny_http::Response::empty(204);
                            for h in cors_headers() {
                                resp.add_header(h);
                            }
                            let _ = req.respond(resp);
                        }
                        Err(_) => {
                            let fallback = br#"{"jsonrpc":"2.0","id":null,"error":{"code":-32603,"message":"internal server panic"}}"#.to_vec();
                            let mut resp =
                                tiny_http::Response::from_data(fallback).with_status_code(200);
                            resp.add_header(
                                tiny_http::Header::from_bytes("Content-Type", "application/json")
                                    .unwrap(),
                            );
                            for h in cors_headers() {
                                resp.add_header(h);
                            }
                            let _ = req.respond(resp);
                        }
                    }
                }
            })?;
        workers.push(handle);
    }

    Ok(RpcServerHandle { addr: actual_addr, shutdown, server, workers })
}

use std::io::Read as _;
