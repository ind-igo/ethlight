//! Minimal zero-dependency WebAssembly FFI (`wasm32-unknown-unknown`) + JSON step driver.
//!
//! Avoids `wasm-bindgen` CLI version lock-in by exposing raw linear-memory binary
//! ingestion (`evm_ingest_tile`, `evm_ingest_code`, `evm_ingest_header`) alongside
//! a compact JSON request/response entrypoint (`evm_step_json`).

use crate::exec::{call_step, create_access_list_step, estimate_gas_step, CallOutput};
use crate::store::{EvmError, FetchNeed, Step, VerifiedStore};
use alloy_primitives::{Bytes, B256, U256};
use alloy_rpc_types_eth::{state::StateOverride, AccessListResult, TransactionRequest};
use serde::{Deserialize, Serialize};
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WasmRequest {
    Call {
        #[serde(rename = "chainId")]
        chain_id: u64,
        #[serde(rename = "blockHash")]
        block_hash: B256,
        tx: TransactionRequest,
        #[serde(default, rename = "stateOverrides")]
        state_overrides: Option<StateOverride>,
    },
    EstimateGas {
        #[serde(rename = "chainId")]
        chain_id: u64,
        #[serde(rename = "blockHash")]
        block_hash: B256,
        tx: TransactionRequest,
        #[serde(default, rename = "stateOverrides")]
        state_overrides: Option<StateOverride>,
    },
    CreateAccessList {
        #[serde(rename = "chainId")]
        chain_id: u64,
        #[serde(rename = "blockHash")]
        block_hash: B256,
        tx: TransactionRequest,
        #[serde(default, rename = "stateOverrides")]
        state_overrides: Option<StateOverride>,
    },
}

#[derive(Debug, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WasmResponse {
    Need {
        needs: Vec<WasmNeed>,
    },
    CallReady {
        #[serde(flatten)]
        result: CallOutput,
    },
    GasReady {
        #[serde(rename = "gasUsed")]
        gas_used: U256,
    },
    AccessListReady {
        #[serde(flatten)]
        result: AccessListResult,
    },
    Error {
        message: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        data: Option<Bytes>,
    },
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WasmNeed {
    pub path: String,
    #[serde(flatten)]
    pub need: FetchNeed,
}

impl From<FetchNeed> for WasmNeed {
    fn from(need: FetchNeed) -> Self {
        let path = need.v1_path();
        Self { path, need }
    }
}

/// Pure JSON step handler against any [`VerifiedStore`] (unit-testable on native targets).
pub fn handle_wasm_json(store: &VerifiedStore, req_json: &[u8]) -> Vec<u8> {
    let resp = match serde_json::from_slice::<WasmRequest>(req_json) {
        Ok(WasmRequest::Call { chain_id, block_hash, tx, state_overrides }) => {
            match call_step(store, chain_id, block_hash, &tx, state_overrides.as_ref()) {
                Ok(Step::Ready(result)) => WasmResponse::CallReady { result },
                Ok(Step::Need(needs)) => {
                    WasmResponse::Need { needs: needs.into_iter().map(Into::into).collect() }
                }
                Err(e) => evm_err_to_wasm(e),
            }
        }
        Ok(WasmRequest::EstimateGas { chain_id, block_hash, tx, state_overrides }) => {
            match estimate_gas_step(store, chain_id, block_hash, &tx, state_overrides.as_ref()) {
                Ok(Step::Ready(gas)) => WasmResponse::GasReady { gas_used: U256::from(gas) },
                Ok(Step::Need(needs)) => {
                    WasmResponse::Need { needs: needs.into_iter().map(Into::into).collect() }
                }
                Err(e) => evm_err_to_wasm(e),
            }
        }
        Ok(WasmRequest::CreateAccessList { chain_id, block_hash, tx, state_overrides }) => {
            match create_access_list_step(store, chain_id, block_hash, &tx, state_overrides.as_ref())
            {
                Ok(Step::Ready(result)) => WasmResponse::AccessListReady { result },
                Ok(Step::Need(needs)) => {
                    WasmResponse::Need { needs: needs.into_iter().map(Into::into).collect() }
                }
                Err(e) => evm_err_to_wasm(e),
            }
        }
        Err(e) => WasmResponse::Error { message: format!("invalid request JSON: {e}"), data: None },
    };

    serde_json::to_vec(&resp).unwrap_or_else(|e| {
        format!(r#"{{"status":"error","message":"serialize failed: {e}"}}"#).into_bytes()
    })
}

fn evm_err_to_wasm(err: EvmError) -> WasmResponse {
    match err {
        EvmError::ExecutionReverted { message, data } => {
            WasmResponse::Error { message, data: Some(data) }
        }
        other => WasmResponse::Error { message: other.to_string(), data: None },
    }
}

fn global_store() -> &'static Mutex<VerifiedStore> {
    static STORE: OnceLock<Mutex<VerifiedStore>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(VerifiedStore::with_limits(65_536, 1_024, 512)))
}

fn last_error_slot() -> &'static Mutex<Vec<u8>> {
    static LAST_ERR: OnceLock<Mutex<Vec<u8>>> = OnceLock::new();
    LAST_ERR.get_or_init(|| Mutex::new(Vec::new()))
}

fn set_last_error(msg: String) {
    if let Ok(mut slot) = last_error_slot().lock() {
        *slot = msg.into_bytes();
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm_rng {
    use std::sync::atomic::{AtomicU64, Ordering};

    fn fill_deterministic(dest: &mut [u8]) {
        static STATE: AtomicU64 = AtomicU64::new(0x9e37_79b9_7f4a_7c15);
        for chunk in dest.chunks_mut(8) {
            let mut z = STATE
                .fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed)
                .wrapping_add(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let bytes = z.to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }

    fn custom_02(dest: &mut [u8]) -> Result<(), getrandom_02::Error> {
        fill_deterministic(dest);
        Ok(())
    }

    getrandom_02::register_custom_getrandom!(custom_02);

    #[unsafe(no_mangle)]
    unsafe fn __getrandom_v03_custom(dest: *mut u8, len: usize) -> Result<(), getrandom_04::Error> {
        if len > 0 {
            fill_deterministic(unsafe { std::slice::from_raw_parts_mut(dest, len) });
        }
        Ok(())
    }
}

/// Allocate `len` bytes in WASM linear memory for JS callers.
#[unsafe(no_mangle)]
pub extern "C" fn evm_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// Free a buffer previously allocated by `evm_alloc` or returned by `evm_step_json`.
///
/// # Safety
/// `ptr` and `cap` must come from a matching `evm_alloc(cap)` or `evm_step_json` output.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evm_free(ptr: *mut u8, cap: usize) {
    if cap == 0 || ptr.is_null() {
        return;
    }
    unsafe {
        drop(Vec::from_raw_parts(ptr, 0, cap));
    }
}

/// Clear all cached tiles, bytecodes, and headers in WASM memory.
#[unsafe(no_mangle)]
pub extern "C" fn evm_reset() {
    if let Ok(mut s) = global_store().lock() {
        s.clear();
    }
}

/// Return packed `(ptr << 32) | len` of the most recent FFI ingest error string (borrowed).
#[unsafe(no_mangle)]
pub extern "C" fn evm_last_error() -> u64 {
    let Ok(slot) = last_error_slot().lock() else {
        return 0;
    };
    ((slot.as_ptr() as u64) << 32) | (slot.len() as u64)
}

/// Verify and insert a raw Merkle tile (`hash_ptr` = 32-byte `expected_root`).
/// Returns `>= 0` (number of inserted nodes) on success, or `-1` on verification failure.
///
/// # Safety
/// `hash_ptr` must point to 32 readable bytes; `tile_ptr` must point to `tile_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evm_ingest_tile(
    hash_ptr: *const u8,
    tile_ptr: *const u8,
    tile_len: usize,
) -> i32 {
    let expected = B256::from_slice(unsafe { std::slice::from_raw_parts(hash_ptr, 32) });
    let raw = unsafe { std::slice::from_raw_parts(tile_ptr, tile_len) };
    let Ok(mut store) = global_store().lock() else {
        set_last_error("store mutex poisoned".into());
        return -1;
    };
    match store.ingest_tile(expected, raw) {
        Ok(n) => n as i32,
        Err(e) => {
            set_last_error(e.to_string());
            -1
        }
    }
}

/// Verify and insert raw contract bytecode (`hash_ptr` = 32-byte `expected_code_hash`).
/// Returns `0` on success, or `-1` on hash mismatch.
///
/// # Safety
/// `hash_ptr` must point to 32 readable bytes; `code_ptr` must point to `code_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evm_ingest_code(
    hash_ptr: *const u8,
    code_ptr: *const u8,
    code_len: usize,
) -> i32 {
    let expected = B256::from_slice(unsafe { std::slice::from_raw_parts(hash_ptr, 32) });
    let raw = Bytes::copy_from_slice(unsafe { std::slice::from_raw_parts(code_ptr, code_len) });
    let Ok(mut store) = global_store().lock() else {
        set_last_error("store mutex poisoned".into());
        return -1;
    };
    match store.ingest_code(expected, raw) {
        Ok(()) => 0,
        Err(e) => {
            set_last_error(e.to_string());
            -1
        }
    }
}

/// Verify and insert a raw RLP execution header (`hash_ptr` = 32-byte `expected_block_hash`).
/// Returns `0` on success, or `-1` on hash/RLP mismatch.
///
/// # Safety
/// `hash_ptr` must point to 32 readable bytes; `hdr_ptr` must point to `hdr_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evm_ingest_header(
    hash_ptr: *const u8,
    hdr_ptr: *const u8,
    hdr_len: usize,
) -> i32 {
    let expected = B256::from_slice(unsafe { std::slice::from_raw_parts(hash_ptr, 32) });
    let raw = unsafe { std::slice::from_raw_parts(hdr_ptr, hdr_len) };
    let Ok(mut store) = global_store().lock() else {
        set_last_error("store mutex poisoned".into());
        return -1;
    };
    match store.ingest_header(expected, raw) {
        Ok(_) => 0,
        Err(e) => {
            set_last_error(e.to_string());
            -1
        }
    }
}

/// Execute one JSON-encoded EVM step against the global [`VerifiedStore`].
/// Writes `[out_ptr: u32, out_len: u32, out_cap: u32]` (little-endian) to `out_desc_ptr`
/// so JS can read `memory.subarray(out_ptr, out_ptr + out_len)` and call `evm_free(out_ptr, out_cap)`.
///
/// # Safety
/// `req_ptr` must point to `req_len` readable bytes; `out_desc_ptr` must point to 12 writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evm_step_json(
    req_ptr: *const u8,
    req_len: usize,
    out_desc_ptr: *mut u32,
) -> i32 {
    let req_bytes = unsafe { std::slice::from_raw_parts(req_ptr, req_len) };
    let Ok(store) = global_store().lock() else {
        set_last_error("store mutex poisoned".into());
        return -1;
    };
    let mut out = handle_wasm_json(&store, req_bytes);
    let ptr = out.as_mut_ptr() as u32;
    let len = out.len() as u32;
    let cap = out.capacity() as u32;
    std::mem::forget(out);
    unsafe {
        out_desc_ptr.write_unaligned(ptr);
        out_desc_ptr.add(1).write_unaligned(len);
        out_desc_ptr.add(2).write_unaligned(cap);
    }
    0
}
