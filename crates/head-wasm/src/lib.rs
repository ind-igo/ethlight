//! Minimal zero-glue WebAssembly entry point for `ethlight-head::verify_bytes`.
//!
//! Host protocol:
//! 1. Call `alloc(len)` to reserve buffers in WASM linear memory for:
//!    - checkpoint (32 raw bytes)
//!    - bootstrap.json, updates.json, finality.json (UTF-8 bytes)
//! 2. Call `verify(cp_ptr, boot_ptr, boot_len, upd_ptr, upd_len, fin_ptr, fin_len)`.
//!    Returns a packed `u64`: `(out_ptr << 32) | out_len` pointing to a UTF-8 JSON
//!    result: `{"ok":{...}}` or `{"err":"..."}`.
//! 3. Read the result bytes from `memory.buffer`, then call `dealloc(ptr, len)`.

use alloy_primitives::B256;

// Verification is 100% deterministic (SHA-256 + BLS12-381 pairings) and never
// requests entropy; registering a custom getrandom hook lets us compile cleanly
// for `wasm32-unknown-unknown` without pulling in wasm-bindgen.
fn no_random(_buf: &mut [u8]) -> Result<(), getrandom::Error> {
    Err(getrandom::Error::UNSUPPORTED)
}
getrandom::register_custom_getrandom!(no_random);

#[unsafe(no_mangle)]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let boxed: Box<[u8]> = vec![0u8; len].into_boxed_slice();
    Box::into_raw(boxed) as *mut u8
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        let slice = core::ptr::slice_from_raw_parts_mut(ptr, len);
        unsafe { drop(Box::from_raw(slice)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn verify(
    cp_ptr: *const u8,
    boot_ptr: *const u8,
    boot_len: usize,
    upd_ptr: *const u8,
    upd_len: usize,
    fin_ptr: *const u8,
    fin_len: usize,
) -> u64 {
    let cp = B256::from_slice(unsafe { core::slice::from_raw_parts(cp_ptr, 32) });
    let boot = unsafe { core::slice::from_raw_parts(boot_ptr, boot_len) };
    let upd = unsafe { core::slice::from_raw_parts(upd_ptr, upd_len) };
    let fin = unsafe { core::slice::from_raw_parts(fin_ptr, fin_len) };

    let json = match ethlight_head::verify_bytes(cp, boot, upd, fin) {
        Ok(h) => serde_json::json!({
            "ok": {
                "number": h.number,
                "hash": format!("{:x}", h.hash),
                "stateRoot": format!("{:x}", h.state_root),
                "timestamp": h.timestamp,
                "participants": h.participants,
                "signedAt": h.signed_at,
                "slot": h.slot,
                "checkpointSlot": h.checkpoint_slot,
            }
        }),
        Err(e) => serde_json::json!({ "err": e }),
    };

    let boxed = json.to_string().into_bytes().into_boxed_slice();
    let len = boxed.len() as u64;
    let ptr = Box::into_raw(boxed) as *mut u8 as u64;
    (ptr << 32) | len
}
