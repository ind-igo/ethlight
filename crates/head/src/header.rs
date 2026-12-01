//! Canonical Ethereum execution header RLP verification and Gloas
//! `ExecutionPayloadEnvelope` reconstruction (`docs/origin-spec.md` §3).
//!
//! Under Gloas (EIP-7732), the beacon light-client header authenticates an
//! execution block hash (`parent_block_hash`), not the full execution header.
//! This module verifies either:
//! - a raw RLP execution header directly (`keccak256(rlp) == expected_hash`), or
//! - a Beacon API Gloas `ExecutionPayloadEnvelope` JSON response, by
//!   reconstructing the canonical Amsterdam RLP header (including
//!   `transactions_root`, `withdrawals_root`, `requests_hash`,
//!   `block_access_list_hash`, and `slot_number`) and verifying both
//!   `keccak256(rlp) == expected_hash` and
//!   `keccak256(raw_bal) == header.block_access_list_hash`.

use alloy_primitives::{fixed_bytes, hex, keccak256, Address, B256, B64, U256};
use alloy_rlp::{Encodable, Header as RlpHeader};
use alloy_trie::{HashBuilder, Nibbles, EMPTY_ROOT_HASH};
use serde::Deserialize;
use sha2::{Digest, Sha256};

const EMPTY_OMMERS_HASH: B256 =
    fixed_bytes!("1dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347");

/// Verified execution-layer block header fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedExecutionHeader {
    pub number: u64,
    pub hash: B256,
    pub parent_hash: B256,
    pub state_root: B256,
    pub transactions_root: B256,
    pub receipts_root: B256,
    pub timestamp: u64,
    pub block_access_list_hash: Option<B256>,
    pub slot_number: Option<u64>,
    pub rlp: Vec<u8>,
}

/// Verified Gloas execution payload envelope: canonical RLP header + raw RLP BAL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedEnvelope {
    pub header: VerifiedExecutionHeader,
    pub raw_bal: Vec<u8>,
    pub beacon_block_root: B256,
    pub parent_beacon_block_root: B256,
}

/// Verify raw canonical RLP header bytes against `expected_hash` and decode its
/// key fields (supports pre-merge through Amsterdam/EIP-7928 + EIP-7843 headers).
pub fn verify_rlp_header(rlp: &[u8], expected_hash: B256) -> Result<VerifiedExecutionHeader, String> {
    let actual = keccak256(rlp);
    if actual != expected_hash {
        return Err(format!("header hash mismatch: got {actual}, expected {expected_hash}"));
    }
    let bad = |e: alloy_rlp::Error| format!("header rlp: {e}");
    let mut b = rlp;
    let list = RlpHeader::decode(&mut b).map_err(bad)?;
    if !list.list || list.payload_length != b.len() {
        return Err("header rlp: not a single canonical list".into());
    }
    let mut rest = b;
    let mut fields: Vec<&[u8]> = Vec::with_capacity(23);
    while !rest.is_empty() {
        let h = RlpHeader::decode(&mut rest).map_err(bad)?;
        if h.list || h.payload_length > rest.len() {
            return Err("header rlp: unexpected field".into());
        }
        fields.push(&rest[..h.payload_length]);
        rest = &rest[h.payload_length..];
    }
    if fields.len() < 15 {
        return Err(format!("header rlp: expected at least 15 fields, got {}", fields.len()));
    }
    let b256 = |idx: usize, name: &str| -> Result<B256, String> {
        let v = fields.get(idx).ok_or_else(|| format!("header rlp: missing {name}"))?;
        if v.len() != 32 {
            return Err(format!("header rlp: {name} len {} != 32", v.len()));
        }
        Ok(B256::from_slice(v))
    };
    let u64_field = |idx: usize, name: &str| -> Result<u64, String> {
        let v = fields.get(idx).ok_or_else(|| format!("header rlp: missing {name}"))?;
        if v.len() > 8 {
            return Err(format!("header rlp: {name} len {} > 8", v.len()));
        }
        if v.first() == Some(&0) {
            return Err(format!("header rlp: non-canonical leading zero in {name}"));
        }
        Ok(v.iter().fold(0u64, |acc, &x| (acc << 8) | x as u64))
    };

    let block_access_list_hash = if fields.len() > 21 {
        Some(b256(21, "block_access_list_hash")?)
    } else {
        None
    };
    let slot_number = if fields.len() > 22 {
        Some(u64_field(22, "slot_number")?)
    } else {
        None
    };

    Ok(VerifiedExecutionHeader {
        parent_hash: b256(0, "parent_hash")?,
        state_root: b256(3, "state_root")?,
        transactions_root: b256(4, "transactions_root")?,
        receipts_root: b256(5, "receipts_root")?,
        number: u64_field(8, "number")?,
        timestamp: u64_field(11, "timestamp")?,
        hash: expected_hash,
        block_access_list_hash,
        slot_number,
        rlp: rlp.to_vec(),
    })
}

/// Reconstruct the canonical Amsterdam RLP execution header from a Beacon API
/// `GET /eth/v1/beacon/execution_payload_envelopes/{id}` JSON response, verify
/// `keccak256(rlp) == expected_el_hash`, and verify `keccak256(raw_bal) ==
/// header.block_access_list_hash`.
pub fn verify_gloas_envelope(
    envelope_json: &[u8],
    expected_el_hash: B256,
) -> Result<VerifiedEnvelope, String> {
    verify_gloas_envelope_classified(envelope_json, Some(expected_el_hash)).map_err(|(_, e)| e)
}

/// Reconstruct and self-verify a Gloas `ExecutionPayloadEnvelope` JSON response
/// (such as `/eth/v1/beacon/execution_payload_envelopes/head`) against its own
/// `payload.block_hash` (`keccak256(rlp) == payload.block_hash` and
/// `keccak256(raw_bal) == header.block_access_list_hash`).
pub fn verify_unanchored_gloas_envelope(
    envelope_json: &[u8],
) -> Result<VerifiedEnvelope, String> {
    verify_gloas_envelope_classified(envelope_json, None).map_err(|(_, e)| e)
}

/// Internal variant returning `(claims_expected_hash, error_message)` on failure
/// so [`resolve_gloas_envelope_with`] avoids reparsing multi-MB JSON DOMs on
/// unrelated-block mismatches.
fn verify_gloas_envelope_classified(
    envelope_json: &[u8],
    expected_el_hash: Option<B256>,
) -> Result<VerifiedEnvelope, (bool, String)> {
    let env: EnvelopeResponse = match serde_json::from_slice(envelope_json) {
        Ok(e) => e,
        Err(e) => {
            let claims = expected_el_hash
                .is_none_or(|exp| claims_block_hash_light(envelope_json, exp));
            return Err((claims, format!("envelope json: {e}")));
        }
    };
    let msg = env.data.message;
    let p = msg.payload;

    let claimed_block_hash = parse_b256(&p.block_hash, "block_hash").map_err(|e| (false, e))?;
    if let Some(expected) = expected_el_hash {
        if claimed_block_hash != expected {
            return Err((
                false,
                format!(
                    "envelope: claimed block_hash {claimed_block_hash} != expected {expected}"
                ),
            ));
        }
    }

    let verify_rest = || -> Result<VerifiedEnvelope, String> {
        let parent_hash = parse_b256(&p.parent_hash, "parent_hash")?;
        let fee_recipient = parse_address(&p.fee_recipient, "fee_recipient")?;
        let state_root = parse_b256(&p.state_root, "state_root")?;
        let receipts_root = parse_b256(&p.receipts_root, "receipts_root")?;
        let logs_bloom = parse_bytes(&p.logs_bloom, "logs_bloom")?;
        if logs_bloom.len() != 256 {
            return Err(format!("envelope: logs_bloom len {} != 256", logs_bloom.len()));
        }
        let prev_randao = parse_b256(&p.prev_randao, "prev_randao")?;
        let number = parse_u64(&p.block_number, "block_number")?;
        let gas_limit = parse_u64(&p.gas_limit, "gas_limit")?;
        let gas_used = parse_u64(&p.gas_used, "gas_used")?;
        let timestamp = parse_u64(&p.timestamp, "timestamp")?;
        let extra_data = parse_bytes(&p.extra_data, "extra_data")?;
        let base_fee = parse_u256(&p.base_fee_per_gas, "base_fee_per_gas")?;
        let blob_gas_used = parse_u64(&p.blob_gas_used, "blob_gas_used")?;
        let excess_blob_gas = parse_u64(&p.excess_blob_gas, "excess_blob_gas")?;
        let slot_number = parse_u64(&p.slot_number, "slot_number")?;
        let beacon_block_root = parse_b256(&msg.beacon_block_root, "beacon_block_root")?;
        let parent_beacon_block_root =
            parse_b256(&msg.parent_beacon_block_root, "parent_beacon_block_root")?;

        let raw_bal = parse_bytes(&p.block_access_list, "block_access_list")?;
        let block_access_list_hash = keccak256(&raw_bal);

        // 1. Transactions root (ordered MPT over raw opaque tx bytes).
        let tx_bytes: Vec<Vec<u8>> = p
            .transactions
            .iter()
            .enumerate()
            .map(|(i, s)| parse_bytes(s, &format!("transactions[{i}]")))
            .collect::<Result<_, _>>()?;
        let transactions_root = ordered_trie_root(&tx_bytes);

        // 2. Withdrawals root (ordered MPT over RLP-encoded EIP-4895 withdrawals).
        let withdrawal_bytes: Vec<Vec<u8>> = p
            .withdrawals
            .iter()
            .enumerate()
            .map(|(i, w)| encode_withdrawal(w, i))
            .collect::<Result<_, _>>()?;
        let withdrawals_root = ordered_trie_root(&withdrawal_bytes);

        // 3. EIP-7685 requests hash.
        let requests_hash = compute_requests_hash(&msg.execution_requests)?;

        // 4. Canonical Amsterdam RLP execution header (23 fields).
        let rlp = encode_amsterdam_header(&AmsterdamHeader {
            parent_hash,
            ommers_hash: EMPTY_OMMERS_HASH,
            beneficiary: fee_recipient,
            state_root,
            transactions_root,
            receipts_root,
            logs_bloom: &logs_bloom,
            difficulty: U256::ZERO,
            number,
            gas_limit,
            gas_used,
            timestamp,
            extra_data: &extra_data,
            mix_hash: prev_randao,
            nonce: B64::ZERO,
            base_fee_per_gas: base_fee,
            withdrawals_root,
            blob_gas_used,
            excess_blob_gas,
            parent_beacon_block_root,
            requests_hash,
            block_access_list_hash,
            slot_number,
        });

        let header = verify_rlp_header(&rlp, claimed_block_hash)?;
        debug_assert_eq!(header.block_access_list_hash, Some(block_access_list_hash));
        Ok(VerifiedEnvelope { header, raw_bal, beacon_block_root, parent_beacon_block_root })
    };

    verify_rest().map_err(|e| (true, e))
}

struct AmsterdamHeader<'a> {
    parent_hash: B256,
    ommers_hash: B256,
    beneficiary: Address,
    state_root: B256,
    transactions_root: B256,
    receipts_root: B256,
    logs_bloom: &'a [u8],
    difficulty: U256,
    number: u64,
    gas_limit: u64,
    gas_used: u64,
    timestamp: u64,
    extra_data: &'a [u8],
    mix_hash: B256,
    nonce: B64,
    base_fee_per_gas: U256,
    withdrawals_root: B256,
    blob_gas_used: u64,
    excess_blob_gas: u64,
    parent_beacon_block_root: B256,
    requests_hash: B256,
    block_access_list_hash: B256,
    slot_number: u64,
}

fn encode_amsterdam_header(h: &AmsterdamHeader<'_>) -> Vec<u8> {
    let mut payload = Vec::with_capacity(640);
    h.parent_hash.encode(&mut payload);
    h.ommers_hash.encode(&mut payload);
    h.beneficiary.encode(&mut payload);
    h.state_root.encode(&mut payload);
    h.transactions_root.encode(&mut payload);
    h.receipts_root.encode(&mut payload);
    h.logs_bloom.encode(&mut payload);
    h.difficulty.encode(&mut payload);
    h.number.encode(&mut payload);
    h.gas_limit.encode(&mut payload);
    h.gas_used.encode(&mut payload);
    h.timestamp.encode(&mut payload);
    h.extra_data.encode(&mut payload);
    h.mix_hash.encode(&mut payload);
    h.nonce.encode(&mut payload);
    h.base_fee_per_gas.encode(&mut payload);
    h.withdrawals_root.encode(&mut payload);
    h.blob_gas_used.encode(&mut payload);
    h.excess_blob_gas.encode(&mut payload);
    h.parent_beacon_block_root.encode(&mut payload);
    h.requests_hash.encode(&mut payload);
    h.block_access_list_hash.encode(&mut payload);
    h.slot_number.encode(&mut payload);

    let mut out = Vec::with_capacity(payload.len() + 4);
    RlpHeader { list: true, payload_length: payload.len() }.encode(&mut out);
    out.extend_from_slice(&payload);
    out
}

fn ordered_trie_root(items: &[Vec<u8>]) -> B256 {
    if items.is_empty() {
        return EMPTY_ROOT_HASH;
    }
    let mut keyed: Vec<(Nibbles, &[u8])> = items
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let mut k = Vec::with_capacity(8);
            (i as u64).encode(&mut k);
            (Nibbles::unpack(&k), v.as_slice())
        })
        .collect();
    keyed.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let mut hb = HashBuilder::default();
    for (k, v) in keyed {
        hb.add_leaf(k, v);
    }
    hb.root()
}

fn encode_withdrawal(w: &WithdrawalJson, idx: usize) -> Result<Vec<u8>, String> {
    let index = parse_u64(&w.index, &format!("withdrawals[{idx}].index"))?;
    let validator_index =
        parse_u64(&w.validator_index, &format!("withdrawals[{idx}].validator_index"))?;
    let address = parse_address(&w.address, &format!("withdrawals[{idx}].address"))?;
    let amount = parse_u64(&w.amount, &format!("withdrawals[{idx}].amount"))?;

    let mut payload = Vec::with_capacity(64);
    index.encode(&mut payload);
    validator_index.encode(&mut payload);
    address.encode(&mut payload);
    amount.encode(&mut payload);

    let mut out = Vec::with_capacity(payload.len() + 4);
    RlpHeader { list: true, payload_length: payload.len() }.encode(&mut out);
    out.extend_from_slice(&payload);
    Ok(out)
}

fn compute_requests_hash(reqs: &ExecutionRequestsJson) -> Result<B256, String> {
    let mut outer = Sha256::new();

    // Type 0x00: EIP-6110 deposit requests.
    if !reqs.deposits.is_empty() {
        let mut h = Sha256::new();
        h.update([0x00]);
        for (i, d) in reqs.deposits.iter().enumerate() {
            let pk = parse_fixed::<48>(&d.pubkey, &format!("deposits[{i}].pubkey"))?;
            let wc = parse_b256(&d.withdrawal_credentials, &format!("deposits[{i}].withdrawal_credentials"))?;
            let amt = parse_u64(&d.amount, &format!("deposits[{i}].amount"))?;
            let sig = parse_fixed::<96>(&d.signature, &format!("deposits[{i}].signature"))?;
            let idx = parse_u64(&d.index, &format!("deposits[{i}].index"))?;
            h.update(pk);
            h.update(wc.as_slice());
            h.update(amt.to_le_bytes());
            h.update(sig);
            h.update(idx.to_le_bytes());
        }
        outer.update(h.finalize());
    }

    // Type 0x01: EIP-7002 withdrawal requests (SSZ fixed-size: amount is LE).
    if !reqs.withdrawals.is_empty() {
        let mut h = Sha256::new();
        h.update([0x01]);
        for (i, w) in reqs.withdrawals.iter().enumerate() {
            let src = parse_address(&w.source_address, &format!("withdrawal_reqs[{i}].source_address"))?;
            let pk = parse_fixed::<48>(&w.validator_pubkey, &format!("withdrawal_reqs[{i}].validator_pubkey"))?;
            let amt = parse_u64(&w.amount, &format!("withdrawal_reqs[{i}].amount"))?;
            h.update(src.as_slice());
            h.update(pk);
            h.update(amt.to_le_bytes());
        }
        outer.update(h.finalize());
    }

    // Type 0x02: EIP-7251 consolidation requests.
    if !reqs.consolidations.is_empty() {
        let mut h = Sha256::new();
        h.update([0x02]);
        for (i, c) in reqs.consolidations.iter().enumerate() {
            let src = parse_address(&c.source_address, &format!("consolidations[{i}].source_address"))?;
            let spk = parse_fixed::<48>(&c.source_pubkey, &format!("consolidations[{i}].source_pubkey"))?;
            let tpk = parse_fixed::<48>(&c.target_pubkey, &format!("consolidations[{i}].target_pubkey"))?;
            h.update(src.as_slice());
            h.update(spk);
            h.update(tpk);
        }
        outer.update(h.finalize());
    }

    // Type 0x03: EIP-8282 builder deposit requests (SSZ fixed-size: amount is LE).
    if !reqs.builder_deposits.is_empty() {
        let mut h = Sha256::new();
        h.update([0x03]);
        for (i, d) in reqs.builder_deposits.iter().enumerate() {
            let pk = parse_fixed::<48>(&d.pubkey, &format!("builder_deposits[{i}].pubkey"))?;
            let wc = parse_b256(
                &d.withdrawal_credentials,
                &format!("builder_deposits[{i}].withdrawal_credentials"),
            )?;
            let amt = parse_u64(&d.amount, &format!("builder_deposits[{i}].amount"))?;
            let sig = parse_fixed::<96>(&d.signature, &format!("builder_deposits[{i}].signature"))?;
            h.update(pk);
            h.update(wc.as_slice());
            h.update(amt.to_le_bytes());
            h.update(sig);
        }
        outer.update(h.finalize());
    }

    // Type 0x04: EIP-8282 builder exit requests.
    if !reqs.builder_exits.is_empty() {
        let mut h = Sha256::new();
        h.update([0x04]);
        for (i, e) in reqs.builder_exits.iter().enumerate() {
            let src = parse_address(&e.source_address, &format!("builder_exits[{i}].source_address"))?;
            let pk = parse_fixed::<48>(&e.pubkey, &format!("builder_exits[{i}].pubkey"))?;
            h.update(src.as_slice());
            h.update(pk);
        }
        outer.update(h.finalize());
    }

    Ok(B256::from_slice(&outer.finalize()))
}

/// Resolve a Gloas execution block hash by walking backward from
/// `start_beacon_root` across any skipped or withheld/`EMPTY` payload slots.
///
/// `fetch_envelope(root)` returns `Ok(Some(json))` when that beacon block
/// carried a payload envelope, `Ok(None)` when the slot had no payload (404 /
/// withheld), or `Err(...)` on transport failure.
/// `fetch_parent_root(root)` returns the `parent_root` of that beacon block.
///
/// If an envelope claims `payload.block_hash == expected_el_hash` (or
/// `beacon_block_root != root`) and fails verification, that error is returned
/// immediately instead of being swallowed and masked as "not found".
pub fn resolve_gloas_envelope_with(
    start_beacon_root: B256,
    expected_el_hash: B256,
    max_walk: usize,
    mut fetch_envelope: impl FnMut(B256) -> Result<Option<Vec<u8>>, String>,
    mut fetch_parent_root: impl FnMut(B256) -> Result<B256, String>,
) -> Result<VerifiedEnvelope, String> {
    let mut root = start_beacon_root;
    for step in 0..=max_walk {
        if let Some(bytes) = fetch_envelope(root)? {
            match verify_gloas_envelope_classified(&bytes, Some(expected_el_hash)) {
                Ok(verified) => {
                    if verified.beacon_block_root != root {
                        return Err(format!(
                            "envelope beacon_block_root {:#x} != fetched root {root:#x}",
                            verified.beacon_block_root
                        ));
                    }
                    return Ok(verified);
                }
                Err((claims_expected, err)) => {
                    // Only keep walking if this envelope belongs to a *different*
                    // execution block hash (e.g., an unrelated payload); if it
                    // claims `expected_el_hash` and failed verification (e.g. a
                    // tampered BAL or header reconstruction mismatch), surface
                    // the error immediately.
                    if claims_expected {
                        return Err(err);
                    }
                }
            }
        }
        if step == max_walk {
            break;
        }
        root = fetch_parent_root(root)?;
    }
    Err(format!(
        "gloas envelope for el_hash {expected_el_hash:#x} not found within {max_walk} beacon ancestors of {start_beacon_root:#x}"
    ))
}

#[derive(Deserialize)]
struct EnvelopeBlockHashOnly {
    data: Option<SignedEnvelopeHashOnly>,
}
#[derive(Deserialize)]
struct SignedEnvelopeHashOnly {
    message: Option<EnvelopeMessageHashOnly>,
}
#[derive(Deserialize)]
struct EnvelopeMessageHashOnly {
    payload: Option<PayloadHashOnly>,
}
#[derive(Deserialize)]
struct PayloadHashOnly {
    block_hash: Option<String>,
}

fn claims_block_hash_light(envelope_json: &[u8], expected: B256) -> bool {
    let Ok(v) = serde_json::from_slice::<EnvelopeBlockHashOnly>(envelope_json) else {
        return false;
    };
    v.data
        .and_then(|d| d.message)
        .and_then(|m| m.payload)
        .and_then(|p| p.block_hash)
        .and_then(|s| s.parse::<B256>().ok())
        == Some(expected)
}

fn parse_bytes(s: &str, name: &str) -> Result<Vec<u8>, String> {
    let raw = s.strip_prefix("0x").unwrap_or(s);
    hex::decode(raw).map_err(|e| format!("envelope {name}: {e}"))
}

fn parse_fixed<const N: usize>(s: &str, name: &str) -> Result<[u8; N], String> {
    let v = parse_bytes(s, name)?;
    v.try_into().map_err(|v: Vec<u8>| format!("envelope {name}: len {} != {N}", v.len()))
}

fn parse_b256(s: &str, name: &str) -> Result<B256, String> {
    Ok(B256::from(parse_fixed::<32>(s, name)?))
}

fn parse_address(s: &str, name: &str) -> Result<Address, String> {
    Ok(Address::from(parse_fixed::<20>(s, name)?))
}

fn parse_u64(s: &str, name: &str) -> Result<u64, String> {
    if let Some(hex_s) = s.strip_prefix("0x") {
        u64::from_str_radix(hex_s, 16).map_err(|e| format!("envelope {name}: {e}"))
    } else {
        s.parse().map_err(|e| format!("envelope {name}: {e}"))
    }
}

fn parse_u256(s: &str, name: &str) -> Result<U256, String> {
    if let Some(hex_s) = s.strip_prefix("0x") {
        U256::from_str_radix(hex_s, 16).map_err(|e| format!("envelope {name}: {e}"))
    } else {
        U256::from_str_radix(s, 10).map_err(|e| format!("envelope {name}: {e}"))
    }
}

#[derive(Deserialize)]
struct EnvelopeResponse {
    data: SignedEnvelopeJson,
}

#[derive(Deserialize)]
struct SignedEnvelopeJson {
    message: EnvelopeMessageJson,
}

#[derive(Deserialize)]
struct EnvelopeMessageJson {
    payload: PayloadJson,
    #[serde(default)]
    execution_requests: ExecutionRequestsJson,
    beacon_block_root: String,
    parent_beacon_block_root: String,
}

#[derive(Deserialize)]
struct PayloadJson {
    parent_hash: String,
    fee_recipient: String,
    state_root: String,
    receipts_root: String,
    logs_bloom: String,
    prev_randao: String,
    block_number: String,
    gas_limit: String,
    gas_used: String,
    timestamp: String,
    extra_data: String,
    base_fee_per_gas: String,
    block_hash: String,
    transactions: Vec<String>,
    withdrawals: Vec<WithdrawalJson>,
    blob_gas_used: String,
    excess_blob_gas: String,
    block_access_list: String,
    slot_number: String,
}

#[derive(Deserialize)]
struct WithdrawalJson {
    index: String,
    validator_index: String,
    address: String,
    amount: String,
}

#[derive(Default, Deserialize)]
struct ExecutionRequestsJson {
    #[serde(default)]
    deposits: Vec<DepositReqJson>,
    #[serde(default)]
    withdrawals: Vec<WithdrawalReqJson>,
    #[serde(default)]
    consolidations: Vec<ConsolidationReqJson>,
    #[serde(default)]
    builder_deposits: Vec<BuilderDepositReqJson>,
    #[serde(default)]
    builder_exits: Vec<BuilderExitReqJson>,
}

#[derive(Deserialize)]
struct DepositReqJson {
    pubkey: String,
    withdrawal_credentials: String,
    amount: String,
    signature: String,
    index: String,
}

#[derive(Deserialize)]
struct WithdrawalReqJson {
    source_address: String,
    validator_pubkey: String,
    amount: String,
}

#[derive(Deserialize)]
struct ConsolidationReqJson {
    source_address: String,
    source_pubkey: String,
    target_pubkey: String,
}

#[derive(Deserialize)]
struct BuilderDepositReqJson {
    pubkey: String,
    withdrawal_credentials: String,
    amount: String,
    signature: String,
}

#[derive(Deserialize)]
struct BuilderExitReqJson {
    source_address: String,
    pubkey: String,
}
