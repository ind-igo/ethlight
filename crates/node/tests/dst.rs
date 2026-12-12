//! Seeded Deterministic Simulation Testing (DST) harness for `ethlight`.
//!
//! FoundationDB / TigerBeetle-style deterministic simulation that hammers the
//! entire `ethlight` stack (`bootstrap`, `packs`, `nvme`, `tiered`, `state`,
//! `ingest`, `http`, `ethlight-head`, `ethlight-tile`) under seeded PRNG faults:
//! - Multi-fork Ethereum execution world (`WorldOracle`) with EOAs, contracts,
//!   bytecode deploys/rotations, storage inserts/updates/deletes, `D0 -> D1`
//!   depth resplits (`> 512` leaves), EIP-161/6780/7702 edge cases, read-only
//!   BAL entries, skipped slots, withheld/`EMPTY` slots, unfinalized reorgs,
//!   sync-committee period crossings, and misaligned finality advancements.
//! - Fault-injecting `SimObjectStore` (transient read/write errors, orphan pack
//!   timeouts, ambiguous `manifest.json` CAS timeout + retry-412 recovery, and
//!   competing zombie-writer split-brain fencing).
//! - Fault-injecting `SimBeaconSource` + `SimHeadTracker`.
//! - Pinned `Arc<ReadView>` snapshot isolation across epoch flushes, contract
//!   resplits, and GC pack deletions (zero false 404s!).
//! - Crash + restart simulation with corrupt `pinned.idx` / `pinned.db`, wiped
//!   NVMe, and warm NVMe, plus >300-slot forward catch-up.
//! - Full post-run `verify_snapshot` against `WorldOracle`.
//!
//! Reproducing any failure:
//! ```text
//! DST_SEED=<seed> cargo test --offline -p ethlight --test dst -- --nocapture
//! ```

use alloy_eip7928::{
    AccountChanges, BalanceChange, BlockAccessIndex, CodeChange, NonceChange, SlotChanges,
    StorageChange,
};
use alloy_primitives::{fixed_bytes, keccak256, Address, Bytes, B256, B64, KECCAK256_EMPTY, U256};
use alloy_rlp::{Decodable, Encodable, Header as RlpHeader};
use alloy_trie::{HashBuilder, Nibbles, TrieAccount, EMPTY_ROOT_HASH};
use ethlight::bootstrap::{export_snapshot, verify_snapshot, MemSnapshotSource, SnapshotAccount};
use ethlight::http::{
    handle_request, CACHE_IMMUTABLE, CACHE_NO_STORE, CONTENT_TYPE_JSON, CONTENT_TYPE_OCTET_STREAM,
};
use ethlight::ingest::{BeaconSource, HeadTracker, IngestError, Ingestor};
use ethlight::nvme::NvmeTier;
use ethlight::packs::{Manifest, PackStore, MANIFEST_KEY};
use ethlight::state::{NodeState, HealthStatus, ReadView};
use ethlight::store::{
    FinalizedBackend, MemObjectStore, ObjectBytes, ObjectStore, StoreError,
};
use ethlight::tiered::TieredBackend;
use ethlight::trie_util::TARGET_STORAGE_LEAVES_PER_BUCKET;
use ethlight::{OriginConfig, PackDepth};
use ethlight_head::{
    verify_gloas_envelope, ExecutionRef, FinalityAdvance as HeadFinalityAdvance,
    OptimisticAdvance as HeadOptimisticAdvance,
};
use ethlight_tile::{build, check, read, BuildError, Cache, Outcome, MAX_TILE};
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;
use tempfile::tempdir;

const SLOTS_PER_SYNC_COMMITTEE_PERIOD: u64 = 8_192;
const EMPTY_OMMERS_HASH: B256 =
    fixed_bytes!("1dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347");

// ============================================================================
// 1. Deterministic PRNG (SplitMix64 + Xorshift64*) & Env Configuration
// ============================================================================

#[derive(Debug, Clone)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        // SplitMix64 seeding guarantees non-zero state and full bit dispersion even for seed=0.
        let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        Self { state: if z == 0 { 0xd1b5_4a32_d192_ed03 } else { z } }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        assert!(bound > 0);
        (self.next_u64() % (bound as u64)) as usize
    }

    fn gen_range_u64(&mut self, lo: u64, hi_inclusive: u64) -> u64 {
        assert!(lo <= hi_inclusive);
        let span = hi_inclusive - lo;
        if span == u64::MAX {
            self.next_u64()
        } else {
            lo + (self.next_u64() % (span + 1))
        }
    }

    fn gen_range_usize(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        self.gen_range_u64(lo as u64, hi_inclusive as u64) as usize
    }

    fn chance(&mut self, pct: u8) -> bool {
        if pct == 0 {
            return false;
        }
        if pct >= 100 {
            return true;
        }
        (self.next_u64() % 100) < (pct as u64)
    }

    fn next_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let mut i = 0;
        while i < len {
            let v = self.next_u64().to_le_bytes();
            let take = (len - i).min(8);
            out[i..i + take].copy_from_slice(&v[..take]);
            i += take;
        }
        out
    }
}

fn parse_env_seed() -> Option<u64> {
    let raw = std::env::var("DST_SEED").ok()?;
    let trimmed = raw.trim();
    if let Some(hex_s) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
        Some(u64::from_str_radix(hex_s, 16).expect("invalid hex DST_SEED"))
    } else {
        Some(trimmed.parse::<u64>().expect("invalid decimal DST_SEED"))
    }
}

fn parse_env_steps(default_steps: usize) -> usize {
    match std::env::var("DST_STEPS") {
        Ok(raw) => raw.trim().parse::<usize>().expect("invalid DST_STEPS"),
        Err(_) => default_steps,
    }
}

fn hex_b256(h: B256) -> String {
    format!("{h:x}")
}

fn path_segment(p: &Nibbles) -> String {
    if p.is_empty() {
        "-".to_owned()
    } else {
        p.iter().map(|n| format!("{n:x}")).collect()
    }
}

fn encode_bal(accounts: &[AccountChanges]) -> Vec<u8> {
    let mut out = Vec::new();
    alloy_rlp::encode_list(accounts, &mut out);
    out
}

fn bai(i: u64) -> BlockAccessIndex {
    BlockAccessIndex::new(i)
}

/// Encode a canonical 23-field Amsterdam RLP execution header (valid for
/// `ethlight_head::verify_rlp_header`) + matching Gloas `ExecutionPayloadEnvelope` JSON
/// (valid for `ethlight_head::verify_gloas_envelope`).
fn build_amsterdam_header_and_envelope(
    number: u64,
    parent_hash: B256,
    state_root: B256,
    slot_number: u64,
    raw_bal: &[u8],
    beacon_block_root: B256,
    parent_beacon_block_root: B256,
) -> (B256, Bytes, Bytes) {
    let bal_hash = keccak256(raw_bal);
    let requests_hash = B256::from_slice(&Sha256::new().finalize());
    let logs_bloom = [0u8; 256];
    let extra_data: &[u8] = b"ethlight-dst";
    let timestamp = 1_700_000_000u64.saturating_add(slot_number.saturating_mul(12));

    let mut payload = Vec::with_capacity(640);
    parent_hash.encode(&mut payload);
    EMPTY_OMMERS_HASH.encode(&mut payload);
    Address::ZERO.encode(&mut payload);
    state_root.encode(&mut payload);
    EMPTY_ROOT_HASH.encode(&mut payload);
    EMPTY_ROOT_HASH.encode(&mut payload);
    logs_bloom.as_slice().encode(&mut payload);
    U256::ZERO.encode(&mut payload);
    number.encode(&mut payload);
    30_000_000u64.encode(&mut payload);
    21_000u64.encode(&mut payload);
    timestamp.encode(&mut payload);
    extra_data.encode(&mut payload);
    B256::ZERO.encode(&mut payload);
    B64::ZERO.encode(&mut payload);
    U256::from(1_000_000_000u64).encode(&mut payload);
    EMPTY_ROOT_HASH.encode(&mut payload);
    0u64.encode(&mut payload);
    0u64.encode(&mut payload);
    parent_beacon_block_root.encode(&mut payload);
    requests_hash.encode(&mut payload);
    bal_hash.encode(&mut payload);
    slot_number.encode(&mut payload);

    let mut rlp = Vec::with_capacity(payload.len() + 4);
    RlpHeader { list: true, payload_length: payload.len() }.encode(&mut rlp);
    rlp.extend_from_slice(&payload);
    let block_hash = keccak256(&rlp);

    let json = serde_json::json!({
        "data": {
            "message": {
                "payload": {
                    "parent_hash": format!("{parent_hash:#x}"),
                    "fee_recipient": format!("{:#x}", Address::ZERO),
                    "state_root": format!("{state_root:#x}"),
                    "receipts_root": format!("{EMPTY_ROOT_HASH:#x}"),
                    "logs_bloom": format!("0x{}", hex::encode(logs_bloom)),
                    "prev_randao": format!("{:#x}", B256::ZERO),
                    "block_number": number.to_string(),
                    "gas_limit": "30000000",
                    "gas_used": "21000",
                    "timestamp": timestamp.to_string(),
                    "extra_data": format!("0x{}", hex::encode(extra_data)),
                    "base_fee_per_gas": "1000000000",
                    "block_hash": format!("{block_hash:#x}"),
                    "transactions": [],
                    "withdrawals": [],
                    "blob_gas_used": "0",
                    "excess_blob_gas": "0",
                    "block_access_list": format!("0x{}", hex::encode(raw_bal)),
                    "slot_number": slot_number.to_string()
                },
                "execution_requests": {},
                "beacon_block_root": format!("{beacon_block_root:#x}"),
                "parent_beacon_block_root": format!("{parent_beacon_block_root:#x}")
            }
        }
    });
    let json_bytes = Bytes::from(serde_json::to_vec(&json).unwrap());

    // Self-check every generated envelope passes real ethlight-head cryptographic reconstruction.
    let verified = verify_gloas_envelope(&json_bytes, block_hash)
        .expect("DST oracle must generate valid Gloas envelopes");
    assert_eq!(verified.header.rlp, rlp);
    assert_eq!(verified.header.slot_number, Some(slot_number));

    (block_hash, Bytes::from(rlp), json_bytes)
}

// ============================================================================
// 2. Ground-Truth WorldOracle
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
struct OracleAccount {
    nonce: u64,
    balance: U256,
    code_hash: B256,
    /// Non-zero storage slots keyed by raw U256 slot.
    storage: BTreeMap<U256, U256>,
    /// Cached canonical MPT storage root for `storage`.
    storage_root: B256,
}

impl OracleAccount {
    fn empty() -> Self {
        Self {
            nonce: 0,
            balance: U256::ZERO,
            code_hash: KECCAK256_EMPTY,
            storage: BTreeMap::new(),
            storage_root: EMPTY_ROOT_HASH,
        }
    }

    fn is_eip161_empty(&self) -> bool {
        self.nonce == 0
            && self.balance.is_zero()
            && self.code_hash == KECCAK256_EMPTY
            && self.storage.is_empty()
    }

    fn recompute_storage_root(&mut self) -> B256 {
        if self.storage.is_empty() {
            self.storage_root = EMPTY_ROOT_HASH;
            return EMPTY_ROOT_HASH;
        }
        let mut hashed: Vec<(Nibbles, Vec<u8>)> = self
            .storage
            .iter()
            .filter(|(_, v)| !v.is_zero())
            .map(|(&slot, &val)| {
                (Nibbles::unpack(keccak256(B256::from(slot))), alloy_rlp::encode(val))
            })
            .collect();
        hashed.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut hb = HashBuilder::default();
        for (k, v) in &hashed {
            hb.add_leaf(*k, v);
        }
        let root = hb.root();
        self.storage_root = root;
        root
    }

    fn to_trie_account(&self) -> TrieAccount {
        TrieAccount {
            nonce: self.nonce,
            balance: self.balance,
            storage_root: self.storage_root,
            code_hash: self.code_hash,
        }
    }
}

#[derive(Debug, Clone)]
struct WorldState {
    accounts: BTreeMap<Address, OracleAccount>,
    bytecodes: BTreeMap<B256, Bytes>,
}

impl WorldState {
    fn new() -> Self {
        Self { accounts: BTreeMap::new(), bytecodes: BTreeMap::new() }
    }

    fn compute_state_root(&self) -> B256 {
        if self.accounts.is_empty() {
            return EMPTY_ROOT_HASH;
        }
        let mut hashed: Vec<(Nibbles, Vec<u8>)> = self
            .accounts
            .iter()
            .map(|(&addr, acc)| {
                (Nibbles::unpack(keccak256(addr)), alloy_rlp::encode(acc.to_trie_account()))
            })
            .collect();
        hashed.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut hb = HashBuilder::default();
        for (k, v) in &hashed {
            hb.add_leaf(*k, v);
        }
        hb.root()
    }

    fn non_empty_storage_contracts(&self) -> usize {
        self.accounts.values().filter(|a| a.storage_root != EMPTY_ROOT_HASH).count()
    }

    /// Independently apply an EIP-7928 BAL to a clone of `self`, following exact
    /// Yellow Paper + EIP-7928 + EIP-161/6780/7702 semantics.
    fn apply_bal(&self, bal: &[AccountChanges]) -> (WorldState, B256) {
        let mut next = self.clone();
        for ac in bal {
            if !ac.has_changes() {
                continue;
            }
            let bal_opt = ac
                .balance_changes
                .iter()
                .max_by_key(|c| c.block_access_index)
                .map(|c| c.post_balance);
            let nonce_opt = ac
                .nonce_changes
                .iter()
                .max_by_key(|c| c.block_access_index)
                .map(|c| c.new_nonce);
            let code_opt = ac
                .code_changes
                .iter()
                .max_by_key(|c| c.block_access_index)
                .map(|c| (c.code_hash(), c.new_code().clone()));

            let mut slot_writes: Vec<(U256, U256)> = Vec::new();
            for sc in &ac.storage_changes {
                if let Some(last) = sc.changes.iter().max_by_key(|c| c.block_access_index) {
                    slot_writes.push((sc.slot, last.new_value));
                }
            }

            if bal_opt.is_none()
                && nonce_opt.is_none()
                && code_opt.is_none()
                && slot_writes.is_empty()
            {
                continue;
            }

            let mut acc = next.accounts.get(&ac.address).cloned().unwrap_or_else(OracleAccount::empty);
            if let Some(b) = bal_opt {
                acc.balance = b;
            }
            if let Some(n) = nonce_opt {
                acc.nonce = n;
            }
            if let Some((ch, code)) = code_opt {
                acc.code_hash = ch;
                if !code.is_empty() {
                    next.bytecodes.insert(ch, code);
                }
            }
            if !slot_writes.is_empty() {
                for (slot, val) in slot_writes {
                    if val.is_zero() {
                        acc.storage.remove(&slot);
                    } else {
                        acc.storage.insert(slot, val);
                    }
                }
                acc.recompute_storage_root();
            }

            if acc.is_eip161_empty() {
                next.accounts.remove(&ac.address);
            } else {
                next.accounts.insert(ac.address, acc);
            }
        }
        let root = next.compute_state_root();
        (next, root)
    }

    fn to_mem_snapshot_source(
        &self,
        block_number: u64,
        raw_header: Bytes,
        state_root: B256,
    ) -> MemSnapshotSource {
        let mut src = MemSnapshotSource::new(block_number, raw_header);
        src.state_root = state_root;
        for (&addr, acc) in &self.accounts {
            let owner = keccak256(addr);
            src.insert_account(
                owner,
                SnapshotAccount {
                    nonce: acc.nonce,
                    balance: acc.balance,
                    code_hash: acc.code_hash,
                },
            );
            for (&slot, &val) in &acc.storage {
                src.insert_storage(owner, keccak256(B256::from(slot)), val);
            }
        }
        for (&ch, code) in &self.bytecodes {
            if !code.is_empty() {
                src.bytecodes.insert(ch, code.clone());
            }
        }
        src
    }
}

#[derive(Debug, Clone)]
struct OracleBlock {
    number: u64,
    hash: B256,
    #[allow(dead_code)]
    parent_hash: B256,
    state_root: B256,
    bal_hash: B256,
    raw_header: Bytes,
    raw_bal: Bytes,
    slot: u64,
    beacon_root: B256,
    state: WorldState,
}

struct WorldOracle {
    rng: Rng,
    eoa_pool: Vec<Address>,
    contract_pool: Vec<Address>,
    /// Designated hot contract that grows past `TARGET_STORAGE_LEAVES_PER_BUCKET` (`512`) -> `D0 -> D1`.
    resplit_contract: Address,
    /// Secondary resplit contract for multi-resplit / pinned-view tests.
    second_resplit_contract: Address,
    /// Read-only probe address (never funded, only appears in `storage_reads`).
    readonly_probe_addr: Address,
    blocks: HashMap<B256, OracleBlock>,
    /// Canonical EL block hashes in ascending order (`[0]` = genesis).
    canonical_chain: Vec<B256>,
    /// Index into `canonical_chain` of the beacon-finalized EL block.
    finalized_idx: usize,
    /// Latest canonical beacon block slot & root (may be an `EMPTY` slot ahead of tip EL).
    tip_beacon_slot: u64,
    tip_beacon_root: B256,
    /// Next attested slot announced in optimistic/finality updates (strictly monotonic).
    last_announced_att_slot: u64,
    /// Slot & beacon root of the finalized EL block.
    fin_beacon_slot: u64,
    fin_beacon_root: B256,
    /// Next fresh slot index counter for generating synthetic slot values on the resplit contract.
    resplit_slot_cursor: u64,
    /// Counter for deterministic unique beacon roots.
    beacon_seq: u64,
}

impl WorldOracle {
    fn new(seed: u64, base_slot: u64) -> (Self, MemSnapshotSource, SimBeaconSource) {
        let mut rng = Rng::new(seed ^ 0x51a7_e000_0000_0001);

        let eoa_pool: Vec<Address> = (0u8..12)
            .map(|i| {
                let mut raw = [0u8; 20];
                raw[0] = 0x10;
                raw[1] = i;
                raw[12..20].copy_from_slice(&rng.next_u64().to_be_bytes());
                Address::from(raw)
            })
            .collect();
        let contract_pool: Vec<Address> = (0u8..8)
            .map(|i| {
                let mut raw = [0u8; 20];
                raw[0] = 0x20;
                raw[1] = i;
                raw[12..20].copy_from_slice(&rng.next_u64().to_be_bytes());
                Address::from(raw)
            })
            .collect();
        let resplit_contract = contract_pool[0];
        let second_resplit_contract = contract_pool[1];
        let readonly_probe_addr = Address::repeat_byte(0xfd);

        // Build rich initial genesis WorldState (8 EOAs + 4 contracts with slots & bytecodes).
        let mut genesis_state = WorldState::new();
        for &eoa in &eoa_pool[..8] {
            let mut acc = OracleAccount::empty();
            acc.nonce = rng.gen_range_u64(1, 5);
            acc.balance = U256::from(rng.gen_range_u64(1_000, 1_000_000));
            genesis_state.accounts.insert(eoa, acc);
        }
        for (idx, &c_addr) in contract_pool[..4].iter().enumerate() {
            let mut acc = OracleAccount::empty();
            acc.nonce = 1;
            acc.balance = U256::from(rng.gen_range_u64(500, 50_000));
            let mut code_vec = vec![0x60, 0x80, 0x60, 0x40, 0x52, idx as u8];
            code_vec.extend_from_slice(&rng.next_bytes(24));
            let code = Bytes::from(code_vec);
            let ch = keccak256(&code);
            acc.code_hash = ch;
            genesis_state.bytecodes.insert(ch, code);
            let init_slots = if c_addr == resplit_contract { 16 } else { 8 };
            for s in 1u64..=init_slots {
                acc.storage.insert(U256::from(s), U256::from(rng.gen_range_u64(1, 999_999)));
            }
            acc.recompute_storage_root();
            genesis_state.accounts.insert(c_addr, acc);
        }

        let genesis_state_root = genesis_state.compute_state_root();
        let empty_bal = encode_bal(&[]);
        let genesis_bal_hash = keccak256(&empty_bal);
        let genesis_beacon_root = keccak256([b"genesis-beacon".as_slice(), &seed.to_le_bytes()].concat());
        let (genesis_hash, genesis_raw_header, _) = build_amsterdam_header_and_envelope(
            0,
            B256::ZERO,
            genesis_state_root,
            base_slot,
            &empty_bal,
            genesis_beacon_root,
            B256::ZERO,
        );

        let genesis_source =
            genesis_state.to_mem_snapshot_source(0, genesis_raw_header.clone(), genesis_state_root);

        let genesis_block = OracleBlock {
            number: 0,
            hash: genesis_hash,
            parent_hash: B256::ZERO,
            state_root: genesis_state_root,
            bal_hash: genesis_bal_hash,
            raw_header: genesis_raw_header,
            raw_bal: Bytes::from(empty_bal),
            slot: base_slot,
            beacon_root: genesis_beacon_root,
            state: genesis_state,
        };

        let mut blocks = HashMap::new();
        blocks.insert(genesis_hash, genesis_block);

        let beacon = SimBeaconSource::new(seed ^ 0xbeac_0000_0000_0002);
        // Pre-populate sync-committee period updates for periods 0..=4.
        for p in 0u64..=4 {
            beacon.insert_period_update(
                p,
                serde_json::json!({
                    "version": "gloas",
                    "data": {
                        "attested_header": {
                            "beacon": {
                                "slot": (p * SLOTS_PER_SYNC_COMMITTEE_PERIOD + 5).to_string()
                            }
                        },
                        "period_marker": p
                    }
                }),
            );
        }

        let mut oracle = Self {
            rng,
            eoa_pool,
            contract_pool,
            resplit_contract,
            second_resplit_contract,
            readonly_probe_addr,
            blocks,
            canonical_chain: vec![genesis_hash],
            finalized_idx: 0,
            tip_beacon_slot: base_slot,
            tip_beacon_root: genesis_beacon_root,
            last_announced_att_slot: base_slot,
            fin_beacon_slot: base_slot,
            fin_beacon_root: genesis_beacon_root,
            resplit_slot_cursor: 17,
            beacon_seq: 1,
        };
        oracle.publish_heads(&beacon);
        (oracle, genesis_source, beacon)
    }

    fn next_beacon_root(&mut self, tag: &str) -> B256 {
        self.beacon_seq += 1;
        let mut buf = Vec::with_capacity(tag.len() + 16);
        buf.extend_from_slice(tag.as_bytes());
        buf.extend_from_slice(&self.beacon_seq.to_le_bytes());
        buf.extend_from_slice(&self.rng.next_u64().to_le_bytes());
        keccak256(buf)
    }

    fn tip_block(&self) -> &OracleBlock {
        let h = *self.canonical_chain.last().unwrap();
        &self.blocks[&h]
    }

    fn finalized_block(&self) -> &OracleBlock {
        let h = self.canonical_chain[self.finalized_idx];
        &self.blocks[&h]
    }

    fn block_by_hash(&self, hash: B256) -> &OracleBlock {
        &self.blocks[&hash]
    }

    fn unfinalized_len(&self) -> usize {
        self.canonical_chain.len().saturating_sub(1 + self.finalized_idx)
    }

    fn publish_heads(&mut self, beacon: &SimBeaconSource) {
        let tip = self.tip_block().clone();
        let fin = self.finalized_block().clone();
        let att_slot = self.tip_beacon_slot.saturating_add(1).max(self.last_announced_att_slot);
        self.last_announced_att_slot = att_slot;

        let fin_json = SimHeadTracker::encode_finality(
            self.fin_beacon_slot,
            self.fin_beacon_root,
            fin.hash,
            att_slot,
            self.tip_beacon_root,
            tip.hash,
        );
        let opt_json = SimHeadTracker::encode_optimistic(att_slot, self.tip_beacon_root, tip.hash);
        beacon.set_heads(fin_json, opt_json);
    }

    /// Generate a rich deterministic EIP-7928 BAL against `parent_state`.
    fn generate_random_bal(
        &mut self,
        parent_state: &WorldState,
        resplit_batch_slots: usize,
        resplit_target: Option<Address>,
    ) -> Vec<AccountChanges> {
        let mut by_addr: BTreeMap<Address, AccountChanges> = BTreeMap::new();

        // 1. Optional bulk slot insertion for contract depth resplit (`D0 -> D1`).
        if resplit_batch_slots > 0 {
            let target = resplit_target.unwrap_or(self.resplit_contract);
            let mut ac = AccountChanges::new(target);
            if !parent_state.accounts.contains_key(&target) {
                let code = Bytes::from(vec![0x60, 0x00, 0x60, 0x00, 0xf3]);
                ac = ac
                    .with_nonce_change(NonceChange::new(bai(1), 1))
                    .with_code_change(CodeChange::new(bai(1), code));
            }
            for _ in 0..resplit_batch_slots {
                let slot = U256::from(self.resplit_slot_cursor);
                self.resplit_slot_cursor += 1;
                let val = U256::from(self.rng.gen_range_u64(1, u64::MAX / 2));
                ac = ac.with_storage_change(SlotChanges::new(
                    slot,
                    vec![StorageChange::new(bai(2), val)],
                ));
            }
            by_addr.insert(target, ac);
        }

        // 2. Random EOA mutations (including multi-BAI ordering, EIP-161 deletion, EIP-7702 delegation).
        let eoa_ops = self.rng.gen_range_usize(1, 3);
        for _ in 0..eoa_ops {
            let eoa = self.eoa_pool[self.rng.next_usize(self.eoa_pool.len())];
            if by_addr.contains_key(&eoa) {
                continue;
            }
            let cur = parent_state.accounts.get(&eoa);
            let mode = self.rng.next_usize(10);
            let ac = match mode {
                // EIP-161 empty-account drain (or EIP-6780 create + selfdestruct in same block).
                0 => {
                    if let Some(a) = cur {
                        if a.nonce == 0 && a.code_hash == KECCAK256_EMPTY && a.storage.is_empty() {
                            AccountChanges::new(eoa)
                                .with_balance_change(BalanceChange::new(bai(3), U256::ZERO))
                        } else {
                            // Fund a fresh or existing EOA with out-of-order BAIs (including system idx 0).
                            let final_bal = U256::from(self.rng.gen_range_u64(1, 10_000_000));
                            AccountChanges::new(eoa)
                                .with_balance_change(BalanceChange::new(bai(5), final_bal))
                                .with_balance_change(BalanceChange::new(bai(0), U256::from(77u64)))
                                .with_nonce_change(NonceChange::new(bai(5), a.nonce + 1))
                        }
                    } else {
                        // EIP-6780 same-tx create & selfdestruct leaving empty account!
                        AccountChanges::new(eoa)
                            .with_balance_change(BalanceChange::new(bai(1), U256::from(500u64)))
                            .with_balance_change(BalanceChange::new(bai(2), U256::ZERO))
                            .with_nonce_change(NonceChange::new(bai(1), 1))
                            .with_nonce_change(NonceChange::new(bai(2), 0))
                            .with_code_change(CodeChange::new(
                                bai(1),
                                Bytes::from_static(&[0x60, 0x01, 0xff]),
                            ))
                            .with_code_change(CodeChange::new(bai(2), Bytes::new()))
                    }
                }
                // EIP-7702 delegation set or clear back to empty code.
                1 => {
                    let cur_nonce = cur.map_or(0, |a| a.nonce);
                    let has_code = cur.is_some_and(|a| a.code_hash != KECCAK256_EMPTY);
                    if has_code {
                        AccountChanges::new(eoa)
                            .with_nonce_change(NonceChange::new(bai(2), cur_nonce + 1))
                            .with_code_change(CodeChange::new(bai(2), Bytes::new()))
                    } else {
                        let mut del = vec![0xef, 0x01, 0x00];
                        del.extend_from_slice(self.contract_pool[0].as_slice());
                        AccountChanges::new(eoa)
                            .with_nonce_change(NonceChange::new(bai(2), cur_nonce + 1))
                            .with_code_change(CodeChange::new(bai(2), Bytes::from(del)))
                    }
                }
                // Zero-nonce funded EOA (can be EIP-161 drained later).
                2 if cur.is_none() => AccountChanges::new(eoa).with_balance_change(
                    BalanceChange::new(bai(1), U256::from(self.rng.gen_range_u64(1, 5_000))),
                ),
                // Normal EOA transfer + nonce bump with out-of-order BAIs.
                _ => {
                    let cur_nonce = cur.map_or(0, |a| a.nonce);
                    let mid_bal = U256::from(self.rng.gen_range_u64(10, 50_000));
                    let fin_bal = U256::from(self.rng.gen_range_u64(100, 9_000_000));
                    AccountChanges::new(eoa)
                        .with_balance_change(BalanceChange::new(bai(4), fin_bal))
                        .with_balance_change(BalanceChange::new(bai(1), mid_bal))
                        .with_nonce_change(NonceChange::new(bai(4), cur_nonce + 1))
                        .with_nonce_change(NonceChange::new(bai(1), cur_nonce))
                }
            };
            by_addr.insert(eoa, ac);
        }

        // 3. Random contract mutations (deploy/rotate code, insert/update/delete slots, empty contract).
        let contract_ops = self.rng.gen_range_usize(1, 3);
        for _ in 0..contract_ops {
            let c_addr = self.contract_pool[self.rng.next_usize(self.contract_pool.len())];
            if by_addr.contains_key(&c_addr) {
                continue;
            }
            let cur = parent_state.accounts.get(&c_addr);
            let mut ac = AccountChanges::new(c_addr);

            // Occasionally completely empty a small non-resplit contract's storage (exercises Case B!).
            if c_addr != self.resplit_contract
                && c_addr != self.second_resplit_contract
                && cur.is_some_and(|a| !a.storage.is_empty() && a.storage.len() <= 12)
                && self.rng.chance(12)
            {
                for &slot in cur.unwrap().storage.keys() {
                    ac = ac.with_storage_change(SlotChanges::new(
                        slot,
                        vec![StorageChange::new(bai(2), U256::ZERO)],
                    ));
                }
                by_addr.insert(c_addr, ac);
                continue;
            }

            // Occasionally deploy or rotate bytecode (with intermediate overwritten code at lower BAI!).
            if cur.is_none() || self.rng.chance(20) {
                let mut intermediate = vec![0x60, 0xfe];
                intermediate.extend_from_slice(&self.rng.next_bytes(10));
                let mut final_code = vec![0x60, 0x80, 0x60, 0x40];
                let extra_len = self.rng.gen_range_usize(12, 40);
                final_code.extend_from_slice(&self.rng.next_bytes(extra_len));
                let next_nonce = cur.map_or(1, |a| a.nonce + 1);
                ac = ac
                    .with_nonce_change(NonceChange::new(bai(1), next_nonce))
                    .with_code_change(CodeChange::new(bai(1), Bytes::from(intermediate)))
                    .with_code_change(CodeChange::new(bai(3), Bytes::from(final_code)));
            }

            // Mutate 1..=4 storage slots (insert, update, delete to zero, multi-BAI per slot).
            let mut touched_slots: HashSet<U256> = HashSet::new();
            let slot_ops = self.rng.gen_range_usize(1, 4);
            for _ in 0..slot_ops {
                let existing_keys: Vec<U256> =
                    cur.map(|a| a.storage.keys().copied().collect()).unwrap_or_default();
                let (slot, val) = if !existing_keys.is_empty() && self.rng.chance(40) {
                    let s = existing_keys[self.rng.next_usize(existing_keys.len())];
                    if self.rng.chance(40) {
                        (s, U256::ZERO) // delete slot!
                    } else {
                        (s, U256::from(self.rng.gen_range_u64(1, 10_000_000)))
                    }
                } else {
                    let s = U256::from(self.rng.gen_range_u64(1, 200));
                    (s, U256::from(self.rng.gen_range_u64(1, 10_000_000)))
                };
                if !touched_slots.insert(slot) {
                    continue;
                }
                // Exercise out-of-order BAIs within a slot.
                let changes = if self.rng.chance(30) {
                    vec![
                        StorageChange::new(bai(4), val),
                        StorageChange::new(bai(1), U256::from(12345u64)),
                    ]
                } else {
                    vec![StorageChange::new(bai(2), val)]
                };
                ac = ac.with_storage_change(SlotChanges::new(slot, changes));
            }
            by_addr.insert(c_addr, ac);
        }

        // 4. Read-only BAL entry (must leave state completely unchanged!).
        if self.rng.chance(50) && !by_addr.contains_key(&self.readonly_probe_addr) {
            by_addr.insert(
                self.readonly_probe_addr,
                AccountChanges::new(self.readonly_probe_addr)
                    .with_storage_read(U256::from(42u64))
                    .with_storage_read(U256::from(99u64)),
            );
        }

        by_addr.into_values().collect()
    }

    /// Produce a new canonical EL block on top of `canonical_chain.last()`, advancing
    /// the beacon slot by `1 + skipped_slots`.
    fn advance_block(
        &mut self,
        beacon: &SimBeaconSource,
        skipped_slots: u64,
        resplit_batch_slots: usize,
        resplit_target: Option<Address>,
    ) -> B256 {
        let parent = self.tip_block().clone();
        let bal = self.generate_random_bal(&parent.state, resplit_batch_slots, resplit_target);
        self.append_bal_block(beacon, &parent, bal, skipped_slots)
    }

    fn append_bal_block(
        &mut self,
        beacon: &SimBeaconSource,
        parent: &OracleBlock,
        bal: Vec<AccountChanges>,
        skipped_slots: u64,
    ) -> B256 {
        let (next_state, new_state_root) = parent.state.apply_bal(&bal);
        let raw_bal = encode_bal(&bal);
        let bal_hash = keccak256(&raw_bal);

        // Advance consecutively by `1 + skipped_slots` from `tip_beacon_slot`
        // (guaranteed strictly monotonic `att_slot = tip_beacon_slot + 1`).
        let slot = self.tip_beacon_slot + 1 + skipped_slots;
        let b_root = self.next_beacon_root("blk");
        let parent_b_root = self.tip_beacon_root;

        let (block_hash, raw_header, env_json) = build_amsterdam_header_and_envelope(
            parent.number + 1,
            parent.hash,
            new_state_root,
            slot,
            &raw_bal,
            b_root,
            parent_b_root,
        );

        beacon.insert_envelope_at_slot(slot, b_root, parent_b_root, env_json);

        let block = OracleBlock {
            number: parent.number + 1,
            hash: block_hash,
            parent_hash: parent.hash,
            state_root: new_state_root,
            bal_hash,
            raw_header,
            raw_bal: Bytes::from(raw_bal),
            slot,
            beacon_root: b_root,
            state: next_state,
        };
        self.blocks.insert(block_hash, block);
        self.canonical_chain.push(block_hash);
        self.tip_beacon_slot = slot;
        self.tip_beacon_root = b_root;
        self.publish_heads(beacon);
        block_hash
    }

    /// Advance the beacon chain by a withheld / `EMPTY` payload slot (beacon slot and
    /// `tip_beacon_root` advance, `el_hash` stays identical).
    fn advance_empty_payload_slot(&mut self, beacon: &SimBeaconSource, skipped_before: u64) {
        let slot = self.tip_beacon_slot + 1 + skipped_before;
        let b_root = self.next_beacon_root("empty");
        let parent_b_root = self.tip_beacon_root;
        beacon.insert_empty_slot_at(slot, b_root, parent_b_root);
        self.tip_beacon_slot = slot;
        self.tip_beacon_root = b_root;
        self.publish_heads(beacon);
    }

    /// Perform a canonical unfinalized reorg of depth `1..=8` (clamped so we NEVER reorg
    /// behind `finalized_idx`), optionally followed by `0..=4` new blocks on the new fork.
    fn reorg_unfinalized(&mut self, beacon: &SimBeaconSource) -> Option<usize> {
        let unfin = self.unfinalized_len();
        if unfin == 0 {
            return None;
        }
        let max_depth = unfin.min(8);
        let depth = self.rng.gen_range_usize(1, max_depth);
        let fork_idx = self.canonical_chain.len() - 1 - depth;
        assert!(fork_idx >= self.finalized_idx);

        let fork_block = self.blocks[&self.canonical_chain[fork_idx]].clone();
        // Remove orphaned canonical slot->root mappings above `fork_block.slot`.
        beacon.remove_slots_above(fork_block.slot);

        // Truncate canonical chain to `fork_idx`.
        self.canonical_chain.truncate(fork_idx + 1);

        // Keep `tip_beacon_slot` strictly monotonic (above any previously announced slot!),
        // while branching `parent_beacon_root` directly off `fork_block.beacon_root`.
        let next_base_slot = self.tip_beacon_slot.max(self.last_announced_att_slot);
        self.tip_beacon_slot = next_base_slot;
        self.tip_beacon_root = fork_block.beacon_root;

        // 20% chance of a 0-new-EL-block empty-fork reorg (exercises direct `reorg_to`),
        // 80% chance of 1..=3 new blocks on the competing fork.
        let new_len = if self.rng.chance(20) {
            0
        } else {
            self.rng.gen_range_usize(1, 3)
        };
        if new_len == 0 {
            self.advance_empty_payload_slot(beacon, 0);
        } else {
            for i in 0..new_len {
                let skipped = if i > 0 && self.rng.chance(30) { 1 } else { 0 };
                if i > 0 && self.rng.chance(25) {
                    self.advance_empty_payload_slot(beacon, 0);
                }
                self.advance_block(beacon, skipped, 0, None);
            }
        }
        Some(depth)
    }

    /// Advance beacon finality by `delta` blocks (clamped to `canonical_chain.len() - 1`).
    fn advance_finality(&mut self, beacon: &SimBeaconSource, delta: usize) -> usize {
        let max_idx = self.canonical_chain.len() - 1;
        let new_idx = (self.finalized_idx + delta).min(max_idx);
        let moved = new_idx - self.finalized_idx;
        if moved > 0 {
            self.finalized_idx = new_idx;
            let (fin_slot, fin_root) = {
                let fin = self.finalized_block();
                (fin.slot, fin.beacon_root)
            };
            self.fin_beacon_slot = fin_slot;
            self.fin_beacon_root = fin_root;
            self.publish_heads(beacon);
        }
        moved
    }
}

// ============================================================================
// 3. Fault-Injecting SimObjectStore (wrapping MemObjectStore)
// ============================================================================

#[derive(Debug, Clone, Default)]
struct StoreFaultConfig {
    enabled: bool,
    get_object_fail_pct: u8,
    get_range_fail_pct: u8,
    put_object_fail_pct: u8,
    put_conditional_fail_pct: u8,
    /// When `put_conditional(MANIFEST_KEY, ...)` succeeds, commit it to `MemObjectStore`
    /// AND then return either a transient `Backend` timeout or a retry-induced `412`!
    ambiguous_manifest_pct: u8,
    /// Deterministic one-shot override for testing exact ambiguous-manifest outcomes.
    force_next_manifest_ambiguous: Option<AmbiguousKind>,
    /// Skip injecting a fault on the immediate verify-GET after an ambiguous manifest commit
    /// so `PackStore::commit_manifest_cas` can observe its own landed bytes.
    skip_next_manifest_get_fault: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AmbiguousKind {
    BackendTimeout,
    Retry412,
}

#[derive(Debug, Clone, Default)]
struct StoreFaultStats {
    get_faults: u64,
    range_faults: u64,
    put_faults: u64,
    cond_faults: u64,
    orphan_put_faults: u64,
    ambiguous_timeouts: u64,
    ambiguous_412s: u64,
}

struct SimObjectStore {
    inner: MemObjectStore,
    faults: Mutex<(Rng, StoreFaultConfig, StoreFaultStats)>,
    deleted_packs: Mutex<HashSet<u32>>,
}

impl SimObjectStore {
    fn new(seed: u64) -> Self {
        Self {
            inner: MemObjectStore::new(),
            faults: Mutex::new((
                Rng::new(seed ^ 0x53_fa01_7000_0003),
                StoreFaultConfig::default(),
                StoreFaultStats::default(),
            )),
            deleted_packs: Mutex::new(HashSet::new()),
        }
    }

    fn set_faults(&self, cfg: StoreFaultConfig) {
        let mut g = self.faults.lock();
        g.1 = cfg;
    }

    fn pause_faults(&self) {
        self.faults.lock().1.enabled = false;
    }

    fn force_next_manifest_ambiguous(&self, kind: AmbiguousKind) {
        self.faults.lock().1.force_next_manifest_ambiguous = Some(kind);
    }

    fn stats(&self) -> StoreFaultStats {
        self.faults.lock().2.clone()
    }

    fn deleted_packs(&self) -> HashSet<u32> {
        self.deleted_packs.lock().clone()
    }

    fn inner(&self) -> &MemObjectStore {
        &self.inner
    }

    /// Simulate a competing zombie writer advancing `manifest.json` with a different body
    /// and a new ETag so any fenced writer must halt immediately on `PreconditionFailed`.
    fn inject_zombie_writer_manifest(&self) -> (Manifest, String) {
        let obj = self.inner.get_object(MANIFEST_KEY).expect("manifest.json must exist");
        let mut m: Manifest = serde_json::from_slice(&obj.bytes).expect("parse manifest.json");
        m.seq += 1;
        m.finalized_number += 1;
        m.finalized_hash = keccak256([b"zombie-writer-hash".as_slice(), &m.seq.to_le_bytes()].concat());
        m.finalized_state_root =
            keccak256([b"zombie-writer-root".as_slice(), &m.seq.to_le_bytes()].concat());
        let json = serde_json::to_vec_pretty(&m).unwrap();
        let etag = self.inner.put_object(MANIFEST_KEY, json).unwrap();
        (m, etag)
    }
}

fn parse_pack_id_from_key(key: &str) -> Option<u32> {
    let rest = key.strip_prefix("packs/")?.strip_suffix(".pack")?;
    u32::from_str_radix(rest, 16).ok()
}

impl ObjectStore for SimObjectStore {
    fn get_object(&self, key: &str) -> Result<ObjectBytes, StoreError> {
        {
            let mut g = self.faults.lock();
            if key == MANIFEST_KEY && g.1.skip_next_manifest_get_fault {
                g.1.skip_next_manifest_get_fault = false;
            } else if g.1.enabled {
                let pct = g.1.get_object_fail_pct;
                if g.0.chance(pct) {
                    g.2.get_faults += 1;
                    return Err(StoreError::Backend(format!("sim transient get_object({key})")));
                }
            }
        }
        self.inner.get_object(key)
    }

    fn get_range(&self, key: &str, offset: u64, len: u64) -> Result<Vec<u8>, StoreError> {
        {
            let mut g = self.faults.lock();
            if g.1.enabled {
                let pct = g.1.get_range_fail_pct;
                if g.0.chance(pct) {
                    g.2.range_faults += 1;
                    return Err(StoreError::Backend(format!(
                        "sim transient get_range({key}, {offset}, {len})"
                    )));
                }
            }
        }
        self.inner.get_range(key, offset, len)
    }

    fn put_object(&self, key: &str, body: Vec<u8>) -> Result<String, StoreError> {
        {
            let mut g = self.faults.lock();
            if g.1.enabled {
                let pct = g.1.put_object_fail_pct;
                if g.0.chance(pct) {
                    g.2.put_faults += 1;
                    return Err(StoreError::Backend(format!("sim transient put_object({key})")));
                }
            }
        }
        self.inner.put_object(key, body)
    }

    fn put_conditional(
        &self,
        key: &str,
        body: Vec<u8>,
        if_match: Option<&str>,
    ) -> Result<String, StoreError> {
        if key == MANIFEST_KEY {
            // Check deterministic one-shot or probabilistic ambiguous CAS timeout/412.
            let ambiguous = {
                let mut g = self.faults.lock();
                if let Some(forced) = g.1.force_next_manifest_ambiguous.take() {
                    Some(forced)
                } else if g.1.enabled {
                    let amb_pct = g.1.ambiguous_manifest_pct;
                    let fail_pct = g.1.put_conditional_fail_pct;
                    if g.0.chance(amb_pct) {
                        Some(if g.0.chance(50) {
                            AmbiguousKind::BackendTimeout
                        } else {
                            AmbiguousKind::Retry412
                        })
                    } else if g.0.chance(fail_pct) {
                        g.2.cond_faults += 1;
                        return Err(StoreError::Backend(
                            "sim transient pre-commit put_conditional(manifest.json)".into(),
                        ));
                    } else {
                        None
                    }
                } else {
                    None
                }
            };

            if let Some(kind) = ambiguous {
                // Commit FIRST (so if the CAS fails due to real fencing, that real error surfaces!),
                // THEN simulate an ambiguous timeout or retry-induced 412!
                let _committed_etag = self.inner.put_conditional(key, body, if_match)?;
                let mut g = self.faults.lock();
                g.1.skip_next_manifest_get_fault = true;
                return match kind {
                    AmbiguousKind::BackendTimeout => {
                        g.2.ambiguous_timeouts += 1;
                        Err(StoreError::Backend("simulated ambiguous manifest timeout".into()))
                    }
                    AmbiguousKind::Retry412 => {
                        g.2.ambiguous_412s += 1;
                        Err(StoreError::PreconditionFailed(
                            "simulated retry 412 after applied".into(),
                        ))
                    }
                };
            }
            return self.inner.put_conditional(key, body, if_match);
        }

        // Non-manifest conditional PUT (packs, checkpoints, versioned manifests):
        // Inject pre-write transient error OR post-write orphan timeout (exercising orphan skip!).
        let inject_mode = {
            let mut g = self.faults.lock();
            if g.1.enabled {
                let pct = g.1.put_conditional_fail_pct;
                if g.0.chance(pct) {
                    if g.0.chance(35) {
                        g.2.orphan_put_faults += 1;
                        2u8 // commit orphan then timeout
                    } else {
                        g.2.cond_faults += 1;
                        1u8 // fail before writing
                    }
                } else {
                    0u8
                }
            } else {
                0u8
            }
        };

        match inject_mode {
            1 => Err(StoreError::Backend(format!("sim transient put_conditional({key})"))),
            2 => {
                let _ = self.inner.put_conditional(key, body, if_match)?;
                Err(StoreError::Backend(format!("sim orphan timeout put_conditional({key})")))
            }
            _ => self.inner.put_conditional(key, body, if_match),
        }
    }

    fn delete_object(&self, key: &str) -> Result<(), StoreError> {
        if let Some(pid) = parse_pack_id_from_key(key) {
            self.deleted_packs.lock().insert(pid);
        }
        self.inner.delete_object(key)
    }

    fn head_len(&self, key: &str) -> Result<u64, StoreError> {
        {
            let mut g = self.faults.lock();
            if g.1.enabled {
                let pct = g.1.get_object_fail_pct;
                if g.0.chance(pct) {
                    g.2.get_faults += 1;
                    return Err(StoreError::Backend(format!("sim transient head_len({key})")));
                }
            }
        }
        self.inner.head_len(key)
    }
}

// ============================================================================
// 4. SimBeaconSource & SimHeadTracker
// ============================================================================

struct SimBeaconInner {
    finality: Bytes,
    optimistic: Bytes,
    envelopes: HashMap<B256, Bytes>,
    parents: HashMap<B256, B256>,
    slot_roots: HashMap<u64, B256>,
    period_updates: HashMap<u64, serde_json::Value>,
    rng: Rng,
    faults_enabled: bool,
    fail_pct: u8,
    injected_faults: u64,
}

#[derive(Clone)]
struct SimBeaconSource {
    inner: Arc<Mutex<SimBeaconInner>>,
}

impl SimBeaconSource {
    fn new(seed: u64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(SimBeaconInner {
                finality: Bytes::new(),
                optimistic: Bytes::new(),
                envelopes: HashMap::new(),
                parents: HashMap::new(),
                slot_roots: HashMap::new(),
                period_updates: HashMap::new(),
                rng: Rng::new(seed),
                faults_enabled: false,
                fail_pct: 0,
                injected_faults: 0,
            })),
        }
    }

    fn set_faults(&self, enabled: bool, fail_pct: u8) {
        let mut g = self.inner.lock();
        g.faults_enabled = enabled;
        g.fail_pct = fail_pct;
    }

    fn injected_faults(&self) -> u64 {
        self.inner.lock().injected_faults
    }

    fn set_heads(&self, finality: Bytes, optimistic: Bytes) {
        let mut g = self.inner.lock();
        g.finality = finality;
        g.optimistic = optimistic;
    }

    fn insert_envelope_at_slot(
        &self,
        slot: u64,
        beacon_root: B256,
        parent_beacon_root: B256,
        json: Bytes,
    ) {
        let mut g = self.inner.lock();
        g.slot_roots.insert(slot, beacon_root);
        g.envelopes.insert(beacon_root, json);
        g.parents.insert(beacon_root, parent_beacon_root);
    }

    fn insert_empty_slot_at(&self, slot: u64, beacon_root: B256, parent_beacon_root: B256) {
        let mut g = self.inner.lock();
        g.slot_roots.insert(slot, beacon_root);
        g.parents.insert(beacon_root, parent_beacon_root);
    }

    fn remove_slots_above(&self, max_keep_slot: u64) {
        self.inner.lock().slot_roots.retain(|&s, _| s <= max_keep_slot);
    }

    fn insert_period_update(&self, period: u64, value: serde_json::Value) {
        self.inner.lock().period_updates.insert(period, value);
    }

    fn maybe_fault(&self, op: &str) -> Result<(), IngestError> {
        let mut g = self.inner.lock();
        if g.faults_enabled {
            let pct = g.fail_pct;
            if g.rng.chance(pct) {
                g.injected_faults += 1;
                return Err(IngestError::Beacon(format!("sim transient beacon {op}")));
            }
        }
        Ok(())
    }
}

impl BeaconSource for SimBeaconSource {
    fn fetch_bootstrap(&self, _checkpoint: B256) -> Result<Bytes, IngestError> {
        self.maybe_fault("bootstrap")?;
        Ok(Bytes::from_static(b"{}"))
    }

    fn fetch_updates(&self, start_period: u64, count: u64) -> Result<Bytes, IngestError> {
        self.maybe_fault("updates")?;
        let g = self.inner.lock();
        let mut arr = Vec::new();
        for p in start_period..start_period.saturating_add(count) {
            if let Some(v) = g.period_updates.get(&p) {
                arr.push(v.clone());
            }
        }
        Ok(Bytes::from(serde_json::to_vec(&arr).unwrap()))
    }

    fn fetch_finality_update(&self) -> Result<Bytes, IngestError> {
        self.maybe_fault("finality_update")?;
        Ok(self.inner.lock().finality.clone())
    }

    fn fetch_optimistic_update(&self) -> Result<Bytes, IngestError> {
        self.maybe_fault("optimistic_update")?;
        Ok(self.inner.lock().optimistic.clone())
    }

    fn fetch_gloas_envelope(&self, block_root: B256) -> Result<Option<Bytes>, IngestError> {
        self.maybe_fault("envelope")?;
        Ok(self.inner.lock().envelopes.get(&block_root).cloned())
    }

    fn fetch_parent_beacon_root(&self, block_root: B256) -> Result<Option<B256>, IngestError> {
        self.maybe_fault("parent_root")?;
        Ok(self.inner.lock().parents.get(&block_root).copied())
    }

    fn fetch_beacon_root_at_slot(&self, slot: u64) -> Result<Option<B256>, IngestError> {
        self.maybe_fault("slot_root")?;
        Ok(self.inner.lock().slot_roots.get(&slot).copied())
    }
}

struct SimHeadTracker {
    period: u64,
    beacon_slot: u64,
    selected: ExecutionRef,
    finalized: ExecutionRef,
}

impl SimHeadTracker {
    fn new(initial_el: B256, initial_slot: u64, initial_beacon_root: B256) -> Self {
        let r = ExecutionRef {
            beacon_slot: initial_slot,
            beacon_parent_root: initial_beacon_root,
            el_hash: initial_el,
            embedded: None,
        };
        Self {
            period: initial_slot / SLOTS_PER_SYNC_COMMITTEE_PERIOD,
            beacon_slot: initial_slot,
            selected: r,
            finalized: r,
        }
    }

    fn encode_finality(
        fin_slot: u64,
        fin_beacon_parent: B256,
        fin_el: B256,
        att_slot: u64,
        att_beacon_parent: B256,
        att_el: B256,
    ) -> Bytes {
        let v = serde_json::json!({
            "data": {
                "signature_slot": (att_slot + 1).to_string(),
                "finalized_header": {
                    "beacon": {
                        "slot": fin_slot.to_string(),
                        "parent_root": format!("{fin_beacon_parent:#x}")
                    },
                    "el_hash": format!("{fin_el:#x}")
                },
                "attested_header": {
                    "beacon": {
                        "slot": att_slot.to_string(),
                        "parent_root": format!("{att_beacon_parent:#x}")
                    },
                    "el_hash": format!("{att_el:#x}")
                }
            }
        });
        Bytes::from(serde_json::to_vec(&v).unwrap())
    }

    fn encode_optimistic(slot: u64, beacon_parent: B256, el_hash: B256) -> Bytes {
        let v = serde_json::json!({
            "data": {
                "signature_slot": (slot + 1).to_string(),
                "attested_header": {
                    "beacon": {
                        "slot": slot.to_string(),
                        "parent_root": format!("{beacon_parent:#x}")
                    },
                    "el_hash": format!("{el_hash:#x}")
                }
            }
        });
        Bytes::from(serde_json::to_vec(&v).unwrap())
    }
}

impl HeadTracker for SimHeadTracker {
    fn current_period(&self) -> u64 {
        self.period
    }
    fn beacon_slot(&self) -> u64 {
        self.beacon_slot
    }
    fn selected(&self) -> ExecutionRef {
        self.selected
    }
    fn finalized(&self) -> ExecutionRef {
        self.finalized
    }

    fn apply_period_updates_json(
        &mut self,
        _updates_json: &[u8],
        target_period: u64,
        _now_unix: Option<u64>,
    ) -> Result<(), String> {
        if target_period < self.period {
            return Err(format!("period regressed {target_period} < {}", self.period));
        }
        self.period = target_period;
        Ok(())
    }

    fn apply_finality_update(
        &mut self,
        finality_json: &[u8],
        _now_unix: Option<u64>,
    ) -> Result<HeadFinalityAdvance, String> {
        let v: serde_json::Value =
            serde_json::from_slice(finality_json).map_err(|e| e.to_string())?;
        let fin_slot: u64 = v["data"]["finalized_header"]["beacon"]["slot"]
            .as_str()
            .ok_or("missing fin slot")?
            .parse()
            .map_err(|e: std::num::ParseIntError| e.to_string())?;
        let fin_parent: B256 = v["data"]["finalized_header"]["beacon"]["parent_root"]
            .as_str()
            .ok_or("missing fin parent")?
            .parse()
            .map_err(|e: alloy_primitives::hex::FromHexError| e.to_string())?;
        let fin_el: B256 = v["data"]["finalized_header"]["el_hash"]
            .as_str()
            .ok_or("missing fin el")?
            .parse()
            .map_err(|e: alloy_primitives::hex::FromHexError| e.to_string())?;

        let att_slot: u64 = v["data"]["attested_header"]["beacon"]["slot"]
            .as_str()
            .ok_or("missing att slot")?
            .parse()
            .map_err(|e: std::num::ParseIntError| e.to_string())?;
        let att_parent: B256 = v["data"]["attested_header"]["beacon"]["parent_root"]
            .as_str()
            .ok_or("missing att parent")?
            .parse()
            .map_err(|e: alloy_primitives::hex::FromHexError| e.to_string())?;
        let att_el: B256 = v["data"]["attested_header"]["el_hash"]
            .as_str()
            .ok_or("missing att el")?
            .parse()
            .map_err(|e: alloy_primitives::hex::FromHexError| e.to_string())?;

        if fin_slot < self.finalized.beacon_slot {
            return Err(format!(
                "finalized slot regressed: {fin_slot} < {}",
                self.finalized.beacon_slot
            ));
        }

        let fin_ref = ExecutionRef {
            beacon_slot: fin_slot,
            beacon_parent_root: fin_parent,
            el_hash: fin_el,
            embedded: None,
        };
        let att_ref = ExecutionRef {
            beacon_slot: att_slot,
            beacon_parent_root: att_parent,
            el_hash: att_el,
            embedded: None,
        };
        let finalized_advanced = fin_slot > self.finalized.beacon_slot;
        self.finalized = fin_ref;
        if att_slot > self.beacon_slot {
            self.beacon_slot = att_slot;
            self.selected = att_ref;
        }
        Ok(HeadFinalityAdvance {
            finalized: fin_ref,
            attested: att_ref,
            participants: 500,
            signed_at: 1_700_000_000,
            finalized_advanced,
        })
    }

    fn apply_optimistic_update(
        &mut self,
        optimistic_json: &[u8],
        _now_unix: Option<u64>,
    ) -> Result<HeadOptimisticAdvance, String> {
        let v: serde_json::Value =
            serde_json::from_slice(optimistic_json).map_err(|e| e.to_string())?;
        let slot: u64 = v["data"]["attested_header"]["beacon"]["slot"]
            .as_str()
            .ok_or("missing opt slot")?
            .parse()
            .map_err(|e: std::num::ParseIntError| e.to_string())?;
        let parent: B256 = v["data"]["attested_header"]["beacon"]["parent_root"]
            .as_str()
            .ok_or("missing opt parent")?
            .parse()
            .map_err(|e: alloy_primitives::hex::FromHexError| e.to_string())?;
        let el: B256 = v["data"]["attested_header"]["el_hash"]
            .as_str()
            .ok_or("missing opt el")?
            .parse()
            .map_err(|e: alloy_primitives::hex::FromHexError| e.to_string())?;
        if slot < self.beacon_slot {
            return Err(format!("optimistic slot regressed: {slot} < {}", self.beacon_slot));
        }
        let el_changed = el != self.selected.el_hash;
        let skipped = slot.saturating_sub(self.beacon_slot).saturating_sub(1);
        let exec = ExecutionRef {
            beacon_slot: slot,
            beacon_parent_root: parent,
            el_hash: el,
            embedded: None,
        };
        self.beacon_slot = slot;
        self.selected = exec;
        Ok(HeadOptimisticAdvance {
            exec,
            participants: 500,
            signed_at: 1_700_000_000,
            el_changed,
            skipped_slots: skipped,
        })
    }
}

// ============================================================================
// 5. Oracle Verification Helpers (HTTP tiles, immutables, pinned ReadViews)
// ============================================================================

fn verify_block_via_http<B: FinalizedBackend>(
    state: &NodeState<B>,
    block: &OracleBlock,
    oracle: &WorldOracle,
    rng: &mut Rng,
    check_tiles: bool,
    ctx: &str,
) {
    // 1. Verify `/v1/h/<block_hash>` (always present for finalized & unfinalized canonical blocks).
    let h_res = handle_request(state, &format!("/v1/h/{}", hex_b256(block.hash)), "");
    assert_eq!(h_res.status, 200, "{ctx}: /v1/h for block {} failed", block.number);
    assert_eq!(h_res.header("Cache-Control"), Some(CACHE_IMMUTABLE), "{ctx}: /v1/h cache header");
    assert_eq!(
        h_res.header("Content-Type"),
        Some(CONTENT_TYPE_OCTET_STREAM),
        "{ctx}: /v1/h content type"
    );
    assert_eq!(h_res.body.as_slice(), block.raw_header.as_ref(), "{ctx}: /v1/h body mismatch");
    assert_eq!(keccak256(&h_res.body), block.hash, "{ctx}: /v1/h hash mismatch");

    // 2. Verify `/v1/bal/<bal_hash>` (genesis block 0 was bootstrapped without a BAL; blocks >= 1 have BALs).
    if block.number > 0 {
        let b_res = handle_request(state, &format!("/v1/bal/{}", hex_b256(block.bal_hash)), "");
        assert_eq!(b_res.status, 200, "{ctx}: /v1/bal for block {} failed", block.number);
        assert_eq!(b_res.header("Cache-Control"), Some(CACHE_IMMUTABLE), "{ctx}: /v1/bal cache");
        assert_eq!(b_res.body.as_slice(), block.raw_bal.as_ref(), "{ctx}: /v1/bal body mismatch");
        assert_eq!(keccak256(&b_res.body), block.bal_hash, "{ctx}: /v1/bal hash mismatch");
    }

    // 3. Verify a sample of deployed bytecodes via `/v1/c/<code_hash>`.
    let codes: Vec<(&B256, &Bytes)> = block.state.bytecodes.iter().collect();
    if !codes.is_empty() {
        let pick_count = codes.len().min(3);
        for _ in 0..pick_count {
            let (ch, expected_code) = codes[rng.next_usize(codes.len())];
            // Only verify bytecodes currently referenced by an account at this block (or deployed on canonical).
            let referenced = block.state.accounts.values().any(|a| a.code_hash == *ch);
            if !referenced {
                continue;
            }
            let c_res = handle_request(state, &format!("/v1/c/{}", hex_b256(*ch)), "");
            assert_eq!(c_res.status, 200, "{ctx}: /v1/c/{ch:#x} failed at block {}", block.number);
            assert_eq!(c_res.header("Cache-Control"), Some(CACHE_IMMUTABLE), "{ctx}: /v1/c cache");
            assert_eq!(c_res.body.as_slice(), expected_code.as_ref(), "{ctx}: /v1/c body mismatch");
        }
    }

    if !check_tiles {
        return;
    }

    // 4. Verify `/v1/a` tiles via `http::handle_request` + `ethlight_tile::check` + `read`
    //    for both present accounts and absent/read-only probe accounts!
    let mut probe_addrs: Vec<Address> = Vec::new();
    probe_addrs.push(oracle.readonly_probe_addr);
    probe_addrs.push(oracle.resplit_contract);
    for _ in 0..4 {
        if rng.chance(50) {
            probe_addrs.push(oracle.eoa_pool[rng.next_usize(oracle.eoa_pool.len())]);
        } else {
            probe_addrs.push(oracle.contract_pool[rng.next_usize(oracle.contract_pool.len())]);
        }
    }
    probe_addrs.sort();
    probe_addrs.dedup();

    let mut acct_cache = Cache::default();
    for addr in probe_addrs {
        let owner = keccak256(addr);
        let key = Nibbles::unpack(owner);
        let outcome = read(block.state_root, &key, &mut acct_cache, MAX_TILE, |p, h| {
            let url = format!("/v1/a/{}/{}", path_segment(p), hex_b256(*h));
            let res = handle_request(state, &url, "block=ignored");
            assert_eq!(
                res.status, 200,
                "{ctx}: /v1/a returned {} for block {} ({url})",
                res.status, block.number
            );
            assert_eq!(res.header("Cache-Control"), Some(CACHE_IMMUTABLE));
            assert_eq!(res.header("Content-Type"), Some(CONTENT_TYPE_OCTET_STREAM));
            check(h, &res.body, MAX_TILE)
                .unwrap_or_else(|e| panic!("{ctx}: ethlight_tile::check failed on {url}: {e:?}"));
            Some(res.body)
        })
        .unwrap_or_else(|e| panic!("{ctx}: ethlight_tile::read account failed: {e:?}"));

        match (block.state.accounts.get(&addr), outcome) {
            (Some(expected), Outcome::Present(rlp)) => {
                let decoded = TrieAccount::decode(&mut &rlp[..])
                    .unwrap_or_else(|e| panic!("{ctx}: decode TrieAccount failed: {e}"));
                assert_eq!(
                    decoded,
                    expected.to_trie_account(),
                    "{ctx}: account {addr:#x} mismatch at block {}",
                    block.number
                );

                // 5. Verify `/v1/s` tiles for present & absent slots of this contract!
                if expected.storage_root != EMPTY_ROOT_HASH {
                    let mut stor_cache = Cache::default();
                    let all_slots: Vec<U256> = expected.storage.keys().copied().collect();
                    let mut probe_slots: Vec<U256> = Vec::new();
                    if !all_slots.is_empty() {
                        probe_slots.push(all_slots[0]);
                        probe_slots.push(*all_slots.last().unwrap());
                        probe_slots.push(all_slots[rng.next_usize(all_slots.len())]);
                    }
                    // Also probe an absent slot (guaranteed not set).
                    probe_slots.push(U256::from(999_999_999u64));
                    probe_slots.sort();
                    probe_slots.dedup();

                    for slot in probe_slots {
                        let skey = Nibbles::unpack(keccak256(B256::from(slot)));
                        let s_out = read(
                            expected.storage_root,
                            &skey,
                            &mut stor_cache,
                            MAX_TILE,
                            |p, h| {
                                let url = format!(
                                    "/v1/s/{}/{}/{}",
                                    hex_b256(owner),
                                    path_segment(p),
                                    hex_b256(*h)
                                );
                                let res = handle_request(state, &url, "");
                                assert_eq!(
                                    res.status, 200,
                                    "{ctx}: /v1/s returned {} for block {} ({url})",
                                    res.status, block.number
                                );
                                assert_eq!(res.header("Cache-Control"), Some(CACHE_IMMUTABLE));
                                check(h, &res.body, MAX_TILE).unwrap_or_else(|e| {
                                    panic!("{ctx}: storage tile check failed on {url}: {e:?}")
                                });
                                Some(res.body)
                            },
                        )
                        .unwrap_or_else(|e| panic!("{ctx}: storage tile read failed: {e:?}"));

                        match (expected.storage.get(&slot), s_out) {
                            (Some(&exp_val), Outcome::Present(s_rlp)) => {
                                let got = U256::decode(&mut &s_rlp[..]).unwrap();
                                assert_eq!(
                                    got, exp_val,
                                    "{ctx}: slot {slot} mismatch for {addr:#x} at block {}",
                                    block.number
                                );
                            }
                            (None, Outcome::Absent) => {}
                            (exp, got) => panic!(
                                "{ctx}: slot {slot} presence mismatch for {addr:#x} at block {}: expected {exp:?}, got {got:?}",
                                block.number
                            ),
                        }
                    }
                }
            }
            (None, Outcome::Absent) => {}
            (exp, got) => panic!(
                "{ctx}: account {addr:#x} presence mismatch at block {}: expected {:?}, got {got:?}",
                block.number,
                exp.map(|a| a.to_trie_account())
            ),
        }
    }
}

/// Check whether any `PackPtr` referenced by `view.finalized` belongs to a physically deleted pack.
fn pinned_view_has_deleted_pack(view: &ReadView, deleted_packs: &HashSet<u32>) -> bool {
    if deleted_packs.is_empty() {
        return false;
    }
    let mut hit = false;
    view.finalized
        .for_each_account_ptr(|_, ptr| {
            if deleted_packs.contains(&ptr.pack_id) {
                hit = true;
            }
            Ok(())
        })
        .unwrap();
    if hit {
        return true;
    }
    let _ = view.finalized.for_each_storage_ptr(|_, ptr| {
        if !ptr.is_empty() && deleted_packs.contains(&ptr.pack_id) {
            hit = true;
        }
        Ok(())
    });
    hit
}

/// Verify a pinned historical `Arc<ReadView>` across subsequent epoch flushes, contract
/// resplits (`D0 -> D1`), and GC pack deletions.
///
/// - When no pack referenced by `view.finalized` has been physically deleted past
///   `gc_delete_delay_epochs`, EVERY account & storage proof MUST return `Ok` (HTTP 200),
///   pass `ethlight_tile::check`, and match `pinned_block.state` byte-for-byte!
/// - Even if a pack was physically deleted after `gc_delete_delay_epochs`, `build` MUST
///   NEVER return a false `BuildError::Missing` (HTTP 404) — only `Ok` or `BuildError::Backend` (503)!
fn verify_pinned_view<B: FinalizedBackend>(
    state: &NodeState<B>,
    pinned_view: &Arc<ReadView>,
    pinned_block: &OracleBlock,
    deleted_packs: &HashSet<u32>,
    ctx: &str,
) {
    let any_pack_deleted = pinned_view_has_deleted_pack(pinned_view, deleted_packs);
    let acct_src = state.tile_source_for_view(Arc::clone(pinned_view), None);
    let mut acct_cache = Cache::default();

    for (&addr, expected) in pinned_block.state.accounts.iter().take(6) {
        let owner = keccak256(addr);
        let key = Nibbles::unpack(owner);
        let mut backend_503 = false;

        let outcome = read(pinned_block.state_root, &key, &mut acct_cache, MAX_TILE, |p, h| {
            match build(&acct_src, *p, *h, MAX_TILE) {
                Ok(tile) => {
                    let encoded = tile.encode();
                    check(h, &encoded, MAX_TILE).unwrap_or_else(|e| {
                        panic!("{ctx}: pinned ReadView account tile check failed: {e:?}")
                    });
                    Some(encoded)
                }
                Err(BuildError::Missing(mp, mh)) => {
                    panic!(
                        "{ctx}: FALSE 404 (BuildError::Missing) on pinned ReadView account {addr:#x} at {mp:?} ({mh:#x})!"
                    );
                }
                Err(BuildError::Backend(msg)) => {
                    assert!(
                        any_pack_deleted,
                        "{ctx}: unexpected Backend/503 on pinned ReadView (no referenced pack deleted!): {msg}"
                    );
                    backend_503 = true;
                    None
                }
                Err(BuildError::Decode(e)) => {
                    panic!("{ctx}: pinned ReadView decode error: {e}")
                }
            }
        })
        .unwrap();

        if backend_503 {
            continue;
        }
        match outcome {
            Outcome::Present(rlp) => {
                let decoded = TrieAccount::decode(&mut &rlp[..]).unwrap();
                assert_eq!(
                    decoded,
                    expected.to_trie_account(),
                    "{ctx}: pinned ReadView account {addr:#x} value mismatch"
                );
            }
            other => panic!("{ctx}: pinned ReadView expected Present for {addr:#x}, got {other:?}"),
        }

        if expected.storage_root != EMPTY_ROOT_HASH {
            let stor_src = state.tile_source_for_view(Arc::clone(pinned_view), Some(owner));
            let mut stor_cache = Cache::default();
            for (&slot, &exp_val) in expected.storage.iter().take(4) {
                let skey = Nibbles::unpack(keccak256(B256::from(slot)));
                let mut stor_503 = false;
                let s_out =
                    read(expected.storage_root, &skey, &mut stor_cache, MAX_TILE, |p, h| {
                        match build(&stor_src, *p, *h, MAX_TILE) {
                            Ok(tile) => {
                                let encoded = tile.encode();
                                check(h, &encoded, MAX_TILE).unwrap_or_else(|e| {
                                    panic!("{ctx}: pinned ReadView storage check failed: {e:?}")
                                });
                                Some(encoded)
                            }
                            Err(BuildError::Missing(mp, mh)) => {
                                panic!(
                                    "{ctx}: FALSE 404 (BuildError::Missing) on pinned ReadView storage {addr:#x} slot {slot} at {mp:?} ({mh:#x})!"
                                );
                            }
                            Err(BuildError::Backend(msg)) => {
                                assert!(
                                    any_pack_deleted,
                                    "{ctx}: unexpected Backend/503 on pinned ReadView storage (no referenced pack deleted!): {msg}"
                                );
                                stor_503 = true;
                                None
                            }
                            Err(BuildError::Decode(e)) => {
                                panic!("{ctx}: pinned ReadView storage decode error: {e}")
                            }
                        }
                    })
                    .unwrap();

                if stor_503 {
                    continue;
                }
                match s_out {
                    Outcome::Present(rlp) => {
                        let got = U256::decode(&mut &rlp[..]).unwrap();
                        assert_eq!(
                            got, exp_val,
                            "{ctx}: pinned ReadView slot {slot} mismatch for {addr:#x}"
                        );
                    }
                    other => panic!(
                        "{ctx}: pinned ReadView expected Present slot {slot} for {addr:#x}, got {other:?}"
                    ),
                }
            }
        }
    }
}

/// Corrupt `pinned.idx` or `pinned.db`, or wipe the NVMe directory, or keep it warm.
fn apply_nvme_crash_mode(dir: &Path, mode: usize) {
    match mode {
        0 => {
            // Corrupt `pinned.idx` with garbage bytes.
            let idx = dir.join("pinned.idx");
            if idx.exists() {
                fs::write(&idx, b"corrupt-dst-pinned-index-payload").unwrap();
            } else {
                fs::write(&idx, b"corrupt-short").unwrap();
            }
        }
        1 => {
            // Corrupt `pinned.db` (flip bytes or truncate).
            let db = dir.join("pinned.db");
            if db.exists() {
                let mut data = fs::read(&db).unwrap();
                if !data.is_empty() {
                    let mid = data.len() / 2;
                    data[mid] ^= 0xff;
                    fs::write(&db, data).unwrap();
                }
            }
        }
        2 => {
            // Wipe NVMe directory completely (cold restart from S3).
            if dir.exists() {
                fs::remove_dir_all(dir).unwrap();
                fs::create_dir_all(dir).unwrap();
            }
        }
        _ => {
            // Warm restart: keep NVMe directory completely intact.
        }
    }
}

/// Poll `ingestor` under active fault injection until convergence, asserting ZERO fatal errors.
fn poll_until_converged(
    ingestor: &mut Ingestor<SimObjectStore, SimBeaconSource, SimHeadTracker>,
    sim_s3: &SimObjectStore,
    beacon: &SimBeaconSource,
    ctx: &str,
) -> (usize, usize, bool) {
    let mut transient_errors = 0usize;
    let mut gc_deleted_total = 0usize;
    let mut epoch_flushed_any = false;

    for _attempt in 0..12 {
        match ingestor.poll_once(None) {
            Ok(rep) => {
                if let Some(flush) = rep.epoch_flushed {
                    epoch_flushed_any = true;
                    gc_deleted_total += flush.gc_deleted_packs.len();
                }
                return (transient_errors, gc_deleted_total, epoch_flushed_any);
            }
            Err(err) => {
                assert!(
                    !err.is_fatal(),
                    "{ctx}: UNEXPECTED FATAL INGEST ERROR during fault-injected poll: {err}"
                );
                transient_errors += 1;
            }
        }
    }

    // Converge cleanly once faults are paused so oracle assertions check the tip.
    sim_s3.pause_faults();
    beacon.set_faults(false, 0);
    let rep = ingestor
        .poll_once(None)
        .unwrap_or_else(|e| panic!("{ctx}: clean convergence poll failed: {e}"));
    if let Some(flush) = rep.epoch_flushed {
        epoch_flushed_any = true;
        gc_deleted_total += flush.gc_deleted_packs.len();
    }
    (transient_errors, gc_deleted_total, epoch_flushed_any)
}

fn dst_config(rng: &mut Rng) -> OriginConfig {
    let mut cfg = OriginConfig::default();
    cfg.nvme.pin_budget_gib = 0.01;
    cfg.nvme.acct_lru_gib = 0.01;
    cfg.nvme.cold_stor_lru_gib = 0.01;
    cfg.nvme.pin_promote_min_misses = 1.0;
    cfg.nvme.pin_max_concurrent_jobs = 2;
    cfg.packs.epoch_flush_blocks = rng.gen_range_u64(3, 5);
    cfg.packs.checkpoint_every_epochs = rng.gen_range_u64(2, 3);
    cfg.packs.gc_live_ratio = 0.90;
    cfg.packs.gc_min_pack_mib = 0;
    cfg.packs.gc_delete_delay_epochs = 2;
    cfg.s3.max_in_flight = 8;
    cfg.state.retention_blocks = 128;
    cfg.state.max_unfinalized_blocks = 256;
    cfg.validate().unwrap();
    cfg
}

// ============================================================================
// 6. Core Seeded DST Simulation Loop (`run_dst_seed`)
// ============================================================================

#[derive(Debug, Default)]
struct DstRunSummary {
    blocks_produced: u64,
    reorgs: usize,
    empty_slots: usize,
    skipped_slot_events: usize,
    epoch_flushes: usize,
    gc_deleted_packs: usize,
    crash_restarts: usize,
    transient_recoveries: usize,
    beacon_faults_injected: u64,
    s3_faults_injected: u64,
    ambiguous_manifest_recoveries: u64,
    pinned_checks: usize,
    resplit_observed: bool,
    period_crossing_verified: bool,
}

fn run_dst_seed(seed: u64, steps: usize) -> DstRunSummary {
    let mut rng = Rng::new(seed);
    let cfg = dst_config(&mut rng);
    let nvme_tmp = tempdir().unwrap();
    let nvme_path = nvme_tmp.path().to_path_buf();
    // Like production: pointer tables and upper tries live in disk tables under `idx/`
    // (without the wall-clock GC grace that an index dir turns on).
    let idx_dir = nvme_path.join("idx");

    // Start 18 slots before sync-committee period 1 (slot 8192) so every seed crosses period 0 -> 1!
    let base_slot = SLOTS_PER_SYNC_COMMITTEE_PERIOD - 18;
    let (mut oracle, genesis_source, beacon) = WorldOracle::new(seed, base_slot);
    let sim_s3 = Arc::new(SimObjectStore::new(seed));

    // 1. Bootstrap genesis via `export_snapshot` + `verify_snapshot`.
    let genesis_hash = oracle.tip_block().hash;
    let exp = export_snapshot(Arc::clone(&sim_s3), cfg.clone(), &genesis_source)
        .unwrap_or_else(|e| panic!("[seed={seed:#x} step=0] bootstrap export failed: {e}"));
    assert_eq!(exp.block_hash, genesis_hash);
    assert_eq!(exp.state_root, oracle.tip_block().state_root);

    let ver = verify_snapshot(Arc::clone(&sim_s3), cfg.clone(), Some(genesis_hash))
        .unwrap_or_else(|e| panic!("[seed={seed:#x} step=0] bootstrap verify failed: {e}"));
    assert_eq!(ver.accounts_verified, oracle.tip_block().state.accounts.len() as u64);

    // 2. Start PackStore + NvmeTier + TieredBackend + NodeState + Ingestor.
    let mut packs = Arc::new(
        PackStore::recover_with_index_dir(Arc::clone(&sim_s3), cfg.clone(), Some(&idx_dir))
            .unwrap_or_else(|e| panic!("[seed={seed:#x} step=0] initial recover failed: {e}"))
            .with_gc_grace_secs(0),
    );
    let mut nvme = Arc::new(
        NvmeTier::open(&nvme_path, cfg.nvme.clone(), packs.deployment_id())
            .unwrap_or_else(|e| panic!("[seed={seed:#x} step=0] initial NvmeTier open failed: {e}")),
    );
    let mut backend = Arc::new(TieredBackend::new(Arc::clone(&nvme), Arc::clone(&packs)));
    let mut state = Arc::new(NodeState::new(
        Arc::clone(&backend),
        cfg.clone(),
        ReadView::from_snapshot(packs.snapshot()),
    ));
    let head = SimHeadTracker::new(
        oracle.tip_block().hash,
        oracle.tip_block().slot,
        oracle.tip_block().beacon_root,
    );
    let mut ingestor = Ingestor::new(
        head,
        Arc::clone(&backend),
        Arc::clone(&state),
        beacon.clone(),
        cfg.clone(),
    );

    let mut summary = DstRunSummary::default();
    let mut last_restart_finalized_num: u64 = 0;
    let mut restart_period: u64 = base_slot / SLOTS_PER_SYNC_COMMITTEE_PERIOD;
    let mut pinned_views: Vec<(Arc<ReadView>, OracleBlock)> = Vec::new();
    let resplit_owner = keccak256(oracle.resplit_contract);

    // 3. Seeded simulation loop.
    for step in 1..=steps {
        let ctx = format!("[seed={seed:#x} step={step}]");

        // Ensure the hot resplit contract crosses 512 slots (`D0 -> D1`) around step 15..28.
        let resplit_slots_now = oracle
            .tip_block()
            .state
            .accounts
            .get(&oracle.resplit_contract)
            .map_or(0, |a| a.storage.len());
        let need_resplit_growth = step >= 10
            && step <= 32
            && resplit_slots_now <= (TARGET_STORAGE_LEAVES_PER_BUCKET as usize + 30);

        // Pin a pre-resplit ReadView right before pushing the contract over 512 slots!
        if need_resplit_growth && resplit_slots_now >= 400 && pinned_views.is_empty() {
            let cur_view = state.snapshot();
            let cur_block = oracle.block_by_hash(cur_view.tip_hash).clone();
            pinned_views.push((cur_view, cur_block));
        }

        // Choose beacon/chain event deterministically via PRNG.
        let action = rng.next_usize(100);
        if need_resplit_growth && step % 3 == 0 {
            let batch_slots = 135;
            oracle.advance_block(&beacon, 0, batch_slots, Some(oracle.resplit_contract));
            summary.blocks_produced += 1;
        } else if action < 48 {
            // Normal consecutive block(s) (1..=2).
            let count = rng.gen_range_usize(1, 2);
            for _ in 0..count {
                oracle.advance_block(&beacon, 0, 0, None);
                summary.blocks_produced += 1;
            }
        } else if action < 60 {
            // Skipped slot(s) (1..=3) followed by a block.
            let skipped = rng.gen_range_u64(1, 3);
            oracle.advance_block(&beacon, skipped, 0, None);
            summary.blocks_produced += 1;
            summary.skipped_slot_events += 1;
        } else if action < 70 {
            // Withheld / EMPTY payload slot (beacon advances, el_hash unchanged).
            oracle.advance_empty_payload_slot(&beacon, rng.gen_range_u64(0, 1));
            summary.empty_slots += 1;
        } else if action < 84 && oracle.unfinalized_len() >= 1 {
            // Unfinalized fork & reorg (1..=8 blocks deep, never behind finalized!).
            if oracle.reorg_unfinalized(&beacon).is_some() {
                summary.reorgs += 1;
            }
        } else {
            // Finality advancement (deliberately often misaligned with `epoch_flush_blocks`!).
            let unfin = oracle.unfinalized_len();
            if unfin > 0 {
                let delta = rng.gen_range_usize(1, unfin.min(7));
                oracle.advance_finality(&beacon, delta);
            } else {
                oracle.advance_block(&beacon, 0, 0, None);
                summary.blocks_produced += 1;
            }
        }

        // Occasionally also advance finality alongside normal block production so epochs flush regularly.
        if oracle.unfinalized_len() >= (cfg.packs.epoch_flush_blocks as usize + 3) && rng.chance(65)
        {
            let delta = rng.gen_range_usize(1, oracle.unfinalized_len() - 1);
            oracle.advance_finality(&beacon, delta);
        }

        // Enable seeded transient faults + ambiguous manifest CAS timeouts around `poll_once`.
        sim_s3.set_faults(StoreFaultConfig {
            enabled: true,
            get_object_fail_pct: 10,
            get_range_fail_pct: 10,
            put_object_fail_pct: 10,
            put_conditional_fail_pct: 12,
            ambiguous_manifest_pct: 40,
            force_next_manifest_ambiguous: None,
            skip_next_manifest_get_fault: false,
        });
        beacon.set_faults(true, 12);

        let (transient, gc_del, flushed) =
            poll_until_converged(&mut ingestor, &sim_s3, &beacon, &ctx);
        summary.transient_recoveries += transient;
        summary.gc_deleted_packs += gc_del;
        if flushed {
            summary.epoch_flushes += 1;
        }

        // Pause faults for exact oracle assertions.
        sim_s3.pause_faults();
        beacon.set_faults(false, 0);

        // Assert NodeState tip matches WorldOracle exactly.
        let view = state.snapshot();
        let tip = oracle.tip_block().clone();
        assert_eq!(view.tip_hash, tip.hash, "{ctx}: tip_hash mismatch");
        assert_eq!(view.tip_number, tip.number, "{ctx}: tip_number mismatch");
        assert_eq!(view.tip_state_root(), tip.state_root, "{ctx}: tip state_root mismatch");

        // Verify `/healthz`.
        let hz = handle_request(&state, "/healthz", "");
        assert_eq!(hz.status, 200, "{ctx}: /healthz status");
        assert_eq!(hz.header("Cache-Control"), Some(CACHE_NO_STORE));
        assert_eq!(hz.header("Content-Type"), Some(CONTENT_TYPE_JSON));
        let health: HealthStatus = serde_json::from_slice(&hz.body).unwrap();
        assert_eq!(health.status, "ok", "{ctx}: expected ok health status");
        assert_eq!(health.tip_block, tip.number, "{ctx}: health tip_block");
        assert_eq!(health.tip_hash, tip.hash, "{ctx}: health tip_hash");
        assert_eq!(health.lag_blocks, 0, "{ctx}: health lag_blocks");

        // Verify `/head/updates/<period>` for every sync-committee period crossed since last start!
        let cur_period = ingestor.head().current_period();
        if cur_period > restart_period {
            for p in restart_period..cur_period {
                let p_res = handle_request(&state, &format!("/head/updates/{p}"), "");
                assert_eq!(
                    p_res.status, 200,
                    "{ctx}: /head/updates/{p} must be populated after crossing period {p} -> {cur_period}"
                );
                let expected_cc =
                    if health.finalized_slot >= (p + 1) * SLOTS_PER_SYNC_COMMITTEE_PERIOD {
                        CACHE_IMMUTABLE
                    } else {
                        ethlight::http::CACHE_UPDATES_HEAD
                    };
                assert_eq!(p_res.header("Cache-Control"), Some(expected_cc));
                assert_eq!(p_res.header("Content-Type"), Some(CONTENT_TYPE_JSON));
                let parsed: serde_json::Value = serde_json::from_slice(&p_res.body).unwrap();
                assert_eq!(parsed["data"]["period_marker"].as_u64(), Some(p));
                summary.period_crossing_verified = true;
            }
        }

        // Track whether D0 -> D1 contract resplit has committed to finalized metadata!
        if view
            .finalized
            .contract_meta(&resplit_owner)
            .is_some_and(|m| m.depth >= PackDepth::D1)
        {
            summary.resplit_observed = true;
        }

        // Periodically pin a ReadView snapshot (keep up to 3 active pinned historical views).
        if step % 9 == 0 {
            if pinned_views.len() >= 3 {
                pinned_views.remove(0);
            }
            pinned_views.push((Arc::clone(&view), tip.clone()));
        }

        // Verify all held pinned ReadViews STILL serve valid proofs (ZERO false 404s!)
        // on every epoch flush and periodically between flushes.
        if flushed || step % 4 == 0 {
            let deleted_packs = sim_s3.deleted_packs();
            for (pv, pblock) in &pinned_views {
                verify_pinned_view(&state, pv, pblock, &deleted_packs, &ctx);
                summary.pinned_checks += 1;
            }
        }

        // Verify HTTP routes on tip AND a randomly selected in-window historical canonical block!
        if step % 2 == 0 {
            verify_block_via_http(&state, &tip, &oracle, &mut rng, true, &ctx);

            let min_tile_num =
                last_restart_finalized_num.max(view.finalized_number.saturating_sub(cfg.state.retention_blocks - 1));
            let in_window: Vec<B256> = oracle
                .canonical_chain
                .iter()
                .copied()
                .filter(|h| oracle.blocks[h].number >= min_tile_num)
                .collect();
            if !in_window.is_empty() {
                let hist_hash = in_window[rng.next_usize(in_window.len())];
                let hist_block = oracle.blocks[&hist_hash].clone();
                verify_block_via_http(&state, &hist_block, &oracle, &mut rng, true, &ctx);
            }
            // Also verify an older pre-restart finalized block's immutables (/v1/h, /v1/bal, /v1/c)
            // survive across restarts in S3 immutable packs!
            if oracle.finalized_idx > 0 {
                let old_idx = rng.gen_range_usize(1, oracle.finalized_idx);
                let old_block = oracle.blocks[&oracle.canonical_chain[old_idx]].clone();
                verify_block_via_http(&state, &old_block, &oracle, &mut rng, false, &ctx);
            }
        }

        // Periodic crash + restart simulation (every ~14 steps).
        if step % 14 == 0 {
            let s3_fin_hash = packs.manifest().finalized_hash;
            let s3_fin_num = packs.manifest().finalized_number;

            // Drop entire live stack (including any pinned ReadViews from the dead process!).
            pinned_views.clear();
            drop(ingestor);
            drop(state);
            drop(backend);
            drop(packs);
            drop(nvme);

            // Randomly corrupt pinned.idx / pinned.db, wipe NVMe, or keep warm NVMe.
            let crash_mode = rng.next_usize(4);
            apply_nvme_crash_mode(&nvme_path, crash_mode);

            // Optionally advance the chain by 1..=2 blocks while the node is "offline".
            if rng.chance(50) {
                oracle.advance_block(&beacon, rng.gen_range_u64(0, 1), 0, None);
                summary.blocks_produced += 1;
            }

            // Recover from S3 + NVMe and resume syncing!
            packs = Arc::new(
                PackStore::recover_with_index_dir(Arc::clone(&sim_s3), cfg.clone(), Some(&idx_dir))
                    .unwrap_or_else(|e| panic!("{ctx}: crash PackStore recovery failed: {e}"))
                    .with_gc_grace_secs(0),
            );
            assert_eq!(packs.manifest().finalized_hash, s3_fin_hash, "{ctx}: recovered hash mismatch");
            nvme = Arc::new(
                NvmeTier::open(&nvme_path, cfg.nvme.clone(), packs.deployment_id())
                    .unwrap_or_else(|e| panic!("{ctx}: crash NvmeTier::open failed (mode={crash_mode}): {e}")),
            );
            backend = Arc::new(TieredBackend::new(Arc::clone(&nvme), Arc::clone(&packs)));
            state = Arc::new(NodeState::new(
                Arc::clone(&backend),
                cfg.clone(),
                ReadView::from_snapshot(packs.snapshot()),
            ));
            let s3_fin_block = oracle.block_by_hash(s3_fin_hash);
            let recovered_head =
                SimHeadTracker::new(s3_fin_block.hash, s3_fin_block.slot, s3_fin_block.beacon_root);
            restart_period = recovered_head.current_period();
            ingestor = Ingestor::new(
                recovered_head,
                Arc::clone(&backend),
                Arc::clone(&state),
                beacon.clone(),
                cfg.clone(),
            );
            last_restart_finalized_num = s3_fin_num;
            summary.crash_restarts += 1;

            // Catch up cleanly after restart.
            let (_, _, flushed_after) =
                poll_until_converged(&mut ingestor, &sim_s3, &beacon, &ctx);
            if flushed_after {
                summary.epoch_flushes += 1;
            }
            let after_rec = state.snapshot();
            assert_eq!(
                after_rec.tip_hash,
                oracle.tip_block().hash,
                "{ctx}: post-restart tip mismatch"
            );
            assert_eq!(
                after_rec.tip_state_root(),
                oracle.tip_block().state_root,
                "{ctx}: post-restart state_root mismatch"
            );
        }
    }

    // 4. End-of-seed finalization: pause faults, finalize tip, flush pending epoch, full `verify_snapshot`!
    sim_s3.pause_faults();
    beacon.set_faults(false, 0);

    let unfin_rem = oracle.unfinalized_len();
    if unfin_rem > 0 {
        oracle.advance_finality(&beacon, unfin_rem);
    }
    ingestor
        .poll_once(None)
        .unwrap_or_else(|e| panic!("[seed={seed:#x} step=final] final poll failed: {e}"));
    if let Some(final_flush) = ingestor
        .flush_pending_epoch()
        .unwrap_or_else(|e| panic!("[seed={seed:#x} step=final] final flush failed: {e}"))
    {
        summary.epoch_flushes += 1;
        summary.gc_deleted_packs += final_flush.gc_deleted_packs.len();
    }

    let final_tip = oracle.tip_block().clone();
    assert_eq!(packs.manifest().finalized_hash, final_tip.hash);
    assert_eq!(packs.manifest().finalized_state_root, final_tip.state_root);

    if state
        .snapshot()
        .finalized
        .contract_meta(&resplit_owner)
        .is_some_and(|m| m.depth >= PackDepth::D1)
    {
        summary.resplit_observed = true;
    }

    // Exhaustive O(1)-memory S3 `verify_snapshot` against WorldOracle's finalized tip!
    let verify_rep = verify_snapshot(Arc::clone(&sim_s3), cfg.clone(), Some(final_tip.hash))
        .unwrap_or_else(|e| panic!("[seed={seed:#x} step=verify] verify_snapshot failed: {e}"));
    assert_eq!(verify_rep.block_number, final_tip.number, "[seed={seed:#x}] verify number");
    assert_eq!(verify_rep.block_hash, final_tip.hash, "[seed={seed:#x}] verify hash");
    assert_eq!(verify_rep.state_root, final_tip.state_root, "[seed={seed:#x}] verify state_root");
    assert_eq!(
        verify_rep.accounts_verified,
        final_tip.state.accounts.len() as u64,
        "[seed={seed:#x}] verify accounts count"
    );
    assert_eq!(
        verify_rep.contracts_verified,
        final_tip.state.non_empty_storage_contracts() as u64,
        "[seed={seed:#x}] verify contracts count"
    );

    // Final HTTP tile verification at finalized tip.
    verify_block_via_http(
        &state,
        &final_tip,
        &oracle,
        &mut rng,
        true,
        &format!("[seed={seed:#x} step=final]"),
    );

    let s3_stats = sim_s3.stats();
    summary.beacon_faults_injected = beacon.injected_faults();
    summary.s3_faults_injected = s3_stats.get_faults
        + s3_stats.range_faults
        + s3_stats.put_faults
        + s3_stats.cond_faults
        + s3_stats.orphan_put_faults;
    summary.ambiguous_manifest_recoveries =
        s3_stats.ambiguous_timeouts + s3_stats.ambiguous_412s;

    summary
}

// ============================================================================
// 7. Required DST Tests
// ============================================================================

#[test]
fn dst_multi_seed_fault_injection_crash_reorg_and_gc() {
    let steps = parse_env_steps(44);
    let seeds: Vec<u64> = match parse_env_seed() {
        Some(single) => vec![single],
        None => vec![
            0x5eed_0001,
            0x5eed_0002,
            0x5eed_0003,
            0x5eed_0004,
            0x5eed_0005,
            0x5eed_0006,
            0x5eed_0007,
            0x5eed_0008,
        ],
    };

    let mut total_blocks = 0u64;
    let mut total_reorgs = 0usize;
    let mut total_flushes = 0usize;
    let mut total_gc_deleted = 0usize;
    let mut total_restarts = 0usize;
    let mut total_recoveries = 0usize;
    let mut total_beacon_faults = 0u64;
    let mut total_s3_faults = 0u64;
    let mut total_ambiguous_manifest = 0u64;
    let mut any_resplit = false;
    let mut any_period = false;

    for seed in seeds {
        let rep = run_dst_seed(seed, steps);
        total_blocks += rep.blocks_produced;
        total_reorgs += rep.reorgs;
        total_flushes += rep.epoch_flushes;
        total_gc_deleted += rep.gc_deleted_packs;
        total_restarts += rep.crash_restarts;
        total_recoveries += rep.transient_recoveries;
        total_beacon_faults += rep.beacon_faults_injected;
        total_s3_faults += rep.s3_faults_injected;
        total_ambiguous_manifest += rep.ambiguous_manifest_recoveries;
        any_resplit |= rep.resplit_observed;
        any_period |= rep.period_crossing_verified;

        assert!(
            rep.epoch_flushes >= 1,
            "[seed={seed:#x}] expected at least 1 epoch flush during simulation"
        );
        assert!(
            rep.pinned_checks >= 1,
            "[seed={seed:#x}] expected pinned ReadView checks"
        );
    }

    let min_expected_blocks = (steps as u64 / 2).max(1);
    assert!(
        total_blocks >= min_expected_blocks,
        "expected >= {min_expected_blocks} blocks produced (got {total_blocks})"
    );
    assert!(total_flushes >= 1, "expected epoch flushes (got {total_flushes})");
    if steps >= 14 {
        assert!(total_restarts >= 1, "expected crash restarts (got {total_restarts})");
    }
    if steps >= 20 {
        assert!(total_recoveries >= 1, "expected transient fault recoveries (got {total_recoveries})");
        assert!(total_beacon_faults >= 1, "expected beacon faults to fire (got {total_beacon_faults})");
        assert!(total_s3_faults >= 1, "expected S3 faults to fire (got {total_s3_faults})");
    }
    if parse_env_seed().is_none() && steps >= 40 {
        assert!(total_reorgs >= 1, "expected unfinalized reorgs across multi-seed run");
        assert!(total_gc_deleted >= 1, "expected GC pack deletions across multi-seed run");
        assert!(
            total_ambiguous_manifest >= 1,
            "expected ambiguous manifest CAS timeout/412 recoveries across seeds"
        );
        assert!(any_resplit, "expected at least one D0 -> D1 contract resplit across seeds");
        assert!(any_period, "expected sync-committee period crossing verification");
    }
}

#[test]
fn dst_long_downtime_forward_catchup_and_contract_resplit() {
    let seed = parse_env_seed().unwrap_or(0xd000_71ae);
    let mut rng = Rng::new(seed);
    let mut cfg = OriginConfig::default();
    cfg.nvme.pin_budget_gib = 0.01;
    cfg.nvme.acct_lru_gib = 0.01;
    cfg.nvme.cold_stor_lru_gib = 0.01;
    cfg.nvme.pin_promote_min_misses = 1.0;
    cfg.packs.epoch_flush_blocks = 32;
    cfg.packs.checkpoint_every_epochs = 2;
    cfg.packs.gc_live_ratio = 0.85;
    cfg.packs.gc_min_pack_mib = 0;
    cfg.packs.gc_delete_delay_epochs = 2;
    cfg.s3.max_in_flight = 8;
    cfg.state.retention_blocks = 256;
    cfg.state.max_unfinalized_blocks = 512;
    cfg.validate().unwrap();

    let nvme_tmp = tempdir().unwrap();
    let nvme_path = nvme_tmp.path().to_path_buf();
    let base_slot = SLOTS_PER_SYNC_COMMITTEE_PERIOD - 10;
    let (mut oracle, genesis_source, beacon) = WorldOracle::new(seed, base_slot);
    let sim_s3 = Arc::new(SimObjectStore::new(seed));

    export_snapshot(Arc::clone(&sim_s3), cfg.clone(), &genesis_source).unwrap();
    verify_snapshot(Arc::clone(&sim_s3), cfg.clone(), Some(oracle.tip_block().hash)).unwrap();

    // Phase 1: Boot live node, sync 4 blocks, flush initial epoch while hot contract is D0.
    let packs1 = Arc::new(PackStore::recover_sparse(Arc::clone(&sim_s3), cfg.clone()).unwrap());
    let nvme1 =
        Arc::new(NvmeTier::open(&nvme_path, cfg.nvme.clone(), packs1.deployment_id()).unwrap());
    let backend1 = Arc::new(TieredBackend::new(Arc::clone(&nvme1), Arc::clone(&packs1)));
    let state1 = Arc::new(NodeState::new(
        Arc::clone(&backend1),
        cfg.clone(),
        ReadView::from_snapshot(packs1.snapshot()),
    ));
    let head1 = SimHeadTracker::new(
        oracle.tip_block().hash,
        oracle.tip_block().slot,
        oracle.tip_block().beacon_root,
    );
    let mut ingestor1 = Ingestor::new(
        head1,
        Arc::clone(&backend1),
        Arc::clone(&state1),
        beacon.clone(),
        cfg.clone(),
    );

    for _ in 0..4 {
        oracle.advance_block(&beacon, 0, 0, None);
    }
    oracle.advance_finality(&beacon, 4);
    ingestor1.poll_once(None).unwrap();
    ingestor1.flush_pending_epoch().unwrap().unwrap();

    let resplit_owner = keccak256(oracle.resplit_contract);
    let second_owner = keccak256(oracle.second_resplit_contract);
    assert_eq!(
        state1.snapshot().finalized.contract_meta(&resplit_owner).unwrap().depth,
        PackDepth::D0,
        "[seed={seed:#x}] hot contract should start at PackDepth::D0"
    );

    let pre_downtime_fin_block = oracle.finalized_block().clone();
    assert_eq!(packs1.manifest().finalized_hash, pre_downtime_fin_block.hash);

    // Phase 2: Crash the node and simulate >300 slots of downtime!
    drop(ingestor1);
    drop(state1);
    drop(backend1);
    drop(packs1);
    drop(nvme1);

    // Wipe NVMe to prove full cold recovery from S3 during long catch-up.
    apply_nvme_crash_mode(&nvme_path, 2);

    let start_downtime_slot = oracle.tip_beacon_slot;
    let mut blocks_during_downtime = 0usize;
    let mut step_idx = 0usize;
    while oracle.tip_beacon_slot.saturating_sub(start_downtime_slot) < 320 {
        step_idx += 1;
        if step_idx % 17 == 0 {
            // Withheld / EMPTY payload slot.
            oracle.advance_empty_payload_slot(&beacon, 0);
        } else {
            let skipped = if step_idx % 13 == 0 { 1 } else { 0 };
            // Push `resplit_contract` past 512 slots (into D1!) across 4 batches during downtime.
            let resplit_batch = if matches!(step_idx, 20 | 60 | 100 | 140) { 140 } else { 0 };
            oracle.advance_block(&beacon, skipped, resplit_batch, Some(oracle.resplit_contract));
            blocks_during_downtime += 1;
        }
    }
    assert!(
        oracle.tip_beacon_slot - start_downtime_slot >= 320,
        "expected >300-slot downtime gap"
    );
    assert!(
        blocks_during_downtime > 256,
        "expected >256 blocks during downtime (got {blocks_during_downtime})"
    );
    // Finalize all but the last 10 blocks so forward catch-up flushes multiple 32-block epochs!
    let fin_delta = oracle.unfinalized_len().saturating_sub(10);
    oracle.advance_finality(&beacon, fin_delta);

    // Phase 3: Restart from S3 (`PackStore::recover_sparse`) and trigger forward slot catch-up!
    let packs2 = Arc::new(PackStore::recover_sparse(Arc::clone(&sim_s3), cfg.clone()).unwrap());
    let nvme2 =
        Arc::new(NvmeTier::open(&nvme_path, cfg.nvme.clone(), packs2.deployment_id()).unwrap());
    let backend2 = Arc::new(TieredBackend::new(Arc::clone(&nvme2), Arc::clone(&packs2)));
    let state2 = Arc::new(NodeState::new(
        Arc::clone(&backend2),
        cfg.clone(),
        ReadView::from_snapshot(packs2.snapshot()),
    ));
    let head2 = SimHeadTracker::new(
        pre_downtime_fin_block.hash,
        pre_downtime_fin_block.slot,
        pre_downtime_fin_block.beacon_root,
    );
    let mut ingestor2 = Ingestor::new(
        head2,
        Arc::clone(&backend2),
        Arc::clone(&state2),
        beacon.clone(),
        cfg.clone(),
    );

    let catchup_rep = ingestor2
        .poll_once(None)
        .unwrap_or_else(|e| panic!("[seed={seed:#x}] forward catch-up failed: {e}"));
    assert_eq!(catchup_rep.applied_blocks, blocks_during_downtime);
    assert_eq!(catchup_rep.tip_hash, oracle.tip_block().hash);
    assert_eq!(catchup_rep.tip_number, oracle.tip_block().number);
    assert!(
        packs2.manifest().seq >= 6,
        "[seed={seed:#x}] expected multiple incremental epoch flushes during catch-up (seq={})",
        packs2.manifest().seq
    );
    let resplit_meta = state2
        .snapshot()
        .finalized
        .contract_meta(&resplit_owner)
        .expect("resplit_contract ContractMeta must exist");
    assert_eq!(
        resplit_meta.depth,
        PackDepth::D1,
        "[seed={seed:#x}] hot contract must have resplit D0 -> D1 (meta={resplit_meta:?})"
    );
    assert!(resplit_meta.approx_leaves > TARGET_STORAGE_LEAVES_PER_BUCKET);

    // Sync-committee period 0 -> 1 crossed during downtime: `/head/updates/0` must be cached!
    let p0 = handle_request(&state2, "/head/updates/0", "");
    assert_eq!(p0.status, 200);
    assert_eq!(p0.header("Cache-Control"), Some(CACHE_IMMUTABLE));

    // Phase 4: Pin a `ReadView` right before `second_resplit_contract` crosses 512 slots (`D0 -> D1`),
    // then flush the resplit epoch and verify the pinned pre-resplit `ReadView` STILL serves 100% valid proofs!
    assert_eq!(
        state2.snapshot().finalized.contract_meta(&second_owner).unwrap().depth,
        PackDepth::D0
    );
    let pinned_pre_resplit_view = state2.snapshot();
    let pinned_pre_resplit_block = oracle.block_by_hash(pinned_pre_resplit_view.tip_hash).clone();

    oracle.advance_block(&beacon, 0, 540, Some(oracle.second_resplit_contract));
    oracle.advance_finality(&beacon, oracle.unfinalized_len());
    ingestor2.poll_once(None).unwrap();
    ingestor2.flush_pending_epoch().unwrap().unwrap();

    assert_eq!(
        state2.snapshot().finalized.contract_meta(&second_owner).unwrap().depth,
        PackDepth::D1,
        "[seed={seed:#x}] second contract must resplit D0 -> D1"
    );

    // Verify the pinned pre-resplit D0 ReadView STILL serves `200` valid proofs matching WorldOracle!
    verify_pinned_view(
        &state2,
        &pinned_pre_resplit_view,
        &pinned_pre_resplit_block,
        &sim_s3.deleted_packs(),
        &format!("[seed={seed:#x} pre-resplit-pinned]"),
    );

    // Verify tip HTTP routes (including both D1 contracts!).
    verify_block_via_http(
        &state2,
        oracle.tip_block(),
        &oracle,
        &mut rng,
        true,
        &format!("[seed={seed:#x} post-resplit-tip]"),
    );

    // Phase 5: Crash + corrupt pinned.idx + recover + full `verify_snapshot`!
    drop(pinned_pre_resplit_view);
    drop(ingestor2);
    drop(state2);
    drop(backend2);
    drop(packs2);
    drop(nvme2);

    apply_nvme_crash_mode(&nvme_path, 0); // corrupt pinned.idx!
    let packs3 = Arc::new(PackStore::recover_sparse(Arc::clone(&sim_s3), cfg.clone()).unwrap());
    let nvme3 =
        Arc::new(NvmeTier::open(&nvme_path, cfg.nvme.clone(), packs3.deployment_id()).unwrap());
    let backend3 = Arc::new(TieredBackend::new(Arc::clone(&nvme3), Arc::clone(&packs3)));
    let state3 = Arc::new(NodeState::new(
        Arc::clone(&backend3),
        cfg.clone(),
        ReadView::from_snapshot(packs3.snapshot()),
    ));
    verify_block_via_http(
        &state3,
        oracle.tip_block(),
        &oracle,
        &mut rng,
        true,
        &format!("[seed={seed:#x} post-corrupt-restart]"),
    );

    let vrep = verify_snapshot(Arc::clone(&sim_s3), cfg, Some(oracle.tip_block().hash)).unwrap();
    assert_eq!(vrep.block_number, oracle.tip_block().number);
    assert_eq!(vrep.state_root, oracle.tip_block().state_root);
    assert_eq!(vrep.accounts_verified, oracle.tip_block().state.accounts.len() as u64);
    assert_eq!(
        vrep.contracts_verified,
        oracle.tip_block().state.non_empty_storage_contracts() as u64
    );
}

#[test]
fn dst_zombie_writer_split_brain_fence_halts_safely() {
    let seed = parse_env_seed().unwrap_or(0xdead_fe0c);
    let mut cfg = OriginConfig::default();
    cfg.nvme.pin_budget_gib = 0.01;
    cfg.nvme.acct_lru_gib = 0.01;
    cfg.nvme.cold_stor_lru_gib = 0.01;
    cfg.packs.epoch_flush_blocks = 2;
    cfg.packs.checkpoint_every_epochs = 2;
    cfg.packs.gc_min_pack_mib = 0;
    cfg.packs.gc_delete_delay_epochs = 1;
    cfg.validate().unwrap();

    let nvme_tmp = tempdir().unwrap();
    let (mut oracle, genesis_source, beacon) = WorldOracle::new(seed, 500);
    let sim_s3 = Arc::new(SimObjectStore::new(seed));

    export_snapshot(Arc::clone(&sim_s3), cfg.clone(), &genesis_source).unwrap();

    let packs = Arc::new(PackStore::recover_sparse(Arc::clone(&sim_s3), cfg.clone()).unwrap());
    let nvme =
        Arc::new(NvmeTier::open(nvme_tmp.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap());
    let backend = Arc::new(TieredBackend::new(Arc::clone(&nvme), Arc::clone(&packs)));
    let state = Arc::new(NodeState::new(
        Arc::clone(&backend),
        cfg.clone(),
        ReadView::from_snapshot(packs.snapshot()),
    ));
    let head = SimHeadTracker::new(
        oracle.tip_block().hash,
        oracle.tip_block().slot,
        oracle.tip_block().beacon_root,
    );
    let mut ingestor = Ingestor::new(
        head,
        Arc::clone(&backend),
        Arc::clone(&state),
        beacon.clone(),
        cfg.clone(),
    );

    // ------------------------------------------------------------------------
    // Sub-test A: Ambiguous self-commit Backend timeout -> MUST recover cleanly!
    // ------------------------------------------------------------------------
    oracle.advance_block(&beacon, 0, 0, None);
    oracle.advance_block(&beacon, 0, 0, None);
    oracle.advance_finality(&beacon, 2);

    sim_s3.force_next_manifest_ambiguous(AmbiguousKind::BackendTimeout);
    let rep_a = ingestor
        .poll_once(None)
        .expect("ambiguous self-commit Backend timeout must recover cleanly");
    assert!(rep_a.epoch_flushed.is_some());
    assert_eq!(packs.manifest().seq, 2);
    assert_eq!(packs.manifest().finalized_hash, oracle.tip_block().hash);
    assert_eq!(state.snapshot().finalized_hash, oracle.tip_block().hash);
    assert_eq!(sim_s3.stats().ambiguous_timeouts, 1);

    // ------------------------------------------------------------------------
    // Sub-test B: Ambiguous self-commit retry-412 -> MUST recover cleanly!
    // ------------------------------------------------------------------------
    oracle.advance_block(&beacon, 0, 0, None);
    oracle.advance_block(&beacon, 0, 0, None);
    oracle.advance_finality(&beacon, 2);

    sim_s3.force_next_manifest_ambiguous(AmbiguousKind::Retry412);
    let rep_b = ingestor
        .poll_once(None)
        .expect("ambiguous self-commit retry-412 must recover cleanly");
    assert!(rep_b.epoch_flushed.is_some());
    assert_eq!(packs.manifest().seq, 3);
    assert_eq!(packs.manifest().finalized_hash, oracle.tip_block().hash);
    assert_eq!(state.snapshot().finalized_hash, oracle.tip_block().hash);
    assert_eq!(sim_s3.stats().ambiguous_412s, 1);

    let pre_fence_fin_hash = state.snapshot().finalized_hash;
    let pre_fence_nvme_stats = nvme.stats();

    // ------------------------------------------------------------------------
    // Sub-test C: Competing zombie writer advances manifest.json -> FATAL FENCE!
    // ------------------------------------------------------------------------
    let (zombie_manifest, zombie_etag) = sim_s3.inject_zombie_writer_manifest();
    assert_eq!(zombie_manifest.seq, 4);

    // Advance 2 more finalized blocks so the fenced writer attempts an epoch flush.
    oracle.advance_block(&beacon, 0, 0, None);
    oracle.advance_block(&beacon, 0, 0, None);
    oracle.advance_finality(&beacon, 2);

    let shutdown = Arc::new(AtomicBool::new(false));
    let err = ingestor
        .run_loop(Arc::clone(&shutdown), Duration::from_millis(5))
        .expect_err("fenced writer must halt immediately on competing manifest");
    assert!(err.is_fatal(), "PreconditionFailed fence must be fatal, got {err:?}");
    assert!(
        matches!(err, IngestError::Store(StoreError::PreconditionFailed(_))),
        "expected IngestError::Store(StoreError::PreconditionFailed), got {err:?}"
    );

    // 1. `/healthz` reports `"halted"`.
    let hz = handle_request(&state, "/healthz", "");
    assert_eq!(hz.status, 200);
    let health: HealthStatus = serde_json::from_slice(&hz.body).unwrap();
    assert_eq!(health.status, "halted", "fenced node must report halted health");

    // 2. Local NodeState finalized head & PackStore manifest did NOT advance past epoch 3.
    assert_eq!(state.snapshot().finalized_hash, pre_fence_fin_hash);
    assert_eq!(packs.manifest().seq, 3);
    assert_eq!(packs.manifest().finalized_hash, pre_fence_fin_hash);

    // 3. S3 `manifest.json` was NOT overwritten (still holds the zombie writer's manifest & ETag!).
    let s3_manifest_obj = sim_s3.inner().get_object(MANIFEST_KEY).unwrap();
    assert_eq!(s3_manifest_obj.etag, zombie_etag);
    let s3_manifest: Manifest = serde_json::from_slice(&s3_manifest_obj.bytes).unwrap();
    assert_eq!(s3_manifest, zombie_manifest);

    // 4. Local NVMe pinned store was NOT modified/corrupted by the rejected epoch flush.
    let post_fence_nvme_stats = nvme.stats();
    assert_eq!(post_fence_nvme_stats.pinned_contracts, pre_fence_nvme_stats.pinned_contracts);
    assert_eq!(post_fence_nvme_stats.pinned_bytes, pre_fence_nvme_stats.pinned_bytes);
}
