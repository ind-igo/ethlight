//! M4 Real Mainnet Replay & Benchmark tool for `ethlight-bal`.
//!
//! Exercises the full execution-free EIP-7928 BAL origin stack against a real
//! frozen/minimal `reth` mainnet datadir:
//!
//! 1. **Phase 1 — Streaming `RethSnapshotSource` Live Smoke Check:**
//!    Streams 10,000 real mainnet hashed accounts, 100 contracts' storage tries,
//!    and 1,000 real bytecodes directly from `RethSnapshotSource`, checking
//!    strictly ascending keys, keccak code hashes, and throughput.
//! 2. **Phase 2 — Exact Mainnet Sub-State & EIP-7928 BAL Synthesis (Backward Unwind):**
//!    Scans the last `N` blocks ending at reth's `Finish` checkpoint, loads
//!    exact post-state + untouched neighbor slots (exercising both `D0` and `D1`
//!    storage depths), unwinds `AccountChangeSets` and `StorageChangeSets`
//!    backward to synthesize exact pre-state (`MemSnapshotSource`) and `N`
//!    canonical EIP-7928 BALs, and builds verified Amsterdam/Gloas envelopes
//!    cross-checked against an independent `BTreeMap` + `HashBuilder` oracle.
//! 3. **Phase 3 — Full `ethlight-bal` Stack Bootstrap, Verify, Replay, & Metrics:**
//!    Bootstraps into `MemObjectStore` via `export_snapshot` + `verify_snapshot`,
//!    wires `PackStore` + on-disk `NvmeTier` + `TieredBackend` + `BalState` +
//!    `Ingestor`, replays all `N` blocks, flushes finalized epochs with Pareto
//!    NVMe rebalancing and generational GC, cryptographically verifies live
//!    `/v1/a` and `/v1/s` HTTP tiles via `ethlight_tile::check`/`read`, tests
//!    clean restart recovery, and runs post-replay `verify_snapshot`.

use alloy_eip7928::{
    AccountChanges, BalanceChange, BlockAccessIndex, CodeChange, NonceChange, SlotChanges,
    StorageChange,
};
use alloy_primitives::{fixed_bytes, keccak256, Address, Bytes, B256, B64, KECCAK256_EMPTY, U256};
use alloy_rlp::{Decodable, Encodable, Header as RlpHeader};
use alloy_trie::{Nibbles, TrieAccount, EMPTY_ROOT_HASH};
use clap::Parser;
use ethlight_bal::{
    bootstrap::{
        export_snapshot, verify_snapshot, MemSnapshotSource, RethSnapshotSource, SnapshotAccount,
        StateSnapshotSource,
    },
    http,
    ingest::{BeaconSource, HeadTracker, IngestError, Ingestor},
    nvme::NvmeTier,
    packs::{pack_key, EpochFlushReport, PackStore},
    state::{BalState, ReadView},
    store::{MemObjectStore, ObjectStore},
    tiered::TieredBackend,
    trie_upd::{apply_parsed_bal, coalesce_bal, StateReader},
    OriginConfig,
};
use ethlight_head::{
    verify_rlp_header, ExecutionRef, FinalityAdvance as HeadFinalityAdvance,
    OptimisticAdvance as HeadOptimisticAdvance, VerifiedEnvelope,
};
use ethlight_tile::{check as tile_check, read as tile_read, Cache as TileCache, Outcome, MAX_TILE};
use reth_ethereum::{
    provider::{
        db::{
            cursor::{DbCursorRO, DbDupCursorRO},
            database::Database,
            mdbx::DatabaseArguments,
            open_db_read_only, tables,
            transaction::DbTx,
        },
        providers::StaticFileProvider,
    },
    storage::{ChangeSetReader, HeaderProvider, StorageChangeSetReader},
    EthPrimitives,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

const EMPTY_OMMERS_HASH: B256 =
    fixed_bytes!("1dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347");
const MIB: f64 = 1024.0 * 1024.0;
const SMOKE_ACCOUNTS_TARGET: usize = 10_000;
const SMOKE_CONTRACTS_TARGET: usize = 100;
const SMOKE_SLOTS_PER_CONTRACT_CAP: usize = 2_000;
const SMOKE_BYTECODES_TARGET: usize = 1_000;
const SMALL_NEIGHBOR_SLOTS: usize = 16;
const HOT_NEIGHBOR_SLOTS: usize = 600;
const HOT_CONTRACTS_TO_EXPAND: usize = 2;

#[derive(Parser, Debug)]
#[command(
    name = "mainnet_replay",
    about = "M4 Real Mainnet Replay & Benchmark for ethlight-bal over a frozen reth datadir"
)]
struct Args {
    /// Path to frozen/minimal reth datadir (containing db/ and static_files/).
    #[arg(long, default_value = "/Users/indigo/reth/data")]
    datadir: PathBuf,

    /// Number of trailing mainnet blocks ending at reth's Finish checkpoint to replay.
    #[arg(long, default_value_t = 500)]
    blocks: u64,

    /// Blocks per finalized epoch flush (S3 pack commit + NVMe rebalance).
    #[arg(long, default_value_t = 64)]
    epoch_blocks: u64,

    /// Local NVMe Pareto-pinned contract budget in MiB.
    #[arg(long, default_value_t = 64.0)]
    pin_mib: f64,

    /// Local NVMe account subtree LRU budget in MiB.
    #[arg(long, default_value_t = 32.0)]
    acct_lru_mib: f64,

    /// Local NVMe cold-storage subtree LRU budget in MiB.
    #[arg(long, default_value_t = 16.0)]
    stor_lru_mib: f64,

    /// Optional directory for on-disk NVMe cache (defaults to a temporary directory).
    #[arg(long)]
    nvme_dir: Option<PathBuf>,

    /// Verify random account & storage tiles via http::handle_request every K blocks.
    #[arg(long, default_value_t = 50)]
    verify_every: u64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if args.blocks == 0 {
        return Err("--blocks must be >= 1".into());
    }
    if args.epoch_blocks == 0 {
        return Err("--epoch-blocks must be >= 1".into());
    }

    println!("========================================================================");
    println!("  ethlight-bal M4 Real Mainnet Replay & Benchmark");
    println!("========================================================================");
    println!(
        "Config: datadir={} | blocks={} | epoch={} | pin={:.1} MiB | acct_lru={:.1} MiB | stor_lru={:.1} MiB | verify_every={}",
        args.datadir.display(),
        args.blocks,
        args.epoch_blocks,
        args.pin_mib,
        args.acct_lru_mib,
        args.stor_lru_mib,
        args.verify_every,
    );

    // Phase 1: Live smoke check of streaming RethSnapshotSource.
    run_phase1_smoke_check(&args.datadir)?;

    // Phase 2: Backward unwind & exact mainnet sub-state + EIP-7928 BAL synthesis.
    let synth = run_phase2_synthesize_window(&args.datadir, args.blocks, args.epoch_blocks)?;

    // Phase 3: Full ethlight-bal stack bootstrap, verify, replay, restart, & post-verify.
    run_phase3_replay_and_benchmark(&args, synth)?;

    Ok(())
}

// ============================================================================
// Phase 1: Streaming RethSnapshotSource Live Smoke Check
// ============================================================================

fn run_phase1_smoke_check(datadir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n--- Phase 1: Streaming RethSnapshotSource Live Smoke Check ---");
    let t0 = Instant::now();
    let src = RethSnapshotSource::open(datadir, None)?;
    println!(
        "Opened RethSnapshotSource in {:.2}s: block={} hash={:#x} state_root={:#x}",
        t0.elapsed().as_secs_f64(),
        src.block_number(),
        src.block_hash(),
        src.state_root(),
    );

    // 1a. Stream first 10,000 hashed accounts (verify strictly ascending order).
    let t_acct = Instant::now();
    let mut prev_owner: Option<B256> = None;
    let mut acct_count = 0usize;
    let mut candidate_contracts: Vec<B256> = Vec::with_capacity(SMOKE_CONTRACTS_TARGET * 4);
    for item in src.accounts()? {
        let (owner, acc) = item?;
        if let Some(prev) = prev_owner {
            if owner <= prev {
                return Err(format!(
                    "Phase 1: accounts not strictly ascending: {owner:#x} after {prev:#x}"
                )
                .into());
            }
        }
        prev_owner = Some(owner);
        acct_count += 1;
        if acc.code_hash != KECCAK256_EMPTY && candidate_contracts.len() < SMOKE_CONTRACTS_TARGET * 4
        {
            candidate_contracts.push(owner);
        }
        if acct_count >= SMOKE_ACCOUNTS_TARGET {
            break;
        }
    }
    let dt_acct = t_acct.elapsed().as_secs_f64().max(1e-9);
    println!(
        "  Accounts:  {:>6} streamed in {:>6.3}s ({:>9.0} accts/s) [strictly ascending OK]",
        acct_count,
        dt_acct,
        acct_count as f64 / dt_acct,
    );

    // 1b. Stream storage iterators for 100 contracts (verify strictly ascending hashed slots).
    let t_stor = Instant::now();
    let mut contracts_checked = 0usize;
    let mut non_empty_contracts = 0usize;
    let mut total_slots_checked = 0usize;
    for owner in candidate_contracts {
        if contracts_checked >= SMOKE_CONTRACTS_TARGET {
            break;
        }
        let mut prev_slot: Option<B256> = None;
        let mut slots_in_contract = 0usize;
        for slot_item in src.contract_storage(owner)? {
            let (hslot, val) = slot_item?;
            if let Some(prev) = prev_slot {
                if hslot <= prev {
                    return Err(format!(
                        "Phase 1: storage for {owner:#x} not strictly ascending: {hslot:#x} after {prev:#x}"
                    )
                    .into());
                }
            }
            if val.is_zero() {
                return Err(format!(
                    "Phase 1: RethSnapshotSource yielded zero storage value for {owner:#x}/{hslot:#x}"
                )
                .into());
            }
            prev_slot = Some(hslot);
            slots_in_contract += 1;
            total_slots_checked += 1;
            if slots_in_contract >= SMOKE_SLOTS_PER_CONTRACT_CAP {
                break;
            }
        }
        contracts_checked += 1;
        if slots_in_contract > 0 {
            non_empty_contracts += 1;
        }
    }
    let dt_stor = t_stor.elapsed().as_secs_f64().max(1e-9);
    println!(
        "  Storage:   {:>6} contracts ({} non-empty, {} slots) in {:>6.3}s ({:>9.0} slots/s) [strictly ascending OK]",
        contracts_checked,
        non_empty_contracts,
        total_slots_checked,
        dt_stor,
        total_slots_checked as f64 / dt_stor,
    );

    // 1c. Stream first 1,000 bytecodes (verify keccak256(code) == code_hash).
    let t_code = Instant::now();
    let mut code_count = 0usize;
    let mut code_bytes = 0usize;
    for item in src.bytecodes()? {
        let (code_hash, code) = item?;
        let actual = keccak256(&code);
        if actual != code_hash {
            return Err(format!(
                "Phase 1: bytecode hash mismatch: expected {code_hash:#x}, got {actual:#x}"
            )
            .into());
        }
        code_count += 1;
        code_bytes += code.len();
        if code_count >= SMOKE_BYTECODES_TARGET {
            break;
        }
    }
    let dt_code = t_code.elapsed().as_secs_f64().max(1e-9);
    println!(
        "  Bytecodes: {:>6} streamed ({:.2} MiB) in {:>6.3}s ({:>9.0} codes/s) [keccak256 OK]",
        code_count,
        code_bytes as f64 / MIB,
        dt_code,
        code_count as f64 / dt_code,
    );
    println!("Phase 1 PASSED in {:.2}s.", t0.elapsed().as_secs_f64());
    Ok(())
}

// ============================================================================
// Phase 2: Exact Mainnet Sub-State & EIP-7928 BAL Synthesis (Backward Unwind)
// ============================================================================

/// Lightweight snapshot of real mainnet header metadata used when constructing
/// canonical 23-field Amsterdam/Gloas RLP headers for replay blocks.
#[derive(Clone)]
struct RealHeaderTemplate {
    number: u64,
    beneficiary: Address,
    transactions_root: B256,
    receipts_root: B256,
    logs_bloom: [u8; 256],
    gas_limit: u64,
    gas_used: u64,
    timestamp: u64,
    extra_data: Bytes,
    mix_hash: B256,
    base_fee_per_gas: U256,
    withdrawals_root: B256,
    blob_gas_used: u64,
    excess_blob_gas: u64,
    parent_beacon_block_root: B256,
    requests_hash: B256,
}

impl RealHeaderTemplate {
    fn fallback(number: u64) -> Self {
        Self {
            number,
            beneficiary: Address::ZERO,
            transactions_root: EMPTY_ROOT_HASH,
            receipts_root: EMPTY_ROOT_HASH,
            logs_bloom: [0u8; 256],
            gas_limit: 30_000_000,
            gas_used: 0,
            timestamp: 1_700_000_000u64.saturating_add(number.saturating_mul(12)),
            extra_data: Bytes::new(),
            mix_hash: B256::ZERO,
            base_fee_per_gas: U256::from(1_000_000_000u64),
            withdrawals_root: EMPTY_ROOT_HASH,
            blob_gas_used: 0,
            excess_blob_gas: 0,
            parent_beacon_block_root: B256::ZERO,
            requests_hash: B256::from_slice(&Sha256::new().finalize()),
        }
    }

    fn encode_amsterdam_rlp(
        &self,
        parent_hash: B256,
        state_root: B256,
        bal_hash: B256,
        slot_number: u64,
    ) -> Vec<u8> {
        let mut payload = Vec::with_capacity(640);
        parent_hash.encode(&mut payload); // 0: parent_hash
        EMPTY_OMMERS_HASH.encode(&mut payload); // 1: ommers_hash
        self.beneficiary.encode(&mut payload); // 2: beneficiary
        state_root.encode(&mut payload); // 3: state_root
        self.transactions_root.encode(&mut payload); // 4: transactions_root
        self.receipts_root.encode(&mut payload); // 5: receipts_root
        self.logs_bloom.as_slice().encode(&mut payload); // 6: logs_bloom
        U256::ZERO.encode(&mut payload); // 7: difficulty
        self.number.encode(&mut payload); // 8: number
        self.gas_limit.encode(&mut payload); // 9: gas_limit
        self.gas_used.encode(&mut payload); // 10: gas_used
        self.timestamp.encode(&mut payload); // 11: timestamp
        self.extra_data.as_ref().encode(&mut payload); // 12: extra_data
        self.mix_hash.encode(&mut payload); // 13: mix_hash
        B64::ZERO.encode(&mut payload); // 14: nonce
        self.base_fee_per_gas.encode(&mut payload); // 15: base_fee_per_gas
        self.withdrawals_root.encode(&mut payload); // 16: withdrawals_root
        self.blob_gas_used.encode(&mut payload); // 17: blob_gas_used
        self.excess_blob_gas.encode(&mut payload); // 18: excess_blob_gas
        self.parent_beacon_block_root.encode(&mut payload); // 19: parent_beacon_block_root
        self.requests_hash.encode(&mut payload); // 20: requests_hash
        bal_hash.encode(&mut payload); // 21: block_access_list_hash
        slot_number.encode(&mut payload); // 22: slot_number

        let mut out = Vec::with_capacity(payload.len() + 4);
        RlpHeader { list: true, payload_length: payload.len() }.encode(&mut out);
        out.extend_from_slice(&payload);
        out
    }
}

/// Pre-computed tile verification sample for one block (against independent oracle).
#[derive(Clone)]
struct BlockVerifySample {
    accounts: Vec<(B256, Option<SnapshotAccount>)>,
    /// `(owner, hashed_slot, expected_value)` for storage verification.
    slots: Vec<(B256, B256, U256)>,
    sample_code_hash: Option<B256>,
}

struct SynthesizedBlock {
    envelope: VerifiedEnvelope,
    verify_sample: BlockVerifySample,
}

struct SynthesizedWindow {
    start_block: u64,
    end_block: u64,
    pre_state: MemSnapshotSource,
    blocks: Vec<SynthesizedBlock>,
    final_oracle_state_root: B256,
    total_account_mutations: u64,
    total_slot_mutations: u64,
    neighbor_slots_added: u64,
    d1_expanded_contracts: usize,
}

struct RawBlockChangeset {
    block: u64,
    accts: Vec<(Address, Option<SnapshotAccount>)>,
    stors: Vec<(Address, B256, U256)>,
}

/// In-memory reference MPT state for fast per-block oracle `state_root`
/// computation, cross-checked periodically and at the final block against an
/// independent plain-`BTreeMap` `HashBuilder` oracle.
struct RefTrieOracle {
    account_nodes: HashMap<Nibbles, Vec<u8>>,
    storage_nodes: HashMap<(B256, Nibbles), Vec<u8>>,
    state_root: B256,
}

impl StateReader for RefTrieOracle {
    fn get_account_node(&self, path: &Nibbles, hash: &B256) -> Result<Option<Vec<u8>>, String> {
        Ok(self.account_nodes.get(path).filter(|n| keccak256(n) == *hash).cloned())
    }

    fn get_storage_node(
        &self,
        owner: &B256,
        path: &Nibbles,
        hash: &B256,
    ) -> Result<Option<Vec<u8>>, String> {
        Ok(self.storage_nodes.get(&(*owner, *path)).filter(|n| keccak256(n) == *hash).cloned())
    }
}

impl RefTrieOracle {
    fn from_snapshot(src: &MemSnapshotSource) -> Result<Self, Box<dyn std::error::Error>> {
        let mut account_nodes = HashMap::new();
        let mut storage_nodes = HashMap::new();

        // Build exact MPT nodes for every contract's storage trie and the account trie
        // using alloy_trie::HashBuilder + ProofRetainer over all keys.
        let mut acct_leaves: Vec<(Nibbles, Vec<u8>)> = Vec::with_capacity(src.accounts.len());
        for (&owner, &acc) in &src.accounts {
            let storage_root = match src.storage.get(&owner) {
                Some(slots) if !slots.is_empty() => {
                    let leaves: Vec<(Nibbles, Vec<u8>)> = slots
                        .iter()
                        .filter(|(_, v)| !v.is_zero())
                        .map(|(&hslot, &val)| (Nibbles::unpack(hslot), alloy_rlp::encode(val)))
                        .collect();
                    if leaves.is_empty() {
                        EMPTY_ROOT_HASH
                    } else {
                        let targets: Vec<Nibbles> = leaves.iter().map(|(k, _)| *k).collect();
                        let mut hb = alloy_trie::HashBuilder::default()
                            .with_proof_retainer(alloy_trie::proof::ProofRetainer::from_iter(targets));
                        for (k, v) in &leaves {
                            hb.add_leaf(*k, v);
                        }
                        let root = hb.root();
                        for (p, raw) in hb.take_proof_nodes().into_nodes_sorted() {
                            storage_nodes.insert((owner, p), raw.to_vec());
                        }
                        root
                    }
                }
                _ => EMPTY_ROOT_HASH,
            };
            let trie_acc = TrieAccount {
                nonce: acc.nonce,
                balance: acc.balance,
                storage_root,
                code_hash: acc.code_hash,
            };
            acct_leaves.push((Nibbles::unpack(owner), alloy_rlp::encode(&trie_acc)));
        }

        let state_root = if acct_leaves.is_empty() {
            EMPTY_ROOT_HASH
        } else {
            let targets: Vec<Nibbles> = acct_leaves.iter().map(|(k, _)| *k).collect();
            let mut hb = alloy_trie::HashBuilder::default()
                .with_proof_retainer(alloy_trie::proof::ProofRetainer::from_iter(targets));
            for (k, v) in &acct_leaves {
                hb.add_leaf(*k, v);
            }
            let root = hb.root();
            for (p, raw) in hb.take_proof_nodes().into_nodes_sorted() {
                account_nodes.insert(p, raw.to_vec());
            }
            root
        };

        if state_root != src.state_root {
            return Err(format!(
                "RefTrieOracle initial root {state_root:#x} != MemSnapshotSource root {:#x}",
                src.state_root
            )
            .into());
        }

        Ok(Self { account_nodes, storage_nodes, state_root })
    }

    fn apply_bal(&mut self, bal: &[AccountChanges]) -> Result<B256, Box<dyn std::error::Error>> {
        let t = apply_parsed_bal(self, self.state_root, bal)?;
        for (p, _) in &t.account_delta.deleted {
            self.account_nodes.remove(p);
        }
        for (p, _, rlp) in &t.account_delta.written {
            self.account_nodes.insert(*p, rlp.clone());
        }
        for (&owner, delta) in &t.storage_deltas {
            for (p, _) in &delta.deleted {
                self.storage_nodes.remove(&(owner, *p));
            }
            for (p, _, rlp) in &delta.written {
                self.storage_nodes.insert((owner, *p), rlp.clone());
            }
        }
        self.state_root = t.new_state_root;
        Ok(self.state_root)
    }
}

/// Apply a BAL directly onto a plain `MemSnapshotSource` (`BTreeMap`s) so we
/// can cross-check `RefTrieOracle` against an independent from-scratch
/// `HashBuilder` root calculation.
fn apply_bal_to_plain_state(
    plain: &mut MemSnapshotSource,
    bal: &[AccountChanges],
) -> Result<(), Box<dyn std::error::Error>> {
    let coalesced = coalesce_bal(bal)?;
    for ca in coalesced {
        for &(_, hslot, val) in &ca.storage {
            plain.insert_storage(ca.owner, hslot, val);
        }
        let has_storage = plain.storage.get(&ca.owner).is_some_and(|m| !m.is_empty());
        let base = plain
            .accounts
            .get(&ca.owner)
            .copied()
            .unwrap_or_else(|| SnapshotAccount::eoa(0, U256::ZERO));
        let nonce = ca.nonce.unwrap_or(base.nonce);
        let balance = ca.balance.unwrap_or(base.balance);
        let code_hash = match ca.code {
            Some((ch, bytes)) => {
                if !bytes.is_empty() {
                    plain.bytecodes.insert(ch, bytes);
                }
                ch
            }
            None => base.code_hash,
        };
        let is_empty =
            nonce == 0 && balance.is_zero() && code_hash == KECCAK256_EMPTY && !has_storage;
        if is_empty {
            plain.accounts.remove(&ca.owner);
        } else {
            plain.accounts.insert(ca.owner, SnapshotAccount { nonce, balance, code_hash });
        }
    }
    Ok(())
}

fn load_header_template<Tx: DbTx>(
    sf: &StaticFileProvider<EthPrimitives>,
    tx: &Tx,
    block_number: u64,
) -> RealHeaderTemplate {
    let hdr_opt = sf
        .header_by_number(block_number)
        .ok()
        .flatten()
        .or_else(|| tx.get::<tables::Headers>(block_number).ok().flatten());
    let Some(h) = hdr_opt else {
        return RealHeaderTemplate::fallback(block_number);
    };
    RealHeaderTemplate {
        number: h.number,
        beneficiary: h.beneficiary,
        transactions_root: h.transactions_root,
        receipts_root: h.receipts_root,
        logs_bloom: *h.logs_bloom.0,
        gas_limit: h.gas_limit,
        gas_used: h.gas_used,
        timestamp: h.timestamp,
        extra_data: h.extra_data,
        mix_hash: h.mix_hash,
        base_fee_per_gas: U256::from(h.base_fee_per_gas.unwrap_or(1_000_000_000)),
        withdrawals_root: h.withdrawals_root.unwrap_or(EMPTY_ROOT_HASH),
        blob_gas_used: h.blob_gas_used.unwrap_or(0),
        excess_blob_gas: h.excess_blob_gas.unwrap_or(0),
        parent_beacon_block_root: h.parent_beacon_block_root.unwrap_or(B256::ZERO),
        requests_hash: h
            .requests_hash
            .unwrap_or_else(|| B256::from_slice(&Sha256::new().finalize())),
    }
}

fn is_empty_account(acc: &SnapshotAccount, has_storage: bool) -> bool {
    acc.nonce == 0 && acc.balance.is_zero() && acc.code_hash == KECCAK256_EMPTY && !has_storage
}

fn run_phase2_synthesize_window(
    datadir: &Path,
    blocks: u64,
    epoch_blocks: u64,
) -> Result<SynthesizedWindow, Box<dyn std::error::Error>> {
    println!("\n--- Phase 2: Exact Mainnet Sub-State & EIP-7928 BAL Synthesis ---");
    let t0 = Instant::now();

    let sf = StaticFileProvider::<EthPrimitives>::read_only(datadir.join("static_files"))?;
    let db = open_db_read_only(datadir.join("db"), DatabaseArguments::default())?;
    let mut tx = db.tx()?;
    tx.disable_long_read_transaction_safety();

    let end_block = tx
        .get::<tables::StageCheckpoints>("Finish".to_owned())?
        .map(|c| c.block_number)
        .ok_or("reth Finish stage checkpoint not found")?;
    let start_block = end_block.saturating_sub(blocks.saturating_sub(1));
    if start_block == 0 {
        return Err("start_block must be >= 1".into());
    }
    let anchor_block = start_block - 1;
    let total_blocks = (end_block - start_block + 1) as usize;

    println!(
        "Scanning mainnet changesets for blocks {}..={} ({} blocks, anchor={})...",
        start_block, end_block, total_blocks, anchor_block
    );

    // 1. Scan AccountChangeSets + StorageChangeSets across start_block..=end_block.
    let mut block_changesets: Vec<RawBlockChangeset> = Vec::with_capacity(total_blocks);
    let mut touched_addrs: HashSet<Address> = HashSet::with_capacity(total_blocks * 128);
    let mut touched_slots: HashMap<Address, HashSet<B256>> =
        HashMap::with_capacity(total_blocks * 32);
    let mut slot_write_freq: HashMap<Address, usize> = HashMap::new();

    let mut acct_cs_cur = tx.cursor_dup_read::<tables::AccountChangeSets>()?;
    let mut stor_cs_cur = tx.cursor_dup_read::<tables::StorageChangeSets>()?;

    for b in start_block..=end_block {
        let mut raw_accts = sf.account_block_changeset(b).unwrap_or_default();
        if raw_accts.is_empty() {
            if let Ok(mut walker) = acct_cs_cur.walk_dup(Some(b), None) {
                while let Some(Ok((_, entry))) = walker.next() {
                    raw_accts.push(entry);
                }
            }
        }

        let mut raw_stors = sf.storage_changeset(b).unwrap_or_default();
        if raw_stors.is_empty() {
            let start_key = reth_ethereum::provider::db::models::BlockNumberAddress((b, Address::ZERO));
            if let Ok(mut walker) = stor_cs_cur.walk_range(start_key..) {
                while let Some(Ok((ba, entry))) = walker.next() {
                    if ba.block_number() != b {
                        break;
                    }
                    raw_stors.push((ba, entry));
                }
            }
        }

        let mut accts = Vec::with_capacity(raw_accts.len());
        for a in raw_accts {
            touched_addrs.insert(a.address);
            let info = a.info.map(|acc| SnapshotAccount {
                nonce: acc.nonce,
                balance: acc.balance,
                code_hash: acc.get_bytecode_hash(),
            });
            accts.push((a.address, info));
        }

        let mut stors = Vec::with_capacity(raw_stors.len());
        for (ba, entry) in raw_stors {
            let addr = ba.address();
            touched_addrs.insert(addr);
            touched_slots.entry(addr).or_default().insert(entry.key);
            *slot_write_freq.entry(addr).or_insert(0) += 1;
            stors.push((addr, entry.key, entry.value));
        }

        block_changesets.push(RawBlockChangeset { block: b, accts, stors });
    }

    let total_touched_slot_pairs: usize = touched_slots.values().map(HashSet::len).sum();
    println!(
        "  Scanned {} blocks in {:.2}s: {} unique addresses, {} unique contracts w/ storage, {} unique (addr, slot) pairs",
        total_blocks,
        t0.elapsed().as_secs_f64(),
        touched_addrs.len(),
        touched_slots.len(),
        total_touched_slot_pairs,
    );

    // 2. Load exact end-of-window (end_block) post-state from MDBX.
    let t_load = Instant::now();
    let mut addr_hash: HashMap<Address, B256> = HashMap::with_capacity(touched_addrs.len());
    let mut cur_accounts: HashMap<Address, Option<SnapshotAccount>> =
        HashMap::with_capacity(touched_addrs.len());
    for &addr in &touched_addrs {
        let owner = keccak256(addr);
        addr_hash.insert(addr, owner);
        let acc = tx.get::<tables::HashedAccounts>(owner)?.map(|a| SnapshotAccount {
            nonce: a.nonce,
            balance: a.balance,
            code_hash: a.get_bytecode_hash(),
        });
        cur_accounts.insert(addr, acc);
    }

    let mut storage_cur = tx.cursor_dup_read::<tables::HashedStorages>()?;
    let mut cur_storage: HashMap<Address, HashMap<B256, U256>> =
        HashMap::with_capacity(touched_slots.len());
    let mut touched_hashed_slots: HashMap<Address, HashSet<B256>> =
        HashMap::with_capacity(touched_slots.len());

    for (&addr, raw_slots) in &touched_slots {
        let owner = addr_hash[&addr];
        let mut slot_map = HashMap::with_capacity(raw_slots.len());
        let mut hset = HashSet::with_capacity(raw_slots.len());
        for &raw_slot in raw_slots {
            let hslot = keccak256(raw_slot);
            hset.insert(hslot);
            let val = match storage_cur.seek_by_key_subkey(owner, hslot)? {
                Some(entry) if entry.key == hslot => entry.value,
                _ => U256::ZERO,
            };
            slot_map.insert(raw_slot, val);
        }
        cur_storage.insert(addr, slot_map);
        touched_hashed_slots.insert(addr, hset);
    }
    println!("  Loaded end_block post-state from MDBX in {:.2}s", t_load.elapsed().as_secs_f64());

    // Helper to fetch and verify bytecode from MDBX with an in-memory cache.
    let mut bytecode_cache: HashMap<B256, Option<Bytes>> = HashMap::new();
    let mut fetch_bytecode = |code_hash: B256| -> Result<Option<Bytes>, Box<dyn std::error::Error>> {
        if code_hash == KECCAK256_EMPTY {
            return Ok(Some(Bytes::new()));
        }
        if let Some(cached) = bytecode_cache.get(&code_hash) {
            return Ok(cached.clone());
        }
        let loaded = match tx.get::<tables::Bytecodes>(code_hash)? {
            Some(code) => {
                let raw = code.original_bytes();
                if keccak256(&raw) == code_hash {
                    Some(raw)
                } else {
                    None
                }
            }
            None => None,
        };
        bytecode_cache.insert(code_hash, loaded.clone());
        Ok(loaded)
    };

    // 3. Walk backward from end_block down to start_block, synthesizing canonical
    //    EIP-7928 BALs and unwinding state to anchor_block = start_block - 1.
    let t_unwind = Instant::now();
    let mut bals_desc: Vec<(u64, Vec<AccountChanges>, usize, usize)> =
        Vec::with_capacity(total_blocks);
    let mut ever_absent: HashSet<Address> = HashSet::new();
    for (&addr, acc_opt) in &cur_accounts {
        if acc_opt.is_none() {
            ever_absent.insert(addr);
        }
    }

    for cs in block_changesets.iter().rev() {
        let mut pre_acct_map: HashMap<Address, Option<SnapshotAccount>> =
            HashMap::with_capacity(cs.accts.len());
        for &(addr, info) in &cs.accts {
            // Keep first entry if duplicates ever appear (earliest pre-block state).
            pre_acct_map.entry(addr).or_insert(info);
        }

        let mut pre_stor_map: HashMap<Address, HashMap<B256, U256>> = HashMap::new();
        for &(addr, raw_slot, old_val) in &cs.stors {
            pre_stor_map.entry(addr).or_default().entry(raw_slot).or_insert(old_val);
        }

        let mut block_addrs: Vec<Address> = pre_acct_map
            .keys()
            .chain(pre_stor_map.keys())
            .copied()
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        block_addrs.sort();

        let mut bal_accounts: Vec<AccountChanges> = Vec::with_capacity(block_addrs.len());
        let mut block_acct_muts = 0usize;
        let mut block_slot_muts = 0usize;

        for addr in block_addrs {
            let post_acct = cur_accounts.get(&addr).copied().flatten();
            let pre_acct = match pre_acct_map.get(&addr) {
                Some(&pre) => pre,
                None => post_acct,
            };

            let mut storage_changes: Vec<SlotChanges> = Vec::new();
            if let Some(pre_slots) = pre_stor_map.get(&addr) {
                let post_slots = cur_storage.get(&addr);
                let mut sorted_slots: Vec<(U256, B256, U256)> = pre_slots
                    .iter()
                    .map(|(&raw_slot, &pre_val)| (U256::from_be_bytes(raw_slot.0), raw_slot, pre_val))
                    .collect();
                sorted_slots.sort_by_key(|(u, _, _)| *u);

                for (slot_u256, raw_slot, pre_val) in sorted_slots {
                    let post_val =
                        post_slots.and_then(|m| m.get(&raw_slot)).copied().unwrap_or(U256::ZERO);
                    if post_val != pre_val {
                        storage_changes.push(SlotChanges {
                            slot: slot_u256,
                            changes: vec![StorageChange {
                                block_access_index: BlockAccessIndex(1),
                                new_value: post_val,
                            }],
                        });
                        block_slot_muts += 1;
                    }
                }
            }

            let pre_nonce = pre_acct.map_or(0, |a| a.nonce);
            let post_nonce = post_acct.map_or(0, |a| a.nonce);
            let pre_bal = pre_acct.map_or(U256::ZERO, |a| a.balance);
            let post_bal = post_acct.map_or(U256::ZERO, |a| a.balance);
            let pre_code = pre_acct.map_or(KECCAK256_EMPTY, |a| a.code_hash);
            let post_code = post_acct.map_or(KECCAK256_EMPTY, |a| a.code_hash);

            let mut balance_changes = Vec::new();
            if post_bal != pre_bal {
                balance_changes.push(BalanceChange {
                    block_access_index: BlockAccessIndex(1),
                    post_balance: post_bal,
                });
            }

            let mut nonce_changes = Vec::new();
            if post_nonce != pre_nonce {
                nonce_changes.push(NonceChange {
                    block_access_index: BlockAccessIndex(1),
                    new_nonce: post_nonce,
                });
            }

            let mut code_changes = Vec::new();
            if post_code != pre_code {
                if let Some(code_bytes) = fetch_bytecode(post_code)? {
                    code_changes.push(CodeChange::new(BlockAccessIndex(1), code_bytes));
                }
            }

            if !balance_changes.is_empty()
                || !nonce_changes.is_empty()
                || !code_changes.is_empty()
                || !storage_changes.is_empty()
            {
                block_acct_muts += 1;
                bal_accounts.push(AccountChanges {
                    address: addr,
                    storage_changes,
                    storage_reads: Vec::new(),
                    balance_changes,
                    nonce_changes,
                    code_changes,
                });
            }

            // Unwind cur_accounts & cur_storage to pre-block state.
            if pre_acct_map.contains_key(&addr) {
                cur_accounts.insert(addr, pre_acct);
                if pre_acct.is_none() {
                    ever_absent.insert(addr);
                }
            }
            if let Some(pre_slots) = pre_stor_map.get(&addr) {
                let slot_map = cur_storage.entry(addr).or_default();
                for (&raw_slot, &pre_val) in pre_slots {
                    slot_map.insert(raw_slot, pre_val);
                }
            }
        }

        bals_desc.push((cs.block, bal_accounts, block_acct_muts, block_slot_muts));
    }
    bals_desc.reverse();

    println!(
        "  Backward unwind & BAL synthesis finished in {:.2}s",
        t_unwind.elapsed().as_secs_f64()
    );

    // 4. Construct exact pre-state MemSnapshotSource at anchor_block = start_block - 1.
    let t_pre = Instant::now();
    let mut pre_state = MemSnapshotSource::new_synthetic(anchor_block);

    // Insert non-zero touched slots at start_block - 1.
    for (&addr, slot_map) in &cur_storage {
        if cur_accounts.get(&addr).copied().flatten().is_none() {
            continue;
        }
        let owner = addr_hash[&addr];
        for (&raw_slot, &val) in slot_map {
            if !val.is_zero() {
                pre_state.insert_storage(owner, keccak256(raw_slot), val);
            }
        }
    }

    // Sample extra untouched neighbor slots from MDBX HashedStorages for persistent
    // contracts (up to 600 slots for top 2 hottest contracts to exercise D1, and up
    // to 16 neighbor slots for other persistent contracts).
    let mut persistent_storage_contracts: Vec<(Address, usize)> = touched_slots
        .keys()
        .filter(|addr| !ever_absent.contains(*addr) && cur_accounts.get(*addr).copied().flatten().is_some())
        .map(|&addr| (addr, slot_write_freq.get(&addr).copied().unwrap_or(0)))
        .collect();
    persistent_storage_contracts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut d1_expanded_contracts = 0usize;
    let mut neighbor_slots_added = 0u64;

    for (addr, _freq) in persistent_storage_contracts {
        let owner = addr_hash[&addr];
        let touched_h = &touched_hashed_slots[&addr];
        let want_hot = d1_expanded_contracts < HOT_CONTRACTS_TO_EXPAND;
        let cap = if want_hot { HOT_NEIGHBOR_SLOTS } else { SMALL_NEIGHBOR_SLOTS };

        let mut sampled = 0usize;
        if let Ok(mut walker) = storage_cur.walk_dup(Some(owner), None) {
            while let Some(Ok((_, entry))) = walker.next() {
                if entry.value.is_zero() || touched_h.contains(&entry.key) {
                    continue;
                }
                pre_state.insert_storage(owner, entry.key, entry.value);
                sampled += 1;
                neighbor_slots_added += 1;
                if sampled >= cap {
                    break;
                }
            }
        }
        if want_hot && sampled > 256 {
            d1_expanded_contracts += 1;
        }
    }

    // Insert accounts and their bytecodes at start_block - 1.
    for (&addr, acc_opt) in &cur_accounts {
        let Some(mut acc) = *acc_opt else {
            continue;
        };
        let owner = addr_hash[&addr];
        let has_storage = pre_state.storage.get(&owner).is_some_and(|m| !m.is_empty());
        if acc.code_hash != KECCAK256_EMPTY {
            match fetch_bytecode(acc.code_hash)? {
                Some(bytes) if !bytes.is_empty() => {
                    pre_state.bytecodes.insert(acc.code_hash, bytes);
                }
                _ => {
                    acc.code_hash = KECCAK256_EMPTY;
                }
            }
        }
        if is_empty_account(&acc, has_storage) {
            continue;
        }
        pre_state.insert_account(owner, acc);
    }

    // Compute exact initial pre-state root & anchor header from real mainnet header template.
    let anchor_template = load_header_template(&sf, &tx, anchor_block);
    let pre_root = pre_state.compute_state_root();
    let empty_bal_hash = keccak256(alloy_rlp::encode(Vec::<AccountChanges>::new()));
    let anchor_rlp = Bytes::from(anchor_template.encode_amsterdam_rlp(
        B256::ZERO,
        pre_root,
        empty_bal_hash,
        anchor_block,
    ));
    pre_state.state_root = pre_root;
    pre_state.set_raw_header(anchor_rlp);

    println!(
        "  Built pre-state at block {} in {:.2}s: {} accounts, {} contracts w/ storage, {} bytecodes, {} neighbor slots ({} D1 contracts), root={:#x}",
        anchor_block,
        t_pre.elapsed().as_secs_f64(),
        pre_state.accounts.len(),
        pre_state.storage.len(),
        pre_state.bytecodes.len(),
        neighbor_slots_added,
        d1_expanded_contracts,
        pre_state.state_root,
    );

    // Load real mainnet header templates for start_block..=end_block before closing MDBX tx.
    let header_templates: Vec<RealHeaderTemplate> =
        (start_block..=end_block).map(|b| load_header_template(&sf, &tx, b)).collect();
    drop(storage_cur);
    drop(acct_cs_cur);
    drop(stor_cs_cur);
    drop(tx);
    drop(db);
    drop(sf);

    // 5. Compute exact per-block oracle state_root, cross-check against independent
    //    plain-BTreeMap HashBuilder oracle at every epoch & final block, and build
    //    VerifiedEnvelopes + per-block HTTP tile verification samples.
    let t_oracle = Instant::now();
    let mut ref_trie = RefTrieOracle::from_snapshot(&pre_state)?;
    let mut plain_oracle = pre_state.clone();
    let mut parent_hash = pre_state.block_hash;

    let mut synth_blocks: Vec<SynthesizedBlock> = Vec::with_capacity(total_blocks);
    let mut total_account_mutations = 0u64;
    let mut total_slot_mutations = 0u64;

    for (idx, ((block_num, bal, acct_muts, slot_muts), hdr_tpl)) in
        bals_desc.into_iter().zip(header_templates.into_iter()).enumerate()
    {
        total_account_mutations += acct_muts as u64;
        total_slot_mutations += slot_muts as u64;

        let new_state_root = ref_trie.apply_bal(&bal)?;
        apply_bal_to_plain_state(&mut plain_oracle, &bal)?;

        // Cross-check RefTrieOracle against independent plain BTreeMap + HashBuilder
        // at every epoch boundary and at the final block!
        let is_epoch_edge = ((idx + 1) as u64) % epoch_blocks == 0 || idx + 1 == total_blocks;
        if is_epoch_edge {
            let independent_root = plain_oracle.compute_state_root();
            if independent_root != new_state_root {
                return Err(format!(
                    "Oracle cross-check mismatch at block {block_num}: RefTrie={new_state_root:#x} vs BTreeHashBuilder={independent_root:#x}"
                )
                .into());
            }
        }

        // Capture deterministic sample accounts & storage slots from plain_oracle
        // for live HTTP tile cryptographic verification during Phase 3.
        let verify_sample = build_verify_sample(&bal, &plain_oracle, block_num);

        let mut raw_bal = Vec::new();
        alloy_rlp::encode_list(&bal, &mut raw_bal);
        let bal_hash = keccak256(&raw_bal);

        let rlp = hdr_tpl.encode_amsterdam_rlp(parent_hash, new_state_root, bal_hash, block_num);
        let block_hash = keccak256(&rlp);
        let verified_hdr = verify_rlp_header(&rlp, block_hash)
            .map_err(|e| format!("header verify at block {block_num}: {e}"))?;

        let envelope = VerifiedEnvelope {
            header: verified_hdr,
            raw_bal,
            beacon_block_root: keccak256(block_num.to_be_bytes()),
            parent_beacon_block_root: keccak256((block_num - 1).to_be_bytes()),
        };

        parent_hash = block_hash;
        synth_blocks.push(SynthesizedBlock { envelope, verify_sample });
    }

    let final_oracle_state_root = ref_trie.state_root;
    println!(
        "  Oracle computed {} verified envelopes in {:.2}s (final_root={:#x}, independent BTree/HashBuilder cross-checks PASSED)",
        synth_blocks.len(),
        t_oracle.elapsed().as_secs_f64(),
        final_oracle_state_root,
    );

    Ok(SynthesizedWindow {
        start_block,
        end_block,
        pre_state,
        blocks: synth_blocks,
        final_oracle_state_root,
        total_account_mutations,
        total_slot_mutations,
        neighbor_slots_added,
        d1_expanded_contracts,
    })
}

fn build_verify_sample(
    bal: &[AccountChanges],
    plain_oracle: &MemSnapshotSource,
    block_num: u64,
) -> BlockVerifySample {
    const MAX_ACCT_SAMPLES: usize = 6;
    const MAX_SLOT_SAMPLES: usize = 6;

    let mut accounts: Vec<(B256, Option<SnapshotAccount>)> = Vec::new();
    let mut slots: Vec<(B256, B256, U256)> = Vec::new();
    let mut sample_code_hash: Option<B256> = None;

    // Pick deterministic stride through touched accounts in this block.
    if !bal.is_empty() {
        let start = (block_num as usize * 7) % bal.len();
        for offset in 0..bal.len() {
            let acc = &bal[(start + offset) % bal.len()];
            let owner = keccak256(acc.address);
            let expected_acc = plain_oracle.accounts.get(&owner).copied();
            if accounts.len() < MAX_ACCT_SAMPLES {
                accounts.push((owner, expected_acc));
            }
            if sample_code_hash.is_none() {
                if let Some(a) = expected_acc {
                    if a.code_hash != KECCAK256_EMPTY {
                        sample_code_hash = Some(a.code_hash);
                    }
                }
            }
            if slots.len() < MAX_SLOT_SAMPLES && !acc.storage_changes.is_empty() {
                let sc = &acc.storage_changes[(block_num as usize + offset) % acc.storage_changes.len()];
                let hslot = keccak256(B256::from(sc.slot));
                let expected_val = plain_oracle
                    .storage
                    .get(&owner)
                    .and_then(|m| m.get(&hslot))
                    .copied()
                    .unwrap_or(U256::ZERO);
                slots.push((owner, hslot, expected_val));
            }
            if accounts.len() >= MAX_ACCT_SAMPLES
                && slots.len() >= MAX_SLOT_SAMPLES
                && sample_code_hash.is_some()
            {
                break;
            }
        }
    }

    // Fallback to any existing contract in plain_oracle if block had no storage writes.
    if slots.is_empty() {
        if let Some((&owner, map)) = plain_oracle.storage.iter().next() {
            if let Some((&hslot, &val)) = map.iter().next() {
                slots.push((owner, hslot, val));
            }
        }
    }

    BlockVerifySample { accounts, slots, sample_code_hash }
}

// ============================================================================
// Phase 3: Full ethlight-bal Stack Bootstrap, Verify, Replay, & Metrics
// ============================================================================

struct NoopBeaconSource;

impl BeaconSource for NoopBeaconSource {
    fn fetch_bootstrap(&self, _checkpoint: B256) -> Result<Bytes, IngestError> {
        Err(IngestError::Beacon("offline replay mode".into()))
    }
    fn fetch_updates(&self, _start_period: u64, _count: u64) -> Result<Bytes, IngestError> {
        Err(IngestError::Beacon("offline replay mode".into()))
    }
    fn fetch_finality_update(&self) -> Result<Bytes, IngestError> {
        Err(IngestError::Beacon("offline replay mode".into()))
    }
    fn fetch_optimistic_update(&self) -> Result<Bytes, IngestError> {
        Err(IngestError::Beacon("offline replay mode".into()))
    }
    fn fetch_gloas_envelope(&self, _block_root: B256) -> Result<Option<Bytes>, IngestError> {
        Ok(None)
    }
    fn fetch_parent_beacon_root(&self, _block_root: B256) -> Result<Option<B256>, IngestError> {
        Ok(None)
    }
    fn fetch_beacon_root_at_slot(&self, _slot: u64) -> Result<Option<B256>, IngestError> {
        Ok(None)
    }
}

struct ReplayHeadTracker {
    slot: u64,
    selected: ExecutionRef,
    finalized: ExecutionRef,
}

impl ReplayHeadTracker {
    fn new(anchor_hash: B256, anchor_slot: u64) -> Self {
        let r = ExecutionRef {
            beacon_slot: anchor_slot,
            beacon_parent_root: B256::ZERO,
            el_hash: anchor_hash,
            embedded: None,
        };
        Self { slot: anchor_slot, selected: r, finalized: r }
    }
}

impl HeadTracker for ReplayHeadTracker {
    fn current_period(&self) -> u64 {
        self.finalized.beacon_slot / 8_192
    }
    fn beacon_slot(&self) -> u64 {
        self.slot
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
        _target_period: u64,
        _now_unix: Option<u64>,
    ) -> Result<(), String> {
        Ok(())
    }
    fn apply_finality_update(
        &mut self,
        _finality_json: &[u8],
        _now_unix: Option<u64>,
    ) -> Result<HeadFinalityAdvance, String> {
        Err("offline replay mode".into())
    }
    fn apply_optimistic_update(
        &mut self,
        _optimistic_json: &[u8],
        _now_unix: Option<u64>,
    ) -> Result<HeadOptimisticAdvance, String> {
        Err("offline replay mode".into())
    }
}

fn format_nibbles(n: &Nibbles) -> String {
    if n.is_empty() {
        return "-".to_owned();
    }
    let mut s = String::with_capacity(n.len());
    for i in 0..n.len() {
        let nib = n.get_unchecked(i);
        s.push(char::from_digit(nib as u32, 16).expect("nibble 0..15"));
    }
    s
}

fn verify_http_tiles<B: ethlight_bal::FinalizedBackend>(
    state: &BalState<B>,
    block_hash: B256,
    bal_hash: B256,
    state_root: B256,
    sample: &BlockVerifySample,
) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    // 1. Verify header & BAL immutable endpoints.
    let h_resp = http::handle_request(state, &format!("/v1/h/{block_hash:x}"), "");
    if h_resp.status != 200 || keccak256(&h_resp.body) != block_hash {
        return Err(format!("GET /v1/h/{block_hash:x} failed (status={})", h_resp.status).into());
    }
    let b_resp = http::handle_request(state, &format!("/v1/bal/{bal_hash:x}"), "");
    if b_resp.status != 200 || keccak256(&b_resp.body) != bal_hash {
        return Err(format!("GET /v1/bal/{bal_hash:x} failed (status={})", b_resp.status).into());
    }
    if let Some(ch) = sample.sample_code_hash {
        let c_resp = http::handle_request(state, &format!("/v1/c/{ch:x}"), "");
        if c_resp.status != 200 || keccak256(&c_resp.body) != ch {
            return Err(format!("GET /v1/c/{ch:x} failed (status={})", c_resp.status).into());
        }
    }

    // 2. Verify account tiles via ethlight_tile::check + ethlight_tile::read.
    let mut acct_tiles_checked = 0usize;
    let mut acct_cache = TileCache::default();
    let mut verified_storage_roots: HashMap<B256, B256> = HashMap::new();

    for &(owner, expected_acc) in &sample.accounts {
        let mut fetch_err: Option<String> = None;
        let outcome = tile_read(
            state_root,
            &Nibbles::unpack(owner),
            &mut acct_cache,
            MAX_TILE,
            |prefix, hash| {
                let p_str = format_nibbles(prefix);
                let path = format!("/v1/a/{p_str}/{hash:x}");
                let resp = http::handle_request(state, &path, "");
                if resp.status != 200 {
                    fetch_err = Some(format!("GET {path} returned status {}", resp.status));
                    return None;
                }
                if let Err(e) = tile_check(hash, &resp.body, MAX_TILE) {
                    fetch_err = Some(format!("tile_check failed for {path}: {e:?}"));
                    return None;
                }
                acct_tiles_checked += 1;
                Some(resp.body)
            },
        )
        .map_err(|e| format!("account tile_read failed for {owner:#x}: {e:?} (fetch={fetch_err:?})"))?;

        match (expected_acc, outcome) {
            (None, Outcome::Absent) => {}
            (Some(exp), Outcome::Present(rlp)) => {
                let decoded = TrieAccount::decode(&mut &rlp[..])?;
                if decoded.nonce != exp.nonce
                    || decoded.balance != exp.balance
                    || decoded.code_hash != exp.code_hash
                {
                    return Err(format!(
                        "account tile mismatch for {owner:#x}: got (nonce={}, bal={}, code={:#x}), expected (nonce={}, bal={}, code={:#x})",
                        decoded.nonce, decoded.balance, decoded.code_hash,
                        exp.nonce, exp.balance, exp.code_hash,
                    )
                    .into());
                }
                verified_storage_roots.insert(owner, decoded.storage_root);
            }
            (exp, got) => {
                return Err(format!(
                    "account presence mismatch for {owner:#x}: expected {exp:?}, got {got:?}"
                )
                .into());
            }
        }
    }

    // 3. Verify storage tiles via ethlight_tile::check + ethlight_tile::read.
    let mut stor_tiles_checked = 0usize;
    let mut stor_caches: HashMap<B256, TileCache> = HashMap::new();

    for &(owner, hslot, expected_val) in &sample.slots {
        let storage_root = if let Some(&sr) = verified_storage_roots.get(&owner) {
            sr
        } else {
            let outcome = tile_read(
                state_root,
                &Nibbles::unpack(owner),
                &mut acct_cache,
                MAX_TILE,
                |prefix, hash| {
                    let p_str = format_nibbles(prefix);
                    let path = format!("/v1/a/{p_str}/{hash:x}");
                    let resp = http::handle_request(state, &path, "");
                    if resp.status != 200 {
                        return None;
                    }
                    tile_check(hash, &resp.body, MAX_TILE).ok()?;
                    acct_tiles_checked += 1;
                    Some(resp.body)
                },
            )
            .map_err(|e| format!("account lookup for storage owner {owner:#x} failed: {e:?}"))?;
            match outcome {
                Outcome::Present(rlp) => TrieAccount::decode(&mut &rlp[..])?.storage_root,
                Outcome::Absent => EMPTY_ROOT_HASH,
                Outcome::Missing(..) => unreachable!(),
            }
        };

        if storage_root == EMPTY_ROOT_HASH {
            if !expected_val.is_zero() {
                return Err(format!(
                    "storage mismatch for {owner:#x}/{hslot:#x}: empty storage_root but expected {expected_val}"
                )
                .into());
            }
            continue;
        }

        let scache = stor_caches.entry(owner).or_default();
        let mut fetch_err: Option<String> = None;
        let outcome = tile_read(
            storage_root,
            &Nibbles::unpack(hslot),
            scache,
            MAX_TILE,
            |prefix, hash| {
                let p_str = format_nibbles(prefix);
                let path = format!("/v1/s/{owner:x}/{p_str}/{hash:x}");
                let resp = http::handle_request(state, &path, "");
                if resp.status != 200 {
                    fetch_err = Some(format!("GET {path} returned status {}", resp.status));
                    return None;
                }
                if let Err(e) = tile_check(hash, &resp.body, MAX_TILE) {
                    fetch_err = Some(format!("tile_check failed for {path}: {e:?}"));
                    return None;
                }
                stor_tiles_checked += 1;
                Some(resp.body)
            },
        )
        .map_err(|e| {
            format!(
                "storage tile_read failed for {owner:#x}/{hslot:#x}: {e:?} (fetch={fetch_err:?})"
            )
        })?;

        match outcome {
            Outcome::Absent if expected_val.is_zero() => {}
            Outcome::Present(rlp) => {
                let decoded = U256::decode(&mut &rlp[..])?;
                if decoded != expected_val {
                    return Err(format!(
                        "storage value mismatch for {owner:#x}/{hslot:#x}: got {decoded}, expected {expected_val}"
                    )
                    .into());
                }
            }
            other => {
                return Err(format!(
                    "storage presence mismatch for {owner:#x}/{hslot:#x}: expected {expected_val}, got {other:?}"
                )
                .into());
            }
        }
    }

    Ok((acct_tiles_checked, stor_tiles_checked))
}

fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn record_epoch_metrics(
    mem_store: &MemObjectStore,
    report: &EpochFlushReport,
    total_pack_bytes_written: &mut u64,
    total_gc_rewritten: &mut usize,
    total_gc_relocated: &mut usize,
    total_gc_deleted: &mut usize,
) {
    if let Some(pid) = report.mutable_pack_id {
        if let Ok(len) = mem_store.head_len(&pack_key(pid)) {
            *total_pack_bytes_written += len;
        }
    }
    if let Some(pid) = report.immutable_pack_id {
        if let Ok(len) = mem_store.head_len(&pack_key(pid)) {
            *total_pack_bytes_written += len;
        }
    }
    *total_gc_rewritten += report.gc_rewritten_packs.len();
    *total_gc_relocated += report.gc_relocated_entries;
    *total_gc_deleted += report.gc_deleted_packs.len();
}

fn run_phase3_replay_and_benchmark(
    args: &Args,
    synth: SynthesizedWindow,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n--- Phase 3: Full ethlight-bal Stack Bootstrap, Verify, Replay, & Metrics ---");

    let mut cfg = OriginConfig::default();
    cfg.nvme.pin_budget_gib = args.pin_mib / 1024.0;
    cfg.nvme.acct_lru_gib = args.acct_lru_mib / 1024.0;
    cfg.nvme.cold_stor_lru_gib = args.stor_lru_mib / 1024.0;
    cfg.nvme.pin_promote_min_misses = 2.0;
    cfg.nvme.pin_max_concurrent_jobs = 8;
    cfg.packs.epoch_flush_blocks = args.epoch_blocks;
    cfg.packs.checkpoint_every_epochs = 2;
    cfg.packs.gc_min_pack_mib = 0;
    cfg.packs.gc_delete_delay_epochs = 1;
    cfg.state.retention_blocks = 256.max(args.epoch_blocks);
    cfg.state.max_unfinalized_blocks = 512.max(args.epoch_blocks.saturating_mul(2));
    cfg.validate()?;

    let mem_store = Arc::new(MemObjectStore::new());

    // 1. Bootstrap pre-state into MemObjectStore via export_snapshot + verify_snapshot.
    let t_exp = Instant::now();
    let exp_report = export_snapshot(Arc::clone(&mem_store), cfg.clone(), &synth.pre_state, false)?;
    let dt_exp = t_exp.elapsed();
    println!(
        "  export_snapshot: {:.2}s | accts={} contracts={} acct_subtrees={} stor_subtrees={} bytecodes={} root={:#x}",
        dt_exp.as_secs_f64(),
        exp_report.accounts_exported,
        exp_report.contracts_exported,
        exp_report.account_subtrees,
        exp_report.storage_subtrees,
        exp_report.bytecodes_exported,
        exp_report.state_root,
    );

    let t_ver0 = Instant::now();
    let ver0_report = verify_snapshot(
        Arc::clone(&mem_store),
        cfg.clone(),
        false,
        Some(synth.pre_state.block_hash),
    )?;
    let dt_ver0 = t_ver0.elapsed();
    println!(
        "  verify_snapshot (pre): {:.2}s | acct_nodes={} stor_nodes={} accts={} contracts={} bytecodes={} [PASSED]",
        dt_ver0.as_secs_f64(),
        ver0_report.account_nodes_verified,
        ver0_report.storage_nodes_verified,
        ver0_report.accounts_verified,
        ver0_report.contracts_verified,
        ver0_report.bytecodes_verified,
    );

    // 2. Recover PackStore, open real on-disk NvmeTier, wire TieredBackend + BalState + Ingestor.
    let _temp_nvme_guard;
    let nvme_path: PathBuf = match &args.nvme_dir {
        Some(p) => {
            _temp_nvme_guard = None;
            p.clone()
        }
        None => {
            let td = tempfile::tempdir()?;
            let p = td.path().to_path_buf();
            _temp_nvme_guard = Some(td);
            p
        }
    };

    let base_s3_puts = mem_store.put_count.load(std::sync::atomic::Ordering::Relaxed);
    let mut total_pack_bytes_written = 0u64;
    let mut total_gc_rewritten = 0usize;
    let mut total_gc_relocated = 0usize;
    let mut total_gc_deleted = 0usize;
    let mut epochs_flushed = 0usize;
    let mut total_acct_tiles_verified = 0usize;
    let mut total_stor_tiles_verified = 0usize;

    let mut apply_latencies_ms: Vec<f64> = Vec::with_capacity(synth.blocks.len());
    let mut gets_per_block: Vec<u64> = Vec::with_capacity(synth.blocks.len());

    let last_block_hash = synth
        .blocks
        .last()
        .expect("at least one block")
        .envelope
        .header
        .hash;
    let last_block_sample = synth.blocks.last().expect("at least one block").verify_sample.clone();
    let last_bal_hash = keccak256(&synth.blocks.last().expect("at least one block").envelope.raw_bal);

    let (
        final_nvme_stats,
        replay_pacer_gets,
        replay_s3_puts,
        replay_elapsed,
    ) = {
        let packs = Arc::new(PackStore::recover_sparse(Arc::clone(&mem_store), cfg.clone())?);
        let deployment_id = packs.deployment_id();
        let nvme = Arc::new(NvmeTier::open(&nvme_path, cfg.nvme.clone(), deployment_id)?);
        let backend = Arc::new(TieredBackend::new(Arc::clone(&nvme), Arc::clone(&packs)));
        let initial_view = ReadView::from_snapshot(packs.snapshot());
        let bal_state = Arc::new(BalState::new(Arc::clone(&backend), cfg.clone(), initial_view));
        let head = ReplayHeadTracker::new(synth.pre_state.block_hash, synth.pre_state.block_number);
        let mut ingestor = Ingestor::new(
            head,
            Arc::clone(&backend),
            Arc::clone(&bal_state),
            NoopBeaconSource,
            cfg.clone(),
        );

        let t_replay = Instant::now();
        let total_n = synth.blocks.len();

        for (i, sb) in synth.blocks.iter().enumerate() {
            let block_num = sb.envelope.header.number;
            let block_hash = sb.envelope.header.hash;
            let state_root = sb.envelope.header.state_root;
            let bal_hash = keccak256(&sb.envelope.raw_bal);

            let gets_before = packs.pacer_stats().total_requests;
            let t_blk = Instant::now();
            match ingestor.apply_verified_envelope(&sb.envelope) {
                Ok(_rep) => {}
                Err(IngestError::StateRootMismatch { expected, computed, .. }) => {
                    return Err(format!(
                        "HARD HALT: state_root mismatch at block {block_num}: expected {expected:#x}, computed {computed:#x}"
                    )
                    .into());
                }
                Err(e) => return Err(format!("apply block {block_num} failed: {e}").into()),
            }
            let elapsed_blk = t_blk.elapsed();
            let gets_after = packs.pacer_stats().total_requests;

            apply_latencies_ms.push(elapsed_blk.as_secs_f64() * 1_000.0);
            gets_per_block.push(gets_after.saturating_sub(gets_before));

            // Advance finality & flush epoch every `epoch_blocks`.
            if ((i + 1) as u64) % args.epoch_blocks == 0 {
                ingestor.mark_finalized_up_to(block_hash);
                let puts_before = mem_store.put_count.load(std::sync::atomic::Ordering::Relaxed);
                if let Some(flush_rep) = ingestor.flush_pending_epoch()? {
                    epochs_flushed += 1;
                    let puts_delta = mem_store
                        .put_count
                        .load(std::sync::atomic::Ordering::Relaxed)
                        .saturating_sub(puts_before);
                    record_epoch_metrics(
                        &mem_store,
                        &flush_rep,
                        &mut total_pack_bytes_written,
                        &mut total_gc_rewritten,
                        &mut total_gc_relocated,
                        &mut total_gc_deleted,
                    );
                    let ns = nvme.stats();
                    println!(
                        "  [epoch {:>2}] block {} ({}/{}) | seq={} puts=+{} gc=(rw:{} reloc:{} del:{}) | pinned={} ({:.2} MiB) nvme_hit={:.1}%",
                        epochs_flushed,
                        block_num,
                        i + 1,
                        total_n,
                        flush_rep.manifest_seq,
                        puts_delta,
                        flush_rep.gc_rewritten_packs.len(),
                        flush_rep.gc_relocated_entries,
                        flush_rep.gc_deleted_packs.len(),
                        ns.pinned_contracts,
                        ns.pinned_bytes as f64 / MIB,
                        nvme_hit_rate_pct(&ns),
                    );
                }
            }

            // Periodically verify live account + storage HTTP tiles via ethlight_tile::check/read.
            let should_verify = (args.verify_every > 0 && ((i + 1) as u64) % args.verify_every == 0)
                || (i + 1 == total_n);
            if should_verify {
                let (at, st) = verify_http_tiles(
                    &bal_state,
                    block_hash,
                    bal_hash,
                    state_root,
                    &sb.verify_sample,
                )?;
                total_acct_tiles_verified += at;
                total_stor_tiles_verified += st;
            }
        }

        // Flush any trailing unfinalized blocks as the final epoch.
        ingestor.mark_finalized_up_to(last_block_hash);
        if let Some(flush_rep) = ingestor.flush_pending_epoch()? {
            epochs_flushed += 1;
            record_epoch_metrics(
                &mem_store,
                &flush_rep,
                &mut total_pack_bytes_written,
                &mut total_gc_rewritten,
                &mut total_gc_relocated,
                &mut total_gc_deleted,
            );
        }

        let replay_elapsed = t_replay.elapsed();
        let final_nvme_stats = nvme.stats();
        let replay_pacer_gets = packs.pacer_stats().total_requests;
        let replay_s3_puts = mem_store
            .put_count
            .load(std::sync::atomic::Ordering::Relaxed)
            .saturating_sub(base_s3_puts);

        (final_nvme_stats, replay_pacer_gets, replay_s3_puts, replay_elapsed)
    };

    // 3. Simulate clean restart (PackStore::recover_sparse + NvmeTier::open).
    let t_restart = Instant::now();
    let restarted_packs =
        Arc::new(PackStore::recover_sparse(Arc::clone(&mem_store), cfg.clone())?);
    let restarted_manifest = restarted_packs.manifest();
    if restarted_manifest.finalized_number != synth.end_block
        || restarted_manifest.finalized_hash != last_block_hash
        || restarted_manifest.finalized_state_root != synth.final_oracle_state_root
    {
        return Err(format!(
            "Clean restart manifest mismatch: got block {} ({:#x}, root {:#x}), expected {} ({:#x}, root {:#x})",
            restarted_manifest.finalized_number,
            restarted_manifest.finalized_hash,
            restarted_manifest.finalized_state_root,
            synth.end_block,
            last_block_hash,
            synth.final_oracle_state_root,
        )
        .into());
    }
    let restarted_nvme = Arc::new(NvmeTier::open(
        &nvme_path,
        cfg.nvme.clone(),
        restarted_packs.deployment_id(),
    )?);
    let restarted_nvme_stats = restarted_nvme.stats();
    if restarted_nvme_stats.pinned_contracts != final_nvme_stats.pinned_contracts {
        return Err(format!(
            "Clean restart pinned_contracts mismatch: before={}, after={}",
            final_nvme_stats.pinned_contracts, restarted_nvme_stats.pinned_contracts
        )
        .into());
    }
    let restarted_backend =
        Arc::new(TieredBackend::new(Arc::clone(&restarted_nvme), Arc::clone(&restarted_packs)));
    let restarted_state = BalState::new(
        Arc::clone(&restarted_backend),
        cfg.clone(),
        ReadView::from_snapshot(restarted_packs.snapshot()),
    );
    let (r_at, r_st) = verify_http_tiles(
        &restarted_state,
        last_block_hash,
        last_bal_hash,
        synth.final_oracle_state_root,
        &last_block_sample,
    )?;
    total_acct_tiles_verified += r_at;
    total_stor_tiles_verified += r_st;
    let dt_restart = t_restart.elapsed();

    // 4. Exhaustive post-replay verify_snapshot over the S3 bucket.
    let t_ver_post = Instant::now();
    let ver_post = verify_snapshot(
        Arc::clone(&mem_store),
        cfg.clone(),
        false,
        Some(last_block_hash),
    )?;
    let dt_ver_post = t_ver_post.elapsed();
    if ver_post.state_root != synth.final_oracle_state_root {
        return Err(format!(
            "Post-replay verify_snapshot root {:#x} != final oracle root {:#x}",
            ver_post.state_root, synth.final_oracle_state_root
        )
        .into());
    }

    // 5. Compute summary statistics & print crisp benchmark report.
    let mut sorted_lat = apply_latencies_ms.clone();
    sorted_lat.sort_by(|a, b| a.total_cmp(b));
    let mean_lat = apply_latencies_ms.iter().sum::<f64>() / apply_latencies_ms.len().max(1) as f64;

    let n = gets_per_block.len();
    let cold_len = (n / 4).max(1);
    let warm_start = n.saturating_sub(cold_len);
    let mean_gets_all =
        gets_per_block.iter().sum::<u64>() as f64 / n.max(1) as f64;
    let mean_gets_cold =
        gets_per_block[..cold_len].iter().sum::<u64>() as f64 / cold_len as f64;
    let mean_gets_warm =
        gets_per_block[warm_start..].iter().sum::<u64>() as f64 / (n - warm_start).max(1) as f64;

    let hit_rate = nvme_hit_rate_pct(&final_nvme_stats);

    println!("\n========================================================================");
    println!("  M4 REAL MAINNET REPLAY SUMMARY REPORT");
    println!("========================================================================");
    println!(
        "Blocks replayed:        {} ({}..={}) in {:.2}s ({:.1} blk/s)",
        synth.blocks.len(),
        synth.start_block,
        synth.end_block,
        replay_elapsed.as_secs_f64(),
        synth.blocks.len() as f64 / replay_elapsed.as_secs_f64().max(1e-9),
    );
    println!(
        "Mutations applied:      {} accounts, {} storage slots (+{} neighbor slots, {} D1 contracts)",
        synth.total_account_mutations,
        synth.total_slot_mutations,
        synth.neighbor_slots_added,
        synth.d1_expanded_contracts,
    );
    println!(
        "State root mismatches:  0 (final_root={:#x})",
        synth.final_oracle_state_root
    );
    println!(
        "HTTP tiles verified:    {} account tiles + {} storage tiles (check + read PASSED)",
        total_acct_tiles_verified, total_stor_tiles_verified
    );
    println!(
        "Apply latency (ms):     mean {:.2} | p50 {:.2} | p95 {:.2} | p99 {:.2} | max {:.2}",
        mean_lat,
        percentile_ms(&sorted_lat, 0.50),
        percentile_ms(&sorted_lat, 0.95),
        percentile_ms(&sorted_lat, 0.99),
        sorted_lat.last().copied().unwrap_or(0.0),
    );
    println!(
        "S3 Range GETs:          total {} | mean {:.1}/blk (cold first 25%: {:.1}/blk -> warm tail 25%: {:.1}/blk)",
        replay_pacer_gets, mean_gets_all, mean_gets_cold, mean_gets_warm,
    );
    println!(
        "S3 Writes & GC:         {} epochs | {} PUTs | {:.2} MiB packs written | GC rewritten={} relocated={} deleted={}",
        epochs_flushed,
        replay_s3_puts,
        total_pack_bytes_written as f64 / MIB,
        total_gc_rewritten,
        total_gc_relocated,
        total_gc_deleted,
    );
    println!(
        "NVMe Tier:              pinned={} ({:.2} MiB) | hits: pinned={} acct_lru={} cold_stor_lru={} | misses={} | hit_rate={:.1}%",
        final_nvme_stats.pinned_contracts,
        final_nvme_stats.pinned_bytes as f64 / MIB,
        final_nvme_stats.pinned_hits,
        final_nvme_stats.acct_lru_hits,
        final_nvme_stats.cold_stor_lru_hits,
        final_nvme_stats.misses,
        hit_rate,
    );
    println!(
        "Clean restart:          PASSED in {:.3}s (manifest seq={}, pinned={} preserved)",
        dt_restart.as_secs_f64(),
        restarted_manifest.seq,
        restarted_nvme_stats.pinned_contracts,
    );
    println!(
        "Post-replay verify:     PASSED in {:.2}s (accts={} contracts={} acct_nodes={} stor_nodes={} bytecodes={})",
        dt_ver_post.as_secs_f64(),
        ver_post.accounts_verified,
        ver_post.contracts_verified,
        ver_post.account_nodes_verified,
        ver_post.storage_nodes_verified,
        ver_post.bytecodes_verified,
    );
    println!("========================================================================");

    Ok(())
}

fn nvme_hit_rate_pct(s: &ethlight_bal::nvme::NvmeStats) -> f64 {
    let hits = s.pinned_hits + s.acct_lru_hits + s.cold_stor_lru_hits;
    let total = hits + s.misses;
    if total == 0 {
        0.0
    } else {
        100.0 * (hits as f64) / (total as f64)
    }
}
