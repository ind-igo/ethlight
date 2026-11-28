//! End-to-end M2 integration tests wiring `PackStore<MemObjectStore>` (Tier 2),
//! `NvmeTier` (Tier 1), `TieredBackend`, `BalState`, and `http::handle_request`
//! + `http::spawn_http`.

use alloy_eip7928::{
    AccountChanges, BalanceChange, BlockAccessIndex, CodeChange, NonceChange, SlotChanges,
    StorageChange,
};
use alloy_primitives::{keccak256, Address, Bytes, B256, U256};
use alloy_trie::{Nibbles, EMPTY_ROOT_HASH};
use ethlight_bal::http::{handle_request, spawn_http, CACHE_IMMUTABLE, CACHE_NO_STORE};
use ethlight_bal::nvme::NvmeTier;
use ethlight_bal::packs::{pack_key, EpochBatch, PackStore};
use ethlight_bal::state::{BalState, BlockLayer, ReadView, UpperTrieUpdates};
use ethlight_bal::tiered::TieredBackend;
use ethlight_bal::trie_upd::apply_parsed_bal;
use ethlight_bal::{
    ContractMeta, FinalizedBackend, ImmutableKind, MemObjectStore, ObjectStore, OriginConfig,
    PackDepth, SubtreeBlob, SubtreeKey,
};
use ethlight_tile::{check, read, Cache, Outcome, MAX_TILE};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tempfile::tempdir;

fn hex(h: B256) -> String {
    format!("{h:x}")
}

fn nibble_prefix_u32(path: &Nibbles, depth: usize) -> u32 {
    let mut p = 0u32;
    for i in 0..depth {
        p = (p << 4) | (path.get_unchecked(i) as u32);
    }
    p
}

fn path_segment(p: &Nibbles) -> String {
    if p.is_empty() {
        "-".to_owned()
    } else {
        p.iter().map(|n| format!("{n:x}")).collect()
    }
}

/// Partition a set of trie nodes (path -> raw_rlp) into upper-trie nodes
/// (`path.len() < depth`) and bottom `SubtreeBlob`s (`path.len() >= depth`).
fn partition_trie_nodes(
    nodes: &HashMap<Nibbles, Bytes>,
    depth: PackDepth,
    zstd_level: i32,
) -> (HashMap<Nibbles, Bytes>, HashMap<u32, Vec<u8>>) {
    let d = depth.nibbles();
    let mut upper = HashMap::new();
    let mut grouped: HashMap<u32, Vec<(Nibbles, Bytes)>> = HashMap::new();

    for (path, rlp) in nodes {
        if path.len() < d {
            upper.insert(*path, rlp.clone());
        } else {
            let prefix = nibble_prefix_u32(path, d);
            grouped.entry(prefix).or_default().push((*path, rlp.clone()));
        }
    }

    let mut subtrees = HashMap::new();
    for (prefix, mut entries) in grouped {
        entries.sort_by_key(|(p, _)| (p.len(), *p));
        let root_hash = keccak256(&entries[0].1);
        let blob = SubtreeBlob::new(root_hash, entries.into_iter().map(|(_, b)| b).collect());
        subtrees.insert(prefix, blob.encode_zstd(zstd_level).unwrap());
    }
    (upper, subtrees)
}

#[test]
fn m2_end_to_end_bal_epoch_flush_nvme_cold_miss_rebalance_recovery_and_http() {
    let nvme_dir = tempdir().unwrap();
    let mut cfg = OriginConfig::default();
    cfg.packs.checkpoint_every_epochs = 1;
    cfg.nvme.pin_budget_gib = 0.01; // ~10 MiB
    cfg.nvme.acct_lru_gib = 0.01;
    cfg.nvme.cold_stor_lru_gib = 0.01;
    cfg.nvme.pin_promote_min_misses = 1.0;
    cfg.validate().unwrap();

    let s3 = Arc::new(MemObjectStore::new());
    let packs = Arc::new(PackStore::new_sparse(Arc::clone(&s3), cfg.clone()));
    let nvme = Arc::new(NvmeTier::open(nvme_dir.path(), cfg.nvme.clone()).unwrap());
    let backend = Arc::new(TieredBackend::new(Arc::clone(&nvme), Arc::clone(&packs)));

    let genesis_hash = B256::repeat_byte(0x01);
    let state = Arc::new(BalState::new(
        Arc::clone(&backend),
        cfg.clone(),
        ReadView::new(0, genesis_hash, EMPTY_ROOT_HASH, HashMap::new(), HashMap::new()),
    ));

    // Block 1: deploy a contract with bytecode + 3 storage slots + an EOA.
    let contract_addr = Address::repeat_byte(0xaa);
    let contract_owner = keccak256(contract_addr);
    let eoa_addr = Address::repeat_byte(0xbb);
    let eoa_hash = keccak256(eoa_addr);
    let code = Bytes::from_static(b"\x60\x80\x60\x40\x52\x60\x04\x36\x10\x5b\x00");
    let code_hash = keccak256(&code);

    let slot1 = B256::from(U256::from(1u64));
    let slot2 = B256::from(U256::from(2u64));
    let slot3 = B256::from(U256::from(3u64));

    let bal1 = vec![
        AccountChanges::new(contract_addr)
            .with_storage_change(SlotChanges::new(
                U256::from(1u64),
                vec![StorageChange::new(BlockAccessIndex::new(1), U256::from(111u64))],
            ))
            .with_storage_change(SlotChanges::new(
                U256::from(2u64),
                vec![StorageChange::new(BlockAccessIndex::new(1), U256::from(222u64))],
            ))
            .with_storage_change(SlotChanges::new(
                U256::from(3u64),
                vec![StorageChange::new(BlockAccessIndex::new(1), U256::from(333u64))],
            ))
            .with_balance_change(BalanceChange::new(
                BlockAccessIndex::new(1),
                U256::from(1_000_000u64),
            ))
            .with_nonce_change(NonceChange::new(BlockAccessIndex::new(1), 1))
            .with_code_change(CodeChange::new(BlockAccessIndex::new(1), code.clone())),
        AccountChanges::new(eoa_addr)
            .with_balance_change(BalanceChange::new(
                BlockAccessIndex::new(2),
                U256::from(5_000_000u64),
            ))
            .with_nonce_change(NonceChange::new(BlockAccessIndex::new(2), 7)),
    ];

    let t1 = {
        let reader = state.state_reader();
        apply_parsed_bal(&reader, EMPTY_ROOT_HASH, &bal1).unwrap()
    };
    let root1 = t1.new_state_root;
    let stor_root1 = t1.storage_deltas[&contract_owner].new_root;

    let raw_hdr1 = Bytes::from_static(b"canonical-rlp-header-block-1");
    let hash1 = keccak256(&raw_hdr1);
    let raw_bal1 = Bytes::from_static(b"canonical-rlp-bal-block-1");
    let bal_hash1 = keccak256(&raw_bal1);

    state
        .push_unfinalized(BlockLayer::from_transition(
            1,
            hash1,
            genesis_hash,
            bal_hash1,
            raw_hdr1.clone(),
            raw_bal1.clone(),
            t1.clone(),
        ))
        .unwrap();

    // Block 2: update contract slot1 & EOA balance.
    let bal2 = vec![
        AccountChanges::new(contract_addr).with_storage_change(SlotChanges::new(
            U256::from(1u64),
            vec![StorageChange::new(BlockAccessIndex::new(1), U256::from(999u64))],
        )),
        AccountChanges::new(eoa_addr)
            .with_balance_change(BalanceChange::new(
                BlockAccessIndex::new(2),
                U256::from(9_000_000u64),
            ))
            .with_nonce_change(NonceChange::new(BlockAccessIndex::new(2), 8)),
    ];

    let t2 = {
        let reader = state.state_reader();
        apply_parsed_bal(&reader, root1, &bal2).unwrap()
    };
    let root2 = t2.new_state_root;
    let stor_root2 = t2.storage_deltas[&contract_owner].new_root;
    assert_ne!(root1, root2);
    assert_ne!(stor_root1, stor_root2);

    let raw_hdr2 = Bytes::from_static(b"canonical-rlp-header-block-2");
    let hash2 = keccak256(&raw_hdr2);
    let raw_bal2 = Bytes::from_static(b"canonical-rlp-bal-block-2");
    let bal_hash2 = keccak256(&raw_bal2);

    state
        .push_unfinalized(BlockLayer::from_transition(
            2,
            hash2,
            hash1,
            bal_hash2,
            raw_hdr2.clone(),
            raw_bal2.clone(),
            t2.clone(),
        ))
        .unwrap();

    // Serve unfinalized block 2 account + storage tiles via ethlight_tile::read + HTTP handler.
    let mut acct_cache = Cache::default();
    let eoa_out = read(root2, &Nibbles::unpack(eoa_hash), &mut acct_cache, MAX_TILE, |p, h| {
        let res = handle_request(&state, &format!("/v1/a/{}/{}", path_segment(p), hex(*h)), "");
        assert_eq!(res.status, 200);
        assert_eq!(res.header("Cache-Control"), Some(CACHE_IMMUTABLE));
        Some(res.body)
    })
    .unwrap();
    assert!(matches!(eoa_out, Outcome::Present(_)));

    let mut stor_cache = Cache::default();
    let slot1_out = read(
        stor_root2,
        &Nibbles::unpack(keccak256(slot1)),
        &mut stor_cache,
        MAX_TILE,
        |p, h| {
            let res = handle_request(
                &state,
                &format!("/v1/s/{}/{}/{}", hex(contract_owner), path_segment(p), hex(*h)),
                "",
            );
            assert_eq!(res.status, 200);
            Some(res.body)
        },
    )
    .unwrap();
    assert_eq!(slot1_out, Outcome::Present(alloy_rlp::encode(U256::from(999u64))));

    // Build finalized epoch batch for block 2 (combine live finalized trie nodes).
    let mut live_acct_nodes: HashMap<Nibbles, Bytes> = HashMap::new();
    for (p, _, rlp) in &t1.account_delta.written {
        live_acct_nodes.insert(*p, Bytes::from(rlp.clone()));
    }
    for (p, _) in &t2.account_delta.deleted {
        live_acct_nodes.remove(p);
    }
    for (p, _, rlp) in &t2.account_delta.written {
        live_acct_nodes.insert(*p, Bytes::from(rlp.clone()));
    }

    let mut live_stor_nodes: HashMap<Nibbles, Bytes> = HashMap::new();
    for (p, _, rlp) in &t1.storage_deltas[&contract_owner].written {
        live_stor_nodes.insert(*p, Bytes::from(rlp.clone()));
    }
    for (p, _) in &t2.storage_deltas[&contract_owner].deleted {
        live_stor_nodes.remove(p);
    }
    for (p, _, rlp) in &t2.storage_deltas[&contract_owner].written {
        live_stor_nodes.insert(*p, Bytes::from(rlp.clone()));
    }

    let (upper_acct, acct_subtrees) =
        partition_trie_nodes(&live_acct_nodes, PackDepth::D6, cfg.packs.zstd_level);
    let (upper_stor, stor_subtrees) =
        partition_trie_nodes(&live_stor_nodes, PackDepth::D0, cfg.packs.zstd_level);

    let mut batch = EpochBatch {
        finalized_number: 2,
        finalized_hash: hash2,
        finalized_state_root: root2,
        ..EpochBatch::default()
    };
    for (prefix, blob) in acct_subtrees {
        batch.subtrees.push((SubtreeKey::Account(prefix), blob));
    }
    let stor_zstd_bytes: u64 = stor_subtrees.values().map(|b| b.len() as u64).sum();
    for (prefix, blob) in stor_subtrees {
        batch.subtrees.push((
            SubtreeKey::Storage {
                owner: contract_owner,
                depth: PackDepth::D0,
                prefix,
            },
            blob,
        ));
    }
    batch.contract_meta_updates.push((
        contract_owner,
        Some(ContractMeta::new(PackDepth::D0, 3, stor_zstd_bytes)),
    ));
    batch.immutables.push((ImmutableKind::Bytecode, code_hash, code.clone()));
    batch.immutables.push((ImmutableKind::Header, hash1, raw_hdr1.clone()));
    batch.immutables.push((ImmutableKind::Header, hash2, raw_hdr2.clone()));
    batch.immutables.push((ImmutableKind::Bal, bal_hash1, raw_bal1.clone()));
    batch.immutables.push((ImmutableKind::Bal, bal_hash2, raw_bal2.clone()));
    for (p, b) in &upper_acct {
        batch.upper_account_updates.push((*p, Some(b.clone())));
    }
    for (p, b) in &upper_stor {
        batch.upper_storage_updates.push(((contract_owner, *p), Some(b.clone())));
    }

    // 1. Durable S3 + NVMe write-through commit.
    let flush = backend.commit_finalized_epoch(batch).unwrap();
    assert_eq!(flush.manifest_seq, 1);
    let mutable_pack_id = flush.mutable_pack_id.expect("mutable pack written");
    assert!(flush.immutable_pack_id.is_some());
    assert_eq!(flush.checkpoint_seq, Some(1));

    // 2. Atomic finality advance in BalState (retains block 1 intermediate nodes).
    let upper_updates = UpperTrieUpdates {
        account: upper_acct.iter().map(|(p, b)| (*p, Some(b.clone()))).collect(),
        storage: upper_stor
            .iter()
            .map(|(p, b)| ((contract_owner, *p), Some(b.clone())))
            .collect(),
    };
    let fin = state.advance_finality_with_upper(hash2, Vec::new(), upper_updates).unwrap();
    assert_eq!(fin.finalized_number, 2);
    assert_eq!(fin.finalized_layers, 2);
    assert!(fin.retained_nodes > 0);

    // Block 1 intermediate roots STILL serve 200 via 256-block retention!
    let res_a1 = handle_request(&state, &format!("/v1/a/-/{}", hex(root1)), "");
    assert_eq!(res_a1.status, 200);
    check(&root1, &res_a1.body, MAX_TILE).unwrap();

    let res_s1 = handle_request(
        &state,
        &format!("/v1/s/{}/-/{}", hex(contract_owner), hex(stor_root1)),
        "",
    );
    assert_eq!(res_s1.status, 200);
    check(&stor_root1, &res_s1.body, MAX_TILE).unwrap();

    // Block 2 storage tile serves from NVMe write-through with ZERO S3 GETs!
    let s3_gets_before = s3.get_count.load(Ordering::Relaxed);
    let res_s2_hot = handle_request(
        &state,
        &format!("/v1/s/{}/-/{}", hex(contract_owner), hex(stor_root2)),
        "",
    );
    assert_eq!(res_s2_hot.status, 200);
    check(&stor_root2, &res_s2_hot.body, MAX_TILE).unwrap();
    assert_eq!(s3.get_count.load(Ordering::Relaxed), s3_gets_before);

    // 3. Simulate full restart with a brand-new EMPTY NVMe directory (recovering S3 state).
    let cold_nvme_dir = tempdir().unwrap();
    let recovered_packs =
        Arc::new(PackStore::recover_sparse(Arc::clone(&s3), cfg.clone()).unwrap());
    let cold_nvme = Arc::new(NvmeTier::open(cold_nvme_dir.path(), cfg.nvme.clone()).unwrap());
    let recovered_backend =
        Arc::new(TieredBackend::new(Arc::clone(&cold_nvme), Arc::clone(&recovered_packs)));
    let recovered_state = Arc::new(BalState::new(
        Arc::clone(&recovered_backend),
        cfg.clone(),
        ReadView::new(
            recovered_packs.manifest().finalized_number,
            recovered_packs.manifest().finalized_hash,
            recovered_packs.manifest().finalized_state_root,
            recovered_packs.upper_account_snapshot(),
            recovered_packs.upper_storage_snapshot(),
        ),
    ));

    // First storage tile read after cold restart does strictly 1.0 S3 Range GET
    // and populates Tier 1 NVMe + EWMA miss counter!
    let gets_before_cold = s3.get_count.load(Ordering::Relaxed);
    let cold_res = handle_request(
        &recovered_state,
        &format!("/v1/s/{}/-/{}", hex(contract_owner), hex(stor_root2)),
        "",
    );
    assert_eq!(cold_res.status, 200);
    check(&stor_root2, &cold_res.body, MAX_TILE).unwrap();
    assert_eq!(s3.get_count.load(Ordering::Relaxed), gets_before_cold + 1);

    // Second read hits NVMe cold_stor_lru: 0 S3 GETs!
    let warm_res = handle_request(
        &recovered_state,
        &format!("/v1/s/{}/-/{}", hex(contract_owner), hex(stor_root2)),
        "",
    );
    assert_eq!(warm_res.status, 200);
    assert_eq!(warm_res.body, cold_res.body);
    assert_eq!(s3.get_count.load(Ordering::Relaxed), gets_before_cold + 1);

    // Cold immutable reads (/v1/c, /v1/h, /v1/bal) recover cleanly from S3 immutable pack!
    let c_res = handle_request(&recovered_state, &format!("/v1/c/{}", hex(code_hash)), "");
    assert_eq!(c_res.status, 200);
    assert_eq!(c_res.body, code.as_ref());

    let h_res = handle_request(&recovered_state, &format!("/v1/h/{}", hex(hash2)), "");
    assert_eq!(h_res.status, 200);
    assert_eq!(h_res.body, raw_hdr2.as_ref());

    let b_res = handle_request(&recovered_state, &format!("/v1/bal/{}", hex(bal_hash2)), "");
    assert_eq!(b_res.status, 200);
    assert_eq!(b_res.body, raw_bal2.as_ref());

    // 4. Pareto rebalance promotes hot contract into persistent PinnedStore.
    let meta = recovered_packs.contract_meta(&contract_owner).unwrap();
    cold_nvme.upsert_contract_meta(
        contract_owner,
        meta.depth,
        meta.approx_leaves,
        meta.approx_zstd_bytes,
    );
    let plan = cold_nvme.plan_rebalance(Some(2));
    assert_eq!(plan.promote, vec![contract_owner]);
    let reb = recovered_backend.execute_rebalance(&plan).unwrap();
    assert_eq!(reb.promoted, vec![contract_owner]);
    assert!(cold_nvme.is_pinned(contract_owner));

    // Reopen NVMe dir (clean restart): pinned contract persists and serves with 0 S3 GETs!
    drop(recovered_state);
    drop(recovered_backend);
    drop(cold_nvme);

    let persisted_nvme = Arc::new(NvmeTier::open(cold_nvme_dir.path(), cfg.nvme.clone()).unwrap());
    assert!(persisted_nvme.is_pinned(contract_owner));
    let persisted_backend =
        Arc::new(TieredBackend::new(Arc::clone(&persisted_nvme), Arc::clone(&recovered_packs)));
    let persisted_state = Arc::new(BalState::new(
        Arc::clone(&persisted_backend),
        cfg.clone(),
        ReadView::new(
            recovered_packs.manifest().finalized_number,
            recovered_packs.manifest().finalized_hash,
            recovered_packs.manifest().finalized_state_root,
            recovered_packs.upper_account_snapshot(),
            recovered_packs.upper_storage_snapshot(),
        ),
    ));

    let gets_before_pinned = s3.get_count.load(Ordering::Relaxed);
    let pinned_res = handle_request(
        &persisted_state,
        &format!("/v1/s/{}/-/{}", hex(contract_owner), hex(stor_root2)),
        "",
    );
    assert_eq!(pinned_res.status, 200);
    assert_eq!(pinned_res.body, cold_res.body);
    assert_eq!(s3.get_count.load(Ordering::Relaxed), gets_before_pinned);
    assert_eq!(persisted_nvme.stats().pinned_hits, 1);

    // Verify all 3 storage slots decode via ethlight_tile::read on the recovered persisted origin.
    let mut rec_cache = Cache::default();
    for (slot, expected) in [(slot1, 999u64), (slot2, 222u64), (slot3, 333u64)] {
        let out = read(
            stor_root2,
            &Nibbles::unpack(keccak256(slot)),
            &mut rec_cache,
            MAX_TILE,
            |p, h| {
                let r = handle_request(
                    &persisted_state,
                    &format!("/v1/s/{}/{}/{}", hex(contract_owner), path_segment(p), hex(*h)),
                    "",
                );
                assert_eq!(r.status, 200);
                Some(r.body)
            },
        )
        .unwrap();
        assert_eq!(out, Outcome::Present(alloy_rlp::encode(U256::from(expected))));
    }

    // 5. Missing referenced S3 pack maps to HTTP 503 no-store (never 404!).
    let fault_nvme_dir = tempdir().unwrap();
    let fault_nvme = Arc::new(NvmeTier::open(fault_nvme_dir.path(), cfg.nvme.clone()).unwrap());
    let fault_backend =
        Arc::new(TieredBackend::new(Arc::clone(&fault_nvme), Arc::clone(&recovered_packs)));
    let fault_state = Arc::new(BalState::new(
        fault_backend,
        cfg,
        ReadView::new(
            recovered_packs.manifest().finalized_number,
            recovered_packs.manifest().finalized_hash,
            recovered_packs.manifest().finalized_state_root,
            recovered_packs.upper_account_snapshot(),
            recovered_packs.upper_storage_snapshot(),
        ),
    ));

    // Delete the referenced mutable pack from S3 underneath the pointer table.
    s3.delete_object(&pack_key(mutable_pack_id)).unwrap();
    let err_503 = handle_request(
        &fault_state,
        &format!("/v1/s/{}/-/{}", hex(contract_owner), hex(stor_root2)),
        "",
    );
    assert_eq!(err_503.status, 503);
    assert_eq!(err_503.header("Cache-Control"), Some(CACHE_NO_STORE));
}

#[test]
#[ignore = "connects over 127.0.0.1 TCP loopback"]
fn m2_tcp_http_server_smoke() {
    let nvme_dir = tempdir().unwrap();
    let cfg = OriginConfig::default();
    let s3 = Arc::new(MemObjectStore::new());
    let packs = Arc::new(PackStore::new_sparse(s3, cfg.clone()));
    let nvme = Arc::new(NvmeTier::open(nvme_dir.path(), cfg.nvme.clone()).unwrap());
    let backend = Arc::new(TieredBackend::new(nvme, packs));
    let state = Arc::new(BalState::new(
        backend,
        cfg,
        ReadView::new(0, B256::repeat_byte(0x01), EMPTY_ROOT_HASH, HashMap::new(), HashMap::new()),
    ));

    let addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let srv = spawn_http(addr, 2, Arc::clone(&state)).unwrap();
    let base = format!("http://{}", srv.addr());

    let hz_resp = ureq::get(&format!("{base}/healthz")).call().unwrap();
    assert_eq!(hz_resp.status(), 200);
    assert_eq!(
        hz_resp.headers().get("Cache-Control").and_then(|v| v.to_str().ok()),
        Some(CACHE_NO_STORE)
    );

    srv.shutdown();
}
