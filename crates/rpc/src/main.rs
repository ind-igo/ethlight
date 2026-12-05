//! `ethlight-rpc` — Verified local-EVM Ethereum JSON-RPC light client.
//!
//! Connects to any untrusted `ethlight` static HTTP/CDN origin (e.g.
//! `https://ethlight-sepolia.indigo.foo`), verifies the beacon/Gloas head via
//! BLS sync-committee signatures, executes EVM calls locally via `evm2`, and
//! checks every trie tile and bytecode hash before returning a single RPC answer.

mod client;
mod server;

use crate::client::{
    spawn_origin_sse_listener, HttpOriginTransport, OriginSseMailbox, RpcEngineConfig,
    VerifiedRpcEngine,
};
use crate::server::spawn_rpc_server;
use alloy_primitives::B256;
use clap::Parser;
use ethlight_head::Network;
use signal_hook::consts::signal::{SIGINT, SIGTERM};
use signal_hook::flag;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};

#[derive(Debug, Parser)]
#[command(
    name = "ethlight-rpc",
    about = "Verified local-EVM Ethereum JSON-RPC light client over ethlight Merkle tiles"
)]
struct Cli {
    /// Base URL of the untrusted ethlight origin or CDN.
    #[arg(long, default_value = "https://ethlight-sepolia.indigo.foo")]
    origin: String,

    /// Ethereum network (`sepolia`, `mainnet`, `hoodi`).
    #[arg(long, default_value = "sepolia")]
    network: String,

    /// Trusted weak-subjectivity beacon block root checkpoint (`0x...`).
    /// Defaults to the built-in pinned checkpoint on Sepolia.
    #[arg(long)]
    checkpoint: Option<B256>,

    /// Local JSON-RPC HTTP listen address.
    #[arg(long, default_value = "127.0.0.1:8545")]
    listen: SocketAddr,

    /// Head polling interval in milliseconds.
    #[arg(long, default_value_t = 2_000)]
    poll_interval_ms: u64,

    /// Pin `"latest"` to the sync-committee-signed `"safe"` head instead of `0`-slot `latest.json`.
    #[arg(long, default_value_t = false)]
    strict_head: bool,

    /// Optional upstream JSON-RPC URL to forward `eth_sendRawTransaction`.
    #[arg(long)]
    send_rpc: Option<String>,

    /// Number of HTTP worker threads.
    #[arg(long, default_value_t = 8)]
    workers: usize,
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let network = match Network::from_name(&cli.network) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("ethlight-rpc error: {e}");
            std::process::exit(2);
        }
    };

    let mut cfg = RpcEngineConfig::for_network(network, cli.checkpoint);
    cfg.strict_head = cli.strict_head;
    cfg.send_rpc = cli.send_rpc;

    if cfg.checkpoint.is_none() {
        eprintln!(
            "ethlight-rpc error: --checkpoint <0x...> is required for network `{}`",
            cli.network
        );
        std::process::exit(2);
    }

    let transport = HttpOriginTransport::new(&cli.origin);
    let engine = Arc::new(VerifiedRpcEngine::new(cfg.clone(), transport));

    info!(
        origin = %cli.origin,
        network = %cli.network,
        chain_id = cfg.chain_id,
        checkpoint = %cfg.checkpoint.unwrap(),
        "bootstrapping verified beacon light client..."
    );

    match engine.sync_once() {
        Ok(snap) => info!(
            latest_block = snap.latest_number,
            latest_hash = %snap.latest_hash,
            safe_block = snap.safe_number,
            finalized_block = snap.finalized_number,
            participants = snap.participants,
            "verified initial execution head"
        ),
        Err(e) => {
            eprintln!("ethlight-rpc bootstrap error: {e}");
            std::process::exit(1);
        }
    }

    let server = match spawn_rpc_server(Arc::clone(&engine), cli.listen, cli.workers) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ethlight-rpc bind error: {e}");
            std::process::exit(1);
        }
    };
    info!(listen = %server.local_addr(), "verified JSON-RPC server listening");

    let stop = Arc::new(AtomicBool::new(false));
    let _ = flag::register(SIGINT, Arc::clone(&stop));
    let _ = flag::register(SIGTERM, Arc::clone(&stop));

    let poll_dur = Duration::from_millis(cli.poll_interval_ms.max(250));
    let sse_mailbox = OriginSseMailbox::new();
    let sse_handle = match spawn_origin_sse_listener(
        cli.origin.clone(),
        Arc::clone(&stop),
        Arc::clone(&sse_mailbox),
    ) {
        Ok(h) => Some(h),
        Err(e) => {
            warn!(error = %e, "failed spawning /head/events SSE listener; falling back to polling");
            None
        }
    };

    let mut last_logged_latest = engine.head_snapshot().map(|h| h.latest_number).unwrap_or(0);
    let mut last_rest_reconcile = std::time::Instant::now();
    let mut last_bad_sse_rest: Option<std::time::Instant> = None;

    while !stop.load(Ordering::Relaxed) {
        let wait_dur = if sse_mailbox.is_connected() {
            Duration::from_secs(30).max(poll_dur)
        } else {
            poll_dur
        };
        sse_mailbox.wait_for_wake(wait_dur, &stop);
        if stop.load(Ordering::Relaxed) {
            break;
        }

        let batch = sse_mailbox.drain();
        let res = reconcile_head_batch(
            &engine,
            &batch,
            poll_dur,
            &mut last_rest_reconcile,
            &mut last_bad_sse_rest,
        );

        match res {
            Ok(snap) => {
                if snap.latest_number != last_logged_latest {
                    info!(
                        latest = snap.latest_number,
                        safe = snap.safe_number,
                        finalized = snap.finalized_number,
                        participants = snap.participants,
                        sse = batch.connected,
                        "head advanced"
                    );
                    last_logged_latest = snap.latest_number;
                }
            }
            Err(e) => warn!(error = %e, "head sync failed; retaining last verified head"),
        }
    }

    info!("shutting down ethlight-rpc...");
    sse_mailbox.wake();
    drop(sse_handle);
    server.shutdown();
}

fn reconcile_head_batch<T: client::OriginTransport>(
    engine: &VerifiedRpcEngine<T>,
    batch: &client::OriginSseBatch,
    poll_dur: Duration,
    last_rest_reconcile: &mut std::time::Instant,
    last_bad_sse_rest: &mut Option<std::time::Instant>,
) -> Result<client::HeadSnapshot, String> {
    if !batch.has_events() {
        *last_rest_reconcile = std::time::Instant::now();
        return engine.sync_once();
    }
    let need_rest = (!batch.connected && last_rest_reconcile.elapsed() >= poll_dur)
        || last_rest_reconcile.elapsed() >= Duration::from_secs(30);
    match engine.apply_head_payloads(
        batch.finality.as_deref(),
        batch.optimistic.as_deref(),
        batch.latest.as_deref(),
    ) {
        Ok(snap) if !need_rest => Ok(snap),
        Ok(snap) => {
            *last_rest_reconcile = std::time::Instant::now();
            engine.sync_once().or(Ok(snap))
        }
        Err(e) if last_bad_sse_rest.is_none_or(|t| t.elapsed() >= Duration::from_secs(10)) => {
            warn!(error = %e, "ignoring invalid SSE head payload; reconciling via REST");
            *last_bad_sse_rest = Some(std::time::Instant::now());
            *last_rest_reconcile = std::time::Instant::now();
            engine.sync_once()
        }
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::client::{HeadSnapshot, OriginTransport, RpcEngineConfig, VerifiedRpcEngine};
    use super::server::handle_json_rpc_bytes;
    use alloy_consensus::Header;
    use alloy_eips::eip2935::{HISTORY_SERVE_WINDOW, HISTORY_STORAGE_ADDRESS};
    use alloy_primitives::{address, keccak256, Bytes, B256, KECCAK256_EMPTY, U256};
    use alloy_rlp::Encodable;
    use alloy_rpc_types_eth::EIP1186AccountProofResponse;
    use alloy_sol_types::{sol, SolError};
    use alloy_trie::{
        proof::{verify_proof, ProofRetainer},
        HashBuilder, Nibbles, TrieAccount, EMPTY_ROOT_HASH,
    };
    use ethlight_evm::parse_nibbles_prefix;
    use ethlight_head::Network;
    use ethlight_tile::{build, Ref, Source, SourceError, MAX_TILE};
    use std::collections::HashMap;

    struct MapSource(HashMap<Nibbles, Vec<u8>>);
    impl Source for MapSource {
        fn nodes(&self, level: &[Ref]) -> Result<Vec<Option<Vec<u8>>>, SourceError> {
            Ok(level.iter().map(|(p, _)| self.0.get(p).cloned()).collect())
        }
    }

    fn build_trie(mut leaves: Vec<(B256, Vec<u8>)>) -> (B256, MapSource) {
        if leaves.is_empty() {
            return (EMPTY_ROOT_HASH, MapSource(HashMap::new()));
        }
        leaves.sort_by_key(|(k, _)| *k);
        let targets = leaves.iter().map(|(k, _)| Nibbles::unpack(*k));
        let mut hb = HashBuilder::default().with_proof_retainer(ProofRetainer::from_iter(targets));
        for (k, v) in &leaves {
            hb.add_leaf(Nibbles::unpack(*k), v);
        }
        let root = hb.root();
        let map = hb
            .take_proof_nodes()
            .into_nodes_sorted()
            .into_iter()
            .map(|(p, b)| (p, b.to_vec()))
            .collect();
        (root, MapSource(map))
    }

    struct MockHttpOrigin {
        headers: HashMap<B256, Vec<u8>>,
        acct: MapSource,
        stor: HashMap<B256, MapSource>,
        codes: HashMap<B256, Vec<u8>>,
    }

    impl OriginTransport for MockHttpOrigin {
        fn get_bytes(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
            let parts: Vec<&str> = path.trim_start_matches('/').split('/').collect();
            match parts.as_slice() {
                ["v1", "h", h] => {
                    let bh: B256 = h.parse().map_err(|e| format!("{e}"))?;
                    Ok(self.headers.get(&bh).cloned())
                }
                ["v1", "c", h] => {
                    let ch: B256 = h.parse().map_err(|e| format!("{e}"))?;
                    Ok(self.codes.get(&ch).cloned())
                }
                ["v1", "a", prefix, h] => {
                    let at = parse_nibbles_prefix(prefix)?;
                    let root: B256 = h.parse().map_err(|e| format!("{e}"))?;
                    Ok(build(&self.acct, at, root, MAX_TILE).ok().map(|t| t.encode()))
                }
                ["v1", "s", owner_s, prefix, h] => {
                    let owner: B256 = owner_s.parse().map_err(|e| format!("{e}"))?;
                    let at = parse_nibbles_prefix(prefix)?;
                    let root: B256 = h.parse().map_err(|e| format!("{e}"))?;
                    let Some(src) = self.stor.get(&owner) else {
                        return Ok(None);
                    };
                    Ok(build(src, at, root, MAX_TILE).ok().map(|t| t.encode()))
                }
                _ => Ok(None),
            }
        }

        fn post_json(&self, _url: &str, _body: &[u8]) -> Result<Vec<u8>, String> {
            Ok(br#"{"jsonrpc":"2.0","id":1,"result":"0x1234"}"#.to_vec())
        }
    }

    fn call_rpc(engine: &VerifiedRpcEngine<MockHttpOrigin>, req: serde_json::Value) -> serde_json::Value {
        let bytes = serde_json::to_vec(&req).unwrap();
        let out = handle_json_rpc_bytes(engine, &bytes).expect("response body");
        serde_json::from_slice(&out).unwrap()
    }

    #[test]
    fn full_json_rpc_surface_single_batch_revert_proof_and_canonical_guard() {
        sol! { error Error(string msg); }
        let rev_payload = Error { msg: "denied".into() }.abi_encode();

        // Runtime bytecode: byte0 == 1 -> REVERT Error("denied"), else SLOAD(slot 3) -> RETURN 32B.
        let mut code = vec![
            0x60, 0x00, 0x35, 0x60, 0xf8, 0x1c, // CALLDATALOAD(0) >> 248
            0x60, 0x01, 0x14, // == 1
            0x60, 0x00, // PUSH1 <rev_off> (idx 10)
            0x57, // JUMPI
            0x60, 0x03, 0x54, 0x60, 0x00, 0x52, 0x60, 0x20, 0x60, 0x00, 0xf3,
        ];
        let rev_off = code.len();
        code[10] = rev_off as u8;
        code.push(0x5b); // JUMPDEST
        for (idx, chunk) in rev_payload.chunks(32).enumerate() {
            let mut word = [0u8; 32];
            word[..chunk.len()].copy_from_slice(chunk);
            code.push(0x7f);
            code.extend_from_slice(&word);
            code.extend_from_slice(&[0x60, (idx * 32) as u8, 0x52]);
        }
        code.extend_from_slice(&[0x60, rev_payload.len() as u8, 0x60, 0x00, 0xfd]);

        let contract = address!("3333333333333333333333333333333333333333");
        let code_hash = keccak256(&code);

        let mut slot3_rlp = Vec::new();
        U256::from(42_000_000u64).encode(&mut slot3_rlp);
        let (c_stor_root, c_stor_src) =
            build_trie(vec![(keccak256(U256::from(3).to_be_bytes::<32>()), slot3_rlp)]);

        // Block 49 header (historical parent in EIP-2935):
        let mut hdr49 = Header::default();
        hdr49.number = 49;
        hdr49.gas_limit = 36_000_000;
        hdr49.gas_used = 18_000_000;
        hdr49.timestamp = 1_795_000_000;
        hdr49.base_fee_per_gas = Some(1_000_000_000);
        hdr49.withdrawals_root = Some(EMPTY_ROOT_HASH);
        hdr49.blob_gas_used = Some(0);
        hdr49.excess_blob_gas = Some(0);
        hdr49.parent_beacon_block_root = Some(B256::repeat_byte(0xbe));
        hdr49.requests_hash = Some(B256::repeat_byte(0xee));
        hdr49.block_access_list_hash = Some(B256::repeat_byte(0xba));
        hdr49.slot_number = Some(11_700_049);
        let mut raw_hdr49 = Vec::new();
        hdr49.encode(&mut raw_hdr49);
        let hash49 = keccak256(&raw_hdr49);

        // Orphan block 49 (non-canonical):
        let mut orphan49 = hdr49.clone();
        orphan49.extra_data = Bytes::from_static(b"orphan");
        let mut raw_orphan49 = Vec::new();
        orphan49.encode(&mut raw_orphan49);
        let orphan_hash49 = keccak256(&raw_orphan49);

        // EIP-2935 stores canonical block 49:
        let ring49 = U256::from(49u64 % (HISTORY_SERVE_WINDOW as u64));
        let mut h49_rlp = Vec::new();
        U256::from_be_bytes(hash49.0).encode(&mut h49_rlp);
        let (hist_root, hist_src) =
            build_trie(vec![(keccak256(ring49.to_be_bytes::<32>()), h49_rlp)]);

        let enc_acct = |a: TrieAccount| {
            let mut v = Vec::new();
            a.encode(&mut v);
            v
        };
        let (state_root, acct_src) = build_trie(vec![
            (
                keccak256(contract),
                enc_acct(TrieAccount {
                    nonce: 7,
                    balance: U256::from(123_456_789u64),
                    storage_root: c_stor_root,
                    code_hash,
                }),
            ),
            (
                keccak256(HISTORY_STORAGE_ADDRESS),
                enc_acct(TrieAccount {
                    nonce: 1,
                    balance: U256::ZERO,
                    storage_root: hist_root,
                    code_hash: KECCAK256_EMPTY,
                }),
            ),
        ]);

        let mut hdr50 = hdr49.clone();
        hdr50.parent_hash = hash49;
        hdr50.state_root = state_root;
        hdr50.number = 50;
        hdr50.timestamp = 1_795_000_012;
        hdr50.slot_number = Some(11_700_050);
        let mut raw_hdr50 = Vec::new();
        hdr50.encode(&mut raw_hdr50);
        let hash50 = keccak256(&raw_hdr50);

        let mut headers = HashMap::new();
        headers.insert(hash49, raw_hdr49);
        headers.insert(orphan_hash49, raw_orphan49);
        headers.insert(hash50, raw_hdr50);

        let mut stor = HashMap::new();
        stor.insert(keccak256(contract), c_stor_src);
        stor.insert(keccak256(HISTORY_STORAGE_ADDRESS), hist_src);

        let mut codes = HashMap::new();
        codes.insert(code_hash, code);

        let mut cfg = RpcEngineConfig::for_network(Network::Sepolia, None);
        cfg.enforce_wall_clock = false;
        cfg.send_rpc = Some("http://127.0.0.1:9999".into());
        let engine = VerifiedRpcEngine::new(
            cfg,
            MockHttpOrigin { headers, acct: acct_src, stor, codes },
        );
        engine.set_verified_heads(HeadSnapshot {
            latest_hash: hash50,
            latest_number: 50,
            safe_hash: hash50,
            safe_number: 50,
            finalized_hash: hash49,
            finalized_number: 49,
            participants: 510,
            signed_at: 1_795_000_024,
        });

        // 1. Batch JSON-RPC request:
        let batch = call_rpc(
            &engine,
            serde_json::json!([
                {"jsonrpc": "2.0", "id": 1, "method": "eth_chainId"},
                {"jsonrpc": "2.0", "id": 2, "method": "eth_blockNumber"},
                {"jsonrpc": "2.0", "id": 3, "method": "eth_getBalance", "params": [contract, "latest"]},
                {"jsonrpc": "2.0", "id": 4, "method": "eth_getTransactionCount", "params": [contract]},
                {"jsonrpc": "2.0", "id": 5, "method": "eth_getStorageAt", "params": [contract, "0x3", "latest"]}
            ]),
        );
        assert_eq!(batch[0]["result"], "0xaa36a7", "b0={batch}");
        assert_eq!(batch[1]["result"], "0x32", "b1={batch}");
        assert_eq!(batch[2]["result"], "0x75bcd15", "b2={batch}");
        assert_eq!(batch[3]["result"], "0x7");
        assert_eq!(
            batch[4]["result"],
            format!("{:#x}", B256::from(U256::from(42_000_000u64).to_be_bytes::<32>()))
        );

        // 2. eth_call success + revert (standard code: 3 + hex revert data):
        let ok_call = call_rpc(
            &engine,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 10, "method": "eth_call",
                "params": [{"to": contract, "data": "0x"}, "latest"]
            }),
        );
        assert_eq!(
            ok_call["result"],
            format!("{:#x}", B256::from(U256::from(42_000_000u64).to_be_bytes::<32>()))
        );

        let rev_call = call_rpc(
            &engine,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 11, "method": "eth_call",
                "params": [{"to": contract, "data": "0x01"}, "latest"]
            }),
        );
        assert_eq!(rev_call["error"]["code"], 3);
        assert_eq!(rev_call["error"]["message"], "execution reverted: denied");
        assert!(rev_call["error"]["data"].as_str().unwrap().starts_with("0x08c379a0"));

        // 3. eth_estimateGas + eth_createAccessList + eth_feeHistory:
        let est = call_rpc(
            &engine,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 12, "method": "eth_estimateGas",
                "params": [{"to": contract, "data": "0x"}]
            }),
        );
        assert!(est["result"].as_str().unwrap().starts_with("0x"));

        let al = call_rpc(
            &engine,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 13, "method": "eth_createAccessList",
                "params": [{"to": contract, "data": "0x"}]
            }),
        );
        assert_eq!(al["result"]["accessList"].as_array().unwrap().len(), 1);

        let fh = call_rpc(
            &engine,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 14, "method": "eth_feeHistory",
                "params": ["0x2", "latest", [25.0, 75.0]]
            }),
        );
        assert_eq!(fh["result"]["oldestBlock"], "0x31");
        assert_eq!(fh["result"]["baseFeePerGas"].as_array().unwrap().len(), 3);

        // 4. EIP-1898 `requireCanonical: true` rejects non-canonical orphan block 49!
        let orphan_resp = call_rpc(
            &engine,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 15, "method": "eth_getBalance",
                "params": [contract, {"blockHash": orphan_hash49, "requireCanonical": true}]
            }),
        );
        assert_eq!(orphan_resp["error"]["code"], -32001);

        // 5. eth_getProof returns cryptographically verifiable EIP-1186 proof:
        let proof_resp = call_rpc(
            &engine,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 16, "method": "eth_getProof",
                "params": [contract, ["0x3"], "latest"]
            }),
        );
        let proof: EIP1186AccountProofResponse =
            serde_json::from_value(proof_resp["result"].clone()).unwrap();
        let mut expected_acct_rlp = Vec::new();
        TrieAccount {
            nonce: proof.nonce,
            balance: proof.balance,
            storage_root: proof.storage_hash,
            code_hash: proof.code_hash,
        }
        .encode(&mut expected_acct_rlp);
        verify_proof(
            state_root,
            Nibbles::unpack(keccak256(contract)),
            Some(expected_acct_rlp),
            &proof.account_proof,
        )
        .unwrap();
    }

    #[test]
    fn origin_sse_frame_parser_and_mailbox_coalesce_and_wake() {
        use crate::client::{read_sse_frame, OriginSseMailbox};
        use std::sync::atomic::AtomicBool;
        use std::time::Duration;

        let raw = concat!(
            ": connected\n",
            "retry: 2000\n\n",
            "event: optimistic\n",
            "data: {\"opt\":1}\n\n",
            "event: latest\n",
            "data: {\"number\":50}\n\n",
            "event: latest\n",
            "data: {\"number\":51}\n\n",
        );
        let mut cursor = std::io::Cursor::new(raw.as_bytes());
        let mut line_buf = Vec::new();
        let mailbox = OriginSseMailbox::new();
        mailbox.set_connected(true);

        while let Some((ev, data)) = read_sse_frame(&mut cursor, &mut line_buf).unwrap() {
            mailbox.push(&ev, data);
        }

        let stop = AtomicBool::new(false);
        assert!(mailbox.wait_for_wake(Duration::from_millis(20), &stop));
        let batch = mailbox.drain();
        assert!(batch.connected);
        assert_eq!(batch.optimistic.as_deref(), Some(&br#"{"opt":1}"#[..]));
        assert_eq!(batch.latest.as_deref(), Some(&br#"{"number":51}"#[..]));

        mailbox.set_connected(false);
        assert!(mailbox.wait_for_wake(Duration::from_millis(20), &stop));
        assert!(!mailbox.drain().connected);
    }

    #[test]
    fn latest_tip_selection_prevents_stale_cdn_regression_and_follows_reorgs() {
        use crate::client::OriginLatestJson;

        let mk_hdr = |num: u64, ts: u64, parent: B256| -> (B256, Vec<u8>) {
            let hdr = Header {
                number: num,
                timestamp: ts,
                parent_hash: parent,
                gas_limit: 30_000_000,
                gas_used: 100_000,
                ..Default::default()
            };
            let mut rlp = Vec::new();
            hdr.encode(&mut rlp);
            (keccak256(&rlp), rlp)
        };

        let (h100a, rlp100a) = mk_hdr(100, 1_700_000_000, B256::repeat_byte(0x09));
        let (h101a, rlp101a) = mk_hdr(101, 1_700_000_012, h100a);
        let (h100b, rlp100b) = mk_hdr(100, 1_700_000_001, B256::repeat_byte(0x09));

        let mut headers = HashMap::new();
        headers.insert(h100a, rlp100a);
        headers.insert(h101a, rlp101a);
        headers.insert(h100b, rlp100b);

        let origin = MockHttpOrigin {
            headers,
            acct: MapSource(HashMap::new()),
            stor: HashMap::new(),
            codes: HashMap::new(),
        };
        let mut cfg = RpcEngineConfig::for_network(Network::Sepolia, None);
        cfg.enforce_wall_clock = false;
        let engine = VerifiedRpcEngine::new(cfg, origin);

        let lat_101a = OriginLatestJson {
            slot: 201,
            number: 101,
            hash: h101a,
            parent_hash: h100a,
            state_root: EMPTY_ROOT_HASH,
            timestamp: 1_700_000_012,
            committee_slot: 200,
            committee_hash: h100a,
        };
        let stale_100a = OriginLatestJson {
            slot: 200,
            number: 100,
            hash: h100a,
            parent_hash: B256::repeat_byte(0x09),
            state_root: EMPTY_ROOT_HASH,
            timestamp: 1_700_000_000,
            committee_slot: 200,
            committee_hash: h100a,
        };

        // 1. SSE advances tip to 101a (extending safe 100a).
        assert_eq!(
            engine.select_verified_latest_tip(Some(lat_101a), h100a, 100, 1_700_000_000, None),
            (h101a, 101)
        );
        // 2. Subsequent stale CDN `latest.json` (100a) or missing `latest.json` (`None`) MUST NOT regress 101a!
        assert_eq!(
            engine.select_verified_latest_tip(Some(stale_100a), h100a, 100, 1_700_000_000, None),
            (h101a, 101)
        );
        assert_eq!(
            engine.select_verified_latest_tip(None, h100a, 100, 1_700_000_000, None),
            (h101a, 101)
        );
        // 3. Reorg moving `safe_hash` to `100b` invalidates `101a` immediately and lands on `100b`.
        assert_eq!(
            engine.select_verified_latest_tip(None, h100b, 100, 1_700_000_001, None),
            (h100b, 100)
        );
    }
}
