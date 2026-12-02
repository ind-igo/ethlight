//! `ethlight-evm`: Sans-I/O verified Ethereum EVM & proof engine over Merkle tiles.
//!
//! Runs identically on native targets (`crates/rpc`) and `wasm32-unknown-unknown`
//! (`edge/page/live.ts`) with zero trust in the HTTP/CDN origin.

pub mod exec;
pub mod store;
pub mod wasm;

pub use exec::{
    build_block_env, calc_header_blob_fee, call_step, create_access_list_step, estimate_gas_step,
    format_revert_message, spec_and_blob_params, tx_request_to_recovered, CallOutput,
    DEFAULT_CALL_GAS_CAP,
};
pub use store::{
    format_nibbles_prefix, parse_nibbles_prefix, EvmError, FetchNeed, Step, VerifiedBlock,
    VerifiedStore, DEFAULT_MAX_CACHED_CODES, DEFAULT_MAX_CACHED_HEADERS, DEFAULT_MAX_CACHED_NODES,
};

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_consensus::Header;
    use alloy_eips::eip2935::{HISTORY_SERVE_WINDOW, HISTORY_STORAGE_ADDRESS};
    use alloy_primitives::{address, keccak256, Address, Bytes, TxKind, B256, KECCAK256_EMPTY, U256};
    use alloy_rlp::Encodable;
    use alloy_rpc_types_eth::{
        state::{AccountOverride, StateOverride},
        TransactionInput, TransactionRequest,
    };
    use alloy_serde::storage::JsonStorageKey;
    use alloy_sol_types::{sol, SolError};
    use alloy_trie::{
        proof::{verify_proof, ProofRetainer},
        HashBuilder, Nibbles, TrieAccount, EMPTY_ROOT_HASH,
    };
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

    struct MockOrigin {
        header_bytes: HashMap<B256, Vec<u8>>,
        acct_trie: MapSource,
        stor_tries: HashMap<B256, MapSource>,
        codes: HashMap<B256, Bytes>,
        tile_max: usize,
    }

    impl MockOrigin {
        fn fulfill(&self, store: &mut VerifiedStore, needs: &[FetchNeed]) -> usize {
            let mut count = 0;
            for need in needs {
                count += 1;
                match need {
                    FetchNeed::Header { block_hash } => {
                        let raw = self.header_bytes.get(block_hash).expect("header present");
                        store.ingest_header(*block_hash, raw).unwrap();
                    }
                    FetchNeed::AccountTile { prefix, hash } => {
                        let at = parse_nibbles_prefix(prefix).unwrap();
                        let tile = build(&self.acct_trie, at, *hash, self.tile_max).unwrap();
                        store.ingest_tile(*hash, &tile.encode()).unwrap();
                    }
                    FetchNeed::StorageTile { owner, prefix, hash } => {
                        let at = parse_nibbles_prefix(prefix).unwrap();
                        let src = self.stor_tries.get(owner).expect("storage trie present");
                        let tile = build(src, at, *hash, self.tile_max).unwrap();
                        store.ingest_tile(*hash, &tile.encode()).unwrap();
                    }
                    FetchNeed::Bytecode { code_hash } => {
                        let code = self.codes.get(code_hash).expect("code present").clone();
                        store.ingest_code(*code_hash, code).unwrap();
                    }
                }
            }
            count
        }
    }

    /// Tiny contract:
    /// - calldata empty or byte[0] == 0: SLOAD(slot 7) and RETURN 32 bytes
    /// - calldata byte[0] == 1: BLOCKHASH(uint256(calldataload(1))) and RETURN 32 bytes
    /// - calldata byte[0] == 2: REVERT with Error("nope")
    fn make_test_fixture() -> (MockOrigin, B256, Address, B256) {
        sol! { error Error(string msg); }
        let revert_payload = Error { msg: "nope".into() }.abi_encode();

        // Runtime bytecode:
        // CALLDATALOAD(0) >> 248 -> selector byte
        // if selector == 1: CALLDATALOAD(1) -> BLOCKHASH -> MSTORE(0) -> RETURN(0, 32)
        // if selector == 2: push revert_payload into memory and REVERT(0, len)
        // default: PUSH1 7 -> SLOAD -> PUSH1 0 -> MSTORE -> PUSH1 32 -> PUSH1 0 -> RETURN
        let mut code = vec![
            0x60, 0x00, // PUSH1 0
            0x35, // CALLDATALOAD
            0x60, 0xf8, // PUSH1 248
            0x1c, // SHR -> byte0
            0x80, // DUP1
            0x60, 0x01, // PUSH1 1
            0x14, // EQ
            0x60, 0x00, // PUSH1 <blockhash_jumpdest> (patched at idx 11)
            0x57, // JUMPI
            0x60, 0x02, // PUSH1 2
            0x14, // EQ
            0x60, 0x00, // PUSH1 <revert_jumpdest> (patched at idx 17)
            0x57, // JUMPI
            // default branch:
            0x60, 0x07, // PUSH1 7
            0x54, // SLOAD
            0x60, 0x00, // PUSH1 0
            0x52, // MSTORE
            0x60, 0x20, // PUSH1 32
            0x60, 0x00, // PUSH1 0
            0xf3, // RETURN
        ];
        let blockhash_off = code.len();
        code[11] = blockhash_off as u8;
        code.extend_from_slice(&[
            0x5b, // JUMPDEST
            0x50, // POP (dup selector)
            0x60, 0x01, // PUSH1 1
            0x35, // CALLDATALOAD
            0x40, // BLOCKHASH
            0x60, 0x00, // PUSH1 0
            0x52, // MSTORE
            0x60, 0x20, // PUSH1 32
            0x60, 0x00, // PUSH1 0
            0xf3, // RETURN
        ]);
        let revert_off = code.len();
        code[17] = revert_off as u8;
        code.push(0x5b); // JUMPDEST
        for (idx, chunk) in revert_payload.chunks(32).enumerate() {
            let mut word = [0u8; 32];
            word[..chunk.len()].copy_from_slice(chunk);
            code.push(0x7f); // PUSH32
            code.extend_from_slice(&word);
            code.extend_from_slice(&[0x60, (idx * 32) as u8, 0x52]); // PUSH1 off, MSTORE
        }
        code.extend_from_slice(&[
            0x60,
            revert_payload.len() as u8, // PUSH1 len
            0x60,
            0x00, // PUSH1 0
            0xfd, // REVERT
        ]);

        let contract = address!("1111111111111111111111111111111111111111");
        let caller = address!("2222222222222222222222222222222222222222");
        let code_bytes = Bytes::from(code);
        let code_hash = keccak256(&code_bytes);

        // Contract storage: slot 7 = 0xdeadbeef, plus filler slots so storage trie has multiple nodes.
        let mut c_slots = Vec::new();
        for i in 0u64..40 {
            let val = if i == 7 { U256::from(0xdeadbeef_u64) } else { U256::from(i + 100) };
            let mut rlp = Vec::new();
            val.encode(&mut rlp);
            c_slots.push((keccak256(U256::from(i).to_be_bytes::<32>()), rlp));
        }
        let (c_stor_root, c_stor_src) = build_trie(c_slots);

        // EIP-2935 history contract storage: block 95 -> hash `hist_hash_95`.
        let hist_hash_95 = B256::repeat_byte(0x95);
        let ring_slot_95 = U256::from(95u64 % (HISTORY_SERVE_WINDOW as u64));
        let mut h_rlp = Vec::new();
        U256::from_be_bytes(hist_hash_95.0).encode(&mut h_rlp);
        let (h_stor_root, h_stor_src) =
            build_trie(vec![(keccak256(ring_slot_95.to_be_bytes::<32>()), h_rlp)]);

        // Account trie: contract, caller, EIP-2935 history contract, plus filler EOAs.
        let mut accts = Vec::new();
        let enc_acct = |acct: TrieAccount| {
            let mut b = Vec::new();
            acct.encode(&mut b);
            b
        };
        accts.push((
            keccak256(contract),
            enc_acct(TrieAccount {
                nonce: 1,
                balance: U256::from(5_000_000_000_000_000_000u128),
                storage_root: c_stor_root,
                code_hash,
            }),
        ));
        accts.push((
            keccak256(caller),
            enc_acct(TrieAccount {
                nonce: 9,
                balance: U256::from(10_000_000_000_000_000_000u128),
                storage_root: EMPTY_ROOT_HASH,
                code_hash: KECCAK256_EMPTY,
            }),
        ));
        accts.push((
            keccak256(HISTORY_STORAGE_ADDRESS),
            enc_acct(TrieAccount {
                nonce: 1,
                balance: U256::ZERO,
                storage_root: h_stor_root,
                code_hash: KECCAK256_EMPTY,
            }),
        ));
        for i in 0u32..400 {
            accts.push((
                keccak256(i.to_be_bytes()),
                enc_acct(TrieAccount {
                    nonce: i as u64,
                    balance: U256::from(i + 1),
                    storage_root: EMPTY_ROOT_HASH,
                    code_hash: KECCAK256_EMPTY,
                }),
            ));
        }
        let (state_root, acct_trie) = build_trie(accts);

        // Amsterdam/Gloas 23-field header on Sepolia (number = 100, timestamp = 1_795_000_000).
        let mut header = Header::default();
        header.parent_hash = B256::repeat_byte(0x99);
        header.state_root = state_root;
        header.number = 100;
        header.gas_limit = 36_000_000;
        header.gas_used = 100_000;
        header.timestamp = 1_795_000_000;
        header.base_fee_per_gas = Some(1_000_000_000);
        header.withdrawals_root = Some(EMPTY_ROOT_HASH);
        header.blob_gas_used = Some(0);
        header.excess_blob_gas = Some(0);
        header.parent_beacon_block_root = Some(B256::repeat_byte(0xbe));
        header.requests_hash = Some(B256::repeat_byte(0xee));
        header.block_access_list_hash = Some(B256::repeat_byte(0xba));
        header.slot_number = Some(11_700_000);

        let mut raw_header = Vec::new();
        header.encode(&mut raw_header);
        let block_hash = keccak256(&raw_header);

        let mut header_bytes = HashMap::new();
        header_bytes.insert(block_hash, raw_header);

        let mut stor_tries = HashMap::new();
        stor_tries.insert(keccak256(contract), c_stor_src);
        stor_tries.insert(keccak256(HISTORY_STORAGE_ADDRESS), h_stor_src);

        let mut codes = HashMap::new();
        codes.insert(code_hash, code_bytes);

        (
            MockOrigin {
                header_bytes,
                acct_trie,
                stor_tries,
                codes,
                tile_max: MAX_TILE,
            },
            block_hash,
            contract,
            hist_hash_95,
        )
    }

    #[test]
    fn sans_io_call_storage_blockhash_revert_estimate_and_access_list() {
        let (origin, block_hash, contract, hist_hash_95) = make_test_fixture();
        let mut store = VerifiedStore::new();
        let chain_id = 11_155_111u64; // Sepolia Amsterdam

        // 1. SLOAD(7) via sans-I/O witness loop:
        let req = TransactionRequest {
            to: Some(TxKind::Call(contract)),
            input: TransactionInput::new(Bytes::new()),
            ..Default::default()
        };
        let mut rounds = 0;
        let out = loop {
            match call_step(&store, chain_id, block_hash, &req, None).unwrap() {
                Step::Ready(out) => break out,
                Step::Need(needs) => {
                    rounds += 1;
                    assert!(rounds <= 8);
                    origin.fulfill(&mut store, &needs);
                }
            }
        };
        assert!(!out.reverted);
        assert_eq!(U256::from_be_slice(&out.output), U256::from(0xdeadbeef_u64));

        // Repeat call hits 0 network fetches!
        assert!(matches!(
            call_step(&store, chain_id, block_hash, &req, None).unwrap(),
            Step::Ready(_)
        ));

        // 2. Estimate gas + Create access list on warm cache require 0 network rounds:
        let est = match estimate_gas_step(&store, chain_id, block_hash, &req, None).unwrap() {
            Step::Ready(g) => g,
            Step::Need(_) => panic!("expected warm cache during estimate_gas_step"),
        };
        assert!(est >= 4_500 && est < 100_000, "unexpected gas estimate: {est}");

        let al_res = match create_access_list_step(&store, chain_id, block_hash, &req, None).unwrap()
        {
            Step::Ready(r) => r,
            Step::Need(_) => panic!("expected warm cache during create_access_list_step"),
        };
        assert!(al_res.error.is_none());
        assert_eq!(al_res.access_list.0.len(), 1);
        assert_eq!(al_res.access_list.0[0].address, contract);
        assert_eq!(al_res.access_list.0[0].storage_keys, vec![B256::with_last_byte(7)]);

        // 3. BLOCKHASH(95) resolved via EIP-2935 history storage contract!
        let mut bh_input = vec![1u8];
        bh_input.extend_from_slice(&U256::from(95u64).to_be_bytes::<32>());
        let bh_req = TransactionRequest {
            to: Some(TxKind::Call(contract)),
            input: TransactionInput::new(Bytes::from(bh_input)),
            ..Default::default()
        };
        let bh_out = loop {
            match call_step(&store, chain_id, block_hash, &bh_req, None).unwrap() {
                Step::Ready(out) => break out,
                Step::Need(needs) => {
                    origin.fulfill(&mut store, &needs);
                }
            }
        };
        assert!(!bh_out.reverted);
        assert_eq!(B256::from_slice(&bh_out.output), hist_hash_95);

        // 4. Revert reason decoding (`Error("nope")`):
        let rev_req = TransactionRequest {
            to: Some(TxKind::Call(contract)),
            input: TransactionInput::new(Bytes::from_static(&[2u8])),
            ..Default::default()
        };
        let Step::Ready(rev_out) = call_step(&store, chain_id, block_hash, &rev_req, None).unwrap()
        else {
            panic!("expected warm revert");
        };
        assert!(rev_out.reverted);
        assert_eq!(rev_out.revert_reason.as_deref(), Some("execution reverted: nope"));

        // 5. StateOverride (`stateDiff` overrides slot 7 to 0x1234):
        let mut ovr_map = StateOverride::default();
        let mut diff = alloy_primitives::map::B256HashMap::default();
        diff.insert(B256::with_last_byte(7), B256::from(U256::from(0x1234u64).to_be_bytes::<32>()));
        ovr_map.insert(
            contract,
            AccountOverride { state_diff: Some(diff), ..Default::default() },
        );
        let Step::Ready(ovr_out) =
            call_step(&store, chain_id, block_hash, &req, Some(&ovr_map)).unwrap()
        else {
            panic!("expected warm stateDiff call");
        };
        assert_eq!(U256::from_be_slice(&ovr_out.output), U256::from(0x1234u64));

        // 6. WASM JSON bridge round-trip:
        let wasm_req = serde_json::json!({
            "op": "call",
            "chainId": chain_id,
            "blockHash": block_hash,
            "tx": { "to": contract, "data": "0x" }
        });
        let wasm_resp: serde_json::Value = serde_json::from_slice(&wasm::handle_wasm_json(
            &store,
            &serde_json::to_vec(&wasm_req).unwrap(),
        ))
        .unwrap();
        assert_eq!(wasm_resp["status"], "call_ready");
        assert_eq!(wasm_resp["reverted"], false);
    }

    #[test]
    fn eip1186_proof_verifies_cryptographically_and_tampering_fails() {
        let (origin, block_hash, contract, _) = make_test_fixture();
        let mut store = VerifiedStore::new();

        // Tampered header/code/tile must be rejected before entering VerifiedStore.
        assert!(matches!(
            store.ingest_header(block_hash, b"wrong"),
            Err(EvmError::HeaderHashMismatch { .. })
        ));
        assert!(matches!(
            store.ingest_code(B256::repeat_byte(0xaa), Bytes::from_static(b"bad")),
            Err(EvmError::CodeHashMismatch { .. })
        ));
        assert!(matches!(
            store.ingest_tile(B256::repeat_byte(0xbb), b"bad"),
            Err(EvmError::TileCheck { .. })
        ));

        origin.fulfill(&mut store, &[FetchNeed::Header { block_hash }]);
        let state_root = store.get_header(&block_hash).unwrap().header.state_root;

        let keys = vec![
            JsonStorageKey::Number(U256::from(7)),
            JsonStorageKey::Number(U256::from(9999)), // absent slot proof
        ];
        let proof = loop {
            match store.read_proof(state_root, contract, &keys).unwrap() {
                Step::Ready(p) => break p,
                Step::Need(needs) => {
                    origin.fulfill(&mut store, &needs);
                }
            }
        };

        // Verify account proof with `alloy_trie::proof::verify_proof`!
        let expected_acct = TrieAccount {
            nonce: proof.nonce,
            balance: proof.balance,
            storage_root: proof.storage_hash,
            code_hash: proof.code_hash,
        };
        let mut acct_rlp = Vec::new();
        expected_acct.encode(&mut acct_rlp);
        verify_proof(
            state_root,
            Nibbles::unpack(keccak256(contract)),
            Some(acct_rlp),
            &proof.account_proof,
        )
        .expect("EIP-1186 account proof must pass alloy verify_proof");

        // Verify present slot (7) and absent slot (9999) proofs!
        assert_eq!(proof.storage_proof[0].value, U256::from(0xdeadbeef_u64));
        let mut slot7_rlp = Vec::new();
        U256::from(0xdeadbeef_u64).encode(&mut slot7_rlp);
        verify_proof(
            proof.storage_hash,
            Nibbles::unpack(keccak256(keys[0].as_b256())),
            Some(slot7_rlp),
            &proof.storage_proof[0].proof,
        )
        .expect("present storage slot proof must pass alloy verify_proof");

        assert_eq!(proof.storage_proof[1].value, U256::ZERO);
        verify_proof(
            proof.storage_hash,
            Nibbles::unpack(keccak256(keys[1].as_b256())),
            None,
            &proof.storage_proof[1].proof,
        )
        .expect("absent storage slot proof must pass alloy verify_proof");
    }
}
