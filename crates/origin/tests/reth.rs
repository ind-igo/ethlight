//! Tiles from a reth database written with reth's own code, read back with
//! the client's verified read.

use alloy_primitives::{keccak256, Address, B256, U256};
use alloy_rlp::Decodable;
use alloy_trie::{Nibbles, TrieAccount, EMPTY_ROOT_HASH};
use ethlight_origin::{handle, state_at, RethSource, WINDOW};
use ethlight_tile::{build, check, read, Cache, Outcome, Ref, Source, SourceError, MAX_TILE};
use reth_ethereum::{
    primitives::{Account, Bytecode, Header, RecoveredBlock, StorageEntry},
    provider::{
        db::{tables, transaction::DbTxMut},
        providers::BlockchainProvider,
        test_utils::{create_test_provider_factory, MockNodeTypesWithDB},
        HashingWriter, TrieWriter,
    },
    storage::{BlockWriter, StageCheckpointWriter, StateProofProvider, StateRootProvider},
    Block,
    trie::{HashedPostState, MultiProofTargets, TrieInput},
};
use reth_stages_types::{StageCheckpoint, StageId};
use std::cell::Cell;

fn word(i: u64, tag: u8) -> B256 {
    keccak256([&i.to_be_bytes()[..], &[tag]].concat())
}

/// Counts multiproof calls (one per level).
struct Counted<S>(S, Cell<usize>);

impl<S: Source> Source for Counted<S> {
    fn nodes(&self, level: &[Ref]) -> Result<Vec<Option<Vec<u8>>>, SourceError> {
        self.1.set(self.1.get() + 1);
        self.0.nodes(level)
    }
}

type Accounts = Vec<(Address, Account, Vec<(B256, U256)>)>;

/// A test DB: 400 accounts, every third with storage, one with 1,000 slots
/// so its storage trie spans several tiles; one bytecode, `CODE`; three
/// empty blocks with this state. Returns the accounts, the state root, the
/// block hashes and a provider.
fn setup() -> (Accounts, B256, Vec<B256>, BlockchainProvider<MockNodeTypesWithDB>) {
    let accounts: Accounts = (0..400u64)
        .map(|i| {
            let acc = Account {
                nonce: i,
                balance: U256::from(i * 1_000 + 1),
                bytecode_hash: (i % 3 == 0).then(|| word(i, 1)),
                ..Default::default()
            };
            let n = if i == 0 { 1_000 } else if i % 3 == 0 { i % 40 + 1 } else { 0 };
            let slots = (0..n).map(|j| (word(i << 20 | j, 2), U256::from_be_bytes(word(j, 3).0))).collect();
            (Address::from_word(word(i, 0)), acc, slots)
        })
        .collect();

    let factory = create_test_provider_factory();
    let rw = factory.provider_rw().unwrap();
    rw.insert_account_for_hashing(accounts.iter().map(|(a, acc, _)| (*a, Some(*acc)))).unwrap();
    rw.insert_storage_for_hashing(
        accounts.iter().map(|(a, _, s)| (*a, s.iter().map(|&(key, value)| StorageEntry { key, value }))),
    )
    .unwrap();
    rw.commit().unwrap();
    let (root, updates) = factory.latest().unwrap().state_root_with_updates(HashedPostState::default()).unwrap();
    let rw = factory.provider_rw().unwrap();
    rw.write_trie_updates(updates).unwrap();
    rw.commit().unwrap();

    // Three empty blocks, the last with this state, opened by hash through
    // reth's overlay provider the way a `?block=` hint is.
    let rw = factory.provider_rw().unwrap();
    let hashes: Vec<B256> = (0..3u64)
        .map(|number| {
            let header = Header { number, state_root: root, ..Default::default() };
            let block = RecoveredBlock::new_unhashed(Block { header, body: Default::default() }, vec![]);
            rw.insert_block(&block).unwrap();
            block.hash()
        })
        .collect();
    rw.save_stage_checkpoint(StageId::Finish, StageCheckpoint::new(2)).unwrap();
    rw.tx_ref().put::<tables::Bytecodes>(keccak256(CODE), Bytecode::new_raw(CODE.into())).unwrap();
    rw.commit().unwrap();
    (accounts, root, hashes, BlockchainProvider::new(factory).unwrap())
}

const CODE: &[u8] = &[0x60, 0x00, 0x60, 0x00, 0xf3];

#[test]
fn reads_every_account_and_slot_through_reth_tiles() {
    let (accounts, root, hashes, provider) = setup();
    assert!(state_at(&provider, B256::ZERO, WINDOW).unwrap().is_none(), "unknown block");
    assert!(state_at(&provider, hashes[0], 1).unwrap().is_none(), "outside the window");
    assert!(state_at(&provider, hashes[1], 1).unwrap().is_some());
    let state = state_at(&provider, hashes[2], WINDOW).unwrap().unwrap();
    // The persisted trie tables agree with the hashed state.
    assert_eq!(state.state_root(HashedPostState::default()).unwrap(), root);

    for max in [600, 4096, MAX_TILE, 1 << 20] {
        let (calls, tiles) = (Cell::new(0), Cell::new(0));
        let fetch = |owner| {
            let (calls, tiles, state) = (&calls, &tiles, &state);
            move |p: &Nibbles, h: &B256| {
                let src = Counted(RethSource { state, owner }, Cell::new(0));
                let t = build(&src, *p, *h, max).unwrap();
                calls.set(calls.get() + src.1.get());
                tiles.set(tiles.get() + 1);
                Some(t.encode())
            }
        };
        let mut cache = Cache::default();
        for (addr, acc, slots) in &accounts {
            let owner = keccak256(addr);
            let o = read(root, &Nibbles::unpack(owner), &mut cache, max, fetch(None)).unwrap();
            let Outcome::Present(leaf) = o else { panic!("account {addr} missing at max {max}: {o:?}") };
            let a = TrieAccount::decode(&mut &leaf[..]).unwrap();
            assert_eq!((a.nonce, a.balance, a.code_hash), (acc.nonce, acc.balance, acc.get_bytecode_hash()));
            assert_eq!(a.storage_root == EMPTY_ROOT_HASH, slots.is_empty());
            for (slot, value) in slots {
                let key = Nibbles::unpack(keccak256(slot));
                let o = read(a.storage_root, &key, &mut cache, max, fetch(Some(owner))).unwrap();
                assert_eq!(o, Outcome::Present(alloy_rlp::encode(value)), "slot of {addr} at max {max}");
            }
            if !slots.is_empty() {
                let key = Nibbles::unpack(keccak256(B256::repeat_byte(0xee)));
                let o = read(a.storage_root, &key, &mut cache, max, fetch(Some(owner))).unwrap();
                assert_eq!(o, Outcome::Absent);
            }
        }
        let absent = Nibbles::unpack(keccak256(Address::repeat_byte(0xee)));
        assert_eq!(read(root, &absent, &mut cache, max, fetch(None)).unwrap(), Outcome::Absent);
        eprintln!("max {max}: {} tiles, {} multiproof calls", tiles.get(), calls.get());
        if max == 1 << 20 {
            assert_eq!(tiles.get(), 1 + accounts.iter().filter(|a| !a.2.is_empty()).count());
        }
    }

    // Proof nodes per target: one level of 16 targets under the root.
    let level = (0..16u8).map(|i| {
        let mut k = B256::ZERO;
        k[0] = i << 4;
        k
    });
    let n = state.multiproof(TrieInput::default(), MultiProofTargets::accounts(level)).unwrap().account_subtree.len();
    eprintln!("16 depth-1 targets: {n} account proof nodes");
}

#[test]
fn serves_tiles_code_and_headers_over_the_handler() {
    let (accounts, root, hashes, provider) = setup();
    let block = format!("block={:x}", hashes[2]);
    let get = |path: &str, query: &str| {
        let r = handle(&provider, path, query);
        let no_store = r.headers.contains(&("Cache-Control", "no-store"));
        assert_eq!(no_store, r.status != 200, "{path}: {r:?}");
        (r.status, r.body)
    };
    let hex = |p: &Nibbles| p.to_vec().iter().map(|n| format!("{n:x}")).collect::<String>();

    // Account tiles: the root at `-`, and one below it.
    let (status, tile) = get(&format!("/v1/a/-/{root:x}"), &block);
    assert_eq!(status, 200);
    check(&root, &tile, MAX_TILE).unwrap();
    let state = state_at(&provider, hashes[2], WINDOW).unwrap().unwrap();
    let (p, h) = build(&RethSource { state: &state, owner: None }, Nibbles::default(), root, MAX_TILE).unwrap().below[0];
    assert!(!p.is_empty());
    let (status, tile) = get(&format!("/v1/a/{}/{h:x}", hex(&p)), &block);
    assert_eq!(status, 200);
    check(&h, &tile, MAX_TILE).unwrap();

    // A storage tile: the root tile of the 1,000-slot account, found by
    // reading the account through the handler.
    let owner = keccak256(accounts[0].0);
    let fetch = |p: &Nibbles, h: &B256| Some(get(&format!("/v1/a/{}/{h:x}", if p.is_empty() { "-".into() } else { hex(p) }), &block).1);
    let o = read(root, &Nibbles::unpack(owner), &mut Cache::default(), MAX_TILE, fetch).unwrap();
    let Outcome::Present(leaf) = o else { panic!("{o:?}") };
    let storage_root = TrieAccount::decode(&mut &leaf[..]).unwrap().storage_root;
    let (status, tile) = get(&format!("/v1/s/{owner:x}/-/{storage_root:x}"), &block);
    assert_eq!(status, 200);
    assert!(check(&storage_root, &tile, MAX_TILE).unwrap().len() > 1);

    // Code and headers, checked by hash.
    assert_eq!(get(&format!("/v1/c/{:x}", keccak256(CODE)), ""), (200, CODE.to_vec()));
    assert_eq!(get(&format!("/v1/c/{:x}", keccak256([])), ""), (200, vec![]));
    let (status, header) = get(&format!("/v1/h/{:x}", hashes[2]), "");
    assert_eq!(status, 200);
    assert_eq!(keccak256(&header), hashes[2]);
    assert_eq!(Header::decode(&mut &header[..]).unwrap().number, 2);

    // 404: unknown block, missing or out-of-window hint, wrong hash.
    let wrong = keccak256("wrong");
    for (path, query) in [
        (format!("/v1/a/-/{root:x}"), format!("block={wrong:x}")),
        (format!("/v1/a/-/{root:x}"), String::new()),
        (format!("/v1/a/-/{root:x}"), "x=1".into()),
        (format!("/v1/a/-/{wrong:x}"), block.clone()),
        (format!("/v1/a/{}/{wrong:x}", hex(&p)), block.clone()),
        (format!("/v1/s/{owner:x}/-/{wrong:x}"), block.clone()),
        (format!("/v1/c/{wrong:x}"), String::new()),
        (format!("/v1/h/{wrong:x}"), String::new()),
    ] {
        assert_eq!(get(&path, &query).0, 404, "{path}?{query}");
    }

    // 400: junk.
    let upper = format!("{root:x}").to_uppercase();
    for (path, query) in [
        ("/".into(), ""),
        ("/v1/x/-/00".into(), ""),
        (format!("/v1/a/-/{upper}"), block.as_str()),
        (format!("/v1/a/-/0x{root:x}"), block.as_str()),
        (format!("/v1/a//{root:x}"), block.as_str()),
        (format!("/v1/a/g/{root:x}"), block.as_str()),
        (format!("/v1/a/{}/{root:x}", "0".repeat(65)), block.as_str()),
        (format!("/v1/a/-/{root:x}"), "block=zz"),
        (format!("/v1/s/1234/-/{root:x}"), block.as_str()),
        (format!("/v1/a/-/{root:x}/more"), block.as_str()),
        ("/v1/c/abc".into(), ""),
    ] {
        assert_eq!(get(&path, query).0, 400, "{path}?{query}");
    }
}
