//! `ethlight-read <base-url> <block-hash> <address[:slot]>...`
//!
//! Reads each account (and slot) cold, through tiles from `base-url`, and
//! prints what it cost: tiles (= dependent rounds), bytes and time. The
//! block hash is taken on trust here (the head is `crates/head`'s job); the
//! header is checked against it and every tile against the state root.

use alloy_primitives::{keccak256, Address, B256, U256};
use alloy_rlp::Decodable;
use alloy_trie::{Nibbles, TrieAccount};
use ethlight_tile::{read, Cache, Outcome, MAX_TILE};
use std::{io::Read as _, time::Instant};

fn prefix(p: &Nibbles) -> String {
    if p.is_empty() {
        return "-".into();
    }
    (0..p.len()).map(|i| char::from_digit(p.get_unchecked(i) as u32, 16).unwrap()).collect()
}

fn get(agent: &ureq::Agent, url: &str) -> Option<Vec<u8>> {
    let mut res = agent.get(url).call().ok()?;
    let mut body = Vec::new();
    res.body_mut().as_reader().read_to_end(&mut body).ok()?;
    Some(body)
}

/// The header's state root (its fourth field), after checking the header's hash.
fn state_root(header: &[u8], block: B256) -> B256 {
    assert_eq!(keccak256(header), block, "header does not hash to the block hash");
    let mut b = header;
    alloy_rlp::Header::decode(&mut b).unwrap();
    B256::decode(&mut b).unwrap();
    B256::decode(&mut b).unwrap();
    Address::decode(&mut b).unwrap();
    B256::decode(&mut b).unwrap()
}

#[derive(Default)]
struct Cost {
    tiles: usize,
    bytes: usize,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, base, block, keys @ ..] = &args[..] else {
        eprintln!("usage: ethlight-read <base-url> <block-hash> <address[:slot]>...");
        std::process::exit(2);
    };
    let base = base.trim_end_matches('/');
    let block: B256 = block.parse().expect("block hash");
    let agent: ureq::Agent = ureq::Agent::config_builder().http_status_as_error(true).build().into();
    let header = get(&agent, &format!("{base}/v1/h/{block:x}")).expect("header");
    let root = state_root(&header, block);
    println!("block {block}  state_root {root}");

    for key in keys {
        let (addr, slot) = key.split_once(':').map_or((key.as_str(), None), |(a, s)| (a, Some(s)));
        let addr: Address = addr.parse().expect("address");
        let owner = keccak256(addr);
        let mut cache = Cache::default();
        let mut cost = Cost::default();
        let t = Instant::now();
        let mut fetch = |url: String| {
            let body = get(&agent, &url);
            cost.tiles += 1;
            cost.bytes += body.as_ref().map_or(0, Vec::len);
            body
        };
        let acct = read(root, &Nibbles::unpack(owner), &mut cache, MAX_TILE, |p, h| {
            fetch(format!("{base}/v1/a/{}/{h:x}?block={block:x}", prefix(p)))
        });
        let line = match (acct, slot) {
            (Ok(Outcome::Present(v)), None) => {
                let a = TrieAccount::decode(&mut &v[..]).expect("account");
                format!("nonce {} balance {} wei", a.nonce, a.balance)
            }
            (Ok(Outcome::Present(v)), Some(slot)) => {
                let a = TrieAccount::decode(&mut &v[..]).expect("account");
                let slot: U256 = slot.parse().expect("slot");
                let k = keccak256(B256::from(slot));
                match read(a.storage_root, &Nibbles::unpack(k), &mut cache, MAX_TILE, |p, h| {
                    fetch(format!("{base}/v1/s/{owner:x}/{}/{h:x}?block={block:x}", prefix(p)))
                }) {
                    Ok(Outcome::Present(v)) => format!("slot {slot} = {:#x}", U256::decode(&mut &v[..]).expect("slot value")),
                    Ok(o) => format!("slot {slot}: {o:?}"),
                    Err(e) => format!("slot {slot}: error {e:?}"),
                }
            }
            (Ok(o), _) => format!("{o:?}"),
            (Err(e), _) => format!("error {e:?}"),
        };
        println!(
            "{key:<52} tiles {:>2}  {:>6} B  {:>6.0} ms  {line}",
            cost.tiles,
            cost.bytes,
            t.elapsed().as_secs_f64() * 1e3
        );
    }
}
