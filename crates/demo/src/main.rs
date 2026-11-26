//! `ethlight-demo record <beacon-url> <head-dir>`
//! `ethlight-demo <base-url> <head-dir> <checkpoint> [--back N] [--slot SECS] <address[:slot]>...`
//! `ethlight-demo capture <out-dir> <base-url> <head-dir> <checkpoint> [--back N] <keys-file>...`
//!
//! The replay demo (design §10 step 3). An origin frozen at block F serves
//! the roots just before F, so recorded mainnet blocks can be played forward
//! in real time with no node following the chain:
//!
//! 1. Verify F from light-client files in `head-dir` (`record` writes them
//!    and prints the checkpoint, the trust input).
//! 2. Walk `parentHash` down `--back` blocks (default 100) through
//!    `/v1/h/`, each header checked against the hash its child named.
//! 3. Release one block per `--slot` seconds (default 12), oldest first,
//!    and read every key at that block's state root through tiles. The tile
//!    cache carries across blocks, as a client's would, so each line shows
//!    what a reread costs one block later.
//!
//! `capture` walks the same blocks and saves every response a reader of
//! the listed keys could ask for (headers and tiles, byte for byte, at
//! their URL paths without the query) plus `blocks.json` and the head
//! files: a recording of the origin, to serve from a bucket. `reads/<n>.json`
//! holds each key's cold-read request sequence at block n. A cold read of
//! each key at each block covers warm readers too: a warm read asks for a
//! subset of the same tiles, since a changed node's ancestors all change.

use alloy_primitives::{keccak256, Address, B256, U256};
use alloy_rlp::Decodable;
use alloy_trie::{Nibbles, TrieAccount};
use ethlight_tile::{read, Cache, Outcome, MAX_TILE};
use std::{
    collections::HashMap,
    io::Read as _,
    path::Path,
    time::{Duration, Instant},
};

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

struct Block {
    number: u64,
    hash: B256,
    parent: B256,
    state_root: B256,
    timestamp: u64,
}

/// The fields a replay needs, after checking the header hashes to `hash`.
fn block(header: &[u8], hash: B256) -> Result<Block, String> {
    if keccak256(header) != hash {
        return Err(format!("header for {hash} does not hash to it"));
    }
    let bad = |e: alloy_rlp::Error| format!("header {hash}: {e}");
    let mut b = header;
    let list = alloy_rlp::Header::decode(&mut b).map_err(bad)?;
    let mut rest = &b[..list.payload_length];
    let mut f = Vec::new();
    while !rest.is_empty() {
        let h = alloy_rlp::Header::decode(&mut rest).map_err(bad)?;
        f.push(&rest[..h.payload_length]);
        rest = &rest[h.payload_length..];
    }
    let int = |v: &[u8]| v.iter().fold(0u64, |a, &x| a << 8 | x as u64);
    if f.len() < 12 || f[0].len() != 32 || f[3].len() != 32 {
        return Err(format!("header {hash}: not a block header"));
    }
    Ok(Block {
        number: int(f[8]),
        hash,
        parent: B256::from_slice(f[0]),
        state_root: B256::from_slice(f[3]),
        timestamp: int(f[11]),
    })
}

fn hms(t: u64) -> String {
    format!("{:02}:{:02}:{:02}", t / 3600 % 24, t / 60 % 60, t % 60)
}

#[derive(Default)]
struct Cost {
    tiles: usize,
    bytes: usize,
}

/// One key at one block: its value as text, read through `cache`.
/// `get` takes a URL path with its query, e.g. `/v1/a/-/<hash>?block=<hash>`.
fn read_key(get: &mut dyn FnMut(&str) -> Option<Vec<u8>>, b: &Block, key: &str, cache: &mut Cache, cost: &mut Cost) -> String {
    let (addr, slot) = key.split_once(':').map_or((key, None), |(a, s)| (a, Some(s)));
    let addr: Address = addr.parse().expect("address");
    let owner = keccak256(addr);
    let block = b.hash;
    let mut fetch = |url: String| {
        let body = get(&url);
        cost.tiles += 1;
        cost.bytes += body.as_ref().map_or(0, Vec::len);
        body
    };
    let acct = read(b.state_root, &Nibbles::unpack(owner), cache, MAX_TILE, |p, h| {
        fetch(format!("/v1/a/{}/{h:x}?block={block:x}", prefix(p)))
    });
    match (acct, slot) {
        (Ok(Outcome::Present(v)), None) => {
            let a = TrieAccount::decode(&mut &v[..]).expect("account");
            format!("nonce {} balance {} wei", a.nonce, a.balance)
        }
        (Ok(Outcome::Present(v)), Some(slot)) => {
            let a = TrieAccount::decode(&mut &v[..]).expect("account");
            let slot: U256 = slot.parse().expect("slot");
            let k = keccak256(B256::from(slot));
            match read(a.storage_root, &Nibbles::unpack(k), cache, MAX_TILE, |p, h| {
                fetch(format!("/v1/s/{owner:x}/{}/{h:x}?block={block:x}", prefix(p)))
            }) {
                Ok(Outcome::Present(v)) => format!("{:#x}", U256::decode(&mut &v[..]).expect("slot value")),
                Ok(Outcome::Absent) => "0 (absent)".into(),
                Ok(o) => format!("{o:?}"),
                Err(e) => format!("error {e:?}"),
            }
        }
        (Ok(Outcome::Absent), _) => "absent".into(),
        (Ok(o), _) => format!("{o:?}"),
        (Err(e), _) => format!("error {e:?}"),
    }
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if let [cmd, beacon, dir] = &args[..]
        && cmd == "record"
    {
        let checkpoint = ethlight_head::record(beacon, Path::new(dir)).unwrap_or_else(|e| panic!("record: {e}"));
        let head = ethlight_head::verify(Path::new(dir), checkpoint).unwrap_or_else(|e| panic!("head: {e}"));
        println!("recorded block {} {}\ncheckpoint {checkpoint}", head.number, head.hash);
        return;
    }
    let capture = (args.first().map(String::as_str) == Some("capture")).then(|| {
        args.remove(0);
        args.remove(0)
    });
    let mut flag = |name: &str, default: f64| -> f64 {
        match args.iter().position(|a| a == name) {
            Some(i) => {
                let v = args.remove(i + 1).parse().unwrap_or_else(|_| panic!("{name} takes a number"));
                args.remove(i);
                v
            }
            None => default,
        }
    };
    let back = flag("--back", 100.0) as u64;
    let slot = Duration::from_secs_f64(flag("--slot", 12.0));
    let [base, head_dir, checkpoint, keys @ ..] = &args[..] else {
        eprintln!("usage: ethlight-demo record <beacon-url> <head-dir>\n       ethlight-demo capture <out-dir> <base-url> <head-dir> <checkpoint> [--back N] <keys-file>...\n       ethlight-demo <base-url> <head-dir> <checkpoint> [--back N] [--slot SECS] <address[:slot]>...");
        std::process::exit(2);
    };
    let base = base.trim_end_matches('/');
    let checkpoint: B256 = checkpoint.parse().expect("checkpoint");

    // 1. The head.
    let head = ethlight_head::verify(Path::new(head_dir), checkpoint).unwrap_or_else(|e| panic!("head: {e}"));
    println!(
        "head  block {}  {}  finalized, {}/512 signatures, signed {} UTC",
        head.number, head.hash, head.participants, hms(head.signed_at)
    );

    // 2. Down by parentHash.
    let agent: ureq::Agent = ureq::Agent::config_builder().http_status_as_error(true).build().into();
    let mut blocks = Vec::new();
    let mut headers = Vec::new();
    let mut hash = head.hash;
    let t = Instant::now();
    for _ in 0..=back {
        let header = get(&agent, &format!("{base}/v1/h/{hash:x}")).unwrap_or_else(|| panic!("no header {hash}"));
        let b = block(&header, hash).unwrap_or_else(|e| panic!("{e}"));
        hash = b.parent;
        blocks.push(b);
        headers.push(header);
    }
    assert_eq!(blocks[0].state_root, head.state_root, "the head header's state root differs from the verified one");
    assert_eq!(blocks[0].number, head.number);
    blocks.reverse();
    println!(
        "walk  {} headers by parentHash in {:.0} ms: blocks {}..={} verified\n",
        blocks.len(),
        t.elapsed().as_secs_f64() * 1e3,
        blocks[0].number,
        head.number
    );

    if let Some(out) = capture {
        return capture_all(Path::new(&out), &agent, base, Path::new(head_dir), checkpoint, &blocks, &headers, keys);
    }

    // 3. Replay.
    let mut cache = Cache::default();
    let mut last: HashMap<&str, String> = HashMap::new();
    // The clock starts once the first block is shown: a fresh origin spends
    // ~40 s on it (reth computes the whole window's trie changesets once).
    let mut start = Instant::now();
    for (i, b) in blocks.iter().enumerate() {
        if let Some(wait) = (start + slot * i as u32).checked_duration_since(Instant::now()) {
            std::thread::sleep(wait);
        }
        println!("block {}  {}  {} UTC  state root {}", b.number, b.hash, hms(b.timestamp), b.state_root);
        let mut total = Cost::default();
        let t = Instant::now();
        for key in keys {
            let mut cost = Cost::default();
            let v = read_key(&mut |path| get(&agent, &format!("{base}{path}")), b, key, &mut cache, &mut cost);
            let mark = match last.insert(key, v.clone()) {
                Some(old) if old != v => "  ← changed",
                _ => "",
            };
            println!("  {key:<50} {:>2} tiles {:>6} B  {v}{mark}", cost.tiles, cost.bytes);
            total.tiles += cost.tiles;
            total.bytes += cost.bytes;
        }
        println!(
            "  fetched {} tiles, {:.1} KB in {:.0} ms; cache {} nodes\n",
            total.tiles,
            total.bytes as f64 / 1e3,
            t.elapsed().as_secs_f64() * 1e3,
            cache.len()
        );
        if i == 0 {
            start = Instant::now();
        }
    }
}

/// Save every response a reader of the keys in `key_files` could ask for.
#[allow(clippy::too_many_arguments)]
fn capture_all(
    out: &Path,
    agent: &ureq::Agent,
    base: &str,
    head_dir: &Path,
    checkpoint: B256,
    blocks: &[Block],
    headers: &[Vec<u8>],
    key_files: &[String],
) {
    let save = |rel: &str, body: &[u8]| {
        let p = out.join(rel.trim_start_matches('/'));
        std::fs::create_dir_all(p.parent().unwrap()).expect("out dir");
        std::fs::write(&p, body).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    };
    for f in ["bootstrap.json", "updates.json", "finality.json"] {
        save(&format!("head/{f}"), &std::fs::read(head_dir.join(f)).expect("head file"));
    }
    let keys: Vec<String> = key_files
        .iter()
        .flat_map(|f| std::fs::read_to_string(f).unwrap_or_else(|e| panic!("{f}: {e}")).lines().map(str::to_owned).collect::<Vec<_>>())
        .filter(|l| !l.trim().is_empty())
        .collect();
    let (mut fetched, mut bytes) = (0usize, 0usize);
    for (b, header) in blocks.iter().zip(headers.iter().rev()) {
        save(&format!("/v1/h/{:x}", b.hash), header);
        let t = Instant::now();
        let before = fetched;
        let mut reads = Vec::new();
        for key in &keys {
            let mut paths = Vec::new();
            let mut fetch = |path: &str| {
                paths.push(format!("\"{path}\""));
                let rel = path.split('?').next().unwrap();
                if let Ok(v) = std::fs::read(out.join(rel.trim_start_matches('/'))) {
                    return Some(v);
                }
                let v = get(agent, &format!("{base}{path}"))?;
                save(rel, &v);
                fetched += 1;
                bytes += v.len();
                Some(v)
            };
            let v = read_key(&mut fetch, b, key, &mut Cache::default(), &mut Cost::default());
            assert!(!v.starts_with("error") && !v.starts_with("Missing"), "{key} at block {}: {v}", b.number);
            reads.push(format!("\"{key}\":[{}]", paths.join(",")));
        }
        // The request sequence of a cold read of each key, for a load test to replay.
        save(&format!("reads/{}.json", b.number), format!("{{{}}}", reads.join(",")).as_bytes());
        println!(
            "block {}  {} new tiles in {:.1} s; {} tiles, {:.1} MB so far",
            b.number,
            fetched - before,
            t.elapsed().as_secs_f64(),
            fetched,
            bytes as f64 / 1e6
        );
    }
    let list: Vec<String> = blocks
        .iter()
        .map(|b| {
            format!(
                r#"{{"number":{},"hash":"{}","parent":"{}","stateRoot":"{}","timestamp":{}}}"#,
                b.number, b.hash, b.parent, b.state_root, b.timestamp
            )
        })
        .collect();
    save("blocks.json", format!(r#"{{"checkpoint":"{checkpoint}","blocks":[{}]}}"#, list.join(",")).as_bytes());
    println!("captured {} keys over {} blocks: {fetched} tiles, {:.1} MB", keys.len(), blocks.len(), bytes as f64 / 1e6);
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_primitives::Bytes;

    #[test]
    fn parses_a_header_and_rejects_a_wrong_hash() {
        let mut f: Vec<Bytes> = (0..17).map(|i| Bytes::from(vec![i as u8; 4])).collect();
        f[0] = Bytes::from(vec![0xaa; 32]);
        f[3] = Bytes::from(vec![0xbb; 32]);
        f[8] = Bytes::from(26_460_850u64.to_be_bytes()[4..].to_vec());
        f[11] = Bytes::from(1_795_232_471u64.to_be_bytes()[4..].to_vec());
        let header = alloy_rlp::encode(&f);
        let b = block(&header, keccak256(&header)).unwrap();
        assert_eq!((b.number, b.timestamp), (26_460_850, 1_795_232_471));
        assert_eq!((b.parent, b.state_root), (B256::repeat_byte(0xaa), B256::repeat_byte(0xbb)));
        assert!(block(&header, B256::ZERO).is_err());
    }
}
