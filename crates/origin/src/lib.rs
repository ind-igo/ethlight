//! The ethlight origin (`docs/design.md` §5): tiles built from reth's state.
//!
//! Reth stores only some branch nodes, in compact form, so [`RethSource`]
//! doesn't read its tables. It asks reth's proof code instead,
//! [`StateProofProvider::multiproof_v2`], once per call to [`Source::nodes`]
//! (a chunk of a level; any subset of references works): one target per
//! reference, its path padded with zero nibbles, so every node on the way to
//! each target comes back, decoded and keyed by path. Any reth state provider
//! implements it, including the overlay provider [`state_at`] opens for a
//! recent block, in memory or reverted. v2 with exact reverts rather than
//! v1: v1 recomputes every subtree the reverts touched on each call (~0.9 s
//! per call at 100 blocks back on mainnet); v2 reads a reverted trie the
//! provider builds once (~33 ms per block back), then answers in under 1 ms.

use alloy_primitives::{keccak256, map::{B256Map, HashMap}, B256, KECCAK256_EMPTY};
use alloy_rlp::Encodable;
use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use ethlight_tile::{build, BuildError, Ref, Source, MAX_TILE};
use reth_ethereum::{
    provider::ProviderResult,
    storage::{BytecodeReader, HeaderProvider, StateProofProvider, StateProviderBox, StateProviderFactory},
    trie::{MultiProofTargetsV2, Nibbles, ProofV2Target, TrieNodeV2},
};

/// One trie of the state at one block: the account trie (`owner` None) or
/// the storage trie of the account whose hashed address is `owner`.
pub struct RethSource<P> {
    pub state: P,
    pub owner: Option<B256>,
}

impl<P: StateProofProvider> Source for RethSource<P> {
    fn nodes(&self, level: &[Ref]) -> Vec<Option<Vec<u8>>> {
        let mut targets: Vec<_> = level.iter().map(|(p, _)| ProofV2Target::new(B256::right_padding_from(&p.pack()))).collect();
        targets.sort_unstable_by(|a, b| a.key_nibbles.cmp(&b.key_nibbles));
        let targets = match self.owner {
            None => MultiProofTargetsV2 { account_targets: targets, ..Default::default() },
            Some(owner) => MultiProofTargetsV2 { storage_targets: B256Map::from_iter([(owner, targets)]), ..Default::default() },
        };
        // shortcut: a provider error reads as missing nodes (the build fails
        // its hash check); surface it once the server needs to tell 404 from 500.
        // `true` asks for exact reverted trie nodes, which reth caches per block,
        // instead of recomputing every subtree a revert touched on each call.
        let Ok(mut proof) = self.state.multiproof_v2(targets, true) else {
            return vec![None; level.len()];
        };
        let found = match self.owner {
            None => proof.account_proofs,
            Some(owner) => proof.storage_proofs.remove(&owner).unwrap_or_default(),
        };
        let mut nodes = HashMap::<Nibbles, Vec<u8>>::default();
        for n in found {
            match n.node {
                // v2 folds an extension into the branch below it: split them back.
                TrieNodeV2::Branch(mut b) if !b.key.is_empty() => {
                    nodes.insert(n.path, alloy_rlp::encode(&b));
                    let at = n.path.join(&b.key);
                    b.key = Nibbles::default();
                    nodes.insert(at, alloy_rlp::encode(&b));
                }
                node => {
                    nodes.insert(n.path, alloy_rlp::encode(&node));
                }
            }
        }
        level.iter().map(|(p, _)| nodes.remove(p)).collect()
    }
}

/// How far behind the best block a `?block=` hint may be (§5).
pub const WINDOW: u64 = 256;

/// The state after `block` (a `?block=` hint, §4), or None (a 404) if the
/// block is unknown or more than `window` blocks behind the best block.
pub fn state_at<P: StateProviderFactory>(
    provider: &P,
    block: B256,
    window: u64,
) -> ProviderResult<Option<StateProviderBox>> {
    let Some(number) = provider.block_number(block)? else { return Ok(None) };
    if provider.best_block_number()?.saturating_sub(number) > window {
        return Ok(None);
    }
    provider.state_by_block_hash(block).map(Some)
}

/// An HTTP response from [`handle`].
#[derive(Debug)]
pub struct Response {
    pub status: u16,
    pub headers: Vec<(&'static str, &'static str)>,
    pub body: Vec<u8>,
}

impl Response {
    /// A content-addressed body: cacheable forever (§4).
    fn ok(body: Vec<u8>) -> Self {
        let headers = vec![
            ("Cache-Control", "public, max-age=31536000, immutable"),
            ("Content-Type", "application/octet-stream"),
        ];
        Self { status: 200, headers, body }
    }

    /// An error, never cached: a 404 may depend on the `?block=` hint (§6).
    pub fn error(status: u16) -> Self {
        Self { status, headers: vec![("Cache-Control", "no-store")], body: Vec::new() }
    }
}

/// Serves one GET of the URLs in §4: 200 with the body, 404 for anything
/// this node can't serve (unknown or out-of-window block, missing `block`
/// hint, a node the build can't find), 400 for malformed input.
pub fn handle<P>(provider: &P, path: &str, query: &str) -> Response
where
    P: StateProviderFactory + HeaderProvider<Header: Encodable>,
{
    match serve(provider, path, query) {
        Ok(Some(body)) => Response::ok(body),
        Ok(None) => Response::error(404),
        Err(status) => Response::error(status),
    }
}

fn serve<P>(provider: &P, path: &str, query: &str) -> Result<Option<Vec<u8>>, u16>
where
    P: StateProviderFactory + HeaderProvider<Header: Encodable>,
{
    let parts: Vec<&str> = path.strip_prefix("/v1/").ok_or(400u16)?.split('/').collect();
    match parts[..] {
        ["a", prefix, h] => tile(provider, query, None, prefix, h),
        ["s", owner, prefix, h] => tile(provider, query, Some(hash(owner)?), prefix, h),
        ["c", h] => {
            let h = hash(h)?;
            if h == KECCAK256_EMPTY {
                return Ok(Some(Vec::new()));
            }
            let code = provider.latest().and_then(|s| s.bytecode_by_hash(&h)).map_err(|_| 500u16)?;
            Ok(code.map(|c| c.original_bytes().to_vec()).filter(|c| keccak256(c) == h))
        }
        ["h", h] => {
            let h = hash(h)?;
            let header = provider.header(h).map_err(|_| 500u16)?;
            Ok(header.map(|x| alloy_rlp::encode(&x)).filter(|b| keccak256(b) == h))
        }
        _ => Err(400),
    }
}

fn tile<P: StateProviderFactory>(
    provider: &P,
    query: &str,
    owner: Option<B256>,
    prefix: &str,
    h: &str,
) -> Result<Option<Vec<u8>>, u16> {
    let (at, root) = (nibbles(prefix)?, hash(h)?);
    let block = query.split('&').find_map(|kv| kv.strip_prefix("block="));
    let Some(block) = block.map(hash).transpose()? else { return Ok(None) };
    let Some(state) = recent_state(provider, block)? else { return Ok(None) };
    let state = state.lock().unwrap_or_else(|e| e.into_inner());
    match build(&RethSource { state: &*state, owner }, at, root, MAX_TILE) {
        Ok(t) => Ok(Some(t.encode())),
        Err(BuildError::Missing(..)) => Ok(None),
        Err(BuildError::Decode(_)) => Err(500),
    }
}

type Shared = Arc<Mutex<StateProviderBox>>;

/// States used in the last [`KEEP`]: reth builds a reverted trie once per
/// provider (~33 ms per block back on mainnet: 3 s at 100, 9 s at 256), so
/// reusing it makes every tile after a block's first one cheap (<1 ms). Builds for
/// one block take turns; the CDN coalesces repeats in front of them.
static STATES: Mutex<Vec<(B256, Instant, Shared)>> = Mutex::new(Vec::new());
const KEEP: Duration = Duration::from_secs(30);
const MAX_STATES: usize = 8;

// shortcut: a kept provider holds a database read transaction while in use and
// for KEEP after; fine at this size, revisit if the window or MAX_STATES grows.
fn recent_state<P: StateProviderFactory>(provider: &P, block: B256) -> Result<Option<Shared>, u16> {
    let now = Instant::now();
    let mut states = STATES.lock().unwrap_or_else(|e| e.into_inner());
    states.retain(|(_, t, _)| now.duration_since(*t) < KEEP);
    if let Some((_, t, s)) = states.iter_mut().find(|(b, _, _)| *b == block) {
        *t = now;
        return Ok(Some(s.clone()));
    }
    // Opening is cheap: the reverted trie is built lazily, on the first proof.
    let Some(state) = state_at(provider, block, WINDOW).map_err(|_| 500u16)? else { return Ok(None) };
    let state = Arc::new(Mutex::new(state));
    if states.len() == MAX_STATES {
        states.remove(0);
    }
    states.push((block, now, state.clone()));
    Ok(Some(state))
}

/// 64 lowercase hex characters, no `0x`.
fn hash(s: &str) -> Result<B256, u16> {
    let hex = s.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'));
    if s.len() != 64 || !hex {
        return Err(400);
    }
    s.parse().map_err(|_| 400)
}

/// One lowercase hex character per nibble, `-` for the empty prefix.
fn nibbles(s: &str) -> Result<Nibbles, u16> {
    if s == "-" {
        return Ok(Nibbles::default());
    }
    if s.is_empty() || s.len() > 64 {
        return Err(400);
    }
    let n = s.bytes().map(|c| match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        _ => Err(400),
    });
    Ok(Nibbles::from_nibbles(n.collect::<Result<Vec<u8>, u16>>()?))
}
