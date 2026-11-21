# Nydus: current-state design

Status: design, nothing built. Successor to csl-eth's state side
(`../csl-eth`), which reads state through a learned index over sorted page
runs. Nydus replaces that with Merkle tiles named by hash. The numbers
marked *measured* come from a prototype on csl-eth's `tiles` branch
(`crates/tiles`), run against mainnet; see "Measurements" at the end.

**The design in one line:** beacon head → state root → tiles named by
hash, served by a CDN from origins that hold the state. The client is a
hash-checking trie walk.

**Why:** verifiability is the point, not the bucket. Portal and LES died
on incentives (who stores and serves state). If serving is cheap and
cacheable enough, anyone can run it and incentives stop mattering.

## 1. The pieces

```
Light client ──GET──▶ CDN edge ──miss──▶ origin pool (reth + tile server)
     │                  (immutable cache,      (anyone's; clients trust none;
     │                   checks tile hash)       recent roots)
     └── head: CDN /head/* or a beacon node or p2p gossip (verified either way)
```

The client trusts one thing: a beacon checkpoint. Everything after that is
checked by signatures (the head) or by keccak (tiles).

**Freshness.** Every block has a new state root, and its tiles have new
hashes, so new URLs. An origin serves a block's tiles as soon as its node
imports the block; the client starts its walk at the newest verified root.
Nothing is expired or invalidated, and nothing waits on a publishing
cycle.

## 2. The head

- `crates/head`, on `helios-consensus-core`'s light-client checks:
  bootstrap → period updates → finality update, at least 342 of 512
  signatures, ending in the execution `state_root`. No optimistic tier yet.
- Cache headers: `head/optimistic` and `head/finality` get a short
  `max-age` plus `stale-while-revalidate`. Bootstrap and period updates are
  `immutable`.
- Accept the head from any source (CDN, beacon API, gossip); it is verified
  anyway.
- **Never go backwards:** reject a head whose slot is older than the last
  one the client accepted, so a stale mirror can't roll a client back
  inside a sync-committee period.
- **Refuse an old checkpoint:** reject a checkpoint older than the
  weak-subjectivity period.
- **Serve the browser client from its own domain**, not a shared one like
  `storage.googleapis.com`.
- Known future work: Gloas (EIP-7732) changes where `state_root` comes
  from, so the head proof path needs an update then.

## 3. Tile format and the tiling rule

**A tile** is an RLP list of byte strings, each one raw MPT node: the
tile's root node first, then whole levels under it. Nodes under 32 bytes stay embedded in their
parent, as in the trie.

**A level** is one hop between hashed nodes, so every origin (geth, reth or
anything else) produces byte-identical tiles:

- Level 0 is R. Level n+1 is every hashed child reference of level n's
  nodes: a branch's hashed children, an extension's hashed child.
- An extension is one hop, however many nibbles it skips.
- Embedded nodes (under 32 bytes) add nothing: a hash reference is 33
  bytes, so an embedded node never contains one.
- Within a level, nodes are in path order (parent order, then nibble).

**The rule** (one parameter, depends only on the subtree's contents, so
every origin builds identical bytes for the same hash):

```
tile(R) = R, then whole levels below R for as long as the tile stays ≤ B bytes
          (R itself is always included)
B = 16 KB
```

The hashed children just below the last level are the roots of the next
tiles.

- **B must be at least ~9.1 KB.** A full level of 16 branch nodes is about
  8.5 KB, so a tile holds two trie levels. At 8 KB tiles fall to one node
  and accounts take 5 tiles. 16 KB and 32 KB give identical account tiles
  (*measured*).
- **No packing.** Pulling small subtrees from below the last level into
  the tile was tried: it turned only 3–4% of slot reads from two storage
  tiles into one, and at larger limits it grew the depth-4 account tiles
  from 8.7 KB to 15 KB, which every account read pays (*measured*). The
  plain rule stays.
- Identical storage tries (many copies of one proxy) share a hash, so they
  share tiles: in the client's cache always, and at the CDN once its cache
  key is the hash alone (section 6). About half of contracts with storage
  share their storage root with another (*measured*: 6,878 contracts, 3,362
  distinct roots).

Resulting shape on mainnet (*measured*):

| Tile | Root depth | Count | Size |
|---|---|---|---|
| Account root | 0 | 1 per block | ~9.1 KB (17 branch nodes) |
| Account | 2 | 256 | ~9.1 KB |
| Account | 4 | 65,536 | ~8.7 KB |
| Account, bottom | 6 | ~16.8M | 4.1 KB mean, 5.1 KB p90; holds the whole subtree, ~25 accounts |
| Storage, whole trie | 0 | 99.1% of contracts | p50 62 B, p90 ~1 KB |
| Storage, large contract | 0, 2, 4, … | USDT, WETH and similar | ~9 KB per two levels |

**Compression doesn't help much:** tiles are mostly hashes, and gzip saves
about 5% on upper tiles (40% on bottom account tiles). Let the CDN
compress, but don't plan around it.

## 4. URLs

```
/v1/a/<prefix>/<hash>            account tile
/v1/s/<owner>/<prefix>/<hash>    storage tile  (owner = keccak(address))
/v1/c/<code_hash>                bytecode
/v1/h/<block_hash>               RLP header (the replay client walks parentHash)
```

- **Encoding.** Hashes are 64 lowercase hex characters, no `0x`.
  `<prefix>` is the tile root's position, one lowercase hex character per
  nibble, or `-` for the empty prefix (the trie root).
- `<hash>` makes a URL trustworthy and permanent. `<owner>` and `<prefix>`
  let an origin that stores the trie by position find the nodes without a
  hash → node index. (The prototype builds tiles exactly this way, from
  csl-eth's position-keyed tables.)
- **`?block=<block_hash>`**, the hash of the verified block the client is
  reading under, is a hint for the origin: which block's state to build
  from (section 5). Reth finds a block by hash directly. It is forwarded on
  a miss but is not part of the CDN's cache key, so tiles are still shared
  across blocks. A wrong hint can't produce a wrong tile (the build fails
  its hash check), but it can produce a 404, so 404s must never be cached
  or shared under the hash-only key (section 6).
- Every tile URL is `immutable`, one-year `max-age`. For 404s, see
  section 6.

## 5. The origin

**`reth --minimal` plus a tile server in the same process.** Reth keeps
what a recent root needs; the origin adds no store of its own.

- **What reth stores** (read from reth v2.11.0's source): branch nodes in
  a compact form by path (`AccountsTrie`, `StoragesTrie`), and accounts and
  slots by hashed key (`HashedAccounts`, `HashedStorages`). Extensions,
  leaves and bottom branches aren't stored; they are rebuilt from the
  hashed state when needed. So the origin doesn't read tables: it asks
  reth's proof code (`multiproof_v2`), which returns every node by path
  for any set of target keys; the origin re-encodes them (v2 folds an
  extension into the branch below it, so the two are split back).
- **Building a tile:** level by level, with one proof target per
  node in the level (its path padded with zeros). Every node on the way to
  a target comes back, so the level's nodes are in the result; the tile
  rule (section 3) then picks whole levels as usual. Two shortcuts keep
  the work near the tile's own size:
  - A level that can't fit even if every node were 32 bytes (the smallest
    hashed node) isn't read. Upper account tiles stop after two levels
    without touching the 256 nodes below them.
  - The rest are read 16 references at a time, stopping as soon as the
    level overflows.
- **Recent roots, no buffer.** Reth can open its state as of any block
  whose changesets it still keeps (`overlay_builder` / the overlay state
  provider): up to about 10,000 blocks under `--minimal`. The URL's
  `?block=` hint names the block. This replaces the buffer of overwritten
  nodes earlier versions of this spec planned. But reth gets there by
  reverting the state, which costs ~33 ms per block back the first time
  a block is asked for (1.6 s at 50, 3 s at 100, 9 s at 256; *measured*,
  mainnet on an M-series Mac). Reth then keeps the reverted trie, and
  every further tile at that block takes under 1 ms. The proof must ask
  for exact reverted nodes (v2 with masks): without them reth recomputes
  every subtree the revert touched on each call (~0.2 s per call at 10
  blocks back, ~0.9 s at 100 with v1). So the origin:
  - keeps each recently used block's state for 30 s;
  - serves only a short window by default (256 blocks, configurable),
    and 404s older hints at once;
  - limits how many builds run at a time (its worker pool).
- **In-process, not a second process.** Reth holds its newest ~50–80
  blocks in memory before writing them to disk, so only code inside the
  node sees the head. The tile server runs as a task in a custom reth node
  binary (reth's node builder), with an HTTP listener.
- **Lazy only.** Building every changed tile would be ~16 MB per block,
  over 100 GB a day (*measured*). On demand, the per-block hot set is the
  root tile plus at most 256 depth-2 tiles (≤ ~2.3 MB), built once and then
  served by the CDN.
- **Following the head without a beacon node.** A small driver feeds reth
  the head `crates/head` verifies: it fetches the block's
  execution payload from any beacon API, checks it against the verified
  block hash, and calls `newPayload` then `forkchoiceUpdated` on reth's
  Engine API. (`forkchoiceUpdated` alone also works, since reth then fetches
  the block from peers, but peers learn new blocks only from their own
  beacon nodes, so that lags.) Gaps over 32 blocks switch reth to its
  batch sync.
- **Where it runs.** Mainnet state under `--minimal` is ~270–300 GB on
  disk. A home machine behind Cloudflare Tunnel, or a small dedicated
  server (Hetzner AX41 class), not a cloud VM with network disks.
- **Without a node.** An origin can also follow the chain without
  executing: hold the state, fetch each block's changed nodes from snap
  peers (as csl-eth's tracker does) or apply block access lists once
  Glamsterdam ships, and check the new state root. Not the first build.
- **Never exposed directly.** The tile server listens on localhost and
  is reached only through the CDN (e.g. Cloudflare Tunnel). Its worker
  pool bounds concurrent builds but not slow or idle connections, which
  the CDN absorbs.
- **Trust.** Clients trust no origin and no CDN: every node is checked.
  A CDN operator chooses which origins to put behind their CDN, since a
  bad origin can still slow reads (section 6).

## 6. The CDN edge

- Immutable cache and a shield location in front of the origins. An edge
  function (Cloudflare Worker or similar) does the failover and checks
  below.
- **Cache key is the hash alone.** Requests keep `<owner>` and `<prefix>`
  so a miss can be forwarded to an origin that finds nodes by position,
  but the cache key is `/v1/a/<hash>` or `/v1/s/<hash>`. A tile's bytes
  depend only on its hash, so identical storage tries share one cache
  entry.
- **Check before caching:**
  - The first node's keccak equals the URL's hash.
  - Every other node is referenced by a node already in the tile.
  - **Not truncated:** a hashed trie node is at most ~532 bytes (16 × 33-
    byte hashes plus RLP overhead). Count the hashed child references of
    the tile's last level that aren't in the tile. If there are any, and
    `tile bytes + missing × 532 ≤ B`, the next level must have fit, so the
    origin cut the tile short: reject it and try another origin.
  - Code: the body's keccak equals the code hash.
- **What the checks can't catch.** The truncation check catches gross
  truncation, such as a 1-node tile, which would turn a 4-tile read into
  8 for everyone. It can't catch subtle truncation, such as a bottom tile
  missing its last level of small leaves; that costs some reads one extra
  tile for as long as the tile stays cached. The answer is operational: a
  CDN operator puts only origins they trust behind their CDN, and clients
  spread reads across several CDNs (section 7). No check can make a
  client accept a wrong answer: the client verifies every node itself.
- **404s.** On a 404, the edge tries the other origins first: one origin
  may be a second behind the head. Only if every origin returns 404 does
  the edge return one, cached for at most 2 s, so it stays shorter than a
  block. A 404 depends on the `?block=` hint, so it is cached (and merged
  with other in-flight requests) only under the full URL, never under
  the hash-only key: otherwise one request with a bad hint would block
  every honest client asking for the same tile. Rate-limit clients that keep getting 404s: an honest client only
  asks for hashes a verified parent committed to, so it rarely sees one.
- Nothing is ever invalidated: a new block means new URLs.

## 7. The client

- **Walk:** `ref = state_root` → fetch the tile → index its nodes by
  keccak → walk the key's path, checking each node against its reference.
  Stop at a leaf (value) or at an empty slot or diverging extension
  (proven absence). A node not in the cache means fetching the tile rooted
  at it. csl-eth's `crates/trie` walk does this unchanged over a cache
  keyed by hash (the prototype's client is ~40 lines on top of it).
- **Storage:** the same walk from the account's storage root. **Code:**
  fetch by code hash, check its keccak.
- **Cache:** tiles by hash, kept across blocks. The top two account tiles
  change nearly every block and the bottom two almost never, so a reread
  costs ~1.8 tiles and ~17 KB one block later, ~2.1 tiles and ~19 KB five
  minutes later, against 4 tiles and ~31 KB cold (*measured*).
- **Batching:** walk many keys at once; fetch each round's missing tiles
  in parallel, deduplicated.
- **Sources:** several CDNs and origins, chosen at random, moving to the
  next on any failure or invalid tile.
- **`eth_call`** (what makes it usable for wallets): revm against a state
  source that records every key it touches; fetch them all in one batch;
  rerun until no new keys appear.

**Cold read cost on mainnet** (*measured*; each tile is one round):

| Read | Tiles | Bytes | csl-eth (requests / rounds / bytes) |
|---|---|---|---|
| vitalik.eth account | 4 | 30 KB | 10 / 4 / 80.5 KB |
| Absent account | 4 | 31 KB | |
| USDT slot 1 | 8 | 57 KB | 39 / 7 / 280 KB |
| WETH slot 0 | 7 | 61 KB | |
| The DAO slot 0 | 7 | 46 KB | |
| CryptoPunks slot 0 | 7 | 54 KB | |

An account is always 4 tiles. A slot adds 1 tile for 99% of contracts and
3–4 for the largest.

## 8. Optional: a proof endpoint (only if latency hurts)

`/v1/proof/<state_root>/<addr_hash>[/<slot_hash>]` returns the whole
root-to-leaf path in one round: `eth_getProof` as a cacheable GET
(immutable, keyed by state root). It mostly hits the origin rather than the
cache, trading origin load for latency. The tiling rule can't cut rounds
further (two trie levels per tile is fixed by branch size), so this is the
only lever on rounds. Build tiles first; add this only if measured latency
calls for it.

## 9. What carries over from csl-eth

- **Keep as ideas, not dependencies:** the light-client head (now nydus's
  own `crates/head`), the trie walk and node checks, the client's sans-IO
  round driver, the wasm build and Web Worker fetching, the measurement
  approach, the infra setup.
- **Drop for state:** `csl-run`, `pgm`, the store's layers, hints and
  owner index, the tracker's merges, rolling merge.

## 10. Build order

1. ~~Prototype origin on csl-eth's `full/` export~~ — done (csl-eth branch
   `tiles`, `crates/tiles`); the measurements below come from it.
2. **Client:** tile fetching in the trie walk, tile cache, batching,
   multiple sources.
3. **Origin:** a custom reth node with the tile server in process
   (section 5). First a replay demo: reth synced to a block B and left
   there serves the roots just before B, so the demo plays ~100 recorded
   mainnet blocks forward in real time with no node running live. The replayed blocks are verified from one verified head newer
   than them (`crates/head`), then by `parentHash` back down
   (~820 B per header, as csl-eth's history reads do).
4. **CDN:** edge function (hash cache key, checks, origin failover, 404s), shield. Measure
   real latency here.
5. **`eth_call`** with batched fetching.
6. **Later, historical state:** store **changed nodes per block** (~2.7 MB
   per block, ~19 GB a day), not tiles (about 6× more), and build tiles on
   demand for old roots exactly as for recent ones.

## Open decisions

- Whether measured latency calls for the proof endpoint (section 8).
- CDN terms and edge-function limits (keccak speed, retry on 404).

## Measurements

Mostly from csl-eth's `tiles` branch, `crates/tiles` (`tiles read`,
`tiles stats`, `tiles churn`); the origin numbers are from this repo.

- **Origin:** `nydus-node` on a `reth --minimal` mainnet datadir at block
  26,458,237, read with `nydus-read` over localhost. Cold reads match the
  prototype's tile counts and bytes exactly (vitalik.eth 4 tiles / 30 KB,
  USDT slot 1 8 tiles / 57 KB, WETH slot 0 7 tiles / 61 KB, an absent
  address 4 tiles / 32 KB), in 4–10 ms per key at the head. Every result
  verified to the header's state root.
- **Replay demo:** `nydus-demo` over blocks 26,460,750..=26,460,850 from
  a finality update for 26,460,850 (512/512 signatures). The 101 headers
  verify by `parentHash` in 36 ms. Four keys, three of them hot (a Uniswap
  v3 pool's `slot0`, a v2 pair's reserves, a builder's balance), cost a
  warm client 12.6 tiles / 98 KB per block on average. The first block on
  a fresh origin takes ~40 s (reth computes the window's trie changesets
  once); the rest 0.01–3.6 s, under one slot.

- **Reads:** cold reads of six keys against csl-eth's `full/` export
  (all of mainnet at block 26,422,083, state root `0x6ff1…7cde`), tiles
  built from its position-keyed account and storage tables. Every result
  verified to the state root.
- **Tile shapes and packing:** every tile of a 1/4096 slice of mainnet
  (accounts whose hashed address starts `1a7`, ~104k accounts and ~6.9k
  contracts with storage, block 26,305,903). Hashing makes the slice a
  uniform sample; the giant contracts it lacks were covered by the reads.
- **Churn:** csl-eth's tracker layers (every trie node changed over 1–25
  blocks) for blocks 26,455,903 to 26,456,120, about 220 blocks on one
  afternoon. A changed tile's root is always itself changed, so tiles
  changed are counted exactly for accounts and bounded for storage
  (one per contract to one per two levels).

| Per block (19 one-block layers) | |
|---|---|
| Accounts changed | ~510, ~140 of them with storage changes |
| Trie nodes changed | ~3,100 account + ~3,900 storage, 2.7 MB |
| Account tiles changed | root: always; depth 2: 83% of 256; depth 4: 0.75% of 65,536; depth 6: 0.003% |
| Storage tiles changed | 140 to 1,900 |
| Bytes if every changed tile were built | ~16 MB |

Over ~23 blocks (~5 min), depth-2 tiles are 100% changed, depth-4 9.6%,
depth-6 0.04%, and building every changed tile would total ~164 MB.

Limits: storage tile counts are a range and their bytes an estimate;
per-block bytes reuse the slice's tile sizes; the churn sample is one
afternoon, so busier periods will be higher.
