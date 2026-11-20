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
Light client ──GET──▶ CDN edge ──miss──▶ origin pool (nodes + tile plugin)
     │                  (immutable cache,      (any node; untrusted;
     │                   checks tile hash)       recent-roots window)
     └── head: CDN /head/* or a beacon node or p2p gossip (verified either way)
```

The client trusts one thing: a beacon checkpoint. Everything after that is
checked by signatures (the head) or by keccak (tiles).

**Freshness.** Every block has a new state root, and its tiles have new
hashes, so new URLs. An origin serves a block's tiles as soon as its node
imports the block; the client starts its walk at the newest verified root.
Nothing is expired or invalidated, and nothing waits on a publishing
cycle.

## 2. The head (reuse csl-eth's)

- Reuse `crates/head` and the head part of `browser/light/verify.ts`:
  bootstrap → period updates → optimistic/finality update, at least 342 of
  512 signatures, ending in the execution `state_root`.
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

**A tile** is an RLP list of raw MPT nodes: the tile's root node first,
then whole levels under it. Nodes under 32 bytes stay embedded in their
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
```

- `<hash>` makes a URL trustworthy and permanent. `<owner>` and `<prefix>`
  let an origin that stores the trie by position find the nodes without a
  hash → node index. (The prototype builds tiles exactly this way, from
  csl-eth's position-keyed tables.)
- Every tile URL is `immutable`, one-year `max-age`. For 404s, see
  section 6.

## 5. The origin

- **A plugin on a node** reads the node's own trie database by position
  and builds tiles **only when they are requested**. Building every
  changed tile would be ~16 MB per block, over 100 GB a day (*measured*).
  On demand, the per-block hot set is the root tile plus at most 256
  depth-2 tiles (≤ ~2.3 MB), built once and then served by the CDN; the
  tiles below them mostly survive for minutes or more.
  - Geth (path-based storage) keeps full nodes by path plus ~128 recent
    blocks of changes in memory.
  - Reth stores branch nodes compactly by path and leaves as hashed state,
    so its plugin has to rebuild RLP nodes. More work, done once.
  - Both from memory; checking them is the first job of the node plugin.
- **Building a tile reads a little past it:** the rule reads into the next
  level until it overflows B, about 30 node reads per tile. Trivial from a
  node's database.
- **A recent-roots window** of ~300–500 blocks, longer than geth's default
  128. A database keyed by path holds only the newest node at each path, so
  a tile for a root a few blocks old can need nodes that have since been
  overwritten or deleted (a branch collapsing deletes nodes). The rule:
  - The origin keeps a **buffer of every node overwritten or deleted in
    the window, keyed by hash** (`keccak(node) → rlp`).
  - For each node the builder needs, given its path and expected hash: look
    the path up in the live database and check the hash; if it's missing or
    differs, look the hash up in the buffer.
  - Then every node reachable from any root in the window is found. Size:
    ~2.7 MB per block, ~1.4 GB for 500 blocks (*measured*). Roots older
    than the window return 404.
- **Untrusted.** Several origins, run by anyone, can sit behind one CDN.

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
  block. Rate-limit clients that keep getting 404s: an honest client only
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

- **Keep:** `crates/head`, the trie walk and node checks in `crates/trie`,
  the client's sans-IO round driver, the wasm build and Web Worker
  fetching, the head and trie parts of `verify.ts`, the measurement
  approach, the infra setup.
- **Drop for state:** `csl-run`, `pgm`, the store's layers, hints and
  owner index, the tracker's merges, rolling merge.

## 10. Build order

1. ~~Prototype origin on csl-eth's `full/` export~~ — done (csl-eth branch
   `tiles`, `crates/tiles`); the measurements below come from it.
2. **Client:** tile fetching in the trie walk, tile cache, batching,
   multiple sources.
3. **Node plugin** (geth path storage is easier; reth needs node
   rebuilding) with on-demand building and the recent-roots window.
4. **CDN:** edge function (hash cache key, checks, origin failover, 404s), shield. Measure
   real latency here.
5. **`eth_call`** with batched fetching.
6. **Later, historical state:** store **changed nodes per block** (~2.7 MB
   per block, ~19 GB a day), not tiles (about 6× more), and build tiles on
   demand for old roots exactly as for recent ones.

## Open decisions

- The recent-roots window size.
- Whether measured latency calls for the proof endpoint (section 8).
- Geth or reth for the first plugin.
- CDN terms and edge-function limits (keccak speed, retry on 404).

## Measurements

All from csl-eth's `tiles` branch, `crates/tiles` (`tiles read`, `tiles
stats`, `tiles churn`).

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
