# Nydus: current-state design

Status: design, nothing built. Successor to csl-eth's state side
(`../csl-eth`), which reads state through a learned index over sorted page
runs. Nydus replaces that with Merkle tiles named by hash.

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

## 2. The head (reuse csl-eth's)

- Reuse `crates/head` and the head part of `browser/light/verify.ts`:
  bootstrap → period updates → optimistic/finality update, at least 342 of
  512 signatures, ending in the execution `state_root`.
- Cache headers: `head/optimistic` and `head/finality` get a short
  `max-age` plus `stale-while-revalidate`. Bootstrap and period updates are
  `immutable`.
- Accept the head from any source (CDN, beacon API, gossip); it is verified
  anyway.
- Known future work: Gloas (EIP-7732) changes where `state_root` comes
  from, so the head proof path needs an update then.

## 3. Tile format and the tiling rule

**A tile** is an RLP list of raw MPT nodes: the tile's root node first,
then the rest in pre-order by path. Nodes under 32 bytes stay embedded in
their parent, as in the trie.

**The tiling rule depends only on the subtree's contents**, so every origin
produces identical bytes for the same hash, and caches and mirrors agree.
Starting rule:

```
tile(R at depth d):
  include R and every hashed descendant at depth < d + K               (stride, K = 2)
  if a boundary child's whole subtree is ≤ M nodes, include it whole   (packing, M ≈ 64)
  stop adding nodes, in canonical order, once the tile reaches B bytes (cap, B ≈ 16 KB)
```

Expected shape on mainnet (432M accounts), from averages, not measured:

| Tile | Depths | Count | Size |
|---|---|---|---|
| Account root | 0–1 | 1 per block | ~9 KB (17 branch nodes) |
| Account level 1 | 2–3 | 256 | ~9 KB |
| Account level 2 | 4–5 | 65,536 | ~9 KB |
| Account leaves | 6 to the leaves | ~16.7M | ~5.6 KB raw, ~3.5 KB compressed (~26 accounts) |
| Storage, small contract | whole trie | ~99% of contracts | 1–4 KB |
| Storage, large contract | stride 2, packing at the bottom | USDT, WETH and similar | ~9 KB per level |

- The byte cap protects against subtrees crafted to be huge.
- Identical storage tries (many copies of one proxy) share a hash, so they
  share tiles for free.
- **To measure:** K, M and B against real tile-size distributions.

## 4. URLs

```
/v1/a/<prefix>/<hash>            account tile
/v1/s/<owner>/<prefix>/<hash>    storage tile  (owner = keccak(address))
/v1/c/<code_hash>                bytecode
```

- `<hash>` makes a URL trustworthy and permanent. `<owner>` and `<prefix>`
  only let an origin that stores the trie by path find the nodes without a
  hash → node index.
- Every tile URL is `immutable`, one-year `max-age`. 404s are `no-store`,
  so a request that beats the origin to a block doesn't stay broken.
- The CDN compresses (gzip/brotli); origins don't store compressed files.

## 5. The origin

- **A plugin on a node** reads the node's own trie database by path and
  builds tiles. Nothing else is stored.
  - Geth (path-based storage) keeps full nodes by path plus ~128 recent
    blocks of changes in memory.
  - Reth stores branch nodes compactly by path and leaves as hashed state,
    so its plugin has to rebuild RLP nodes. More work, done once.
  - Both from memory; checking them is the first job of step 3 below.
- **A recent-roots window** covering the finalized head's delay plus a
  session: ~300–500 blocks. Longer than geth's default 128, so it needs a
  small buffer of overwritten nodes. Older roots return 404.
- **Untrusted.** Several origins, run by anyone, can sit behind one CDN.

## 6. The CDN edge

- Immutable cache, a shield location in front of the origins, failover
  across the origin pool (retrying another origin on a 404 may need an
  edge function).
- **Check before caching:** keccak the first node against the URL's hash,
  and confirm every other node is referenced by a node already in the
  tile. A bad origin can't fill the cache with garbage.
- Nothing is ever invalidated: a new block means new URLs.

## 7. The client

- **Walk:** `ref = state_root` → fetch the tile → index its nodes by
  keccak → walk the key's path, checking each node against its reference.
  Stop at a leaf (value) or at an empty slot or diverging extension
  (proven absence). A child not in the tile means fetching that child's
  tile. csl-eth's `crates/trie` walk already does most of this.
- **Storage:** the same walk from the account's storage root. **Code:**
  fetch by code hash, check its keccak.
- **Cache:** tiles by hash, in memory, kept across blocks (a hash-named
  tile is valid forever). Upper tiles change every block; leaf tiles
  mostly don't.
- **Batching:** walk many keys at once; fetch each round's missing tiles
  in parallel, deduplicated.
- **Sources:** several CDNs and origins, chosen at random, moving to the
  next on any failure or invalid tile.
- **`eth_call`** (what makes it usable for wallets): revm against a state
  source that records every key it touches; fetch them all in one batch;
  rerun until no new keys appear.
- **Expected cost** (estimates, to measure): account read 4 requests and
  ~32 KB cold, 2–3 warm. A storage slot adds 1 request for most contracts,
  3–4 for very large ones.

## 8. Optional: a proof endpoint (only if latency hurts)

`/v1/proof/<state_root>/<addr_hash>[/<slot_hash>]` returns the whole
root-to-leaf path in one round: `eth_getProof` as a cacheable GET
(immutable, keyed by state root). It mostly hits the origin rather than the
cache, trading origin load for latency. Build tiles first; add this only if
measurements show rounds are the problem.

## 9. What carries over from csl-eth

- **Keep:** `crates/head`, the trie walk and node checks in `crates/trie`,
  the client's sans-IO round driver, the wasm build and Web Worker
  fetching, the head and trie parts of `verify.ts`, the measurement
  approach, the infra setup.
- **Drop for state:** `csl-run`, `pgm`, the store's layers, hints and
  owner index, the tracker's merges, rolling merge. (History may still use
  runs and the index later.)

## 10. Build order

1. **Prototype origin on csl-eth's `full/` export** (one fixed mainnet
   root, block 26,422,083). The account table is in pre-order
   (csl-eth `docs/decisions.md:87`), so each account tile is a contiguous
   range. Gives real tile sizes, request counts and cache behaviour
   without a node.
2. **Client:** tile fetching in the trie walk, tile cache, batching,
   multiple sources. Measure against csl-eth's reads on the same keys
   (vitalik.eth, an absent account, a USDT slot, WETH, DAO).
3. **Node plugin** (geth path storage is easier; reth needs node
   rebuilding) with the recent-roots window, so state stays current.
4. **CDN:** edge checking, origin pool, shield, short 404 caching.
5. **`eth_call`** with batched fetching.
6. **Later, historical state.** Hash-named tiles never change, so an
   archive is "persist every tile you generate". Storing them cheaply
   (e.g. packing each block's new tiles into one file) is a problem for
   then.

## Open decisions (settle with measurements)

- Tiling parameters K, M, B, and the recent-roots window size.
- Whether round counts call for the proof endpoint (section 8).
- Geth or reth for the first plugin.
- CDN terms and edge-function limits (keccak speed, retry on 404).
