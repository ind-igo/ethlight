# ethlight: Implementation Spec

Status: implementation specification for Part I of [origin.md](origin.md) (execution-free live-state origin backed by a small cloud VPS + S3-compatible bucket).

Target deployment: one Rust binary (`ethlight`) running on a small cloud VPS (4–8 GiB RAM, **~30 GiB local NVMe** default, configurable down to **~12 GiB**), backed by any S3-compatible bucket (Cloudflare R2, Hetzner Object Storage, or GCS for testing), serving tiles over HTTPS behind a $0/req CDN (Cloudflare plain CDN or BunnyCDN).

---

## 1. Design Summary & Measured Sizing

Every Ethereum block's EIP-7928 Block-Level Access List (BAL) carries exact post-execution values for every state mutation, but recomputing `state_root` and building Merkle tiles requires reading the **existing** Merkle subtree around each changed key.

A 10,851-block (36.2 h) mainnet changeset trace (`crates/origin/examples/trace.rs` over blocks `26,450,000..=26,460,850`) showed why naive LRU caching fails and how to solve it:

- **70% of cache misses are storage** (`218/blk`), only **30% are accounts** (`93/blk`).
- **42% of storage misses are brand-new slots (`0 → nonzero`)**, scattered uniformly across a contract's trie by `keccak(slot)`—so an LRU cache can never hit them.
- **Storage misses are extremely concentrated:** 10 contracts generate 61% of misses, and XEN (`0x06450dee...`, 203M slots) + USDT (`0xdac17f95...`, 33M slots) caused every 2,300–2,987 miss spike block.
- **Account LRU hits its knee early:** `4 GiB` of account LRU already reaches **75.3% hit rate (`88.7 misses/blk`, ~$3.30/mo on R2)**, identical to `8 GiB` and `∞` over 36 h. Pinning all 433M accounts (~40 GiB zstd) saves only ~$3.30/mo—bad NVMe density.

### Measured Pareto Frontier (Mainnet, 36.2 h trace, zstd ~0.6×)

Ranking contracts by **miss density (`misses / byte`)** rather than raw misses gives two clean operating profiles:

| Profile | Local NVMe breakdown | Bucket misses / blk | Monthly GETs | R2 GET $/mo | Spike blocks |
| --- | --- | ---: | ---: | ---: | --- |
| **Compact (`~12 GiB`)** | `6 GiB` Pareto contract pins (UniV4, USDC, USDT, ~14.7k smaller contracts) + `4 GiB` acct LRU + `2 GiB` cold-storage LRU | `~186` *(69 from XEN)* | 40.2M | $10.87 | XEN bursts (paced) |
| **Default (`~30 GiB`)** | **`24 GiB` Pareto contract pins** (+ XEN; 93.9% of storage misses eliminated) + **`4 GiB` acct LRU** + `2 GiB` scratch/cold LRU | **`~102`** (`89` acct + `13` stor) | **22.0M** | **$4.33** | **Eliminated** |

- **Finalized-epoch write volume (64-block epoch, ~12.8 min):** mean `39,811` mutated subtrees / `153.6 MiB` raw (`~92 MiB` zstd) → **`0.49 TiB/mo` raw (`~0.30 TiB/mo` zstd)** across **`3,375 PUTs/mo`** ($0 on R2).
- **Target RAM budget (`~2.2–3.0 GiB` total):**
  - Upper account trie and upper storage tries: on NVMe (sorted node tables rewritten at each checkpoint); RAM holds only the nodes changed since the last checkpoint
  - Pointer index (account, storage, immutable): on NVMe (sorted tables rewritten at each checkpoint); RAM holds only the pointers changed since the last checkpoint
  - Unfinalized layers + 256-block recent-window retention: `~800 MiB–1.2 GiB`

---

## 2. Workspace Layout & Trait Changes

```text
crates/
  tile/     existing — update Source::nodes to return Result<..., SourceError>
  head/     existing — upgrade to Gloas (EIP-7732) + Sepolia/Mainnet + optimistic/finalized
  bal/      NEW — core BAL origin library:
              codec.rs      packed subtree serialization (zstd) + PackPtr
              trie_upd.rs   EIP-7928 BAL -> MPT updater (exact protocol rules)
              packs.rs      S3 direct-offset pack store, manifest, checkpoint, GC
              nvme.rs       Tier 1 local store: Pareto contract pinner + byte-bounded LRU
              state.rs      finalized/unfinalized split, 256-block retention, ArcSwap<ReadView>
              ingest.rs     head follower + multi-source BAL intake + parallel prefetch
              http.rs       HTTP/HTTPS tile, head, BAL, and health server
              bootstrap.rs  reth snapshot exporter -> S3 packs + full-rehash verifier
  bal-bin/  NEW (or bin inside crates/node) — `ethlight` CLI (`run`, `export`, `verify`)
```

### Required Breaking Change in `crates/tile`

In [crates/tile/src/lib.rs](file:///Users/indigo/projects/fafo/ethlight/crates/tile/src/lib.rs#L50-L62), distinguish missing nodes from storage/network failures so transient S3 timeouts return `503` instead of `404`:

```rust
#[derive(Debug)]
pub enum SourceError {
    Backend(String),
}

pub trait Source {
    fn nodes(&self, level: &[Ref]) -> Result<Vec<Option<Vec<u8>>>, SourceError>;
}

#[derive(Debug)]
pub enum BuildError {
    Missing(Nibbles, B256),
    Decode(alloy_rlp::Error),
    Backend(String),
}
```

Update `RethSource` in `crates/origin` to propagate provider errors as `SourceError::Backend`.

---

## 3. Head Verifier & BAL Intake (`crates/head` + `ingest.rs`)

### 3.1 Gloas (EIP-7732) & Multi-Network `crates/head`

Replace the mainnet-only pre-Gloas assumptions in [crates/head/src/lib.rs](file:///Users/indigo/projects/fafo/ethlight/crates/head/src/lib.rs):

- **Chain config:** Support `Mainnet` and `Sepolia` (genesis time, genesis validators root, fork epochs/versions including active Gloas epoch on Sepolia).
- **Clock & weak subjectivity:** Pass real wall-clock `now_unix: u64` (keeping an explicit offline/recording mode for tests). Reject checkpoints older than the weak-subjectivity period and reject headers with `slot > current_slot + 1`.
- **Quorum rule:** Enforce fixed **`participants >= 342` of `512`** (`participants * 3 >= 512 * 2`) for **both** finalized updates and optimistic updates.
- **Monotonicity:** Track `(beacon_slot, selected_el_hash, finalized_el_hash)` separately. Never accept a finalized slot older than the last accepted finalized slot.
- **Gloas EL hash semantics:**
  - Under Gloas, the light-client header authenticates the settled execution block via **`parent_block_hash`** (not the current slot's bid `block_hash`, which may be withheld/`EMPTY`).
  - Skipped slots and `EMPTY` payloads can repeat an `el_hash`; advancing beacon slots can reorg the selected `el_hash` while `beacon_slot` strictly increases.
- **Header resolution (verified by hash):**
  - Fetch the canonical RLP execution header for `el_hash` (from a peer origin `/v1/h/<el_hash>`, `eth/71`, or reconstructed from the carrying beacon block's Gloas `ExecutionPayload` envelope).
  - Verify `keccak256(rlp_header) == el_hash`, then extract `number`, `parent_hash`, `state_root`, and `block_access_list_hash`.

### 3.2 Multi-Source BAL Intake

Fetch the raw RLP BAL for each new verified header from sources in priority order, checking **`keccak256(raw_bal) == header.block_access_list_hash`** before accepting:

1. Configured peer origin(s) via `GET /v1/bal/<bal_hash>` (immutable, hash-verified).
2. Beacon API Gloas execution payload envelope endpoint (keyed by the carrying beacon block).
3. Optional `eth/71` (`GetBlockAccessLists` `0x12`) peers (not required for v1).

If a block arrives whose `parent_hash` is not our current tip:
- Walk backward by `parent_hash` via `/v1/h/<hash>` until hitting a known ancestor in our unfinalized layers (or `finalized_hash`).
- Drop orphaned unfinalized RAM layers and replay BALs forward along the new canonical branch.
- If the common ancestor is behind `finalized_hash` or a BAL gap exceeds source retention, halt and alert for rebootstrap.

---

## 4. State Representation & Packed Subtrees

### 4.1 What Lives Where

| Data | Location | Key | Notes |
| --- | --- | --- | --- |
| Account trie depth 0–5 | **NVMe node table** (`~600 MiB`) + RAM overlay of nodes changed since the last checkpoint; checkpointed to S3 | `(Nibbles)` | One local read per node; 0 S3 reads |
| Account bottom subtrees (depth ≥ 6) | **S3 packs** + **Local NVMe LRU (`4 GiB`)** | `u32` (`0..16_777_216`, first 6 nibbles of `owner`) | ~4.1 KB raw / ~2.5 KB zstd each |
| Large-contract upper storage trie (`depth < pack_depth`) | **NVMe node table** (`~370 MiB`) + RAM overlay of nodes changed since the last checkpoint; checkpointed to S3 | `(owner: B256, Nibbles)` | Only contracts with `pack_depth >= 1` |
| Contract bottom storage subtrees | **S3 packs** + **Local NVMe Pareto pins (`6–24 GiB`)** + **cold LRU (`2 GiB`)** | `(owner: B256, prefix: u32)` | Adaptive `pack_depth ∈ {0, 2, 4, 6}` |
| Bytecode, headers, BALs | **S3 write-once packs** (never GC'd) | `B256` hash | Immutable; cached in RAM for recent 256 blocks |

### 4.2 Packed Subtree Blob Format

Each packed bottom subtree is stored as a zstd-compressed blob (level 3):

```text
SubtreeBlob (before zstd):
  version:   u8      (1)
  root_hash: [u8; 32]
  nodes:     RLP list of raw MPT nodes in level/path order (exact ethlight tile order)
```

- Because a depth-6 account subtree or bottom storage subtree holds the complete subtree down to its leaves, it is **both**:
  1. The exact input needed to apply a BAL mutation to any leaf inside that subtree without external sibling reads, **and**
  2. Immediately servable as an `ethlight` bottom tile (after verifying it fits `≤ 16 KB`, or slicing levels via `ethlight_tile::build` if a rare subtree exceeds `16 KB`).

### 4.3 Per-Contract Adaptive Storage Pack Depth

Each contract with non-empty storage has a recorded `pack_depth ∈ {0, 1, 2, 3, 4, 5}` in durable `ContractMeta` (`~28.9M` mainnet contracts with storage), targeting `≤ 512` leaves per bottom subtree bucket:

| `pack_depth` | Bucket count | Max slot count (`512/bkt`) | Typical bottom blob (zstd) |
| ---: | ---: | ---: | --- |
| `0` | `1` (whole trie) | `≤ 512` | `0.1 – 18 KiB` |
| `1` | `16` (1 nibble) | `513 – 8,192` | `1 – 18 KiB` |
| `2` | `256` (1 byte) | `8,193 – 131,072` | `1 – 18 KiB` |
| `3` | `4,096` (3 nibbles) | `131,073 – 2,097,152` | `1 – 18 KiB` |
| `4` | `65,536` (2 bytes) | `2,097,153 – 33,554,432` | `1 – 18 KiB` |
| `5` | `1,048,576` (5 nibbles) | `> 33,554,432` (XEN ~193 slots/bkt) | `~7 KiB` |

*(Measured across 28.9M mainnet contracts / 1.58B slots: allowing every nibble depth `0..=5` at `512` slots/bucket reduces total mainnet storage RAM from **27.3 GiB** under even-only `{0,2,4,6}` at `150`/bucket down to **~2.71 GiB** — `425 MiB` upper storage + `2.29 GiB` storage pointers — fitting cleanly inside a 7.6 GiB VPS. When a contract grows past its depth threshold during a finalized epoch flush, a single generic `resplit(owner, old_depth → new_depth)` tombstones old-depth blobs and replaces them with `new_depth` blobs + upper nodes; shrinking/merging is omitted for simplicity.)*

---

## 5. Two-Tier Storage Engine

### 5.1 Tier 2: Direct-Offset S3 Pack Store (Durable Finalized State)

Replaces general-purpose LSMs (SlateDB) with a minimal, zero-amplification append-only pack store (~800–1,200 LOC):

#### Pointer Index in RAM

```rust
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackPtr {
    pub pack_id: u32, // immutable object `packs/<pack_id:08x>.pack`
    pub offset: u32,  // byte offset inside pack (up to 4 GiB/pack)
    pub len: u32,     // compressed byte length
}
// 12 bytes per pointer; PackPtr::EMPTY has pack_id == 0.
```

- **Account table:** Flat array `Box<[PackPtr; 16_777_216]>` = **`201 MiB`**, O(1) direct indexing, zero hashing, zero collisions.
- **Storage table:** `HashMap<(B256, u32), PackPtr>` (or compact open-addressed table keyed by `u128` truncated hash of `(owner, prefix)` + full key in pack footer) = **`~250–350 MiB`** for ~20–30M active storage subtrees.
- **Immutable blob table (`c/`, `h/`, `b/`):** `HashMap<B256, PackPtr>` (or dedicated S3 key `/immutable/c/<hash>` for bytecode since bytecode is fetched rarely—only on CDN miss—saving RAM; storing `3M` code hashes as a `HashMap<B256, PackPtr>` is only `~130 MiB` and avoids millions of individual S3 PUTs during bootstrap).

#### Pack File Wire Format (`packs/<pack_id:08x>.pack`)

```text
[Header: 16 B]
  magic:       [u8; 4] = b"ELPK"
  version:     u16     = 1
  kind:        u16     (0 = mutable subtrees, 1 = immutable blobs)
  epoch_block: u64     (finalized block number)

[Entries: concatenated zstd-compressed blobs]
  ...

[Footer: variable, zstd-compressed]
  entry_count: u32
  entries:     Vec<(SubtreeKey, offset: u32, len: u32)>

[Trailer: 40 B]
  footer_offset: u64
  footer_len:    u32
  reserved:      u32
  blake3_footer: [u8; 24] (or full 32 B blake3 of footer; trailer = 48 B)
```

Every pack file is **self-describing** via its footer and **immutable once uploaded**.

#### Finalized-Epoch Commit Protocol (Every 64 Finalized Blocks)

1. Coalesce all mutated bottom subtrees across finalized blocks `F+1..=F+64` into one in-memory pack buffer (~90–150 MiB zstd).
2. `PUT packs/<next_pack_id:08x>.pack` (1 Class A PUT; verify 200 OK).
3. Update live-byte accounting for any superseded `PackPtr`s.
4. Every `K` epochs (e.g. every 24 epochs ≈ 5 hours), write a zstd-compressed pointer-index + upper-trie checkpoint to `checkpoints/<seq:08x>.ckpt` (~350–450 MiB).
5. Write `manifests/<seq:08x>.json` containing:
   - `finalized_number`, `finalized_hash`, `finalized_state_root`
   - `latest_checkpoint_seq`
   - `active_packs: Vec<PackMeta { pack_id, total_bytes, live_bytes, kind }>`
   - `packs_since_checkpoint: Vec<u32>`
6. Atomically advance `manifest.json` (single-writer fenced via S3 conditional `If-Match` on previous ETag; on ETag mismatch, halt immediately to prevent split-brain).

#### Generational Garbage Collection (Mutable Packs Only)

- Track `live_bytes` per `pack_id` in RAM.
- Trigger GC on any mutable pack whose `live_bytes / total_bytes < 0.50` (and size > 16 MiB).
- Stream the pack in one sequential `GET`, retain only entries whose current RAM `PackPtr` still points into that `pack_id`, append them into the next epoch's pack, commit the new manifest, and `DELETE` the dead pack one epoch later.
- Cold packs stay near 95–100% live density and are **never rewritten**.

#### Cold-Miss Fetch Path & Pacing

- Any finalized subtree miss resolves `PackPtr` in RAM → issues **strictly 1.0 HTTP Range `GET`** (`Range: bytes=offset..offset+len-1`) to `packs/<pack_id:08x>.pack`.
- Enforce bounded concurrency (`max_in_flight = 64`) and an optional configurable token-bucket rate limit (`--s3-max-rps`, e.g. `400` for Hetzner Object Storage's 750 req/s ceiling; `0`/unlimited for R2/GCS).
- On S3 timeout/5xx (after bounded retries), return `SourceError::Backend` → HTTP `503`.

---

### 5.2 Tier 1: Local NVMe (`nvme.rs`)

Local NVMe is **strictly a rebuildable accelerator**—if the VPS disk is wiped, `ethlight` recovers 100% of state from S3.

Two cleanly separated local stores (total configurable via `--nvme-budget-gib`, default **`30 GiB`**):

1. **Pareto-Pinned Hot Contracts (default `24 GiB`, compact `6 GiB`):**
   - Stores complete zstd-compressed bottom subtrees for pinned contracts in a local append-only / MDBX-or-flat file store (`nvme/pinned.db`), keyed by `(owner, prefix)`.
   - **Auto-promotion / demotion policy:**
     - Maintain a lightweight decaying miss counter (EWMA over ~6 hours) per contract `owner` whenever a storage subtree misses local NVMe.
     - Score each contract by **density**: `score(owner) = ewma_misses(owner) / max(contract_zstd_bytes(owner), 4096)`.
     - Every finalized epoch, if an unpinned contract's `score` exceeds the lowest-scoring pinned contract by `≥ 1.5×` (or if free pin budget exists and `ewma_misses ≥ threshold`), enqueue a background promotion job:
       - Fetch all of that contract's subtrees from S3 (using paced concurrency) and write them into `nvme/pinned.db`, then flip `contract.pinned = true`.
       - If pin budget is exceeded, demote the lowest-scoring pinned contract(s) (`contract.pinned = false`, delete local entries)—safe immediately because S3 always holds the authoritative finalized copy.
   - **Warm start:** On bootstrap/restart, `nvme/pinned.db` persists across clean restarts; on a fresh VPS, the top contracts auto-promote within the first few hours (or can be pre-seeded from a saved pin list in `manifest.json`).

2. **Byte-Bounded Hot-Subtree LRU (default `6 GiB`: `4 GiB` accounts + `2 GiB` unpinned cold storage):**
   - Backed by a simple local NVMe cache file (or ring-segmented log + in-RAM index, ~40 MiB RAM overhead) storing recently accessed depth-6 account subtrees and unpinned storage subtrees.
   - Splitting account LRU (`4 GiB`) from unpinned storage LRU (`2 GiB`) guarantees a burst of unpinned cold-contract traffic (e.g. if XEN is unpinned in the `12 GiB` compact profile) cannot evict hot accounts!

---

## 6. Unfinalized Layers, 256-Block Retention, & Pinned `ReadView`

```rust
pub struct ReadView {
    pub finalized_number: u64,
    pub finalized_hash: B256,
    pub tip_number: u64,
    pub tip_hash: B256,
    /// Unfinalized blocks from finalized_hash..=tip_hash (newest first).
    /// Maps node_hash -> raw RLP node (or bytecode/header).
    pub unfinalized: Vec<Arc<BlockLayer>>,
    /// Overwritten finalized nodes + intermediate nodes from F+1..F+k-1,
    /// kept for 256 blocks so every recent root remains 100% servable.
    pub retention: Arc<HashMap<B256, (u64 /* expiry_block */, Bytes)>>,
    /// Immutable snapshot of finalized pointer index + upper tries.
    pub finalized_snap: Arc<FinalizedSnapshot>,
}
```

- **Lookup order in `Source::nodes` (hint-free, O(1)):**
  1. Check `unfinalized` layers (newest to oldest) by `hash`.
  2. Check `retention` map by `hash`.
  3. Check `finalized_snap` upper trie by `(owner, path)`: RAM overlay, then the NVMe node table.
  4. Resolve bottom subtree via `nvme` (pinned contract or LRU) → on miss, 1.0× S3 Range `GET` via `finalized_snap.pack_ptr(owner, prefix)` → decompress & extract node at `path`, verifying `keccak256(node) == hash`.
- **Atomic `ReadView` swap (no TOCTOU race):**
  - Every HTTP tile build clones a single `Arc<ReadView>` from `ArcSwap<ReadView>` at request start and holds it for the entire build.
  - On finality advancement `F → F+k`:
    1. Insert **both** overwritten finalized nodes **and** intermediate nodes created in `F+1..F+k-1` (that were later overwritten before `F+k`) into the new `retention` map with `expiry = block_num + 256`.
    2. Prune entries with `expiry < F+k`.
    3. Upload S3 epoch pack + commit manifest + update `nvme` pinned/LRU entries.
    4. Publish the new `Arc<ReadView>` atomically via `ArcSwap::store`.
  - A reader holding the old `ReadView` still sees old `PackPtr`s whose S3 pack files are immutable (and never GC-deleted until at least 1 epoch later).
- **Non-finality spill:** If unfinalized depth exceeds `128` blocks (~25 min without finality), spill older `BlockLayer`s to `nvme/unfinalized.wal` rather than growing RAM unbounded.
- **Restart recovery:**
  1. Read `manifest.json` from S3.
  2. Download `checkpoints/<latest_checkpoint_seq>.ckpt` (~350–450 MiB sequential read, ~2–5 s) to restore upper tries + `PackPtr` tables.
  3. Fetch only the tiny footers (`Range` GET of last 48 B trailer + footer) of packs in `packs_since_checkpoint` and apply them in order.
  4. Replay stored/fetched BALs from `finalized_hash` to current verified beacon tip.
  *(The 256-block pre-finalized retention map is ephemeral across restarts in v1; the CDN and peer origins cover the brief window.)*

---

## 7. BAL-to-MPT Updater (`trie_upd.rs`)

For each incoming verified `(Header, RawBal)`:

1. **Parse & coalesce BAL:**
   - For every account entry and storage slot, apply the mutation with the **highest `block_access_index`** (explicitly handling system-call indices `0` and `n+1`).
   - Drop pure read-only entries and no-op writes whose post-value equals the pre-value.
2. **Parallel prefetch (one burst before mutating):**
   - Collect all unique bottom subtree keys needed: depth-6 account subtrees for touched accounts + storage subtrees for touched contracts (skipping brand-new contracts whose old `storage_root == EMPTY_ROOT_HASH`!).
   - Partition into local NVMe hits vs. S3 misses; fetch all S3 misses concurrently through the paced S3 client and populate local LRU.
3. **Mutate storage tries, then account trie:**
   - Hash raw addresses (`owner = keccak256(addr)`) and raw slots (`keccak256(slot)`).
   - **Zero deletion:** Writing `0` deletes the storage slot; collapse 1-child branches (verifying remaining sibling's hash against parent!).
   - **Hashed ↔ embedded (`< 32 B`) transitions:** Delete old hashed node when a subtree shrinks below 32 B; emit new hashed node when it grows to `≥ 32 B`.
   - **Protocol edge cases:**
     - **EIP-161 (legacy empty accounts):** Verify at bootstrap whether any legacy empty account exists; handle empty-account deletion semantics explicitly.
     - **EIP-6780 / EIP-8246 (same-tx self-destruct):** Accounts created and destroyed in the same transaction clear nonce, code, and storage while preserving post-balance per Glamsterdam rules.
     - **EIP-7702:** Clearing delegation resets `code_hash = KECCAK256_EMPTY`; intermediate code overwritten within one block is never persisted.
   - Every existing node read during mutation is hash-checked against its parent reference.
4. **Verify state root:**
   - Compute new `recomputed_root`.
   - **Hard invariant:** If `recomputed_root != header.state_root`, **do not publish `ReadView`**, log the offending block hash + BAL hash + diff summary, alert loudly, and halt.

---

## 8. HTTP Serving & CDN Topology (`http.rs`)

### Endpoints

| Route | Content-Type | Cache-Control | Notes |
| --- | --- | --- | --- |
| `GET /v1/a/<prefix>/<hash>` | `application/octet-stream` | `public, max-age=31536000, immutable` | Account tile (`?block=` accepted & ignored) |
| `GET /v1/s/<owner>/<prefix>/<hash>` | `application/octet-stream` | `public, max-age=31536000, immutable` | Storage tile (`?block=` accepted & ignored) |
| `GET /v1/c/<code_hash>` | `application/octet-stream` | `public, max-age=31536000, immutable` | Bytecode |
| `GET /v1/h/<block_hash>` | `application/octet-stream` | `public, max-age=31536000, immutable` | RLP execution header |
| `GET /v1/bal/<bal_hash>` | `application/octet-stream` | `public, max-age=31536000, immutable` | Raw RLP BAL (for peer origin sync) |
| `GET /head/bootstrap/<cp>` | `application/json` | `public, max-age=31536000, immutable` | Beacon light-client bootstrap |
| `GET /head/updates/<period>` | `application/json` | `public, max-age=31536000, immutable` | Sync-committee period update (period-keyed) |
| `GET /head/updates` | `application/json` | `public, max-age=60, stale-while-revalidate=300` | Latest sync-committee period updates |
| `GET /head/finality` | `application/json` | `public, max-age=12, stale-while-revalidate=60` | Latest verified finality update |
| `GET /head/optimistic` | `application/json` | `public, max-age=4, stale-while-revalidate=12` | Latest verified optimistic update |
| `GET /healthz` | `application/json` | `no-store` | Tip slot/block, lag, seconds since last synced, pinned count, S3 stats; `status` is `degraded` after 300 s without the tip reaching a new verified head |

### Error & CDN Rules

- **Strict `404` vs `503`:**
  - `BuildError::Missing` → `404` with `Cache-Control: no-store` (or CDN-level ≤2 s negative cache scoped strictly to full path, never hash-only).
  - `BuildError::Backend` (S3 error/timeout) → `503` with `Cache-Control: no-store`.
  - Malformed hex/prefix → `400` with `Cache-Control: no-store`.
- **Direct HTTPS behind a $0/req CDN:**
  - Terminate TLS with Caddy (or `rustls` in-process) on `:443`, locked down via CDN IP allowlist / shared `X-Origin-Secret` header.
  - Put **Cloudflare plain CDN** (no per-hit Worker!) or **BunnyCDN** directly in front with hash-only cache keys (`/v1/a/<hash>`, `/v1/s/<hash>`).
  - A standalone verifying shield (calling `ethlight_tile::check`) is only needed on the miss path once untrusted third-party origins are pooled behind the CDN.

---

## 9. Tunable Configuration Knobs

All sizing, tiering, GC, and pacing parameters live in a single config struct (TOML + CLI flag overrides) rather than compile-time constants, so the same binary adapts cleanly across Sepolia, mainnet 1×/3× gas, R2, Hetzner Object Storage, and different VPS disk sizes.

Because S3 holds the authoritative finalized state and local NVMe is strictly a rebuildable accelerator, **every knob below can be tuned on restart without re-bootstrapping the bucket**:

| Knob | Default | Compact / Alt | What it controls |
| --- | ---: | ---: | --- |
| `nvme.pin_budget_gib` | `24.0` | `6.0` (or `0` to disable) | Local NVMe budget for Pareto-pinned hot contracts |
| `nvme.acct_lru_gib` | `4.0` | `1.0`–`8.0` | Local NVMe LRU for depth-6 account subtrees |
| `nvme.cold_stor_lru_gib` | `2.0` | `0.5`–`4.0` | Local NVMe LRU for unpinned storage subtrees |
| `nvme.pin_ewma_half_life_blocks` | `1800` | — | Decay window (~6 h) for contract miss-density scoring |
| `nvme.pin_promote_min_misses` | `8.0` | — | Minimum EWMA misses before promoting a cold contract |
| `nvme.pin_hysteresis` | `1.5` | — | Required `misses/byte` ratio over lowest pinned contract to swap |
| `nvme.pin_max_concurrent_jobs` | `1` | — | Parallel background contract-promotion streams |
| `packs.epoch_flush_blocks` | `64` | `32`–`128` | Finalized blocks coalesced per S3 epoch pack |
| `packs.checkpoint_every_epochs` | `24` | — | Epochs (~5 h) between full pointer-index checkpoints |
| `packs.zstd_level` | `3` | `1`–`6` | Compression level for subtree blobs and checkpoints |
| `packs.gc_live_ratio` | `0.50` | `0.35`–`0.70` | Rewrite mutable pack when `live_bytes / total_bytes` drops below this |
| `packs.gc_min_pack_mib` | `16` | — | Skip GC on tiny packs |
| `packs.gc_delete_delay_epochs` | `1` | — | Epochs to wait before deleting a GC'd pack (in-flight `ReadView` safety) |
| `packs.max_resplit_zstd_mib` | `256` | — | Largest contract that may be re-split deeper; a re-split holds the whole contract in RAM, so larger contracts keep their depth |
| `s3.max_in_flight` | `64` | `32`–`128` | Max concurrent S3 range GETs during BAL prefetch |
| `s3.max_rps` | `0` | `400` (Hetzner) | Optional token-bucket RPS cap (`0` = unlimited for R2/GCS) |
| `state.retention_blocks` | `64` | — | Recent finalized/intermediate node retention window in RAM |
| `state.unfinalized_spill_blocks` | `128` | — | Spill older unfinalized layers to NVMe WAL during long non-finality |

*(If `nvme.pin_budget_gib` is lowered on restart, the pinner simply drops the lowest-scoring pinned contracts from `nvme/pinned.db` until under budget; if raised, new contracts promote automatically on the next epoch.)*

---

## 10. Bootstrap Pipeline (`bootstrap.rs`)

1. **Export (`ethlight export --reth-datadir <path> --block <F0> --s3 <bucket>`):**
   - Opens a frozen `reth --minimal` datadir read-only at finalized block $F_0$.
   - Streams `HashedAccounts` + `AccountsTrie` → packs all 16.8M depth-6 account subtrees + upper depth 0/2/4 trie into ~1 GiB S3 packs.
   - Streams `HashedStorages` + `StoragesTrie` → determines each contract's `pack_depth ∈ {0, 2, 4, 6}` and packs storage subtrees into S3 packs.
   - Streams `Bytecodes` → packs into immutable S3 packs.
   - Writes initial pointer-index checkpoint (`checkpoints/00000000.ckpt`) and `manifest.json`.
2. **Full verification (`ethlight verify --s3 <bucket>`):**
   - Streams every packed subtree back from S3, recomputes every storage root and the full account `state_root`, and asserts `recomputed_root == header(F0).state_root`.
   - Mandatory before serving live traffic (per-block BALs only touch mutated paths and cannot detect corrupt dormant subtrees).

---

## 11. Implementation Milestones & Exit Criteria

| Milestone | Scope | Exit Criterion |
| --- | --- | --- |
| **M0 — Gloas + Sepolia `crates/head`** | Multi-network config, real clock, ≥342/512 quorum on optimistic + finalized, Gloas `parent_block_hash` → verified RLP header | Resolves and verifies live Sepolia `state_root` across a skipped slot, an `EMPTY`/withheld payload, and an unfinalized reorg |
| **M1 — `trie_upd` & `Source::nodes` `Result`** | Update `crates/tile` `Source` trait; implement `trie_upd.rs` (EIP-161, 6780, 7702, system indices, sibling checks) | Passes Amsterdam execution-spec BAL fixtures, fuzzes clean against `alloy_trie::HashBuilder`, and replays real Sepolia BALs with exact `state_root` match |
| **M2 — S3 Pack Store + NVMe Tiering + `ReadView`** | `packs.rs` (write/read/manifest/checkpoint/GC), `nvme.rs` (Pareto pinner + split account/storage LRU), `state.rs` (`ArcSwap<ReadView>` + 256-block retention) | Kill-test at every commit boundary recovers cleanly from S3; concurrent finality flushes + tile reads produce zero false 404s; tiles byte-identical to `ethlight-node` |
| **M3 — Live Sepolia on `fafo-0`** | `bootstrap.rs` export/verify for Sepolia + `ingest.rs` + `http.rs`; deploy on `fafo-0` backed by R2 (`WNAM`) or GCS | Runs 72 h continuously on live Sepolia with 0 root mismatches, auto-reorg recovery, and live CDN tile reads |
| **M4 — Mainnet Replay & Cost Verification** | Synthesize 10,851 mainnet blocks from `/Users/indigo/reth/data` into `ethlight` on `fafo-0` + R2 (`WNAM`) at `12 GiB` and `30 GiB` NVMe budgets | Confirms real physical R2 GETs/block match trace (`~102/blk` at 30 GiB), p99 block apply lag < 2 s, and GC egress within budget |
