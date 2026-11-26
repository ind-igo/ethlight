# ethlight: EIP-7928 BAL origin, history, and future directions

Status: design note (revised after adversarial review). Extends [design.md](design.md) with an execution-free origin built around **EIP-7928 (Block-Level Access Lists)** as a hard requirement, followed by history/archive (Part II) and sharded P2P distribution as a future direction (Part III).

**The thesis in one line:** EIP-7928 turns following Ethereum state from an *EVM execution problem* into a *database replication problem*—allowing a lightweight, execution-free origin behind `ethlight`'s CDN tile layer to make verified live-state access cheap enough to replicate endlessly.

**Scope split:**
- **Part I (Core):** Execution-free live state serving via BALs + `ethlight` Merkle tiles + CDN, testing **SlateDB on R2 + a small VPS** as the primary cheap cloud backend (with local 1 TB NVMe as the home/baseline control).
- **Part II (Second half):** History, `eth_getLogs`, and archive state as plain immutable **Vortex** files in a static bucket (no SlateDB or catalog DB needed).
- **Part III (Future direction, out of core):** Prefix-sharded home/P2P live-state swarms (1/256 state per regular computer) and torrent-assisted distribution.

---

## Part I — Core: Execution-Free Live State

### 1. Why EIP-7928 is a hard requirement

Before EIP-7928, an Ethereum block carried only *inputs* (transactions), so advancing state from block $N-1$ to $N$ required either running a full EVM execution client (`reth`, `geth`) or scraping trie nodes from peers over `snap/1` `GetTrieNodes` (fragile and removed in `snap/2`).

EIP-7928 changes the protocol foundation:
- Every block header commits to `block_access_list_hash = keccak256(rlp(bal))`.
- The BAL carries the **exact post-execution values** for every state mutation in the block: `balance_changes`, `nonce_changes`, `code_changes`, and `storage_changes` (plus `storage_reads`).
- Completeness and accuracy are enforced by consensus: an omitted write or wrong post-value invalidates the block.
- Peers serve BALs over **`eth/71`** (`GetBlockAccessLists` `0x12` / `BlockAccessLists` `0x13`, EIP-8159) and **`snap/2`** (EIP-8189), distinguishing unavailable (`0x80`) from an empty list (`0xc0`).

We do not target pre-Glamsterdam mainnet with this origin. **Sepolia** (where EIP-7928 is already active) is the immediate live target, paired with mainnet-scale BAL replays synthesized from Reth changesets; live mainnet follows when Glamsterdam activates.

### 2. Trust model and Gloas head semantics (Step 0)

The origin trusts the exact same thing a light client trusts: a weak-subjectivity checkpoint and **342 of 512 sampled sync-committee members** (note: sync-committee participation is not slashed, so this is strictly weaker than full validator-supermajority security).
- Unlike a validating full node, the BAL origin does not re-execute EVM opcodes.
- Every block transition is cryptographically checked:
  1. **Gloas / EIP-7732 head verification (Step 0):** Under Gloas, the beacon light-client header does **not** carry an execution payload and does **not** settle the current slot's bid `block_hash` (a payload may be withheld or `EMPTY`). The settled EL hash authenticated by the bid is **`parent_block_hash`**. Skipped slots and `EMPTY` payloads can repeat an EL hash, and an advancing beacon slot can select a different EL branch.
     - Track `(beacon_slot, selected_el_hash, finalized_el_hash)` separately.
     - **Envelope vs. header resolution:** The Beacon API payload envelope is keyed by the *beacon block that carried the payload* (which can differ from the beacon block whose light-client proof selects its `parent_block_hash`), and carries an `ExecutionPayload` rather than a raw RLP header. Either reconstruct the canonical RLP header from the payload and check `keccak256(rlp) == el_hash`, or fetch the RLP header separately by execution hash (`eth/71` or `/v1/h/<el_hash>`) and check `keccak256(rlp) == el_hash`, then take `state_root` and `block_access_list_hash` from it.
     - **Quorum rule:** Require the fixed **≥342 of 512** sync-committee signatures for **both** finalized and optimistic updates (rather than the spec's lower adaptive optimistic threshold), keeping the trust bar consistent across tiers.
     - *(Note: `crates/head/src/lib.rs` currently hardcodes mainnet, sets Gloas to `u64::MAX`, verifies finality only, and derives its clock from the update. Updating `crates/head` is Step 0; browser verifier Gloas parity follows in Step 4.)*
  2. **BAL verification:** Check `keccak256(raw_bal) == header.block_access_list_hash`.
  3. **State-root check:** Applying the BAL to the parent state must yield `recomputed_root == header.state_root`.
- Light clients still trust **no origin and no CDN**: every served tile hashes up to the beacon-verified `state_root`.

### 3. Architecture: one propagation binary + CDN shield

```
  [BAL sources: other origins /v1/bal, Beacon API Gloas envelopes, eth/71 peers]
                                     │
                                     ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │                 ethlight-bal (single Rust binary)               │
  │  • No EVM, no mempool, no Reth, no Postgres                     │
  │  • Finalized state on disk (SlateDB on R2 OR local 1 TB NVMe)   │
  │  • Unfinalized blocks + ~256-block recent window in RAM by hash │
  │  • Applies BALs → verifies state_root; batches writes on finality│
  │  • Serves deterministic 16 KB tiles via Source trait            │
  └──────────────────────────────┬──────────────────────────────────┘
                                 │ on-demand tile builds (misses only)
                                 ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │       Verifying Shield + Shared CDN (BunnyCDN / Cloudflare)     │
  │  • CDN edge serves cache hits directly ($0/req; NO Worker/hit!) │
  │  • Verifying shield sits on the MISS path only: checks root     │
  │    hash, internal refs, truncation, and handles origin failover │
  │  • Hash-only cache key, 1-year immutable                        │
  └──────────────────────────────┬──────────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │          Light Client (Browser / Local :8545 Daemon)            │
  │  • Verifies head (BLS) + tiles (keccak)                         │
  │  • Hash-keyed local cache surviving across blocks               │
  │  • Runs revm locally for eth_call / eth_estimateGas             │
  └─────────────────────────────────────────────────────────────────┘
```

### 4. State storage model: finalized on disk, unfinalized + recent in RAM by hash

Rather than a height-keyed undo ring (which requires scanning up to 256 versions per key, collides across competing reorg branches, and breaks atomicity across multi-call `Source::nodes` tile builds), the origin splits state cleanly at **finality**:

- **On disk (finalized state only):**
  - `a/<packed_path ‖ depth_u8>` → account trie node RLP (`depth` is mandatory so `[1]` and `[1,0]` never collide).
  - `s/<owner_hash>/<packed_path ‖ depth_u8>` → storage trie node RLP (unhashed prefix keeps bottom subtrees contiguous for range scans).
  - `c/<code_hash>` → contract bytecode.
  - `h/<block_hash>` → RLP execution header.
  - `b/<bal_hash>` → raw RLP BAL.
  - `meta/head` → `(finalized_number, finalized_hash, finalized_state_root)` written atomically with every finality commit.
- **In RAM (keyed by `B256` node hash):**
  - **Unfinalized layers:** One immutable hash-keyed layer per unfinalized block from `finalized_hash` up to the current attested tip(s), holding every node and new bytecode written by that block.
  - **Recent-window retention (~256 blocks, including intermediate blocks):** When finality advances in a batch from $F \to F+k$, retain **both**:
    1. every disk node overwritten or deleted by the batch, **and**
    2. every **intermediate node and bytecode** written in blocks $F+1 \dots F+k-1$ and later replaced before $F+k$ (which never reach disk),
    copied into the hash-keyed retention map (tagged with expiry height `block_num + 256`) **before** retiring the finalized RAM layers. Every root advertised in the 256-block window remains 100% servable.
  - **Pinned read views (no TOCTOU race):** Each tile build pins a single consistent `ReadView`—an atomic `(disk_snapshot, ram_snapshot)` pair (MDBX read transaction or SlateDB `DbSnapshot` + `Arc` to the immutable RAM map)—for the entire tile build. A writer advancing finality publishes a new `(disk_snapshot, ram_snapshot)` pair atomically only after inserting overwritten/intermediate nodes into RAM and committing disk, so a reader can never miss RAM and then hit an overwritten disk row.
  - **Restart policy:** The 256-block pre-finalized retention map is explicitly **ephemeral across restarts** in v1 (on restart, the origin reloads `meta/head`, replays stored BALs for `finalized_hash..tip`, and relies on the CDN and peer origins to cover the brief <50-min pre-finalized window; an optional ~600 MB local ring WAL can be added later if single-origin continuity across restarts is needed).
  - **Non-finality cap:** If the chain fails to finalize for an extended period, spill older unfinalized layers to a local disk staging file rather than OOMing or evicting finality-tier roots.

#### Why this simplifies everything
- **`Source::nodes` is O(1) and hint-free:** Look up `Ref = (path, hash)` in the RAM hash map first; on miss, read `disk[path ‖ depth]` and verify `keccak256(bytes) == hash`. Because `Ref` already carries the expected hash, version scans disappear, tile builds never see torn commits, and `?block=` hints are no longer needed for lookup (removing hint-dependent 404 races).
- **Reorgs are trivial:** An unfinalized reorg simply drops the orphaned RAM layer(s) and builds new layers from the common ancestor's BALs—no rollback code, no height collisions.
- **Crash recovery is deterministic:** On restart, read `meta/head` from disk and replay stored/fetched BALs from `finalized_hash` to the tip.
- **Batching at finality cuts write amplification ~3×:** Instead of flushing every 12 s block to disk/R2, flushing every finalized epoch (~32–64 blocks) coalesces hot top-trie and hot-contract overwrites before they hit disk (measured in `csl-eth`: ~2.35 → ~0.75–0.80 MiB/block across ~80-block batches).

### 5. Block ingestion, BAL-to-MPT rules, and failure recovery

#### Bootstrap (concrete repeatable source)
The first origin cannot start from an empty disk without a verified base snapshot. Define a concrete, repeatable bootstrap pipeline (first on Sepolia, then at mainnet Glamsterdam activation):
- **Export source:** Produce a complete snapshot bundle (all account leaves, storage tries, and code blobs) from a temporary `reth --minimal` export job (as in `csl-eth`'s burst exporter), anchored to a verified finalized header $F_0$, and host it as an immutable bootstrap artifact (R2/B2 or BitTorrent).
- **Retention checks:** EIP-7928's **63.6-day** retention applies to the *Engine API*; public Beacon APIs and `eth/71` peers have independent, often shorter retention windows that must be probed empirically so `max_snapshot_age` stays safely inside actually available BALs.
- **Import & full verification:** At 350 GB, network transfer alone takes **~47 minutes at a sustained 1 Gbps**, before import. Rehash the entire imported state to `state_root(F0)` before serving—per-block BAL checks only cover touched paths, so an unverified import would let a corrupt cold node lurk silently until read months later. Test both clean initial import and full rebootstrap from scratch.

#### Multi-source BAL intake (do not depend only on `devp2p`)
`csl-eth` measured severe `devp2p` peer scarcity (~1 accept per 100–400 dials, and zero peers behind NAT/Cloudflare Tunnel). Because BALs are hash-checked against `header.block_access_list_hash`, accept them from **any** source in priority order:
1. Other origins' `/v1/bal/<bal_hash>` (HTTP/CDN).
2. Beacon API Gloas execution payload envelopes (keyed by the carrying beacon block; verify the payload's reconstructed header against `el_hash` and the BAL against `block_access_list_hash`).
3. `eth/71` / `snap/2` peers (optional for the first follower; if advertising `eth/69+` `Status`, never claim full-block ranges for blocks whose bodies/receipts you don't hold).

#### Exact BAL-to-MPT transition rules
The updater (`trie::update`, ported from `csl-eth`'s `bal` branch) must explicitly handle:
- **Ordering:** Apply the **highest `block_access_index`** per field (account balance, nonce, code, each storage slot). Account for system-call indices (`0` and `n+1`, e.g., withdrawals/system contracts).
- **No-op / read-only entries:** Ignore read-only accounts and changes that net to the existing value; absent fields inherit from the old account leaf.
- **Legacy empty accounts (EIP-161):** Verify at bootstrap whether any legacy empty account leaf exists in the prestate; a read vs. a touch that triggers EIP-161 deletion can otherwise appear indistinguishable if empty-change entries are dropped.
- **Same-transaction self-destruct (EIP-6780 / EIP-8246):** Accounts created and destroyed in the **same transaction** (not same block) have their storage writes recorded as reads and can preserve balance while clearing nonce, code, and storage under Glamsterdam rules.
- **EIP-7702 & code:** Clearing delegation sets empty code (`KECCAK_EMPTY`); intermediate code deployed and overwritten within one block is never persisted.
- **Storage & trie structure:** Keccak raw addresses and storage slots; a `0` post-value deletes the storage slot; hashed-to-embedded (<32 B) transitions must delete the old hashed node row; branch collapse must hash-check the remaining sibling; every old node read during an update must be checked against its parent's hash.
- **Error propagation:** Update `ethlight_tile::Source::nodes` to return `Result<Vec<Option<Vec<u8>>>, SourceError>` so storage/R2 timeouts surface as `503` instead of silently becoming `None` → `Missing` → `404`.
- **Parallel prefetch:** Because a BAL names every touched account and slot up front, prefetch all required old paths in parallel before mutating the trie (avoiding QD1 NVMe or sequential R2 stalls).

#### Recovery if `recomputed_root != state_root` or BAL gap exceeds retention
- **Root mismatch:** Refuse to commit, alert loudly, and halt (no automated subtree tile-repair engine in v1—a deterministic updater bug needs a code fix, not one-off patching). Keep an independent `ethlight-node` (`reth`) in the origin pool during early rollout as a live fallback.
- **Gap beyond BAL retention:** Rebootstrap cleanly from the latest verified snapshot bundle and replay BALs forward.

*(Note for mainnet Glamsterdam activation: if Part II archive coverage needs to start at activation block 0, turn on a minimal daily raw-BAL dump to R2/B2 at mainnet activation; no archival work is needed for Sepolia or v1.)*

### 6. Storage backends: SlateDB on R2 (primary cloud experiment) vs. Local NVMe

The core economic goal is avoiding expensive cloud SSD volumes ($20–$70/mo for 500 GB–1 TB) by testing whether **SlateDB on R2 + a tiny VPS** can hold live state cheaply in practice.

#### Backend A (Primary cloud target to benchmark): SlateDB on R2 + small VPS
- **Layout:** Finalized state (~350 GB) lives durably in R2 ($0.015/GB = **$5.25/mo**, $0 egress). Unfinalized blocks + ~256-block recent window live in RAM. Every finalized epoch (~32–64 blocks), the writer flushes one coalesced L0 batch into SlateDB (~3× less write volume than per-block flushing).
- **Key optimization — pack bottom subtrees instead of 2.89B individual nodes:**
  - Storing **2.89B individual trie nodes** as separate SlateDB keys requires ~3.6 GB for 10-bit bloom filters and ~3–4 GB for block indexes (~7–8 GB metadata total, spilling off a 4–8 GB VPS), and makes each bottom tile build or BAL update do 10–30 separate GETs.
  - Instead, store **1 SlateDB key per depth-6 account subtree (~4.1 KB, ~25 accounts) and 1 key per small storage trie** (99.1% of contracts fit in <1 KB; only giant contracts like USDT/WETH split into deeper subtree keys):
    - Key count drops **~50–100×** (from ~2.89B to **~20–50M keys**).
    - Bloom filter + block index shrinks from **~7–8 GB to ~200 MB**—easily fitting in RAM even on a $4–$7 VPS (`CAX11`/`CAX21`).
    - CDN bottom-tile misses drop from **~16–30 GETs to 1 GET**, and BAL leaf updates fetch all deep siblings in **1 GET**.
    - Trade-off: rewriting a ~4 KB subtree blob when one leaf changes adds ~2–4× write bytes (softened by finalized-epoch batching)—a strong trade on R2, where write bandwidth is **$0** and GET count / metadata RAM are what cost money.
- **Sizing & untested physical R2 GETs (must be measured before claiming final pricing!):**
  - **Logical GETs $\neq$ physical R2 GETs:** Packed keys cut logical lookups and metadata size, *not* LSM read amplification—a single SlateDB logical lookup can still touch multiple SST levels on cache misses.
  - **Read-cache working set is unmeasured:** `csl-eth`'s 34 GB/month figure measures *accumulated changed-node bytes*, not the read working set (which also includes unchanged siblings and cold user tile reads). Test **`CAX21` (8 GB RAM, 80 GB NVMe, ~$7/mo)** vs. **`CAX31` (16 GB RAM, 160 GB NVMe, ~$12/mo)** starting from cold caches under active compaction.
  - **Tight Class B headroom:** At 1B logical reads (4B tiles) and 99% shield hit rate, 40M tile fills/month already spend ~40M GETs (~$11 after the 10M free tier), leaving only **~375 other physical Class B ops per 12 s block** under a $40/month R2-GET ceiling.
  - **Wrong-hash DoS caveat:** Path-keyed Bloom filters reject nonexistent paths, **not** a bogus `<hash>` requested at a path that *does* exist in SlateDB (which still fetches the SST block before failing the hash check). Protection therefore depends on **shield-side 404 rate-limiting and short negative caching scoped to `(prefix, hash)`**, not Bloom filters alone.
  - **Compaction egress on Hetzner:** Uploading compacted SSTs to R2 counts against the VPS's 20 TB/mo egress allowance (~1–4 TB/mo with finalized batching, well inside 20 TB, but measure it).
  - **HA note:** SlateDB is single-writer with fencing, so a 2-region HA pair requires either two independent buckets or an active-passive failover writer.

#### Backend B (Home & control baseline): Local 1 TB NVMe (MDBX / RocksDB)
- **Sizing reality check:** `csl-eth`'s 350 GB is packed immutable runs. A mutable B-tree at 65–75% fill is **~470–540 GB** before BALs and post-Glamsterdam gas increases—so size local disks at **1 TB NVMe**, not 500 GB. Watch write wear on cheap QLC drives (finalized-epoch batching cuts CoW wear ~3×).
- **Cost:** **~$2/mo** power on a home N100 mini-PC (~$180 once, taking BALs over HTTP/Beacon API) or **~$15–$45/mo** on a 1 TB SSD VPS / bare-metal server.
- **Role:** Serves as the zero-risk control baseline to measure SlateDB against, and the simplest path for home operators.

### 7. Serving endpoints, CDN shield architecture, and client `eth_call`

#### URLs
```
/v1/a/<prefix>/<hash>            account tile (immutable, hash-only CDN cache key)
/v1/s/<owner>/<prefix>/<hash>    storage tile (immutable, hash-only CDN cache key)
/v1/c/<code_hash>                bytecode     (immutable)
/v1/h/<block_hash>               RLP header   (immutable)
/v1/bal/<bal_hash>               RLP BAL      (immutable, self-verifying to bal_hash!)
/head/*                          beacon light-client files
```
*(Naming BALs by `block_access_list_hash` makes them self-verifying at the shield without consulting a header.)*

#### CDN architecture (avoiding the Worker per-request fee trap)
- **Never run a Cloudflare Worker on every cache hit.** At 1B logical reads (~4–5B HTTP requests/mo), $0.30/M Worker requests costs **$1,200–$1,500/mo** in request fees alone.
- **Correct topology:** Put a plain, **$0-per-request CDN** (BunnyCDN @ $0.005–$0.01/GB pure egress, or Cloudflare plain CDN caching without a per-hit Worker) directly in front of users, and place the **verifying shield proxy** (which checks root hash, internal references, truncation, and origin failover) on the **cache-miss fill path only**.
- *(Note on existing `edge/src/tiles.ts` in this repo: fix its bugs before any live test—it currently drops `?block=`, caches 404s for 60 s under the path, allows 200 caching before verification runs, and skips internal-reference/truncation checks.)*
- **Separate 404 vs. 503:** Never cache `503` (backend timeout) or failed fills under a hash-only key; scope short negative caching (≤2 s) to the full locator.

#### Client `eth_call` and realistic `/v1/bal` usage
- **`eth_call` / `eth_estimateGas`:** Local `revm` against batched tile fetches + **client-side access-list caching** (prefetching the prior run's touched slots in one parallel burst).
- **Realistic scope for `/v1/bal` streaming:** At 50–150 KB/block (pre-Glamsterdam; expect 2–3× higher as gas limits rise), continuous BAL streaming is **~11–32 GB/month per wallet**—fine for always-on desktop `:8545` daemons or origin-to-origin relay, **not** free for mobile wallets or 10k concurrent streaming tabs (~210 TB/mo = ~$1k–$2k/mo CDN egress). Also note that proving a key "unchanged" via BALs requires an unbroken chain of *every* BAL since the last verified block; one gap forces a tile re-read.

### 8. Cost summary (live state — measured vs. target)

| Deployment | Origin + Storage / mo | CDN (100M reads / ~3 TB) | CDN (1B reads / ~30 TB) |
|---|---|---|---|
| **Home N100 + 1 TB NVMe** (local KV, HTTP BAL intake) | **~$2** (power; ~$180 once) | $0–$30 | $150–$300 |
| **Cloud SlateDB + R2** *(hypothesis to measure!)* (`CAX21`/`CAX31` $7–$12 + R2 storage $5.25 + **measured R2 ops**) | **~$18–$35 target** *(falsifier: fails if R2 GETs >$40/mo)* | $0–$30 | $150–$300 (+ shield miss GETs) |
| **Cloud local 1 TB SSD** (budget 1 TB SSD VPS / Hetzner AX41) | **~$20–$50** | $0–$30 | $150–$300 |

### 9. Core build & falsification plan

0. **Step 0 — Gloas + Sepolia head verifier (`crates/head`):** Update `crates/head` for Sepolia genesis/forks, real wall-clock freshness checks, fixed ≥342/512 quorum for both optimistic and finalized updates, and Gloas `parent_block_hash` → execution header resolution (reconstructed from the carrying beacon block's payload envelope or fetched by EL hash and hash-checked). **Exit criterion:** `crates/head` resolves and verifies the canonical Sepolia `state_root` across a skipped slot, a withheld/`EMPTY` payload, and a reorg.
1. **Hardened `trie::update`, pinned `ReadView`, & repeatable Sepolia bootstrap:**
   - Port `csl-eth`'s `bal` updater with explicit handling of EIP-161, EIP-6780, EIP-7702, system indices, and sibling hash checks; verify against **Amsterdam execution-spec fixtures** and **real Sepolia BALs** (protocol correctness), fuzz against `alloy-trie`'s `HashBuilder`, and kill-test at every commit boundary.
   - Implement the finalized-on-disk + RAM-by-hash store with pinned `(disk_snapshot, ram_snapshot)` `ReadView`s and full intermediate-node retention across batched finality commits; verify no false 404s under concurrent finality flushes and reorgs.
   - Build the repeatable Sepolia snapshot exporter + full-rehash importer; test clean import and full rebootstrap.
   - Change `Source::nodes` to return `Result`; verify byte-identical tiles against `ethlight-node`.
2. **Mainnet-scale SlateDB vs. NVMe benchmark (the key falsifier — runnable *now*):**
   - Synthesize BALs from 7 days of real mainnet Reth changesets (for realistic mainnet write/read volume, plus 3× gas-limit stress) and replay them into **SlateDB on R2** (with packed bottom subtrees, finalized-epoch batching, **cold caches, active compaction, and concurrent simulated tile fills**) on `CAX21` (8 GB / 80 GB NVMe) and `CAX31` (16 GB / 160 GB NVMe).
   - Measure **physical R2 Class A & B requests/block**, p99 verified-head-to-servable lag, compaction backlog, and Hetzner egress against the $40/mo Class B ceiling. Go/no-go on SlateDB vs. local 1 TB NVMe based on physical measurements.
3. **Live Sepolia origin (`ethlight-bal`):** Run continuously on live Sepolia ingesting BALs from Beacon API envelopes + `eth/71` + peer origins, verifying every `state_root` and live reorgs.
4. **CDN shield + browser Gloas parity & `eth_call` client:** Deploy the verifying shield on the **miss path** behind BunnyCDN/Cloudflare, bring the browser verifier up to Gloas parity with `crates/head`, measure cold/warm WAN tile latency and batched `revm` `eth_call` UX, and decide whether [design.md](design.md) §8's `/v1/proof/` endpoint is needed.

---

## Part II — Second Half: History, `eth_getLogs`, and Archive

*Built only after Part I (live state) is proven.*

Finalized history—headers, transactions, receipts, logs, and past BALs—is **write-once, read-many (WORM)**. Unlike live state, **Part II does not need SlateDB or any catalog database at all**: SlateDB is strictly for Part I's mutable live state, while Part II simply writes immutable **Vortex** files directly into a plain static bucket (R2, B2, S3, or Nginx).

### 10. Static bucket of immutable Vortex files (no SlateDB, no catalog DB)

- **Ingestion (zero EVM):** Alongside BALs, fetch block bodies and receipts over `eth/71`. Reconstruct consensus-encoded receipts (including logs blooms omitted on the wire under **EIP-7642**), and verify `transactions_root`, `receipts_root`, and `withdrawals_root` (**EIP-4895**).
- **Unfinalized tail:** The ~64 unfinalized blocks (~13 min) live in the Part I origin's RAM alongside unfinalized state (trivial to drop on reorg)—nothing unfinalized ever touches the history bucket.
- **Predictable immutable files:** Once finalized, write immutable Vortex files at deterministic block-range paths (e.g., `logs/<lo>-<hi>.vortex`, `blocks/<lo>-<hi>.vortex`, `bals/<lo>-<hi>.vortex`), compacting small epoch files into larger 10k–100k-block chunks off the live writer's critical path (so a 100k-block `eth_getLogs` query opens 1–10 files, not 3,100), then atomically update a tiny static `manifest.json` watermark.
- **Vortex customization wins:**
  - **Built-in `LayoutStrategy` (100% vanilla DuckDB/DataFusion compatible):** Pack filter columns (`block_number`, `address`, `topic0`) into large `DictionaryLayout` chunks for millisecond scans while keeping heavy payloads (`tx.input`, `log.data`, `bal_rlp`, `receipt_proof`) in tiny chunks for low-amplification HTTP `take(row_id)` reads; leave high-entropy hashes uncompressed (`FlatLayout`); store optional proof columns in the same `StructLayout` at zero cost to non-verifying SQL readers.
  - **Optional custom Vortex layouts/encodings (Rust daemon / plugin):** Per-chunk `BloomLayout` / roaring bitmaps for `eth_getLogs` and `tx_hash` pruning with zero external index DB, `PgmIndexLayout` for sorted key lookups, and `CompactU256` zero-stripping for EVM words.
- **Small browser verifier:** Keep individual verified headers/receipts accessible via simple immutable URLs (`/v1/h/<block_hash>`, `/v1/r/<block_hash>`) so a ~60 KB browser client never needs Arrow/Vortex codecs.

### 11. Verification & archive boundaries (honest caveats)

- **Log & tx proofs:** A receipt Merkle proof authenticates a log at `(block, tx_index)`; authenticating a claimed `tx_hash` also requires the transaction proof at that same `tx_index`.
- **`eth_getLogs` completeness:** Authenticated header blooms can rule out non-matching blocks, but every bloom-positive block still requires complete verified receipts (or a ZK proof) to prove no matching log was omitted.
- **Archive state starts at Amsterdam:** BAL archive coverage begins at the Glamsterdam activation block (requiring a verified base snapshot and Part I's passive raw-BAL archival from activation block 0, §5, since peers prune older BALs); pre-Amsterdam history needs separate era-file backfill (EIP-7927 history expiry).
- **Queryable archive requires indexing & checkpoints:** Raw BALs alone (~150–400 GB/yr compressed, adding **~$2.25–$6/mo/year** on R2) cannot answer "value at block $N$" in O(1) without a `(key, block)` index and periodic state checkpoints (bounded by worst-case replay latency; each full 350 GB checkpoint adds ~$5.25/mo on R2). Historical tracing (`debug_traceTransaction`) also needs the target tx's prestate and historical block context.

---

## Part III — Future Direction: Sharded Home / P2P Live-State Network

*Explicitly out of scope for the core build. Explored only once Part I works end-to-end.*

Because `ethlight`'s tile format is deterministic, hash-named, and transport-agnostic, the same protocol can later move from operator origins to a decentralized pool of regular home computers.

### 12. Prefix-sharded home nodes & fixed-swarm routing

- **Concept:** Split state by the first 1–2 nibbles (`0..f` at ~22 GB/shard, or `00..ff` at ~1.5–10 GB/shard), matching the existing `ethlight` URL prefixes (`/v1/a/1a...` and `/v1/s/1a...`, since `owner = keccak(address)`). Each home node applies only its shard's BAL mutations (~2 accounts/block at 1/256) and verifies its subtree root against the authenticated upper trie.
- **Transport options:**
  - **Home pool behind a CDN shield:** Outbound reverse tunnels (no open ports, works behind CGNAT, home IPs hidden); CDN shield routes misses by prefix, verifies tiles before caching, and circuit-breaks lagging/malicious nodes.
  - **Direct QUIC / Iroh swarms (zero CDN cost for native daemons/wallets):** Persistent connections to 16/256 fixed shard swarms (no slow Portal Kademlia DHT), with BitTorrent seeding ~1.5 GB shards for fast onboarding and WebRTC/gossipsub for hot root tiles and BALs.

### 13. Hard problems to solve before building Part III

- **A 2-nibble prefix is a routing key, not a guaranteed MPT node:** An extension can cross the 2-nibble boundary, a prefix can be empty, and deletions can collapse a branch across shard boundaries. A naive 17-branch root coordinator only works on dense subtrees and breaks if even one of 256 shards stalls for a slot—so keep full-state origins for authenticated upper-trie proofs until the shard boundary protocol handles boundary-crossing extensions/collapses and pins every response to the same execution block.
- **Prefix grinding / skew:** Because an 8-bit `keccak(address)` prefix is trivial to grind, an attacker can cheaply target one shard with bloat or hot-contract load; shards need dynamic replica weighting (especially for USDT/WETH shards).
- **Origin griefing:** Malicious home nodes cannot forge state, but can stall misses or return 404s; shields and P2P clients need latency/validity scoring and fast failover.
