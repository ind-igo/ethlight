# ethlight

Verified Ethereum state for light clients, served as Merkle tiles named by
hash. Any CDN can cache them and any node can produce them; the client
checks every byte against a beacon-verified state root.

The name: light clients, and [Sunlight](https://sunlight.dev), the
Certificate Transparency log whose static, hash-addressed tiles inspired
this design.

ethlight is a URL scheme, not an export: nothing dumps the state into files.
Tiles are named by hash, so they never change and cache forever; whatever
answers the URLs is an origin. That can be a full node (built: reth with
the tile server in process), an RPC through `eth_getProof` (slow: many
proofs per tile), or a recording of an origin's responses in a bucket.
The client trusts none of them.

Design: [docs/design.md](docs/design.md). Status: the origin and a replay
demo run against mainnet; no CDN edge or browser client yet.

| Crate | What |
|---|---|
| `crates/tile` | Tile build, edge check, and reads through tiles |
| `crates/origin` | The tile server over any reth state provider |
| `crates/node` | `ethlight-node`: reth with the tile server in process |
| `crates/read` | `ethlight-read`: cold reads, with what each one cost |
| `crates/head` | The finalized head from recorded light-client objects, verified offline |
| `crates/demo` | `ethlight-demo`: replay recent blocks from a verified head |

## Replay demo

Mainnet blocks played forward in real time from a frozen node, every value
verified to a beacon-signed head.

```sh
# 1. Record a verified head from a beacon node: finalized block F.
ethlight-demo record https://lodestar-mainnet.chainsafe.io demo
# 2. Sync reth --minimal to exactly F, then stop.
reth node --chain mainnet --datadir data --minimal --debug.tip <F hash> --debug.terminate
# 3. Serve tiles from the frozen node (no consensus client: it stays at F).
ethlight-node node --chain mainnet --datadir data --minimal
# 4. Verify F, walk 100 blocks down by parentHash, replay one per 12 s.
ethlight-demo http://127.0.0.1:8547 demo <checkpoint> \
  0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045 \
  0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2:0
```

The checkpoint is the one `record` printed (the beacon node's finalized
checkpoint, taken on trust; pin your own for anything but a demo). The head is judged as of
when it was recorded, since its signatures don't expire. The origin serves
only the 256 blocks below the node's head, so `--back` can't exceed that.
On a freshly started node the first block takes ~40 s (reth computes the
window's trie changesets once); the clock starts after it, and later blocks
take 0.01–3.6 s.

Recorded run: head 26,460,850, blocks 26,460,750..=26,460,850. A Uniswap v3
pool's `slot0`, a v2 pair's reserves and a block builder's balance change
nearly every block; vitalik.eth's account costs 2 tiles a block once warm.
