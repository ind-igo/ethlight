# ethlight

An Ethereum node that keeps up with the chain without running any transactions, and clients that
check everything it tells them.

**Live demo on Sepolia: [ethlight-sepolia.indigo.foo](https://ethlight-sepolia.indigo.foo)**

[![ethlight](edge/sepolia/og.png)](https://ethlight-sepolia.indigo.foo)

It exists to find out how cheap a useful Ethereum node can get. On Sepolia the answer is a 4 GB
server and a storage bucket, about $10–12 a month.

## How it works

1. **The node copies results instead of computing them.** Since the Glamsterdam upgrade, every
   block comes with a list of the accounts and storage slots it changed and their new values
   ([EIP-7928](https://eips.ethereum.org/EIPS/eip-7928)). The node writes those values into its copy
   of the state and checks that the result matches the state root in the block's header.
2. **The state lives in a storage bucket.** Any S3-compatible bucket works. A small local disk
   caches the busy parts, so the server needs no large SSD.
3. **State is served as Merkle tiles.** A tile is a small piece of the state tree, at most 16 KB,
   named by its hash. A tile never changes, so any CDN can cache it forever.
4. **The client trusts none of it.** It checks the sync committee's signatures on the block header,
   then every tile against that header. Contract calls run on your own machine, in the browser or
   in the local RPC server, over state checked the same way.

Tiles are inspired by [Sunlight](https://sunlight.dev), a Certificate Transparency log built the
same way.

## Try it

Open the [live demo](https://ethlight-sepolia.indigo.foo), or run a local JSON-RPC server that
verifies every answer before returning it. You need Rust, `curl` and `jq`:

```sh
# A recent finalized block to start from, from a beacon node we don't run
CHECKPOINT=$(curl -s https://ethereum-sepolia-beacon-api.publicnode.com/eth/v1/beacon/states/finalized/finality_checkpoints | jq -r .data.finalized.root)

cargo run --release -p ethlight-rpc -- --checkpoint "$CHECKPOINT"
```

Then point a wallet or tool at `http://127.0.0.1:8545`:

```sh
curl -s localhost:8545 -H 'content-type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"eth_getBalance","params":["0xfff9976782d46cc05630d1f6ebab18b2324d6b14","latest"]}'
```

It answers balances, storage, code, proofs, `eth_call`, gas estimates and block headers. It does
not serve transactions, receipts or logs. To send transactions, pass `--send-rpc <url>` and it
forwards them to that node.

## What it takes to run

Measured on the live Sepolia node over four days in December 2026:

| | Used | Rent |
|---|---|---|
| Memory | 2.8 GiB at peak | 4 GB |
| CPU | 6% of one core on average | 2 vCPU |
| Local SSD | 18 GB | 40 GB |
| Bucket | 183 GB, growing about 1.3 GB a day | |
| Traffic | about 3 TB a month, nearly all to and from the bucket | |

The $10–12 a month is an estimate from December 2026 prices for a budget VPS plus Cloudflare R2. The
bucket's growth adds about $0.70 to that every month. Pick a bucket without transfer fees, or one in
the same cloud region as the server.

## What to know first

- **It's experimental.** Nobody outside the project has reviewed it. Don't rely on it for real money.
- **Sepolia only.** Mainnet needs Glamsterdam, which hasn't activated there yet.
- **You still trust a starting point.** The client needs one recent finalized block from somewhere.
  The demo asks two public beacon nodes that we don't run. After that, it trusts that at least two
  thirds of the 512-member sync committee is honest, like any Ethereum light client.
- **The newest blocks are unsigned for a few seconds.** The demo shows them right away and marks them
  as awaiting a signature. The RPC server's `--strict-head` waits for the signatures.
- **It can fall behind.** About three times a day the node pauses for 5–10 minutes to save a
  checkpoint.
- **No history.** Only recent state is served.

## Run your own node

You need an S3-compatible bucket, a Sepolia beacon API and, once, a synced
[reth](https://github.com/paradigmxyz/reth) node to copy the starting state from. This part is still
rough; `--help` lists every option.

```sh
export ETHLIGHT_S3_ENDPOINT=... ETHLIGHT_S3_BUCKET=... ETHLIGHT_S3_REGION=auto
export ETHLIGHT_S3_ACCESS_KEY_ID=... ETHLIGHT_S3_SECRET_ACCESS_KEY=...

# 1. Copy the state out of a stopped reth node, then check every byte of the copy
cargo run --release -p ethlight --features reth-export -- export --reth-datadir <reth datadir>
cargo run --release -p ethlight -- verify

# 2. Follow the chain and serve it on port 8546 (CHECKPOINT as above)
cargo run --release -p ethlight -- serve --compact --network sepolia \
  --beacon https://lodestar-sepolia.chainsafe.io --checkpoint "$CHECKPOINT" --nvme-dir ./cache
```

## Layout

| Path | What |
|---|---|
| `crates/node` | `ethlight`: the node and its storage engine |
| `crates/rpc` | `ethlight-rpc`: the local, verifying JSON-RPC server |
| `crates/evm` | Verified contract calls and proofs over tiles, native and WebAssembly |
| `crates/head` | Block headers verified from beacon light-client updates |
| `crates/tile` | The tile format, its checks, and reads through tiles |
| `crates/read` | `ethlight-read`: one-off reads that report what each cost |
| `edge/` | The demo page and its deployment, and [merkletile.indigo.foo](https://merkletile.indigo.foo), an earlier explainer |

The design is in [docs/origin-spec.md](docs/origin-spec.md) (the node as built),
[docs/origin.md](docs/origin.md) (why it works this way) and [docs/design.md](docs/design.md) (the
tile format).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
