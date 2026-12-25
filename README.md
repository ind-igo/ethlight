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

Design: [docs/design.md](docs/design.md), [docs/origin.md](docs/origin.md), and [docs/origin-spec.md](docs/origin-spec.md).

| Crate / Dir | What |
|---|---|
| `crates/tile` | Tile build, edge check, and reads through tiles |
| `crates/head` | Verified execution heads from beacon light-client updates and Gloas envelopes |
| `crates/evm` | `ethlight-evm`: sans-I/O verified EVM (`evm2`) and EIP-1186 proof engine over tiles (native + WASM) |
| `crates/rpc` | `ethlight-rpc`: local verified Ethereum JSON-RPC server (`eth_call`, `eth_estimateGas`, `eth_getProof`, …) |
| `crates/node` | `ethlight`: execution-free state origin and tiered NVMe + S3 storage engine |
| `crates/read` | `ethlight-read`: cold reads over HTTP, with what each one cost |
| `edge/` | Browser light-client UIs (`ethlight-sepolia.indigo.foo` live origin + WASM `eth_call`, `merkletile.indigo.foo` explainer) + IaC |

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
