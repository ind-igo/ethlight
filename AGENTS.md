# AGENTS.md

## Deploying the Sepolia origin

Everything live is declared in `edge/sepolia.alchemy.run.ts`: the Cloudflare tunnel, DNS record,
cache rules and R2 bucket, and the Kubernetes workloads on fafo-0. It must only be changed through
Alchemy, with one command run from a developer machine:

    edge/scripts/deploy-sepolia.sh

- Never change the live deployment with `kubectl apply`/`edit`/`set`/`patch`/`scale`, the
  Cloudflare dashboard or the `cf` CLI. Change the stack file and deploy. Read-only commands are
  fine. Hand-applied resources are a bug: Alchemy loses track of them.
- The script deploys the committed `HEAD`, so commit first.
- The page (`/`, `/app.js`, `/evm.wasm`, `/og.png`) is served by the Worker `ethlight-sepolia-page` from the
  files in `edge/sepolia`, not by the node: rebuild them with `bun run page:sepolia` in `edge/`
  and commit them before deploying. A deploy restarts the node only when the node's own sources
  (`crates/`, `Cargo.*`, `.cargo/`, `Containerfile`) changed; a page-only deploy leaves it running.
- fafo-0 is on a private tailnet. Do not connect CI or any other outside service to it.
- fafo-0 has 7.7 GB of RAM, no swap and other workloads: cap the memory of anything you run there.
- The node's S3 key pair is read from `edge/.env` (git-ignored) at deploy time. It belongs to the
  API token `ethlight-sepolia-s3`, which reaches only the `ethlight-sepolia` bucket and was made
  with `cf accounts tokens create`: the Alchemy login cannot create API tokens.
- `edge/alchemy.run.ts` (stack `ethlight`: `merkletile.indigo.foo`, `ethlight-load`, the
  `ethlight-origin` bucket) is merkletile, the v1 of this project. It is kept: do not treat it as
  a leftover.
