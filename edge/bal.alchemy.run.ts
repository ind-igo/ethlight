// Cloudflare infrastructure for the live `ethlight-bal` Sepolia origin:
//   - Private R2 bucket (`ethlight-bal-sepolia`) for finalized pack files & checkpoints
//   - Cloudflare Tunnel (`ethlight-bal-sepolia`) forwarding `bal-sepolia.indigo.foo` -> `http://127.0.0.1:8546`
//     (keeps `fafo-0` UFW 100% closed / Tailscale-only, zero public ports exposed)
//   - Proxied CNAME record (`bal-sepolia.indigo.foo` -> `<tunnelId>.cfargotunnel.com`)
//
// Deploy: `bun alchemy deploy -c bal.alchemy.run.ts`
import * as Alchemy from "alchemy";
import * as Output from "alchemy/Output";
import * as Cloudflare from "@alchemy.run/cloudflare";
import * as Effect from "effect/Effect";
import * as Redacted from "effect/Redacted";
import { chmodSync, writeFileSync } from "node:fs";

const ZONE = "indigo.foo";
const ZONE_ID = "1e180675d82830609be196cf4504da2b";
const BAL_HOST = `bal-sepolia.${ZONE}`;

export default Alchemy.Stack(
  "ethlight-bal",
  { providers: Cloudflare.providers(), state: Cloudflare.state() },
  Effect.gen(function* () {
    const { accountId } = yield* yield* Cloudflare.CloudflareEnvironment;

    // Durable Tier-2 pack store for finalized state & checkpoints (private; S3 SigV4 only).
    const bucket = yield* Cloudflare.R2.Bucket("BalSepolia", {
      name: "ethlight-bal-sepolia",
    });

    // Zero-open-port Cloudflare Tunnel terminating TLS at Cloudflare Edge -> 127.0.0.1:8546.
    const tunnel = yield* Cloudflare.Tunnel.Tunnel("BalSepoliaTunnel", {
      name: "ethlight-bal-sepolia",
      ingress: [
        { hostname: BAL_HOST, service: "http://127.0.0.1:8546" },
        { service: "http_status:404" },
      ],
    });

    // Proxied CNAME routing `bal-sepolia.indigo.foo` through the tunnel.
    yield* Cloudflare.DNS.Record("BalSepoliaCname", {
      zoneId: ZONE_ID,
      name: BAL_HOST,
      type: "CNAME",
      content: Output.map(tunnel.tunnelId, (id) => `${id}.cfargotunnel.com`),
      proxied: true,
    });

    // Cloudflare Cache Rules: cache extensionless `/v1/*` immutable tiles/headers/code/BALs
    // and `/head/*` light-client responses respecting origin `Cache-Control` ($0/req plain CDN).
    const zone = Cloudflare.Zone.Zone.lookup({ zoneId: ZONE_ID });
    yield* Cloudflare.Ruleset.Ruleset("BalSepoliaCacheRules", {
      zone,
      phase: "http_request_cache_settings",
      description: "Cache immutable ethlight-bal /v1/* tiles and /head/* responses",
      rules: [
        {
          description: "Cache immutable /v1/* tiles, headers, bytecodes, and BALs",
          expression: `(http.host eq "${BAL_HOST}" and starts_with(http.request.uri.path, "/v1/"))`,
          action: "set_cache_settings",
          actionParameters: {
            cache: true,
            edgeTtl: { mode: "respect_origin" },
            browserTtl: { mode: "respect_origin" },
          },
        },
        {
          description: "Cache /head/* light-client responses respecting origin Cache-Control",
          expression: `(http.host eq "${BAL_HOST}" and starts_with(http.request.uri.path, "/head/"))`,
          action: "set_cache_settings",
          actionParameters: {
            cache: true,
            edgeTtl: { mode: "respect_origin" },
            browserTtl: { mode: "respect_origin" },
          },
        },
      ],
    });

    const endpoint = Output.map(bucket.jurisdiction, (j) =>
      j === "default"
        ? `https://${accountId}.r2.cloudflarestorage.com`
        : `https://${accountId}.${j}.r2.cloudflarestorage.com`,
    );

    const tokenOutPath = process.env.ETHLIGHT_TUNNEL_TOKEN_OUT;
    const tunnelTokenWritten = Output.map(tunnel.token, (tok) => {
      if (tokenOutPath) {
        writeFileSync(tokenOutPath, `TUNNEL_TOKEN=${Redacted.value(tok)}\n`, { mode: 0o600 });
        chmodSync(tokenOutPath, 0o600);
        return tokenOutPath;
      }
      return "";
    });

    return {
      host: `https://${BAL_HOST}`,
      bucketName: bucket.bucketName,
      endpoint,
      region: "auto",
      tunnelId: tunnel.tunnelId,
      tunnelTokenWritten,
      r2TokensUrl: `https://dash.cloudflare.com/${accountId}/r2/api-tokens`,
    };
  }),
);
