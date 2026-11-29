// Cloudflare infrastructure for the live `ethlight-bal` Sepolia origin:
//   - Private R2 bucket (`ethlight-bal-sepolia`) for finalized pack files & checkpoints
//   - Proxied A/AAAA DNS records (`bal-sepolia.indigo.foo`) pointing at `fafo-0`
//
// Note: Cloudflare OAuth tokens used by `alchemy profile` cannot mint API tokens
// via `/accounts/*/tokens` or `/user/tokens`. Create a bucket-scoped R2 S3 API
// token (Object Read & Write on `ethlight-bal-sepolia`) in the Cloudflare
// Dashboard (or use an account API token with `API Tokens > Write`), then place
// `ETHLIGHT_S3_ENDPOINT`, `ETHLIGHT_S3_BUCKET`, `ETHLIGHT_S3_REGION=auto`,
// `AWS_ACCESS_KEY_ID`, and `AWS_SECRET_ACCESS_KEY` into
// `fafo-0:~/secrets/ethlight-bal-sepolia.env`.
//
// Deploy: `bun alchemy deploy -c bal.alchemy.run.ts`
import * as Alchemy from "alchemy";
import * as Output from "alchemy/Output";
import * as Cloudflare from "@alchemy.run/cloudflare";
import * as Effect from "effect/Effect";

const ZONE = "indigo.foo";
const ZONE_ID = "1e180675d82830609be196cf4504da2b";
const BAL_HOST = `bal-sepolia.${ZONE}`;
const ORIGIN_IPV4 = "5.78.124.19";
const ORIGIN_IPV6 = "2a01:4ff:1f0:c7d8::1";

export default Alchemy.Stack(
  "ethlight-bal",
  { providers: Cloudflare.providers(), state: Cloudflare.state() },
  Effect.gen(function* () {
    const { accountId } = yield* yield* Cloudflare.CloudflareEnvironment;

    // Durable Tier-2 pack store for finalized state & checkpoints (private; S3 SigV4 only).
    const bucket = yield* Cloudflare.R2.Bucket("BalSepolia", {
      name: "ethlight-bal-sepolia",
    });

    // Proxied DNS records for `bal-sepolia.indigo.foo` -> `fafo-0` (Caddy TLS -> ethlight-bal).
    yield* Cloudflare.DNS.Record("BalSepoliaA", {
      zoneId: ZONE_ID,
      name: BAL_HOST,
      type: "A",
      content: ORIGIN_IPV4,
      proxied: true,
    });

    yield* Cloudflare.DNS.Record("BalSepoliaAAAA", {
      zoneId: ZONE_ID,
      name: BAL_HOST,
      type: "AAAA",
      content: ORIGIN_IPV6,
      proxied: true,
    });

    const endpoint = Output.map(bucket.jurisdiction, (j) =>
      j === "default"
        ? `https://${accountId}.r2.cloudflarestorage.com`
        : `https://${accountId}.${j}.r2.cloudflarestorage.com`,
    );

    return {
      host: `https://${BAL_HOST}`,
      bucketName: bucket.bucketName,
      endpoint,
      region: "auto",
      r2TokensUrl: `https://dash.cloudflare.com/${accountId}/r2/api-tokens`,
    };
  }),
);
