// The demo's Cloudflare side: the recorded origin (R2), the edge Worker in
// front of it, and the load generator. `bun alchemy deploy`.
import * as Alchemy from "alchemy";
import * as Cloudflare from "@alchemy.run/cloudflare";
import * as Config from "effect/Config";
import * as Effect from "effect/Effect";
import type { Lane, Run } from "./src/load.ts";

const ZONE = "indigo.foo";
const ZONE_ID = "1e180675d82830609be196cf4504da2b";
const ORIGIN = `ethlight-origin.${ZONE}`;

export default Alchemy.Stack(
  "ethlight",
  { providers: Cloudflare.providers(), state: Cloudflare.state() },
  Effect.gen(function* () {
    // The simulated node: a recording of a reth origin's responses.
    const bucket = yield* Cloudflare.R2.Bucket("Origin", { domains: [{ name: ORIGIN, zone: ZONE }] });

    const tiles = yield* Cloudflare.Worker("Tiles", {
      main: "./src/tiles.ts",
      domain: `merkletile.${ZONE}`,
      assets: "./public",
      env: { ORIGIN: `https://${ORIGIN}` },
    });

    const load = yield* Cloudflare.Worker("Load", {
      main: "./src/load.ts",
      domain: `ethlight-load.${ZONE}`,
      // A running test should pick up a fix at once, not within 5 minutes.
      codeUpdateStrategy: { mode: "immediate" },
      // A lane of 50 readers makes ~700 requests per block.
      limits: { subrequests: 5000 },
      env: {
        BUCKET: bucket,
        TILES: tiles.url,
        RUN: Cloudflare.DurableObject<Run>("Run"),
        LANE: Cloudflare.DurableObject<Lane>("Lane"),
        ADMIN_TOKEN: Config.Redacted("ADMIN_TOKEN"),
      },
    });

    // Misses at every location go through one upper tier near the bucket.
    yield* Cloudflare.Cache.SmartTieredCache("TieredCache", { zoneId: ZONE_ID });

    return { tiles: tiles.url, load: load.url, origin: `https://${ORIGIN}` };
  }),
);
