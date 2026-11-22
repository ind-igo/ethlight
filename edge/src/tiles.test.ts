import { expect, test } from "bun:test";
import { readdirSync, readFileSync } from "node:fs";
import { named } from "./tiles.ts";

// Run against a capture: ETHLIGHT_CAPTURE=~/reth/capture bun test
const dir = process.env.ETHLIGHT_CAPTURE;

test.skipIf(!dir)("accepts captured tiles and headers, rejects altered ones", () => {
  const root = readdirSync(`${dir}/v1/a/-`)[0];
  const tile = new Uint8Array(readFileSync(`${dir}/v1/a/-/${root}`));
  expect(named("a", root, tile)).toBe(true);
  const header = readdirSync(`${dir}/v1/h`)[0];
  expect(named("h", header, new Uint8Array(readFileSync(`${dir}/v1/h/${header}`)))).toBe(true);
  const bad = tile.slice();
  bad[10] ^= 1;
  expect(named("a", root, bad)).toBe(false);
  expect(named("a", root, tile.subarray(0, tile.length - 1))).toBe(false);
  expect(named("h", header, tile)).toBe(false);
});
