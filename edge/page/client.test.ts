// Run against a capture: ETHLIGHT_CAPTURE=~/reth/capture bun test page
import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { chain, Client, header, keccak, tile, unhex } from "./client.ts";

const dir = process.env.ETHLIGHT_CAPTURE;
const data = JSON.parse(readFileSync(new URL("../public/data.json", import.meta.url), "utf8"));
const file = (p: string) => new Uint8Array(readFileSync(`${dir}${p.split("?")[0]}`));

test.skipIf(!dir)("checks the recorded chain and reads the values the Rust client read", async () => {
  const blocks = await chain(data.hashes, data.head, async (h) => file(`/v1/h/${h}`));
  expect(blocks.length).toBe(101);
  expect(blocks.at(-1)!.number).toBe(26460850);
  const c = new Client(async (p) => ({ body: file(p), cache: "FILE" }));
  const b = blocks.at(-1)!;
  expect((await c.key(b, "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2")).value).toBe("2131513147262708767747548 wei, nonce 1");
  const usdc = await c.key(b, "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48:0x3c2304a4bd8ffa93cccd3b8e4c28dbcd5c94236b1a7b40e3dc80ba6953b4cc7a");
  expect(usdc.value).toBe("0x17eb44a061c0");
  expect((await c.key(b, "0xb3c77af386d7a3f39fe30b9c3822afd233a87305")).value).toBe("13303685798697000 wei, nonce 31");
});

test.skipIf(!dir)("refuses a changed header or tile", () => {
  const h = file(`/v1/h/${data.head}`);
  h[40] ^= 1;
  expect(() => header(h, data.head)).toThrow();
  const root = "f051ece36f51c97966793af115402506cf1a20c1f652f303b4d1095000271af3";
  const t = file(`/v1/a/-/${root}`);
  expect(tile(t, root).length).toBeGreaterThan(1);
  // A changed later node is harmless: nodes are only ever used by their hash.
  t[10] ^= 1;
  expect(() => tile(t, root)).toThrow();
});

test("keccak matches a known vector", () => {
  expect(keccak(unhex(""))).toBe("c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470");
});
