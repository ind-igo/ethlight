// Run against a capture: ETHLIGHT_CAPTURE=~/reth/capture bun test page
import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { chain, Client, header, keccak, tile, unhex } from "./client.ts";
import { verifyHead } from "./head.ts";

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

test("verifies the recorded beacon head in WebAssembly and rejects tampering", async () => {
  const wasm = new Uint8Array(readFileSync(new URL("../public/head.wasm", import.meta.url)));
  const fixture = (p: string) => new Uint8Array(readFileSync(new URL(`../../crates/head/tests/data/${p.split("/").at(-1)}`, import.meta.url)));
  const checkpoint = "1d68d87a9d6cb312fd980bfc7c61491b4750145f0b2b69b051808269a2d4f7e5";
  const head = await verifyHead(checkpoint, async (p) => ({ body: fixture(p), cache: "FIXTURE" }), wasm);
  expect(head.number).toBe(26460850);
  expect(head.hash).toBe("1a3af4310056f7f82d94e70ea593d6971752c676a94555faff4394e6998a7339");
  expect(head.stateRoot).toBe("f051ece36f51c97966793af115402506cf1a20c1f652f303b4d1095000271af3");
  expect(head.participants).toBe(512);

  // Wrong checkpoint must fail
  await expect(verifyHead("11".repeat(32), async (p) => ({ body: fixture(p), cache: "FIXTURE" }), wasm)).rejects.toThrow(/bootstrap:/);

  // Tampered BLS signature must fail
  await expect(
    verifyHead(
      checkpoint,
      async (p) => {
        let body = fixture(p);
        if (p.endsWith("finality.json")) {
          body = new TextEncoder().encode(new TextDecoder().decode(body).replace("0x89df6dad", "0x89df6dae"));
        }
        return { body, cache: "FIXTURE" };
      },
      wasm,
    ),
  ).rejects.toThrow(/finality:/);
});
