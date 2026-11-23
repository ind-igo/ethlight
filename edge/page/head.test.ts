import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { verifyHead } from "./head.ts";

const checkpoint = "1d68d87a9d6cb312fd980bfc7c61491b4750145f0b2b69b051808269a2d4f7e5";
const fixture = (p: string) => new Uint8Array(readFileSync(new URL(`../../crates/head/tests/data/${p.split("/").at(-1)}`, import.meta.url)));
const load = async (p: string) => ({ body: fixture(p), cache: "FIXTURE" });

test("verifies the recorded mainnet beacon head from checkpoint", async () => {
  const head = await verifyHead(checkpoint, load);
  expect(head.number).toBe(26460850);
  expect(head.hash).toBe("1a3af4310056f7f82d94e70ea593d6971752c676a94555faff4394e6998a7339");
  expect(head.stateRoot).toBe("f051ece36f51c97966793af115402506cf1a20c1f652f303b4d1095000271af3");
  expect(head.participants).toBe(512);
  expect(head.slot).toBe(15700704);
  expect(head.checkpointSlot).toBe(15700640);
});

test("rejects tampered beacon proofs, signatures, and quorums", async () => {
  const tamper = (file: string, find: string, replace: string) => async (p: string) => {
    let body = fixture(p);
    if (p.endsWith(file)) {
      const text = new TextDecoder().decode(body);
      const next = text.replace(find, replace);
      if (next === text) throw new Error(`tamper pattern not found in ${file}`);
      body = new TextEncoder().encode(next);
    }
    return { body, cache: "FIXTURE" };
  };

  // 1. Wrong checkpoint
  await expect(verifyHead("11".repeat(32), load)).rejects.toThrow(/bootstrap:/);

  // 2. Tampered sync committee pubkey in bootstrap
  await expect(verifyHead(checkpoint, tamper("bootstrap.json", "0xb7266a98", "0xb7266a99"))).rejects.toThrow(/bootstrap:/);

  // 3. Tampered execution state_root in finality
  await expect(
    verifyHead(
      checkpoint,
      tamper(
        "finality.json",
        "f051ece36f51c97966793af115402506cf1a20c1f652f303b4d1095000271af3",
        "f051ece36f51c97966793af115402506cf1a20c1f652f303b4d1095000271af4",
      ),
    ),
  ).rejects.toThrow(/finality:.*execution/);

  // 4. Tampered finality Merkle branch
  await expect(verifyHead(checkpoint, tamper("finality.json", "0x977c0700", "0x977c0701"))).rejects.toThrow(/finality:.*finality/);

  // 5. Tampered BLS aggregate signature
  await expect(verifyHead(checkpoint, tamper("finality.json", "0x89df6dad", "0x89df6dae"))).rejects.toThrow(/finality:.*signature/);

  // 6. Insufficient sync committee quorum (< 2/3)
  await expect(
    verifyHead(
      checkpoint,
      tamper(
        "finality.json",
        "0xffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "0x0000000000000000000000000000000000000000000000000000000000000000ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
      ),
    ),
  ).rejects.toThrow(/under two thirds/);

  // 7. Single signer bit flipped (511/512 -> exercises aggregate_pubkey - missing branch)
  await expect(
    verifyHead(
      checkpoint,
      tamper(
        "finality.json",
        "0xffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "0xfeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
      ),
    ),
  ).rejects.toThrow(/finality:.*signature/);
});
