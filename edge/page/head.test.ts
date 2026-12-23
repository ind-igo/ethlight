import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { MAINNET, SEPOLIA, agreedCheckpoint, verifyCommittees, verifyHead, verifySigned } from "./head.ts";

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

// ---- Sepolia under Gloas: the signed header carries only a block hash -------

const gloas = (f: string) => new Uint8Array(readFileSync(new URL(`../../crates/head/tests/sepolia_gloas/${f}`, import.meta.url)));
const gloasCheckpoint = new TextDecoder().decode(gloas("checkpoint.txt")).trim().slice(2);
const edit = (bytes: Uint8Array, find: string, replace: string) => {
  const text = new TextDecoder().decode(bytes);
  if (!text.includes(find)) throw new Error(`tamper pattern ${find} not found`);
  return new TextEncoder().encode(text.replace(find, replace));
};

test("verifies recorded Sepolia Gloas finality and optimistic updates", () => {
  const committees = verifyCommittees(SEPOLIA, gloasCheckpoint, gloas("bootstrap.json"), gloas("updates.json"));
  expect(committees.checkpointSlot).toBe(11676960);

  const fin = verifySigned(committees, gloas("finality.json"), "finality");
  // The same hash crates/head derives from these files (block 12,229,182).
  expect(fin.hash).toBe("ab69c0558650b131d4739624f96ed4b7f60b5c71f3ee32e3e44404cf6a11f134");
  expect(fin.slot).toBe(11677024);
  expect(fin.block).toBeUndefined();
  expect(fin.participants).toBeGreaterThanOrEqual(342);

  const opt = verifySigned(committees, gloas("optimistic.json"), "optimistic");
  expect(opt.slot).toBe(11677109);
  expect(opt.hash).toBe(JSON.parse(new TextDecoder().decode(gloas("optimistic.json"))).data.attested_header.execution_block_hash.slice(2));
  expect(opt.participants).toBeGreaterThanOrEqual(342);
});

test("rejects tampered Sepolia Gloas hashes, signatures, and the wrong network", () => {
  const boot = gloas("bootstrap.json");
  const committees = verifyCommittees(SEPOLIA, gloasCheckpoint, boot, gloas("updates.json"));
  const opt = gloas("optimistic.json");
  const d = JSON.parse(new TextDecoder().decode(opt)).data;

  // 1. A different execution block hash under the same signed beacon header
  const hash: string = d.attested_header.execution_block_hash;
  expect(() => verifySigned(committees, edit(opt, hash, "0x" + "11".repeat(32)), "optimistic")).toThrow(/optimistic:.*execution block hash/);

  // 2. A different beacon header under the same signature
  const root: string = d.attested_header.beacon.state_root;
  expect(() => verifySigned(committees, edit(opt, root, "0x" + "22".repeat(32)), "optimistic")).toThrow(/optimistic:/);

  // 3. A tampered signature
  const sig: string = d.sync_aggregate.sync_committee_signature;
  expect(() => verifySigned(committees, edit(opt, sig.slice(0, 12), sig.slice(0, 11) + (sig[11] === "0" ? "1" : "0")), "optimistic")).toThrow(/optimistic:.*signature/);

  // 4. Mainnet's rules do not accept Sepolia's files
  expect(() => verifyCommittees(MAINNET, gloasCheckpoint, boot, gloas("updates.json"))).toThrow(/bootstrap:/);

  // 5. A checkpoint other than the trusted one
  expect(() => verifyCommittees(SEPOLIA, "33".repeat(32), boot, gloas("updates.json"))).toThrow(/bootstrap:/);
});

test("agrees on a checkpoint only when every beacon node lists it", () => {
  const at = (epoch: number, chain = "a") => ({
    finalized: { epoch: `${epoch}`, root: `${chain}${epoch}` },
    current_justified: { epoch: `${epoch + 1}`, root: `${chain}${epoch + 1}` },
  });
  expect(agreedCheckpoint([at(9)])).toBe("a9");
  expect(agreedCheckpoint([at(9), at(9)])).toBe("a9");
  // One node an epoch behind, in either order.
  expect(agreedCheckpoint([at(9), at(10)])).toBe("a10");
  expect(agreedCheckpoint([at(10), at(9)])).toBe("a10");
  expect(() => agreedCheckpoint([at(9), at(9, "b")])).toThrow(/disagree/);
  expect(() => agreedCheckpoint([at(9), at(12)])).toThrow(/disagree/);
});
