import { expect, test } from "bun:test";
import { changes } from "./changes.ts";
import { keccak, unhex } from "./client.ts";
import envelope from "../../crates/head/tests/sepolia_gloas/envelope.json";

test("Sepolia change list excludes read-only accounts and checks the header commitment", () => {
  const bytes = unhex(envelope.data.message.payload.block_access_list);
  const hash = keccak(bytes);
  const result = changes(bytes, hash);
  expect(result.count).toBe(202);
  expect(result.bins.reduce((a, b) => a + b)).toBe(result.count);
  bytes[10] ^= 1;
  expect(() => changes(bytes, hash)).toThrow("hash mismatch");
});
