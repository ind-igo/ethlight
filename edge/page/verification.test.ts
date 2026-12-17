import { expect, test } from "bun:test";
import { verification } from "./verification.ts";

const chain = Array.from({ length: 4 }, (_, number) => ({
  number,
  hash: String(number),
  parent: String(number - 1),
  timestamp: 0,
  stateRoot: "",
}));
const headers = new Map(chain.map((b) => [b.hash, b]));
const [finalized, first, second, tip] = chain;

test("a stationary tip and its history update as committee signatures arrive", () => {
  expect(verification(tip, first, finalized, headers, 2, "")).toMatchObject({
    state: "pending",
    ahead: 2,
    verified: 1,
    finalized: 0,
  });
  expect(verification(second, first, finalized, headers, 1, "").state).toBe("pending");
  expect(verification(second, second, finalized, headers, 0, "").state).toBe("verified");
  expect(verification(second, tip, finalized, headers, undefined, "").state).toBe("verified");
  expect(verification(first, tip, second, headers, undefined, "").state).toBe("finalized");
});

test("neither a competing block nor a failed signature check gets a green status", () => {
  expect(verification({ ...first, hash: "fork" }, tip, second, headers, undefined, "").state).toBe("unknown");
  expect(verification(tip, tip, finalized, headers, 0, "Signature failed")).toEqual({
    state: "unknown",
    text: "Signature failed",
  });
});
