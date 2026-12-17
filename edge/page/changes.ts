import { items, keccak } from "./client.ts";

/** Group changed accounts by the first ten bits of their trie keys. */
export function changes(bytes: Uint8Array, expected: string) {
  if (keccak(bytes) !== expected) throw new Error("Change list hash mismatch");
  const bins = new Uint32Array(1024);
  let count = 0;
  for (const entry of items(bytes)) {
    const fields = items(entry.raw);
    if (fields.length !== 6 || fields[0].body.length !== 20) throw new Error("Invalid change list entry");
    // Field 2 contains storage reads, which do not change state.
    if ([1, 3, 4, 5].some((i) => fields[i].body.length)) {
      bins[parseInt(keccak(fields[0].body).slice(0, 3), 16) >> 2]++;
      count++;
    }
  }
  return { bins, count, bytes: bytes.length };
}
