// In-browser beacon light-client verification via ethlight-head (helios-consensus-core)
// compiled to WebAssembly. Verifies bootstrap → period updates → finality update
// (BLS12-381 sync-committee signatures + SSZ Merkle proofs) from one checkpoint root.

import { unhex } from "./client.ts";

export type VerifiedHead = {
  number: number;
  hash: string;
  stateRoot: string;
  timestamp: number;
  participants: number;
  signedAt: number;
  slot: number;
  checkpointSlot: number;
  ms: number;
  bytes: number;
  cache: { bootstrap: string; updates: string; finality: string };
};

type HeadWasm = {
  memory: WebAssembly.Memory;
  alloc(len: number): number;
  dealloc(ptr: number, len: number): void;
  verify(cpPtr: number, bPtr: number, bLen: number, uPtr: number, uLen: number, fPtr: number, fLen: number): bigint;
};

// `helios-consensus-core` depends on `wasmtimer` (which references wasm-bindgen
// symbols in dead code never reached by `verify_bytes`). Trap if any were ever called.
const unusedImport = new Proxy<Record<string, () => never>>(
  {},
  {
    get: (_, name) => () => {
      throw new Error(`unexpected wasm import called: ${String(name)}`);
    },
  },
);
const IMPORTS = {
  __wbindgen_placeholder__: unusedImport,
  __wbindgen_externref_xform__: unusedImport,
};

let cachedWasm: Promise<HeadWasm> | null = null;

async function loadWasm(wasmBytes?: Uint8Array): Promise<HeadWasm> {
  if (wasmBytes) {
    const { instance } = await WebAssembly.instantiate(wasmBytes, IMPORTS);
    return instance.exports as unknown as HeadWasm;
  }
  if (!cachedWasm) {
    cachedWasm = (async () => {
      const res = await fetch("/head.wasm");
      if (!res.ok) throw new Error(`/head.wasm: HTTP ${res.status}`);
      const buf = await res.arrayBuffer();
      const { instance } = await WebAssembly.instantiate(buf, IMPORTS);
      return instance.exports as unknown as HeadWasm;
    })();
  }
  return cachedWasm;
}

/** Verify the finalized Ethereum execution head from a trusted beacon checkpoint
 *  and the three light-client JSON objects served at `/head/*`. */
export async function verifyHead(
  checkpoint: string,
  get: (path: string) => Promise<{ body: Uint8Array; cache: string }>,
  wasmBytes?: Uint8Array,
): Promise<VerifiedHead> {
  const cp = unhex(checkpoint);
  if (cp.length !== 32) throw new Error(`checkpoint must be 32 bytes, got ${cp.length}`);

  const [wasm, boot, upd, fin] = await Promise.all([
    loadWasm(wasmBytes),
    get("/head/bootstrap.json"),
    get("/head/updates.json"),
    get("/head/finality.json"),
  ]);

  const allocs: [number, number][] = [];
  const put = (src: Uint8Array) => {
    const len = src.length;
    const ptr = len ? wasm.alloc(len) : 0;
    if (len) {
      new Uint8Array(wasm.memory.buffer, ptr, len).set(src);
      allocs.push([ptr, len]);
    }
    return ptr;
  };

  let outPtr = 0;
  let outLen = 0;
  try {
    const cpPtr = put(cp);
    const bPtr = put(boot.body);
    const uPtr = put(upd.body);
    const fPtr = put(fin.body);

    const t0 = performance.now();
    const packed = wasm.verify(cpPtr, bPtr, boot.body.length, uPtr, upd.body.length, fPtr, fin.body.length);
    const ms = performance.now() - t0;

    outPtr = Number(packed >> 32n);
    outLen = Number(packed & 0xffffffffn);
    const text = new TextDecoder().decode(new Uint8Array(wasm.memory.buffer, outPtr, outLen));
    const parsed = JSON.parse(text) as { ok?: Omit<VerifiedHead, "ms" | "bytes" | "cache">; err?: string };
    if (parsed.err || !parsed.ok) throw new Error(parsed.err ?? "beacon verification failed");

    return {
      ...parsed.ok,
      ms,
      bytes: boot.body.length + upd.body.length + fin.body.length,
      cache: { bootstrap: boot.cache, updates: upd.cache, finality: fin.cache },
    };
  } finally {
    if (outPtr && outLen) wasm.dealloc(outPtr, outLen);
    for (const [ptr, len] of allocs) wasm.dealloc(ptr, len);
  }
}
