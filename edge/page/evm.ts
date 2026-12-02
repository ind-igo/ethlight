// Browser WASM wrapper around `crates/evm` (`ethlight-evm` compiled to wasm32-unknown-unknown),
// plus a compact `cast call`-style ABI encoder/decoder (`fn(types)(returnType) args...` or raw `0x` hex).

import { keccak_256 } from "@noble/hashes/sha3.js";
import { hex, unhex } from "./client.ts";

export type EvmFetchStep = {
  kind: "header" | "account_tile" | "storage_tile" | "bytecode";
  path: string;
  label: string;
  source: "local" | "edge" | "origin";
  bytes: number;
};

export type EvmCallResult = {
  outputHex: string;
  decoded?: string;
  gasUsed: number;
  reverted: boolean;
  revertReason?: string;
  haltReason?: string;
  steps: EvmFetchStep[];
  wasmLoadedBytes: number;
};

type WasmExports = {
  memory: WebAssembly.Memory;
  evm_alloc(len: number): number;
  evm_free(ptr: number, cap: number): void;
  evm_reset(): void;
  evm_last_error(): bigint;
  evm_ingest_tile(hashPtr: number, tilePtr: number, tileLen: number): number;
  evm_ingest_code(hashPtr: number, codePtr: number, codeLen: number): number;
  evm_ingest_header(hashPtr: number, hdrPtr: number, hdrLen: number): number;
  evm_step_json(reqPtr: number, reqLen: number, outDescPtr: number): number;
};

type WasmNeed =
  | { kind: "account_tile"; path: string; prefix: string; hash: string }
  | { kind: "storage_tile"; path: string; owner: string; prefix: string; hash: string }
  | { kind: "bytecode"; path: string; code_hash: string }
  | { kind: "header"; path: string; block_hash: string };

type WasmStepResponse =
  | { status: "need"; needs: WasmNeed[] }
  | {
      status: "call_ready";
      output: string;
      gasUsed: number;
      reverted: boolean;
      revertReason?: string;
      haltReason?: string;
    }
  | { status: "error"; message: string; data?: string };

const isEdgeHit = (c: string) => c === "HIT" || c === "STALE" || c === "REVALIDATED";

export class WasmEvmClient {
  private instancePromise?: Promise<{ exports: WasmExports; byteLength: number }>;
  private readonly get: (path: string) => Promise<{ body: Uint8Array; cache: string }>;
  private readonly wasmUrl: string;
  /** Remember `/v1/*` paths fetched during this tab session so repeat calls can show cached hops. */
  private readonly seenMeta = new Map<string, { bytes: number }>();

  constructor(
    get: (path: string) => Promise<{ body: Uint8Array; cache: string }>,
    wasmUrl = "/evm.wasm",
  ) {
    this.get = get;
    this.wasmUrl = wasmUrl;
  }

  /** Instantiate from raw `.wasm` bytes directly (used in `bun test`). */
  static async fromBytes(
    wasmBytes: Uint8Array,
    get: (path: string) => Promise<{ body: Uint8Array; cache: string }>,
  ): Promise<WasmEvmClient> {
    const c = new WasmEvmClient(get);
    c.instancePromise = WebAssembly.instantiate(wasmBytes, {}).then((res) => ({
      exports: res.instance.exports as unknown as WasmExports,
      byteLength: wasmBytes.byteLength,
    }));
    await c.instancePromise;
    return c;
  }

  private load(): Promise<{ exports: WasmExports; byteLength: number }> {
    if (!this.instancePromise) {
      this.instancePromise = (async () => {
        const res = await fetch(this.wasmUrl);
        if (!res.ok) throw new Error(`${this.wasmUrl}: HTTP ${res.status}`);
        const buf = await res.arrayBuffer();
        const mod = await WebAssembly.instantiate(buf, {});
        return {
          exports: mod.instance.exports as unknown as WasmExports,
          byteLength: buf.byteLength,
        };
      })();
    }
    return this.instancePromise;
  }

  private readLastError(ex: WasmExports): string {
    const packed = ex.evm_last_error();
    const ptr = Number(packed >> 32n);
    const len = Number(packed & 0xffff_ffffn);
    if (!ptr || !len) return "verification error";
    return new TextDecoder().decode(new Uint8Array(ex.memory.buffer, ptr, len));
  }

  private withBytes<R>(ex: WasmExports, data: Uint8Array, fn: (ptr: number) => R): R {
    const ptr = ex.evm_alloc(data.length || 1);
    try {
      if (data.length) new Uint8Array(ex.memory.buffer, ptr, data.length).set(data);
      return fn(ptr);
    } finally {
      ex.evm_free(ptr, data.length || 1);
    }
  }

  private ingestNeed(ex: WasmExports, need: WasmNeed, raw: Uint8Array) {
    if (need.kind === "account_tile" || need.kind === "storage_tile") {
      const h = unhex(need.hash);
      const rc = this.withBytes(ex, h, (hp) =>
        this.withBytes(ex, raw, (tp) => ex.evm_ingest_tile(hp, tp, raw.length)),
      );
      if (rc < 0) throw new Error(this.readLastError(ex));
    } else if (need.kind === "bytecode") {
      const h = unhex(need.code_hash);
      const rc = this.withBytes(ex, h, (hp) =>
        this.withBytes(ex, raw, (cp) => ex.evm_ingest_code(hp, cp, raw.length)),
      );
      if (rc < 0) throw new Error(this.readLastError(ex));
    } else {
      const h = unhex(need.block_hash);
      const rc = this.withBytes(ex, h, (hp) =>
        this.withBytes(ex, raw, (hp2) => ex.evm_ingest_header(hp, hp2, raw.length)),
      );
      if (rc < 0) throw new Error(this.readLastError(ex));
    }
  }

  private stepJson(ex: WasmExports, payload: unknown): WasmStepResponse {
    const reqBytes = new TextEncoder().encode(JSON.stringify(payload));
    const descPtr = ex.evm_alloc(12);
    try {
      const rc = this.withBytes(ex, reqBytes, (rp) => ex.evm_step_json(rp, reqBytes.length, descPtr));
      if (rc < 0) throw new Error(this.readLastError(ex));
      const view = new DataView(ex.memory.buffer, descPtr, 12);
      const outPtr = view.getUint32(0, true);
      const outLen = view.getUint32(4, true);
      const outCap = view.getUint32(8, true);
      try {
        const jsonText = new TextDecoder().decode(new Uint8Array(ex.memory.buffer, outPtr, outLen));
        return JSON.parse(jsonText) as WasmStepResponse;
      } finally {
        ex.evm_free(outPtr, outCap);
      }
    } finally {
      ex.evm_free(descPtr, 12);
    }
  }

  /** Execute a verified `eth_call` at `blockHash` (`chainId = 11155111` by default). */
  async call(
    blockHash: string,
    tx: { to: string; data: string; from?: string; value?: string },
    returnType?: string,
    chainId = 11_155_111,
  ): Promise<EvmCallResult> {
    let loadedBefore = Boolean(this.instancePromise);
    const { exports: ex, byteLength } = await this.load();
    const wasmLoadedBytes = loadedBefore ? 0 : byteLength;

    const normalizedBlock = blockHash.startsWith("0x") ? blockHash : `0x${blockHash}`;
    const steps: EvmFetchStep[] = [];

    try {
      for (let round = 0; round < 256; round++) {
        const resp = this.stepJson(ex, {
          op: "call",
          chainId,
          blockHash: normalizedBlock,
          tx,
        });

        if (resp.status === "error") {
          throw new Error(resp.message);
        }
        if (resp.status === "call_ready") {
          const decoded =
            !resp.reverted && returnType ? decodeReturnValue(returnType, resp.output) : undefined;
          return {
            outputHex: resp.output,
            decoded,
            gasUsed: resp.gasUsed,
            reverted: resp.reverted,
            revertReason: resp.revertReason,
            haltReason: resp.haltReason,
            steps,
            wasmLoadedBytes,
          };
        }

        const fetchedRound = await Promise.all(
          resp.needs.map(async (need) => {
            const got = await this.get(need.path);
            return { need, body: got.body, cache: got.cache };
          }),
        );

        for (const { need, body, cache } of fetchedRound) {
          this.ingestNeed(ex, need, body);
          this.seenMeta.set(need.path, { bytes: body.length });
          const source = cache === "BROWSER" ? "local" : isEdgeHit(cache) ? "edge" : "origin";
          const label =
            need.kind === "header"
              ? "header"
              : need.kind === "bytecode"
                ? "bytecode"
                : need.kind === "account_tile"
                  ? need.prefix === "-"
                    ? "acct root"
                    : `acct ${need.prefix}`
                  : need.prefix === "-"
                    ? "stor root"
                    : `stor ${need.prefix}`;
          steps.push({ kind: need.kind, path: need.path, label, source, bytes: body.length });
        }
      }
    } catch (e) {
      if (e instanceof WebAssembly.RuntimeError) {
        // Re-instantiate cleanly on next call if a deep contract call trapped WASM stack/unreachable.
        this.instancePromise = undefined;
        this.seenMeta.clear();
      }
      throw e;
    }
    throw new Error("Exceeded 256 tile/bytecode fetch rounds");
  }
}

// ---- Lightweight `cast call`-style ABI parser (`fn(t1,t2)(ret) arg1 arg2` or `0x...`) ----

export type ParsedCallSpec = {
  to: string;
  data: string;
  signature?: string;
  returnType?: string;
};

/** Parse `<to>` and `<callExpr>` where `callExpr` is either `0x...` calldata or
 *  a Solidity signature like `balanceOf(address)(uint256) 0xd8da...` / `symbol()(string)`. */
export function parseCallInput(toInput: string, callInput: string): ParsedCallSpec {
  const to = toInput.trim().toLowerCase();
  if (!/^0x[0-9a-f]{40}$/.test(to)) {
    throw new Error("Contract address must be 0x followed by 40 hex characters.");
  }
  const trimmed = callInput.trim();
  if (!trimmed || trimmed === "0x") {
    return { to, data: "0x" };
  }
  if (/^0x[0-9a-fA-F]*$/.test(trimmed)) {
    if (trimmed.length % 2 !== 0) throw new Error("Hex calldata must have an even number of hex digits.");
    return { to, data: trimmed.toLowerCase() };
  }

  // Match `name(argTypes)` optionally followed by `(retType)` and whitespace-separated args.
  const m = /^([a-zA-Z_$][a-zA-Z0-9_$]*)\(([^)]*)\)(?:\(([^)]*)\))?(?:\s+(.*))?$/.exec(trimmed);
  if (!m) {
    throw new Error(
      'Give either 0x calldata or a function signature like `balanceOf(address)(uint256) 0xd8dA…`.',
    );
  }
  const [, fnName, rawParamTypes, rawRetType, rawArgsRest] = m;
  const paramTypes = rawParamTypes
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const canonicalSig = `${fnName}(${paramTypes.join(",")})`;
  const selector = hex(keccak_256(new TextEncoder().encode(canonicalSig)).subarray(0, 4));

  const argTokens = rawArgsRest ? rawArgsRest.trim().split(/\s+/).filter(Boolean) : [];
  if (argTokens.length !== paramTypes.length) {
    throw new Error(
      `${canonicalSig} expects ${paramTypes.length} argument${paramTypes.length === 1 ? "" : "s"}, got ${argTokens.length}.`,
    );
  }

  const encodedWords = paramTypes.map((ty, idx) => encodeStaticAbiWord(ty, argTokens[idx]));
  return {
    to,
    data: `0x${selector}${encodedWords.join("")}`,
    signature: canonicalSig,
    returnType: rawRetType?.trim() || undefined,
  };
}

function encodeStaticAbiWord(ty: string, rawVal: string): string {
  if (ty === "address") {
    const clean = rawVal.toLowerCase().replace(/^0x/, "");
    if (!/^[0-9a-f]{40}$/.test(clean)) throw new Error(`Invalid address argument: ${rawVal}`);
    return clean.padStart(64, "0");
  }
  if (/^uint(\d*)$/.test(ty)) {
    const n = BigInt(rawVal);
    if (n < 0n || n >= 1n << 256n) throw new Error(`Out-of-range ${ty}: ${rawVal}`);
    return n.toString(16).padStart(64, "0");
  }
  if (ty === "bool") {
    if (rawVal === "true" || rawVal === "1") return "1".padStart(64, "0");
    if (rawVal === "false" || rawVal === "0") return "0".padStart(64, "0");
    throw new Error(`Invalid bool argument: ${rawVal}`);
  }
  if (ty === "bytes32") {
    const clean = rawVal.toLowerCase().replace(/^0x/, "");
    if (!/^[0-9a-f]{64}$/.test(clean)) throw new Error(`Invalid bytes32 argument: ${rawVal}`);
    return clean;
  }
  throw new Error(`Unsupported ABI argument type \`${ty}\` (pass raw 0x calldata for dynamic types).`);
}

export function decodeReturnValue(retType: string, outputHex: string): string | undefined {
  const clean = outputHex.replace(/^0x/, "");
  if (!clean) return undefined;
  const bytes = unhex(clean);

  if (retType === "string") {
    if (bytes.length < 64) return undefined;
    const offset = Number(bytesToBigInt(bytes.subarray(0, 32)));
    if (offset + 32 > bytes.length) return undefined;
    const len = Number(bytesToBigInt(bytes.subarray(offset, offset + 32)));
    if (offset + 32 + len > bytes.length) return undefined;
    return JSON.stringify(new TextDecoder().decode(bytes.subarray(offset + 32, offset + 32 + len)));
  }
  if (bytes.length < 32) return undefined;
  const word = bytes.subarray(0, 32);
  if (retType === "address") {
    return `0x${hex(word.subarray(12, 32))}`;
  }
  if (retType === "bool") {
    return bytesToBigInt(word) !== 0n ? "true" : "false";
  }
  if (retType === "bytes32") {
    return `0x${hex(word)}`;
  }
  const uintDecimals = /^uint\d*(?::(\d+)(?:\s+(.+))?)?$/.exec(retType);
  if (uintDecimals) {
    const n = bytesToBigInt(word);
    const decStr = uintDecimals[1];
    const unit = uintDecimals[2];
    if (decStr) {
      const d = Number(decStr);
      const base = 10n ** BigInt(d);
      const whole = (n / base).toLocaleString("en-US");
      const frac = (n % base).toString().padStart(d, "0").slice(0, Math.min(d, 4)).replace(/0+$/, "");
      return `${whole}${frac ? "." + frac : ""}${unit ? " " + unit : ""}`;
    }
    return n.toLocaleString("en-US");
  }
  return undefined;
}

const bytesToBigInt = (b: Uint8Array) => b.reduce((a, x) => (a << 8n) | BigInt(x), 0n);
