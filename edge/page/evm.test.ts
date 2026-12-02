import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { decodeReturnValue, parseCallInput, WasmEvmClient } from "./evm.ts";
import { keccak, unhex } from "./client.ts";

describe("WasmEvmClient + ABI helpers", () => {
  test("parses cast-style function signatures and decodes return values", () => {
    const parsed = parseCallInput(
      "0x1c7D4B196Cb0C7B01d743Fbc6116a902379C7238",
      "balanceOf(address)(uint256:6 USDC) 0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045",
    );
    expect(parsed.to).toBe("0x1c7d4b196cb0c7b01d743fbc6116a902379c7238");
    expect(parsed.signature).toBe("balanceOf(address)");
    expect(parsed.returnType).toBe("uint256:6 USDC");
    expect(parsed.data).toBe(
      "0x70a08231000000000000000000000000d8da6bf26964af9d7eed9e03e53415d37aa96045",
    );

    // 2,818.22 USDC = 2818220000 (0xa7fa96b0)
    const outHex = "0x" + 2818220000n.toString(16).padStart(64, "0");
    expect(decodeReturnValue("uint256:6 USDC", outHex)).toBe("2,818.22 USDC");

    // ABI-encoded string "USDC"
    const strHex =
      "0x" +
      "20".padStart(64, "0") +
      "04".padStart(64, "0") +
      "55534443".padEnd(64, "0");
    expect(decodeReturnValue("string", strHex)).toBe('"USDC"');
  });

  test("executes real EVM bytecode in WebAssembly and rejects tampered headers", async () => {
    const wasmBytes = new Uint8Array(
      readFileSync(new URL("../sepolia/evm.wasm", import.meta.url)),
    );

    // Empty state root (`0x56e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421`):
    // Calling SHA-256 precompile `0x0000000000000000000000000000000000000002` on `"abc"`
    // needs ONLY the verified execution header (zero account tiles needed since empty trie!).
    // Minimal 15-field RLP header with empty state root:
    const emptyTrie = unhex("56e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421");
    const rlpEncodeBytes = (b: Uint8Array): Uint8Array => {
      if (b.length === 1 && b[0] < 0x80) return b;
      if (b.length < 56) return new Uint8Array([0x80 + b.length, ...b]);
      const lenHex = b.length.toString(16);
      const lenBytes = unhex(lenHex.length % 2 ? "0" + lenHex : lenHex);
      return new Uint8Array([0xb7 + lenBytes.length, ...lenBytes, ...b]);
    };
    const rlpUint = (n: bigint): Uint8Array => {
      if (n === 0n) return new Uint8Array([0x80]);
      const h = n.toString(16);
      return rlpEncodeBytes(unhex(h.length % 2 ? "0" + h : h));
    };
    const fields = [
      rlpEncodeBytes(new Uint8Array(32)), // parent_hash
      rlpEncodeBytes(unhex("1dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347")),
      rlpEncodeBytes(new Uint8Array(20)), // coinbase
      rlpEncodeBytes(emptyTrie), // state_root
      rlpEncodeBytes(emptyTrie), // tx_root
      rlpEncodeBytes(emptyTrie), // receipts_root
      rlpEncodeBytes(new Uint8Array(256)), // logs_bloom
      rlpUint(0n), // difficulty
      rlpUint(100n), // number
      rlpUint(30_000_000n), // gas_limit
      rlpUint(0n), // gas_used
      rlpUint(1_795_000_000n), // timestamp
      rlpEncodeBytes(new Uint8Array(0)), // extra_data
      rlpEncodeBytes(new Uint8Array(32)), // mix_hash
      rlpEncodeBytes(new Uint8Array(8)), // nonce
    ];
    const bodyLen = fields.reduce((a, f) => a + f.length, 0);
    const body = new Uint8Array(bodyLen);
    let off = 0;
    for (const f of fields) {
      body.set(f, off);
      off += f.length;
    }
    const lenHex = body.length.toString(16);
    const lenBytes = unhex(lenHex.length % 2 ? "0" + lenHex : lenHex);
    const rawHeader = new Uint8Array([0xf7 + lenBytes.length, ...lenBytes, ...body]);
    const blockHash = keccak(rawHeader);

    const client = await WasmEvmClient.fromBytes(wasmBytes, async (path) => {
      if (path === `/v1/h/${blockHash}`) return { body: rawHeader, cache: "HIT" };
      throw new Error(`unexpected fetch: ${path}`);
    });

    // Call SHA-256 precompile (0x02) with "abc" (0x616263)
    const res = await client.call(blockHash, {
      to: "0x0000000000000000000000000000000000000002",
      data: "0x616263",
    });
    expect(res.reverted).toBe(false);
    expect(res.outputHex).toBe(
      "0xba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    );
    expect(res.steps.length).toBe(1);
    expect(res.steps[0].source).toBe("edge");

    // Second call uses cached header in WASM memory -> 0 network fetches!
    const res2 = await client.call(blockHash, {
      to: "0x0000000000000000000000000000000000000002",
      data: "0x616263",
    });
    expect(res2.steps.length).toBe(0);

    // Tampered header bytes must be rejected by WASM verifier!
    const badClient = await WasmEvmClient.fromBytes(wasmBytes, async () => ({
      body: new Uint8Array([0xc0]),
      cache: "MISS",
    }));
    await expect(
      badClient.call(blockHash, {
        to: "0x0000000000000000000000000000000000000002",
        data: "0x616263",
      }),
    ).rejects.toThrow(/header hash mismatch/);
  });
});
