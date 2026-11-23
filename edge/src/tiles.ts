// The edge (design section 6): serves /v1/* from an origin through
// Cloudflare's cache. In this demo the origin is an R2 bucket holding a
// recording of a reth origin's responses; in production it is a node.

import { keccak_256 } from "@noble/hashes/sha3.js";

interface Env {
  ORIGIN: string;
}

const YEAR = 31536000;

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    if (request.method === "GET" && /^\/head\/(bootstrap|updates|finality)\.json$/.test(url.pathname)) {
      const t = Date.now();
      const immutable = !url.pathname.endsWith("/finality.json");
      const ttl = immutable ? YEAR : 60;
      const res = await fetch(env.ORIGIN + url.pathname, {
        cf: { cacheEverything: true, cacheTtlByStatus: { "200-299": ttl, "404": 10, "500-599": 0 } },
      });
      const cache = res.headers.get("cf-cache-status") ?? "NONE";
      const headers: Record<string, string> = {
        "access-control-allow-origin": "*",
        "access-control-expose-headers": "x-ethlight-cache, x-ethlight-ms",
        "x-ethlight-cache": cache,
      };
      if (!res.ok) return new Response(null, { status: res.status === 404 ? 404 : 502, headers });
      headers["content-type"] = "application/json; charset=utf-8";
      headers["cache-control"] = immutable ? `public, max-age=${YEAR}, immutable` : "public, max-age=60, stale-while-revalidate=300";
      headers["x-ethlight-ms"] = String(Date.now() - t);
      return new Response(res.body, { headers });
    }
    const m = url.pathname.match(/^\/v1\/(a|s|h|c)\/(?:.*\/)?([0-9a-f]{64})$/);
    if (request.method !== "GET" || !m) return new Response("not found\n", { status: 404 });
    const t = Date.now();
    // Named by hash, so the path alone is the cache key: `?block=` only tells
    // a node which state to build from, and the bytes are the same either way.
    const res = await fetch(env.ORIGIN + url.pathname, {
      cf: { cacheEverything: true, cacheTtlByStatus: { "200-299": YEAR, "404": 60, "500-599": 0 } },
    });
    const cache = res.headers.get("cf-cache-status") ?? "NONE";
    const headers: Record<string, string> = {
      "access-control-allow-origin": "*",
      "access-control-expose-headers": "x-ethlight-cache, x-ethlight-ms",
      "x-ethlight-cache": cache,
    };
    if (!res.ok) return new Response(null, { status: res.status === 404 ? 404 : 502, headers });
    const body = new Uint8Array(await res.arrayBuffer());
    if (!named(m[1], m[2], body)) return new Response("origin bytes don't match the name\n", { status: 502, headers });
    headers["content-type"] = "application/octet-stream";
    headers["cache-control"] = `public, max-age=${YEAR}, immutable`;
    headers["x-ethlight-ms"] = String(Date.now() - t);
    return new Response(body, { headers });
  },
};

/** Whether `body` is what `hash` names: the header or code itself, or a
 *  tile whose first node (its root) hashes to it. The client checks the
 *  rest; this only keeps a broken origin's bytes out of the cache's answers. */
export function named(kind: string, hash: string, body: Uint8Array): boolean {
  let bytes = body;
  if (kind === "a" || kind === "s") {
    const list = item(body, 0);
    if (!list || !list.list || list.end !== body.length) return false;
    const root = item(body, list.start);
    if (!root || root.list || root.end > list.end) return false;
    bytes = body.subarray(root.start, root.end);
  }
  return hex(keccak_256(bytes)) === hash;
}

/** One RLP item at `i`: its payload's bounds and whether it is a list. */
function item(b: Uint8Array, i: number): { start: number; end: number; list: boolean } | null {
  if (i >= b.length) return null;
  const p = b[i];
  if (p < 0x80) return { start: i, end: i + 1, list: false };
  const list = p >= 0xc0;
  const short = list ? p < 0xf8 : p < 0xb8;
  let start = i + 1;
  let len: number;
  if (short) len = p - (list ? 0xc0 : 0x80);
  else {
    const ll = p - (list ? 0xf7 : 0xb7);
    if (ll > 4 || i + 1 + ll > b.length) return null;
    len = 0;
    for (let k = 0; k < ll; k++) len = len * 256 + b[i + 1 + k];
    start += ll;
  }
  return start + len > b.length ? null : { start, end: start + len, list };
}

const hex = (b: Uint8Array) => Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
