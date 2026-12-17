// The browser's ethlight client: the same walk as crates/tile, in TS.
// Every node it uses is looked up by its keccak, so it is checked by
// construction; headers are checked by hash and parent links from one
// pinned block hash.

import { keccak_256 } from "@noble/hashes/sha3.js";

export const hex = (b: Uint8Array) => Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
export const unhex = (s: string) => {
  s = s.replace(/^0x/, "");
  return Uint8Array.from({ length: s.length / 2 }, (_, i) => parseInt(s.slice(2 * i, 2 * i + 2), 16));
};
export const keccak = (b: Uint8Array) => hex(keccak_256(b));
const int = (b: Uint8Array) => b.reduce((a, x) => (a << 8n) | BigInt(x), 0n);

type Item = { raw: Uint8Array; body: Uint8Array; list: boolean };

/** One RLP item at `i`, or throws on bytes that aren't RLP. */
function item(b: Uint8Array, i: number): Item & { end: number } {
  const p = b[i];
  if (p === undefined) throw new Error("rlp: truncated");
  let start = i + 1, len: number;
  const list = p >= 0xc0;
  if (p < 0x80) (start = i), (len = 1);
  else if (list ? p < 0xf8 : p < 0xb8) len = p - (list ? 0xc0 : 0x80);
  else {
    const ll = p - (list ? 0xf7 : 0xb7);
    len = Number(int(b.subarray(i + 1, i + 1 + ll)));
    start += ll;
  }
  const end = start + len;
  if (end > b.length) throw new Error("rlp: truncated");
  return { raw: b.subarray(i, end), body: b.subarray(start, end), list, end };
}

/** The items of an RLP list. */
export function items(b: Uint8Array): Item[] {
  const l = item(b, 0);
  if (!l.list) throw new Error("rlp: not a list");
  const out: Item[] = [];
  for (let i = 0; i < l.body.length; ) {
    const it = item(l.body, i);
    out.push(it);
    i = it.end;
  }
  return out;
}

export type Block = { number: number; hash: string; parent: string; stateRoot: string; timestamp: number; changeHash?: string };

/** A header's fields, after checking it hashes to `hash`. */
export function header(bytes: Uint8Array, hash: string): Block {
  if (keccak(bytes) !== hash) throw new Error(`header ${hash.slice(0, 10)} does not hash to its name`);
  const f = items(bytes).map((x) => x.body);
  return { number: Number(int(f[8])), hash, parent: hex(f[0]), stateRoot: hex(f[3]), timestamp: Number(int(f[11])), changeHash: f[21]?.length === 32 ? hex(f[21]) : undefined };
}

export type HeadAnchor = string | { hash: string; stateRoot: string; number: number; timestamp: number };

/** Checks `hashes` (oldest first) as a parent-linked chain ending at `head`,
 *  fetching each header. When `head` is a beacon-verified head object, also
 *  checks that the head header's stateRoot, number, and timestamp match it. */
export async function chain(hashes: string[], head: HeadAnchor, get: (h: string) => Promise<Uint8Array>, each = () => {}): Promise<Block[]> {
  const headHash = typeof head === "string" ? head : head.hash;
  if (hashes.at(-1) !== headHash) throw new Error("the block list does not end at the verified head");
  const blocks = await Promise.all(hashes.map(async (h) => {
    const b = header(await get(h), h);
    each();
    return b;
  }));
  const tip = blocks.at(-1)!;
  if (typeof head !== "string") {
    if (tip.stateRoot !== head.stateRoot) throw new Error("the head header's stateRoot differs from the beacon-verified one");
    if (tip.number !== head.number) throw new Error("the head header's block number differs from the beacon-verified one");
    if (tip.timestamp !== head.timestamp) throw new Error("the head header's timestamp differs from the beacon-verified one");
  }
  for (let i = 1; i < blocks.length; i++)
    if (blocks[i].parent !== blocks[i - 1].hash) throw new Error(`block ${blocks[i].number}'s parent isn't ${blocks[i - 1].number}`);
  return blocks;
}

export const nibbles = (b: Uint8Array) => Array.from(b).flatMap((x) => [x >> 4, x & 15]);
export const prefix = (p: number[]) => (p.length ? p.map((n) => n.toString(16)).join("") : "-");

export type Outcome = { kind: "present"; value: Uint8Array } | { kind: "absent" } | { kind: "missing"; at: number[]; hash: string };

/** Walks `key` from `root` through nodes `get` returns by hash.
 *  When `onNode` is given, calls it for each hashed node visited. */
export function walk(
  root: string,
  key: number[],
  get: (h: string) => Uint8Array | undefined,
  onNode?: (at: number[], hash: string) => void,
): Outcome {
  const at: number[] = [];
  let node = get(root);
  if (!node) return { kind: "missing", at, hash: root };
  onNode?.([], root);
  for (;;) {
    const it = items(node);
    const rest = key.slice(at.length);
    let child: Item;
    if (it.length === 17) {
      const c = it[rest[0]];
      if (!c || (!c.list && c.body.length === 0)) return { kind: "absent" };
      at.push(rest[0]);
      child = c;
    } else if (it.length === 2) {
      const path = it[0].body;
      const flag = path[0] >> 4;
      const nib = nibbles(path.subarray(1));
      if (flag & 1) nib.unshift(path[0] & 15);
      const same = nib.every((n, i) => rest[i] === n);
      if (flag >= 2) return same && nib.length === rest.length ? { kind: "present", value: it[1].body } : { kind: "absent" };
      if (!same) return { kind: "absent" };
      at.push(...nib);
      child = it[1];
    } else throw new Error("trie: not a node");
    // A reference is a hash, or (under 32 bytes) the node itself.
    if (child.list) node = child.raw;
    else {
      const h = hex(child.body);
      node = get(h);
      if (!node) return { kind: "missing", at: [...at], hash: h };
      onNode?.([...at], h);
    }
  }
}

/** A tile's nodes, after checking its first node is the one it's named for. */
export function tile(bytes: Uint8Array, hash: string): Uint8Array[] {
  const nodes = items(bytes).map((x) => {
    if (x.list) throw new Error("tile: an item isn't a node");
    return x.body;
  });
  if (!nodes.length || keccak(nodes[0]) !== hash) throw new Error(`tile ${hash.slice(0, 10)} does not hash to its name`);
  return nodes;
}

export type Fetched = {
  kind: "a" | "s";
  at: number[];
  hash: string;
  path: string;
  bytes: number;
  ms: number;
  cache: string;
  nodes: number;
};

export type Step = {
  kind: "a" | "s";
  at: number[];
  hash: string;
  path: string;
  source: "local" | "edge" | "origin";
  /** True when another concurrent read on the same block already fetched this tile. */
  shared: boolean;
  bytes: number;
  ms: number;
  nodes: number;
};

/** Nodes by hash, from every tile fetched; valid across blocks. */
export class Client {
  nodes = new Map<string, Uint8Array>();
  /** Metadata for every tile root fetched, so warm walks still report tile hops. */
  tileMeta = new Map<string, { bytes: number; nodes: number }>();
  /** `blockQuery` adds `?block=<hash>` to tile URLs, which a recorded origin
   *  needs to pick its answer; a live node is asked by hash alone. */
  constructor(
    private get: (path: string) => Promise<{ body: Uint8Array; cache: string }>,
    private blockQuery = true,
  ) {}

  private async read(
    root: string,
    key: number[],
    kind: "a" | "s",
    url: (at: number[], h: string) => string,
    seen: Fetched[],
    steps: Step[],
  ) {
    const fetchedHere = new Map<string, { f: Fetched; shared: boolean }>();
    for (;;) {
      const hops: { at: number[]; hash: string }[] = [];
      const o = walk(
        root,
        key,
        (h) => this.nodes.get(h),
        (at, h) => {
          if (this.tileMeta.has(h)) hops.push({ at, hash: h });
        },
      );
      if (o.kind !== "missing") {
        for (const hop of hops) {
          const hit = fetchedHere.get(hop.hash);
          if (hit) {
            steps.push({
              kind,
              at: hop.at,
              hash: hop.hash,
              path: hit.f.path,
              source:
                hit.f.cache === "BROWSER"
                  ? "local"
                  : hit.f.cache === "HIT" || hit.f.cache === "STALE" || hit.f.cache === "REVALIDATED"
                    ? "edge"
                    : "origin",
              shared: hit.shared,
              bytes: hit.f.bytes,
              ms: hit.f.ms,
              nodes: hit.f.nodes,
            });
          } else {
            const meta = this.tileMeta.get(hop.hash)!;
            steps.push({
              kind,
              at: hop.at,
              hash: hop.hash,
              path: url(hop.at, hop.hash),
              source: "local",
              shared: false,
              bytes: meta.bytes,
              ms: 0,
              nodes: meta.nodes,
            });
          }
        }
        return o;
      }
      // Reads running side by side share a tile already on its way.
      let p = this.pending.get(o.hash);
      if (p) {
        const f = await p;
        fetchedHere.set(o.hash, { f, shared: true });
        continue;
      }
      const path = url(o.at, o.hash);
      p = (async () => {
        const t = performance.now();
        const { body, cache } = await this.get(path);
        const list = tile(body, o.hash);
        for (const n of list) this.nodes.set(keccak(n), n);
        this.tileMeta.set(o.hash, { bytes: body.length, nodes: list.length });
        const f: Fetched = { kind, at: o.at, hash: o.hash, path, bytes: body.length, ms: performance.now() - t, cache, nodes: list.length };
        seen.push(f);
        return f;
      })();
      this.pending.set(o.hash, p);
      try {
        const f = await p;
        fetchedHere.set(o.hash, { f, shared: false });
      } finally {
        this.pending.delete(o.hash);
      }
    }
  }
  private pending = new Map<string, Promise<Fetched>>();

  /** `address` or `address:slot` at block `b`: its value, fetched tiles, and full verified tile walk. */
  async key(b: Block, key: string) {
    const [addr, slot] = key.split(":");
    const owner = keccak(unhex(addr));
    const seen: Fetched[] = [];
    const steps: Step[] = [];
    const q = this.blockQuery ? `?block=${b.hash}` : "";
    const acct = await this.read(b.stateRoot, nibbles(unhex(owner)), "a", (at, h) => `/v1/a/${prefix(at)}/${h}${q}`, seen, steps);
    if (acct.kind === "absent") return { value: "absent", raw: null as bigint | null, seen, steps, owner };
    if (acct.kind !== "present") throw new Error("unreachable");
    const [nonce, balance, storageRoot, codeHash] = items(acct.value).map((x) => x.body);
    const bal = int(balance);
    const sRoot = hex(storageRoot);
    if (!slot) return { value: `${bal} wei, nonce ${int(nonce)}`, balance: bal, nonce: int(nonce), codeHash: hex(codeHash), raw: bal, storageRoot: sRoot, seen, steps, owner };
    const k = nibbles(unhex(keccak(unhex(slot.replace(/^0x/, "").padStart(64, "0")))));
    const s = await this.read(sRoot, k, "s", (at, h) => `/v1/s/${owner}/${prefix(at)}/${h}${q}`, seen, steps);
    // The leaf holds the slot's value RLP-encoded.
    const v = s.kind === "present" ? int(item(s.value, 0).body) : 0n;
    return { value: `0x${v.toString(16)}`, raw: v, storageRoot: sRoot, seen, steps, owner, slotKey: k };
  }
}
