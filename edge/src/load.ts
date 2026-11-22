// The load test: simulated consumers replaying recorded client traffic
// against the edge Worker, all from one Cloudflare location (what is
// tested is the cache's effect on the origin, not Cloudflare's reach).
//
// POST /runs?ramp=10,100,1000&slot=12  start a run (admin token)
// GET  /runs, /runs/<id>                results, per block
// PUT  /objects/<key>                   fill the bucket (admin token)
//
// A run walks the recorded blocks on a shared clock, one per `slot`
// seconds. At each block every consumer reads 3 keys: 80% from the hot set,
// Zipf-weighted (a few keys get most reads), 20% from the cold tail. Each
// read replays the recorded request sequence of a cold read of that key at
// that block, one request after the other, as a fresh client would (the
// worst case for requests; a warm client asks for a subset). The edge
// reports Cloudflare's cache status for every request.

import { DurableObject } from "cloudflare:workers";
import hotKeys from "../hot.txt";
import coldKeys from "../cold.txt";

interface Env {
  BUCKET: R2Bucket;
  /** The edge's public URL: readers come in through the zone, as clients
   *  do. (A service binding would skip the zone, and with it the cache.) */
  TILES: string;
  RUN: DurableObjectNamespace<Run>;
  LANE: DurableObjectNamespace<Lane>;
  ADMIN_TOKEN: string;
}

const HOT = hotKeys.trim().split("\n");
const COLD = coldKeys.trim().split("\n");
const PER_LANE = 50;
const KEYS_PER_READER = 3;

type Tally = {
  requests: number;
  hit: number;
  miss: number;
  other: number;
  failed: number;
  bytes: number;
  ms: number[];
  /** Responses by "<status> <cache status>", and errors by message. */
  codes: Record<string, number>;
};
const tally = (): Tally => ({ requests: 0, hit: 0, miss: 0, other: 0, failed: 0, bytes: 0, ms: [], codes: {} });
const count = (t: Tally, code: string) => (t.codes[code] = (t.codes[code] ?? 0) + 1);

const json = (v: unknown, status = 200) =>
  new Response(JSON.stringify(v), {
    status,
    headers: { "content-type": "application/json", "access-control-allow-origin": "*" },
  });

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const admin = request.headers.get("authorization") === `Bearer ${env.ADMIN_TOKEN}`;
    if (url.pathname.startsWith("/objects/") && request.method === "PUT") {
      if (!admin) return json({ error: "unauthorized" }, 401);
      await env.BUCKET.put(url.pathname.slice("/objects/".length), request.body, {
        httpMetadata: { contentType: "application/octet-stream" },
      });
      return json({ ok: true });
    }
    const run = env.RUN.getByName("runs");
    if (url.pathname === "/runs" && request.method === "POST") {
      if (!admin) return json({ error: "unauthorized" }, 401);
      const ramp = (url.searchParams.get("ramp") ?? "10,100,1000").split(",").map(Number);
      const slot = Number(url.searchParams.get("slot") ?? 12);
      if (ramp.some((n) => !(n > 0 && n <= 20000)) || !(slot >= 1)) return json({ error: "bad ramp or slot" }, 400);
      return json(await run.start(ramp, slot));
    }
    if (url.pathname === "/runs/current" && request.method === "DELETE") {
      if (!admin) return json({ error: "unauthorized" }, 401);
      return json(await run.stop());
    }
    if (url.pathname === "/runs") return json(await run.list());
    const m = url.pathname.match(/^\/runs\/([\w-]+)$/);
    if (m) return json(await run.get(m[1]));
    return json({ error: "not found" }, 404);
  },
};

type Block = { number: number; hash: string; stateRoot: string; timestamp: number };
type RunState = { id: string; ramp: number[]; slot: number; start: number; next: number; blocks: Block[] };

/** The clock: one alarm per block, fanning the block's readers out to lanes. */
export class Run extends DurableObject<Env> {
  async start(ramp: number[], slot: number) {
    const current = await this.ctx.storage.get<RunState>("current");
    if (current) return { error: `run ${current.id} is still going` };
    const manifest = await (await this.env.BUCKET.get("blocks.json"))!.json<{ blocks: Block[] }>();
    const id = new Date().toISOString().replace(/[:.]/g, "-");
    const state: RunState = { id, ramp, slot, start: Date.now(), next: 0, blocks: manifest.blocks };
    await this.ctx.storage.put("current", state);
    await this.ctx.storage.put(`run:${id}`, { id, ramp, slot, start: state.start, blocks: [] });
    await this.ctx.storage.setAlarm(Date.now());
    return { id, blocks: state.blocks.length, ramp, slot };
  }

  async alarm() {
    const s = await this.ctx.storage.get<RunState>("current");
    if (!s) return;
    const i = s.next;
    const block = s.blocks[i];
    const readers = s.ramp[Math.floor((i * s.ramp.length) / s.blocks.length)];
    const t = Date.now();
    const lanes = Math.ceil(readers / PER_LANE);
    const results = await Promise.all(
      Array.from({ length: lanes }, (_, j) =>
        this.env.LANE.getByName(`lane-${j}`)
          .read(block.number, s.id, j * PER_LANE, Math.min(readers, (j + 1) * PER_LANE))
          .catch((e: Error) => ({ ...tally(), failed: 1, codes: { [`lane: ${e.message}`]: 1 } })),
      ),
    );
    const total = tally();
    for (const r of results) {
      for (const k of ["requests", "hit", "miss", "other", "failed", "bytes"] as const) total[k] += r[k];
      total.ms.push(...r.ms);
      for (const [k, v] of Object.entries(r.codes)) total.codes[k] = (total.codes[k] ?? 0) + v;
    }
    total.ms.sort((a, b) => a - b);
    const q = (p: number) => total.ms[Math.min(total.ms.length - 1, Math.floor(p * total.ms.length))] ?? 0;
    const row = {
      block: block.number,
      readers,
      requests: total.requests,
      hit: total.hit,
      miss: total.miss,
      other: total.other,
      failed: total.failed,
      bytes: total.bytes,
      p50: q(0.5),
      p99: q(0.99),
      codes: total.codes,
      took: Date.now() - t,
    };
    const run = (await this.ctx.storage.get<any>(`run:${s.id}`))!;
    run.blocks.push(row);
    await this.ctx.storage.put(`run:${s.id}`, run);
    // Stopped while this block ran: don't bring the run back.
    if ((await this.ctx.storage.get<RunState>("current"))?.id !== s.id) return;
    if (i + 1 >= s.blocks.length) {
      await this.ctx.storage.delete("current");
      return;
    }
    await this.ctx.storage.put("current", { ...s, next: i + 1 });
    await this.ctx.storage.setAlarm(s.start + s.slot * 1000 * (i + 1));
  }

  async stop() {
    await this.ctx.storage.deleteAlarm();
    await this.ctx.storage.delete("current");
    return { stopped: true };
  }

  async list() {
    const runs = await this.ctx.storage.list<any>({ prefix: "run:" });
    return [...runs.values()].map(({ blocks, ...r }) => ({ ...r, done: blocks.length }));
  }

  async get(id: string) {
    return (await this.ctx.storage.get(`run:${id}`)) ?? { error: "no such run" };
  }
}

/** A batch of readers: each reads its keys in parallel, each key's
 *  requests in order, and the lane tallies what the edge said. */
export class Lane extends DurableObject<Env> {
  reads: { block: number; seqs: Record<string, string[]> } | null = null;

  async read(block: number, runId: string, from: number, to: number): Promise<Tally> {
    if (this.reads?.block !== block) {
      const obj = await this.env.BUCKET.get(`reads/${block}.json`);
      this.reads = { block, seqs: await obj!.json() };
    }
    const seqs = this.reads.seqs;
    const t = tally();
    const readers = [];
    for (let r = from; r < to; r++) {
      const rand = rng(hash(`${runId}/${block}/${r}`));
      const keys = Array.from({ length: KEYS_PER_READER }, () =>
        rand() < 0.8 ? HOT[zipf(rand, HOT.length)] : COLD[Math.floor(rand() * COLD.length)],
      );
      readers.push(
        Promise.all(
          keys.map(async (key) => {
            for (const path of seqs[key] ?? []) {
              const start = Date.now();
              try {
                const res = await fetch(this.env.TILES + path);
                const body = await res.arrayBuffer();
                t.requests++;
                t.bytes += body.byteLength;
                t.ms.push(Date.now() - start);
                const c = res.headers.get("x-ethlight-cache");
                count(t, `${res.status} ${c}`);
                if (!res.ok) t.failed++;
                else if (c === "HIT") t.hit++;
                else if (c === "MISS" || c === "EXPIRED") t.miss++;
                else t.other++;
              } catch (e) {
                t.failed++;
                count(t, `error: ${(e as Error).message}`);
                return;
              }
            }
          }),
        ),
      );
    }
    await Promise.all(readers);
    return t;
  }
}

/** A rank in 0..n, Zipf-distributed (s = 1): rank k with weight 1/(k+1). */
function zipf(rand: () => number, n: number): number {
  const h = Math.log(n) + 0.5772;
  return Math.min(n - 1, Math.floor(Math.exp(rand() * h - 0.5772) - 0.5));
}

function hash(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

/** mulberry32: a small seeded generator, so a run's reads are reproducible. */
function rng(seed: number): () => number {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let x = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x;
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}
