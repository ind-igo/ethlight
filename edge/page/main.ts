// The page: a real client reading through the edge, drawn as a sun print
// of the state trie, and the load test's results.

import { chain, Client, keccak, type Block, type Fetched, type Step, nibbles, prefix, unhex } from "./client.ts";

type Data = {
  head: string;
  hashes: string[];
  labels: Record<string, string>;
  hot: string[];
  cold: string[];
  load: { rows: [number, number, number, number, number][]; slot: number };
  /** Tile positions: `a/<prefix>` or `s<owner's first 8 nibbles>/<prefix>`. */
  print: string[];
};

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const css = (v: string) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmt = (n: number) => n.toLocaleString("en-US");
const short = (h: string) => `${h.slice(0, 6)}…${h.slice(-4)}`;
const kb = (bytes: number) => (bytes >= 1024 ? `${(bytes / 1024).toFixed(1)} KB` : `${bytes} B`);

async function get(path: string) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path.split("?")[0]}: HTTP ${res.status}`);
  return { body: new Uint8Array(await res.arrayBuffer()), cache: res.headers.get("x-ethlight-cache") ?? "NONE" };
}

// ---- Human-readable labels & decoders for known mainnet contracts ----------

const KNOWN_CONTRACTS: Record<string, { name: string; short: string; kind?: "erc20" | "univ3"; decimals?: number; balanceSlot?: number; symbol?: string }> = {
  "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2": { name: "WETH", short: "WETH", kind: "erc20", decimals: 18, balanceSlot: 3, symbol: "WETH" },
  "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": { name: "USDC", short: "USDC", kind: "erc20", decimals: 6, balanceSlot: 9, symbol: "USDC" },
  "0xdac17f958d2ee523a2206206994597c13d831ec7": { name: "USDT", short: "USDT", kind: "erc20", decimals: 6, balanceSlot: 2, symbol: "USDT" },
  "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599": { name: "WBTC", short: "WBTC", kind: "erc20", decimals: 8, balanceSlot: 0, symbol: "WBTC" },
  "0x6b175474e89094c44da98b954eedeac495271d0f": { name: "DAI", short: "DAI", kind: "erc20", decimals: 18, balanceSlot: 2, symbol: "DAI" },
  "0x000000000004444c5dc75cb358380d2e3de08a90": { name: "Uniswap v4 PoolManager", short: "Uni v4" },
  "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640": { name: "Uniswap v3 USDC/ETH 0.05%", short: "Uni v3 5bp", kind: "univ3" },
  "0xe0554a476a092703abdb3ef35c80e0d76d32939f": { name: "Uniswap v3 USDC/ETH 0.01%", short: "Uni v3 1bp", kind: "univ3" },
  "0xc7bbec68d12a0d1830360f8ec58fa599ba1b0e9b": { name: "Uniswap v3 ETH/USDT 0.01%", short: "ETH/USDT 1bp", kind: "univ3" },
  "0x11b815efb8f581194ae79006d24e0d814b7697f6": { name: "Uniswap v3 ETH/USDT 0.05%", short: "ETH/USDT 5bp", kind: "univ3" },
  "0xb4e16d0168e52d35cacd2c6185b44281ec28c9dc": { name: "Uniswap v2 USDC/ETH", short: "Uni v2" },
  "0x4838b106fce9647bdf1e7877bf73ce8b0bad5f97": { name: "rsync-builder", short: "rsync-builder" },
};

type KeyMeta = {
  title: string;
  tag: string;
  subtitle: string;
  decimals?: number;
  unit?: string;
  slotKind?: "univ3-slot0" | "erc20-bal" | "raw";
};

const resolvedSlots = new Map<string, { holderName: string; holderShort: string }>();

function buildSlotIndex(hot: string[]) {
  const holders = new Set<string>(Object.keys(KNOWN_CONTRACTS));
  for (const k of hot) holders.add(k.split(":")[0].toLowerCase());
  for (const [tokenAddr, info] of Object.entries(KNOWN_CONTRACTS)) {
    if (info.balanceSlot === undefined) continue;
    const slotHex = info.balanceSlot.toString(16).padStart(64, "0");
    for (const h of holders) {
      const padded = h.replace(/^0x/, "").padStart(64, "0");
      const slotHash = "0x" + keccak(unhex(padded + slotHex));
      const known = KNOWN_CONTRACTS[h];
      resolvedSlots.set(`${tokenAddr}:${slotHash}`, {
        holderName: known ? known.name : short(h.slice(2)),
        holderShort: known ? known.short : short(h.slice(2)),
      });
    }
  }
}

function keyMeta(key: string): KeyMeta {
  const [rawAddr, rawSlot] = key.split(":");
  const addr = rawAddr.toLowerCase();
  const known = KNOWN_CONTRACTS[addr];
  const baseName = known?.name ?? data?.labels[addr] ?? short(addr.slice(2));
  const baseShort = known?.short ?? data?.labels[addr] ?? short(addr.slice(2));
  if (!rawSlot) {
    return {
      title: baseName,
      tag: baseShort,
      subtitle: known ? "account balance" : "cold account",
      decimals: 18,
      unit: "ETH",
    };
  }
  const slotNorm = "0x" + rawSlot.replace(/^0x/, "").toLowerCase().padStart(64, "0");
  const holder = resolvedSlots.get(`${addr}:${slotNorm}`);
  if (holder && known?.kind === "erc20") {
    return {
      title: `${known.symbol} · ${holder.holderShort}`,
      tag: `${known.symbol} · ${holder.holderShort}`,
      subtitle: `balanceOf`,
      decimals: known.decimals,
      unit: known.symbol,
      slotKind: "erc20-bal",
    };
  }
  const slotNum = BigInt(slotNorm);
  if (known?.kind === "univ3" && slotNum === 0n) {
    return {
      title: `${baseName}`,
      tag: `${baseShort} slot0`,
      subtitle: "storage slot0 (tick)",
      slotKind: "univ3-slot0",
    };
  }
  const slotLabel = slotNum < 1000n ? `slot ${slotNum}` : `slot ${short(slotNorm.slice(2))}`;
  return {
    title: `${baseName}, ${slotLabel}`,
    tag: `${baseShort} · ${slotNum < 1000n ? `s${slotNum}` : slotNorm.slice(2, 6)}`,
    subtitle: "contract storage",
    slotKind: "raw",
  };
}

function formatUnits(v: bigint, decimals: number, maxFrac = 2): string {
  const neg = v < 0n;
  const abs = neg ? -v : v;
  const scale = 10n ** BigInt(decimals);
  const whole = abs / scale;
  const frac = abs % scale;
  const wholeStr = whole.toLocaleString("en-US");
  if (maxFrac === 0 || frac === 0n) return `${neg ? "-" : ""}${wholeStr}`;
  const fracStr = frac.toString().padStart(decimals, "0").slice(0, maxFrac).replace(/0+$/, "");
  return fracStr ? `${neg ? "-" : ""}${wholeStr}.${fracStr}` : `${neg ? "-" : ""}${wholeStr}`;
}

function decodeUniv3Tick(v: bigint): number {
  const raw = Number((v >> 160n) & 0xffffffn);
  return raw >= 0x800000 ? raw - 0x1000000 : raw;
}

function formatValue(meta: KeyMeta, value: string, raw: bigint | null): { text: string; title: string } {
  if (value === "absent" || raw === null) return { text: "no account", title: "absent" };
  if (meta.unit === "ETH") {
    return { text: `${formatUnits(raw, 18, 4)} ETH`, title: value };
  }
  if (meta.slotKind === "erc20-bal" && meta.decimals !== undefined && meta.unit) {
    const frac = meta.decimals >= 8 ? 4 : 2;
    return { text: `${formatUnits(raw, meta.decimals, frac)} ${meta.unit}`, title: `${raw.toString()} raw units` };
  }
  if (meta.slotKind === "univ3-slot0") {
    const tick = decodeUniv3Tick(raw);
    return { text: `tick ${fmt(tick)}`, title: `0x${raw.toString(16)}` };
  }
  if (raw <= 9_007_199_254_740_991n) {
    return { text: raw.toLocaleString("en-US"), title: `0x${raw.toString(16)}` };
  }
  const h = raw.toString(16);
  return { text: `0x${h.slice(0, 6)}…${h.slice(-4)}`, title: `0x${h}` };
}

function formatDelta(meta: KeyMeta, prev: bigint | null | undefined, next: bigint | null): string | null {
  if (prev === undefined || prev === null || next === null || prev === next) return null;
  if (meta.unit === "ETH") {
    const d = next - prev;
    const sign = d > 0n ? "+" : "";
    const txt = formatUnits(d, 18, 4);
    if (txt === "0" || txt === "-0") return "changed";
    return `${sign}${txt} ETH`;
  }
  if (meta.slotKind === "erc20-bal" && meta.decimals !== undefined && meta.unit) {
    const d = next - prev;
    const sign = d > 0n ? "+" : "";
    const txt = formatUnits(d, meta.decimals, meta.decimals >= 8 ? 4 : 2);
    if (txt === "0" || txt === "-0") return "changed";
    return `${sign}${txt} ${meta.unit}`;
  }
  if (meta.slotKind === "univ3-slot0") {
    const dt = decodeUniv3Tick(next) - decodeUniv3Tick(prev);
    return dt === 0 ? "changed" : `${dt > 0 ? "+" : ""}${dt} tick`;
  }
  return "changed";
}

// ---- The sun print ---------------------------------------------------------

type Arc = { r0: number; r1: number; a0: number; a1: number };
type Mark = Arc & { pos: string; src: "origin" | "edge" | "local"; born: number; hits: number };
type ActiveTile = Arc & {
  pos: string;
  keyIndex: number;
  keyTitle: string;
  step: Step;
  born: number;
};
type ActiveRay = {
  keyIndex: number;
  tag: string;
  title: string;
  a: number;
  fan?: number;
  ownerAngle: number;
  born: number;
  changed: boolean;
};

/** Settled print marks, keyed by tile POSITION (never stacked per hash). */
const marks = new Map<string, Mark>();
let activeTiles: ActiveTile[] = [];
let activeRays: ActiveRay[] = [];
let hoveredKey: number | null = null;
let pinnedKey: number | null = null;
let hoveredPos: string | null = null;

// Clear radial separation: inner 0..0.55 = account trie, 0.59 = divider + 0..f, outer 0.65..1.0 = storage fans.
const RINGS_A: [number, number][] = [[0, 0.085], [0.11, 0.235], [0.255, 0.38], [0.40, 0.51], [0.525, 0.555]];
const RINGS_S: [number, number][] = [[0.65, 0.735], [0.755, 0.84], [0.86, 0.94], [0.955, 0.995], [0.995, 1.0]];
const DIVIDER_R = 0.59;
const FAN = 0.34;
const frac = (p: number[]) => p.reduce((a, n, i) => a + n / 16 ** (i + 1), 0);
const TAU = Math.PI * 2;

function tilePos(kind: "a" | "s", at: number[], ownerHex: string): string {
  return kind === "a" ? `a/${prefix(at)}` : `s${ownerHex.slice(0, 8)}/${prefix(at)}`;
}

/** A tile's arc from its trie and position: `owner` is the first nibbles
 *  of the account a storage trie belongs to. */
function arc(kind: "a" | "s", at: number[], owner: number[]): Arc {
  const ring = Math.min(Math.floor(at.length / 2), 4);
  const span = kind === "a" ? TAU : FAN;
  const w = Math.max(span / 16 ** at.length, kind === "a" ? 0.026 : 0.018);
  const start = kind === "a" ? 0 : frac(owner) * TAU - FAN / 2;
  const mid = start + (frac(at) + 16 ** -at.length / 2) * span;
  const [r0, r1] = (kind === "a" ? RINGS_A : RINGS_S)[ring];
  if (kind === "a" && !at.length) return { r0, r1, a0: 0, a1: TAU };
  return { r0, r1, a0: mid - w / 2, a1: mid + w / 2 };
}

/** Every tile position the load test's readers touched: faint blueprint backdrop. */
let ground: Arc[] = [];
const hexNibbles = (s: string) => (s === "-" ? [] : [...s].map((c) => parseInt(c, 16)));

const canvas = $<HTMLCanvasElement>("sun");
const ctx = canvas.getContext("2d")!;
let frame = 0;

function focusedKey(): number | null {
  return hoveredKey ?? pinnedKey;
}

function draw() {
  frame = 0;
  const dpr = devicePixelRatio || 1;
  const size = canvas.clientWidth;
  if (!size) return;
  if (canvas.width !== Math.round(size * dpr)) {
    canvas.width = Math.round(size * dpr);
    canvas.height = Math.round(size * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, size, size);

  const c = size / 2;
  const R = size / 2 - 26;
  const ink = css("--ink");
  const muted = css("--muted");
  const faint = css("--rule");
  const bg = css("--ground");
  const color = { origin: css("--origin"), edge: css("--edge"), local: css("--local") };
  const now = performance.now();
  const focus = focusedKey();

  // 1. Account trie ring guides and 16 sector spokes (confined to account trie!).
  ctx.strokeStyle = faint;
  ctx.lineWidth = 1;
  for (const [, r1] of RINGS_A.slice(0, 4)) {
    ctx.beginPath();
    ctx.arc(c, c, r1 * R + 1, 0, TAU);
    ctx.stroke();
  }
  for (let n = 0; n < 16; n++) {
    const a = (n / 16) * TAU - Math.PI / 2;
    ctx.beginPath();
    ctx.moveTo(c + Math.cos(a) * RINGS_A[1][0] * R, c + Math.sin(a) * RINGS_A[1][0] * R);
    ctx.lineTo(c + Math.cos(a) * 0.56 * R, c + Math.sin(a) * 0.56 * R);
    ctx.stroke();
  }

  // 2. Dashed divider between Account Trie and Contract Storage Fans.
  ctx.save();
  ctx.strokeStyle = muted;
  ctx.globalAlpha = 0.42;
  ctx.setLineDash([3, 4]);
  ctx.beginPath();
  ctx.arc(c, c, DIVIDER_R * R, 0, TAU);
  ctx.stroke();
  ctx.restore();

  // Outer storage ring guides (lighter so storage reads as a separate outer band).
  ctx.save();
  ctx.strokeStyle = faint;
  ctx.globalAlpha = 0.7;
  for (const [, r1] of RINGS_S.slice(0, 3)) {
    ctx.beginPath();
    ctx.arc(c, c, r1 * R + 1, 0, TAU);
    ctx.stroke();
  }
  ctx.restore();

  // 16 account-nibble labels right along the account/storage divider.
  ctx.save();
  ctx.font = `10px ${css("--mono")}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.lineWidth = 3.5;
  ctx.strokeStyle = bg;
  ctx.fillStyle = muted;
  for (let n = 0; n < 16; n++) {
    const t = ((n + 0.5) / 16) * TAU - Math.PI / 2;
    const tx = c + Math.cos(t) * DIVIDER_R * R;
    const ty = c + Math.sin(t) * DIVIDER_R * R;
    ctx.strokeText(n.toString(16), tx, ty);
    ctx.fillText(n.toString(16), tx, ty);
  }
  ctx.restore();

  // 3. Subtle fan envelopes for active storage reads, connecting the contract on the
  //    account rim to its fanned storage trie outside.
  const drawnFans = new Set<string>();
  for (const ray of activeRays) {
    if (ray.fan === undefined) continue;
    const fk = ray.ownerAngle.toFixed(4);
    if (drawnFans.has(fk)) continue;
    drawnFans.add(fk);
    const dimmed = focus !== null && focus !== ray.keyIndex;
    const a0 = ray.ownerAngle - FAN / 2 - Math.PI / 2;
    const a1 = ray.ownerAngle + FAN / 2 - Math.PI / 2;
    const mid = ray.ownerAngle - Math.PI / 2;
    ctx.save();
    ctx.strokeStyle = ink;
    ctx.fillStyle = ink;
    ctx.globalAlpha = dimmed ? 0.03 : 0.045;
    ctx.beginPath();
    ctx.arc(c, c, RINGS_S[3][1] * R, a0, a1);
    ctx.arc(c, c, RINGS_S[0][0] * R, a1, a0, true);
    ctx.closePath();
    ctx.fill();

    ctx.globalAlpha = dimmed ? 0.14 : 0.34;
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(c + Math.cos(a0) * RINGS_S[0][0] * R, c + Math.sin(a0) * RINGS_S[0][0] * R);
    ctx.lineTo(c + Math.cos(a0) * RINGS_S[3][1] * R, c + Math.sin(a0) * RINGS_S[3][1] * R);
    ctx.moveTo(c + Math.cos(a1) * RINGS_S[0][0] * R, c + Math.sin(a1) * RINGS_S[0][0] * R);
    ctx.lineTo(c + Math.cos(a1) * RINGS_S[3][1] * R, c + Math.sin(a1) * RINGS_S[3][1] * R);
    ctx.stroke();

    // Stem from contract account rim to storage fan base.
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(c + Math.cos(mid) * 0.52 * R, c + Math.sin(mid) * 0.52 * R);
    ctx.lineTo(c + Math.cos(mid) * RINGS_S[0][0] * R, c + Math.sin(mid) * RINGS_S[0][0] * R);
    ctx.stroke();
    ctx.restore();
  }

  const traceArc = (m: Arc) => {
    ctx.beginPath();
    if (m.a1 - m.a0 >= TAU - 1e-4) {
      ctx.arc(c, c, m.r1 * R, 0, TAU);
      if (m.r0 > 0) ctx.arc(c, c, m.r0 * R, TAU, 0, true);
    } else {
      ctx.arc(c, c, m.r1 * R, m.a0 - Math.PI / 2, m.a1 - Math.PI / 2);
      ctx.arc(c, c, m.r0 * R, m.a1 - Math.PI / 2, m.a0 - Math.PI / 2, true);
    }
    ctx.closePath();
  };

  // 4. Blueprint backdrop: 500-key load-test footprint, very quiet so live walks pop.
  ctx.fillStyle = ink;
  ctx.globalAlpha = 0.055;
  for (const g of ground) {
    traceArc(g);
    ctx.fill();
  }

  // 5. Settled cyanotype print: positions touched earlier in this session (deduplicated!).
  const activePositions = new Set(activeTiles.map((t) => t.pos));
  for (const m of marks.values()) {
    if (activePositions.has(m.pos)) continue;
    ctx.fillStyle = ink;
    ctx.globalAlpha = Math.min(0.28, 0.14 + Math.log2(m.hits + 1) * 0.045);
    traceArc(m);
    ctx.fill();
  }

  // 6. Current block's verified tile arcs: solid for edge/origin fetches,
  //    crisp green tinted outline for browser-cache hits (0 B, 0 ms).
  let busy = false;
  // Deduplicate visual drawing of the same position within this block, preferring
  // focused key / origin / edge / local so shared roots draw cleanly once.
  const priority = (t: ActiveTile) => {
    const f = focus !== null && t.keyIndex === focus ? 10 : 0;
    const h = hoveredPos === t.pos ? 20 : 0;
    const s = t.step.source === "origin" ? 3 : t.step.source === "edge" ? 2 : 1;
    return f + h + s;
  };
  const byPos = new Map<string, ActiveTile>();
  for (const t of activeTiles) {
    const prev = byPos.get(t.pos);
    if (!prev || priority(t) > priority(prev)) byPos.set(t.pos, t);
  }

  for (const t of byPos.values()) {
    const belongsToFocus = focus === null || activeTiles.some((x) => x.pos === t.pos && x.keyIndex === focus);
    const isHover = hoveredPos === t.pos;
    const age = still ? 1e9 : now - t.born;
    const fresh = Math.max(0, 1 - age / 1400);
    if (fresh > 0) busy = true;

    const dim = belongsToFocus ? 1 : 0.22;
    traceArc(t);
    if (t.step.source === "local") {
      // Browser memory hit: translucent verdigris fill + crisp outline (distinct shape & color).
      ctx.fillStyle = color.local;
      ctx.globalAlpha = (0.24 + 0.16 * fresh) * dim;
      ctx.fill();
      ctx.strokeStyle = color.local;
      ctx.lineWidth = isHover ? 2.4 : 1.5;
      ctx.globalAlpha = (0.85 + 0.15 * fresh) * dim;
      ctx.stroke();
    } else {
      // Network fetch (CDN edge or origin): solid vibrant fill settling slightly.
      ctx.fillStyle = color[t.step.source];
      ctx.globalAlpha = (0.72 + 0.28 * fresh) * dim;
      ctx.fill();
      if (isHover) {
        ctx.strokeStyle = ink;
        ctx.lineWidth = 2;
        ctx.globalAlpha = 1;
        ctx.stroke();
      }
    }
  }

  // 7. Current block's rays + tip dots + de-overlapped key labels.
  const placedLabels: { x: number; y: number; w: number; h: number }[] = [];
  for (const ray of activeRays) {
    const dimmed = focus !== null && focus !== ray.keyIndex;
    const a = ray.a - Math.PI / 2;
    const x0 = c + Math.cos(a) * RINGS_A[0][1] * R;
    const y0 = c + Math.sin(a) * RINGS_A[0][1] * R;
    const x1 = c + Math.cos(a) * 0.51 * R;
    const y1 = c + Math.sin(a) * 0.51 * R;

    ctx.save();
    ctx.strokeStyle = ink;
    ctx.globalAlpha = dimmed ? 0.16 : 0.85;
    ctx.lineWidth = dimmed ? 1 : 1.5;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    let endX = x1, endY = y1, labelAngle = a, labelR = 0.51 * R;
    if (ray.fan !== undefined) {
      const f = ray.fan - Math.PI / 2;
      endX = c + Math.cos(f) * 0.99 * R;
      endY = c + Math.sin(f) * 0.99 * R;
      ctx.lineTo(endX, endY);
      labelAngle = f;
      labelR = 0.99 * R;
    }
    ctx.stroke();

    // Endpoint marker dot
    ctx.fillStyle = ink;
    ctx.beginPath();
    ctx.arc(endX, endY, dimmed ? 2 : 3.2, 0, TAU);
    ctx.fill();

    // Key tag near endpoint, nudged if colliding with an earlier label.
    if (!dimmed || focus === null) {
      ctx.font = `${focus === ray.keyIndex ? "600 " : ""}11px ${css("--mono")}`;
      const cos = Math.cos(labelAngle);
      const sin = Math.sin(labelAngle);
      const pad = ray.fan !== undefined ? 10 : 10;
      let lx = c + cos * (labelR + pad);
      let ly = c + sin * (labelR + pad);
      const align: CanvasTextAlign = Math.abs(cos) < 0.28 ? "center" : cos > 0 ? "left" : "right";
      const base: CanvasTextBaseline = Math.abs(sin) < 0.28 ? "middle" : sin > 0 ? "top" : "bottom";
      const tw = ctx.measureText(ray.tag).width + 6;
      const th = 14;
      const boxFor = (px: number, py: number) => ({
        x: align === "center" ? px - tw / 2 : align === "left" ? px : px - tw,
        y: base === "middle" ? py - th / 2 : base === "top" ? py : py - th,
        w: tw,
        h: th,
      });
      const overlaps = (b: { x: number; y: number; w: number; h: number }) =>
        placedLabels.some((o) => b.x < o.x + o.w && b.x + b.w > o.x && b.y < o.y + o.h && b.y + b.h > o.y);
      let box = boxFor(lx, ly);
      for (let step = 1; step <= 4 && overlaps(box); step++) {
        // Try shifting inward/outward or vertically to find clear space.
        const dy = (sin >= 0 ? -1 : 1) * step * 15;
        const cand = boxFor(lx, ly + dy);
        if (!overlaps(cand)) {
          ly += dy;
          box = cand;
          break;
        }
      }
      placedLabels.push(box);
      ctx.textAlign = align;
      ctx.textBaseline = base;
      ctx.lineWidth = 4;
      ctx.strokeStyle = bg;
      ctx.fillStyle = ink;
      ctx.globalAlpha = dimmed ? 0.35 : 0.95;
      ctx.strokeText(ray.tag, lx, ly);
      ctx.fillText(ray.tag, lx, ly);
    }
    ctx.restore();
  }

  // 8. Quiet depth annotations along 12 o'clock spoke so rings are self-explanatory.
  ctx.save();
  ctx.font = `10px ${css("--mono")}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.lineWidth = 4;
  ctx.strokeStyle = bg;
  ctx.fillStyle = muted;
  const ringLabels: [number, string][] = [
    [0.175, "d2"],
    [0.32, "d4"],
    [0.455, "d6"],
    [0.695, "s0"],
    [0.80, "s2"],
    [0.90, "s4"],
  ];
  for (const [rr, txt] of ringLabels) {
    const lx = c;
    const ly = c - rr * R;
    ctx.strokeText(txt, lx, ly);
    ctx.fillText(txt, lx, ly);
  }
  // Tiny "root" label in the center disc
  ctx.fillStyle = bg;
  ctx.globalAlpha = 0.92;
  ctx.font = `9px ${css("--mono")}`;
  ctx.fillText("root", c, c);
  ctx.restore();

  ctx.globalAlpha = 1;
  if (busy && !still) frame = requestAnimationFrame(draw);
}

const redraw = () => frame || (frame = requestAnimationFrame(draw));
addEventListener("resize", redraw);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);

// ---- Sun print pointer interaction (hover tooltip + click to focus) --------

function hitTestCanvas(e: PointerEvent): { tile?: ActiveTile; ray?: ActiveRay } {
  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const c = rect.width / 2;
  const R = rect.width / 2 - 26;
  const dx = x - c;
  const dy = y - c;
  const r = Math.hypot(dx, dy) / R;
  let ang = Math.atan2(dy, dx) + Math.PI / 2;
  if (ang < 0) ang += TAU;

  const angleIn = (a: number, a0: number, a1: number) => {
    if (a1 - a0 >= TAU - 1e-4) return true;
    const norm = (v: number) => ((v % TAU) + TAU) % TAU;
    const na = norm(a);
    const n0 = norm(a0);
    const n1 = norm(a1);
    return n0 <= n1 ? na >= n0 && na <= n1 : na >= n0 || na <= n1;
  };

  // Prefer non-root tiles first if pointer is in their ring, then root.
  for (let i = activeTiles.length - 1; i >= 0; i--) {
    const t = activeTiles[i];
    if (r >= t.r0 - 0.01 && r <= t.r1 + 0.01 && angleIn(ang, t.a0 - 0.015, t.a1 + 0.015)) {
      return { tile: t };
    }
  }
  // Check proximity to rays
  for (const ray of activeRays) {
    const maxR = ray.fan !== undefined ? 1.0 : 0.54;
    const targetAng = ray.fan !== undefined && r > 0.55 ? ray.fan : ray.a;
    let diff = Math.abs(ang - ((targetAng % TAU) + TAU) % TAU);
    if (diff > Math.PI) diff = TAU - diff;
    if (r >= 0.09 && r <= maxR && diff * r * R < 10) {
      return { ray };
    }
  }
  return {};
}

const sunTip = $<HTMLDivElement>("sun-tip");

canvas.addEventListener("pointermove", (e) => {
  const hit = hitTestCanvas(e);
  if (hit.tile) {
    const t = hit.tile;
    const s = t.step;
    hoveredPos = t.pos;
    hoveredKey = t.keyIndex;
    syncKeyHighlight();
    redraw();
    const depthName = s.at.length === 0 ? "root (depth 0)" : `depth ${s.at.length} (${prefix(s.at)})`;
    const trieName = s.kind === "a" ? "Account tile" : "Storage tile";
    const srcText =
      s.source === "local"
        ? "Browser cache · 0 B · 0 ms"
        : s.source === "edge"
          ? `CDN edge cache · ${kb(s.bytes)} · ${Math.round(s.ms)} ms${s.shared ? " (shared)" : ""}`
          : `Origin miss · ${kb(s.bytes)} · ${Math.round(s.ms)} ms`;
    sunTip.hidden = false;
    sunTip.innerHTML =
      `<strong>${trieName} · ${depthName}</strong><br>` +
      `${t.keyTitle}<br>` +
      `<span class="tip-src ${s.source}">${srcText}</span><br>` +
      `<code>${short(s.hash)}</code> · ${s.nodes} nodes · keccak ✓`;
    const box = canvas.parentElement!.getBoundingClientRect();
    sunTip.style.left = `${Math.max(8, Math.min(e.clientX - box.left + 14, box.width - 240))}px`;
    sunTip.style.top = `${Math.max(8, e.clientY - box.top + 14)}px`;
    canvas.style.cursor = "pointer";
  } else if (hit.ray) {
    hoveredPos = null;
    hoveredKey = hit.ray.keyIndex;
    syncKeyHighlight();
    redraw();
    sunTip.hidden = false;
    sunTip.innerHTML = `<strong>${hit.ray.title}</strong><br>Click to pin this path`;
    const box = canvas.parentElement!.getBoundingClientRect();
    sunTip.style.left = `${Math.max(8, Math.min(e.clientX - box.left + 14, box.width - 200))}px`;
    sunTip.style.top = `${Math.max(8, e.clientY - box.top + 14)}px`;
    canvas.style.cursor = "pointer";
  } else {
    if (hoveredPos !== null || hoveredKey !== null) {
      hoveredPos = null;
      hoveredKey = null;
      syncKeyHighlight();
      redraw();
    }
    sunTip.hidden = true;
    canvas.style.cursor = "default";
  }
});

canvas.addEventListener("pointerleave", () => {
  hoveredPos = null;
  hoveredKey = null;
  sunTip.hidden = true;
  syncKeyHighlight();
  redraw();
});

canvas.addEventListener("click", (e) => {
  const hit = hitTestCanvas(e);
  const idx = hit.tile?.keyIndex ?? hit.ray?.keyIndex ?? null;
  pinnedKey = idx === null || pinnedKey === idx ? null : idx;
  syncKeyHighlight();
  redraw();
});

function syncKeyHighlight() {
  const focus = focusedKey();
  const rows = $("keys").children;
  for (let i = 0; i < rows.length; i++) {
    rows[i].classList.toggle("active", focus === i);
    rows[i].classList.toggle("pinned", pinnedKey === i);
    rows[i].classList.toggle("dimmed", focus !== null && focus !== i);
  }
}

// ---- Reading ---------------------------------------------------------------

let data: Data, blocks: Block[], at = 0, playing = false, keys: string[] = [];
const client = new Client(get);
const totals = { origin: 0, originBytes: 0, edge: 0, edgeBytes: 0, local: 0, localSavedBytes: 0 };
const prevRaw = new Map<string, bigint | null>();

function stepLabel(s: Step): string {
  if (s.kind === "a") return s.at.length === 0 ? "root" : `d${s.at.length}`;
  return s.at.length === 0 ? "s0" : `s${s.at.length}`;
}

function stepTitle(s: Step): string {
  const where = s.kind === "a" ? (s.at.length ? `Account depth ${s.at.length} (${prefix(s.at)})` : "Account root") : `Storage depth ${s.at.length} (${prefix(s.at)})`;
  const how =
    s.source === "local"
      ? `reused from browser cache (saved ${kb(s.bytes)})`
      : s.source === "edge"
        ? `fetched from CDN edge (${kb(s.bytes)}, ${Math.round(s.ms)} ms${s.shared ? ", shared with sibling key" : ""})`
        : `fetched from origin (${kb(s.bytes)}, ${Math.round(s.ms)} ms)`;
  return `${where} · ${short(s.hash)} · ${how} · keccak verified`;
}

async function readBlock(i: number) {
  const b = blocks[i];
  $("number").textContent = fmt(b.number);
  $("when").textContent = new Date(b.timestamp * 1000).toISOString().slice(11, 19) + " UTC";
  $("hash").textContent = `block ${short(b.hash)}`;
  $("root-hash").textContent = `stateRoot ${short(b.stateRoot)} ✓`;
  $("root-hash").title = `0x${b.stateRoot}`;
  $<HTMLInputElement>("scrub").value = String(i);
  $("scrub").setAttribute("aria-valuetext", `block ${fmt(b.number)}`);

  const nextRays: ActiveRay[] = [];
  const nextTiles: ActiveTile[] = [];
  const rows = $("keys");

  await Promise.all(
    keys.map(async (key, k) => {
      const row = rows.children[k] as HTMLElement;
      const meta = keyMeta(key);
      try {
        const r = await client.key(b, key);
        const ownerNibbles = nibbles(unhex(r.owner)).slice(0, 8);
        const ownerAngle = frac(ownerNibbles) * TAU;
        const fan = r.slotKey ? ownerAngle - FAN / 2 + frac(r.slotKey.slice(0, 6)) * FAN : undefined;
        const now = performance.now();

        const delta = formatDelta(meta, prevRaw.get(key), r.raw);
        const changed = delta !== null;
        prevRaw.set(key, r.raw);

        nextRays.push({ keyIndex: k, tag: meta.tag, title: meta.title, a: ownerAngle, fan, ownerAngle, born: now, changed });

        // Count network fetches once (from r.seen) and local cache hits per step.
        for (const f of r.seen) {
          if (f.cache === "HIT") {
            totals.edge++;
            totals.edgeBytes += f.bytes;
          } else {
            totals.origin++;
            totals.originBytes += f.bytes;
          }
          log(f, r.owner);
        }
        for (const s of r.steps) {
          if (s.source === "local") {
            totals.local++;
            totals.localSavedBytes += s.bytes;
          }
          const pos = tilePos(s.kind, s.at, r.owner);
          const a = arc(s.kind, s.at, ownerNibbles);
          nextTiles.push({ ...a, pos, keyIndex: k, keyTitle: meta.title, step: s, born: now });
          const existing = marks.get(pos);
          marks.set(pos, { ...a, pos, src: s.source, born: now, hits: (existing?.hits ?? 0) + 1 });
        }

        // Update row value + delta
        const formatted = formatValue(meta, r.value, r.raw);
        const valEl = row.querySelector(".value") as HTMLElement;
        valEl.textContent = formatted.text;
        valEl.title = formatted.title;
        row.classList.remove("changed");
        if (changed) {
          // Retrigger subtle highlight pulse
          void row.offsetWidth;
          row.classList.add("changed");
        }
        const deltaEl = row.querySelector(".delta") as HTMLElement;
        if (delta) {
          deltaEl.textContent = delta;
          deltaEl.className = "delta is-changed";
        } else {
          deltaEl.textContent = i === 0 ? "" : "unchanged";
          deltaEl.className = "delta";
        }

        // Render inline verified tile-walk pills
        const walkEl = row.querySelector(".walk") as HTMLElement;
        let sawStorage = false;
        const pills: string[] = [];
        for (const s of r.steps) {
          if (s.kind === "s" && !sawStorage) {
            sawStorage = true;
            pills.push(`<span class="walk-sep" aria-hidden="true">│</span>`);
          }
          const pos = tilePos(s.kind, s.at, r.owner);
          pills.push(
            `<span class="pill ${s.source}${s.shared ? " shared" : ""}" data-pos="${pos}" title="${stepTitle(s)}">${stepLabel(s)}</span>`,
          );
        }
        const netSteps = r.steps.filter((s) => s.source !== "local" && !s.shared);
        const sharedSteps = r.steps.filter((s) => s.shared);
        const localSteps = r.steps.filter((s) => s.source === "local");
        const parts: string[] = [];
        if (netSteps.length) {
          const netBytes = netSteps.reduce((a, s) => a + s.bytes, 0);
          parts.push(`${netSteps.length} fetched (${kb(netBytes)})`);
        }
        if (sharedSteps.length) parts.push(`${sharedSteps.length} shared`);
        if (localSteps.length) parts.push(`${localSteps.length} cached`);
        walkEl.innerHTML = `<span class="pills">${pills.join("")}</span><span class="walk-sum">${parts.join(" · ")}</span>`;
      } catch (e) {
        row.querySelector(".walk")!.textContent = (e as Error).message;
        row.classList.add("bad");
      }
    }),
  );

  activeRays = nextRays;
  activeTiles = nextTiles;
  updateTotals();
  syncKeyHighlight();
  redraw();
}

function updateTotals() {
  const totalLookups = totals.local + totals.edge + totals.origin;
  const localPct = totalLookups ? Math.round((100 * totals.local) / totalLookups) : 0;
  $("t-local").textContent = `${fmt(totals.local)}`;
  $("t-local-sub").textContent = `0 B · saved ${kb(totals.localSavedBytes)}`;
  $("t-edge").textContent = `${fmt(totals.edge)}`;
  $("t-edge-sub").textContent = kb(totals.edgeBytes);
  $("t-origin").textContent = `${fmt(totals.origin)}`;
  $("t-origin-sub").textContent = kb(totals.originBytes);
  $("totals-note").textContent =
    `${fmt(client.nodes.size)} keccak-verified trie nodes held in memory` +
    (totalLookups ? ` · ${localPct}% of tile lookups answered locally.` : ".");
}

function log(f: Fetched, ownerHex: string) {
  const li = document.createElement("li");
  const src = f.cache === "HIT" ? "edge" : "origin";
  const pos = tilePos(f.kind, f.at, ownerHex);
  li.className = src;
  li.dataset.pos = pos;
  const where =
    f.kind === "a"
      ? f.at.length === 0
        ? "acct root"
        : `acct d${f.at.length} · ${prefix(f.at)}`
      : f.at.length === 0
        ? "stor root"
        : `stor d${f.at.length} · ${prefix(f.at)}`;
  li.innerHTML =
    `<span class="where">${where}</span>` +
    `<code title="0x${f.hash}">${short(f.hash)}</code>` +
    `<span class="sz">${kb(f.bytes)}</span>` +
    `<span class="src-lbl">${src === "edge" ? "edge" : "origin"}</span>` +
    `<span class="ms">${Math.round(f.ms)} ms</span>`;
  const ol = $("log");
  ol.prepend(li);
  while (ol.children.length > 8) ol.lastChild!.remove();
}

function renderKeys() {
  $("keys").innerHTML = keys
    .map((k, i) => {
      const m = keyMeta(k);
      return (
        `<li data-i="${i}">` +
        `<div class="k-top">` +
        `<div><span class="name">${m.title}</span> <span class="sub">${m.subtitle}</span></div>` +
        `<div class="val-col"><span class="value">…</span><span class="delta"></span></div>` +
        `</div>` +
        `<div class="k-bot">` +
        `<div class="walk"></div>` +
        (i >= 3 ? `<button class="drop" data-drop="${i}" aria-label="Stop reading ${m.title}">Remove</button>` : "") +
        `</div>` +
        `</li>`
      );
    })
    .join("");
  syncKeyHighlight();
}

async function play() {
  playing = true;
  $("play").textContent = "Pause";
  while (playing) {
    const t = performance.now();
    await readBlock(at);
    if (at === blocks.length - 1) break;
    await new Promise((r) => setTimeout(r, Math.max(0, 1600 - (performance.now() - t))));
    if (playing) at++;
  }
  playing = false;
  $("play").textContent = at === blocks.length - 1 ? "Replay" : "Play";
}

async function start() {
  data = await (await fetch("/data.json")).json();
  buildSlotIndex(data.hot);
  ground = data.print.map((p) => {
    const [head, at] = p.split("/");
    return arc(head[0] as "a" | "s", hexNibbles(at), hexNibbles(head.slice(1)));
  });
  redraw();
  charts();
  addEventListener("resize", charts);

  // Pick a deterministic-friendly cold account (or random) alongside the 3 hot featured keys.
  keys = [data.hot[0], data.hot[1], data.hot[2], data.cold[Math.floor(Math.random() * data.cold.length)]];
  renderKeys();

  // Cross-highlighting between key rows, pills, tile log, and sun print.
  const keyList = $("keys");
  keyList.addEventListener("pointerover", (e) => {
    const el = e.target as HTMLElement;
    const pill = el.closest<HTMLElement>(".pill");
    const li = el.closest<HTMLElement>("li[data-i]");
    hoveredPos = pill?.dataset.pos ?? null;
    hoveredKey = li ? Number(li.dataset.i) : null;
    syncKeyHighlight();
    redraw();
  });
  keyList.addEventListener("pointerleave", () => {
    hoveredPos = null;
    hoveredKey = null;
    syncKeyHighlight();
    redraw();
  });
  keyList.addEventListener("click", (e) => {
    const el = e.target as HTMLElement;
    const drop = el.dataset.drop;
    if (drop !== undefined) {
      const idx = Number(drop);
      const removed = keys.splice(idx, 1)[0];
      prevRaw.delete(removed);
      if (pinnedKey === idx) pinnedKey = null;
      else if (pinnedKey !== null && pinnedKey > idx) pinnedKey--;
      renderKeys();
      if (!playing) readBlock(at);
      return;
    }
    const li = el.closest<HTMLElement>("li[data-i]");
    if (li) {
      const idx = Number(li.dataset.i);
      pinnedKey = pinnedKey === idx ? null : idx;
      syncKeyHighlight();
      redraw();
    }
  });

  const logList = $("log");
  logList.addEventListener("pointerover", (e) => {
    const li = (e.target as HTMLElement).closest<HTMLElement>("li[data-pos]");
    hoveredPos = li?.dataset.pos ?? null;
    redraw();
  });
  logList.addEventListener("pointerleave", () => {
    hoveredPos = null;
    redraw();
  });

  $("status").textContent = `Checking ${data.hashes.length} block headers back from the pinned head…`;
  let got = 0;
  blocks = await chain(data.hashes, data.head, async (h) => (await get(`/v1/h/${h}`)).body, () => {
    $("status").textContent = `Checking block headers back from the pinned head: ${++got} of ${data.hashes.length}.`;
  });
  $("status").textContent = `${blocks.length} headers verified by parentHash up to the beacon-finalized head.`;

  const scrub = $<HTMLInputElement>("scrub");
  scrub.max = String(blocks.length - 1);
  scrub.disabled = false;
  for (const id of ["play", "prev", "next", "add"]) $<HTMLButtonElement>(id).disabled = false;
  scrub.addEventListener("change", () => ((playing = false), (at = +scrub.value), prevRaw.clear(), readBlock(at)));
  $("prev").addEventListener("click", () => ((playing = false), (at = Math.max(0, at - 1)), prevRaw.clear(), readBlock(at)));
  $("next").addEventListener("click", () => ((playing = false), (at = Math.min(blocks.length - 1, at + 1)), readBlock(at)));
  $("play").addEventListener("click", () => {
    if (playing) return void (playing = false);
    if (at === blocks.length - 1) {
      at = 0;
      prevRaw.clear();
    }
    play();
  });
  $("add").addEventListener("click", () => {
    // Prefer readable known keys first, then mix in hot/cold keys.
    const pool = [...data.hot, ...data.cold].filter((k) => !keys.includes(k));
    if (!pool.length) return;
    keys.push(pool[Math.floor(Math.random() * Math.min(pool.length, 40))]);
    renderKeys();
    if (!playing) readBlock(at);
  });
  play();
}

// ---- The load test ---------------------------------------------------------

function charts() {
  const rows = data.load.rows;
  const svgNS = "http://www.w3.org/2000/svg";
  const el = (tag: string, attrs: Record<string, string | number>, parent: Element) => {
    const e = document.createElementNS(svgNS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
    parent.append(e);
    return e;
  };
  const tip = $("tip");
  const hitRects: SVGRectElement[][] = rows.map(() => []);

  const highlightBlock = (idx: number | null) => {
    hitRects.forEach((pair, i) => {
      for (const r of pair) r.classList.toggle("active", idx === i);
    });
  };

  for (const [id, col, max, ticks] of [
    ["requests", 2, 18000, [0, 5000, 10000, 15000]],
    ["origin", 3, 550, [0, 250, 500]],
  ] as const) {
    const box = $(id);
    box.innerHTML = "";
    const W = box.clientWidth;
    if (!W) continue;
    // Dedicated top label band (T = 26) so steady-state averages NEVER collide with bars or dashed line.
    const H = id === "requests" ? 216 : 172;
    const L = 44, B = 18, T = 26;
    const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-labelledby": `${id}-title` }, box);
    const x = (i: number) => L + ((W - L) * i) / rows.length;
    const y = (v: number) => H - B - ((H - B - T) * v) / max;
    const bw = Math.max(1, (W - L) / rows.length - 2);

    for (const t of ticks) {
      el("line", { x1: L, x2: W, y1: y(t), y2: y(t), class: "grid" }, svg);
      el("text", { x: L - 6, y: y(t), class: "tick", "text-anchor": "end", "dominant-baseline": "middle" }, svg).textContent =
        t >= 1000 ? `${t / 1000}k` : String(t);
    }

    rows.forEach((r, i) => {
      if (i && r[1] !== rows[i - 1][1]) el("line", { x1: x(i) - 1, x2: x(i) - 1, y1: 4, y2: H - B, class: "phase" }, svg);
      const h = Math.max(1, H - B - y(r[col]));
      el("rect", { x: x(i), y: H - B - h, width: bw, height: h, rx: Math.min(2, bw / 2), class: id === "requests" ? "bar-edge" : "bar-origin" }, svg);
    });

    if (id === "origin") {
      const d = rows.slice(1).map((r, i) => `${i ? "L" : "M"}${x(i + 1)},${y(r[4])}H${x(i + 1) + bw + 2}`).join("");
      el("path", { d, class: "ceiling" }, svg);
    }

    // Each phase's steady average, placed cleanly in the top label band above all bars/ceiling.
    let s0 = 0;
    rows.forEach((r, i) => {
      if (i < rows.length - 1 && rows[i + 1][1] === r[1]) return;
      const steady = rows.slice(s0 + 3, i + 1);
      const avgReq = steady.reduce((a, q) => a + q[2], 0) / steady.length;
      const avgVal = steady.reduce((a, q) => a + q[col], 0) / steady.length;
      const labelTxt =
        id === "requests"
          ? `${fmt(Math.round(avgVal))} / block`
          : `${fmt(Math.round(avgVal))} / block · ${(100 - (100 * avgVal) / avgReq).toFixed(1)}% cached`;
      el("text", { x: x(s0) + 5, y: 14, class: "avg" }, svg).textContent = labelTxt;
      s0 = i + 1;
    });

    // Linked hover targets across both charts.
    rows.forEach((r, i) => {
      const hit = el("rect", { x: x(i) - 1, y: T - 4, width: bw + 2, height: H - B - T + 4, class: "hit", tabindex: -1 }, svg) as SVGRectElement;
      hitRects[i].push(hit);
      hit.addEventListener("pointerenter", (e) => {
        highlightBlock(i);
        const pct = r[2] ? (100 - (100 * r[3]) / r[2]).toFixed(1) : "0.0";
        tip.hidden = false;
        tip.innerHTML =
          `<strong>Block ${fmt(r[0])}</strong><br>` +
          `${fmt(r[1])} readers<br>` +
          `${fmt(r[2])} requests<br>` +
          `${fmt(r[3])} reached origin (${pct}% cached)<br>` +
          `${fmt(r[4])} tiles changed`;
        const p = e as PointerEvent;
        const wrap = $("load-charts").getBoundingClientRect();
        tip.style.left = `${Math.max(8, Math.min(p.clientX - wrap.left + 12, wrap.width - 210))}px`;
        tip.style.top = `${Math.max(8, p.clientY - wrap.top + 12)}px`;
      });
      hit.addEventListener("pointerleave", () => {
        highlightBlock(null);
        tip.hidden = true;
      });
    });
  }

  // The phases, labelled once above the first chart.
  const phases = $("phases");
  phases.innerHTML = "";
  let s = 0;
  rows.forEach((r, i) => {
    if (i === rows.length - 1 || rows[i + 1][1] !== r[1]) {
      const span = document.createElement("span");
      span.style.flex = String(i + 1 - s);
      span.textContent = `${fmt(r[1])} readers`;
      phases.append(span);
      s = i + 1;
    }
  });

  // The table view.
  const groups = new Map<number, number[][]>();
  for (const r of rows) groups.set(r[1], [...(groups.get(r[1]) ?? []), r]);
  $("table").innerHTML = [...groups]
    .map(([n, rs]) => {
      const steady = rs.slice(3);
      const avg = (c: number) => steady.reduce((a, r) => a + r[c], 0) / steady.length;
      return `<tr><td>${fmt(n)}</td><td>${fmt(Math.round(avg(2)))}</td><td>${fmt(Math.round(avg(3)))}</td><td>${fmt(Math.round(avg(4)))}</td><td>${(100 - (100 * avg(3)) / avg(2)).toFixed(1)}%</td></tr>`;
    })
    .join("");
}

start().catch((e) => ($("status").textContent = `Stopped: ${(e as Error).message}. Reload to try again.`));
