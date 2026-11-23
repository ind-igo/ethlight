// The page: a single-read ethlight instrument — pick one Ethereum address or
// storage slot, watch its Merkle tile walk ripple outward across the sun print,
// see browser vs. CDN vs. origin caching block by block, plus the load test.

import { chain, Client, keccak, type Block, type Fetched, type Step, nibbles, prefix, unhex } from "./client.ts";
import { verifyHead } from "./head.ts";

/** The single trust anchor: a mainnet finalized beacon checkpoint block root
 *  (slot 15,700,640). Everything after this is checked cryptographically in
 *  the browser (BLS12-381 sync-committee signatures, SSZ proofs, RLP header
 *  parentHash chain, and keccak-verified Merkle tiles). */
const CHECKPOINT = "1d68d87a9d6cb312fd980bfc7c61491b4750145f0b2b69b051808269a2d4f7e5";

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

// ---- Curated single-read choices & decoders --------------------------------

const KNOWN_CONTRACTS: Record<string, { name: string; short: string; kind?: "erc20" | "univ3"; decimals?: number; balanceSlot?: number; symbol?: string }> = {
  "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2": { name: "WETH", short: "WETH", kind: "erc20", decimals: 18, balanceSlot: 3, symbol: "WETH" },
  "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": { name: "USDC", short: "USDC", kind: "erc20", decimals: 6, balanceSlot: 9, symbol: "USDC" },
  "0xdac17f958d2ee523a2206206994597c13d831ec7": { name: "USDT", short: "USDT", kind: "erc20", decimals: 6, balanceSlot: 2, symbol: "USDT" },
  "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599": { name: "WBTC", short: "WBTC", kind: "erc20", decimals: 8, balanceSlot: 0, symbol: "WBTC" },
  "0x6b175474e89094c44da98b954eedeac495271d0f": { name: "DAI", short: "DAI", kind: "erc20", decimals: 18, balanceSlot: 2, symbol: "DAI" },
  "0x000000000004444c5dc75cb358380d2e3de08a90": { name: "Uniswap v4 PoolManager", short: "Uni v4" },
  "0xe0554a476a092703abdb3ef35c80e0d76d32939f": { name: "Uniswap v3 USDC/ETH 0.01%", short: "Uni v3 1bp", kind: "univ3" },
  "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640": { name: "Uniswap v3 USDC/ETH 0.05%", short: "Uni v3 5bp", kind: "univ3" },
  "0x4838b106fce9647bdf1e7877bf73ce8b0bad5f97": { name: "rsync-builder", short: "rsync-builder" },
};

type Preset = { id: string; label: string; key: string };

const PRESETS: Preset[] = [
  { id: "ethusd", label: "ETH/USD", key: "0xe0554a476a092703abdb3ef35c80e0d76d32939f:0x0000000000000000000000000000000000000000000000000000000000000000" },
  { id: "usdc", label: "USDC · Uni v4", key: "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48:0x3c2304a4bd8ffa93cccd3b8e4c28dbcd5c94236b1a7b40e3dc80ba6953b4cc7a" },
  { id: "weth", label: "WETH", key: "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2" },
  { id: "builder", label: "rsync-builder", key: "0x4838b106fce9647bdf1e7877bf73ce8b0bad5f97" },
];

type KeyMeta = {
  title: string;
  tag: string;
  context: string;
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
      context: known ? `${short(addr.slice(2))} · ETH balance` : `0x${short(addr.slice(2))} · quiet account balance`,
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
      context: `${known.name} contract · ${holder.holderName} balanceOf slot`,
      decimals: known.decimals,
      unit: known.symbol,
      slotKind: "erc20-bal",
    };
  }
  const slotNum = BigInt(slotNorm);
  if (known?.kind === "univ3" && slotNum === 0n) {
    return {
      title: `ETH/USD`,
      tag: `ETH/USD`,
      context: `${baseName} · storage slot0 (sqrtPriceX96)`,
      slotKind: "univ3-slot0",
    };
  }
  const slotLabel = slotNum < 1000n ? `slot ${slotNum}` : `slot ${short(slotNorm.slice(2))}`;
  return {
    title: `${baseName}, ${slotLabel}`,
    tag: baseShort,
    context: `${short(addr.slice(2))} · contract storage`,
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

function decodeUniv3EthUsd(v: bigint): number {
  const sqrtPriceX96 = v & ((1n << 160n) - 1n);
  if (sqrtPriceX96 === 0n) return 0;
  const ratio = Number(sqrtPriceX96) / 2 ** 96;
  return 1e12 / (ratio * ratio);
}

function formatValue(meta: KeyMeta, value: string, raw: bigint | null): { text: string; title: string } {
  if (value === "absent" || raw === null) return { text: "no account", title: "absent" };
  if (meta.unit === "ETH") return { text: `${formatUnits(raw, 18, 4)} ETH`, title: value };
  if (meta.slotKind === "erc20-bal" && meta.decimals !== undefined && meta.unit) {
    const frac = meta.decimals >= 8 ? 4 : 2;
    return { text: `${formatUnits(raw, meta.decimals, frac)} ${meta.unit}`, title: `${raw.toString()} raw units` };
  }
  if (meta.slotKind === "univ3-slot0") {
    const usd = decodeUniv3EthUsd(raw);
    return {
      text: `$${usd.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`,
      title: `slot0: 0x${raw.toString(16)}`,
    };
  }
  if (raw <= 9_007_199_254_740_991n) return { text: raw.toLocaleString("en-US"), title: `0x${raw.toString(16)}` };
  const h = raw.toString(16);
  return { text: `0x${h.slice(0, 6)}…${h.slice(-4)}`, title: `0x${h}` };
}

function formatDelta(meta: KeyMeta, prev: bigint | null | undefined, next: bigint | null): string | null {
  if (prev === undefined || prev === null || next === null || prev === next) return null;
  if (meta.unit === "ETH") {
    const d = next - prev;
    const txt = formatUnits(d, 18, 4);
    return txt === "0" || txt === "-0" ? "changed" : `${d > 0n ? "+" : ""}${txt} ETH`;
  }
  if (meta.slotKind === "erc20-bal" && meta.decimals !== undefined && meta.unit) {
    const d = next - prev;
    const txt = formatUnits(d, meta.decimals, meta.decimals >= 8 ? 4 : 2);
    return txt === "0" || txt === "-0" ? "changed" : `${d > 0n ? "+" : ""}${txt} ${meta.unit}`;
  }
  if (meta.slotKind === "univ3-slot0") {
    const d = decodeUniv3EthUsd(next) - decodeUniv3EthUsd(prev);
    if (Math.abs(d) < 0.005) return "changed";
    return `${d > 0 ? "+" : "-"}$${Math.abs(d).toFixed(2)}`;
  }
  return "changed";
}

// ---- The sun print (single luminous ray + cyanotype memory) ----------------

type Arc = { r0: number; r1: number; a0: number; a1: number };
type Mark = Arc & { pos: string; hits: number };
type ActiveTile = Arc & { pos: string; ringOrder: number; step: Step; born: number; sameKey: boolean };
type ActiveRay = { key: string; tag: string; a: number; fan?: number; ownerAngle: number; born: number; pulseBorn: number };

const marks = new Map<string, Mark>();
let activeTiles: ActiveTile[] = [];
let activeRay: ActiveRay | null = null;
let hoveredPos: string | null = null;
let peekPos: string | null = null;

type KeyPoint = {
  key: string;
  meta: KeyMeta;
  ownerAngle: number;
  fanAngle?: number;
  isStorage: boolean;
};
let keyIndex: KeyPoint[] = [];
let hoverPick: KeyPoint | null = null;

function buildKeyIndex(hot: string[], cold: string[]) {
  const seen = new Set<string>();
  const ownerAngles = new Map<string, number>();
  const ownerAngleOf = (addr: string) => {
    let a = ownerAngles.get(addr);
    if (a === undefined) {
      a = frac(nibbles(unhex(keccak(unhex(addr)))).slice(0, 8)) * TAU;
      ownerAngles.set(addr, a);
    }
    return a;
  };
  keyIndex = [];
  for (const key of [...hot, ...cold]) {
    if (seen.has(key)) continue;
    seen.add(key);
    const [rawAddr, rawSlot] = key.split(":");
    const addr = rawAddr.toLowerCase();
    const oa = ownerAngleOf(addr);
    let fanAngle: number | undefined;
    if (rawSlot) {
      const k = nibbles(unhex(keccak(unhex(rawSlot.replace(/^0x/, "").padStart(64, "0")))));
      fanAngle = ((oa - FAN / 2 + frac(k.slice(0, 6)) * FAN) % TAU + TAU) % TAU;
    }
    keyIndex.push({ key, meta: keyMeta(key), ownerAngle: oa, fanAngle, isStorage: Boolean(rawSlot) });
  }
}

const RINGS_A: [number, number][] = [[0, 0.085], [0.11, 0.235], [0.255, 0.38], [0.40, 0.51], [0.525, 0.555]];
const RINGS_S: [number, number][] = [[0.65, 0.735], [0.755, 0.84], [0.86, 0.94], [0.955, 0.995], [0.995, 1.0]];
const DIVIDER_R = 0.59;
const FAN = 0.34;
const frac = (p: number[]) => p.reduce((a, n, i) => a + n / 16 ** (i + 1), 0);
const TAU = Math.PI * 2;
const RIPPLE_MS = 52;

function tilePos(kind: "a" | "s", at: number[], ownerHex: string): string {
  return kind === "a" ? `a/${prefix(at)}` : `s${ownerHex.slice(0, 8)}/${prefix(at)}`;
}

function ringOrder(kind: "a" | "s", at: number[]): number {
  const ring = Math.min(Math.floor(at.length / 2), 4);
  return kind === "a" ? ring : 4 + ring;
}

function arc(kind: "a" | "s", at: number[], owner: number[]): Arc {
  const ring = Math.min(Math.floor(at.length / 2), 4);
  const span = kind === "a" ? TAU : FAN;
  const w = Math.max(span / 16 ** at.length, kind === "a" ? 0.028 : 0.02);
  const start = kind === "a" ? 0 : frac(owner) * TAU - FAN / 2;
  const mid = start + (frac(at) + 16 ** -at.length / 2) * span;
  const [r0, r1] = (kind === "a" ? RINGS_A : RINGS_S)[ring];
  if (kind === "a" && !at.length) return { r0, r1, a0: 0, a1: TAU };
  return { r0, r1, a0: mid - w / 2, a1: mid + w / 2 };
}

let ground: Arc[] = [];
const hexNibbles = (s: string) => (s === "-" ? [] : [...s].map((c) => parseInt(c, 16)));

const canvas = $<HTMLCanvasElement>("sun");
const ctx = canvas.getContext("2d")!;
let frame = 0;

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

  // Subtle architectural tint separating inner Account Trie from outer Storage band.
  ctx.save();
  ctx.fillStyle = ink;
  ctx.globalAlpha = 0.024;
  ctx.beginPath();
  ctx.arc(c, c, 0.56 * R, 0, TAU);
  ctx.fill();
  ctx.restore();

  // 1. Account trie ring guides & 16 nibble spokes.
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

  // 2. Dashed divider carrying 0..f nibble labels.
  ctx.save();
  ctx.strokeStyle = muted;
  ctx.globalAlpha = 0.38;
  ctx.setLineDash([3, 4]);
  ctx.beginPath();
  ctx.arc(c, c, DIVIDER_R * R, 0, TAU);
  ctx.stroke();
  ctx.restore();

  // Outer storage ring guides (quiet when reading account-only, clearer when storage is active).
  const hasStorage = activeRay?.fan !== undefined;
  ctx.save();
  ctx.strokeStyle = faint;
  ctx.globalAlpha = hasStorage ? 0.85 : 0.42;
  for (const [, r1] of RINGS_S.slice(0, 3)) {
    ctx.beginPath();
    ctx.arc(c, c, r1 * R + 1, 0, TAU);
    ctx.stroke();
  }
  ctx.restore();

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

  // 3. Unfolded storage fan envelope (ONLY when reading a storage slot!).
  if (activeRay && activeRay.fan !== undefined) {
    const a0 = activeRay.ownerAngle - FAN / 2 - Math.PI / 2;
    const a1 = activeRay.ownerAngle + FAN / 2 - Math.PI / 2;
    const mid = activeRay.ownerAngle - Math.PI / 2;
    ctx.save();
    ctx.fillStyle = ink;
    ctx.globalAlpha = 0.045;
    ctx.beginPath();
    ctx.arc(c, c, RINGS_S[3][1] * R, a0, a1);
    ctx.arc(c, c, RINGS_S[0][0] * R, a1, a0, true);
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = ink;
    ctx.globalAlpha = 0.38;
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(c + Math.cos(a0) * RINGS_S[0][0] * R, c + Math.sin(a0) * RINGS_S[0][0] * R);
    ctx.lineTo(c + Math.cos(a0) * RINGS_S[3][1] * R, c + Math.sin(a0) * RINGS_S[3][1] * R);
    ctx.moveTo(c + Math.cos(a1) * RINGS_S[0][0] * R, c + Math.sin(a1) * RINGS_S[0][0] * R);
    ctx.lineTo(c + Math.cos(a1) * RINGS_S[3][1] * R, c + Math.sin(a1) * RINGS_S[3][1] * R);
    ctx.stroke();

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

  // 4. Blueprint backdrop (500-key load-test footprint, whisper quiet).
  ctx.fillStyle = ink;
  ctx.globalAlpha = 0.042;
  for (const g of ground) {
    traceArc(g);
    ctx.fill();
  }

  // 5. Cyanotype print memory: keys you visited earlier stay softly exposed.
  const activePositions = new Set(activeTiles.map((t) => t.pos));
  for (const m of marks.values()) {
    if (activePositions.has(m.pos)) continue;
    ctx.fillStyle = ink;
    ctx.globalAlpha = Math.min(0.22, 0.11 + Math.log2(m.hits + 1) * 0.035);
    traceArc(m);
    ctx.fill();
  }

  // 6. Active single-read tiles: ripple on key switch; stay steady and pulse newly fetched on new blocks.
  let busy = false;
  const focusPos = hoveredPos ?? peekPos;
  for (const t of activeTiles) {
    const isSpot = focusPos === t.pos;
    const delay = still || t.sameKey ? 0 : t.ringOrder * RIPPLE_MS;
    const elapsed = still ? 1e9 : now - t.born - delay;
    if (elapsed < 0) {
      busy = true;
      continue;
    }
    const reveal = still || t.sameKey ? 1 : Math.min(1, elapsed / 140);
    const fresh = still ? 0 : t.sameKey && t.step.source === "local" ? 0 : Math.max(0, 1 - elapsed / 1200);
    if (reveal < 1 || fresh > 0) busy = true;

    traceArc(t);
    if (t.step.source === "local") {
      ctx.fillStyle = color.local;
      ctx.globalAlpha = (0.26 + 0.16 * fresh) * reveal;
      ctx.fill();
      ctx.strokeStyle = color.local;
      ctx.lineWidth = isSpot ? 2.8 : 1.8;
      ctx.globalAlpha = (0.9 + 0.1 * fresh) * reveal;
      ctx.stroke();
    } else {
      ctx.fillStyle = color[t.step.source];
      ctx.globalAlpha = (0.78 + 0.22 * fresh) * reveal;
      ctx.fill();
      if (isSpot) {
        ctx.strokeStyle = ink;
        ctx.lineWidth = 2.4;
        ctx.globalAlpha = 1;
        ctx.stroke();
      }
    }
  }

  // 7. The single ray: sweeps out on key change; stays steady and pulses lightly on each new block.
  if (activeRay) {
    const ray = activeRay;
    const a = ray.a - Math.PI / 2;
    const totalMs = (ray.fan !== undefined ? 7 : 3) * RIPPLE_MS + 140;
    const prog = still ? 1 : Math.min(1, Math.max(0, (now - ray.born) / totalMs));
    const pulseAge = still ? 1e9 : now - ray.pulseBorn;
    const pulseT = pulseAge < 520 ? pulseAge / 520 : 1;
    const pulseGlow = pulseT < 1 ? Math.sin(pulseT * Math.PI) : 0;
    if (prog < 1 || pulseT < 1) busy = true;

    const rStart = RINGS_A[0][1];
    const rAcct = 0.51;
    const rMax = ray.fan !== undefined ? 0.99 : rAcct;
    const curR = rStart + (rMax - rStart) * prog;

    const traceRayPath = () => {
      ctx.beginPath();
      ctx.moveTo(c + Math.cos(a) * rStart * R, c + Math.sin(a) * rStart * R);
      const acctReach = Math.min(curR, rAcct);
      const x1 = c + Math.cos(a) * acctReach * R;
      const y1 = c + Math.sin(a) * acctReach * R;
      ctx.lineTo(x1, y1);
      if (ray.fan !== undefined && curR > rAcct) {
        const f = ray.fan - Math.PI / 2;
        const fanFrac = (curR - rAcct) / (0.99 - rAcct);
        const sx = c + Math.cos(a) * rAcct * R;
        const sy = c + Math.sin(a) * rAcct * R;
        const tx = c + Math.cos(f) * 0.99 * R;
        const ty = c + Math.sin(f) * 0.99 * R;
        ctx.lineTo(sx + (tx - sx) * fanFrac, sy + (ty - sy) * fanFrac);
      }
    };

    ctx.save();
    // Subtle luminous flash along the steady ray when a new block arrives
    if (pulseGlow > 0 && prog >= 1) {
      ctx.strokeStyle = color.edge;
      ctx.globalAlpha = 0.42 * pulseGlow;
      ctx.lineWidth = 4.5;
      traceRayPath();
      ctx.stroke();
    }
    ctx.strokeStyle = ink;
    ctx.globalAlpha = 0.88 + 0.12 * pulseGlow;
    ctx.lineWidth = 1.9;
    traceRayPath();
    ctx.stroke();

    const labelAngle = ray.fan !== undefined && curR > rAcct ? ray.fan - Math.PI / 2 : a;
    const labelR = (ray.fan !== undefined && curR > rAcct ? 0.99 : rAcct) * R;

    if (prog > 0.85) {
      const finalX = ray.fan !== undefined ? c + Math.cos(ray.fan - Math.PI / 2) * 0.99 * R : c + Math.cos(a) * rAcct * R;
      const finalY = ray.fan !== undefined ? c + Math.sin(ray.fan - Math.PI / 2) * 0.99 * R : c + Math.sin(a) * rAcct * R;
      if (pulseGlow > 0) {
        ctx.strokeStyle = color.edge;
        ctx.globalAlpha = 0.55 * (1 - pulseT);
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(finalX, finalY, 5.5 + 8 * pulseT, 0, TAU);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      ctx.fillStyle = bg;
      ctx.beginPath();
      ctx.arc(finalX, finalY, 5.5, 0, TAU);
      ctx.fill();
      ctx.strokeStyle = ink;
      ctx.lineWidth = 1.7;
      ctx.stroke();
      ctx.fillStyle = ink;
      ctx.beginPath();
      ctx.arc(finalX, finalY, 2.8, 0, TAU);
      ctx.fill();
    }

    ctx.font = `600 11px ${css("--mono")}`;
    const cos = Math.cos(labelAngle);
    const sin = Math.sin(labelAngle);
    const lx = c + cos * (labelR + 12);
    const ly = c + sin * (labelR + 12);
    ctx.textAlign = Math.abs(cos) < 0.28 ? "center" : cos > 0 ? "left" : "right";
    ctx.textBaseline = Math.abs(sin) < 0.28 ? "middle" : sin > 0 ? "top" : "bottom";
    ctx.lineWidth = 4;
    ctx.strokeStyle = bg;
    ctx.fillStyle = ink;
    ctx.strokeText(ray.tag, lx, ly);
    ctx.fillText(ray.tag, lx, ly);
    ctx.restore();
  }

  // 7b. Ghost preview ray when hovering another spot on the disk to pick a key.
  if (hoverPick) {
    const a = hoverPick.ownerAngle - Math.PI / 2;
    const x0 = c + Math.cos(a) * RINGS_A[0][1] * R;
    const y0 = c + Math.sin(a) * RINGS_A[0][1] * R;
    const x1 = c + Math.cos(a) * 0.51 * R;
    const y1 = c + Math.sin(a) * 0.51 * R;
    ctx.save();
    ctx.strokeStyle = ink;
    ctx.globalAlpha = 0.42;
    ctx.lineWidth = 1.25;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    let px = x1, py = y1;
    if (hoverPick.fanAngle !== undefined) {
      const f = hoverPick.fanAngle - Math.PI / 2;
      px = c + Math.cos(f) * 0.99 * R;
      py = c + Math.sin(f) * 0.99 * R;
      ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = ink;
    ctx.globalAlpha = 0.65;
    ctx.beginPath();
    ctx.arc(px, py, 3.5, 0, TAU);
    ctx.fill();
    ctx.restore();
  }

  // 8. Quiet depth annotations along 12 o'clock spoke.
  ctx.save();
  ctx.font = `10px ${css("--mono")}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.lineWidth = 4;
  ctx.strokeStyle = bg;
  ctx.fillStyle = muted;
  for (const [rr, txt] of [
    [0.175, "d2"],
    [0.32, "d4"],
    [0.455, "d6"],
    [0.695, "s0"],
    [0.80, "s2"],
    [0.90, "s4"],
  ] as [number, string][]) {
    ctx.globalAlpha = txt.startsWith("s") && !hasStorage ? 0.55 : 1;
    ctx.strokeText(txt, c, c - rr * R);
    ctx.fillText(txt, c, c - rr * R);
  }
  ctx.fillStyle = bg;
  ctx.globalAlpha = 0.94;
  ctx.font = `9px ${css("--mono")}`;
  ctx.fillText("root", c, c);
  ctx.restore();

  ctx.globalAlpha = 1;
  if (busy && !still) frame = requestAnimationFrame(draw);
}

const redraw = () => frame || (frame = requestAnimationFrame(draw));
addEventListener("resize", redraw);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);

// ---- Sun print pointer interaction -----------------------------------------

function pointerPolar(e: PointerEvent) {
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
  return { r, ang };
}

function angDist(a: number, b: number): number {
  const d = Math.abs(((a - b) % TAU + TAU) % TAU);
  return d > Math.PI ? TAU - d : d;
}

function nearestKeyAt(r: number, ang: number): KeyPoint | null {
  if (!keyIndex.length || r < 0.095 || r > 1.05) return null;
  const inStorage = r > DIVIDER_R;
  let best: KeyPoint | null = null;
  let bestD = Infinity;
  if (inStorage) {
    for (const kp of keyIndex) {
      if (!kp.isStorage || kp.fanAngle === undefined) continue;
      const d = angDist(ang, kp.fanAngle);
      if (d < bestD) {
        bestD = d;
        best = kp;
      }
    }
    if (best && bestD < 0.18) return best;
  }
  // Account trie (or outer rim gap with no nearby storage fan): pick nearest account at this angle.
  best = null;
  bestD = Infinity;
  for (const kp of keyIndex) {
    // Prefer account-only keys in the account band, unless a storage contract is much closer.
    const penalty = !inStorage && kp.isStorage ? 0.012 : 0;
    const d = angDist(ang, kp.ownerAngle) + penalty;
    if (d < bestD) {
      bestD = d;
      best = kp;
    }
  }
  return best && bestD < 0.2 ? best : null;
}

function hitTestCanvas(e: PointerEvent): ActiveTile | undefined {
  const { r, ang } = pointerPolar(e);

  const angleIn = (a: number, a0: number, a1: number) => {
    if (a1 - a0 >= TAU - 1e-4) return true;
    const norm = (v: number) => ((v % TAU) + TAU) % TAU;
    const na = norm(a);
    const n0 = norm(a0);
    const n1 = norm(a1);
    return n0 <= n1 ? na >= n0 && na <= n1 : na >= n0 || na <= n1;
  };

  for (let i = activeTiles.length - 1; i >= 0; i--) {
    const t = activeTiles[i];
    if (r >= t.r0 - 0.012 && r <= t.r1 + 0.012 && angleIn(ang, t.a0 - 0.018, t.a1 + 0.018)) {
      return t;
    }
  }
  return undefined;
}

const sunTip = $<HTMLDivElement>("sun-tip");

canvas.addEventListener("pointermove", (e) => {
  const hit = hitTestCanvas(e);
  if (hit) {
    const s = hit.step;
    hoveredPos = hit.pos;
    hoverPick = null;
    redraw();
    const depthName = s.at.length === 0 ? "root (depth 0)" : `depth ${s.at.length} (${prefix(s.at)})`;
    const trieName = s.kind === "a" ? "Account tile" : "Storage tile";
    const srcText =
      s.source === "local"
        ? "Browser cache · 0 B · 0 ms"
        : s.source === "edge"
          ? `CDN edge cache · ${kb(s.bytes)} · ${Math.round(s.ms)} ms`
          : `Origin miss · ${kb(s.bytes)} · ${Math.round(s.ms)} ms`;
    sunTip.hidden = false;
    sunTip.innerHTML =
      `<strong>${trieName} · ${depthName}</strong><br>` +
      `<span class="tip-src ${s.source}">${srcText}</span><br>` +
      `<code>${short(s.hash)}</code> · ${s.nodes} nodes · keccak ✓`;
    const box = canvas.parentElement!.getBoundingClientRect();
    sunTip.style.left = `${Math.max(8, Math.min(e.clientX - box.left + 14, box.width - 235))}px`;
    sunTip.style.top = `${Math.max(8, e.clientY - box.top + 14)}px`;
    canvas.style.cursor = "pointer";
    return;
  }

  const { r, ang } = pointerPolar(e);
  const pick = nearestKeyAt(r, ang);
  if (pick && pick.key !== currentKey) {
    hoveredPos = null;
    hoverPick = pick;
    redraw();
    sunTip.hidden = false;
    sunTip.innerHTML =
      `<strong>${pick.meta.title}</strong><br>` +
      `<code>${pick.meta.context}</code><br>` +
      `<em>Click to read &amp; verify</em>`;
    const box = canvas.parentElement!.getBoundingClientRect();
    sunTip.style.left = `${Math.max(8, Math.min(e.clientX - box.left + 14, box.width - 235))}px`;
    sunTip.style.top = `${Math.max(8, e.clientY - box.top + 14)}px`;
    canvas.style.cursor = "pointer";
  } else {
    if (hoveredPos !== null || hoverPick !== null) {
      hoveredPos = null;
      hoverPick = null;
      redraw();
    }
    sunTip.hidden = true;
    canvas.style.cursor = "default";
  }
});

canvas.addEventListener("pointerleave", () => {
  hoveredPos = null;
  hoverPick = null;
  sunTip.hidden = true;
  redraw();
});

canvas.addEventListener("click", (e) => {
  const hit = hitTestCanvas(e);
  if (hit) {
    peekPos = peekPos === hit.pos ? null : hit.pos;
    renderWalk();
    redraw();
    return;
  }
  const { r, ang } = pointerPolar(e);
  const pick = nearestKeyAt(r, ang);
  if (pick && blocks) {
    currentKey = pick.key;
    const match = PRESETS.find((p) => p.key === pick.key);
    activePresetId = match ? match.id : "pick";
    hoverPick = null;
    peekPos = null;
    prevRaw.delete(currentKey);
    renderSwitcher();
    readBlock(at);
  }
});

// ---- State & Single-Read Loop ----------------------------------------------

type HistoryEntry = {
  blockIndex: number;
  blockNumber: number;
  keyTag: string;
  steps: { source: "local" | "edge" | "origin"; bytes: number }[];
  netBytes: number;
  localCount: number;
  edgeCount: number;
  originCount: number;
};

type CurrentRead = {
  key: string;
  meta: KeyMeta;
  block: Block;
  owner: string;
  storageRoot?: string;
  valueText: string;
  valueTitle: string;
  delta: string | null;
  steps: Step[];
};

let data: Data, blocks: Block[], at = 0, playing = false;
let paceMs = 2400;
let activePresetId = PRESETS[0].id;
let currentKey = PRESETS[0].key;
let randomColdIndex = 0;
let currentRead: CurrentRead | null = null;
const history: HistoryEntry[] = [];
const MAX_HISTORY = 32;

const client = new Client(get);
const totals = { origin: 0, originBytes: 0, edge: 0, edgeBytes: 0, local: 0, localSavedBytes: 0 };
const prevRaw = new Map<string, bigint | null>();

function stepShort(s: Step): string {
  if (s.kind === "a") return s.at.length === 0 ? "root" : `d${s.at.length}`;
  return s.at.length === 0 ? "s0" : `s${s.at.length}`;
}

function stepSub(s: Step): string {
  if (s.source === "local") return "0 B";
  return s.source === "edge" ? kb(s.bytes) : "origin";
}

function explainBlock(r: CurrentRead): string {
  const local = r.steps.filter((s) => s.source === "local");
  const edge = r.steps.filter((s) => s.source === "edge");
  const origin = r.steps.filter((s) => s.source === "origin");
  const netBytes = [...edge, ...origin].reduce((a, s) => a + s.bytes, 0);
  const netMs = Math.round([...edge, ...origin].reduce((a, s) => a + s.ms, 0));
  const savedBytes = local.reduce((a, s) => a + s.bytes, 0);

  if (local.length === r.steps.length) {
    return `Unchanged — all ${r.steps.length} tiles reused from browser memory (0 B transferred).`;
  }
  if (origin.length > 0 && local.length === 0) {
    return `First time at these tiles — ${origin.length} fetched from origin, ${edge.length} from CDN edge (${kb(netBytes)} in ${netMs} ms).`;
  }
  if (local.length > 0) {
    const netCount = edge.length + origin.length;
    const where = origin.length ? (edge.length ? "CDN edge & origin" : "origin") : "CDN edge";
    return `Unchanged — ${local.length} of ${r.steps.length} deep tiles stayed in browser cache (saved ${kb(savedBytes)}); fetched ${netCount} from ${where} (${kb(netBytes)}).`;
  }
  const storCount = r.steps.filter((s) => s.kind === "s").length;
  if (storCount > 0) {
    const acctCount = r.steps.length - storCount;
    const noun = r.meta.slotKind === "univ3-slot0" ? "Price" : "Storage";
    return `${noun} updated — walked ${acctCount} account tiles to storageRoot, then ${storCount} storage ${storCount === 1 ? "tile" : "tiles"} from CDN edge (${kb(netBytes)} in ${netMs} ms).`;
  }
  return `Balance changed — all ${r.steps.length} tiles along this path had new hashes, served from CDN edge (${kb(netBytes)} in ${netMs} ms).`;
}

function renderWalk() {
  const box = $("walk");
  const r = currentRead;
  if (!r) {
    box.innerHTML = "";
    return;
  }
  const acctSteps = r.steps.filter((s) => s.kind === "a");
  const storSteps = r.steps.filter((s) => s.kind === "s");

  const nodeHtml = (s: Step) => {
    const pos = tilePos(s.kind, s.at, r.owner);
    const active = peekPos === pos ? " peeked" : "";
    return (
      `<button type="button" class="hop ${s.source}${active}" data-pos="${pos}">` +
      `<span class="hop-top">${stepShort(s)}</span>` +
      `<span class="hop-sub">${stepSub(s)}</span>` +
      `</button>`
    );
  };

  const arrow = `<span class="hop-arrow" aria-hidden="true">→</span>`;
  const acctRow =
    `<div class="walk-row">` +
    `<span class="hop anchor" title="Block ${fmt(r.block.number)} stateRoot: 0x${r.block.stateRoot}">` +
    `<span class="hop-top">stateRoot</span><span class="hop-sub">${r.block.stateRoot.slice(0, 6)}…</span></span>` +
    acctSteps.map((s) => arrow + nodeHtml(s)).join("") +
    arrow +
    (storSteps.length && r.storageRoot
      ? `<span class="hop anchor" title="Account storageRoot: 0x${r.storageRoot}"><span class="hop-top">storageRoot</span><span class="hop-sub">${r.storageRoot.slice(0, 6)}…</span></span>`
      : `<span class="hop result"><span class="hop-top">verified ✓</span><span class="hop-sub">keccak</span></span>`) +
    `</div>`;

  const storRow = storSteps.length
    ? `<div class="walk-row walk-stor">` +
      `<span class="walk-branch" aria-hidden="true">↳</span>` +
      storSteps.map((s, i) => (i ? arrow : "") + nodeHtml(s)).join("") +
      arrow +
      `<span class="hop result"><span class="hop-top">verified ✓</span><span class="hop-sub">keccak</span></span>` +
      `</div>`
    : "";

  // Optional 1-line tile anatomy peek when user clicks a tile
  const peeked = peekPos ? r.steps.find((s) => tilePos(s.kind, s.at, r.owner) === peekPos) : undefined;
  const peekHtml = peeked
    ? `<div class="tile-peek">` +
      `<strong>${peeked.kind === "a" ? "Account" : "Storage"} ${peeked.at.length ? `depth ${peeked.at.length} (${prefix(peeked.at)})` : "root"}</strong> · ` +
      `<code>0x${short(peeked.hash)}</code> · ${kb(peeked.bytes)} · ${peeked.nodes} MPT nodes · ` +
      `<span class="tip-src ${peeked.source}">${peeked.source === "local" ? "reused from browser cache (0 B)" : peeked.source === "edge" ? `CDN edge (${Math.round(peeked.ms)} ms)` : `origin (${Math.round(peeked.ms)} ms)`}</span> · ` +
      `<code>keccak(tile[0]) == hash ✓</code>` +
      `</div>`
    : `<div class="tile-peek hint">Click any tile above or on the disk to inspect its keccak proof.</div>`;

  box.innerHTML = acctRow + storRow + peekHtml;
}

function renderRhythm() {
  const strip = $("rhythm");
  if (!history.length) {
    strip.innerHTML = "";
    return;
  }
  const cols = history
    .map((h, idx) => {
      // Bottom-to-top: index 0 (root) at bottom, deepest tiles on top.
      const squares = h.steps
        .map((s) => `<span class="sq ${s.source}"></span>`)
        .join("");
      const isCurrent = idx === history.length - 1 ? " current" : "";
      const summary = `${h.localCount} cached · ${h.edgeCount} edge${h.originCount ? ` · ${h.originCount} origin` : ""} (${kb(h.netBytes)})`;
      return `<button type="button" class="r-col${isCurrent}" data-bi="${h.blockIndex}" title="Block ${fmt(h.blockNumber)} · ${h.keyTag} · ${summary}">${squares}</button>`;
    })
    .join("");
  strip.innerHTML = cols;
}

function renderSwitcher() {
  const bar = $("switcher");
  const btns = PRESETS.map(
    (p) => `<button type="button" class="tab${activePresetId === p.id ? " active" : ""}" data-preset="${p.id}">${p.label}</button>`,
  );
  btns.push(
    `<button type="button" class="tab random${activePresetId === "random" ? " active" : ""}" data-random="1">↻ Random</button>`,
  );
  bar.innerHTML = btns.join("");
}

function updateTotals() {
  const netCount = totals.edge + totals.origin;
  const totalLookups = totals.local + netCount;
  const localPct = totalLookups ? Math.round((100 * totals.local) / totalLookups) : 0;
  $("session-stats").innerHTML =
    `<span class="st-local">${fmt(totals.local)} cached (0 B, saved ${kb(totals.localSavedBytes)})</span> · ` +
    `<span class="st-edge">${fmt(totals.edge)} edge (${kb(totals.edgeBytes)})</span> · ` +
    `<span class="st-origin">${fmt(totals.origin)} origin (${kb(totals.originBytes)})</span>` +
    (totalLookups ? ` — <strong>${localPct}% local</strong>` : "");
  $("log-summary").textContent = `Inspect raw tile requests (${fmt(netCount)} fetched · ${fmt(client.nodes.size)} verified nodes held)`;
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
  while (ol.children.length > 12) ol.lastChild!.remove();
}

let readSeq = 0;

async function readBlock(i: number, recordHistory = true) {
  const seq = ++readSeq;
  const b = blocks[i];
  const key = currentKey;
  const meta = keyMeta(key);

  try {
    const r = await client.key(b, key);
    if (seq !== readSeq) return; // User switched key or scrubbed mid-fetch.

    // Commit block header, readout, walk, and sun print atomically in one frame.
    $("number").textContent = fmt(b.number);
    $("when").textContent = new Date(b.timestamp * 1000).toISOString().slice(11, 19) + " UTC";
    $("hash").textContent = `block ${short(b.hash)}`;
    $("root-hash").textContent = `stateRoot ${short(b.stateRoot)} ✓`;
    $("root-hash").title = `0x${b.stateRoot}`;
    $<HTMLInputElement>("scrub").value = String(i);
    $("scrub").setAttribute("aria-valuetext", `block ${fmt(b.number)}`);
    $("read-context").textContent = meta.context;

    const blockBorn = performance.now();
    const ownerNibbles = nibbles(unhex(r.owner)).slice(0, 8);
    const ownerAngle = frac(ownerNibbles) * TAU;
    const fan = r.slotKey ? ownerAngle - FAN / 2 + frac(r.slotKey.slice(0, 6)) * FAN : undefined;

    const delta = formatDelta(meta, prevRaw.get(key), r.raw);
    prevRaw.set(key, r.raw);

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

    const sameKey = activeRay?.key === key;
    const nextTiles: ActiveTile[] = [];
    for (const s of r.steps) {
      if (s.source === "local") {
        totals.local++;
        totals.localSavedBytes += s.bytes;
      }
      const pos = tilePos(s.kind, s.at, r.owner);
      const a = arc(s.kind, s.at, ownerNibbles);
      nextTiles.push({ ...a, pos, ringOrder: ringOrder(s.kind, s.at), step: s, born: blockBorn, sameKey });
      const existing = marks.get(pos);
      marks.set(pos, { ...a, pos, hits: (existing?.hits ?? 0) + 1 });
    }

    const formatted = formatValue(meta, r.value, r.raw);
    currentRead = {
      key,
      meta,
      block: b,
      owner: r.owner,
      storageRoot: r.storageRoot,
      valueText: formatted.text,
      valueTitle: formatted.title,
      delta,
      steps: r.steps,
    };

    const valEl = $("read-value");
    valEl.textContent = formatted.text;
    valEl.title = formatted.title;
    valEl.classList.remove("flash");
    if (delta) {
      void valEl.offsetWidth;
      valEl.classList.add("flash");
    }
    const deltaEl = $("read-delta");
    if (delta) {
      deltaEl.textContent = delta;
      deltaEl.className = "delta is-changed";
    } else {
      deltaEl.textContent = history.length === 0 ? "initial read" : "unchanged";
      deltaEl.className = "delta";
    }

    $("read-explain").textContent = explainBlock(currentRead);

    activeRay = {
      key,
      tag: meta.tag,
      a: ownerAngle,
      fan,
      ownerAngle,
      born: sameKey && activeRay ? activeRay.born : blockBorn,
      pulseBorn: blockBorn,
    };
    activeTiles = nextTiles;
    if (peekPos && !nextTiles.some((t) => t.pos === peekPos)) peekPos = null;

    if (recordHistory) {
      const localCount = r.steps.filter((s) => s.source === "local").length;
      const edgeCount = r.steps.filter((s) => s.source === "edge").length;
      const originCount = r.steps.filter((s) => s.source === "origin").length;
      const netBytes = r.steps.filter((s) => s.source !== "local").reduce((a, s) => a + s.bytes, 0);
      history.push({
        blockIndex: i,
        blockNumber: b.number,
        keyTag: meta.tag,
        steps: r.steps.map((s) => ({ source: s.source, bytes: s.bytes })),
        netBytes,
        localCount,
        edgeCount,
        originCount,
      });
      if (history.length > MAX_HISTORY) history.shift();
    }

    renderWalk();
    renderRhythm();
    updateTotals();
    redraw();
  } catch (e) {
    $("read-explain").textContent = (e as Error).message;
  }
}

async function play() {
  playing = true;
  $("play").textContent = "Pause";
  while (playing) {
    const t = performance.now();
    await readBlock(at);
    if (at === blocks.length - 1) break;
    await new Promise((r) => setTimeout(r, Math.max(0, paceMs - (performance.now() - t))));
    if (playing) at++;
  }
  playing = false;
  $("play").textContent = at === blocks.length - 1 ? "Replay" : "Play";
}

async function start() {
  data = await (await fetch("/data.json")).json();
  buildSlotIndex(data.hot);
  buildKeyIndex(data.hot, data.cold);
  ground = data.print.map((p) => {
    const [head, at] = p.split("/");
    return arc(head[0] as "a" | "s", hexNibbles(at), hexNibbles(head.slice(1)));
  });
  redraw();
  charts();
  addEventListener("resize", charts);
  renderSwitcher();

  // Switcher clicks
  $("switcher").addEventListener("click", (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>("button");
    if (!btn || !blocks) return;
    if (btn.dataset.preset) {
      const p = PRESETS.find((x) => x.id === btn.dataset.preset);
      if (!p) return;
      activePresetId = p.id;
      currentKey = p.key;
    } else if (btn.dataset.random) {
      activePresetId = "random";
      // Pick a fresh cold wallet from the 300-account tail (skipping the default quiet preset)
      let candidate = data.cold[randomColdIndex++ % data.cold.length];
      if (candidate === PRESETS[0].key || candidate === currentKey) {
        candidate = data.cold[randomColdIndex++ % data.cold.length];
      }
      currentKey = candidate;
    }
    peekPos = null;
    prevRaw.delete(currentKey);
    renderSwitcher();
    readBlock(at);
  });

  // Hover/click tiles in the Verified Walk
  const walkEl = $("walk");
  walkEl.addEventListener("pointerover", (e) => {
    const hop = (e.target as HTMLElement).closest<HTMLElement>(".hop[data-pos]");
    hoveredPos = hop?.dataset.pos ?? null;
    redraw();
  });
  walkEl.addEventListener("pointerleave", () => {
    hoveredPos = null;
    redraw();
  });
  walkEl.addEventListener("click", (e) => {
    const hop = (e.target as HTMLElement).closest<HTMLElement>(".hop[data-pos]");
    if (!hop) return;
    const pos = hop.dataset.pos!;
    peekPos = peekPos === pos ? null : pos;
    renderWalk();
    redraw();
  });

  // Click any column in the block rhythm strip to jump back to that block
  $("rhythm").addEventListener("click", (e) => {
    const col = (e.target as HTMLElement).closest<HTMLElement>(".r-col[data-bi]");
    if (!col || !blocks) return;
    playing = false;
    $("play").textContent = "Play";
    at = Number(col.dataset.bi);
    prevRaw.clear();
    readBlock(at, false);
  });

  // Hover raw tile log highlights that tile on the sun print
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

  $("status").textContent = `Verifying beacon head from checkpoint ${short(CHECKPOINT)} (512 BLS signatures)…`;
  const head = await verifyHead(CHECKPOINT, get);
  $("status").textContent = `Beacon head verified (${head.participants}/512 signatures in ${Math.round(head.ms)} ms) → checking ${data.hashes.length} block headers…`;
  let got = 0;
  blocks = await chain(data.hashes, head, async (h) => (await get(`/v1/h/${h}`)).body, () => {
    $("status").textContent = `Beacon head ${fmt(head.number)} verified (${head.participants}/512 BLS) → checking headers: ${++got} of ${data.hashes.length}.`;
  });
  const msNote = Math.round(head.ms) >= 1 ? ` in ${Math.round(head.ms)} ms` : "";
  $("status").textContent =
    `Verified in browser: ${head.participants}/512 BLS signatures${msNote} → block ${fmt(head.number)} → ${blocks.length} headers by parentHash.`;

  const scrub = $<HTMLInputElement>("scrub");
  scrub.max = String(blocks.length - 1);
  scrub.disabled = false;
  for (const id of ["play", "prev", "next", "speed"]) $<HTMLButtonElement>(id).disabled = false;
  scrub.addEventListener("change", () => ((playing = false), (at = +scrub.value), prevRaw.clear(), readBlock(at)));
  $("prev").addEventListener("click", () => ((playing = false), (at = Math.max(0, at - 1)), prevRaw.clear(), readBlock(at)));
  $("next").addEventListener("click", () => ((playing = false), (at = Math.min(blocks.length - 1, at + 1)), readBlock(at)));
  $("speed").addEventListener("click", () => {
    paceMs = paceMs === 2400 ? 1000 : 2400;
    $("speed").textContent = paceMs === 2400 ? "1×" : "2×";
  });
  $("play").addEventListener("click", () => {
    if (playing) return void (playing = false);
    if (at === blocks.length - 1) {
      at = 0;
      prevRaw.clear();
    }
    play();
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
