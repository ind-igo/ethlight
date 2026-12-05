// The ethlight-sepolia page: the live head of the chain as a strip of slots,
// reads checked in the browser, and the node's own figures. The sync committee's
// BLS signature pins the verified chain head, and up to a few newer tip headers
// may extend directly from it; every header and tile is keccak-checked before use.

import { Client, header, type Block, type Step } from "./client.ts";
import { parseCallInput, WasmEvmClient, type EvmFetchStep, type ParsedCallSpec } from "./evm.ts";
import { SEPOLIA, verifyCommittees, verifySigned, type Committees, type Signed } from "./head.ts";

/** The one thing taken on trust: a finalized Sepolia beacon block root
 *  (refreshed 2026-12-02), verified by sync-committee BLS signatures.
 *  `?checkpoint=0x…` swaps in the reader's own. */
const PINNED = "0ec497f6573ff9c4b6119f242a16dbb0a2e5e06d70a1d76009afd8231148d263";
const given = (new URLSearchParams(location.search).get("checkpoint") ?? "").replace(/^0x/, "").toLowerCase();
// Only a well-formed root is used (it is also written into the page).
const CHECKPOINT = /^[0-9a-f]{64}$/.test(given) ? given : PINNED;
/** Past this age a checkpoint no longer pins the chain safely. */
const MAX_CHECKPOINT_AGE = 14 * 86_400;

/** Sepolia's beacon genesis; every block's timestamp is a 12 s slot from here. */
const GENESIS = 1_655_733_600;
/** Slots on the strip (four epochs, about 26 minutes). */
const WINDOW = 128;
const EMPTY_CODE = "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470";

const slotOf = (t: number) => Math.floor((t - GENESIS) / 12);
const nowSecs = () => Date.now() / 1000;

type Health = {
  status: string;
  tip_hash: string;
  unfinalized_depth: number;
  lag_blocks: number;
  pinned_contracts: number;
  s3_gets: number;
  s3_errors: number;
  rss_bytes?: number;
  nvme_bytes?: number;
  r2_bytes?: number;
};

type LatestHeadJson = {
  slot: number;
  number: number;
  hash: string;
  parent_hash: string;
  state_root: string;
  timestamp: number;
  committee_slot: number;
  committee_hash: string;
};

/** Maximum unconfirmed blocks shown ahead of the sync-committee-signed block. */
const MAX_UNCONFIRMED = 8;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const fmt = (n: number | bigint) => n.toLocaleString("en-US");
const short = (h: string) => `0x${h.slice(0, 6)}…${h.slice(-4)}`;
const kb = (bytes: number) => (bytes >= 1024 ? `${(bytes / 1024).toFixed(1)} KB` : `${bytes} B`);
const gib = (bytes: number) =>
  bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(2)} GiB` : `${(bytes / 1024 ** 2).toFixed(0)} MiB`;
const plural = (n: number, one: string, many = one + "s") => `${fmt(n)} ${n === 1 ? one : many}`;
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
const isEdgeHit = (c: string) => c === "HIT" || c === "STALE" || c === "REVALIDATED";

// ---- Fetching, and where each answer came from -----------------------------

/** A request that never answers must not hold up the loop that follows the chain. */
const patience = () => AbortSignal.timeout(15_000);

const fetched = { browser: 0, cdn: 0, node: 0 };
performance.addEventListener?.("resourcetimingbufferfull", () => performance.clearResourceTimings());

async function get(path: string) {
  const res = await fetch(path, { signal: patience() });
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  const body = new Uint8Array(await res.arrayBuffer());
  // A response the browser's own cache answered moved no bytes.
  const timing = performance.getEntriesByName(res.url).at(-1) as PerformanceResourceTiming | undefined;
  const cache = timing && timing.transferSize === 0 && timing.decodedBodySize > 0 ? "BROWSER" : (res.headers.get("cf-cache-status") ?? "NONE");
  fetched[cache === "BROWSER" ? "browser" : isEdgeHit(cache) ? "cdn" : "node"]++;
  return { body, cache };
}

// ---- The chain, as far back as the strip shows ------------------------------

let health: Health | undefined;
let healthError = "";
let tip: Block | undefined;
let chainError = "";
let walking = false;
let wanted: string | undefined;
const headers = new Map<string, Block>();
/** Slot → its block, or null for a slot this chain skipped. Unset: not known yet. */
const seen = new Map<number, Block | null>();

async function block(hash: string): Promise<Block> {
  let b = headers.get(hash);
  if (!b) {
    if (headers.size >= 512) {
      const oldest = headers.keys().next().value;
      if (oldest !== undefined) headers.delete(oldest);
    }
    headers.set(hash, (b = header((await get(`/v1/h/${hash}`)).body, hash)));
  }
  return b;
}

/** The lowest block the backfill has reached. */
let bottom: Block | undefined;

function place(b: Block, child?: Block) {
  seen.set(slotOf(b.timestamp), b);
  // Slots between a block and its child are ones this chain skipped.
  if (child) for (let e = slotOf(b.timestamp) + 1; e < slotOf(child.timestamp); e++) seen.set(e, null);
  render();
}

/** Follows the chain by parent hash: a new tip is linked down to the chain
 *  already known first, verified to chain onto `signedTip`, and only then
 *  installed as `tip` before history is backfilled down to the strip floor. */
async function follow(tipHash: string) {
  wanted = tipHash;
  if (walking) return;
  walking = true;
  try {
    for (;;) {
      const floor = tip ? slotOf(tip.timestamp) - WINDOW : 0;
      if (wanted) {
        const hash = wanted;
        wanted = undefined;
        const candidate = await block(hash);
        const top = slotOf(candidate.timestamp);
        const chain: Block[] = [];
        let cur = candidate;
        let anchorInSeen: Block | undefined;
        for (;;) {
          if (seen.get(slotOf(cur.timestamp))?.hash === cur.hash) {
            anchorInSeen = cur;
            break;
          }
          chain.push(cur);
          const hitSigned = !bottom && (!signedTip || cur.hash === signedTip.hash || chain.length > MAX_UNCONFIRMED);
          if (hitSigned || slotOf(cur.timestamp) <= top - WINDOW) break;
          cur = await block(cur.parent);
        }
        // Linkage gate BEFORE committing `tip`, modifying `seen`, or triggering `reread()`.
        let accepted = candidate;
        if (!sigError && signedTip && sigBlock && aheadOfSigned(candidate) === undefined) {
          accepted = sigBlock;
        }
        const acceptedTop = slotOf(accepted.timestamp);
        for (const s of seen.keys()) if (s > acceptedTop || s < acceptedTop - 2 * WINDOW) seen.delete(s);
        if (accepted === candidate && chain.length) {
          for (let i = 0; i < chain.length; i++) {
            place(chain[i], i > 0 ? chain[i - 1] : undefined);
          }
          const tail = chain[chain.length - 1];
          if (anchorInSeen) {
            for (let e = slotOf(anchorInSeen.timestamp) + 1; e < slotOf(tail.timestamp); e++) seen.set(e, null);
          }
          if (!bottom || slotOf(tail.timestamp) <= acceptedTop - WINDOW) bottom = tail;
        } else {
          place(accepted);
          bottom ??= accepted;
        }
        const moved = tip?.hash !== accepted.hash;
        tip = accepted;
        if (moved) {
          void reread();
          void recall();
        }
        if (moved && bottom) flash($("number"));
      } else if (bottom && slotOf(bottom.timestamp) > floor) {
        const parent = await block(bottom.parent);
        place(parent, bottom);
        bottom = parent;
      } else break;
    }
    chainError = "";
  } catch (e) {
    chainError = (e as Error).message;
  } finally {
    walking = false;
    render();
  }
}

/** Headers from the newest block back to the finalized one, if all are in hand. */
function linked(): number | undefined {
  let n = 1;
  let b = tip;
  while (b && b.hash !== signedFin?.hash) (b = headers.get(b.parent)), n++;
  return b ? n : undefined;
}

/** Parent-hash hops from `b` back to `signedTip` (`0` if equal, `undefined` if not linked within `MAX_UNCONFIRMED`). */
function aheadOfSigned(b: Block | undefined): number | undefined {
  if (!b || !signedTip) return undefined;
  let cur: Block | undefined = b;
  for (let hops = 0; cur && hops <= MAX_UNCONFIRMED; hops++) {
    if (cur.hash === signedTip.hash) return hops;
    cur = headers.get(cur.parent);
  }
  return undefined;
}

// ---- Signatures: which block is newest, and which is final ---------------------

let committees: Committees | undefined;
let signedTip: Signed | undefined;
let signedFin: Signed | undefined;
let sigBlock: Block | undefined;
let finBlock: Block | undefined;
let latestHead: LatestHeadJson | undefined;
let sigError = "";
let sigMs = 0;
let lastOpt = "";
let lastFin = "";
let retryAt = 0;
let syncing = false;
let syncQueued = false;
let restQueued = false;
let sseSource: EventSource | undefined;
let sseConnected = false;
let lastSseAt = 0;
let sseRetryAt = 0;
let badSseRestAt = 0;
const pendingSse: { fin?: string; opt?: string; latest?: string } = {};

const enc = new TextEncoder();
const dec = new TextDecoder();

const bytes = async (path: string) => {
  const res = await fetch(path, { signal: patience() });
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return new Uint8Array(await res.arrayBuffer());
};

async function loadCommittees(): Promise<Committees> {
  const boot = await bytes(`/head/bootstrap/${CHECKPOINT}`);
  const bootSlot = Number((JSON.parse(dec.decode(boot)) as { data: { header: { beacon: { slot: string } } } }).data.header.beacon.slot);
  const first = Math.floor(bootSlot / 8192);
  const cur = Math.floor(slotOf(nowSecs()) / 8192);
  if (cur < first || cur - first > 64) throw new Error(`checkpoint period ${first} out of range (current ${cur})`);
  const past = cur > first ? await Promise.all(Array.from({ length: cur - first }, (_, i) => bytes(`/head/updates/${first + i}`))) : [];
  const curUpd = await bytes(`/head/updates/${cur}`).catch(() => undefined);
  const parts = past.map((b) => dec.decode(b));
  if (curUpd) {
    const text = dec.decode(curUpd);
    const slot = Number((JSON.parse(text) as { data?: { attested_header?: { beacon?: { slot?: string } } } })?.data?.attested_header?.beacon?.slot ?? -1);
    if (Math.floor(slot / 8192) === cur) parts.push(text);
  }
  return verifyCommittees(SEPOLIA, CHECKPOINT, boot, enc.encode(`[${parts.join(",")}]`));
}

function applySignedPayloads(
  comms: Committees,
  optText: string | undefined,
  optBytes: Uint8Array | undefined,
  finText: string | undefined,
  finBytes: Uint8Array | undefined,
) {
  if (optText && optBytes && optText !== lastOpt) {
    const t = performance.now();
    const next = verifySigned(comms, optBytes, "optimistic");
    // A cache or stream replay may hand back an older update; never step backwards.
    if (!signedTip || next.slot >= signedTip.slot) (signedTip = next), (sigMs = performance.now() - t);
    lastOpt = optText;
  }
  if (finText && finBytes && finText !== lastFin) {
    const next = verifySigned(comms, finBytes, "finality");
    if (!signedFin || next.slot >= signedFin.slot) signedFin = next;
    lastFin = finText;
  }
}

function parseLatestJson(raw: string | undefined): LatestHeadJson | undefined {
  if (!raw) return undefined;
  try {
    const parsed = JSON.parse(raw) as Partial<LatestHeadJson>;
    if (typeof parsed?.hash === "string" && typeof parsed?.number === "number") {
      return parsed as LatestHeadJson;
    }
  } catch {
    // ignore malformed JSON
  }
  return undefined;
}

async function verifyHeadStep(
  doRest: boolean,
  sseOpt: string | undefined,
  sseFin: string | undefined,
) {
  if ((!doRest && !sseOpt && !sseFin) || nowSecs() < retryAt) return;
  try {
    if (!committees) committees = await loadCommittees();
    if (doRest) {
      const [opt, fin] = await Promise.all([bytes("/head/optimistic.json"), bytes("/head/finality.json")]);
      applySignedPayloads(committees, dec.decode(opt), opt, dec.decode(fin), fin);
    } else {
      applySignedPayloads(
        committees,
        sseOpt,
        sseOpt ? enc.encode(sseOpt) : undefined,
        sseFin,
        sseFin ? enc.encode(sseFin) : undefined,
      );
    }
    sigError = "";
  } catch (e) {
    const msg = (e as Error).message;
    if (!doRest) {
      if (/no sync committee/.test(msg)) committees = undefined;
      if (nowSecs() >= badSseRestAt) {
        badSseRestAt = nowSecs() + 10;
        restQueued = true;
      }
      return;
    }
    sigError = msg;
    if (/no sync committee/.test(sigError)) {
      committees = undefined;
      retryAt = nowSecs() + 12;
    } else {
      retryAt = nowSecs() + 60;
    }
  }
}

async function runSyncStep(doRest: boolean) {
  const sseFin = pendingSse.fin;
  const sseOpt = pendingSse.opt;
  const sseLat = pendingSse.latest;
  pendingSse.fin = undefined;
  pendingSse.opt = undefined;
  pendingSse.latest = undefined;

  const latestTask = doRest
    ? bytes("/head/latest.json")
        .then((b) => parseLatestJson(dec.decode(b)))
        .catch(() => undefined)
    : Promise.resolve(parseLatestJson(sseLat));

  await verifyHeadStep(doRest, sseOpt, sseFin);

  const nextLatest = await latestTask;
  if (nextLatest) {
    const prevHash = latestHead?.hash.replace(/^0x/, "");
    const prevStillLinked = prevHash ? aheadOfSigned(headers.get(prevHash)) !== undefined : false;
    if (!latestHead || nextLatest.number >= latestHead.number || !prevStillLinked) {
      latestHead = nextLatest;
    }
  }

  if (signedTip && sigBlock?.hash !== signedTip.hash) sigBlock = await block(signedTip.hash).catch(() => undefined);
  if (signedFin && finBlock?.hash !== signedFin.hash) finBlock = await block(signedFin.hash).catch(() => undefined);

  const latestHash = latestHead?.hash.replace(/^0x/, "") ?? health?.tip_hash.replace(/^0x/, "");
  const targetHash = sigError
    ? latestHash
    : latestHash && sigBlock && (!latestHead || latestHead.number >= sigBlock.number)
      ? latestHash
      : signedTip?.hash;
  if (targetHash) void follow(targetHash);
  render();
}

async function sync(fetchRest = true) {
  if (document.hidden) return;
  if (syncing) {
    if (fetchRest) restQueued = true;
    else syncQueued = true;
    return;
  }
  syncing = true;
  let nextRest = fetchRest;
  try {
    while (nextRest || restQueued || syncQueued || pendingSse.fin || pendingSse.opt || pendingSse.latest) {
      syncQueued = false;
      const doRest = nextRest || restQueued;
      nextRest = false;
      restQueued = false;
      await runSyncStep(doRest);
    }
  } finally {
    syncing = false;
  }
}

const SSE_TOPIC_KEYS = { finality: "fin", optimistic: "opt", latest: "latest" } as const;

function connectHeadEvents() {
  if (document.hidden) {
    sseSource?.close();
    sseSource = undefined;
    sseConnected = false;
    return;
  }
  if (sseSource || typeof EventSource === "undefined") return;
  const es = new EventSource("/head/events");
  sseSource = es;
  es.onopen = () => {
    sseConnected = true;
    lastSseAt = nowSecs();
    sseRetryAt = 0;
  };
  es.onerror = () => {
    sseConnected = false;
    if (es.readyState === EventSource.CLOSED) {
      es.close();
      if (sseSource === es) sseSource = undefined;
      sseRetryAt = nowSecs() + 10;
    }
  };
  for (const [topic, slot] of Object.entries(SSE_TOPIC_KEYS) as [keyof typeof SSE_TOPIC_KEYS, "fin" | "opt" | "latest"][]) {
    es.addEventListener(topic, (e) => {
      sseConnected = true;
      lastSseAt = nowSecs();
      pendingSse[slot] = (e as MessageEvent<string>).data;
      void sync(false);
    });
  }
}

// ---- The node's figures ------------------------------------------------------

let firstSample: { t: number; gets: number } | undefined;

async function poll() {
  if (document.hidden) return;
  try {
    const res = await fetch("/healthz", { cache: "no-store", signal: patience() });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    health = (await res.json()) as Health;
    healthError = "";
    firstSample ??= { t: nowSecs(), gets: health.s3_gets };
  } catch (e) {
    healthError = (e as Error).message;
  }
  render();
}

// ---- Rendering ----------------------------------------------------------------

function ago(secs: number): string {
  secs = Math.max(0, Math.round(secs));
  return secs < 90 ? plural(secs, "second") + " ago" : plural(Math.round(secs / 60), "minute") + " ago";
}

function flash(el: HTMLElement) {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  el.classList.remove("flash");
  void el.offsetWidth;
  el.classList.add("flash");
}

function renderHead() {
  if (!tip) {
    const why = sigError || healthError || chainError;
    if (why) $("tip-line").textContent = `No block to show yet (${why}). This page keeps trying.`;
    return;
  }
  const ahead = aheadOfSigned(tip);
  $("number").textContent = fmt(tip.number);
  const who = sigError
    ? "is the newest Sepolia block as the node reports it"
    : ahead === 0
      ? "is the newest Sepolia block, signed by the sync committee"
      : "is the newest Sepolia block";
  $("tip-line").innerHTML = `${who}, sealed ${ago(nowSecs() - tip.timestamp)}. <a href="/v1/h/${tip.hash}"><code>${short(tip.hash)}</code></a>`;
  if (ahead && ahead > 0 && sigBlock && finBlock) {
    $("fin-line").textContent = `Sync committee signed ${fmt(sigBlock.number)} (${plural(ahead, "block")} back); finality has reached ${fmt(finBlock.number)}.`;
  } else {
    $("fin-line").textContent = finBlock ? `Finality has reached ${fmt(finBlock.number)}, ${plural(Math.max(0, tip.number - finBlock.number), "block")} behind.` : "";
  }
  $<HTMLAnchorElement>("api-header").href = `/v1/h/${tip.hash}`;
  $<HTMLAnchorElement>("api-tile").href = `/v1/a/-/${tip.stateRoot}`;
}

type Check = { state: "ok" | "wait" | "fail" | "off"; text: string };

function renderChecks() {
  const checks: Check[] = [];
  const ahead = aheadOfSigned(tip);
  if (committees) {
    const days = Math.floor((nowSecs() - GENESIS - committees.checkpointSlot * 12) / 86_400);
    const old = days * 86_400 > MAX_CHECKPOINT_AGE;
    checks.push({
      state: old ? "fail" : "ok",
      text: `Started from one trusted checkpoint, slot ${fmt(committees.checkpointSlot)}, and the 512 keys of its sync committee.` + (old ? ` It is ${days} days old, past the two weeks a checkpoint stays safe.` : ""),
    });
  } else if (!sigError) checks.push({ state: "wait", text: "Fetching the checkpoint and its sync committee." });
  if (sigError) checks.push({ state: "fail", text: `The signature check did not pass, so the block shown is only the node's claim: ${sigError}` });
  else if (signedTip) {
    if (ahead === 0) {
      checks.push({
        state: "ok",
        text: `${signedTip.participants} of 512 committee members signed the newest block's hash. Their signature verified here in ${fmt(Math.round(sigMs))} ms.`,
      });
    } else if (ahead !== undefined && sigBlock) {
      checks.push({
        state: "ok",
        text: `${signedTip.participants} of 512 committee members signed block ${fmt(sigBlock.number)} (${plural(ahead, "block")} behind tip; verified here in ${fmt(Math.round(sigMs))} ms).`,
      });
    } else {
      checks.push({
        state: "ok",
        text: `${signedTip.participants} of 512 committee members signed hash ${short(signedTip.hash)} (verified here in ${fmt(Math.round(sigMs))} ms).`,
      });
    }
    if (signedFin && finBlock) checks.push({ state: "ok", text: `${signedFin.participants} of 512 signed block ${fmt(finBlock.number)} as final.` });
  }
  const n = linked();
  if (chainError) checks.push({ state: "fail", text: `A block header failed its check: ${chainError}` });
  else if (n) {
    const headNote = ahead && ahead > 0 && sigBlock ? `${plural(ahead, "newer header")} chain onto block ${fmt(sigBlock.number)}, and ${plural(n, "header")} link` : `${plural(n, "header")} link`;
    checks.push({ state: "ok", text: `${headNote} the newest block back to the final one, each hashing to the name its child gave.` });
  } else if (walking || !tip) checks.push({ state: "wait", text: `Linking headers back to the final block: ${fmt(headers.size)} so far.` });
  else if (signedFin) checks.push({ state: "off", text: `The final block is further back than the ${WINDOW} slots followed here.` });
  $("checks").innerHTML = checks.map((c) => `<li class="${c.state}"><span>${esc(c.text)}</span></li>`).join("");
}

let hoverSlot: number | undefined;

function describe(s: number): string {
  const b = seen.get(s);
  const fin = finBlock?.number ?? 0;
  const sig = sigBlock?.number ?? fin;
  if (b) {
    const state = b.number <= fin ? "finalized" : b.number <= sig ? "signed by committee, awaiting finality" : "newest head, awaiting committee signature";
    return `Slot ${fmt(s)}: block ${fmt(b.number)}, ${state}, ${short(b.hash)}.`;
  }
  if (b === null) return `Slot ${fmt(s)}: no block.`;
  if (tip && s > slotOf(tip.timestamp)) return `Slot ${fmt(s)}: ${s === slotOf(nowSecs()) ? "in progress" : "awaiting block"}.`;
  return `Slot ${fmt(s)}: not fetched yet.`;
}

function renderStrip() {
  const now = slotOf(nowSecs());
  const fin = finBlock?.number ?? 0;
  const sig = sigBlock?.number ?? fin;
  const tipSlot = tip ? slotOf(tip.timestamp) : now;
  let html = "";
  let blocks = 0;
  let empty = 0;
  for (let s = now - WINDOW + 1; s <= now; s++) {
    const b = seen.get(s);
    let cls: string;
    if (b) (cls = b.number <= fin ? "fin" : b.number <= sig ? "new" : "head"), blocks++;
    else if (s === now) cls = "cur";
    else if (b === null) (cls = "empty"), empty++;
    else cls = s > tipSlot ? "due" : "wait";
    const epoch = s % 32 === 0 ? ` epoch" data-epoch="epoch ${fmt(s / 32)}` : "";
    const fill = cls === "cur" ? ` style="--fill:${Math.round(((nowSecs() - GENESIS) % 12) / 0.12)}%"` : "";
    html += `<span class="m ${cls}${s === hoverSlot ? " at" : ""}${epoch}" data-slot="${s}"${fill}></span>`;
  }
  $("strip").innerHTML = html;
  $("strip-read").textContent =
    hoverSlot !== undefined && hoverSlot > now - WINDOW
      ? describe(hoverSlot)
      : tip
        ? `${plural(blocks, "block")} in the last ${WINDOW} slots, about 26 minutes${empty ? `; ${plural(empty, "slot")} had none` : ""}. Point at a mark to read it.`
        : "";
}

function renderVitals() {
  if (!health) return;
  const mins = firstSample ? (nowSecs() - firstSample.t) / 60 : 0;
  const rate = firstSample && mins >= 0.5 ? `${fmt(Math.round((health.s3_gets - firstSample.gets) / mins))} a minute` : "measuring";
  const rows: [string, string, boolean?][] = [
    ["Reports itself as", esc(health.status), health.status !== "ok"],
    ["Blocks behind the chain", fmt(health.lag_blocks), health.lag_blocks > 2],
    ["Unfinalized blocks it holds", fmt(health.unfinalized_depth)],
    ["Busy contracts kept on its disk", fmt(health.pinned_contracts)],
    ...(health.rss_bytes ? ([["Memory in use (RSS)", gib(health.rss_bytes)]] as [string, string][]) : []),
    ...(health.nvme_bytes ? ([["Local disk cache", gib(health.nvme_bytes)]] as [string, string][]) : []),
    ...(health.r2_bytes ? ([["Finalized packs in R2", gib(health.r2_bytes)]] as [string, string][]) : []),
    ["Object storage reads", `${rate} <small>of ${fmt(health.s3_gets)}</small>`],
    ["Object storage errors", fmt(health.s3_errors), health.s3_errors > 0],
  ];
  $("vitals").innerHTML = rows.map(([k, v, bad]) => `<div><dt>${k}</dt><dd${bad ? ' class="fail"' : ""}>${v}</dd></div>`).join("");
  const total = fetched.browser + fetched.cdn + fetched.node;
  $("session").textContent = total
    ? `Your visit so far: ${plural(total, "header and tile", "headers and tiles")} checked. ${fmt(fetched.browser)} came from this browser's cache, ${fmt(fetched.cdn)} from the CDN, and ${fmt(fetched.node)} from the node itself.`
    : "";
}

function render() {
  renderHead();
  renderChecks();
  renderStrip();
  renderVitals();
}

// ---- Reading an account or a storage slot ------------------------------------

const PRESETS: { label: string; key: string }[] = [
  { label: "All the ETH wrapped as WETH", key: "0xfFf9976782d46CC05630D1f6eBAb18b2324d6B14" },
  { label: "USDC total supply", key: "0x1c7D4B196Cb0C7B01d743Fbc6116a902379C7238:11" },
  { label: "vitalik.eth", key: "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045" },
];

const client = new Client(get, false);
let reading: string | undefined;
let lastRaw: bigint | null | undefined;

/** `address` or `address:slot` (slot in hex or decimal), as the client takes it. */
function parseKey(input: string): string {
  const [addr, slot, ...rest] = input.replace(/\s+/g, "").toLowerCase().split(":");
  if (rest.length || !/^0x[0-9a-f]{40}$/.test(addr)) throw new Error("An address is 0x followed by 40 hex characters.");
  if (slot === undefined || slot === "") return addr;
  if (!/^(0x[0-9a-f]{1,64}|\d{1,78})$/.test(slot)) throw new Error("A storage slot is a number, in decimal or 0x hex.");
  const n = BigInt(slot);
  if (n >= 1n << 256n) throw new Error("A storage slot must fit in 256 bits.");
  return `${addr}:0x${n.toString(16)}`;
}

function eth(wei: bigint): string {
  const whole = wei / 10n ** 18n;
  const frac = (wei % 10n ** 18n).toString().padStart(18, "0").slice(0, 4).replace(/0+$/, "");
  return `${fmt(whole)}${frac ? "." + frac : ""} ETH`;
}

function renderWalk(b: Block, steps: Step[], storageRoot?: string) {
  const arrow = `<span class="hop-arrow" aria-hidden="true">→</span>`;
  const anchor = (name: string, h: string) => `<span class="hop anchor"><span class="hop-top">${name}</span><span class="hop-sub">${h.slice(0, 6)}…</span></span>`;
  const hop = (s: Step) =>
    `<span class="hop ${s.source}" title="${s.path}"><span class="hop-top">${s.at.length ? `depth ${s.at.length}` : "root"}</span>` +
    `<span class="hop-sub">${s.source === "local" ? "0 B" : kb(s.bytes)}</span></span>`;
  const done = `<span class="hop result"><span class="hop-top">hashes match ✓</span><span class="hop-sub">keccak</span></span>`;
  const row = (kind: "a" | "s", from: string, end: string) =>
    `<div class="walk-row">${from}${[...steps.filter((s) => s.kind === kind).map(hop), end].join(arrow)}</div>`;
  const stor = steps.some((s) => s.kind === "s") && storageRoot;
  $("walk").innerHTML =
    row("a", anchor("state root", b.stateRoot) + arrow, stor ? anchor("storage root", storageRoot) : done) +
    (stor ? row("s", `<span class="hop-arrow" aria-hidden="true">↳</span>`, done) : "");
}

async function reread() {
  const key = reading;
  const b = tip;
  if (!key || !b) return;
  if (client.nodes.size > 8192) {
    client.nodes.clear();
    client.tileMeta.clear();
  }
  const [addr, slot] = key.split(":");
  const t = performance.now();
  try {
    const r = await client.key(b, key);
    if (key !== reading || b !== tip) return;
    const ahead = aheadOfSigned(b);
    const blockNote =
      sigError || !sigBlock
        ? `block ${fmt(b.number)} (node claim — awaiting committee signature)`
        : ahead === 0
          ? `block ${fmt(b.number)} (signed by sync committee)`
          : ahead !== undefined
            ? `newest block ${fmt(b.number)} (awaiting committee signature; signed through ${fmt(sigBlock.number)})`
            : `block ${fmt(b.number)} (node claim)`;
    const ms = Math.round(performance.now() - t);
    let value: string;
    let context: string;
    if (r.value === "absent") {
      value = "Nothing here";
      context = `No account exists at ${addr} as of ${blockNote}.`;
    } else if (slot) {
      value = r.raw! < 10n ** 30n ? fmt(r.raw!) : r.value;
      context = `Storage slot ${fmt(BigInt(slot))} of ${addr}, at ${blockNote}. In hex: ${r.value}`;
    } else {
      value = eth(r.raw!);
      context =
        r.codeHash === EMPTY_CODE
          ? `Balance of ${addr}, at ${blockNote}. It has sent ${plural(Number(r.nonce), "transaction")}.`
          : `Balance of the contract at ${addr}, at ${blockNote}.`;
    }
    $("read-context").textContent = context;
    const el = $("read-value");
    el.textContent = value;
    if (lastRaw !== undefined && lastRaw !== r.raw && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      el.classList.remove("flash");
      void el.offsetWidth;
      el.classList.add("flash");
    }
    lastRaw = r.raw;
    const net = r.steps.filter((s) => s.source !== "local");
    const bytes = net.reduce((a, s) => a + s.bytes, 0);
    const explain = $("read-explain");
    explain.className = "";
    explain.textContent = net.length
      ? `Checked ${plural(r.steps.length, "file")} down from this block's state root: ${fmt(net.length)} fetched (${kb(bytes)}, ${fmt(ms)} ms), ${fmt(r.steps.length - net.length)} already here. It re-reads on every new block.`
      : `Nothing on this path changed in block ${fmt(b.number)}: all ${plural(r.steps.length, "file")} were already here, so no request was made.`;
    renderWalk(b, r.steps, r.storageRoot);
  } catch (e) {
    if (key !== reading) return;
    const explain = $("read-explain");
    explain.className = "fail";
    explain.textContent = `This read failed its check, so no value is shown: ${(e as Error).message}`;
    $("read-value").textContent = "Not shown";
    $("walk").innerHTML = "";
  }
  renderVitals();
}

function read(input: string) {
  $("readout").hidden = false;
  try {
    reading = parseKey(input);
  } catch (e) {
    reading = undefined;
    $("read-context").textContent = "";
    $("read-value").textContent = "";
    $("walk").innerHTML = "";
    $("read-explain").className = "fail";
    $("read-explain").textContent = (e as Error).message;
    return;
  }
  lastRaw = undefined;
  $("read-context").textContent = "";
  $("read-value").textContent = "…";
  $("read-explain").className = "";
  $("read-explain").textContent = tip ? "Fetching and hashing." : "Waiting for the newest block first.";
  $("walk").innerHTML = "";
  void reread();
}

// ---- Wiring ---------------------------------------------------------------------

const CALL_PRESETS: { label: string; to: string; expr: string }[] = [
  {
    label: "USDC balance of vitalik.eth",
    to: "0x1c7D4B196Cb0C7B01d743Fbc6116a902379C7238",
    expr: "balanceOf(address)(uint256:6 USDC) 0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045",
  },
  {
    label: "USDC token symbol",
    to: "0x1c7D4B196Cb0C7B01d743Fbc6116a902379C7238",
    expr: "symbol()(string)",
  },
  {
    label: "USDC total supply",
    to: "0x1c7D4B196Cb0C7B01d743Fbc6116a902379C7238",
    expr: "totalSupply()(uint256:6 USDC)",
  },
  {
    label: "Wrapped ETH in WETH9",
    to: "0xfFf9976782d46CC05630D1f6eBAb18b2324d6B14",
    expr: "totalSupply()(uint256:18 WETH)",
  },
];

const evmClient = new WasmEvmClient(get);
let activeCall: ParsedCallSpec | undefined;
let lastCallOut: string | undefined;

function renderCallWalk(b: Block, steps: EvmFetchStep[], gasUsed: number, reverted: boolean) {
  const arrow = `<span class="hop-arrow" aria-hidden="true">→</span>`;
  const anchor = `<span class="hop anchor"><span class="hop-top">block ${fmt(b.number)}</span><span class="hop-sub">${b.stateRoot.slice(0, 6)}…</span></span>`;
  const hops = steps.map(
    (s) =>
      `<span class="hop ${s.source}" title="${esc(s.path)}"><span class="hop-top">${esc(s.label)}</span>` +
      `<span class="hop-sub">${s.source === "local" ? "0 B" : kb(s.bytes)}</span></span>`,
  );
  const end = `<span class="hop result"><span class="hop-top">${reverted ? "reverted" : "evm ✓"}</span><span class="hop-sub">${fmt(gasUsed)} gas</span></span>`;
  $("call-walk").innerHTML = `<div class="walk-row">${[anchor, ...hops, end].join(arrow)}</div>`;
}

async function recall() {
  const spec = activeCall;
  const b = tip;
  if (!spec || !b) return;
  const t = performance.now();
  try {
    const res = await evmClient.call(b.hash, { to: spec.to, data: spec.data }, spec.returnType);
    if (spec !== activeCall || b !== tip) return;
    const ms = Math.round(performance.now() - t);
    const ahead = aheadOfSigned(b);
    const blockNote =
      sigError || !sigBlock
        ? `block ${fmt(b.number)} (node claim — awaiting committee signature)`
        : ahead === 0
          ? `block ${fmt(b.number)} (signed by sync committee)`
          : ahead !== undefined
            ? `newest block ${fmt(b.number)} (awaiting committee signature; signed through ${fmt(sigBlock.number)})`
            : `block ${fmt(b.number)} (node claim)`;

    const el = $("call-value");
    const explain = $("call-explain");
    if (res.reverted) {
      $("call-context").textContent = `Call to ${spec.to} reverted at ${blockNote}.`;
      el.textContent = res.revertReason ?? res.haltReason ?? "Execution reverted";
      explain.className = "fail";
      explain.textContent = `Spent ${fmt(res.gasUsed)} gas before reverting (${fmt(ms)} ms). Raw data: ${res.outputHex}`;
    } else {
      const shown = res.decoded ?? res.outputHex;
      $("call-context").textContent =
        `${spec.signature ? `${spec.signature} on ` : "Call to "}${spec.to}, at ${blockNote}.` +
        (res.decoded ? ` Raw hex: ${res.outputHex}` : "");
      el.textContent = shown;
      if (lastCallOut !== undefined && lastCallOut !== res.outputHex && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
        el.classList.remove("flash");
        void el.offsetWidth;
        el.classList.add("flash");
      }
      lastCallOut = res.outputHex;
      const net = res.steps.filter((s) => s.source !== "local");
      const bytes = net.reduce((a, s) => a + s.bytes, 0);
      explain.className = "";
      explain.textContent = res.steps.length
        ? `Executed locally in WebAssembly (${fmt(res.gasUsed)} gas, ${fmt(ms)} ms): checked ${plural(res.steps.length, "tile or bytecode file", "tiles and bytecode files")} (${kb(bytes)} fetched).`
        : `All state tiles and bytecodes for this call were already verified in this browser's EVM cache — executed locally in ${fmt(ms)} ms (${fmt(res.gasUsed)} gas, 0 requests).`;
    }
    renderCallWalk(b, res.steps, res.gasUsed, res.reverted);
  } catch (e) {
    if (spec !== activeCall) return;
    $("call-explain").className = "fail";
    $("call-explain").textContent = `Call failed verification: ${(e as Error).message}`;
    $("call-value").textContent = "Not shown";
    $("call-walk").innerHTML = "";
  }
  renderVitals();
}

function runCall(toInput: string, exprInput: string) {
  $("call-readout").hidden = false;
  try {
    activeCall = parseCallInput(toInput, exprInput);
  } catch (e) {
    activeCall = undefined;
    $("call-context").textContent = "";
    $("call-value").textContent = "";
    $("call-walk").innerHTML = "";
    $("call-explain").className = "fail";
    $("call-explain").textContent = (e as Error).message;
    return;
  }
  lastCallOut = undefined;
  $("call-context").textContent = "";
  $("call-value").textContent = "…";
  $("call-explain").className = "";
  $("call-explain").textContent = tip ? "Loading WebAssembly EVM and verifying state tiles." : "Waiting for the newest block first.";
  $("call-walk").innerHTML = "";
  void recall();
}

$("read-form").addEventListener("submit", (e) => {
  e.preventDefault();
  read($<HTMLInputElement>("key").value);
});
$("presets").innerHTML = PRESETS.map((p, i) => `<button type="button" data-i="${i}">${p.label}</button>`).join("");
$("presets").addEventListener("click", (e) => {
  const i = (e.target as HTMLElement).dataset.i;
  if (i === undefined) return;
  $<HTMLInputElement>("key").value = PRESETS[+i].key;
  read(PRESETS[+i].key);
});

$("call-form").addEventListener("submit", (e) => {
  e.preventDefault();
  runCall($<HTMLInputElement>("call-to").value, $<HTMLInputElement>("call-data").value);
});
$("call-presets").innerHTML = CALL_PRESETS.map((p, i) => `<button type="button" data-i="${i}">${p.label}</button>`).join("");
$("call-presets").addEventListener("click", (e) => {
  const i = (e.target as HTMLElement).dataset.i;
  if (i === undefined) return;
  const p = CALL_PRESETS[+i];
  $<HTMLInputElement>("call-to").value = p.to;
  $<HTMLInputElement>("call-data").value = p.expr;
  runCall(p.to, p.expr);
});

const strip = $("strip");
strip.addEventListener("pointermove", (e) => {
  const s = (e.target as HTMLElement).dataset.slot;
  if (s === undefined || +s === hoverSlot) return;
  hoverSlot = +s;
  renderStrip();
});
strip.addEventListener("pointerleave", () => {
  hoverSlot = undefined;
  renderStrip();
});

$("trust-checkpoint").innerHTML =
  `A single finalized Sepolia block root, <code>${short(CHECKPOINT)}</code>, fixed in this page's source. Add <code>?checkpoint=0x…</code> to the address to use one you trust instead. ` +
  `From it the browser follows the sync committee's BLS signatures, and checks that any newer tip headers chain directly onto the latest signed block.`;

document.addEventListener("visibilitychange", () => {
  connectHeadEvents();
  if (!document.hidden) void poll().then(() => sync(true));
});
setInterval(() => {
  if (!document.hidden && !sseSource && nowSecs() >= sseRetryAt) connectHeadEvents();
  if (!sseConnected || nowSecs() - lastSseAt >= 20) void sync(true);
}, 3000);
setInterval(() => void poll(), 12_000);
setInterval(() => {
  renderHead();
  renderStrip();
}, 1000);
connectHeadEvents();
void poll().then(() => sync(true));
