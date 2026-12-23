// Pure-TypeScript Ethereum beacon light-client verifier using @noble/curves
// (BLS12-381) and @noble/hashes (SHA-256). Verifies bootstrap → period updates
// → a finality or optimistic update from one trusted beacon checkpoint root,
// with zero WASM. The rules mirror crates/head (and helios-consensus-core).

import { bls12_381 } from "@noble/curves/bls12-381.js";
import { sha256 } from "@noble/hashes/sha2.js";
import { header, hex, unhex, type Block } from "./client.ts";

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

export type Network = {
  genesisTime: number;
  genesisValidatorsRoot: Uint8Array;
  /** Fork name, activation epoch and version, newest first. */
  forks: [name: string, epoch: number, version: number[]][];
};

export const MAINNET: Network = {
  genesisTime: 1_606_824_023,
  genesisValidatorsRoot: unhex("4b363db94e286120d76eb905340fdd4e54bfe9f06bf33ff6cf5ad27f511bfe95"),
  forks: [
    ["fulu", 411_392, [6, 0, 0, 0]],
    ["electra", 364_032, [5, 0, 0, 0]],
    ["deneb", 269_568, [4, 0, 0, 0]],
    ["capella", 194_048, [3, 0, 0, 0]],
    ["bellatrix", 144_896, [2, 0, 0, 0]],
    ["altair", 74_240, [1, 0, 0, 0]],
    ["genesis", 0, [0, 0, 0, 0]],
  ],
};

export const SEPOLIA: Network = {
  genesisTime: 1_655_733_600,
  genesisValidatorsRoot: unhex("d8ea171f3c94aea21ebc42a1ed61052acf3f9209c00e4efbaaddac09ed9b8078"),
  forks: [
    ["gloas", 353_024, [0x90, 0, 0, 0x76]],
    ["fulu", 272_640, [0x90, 0, 0, 0x75]],
    ["electra", 222_464, [0x90, 0, 0, 0x74]],
    ["deneb", 132_608, [0x90, 0, 0, 0x73]],
    ["capella", 56_832, [0x90, 0, 0, 0x72]],
    ["bellatrix", 100, [0x90, 0, 0, 0x71]],
    ["altair", 50, [0x90, 0, 0, 0x70]],
    ["genesis", 0, [0x90, 0, 0, 0x69]],
  ],
};

const DOMAIN_SYNC_COMMITTEE = new Uint8Array([7, 0, 0, 0]);
const ETH_BLS_DST = "BLS_SIG_BLS12381G2_XMD:SHA-256_SSWU_RO_POP_";
const SYNC_COMMITTEE_SIZE = 512;
const SLOTS_PER_EPOCH = 32;
const SLOTS_PER_SYNC_PERIOD = 8192;
const period = (slot: number) => Math.floor(slot / SLOTS_PER_SYNC_PERIOD);

/** Whether `fork` is active at `slot` (never, on a network that hasn't scheduled it). */
function since(net: Network, slot: number, fork: string): boolean {
  const f = net.forks.find(([name]) => name === fork);
  return f !== undefined && Math.floor(slot / SLOTS_PER_EPOCH) >= f[1];
}

function forkVersionForSlot(net: Network, slot: number): Uint8Array {
  const epoch = Math.floor(slot / SLOTS_PER_EPOCH);
  return new Uint8Array((net.forks.find(([, e]) => epoch >= e) ?? net.forks.at(-1)!)[2]);
}

// ---- SSZ merkleization primitives ------------------------------------------

const ZERO_HASHES: Uint8Array[] = [new Uint8Array(32)];
for (let i = 1; i < 32; i++) ZERO_HASHES.push(hashPair(ZERO_HASHES[i - 1], ZERO_HASHES[i - 1]));

function hashPair(a: Uint8Array, b: Uint8Array): Uint8Array {
  const buf = new Uint8Array(64);
  buf.set(a, 0);
  buf.set(b, 32);
  return sha256(buf);
}

function eq(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function nextPow2(n: number): number {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

function merkleize(chunks: Uint8Array[], limit?: number): Uint8Array {
  const count = limit ?? chunks.length;
  if (chunks.length > count) throw new Error("ssz: chunk count exceeds limit");
  if (count === 0) return ZERO_HASHES[0];
  const depth = Math.log2(nextPow2(count));
  if (depth === 0) return chunks[0] ?? ZERO_HASHES[0];
  let layer = chunks;
  for (let d = 0; d < depth; d++) {
    const next: Uint8Array[] = [];
    for (let i = 0; i < layer.length; i += 2) {
      const left = layer[i];
      const right = layer[i + 1] ?? ZERO_HASHES[d];
      next.push(hashPair(left, right));
    }
    if (!next.length) next.push(ZERO_HASHES[d + 1]);
    layer = next;
  }
  return layer[0];
}

function u64Chunk(v: bigint | number): Uint8Array {
  const out = new Uint8Array(32);
  let x = BigInt(v);
  for (let i = 0; i < 8; i++) {
    out[i] = Number(x & 0xffn);
    x >>= 8n;
  }
  return out;
}

function u256Chunk(v: bigint): Uint8Array {
  const out = new Uint8Array(32);
  let x = v;
  for (let i = 0; i < 32; i++) {
    out[i] = Number(x & 0xffn);
    x >>= 8n;
  }
  return out;
}

function bytesFixedChunk(b: Uint8Array, len: number): Uint8Array {
  if (b.length !== len) throw new Error(`ssz: expected ${len} bytes, got ${b.length}`);
  if (len === 32) return b;
  const out = new Uint8Array(32);
  out.set(b);
  return out;
}

function packBytes(b: Uint8Array): Uint8Array[] {
  const out: Uint8Array[] = [];
  for (let i = 0; i < b.length; i += 32) {
    const c = new Uint8Array(32);
    c.set(b.subarray(i, Math.min(i + 32, b.length)));
    out.push(c);
  }
  return out.length ? out : [ZERO_HASHES[0]];
}

function byteListRoot(b: Uint8Array, maxBytes: number): Uint8Array {
  if (b.length > maxBytes) throw new Error(`ssz: byte list exceeds ${maxBytes}`);
  const root = merkleize(packBytes(b), Math.ceil(maxBytes / 32));
  return hashPair(root, u64Chunk(b.length));
}

function isValidMerkleBranch(leaf: Uint8Array, branch: string[], depth: number, index: number, root: Uint8Array): boolean {
  if (branch.length !== depth) return false;
  let value = leaf;
  for (let i = 0; i < depth; i++) {
    const sib = bytesFixedChunk(unhex(branch[i]), 32);
    value = ((index >> i) & 1) === 1 ? hashPair(sib, value) : hashPair(value, sib);
  }
  return eq(value, root);
}

// ---- Beacon JSON types & SSZ container roots -------------------------------

type BeaconHeaderJson = {
  slot: string;
  proposer_index: string;
  parent_root: string;
  state_root: string;
  body_root: string;
};

type ExecutionHeaderJson = {
  parent_hash: string;
  fee_recipient: string;
  state_root: string;
  receipts_root: string;
  logs_bloom: string;
  prev_randao: string;
  block_number: string;
  gas_limit: string;
  gas_used: string;
  timestamp: string;
  extra_data: string;
  base_fee_per_gas: string;
  block_hash: string;
  transactions_root: string;
  withdrawals_root?: string;
  blob_gas_used?: string;
  excess_blob_gas?: string;
};

type LightClientHeaderJson = {
  beacon: BeaconHeaderJson;
  /** Before Gloas: the execution payload header itself. */
  execution?: ExecutionHeaderJson;
  /** From Gloas: only the settled execution block's hash. */
  execution_block_hash?: string;
  execution_branch?: string[];
};

type SyncCommitteeJson = {
  pubkeys: string[];
  aggregate_pubkey: string;
};

type SyncAggregateJson = {
  sync_committee_bits: string;
  sync_committee_signature: string;
};

type BootstrapJson = {
  data: {
    header: LightClientHeaderJson;
    current_sync_committee: SyncCommitteeJson;
    current_sync_committee_branch: string[];
  };
};

type UpdateJson = {
  data: {
    attested_header: LightClientHeaderJson;
    next_sync_committee: SyncCommitteeJson;
    next_sync_committee_branch: string[];
    finalized_header: LightClientHeaderJson;
    finality_branch: string[];
    sync_aggregate: SyncAggregateJson;
    signature_slot: string;
  };
};

type FinalityJson = {
  data: {
    attested_header: LightClientHeaderJson;
    finalized_header: LightClientHeaderJson;
    finality_branch: string[];
    sync_aggregate: SyncAggregateJson;
    signature_slot: string;
  };
};

function beaconHeaderRoot(h: BeaconHeaderJson): Uint8Array {
  return merkleize([
    u64Chunk(BigInt(h.slot)),
    u64Chunk(BigInt(h.proposer_index)),
    bytesFixedChunk(unhex(h.parent_root), 32),
    bytesFixedChunk(unhex(h.state_root), 32),
    bytesFixedChunk(unhex(h.body_root), 32),
  ]);
}

function executionHeaderRoot(net: Network, e: ExecutionHeaderJson, slot: number): Uint8Array {
  const bloom = unhex(e.logs_bloom);
  if (bloom.length !== 256) throw new Error("execution: logs_bloom must be 256 bytes");
  const fields: Uint8Array[] = [
    bytesFixedChunk(unhex(e.parent_hash), 32),
    bytesFixedChunk(unhex(e.fee_recipient), 20),
    bytesFixedChunk(unhex(e.state_root), 32),
    bytesFixedChunk(unhex(e.receipts_root), 32),
    merkleize(packBytes(bloom)),
    bytesFixedChunk(unhex(e.prev_randao), 32),
    u64Chunk(BigInt(e.block_number)),
    u64Chunk(BigInt(e.gas_limit)),
    u64Chunk(BigInt(e.gas_used)),
    u64Chunk(BigInt(e.timestamp)),
    byteListRoot(unhex(e.extra_data), 32),
    u256Chunk(BigInt(e.base_fee_per_gas)),
    bytesFixedChunk(unhex(e.block_hash), 32),
    bytesFixedChunk(unhex(e.transactions_root), 32),
  ];
  if (since(net, slot, "capella")) {
    if (e.withdrawals_root === undefined) throw new Error("execution: missing Capella withdrawals_root");
    fields.push(bytesFixedChunk(unhex(e.withdrawals_root), 32));
  }
  if (since(net, slot, "deneb")) {
    if (e.blob_gas_used === undefined || e.excess_blob_gas === undefined) {
      throw new Error("execution: missing Deneb blob gas fields");
    }
    fields.push(u64Chunk(BigInt(e.blob_gas_used)), u64Chunk(BigInt(e.excess_blob_gas)));
  }
  return merkleize(fields);
}

function pubkeyRoot(pkHex: string): Uint8Array {
  const pk = unhex(pkHex);
  if (pk.length !== 48) throw new Error(`sync_committee: pubkey must be 48 bytes`);
  return merkleize(packBytes(pk));
}

function syncCommitteeRoot(sc: SyncCommitteeJson): Uint8Array {
  if (sc.pubkeys.length !== SYNC_COMMITTEE_SIZE) {
    throw new Error(`sync_committee: expected ${SYNC_COMMITTEE_SIZE} pubkeys`);
  }
  const pubkeysRoot = merkleize(sc.pubkeys.map(pubkeyRoot), SYNC_COMMITTEE_SIZE);
  const aggRoot = pubkeyRoot(sc.aggregate_pubkey);
  return merkleize([pubkeysRoot, aggRoot]);
}

/** What a signed header says about execution: a block hash, and before Gloas
 *  the block's fields too. */
type Execution = { hash: string; block?: Block };

function verifyExecutionBranch(net: Network, h: LightClientHeaderJson, label: string): Execution {
  const slot = Number(h.beacon.slot);
  const bodyRoot = bytesFixedChunk(unhex(h.beacon.body_root), 32);
  if (since(net, slot, "gloas")) {
    // The header proves only the settled execution block hash (the signed
    // bid's parent_block_hash); the block itself is fetched and hashed after.
    if (!h.execution_block_hash || !h.execution_branch) throw new Error(`${label}: missing execution block hash`);
    const leaf = bytesFixedChunk(unhex(h.execution_block_hash), 32);
    if (!isValidMerkleBranch(leaf, h.execution_branch, 11, 808, bodyRoot)) {
      throw new Error(`${label}: invalid execution block hash proof`);
    }
    return { hash: hex(leaf) };
  }
  if (!h.execution || !h.execution_branch) throw new Error(`${label}: missing execution payload header`);
  const e = h.execution;
  // Execution payload is field 9 of BeaconBlockBody -> gindex 25 (depth 4, index 9).
  if (!isValidMerkleBranch(executionHeaderRoot(net, e, slot), h.execution_branch, 4, 9, bodyRoot)) {
    throw new Error(`${label}: invalid execution payload proof`);
  }
  const b32 = (x: string) => hex(bytesFixedChunk(unhex(x), 32));
  const hash = b32(e.block_hash);
  return { hash, block: { hash, parent: b32(e.parent_hash), stateRoot: b32(e.state_root), number: Number(e.block_number), timestamp: Number(e.timestamp) } };
}

/** [depth, index] of a proof into the beacon state, which grew in Electra and Gloas. */
function gindexFor(net: Network, slot: number, kind: "current" | "next" | "finality"): [number, number] {
  if (since(net, slot, "gloas")) return kind === "current" ? [11, 897] : kind === "next" ? [11, 898] : [9, 223];
  const electra = since(net, slot, "electra");
  if (kind === "current") return electra ? [6, 22] : [5, 22]; // gindex 86 vs 54
  if (kind === "next") return electra ? [6, 23] : [5, 23]; // gindex 87 vs 55
  return electra ? [7, 41] : [6, 41]; // gindex 169 vs 105
}

// ---- BLS12-381 sync committee signature check ------------------------------

function verifySyncAggregate(
  net: Network,
  committee: SyncCommitteeJson,
  agg: SyncAggregateJson,
  attestedHeader: BeaconHeaderJson,
  signatureSlot: number,
  label: string,
): number {
  const bits = unhex(agg.sync_committee_bits);
  if (bits.length !== SYNC_COMMITTEE_SIZE / 8) throw new Error(`${label}: invalid sync_committee_bits length`);
  const missing: Uint8Array[] = [];
  for (let i = 0; i < SYNC_COMMITTEE_SIZE; i++) {
    if (!((bits[i >> 3] >> (i & 7)) & 1)) missing.push(unhex(committee.pubkeys[i]));
  }
  const participants = SYNC_COMMITTEE_SIZE - missing.length;
  if (participants * 3 < SYNC_COMMITTEE_SIZE * 2) {
    throw new Error(`${label}: ${participants} of ${SYNC_COMMITTEE_SIZE} signed, under two thirds`);
  }

  // Fork version is determined by max(signature_slot, 1) - 1 per Altair+ spec.
  const forkVer = forkVersionForSlot(net, Math.max(signatureSlot, 1) - 1);
  const forkDataRoot = merkleize([bytesFixedChunk(forkVer, 4), net.genesisValidatorsRoot]);
  const domain = new Uint8Array(32);
  domain.set(DOMAIN_SYNC_COMMITTEE, 0);
  domain.set(forkDataRoot.subarray(0, 28), 4);
  const signingRoot = hashPair(beaconHeaderRoot(attestedHeader), domain);

  const bls = bls12_381.longSignatures;
  const sig = unhex(agg.sync_committee_signature);
  if (sig.length !== 96) throw new Error(`${label}: signature must be 96 bytes`);

  // Consensus commits to aggregate_pubkey == sum(all 512 pubkeys) in SyncCommittee
  // (already Merkle-verified against state_root), so subtracting the few non-signers
  // gives the exact same participating aggregate key with far fewer G1 decompressions.
  let valid = false;
  try {
    const full = bls12_381.G1.Point.fromBytes(unhex(committee.aggregate_pubkey));
    const aggPk = missing.length === 0 ? full : full.subtract(bls.aggregatePublicKeys(missing));
    const msg = bls.hash(signingRoot, ETH_BLS_DST);
    valid = bls.verify(sig, msg, aggPk);
  } catch {
    valid = false;
  }
  if (!valid) throw new Error(`${label}: invalid sync committee signature`);
  return participants;
}

// ---- Public entrypoints ----------------------------------------------------

/** The sync committees reachable from a checkpoint, one per period from `first`. */
export type Committees = { net: Network; checkpointSlot: number; first: number; byPeriod: SyncCommitteeJson[] };

/** What the sync committee signed: an execution block hash at a beacon slot. */
export type Signed = Execution & { slot: number; participants: number; signedAt: number };

type Checkpoint = { epoch: string; root: string };
/** A beacon node's `finality_checkpoints` answer. */
export type FinalityCheckpoints = { finalized: Checkpoint; current_justified: Checkpoint };

/** The finalized block root that every given beacon node agrees on. One node may be an epoch
 *  behind another: it then still lists the newer root, as justified. */
export function agreedCheckpoint(answers: FinalityCheckpoints[]): string {
  const { root } = answers.reduce((a, b) => (Number(b.finalized.epoch) > Number(a.finalized.epoch) ? b : a)).finalized;
  if (!answers.every((a) => a.finalized.root === root || a.current_justified.root === root))
    throw new Error("public beacon nodes disagree on the finalized block");
  return root;
}

/** Checks the bootstrap against the trusted checkpoint root, then each
 *  period update in turn, handing the committee on to the next period. */
export function verifyCommittees(net: Network, checkpointHex: string, bootstrapBytes: Uint8Array, updatesBytes: Uint8Array): Committees {
  const cp = unhex(checkpointHex);
  if (cp.length !== 32) throw new Error(`checkpoint must be 32 bytes, got ${cp.length}`);
  const dec = new TextDecoder();

  const bootstrap = JSON.parse(dec.decode(bootstrapBytes)) as BootstrapJson;
  const bHeader = bootstrap.data.header;
  const bootSlot = Number(bHeader.beacon.slot);
  const bootRoot = beaconHeaderRoot(bHeader.beacon);
  if (!eq(bootRoot, cp)) {
    throw new Error(`bootstrap: invalid header hash found: 0x${hex(bootRoot)}, expected: 0x${hex(cp)}`);
  }
  verifyExecutionBranch(net, bHeader, "bootstrap");
  const [curDepth, curIdx] = gindexFor(net, bootSlot, "current");
  const bootStateRoot = bytesFixedChunk(unhex(bHeader.beacon.state_root), 32);
  if (!isValidMerkleBranch(syncCommitteeRoot(bootstrap.data.current_sync_committee), bootstrap.data.current_sync_committee_branch, curDepth, curIdx, bootStateRoot)) {
    throw new Error("bootstrap: invalid current_sync_committee proof");
  }

  const first = period(bootSlot);
  const byPeriod = [bootstrap.data.current_sync_committee];
  const updates = JSON.parse(dec.decode(updatesBytes)) as UpdateJson[];
  if (!Array.isArray(updates)) throw new Error("updates.json: not a list");
  updates.forEach((item, i) => {
    const p = first + i;
    const u = item.data;
    const attSlot = Number(u.attested_header.beacon.slot);
    const finSlot = Number(u.finalized_header.beacon.slot);
    const uSigSlot = Number(u.signature_slot);
    if (period(attSlot) !== p) throw new Error(`update ${p}: attests period ${period(attSlot)}`);
    if (period(uSigSlot) !== p) throw new Error(`update ${p}: signed in period ${period(uSigSlot)}`);
    if (!(uSigSlot > attSlot && attSlot >= finSlot && finSlot > 0)) {
      throw new Error(`update ${p}: invalid slot ordering`);
    }
    verifyExecutionBranch(net, u.attested_header, `update ${p}`);
    verifyExecutionBranch(net, u.finalized_header, `update ${p}`);
    const attStateRoot = bytesFixedChunk(unhex(u.attested_header.beacon.state_root), 32);
    const [fDepth, fIdx] = gindexFor(net, attSlot, "finality");
    if (!isValidMerkleBranch(beaconHeaderRoot(u.finalized_header.beacon), u.finality_branch, fDepth, fIdx, attStateRoot)) {
      throw new Error(`update ${p}: invalid finality proof`);
    }
    const [nDepth, nIdx] = gindexFor(net, attSlot, "next");
    if (!isValidMerkleBranch(syncCommitteeRoot(u.next_sync_committee), u.next_sync_committee_branch, nDepth, nIdx, attStateRoot)) {
      throw new Error(`update ${p}: invalid next_sync_committee proof`);
    }
    verifySyncAggregate(net, byPeriod[i], u.sync_aggregate, u.attested_header.beacon, uSigSlot, `update ${p}`);
    byPeriod.push(u.next_sync_committee);
  });
  return { net, checkpointSlot: bootSlot, first, byPeriod };
}

/** Checks a finality or optimistic update's proofs and its sync-committee
 *  signature (two thirds of 512, for both kinds). Returns the finalized block
 *  hash for a finality update, the attested one for an optimistic update. */
export function verifySigned(c: Committees, bytes: Uint8Array, kind: "finality" | "optimistic"): Signed {
  const d = (JSON.parse(new TextDecoder().decode(bytes)) as FinalityJson).data;
  const sigSlot = Number(d.signature_slot);
  const attSlot = Number(d.attested_header.beacon.slot);
  const committee = c.byPeriod[period(sigSlot) - c.first];
  if (!committee) throw new Error(`${kind}: no sync committee for period ${period(sigSlot)} (checkpoint period ${c.first})`);

  let slot = attSlot;
  let signed = verifyExecutionBranch(c.net, d.attested_header, kind);
  if (kind === "finality") {
    slot = Number(d.finalized_header.beacon.slot);
    if (!(sigSlot > attSlot && attSlot >= slot)) throw new Error("finality: invalid slot ordering");
    if (slot === 0 || slot < c.checkpointSlot) throw new Error(`finality: slot ${slot} is before the checkpoint`);
    signed = verifyExecutionBranch(c.net, d.finalized_header, kind);
    const attStateRoot = bytesFixedChunk(unhex(d.attested_header.beacon.state_root), 32);
    const [fDepth, fIdx] = gindexFor(c.net, attSlot, "finality");
    if (!isValidMerkleBranch(beaconHeaderRoot(d.finalized_header.beacon), d.finality_branch, fDepth, fIdx, attStateRoot)) {
      throw new Error("finality: invalid finality proof");
    }
  } else if (!(sigSlot > attSlot && attSlot >= c.checkpointSlot)) {
    throw new Error("optimistic: invalid slot ordering");
  }
  const participants = verifySyncAggregate(c.net, committee, d.sync_aggregate, d.attested_header.beacon, sigSlot, kind);
  return { ...signed, slot, participants, signedAt: c.net.genesisTime + (sigSlot + 1) * 12 };
}

type Get = (path: string) => Promise<{ body: Uint8Array; cache: string }>;

/** The block a signed hash names: carried in the signed header before Gloas,
 *  fetched by hash and checked against it from Gloas on. */
export async function resolve(s: Signed, get: Get): Promise<Block> {
  return s.block ?? header((await get(`/v1/h/${s.hash}`)).body, s.hash);
}

/** Verify the finalized Ethereum execution head from a trusted beacon checkpoint
 *  and the three light-client JSON objects served at `/head/*`. */
export async function verifyHead(checkpoint: string, get: Get, net = MAINNET): Promise<VerifiedHead> {
  const [boot, upd, fin] = await Promise.all([
    get("/head/bootstrap.json"),
    get("/head/updates.json"),
    get("/head/finality.json"),
  ]);
  const t0 = performance.now();
  const committees = verifyCommittees(net, checkpoint, boot.body, upd.body);
  const signed = verifySigned(committees, fin.body, "finality");
  const ms = performance.now() - t0;
  const b = await resolve(signed, get);
  return {
    number: b.number,
    hash: b.hash,
    stateRoot: b.stateRoot,
    timestamp: b.timestamp,
    participants: signed.participants,
    signedAt: signed.signedAt,
    slot: signed.slot,
    checkpointSlot: committees.checkpointSlot,
    ms,
    bytes: boot.body.length + upd.body.length + fin.body.length,
    cache: { bootstrap: boot.cache, updates: upd.cache, finality: fin.cache },
  };
}
