//! Live Gloas beacon sync, parallel BAL prefetch, forward slot catch-up,
//! reorg recovery, and finalized epoch materializer (`docs/origin-spec.md` §3–§9).
//!
//! Responsibilities:
//! - [`BeaconSource`] + [`HttpBeaconSource`]: Beacon API client for light-client
//!   bootstrap/updates/finality/optimistic endpoints, Gloas execution payload
//!   envelopes, beacon header parent walking, and slot-based root lookups.
//! - [`prefetch_bal_subtrees`]: Concurrent pre-apply prefetch of cold account
//!   and finalized-contract storage subtrees from Tier 2 S3 into Tier 1 NVMe,
//!   resolving `PackPtr`s strictly from `ReadView::finalized` and bounded by
//!   `S3Config::max_in_flight`.
//! - [`materialize_epoch_layers`]: Path-keyed epoch materializer that reads
//!   finalized `BlockLayer`s directly from `NodeState`, updates upper tries and
//!   bottom `SubtreeBlob`s cleanly (supporting generic `old_depth -> new_depth`
//!   storage resplits across `D0..=D5`, owner-keyed `upper_storage`, sparse
//!   tries crossing pack depth, and shared node hashes), collects overwritten
//!   finalized nodes for 256-block retention, updates `ContractMeta`, and builds
//!   [`EpochBatch`].
//! - [`Ingestor`]: End-to-end live loop enforcing the hard `state_root`
//!   invariant, handling unfinalized reorgs and long-downtime forward slot
//!   catch-up, populating `/head/updates/<period>`, flushing finalized S3 epochs
//!   atomically into `ReadView::finalized`, triggering NVMe Pareto rebalances,
//!   and updating `/head/*` + `/healthz`.

use crate::codec::{ContractMeta, PackDepth, PackPtr, SubtreeBlob, SubtreeKey};
use crate::config::OriginConfig;
use crate::packs::{EpochBatch, EpochFlushReport};
use crate::state::{NodeState, BlockLayer, LatestHead, ReadView, StateError};
use crate::store::{FinalizedBackend, FinalizedSnapshot, ImmutableKind, ObjectStore, StoreError};
use crate::tiered::{RebalanceReport, TieredBackend};
use crate::trie_upd::{apply_parsed_bal, coalesce_bal, parse_bal, TrieDelta, TrieError};
use crate::trie_util::{
    choose_storage_pack_depth, collect_canonical_bfs, find_subtree_root_in_upper,
    index_subtree_by_path, nibbles_prefix_u32, prefix_to_nibbles, MAX_STORAGE_PACK_DEPTH,
};
use alloy_eip7928::AccountChanges;
use alloy_primitives::{keccak256, Bytes, B256};
use alloy_rlp::Decodable;
use alloy_trie::{nodes::TrieNode, Nibbles, EMPTY_ROOT_HASH};
use ethlight_head::{
    resolve_gloas_envelope_with, verify_gloas_envelope, verify_rlp_header,
    verify_unanchored_gloas_envelope, ExecutionRef, FinalityAdvance as HeadFinalityAdvance,
    HeadState, OptimisticAdvance as HeadOptimisticAdvance, VerifiedEnvelope,
};
use parking_lot::{Condvar, Mutex};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Slots per beacon sync-committee period (`32 slots/epoch * 256 epochs`).
const SLOTS_PER_SYNC_COMMITTEE_PERIOD: u64 = 8_192;

/// Default maximum HTTP body size accepted from a beacon API endpoint (64 MiB).
const MAX_BEACON_BODY_BYTES: u64 = 64 * 1024 * 1024;

/// Default max beacon parent hops when locating a single Gloas envelope across
/// skipped or withheld/`EMPTY` payload slots.
pub const DEFAULT_MAX_SLOT_WALK: usize = 64;

/// Default max execution-block ancestor hops when walking back to a known
/// unfinalized or finalized block before switching to forward slot catch-up.
pub const DEFAULT_MAX_CHAIN_WALK: usize = 256;

/// Consecutive transient errors before `/healthz` reports `"degraded"`.
const TRANSIENT_DEGRADED_THRESHOLD: u32 = 3;

/// Maximum number of unsigned speculative head blocks ingested ahead of the
/// sync-committee-verified `head.selected()` block.
const MAX_SPECULATIVE_TIP_BLOCKS: usize = 8;

/// Chunk size (in beacon slots) prefetched in parallel during two-phase catch-up.
const FORWARD_CATCHUP_CHUNK_SLOTS: u64 = 16;

/// Concurrent worker threads used to prefetch beacon slots & envelopes during catch-up
/// (kept modest so public Beacon REST APIs don't return HTTP 429 bursts).
const CATCHUP_FETCH_WORKERS: usize = 2;

/// Number of authenticated envelopes fetched & verified in parallel per replay window.
const CATCHUP_REPLAY_BATCH: usize = 16;

/// Log catch-up scan progress each time the backward scan crosses a multiple of this many slots.
const CATCHUP_PROGRESS_LOG_SLOTS: u64 = 512;

/// Log catch-up replay progress every this many applied blocks (a multiple of `CATCHUP_REPLAY_BATCH`).
const CATCHUP_PROGRESS_LOG_BLOCKS: usize = 256;

/// Compressed size trigger to split a `D0` contract even if `approx_leaves` is
/// below `TARGET_STORAGE_LEAVES_PER_BUCKET`.
const D0_RESPLIT_ZSTD_BYTES: usize = 64 * 1024;

/// Safety compressed size trigger to bump any `D1..=D4` contract's depth before
/// approaching `MAX_SUBTREE_RAW_BYTES`.
const BUCKET_RESPLIT_ZSTD_BYTES: usize = 256 * 1024;

// ============================================================================
// 1. Errors & Reports
// ============================================================================

/// Errors surfaced by the live Gloas + BAL ingest pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IngestError {
    /// Transient beacon HTTP / transport / JSON error (retryable in `run_loop`).
    Beacon(String),
    /// HARD HALT: recomputed MPT `state_root` does not match verified header.
    StateRootMismatch {
        block_number: u64,
        block_hash: B256,
        bal_hash: B256,
        expected: B256,
        computed: B256,
    },
    /// HARD HALT: raw BAL bytes failed `keccak256(raw_bal) == header.block_access_list_hash`.
    BalHashMismatch {
        block_number: u64,
        block_hash: B256,
        expected: Option<B256>,
        actual: B256,
    },
    /// HARD HALT: chain attempted to reorg or walked behind a finalized block.
    BehindFinalized(String),
    /// HARD HALT: S3 epoch commit succeeded, but publishing the new snapshot into
    /// `NodeState` failed (in-memory state diverged from durable S3 state).
    PostCommitState(String),
    /// Broken parent chain or walk limit hit (retryable / recoverable via catch-up).
    ParentLinkage(String),
    /// Underlying S3/NVMe store error (`PreconditionFailed` is a fatal fence).
    Store(StoreError),
    /// `NodeState` mutation error.
    State(StateError),
    /// MPT / BAL decode or update error.
    Trie(TrieError),
    /// Beacon light-client verification error.
    Head(String),
}

impl IngestError {
    /// Returns `true` for deterministic hard-halt invariants that must
    /// immediately stop the live ingest loop.
    pub fn is_fatal(&self) -> bool {
        matches!(
            self,
            IngestError::StateRootMismatch { .. }
                | IngestError::Store(StoreError::PreconditionFailed(_))
                | IngestError::PostCommitState(_)
                | IngestError::BehindFinalized(_)
                | IngestError::BalHashMismatch { .. }
        )
    }
}

impl fmt::Display for IngestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IngestError::Beacon(msg) => write!(f, "beacon error: {msg}"),
            IngestError::StateRootMismatch {
                block_number,
                block_hash,
                bal_hash,
                expected,
                computed,
            } => write!(
                f,
                "HARD HALT state_root mismatch at block {block_number} ({block_hash:#x}, bal {bal_hash:#x}): expected {expected:#x}, computed {computed:#x}"
            ),
            IngestError::BalHashMismatch { block_number, block_hash, expected, actual } => write!(
                f,
                "BAL hash mismatch at block {block_number} ({block_hash:#x}): expected {expected:?}, got {actual:#x}"
            ),
            IngestError::BehindFinalized(msg) => write!(f, "behind finalized block: {msg}"),
            IngestError::PostCommitState(msg) => {
                write!(f, "HARD HALT post-commit state divergence: {msg}")
            }
            IngestError::ParentLinkage(msg) => write!(f, "parent linkage error: {msg}"),
            IngestError::Store(e) => write!(f, "store error: {e}"),
            IngestError::State(e) => write!(f, "state error: {e}"),
            IngestError::Trie(e) => write!(f, "trie error: {e}"),
            IngestError::Head(msg) => write!(f, "head verification error: {msg}"),
        }
    }
}

impl std::error::Error for IngestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            IngestError::Store(e) => Some(e),
            IngestError::State(e) => Some(e),
            IngestError::Trie(e) => Some(e),
            _ => None,
        }
    }
}

impl From<StoreError> for IngestError {
    fn from(e: StoreError) -> Self {
        Self::Store(e)
    }
}

impl From<StateError> for IngestError {
    fn from(e: StateError) -> Self {
        Self::State(e)
    }
}

impl From<TrieError> for IngestError {
    fn from(e: TrieError) -> Self {
        Self::Trie(e)
    }
}

/// Telemetry returned by [`prefetch_bal_subtrees`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefetchReport {
    pub total_keys: usize,
    pub warm_keys: usize,
    pub fetched_keys: usize,
    pub absent_keys: usize,
}

/// Summary of applying one verified Gloas block envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApplyReport {
    pub block_number: u64,
    pub block_hash: B256,
    pub state_root: B256,
    pub bal_hash: B256,
    pub touched_accounts: usize,
    pub prefetch: PrefetchReport,
}

/// Summary of applying a contiguous chain of verified envelopes (with optional reorg).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChainApplyReport {
    pub reorged_blocks: usize,
    pub applied_blocks: usize,
    pub tip_number: u64,
    pub tip_hash: B256,
    pub tip_state_root: B256,
}

/// Summary of one [`Ingestor::poll_once`] cycle.
#[derive(Debug, Clone, Default)]
pub struct PollReport {
    pub finality_advanced: bool,
    pub optimistic_changed: bool,
    pub optimistic_slot_advanced: bool,
    pub reorged_blocks: usize,
    pub applied_blocks: usize,
    pub tip_number: u64,
    pub tip_hash: B256,
    pub finalized_number: u64,
    pub finalized_hash: B256,
    pub epoch_flushed: Option<EpochFlushReport>,
    pub rebalance: Option<RebalanceReport>,
}

// ============================================================================
// 2. BeaconSource Trait & HttpBeaconSource
// ============================================================================

/// Abstraction over a Beacon API node for light-client updates, Gloas
/// execution payload envelopes, beacon parent-root walking, and slot lookups.
pub trait BeaconSource: Send + Sync {
    /// `GET /eth/v1/beacon/light_client/bootstrap/0x{checkpoint}`
    fn fetch_bootstrap(&self, checkpoint: B256) -> Result<Bytes, IngestError>;

    /// `GET /eth/v1/beacon/light_client/updates?start_period=...&count=...`
    fn fetch_updates(&self, start_period: u64, count: u64) -> Result<Bytes, IngestError>;

    /// `GET /eth/v1/beacon/light_client/finality_update`
    fn fetch_finality_update(&self) -> Result<Bytes, IngestError>;

    /// `GET /eth/v1/beacon/light_client/optimistic_update`
    fn fetch_optimistic_update(&self) -> Result<Bytes, IngestError>;

    /// `GET /eth/v1/beacon/execution_payload_envelopes/0x{block_root}` (`404` -> `Ok(None)`).
    fn fetch_gloas_envelope(&self, block_root: B256) -> Result<Option<Bytes>, IngestError>;

    /// `GET /eth/v1/beacon/headers/0x{block_root}` -> `data.header.message.parent_root`
    /// (`404` -> `Ok(None)`).
    fn fetch_parent_beacon_root(&self, block_root: B256) -> Result<Option<B256>, IngestError>;

    /// `GET /eth/v1/beacon/headers/{slot}` -> `data.root` (`404` -> `Ok(None)`).
    fn fetch_beacon_root_at_slot(&self, slot: u64) -> Result<Option<B256>, IngestError>;

    /// `GET /eth/v1/beacon/execution_payload_envelopes/head` (`404` -> `Ok(None)`).
    fn fetch_head_gloas_envelope(&self) -> Result<Option<Bytes>, IngestError> {
        Ok(None)
    }

    /// Non-blocking single-attempt fetch of a speculative Gloas envelope by `block_root`
    /// (defaults to [`Self::fetch_gloas_envelope`] for mock sources).
    fn fetch_speculative_gloas_envelope(
        &self,
        block_root: B256,
    ) -> Result<Option<Bytes>, IngestError> {
        self.fetch_gloas_envelope(block_root)
    }
}

/// Beacon SSE topics requested on Gloas-capable endpoints (`execution_payload`
/// fires the instant a builder's `ExecutionPayloadEnvelope` + BAL is imported).
const SSE_TOPICS_GLOAS: &str =
    "head,execution_payload,light_client_optimistic_update,light_client_finality_update";

/// Fallback Beacon SSE topics for pre-Gloas endpoints that return HTTP 400 on
/// unknown topic `execution_payload`.
const SSE_TOPICS_BASE: &str =
    "head,light_client_optimistic_update,light_client_finality_update";

/// Default per-read idle timeout on Beacon SSE streams (~3.75 slots). Detects
/// half-open TCP drops even when no RST/FIN arrives.
const DEFAULT_SSE_READ_TIMEOUT: Duration = Duration::from_secs(45);

/// Maximum wall-clock duration an open SSE stream may go without delivering a
/// parsed beacon event (~4 slots), preventing keepalive-only (`:`) streams from
/// holding the connection indefinitely without rotating to a healthy upstream.
const DEFAULT_SSE_MAX_EVENT_IDLE: Duration = Duration::from_secs(48);

/// Maximum bytes buffered for a single SSE line before tainting & draining the frame.
const MAX_SSE_LINE_BYTES: usize = 256 * 1024;

/// Maximum accumulated `data:` payload bytes accepted for a single SSE event.
const MAX_SSE_EVENT_BYTES: usize = 1024 * 1024;

/// Parsed event received from `/eth/v1/events`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BeaconSseEvent {
    /// `event: head` — new canonical beacon block `(slot, beacon_block_root)`.
    Head { slot: u64, block_root: B256 },
    /// `event: execution_payload` — Gloas `ExecutionPayloadEnvelope` imported into hot DB.
    ExecutionPayload {
        slot: u64,
        block_root: B256,
        block_hash: B256,
    },
    /// `event: light_client_optimistic_update` — attested slot + normalized Beacon API JSON.
    OptimisticUpdate { slot: u64, bytes: Bytes },
    /// `event: light_client_finality_update` — finalized slot + normalized Beacon API JSON.
    FinalityUpdate { slot: u64, bytes: Bytes },
}

/// Coalesced snapshot drained by [`Ingestor`] on each SSE wakeup.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SseBatch {
    pub connected: bool,
    pub latest_head: Option<(u64, B256)>,
    pub latest_execution_payload: Option<(u64, B256, B256)>,
    pub optimistic_update: Option<Bytes>,
    pub finality_update: Option<Bytes>,
}

impl SseBatch {
    pub fn has_events(&self) -> bool {
        self.latest_head.is_some()
            || self.latest_execution_payload.is_some()
            || self.optimistic_update.is_some()
            || self.finality_update.is_some()
    }
}

#[derive(Debug, Default)]
struct SseInbox {
    batch: SseBatch,
    opt_slot: u64,
    fin_slot: u64,
    woken: bool,
}

impl SseInbox {
    fn has_companion_event(&self) -> bool {
        self.batch.latest_execution_payload.is_some()
            || self.batch.optimistic_update.is_some()
            || self.batch.finality_update.is_some()
    }
}

/// Bounded coalescing mailbox bridging the background Beacon SSE stream thread
/// and [`Ingestor`].
#[derive(Debug, Default)]
pub struct BeaconSseMailbox {
    inner: (Mutex<SseInbox>, Condvar),
}

impl BeaconSseMailbox {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Update live SSE connection state, waking [`Ingestor`] immediately on
    /// disconnect so fast REST polling resumes without waiting out a 12s idle window.
    pub fn set_connected(&self, connected: bool) {
        let mut g = self.inner.0.lock();
        if g.batch.connected != connected {
            g.batch.connected = connected;
            if !connected {
                g.woken = true;
            }
            self.inner.1.notify_all();
        }
    }

    pub fn is_connected(&self) -> bool {
        self.inner.0.lock().batch.connected
    }

    /// Coalesce a newly parsed SSE event into the mailbox and wake [`Ingestor`].
    ///
    /// `Head` and `ExecutionPayload` use last-write-wins so an intra-batch reorg
    /// to an earlier slot is honored; light-client updates keep the highest slot.
    pub fn push(&self, event: BeaconSseEvent) {
        let mut g = self.inner.0.lock();
        match event {
            BeaconSseEvent::Head { slot, block_root } => {
                g.batch.latest_head = Some((slot, block_root));
            }
            BeaconSseEvent::ExecutionPayload { slot, block_root, block_hash } => {
                g.batch.latest_execution_payload = Some((slot, block_root, block_hash));
            }
            BeaconSseEvent::OptimisticUpdate { slot, bytes } => {
                if g.batch.optimistic_update.is_none() || slot >= g.opt_slot {
                    g.opt_slot = slot;
                    g.batch.optimistic_update = Some(bytes);
                }
            }
            BeaconSseEvent::FinalityUpdate { slot, bytes } => {
                if g.batch.finality_update.is_none() || slot >= g.fin_slot {
                    g.fin_slot = slot;
                    g.batch.finality_update = Some(bytes);
                }
            }
        }
        g.woken = true;
        self.inner.1.notify_all();
    }

    /// Atomically drain all pending coalesced SSE events.
    pub fn drain(&self) -> SseBatch {
        let mut g = self.inner.0.lock();
        g.woken = false;
        g.opt_slot = 0;
        g.fin_slot = 0;
        SseBatch {
            connected: g.batch.connected,
            latest_head: g.batch.latest_head.take(),
            latest_execution_payload: g.batch.latest_execution_payload.take(),
            optimistic_update: g.batch.optimistic_update.take(),
            finality_update: g.batch.finality_update.take(),
        }
    }

    /// Wait up to `timeout` for an actionable SSE event (interruptible within
    /// `<= 100 ms` on `shutdown`). If woken solely by `event: head`, briefly
    /// coalesces up to `15 ms` so a companion `light_client_optimistic_update`
    /// arriving in the next TCP segment is processed in the same cycle.
    pub fn wait_for_wake(&self, timeout: Duration, shutdown: &AtomicBool) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        while !shutdown.load(Ordering::Relaxed) {
            let now = std::time::Instant::now();
            if now >= deadline {
                return self.inner.0.lock().woken;
            }
            let step = (deadline - now).min(Duration::from_millis(100));
            let mut g = self.inner.0.lock();
            if !g.woken {
                let _ = self.inner.1.wait_for(&mut g, step);
            }
            if g.woken {
                self.coalesce_companion_after_head(&mut g, shutdown);
                return true;
            }
        }
        false
    }

    fn coalesce_companion_after_head(
        &self,
        g: &mut parking_lot::MutexGuard<'_, SseInbox>,
        shutdown: &AtomicBool,
    ) {
        if g.batch.latest_head.is_none() || g.has_companion_event() {
            return;
        }
        let until = std::time::Instant::now() + Duration::from_millis(15);
        while !g.has_companion_event() && !shutdown.load(Ordering::Relaxed) {
            let rem = until.saturating_duration_since(std::time::Instant::now());
            if rem.is_zero() {
                break;
            }
            let _ = self.inner.1.wait_for(g, rem);
        }
    }
}

enum BoundedLine {
    Eof,
    Line,
    Oversized,
}

/// Read a single `\n`-delimited SSE line into `out` capped at `max_bytes`.
/// Per WHATWG SSE framing, an unterminated trailing line at EOF is discarded.
/// Oversized lines drain up to `\n` without allocating and return `Oversized`.
fn read_bounded_sse_line<R: std::io::BufRead + ?Sized>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> std::io::Result<BoundedLine> {
    out.clear();
    let mut oversized = false;
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            out.clear();
            return Ok(BoundedLine::Eof);
        }
        if let Some(nl_pos) = buf.iter().position(|&b| b == b'\n') {
            append_sse_chunk(out, &buf[..nl_pos], max_bytes, &mut oversized);
            if !oversized && out.last() == Some(&b'\r') {
                out.pop();
            }
            reader.consume(nl_pos + 1);
            return Ok(if oversized { BoundedLine::Oversized } else { BoundedLine::Line });
        }
        let len = buf.len();
        append_sse_chunk(out, buf, max_bytes, &mut oversized);
        reader.consume(len);
    }
}

fn append_sse_chunk(out: &mut Vec<u8>, chunk: &[u8], max_bytes: usize, oversized: &mut bool) {
    if *oversized {
        return;
    }
    if out.len().saturating_add(chunk.len()) <= max_bytes {
        out.extend_from_slice(chunk);
    } else {
        out.clear();
        *oversized = true;
    }
}

#[derive(Default)]
struct SseFrameAcc {
    event_type: String,
    data_buf: Vec<u8>,
    has_data: bool,
    tainted: bool,
}

impl SseFrameAcc {
    fn reset(&mut self) {
        self.event_type.clear();
        self.data_buf.clear();
        self.has_data = false;
        self.tainted = false;
    }

    fn taint(&mut self) {
        self.tainted = true;
        self.data_buf.clear();
        self.has_data = false;
    }

    fn feed_line(&mut self, raw_line: &[u8]) -> Option<(String, Bytes)> {
        let line = raw_line.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(raw_line);
        if line.is_empty() {
            let out = if self.has_data && !self.tainted {
                let ev = if self.event_type.is_empty() {
                    "message".to_owned()
                } else {
                    std::mem::take(&mut self.event_type)
                };
                Some((ev, Bytes::from(std::mem::take(&mut self.data_buf))))
            } else {
                None
            };
            self.reset();
            return out;
        }
        if line[0] == b':' || self.tainted {
            return None;
        }
        let (field, val) = match line.iter().position(|&b| b == b':') {
            Some(colon) => {
                let rest = &line[colon + 1..];
                (&line[..colon], rest.strip_prefix(b" ").unwrap_or(rest))
            }
            None => (line, &b""[..]),
        };
        match field {
            b"event" => match std::str::from_utf8(val) {
                Ok(s) if val.len() <= 128 => {
                    self.event_type.clear();
                    self.event_type.push_str(s);
                }
                _ => self.taint(),
            },
            b"data" => {
                let extra = usize::from(self.has_data).saturating_add(val.len());
                if self.data_buf.len().saturating_add(extra) > MAX_SSE_EVENT_BYTES {
                    self.taint();
                } else {
                    if self.has_data {
                        self.data_buf.push(b'\n');
                    }
                    self.data_buf.extend_from_slice(val);
                    self.has_data = true;
                }
            }
            _ => {}
        }
        None
    }
}

/// Read the next complete `(event_type, data)` frame from a `text/event-stream`
/// reader, honoring comment heartbeats (`:`), multi-line `data:`, and strict
/// per-line / per-event memory caps.
pub fn read_next_sse_frame<R: std::io::BufRead + ?Sized>(
    reader: &mut R,
    line_buf: &mut Vec<u8>,
) -> std::io::Result<Option<(String, Bytes)>> {
    read_next_sse_frame_until(reader, line_buf, None)
}

fn read_next_sse_frame_until<R: std::io::BufRead + ?Sized>(
    reader: &mut R,
    line_buf: &mut Vec<u8>,
    deadline: Option<std::time::Instant>,
) -> std::io::Result<Option<(String, Bytes)>> {
    let mut acc = SseFrameAcc::default();
    loop {
        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "beacon SSE stream exceeded max event idle timeout",
            ));
        }
        match read_bounded_sse_line(reader, line_buf, MAX_SSE_LINE_BYTES)? {
            BoundedLine::Eof => return Ok(None),
            BoundedLine::Oversized => acc.taint(),
            BoundedLine::Line => {
                if let Some(frame) = acc.feed_line(line_buf) {
                    return Ok(Some(frame));
                }
            }
        }
    }
}

fn parse_json_u64(v: &serde_json::Value) -> Option<u64> {
    v.as_str().and_then(|s| s.parse::<u64>().ok()).or_else(|| v.as_u64())
}

fn parse_json_b256(v: &serde_json::Value) -> Option<B256> {
    v.as_str()?.parse::<B256>().ok()
}

/// Normalize a Beacon SSE light-client update JSON payload so it always carries
/// the top-level `{"data": ...}` envelope expected by [`ethlight_head`] and `/head/*`,
/// returning `(slot, normalized_bytes)` and rejecting unparseable updates upfront.
fn normalize_lc_sse_json(raw: Bytes, header_key: &str) -> Option<(u64, Bytes)> {
    let v: serde_json::Value = serde_json::from_slice(&raw).ok()?;
    let obj = v.as_object()?;
    if let Some(inner) = obj.get("data") {
        let slot = parse_json_u64(&inner[header_key]["beacon"]["slot"])?;
        return Some((slot, raw));
    }
    if let Some(hdr) = obj.get(header_key) {
        let slot = parse_json_u64(&hdr["beacon"]["slot"])?;
        let wrapped = serde_json::json!({ "data": v });
        let bytes = serde_json::to_vec(&wrapped).ok().map(Bytes::from)?;
        return Some((slot, bytes));
    }
    None
}

/// Parse one `(event_type, data)` SSE frame into a typed [`BeaconSseEvent`].
pub fn parse_beacon_sse_event(event_type: &str, data: Bytes) -> Option<BeaconSseEvent> {
    match event_type {
        "head" => {
            let v: serde_json::Value = serde_json::from_slice(&data).ok()?;
            let payload = v.get("data").unwrap_or(&v);
            let slot = parse_json_u64(&payload["slot"])?;
            let block_root = parse_json_b256(&payload["block"])?;
            Some(BeaconSseEvent::Head { slot, block_root })
        }
        "execution_payload" => {
            let v: serde_json::Value = serde_json::from_slice(&data).ok()?;
            let payload = v.get("data").unwrap_or(&v);
            let slot = parse_json_u64(&payload["slot"])?;
            let block_root = parse_json_b256(&payload["block_root"])?;
            let block_hash = parse_json_b256(&payload["block_hash"])?;
            Some(BeaconSseEvent::ExecutionPayload { slot, block_root, block_hash })
        }
        "light_client_optimistic_update" => normalize_lc_sse_json(data, "attested_header")
            .map(|(slot, bytes)| BeaconSseEvent::OptimisticUpdate { slot, bytes }),
        "light_client_finality_update" => normalize_lc_sse_json(data, "finalized_header")
            .map(|(slot, bytes)| BeaconSseEvent::FinalityUpdate { slot, bytes }),
        _ => None,
    }
}

/// Strip userinfo, path, and query parameters from a beacon URL so SSE logs
/// show `scheme://host[:port]` without leaking embedded API keys.
fn redact_beacon_origin(url: &str) -> String {
    let Some((scheme, rest)) = url.split_once("://") else {
        return "<beacon>".to_owned();
    };
    let after_userinfo = rest.rsplit_once('@').map_or(rest, |(_, r)| r);
    let host_port = after_userinfo.split(['/', '?', '#']).next().unwrap_or("");
    if host_port.is_empty() {
        "<beacon>".to_owned()
    } else {
        format!("{scheme}://{host_port}")
    }
}

fn is_event_stream_content_type(content_type: Option<&str>) -> bool {
    let Some(ct) = content_type else {
        return false;
    };
    let media = ct.split(';').next().unwrap_or("").trim();
    media.eq_ignore_ascii_case("text/event-stream")
}

fn sleep_interruptible(stop: &AtomicBool, dur: Duration) {
    let deadline = std::time::Instant::now() + dur;
    while !stop.load(Ordering::Relaxed) {
        let now = std::time::Instant::now();
        if now >= deadline {
            break;
        }
        std::thread::sleep((deadline - now).min(Duration::from_millis(50)));
    }
}

/// Transport-agnostic multi-endpoint SSE connection manager.
///
/// `connect` attempts `GET sse_url`: if `(200..300)` + `text/event-stream`, it
/// invokes `stream_fn(&mut buf_reader)` and returns `Some((status, true))`;
/// otherwise returns `Some((status, is_sse))` or `None` on transport error.
fn run_sse_loop<F>(
    urls: &[String],
    preferred_url: &AtomicUsize,
    stop: &AtomicBool,
    mailbox: &BeaconSseMailbox,
    healthy_reconnect_pause: Duration,
    max_event_idle: Duration,
    mut connect: F,
) where
    F: FnMut(&str, &mut dyn FnMut(&mut dyn std::io::BufRead)) -> Option<(u16, bool)>,
{
    if urls.is_empty() || urls.iter().all(|u| u.is_empty()) {
        return;
    }
    let mut no_exec_payload_topic = vec![false; urls.len()];
    let mut start_idx = 0usize;
    let mut sweep_failures = 0u32;
    let mut line_buf = Vec::with_capacity(4096);

    while !stop.load(Ordering::Relaxed) {
        let mut had_healthy_session = false;

        for offset in 0..urls.len() {
            if stop.load(Ordering::Relaxed) {
                mailbox.set_connected(false);
                return;
            }
            let idx = (start_idx + offset) % urls.len();
            let base = &urls[idx];
            if base.is_empty() {
                continue;
            }

            let redacted = redact_beacon_origin(base);
            let mut streamed = false;
            let mut events_received = 0u64;
            let mut connected_at = std::time::Instant::now();

            for attempt_topics in 0..2 {
                let topics = if no_exec_payload_topic[idx] {
                    SSE_TOPICS_BASE
                } else {
                    SSE_TOPICS_GLOAS
                };
                let sse_url = format!("{base}/eth/v1/events?topics={topics}");
                let gloas_active = !no_exec_payload_topic[idx];

                let outcome = connect(&sse_url, &mut |reader| {
                    streamed = true;
                    connected_at = std::time::Instant::now();
                    preferred_url.store(idx, Ordering::Relaxed);
                    mailbox.set_connected(true);
                    tracing::info!(
                        endpoint = %redacted,
                        gloas_payload_topic = gloas_active,
                        "connected to beacon SSE stream"
                    );
                    let mut idle_deadline = std::time::Instant::now() + max_event_idle;
                    while !stop.load(Ordering::Relaxed) {
                        match read_next_sse_frame_until(reader, &mut line_buf, Some(idle_deadline))
                        {
                            Ok(Some((event_type, data))) => {
                                if let Some(ev) = parse_beacon_sse_event(&event_type, data) {
                                    events_received = events_received.saturating_add(1);
                                    idle_deadline = std::time::Instant::now() + max_event_idle;
                                    mailbox.push(ev);
                                }
                            }
                            Ok(None) | Err(_) => break,
                        }
                    }
                });

                match outcome {
                    Some((400, _)) if !no_exec_payload_topic[idx] && attempt_topics == 0 => {
                        tracing::debug!(endpoint = %redacted, "beacon SSE returned 400 for Gloas topics; retrying with base topics");
                        no_exec_payload_topic[idx] = true;
                        continue;
                    }
                    Some((status, false)) => {
                        tracing::debug!(endpoint = %redacted, status, "skipping beacon endpoint that rejected SSE stream");
                        break;
                    }
                    None => {
                        tracing::debug!(endpoint = %redacted, "beacon SSE connection attempt failed");
                        break;
                    }
                    _ => break,
                }
            }

            if !streamed {
                continue;
            }

            mailbox.set_connected(false);
            if stop.load(Ordering::Relaxed) {
                return;
            }

            let uptime = connected_at.elapsed();
            tracing::info!(
                endpoint = %redacted,
                events = events_received,
                uptime_ms = uptime.as_millis() as u64,
                "beacon SSE stream disconnected"
            );

            // Treat a session as healthy ONLY when it actually delivered >= 1 beacon event.
            if events_received > 0 {
                had_healthy_session = true;
                start_idx = idx;
                if uptime >= Duration::from_secs(5)
                    || healthy_reconnect_pause < Duration::from_millis(50)
                {
                    sweep_failures = 0;
                    sleep_interruptible(stop, healthy_reconnect_pause);
                } else {
                    let backoff_ms =
                        500u64.saturating_mul(1u64 << sweep_failures.min(4)).min(8_000);
                    sweep_failures = sweep_failures.saturating_add(1);
                    sleep_interruptible(stop, Duration::from_millis(backoff_ms));
                }
                break;
            }
        }

        if !had_healthy_session && !stop.load(Ordering::Relaxed) {
            no_exec_payload_topic.fill(false);
            let backoff_ms = 500u64.saturating_mul(1u64 << sweep_failures.min(4)).min(8_000);
            tracing::warn!(
                backoff_ms,
                endpoints = urls.len(),
                "no beacon endpoint provided an active SSE stream; falling back to REST polling and retrying"
            );
            sweep_failures = sweep_failures.saturating_add(1);
            start_idx = (start_idx + 1) % urls.len();
            sleep_interruptible(stop, Duration::from_millis(backoff_ms));
        }
    }
    mailbox.set_connected(false);
}

/// Synchronous HTTP [`BeaconSource`] backed by `ureq = "3"`.
///
/// Supports comma-separated upstream URLs (`primary,fallback1,...`) for automatic
/// failover on rate-limits/5xx and historical checkpoint lookups.
#[derive(Debug, Clone)]
pub struct HttpBeaconSource {
    base_urls: Vec<String>,
    timeout: Duration,
    agent: ureq::Agent,
    fast_agent: ureq::Agent,
    preferred_url: Arc<AtomicUsize>,
}

impl HttpBeaconSource {
    /// Create a new HTTP beacon client with explicit `base_url` (or comma-separated URLs)
    /// and request `timeout`.
    pub fn new(base_url: impl Into<String>, timeout: Duration) -> Self {
        let raw = base_url.into();
        let mut base_urls: Vec<String> = raw
            .split(',')
            .map(|s| s.trim().trim_end_matches('/').to_owned())
            .filter(|s| !s.is_empty())
            .collect();
        if base_urls.is_empty() {
            base_urls.push(String::new());
        }
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(timeout))
            .build()
            .into();
        let fast_agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(3).min(timeout)))
            .build()
            .into();
        Self {
            base_urls,
            timeout,
            agent,
            fast_agent,
            preferred_url: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Create a new HTTP beacon client with a sensible 15-second timeout.
    pub fn with_default_timeout(base_url: impl Into<String>) -> Self {
        Self::new(base_url, Duration::from_secs(15))
    }

    pub fn base_url(&self) -> &str {
        &self.base_urls[0]
    }

    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Single-attempt, 3s-timeout bootstrap fetch for non-blocking HTTP miss resolution.
    pub fn fetch_bootstrap_fast(&self, checkpoint: B256) -> Result<Option<Bytes>, IngestError> {
        self.get_optional_bytes_fast(
            &format!("/eth/v1/beacon/light_client/bootstrap/{checkpoint:#x}"),
            true,
        )
    }

    /// Spawn a background Beacon SSE listener against `/eth/v1/events` across
    /// configured `--beacon` endpoints, streaming `head`, `execution_payload`,
    /// `light_client_optimistic_update`, and `light_client_finality_update`
    /// directly into `mailbox`.
    pub fn spawn_sse_listener(
        &self,
        stop: Arc<AtomicBool>,
        mailbox: Arc<BeaconSseMailbox>,
    ) -> std::io::Result<std::thread::JoinHandle<()>> {
        self.spawn_sse_listener_with_timeouts(
            stop,
            mailbox,
            DEFAULT_SSE_READ_TIMEOUT,
            DEFAULT_SSE_MAX_EVENT_IDLE,
        )
    }

    fn spawn_sse_listener_with_timeouts(
        &self,
        stop: Arc<AtomicBool>,
        mailbox: Arc<BeaconSseMailbox>,
        read_timeout: Duration,
        max_event_idle: Duration,
    ) -> std::io::Result<std::thread::JoinHandle<()>> {
        let urls = self.base_urls.clone();
        let preferred_url = Arc::clone(&self.preferred_url);
        std::thread::Builder::new()
            .name("ethlight-beacon-sse".into())
            .spawn(move || {
                let sse_agent: ureq::Agent = ureq::Agent::config_builder()
                    .http_status_as_error(false)
                    .timeout_connect(Some(
                        Duration::from_secs(10).min(read_timeout.max(Duration::from_millis(200))),
                    ))
                    .timeout_recv_response(Some(
                        Duration::from_secs(15).min(read_timeout.max(Duration::from_millis(200))),
                    ))
                    .timeout_per_read(Some(read_timeout))
                    .build()
                    .into();

                run_sse_loop(
                    &urls,
                    &preferred_url,
                    &stop,
                    &mailbox,
                    Duration::from_millis(250),
                    max_event_idle,
                    |sse_url, stream_fn| {
                        let mut res = sse_agent
                            .get(sse_url)
                            .header("Accept", "text/event-stream")
                            .header("Cache-Control", "no-store")
                            .call()
                            .ok()?;
                        let status = res.status().as_u16();
                        let is_sse = is_event_stream_content_type(
                            res.headers()
                                .get("content-type")
                                .and_then(|v| v.to_str().ok()),
                        );
                        if (200..300).contains(&status) && is_sse {
                            let mut reader = std::io::BufReader::new(res.body_mut().as_reader());
                            stream_fn(&mut reader);
                        }
                        Some((status, is_sse))
                    },
                );
            })
    }

    /// Scrub `self.base_urls` (which may embed path/query API keys) from any
    /// transport error string before logging or returning it.
    fn redact_error(&self, verb: &str, path: &str, err: impl fmt::Display) -> IngestError {
        let mut scrubbed = err.to_string();
        for u in &self.base_urls {
            if !u.is_empty() {
                scrubbed = scrubbed.replace(u, "<beacon>");
            }
        }
        IngestError::Beacon(format!("{verb} {path}: {scrubbed}"))
    }

    fn get_bytes(&self, path: &str) -> Result<Bytes, IngestError> {
        self.get_optional_bytes(path)?
            .ok_or_else(|| self.redact_error("GET", path, "http status: 404"))
    }

    /// Fast single-attempt GET (no retries or sleeps) for speculative head & HTTP miss resolvers.
    /// Starts at `preferred_url` so SSE-triggered envelope fetches hit the active SSE upstream first.
    fn get_optional_bytes_fast(
        &self,
        path: &str,
        try_all_urls: bool,
    ) -> Result<Option<Bytes>, IngestError> {
        let total = self.base_urls.len();
        if total == 0 {
            return Ok(None);
        }
        let count = if try_all_urls { total } else { 1 };
        let start = self.preferred_url.load(Ordering::Relaxed) % total;
        let mut last_err: Option<IngestError> = None;
        for offset in 0..count {
            let base = &self.base_urls[(start + offset) % total];
            let url = format!("{base}{path}");
            match self.fast_agent.get(&url).header("Accept", "application/json").call() {
                Ok(mut res) => {
                    let status = res.status().as_u16();
                    if (200..300).contains(&status) {
                        let vec = res
                            .body_mut()
                            .with_config()
                            .limit(MAX_BEACON_BODY_BYTES)
                            .read_to_vec()
                            .map_err(|e| self.redact_error("read", path, e))?;
                        return Ok(Some(Bytes::from(vec)));
                    }
                    if status == 404 && !try_all_urls {
                        return Ok(None);
                    }
                    if status != 404 {
                        last_err = Some(self.redact_error("GET", path, format!("http status: {status}")));
                    }
                }
                Err(e) => {
                    last_err = Some(self.redact_error("GET", path, e));
                }
            }
        }
        if let Some(e) = last_err {
            Err(e)
        } else {
            Ok(None)
        }
    }

    fn get_optional_bytes(&self, path: &str) -> Result<Option<Bytes>, IngestError> {
        const MAX_ATTEMPTS: u32 = 6;
        let fallback_on_404 = path.contains("/light_client/bootstrap/")
            || path.contains("/light_client/updates");
        for attempt in 0..MAX_ATTEMPTS {
            let mut last_status: Option<u16> = None;
            let mut last_err: Option<String> = None;
            let mut retry_after_secs: Option<u64> = None;
            let mut saw_transient_failure = false;

            for (idx, base) in self.base_urls.iter().enumerate() {
                let url = format!("{base}{path}");
                match self.agent.get(&url).header("Accept", "application/json").call() {
                    Ok(mut res) => {
                        let status = res.status().as_u16();
                        if (200..300).contains(&status) {
                            let vec = res
                                .body_mut()
                                .with_config()
                                .limit(MAX_BEACON_BODY_BYTES)
                                .read_to_vec()
                                .map_err(|e| self.redact_error("read", path, e))?;
                            return Ok(Some(Bytes::from(vec)));
                        }
                        if status == 404 {
                            if (fallback_on_404 || saw_transient_failure)
                                && idx + 1 < self.base_urls.len()
                            {
                                continue;
                            }
                            if !saw_transient_failure {
                                return Ok(None);
                            }
                            continue;
                        }
                        last_status = Some(status);
                        retry_after_secs = res
                            .headers()
                            .get("retry-after")
                            .and_then(|v| v.to_str().ok())
                            .and_then(|s| s.trim().parse::<u64>().ok())
                            .map(|s| s.min(10));
                        let retryable = status == 429 || (500..600).contains(&status);
                        if retryable {
                            saw_transient_failure = true;
                        } else if idx + 1 == self.base_urls.len() {
                            return Err(self.redact_error("GET", path, format!("http status: {status}")));
                        }
                    }
                    Err(e) => {
                        saw_transient_failure = true;
                        last_err = Some(e.to_string());
                    }
                }
            }

            if attempt + 1 < MAX_ATTEMPTS {
                let retryable = last_status
                    .is_none_or(|s| s == 429 || (500..600).contains(&s));
                if !retryable {
                    return Err(self.redact_error(
                        "GET",
                        path,
                        format!("http status: {}", last_status.unwrap_or(0)),
                    ));
                }
                let backoff_ms = retry_after_secs
                    .map(|s| s.saturating_mul(1000).max(250))
                    .unwrap_or_else(|| 250u64.saturating_mul(1u64 << attempt).min(8_000));
                std::thread::sleep(Duration::from_millis(backoff_ms));
                continue;
            }
            if let Some(s) = last_status {
                return Err(self.redact_error("GET", path, format!("http status: {s}")));
            }
            if let Some(e) = last_err {
                return Err(self.redact_error("GET", path, e));
            }
        }
        Err(self.redact_error("GET", path, "exhausted beacon retries"))
    }
}

impl BeaconSource for HttpBeaconSource {
    fn fetch_bootstrap(&self, checkpoint: B256) -> Result<Bytes, IngestError> {
        self.get_bytes(&format!("/eth/v1/beacon/light_client/bootstrap/{checkpoint:#x}"))
    }

    fn fetch_updates(&self, start_period: u64, count: u64) -> Result<Bytes, IngestError> {
        self.get_bytes(&format!(
            "/eth/v1/beacon/light_client/updates?start_period={start_period}&count={count}"
        ))
    }

    fn fetch_finality_update(&self) -> Result<Bytes, IngestError> {
        self.get_bytes("/eth/v1/beacon/light_client/finality_update")
    }

    fn fetch_optimistic_update(&self) -> Result<Bytes, IngestError> {
        self.get_bytes("/eth/v1/beacon/light_client/optimistic_update")
    }

    fn fetch_gloas_envelope(&self, block_root: B256) -> Result<Option<Bytes>, IngestError> {
        self.get_optional_bytes(&format!(
            "/eth/v1/beacon/execution_payload_envelopes/{block_root:#x}"
        ))
    }

    fn fetch_head_gloas_envelope(&self) -> Result<Option<Bytes>, IngestError> {
        self.get_optional_bytes_fast("/eth/v1/beacon/execution_payload_envelopes/head", false)
    }

    fn fetch_speculative_gloas_envelope(
        &self,
        block_root: B256,
    ) -> Result<Option<Bytes>, IngestError> {
        self.get_optional_bytes_fast(
            &format!("/eth/v1/beacon/execution_payload_envelopes/{block_root:#x}"),
            false,
        )
    }

    fn fetch_parent_beacon_root(&self, block_root: B256) -> Result<Option<B256>, IngestError> {
        let Some(bytes) =
            self.get_optional_bytes(&format!("/eth/v1/beacon/headers/{block_root:#x}"))?
        else {
            return Ok(None);
        };
        let v: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|e| IngestError::Beacon(format!("beacon header {block_root:#x} json: {e}")))?;
        let parent_str = v["data"]["header"]["message"]["parent_root"]
            .as_str()
            .ok_or_else(|| {
                IngestError::Beacon(format!(
                    "beacon header {block_root:#x}: missing data.header.message.parent_root"
                ))
            })?;
        let parent = parent_str.parse::<B256>().map_err(|e| {
            IngestError::Beacon(format!("beacon header {block_root:#x}: bad parent_root: {e}"))
        })?;
        Ok(Some(parent))
    }

    fn fetch_beacon_root_at_slot(&self, slot: u64) -> Result<Option<B256>, IngestError> {
        let Some(bytes) = self.get_optional_bytes(&format!("/eth/v1/beacon/headers/{slot}"))?
        else {
            return Ok(None);
        };
        let v: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|e| IngestError::Beacon(format!("beacon header slot {slot} json: {e}")))?;
        let root_str = v["data"]["root"].as_str().ok_or_else(|| {
            IngestError::Beacon(format!("beacon header slot {slot}: missing data.root"))
        })?;
        let root = root_str.parse::<B256>().map_err(|e| {
            IngestError::Beacon(format!("beacon header slot {slot}: bad root: {e}"))
        })?;
        Ok(Some(root))
    }
}

// ============================================================================
// 3. Light-Client Head Tracker Trait (Default: `ethlight_head::HeadState`)
// ============================================================================

/// Monotonic light-client head verifier consumed by [`Ingestor`].
///
/// Implemented directly by [`ethlight_head::HeadState`] for live production
/// verification, and mockable in offline multi-block unit tests.
pub trait HeadTracker {
    fn current_period(&self) -> u64;
    /// Highest sync-committee period currently verifiable (includes
    /// `next_sync_committee` if already installed while finality is still in
    /// `current_period()`).
    fn max_verifiable_period(&self) -> u64 {
        self.current_period()
    }
    fn beacon_slot(&self) -> u64;
    fn selected(&self) -> ExecutionRef;
    fn finalized(&self) -> ExecutionRef;

    fn apply_period_updates_json(
        &mut self,
        updates_json: &[u8],
        target_period: u64,
        now_unix: Option<u64>,
    ) -> Result<(), String>;

    fn apply_finality_update(
        &mut self,
        finality_json: &[u8],
        now_unix: Option<u64>,
    ) -> Result<HeadFinalityAdvance, String>;

    fn apply_optimistic_update(
        &mut self,
        optimistic_json: &[u8],
        now_unix: Option<u64>,
    ) -> Result<HeadOptimisticAdvance, String>;
}

impl HeadTracker for HeadState {
    fn current_period(&self) -> u64 {
        HeadState::current_period(self)
    }

    fn max_verifiable_period(&self) -> u64 {
        HeadState::max_verifiable_period(self)
    }

    fn beacon_slot(&self) -> u64 {
        self.beacon_slot
    }

    fn selected(&self) -> ExecutionRef {
        self.selected
    }

    fn finalized(&self) -> ExecutionRef {
        self.finalized
    }

    fn apply_period_updates_json(
        &mut self,
        updates_json: &[u8],
        target_period: u64,
        now_unix: Option<u64>,
    ) -> Result<(), String> {
        HeadState::apply_period_updates_json(self, updates_json, target_period, now_unix)
    }

    fn apply_finality_update(
        &mut self,
        finality_json: &[u8],
        now_unix: Option<u64>,
    ) -> Result<HeadFinalityAdvance, String> {
        HeadState::apply_finality_update(self, finality_json, now_unix)
    }

    fn apply_optimistic_update(
        &mut self,
        optimistic_json: &[u8],
        now_unix: Option<u64>,
    ) -> Result<HeadOptimisticAdvance, String> {
        HeadState::apply_optimistic_update(self, optimistic_json, now_unix)
    }
}

// ============================================================================
// 4. Parallel BAL Prefetch (`prefetch_bal_subtrees`)
// ============================================================================

/// Collect all unique finalized bottom-subtree keys needed by `bal`, resolve
/// their immutable [`PackPtr`]s strictly from `view.finalized`, filter out
/// absent keys and keys already warm in Tier 1 NVMe, and concurrently fetch all
/// cold keys from Tier 2 S3 into Tier 1 NVMe before `apply_bal` runs.
///
/// Worker concurrency is capped at `max_in_flight.max(1)` (typically
/// `config.s3.max_in_flight`).
pub fn prefetch_bal_subtrees<S: ObjectStore>(
    bal: &[AccountChanges],
    view: &Arc<ReadView>,
    backend: &TieredBackend<S>,
    max_in_flight: usize,
) -> Result<PrefetchReport, IngestError> {
    let coalesced = coalesce_bal(bal)?;
    if coalesced.is_empty() {
        return Ok(PrefetchReport::default());
    }

    backend.set_current_block(view.tip_number);
    let snap = &view.finalized;

    let mut unique_keys: HashSet<SubtreeKey> = HashSet::with_capacity(coalesced.len() * 2);
    for ca in &coalesced {
        unique_keys.insert(SubtreeKey::account_for_owner(&ca.owner));

        // Only prefetch storage subtrees for contracts that already have finalized
        // metadata in `view.finalized` (brand-new contracts have no S3 subtrees).
        if !ca.storage.is_empty() {
            let meta = snap.contract_meta(&ca.owner).or_else(|| {
                if !snap.authoritative_ptrs {
                    backend.contract_meta(&ca.owner)
                } else {
                    None
                }
            });
            if let Some(meta) = meta {
                for &(_, hashed_slot, _) in &ca.storage {
                    unique_keys.insert(SubtreeKey::storage_for(ca.owner, meta.depth, &hashed_slot));
                }
            }
        }
    }

    let total_keys = unique_keys.len();
    let mut warm_keys = 0usize;
    let mut absent_keys = 0usize;
    let mut cold_keys: Vec<(SubtreeKey, PackPtr)> = Vec::new();

    for key in unique_keys {
        let ptr = if snap.authoritative_ptrs {
            snap.subtree_ptr(&key)
        } else {
            backend.packs().subtree_ptr(&key)
        };
        if ptr.is_empty() {
            absent_keys += 1;
            continue;
        }
        match backend.nvme().get_by_ptr(&key, ptr) {
            Ok(Some(_)) => {
                warm_keys += 1;
            }
            Ok(None) => {
                cold_keys.push((key, ptr));
            }
            Err(_) => {
                backend.nvme().remove_ptr(&key, ptr);
                cold_keys.push((key, ptr));
            }
        }
    }

    if cold_keys.is_empty() {
        return Ok(PrefetchReport { total_keys, warm_keys, fetched_keys: 0, absent_keys });
    }

    let workers = max_in_flight.max(1).min(cold_keys.len());
    let next_idx = AtomicUsize::new(0);
    let fetched = AtomicUsize::new(0);
    let absent_extra = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let first_err: Mutex<Option<IngestError>> = Mutex::new(None);
    let block_num = view.tip_number;

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                while !abort.load(Ordering::Relaxed) {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    let Some(&(key, ptr)) = cold_keys.get(idx) else {
                        break;
                    };
                    match backend.packs().get_range_by_ptr(ptr) {
                        Ok(blob) => {
                            if let SubtreeKey::Storage { owner, .. } = key {
                                let approx_bytes = snap
                                    .contract_meta(&owner)
                                    .map_or(blob.len() as u64, |m| m.approx_zstd_bytes);
                                backend.nvme().record_storage_miss(owner, approx_bytes, block_num);
                            }
                            let _ = backend.nvme().put_by_ptr(&key, ptr, &blob);
                            fetched.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(StoreError::NotFound(_)) => {
                            absent_extra.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            let mut guard = first_err.lock();
                            if guard.is_none() {
                                *guard = Some(IngestError::Store(e));
                            }
                            abort.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = first_err.into_inner() {
        return Err(err);
    }

    Ok(PrefetchReport {
        total_keys,
        warm_keys,
        fetched_keys: fetched.load(Ordering::Relaxed),
        absent_keys: absent_keys + absent_extra.load(Ordering::Relaxed),
    })
}

// ============================================================================
// 5. Finalized Epoch Materializer (reads directly from `NodeState` BlockLayers)
// ============================================================================

/// Output of materializing finalized `BlockLayer`s (`F+1..=F+k`) into an S3
/// [`EpochBatch`] + overwritten finalized nodes for 256-block RAM retention.
#[derive(Debug)]
pub struct MaterializedEpoch {
    pub target_number: u64,
    pub target_hash: B256,
    pub target_state_root: B256,
    pub block_count: usize,
    pub batch: EpochBatch,
    pub overwritten_finalized_nodes: Vec<(B256, Bytes)>,
}

/// glibc keeps freed heap pages, so without this RSS stays at each flush's high-water mark.
fn release_freed_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: `malloc_trim` takes no pointers and is safe to call at any time.
        unsafe { malloc_trim(0) };
    }
}

/// glibc's view of the heap, in bytes: `(in use, free but still held, in separate mappings)`.
/// With RSS it tells live data from memory the allocator is only holding on to.
/// It covers the main arena only; zeros on other platforms.
fn heap_stats() -> (usize, usize, usize) {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        #[repr(C)]
        struct MallInfo2 {
            arena: usize,
            ordblks: usize,
            smblks: usize,
            hblks: usize,
            hblkhd: usize,
            usmblks: usize,
            fsmblks: usize,
            uordblks: usize,
            fordblks: usize,
            keepcost: usize,
        }
        unsafe extern "C" {
            fn mallinfo2() -> MallInfo2;
        }
        // SAFETY: `mallinfo2` takes no arguments and returns a plain struct by value.
        let info = unsafe { mallinfo2() };
        (info.uordblks, info.fordblks, info.hblkhd)
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    (0, 0, 0)
}

/// The system allocator, counting live allocations by size so a memory report can say which
/// sizes hold the heap. Class `k` holds sizes below `2^k` bytes. The binary installs it.
pub struct SizeCountingAlloc;

static LIVE_BYTES: [AtomicUsize; 40] = [const { AtomicUsize::new(0) }; 40];
static LIVE_COUNT: [AtomicUsize; 40] = [const { AtomicUsize::new(0) }; 40];

fn size_class(size: usize) -> usize {
    ((usize::BITS - size.leading_zeros()) as usize).min(LIVE_BYTES.len() - 1)
}

fn count_alloc(size: usize) {
    LIVE_BYTES[size_class(size)].fetch_add(size, Ordering::Relaxed);
    LIVE_COUNT[size_class(size)].fetch_add(1, Ordering::Relaxed);
}

fn count_free(size: usize) {
    LIVE_BYTES[size_class(size)].fetch_sub(size, Ordering::Relaxed);
    LIVE_COUNT[size_class(size)].fetch_sub(1, Ordering::Relaxed);
}

// SAFETY: every call is passed straight to `System`; the counters never touch the memory.
unsafe impl std::alloc::GlobalAlloc for SizeCountingAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let p = unsafe { std::alloc::System.alloc(layout) };
        if !p.is_null() {
            count_alloc(layout.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        let p = unsafe { std::alloc::System.alloc_zeroed(layout) };
        if !p.is_null() {
            count_alloc(layout.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: std::alloc::Layout) {
        count_free(layout.size());
        unsafe { std::alloc::System.dealloc(p, layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        let q = unsafe { std::alloc::System.realloc(p, layout, new_size) };
        if !q.is_null() {
            count_free(layout.size());
            count_alloc(new_size);
        }
        q
    }
}

/// Live heap by allocation size, largest share first: `<size limit>:<MiB>x<allocations>`,
/// leaving out sizes that hold under 8 MiB. Empty unless [`SizeCountingAlloc`] is installed.
fn heap_by_size() -> String {
    let mut classes: Vec<(usize, usize, usize)> = (0..LIVE_BYTES.len())
        .map(|k| (LIVE_BYTES[k].load(Ordering::Relaxed), k, LIVE_COUNT[k].load(Ordering::Relaxed)))
        .filter(|&(bytes, ..)| bytes as isize >= 8 << 20)
        .collect();
    classes.sort_unstable_by_key(|&c| std::cmp::Reverse(c));
    let label = |k: usize| match k {
        0..=9 => format!("{}B", 1usize << k),
        10..=19 => format!("{}K", 1usize << (k - 10)),
        _ => format!("{}M", 1usize << (k - 20)),
    };
    let parts: Vec<String> =
        classes.iter().map(|&(bytes, k, n)| format!("{}:{}x{n}", label(k), bytes >> 20)).collect();
    parts.join(" ")
}

/// Coalesced per-trie path delta across blocks `F+1..=F+k`.
#[derive(Default)]
struct FoldedTrieDelta {
    /// Live nodes written during `F+1..=F+k` that survive at `F+k`, keyed by path.
    net_written: HashMap<Nibbles, (B256, Bytes)>,
    /// Pre-epoch finalized nodes (from `F`) that were deleted or overwritten,
    /// keyed by path -> original finalized hash in `F`.
    orig_deleted: HashMap<Nibbles, B256>,
    /// Latest trie root after the final block touching this trie.
    final_root: B256,
}

impl FoldedTrieDelta {
    fn apply_block_delta(&mut self, delta: &TrieDelta) {
        self.final_root = delta.new_root;
        for &(path, old_hash) in &delta.deleted {
            let removed_intermediate = self
                .net_written
                .get(&path)
                .is_some_and(|(cur_hash, _)| *cur_hash == old_hash);
            if removed_intermediate {
                self.net_written.remove(&path);
            } else {
                self.orig_deleted.entry(path).or_insert(old_hash);
                self.net_written.remove(&path);
            }
        }
        for (path, new_hash, rlp) in &delta.written {
            self.net_written.insert(*path, (*new_hash, rlp.clone()));
        }
    }

    fn is_noop(&self) -> bool {
        self.net_written.is_empty() && self.orig_deleted.is_empty()
    }
}

/// Pure epoch materializer over finalized `BlockLayer`s `(F+1..=F+k)` read
/// directly from [`NodeState::unfinalized_chain_up_to`].
pub fn materialize_epoch_layers<S: ObjectStore>(
    layers: &[Arc<BlockLayer>],
    view: &ReadView,
    backend: &TieredBackend<S>,
    config: &OriginConfig,
) -> Result<MaterializedEpoch, IngestError> {
    let last = layers
        .last()
        .ok_or_else(|| IngestError::ParentLinkage("cannot materialize empty epoch".into()))?;

    let mut batch = EpochBatch {
        finalized_number: last.number,
        finalized_hash: last.hash,
        finalized_state_root: last.state_root,
        ..Default::default()
    };
    let mut overwritten_map: HashMap<B256, Bytes> = HashMap::new();

    // 1. Fold account trie deltas & per-contract storage trie deltas by (owner_opt, path),
    //    and collect write-once immutables (headers, BALs, bytecodes).
    let mut acct_folded = FoldedTrieDelta {
        final_root: view.finalized_state_root,
        ..Default::default()
    };
    let mut storage_folded: HashMap<B256, FoldedTrieDelta> = HashMap::new();

    for layer in layers {
        let transition = layer.transition.as_deref().ok_or_else(|| {
            IngestError::ParentLinkage(format!(
                "missing BlockTransition on unfinalized layer {} ({:#x})",
                layer.number, layer.hash
            ))
        })?;

        if !layer.raw_header.is_empty() {
            batch.immutables.push((ImmutableKind::Header, layer.hash, layer.raw_header.clone()));
        }
        if !layer.raw_bal.is_empty() {
            batch.immutables.push((ImmutableKind::Bal, layer.bal_hash, layer.raw_bal.clone()));
        }
        for (&code_hash, code) in &transition.new_bytecodes {
            if !code.is_empty() {
                batch.immutables.push((ImmutableKind::Bytecode, code_hash, code.clone()));
            }
        }

        acct_folded.apply_block_delta(&transition.account_delta);
        for (&owner, delta) in &transition.storage_deltas {
            storage_folded.entry(owner).or_default().apply_block_delta(delta);
        }
    }

    let snap = view.finalized.as_ref();

    // 2. Materialize account trie (fixed PackDepth::D6). The upper trie stays on disk: only
    //    this epoch's changed nodes are held in memory.
    if !acct_folded.is_noop() {
        let old_upper_account = AccountUpper::new(snap);
        let mut new_upper_account = AccountUpper::new(snap);
        let acct_upper_ops = apply_upper_delta(
            &acct_folded,
            PackDepth::D6,
            &mut new_upper_account,
            &mut overwritten_map,
        )?;
        batch.upper_account_updates.extend(acct_upper_ops);

        let _ = materialize_bottom_subtrees(
            None,
            PackDepth::D6,
            &acct_folded,
            &old_upper_account,
            &new_upper_account,
            snap,
            backend,
            config.packs.zstd_level,
            &mut batch.subtrees,
            &mut batch.deleted_subtrees,
            &mut overwritten_map,
        )?;
    }

    // 3. Materialize each touched contract's storage trie independently using
    //    O(1) owner-keyed `snap.upper_storage.get(&owner)`.
    let mut touched_owners: Vec<B256> = storage_folded.keys().copied().collect();
    touched_owners.sort();

    for owner in touched_owners {
        let folded = &storage_folded[&owner];
        if folded.is_noop() {
            continue;
        }
        materialize_contract_storage(
            owner,
            folded,
            snap,
            backend,
            config.packs.zstd_level,
            config.packs.max_resplit_zstd_mib.saturating_mul(1024 * 1024),
            &mut batch,
            &mut overwritten_map,
        )?;
    }

    let overwritten_finalized_nodes: Vec<(B256, Bytes)> = overwritten_map.into_iter().collect();

    Ok(MaterializedEpoch {
        target_number: last.number,
        target_hash: last.hash,
        target_state_root: last.state_root,
        block_count: layers.len(),
        batch,
        overwritten_finalized_nodes,
    })
}

/// One upper trie as an epoch sees it: the disk-backed account trie ([`AccountUpper`]) or
/// one contract's storage upper trie loaded into a `HashMap`.
trait UpperTrieMap {
    fn get_upper(&self, path: &Nibbles) -> Result<Option<Bytes>, StoreError>;
    /// Set (`Some`) or delete (`None`) a node.
    fn set_upper(&mut self, path: Nibbles, val: Option<Bytes>);
    fn is_upper_empty(&self) -> Result<bool, StoreError>;

    fn find_subtree_root(
        &self,
        depth: PackDepth,
        prefix: u32,
        expected_hash: Option<B256>,
    ) -> Result<Option<(Nibbles, B256)>, StoreError> {
        let depth_nibbles = depth.nibbles();
        if depth_nibbles == 0 {
            return Ok(None);
        }
        let prefix_nib = prefix_to_nibbles(prefix, depth_nibbles);
        for len in 0..depth_nibbles {
            let anc = prefix_nib.slice(..len);
            let Some(rlp) = self.get_upper(&anc)? else { continue };
            let Ok(kids) = ethlight_tile::children(&anc, &rlp) else { continue };
            for (child_path, child_hash) in kids {
                if nibbles_prefix_u32(&child_path, depth_nibbles) == Some(prefix)
                    && (expected_hash.is_none() || expected_hash == Some(child_hash))
                {
                    return Ok(Some((child_path, child_hash)));
                }
            }
        }
        Ok(None)
    }
}

impl UpperTrieMap for HashMap<Nibbles, Bytes> {
    fn get_upper(&self, path: &Nibbles) -> Result<Option<Bytes>, StoreError> {
        Ok(self.get(path).cloned())
    }
    fn set_upper(&mut self, path: Nibbles, val: Option<Bytes>) {
        match val {
            Some(val) => self.insert(path, val),
            None => self.remove(&path),
        };
    }
    fn is_upper_empty(&self) -> Result<bool, StoreError> {
        Ok(self.is_empty())
    }
}

/// The upper account trie: the finalized snapshot (disk table + overlay) under this epoch's
/// changes (`None` = deleted).
struct AccountUpper<'a> {
    snap: &'a FinalizedSnapshot,
    changes: HashMap<Nibbles, Option<Bytes>>,
    /// Nodes already read from the snapshot: every touched bucket walks the same ancestors.
    read: std::cell::RefCell<HashMap<Nibbles, Option<Bytes>>>,
}

impl<'a> AccountUpper<'a> {
    fn new(snap: &'a FinalizedSnapshot) -> Self {
        Self { snap, changes: HashMap::new(), read: Default::default() }
    }
}

impl UpperTrieMap for AccountUpper<'_> {
    fn get_upper(&self, path: &Nibbles) -> Result<Option<Bytes>, StoreError> {
        if let Some(change) = self.changes.get(path) {
            return Ok(change.clone());
        }
        if let Some(node) = self.read.borrow().get(path) {
            return Ok(node.clone());
        }
        let node = self.snap.upper_account_node(path)?;
        self.read.borrow_mut().insert(*path, node.clone());
        Ok(node)
    }
    fn set_upper(&mut self, path: Nibbles, val: Option<Bytes>) {
        self.changes.insert(path, val);
    }
    fn is_upper_empty(&self) -> Result<bool, StoreError> {
        // A non-empty trie always has its root.
        Ok(self.get_upper(&Nibbles::default())?.is_none())
    }
}

/// Apply upper-trie (`path.len() < depth`) changes from `folded` onto any
/// [`UpperTrieMap`].
fn apply_upper_delta<M: UpperTrieMap>(
    folded: &FoldedTrieDelta,
    depth: PackDepth,
    upper_map: &mut M,
    overwritten_map: &mut HashMap<B256, Bytes>,
) -> Result<Vec<(Nibbles, Option<Bytes>)>, StoreError> {
    let depth_nibbles = depth.nibbles();
    if depth_nibbles == 0 {
        return Ok(Vec::new());
    }

    let mut touched_paths: HashSet<Nibbles> = HashSet::new();
    for path in folded.net_written.keys() {
        if path.len() < depth_nibbles {
            touched_paths.insert(*path);
        }
    }
    for path in folded.orig_deleted.keys() {
        if path.len() < depth_nibbles {
            touched_paths.insert(*path);
        }
    }

    let mut sorted: Vec<Nibbles> = touched_paths.into_iter().collect();
    sorted.sort();

    let mut ops = Vec::with_capacity(sorted.len());
    for path in sorted {
        let new = folded.net_written.get(&path).map(|(_, rlp)| rlp.clone());
        let old = upper_map.get_upper(&path)?;
        if old == new {
            continue;
        }
        upper_map.set_upper(path, new.clone());
        if let Some(old_rlp) = old {
            overwritten_map.insert(keccak256(&old_rlp), old_rlp);
        }
        ops.push((path, new));
    }
    Ok(ops)
}

fn fetch_subtree_from_snap<S: ObjectStore>(
    snap: &FinalizedSnapshot,
    backend: &TieredBackend<S>,
    key: &SubtreeKey,
) -> Result<Option<Vec<u8>>, IngestError> {
    let ptr_opt = if snap.authoritative_ptrs {
        let ptr = snap.subtree_ptr(key);
        if ptr.is_empty() {
            return Ok(None);
        }
        Some(ptr)
    } else {
        None
    };
    Ok(backend.get_subtree_zstd(key, ptr_opt)?)
}

/// Materialize all touched bottom subtrees (`path.len() >= depth`) for either
/// the account trie (`owner = None`) or one contract's storage trie (`owner = Some`).
///
/// Returns `(delta_leaves, delta_zstd_bytes, max_written_blob_len, last_new_leaf_count)`.
#[allow(clippy::too_many_arguments)]
fn materialize_bottom_subtrees<S: ObjectStore, M: UpperTrieMap>(
    owner: Option<B256>,
    depth: PackDepth,
    folded: &FoldedTrieDelta,
    old_upper: &M,
    new_upper: &M,
    snap: &FinalizedSnapshot,
    backend: &TieredBackend<S>,
    zstd_level: i32,
    out_subtrees: &mut Vec<(SubtreeKey, Vec<u8>)>,
    out_deleted: &mut Vec<SubtreeKey>,
    overwritten_map: &mut HashMap<B256, Bytes>,
) -> Result<(i64, i64, usize, u64), IngestError> {
    let depth_nibbles = depth.nibbles();

    let mut buckets: HashMap<u32, (Vec<(Nibbles, B256, Bytes)>, Vec<Nibbles>)> = HashMap::new();
    for (&path, (h, rlp)) in &folded.net_written {
        if let Some(prefix) = nibbles_prefix_u32(&path, depth_nibbles) {
            buckets.entry(prefix).or_default().0.push((path, *h, rlp.clone()));
        }
    }
    for &path in folded.orig_deleted.keys() {
        if !folded.net_written.contains_key(&path) {
            if let Some(prefix) = nibbles_prefix_u32(&path, depth_nibbles) {
                buckets.entry(prefix).or_default().1.push(path);
            }
        }
    }

    let mut prefixes: Vec<u32> = buckets.keys().copied().collect();
    prefixes.sort_unstable();

    let mut leaf_delta: i64 = 0;
    let mut zstd_delta: i64 = 0;
    let mut max_blob_len: usize = 0;
    let mut last_new_leaves: u64 = 0;

    for prefix in prefixes {
        let (written, deleted_paths) = buckets.remove(&prefix).unwrap();
        let key = match owner {
            None => SubtreeKey::Account(prefix),
            Some(owner_hash) => SubtreeKey::Storage { owner: owner_hash, depth, prefix },
        };

        // 1. Load existing finalized SubtreeBlob via `snap` (if any) and index by path.
        let existing_zstd = fetch_subtree_from_snap(snap, backend, &key)?;
        let mut live_by_path: HashMap<Nibbles, (B256, Bytes)> = HashMap::new();
        let mut old_nodes: Vec<(B256, Bytes)> = Vec::new();
        let mut old_leaf_count: i64 = 0;
        let mut old_zstd_len: i64 = 0;

        if let Some(compressed) = existing_zstd {
            old_zstd_len = compressed.len() as i64;
            let old_blob = SubtreeBlob::decode_zstd(&compressed).map_err(|e| {
                IngestError::Store(StoreError::Backend(format!(
                    "decode existing finalized subtree {key:?}: {e}"
                )))
            })?;
            old_leaf_count = count_leaves_in_blob(&old_blob) as i64;

            let mut old_by_hash: HashMap<B256, Bytes> = HashMap::with_capacity(old_blob.nodes.len());
            for node in &old_blob.nodes {
                let h = keccak256(node);
                old_nodes.push((h, node.clone()));
                old_by_hash.insert(h, node.clone());
            }

            let old_root_path = old_upper
                .find_subtree_root(depth, prefix, Some(old_blob.root_hash))?
                .map(|(p, _)| p)
                .unwrap_or_else(|| prefix_to_nibbles(prefix, depth_nibbles));

            index_subtree_by_path(
                old_root_path,
                old_blob.root_hash,
                &old_by_hash,
                &mut live_by_path,
            )
            .map_err(|e| IngestError::Trie(TrieError::Decode(e)))?;
        }

        // 2. Apply coalesced epoch delta by exact path.
        for del_path in deleted_paths {
            live_by_path.remove(&del_path);
        }
        for (wr_path, h, rlp) in written {
            live_by_path.insert(wr_path, (h, rlp));
        }

        // 3. Determine exact new subtree root (path, hash) via new_upper (or D0 root).
        let new_root = if depth_nibbles == 0 {
            if folded.final_root == EMPTY_ROOT_HASH {
                None
            } else {
                Some((Nibbles::default(), folded.final_root))
            }
        } else {
            match new_upper.find_subtree_root(depth, prefix, None)? {
                Some(found) => Some(found),
                None => {
                    if live_by_path.is_empty() || !new_upper.is_upper_empty()? {
                        None
                    } else {
                        live_by_path
                            .iter()
                            .min_by_key(|(p, _)| (p.len(), **p))
                            .map(|(p, (h, _))| (*p, *h))
                    }
                }
            }
        };

        match new_root {
            None => {
                if old_zstd_len > 0 {
                    out_deleted.push(key);
                }
                for (h, rlp) in old_nodes {
                    overwritten_map.insert(h, rlp);
                }
                leaf_delta -= old_leaf_count;
                zstd_delta -= old_zstd_len;
            }
            Some((root_path, root_hash)) => {
                let new_nodes = collect_canonical_bfs(&live_by_path, root_path, root_hash)
                    .map_err(|e| IngestError::Trie(TrieError::Decode(e)))?;
                let new_hashes: HashSet<B256> = new_nodes.iter().map(|n| keccak256(n)).collect();
                for (h, rlp) in old_nodes {
                    if !new_hashes.contains(&h) {
                        overwritten_map.insert(h, rlp);
                    }
                }

                let blob = SubtreeBlob::new(root_hash, new_nodes);
                let new_leaf_count = count_leaves_in_blob(&blob) as i64;
                last_new_leaves = new_leaf_count.max(0) as u64;
                let encoded = blob.encode_zstd(zstd_level).map_err(|e| {
                    IngestError::Store(StoreError::Backend(format!(
                        "encode subtree {key:?}: {e}"
                    )))
                })?;
                let new_zstd_len = encoded.len() as i64;
                max_blob_len = max_blob_len.max(encoded.len());
                out_subtrees.push((key, encoded));
                leaf_delta += new_leaf_count - old_leaf_count;
                zstd_delta += new_zstd_len - old_zstd_len;
            }
        }
    }

    Ok((leaf_delta, zstd_delta, max_blob_len, last_new_leaves))
}

/// Generic contract storage resplit for ANY `old_depth < new_depth` across
/// `D0..=D5`: loads all live old-depth subtrees from `snap`, tombstones all
/// old-depth keys, retains every superseded node in `overwritten_map`, applies
/// `folded`, and emits new upper-trie nodes + new-depth bottom subtrees +
/// updated `ContractMeta`.
#[allow(clippy::too_many_arguments)]
fn resplit_contract_storage<S: ObjectStore>(
    owner: B256,
    old_depth: PackDepth,
    new_depth: PackDepth,
    folded: &FoldedTrieDelta,
    old_owner_upper: &HashMap<Nibbles, Bytes>,
    snap: &FinalizedSnapshot,
    backend: &TieredBackend<S>,
    zstd_level: i32,
    batch: &mut EpochBatch,
    overwritten_map: &mut HashMap<B256, Bytes>,
) -> Result<(), IngestError> {
    debug_assert!(old_depth < new_depth);
    let old_depth_nibbles = old_depth.nibbles();

    // 1. Reconstruct the full live trie at `F` from `old_owner_upper` + all
    //    existing `old_depth` subtrees in `snap`, tombstoning old keys and
    //    retaining all old nodes for 256-block safety.
    let mut full_live_by_path: HashMap<Nibbles, (B256, Bytes)> =
        HashMap::with_capacity(old_owner_upper.len() * 2 + folded.net_written.len());
    for (&path, rlp) in old_owner_upper {
        full_live_by_path.insert(path, (keccak256(rlp), rlp.clone()));
    }

    // `old_depth` is at most D4 (65,536 buckets) since MAX_STORAGE_PACK_DEPTH == D5,
    // so probing `0..old_depth.max_buckets()` is strictly O(old_buckets) and never
    // scans other contracts' entries.
    let mut old_bottom_nodes: Vec<(B256, Bytes)> = Vec::new();
    for prefix in 0..old_depth.max_buckets() {
        let old_key = SubtreeKey::Storage { owner, depth: old_depth, prefix };
        let Some(compressed) = fetch_subtree_from_snap(snap, backend, &old_key)? else {
            continue;
        };
        let old_blob = SubtreeBlob::decode_zstd(&compressed).map_err(|e| {
            IngestError::Store(StoreError::Backend(format!(
                "resplit decode {old_key:?}: {e}"
            )))
        })?;

        let mut old_by_hash: HashMap<B256, Bytes> = HashMap::with_capacity(old_blob.nodes.len());
        for node in &old_blob.nodes {
            let h = keccak256(node);
            old_bottom_nodes.push((h, node.clone()));
            old_by_hash.insert(h, node.clone());
        }

        let old_root_path = if old_depth_nibbles == 0 {
            Nibbles::default()
        } else {
            find_subtree_root_in_upper(old_owner_upper, old_depth, prefix, Some(old_blob.root_hash))
                .map(|(p, _)| p)
                .unwrap_or_else(|| prefix_to_nibbles(prefix, old_depth_nibbles))
        };

        index_subtree_by_path(
            old_root_path,
            old_blob.root_hash,
            &old_by_hash,
            &mut full_live_by_path,
        )
        .map_err(|e| IngestError::Trie(TrieError::Decode(e)))?;

        batch.deleted_subtrees.push(old_key);
    }

    // 2. Apply coalesced epoch delta onto the full contract trie.
    for &del_path in folded.orig_deleted.keys() {
        if !folded.net_written.contains_key(&del_path) {
            full_live_by_path.remove(&del_path);
        }
    }
    for (&wr_path, (h, rlp)) in &folded.net_written {
        full_live_by_path.insert(wr_path, (*h, rlp.clone()));
    }

    // 3. Walk strictly reachable live nodes from `(Nibbles::default(), folded.final_root)`,
    //    verifying every node hash and counting exact leaves.
    let mut reachable_by_path: HashMap<Nibbles, (B256, Bytes)> =
        HashMap::with_capacity(full_live_by_path.len());
    let mut leaf_count: u64 = 0;
    let mut queue: VecDeque<(Nibbles, B256)> = VecDeque::new();
    queue.push_back((Nibbles::default(), folded.final_root));
    while let Some((path, expected_hash)) = queue.pop_front() {
        if reachable_by_path.contains_key(&path) {
            continue;
        }
        let (stored_hash, rlp) = full_live_by_path.get(&path).ok_or_else(|| {
            IngestError::Trie(TrieError::MissingNode(path, expected_hash))
        })?;
        if *stored_hash != expected_hash || keccak256(rlp) != expected_hash {
            return Err(IngestError::Trie(TrieError::CorruptNode {
                path,
                expected: expected_hash,
                actual: keccak256(rlp),
            }));
        }
        leaf_count += count_leaves_in_rlp(rlp);
        let kids = ethlight_tile::children(&path, rlp)
            .map_err(|e| IngestError::Trie(TrieError::Decode(format!("resplit bfs rlp: {e}"))))?;
        reachable_by_path.insert(path, (expected_hash, rlp.clone()));
        for kid in kids {
            queue.push_back(kid);
        }
    }

    let reachable_hashes: HashSet<B256> =
        reachable_by_path.values().map(|(h, _)| *h).collect();
    for (h, rlp) in old_bottom_nodes {
        if !reachable_hashes.contains(&h) {
            overwritten_map.insert(h, rlp);
        }
    }

    // Allow jumping straight to the optimal depth if the contract grew across multiple bands.
    let target_depth = choose_storage_pack_depth(leaf_count).max(new_depth);
    let target_nibbles = target_depth.nibbles();

    // 4. Emit upper-trie updates (`path.len() < target_nibbles`) by diffing against `old_owner_upper`.
    let mut new_owner_upper: HashMap<Nibbles, Bytes> = HashMap::new();
    let mut bottom_prefixes: HashSet<u32> = HashSet::new();
    for (&path, (_, rlp)) in &reachable_by_path {
        if path.len() < target_nibbles {
            new_owner_upper.insert(path, rlp.clone());
        } else if let Some(prefix) = nibbles_prefix_u32(&path, target_nibbles) {
            bottom_prefixes.insert(prefix);
        }
    }

    let mut upper_keys: Vec<Nibbles> = old_owner_upper
        .keys()
        .chain(new_owner_upper.keys())
        .copied()
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    upper_keys.sort();

    for path in upper_keys {
        match (old_owner_upper.get(&path), new_owner_upper.get(&path)) {
            (Some(old_rlp), Some(new_rlp)) if old_rlp == new_rlp => {}
            (Some(old_rlp), Some(new_rlp)) => {
                overwritten_map.insert(keccak256(old_rlp), old_rlp.clone());
                batch.upper_storage_updates.push(((owner, path), Some(new_rlp.clone())));
            }
            (None, Some(new_rlp)) => {
                batch.upper_storage_updates.push(((owner, path), Some(new_rlp.clone())));
            }
            (Some(old_rlp), None) => {
                overwritten_map.insert(keccak256(old_rlp), old_rlp.clone());
                batch.upper_storage_updates.push(((owner, path), None));
            }
            (None, None) => {}
        }
    }

    // 5. Emit all new-depth bottom `SubtreeBlob`s in ascending prefix order.
    let mut sorted_prefixes: Vec<u32> = bottom_prefixes.into_iter().collect();
    sorted_prefixes.sort_unstable();

    let mut total_zstd_bytes: u64 = 0;
    for prefix in sorted_prefixes {
        let (root_path, root_hash) =
            find_subtree_root_in_upper(&new_owner_upper, target_depth, prefix, None)
                .ok_or_else(|| {
                    IngestError::Trie(TrieError::Decode(format!(
                        "resplit missing upper root for owner {owner:#x} depth {target_depth:?} prefix {prefix}"
                    )))
                })?;
        let nodes = collect_canonical_bfs(&reachable_by_path, root_path, root_hash)
            .map_err(|e| IngestError::Trie(TrieError::Decode(e)))?;
        let blob = SubtreeBlob::new(root_hash, nodes);
        let encoded = blob.encode_zstd(zstd_level).map_err(|e| {
            IngestError::Store(StoreError::Backend(format!(
                "resplit encode owner {owner:#x} {target_depth:?}/{prefix}: {e}"
            )))
        })?;
        total_zstd_bytes = total_zstd_bytes.saturating_add(encoded.len() as u64);
        batch.subtrees.push((
            SubtreeKey::Storage { owner, depth: target_depth, prefix },
            encoded,
        ));
    }

    batch.contract_meta_updates.push((
        owner,
        Some(ContractMeta::new(target_depth, leaf_count, total_zstd_bytes)),
    ));
    Ok(())
}

/// Materialize one contract's finalized storage trie updates using owner-keyed
/// `snap.upper_storage.get(&owner)`, handling brand-new contracts, emptied
/// contracts, and generic `old_depth -> new_depth` resplits (`D0..=D5`).
#[allow(clippy::too_many_arguments)]
fn materialize_contract_storage<S: ObjectStore>(
    owner: B256,
    folded: &FoldedTrieDelta,
    snap: &FinalizedSnapshot,
    backend: &TieredBackend<S>,
    zstd_level: i32,
    max_resplit_zstd_bytes: u64,
    batch: &mut EpochBatch,
    overwritten_map: &mut HashMap<B256, Bytes>,
) -> Result<(), IngestError> {
    let existing_meta = snap.contract_meta(&owner).or_else(|| {
        if !snap.authoritative_ptrs {
            backend.contract_meta(&owner)
        } else {
            None
        }
    });

    // This contract's whole upper storage trie: one short range read of the disk table.
    let old_owner_upper = snap.upper_storage_of(&owner)?;

    // Case A: Brand-new contract (not previously in finalized storage).
    let Some(mut meta) = existing_meta else {
        if folded.final_root == EMPTY_ROOT_HASH || folded.net_written.is_empty() {
            return Ok(());
        }
        let full_nodes =
            collect_canonical_bfs(&folded.net_written, Nibbles::default(), folded.final_root)
                .map_err(|e| IngestError::Trie(TrieError::Decode(e)))?;
        let leaf_count = count_leaves_in_nodes(&full_nodes);
        let depth = choose_storage_pack_depth(leaf_count);

        let mut new_owner_upper: HashMap<Nibbles, Bytes> = HashMap::new();
        let upper_ops = apply_upper_delta(folded, depth, &mut new_owner_upper, overwritten_map)?;
        for (path, val) in upper_ops {
            batch.upper_storage_updates.push(((owner, path), val));
        }

        let (_, zstd_delta, _, _) = materialize_bottom_subtrees(
            Some(owner),
            depth,
            folded,
            &old_owner_upper,
            &new_owner_upper,
            snap,
            backend,
            zstd_level,
            &mut batch.subtrees,
            &mut batch.deleted_subtrees,
            overwritten_map,
        )?;
        if depth != PackDepth::D0 {
            let new_meta = ContractMeta::new(depth, leaf_count, zstd_delta.max(0) as u64);
            batch.contract_meta_updates.push((owner, Some(new_meta)));
        }
        return Ok(());
    };

    // Case B: Existing contract emptied completely.
    if folded.final_root == EMPTY_ROOT_HASH {
        let mut new_owner_upper = old_owner_upper.clone();
        let upper_ops =
            apply_upper_delta(folded, meta.depth, &mut new_owner_upper, overwritten_map)?;
        for (path, val) in upper_ops {
            batch.upper_storage_updates.push(((owner, path), val));
        }
        let _ = materialize_bottom_subtrees(
            Some(owner),
            meta.depth,
            folded,
            &old_owner_upper,
            &new_owner_upper,
            snap,
            backend,
            zstd_level,
            &mut batch.subtrees,
            &mut batch.deleted_subtrees,
            overwritten_map,
        )?;
        for (path, old_rlp) in new_owner_upper {
            overwritten_map.insert(keccak256(&old_rlp), old_rlp);
            batch.upper_storage_updates.push(((owner, path), None));
        }
        batch.contract_meta_updates.push((owner, None));
        return Ok(());
    }

    // Case C: Existing non-empty contract — compute tentative update at current depth;
    // if leaf count or blob size warrants a deeper PackDepth, run generic resplit!
    let mut local_upper = old_owner_upper.clone();
    let mut local_overwritten: HashMap<B256, Bytes> = HashMap::new();
    let local_upper_ops =
        apply_upper_delta(folded, meta.depth, &mut local_upper, &mut local_overwritten)?;
    let mut local_subtrees: Vec<(SubtreeKey, Vec<u8>)> = Vec::new();
    let mut local_deleted: Vec<SubtreeKey> = Vec::new();

    let (leaf_delta, zstd_delta, max_blob_len, d0_exact_leaves) = materialize_bottom_subtrees(
        Some(owner),
        meta.depth,
        folded,
        &old_owner_upper,
        &local_upper,
        snap,
        backend,
        zstd_level,
        &mut local_subtrees,
        &mut local_deleted,
        &mut local_overwritten,
    )?;

    let new_approx_leaves = if meta.depth == PackDepth::D0 {
        d0_exact_leaves
    } else {
        add_signed_u64(meta.approx_leaves, leaf_delta)
    };
    let mut target_depth = choose_storage_pack_depth(new_approx_leaves);
    if target_depth > meta.depth && meta.approx_zstd_bytes > max_resplit_zstd_bytes {
        // shortcut: a contract over the budget skips the leaf-count re-split and grows fatter
        // buckets instead of being loaded whole into RAM (a bucket over the size limit below
        // still forces one); upgrade to a per-bucket split before any bucket gets that large.
        tracing::warn!(
            %owner,
            depth = meta.depth as u8,
            wanted_depth = target_depth as u8,
            leaves = new_approx_leaves,
            zstd_bytes = meta.approx_zstd_bytes,
            "contract storage too large to re-split in memory; keeping current depth"
        );
        target_depth = meta.depth;
    }
    if meta.depth < MAX_STORAGE_PACK_DEPTH {
        let size_trigger = (meta.depth == PackDepth::D0 && max_blob_len > D0_RESPLIT_ZSTD_BYTES)
            || max_blob_len > BUCKET_RESPLIT_ZSTD_BYTES;
        if size_trigger && target_depth <= meta.depth {
            if let Ok(next_depth) = PackDepth::from_u8(meta.depth as u8 + 1) {
                target_depth = next_depth.min(MAX_STORAGE_PACK_DEPTH);
            }
        }
    }

    if target_depth > meta.depth {
        // A re-split loads the contract's whole storage trie into memory: always leave a trace.
        tracing::info!(
            %owner,
            from_depth = meta.depth as u8,
            to_depth = target_depth as u8,
            leaves = new_approx_leaves,
            zstd_bytes = meta.approx_zstd_bytes,
            "re-splitting contract storage"
        );
        return resplit_contract_storage(
            owner,
            meta.depth,
            target_depth,
            folded,
            &old_owner_upper,
            snap,
            backend,
            zstd_level,
            batch,
            overwritten_map,
        );
    }

    // Stay at `meta.depth`: commit tentative updates into `batch` and `overwritten_map`.
    for (path, val) in local_upper_ops {
        batch.upper_storage_updates.push(((owner, path), val));
    }
    batch.subtrees.extend(local_subtrees);
    batch.deleted_subtrees.extend(local_deleted);
    overwritten_map.extend(local_overwritten);

    if meta.depth != PackDepth::D0 {
        meta.approx_leaves = new_approx_leaves;
        meta.approx_zstd_bytes = add_signed_u64(meta.approx_zstd_bytes, zstd_delta);
        batch.contract_meta_updates.push((owner, Some(meta)));
    }
    Ok(())
}

fn add_signed_u64(base: u64, delta: i64) -> u64 {
    if delta >= 0 {
        base.saturating_add(delta as u64)
    } else {
        base.saturating_sub(delta.unsigned_abs())
    }
}

fn count_leaves_in_blob(blob: &SubtreeBlob) -> u64 {
    count_leaves_in_nodes(&blob.nodes)
}

fn count_leaves_in_nodes(nodes: &[Bytes]) -> u64 {
    nodes.iter().map(|n| count_leaves_in_rlp(n)).sum()
}

fn count_leaves_in_rlp(rlp: &[u8]) -> u64 {
    match TrieNode::decode(&mut &rlp[..]) {
        Ok(TrieNode::Leaf(_)) => 1,
        Ok(TrieNode::EmptyRoot) | Err(_) => 0,
        Ok(TrieNode::Extension(e)) => {
            if e.child.as_hash().is_none() {
                count_leaves_in_rlp(e.child.as_slice())
            } else {
                0
            }
        }
        Ok(TrieNode::Branch(b)) => b
            .as_ref()
            .children()
            .filter_map(|(_, c)| c)
            .filter(|c| c.as_hash().is_none())
            .map(|c| count_leaves_in_rlp(c.as_slice()))
            .sum(),
    }
}

// ============================================================================
// 6. Live Ingestor<S, C, H>
// ============================================================================

/// Live Gloas beacon follower, parallel BAL prefetcher, reorg & forward
/// catch-up handler, and S3 epoch finalizer.
pub struct Ingestor<S: ObjectStore, C: BeaconSource, H: HeadTracker = HeadState> {
    head: H,
    backend: Arc<TieredBackend<S>>,
    state: Arc<NodeState<Arc<TieredBackend<S>>>>,
    beacon: C,
    config: OriginConfig,
    /// Latest beacon-finalized EL block hash in `NodeState.unfinalized` awaiting S3 flush.
    pending_finalized_hash: Option<B256>,
    /// Number of finalized blocks (`F+1..=pending_finalized_hash`) awaiting S3 flush.
    pending_finalized_count: u64,
    max_slot_walk: usize,
    max_chain_walk: usize,
    s3_puts: u64,
    s3_errors: u64,
    last_applied_slot: u64,
    initial_period: u64,
    period_updates_backfilled: bool,
    consecutive_transient_errors: u32,
    /// Last cryptographically verified raw finality update bytes (skip redundant BLS pairings on identical polls).
    last_finality_bytes: Option<Bytes>,
    /// Last cryptographically verified raw optimistic update bytes (skip redundant BLS pairings on identical polls).
    last_optimistic_bytes: Option<Bytes>,
    /// Verified finality update awaiting publication to `/head/finality` once execution blocks are applied.
    unpublished_finality: Option<Bytes>,
    /// Verified optimistic update awaiting publication to `/head/optimistic` once execution blocks are applied.
    unpublished_optimistic: Option<Bytes>,
    /// Last speculative `envelopes/head` payload applied at `last_head_tip_hash`.
    last_head_envelope_bytes: Option<Bytes>,
    last_head_tip_hash: Option<B256>,
    /// Bounded LRU of rejected speculative head hashes so invalid upstream tips are never re-applied.
    rejected_speculative_hashes: VecDeque<B256>,
    /// True when the background Beacon SSE listener currently holds an active `text/event-stream`.
    sse_connected: bool,
    /// Optional callback invoked synchronously whenever a newly verified `/head/finality` JSON is published.
    on_finality: Option<Box<dyn FnMut(&[u8]) + Send>>,
}

impl<S: ObjectStore, C: BeaconSource, H: HeadTracker> Ingestor<S, C, H> {
    /// Construct a new live [`Ingestor`].
    pub fn new(
        head: H,
        backend: Arc<TieredBackend<S>>,
        state: Arc<NodeState<Arc<TieredBackend<S>>>>,
        beacon: C,
        config: OriginConfig,
    ) -> Self {
        let initial_period = head.current_period();
        let view = state.snapshot();
        // Prefer the tip header's actual Gloas `slot_number` when available (handles
        // restarts after long downtime where the beacon checkpoint is far ahead of S3).
        // If S3 lags the beacon checkpoint and lacks `slot_number`, use `0` so chain-walk
        // / two-phase catch-up resolves the true anchor instead of mis-anchoring at `fin_slot`.
        let tip_slot_from_header = state
            .get_header(&view.tip_hash)
            .ok()
            .flatten()
            .and_then(|raw| verify_rlp_header(&raw, view.tip_hash).ok())
            .and_then(|hdr| hdr.slot_number);
        let initial_slot = tip_slot_from_header.unwrap_or_else(|| {
            let fin = head.finalized();
            if view.tip_hash == fin.el_hash {
                if fin.embedded.is_none() {
                    fin.beacon_slot.saturating_sub(1)
                } else {
                    fin.beacon_slot
                }
            } else {
                0
            }
        });

        Self {
            head,
            backend,
            state,
            beacon,
            config,
            pending_finalized_hash: None,
            pending_finalized_count: 0,
            max_slot_walk: DEFAULT_MAX_SLOT_WALK,
            max_chain_walk: DEFAULT_MAX_CHAIN_WALK,
            s3_puts: 0,
            s3_errors: 0,
            last_applied_slot: initial_slot,
            initial_period,
            period_updates_backfilled: false,
            consecutive_transient_errors: 0,
            last_finality_bytes: None,
            last_optimistic_bytes: None,
            unpublished_finality: None,
            unpublished_optimistic: None,
            last_head_envelope_bytes: None,
            last_head_tip_hash: None,
            rejected_speculative_hashes: VecDeque::with_capacity(32),
            sse_connected: false,
            on_finality: None,
        }
    }

    /// Register a callback invoked synchronously whenever `/head/finality` advances.
    pub fn with_on_finality(mut self, cb: impl FnMut(&[u8]) + Send + 'static) -> Self {
        self.on_finality = Some(Box::new(cb));
        self
    }

    /// Override the earliest sync-committee period backfilled on startup.
    pub fn with_initial_period(mut self, period: u64) -> Self {
        self.initial_period = self.initial_period.min(period);
        self
    }

    /// Customize beacon slot-walk and execution chain-walk limits.
    pub fn with_walk_limits(mut self, max_slot_walk: usize, max_chain_walk: usize) -> Self {
        self.max_slot_walk = max_slot_walk;
        self.max_chain_walk = max_chain_walk;
        self
    }

    /// Override the initial applied beacon slot (useful when recovering from a
    /// pre-Gloas anchor header without `slot_number`).
    pub fn with_initial_slot(mut self, slot: u64) -> Self {
        self.last_applied_slot = slot;
        self
    }

    pub fn head(&self) -> &H {
        &self.head
    }

    pub fn head_mut(&mut self) -> &mut H {
        &mut self.head
    }

    pub fn backend(&self) -> &Arc<TieredBackend<S>> {
        &self.backend
    }

    pub fn state(&self) -> &Arc<NodeState<Arc<TieredBackend<S>>>> {
        &self.state
    }

    pub fn beacon(&self) -> &C {
        &self.beacon
    }

    pub fn config(&self) -> &OriginConfig {
        &self.config
    }

    pub fn pending_finalized_hash(&self) -> Option<B256> {
        self.pending_finalized_hash
    }

    pub fn pending_finalized_count(&self) -> u64 {
        self.pending_finalized_count
    }

    /// Mark canonical unfinalized blocks up through `finalized_hash` as ready
    /// for the next S3 epoch flush. Returns the number of newly marked blocks.
    pub fn mark_finalized_up_to(&mut self, finalized_hash: B256) -> usize {
        let view = self.state.snapshot();
        if finalized_hash == view.finalized_hash
            || self.pending_finalized_hash == Some(finalized_hash)
        {
            return 0;
        }
        let Some(idx) = view.unfinalized.iter().position(|l| l.hash == finalized_hash) else {
            return 0;
        };
        let count = (view.unfinalized.len() - idx) as u64;
        if count <= self.pending_finalized_count {
            return 0;
        }
        let delta = (count - self.pending_finalized_count) as usize;
        self.pending_finalized_hash = Some(finalized_hash);
        self.pending_finalized_count = count;
        delta
    }

    /// Backfill immutable per-period sync-committee updates into
    /// `/head/updates/<period>` for periods `[from_period, to_period)`.
    pub fn backfill_period_updates(
        &mut self,
        from_period: u64,
        to_period: u64,
    ) -> Result<usize, IngestError> {
        if to_period <= from_period {
            return Ok(0);
        }
        let mut cached = 0usize;
        let mut p = from_period;
        while p < to_period {
            let count = (to_period - p).min(128);
            let updates = self.beacon.fetch_updates(p, count)?;
            cached += self.cache_period_updates(p, &updates);
            self.state.set_updates(updates);
            p += count;
        }
        Ok(cached)
    }

    /// Apply a single cryptographically verified Gloas block envelope directly
    /// on top of the current tip.
    ///
    /// **HARD INVARIANT:** Verifies `keccak256(raw_bal) == header.block_access_list_hash`,
    /// runs parallel subtree prefetch, applies the BAL to a pinned `ReadView`,
    /// and asserts `transition.new_state_root == header.state_root`. On any
    /// mismatch, `NodeState::push_unfinalized` is **NEVER** called and
    /// `Err(IngestError::StateRootMismatch { .. })` is returned.
    pub fn apply_verified_envelope(
        &mut self,
        env: &VerifiedEnvelope,
    ) -> Result<ApplyReport, IngestError> {
        self.apply_envelope_with_mode(env, false)
    }

    fn apply_envelope_with_mode(
        &mut self,
        env: &VerifiedEnvelope,
        speculative: bool,
    ) -> Result<ApplyReport, IngestError> {
        let expected_bal_hash = verify_envelope_bal_hash(env)?;

        let view = self.state.snapshot();
        if env.header.parent_hash != view.tip_hash {
            return Err(IngestError::ParentLinkage(format!(
                "block {} ({:#x}) parent {:#x} != current tip {:#x}",
                env.header.number, env.header.hash, env.header.parent_hash, view.tip_hash
            )));
        }
        let expected_num = view.tip_number.saturating_add(1);
        if env.header.number != expected_num {
            return Err(IngestError::ParentLinkage(format!(
                "block number {} != expected {expected_num}",
                env.header.number
            )));
        }

        let parsed_bal = parse_bal(&env.raw_bal)?;
        let prefetch = prefetch_bal_subtrees(
            &parsed_bal,
            &view,
            &self.backend,
            self.config.s3.max_in_flight,
        )?;

        let reader = self.state.state_reader_for_view(Arc::clone(&view));
        let transition = apply_parsed_bal(&reader, view.tip_state_root(), &parsed_bal)?;

        // HARD INVARIANT: exact state_root match before touching NodeState.
        if transition.new_state_root != env.header.state_root {
            if speculative {
                tracing::warn!(
                    block_number = env.header.number,
                    block_hash = %env.header.hash,
                    expected = %env.header.state_root,
                    computed = %transition.new_state_root,
                    "rejecting speculative envelope due to state_root mismatch"
                );
            } else {
                tracing::error!(
                    block_number = env.header.number,
                    block_hash = %env.header.hash,
                    bal_hash = %expected_bal_hash,
                    expected = %env.header.state_root,
                    computed = %transition.new_state_root,
                    touched_accounts = transition.touched_accounts.len(),
                    "HARD HALT: recomputed state_root mismatch"
                );
            }
            return Err(IngestError::StateRootMismatch {
                block_number: env.header.number,
                block_hash: env.header.hash,
                bal_hash: expected_bal_hash,
                expected: env.header.state_root,
                computed: transition.new_state_root,
            });
        }

        let touched_accounts = transition.touched_accounts.len();
        let raw_header = Bytes::from(env.header.rlp.clone());
        let raw_bal = Bytes::from(env.raw_bal.clone());
        let layer = BlockLayer::from_transition(
            env.header.number,
            env.header.hash,
            env.header.parent_hash,
            expected_bal_hash,
            raw_header,
            raw_bal,
            transition,
        );
        self.state.push_unfinalized(layer)?;
        self.backend.set_current_block(env.header.number);
        if !speculative {
            if let Some(slot) = env.header.slot_number {
                self.last_applied_slot = self.last_applied_slot.max(slot);
            }
        }

        Ok(ApplyReport {
            block_number: env.header.number,
            block_hash: env.header.hash,
            state_root: env.header.state_root,
            bal_hash: expected_bal_hash,
            touched_accounts,
            prefetch,
        })
    }

    /// Apply an ascending contiguous chain of verified envelopes to the tip,
    /// automatically finding the common ancestor across unfinalized + finalized
    /// layers, calling `state.reorg_to(ancestor)` when diverging, and replaying
    /// the canonical suffix.
    pub fn apply_chain_to_tip(
        &mut self,
        envelopes: &[VerifiedEnvelope],
    ) -> Result<ChainApplyReport, IngestError> {
        self.apply_chain_to_tip_with_mode(envelopes, false)
    }

    fn apply_chain_to_tip_with_mode(
        &mut self,
        envelopes: &[VerifiedEnvelope],
        speculative: bool,
    ) -> Result<ChainApplyReport, IngestError> {
        let view = self.state.snapshot();
        if envelopes.is_empty() {
            return Ok(ChainApplyReport {
                reorged_blocks: 0,
                applied_blocks: 0,
                tip_number: view.tip_number,
                tip_hash: view.tip_hash,
                tip_state_root: view.tip_state_root(),
            });
        }

        // Validate chain contiguity and BAL hashes up front before any reorg.
        for (i, env) in envelopes.iter().enumerate() {
            verify_envelope_bal_hash(env)?;
            if i > 0 {
                let prev = &envelopes[i - 1].header;
                if env.header.parent_hash != prev.hash
                    || env.header.number != prev.number.saturating_add(1)
                {
                    return Err(IngestError::ParentLinkage(format!(
                        "non-contiguous chain at index {i}: block {} ({:#x}) parent {:#x} != prev {} ({:#x})",
                        env.header.number,
                        env.header.hash,
                        env.header.parent_hash,
                        prev.number,
                        prev.hash
                    )));
                }
            }
        }

        let (ancestor, start_idx) = self.find_common_ancestor(&view, envelopes)?;
        let to_apply = &envelopes[start_idx..];

        // Refuse to reorg behind any beacon-finalized block queued for S3 flush.
        self.ensure_not_behind_pending_finalized(&view, ancestor)?;

        let mut reorged_blocks = 0usize;
        if ancestor != view.tip_hash {
            reorged_blocks = self.state.reorg_to(ancestor)?;
        }

        for env in to_apply {
            self.apply_envelope_with_mode(env, speculative)?;
        }

        let after = self.state.snapshot();
        Ok(ChainApplyReport {
            reorged_blocks,
            applied_blocks: to_apply.len(),
            tip_number: after.tip_number,
            tip_hash: after.tip_hash,
            tip_state_root: after.tip_state_root(),
        })
    }

    fn ensure_not_behind_pending_finalized(
        &self,
        view: &ReadView,
        ancestor: B256,
    ) -> Result<(), IngestError> {
        if let Some(pf_hash) = self.pending_finalized_hash {
            if let (Some(pf_num), Some(anc_num)) = (
                find_block_number_in_view(view, pf_hash),
                find_block_number_in_view(view, ancestor),
            ) {
                if anc_num < pf_num {
                    return Err(IngestError::BehindFinalized(format!(
                        "cannot reorg to block {anc_num} ({ancestor:#x}) behind beacon-finalized block {pf_num} ({pf_hash:#x})"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Locate the highest common ancestor between `envelopes` and `view`.
    fn find_common_ancestor(
        &self,
        view: &ReadView,
        envelopes: &[VerifiedEnvelope],
    ) -> Result<(B256, usize), IngestError> {
        for (idx, env) in envelopes.iter().enumerate().rev() {
            if is_known_in_view(view, env.header.hash) {
                return Ok((env.header.hash, idx + 1));
            }
        }
        let first_parent = envelopes[0].header.parent_hash;
        if is_known_in_view(view, first_parent) {
            return Ok((first_parent, 0));
        }
        Err(IngestError::ParentLinkage(format!(
            "common ancestor {first_parent:#x} (parent of block {}) is not in unfinalized or finalized state (finalized={} {:#x})",
            envelopes[0].header.number, view.finalized_number, view.finalized_hash
        )))
    }

    /// Execute one full REST beacon poll cycle:
    /// 1. Fetch & verify finality + optimistic updates (syncing & populating
    ///    `/head/updates/<period>`) and cache `/head/finality` & `/head/optimistic`.
    /// 2. Sync execution chain to `head.selected()` — via backward walk for
    ///    short distances or chunked forward slot catch-up over long downtime.
    /// 3. Mark beacon-finalized blocks in `NodeState` ready for S3 flush.
    /// 4. Flush S3 epoch pack + atomically install new `FinalizedSnapshot` into
    ///    `ReadView` + run NVMe Pareto rebalance when
    ///    `pending_finalized_count >= config.packs.epoch_flush_blocks`.
    /// 5. Refresh `/healthz` metrics on `NodeState`.
    pub fn poll_once(&mut self, now_unix: Option<u64>) -> Result<PollReport, IngestError> {
        self.drive_cycle(CycleInput::full_rest_poll(), now_unix)
            .map(|(report, _, _)| report)
    }

    /// Execute one event-driven SSE ingest cycle using a drained [`SseBatch`],
    /// consuming pushed `light_client_optimistic_update` / `light_client_finality_update`
    /// payloads directly from memory and fetching Gloas `ExecutionPayloadEnvelope`s
    /// by exact `beacon_block_root` without redundant REST light-client round-trips.
    pub fn step_with_sse(
        &mut self,
        batch: SseBatch,
        reconcile_optimistic_rest: bool,
        reconcile_finality_rest: bool,
        now_unix: Option<u64>,
    ) -> Result<PollReport, IngestError> {
        self.step_with_sse_inner(
            batch,
            reconcile_optimistic_rest,
            reconcile_finality_rest,
            now_unix,
        )
        .map(|(report, _, _)| report)
    }

    fn step_with_sse_inner(
        &mut self,
        batch: SseBatch,
        reconcile_optimistic_rest: bool,
        reconcile_finality_rest: bool,
        now_unix: Option<u64>,
    ) -> Result<(PollReport, bool, bool), IngestError> {
        self.sse_connected = batch.connected;
        let cold_start = !self.period_updates_backfilled;
        let has_sse_events = batch.has_events();
        let input = CycleInput {
            cold_start,
            has_sse_events,
            poll_finality_rest: cold_start || reconcile_finality_rest,
            poll_optimistic_rest: cold_start || reconcile_optimistic_rest,
            poll_speculative_head_rest: cold_start || reconcile_optimistic_rest,
            sse_finality: batch.finality_update,
            sse_optimistic: batch.optimistic_update,
            sse_tip_target: batch.latest_execution_payload,
        };
        self.drive_cycle(input, now_unix)
    }

    fn apply_finality_bytes(
        &mut self,
        finality_bytes: Bytes,
        now_unix: Option<u64>,
        report: &mut PollReport,
    ) -> Result<(), IngestError> {
        if self.last_finality_bytes.as_ref() != Some(&finality_bytes) {
            let prev_opt_slot = self.head.beacon_slot();
            self.sync_period_updates_for(&finality_bytes, now_unix)?;
            let fin_adv = self
                .head
                .apply_finality_update(&finality_bytes, now_unix)
                .map_err(IngestError::Head)?;
            self.last_finality_bytes = Some(finality_bytes.clone());
            self.unpublished_finality = Some(finality_bytes);
            report.finality_advanced |= fin_adv.finalized_advanced;
            report.optimistic_slot_advanced |= self.head.beacon_slot() > prev_opt_slot;
        }
        Ok(())
    }

    fn apply_optimistic_bytes(
        &mut self,
        opt_bytes: Bytes,
        now_unix: Option<u64>,
        report: &mut PollReport,
    ) -> Result<(), IngestError> {
        if self.last_optimistic_bytes.as_ref() != Some(&opt_bytes) {
            self.sync_period_updates_for(&opt_bytes, now_unix)?;
            let prev_slot = self.head.beacon_slot();
            let opt_slot = parse_optimistic_attested_slot(&opt_bytes);
            if opt_slot.is_none_or(|s| s >= prev_slot) {
                let opt_adv = self
                    .head
                    .apply_optimistic_update(&opt_bytes, now_unix)
                    .map_err(IngestError::Head)?;
                self.last_optimistic_bytes = Some(opt_bytes.clone());
                self.unpublished_optimistic = Some(opt_bytes);
                report.optimistic_changed |= opt_adv.el_changed;
                report.optimistic_slot_advanced |= self.head.beacon_slot() > prev_slot;
            }
        }
        Ok(())
    }

    fn drive_cycle(
        &mut self,
        mut input: CycleInput,
        now_unix: Option<u64>,
    ) -> Result<(PollReport, bool, bool), IngestError> {
        let mut report = PollReport::default();
        let mut rest_fin_ok = false;
        let mut rest_opt_ok = false;

        // 1a. Apply SSE finality update first; reconcile via REST only if needed.
        if let Some(sse_fin) = input.sse_finality.take() {
            let fin_slot = parse_finalized_slot(&sse_fin);
            if fin_slot.is_none_or(|s| s >= self.head.finalized().beacon_slot) {
                if let Err(e) = self.apply_finality_bytes(sse_fin, now_unix, &mut report) {
                    tracing::warn!(error = %e, "ignoring invalid SSE finality update; falling back to REST");
                    input.poll_finality_rest = true;
                } else if report.finality_advanced && !input.cold_start {
                    input.poll_finality_rest = false;
                }
            }
        }
        if input.poll_finality_rest {
            match self
                .beacon
                .fetch_finality_update()
                .and_then(|b| self.apply_finality_bytes(b, now_unix, &mut report))
            {
                Ok(()) => rest_fin_ok = true,
                Err(e) if !input.cold_start && input.has_sse_events => {
                    tracing::warn!(error = %e, "REST finality reconcile failed; continuing with SSE batch");
                }
                Err(e) => return Err(e),
            }
        }

        // 1b. Apply SSE optimistic update; self-heal via REST if stale or if SSE tip
        //     advanced > 2 slots ahead of our sync-committee head without advancing LC.
        if let Some(sse_opt) = input.sse_optimistic.take() {
            if let Err(e) = self.apply_optimistic_bytes(sse_opt, now_unix, &mut report) {
                tracing::warn!(error = %e, "ignoring invalid SSE optimistic update; falling back to REST");
                input.poll_optimistic_rest = true;
            } else if report.optimistic_slot_advanced && !input.cold_start {
                input.poll_optimistic_rest = false;
            }
        }
        if !report.optimistic_slot_advanced && !input.poll_optimistic_rest {
            if let Some((tip_slot, _, _)) = input.sse_tip_target {
                if tip_slot > self.head.beacon_slot().saturating_add(2) {
                    input.poll_optimistic_rest = true;
                }
            }
        }
        if input.poll_optimistic_rest {
            match self
                .beacon
                .fetch_optimistic_update()
                .and_then(|b| self.apply_optimistic_bytes(b, now_unix, &mut report))
            {
                Ok(()) => rest_opt_ok = true,
                Err(e) if !input.cold_start && input.has_sse_events => {
                    tracing::warn!(error = %e, "REST optimistic reconcile failed; continuing with SSE batch");
                }
                Err(e) => return Err(e),
            }
        }

        // 1c. On startup / first poll, ensure `/head/updates/<period>` is backfilled.
        if !self.period_updates_backfilled {
            self.period_updates_backfilled = true;
            let current_period = self.head.current_period();
            if current_period > self.initial_period {
                self.backfill_period_updates(self.initial_period, current_period)?;
            } else if let Ok(bytes) = self.beacon.fetch_updates(current_period, 1) {
                if self.cache_period_updates(current_period, &bytes) > 0 {
                    self.state.set_updates(bytes);
                }
            }
        }

        // 2. Sync execution chain from beacon selected tip back to a known ancestor.
        let selected = self.head.selected();
        {
            // Scoped so the view is gone before the flush in step 4: a view held across a flush
            // keeps alive the blocks and retained nodes that the flush releases.
            let view = self.state.snapshot();
            if selected.el_hash != view.tip_hash {
                if is_known_in_view(&view, selected.el_hash) {
                    if !speculative_suffix_still_valid(&view, selected) {
                        self.ensure_not_behind_pending_finalized(&view, selected.el_hash)?;
                        report.reorged_blocks = self.state.reorg_to(selected.el_hash)?;
                    }
                } else {
                    let catchup = self.sync_to_selected(view, selected)?;
                    report.applied_blocks += catchup.applied_blocks;
                    report.reorged_blocks += catchup.reorged_blocks;
                    if catchup.last_flush.is_some() {
                        report.epoch_flushed = catchup.last_flush;
                        report.rebalance = catchup.last_rebalance;
                        report.finality_advanced = true;
                    }
                }
            }
        }

        // Publish `/head/finality` & `/head/optimistic` ONLY AFTER execution blocks
        // up to `selected.el_hash` are applied to `NodeState`, so clients never read
        // a head pointing at uningested blocks (404s during catch-up or after halt).
        if let Some(bytes) = self.unpublished_finality.take() {
            if let Some(cb) = self.on_finality.as_mut() {
                cb(&bytes);
            }
            self.state.set_finality_update(bytes);
        }
        if let Some(bytes) = self.unpublished_optimistic.take() {
            self.state.set_optimistic_update(bytes);
        }

        // 3. Advance beacon finality if finalized EL hash is now in our canonical chain.
        let fin_el_hash = self.head.finalized().el_hash;
        let promoted = self.mark_finalized_up_to(fin_el_hash);
        if promoted > 0 {
            report.finality_advanced = true;
        }

        // 4. Flush pending finalized epoch to S3 once we have >= epoch_flush_blocks.
        if self.pending_finalized_count >= self.config.packs.epoch_flush_blocks {
            if let Some((flush_report, rebal_report)) = self.flush_pending_epoch_inner()? {
                report.epoch_flushed = Some(flush_report);
                report.rebalance = rebal_report;
            }
        }

        // 4b. Best-effort speculative tip extension (runs AFTER finality & S3 flush
        //     so unsigned tip fetches can never delay finalized commits).
        if let Some((target_slot, target_root, target_hash)) = input.sse_tip_target {
            self.try_sync_speculative_target(
                target_slot,
                target_root,
                target_hash,
                now_unix,
                &mut report,
            );
        } else if input.poll_speculative_head_rest {
            self.try_sync_speculative_head(now_unix, &mut report);
        }

        // 5. Refresh `/healthz` metrics.
        self.refresh_health_metrics();
        let after = self.state.snapshot();
        report.tip_number = after.tip_number;
        report.tip_hash = after.tip_hash;
        report.finalized_number = after.finalized_number;
        report.finalized_hash = after.finalized_hash;
        Ok((report, rest_fin_ok, rest_opt_ok))
    }

    /// Unified execution catch-up from `target` back to a known ancestor in `view`:
    ///
    /// - **Fast path (`<= max_chain_walk` blocks):** Walks backward directly via
    ///   `resolve_verified_envelope` (typically 1 envelope on steady-state polls)
    ///   and applies the verified envelopes in place with zero re-fetching.
    /// - **Long-downtime path (`> max_chain_walk` blocks):** Seamlessly transitions
    ///   any already-fetched envelopes into lightweight `LightBlockMeta` (~144 B/block),
    ///   authenticates the remaining parent chain via parallel 64-slot prefetch batches,
    ///   and replays in bounded batches while incrementally flushing finalized epochs.
    fn sync_to_selected(
        &mut self,
        view: Arc<ReadView>,
        target: ExecutionRef,
    ) -> Result<ForwardCatchupReport, IngestError> {
        let skip_fast_walk = self.last_applied_slot > 0
            && target.beacon_slot.saturating_sub(self.last_applied_slot)
                > self.max_chain_walk as u64;
        let fast_limit = if skip_fast_walk { 0 } else { self.max_chain_walk };

        let mut fast_desc: Vec<VerifiedEnvelope> = Vec::new();
        let mut cur_beacon_root = target.beacon_parent_root;
        let mut cur_el_hash = target.el_hash;

        for _ in 0..fast_limit {
            let verified = self.resolve_verified_envelope(cur_beacon_root, cur_el_hash)?;
            let parent_el_hash = verified.header.parent_hash;
            let block_number = verified.header.number;
            let next_beacon_root = verified.parent_beacon_block_root;
            fast_desc.push(verified);

            if is_known_in_view(&view, parent_el_hash) {
                fast_desc.reverse();
                let applied = self.apply_chain_to_tip(&fast_desc)?;
                return Ok(ForwardCatchupReport {
                    applied_blocks: applied.applied_blocks,
                    reorged_blocks: applied.reorged_blocks,
                    ..Default::default()
                });
            }
            if block_number <= view.finalized_number {
                return Err(IngestError::BehindFinalized(format!(
                    "walked back to block {block_number} (parent {parent_el_hash:#x}) behind finalized block {} ({:#x})",
                    view.finalized_number, view.finalized_hash
                )));
            }
            cur_el_hash = parent_el_hash;
            cur_beacon_root = next_beacon_root;
        }

        // This path can run for a long time: publish the real lag before starting.
        self.refresh_health_metrics();
        let fin_el_hash = self.head.finalized().el_hash;
        tracing::info!(
            target_slot = target.beacon_slot,
            target_el = %target.el_hash,
            finalized_el = %fin_el_hash,
            view_tip = view.tip_number,
            "starting authenticated two-phase catch-up"
        );

        let seed_desc: Vec<LightBlockMeta> = fast_desc
            .into_iter()
            .map(LightBlockMeta::from_verified)
            .collect();
        let (anchor, chain_asc) = self.authenticate_catchup_chain(&view, target, seed_desc)?;
        let finalized_idx = chain_asc.iter().position(|m| m.el_hash == fin_el_hash);
        tracing::info!(
            blocks = chain_asc.len(),
            anchor = %anchor,
            finalized_in_chain = finalized_idx.is_some(),
            "catch-up chain authenticated; replaying"
        );

        let mut out = ForwardCatchupReport::default();
        if anchor != view.tip_hash {
            self.ensure_not_behind_pending_finalized(&view, anchor)?;
            out.reorged_blocks = self.state.reorg_to(anchor)?;
        }
        // The replay below flushes epochs; holding the starting view across it would keep every
        // block and retained node those flushes release alive until the catch-up ends.
        drop(view);

        let mut global_idx = 0usize;
        for batch in chain_asc.chunks(CATCHUP_REPLAY_BATCH) {
            let verified_batch = self.fetch_and_verify_batch(batch)?;
            for (meta, verified) in batch.iter().zip(verified_batch) {
                self.apply_verified_envelope(&verified)?;
                out.applied_blocks += 1;
                if meta.slot > 0 {
                    self.last_applied_slot = self.last_applied_slot.max(meta.slot);
                }

                if finalized_idx.is_some_and(|fi| global_idx <= fi) {
                    self.mark_finalized_up_to(verified.header.hash);
                    if self.pending_finalized_count >= self.config.packs.epoch_flush_blocks {
                        if let Some((flush_report, rebal_report)) =
                            self.flush_pending_epoch_inner()?
                        {
                            out.last_flush = Some(flush_report);
                            out.last_rebalance = rebal_report;
                        }
                    }
                }
                global_idx += 1;
            }
            self.refresh_health_metrics();
            if global_idx % CATCHUP_PROGRESS_LOG_BLOCKS == 0 {
                tracing::info!(
                    applied = global_idx,
                    total = chain_asc.len(),
                    rss_mib = crate::state::current_rss_bytes() >> 20,
                    "catch-up replay progress"
                );
            }
        }

        let final_view = self.state.snapshot();
        if final_view.tip_hash != target.el_hash {
            return Err(IngestError::ParentLinkage(format!(
                "authenticated catch-up finished at tip {:#x} != target EL hash {:#x}",
                final_view.tip_hash, target.el_hash
            )));
        }

        Ok(out)
    }

    fn resolve_verified_envelope(
        &self,
        start_beacon_root: B256,
        expected_el_hash: B256,
    ) -> Result<VerifiedEnvelope, IngestError> {
        resolve_gloas_envelope_with(
            start_beacon_root,
            expected_el_hash,
            self.max_slot_walk,
            |root| {
                self.beacon
                    .fetch_gloas_envelope(root)
                    .map(|opt| opt.map(|b| b.to_vec()))
                    .map_err(|e| e.to_string())
            },
            |root| {
                self.beacon
                    .fetch_parent_beacon_root(root)
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| format!("missing beacon header for {root:#x}"))
            },
        )
        .map_err(IngestError::Beacon)
    }

    fn resolve_one_light_meta(
        &self,
        start_beacon_root: B256,
        expected_el_hash: B256,
    ) -> Result<LightBlockMeta, IngestError> {
        self.resolve_verified_envelope(start_beacon_root, expected_el_hash)
            .map(LightBlockMeta::from_verified)
    }

    fn prefetch_light_meta_slots(
        &self,
        batch_lo: u64,
        batch_hi: u64,
    ) -> Result<Vec<LightBlockMeta>, IngestError> {
        if batch_lo > batch_hi {
            return Ok(Vec::new());
        }
        let beacon = &self.beacon;
        let slots: Vec<u64> = (batch_lo..=batch_hi).collect();
        let workers = CATCHUP_FETCH_WORKERS.min(slots.len()).max(1);
        let next_idx = AtomicUsize::new(0);
        let abort = AtomicBool::new(false);
        let first_err: Mutex<Option<IngestError>> = Mutex::new(None);
        let results: Mutex<Vec<LightBlockMeta>> = Mutex::new(Vec::with_capacity(slots.len()));

        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    while !abort.load(Ordering::Relaxed) {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        let Some(&slot) = slots.get(idx) else {
                            break;
                        };
                        let beacon_root = match beacon.fetch_beacon_root_at_slot(slot) {
                            Ok(Some(r)) => r,
                            Ok(None) => continue,
                            Err(e) => {
                                let mut g = first_err.lock();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                abort.store(true, Ordering::Relaxed);
                                break;
                            }
                        };
                        let env_bytes = match beacon.fetch_gloas_envelope(beacon_root) {
                            Ok(Some(b)) => b,
                            Ok(None) => continue,
                            Err(e) => {
                                let mut g = first_err.lock();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                abort.store(true, Ordering::Relaxed);
                                break;
                            }
                        };
                        let Ok(claimed) = parse_envelope_block_hash(&env_bytes) else {
                            continue;
                        };
                        let Ok(verified) = verify_gloas_envelope(&env_bytes, claimed) else {
                            continue;
                        };
                        if verified.beacon_block_root != beacon_root {
                            continue;
                        }
                        results.lock().push(LightBlockMeta {
                            slot: verified.header.slot_number.unwrap_or(slot),
                            beacon_block_root: verified.beacon_block_root,
                            parent_beacon_block_root: verified.parent_beacon_block_root,
                            el_hash: verified.header.hash,
                            parent_hash: verified.header.parent_hash,
                            number: verified.header.number,
                        });
                    }
                });
            }
        });

        if let Some(err) = first_err.into_inner() {
            return Err(err);
        }
        Ok(results.into_inner())
    }

    fn authenticate_catchup_chain(
        &self,
        view: &ReadView,
        target: ExecutionRef,
        mut chain_desc: Vec<LightBlockMeta>,
    ) -> Result<(B256, Vec<LightBlockMeta>), IngestError> {
        if chain_desc.is_empty() {
            let tip_meta = self.resolve_one_light_meta(target.beacon_parent_root, target.el_hash)?;
            if tip_meta.number <= view.finalized_number && !is_known_in_view(view, tip_meta.el_hash)
            {
                return Err(IngestError::BehindFinalized(format!(
                    "catch-up target block {} ({:#x}) is at or behind finalized block {} ({:#x})",
                    tip_meta.number, tip_meta.el_hash, view.finalized_number, view.finalized_hash
                )));
            }
            chain_desc.push(tip_meta);
        }

        let tail = *chain_desc.last().unwrap();
        let mut need_el_hash = tail.parent_hash;
        let mut need_beacon_root = tail.parent_beacon_block_root;
        let mut need_number = tail.number.saturating_sub(1);
        let mut scanned_below = tail.slot;
        let mut by_el_hash: HashMap<B256, LightBlockMeta> = HashMap::new();

        while !is_known_in_view(view, need_el_hash) {
            if need_number <= view.finalized_number {
                return Err(IngestError::BehindFinalized(format!(
                    "catch-up walked back to block {need_number} ({need_el_hash:#x}) diverging from finalized block {} ({:#x})",
                    view.finalized_number, view.finalized_hash
                )));
            }

            if let Some(meta) = by_el_hash.remove(&need_el_hash) {
                if meta.number != need_number {
                    return Err(IngestError::ParentLinkage(format!(
                        "catch-up block number mismatch for {need_el_hash:#x}: got {}, expected {need_number}",
                        meta.number
                    )));
                }
                need_el_hash = meta.parent_hash;
                need_beacon_root = meta.parent_beacon_block_root;
                need_number = meta.number.saturating_sub(1);
                chain_desc.push(meta);
                continue;
            }

            let last_slot = chain_desc.last().unwrap().slot;
            let scan_ceiling = scanned_below.min(last_slot);
            if scan_ceiling > 0 {
                let batch_hi = scan_ceiling - 1;
                let batch_lo = batch_hi.saturating_sub(FORWARD_CATCHUP_CHUNK_SLOTS - 1);
                scanned_below = batch_lo;
                if batch_lo / CATCHUP_PROGRESS_LOG_SLOTS != scan_ceiling / CATCHUP_PROGRESS_LOG_SLOTS {
                    tracing::info!(
                        scanned_down_to_slot = batch_lo,
                        target_slot = target.beacon_slot,
                        blocks_found = chain_desc.len(),
                        "catch-up scan progress"
                    );
                }
                by_el_hash.retain(|_, m| m.slot < last_slot);
                for meta in self.prefetch_light_meta_slots(batch_lo, batch_hi)? {
                    by_el_hash.insert(meta.el_hash, meta);
                }
                if by_el_hash.contains_key(&need_el_hash) {
                    continue;
                }
            }

            // Fallback to exact-root parent walk (handles >64 empty slots,
            // non-canonical fork slots, or mocks without a slot index).
            let meta = self.resolve_one_light_meta(need_beacon_root, need_el_hash)?;
            if meta.number != need_number {
                return Err(IngestError::ParentLinkage(format!(
                    "catch-up block number mismatch for {need_el_hash:#x}: got {}, expected {need_number}",
                    meta.number
                )));
            }
            need_el_hash = meta.parent_hash;
            need_beacon_root = meta.parent_beacon_block_root;
            need_number = meta.number.saturating_sub(1);
            chain_desc.push(meta);
        }

        let anchor = need_el_hash;
        chain_desc.reverse();
        Ok((anchor, chain_desc))
    }

    fn fetch_and_verify_batch(
        &self,
        batch: &[LightBlockMeta],
    ) -> Result<Vec<VerifiedEnvelope>, IngestError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let beacon = &self.beacon;
        let workers = CATCHUP_FETCH_WORKERS.min(batch.len()).max(1);
        let next_idx = AtomicUsize::new(0);
        let abort = AtomicBool::new(false);
        let first_err: Mutex<Option<IngestError>> = Mutex::new(None);
        let slots: Vec<Mutex<Option<VerifiedEnvelope>>> =
            (0..batch.len()).map(|_| Mutex::new(None)).collect();

        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    while !abort.load(Ordering::Relaxed) {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        let Some(&meta) = batch.get(idx) else {
                            break;
                        };
                        let fetched = match beacon.fetch_gloas_envelope(meta.beacon_block_root) {
                            Ok(Some(bytes)) => match verify_gloas_envelope(&bytes, meta.el_hash) {
                                Ok(v) if v.beacon_block_root == meta.beacon_block_root => Ok(v),
                                Ok(v) => Err(IngestError::Beacon(format!(
                                    "catch-up replay slot {}: beacon_block_root {:#x} != expected {:#x}",
                                    meta.slot, v.beacon_block_root, meta.beacon_block_root
                                ))),
                                Err(e) => Err(IngestError::Beacon(e)),
                            },
                            Ok(None) => Err(IngestError::Beacon(format!(
                                "catch-up replay slot {}: missing envelope for authenticated root {:#x} (el_hash {:#x})",
                                meta.slot, meta.beacon_block_root, meta.el_hash
                            ))),
                            Err(e) => Err(e),
                        };
                        match fetched {
                            Ok(verified) => {
                                *slots[idx].lock() = Some(verified);
                            }
                            Err(e) => {
                                let mut g = first_err.lock();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                abort.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                    }
                });
            }
        });

        if let Some(err) = first_err.into_inner() {
            return Err(err);
        }
        let mut out = Vec::with_capacity(batch.len());
        for slot_mu in slots {
            let env = slot_mu.into_inner().ok_or_else(|| {
                IngestError::Beacon("catch-up replay batch missing verified envelope".into())
            })?;
            out.push(env);
        }
        Ok(out)
    }

    /// Durably flush all currently pending finalized blocks (`F+1..=F+k`) to
    /// Tier 2 S3 + Tier 1 NVMe, atomically install the new `FinalizedSnapshot`
    /// into `NodeState` + 256-block retention, and execute Pareto NVMe rebalancing.
    ///
    /// Safe to call explicitly on graceful shutdown.
    pub fn flush_pending_epoch(&mut self) -> Result<Option<EpochFlushReport>, IngestError> {
        let out = self.flush_pending_epoch_inner()?.map(|(r, _)| r);
        self.refresh_health_metrics();
        Ok(out)
    }

    fn flush_pending_epoch_inner(
        &mut self,
    ) -> Result<Option<(EpochFlushReport, Option<RebalanceReport>)>, IngestError> {
        let out = self.commit_pending_epoch()?;
        if out.is_some() {
            self.log_memory_after_flush();
        }
        Ok(out)
    }

    /// Hand the flush's freed working memory back to the kernel, then log what the node still
    /// holds in RAM, part by part.
    fn log_memory_after_flush(&self) {
        let rss_before_trim = crate::state::current_rss_bytes();
        release_freed_memory();
        let rss = crate::state::current_rss_bytes();
        let (heap_used, heap_free, heap_mmapped) = heap_stats();
        let nvme = self.backend.nvme().stats();
        let view = self.state.snapshot();
        let finalized = &view.finalized;
        let layer_bytes = |l: &Arc<BlockLayer>| {
            l.nodes.values().chain(l.bytecodes.values()).map(|b| b.len()).sum::<usize>()
                + l.raw_bal.len()
                + l.raw_header.len()
        };
        // What the maps and vectors around those node bytes take: slots, paths and hashes.
        let delta_slots = |d: &crate::trie_upd::TrieDelta| {
            d.written.capacity() * size_of::<(Nibbles, B256, Bytes)>()
                + d.deleted.capacity() * size_of::<(Nibbles, B256)>()
        };
        let layer_slots = |l: &Arc<BlockLayer>| {
            l.nodes.capacity() * size_of::<(B256, Bytes)>()
                + l.transition.as_deref().map_or(0, |t| {
                    delta_slots(&t.account_delta)
                        + t.storage_deltas.values().map(delta_slots).sum::<usize>()
                        + t.storage_deltas.capacity()
                            * size_of::<(B256, crate::trie_upd::TrieDelta)>()
                })
        };
        tracing::info!(
            rss_mib = rss >> 20,
            trimmed_mib = rss_before_trim.saturating_sub(rss) >> 20,
            heap_used_mib = heap_used >> 20,
            heap_free_mib = heap_free >> 20,
            heap_mmapped_mib = heap_mmapped >> 20,
            acct_cache_entries = nvme.acct_lru_entries,
            storage_cache_entries = nvme.cold_stor_lru_entries,
            pinned_contracts = nvme.pinned_contracts,
            pinned_mib = nvme.pinned_bytes >> 20,
            retention_nodes = view.retention.len(),
            retention_mib = view.retention.values().map(|(_, b)| b.len()).sum::<usize>() >> 20,
            recent_immutables_mib =
                view.recent_immutables.values().map(|(_, b)| b.len()).sum::<usize>() >> 20,
            unfinalized_blocks = view.unfinalized.len(),
            unfinalized_mib = view.unfinalized.iter().map(layer_bytes).sum::<usize>() >> 20,
            unfinalized_nodes = view.unfinalized.iter().map(|l| l.nodes.len()).sum::<usize>(),
            unfinalized_slots_mib = view.unfinalized.iter().map(layer_slots).sum::<usize>() >> 20,
            retention_slots_mib =
                (view.retention.capacity() * size_of::<(B256, (u64, Bytes))>()) >> 20,
            upper_account_overlay = finalized.upper_account.len(),
            upper_storage_overlay = finalized.upper_storage.values().map(|m| m.len()).sum::<usize>(),
            storage_overlay = finalized.storage_overlay.len(),
            immutables_overlay = finalized.immutables_overlay.len(),
            accounts_overlay = finalized.accounts_overlay.len(),
            split_contracts = finalized.split_contracts.len(),
            heap_by_size = heap_by_size(),
            "memory after flush"
        );
    }

    fn commit_pending_epoch(
        &mut self,
    ) -> Result<Option<(EpochFlushReport, Option<RebalanceReport>)>, IngestError> {
        let Some(target_hash) = self.pending_finalized_hash else {
            return Ok(None);
        };
        let view = self.state.snapshot();
        if target_hash == view.finalized_hash {
            self.pending_finalized_hash = None;
            self.pending_finalized_count = 0;
            return Ok(None);
        }

        let layers = view.unfinalized_chain_up_to(target_hash).ok_or_else(|| {
            IngestError::ParentLinkage(format!(
                "pending finalized block {target_hash:#x} not found in NodeState unfinalized chain"
            ))
        })?;
        if layers.is_empty() {
            self.pending_finalized_hash = None;
            self.pending_finalized_count = 0;
            return Ok(None);
        }

        // Logged before the work so a crash mid-flush leaves the step in the log.
        tracing::info!(
            blocks = layers.len(),
            from_finalized = view.finalized_number,
            rss_mib = crate::state::current_rss_bytes() >> 20,
            "flushing finalized epoch"
        );
        let mat = materialize_epoch_layers(&layers, &view, &self.backend, &self.config)?;
        // How much of the state one epoch rewrites: sizes the flush's working memory and the
        // churn of each finalized structure.
        tracing::info!(
            subtrees = mat.batch.subtrees.len(),
            subtrees_mib = mat.batch.subtrees.iter().map(|(_, b)| b.len()).sum::<usize>() >> 20,
            upper_account_updates = mat.batch.upper_account_updates.len(),
            upper_storage_updates = mat.batch.upper_storage_updates.len(),
            immutables = mat.batch.immutables.len(),
            overwritten_nodes = mat.overwritten_finalized_nodes.len(),
            rss_mib = crate::state::current_rss_bytes() >> 20,
            "epoch materialized"
        );

        // 1. Authoritative S3 pack + CAS manifest commit (with idempotency check in
        //    case a previous attempt already committed this exact target_hash).
        let (flush_report, committed_snap) =
            if self.backend.packs().manifest().finalized_hash == mat.target_hash {
                let snap = self.backend.snapshot();
                let manifest = self.backend.packs().manifest();
                let report = EpochFlushReport {
                    manifest_seq: manifest.seq,
                    mutable_pack_id: None,
                    immutable_pack_id: None,
                    checkpoint_seq: None,
                    gc_rewritten_packs: Vec::new(),
                    gc_relocated_entries: 0,
                    gc_relocated: Vec::new(),
                    gc_deleted_packs: Vec::new(),
                    snapshot: Arc::clone(&snap),
                };
                (report, snap)
            } else {
                let report = match self.backend.commit_finalized_epoch(mat.batch) {
                    Ok(r) => r,
                    Err(e) => {
                        self.s3_errors = self.s3_errors.saturating_add(1);
                        return Err(IngestError::Store(e));
                    }
                };

                let mut puts = 2u64; // versioned manifest + head manifest.json
                if report.mutable_pack_id.is_some() {
                    puts += 1;
                }
                if report.immutable_pack_id.is_some() {
                    puts += 1;
                }
                if report.checkpoint_seq.is_some() {
                    puts += 1;
                }
                self.s3_puts = self.s3_puts.saturating_add(puts);

                let snap = Arc::clone(&report.snapshot);
                (report, snap)
            };

        // 2. Atomic ReadView swap: publish the committed `FinalizedSnapshot` +
        //    256-block retention. Any failure after S3 commit is FATAL (`PostCommitState`).
        self.state
            .advance_finality_with_snapshot(
                mat.target_hash,
                Arc::clone(&committed_snap),
                mat.overwritten_finalized_nodes,
            )
            .map_err(|e| {
                IngestError::PostCommitState(format!(
                    "S3 committed finalized block {} ({:#x}) but NodeState advance failed: {e}",
                    mat.target_number, mat.target_hash
                ))
            })?;
        self.pending_finalized_hash = None;
        self.pending_finalized_count = 0;
        tracing::info!(
            finalized = mat.target_number,
            manifest_seq = flush_report.manifest_seq,
            checkpoint_seq = ?flush_report.checkpoint_seq,
            gc_packs = flush_report.gc_rewritten_packs.len(),
            gc_relocated_entries = flush_report.gc_relocated_entries,
            rss_mib = crate::state::current_rss_bytes() >> 20,
            "finalized epoch committed"
        );

        // 3. Pareto NVMe rebalancing against the committed snapshot (best-effort;
        //    NVMe is a rebuildable cache so rebalance errors never fail a committed epoch).
        let plan = self.backend.nvme().plan_rebalance(Some(mat.target_number));
        let rebal_report = if !plan.promote.is_empty() || !plan.demote.is_empty() {
            match self.backend.execute_rebalance(&plan, &committed_snap) {
                Ok(r) => Some(r),
                Err(e) => {
                    self.s3_errors = self.s3_errors.saturating_add(1);
                    tracing::warn!(%e, "NVMe rebalance failed after S3 epoch commit");
                    None
                }
            }
        } else {
            None
        };

        Ok(Some((flush_report, rebal_report)))
    }

    /// Graceful continuous ingest loop.
    ///
    /// Halts immediately on fatal errors (`is_fatal() == true`). Tracks
    /// consecutive transient errors, setting `/healthz` `"degraded"` after 3
    /// consecutive failures and clearing it on the next successful poll.
    /// Flushes any pending finalized epoch when `shutdown` is set.
    pub fn run_loop(
        &mut self,
        shutdown: Arc<AtomicBool>,
        poll_interval: Duration,
    ) -> Result<(), IngestError> {
        self.run_loop_with_sse(shutdown, poll_interval, None)
    }

    /// Continuous event-driven ingest loop driven by [`BeaconSseMailbox`] with
    /// automatic fallback to periodic REST polling when SSE is unavailable or stale.
    pub fn run_loop_with_sse(
        &mut self,
        shutdown: Arc<AtomicBool>,
        poll_interval: Duration,
        sse: Option<Arc<BeaconSseMailbox>>,
    ) -> Result<(), IngestError> {
        let mut last_fin_progress: Option<std::time::Instant> = None;
        let mut last_opt_progress: Option<std::time::Instant> = None;

        while !shutdown.load(Ordering::Relaxed) {
            let now_unix = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .ok()
                .map(|d| d.as_secs());

            let cycle_res = if let Some(ref mailbox) = sse {
                let batch = mailbox.drain();
                let fin_reconcile_dur = if batch.connected {
                    Duration::from_secs(96).max(poll_interval)
                } else {
                    poll_interval
                };
                let opt_reconcile_dur = if batch.connected {
                    Duration::from_secs(16).max(poll_interval)
                } else {
                    poll_interval
                };
                let reconcile_fin =
                    last_fin_progress.is_none_or(|t| t.elapsed() >= fin_reconcile_dur);
                let reconcile_opt =
                    last_opt_progress.is_none_or(|t| t.elapsed() >= opt_reconcile_dur);
                self.step_with_sse_inner(batch, reconcile_opt, reconcile_fin, now_unix)
            } else {
                self.drive_cycle(CycleInput::full_rest_poll(), now_unix)
            };

            let cycle_done_at = match cycle_res {
                Ok((report, rest_fin_ok, rest_opt_ok)) => {
                    let done_at = std::time::Instant::now();
                    if rest_fin_ok || report.finality_advanced {
                        last_fin_progress = Some(done_at);
                    }
                    if rest_opt_ok || report.optimistic_slot_advanced {
                        last_opt_progress = Some(done_at);
                    }
                    self.clear_degraded_if_needed();
                    tracing::debug!(
                        tip = report.tip_number,
                        finalized = report.finalized_number,
                        applied = report.applied_blocks,
                        reorged = report.reorged_blocks,
                        sse = self.sse_connected,
                        "ingest cycle completed"
                    );
                    done_at
                }
                Err(err) if err.is_fatal() => {
                    self.sse_connected = false;
                    self.state.update_health_metrics(|m| {
                        m.halted = true;
                        m.sse_connected = false;
                    });
                    tracing::error!(%err, "fatal ingest error; halting immediately");
                    return Err(err);
                }
                Err(err) => {
                    self.record_transient_error(&err);
                    std::time::Instant::now()
                }
            };

            if let Some(ref mailbox) = sse {
                let wait_dur = if mailbox.is_connected() && self.consecutive_transient_errors == 0 {
                    poll_interval.max(Duration::from_secs(12))
                } else {
                    poll_interval
                };
                if mailbox.wait_for_wake(wait_dur, &shutdown) {
                    // Zero added latency on normal slot wakeups; rate-floor only
                    // back-to-back event bursts arriving < 150 ms after a cycle.
                    let elapsed = cycle_done_at.elapsed();
                    if elapsed < Duration::from_millis(150) {
                        sleep_interruptible(&shutdown, Duration::from_millis(150) - elapsed);
                    }
                }
            } else {
                sleep_interruptible(&shutdown, poll_interval);
            }
        }

        // Graceful shutdown: flush any pending finalized blocks to S3.
        self.flush_pending_epoch()?;
        Ok(())
    }

    fn clear_degraded_if_needed(&mut self) {
        if self.consecutive_transient_errors > 0 {
            self.consecutive_transient_errors = 0;
            self.state.update_health_metrics(|m| {
                m.degraded = false;
            });
        }
    }

    fn record_transient_error(&mut self, err: &IngestError) {
        self.consecutive_transient_errors = self.consecutive_transient_errors.saturating_add(1);
        if matches!(err, IngestError::Store(_)) {
            self.s3_errors = self.s3_errors.saturating_add(1);
        }
        if self.consecutive_transient_errors >= TRANSIENT_DEGRADED_THRESHOLD {
            self.state.update_health_metrics(|m| {
                m.degraded = true;
            });
        }
        self.refresh_health_metrics();
        tracing::warn!(
            %err,
            consecutive_errors = self.consecutive_transient_errors,
            "transient ingest error; retrying"
        );
    }

    /// Sync beacon sync-committee period updates if `update_json`'s `signature_slot`
    /// lies in a later sync-committee period than `self.head.max_verifiable_period()`,
    /// chunking `fetch_updates` at <= 128 periods per call and caching both
    /// `/head/updates` and immutable per-period `/head/updates/<period>`.
    fn sync_period_updates_for(
        &mut self,
        update_json: &[u8],
        now_unix: Option<u64>,
    ) -> Result<(), IngestError> {
        let Some(sig_slot) = parse_signature_slot(update_json) else {
            return Ok(());
        };
        let target_period = sig_slot / SLOTS_PER_SYNC_COMMITTEE_PERIOD;
        let mut start = self.head.max_verifiable_period();
        if target_period <= start {
            return Ok(());
        }
        while start < target_period {
            let count = (target_period - start).min(128);
            let chunk_target = start.saturating_add(count);
            let updates = self.beacon.fetch_updates(start, count)?;
            self.head
                .apply_period_updates_json(&updates, chunk_target, now_unix)
                .map_err(IngestError::Head)?;
            let new_max = self.head.max_verifiable_period();
            if new_max < chunk_target {
                return Err(IngestError::Head(format!(
                    "sync period updates {start}..{chunk_target} did not advance max_verifiable_period (got {new_max})"
                )));
            }
            self.cache_period_updates(start, &updates);
            self.state.set_updates(updates);
            start = new_max;
        }
        Ok(())
    }

    /// Parse a Beacon API `updates` JSON array and populate immutable
    /// `/head/updates/<period>` entries on `NodeState`.
    fn cache_period_updates(&self, start_period: u64, updates_bytes: &Bytes) -> usize {
        let Ok(serde_json::Value::Array(elems)) = serde_json::from_slice(updates_bytes) else {
            return 0;
        };
        let mut count = 0usize;
        for (idx, elem) in elems.into_iter().enumerate() {
            let period = elem["data"]["attested_header"]["beacon"]["slot"]
                .as_str()
                .and_then(|s| s.parse::<u64>().ok())
                .map(|slot| slot / SLOTS_PER_SYNC_COMMITTEE_PERIOD)
                .unwrap_or_else(|| start_period.saturating_add(idx as u64));
            if let Ok(serialized) = serde_json::to_vec(&elem) {
                self.state.set_period_updates(period, Bytes::from(serialized));
                count += 1;
            }
        }
        count
    }

    /// Targeted speculative tip sync triggered by SSE `execution_payload`
    /// carrying `(target_slot, target_beacon_root, expected_el_hash)`.
    fn try_sync_speculative_target(
        &mut self,
        target_slot: u64,
        target_beacon_root: B256,
        expected_el_hash: B256,
        now_unix: Option<u64>,
        report: &mut PollReport,
    ) {
        let selected = self.head.selected();
        if selected.embedded.is_some() {
            return;
        }
        let view = self.state.snapshot();
        if !is_known_in_view(&view, selected.el_hash) {
            return;
        }
        let max_slot = selected
            .beacon_slot
            .saturating_add(MAX_SPECULATIVE_TIP_BLOCKS as u64);
        if target_slot < selected.beacon_slot || target_slot > max_slot {
            return;
        }
        if is_known_in_view(&view, expected_el_hash)
            || self.rejected_speculative_hashes.contains(&expected_el_hash)
        {
            return;
        }

        let env_bytes = match self.beacon.fetch_speculative_gloas_envelope(target_beacon_root) {
            Ok(Some(b)) => b,
            Ok(None) => {
                tracing::debug!(slot = target_slot, root = %target_beacon_root, "speculative SSE envelope not found");
                return;
            }
            Err(e) => {
                tracing::debug!(slot = target_slot, root = %target_beacon_root, error = %e, "speculative SSE envelope fetch failed");
                return;
            }
        };

        let head_env = match verify_unanchored_gloas_envelope(&env_bytes) {
            Ok(env) => env,
            Err(e) => {
                tracing::warn!(error = %e, "ignoring malformed speculative SSE envelope");
                return;
            }
        };
        if head_env.beacon_block_root != target_beacon_root
            || head_env.header.hash != expected_el_hash
        {
            tracing::debug!(
                expected_root = %target_beacon_root,
                actual_root = %head_env.beacon_block_root,
                expected_hash = %expected_el_hash,
                actual_hash = %head_env.header.hash,
                "ignoring speculative SSE envelope with mismatched root/hash"
            );
            return;
        }
        self.apply_speculative_envelope_to_view(
            &view,
            selected,
            env_bytes,
            head_env,
            now_unix,
            report,
        );
    }

    /// Best-effort speculative tip sync from `/eth/v1/beacon/execution_payload_envelopes/head`.
    ///
    /// - Never rolls back `self.head.selected().el_hash` or any finalized block.
    /// - Caps speculative extension strictly to `<= MAX_SPECULATIVE_TIP_BLOCKS` blocks
    ///   above `selected.el_hash`, each carrying `slot_number >= selected.beacon_slot`.
    /// - Never propagates errors to `poll_once`, so an invalid/corrupted unsigned
    ///   upstream envelope cannot halt or degrade the origin.
    fn try_sync_speculative_head(&mut self, now_unix: Option<u64>, report: &mut PollReport) {
        let selected = self.head.selected();
        if selected.embedded.is_some() {
            return;
        }
        let view = self.state.snapshot();
        if !is_known_in_view(&view, selected.el_hash) {
            return;
        }

        let head_bytes = match self.beacon.fetch_head_gloas_envelope() {
            Ok(Some(b)) => b,
            Ok(None) | Err(_) => return,
        };
        if self.last_head_envelope_bytes.as_ref() == Some(&head_bytes)
            && self.last_head_tip_hash == Some(view.tip_hash)
        {
            return;
        }

        let head_env = match verify_unanchored_gloas_envelope(&head_bytes) {
            Ok(env) => env,
            Err(e) => {
                tracing::warn!(error = %e, "ignoring malformed speculative head envelope");
                return;
            }
        };
        self.apply_speculative_envelope_to_view(
            &view,
            selected,
            head_bytes,
            head_env,
            now_unix,
            report,
        );
    }

    fn apply_speculative_envelope_to_view(
        &mut self,
        view: &ReadView,
        selected: ExecutionRef,
        head_bytes: Bytes,
        head_env: VerifiedEnvelope,
        now_unix: Option<u64>,
        report: &mut PollReport,
    ) {
        let head_hash = head_env.header.hash;
        if self.rejected_speculative_hashes.contains(&head_hash) {
            return;
        }
        let Some(head_slot) = head_env.header.slot_number else {
            return;
        };
        let max_slot = selected
            .beacon_slot
            .saturating_add(MAX_SPECULATIVE_TIP_BLOCKS as u64);
        if head_slot < selected.beacon_slot || head_slot > max_slot {
            return;
        }
        if let Some(now) = now_unix {
            if head_env.header.timestamp > now.saturating_add(24) {
                return;
            }
        }
        if is_known_in_view(view, head_hash) {
            self.last_head_envelope_bytes = Some(head_bytes);
            self.last_head_tip_hash = Some(view.tip_hash);
            return;
        }

        let mut chain_desc = vec![head_env];
        while !is_known_in_view(view, chain_desc.last().unwrap().header.parent_hash) {
            if chain_desc.len() >= MAX_SPECULATIVE_TIP_BLOCKS {
                tracing::debug!(
                    head_slot,
                    selected_slot = selected.beacon_slot,
                    "speculative head exceeds max_speculative_tip_blocks; waiting for optimistic_update"
                );
                return;
            }
            let tail = chain_desc.last().unwrap();
            let cur_beacon_root = tail.parent_beacon_block_root;
            let cur_el_hash = tail.header.parent_hash;
            if self.rejected_speculative_hashes.contains(&cur_el_hash) {
                return;
            }
            let parent_env = match self.resolve_verified_envelope(cur_beacon_root, cur_el_hash) {
                Ok(env) => env,
                Err(e) => {
                    tracing::debug!(error = %e, "could not walk speculative head back to known view");
                    return;
                }
            };
            if !parent_env
                .header
                .slot_number
                .is_some_and(|s| s >= selected.beacon_slot && s <= max_slot)
            {
                return;
            }
            chain_desc.push(parent_env);
        }

        let ancestor = chain_desc.last().unwrap().header.parent_hash;
        let Some(existing_above) = depth_above_selected(view, ancestor, selected.el_hash) else {
            // `ancestor` would reorg away `selected.el_hash` — refuse!
            return;
        };
        if existing_above + chain_desc.len() > MAX_SPECULATIVE_TIP_BLOCKS {
            return;
        }

        chain_desc.reverse();
        match self.apply_chain_to_tip_with_mode(&chain_desc, true) {
            Ok(applied) => {
                report.applied_blocks += applied.applied_blocks;
                report.reorged_blocks += applied.reorged_blocks;
                self.last_head_envelope_bytes = Some(head_bytes);
                self.last_head_tip_hash = Some(applied.tip_hash);
            }
            Err(e) => {
                if self.rejected_speculative_hashes.len() >= 32 {
                    self.rejected_speculative_hashes.pop_front();
                }
                self.rejected_speculative_hashes.push_back(head_hash);
                tracing::warn!(error = %e, %head_hash, "ignoring invalid speculative head chain");
            }
        }
    }

    fn refresh_health_metrics(&self) {
        let nvme_stats = self.backend.nvme().stats();
        let pacer_stats = self.backend.packs().pacer_stats();
        let committee_slot = self.head.beacon_slot();
        let committee_hash = self.head.selected().el_hash;
        let finalized_slot = self.head.finalized().beacon_slot;
        let view = self.state.snapshot();

        let (tip_hdr_slot, tip_timestamp, tip_parent_hash) =
            if let Some(top) = view.unfinalized.first() {
                let parsed = verify_rlp_header(&top.raw_header, top.hash).ok();
                (
                    parsed.as_ref().and_then(|h| h.slot_number),
                    parsed.as_ref().map_or(0, |h| h.timestamp),
                    top.parent_hash,
                )
            } else {
                let parsed = self
                    .state
                    .get_header(&view.tip_hash)
                    .ok()
                    .flatten()
                    .and_then(|raw| verify_rlp_header(&raw, view.tip_hash).ok());
                (
                    parsed.as_ref().and_then(|h| h.slot_number),
                    parsed.as_ref().map_or(0, |h| h.timestamp),
                    parsed.as_ref().map_or(B256::ZERO, |h| h.parent_hash),
                )
            };

        let tip_slot = tip_hdr_slot.unwrap_or(0).max(committee_slot);
        let lag_blocks = if is_known_in_view(&view, committee_hash) {
            self.state.mark_synced_at(committee_hash, std::time::Instant::now());
            0
        } else {
            committee_slot.saturating_sub(self.last_applied_slot)
        };
        let (store_gets, store_puts, store_errors) = self.backend.s3_stats().unwrap_or((0, 0, 0));
        let s3_gets = store_gets.max(pacer_stats.total_requests);
        let s3_puts = store_puts.max(self.s3_puts);
        let s3_errors = store_errors.max(self.s3_errors);
        let nvme_bytes = nvme_stats
            .pinned_bytes
            .saturating_add(nvme_stats.acct_lru_bytes)
            .saturating_add(nvme_stats.cold_stor_lru_bytes)
            .saturating_add(view.finalized.disk_index_bytes());
        let r2_bytes: u64 = self
            .backend
            .packs()
            .manifest()
            .active_packs
            .iter()
            .filter(|p| p.retired_at_epoch.is_none())
            .map(|p| p.total_bytes)
            .sum();

        self.state.update_health_metrics(|m| {
            m.tip_slot = tip_slot;
            m.finalized_slot = finalized_slot;
            m.committee_slot = committee_slot;
            m.committee_hash = committee_hash;
            m.lag_blocks = lag_blocks;
            m.pinned_contracts = nvme_stats.pinned_contracts;
            m.s3_gets = s3_gets;
            m.s3_puts = s3_puts;
            m.s3_errors = s3_errors;
            m.nvme_bytes = nvme_bytes;
            m.r2_bytes = r2_bytes;
            m.sse_connected = self.sse_connected;
        });

        self.state.set_latest_head(&LatestHead {
            slot: tip_hdr_slot.unwrap_or(committee_slot),
            number: view.tip_number,
            hash: view.tip_hash,
            parent_hash: tip_parent_hash,
            state_root: view.tip_state_root(),
            timestamp: tip_timestamp,
            committee_slot,
            committee_hash,
        });
    }
}

/// Returns `true` if every layer in `view.unfinalized` strictly newer than
/// `selected.el_hash` is a valid Gloas speculative block (`slot_number >= selected.beacon_slot`)
/// within `MAX_SPECULATIVE_TIP_BLOCKS`.
fn speculative_suffix_still_valid(view: &ReadView, selected: ExecutionRef) -> bool {
    if selected.embedded.is_some() {
        return false;
    }
    let above: &[Arc<BlockLayer>] = if selected.el_hash == view.finalized_hash {
        &view.unfinalized[..]
    } else if let Some(idx) = view.unfinalized.iter().position(|l| l.hash == selected.el_hash) {
        &view.unfinalized[..idx]
    } else {
        return false;
    };
    if above.is_empty() {
        return true;
    }
    if above.len() > MAX_SPECULATIVE_TIP_BLOCKS {
        return false;
    }
    above.iter().all(|l| {
        verify_rlp_header(&l.raw_header, l.hash)
            .ok()
            .and_then(|h| h.slot_number)
            .is_some_and(|s| s >= selected.beacon_slot)
    })
}

/// If `ancestor` is at or above `selected_hash` in `view`, returns `Some(depth)`
/// where `depth` is the number of blocks between `selected_hash` and `ancestor`
/// (`0` when `ancestor == selected_hash`). Returns `None` if reorging to
/// `ancestor` would drop `selected_hash`.
fn depth_above_selected(
    view: &ReadView,
    ancestor: B256,
    selected_hash: B256,
) -> Option<usize> {
    if ancestor == selected_hash {
        return Some(0);
    }
    if selected_hash == view.finalized_hash {
        let anc_idx = view.unfinalized.iter().position(|l| l.hash == ancestor)?;
        return Some(view.unfinalized.len() - anc_idx);
    }
    let sel_idx = view.unfinalized.iter().position(|l| l.hash == selected_hash)?;
    let anc_idx = view.unfinalized.iter().position(|l| l.hash == ancestor)?;
    // `view.unfinalized` is newest-first: `anc_idx < sel_idx` means `ancestor` is newer than `selected_hash`.
    if anc_idx < sel_idx {
        Some(sel_idx - anc_idx)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy)]
struct LightBlockMeta {
    slot: u64,
    beacon_block_root: B256,
    parent_beacon_block_root: B256,
    el_hash: B256,
    parent_hash: B256,
    number: u64,
}

impl LightBlockMeta {
    fn from_verified(verified: VerifiedEnvelope) -> Self {
        Self {
            slot: verified.header.slot_number.unwrap_or(0),
            beacon_block_root: verified.beacon_block_root,
            parent_beacon_block_root: verified.parent_beacon_block_root,
            el_hash: verified.header.hash,
            parent_hash: verified.header.parent_hash,
            number: verified.header.number,
        }
    }
}

#[derive(Default)]
struct ForwardCatchupReport {
    applied_blocks: usize,
    reorged_blocks: usize,
    last_flush: Option<EpochFlushReport>,
    last_rebalance: Option<RebalanceReport>,
}

fn verify_envelope_bal_hash(env: &VerifiedEnvelope) -> Result<B256, IngestError> {
    let actual_bal_hash = keccak256(&env.raw_bal);
    let Some(expected_bal_hash) = env.header.block_access_list_hash else {
        return Err(IngestError::BalHashMismatch {
            block_number: env.header.number,
            block_hash: env.header.hash,
            expected: None,
            actual: actual_bal_hash,
        });
    };
    if actual_bal_hash != expected_bal_hash {
        return Err(IngestError::BalHashMismatch {
            block_number: env.header.number,
            block_hash: env.header.hash,
            expected: Some(expected_bal_hash),
            actual: actual_bal_hash,
        });
    }
    Ok(expected_bal_hash)
}

fn parse_envelope_block_hash(env_bytes: &[u8]) -> Result<B256, IngestError> {
    let v: serde_json::Value = serde_json::from_slice(env_bytes)
        .map_err(|e| IngestError::Beacon(format!("envelope json: {e}")))?;
    let hash_str = v["data"]["message"]["payload"]["block_hash"]
        .as_str()
        .ok_or_else(|| {
            IngestError::Beacon("envelope json missing data.message.payload.block_hash".into())
        })?;
    hash_str
        .parse::<B256>()
        .map_err(|e| IngestError::Beacon(format!("envelope bad block_hash: {e}")))
}

fn is_known_in_view(view: &ReadView, hash: B256) -> bool {
    if hash == view.finalized_hash || hash == view.tip_hash {
        return true;
    }
    view.unfinalized.iter().any(|l| l.hash == hash)
}

fn find_block_number_in_view(view: &ReadView, hash: B256) -> Option<u64> {
    if hash == view.finalized_hash {
        return Some(view.finalized_number);
    }
    view.unfinalized
        .iter()
        .find(|l| l.hash == hash)
        .map(|l| l.number)
}

#[derive(Default)]
struct CycleInput {
    cold_start: bool,
    has_sse_events: bool,
    poll_finality_rest: bool,
    poll_optimistic_rest: bool,
    poll_speculative_head_rest: bool,
    sse_finality: Option<Bytes>,
    sse_optimistic: Option<Bytes>,
    sse_tip_target: Option<(u64, B256, B256)>,
}

impl CycleInput {
    fn full_rest_poll() -> Self {
        Self {
            cold_start: true,
            has_sse_events: false,
            poll_finality_rest: true,
            poll_optimistic_rest: true,
            poll_speculative_head_rest: true,
            sse_finality: None,
            sse_optimistic: None,
            sse_tip_target: None,
        }
    }
}

fn parse_signature_slot(json: &[u8]) -> Option<u64> {
    let v: serde_json::Value = serde_json::from_slice(json).ok()?;
    parse_json_u64(&v["data"]["signature_slot"])
}

fn parse_optimistic_attested_slot(json: &[u8]) -> Option<u64> {
    let v: serde_json::Value = serde_json::from_slice(json).ok()?;
    parse_json_u64(&v["data"]["attested_header"]["beacon"]["slot"])
}

fn parse_finalized_slot(json: &[u8]) -> Option<u64> {
    let v: serde_json::Value = serde_json::from_slice(json).ok()?;
    parse_json_u64(&v["data"]["finalized_header"]["beacon"]["slot"])
}

// ============================================================================
// 7. Offline Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_counting_alloc_tracks_live_bytes_by_size_class() {
        use std::alloc::{GlobalAlloc, Layout};
        assert_eq!((size_class(0), size_class(1), size_class(1023), size_class(1024)), (0, 1, 10, 11));
        assert_eq!(size_class(usize::MAX), LIVE_BYTES.len() - 1);

        // The test binary does not install the allocator, so only this test moves the counters.
        let (small, big) = (5usize << 20, 9usize << 20);
        let live = |size: usize| {
            let k = size_class(size);
            (LIVE_BYTES[k].load(Ordering::Relaxed), LIVE_COUNT[k].load(Ordering::Relaxed))
        };
        let a = SizeCountingAlloc;
        let layout = Layout::from_size_align(small, 8).unwrap();
        // SAFETY: the block is allocated, grown and freed with matching layouts.
        unsafe {
            let p = a.alloc(layout);
            assert!(!p.is_null());
            assert_eq!(live(small), (small, 1));
            let q = a.realloc(p, layout, big);
            assert!(!q.is_null());
            assert_eq!((live(small), live(big)), ((0, 0), (big, 1)));
            assert_eq!(heap_by_size(), "16M:9x1");
            a.dealloc(q, Layout::from_size_align(big, 8).unwrap());
        }
        assert_eq!((live(small), live(big)), ((0, 0), (0, 0)));
    }
    use crate::nvme::NvmeTier;
    use crate::packs::PackStore;
    use crate::store::MemObjectStore;
    use alloy_eip7928::{
        BalanceChange, BlockAccessIndex, CodeChange, NonceChange, SlotChanges, StorageChange,
    };
    use alloy_primitives::{fixed_bytes, Address, B64, U256};
    use alloy_rlp::{Encodable, Header as RlpHeader};
    use alloy_trie::TrieAccount;
    use sha2::{Digest, Sha256};
    use tempfile::tempdir;

    const EMPTY_OMMERS_HASH: B256 =
        fixed_bytes!("1dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347");

    fn encode_bal(accounts: &[AccountChanges]) -> Vec<u8> {
        let mut out = Vec::new();
        alloy_rlp::encode_list(accounts, &mut out);
        out
    }

    fn bai(i: u64) -> BlockAccessIndex {
        BlockAccessIndex(i)
    }

    fn build_gloas_envelope_json(
        number: u64,
        parent_hash: B256,
        state_root: B256,
        slot_number: u64,
        raw_bal: &[u8],
        beacon_block_root: B256,
        parent_beacon_block_root: B256,
    ) -> (B256, Bytes, VerifiedEnvelope) {
        let bal_hash = keccak256(raw_bal);
        let requests_hash = B256::from_slice(&Sha256::new().finalize());
        let logs_bloom = [0u8; 256];
        let extra_data: &[u8] = b"ethlight-test";

        let mut payload = Vec::with_capacity(640);
        parent_hash.encode(&mut payload);
        EMPTY_OMMERS_HASH.encode(&mut payload);
        Address::ZERO.encode(&mut payload);
        state_root.encode(&mut payload);
        EMPTY_ROOT_HASH.encode(&mut payload);
        EMPTY_ROOT_HASH.encode(&mut payload);
        logs_bloom.as_slice().encode(&mut payload);
        U256::ZERO.encode(&mut payload);
        number.encode(&mut payload);
        30_000_000u64.encode(&mut payload);
        21_000u64.encode(&mut payload);
        (1_700_000_000u64 + number * 12).encode(&mut payload);
        extra_data.encode(&mut payload);
        B256::ZERO.encode(&mut payload);
        B64::ZERO.encode(&mut payload);
        U256::from(1_000_000_000u64).encode(&mut payload);
        EMPTY_ROOT_HASH.encode(&mut payload);
        0u64.encode(&mut payload);
        0u64.encode(&mut payload);
        parent_beacon_block_root.encode(&mut payload);
        requests_hash.encode(&mut payload);
        bal_hash.encode(&mut payload);
        slot_number.encode(&mut payload);

        let mut rlp = Vec::with_capacity(payload.len() + 4);
        RlpHeader { list: true, payload_length: payload.len() }.encode(&mut rlp);
        rlp.extend_from_slice(&payload);
        let block_hash = keccak256(&rlp);

        let json = serde_json::json!({
            "data": {
                "message": {
                    "payload": {
                        "parent_hash": format!("{parent_hash:#x}"),
                        "fee_recipient": format!("{:#x}", Address::ZERO),
                        "state_root": format!("{state_root:#x}"),
                        "receipts_root": format!("{EMPTY_ROOT_HASH:#x}"),
                        "logs_bloom": format!("0x{}", hex::encode(logs_bloom)),
                        "prev_randao": format!("{:#x}", B256::ZERO),
                        "block_number": number.to_string(),
                        "gas_limit": "30000000",
                        "gas_used": "21000",
                        "timestamp": (1_700_000_000u64 + number * 12).to_string(),
                        "extra_data": format!("0x{}", hex::encode(extra_data)),
                        "base_fee_per_gas": "1000000000",
                        "block_hash": format!("{block_hash:#x}"),
                        "transactions": [],
                        "withdrawals": [],
                        "blob_gas_used": "0",
                        "excess_blob_gas": "0",
                        "block_access_list": format!("0x{}", hex::encode(raw_bal)),
                        "slot_number": slot_number.to_string()
                    },
                    "execution_requests": {},
                    "beacon_block_root": format!("{beacon_block_root:#x}"),
                    "parent_beacon_block_root": format!("{parent_beacon_block_root:#x}")
                }
            }
        });
        let json_bytes = Bytes::from(serde_json::to_vec(&json).unwrap());
        let verified = verify_gloas_envelope(&json_bytes, block_hash).unwrap();
        (block_hash, json_bytes, verified)
    }

    fn test_config(epoch_flush_blocks: u64) -> OriginConfig {
        let mut cfg = OriginConfig::default();
        cfg.nvme.pin_budget_gib = 0.01;
        cfg.nvme.acct_lru_gib = 0.01;
        cfg.nvme.cold_stor_lru_gib = 0.01;
        cfg.nvme.pin_promote_min_misses = 2.0;
        cfg.packs.epoch_flush_blocks = epoch_flush_blocks;
        cfg.packs.checkpoint_every_epochs = 1;
        cfg.packs.gc_min_pack_mib = 0;
        cfg.s3.max_in_flight = 8;
        cfg.state.retention_blocks = 256;
        cfg
    }

    fn genesis_view(genesis_hash: B256) -> ReadView {
        let mut snap = FinalizedSnapshot::empty_authoritative();
        snap.finalized_number = 0;
        snap.finalized_hash = genesis_hash;
        snap.finalized_state_root = EMPTY_ROOT_HASH;
        ReadView::from_snapshot(Arc::new(snap))
    }

    #[derive(Default, Clone)]
    struct RefState {
        accounts: HashMap<Nibbles, Vec<u8>>,
        storage: HashMap<(B256, Nibbles), Vec<u8>>,
        root: B256,
    }

    impl crate::trie_upd::StateReader for RefState {
        fn get_account_node(&self, path: &Nibbles, hash: &B256) -> Result<Option<Vec<u8>>, String> {
            Ok(self.accounts.get(path).filter(|n| keccak256(n) == *hash).cloned())
        }

        fn get_storage_node(
            &self,
            owner: &B256,
            path: &Nibbles,
            hash: &B256,
        ) -> Result<Option<Vec<u8>>, String> {
            Ok(self.storage.get(&(*owner, *path)).filter(|n| keccak256(n) == *hash).cloned())
        }
    }

    impl RefState {
        fn new() -> Self {
            Self { accounts: HashMap::new(), storage: HashMap::new(), root: EMPTY_ROOT_HASH }
        }

        fn apply(&mut self, bal: &[AccountChanges]) -> B256 {
            let t = apply_parsed_bal(self, self.root, bal).unwrap();
            for (p, _) in &t.account_delta.deleted {
                self.accounts.remove(p);
            }
            for (p, _, rlp) in &t.account_delta.written {
                self.accounts.insert(*p, rlp.to_vec());
            }
            for (&owner, delta) in &t.storage_deltas {
                for (p, _) in &delta.deleted {
                    self.storage.remove(&(owner, *p));
                }
                for (p, _, rlp) in &delta.written {
                    self.storage.insert((owner, *p), rlp.to_vec());
                }
            }
            self.root = t.new_state_root;
            self.root
        }
    }

    struct MockHeadTracker {
        period: u64,
        beacon_slot: u64,
        selected: ExecutionRef,
        finalized: ExecutionRef,
    }

    impl MockHeadTracker {
        fn new(initial_el: B256, initial_slot: u64, initial_beacon_root: B256) -> Self {
            let r = ExecutionRef {
                beacon_slot: initial_slot,
                beacon_parent_root: initial_beacon_root,
                el_hash: initial_el,
                embedded: None,
            };
            Self {
                period: initial_slot / SLOTS_PER_SYNC_COMMITTEE_PERIOD,
                beacon_slot: initial_slot,
                selected: r,
                finalized: r,
            }
        }

        fn encode_finality(
            fin_slot: u64,
            fin_beacon_parent: B256,
            fin_el: B256,
            att_slot: u64,
            att_beacon_parent: B256,
            att_el: B256,
        ) -> Bytes {
            let v = serde_json::json!({
                "data": {
                    "signature_slot": (att_slot + 1).to_string(),
                    "finalized_header": {
                        "beacon": {
                            "slot": fin_slot.to_string(),
                            "parent_root": format!("{fin_beacon_parent:#x}")
                        },
                        "el_hash": format!("{fin_el:#x}")
                    },
                    "attested_header": {
                        "beacon": {
                            "slot": att_slot.to_string(),
                            "parent_root": format!("{att_beacon_parent:#x}")
                        },
                        "el_hash": format!("{att_el:#x}")
                    }
                }
            });
            Bytes::from(serde_json::to_vec(&v).unwrap())
        }

        fn encode_optimistic(slot: u64, beacon_parent: B256, el_hash: B256) -> Bytes {
            let v = serde_json::json!({
                "data": {
                    "signature_slot": (slot + 1).to_string(),
                    "attested_header": {
                        "beacon": {
                            "slot": slot.to_string(),
                            "parent_root": format!("{beacon_parent:#x}")
                        },
                        "el_hash": format!("{el_hash:#x}")
                    }
                }
            });
            Bytes::from(serde_json::to_vec(&v).unwrap())
        }
    }

    impl HeadTracker for MockHeadTracker {
        fn current_period(&self) -> u64 {
            self.period
        }
        fn beacon_slot(&self) -> u64 {
            self.beacon_slot
        }
        fn selected(&self) -> ExecutionRef {
            self.selected
        }
        fn finalized(&self) -> ExecutionRef {
            self.finalized
        }

        fn apply_period_updates_json(
            &mut self,
            _updates_json: &[u8],
            target_period: u64,
            _now_unix: Option<u64>,
        ) -> Result<(), String> {
            self.period = target_period;
            Ok(())
        }

        fn apply_finality_update(
            &mut self,
            finality_json: &[u8],
            _now_unix: Option<u64>,
        ) -> Result<HeadFinalityAdvance, String> {
            let v: serde_json::Value =
                serde_json::from_slice(finality_json).map_err(|e| e.to_string())?;
            let fin_slot: u64 = v["data"]["finalized_header"]["beacon"]["slot"]
                .as_str()
                .ok_or("missing fin slot")?
                .parse()
                .map_err(|e: std::num::ParseIntError| e.to_string())?;
            let fin_parent: B256 = v["data"]["finalized_header"]["beacon"]["parent_root"]
                .as_str()
                .ok_or("missing fin parent")?
                .parse()
                .map_err(|e: alloy_primitives::hex::FromHexError| e.to_string())?;
            let fin_el: B256 = v["data"]["finalized_header"]["el_hash"]
                .as_str()
                .ok_or("missing fin el")?
                .parse()
                .map_err(|e: alloy_primitives::hex::FromHexError| e.to_string())?;

            let att_slot: u64 = v["data"]["attested_header"]["beacon"]["slot"]
                .as_str()
                .ok_or("missing att slot")?
                .parse()
                .map_err(|e: std::num::ParseIntError| e.to_string())?;
            let att_parent: B256 = v["data"]["attested_header"]["beacon"]["parent_root"]
                .as_str()
                .ok_or("missing att parent")?
                .parse()
                .map_err(|e: alloy_primitives::hex::FromHexError| e.to_string())?;
            let att_el: B256 = v["data"]["attested_header"]["el_hash"]
                .as_str()
                .ok_or("missing att el")?
                .parse()
                .map_err(|e: alloy_primitives::hex::FromHexError| e.to_string())?;

            let fin_ref = ExecutionRef {
                beacon_slot: fin_slot,
                beacon_parent_root: fin_parent,
                el_hash: fin_el,
                embedded: None,
            };
            let att_ref = ExecutionRef {
                beacon_slot: att_slot,
                beacon_parent_root: att_parent,
                el_hash: att_el,
                embedded: None,
            };
            let finalized_advanced = fin_slot > self.finalized.beacon_slot;
            self.finalized = fin_ref;
            if att_slot > self.beacon_slot {
                self.beacon_slot = att_slot;
                self.selected = att_ref;
            }
            Ok(HeadFinalityAdvance {
                finalized: fin_ref,
                attested: att_ref,
                participants: 500,
                signed_at: 1_700_000_000,
                finalized_advanced,
            })
        }

        fn apply_optimistic_update(
            &mut self,
            optimistic_json: &[u8],
            _now_unix: Option<u64>,
        ) -> Result<HeadOptimisticAdvance, String> {
            let v: serde_json::Value =
                serde_json::from_slice(optimistic_json).map_err(|e| e.to_string())?;
            let slot: u64 = v["data"]["attested_header"]["beacon"]["slot"]
                .as_str()
                .ok_or("missing opt slot")?
                .parse()
                .map_err(|e: std::num::ParseIntError| e.to_string())?;
            let parent: B256 = v["data"]["attested_header"]["beacon"]["parent_root"]
                .as_str()
                .ok_or("missing opt parent")?
                .parse()
                .map_err(|e: alloy_primitives::hex::FromHexError| e.to_string())?;
            let el: B256 = v["data"]["attested_header"]["el_hash"]
                .as_str()
                .ok_or("missing opt el")?
                .parse()
                .map_err(|e: alloy_primitives::hex::FromHexError| e.to_string())?;
            let el_changed = el != self.selected.el_hash;
            let skipped = slot.saturating_sub(self.beacon_slot).saturating_sub(1);
            let exec = ExecutionRef {
                beacon_slot: slot,
                beacon_parent_root: parent,
                el_hash: el,
                embedded: None,
            };
            self.beacon_slot = slot;
            self.selected = exec;
            Ok(HeadOptimisticAdvance {
                exec,
                participants: 500,
                signed_at: 1_700_000_000,
                el_changed,
                skipped_slots: skipped,
            })
        }
    }

    #[derive(Default)]
    struct MockBeaconInner {
        finality: Bytes,
        optimistic: Bytes,
        head_envelope: Option<Bytes>,
        envelopes: HashMap<B256, Bytes>,
        parents: HashMap<B256, B256>,
        slot_roots: HashMap<u64, B256>,
        period_updates: HashMap<u64, serde_json::Value>,
        transient_failures_left: usize,
        finality_fetches: usize,
        optimistic_fetches: usize,
        head_envelope_fetches: usize,
        envelope_fetches: usize,
    }

    #[derive(Clone, Default)]
    struct MockBeaconSource {
        inner: Arc<Mutex<MockBeaconInner>>,
    }

    impl MockBeaconSource {
        fn set_heads(&self, finality: Bytes, optimistic: Bytes) {
            let mut g = self.inner.lock();
            g.finality = finality;
            g.optimistic = optimistic;
        }

        fn set_head_envelope(&self, env: Option<Bytes>) {
            self.inner.lock().head_envelope = env;
        }

        fn insert_envelope(&self, beacon_root: B256, parent_beacon_root: B256, json: Bytes) {
            let mut g = self.inner.lock();
            g.envelopes.insert(beacon_root, json);
            g.parents.insert(beacon_root, parent_beacon_root);
        }

        fn insert_envelope_at_slot(
            &self,
            slot: u64,
            beacon_root: B256,
            parent_beacon_root: B256,
            json: Bytes,
        ) {
            let mut g = self.inner.lock();
            g.slot_roots.insert(slot, beacon_root);
            g.envelopes.insert(beacon_root, json);
            g.parents.insert(beacon_root, parent_beacon_root);
        }

        fn insert_empty_slot(&self, beacon_root: B256, parent_beacon_root: B256) {
            self.inner.lock().parents.insert(beacon_root, parent_beacon_root);
        }

        fn insert_empty_slot_at(&self, slot: u64, beacon_root: B256, parent_beacon_root: B256) {
            let mut g = self.inner.lock();
            g.slot_roots.insert(slot, beacon_root);
            g.parents.insert(beacon_root, parent_beacon_root);
        }

        fn insert_period_update(&self, period: u64, value: serde_json::Value) {
            self.inner.lock().period_updates.insert(period, value);
        }

        fn inject_transient_failures(&self, count: usize) {
            self.inner.lock().transient_failures_left = count;
        }
    }

    impl BeaconSource for MockBeaconSource {
        fn fetch_bootstrap(&self, _checkpoint: B256) -> Result<Bytes, IngestError> {
            Ok(Bytes::from_static(b"{}"))
        }

        fn fetch_updates(&self, start_period: u64, count: u64) -> Result<Bytes, IngestError> {
            let g = self.inner.lock();
            let mut arr = Vec::new();
            for p in start_period..start_period.saturating_add(count) {
                if let Some(v) = g.period_updates.get(&p) {
                    arr.push(v.clone());
                }
            }
            Ok(Bytes::from(serde_json::to_vec(&arr).unwrap()))
        }

        fn fetch_finality_update(&self) -> Result<Bytes, IngestError> {
            let mut g = self.inner.lock();
            g.finality_fetches += 1;
            if g.transient_failures_left > 0 {
                g.transient_failures_left -= 1;
                return Err(IngestError::Beacon("simulated 502 bad gateway".into()));
            }
            Ok(g.finality.clone())
        }

        fn fetch_optimistic_update(&self) -> Result<Bytes, IngestError> {
            let mut g = self.inner.lock();
            g.optimistic_fetches += 1;
            Ok(g.optimistic.clone())
        }

        fn fetch_gloas_envelope(&self, block_root: B256) -> Result<Option<Bytes>, IngestError> {
            let mut g = self.inner.lock();
            g.envelope_fetches += 1;
            Ok(g.envelopes.get(&block_root).cloned())
        }

        fn fetch_head_gloas_envelope(&self) -> Result<Option<Bytes>, IngestError> {
            let mut g = self.inner.lock();
            g.head_envelope_fetches += 1;
            Ok(g.head_envelope.clone())
        }

        fn fetch_parent_beacon_root(&self, block_root: B256) -> Result<Option<B256>, IngestError> {
            Ok(self.inner.lock().parents.get(&block_root).copied())
        }

        fn fetch_beacon_root_at_slot(&self, slot: u64) -> Result<Option<B256>, IngestError> {
            Ok(self.inner.lock().slot_roots.get(&slot).copied())
        }
    }

    fn verify_account_via_tiles<B: FinalizedBackend>(
        state: &NodeState<B>,
        root: B256,
        addr: Address,
    ) -> Option<TrieAccount> {
        let src = state.tile_source(None);
        let owner = keccak256(addr);
        let key = Nibbles::unpack(owner);
        let mut cache = ethlight_tile::Cache::default();
        let outcome = ethlight_tile::read(root, &key, &mut cache, ethlight_tile::MAX_TILE, |p, h| {
            let tile = ethlight_tile::build(&src, *p, *h, ethlight_tile::MAX_TILE).ok()?;
            let encoded = tile.encode();
            ethlight_tile::check(h, &encoded, ethlight_tile::MAX_TILE).ok()?;
            Some(encoded)
        })
        .unwrap();
        match outcome {
            ethlight_tile::Outcome::Present(rlp) => Some(TrieAccount::decode(&mut &rlp[..]).unwrap()),
            ethlight_tile::Outcome::Absent => None,
            ethlight_tile::Outcome::Missing(p, h) => panic!("missing tile node {p:?} {h:#x}"),
        }
    }

    fn verify_storage_via_tiles<B: FinalizedBackend>(
        state: &NodeState<B>,
        owner: B256,
        storage_root: B256,
        slot: U256,
    ) -> Option<U256> {
        let src = state.tile_source(Some(owner));
        let hslot = keccak256(B256::from(slot));
        let key = Nibbles::unpack(hslot);
        let mut cache = ethlight_tile::Cache::default();
        let outcome = ethlight_tile::read(
            storage_root,
            &key,
            &mut cache,
            ethlight_tile::MAX_TILE,
            |p, h| {
                let tile = ethlight_tile::build(&src, *p, *h, ethlight_tile::MAX_TILE).ok()?;
                let encoded = tile.encode();
                ethlight_tile::check(h, &encoded, ethlight_tile::MAX_TILE).ok()?;
                Some(encoded)
            },
        )
        .unwrap();
        match outcome {
            ethlight_tile::Outcome::Present(rlp) => Some(U256::decode(&mut &rlp[..]).unwrap()),
            ethlight_tile::Outcome::Absent => None,
            ethlight_tile::Outcome::Missing(p, h) => panic!("missing storage tile {p:?} {h:#x}"),
        }
    }

    fn find_two_addrs_sharing_8_nibbles() -> ((Address, B256), (Address, B256)) {
        let mut seen: HashMap<[u8; 4], (Address, B256)> = HashMap::with_capacity(100_000);
        for i in 1u64..1_000_000 {
            let mut raw = [0u8; 20];
            raw[12..20].copy_from_slice(&i.to_be_bytes());
            let a = Address::from(raw);
            let h = keccak256(a);
            let key: [u8; 4] = h[0..4].try_into().unwrap();
            if let Some(&prev) = seen.get(&key) {
                if prev.0 != a {
                    return (prev, (a, h));
                }
            }
            seen.insert(key, (a, h));
        }
        unreachable!("birthday collision on 4 bytes always succeeds well before 1M");
    }

    // ------------------------------------------------------------------------
    // Test 1: Multi-block ingestion via apply_verified_envelope + poll_once + tiles
    // ------------------------------------------------------------------------

    #[test]
    fn multi_block_ingest_via_envelope_and_poll_once_verifies_tiles() {
        let dir = tempdir().unwrap();
        let cfg = test_config(4);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let genesis_beacon = B256::repeat_byte(0xa0);
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, 100, genesis_beacon);

        let mut ingestor =
            Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon.clone(), cfg);
        let mut ref_state = RefState::new();

        let alice = Address::repeat_byte(0x11);
        let contract = Address::repeat_byte(0x22);
        let code = Bytes::from_static(&[0x60, 0x00, 0x60, 0x00, 0xf3]);

        let bal1 = vec![
            AccountChanges {
                address: alice,
                balance_changes: vec![BalanceChange::new(bai(1), U256::from(1_000))],
                nonce_changes: vec![NonceChange::new(bai(1), 1)],
                ..Default::default()
            },
            AccountChanges {
                address: contract,
                nonce_changes: vec![NonceChange::new(bai(2), 1)],
                code_changes: vec![CodeChange::new(bai(2), code.clone())],
                storage_changes: vec![SlotChanges::new(
                    U256::from(7),
                    vec![StorageChange::new(bai(2), U256::from(42))],
                )],
                ..Default::default()
            },
        ];
        let root1 = ref_state.apply(&bal1);
        let raw_bal1 = encode_bal(&bal1);
        let b1_beacon = B256::repeat_byte(0xa1);
        let (h1, env1_json, env1) =
            build_gloas_envelope_json(1, genesis_hash, root1, 101, &raw_bal1, b1_beacon, genesis_beacon);
        beacon.insert_envelope(b1_beacon, genesis_beacon, env1_json);

        let rep1 = ingestor.apply_verified_envelope(&env1).unwrap();
        assert_eq!(rep1.block_number, 1);
        assert_eq!(rep1.state_root, root1);

        let bal2 = vec![AccountChanges {
            address: contract,
            storage_changes: vec![SlotChanges::new(
                U256::from(7),
                vec![StorageChange::new(bai(1), U256::from(99))],
            )],
            ..Default::default()
        }];
        let root2 = ref_state.apply(&bal2);
        let raw_bal2 = encode_bal(&bal2);
        let b2_beacon = B256::repeat_byte(0xa2);
        let (h2, env2_json, _) =
            build_gloas_envelope_json(2, h1, root2, 102, &raw_bal2, b2_beacon, b1_beacon);
        beacon.insert_envelope(b2_beacon, b1_beacon, env2_json);

        let empty_beacon = B256::repeat_byte(0xee);
        beacon.insert_empty_slot(empty_beacon, b2_beacon);

        let bal3 = vec![AccountChanges {
            address: alice,
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(2_500))],
            nonce_changes: vec![NonceChange::new(bai(1), 2)],
            ..Default::default()
        }];
        let root3 = ref_state.apply(&bal3);
        let raw_bal3 = encode_bal(&bal3);
        let b3_beacon = B256::repeat_byte(0xa3);
        let (h3, env3_json, _) =
            build_gloas_envelope_json(3, h2, root3, 104, &raw_bal3, b3_beacon, empty_beacon);
        beacon.insert_envelope(b3_beacon, empty_beacon, env3_json);

        let tip_beacon = B256::repeat_byte(0xa4);
        beacon.insert_empty_slot(tip_beacon, b3_beacon);

        let fin_json =
            MockHeadTracker::encode_finality(100, genesis_beacon, genesis_hash, 105, tip_beacon, h3);
        let opt_json = MockHeadTracker::encode_optimistic(105, tip_beacon, h3);
        beacon.set_heads(fin_json.clone(), opt_json.clone());

        let poll = ingestor.poll_once(None).unwrap();
        assert_eq!(poll.applied_blocks, 2);
        assert_eq!(poll.reorged_blocks, 0);
        assert_eq!(poll.tip_number, 3);
        assert_eq!(poll.tip_hash, h3);

        assert_eq!(state.head_files.read().finality.as_ref(), Some(&fin_json));
        assert_eq!(state.head_files.read().optimistic.as_ref(), Some(&opt_json));

        let alice_acct = verify_account_via_tiles(&state, root3, alice).unwrap();
        assert_eq!(alice_acct.balance, U256::from(2_500));
        assert_eq!(alice_acct.nonce, 2);

        let contract_acct = verify_account_via_tiles(&state, root3, contract).unwrap();
        assert_eq!(contract_acct.code_hash, keccak256(&code));
        assert_eq!(
            verify_storage_via_tiles(&state, keccak256(contract), contract_acct.storage_root, U256::from(7)),
            Some(U256::from(99))
        );
        assert_eq!(state.get_bytecode(&keccak256(&code)).unwrap(), Some(code));
        assert!(state.get_header(&h3).unwrap().is_some());
        assert_eq!(state.get_bal(&keccak256(&raw_bal3)).unwrap(), Some(Bytes::from(raw_bal3)));

        let health = state.health_status();
        assert_eq!(health.tip_block, 3);
        assert_eq!(health.tip_slot, 105);
        assert_eq!(health.lag_blocks, 0);
    }

    // ------------------------------------------------------------------------
    // Test 2: Hard state_root & BAL hash mismatches halt & leave state untouched
    // ------------------------------------------------------------------------

    #[test]
    fn hard_state_root_mismatch_halts_and_leaves_state_unchanged() {
        let dir = tempdir().unwrap();
        let cfg = test_config(4);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, 100, B256::ZERO);
        let mut ingestor = Ingestor::new(head, backend, Arc::clone(&state), beacon, cfg);

        let snap_before = state.snapshot();

        let bal = vec![AccountChanges {
            address: Address::repeat_byte(0x42),
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(500))],
            ..Default::default()
        }];
        let raw_bal = encode_bal(&bal);
        let wrong_root = B256::repeat_byte(0xde);
        let (_, _, mut env) = build_gloas_envelope_json(
            1,
            genesis_hash,
            wrong_root,
            101,
            &raw_bal,
            B256::repeat_byte(0xb1),
            B256::ZERO,
        );

        let err = ingestor.apply_verified_envelope(&env).unwrap_err();
        assert!(err.is_fatal());
        match err {
            IngestError::StateRootMismatch { block_number, expected, computed, .. } => {
                assert_eq!(block_number, 1);
                assert_eq!(expected, wrong_root);
                assert_ne!(computed, wrong_root);
            }
            other => panic!("expected StateRootMismatch, got {other:?}"),
        }

        let snap_after = state.snapshot();
        assert_eq!(snap_after.tip_number, snap_before.tip_number);
        assert_eq!(snap_after.tip_hash, snap_before.tip_hash);
        assert_eq!(snap_after.tip_state_root(), snap_before.tip_state_root());
        assert_eq!(snap_after.unfinalized.len(), 0);

        // Tampering raw_bal triggers fatal BalHashMismatch before touching state!
        env.raw_bal.push(0x00);
        let bal_err = ingestor.apply_verified_envelope(&env).unwrap_err();
        assert!(bal_err.is_fatal());
        assert!(matches!(bal_err, IngestError::BalHashMismatch { block_number: 1, .. }));
        assert_eq!(state.snapshot().tip_number, 0);

        // Verify fatal classification for PostCommitState & BehindFinalized too.
        assert!(IngestError::PostCommitState("diverged".into()).is_fatal());
        assert!(IngestError::BehindFinalized("reorg".into()).is_fatal());
        assert!(!IngestError::Beacon("502".into()).is_fatal());
    }

    // ------------------------------------------------------------------------
    // Test 3: Unfinalized reorg replays new canonical chain
    // ------------------------------------------------------------------------

    #[test]
    fn unfinalized_reorg_replays_new_canonical_chain() {
        let dir = tempdir().unwrap();
        let cfg = test_config(10);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let genesis_beacon = B256::repeat_byte(0xc0);
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, 200, genesis_beacon);
        let mut ingestor = Ingestor::new(head, backend, Arc::clone(&state), beacon.clone(), cfg);

        let alice = Address::repeat_byte(0x11);
        let bob = Address::repeat_byte(0x22);

        let mut ref_b1 = RefState::new();
        let bal1 = vec![AccountChanges {
            address: alice,
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(100))],
            ..Default::default()
        }];
        let root1 = ref_b1.apply(&bal1);
        let b1_beacon = B256::repeat_byte(0xc1);
        let (h1, j1, env1) = build_gloas_envelope_json(
            1,
            genesis_hash,
            root1,
            201,
            &encode_bal(&bal1),
            b1_beacon,
            genesis_beacon,
        );
        beacon.insert_envelope(b1_beacon, genesis_beacon, j1);
        ingestor.apply_verified_envelope(&env1).unwrap();

        // Orphan fork: block 2a
        let mut ref_fork_a = ref_b1.clone();
        let bal2a = vec![AccountChanges {
            address: bob,
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(777))],
            ..Default::default()
        }];
        let root2a = ref_fork_a.apply(&bal2a);
        let b2a_beacon = B256::repeat_byte(0xd2);
        let (h2a, _, env2a) =
            build_gloas_envelope_json(2, h1, root2a, 202, &encode_bal(&bal2a), b2a_beacon, b1_beacon);
        ingestor.apply_verified_envelope(&env2a).unwrap();
        assert_eq!(state.snapshot().tip_hash, h2a);

        // New canonical fork from block 1: block 2' -> 3'
        let mut ref_fork_b = ref_b1.clone();
        let bal2p = vec![AccountChanges {
            address: alice,
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(555))],
            ..Default::default()
        }];
        let root2p = ref_fork_b.apply(&bal2p);
        let b2p_beacon = B256::repeat_byte(0xe2);
        let (h2p, j2p, _) =
            build_gloas_envelope_json(2, h1, root2p, 203, &encode_bal(&bal2p), b2p_beacon, b1_beacon);
        beacon.insert_envelope(b2p_beacon, b1_beacon, j2p);

        let bal3p = vec![AccountChanges {
            address: bob,
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(999))],
            ..Default::default()
        }];
        let root3p = ref_fork_b.apply(&bal3p);
        let b3p_beacon = B256::repeat_byte(0xe3);
        let (h3p, j3p, _) =
            build_gloas_envelope_json(3, h2p, root3p, 204, &encode_bal(&bal3p), b3p_beacon, b2p_beacon);
        beacon.insert_envelope(b3p_beacon, b2p_beacon, j3p);

        let fin =
            MockHeadTracker::encode_finality(200, genesis_beacon, genesis_hash, 205, b3p_beacon, h3p);
        let opt = MockHeadTracker::encode_optimistic(205, b3p_beacon, h3p);
        beacon.set_heads(fin, opt);

        let poll = ingestor.poll_once(None).unwrap();
        assert_eq!(poll.reorged_blocks, 1);
        assert_eq!(poll.applied_blocks, 2);
        assert_eq!(poll.tip_number, 3);
        assert_eq!(poll.tip_hash, h3p);
        assert_eq!(state.snapshot().tip_state_root(), root3p);

        assert_eq!(verify_account_via_tiles(&state, root3p, alice).unwrap().balance, U256::from(555));
        assert_eq!(verify_account_via_tiles(&state, root3p, bob).unwrap().balance, U256::from(999));
    }

    // ------------------------------------------------------------------------
    // Test 4: Finality + S3 epoch flush + 256-block retention + NVMe Pareto
    //         rebalance + full restart recovery from S3!
    // ------------------------------------------------------------------------

    #[test]
    fn finality_epoch_flush_retention_rebalance_and_full_restart_recovery() {
        let dir1 = tempdir().unwrap();
        let cfg = test_config(2);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir1.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let genesis_beacon = B256::repeat_byte(0x90);
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, 300, genesis_beacon);
        let mut ingestor = Ingestor::new(
            head,
            Arc::clone(&backend),
            Arc::clone(&state),
            beacon.clone(),
            cfg.clone(),
        );

        let mut ref_state = RefState::new();
        let contract = Address::repeat_byte(0x33);
        let contract_owner = keccak256(contract);
        let code = Bytes::from_static(&[0x60, 0x2a, 0x60, 0x00, 0x55]);

        let bal1 = vec![AccountChanges {
            address: contract,
            nonce_changes: vec![NonceChange::new(bai(1), 1)],
            code_changes: vec![CodeChange::new(bai(1), code.clone())],
            storage_changes: vec![SlotChanges::new(
                U256::from(1),
                vec![StorageChange::new(bai(1), U256::from(10))],
            )],
            ..Default::default()
        }];
        let root1 = ref_state.apply(&bal1);
        let b1 = B256::repeat_byte(0x91);
        let (h1, j1, _) = build_gloas_envelope_json(
            1,
            genesis_hash,
            root1,
            301,
            &encode_bal(&bal1),
            b1,
            genesis_beacon,
        );
        beacon.insert_envelope(b1, genesis_beacon, j1);

        let bal2 = vec![AccountChanges {
            address: contract,
            storage_changes: vec![
                SlotChanges::new(U256::from(1), vec![StorageChange::new(bai(1), U256::from(20))]),
                SlotChanges::new(U256::from(2), vec![StorageChange::new(bai(1), U256::from(200))]),
            ],
            ..Default::default()
        }];
        let root2 = ref_state.apply(&bal2);
        let b2 = B256::repeat_byte(0x92);
        let (h2, j2, _) =
            build_gloas_envelope_json(2, h1, root2, 302, &encode_bal(&bal2), b2, b1);
        beacon.insert_envelope(b2, b1, j2);

        beacon.set_heads(
            MockHeadTracker::encode_finality(302, b2, h2, 302, b2, h2),
            MockHeadTracker::encode_optimistic(302, b2, h2),
        );
        let p1 = ingestor.poll_once(None).unwrap();
        assert_eq!(p1.applied_blocks, 2);
        assert!(p1.epoch_flushed.is_some());
        assert_eq!(state.snapshot().finalized_number, 2);
        assert_eq!(state.snapshot().finalized_hash, h2);
        assert_eq!(state.snapshot().unfinalized.len(), 0);

        let c_at_1 = verify_account_via_tiles(&state, root1, contract).unwrap();
        assert_eq!(
            verify_storage_via_tiles(&state, contract_owner, c_at_1.storage_root, U256::from(1)),
            Some(U256::from(10))
        );

        let approx_bytes = state
            .snapshot()
            .finalized
            .contract_meta(&contract_owner)
            .map_or(512, |m| m.approx_zstd_bytes);
        for _ in 0..5 {
            backend.nvme().record_storage_miss(contract_owner, approx_bytes, 3);
        }

        let bal3 = vec![AccountChanges {
            address: contract,
            storage_changes: vec![SlotChanges::new(
                U256::from(1),
                vec![StorageChange::new(bai(1), U256::from(30))],
            )],
            ..Default::default()
        }];
        let root3 = ref_state.apply(&bal3);
        let b3 = B256::repeat_byte(0x93);
        let (h3, j3, _) =
            build_gloas_envelope_json(3, h2, root3, 303, &encode_bal(&bal3), b3, b2);
        beacon.insert_envelope(b3, b2, j3);

        let bal4 = vec![AccountChanges {
            address: contract,
            storage_changes: vec![
                SlotChanges::new(U256::from(1), vec![StorageChange::new(bai(1), U256::from(40))]),
                SlotChanges::new(U256::from(2), vec![StorageChange::new(bai(1), U256::ZERO)]),
            ],
            ..Default::default()
        }];
        let root4 = ref_state.apply(&bal4);
        let b4 = B256::repeat_byte(0x94);
        let (h4, j4, _) =
            build_gloas_envelope_json(4, h3, root4, 304, &encode_bal(&bal4), b4, b3);
        beacon.insert_envelope(b4, b3, j4);

        beacon.set_heads(
            MockHeadTracker::encode_finality(304, b4, h4, 304, b4, h4),
            MockHeadTracker::encode_optimistic(304, b4, h4),
        );
        let p2 = ingestor.poll_once(None).unwrap();
        assert_eq!(p2.applied_blocks, 2);
        assert!(p2.epoch_flushed.is_some());
        let rebal = p2.rebalance.expect("hot contract should be promoted during rebalance");
        assert!(rebal.promoted.contains(&contract_owner));
        assert!(backend.nvme().is_pinned(contract_owner));
        assert_eq!(state.health_status().pinned_contracts, 1);

        for (r, expected_s1, expected_s2) in [
            (root1, Some(U256::from(10)), None),
            (root2, Some(U256::from(20)), Some(U256::from(200))),
            (root3, Some(U256::from(30)), Some(U256::from(200))),
            (root4, Some(U256::from(40)), None),
        ] {
            let ca = verify_account_via_tiles(&state, r, contract).unwrap();
            assert_eq!(
                verify_storage_via_tiles(&state, contract_owner, ca.storage_root, U256::from(1)),
                expected_s1
            );
            assert_eq!(
                verify_storage_via_tiles(&state, contract_owner, ca.storage_root, U256::from(2)),
                expected_s2
            );
        }

        // FULL RESTART RECOVERY FROM S3 using ReadView::from_snapshot(recovered_packs.snapshot())!
        let dir2 = tempdir().unwrap();
        let recovered_packs =
            Arc::new(PackStore::recover_sparse(Arc::clone(&mem), cfg.clone()).unwrap());
        let manifest = recovered_packs.manifest();
        assert_eq!(manifest.finalized_number, 4);
        assert_eq!(manifest.finalized_hash, h4);
        assert_eq!(manifest.finalized_state_root, root4);

        let recovered_nvme = Arc::new(
            NvmeTier::open(dir2.path(), cfg.nvme.clone(), recovered_packs.deployment_id()).unwrap(),
        );
        let recovered_backend =
            Arc::new(TieredBackend::new(recovered_nvme, Arc::clone(&recovered_packs)));
        let recovered_view = ReadView::from_snapshot(recovered_packs.snapshot());
        let recovered_state = Arc::new(NodeState::new(recovered_backend, cfg, recovered_view));

        let rec_acct = verify_account_via_tiles(&recovered_state, root4, contract).unwrap();
        assert_eq!(rec_acct.code_hash, keccak256(&code));
        assert_eq!(
            verify_storage_via_tiles(
                &recovered_state,
                contract_owner,
                rec_acct.storage_root,
                U256::from(1)
            ),
            Some(U256::from(40))
        );
        assert_eq!(
            verify_storage_via_tiles(
                &recovered_state,
                contract_owner,
                rec_acct.storage_root,
                U256::from(2)
            ),
            None
        );
        assert_eq!(recovered_state.get_bytecode(&keccak256(&code)).unwrap(), Some(code));
        assert!(recovered_state.get_header(&h4).unwrap().is_some());
    }

    // ------------------------------------------------------------------------
    // Test 5: Parallel prefetch warms cold subtrees into NVMe before apply_bal
    // ------------------------------------------------------------------------

    #[test]
    fn parallel_prefetch_warms_cold_subtrees_into_nvme_before_apply_bal() {
        let dir1 = tempdir().unwrap();
        let cfg = test_config(1);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir1.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, 400, B256::ZERO);
        let mut ingestor =
            Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon, cfg.clone());

        let mut ref_state = RefState::new();
        let contracts: Vec<Address> = (1u8..=6).map(Address::repeat_byte).collect();
        let bal1: Vec<AccountChanges> = contracts
            .iter()
            .enumerate()
            .map(|(i, &addr)| AccountChanges {
                address: addr,
                nonce_changes: vec![NonceChange::new(bai(1), 1)],
                storage_changes: vec![SlotChanges::new(
                    U256::from(i + 1),
                    vec![StorageChange::new(bai(1), U256::from(100 + i))],
                )],
                ..Default::default()
            })
            .collect();
        let root1 = ref_state.apply(&bal1);
        let (h1, _, env1) = build_gloas_envelope_json(
            1,
            genesis_hash,
            root1,
            401,
            &encode_bal(&bal1),
            B256::repeat_byte(0x51),
            B256::ZERO,
        );
        ingestor.apply_verified_envelope(&env1).unwrap();
        ingestor.mark_finalized_up_to(h1);
        ingestor.flush_pending_epoch().unwrap().expect("flushed epoch 1");

        // Re-open with a brand-new COLD NVMe directory so all 6 storage subtrees are cold in S3!
        let dir2 = tempdir().unwrap();
        let cold_packs =
            Arc::new(PackStore::recover_sparse(Arc::clone(&mem), cfg.clone()).unwrap());
        let cold_nvme = Arc::new(
            NvmeTier::open(dir2.path(), cfg.nvme.clone(), cold_packs.deployment_id()).unwrap(),
        );
        let cold_backend =
            Arc::new(TieredBackend::new(Arc::clone(&cold_nvme), Arc::clone(&cold_packs)));
        let cold_view = Arc::new(ReadView::from_snapshot(cold_packs.snapshot()));

        let bal2: Vec<AccountChanges> = contracts
            .iter()
            .enumerate()
            .map(|(i, &addr)| AccountChanges {
                address: addr,
                storage_changes: vec![SlotChanges::new(
                    U256::from(i + 1),
                    vec![StorageChange::new(bai(1), U256::from(200 + i))],
                )],
                ..Default::default()
            })
            .collect();

        assert_eq!(cold_nvme.stats().cold_stor_lru_entries, 0);

        let gets_before = mem.get_count.load(Ordering::Relaxed);
        let pref = prefetch_bal_subtrees(&bal2, &cold_view, &cold_backend, 4).unwrap();
        assert_eq!(pref.fetched_keys, 6);
        assert_eq!(pref.warm_keys, 0);
        assert_eq!(cold_nvme.stats().cold_stor_lru_entries, 6);

        let gets_after_prefetch = mem.get_count.load(Ordering::Relaxed);
        assert_eq!(gets_after_prefetch - gets_before, 6);

        let cold_state = NodeState::new(Arc::clone(&cold_backend), cfg, (*cold_view).clone());
        let reader = cold_state.state_reader();
        let transition = apply_parsed_bal(&reader, root1, &bal2).unwrap();
        let expected_root2 = ref_state.apply(&bal2);
        assert_eq!(transition.new_state_root, expected_root2);

        let gets_after_apply = mem.get_count.load(Ordering::Relaxed);
        assert_eq!(
            gets_after_apply, gets_after_prefetch,
            "apply_bal must hit warm NVMe with 0 additional S3 GETs after prefetch"
        );

        let pref2 = prefetch_bal_subtrees(&bal2, &cold_view, &cold_backend, 4).unwrap();
        assert_eq!(pref2.warm_keys, 6);
        assert_eq!(pref2.fetched_keys, 0);
    }

    // ------------------------------------------------------------------------
    // Test 6: Sparse account trie crossing depth 6 + shared hashes across contracts
    // ------------------------------------------------------------------------

    #[test]
    fn sparse_trie_crossing_pack_depth_and_shared_hashes_across_contracts() {
        let dir = tempdir().unwrap();
        let cfg = test_config(1);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, 500, B256::ZERO);
        let mut ingestor = Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon, cfg);

        let mut ref_state = RefState::new();
        let ((a1, h_a1), (a2, h_a2)) = find_two_addrs_sharing_8_nibbles();
        assert_eq!(PackDepth::D6.prefix_of(&h_a1), PackDepth::D6.prefix_of(&h_a2));

        let c1 = Address::repeat_byte(0x71);
        let c2 = Address::repeat_byte(0x72);

        let bal1 = vec![
            AccountChanges {
                address: a1,
                balance_changes: vec![BalanceChange::new(bai(1), U256::from(111))],
                ..Default::default()
            },
            AccountChanges {
                address: a2,
                balance_changes: vec![BalanceChange::new(bai(1), U256::from(222))],
                ..Default::default()
            },
            AccountChanges {
                address: c1,
                nonce_changes: vec![NonceChange::new(bai(1), 1)],
                storage_changes: vec![SlotChanges::new(
                    U256::from(5),
                    vec![StorageChange::new(bai(1), U256::from(42))],
                )],
                ..Default::default()
            },
            AccountChanges {
                address: c2,
                nonce_changes: vec![NonceChange::new(bai(1), 1)],
                storage_changes: vec![SlotChanges::new(
                    U256::from(5),
                    vec![StorageChange::new(bai(1), U256::from(42))],
                )],
                ..Default::default()
            },
        ];
        let root1 = ref_state.apply(&bal1);
        let (h1, _, env1) = build_gloas_envelope_json(
            1,
            genesis_hash,
            root1,
            501,
            &encode_bal(&bal1),
            B256::repeat_byte(0x61),
            B256::ZERO,
        );
        ingestor.apply_verified_envelope(&env1).unwrap();
        ingestor.mark_finalized_up_to(h1);
        ingestor.flush_pending_epoch().unwrap().unwrap();

        let acct_prefix = PackDepth::D6.prefix_of(&h_a1);
        assert!(!backend.packs().subtree_ptr(&SubtreeKey::Account(acct_prefix)).is_empty());

        let bal2 = vec![
            AccountChanges {
                address: a1,
                balance_changes: vec![BalanceChange::new(bai(1), U256::from(333))],
                ..Default::default()
            },
            AccountChanges {
                address: c1,
                storage_changes: vec![SlotChanges::new(
                    U256::from(5),
                    vec![StorageChange::new(bai(1), U256::ZERO)],
                )],
                ..Default::default()
            },
        ];
        let root2 = ref_state.apply(&bal2);
        let (h2, _, env2) = build_gloas_envelope_json(
            2,
            h1,
            root2,
            502,
            &encode_bal(&bal2),
            B256::repeat_byte(0x62),
            B256::repeat_byte(0x61),
        );
        ingestor.apply_verified_envelope(&env2).unwrap();
        ingestor.mark_finalized_up_to(h2);
        ingestor.flush_pending_epoch().unwrap().unwrap();

        assert_eq!(verify_account_via_tiles(&state, root2, a1).unwrap().balance, U256::from(333));
        assert_eq!(verify_account_via_tiles(&state, root2, a2).unwrap().balance, U256::from(222));
        let c1_acct = verify_account_via_tiles(&state, root2, c1).unwrap();
        assert_eq!(c1_acct.storage_root, EMPTY_ROOT_HASH);
        let c2_acct = verify_account_via_tiles(&state, root2, c2).unwrap();
        assert_eq!(
            verify_storage_via_tiles(&state, keccak256(c2), c2_acct.storage_root, U256::from(5)),
            Some(U256::from(42))
        );

        let bal3 = vec![AccountChanges {
            address: a2,
            balance_changes: vec![BalanceChange::new(bai(1), U256::ZERO)],
            ..Default::default()
        }];
        let root3 = ref_state.apply(&bal3);
        let (h3, _, env3) = build_gloas_envelope_json(
            3,
            h2,
            root3,
            503,
            &encode_bal(&bal3),
            B256::repeat_byte(0x63),
            B256::repeat_byte(0x62),
        );
        ingestor.apply_verified_envelope(&env3).unwrap();
        ingestor.mark_finalized_up_to(h3);
        ingestor.flush_pending_epoch().unwrap().unwrap();

        assert!(backend.packs().subtree_ptr(&SubtreeKey::Account(acct_prefix)).is_empty());
        assert_eq!(verify_account_via_tiles(&state, root3, a1).unwrap().balance, U256::from(333));
        assert!(verify_account_via_tiles(&state, root3, a2).is_none());
    }

    // ------------------------------------------------------------------------
    // Test 7: run_loop retries transient errors, sets degraded after 3,
    //         clears on recovery, flushes on shutdown, and halts on CAS fence!
    // ------------------------------------------------------------------------

    #[test]
    fn run_loop_retries_transient_errors_tracks_degraded_flushes_and_halts_on_fence() {
        let dir = tempdir().unwrap();
        let cfg = test_config(10);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let genesis_beacon = B256::repeat_byte(0x80);
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, 600, genesis_beacon);
        let mut ingestor =
            Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon.clone(), cfg);

        let mut ref_state = RefState::new();
        let bal1 = vec![AccountChanges {
            address: Address::repeat_byte(0x99),
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(123))],
            ..Default::default()
        }];
        let root1 = ref_state.apply(&bal1);
        let b1 = B256::repeat_byte(0x81);
        let (h1, j1, _) = build_gloas_envelope_json(
            1,
            genesis_hash,
            root1,
            601,
            &encode_bal(&bal1),
            b1,
            genesis_beacon,
        );
        beacon.insert_envelope(b1, genesis_beacon, j1);
        beacon.set_heads(
            MockHeadTracker::encode_finality(601, b1, h1, 601, b1, h1),
            MockHeadTracker::encode_optimistic(601, b1, h1),
        );
        // Inject 3 transient 502 errors -> triggers degraded, then recovers to "ok"!
        beacon.inject_transient_failures(3);

        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_trigger = Arc::clone(&shutdown);
        let state_watch = Arc::clone(&state);
        let saw_degraded = Arc::new(AtomicBool::new(false));
        let saw_degraded_bg = Arc::clone(&saw_degraded);
        let stopper = std::thread::spawn(move || {
            for _ in 0..400 {
                if state_watch.health_status().status == "degraded" {
                    saw_degraded_bg.store(true, Ordering::Relaxed);
                }
                if state_watch.snapshot().tip_number >= 1 {
                    shutdown_trigger.store(true, Ordering::Relaxed);
                    return;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            shutdown_trigger.store(true, Ordering::Relaxed);
        });

        ingestor.run_loop(Arc::clone(&shutdown), Duration::from_millis(5)).unwrap();
        stopper.join().unwrap();

        assert_eq!(state.snapshot().finalized_number, 1);
        assert_eq!(backend.packs().manifest().finalized_number, 1);
        assert_eq!(
            state.health_status().status,
            "ok",
            "degraded status must clear after recovery"
        );

        // Simulate a split-brain writer overwriting `manifest.json` in S3!
        mem.put_object("manifest.json", b"{}".to_vec()).unwrap();

        let bal2 = vec![AccountChanges {
            address: Address::repeat_byte(0x99),
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(456))],
            ..Default::default()
        }];
        let root2 = ref_state.apply(&bal2);
        let b2 = B256::repeat_byte(0x82);
        let (h2, j2, _) =
            build_gloas_envelope_json(2, h1, root2, 602, &encode_bal(&bal2), b2, b1);
        beacon.insert_envelope(b2, b1, j2);
        beacon.set_heads(
            MockHeadTracker::encode_finality(602, b2, h2, 602, b2, h2),
            MockHeadTracker::encode_optimistic(602, b2, h2),
        );
        ingestor.config.packs.epoch_flush_blocks = 1;
        shutdown.store(false, Ordering::Relaxed);
        let err = ingestor.run_loop(shutdown, Duration::from_millis(5)).unwrap_err();
        assert!(err.is_fatal());
        assert!(matches!(err, IngestError::Store(StoreError::PreconditionFailed(_))));
        assert_eq!(state.health_status().status, "halted");

        // Verify HttpBeaconSource redacts base URL API keys from error messages!
        let http = HttpBeaconSource::with_default_timeout("https://provider.invalid/v2/SUPER_SECRET_KEY/");
        assert_eq!(http.base_url(), "https://provider.invalid/v2/SUPER_SECRET_KEY");
        assert_eq!(http.timeout(), Duration::from_secs(15));
        let redacted = http.redact_error(
            "GET",
            "/eth/v1/beacon/headers/1",
            "connection failed for https://provider.invalid/v2/SUPER_SECRET_KEY/eth/v1/beacon/headers/1",
        );
        let msg = redacted.to_string();
        assert!(!msg.contains("SUPER_SECRET_KEY"), "error leaked API key: {msg}");
        assert!(msg.contains("<beacon>"));

        let _assert_default_type: Option<Ingestor<MemObjectStore, HttpBeaconSource>> = None;
    }

    // ------------------------------------------------------------------------
    // Test 8: Forward slot catch-up over > 256 slots (with skipped/empty slots
    //         and incremental epoch flushes along the way!)
    // ------------------------------------------------------------------------

    #[test]
    fn forward_slot_catchup_over_300_slots_flushes_epochs_incrementally() {
        let dir = tempdir().unwrap();
        let cfg = test_config(64); // flush every 64 finalized blocks during catch-up!
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let genesis_beacon = B256::repeat_byte(0x10);
        let base_slot = 1_000u64;
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, base_slot, genesis_beacon);
        let mut ingestor =
            Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon.clone(), cfg)
                .with_walk_limits(8, 32); // small backward walk limit -> forces forward catch-up!

        let mut ref_state = RefState::new();
        let alice = Address::repeat_byte(0xaa);
        let mut prev_el = genesis_hash;
        let mut prev_beacon = genesis_beacon;
        let mut block_num = 0u64;
        let mut fin_slot = base_slot;
        let mut fin_beacon = genesis_beacon;
        let mut fin_el = genesis_hash;

        // Build 310 slots (with every 10th slot skipped and every 15th slot withheld/EMPTY),
        // producing ~260 execution blocks — well past DEFAULT_MAX_CHAIN_WALK (256)!
        for offset in 1u64..=310 {
            let slot = base_slot + offset;
            if offset % 10 == 0 {
                // Skipped beacon slot (404 on fetch_beacon_root_at_slot).
                continue;
            }
            let b_root = keccak256(slot.to_be_bytes());
            if offset % 15 == 0 {
                // Withheld / EMPTY payload slot (404 on fetch_gloas_envelope).
                beacon.insert_empty_slot_at(slot, b_root, prev_beacon);
                prev_beacon = b_root;
                continue;
            }
            block_num += 1;
            let bal = vec![AccountChanges {
                address: alice,
                balance_changes: vec![BalanceChange::new(bai(1), U256::from(block_num * 10))],
                ..Default::default()
            }];
            let root = ref_state.apply(&bal);
            let (h, json, _) = build_gloas_envelope_json(
                block_num,
                prev_el,
                root,
                slot,
                &encode_bal(&bal),
                b_root,
                prev_beacon,
            );
            beacon.insert_envelope_at_slot(slot, b_root, prev_beacon, json);
            prev_el = h;
            prev_beacon = b_root;

            if offset <= 290 {
                fin_slot = slot;
                fin_beacon = b_root;
                fin_el = h;
            }
        }

        let tip_slot = base_slot + 310;
        beacon.set_heads(
            MockHeadTracker::encode_finality(fin_slot, fin_beacon, fin_el, tip_slot, prev_beacon, prev_el),
            MockHeadTracker::encode_optimistic(tip_slot, prev_beacon, prev_el),
        );

        let poll = ingestor.poll_once(None).unwrap();
        assert_eq!(poll.applied_blocks as u64, block_num);
        assert!(block_num > 256, "test must exercise > 256 blocks (got {block_num})");
        assert_eq!(poll.tip_number, block_num);
        assert_eq!(poll.tip_hash, prev_el);
        // Multiple 64-block epochs must have flushed incrementally during catch-up!
        assert!(
            poll.finalized_number >= 192,
            "expected incremental epoch flushes (finalized={})",
            poll.finalized_number
        );
        assert!(backend.packs().manifest().seq >= 3);
        assert_eq!(
            verify_account_via_tiles(&state, ref_state.root, alice).unwrap().balance,
            U256::from(block_num * 10)
        );
    }

    // ------------------------------------------------------------------------
    // Test 9: `/head/updates/<period>` populated via backfill and sync
    // ------------------------------------------------------------------------

    #[test]
    fn period_updates_populated_and_backfilled_per_period() {
        let dir = tempdir().unwrap();
        let cfg = test_config(4);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let genesis_beacon = B256::repeat_byte(0x20);
        let p5_slot = 5 * SLOTS_PER_SYNC_COMMITTEE_PERIOD + 10;
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let beacon = MockBeaconSource::default();
        for p in 5u64..=8 {
            beacon.insert_period_update(
                p,
                serde_json::json!({
                    "version": "gloas",
                    "data": {
                        "attested_header": {
                            "beacon": { "slot": (p * SLOTS_PER_SYNC_COMMITTEE_PERIOD + 5).to_string() }
                        },
                        "period_marker": p
                    }
                }),
            );
        }

        let head = MockHeadTracker::new(genesis_hash, p5_slot, genesis_beacon);
        let mut ingestor =
            Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon.clone(), cfg);

        // Explicit backfill for periods 5..7.
        let count = ingestor.backfill_period_updates(5, 7).unwrap();
        assert_eq!(count, 2);
        assert!(state.head_files.read().updates_by_period.contains_key(&5));
        assert!(state.head_files.read().updates_by_period.contains_key(&6));
        assert!(!state.head_files.read().updates_by_period.contains_key(&7));

        // Poll with finality update in period 8 -> triggers sync_period_updates_for(5..8),
        // populating period 7 in `/head/updates/7` as well!
        let p8_slot = 8 * SLOTS_PER_SYNC_COMMITTEE_PERIOD + 10;
        beacon.set_heads(
            MockHeadTracker::encode_finality(
                p5_slot,
                genesis_beacon,
                genesis_hash,
                p8_slot,
                genesis_beacon,
                genesis_hash,
            ),
            MockHeadTracker::encode_optimistic(p8_slot, genesis_beacon, genesis_hash),
        );
        ingestor.poll_once(None).unwrap();

        let head_files = state.head_files.read();
        for p in 5u64..=7 {
            let body = head_files
                .updates_by_period
                .get(&p)
                .unwrap_or_else(|| panic!("missing /head/updates/{p}"));
            let parsed: serde_json::Value = serde_json::from_slice(body).unwrap();
            assert_eq!(parsed["data"]["period_marker"].as_u64(), Some(p));
        }
        assert!(head_files.updates.is_some());
    }

    // ------------------------------------------------------------------------
    // Test 10: Generic contract resplit D0 -> D1 -> D2 + full tile verification
    // ------------------------------------------------------------------------

    #[test]
    fn contract_over_resplit_budget_keeps_depth_and_stays_readable() {
        let dir = tempdir().unwrap();
        let mut cfg = test_config(1);
        cfg.packs.max_resplit_zstd_mib = 0; // every existing contract is over budget
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));
        let genesis_hash = B256::repeat_byte(0x01);
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let head = MockHeadTracker::new(genesis_hash, 700, B256::ZERO);
        let mut ingestor = Ingestor::new(
            head,
            Arc::clone(&backend),
            Arc::clone(&state),
            MockBeaconSource::default(),
            cfg,
        );

        let mut ref_state = RefState::new();
        let contract = Address::repeat_byte(0x55);
        let owner = keccak256(contract);
        let grown = crate::trie_util::TARGET_STORAGE_LEAVES_PER_BUCKET + 20;

        // Block 1 creates the contract at D0; block 2 grows it past the D0 leaf limit.
        let mut parent = genesis_hash;
        let mut root = B256::ZERO;
        for (number, slots) in [(1u64, 1u64..=10), (2, 11..=grown)] {
            let bal = vec![AccountChanges {
                address: contract,
                nonce_changes: if number == 1 { vec![NonceChange::new(bai(1), 1)] } else { vec![] },
                storage_changes: slots
                    .map(|s| {
                        SlotChanges::new(
                            U256::from(s),
                            vec![StorageChange::new(bai(1), U256::from(s * 10))],
                        )
                    })
                    .collect(),
                ..Default::default()
            }];
            root = ref_state.apply(&bal);
            let (hash, _, env) = build_gloas_envelope_json(
                number,
                parent,
                root,
                700 + number,
                &encode_bal(&bal),
                B256::repeat_byte(0x70 + number as u8),
                if number == 1 { B256::ZERO } else { B256::repeat_byte(0x71) },
            );
            ingestor.apply_verified_envelope(&env).unwrap();
            ingestor.mark_finalized_up_to(hash);
            ingestor.flush_pending_epoch().unwrap().unwrap();
            parent = hash;
        }

        // No re-split happened: still one D0 subtree, and every slot still reads through tiles.
        assert_eq!(state.snapshot().finalized.contract_meta(&owner).unwrap().depth, PackDepth::D0);
        assert!(!state.snapshot().finalized.split_contracts.contains_key(&owner));
        let acct = verify_account_via_tiles(&state, root, contract).unwrap();
        for s in [1u64, 10, 11, grown] {
            assert_eq!(
                verify_storage_via_tiles(&state, owner, acct.storage_root, U256::from(s)),
                Some(U256::from(s * 10))
            );
        }
    }

    #[test]
    fn generic_contract_resplit_d0_to_d1_to_d2_and_tile_verification() {
        let dir = tempdir().unwrap();
        let cfg = test_config(1);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, 700, B256::ZERO);
        let mut ingestor = Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon, cfg);

        let mut ref_state = RefState::new();
        let contract = Address::repeat_byte(0x55);
        let owner = keccak256(contract);

        let d0_cap = crate::trie_util::TARGET_STORAGE_LEAVES_PER_BUCKET;
        let d1_target = d0_cap + 20;
        let d2_target = (PackDepth::D1.max_buckets() as u64) * d0_cap + 50;

        // Block 1: 10 slots -> PackDepth::D0.
        let slots_1: Vec<SlotChanges> = (1u64..=10)
            .map(|s| SlotChanges::new(U256::from(s), vec![StorageChange::new(bai(1), U256::from(s * 10))]))
            .collect();
        let bal1 = vec![AccountChanges {
            address: contract,
            nonce_changes: vec![NonceChange::new(bai(1), 1)],
            storage_changes: slots_1,
            ..Default::default()
        }];
        let root1 = ref_state.apply(&bal1);
        let (h1, _, env1) = build_gloas_envelope_json(
            1,
            genesis_hash,
            root1,
            701,
            &encode_bal(&bal1),
            B256::repeat_byte(0x71),
            B256::ZERO,
        );
        ingestor.apply_verified_envelope(&env1).unwrap();
        ingestor.mark_finalized_up_to(h1);
        ingestor.flush_pending_epoch().unwrap().unwrap();

        let meta1 = state.snapshot().finalized.contract_meta(&owner).unwrap();
        assert_eq!(meta1.depth, PackDepth::D0);
        assert!(meta1.approx_zstd_bytes > 0);
        assert!(!state.snapshot().finalized.split_contracts.contains_key(&owner));
        assert!(!backend
            .packs()
            .subtree_ptr(&SubtreeKey::Storage { owner, depth: PackDepth::D0, prefix: 0 })
            .is_empty());

        // Pin pre-split ReadView to verify atomic isolation across D0 -> D1 resplit!
        let pinned_d0_view = state.snapshot();

        // Block 2: grow past D0 capacity -> generic resplit D0 -> D1!
        let slots_2: Vec<SlotChanges> = (11u64..=d1_target)
            .map(|s| SlotChanges::new(U256::from(s), vec![StorageChange::new(bai(1), U256::from(s * 10))]))
            .collect();
        let bal2 = vec![AccountChanges {
            address: contract,
            storage_changes: slots_2,
            ..Default::default()
        }];
        let root2 = ref_state.apply(&bal2);
        let (h2, _, env2) = build_gloas_envelope_json(
            2,
            h1,
            root2,
            702,
            &encode_bal(&bal2),
            B256::repeat_byte(0x72),
            B256::repeat_byte(0x71),
        );
        ingestor.apply_verified_envelope(&env2).unwrap();
        ingestor.mark_finalized_up_to(h2);
        ingestor.flush_pending_epoch().unwrap().unwrap();

        let meta2 = state.snapshot().finalized.contract_meta(&owner).unwrap();
        assert_eq!(meta2.depth, PackDepth::D1);
        assert_eq!(meta2.approx_leaves, d1_target);
        // Old D0 key must be tombstoned!
        assert!(backend
            .packs()
            .subtree_ptr(&SubtreeKey::Storage { owner, depth: PackDepth::D0, prefix: 0 })
            .is_empty());

        // Old pinned D0 reader STILL serves root1 cleanly via pinned FinalizedSnapshot!
        let old_acct_src = state.tile_source_for_view(Arc::clone(&pinned_d0_view), None);
        let mut cache = ethlight_tile::Cache::default();
        let old_acct_rlp = match ethlight_tile::read(
            root1,
            &Nibbles::unpack(owner),
            &mut cache,
            ethlight_tile::MAX_TILE,
            |p, h| Some(ethlight_tile::build(&old_acct_src, *p, *h, ethlight_tile::MAX_TILE).ok()?.encode()),
        )
        .unwrap()
        {
            ethlight_tile::Outcome::Present(rlp) => rlp,
            other => panic!("expected old account present, got {other:?}"),
        };
        let old_acct = TrieAccount::decode(&mut &old_acct_rlp[..]).unwrap();
        let old_stor_src = state.tile_source_for_view(pinned_d0_view, Some(owner));
        let mut stor_cache = ethlight_tile::Cache::default();
        let old_slot_rlp = match ethlight_tile::read(
            old_acct.storage_root,
            &Nibbles::unpack(keccak256(B256::from(U256::from(5)))),
            &mut stor_cache,
            ethlight_tile::MAX_TILE,
            |p, h| Some(ethlight_tile::build(&old_stor_src, *p, *h, ethlight_tile::MAX_TILE).ok()?.encode()),
        )
        .unwrap()
        {
            ethlight_tile::Outcome::Present(rlp) => rlp,
            other => panic!("expected old D0 slot present, got {other:?}"),
        };
        assert_eq!(U256::decode(&mut &old_slot_rlp[..]).unwrap(), U256::from(50));

        // Block 3: grow past D1 capacity -> generic resplit D1 -> D2!
        let slots_3: Vec<SlotChanges> = ((d1_target + 1)..=d2_target)
            .map(|s| SlotChanges::new(U256::from(s), vec![StorageChange::new(bai(1), U256::from(s * 10))]))
            .collect();
        let bal3 = vec![AccountChanges {
            address: contract,
            storage_changes: slots_3,
            ..Default::default()
        }];
        let root3 = ref_state.apply(&bal3);
        let (h3, _, env3) = build_gloas_envelope_json(
            3,
            h2,
            root3,
            703,
            &encode_bal(&bal3),
            B256::repeat_byte(0x73),
            B256::repeat_byte(0x72),
        );
        ingestor.apply_verified_envelope(&env3).unwrap();
        ingestor.mark_finalized_up_to(h3);
        ingestor.flush_pending_epoch().unwrap().unwrap();

        let meta3 = state.snapshot().finalized.contract_meta(&owner).unwrap();
        assert_eq!(meta3.depth, PackDepth::D2, "meta3={meta3:?}");
        assert_eq!(meta3.approx_leaves, d2_target);
        // Every old D1 bucket must be tombstoned!
        for p in 0..16 {
            assert!(
                backend
                    .packs()
                    .subtree_ptr(&SubtreeKey::Storage { owner, depth: PackDepth::D1, prefix: p })
                    .is_empty(),
                "old D1 bucket {p} should be tombstoned"
            );
        }

        // Verify slots across ALL 3 eras (block 1 retained, block 2 retained, block 3 live D2)!
        let acct3 = verify_account_via_tiles(&state, root3, contract).unwrap();
        for s in [1u64, 10, 150, d1_target, 1_500, d2_target] {
            assert_eq!(
                verify_storage_via_tiles(&state, owner, acct3.storage_root, U256::from(s)),
                Some(U256::from(s * 10)),
                "D2 slot {s} mismatch"
            );
        }
        let acct2 = verify_account_via_tiles(&state, root2, contract).unwrap();
        assert_eq!(
            verify_storage_via_tiles(&state, owner, acct2.storage_root, U256::from(200)),
            Some(U256::from(2_000)),
            "retained D1 slot 200 must still be servable after D1 -> D2 resplit"
        );
    }

    // ------------------------------------------------------------------------
    // Test 11: P0 #1 — Sync-committee period-boundary transition P -> P+1
    //          (finality still in P, optimistic in P+1, then finality into P+1)
    //          does NOT deadlock, and sync_period_updates_for chunks at <= 128!
    // ------------------------------------------------------------------------

    #[test]
    fn period_boundary_transition_does_not_deadlock_and_chunks_over_128_periods() {
        /// Strict HeadTracker modeling Helios's exact `next_sync_committee` and
        /// `NotRelevant` rejection if period `P` is re-applied once `next_sync_committee`
        /// is already installed.
        struct StrictPeriodHeadTracker {
            fin_period: u64,
            has_next_committee: bool,
            beacon_slot: u64,
            selected: ExecutionRef,
            finalized: ExecutionRef,
            applied_periods: Vec<u64>,
        }

        impl StrictPeriodHeadTracker {
            fn new(initial_el: B256, initial_slot: u64, initial_beacon: B256) -> Self {
                let r = ExecutionRef {
                    beacon_slot: initial_slot,
                    beacon_parent_root: initial_beacon,
                    el_hash: initial_el,
                    embedded: None,
                };
                Self {
                    fin_period: initial_slot / SLOTS_PER_SYNC_COMMITTEE_PERIOD,
                    has_next_committee: false,
                    beacon_slot: initial_slot,
                    selected: r,
                    finalized: r,
                    applied_periods: Vec::new(),
                }
            }
        }

        impl HeadTracker for StrictPeriodHeadTracker {
            fn current_period(&self) -> u64 {
                self.fin_period
            }
            fn max_verifiable_period(&self) -> u64 {
                self.fin_period + u64::from(self.has_next_committee)
            }
            fn beacon_slot(&self) -> u64 {
                self.beacon_slot
            }
            fn selected(&self) -> ExecutionRef {
                self.selected
            }
            fn finalized(&self) -> ExecutionRef {
                self.finalized
            }

            fn apply_period_updates_json(
                &mut self,
                updates_json: &[u8],
                target_period: u64,
                _now_unix: Option<u64>,
            ) -> Result<(), String> {
                let start = self.max_verifiable_period();
                if target_period <= start {
                    return Ok(());
                }
                let arr: Vec<serde_json::Value> =
                    serde_json::from_slice(updates_json).map_err(|e| e.to_string())?;
                for (i, period) in (start..target_period).enumerate() {
                    let elem = arr.get(i).ok_or_else(|| format!("missing update for {period}"))?;
                    let att_slot: u64 = elem["data"]["attested_header"]["beacon"]["slot"]
                        .as_str()
                        .ok_or("missing slot")?
                        .parse()
                        .map_err(|e: std::num::ParseIntError| e.to_string())?;
                    let att_period = att_slot / SLOTS_PER_SYNC_COMMITTEE_PERIOD;
                    if att_period != period {
                        return Err(format!("update attested period {att_period} != {period}"));
                    }
                    // Reproduce Helios `ConsensusError::NotRelevant` if period P is re-applied!
                    if period == self.fin_period && self.has_next_committee {
                        return Err("NotRelevant: next_sync_committee already installed".into());
                    }
                    if period == self.fin_period {
                        self.has_next_committee = true;
                    } else if period == self.fin_period + 1 && self.has_next_committee {
                        self.fin_period = period;
                        self.has_next_committee = true;
                    } else {
                        return Err(format!("cannot verify period {period} at fin_period {}", self.fin_period));
                    }
                    self.applied_periods.push(period);
                }
                Ok(())
            }

            fn apply_finality_update(
                &mut self,
                finality_json: &[u8],
                _now_unix: Option<u64>,
            ) -> Result<HeadFinalityAdvance, String> {
                let v: serde_json::Value =
                    serde_json::from_slice(finality_json).map_err(|e| e.to_string())?;
                let sig_slot: u64 = v["data"]["signature_slot"].as_str().unwrap().parse().unwrap();
                let sig_period = sig_slot / SLOTS_PER_SYNC_COMMITTEE_PERIOD;
                if sig_period > self.max_verifiable_period() {
                    return Err(format!("cannot verify sig_period {sig_period} > {}", self.max_verifiable_period()));
                }
                let fin_slot: u64 = v["data"]["finalized_header"]["beacon"]["slot"]
                    .as_str()
                    .unwrap()
                    .parse()
                    .unwrap();
                let att_slot: u64 = v["data"]["attested_header"]["beacon"]["slot"]
                    .as_str()
                    .unwrap()
                    .parse()
                    .unwrap();
                let new_fin_period = fin_slot / SLOTS_PER_SYNC_COMMITTEE_PERIOD;
                if new_fin_period > self.fin_period {
                    assert!(self.has_next_committee, "rotating into next period requires next_sync_committee");
                    self.fin_period = new_fin_period;
                    self.has_next_committee = false;
                }
                let finalized_advanced = fin_slot > self.finalized.beacon_slot;
                self.finalized.beacon_slot = fin_slot;
                if att_slot > self.beacon_slot {
                    self.beacon_slot = att_slot;
                    self.selected.beacon_slot = att_slot;
                }
                Ok(HeadFinalityAdvance {
                    finalized: self.finalized,
                    attested: self.selected,
                    participants: 500,
                    signed_at: 1_700_000_000,
                    finalized_advanced,
                })
            }

            fn apply_optimistic_update(
                &mut self,
                optimistic_json: &[u8],
                _now_unix: Option<u64>,
            ) -> Result<HeadOptimisticAdvance, String> {
                let v: serde_json::Value =
                    serde_json::from_slice(optimistic_json).map_err(|e| e.to_string())?;
                let sig_slot: u64 = v["data"]["signature_slot"].as_str().unwrap().parse().unwrap();
                let sig_period = sig_slot / SLOTS_PER_SYNC_COMMITTEE_PERIOD;
                if sig_period > self.max_verifiable_period() {
                    return Err(format!("cannot verify opt sig_period {sig_period} > {}", self.max_verifiable_period()));
                }
                let att_slot: u64 = v["data"]["attested_header"]["beacon"]["slot"]
                    .as_str()
                    .unwrap()
                    .parse()
                    .unwrap();
                self.beacon_slot = att_slot;
                self.selected.beacon_slot = att_slot;
                Ok(HeadOptimisticAdvance {
                    exec: self.selected,
                    participants: 500,
                    signed_at: 1_700_000_000,
                    el_changed: false,
                    skipped_slots: 0,
                })
            }
        }

        struct ChunkRecordingBeacon {
            inner: MockBeaconSource,
            fetch_calls: Arc<Mutex<Vec<(u64, u64)>>>,
        }
        impl BeaconSource for ChunkRecordingBeacon {
            fn fetch_bootstrap(&self, cp: B256) -> Result<Bytes, IngestError> {
                self.inner.fetch_bootstrap(cp)
            }
            fn fetch_updates(&self, start_period: u64, count: u64) -> Result<Bytes, IngestError> {
                assert!(count <= 128, "Beacon API fetch_updates count {count} exceeds 128 max");
                self.fetch_calls.lock().push((start_period, count));
                self.inner.fetch_updates(start_period, count)
            }
            fn fetch_finality_update(&self) -> Result<Bytes, IngestError> {
                self.inner.fetch_finality_update()
            }
            fn fetch_optimistic_update(&self) -> Result<Bytes, IngestError> {
                self.inner.fetch_optimistic_update()
            }
            fn fetch_gloas_envelope(&self, r: B256) -> Result<Option<Bytes>, IngestError> {
                self.inner.fetch_gloas_envelope(r)
            }
            fn fetch_parent_beacon_root(&self, r: B256) -> Result<Option<B256>, IngestError> {
                self.inner.fetch_parent_beacon_root(r)
            }
            fn fetch_beacon_root_at_slot(&self, s: u64) -> Result<Option<B256>, IngestError> {
                self.inner.fetch_beacon_root_at_slot(s)
            }
        }

        let dir = tempdir().unwrap();
        let cfg = test_config(4);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let genesis_beacon = B256::repeat_byte(0x20);
        let p = 10u64;
        let p_fin_slot = p * SLOTS_PER_SYNC_COMMITTEE_PERIOD + 8_160;
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let mock_beacon = MockBeaconSource::default();
        for period in p..=(p + 140) {
            mock_beacon.insert_period_update(
                period,
                serde_json::json!({
                    "data": {
                        "attested_header": {
                            "beacon": { "slot": (period * SLOTS_PER_SYNC_COMMITTEE_PERIOD + 10).to_string() }
                        }
                    }
                }),
            );
        }
        let fetch_calls = Arc::new(Mutex::new(Vec::new()));
        let beacon = ChunkRecordingBeacon {
            inner: mock_beacon.clone(),
            fetch_calls: Arc::clone(&fetch_calls),
        };
        let head = StrictPeriodHeadTracker::new(genesis_hash, p_fin_slot, genesis_beacon);
        let mut ingestor =
            Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon, cfg);

        // 1. Period P+1 begins: finality is STILL in P, while attested/signature is in P+1.
        // Previously this deadlocked on the optimistic update (NotRelevant on re-applying P)!
        let p1_slot_a = (p + 1) * SLOTS_PER_SYNC_COMMITTEE_PERIOD + 2;
        mock_beacon.set_heads(
            MockHeadTracker::encode_finality(
                p_fin_slot,
                genesis_beacon,
                genesis_hash,
                p1_slot_a,
                genesis_beacon,
                genesis_hash,
            ),
            MockHeadTracker::encode_optimistic(p1_slot_a, genesis_beacon, genesis_hash),
        );
        ingestor.poll_once(None).unwrap();
        assert_eq!(ingestor.head().current_period(), p);
        assert_eq!(ingestor.head().max_verifiable_period(), p + 1);

        // 2. Subsequent poll while finality is STILL in P, optimistic advances in P+1.
        let p1_slot_b = (p + 1) * SLOTS_PER_SYNC_COMMITTEE_PERIOD + 5;
        mock_beacon.set_heads(
            MockHeadTracker::encode_finality(
                p_fin_slot,
                genesis_beacon,
                genesis_hash,
                p1_slot_b,
                genesis_beacon,
                genesis_hash,
            ),
            MockHeadTracker::encode_optimistic(p1_slot_b, genesis_beacon, genesis_hash),
        );
        ingestor.poll_once(None).unwrap();
        assert_eq!(ingestor.head().current_period(), p);
        assert_eq!(ingestor.head().max_verifiable_period(), p + 1);

        // 3. Finality crosses into P+1: rotates current_period -> P+1, clears next_sync_committee.
        let p1_fin_slot = (p + 1) * SLOTS_PER_SYNC_COMMITTEE_PERIOD + 64;
        let p1_slot_c = p1_fin_slot + 32;
        mock_beacon.set_heads(
            MockHeadTracker::encode_finality(
                p1_fin_slot,
                genesis_beacon,
                genesis_hash,
                p1_slot_c,
                genesis_beacon,
                genesis_hash,
            ),
            MockHeadTracker::encode_optimistic(p1_slot_c, genesis_beacon, genesis_hash),
        );
        ingestor.poll_once(None).unwrap();
        assert_eq!(ingestor.head().current_period(), p + 1);
        assert_eq!(ingestor.head().max_verifiable_period(), p + 1);

        // 4. Jump 134 periods ahead (P+1 -> P+135): must chunk fetch_updates at <= 128!
        fetch_calls.lock().clear();
        let far_slot = (p + 135) * SLOTS_PER_SYNC_COMMITTEE_PERIOD + 10;
        mock_beacon.set_heads(
            MockHeadTracker::encode_finality(
                p1_fin_slot,
                genesis_beacon,
                genesis_hash,
                far_slot,
                genesis_beacon,
                genesis_hash,
            ),
            MockHeadTracker::encode_optimistic(far_slot, genesis_beacon, genesis_hash),
        );
        ingestor.poll_once(None).unwrap();
        assert_eq!(ingestor.head().max_verifiable_period(), p + 135);
        assert_eq!(*fetch_calls.lock(), vec![(p + 1, 128), (p + 129, 6)]);
    }

    // ------------------------------------------------------------------------
    // Test 12: P0 #2 — Authenticated two-phase catch-up rejects fake chains,
    //          fixes Gloas off-by-one at fin_slot & target.beacon_slot, and
    //          reorgs unfinalized orphan forks across long downtime!
    // ------------------------------------------------------------------------

    #[test]
    fn authenticated_catchup_rejects_fake_chain_fixes_gloas_off_by_one_and_reorgs_orphan() {
        let dir = tempdir().unwrap();
        let cfg = test_config(16);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let genesis_beacon = B256::repeat_byte(0x10);
        let base_slot = 2_000u64;
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, base_slot, genesis_beacon);
        let mut ingestor =
            Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon.clone(), cfg)
                .with_walk_limits(8, 16);

        let alice = Address::repeat_byte(0xaa);
        let bob = Address::repeat_byte(0xbb);

        // Apply an unfinalized orphan block U1 at slot base_slot + 1 BEFORE long downtime!
        let mut orphan_ref = RefState::new();
        let orphan_bal = vec![AccountChanges {
            address: bob,
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(999))],
            ..Default::default()
        }];
        let orphan_root = orphan_ref.apply(&orphan_bal);
        let orphan_beacon = keccak256(b"orphan-u1");
        let (u1_hash, _, u1_env) = build_gloas_envelope_json(
            1,
            genesis_hash,
            orphan_root,
            base_slot + 1,
            &encode_bal(&orphan_bal),
            orphan_beacon,
            genesis_beacon,
        );
        ingestor.apply_verified_envelope(&u1_env).unwrap();
        assert_eq!(state.snapshot().tip_hash, u1_hash);

        // Part A: Malicious Beacon API serves a self-consistent 40-block FAKE chain from genesis,
        // while light-client head points to an authentic (unreachable) hash.
        let mut fake_ref = RefState::new();
        let mut fake_prev_el = genesis_hash;
        let mut fake_prev_beacon = genesis_beacon;
        for i in 1u64..=40 {
            let slot = base_slot + i;
            let b_root = keccak256([b"fake".as_slice(), &slot.to_be_bytes()].concat());
            let bal = vec![AccountChanges {
                address: alice,
                balance_changes: vec![BalanceChange::new(bai(1), U256::from(i * 1_000))],
                ..Default::default()
            }];
            let root = fake_ref.apply(&bal);
            let (h, json, _) = build_gloas_envelope_json(
                i,
                fake_prev_el,
                root,
                slot,
                &encode_bal(&bal),
                b_root,
                fake_prev_beacon,
            );
            beacon.insert_envelope_at_slot(slot, b_root, fake_prev_beacon, json);
            fake_prev_el = h;
            fake_prev_beacon = b_root;
        }
        let authentic_unreached_el = B256::repeat_byte(0xee);
        beacon.set_heads(
            MockHeadTracker::encode_finality(
                base_slot + 30,
                fake_prev_beacon,
                authentic_unreached_el,
                base_slot + 41,
                fake_prev_beacon,
                authentic_unreached_el,
            ),
            MockHeadTracker::encode_optimistic(
                base_slot + 41,
                fake_prev_beacon,
                authentic_unreached_el,
            ),
        );
        // Must reject in Phase 1 with ZERO blocks applied and ZERO S3 flushes!
        assert!(ingestor.poll_once(None).is_err());
        assert_eq!(state.snapshot().tip_hash, u1_hash, "fake chain must not mutate NodeState");
        assert_eq!(state.snapshot().finalized_number, 0, "fake chain must not finalize anything");
        assert_eq!(backend.packs().manifest().seq, 0, "fake chain must not flush to S3");

        // Part B: Now build a genuine 60-block Gloas chain from genesis (overriding slot_roots),
        // modeling exact Gloas parent_block_hash semantics:
        // - `fin_slot = base_slot + 45`: carries block 45 (UNFINALIZED!), while its beacon header's
        //   `parent_block_hash` is block 44 (at slot base_slot + 44, FINALIZED!).
        // - `target_slot = base_slot + 60`: carries block 60 (UNREFERENCED child!), while its
        //   beacon header's `parent_block_hash` is block 59 (at slot base_slot + 59, SELECTED!).
        let mut canon_ref = RefState::new();
        let mut prev_el = genesis_hash;
        let mut prev_beacon = genesis_beacon;
        let mut hashes = vec![genesis_hash];
        let mut roots = vec![EMPTY_ROOT_HASH];
        let mut beacon_roots = vec![genesis_beacon];
        for i in 1u64..=60 {
            let slot = base_slot + i;
            let b_root = keccak256([b"canon".as_slice(), &slot.to_be_bytes()].concat());
            let bal = vec![AccountChanges {
                address: alice,
                balance_changes: vec![BalanceChange::new(bai(1), U256::from(i * 7))],
                ..Default::default()
            }];
            let root = canon_ref.apply(&bal);
            let (h, json, _) = build_gloas_envelope_json(
                i,
                prev_el,
                root,
                slot,
                &encode_bal(&bal),
                b_root,
                prev_beacon,
            );
            beacon.insert_envelope_at_slot(slot, b_root, prev_beacon, json);
            prev_el = h;
            prev_beacon = b_root;
            hashes.push(h);
            roots.push(root);
            beacon_roots.push(b_root);
        }

        let fin_slot = base_slot + 45;
        let target_slot = base_slot + 60;
        beacon.set_heads(
            MockHeadTracker::encode_finality(
                fin_slot,
                beacon_roots[44], // parent_root of fin_slot (carries block 44)
                hashes[44],       // finalized EL hash = block 44 (NOT block 45!)
                target_slot,
                beacon_roots[59], // parent_root of target_slot (carries block 59)
                hashes[59],       // selected EL hash = block 59 (NOT block 60!)
            ),
            MockHeadTracker::encode_optimistic(target_slot, beacon_roots[59], hashes[59]),
        );

        let poll = ingestor.poll_once(None).unwrap();
        assert_eq!(poll.reorged_blocks, 1, "must reorg off unfinalized orphan U1");
        assert_eq!(poll.applied_blocks, 59, "must apply blocks 1..=59 and NEVER block 60 at target_slot");
        assert_eq!(poll.tip_number, 59);
        assert_eq!(poll.tip_hash, hashes[59]);
        // Must NEVER finalize block 45 (at fin_slot) — finalized_number must be <= 44!
        assert!(
            poll.finalized_number <= 44 && poll.finalized_number >= 32,
            "finalized_number {} must be <= 44 (block 45 at fin_slot is NOT finalized!)",
            poll.finalized_number
        );
        // Flushing remaining pending finalized blocks must stop at EXACTLY block 44 (not 45)!
        ingestor.flush_pending_epoch().unwrap();
        assert_eq!(state.snapshot().finalized_number, 44);
        assert_eq!(state.snapshot().finalized_hash, hashes[44]);
        // Orphan Bob must be gone; canonical Alice must have block 59's balance!
        assert!(verify_account_via_tiles(&state, roots[59], bob).is_none());
        assert_eq!(
            verify_account_via_tiles(&state, roots[59], alice).unwrap().balance,
            U256::from(59 * 7)
        );
    }

    // ------------------------------------------------------------------------
    // Test 13: P1 — Head files published only AFTER execution succeeds, and
    //          byte-identical polls skip redundant BLS re-verification!
    // ------------------------------------------------------------------------

    #[test]
    fn head_files_published_after_execution_and_identical_polls_skip_reverification() {
        struct CountingHead {
            inner: MockHeadTracker,
            fin_calls: Arc<AtomicUsize>,
            opt_calls: Arc<AtomicUsize>,
        }
        impl HeadTracker for CountingHead {
            fn current_period(&self) -> u64 {
                self.inner.current_period()
            }
            fn beacon_slot(&self) -> u64 {
                self.inner.beacon_slot()
            }
            fn selected(&self) -> ExecutionRef {
                self.inner.selected()
            }
            fn finalized(&self) -> ExecutionRef {
                self.inner.finalized()
            }
            fn apply_period_updates_json(
                &mut self,
                u: &[u8],
                t: u64,
                n: Option<u64>,
            ) -> Result<(), String> {
                self.inner.apply_period_updates_json(u, t, n)
            }
            fn apply_finality_update(
                &mut self,
                f: &[u8],
                n: Option<u64>,
            ) -> Result<HeadFinalityAdvance, String> {
                self.fin_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.apply_finality_update(f, n)
            }
            fn apply_optimistic_update(
                &mut self,
                o: &[u8],
                n: Option<u64>,
            ) -> Result<HeadOptimisticAdvance, String> {
                self.opt_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.apply_optimistic_update(o, n)
            }
        }

        let dir = tempdir().unwrap();
        let cfg = test_config(4);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let genesis_beacon = B256::repeat_byte(0x20);
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let beacon = MockBeaconSource::default();
        let fin_calls = Arc::new(AtomicUsize::new(0));
        let opt_calls = Arc::new(AtomicUsize::new(0));
        let head = CountingHead {
            inner: MockHeadTracker::new(genesis_hash, 100, genesis_beacon),
            fin_calls: Arc::clone(&fin_calls),
            opt_calls: Arc::clone(&opt_calls),
        };
        let mut ingestor =
            Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon.clone(), cfg);

        // 1. Point head to a block whose envelope is missing (transient Step 2 failure):
        //    `/head/finality` and `/head/optimistic` must NOT be published yet!
        let mut ref_state = RefState::new();
        let bal1 = vec![AccountChanges {
            address: Address::repeat_byte(0x11),
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(42))],
            ..Default::default()
        }];
        let root1 = ref_state.apply(&bal1);
        let b1 = B256::repeat_byte(0x21);
        let (h1, j1, _) = build_gloas_envelope_json(
            1,
            genesis_hash,
            root1,
            101,
            &encode_bal(&bal1),
            b1,
            genesis_beacon,
        );
        let fin_json = MockHeadTracker::encode_finality(100, genesis_beacon, genesis_hash, 102, b1, h1);
        let opt_json = MockHeadTracker::encode_optimistic(102, b1, h1);
        beacon.set_heads(fin_json.clone(), opt_json.clone());

        assert!(ingestor.poll_once(None).is_err());
        assert!(state.head_files.read().finality.is_none(), "must not publish finality before EL sync");
        assert!(state.head_files.read().optimistic.is_none(), "must not publish optimistic before EL sync");
        assert_eq!(fin_calls.load(Ordering::Relaxed), 1);
        assert_eq!(opt_calls.load(Ordering::Relaxed), 1);

        // 2. Now make the envelope available and retry with byte-identical head JSON:
        //    Must skip redundant BLS re-verification AND publish head files after EL sync succeeds!
        beacon.insert_envelope(b1, genesis_beacon, j1);
        let poll = ingestor.poll_once(None).unwrap();
        assert_eq!(poll.tip_hash, h1);
        assert_eq!(fin_calls.load(Ordering::Relaxed), 1, "identical finality must skip re-verification");
        assert_eq!(opt_calls.load(Ordering::Relaxed), 1, "identical optimistic must skip re-verification");
        assert_eq!(state.head_files.read().finality.as_ref(), Some(&fin_json));
        assert_eq!(state.head_files.read().optimistic.as_ref(), Some(&opt_json));
    }

    #[test]
    fn speculative_head_tracks_latest_slots_and_drops_withheld_orphans() {
        let dir = tempdir().unwrap();
        let cfg = test_config(8);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let genesis_beacon = B256::repeat_byte(0x10);
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, 100, genesis_beacon);
        let mut ingestor =
            Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon.clone(), cfg);

        let alice = Address::repeat_byte(0xaa);
        let mut ref_state = RefState::new();

        // Block 1 (slot 101) is sync-committee signed via optimistic_update at slot 102.
        let bal1 = vec![AccountChanges {
            address: alice,
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(100))],
            ..Default::default()
        }];
        let root1 = ref_state.apply(&bal1);
        let b1 = B256::repeat_byte(0x21);
        let (h1, j1, _) =
            build_gloas_envelope_json(1, genesis_hash, root1, 101, &encode_bal(&bal1), b1, genesis_beacon);
        beacon.insert_envelope(b1, genesis_beacon, j1);

        // Speculative Block 2 (slot 102) and Block 3 (slot 103) are ahead of the sync committee!
        let bal2 = vec![AccountChanges {
            address: alice,
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(200))],
            ..Default::default()
        }];
        let root2 = ref_state.apply(&bal2);
        let b2 = B256::repeat_byte(0x22);
        let (h2, j2, _) = build_gloas_envelope_json(2, h1, root2, 102, &encode_bal(&bal2), b2, b1);
        beacon.insert_envelope(b2, b1, j2);

        let bal3 = vec![AccountChanges {
            address: alice,
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(300))],
            ..Default::default()
        }];
        let root3 = ref_state.apply(&bal3);
        let b3 = B256::repeat_byte(0x23);
        let (h3, j3, _) = build_gloas_envelope_json(3, h2, root3, 103, &encode_bal(&bal3), b3, b2);
        beacon.insert_envelope(b3, b2, j3.clone());
        beacon.set_head_envelope(Some(j3));

        // Poll 1: committee is at Block 1 (slot 102), while `envelopes/head` is at Block 3 (slot 103).
        let fin_1 = MockHeadTracker::encode_finality(100, genesis_beacon, genesis_hash, 102, b1, h1);
        let opt_1 = MockHeadTracker::encode_optimistic(102, b1, h1);
        beacon.set_heads(fin_1.clone(), opt_1);

        let poll1 = ingestor.poll_once(None).unwrap();
        assert_eq!(poll1.tip_number, 3);
        assert_eq!(poll1.tip_hash, h3);
        assert_eq!(poll1.reorged_blocks, 0);
        assert_eq!(
            verify_account_via_tiles(&state, root3, alice).unwrap().balance,
            U256::from(300)
        );
        let latest: LatestHead =
            serde_json::from_slice(state.head_files.read().latest.as_ref().unwrap()).unwrap();
        assert_eq!(latest.number, 3);
        assert_eq!(latest.slot, 103);
        assert_eq!(latest.committee_hash, h1);
        assert_eq!(state.health_status().lag_blocks, 0);
        assert_eq!(state.health_status().tip_slot, 103);

        // Poll 2: committee advances to Block 2 (slot 103). Speculative Block 3 (slot 103 >= 103)
        // must remain intact with ZERO reorg!
        let opt_2 = MockHeadTracker::encode_optimistic(103, b2, h2);
        beacon.set_heads(fin_1.clone(), opt_2);
        let poll2 = ingestor.poll_once(None).unwrap();
        assert_eq!(poll2.tip_number, 3);
        assert_eq!(poll2.tip_hash, h3);
        assert_eq!(poll2.reorged_blocks, 0);
        assert_eq!(poll2.applied_blocks, 0);

        // Poll 3: Suppose Block 3 (slot 103) was actually withheld/orphaned in slot 104,
        // so committee at slot 105 signs slot 104 with `execution_block_hash == h2`!
        // Because Block 3 has `slot_number = 103 < 104`, it must be dropped cleanly.
        beacon.set_head_envelope(None);
        let b4_empty = B256::repeat_byte(0x24);
        beacon.insert_empty_slot(b4_empty, b2);
        let opt_3 = MockHeadTracker::encode_optimistic(104, b4_empty, h2);
        beacon.set_heads(fin_1, opt_3);

        let poll3 = ingestor.poll_once(None).unwrap();
        assert_eq!(poll3.tip_number, 2);
        assert_eq!(poll3.tip_hash, h2);
        assert_eq!(poll3.reorged_blocks, 1);
    }

    #[test]
    fn sse_parser_handles_heartbeats_crlf_multiline_and_oversized_taint() {
        let r1 = B256::repeat_byte(0x71);
        let r2 = B256::repeat_byte(0x72);
        let h2 = B256::repeat_byte(0x82);

        let mut stream = Vec::new();
        // 1. UTF-8 BOM + heartbeat comment + CRLF head event.
        stream.extend_from_slice(b"\xEF\xBB\xBF");
        stream.extend_from_slice(
            format!(
                ": keepalive\r\nevent: head\r\ndata: {{\"slot\":\"11708145\",\"block\":\"{r1:#x}\"}}\r\n\r\n"
            )
            .as_bytes(),
        );
        // 2. Oversized line (> MAX_SSE_LINE_BYTES) whose tail looks like an injected `event: head`
        //    followed by another `data:` line in the same frame — whole frame must be discarded!
        stream.extend_from_slice(b"event: head\ndata: ");
        stream.extend(std::iter::repeat_n(b'a', MAX_SSE_LINE_BYTES + 128));
        stream.extend_from_slice(
            format!(
                "\nevent: head\ndata: {{\"slot\":\"99999999\",\"block\":\"{r1:#x}\"}}\n\n"
            )
            .as_bytes(),
        );
        // 3. Multi-line `data:` on `execution_payload` + bare inner optimistic update normalization.
        stream.extend_from_slice(
            format!(
                "event: execution_payload\ndata: {{\"slot\":\"11708146\",\ndata: \"block_root\":\"{r2:#x}\",\"block_hash\":\"{h2:#x}\"}}\n\n"
            )
            .as_bytes(),
        );
        stream.extend_from_slice(
            b"event: light_client_optimistic_update\ndata: {\"attested_header\":{\"beacon\":{\"slot\":\"11708145\"}}}\n\n",
        );
        // 4. Incomplete frame at EOF without blank line must be discarded per WHATWG SSE spec.
        stream.extend_from_slice(
            format!("event: head\ndata: {{\"slot\":\"11708199\",\"block\":\"{r1:#x}\"}}\n").as_bytes(),
        );

        let mut reader = std::io::Cursor::new(stream);
        let mut line_buf = Vec::new();

        let (ev1, d1) = read_next_sse_frame(&mut reader, &mut line_buf).unwrap().unwrap();
        assert_eq!(
            parse_beacon_sse_event(&ev1, d1),
            Some(BeaconSseEvent::Head { slot: 11_708_145, block_root: r1 })
        );

        let (ev2, d2) = read_next_sse_frame(&mut reader, &mut line_buf).unwrap().unwrap();
        assert_eq!(
            parse_beacon_sse_event(&ev2, d2),
            Some(BeaconSseEvent::ExecutionPayload {
                slot: 11_708_146,
                block_root: r2,
                block_hash: h2,
            })
        );

        let (ev3, d3) = read_next_sse_frame(&mut reader, &mut line_buf).unwrap().unwrap();
        match parse_beacon_sse_event(&ev3, d3) {
            Some(BeaconSseEvent::OptimisticUpdate { slot, bytes }) => {
                assert_eq!(slot, 11_708_145);
                assert_eq!(parse_optimistic_attested_slot(&bytes), Some(11_708_145));
            }
            other => panic!("expected normalized OptimisticUpdate, got {other:?}"),
        }

        // Unparseable JSON is rejected upfront before touching mailbox.
        assert!(parse_beacon_sse_event("light_client_optimistic_update", Bytes::from_static(b"{}")).is_none());
        assert!(read_next_sse_frame(&mut reader, &mut line_buf).unwrap().is_none());
        assert_eq!(
            redact_beacon_origin("https://user:se/cret@my-beacon.example.com:5052/v1/API_KEY?token=abc"),
            "https://my-beacon.example.com:5052"
        );
    }

    #[test]
    fn sse_mailbox_coalesces_reorgs_lc_slots_and_wakes_on_disconnect() {
        let mailbox = BeaconSseMailbox::new();
        let stop = AtomicBool::new(false);

        let r10 = B256::repeat_byte(0x10);
        let r11 = B256::repeat_byte(0x11);
        let h10 = B256::repeat_byte(0xa0);
        let h11 = B256::repeat_byte(0xa1);

        mailbox.set_connected(true);
        mailbox.push(BeaconSseEvent::Head { slot: 11, block_root: r11 });
        // Intra-batch reorg to an earlier slot uses last-write-wins on head/payload.
        mailbox.push(BeaconSseEvent::Head { slot: 10, block_root: r10 });
        mailbox.push(BeaconSseEvent::ExecutionPayload {
            slot: 11,
            block_root: r11,
            block_hash: h11,
        });
        mailbox.push(BeaconSseEvent::ExecutionPayload {
            slot: 10,
            block_root: r10,
            block_hash: h10,
        });
        // Light-client updates keep highest attested slot.
        mailbox.push(BeaconSseEvent::OptimisticUpdate {
            slot: 11,
            bytes: MockHeadTracker::encode_optimistic(11, r11, h11),
        });
        mailbox.push(BeaconSseEvent::OptimisticUpdate {
            slot: 10,
            bytes: MockHeadTracker::encode_optimistic(10, r10, h10),
        });

        let start = std::time::Instant::now();
        assert!(mailbox.wait_for_wake(Duration::from_secs(5), &stop));
        assert!(start.elapsed() < Duration::from_millis(50));

        let batch = mailbox.drain();
        assert!(batch.connected);
        assert_eq!(batch.latest_head, Some((10, r10)));
        assert_eq!(batch.latest_execution_payload, Some((10, r10, h10)));
        assert_eq!(
            parse_optimistic_attested_slot(batch.optimistic_update.as_ref().unwrap()),
            Some(11)
        );

        // Transitioning `connected: true -> false` immediately wakes `wait_for_wake`.
        mailbox.set_connected(false);
        assert!(mailbox.wait_for_wake(Duration::from_millis(20), &stop));
        assert!(!mailbox.drain().connected);
    }

    #[test]
    fn sse_loop_failover_keepalive_only_rotation_400_fallback_and_stickiness() {
        let urls = vec![
            "https://no-sse.example.com".to_owned(),
            "https://keepalive-only.example.com".to_owned(),
            "https://pre-gloas.example.com".to_owned(),
        ];
        let preferred_url = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        let mailbox = BeaconSseMailbox::new();

        let r201 = B256::repeat_byte(0xc1);
        let r202 = B256::repeat_byte(0xc2);
        let mut reject_hits = 0usize;
        let mut keepalive_hits = 0usize;
        let mut fallback_400_hits = 0usize;
        let mut sse_streams = 0usize;

        struct EndlessComments;
        impl std::io::Read for EndlessComments {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                std::thread::sleep(Duration::from_millis(5));
                let line = b": keepalive\n";
                let n = line.len().min(buf.len());
                buf[..n].copy_from_slice(&line[..n]);
                Ok(n)
            }
        }

        run_sse_loop(
            &urls,
            &preferred_url,
            &stop,
            &mailbox,
            Duration::from_millis(1),
            Duration::from_millis(30),
            |sse_url, stream_fn| {
                if sse_url.starts_with("https://no-sse.example.com") {
                    reject_hits += 1;
                    return Some((200, false));
                }
                if sse_url.starts_with("https://keepalive-only.example.com") {
                    if sse_url.contains("execution_payload") {
                        keepalive_hits += 1;
                        let mut reader = std::io::BufReader::new(EndlessComments);
                        stream_fn(&mut reader);
                    }
                    return Some((200, true));
                }
                if sse_url.contains("execution_payload") {
                    fallback_400_hits += 1;
                    return Some((400, false));
                }
                sse_streams += 1;
                let root = if sse_streams == 1 { r201 } else { r202 };
                let slot = 200 + sse_streams as u64;
                let payload = format!(
                    "event: head\ndata: {{\"slot\":\"{slot}\",\"block\":\"{root:#x}\"}}\n\n"
                );
                let mut cur = std::io::Cursor::new(payload.into_bytes());
                stream_fn(&mut cur);
                if sse_streams >= 2 {
                    stop.store(true, Ordering::Relaxed);
                }
                Some((200, true))
            },
        );

        assert_eq!(reject_hits, 1, "should skip non-SSE endpoint");
        assert_eq!(keepalive_hits, 1, "keepalive-only stream with 0 events must time out and rotate");
        assert_eq!(fallback_400_hits, 1, "should cache 400 topic fallback per URL");
        assert_eq!(sse_streams, 2);
        assert_eq!(preferred_url.load(Ordering::Relaxed), 2);
        let batch = mailbox.drain();
        assert_eq!(batch.latest_head, Some((202, r202)));
    }

    #[test]
    fn sse_listener_skips_json_reject_falls_back_on_400_topics_and_reconnects_on_timeout() {
        use std::io::{Read, Write};
        use std::net::{TcpListener, TcpStream};

        let Ok(probe_listener) = TcpListener::bind("127.0.0.1:0") else {
            return;
        };
        let Ok(probe_addr) = probe_listener.local_addr() else {
            return;
        };
        if TcpStream::connect(probe_addr).is_err() {
            // Networkless sandbox blocks 127.0.0.1 connect; `sse_loop_failover_*` covers logic in-memory.
            return;
        }
        drop(probe_listener);

        // Endpoint 0: mimics PublicNode returning HTTP 200 with `application/json` error body.
        let reject_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let reject_addr = reject_listener.local_addr().unwrap();
        let reject_hits = Arc::new(AtomicUsize::new(0));
        let reject_hits_bg = Arc::clone(&reject_hits);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_r = Arc::clone(&stop);
        let reject_thread = std::thread::spawn(move || {
            let _ = reject_listener.set_nonblocking(true);
            while !stop_r.load(Ordering::Relaxed) {
                if let Ok((mut sock, _)) = reject_listener.accept() {
                    let _ = sock.set_nonblocking(false);
                    let mut req = [0u8; 1024];
                    let _ = sock.read(&mut req);
                    reject_hits_bg.fetch_add(1, Ordering::Relaxed);
                    let body = br#"{"code":-32001,"message":"Method /eth/v1/events is not allowed"}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = sock.write_all(resp.as_bytes());
                    let _ = sock.write_all(body);
                } else {
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        });

        let r201 = B256::repeat_byte(0xc1);
        let r202 = B256::repeat_byte(0xc2);
        let sse_listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let sse_addr2 = sse_listener2.local_addr().unwrap();
        let stop_s2 = Arc::clone(&stop);
        let sse_accept_thread = std::thread::spawn(move || {
            let mut stream_conn_num = 0usize;
            let mut holders = Vec::new();
            let _ = sse_listener2.set_nonblocking(true);
            while !stop_s2.load(Ordering::Relaxed) {
                let Ok((mut sock, _)) = sse_listener2.accept() else {
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                };
                let _ = sock.set_nonblocking(false);
                let mut req_buf = [0u8; 2048];
                let n = sock.read(&mut req_buf).unwrap_or(0);
                let req_str = String::from_utf8_lossy(&req_buf[..n]);
                if req_str.contains("execution_payload") {
                    let _ = sock.write_all(
                        b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: 27\r\nConnection: close\r\n\r\n{\"message\":\"invalid topic\"}",
                    );
                    continue;
                }
                stream_conn_num += 1;
                let slot_root = if stream_conn_num == 1 { (201u64, r201) } else { (202u64, r202) };
                let stop_hold = Arc::clone(&stop_s2);
                holders.push(std::thread::spawn(move || {
                    let _ = sock.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n\r\n",
                    );
                    let frame = format!(
                        "event: head\ndata: {{\"slot\":\"{}\",\"block\":\"{:#x}\"}}\n\n",
                        slot_root.0, slot_root.1
                    );
                    let _ = sock.write_all(frame.as_bytes());
                    let _ = sock.flush();
                    while !stop_hold.load(Ordering::Relaxed) {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                }));
            }
            for h in holders {
                let _ = h.join();
            }
        });

        let urls = format!("http://{reject_addr},http://{sse_addr2}");
        let source = HttpBeaconSource::new(urls, Duration::from_secs(3));
        let mailbox = BeaconSseMailbox::new();
        let handle = source
            .spawn_sse_listener_with_timeouts(
                Arc::clone(&stop),
                Arc::clone(&mailbox),
                Duration::from_millis(180),
                Duration::from_secs(5),
            )
            .unwrap();

        assert!(mailbox.wait_for_wake(Duration::from_secs(3), &stop));
        let b1 = mailbox.drain();
        assert_eq!(b1.latest_head, Some((201, r201)));
        assert_eq!(reject_hits.load(Ordering::Relaxed), 1);

        // Disconnect wakes immediately (`connected == false`), then reconnect delivers slot 202.
        let mut saw_disconnect_wake = false;
        let mut got_b2 = None;
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while std::time::Instant::now() < deadline {
            assert!(mailbox.wait_for_wake(Duration::from_secs(2), &stop));
            let b = mailbox.drain();
            if !b.connected && b.latest_head.is_none() {
                saw_disconnect_wake = true;
            }
            if b.latest_head.is_some() {
                got_b2 = b.latest_head;
                break;
            }
        }
        assert!(saw_disconnect_wake, "read timeout disconnect should wake ingest loop");
        assert_eq!(got_b2, Some((202, r202)));
        assert_eq!(reject_hits.load(Ordering::Relaxed), 1);

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
        let _ = reject_thread.join();
        let _ = sse_accept_thread.join();
    }

    #[test]
    fn step_with_sse_ingests_payloads_resists_stale_lc_and_preserves_batch_on_rest_error() {
        let dir = tempdir().unwrap();
        let cfg = test_config(8);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(
            NvmeTier::open(dir.path(), cfg.nvme.clone(), packs.deployment_id()).unwrap(),
        );
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let genesis_beacon = B256::repeat_byte(0x10);
        let state = Arc::new(NodeState::new(
            Arc::clone(&backend),
            cfg.clone(),
            genesis_view(genesis_hash),
        ));
        let beacon = MockBeaconSource::default();
        let fin_0 = MockHeadTracker::encode_finality(
            100,
            genesis_beacon,
            genesis_hash,
            100,
            genesis_beacon,
            genesis_hash,
        );
        let opt_0 = MockHeadTracker::encode_optimistic(100, genesis_beacon, genesis_hash);
        beacon.set_heads(fin_0.clone(), opt_0.clone());

        let head = MockHeadTracker::new(genesis_hash, 100, genesis_beacon);
        let mut ingestor =
            Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon.clone(), cfg);

        // Cold start syncs initial REST finality + optimistic once.
        let cold = ingestor
            .step_with_sse(SseBatch { connected: true, ..Default::default() }, true, true, None)
            .unwrap();
        assert_eq!(cold.tip_number, 0);
        assert!(state.health_status().sse_connected);
        assert_eq!(beacon.inner.lock().finality_fetches, 1);
        assert_eq!(beacon.inner.lock().optimistic_fetches, 1);

        // Build Block 1 (slot 101).
        let alice = Address::repeat_byte(0xaa);
        let mut ref_state = RefState::new();
        let bal1 = vec![AccountChanges {
            address: alice,
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(777))],
            ..Default::default()
        }];
        let root1 = ref_state.apply(&bal1);
        let b1 = B256::repeat_byte(0x21);
        let (h1, j1, _) = build_gloas_envelope_json(
            1,
            genesis_hash,
            root1,
            101,
            &encode_bal(&bal1),
            b1,
            genesis_beacon,
        );
        beacon.insert_envelope(b1, genesis_beacon, j1);

        // 1. SSE `execution_payload` arrives EVEN WHILE periodic REST finality reconcile returns 502:
        //    Must NOT discard the drained SSE batch (Block 1 still ingests cleanly)!
        beacon.inject_transient_failures(1);
        let head_env_before = beacon.inner.lock().head_envelope_fetches;
        let step1 = ingestor
            .step_with_sse(
                SseBatch {
                    connected: true,
                    latest_execution_payload: Some((101, b1, h1)),
                    ..Default::default()
                },
                false,
                true, // periodic REST finality reconcile requested and fails with 502!
                None,
            )
            .unwrap();
        assert_eq!(step1.applied_blocks, 1);
        assert_eq!(step1.tip_number, 1);
        assert_eq!(step1.tip_hash, h1);
        assert_eq!(beacon.inner.lock().finality_fetches, 2);
        assert_eq!(beacon.inner.lock().optimistic_fetches, 1, "zero redundant REST optimistic GETs");
        assert_eq!(beacon.inner.lock().head_envelope_fetches, head_env_before);
        assert_eq!(beacon.inner.lock().envelope_fetches, 1);

        // 2. Next slot (102) starts: SSE pushes fresh `light_client_optimistic_update` (slot 101):
        //    Even if `reconcile_optimistic_rest == true` was due, advancing via SSE skips REST!
        let b2 = B256::repeat_byte(0x22);
        let opt_1 = MockHeadTracker::encode_optimistic(101, b1, h1);
        let step2 = ingestor
            .step_with_sse(
                SseBatch {
                    connected: true,
                    latest_head: Some((102, b2)),
                    optimistic_update: Some(opt_1.clone()),
                    ..Default::default()
                },
                true,
                false,
                None,
            )
            .unwrap();
        assert!(step2.optimistic_changed);
        assert!(step2.optimistic_slot_advanced);
        assert_eq!(state.health_status().committee_slot, 101);
        assert_eq!(beacon.inner.lock().optimistic_fetches, 1, "advancing SSE optimistic skips REST");
        assert_eq!(beacon.inner.lock().envelope_fetches, 1, "zero HTTP GETs when block already ingested");

        // 3. Regression guard (P1): if SSE pushes a STALE optimistic update (`slot 100 < 101`)
        //    when `reconcile_optimistic_rest == true`, it MUST NOT suppress REST reconcile!
        let bal2 = vec![AccountChanges {
            address: alice,
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(888))],
            ..Default::default()
        }];
        let root2 = ref_state.apply(&bal2);
        let (h2, j2, _) =
            build_gloas_envelope_json(2, h1, root2, 102, &encode_bal(&bal2), b2, b1);
        beacon.insert_envelope(b2, b1, j2);
        let opt_2 = MockHeadTracker::encode_optimistic(102, b2, h2);
        beacon.set_heads(fin_0, opt_2);

        let stale_sse_opt = MockHeadTracker::encode_optimistic(100, genesis_beacon, genesis_hash);
        let step3 = ingestor
            .step_with_sse(
                SseBatch {
                    connected: true,
                    optimistic_update: Some(stale_sse_opt),
                    ..Default::default()
                },
                true,
                false,
                None,
            )
            .unwrap();
        assert!(step3.optimistic_slot_advanced);
        assert_eq!(step3.tip_number, 2);
        assert_eq!(step3.tip_hash, h2);
        assert_eq!(beacon.inner.lock().optimistic_fetches, 2, "stale SSE update must fall through to REST reconcile");

        // 4. SSE pushes `light_client_finality_update` finalizing Block 2 with ZERO REST GETs!
        let fin_2 = MockHeadTracker::encode_finality(102, b2, h2, 102, b2, h2);
        let step4 = ingestor
            .step_with_sse(
                SseBatch {
                    connected: true,
                    finality_update: Some(fin_2.clone()),
                    ..Default::default()
                },
                false,
                false,
                None,
            )
            .unwrap();
        assert!(step4.finality_advanced);
        assert_eq!(ingestor.pending_finalized_hash(), Some(h2));
        assert_eq!(state.head_files.read().finality.as_ref(), Some(&fin_2));
        assert_eq!(beacon.inner.lock().finality_fetches, 2);
    }
}
