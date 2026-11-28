//! Live Gloas beacon sync, parallel BAL prefetch, reorg recovery, and finalized
//! epoch materializer (`docs/origin-spec.md` §3, §4, §6, §7, §8, §9).
//!
//! Responsibilities:
//! - [`BeaconSource`] + [`HttpBeaconSource`]: Beacon API client for light-client
//!   bootstrap/updates/finality/optimistic endpoints, Gloas execution payload
//!   envelopes, and beacon header parent walking.
//! - [`prefetch_bal_subtrees`]: Concurrent pre-apply prefetch of cold account
//!   and finalized-contract storage subtrees from Tier 2 S3 into Tier 1 NVMe,
//!   bounded by `S3Config::max_in_flight`.
//! - [`FinalizedSubtreeTracker`]: Path-keyed epoch materializer that folds
//!   finalized `BlockTransition`s across `F+1..=F+k`, updates upper tries and
//!   bottom `SubtreeBlob`s cleanly (handling sparse tries crossing pack depth
//!   and shared node hashes across tries), collects overwritten finalized nodes
//!   for 256-block retention, updates `ContractMeta`, and builds [`EpochBatch`].
//! - [`Ingestor`]: End-to-end live loop enforcing the hard `state_root`
//!   invariant, handling unfinalized reorgs, flushing finalized S3 epochs,
//!   triggering NVMe Pareto rebalances, and updating `/head/*` + `/healthz`.

use crate::codec::{ContractMeta, PackDepth, SubtreeBlob, SubtreeKey};
use crate::config::OriginConfig;
use crate::packs::{EpochBatch, EpochFlushReport};
use crate::state::{BalState, BlockLayer, ReadView, StateError, UpperTrieUpdates};
use crate::store::{FinalizedBackend, ImmutableKind, ObjectStore, StoreError};
use crate::tiered::{RebalanceReport, TieredBackend};
use crate::trie_upd::{apply_parsed_bal, coalesce_bal, parse_bal, BlockTransition, TrieDelta, TrieError};
use alloy_eip7928::AccountChanges;
use alloy_primitives::{keccak256, Bytes, B256};
use alloy_rlp::Decodable;
use alloy_trie::{nodes::TrieNode, Nibbles, EMPTY_ROOT_HASH};
use ethlight_head::{
    resolve_gloas_envelope_with, ExecutionRef, FinalityAdvance as HeadFinalityAdvance, HeadState,
    OptimisticAdvance as HeadOptimisticAdvance, VerifiedEnvelope,
};
use parking_lot::Mutex;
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
/// unfinalized or finalized block.
pub const DEFAULT_MAX_CHAIN_WALK: usize = 256;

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
    /// Raw BAL bytes failed `keccak256(raw_bal) == header.block_access_list_hash`.
    BalHashMismatch {
        block_number: u64,
        block_hash: B256,
        expected: Option<B256>,
        actual: B256,
    },
    /// Broken parent chain, ancestor behind finalized block, or walk limit hit.
    ParentLinkage(String),
    /// Underlying S3/NVMe store error (`PreconditionFailed` is a fatal fence).
    Store(StoreError),
    /// `BalState` mutation error.
    State(StateError),
    /// MPT / BAL decode or update error.
    Trie(TrieError),
    /// Beacon light-client verification error.
    Head(String),
}

impl IngestError {
    /// Returns `true` for hard-halt invariants that must immediately stop the
    /// live ingest loop (`StateRootMismatch` or S3 split-brain CAS fence).
    pub fn is_fatal(&self) -> bool {
        matches!(
            self,
            IngestError::StateRootMismatch { .. }
                | IngestError::Store(StoreError::PreconditionFailed(_))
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
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PollReport {
    pub finality_advanced: bool,
    pub optimistic_changed: bool,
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
/// execution payload envelopes, and beacon parent-root walking.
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
}

/// Synchronous HTTP [`BeaconSource`] backed by `ureq = "3"`.
#[derive(Debug, Clone)]
pub struct HttpBeaconSource {
    base_url: String,
    timeout: Duration,
    agent: ureq::Agent,
}

impl HttpBeaconSource {
    /// Create a new HTTP beacon client with explicit `base_url` and request `timeout`.
    pub fn new(base_url: impl Into<String>, timeout: Duration) -> Self {
        let base_url = base_url.into().trim_end_matches('/').to_owned();
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(true)
            .timeout_global(Some(timeout))
            .build()
            .into();
        Self { base_url, timeout, agent }
    }

    /// Create a new HTTP beacon client with a sensible 15-second timeout.
    pub fn with_default_timeout(base_url: impl Into<String>) -> Self {
        Self::new(base_url, Duration::from_secs(15))
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    fn get_bytes(&self, path: &str) -> Result<Bytes, IngestError> {
        let url = format!("{}{path}", self.base_url);
        let mut res = self
            .agent
            .get(&url)
            .call()
            .map_err(|e| IngestError::Beacon(format!("GET {url}: {e}")))?;
        let vec = res
            .body_mut()
            .with_config()
            .limit(MAX_BEACON_BODY_BYTES)
            .read_to_vec()
            .map_err(|e| IngestError::Beacon(format!("read {url}: {e}")))?;
        Ok(Bytes::from(vec))
    }

    fn get_optional_bytes(&self, path: &str) -> Result<Option<Bytes>, IngestError> {
        let url = format!("{}{path}", self.base_url);
        match self.agent.get(&url).call() {
            Ok(mut res) => {
                let vec = res
                    .body_mut()
                    .with_config()
                    .limit(MAX_BEACON_BODY_BYTES)
                    .read_to_vec()
                    .map_err(|e| IngestError::Beacon(format!("read {url}: {e}")))?;
                Ok(Some(Bytes::from(vec)))
            }
            Err(ureq::Error::StatusCode(404)) => Ok(None),
            Err(e) => Err(IngestError::Beacon(format!("GET {url}: {e}"))),
        }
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

/// Collect all unique finalized bottom-subtree keys needed by `bal`, filter out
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

    let mut unique_keys: HashSet<SubtreeKey> = HashSet::with_capacity(coalesced.len() * 2);
    for ca in &coalesced {
        unique_keys.insert(SubtreeKey::account_for_owner(&ca.owner));

        // Only prefetch storage subtrees for contracts that already have finalized
        // metadata (brand-new contracts not in finalized storage have no S3 subtrees).
        if !ca.storage.is_empty() {
            if let Some(meta) = backend.contract_meta(&ca.owner) {
                for &(_, hashed_slot, _) in &ca.storage {
                    unique_keys.insert(SubtreeKey::storage_for(ca.owner, meta.depth, &hashed_slot));
                }
            }
        }
    }

    let total_keys = unique_keys.len();
    let mut warm_keys = 0usize;
    let mut absent_keys = 0usize;
    let mut cold_keys: Vec<SubtreeKey> = Vec::new();

    for key in unique_keys {
        // Skip keys that have no finalized entry in Tier 2 S3 PackStore.
        let expected_ptr = backend.packs().subtree_ptr(&key);
        if expected_ptr.is_empty() {
            absent_keys += 1;
            continue;
        }
        // Check if already warm in Tier 1 NVMe with matching authoritative PackPtr.
        match backend.nvme().get_subtree_zstd_checked(&key, expected_ptr) {
            Ok(Some(_)) => {
                warm_keys += 1;
            }
            Ok(None) => {
                cold_keys.push(key);
            }
            Err(_) => {
                backend.nvme().remove_subtree(&key);
                cold_keys.push(key);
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
                    let Some(&key) = cold_keys.get(idx) else {
                        break;
                    };
                    match backend.packs().get_subtree_zstd_with_ptr(&key) {
                        Ok(Some((fetched_ptr, blob))) => {
                            if let SubtreeKey::Storage { owner, .. } = key {
                                if let Some(meta) = backend.packs().contract_meta(&owner) {
                                    backend.nvme().upsert_contract_meta(
                                        owner,
                                        meta.depth,
                                        meta.approx_leaves,
                                        meta.approx_zstd_bytes,
                                    );
                                }
                                backend.nvme().record_storage_miss(owner, block_num);
                            }
                            if backend.packs().subtree_ptr(&key) == fetched_ptr {
                                let _ = backend.nvme().put_subtree_zstd_tagged(key, fetched_ptr, &blob);
                            }
                            fetched.fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(None) => {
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
// 5. FinalizedSubtreeTracker & Epoch Materializer
// ============================================================================

/// Adaptive storage pack depth selector matching `docs/origin-spec.md` §4.3.
pub fn choose_storage_pack_depth(leaf_count: u64) -> PackDepth {
    if leaf_count < 256 {
        PackDepth::D0
    } else if leaf_count < 4_096 {
        PackDepth::D2
    } else if leaf_count < 65_536 {
        PackDepth::D4
    } else {
        PackDepth::D6
    }
}

/// Full block transition retained in memory until committed to an S3 epoch pack.
#[derive(Debug, Clone)]
pub struct PendingBlock {
    pub number: u64,
    pub hash: B256,
    pub parent_hash: B256,
    pub state_root: B256,
    pub bal_hash: B256,
    pub raw_header: Bytes,
    pub raw_bal: Bytes,
    pub transition: BlockTransition,
}

/// Output of materializing pending finalized blocks (`F+1..=F+k`) into an S3
/// [`EpochBatch`] + atomic [`BalState`] upper-trie & retention updates.
#[derive(Debug)]
pub struct MaterializedEpoch {
    pub target_number: u64,
    pub target_hash: B256,
    pub target_state_root: B256,
    pub block_count: usize,
    pub batch: EpochBatch,
    pub upper_updates: UpperTrieUpdates,
    pub overwritten_finalized_nodes: Vec<(B256, Bytes)>,
}

/// Tracks unfinalized and beacon-finalized block transitions between S3 epoch
/// flushes and materializes coalesced finalized epochs cleanly.
///
/// Key invariants:
/// - Deltas are folded per `(owner_opt, path)` rather than by hash, so shared
///   identical trie nodes across distinct contracts or paths never interfere.
/// - Sparse tries whose shallowest node in a bucket sits deeper than `depth`
///   (due to an upper `Extension` crossing `depth`) resolve exact node paths
///   through the pre- and post-epoch upper tries.
/// - Every superseded finalized bottom-subtree node is collected for
///   `BalState`'s 256-block retention window.
#[derive(Debug, Default)]
pub struct FinalizedSubtreeTracker {
    /// Beacon-finalized blocks awaiting S3 epoch pack flush (oldest first).
    pending_finalized: VecDeque<PendingBlock>,
    /// Applied unfinalized blocks above `pending_finalized` (oldest first).
    unfinalized: VecDeque<PendingBlock>,
}

impl FinalizedSubtreeTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn pending_finalized_len(&self) -> usize {
        self.pending_finalized.len()
    }

    pub fn unfinalized_len(&self) -> usize {
        self.unfinalized.len()
    }

    pub fn latest_pending_finalized(&self) -> Option<&PendingBlock> {
        self.pending_finalized.back()
    }

    /// Record a newly applied unfinalized block transition.
    pub fn record_unfinalized(&mut self, block: PendingBlock) {
        self.unfinalized.push_back(block);
    }

    /// Drop orphaned unfinalized transitions above `ancestor_hash`.
    ///
    /// Returns `false` if `ancestor_hash` is behind a block already queued in
    /// `pending_finalized`.
    pub fn reorg_to(&mut self, ancestor_hash: B256, committed_finalized_hash: B256) -> bool {
        if let Some(last_fin) = self.pending_finalized.back() {
            if ancestor_hash == last_fin.hash {
                self.unfinalized.clear();
                return true;
            }
            if let Some(pos) = self.unfinalized.iter().position(|b| b.hash == ancestor_hash) {
                self.unfinalized.truncate(pos + 1);
                return true;
            }
            return false;
        }

        if ancestor_hash == committed_finalized_hash {
            self.unfinalized.clear();
            return true;
        }
        if let Some(pos) = self.unfinalized.iter().position(|b| b.hash == ancestor_hash) {
            self.unfinalized.truncate(pos + 1);
            return true;
        }
        false
    }

    /// Promote unfinalized blocks up through `finalized_hash` into the
    /// pending-finalized queue.
    ///
    /// Returns the number of newly promoted blocks (`0` if already finalized or
    /// if `finalized_hash` is not currently in `unfinalized`).
    pub fn mark_finalized_up_to(&mut self, finalized_hash: B256) -> usize {
        let Some(pos) = self.unfinalized.iter().position(|b| b.hash == finalized_hash) else {
            return 0;
        };
        let count = pos + 1;
        for _ in 0..count {
            if let Some(block) = self.unfinalized.pop_front() {
                self.pending_finalized.push_back(block);
            }
        }
        count
    }

    /// Clear the pending-finalized queue AFTER durable S3 + `BalState` commit.
    pub fn clear_pending_finalized(&mut self) {
        self.pending_finalized.clear();
    }

    /// Materialize all currently queued `pending_finalized` blocks (`F+1..=F+k`)
    /// into an [`EpochBatch`], [`UpperTrieUpdates`], and `overwritten_finalized_nodes`.
    ///
    /// This method is pure with respect to `self`: it does NOT drain
    /// `pending_finalized`, so a failed S3 commit leaves the tracker intact.
    pub fn materialize_pending_epoch<S: ObjectStore>(
        &self,
        view: &ReadView,
        backend: &TieredBackend<S>,
        config: &OriginConfig,
    ) -> Result<Option<MaterializedEpoch>, IngestError> {
        if self.pending_finalized.is_empty() {
            return Ok(None);
        }
        let blocks: Vec<PendingBlock> = self.pending_finalized.iter().cloned().collect();
        let mat = materialize_epoch_blocks(&blocks, view, backend, config)?;
        Ok(Some(mat))
    }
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
            self.net_written.insert(*path, (*new_hash, Bytes::from(rlp.clone())));
        }
    }

    fn is_noop(&self) -> bool {
        self.net_written.is_empty() && self.orig_deleted.is_empty()
    }
}

/// Standalone pure epoch materializer over finalized blocks `F+1..=F+k`.
pub fn materialize_epoch_blocks<S: ObjectStore>(
    blocks: &[PendingBlock],
    view: &ReadView,
    backend: &TieredBackend<S>,
    config: &OriginConfig,
) -> Result<MaterializedEpoch, IngestError> {
    let last = blocks
        .last()
        .ok_or_else(|| IngestError::ParentLinkage("cannot materialize empty epoch".into()))?;

    let mut batch = EpochBatch {
        finalized_number: last.number,
        finalized_hash: last.hash,
        finalized_state_root: last.state_root,
        ..Default::default()
    };
    let mut upper_updates = UpperTrieUpdates::default();
    let mut overwritten_map: HashMap<B256, Bytes> = HashMap::new();

    // 1. Fold account trie deltas & per-contract storage trie deltas by (owner_opt, path),
    //    and collect write-once immutables (headers, BALs, bytecodes).
    let mut acct_folded = FoldedTrieDelta {
        final_root: view.finalized_state_root,
        ..Default::default()
    };
    let mut storage_folded: HashMap<B256, FoldedTrieDelta> = HashMap::new();

    for b in blocks {
        if !b.raw_header.is_empty() {
            batch.immutables.push((ImmutableKind::Header, b.hash, b.raw_header.clone()));
        }
        if !b.raw_bal.is_empty() {
            batch.immutables.push((ImmutableKind::Bal, b.bal_hash, b.raw_bal.clone()));
        }
        for (&code_hash, code) in &b.transition.new_bytecodes {
            if !code.is_empty() {
                batch.immutables.push((ImmutableKind::Bytecode, code_hash, code.clone()));
            }
        }

        acct_folded.apply_block_delta(&b.transition.account_delta);
        for (&owner, delta) in &b.transition.storage_deltas {
            storage_folded.entry(owner).or_default().apply_block_delta(delta);
        }
    }

    // 2. Materialize account trie (fixed PackDepth::D6).
    if !acct_folded.is_noop() {
        let mut new_upper_account = (*view.upper_account).clone();
        let acct_upper_ops = apply_upper_delta(
            &acct_folded,
            PackDepth::D6,
            &mut new_upper_account,
            &mut overwritten_map,
        );
        for (path, val) in acct_upper_ops {
            batch.upper_account_updates.push((path, val.clone()));
            upper_updates.account.push((path, val));
        }

        materialize_bottom_subtrees(
            None,
            PackDepth::D6,
            &acct_folded,
            &view.upper_account,
            &new_upper_account,
            backend,
            config.packs.zstd_level,
            &mut batch.subtrees,
            &mut batch.deleted_subtrees,
            &mut overwritten_map,
        )?;
    }

    // 3. Materialize each touched contract's storage trie independently.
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
            view,
            backend,
            config.packs.zstd_level,
            &mut batch,
            &mut upper_updates,
            &mut overwritten_map,
        )?;
    }

    let overwritten_finalized_nodes: Vec<(B256, Bytes)> = overwritten_map.into_iter().collect();

    Ok(MaterializedEpoch {
        target_number: last.number,
        target_hash: last.hash,
        target_state_root: last.state_root,
        block_count: blocks.len(),
        batch,
        upper_updates,
        overwritten_finalized_nodes,
    })
}

/// Apply upper-trie (`path.len() < depth`) changes from `folded` onto `upper_map`,
/// recording any overwritten/deleted upper nodes in `overwritten_map`.
fn apply_upper_delta(
    folded: &FoldedTrieDelta,
    depth: PackDepth,
    upper_map: &mut HashMap<Nibbles, Bytes>,
    overwritten_map: &mut HashMap<B256, Bytes>,
) -> Vec<(Nibbles, Option<Bytes>)> {
    let depth_nibbles = depth.nibbles();
    if depth_nibbles == 0 {
        return Vec::new();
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
        match folded.net_written.get(&path) {
            Some((_, new_rlp)) => {
                if upper_map.get(&path) != Some(new_rlp) {
                    if let Some(old_rlp) = upper_map.insert(path, new_rlp.clone()) {
                        overwritten_map.insert(keccak256(&old_rlp), old_rlp);
                    }
                    ops.push((path, Some(new_rlp.clone())));
                }
            }
            None => {
                if let Some(old_rlp) = upper_map.remove(&path) {
                    overwritten_map.insert(keccak256(&old_rlp), old_rlp);
                    ops.push((path, None));
                }
            }
        }
    }
    ops
}

/// Materialize all touched bottom subtrees (`path.len() >= depth`) for either
/// the account trie (`owner = None`) or one contract's storage trie (`owner = Some`).
///
/// Returns `(delta_leaves, delta_zstd_bytes)` across all touched buckets.
#[allow(clippy::too_many_arguments)]
fn materialize_bottom_subtrees<S: ObjectStore>(
    owner: Option<B256>,
    depth: PackDepth,
    folded: &FoldedTrieDelta,
    old_upper: &HashMap<Nibbles, Bytes>,
    new_upper: &HashMap<Nibbles, Bytes>,
    backend: &TieredBackend<S>,
    zstd_level: i32,
    out_subtrees: &mut Vec<(SubtreeKey, Vec<u8>)>,
    out_deleted: &mut Vec<SubtreeKey>,
    overwritten_map: &mut HashMap<B256, Bytes>,
) -> Result<(i64, i64), IngestError> {
    let depth_nibbles = depth.nibbles();

    // Partition touched bottom paths by bucket prefix.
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

    for prefix in prefixes {
        let (written, deleted_paths) = buckets.remove(&prefix).unwrap();
        let key = match owner {
            None => SubtreeKey::Account(prefix),
            Some(owner_hash) => SubtreeKey::Storage { owner: owner_hash, depth, prefix },
        };

        // 1. Load existing finalized SubtreeBlob (if any) and index its nodes by path.
        let existing_zstd = backend.get_subtree_zstd(&key)?;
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

            let old_root_path = find_subtree_root_in_upper(
                old_upper,
                depth,
                prefix,
                Some(old_blob.root_hash),
            )
            .map(|(p, _)| p)
            .unwrap_or_else(|| prefix_to_nibbles(prefix, depth_nibbles));

            index_subtree_by_path(
                old_root_path,
                old_blob.root_hash,
                &old_by_hash,
                &mut live_by_path,
            )?;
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
            match find_subtree_root_in_upper(new_upper, depth, prefix, None) {
                Some(found) => Some(found),
                None => {
                    // Only treat as absent if `new_upper` is populated or `live_by_path` is empty;
                    // for empty tries or when all nodes in this bucket were deleted, emit tombstone.
                    if live_by_path.is_empty() || !new_upper.is_empty() {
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
                // Subtree became completely empty: tombstone and retain all old nodes.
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
                let new_nodes = collect_canonical_bfs(&live_by_path, root_path, root_hash)?;
                let new_hashes: HashSet<B256> = new_nodes.iter().map(|n| keccak256(n)).collect();
                for (h, rlp) in old_nodes {
                    if !new_hashes.contains(&h) {
                        overwritten_map.insert(h, rlp);
                    }
                }

                let blob = SubtreeBlob::new(root_hash, new_nodes);
                let new_leaf_count = count_leaves_in_blob(&blob) as i64;
                let encoded = blob.encode_zstd(zstd_level).map_err(|e| {
                    IngestError::Store(StoreError::Backend(format!(
                        "encode subtree {key:?}: {e}"
                    )))
                })?;
                let new_zstd_len = encoded.len() as i64;
                out_subtrees.push((key, encoded));
                leaf_delta += new_leaf_count - old_leaf_count;
                zstd_delta += new_zstd_len - old_zstd_len;
            }
        }
    }

    Ok((leaf_delta, zstd_delta))
}

/// Materialize one contract's finalized storage trie updates, updating
/// `upper_storage`, bottom `SubtreeBlob`s, `ContractMeta`, and handling
/// brand-new contracts, emptied contracts, and `D0 -> D2` depth splits.
#[allow(clippy::too_many_arguments)]
fn materialize_contract_storage<S: ObjectStore>(
    owner: B256,
    folded: &FoldedTrieDelta,
    view: &ReadView,
    backend: &TieredBackend<S>,
    zstd_level: i32,
    batch: &mut EpochBatch,
    upper_updates: &mut UpperTrieUpdates,
    overwritten_map: &mut HashMap<B256, Bytes>,
) -> Result<(), IngestError> {
    let existing_meta = backend.contract_meta(&owner);

    // Extract this contract's pre-epoch upper storage slice.
    let old_owner_upper: HashMap<Nibbles, Bytes> = view
        .upper_storage
        .iter()
        .filter_map(|(&(o, p), v)| (o == owner).then_some((p, v.clone())))
        .collect();

    // Case A: Brand-new contract (not previously in finalized storage).
    let Some(mut meta) = existing_meta else {
        if folded.final_root == EMPTY_ROOT_HASH || folded.net_written.is_empty() {
            return Ok(());
        }
        // Full storage trie sits in `folded.net_written`; count leaves and pick adaptive depth.
        let full_nodes =
            collect_canonical_bfs(&folded.net_written, Nibbles::default(), folded.final_root)?;
        let leaf_count = count_leaves_in_nodes(&full_nodes);
        let depth = choose_storage_pack_depth(leaf_count);

        let mut new_owner_upper: HashMap<Nibbles, Bytes> = HashMap::new();
        let upper_ops = apply_upper_delta(folded, depth, &mut new_owner_upper, overwritten_map);
        for (path, val) in upper_ops {
            batch.upper_storage_updates.push(((owner, path), val.clone()));
            upper_updates.storage.push(((owner, path), val));
        }

        let (_, zstd_delta) = materialize_bottom_subtrees(
            Some(owner),
            depth,
            folded,
            &old_owner_upper,
            &new_owner_upper,
            backend,
            zstd_level,
            &mut batch.subtrees,
            &mut batch.deleted_subtrees,
            overwritten_map,
        )?;
        let new_meta = ContractMeta::new(depth, leaf_count, zstd_delta.max(0) as u64);
        batch.contract_meta_updates.push((owner, Some(new_meta)));
        return Ok(());
    };

    // Case B: Existing contract at `PackDepth::D0` — check if it grew enough to split to `D2`.
    if meta.depth == PackDepth::D0 && folded.final_root != EMPTY_ROOT_HASH {
        let d0_key = SubtreeKey::Storage { owner, depth: PackDepth::D0, prefix: 0 };
        let mut live_by_path: HashMap<Nibbles, (B256, Bytes)> = HashMap::new();
        let mut old_nodes: Vec<(B256, Bytes)> = Vec::new();
        if let Some(compressed) = backend.get_subtree_zstd(&d0_key)? {
            let old_blob = SubtreeBlob::decode_zstd(&compressed).map_err(|e| {
                IngestError::Store(StoreError::Backend(format!("decode D0 subtree {owner:#x}: {e}")))
            })?;
            let mut old_by_hash = HashMap::with_capacity(old_blob.nodes.len());
            for node in &old_blob.nodes {
                let h = keccak256(node);
                old_nodes.push((h, node.clone()));
                old_by_hash.insert(h, node.clone());
            }
            index_subtree_by_path(
                Nibbles::default(),
                old_blob.root_hash,
                &old_by_hash,
                &mut live_by_path,
            )?;
        }
        for &del_path in folded.orig_deleted.keys() {
            if !folded.net_written.contains_key(&del_path) {
                live_by_path.remove(&del_path);
            }
        }
        for (&wr_path, (h, rlp)) in &folded.net_written {
            live_by_path.insert(wr_path, (*h, rlp.clone()));
        }

        let new_nodes = collect_canonical_bfs(&live_by_path, Nibbles::default(), folded.final_root)?;
        let leaf_count = count_leaves_in_nodes(&new_nodes);
        let single_blob = SubtreeBlob::new(folded.final_root, new_nodes);
        let single_zstd = single_blob
            .encode_zstd(zstd_level)
            .map_err(|e| IngestError::Store(StoreError::Backend(format!("encode D0 blob: {e}"))))?;

        if leaf_count > 256 || single_zstd.len() > 16 * 1024 {
            // Split D0 -> D2: delete old D0 blob, retain all old D0 nodes for 256-block safety,
            // and emit new D2 upper + bottom subtrees.
            batch.deleted_subtrees.push(d0_key);
            for (h, rlp) in old_nodes {
                overwritten_map.insert(h, rlp);
            }

            let split_depth = PackDepth::D2;
            let split_folded = FoldedTrieDelta {
                net_written: live_by_path,
                orig_deleted: HashMap::new(),
                final_root: folded.final_root,
            };
            let mut new_owner_upper = HashMap::new();
            let upper_ops =
                apply_upper_delta(&split_folded, split_depth, &mut new_owner_upper, overwritten_map);
            for (path, val) in upper_ops {
                batch.upper_storage_updates.push(((owner, path), val.clone()));
                upper_updates.storage.push(((owner, path), val));
            }
            let (_, zstd_bytes) = materialize_bottom_subtrees(
                Some(owner),
                split_depth,
                &split_folded,
                &HashMap::new(),
                &new_owner_upper,
                backend,
                zstd_level,
                &mut batch.subtrees,
                &mut batch.deleted_subtrees,
                overwritten_map,
            )?;
            meta.depth = split_depth;
            meta.approx_leaves = leaf_count;
            meta.approx_zstd_bytes = zstd_bytes.max(0) as u64;
            meta.pinned = false;
            batch.contract_meta_updates.push((owner, Some(meta)));
            return Ok(());
        } else {
            let new_hashes: HashSet<B256> =
                single_blob.nodes.iter().map(|n| keccak256(n)).collect();
            for (h, rlp) in old_nodes {
                if !new_hashes.contains(&h) {
                    overwritten_map.insert(h, rlp);
                }
            }
            meta.approx_leaves = leaf_count;
            meta.approx_zstd_bytes = single_zstd.len() as u64;
            batch.subtrees.push((d0_key, single_zstd));
            batch.contract_meta_updates.push((owner, Some(meta)));
            return Ok(());
        }
    }

    // Case C: Existing contract at its current depth (including emptying a D0/D2/D4/D6 contract).
    let mut new_owner_upper = old_owner_upper.clone();
    let upper_ops = apply_upper_delta(folded, meta.depth, &mut new_owner_upper, overwritten_map);
    for (path, val) in upper_ops {
        batch.upper_storage_updates.push(((owner, path), val.clone()));
        upper_updates.storage.push(((owner, path), val));
    }

    let (leaf_delta, zstd_delta) = materialize_bottom_subtrees(
        Some(owner),
        meta.depth,
        folded,
        &old_owner_upper,
        &new_owner_upper,
        backend,
        zstd_level,
        &mut batch.subtrees,
        &mut batch.deleted_subtrees,
        overwritten_map,
    )?;

    if folded.final_root == EMPTY_ROOT_HASH {
        // Ensure any lingering upper storage nodes for this owner are cleaned up.
        for (path, old_rlp) in new_owner_upper {
            overwritten_map.insert(keccak256(&old_rlp), old_rlp);
            batch.upper_storage_updates.push(((owner, path), None));
            upper_updates.storage.push(((owner, path), None));
        }
        batch.contract_meta_updates.push((owner, None));
    } else {
        meta.approx_leaves = add_signed_u64(meta.approx_leaves, leaf_delta);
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

/// Extract the leading `depth_nibbles` of `path` as a big-endian `u32` prefix.
fn nibbles_prefix_u32(path: &Nibbles, depth_nibbles: usize) -> Option<u32> {
    if path.len() < depth_nibbles {
        return None;
    }
    let mut prefix: u32 = 0;
    for i in 0..depth_nibbles {
        prefix = (prefix << 4) | (path.get_unchecked(i) as u32);
    }
    Some(prefix)
}

/// Inverse of [`nibbles_prefix_u32`]: reconstruct a `depth_nibbles`-long `Nibbles`.
fn prefix_to_nibbles(prefix: u32, depth_nibbles: usize) -> Nibbles {
    let mut out = Nibbles::default();
    for i in 0..depth_nibbles {
        let shift = (depth_nibbles - 1 - i) * 4;
        out.push(((prefix >> shift) & 0x0f) as u8);
    }
    out
}

/// Locate the unique bottom-subtree root `(child_path, child_hash)` inside
/// bucket `prefix` (of depth `depth`) referenced by an upper-trie ancestor in
/// `upper`.
///
/// Checks at most `depth.nibbles()` strict prefixes of `prefix` in `upper` (O(1)),
/// cleanly handling sparse tries where an upper `Extension` jumps past `depth`.
fn find_subtree_root_in_upper(
    upper: &HashMap<Nibbles, Bytes>,
    depth: PackDepth,
    prefix: u32,
    expected_hash: Option<B256>,
) -> Option<(Nibbles, B256)> {
    let depth_nibbles = depth.nibbles();
    if depth_nibbles == 0 {
        return None;
    }
    let prefix_nib = prefix_to_nibbles(prefix, depth_nibbles);
    for len in 0..depth_nibbles {
        let anc = prefix_nib.slice(..len);
        let Some(rlp) = upper.get(&anc) else { continue };
        let Ok(kids) = ethlight_tile::children(&anc, rlp) else { continue };
        for (child_path, child_hash) in kids {
            if nibbles_prefix_u32(&child_path, depth_nibbles) == Some(prefix) {
                if expected_hash.is_none() || expected_hash == Some(child_hash) {
                    return Some((child_path, child_hash));
                }
            }
        }
    }
    None
}

/// Walk an existing `SubtreeBlob` via BFS from `(root_path, root_hash)` and
/// populate `out_by_path: HashMap<Nibbles, (B256, Bytes)>`.
fn index_subtree_by_path(
    root_path: Nibbles,
    root_hash: B256,
    by_hash: &HashMap<B256, Bytes>,
    out_by_path: &mut HashMap<Nibbles, (B256, Bytes)>,
) -> Result<(), IngestError> {
    let mut queue = VecDeque::new();
    queue.push_back((root_path, root_hash));
    while let Some((path, hash)) = queue.pop_front() {
        let rlp = by_hash.get(&hash).ok_or_else(|| {
            IngestError::Store(StoreError::Backend(format!(
                "existing subtree missing child node {hash:#x} at {path:?}"
            )))
        })?;
        out_by_path.insert(path, (hash, rlp.clone()));
        let kids = ethlight_tile::children(&path, rlp)
            .map_err(|e| IngestError::Trie(TrieError::Decode(format!("subtree node rlp: {e}"))))?;
        for (child_path, child_hash) in kids {
            queue.push_back((child_path, child_hash));
        }
    }
    Ok(())
}

/// Collect live nodes reachable from `(root_path, root_hash)` in canonical
/// `ethlight_tile` BFS level/path order, hash-checking every node.
fn collect_canonical_bfs(
    live_by_path: &HashMap<Nibbles, (B256, Bytes)>,
    root_path: Nibbles,
    root_hash: B256,
) -> Result<Vec<Bytes>, IngestError> {
    let mut nodes = Vec::new();
    let mut level = vec![(root_path, root_hash)];
    while !level.is_empty() {
        let mut next = Vec::new();
        for (path, expected_hash) in level {
            let (stored_hash, rlp) = live_by_path.get(&path).ok_or_else(|| {
                IngestError::Trie(TrieError::MissingNode(path, expected_hash))
            })?;
            if *stored_hash != expected_hash || keccak256(rlp) != expected_hash {
                return Err(IngestError::Trie(TrieError::CorruptNode {
                    path,
                    expected: expected_hash,
                    actual: keccak256(rlp),
                }));
            }
            let kids = ethlight_tile::children(&path, rlp).map_err(|e| {
                IngestError::Trie(TrieError::Decode(format!("canonical bfs rlp: {e}")))
            })?;
            next.extend(kids);
            nodes.push(rlp.clone());
        }
        level = next;
    }
    Ok(nodes)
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

/// Live Gloas beacon follower, parallel BAL prefetcher, reorg handler, and
/// S3 epoch finalizer.
pub struct Ingestor<S: ObjectStore, C: BeaconSource, H: HeadTracker = HeadState> {
    head: H,
    backend: Arc<TieredBackend<S>>,
    state: Arc<BalState<Arc<TieredBackend<S>>>>,
    beacon: C,
    config: OriginConfig,
    tracker: FinalizedSubtreeTracker,
    max_slot_walk: usize,
    max_chain_walk: usize,
    s3_puts: u64,
    s3_errors: u64,
    last_applied_slot: u64,
}

impl<S: ObjectStore, C: BeaconSource, H: HeadTracker> Ingestor<S, C, H> {
    /// Construct a new live [`Ingestor`].
    pub fn new(
        head: H,
        backend: Arc<TieredBackend<S>>,
        state: Arc<BalState<Arc<TieredBackend<S>>>>,
        beacon: C,
        config: OriginConfig,
    ) -> Self {
        let initial_slot = head.finalized().beacon_slot;
        Self {
            head,
            backend,
            state,
            beacon,
            config,
            tracker: FinalizedSubtreeTracker::new(),
            max_slot_walk: DEFAULT_MAX_SLOT_WALK,
            max_chain_walk: DEFAULT_MAX_CHAIN_WALK,
            s3_puts: 0,
            s3_errors: 0,
            last_applied_slot: initial_slot,
        }
    }

    /// Customize beacon slot-walk and execution chain-walk limits.
    pub fn with_walk_limits(mut self, max_slot_walk: usize, max_chain_walk: usize) -> Self {
        self.max_slot_walk = max_slot_walk;
        self.max_chain_walk = max_chain_walk;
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

    pub fn state(&self) -> &Arc<BalState<Arc<TieredBackend<S>>>> {
        &self.state
    }

    pub fn beacon(&self) -> &C {
        &self.beacon
    }

    pub fn config(&self) -> &OriginConfig {
        &self.config
    }

    pub fn tracker(&self) -> &FinalizedSubtreeTracker {
        &self.tracker
    }

    /// Apply a single cryptographically verified Gloas block envelope directly
    /// on top of the current tip.
    ///
    /// **HARD INVARIANT:** Verifies `keccak256(raw_bal) == header.block_access_list_hash`,
    /// runs parallel subtree prefetch, applies the BAL to a pinned `ReadView`,
    /// and asserts `transition.new_state_root == header.state_root`. On any
    /// mismatch, `BalState::push_unfinalized` is **NEVER** called and
    /// `Err(IngestError::StateRootMismatch { .. })` is returned.
    pub fn apply_verified_envelope(
        &mut self,
        env: &VerifiedEnvelope,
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

        // HARD INVARIANT: exact state_root match before touching BalState.
        if transition.new_state_root != env.header.state_root {
            tracing::error!(
                block_number = env.header.number,
                block_hash = %env.header.hash,
                bal_hash = %expected_bal_hash,
                expected = %env.header.state_root,
                computed = %transition.new_state_root,
                touched_accounts = transition.touched_accounts.len(),
                "HARD HALT: recomputed state_root mismatch"
            );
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
            raw_header.clone(),
            raw_bal.clone(),
            transition.clone(),
        );
        self.state.push_unfinalized(layer)?;
        self.tracker.record_unfinalized(PendingBlock {
            number: env.header.number,
            hash: env.header.hash,
            parent_hash: env.header.parent_hash,
            state_root: env.header.state_root,
            bal_hash: expected_bal_hash,
            raw_header,
            raw_bal,
            transition,
        });
        self.backend.set_current_block(env.header.number);
        if let Some(slot) = env.header.slot_number {
            self.last_applied_slot = self.last_applied_slot.max(slot);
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
        if let Some(last_pending_fin) = self.tracker.latest_pending_finalized() {
            if let Some(anc_num) = find_block_number_in_view(&view, ancestor) {
                if anc_num < last_pending_fin.number {
                    return Err(IngestError::ParentLinkage(format!(
                        "cannot reorg to block {anc_num} ({ancestor:#x}) behind beacon-finalized block {} ({:#x})",
                        last_pending_fin.number, last_pending_fin.hash
                    )));
                }
            }
        }

        let mut reorged_blocks = 0usize;
        if ancestor != view.tip_hash {
            reorged_blocks = self.state.reorg_to(ancestor)?;
            if !self.tracker.reorg_to(ancestor, view.finalized_hash) {
                return Err(IngestError::ParentLinkage(format!(
                    "tracker could not reorg to ancestor {ancestor:#x}"
                )));
            }
        }

        for env in to_apply {
            self.apply_verified_envelope(env)?;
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

    /// Locate the highest common ancestor between `envelopes` and `view`
    /// (checking unfinalized RAM layers, spilled WAL layers, and `finalized_hash`).
    fn find_common_ancestor(
        &self,
        view: &ReadView,
        envelopes: &[VerifiedEnvelope],
    ) -> Result<(B256, usize), IngestError> {
        // Walk from newest to oldest to find the highest block already known.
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

    /// Execute one live beacon poll cycle:
    /// 1. Fetch & verify finality + optimistic updates (syncing period updates if needed)
    ///    and cache verified `/head/finality` & `/head/optimistic` JSON on `BalState`.
    /// 2. Resolve verified Gloas envelopes from the beacon tip back to a known ancestor,
    ///    reorging if needed and applying each block.
    /// 3. Advance beacon finality when `head.finalized().el_hash` advances.
    /// 4. Flush S3 epoch pack + advance `BalState` finality + run NVMe Pareto rebalance
    ///    when `pending_finalized_len >= config.packs.epoch_flush_blocks`.
    /// 5. Refresh `/healthz` metrics on `BalState`.
    pub fn poll_once(&mut self, now_unix: Option<u64>) -> Result<PollReport, IngestError> {
        let mut report = PollReport::default();

        // 1a. Fetch & verify finality update (pulling sync-committee period updates if needed).
        let finality_bytes = self.beacon.fetch_finality_update()?;
        self.sync_period_updates_for(&finality_bytes, now_unix)?;
        let fin_adv = self
            .head
            .apply_finality_update(&finality_bytes, now_unix)
            .map_err(IngestError::Head)?;
        self.state.set_finality_update(finality_bytes);
        report.finality_advanced = fin_adv.finalized_advanced;

        // 1b. Fetch & verify optimistic update.
        let opt_bytes = self.beacon.fetch_optimistic_update()?;
        self.sync_period_updates_for(&opt_bytes, now_unix)?;
        let opt_slot = parse_optimistic_attested_slot(&opt_bytes);
        if opt_slot.is_none_or(|s| s >= self.head.beacon_slot()) {
            let opt_adv = self
                .head
                .apply_optimistic_update(&opt_bytes, now_unix)
                .map_err(IngestError::Head)?;
            self.state.set_optimistic_update(opt_bytes);
            report.optimistic_changed = opt_adv.el_changed;
        }

        // 2. Sync execution chain from beacon selected tip back to a known ancestor.
        let selected = self.head.selected();
        let view = self.state.snapshot();
        if selected.el_hash != view.tip_hash {
            if is_known_in_view(&view, selected.el_hash) {
                // Canonical tip rolled back to an already-known unfinalized ancestor.
                if let Some(last_pending_fin) = self.tracker.latest_pending_finalized() {
                    if let Some(sel_num) = find_block_number_in_view(&view, selected.el_hash) {
                        if sel_num < last_pending_fin.number {
                            return Err(IngestError::ParentLinkage(format!(
                                "selected tip {:#x} is behind beacon-finalized block {}",
                                selected.el_hash, last_pending_fin.number
                            )));
                        }
                    }
                }
                let dropped = self.state.reorg_to(selected.el_hash)?;
                if !self.tracker.reorg_to(selected.el_hash, view.finalized_hash) {
                    return Err(IngestError::ParentLinkage(format!(
                        "tracker could not reorg to {:#x}",
                        selected.el_hash
                    )));
                }
                report.reorged_blocks = dropped;
            } else {
                let chain = self.resolve_chain_to_known_ancestor(&view, selected)?;
                let applied = self.apply_chain_to_tip(&chain)?;
                report.reorged_blocks = applied.reorged_blocks;
                report.applied_blocks = applied.applied_blocks;
            }
        }

        // 3. Advance beacon finality if finalized EL hash is now in our canonical chain.
        let fin_el_hash = self.head.finalized().el_hash;
        let promoted = self.tracker.mark_finalized_up_to(fin_el_hash);
        if promoted > 0 {
            report.finality_advanced = true;
        }

        // 4. Flush pending finalized epoch to S3 once we have >= epoch_flush_blocks.
        if self.tracker.pending_finalized_len() as u64 >= self.config.packs.epoch_flush_blocks {
            if let Some((flush_report, rebal_report)) = self.flush_pending_epoch_inner()? {
                report.epoch_flushed = Some(flush_report);
                report.rebalance = rebal_report;
            }
        }

        // 5. Refresh `/healthz` metrics.
        self.refresh_health_metrics();
        let after = self.state.snapshot();
        report.tip_number = after.tip_number;
        report.tip_hash = after.tip_hash;
        report.finalized_number = after.finalized_number;
        report.finalized_hash = after.finalized_hash;
        Ok(report)
    }

    /// Durably flush all currently pending finalized blocks (`F+1..=F+k`) to
    /// Tier 2 S3 + Tier 1 NVMe, atomically advance `BalState` finality + 256-block
    /// retention, and execute Pareto NVMe rebalancing.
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
        let view = self.state.snapshot();
        let Some(mat) =
            self.tracker.materialize_pending_epoch(&view, &self.backend, &self.config)?
        else {
            return Ok(None);
        };

        // 1. Authoritative S3 pack + CAS manifest commit (and NVMe write-through).
        let flush_report = match self.backend.commit_finalized_epoch(mat.batch) {
            Ok(r) => r,
            Err(e) => {
                self.s3_errors = self.s3_errors.saturating_add(1);
                return Err(IngestError::Store(e));
            }
        };

        // Count S3 PUTs performed by this epoch commit (mutable + immutable + ckpt + manifests).
        let mut puts = 2u64; // versioned manifest + head manifest.json
        if flush_report.mutable_pack_id.is_some() {
            puts += 1;
        }
        if flush_report.immutable_pack_id.is_some() {
            puts += 1;
        }
        if flush_report.checkpoint_seq.is_some() {
            puts += 1;
        }
        self.s3_puts = self.s3_puts.saturating_add(puts);

        // 2. Atomic ReadView swap: publish finalized upper tries & 256-block retention.
        self.state.advance_finality_with_upper(
            mat.target_hash,
            mat.overwritten_finalized_nodes,
            mat.upper_updates,
        )?;
        self.tracker.clear_pending_finalized();

        // 3. Pareto NVMe rebalancing (promote hot contracts / demote cold ones).
        let plan = self.backend.nvme().plan_rebalance(Some(mat.target_number));
        let rebal_report = if !plan.promote.is_empty() || !plan.demote.is_empty() {
            match self.backend.execute_rebalance(&plan) {
                Ok(r) => Some(r),
                Err(e) => {
                    self.s3_errors = self.s3_errors.saturating_add(1);
                    return Err(IngestError::Store(e));
                }
            }
        } else {
            None
        };

        Ok(Some((flush_report, rebal_report)))
    }

    /// Graceful continuous ingest loop.
    ///
    /// Halts immediately on fatal errors (`StateRootMismatch` or S3 split-brain
    /// `StoreError::PreconditionFailed`). Logs transient errors and retries after
    /// `poll_interval`. Flushes any pending finalized epoch when `shutdown` is set.
    pub fn run_loop(
        &mut self,
        shutdown: Arc<AtomicBool>,
        poll_interval: Duration,
    ) -> Result<(), IngestError> {
        while !shutdown.load(Ordering::Relaxed) {
            let now_unix = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .ok()
                .map(|d| d.as_secs());
            match self.poll_once(now_unix) {
                Ok(report) => {
                    tracing::debug!(
                        tip = report.tip_number,
                        finalized = report.finalized_number,
                        applied = report.applied_blocks,
                        reorged = report.reorged_blocks,
                        "ingest poll completed"
                    );
                }
                Err(err) if err.is_fatal() => {
                    tracing::error!(%err, "fatal ingest error; halting immediately");
                    return Err(err);
                }
                Err(err) => {
                    if matches!(err, IngestError::Store(_)) {
                        self.s3_errors = self.s3_errors.saturating_add(1);
                        self.refresh_health_metrics();
                    }
                    tracing::warn!(%err, "transient ingest error; retrying");
                }
            }

            let mut remaining = poll_interval;
            while !remaining.is_zero() && !shutdown.load(Ordering::Relaxed) {
                let step = remaining.min(Duration::from_millis(50));
                std::thread::sleep(step);
                remaining = remaining.saturating_sub(step);
            }
        }

        // Graceful shutdown: flush any pending finalized blocks to S3.
        self.flush_pending_epoch()?;
        Ok(())
    }

    /// Sync beacon sync-committee period updates if `update_json`'s `signature_slot`
    /// lies in a later sync-committee period than `self.head.current_period()`.
    fn sync_period_updates_for(
        &mut self,
        update_json: &[u8],
        now_unix: Option<u64>,
    ) -> Result<(), IngestError> {
        let Some(sig_slot) = parse_signature_slot(update_json) else {
            return Ok(());
        };
        let target_period = sig_slot / SLOTS_PER_SYNC_COMMITTEE_PERIOD;
        let current_period = self.head.current_period();
        if target_period <= current_period {
            return Ok(());
        }
        let count = target_period - current_period;
        let updates = self.beacon.fetch_updates(current_period, count)?;
        self.head
            .apply_period_updates_json(&updates, target_period, now_unix)
            .map_err(IngestError::Head)?;
        self.state.set_updates(updates);
        Ok(())
    }

    /// Walk backward from `target` via Gloas execution payload envelopes and
    /// beacon headers until hitting a known ancestor in `view`, returning the
    /// verified envelopes in ascending chronological order.
    fn resolve_chain_to_known_ancestor(
        &self,
        view: &ReadView,
        target: ExecutionRef,
    ) -> Result<Vec<VerifiedEnvelope>, IngestError> {
        let mut chain_desc: Vec<VerifiedEnvelope> = Vec::new();
        let mut cur_beacon_root = target.beacon_parent_root;
        let mut cur_el_hash = target.el_hash;

        for _ in 0..self.max_chain_walk {
            let verified = resolve_gloas_envelope_with(
                cur_beacon_root,
                cur_el_hash,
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
            .map_err(IngestError::Beacon)?;

            let parent_el_hash = verified.header.parent_hash;
            let block_number = verified.header.number;
            let next_beacon_root = self
                .beacon
                .fetch_parent_beacon_root(verified.beacon_block_root)?
                .unwrap_or(verified.parent_beacon_block_root);

            chain_desc.push(verified);

            if is_known_in_view(view, parent_el_hash) {
                chain_desc.reverse();
                return Ok(chain_desc);
            }
            if block_number <= view.finalized_number {
                return Err(IngestError::ParentLinkage(format!(
                    "walked back to block {block_number} (parent {parent_el_hash:#x}) behind finalized block {} ({:#x})",
                    view.finalized_number, view.finalized_hash
                )));
            }

            cur_el_hash = parent_el_hash;
            cur_beacon_root = next_beacon_root;
        }

        Err(IngestError::ParentLinkage(format!(
            "exceeded max chain walk ({}) resolving ancestor of {:#x}",
            self.max_chain_walk, target.el_hash
        )))
    }

    fn refresh_health_metrics(&self) {
        let nvme_stats = self.backend.nvme().stats();
        let pacer_stats = self.backend.packs().pacer_stats();
        let tip_slot = self.head.beacon_slot();
        let finalized_slot = self.head.finalized().beacon_slot;
        let view = self.state.snapshot();
        let lag_blocks = if view.tip_hash == self.head.selected().el_hash {
            0
        } else {
            tip_slot.saturating_sub(self.last_applied_slot)
        };
        let s3_puts = self.s3_puts;
        let s3_errors = self.s3_errors;

        self.state.update_health_metrics(|m| {
            m.tip_slot = tip_slot;
            m.finalized_slot = finalized_slot;
            m.lag_blocks = lag_blocks;
            m.pinned_contracts = nvme_stats.pinned_contracts;
            m.s3_gets = pacer_stats.total_requests;
            m.s3_puts = s3_puts;
            m.s3_errors = s3_errors;
        });
    }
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

fn is_known_in_view(view: &ReadView, hash: B256) -> bool {
    if hash == view.finalized_hash || hash == view.tip_hash {
        return true;
    }
    if view.unfinalized.iter().any(|l| l.hash == hash) {
        return true;
    }
    if let Some(ref spilled) = view.spilled {
        if spilled.layers.iter().any(|m| m.hash == hash) {
            return true;
        }
    }
    false
}

fn find_block_number_in_view(view: &ReadView, hash: B256) -> Option<u64> {
    if hash == view.finalized_hash {
        return Some(view.finalized_number);
    }
    if let Some(layer) = view.unfinalized.iter().find(|l| l.hash == hash) {
        return Some(layer.number);
    }
    if let Some(ref spilled) = view.spilled {
        if let Some(meta) = spilled.layers.iter().find(|m| m.hash == hash) {
            return Some(meta.number);
        }
    }
    None
}

fn parse_signature_slot(json: &[u8]) -> Option<u64> {
    let v: serde_json::Value = serde_json::from_slice(json).ok()?;
    v["data"]["signature_slot"].as_str()?.parse().ok()
}

fn parse_optimistic_attested_slot(json: &[u8]) -> Option<u64> {
    let v: serde_json::Value = serde_json::from_slice(json).ok()?;
    v["data"]["attested_header"]["beacon"]["slot"].as_str()?.parse().ok()
}

// ============================================================================
// 7. Offline Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nvme::NvmeTier;
    use crate::packs::PackStore;
    use crate::store::MemObjectStore;
    use alloy_eip7928::{
        BalanceChange, BlockAccessIndex, CodeChange, NonceChange, SlotChanges, StorageChange,
    };
    use alloy_primitives::{fixed_bytes, Address, B64, U256};
    use alloy_rlp::{Encodable, Header as RlpHeader};
    use alloy_trie::TrieAccount;
    use ethlight_head::verify_gloas_envelope;
    use sha2::{Digest, Sha256};
    use tempfile::tempdir;

    const EMPTY_OMMERS_HASH: B256 =
        fixed_bytes!("1dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347");

    // ------------------------------------------------------------------------
    // Test helpers: synthetic Amsterdam headers, Gloas envelopes, mock beacon
    // ------------------------------------------------------------------------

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
        cfg.nvme.pin_budget_gib = 0.01; // ~10 MiB for fast tests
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

    /// Reference in-memory state map used by tests to compute exact expected
    /// Ethereum state roots independently before constructing Gloas envelopes.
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
                self.accounts.insert(*p, rlp.clone());
            }
            for (&owner, delta) in &t.storage_deltas {
                for (p, _) in &delta.deleted {
                    self.storage.remove(&(owner, *p));
                }
                for (p, _, rlp) in &delta.written {
                    self.storage.insert((owner, *p), rlp.clone());
                }
            }
            self.root = t.new_state_root;
            self.root
        }
    }

    /// Mock `HeadTracker` accepting synthetic JSON updates so `poll_once` tests
    /// run 100% offline while exercising the full Gloas envelope & ingest pipeline.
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
            Self { period: 0, beacon_slot: initial_slot, selected: r, finalized: r }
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
        envelopes: HashMap<B256, Bytes>,
        parents: HashMap<B256, B256>,
        transient_failures_left: usize,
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

        fn insert_envelope(&self, beacon_root: B256, parent_beacon_root: B256, json: Bytes) {
            let mut g = self.inner.lock();
            g.envelopes.insert(beacon_root, json);
            g.parents.insert(beacon_root, parent_beacon_root);
        }

        fn insert_empty_slot(&self, beacon_root: B256, parent_beacon_root: B256) {
            self.inner.lock().parents.insert(beacon_root, parent_beacon_root);
        }

        fn inject_transient_failures(&self, count: usize) {
            self.inner.lock().transient_failures_left = count;
        }
    }

    impl BeaconSource for MockBeaconSource {
        fn fetch_bootstrap(&self, _checkpoint: B256) -> Result<Bytes, IngestError> {
            Ok(Bytes::from_static(b"{}"))
        }

        fn fetch_updates(&self, _start_period: u64, _count: u64) -> Result<Bytes, IngestError> {
            Ok(Bytes::from_static(b"[]"))
        }

        fn fetch_finality_update(&self) -> Result<Bytes, IngestError> {
            let mut g = self.inner.lock();
            if g.transient_failures_left > 0 {
                g.transient_failures_left -= 1;
                return Err(IngestError::Beacon("simulated 502 bad gateway".into()));
            }
            Ok(g.finality.clone())
        }

        fn fetch_optimistic_update(&self) -> Result<Bytes, IngestError> {
            Ok(self.inner.lock().optimistic.clone())
        }

        fn fetch_gloas_envelope(&self, block_root: B256) -> Result<Option<Bytes>, IngestError> {
            Ok(self.inner.lock().envelopes.get(&block_root).cloned())
        }

        fn fetch_parent_beacon_root(&self, block_root: B256) -> Result<Option<B256>, IngestError> {
            Ok(self.inner.lock().parents.get(&block_root).copied())
        }
    }

    fn verify_account_via_tiles<B: FinalizedBackend>(
        state: &BalState<B>,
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
        state: &BalState<B>,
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

    /// Find two addresses whose `keccak256(addr)` share at least 8 leading nibbles
    /// (`4 bytes`), guaranteeing an account trie branch at depth >= 8 (strictly
    /// deeper than `PackDepth::D6` = 6 nibbles!).
    fn find_two_addrs_sharing_8_nibbles() -> ((Address, B256), (Address, B256)) {
        // Deterministic quick search over 24-bit prefix? Searching 32 bits takes ~2^32.
        // Instead use birthday collision on 4 bytes (32 bits -> ~65,536 hashes, < 15 ms!).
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
        let nvme = Arc::new(NvmeTier::open(dir.path(), cfg.nvme.clone()).unwrap());
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let genesis_beacon = B256::repeat_byte(0xa0);
        let view = ReadView::new(0, genesis_hash, EMPTY_ROOT_HASH, HashMap::new(), HashMap::new());
        let state = Arc::new(BalState::new(Arc::clone(&backend), cfg.clone(), view));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, 100, genesis_beacon);

        let mut ingestor = Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon.clone(), cfg);
        let mut ref_state = RefState::new();

        let alice = Address::repeat_byte(0x11);
        let contract = Address::repeat_byte(0x22);
        let code = Bytes::from_static(&[0x60, 0x00, 0x60, 0x00, 0xf3]);

        // Block 1 applied directly via `apply_verified_envelope`.
        let bal1 = vec![
            AccountChanges {
                address: alice,
                balance_changes: vec![BalanceChange::new(bai(1), U256::from(1_000))],
                nonce_changes: vec![NonceChange::new(bai(1), 1)],
                ..Default::default()
            },
            AccountChanges {
                address: contract,
                nonce_changes: vec![NonceChange::new(bai(2),  1)],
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

        // Block 2 & 3 discovered and applied via `poll_once`, with an empty/withheld slot between 2 and 3!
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

        // Withheld/empty slot `empty_beacon` between block 2 and block 3!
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

        // Also add a trailing skipped/empty beacon block `tip_beacon` whose parent is `b3_beacon`.
        let tip_beacon = B256::repeat_byte(0xa4);
        beacon.insert_empty_slot(tip_beacon, b3_beacon);

        let fin_json = MockHeadTracker::encode_finality(100, genesis_beacon, genesis_hash, 105, tip_beacon, h3);
        let opt_json = MockHeadTracker::encode_optimistic(105, tip_beacon, h3);
        beacon.set_heads(fin_json.clone(), opt_json.clone());

        let poll = ingestor.poll_once(None).unwrap();
        assert_eq!(poll.applied_blocks, 2);
        assert_eq!(poll.reorged_blocks, 0);
        assert_eq!(poll.tip_number, 3);
        assert_eq!(poll.tip_hash, h3);

        // Verify `/head/finality` and `/head/optimistic` cached on BalState.
        assert_eq!(state.head_files.read().finality.as_ref(), Some(&fin_json));
        assert_eq!(state.head_files.read().optimistic.as_ref(), Some(&opt_json));

        // Verify accounts, storage, bytecode, headers, BALs via `ethlight_tile::check` & `read`!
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

        // Health metrics updated.
        let health = state.health_status();
        assert_eq!(health.tip_block, 3);
        assert_eq!(health.tip_slot, 105);
        assert_eq!(health.lag_blocks, 0);
    }

    // ------------------------------------------------------------------------
    // Test 2: Hard state_root mismatch leaves BalState::snapshot() untouched!
    // ------------------------------------------------------------------------

    #[test]
    fn hard_state_root_mismatch_halts_and_leaves_state_unchanged() {
        let dir = tempdir().unwrap();
        let cfg = test_config(4);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(NvmeTier::open(dir.path(), cfg.nvme.clone()).unwrap());
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let view = ReadView::new(0, genesis_hash, EMPTY_ROOT_HASH, HashMap::new(), HashMap::new());
        let state = Arc::new(BalState::new(Arc::clone(&backend), cfg.clone(), view));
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

        // BalState::snapshot() MUST be 100% untouched!
        let snap_after = state.snapshot();
        assert_eq!(snap_after.tip_number, snap_before.tip_number);
        assert_eq!(snap_after.tip_hash, snap_before.tip_hash);
        assert_eq!(snap_after.tip_state_root(), snap_before.tip_state_root());
        assert_eq!(snap_after.unfinalized.len(), 0);
        assert_eq!(ingestor.tracker().unfinalized_len(), 0);

        // Tampering raw_bal triggers BalHashMismatch before touching state!
        env.raw_bal.push(0x00);
        let bal_err = ingestor.apply_verified_envelope(&env).unwrap_err();
        assert!(matches!(bal_err, IngestError::BalHashMismatch { block_number: 1, .. }));
        assert_eq!(state.snapshot().tip_number, 0);
    }

    // ------------------------------------------------------------------------
    // Test 3: Unfinalized reorg (fork at block 2 -> new canonical chain 2' -> 3')
    // ------------------------------------------------------------------------

    #[test]
    fn unfinalized_reorg_replays_new_canonical_chain() {
        let dir = tempdir().unwrap();
        let cfg = test_config(10);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(NvmeTier::open(dir.path(), cfg.nvme.clone()).unwrap());
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let genesis_beacon = B256::repeat_byte(0xc0);
        let view = ReadView::new(0, genesis_hash, EMPTY_ROOT_HASH, HashMap::new(), HashMap::new());
        let state = Arc::new(BalState::new(Arc::clone(&backend), cfg.clone(), view));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, 200, genesis_beacon);
        let mut ingestor = Ingestor::new(head, backend, Arc::clone(&state), beacon.clone(), cfg);

        let alice = Address::repeat_byte(0x11);
        let bob = Address::repeat_byte(0x22);

        // Block 1 (common ancestor)
        let mut ref_b1 = RefState::new();
        let bal1 = vec![AccountChanges {
            address: alice,
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(100))],
            ..Default::default()
        }];
        let root1 = ref_b1.apply(&bal1);
        let b1_beacon = B256::repeat_byte(0xc1);
        let (h1, j1, env1) =
            build_gloas_envelope_json(1, genesis_hash, root1, 201, &encode_bal(&bal1), b1_beacon, genesis_beacon);
        beacon.insert_envelope(b1_beacon, genesis_beacon, j1);
        ingestor.apply_verified_envelope(&env1).unwrap();

        // Orphan fork: block 2a -> 3a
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

        let fin = MockHeadTracker::encode_finality(200, genesis_beacon, genesis_hash, 205, b3p_beacon, h3p);
        let opt = MockHeadTracker::encode_optimistic(205, b3p_beacon, h3p);
        beacon.set_heads(fin, opt);

        let poll = ingestor.poll_once(None).unwrap();
        assert_eq!(poll.reorged_blocks, 1, "block 2a must be reorged out");
        assert_eq!(poll.applied_blocks, 2, "blocks 2' and 3' must be applied");
        assert_eq!(poll.tip_number, 3);
        assert_eq!(poll.tip_hash, h3p);
        assert_eq!(state.snapshot().tip_state_root(), root3p);

        // Verify new canonical state root serves Alice=555 and Bob=999 via tiles!
        assert_eq!(verify_account_via_tiles(&state, root3p, alice).unwrap().balance, U256::from(555));
        assert_eq!(verify_account_via_tiles(&state, root3p, bob).unwrap().balance, U256::from(999));
    }

    // ------------------------------------------------------------------------
    // Test 4: Multi-block finality + S3 epoch flush + 256-block retention
    //         + NVMe Pareto rebalance + full restart recovery from S3!
    // ------------------------------------------------------------------------

    #[test]
    fn finality_epoch_flush_retention_rebalance_and_full_restart_recovery() {
        let dir1 = tempdir().unwrap();
        let cfg = test_config(2); // flush every 2 finalized blocks
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(NvmeTier::open(dir1.path(), cfg.nvme.clone()).unwrap());
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let genesis_beacon = B256::repeat_byte(0x90);
        let view = ReadView::new(0, genesis_hash, EMPTY_ROOT_HASH, HashMap::new(), HashMap::new());
        let state = Arc::new(BalState::new(Arc::clone(&backend), cfg.clone(), view));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, 300, genesis_beacon);
        let mut ingestor = Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon.clone(), cfg.clone());

        let mut ref_state = RefState::new();
        let contract = Address::repeat_byte(0x33);
        let contract_owner = keccak256(contract);
        let code = Bytes::from_static(&[0x60, 0x2a, 0x60, 0x00, 0x55]);

        // Block 1: deploy contract with slot 1 = 10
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
        let (h1, j1, _) =
            build_gloas_envelope_json(1, genesis_hash, root1, 301, &encode_bal(&bal1), b1, genesis_beacon);
        beacon.insert_envelope(b1, genesis_beacon, j1);

        // Block 2: mutate slot 1 = 20, add slot 2 = 200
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

        // Finalize block 2 -> triggers epoch flush #1 (blocks 1..=2)!
        beacon.set_heads(
            MockHeadTracker::encode_finality(302, b2, h2, 302, b2, h2),
            MockHeadTracker::encode_optimistic(302, b2, h2),
        );
        let p1 = ingestor.poll_once(None).unwrap();
        assert_eq!(p1.applied_blocks, 2);
        assert!(p1.epoch_flushed.is_some(), "epoch 1 should flush at 2 finalized blocks");
        assert_eq!(state.snapshot().finalized_number, 2);
        assert_eq!(state.snapshot().finalized_hash, h2);
        assert_eq!(state.snapshot().unfinalized.len(), 0);

        // Block 1 intermediate state root MUST still be 100% servable via 256-block retention!
        let c_at_1 = verify_account_via_tiles(&state, root1, contract).unwrap();
        assert_eq!(
            verify_storage_via_tiles(&state, contract_owner, c_at_1.storage_root, U256::from(1)),
            Some(U256::from(10))
        );

        // Record storage misses on `contract` so the next epoch flush promotes it to NVMe PinnedStore!
        for _ in 0..5 {
            backend.nvme().record_storage_miss(contract_owner, 3);
        }

        // Block 3 & 4: mutate slot 1 = 30, then slot 1 = 40 and delete slot 2!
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
        assert!(p2.epoch_flushed.is_some(), "epoch 2 should flush at 4 finalized blocks");
        let rebal = p2.rebalance.expect("hot contract should be promoted during rebalance");
        assert!(rebal.promoted.contains(&contract_owner));
        assert!(backend.nvme().is_pinned(contract_owner));
        assert_eq!(state.health_status().pinned_contracts, 1);

        // Verify ALL historical roots (root1, root2, root3, root4) remain 100% servable via retention!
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

        // FULL RESTART RECOVERY FROM S3 (brand-new empty NVMe dir + fresh PackStore::recover_sparse)!
        let dir2 = tempdir().unwrap();
        let recovered_packs = Arc::new(PackStore::recover_sparse(Arc::clone(&mem), cfg.clone()).unwrap());
        let manifest = recovered_packs.manifest();
        assert_eq!(manifest.finalized_number, 4);
        assert_eq!(manifest.finalized_hash, h4);
        assert_eq!(manifest.finalized_state_root, root4);

        let recovered_nvme = Arc::new(NvmeTier::open(dir2.path(), cfg.nvme.clone()).unwrap());
        let recovered_backend = Arc::new(TieredBackend::new(recovered_nvme, Arc::clone(&recovered_packs)));
        let recovered_view = ReadView::new(
            manifest.finalized_number,
            manifest.finalized_hash,
            manifest.finalized_state_root,
            recovered_packs.upper_account_snapshot(),
            recovered_packs.upper_storage_snapshot(),
        );
        let recovered_state = Arc::new(BalState::new(recovered_backend, cfg, recovered_view));

        // Serve finalized block 4 completely from recovered S3 state!
        let rec_acct = verify_account_via_tiles(&recovered_state, root4, contract).unwrap();
        assert_eq!(rec_acct.code_hash, keccak256(&code));
        assert_eq!(
            verify_storage_via_tiles(&recovered_state, contract_owner, rec_acct.storage_root, U256::from(1)),
            Some(U256::from(40))
        );
        assert_eq!(
            verify_storage_via_tiles(&recovered_state, contract_owner, rec_acct.storage_root, U256::from(2)),
            None
        );
        assert_eq!(recovered_state.get_bytecode(&keccak256(&code)).unwrap(), Some(code));
        assert!(recovered_state.get_header(&h4).unwrap().is_some());
    }

    // ------------------------------------------------------------------------
    // Test 5: Parallel prefetch warms multiple cold subtrees into NVMe before apply_bal
    // ------------------------------------------------------------------------

    #[test]
    fn parallel_prefetch_warms_cold_subtrees_into_nvme_before_apply_bal() {
        let dir1 = tempdir().unwrap();
        let cfg = test_config(1);
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(NvmeTier::open(dir1.path(), cfg.nvme.clone()).unwrap());
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let view = ReadView::new(0, genesis_hash, EMPTY_ROOT_HASH, HashMap::new(), HashMap::new());
        let state = Arc::new(BalState::new(Arc::clone(&backend), cfg.clone(), view));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, 400, B256::ZERO);
        let mut ingestor = Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon, cfg.clone());

        let mut ref_state = RefState::new();
        // Create 6 finalized contracts with storage so S3 holds 6 distinct storage subtrees.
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
        ingestor.tracker.mark_finalized_up_to(h1);
        ingestor.flush_pending_epoch().unwrap().expect("flushed epoch 1");

        // Re-open with a brand-new COLD NVMe directory so all 6 storage subtrees are cold in S3!
        let dir2 = tempdir().unwrap();
        let cold_packs = Arc::new(PackStore::recover_sparse(Arc::clone(&mem), cfg.clone()).unwrap());
        let cold_nvme = Arc::new(NvmeTier::open(dir2.path(), cfg.nvme.clone()).unwrap());
        let cold_backend = Arc::new(TieredBackend::new(Arc::clone(&cold_nvme), Arc::clone(&cold_packs)));
        let m = cold_packs.manifest();
        let cold_view = Arc::new(ReadView::new(
            m.finalized_number,
            m.finalized_hash,
            m.finalized_state_root,
            cold_packs.upper_account_snapshot(),
            cold_packs.upper_storage_snapshot(),
        ));

        // Build block 2 BAL touching all 6 contracts' storage.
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

        // Confirm NVMe has 0 cached storage entries before prefetch.
        assert_eq!(cold_nvme.stats().cold_stor_lru_entries, 0);

        let gets_before = mem.get_count.load(Ordering::Relaxed);
        let pref = prefetch_bal_subtrees(&bal2, &cold_view, &cold_backend, 4).unwrap();
        assert_eq!(pref.fetched_keys, 6, "all 6 cold storage subtrees must be prefetched");
        assert_eq!(pref.warm_keys, 0);
        assert_eq!(cold_nvme.stats().cold_stor_lru_entries, 6);

        // Now run `apply_parsed_bal` against `cold_backend` -> MUST issue ZERO additional S3 GETs!
        let gets_after_prefetch = mem.get_count.load(Ordering::Relaxed);
        assert_eq!(gets_after_prefetch - gets_before, 6);

        let cold_state = BalState::new(Arc::clone(&cold_backend), cfg, (*cold_view).clone());
        let reader = cold_state.state_reader();
        let transition = apply_parsed_bal(&reader, root1, &bal2).unwrap();
        let expected_root2 = ref_state.apply(&bal2);
        assert_eq!(transition.new_state_root, expected_root2);

        let gets_after_apply = mem.get_count.load(Ordering::Relaxed);
        assert_eq!(
            gets_after_apply, gets_after_prefetch,
            "apply_bal must hit warm NVMe with 0 additional S3 GETs after prefetch"
        );

        // Re-running prefetch on the same BAL now sees all 6 keys warm!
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
        let nvme = Arc::new(NvmeTier::open(dir.path(), cfg.nvme.clone()).unwrap());
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let view = ReadView::new(0, genesis_hash, EMPTY_ROOT_HASH, HashMap::new(), HashMap::new());
        let state = Arc::new(BalState::new(Arc::clone(&backend), cfg.clone(), view));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, 500, B256::ZERO);
        let mut ingestor = Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon, cfg);

        let mut ref_state = RefState::new();

        // Two addresses sharing >= 8 leading nibbles -> branch lives at depth >= 8 > D6 (6)!
        // An upper Extension jumps directly past depth 6 into depth >= 8!
        let ((a1, h_a1), (a2, h_a2)) = find_two_addrs_sharing_8_nibbles();
        assert_eq!(PackDepth::D6.prefix_of(&h_a1), PackDepth::D6.prefix_of(&h_a2));

        // Also two contracts with IDENTICAL storage (shared identical storage node hashes!).
        let c1 = Address::repeat_byte(0x71);
        let c2 = Address::repeat_byte(0x72);

        // Block 1: insert a1, a2 (creating sparse depth >= 8 account subtree!) AND c1, c2 with identical storage!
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
        ingestor.tracker.mark_finalized_up_to(h1);
        ingestor.flush_pending_epoch().unwrap().unwrap();

        // Confirm depth-6 account subtree was actually written in S3!
        let acct_prefix = PackDepth::D6.prefix_of(&h_a1);
        assert!(!backend.packs().subtree_ptr(&SubtreeKey::Account(acct_prefix)).is_empty());

        // Block 2: update a1 inside the depth >= 8 sparse subtree, AND wipe c1's storage
        // (must NOT cross-delete c2's identical storage node!).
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
        ingestor.tracker.mark_finalized_up_to(h2);
        ingestor.flush_pending_epoch().unwrap().unwrap();

        // Verify a1=333, a2=222, c1 storage empty, AND c2 storage STILL 42!
        assert_eq!(verify_account_via_tiles(&state, root2, a1).unwrap().balance, U256::from(333));
        assert_eq!(verify_account_via_tiles(&state, root2, a2).unwrap().balance, U256::from(222));
        let c1_acct = verify_account_via_tiles(&state, root2, c1).unwrap();
        assert_eq!(c1_acct.storage_root, EMPTY_ROOT_HASH);
        let c2_acct = verify_account_via_tiles(&state, root2, c2).unwrap();
        assert_eq!(
            verify_storage_via_tiles(&state, keccak256(c2), c2_acct.storage_root, U256::from(5)),
            Some(U256::from(42))
        );

        // Block 3: delete a2 so the depth >= 8 subtree collapses completely back into upper trie!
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
        ingestor.tracker.mark_finalized_up_to(h3);
        ingestor.flush_pending_epoch().unwrap().unwrap();

        // Subtree bucket became empty -> tombstoned in PackStore!
        assert!(backend.packs().subtree_ptr(&SubtreeKey::Account(acct_prefix)).is_empty());
        assert_eq!(verify_account_via_tiles(&state, root3, a1).unwrap().balance, U256::from(333));
        assert!(verify_account_via_tiles(&state, root3, a2).is_none());
    }

    // ------------------------------------------------------------------------
    // Test 7: run_loop retries transient beacon errors, flushes on shutdown,
    //         and halts immediately on PreconditionFailed or StateRootMismatch!
    // ------------------------------------------------------------------------

    #[test]
    fn run_loop_retries_transient_errors_flushes_on_shutdown_and_halts_on_fence() {
        let dir = tempdir().unwrap();
        let cfg = test_config(10); // high threshold so flush only happens on graceful shutdown!
        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(Arc::clone(&mem), cfg.clone()));
        let nvme = Arc::new(NvmeTier::open(dir.path(), cfg.nvme.clone()).unwrap());
        let backend = Arc::new(TieredBackend::new(nvme, packs));

        let genesis_hash = B256::repeat_byte(0x01);
        let genesis_beacon = B256::repeat_byte(0x80);
        let view = ReadView::new(0, genesis_hash, EMPTY_ROOT_HASH, HashMap::new(), HashMap::new());
        let state = Arc::new(BalState::new(Arc::clone(&backend), cfg.clone(), view));
        let beacon = MockBeaconSource::default();
        let head = MockHeadTracker::new(genesis_hash, 600, genesis_beacon);
        let mut ingestor = Ingestor::new(head, Arc::clone(&backend), Arc::clone(&state), beacon.clone(), cfg);

        let mut ref_state = RefState::new();
        let bal1 = vec![AccountChanges {
            address: Address::repeat_byte(0x99),
            balance_changes: vec![BalanceChange::new(bai(1), U256::from(123))],
            ..Default::default()
        }];
        let root1 = ref_state.apply(&bal1);
        let b1 = B256::repeat_byte(0x81);
        let (h1, j1, _) =
            build_gloas_envelope_json(1, genesis_hash, root1, 601, &encode_bal(&bal1), b1, genesis_beacon);
        beacon.insert_envelope(b1, genesis_beacon, j1);
        beacon.set_heads(
            MockHeadTracker::encode_finality(601, b1, h1, 601, b1, h1),
            MockHeadTracker::encode_optimistic(601, b1, h1),
        );
        // Inject 2 transient 502 errors before succeeding!
        beacon.inject_transient_failures(2);

        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_trigger = Arc::clone(&shutdown);
        let state_watch = Arc::clone(&state);
        let stopper = std::thread::spawn(move || {
            for _ in 0..200 {
                if state_watch.snapshot().tip_number >= 1 {
                    shutdown_trigger.store(true, Ordering::Relaxed);
                    return;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            shutdown_trigger.store(true, Ordering::Relaxed);
        });

        ingestor.run_loop(Arc::clone(&shutdown), Duration::from_millis(5)).unwrap();
        stopper.join().unwrap();

        // Block 1 was applied after transient retries AND flushed to S3 on graceful shutdown!
        assert_eq!(state.snapshot().finalized_number, 1);
        assert_eq!(backend.packs().manifest().finalized_number, 1);

        // Now simulate a split-brain writer overwriting `manifest.json` in S3!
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
        // Lower flush threshold so next poll triggers CAS commit -> must halt with PreconditionFailed!
        ingestor.config.packs.epoch_flush_blocks = 1;
        shutdown.store(false, Ordering::Relaxed);
        let err = ingestor.run_loop(shutdown, Duration::from_millis(5)).unwrap_err();
        assert!(err.is_fatal());
        assert!(matches!(err, IngestError::Store(StoreError::PreconditionFailed(_))));

        // Smoke-check HttpBeaconSource builder & default HeadState type parameter compilation.
        let http = HttpBeaconSource::with_default_timeout("https://example.invalid/");
        assert_eq!(http.base_url(), "https://example.invalid");
        assert_eq!(http.timeout(), Duration::from_secs(15));
        let _assert_default_type: Option<Ingestor<MemObjectStore, HttpBeaconSource>> = None;
    }
}
