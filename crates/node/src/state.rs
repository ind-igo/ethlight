//! Unfinalized layers, finalized node retention, and pinned `ReadView`
//! (`docs/origin-spec.md` §6).
//!
//! Readers pin a single immutable `Arc<ReadView>` via [`NodeState::snapshot`]
//! for the duration of a tile build or BAL application. Every `ReadView` embeds
//! an immutable `Arc<FinalizedSnapshot>` (pointer tables + `ContractMeta` +
//! upper tries), eliminating TOCTOU races when finality advances or a contract
//! resplits concurrently.

use crate::codec::{PackDepth, SubtreeBlob, SubtreeKey};
use crate::config::OriginConfig;
use crate::store::{FinalizedBackend, FinalizedSnapshot, ImmutableKind, StoreError};
use crate::trie_upd::{BlockTransition, StateReader};
use crate::trie_util::nibbles_prefix_u32;
use alloy_primitives::{keccak256, Bytes, B256, KECCAK256_EMPTY};
use alloy_trie::Nibbles;
use ethlight_tile::{Ref, Source, SourceError};
use parking_lot::{Condvar, Mutex, RwLock};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Errors returned by [`NodeState`] mutation operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateError {
    /// Incoming block's `parent_hash` does not match the current tip.
    ParentMismatch { expected: B256, actual: B256 },
    /// Incoming block's `number` is not `tip_number + 1`.
    NumberMismatch { expected: u64, actual: u64 },
    /// Reorg target hash is not in the current unfinalized chain or `finalized_hash`.
    UnknownAncestor(B256),
    /// Finality target hash is not in the current unfinalized chain.
    UnknownFinalizedBlock(B256),
}

impl fmt::Display for StateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StateError::ParentMismatch { expected, actual } => {
                write!(f, "parent hash mismatch: expected {expected:#x}, got {actual:#x}")
            }
            StateError::NumberMismatch { expected, actual } => {
                write!(f, "block number mismatch: expected {expected}, got {actual}")
            }
            StateError::UnknownAncestor(h) => write!(f, "unknown reorg ancestor {h:#x}"),
            StateError::UnknownFinalizedBlock(h) => write!(f, "unknown finalized block {h:#x}"),
        }
    }
}

impl std::error::Error for StateError {}

/// Immutable per-unfinalized-block state layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockLayer {
    pub number: u64,
    pub hash: B256,
    pub parent_hash: B256,
    pub state_root: B256,
    pub bal_hash: B256,
    /// Newly written raw RLP trie nodes (account + storage), keyed by `keccak256(rlp)`.
    pub nodes: HashMap<B256, Bytes>,
    /// Newly deployed non-empty bytecodes, keyed by `keccak256(code)`.
    pub bytecodes: HashMap<B256, Bytes>,
    /// Canonical RLP-encoded execution header (`keccak256(raw_header) == hash`).
    pub raw_header: Bytes,
    /// Raw RLP-encoded EIP-7928 BAL (`keccak256(raw_bal) == bal_hash`).
    pub raw_bal: Bytes,
    /// Full MPT transition retained for finalized epoch materialization (avoids
    /// duplicating unfinalized transitions in a separate ingestor tracker).
    pub transition: Option<Arc<BlockTransition>>,
}

impl BlockLayer {
    /// Construct a [`BlockLayer`] from an applied [`BlockTransition`], retaining
    /// `Some(Arc::new(transition))` without cloning the transition twice.
    pub fn from_transition(
        number: u64,
        hash: B256,
        parent_hash: B256,
        bal_hash: B256,
        raw_header: Bytes,
        raw_bal: Bytes,
        transition: BlockTransition,
    ) -> Self {
        let mut nodes = HashMap::with_capacity(
            transition.account_delta.written.len()
                + transition.storage_deltas.values().map(|d| d.written.len()).sum::<usize>(),
        );
        for (_, h, rlp) in &transition.account_delta.written {
            nodes.insert(*h, rlp.clone());
        }
        for delta in transition.storage_deltas.values() {
            for (_, h, rlp) in &delta.written {
                nodes.insert(*h, rlp.clone());
            }
        }
        let state_root = transition.new_state_root;
        let bytecodes = transition.new_bytecodes.clone();
        Self {
            number,
            hash,
            parent_hash,
            state_root,
            bal_hash,
            nodes,
            bytecodes,
            raw_header,
            raw_bal,
            transition: Some(Arc::new(transition)),
        }
    }
}

/// Upper-trie updates applied atomically during [`NodeState::advance_finality_with_upper`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct UpperTrieUpdates {
    /// `(path, Some(raw_rlp))` inserts/updates, `(path, None)` removes from `upper_account`.
    pub account: Vec<(Nibbles, Option<Bytes>)>,
    /// `((owner, path), Some(raw_rlp))` inserts/updates, `((owner, path), None)` removes from `upper_storage`.
    pub storage: Vec<((B256, Nibbles), Option<Bytes>)>,
}

/// Summary returned by [`NodeState::advance_finality`] / [`NodeState::advance_finality_with_snapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FinalityAdvance {
    pub finalized_number: u64,
    pub finalized_hash: B256,
    pub finalized_layers: usize,
    pub retained_nodes: usize,
    pub pruned_nodes: usize,
}

/// Atomic, immutable state snapshot pinned by readers for an entire tile build
/// or BAL application (`docs/origin-spec.md` §6).
#[derive(Clone)]
pub struct ReadView {
    /// Versioned finalized snapshot (pointer tables, `ContractMeta`, upper tries).
    pub finalized: Arc<FinalizedSnapshot>,
    pub finalized_number: u64,
    pub finalized_hash: B256,
    pub finalized_state_root: B256,
    pub tip_number: u64,
    pub tip_hash: B256,
    /// Unfinalized blocks from `finalized_hash..=tip_hash` (newest first).
    pub unfinalized: Vec<Arc<BlockLayer>>,
    /// Overwritten finalized nodes + intermediate nodes from `F+1..=F+k`,
    /// mapped as `node_hash -> (expiry_block, raw_rlp_node)`.
    pub retention: Arc<HashMap<B256, (u64, Bytes)>>,
    /// Recent finalized immutable blobs (bytecodes, headers, BALs) cached in RAM for `retention_blocks`.
    pub recent_immutables: Arc<HashMap<(ImmutableKind, B256), (u64, Bytes)>>,
}

impl fmt::Debug for ReadView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReadView")
            .field("manifest_seq", &self.finalized.manifest_seq)
            .field("authoritative_ptrs", &self.finalized.authoritative_ptrs)
            .field("finalized_number", &self.finalized_number)
            .field("finalized_hash", &self.finalized_hash)
            .field("finalized_state_root", &self.finalized_state_root)
            .field("tip_number", &self.tip_number)
            .field("tip_hash", &self.tip_hash)
            .field("unfinalized_len", &self.unfinalized.len())
            .field("retention_len", &self.retention.len())
            .field("recent_immutables_len", &self.recent_immutables.len())
            .finish()
    }
}

impl ReadView {
    /// Construct a fresh [`ReadView`] directly from an authoritative [`FinalizedSnapshot`].
    pub fn from_snapshot(finalized: Arc<FinalizedSnapshot>) -> Self {
        let finalized_number = finalized.finalized_number;
        let finalized_hash = finalized.finalized_hash;
        let finalized_state_root = finalized.finalized_state_root;
        Self {
            finalized,
            finalized_number,
            finalized_hash,
            finalized_state_root,
            tip_number: finalized_number,
            tip_hash: finalized_hash,
            unfinalized: Vec::new(),
            retention: Arc::new(HashMap::new()),
            recent_immutables: Arc::new(HashMap::new()),
        }
    }

    /// Create a lightweight [`ReadView`] rooted at finalized block
    /// `(number, hash, state_root)` backed by an upper-trie-only snapshot
    /// (`authoritative_ptrs == false`, for unit tests with mock backends).
    pub fn new(
        finalized_number: u64,
        finalized_hash: B256,
        finalized_state_root: B256,
        upper_account: HashMap<Nibbles, Bytes>,
        upper_storage_flat: HashMap<(B256, Nibbles), Bytes>,
    ) -> Self {
        let snap = FinalizedSnapshot::from_upper(
            finalized_number,
            finalized_hash,
            finalized_state_root,
            upper_account,
            upper_storage_flat,
        );
        Self::from_snapshot(Arc::new(snap))
    }

    pub fn finalized_number(&self) -> u64 {
        self.finalized_number
    }

    pub fn finalized_hash(&self) -> B256 {
        self.finalized_hash
    }

    pub fn finalized_state_root(&self) -> B256 {
        self.finalized_state_root
    }

    /// Current canonical tip state root (from newest unfinalized layer, or finalized root).
    pub fn tip_state_root(&self) -> B256 {
        self.unfinalized
            .first()
            .map_or(self.finalized_state_root, |top| top.state_root)
    }

    /// Total unfinalized block depth in RAM.
    pub fn unfinalized_depth(&self) -> usize {
        self.unfinalized.len()
    }

    /// Return the ascending unfinalized chain `(F+1..=target_hash)` if `target_hash`
    /// is present in `unfinalized` (or `Some(vec![])` if `target_hash == finalized_hash`).
    pub fn unfinalized_chain_up_to(&self, target_hash: B256) -> Option<Vec<Arc<BlockLayer>>> {
        if target_hash == self.finalized_hash {
            return Some(Vec::new());
        }
        let idx = self.unfinalized.iter().position(|l| l.hash == target_hash)?;
        Some(self.unfinalized[idx..].iter().rev().cloned().collect())
    }
}

/// Result of attempting to resolve a `/head/bootstrap/<cp>` miss.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BootstrapResolve {
    Found(Bytes),
    NotFound,
    Busy,
}

/// Optional non-blocking fallback resolver invoked when `/head/bootstrap/<cp>`
/// misses in RAM and on disk (e.g. when a browser uses a custom `?checkpoint=0x...`).
pub trait HeadMissResolver: Send + Sync {
    fn resolve_bootstrap(&self, checkpoint: B256) -> BootstrapResolve;
}

/// JSON payload returned by `GET /head/latest.json` (`GET /head/latest`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatestHead {
    pub slot: u64,
    pub number: u64,
    pub hash: B256,
    pub parent_hash: B256,
    pub state_root: B256,
    pub timestamp: u64,
    pub committee_slot: u64,
    pub committee_hash: B256,
}

/// Cached `/head/*` beacon light-client JSON payloads served by [`crate::http`].
#[derive(Debug, Default, Clone)]
pub struct HeadCache {
    /// Bootstrap JSON keyed by checkpoint root (`B256`).
    pub bootstrap: HashMap<B256, Bytes>,
    /// Currently active verified bootstrap checkpoint root (served by default on `/head/bootstrap.json`).
    pub active_bootstrap: Option<B256>,
    /// Period-keyed immutable sync-committee updates (`/head/updates/<period>`).
    pub updates_by_period: HashMap<u64, Bytes>,
    /// Latest sync-committee period updates JSON (`/head/updates`, short TTL).
    pub updates: Option<Bytes>,
    /// Latest verified finality update JSON.
    pub finality: Option<Bytes>,
    /// Monotonic sequence incremented whenever `finality` changes.
    pub finality_seq: u64,
    /// Latest verified optimistic update JSON.
    pub optimistic: Option<Bytes>,
    /// Monotonic sequence incremented whenever `optimistic` changes.
    pub optimistic_seq: u64,
    /// Latest ingested execution head JSON (`/head/latest.json`, short TTL).
    pub latest: Option<Bytes>,
    /// Monotonic sequence incremented whenever `latest` changes.
    pub latest_seq: u64,
    /// Optional NVMe persistence directory (`<nvme_dir>/head`) for immutable bootstraps & period updates.
    pub head_dir: Option<PathBuf>,
}

/// Mutable runtime metrics folded into [`HealthStatus`] on `/healthz`.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthMetrics {
    pub tip_slot: u64,
    pub finalized_slot: u64,
    pub committee_slot: u64,
    pub committee_hash: B256,
    pub lag_blocks: u64,
    pub pinned_contracts: usize,
    pub s3_gets: u64,
    pub s3_puts: u64,
    pub s3_errors: u64,
    #[serde(default)]
    pub rss_bytes: u64,
    #[serde(default)]
    pub nvme_bytes: u64,
    #[serde(default)]
    pub r2_bytes: u64,
    #[serde(default)]
    pub sse_connected: bool,
    #[serde(default)]
    pub degraded: bool,
    #[serde(default)]
    pub halted: bool,
}

/// JSON payload returned by `GET /healthz` (`docs/origin-spec.md` §8).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthStatus {
    pub status: String,
    pub tip_slot: u64,
    pub finalized_slot: u64,
    #[serde(default)]
    pub committee_slot: u64,
    #[serde(default)]
    pub committee_hash: B256,
    pub tip_block: u64,
    pub tip_hash: B256,
    pub finalized_block: u64,
    pub finalized_hash: B256,
    pub unfinalized_depth: usize,
    pub retention_nodes: usize,
    pub lag_blocks: u64,
    /// Seconds since the applied tip last reached a new verified head (since start if never).
    #[serde(default)]
    pub secs_since_synced: u64,
    pub pinned_contracts: usize,
    pub s3_gets: u64,
    pub s3_puts: u64,
    pub s3_errors: u64,
    #[serde(default)]
    pub rss_bytes: u64,
    #[serde(default)]
    pub nvme_bytes: u64,
    #[serde(default)]
    pub r2_bytes: u64,
    #[serde(default)]
    pub sse_connected: bool,
}

/// `/healthz` reports `degraded` once ingest has gone this long without confirming the applied
/// tip is the verified head. Measured at request time, so a node that is catching up, stalled
/// or hung cannot keep reporting `ok`.
const MAX_HEALTHY_UNSYNCED_SECS: u64 = 300;

/// Shared live state manager coordinating finalized snapshots, unfinalized
/// layers, 256-block retention, `/head/*` cache, and `/healthz` metrics.
pub struct NodeState<B: FinalizedBackend> {
    backend: B,
    config: OriginConfig,
    /// Readers briefly read-lock and clone `Arc<ReadView>` so each tile build
    /// runs against one consistent snapshot (zero TOCTOU race).
    view: RwLock<Arc<ReadView>>,
    /// Serializes `push_unfinalized`, `reorg_to`, and `advance_finality_*`.
    write_lock: Mutex<()>,
    /// Cached `/head/*` JSON files.
    pub head_files: RwLock<HeadCache>,
    /// Optional resolver for `/head/bootstrap/<cp>` and `/head/updates/<period>` cache misses.
    head_resolver: RwLock<Option<Arc<dyn HeadMissResolver>>>,
    /// Monotonic generation + condvar waking `/head/events` SSE subscribers on head updates or shutdown.
    head_events: (Mutex<u64>, Condvar),
    /// Active `/head/events` SSE subscriber count (bounded by HTTP server cap).
    sse_subscribers: AtomicUsize,
    /// Per-client-IP active `/head/events` SSE subscriber counts.
    sse_ips: Mutex<HashMap<String, usize>>,
    /// Live health metrics updated by ingest/storage components.
    health_metrics: RwLock<HealthMetrics>,
    /// The last verified head the applied tip reached, and when (process start until then).
    last_synced: Mutex<(B256, std::time::Instant)>,
}

/// Reason an incoming `/head/events` SSE subscription was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SseAcquireError {
    GlobalCap,
    PerIpCap,
}

/// RAII token tracking one active `/head/events` SSE subscriber on [`NodeState`].
pub struct SseSubscriberGuard<B: FinalizedBackend> {
    state: Arc<NodeState<B>>,
    ip_key: String,
}

impl<B: FinalizedBackend> Drop for SseSubscriberGuard<B> {
    fn drop(&mut self) {
        let mut ips = self.state.sse_ips.lock();
        if !self.ip_key.is_empty() {
            if let Some(c) = ips.get_mut(&self.ip_key) {
                if *c <= 1 {
                    ips.remove(&self.ip_key);
                } else {
                    *c -= 1;
                }
            }
        }
        self.state.sse_subscribers.fetch_sub(1, Ordering::Relaxed);
    }
}

impl<B: FinalizedBackend> NodeState<B> {
    pub fn new(backend: B, config: OriginConfig, initial_view: ReadView) -> Self {
        Self {
            backend,
            config,
            view: RwLock::new(Arc::new(initial_view)),
            write_lock: Mutex::new(()),
            head_files: RwLock::new(HeadCache::default()),
            head_resolver: RwLock::new(None),
            head_events: (Mutex::new(0), Condvar::new()),
            sse_subscribers: AtomicUsize::new(0),
            sse_ips: Mutex::new(HashMap::new()),
            health_metrics: RwLock::new(HealthMetrics::default()),
            last_synced: Mutex::new((B256::ZERO, std::time::Instant::now())),
        }
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn config(&self) -> &OriginConfig {
        &self.config
    }

    /// Pin an atomic, consistent [`ReadView`] snapshot.
    pub fn snapshot(&self) -> Arc<ReadView> {
        Arc::clone(&self.view.read())
    }

    /// Return the ascending unfinalized chain `(F+1..=target_hash)` from the
    /// current snapshot, or `None` if `target_hash` is not on the canonical chain.
    pub fn unfinalized_chain_up_to(&self, target_hash: B256) -> Option<Vec<Arc<BlockLayer>>> {
        self.snapshot().unfinalized_chain_up_to(target_hash)
    }

    /// Pin a [`PinnedTileSource`] for account (`owner: None`) or storage
    /// (`owner: Some(owner_hash)`) tile building.
    pub fn tile_source(&self, owner: Option<B256>) -> PinnedTileSource<'_, B> {
        self.tile_source_for_view(self.snapshot(), owner)
    }

    /// Build a [`PinnedTileSource`] over an already-pinned [`Arc<ReadView>`].
    pub fn tile_source_for_view(
        &self,
        view: Arc<ReadView>,
        owner: Option<B256>,
    ) -> PinnedTileSource<'_, B> {
        PinnedTileSource {
            inner: PinnedLookup::new(&self.backend, view),
            owner,
        }
    }

    /// Pin a [`PinnedStateReader`] so `trie_upd::apply_bal` runs directly
    /// against one consistent [`ReadView`].
    pub fn state_reader(&self) -> PinnedStateReader<'_, B> {
        self.state_reader_for_view(self.snapshot())
    }

    /// Build a [`PinnedStateReader`] over an already-pinned [`Arc<ReadView>`].
    pub fn state_reader_for_view(&self, view: Arc<ReadView>) -> PinnedStateReader<'_, B> {
        PinnedStateReader {
            inner: PinnedLookup::new(&self.backend, view),
        }
    }

    /// Append a verified unfinalized block layer on top of the current tip.
    ///
    /// If `unfinalized.len() >= config.state.max_unfinalized_blocks`, logs a
    /// warning and marks health status degraded without blocking reads or ingest.
    pub fn push_unfinalized(&self, layer: BlockLayer) -> Result<(), StateError> {
        let _w = self.write_lock.lock();
        let current = Arc::clone(&self.view.read());

        if layer.parent_hash != current.tip_hash {
            return Err(StateError::ParentMismatch {
                expected: current.tip_hash,
                actual: layer.parent_hash,
            });
        }
        let expected_num = current.tip_number.saturating_add(1);
        if layer.number != expected_num {
            return Err(StateError::NumberMismatch {
                expected: expected_num,
                actual: layer.number,
            });
        }

        let new_tip_num = layer.number;
        let new_tip_hash = layer.hash;
        let mut new_unfinalized = Vec::with_capacity(current.unfinalized.len() + 1);
        new_unfinalized.push(Arc::new(layer));
        new_unfinalized.extend(current.unfinalized.iter().cloned());

        let max_unfin = self.config.state.max_unfinalized_blocks as usize;
        if new_unfinalized.len() >= max_unfin {
            tracing::warn!(
                unfinalized_depth = new_unfinalized.len(),
                max_unfinalized_blocks = max_unfin,
                tip_number = new_tip_num,
                "unfinalized block depth reached limit; reporting degraded health"
            );
        }

        let new_view = ReadView {
            finalized: Arc::clone(&current.finalized),
            finalized_number: current.finalized_number,
            finalized_hash: current.finalized_hash,
            finalized_state_root: current.finalized_state_root,
            tip_number: new_tip_num,
            tip_hash: new_tip_hash,
            unfinalized: new_unfinalized,
            retention: Arc::clone(&current.retention),
            recent_immutables: Arc::clone(&current.recent_immutables),
        };

        let _old_view = std::mem::replace(&mut *self.view.write(), Arc::new(new_view));
        Ok(())
    }

    /// Reorg the unfinalized chain back to `ancestor_hash`, cleanly dropping
    /// all orphaned layers above it. Returns the number of dropped layers.
    pub fn reorg_to(&self, ancestor_hash: B256) -> Result<usize, StateError> {
        let _w = self.write_lock.lock();
        let current = Arc::clone(&self.view.read());

        if ancestor_hash == current.tip_hash {
            return Ok(0);
        }

        // Case 1: ancestor is an unfinalized layer.
        if let Some(idx) = current.unfinalized.iter().position(|l| l.hash == ancestor_hash) {
            let kept = current.unfinalized[idx..].to_vec();
            let tip = &kept[0];
            let new_view = ReadView {
                finalized: Arc::clone(&current.finalized),
                finalized_number: current.finalized_number,
                finalized_hash: current.finalized_hash,
                finalized_state_root: current.finalized_state_root,
                tip_number: tip.number,
                tip_hash: tip.hash,
                unfinalized: kept,
                retention: Arc::clone(&current.retention),
                recent_immutables: Arc::clone(&current.recent_immutables),
            };
            let _old_view = std::mem::replace(&mut *self.view.write(), Arc::new(new_view));
            return Ok(idx);
        }

        // Case 2: ancestor is `finalized_hash` — drop all unfinalized layers.
        if ancestor_hash == current.finalized_hash {
            let dropped = current.unfinalized.len();
            let new_view = ReadView {
                finalized: Arc::clone(&current.finalized),
                finalized_number: current.finalized_number,
                finalized_hash: current.finalized_hash,
                finalized_state_root: current.finalized_state_root,
                tip_number: current.finalized_number,
                tip_hash: current.finalized_hash,
                unfinalized: Vec::new(),
                retention: Arc::clone(&current.retention),
                recent_immutables: Arc::clone(&current.recent_immutables),
            };
            let _old_view = std::mem::replace(&mut *self.view.write(), Arc::new(new_view));
            return Ok(dropped);
        }

        Err(StateError::UnknownAncestor(ancestor_hash))
    }

    /// Advance finality from `F` to `finalized_hash` (`F+k`) and atomically
    /// install `new_snapshot` in the same `ReadView` swap.
    ///
    /// Both `overwritten_finalized_nodes` (caller-supplied overwritten upper and
    /// bottom-subtree nodes) and all nodes from `F+1..=F+k` are retained until
    /// `batch_expiry = new_finalized_number + retention_blocks` (never per-layer
    /// expiry, guaranteeing nodes created at `F+1` that remained live at `F+k-1`
    /// stay servable for the full retention window).
    pub fn advance_finality_with_snapshot(
        &self,
        finalized_hash: B256,
        new_snapshot: Arc<FinalizedSnapshot>,
        overwritten_finalized_nodes: impl IntoIterator<Item = (B256, Bytes)>,
    ) -> Result<FinalityAdvance, StateError> {
        let _w = self.write_lock.lock();
        let current = Arc::clone(&self.view.read());
        self.advance_finality_locked(
            current,
            finalized_hash,
            new_snapshot,
            overwritten_finalized_nodes,
        )
    }

    /// Advance finality from `F` to `finalized_hash` (`F+k`) without changing
    /// upper tries (convenience helper for unit tests).
    pub fn advance_finality(
        &self,
        finalized_hash: B256,
        overwritten_finalized_nodes: impl IntoIterator<Item = (B256, Bytes)>,
    ) -> Result<FinalityAdvance, StateError> {
        self.advance_finality_with_upper(
            finalized_hash,
            overwritten_finalized_nodes,
            UpperTrieUpdates::default(),
        )
    }

    /// Advance finality from `F` to `finalized_hash` (`F+k`) by applying
    /// `upper_updates` onto a cloned [`FinalizedSnapshot`] (for unit tests with
    /// mock backends), retaining any overwritten upper nodes automatically.
    pub fn advance_finality_with_upper(
        &self,
        finalized_hash: B256,
        overwritten_finalized_nodes: impl IntoIterator<Item = (B256, Bytes)>,
        upper_updates: UpperTrieUpdates,
    ) -> Result<FinalityAdvance, StateError> {
        let _w = self.write_lock.lock();
        let current = Arc::clone(&self.view.read());

        if finalized_hash == current.finalized_hash {
            return Ok(FinalityAdvance {
                finalized_number: current.finalized_number,
                finalized_hash,
                finalized_layers: 0,
                retained_nodes: 0,
                pruned_nodes: 0,
            });
        }

        let Some(idx) = current.unfinalized.iter().position(|l| l.hash == finalized_hash) else {
            return Err(StateError::UnknownFinalizedBlock(finalized_hash));
        };
        let target_layer = &current.unfinalized[idx];

        let mut next_snap = (*current.finalized).clone();
        next_snap.finalized_number = target_layer.number;
        next_snap.finalized_hash = finalized_hash;
        next_snap.finalized_state_root = target_layer.state_root;

        let mut all_overwritten: Vec<(B256, Bytes)> =
            overwritten_finalized_nodes.into_iter().collect();

        for (path, update) in upper_updates.account {
            let prev = next_snap.upper_account_node(&path).expect("read upper account node");
            if prev == update {
                continue;
            }
            next_snap.set_upper_account_node(path, update);
            if let Some(old_bytes) = prev {
                all_overwritten.push((keccak256(&old_bytes), old_bytes));
            }
        }

        for ((owner, path), update) in upper_updates.storage {
            let prev = next_snap.upper_storage_node(&owner, &path).expect("read upper storage node");
            if prev == update {
                continue;
            }
            next_snap.set_upper_storage_node(owner, path, update);
            if let Some(old_bytes) = prev {
                all_overwritten.push((keccak256(&old_bytes), old_bytes));
            }
        }

        self.advance_finality_locked(current, finalized_hash, Arc::new(next_snap), all_overwritten)
    }

    fn advance_finality_locked(
        &self,
        current: Arc<ReadView>,
        finalized_hash: B256,
        new_snapshot: Arc<FinalizedSnapshot>,
        overwritten_finalized_nodes: impl IntoIterator<Item = (B256, Bytes)>,
    ) -> Result<FinalityAdvance, StateError> {
        if finalized_hash == current.finalized_hash {
            return Ok(FinalityAdvance {
                finalized_number: current.finalized_number,
                finalized_hash,
                finalized_layers: 0,
                retained_nodes: 0,
                pruned_nodes: 0,
            });
        }

        let Some(idx) = current.unfinalized.iter().position(|l| l.hash == finalized_hash) else {
            return Err(StateError::UnknownFinalizedBlock(finalized_hash));
        };

        // Newly finalized layers in ascending block order (F+1..=F+k).
        let finalized_chain: Vec<Arc<BlockLayer>> =
            current.unfinalized[idx..].iter().rev().cloned().collect();
        let remaining_unfinalized = current.unfinalized[..idx].to_vec();

        let target_layer = finalized_chain
            .last()
            .expect("finalized_chain contains finalized_hash");
        let new_finalized_number = target_layer.number;
        let new_finalized_state_root = target_layer.state_root;
        let finalized_layers = finalized_chain.len();

        // Tag ALL nodes superseded or created across `F -> F+k` with uniform
        // `batch_expiry = new_finalized_number + retention_blocks`. Never use
        // per-layer expiry: a node introduced at `F+1` can remain live through
        // `F+k-1` and must remain servable until `F+k-1` exits the retention window.
        let batch_expiry = new_finalized_number.saturating_add(self.config.state.retention_blocks);

        let mut new_retention = (*current.retention).clone();
        let mut retained_nodes = 0usize;

        let mut insert_retained = |hash: B256, bytes: Bytes| {
            new_retention
                .entry(hash)
                .and_modify(|(exp, existing)| {
                    if batch_expiry > *exp {
                        *exp = batch_expiry;
                    }
                    *existing = bytes.clone();
                })
                .or_insert_with(|| {
                    retained_nodes += 1;
                    (batch_expiry, bytes)
                });
        };

        // 1. Retain caller-supplied overwritten finalized nodes (upper + bottom subtrees).
        for (h, bytes) in overwritten_finalized_nodes {
            insert_retained(h, bytes);
        }

        // 2. Retain only intermediate nodes created in `F+1..=F+k` that were
        //    overwritten or deleted before `F+k` (surviving nodes at `F+k` are
        //    already in `new_snapshot` at their exact trie paths).
        if finalized_chain.iter().all(|l| l.transition.is_some()) {
            let mut live_acct: HashMap<Nibbles, B256> = HashMap::new();
            let mut live_stor: HashMap<(B256, Nibbles), B256> = HashMap::new();
            for layer in &finalized_chain {
                let t = layer.transition.as_deref().unwrap();
                for &(p, _) in &t.account_delta.deleted {
                    live_acct.remove(&p);
                }
                for (p, h, _) in &t.account_delta.written {
                    live_acct.insert(*p, *h);
                }
                for (&owner, delta) in &t.storage_deltas {
                    for &(p, _) in &delta.deleted {
                        live_stor.remove(&(owner, p));
                    }
                    for (p, h, _) in &delta.written {
                        live_stor.insert((owner, *p), *h);
                    }
                }
            }
            for layer in &finalized_chain {
                let t = layer.transition.as_deref().unwrap();
                for (p, h, rlp) in &t.account_delta.written {
                    if live_acct.get(p) != Some(h) {
                        insert_retained(*h, rlp.clone());
                    }
                }
                for (&owner, delta) in &t.storage_deltas {
                    for (p, h, rlp) in &delta.written {
                        if live_stor.get(&(owner, *p)) != Some(h) {
                            insert_retained(*h, rlp.clone());
                        }
                    }
                }
            }
        } else {
            for layer in &finalized_chain[..finalized_chain.len() - 1] {
                for (&h, bytes) in &layer.nodes {
                    insert_retained(h, bytes.clone());
                }
            }
        }

        // 3. Prune expired retention entries (`expiry < new_finalized_number`).
        let before_prune = new_retention.len();
        new_retention.retain(|_, (exp, _)| *exp >= new_finalized_number);
        // A map never gives its table back on its own: one large batch would otherwise leave
        // every later copy of the map at that size.
        new_retention.shrink_to_fit();
        let pruned_nodes = before_prune - new_retention.len();

        // 4. Retain recent finalized immutable blobs (headers, BALs, bytecodes) in RAM
        //    until `batch_expiry` and prune expired entries.
        let mut new_immutables = (*current.recent_immutables).clone();
        for layer in &finalized_chain {
            if !layer.raw_header.is_empty() {
                new_immutables.insert(
                    (ImmutableKind::Header, layer.hash),
                    (batch_expiry, layer.raw_header.clone()),
                );
            }
            if !layer.raw_bal.is_empty() {
                new_immutables.insert(
                    (ImmutableKind::Bal, layer.bal_hash),
                    (batch_expiry, layer.raw_bal.clone()),
                );
            }
            for (&code_hash, code) in &layer.bytecodes {
                new_immutables
                    .insert((ImmutableKind::Bytecode, code_hash), (batch_expiry, code.clone()));
            }
        }
        new_immutables.retain(|_, (exp, _)| *exp >= new_finalized_number);

        let new_view = ReadView {
            finalized: new_snapshot,
            finalized_number: new_finalized_number,
            finalized_hash,
            finalized_state_root: new_finalized_state_root,
            tip_number: current.tip_number,
            tip_hash: current.tip_hash,
            unfinalized: remaining_unfinalized,
            retention: Arc::new(new_retention),
            recent_immutables: Arc::new(new_immutables),
        };

        // Atomic swap: drop the previous `Arc<ReadView>` outside the write lock
        // so large retention maps never deallocate while readers block.
        let _old_view = std::mem::replace(&mut *self.view.write(), Arc::new(new_view));

        Ok(FinalityAdvance {
            finalized_number: new_finalized_number,
            finalized_hash,
            finalized_layers,
            retained_nodes,
            pruned_nodes,
        })
    }

    /// Unified immutable lookup across unfinalized layers -> recent immutable RAM
    /// cache -> pinned `FinalizedSnapshot` pointer + `FinalizedBackend`, always
    /// verifying `keccak256(bytes) == *hash`.
    fn get_immutable(&self, kind: ImmutableKind, hash: &B256) -> Result<Option<Bytes>, StoreError> {
        if kind == ImmutableKind::Bytecode && *hash == KECCAK256_EMPTY {
            return Ok(Some(Bytes::new()));
        }
        let view = self.snapshot();

        for layer in &view.unfinalized {
            let found = match kind {
                ImmutableKind::Bytecode => layer.bytecodes.get(hash),
                ImmutableKind::Header => {
                    (layer.hash == *hash && !layer.raw_header.is_empty()).then_some(&layer.raw_header)
                }
                ImmutableKind::Bal => {
                    (layer.bal_hash == *hash && !layer.raw_bal.is_empty()).then_some(&layer.raw_bal)
                }
            };
            if let Some(bytes) = found {
                if keccak256(bytes) == *hash {
                    return Ok(Some(bytes.clone()));
                }
            }
        }

        if let Some((_, bytes)) = view.recent_immutables.get(&(kind, *hash)) {
            if keccak256(bytes) == *hash {
                return Ok(Some(bytes.clone()));
            }
        }

        let ptr_opt = if view.finalized.authoritative_ptrs {
            let ptr = view.finalized.immutable_ptr(kind, hash);
            if ptr.is_empty() {
                return Ok(None);
            }
            Some(ptr)
        } else {
            None
        };

        match self.backend.get_immutable(kind, hash, ptr_opt) {
            Ok(Some(bytes)) => {
                if keccak256(&bytes) == *hash {
                    Ok(Some(bytes))
                } else {
                    Err(StoreError::Backend(format!(
                        "corrupt finalized {kind:?} hash mismatch for {hash:#x}"
                    )))
                }
            }
            Ok(None) | Err(StoreError::NotFound(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Fetch bytecode by `code_hash`, verifying `keccak256(bytes) == code_hash`.
    pub fn get_bytecode(&self, code_hash: &B256) -> Result<Option<Bytes>, StoreError> {
        self.get_immutable(ImmutableKind::Bytecode, code_hash)
    }

    /// Fetch a canonical RLP execution header by `block_hash`, verifying
    /// `keccak256(raw_header) == block_hash`.
    pub fn get_header(&self, block_hash: &B256) -> Result<Option<Bytes>, StoreError> {
        self.get_immutable(ImmutableKind::Header, block_hash)
    }

    /// Fetch a raw RLP EIP-7928 BAL by `bal_hash`, verifying
    /// `keccak256(raw_bal) == bal_hash`.
    pub fn get_bal(&self, bal_hash: &B256) -> Result<Option<Bytes>, StoreError> {
        self.get_immutable(ImmutableKind::Bal, bal_hash)
    }

    /// Enable disk persistence under `head_dir` (`bootstrap/<cp>.json` and
    /// `updates/<period>.json`), loading up to 64 validated files into RAM.
    pub fn enable_head_persistence(&self, head_dir: &Path) -> std::io::Result<()> {
        let boot_dir = head_dir.join("bootstrap");
        let upd_dir = head_dir.join("updates");
        std::fs::create_dir_all(&boot_dir)?;
        std::fs::create_dir_all(&upd_dir)?;

        let mut loaded_boot = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&boot_dir) {
            for entry in entries.flatten() {
                if loaded_boot.len() >= 64 {
                    break;
                }
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("json") {
                    continue;
                }
                let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                if stem.len() == 64 && stem.bytes().all(|c| c.is_ascii_hexdigit()) {
                    if let (Ok(cp), Ok(bytes)) = (stem.parse::<B256>(), std::fs::read(&path)) {
                        if serde_json::from_slice::<serde_json::Value>(&bytes).is_ok() {
                            loaded_boot.push((cp, Bytes::from(bytes)));
                        }
                    }
                }
            }
        }

        let mut loaded_upd = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&upd_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("json") {
                    continue;
                }
                let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                if let (Ok(period), Ok(bytes)) = (stem.parse::<u64>(), std::fs::read(&path)) {
                    if serde_json::from_slice::<serde_json::Value>(&bytes).is_ok() {
                        loaded_upd.push((period, Bytes::from(bytes)));
                    }
                }
            }
        }

        let mut h = self.head_files.write();
        h.head_dir = Some(head_dir.to_path_buf());
        for (cp, body) in loaded_boot {
            h.bootstrap.entry(cp).or_insert(body);
        }
        for (period, body) in loaded_upd {
            h.updates_by_period.entry(period).or_insert(body);
        }
        Ok(())
    }

    /// Install an optional non-blocking resolver for `/head/bootstrap/<cp>` misses.
    pub fn set_head_resolver(&self, resolver: Arc<dyn HeadMissResolver>) {
        *self.head_resolver.write() = Some(resolver);
    }

    /// Update `/head/bootstrap/<cp>` and active `/head/bootstrap.json` payload.
    pub fn set_bootstrap(&self, checkpoint: B256, body: Bytes) {
        let dir = {
            let mut h = self.head_files.write();
            h.bootstrap.insert(checkpoint, body.clone());
            h.active_bootstrap = Some(checkpoint);
            h.head_dir.clone()
        };
        if let Some(d) = dir {
            persist_capped_bootstrap(&d.join("bootstrap"), checkpoint, &body);
        }
    }

    /// Lookup `/head/bootstrap/<cp>` in RAM, then disk, then `head_resolver`.
    pub fn get_or_resolve_bootstrap(&self, checkpoint: B256) -> BootstrapResolve {
        let head_dir = {
            let h = self.head_files.read();
            if let Some(b) = h.bootstrap.get(&checkpoint).cloned() {
                return BootstrapResolve::Found(b);
            }
            h.head_dir.clone()
        };
        if let Some(ref d) = head_dir {
            let disk_path = d.join("bootstrap").join(format!("{checkpoint:x}.json"));
            if let Ok(raw) = std::fs::read(&disk_path) {
                if serde_json::from_slice::<serde_json::Value>(&raw).is_ok() {
                    let body = Bytes::from(raw);
                    let mut h = self.head_files.write();
                    if h.bootstrap.len() < 64 {
                        h.bootstrap.insert(checkpoint, body.clone());
                    }
                    return BootstrapResolve::Found(body);
                }
            }
        }
        let Some(resolver) = self.head_resolver.read().clone() else {
            return BootstrapResolve::NotFound;
        };
        match resolver.resolve_bootstrap(checkpoint) {
            BootstrapResolve::Found(body) => {
                {
                    let mut h = self.head_files.write();
                    if h.bootstrap.len() < 64 {
                        h.bootstrap.insert(checkpoint, body.clone());
                    }
                }
                if let Some(d) = head_dir {
                    persist_capped_bootstrap(&d.join("bootstrap"), checkpoint, &body);
                }
                BootstrapResolve::Found(body)
            }
            other => other,
        }
    }

    /// Update verified `/head/updates/<period>` payload.
    pub fn set_period_updates(&self, period: u64, body: Bytes) {
        let dir = {
            let mut h = self.head_files.write();
            h.updates_by_period.insert(period, body.clone());
            h.head_dir.clone()
        };
        if let Some(d) = dir {
            persist_atomic_file(&d.join("updates").join(format!("{period}.json")), &body);
        }
    }

    /// Update `/head/updates` payload.
    pub fn set_updates(&self, body: Bytes) {
        self.head_files.write().updates = Some(body);
    }

    fn update_head_slot(slot: &mut Option<Bytes>, seq: &mut u64, next: Bytes) -> bool {
        if slot.as_ref() == Some(&next) {
            return false;
        }
        *slot = Some(next);
        *seq = seq.wrapping_add(1);
        true
    }

    /// Update `/head/finality` payload and notify `/head/events` subscribers if changed.
    pub fn set_finality_update(&self, body: Bytes) {
        let changed = {
            let mut h = self.head_files.write();
            let HeadCache { finality, finality_seq, .. } = &mut *h;
            Self::update_head_slot(finality, finality_seq, body)
        };
        if changed {
            self.bump_head_event_gen();
        }
    }

    /// Update `/head/optimistic` payload and notify `/head/events` subscribers if changed.
    pub fn set_optimistic_update(&self, body: Bytes) {
        let changed = {
            let mut h = self.head_files.write();
            let HeadCache { optimistic, optimistic_seq, .. } = &mut *h;
            Self::update_head_slot(optimistic, optimistic_seq, body)
        };
        if changed {
            self.bump_head_event_gen();
        }
    }

    /// Update `/head/latest` payload and notify `/head/events` subscribers if changed.
    pub fn set_latest_head(&self, head: &LatestHead) {
        let Ok(vec) = serde_json::to_vec(head) else {
            return;
        };
        let changed = {
            let mut h = self.head_files.write();
            let HeadCache { latest, latest_seq, .. } = &mut *h;
            Self::update_head_slot(latest, latest_seq, Bytes::from(vec))
        };
        if changed {
            self.bump_head_event_gen();
        }
    }

    fn bump_head_event_gen(&self) {
        let mut g = self.head_events.0.lock();
        *g = g.wrapping_add(1);
        self.head_events.1.notify_all();
    }

    /// Wake all `/head/events` subscribers immediately (e.g. on HTTP server shutdown).
    pub fn wake_head_events(&self) {
        let _g = self.head_events.0.lock();
        self.head_events.1.notify_all();
    }

    /// Current `/head/events` broadcast generation.
    pub fn head_event_gen(&self) -> u64 {
        *self.head_events.0.lock()
    }

    /// Block until `head_event_gen() != last_gen`, `stop` is set, or `timeout` elapses.
    pub fn wait_head_event(
        &self,
        last_gen: u64,
        timeout: Duration,
        stop: &std::sync::atomic::AtomicBool,
    ) -> u64 {
        let mut g = self.head_events.0.lock();
        if *g == last_gen && !stop.load(Ordering::Acquire) {
            let _ = self.head_events.1.wait_for(&mut g, timeout);
        }
        *g
    }

    /// Acquire a bounded `/head/events` subscriber slot (`None` when `>= max`).
    pub fn try_acquire_sse_subscriber(
        self: &Arc<Self>,
        max: usize,
    ) -> Option<SseSubscriberGuard<B>> {
        self.try_acquire_sse_subscriber_for_ip(max, max, "").ok()
    }

    /// Acquire a `/head/events` subscriber slot enforcing both global (`max_total`)
    /// and per-client-IP (`max_per_ip`) concurrency limits.
    pub fn try_acquire_sse_subscriber_for_ip(
        self: &Arc<Self>,
        max_total: usize,
        max_per_ip: usize,
        ip_key: &str,
    ) -> Result<SseSubscriberGuard<B>, SseAcquireError> {
        let mut ips = self.sse_ips.lock();
        let cur_total = self.sse_subscribers.load(Ordering::Relaxed);
        if cur_total >= max_total {
            return Err(SseAcquireError::GlobalCap);
        }
        if !ip_key.is_empty() {
            let cur_ip = ips.get(ip_key).copied().unwrap_or(0);
            if cur_ip >= max_per_ip {
                return Err(SseAcquireError::PerIpCap);
            }
            *ips.entry(ip_key.to_owned()).or_insert(0) += 1;
        }
        self.sse_subscribers.fetch_add(1, Ordering::Relaxed);
        Ok(SseSubscriberGuard {
            state: Arc::clone(self),
            ip_key: ip_key.to_owned(),
        })
    }

    pub fn active_sse_subscribers(&self) -> usize {
        self.sse_subscribers.load(Ordering::Relaxed)
    }

    /// Record that the applied tip reached the verified `head` at `at`. Seeing the same head
    /// again does not count, so a beacon endpoint serving a stale head cannot look healthy.
    pub fn mark_synced_at(&self, head: B256, at: std::time::Instant) {
        let mut last = self.last_synced.lock();
        if last.0 != head {
            *last = (head, at);
        }
    }

    /// Mutate runtime health metrics (slot, lag, pinned count, S3 stats).
    pub fn update_health_metrics(&self, f: impl FnOnce(&mut HealthMetrics)) {
        f(&mut self.health_metrics.write());
    }

    /// Snapshot current health metrics + state metadata for `GET /healthz`.
    pub fn health_status(&self) -> HealthStatus {
        let view = self.snapshot();
        let m = self.health_metrics.read().clone();
        let unfin_over_cap =
            view.unfinalized.len() >= self.config.state.max_unfinalized_blocks as usize;
        let secs_since_synced = self.last_synced.lock().1.elapsed().as_secs();
        let status = if m.halted {
            "halted"
        } else if m.degraded || unfin_over_cap || secs_since_synced > MAX_HEALTHY_UNSYNCED_SECS {
            "degraded"
        } else {
            "ok"
        };
        let (s3_gets, s3_puts, s3_errors) = match self.backend.s3_stats() {
            Some((g, p, e)) => (g.max(m.s3_gets), p.max(m.s3_puts), e.max(m.s3_errors)),
            None => (m.s3_gets, m.s3_puts, m.s3_errors),
        };
        let rss_bytes = current_rss_bytes().max(m.rss_bytes);
        HealthStatus {
            status: status.to_owned(),
            tip_slot: m.tip_slot,
            finalized_slot: m.finalized_slot,
            committee_slot: m.committee_slot,
            committee_hash: m.committee_hash,
            tip_block: view.tip_number,
            tip_hash: view.tip_hash,
            finalized_block: view.finalized_number,
            finalized_hash: view.finalized_hash,
            unfinalized_depth: view.unfinalized_depth(),
            retention_nodes: view.retention.len(),
            lag_blocks: m.lag_blocks,
            secs_since_synced,
            pinned_contracts: m.pinned_contracts,
            s3_gets,
            s3_puts,
            s3_errors,
            rss_bytes,
            nvme_bytes: m.nvme_bytes,
            r2_bytes: m.r2_bytes,
            sse_connected: m.sse_connected,
        }
    }
}

fn persist_capped_bootstrap(boot_dir: &Path, checkpoint: B256, body: &[u8]) {
    let target = boot_dir.join(format!("{checkpoint:x}.json"));
    if target.exists() {
        return;
    }
    let count = std::fs::read_dir(boot_dir)
        .map(|it| {
            it.flatten()
                .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("json"))
                .count()
        })
        .unwrap_or(0);
    if count >= 64 {
        return;
    }
    persist_atomic_file(&target, body);
}

fn persist_atomic_file(path: &Path, body: &[u8]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp = path.with_extension(format!("{pid}.{seq}.tmp"));
    if std::fs::write(&tmp, body).is_ok() {
        if std::fs::rename(&tmp, path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

pub(crate) fn current_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        return kb.saturating_mul(1024);
                    }
                }
            }
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Shared lookup core backed strictly by one pinned [`Arc<ReadView>`] +
/// per-request decoded-subtree cache (zero live `PackStore` index reads).
struct PinnedLookup<'a, B: FinalizedBackend> {
    backend: &'a B,
    view: Arc<ReadView>,
    subtree_cache: Mutex<HashMap<SubtreeKey, Option<HashMap<B256, Bytes>>>>,
}

impl<'a, B: FinalizedBackend> PinnedLookup<'a, B> {
    fn new(backend: &'a B, view: Arc<ReadView>) -> Self {
        Self {
            backend,
            view,
            subtree_cache: Mutex::new(HashMap::new()),
        }
    }

    /// Hint-free node lookup (`docs/origin-spec.md` §6):
    /// 1. `view.unfinalized` (newest to oldest)
    /// 2. `view.retention`
    /// 3. `view.finalized.upper_account` / `view.finalized.upper_storage`
    /// 4. `FinalizedBackend::get_subtree_zstd(&key, ptr)` using strictly `view.finalized`
    fn resolve_node(
        &self,
        owner: Option<B256>,
        path: &Nibbles,
        hash: &B256,
    ) -> Result<Option<Vec<u8>>, SourceError> {
        // 1. In-RAM unfinalized layers (newest first).
        for layer in &self.view.unfinalized {
            if let Some(bytes) = layer.nodes.get(hash) {
                if keccak256(bytes) == *hash {
                    return Ok(Some(bytes.to_vec()));
                }
            }
        }

        // 2. 256-block retention map.
        if let Some((_, bytes)) = self.view.retention.get(hash) {
            if keccak256(bytes) == *hash {
                return Ok(Some(bytes.to_vec()));
            }
        }

        // 3. Finalized upper trie in pinned `FinalizedSnapshot`.
        let upper = match owner {
            None => self.view.finalized.upper_account_node(path),
            Some(owner_hash) => self.view.finalized.upper_storage_node(&owner_hash, path),
        }
        .map_err(|e| SourceError::Backend(format!("read upper trie node: {e}")))?;
        if let Some(bytes) = upper {
            if keccak256(&bytes) == *hash {
                return Ok(Some(bytes.to_vec()));
            }
        }

        // 4. Finalized bottom subtree resolved strictly via pinned `FinalizedSnapshot`.
        // For depth-6 account tile roots, verify the requested `hash` matches the
        // child hash referenced by `upper_account` before fetching from NVMe/S3
        // (prevents unauthenticated random-hash 404 S3 amplification & cache thrash).
        if owner.is_none()
            && path.len() == PackDepth::D6.nibbles()
            && !self.upper_account_matches_depth6(path, hash)?
        {
            return Ok(None);
        }

        let Some(key) = self.subtree_key_for(owner, path) else {
            return Ok(None);
        };
        self.lookup_in_subtree(key, hash)
    }

    /// Check whether `upper_account` (when populated) references `(path, expected_hash)`
    /// as a child of `path`'s deepest upper-trie ancestor (`len < 6`).
    fn upper_account_matches_depth6(
        &self,
        path: &Nibbles,
        expected_hash: &B256,
    ) -> Result<bool, SourceError> {
        let node = |p: &Nibbles| {
            self.view
                .finalized
                .upper_account_node(p)
                .map_err(|e| SourceError::Backend(format!("read upper trie node: {e}")))
        };
        for len in (0..PackDepth::D6.nibbles()).rev() {
            let anc = path.slice(..len);
            if let Some(rlp) = node(&anc)? {
                let Ok(kids) = ethlight_tile::children(&anc, &rlp) else {
                    return Ok(true);
                };
                return Ok(kids.iter().any(|(cp, ch)| cp == path && ch == expected_hash));
            }
        }
        // No ancestor: nothing vouches for this hash, unless the upper trie is not populated.
        Ok(self.view.finalized.upper_account_is_empty())
    }

    fn subtree_key_for(&self, owner: Option<B256>, path: &Nibbles) -> Option<SubtreeKey> {
        match owner {
            None => {
                let prefix = nibbles_prefix_u32(path, PackDepth::D6.nibbles())?;
                Some(SubtreeKey::Account(prefix))
            }
            Some(owner_hash) => {
                let depth = self
                    .view
                    .finalized
                    .contract_meta(&owner_hash)
                    .or_else(|| {
                        if !self.view.finalized.authoritative_ptrs {
                            self.backend.contract_meta(&owner_hash)
                        } else {
                            None
                        }
                    })
                    .map_or(PackDepth::D0, |m| m.depth);
                let prefix = nibbles_prefix_u32(path, depth.nibbles())?;
                Some(SubtreeKey::Storage { owner: owner_hash, depth, prefix })
            }
        }
    }

    fn lookup_in_subtree(
        &self,
        key: SubtreeKey,
        hash: &B256,
    ) -> Result<Option<Vec<u8>>, SourceError> {
        {
            let cache = self.subtree_cache.lock();
            if let Some(entry) = cache.get(&key) {
                return Ok(entry.as_ref().and_then(|m| m.get(hash)).map(|b| b.to_vec()));
            }
        }

        let ptr_opt = if self.view.finalized.authoritative_ptrs {
            let ptr = self.view.finalized.subtree_ptr(&key);
            if ptr.is_empty() {
                self.subtree_cache.lock().insert(key, None);
                return Ok(None);
            }
            Some(ptr)
        } else {
            None
        };

        let zstd_opt = match self.backend.get_subtree_zstd(&key, ptr_opt) {
            Ok(v) => v,
            Err(StoreError::NotFound(_)) => None,
            Err(StoreError::Backend(msg)) | Err(StoreError::PreconditionFailed(msg)) => {
                return Err(SourceError::Backend(msg));
            }
        };

        let decoded_map = match zstd_opt {
            None => None,
            Some(compressed) => {
                let blob = SubtreeBlob::decode_zstd(&compressed)
                    .map_err(|e| SourceError::Backend(format!("decode subtree {key:?}: {e}")))?;
                let mut map = HashMap::with_capacity(blob.nodes.len());
                for node in blob.nodes {
                    let h = keccak256(&node);
                    map.insert(h, node);
                }
                Some(map)
            }
        };

        let result = decoded_map.as_ref().and_then(|m| m.get(hash)).map(|b| b.to_vec());
        self.subtree_cache.lock().insert(key, decoded_map);
        Ok(result)
    }
}

/// [`ethlight_tile::Source`] implementation pinned to one [`Arc<ReadView>`].
pub struct PinnedTileSource<'a, B: FinalizedBackend> {
    inner: PinnedLookup<'a, B>,
    owner: Option<B256>,
}

impl<B: FinalizedBackend> PinnedTileSource<'_, B> {
    pub fn view(&self) -> &Arc<ReadView> {
        &self.inner.view
    }
}

impl<B: FinalizedBackend> Source for PinnedTileSource<'_, B> {
    fn nodes(&self, level: &[Ref]) -> Result<Vec<Option<Vec<u8>>>, SourceError> {
        let mut out = Vec::with_capacity(level.len());
        for (path, hash) in level {
            out.push(self.inner.resolve_node(self.owner, path, hash)?);
        }
        Ok(out)
    }
}

/// [`StateReader`] implementation pinned to one [`Arc<ReadView>`] so
/// `trie_upd::apply_bal` runs directly against a consistent snapshot.
pub struct PinnedStateReader<'a, B: FinalizedBackend> {
    inner: PinnedLookup<'a, B>,
}

impl<B: FinalizedBackend> PinnedStateReader<'_, B> {
    pub fn view(&self) -> &Arc<ReadView> {
        &self.inner.view
    }
}

impl<B: FinalizedBackend> StateReader for PinnedStateReader<'_, B> {
    fn get_account_node(&self, path: &Nibbles, hash: &B256) -> Result<Option<Vec<u8>>, String> {
        self.inner
            .resolve_node(None, path, hash)
            .map_err(|e| match e {
                SourceError::Backend(msg) => msg,
            })
    }

    fn get_storage_node(
        &self,
        owner: &B256,
        path: &Nibbles,
        hash: &B256,
    ) -> Result<Option<Vec<u8>>, String> {
        self.inner
            .resolve_node(Some(*owner), path, hash)
            .map_err(|e| match e {
                SourceError::Backend(msg) => msg,
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{ContractMeta, PackPtr};
    use crate::trie_upd::{apply_parsed_bal, get_leaf, update_trie, TrieNodeReader};
    use alloy_eip7928::{AccountChanges, BalanceChange, BlockAccessIndex, NonceChange};
    use alloy_primitives::{Address, U256};
    use alloy_trie::{proof::ProofRetainer, HashBuilder, EMPTY_ROOT_HASH};
    use ethlight_tile::{build, check, MAX_TILE};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;

    /// Thread-safe in-memory [`FinalizedBackend`] for tests (supports both
    /// key-based mock mode and `PackPtr`-addressed authoritative snapshot mode).
    #[derive(Default)]
    struct MockBackend {
        subtrees: RwLock<HashMap<SubtreeKey, Vec<u8>>>,
        by_ptr: RwLock<HashMap<PackPtr, Vec<u8>>>,
        immutables: RwLock<HashMap<(ImmutableKind, B256), Bytes>>,
        immutables_by_ptr: RwLock<HashMap<PackPtr, Bytes>>,
        meta: RwLock<HashMap<B256, ContractMeta>>,
        fail_reads: AtomicBool,
    }

    impl MockBackend {
        fn put_subtree(&self, key: SubtreeKey, blob: &SubtreeBlob) {
            let zstd = blob.encode_zstd(1).unwrap();
            self.subtrees.write().insert(key, zstd);
        }

        fn put_subtree_ptr(&self, ptr: PackPtr, blob: &SubtreeBlob) {
            let zstd = blob.encode_zstd(1).unwrap();
            self.by_ptr.write().insert(ptr, zstd);
        }

        fn put_immutable(&self, kind: ImmutableKind, hash: B256, body: Bytes) {
            self.immutables.write().insert((kind, hash), body);
        }

        fn put_immutable_ptr(&self, ptr: PackPtr, body: Bytes) {
            self.immutables_by_ptr.write().insert(ptr, body);
        }

        fn put_meta(&self, owner: B256, meta: ContractMeta) {
            self.meta.write().insert(owner, meta);
        }
    }

    impl FinalizedBackend for MockBackend {
        fn get_subtree_zstd(
            &self,
            key: &SubtreeKey,
            ptr: Option<PackPtr>,
        ) -> Result<Option<Vec<u8>>, StoreError> {
            if self.fail_reads.load(Ordering::Relaxed) {
                return Err(StoreError::Backend("injected s3 timeout".into()));
            }
            if let Some(p) = ptr {
                return Ok(self.by_ptr.read().get(&p).cloned());
            }
            Ok(self.subtrees.read().get(key).cloned())
        }

        fn get_immutable(
            &self,
            kind: ImmutableKind,
            hash: &B256,
            ptr: Option<PackPtr>,
        ) -> Result<Option<Bytes>, StoreError> {
            if self.fail_reads.load(Ordering::Relaxed) {
                return Err(StoreError::Backend("injected s3 timeout".into()));
            }
            if let Some(p) = ptr {
                return Ok(self.immutables_by_ptr.read().get(&p).cloned());
            }
            Ok(self.immutables.read().get(&(kind, *hash)).cloned())
        }

        fn contract_meta(&self, owner: &B256) -> Option<ContractMeta> {
            self.meta.read().get(owner).copied()
        }
    }

    fn build_trie(leaves: &[(B256, Vec<u8>)]) -> (B256, HashMap<Nibbles, Bytes>) {
        let mut sorted: Vec<(Nibbles, &[u8])> =
            leaves.iter().map(|(k, v)| (Nibbles::unpack(*k), v.as_slice())).collect();
        sorted.sort_by_key(|(k, _)| *k);
        let targets: Vec<Nibbles> = sorted.iter().map(|(k, _)| *k).collect();
        let mut hb = HashBuilder::default().with_proof_retainer(ProofRetainer::from_iter(targets));
        for (k, v) in &sorted {
            hb.add_leaf(*k, v);
        }
        let root = hb.root();
        let nodes = hb.take_proof_nodes().into_nodes_sorted().into_iter().collect();
        (root, nodes)
    }

    fn dummy_layer(
        number: u64,
        parent_hash: B256,
        state_root: B256,
        nodes: HashMap<B256, Bytes>,
    ) -> BlockLayer {
        let raw_header = Bytes::from(format!("header-{number}-{parent_hash:#x}").into_bytes());
        let hash = keccak256(&raw_header);
        let raw_bal = Bytes::from(format!("bal-{number}-{parent_hash:#x}").into_bytes());
        let bal_hash = keccak256(&raw_bal);
        BlockLayer {
            number,
            hash,
            parent_hash,
            state_root,
            bal_hash,
            nodes,
            bytecodes: HashMap::new(),
            raw_header,
            raw_bal,
            transition: None,
        }
    }

    fn split_account_nodes_into_upper_and_subtrees(
        nodes: &HashMap<Nibbles, Bytes>,
    ) -> (HashMap<Nibbles, Bytes>, HashMap<SubtreeKey, SubtreeBlob>) {
        let mut upper = HashMap::new();
        let mut buckets: HashMap<u32, Vec<(Nibbles, Bytes)>> = HashMap::new();
        for (path, bytes) in nodes {
            if path.len() < 6 {
                upper.insert(*path, bytes.clone());
            } else {
                let prefix = nibbles_prefix_u32(path, 6).unwrap();
                buckets.entry(prefix).or_default().push((*path, bytes.clone()));
            }
        }
        let mut blobs = HashMap::new();
        for (prefix, mut entries) in buckets {
            entries.sort_by_key(|(p, _)| (p.len(), *p));
            let root_hash = keccak256(&entries[0].1);
            let raw_nodes: Vec<Bytes> = entries.into_iter().map(|(_, b)| b).collect();
            blobs.insert(SubtreeKey::Account(prefix), SubtreeBlob::new(root_hash, raw_nodes));
        }
        (upper, blobs)
    }

    #[test]
    fn intermediate_node_retention_across_multi_block_finality_batch() {
        let mut leaves: Vec<(B256, Vec<u8>)> = (0u32..32)
            .map(|i| (keccak256(i.to_be_bytes()), vec![i as u8; 40]))
            .collect();
        let (root_f, nodes_f) = build_trie(&leaves);

        let mut cfg = OriginConfig::default();
        cfg.state.retention_blocks = 8;

        let backend = MockBackend::default();
        let (upper_f, subtrees_f) = split_account_nodes_into_upper_and_subtrees(&nodes_f);
        for (k, blob) in &subtrees_f {
            backend.put_subtree(*k, blob);
        }

        let f_hash = B256::repeat_byte(0x10);
        let state = NodeState::new(
            backend,
            cfg,
            ReadView::new(10, f_hash, root_f, upper_f.clone(), HashMap::new()),
        );

        // Push 4 unfinalized blocks: F+1 (11), F+2 (12), F+3 (13), F+4 (14).
        let mut roots = vec![root_f];
        let mut parent = f_hash;
        let mut last_nodes = nodes_f.clone();
        let mut block_hashes = vec![f_hash];

        for step in 1u64..=4 {
            leaves[0].1 = vec![(100 + step) as u8; 40];
            let (new_root, new_nodes) = build_trie(&leaves);
            let mut layer_nodes = HashMap::new();
            for (p, bytes) in &new_nodes {
                if last_nodes.get(p) != Some(bytes) {
                    layer_nodes.insert(keccak256(bytes), bytes.clone());
                }
            }
            let layer = dummy_layer(10 + step, parent, new_root, layer_nodes);
            parent = layer.hash;
            block_hashes.push(layer.hash);
            roots.push(new_root);
            last_nodes = new_nodes;
            state.push_unfinalized(layer).unwrap();
        }

        // Verify unfinalized_chain_up_to returns ascending F+1..=F+4.
        let chain = state.unfinalized_chain_up_to(block_hashes[4]).unwrap();
        assert_eq!(chain.iter().map(|l| l.number).collect::<Vec<_>>(), vec![11, 12, 13, 14]);

        let (upper_f4, subtrees_f4) = split_account_nodes_into_upper_and_subtrees(&last_nodes);
        for (k, blob) in &subtrees_f4 {
            state.backend().put_subtree(*k, blob);
        }

        let mut overwritten_finalized = Vec::new();
        for (p, bytes) in &nodes_f {
            if p.len() >= 6 && last_nodes.get(p) != Some(bytes) {
                overwritten_finalized.push((keccak256(bytes), bytes.clone()));
            }
        }
        let mut upper_updates = UpperTrieUpdates::default();
        for (p, bytes) in &upper_f4 {
            upper_updates.account.push((*p, Some(bytes.clone())));
        }
        for p in upper_f.keys() {
            if !upper_f4.contains_key(p) {
                upper_updates.account.push((*p, None));
            }
        }

        let adv = state
            .advance_finality_with_upper(block_hashes[4], overwritten_finalized, upper_updates)
            .unwrap();
        assert_eq!(adv.finalized_number, 14);
        assert_eq!(adv.finalized_layers, 4);
        assert!(adv.retained_nodes > 0);
        assert_eq!(state.snapshot().unfinalized.len(), 0);

        // Verify EVERY root from F (10) through F+4 (14) builds a valid tile!
        let src = state.tile_source(None);
        for (idx, &root) in roots.iter().enumerate() {
            let tile = build(&src, Nibbles::default(), root, MAX_TILE)
                .unwrap_or_else(|e| panic!("root[{idx}] ({root:#x}) failed to build: {e:?}"));
            check(&root, &tile.encode(), MAX_TILE).unwrap();
        }

        // M3 P1-13 regression check: advance finality to 21 (> 11 + 8 = 19, <= 14 + 8 = 22).
        // Because all nodes in the 11..=14 batch share uniform `batch_expiry = 14 + 8 = 22`,
        // block 11's root MUST STILL be servable at finalized block 21!
        for b in 15u64..=21 {
            let layer = dummy_layer(b, parent, roots[4], HashMap::new());
            parent = layer.hash;
            state.push_unfinalized(layer).unwrap();
        }
        let adv_mid = state.advance_finality(parent, Vec::new()).unwrap();
        assert_eq!(adv_mid.finalized_number, 21);
        assert_eq!(adv_mid.pruned_nodes, 0, "uniform batch_expiry must not prune before 14 + 8 = 22");
        let src_mid = state.tile_source(None);
        let tile_11 = build(&src_mid, Nibbles::default(), roots[1], MAX_TILE).unwrap();
        check(&roots[1], &tile_11.encode(), MAX_TILE).unwrap();

        // Advance past batch_expiry (23 > 22): now retention prunes cleanly.
        for b in 22u64..=23 {
            let layer = dummy_layer(b, parent, roots[4], HashMap::new());
            parent = layer.hash;
            state.push_unfinalized(layer).unwrap();
        }
        let adv2 = state.advance_finality(parent, Vec::new()).unwrap();
        assert_eq!(adv2.finalized_number, 23);
        assert!(adv2.pruned_nodes > 0);
        assert!(state.snapshot().retention.is_empty());
        assert_eq!(state.snapshot().retention.capacity(), 0, "the pruned table is given back");

        let src2 = state.tile_source(None);
        assert!(matches!(
            build(&src2, Nibbles::default(), roots[1], MAX_TILE),
            Err(ethlight_tile::BuildError::Missing(..))
        ));
        let live_tile = build(&src2, Nibbles::default(), roots[4], MAX_TILE).unwrap();
        check(&roots[4], &live_tile.encode(), MAX_TILE).unwrap();
    }

    #[test]
    fn transition_retention_skips_surviving_nodes_and_preserves_shared_hashes() {
        use crate::trie_upd::TrieDelta;

        let state = NodeState::new(
            MockBackend::default(),
            OriginConfig::default(),
            ReadView::new(0, B256::repeat_byte(0x01), B256::repeat_byte(0xaa), HashMap::new(), HashMap::new()),
        );

        let owner_a = B256::repeat_byte(0x11);
        let owner_b = B256::repeat_byte(0x22);
        let p_acct = Nibbles::from_nibbles([1, 2]);
        let p_stor = Nibbles::default();

        // Shared storage node hash written in F+1 for owner_a (later overwritten in F+2)
        // AND written in F+2 for owner_b (surviving at F+2).
        let shared_rlp = Bytes::from_static(b"shared-storage-root-rlp");
        let shared_hash = keccak256(&shared_rlp);

        let dead_acct_rlp = Bytes::from_static(b"dead-acct-f1");
        let dead_acct_hash = keccak256(&dead_acct_rlp);

        let live_acct_rlp = Bytes::from_static(b"live-acct-f2");
        let live_acct_hash = keccak256(&live_acct_rlp);

        let live_stor_a_rlp = Bytes::from_static(b"live-stor-a-f2");
        let live_stor_a_hash = keccak256(&live_stor_a_rlp);

        // Block 1 (F+1): writes `dead_acct_hash` at `p_acct` and `shared_hash` at `(owner_a, p_stor)`.
        let mut stor_1 = HashMap::new();
        stor_1.insert(
            owner_a,
            TrieDelta {
                new_root: shared_hash,
                written: vec![(p_stor, shared_hash, shared_rlp.clone())],
                deleted: vec![],
            },
        );
        let t1 = BlockTransition {
            new_state_root: B256::repeat_byte(0xbb),
            account_delta: TrieDelta {
                new_root: B256::repeat_byte(0xbb),
                written: vec![(p_acct, dead_acct_hash, dead_acct_rlp.clone())],
                deleted: vec![],
            },
            storage_deltas: stor_1,
            new_bytecodes: HashMap::new(),
            touched_accounts: vec![owner_a],
        };
        let b1_hash = B256::repeat_byte(0x02);
        state
            .push_unfinalized(BlockLayer::from_transition(
                1,
                b1_hash,
                B256::repeat_byte(0x01),
                KECCAK256_EMPTY,
                Bytes::new(),
                Bytes::new(),
                t1,
            ))
            .unwrap();

        // Block 2 (F+2): overwrites `p_acct` with `live_acct_hash`, overwrites `(owner_a, p_stor)`
        // with `live_stor_a_hash`, and writes `shared_hash` at `(owner_b, p_stor)`.
        let mut stor_2 = HashMap::new();
        stor_2.insert(
            owner_a,
            TrieDelta {
                new_root: live_stor_a_hash,
                written: vec![(p_stor, live_stor_a_hash, live_stor_a_rlp.clone())],
                deleted: vec![(p_stor, shared_hash)],
            },
        );
        stor_2.insert(
            owner_b,
            TrieDelta {
                new_root: shared_hash,
                written: vec![(p_stor, shared_hash, shared_rlp.clone())],
                deleted: vec![],
            },
        );
        let t2 = BlockTransition {
            new_state_root: B256::repeat_byte(0xcc),
            account_delta: TrieDelta {
                new_root: B256::repeat_byte(0xcc),
                written: vec![(p_acct, live_acct_hash, live_acct_rlp.clone())],
                deleted: vec![(p_acct, dead_acct_hash)],
            },
            storage_deltas: stor_2,
            new_bytecodes: HashMap::new(),
            touched_accounts: vec![owner_a, owner_b],
        };
        let b2_hash = B256::repeat_byte(0x03);
        state
            .push_unfinalized(BlockLayer::from_transition(
                2,
                b2_hash,
                b1_hash,
                KECCAK256_EMPTY,
                Bytes::new(),
                Bytes::new(),
                t2,
            ))
            .unwrap();

        let adv = state.advance_finality(b2_hash, Vec::new()).unwrap();
        assert_eq!(adv.finalized_number, 2);
        let snap = state.snapshot();

        // Surviving nodes at F+2 (`live_acct_hash`, `live_stor_a_hash`) MUST NOT be duplicated into retention.
        assert!(!snap.retention.contains_key(&live_acct_hash));
        assert!(!snap.retention.contains_key(&live_stor_a_hash));
        // Overwritten intermediate node `dead_acct_hash` MUST be retained.
        assert!(snap.retention.contains_key(&dead_acct_hash));
        // `shared_hash` was overwritten at `(owner_a, p_stor)` even though it is live at `(owner_b, p_stor)`,
        // so per-(owner, path) liveness MUST still retain it for F+1 historical proofs on `owner_a`.
        assert!(snap.retention.contains_key(&shared_hash));
    }

    #[test]
    fn unfinalized_reorg_drops_orphaned_layers_cleanly() {
        let mut leaves: Vec<(B256, Vec<u8>)> = (0u32..16)
            .map(|i| (keccak256(i.to_be_bytes()), vec![1; 40]))
            .collect();
        let (root0, nodes0) = build_trie(&leaves);
        let h0 = B256::repeat_byte(0x01);
        let state = NodeState::new(
            MockBackend::default(),
            OriginConfig::default(),
            ReadView::new(0, h0, root0, nodes0.clone(), HashMap::new()),
        );

        leaves[0].1 = vec![2; 40];
        let (root1, nodes1) = build_trie(&leaves);
        let l1 = dummy_layer(
            1,
            h0,
            root1,
            nodes1.values().map(|b| (keccak256(b), b.clone())).collect(),
        );
        let h1 = l1.hash;
        state.push_unfinalized(l1).unwrap();

        leaves[1].1 = vec![3; 40];
        let (root2a, nodes2a) = build_trie(&leaves);
        let l2a = dummy_layer(
            2,
            h1,
            root2a,
            nodes2a.values().map(|b| (keccak256(b), b.clone())).collect(),
        );
        let h2a = l2a.hash;
        state.push_unfinalized(l2a).unwrap();

        leaves[2].1 = vec![4; 40];
        let (root3a, nodes3a) = build_trie(&leaves);
        let l3a = dummy_layer(
            3,
            h2a,
            root3a,
            nodes3a.values().map(|b| (keccak256(b), b.clone())).collect(),
        );
        state.push_unfinalized(l3a).unwrap();
        assert_eq!(state.snapshot().tip_number, 3);

        assert!(build(&state.tile_source(None), Nibbles::default(), root3a, MAX_TILE).is_ok());

        let dropped = state.reorg_to(h1).unwrap();
        assert_eq!(dropped, 2);
        let view = state.snapshot();
        assert_eq!(view.tip_number, 1);
        assert_eq!(view.tip_hash, h1);
        assert_eq!(view.unfinalized.len(), 1);

        assert!(matches!(
            build(&state.tile_source(None), Nibbles::default(), root3a, MAX_TILE),
            Err(ethlight_tile::BuildError::Missing(..))
        ));
        assert!(build(&state.tile_source(None), Nibbles::default(), root1, MAX_TILE).is_ok());

        leaves[1].1 = vec![9; 40];
        leaves[2].1 = vec![1; 40];
        let (root2b, nodes2b) = build_trie(&leaves);
        let l2b = dummy_layer(
            2,
            h1,
            root2b,
            nodes2b.values().map(|b| (keccak256(b), b.clone())).collect(),
        );
        let h2b = l2b.hash;
        state.push_unfinalized(l2b).unwrap();
        assert_eq!(state.snapshot().tip_hash, h2b);
        assert!(build(&state.tile_source(None), Nibbles::default(), root2b, MAX_TILE).is_ok());

        assert_eq!(state.reorg_to(h0).unwrap(), 2);
        assert_eq!(state.snapshot().unfinalized.len(), 0);
        assert_eq!(state.snapshot().tip_hash, h0);

        assert_eq!(
            state.reorg_to(B256::repeat_byte(0xff)),
            Err(StateError::UnknownAncestor(B256::repeat_byte(0xff)))
        );
    }

    #[test]
    fn unfinalized_cap_marks_health_degraded_without_blocking_reads() {
        let mut cfg = OriginConfig::default();
        cfg.state.max_unfinalized_blocks = 3;
        cfg.state.retention_blocks = 16;

        let mut leaves: Vec<(B256, Vec<u8>)> = (0u32..16)
            .map(|i| (keccak256(i.to_be_bytes()), vec![10; 40]))
            .collect();
        let (root0, nodes0) = build_trie(&leaves);
        let h0 = B256::repeat_byte(0xaa);

        let state = NodeState::new(
            MockBackend::default(),
            cfg,
            ReadView::new(0, h0, root0, nodes0, HashMap::new()),
        );
        assert_eq!(state.health_status().status, "ok");

        // Going longer than MAX_HEALTHY_UNSYNCED_SECS without reaching a new head reports degraded.
        // (`checked_sub` is `None` only on a machine up for less than that; skip there.)
        let now = std::time::Instant::now();
        if let Some(past) = now.checked_sub(Duration::from_secs(MAX_HEALTHY_UNSYNCED_SECS + 60)) {
            let (head_a, head_b) = (B256::repeat_byte(0xa), B256::repeat_byte(0xb));
            state.mark_synced_at(head_a, past);
            let stale = state.health_status();
            assert_eq!(stale.status, "degraded");
            assert!(stale.secs_since_synced > MAX_HEALTHY_UNSYNCED_SECS);
            // The same head again (a stale beacon) does not count; a new head does.
            state.mark_synced_at(head_a, now);
            assert_eq!(state.health_status().status, "degraded");
            state.mark_synced_at(head_b, now);
            assert_eq!(state.health_status().status, "ok");
        }

        let mut parent = h0;
        let mut roots = vec![root0];
        let mut hashes = vec![h0];
        for b in 1u64..=4 {
            leaves[0].1 = vec![(20 + b) as u8; 40];
            let (root, nodes) = build_trie(&leaves);
            let layer = dummy_layer(
                b,
                parent,
                root,
                nodes.values().map(|n| (keccak256(n), n.clone())).collect(),
            );
            parent = layer.hash;
            hashes.push(layer.hash);
            roots.push(root);
            state.push_unfinalized(layer).unwrap();
        }

        // Exceeded max_unfinalized_blocks (4 >= 3): degraded, reads still work!
        let hz = state.health_status();
        assert_eq!(hz.status, "degraded");
        assert_eq!(hz.unfinalized_depth, 4);

        let src = state.tile_source(None);
        for &r in &roots {
            let t = build(&src, Nibbles::default(), r, MAX_TILE).unwrap();
            check(&r, &t.encode(), MAX_TILE).unwrap();
        }

        // Advance finality so unfinalized depth drops below 3 -> health returns to "ok".
        state.advance_finality(hashes[3], Vec::new()).unwrap();
        assert_eq!(state.health_status().status, "ok");
        assert_eq!(state.health_status().unfinalized_depth, 1);
    }

    #[test]
    fn atomic_finalized_snapshot_isolation_across_depth_resplit_and_flush() {
        // Verify a reader pinned to an older `Arc<ReadView>` with `authoritative_ptrs == true`
        // resolves `PackPtr` and `ContractMeta` strictly from its pinned `FinalizedSnapshot`,
        // even after `advance_finality_with_snapshot` swaps to a resplit D2 snapshot and
        // overwrites the backend's live metadata.
        let owner = keccak256(b"resplit-contract");
        let leaves_v1: Vec<(B256, Vec<u8>)> = (0u32..8)
            .map(|i| (keccak256(i.to_be_bytes()), vec![1; 32]))
            .collect();
        let (root_v1, nodes_v1) = build_trie(&leaves_v1);
        let mut entries_v1: Vec<(Nibbles, Bytes)> =
            nodes_v1.iter().map(|(p, b)| (*p, b.clone())).collect();
        entries_v1.sort_by_key(|(p, _)| (p.len(), *p));
        let blob_v1 = SubtreeBlob::new(root_v1, entries_v1.into_iter().map(|(_, b)| b).collect());

        let ptr_v1 = PackPtr { pack_id: 1, offset: 16, len: 100 };
        let code_v1 = Bytes::from_static(b"contract-bytecode-v1");
        let code_hash_v1 = keccak256(&code_v1);
        let code_ptr_v1 = PackPtr { pack_id: 2, offset: 16, len: 20 };

        let backend = MockBackend::default();
        backend.put_subtree_ptr(ptr_v1, &blob_v1);
        backend.put_immutable_ptr(code_ptr_v1, code_v1.clone());
        // Deliberately populate conflicting live backend metadata to prove PinnedLookup ignores it!
        backend.put_meta(owner, ContractMeta::new(PackDepth::D5, 999_999, 999_999));

        let mut snap1 = FinalizedSnapshot::empty_authoritative();
        snap1.manifest_seq = 1;
        snap1.finalized_number = 10;
        snap1.finalized_hash = B256::repeat_byte(0x10);
        snap1.finalized_state_root = EMPTY_ROOT_HASH;
        snap1.set_contract_meta(owner, ContractMeta::new(PackDepth::D0, 8, 100));
        snap1.set_subtree_ptr(
            SubtreeKey::Storage { owner, depth: PackDepth::D0, prefix: 0 },
            ptr_v1,
        );
        snap1.set_immutable_ptr(ImmutableKind::Bytecode, code_hash_v1, code_ptr_v1);

        let state = NodeState::new(
            backend,
            OriginConfig::default(),
            ReadView::from_snapshot(Arc::new(snap1)),
        );

        // Pin reader view BEFORE finality advances to a resplit D2 snapshot.
        let pinned_v1 = state.snapshot();

        // Push block 11 and advance finality with a brand-new authoritative snapshot where
        // the contract has resplit to D2 and D0 ptr is completely gone!
        let leaves_v2: Vec<(B256, Vec<u8>)> = (0u32..8)
            .map(|i| (keccak256(i.to_be_bytes()), vec![2; 32]))
            .collect();
        let (root_v2, nodes_v2) = build_trie(&leaves_v2);
        let l11 = dummy_layer(11, B256::repeat_byte(0x10), EMPTY_ROOT_HASH, HashMap::new());
        let h11 = l11.hash;
        state.push_unfinalized(l11).unwrap();

        let mut snap2 = FinalizedSnapshot::empty_authoritative();
        snap2.manifest_seq = 2;
        snap2.finalized_number = 11;
        snap2.finalized_hash = h11;
        snap2.finalized_state_root = EMPTY_ROOT_HASH;
        snap2.set_contract_meta(owner, ContractMeta::new(PackDepth::D2, 8, 200));
        // Put upper (< 2 nibbles) and bottom (>= 2 nibbles) in snap2.
        let mut buckets: HashMap<u32, Vec<(Nibbles, Bytes)>> = HashMap::new();
        for (p, b) in &nodes_v2 {
            if p.len() < 2 {
                snap2.set_upper_storage_node(owner, *p, Some(b.clone()));
            } else {
                let prefix = nibbles_prefix_u32(p, 2).unwrap();
                buckets.entry(prefix).or_default().push((*p, b.clone()));
            }
        }
        for (i, (prefix, mut ents)) in buckets.into_iter().enumerate() {
            ents.sort_by_key(|(p, _)| (p.len(), *p));
            let r = keccak256(&ents[0].1);
            let blob = SubtreeBlob::new(r, ents.into_iter().map(|(_, b)| b).collect());
            let ptr = PackPtr { pack_id: 3, offset: (i as u32 + 1) * 100, len: 50 };
            state.backend().put_subtree_ptr(ptr, &blob);
            snap2.set_subtree_ptr(
                SubtreeKey::Storage { owner, depth: PackDepth::D2, prefix },
                ptr,
            );
        }
        snap2.set_immutable_ptr(ImmutableKind::Bytecode, code_hash_v1, code_ptr_v1);

        state
            .advance_finality_with_snapshot(h11, Arc::new(snap2), Vec::new())
            .unwrap();

        // 1. Old pinned reader STILL resolves v1 via D0 ptr_v1 from snap1 without any 404!
        let old_src = state.tile_source_for_view(pinned_v1, Some(owner));
        let t1 = build(&old_src, Nibbles::default(), root_v1, MAX_TILE).unwrap();
        check(&root_v1, &t1.encode(), MAX_TILE).unwrap();

        // 2. New snapshot reader resolves v2 via D2 upper + bottom ptrs from snap2!
        let new_src = state.tile_source(Some(owner));
        let t2 = build(&new_src, Nibbles::default(), root_v2, MAX_TILE).unwrap();
        check(&root_v2, &t2.encode(), MAX_TILE).unwrap();

        // 3. Authoritative immutable lookup uses immutable_ptr directly; absent hash returns Ok(None).
        assert_eq!(state.get_bytecode(&code_hash_v1).unwrap(), Some(code_v1));
        assert_eq!(state.get_bytecode(&B256::repeat_byte(0x99)).unwrap(), None);
    }

    #[test]
    fn concurrent_finality_flush_and_tile_read_stress() {
        let mut leaves: Vec<(B256, Vec<u8>)> = (0u32..40)
            .map(|i| (keccak256(i.to_be_bytes()), vec![(i % 251) as u8; 48]))
            .collect();
        let (root0, nodes0) = build_trie(&leaves);
        let h0 = B256::repeat_byte(0x01);

        let mut cfg = OriginConfig::default();
        cfg.state.retention_blocks = 256;

        let backend = MockBackend::default();
        let (upper0, subtrees0) = split_account_nodes_into_upper_and_subtrees(&nodes0);
        for (k, blob) in &subtrees0 {
            backend.put_subtree(*k, blob);
        }

        let state = Arc::new(NodeState::new(
            backend,
            cfg,
            ReadView::new(0, h0, root0, upper0, HashMap::new()),
        ));

        let published_roots = Arc::new(RwLock::new(vec![root0]));
        let done = Arc::new(AtomicBool::new(false));
        let total_reads = Arc::new(AtomicUsize::new(0));

        let mut readers = Vec::new();
        for _ in 0..6 {
            let st = Arc::clone(&state);
            let roots = Arc::clone(&published_roots);
            let done_flag = Arc::clone(&done);
            let count = Arc::clone(&total_reads);
            readers.push(thread::spawn(move || {
                let mut iter = 0usize;
                while !done_flag.load(Ordering::Relaxed) || iter < 200 {
                    let view = st.snapshot();
                    let max_idx = view.tip_number as usize;
                    let target_root = {
                        let r = roots.read();
                        let pick = iter % (max_idx.min(r.len() - 1) + 1);
                        r[pick]
                    };
                    let src = st.tile_source_for_view(view, None);
                    let tile = build(&src, Nibbles::default(), target_root, MAX_TILE)
                        .unwrap_or_else(|e| panic!("false error building root {target_root:#x}: {e:?}"));
                    check(&target_root, &tile.encode(), MAX_TILE).unwrap();
                    count.fetch_add(1, Ordering::Relaxed);
                    iter += 1;
                }
            }));
        }

        let mut parent = h0;
        let mut prev_nodes = nodes0.clone();
        let mut last_finalized_nodes = nodes0;
        let mut batch_hashes = Vec::new();

        for b in 1u64..=60 {
            let slot = (b as usize) % leaves.len();
            leaves[slot].1 = vec![(b as u8).wrapping_mul(7); 48];
            let (new_root, new_nodes) = build_trie(&leaves);

            let mut delta_nodes = HashMap::new();
            for (p, bytes) in &new_nodes {
                if prev_nodes.get(p) != Some(bytes) {
                    delta_nodes.insert(keccak256(bytes), bytes.clone());
                }
            }
            let layer = dummy_layer(b, parent, new_root, delta_nodes);
            parent = layer.hash;
            batch_hashes.push(layer.hash);

            published_roots.write().push(new_root);
            state.push_unfinalized(layer).unwrap();
            prev_nodes = new_nodes.clone();

            if b % 4 == 0 {
                let (new_upper, new_subtrees) =
                    split_account_nodes_into_upper_and_subtrees(&new_nodes);
                for (k, blob) in &new_subtrees {
                    state.backend().put_subtree(*k, blob);
                }
                let mut overwritten = Vec::new();
                for (p, bytes) in &last_finalized_nodes {
                    if p.len() >= 6 && new_nodes.get(p) != Some(bytes) {
                        overwritten.push((keccak256(bytes), bytes.clone()));
                    }
                }
                let old_upper: HashMap<Nibbles, Bytes> = last_finalized_nodes
                    .iter()
                    .filter(|(p, _)| p.len() < 6)
                    .map(|(p, b)| (*p, b.clone()))
                    .collect();
                let mut upper_upd = UpperTrieUpdates::default();
                for (p, b) in &new_upper {
                    upper_upd.account.push((*p, Some(b.clone())));
                }
                for p in old_upper.keys() {
                    if !new_upper.contains_key(p) {
                        upper_upd.account.push((*p, None));
                    }
                }
                let fin_hash = *batch_hashes.last().unwrap();
                state
                    .advance_finality_with_upper(fin_hash, overwritten, upper_upd)
                    .unwrap();
                last_finalized_nodes = new_nodes;
                batch_hashes.clear();
            }
        }

        done.store(true, Ordering::Relaxed);
        for r in readers {
            r.join().unwrap();
        }
        assert!(total_reads.load(Ordering::Relaxed) >= 1200);
        assert_eq!(state.snapshot().finalized_number, 60);
    }

    #[test]
    fn pinned_state_reader_runs_apply_bal_directly() {
        let state = NodeState::new(
            MockBackend::default(),
            OriginConfig::default(),
            ReadView::new(0, B256::ZERO, EMPTY_ROOT_HASH, HashMap::new(), HashMap::new()),
        );

        let addr = Address::repeat_byte(0x42);
        let bal = vec![AccountChanges {
            address: addr,
            storage_changes: vec![],
            storage_reads: vec![],
            balance_changes: vec![BalanceChange::new(BlockAccessIndex(1), U256::from(1_000_000u64))],
            nonce_changes: vec![NonceChange::new(BlockAccessIndex(1), 5)],
            code_changes: vec![],
        }];

        let reader = state.state_reader();
        let transition = apply_parsed_bal(&reader, EMPTY_ROOT_HASH, &bal).unwrap();
        assert_ne!(transition.new_state_root, EMPTY_ROOT_HASH);

        let layer = BlockLayer::from_transition(
            1,
            B256::repeat_byte(0x11),
            B256::ZERO,
            B256::repeat_byte(0x22),
            Bytes::new(),
            Bytes::new(),
            transition,
        );
        assert!(layer.transition.is_some());
        let root1 = layer.state_root;
        state.push_unfinalized(layer).unwrap();

        let bal2 = vec![AccountChanges {
            address: addr,
            storage_changes: vec![],
            storage_reads: vec![],
            balance_changes: vec![BalanceChange::new(BlockAccessIndex(1), U256::from(2_000_000u64))],
            nonce_changes: vec![NonceChange::new(BlockAccessIndex(1), 6)],
            code_changes: vec![],
        }];
        let reader2 = state.state_reader();
        let t2 = apply_parsed_bal(&reader2, root1, &bal2).unwrap();
        assert_ne!(t2.new_state_root, root1);

        struct AcctReader<'a, B: FinalizedBackend>(&'a PinnedStateReader<'a, B>);
        impl<B: FinalizedBackend> TrieNodeReader for AcctReader<'_, B> {
            fn get_node(&self, path: &Nibbles, hash: &B256) -> Result<Option<Vec<u8>>, String> {
                self.0.get_account_node(path, hash)
            }
        }
        let leaf =
            get_leaf(&AcctReader(&reader2), root1, &Nibbles::unpack(keccak256(addr))).unwrap();
        assert!(leaf.is_some());

        let owner = keccak256(addr);
        let slot1 = keccak256(B256::repeat_byte(0xab));
        let slot2 = keccak256(B256::repeat_byte(0xcd));
        let delta = update_trie(
            &AcctReader(&reader2),
            EMPTY_ROOT_HASH,
            vec![
                (Nibbles::unpack(slot1), Some(alloy_rlp::encode(U256::from(7)))),
                (Nibbles::unpack(slot2), Some(alloy_rlp::encode(U256::from(9)))),
            ],
        )
        .unwrap();
        let blob = SubtreeBlob::new(
            delta.new_root,
            delta.written.iter().rev().map(|(_, _, r)| r.clone()).collect(),
        );
        state.backend().put_meta(owner, ContractMeta::new(PackDepth::D0, 2, 128));
        state.backend().put_subtree(
            SubtreeKey::Storage { owner, depth: PackDepth::D0, prefix: 0 },
            &blob,
        );
        let stor_src = state.tile_source(Some(owner));
        let stor_tile = build(&stor_src, Nibbles::default(), delta.new_root, MAX_TILE).unwrap();
        check(&delta.new_root, &stor_tile.encode(), MAX_TILE).unwrap();
    }

    #[test]
    fn backend_error_maps_to_source_error_backend_not_missing() {
        let backend = MockBackend::default();
        backend.fail_reads.store(true, Ordering::Relaxed);
        let state = NodeState::new(
            backend,
            OriginConfig::default(),
            ReadView::new(0, B256::ZERO, EMPTY_ROOT_HASH, HashMap::new(), HashMap::new()),
        );

        let path = Nibbles::from_nibbles([1, 2, 3, 4, 5, 6]);
        let src = state.tile_source(None);
        let err = build(&src, path, B256::repeat_byte(0x99), MAX_TILE).unwrap_err();
        assert!(matches!(err, ethlight_tile::BuildError::Backend(msg) if msg.contains("s3 timeout")));

        let im_err = state.get_bytecode(&B256::repeat_byte(0x77)).unwrap_err();
        assert!(matches!(im_err, StoreError::Backend(_)));

        state.backend().fail_reads.store(false, Ordering::Relaxed);
        assert_eq!(state.get_bytecode(&B256::repeat_byte(0x77)).unwrap(), None);
        assert_eq!(state.get_bytecode(&KECCAK256_EMPTY).unwrap(), Some(Bytes::new()));

        let good = Bytes::from_static(b"hello-code");
        let good_h = keccak256(&good);
        state.backend().put_immutable(ImmutableKind::Bytecode, good_h, good.clone());
        assert_eq!(state.get_bytecode(&good_h).unwrap(), Some(good));

        let bad_h = B256::repeat_byte(0x55);
        state
            .backend()
            .put_immutable(ImmutableKind::Bytecode, bad_h, Bytes::from_static(b"wrong-bytes"));
        assert!(matches!(state.get_bytecode(&bad_h), Err(StoreError::Backend(_))));
    }

    #[test]
    fn depth6_account_tile_rejects_mismatched_hash_without_backend_fetch() {
        // Construct keys that branch at nibbles 0..=6 so an account trie node sits
        // directly at path `123456` (path.len() == 6) under an upper_account ancestor.
        let mut leaves: Vec<(B256, Vec<u8>)> = Vec::new();
        // Sibling at nibble 0 so root branches instead of collapsing into a single leaf.
        let mut other = [0u8; 32];
        other[0] = 0x99;
        leaves.push((B256::from(other), vec![0x99; 40]));
        // 16 keys sharing prefix `0x123456` and diverging at nibble 6 (`k[3]` high nibble).
        for nib6 in 0..16u8 {
            let mut k = [0u8; 32];
            k[0] = 0x12;
            k[1] = 0x34;
            k[2] = 0x56;
            k[3] = nib6 << 4;
            leaves.push((B256::from(k), vec![nib6; 40]));
        }
        let (root, nodes) = build_trie(&leaves);
        let (upper, subtrees) = split_account_nodes_into_upper_and_subtrees(&nodes);

        // Find the node at path.len() == 6 (`123456`).
        let (target_path, target_rlp) = nodes
            .iter()
            .find(|(p, _)| p.len() == PackDepth::D6.nibbles())
            .expect("expected a depth-6 account trie node");
        let true_hash = keccak256(target_rlp);

        struct CountingBackend {
            inner: MockBackend,
            subtree_fetches: AtomicUsize,
        }
        impl FinalizedBackend for CountingBackend {
            fn get_subtree_zstd(
                &self,
                key: &SubtreeKey,
                ptr: Option<PackPtr>,
            ) -> Result<Option<Vec<u8>>, StoreError> {
                self.subtree_fetches.fetch_add(1, Ordering::SeqCst);
                self.inner.get_subtree_zstd(key, ptr)
            }
            fn get_immutable(
                &self,
                kind: ImmutableKind,
                hash: &B256,
                ptr: Option<PackPtr>,
            ) -> Result<Option<Bytes>, StoreError> {
                self.inner.get_immutable(kind, hash, ptr)
            }
            fn contract_meta(&self, owner: &B256) -> Option<ContractMeta> {
                self.inner.contract_meta(owner)
            }
        }

        let backend = CountingBackend {
            inner: MockBackend::default(),
            subtree_fetches: AtomicUsize::new(0),
        };
        for (k, blob) in &subtrees {
            backend.inner.put_subtree(*k, blob);
        }

        let state = NodeState::new(
            backend,
            OriginConfig::default(),
            ReadView::new(10, B256::repeat_byte(0x01), root, upper, HashMap::new()),
        );

        // Requesting a random/wrong hash at `target_path` (len == 6) MUST return Missing
        // with ZERO backend fetches!
        let bogus_hash = B256::repeat_byte(0xde);
        assert_ne!(bogus_hash, true_hash);
        let src_bad = state.tile_source(None);
        let err = build(&src_bad, *target_path, bogus_hash, MAX_TILE).unwrap_err();
        assert!(matches!(err, ethlight_tile::BuildError::Missing(..)));
        assert_eq!(
            state.backend().subtree_fetches.load(Ordering::SeqCst),
            0,
            "mismatched depth-6 hash must not trigger backend S3 fetch"
        );

        // Requesting the true hash at `target_path` fetches from backend and succeeds!
        let src_ok = state.tile_source(None);
        let tile = build(&src_ok, *target_path, true_hash, MAX_TILE).unwrap();
        check(&true_hash, &tile.encode(), MAX_TILE).unwrap();
        assert_eq!(state.backend().subtree_fetches.load(Ordering::SeqCst), 1);
    }
}
