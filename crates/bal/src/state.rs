//! Unfinalized layers, 256-block retention, non-finality spill, and pinned
//! `ReadView` (`docs/origin-spec.md` §6).
//!
//! Readers pin a single immutable `Arc<ReadView>` via [`BalState::snapshot`]
//! for the duration of a tile build or BAL application, preventing any TOCTOU
//! race when finality advances concurrently.

use crate::codec::{PackDepth, SubtreeBlob, SubtreeKey};
use crate::config::OriginConfig;
use crate::store::{FinalizedBackend, ImmutableKind, StoreError};
use crate::trie_upd::{BlockTransition, StateReader};
use alloy_primitives::{keccak256, Bytes, B256, KECCAK256_EMPTY};
use alloy_trie::Nibbles;
use ethlight_tile::{Ref, Source, SourceError};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
#[cfg(not(unix))]
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

const WAL_MAGIC: [u8; 4] = *b"ELWL";
const WAL_VERSION: u16 = 1;
const WAL_HEADER_LEN: usize = 4 + 2 + 2 + 4 + 32; // magic + version + flags + payload_len + blake3
const MAX_WAL_FRAME_RAW_BYTES: usize = 128 * 1024 * 1024;
static NEXT_WAL_GEN: AtomicU64 = AtomicU64::new(1);

/// Errors returned by [`BalState`] mutation operations.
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
    /// Disk/WAL I/O or integrity failure during non-finality spill or recovery.
    SpillIo(String),
}

impl std::fmt::Display for StateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StateError::ParentMismatch { expected, actual } => {
                write!(f, "parent hash mismatch: expected {expected:#x}, got {actual:#x}")
            }
            StateError::NumberMismatch { expected, actual } => {
                write!(f, "block number mismatch: expected {expected}, got {actual}")
            }
            StateError::UnknownAncestor(h) => write!(f, "unknown reorg ancestor {h:#x}"),
            StateError::UnknownFinalizedBlock(h) => write!(f, "unknown finalized block {h:#x}"),
            StateError::SpillIo(msg) => write!(f, "non-finality spill I/O error: {msg}"),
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
}

impl BlockLayer {
    /// Construct a [`BlockLayer`] from an applied [`BlockTransition`].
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
        for (_, h, rlp) in transition.account_delta.written {
            nodes.insert(h, Bytes::from(rlp));
        }
        for delta in transition.storage_deltas.into_values() {
            for (_, h, rlp) in delta.written {
                nodes.insert(h, Bytes::from(rlp));
            }
        }
        Self {
            number,
            hash,
            parent_hash,
            state_root: transition.new_state_root,
            bal_hash,
            nodes,
            bytecodes: transition.new_bytecodes,
            raw_header,
            raw_bal,
        }
    }
}

/// Upper-trie updates applied atomically during [`BalState::advance_finality_with_upper`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct UpperTrieUpdates {
    /// `(path, Some(raw_rlp))` inserts/updates, `(path, None)` removes from `upper_account`.
    pub account: Vec<(Nibbles, Option<Bytes>)>,
    /// `((owner, path), Some(raw_rlp))` inserts/updates, `((owner, path), None)` removes from `upper_storage`.
    pub storage: Vec<((B256, Nibbles), Option<Bytes>)>,
}

/// Summary returned by [`BalState::advance_finality`] / [`BalState::advance_finality_with_upper`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FinalityAdvance {
    pub finalized_number: u64,
    pub finalized_hash: B256,
    pub finalized_layers: usize,
    pub retained_nodes: usize,
    pub pruned_nodes: usize,
}

/// Metadata for a single unfinalized [`BlockLayer`] spilled to `unfinalized.wal`.
#[derive(Debug, Clone)]
pub struct SpilledLayerMeta {
    pub number: u64,
    pub hash: B256,
    pub parent_hash: B256,
    pub state_root: B256,
    pub bal_hash: B256,
    pub wal_offset: u64,
    pub wal_len: u32,
    node_hashes: Vec<B256>,
    bytecode_hashes: Vec<B256>,
}

/// Immutable snapshot of spilled unfinalized layers stored in an append-only
/// WAL file.
///
/// The open [`Arc<File>`] allows active [`ReadView`] snapshots to read via
/// positional I/O even if a subsequent finality flush unlinks the WAL path.
#[derive(Debug, Clone)]
pub struct SpilledLayers {
    pub wal_path: PathBuf,
    file: Arc<File>,
    next_offset: u64,
    /// Spilled layers in newest-first order (directly below `ReadView::unfinalized`).
    pub layers: Vec<SpilledLayerMeta>,
    node_index: HashMap<B256, usize>,
    bytecode_index: HashMap<B256, usize>,
    header_index: HashMap<B256, usize>,
    bal_index: HashMap<B256, usize>,
}

impl SpilledLayers {
    fn open_or_create(spill_dir: &Path) -> Result<Self, StateError> {
        fs::create_dir_all(spill_dir)
            .map_err(|e| StateError::SpillIo(format!("create spill dir {}: {e}", spill_dir.display())))?;
        let gen_id = NEXT_WAL_GEN.fetch_add(1, Ordering::Relaxed);
        let wal_path = spill_dir.join(format!("unfinalized.{gen_id}.wal"));
        let file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&wal_path)
            .map_err(|e| StateError::SpillIo(format!("open {}: {e}", wal_path.display())))?;
        Ok(Self {
            wal_path,
            file: Arc::new(file),
            next_offset: 0,
            layers: Vec::new(),
            node_index: HashMap::new(),
            bytecode_index: HashMap::new(),
            header_index: HashMap::new(),
            bal_index: HashMap::new(),
        })
    }

    /// Append a newly spilled layer (which is newer than any already-spilled
    /// layer, because we pop the oldest in-RAM layer as new blocks arrive).
    fn append_newer(&self, layer: &BlockLayer, zstd_level: i32) -> Result<Self, StateError> {
        let frame = encode_wal_frame(layer, zstd_level)?;
        let wal_len: u32 = frame
            .len()
            .try_into()
            .map_err(|_| StateError::SpillIo("spilled layer frame exceeds u32::MAX".into()))?;
        let wal_offset = self.next_offset;

        write_at_offset(&self.file, wal_offset, &frame)
            .map_err(|e| StateError::SpillIo(format!("write wal frame at {wal_offset}: {e}")))?;

        let meta = SpilledLayerMeta {
            number: layer.number,
            hash: layer.hash,
            parent_hash: layer.parent_hash,
            state_root: layer.state_root,
            bal_hash: layer.bal_hash,
            wal_offset,
            wal_len,
            node_hashes: layer.nodes.keys().copied().collect(),
            bytecode_hashes: layer.bytecodes.keys().copied().collect(),
        };

        let mut layers = Vec::with_capacity(self.layers.len() + 1);
        layers.push(meta);
        layers.extend(self.layers.iter().cloned());

        let mut out = Self {
            wal_path: self.wal_path.clone(),
            file: self.file.clone(),
            next_offset: wal_offset.saturating_add(wal_len as u64),
            layers,
            node_index: HashMap::new(),
            bytecode_index: HashMap::new(),
            header_index: HashMap::new(),
            bal_index: HashMap::new(),
        };
        out.rebuild_indexes();
        Ok(out)
    }

    fn with_layers(&self, layers: Vec<SpilledLayerMeta>) -> Self {
        let mut out = Self {
            wal_path: self.wal_path.clone(),
            file: self.file.clone(),
            next_offset: self.next_offset,
            layers,
            node_index: HashMap::new(),
            bytecode_index: HashMap::new(),
            header_index: HashMap::new(),
            bal_index: HashMap::new(),
        };
        out.rebuild_indexes();
        out
    }

    fn rebuild_indexes(&mut self) {
        self.node_index.clear();
        self.bytecode_index.clear();
        self.header_index.clear();
        self.bal_index.clear();
        // `layers` is newest-first: first insertion wins so lookups hit newest layer.
        for (idx, meta) in self.layers.iter().enumerate() {
            for &h in &meta.node_hashes {
                self.node_index.entry(h).or_insert(idx);
            }
            for &h in &meta.bytecode_hashes {
                self.bytecode_index.entry(h).or_insert(idx);
            }
            self.header_index.entry(meta.hash).or_insert(idx);
            self.bal_index.entry(meta.bal_hash).or_insert(idx);
        }
    }

    /// Read and decode spilled layer at `idx`, validating its BLAKE3 checksum.
    pub fn read_layer(&self, idx: usize) -> Result<BlockLayer, String> {
        let meta = self.layers.get(idx).ok_or_else(|| format!("spilled layer index {idx} out of bounds"))?;
        let mut buf = vec![0u8; meta.wal_len as usize];
        read_exact_at_offset(&self.file, meta.wal_offset, &mut buf)
            .map_err(|e| format!("wal read at {}: {e}", meta.wal_offset))?;
        decode_wal_frame(&buf)
    }

    fn read_layer_meta(&self, meta: &SpilledLayerMeta) -> Result<BlockLayer, String> {
        let mut buf = vec![0u8; meta.wal_len as usize];
        read_exact_at_offset(&self.file, meta.wal_offset, &mut buf)
            .map_err(|e| format!("wal read at {}: {e}", meta.wal_offset))?;
        decode_wal_frame(&buf)
    }
}

/// Atomic, immutable state snapshot pinned by readers for an entire tile build
/// or BAL application (`docs/origin-spec.md` §6).
#[derive(Debug, Clone)]
pub struct ReadView {
    pub finalized_number: u64,
    pub finalized_hash: B256,
    pub finalized_state_root: B256,
    pub tip_number: u64,
    pub tip_hash: B256,
    /// Unfinalized blocks from `finalized_hash..=tip_hash` (newest first).
    pub unfinalized: Vec<Arc<BlockLayer>>,
    /// Overwritten finalized nodes + intermediate nodes from `F+1..=F+k-1`,
    /// mapped as `node_hash -> (expiry_block, raw_rlp_node)`.
    pub retention: Arc<HashMap<B256, (u64, Bytes)>>,
    /// Finalized upper account trie nodes (`depth < 6`).
    pub upper_account: Arc<HashMap<Nibbles, Bytes>>,
    /// Finalized upper storage trie nodes (`depth < contract.pack_depth`).
    pub upper_storage: Arc<HashMap<(B256, Nibbles), Bytes>>,
    /// Older unfinalized layers spilled to disk during extended non-finality (newest first).
    pub spilled: Option<Arc<SpilledLayers>>,
    /// Recent finalized immutable blobs (bytecodes, headers, BALs) cached in RAM for `retention_blocks`.
    recent_immutables: Arc<HashMap<(ImmutableKind, B256), (u64, Bytes)>>,
}

impl ReadView {
    /// Create a fresh [`ReadView`] rooted at finalized block `(number, hash, state_root)`.
    pub fn new(
        finalized_number: u64,
        finalized_hash: B256,
        finalized_state_root: B256,
        upper_account: HashMap<Nibbles, Bytes>,
        upper_storage: HashMap<(B256, Nibbles), Bytes>,
    ) -> Self {
        Self {
            finalized_number,
            finalized_hash,
            finalized_state_root,
            tip_number: finalized_number,
            tip_hash: finalized_hash,
            unfinalized: Vec::new(),
            retention: Arc::new(HashMap::new()),
            upper_account: Arc::new(upper_account),
            upper_storage: Arc::new(upper_storage),
            spilled: None,
            recent_immutables: Arc::new(HashMap::new()),
        }
    }

    /// Current canonical tip state root (from newest unfinalized layer, or finalized root).
    pub fn tip_state_root(&self) -> B256 {
        if let Some(top) = self.unfinalized.first() {
            top.state_root
        } else if let Some(top) = self.spilled.as_ref().and_then(|s| s.layers.first()) {
            top.state_root
        } else {
            self.finalized_state_root
        }
    }

    /// Total unfinalized block depth (in-RAM + spilled to WAL).
    pub fn unfinalized_depth(&self) -> usize {
        self.unfinalized.len() + self.spilled_count()
    }

    /// Number of unfinalized layers currently spilled to disk.
    pub fn spilled_count(&self) -> usize {
        self.spilled.as_ref().map_or(0, |s| s.layers.len())
    }
}

/// Cached `/head/*` beacon light-client JSON payloads served by [`crate::http`].
#[derive(Debug, Default, Clone)]
pub struct HeadCache {
    /// Bootstrap JSON keyed by checkpoint root (`B256`).
    pub bootstrap: HashMap<B256, Bytes>,
    /// Period-keyed immutable sync-committee updates (`/head/updates/<period>`).
    pub updates_by_period: HashMap<u64, Bytes>,
    /// Latest sync-committee period updates JSON (`/head/updates`, short TTL).
    pub updates: Option<Bytes>,
    /// Latest verified finality update JSON.
    pub finality: Option<Bytes>,
    /// Latest verified optimistic update JSON.
    pub optimistic: Option<Bytes>,
}

/// Mutable runtime metrics folded into [`HealthStatus`] on `/healthz`.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthMetrics {
    pub tip_slot: u64,
    pub finalized_slot: u64,
    pub lag_blocks: u64,
    pub pinned_contracts: usize,
    pub s3_gets: u64,
    pub s3_puts: u64,
    pub s3_errors: u64,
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
    pub tip_block: u64,
    pub tip_hash: B256,
    pub finalized_block: u64,
    pub finalized_hash: B256,
    pub unfinalized_depth: usize,
    pub spilled_layers: usize,
    pub retention_nodes: usize,
    pub lag_blocks: u64,
    pub pinned_contracts: usize,
    pub s3_gets: u64,
    pub s3_puts: u64,
    pub s3_errors: u64,
}

/// Shared live state manager coordinating finalized storage, upper tries,
/// unfinalized layers, retention window, non-finality spill, `/head/*` cache,
/// and `/healthz` metrics.
pub struct BalState<B: FinalizedBackend> {
    backend: B,
    config: OriginConfig,
    /// Readers briefly read-lock and clone `Arc<ReadView>` so each tile build
    /// runs against one consistent snapshot (zero TOCTOU race).
    view: RwLock<Arc<ReadView>>,
    /// Serializes `push_unfinalized`, `reorg_to`, and `advance_finality`.
    write_lock: Mutex<()>,
    /// Optional local directory for `unfinalized.wal` non-finality spill.
    spill_dir: Option<PathBuf>,
    /// Cached `/head/*` JSON files.
    pub head_files: RwLock<HeadCache>,
    /// Live health metrics updated by ingest/storage components.
    health_metrics: RwLock<HealthMetrics>,
}

impl<B: FinalizedBackend> BalState<B> {
    pub fn new(backend: B, config: OriginConfig, initial_view: ReadView) -> Self {
        Self {
            backend,
            config,
            view: RwLock::new(Arc::new(initial_view)),
            write_lock: Mutex::new(()),
            spill_dir: None,
            head_files: RwLock::new(HeadCache::default()),
            health_metrics: RwLock::new(HealthMetrics::default()),
        }
    }

    /// Enable non-finality spill to `unfinalized.wal` inside `spill_dir`.
    pub fn with_spill_dir(mut self, spill_dir: PathBuf) -> Self {
        self.spill_dir = Some(spill_dir);
        self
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

    /// Pin a [`PinnedTileSource`] for account (`owner: None`) or storage
    /// (`owner: Some(owner_hash)`) tile building.
    pub fn tile_source(&self, owner: Option<B256>) -> PinnedTileSource<'_, B> {
        self.tile_source_for_view(self.snapshot(), owner)
    }

    /// Build a [`PinnedTileSource`] over an already-pinned [`Arc<ReadView>`].
    pub fn tile_source_for_view(&self, view: Arc<ReadView>, owner: Option<B256>) -> PinnedTileSource<'_, B> {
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
    /// When `unfinalized.len() > config.state.unfinalized_spill_blocks` and a
    /// `spill_dir` is configured, older unfinalized layers are spilled to
    /// `<spill_dir>/unfinalized.wal` while remaining fully queryable.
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

        let mut new_spilled = current.spilled.clone();
        let spill_limit = self.config.state.unfinalized_spill_blocks as usize;
        if let Some(ref spill_dir) = self.spill_dir {
            if spill_limit > 0 && new_unfinalized.len() > spill_limit {
                let mut spilled = match new_spilled.as_ref() {
                    Some(existing) => (**existing).clone(),
                    None => SpilledLayers::open_or_create(spill_dir)?,
                };
                while new_unfinalized.len() > spill_limit {
                    let oldest = new_unfinalized.pop().expect("len > spill_limit > 0");
                    spilled = spilled.append_newer(&oldest, self.config.packs.zstd_level)?;
                }
                new_spilled = Some(Arc::new(spilled));
            }
        }

        let new_view = ReadView {
            finalized_number: current.finalized_number,
            finalized_hash: current.finalized_hash,
            finalized_state_root: current.finalized_state_root,
            tip_number: new_tip_num,
            tip_hash: new_tip_hash,
            unfinalized: new_unfinalized,
            retention: current.retention.clone(),
            upper_account: current.upper_account.clone(),
            upper_storage: current.upper_storage.clone(),
            spilled: new_spilled,
            recent_immutables: current.recent_immutables.clone(),
        };

        let _old_view = std::mem::replace(&mut *self.view.write(), Arc::new(new_view));
        Ok(())
    }

    /// Reorg the unfinalized chain back to `ancestor_hash`, cleanly dropping
    /// all orphaned RAM (and spilled) layers above it.
    ///
    /// Returns the number of dropped layers.
    pub fn reorg_to(&self, ancestor_hash: B256) -> Result<usize, StateError> {
        let _w = self.write_lock.lock();
        let current = Arc::clone(&self.view.read());

        if ancestor_hash == current.tip_hash {
            return Ok(0);
        }

        // Case 1: ancestor is an in-RAM unfinalized layer.
        if let Some(idx) = current.unfinalized.iter().position(|l| l.hash == ancestor_hash) {
            let kept = current.unfinalized[idx..].to_vec();
            let tip = &kept[0];
            let new_view = ReadView {
                finalized_number: current.finalized_number,
                finalized_hash: current.finalized_hash,
                finalized_state_root: current.finalized_state_root,
                tip_number: tip.number,
                tip_hash: tip.hash,
                unfinalized: kept,
                retention: current.retention.clone(),
                upper_account: current.upper_account.clone(),
                upper_storage: current.upper_storage.clone(),
                spilled: current.spilled.clone(),
                recent_immutables: current.recent_immutables.clone(),
            };
            *self.view.write() = Arc::new(new_view);
            return Ok(idx);
        }

        // Case 2: ancestor is a spilled unfinalized layer.
        if let Some(ref spilled) = current.spilled {
            if let Some(s_idx) = spilled.layers.iter().position(|m| m.hash == ancestor_hash) {
                let dropped = current.unfinalized.len() + s_idx;
                let kept_spilled = spilled.with_layers(spilled.layers[s_idx..].to_vec());
                let tip = &kept_spilled.layers[0];
                let new_view = ReadView {
                    finalized_number: current.finalized_number,
                    finalized_hash: current.finalized_hash,
                    finalized_state_root: current.finalized_state_root,
                    tip_number: tip.number,
                    tip_hash: tip.hash,
                    unfinalized: Vec::new(),
                    retention: current.retention.clone(),
                    upper_account: current.upper_account.clone(),
                    upper_storage: current.upper_storage.clone(),
                    spilled: Some(Arc::new(kept_spilled)),
                    recent_immutables: current.recent_immutables.clone(),
                };
                *self.view.write() = Arc::new(new_view);
                return Ok(dropped);
            }
        }

        // Case 3: ancestor is `finalized_hash` — drop all unfinalized layers.
        if ancestor_hash == current.finalized_hash {
            let dropped = current.unfinalized_depth();
            if let Some(ref spilled) = current.spilled {
                let _ = fs::remove_file(&spilled.wal_path);
            }
            let new_view = ReadView {
                finalized_number: current.finalized_number,
                finalized_hash: current.finalized_hash,
                finalized_state_root: current.finalized_state_root,
                tip_number: current.finalized_number,
                tip_hash: current.finalized_hash,
                unfinalized: Vec::new(),
                retention: current.retention.clone(),
                upper_account: current.upper_account.clone(),
                upper_storage: current.upper_storage.clone(),
                spilled: None,
                recent_immutables: current.recent_immutables.clone(),
            };
            *self.view.write() = Arc::new(new_view);
            return Ok(dropped);
        }

        Err(StateError::UnknownAncestor(ancestor_hash))
    }

    /// Advance finality from `F` to `finalized_hash` (`F+k`), retaining both
    /// `overwritten_finalized_nodes` and intermediate nodes created in
    /// `F+1..=F+k-1` in `retention` until `expiry = finalized_number + retention_blocks`,
    /// pruning expired entries, and atomically publishing the new `Arc<ReadView>`.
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

    /// Advance finality from `F` to `finalized_hash` (`F+k`) and atomically
    /// apply finalized upper-trie updates alongside retention + pruning.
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

        // Locate `finalized_hash` across RAM unfinalized layers and spilled layers.
        // Recall both `unfinalized` and `spilled.layers` are stored newest-first,
        // with `unfinalized` sitting directly above `spilled`.
        enum FoundAt {
            Ram(usize),
            Spilled(usize),
        }
        let found = if let Some(idx) = current.unfinalized.iter().position(|l| l.hash == finalized_hash) {
            FoundAt::Ram(idx)
        } else if let Some(s_idx) = current
            .spilled
            .as_ref()
            .and_then(|s| s.layers.iter().position(|m| m.hash == finalized_hash))
        {
            FoundAt::Spilled(s_idx)
        } else {
            return Err(StateError::UnknownFinalizedBlock(finalized_hash));
        };

        // Collect newly finalized layers in ascending block order (F+1 ..= F+k)
        // and determine remaining unfinalized RAM + spilled layers.
        let mut finalized_chain: Vec<Arc<BlockLayer>> = Vec::new();
        let remaining_unfinalized: Vec<Arc<BlockLayer>>;
        let remaining_spilled: Option<Arc<SpilledLayers>>;
        let mut unlink_old_wal: Option<PathBuf> = None;

        match found {
            FoundAt::Ram(idx) => {
                // Every spilled layer is strictly older than `unfinalized[idx]`,
                // so all spilled layers are finalized.
                if let Some(ref spilled) = current.spilled {
                    for meta in spilled.layers.iter().rev() {
                        let layer = spilled
                            .read_layer_meta(meta)
                            .map_err(StateError::SpillIo)?;
                        finalized_chain.push(Arc::new(layer));
                    }
                    unlink_old_wal = Some(spilled.wal_path.clone());
                }
                // `unfinalized[idx..]` in reverse gives ascending order up to `F+k`.
                for layer in current.unfinalized[idx..].iter().rev() {
                    finalized_chain.push(Arc::clone(layer));
                }
                remaining_unfinalized = current.unfinalized[..idx].to_vec();
                remaining_spilled = None;
            }
            FoundAt::Spilled(s_idx) => {
                let spilled = current.spilled.as_ref().expect("found in spilled");
                for meta in spilled.layers[s_idx..].iter().rev() {
                    let layer = spilled
                        .read_layer_meta(meta)
                        .map_err(StateError::SpillIo)?;
                    finalized_chain.push(Arc::new(layer));
                }
                remaining_unfinalized = current.unfinalized.clone();
                if s_idx == 0 {
                    unlink_old_wal = Some(spilled.wal_path.clone());
                    remaining_spilled = None;
                } else {
                    remaining_spilled =
                        Some(Arc::new(spilled.with_layers(spilled.layers[..s_idx].to_vec())));
                }
            }
        }

        let target_layer = finalized_chain
            .last()
            .expect("finalized_chain contains finalized_hash");
        let new_finalized_number = target_layer.number;
        let new_finalized_state_root = target_layer.state_root;
        let finalized_layers = finalized_chain.len();

        // Tag nodes superseded across `F -> F+k` with `expiry = new_finalized_number + retention_blocks`.
        // Using `new_finalized_number` guarantees that a node created at `F+1` (or from `F`)
        // that remained live through `F+k-1` is never prematurely evicted before `F+k-1`
        // leaves the retention window.
        let batch_expiry = new_finalized_number.saturating_add(self.config.state.retention_blocks);

        let mut new_retention = (*current.retention).clone();
        let mut retained_nodes = 0usize;

        let mut insert_retained = |hash: B256, bytes: Bytes, expiry: u64| {
            new_retention
                .entry(hash)
                .and_modify(|(exp, existing)| {
                    if expiry > *exp {
                        *exp = expiry;
                    }
                    *existing = bytes.clone();
                })
                .or_insert_with(|| {
                    retained_nodes += 1;
                    (expiry, bytes)
                });
        };

        // 1. Retain caller-supplied overwritten finalized nodes (e.g. bottom-subtree nodes).
        for (h, bytes) in overwritten_finalized_nodes {
            insert_retained(h, bytes, batch_expiry);
        }

        // 2. Retain finalized layers' trie nodes whose retention window has not already expired.
        //    Including the tip finalized layer (`F+k`) guarantees mid-epoch finality advances
        //    before an S3 flush never lose `F+k`'s nodes, while per-layer expiry bounds RAM
        //    during recovery from long non-finality.
        for layer in &finalized_chain {
            let layer_exp = layer.number.saturating_add(self.config.state.retention_blocks);
            if layer_exp < new_finalized_number {
                continue;
            }
            for (&h, bytes) in &layer.nodes {
                insert_retained(h, bytes.clone(), layer_exp);
            }
        }

        // 3. Apply upper-trie updates, automatically retaining any overwritten upper nodes.
        let new_upper_account = if upper_updates.account.is_empty() {
            current.upper_account.clone()
        } else {
            let mut map = (*current.upper_account).clone();
            for (path, update) in upper_updates.account {
                let prev = match update {
                    Some(bytes) => {
                        if map.get(&path) == Some(&bytes) {
                            None
                        } else {
                            map.insert(path, bytes)
                        }
                    }
                    None => map.remove(&path),
                };
                if let Some(old_bytes) = prev {
                    insert_retained(keccak256(&old_bytes), old_bytes, batch_expiry);
                }
            }
            Arc::new(map)
        };

        let new_upper_storage = if upper_updates.storage.is_empty() {
            current.upper_storage.clone()
        } else {
            let mut map = (*current.upper_storage).clone();
            for (key, update) in upper_updates.storage {
                let prev = match update {
                    Some(bytes) => {
                        if map.get(&key) == Some(&bytes) {
                            None
                        } else {
                            map.insert(key, bytes)
                        }
                    }
                    None => map.remove(&key),
                };
                if let Some(old_bytes) = prev {
                    insert_retained(keccak256(&old_bytes), old_bytes, batch_expiry);
                }
            }
            Arc::new(map)
        };

        // 4. Prune expired retention entries (`expiry < new_finalized_number`).
        let before_prune = new_retention.len();
        new_retention.retain(|_, (exp, _)| *exp >= new_finalized_number);
        let pruned_nodes = before_prune - new_retention.len();

        // 5. Retain recent finalized immutable blobs (headers, BALs, bytecodes) in RAM
        //    for `retention_blocks` (`docs/origin-spec.md` §4.1) and prune expired entries.
        let mut new_immutables = (*current.recent_immutables).clone();
        for layer in &finalized_chain {
            let exp = layer.number.saturating_add(self.config.state.retention_blocks);
            if !layer.raw_header.is_empty() {
                new_immutables.insert((ImmutableKind::Header, layer.hash), (exp, layer.raw_header.clone()));
            }
            if !layer.raw_bal.is_empty() {
                new_immutables.insert((ImmutableKind::Bal, layer.bal_hash), (exp, layer.raw_bal.clone()));
            }
            for (&code_hash, code) in &layer.bytecodes {
                new_immutables.insert((ImmutableKind::Bytecode, code_hash), (exp, code.clone()));
            }
        }
        new_immutables.retain(|_, (exp, _)| *exp >= new_finalized_number);

        let new_view = ReadView {
            finalized_number: new_finalized_number,
            finalized_hash,
            finalized_state_root: new_finalized_state_root,
            tip_number: current.tip_number,
            tip_hash: current.tip_hash,
            unfinalized: remaining_unfinalized,
            retention: Arc::new(new_retention),
            upper_account: new_upper_account,
            upper_storage: new_upper_storage,
            spilled: remaining_spilled,
            recent_immutables: Arc::new(new_immutables),
        };

        // Atomic swap: drop the previous `Arc<ReadView>` outside the write lock
        // so large retention/spilled maps never deallocate while readers block.
        let _old_view = std::mem::replace(&mut *self.view.write(), Arc::new(new_view));

        // Safe to unlink old WAL path on Unix: any old `ReadView` still holds
        // its own open `Arc<File>` descriptor to the old inode.
        if let Some(wal_path) = unlink_old_wal {
            let _ = fs::remove_file(wal_path);
        }

        Ok(FinalityAdvance {
            finalized_number: new_finalized_number,
            finalized_hash,
            finalized_layers,
            retained_nodes,
            pruned_nodes,
        })
    }

    /// Fetch bytecode by `code_hash`, checking unfinalized layers -> spilled
    /// layers -> recent immutable RAM cache -> `FinalizedBackend`, and verifying
    /// `keccak256(bytes) == code_hash`.
    pub fn get_bytecode(&self, code_hash: &B256) -> Result<Option<Bytes>, StoreError> {
        if *code_hash == KECCAK256_EMPTY {
            return Ok(Some(Bytes::new()));
        }
        let view = self.snapshot();
        for layer in &view.unfinalized {
            if let Some(code) = layer.bytecodes.get(code_hash) {
                if keccak256(code) == *code_hash {
                    return Ok(Some(code.clone()));
                }
            }
        }
        if let Some(ref spilled) = view.spilled {
            if let Some(&idx) = spilled.bytecode_index.get(code_hash) {
                let layer = spilled.read_layer(idx).map_err(StoreError::Backend)?;
                if let Some(code) = layer.bytecodes.get(code_hash) {
                    if keccak256(code) == *code_hash {
                        return Ok(Some(code.clone()));
                    }
                }
            }
        }
        if let Some((_, code)) = view.recent_immutables.get(&(ImmutableKind::Bytecode, *code_hash)) {
            if keccak256(code) == *code_hash {
                return Ok(Some(code.clone()));
            }
        }
        match self.backend.get_immutable(ImmutableKind::Bytecode, code_hash) {
            Ok(Some(code)) => {
                if keccak256(&code) == *code_hash {
                    Ok(Some(code))
                } else {
                    Err(StoreError::Backend(format!(
                        "corrupt finalized bytecode hash mismatch for {code_hash:#x}"
                    )))
                }
            }
            Ok(None) | Err(StoreError::NotFound(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Fetch a canonical RLP execution header by `block_hash`, verifying
    /// `keccak256(raw_header) == block_hash`.
    pub fn get_header(&self, block_hash: &B256) -> Result<Option<Bytes>, StoreError> {
        let view = self.snapshot();
        for layer in &view.unfinalized {
            if layer.hash == *block_hash && !layer.raw_header.is_empty() && keccak256(&layer.raw_header) == *block_hash {
                return Ok(Some(layer.raw_header.clone()));
            }
        }
        if let Some(ref spilled) = view.spilled {
            if let Some(&idx) = spilled.header_index.get(block_hash) {
                let layer = spilled.read_layer(idx).map_err(StoreError::Backend)?;
                if !layer.raw_header.is_empty() && keccak256(&layer.raw_header) == *block_hash {
                    return Ok(Some(layer.raw_header));
                }
            }
        }
        if let Some((_, header)) = view.recent_immutables.get(&(ImmutableKind::Header, *block_hash)) {
            if keccak256(header) == *block_hash {
                return Ok(Some(header.clone()));
            }
        }
        match self.backend.get_immutable(ImmutableKind::Header, block_hash) {
            Ok(Some(header)) => {
                if keccak256(&header) == *block_hash {
                    Ok(Some(header))
                } else {
                    Err(StoreError::Backend(format!(
                        "corrupt finalized header hash mismatch for {block_hash:#x}"
                    )))
                }
            }
            Ok(None) | Err(StoreError::NotFound(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Fetch a raw RLP EIP-7928 BAL by `bal_hash`, verifying
    /// `keccak256(raw_bal) == bal_hash`.
    pub fn get_bal(&self, bal_hash: &B256) -> Result<Option<Bytes>, StoreError> {
        let view = self.snapshot();
        for layer in &view.unfinalized {
            if layer.bal_hash == *bal_hash && !layer.raw_bal.is_empty() && keccak256(&layer.raw_bal) == *bal_hash {
                return Ok(Some(layer.raw_bal.clone()));
            }
        }
        if let Some(ref spilled) = view.spilled {
            if let Some(&idx) = spilled.bal_index.get(bal_hash) {
                let layer = spilled.read_layer(idx).map_err(StoreError::Backend)?;
                if !layer.raw_bal.is_empty() && keccak256(&layer.raw_bal) == *bal_hash {
                    return Ok(Some(layer.raw_bal));
                }
            }
        }
        if let Some((_, bal)) = view.recent_immutables.get(&(ImmutableKind::Bal, *bal_hash)) {
            if keccak256(bal) == *bal_hash {
                return Ok(Some(bal.clone()));
            }
        }
        match self.backend.get_immutable(ImmutableKind::Bal, bal_hash) {
            Ok(Some(bal)) => {
                if keccak256(&bal) == *bal_hash {
                    Ok(Some(bal))
                } else {
                    Err(StoreError::Backend(format!(
                        "corrupt finalized BAL hash mismatch for {bal_hash:#x}"
                    )))
                }
            }
            Ok(None) | Err(StoreError::NotFound(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Update `/head/bootstrap/<cp>` payload.
    pub fn set_bootstrap(&self, checkpoint: B256, body: Bytes) {
        self.head_files.write().bootstrap.insert(checkpoint, body);
    }

    /// Update immutable `/head/updates/<period>` payload.
    pub fn set_period_updates(&self, period: u64, body: Bytes) {
        self.head_files.write().updates_by_period.insert(period, body);
    }

    /// Update `/head/updates` payload.
    pub fn set_updates(&self, body: Bytes) {
        self.head_files.write().updates = Some(body);
    }

    /// Update `/head/finality` payload.
    pub fn set_finality_update(&self, body: Bytes) {
        self.head_files.write().finality = Some(body);
    }

    /// Update `/head/optimistic` payload.
    pub fn set_optimistic_update(&self, body: Bytes) {
        self.head_files.write().optimistic = Some(body);
    }

    /// Mutate runtime health metrics (slot, lag, pinned count, S3 stats).
    pub fn update_health_metrics(&self, f: impl FnOnce(&mut HealthMetrics)) {
        f(&mut self.health_metrics.write());
    }

    /// Snapshot current health metrics + state metadata for `GET /healthz`.
    pub fn health_status(&self) -> HealthStatus {
        let view = self.snapshot();
        let m = self.health_metrics.read().clone();
        let status = if m.halted {
            "halted"
        } else if m.degraded {
            "degraded"
        } else {
            "ok"
        };
        HealthStatus {
            status: status.to_owned(),
            tip_slot: m.tip_slot,
            finalized_slot: m.finalized_slot,
            tip_block: view.tip_number,
            tip_hash: view.tip_hash,
            finalized_block: view.finalized_number,
            finalized_hash: view.finalized_hash,
            unfinalized_depth: view.unfinalized_depth(),
            spilled_layers: view.spilled_count(),
            retention_nodes: view.retention.len(),
            lag_blocks: m.lag_blocks,
            pinned_contracts: m.pinned_contracts,
            s3_gets: m.s3_gets,
            s3_puts: m.s3_puts,
            s3_errors: m.s3_errors,
        }
    }
}

/// Shared lookup core backed by one pinned [`Arc<ReadView>`] + per-request
/// decoded-subtree and spilled-layer caches.
struct PinnedLookup<'a, B: FinalizedBackend> {
    backend: &'a B,
    view: Arc<ReadView>,
    subtree_cache: Mutex<HashMap<SubtreeKey, Option<HashMap<B256, Bytes>>>>,
    spilled_cache: Mutex<HashMap<usize, Arc<BlockLayer>>>,
}

impl<'a, B: FinalizedBackend> PinnedLookup<'a, B> {
    fn new(backend: &'a B, view: Arc<ReadView>) -> Self {
        Self {
            backend,
            view,
            subtree_cache: Mutex::new(HashMap::new()),
            spilled_cache: Mutex::new(HashMap::new()),
        }
    }

    /// Hint-free node lookup (`docs/origin-spec.md` §6):
    /// 1. `unfinalized` (newest to oldest)
    /// 2. `spilled` (on-disk WAL, if any)
    /// 3. `retention`
    /// 4. `upper_account` / `upper_storage` in RAM
    /// 5. `FinalizedBackend::get_subtree_zstd` + `SubtreeBlob::decode_zstd`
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

        // 2. Spilled unfinalized layers on disk (if present).
        if let Some(ref spilled) = self.view.spilled {
            if let Some(&idx) = spilled.node_index.get(hash) {
                let layer = self.load_spilled_layer(spilled, idx)?;
                if let Some(bytes) = layer.nodes.get(hash) {
                    if keccak256(bytes) == *hash {
                        return Ok(Some(bytes.to_vec()));
                    }
                }
            }
        }

        // 3. 256-block retention map.
        if let Some((_, bytes)) = self.view.retention.get(hash) {
            if keccak256(bytes) == *hash {
                return Ok(Some(bytes.to_vec()));
            }
        }

        // 4. Finalized upper trie in RAM.
        match owner {
            None => {
                if let Some(bytes) = self.view.upper_account.get(path) {
                    if keccak256(bytes) == *hash {
                        return Ok(Some(bytes.to_vec()));
                    }
                }
            }
            Some(owner_hash) => {
                if let Some(bytes) = self.view.upper_storage.get(&(owner_hash, *path)) {
                    if keccak256(bytes) == *hash {
                        return Ok(Some(bytes.to_vec()));
                    }
                }
            }
        }

        // 5. Finalized bottom subtree via `FinalizedBackend`.
        let Some(key) = self.subtree_key_for(owner, path) else {
            return Ok(None);
        };
        self.lookup_in_subtree(key, hash)
    }

    fn load_spilled_layer(
        &self,
        spilled: &SpilledLayers,
        idx: usize,
    ) -> Result<Arc<BlockLayer>, SourceError> {
        if let Some(cached) = self.spilled_cache.lock().get(&idx) {
            return Ok(Arc::clone(cached));
        }
        let layer = Arc::new(spilled.read_layer(idx).map_err(SourceError::Backend)?);
        self.spilled_cache.lock().insert(idx, Arc::clone(&layer));
        Ok(layer)
    }

    fn subtree_key_for(&self, owner: Option<B256>, path: &Nibbles) -> Option<SubtreeKey> {
        match owner {
            None => {
                let prefix = nibbles_prefix_u32(path, PackDepth::D6.nibbles())?;
                Some(SubtreeKey::Account(prefix))
            }
            Some(owner_hash) => {
                let depth = self
                    .backend
                    .contract_meta(&owner_hash)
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

        let zstd_opt = match self.backend.get_subtree_zstd(&key) {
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

// ---------------------------------------------------------------------------
// WAL serialization for non-finality spilled BlockLayers
// ---------------------------------------------------------------------------

fn encode_wal_frame(layer: &BlockLayer, zstd_level: i32) -> Result<Vec<u8>, StateError> {
    let mut raw = Vec::new();
    raw.extend_from_slice(&layer.number.to_le_bytes());
    raw.extend_from_slice(layer.hash.as_slice());
    raw.extend_from_slice(layer.parent_hash.as_slice());
    raw.extend_from_slice(layer.state_root.as_slice());
    raw.extend_from_slice(layer.bal_hash.as_slice());

    push_bytes(&mut raw, &layer.raw_header)?;
    push_bytes(&mut raw, &layer.raw_bal)?;

    let nodes_len: u32 = layer
        .nodes
        .len()
        .try_into()
        .map_err(|_| StateError::SpillIo("too many nodes in layer".into()))?;
    raw.extend_from_slice(&nodes_len.to_le_bytes());
    for (h, b) in &layer.nodes {
        raw.extend_from_slice(h.as_slice());
        push_bytes(&mut raw, b)?;
    }

    let codes_len: u32 = layer
        .bytecodes
        .len()
        .try_into()
        .map_err(|_| StateError::SpillIo("too many bytecodes in layer".into()))?;
    raw.extend_from_slice(&codes_len.to_le_bytes());
    for (h, b) in &layer.bytecodes {
        raw.extend_from_slice(h.as_slice());
        push_bytes(&mut raw, b)?;
    }

    let compressed = zstd::stream::encode_all(io::Cursor::new(raw), zstd_level)
        .map_err(|e| StateError::SpillIo(format!("zstd encode wal layer: {e}")))?;
    let payload_len: u32 = compressed
        .len()
        .try_into()
        .map_err(|_| StateError::SpillIo("compressed wal layer exceeds u32::MAX".into()))?;
    let checksum = blake3::hash(&compressed);

    let mut frame = Vec::with_capacity(WAL_HEADER_LEN + compressed.len());
    frame.extend_from_slice(&WAL_MAGIC);
    frame.extend_from_slice(&WAL_VERSION.to_le_bytes());
    frame.extend_from_slice(&0u16.to_le_bytes());
    frame.extend_from_slice(&payload_len.to_le_bytes());
    frame.extend_from_slice(checksum.as_bytes());
    frame.extend_from_slice(&compressed);
    Ok(frame)
}

fn decode_wal_frame(frame: &[u8]) -> Result<BlockLayer, String> {
    if frame.len() < WAL_HEADER_LEN {
        return Err(format!("wal frame truncated ({} bytes)", frame.len()));
    }
    if frame[0..4] != WAL_MAGIC {
        return Err("invalid wal frame magic".into());
    }
    let version = u16::from_le_bytes([frame[4], frame[5]]);
    if version != WAL_VERSION {
        return Err(format!("unsupported wal version {version}"));
    }
    let payload_len = u32::from_le_bytes([frame[8], frame[9], frame[10], frame[11]]) as usize;
    let expected_hash = &frame[12..44];
    let compressed = &frame[44..];
    if compressed.len() != payload_len {
        return Err(format!(
            "wal frame payload len mismatch: header says {payload_len}, got {}",
            compressed.len()
        ));
    }
    let actual_hash = blake3::hash(compressed);
    if actual_hash.as_bytes() != expected_hash {
        return Err("wal frame blake3 checksum mismatch".into());
    }

    let decoder = zstd::stream::read::Decoder::new(io::Cursor::new(compressed))
        .map_err(|e| format!("zstd init wal layer: {e}"))?;
    let mut raw = Vec::new();
    decoder
        .take((MAX_WAL_FRAME_RAW_BYTES as u64).saturating_add(1))
        .read_to_end(&mut raw)
        .map_err(|e| format!("zstd decode wal layer: {e}"))?;
    if raw.len() > MAX_WAL_FRAME_RAW_BYTES {
        return Err(format!("wal layer exceeds {MAX_WAL_FRAME_RAW_BYTES} B limit"));
    }
    let mut cur = &raw[..];
    let number = read_u64(&mut cur)?;
    let hash = read_b256(&mut cur)?;
    let parent_hash = read_b256(&mut cur)?;
    let state_root = read_b256(&mut cur)?;
    let bal_hash = read_b256(&mut cur)?;
    let raw_header = read_bytes(&mut cur)?;
    let raw_bal = read_bytes(&mut cur)?;

    let nodes_len = read_u32(&mut cur)? as usize;
    let mut nodes = HashMap::with_capacity(nodes_len);
    for _ in 0..nodes_len {
        let h = read_b256(&mut cur)?;
        let b = read_bytes(&mut cur)?;
        nodes.insert(h, b);
    }

    let codes_len = read_u32(&mut cur)? as usize;
    let mut bytecodes = HashMap::with_capacity(codes_len);
    for _ in 0..codes_len {
        let h = read_b256(&mut cur)?;
        let b = read_bytes(&mut cur)?;
        bytecodes.insert(h, b);
    }

    if !cur.is_empty() {
        return Err(format!("trailing bytes in wal layer payload ({})", cur.len()));
    }

    Ok(BlockLayer {
        number,
        hash,
        parent_hash,
        state_root,
        bal_hash,
        nodes,
        bytecodes,
        raw_header,
        raw_bal,
    })
}

fn push_bytes(buf: &mut Vec<u8>, bytes: &[u8]) -> Result<(), StateError> {
    let len: u32 = bytes
        .len()
        .try_into()
        .map_err(|_| StateError::SpillIo("blob exceeds u32::MAX".into()))?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(bytes);
    Ok(())
}

fn read_u32(cur: &mut &[u8]) -> Result<u32, String> {
    if cur.len() < 4 {
        return Err("unexpected eof reading u32".into());
    }
    let v = u32::from_le_bytes([cur[0], cur[1], cur[2], cur[3]]);
    *cur = &cur[4..];
    Ok(v)
}

fn read_u64(cur: &mut &[u8]) -> Result<u64, String> {
    if cur.len() < 8 {
        return Err("unexpected eof reading u64".into());
    }
    let v = u64::from_le_bytes(cur[..8].try_into().unwrap());
    *cur = &cur[8..];
    Ok(v)
}

fn read_b256(cur: &mut &[u8]) -> Result<B256, String> {
    if cur.len() < 32 {
        return Err("unexpected eof reading B256".into());
    }
    let v = B256::from_slice(&cur[..32]);
    *cur = &cur[32..];
    Ok(v)
}

fn read_bytes(cur: &mut &[u8]) -> Result<Bytes, String> {
    let len = read_u32(cur)? as usize;
    if cur.len() < len {
        return Err("unexpected eof reading bytes".into());
    }
    let b = Bytes::copy_from_slice(&cur[..len]);
    *cur = &cur[len..];
    Ok(b)
}

#[cfg(unix)]
fn read_exact_at_offset(file: &File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short wal read"));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(not(unix))]
fn read_exact_at_offset(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<()> {
    use std::io::Read;
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)
}

#[cfg(unix)]
fn write_at_offset(file: &File, mut offset: u64, mut data: &[u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !data.is_empty() {
        let n = file.write_at(data, offset)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::WriteZero, "short wal write"));
        }
        offset += n as u64;
        data = &data[n..];
    }
    Ok(())
}

#[cfg(not(unix))]
fn write_at_offset(file: &File, offset: u64, data: &[u8]) -> io::Result<()> {
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.write_all(data)?;
    f.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::ContractMeta;
    use crate::trie_upd::{apply_parsed_bal, get_leaf, update_trie, TrieNodeReader};
    use alloy_eip7928::{AccountChanges, BalanceChange, BlockAccessIndex, NonceChange};
    use alloy_primitives::{Address, U256};
    use alloy_trie::{proof::ProofRetainer, HashBuilder, EMPTY_ROOT_HASH};
    use ethlight_tile::{build, check, MAX_TILE};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;

    /// Thread-safe in-memory [`FinalizedBackend`] for tests.
    #[derive(Default)]
    struct MockBackend {
        subtrees: RwLock<HashMap<SubtreeKey, Vec<u8>>>,
        immutables: RwLock<HashMap<(ImmutableKind, B256), Bytes>>,
        meta: RwLock<HashMap<B256, ContractMeta>>,
        fail_reads: AtomicBool,
    }

    impl MockBackend {
        fn put_subtree(&self, key: SubtreeKey, blob: &SubtreeBlob) {
            let zstd = blob.encode_zstd(1).unwrap();
            self.subtrees.write().insert(key, zstd);
        }

        fn put_immutable(&self, kind: ImmutableKind, hash: B256, body: Bytes) {
            self.immutables.write().insert((kind, hash), body);
        }

        fn put_meta(&self, owner: B256, meta: ContractMeta) {
            self.meta.write().insert(owner, meta);
        }
    }

    impl FinalizedBackend for MockBackend {
        fn get_subtree_zstd(&self, key: &SubtreeKey) -> Result<Option<Vec<u8>>, StoreError> {
            if self.fail_reads.load(Ordering::Relaxed) {
                return Err(StoreError::Backend("injected s3 timeout".into()));
            }
            Ok(self.subtrees.read().get(key).cloned())
        }

        fn get_immutable(&self, kind: ImmutableKind, hash: &B256) -> Result<Option<Bytes>, StoreError> {
            if self.fail_reads.load(Ordering::Relaxed) {
                return Err(StoreError::Backend("injected s3 timeout".into()));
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
        let nodes = hb
            .take_proof_nodes()
            .into_nodes_sorted()
            .into_iter()
            .map(|(p, n)| (p, n))
            .collect();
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
        // Start from finalized block F=10 with an initial trie.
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
        let state = BalState::new(
            backend,
            cfg,
            ReadView::new(10, f_hash, root_f, upper_f.clone(), HashMap::new()),
        );

        // Push 4 unfinalized blocks: F+1 (11), F+2 (12), F+3 (13), F+4 (14).
        // Each mutates leaf 0 so every block produces a distinct root & path nodes.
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

        // Flush F+4 (block 14) into finalized backend + upper updates.
        let (upper_f4, subtrees_f4) = split_account_nodes_into_upper_and_subtrees(&last_nodes);
        for (k, blob) in &subtrees_f4 {
            state.backend().put_subtree(*k, blob);
        }

        // Collect overwritten finalized bottom-subtree nodes from F.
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

        // Verify EVERY root from F (10), F+1 (11), F+2 (12), F+3 (13), and F+4 (14)
        // builds a valid, verifiable tile!
        let src = state.tile_source(None);
        for (idx, &root) in roots.iter().enumerate() {
            let tile = build(&src, Nibbles::default(), root, MAX_TILE)
                .unwrap_or_else(|e| panic!("root[{idx}] ({root:#x}) failed to build: {e:?}"));
            check(&root, &tile.encode(), MAX_TILE).unwrap();
        }

        // Now advance finality past expiry (14 + 8 = 22 -> finalize block 23) and
        // verify intermediate nodes from blocks 11..13 + overwritten F nodes are pruned!
        for b in 15u64..=23 {
            let layer = dummy_layer(b, parent, roots[4], HashMap::new());
            parent = layer.hash;
            state.push_unfinalized(layer).unwrap();
        }
        let adv2 = state.advance_finality(parent, Vec::new()).unwrap();
        assert_eq!(adv2.finalized_number, 23);
        assert!(adv2.pruned_nodes > 0);
        assert!(state.snapshot().retention.is_empty());

        // Intermediate roots F..F+3 are now expired (404/Missing), while F+4 remains servable.
        let src2 = state.tile_source(None);
        assert!(matches!(
            build(&src2, Nibbles::default(), roots[1], MAX_TILE),
            Err(ethlight_tile::BuildError::Missing(..))
        ));
        let live_tile = build(&src2, Nibbles::default(), roots[4], MAX_TILE).unwrap();
        check(&roots[4], &live_tile.encode(), MAX_TILE).unwrap();
    }

    #[test]
    fn unfinalized_reorg_drops_orphaned_layers_cleanly() {
        let mut leaves: Vec<(B256, Vec<u8>)> = (0u32..16)
            .map(|i| (keccak256(i.to_be_bytes()), vec![1; 40]))
            .collect();
        let (root0, nodes0) = build_trie(&leaves);
        let h0 = B256::repeat_byte(0x01);
        let state = BalState::new(
            MockBackend::default(),
            OriginConfig::default(),
            ReadView::new(0, h0, root0, nodes0.clone(), HashMap::new()),
        );

        // Push fork A: blocks 1 -> 2 -> 3.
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

        // Orphaned root3a is servable before reorg.
        assert!(build(&state.tile_source(None), Nibbles::default(), root3a, MAX_TILE).is_ok());

        // Reorg back to block 1 (drops blocks 2a and 3a).
        let dropped = state.reorg_to(h1).unwrap();
        assert_eq!(dropped, 2);
        let view = state.snapshot();
        assert_eq!(view.tip_number, 1);
        assert_eq!(view.tip_hash, h1);
        assert_eq!(view.unfinalized.len(), 1);

        // Orphaned fork A roots are no longer servable; block 1 still is.
        assert!(matches!(
            build(&state.tile_source(None), Nibbles::default(), root3a, MAX_TILE),
            Err(ethlight_tile::BuildError::Missing(..))
        ));
        assert!(build(&state.tile_source(None), Nibbles::default(), root1, MAX_TILE).is_ok());

        // Push fork B block 2b on top of h1.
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

        // Reorg all the way back to finalized_hash h0.
        assert_eq!(state.reorg_to(h0).unwrap(), 2);
        assert_eq!(state.snapshot().unfinalized.len(), 0);
        assert_eq!(state.snapshot().tip_hash, h0);

        // Unknown ancestor returns error without mutating state.
        assert_eq!(
            state.reorg_to(B256::repeat_byte(0xff)),
            Err(StateError::UnknownAncestor(B256::repeat_byte(0xff)))
        );
    }

    #[test]
    fn non_finality_spill_to_disk_preserves_reads_reorgs_and_finality() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = OriginConfig::default();
        cfg.state.unfinalized_spill_blocks = 3;
        cfg.state.retention_blocks = 16;

        let mut leaves: Vec<(B256, Vec<u8>)> = (0u32..16)
            .map(|i| (keccak256(i.to_be_bytes()), vec![10; 40]))
            .collect();
        let (root0, nodes0) = build_trie(&leaves);
        let h0 = B256::repeat_byte(0xaa);

        let state = BalState::new(
            MockBackend::default(),
            cfg,
            ReadView::new(0, h0, root0, nodes0, HashMap::new()),
        )
        .with_spill_dir(dir.path().to_path_buf());

        // Push 7 unfinalized blocks with spill threshold = 3 -> blocks 1..=4 spill to disk,
        // blocks 5..=7 stay in RAM.
        let mut parent = h0;
        let mut roots = vec![root0];
        let mut hashes = vec![h0];
        let mut bal_hashes = vec![B256::ZERO];
        let mut code_hashes = vec![];

        for b in 1u64..=7 {
            leaves[0].1 = vec![(20 + b) as u8; 40];
            let (root, nodes) = build_trie(&leaves);
            let mut layer = dummy_layer(
                b,
                parent,
                root,
                nodes.values().map(|n| (keccak256(n), n.clone())).collect(),
            );
            let code = Bytes::from(format!("bytecode-block-{b}").into_bytes());
            let ch = keccak256(&code);
            layer.bytecodes.insert(ch, code);
            code_hashes.push(ch);
            parent = layer.hash;
            hashes.push(layer.hash);
            bal_hashes.push(layer.bal_hash);
            roots.push(root);
            state.push_unfinalized(layer).unwrap();
        }

        let snap = state.snapshot();
        assert_eq!(snap.unfinalized.len(), 3, "RAM holds only newest 3 blocks");
        assert_eq!(snap.spilled_count(), 4, "4 older blocks spilled to WAL");
        assert!(snap.spilled.as_ref().unwrap().wal_path.exists());

        // Pin an old snapshot BEFORE finality advances to verify zero TOCTOU when WAL unlinks.
        let pinned_before_finality = state.snapshot();

        // Spilled blocks 1..=4 and RAM blocks 5..=7 are all 100% readable (tiles, headers, BALs, code).
        let src = state.tile_source(None);
        for (i, &root) in roots.iter().enumerate() {
            let t = build(&src, Nibbles::default(), root, MAX_TILE)
                .unwrap_or_else(|e| panic!("root {i} failed: {e:?}"));
            check(&root, &t.encode(), MAX_TILE).unwrap();
        }
        assert!(state.get_header(&hashes[2]).unwrap().is_some());
        assert!(state.get_bal(&bal_hashes[2]).unwrap().is_some());
        assert!(state.get_bytecode(&code_hashes[1]).unwrap().is_some());

        // Advance finality across all spilled blocks + block 5 (into RAM).
        leaves[0].1 = vec![25u8; 40];
        let (_, nodes5) = build_trie(&leaves);
        let mut upper_upd = UpperTrieUpdates::default();
        for (p, b) in nodes5 {
            upper_upd.account.push((p, Some(b)));
        }
        let adv = state
            .advance_finality_with_upper(hashes[5], Vec::new(), upper_upd)
            .unwrap();
        assert_eq!(adv.finalized_number, 5);
        assert_eq!(adv.finalized_layers, 5);
        assert_eq!(state.snapshot().spilled_count(), 0);
        assert_eq!(state.snapshot().unfinalized.len(), 2);

        // Old pinned snapshot STILL reads spilled block 2 cleanly even after WAL was unlinked!
        let old_src = state.tile_source_for_view(pinned_before_finality, None);
        let old_t = build(&old_src, Nibbles::default(), roots[2], MAX_TILE).unwrap();
        check(&roots[2], &old_t.encode(), MAX_TILE).unwrap();

        // New snapshot also serves intermediate spilled block 2 via `retention`!
        let new_src = state.tile_source(None);
        let retained_t = build(&new_src, Nibbles::default(), roots[2], MAX_TILE).unwrap();
        check(&roots[2], &retained_t.encode(), MAX_TILE).unwrap();
    }

    #[test]
    fn concurrent_finality_flush_and_tile_read_stress() {
        // Multi-threaded stress test: 1 writer continuously pushes blocks & advances
        // finality while 6 reader threads hammer tile builds for recent roots.
        // Zero false 404s, zero torn views!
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

        let state = Arc::new(BalState::new(
            backend,
            cfg,
            ReadView::new(0, h0, root0, upper0, HashMap::new()),
        ));

        // Shared history of all published roots (all within 256-block retention window).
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
                    // Snapshot view + root list so we only query roots already published
                    // at or before this view!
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

        // Writer pushes 60 blocks and advances finality every 4 blocks (15 finality flushes).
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
                let (new_upper, new_subtrees) = split_account_nodes_into_upper_and_subtrees(&new_nodes);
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
        let state = BalState::new(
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
        let root1 = layer.state_root;
        state.push_unfinalized(layer).unwrap();

        // Second block updates the same account reading directly from PinnedStateReader
        // (hitting block 1's unfinalized layer!).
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

        // Verify leaf lookup works through PinnedStateReader too.
        struct AcctReader<'a, B: FinalizedBackend>(&'a PinnedStateReader<'a, B>);
        impl<B: FinalizedBackend> TrieNodeReader for AcctReader<'_, B> {
            fn get_node(&self, path: &Nibbles, hash: &B256) -> Result<Option<Vec<u8>>, String> {
                self.0.get_account_node(path, hash)
            }
        }
        let leaf = get_leaf(&AcctReader(&reader2), root1, &Nibbles::unpack(keccak256(addr))).unwrap();
        assert!(leaf.is_some());

        // Also test storage subtree lookup with custom PackDepth::D2.
        let owner = keccak256(addr);
        let mut stor_nodes = HashMap::new();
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
        for (p, _, rlp) in &delta.written {
            stor_nodes.insert(*p, Bytes::from(rlp.clone()));
        }
        let blob = SubtreeBlob::new(
            delta.new_root,
            delta.written.iter().rev().map(|(_, _, r)| Bytes::from(r.clone())).collect(),
        );
        // Root node is the last entry pushed by `update_trie`, so reversing puts root first.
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
        let state = BalState::new(
            backend,
            OriginConfig::default(),
            ReadView::new(0, B256::ZERO, EMPTY_ROOT_HASH, HashMap::new(), HashMap::new()),
        );

        // Request a depth-6 account node -> misses RAM/retention/upper -> hits FinalizedBackend -> SourceError::Backend.
        let path = Nibbles::from_nibbles([1, 2, 3, 4, 5, 6]);
        let src = state.tile_source(None);
        let err = build(&src, path, B256::repeat_byte(0x99), MAX_TILE).unwrap_err();
        assert!(matches!(err, ethlight_tile::BuildError::Backend(msg) if msg.contains("s3 timeout")));

        // Backend immutable error also propagates as StoreError::Backend.
        let im_err = state.get_bytecode(&B256::repeat_byte(0x77)).unwrap_err();
        assert!(matches!(im_err, StoreError::Backend(_)));

        // Non-error backend returning None for missing immutable gives Ok(None).
        state.backend().fail_reads.store(false, Ordering::Relaxed);
        assert_eq!(state.get_bytecode(&B256::repeat_byte(0x77)).unwrap(), None);
        assert_eq!(state.get_bytecode(&KECCAK256_EMPTY).unwrap(), Some(Bytes::new()));

        // Immutable stored in backend is hash-checked before returning.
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
}
