//! Verified head tracker, parallel `/v1/*` transport, and sans-I/O step runner
//! for `ethlight-rpc`.

use alloy_primitives::{fixed_bytes, Bytes, B256};
use ethlight_evm::{EvmError, FetchNeed, Step, VerifiedBlock, VerifiedStore};
use ethlight_head::{HeadState, Network};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use std::io::Read as _;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Default pinned Sepolia beacon block root (refreshed 2026-12-02; same checkpoint as `edge/page/live.ts`).
pub const DEFAULT_SEPOLIA_CHECKPOINT: B256 =
    fixed_bytes!("0ec497f6573ff9c4b6119f242a16dbb0a2e5e06d70a1d76009afd8231148d263");

/// Maximum unconfirmed `0`-slot headers allowed ahead of the sync-committee-signed head.
pub const MAX_TIP_EXTENSION: usize = 8;

/// Maximum concurrent `/v1/*` HTTP GETs per sans-I/O round.
pub const MAX_PARALLEL_FETCHES: usize = 16;

/// Maximum sans-I/O rounds per RPC request before aborting.
pub const MAX_STEP_ROUNDS: usize = 256;

/// Maximum wall-clock age (seconds) of the sync-committee signature before reporting syncing / stale.
pub const MAX_HEAD_STALENESS_SECS: u64 = 1_800;

pub fn chain_id_for_network(network: Network) -> u64 {
    match network {
        Network::Mainnet => 1,
        Network::Sepolia => 11_155_111,
        Network::Hoodi => 560_048,
    }
}

/// JSON payload returned by `/head/latest.json` on an `ethlight` origin.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OriginLatestJson {
    pub slot: u64,
    pub number: u64,
    pub hash: B256,
    pub parent_hash: B256,
    pub state_root: B256,
    pub timestamp: u64,
    pub committee_slot: u64,
    pub committee_hash: B256,
}

/// Verified block tags currently tracked by [`VerifiedRpcEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadSnapshot {
    pub latest_hash: B256,
    pub latest_number: u64,
    pub safe_hash: B256,
    pub safe_number: u64,
    pub finalized_hash: B256,
    pub finalized_number: u64,
    pub participants: u64,
    pub signed_at: u64,
}

/// Transport abstraction over an untrusted `ethlight` HTTP/CDN origin (and optional tx broadcast RPC).
pub trait OriginTransport: Send + Sync {
    /// Fetch raw bytes at `path` (e.g. `/v1/a/-/...` or `/head/optimistic.json`).
    /// Returns `Ok(None)` on HTTP `404`.
    fn get_bytes(&self, path: &str) -> Result<Option<Vec<u8>>, String>;

    /// Forward a raw JSON-RPC POST body to an upstream broadcast endpoint (`--send-rpc`).
    fn post_json(&self, url: &str, body: &[u8]) -> Result<Vec<u8>, String>;
}

/// Production `ureq` HTTP transport with connection pooling.
pub struct HttpOriginTransport {
    base_url: String,
    agent: ureq::Agent,
}

impl HttpOriginTransport {
    pub fn new(base_url: impl Into<String>) -> Self {
        let base_url = base_url.into().trim_end_matches('/').to_string();
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(15)))
            .build()
            .into();
        Self { base_url, agent }
    }
}

impl OriginTransport for HttpOriginTransport {
    fn get_bytes(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        let url = format!("{}{}", self.base_url, path);
        let mut resp = self
            .agent
            .get(&url)
            .call()
            .map_err(|e| format!("GET {url}: {e}"))?;
        let status = resp.status().as_u16();
        if status == 404 {
            return Ok(None);
        }
        if status != 200 {
            return Err(format!("GET {url}: HTTP {status}"));
        }
        let mut buf = Vec::new();
        resp.body_mut()
            .as_reader()
            .take(16 * 1024 * 1024)
            .read_to_end(&mut buf)
            .map_err(|e| format!("read {url}: {e}"))?;
        Ok(Some(buf))
    }

    fn post_json(&self, url: &str, body: &[u8]) -> Result<Vec<u8>, String> {
        let mut resp = self
            .agent
            .post(url)
            .header("Content-Type", "application/json")
            .send(body)
            .map_err(|e| format!("POST {url}: {e}"))?;
        let status = resp.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(format!("POST {url}: HTTP {status}"));
        }
        let mut out = Vec::new();
        resp.body_mut()
            .as_reader()
            .take(4 * 1024 * 1024)
            .read_to_end(&mut out)
            .map_err(|e| format!("read POST {url}: {e}"))?;
        Ok(out)
    }
}

/// Configuration for [`VerifiedRpcEngine`].
#[derive(Debug, Clone)]
pub struct RpcEngineConfig {
    pub network: Network,
    pub chain_id: u64,
    /// Trusted beacon block root checkpoint (`None` only in unit tests that pre-seed `HeadSnapshot`).
    pub checkpoint: Option<B256>,
    /// When `true`, `"latest"` resolves to the sync-committee-signed `"safe"` block instead of `latest.json`.
    pub strict_head: bool,
    /// Enforce wall-clock weak-subjectivity and future-slot bounds (`true` in production).
    pub enforce_wall_clock: bool,
    /// Optional upstream JSON-RPC URL to forward `eth_sendRawTransaction`.
    pub send_rpc: Option<String>,
}

impl RpcEngineConfig {
    pub fn for_network(network: Network, checkpoint: Option<B256>) -> Self {
        let checkpoint = checkpoint.or(match network {
            Network::Sepolia => Some(DEFAULT_SEPOLIA_CHECKPOINT),
            _ => None,
        });
        Self {
            network,
            chain_id: chain_id_for_network(network),
            checkpoint,
            strict_head: false,
            enforce_wall_clock: true,
            send_rpc: None,
        }
    }
}

/// Errors produced while resolving heads, fetching tiles, or running EVM simulations.
#[derive(Debug)]
pub enum ClientError {
    NotSynced,
    UnknownBlock,
    InvalidParams(String),
    ExecutionReverted { message: String, data: Bytes },
    ExecutionHalted(String),
    Transport(String),
    Verification(String),
}

impl From<EvmError> for ClientError {
    fn from(e: EvmError) -> Self {
        match e {
            EvmError::InvalidParams(m) => Self::InvalidParams(m),
            EvmError::ExecutionReverted { message, data } => {
                Self::ExecutionReverted { message, data }
            }
            EvmError::ExecutionHalted { reason, .. } => {
                Self::ExecutionHalted(format!("execution halted: {reason}"))
            }
            EvmError::BlockOutOfRange { .. } => Self::UnknownBlock,
            other => Self::Verification(other.to_string()),
        }
    }
}

/// Thread-safe verified light-client engine backing `ethlight-rpc`.
pub struct VerifiedRpcEngine<T: OriginTransport> {
    pub cfg: RpcEngineConfig,
    pub transport: T,
    pub store: RwLock<VerifiedStore>,
    heads: RwLock<Option<HeadSnapshot>>,
    tracker: Mutex<Option<HeadState>>,
    last_opt_bytes: Mutex<Vec<u8>>,
    last_fin_bytes: Mutex<Vec<u8>>,
}

impl<T: OriginTransport> VerifiedRpcEngine<T> {
    pub fn new(cfg: RpcEngineConfig, transport: T) -> Self {
        Self {
            cfg,
            transport,
            store: RwLock::new(VerifiedStore::new()),
            heads: RwLock::new(None),
            tracker: Mutex::new(None),
            last_opt_bytes: Mutex::new(Vec::new()),
            last_fin_bytes: Mutex::new(Vec::new()),
        }
    }

    /// Seed an already-verified [`HeadSnapshot`] directly (for deterministic offline unit tests).
    #[cfg(test)]
    pub fn set_verified_heads(&self, snap: HeadSnapshot) {
        *self.heads.write() = Some(snap);
    }

    pub fn head_snapshot(&self) -> Result<HeadSnapshot, ClientError> {
        let snap = self.heads.read().clone().ok_or(ClientError::NotSynced)?;
        if self.is_head_stale(&snap) {
            return Err(ClientError::NotSynced);
        }
        Ok(snap)
    }

    pub fn raw_head_snapshot(&self) -> Option<HeadSnapshot> {
        self.heads.read().clone()
    }

    pub fn is_head_stale(&self, snap: &HeadSnapshot) -> bool {
        let Some(now_s) = self.now_unix() else {
            return false;
        };
        snap.signed_at > 0 && now_s.saturating_sub(snap.signed_at) > MAX_HEAD_STALENESS_SECS
    }

    fn now_unix(&self) -> Option<u64> {
        if !self.cfg.enforce_wall_clock {
            return None;
        }
        Some(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        )
    }

    /// Bootstrap (on first call) and synchronize finalized, safe, and `0`-slot latest heads.
    pub fn sync_once(&self) -> Result<HeadSnapshot, String> {
        let now = self.now_unix();
        let mut tracker_guard = self.tracker.lock();

        if tracker_guard.is_none() {
            let cp = self
                .cfg
                .checkpoint
                .ok_or_else(|| "no trusted --checkpoint configured for this network".to_string())?;
            let boot_path = format!("/head/bootstrap/{cp:x}");
            let boot_bytes = self
                .transport
                .get_bytes(&boot_path)?
                .ok_or_else(|| format!("{boot_path} returned 404"))?;
            let mut hs = HeadState::from_bootstrap(self.cfg.network, cp, &boot_bytes, now)?;
            self.advance_periods(&mut hs, now)?;
            *tracker_guard = Some(hs);
        }

        let hs = tracker_guard.as_mut().unwrap();
        // Check if wall-clock crossed into a new sync-committee period.
        if let Some(now_s) = now {
            if let Ok(cur_slot) = self.cfg.network.slot_at(now_s) {
                let cur_period = cur_slot / 8_192;
                if cur_period >= hs.max_verifiable_period() {
                    self.advance_periods(hs, now)?;
                }
            }
        }

        if let Some(fin_bytes) = self.transport.get_bytes("/head/finality.json")? {
            let mut last_fin = self.last_fin_bytes.lock();
            if *last_fin != fin_bytes {
                match hs.apply_finality_update(&fin_bytes, now) {
                    Ok(_) => *last_fin = fin_bytes,
                    Err(e) if e.contains("sync committee") => {
                        self.advance_periods(hs, now)?;
                        hs.apply_finality_update(&fin_bytes, now)?;
                        *last_fin = fin_bytes;
                    }
                    Err(e) if e.contains("regresses") => {}
                    Err(e) => return Err(e),
                }
            }
        }

        if let Some(opt_bytes) = self.transport.get_bytes("/head/optimistic.json")? {
            let mut last_opt = self.last_opt_bytes.lock();
            if *last_opt != opt_bytes {
                match hs.apply_optimistic_update(&opt_bytes, now) {
                    Ok(_) => *last_opt = opt_bytes,
                    Err(e) if e.contains("sync committee") => {
                        self.advance_periods(hs, now)?;
                        hs.apply_optimistic_update(&opt_bytes, now)?;
                        *last_opt = opt_bytes;
                    }
                    Err(e) if e.contains("regresses") => {}
                    Err(e) => return Err(e),
                }
            }
        }

        let safe_hash = hs.selected.el_hash;
        let finalized_hash = hs.finalized.el_hash;
        let participants = hs.participants;
        let signed_at = hs.signed_at;
        drop(tracker_guard);

        let safe_hdr = self.ensure_header(safe_hash).map_err(|e| format!("{e:?}"))?;
        let fin_hdr = self
            .ensure_header(finalized_hash)
            .map_err(|e| format!("{e:?}"))?;

        let (latest_hash, latest_number) = if self.cfg.strict_head {
            (safe_hash, safe_hdr.header.number)
        } else {
            self.resolve_verified_latest_tip(
                safe_hash,
                safe_hdr.header.number,
                safe_hdr.header.timestamp,
                now,
            )
            .unwrap_or((safe_hash, safe_hdr.header.number))
        };

        let snap = HeadSnapshot {
            latest_hash,
            latest_number,
            safe_hash,
            safe_number: safe_hdr.header.number,
            finalized_hash,
            finalized_number: fin_hdr.header.number,
            participants,
            signed_at,
        };
        *self.heads.write() = Some(snap);
        Ok(snap)
    }

    fn advance_periods(&self, hs: &mut HeadState, now: Option<u64>) -> Result<(), String> {
        let cur_period = match now {
            Some(now_s) => self.cfg.network.slot_at(now_s)? / 8_192,
            None => hs.current_period(),
        };
        let start = hs.max_verifiable_period();
        if cur_period < hs.current_period() || cur_period - hs.current_period() > 64 {
            return Err(format!(
                "checkpoint period {} too far from current {cur_period}",
                hs.current_period()
            ));
        }
        if start <= cur_period {
            let mut parts = Vec::new();
            for p in start..cur_period {
                let path = format!("/head/updates/{p}");
                let bytes = self
                    .transport
                    .get_bytes(&path)?
                    .ok_or_else(|| format!("missing sync-committee update at {path}"))?;
                parts.push(
                    String::from_utf8(bytes).map_err(|e| format!("utf8 {path}: {e}"))?,
                );
            }
            if !parts.is_empty() {
                let arr_json = format!("[{}]", parts.join(","));
                hs.apply_period_updates_json(arr_json.as_bytes(), cur_period, now)?;
            }
        }
        // Opportunistically install `next_sync_committee` for `cur_period` if already published.
        if hs.max_verifiable_period() <= cur_period {
            let cur_path = format!("/head/updates/{cur_period}");
            if let Some(bytes) = self.transport.get_bytes(&cur_path)? {
                let v: serde_json::Value =
                    serde_json::from_slice(&bytes).map_err(|e| format!("parse {cur_path}: {e}"))?;
                let attested_slot = v
                    .pointer("/data/attested_header/beacon/slot")
                    .and_then(|s| s.as_str())
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                if attested_slot / 8_192 == cur_period {
                    hs.apply_period_update(v, now)?;
                }
            }
        }
        Ok(())
    }

    /// Fetch `/head/latest.json` and verify a parent-hash chain of `<= MAX_TIP_EXTENSION`
    /// execution headers connecting `latest.hash` directly back to `safe_hash`.
    fn resolve_verified_latest_tip(
        &self,
        safe_hash: B256,
        safe_number: u64,
        safe_timestamp: u64,
        now: Option<u64>,
    ) -> Result<(B256, u64), String> {
        let Some(raw) = self.transport.get_bytes("/head/latest.json")? else {
            return Ok((safe_hash, safe_number));
        };
        let latest: OriginLatestJson =
            serde_json::from_slice(&raw).map_err(|e| format!("latest.json: {e}"))?;
        if latest.hash == safe_hash || latest.number <= safe_number {
            return Ok((safe_hash, safe_number));
        }
        if latest.number - safe_number > MAX_TIP_EXTENSION as u64 {
            return Ok((safe_hash, safe_number));
        }

        // Walk parent_hash links from `latest.hash` down to `safe_hash`, verifying each header hash.
        let mut chain = Vec::with_capacity(MAX_TIP_EXTENSION);
        let mut cur_hash = latest.hash;
        for _ in 0..MAX_TIP_EXTENSION {
            if cur_hash == safe_hash {
                break;
            }
            let blk = self.ensure_header(cur_hash).map_err(|e| format!("{e:?}"))?;
            cur_hash = blk.header.parent_hash;
            chain.push(blk);
        }
        if cur_hash != safe_hash {
            // Transient skew (e.g. optimistic.json advanced or reorged): stay on `safe_hash`.
            return Ok((safe_hash, safe_number));
        }

        // Verify consecutive block numbers, gas_used <= gas_limit, strictly increasing timestamps,
        // and future wall-clock bound directly on the hash-verified RLP headers!
        let mut prev_num = safe_number;
        let mut prev_ts = safe_timestamp;
        for blk in chain.iter().rev() {
            if blk.header.number != prev_num + 1 {
                return Err("non-consecutive block number on latest tip chain".into());
            }
            if blk.header.timestamp <= prev_ts {
                return Err("non-increasing header timestamp on latest tip chain".into());
            }
            if blk.header.gas_used > blk.header.gas_limit {
                return Err("header gas_used exceeds gas_limit on latest tip chain".into());
            }
            if let Some(now_s) = now {
                if blk.header.timestamp > now_s.saturating_add(24) {
                    return Err("latest header timestamp is in the future".into());
                }
            }
            prev_num = blk.header.number;
            prev_ts = blk.header.timestamp;
        }
        let tip = &chain[0];
        Ok((tip.hash, tip.header.number))
    }

    /// Ensure `block_hash`'s header is verified and cached in `self.store`, returning it directly.
    pub fn ensure_header(&self, block_hash: B256) -> Result<VerifiedBlock, ClientError> {
        if let Some(h) = self.store.read().get_header(&block_hash) {
            return Ok(h.clone());
        }
        let path = format!("/v1/h/{block_hash:x}");
        let raw = self
            .transport
            .get_bytes(&path)
            .map_err(ClientError::Transport)?
            .ok_or(ClientError::UnknownBlock)?;
        let blk = self.store.write().ingest_header(block_hash, &raw)?.clone();
        Ok(blk)
    }

    /// Drive any sans-I/O `Step<R>` closure to completion, fetching missing `/v1/*` resources
    /// in parallel and cryptographically verifying every byte before inserting into `self.store`.
    pub fn drive_step<R>(
        &self,
        f: impl Fn(&VerifiedStore) -> Result<Step<R>, EvmError>,
    ) -> Result<R, ClientError> {
        for _ in 0..MAX_STEP_ROUNDS {
            let needs = {
                let guard = self.store.read();
                match f(&guard)? {
                    Step::Ready(val) => return Ok(val),
                    Step::Need(needs) => needs,
                }
            };
            if needs.is_empty() {
                return Err(ClientError::Verification(
                    "sans-I/O step requested empty needs".into(),
                ));
            }
            self.fulfill_needs(&needs)?;
        }
        Err(ClientError::Transport(format!(
            "exceeded {MAX_STEP_ROUNDS} tile/bytecode fetch rounds"
        )))
    }

    fn fulfill_needs(&self, needs: &[FetchNeed]) -> Result<(), ClientError> {
        let mut fetched: Vec<(&FetchNeed, Vec<u8>)> = Vec::with_capacity(needs.len());

        for chunk in needs.chunks(MAX_PARALLEL_FETCHES) {
            if chunk.len() == 1 {
                let need = &chunk[0];
                let path = need.v1_path();
                let bytes = self
                    .transport
                    .get_bytes(&path)
                    .map_err(ClientError::Transport)?
                    .ok_or_else(|| match need {
                        FetchNeed::Header { .. } => ClientError::UnknownBlock,
                        _ => ClientError::Transport(format!("origin missing {path} (HTTP 404)")),
                    })?;
                fetched.push((need, bytes));
            } else {
                let results: Vec<Result<(&FetchNeed, Vec<u8>), ClientError>> =
                    std::thread::scope(|s| {
                        let handles: Vec<_> = chunk
                            .iter()
                            .map(|need| {
                                s.spawn(move || {
                                    let path = need.v1_path();
                                    let bytes = self
                                        .transport
                                        .get_bytes(&path)
                                        .map_err(ClientError::Transport)?
                                        .ok_or_else(|| match need {
                                            FetchNeed::Header { .. } => ClientError::UnknownBlock,
                                            _ => ClientError::Transport(format!(
                                                "origin missing {path} (HTTP 404)"
                                            )),
                                        })?;
                                    Ok((need, bytes))
                                })
                            })
                            .collect();
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                for r in results {
                    fetched.push(r?);
                }
            }
        }

        let mut store = self.store.write();
        for (need, raw) in fetched {
            match need {
                FetchNeed::AccountTile { hash, .. } | FetchNeed::StorageTile { hash, .. } => {
                    store.ingest_tile(*hash, &raw)?;
                }
                FetchNeed::Bytecode { code_hash } => {
                    store.ingest_code(*code_hash, Bytes::from(raw))?;
                }
                FetchNeed::Header { block_hash } => {
                    store.ingest_header(*block_hash, &raw)?;
                }
            }
        }
        Ok(())
    }
}
