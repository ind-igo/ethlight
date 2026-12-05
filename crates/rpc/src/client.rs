//! Verified head tracker, parallel `/v1/*` transport, and sans-I/O step runner
//! for `ethlight-rpc`.

use alloy_primitives::{fixed_bytes, Bytes, B256};
use ethlight_evm::{EvmError, FetchNeed, Step, VerifiedBlock, VerifiedStore};
use ethlight_head::{HeadState, Network};
use parking_lot::{Condvar, Mutex, RwLock};
use serde::{Deserialize, Serialize};
use std::io::Read as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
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

/// Coalesced head payloads pushed by an origin's `/head/events` SSE stream.
#[derive(Debug, Default, Clone)]
pub struct OriginSseBatch {
    pub connected: bool,
    pub finality: Option<Vec<u8>>,
    pub optimistic: Option<Vec<u8>>,
    pub latest: Option<Vec<u8>>,
}

impl OriginSseBatch {
    pub fn has_events(&self) -> bool {
        self.finality.is_some() || self.optimistic.is_some() || self.latest.is_some()
    }
}

#[derive(Debug, Default)]
struct OriginSseInbox {
    batch: OriginSseBatch,
    woken: bool,
}

/// Thread-safe latest-wins mailbox bridging `/head/events` SSE to `ethlight-rpc`.
#[derive(Debug, Default)]
pub struct OriginSseMailbox {
    inner: (Mutex<OriginSseInbox>, Condvar),
}

impl OriginSseMailbox {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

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

    pub fn push(&self, event_type: &str, data: Vec<u8>) -> bool {
        let mut g = self.inner.0.lock();
        match event_type {
            "finality" => g.batch.finality = Some(data),
            "optimistic" => g.batch.optimistic = Some(data),
            "latest" => g.batch.latest = Some(data),
            _ => return false,
        }
        g.woken = true;
        self.inner.1.notify_all();
        true
    }

    pub fn drain(&self) -> OriginSseBatch {
        let mut g = self.inner.0.lock();
        g.woken = false;
        OriginSseBatch {
            connected: g.batch.connected,
            finality: g.batch.finality.take(),
            optimistic: g.batch.optimistic.take(),
            latest: g.batch.latest.take(),
        }
    }

    pub fn wake(&self) {
        let mut g = self.inner.0.lock();
        g.woken = true;
        self.inner.1.notify_all();
    }

    pub fn wait_for_wake(&self, timeout: Duration, stop: &AtomicBool) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        while !stop.load(Ordering::Relaxed) {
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
                return true;
            }
        }
        false
    }
}

const MAX_SSE_LINE_BYTES: usize = 256 * 1024;
const MAX_SSE_EVENT_BYTES: usize = 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoundedSseLine {
    Eof,
    Complete,
    Oversized,
}

fn read_bounded_sse_line<R: std::io::BufRead + ?Sized>(
    reader: &mut R,
    line_buf: &mut Vec<u8>,
) -> std::io::Result<BoundedSseLine> {
    line_buf.clear();
    let mut oversized = false;
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            return Ok(BoundedSseLine::Eof);
        }
        let nl = buf.iter().position(|&b| b == b'\n');
        let chunk_len = nl.unwrap_or(buf.len());
        if !oversized {
            if line_buf.len().saturating_add(chunk_len) <= MAX_SSE_LINE_BYTES {
                line_buf.extend_from_slice(&buf[..chunk_len]);
            } else {
                line_buf.clear();
                oversized = true;
            }
        }
        if nl.is_some() {
            reader.consume(chunk_len + 1);
            if !oversized && line_buf.last() == Some(&b'\r') {
                line_buf.pop();
            }
            return Ok(if oversized {
                BoundedSseLine::Oversized
            } else {
                BoundedSseLine::Complete
            });
        }
        reader.consume(chunk_len);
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
    fn taint(&mut self) {
        self.tainted = true;
        self.data_buf.clear();
        self.has_data = false;
    }

    fn reset(&mut self) {
        self.event_type.clear();
        self.data_buf.clear();
        self.has_data = false;
        self.tainted = false;
    }

    fn feed_line(&mut self, raw_line: &[u8]) -> Option<(String, Vec<u8>)> {
        let line = raw_line.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(raw_line);
        if line.is_empty() {
            if self.has_data && !self.tainted {
                let ev = if self.event_type.is_empty() {
                    "message".to_owned()
                } else {
                    std::mem::take(&mut self.event_type)
                };
                let data = std::mem::take(&mut self.data_buf);
                self.reset();
                return Some((ev, data));
            }
            self.reset();
            return None;
        }
        if line[0] == b':' || self.tainted {
            return None;
        }
        let (field, val) = match line.iter().position(|&b| b == b':') {
            Some(c) => (&line[..c], line[c + 1..].strip_prefix(b" ").unwrap_or(&line[c + 1..])),
            None => (line, &b""[..]),
        };
        match field {
            b"event" => match std::str::from_utf8(val) {
                Ok(s) if val.len() <= 64 => {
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

/// Read the next complete `(event_type, data)` SSE frame with bounded per-line (256 KiB)
/// and per-event (1 MiB) memory caps.
pub fn read_sse_frame<R: std::io::BufRead + ?Sized>(
    reader: &mut R,
    line_buf: &mut Vec<u8>,
) -> std::io::Result<Option<(String, Vec<u8>)>> {
    let mut acc = SseFrameAcc::default();
    loop {
        match read_bounded_sse_line(reader, line_buf)? {
            BoundedSseLine::Eof => return Ok(None),
            BoundedSseLine::Oversized => acc.taint(),
            BoundedSseLine::Complete => {
                if let Some(frame) = acc.feed_line(line_buf) {
                    return Ok(Some(frame));
                }
            }
        }
    }
}

fn connect_origin_sse_once(
    agent: &ureq::Agent,
    sse_url: &str,
    stop: &AtomicBool,
    mailbox: &OriginSseMailbox,
    line_buf: &mut Vec<u8>,
) -> bool {
    let Ok(mut res) = agent
        .get(sse_url)
        .header("Accept", "text/event-stream")
        .header("Cache-Control", "no-store")
        .call()
    else {
        return false;
    };
    let status = res.status().as_u16();
    let is_sse = res
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .and_then(|ct| ct.split(';').next())
        .is_some_and(|m| m.trim().eq_ignore_ascii_case("text/event-stream"));
    if !(200..300).contains(&status) || !is_sse {
        return false;
    }

    mailbox.set_connected(true);
    let connected_at = std::time::Instant::now();
    let mut events = 0u64;
    let mut reader = std::io::BufReader::new(res.body_mut().as_reader());
    while !stop.load(Ordering::Relaxed) {
        let Ok(Some((ev, data))) = read_sse_frame(&mut reader, line_buf) else {
            break;
        };
        events += u64::from(mailbox.push(&ev, data));
    }
    mailbox.set_connected(false);
    events > 0 && connected_at.elapsed() >= Duration::from_secs(5)
}

/// Spawn a background listener on `{origin}/head/events` pushing `finality`,
/// `optimistic`, and `latest` JSON frames into `mailbox` (automatically falling
/// back cleanly if the origin is a static bucket without `/head/events`).
pub fn spawn_origin_sse_listener(
    origin_base_url: impl Into<String>,
    stop: Arc<AtomicBool>,
    mailbox: Arc<OriginSseMailbox>,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    let base = origin_base_url.into().trim_end_matches('/').to_string();
    std::thread::Builder::new()
        .name("ethlight-rpc-sse".into())
        .spawn(move || {
            if base.is_empty() {
                return;
            }
            let sse_url = format!("{base}/head/events");
            let agent: ureq::Agent = ureq::Agent::config_builder()
                .http_status_as_error(false)
                .timeout_connect(Some(Duration::from_secs(10)))
                .timeout_recv_response(Some(Duration::from_secs(15)))
                .timeout_per_read(Some(Duration::from_secs(45)))
                .build()
                .into();
            let mut failures = 0u32;
            let mut line_buf = Vec::with_capacity(4096);

            while !stop.load(Ordering::Relaxed) {
                let healthy =
                    connect_origin_sse_once(&agent, &sse_url, &stop, &mailbox, &mut line_buf);
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let backoff_ms = if healthy {
                    failures = 0;
                    250
                } else {
                    let ms = 1_000u64.saturating_mul(1u64 << failures.min(4)).min(16_000);
                    failures = failures.saturating_add(1);
                    ms
                };
                let until = std::time::Instant::now() + Duration::from_millis(backoff_ms);
                while !stop.load(Ordering::Relaxed) && std::time::Instant::now() < until {
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
            mailbox.set_connected(false);
        })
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
    last_latest: Mutex<Option<OriginLatestJson>>,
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
            last_latest: Mutex::new(None),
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

    /// Bootstrap (on first call) and synchronize finalized, safe, and `0`-slot latest heads via REST.
    pub fn sync_once(&self) -> Result<HeadSnapshot, String> {
        let fin = self.transport.get_bytes("/head/finality.json")?;
        let opt = self.transport.get_bytes("/head/optimistic.json")?;
        let lat = if self.cfg.strict_head {
            None
        } else {
            self.transport.get_bytes("/head/latest.json").ok().flatten()
        };
        self.apply_head_payloads(fin.as_deref(), opt.as_deref(), lat.as_deref())
    }

    /// Cryptographically verify and apply pushed or polled `finality.json`, `optimistic.json`,
    /// and/or `latest.json` payloads without redundant REST `/head/*` fetches.
    pub fn apply_head_payloads(
        &self,
        fin_bytes: Option<&[u8]>,
        opt_bytes: Option<&[u8]>,
        latest_bytes: Option<&[u8]>,
    ) -> Result<HeadSnapshot, String> {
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

        if let Some(fin_raw) = fin_bytes {
            let mut last_fin = self.last_fin_bytes.lock();
            if last_fin.as_slice() != fin_raw {
                match hs.apply_finality_update(fin_raw, now) {
                    Ok(_) => *last_fin = fin_raw.to_vec(),
                    Err(e) if e.contains("sync committee") => {
                        self.advance_periods(hs, now)?;
                        hs.apply_finality_update(fin_raw, now)?;
                        *last_fin = fin_raw.to_vec();
                    }
                    Err(e) if e.contains("regresses") => {}
                    Err(e) => return Err(e),
                }
            }
        }

        if let Some(opt_raw) = opt_bytes {
            let mut last_opt = self.last_opt_bytes.lock();
            if last_opt.as_slice() != opt_raw {
                match hs.apply_optimistic_update(opt_raw, now) {
                    Ok(_) => *last_opt = opt_raw.to_vec(),
                    Err(e) if e.contains("sync committee") => {
                        self.advance_periods(hs, now)?;
                        hs.apply_optimistic_update(opt_raw, now)?;
                        *last_opt = opt_raw.to_vec();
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
            let incoming = latest_bytes
                .and_then(|raw| serde_json::from_slice::<OriginLatestJson>(raw).ok());
            self.select_verified_latest_tip(
                incoming,
                safe_hash,
                safe_hdr.header.number,
                safe_hdr.header.timestamp,
                now,
            )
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

    /// Select the highest verified `0`-slot latest tip chaining directly onto `safe_hash`,
    /// ensuring a CDN-cached `/head/latest.json` cannot regress an SSE-advanced tip while
    /// still following reorgs immediately if the cached tip no longer links to `safe_hash`.
    pub(crate) fn select_verified_latest_tip(
        &self,
        incoming: Option<OriginLatestJson>,
        safe_hash: B256,
        safe_number: u64,
        safe_timestamp: u64,
        now: Option<u64>,
    ) -> (B256, u64) {
        let prev = self.last_latest.lock().clone();
        let candidates: Vec<OriginLatestJson> = match (incoming, prev) {
            (Some(inc), Some(p)) if inc.number < p.number => vec![p, inc],
            (Some(inc), Some(p)) => vec![inc, p],
            (Some(c), None) | (None, Some(c)) => vec![c],
            (None, None) => Vec::new(),
        };
        for cand in candidates {
            if let Some(tip) = self.try_chain_latest_to_safe(
                &cand,
                safe_hash,
                safe_number,
                safe_timestamp,
                now,
            ) {
                *self.last_latest.lock() = Some(cand);
                return tip;
            }
        }
        *self.last_latest.lock() = None;
        (safe_hash, safe_number)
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

    /// Verify a parent-hash chain of `<= MAX_TIP_EXTENSION` execution headers
    /// connecting `latest.hash` directly back to `safe_hash`.
    fn try_chain_latest_to_safe(
        &self,
        latest: &OriginLatestJson,
        safe_hash: B256,
        safe_number: u64,
        safe_timestamp: u64,
        now: Option<u64>,
    ) -> Option<(B256, u64)> {
        if latest.hash == safe_hash {
            return Some((safe_hash, safe_number));
        }
        if latest.number <= safe_number || latest.number - safe_number > MAX_TIP_EXTENSION as u64 {
            return None;
        }

        let mut chain = Vec::with_capacity(MAX_TIP_EXTENSION);
        let mut cur_hash = latest.hash;
        for _ in 0..MAX_TIP_EXTENSION {
            if cur_hash == safe_hash {
                break;
            }
            let blk = self.ensure_header(cur_hash).ok()?;
            cur_hash = blk.header.parent_hash;
            chain.push(blk);
        }
        if cur_hash != safe_hash || chain.is_empty() {
            return None;
        }

        let mut prev_num = safe_number;
        let mut prev_ts = safe_timestamp;
        for blk in chain.iter().rev() {
            if blk.header.number != prev_num + 1
                || blk.header.timestamp <= prev_ts
                || blk.header.gas_used > blk.header.gas_limit
            {
                return None;
            }
            if now.is_some_and(|now_s| blk.header.timestamp > now_s.saturating_add(24)) {
                return None;
            }
            prev_num = blk.header.number;
            prev_ts = blk.header.timestamp;
        }
        let tip = &chain[0];
        Some((tip.hash, tip.header.number))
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
