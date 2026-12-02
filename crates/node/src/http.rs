//! HTTP tile, head, BAL, and health server (`docs/origin-spec.md` §8).
//!
//! Pure request router [`handle_request`] plus multi-threaded `tiny_http`
//! server [`spawn_http`] / [`spawn_http_with_config`] with panic isolation (`catch_unwind`).

use crate::state::NodeState;
use crate::store::{FinalizedBackend, StoreError};
use alloy_primitives::B256;
use alloy_trie::Nibbles;
use ethlight_tile::{build, BuildError, MAX_TILE};
use std::io;
use std::net::SocketAddr;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

pub const CACHE_IMMUTABLE: &str = "public, max-age=31536000, immutable";
pub const CACHE_UPDATES_HEAD: &str = "public, max-age=60, stale-while-revalidate=300";
pub const CACHE_FINALITY: &str = "public, max-age=12, stale-while-revalidate=60";
pub const CACHE_OPTIMISTIC: &str = "public, max-age=4, stale-while-revalidate=12";
pub const CACHE_LATEST: &str = "public, max-age=2, stale-while-revalidate=6";
pub const CACHE_APP_ASSET: &str = "public, max-age=60, stale-while-revalidate=300";
pub const CACHE_NEGATIVE: &str = "public, max-age=60";
pub const CACHE_NO_STORE: &str = "no-store";

pub const CONTENT_TYPE_OCTET_STREAM: &str = "application/octet-stream";
pub const CONTENT_TYPE_JSON: &str = "application/json";
pub const CONTENT_TYPE_HTML: &str = "text/html; charset=utf-8";
pub const CONTENT_TYPE_JS: &str = "text/javascript; charset=utf-8";
pub const CONTENT_TYPE_WASM: &str = "application/wasm";

pub const CORS_ALLOW_ORIGIN: &str = "*";
pub const CORS_EXPOSE_HEADERS: &str = "Cache-Control, CF-Cache-Status";

const SEPOLIA_INDEX_HTML: &[u8] = include_bytes!("../../../edge/sepolia/index.html");
const SEPOLIA_APP_JS: &[u8] = include_bytes!("../../../edge/sepolia/app.js");
const SEPOLIA_EVM_WASM: &[u8] = include_bytes!("../../../edge/sepolia/evm.wasm");

/// Pure HTTP response returned by [`handle_request`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Response {
    pub status: u16,
    pub headers: Vec<(&'static str, &'static str)>,
    pub body: Vec<u8>,
}

impl Response {
    /// Content-addressed immutable binary response (`200`).
    pub fn ok_immutable(body: Vec<u8>) -> Self {
        Self {
            status: 200,
            headers: vec![
                ("Cache-Control", CACHE_IMMUTABLE),
                ("Content-Type", CONTENT_TYPE_OCTET_STREAM),
                ("Access-Control-Allow-Origin", CORS_ALLOW_ORIGIN),
                ("Access-Control-Expose-Headers", CORS_EXPOSE_HEADERS),
            ],
            body,
        }
    }

    /// JSON response (`200`) with explicit `Cache-Control`.
    pub fn ok_json(body: Vec<u8>, cache_control: &'static str) -> Self {
        Self {
            status: 200,
            headers: vec![
                ("Cache-Control", cache_control),
                ("Content-Type", CONTENT_TYPE_JSON),
                ("Access-Control-Allow-Origin", CORS_ALLOW_ORIGIN),
                ("Access-Control-Expose-Headers", CORS_EXPOSE_HEADERS),
            ],
            body,
        }
    }

    /// HTML response (`200`) with explicit `Cache-Control`.
    pub fn ok_html(body: Vec<u8>, cache_control: &'static str) -> Self {
        Self {
            status: 200,
            headers: vec![
                ("Cache-Control", cache_control),
                ("Content-Type", CONTENT_TYPE_HTML),
                ("Access-Control-Allow-Origin", CORS_ALLOW_ORIGIN),
                ("Access-Control-Expose-Headers", CORS_EXPOSE_HEADERS),
            ],
            body,
        }
    }

    /// JavaScript response (`200`) with explicit `Cache-Control`.
    pub fn ok_js(body: Vec<u8>, cache_control: &'static str) -> Self {
        Self {
            status: 200,
            headers: vec![
                ("Cache-Control", cache_control),
                ("Content-Type", CONTENT_TYPE_JS),
                ("Access-Control-Allow-Origin", CORS_ALLOW_ORIGIN),
                ("Access-Control-Expose-Headers", CORS_EXPOSE_HEADERS),
            ],
            body,
        }
    }

    /// WebAssembly binary response (`200`) with explicit `Cache-Control`.
    pub fn ok_wasm(body: Vec<u8>, cache_control: &'static str) -> Self {
        Self {
            status: 200,
            headers: vec![
                ("Cache-Control", cache_control),
                ("Content-Type", CONTENT_TYPE_WASM),
                ("Access-Control-Allow-Origin", CORS_ALLOW_ORIGIN),
                ("Access-Control-Expose-Headers", CORS_EXPOSE_HEADERS),
            ],
            body,
        }
    }

    /// Non-cacheable error response (`Cache-Control: no-store`).
    pub fn error(status: u16) -> Self {
        Self::error_with_cache(status, CACHE_NO_STORE)
    }

    /// Error response with explicit `Cache-Control` (e.g. short negative caching on 404s).
    pub fn error_with_cache(status: u16, cache_control: &'static str) -> Self {
        Self {
            status,
            headers: vec![
                ("Cache-Control", cache_control),
                ("Access-Control-Allow-Origin", CORS_ALLOW_ORIGIN),
                ("Access-Control-Expose-Headers", CORS_EXPOSE_HEADERS),
            ],
            body: Vec::new(),
        }
    }

    /// Lookup a header value (case-insensitive) for convenience in tests/middleware.
    pub fn header(&self, name: &str) -> Option<&'static str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| *v)
    }
}

/// Route and handle a single `GET` request against [`NodeState`] (`docs/origin-spec.md` §8).
///
/// - `GET /v1/a/<prefix>/<hash>` and `GET /v1/s/<owner>/<prefix>/<hash>`:
///   `?block=` is accepted & ignored; returns `200 immutable`, `404 no-store` on
///   [`BuildError::Missing`], `503 no-store` on [`BuildError::Backend`], and
///   `400 no-store` on malformed hex/prefix.
/// - `GET /v1/c/<code_hash>`, `/v1/h/<block_hash>`, `/v1/bal/<bal_hash>`:
///   hash-checked immutable blobs (`200 immutable` / `404` / `503` / `400`).
/// - `GET /head/bootstrap/<cp>`, `/head/updates`, `/head/finality`, `/head/optimistic`:
///   beacon light-client JSON with spec `Cache-Control` headers.
/// - `GET /healthz`: JSON [`crate::state::HealthStatus`] with `no-store`.
pub fn handle_request<B: FinalizedBackend>(
    state: &NodeState<B>,
    path: &str,
    query: &str,
) -> Response {
    if path == "/" {
        return handle_index();
    }
    if path == "/app.js" {
        return Response::ok_js(SEPOLIA_APP_JS.to_vec(), CACHE_APP_ASSET);
    }
    if path == "/evm.wasm" {
        return Response::ok_wasm(SEPOLIA_EVM_WASM.to_vec(), CACHE_APP_ASSET);
    }
    if let Some(rest) = path.strip_prefix("/v1/") {
        return handle_v1(state, rest);
    }
    if let Some(rest) = path.strip_prefix("/head/") {
        return handle_head(state, rest, query);
    }
    if path == "/healthz" {
        return handle_healthz(state);
    }
    Response::error(404)
}

fn handle_v1<B: FinalizedBackend>(state: &NodeState<B>, rest: &str) -> Response {
    let parts: Vec<&str> = rest.split('/').collect();
    match parts.as_slice() {
        ["a", prefix, h] => serve_tile(state, None, prefix, h),
        ["s", owner, prefix, h] => match parse_hash(owner) {
            Ok(owner_hash) => serve_tile(state, Some(owner_hash), prefix, h),
            Err(status) => Response::error(status),
        },
        ["c", h] => serve_immutable(h, |hash| state.get_bytecode(&hash)),
        ["h", h] => serve_immutable(h, |hash| state.get_header(&hash)),
        ["bal", h] => serve_immutable(h, |hash| state.get_bal(&hash)),
        _ => Response::error(400),
    }
}

fn serve_tile<B: FinalizedBackend>(
    state: &NodeState<B>,
    owner: Option<B256>,
    prefix: &str,
    h: &str,
) -> Response {
    let (at, root) = match (parse_nibbles(prefix), parse_hash(h)) {
        (Ok(at), Ok(root)) => (at, root),
        _ => return Response::error(400),
    };
    let src = state.tile_source(owner);
    match build(&src, at, root, MAX_TILE) {
        Ok(tile) => Response::ok_immutable(tile.encode()),
        Err(BuildError::Missing(..)) => Response::error(404),
        Err(BuildError::Backend(_)) => Response::error(503),
        Err(BuildError::Decode(_)) => Response::error(500),
    }
}

fn serve_immutable(
    h: &str,
    fetch: impl FnOnce(B256) -> Result<Option<alloy_primitives::Bytes>, StoreError>,
) -> Response {
    let hash = match parse_hash(h) {
        Ok(hash) => hash,
        Err(status) => return Response::error(status),
    };
    match fetch(hash) {
        Ok(Some(bytes)) => Response::ok_immutable(bytes.to_vec()),
        Ok(None) | Err(StoreError::NotFound(_)) => Response::error(404),
        Err(StoreError::Backend(_)) | Err(StoreError::PreconditionFailed(_)) => Response::error(503),
    }
}

fn handle_head<B: FinalizedBackend>(state: &NodeState<B>, rest: &str, query: &str) -> Response {
    use crate::state::BootstrapResolve;
    let parts: Vec<&str> = rest.split('/').collect();
    match parts.as_slice() {
        ["bootstrap.json"] => {
            if let Some(cp_param) = extract_query_param(query, "checkpoint") {
                let cp_hash = match parse_query_hash(cp_param) {
                    Ok(h) => h,
                    Err(status) => return Response::error(status),
                };
                match state.get_or_resolve_bootstrap(cp_hash) {
                    BootstrapResolve::Found(b) => Response::ok_json(b.to_vec(), CACHE_IMMUTABLE),
                    BootstrapResolve::NotFound => Response::error_with_cache(404, CACHE_NEGATIVE),
                    BootstrapResolve::Busy => Response::error(503),
                }
            } else {
                let head_files = state.head_files.read();
                let body = head_files
                    .active_bootstrap
                    .and_then(|cp| head_files.bootstrap.get(&cp))
                    .cloned();
                match body {
                    Some(b) => Response::ok_json(b.to_vec(), CACHE_UPDATES_HEAD),
                    None => Response::error(404),
                }
            }
        }
        ["bootstrap", cp] => {
            let cp_hash = match parse_hash(cp) {
                Ok(h) => h,
                Err(status) => return Response::error(status),
            };
            match state.get_or_resolve_bootstrap(cp_hash) {
                BootstrapResolve::Found(b) => Response::ok_json(b.to_vec(), CACHE_IMMUTABLE),
                BootstrapResolve::NotFound => Response::error_with_cache(404, CACHE_NEGATIVE),
                BootstrapResolve::Busy => Response::error(503),
            }
        }
        ["updates"] | ["updates.json"] => match state.head_files.read().updates.clone() {
            Some(b) => Response::ok_json(b.to_vec(), CACHE_UPDATES_HEAD),
            None => Response::error(404),
        },
        ["updates", period_str] => match period_str.parse::<u64>() {
            Ok(period) => match state.head_files.read().updates_by_period.get(&period).cloned() {
                Some(b) => {
                    let finalized_slot = state.health_status().finalized_slot;
                    let period_end_slot = period.saturating_add(1).saturating_mul(8_192);
                    let cc = if finalized_slot >= period_end_slot {
                        CACHE_IMMUTABLE
                    } else {
                        CACHE_UPDATES_HEAD
                    };
                    Response::ok_json(b.to_vec(), cc)
                }
                None => Response::error_with_cache(404, CACHE_NEGATIVE),
            },
            Err(_) => Response::error(400),
        },
        ["finality"] | ["finality.json"] => match state.head_files.read().finality.clone() {
            Some(b) => Response::ok_json(b.to_vec(), CACHE_FINALITY),
            None => Response::error(404),
        },
        ["optimistic"] | ["optimistic.json"] => match state.head_files.read().optimistic.clone() {
            Some(b) => Response::ok_json(b.to_vec(), CACHE_OPTIMISTIC),
            None => Response::error(404),
        },
        ["latest"] | ["latest.json"] => match state.head_files.read().latest.clone() {
            Some(b) => Response::ok_json(b.to_vec(), CACHE_LATEST),
            None => Response::error(404),
        },
        _ => Response::error(400),
    }
}

fn extract_query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    if query.is_empty() {
        return None;
    }
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(v);
            }
        }
    }
    None
}

/// 64 hex characters with optional `0x`/`0X` prefix (for query parameters like `?checkpoint=0x...`).
fn parse_query_hash(s: &str) -> Result<B256, u16> {
    let stripped = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    if stripped.len() != 64 || !stripped.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(400);
    }
    stripped.parse().map_err(|_| 400)
}

fn handle_healthz<B: FinalizedBackend>(state: &NodeState<B>) -> Response {
    let status = state.health_status();
    match serde_json::to_vec(&status) {
        Ok(body) => Response::ok_json(body, CACHE_NO_STORE),
        Err(_) => Response::error(500),
    }
}

fn handle_index() -> Response {
    Response::ok_html(SEPOLIA_INDEX_HTML.to_vec(), CACHE_NO_STORE)
}

/// 64 lowercase hex characters, no `0x` prefix.
fn parse_hash(s: &str) -> Result<B256, u16> {
    if s.len() != 64 || !s.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(400);
    }
    s.parse().map_err(|_| 400)
}

/// One lowercase hex character per nibble, or `-` for the empty prefix.
fn parse_nibbles(s: &str) -> Result<Nibbles, u16> {
    if s == "-" {
        return Ok(Nibbles::default());
    }
    if s.is_empty() || s.len() > 64 {
        return Err(400);
    }
    let nibs: Result<Vec<u8>, u16> = s
        .bytes()
        .map(|c| match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            _ => Err(400),
        })
        .collect();
    Ok(Nibbles::from_nibbles(nibs?))
}

/// Handle to a running background HTTP server spawned by [`spawn_http`].
pub struct HttpServerHandle {
    addr: SocketAddr,
    server: Arc<tiny_http::Server>,
    stop: Arc<AtomicBool>,
    workers: Vec<JoinHandle<()>>,
}

impl HttpServerHandle {
    /// Bound socket address (useful when binding to port `0` in tests).
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Signal all worker threads to stop, wake every blocked worker, and join them.
    pub fn shutdown(self) {
        self.stop.store(true, Ordering::Release);
        for _ in 0..self.workers.len() {
            self.server.unblock();
        }
        for w in self.workers {
            let _ = w.join();
        }
    }
}

/// Optional HTTP server hardening settings (`docs/origin-spec.md` §8).
#[derive(Debug, Clone, Default)]
pub struct HttpServerConfig {
    /// If set, every non-`/healthz` request must carry a matching `X-Origin-Secret`
    /// header (prevents unauthenticated cold-S3 amplification bypassing the CDN).
    pub origin_secret: Option<String>,
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Dispatch one `tiny_http` method + raw URL (with optional `?query`) against
/// [`NodeState`] with `catch_unwind` panic isolation and optional `X-Origin-Secret`
/// enforcement (leaving `/healthz` accessible for health probes).
fn dispatch_http_authorized<'a, B: FinalizedBackend>(
    state: &NodeState<B>,
    method: &tiny_http::Method,
    url: &str,
    origin_secret_header: impl IntoIterator<Item = &'a str>,
    expected_secret: Option<&str>,
) -> Response {
    let path = url.split_once('?').map_or(url, |(p, _)| p);
    let authorized = match expected_secret {
        None => true,
        Some(_) if path == "/healthz" => true,
        Some(expected) => origin_secret_header
            .into_iter()
            .any(|v| constant_time_eq(v.as_bytes(), expected.as_bytes())),
    };
    if authorized {
        dispatch_http(state, method, url)
    } else {
        Response::error(403)
    }
}

/// Dispatch one `tiny_http` method + raw URL (with optional `?query`) against
/// [`NodeState`] with `catch_unwind` panic isolation.
fn dispatch_http<B: FinalizedBackend>(
    state: &NodeState<B>,
    method: &tiny_http::Method,
    url: &str,
) -> Response {
    let is_head = *method == tiny_http::Method::Head;
    let is_get = *method == tiny_http::Method::Get;
    if !is_get && !is_head {
        return Response {
            status: 405,
            headers: vec![
                ("Cache-Control", CACHE_NO_STORE),
                ("Allow", "GET, HEAD"),
                ("Access-Control-Allow-Origin", CORS_ALLOW_ORIGIN),
                ("Access-Control-Expose-Headers", CORS_EXPOSE_HEADERS),
            ],
            body: Vec::new(),
        };
    }
    let (path, query) = url.split_once('?').unwrap_or((url, ""));
    // A panic answers 500 instead of shrinking the worker pool.
    // Note: keep body intact on HEAD so `tiny_http` emits the accurate
    // `Content-Length` while automatically suppressing the body bytes on the wire.
    catch_unwind(AssertUnwindSafe(|| handle_request(state, path, query)))
        .unwrap_or_else(|_| Response::error(500))
}

/// Spawn a multi-threaded `tiny_http` server serving [`NodeState`] and return a
/// handle for inspection / graceful shutdown.
pub fn spawn_http<B: FinalizedBackend + 'static>(
    addr: SocketAddr,
    threads: usize,
    state: Arc<NodeState<B>>,
) -> io::Result<HttpServerHandle> {
    spawn_http_with_config(addr, threads, state, HttpServerConfig::default())
}

/// Spawn a multi-threaded `tiny_http` server with optional `X-Origin-Secret` lockdown.
pub fn spawn_http_with_config<B: FinalizedBackend + 'static>(
    addr: SocketAddr,
    threads: usize,
    state: Arc<NodeState<B>>,
    http_cfg: HttpServerConfig,
) -> io::Result<HttpServerHandle> {
    let server = Arc::new(tiny_http::Server::http(addr).map_err(io::Error::other)?);
    let bound_addr = server
        .server_addr()
        .to_ip()
        .unwrap_or(addr);
    let worker_count = threads.max(1);
    let stop = Arc::new(AtomicBool::new(false));
    let secret = Arc::new(http_cfg.origin_secret);
    let mut workers = Vec::with_capacity(worker_count);

    for _ in 0..worker_count {
        let server = Arc::clone(&server);
        let state = Arc::clone(&state);
        let stop = Arc::clone(&stop);
        let secret = Arc::clone(&secret);
        workers.push(thread::spawn(move || {
            loop {
                if stop.load(Ordering::Acquire) {
                    break;
                }
                let req = match server.recv() {
                    Ok(req) => req,
                    Err(_) => break,
                };
                let header_vals = req
                    .headers()
                    .iter()
                    .filter(|h| h.field.equiv("X-Origin-Secret"))
                    .map(|h| h.value.as_str());
                let r = dispatch_http_authorized(
                    &state,
                    req.method(),
                    req.url(),
                    header_vals,
                    secret.as_deref(),
                );
                let mut res = tiny_http::Response::from_data(r.body).with_status_code(r.status);
                for (k, v) in r.headers {
                    res.add_header(tiny_http::Header::from_bytes(k, v).expect("static header"));
                }
                let _ = req.respond(res);
            }
        }));
    }

    Ok(HttpServerHandle { addr: bound_addr, server, stop, workers })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{ContractMeta, PackDepth, PackPtr, SubtreeBlob, SubtreeKey};
    use crate::config::OriginConfig;
    use crate::state::{BlockLayer, HealthStatus, ReadView};
    use crate::store::ImmutableKind;
    use alloy_primitives::{keccak256, Bytes, KECCAK256_EMPTY};
    use alloy_trie::{proof::ProofRetainer, HashBuilder};
    use ethlight_tile::check;
    use parking_lot::RwLock;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[derive(Default)]
    struct TestBackend {
        subtrees: RwLock<HashMap<SubtreeKey, Vec<u8>>>,
        immutables: RwLock<HashMap<(ImmutableKind, B256), Bytes>>,
        meta: RwLock<HashMap<B256, ContractMeta>>,
        fail: AtomicBool,
    }

    impl FinalizedBackend for TestBackend {
        fn get_subtree_zstd(
            &self,
            key: &SubtreeKey,
            _ptr: Option<PackPtr>,
        ) -> Result<Option<Vec<u8>>, StoreError> {
            if self.fail.load(Ordering::Relaxed) {
                return Err(StoreError::Backend("s3 503".into()));
            }
            Ok(self.subtrees.read().get(key).cloned())
        }

        fn get_immutable(
            &self,
            kind: ImmutableKind,
            hash: &B256,
            _ptr: Option<PackPtr>,
        ) -> Result<Option<Bytes>, StoreError> {
            if self.fail.load(Ordering::Relaxed) {
                return Err(StoreError::Backend("s3 503".into()));
            }
            Ok(self.immutables.read().get(&(kind, *hash)).cloned())
        }

        fn contract_meta(&self, owner: &B256) -> Option<ContractMeta> {
            self.meta.read().get(owner).copied()
        }
    }

    fn hex(h: B256) -> String {
        format!("{h:x}")
    }

    fn sample_trie(seed: u8, count: u32) -> (B256, HashMap<Nibbles, Bytes>) {
        let mut leaves: Vec<(Nibbles, Vec<u8>)> = (0..count)
            .map(|i| {
                let mut k = [0u8; 5];
                k[0] = seed;
                k[1..].copy_from_slice(&i.to_be_bytes());
                (Nibbles::unpack(keccak256(k)), vec![seed; 40])
            })
            .collect();
        leaves.sort_by_key(|(k, _)| *k);
        let targets: Vec<Nibbles> = leaves.iter().map(|(k, _)| *k).collect();
        let mut hb = HashBuilder::default().with_proof_retainer(ProofRetainer::from_iter(targets));
        for (k, v) in &leaves {
            hb.add_leaf(*k, v);
        }
        let root = hb.root();
        let nodes = hb
            .take_proof_nodes()
            .into_nodes_sorted()
            .into_iter()
            .collect();
        (root, nodes)
    }

    fn make_fixture() -> (Arc<NodeState<TestBackend>>, B256, B256, B256, B256, B256, B256) {
        let (acct_root, acct_nodes) = sample_trie(1, 20);
        let (stor_root, stor_nodes) = sample_trie(2, 10);
        let owner = keccak256(b"contract-owner");

        let backend = TestBackend::default();
        // Put storage trie in finalized backend as PackDepth::D0 subtree blob.
        let mut stor_entries: Vec<(Nibbles, Bytes)> =
            stor_nodes.iter().map(|(p, b)| (*p, b.clone())).collect();
        stor_entries.sort_by_key(|(p, _)| (p.len(), *p));
        let stor_blob = SubtreeBlob::new(
            stor_root,
            stor_entries.into_iter().map(|(_, b)| b).collect(),
        );
        backend
            .meta
            .write()
            .insert(owner, ContractMeta::new(PackDepth::D0, 10, 512));
        backend.subtrees.write().insert(
            SubtreeKey::Storage { owner, depth: PackDepth::D0, prefix: 0 },
            stor_blob.encode_zstd(1).unwrap(),
        );

        let code = Bytes::from_static(b"\x60\x80\x60\x40\x52");
        let code_hash = keccak256(&code);
        backend
            .immutables
            .write()
            .insert((ImmutableKind::Bytecode, code_hash), code);

        let raw_header = Bytes::from_static(b"rlp-header-block-1");
        let block_hash = keccak256(&raw_header);
        let raw_bal = Bytes::from_static(b"rlp-bal-block-1");
        let bal_hash = keccak256(&raw_bal);

        let fin_hash = B256::repeat_byte(0x01);
        let state = Arc::new(NodeState::new(
            backend,
            OriginConfig::default(),
            ReadView::new(0, fin_hash, acct_root, acct_nodes, HashMap::new()),
        ));

        // Push 1 unfinalized block carrying raw_header + raw_bal.
        state
            .push_unfinalized(BlockLayer {
                number: 1,
                hash: block_hash,
                parent_hash: fin_hash,
                state_root: acct_root,
                bal_hash,
                nodes: HashMap::new(),
                bytecodes: HashMap::new(),
                raw_header,
                raw_bal,
                transition: None,
            })
            .unwrap();

        state.update_health_metrics(|m| {
            m.tip_slot = 12345;
            m.finalized_slot = 12300;
            m.lag_blocks = 1;
            m.pinned_contracts = 42;
            m.s3_gets = 100;
            m.s3_puts = 5;
            m.s3_errors = 0;
        });

        (state, acct_root, owner, stor_root, code_hash, block_hash, bal_hash)
    }

    #[test]
    fn full_http_route_matrix_status_and_headers() {
        let (state, acct_root, owner, stor_root, code_hash, block_hash, bal_hash) = make_fixture();

        // 1. Account tile 200 (with and without `?block=`, which is accepted & ignored).
        let a_path = format!("/v1/a/-/{}", hex(acct_root));
        for query in ["", "block=deadbeef", "block=0000000000000000000000000000000000000000000000000000000000000000"] {
            let res = handle_request(&state, &a_path, query);
            assert_eq!(res.status, 200);
            assert_eq!(res.header("Cache-Control"), Some(CACHE_IMMUTABLE));
            assert_eq!(res.header("Content-Type"), Some(CONTENT_TYPE_OCTET_STREAM));
            check(&acct_root, &res.body, MAX_TILE).unwrap();
        }

        // 2. Storage tile 200 (served from FinalizedBackend).
        let s_path = format!("/v1/s/{}/-/{}", hex(owner), hex(stor_root));
        let res = handle_request(&state, &s_path, "block=ignored");
        assert_eq!(res.status, 200);
        assert_eq!(res.header("Cache-Control"), Some(CACHE_IMMUTABLE));
        assert_eq!(res.header("Content-Type"), Some(CONTENT_TYPE_OCTET_STREAM));
        check(&stor_root, &res.body, MAX_TILE).unwrap();

        // 3. Bytecode, empty bytecode, header, BAL 200.
        let c_res = handle_request(&state, &format!("/v1/c/{}", hex(code_hash)), "");
        assert_eq!(c_res.status, 200);
        assert_eq!(c_res.header("Cache-Control"), Some(CACHE_IMMUTABLE));
        assert_eq!(c_res.header("Content-Type"), Some(CONTENT_TYPE_OCTET_STREAM));
        assert_eq!(keccak256(&c_res.body), code_hash);

        let empty_c = handle_request(&state, &format!("/v1/c/{}", hex(KECCAK256_EMPTY)), "");
        assert_eq!(empty_c.status, 200);
        assert!(empty_c.body.is_empty());

        let h_res = handle_request(&state, &format!("/v1/h/{}", hex(block_hash)), "");
        assert_eq!(h_res.status, 200);
        assert_eq!(h_res.header("Cache-Control"), Some(CACHE_IMMUTABLE));
        assert_eq!(keccak256(&h_res.body), block_hash);

        let b_res = handle_request(&state, &format!("/v1/bal/{}", hex(bal_hash)), "");
        assert_eq!(b_res.status, 200);
        assert_eq!(b_res.header("Cache-Control"), Some(CACHE_IMMUTABLE));
        assert_eq!(keccak256(&b_res.body), bal_hash);

        // 4. 404 no-store for missing tile / bytecode / header / BAL / head / unknown path.
        let missing = hex(B256::repeat_byte(0xee));
        for p in [
            format!("/v1/a/-/{missing}"),
            format!("/v1/s/{}/-/{missing}", hex(owner)),
            format!("/v1/c/{missing}"),
            format!("/v1/h/{missing}"),
            format!("/v1/bal/{missing}"),
            "/head/updates".to_owned(),
            "/head/finality".to_owned(),
            "/head/optimistic".to_owned(),
            "/does-not-exist".to_owned(),
        ] {
            let r = handle_request(&state, &p, "");
            assert_eq!(r.status, 404, "expected 404 for {p}");
            assert_eq!(r.header("Cache-Control"), Some(CACHE_NO_STORE));
        }
        for p in [format!("/head/bootstrap/{missing}"), "/head/updates/999".to_owned()] {
            let r = handle_request(&state, &p, "");
            assert_eq!(r.status, 404, "expected 404 for {p}");
            assert_eq!(r.header("Cache-Control"), Some(CACHE_NEGATIVE));
        }

        // 5. 400 no-store for malformed hex, uppercase hex, 0x prefix, bad nibbles, bad route shape.
        let valid = hex(acct_root);
        let upper = valid.to_uppercase();
        for bad in [
            format!("/v1/a/-/{upper}"),
            format!("/v1/a/-/0x{valid}"),
            "/v1/a/-/short".to_owned(),
            format!("/v1/a/ZZ/{valid}"),
            format!("/v1/a//{valid}"),
            format!("/v1/s/nothex/-/{valid}"),
            "/v1/c/nothex".to_owned(),
            "/v1/h/nothex".to_owned(),
            "/v1/bal/nothex".to_owned(),
            "/v1/unknown/foo".to_owned(),
            "/head/bootstrap/nothex".to_owned(),
            "/head/unknown".to_owned(),
        ] {
            let r = handle_request(&state, &bad, "");
            assert_eq!(r.status, 400, "expected 400 for {bad}");
            assert_eq!(r.header("Cache-Control"), Some(CACHE_NO_STORE));
        }

        // 6. /head/* endpoints with exact spec Cache-Control headers.
        let cp = B256::repeat_byte(0x44);
        state.set_bootstrap(cp, Bytes::from_static(br#"{"bootstrap":true}"#));
        state.set_updates(Bytes::from_static(br#"[{"update":1}]"#));
        state.set_period_updates(12, Bytes::from_static(br#"[{"period":12}]"#));
        state.set_finality_update(Bytes::from_static(br#"{"finality":1}"#));
        state.set_optimistic_update(Bytes::from_static(br#"{"optimistic":1}"#));

        let r_bs = handle_request(&state, &format!("/head/bootstrap/{}", hex(cp)), "");
        assert_eq!(r_bs.status, 200);
        assert_eq!(r_bs.header("Content-Type"), Some(CONTENT_TYPE_JSON));
        assert_eq!(r_bs.header("Cache-Control"), Some(CACHE_IMMUTABLE));

        let r_up = handle_request(&state, "/head/updates", "");
        assert_eq!(r_up.status, 200);
        assert_eq!(r_up.header("Content-Type"), Some(CONTENT_TYPE_JSON));
        assert_eq!(r_up.header("Cache-Control"), Some(CACHE_UPDATES_HEAD));

        // Current/unfinalized period uses short TTL; finalized past period uses immutable.
        let r_up_cur = handle_request(&state, "/head/updates/12", "");
        assert_eq!(r_up_cur.status, 200);
        assert_eq!(r_up_cur.header("Content-Type"), Some(CONTENT_TYPE_JSON));
        assert_eq!(r_up_cur.header("Cache-Control"), Some(CACHE_UPDATES_HEAD));

        state.update_health_metrics(|m| m.finalized_slot = 13 * 8_192);
        let r_up_period = handle_request(&state, "/head/updates/12", "");
        assert_eq!(r_up_period.status, 200);
        assert_eq!(r_up_period.header("Content-Type"), Some(CONTENT_TYPE_JSON));
        assert_eq!(r_up_period.header("Cache-Control"), Some(CACHE_IMMUTABLE));

        let r_fin = handle_request(&state, "/head/finality", "");
        assert_eq!(r_fin.status, 200);
        assert_eq!(r_fin.header("Content-Type"), Some(CONTENT_TYPE_JSON));
        assert_eq!(r_fin.header("Cache-Control"), Some(CACHE_FINALITY));

        let r_opt = handle_request(&state, "/head/optimistic", "");
        assert_eq!(r_opt.status, 200);
        assert_eq!(r_opt.header("Content-Type"), Some(CONTENT_TYPE_JSON));
        assert_eq!(r_opt.header("Cache-Control"), Some(CACHE_OPTIMISTIC));

        // 7. /healthz returns JSON with no-store.
        let hz = handle_request(&state, "/healthz", "");
        assert_eq!(hz.status, 200);
        assert_eq!(hz.header("Content-Type"), Some(CONTENT_TYPE_JSON));
        assert_eq!(hz.header("Cache-Control"), Some(CACHE_NO_STORE));
        let parsed: HealthStatus = serde_json::from_slice(&hz.body).unwrap();
        assert_eq!(parsed.status, "ok");
        assert_eq!(parsed.tip_slot, 12345);
        assert_eq!(parsed.tip_block, 1);
        assert_eq!(parsed.finalized_block, 0);
        assert_eq!(parsed.pinned_contracts, 42);
        assert_eq!(parsed.s3_gets, 100);

        // 8. 503 no-store on backend fault (tile + immutable).
        state.backend().fail.store(true, Ordering::Relaxed);
        let s503 = handle_request(&state, &s_path, "");
        assert_eq!(s503.status, 503);
        assert_eq!(s503.header("Cache-Control"), Some(CACHE_NO_STORE));

        let c503 = handle_request(&state, &format!("/v1/c/{}", hex(code_hash)), "");
        assert_eq!(c503.status, 503);
        assert_eq!(c503.header("Cache-Control"), Some(CACHE_NO_STORE));
    }

    #[test]
    fn dispatch_handles_methods_queries_hash_mismatch_and_panics() {
        let (state, acct_root, _, _, _, _, _) = make_fixture();

        // GET with ?block= query string.
        let url = format!("/v1/a/-/{}?block=1234", hex(acct_root));
        let get_res = dispatch_http(&state, &tiny_http::Method::Get, &url);
        assert_eq!(get_res.status, 200);
        assert_eq!(get_res.header("Cache-Control"), Some(CACHE_IMMUTABLE));
        check(&acct_root, &get_res.body, MAX_TILE).unwrap();

        // HEAD preserves body length so tiny_http reports accurate Content-Length while suppressing body.
        let head_res = dispatch_http(&state, &tiny_http::Method::Head, &url);
        assert_eq!(head_res.status, 200);
        assert_eq!(head_res.header("Cache-Control"), Some(CACHE_IMMUTABLE));
        assert_eq!(head_res.body.len(), get_res.body.len());

        // Non-GET/HEAD returns 405 no-store with Allow header.
        let post_res = dispatch_http(&state, &tiny_http::Method::Post, "/healthz");
        assert_eq!(post_res.status, 405);
        assert_eq!(post_res.header("Cache-Control"), Some(CACHE_NO_STORE));
        assert_eq!(post_res.header("Allow"), Some("GET, HEAD"));

        // Corrupt hash mismatch from backend on /v1/h, /v1/bal surfaces as 503 no-store (never 404).
        let bogus_hash = B256::repeat_byte(0xab);
        state.backend().immutables.write().insert(
            (ImmutableKind::Header, bogus_hash),
            Bytes::from_static(b"header-bytes-wrong-hash"),
        );
        state.backend().immutables.write().insert(
            (ImmutableKind::Bal, bogus_hash),
            Bytes::from_static(b"bal-bytes-wrong-hash"),
        );
        for p in [
            format!("/v1/h/{}", hex(bogus_hash)),
            format!("/v1/bal/{}", hex(bogus_hash)),
        ] {
            let r = handle_request(&state, &p, "");
            assert_eq!(r.status, 503);
            assert_eq!(r.header("Cache-Control"), Some(CACHE_NO_STORE));
        }

        // Panic inside backend is caught by `catch_unwind` and returns 500 no-store.
        struct PanickingBackend;
        impl FinalizedBackend for PanickingBackend {
            fn get_subtree_zstd(
                &self,
                _key: &SubtreeKey,
                _ptr: Option<PackPtr>,
            ) -> Result<Option<Vec<u8>>, StoreError> {
                panic!("simulated backend panic")
            }
            fn get_immutable(
                &self,
                _kind: ImmutableKind,
                _hash: &B256,
                _ptr: Option<PackPtr>,
            ) -> Result<Option<Bytes>, StoreError> {
                panic!("simulated immutable panic")
            }
            fn contract_meta(&self, _owner: &B256) -> Option<ContractMeta> {
                None
            }
        }
        let panicking_state = NodeState::new(
            PanickingBackend,
            OriginConfig::default(),
            ReadView::new(0, B256::ZERO, B256::ZERO, HashMap::new(), HashMap::new()),
        );
        let r500 = dispatch_http(
            &panicking_state,
            &tiny_http::Method::Get,
            &format!("/v1/c/{}", hex(B256::repeat_byte(0x09))),
        );
        assert_eq!(r500.status, 500);
        assert_eq!(r500.header("Cache-Control"), Some(CACHE_NO_STORE));
    }

    #[test]
    fn origin_secret_enforces_403_no_store_while_allowing_healthz() {
        let (state, acct_root, _, _, _, _, _) = make_fixture();
        let secret = "super-secret-cdn-token";
        let tile_url = format!("/v1/a/-/{}?block=1", hex(acct_root));

        // 1. Missing X-Origin-Secret -> 403 no-store.
        let r_missing = dispatch_http_authorized(
            &state,
            &tiny_http::Method::Get,
            &tile_url,
            std::iter::empty(),
            Some(secret),
        );
        assert_eq!(r_missing.status, 403);
        assert_eq!(r_missing.header("Cache-Control"), Some(CACHE_NO_STORE));

        // 2. Wrong X-Origin-Secret -> 403 no-store.
        let r_wrong = dispatch_http_authorized(
            &state,
            &tiny_http::Method::Get,
            &tile_url,
            ["wrong-secret"],
            Some(secret),
        );
        assert_eq!(r_wrong.status, 403);
        assert_eq!(r_wrong.header("Cache-Control"), Some(CACHE_NO_STORE));

        // 3. Matching X-Origin-Secret -> 200 immutable with valid tile body.
        let r_ok = dispatch_http_authorized(
            &state,
            &tiny_http::Method::Get,
            &tile_url,
            [secret],
            Some(secret),
        );
        assert_eq!(r_ok.status, 200);
        assert_eq!(r_ok.header("Cache-Control"), Some(CACHE_IMMUTABLE));
        check(&acct_root, &r_ok.body, MAX_TILE).unwrap();

        // 4. /healthz remains accessible without X-Origin-Secret (200 no-store).
        let r_hz = dispatch_http_authorized(
            &state,
            &tiny_http::Method::Get,
            "/healthz",
            std::iter::empty(),
            Some(secret),
        );
        assert_eq!(r_hz.status, 200);
        assert_eq!(r_hz.header("Cache-Control"), Some(CACHE_NO_STORE));
        let parsed: HealthStatus = serde_json::from_slice(&r_hz.body).unwrap();
        assert_eq!(parsed.status, "ok");

        // 5. No configured secret -> open access to /v1/*.
        let r_open = dispatch_http_authorized(
            &state,
            &tiny_http::Method::Get,
            &tile_url,
            std::iter::empty(),
            None,
        );
        assert_eq!(r_open.status, 200);
    }

    #[test]
    fn head_bootstrap_json_defaults_to_active_checkpoint_and_supports_query_param() {
        let (state, _, _, _, _, _, _) = make_fixture();

        // Before any bootstrap is registered, /head/bootstrap.json returns 404.
        let r404 = handle_request(&state, "/head/bootstrap.json", "");
        assert_eq!(r404.status, 404);
        assert_eq!(r404.header("Cache-Control"), Some(CACHE_NO_STORE));

        let cp1 = B256::repeat_byte(0x11);
        let cp2 = B256::repeat_byte(0x22);
        state.set_bootstrap(cp1, Bytes::from_static(br#"{"cp":1}"#));
        state.set_bootstrap(cp2, Bytes::from_static(br#"{"cp":2}"#));

        // Without ?checkpoint=, serves the currently active checkpoint (cp2).
        let r_default = handle_request(&state, "/head/bootstrap.json", "");
        assert_eq!(r_default.status, 200);
        assert_eq!(r_default.header("Content-Type"), Some(CONTENT_TYPE_JSON));
        assert_eq!(r_default.body, br#"{"cp":2}"#);

        // With ?checkpoint=0x..., serves that exact checkpoint with immutable caching.
        let r_q1 = handle_request(&state, "/head/bootstrap.json", &format!("checkpoint={cp1:#x}"));
        assert_eq!(r_q1.status, 200);
        assert_eq!(r_q1.header("Cache-Control"), Some(CACHE_IMMUTABLE));
        assert_eq!(r_q1.body, br#"{"cp":1}"#);

        // Also accepts bare 64-hex without 0x prefix.
        let r_q2 = handle_request(&state, "/head/bootstrap.json", &format!("checkpoint={}", hex(cp2)));
        assert_eq!(r_q2.status, 200);
        assert_eq!(r_q2.body, br#"{"cp":2}"#);

        // Unknown checkpoint -> 404; malformed checkpoint -> 400.
        let missing = B256::repeat_byte(0xee);
        assert_eq!(
            handle_request(&state, "/head/bootstrap.json", &format!("checkpoint={missing:#x}")).status,
            404
        );
        assert_eq!(
            handle_request(&state, "/head/bootstrap.json", "checkpoint=not-hex").status,
            400
        );
    }

    #[test]
    fn healthz_reports_live_object_store_s3_counters() {
        use crate::packs::{EpochBatch, PackStore};
        use crate::store::{MemObjectStore, ObjectStore};

        let mem = Arc::new(MemObjectStore::new());
        let packs = Arc::new(PackStore::new_sparse(mem.clone(), OriginConfig::default()));
        packs
            .flush_epoch(EpochBatch {
                finalized_number: 1,
                finalized_hash: B256::repeat_byte(0xaa),
                finalized_state_root: B256::repeat_byte(0xbb),
                ..Default::default()
            })
            .unwrap();
        let _ = mem.get_object("manifest.json").unwrap();

        let state = NodeState::new(
            Arc::clone(&packs),
            OriginConfig::default(),
            ReadView::from_snapshot(packs.snapshot()),
        );
        let hz = handle_request(&state, "/healthz", "");
        assert_eq!(hz.status, 200);
        let parsed: HealthStatus = serde_json::from_slice(&hz.body).unwrap();
        assert_eq!(parsed.s3_gets, mem.get_count.load(Ordering::Relaxed));
        assert_eq!(parsed.s3_puts, mem.put_count.load(Ordering::Relaxed));
        assert!(parsed.s3_gets >= 1);
        assert!(parsed.s3_puts >= 2);
    }

    #[test]
    fn cors_headers_present_on_all_response_types() {
        let (state, acct_root, _, _, _, _, _) = make_fixture();

        // 200 immutable binary
        let ok_tile = handle_request(&state, &format!("/v1/a/-/{}", hex(acct_root)), "");
        assert_eq!(ok_tile.status, 200);
        assert_eq!(ok_tile.header("Access-Control-Allow-Origin"), Some("*"));
        assert_eq!(ok_tile.header("Access-Control-Expose-Headers"), Some(CORS_EXPOSE_HEADERS));

        // 200 JSON (/healthz)
        let ok_json = handle_request(&state, "/healthz", "");
        assert_eq!(ok_json.status, 200);
        assert_eq!(ok_json.header("Access-Control-Allow-Origin"), Some("*"));
        assert_eq!(ok_json.header("Access-Control-Expose-Headers"), Some(CORS_EXPOSE_HEADERS));

        // 404 Not Found
        let r404 = handle_request(&state, "/does-not-exist", "");
        assert_eq!(r404.status, 404);
        assert_eq!(r404.header("Access-Control-Allow-Origin"), Some("*"));
        assert_eq!(r404.header("Access-Control-Expose-Headers"), Some(CORS_EXPOSE_HEADERS));

        // 400 Bad Request
        let r400 = handle_request(&state, "/v1/c/nothex", "");
        assert_eq!(r400.status, 400);
        assert_eq!(r400.header("Access-Control-Allow-Origin"), Some("*"));
        assert_eq!(r400.header("Access-Control-Expose-Headers"), Some(CORS_EXPOSE_HEADERS));

        // 403 Forbidden
        let r403 = dispatch_http_authorized(
            &state,
            &tiny_http::Method::Get,
            &format!("/v1/a/-/{}", hex(acct_root)),
            std::iter::empty(),
            Some("secret"),
        );
        assert_eq!(r403.status, 403);
        assert_eq!(r403.header("Access-Control-Allow-Origin"), Some("*"));
        assert_eq!(r403.header("Access-Control-Expose-Headers"), Some(CORS_EXPOSE_HEADERS));

        // 405 Method Not Allowed
        let r405 = dispatch_http(&state, &tiny_http::Method::Post, "/healthz");
        assert_eq!(r405.status, 405);
        assert_eq!(r405.header("Access-Control-Allow-Origin"), Some("*"));
        assert_eq!(r405.header("Access-Control-Expose-Headers"), Some(CORS_EXPOSE_HEADERS));

        // 503 Backend Error
        state.backend().fail.store(true, Ordering::Relaxed);
        let r503 = handle_request(&state, &format!("/v1/c/{}", hex(B256::repeat_byte(0x01))), "");
        assert_eq!(r503.status, 503);
        assert_eq!(r503.header("Access-Control-Allow-Origin"), Some("*"));
        assert_eq!(r503.header("Access-Control-Expose-Headers"), Some(CORS_EXPOSE_HEADERS));
    }

    #[test]
    fn root_status_page_and_head_json_aliases_work() {
        let (state, _, _, _, _, _, _) = make_fixture();
        state.set_finality_update(Bytes::from_static(br#"{"finalized":1}"#));
        state.set_optimistic_update(Bytes::from_static(br#"{"optimistic":1}"#));
        state.set_updates(Bytes::from_static(br#"{"update":1}"#));
        state.set_latest_head(&crate::state::LatestHead {
            slot: 105,
            number: 42,
            hash: B256::repeat_byte(0xab),
            parent_hash: B256::repeat_byte(0xaa),
            state_root: B256::repeat_byte(0xcc),
            timestamp: 1_700_000_000,
            committee_slot: 103,
            committee_hash: B256::repeat_byte(0xa9),
        });

        let root = handle_request(&state, "/", "");
        assert_eq!(root.status, 200);
        assert_eq!(root.header("Content-Type"), Some(CONTENT_TYPE_HTML));
        assert_eq!(root.header("Cache-Control"), Some(CACHE_NO_STORE));
        assert_eq!(root.header("Access-Control-Allow-Origin"), Some("*"));
        let html = String::from_utf8(root.body).unwrap();
        assert!(html.contains("<h1 class=\"mark\">ethlight</h1>"));
        assert!(html.contains("/app.js"));

        let app_js = handle_request(&state, "/app.js", "");
        assert_eq!(app_js.status, 200);
        assert_eq!(app_js.header("Content-Type"), Some(CONTENT_TYPE_JS));
        assert!(!app_js.body.is_empty());

        let evm_wasm = handle_request(&state, "/evm.wasm", "");
        assert_eq!(evm_wasm.status, 200);
        assert_eq!(evm_wasm.header("Content-Type"), Some(CONTENT_TYPE_WASM));
        assert!(evm_wasm.body.starts_with(b"\0asm"));

        let fin = handle_request(&state, "/head/finality.json", "");
        assert_eq!(fin.status, 200);
        assert_eq!(fin.header("Content-Type"), Some(CONTENT_TYPE_JSON));
        assert_eq!(fin.body, br#"{"finalized":1}"#);

        let opt = handle_request(&state, "/head/optimistic.json", "");
        assert_eq!(opt.status, 200);
        assert_eq!(opt.body, br#"{"optimistic":1}"#);

        let latest = handle_request(&state, "/head/latest.json", "");
        assert_eq!(latest.status, 200);
        assert_eq!(latest.header("Cache-Control"), Some(CACHE_LATEST));
        let parsed: crate::state::LatestHead = serde_json::from_slice(&latest.body).unwrap();
        assert_eq!(parsed.number, 42);
        assert_eq!(parsed.slot, 105);

        let upd = handle_request(&state, "/head/updates.json", "period=1&count=1");
        assert_eq!(upd.status, 200);
        assert_eq!(upd.body, br#"{"update":1}"#);
    }

    #[test]
    #[ignore = "connects over 127.0.0.1 TCP loopback"]
    fn multithread_http_server_serves_cors_and_shuts_down_cleanly() {
        use std::sync::mpsc;
        use std::time::Duration;

        let (state, acct_root, _, _, _, _, _) = make_fixture();
        let addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
        let handle = spawn_http(addr, 4, Arc::clone(&state)).unwrap();
        let bound = handle.addr();

        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(5)))
            .build()
            .into();

        // Verify live 200 and 404 responses carry CORS headers over TCP.
        let ok_url = format!("http://{bound}/v1/a/-/{}", hex(acct_root));
        let ok_resp = agent.get(&ok_url).call().unwrap();
        assert_eq!(ok_resp.status().as_u16(), 200);
        assert_eq!(
            ok_resp.headers().get("access-control-allow-origin").and_then(|v| v.to_str().ok()),
            Some("*")
        );
        assert_eq!(
            ok_resp.headers().get("access-control-expose-headers").and_then(|v| v.to_str().ok()),
            Some(CORS_EXPOSE_HEADERS)
        );

        let nf_url = format!("http://{bound}/no-such-route");
        let nf_resp = agent.get(&nf_url).call().unwrap();
        assert_eq!(nf_resp.status().as_u16(), 404);
        assert_eq!(
            nf_resp.headers().get("access-control-allow-origin").and_then(|v| v.to_str().ok()),
            Some("*")
        );
        assert_eq!(
            nf_resp.headers().get("access-control-expose-headers").and_then(|v| v.to_str().ok()),
            Some(CORS_EXPOSE_HEADERS)
        );

        // Verify shutdown wakes and joins all 4 workers promptly without deadlocking.
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            handle.shutdown();
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(5))
            .expect("HttpServerHandle::shutdown with 4 workers timed out (deadlock)");
    }
}
