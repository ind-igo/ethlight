//! HTTP tile, head, BAL, and health server (`docs/origin-spec.md` §8).
//!
//! Pure request router [`handle_request`] plus multi-threaded `tiny_http`
//! server [`serve_http`] / [`spawn_http`] with panic isolation (`catch_unwind`).

use crate::state::BalState;
use crate::store::{FinalizedBackend, StoreError};
use alloy_primitives::B256;
use alloy_trie::Nibbles;
use ethlight_tile::{build, BuildError, MAX_TILE};
use std::io;
use std::net::SocketAddr;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

pub const CACHE_IMMUTABLE: &str = "public, max-age=31536000, immutable";
pub const CACHE_UPDATES_HEAD: &str = "public, max-age=60, stale-while-revalidate=300";
pub const CACHE_FINALITY: &str = "public, max-age=12, stale-while-revalidate=60";
pub const CACHE_OPTIMISTIC: &str = "public, max-age=4, stale-while-revalidate=12";
pub const CACHE_NO_STORE: &str = "no-store";

pub const CONTENT_TYPE_OCTET_STREAM: &str = "application/octet-stream";
pub const CONTENT_TYPE_JSON: &str = "application/json";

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
            ],
            body,
        }
    }

    /// Non-cacheable error response (`Cache-Control: no-store`).
    pub fn error(status: u16) -> Self {
        Self {
            status,
            headers: vec![("Cache-Control", CACHE_NO_STORE)],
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

/// Route and handle a single `GET` request against [`BalState`] (`docs/origin-spec.md` §8).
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
    state: &BalState<B>,
    path: &str,
    _query: &str,
) -> Response {
    if let Some(rest) = path.strip_prefix("/v1/") {
        return handle_v1(state, rest);
    }
    if let Some(rest) = path.strip_prefix("/head/") {
        return handle_head(state, rest);
    }
    if path == "/healthz" {
        return handle_healthz(state);
    }
    Response::error(404)
}

fn handle_v1<B: FinalizedBackend>(state: &BalState<B>, rest: &str) -> Response {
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
    state: &BalState<B>,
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

fn handle_head<B: FinalizedBackend>(state: &BalState<B>, rest: &str) -> Response {
    let parts: Vec<&str> = rest.split('/').collect();
    match parts.as_slice() {
        ["bootstrap", cp] => {
            let cp_hash = match parse_hash(cp) {
                Ok(h) => h,
                Err(status) => return Response::error(status),
            };
            let body = state.head_files.read().bootstrap.get(&cp_hash).cloned();
            match body {
                Some(b) => Response::ok_json(b.to_vec(), CACHE_IMMUTABLE),
                None => Response::error(404),
            }
        }
        ["updates"] => match state.head_files.read().updates.clone() {
            Some(b) => Response::ok_json(b.to_vec(), CACHE_UPDATES_HEAD),
            None => Response::error(404),
        },
        ["updates", period_str] => match period_str.parse::<u64>() {
            Ok(period) => match state.head_files.read().updates_by_period.get(&period).cloned() {
                Some(b) => Response::ok_json(b.to_vec(), CACHE_IMMUTABLE),
                None => Response::error(404),
            },
            Err(_) => Response::error(400),
        },
        ["finality"] => match state.head_files.read().finality.clone() {
            Some(b) => Response::ok_json(b.to_vec(), CACHE_FINALITY),
            None => Response::error(404),
        },
        ["optimistic"] => match state.head_files.read().optimistic.clone() {
            Some(b) => Response::ok_json(b.to_vec(), CACHE_OPTIMISTIC),
            None => Response::error(404),
        },
        _ => Response::error(400),
    }
}

fn handle_healthz<B: FinalizedBackend>(state: &BalState<B>) -> Response {
    let status = state.health_status();
    match serde_json::to_vec(&status) {
        Ok(body) => Response::ok_json(body, CACHE_NO_STORE),
        Err(_) => Response::error(500),
    }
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
    workers: Vec<JoinHandle<()>>,
}

impl HttpServerHandle {
    /// Bound socket address (useful when binding to port `0` in tests).
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Unblock the listener and join all worker threads.
    pub fn shutdown(self) {
        self.server.unblock();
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
/// [`BalState`] with `catch_unwind` panic isolation and optional `X-Origin-Secret`
/// enforcement (leaving `/healthz` accessible for health probes).
fn dispatch_http_authorized<'a, B: FinalizedBackend>(
    state: &BalState<B>,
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
/// [`BalState`] with `catch_unwind` panic isolation.
fn dispatch_http<B: FinalizedBackend>(
    state: &BalState<B>,
    method: &tiny_http::Method,
    url: &str,
) -> Response {
    let is_head = *method == tiny_http::Method::Head;
    let is_get = *method == tiny_http::Method::Get;
    if !is_get && !is_head {
        return Response {
            status: 405,
            headers: vec![("Cache-Control", CACHE_NO_STORE), ("Allow", "GET, HEAD")],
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

/// Spawn a multi-threaded `tiny_http` server serving [`BalState`] and return a
/// handle for inspection / graceful shutdown.
pub fn spawn_http<B: FinalizedBackend + 'static>(
    addr: SocketAddr,
    threads: usize,
    state: Arc<BalState<B>>,
) -> io::Result<HttpServerHandle> {
    spawn_http_with_config(addr, threads, state, HttpServerConfig::default())
}

/// Spawn a multi-threaded `tiny_http` server with optional `X-Origin-Secret` lockdown.
pub fn spawn_http_with_config<B: FinalizedBackend + 'static>(
    addr: SocketAddr,
    threads: usize,
    state: Arc<BalState<B>>,
    http_cfg: HttpServerConfig,
) -> io::Result<HttpServerHandle> {
    let server = Arc::new(tiny_http::Server::http(addr).map_err(io::Error::other)?);
    let bound_addr = server
        .server_addr()
        .to_ip()
        .unwrap_or(addr);
    let worker_count = threads.max(1);
    let secret = Arc::new(http_cfg.origin_secret);
    let mut workers = Vec::with_capacity(worker_count);

    for _ in 0..worker_count {
        let server = Arc::clone(&server);
        let state = Arc::clone(&state);
        let secret = Arc::clone(&secret);
        workers.push(thread::spawn(move || {
            for req in server.incoming_requests() {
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

    Ok(HttpServerHandle { addr: bound_addr, server, workers })
}

/// Start the multi-threaded `tiny_http` server and block until all workers exit.
pub fn serve_http<B: FinalizedBackend + 'static>(
    addr: SocketAddr,
    threads: usize,
    state: Arc<BalState<B>>,
) -> io::Result<()> {
    let handle = spawn_http(addr, threads, state)?;
    for w in handle.workers {
        let _ = w.join();
    }
    Ok(())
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

    fn make_fixture() -> (Arc<BalState<TestBackend>>, B256, B256, B256, B256, B256, B256) {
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
        let state = Arc::new(BalState::new(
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
            format!("/head/bootstrap/{missing}"),
            "/head/updates".to_owned(),
            "/head/finality".to_owned(),
            "/head/optimistic".to_owned(),
            "/does-not-exist".to_owned(),
        ] {
            let r = handle_request(&state, &p, "");
            assert_eq!(r.status, 404, "expected 404 for {p}");
            assert_eq!(r.header("Cache-Control"), Some(CACHE_NO_STORE));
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
        let panicking_state = BalState::new(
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
}
