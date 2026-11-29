//! AWS SigV4 S3-compatible HTTP [`ObjectStore`] client (`docs/origin-spec.md` §5.1).
//!
//! Zero-SDK implementation built directly on `ureq` + `hmac` + `sha2`, targeting
//! Cloudflare R2, Hetzner Object Storage, Google Cloud Storage (S3 interop),
//! MinIO, and Amazon S3.

use crate::store::{ObjectBytes, ObjectStore, StoreError};
use chrono::{DateTime, Utc};
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tracing::{debug, warn};
use url::Url;

type HmacSha256 = Hmac<Sha256>;

/// SHA-256 hex digest of an empty byte slice (`""`).
pub const EMPTY_PAYLOAD_SHA256: &str =
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

/// AWS service identifier for S3-compatible endpoints.
pub const S3_SERVICE: &str = "s3";

/// Maximum body size accepted by in-memory `get_object` (4 GiB, matching `PackPtr` 32-bit offsets).
const MAX_OBJECT_BODY_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Maximum body size accepted by streaming `get_object_to_file` (64 GiB).
const MAX_STREAM_OBJECT_BYTES: u64 = 64 * 1024 * 1024 * 1024;

/// Streaming I/O chunk size for `get_object_to_file` / `put_object_from_file` (64 KiB).
const STREAM_IO_CHUNK_BYTES: usize = 64 * 1024;

/// Maximum error response body bytes read for diagnostic messages.
const MAX_ERROR_SNIPPET_BYTES: u64 = 512;

/// Default base backoff delay for transient retry attempts.
const DEFAULT_RETRY_BASE_DELAY: Duration = Duration::from_millis(100);

/// Maximum per-attempt backoff delay.
const MAX_RETRY_BACKOFF: Duration = Duration::from_secs(5);

/// Default per-request HTTP timeout in seconds.
pub const DEFAULT_TIMEOUT_SECS: u64 = 30;

/// Minimum assumed body transfer throughput (512 KiB/s) when sizing per-request body timeouts.
const BODY_TIMEOUT_BYTES_PER_SEC: u64 = 512 * 1024;

/// Upper cap for per-request body send/receive timeouts (10 minutes, sufficient for ~1 GiB packs/checkpoints).
const MAX_BODY_TIMEOUT_SECS: u64 = 600;

/// Threshold (1 MiB) below which 412-after-retry self-commit recovery GETs and compares exact bytes;
/// larger objects verify via HEAD `Content-Length` + RFC 1321 MD5 `ETag` with zero body bandwidth.
const SELF_COMMIT_GET_COMPARE_MAX_BYTES: u64 = 1024 * 1024;

/// Default retry count for transient `429`/`5xx`/transport failures.
pub const DEFAULT_MAX_RETRIES: usize = 3;

/// Compute a bounded per-request send/receive body timeout proportional to `payload_bytes`.
///
/// Uses `timeout_secs.max(30) + payload_bytes / (512 KiB/s)`, capped at
/// `600s.max(timeout_secs)` so large packs/checkpoints finish while stalled
/// connections can never wedge HTTP workers or ingest threads forever.
pub fn compute_body_timeout(timeout_secs: u64, payload_bytes: u64) -> Duration {
    let base = timeout_secs.max(DEFAULT_TIMEOUT_SECS);
    let cap = MAX_BODY_TIMEOUT_SECS.max(base);
    let transfer_secs = payload_bytes / BODY_TIMEOUT_BYTES_PER_SEC;
    Duration::from_secs(base.saturating_add(transfer_secs).min(cap))
}

/// Compute a bounded body receive timeout for full-object GET / streaming file downloads
/// whose response length is not known until response headers arrive.
pub fn compute_full_get_body_timeout(timeout_secs: u64) -> Duration {
    Duration::from_secs(MAX_BODY_TIMEOUT_SECS.max(timeout_secs.max(DEFAULT_TIMEOUT_SECS)))
}

/// Configuration for [`S3ObjectStore`].
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct S3ClientConfig {
    /// S3 endpoint URL (e.g., `https://<account>.r2.cloudflarestorage.com`,
    /// `https://nbg1.your-objectstorage.com`, `https://storage.googleapis.com`,
    /// `http://127.0.0.1:9000`).
    pub endpoint: String,
    /// Target bucket name.
    pub bucket: String,
    /// SigV4 region (e.g., `"auto"` for R2, `"us-east-1"`, `"eu-central"`).
    pub region: String,
    /// AWS/S3 access key ID.
    pub access_key_id: String,
    /// AWS/S3 secret access key (redacted in `Debug`).
    pub secret_access_key: String,
    /// Optional STS / temporary session token (`x-amz-security-token`, redacted in `Debug`).
    pub session_token: Option<String>,
    /// Optional key namespace prefix; leading/trailing `/` are normalized automatically.
    pub prefix: String,
    /// Use path-style URLs (`endpoint/bucket/key`, default `true` — works with R2,
    /// Hetzner, GCS S3-interop, MinIO). Set `false` for virtual-hosted-style
    /// (`bucket.endpoint/key`).
    pub path_style: bool,
    /// HTTP request timeout in seconds (default `30`).
    pub timeout_secs: u64,
    /// Maximum retries on transient `429`/`5xx`/transport failures (default `3`).
    pub max_retries: usize,
}

impl Default for S3ClientConfig {
    fn default() -> Self {
        Self {
            endpoint: String::new(),
            bucket: String::new(),
            region: "us-east-1".to_owned(),
            access_key_id: String::new(),
            secret_access_key: String::new(),
            session_token: None,
            prefix: String::new(),
            path_style: true,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            max_retries: DEFAULT_MAX_RETRIES,
        }
    }
}

impl fmt::Debug for S3ClientConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3ClientConfig")
            .field("endpoint", &self.endpoint)
            .field("bucket", &self.bucket)
            .field("region", &self.region)
            .field("access_key_id", &self.access_key_id)
            .field("secret_access_key", &"<redacted>")
            .field("session_token", &self.session_token.as_ref().map(|_| "<redacted>"))
            .field("prefix", &self.prefix)
            .field("path_style", &self.path_style)
            .field("timeout_secs", &self.timeout_secs)
            .field("max_retries", &self.max_retries)
            .finish()
    }
}

impl S3ClientConfig {
    /// Construct a new [`S3ClientConfig`] with production defaults (`path_style = true`,
    /// `timeout_secs = 30`, `max_retries = 3`).
    pub fn new(
        endpoint: impl Into<String>,
        bucket: impl Into<String>,
        region: impl Into<String>,
        access_key_id: impl Into<String>,
        secret_access_key: impl Into<String>,
    ) -> Self {
        Self {
            endpoint: endpoint.into(),
            bucket: bucket.into(),
            region: region.into(),
            access_key_id: access_key_id.into(),
            secret_access_key: secret_access_key.into(),
            ..Self::default()
        }
    }

    pub fn with_session_token(mut self, token: impl Into<String>) -> Self {
        self.session_token = Some(token.into());
        self
    }

    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    pub fn with_path_style(mut self, path_style: bool) -> Self {
        self.path_style = path_style;
        self
    }

    pub fn with_timeout_secs(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs;
        self
    }

    pub fn with_max_retries(mut self, max_retries: usize) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// Load S3 client configuration from environment variables.
    ///
    /// Recognized variables (in priority order):
    /// - Endpoint: `ETHLIGHT_S3_ENDPOINT`, `S3_ENDPOINT`, `AWS_ENDPOINT_URL_S3`, `AWS_ENDPOINT_URL`
    /// - Bucket: `ETHLIGHT_S3_BUCKET`, `S3_BUCKET`
    /// - Region: `ETHLIGHT_S3_REGION`, `S3_REGION`, `AWS_REGION`, `AWS_DEFAULT_REGION` (default `"us-east-1"`)
    /// - Access key: `ETHLIGHT_S3_ACCESS_KEY_ID`, `S3_ACCESS_KEY_ID`, `AWS_ACCESS_KEY_ID`
    /// - Secret key: `ETHLIGHT_S3_SECRET_ACCESS_KEY`, `S3_SECRET_ACCESS_KEY`, `AWS_SECRET_ACCESS_KEY`
    /// - Session token (optional): `ETHLIGHT_S3_SESSION_TOKEN`, `S3_SESSION_TOKEN`, `AWS_SESSION_TOKEN`
    /// - Prefix (optional): `ETHLIGHT_S3_PREFIX`, `S3_PREFIX`
    /// - Path style (optional bool): `ETHLIGHT_S3_PATH_STYLE`, `S3_PATH_STYLE` (default `true`)
    /// - Timeout secs (optional u64): `ETHLIGHT_S3_TIMEOUT_SECS`, `S3_TIMEOUT_SECS` (default `30`)
    /// - Max retries (optional usize): `ETHLIGHT_S3_MAX_RETRIES`, `S3_MAX_RETRIES` (default `3`)
    pub fn from_env() -> Result<Self, StoreError> {
        Self::from_env_with(|k| std::env::var(k).ok())
    }

    /// Testable variant of [`Self::from_env`] accepting a custom lookup function.
    pub fn from_env_with<F>(get: F) -> Result<Self, StoreError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let first_non_empty = |keys: &[&str]| -> Option<String> {
            keys.iter()
                .find_map(|k| get(k).map(|v| v.trim().to_owned()).filter(|v| !v.is_empty()))
        };

        let endpoint = first_non_empty(&[
            "ETHLIGHT_S3_ENDPOINT",
            "S3_ENDPOINT",
            "AWS_ENDPOINT_URL_S3",
            "AWS_ENDPOINT_URL",
        ])
        .ok_or_else(|| StoreError::Backend("missing S3 endpoint env var (ETHLIGHT_S3_ENDPOINT / S3_ENDPOINT)".into()))?;

        let bucket = first_non_empty(&["ETHLIGHT_S3_BUCKET", "S3_BUCKET"])
            .ok_or_else(|| StoreError::Backend("missing S3 bucket env var (ETHLIGHT_S3_BUCKET / S3_BUCKET)".into()))?;

        let region = first_non_empty(&[
            "ETHLIGHT_S3_REGION",
            "S3_REGION",
            "AWS_REGION",
            "AWS_DEFAULT_REGION",
        ])
        .unwrap_or_else(|| "us-east-1".to_owned());

        let access_key_id = first_non_empty(&[
            "ETHLIGHT_S3_ACCESS_KEY_ID",
            "S3_ACCESS_KEY_ID",
            "AWS_ACCESS_KEY_ID",
        ])
        .ok_or_else(|| {
            StoreError::Backend("missing S3 access key env var (ETHLIGHT_S3_ACCESS_KEY_ID / AWS_ACCESS_KEY_ID)".into())
        })?;

        let secret_access_key = first_non_empty(&[
            "ETHLIGHT_S3_SECRET_ACCESS_KEY",
            "S3_SECRET_ACCESS_KEY",
            "AWS_SECRET_ACCESS_KEY",
        ])
        .ok_or_else(|| {
            StoreError::Backend(
                "missing S3 secret key env var (ETHLIGHT_S3_SECRET_ACCESS_KEY / AWS_SECRET_ACCESS_KEY)".into(),
            )
        })?;

        let session_token = first_non_empty(&[
            "ETHLIGHT_S3_SESSION_TOKEN",
            "S3_SESSION_TOKEN",
            "AWS_SESSION_TOKEN",
        ]);

        let prefix = first_non_empty(&["ETHLIGHT_S3_PREFIX", "S3_PREFIX"]).unwrap_or_default();

        let path_style = match first_non_empty(&["ETHLIGHT_S3_PATH_STYLE", "S3_PATH_STYLE"]) {
            Some(v) => parse_env_bool(&v)?,
            None => true,
        };

        let timeout_secs = match first_non_empty(&["ETHLIGHT_S3_TIMEOUT_SECS", "S3_TIMEOUT_SECS"]) {
            Some(v) => v.parse::<u64>().map_err(|e| {
                StoreError::Backend(format!("invalid S3 timeout_secs '{v}': {e}"))
            })?,
            None => DEFAULT_TIMEOUT_SECS,
        };

        let max_retries = match first_non_empty(&["ETHLIGHT_S3_MAX_RETRIES", "S3_MAX_RETRIES"]) {
            Some(v) => v.parse::<usize>().map_err(|e| {
                StoreError::Backend(format!("invalid S3 max_retries '{v}': {e}"))
            })?,
            None => DEFAULT_MAX_RETRIES,
        };

        let cfg = Self {
            endpoint,
            bucket,
            region,
            access_key_id,
            secret_access_key,
            session_token,
            prefix,
            path_style,
            timeout_secs,
            max_retries,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate configuration parameters before opening an HTTP client.
    pub fn validate(&self) -> Result<(), StoreError> {
        let parsed = Url::parse(&self.endpoint)
            .map_err(|e| StoreError::Backend(format!("invalid S3 endpoint '{}': {e}", self.endpoint)))?;
        match parsed.scheme() {
            "http" | "https" => {}
            other => {
                return Err(StoreError::Backend(format!(
                    "unsupported S3 endpoint scheme '{other}' (expected http or https)"
                )));
            }
        }
        if parsed.host_str().is_none() {
            return Err(StoreError::Backend(format!(
                "S3 endpoint '{}' is missing a host",
                self.endpoint
            )));
        }
        if self.bucket.is_empty() || self.bucket.contains('/') {
            return Err(StoreError::Backend(format!(
                "invalid S3 bucket name '{}'",
                self.bucket
            )));
        }
        if self.region.is_empty() {
            return Err(StoreError::Backend("S3 region must not be empty".into()));
        }
        if self.access_key_id.is_empty() {
            return Err(StoreError::Backend("S3 access_key_id must not be empty".into()));
        }
        if self.secret_access_key.is_empty() {
            return Err(StoreError::Backend("S3 secret_access_key must not be empty".into()));
        }
        if self.timeout_secs == 0 {
            return Err(StoreError::Backend("S3 timeout_secs must be > 0".into()));
        }
        Ok(())
    }
}

fn parse_env_bool(raw: &str) -> Result<bool, StoreError> {
    match raw.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(StoreError::Backend(format!("invalid boolean env value '{raw}'"))),
    }
}

// ---------------------------------------------------------------------------
// AWS Signature Version 4 (pure, deterministic, testable)
// ---------------------------------------------------------------------------

/// Compute lowercase hex SHA-256 of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    if data.is_empty() {
        return EMPTY_PAYLOAD_SHA256.to_owned();
    }
    hex::encode(Sha256::digest(data))
}

/// Compute lowercase hex SHA-256 of a file on disk using streaming 64 KiB chunks.
pub fn sha256_file_hex(path: &Path) -> Result<(String, u64), StoreError> {
    let mut file = File::open(path)
        .map_err(|e| StoreError::Backend(format!("open {} for sha256: {e}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; STREAM_IO_CHUNK_BYTES];
    let mut total = 0u64;
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| StoreError::Backend(format!("read {} for sha256: {e}", path.display())))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    if total == 0 {
        Ok((EMPTY_PAYLOAD_SHA256.to_owned(), 0))
    } else {
        Ok((hex::encode(hasher.finalize()), total))
    }
}

/// Minimal pure-Rust RFC 1321 MD5 hasher for S3/R2 single-part `ETag` verification
/// on large (`> 1 MiB`) 412-after-retry self-commit recovery (zero extra dependencies).
struct Md5 {
    state: [u32; 4],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Md5 {
    fn new() -> Self {
        Self {
            state: [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress(state: &mut [u32; 4], block: &[u8; 64]) {
        const S: [u32; 64] = [
            7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
            5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
            4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
            6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
        ];
        const K: [u32; 64] = [
            0xd76a_a478, 0xe8c7_b756, 0x2420_70db, 0xc1bd_ceee,
            0xf57c_0faf, 0x4787_c62a, 0xa830_4613, 0xfd46_9501,
            0x6980_98d8, 0x8b44_f7af, 0xffff_5bb1, 0x895c_d7be,
            0x6b90_1122, 0xfd98_7193, 0xa679_438e, 0x49b4_0821,
            0xf61e_2562, 0xc040_b340, 0x265e_5a51, 0xe9b6_c7aa,
            0xd62f_105d, 0x0244_1453, 0xd8a1_e681, 0xe7d3_fbc8,
            0x21e1_cde6, 0xc337_07d6, 0xf4d5_0d87, 0x455a_14ed,
            0xa9e3_e905, 0xfcef_a3f8, 0x676f_02d9, 0x8d2a_4c8a,
            0xfffa_3942, 0x8771_f681, 0x6d9d_6122, 0xfde5_380c,
            0xa4be_ea44, 0x4bde_cfa9, 0xf6bb_4b60, 0xbebf_bc70,
            0x289b_7ec6, 0xeaa1_27fa, 0xd4ef_3085, 0x0488_1d05,
            0xd9d4_d039, 0xe6db_99e5, 0x1fa2_7cf8, 0xc4ac_5665,
            0xf429_2244, 0x432a_ff97, 0xab94_23a7, 0xfc93_a039,
            0x655b_59c3, 0x8f0c_cc92, 0xffef_f47d, 0x8584_5dd1,
            0x6fa8_7e4f, 0xfe2c_e6e0, 0xa301_4314, 0x4e08_11a1,
            0xf753_7e82, 0xbd3a_f235, 0x2ad7_d2bb, 0xeb86_d391,
        ];

        let mut m = [0u32; 16];
        for (i, word) in m.iter_mut().enumerate() {
            let o = i * 4;
            *word = u32::from_le_bytes([block[o], block[o + 1], block[o + 2], block[o + 3]]);
        }

        let [mut a, mut b, mut c, mut d] = *state;
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | (!b & d), i),
                16..=31 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let next_b = b.wrapping_add(
                a.wrapping_add(f)
                    .wrapping_add(K[i])
                    .wrapping_add(m[g])
                    .rotate_left(S[i]),
            );
            a = d;
            d = c;
            c = b;
            b = next_b;
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().expect("slice len >= 64");
            Self::compress(&mut self.state, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 16] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            Self::compress(&mut self.state, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_le_bytes());
        Self::compress(&mut self.state, &self.buf);

        let mut out = [0u8; 16];
        for (i, w) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Compute lowercase hex RFC 1321 MD5 of `data`.
pub fn md5_hex(data: &[u8]) -> String {
    let mut hasher = Md5::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

/// Compute lowercase hex RFC 1321 MD5 of a file on disk using streaming 64 KiB chunks.
pub fn md5_file_hex(path: &Path) -> Result<(String, u64), StoreError> {
    let mut file = File::open(path)
        .map_err(|e| StoreError::Backend(format!("open {} for md5: {e}", path.display())))?;
    let mut hasher = Md5::new();
    let mut buf = [0u8; STREAM_IO_CHUNK_BYTES];
    let mut total = 0u64;
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| StoreError::Backend(format!("read {} for md5: {e}", path.display())))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((hex::encode(hasher.finalize()), total))
}

fn etag_matches_md5(etag: &str, expected_md5_hex: &str) -> bool {
    let trimmed = etag.trim();
    if trimmed.starts_with("W/") || trimmed.starts_with("w/") {
        return false;
    }
    let unquoted = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(trimmed);
    unquoted.len() == 32 && unquoted.eq_ignore_ascii_case(expected_md5_hex)
}

/// AWS SigV4 RFC 3986 percent-encoding.
///
/// Leaves unreserved characters (`A-Z`, `a-z`, `0-9`, `-`, `_`, `.`, `~`) intact.
/// When `encode_slash` is `false`, `'/'` is also preserved (for canonical URI paths).
/// All other bytes are encoded as uppercase `%XX`.
pub fn aws_uri_encode(input: &str, encode_slash: bool) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        let unreserved = b.is_ascii_alphanumeric()
            || matches!(b, b'-' | b'_' | b'.' | b'~')
            || (!encode_slash && b == b'/');
        if unreserved {
            out.push(b as char);
        } else {
            const HEX: &[u8; 16] = b"0123456789ABCDEF";
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    out
}

/// Encode a canonical URI path (leading `'/'` enforced, `'/'` preserved).
pub fn encode_canonical_uri(path: &str) -> String {
    if path.is_empty() {
        return "/".to_owned();
    }
    let encoded = aws_uri_encode(path, false);
    if encoded.starts_with('/') {
        encoded
    } else {
        format!("/{encoded}")
    }
}

/// Encode and lexicographically sort query parameters per AWS SigV4.
pub fn encode_canonical_query(query: &[(&str, &str)]) -> String {
    if query.is_empty() {
        return String::new();
    }
    let mut pairs: Vec<(String, String)> = query
        .iter()
        .map(|(k, v)| (aws_uri_encode(k, true), aws_uri_encode(v, true)))
        .collect();
    pairs.sort();
    pairs
        .into_iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join("&")
}

/// Trim leading/trailing whitespace and collapse internal runs of whitespace to a single space.
fn normalize_header_value(val: &str) -> String {
    val.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut mac =
        HmacSha256::new_from_slice(key).expect("HMAC-SHA256 accepts keys of any length");
    mac.update(data);
    mac.finalize().into_bytes().into()
}

/// Output of [`sign_request`], containing both the outgoing HTTP headers and
/// intermediate canonical artifacts for deterministic verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedRequest {
    pub canonical_uri: String,
    pub canonical_query: String,
    pub canonical_request: String,
    pub string_to_sign: String,
    pub signed_headers: String,
    pub signature: String,
    pub authorization: String,
    pub amz_date: String,
    pub payload_sha256: String,
    /// Headers to attach to the outgoing HTTP request (excludes `host`, which HTTP
    /// clients derive from the request URL; includes `authorization`, `x-amz-date`,
    /// `x-amz-content-sha256`, and all caller-supplied extra headers).
    pub headers: Vec<(String, String)>,
}

/// Pure, deterministic AWS Signature Version 4 request signer.
///
/// - `method`: HTTP method (e.g., `"GET"`, `"PUT"`, `"HEAD"`, `"DELETE"`).
/// - `path`: Unencoded absolute path (e.g., `"/bucket/packs/00000001.pack"` or `"/test$file.text"`).
/// - `query`: Unencoded query key/value pairs.
/// - `host`: Canonical `Host` header value (including `:port` if non-default).
/// - `headers`: Additional headers to sign (e.g., `range`, `if-match`, `if-none-match`,
///   `x-amz-security-token`). Automatically adds `host`, `x-amz-date`, and `x-amz-content-sha256`.
/// - `payload_sha256`: Lowercase hex SHA-256 of the request body (`EMPTY_PAYLOAD_SHA256` if empty).
#[allow(clippy::too_many_arguments)]
pub fn sign_request(
    method: &str,
    path: &str,
    query: &[(&str, &str)],
    host: &str,
    headers: &[(&str, &str)],
    payload_sha256: &str,
    timestamp: DateTime<Utc>,
    region: &str,
    service: &str,
    access_key_id: &str,
    secret_access_key: &str,
) -> SignedRequest {
    let method_upper = method.to_ascii_uppercase();
    let canonical_uri = encode_canonical_uri(path);
    let canonical_query = encode_canonical_query(query);
    let amz_date = timestamp.format("%Y%m%dT%H%M%SZ").to_string();
    let date_stamp = timestamp.format("%Y%m%d").to_string();

    let mut header_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (k, v) in headers {
        let name = k.trim().to_ascii_lowercase();
        if name.is_empty() {
            continue;
        }
        header_map
            .entry(name)
            .or_default()
            .push(normalize_header_value(v));
    }

    // Ensure required SigV4 headers are single-valued and authoritative.
    header_map.insert("host".to_owned(), vec![normalize_header_value(host)]);
    header_map.insert("x-amz-date".to_owned(), vec![amz_date.clone()]);
    header_map.insert(
        "x-amz-content-sha256".to_owned(),
        vec![payload_sha256.to_owned()],
    );

    let mut canonical_headers = String::new();
    let mut signed_header_names = Vec::with_capacity(header_map.len());
    for (name, values) in &header_map {
        canonical_headers.push_str(name);
        canonical_headers.push(':');
        canonical_headers.push_str(&values.join(","));
        canonical_headers.push('\n');
        signed_header_names.push(name.as_str());
    }
    let signed_headers = signed_header_names.join(";");

    let canonical_request = format!(
        "{method_upper}\n{canonical_uri}\n{canonical_query}\n{canonical_headers}\n{signed_headers}\n{payload_sha256}"
    );

    let credential_scope = format!("{date_stamp}/{region}/{service}/aws4_request");
    let canonical_request_hash = sha256_hex(canonical_request.as_bytes());
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{amz_date}\n{credential_scope}\n{canonical_request_hash}"
    );

    let k_secret = format!("AWS4{secret_access_key}");
    let k_date = hmac_sha256(k_secret.as_bytes(), date_stamp.as_bytes());
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, service.as_bytes());
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    let signature = hex::encode(hmac_sha256(&k_signing, string_to_sign.as_bytes()));

    let authorization = format!(
        "AWS4-HMAC-SHA256 Credential={access_key_id}/{credential_scope}, SignedHeaders={signed_headers}, Signature={signature}"
    );

    let mut out_headers = Vec::with_capacity(header_map.len());
    for (name, values) in header_map {
        if name == "host" {
            continue;
        }
        out_headers.push((name, values.join(",")));
    }
    out_headers.push(("authorization".to_owned(), authorization.clone()));

    SignedRequest {
        canonical_uri,
        canonical_query,
        canonical_request,
        string_to_sign,
        signed_headers,
        signature,
        authorization,
        amz_date,
        payload_sha256: payload_sha256.to_owned(),
        headers: out_headers,
    }
}

// ---------------------------------------------------------------------------
// Key prefix normalization, URL construction, and Range header helpers
// ---------------------------------------------------------------------------

/// Normalize an optional namespace prefix by trimming all leading and trailing `/`.
pub fn normalize_prefix(prefix: &str) -> String {
    prefix.trim_matches('/').to_owned()
}

/// Join a namespace prefix (normalized automatically) with an object key, returning an
/// error if the resulting object key is empty.
pub fn resolve_object_key(prefix: &str, key: &str) -> Result<String, StoreError> {
    let norm_prefix = prefix.trim_matches('/');
    let trimmed_key = key.trim_start_matches('/');
    if trimmed_key.is_empty() {
        return Err(StoreError::Backend("object key must not be empty".into()));
    }
    if norm_prefix.is_empty() {
        Ok(trimmed_key.to_owned())
    } else {
        Ok(format!("{norm_prefix}/{trimmed_key}"))
    }
}

/// Resolved request target for an S3 object operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedTarget {
    /// Raw (unencoded) path passed into [`sign_request`].
    pub raw_path: String,
    /// Canonical percent-encoded path (matches `SignedRequest::canonical_uri`).
    pub canonical_uri: String,
    /// Canonical `Host` header value (includes `:port` only if non-default for scheme).
    pub host: String,
    /// Full HTTP/HTTPS request URL ready for `ureq`.
    pub url: String,
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decode percent-encoded bytes from a `url::Url` path so joining with an unencoded
/// bucket/key never double-encodes `%XX` sequences already present in the endpoint URL.
fn percent_decode_path(path: &str) -> Result<String, StoreError> {
    let bytes = path.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).map_err(|e| {
        StoreError::Backend(format!("S3 endpoint path contains invalid UTF-8 escape: {e}"))
    })
}

/// Construct the S3 request URL, `Host` header, and raw/canonical path for `key`.
pub fn build_target(
    endpoint: &Url,
    bucket: &str,
    normalized_prefix: &str,
    path_style: bool,
    key: &str,
) -> Result<ResolvedTarget, StoreError> {
    let full_key = resolve_object_key(normalized_prefix, key)?;
    let scheme = endpoint.scheme();
    let raw_host = endpoint
        .host_str()
        .ok_or_else(|| StoreError::Backend("S3 endpoint is missing a host".into()))?;
    let base_path = percent_decode_path(endpoint.path().trim_end_matches('/'))?;

    let (host_name, raw_path) = if path_style {
        (raw_host.to_owned(), format!("{base_path}/{bucket}/{full_key}"))
    } else {
        (format!("{bucket}.{raw_host}"), format!("{base_path}/{full_key}"))
    };

    // `Url::port()` returns `None` when the port is the scheme default (80/443),
    // and `Some(p)` only for non-default ports — matching SigV4 `Host` rules.
    let host = match endpoint.port() {
        Some(port) => format!("{host_name}:{port}"),
        None => host_name,
    };

    let canonical_uri = encode_canonical_uri(&raw_path);
    let url = format!("{scheme}://{host}{canonical_uri}");

    Ok(ResolvedTarget {
        raw_path,
        canonical_uri,
        host,
        url,
    })
}

/// Validate an HTTP `Content-Range` header on a `206 Partial Content` response,
/// ensuring it matches `bytes {expected_start}-{expected_end}/...`.
pub fn validate_content_range(
    header_val: &str,
    expected_start: u64,
    expected_end: u64,
) -> Result<(), StoreError> {
    let trimmed = header_val.trim();
    if trimmed.len() < 6 || !trimmed[..6].eq_ignore_ascii_case("bytes ") {
        return Err(StoreError::Backend(format!(
            "invalid Content-Range header '{header_val}' (expected 'bytes {expected_start}-{expected_end}/...')"
        )));
    }
    let rest = trimmed[6..].trim_start();
    let (range_part, _total_part) = rest.split_once('/').ok_or_else(|| {
        StoreError::Backend(format!(
            "invalid Content-Range header '{header_val}' (missing '/')"
        ))
    })?;
    let (start_str, end_str) = range_part.trim().split_once('-').ok_or_else(|| {
        StoreError::Backend(format!(
            "invalid Content-Range header '{header_val}' (missing '-')"
        ))
    })?;
    let actual_start = start_str.trim().parse::<u64>().map_err(|_| {
        StoreError::Backend(format!("invalid Content-Range start in '{header_val}'"))
    })?;
    let actual_end = end_str.trim().parse::<u64>().map_err(|_| {
        StoreError::Backend(format!("invalid Content-Range end in '{header_val}'"))
    })?;
    if actual_start != expected_start || actual_end != expected_end {
        return Err(StoreError::Backend(format!(
            "Content-Range mismatch: got bytes {actual_start}-{actual_end}, expected bytes {expected_start}-{expected_end}"
        )));
    }
    Ok(())
}

/// Format an inclusive HTTP `Range: bytes=start-end` header for `offset..offset + len`,
/// rejecting `len == 0` or `u64` / `usize` overflow.
pub fn format_range_header(offset: u64, len: u64) -> Result<String, StoreError> {
    if len == 0 {
        return Err(StoreError::Backend("range length must be > 0".into()));
    }
    let _ = usize::try_from(len).map_err(|_| {
        StoreError::Backend(format!("range length {len} exceeds platform usize"))
    })?;
    let end = offset.checked_add(len - 1).ok_or_else(|| {
        StoreError::Backend(format!(
            "byte range overflow: offset={offset}, len={len}"
        ))
    })?;
    Ok(format!("bytes={offset}-{end}"))
}

// ---------------------------------------------------------------------------
// HTTP status / retry classification
// ---------------------------------------------------------------------------

/// High-level operation type for HTTP status code mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum S3Op {
    Get,
    GetRange,
    Put,
    PutConditional,
    Delete,
    Head,
}

/// Decision produced by inspecting an HTTP status code for an [`S3Op`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatusDisposition {
    /// Request succeeded.
    Ok,
    /// Transient HTTP failure (`429`, `408`, `5xx`); retry if attempts remain.
    Retryable(String),
    /// Terminal non-retryable error.
    Fatal(StoreError),
}

/// Returns `true` for HTTP status codes that warrant bounded exponential retry.
pub fn is_retryable_status(status: u16) -> bool {
    status == 429 || status == 408 || (500..=599).contains(&status)
}

/// Map an HTTP status code for a given [`S3Op`] into a [`StatusDisposition`].
pub fn classify_http_status(
    op: S3Op,
    key: &str,
    status: u16,
    snippet: &str,
) -> StatusDisposition {
    let detail = if snippet.is_empty() {
        format!("HTTP {status} for {key}")
    } else {
        format!("HTTP {status} for {key}: {snippet}")
    };

    match op {
        S3Op::Get => match status {
            200 => StatusDisposition::Ok,
            404 => StatusDisposition::Fatal(StoreError::NotFound(key.to_owned())),
            s if is_retryable_status(s) => StatusDisposition::Retryable(detail),
            _ => StatusDisposition::Fatal(StoreError::Backend(detail)),
        },
        S3Op::GetRange => match status {
            206 => StatusDisposition::Ok,
            200 => StatusDisposition::Fatal(StoreError::Backend(format!(
                "server returned 200 OK instead of 206 Partial Content for range GET on {key}"
            ))),
            404 => StatusDisposition::Fatal(StoreError::NotFound(key.to_owned())),
            416 => StatusDisposition::Fatal(StoreError::Backend(format!(
                "range not satisfiable (HTTP 416) for {key}"
            ))),
            s if is_retryable_status(s) => StatusDisposition::Retryable(detail),
            _ => StatusDisposition::Fatal(StoreError::Backend(detail)),
        },
        S3Op::Put => match status {
            200 | 201 | 204 => StatusDisposition::Ok,
            s if is_retryable_status(s) => StatusDisposition::Retryable(detail),
            _ => StatusDisposition::Fatal(StoreError::Backend(detail)),
        },
        S3Op::PutConditional => match status {
            200 | 201 | 204 => StatusDisposition::Ok,
            // Never retry or swallow CAS fencing rejections!
            412 | 409 => StatusDisposition::Fatal(StoreError::PreconditionFailed(detail)),
            s if is_retryable_status(s) => StatusDisposition::Retryable(detail),
            _ => StatusDisposition::Fatal(StoreError::Backend(detail)),
        },
        S3Op::Delete => match status {
            200 | 204 | 404 => StatusDisposition::Ok,
            s if is_retryable_status(s) => StatusDisposition::Retryable(detail),
            _ => StatusDisposition::Fatal(StoreError::Backend(detail)),
        },
        S3Op::Head => match status {
            200 => StatusDisposition::Ok,
            404 => StatusDisposition::Fatal(StoreError::NotFound(key.to_owned())),
            s if is_retryable_status(s) => StatusDisposition::Retryable(detail),
            _ => StatusDisposition::Fatal(StoreError::Backend(detail)),
        },
    }
}

fn is_retryable_transport_error(err: &ureq::Error) -> bool {
    matches!(
        err,
        ureq::Error::Io(_)
            | ureq::Error::Timeout(_)
            | ureq::Error::ConnectionFailed
            | ureq::Error::HostNotFound
            | ureq::Error::Protocol(_)
    )
}

fn compute_backoff(base: Duration, attempt: usize, retry_after_secs: Option<u64>) -> Duration {
    if let Some(secs) = retry_after_secs {
        return Duration::from_secs(secs).min(MAX_RETRY_BACKOFF);
    }
    let mult = 1u32.checked_shl(attempt.min(10) as u32).unwrap_or(1024);
    base.saturating_mul(mult).min(MAX_RETRY_BACKOFF)
}

fn header_str(resp: &ureq::http::Response<ureq::Body>, name: &str) -> Option<String> {
    resp.headers()
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_owned())
}

fn read_error_snippet(resp: &mut ureq::http::Response<ureq::Body>) -> String {
    match resp
        .body_mut()
        .with_config()
        .limit(MAX_ERROR_SNIPPET_BYTES)
        .read_to_vec()
    {
        Ok(bytes) => String::from_utf8_lossy(&bytes).trim().to_owned(),
        Err(_) => String::new(),
    }
}

// ---------------------------------------------------------------------------
// S3ObjectStore
// ---------------------------------------------------------------------------

/// Production zero-SDK AWS SigV4 HTTP [`ObjectStore`] implementation.
pub struct S3ObjectStore {
    config: S3ClientConfig,
    endpoint: Url,
    normalized_prefix: String,
    agent: ureq::Agent,
    retry_base_delay: Duration,
    gets: AtomicU64,
    puts: AtomicU64,
    errors: AtomicU64,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<S3ObjectStore>();
};

impl fmt::Debug for S3ObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3ObjectStore")
            .field("config", &self.config)
            .field("normalized_prefix", &self.normalized_prefix)
            .finish()
    }
}

impl S3ObjectStore {
    /// Build a new [`S3ObjectStore`] from a validated [`S3ClientConfig`].
    pub fn new(config: S3ClientConfig) -> Result<Self, StoreError> {
        config.validate()?;
        let endpoint = Url::parse(&config.endpoint)
            .map_err(|e| StoreError::Backend(format!("invalid S3 endpoint: {e}")))?;
        let normalized_prefix = normalize_prefix(&config.prefix);
        let connect_timeout = Duration::from_secs(10.min(config.timeout_secs));
        let recv_resp_timeout = Duration::from_secs(config.timeout_secs);
        let default_body_timeout = compute_body_timeout(config.timeout_secs, 0);
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .max_redirects(0)
            .accept_encoding(ureq::config::AutoHeaderValue::None)
            .timeout_global(None)
            .timeout_connect(Some(connect_timeout))
            .timeout_recv_response(Some(recv_resp_timeout))
            .timeout_send_body(Some(default_body_timeout))
            .timeout_recv_body(Some(default_body_timeout))
            .build()
            .into();

        Ok(Self {
            config,
            endpoint,
            normalized_prefix,
            agent,
            retry_base_delay: DEFAULT_RETRY_BASE_DELAY,
            gets: AtomicU64::new(0),
            puts: AtomicU64::new(0),
            errors: AtomicU64::new(0),
        })
    }

    /// Construct directly from environment variables (see [`S3ClientConfig::from_env`]).
    pub fn from_env() -> Result<Self, StoreError> {
        Self::new(S3ClientConfig::from_env()?)
    }

    #[cfg(test)]
    fn with_agent(config: S3ClientConfig, agent: ureq::Agent) -> Result<Self, StoreError> {
        config.validate()?;
        let endpoint = Url::parse(&config.endpoint)
            .map_err(|e| StoreError::Backend(format!("invalid S3 endpoint: {e}")))?;
        let normalized_prefix = normalize_prefix(&config.prefix);
        Ok(Self {
            config,
            endpoint,
            normalized_prefix,
            agent,
            retry_base_delay: Duration::ZERO,
            gets: AtomicU64::new(0),
            puts: AtomicU64::new(0),
            errors: AtomicU64::new(0),
        })
    }

    /// Override the base retry backoff duration (useful for fast tests or custom tuning).
    pub fn with_retry_base_delay(mut self, delay: Duration) -> Self {
        self.retry_base_delay = delay;
        self
    }

    /// Borrow the underlying [`S3ClientConfig`].
    pub fn config(&self) -> &S3ClientConfig {
        &self.config
    }

    /// Probe that this S3 backend genuinely enforces `If-None-Match: *` conditional PUTs.
    ///
    /// Uploads a tiny unique probe object twice with `If-None-Match: *` (expecting `Ok`
    /// then `Err(StoreError::PreconditionFailed)`), then deletes the probe object.
    /// Returns an error if the backend silently ignores conditional headers.
    pub fn probe_conditional_put(&self) -> Result<(), StoreError> {
        static PROBE_SEQ: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id();
        let seq = PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut h = Sha256::new();
        h.update(nanos.to_le_bytes());
        h.update(pid.to_le_bytes());
        h.update(seq.to_le_bytes());
        let suffix = hex::encode(h.finalize());
        let probe_key = format!("_ethlight_cas_probe_{}", &suffix[..16]);

        self.put_conditional(&probe_key, b"probe".to_vec(), None)?;
        let second = self.put_conditional(&probe_key, b"probe2".to_vec(), None);
        let cleanup = self.delete_object(&probe_key);

        match second {
            Err(StoreError::PreconditionFailed(_)) => {
                if let Err(e) = cleanup {
                    warn!(key = %probe_key, error = %e, "failed to delete CAS probe object");
                }
                Ok(())
            }
            Ok(_) => Err(StoreError::Backend(
                "S3 backend ignored If-None-Match: * conditional PUT (CAS fencing unsupported)"
                    .into(),
            )),
            Err(e) => Err(e),
        }
    }

    /// Resolve the HTTP target URL, `Host`, and paths for `key`.
    pub fn resolve_target(&self, key: &str) -> Result<ResolvedTarget, StoreError> {
        build_target(
            &self.endpoint,
            &self.config.bucket,
            &self.normalized_prefix,
            self.config.path_style,
            key,
        )
    }

    fn sign_for_target(
        &self,
        method: &str,
        target: &ResolvedTarget,
        extra_headers: &[(&str, &str)],
        payload_sha256: &str,
    ) -> SignedRequest {
        let mut all_headers: Vec<(&str, &str)> = Vec::with_capacity(extra_headers.len() + 1);
        all_headers.extend_from_slice(extra_headers);
        if let Some(ref token) = self.config.session_token {
            all_headers.push(("x-amz-security-token", token.as_str()));
        }
        sign_request(
            method,
            &target.raw_path,
            &[],
            &target.host,
            &all_headers,
            payload_sha256,
            Utc::now(),
            &self.config.region,
            S3_SERVICE,
            &self.config.access_key_id,
            &self.config.secret_access_key,
        )
    }

    fn execute_with_retry<T, F>(
        &self,
        op: S3Op,
        key: &str,
        attempt_fn: F,
    ) -> Result<T, StoreError>
    where
        F: FnMut() -> Result<T, AttemptError>,
    {
        let mut retried = false;
        self.execute_with_retry_tracking(op, key, &mut retried, attempt_fn)
    }

    fn execute_with_retry_tracking<T, F>(
        &self,
        op: S3Op,
        key: &str,
        retried: &mut bool,
        mut attempt_fn: F,
    ) -> Result<T, StoreError>
    where
        F: FnMut() -> Result<T, AttemptError>,
    {
        let max_attempts = self.config.max_retries.saturating_add(1);
        for attempt in 0..max_attempts {
            match attempt_fn() {
                Ok(v) => return Ok(v),
                Err(AttemptError::Fatal(e)) => {
                    if matches!(e, StoreError::Backend(_)) {
                        self.errors.fetch_add(1, Ordering::Relaxed);
                    }
                    return Err(e);
                }
                Err(AttemptError::Retryable {
                    message,
                    retry_after_secs,
                }) => {
                    if attempt + 1 >= max_attempts {
                        self.errors.fetch_add(1, Ordering::Relaxed);
                        warn!(?op, key, attempts = max_attempts, error = %message, "S3 request exhausted retries");
                        return Err(StoreError::Backend(format!(
                            "S3 {op:?} failed after {max_attempts} attempt(s): {message}"
                        )));
                    }
                    *retried = true;
                    let delay = compute_backoff(self.retry_base_delay, attempt, retry_after_secs);
                    debug!(
                        ?op,
                        key,
                        attempt = attempt + 1,
                        delay_ms = delay.as_millis() as u64,
                        error = %message,
                        "retrying transient S3 error"
                    );
                    if !delay.is_zero() {
                        std::thread::sleep(delay);
                    }
                }
            }
        }
        unreachable!("max_attempts is always >= 1")
    }

    fn send_without_body(
        &self,
        method: &str,
        target: &ResolvedTarget,
        signed: &SignedRequest,
        recv_body_timeout: Option<Duration>,
    ) -> Result<ureq::http::Response<ureq::Body>, AttemptError> {
        let mut req = match method {
            "GET" => self.agent.get(&target.url),
            "HEAD" => self.agent.head(&target.url),
            "DELETE" => self.agent.delete(&target.url),
            other => {
                return Err(AttemptError::Fatal(StoreError::Backend(format!(
                    "unsupported bodyless HTTP method {other}"
                ))));
            }
        };
        if let Some(dur) = recv_body_timeout {
            req = req.config().timeout_recv_body(Some(dur)).build();
        }
        for (k, v) in &signed.headers {
            req = req.header(k.as_str(), v.as_str());
        }
        req.call().map_err(map_ureq_error)
    }

    fn send_put(
        &self,
        target: &ResolvedTarget,
        signed: &SignedRequest,
        body: &[u8],
    ) -> Result<ureq::http::Response<ureq::Body>, AttemptError> {
        let send_timeout = compute_body_timeout(self.config.timeout_secs, body.len() as u64);
        let recv_timeout = compute_body_timeout(self.config.timeout_secs, 0);
        let mut req = self
            .agent
            .put(&target.url)
            .config()
            .timeout_send_body(Some(send_timeout))
            .timeout_recv_body(Some(recv_timeout))
            .build();
        for (k, v) in &signed.headers {
            req = req.header(k.as_str(), v.as_str());
        }
        req.send(body).map_err(map_ureq_error)
    }

    fn send_put_file(
        &self,
        target: &ResolvedTarget,
        signed: &SignedRequest,
        src: &Path,
        file_len: u64,
    ) -> Result<ureq::http::Response<ureq::Body>, AttemptError> {
        let file = File::open(src).map_err(|e| {
            AttemptError::Fatal(StoreError::Backend(format!(
                "open {} for PUT: {e}",
                src.display()
            )))
        })?;
        let send_timeout = compute_body_timeout(self.config.timeout_secs, file_len);
        let recv_timeout = compute_body_timeout(self.config.timeout_secs, 0);
        let mut req = self
            .agent
            .put(&target.url)
            .config()
            .timeout_send_body(Some(send_timeout))
            .timeout_recv_body(Some(recv_timeout))
            .build();
        for (k, v) in &signed.headers {
            req = req.header(k.as_str(), v.as_str());
        }
        req.send(file).map_err(map_ureq_error)
    }

    fn head_metadata(&self, key: &str) -> Result<(u64, String), StoreError> {
        let target = self.resolve_target(key)?;
        self.execute_with_retry(S3Op::Head, key, || {
            let signed = self.sign_for_target("HEAD", &target, &[], EMPTY_PAYLOAD_SHA256);
            let mut resp = self.send_without_body("HEAD", &target, &signed, None)?;
            check_status(S3Op::Head, key, &mut resp)?;

            let len_str = header_str(&resp, "content-length").ok_or_else(|| {
                AttemptError::Fatal(StoreError::Backend(format!(
                    "HEAD {key} missing Content-Length header"
                )))
            })?;
            let len = len_str.parse::<u64>().map_err(|e| {
                AttemptError::Fatal(StoreError::Backend(format!(
                    "HEAD {key} invalid Content-Length '{len_str}': {e}"
                )))
            })?;
            let etag = header_str(&resp, "etag").unwrap_or_default();
            Ok((len, etag))
        })
    }

    fn execute_put(
        &self,
        key: &str,
        payload: PutPayload<'_>,
        payload_sha256: &str,
        cond: PutCondition<'_>,
    ) -> Result<String, StoreError> {
        self.puts.fetch_add(1, Ordering::Relaxed);
        let target = self.resolve_target(key)?;
        let (op, cond_header) = match cond {
            PutCondition::Unconditional => (S3Op::Put, None),
            PutCondition::IfNoneMatch => (S3Op::PutConditional, Some(("if-none-match", "*"))),
            PutCondition::IfMatch(etag) => (S3Op::PutConditional, Some(("if-match", etag))),
        };

        let mut retried = false;
        let res = self.execute_with_retry_tracking(op, key, &mut retried, || {
            let extra_buf: [(&str, &str); 1];
            let extra: &[(&str, &str)] = match cond_header {
                Some(h) => {
                    extra_buf = [h];
                    &extra_buf
                }
                None => &[],
            };
            let signed = self.sign_for_target("PUT", &target, extra, payload_sha256);
            let mut resp = match payload {
                PutPayload::Bytes(b) => self.send_put(&target, &signed, b)?,
                PutPayload::File(path, len) => self.send_put_file(&target, &signed, path, len)?,
            };
            check_status(op, key, &mut resp)?;
            header_str(&resp, "etag")
                .filter(|e| !e.is_empty())
                .ok_or_else(|| {
                    AttemptError::Fatal(StoreError::Backend(
                        "S3 PUT response missing ETag".into(),
                    ))
                })
        });

        match res {
            Err(StoreError::PreconditionFailed(ref detail))
                if retried && matches!(cond, PutCondition::IfNoneMatch) =>
            {
                self.verify_landed_if_none_match(key, payload, detail)
            }
            other => other,
        }
    }

    fn verify_landed_if_none_match(
        &self,
        key: &str,
        payload: PutPayload<'_>,
        orig_detail: &str,
    ) -> Result<String, StoreError> {
        let local_len = payload.len();
        if local_len <= SELF_COMMIT_GET_COMPARE_MAX_BYTES {
            let remote = self.get_object(key).map_err(|e| {
                StoreError::Backend(format!(
                    "conditional PUT 412 after retry on {key} ({orig_detail}); GET verification failed: {e}"
                ))
            })?;
            let matches = match payload {
                PutPayload::Bytes(b) => remote.bytes == b,
                PutPayload::File(path, _) => {
                    let local_bytes = std::fs::read(path).map_err(|e| {
                        StoreError::Backend(format!(
                            "read {} to verify landed PUT for {key}: {e}",
                            path.display()
                        ))
                    })?;
                    remote.bytes == local_bytes
                }
            };
            if matches {
                if remote.etag.is_empty() {
                    return Err(StoreError::Backend(format!(
                        "landed PUT verified for {key} but GET response missing ETag"
                    )));
                }
                debug!(
                    key,
                    etag = %remote.etag,
                    "recovered landed If-None-Match PUT after transient retry"
                );
                return Ok(remote.etag);
            }
            return Err(StoreError::PreconditionFailed(format!(
                "{orig_detail} (remote object bytes differ from local payload)"
            )));
        }

        // Large payload (> 1 MiB): verify via HEAD Content-Length + RFC 1321 MD5 ETag
        // so recovering a 1 GiB pack/checkpoint costs zero download bandwidth.
        let local_md5 = match payload {
            PutPayload::Bytes(b) => md5_hex(b),
            PutPayload::File(path, _) => {
                let (digest, actual_len) = md5_file_hex(path)?;
                if actual_len != local_len {
                    return Err(StoreError::Backend(format!(
                        "file {} changed size during PUT verification ({local_len} -> {actual_len})",
                        path.display()
                    )));
                }
                digest
            }
        };
        let (remote_len, remote_etag) = self.head_metadata(key).map_err(|e| {
            StoreError::Backend(format!(
                "conditional PUT 412 after retry on {key} ({orig_detail}); HEAD verification failed: {e}"
            ))
        })?;
        if remote_len == local_len && etag_matches_md5(&remote_etag, &local_md5) {
            debug!(
                key,
                etag = %remote_etag,
                len = remote_len,
                "recovered landed large If-None-Match PUT via HEAD MD5 ETag"
            );
            return Ok(remote_etag);
        }
        Err(StoreError::PreconditionFailed(format!(
            "{orig_detail} (remote HEAD len={remote_len} etag={remote_etag} did not match local len={local_len} md5={local_md5})"
        )))
    }
}

#[derive(Clone, Copy)]
enum PutPayload<'a> {
    Bytes(&'a [u8]),
    File(&'a Path, u64),
}

impl PutPayload<'_> {
    fn len(&self) -> u64 {
        match self {
            PutPayload::Bytes(b) => b.len() as u64,
            PutPayload::File(_, len) => *len,
        }
    }
}

#[derive(Clone, Copy)]
enum PutCondition<'a> {
    Unconditional,
    IfNoneMatch,
    IfMatch(&'a str),
}

enum AttemptError {
    Retryable {
        message: String,
        retry_after_secs: Option<u64>,
    },
    Fatal(StoreError),
}

fn map_ureq_error(err: ureq::Error) -> AttemptError {
    if is_retryable_transport_error(&err) {
        AttemptError::Retryable {
            message: err.to_string(),
            retry_after_secs: None,
        }
    } else {
        AttemptError::Fatal(StoreError::Backend(err.to_string()))
    }
}

fn check_status(
    op: S3Op,
    key: &str,
    resp: &mut ureq::http::Response<ureq::Body>,
) -> Result<(), AttemptError> {
    let status = resp.status().as_u16();
    let snippet = match (op, status) {
        (S3Op::Get | S3Op::Head, 200)
        | (S3Op::GetRange, 206 | 200)
        | (S3Op::Put | S3Op::PutConditional, 200 | 201 | 204)
        | (S3Op::Delete, 200 | 204 | 404) => String::new(),
        (_, 404) => String::new(),
        _ => read_error_snippet(resp),
    };
    let retry_after = header_str(resp, "retry-after").and_then(|v| v.parse::<u64>().ok());

    match classify_http_status(op, key, status, &snippet) {
        StatusDisposition::Ok => Ok(()),
        StatusDisposition::Retryable(message) => Err(AttemptError::Retryable {
            message,
            retry_after_secs: retry_after,
        }),
        StatusDisposition::Fatal(err) => Err(AttemptError::Fatal(err)),
    }
}

impl ObjectStore for S3ObjectStore {
    fn get_object(&self, key: &str) -> Result<ObjectBytes, StoreError> {
        self.gets.fetch_add(1, Ordering::Relaxed);
        let target = self.resolve_target(key)?;
        let recv_timeout = compute_full_get_body_timeout(self.config.timeout_secs);
        self.execute_with_retry(S3Op::Get, key, || {
            let signed = self.sign_for_target("GET", &target, &[], EMPTY_PAYLOAD_SHA256);
            let mut resp = self.send_without_body("GET", &target, &signed, Some(recv_timeout))?;
            check_status(S3Op::Get, key, &mut resp)?;

            let etag = header_str(&resp, "etag").unwrap_or_default();
            let bytes = resp
                .body_mut()
                .with_config()
                .limit(MAX_OBJECT_BODY_BYTES)
                .read_to_vec()
                .map_err(map_ureq_error)?;
            Ok(ObjectBytes { bytes, etag })
        })
    }

    fn get_range(&self, key: &str, offset: u64, len: u64) -> Result<Vec<u8>, StoreError> {
        self.gets.fetch_add(1, Ordering::Relaxed);
        // Validate key resolution even for zero-length reads.
        let target = self.resolve_target(key)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let range_header = format_range_header(offset, len)?;
        let expected_len = len as usize;
        let expected_end = offset + len - 1;
        let recv_timeout = compute_body_timeout(self.config.timeout_secs, len);

        self.execute_with_retry(S3Op::GetRange, key, || {
            let extra = [("range", range_header.as_str())];
            let signed = self.sign_for_target("GET", &target, &extra, EMPTY_PAYLOAD_SHA256);
            let mut resp = self.send_without_body("GET", &target, &signed, Some(recv_timeout))?;
            check_status(S3Op::GetRange, key, &mut resp)?;

            if let Some(cr) = header_str(&resp, "content-range") {
                validate_content_range(&cr, offset, expected_end).map_err(AttemptError::Fatal)?;
            }

            let bytes = match resp
                .body_mut()
                .with_config()
                .limit(len)
                .read_to_vec()
            {
                Ok(b) => b,
                Err(ureq::Error::BodyExceedsLimit(_)) => {
                    return Err(AttemptError::Fatal(StoreError::Backend(format!(
                        "range response exceeded requested length {len} for {key}"
                    ))));
                }
                Err(e) => return Err(map_ureq_error(e)),
            };

            if bytes.len() != expected_len {
                return Err(AttemptError::Fatal(StoreError::Backend(format!(
                    "range response length mismatch for {key}: expected {expected_len}, got {}",
                    bytes.len()
                ))));
            }
            Ok(bytes)
        })
    }

    fn put_object(&self, key: &str, body: Vec<u8>) -> Result<String, StoreError> {
        let payload_sha256 = sha256_hex(&body);
        self.execute_put(key, PutPayload::Bytes(&body), &payload_sha256, PutCondition::Unconditional)
    }

    fn put_conditional(
        &self,
        key: &str,
        body: Vec<u8>,
        if_match: Option<&str>,
    ) -> Result<String, StoreError> {
        let payload_sha256 = sha256_hex(&body);
        let cond = match if_match {
            None => PutCondition::IfNoneMatch,
            Some(etag) => PutCondition::IfMatch(etag),
        };
        self.execute_put(key, PutPayload::Bytes(&body), &payload_sha256, cond)
    }

    fn delete_object(&self, key: &str) -> Result<(), StoreError> {
        let target = self.resolve_target(key)?;
        self.execute_with_retry(S3Op::Delete, key, || {
            let signed = self.sign_for_target("DELETE", &target, &[], EMPTY_PAYLOAD_SHA256);
            let mut resp = self.send_without_body("DELETE", &target, &signed, None)?;
            check_status(S3Op::Delete, key, &mut resp)?;
            Ok(())
        })
    }

    fn head_len(&self, key: &str) -> Result<u64, StoreError> {
        self.head_metadata(key).map(|(len, _)| len)
    }

    fn get_object_to_file(&self, key: &str, dest: &Path) -> Result<String, StoreError> {
        self.gets.fetch_add(1, Ordering::Relaxed);
        let target = self.resolve_target(key)?;
        let recv_timeout = compute_full_get_body_timeout(self.config.timeout_secs);
        self.execute_with_retry(S3Op::Get, key, || {
            let signed = self.sign_for_target("GET", &target, &[], EMPTY_PAYLOAD_SHA256);
            let mut resp = self.send_without_body("GET", &target, &signed, Some(recv_timeout))?;
            check_status(S3Op::Get, key, &mut resp)?;

            let etag = header_str(&resp, "etag").unwrap_or_default();
            let expected_len = header_str(&resp, "content-length").and_then(|v| v.parse::<u64>().ok());

            let file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(dest)
                .map_err(|e| {
                    AttemptError::Fatal(StoreError::Backend(format!(
                        "create {} for streaming GET: {e}",
                        dest.display()
                    )))
                })?;
            let mut writer = BufWriter::with_capacity(STREAM_IO_CHUNK_BYTES, file);
            let mut reader = resp.into_body().into_reader();
            let mut buf = [0u8; STREAM_IO_CHUNK_BYTES];
            let mut written = 0u64;
            loop {
                let n = match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(e) => {
                        return Err(AttemptError::Retryable {
                            message: format!("stream read {key}: {e}"),
                            retry_after_secs: None,
                        });
                    }
                };
                written = written.saturating_add(n as u64);
                if written > MAX_STREAM_OBJECT_BYTES {
                    return Err(AttemptError::Fatal(StoreError::Backend(format!(
                        "streaming GET {key} exceeded {MAX_STREAM_OBJECT_BYTES} bytes"
                    ))));
                }
                writer.write_all(&buf[..n]).map_err(|e| {
                    AttemptError::Fatal(StoreError::Backend(format!(
                        "write {}: {e}",
                        dest.display()
                    )))
                })?;
            }
            writer.flush().map_err(|e| {
                AttemptError::Fatal(StoreError::Backend(format!(
                    "flush {}: {e}",
                    dest.display()
                )))
            })?;
            if let Some(exp) = expected_len {
                if written != exp {
                    return Err(AttemptError::Retryable {
                        message: format!(
                            "truncated stream GET {key}: got {written} bytes, expected {exp}"
                        ),
                        retry_after_secs: None,
                    });
                }
            }
            Ok(etag)
        })
    }

    fn put_object_from_file(&self, key: &str, src: &Path) -> Result<String, StoreError> {
        let (payload_sha256, file_len) = sha256_file_hex(src)?;
        self.execute_put(
            key,
            PutPayload::File(src, file_len),
            &payload_sha256,
            PutCondition::Unconditional,
        )
    }

    fn put_conditional_from_file(
        &self,
        key: &str,
        src: &Path,
        if_match: Option<&str>,
    ) -> Result<String, StoreError> {
        let (payload_sha256, file_len) = sha256_file_hex(src)?;
        let cond = match if_match {
            None => PutCondition::IfNoneMatch,
            Some(etag) => PutCondition::IfMatch(etag),
        };
        self.execute_put(key, PutPayload::File(src, file_len), &payload_sha256, cond)
    }

    fn stats(&self) -> (u64, u64, u64) {
        (
            self.gets.load(Ordering::Relaxed),
            self.puts.load(Ordering::Relaxed),
            self.errors.load(Ordering::Relaxed),
        )
    }
}

// ---------------------------------------------------------------------------
// Offline Unit & Loopback Mock-Server Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::Read;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    fn aws_test_timestamp() -> DateTime<Utc> {
        DateTime::parse_from_rfc3339("2013-05-24T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc)
    }

    /// Official AWS S3 SigV4 test vector 1: GET Object with `Range` header.
    /// Source: AWS S3 API Reference — "Example: GET Object" (SigV4).
    #[test]
    fn sigv4_official_aws_s3_get_object_vector() {
        let signed = sign_request(
            "GET",
            "/test.txt",
            &[],
            "examplebucket.s3.amazonaws.com",
            &[("Range", "bytes=0-9")],
            EMPTY_PAYLOAD_SHA256,
            aws_test_timestamp(),
            "us-east-1",
            "s3",
            "AKIAIOSFODNN7EXAMPLE",
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        );

        let expected_canonical = concat!(
            "GET\n",
            "/test.txt\n",
            "\n",
            "host:examplebucket.s3.amazonaws.com\n",
            "range:bytes=0-9\n",
            "x-amz-content-sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\n",
            "x-amz-date:20130524T000000Z\n",
            "\n",
            "host;range;x-amz-content-sha256;x-amz-date\n",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(signed.canonical_request, expected_canonical);

        let expected_sts = concat!(
            "AWS4-HMAC-SHA256\n",
            "20130524T000000Z\n",
            "20130524/us-east-1/s3/aws4_request\n",
            "7344ae5b7ee6c3e7e6b0fe0640412a37625d1fbfff95c48bbb2dc43964946972"
        );
        assert_eq!(signed.string_to_sign, expected_sts);

        let expected_sig = "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41";
        assert_eq!(signed.signature, expected_sig);
        assert_eq!(
            signed.authorization,
            format!(
                "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, Signature={expected_sig}"
            )
        );
    }

    /// Official AWS S3 SigV4 test vector 2: PUT Object with `$` special-character URI encoding
    /// and non-empty payload.
    #[test]
    fn sigv4_official_aws_s3_put_object_vector() {
        let payload_hash = sha256_hex(b"Welcome to Amazon S3.");
        assert_eq!(
            payload_hash,
            "44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072"
        );

        let signed = sign_request(
            "PUT",
            "/test$file.text",
            &[],
            "examplebucket.s3.amazonaws.com",
            &[
                ("Date", "Fri, 24 May 2013 00:00:00 GMT"),
                ("x-amz-storage-class", "REDUCED_REDUNDANCY"),
            ],
            &payload_hash,
            aws_test_timestamp(),
            "us-east-1",
            "s3",
            "AKIAIOSFODNN7EXAMPLE",
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        );

        let expected_canonical = concat!(
            "PUT\n",
            "/test%24file.text\n",
            "\n",
            "date:Fri, 24 May 2013 00:00:00 GMT\n",
            "host:examplebucket.s3.amazonaws.com\n",
            "x-amz-content-sha256:44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072\n",
            "x-amz-date:20130524T000000Z\n",
            "x-amz-storage-class:REDUCED_REDUNDANCY\n",
            "\n",
            "date;host;x-amz-content-sha256;x-amz-date;x-amz-storage-class\n",
            "44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072"
        );
        assert_eq!(signed.canonical_request, expected_canonical);

        let expected_sts = concat!(
            "AWS4-HMAC-SHA256\n",
            "20130524T000000Z\n",
            "20130524/us-east-1/s3/aws4_request\n",
            "9e0e90d9c76de8fa5b200d8c849cd5b8dc7a3be3951ddb7f6a76b4158342019d"
        );
        assert_eq!(signed.string_to_sign, expected_sts);
        assert_eq!(
            signed.signature,
            "98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd"
        );
    }

    /// Official AWS S3 SigV4 test vector 3: GET Bucket (List Objects) with query parameters.
    #[test]
    fn sigv4_official_aws_s3_list_objects_query_vector() {
        // Deliberately pass query params out of sorted order to verify sorting.
        let signed = sign_request(
            "GET",
            "/",
            &[("prefix", "J"), ("max-keys", "2")],
            "examplebucket.s3.amazonaws.com",
            &[("x-amz-content-sha256", EMPTY_PAYLOAD_SHA256)],
            EMPTY_PAYLOAD_SHA256,
            aws_test_timestamp(),
            "us-east-1",
            "s3",
            "AKIAIOSFODNN7EXAMPLE",
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        );

        let expected_canonical = concat!(
            "GET\n",
            "/\n",
            "max-keys=2&prefix=J\n",
            "host:examplebucket.s3.amazonaws.com\n",
            "x-amz-content-sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\n",
            "x-amz-date:20130524T000000Z\n",
            "\n",
            "host;x-amz-content-sha256;x-amz-date\n",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(signed.canonical_request, expected_canonical);
        assert_eq!(
            signed.signature,
            "34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7"
        );
    }

    #[test]
    fn uri_encoding_special_characters_and_query_sorting() {
        assert_eq!(
            aws_uri_encode("AZaz09-_.~/a b+c:d$e", false),
            "AZaz09-_.~/a%20b%2Bc%3Ad%24e"
        );
        assert_eq!(aws_uri_encode("a/b c", true), "a%2Fb%20c");
        assert_eq!(
            encode_canonical_query(&[("b", "2"), ("a", "x/y"), ("a", "1 2")]),
            "a=1%202&a=x%2Fy&b=2"
        );
    }

    #[test]
    fn url_construction_path_style_virtual_hosted_prefix_and_ports() {
        // Path-style with non-default port + noisy prefix/key slashes (MinIO).
        let minio = Url::parse("http://127.0.0.1:9000").unwrap();
        let t = build_target(&minio, "ethlight", "///sepolia/v1///", true, "/packs/00000001.pack")
            .unwrap();
        assert_eq!(t.host, "127.0.0.1:9000");
        assert_eq!(t.raw_path, "/ethlight/sepolia/v1/packs/00000001.pack");
        assert_eq!(t.canonical_uri, "/ethlight/sepolia/v1/packs/00000001.pack");
        assert_eq!(t.url, "http://127.0.0.1:9000/ethlight/sepolia/v1/packs/00000001.pack");

        // Default HTTPS port 443 MUST be omitted from Host header.
        let r2 = Url::parse("https://acct123.r2.cloudflarestorage.com:443").unwrap();
        let t2 = build_target(&r2, "bal-prod", "", true, "manifest.json").unwrap();
        assert_eq!(t2.host, "acct123.r2.cloudflarestorage.com");
        assert_eq!(t2.url, "https://acct123.r2.cloudflarestorage.com/bal-prod/manifest.json");

        // Virtual-hosted style with special chars in key.
        let aws = Url::parse("https://s3.us-east-1.amazonaws.com").unwrap();
        let t3 = build_target(&aws, "my-bucket", "prod", false, "dir/file name+1.bin").unwrap();
        assert_eq!(t3.host, "my-bucket.s3.us-east-1.amazonaws.com");
        assert_eq!(t3.canonical_uri, "/prod/dir/file%20name%2B1.bin");
        assert_eq!(
            t3.url,
            "https://my-bucket.s3.us-east-1.amazonaws.com/prod/dir/file%20name%2B1.bin"
        );

        // Virtual-hosted style with non-default port.
        let custom = Url::parse("https://s3.internal:8443").unwrap();
        let t4 = build_target(&custom, "bkt", "", false, "k").unwrap();
        assert_eq!(t4.host, "bkt.s3.internal:8443");
        assert_eq!(t4.url, "https://bkt.s3.internal:8443/k");

        // Endpoint with already percent-encoded base path MUST NOT double-encode (`%20` -> `%2520`).
        let proxy = Url::parse("https://proxy.example.com/my%20prefix/a%2Bb/").unwrap();
        let t5 = build_target(&proxy, "bkt", "ns", true, "dir/file name.bin").unwrap();
        assert_eq!(t5.raw_path, "/my prefix/a+b/bkt/ns/dir/file name.bin");
        assert_eq!(t5.canonical_uri, "/my%20prefix/a%2Bb/bkt/ns/dir/file%20name.bin");
        assert_eq!(
            t5.url,
            "https://proxy.example.com/my%20prefix/a%2Bb/bkt/ns/dir/file%20name.bin"
        );

        // Prefix normalization edge cases.
        assert_eq!(normalize_prefix(""), "");
        assert_eq!(normalize_prefix("///"), "");
        assert_eq!(normalize_prefix("/a/b/"), "a/b");
        assert!(resolve_object_key("prod", "").is_err());
        assert!(resolve_object_key("prod", "///").is_err());
    }

    #[test]
    fn content_range_validation_accepts_exact_and_rejects_mismatch() {
        assert!(validate_content_range("bytes 0-9/100", 0, 9).is_ok());
        assert!(validate_content_range("bytes 100-124/*", 100, 124).is_ok());
        assert!(validate_content_range("BYTES 4-9/16", 4, 9).is_ok());
        assert!(validate_content_range("bytes 0-8/100", 0, 9).is_err());
        assert!(validate_content_range("bytes 1-9/100", 0, 9).is_err());
        assert!(validate_content_range("bytes */100", 0, 9).is_err());
        assert!(validate_content_range("items 0-9/100", 0, 9).is_err());
        assert!(validate_content_range("bytes 0-9", 0, 9).is_err());
    }

    #[test]
    fn range_header_inclusive_end_and_overflow_protection() {
        assert_eq!(format_range_header(0, 1).unwrap(), "bytes=0-0");
        assert_eq!(format_range_header(0, 10).unwrap(), "bytes=0-9");
        assert_eq!(format_range_header(100, 25).unwrap(), "bytes=100-124");
        assert_eq!(
            format_range_header(u64::MAX - 5, 6).unwrap(),
            format!("bytes={}-{}", u64::MAX - 5, u64::MAX)
        );
        // Overflow: offset + len - 1 > u64::MAX
        assert!(format_range_header(u64::MAX, 2).is_err());
        assert!(format_range_header(u64::MAX - 4, 6).is_err());
        // Zero length rejected by header formatter (handled gracefully by get_range).
        assert!(format_range_header(0, 0).is_err());
    }

    #[test]
    fn http_status_code_mapping() {
        assert_eq!(
            classify_http_status(S3Op::Get, "k", 200, ""),
            StatusDisposition::Ok
        );
        assert_eq!(
            classify_http_status(S3Op::Get, "k", 404, ""),
            StatusDisposition::Fatal(StoreError::NotFound("k".into()))
        );
        assert!(matches!(
            classify_http_status(S3Op::Get, "k", 429, "slow down"),
            StatusDisposition::Retryable(_)
        ));
        assert!(matches!(
            classify_http_status(S3Op::Get, "k", 500, ""),
            StatusDisposition::Retryable(_)
        ));
        assert!(matches!(
            classify_http_status(S3Op::Get, "k", 503, ""),
            StatusDisposition::Retryable(_)
        ));

        // GetRange: 206 OK, 200 MUST be fatal (never silently corrupt!), 416 Backend, 404 NotFound.
        assert_eq!(
            classify_http_status(S3Op::GetRange, "k", 206, ""),
            StatusDisposition::Ok
        );
        assert!(matches!(
            classify_http_status(S3Op::GetRange, "k", 200, ""),
            StatusDisposition::Fatal(StoreError::Backend(_))
        ));
        assert!(matches!(
            classify_http_status(S3Op::GetRange, "k", 416, ""),
            StatusDisposition::Fatal(StoreError::Backend(_))
        ));
        assert_eq!(
            classify_http_status(S3Op::GetRange, "k", 404, ""),
            StatusDisposition::Fatal(StoreError::NotFound("k".into()))
        );

        // PutConditional: 412 and 409 MUST map to Fatal(PreconditionFailed), never retryable!
        assert!(matches!(
            classify_http_status(S3Op::PutConditional, "manifest.json", 412, "mismatch"),
            StatusDisposition::Fatal(StoreError::PreconditionFailed(_))
        ));
        assert!(matches!(
            classify_http_status(S3Op::PutConditional, "manifest.json", 409, "conflict"),
            StatusDisposition::Fatal(StoreError::PreconditionFailed(_))
        ));
        assert!(matches!(
            classify_http_status(S3Op::PutConditional, "manifest.json", 503, "busy"),
            StatusDisposition::Retryable(_)
        ));

        // Delete: 200, 204, 404 all Ok.
        assert_eq!(classify_http_status(S3Op::Delete, "k", 200, ""), StatusDisposition::Ok);
        assert_eq!(classify_http_status(S3Op::Delete, "k", 204, ""), StatusDisposition::Ok);
        assert_eq!(classify_http_status(S3Op::Delete, "k", 404, ""), StatusDisposition::Ok);

        // Head: 200 Ok, 404 NotFound.
        assert_eq!(classify_http_status(S3Op::Head, "k", 200, ""), StatusDisposition::Ok);
        assert_eq!(
            classify_http_status(S3Op::Head, "k", 404, ""),
            StatusDisposition::Fatal(StoreError::NotFound("k".into()))
        );
    }

    #[test]
    fn debug_redacts_secrets() {
        let cfg = S3ClientConfig::new(
            "https://example.r2.cloudflarestorage.com",
            "my-bucket",
            "auto",
            "AKIA_PUBLIC_ID",
            "SUPER_SECRET_KEY_VALUE_12345",
        )
        .with_session_token("VERY_SECRET_SESSION_TOKEN_999");

        let dbg_cfg = format!("{cfg:?}");
        assert!(dbg_cfg.contains("AKIA_PUBLIC_ID"));
        assert!(dbg_cfg.contains("<redacted>"));
        assert!(!dbg_cfg.contains("SUPER_SECRET_KEY_VALUE_12345"));
        assert!(!dbg_cfg.contains("VERY_SECRET_SESSION_TOKEN_999"));

        let store = S3ObjectStore::new(cfg).unwrap();
        let dbg_store = format!("{store:?}");
        assert!(!dbg_store.contains("SUPER_SECRET_KEY_VALUE_12345"));
        assert!(!dbg_store.contains("VERY_SECRET_SESSION_TOKEN_999"));
        assert!(dbg_store.contains("<redacted>"));
    }

    #[test]
    fn from_env_with_parses_and_validates() {
        let vars: HashMap<&str, &str> = HashMap::from([
            ("ETHLIGHT_S3_ENDPOINT", "https://nbg1.your-objectstorage.com"),
            ("ETHLIGHT_S3_BUCKET", "ethlight-sepolia"),
            ("AWS_REGION", "eu-central"),
            ("AWS_ACCESS_KEY_ID", "access-1"),
            ("AWS_SECRET_ACCESS_KEY", "secret-1"),
            ("AWS_SESSION_TOKEN", "tok-1"),
            ("S3_PREFIX", "/prefix/"),
            ("S3_PATH_STYLE", "false"),
            ("S3_TIMEOUT_SECS", "45"),
            ("S3_MAX_RETRIES", "5"),
        ]);

        let cfg = S3ClientConfig::from_env_with(|k| vars.get(k).map(|v| (*v).to_owned())).unwrap();
        assert_eq!(cfg.endpoint, "https://nbg1.your-objectstorage.com");
        assert_eq!(cfg.bucket, "ethlight-sepolia");
        assert_eq!(cfg.region, "eu-central");
        assert_eq!(cfg.access_key_id, "access-1");
        assert_eq!(cfg.secret_access_key, "secret-1");
        assert_eq!(cfg.session_token.as_deref(), Some("tok-1"));
        assert_eq!(cfg.prefix, "/prefix/");
        assert!(!cfg.path_style);
        assert_eq!(cfg.timeout_secs, 45);
        assert_eq!(cfg.max_retries, 5);
    }

    /// End-to-end offline mock-transport test via `ureq::middleware::Middleware` verifying
    /// outgoing HTTP requests, SigV4 header signing (`Authorization`, `x-amz-date`,
    /// `x-amz-content-sha256`, `x-amz-security-token`, `Range`, `If-Match`, `If-None-Match`),
    /// strict `206` range length enforcement, CAS `412`/`409` non-retry semantics, and
    /// bounded retries on `503`/`429`/transient IO errors — with zero TCP sockets required.
    #[test]
    fn mock_s3_client_operations_and_retries() {
        struct MockState {
            objects: HashMap<String, (Vec<u8>, String)>,
            seq: u64,
        }

        let state = Arc::new(Mutex::new(MockState {
            objects: HashMap::new(),
            seq: 0,
        }));
        let attempts_counter = Arc::new(AtomicUsize::new(0));
        struct MockS3 {
            state: Arc<Mutex<MockState>>,
            counter: Arc<AtomicUsize>,
        }

        fn build_resp(
            status: u16,
            headers: &[(&str, &str)],
            body: Vec<u8>,
        ) -> ureq::http::Response<ureq::Body> {
            let mut b = ureq::http::Response::builder().status(status);
            for (k, v) in headers {
                b = b.header(*k, *v);
            }
            b.body(ureq::Body::builder().data(body)).unwrap()
        }

        impl ureq::middleware::Middleware for MockS3 {
            fn handle(
                &self,
                req: ureq::http::Request<ureq::SendBody>,
                _next: ureq::middleware::MiddlewareNext,
            ) -> Result<ureq::http::Response<ureq::Body>, ureq::Error> {
                let (parts, send_body) = req.into_parts();
                let method = parts.method.as_str().to_owned();
                let path = parts.uri.path().to_owned();
                let get_hdr = |name: &str| -> Option<String> {
                    parts
                        .headers
                        .get(name)
                        .and_then(|v| v.to_str().ok())
                        .map(|s| s.to_owned())
                };

                // Verify SigV4 headers are always present on the outgoing request.
                let auth = get_hdr("authorization").expect("missing Authorization header");
                assert!(auth.starts_with("AWS4-HMAC-SHA256 Credential=test-ak/"));
                assert!(get_hdr("x-amz-date").is_some());
                assert!(get_hdr("x-amz-content-sha256").is_some());
                assert_eq!(get_hdr("x-amz-security-token").as_deref(), Some("sess-tok"));
                assert!(auth.contains("x-amz-security-token"));

                let mut body = Vec::new();
                send_body.into_reader().read_to_end(&mut body).unwrap();
                assert_eq!(
                    get_hdr("x-amz-content-sha256").as_deref(),
                    Some(sha256_hex(&body).as_str())
                );

                // Fault-injection & edge-case endpoints.
                if path.ends_with("/retry-503-then-ok") {
                    let n = self.counter.fetch_add(1, Ordering::SeqCst);
                    if n < 2 {
                        return Ok(build_resp(503, &[], b"busy".to_vec()));
                    }
                    return Ok(build_resp(200, &[("ETag", "\"rec-503\"")], b"recovered".to_vec()));
                }
                if path.ends_with("/retry-429-and-io-then-ok") {
                    let n = self.counter.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        return Ok(build_resp(429, &[], b"slow down".to_vec()));
                    }
                    if n == 1 {
                        return Err(ureq::Error::Io(std::io::Error::new(
                            std::io::ErrorKind::ConnectionReset,
                            "reset by peer",
                        )));
                    }
                    return Ok(build_resp(200, &[("ETag", "\"rec-io\"")], b"ok-after-io".to_vec()));
                }
                if path.ends_with("/bad-200-range") {
                    return Ok(build_resp(200, &[], b"full-object-not-206".to_vec()));
                }
                if path.ends_with("/short-206-range") {
                    return Ok(build_resp(206, &[], b"abc".to_vec()));
                }
                if path.ends_with("/oversized-206-range") {
                    return Ok(build_resp(206, &[], b"0123456789abcdef".to_vec()));
                }
                if path.ends_with("/bad-content-range") {
                    return Ok(build_resp(
                        206,
                        &[("Content-Range", "bytes 10-13/100")],
                        b"abcd".to_vec(),
                    ));
                }
                if path.ends_with("/missing-etag-put") {
                    return Ok(build_resp(200, &[], Vec::new()));
                }
                if path.ends_with("/empty-etag-put") {
                    return Ok(build_resp(200, &[("ETag", "   ")], Vec::new()));
                }
                if path.ends_with("/conflict-409") {
                    self.counter.fetch_add(1, Ordering::SeqCst);
                    return Ok(build_resp(409, &[], b"conflict".to_vec()));
                }

                let mut guard = self.state.lock().unwrap();
                match method.as_str() {
                    "PUT" => {
                        if let Some(inm) = get_hdr("if-none-match") {
                            assert!(auth.contains("if-none-match"));
                            if inm == "*" && guard.objects.contains_key(&path) {
                                return Ok(build_resp(412, &[], b"exists".to_vec()));
                            }
                        }
                        if let Some(im) = get_hdr("if-match") {
                            assert!(auth.contains("if-match"));
                            match guard.objects.get(&path) {
                                Some((_, cur)) if cur == &im => {}
                                _ => return Ok(build_resp(412, &[], b"etag mismatch".to_vec())),
                            }
                        }
                        guard.seq += 1;
                        let etag = format!("\"etag-{}\"", guard.seq);
                        guard.objects.insert(path, (body, etag.clone()));
                        Ok(build_resp(200, &[("ETag", etag.as_str())], Vec::new()))
                    }
                    "GET" => match guard.objects.get(&path) {
                        None => Ok(build_resp(404, &[], Vec::new())),
                        Some((data, etag)) => {
                            if let Some(range) = get_hdr("range") {
                                assert!(auth.contains("range"));
                                let spec = range.strip_prefix("bytes=").unwrap();
                                let (s, e) = spec.split_once('-').unwrap();
                                let start: usize = s.parse().unwrap();
                                let end: usize = e.parse().unwrap();
                                if end >= data.len() || start > end {
                                    Ok(build_resp(416, &[], Vec::new()))
                                } else {
                                    let cr = format!("bytes {start}-{end}/{}", data.len());
                                    Ok(build_resp(
                                        206,
                                        &[("Content-Range", cr.as_str())],
                                        data[start..=end].to_vec(),
                                    ))
                                }
                            } else {
                                Ok(build_resp(200, &[("ETag", etag.as_str())], data.clone()))
                            }
                        }
                    },
                    "HEAD" => match guard.objects.get(&path) {
                        None => Ok(build_resp(404, &[], Vec::new())),
                        Some((data, _)) => {
                            let len_s = data.len().to_string();
                            Ok(build_resp(200, &[("Content-Length", len_s.as_str())], Vec::new()))
                        }
                    },
                    "DELETE" => {
                        let code = if guard.objects.remove(&path).is_some() {
                            204
                        } else {
                            404
                        };
                        Ok(build_resp(code, &[], Vec::new()))
                    }
                    _ => Ok(build_resp(405, &[], Vec::new())),
                }
            }
        }

        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .max_redirects(0)
            .middleware(MockS3 {
                state: Arc::clone(&state),
                counter: Arc::clone(&attempts_counter),
            })
            .build()
            .into();

        let cfg = S3ClientConfig::new(
            "http://127.0.0.1:9000",
            "test-bucket",
            "auto",
            "test-ak",
            "test-sk",
        )
        .with_session_token("sess-tok")
        .with_prefix("/ns/")
        .with_max_retries(3);

        let store = S3ObjectStore::with_agent(cfg, agent).unwrap();

        // 1. Missing object -> NotFound
        assert_eq!(
            store.get_object("packs/00000001.pack"),
            Err(StoreError::NotFound("packs/00000001.pack".into()))
        );
        assert_eq!(
            store.head_len("packs/00000001.pack"),
            Err(StoreError::NotFound("packs/00000001.pack".into()))
        );

        // 2. put_object + get_object + head_len + get_range
        let payload = b"0123456789abcdef".to_vec();
        let etag1 = store.put_object("packs/00000001.pack", payload.clone()).unwrap();
        assert_eq!(etag1, "\"etag-1\"");

        let obj = store.get_object("packs/00000001.pack").unwrap();
        assert_eq!(obj.bytes, payload);
        assert_eq!(obj.etag, etag1);
        assert_eq!(store.head_len("packs/00000001.pack").unwrap(), 16);

        assert_eq!(store.get_range("packs/00000001.pack", 4, 6).unwrap(), b"456789");
        // len == 0 returns empty without hitting server
        assert_eq!(store.get_range("packs/00000001.pack", 4, 0).unwrap(), b"");
        // Out-of-bounds range -> 416 -> Backend error
        assert!(matches!(
            store.get_range("packs/00000001.pack", 10, 20),
            Err(StoreError::Backend(_))
        ));
        // Server returning 200 OK instead of 206 -> Backend error (never silently corrupt!)
        assert!(matches!(
            store.get_range("bad-200-range", 0, 4),
            Err(StoreError::Backend(_))
        ));
        // Server returning 206 with truncated length -> Backend error
        assert!(matches!(
            store.get_range("short-206-range", 0, 8),
            Err(StoreError::Backend(_))
        ));
        // Server returning 206 with oversized length -> Backend error
        assert!(matches!(
            store.get_range("oversized-206-range", 0, 8),
            Err(StoreError::Backend(_))
        ));
        // Server returning 206 with mismatched Content-Range -> Backend error
        assert!(matches!(
            store.get_range("bad-content-range", 0, 4),
            Err(StoreError::Backend(_))
        ));
        // PUT / conditional PUT missing or empty ETag -> Backend error
        assert_eq!(
            store.put_object("missing-etag-put", b"x".to_vec()),
            Err(StoreError::Backend("S3 PUT response missing ETag".into()))
        );
        assert_eq!(
            store.put_conditional("empty-etag-put", b"x".to_vec(), None),
            Err(StoreError::Backend("S3 PUT response missing ETag".into()))
        );

        // probe_conditional_put succeeds on compliant mock backend and cleans up probe key
        store.probe_conditional_put().unwrap();
        assert!(
            state.lock().unwrap().objects.keys().all(|k| !k.contains("_ethlight_cas_probe_")),
            "probe_conditional_put must delete its probe object"
        );

        // 3. put_conditional (If-None-Match: * and If-Match)
        let m_etag1 = store
            .put_conditional("manifest.json", b"v1".to_vec(), None)
            .unwrap();
        // Second create-if-absent must fail with PreconditionFailed (412)
        assert!(matches!(
            store.put_conditional("manifest.json", b"v1-dup".to_vec(), None),
            Err(StoreError::PreconditionFailed(_))
        ));
        // Wrong ETag -> PreconditionFailed (412)
        assert!(matches!(
            store.put_conditional("manifest.json", b"v2".to_vec(), Some("\"stale\"")),
            Err(StoreError::PreconditionFailed(_))
        ));
        // Correct ETag -> succeeds
        let m_etag2 = store
            .put_conditional("manifest.json", b"v2".to_vec(), Some(&m_etag1))
            .unwrap();
        assert_ne!(m_etag1, m_etag2);

        // 409 Conflict -> PreconditionFailed WITHOUT retrying
        attempts_counter.store(0, Ordering::SeqCst);
        assert!(matches!(
            store.put_conditional("conflict-409", b"x".to_vec(), Some("\"e\"")),
            Err(StoreError::PreconditionFailed(_))
        ));
        assert_eq!(attempts_counter.load(Ordering::SeqCst), 1);

        // 4. Transient 503 retries twice then succeeds
        attempts_counter.store(0, Ordering::SeqCst);
        let rec = store.get_object("retry-503-then-ok").unwrap();
        assert_eq!(rec.bytes, b"recovered");
        assert_eq!(rec.etag, "\"rec-503\"");
        assert_eq!(attempts_counter.load(Ordering::SeqCst), 3);

        // 5. Transient 429 + IO error retries then succeeds
        attempts_counter.store(0, Ordering::SeqCst);
        let rec_io = store.get_object("retry-429-and-io-then-ok").unwrap();
        assert_eq!(rec_io.bytes, b"ok-after-io");
        assert_eq!(rec_io.etag, "\"rec-io\"");
        assert_eq!(attempts_counter.load(Ordering::SeqCst), 3);

        // 6. Delete (204 and idempotent 404)
        store.delete_object("packs/00000001.pack").unwrap();
        store.delete_object("packs/00000001.pack").unwrap();
        assert_eq!(
            store.get_object("packs/00000001.pack"),
            Err(StoreError::NotFound("packs/00000001.pack".into()))
        );

        // 7. Streaming file PUT (unconditional + conditional) & streaming file GET + stats()
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("upload.bin");
        let dst = dir.path().join("download.bin");
        let payload: Vec<u8> = (0..(200 * 1024)).map(|i| (i % 251) as u8).collect();
        std::fs::write(&src, &payload).unwrap();

        let (g0, p0, e0) = store.stats();
        assert!(g0 > 0 && p0 > 0 && e0 > 0, "expected real S3 counters: ({g0}, {p0}, {e0})");

        let etag_stream = store.put_object_from_file("stream/obj1.bin", &src).unwrap();
        assert!(!etag_stream.is_empty());
        let etag_get = store.get_object_to_file("stream/obj1.bin", &dst).unwrap();
        assert_eq!(etag_get, etag_stream);
        assert_eq!(std::fs::read(&dst).unwrap(), payload);

        let etag_cond = store
            .put_conditional_from_file("stream/cond.bin", &src, None)
            .unwrap();
        assert!(!etag_cond.is_empty());
        assert!(matches!(
            store.put_conditional_from_file("stream/cond.bin", &src, None),
            Err(StoreError::PreconditionFailed(_))
        ));

        let (g1, p1, _e1) = store.stats();
        assert_eq!(g1, g0 + 1);
        assert_eq!(p1, p0 + 3);
    }

    #[test]
    fn probe_conditional_put_rejects_backend_ignoring_if_none_match() {
        struct BrokenCasS3;

        impl ureq::middleware::Middleware for BrokenCasS3 {
            fn handle(
                &self,
                req: ureq::http::Request<ureq::SendBody>,
                _next: ureq::middleware::MiddlewareNext,
            ) -> Result<ureq::http::Response<ureq::Body>, ureq::Error> {
                let method = req.method().as_str();
                let resp = match method {
                    // Always returns 200 OK even when If-None-Match: * should fail!
                    "PUT" => ureq::http::Response::builder()
                        .status(200)
                        .header("ETag", "\"broken\"")
                        .body(ureq::Body::builder().data(Vec::new()))
                        .unwrap(),
                    "DELETE" => ureq::http::Response::builder()
                        .status(204)
                        .body(ureq::Body::builder().data(Vec::new()))
                        .unwrap(),
                    _ => ureq::http::Response::builder()
                        .status(405)
                        .body(ureq::Body::builder().data(Vec::new()))
                        .unwrap(),
                };
                Ok(resp)
            }
        }

        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .max_redirects(0)
            .middleware(BrokenCasS3)
            .build()
            .into();
        let cfg = S3ClientConfig::new(
            "http://127.0.0.1:9000",
            "test-bucket",
            "auto",
            "ak",
            "sk",
        );
        let store = S3ObjectStore::with_agent(cfg, agent).unwrap();
        let err = store.probe_conditional_put().unwrap_err();
        assert!(matches!(err, StoreError::Backend(_)), "got {err:?}");
    }

    #[test]
    fn rfc1321_md5_vectors_and_etag_matching() {
        // Official RFC 1321 §A.5 test vectors.
        assert_eq!(md5_hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(md5_hex(b"a"), "0cc175b9c0f1b6a831c399e269772661");
        assert_eq!(md5_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(md5_hex(b"message digest"), "f96b697d7cb7938d525a2f31aaf161d0");
        assert_eq!(
            md5_hex(b"abcdefghijklmnopqrstuvwxyz"),
            "c3fcd3d76192e4007dfb496cca67e13b"
        );
        assert_eq!(
            md5_hex(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"),
            "d174ab98d277d9f5a5611c2c9f419d9f"
        );
        assert_eq!(
            md5_hex(b"12345678901234567890123456789012345678901234567890123456789012345678901234567890"),
            "57edf4a22be3c955ac49da2e2107b67a"
        );

        // Streaming file MD5 across multiple 64 KiB chunks matches in-memory md5_hex.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chunked.bin");
        let data: Vec<u8> = (0..(150 * 1024 + 37)).map(|i| ((i * 31) & 0xff) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let (file_md5, file_len) = md5_file_hex(&path).unwrap();
        assert_eq!(file_len, data.len() as u64);
        assert_eq!(file_md5, md5_hex(&data));

        let digest = "900150983cd24fb0d6963f7d28e17f72";
        assert!(etag_matches_md5(&format!("\"{digest}\""), digest));
        assert!(etag_matches_md5(digest, digest));
        assert!(etag_matches_md5(&format!("\"{}\"", digest.to_uppercase()), digest));
        assert!(!etag_matches_md5(&format!("W/\"{digest}\""), digest));
        assert!(!etag_matches_md5(&format!("\"{digest}-2\""), digest));
        assert!(!etag_matches_md5("", digest));
    }

    #[test]
    fn body_timeout_scales_with_payload_and_is_bounded() {
        // Minimum baseline of 30s even when timeout_secs < 30.
        assert_eq!(compute_body_timeout(5, 0), Duration::from_secs(30));
        assert_eq!(compute_body_timeout(30, 0), Duration::from_secs(30));
        // 10 MiB / (512 KiB/s) = 20s -> 30 + 20 = 50s.
        assert_eq!(compute_body_timeout(30, 10 * 1024 * 1024), Duration::from_secs(50));
        // 1 GiB is capped at 600s (never unbounded).
        assert_eq!(compute_body_timeout(30, 1024 * 1024 * 1024), Duration::from_secs(600));
        // Explicit operator timeout_secs > 600 is honored rather than truncated down.
        assert_eq!(compute_body_timeout(900, 0), Duration::from_secs(900));
        assert_eq!(compute_full_get_body_timeout(30), Duration::from_secs(600));
        assert_eq!(compute_full_get_body_timeout(900), Duration::from_secs(900));

        // S3ObjectStore::new builds an agent with finite non-None body timeouts.
        let cfg = S3ClientConfig::new(
            "http://127.0.0.1:9000",
            "test-bucket",
            "auto",
            "ak",
            "sk",
        );
        let store = S3ObjectStore::new(cfg).unwrap();
        let timeouts = store.agent.config().timeouts();
        assert_eq!(timeouts.send_body, Some(Duration::from_secs(30)));
        assert_eq!(timeouts.recv_body, Some(Duration::from_secs(30)));
    }

    #[test]
    fn put_conditional_recovers_landed_write_on_412_after_retry() {
        #[derive(Default)]
        struct Retry412State {
            objects: HashMap<String, (Vec<u8>, String)>,
            put_attempts: HashMap<String, usize>,
            get_calls: usize,
            head_calls: usize,
        }

        struct Retry412Mock {
            state: Arc<Mutex<Retry412State>>,
        }

        fn build_resp(
            status: u16,
            headers: &[(&str, &str)],
            body: Vec<u8>,
        ) -> ureq::http::Response<ureq::Body> {
            let mut b = ureq::http::Response::builder().status(status);
            for (k, v) in headers {
                b = b.header(*k, *v);
            }
            b.body(ureq::Body::builder().data(body)).unwrap()
        }

        impl ureq::middleware::Middleware for Retry412Mock {
            fn handle(
                &self,
                req: ureq::http::Request<ureq::SendBody>,
                _next: ureq::middleware::MiddlewareNext,
            ) -> Result<ureq::http::Response<ureq::Body>, ureq::Error> {
                let (parts, send_body) = req.into_parts();
                let method = parts.method.as_str().to_owned();
                let path = parts.uri.path().to_owned();
                let mut body = Vec::new();
                send_body.into_reader().read_to_end(&mut body).unwrap();

                let mut g = self.state.lock().unwrap();
                match method.as_str() {
                    "PUT" => {
                        let attempt = g.put_attempts.entry(path.clone()).or_insert(0);
                        *attempt += 1;
                        let n = *attempt;

                        // Scenario A & C: attempt 1 ACTUALLY commits the object, then response is lost (Timeout)!
                        if (path.ends_with("/small-landed")
                            || path.ends_with("/large-landed")
                            || path.ends_with("/large-file-landed"))
                            && n == 1
                        {
                            let etag = format!("\"{}\"", md5_hex(&body));
                            g.objects.insert(path, (body, etag));
                            return Err(ureq::Error::Timeout(ureq::Timeout::RecvResponse));
                        }

                        // Scenario B: attempt 1 times out WITHOUT committing, and another writer lands different bytes.
                        if path.ends_with("/small-other-writer") && n == 1 {
                            let other = b"written-by-another-process".to_vec();
                            let etag = format!("\"{}\"", md5_hex(&other));
                            g.objects.insert(path, (other, etag));
                            return Err(ureq::Error::Timeout(ureq::Timeout::RecvResponse));
                        }

                        // Scenario D: large object times out on attempt 1, another writer commits same length but different bytes.
                        if path.ends_with("/large-other-writer") && n == 1 {
                            let mut other = body.clone();
                            other[0] ^= 0xff;
                            let etag = format!("\"{}\"", md5_hex(&other));
                            g.objects.insert(path, (other, etag));
                            return Err(ureq::Error::Timeout(ureq::Timeout::RecvResponse));
                        }

                        // Standard If-None-Match: * handling.
                        if parts
                            .headers
                            .get("if-none-match")
                            .and_then(|v| v.to_str().ok())
                            == Some("*")
                            && g.objects.contains_key(&path)
                        {
                            return Ok(build_resp(412, &[], b"PreconditionFailed".to_vec()));
                        }

                        let etag = format!("\"{}\"", md5_hex(&body));
                        g.objects.insert(path, (body, etag.clone()));
                        Ok(build_resp(200, &[("ETag", etag.as_str())], Vec::new()))
                    }
                    "GET" => {
                        g.get_calls += 1;
                        match g.objects.get(&path) {
                            Some((data, etag)) => {
                                Ok(build_resp(200, &[("ETag", etag.as_str())], data.clone()))
                            }
                            None => Ok(build_resp(404, &[], Vec::new())),
                        }
                    }
                    "HEAD" => {
                        g.head_calls += 1;
                        match g.objects.get(&path) {
                            Some((data, etag)) => {
                                let len_s = data.len().to_string();
                                Ok(build_resp(
                                    200,
                                    &[("Content-Length", len_s.as_str()), ("ETag", etag.as_str())],
                                    Vec::new(),
                                ))
                            }
                            None => Ok(build_resp(404, &[], Vec::new())),
                        }
                    }
                    _ => Ok(build_resp(405, &[], Vec::new())),
                }
            }
        }

        let state = Arc::new(Mutex::new(Retry412State::default()));
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .max_redirects(0)
            .middleware(Retry412Mock {
                state: Arc::clone(&state),
            })
            .build()
            .into();
        let cfg = S3ClientConfig::new(
            "http://127.0.0.1:9000",
            "test-bucket",
            "auto",
            "ak",
            "sk",
        )
        .with_max_retries(2);
        let store = S3ObjectStore::with_agent(cfg, agent).unwrap();

        // 1. Small body (<= 1 MiB) landed on attempt 1 then timed out -> attempt 2 gets 412 -> GET-verified Ok!
        let small = b"small-pack-manifest-v1".to_vec();
        let expected_small_etag = format!("\"{}\"", md5_hex(&small));
        let etag = store
            .put_conditional("small-landed", small.clone(), None)
            .expect("should recover landed small write after timeout + 412");
        assert_eq!(etag, expected_small_etag);
        assert_eq!(state.lock().unwrap().get_calls, 1);

        // 2. Immediate 412 on attempt 1 (retried == false) MUST still fail even if bytes are identical!
        assert!(matches!(
            store.put_conditional("small-landed", small.clone(), None),
            Err(StoreError::PreconditionFailed(_))
        ));

        // 3. Small body where another writer landed different bytes -> MUST return PreconditionFailed!
        assert!(matches!(
            store.put_conditional("small-other-writer", b"my-payload".to_vec(), None),
            Err(StoreError::PreconditionFailed(_))
        ));

        // 4. Large body (> 1 MiB) landed on attempt 1 -> attempt 2 gets 412 -> HEAD MD5-verified Ok with ZERO GETs!
        let large: Vec<u8> = (0..(1024 * 1024 + 4096)).map(|i| (i % 251) as u8).collect();
        let expected_large_etag = format!("\"{}\"", md5_hex(&large));
        let gets_before = state.lock().unwrap().get_calls;
        let heads_before = state.lock().unwrap().head_calls;
        let large_etag = store
            .put_conditional("large-landed", large.clone(), None)
            .expect("should recover landed large write via HEAD MD5 ETag");
        assert_eq!(large_etag, expected_large_etag);
        assert_eq!(
            state.lock().unwrap().get_calls,
            gets_before,
            "large payload recovery must not download object body"
        );
        assert_eq!(state.lock().unwrap().head_calls, heads_before + 1);

        // 5. Large file via `put_conditional_from_file` -> HEAD MD5-verified Ok with ZERO GETs!
        let dir = tempfile::tempdir().unwrap();
        let large_path = dir.path().join("pack.bin");
        std::fs::write(&large_path, &large).unwrap();
        let file_etag = store
            .put_conditional_from_file("large-file-landed", &large_path, None)
            .expect("should recover landed large file PUT via HEAD MD5 ETag");
        assert_eq!(file_etag, expected_large_etag);
        assert_eq!(state.lock().unwrap().get_calls, gets_before);
        assert_eq!(state.lock().unwrap().head_calls, heads_before + 2);

        // 6. Large body where another writer landed same-length different bytes -> MUST fail PreconditionFailed!
        assert!(matches!(
            store.put_conditional("large-other-writer", large, None),
            Err(StoreError::PreconditionFailed(_))
        ));
    }
}
