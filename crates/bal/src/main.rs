//! `ethlight-bal` — execution-free EIP-7928 BAL live-state origin binary
//! (`docs/origin-spec.md`).

use alloy_primitives::B256;
use clap::{Parser, Subcommand};
use ethlight_bal::bootstrap::verify_snapshot;
use ethlight_bal::http::{spawn_http_with_config, HttpServerConfig};
use ethlight_bal::ingest::{BeaconSource, HttpBeaconSource, Ingestor};
use ethlight_bal::nvme::NvmeTier;
use ethlight_bal::packs::PackStore;
use ethlight_bal::s3::{S3ClientConfig, S3ObjectStore};
use ethlight_bal::state::{BalState, BootstrapResolve, HeadMissResolver, ReadView};
use ethlight_bal::store::FinalizedBackend;
use ethlight_bal::tiered::TieredBackend;
use ethlight_bal::OriginConfig;
use ethlight_head::{HeadState, Network};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const CHECKPOINT_FILENAME: &str = "beacon_checkpoint.txt";

#[derive(Debug, Parser)]
#[command(
    name = "ethlight-bal",
    version,
    about = "Execution-free EIP-7928 BAL origin and storage engine for ethlight"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Serve live tiles, headers, bytecodes, BALs, and verified beacon light-client heads.
    Serve {
        /// Optional path to an OriginConfig TOML file (defaults to OriginConfig::default()).
        #[arg(long)]
        config: Option<PathBuf>,
        /// Use the compact ~12 GiB NVMe profile as the base config when `--config` is omitted.
        #[arg(long)]
        compact: bool,
        /// Ethereum beacon network (`mainnet`, `sepolia`, `hoodi`).
        #[arg(long, default_value = "sepolia")]
        network: String,
        /// Beacon REST API base URL (e.g. https://lodestar-sepolia.chainsafe.io).
        #[arg(long)]
        beacon: String,
        /// Trusted weak-subjectivity beacon checkpoint block root (0x-prefixed or 64 hex).
        #[arg(long)]
        checkpoint: String,
        /// HTTP listen address (behind Cloudflare/BunnyCDN + TLS terminator).
        #[arg(long, default_value = "127.0.0.1:8546")]
        listen: SocketAddr,
        /// HTTP worker thread count.
        #[arg(long, default_value_t = 16)]
        http_threads: usize,
        /// Local NVMe directory for pinned contracts, split LRUs, and persisted beacon checkpoint.
        #[arg(long)]
        nvme_dir: PathBuf,
        /// Optional shared `X-Origin-Secret` header value required on non-`/healthz` requests
        /// (prefer `ETHLIGHT_ORIGIN_SECRET` env var to avoid exposing secrets in `ps`).
        #[arg(long)]
        origin_secret: Option<String>,
        /// Poll interval in seconds for the beacon sync loop (SSE events wake earlier).
        #[arg(long, default_value_t = 4)]
        poll_secs: u64,
        /// Use sparse account pointer table (recommended for Sepolia/testnets; false = dense 201 MiB table for mainnet).
        #[arg(long)]
        sparse_accounts: bool,
        /// Skip the startup S3 conditional-PUT (`If-None-Match`) capability probe.
        #[arg(long)]
        skip_cas_probe: bool,
        /// S3 overrides (otherwise loaded from ETHLIGHT_S3_* / AWS_* env vars).
        #[command(flatten)]
        s3: S3Args,
    },

    /// Exhaustively verify every packed subtree, root, and bytecode in S3 against `manifest.json`.
    Verify {
        /// Optional path to an OriginConfig TOML file.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Use sparse account pointer table during verification.
        #[arg(long)]
        sparse_accounts: bool,
        /// Optional expected anchor block hash (0x-prefixed or 64 hex) asserted against `manifest.json`.
        #[arg(long)]
        expect_block_hash: Option<String>,
        #[command(flatten)]
        s3: S3Args,
    },

    /// Export a frozen reth datadir at a finalized block into S3 packs + initial checkpoint.
    Export {
        /// Optional path to an OriginConfig TOML file.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to the frozen `reth` datadir (`db/` + optional `static_files/`).
        #[arg(long)]
        reth_datadir: PathBuf,
        /// Optional explicit finalized block number (asserted against reth's `Finish` checkpoint).
        #[arg(long)]
        block: Option<u64>,
        /// Optional raw RLP execution header file (allows exporting from `db/mdbx.dat` without `static_files/`).
        #[arg(long)]
        header_rlp: Option<PathBuf>,
        /// Optional Gloas beacon REST API URL to fetch & verify the anchor execution header at `--beacon-slot`.
        #[arg(long)]
        beacon: Option<String>,
        /// Beacon slot carrying the anchor block's Gloas execution payload envelope (used with `--beacon`).
        #[arg(long)]
        beacon_slot: Option<u64>,
        /// Expected anchor execution block hash (required when using `--header-rlp` or `--beacon`).
        #[arg(long)]
        expect_block_hash: Option<String>,
        /// Use sparse account pointer table during export.
        #[arg(long)]
        sparse_accounts: bool,
        /// Skip the startup S3 conditional-PUT (`If-None-Match`) capability probe.
        #[arg(long)]
        skip_cas_probe: bool,
        #[command(flatten)]
        s3: S3Args,
    },

    /// Print the default (or compact) OriginConfig TOML with every tunable §9 knob.
    PrintDefaultConfig {
        /// Print the compact ~12 GiB NVMe profile instead of the default ~30 GiB profile.
        #[arg(long)]
        compact: bool,
    },
}

#[derive(Debug, Default, clap::Args)]
struct S3Args {
    #[arg(long)]
    s3_endpoint: Option<String>,
    #[arg(long)]
    s3_bucket: Option<String>,
    #[arg(long)]
    s3_region: Option<String>,
    #[arg(long)]
    s3_prefix: Option<String>,
    #[arg(long)]
    s3_virtual_hosted: bool,
}

impl S3Args {
    fn build_client_config(&self) -> Result<S3ClientConfig, String> {
        self.build_client_config_with(|k| std::env::var(k).ok())
    }

    /// Merge CLI overrides with environment variables BEFORE validation so
    /// `--s3-endpoint` / `--s3-bucket` work even when env vars are unset.
    fn build_client_config_with<F>(&self, env_get: F) -> Result<S3ClientConfig, String>
    where
        F: Fn(&str) -> Option<String>,
    {
        S3ClientConfig::from_env_with(|key| match key {
            "ETHLIGHT_S3_ENDPOINT" => self.s3_endpoint.clone().or_else(|| env_get(key)),
            "ETHLIGHT_S3_BUCKET" => self.s3_bucket.clone().or_else(|| env_get(key)),
            "ETHLIGHT_S3_REGION" => self.s3_region.clone().or_else(|| env_get(key)),
            "ETHLIGHT_S3_PREFIX" => self.s3_prefix.clone().or_else(|| env_get(key)),
            "ETHLIGHT_S3_PATH_STYLE" if self.s3_virtual_hosted => Some("false".to_owned()),
            _ => env_get(key),
        })
        .map_err(|e| e.to_string())
    }
}

fn load_origin_config(path: Option<&PathBuf>, compact: bool) -> Result<OriginConfig, String> {
    let cfg = match path {
        Some(p) => {
            let raw = std::fs::read_to_string(p)
                .map_err(|e| format!("read config {}: {e}", p.display()))?;
            toml::from_str::<OriginConfig>(&raw)
                .map_err(|e| format!("parse config {}: {e}", p.display()))?
        }
        None if compact => OriginConfig::compact(),
        None => OriginConfig::default(),
    };
    cfg.validate()?;
    Ok(cfg)
}

fn parse_b256_hex(s: &str) -> Result<B256, String> {
    let trimmed = s.trim();
    let stripped = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    stripped.parse::<B256>().map_err(|e| format!("invalid B256 hex '{trimmed}': {e}"))
}

fn resolve_origin_secret(cli: Option<String>, env: Option<String>) -> Option<String> {
    let cli_non_empty = match cli {
        Some(s) if s.is_empty() => {
            tracing::warn!("ignoring empty --origin-secret");
            None
        }
        other => other,
    };
    let env_non_empty = match env {
        Some(s) if s.is_empty() => {
            tracing::warn!("ignoring empty ETHLIGHT_ORIGIN_SECRET env var");
            None
        }
        other => other,
    };
    cli_non_empty.or(env_non_empty)
}

#[cfg_attr(not(feature = "reth-export"), allow(dead_code))]
fn load_verified_header_rlp(
    path: &Path,
    expect_block_hash: Option<&str>,
) -> Result<alloy_primitives::Bytes, String> {
    let expected_hash = parse_b256_hex(expect_block_hash.ok_or_else(|| {
        "--expect-block-hash is required when using --header-rlp with export".to_owned()
    })?)?;
    let raw = fs::read(path)
        .map_err(|e| format!("read --header-rlp {}: {e}", path.display()))?;
    let actual_hash = alloy_primitives::keccak256(&raw);
    if actual_hash != expected_hash {
        return Err(format!(
            "--header-rlp {} hash mismatch: expected {expected_hash:#x}, got {actual_hash:#x}",
            path.display()
        ));
    }
    Ok(alloy_primitives::Bytes::from(raw))
}

fn now_unix_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

// ============================================================================
// Persisted Verified Beacon Checkpoint (`<nvme_dir>/beacon_checkpoint.txt`)
// ============================================================================

fn load_persisted_checkpoint(path: &Path) -> Option<B256> {
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "failed reading persisted beacon checkpoint");
            return None;
        }
    };
    match parse_b256_hex(&raw) {
        Ok(cp) if !cp.is_zero() => Some(cp),
        Ok(_) => {
            tracing::warn!(path = %path.display(), "ignoring zero persisted beacon checkpoint");
            None
        }
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "ignoring corrupt persisted beacon checkpoint");
            None
        }
    }
}

fn save_persisted_checkpoint(path: &Path, cp: B256) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create checkpoint dir {}: {e}", parent.display()))?;
    }
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp_path = PathBuf::from(tmp);
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)
        .map_err(|e| format!("open {}: {e}", tmp_path.display()))?;
    file.write_all(format!("{cp:#x}\n").as_bytes())
        .map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
    file.sync_all().map_err(|e| format!("sync {}: {e}", tmp_path.display()))?;
    drop(file);
    fs::rename(&tmp_path, path)
        .map_err(|e| format!("rename {} -> {}: {e}", tmp_path.display(), path.display()))?;
    Ok(())
}

/// Compute the canonical SSZ `hash_tree_root` of an Ethereum `BeaconBlockHeader`:
/// `(slot: u64, proposer_index: u64, parent_root: B256, state_root: B256, body_root: B256)`.
fn beacon_block_header_ssz_root(
    slot: u64,
    proposer_index: u64,
    parent_root: B256,
    state_root: B256,
    body_root: B256,
) -> B256 {
    let mut c0 = [0u8; 32];
    c0[..8].copy_from_slice(&slot.to_le_bytes());
    let mut c1 = [0u8; 32];
    c1[..8].copy_from_slice(&proposer_index.to_le_bytes());
    let zero = [0u8; 32];

    let hash_pair = |a: &[u8; 32], b: &[u8; 32]| -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(a);
        h.update(b);
        h.finalize().into()
    };

    let h01 = hash_pair(&c0, &c1);
    let h23 = hash_pair(parent_root.as_ref(), state_root.as_ref());
    let h45 = hash_pair(body_root.as_ref(), &zero);
    let h67 = hash_pair(&zero, &zero);
    let h03 = hash_pair(&h01, &h23);
    let h47 = hash_pair(&h45, &h67);
    B256::from(hash_pair(&h03, &h47))
}

/// Extract `(finalized_beacon_slot, finalized_beacon_block_root)` from a
/// sync-committee-verified `/head/finality` JSON payload stored in `BalState`.
fn extract_finalized_beacon_checkpoint(finality_json: &[u8]) -> Option<(u64, B256)> {
    let v: serde_json::Value = serde_json::from_slice(finality_json).ok()?;
    let b = &v["data"]["finalized_header"]["beacon"];
    let slot: u64 = b["slot"].as_str()?.parse().ok()?;
    let proposer_index: u64 = b["proposer_index"].as_str()?.parse().ok()?;
    let parent_root = parse_b256_hex(b["parent_root"].as_str()?).ok()?;
    let state_root = parse_b256_hex(b["state_root"].as_str()?).ok()?;
    let body_root = parse_b256_hex(b["body_root"].as_str()?).ok()?;
    if slot == 0 {
        return None;
    }
    Some((
        slot,
        beacon_block_header_ssz_root(slot, proposer_index, parent_root, state_root, body_root),
    ))
}

fn try_persist_latest_checkpoint<B: FinalizedBackend>(
    state: &BalState<B>,
    checkpoint_file: &Path,
    last_slot: &mut u64,
    last_cp: &mut B256,
) {
    let Some(finality_json) = state.head_files.read().finality.clone() else {
        return;
    };
    let Some((slot, root)) = extract_finalized_beacon_checkpoint(&finality_json) else {
        return;
    };
    if slot > *last_slot && root != *last_cp {
        match save_persisted_checkpoint(checkpoint_file, root) {
            Ok(()) => {
                *last_slot = slot;
                *last_cp = root;
                tracing::info!(
                    slot,
                    checkpoint = %root,
                    path = %checkpoint_file.display(),
                    "persisted updated verified beacon checkpoint"
                );
            }
            Err(e) => {
                tracing::warn!(
                    slot,
                    checkpoint = %root,
                    error = %e,
                    "failed persisting updated beacon checkpoint"
                );
            }
        }
    }
}

struct BeaconHeadResolver {
    net: Network,
    beacon: HttpBeaconSource,
    /// Single-flight + 500 ms cooldown so unauthenticated `/head/bootstrap/<cp>`
    /// misses can never stall HTTP worker threads or burn upstream rate limits.
    gate: parking_lot::Mutex<Option<std::time::Instant>>,
}

impl HeadMissResolver for BeaconHeadResolver {
    fn resolve_bootstrap(&self, checkpoint: B256) -> BootstrapResolve {
        let Some(mut last) = self.gate.try_lock() else {
            return BootstrapResolve::Busy;
        };
        if let Some(prev) = *last {
            if prev.elapsed() < Duration::from_millis(500) {
                return BootstrapResolve::Busy;
            }
        }
        *last = Some(std::time::Instant::now());
        match self.beacon.fetch_bootstrap_fast(checkpoint) {
            Ok(Some(json)) => {
                if HeadState::from_bootstrap(self.net, checkpoint, &json, Some(now_unix_secs()))
                    .is_ok()
                {
                    BootstrapResolve::Found(json)
                } else {
                    BootstrapResolve::NotFound
                }
            }
            Ok(None) => BootstrapResolve::NotFound,
            Err(_) => BootstrapResolve::Busy,
        }
    }
}

fn register_shutdown_signals(shutdown: &Arc<AtomicBool>) -> Result<(), String> {
    signal_hook::flag::register(signal_hook::consts::SIGINT, Arc::clone(shutdown))
        .map_err(|e| format!("register SIGINT handler: {e}"))?;
    #[cfg(unix)]
    signal_hook::flag::register(signal_hook::consts::SIGTERM, Arc::clone(shutdown))
        .map_err(|e| format!("register SIGTERM handler: {e}"))?;
    Ok(())
}

fn run() -> Result<(), String> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.cmd {
        Command::PrintDefaultConfig { compact } => {
            let cfg = if compact { OriginConfig::compact() } else { OriginConfig::default() };
            let toml_str =
                toml::to_string_pretty(&cfg).map_err(|e| format!("serialize toml: {e}"))?;
            print!("{toml_str}");
            Ok(())
        }

        Command::Verify { config, sparse_accounts, expect_block_hash, s3 } => {
            let origin_cfg = load_origin_config(config.as_ref(), false)?;
            let expected_hash = match expect_block_hash {
                Some(ref s) => Some(parse_b256_hex(s)?),
                None => None,
            };
            let s3_cfg = s3.build_client_config()?;
            let store = Arc::new(S3ObjectStore::new(s3_cfg).map_err(|e| e.to_string())?);
            tracing::info!("verifying S3 snapshot...");
            let report = verify_snapshot(store, origin_cfg, !sparse_accounts, expected_hash)
                .map_err(|e| format!("verification failed: {e}"))?;
            tracing::info!(
                block = report.block_number,
                hash = %report.block_hash,
                state_root = %report.state_root,
                accounts = report.accounts_verified,
                contracts = report.contracts_verified,
                account_nodes = report.account_nodes_verified,
                storage_nodes = report.storage_nodes_verified,
                bytecodes = report.bytecodes_verified,
                "snapshot verification PASSED"
            );
            Ok(())
        }

        Command::Export {
            config,
            reth_datadir,
            block,
            header_rlp,
            beacon,
            beacon_slot,
            expect_block_hash,
            sparse_accounts,
            skip_cas_probe,
            s3,
        } => {
            #[cfg(feature = "reth-export")]
            {
                use alloy_primitives::Bytes;
                use ethlight_bal::bootstrap::StateSnapshotSource;
                let origin_cfg = load_origin_config(config.as_ref(), false)?;
                let s3_cfg = s3.build_client_config()?;
                let store = Arc::new(S3ObjectStore::new(s3_cfg).map_err(|e| e.to_string())?);
                if !skip_cas_probe {
                    tracing::info!("probing S3 conditional-PUT (If-None-Match) support...");
                    store.probe_conditional_put().map_err(|e| {
                        format!(
                            "S3 conditional-PUT probe failed (single-writer fencing requires If-None-Match/If-Match): {e}"
                        )
                    })?;
                }
                let supplied_header_rlp: Option<Bytes> = if let Some(ref path) = header_rlp {
                    Some(load_verified_header_rlp(path, expect_block_hash.as_deref())?)
                } else if let Some(ref beacon_url) = beacon {
                    let slot = beacon_slot.ok_or_else(|| {
                        "--beacon-slot is required when using --beacon with export".to_owned()
                    })?;
                    let expected_hash = parse_b256_hex(expect_block_hash.as_deref().ok_or_else(
                        || {
                            "--expect-block-hash is required when using --beacon with export"
                                .to_owned()
                        },
                    )?)?;
                    let beacon_client =
                        HttpBeaconSource::new(beacon_url.clone(), Duration::from_secs(30));
                    let block_root = beacon_client
                        .fetch_beacon_root_at_slot(slot)
                        .map_err(|e| format!("fetch beacon root at slot {slot}: {e}"))?
                        .ok_or_else(|| format!("no beacon block at slot {slot}"))?;
                    let env_json = beacon_client
                        .fetch_gloas_envelope(block_root)
                        .map_err(|e| format!("fetch envelope for {block_root}: {e}"))?
                        .ok_or_else(|| format!("no execution payload envelope at slot {slot}"))?;
                    let verified = ethlight_head::verify_gloas_envelope(&env_json, expected_hash)
                        .map_err(|e| format!("verify Gloas envelope at slot {slot}: {e}"))?;
                    tracing::info!(
                        slot,
                        block = verified.header.number,
                        hash = %verified.header.hash,
                        state_root = %verified.header.state_root,
                        "verified anchor execution header from Gloas beacon envelope"
                    );
                    Some(Bytes::from(verified.header.rlp))
                } else {
                    None
                };
                let src = ethlight_bal::bootstrap::RethSnapshotSource::open_with_header_rlp(
                    &reth_datadir,
                    block,
                    supplied_header_rlp,
                )
                .map_err(|e| format!("open reth datadir: {e}"))?;
                if let Some(ref exp_str) = expect_block_hash {
                    let expected_hash = parse_b256_hex(exp_str)?;
                    if src.block_hash() != expected_hash {
                        return Err(format!(
                            "reth anchor header hash mismatch: expected {expected_hash:#x}, got {:#x}",
                            src.block_hash()
                        ));
                    }
                }
                tracing::info!(
                    datadir = %reth_datadir.display(),
                    block = src.block_number(),
                    state_root = %src.state_root(),
                    "exporting frozen reth snapshot to S3..."
                );
                let report = ethlight_bal::bootstrap::export_snapshot(
                    store,
                    origin_cfg,
                    &src,
                    !sparse_accounts,
                )
                .map_err(|e| format!("export failed: {e}"))?;
                tracing::info!(
                    block = report.block_number,
                    accounts = report.accounts_exported,
                    contracts = report.contracts_exported,
                    account_subtrees = report.account_subtrees,
                    storage_subtrees = report.storage_subtrees,
                    bytecodes = report.bytecodes_exported,
                    manifest_seq = report.manifest_seq,
                    "export COMPLETE"
                );
                Ok(())
            }
            #[cfg(not(feature = "reth-export"))]
            {
                let _ = (
                    config,
                    reth_datadir,
                    block,
                    header_rlp,
                    beacon,
                    beacon_slot,
                    expect_block_hash,
                    sparse_accounts,
                    skip_cas_probe,
                    s3,
                );
                Err(
                    "reth export requires building with `--features reth-export` (keeps production serve binary execution-free)"
                        .into(),
                )
            }
        }

        Command::Serve {
            config,
            compact,
            network,
            beacon,
            checkpoint,
            listen,
            http_threads,
            nvme_dir,
            origin_secret,
            poll_secs,
            sparse_accounts,
            skip_cas_probe,
            s3,
        } => {
            let origin_cfg = load_origin_config(config.as_ref(), compact)?;
            let net = Network::from_name(&network)?;
            let cli_cp = parse_b256_hex(&checkpoint)?;
            let s3_cfg = s3.build_client_config()?;
            let store = Arc::new(S3ObjectStore::new(s3_cfg).map_err(|e| e.to_string())?);

            if !skip_cas_probe {
                tracing::info!("probing S3 conditional-PUT (If-None-Match) support...");
                store.probe_conditional_put().map_err(|e| {
                    format!(
                        "S3 conditional-PUT probe failed (single-writer fencing requires If-None-Match/If-Match): {e}"
                    )
                })?;
            }

            let idx_dir = nvme_dir.join("idx");
            tracing::info!(idx_dir = %idx_dir.display(), "recovering finalized PackStore from S3...");
            let packs = Arc::new(
                PackStore::recover_with_index_dir(
                    store,
                    origin_cfg.clone(),
                    !sparse_accounts,
                    Some(&idx_dir),
                )
                .map_err(|e| format!("recover PackStore: {e}"))?,
            );

            let manifest = packs.manifest();
            let deployment_id = packs.deployment_id();
            tracing::info!(
                seq = manifest.seq,
                deployment_id = %deployment_id,
                finalized_block = manifest.finalized_number,
                finalized_hash = %manifest.finalized_hash,
                state_root = %manifest.finalized_state_root,
                "recovered S3 PackStore"
            );

            let nvme = Arc::new(
                NvmeTier::open(&nvme_dir, origin_cfg.nvme.clone(), deployment_id)
                    .map_err(|e| format!("open NvmeTier: {e}"))?,
            );
            let backend = Arc::new(TieredBackend::new(nvme, Arc::clone(&packs)));

            let initial_view = ReadView::from_snapshot(packs.snapshot());
            let state = Arc::new(BalState::new(Arc::clone(&backend), origin_cfg.clone(), initial_view));

            // Bootstrap beacon light client: try persisted checkpoint first so restarts
            // >14 days after initial deploy succeed, falling back to `--checkpoint`.
            let beacon_client = HttpBeaconSource::with_default_timeout(&beacon);
            let checkpoint_file = nvme_dir.join(CHECKPOINT_FILENAME);
            let persisted_cp = load_persisted_checkpoint(&checkpoint_file);

            let (active_cp, bootstrap_json, head) = match persisted_cp {
                Some(p_cp) => {
                    match beacon_client
                        .fetch_bootstrap(p_cp)
                        .map_err(|e| format!("fetch persisted bootstrap: {e}"))
                        .and_then(|json| {
                            HeadState::from_bootstrap(net, p_cp, &json, Some(now_unix_secs()))
                                .map(|h| (json, h))
                        }) {
                        Ok((json, h)) => {
                            tracing::info!(
                                checkpoint = %p_cp,
                                slot = h.checkpoint_slot,
                                "bootstrapped beacon light client from persisted checkpoint"
                            );
                            (p_cp, json, h)
                        }
                        Err(e) => {
                            tracing::warn!(
                                persisted = %p_cp,
                                fallback = %cli_cp,
                                error = %e,
                                "persisted beacon checkpoint failed; falling back to --checkpoint"
                            );
                            let json = beacon_client
                                .fetch_bootstrap(cli_cp)
                                .map_err(|e| format!("fetch beacon bootstrap: {e}"))?;
                            let h = HeadState::from_bootstrap(
                                net,
                                cli_cp,
                                &json,
                                Some(now_unix_secs()),
                            )
                            .map_err(|e| format!("verify beacon bootstrap: {e}"))?;
                            (cli_cp, json, h)
                        }
                    }
                }
                None => {
                    let json = beacon_client
                        .fetch_bootstrap(cli_cp)
                        .map_err(|e| format!("fetch beacon bootstrap: {e}"))?;
                    let h =
                        HeadState::from_bootstrap(net, cli_cp, &json, Some(now_unix_secs()))
                            .map_err(|e| format!("verify beacon bootstrap: {e}"))?;
                    (cli_cp, json, h)
                }
            };

            let initial_cp_slot = head.checkpoint_slot;
            if persisted_cp != Some(active_cp) {
                if let Err(e) = save_persisted_checkpoint(&checkpoint_file, active_cp) {
                    tracing::warn!(error = %e, "failed persisting initial beacon checkpoint");
                }
            }
            if let Err(e) = state.enable_head_persistence(&nvme_dir.join("head")) {
                tracing::warn!(error = %e, "failed enabling NVMe head cache persistence");
            }
            state.set_head_resolver(Arc::new(BeaconHeadResolver {
                net,
                beacon: beacon_client.clone(),
                gate: parking_lot::Mutex::new(None),
            }));
            state.set_bootstrap(active_cp, bootstrap_json);

            if origin_secret.as_deref().is_some_and(|s| !s.is_empty()) {
                tracing::warn!(
                    "--origin-secret was passed via CLI argument (visible in process listings); prefer ETHLIGHT_ORIGIN_SECRET env var"
                );
            }
            let secret = resolve_origin_secret(
                origin_secret,
                std::env::var("ETHLIGHT_ORIGIN_SECRET").ok(),
            );
            let http_handle = spawn_http_with_config(
                listen,
                http_threads,
                Arc::clone(&state),
                HttpServerConfig { origin_secret: secret },
            )
            .map_err(|e| format!("bind HTTP server on {listen}: {e}"))?;

            tracing::info!(addr = %http_handle.addr(), "HTTP origin server listening");

            let shutdown = Arc::new(AtomicBool::new(false));
            register_shutdown_signals(&shutdown)?;

            // Background checkpoint persister: persists updated sync-committee-verified
            // finalized beacon checkpoints to `<nvme_dir>/beacon_checkpoint.txt`.
            let persister_stop = Arc::new(AtomicBool::new(false));
            let persister_state = Arc::clone(&state);
            let persister_path = checkpoint_file.clone();
            let persister_stop_flag = Arc::clone(&persister_stop);
            let persister_handle = std::thread::Builder::new()
                .name("ethlight-cp-persister".into())
                .spawn(move || {
                    let mut last_slot = initial_cp_slot;
                    let mut last_cp = active_cp;
                    while !persister_stop_flag.load(Ordering::Relaxed) {
                        try_persist_latest_checkpoint(
                            &persister_state,
                            &persister_path,
                            &mut last_slot,
                            &mut last_cp,
                        );
                        for _ in 0..50 {
                            if persister_stop_flag.load(Ordering::Relaxed) {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(100));
                        }
                    }
                    try_persist_latest_checkpoint(
                        &persister_state,
                        &persister_path,
                        &mut last_slot,
                        &mut last_cp,
                    );
                })
                .map_err(|e| format!("spawn checkpoint persister thread: {e}"))?;

            let sse_stop = Arc::new(AtomicBool::new(false));
            let sse_wake = Arc::new((parking_lot::Mutex::new((false, false)), parking_lot::Condvar::new()));
            let sse_handle = match beacon_client.spawn_sse_wakeup(
                Arc::clone(&sse_stop),
                Arc::clone(&sse_wake),
            ) {
                Ok(h) => Some(h),
                Err(e) => {
                    tracing::warn!(error = %e, "failed spawning beacon SSE wakeup thread; falling back to polling");
                    None
                }
            };

            let mut ingestor =
                Ingestor::new(head, backend, Arc::clone(&state), beacon_client, origin_cfg);
            let loop_res = ingestor.run_loop_with_wakeup(
                Arc::clone(&shutdown),
                Duration::from_secs(poll_secs.max(1)),
                Some(sse_wake),
            );

            sse_stop.store(true, Ordering::Relaxed);
            persister_stop.store(true, Ordering::Relaxed);
            let _ = persister_handle.join();
            let _ = sse_handle;

            if let Err(ref e) = loop_res {
                state.update_health_metrics(|m| {
                    m.halted = true;
                });
                tracing::error!(
                    error = %e,
                    "INGESTOR FATALLY HALTED — keeping HTTP server alive read-only (/healthz reports halted=true) until SIGINT/SIGTERM"
                );
                while !shutdown.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(200));
                }
                tracing::info!("shutdown signal received while halted; stopping HTTP server");
            }
            http_handle.shutdown();
            loop_res.map_err(|e| e.to_string())
        }
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ethlight-bal error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn s3_cli_overrides_work_without_endpoint_or_bucket_env_vars() {
        let args = S3Args {
            s3_endpoint: Some("https://r2.example.com".into()),
            s3_bucket: Some("my-bucket".into()),
            s3_region: Some("auto".into()),
            s3_prefix: Some("sepolia".into()),
            s3_virtual_hosted: true,
        };
        // Env has ONLY credentials — no endpoint, no bucket, no region.
        let cfg = args
            .build_client_config_with(|k| match k {
                "AWS_ACCESS_KEY_ID" => Some("AKIA_TEST".into()),
                "AWS_SECRET_ACCESS_KEY" => Some("SECRET_TEST".into()),
                _ => None,
            })
            .expect("CLI overrides should satisfy endpoint and bucket without env vars");
        assert_eq!(cfg.endpoint, "https://r2.example.com");
        assert_eq!(cfg.bucket, "my-bucket");
        assert_eq!(cfg.region, "auto");
        assert_eq!(cfg.prefix, "sepolia");
        assert!(!cfg.path_style);
    }

    #[test]
    fn persisted_checkpoint_roundtrip_and_corrupt_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(CHECKPOINT_FILENAME);
        assert_eq!(load_persisted_checkpoint(&path), None);

        let cp = B256::repeat_byte(0xab);
        save_persisted_checkpoint(&path, cp).unwrap();
        assert_eq!(load_persisted_checkpoint(&path), Some(cp));

        // Corrupt file gracefully falls back to None.
        fs::write(&path, "not-valid-hex\n").unwrap();
        assert_eq!(load_persisted_checkpoint(&path), None);

        // Zero hash is rejected.
        fs::write(&path, format!("{:#x}\n", B256::ZERO)).unwrap();
        assert_eq!(load_persisted_checkpoint(&path), None);
    }

    #[test]
    fn extract_finalized_beacon_checkpoint_computes_deterministic_ssz_root() {
        let parent = B256::repeat_byte(0x11);
        let state = B256::repeat_byte(0x22);
        let body = B256::repeat_byte(0x33);
        let json = serde_json::json!({
            "data": {
                "finalized_header": {
                    "beacon": {
                        "slot": "123456",
                        "proposer_index": "42",
                        "parent_root": format!("{parent:#x}"),
                        "state_root": format!("{state:#x}"),
                        "body_root": format!("{body:#x}"),
                    }
                }
            }
        });
        let (slot, root) =
            extract_finalized_beacon_checkpoint(json.to_string().as_bytes()).unwrap();
        assert_eq!(slot, 123_456);
        assert_eq!(
            root,
            beacon_block_header_ssz_root(123_456, 42, parent, state, body)
        );
        assert!(!root.is_zero());
    }

    #[test]
    fn resolve_origin_secret_filters_empty_values() {
        assert_eq!(resolve_origin_secret(None, None), None);
        assert_eq!(resolve_origin_secret(None, Some(String::new())), None);
        assert_eq!(resolve_origin_secret(Some(String::new()), None), None);
        assert_eq!(
            resolve_origin_secret(Some(String::new()), Some("env-secret".into())),
            Some("env-secret".into())
        );
        assert_eq!(
            resolve_origin_secret(Some("cli-secret".into()), Some("env-secret".into())),
            Some("cli-secret".into())
        );
        assert_eq!(
            resolve_origin_secret(None, Some("env-secret".into())),
            Some("env-secret".into())
        );
    }

    #[test]
    fn load_verified_header_rlp_requires_and_verifies_expected_hash() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("header.rlp");
        let raw = b"sample-header-rlp-bytes".to_vec();
        fs::write(&path, &raw).unwrap();
        let good_hash = alloy_primitives::keccak256(&raw);
        let bad_hash = B256::repeat_byte(0x42);

        // Missing --expect-block-hash must fail.
        let err_missing = load_verified_header_rlp(&path, None).unwrap_err();
        assert!(err_missing.contains("--expect-block-hash"));

        // Wrong hash must fail.
        let err_mismatch =
            load_verified_header_rlp(&path, Some(&format!("{bad_hash:#x}"))).unwrap_err();
        assert!(err_mismatch.contains("hash mismatch"));

        // Matching hash succeeds and returns exact raw bytes.
        let loaded =
            load_verified_header_rlp(&path, Some(&format!("{good_hash:#x}"))).unwrap();
        assert_eq!(loaded.as_ref(), raw.as_slice());
    }
}
