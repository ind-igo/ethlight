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
use ethlight_bal::state::{BalState, ReadView};
use ethlight_bal::tiered::TieredBackend;
use ethlight_bal::OriginConfig;
use ethlight_head::{HeadState, Network};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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
        /// Local NVMe directory for pinned contracts, split LRUs, and non-finality WAL.
        #[arg(long)]
        nvme_dir: PathBuf,
        /// Optional shared `X-Origin-Secret` header value required on non-`/healthz` requests.
        #[arg(long)]
        origin_secret: Option<String>,
        /// Poll interval in seconds for the beacon sync loop.
        #[arg(long, default_value_t = 4)]
        poll_secs: u64,
        /// Use sparse account pointer table (recommended for Sepolia/testnets; false = dense 201 MiB table for mainnet).
        #[arg(long)]
        sparse_accounts: bool,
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
        #[command(flatten)]
        s3: S3Args,
    },

    /// Export a frozen reth datadir at a finalized block into S3 packs + initial checkpoint.
    Export {
        /// Optional path to an OriginConfig TOML file.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to the frozen `reth` datadir (`db/` + `static_files/`).
        #[arg(long)]
        reth_datadir: PathBuf,
        /// Optional explicit finalized block number (asserted against reth's `Finish` checkpoint).
        #[arg(long)]
        block: Option<u64>,
        /// Use sparse account pointer table during export.
        #[arg(long)]
        sparse_accounts: bool,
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

#[derive(Debug, clap::Args)]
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
        let mut cfg = S3ClientConfig::from_env().map_err(|e| e.to_string())?;
        if let Some(ref ep) = self.s3_endpoint {
            cfg.endpoint = ep.clone();
        }
        if let Some(ref b) = self.s3_bucket {
            cfg.bucket = b.clone();
        }
        if let Some(ref r) = self.s3_region {
            cfg.region = r.clone();
        }
        if let Some(ref p) = self.s3_prefix {
            cfg.prefix = p.clone();
        }
        if self.s3_virtual_hosted {
            cfg.path_style = false;
        }
        cfg.validate().map_err(|e| e.to_string())?;
        Ok(cfg)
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
    let stripped = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    stripped.parse::<B256>().map_err(|e| format!("invalid B256 hex '{s}': {e}"))
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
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

        Command::Verify { config, sparse_accounts, s3 } => {
            let origin_cfg = load_origin_config(config.as_ref(), false)?;
            let s3_cfg = s3.build_client_config()?;
            let store = Arc::new(S3ObjectStore::new(s3_cfg).map_err(|e| e.to_string())?);
            tracing::info!("verifying S3 snapshot...");
            let report = verify_snapshot(store, origin_cfg, !sparse_accounts)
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

        Command::Export { config, reth_datadir, block, sparse_accounts, s3 } => {
            #[cfg(feature = "reth-export")]
            {
                use ethlight_bal::bootstrap::StateSnapshotSource;
                let origin_cfg = load_origin_config(config.as_ref(), false)?;
                let s3_cfg = s3.build_client_config()?;
                let store = Arc::new(S3ObjectStore::new(s3_cfg).map_err(|e| e.to_string())?);
                let src = ethlight_bal::bootstrap::RethSnapshotSource::open(&reth_datadir, block)
                    .map_err(|e| format!("open reth datadir: {e}"))?;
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
                let _ = (config, reth_datadir, block, sparse_accounts, s3);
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
            s3,
        } => {
            let origin_cfg = load_origin_config(config.as_ref(), compact)?;
            let net = Network::from_name(&network)?;
            let cp = parse_b256_hex(&checkpoint)?;
            let s3_cfg = s3.build_client_config()?;
            let store = Arc::new(S3ObjectStore::new(s3_cfg).map_err(|e| e.to_string())?);

            tracing::info!("recovering finalized PackStore from S3...");
            let packs = if sparse_accounts {
                Arc::new(
                    PackStore::recover_sparse(store, origin_cfg.clone())
                        .map_err(|e| format!("recover PackStore: {e}"))?,
                )
            } else {
                Arc::new(
                    PackStore::recover(store, origin_cfg.clone())
                        .map_err(|e| format!("recover PackStore: {e}"))?,
                )
            };

            let manifest = packs.manifest();
            tracing::info!(
                seq = manifest.seq,
                finalized_block = manifest.finalized_number,
                finalized_hash = %manifest.finalized_hash,
                state_root = %manifest.finalized_state_root,
                "recovered S3 PackStore"
            );

            let nvme = Arc::new(
                NvmeTier::open(&nvme_dir, origin_cfg.nvme.clone())
                    .map_err(|e| format!("open NvmeTier: {e}"))?,
            );
            let backend = Arc::new(TieredBackend::new(nvme, Arc::clone(&packs)));

            let initial_view = ReadView::new(
                manifest.finalized_number,
                manifest.finalized_hash,
                manifest.finalized_state_root,
                packs.upper_account_snapshot(),
                packs.upper_storage_snapshot(),
            );
            let state = Arc::new(
                BalState::new(Arc::clone(&backend), origin_cfg.clone(), initial_view)
                    .with_spill_dir(nvme_dir.join("spill")),
            );

            let beacon_client = HttpBeaconSource::with_default_timeout(&beacon);
            let bootstrap_json = beacon_client
                .fetch_bootstrap(cp)
                .map_err(|e| format!("fetch beacon bootstrap: {e}"))?;
            let head = HeadState::from_bootstrap(net, cp, &bootstrap_json, Some(now_unix_secs()))
                .map_err(|e| format!("verify beacon bootstrap: {e}"))?;
            state.set_bootstrap(cp, bootstrap_json);

            let secret = origin_secret.or_else(|| std::env::var("ETHLIGHT_ORIGIN_SECRET").ok());
            let http_handle = spawn_http_with_config(
                listen,
                http_threads,
                Arc::clone(&state),
                HttpServerConfig { origin_secret: secret },
            )
            .map_err(|e| format!("bind HTTP server on {listen}: {e}"))?;

            tracing::info!(addr = %http_handle.addr(), "HTTP origin server listening");

            let shutdown = Arc::new(AtomicBool::new(false));
            let mut ingestor = Ingestor::new(head, backend, Arc::clone(&state), beacon_client, origin_cfg);
            let loop_res = ingestor.run_loop(shutdown, Duration::from_secs(poll_secs.max(1)));
            if let Err(ref e) = loop_res {
                state.update_health_metrics(|m| {
                    m.halted = true;
                });
                tracing::error!(error = %e, "ingestor halted");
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
