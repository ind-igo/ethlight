//! Runtime configuration knobs (`docs/origin-spec.md` §9).
//!
//! All NVMe tiering, epoch-flush, GC, S3 concurrency, and retention parameters
//! are runtime-configurable without re-bootstrapping S3.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OriginConfig {
    pub nvme: NvmeConfig,
    pub packs: PacksConfig,
    pub s3: S3Config,
    pub state: StateConfig,
}

impl Default for OriginConfig {
    fn default() -> Self {
        Self {
            nvme: NvmeConfig::default(),
            packs: PacksConfig::default(),
            s3: S3Config::default(),
            state: StateConfig::default(),
        }
    }
}

impl OriginConfig {
    /// Compact ~12 GiB local NVMe profile (UniV4 + USDC + USDT + ~14.7k
    /// active contracts pinned; XEN left cold/paced).
    pub fn compact() -> Self {
        let mut cfg = Self::default();
        cfg.nvme.pin_budget_gib = 6.0;
        cfg.nvme.acct_lru_gib = 4.0;
        cfg.nvme.cold_stor_lru_gib = 2.0;
        cfg
    }

    /// Validate all runtime knobs, catching invalid thresholds before startup.
    pub fn validate(&self) -> Result<(), String> {
        if !self.nvme.pin_budget_gib.is_finite() || self.nvme.pin_budget_gib < 0.0 {
            return Err("nvme.pin_budget_gib must be finite and >= 0".into());
        }
        if !self.nvme.acct_lru_gib.is_finite() || self.nvme.acct_lru_gib < 0.0 {
            return Err("nvme.acct_lru_gib must be finite and >= 0".into());
        }
        if !self.nvme.cold_stor_lru_gib.is_finite() || self.nvme.cold_stor_lru_gib < 0.0 {
            return Err("nvme.cold_stor_lru_gib must be finite and >= 0".into());
        }
        if self.nvme.pin_ewma_half_life_blocks == 0 {
            return Err("nvme.pin_ewma_half_life_blocks must be > 0".into());
        }
        if !self.nvme.pin_promote_min_misses.is_finite() || self.nvme.pin_promote_min_misses < 0.0 {
            return Err("nvme.pin_promote_min_misses must be finite and >= 0".into());
        }
        if !self.nvme.pin_hysteresis.is_finite() || self.nvme.pin_hysteresis < 1.0 {
            return Err("nvme.pin_hysteresis must be finite and >= 1.0".into());
        }
        if self.nvme.pin_max_concurrent_jobs == 0 {
            return Err("nvme.pin_max_concurrent_jobs must be > 0".into());
        }
        if self.packs.epoch_flush_blocks == 0 {
            return Err("packs.epoch_flush_blocks must be > 0".into());
        }
        if self.packs.checkpoint_every_epochs == 0 {
            return Err("packs.checkpoint_every_epochs must be > 0".into());
        }
        if !(-7..=22).contains(&self.packs.zstd_level) {
            return Err("packs.zstd_level must be in -7..=22".into());
        }
        if !self.packs.gc_live_ratio.is_finite()
            || self.packs.gc_live_ratio <= 0.0
            || self.packs.gc_live_ratio >= 1.0
        {
            return Err("packs.gc_live_ratio must be in (0, 1)".into());
        }
        if self.packs.gc_delete_delay_epochs == 0 {
            return Err("packs.gc_delete_delay_epochs must be >= 1 (in-flight ReadView safety)".into());
        }
        if self.s3.max_in_flight == 0 {
            return Err("s3.max_in_flight must be > 0".into());
        }
        if self.state.retention_blocks < self.packs.epoch_flush_blocks {
            return Err("state.retention_blocks must be >= packs.epoch_flush_blocks".into());
        }
        if self.state.max_unfinalized_blocks == 0 {
            return Err("state.max_unfinalized_blocks must be > 0".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NvmeConfig {
    /// Local NVMe budget for Pareto-pinned hot contracts (GiB). `0.0` disables pinning.
    pub pin_budget_gib: f64,
    /// Local NVMe LRU budget for depth-6 account subtrees (GiB).
    pub acct_lru_gib: f64,
    /// Local NVMe LRU budget for unpinned storage subtrees (GiB).
    pub cold_stor_lru_gib: f64,
    /// EWMA decay half-life in blocks (~6 h = 1800 blocks) for miss-density scoring.
    pub pin_ewma_half_life_blocks: u64,
    /// Minimum EWMA misses before a cold contract is eligible for pinning.
    pub pin_promote_min_misses: f64,
    /// Required `misses/byte` score ratio over the lowest pinned contract to swap.
    pub pin_hysteresis: f64,
    /// Max parallel background contract-promotion streams.
    pub pin_max_concurrent_jobs: usize,
}

impl Default for NvmeConfig {
    fn default() -> Self {
        Self {
            pin_budget_gib: 24.0,
            acct_lru_gib: 4.0,
            cold_stor_lru_gib: 2.0,
            pin_ewma_half_life_blocks: 1_800,
            pin_promote_min_misses: 8.0,
            pin_hysteresis: 1.5,
            pin_max_concurrent_jobs: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PacksConfig {
    /// Finalized blocks coalesced per immutable S3 epoch pack.
    pub epoch_flush_blocks: u64,
    /// Epochs between full pointer-index + upper-trie checkpoints (~5 h at 24 × 64 blocks).
    pub checkpoint_every_epochs: u64,
    /// Zstd compression level for packed subtree blobs and checkpoints.
    pub zstd_level: i32,
    /// Trigger generational GC when a mutable pack's `live_bytes / total_bytes` drops below this.
    pub gc_live_ratio: f64,
    /// Minimum pack size (MiB) eligible for GC.
    pub gc_min_pack_mib: u64,
    /// Epochs to keep a GC-superseded pack before deleting it (in-flight `ReadView` safety).
    pub gc_delete_delay_epochs: u64,
    /// Largest contract (MiB of zstd storage) that may be re-split to a deeper `PackDepth`.
    /// A re-split holds the contract's whole storage trie in RAM, so size this to the host.
    pub max_resplit_zstd_mib: u64,
}

impl Default for PacksConfig {
    fn default() -> Self {
        Self {
            epoch_flush_blocks: 64,
            checkpoint_every_epochs: 24,
            zstd_level: 3,
            gc_live_ratio: 0.50,
            gc_min_pack_mib: 16,
            gc_delete_delay_epochs: 1,
            max_resplit_zstd_mib: 256,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct S3Config {
    /// Max concurrent S3 range GETs during BAL prefetch and tile fills.
    pub max_in_flight: usize,
    /// Optional token-bucket RPS ceiling (`0` = unlimited for R2/GCS; e.g. `400` for Hetzner).
    pub max_rps: u32,
}

impl Default for S3Config {
    fn default() -> Self {
        Self { max_in_flight: 64, max_rps: 0 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StateConfig {
    /// Recent finalized/intermediate node retention window in RAM (blocks).
    pub retention_blocks: u64,
    /// Maximum unfinalized blocks kept in RAM before marking `/healthz` degraded.
    #[serde(alias = "unfinalized_spill_blocks")]
    pub max_unfinalized_blocks: u64,
}

impl Default for StateConfig {
    fn default() -> Self {
        Self { retention_blocks: 64, max_unfinalized_blocks: 512 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_and_compact_configs_validate() {
        OriginConfig::default().validate().unwrap();
        OriginConfig::compact().validate().unwrap();
    }

    #[test]
    fn validate_rejects_non_finite_or_negative_pin_promote_min_misses() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01, -1.0] {
            let mut cfg = OriginConfig::default();
            cfg.nvme.pin_promote_min_misses = bad;
            let err = cfg.validate().unwrap_err();
            assert!(
                err.contains("pin_promote_min_misses"),
                "expected pin_promote_min_misses error for {bad}, got: {err}"
            );
        }

        let mut ok_zero = OriginConfig::default();
        ok_zero.nvme.pin_promote_min_misses = 0.0;
        ok_zero.validate().unwrap();
    }

    #[test]
    fn validate_rejects_out_of_range_zstd_level() {
        for bad in [i32::MIN, -100, -8, 23, 100, i32::MAX] {
            let mut cfg = OriginConfig::default();
            cfg.packs.zstd_level = bad;
            let err = cfg.validate().unwrap_err();
            assert!(
                err.contains("zstd_level"),
                "expected zstd_level error for {bad}, got: {err}"
            );
        }

        for good in [-7, -1, 0, 1, 3, 19, 22] {
            let mut cfg = OriginConfig::default();
            cfg.packs.zstd_level = good;
            cfg.validate().unwrap();
        }
    }
}
