//! A finalized execution head from three recorded beacon light-client
//! responses, verified offline against one trust input, a checkpoint block
//! root:
//!
//! - `bootstrap.json`: `/eth/v1/beacon/light_client/bootstrap/<checkpoint>`,
//!   the checkpoint's header and sync committee.
//! - `updates.json`: `/eth/v1/beacon/light_client/updates`, one update per
//!   sync-committee period from the checkpoint's up to the one before the
//!   finality update was signed in (often none), each handing over to the
//!   next committee.
//! - `finality.json`: `/eth/v1/beacon/light_client/finality_update`, the
//!   finalized header two thirds of the committee signed.
//!
//! The proofs and signatures are checked by `helios-consensus-core`. A
//! recording is judged as of when it was signed: its signatures don't
//! expire, so freshness is the caller's call ([`Head::signed_at`]).

use alloy_primitives::{fixed_bytes, B256};
use helios_consensus_core::{
    apply_bootstrap, apply_update, calc_sync_period,
    consensus_spec::MainnetConsensusSpec as Spec,
    get_bits,
    types::{Bootstrap, FinalityUpdate, Fork, Forks, LightClientStore, Update},
    verify_bootstrap, verify_finality_update, verify_update,
};
use serde::de::DeserializeOwned;
use std::path::Path;

const GENESIS_TIME: u64 = 1_606_824_023;
const GENESIS_ROOT: B256 =
    fixed_bytes!("4b363db94e286120d76eb905340fdd4e54bfe9f06bf33ff6cf5ad27f511bfe95");

/// Mainnet's fork schedule: picks each object's SSZ layout and signing domain.
fn forks() -> Forks {
    let fork = |epoch, v: [u8; 4]| Fork { epoch, fork_version: v.into() };
    Forks {
        genesis: fork(0, [0, 0, 0, 0]),
        altair: fork(74_240, [1, 0, 0, 0]),
        bellatrix: fork(144_896, [2, 0, 0, 0]),
        capella: fork(194_048, [3, 0, 0, 0]),
        deneb: fork(269_568, [4, 0, 0, 0]),
        electra: fork(364_032, [5, 0, 0, 0]),
        fulu: fork(411_392, [6, 0, 0, 0]),
        gloas: fork(u64::MAX, [7, 0, 0, 0]),
    }
}

/// The verified finalized execution block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Head {
    pub number: u64,
    pub hash: B256,
    pub state_root: B256,
    pub timestamp: u64,
    /// Sync-committee members that signed, of 512.
    pub participants: u64,
    /// Unix time at the end of the slot the finality update was signed in.
    pub signed_at: u64,
    /// Beacon slot of the finalized header.
    pub slot: u64,
    /// Beacon slot of the bootstrap checkpoint header.
    pub checkpoint_slot: u64,
}

fn data<T: DeserializeOwned>(mut v: serde_json::Value, what: &str) -> Result<T, String> {
    serde_json::from_value(v["data"].take()).map_err(|e| format!("{what}: {e}"))
}

fn parse(bytes: &[u8], name: &str) -> Result<serde_json::Value, String> {
    serde_json::from_slice(bytes).map_err(|e| format!("{name}: {e}"))
}

fn load(dir: &Path, name: &str) -> Result<Vec<u8>, String> {
    std::fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"))
}

/// Verify recorded beacon light-client JSON bytes from `checkpoint` without
/// filesystem access (usable both natively and in WebAssembly).
pub fn verify_bytes(
    checkpoint: B256,
    bootstrap_json: &[u8],
    updates_json: &[u8],
    finality_json: &[u8],
) -> Result<Head, String> {
    let forks = forks();
    let bootstrap: Bootstrap<Spec> = data(parse(bootstrap_json, "bootstrap.json")?, "bootstrap")?;
    verify_bootstrap::<Spec>(&bootstrap, checkpoint, &forks).map_err(|e| format!("bootstrap: {e}"))?;
    let mut store = LightClientStore::<Spec>::default();
    apply_bootstrap::<Spec>(&mut store, &bootstrap);
    let checkpoint_slot = bootstrap.header().beacon().slot;
    let first = calc_sync_period::<Spec>(checkpoint_slot);

    let finality: FinalityUpdate<Spec> = data(parse(finality_json, "finality.json")?, "finality")?;
    let sig_slot = *finality.signature_slot();
    let signed = calc_sync_period::<Spec>(sig_slot);
    if signed < first {
        return Err(format!("finality: signature period {signed} is before checkpoint period {first}"));
    }
    // Judged as of the slot after signing, when it was fresh.
    let now_slot = sig_slot.checked_add(1).ok_or("finality: signature slot overflow")?;

    let serde_json::Value::Array(updates) = parse(updates_json, "updates.json")? else {
        return Err("updates.json: not a list".into());
    };
    let mut updates = updates.into_iter();
    for period in first..signed {
        let v = updates.next().ok_or(format!("updates.json: no update for period {period}"))?;
        let u: Update<Spec> = data(v, "update")?;
        let attested = calc_sync_period::<Spec>(u.attested_header().beacon().slot);
        if attested != period {
            return Err(format!("update for period {period} attests period {attested}"));
        }
        let u_bits = get_bits::<Spec>(&u.sync_aggregate().sync_committee_bits);
        if u_bits * 3 < 512 * 2 {
            return Err(format!("update {period}: {u_bits} of 512 signed, under two thirds"));
        }
        verify_update::<Spec>(&u, now_slot, &store, GENESIS_ROOT, &forks)
            .map_err(|e| format!("update {period}: {e}"))?;
        apply_update::<Spec>(&mut store, &u);
    }

    verify_finality_update::<Spec>(&finality, now_slot, &store, GENESIS_ROOT, &forks)
        .map_err(|e| format!("finality: {e}"))?;
    // Helios leaves the two-thirds quorum to applying an update to a store,
    // which this skips.
    let participants = get_bits::<Spec>(&finality.sync_aggregate().sync_committee_bits);
    if participants * 3 < 512 * 2 {
        return Err(format!("finality: {participants} of 512 signed, under two thirds"));
    }
    let header = finality.finalized_header();
    // Helios reads slot 0 as "no finalized header" and checks none of its proofs.
    let slot = header.beacon().slot;
    if slot == 0 || slot < checkpoint_slot {
        return Err(format!("finality: slot {slot} is before the checkpoint"));
    }
    let exec = header.execution().map_err(|_| "finality: no execution payload")?;
    Ok(Head {
        number: *exec.block_number(),
        hash: *exec.block_hash(),
        state_root: *exec.state_root(),
        timestamp: *exec.timestamp(),
        participants,
        signed_at: GENESIS_TIME + now_slot * 12,
        slot,
        checkpoint_slot,
    })
}

/// Verify the recording in `dir` from `checkpoint`: the bootstrap proves the
/// checkpoint's committee, each update hands over to the next, and the
/// finality update is signed by the committee of its period.
pub fn verify(dir: &Path, checkpoint: B256) -> Result<Head, String> {
    let bootstrap = load(dir, "bootstrap.json")?;
    let updates = load(dir, "updates.json")?;
    let finality = load(dir, "finality.json")?;
    verify_bytes(checkpoint, &bootstrap, &updates, &finality)
}

#[cfg(feature = "record")]
fn get(agent: &ureq::Agent, url: &str) -> Result<serde_json::Value, String> {
    let mut res = agent.get(url).call().map_err(|e| format!("{url}: {e}"))?;
    let bytes = res.body_mut().read_to_vec().map_err(|e| format!("{url}: {e}"))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{url}: {e}"))
}

#[cfg(feature = "record")]
fn save(dir: &Path, name: &str, v: &serde_json::Value) -> Result<(), String> {
    std::fs::write(dir.join(name), v.to_string()).map_err(|e| format!("{name}: {e}"))
}

/// Record a head from a beacon node into `dir`, returning the checkpoint:
/// the node's current finalized checkpoint, taken on trust. Pin your own
/// for anything but a demo.
#[cfg(feature = "record")]
pub fn record(beacon: &str, dir: &Path) -> Result<B256, String> {
    let agent: ureq::Agent = ureq::Agent::config_builder().http_status_as_error(true).build().into();
    let beacon = beacon.trim_end_matches('/');
    let cp = get(&agent, &format!("{beacon}/eth/v1/beacon/states/finalized/finality_checkpoints"))?;
    let checkpoint: B256 = serde_json::from_value(cp["data"]["finalized"]["root"].clone())
        .map_err(|e| format!("finality_checkpoints: {e}"))?;
    let bootstrap = get(&agent, &format!("{beacon}/eth/v1/beacon/light_client/bootstrap/{checkpoint}"))?;
    let finality = get(&agent, &format!("{beacon}/eth/v1/beacon/light_client/finality_update"))?;
    let slot = |v: &serde_json::Value, path: &[&str]| -> Result<u64, String> {
        path.iter().fold(v, |v, k| &v[k]).as_str().and_then(|s| s.parse().ok()).ok_or(format!("no {}", path.join(".")))
    };
    let first = calc_sync_period::<Spec>(slot(&bootstrap, &["data", "header", "beacon", "slot"])?);
    let signed = calc_sync_period::<Spec>(slot(&finality, &["data", "signature_slot"])?);
    let updates = if signed > first {
        get(&agent, &format!("{beacon}/eth/v1/beacon/light_client/updates?start_period={first}&count={}", signed - first))?
    } else {
        serde_json::Value::Array(vec![])
    };
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    save(dir, "bootstrap.json", &bootstrap)?;
    save(dir, "updates.json", &updates)?;
    save(dir, "finality.json", &finality)?;
    Ok(checkpoint)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHECKPOINT: B256 =
        fixed_bytes!("1d68d87a9d6cb312fd980bfc7c61491b4750145f0b2b69b051808269a2d4f7e5");

    fn fixture() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
    }

    #[test]
    fn verifies_the_recorded_mainnet_head() {
        let h = verify(&fixture(), CHECKPOINT).unwrap();
        assert_eq!(h.number, 26_460_850);
        assert_eq!(h.hash, fixed_bytes!("1a3af4310056f7f82d94e70ea593d6971752c676a94555faff4394e6998a7339"));
        assert_eq!(h.state_root, fixed_bytes!("f051ece36f51c97966793af115402506cf1a20c1f652f303b4d1095000271af3"));
        assert_eq!(h.participants, 512);
        assert_eq!(h.slot, 15_700_704);
        assert_eq!(h.checkpoint_slot, 15_700_640);
    }

    #[test]
    fn rejects_tampered_checkpoint_signature_or_state_root() {
        let boot = std::fs::read(fixture().join("bootstrap.json")).unwrap();
        let upd = std::fs::read(fixture().join("updates.json")).unwrap();
        let fin = std::fs::read(fixture().join("finality.json")).unwrap();

        // Wrong checkpoint
        assert!(verify_bytes(B256::repeat_byte(1), &boot, &upd, &fin).is_err());

        // Tampered state_root in finality
        let fin_str = String::from_utf8(fin.clone()).unwrap();
        let bad_root = fin_str.replace(
            "f051ece36f51c97966793af115402506cf1a20c1f652f303b4d1095000271af3",
            "f051ece36f51c97966793af115402506cf1a20c1f652f303b4d1095000271af4",
        );
        let r = verify_bytes(CHECKPOINT, &boot, &upd, bad_root.as_bytes());
        assert!(r.as_ref().is_err_and(|e| e.starts_with("finality:")), "{r:?}");

        // Tampered BLS aggregate signature in finality
        let bad_sig = fin_str.replace("0x89df6dad", "0x89df6dae");
        let r = verify_bytes(CHECKPOINT, &boot, &upd, bad_sig.as_bytes());
        assert!(r.as_ref().is_err_and(|e| e.starts_with("finality:")), "{r:?}");

        // Tampered sync committee pubkey in bootstrap
        let boot_str = String::from_utf8(boot.clone()).unwrap();
        let bad_boot = boot_str.replace("0xb7266a98", "0xb7266a99");
        let r = verify_bytes(CHECKPOINT, bad_boot.as_bytes(), &upd, &fin);
        assert!(r.as_ref().is_err_and(|e| e.starts_with("bootstrap:")), "{r:?}");
    }
}
