//! Verified Ethereum execution heads from beacon light-client updates.
//!
//! Supports both:
//! - **Pre-Gloas (Capella/Deneb/Electra/Fulu):** the beacon light-client header
//!   embeds the `ExecutionPayloadHeader` directly (`state_root`, `block_number`,
//!   `block_hash`).
//! - **Gloas (EIP-7732, active on Sepolia):** the beacon light-client header
//!   proves the settled execution block hash (`parent_block_hash` in the signed
//!   payload bid), which is then resolved to a hash-checked canonical RLP
//!   execution header (either directly or reconstructed from a Beacon API Gloas
//!   `ExecutionPayloadEnvelope`, which also carries the verified EIP-7928 BAL).
//!
//! Security invariants enforced across all updates (`docs/origin-spec.md` §3):
//! - Fixed **≥ 342 of 512** sync-committee quorum for **both** finalized and
//!   optimistic updates (stricter than Helios's adaptive optimistic threshold).
//! - Real wall-clock freshness & weak-subjectivity checkpoint age checks when
//!   `now_unix` is provided (offline recording mode passes `None`).
//! - Strict monotonicity on finalized and attested beacon slots, tracking
//!   `(beacon_slot, selected_el_hash, finalized_el_hash)` separately so skipped
//!   slots, withheld/`EMPTY` payloads, and unfinalized EL reorgs are handled
//!   cleanly.

pub mod header;

pub use header::{
    resolve_gloas_envelope_with, verify_gloas_envelope, verify_rlp_header,
    verify_unanchored_gloas_envelope, VerifiedEnvelope, VerifiedExecutionHeader,
};

use alloy_primitives::{fixed_bytes, B256};
use helios_consensus_core::{
    apply_bootstrap, apply_finality_update, apply_optimistic_update, apply_update, calc_sync_period,
    consensus_spec::MainnetConsensusSpec as Spec,
    get_bits,
    types::{
        Bootstrap, FinalityUpdate, Fork, Forks, LightClientHeader, LightClientStore,
        OptimisticUpdate, Update,
    },
    verify_bootstrap, verify_finality_update, verify_optimistic_update, verify_update,
};
use serde::de::DeserializeOwned;
use std::path::Path;

/// Sync-committee size and strict two-thirds quorum (342 of 512).
pub const SYNC_COMMITTEE_SIZE: u64 = 512;
pub const MIN_QUORUM: u64 = 342;
/// Seconds per beacon slot.
pub const SECONDS_PER_SLOT: u64 = 12;
/// Default weak-subjectivity checkpoint max age (14 days).
pub const MAX_CHECKPOINT_AGE_SECS: u64 = 1_209_600;

/// Supported Ethereum beacon networks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Network {
    Mainnet,
    Sepolia,
    Hoodi,
}

impl Network {
    pub fn from_name(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "mainnet" => Ok(Self::Mainnet),
            "sepolia" => Ok(Self::Sepolia),
            "hoodi" => Ok(Self::Hoodi),
            _ => Err(format!("unknown network: {s}")),
        }
    }

    pub const fn genesis_time(self) -> u64 {
        match self {
            Self::Mainnet => 1_606_824_023,
            Self::Sepolia => 1_655_733_600,
            Self::Hoodi => 1_742_213_400,
        }
    }

    pub const fn genesis_root(self) -> B256 {
        match self {
            Self::Mainnet => {
                fixed_bytes!("4b363db94e286120d76eb905340fdd4e54bfe9f06bf33ff6cf5ad27f511bfe95")
            }
            Self::Sepolia => {
                fixed_bytes!("d8ea171f3c94aea21ebc42a1ed61052acf3f9209c00e4efbaaddac09ed9b8078")
            }
            Self::Hoodi => {
                fixed_bytes!("212f13fc4df078b6cb7db228f1c8307566dcecf900867401a92023d7ba99cb5f")
            }
        }
    }

    pub fn forks(self) -> Forks {
        let fork = |epoch, v: [u8; 4]| Fork { epoch, fork_version: v.into() };
        match self {
            Self::Mainnet => Forks {
                genesis: fork(0, [0, 0, 0, 0]),
                altair: fork(74_240, [1, 0, 0, 0]),
                bellatrix: fork(144_896, [2, 0, 0, 0]),
                capella: fork(194_048, [3, 0, 0, 0]),
                deneb: fork(269_568, [4, 0, 0, 0]),
                electra: fork(364_032, [5, 0, 0, 0]),
                fulu: fork(411_392, [6, 0, 0, 0]),
                gloas: fork(u64::MAX, [7, 0, 0, 0]),
            },
            Self::Sepolia => Forks {
                genesis: fork(0, [0x90, 0, 0, 0x69]),
                altair: fork(50, [0x90, 0, 0, 0x70]),
                bellatrix: fork(100, [0x90, 0, 0, 0x71]),
                capella: fork(56_832, [0x90, 0, 0, 0x72]),
                deneb: fork(132_608, [0x90, 0, 0, 0x73]),
                electra: fork(222_464, [0x90, 0, 0, 0x74]),
                fulu: fork(272_640, [0x90, 0, 0, 0x75]),
                gloas: fork(353_024, [0x90, 0, 0, 0x76]),
            },
            Self::Hoodi => Forks {
                genesis: fork(0, [0x10, 0, 0x09, 0x10]),
                altair: fork(0, [0x20, 0, 0x09, 0x10]),
                bellatrix: fork(0, [0x30, 0, 0x09, 0x10]),
                capella: fork(0, [0x40, 0, 0x09, 0x10]),
                deneb: fork(0, [0x50, 0, 0x09, 0x10]),
                electra: fork(2_048, [0x60, 0, 0x09, 0x10]),
                fulu: fork(50_688, [0x70, 0, 0x09, 0x10]),
                gloas: fork(u64::MAX, [0x80, 0, 0x09, 0x10]),
            },
        }
    }

    pub const fn max_checkpoint_age(self) -> u64 {
        MAX_CHECKPOINT_AGE_SECS
    }

    pub fn slot_at(self, unix_secs: u64) -> Result<u64, String> {
        let since = unix_secs
            .checked_sub(self.genesis_time())
            .ok_or_else(|| format!("clock {unix_secs} is before genesis {}", self.genesis_time()))?;
        Ok(since / SECONDS_PER_SLOT)
    }

    pub fn slot_time(self, slot: u64) -> u64 {
        self.genesis_time().saturating_add(slot.saturating_mul(SECONDS_PER_SLOT))
    }
}

/// Execution-block reference extracted from a verified beacon light-client header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionRef {
    pub beacon_slot: u64,
    /// Beacon `parent_root` of the header (starting point to locate the
    /// carrying Gloas execution payload envelope).
    pub beacon_parent_root: B256,
    /// Authenticated execution block hash (`parent_block_hash` under Gloas;
    /// embedded `ExecutionPayloadHeader.block_hash` pre-Gloas).
    pub el_hash: B256,
    /// Embedded execution fields, present pre-Gloas and `None` under Gloas.
    pub embedded: Option<EmbeddedExecution>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddedExecution {
    pub number: u64,
    pub state_root: B256,
    pub timestamp: u64,
}

fn extract_execution_ref(header: &LightClientHeader, forks: &Forks) -> Result<ExecutionRef, String> {
    let beacon = header.beacon();
    let epoch = beacon.slot / 32;
    match header {
        LightClientHeader::Gloas(h) => Ok(ExecutionRef {
            beacon_slot: beacon.slot,
            beacon_parent_root: beacon.parent_root,
            el_hash: h.execution_block_hash,
            embedded: None,
        }),
        _ if epoch >= forks.gloas.epoch => {
            Err(format!("expected Gloas light-client header at slot {}", beacon.slot))
        }
        _ => {
            let exec = header.execution().map_err(|_| "header has no execution payload")?;
            Ok(ExecutionRef {
                beacon_slot: beacon.slot,
                beacon_parent_root: beacon.parent_root,
                el_hash: *exec.block_hash(),
                embedded: Some(EmbeddedExecution {
                    number: *exec.block_number(),
                    state_root: *exec.state_root(),
                    timestamp: *exec.timestamp(),
                }),
            })
        }
    }
}

/// Outcome of applying a verified optimistic update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptimisticAdvance {
    pub exec: ExecutionRef,
    pub participants: u64,
    pub signed_at: u64,
    /// True if `exec.el_hash` changed from the previously selected EL hash.
    /// False on withheld / `EMPTY` payloads where beacon slot advances but the
    /// settled execution head repeats.
    pub el_changed: bool,
    /// Number of skipped beacon slots between the previous attested slot and
    /// this one (`0` for consecutive slots).
    pub skipped_slots: u64,
}

/// Outcome of applying a verified finality update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FinalityAdvance {
    pub finalized: ExecutionRef,
    pub attested: ExecutionRef,
    pub participants: u64,
    pub signed_at: u64,
    pub finalized_advanced: bool,
}

/// Live monotonic beacon light-client verifier supporting both pre-Gloas and
/// Gloas (EIP-7732) networks.
#[derive(Debug, Clone)]
pub struct HeadState {
    pub network: Network,
    forks: Forks,
    store: LightClientStore<Spec>,
    pub checkpoint_slot: u64,
    pub beacon_slot: u64,
    pub selected: ExecutionRef,
    pub finalized: ExecutionRef,
    pub participants: u64,
    pub signed_at: u64,
}

impl HeadState {
    /// Bootstrap from a trusted checkpoint root.
    ///
    /// Pass `now_unix: Some(unix_secs)` in live mode to enforce weak-subjectivity
    /// checkpoint age and future-slot checks; pass `None` for offline recordings.
    pub fn from_bootstrap(
        network: Network,
        checkpoint: B256,
        bootstrap_json: &[u8],
        now_unix: Option<u64>,
    ) -> Result<Self, String> {
        let forks = network.forks();
        let bootstrap: Bootstrap<Spec> =
            data(parse(bootstrap_json, "bootstrap.json")?, "bootstrap")?;
        verify_bootstrap::<Spec>(&bootstrap, checkpoint, &forks)
            .map_err(|e| format!("bootstrap: {e}"))?;

        let header = bootstrap.header();
        let checkpoint_slot = header.beacon().slot;
        if let Some(now) = now_unix {
            let cp_time = network.slot_time(checkpoint_slot);
            if cp_time > now.saturating_add(SECONDS_PER_SLOT) {
                return Err(format!(
                    "bootstrap: checkpoint slot {checkpoint_slot} is in the future"
                ));
            }
            if now.saturating_sub(cp_time) > network.max_checkpoint_age() {
                return Err(format!(
                    "bootstrap: checkpoint slot {checkpoint_slot} is older than weak-subjectivity limit ({}s)",
                    network.max_checkpoint_age()
                ));
            }
        }

        let exec = extract_execution_ref(&header, &forks)?;
        let mut store = LightClientStore::<Spec>::default();
        apply_bootstrap::<Spec>(&mut store, &bootstrap);

        Ok(Self {
            network,
            forks,
            store,
            checkpoint_slot,
            beacon_slot: checkpoint_slot,
            selected: exec,
            finalized: exec,
            participants: 0,
            signed_at: network.slot_time(checkpoint_slot),
        })
    }

    pub fn current_period(&self) -> u64 {
        calc_sync_period::<Spec>(self.finalized.beacon_slot)
    }

    /// Highest sync-committee period currently verifiable by `self.store`
    /// (`current_period()` if only `current_sync_committee` is installed, or
    /// `current_period() + 1` once `next_sync_committee` is already installed).
    pub fn max_verifiable_period(&self) -> u64 {
        self.current_period().saturating_add(u64::from(self.store.next_sync_committee.is_some()))
    }

    /// Apply one sync-committee period update (`updates.json` element).
    pub fn apply_period_update(
        &mut self,
        update_value: serde_json::Value,
        now_unix: Option<u64>,
    ) -> Result<(), String> {
        let u: Update<Spec> = data(update_value, "update")?;
        let sig_slot = *u.signature_slot();
        let expected_slot = self.expected_slot(sig_slot, now_unix)?;
        let bits = get_bits::<Spec>(&u.sync_aggregate().sync_committee_bits);
        check_quorum("update", bits)?;

        verify_update::<Spec>(
            &u,
            expected_slot,
            &self.store,
            self.network.genesis_root(),
            &self.forks,
        )
        .map_err(|e| format!("update: {e}"))?;
        let mut next_store = self.store.clone();
        apply_update::<Spec>(&mut next_store, &u);
        let fin = extract_execution_ref(&next_store.finalized_header, &self.forks)?;
        self.store = next_store;
        if fin.beacon_slot > self.finalized.beacon_slot {
            self.finalized = fin;
        }
        if fin.beacon_slot > self.beacon_slot {
            self.beacon_slot = fin.beacon_slot;
            self.selected = fin;
        }
        Ok(())
    }

    /// Apply a sequence of period updates from a JSON array (`updates.json`)
    /// advancing sync committees up to `target_period`.
    pub fn apply_period_updates_json(
        &mut self,
        updates_json: &[u8],
        target_period: u64,
        now_unix: Option<u64>,
    ) -> Result<(), String> {
        let start = self.max_verifiable_period();
        if target_period <= start {
            return Ok(());
        }
        let serde_json::Value::Array(updates) = parse(updates_json, "updates.json")? else {
            return Err("updates.json: not a list".into());
        };
        let mut iter = updates.into_iter();
        for period in start..target_period {
            let v = iter.next().ok_or_else(|| format!("updates.json: no update for period {period}"))?;
            let u: Update<Spec> = data(v, "update")?;
            let attested_period = calc_sync_period::<Spec>(u.attested_header().beacon().slot);
            if attested_period != period {
                return Err(format!("update for period {period} attests period {attested_period}"));
            }
            let sig_slot = *u.signature_slot();
            let expected_slot = self.expected_slot(sig_slot, now_unix)?;
            let bits = get_bits::<Spec>(&u.sync_aggregate().sync_committee_bits);
            check_quorum(&format!("update {period}"), bits)?;
            verify_update::<Spec>(
                &u,
                expected_slot,
                &self.store,
                self.network.genesis_root(),
                &self.forks,
            )
            .map_err(|e| format!("update {period}: {e}"))?;
            let mut next_store = self.store.clone();
            apply_update::<Spec>(&mut next_store, &u);
            let fin = extract_execution_ref(&next_store.finalized_header, &self.forks)?;
            let next_fin_slot = fin.beacon_slot.max(self.finalized.beacon_slot);
            let next_max_period = calc_sync_period::<Spec>(next_fin_slot)
                .saturating_add(u64::from(next_store.next_sync_committee.is_some()));
            if next_max_period < period.saturating_add(1) {
                return Err(format!(
                    "update {period}: did not advance verifiable sync-committee period (max_verifiable_period={next_max_period})"
                ));
            }
            self.store = next_store;
            if fin.beacon_slot > self.finalized.beacon_slot {
                self.finalized = fin;
            }
            if fin.beacon_slot > self.beacon_slot {
                self.beacon_slot = fin.beacon_slot;
                self.selected = fin;
            }
            debug_assert!(self.max_verifiable_period() >= period.saturating_add(1));
        }
        Ok(())
    }

    /// Verify and apply a finality update (strict ≥ 342/512 quorum, monotonic).
    pub fn apply_finality_update(
        &mut self,
        finality_json: &[u8],
        now_unix: Option<u64>,
    ) -> Result<FinalityAdvance, String> {
        let finality: FinalityUpdate<Spec> =
            data(parse(finality_json, "finality.json")?, "finality")?;
        let sig_slot = *finality.signature_slot();
        let expected_slot = self.expected_slot(sig_slot, now_unix)?;

        let participants = get_bits::<Spec>(&finality.sync_aggregate().sync_committee_bits);
        check_quorum("finality", participants)?;

        verify_finality_update::<Spec>(
            &finality,
            expected_slot,
            &self.store,
            self.network.genesis_root(),
            &self.forks,
        )
        .map_err(|e| format!("finality: {e}"))?;

        let fin_header = finality.finalized_header();
        let fin_slot = fin_header.beacon().slot;
        if fin_slot == 0 || fin_slot < self.checkpoint_slot {
            return Err(format!("finality: slot {fin_slot} is before checkpoint {}", self.checkpoint_slot));
        }
        if fin_slot < self.finalized.beacon_slot {
            return Err(format!(
                "finality: slot {fin_slot} regresses behind {}",
                self.finalized.beacon_slot
            ));
        }
        let finalized = extract_execution_ref(&fin_header, &self.forks)?;
        let attested = extract_execution_ref(&finality.attested_header(), &self.forks)?;

        if fin_slot == self.finalized.beacon_slot && finalized != self.finalized {
            return Err(format!(
                "finality: same-slot equivocation at slot {fin_slot} (el_hash {:#x} != {:#x})",
                finalized.el_hash, self.finalized.el_hash
            ));
        }
        if attested.beacon_slot == self.beacon_slot && attested != self.selected {
            return Err(format!(
                "finality: attested same-slot equivocation at slot {} (el_hash {:#x} != {:#x})",
                attested.beacon_slot, attested.el_hash, self.selected.el_hash
            ));
        }

        let signed_slot = sig_slot.checked_add(1).ok_or("finality: signature slot overflow")?;
        let new_signed_at = self.network.slot_time(signed_slot);
        let finalized_advanced = finalized.beacon_slot > self.finalized.beacon_slot;
        let attested_advanced = attested.beacon_slot > self.beacon_slot;

        apply_finality_update::<Spec>(&mut self.store, &finality);

        if finalized_advanced {
            self.finalized = finalized;
        }
        if attested_advanced {
            self.beacon_slot = attested.beacon_slot;
            self.selected = attested;
        }
        if finalized_advanced || attested_advanced || new_signed_at > self.signed_at {
            self.participants = participants;
            self.signed_at = new_signed_at;
        }

        Ok(FinalityAdvance {
            finalized: self.finalized,
            attested,
            participants: self.participants,
            signed_at: self.signed_at,
            finalized_advanced,
        })
    }

    /// Verify and apply an optimistic update.
    ///
    /// Enforces the same fixed **≥ 342/512** quorum as finality updates and
    /// tracks `(beacon_slot, selected.el_hash)` independently of `finalized`,
    /// cleanly handling skipped slots, withheld/`EMPTY` payloads (repeated
    /// `el_hash`), and unfinalized EL reorgs.
    pub fn apply_optimistic_update(
        &mut self,
        optimistic_json: &[u8],
        now_unix: Option<u64>,
    ) -> Result<OptimisticAdvance, String> {
        let opt: OptimisticUpdate<Spec> =
            data(parse(optimistic_json, "optimistic.json")?, "optimistic")?;
        let sig_slot = *opt.signature_slot();
        let expected_slot = self.expected_slot(sig_slot, now_unix)?;

        let participants = get_bits::<Spec>(&opt.sync_aggregate().sync_committee_bits);
        check_quorum("optimistic", participants)?;

        verify_optimistic_update::<Spec>(
            &opt,
            expected_slot,
            &self.store,
            self.network.genesis_root(),
            &self.forks,
        )
        .map_err(|e| format!("optimistic: {e}"))?;

        let attested_header = opt.attested_header();
        let exec = extract_execution_ref(&attested_header, &self.forks)?;
        // Validate slot monotonicity BEFORE mutating Helios's store.
        let adv = self.advance_optimistic(exec, participants, sig_slot)?;
        apply_optimistic_update::<Spec>(&mut self.store, &opt);
        Ok(adv)
    }

    fn advance_optimistic(
        &mut self,
        exec: ExecutionRef,
        participants: u64,
        sig_slot: u64,
    ) -> Result<OptimisticAdvance, String> {
        let slot = exec.beacon_slot;
        if slot < self.beacon_slot {
            return Err(format!(
                "optimistic: slot {slot} regresses behind current beacon slot {}",
                self.beacon_slot
            ));
        }
        let signed_slot = sig_slot.checked_add(1).ok_or("optimistic: signature slot overflow")?;
        let new_signed_at = self.network.slot_time(signed_slot);
        if slot == self.beacon_slot {
            if exec != self.selected {
                return Err(format!(
                    "optimistic: same-slot equivocation at slot {slot} (el_hash {:#x} != {:#x})",
                    exec.el_hash, self.selected.el_hash
                ));
            }
            // Identical replay at current slot: no-op without regressing `signed_at`/`participants`.
            if self.participants == 0 && new_signed_at > self.signed_at {
                self.participants = participants;
                self.signed_at = new_signed_at;
            }
            return Ok(OptimisticAdvance {
                exec: self.selected,
                participants: self.participants,
                signed_at: self.signed_at,
                el_changed: false,
                skipped_slots: 0,
            });
        }
        let prev_slot = self.beacon_slot;
        let prev_el = self.selected.el_hash;

        let skipped_slots = slot - prev_slot - 1;
        let el_changed = exec.el_hash != prev_el;

        self.beacon_slot = slot;
        self.selected = exec;
        self.participants = participants;
        self.signed_at = new_signed_at;

        Ok(OptimisticAdvance {
            exec,
            participants,
            signed_at: self.signed_at,
            el_changed,
            skipped_slots,
        })
    }

    fn expected_slot(&self, sig_slot: u64, now_unix: Option<u64>) -> Result<u64, String> {
        match now_unix {
            Some(now) => {
                let current = self.network.slot_at(now)?;
                // Allow 1 slot of clock skew.
                let ceiling = current.saturating_add(1);
                if sig_slot > ceiling {
                    return Err(format!(
                        "update signature_slot {sig_slot} is ahead of wall clock slot {current}"
                    ));
                }
                Ok(ceiling)
            }
            None => sig_slot.checked_add(1).ok_or_else(|| "signature slot overflow".into()),
        }
    }
}

fn check_quorum(what: &str, participants: u64) -> Result<(), String> {
    if participants * 3 < SYNC_COMMITTEE_SIZE * 2 {
        return Err(format!("{what}: {participants} of {SYNC_COMMITTEE_SIZE} signed, under two thirds"));
    }
    Ok(())
}

/// The verified finalized execution block (backwards-compatible with pre-Gloas
/// `ethlight-demo` callers).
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
    let inner = v
        .as_object_mut()
        .and_then(|m| m.remove("data"))
        .ok_or_else(|| format!("{what}: expected JSON object with \"data\" field"))?;
    serde_json::from_value(inner).map_err(|e| format!("{what}: {e}"))
}

fn parse(bytes: &[u8], name: &str) -> Result<serde_json::Value, String> {
    serde_json::from_slice(bytes).map_err(|e| format!("{name}: {e}"))
}

fn load(dir: &Path, name: &str) -> Result<Vec<u8>, String> {
    std::fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"))
}

/// Verify recorded pre-Gloas mainnet beacon light-client JSON bytes from
/// `checkpoint` without filesystem access.
pub fn verify_bytes(
    checkpoint: B256,
    bootstrap_json: &[u8],
    updates_json: &[u8],
    finality_json: &[u8],
) -> Result<Head, String> {
    verify_bytes_for(Network::Mainnet, checkpoint, bootstrap_json, updates_json, finality_json, None)
}

/// Network-parameterized version of [`verify_bytes`]. For Gloas updates, use
/// [`HeadState`] + [`verify_gloas_envelope`] or [`verify_rlp_header`].
pub fn verify_bytes_for(
    network: Network,
    checkpoint: B256,
    bootstrap_json: &[u8],
    updates_json: &[u8],
    finality_json: &[u8],
    now_unix: Option<u64>,
) -> Result<Head, String> {
    let mut state = HeadState::from_bootstrap(network, checkpoint, bootstrap_json, now_unix)?;
    let finality_val = parse(finality_json, "finality.json")?;
    let sig_slot: u64 = finality_val["data"]["signature_slot"]
        .as_str()
        .and_then(|s| s.parse().ok())
        .ok_or("finality: missing signature_slot")?;
    let target_period = calc_sync_period::<Spec>(sig_slot);
    state.apply_period_updates_json(updates_json, target_period, now_unix)?;
    let adv = state.apply_finality_update(finality_json, now_unix)?;
    let emb = adv
        .finalized
        .embedded
        .ok_or("finality: Gloas header has no embedded execution payload; resolve via envelope/RLP header")?;
    Ok(Head {
        number: emb.number,
        hash: adv.finalized.el_hash,
        state_root: emb.state_root,
        timestamp: emb.timestamp,
        participants: adv.participants,
        signed_at: adv.signed_at,
        slot: adv.finalized.beacon_slot,
        checkpoint_slot: state.checkpoint_slot,
    })
}

/// Verify the recording in `dir` from `checkpoint` (Mainnet pre-Gloas).
pub fn verify(dir: &Path, checkpoint: B256) -> Result<Head, String> {
    let bootstrap = load(dir, "bootstrap.json")?;
    let updates = load(dir, "updates.json")?;
    let finality = load(dir, "finality.json")?;
    verify_bytes(checkpoint, &bootstrap, &updates, &finality)
}

#[cfg(feature = "record")]
mod client {
    use super::*;
    use std::time::Duration;

    const MAX_BEACON_BODY_BYTES: u64 = 64 * 1024 * 1024;
    const DEFAULT_BEACON_TIMEOUT: Duration = Duration::from_secs(30);

    fn redact(base: &str, path: &str, err: impl std::fmt::Display) -> String {
        let raw = err.to_string();
        let scrubbed = if base.is_empty() { raw } else { raw.replace(base, "<beacon>") };
        format!("{path}: {scrubbed}")
    }

    fn build_agent() -> ureq::Agent {
        ureq::Agent::config_builder()
            .http_status_as_error(true)
            .timeout_global(Some(DEFAULT_BEACON_TIMEOUT))
            .build()
            .into()
    }

    fn get_bytes(agent: &ureq::Agent, base: &str, path: &str) -> Result<Vec<u8>, String> {
        let url = format!("{base}{path}");
        let mut res = agent.get(&url).call().map_err(|e| redact(base, path, e))?;
        res.body_mut()
            .with_config()
            .limit(MAX_BEACON_BODY_BYTES)
            .read_to_vec()
            .map_err(|e| redact(base, path, e))
    }

    fn get_json(agent: &ureq::Agent, base: &str, path: &str) -> Result<serde_json::Value, String> {
        let bytes = get_bytes(agent, base, path)?;
        serde_json::from_slice(&bytes).map_err(|e| format!("{path}: {e}"))
    }

    fn save(dir: &Path, name: &str, v: &serde_json::Value) -> Result<(), String> {
        std::fs::write(dir.join(name), v.to_string()).map_err(|e| format!("{name}: {e}"))
    }

    /// Record a head from a beacon node into `dir`, returning the checkpoint.
    pub fn record(beacon: &str, dir: &Path) -> Result<B256, String> {
        let agent = build_agent();
        let beacon = beacon.trim_end_matches('/');
        let cp = get_json(&agent, beacon, "/eth/v1/beacon/states/finalized/finality_checkpoints")?;
        let checkpoint: B256 = serde_json::from_value(cp["data"]["finalized"]["root"].clone())
            .map_err(|e| format!("finality_checkpoints: {e}"))?;
        let bootstrap =
            get_json(&agent, beacon, &format!("/eth/v1/beacon/light_client/bootstrap/{checkpoint}"))?;
        let finality =
            get_json(&agent, beacon, "/eth/v1/beacon/light_client/finality_update")?;
        let slot = |v: &serde_json::Value, path: &[&str]| -> Result<u64, String> {
            path.iter()
                .fold(v, |v, k| &v[k])
                .as_str()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| format!("no {}", path.join(".")))
        };
        let first = calc_sync_period::<Spec>(slot(&bootstrap, &["data", "header", "beacon", "slot"])?);
        let signed = calc_sync_period::<Spec>(slot(&finality, &["data", "signature_slot"])?);
        let updates = if signed > first {
            get_json(
                &agent,
                beacon,
                &format!(
                    "/eth/v1/beacon/light_client/updates?start_period={first}&count={}",
                    signed - first
                ),
            )?
        } else {
            serde_json::Value::Array(vec![])
        };
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        save(dir, "bootstrap.json", &bootstrap)?;
        save(dir, "updates.json", &updates)?;
        save(dir, "finality.json", &finality)?;
        Ok(checkpoint)
    }

    /// Minimal HTTP Beacon API client for live light-client updates and Gloas
    /// execution payload envelope resolution.
    pub struct BeaconClient {
        base: String,
        agent: ureq::Agent,
    }

    impl BeaconClient {
        pub fn new(base_url: &str) -> Self {
            Self { base: base_url.trim_end_matches('/').to_owned(), agent: build_agent() }
        }

        pub fn finality_checkpoint(&self) -> Result<B256, String> {
            let cp = get_json(
                &self.agent,
                &self.base,
                "/eth/v1/beacon/states/finalized/finality_checkpoints",
            )?;
            serde_json::from_value(cp["data"]["finalized"]["root"].clone())
                .map_err(|e| format!("finality_checkpoints: {e}"))
        }

        pub fn bootstrap(&self, checkpoint: B256) -> Result<Vec<u8>, String> {
            get_bytes(
                &self.agent,
                &self.base,
                &format!("/eth/v1/beacon/light_client/bootstrap/{checkpoint:#x}"),
            )
        }

        pub fn updates(&self, start_period: u64, count: u64) -> Result<Vec<u8>, String> {
            get_bytes(
                &self.agent,
                &self.base,
                &format!(
                    "/eth/v1/beacon/light_client/updates?start_period={start_period}&count={count}"
                ),
            )
        }

        pub fn finality_update(&self) -> Result<Vec<u8>, String> {
            get_bytes(&self.agent, &self.base, "/eth/v1/beacon/light_client/finality_update")
        }

        pub fn optimistic_update(&self) -> Result<Vec<u8>, String> {
            get_bytes(&self.agent, &self.base, "/eth/v1/beacon/light_client/optimistic_update")
        }

        /// Resolve a Gloas `ExecutionRef` to a cryptographically verified
        /// execution header + raw RLP BAL by walking backward from
        /// `exec.beacon_parent_root` across any skipped or withheld/`EMPTY`
        /// payload slots (up to `max_walk` beacon blocks).
        pub fn resolve_gloas_envelope(
            &self,
            exec: ExecutionRef,
            max_walk: usize,
        ) -> Result<VerifiedEnvelope, String> {
            resolve_gloas_envelope_with(
                exec.beacon_parent_root,
                exec.el_hash,
                max_walk,
                |root| {
                    let path = format!("/eth/v1/beacon/execution_payload_envelopes/{root:#x}");
                    let env_url = format!("{}{path}", self.base);
                    match self.agent.get(&env_url).call() {
                        Ok(mut res) => {
                            let bytes = res
                                .body_mut()
                                .with_config()
                                .limit(MAX_BEACON_BODY_BYTES)
                                .read_to_vec()
                                .map_err(|e| redact(&self.base, &path, e))?;
                            Ok(Some(bytes))
                        }
                        Err(ureq::Error::StatusCode(404)) => Ok(None),
                        Err(e) => Err(redact(&self.base, &path, e)),
                    }
                },
                |root| {
                    let path = format!("/eth/v1/beacon/headers/{root:#x}");
                    let hdr = get_json(&self.agent, &self.base, &path)?;
                    let parent_str = hdr["data"]["header"]["message"]["parent_root"]
                        .as_str()
                        .ok_or_else(|| format!("beacon header {root:#x}: missing parent_root"))?;
                    parent_str
                        .parse()
                        .map_err(|e| format!("beacon header {root:#x}: bad parent_root: {e}"))
                },
            )
        }
    }
}

#[cfg(feature = "record")]
pub use client::{record, BeaconClient};

#[cfg(test)]
mod tests {
    use super::*;

    const CHECKPOINT: B256 =
        fixed_bytes!("1d68d87a9d6cb312fd980bfc7c61491b4750145f0b2b69b051808269a2d4f7e5");

    fn fixture() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
    }

    fn sepolia_fixture() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/sepolia_gloas")
    }

    #[test]
    fn verifies_the_recorded_mainnet_head() {
        let h = verify(&fixture(), CHECKPOINT).unwrap();
        assert_eq!(h.number, 26_460_850);
        assert_eq!(
            h.hash,
            fixed_bytes!("1a3af4310056f7f82d94e70ea593d6971752c676a94555faff4394e6998a7339")
        );
        assert_eq!(
            h.state_root,
            fixed_bytes!("f051ece36f51c97966793af115402506cf1a20c1f652f303b4d1095000271af3")
        );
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

    #[test]
    fn verifies_real_sepolia_gloas_bootstrap_finality_optimistic_and_envelope() {
        let dir = sepolia_fixture();
        let cp: B256 = std::fs::read_to_string(dir.join("checkpoint.txt")).unwrap().trim().parse().unwrap();
        let boot = std::fs::read(dir.join("bootstrap.json")).unwrap();
        let fin = std::fs::read(dir.join("finality.json")).unwrap();
        let opt = std::fs::read(dir.join("optimistic.json")).unwrap();
        let env = std::fs::read(dir.join("envelope.json")).unwrap();

        // Live wall-clock check: choose a timestamp right after the optimistic signature slot.
        let opt_val: serde_json::Value = serde_json::from_slice(&opt).unwrap();
        let opt_sig_slot: u64 = opt_val["data"]["signature_slot"].as_str().unwrap().parse().unwrap();
        let now = Network::Sepolia.slot_time(opt_sig_slot + 1);

        // Stale checkpoint (> 14 days old) must be rejected in live mode.
        let way_later = now + MAX_CHECKPOINT_AGE_SECS + 10_000;
        let stale = HeadState::from_bootstrap(Network::Sepolia, cp, &boot, Some(way_later));
        assert!(stale.is_err(), "stale checkpoint must be rejected");

        // Fresh bootstrap + finality + optimistic.
        let mut state = HeadState::from_bootstrap(Network::Sepolia, cp, &boot, Some(now)).unwrap();
        assert!(state.finalized.embedded.is_none(), "Gloas bootstrap has no embedded payload");

        let fin_adv = state.apply_finality_update(&fin, Some(now)).unwrap();
        assert!(fin_adv.participants >= MIN_QUORUM);
        assert_eq!(
            fin_adv.finalized.el_hash,
            fixed_bytes!("ab69c0558650b131d4739624f96ed4b7f60b5c71f3ee32e3e44404cf6a11f134")
        );

        let opt_adv = state.apply_optimistic_update(&opt, Some(now)).unwrap();
        assert!(opt_adv.participants >= MIN_QUORUM);
        assert!(opt_adv.exec.beacon_slot >= fin_adv.finalized.beacon_slot);

        // Future wall-clock rejection: optimistic update must fail if clock is before sig_slot.
        let too_early = Network::Sepolia.slot_time(opt_sig_slot.saturating_sub(5));
        let mut state2 = HeadState::from_bootstrap(Network::Sepolia, cp, &boot, Some(now)).unwrap();
        assert!(state2.apply_optimistic_update(&opt, Some(too_early)).is_err());

        // Reconstruct canonical Amsterdam RLP header + raw BAL from the live Gloas envelope
        // and verify keccak256(rlp) == authenticated execution_block_hash!
        let verified = verify_gloas_envelope(&env, fin_adv.finalized.el_hash).unwrap();
        assert_eq!(verified.header.number, 12_229_182);
        assert_eq!(
            verified.header.state_root,
            fixed_bytes!("65dd1ad544a446576e1ee951964bf7294f482f4f7d1cef3f85b86e3e2e565989")
        );
        assert_eq!(
            verified.header.block_access_list_hash,
            Some(fixed_bytes!("64283a7a3d1df719a198dbefcfdab1923b2578b29acb5595e1c23b885ba3495a"))
        );
        assert_eq!(verified.header.slot_number, Some(11_677_023));
        assert_eq!(
            alloy_primitives::keccak256(&verified.raw_bal),
            verified.header.block_access_list_hash.unwrap()
        );

        // Tampering any byte of `block_access_list` must fail the execution header hash check!
        let mut bad_env_v: serde_json::Value = serde_json::from_slice(&env).unwrap();
        let orig_bal = bad_env_v["data"]["message"]["payload"]["block_access_list"]
            .as_str()
            .unwrap()
            .to_owned();
        let mut tampered_bal = orig_bal.clone();
        let last = tampered_bal.pop().unwrap();
        tampered_bal.push(if last == '0' { '1' } else { '0' });
        bad_env_v["data"]["message"]["payload"]["block_access_list"] =
            serde_json::Value::String(tampered_bal);
        let bad_env = serde_json::to_vec(&bad_env_v).unwrap();
        assert!(verify_gloas_envelope(&bad_env, fin_adv.finalized.el_hash).is_err());
    }

    #[test]
    fn rejects_non_object_json_without_panicking() {
        let dir = sepolia_fixture();
        let cp: B256 = std::fs::read_to_string(dir.join("checkpoint.txt")).unwrap().trim().parse().unwrap();
        let boot = std::fs::read(dir.join("bootstrap.json")).unwrap();
        let mut state = HeadState::from_bootstrap(Network::Sepolia, cp, &boot, None).unwrap();

        for payload in [b"[]".as_slice(), b"\"rate limited\"", b"123", b"true", b"null", b"{}"] {
            assert!(HeadState::from_bootstrap(Network::Sepolia, cp, payload, None).is_err());
            assert!(state.apply_finality_update(payload, None).is_err());
            assert!(state.apply_optimistic_update(payload, None).is_err());
            let val: serde_json::Value = serde_json::from_slice(payload).unwrap();
            assert!(state.apply_period_update(val, None).is_err());
        }
    }

    #[test]
    fn rejects_same_slot_equivocation_and_keeps_replay_idempotent() {
        let dir = sepolia_fixture();
        let cp: B256 = std::fs::read_to_string(dir.join("checkpoint.txt")).unwrap().trim().parse().unwrap();
        let boot = std::fs::read(dir.join("bootstrap.json")).unwrap();
        let fin = std::fs::read(dir.join("finality.json")).unwrap();
        let mut state = HeadState::from_bootstrap(Network::Sepolia, cp, &boot, None).unwrap();

        // Advance optimistic to slot+3 with el_a.
        let slot = state.beacon_slot + 3;
        let el_a = ExecutionRef {
            beacon_slot: slot,
            beacon_parent_root: B256::repeat_byte(0x01),
            el_hash: B256::repeat_byte(0xaa),
            embedded: None,
        };
        let adv = state.advance_optimistic(el_a, 500, slot + 1).unwrap();
        assert_eq!(adv.participants, 500);
        let orig_signed_at = state.signed_at;

        // Identical same-slot replay is a no-op and does NOT regress participants or signed_at.
        let replay = state.advance_optimistic(el_a, 350, slot).unwrap();
        assert!(!replay.el_changed);
        assert_eq!(state.participants, 500);
        assert_eq!(state.signed_at, orig_signed_at);

        // Conflicting EL hash at the same slot is rejected as equivocation!
        let el_conflict = ExecutionRef { el_hash: B256::repeat_byte(0xbb), ..el_a };
        let err = state.advance_optimistic(el_conflict, 512, slot + 1).unwrap_err();
        assert!(err.contains("equivocation"), "unexpected err: {err}");
        assert_eq!(state.selected, el_a);

        // Same-slot finality replay is idempotent, while equivocation at finalized slot is rejected.
        let mut fstate = HeadState::from_bootstrap(Network::Sepolia, cp, &boot, None).unwrap();
        let fa1 = fstate.apply_finality_update(&fin, None).unwrap();
        let fa2 = fstate.apply_finality_update(&fin, None).unwrap();
        assert!(!fa2.finalized_advanced);
        assert_eq!(fstate.finalized, fa1.finalized);

        // Simulate a conflicting finalized ref already recorded at the same finalized slot.
        let mut equiv_state = HeadState::from_bootstrap(Network::Sepolia, cp, &boot, None).unwrap();
        equiv_state.finalized = ExecutionRef {
            el_hash: B256::repeat_byte(0xde),
            ..fa1.finalized
        };
        let err = equiv_state.apply_finality_update(&fin, None).unwrap_err();
        assert!(err.contains("equivocation"), "unexpected err: {err}");
    }

    #[test]
    fn max_verifiable_period_avoids_period_boundary_deadlock_and_slot_time_saturates() {
        let dir = sepolia_fixture();
        let cp: B256 = std::fs::read_to_string(dir.join("checkpoint.txt")).unwrap().trim().parse().unwrap();
        let boot = std::fs::read(dir.join("bootstrap.json")).unwrap();
        let mut state = HeadState::from_bootstrap(Network::Sepolia, cp, &boot, None).unwrap();

        let p = state.current_period();
        assert!(state.store.next_sync_committee.is_none());
        assert_eq!(state.max_verifiable_period(), p);

        // Requesting period P+1 when next_sync_committee is absent requires an update for period P.
        assert!(state.apply_period_updates_json(b"[]", p + 1, None).is_err());

        // Simulate update_P having installed next_sync_committee while finality is still in period P.
        state.store.next_sync_committee = Some(state.store.current_sync_committee.clone());
        assert_eq!(state.current_period(), p);
        assert_eq!(state.max_verifiable_period(), p + 1);

        // Must be a clean no-op for both P and P+1 (never re-applying update_P -> NotRelevant!).
        state.apply_period_updates_json(b"[]", p, None).unwrap();
        state.apply_period_updates_json(b"[]", p + 1, None).unwrap();

        // Saturating slot_time must never panic on u64::MAX.
        assert_eq!(Network::Mainnet.slot_time(u64::MAX), u64::MAX);
    }

    #[test]
    fn enforces_fixed_two_thirds_quorum_on_optimistic_updates() {
        let dir = sepolia_fixture();
        let cp: B256 = std::fs::read_to_string(dir.join("checkpoint.txt")).unwrap().trim().parse().unwrap();
        let boot = std::fs::read(dir.join("bootstrap.json")).unwrap();
        let opt = std::fs::read(dir.join("optimistic.json")).unwrap();

        let mut state = HeadState::from_bootstrap(Network::Sepolia, cp, &boot, None).unwrap();
        // Zero out most sync_committee_bits so fewer than 342 bits are set (128 bits = 16 bytes of 0xff).
        let mut v: serde_json::Value = serde_json::from_slice(&opt).unwrap();
        v["data"]["sync_aggregate"]["sync_committee_bits"] =
            serde_json::Value::String(format!("0x{}{}", "ff".repeat(16), "00".repeat(48)));
        let low_quorum = serde_json::to_vec(&v).unwrap();
        let err = state.apply_optimistic_update(&low_quorum, None).unwrap_err();
        assert!(err.contains("under two thirds"), "unexpected err: {err}");
    }

    #[test]
    fn handles_skipped_slots_empty_payloads_reorgs_and_regression() {
        let dir = sepolia_fixture();
        let cp: B256 = std::fs::read_to_string(dir.join("checkpoint.txt")).unwrap().trim().parse().unwrap();
        let boot = std::fs::read(dir.join("bootstrap.json")).unwrap();
        let mut state = HeadState::from_bootstrap(Network::Sepolia, cp, &boot, None).unwrap();
        let base_slot = state.beacon_slot;
        let orig_finalized = state.finalized;

        // 1. Skipped slots: slot jumps by +3 (2 skipped slots) with new EL hash A.
        let el_a = B256::repeat_byte(0xaa);
        let adv1 = state
            .advance_optimistic(
                ExecutionRef {
                    beacon_slot: base_slot + 3,
                    beacon_parent_root: B256::repeat_byte(0x01),
                    el_hash: el_a,
                    embedded: None,
                },
                500,
                base_slot + 4,
            )
            .unwrap();
        assert_eq!(adv1.skipped_slots, 2);
        assert!(adv1.el_changed);
        assert_eq!(state.selected.el_hash, el_a);

        // 2. Withheld / EMPTY payload: beacon slot advances by 1, EL hash repeats.
        let adv2 = state
            .advance_optimistic(
                ExecutionRef {
                    beacon_slot: base_slot + 4,
                    beacon_parent_root: B256::repeat_byte(0x02),
                    el_hash: el_a,
                    embedded: None,
                },
                498,
                base_slot + 5,
            )
            .unwrap();
        assert_eq!(adv2.skipped_slots, 0);
        assert!(!adv2.el_changed);
        assert_eq!(state.beacon_slot, base_slot + 4);
        assert_eq!(state.selected.el_hash, el_a);

        // 3. Unfinalized EL reorg: beacon slot advances, EL hash switches to branch B.
        let el_b = B256::repeat_byte(0xbb);
        let adv3 = state
            .advance_optimistic(
                ExecutionRef {
                    beacon_slot: base_slot + 5,
                    beacon_parent_root: B256::repeat_byte(0x03),
                    el_hash: el_b,
                    embedded: None,
                },
                495,
                base_slot + 6,
            )
            .unwrap();
        assert!(adv3.el_changed);
        assert_eq!(state.selected.el_hash, el_b);
        assert_eq!(state.finalized, orig_finalized, "reorg must not move finalized");

        // 4. Regression: older beacon slot must be rejected.
        let reg = state.advance_optimistic(
            ExecutionRef {
                beacon_slot: base_slot + 4,
                beacon_parent_root: B256::repeat_byte(0x02),
                el_hash: el_a,
                embedded: None,
            },
            500,
            base_slot + 6,
        );
        assert!(reg.is_err(), "regressing beacon slot must be rejected");
    }

    #[test]
    fn resolves_gloas_envelope_across_withheld_empty_payload_slots() {
        let dir = sepolia_fixture();
        let env = std::fs::read(dir.join("envelope.json")).unwrap();
        let expected_el =
            fixed_bytes!("ab69c0558650b131d4739624f96ed4b7f60b5c71f3ee32e3e44404cf6a11f134");

        // Chain: r3 (empty) -> r2 (unrelated envelope) -> r1 (empty) -> r0 (real carrying envelope).
        // r0 must match the envelope's `beacon_block_root`.
        let r0 = fixed_bytes!("b6bbbc1e7e59918c1a2d8b6db57c286d5d40dc5eb645892ffb580ed3ec2a033d");
        let r1 = B256::repeat_byte(0x11);
        let r2 = B256::repeat_byte(0x12);
        let r3 = B256::repeat_byte(0x13);

        let mut walked = Vec::new();
        let verified = resolve_gloas_envelope_with(
            r3,
            expected_el,
            4,
            |root| {
                walked.push(root);
                if root == r0 {
                    Ok(Some(env.clone()))
                } else if root == r2 {
                    // Bad/unrelated envelope must be rejected and walking must continue.
                    Ok(Some(b"{}".to_vec()))
                } else {
                    Ok(None)
                }
            },
            |root| match root {
                x if x == r3 => Ok(r2),
                x if x == r2 => Ok(r1),
                x if x == r1 => Ok(r0),
                _ => Err("unexpected parent walk".into()),
            },
        )
        .unwrap();

        assert_eq!(walked, vec![r3, r2, r1, r0]);
        assert_eq!(verified.header.hash, expected_el);
        assert_eq!(verified.header.number, 12_229_182);

        // Fails cleanly if max_walk is too short to reach r0.
        let too_short = resolve_gloas_envelope_with(
            r3,
            expected_el,
            2,
            |_| Ok(None),
            |root| match root {
                x if x == r3 => Ok(r2),
                x if x == r2 => Ok(r1),
                _ => Err("stop".into()),
            },
        );
        assert!(too_short.is_err());
    }

    #[test]
    #[ignore = "hits live Sepolia beacon API (lodestar-sepolia.chainsafe.io)"]
    fn live_sepolia_gloas_head_and_envelope() {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let client = BeaconClient::new("https://lodestar-sepolia.chainsafe.io");
        let cp = client.finality_checkpoint().unwrap();
        let boot = client.bootstrap(cp).unwrap();
        let fin = client.finality_update().unwrap();
        let opt = client.optimistic_update().unwrap();

        let mut state = HeadState::from_bootstrap(Network::Sepolia, cp, &boot, Some(now)).unwrap();
        let fin_adv = state.apply_finality_update(&fin, Some(now)).unwrap();
        let opt_adv = state.apply_optimistic_update(&opt, Some(now)).unwrap();

        let fin_env = client.resolve_gloas_envelope(fin_adv.finalized, 16).unwrap();
        let opt_env = client.resolve_gloas_envelope(opt_adv.exec, 16).unwrap();

        eprintln!(
            "LIVE SEPOLIA GLOAS OK:\n  finalized: slot {} -> block {} ({:#x}) state_root {:#x} bal {} B\n  optimistic: slot {} -> block {} ({:#x}) state_root {:#x} bal {} B",
            fin_adv.finalized.beacon_slot,
            fin_env.header.number,
            fin_env.header.hash,
            fin_env.header.state_root,
            fin_env.raw_bal.len(),
            opt_adv.exec.beacon_slot,
            opt_env.header.number,
            opt_env.header.hash,
            opt_env.header.state_root,
            opt_env.raw_bal.len(),
        );
        assert!(opt_env.header.number >= fin_env.header.number);
    }
}
