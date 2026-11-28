//! Read-only mainnet changeset trace over a `reth --minimal` datadir.
//!
//! Measures packed-subtree working set, LRU miss rates across cache sizes,
//! compulsory new-key decay, and finalized-epoch write coalescing for
//! `ethlight-bal` (`docs/bal-origin.md`).
//!
//! Usage:
//!   cargo run --release -p ethlight-origin --example trace -- /Users/indigo/reth/data

use alloy_primitives::{keccak256, Address, B256};
use reth_ethereum::{
    provider::{
        db::{
            cursor::DbDupCursorRO,
            database::Database,
            mdbx::DatabaseArguments,
            open_db_read_only, tables,
            transaction::DbTx,
        },
        providers::StaticFileProvider,
    },
    storage::{ChangeSetReader, StorageChangeSetReader},
    EthPrimitives,
};
use std::{
    collections::{HashMap, HashSet},
    env,
    path::PathBuf,
    time::Instant,
};

/// Packed bottom subtree identifier (what lives as 1 blob in S3 packs / hot cache).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum SubtreeKey {
    /// Depth-6 account subtree: first 3 bytes (6 nibbles) of `keccak256(addr)`.
    Account(u32),
    /// Storage subtree: `owner = keccak256(addr)` + prefix bytes (0, 1, 2, or 3 bytes of `keccak256(slot)`).
    Storage { owner: B256, depth: u8, prefix: u32 },
}

#[derive(Debug, Clone, Copy)]
struct ContractShape {
    depth: u8,
    blob_bytes: u32,
    est_slots: u64,
}

/// Exact byte-bounded LRU backed by a dense index table (O(1) per touch).
struct ByteLru {
    cap_bytes: u64,
    used_bytes: u64,
    head: u32, // MRU
    tail: u32, // LRU
    prev: Vec<u32>,
    next: Vec<u32>,
    present: Vec<bool>,
    sizes: Vec<u32>,
}

const NONE: u32 = u32::MAX;

impl ByteLru {
    fn new(cap_bytes: u64) -> Self {
        Self {
            cap_bytes,
            used_bytes: 0,
            head: NONE,
            tail: NONE,
            prev: Vec::new(),
            next: Vec::new(),
            present: Vec::new(),
            sizes: Vec::new(),
        }
    }

    fn ensure_id(&mut self, id: u32, size: u32) {
        let idx = id as usize;
        if idx >= self.present.len() {
            self.prev.resize(idx + 1, NONE);
            self.next.resize(idx + 1, NONE);
            self.present.resize(idx + 1, false);
            self.sizes.resize(idx + 1, 0);
        }
        self.sizes[idx] = size;
    }

    /// Returns `true` on cache hit, `false` on miss (and inserts the key).
    fn touch(&mut self, id: u32, size: u32) -> bool {
        self.ensure_id(id, size);
        let idx = id as usize;
        if self.present[idx] {
            self.move_to_front(id);
            return true;
        }
        // Miss: insert at front and evict from tail if needed.
        self.present[idx] = true;
        self.used_bytes += size as u64;
        self.push_front(id);
        while self.used_bytes > self.cap_bytes && self.tail != NONE {
            self.pop_back();
        }
        false
    }

    fn detach(&mut self, id: u32) {
        let idx = id as usize;
        let p = self.prev[idx];
        let n = self.next[idx];
        if p != NONE {
            self.next[p as usize] = n;
        } else {
            self.head = n;
        }
        if n != NONE {
            self.prev[n as usize] = p;
        } else {
            self.tail = p;
        }
        self.prev[idx] = NONE;
        self.next[idx] = NONE;
    }

    fn push_front(&mut self, id: u32) {
        let idx = id as usize;
        self.prev[idx] = NONE;
        self.next[idx] = self.head;
        if self.head != NONE {
            self.prev[self.head as usize] = id;
        } else {
            self.tail = id;
        }
        self.head = id;
    }

    fn move_to_front(&mut self, id: u32) {
        if self.head == id {
            return;
        }
        self.detach(id);
        self.push_front(id);
    }

    fn pop_back(&mut self) {
        let id = self.tail;
        if id == NONE {
            return;
        }
        self.detach(id);
        let idx = id as usize;
        self.present[idx] = false;
        self.used_bytes -= self.sizes[idx] as u64;
    }
}

fn prefix_bytes(h: &B256, depth: u8) -> u32 {
    match depth {
        0 => 0,
        2 => h[0] as u32,
        4 => ((h[0] as u32) << 8) | (h[1] as u32),
        6 => ((h[0] as u32) << 16) | ((h[1] as u32) << 8) | (h[2] as u32),
        _ => unreachable!(),
    }
}

/// Estimate a contract's storage slot count in O(1) by scanning at most 128
/// sorted entries in `HashedStorages`.
fn inspect_contract<C: DbDupCursorRO<tables::HashedStorages>>(
    cur: &mut C,
    owner: B256,
) -> ContractShape {
    const SAMPLE: usize = 128;
    let mut count = 0usize;
    let mut last_slot = B256::ZERO;
    if let Ok(mut walker) = cur.walk_dup(Some(owner), None) {
        while let Some(Ok((_, entry))) = walker.next() {
            count += 1;
            last_slot = entry.key;
            if count >= SAMPLE {
                break;
            }
        }
    }
    let est_slots = if count < SAMPLE {
        count as u64
    } else {
        let top = u64::from_be_bytes(last_slot[..8].try_into().unwrap()).max(1);
        ((SAMPLE as f64) * (u64::MAX as f64) / (top as f64)) as u64
    };
    // Packing rule targeting ~4 KB (~25-50 slots) per bottom storage blob:
    // depth 0: whole storage trie fits in 1 blob (<= ~150 slots)
    // depth 2: 256 buckets (<= 6,400 slots)
    // depth 4: 65,536 buckets (<= 1.6M slots)
    // depth 6: 16.8M buckets (> 1.6M slots, e.g. USDT/USDC/WETH)
    let (depth, blob_bytes) = if est_slots <= 150 {
        let sz = (80 + est_slots * 55).clamp(80, 12_000) as u32;
        (0, sz)
    } else if est_slots <= 6_400 {
        (2, 4_100)
    } else if est_slots <= 1_600_000 {
        (4, 4_100)
    } else {
        (6, 4_100)
    };
    ContractShape { depth, blob_bytes, est_slots }
}

fn pct(sorted: &[u32], p: f64) -> u32 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn r2_get_cost_usd(gets_per_block: f64) -> (f64, f64) {
    let monthly_m = gets_per_block * 216_000.0 / 1_000_000.0;
    let paid_m = (monthly_m - 10.0).max(0.0);
    (monthly_m, paid_m * 0.36)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let datadir = PathBuf::from(env::args().nth(1).unwrap_or_else(|| "/Users/indigo/reth/data".into()));
    let start_block: u64 = env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(26_450_000);
    let end_block: u64 = env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(26_460_850);

    let t0 = Instant::now();
    let sf = StaticFileProvider::<EthPrimitives>::read_only(datadir.join("static_files"))?;
    let db = open_db_read_only(datadir.join("db"), DatabaseArguments::default())?;
    let tx = db.tx()?;
    let mut storage_cur = tx.cursor_dup_read::<tables::HashedStorages>()?;

    println!("Opened {} (blocks {}..={}, {} blocks) in {:.2}s",
        datadir.display(), start_block, end_block, end_block - start_block + 1, t0.elapsed().as_secs_f64());

    // Cache sizes to sweep (bytes).
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let caps: &[(u64, &str)] = &[
        (128 * MIB, "128 MiB"),
        (256 * MIB, "256 MiB"),
        (512 * MIB, "512 MiB"),
        (1 * GIB, "  1 GiB"),
        (2 * GIB, "  2 GiB"),
        (4 * GIB, "  4 GiB"),
        (8 * GIB, "  8 GiB"),
        (u64::MAX, "    inf"),
    ];
    let mut lrus: Vec<ByteLru> = caps.iter().map(|&(c, _)| ByteLru::new(c)).collect();

    let mut addr_hash_cache: HashMap<Address, B256> = HashMap::with_capacity(1_200_000);
    let mut contract_shapes: HashMap<B256, ContractShape> = HashMap::with_capacity(64_000);
    let mut owner_to_addr: HashMap<B256, Address> = HashMap::with_capacity(64_000);
    let mut key_ids: HashMap<SubtreeKey, (u32, u32)> = HashMap::with_capacity(2_500_000);
    let mut key_meta: Vec<SubtreeKey> = Vec::with_capacity(2_500_000);
    let mut next_id: u32 = 0;

    let total_blocks = (end_block - start_block + 1) as usize;
    let tail_start = total_blocks.saturating_sub(2000);
    let lru_8g_idx = caps.iter().position(|&(_, l)| l.trim() == "8 GiB").unwrap();

    // Detailed anatomy of misses in the warmed tail (last 2,000 blocks, 8 GiB LRU).
    let mut tail_miss_acct_new = 0u64;
    let mut tail_miss_acct_existing = 0u64;
    let mut tail_miss_stor_zero_to_nz = 0u64;
    let mut tail_miss_stor_existing = 0u64;
    let mut tail_miss_stor_by_depth = [0u64; 7];
    let mut tail_miss_by_contract: HashMap<B256, u64> = HashMap::new();
    let mut spike_blocks: Vec<(u32, u64, u32, u32, Option<(Address, u32)>)> = Vec::new();
    let mut raw_accts_per_block = Vec::with_capacity(total_blocks);
    let mut raw_slots_per_block = Vec::with_capacity(total_blocks);
    let mut acct_subtrees_per_block = Vec::with_capacity(total_blocks);
    let mut stor_subtrees_per_block = Vec::with_capacity(total_blocks);
    let mut total_subtrees_per_block = Vec::with_capacity(total_blocks);

    // Per-block misses for each LRU size (total, account-only).
    let mut misses_per_block: Vec<Vec<u32>> = (0..caps.len()).map(|_| Vec::with_capacity(total_blocks)).collect();
    let mut acct_lrus: Vec<ByteLru> = caps.iter().map(|&(c, _)| ByteLru::new(c)).collect();
    let mut acct_misses_per_block: Vec<Vec<u32>> = (0..caps.len()).map(|_| Vec::with_capacity(total_blocks)).collect();

    // Epoch coalescing (32 and 64 blocks).
    let mut ep32_keys: HashSet<u32> = HashSet::new();
    let mut ep32_bytes: u64 = 0;
    let mut ep32_counts: Vec<u32> = Vec::new();
    let mut ep32_mb: Vec<f64> = Vec::new();

    let mut ep64_keys: HashSet<u32> = HashSet::new();
    let mut ep64_bytes: u64 = 0;
    let mut ep64_counts: Vec<u32> = Vec::new();
    let mut ep64_mb: Vec<f64> = Vec::new();

    // Scratch per-block sets: (id, size, is_new_entry, is_brand_new_contract).
    let mut block_keys: Vec<(u32, u32, bool, bool)> = Vec::with_capacity(4096);
    let mut block_seen: HashSet<u32> = HashSet::with_capacity(4096);
    let mut block_new_addrs: HashSet<Address> = HashSet::with_capacity(512);
    let mut tail_miss_brand_new_contract_d0 = 0u64;

    let mut total_unique_acct_subtrees = 0u64;
    let mut total_unique_stor_subtrees = 0u64;
    let mut total_unique_bytes = 0u64;

    // 1000-block buckets for compulsory (new key) arrival decay.
    let mut bucket_new: Vec<(u64, u64, u64)> = Vec::new(); // (blocks, new_acct, new_stor)

    for (bi, block) in (start_block..=end_block).enumerate() {
        let accts = sf.account_block_changeset(block)?;
        let stors = sf.storage_changeset(block)?;

        raw_accts_per_block.push(accts.len() as u32);
        raw_slots_per_block.push(stors.len() as u32);

        block_keys.clear();
        block_seen.clear();
        block_new_addrs.clear();
        let mut n_acct_sub = 0u32;
        let mut n_stor_sub = 0u32;
        let mut new_acct_this_block = 0u64;
        let mut new_stor_this_block = 0u64;

        for a in &accts {
            let is_new = a.info.is_none();
            if is_new {
                block_new_addrs.insert(a.address);
            }
            let owner = *addr_hash_cache.entry(a.address).or_insert_with(|| keccak256(a.address));
            let key = SubtreeKey::Account(prefix_bytes(&owner, 6));
            let (id, size) = *key_ids.entry(key).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                key_meta.push(key);
                total_unique_acct_subtrees += 1;
                total_unique_bytes += 4_100;
                new_acct_this_block += 1;
                (id, 4_100)
            });
            if block_seen.insert(id) {
                n_acct_sub += 1;
                block_keys.push((id, size, is_new, false));
            }
        }

        for (ba, entry) in &stors {
            let addr = ba.address();
            let owner = *addr_hash_cache.entry(addr).or_insert_with(|| keccak256(addr));
            owner_to_addr.entry(owner).or_insert(addr);
            let shape = *contract_shapes
                .entry(owner)
                .or_insert_with(|| inspect_contract(&mut storage_cur, owner));
            let key = if shape.depth == 0 {
                SubtreeKey::Storage { owner, depth: 0, prefix: 0 }
            } else {
                let hslot = keccak256(entry.key);
                SubtreeKey::Storage { owner, depth: shape.depth, prefix: prefix_bytes(&hslot, shape.depth) }
            };
            let is_zero_old = entry.value.is_zero();
            let is_new_contract = shape.depth == 0 && block_new_addrs.contains(&addr);
            let (id, size) = *key_ids.entry(key).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                key_meta.push(key);
                total_unique_stor_subtrees += 1;
                total_unique_bytes += shape.blob_bytes as u64;
                new_stor_this_block += 1;
                (id, shape.blob_bytes)
            });
            if block_seen.insert(id) {
                n_stor_sub += 1;
                block_keys.push((id, size, is_zero_old, is_new_contract));
            }
        }

        acct_subtrees_per_block.push(n_acct_sub);
        stor_subtrees_per_block.push(n_stor_sub);
        total_subtrees_per_block.push(n_acct_sub + n_stor_sub);

        let b_idx = bi / 1000;
        if b_idx >= bucket_new.len() {
            bucket_new.push((0, 0, 0));
        }
        bucket_new[b_idx].0 += 1;
        bucket_new[b_idx].1 += new_acct_this_block;
        bucket_new[b_idx].2 += new_stor_this_block;

        let in_tail = bi >= tail_start;
        let mut tail_block_acct_m = 0u32;
        let mut tail_block_stor_m = 0u32;
        let mut tail_block_contracts: HashMap<B256, u32> = HashMap::new();

        for (ci, lru) in lrus.iter_mut().enumerate() {
            let mut misses = 0u32;
            for &(id, size, is_new, is_new_contract) in &block_keys {
                if !lru.touch(id, size) {
                    misses += 1;
                    if in_tail && ci == lru_8g_idx {
                        match key_meta[id as usize] {
                            SubtreeKey::Account(_) => {
                                tail_block_acct_m += 1;
                                if is_new { tail_miss_acct_new += 1; } else { tail_miss_acct_existing += 1; }
                            }
                            SubtreeKey::Storage { owner, depth, .. } => {
                                tail_block_stor_m += 1;
                                if is_new_contract { tail_miss_brand_new_contract_d0 += 1; }
                                if is_new { tail_miss_stor_zero_to_nz += 1; } else { tail_miss_stor_existing += 1; }
                                tail_miss_stor_by_depth[depth as usize] += 1;
                                *tail_miss_by_contract.entry(owner).or_insert(0) += 1;
                                *tail_block_contracts.entry(owner).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
            misses_per_block[ci].push(misses);
            if in_tail && ci == lru_8g_idx && misses >= 1000 {
                let top_c = tail_block_contracts.iter().max_by_key(|&(_, c)| *c)
                    .map(|(o, &c)| (owner_to_addr[o], c));
                spike_blocks.push((misses, block, tail_block_acct_m, tail_block_stor_m, top_c));
            }
        }

        for (ci, lru) in acct_lrus.iter_mut().enumerate() {
            let mut misses = 0u32;
            for &(id, size, _, _) in &block_keys {
                if matches!(key_meta[id as usize], SubtreeKey::Account(_)) && !lru.touch(id, size) {
                    misses += 1;
                }
            }
            acct_misses_per_block[ci].push(misses);
        }

        for &(id, size, _, _) in &block_keys {
            if ep32_keys.insert(id) {
                ep32_bytes += size as u64;
            }
            if ep64_keys.insert(id) {
                ep64_bytes += size as u64;
            }
        }
        if (bi + 1) % 32 == 0 {
            ep32_counts.push(ep32_keys.len() as u32);
            ep32_mb.push(ep32_bytes as f64 / (1024.0 * 1024.0));
            ep32_keys.clear();
            ep32_bytes = 0;
        }
        if (bi + 1) % 64 == 0 {
            ep64_counts.push(ep64_keys.len() as u32);
            ep64_mb.push(ep64_bytes as f64 / (1024.0 * 1024.0));
            ep64_keys.clear();
            ep64_bytes = 0;
        }

        if (bi + 1) % 2500 == 0 {
            eprintln!("  processed {}/{} blocks ({:.1}s, {} unique subtrees, {:.2} GiB working set)...",
                bi + 1, total_blocks, t0.elapsed().as_secs_f64(), next_id,
                total_unique_bytes as f64 / GIB as f64);
        }
    }

    println!("\n=== 1. PER-BLOCK TOUCHES ({} blocks, {:.1}h) ===", total_blocks, total_blocks as f64 * 12.0 / 3600.0);
    for (name, v) in [
        ("Raw account changes", &raw_accts_per_block),
        ("Raw storage slot changes", &raw_slots_per_block),
        ("Packed account subtrees (d=6)", &acct_subtrees_per_block),
        ("Packed storage subtrees", &stor_subtrees_per_block),
        ("TOTAL packed subtrees / block", &total_subtrees_per_block),
    ] {
        let mut s = v.clone();
        s.sort_unstable();
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
        println!("{:<32} mean {:>7.1}  p50 {:>5}  p95 {:>5}  p99 {:>5}  max {:>6}",
            name, mean, pct(&s, 0.50), pct(&s, 0.95), pct(&s, 0.99), s.last().copied().unwrap_or(0));
    }

    println!("\n=== 2. TOTAL 36-HOUR WORKING SET ===");
    println!("Unique addresses touched:         {}", addr_hash_cache.len());
    println!("Unique contracts w/ storage:      {}", contract_shapes.len());
    let mut by_depth = [0usize; 7];
    for sh in contract_shapes.values() {
        by_depth[sh.depth as usize] += 1;
    }
    println!("  by storage pack depth:          d=0: {}, d=2: {}, d=4: {}, d=6: {}",
        by_depth[0], by_depth[2], by_depth[4], by_depth[6]);
    println!("Unique packed account subtrees:   {} ({:.2} GiB)",
        total_unique_acct_subtrees, (total_unique_acct_subtrees as f64 * 4100.0) / GIB as f64);
    println!("Unique packed storage subtrees:   {}", total_unique_stor_subtrees);
    println!("TOTAL unique packed subtrees:     {} ({:.2} GiB)",
        next_id, total_unique_bytes as f64 / GIB as f64);

    println!("\n=== 3. COMPULSORY (FIRST-TIME) COLD ARRIVAL DECAY ===");
    println!("{:<14} {:>10} {:>10} {:>10}", "Block window", "New acct/b", "New stor/b", "Total/blk");
    for (i, &(n, na, ns)) in bucket_new.iter().enumerate() {
        let lo = i * 1000;
        let hi = lo + n as usize;
        println!("{:>5}..{:<7} {:>10.1} {:>10.1} {:>10.1}",
            lo, hi, na as f64 / n as f64, ns as f64 / n as f64, (na + ns) as f64 / n as f64);
    }

    println!("\n=== 4. LRU CACHE MISS CURVE (1.0x PACK STORE, LAST 2,000 BLOCKS WARMED) ===");
    let tail_mean_total = total_subtrees_per_block[tail_start..].iter().map(|&x| x as f64).sum::<f64>()
        / (total_blocks - tail_start) as f64;
    println!("(Mean packed subtree touches in last 2,000 blocks: {:.1}/block)", tail_mean_total);
    println!("{:<10} {:>10} {:>8} {:>7} {:>7} {:>11} {:>10} {:>10}",
        "Cache", "Miss/blk", "Hit %", "p99/b", "Max/b", "GETs/mo(M)", "R2 $/mo", "3x gas $");
    for (ci, &(_, label)) in caps.iter().enumerate() {
        let slice = &misses_per_block[ci][tail_start..];
        let mut s = slice.to_vec();
        s.sort_unstable();
        let mean = slice.iter().map(|&x| x as f64).sum::<f64>() / slice.len() as f64;
        let hit_pct = 100.0 * (1.0 - mean / tail_mean_total);
        let (m_1x, cost_1x) = r2_get_cost_usd(mean);
        let (_, cost_3x) = r2_get_cost_usd(mean * 3.0);
        println!("{:<10} {:>10.1} {:>7.1}% {:>7} {:>7} {:>11.1} {:>9.2} {:>9.2}",
            label, mean, hit_pct, pct(&s, 0.99), s.last().copied().unwrap_or(0),
            m_1x, cost_1x, cost_3x);
    }

    println!("\n=== 5. FINALIZED-EPOCH COALESCING ===");
    for (name, counts, mbs, epochs_per_mo) in [
        ("32-block epoch (~6.4 min)", &ep32_counts, &ep32_mb, 216_000.0 / 32.0),
        ("64-block epoch (~12.8 min)", &ep64_counts, &ep64_mb, 216_000.0 / 64.0),
    ] {
        let mean_c = counts.iter().map(|&x| x as f64).sum::<f64>() / counts.len() as f64;
        let mean_mb = mbs.iter().sum::<f64>() / mbs.len() as f64;
        let monthly_tb = mean_mb * epochs_per_mo / (1024.0 * 1024.0);
        println!("{}: mean {:.0} subtrees / {:.1} MiB per epoch → {:.2} TiB/month written ({:.0} PUTs/mo)",
            name, mean_c, mean_mb, monthly_tb, epochs_per_mo);
    }

    println!("\n=== 6. ANATOMY OF MISSES (LAST 2,000 BLOCKS, 8 GiB LRU) ===");
    let tail_n = (total_blocks - tail_start) as f64;
    let total_acct_m = tail_miss_acct_new + tail_miss_acct_existing;
    let total_stor_m = tail_miss_stor_zero_to_nz + tail_miss_stor_existing;
    let total_m = (total_acct_m + total_stor_m) as f64;
    println!("Total misses: {} ({:.1}/blk)  [Accounts: {:.1}/blk ({:.1}%), Storage: {:.1}/blk ({:.1}%)]",
        total_acct_m + total_stor_m, total_m / tail_n,
        total_acct_m as f64 / tail_n, 100.0 * total_acct_m as f64 / total_m,
        total_stor_m as f64 / tail_n, 100.0 * total_stor_m as f64 / total_m);
    println!("  Account misses:  new (None->Some) = {:.1}/blk ({:.1}%), existing = {:.1}/blk ({:.1}%)",
        tail_miss_acct_new as f64 / tail_n, 100.0 * tail_miss_acct_new as f64 / total_acct_m.max(1) as f64,
        tail_miss_acct_existing as f64 / tail_n, 100.0 * tail_miss_acct_existing as f64 / total_acct_m.max(1) as f64);
    println!("  Storage misses:  old==0 (new slot) = {:.1}/blk ({:.1}%), old!=0 = {:.1}/blk ({:.1}%)",
        tail_miss_stor_zero_to_nz as f64 / tail_n, 100.0 * tail_miss_stor_zero_to_nz as f64 / total_stor_m.max(1) as f64,
        tail_miss_stor_existing as f64 / tail_n, 100.0 * tail_miss_stor_existing as f64 / total_stor_m.max(1) as f64);
    println!("    brand-new contract (d=0, 0 GETs needed!): {:.1}/blk ({:.1}% of storage misses)",
        tail_miss_brand_new_contract_d0 as f64 / tail_n,
        100.0 * tail_miss_brand_new_contract_d0 as f64 / total_stor_m.max(1) as f64);
    println!("    by depth:  d=0: {:.1}/b ({:.1}%), d=2: {:.1}/b ({:.1}%), d=4: {:.1}/b ({:.1}%), d=6: {:.1}/b ({:.1}%)",
        tail_miss_stor_by_depth[0] as f64 / tail_n, 100.0 * tail_miss_stor_by_depth[0] as f64 / total_stor_m.max(1) as f64,
        tail_miss_stor_by_depth[2] as f64 / tail_n, 100.0 * tail_miss_stor_by_depth[2] as f64 / total_stor_m.max(1) as f64,
        tail_miss_stor_by_depth[4] as f64 / tail_n, 100.0 * tail_miss_stor_by_depth[4] as f64 / total_stor_m.max(1) as f64,
        tail_miss_stor_by_depth[6] as f64 / tail_n, 100.0 * tail_miss_stor_by_depth[6] as f64 / total_stor_m.max(1) as f64);

    let mut by_c: Vec<(B256, u64)> = tail_miss_by_contract.into_iter().collect();
    by_c.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    println!("\n  Storage miss concentration (naive: ranked by raw misses/blk):");
    for &k in &[10usize, 50, 200, 1000, 5000, by_c.len()] {
        let take = k.min(by_c.len());
        let sum_m: u64 = by_c[..take].iter().map(|(_, m)| *m).sum();
        let est_slots_sum: u64 = by_c[..take].iter().map(|(o, _)| contract_shapes[o].est_slots).sum();
        // ~120 B/slot raw (~72 B/slot zstd @ 0.6x).
        let est_gib = (est_slots_sum as f64 * 120.0) / GIB as f64;
        println!("    top {:>5} contracts: {:>5.1}% of storage misses ({:>5.1}/blk saved)  | ~{:>5.2} GiB raw (~{:>5.2} GiB zstd)",
            take, 100.0 * sum_m as f64 / total_stor_m.max(1) as f64,
            sum_m as f64 / tail_n, est_gib, est_gib * 0.6);
    }

    // Optimal Pareto frontier: greedy knapsack ranked by (misses / raw_bytes).
    // Floor contract size at 4 KiB so tiny contracts don't divide by zero.
    let mut by_density: Vec<(B256, u64, u64)> = by_c
        .iter()
        .map(|&(o, m)| {
            let raw_bytes = (contract_shapes[&o].est_slots * 120).max(4096);
            (o, m, raw_bytes)
        })
        .collect();
    by_density.sort_unstable_by(|a, b| {
        let da = (a.1 as f64) / (a.2 as f64);
        let db = (b.1 as f64) / (b.2 as f64);
        db.total_cmp(&da)
    });

    println!("\n  PARETO OPTIMAL contract pinning (ranked by misses/GiB, zstd ~0.6x):");
    println!("  {:<10} {:>8} {:>9} {:>10} {:>10} {:>10}  {}",
        "Pin cap", "Pinned", "Saved %", "Saved/blk", "Rem/blk", "Raw GiB", "Notable included");
    for &zstd_cap_gib in &[0.5_f64, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 36.0] {
        let raw_cap = (zstd_cap_gib / 0.6 * GIB as f64) as u64;
        let (mut used, mut saved, mut cnt) = (0u64, 0u64, 0usize);
        let (mut has_xen, mut has_usdt, mut has_usdc, mut has_v4) = (false, false, false, false);
        for &(o, m, rb) in &by_density {
            if used + rb <= raw_cap {
                used += rb;
                saved += m;
                cnt += 1;
                let a = format!("{:#x}", owner_to_addr[&o]);
                if a.starts_with("0x06450dee") { has_xen = true; }
                if a.starts_with("0xdac17f95") { has_usdt = true; }
                if a.starts_with("0xa0b86991") { has_usdc = true; }
                if a.starts_with("0x000000000004444c") { has_v4 = true; }
            }
        }
        let mut tags = Vec::new();
        if has_v4 { tags.push("UniV4"); }
        if has_usdc { tags.push("USDC"); }
        if has_usdt { tags.push("USDT"); }
        if has_xen { tags.push("XEN"); }
        let rem = (total_stor_m - saved) as f64 / tail_n;
        println!("  {:>6.1} GiB {:>8} {:>8.1}% {:>10.1} {:>10.1} {:>9.2}  {}",
            zstd_cap_gib, cnt, 100.0 * saved as f64 / total_stor_m.max(1) as f64,
            saved as f64 / tail_n, rem, used as f64 / GIB as f64, tags.join(", "));
    }

    println!("\n  ACCOUNT-ONLY LRU curve (last 2,000 blocks, mean {:.1} acct subtrees/blk):",
        acct_subtrees_per_block[tail_start..].iter().map(|&x| x as f64).sum::<f64>() / tail_n);
    println!("  {:<10} {:>10} {:>8} {:>11} {:>10}",
        "Acct LRU", "Miss/blk", "Hit %", "GETs/mo(M)", "R2 $/mo");
    let tail_acct_touches = acct_subtrees_per_block[tail_start..].iter().map(|&x| x as f64).sum::<f64>() / tail_n;
    for (ci, &(_, label)) in caps.iter().enumerate() {
        let slice = &acct_misses_per_block[ci][tail_start..];
        let mean = slice.iter().map(|&x| x as f64).sum::<f64>() / slice.len() as f64;
        let hit_pct = 100.0 * (1.0 - mean / tail_acct_touches);
        let (m_1x, cost_1x) = r2_get_cost_usd(mean);
        println!("  {:<10} {:>10.1} {:>7.1}% {:>11.1} {:>9.2}",
            label, mean, hit_pct, m_1x, cost_1x);
    }

    println!("\n  Top 15 miss-causing contracts:");
    println!("  {:<44} {:>8} {:>6} {:>12} {:>8}", "Address", "Miss/blk", "Depth", "Est slots", "Est GiB");
    for &(owner, m) in by_c.iter().take(15) {
        let sh = contract_shapes[&owner];
        let gib = (sh.est_slots as f64 * 120.0) / GIB as f64;
        println!("  {:#x} {:>8.1} {:>6} {:>12} {:>7.2}",
            owner_to_addr[&owner], m as f64 / tail_n, sh.depth, sh.est_slots, gib);
    }

    spike_blocks.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    println!("\n  Top 8 spike blocks (>= 1,000 misses in 8 GiB LRU):");
    for &(m, b, am, sm, top_c) in spike_blocks.iter().take(8) {
        let top_str = match top_c {
            Some((a, c)) => format!("top contract {a:#x} ({c} misses)"),
            None => "-".into(),
        };
        println!("    block {b}: {m} misses (acct {am}, stor {sm}) — {top_str}");
    }

    println!("\nDone in {:.2}s.", t0.elapsed().as_secs_f64());
    Ok(())
}
