//! Differential test plans, memory seeding, and effect digests,
//! matching ps2decomp/testplan.py exactly.

use std::collections::HashMap;
use std::time::Instant;

use crate::emu::{EmuError, Machine, Memory};
use crate::model::FuncInfo;
use crate::structs::{self, TypeGraph};
use crate::testmem::{self, Profile, ProfilePool, PyRandom, Sha1, PROFILES};

pub const VERIFY_BUDGET: i64 = 100_000;
pub const ARG_SETS: usize = 8;
pub const COUNT_ARGUMENTS: usize = 4;
pub const COUNT_LIMIT: u32 = 64;

#[derive(Clone, Debug)]
pub struct FailureInfo {
    pub stage: String,
    pub exc_type: String,
    pub message: String,
}

impl FailureInfo {
    pub fn from_emu(stage: &str, err: &EmuError) -> Self {
        FailureInfo {
            stage: stage.to_string(),
            exc_type: err.type_name().to_string(),
            message: err.message(),
        }
    }

    pub fn from_msg(stage: &str, exc_type: &str, msg: &str) -> Self {
        FailureInfo {
            stage: stage.to_string(),
            exc_type: exc_type.to_string(),
            message: msg.to_string(),
        }
    }

    pub fn reason(&self) -> String {
        let first_line = self.message.lines().next().unwrap_or("");
        let blanked = blank_numbers(first_line);
        let truncated: String = blanked.chars().take(90).collect();
        format!("{}: {}: {}", self.stage, self.exc_type, truncated)
    }
}

/// Blank `0x[0-9A-Fa-f]+` and `\b\d+\b` with `N`, matching testplan._HEX.sub("N", ...).
pub fn blank_numbers(s: &str) -> String {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    while i < n {
        if i + 2 < n && bytes[i] == b'0' && bytes[i + 1] == b'x' && bytes[i + 2].is_ascii_hexdigit() {
            out.push('N');
            i += 2;
            while i < n && bytes[i].is_ascii_hexdigit() {
                i += 1;
            }
            continue;
        }
        if bytes[i].is_ascii_digit() && (i == 0 || !is_word(bytes[i - 1])) {
            let mut j = i;
            while j < n && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j == n || !is_word(bytes[j]) {
                out.push('N');
                i = j;
                continue;
            }
        }
        // Safe for UTF-8 since we only check ASCII above; emit next char
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Exact port of testplan._effects_digest(memory).
pub fn effects_digest(memory: &Memory) -> [u8; 20] {
    if !memory.journal_active || memory.journal.is_empty() {
        return Sha1::new().finalize();
    }
    let frame_low = (memory.layout.stack_low().wrapping_sub(memory.base)) as usize;
    let frame_high = (memory.layout.stack_top.wrapping_add(0x10).wrapping_sub(memory.base)) as usize;

    let mut pos_map: HashMap<usize, u8> = HashMap::with_capacity(memory.journal_bytes.min(4096));
    for e in &memory.journal {
        let len = e.len as usize;
        for idx in 0..len {
            let pos = e.offset + idx;
            if pos >= frame_low && pos <= frame_high {
                continue;
            }
            pos_map.insert(pos, memory.bytes[pos]);
        }
    }
    if pos_map.is_empty() {
        return Sha1::new().finalize();
    }
    let mut addr_bytes: Vec<(u32, u8)> = pos_map
        .into_iter()
        .map(|(pos, val)| (memory.address_at(pos), val))
        .collect();
    addr_bytes.sort_unstable_by_key(|&(addr, _)| addr);

    let mut digest = Sha1::new();
    for (addr, val) in addr_bytes {
        let mut buf = [0u8; 5];
        buf[0..4].copy_from_slice(&addr.to_le_bytes());
        buf[4] = val;
        digest.update(&buf);
    }
    digest.finalize()
}

/// Exact port of testplan.prepare_test_memory.
pub fn prepare_test_memory(
    machine: &mut Machine,
    all_funcs: &[FuncInfo],
    candidates: &[FuncInfo],
    graph: &TypeGraph,
    pool: &ProfilePool,
    base: u32,
    seeds: Option<&[u32]>,
    verbose: bool,
) -> Vec<u32> {
    let layout = machine.layout;
    let mut rng = PyRandom::from_u64(0xB3);
    let mut scratch_init = Vec::with_capacity(layout.scratch_size as usize);
    for _ in 0..layout.scratch_size {
        scratch_init.push(rng.randbelow(256) as u8);
    }
    let _ = machine.memory.write(layout.scratch, &scratch_init);
    testmem::fill_caller_frame(&mut machine.memory, &layout);

    if let Some(given) = seeds {
        testmem::seed_global_pointers(&mut machine.memory, given, &layout);
        machine.memory.page_source_enabled = true;
        machine.map_faults = true;
        return given.to_vec();
    }

    let static_ptrs = structs::global_pointers(graph);
    let seeded = testmem::seed_global_pointers(&mut machine.memory, &static_ptrs, &layout);

    let mut spans: Vec<(u32, u32)> = all_funcs.iter().map(|f| (f.addr, f.end)).collect();
    spans.sort_unstable();

    let started = Instant::now();
    let found = testmem::discover_null_pointers(
        machine,
        candidates,
        &spans,
        pool,
        base,
        20_000,
        8,
    );
    if verbose {
        println!(
            "  seeded {} null global pointers for testing, and {} more found by running ({:.0}s)",
            seeded,
            found.len(),
            started.elapsed().as_secs_f64()
        );
    }
    machine.memory.page_source_enabled = true;
    machine.map_faults = true;

    let mut all_seeds = static_ptrs;
    all_seeds.extend(found);
    all_seeds.sort_unstable();
    all_seeds.dedup();
    all_seeds
}

fn choose_profile(
    machine: &mut Machine,
    func_addr: u32,
    args: &[u64; 16],
    pool: &ProfilePool,
    last_failure: &mut Option<FailureInfo>,
) -> Option<Profile> {
    let scratch = machine.layout.scratch;
    for &profile in &PROFILES {
        let mark = machine.memory.page_mark();
        machine.memory.end_journal();
        let _ = machine.memory.write(scratch, pool.get(profile, func_addr as u64));
        machine.memory.begin_journal();
        let ran = match machine.call(func_addr, args, VERIFY_BUDGET, None) {
            Ok(_) => true,
            Err(err) => {
                *last_failure = Some(FailureInfo::from_emu("original, every memory profile", &err));
                false
            }
        };
        machine.memory.rollback();
        machine.memory.end_journal();
        if ran {
            return Some(profile);
        }
        machine.memory.unmap_to(mark);
    }
    None
}

fn count_plan(
    machine: &mut Machine,
    func_addr: u32,
    arg_sets: &[[u64; 16]; ARG_SETS],
    pool: &ProfilePool,
    last_failure: &mut Option<FailureInfo>,
) -> Option<([[u64; 16]; ARG_SETS], Profile)> {
    if last_failure.as_ref().map(|f| f.exc_type.as_str()) != Some("ExecutionLimit") {
        return None;
    }
    for index in 0..COUNT_ARGUMENTS {
        let seed_str = format!("{}:count:{}", func_addr, index);
        let mut rng = PyRandom::from_str(&seed_str);
        let mut sets = *arg_sets;
        for s in sets.iter_mut() {
            s[index] = rng.randbelow(COUNT_LIMIT + 1) as u64;
        }
        if let Some(profile) = choose_profile(machine, func_addr, &sets[0], pool, last_failure) {
            return Some((sets, profile));
        }
    }
    None
}

pub fn test_plan(
    machine: &mut Machine,
    func_addr: u32,
    pool: &ProfilePool,
    last_failure: &mut Option<FailureInfo>,
) -> Option<([[u64; 16]; ARG_SETS], Profile)> {
    let layout = machine.layout;
    let mut local_rng = PyRandom::from_u64(func_addr as u64);
    let mut arg_sets = [[0u64; 16]; ARG_SETS];
    for i in 0..(ARG_SETS - 1) {
        arg_sets[i] = testmem::arguments(&mut local_rng, &layout);
    }
    let mut last = [0u64; 16];
    for i in 0..8 {
        last[i] = (layout.scratch + 16 * i as u32) as u64;
    }
    for i in 0..8 {
        last[8 + i] = testmem::float_bits(&mut local_rng);
    }
    arg_sets[ARG_SETS - 1] = last;

    if let Some(profile) = choose_profile(machine, func_addr, &arg_sets[0], pool, last_failure) {
        return Some((arg_sets, profile));
    }
    count_plan(machine, func_addr, &arg_sets, pool, last_failure)
}

pub fn fuller_profile(
    machine: &mut Machine,
    func_addr: u32,
    arg_sets: &[[u64; 17]; ARG_SETS],
    arg_len: usize,
    ran: usize,
    pool: &ProfilePool,
) -> Option<Profile> {
    let scratch = machine.layout.scratch;
    let mut best = None;
    let mut best_ran = ran;
    for &profile in &PROFILES {
        let mut completed = 0usize;
        for (case, args) in arg_sets.iter().enumerate() {
            let mark = machine.memory.page_mark();
            machine.memory.end_journal();
            let _ = machine.memory.write(scratch, pool.get(profile, func_addr as u64 + case as u64));
            machine.memory.begin_journal();
            if machine.call(func_addr, &args[..arg_len], VERIFY_BUDGET, None).is_ok() {
                completed += 1;
            }
            machine.memory.rollback();
            machine.memory.end_journal();
            machine.memory.unmap_to(mark);
        }
        if completed > best_ran {
            best = Some(profile);
            best_ran = completed;
            if completed == ARG_SETS {
                break;
            }
        }
    }
    best
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CaseOutcome {
    Ok,
    Mismatch,
    Failed,
}

#[derive(Clone, Debug)]
pub struct Expectation {
    pub arg_sets: [[u64; 17]; ARG_SETS],
    pub arg_len: usize,
    pub profile: Profile,
    pub record: [Option<(i64, [u8; 20])>; ARG_SETS],
}
