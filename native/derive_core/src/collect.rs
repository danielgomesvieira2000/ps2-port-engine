//! Parallel bottom-up derivation and differential verification collector,
//! matching derive.py's collect_parallel() and collect() exactly.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use crate::calls::Parameters;
use crate::emu::{Machine, M32};
use crate::expr::V0_IN;
use crate::model::{FuncInfo, Layout};
use crate::paths::{self, PathDerivation};
use crate::testmem::{Profile, ProfilePool};
use crate::testplan::{
    self, CaseOutcome, Expectation, FailureInfo, ARG_SETS, VERIFY_BUDGET,
};

pub const MAX_INSTRUCTIONS: u32 = 512;

#[derive(Clone)]
pub struct VerifiedFunc {
    pub func: FuncInfo,
    pub derivation: Arc<PathDerivation>,
    pub tested: usize,
    pub strong: bool,
    pub expectation: Expectation,
}

#[derive(Default)]
pub struct RejectStats {
    pub unsupported: usize,
    pub untestable: usize,
    pub mismatch: usize,
    pub mismatched: Vec<u32>,
    pub untestable_reasons: HashMap<String, usize>,
    pub by_function: HashMap<u32, (String, String)>,
}

pub struct CollectResult {
    pub verified: Vec<VerifiedFunc>,
    pub rejected: RejectStats,
    pub mapped_pages: Vec<u32>,
}

#[inline]
fn incoming_v0(address: u32, case: usize, layout: &Layout) -> u64 {
    let mixed = ((address as u64).wrapping_mul(0x9E37_79B1)
        .wrapping_add(((case + 1) as u64).wrapping_mul(0x85EB_CA6B)))
        & 0xFFF0;
    (layout.scratch as u64) + 0x100 + mixed
}

fn unobservable_result(
    addr: u32,
    derivation: &PathDerivation,
    parameters: &Parameters,
    callers_known: bool,
) -> bool {
    if !callers_known || derivation.is_void() || derivation.returns_float {
        return false;
    }
    if parameters.returns_int.contains(&addr) || parameters.address_taken.contains(&addr) {
        return false;
    }
    !derivation.has_loop_mark()
}

fn run_cases(
    func_addr: u32,
    machine: &mut Machine,
    derivation: &mut PathDerivation,
    arg_sets: &[[u64; 17]; ARG_SETS],
    arg_len: usize,
    profile: Profile,
    pool: &ProfilePool,
    float_result: bool,
    last_failure: &mut Option<FailureInfo>,
) -> (CaseOutcome, usize, [Option<(i64, [u8; 20])>; ARG_SETS]) {
    let scratch = machine.layout.scratch;
    let mut record: [Option<(i64, [u8; 20])>; ARG_SETS] = [None; ARG_SETS];
    let mut tested = 0usize;
    let is_seq = derivation.sequential();

    for (case, full_args) in arg_sets.iter().enumerate() {
        let args = &full_args[..arg_len];
        machine.memory.end_journal();
        let _ = machine.memory.write(scratch, pool.get(profile, func_addr as u64 + case as u64));

        // 1. Run original machine code
        machine.memory.begin_journal();
        let expected: i64 = match machine.call(func_addr, args, VERIFY_BUDGET, None) {
            Ok(v) => {
                if float_result {
                    (machine.fpr[0] & M32) as i64
                } else {
                    v as i64
                }
            }
            Err(err) => {
                *last_failure = Some(FailureInfo::from_emu("original", &err));
                machine.memory.rollback();
                machine.memory.end_journal();
                record[case] = None;
                continue;
            }
        };
        let effects = testplan::effects_digest(&machine.memory);
        machine.memory.rollback();
        record[case] = Some((expected, effects));

        // 2. Run candidate derivation
        machine.memory.begin_journal();
        let eval_res = if is_seq {
            derivation
                .run_sequential(args, machine, VERIFY_BUDGET)
                .map(|r| (r, Vec::new()))
        } else {
            derivation.evaluate_non_sequential(args, &mut machine.memory)
        };
        let (actual, writes) = match eval_res {
            Ok(pair) => pair,
            Err(msg) => {
                let (exc_type, clean_msg) = if let Some(rest) = msg.strip_prefix("KeyError: ") {
                    ("KeyError", rest)
                } else {
                    ("Unsupported", msg.as_str())
                };
                *last_failure = Some(FailureInfo::from_msg("derivation", exc_type, clean_msg));
                machine.memory.rollback();
                machine.memory.end_journal();
                return (CaseOutcome::Failed, tested, record);
            }
        };
        for (addr, val, size) in writes {
            if let Err(err) = machine.memory.write_int(addr, val, size) {
                *last_failure = Some(FailureInfo::from_emu("derivation's stores", &err));
                machine.memory.rollback();
                machine.memory.end_journal();
                return (CaseOutcome::Failed, tested, record);
            }
        }
        let replayed = testplan::effects_digest(&machine.memory);
        machine.memory.rollback();
        machine.memory.end_journal();

        tested += 1;
        if let Some(act) = actual {
            if float_result {
                if expected != ((act as u64) & M32) as i64 {
                    return (CaseOutcome::Mismatch, tested, record);
                }
            } else if expected != act {
                return (CaseOutcome::Mismatch, tested, record);
            }
        }
        if replayed != effects {
            return (CaseOutcome::Mismatch, tested, record);
        }
    }
    (CaseOutcome::Ok, tested, record)
}

enum AttemptResult {
    Verified(VerifiedFunc),
    Unsupported(String),
    Untestable(String),
    Mismatch,
}

#[allow(clippy::too_many_arguments)]
fn attempt_one(
    func: &FuncInfo,
    image: &[u8],
    base: u32,
    machine: &mut Machine,
    known: &HashMap<u32, Arc<PathDerivation>>,
    parameters: &Parameters,
    func_set: &HashSet<u32>,
    pool: &ProfilePool,
    callers_known: bool,
) -> AttemptResult {
    let layout = machine.layout;
    let mut derivation = match paths::derive_function(
        image,
        base,
        func,
        &layout,
        known,
        Some(parameters),
        func_set,
    ) {
        Ok(d) => d,
        Err(e) => return AttemptResult::Unsupported(e.message().to_string()),
    };

    let mut last_failure: Option<FailureInfo> = None;
    let Some((raw_arg_sets, mut profile)) = testplan::test_plan(machine, func.addr, pool, &mut last_failure) else {
        let reason = last_failure.map(|f| f.reason()).unwrap_or_else(|| "unknown".into());
        return AttemptResult::Untestable(reason);
    };

    let args_mask = derivation.derivation_args_mask();
    let uses_v0_in = ((args_mask >> V0_IN) & 1) != 0;
    let arg_len = if uses_v0_in { 17 } else { 16 };
    let mut arg_sets = [[0u64; 17]; ARG_SETS];
    for (case, raw) in raw_arg_sets.iter().enumerate() {
        arg_sets[case][..16].copy_from_slice(raw);
        if uses_v0_in {
            arg_sets[case][16] = incoming_v0(func.addr, case, &layout);
        }
    }

    let returns_float = derivation.returns_float;
    let (mut outcome, mut tested, mut record) = run_cases(
        func.addr,
        machine,
        &mut derivation,
        &arg_sets,
        arg_len,
        profile,
        pool,
        returns_float,
        &mut last_failure,
    );

    if outcome == CaseOutcome::Mismatch
        && unobservable_result(func.addr, &derivation, parameters, callers_known)
    {
        for p in &mut derivation.paths {
            p.expression = None;
        }
        derivation.cached_tree = None;
        let res = run_cases(
            func.addr,
            machine,
            &mut derivation,
            &arg_sets,
            arg_len,
            profile,
            pool,
            false,
            &mut last_failure,
        );
        outcome = res.0;
        tested = res.1;
        record = res.2;
    }

    if outcome == CaseOutcome::Ok && tested < 5 {
        if let Some(fuller) = testplan::fuller_profile(machine, func.addr, &arg_sets, arg_len, tested, pool) {
            profile = fuller;
            let returns_float = derivation.returns_float;
            let res = run_cases(
                func.addr,
                machine,
                &mut derivation,
                &arg_sets,
                arg_len,
                profile,
                pool,
                returns_float,
                &mut last_failure,
            );
            outcome = res.0;
            tested = res.1;
            record = res.2;
        }
    }

    match outcome {
        CaseOutcome::Mismatch => AttemptResult::Mismatch,
        CaseOutcome::Failed => {
            let reason = last_failure.map(|f| f.reason()).unwrap_or_else(|| "unknown".into());
            AttemptResult::Untestable(reason)
        }
        CaseOutcome::Ok if tested < 5 => {
            AttemptResult::Untestable(format!("only {} cases could run", tested))
        }
        CaseOutcome::Ok => {
            let strong = derivation.derivation_args_mask() != 0;
            AttemptResult::Verified(VerifiedFunc {
                func: func.clone(),
                derivation: Arc::new(derivation),
                tested,
                strong,
                expectation: Expectation { arg_sets, arg_len, profile, record },
            })
        }
    }
}

/// Tarjan SCC bottom-up layers, matching derive.call_levels exactly.
pub fn call_levels(addresses: &[u32], callees: &HashMap<u32, HashSet<u32>>) -> Vec<Vec<u32>> {
    let addr_set: HashSet<u32> = addresses.iter().copied().collect();
    let mut graph: HashMap<u32, Vec<u32>> = HashMap::with_capacity(addr_set.len());
    for &a in &addr_set {
        let mut cs: Vec<u32> = callees
            .get(&a)
            .map(|s| s.iter().copied().filter(|&c| addr_set.contains(&c) && c != a).collect())
            .unwrap_or_default();
        cs.sort_unstable();
        graph.insert(a, cs);
    }

    let mut sorted_addrs: Vec<u32> = addr_set.iter().copied().collect();
    sorted_addrs.sort_unstable();

    let mut index: HashMap<u32, usize> = HashMap::new();
    let mut low: HashMap<u32, usize> = HashMap::new();
    let mut on_stack: HashSet<u32> = HashSet::new();
    let mut stack: Vec<u32> = Vec::new();
    let mut order: Vec<Vec<u32>> = Vec::new();
    let mut counter = 0usize;

    for root in sorted_addrs {
        if index.contains_key(&root) {
            continue;
        }
        let mut work: Vec<(u32, usize)> = vec![(root, 0)];
        while let Some((node, child)) = work.pop() {
            if child == 0 {
                index.insert(node, counter);
                low.insert(node, counter);
                counter += 1;
                stack.push(node);
                on_stack.insert(node);
            }
            let succs = &graph[&node];
            if child < succs.len() {
                work.push((node, child + 1));
                let succ = succs[child];
                if !index.contains_key(&succ) {
                    work.push((succ, 0));
                } else if on_stack.contains(&succ) {
                    let s_idx = index[&succ];
                    let n_low = low.get_mut(&node).unwrap();
                    if s_idx < *n_low { *n_low = s_idx; }
                }
                continue;
            }
            if low[&node] == index[&node] {
                let mut comp = Vec::new();
                while let Some(member) = stack.pop() {
                    on_stack.remove(&member);
                    comp.push(member);
                    if member == node {
                        break;
                    }
                }
                order.push(comp);
            }
            if let Some(&(parent, _)) = work.last() {
                let n_low = low[&node];
                let p_low = low.get_mut(&parent).unwrap();
                if n_low < *p_low { *p_low = n_low; }
            }
        }
    }

    let mut comp_of: HashMap<u32, usize> = HashMap::new();
    let mut level: Vec<usize> = vec![0; order.len()];
    for (num, comp) in order.iter().enumerate() {
        for &m in comp {
            comp_of.insert(m, num);
        }
        let mut max_out: Option<usize> = None;
        for &m in comp {
            for &c in &graph[&m] {
                if let Some(&cn) = comp_of.get(&c) {
                    if cn != num {
                        max_out = Some(match max_out { Some(v) => v.max(level[cn]), None => level[cn] });
                    }
                }
            }
        }
        level[num] = match max_out { Some(v) => v + 1, None => 0 };
    }

    let mut layers: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for (num, comp) in order.into_iter().enumerate() {
        layers.entry(level[num]).or_default().extend(comp);
    }
    layers
        .into_values()
        .map(|mut v| { v.sort_unstable(); v })
        .collect()
}

/// Collect derivations across `jobs` threads (bottom-up SCC when jobs > 1, serial address order when jobs <= 1).
#[allow(clippy::too_many_arguments)]
pub fn collect(
    candidates: &[FuncInfo],
    image: &[u8],
    base: u32,
    worker_template: &Machine,
    parameters: &Parameters,
    func_set: &HashSet<u32>,
    pool: &ProfilePool,
    callers_known: bool,
    jobs: usize,
    max_passes: usize,
    verbose: bool,
) -> CollectResult {
    let by_addr: HashMap<u32, &FuncInfo> = candidates.iter().map(|f| (f.addr, f)).collect();
    let callees: HashMap<u32, HashSet<u32>> = candidates
        .iter()
        .map(|f| (f.addr, paths::direct_callees(image, base, f.addr, f.end)))
        .collect();

    if jobs <= 1 {
        return collect_serial(
            candidates,
            &callees,
            image,
            base,
            worker_template.clone(),
            parameters,
            func_set,
            pool,
            callers_known,
            max_passes,
            verbose,
        );
    }

    let addrs: Vec<u32> = candidates.iter().map(|f| f.addr).collect();
    let layers = call_levels(&addrs, &callees);

    let mut verified: Vec<VerifiedFunc> = Vec::new();
    let mut known: HashMap<u32, Arc<PathDerivation>> = HashMap::new();
    let mut known_order: Vec<u32> = Vec::new();
    let mut done: HashSet<u32> = HashSet::new();
    let mut last: HashMap<u32, String> = HashMap::new();
    let mut reasons: HashMap<u32, String> = HashMap::new();
    let mut mismatched: Vec<u32> = Vec::new();
    let mut seen_at: HashMap<u32, usize> = HashMap::new();

    // Persistent worker machines (one per thread, reused across layers so on-demand pages persist)
    let mut thread_machines: Vec<Machine> = (0..jobs).map(|_| worker_template.clone()).collect();

    let run_batch = |batch: &[u32],
                     machines: &mut [Machine],
                     known: &mut HashMap<u32, Arc<PathDerivation>>,
                     known_order: &mut Vec<u32>,
                     done: &mut HashSet<u32>,
                     verified: &mut Vec<VerifiedFunc>,
                     last: &mut HashMap<u32, String>,
                     reasons: &mut HashMap<u32, String>,
                     mismatched: &mut Vec<u32>,
                     seen_at: &mut HashMap<u32, usize>| -> usize {
        if batch.is_empty() {
            return 0;
        }
        for &a in batch {
            seen_at.insert(a, known_order.len());
        }
        let known_ref: &HashMap<u32, Arc<PathDerivation>> = known;
        let num_threads = jobs.min(batch.len());

        let mut all_results: Vec<(u32, AttemptResult)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_threads);
            for (tid, m) in machines.iter_mut().take(num_threads).enumerate() {
                let by_addr_ref = &by_addr;
                let callees_ref = &callees;
                handles.push(s.spawn(move || {
                    let mut local = Vec::new();
                    for idx in (tid..batch.len()).step_by(num_threads) {
                        let addr = batch[idx];
                        let func = by_addr_ref[&addr];
                        let mut res = attempt_one(
                            func, image, base, m, known_ref, parameters, func_set, pool, callers_known,
                        );
                        if matches!(res, AttemptResult::Unsupported(_)) {
                            let f_callees = &callees_ref[&addr];
                            if f_callees.iter().any(|c| known_ref.contains_key(c)) {
                                let plain: HashMap<u32, Arc<PathDerivation>> = known_ref
                                    .iter()
                                    .filter(|(a, _)| !f_callees.contains(a))
                                    .map(|(&a, d)| (a, Arc::clone(d)))
                                    .collect();
                                res = attempt_one(
                                    func, image, base, m, &plain, parameters, func_set, pool, callers_known,
                                );
                            }
                        }
                        local.push((addr, res));
                    }
                    local
                }));
            }
            let mut merged = Vec::with_capacity(batch.len());
            for h in handles {
                merged.extend(h.join().unwrap());
            }
            merged
        });

        all_results.sort_unstable_by_key(|(addr, _)| *addr);
        let mut added = 0usize;
        for (addr, res) in all_results {
            match res {
                AttemptResult::Verified(vf) => {
                    last.remove(&addr);
                    done.insert(addr);
                    if !vf.derivation.sequential() {
                        known.insert(addr, Arc::clone(&vf.derivation));
                        known_order.push(addr);
                    }
                    verified.push(vf);
                    added += 1;
                }
                AttemptResult::Unsupported(why) => {
                    last.insert(addr, "unsupported".to_string());
                    reasons.insert(addr, why);
                }
                AttemptResult::Untestable(reason) => {
                    last.insert(addr, "untestable".to_string());
                    reasons.insert(addr, reason);
                }
                AttemptResult::Mismatch => {
                    last.insert(addr, "mismatch".to_string());
                    mismatched.push(addr);
                }
            }
        }
        added
    };

    let started = Instant::now();
    let mut sweep_added = 0usize;
    for layer in &layers {
        sweep_added += run_batch(
            layer,
            &mut thread_machines,
            &mut known,
            &mut known_order,
            &mut done,
            &mut verified,
            &mut last,
            &mut reasons,
            &mut mismatched,
            &mut seen_at,
        );
    }
    if verbose {
        println!(
            "  bottom-up sweep: +{} derived and verified (total {}, {:.1}s, {} Rust threads)",
            sweep_added,
            verified.len(),
            started.elapsed().as_secs_f64(),
            jobs
        );
    }

    for pass_number in 2..=max_passes {
        let mut retry: Vec<u32> = by_addr
            .keys()
            .copied()
            .filter(|a| {
                if done.contains(a) {
                    return false;
                }
                let start_idx = seen_at.get(a).copied().unwrap_or(0);
                if start_idx >= known_order.len() {
                    return false;
                }
                let recent: HashSet<u32> = known_order[start_idx..].iter().copied().collect();
                callees[a].iter().any(|c| recent.contains(c))
            })
            .collect();
        retry.sort_unstable();
        if retry.is_empty() {
            break;
        }
        let added = run_batch(
            &retry,
            &mut thread_machines,
            &mut known,
            &mut known_order,
            &mut done,
            &mut verified,
            &mut last,
            &mut reasons,
            &mut mismatched,
            &mut seen_at,
        );
        if verbose {
            println!("  pass {}: +{} derived and verified (total {})", pass_number, added, verified.len());
        }
        if added == 0 {
            break;
        }
    }

    let mut pages_set: HashSet<u32> = HashSet::new();
    for m in &thread_machines {
        pages_set.extend(m.memory.pages.keys().copied());
    }
    let mut mapped_pages: Vec<u32> = pages_set.into_iter().collect();
    mapped_pages.sort_unstable();

    verified.sort_unstable_by_key(|v| v.func.addr);
    let rejected = build_reject_stats(&last, &reasons, &mismatched);
    CollectResult { verified, rejected, mapped_pages }
}

#[allow(clippy::too_many_arguments)]
fn collect_serial(
    candidates: &[FuncInfo],
    callees: &HashMap<u32, HashSet<u32>>,
    image: &[u8],
    base: u32,
    mut machine: Machine,
    parameters: &Parameters,
    func_set: &HashSet<u32>,
    pool: &ProfilePool,
    callers_known: bool,
    max_passes: usize,
    verbose: bool,
) -> CollectResult {
    let mut verified: Vec<VerifiedFunc> = Vec::new();
    let mut known: HashMap<u32, Arc<PathDerivation>> = HashMap::new();
    let mut done: HashSet<u32> = HashSet::new();
    let mut last: HashMap<u32, String> = HashMap::new();
    let mut reasons: HashMap<u32, String> = HashMap::new();
    let mut mismatched: Vec<u32> = Vec::new();
    let mut newly_known: Option<HashSet<u32>> = None;

    for pass_number in 1..=max_passes {
        let mut added = 0usize;
        let mut fresh = HashSet::new();
        for func in candidates {
            let addr = func.addr;
            if done.contains(&addr) {
                continue;
            }
            if let Some(ref nk) = newly_known {
                if !callees[&addr].iter().any(|c| nk.contains(c)) {
                    continue;
                }
            }
            match attempt_one(
                func, image, base, &mut machine, &known, parameters, func_set, pool, callers_known,
            ) {
                AttemptResult::Verified(vf) => {
                    last.remove(&addr);
                    done.insert(addr);
                    if !vf.derivation.sequential() {
                        known.insert(addr, Arc::clone(&vf.derivation));
                        fresh.insert(addr);
                    }
                    verified.push(vf);
                    added += 1;
                }
                AttemptResult::Unsupported(why) => {
                    last.insert(addr, "unsupported".to_string());
                    reasons.insert(addr, why);
                }
                AttemptResult::Untestable(reason) => {
                    last.insert(addr, "untestable".to_string());
                    reasons.insert(addr, reason);
                }
                AttemptResult::Mismatch => {
                    last.insert(addr, "mismatch".to_string());
                    mismatched.push(addr);
                }
            }
        }
        if verbose {
            println!("  pass {}: +{} derived and verified (total {})", pass_number, added, verified.len());
        }
        let no_fresh = fresh.is_empty();
        newly_known = Some(fresh);
        if added == 0 || no_fresh {
            break;
        }
    }

    let mut mapped_pages: Vec<u32> = machine.memory.pages.keys().copied().collect();
    mapped_pages.sort_unstable();
    verified.sort_unstable_by_key(|v| v.func.addr);
    let rejected = build_reject_stats(&last, &reasons, &mismatched);
    CollectResult { verified, rejected, mapped_pages }
}

fn build_reject_stats(
    last: &HashMap<u32, String>,
    reasons: &HashMap<u32, String>,
    mismatched: &[u32],
) -> RejectStats {
    let mut stats = RejectStats::default();
    for (addr, cat) in last {
        match cat.as_str() {
            "unsupported" => stats.unsupported += 1,
            "untestable" => {
                stats.untestable += 1;
                let r = reasons.get(addr).cloned().unwrap_or_else(|| "unknown".into());
                *stats.untestable_reasons.entry(r).or_insert(0) += 1;
            }
            "mismatch" => stats.mismatch += 1,
            _ => {}
        }
        let why = reasons.get(addr).cloned().unwrap_or_default();
        stats.by_function.insert(*addr, (cat.clone(), why));
    }
    let mut mm: Vec<u32> = mismatched
        .iter()
        .copied()
        .filter(|a| last.get(a).map(|s| s.as_str()) == Some("mismatch"))
        .collect();
    mm.sort_unstable();
    mm.dedup();
    stats.mismatched = mm;
    stats
}
