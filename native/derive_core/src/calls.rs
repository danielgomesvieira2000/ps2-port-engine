//! Interprocedural parameter, liveness, return-kind, and register-preservation analysis,
//! matching ps2decomp/calls.py exactly.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::model::FuncInfo;
use crate::r5900::{
    decode, float_operands_mask, may_write, read_registers_mask, read_word, written_register,
    Insn, Mnemonic,
};

pub const ALL_ARGUMENTS: u16 = 0xFFFF;
const RESULT_WINDOW: u32 = 24;

#[derive(Clone, Debug, Default)]
pub struct Parameters {
    pub args: HashMap<u32, Vec<u8>>,        // func addr -> sorted arg vector indices 0..15
    pub arg_masks: HashMap<u32, u16>,       // fast bitmask version of args
    pub preserves_v0: HashSet<u32>,
    pub returns_float: HashSet<u32>,
    pub returns_int: HashSet<u32>,
    pub address_taken: HashSet<u32>,
    pub preserved: HashMap<u32, Vec<u8>>,   // func addr -> preserved caller-saved regs
    pub stack_readers: HashSet<u32>,
    pub sets_v0: HashSet<u32>,
}

const PRESERVABLE_MASK: u32 = (1 << 3)
    | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7)
    | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11)
    | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 15)
    | (1 << 24) | (1 << 25);

#[inline]
fn word_at(image: &[u8], base: u32, pc: u32) -> u32 {
    read_word(image, base, pc).unwrap_or(0)
}

#[inline]
fn int_arg_bit(reg: u8) -> u16 {
    if (4..=11).contains(&reg) {
        1u16 << (reg - 4)
    } else {
        0
    }
}

/// Exact port of calls._effects(ins).
fn effects(ins: &Insn) -> (u16, u16) {
    let mut uses: u16 = 0;
    let mut defs: u16 = 0;
    if ins.mnem == Mnemonic::Syscall {
        uses |= 0x00FF;
    }
    let rmask = read_registers_mask(ins);
    // bits 4..=11 -> arg bits 0..=7
    uses |= ((rmask >> 4) & 0xFF) as u16;
    let mut written = written_register(ins);
    if matches!(ins.mnem, Mnemonic::Movz | Mnemonic::Movn) {
        if let Some(w) = written {
            uses |= int_arg_bit(w);
        }
        written = None;
    }
    if let Some(w) = written {
        defs |= int_arg_bit(w);
    }
    let (fread, fwrote) = float_operands_mask(ins);
    uses |= (((fread >> 12) & 0xFF) as u16) << 8;
    defs |= (((fwrote >> 12) & 0xFF) as u16) << 8;
    (uses, defs)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum NodeKey {
    Pc(u32),
    Call(u32),
    Tail(u32),
}

#[derive(Clone, Debug)]
pub struct CfgNode {
    pub uses_or_callee: u32, // if is_call: callee addr (or u32::MAX for None); else: u16 uses mask
    pub defs: u16,
    pub succs: [Option<NodeKey>; 2],
    pub succ_len: u8,
    pub is_call: bool,
}

impl CfgNode {
    fn new(uses: u16, defs: u16, s0: Option<NodeKey>, s1: Option<NodeKey>) -> Self {
        let succ_len = if s1.is_some() { 2 } else if s0.is_some() { 1 } else { 0 };
        CfgNode { uses_or_callee: uses as u32, defs, succs: [s0, s1], succ_len, is_call: false }
    }
    fn call_node(callee: Option<u32>, defs: u16, s0: Option<NodeKey>) -> Self {
        let succ_len = if s0.is_some() { 1 } else { 0 };
        CfgNode {
            uses_or_callee: callee.unwrap_or(u32::MAX),
            defs,
            succs: [s0, None],
            succ_len,
            is_call: true,
        }
    }
}

/// Compact indexed CFG for fast liveness iteration.
pub struct FuncGraph {
    pub entry_idx: Option<usize>,
    pub pc_to_idx: HashMap<u32, usize>,
    pub nodes: Vec<CfgNode>,
    pub succ_idxs: Vec<[usize; 2]>,
    pub succ_lens: Vec<u8>,
    pub order: Vec<usize>, // extra nodes first, then PC nodes descending (matching calls.live_map)
}

pub fn build_graph(
    start: u32,
    end: u32,
    image: &[u8],
    base: u32,
    func_set: &HashSet<u32>,
) -> FuncGraph {
    let mut raw_nodes: HashMap<NodeKey, CfgNode> = HashMap::new();
    let mut slots: HashSet<u32> = HashSet::new();
    let mut address = start;
    while address < end {
        if slots.contains(&address) {
            address += 4;
            continue;
        }
        let ins = decode(word_at(image, base, address), address);
        let (uses, defs) = effects(&ins);
        if !ins.has_delay_slot() || address + 4 >= end {
            let succ = if ins.has_delay_slot() || (ins.is_jump() && !ins.is_call()) {
                None
            } else if address + 4 < end {
                Some(NodeKey::Pc(address + 4))
            } else {
                None
            };
            raw_nodes.insert(NodeKey::Pc(address), CfgNode::new(uses, defs, succ, None));
            address += 4;
            continue;
        }
        let slot = address + 4;
        slots.insert(slot);
        let (slot_uses, slot_defs) = effects(&decode(word_at(image, base, slot), slot));
        let after = address + 8;
        let target = ins.target;
        let inside = target >= start as i64 && target < end as i64;
        let target_u32 = target as u32;

        if ins.is_call() {
            let callee = if ins.mnem == Mnemonic::Jal && target >= 0 && func_set.contains(&target_u32) {
                Some(target_u32)
            } else {
                None
            };
            raw_nodes.insert(NodeKey::Pc(address), CfgNode::new(uses, defs, Some(NodeKey::Pc(slot)), None));
            raw_nodes.insert(NodeKey::Pc(slot), CfgNode::new(slot_uses, slot_defs, Some(NodeKey::Call(address)), None));
            raw_nodes.insert(NodeKey::Call(address), CfgNode::call_node(callee, ALL_ARGUMENTS, Some(NodeKey::Pc(after))));
        } else if ins.is_return() {
            raw_nodes.insert(NodeKey::Pc(address), CfgNode::new(uses, defs, Some(NodeKey::Pc(slot)), None));
            raw_nodes.insert(NodeKey::Pc(slot), CfgNode::new(slot_uses, slot_defs, None, None));
        } else if ins.is_branch() {
            let bt = if inside { NodeKey::Pc(target_u32) } else { NodeKey::Tail(address) };
            let (a0, a1) = if ins.is_likely() {
                (Some(NodeKey::Pc(slot)), Some(NodeKey::Pc(after)))
            } else {
                (Some(NodeKey::Pc(slot)), None)
            };
            let (s0, s1) = if ins.is_likely() {
                (Some(bt), None)
            } else {
                (Some(bt), Some(NodeKey::Pc(after)))
            };
            raw_nodes.insert(NodeKey::Pc(address), CfgNode::new(uses, defs, a0, a1));
            raw_nodes.insert(NodeKey::Pc(slot), CfgNode::new(slot_uses, slot_defs, s0, s1));
            if !inside {
                raw_nodes.insert(NodeKey::Tail(address), CfgNode::call_node(None, 0, None));
            }
        } else {
            raw_nodes.insert(NodeKey::Pc(address), CfgNode::new(uses, defs, Some(NodeKey::Pc(slot)), None));
            if inside {
                raw_nodes.insert(NodeKey::Pc(slot), CfgNode::new(slot_uses, slot_defs, Some(NodeKey::Pc(target_u32)), None));
            } else {
                let callee = if target >= 0 && func_set.contains(&target_u32) {
                    Some(target_u32)
                } else {
                    None
                };
                raw_nodes.insert(NodeKey::Pc(slot), CfgNode::new(slot_uses, slot_defs, Some(NodeKey::Tail(address)), None));
                raw_nodes.insert(NodeKey::Tail(address), CfgNode::call_node(callee, 0, None));
            }
        }
        address += 8;
    }

    let mut key_to_idx: HashMap<NodeKey, usize> = HashMap::with_capacity(raw_nodes.len());
    let mut pc_to_idx: HashMap<u32, usize> = HashMap::new();
    let mut nodes: Vec<CfgNode> = Vec::with_capacity(raw_nodes.len());
    let mut pc_keys: Vec<(u32, usize)> = Vec::new();
    let mut extra_idxs: Vec<usize> = Vec::new();

    for (k, node) in raw_nodes {
        let idx = nodes.len();
        key_to_idx.insert(k, idx);
        match k {
            NodeKey::Pc(pc) => {
                pc_to_idx.insert(pc, idx);
                pc_keys.push((pc, idx));
            }
            _ => extra_idxs.push(idx),
        }
        nodes.push(node);
    }
    pc_keys.sort_unstable_by(|a, b| b.0.cmp(&a.0)); // descending PC order
    let mut order = Vec::with_capacity(nodes.len());
    order.extend(extra_idxs);
    order.extend(pc_keys.into_iter().map(|(_, idx)| idx));

    let mut succ_idxs = vec![[0usize; 2]; nodes.len()];
    let mut succ_lens = vec![0u8; nodes.len()];
    for (i, node) in nodes.iter().enumerate() {
        let mut len = 0u8;
        for s in 0..(node.succ_len as usize) {
            if let Some(sk) = node.succs[s] {
                if let Some(&sidx) = key_to_idx.get(&sk) {
                    succ_idxs[i][len as usize] = sidx;
                    len += 1;
                }
            }
        }
        succ_lens[i] = len;
    }

    let entry_idx = pc_to_idx.get(&start).copied();
    FuncGraph { entry_idx, pc_to_idx, nodes, succ_idxs, succ_lens, order }
}

pub fn live_map_vec(graph: &FuncGraph, param_masks: &HashMap<u32, u16>) -> Vec<u16> {
    let mut live = vec![0u16; graph.nodes.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for &idx in &graph.order {
            let node = &graph.nodes[idx];
            let mut out = 0u16;
            let slen = graph.succ_lens[idx] as usize;
            for s in 0..slen {
                out |= live[graph.succ_idxs[idx][s]];
            }
            let uses = if !node.is_call {
                node.uses_or_callee as u16
            } else if node.uses_or_callee == u32::MAX {
                ALL_ARGUMENTS
            } else {
                param_masks.get(&node.uses_or_callee).copied().unwrap_or(0)
            };
            let value = uses | (out & !node.defs);
            if value != live[idx] {
                live[idx] = value;
                changed = true;
            }
        }
    }
    live
}

fn live_parameters(
    funcs: &[FuncInfo],
    image: &[u8],
    base: u32,
) -> (HashMap<u32, Vec<u8>>, HashMap<u32, u16>) {
    let func_set: HashSet<u32> = funcs.iter().filter(|f| f.size > 0).map(|f| f.addr).collect();
    let graphs: Vec<(u32, FuncGraph)> = funcs
        .iter()
        .filter(|f| f.size > 0)
        .map(|f| (f.addr, build_graph(f.addr, f.end, image, base, &func_set)))
        .collect();
    let mut masks: HashMap<u32, u16> = func_set.iter().map(|&a| (a, 0u16)).collect();
    for _round in 0..40 {
        let mut changed = false;
        for (addr, g) in &graphs {
            let live = live_map_vec(g, &masks);
            let m = g.entry_idx.map(|i| live[i]).unwrap_or(0);
            let slot = masks.get_mut(addr).unwrap();
            if m != *slot {
                *slot = m;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut args = HashMap::with_capacity(masks.len());
    for (&addr, &mask) in &masks {
        let mut v = Vec::new();
        for i in 0..16u8 {
            if (mask >> i) & 1 != 0 {
                v.push(i);
            }
        }
        args.insert(addr, v);
    }
    (args, masks)
}

fn address_taken(funcs: &[FuncInfo], xrefs_to: &[u32], image: &[u8]) -> HashSet<u32> {
    let starts: HashSet<u32> = funcs.iter().map(|f| f.addr).collect();
    let mut taken = HashSet::new();
    for chunk in image.chunks_exact(4) {
        let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if starts.contains(&w) {
            taken.insert(w);
        }
    }
    for &to in xrefs_to {
        if starts.contains(&to) {
            taken.insert(to);
        }
    }
    taken
}

fn float_returning(funcs: &[FuncInfo], image: &[u8], base: u32) -> HashSet<u32> {
    let func_set: HashSet<u32> = funcs.iter().filter(|f| f.size > 0).map(|f| f.addr).collect();
    let mut found = HashSet::new();
    let mut tails: HashMap<u32, Vec<u32>> = HashMap::new();
    for func in funcs.iter().filter(|f| f.size > 0) {
        let (start, end) = (func.addr, func.end);
        let mut pc = start;
        while pc < end {
            let ins = decode(word_at(image, base, pc), pc);
            if ins.is_jump() && ins.mnem == Mnemonic::J && ins.target >= 0 {
                let t = ins.target as u32;
                if func_set.contains(&t) && !(start <= t && t < end) {
                    tails.entry(start).or_default().push(t);
                }
            }
            if ins.is_call() && ins.target >= 0 {
                let t = ins.target as u32;
                if func_set.contains(&t) {
                    let limit = end.min(pc + 8 + 4 * RESULT_WINDOW);
                    let mut after = pc + 8;
                    while after < limit {
                        let step = decode(word_at(image, base, after), after);
                        if step.is_branch() || step.is_jump() || step.is_call() {
                            break;
                        }
                        let (read, written) = float_operands_mask(&step);
                        if read & 1 != 0 {
                            found.insert(t);
                            break;
                        }
                        if written & 1 != 0 {
                            break;
                        }
                        after += 4;
                    }
                }
            }
            pc += 4;
        }
    }
    let mut work: Vec<u32> = found.iter().copied().collect();
    while let Some(a) = work.pop() {
        if let Some(ts) = tails.get(&a) {
            for &target in ts {
                if found.insert(target) {
                    work.push(target);
                }
            }
        }
    }
    found
}

fn int_returning(funcs: &[FuncInfo], image: &[u8], base: u32) -> HashSet<u32> {
    let func_set: HashSet<u32> = funcs.iter().filter(|f| f.size > 0).map(|f| f.addr).collect();
    let mut found = HashSet::new();
    let mut tails: HashMap<u32, Vec<u32>> = HashMap::new();
    for func in funcs.iter().filter(|f| f.size > 0) {
        let (start, end) = (func.addr, func.end);
        let mut pc = start;
        while pc < end {
            let ins = decode(word_at(image, base, pc), pc);
            if ins.is_jump() && ins.mnem == Mnemonic::J && ins.target >= 0 {
                let t = ins.target as u32;
                if func_set.contains(&t) && !(start <= t && t < end) {
                    tails.entry(start).or_default().push(t);
                }
            }
            if ins.is_call() && ins.target >= 0 {
                let t = ins.target as u32;
                if func_set.contains(&t) {
                    let limit = end.min(pc + 8 + 4 * RESULT_WINDOW);
                    let mut after = pc + 8;
                    while after < limit {
                        let step = decode(word_at(image, base, after), after);
                        if (read_registers_mask(&step) >> 2) & 1 != 0 {
                            found.insert(t);
                            break;
                        }
                        if step.is_branch() || step.is_jump() || step.is_call()
                            || written_register(&step) == Some(2)
                        {
                            break;
                        }
                        after += 4;
                    }
                }
            }
            pc += 4;
        }
    }
    let mut work: Vec<u32> = found.iter().copied().collect();
    while let Some(a) = work.pop() {
        if let Some(ts) = tails.get(&a) {
            for &target in ts {
                if found.insert(target) {
                    work.push(target);
                }
            }
        }
    }
    found
}

fn v0_preserving(funcs: &[FuncInfo], image: &[u8], base: u32) -> HashSet<u32> {
    let mut preserving = HashSet::new();
    let mut needs: HashMap<u32, Vec<u32>> = HashMap::new();
    for func in funcs.iter().filter(|f| f.size > 0) {
        let mut writes = false;
        let mut callees = Vec::new();
        let mut pc = func.addr;
        while pc < func.end {
            let ins = decode(word_at(image, base, pc), pc);
            if written_register(&ins) == Some(2)
                || matches!(ins.mnem, Mnemonic::Syscall | Mnemonic::Jalr)
            {
                writes = true;
                break;
            }
            if ins.is_call()
                || (ins.is_jump() && !ins.is_return() && ins.mnem != Mnemonic::Jr)
            {
                if ins.target >= 0 {
                    let t = ins.target as u32;
                    if !(func.addr <= t && t < func.end) {
                        callees.push(t);
                    }
                }
            } else if ins.mnem == Mnemonic::Jr && !ins.is_return() {
                writes = true;
                break;
            }
            pc += 4;
        }
        if !writes {
            preserving.insert(func.addr);
            needs.insert(func.addr, callees);
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        let current: Vec<u32> = preserving.iter().copied().collect();
        for addr in current {
            if let Some(cs) = needs.get(&addr) {
                if cs.iter().any(|c| !preserving.contains(c)) {
                    preserving.remove(&addr);
                    changed = true;
                }
            }
        }
    }
    preserving
}

fn v0_setting(funcs: &[FuncInfo], image: &[u8], base: u32) -> HashSet<u32> {
    let by_addr: BTreeMap<u32, &FuncInfo> = funcs.iter().filter(|f| f.size > 0).map(|f| (f.addr, f)).collect();
    let mut setting: HashSet<u32> = by_addr.keys().copied().collect();

    let writes = |ins: &Insn| -> bool {
        written_register(ins) == Some(2) && !matches!(ins.mnem, Mnemonic::Movz | Mnemonic::Movn)
    };

    let image_end = base as usize + image.len();
    let sets = |func: &FuncInfo, setting: &HashSet<u32>| -> bool {
        let (start, end) = (func.addr, func.end);
        let mut seen = HashSet::new();
        let mut work = vec![start];
        while let Some(pc) = work.pop() {
            if !seen.insert(pc) {
                continue;
            }
            if !(start <= pc && pc < end) || (pc as usize) + 4 > image_end {
                return false;
            }
            let ins = decode(word_at(image, base, pc), pc);
            if !ins.has_delay_slot() {
                if ins.mnem == Mnemonic::Syscall || writes(&ins) {
                    continue;
                }
                if ins.is_jump() || ins.is_branch() {
                    return false;
                }
                work.push(pc + 4);
                continue;
            }
            if pc + 8 > end {
                return false;
            }
            let slot = decode(word_at(image, base, pc + 4), pc + 4);
            let slot_writes = writes(&slot);
            if ins.is_call() {
                if slot_writes {
                    continue;
                }
                if ins.mnem == Mnemonic::Jal && ins.target >= 0 && setting.contains(&(ins.target as u32)) {
                    continue;
                }
                if ins.mnem != Mnemonic::Jal {
                    return false;
                }
                work.push(pc + 8);
                continue;
            }
            if ins.is_return() {
                if !slot_writes {
                    return false;
                }
                continue;
            }
            let mut targets = [0u32; 1];
            let mut tlen = 0usize;
            if ins.is_branch() {
                if !slot_writes {
                    if ins.target < 0 { return false; }
                    targets[tlen] = ins.target as u32;
                    tlen += 1;
                }
                if ins.is_likely() || !slot_writes {
                    work.push(pc + 8);
                }
            } else if matches!(ins.mnem, Mnemonic::J | Mnemonic::B)
                || (ins.is_jump() && ins.target >= 0)
            {
                if slot_writes {
                    continue;
                }
                if ins.target < 0 { return false; }
                targets[tlen] = ins.target as u32;
                tlen += 1;
            } else {
                return false;
            }
            for &target in &targets[..tlen] {
                if start <= target && target < end {
                    work.push(target);
                } else if !setting.contains(&target) {
                    return false;
                }
            }
        }
        true
    };

    let sorted_addrs: Vec<u32> = by_addr.keys().copied().collect();
    let mut changed = true;
    while changed {
        changed = false;
        for &addr in &sorted_addrs {
            if !setting.contains(&addr) {
                continue;
            }
            if !sets(by_addr[&addr], &setting) {
                setting.remove(&addr);
                changed = true;
            }
        }
    }
    setting
}

fn preserved_registers(funcs: &[FuncInfo], image: &[u8], base: u32) -> HashMap<u32, Vec<u8>> {
    let func_set: HashSet<u32> = funcs.iter().filter(|f| f.size > 0).map(|f| f.addr).collect();
    let mut kept: HashMap<u32, u32> = HashMap::with_capacity(func_set.len());
    let mut needs: HashMap<u32, Vec<u32>> = HashMap::with_capacity(func_set.len());

    for func in funcs.iter().filter(|f| f.size > 0) {
        let mut ranges = Vec::with_capacity(1 + func.chunks.len());
        ranges.push((func.addr, func.end));
        ranges.extend_from_slice(&func.chunks);
        let inside = |t: u32| ranges.iter().any(|&(lo, hi)| lo <= t && t < hi);

        let mut written = 0u32;
        let mut callees = Vec::new();
        let mut unknown = false;

        for &(low, high) in &ranges {
            if high < 8 || !decode(word_at(image, base, high - 8), high - 8).ends_block() {
                unknown = true;
            }
            let mut pc = low;
            while pc < high {
                let ins = decode(word_at(image, base, pc), pc);
                if matches!(ins.mnem, Mnemonic::Syscall | Mnemonic::Jalr)
                    || (ins.mnem == Mnemonic::Jr && !ins.is_return())
                {
                    unknown = true;
                    break;
                }
                if let Some(r) = may_write(&ins) {
                    written |= 1u32 << r;
                }
                if (ins.is_call() || ins.is_jump() || ins.is_branch()) && !ins.is_return() {
                    if ins.target < 0 {
                        unknown = true;
                    } else {
                        let t = ins.target as u32;
                        if ins.is_call() || !inside(t) {
                            if ins.is_branch() && !ins.is_call() {
                                unknown = true;
                            } else if func_set.contains(&t) {
                                callees.push(t);
                            } else {
                                unknown = true;
                            }
                        }
                    }
                }
                pc += 4;
            }
            if unknown {
                break;
            }
        }
        kept.insert(func.addr, if unknown { 0 } else { PRESERVABLE_MASK & !written });
        needs.insert(func.addr, callees);
    }

    let mut changed = true;
    while changed {
        changed = false;
        for (&addr, cs) in &needs {
            let cur = kept[&addr];
            let mut val = cur;
            for c in cs {
                val &= kept[c];
            }
            if val != cur {
                kept.insert(addr, val);
                changed = true;
            }
        }
    }

    let mut out = HashMap::new();
    for (addr, mask) in kept {
        if mask != 0 {
            let mut regs = Vec::new();
            for r in 0..32u8 {
                if (mask >> r) & 1 != 0 {
                    regs.push(r);
                }
            }
            out.insert(addr, regs);
        }
    }
    out
}

fn stack_readers(funcs: &[FuncInfo], image: &[u8], base: u32) -> HashSet<u32> {
    use Mnemonic::*;
    let mut readers = HashSet::new();
    let mut frameless_calls: HashMap<u32, Vec<u32>> = HashMap::new();
    for func in funcs.iter().filter(|f| f.size > 0) {
        let mut frame: i32 = 0;
        let mut reads = false;
        let mut callees = Vec::new();
        let mut pc = func.addr;
        while pc < func.end {
            let ins = decode(word_at(image, base, pc), pc);
            if matches!(ins.mnem, Addiu | Daddiu) && ins.rs == 29 {
                if ins.rt == 29 {
                    if ins.imm < 0 && frame == 0 {
                        frame = -ins.imm;
                    }
                    pc += 4;
                    continue;
                }
                if ins.imm >= frame {
                    reads = true;
                }
            } else if matches!(
                ins.mnem,
                Lb | Lbu | Lh | Lhu | Lw | Lwu | Ld | Lq | Lwl | Lwr | Ldl | Ldr | Lwc1 | Lqc2
            ) && ins.rs == 29
                && ins.imm >= frame
            {
                reads = true;
            } else if matches!(ins.mnem, Daddu | Addu | Or)
                && (ins.rs == 29 || ins.rt == 29)
                && frame == 0
                && ins.rd != 29
            {
                reads = true;
            }
            if (ins.is_call() || ins.is_jump()) && ins.target >= 0 {
                let t = ins.target as u32;
                if !(func.addr <= t && t < func.end) {
                    callees.push(t);
                }
            }
            pc += 4;
        }
        if reads {
            readers.insert(func.addr);
        } else if frame == 0 {
            frameless_calls.insert(func.addr, callees);
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (&addr, cs) in &frameless_calls {
            if !readers.contains(&addr) && cs.iter().any(|c| readers.contains(c)) {
                readers.insert(addr);
                changed = true;
            }
        }
    }
    readers
}

/// Exact port of calls.parameters(database, image, base).
pub fn analyze_parameters(
    funcs: &[FuncInfo],
    external_funcs: &[FuncInfo],
    xrefs_to: &[u32],
    image: &[u8],
    base: u32,
) -> Parameters {
    let mut all_funcs = funcs.to_vec();
    all_funcs.extend_from_slice(external_funcs);

    let (args, arg_masks) = live_parameters(&all_funcs, image, base);
    let preserves_v0 = v0_preserving(&all_funcs, image, base);
    let returns_float = float_returning(&all_funcs, image, base);
    let returns_int = int_returning(&all_funcs, image, base);
    let address_taken = address_taken(&all_funcs, xrefs_to, image);
    let preserved = preserved_registers(&all_funcs, image, base);
    let stack_readers = stack_readers(&all_funcs, image, base);
    let sets_v0 = v0_setting(&all_funcs, image, base);

    Parameters {
        args,
        arg_masks,
        preserves_v0,
        returns_float,
        returns_int,
        address_taken,
        preserved,
        stack_readers,
        sets_v0,
    }
}
