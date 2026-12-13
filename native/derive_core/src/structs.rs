//! Structure type recovery (Steensgaard unification with field offsets) and Catalog,
//! matching ps2decomp/structs.py exactly.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::model::{FuncInfo, Layout};
use crate::r5900::{decode, read_registers_mask, read_word, written_register, Insn, Mnemonic};

pub const BLOCK_WIDTH: u8 = 16;
const MAX_TERM_DEPTH: usize = 4;
const MAX_DISPLACEMENT: i64 = 0x8000;
const ARG_REGS: [u8; 8] = [4, 5, 6, 7, 8, 9, 10, 11];
const CALLER_SAVED_MASK: u32 = 0x0000_FFFE | (1 << 24) | (1 << 25) | (1 << 31); // 1..=15, 24, 25, 31
const GP: u8 = 28;

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum UseKind {
    Int,
    Float,
    Zero,
    Derived,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct FieldUse {
    pub width: u8,
    pub kind: UseKind,
    pub signed: Option<bool>,
    pub is_store: bool,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Term {
    Globals,
    Arg(u32, u8),
    Ret(u32),
    Field(Box<Term>, i64),
}

impl Term {
    fn depth(&self) -> usize {
        let mut d = 0;
        let mut cur = self;
        while let Term::Field(inner, _) = cur {
            d += 1;
            cur = inner;
        }
        d
    }

    fn slot_sort_key(&self) -> Option<(u8, u32, u8)> {
        // Matches Python sorting of ("arg", addr, idx) and ("ret", addr): "arg" < "ret"
        match *self {
            Term::Arg(addr, idx) => Some((0, addr, idx)),
            Term::Ret(addr) => Some((1, addr, 0)),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Field {
    pub uses: HashMap<FieldUse, usize>,
    pub functions: HashSet<u32>,
    pub target: Option<usize>,
    pub strides: HashMap<i64, usize>,
}

impl Field {
    pub fn widths_mask(&self) -> u32 {
        let mut m = 0u32;
        for u in self.uses.keys() {
            if u.width != BLOCK_WIDTH && u.width < 32 {
                m |= 1u32 << u.width;
            }
        }
        m
    }

    pub fn max_width_or_4(&self) -> i64 {
        let mut best = 0u8;
        for u in self.uses.keys() {
            if u.width != BLOCK_WIDTH && u.width > best {
                best = u.width;
            }
        }
        if best == 0 { 4 } else { best as i64 }
    }
}

#[derive(Clone, Debug, Default)]
pub struct TypeGraph {
    pub parent: Vec<usize>,
    pub fields: Vec<HashMap<i64, Field>>,
    pub slots: Vec<Vec<Term>>,
    pub embeds: Vec<HashMap<i64, usize>>,
    pub ids: HashMap<Term, usize>,
    pub refused: usize,
    pub joined: usize,
}

impl TypeGraph {
    pub fn new_node(&mut self) -> usize {
        let id = self.parent.len();
        self.parent.push(id);
        self.fields.push(HashMap::new());
        self.slots.push(Vec::new());
        self.embeds.push(HashMap::new());
        id
    }

    pub fn find(&mut self, mut node: usize) -> usize {
        let mut root = node;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        while self.parent[node] != root {
            let next = self.parent[node];
            self.parent[node] = root;
            node = next;
        }
        root
    }

    pub fn find_ro(&self, mut node: usize) -> usize {
        while self.parent[node] != node {
            node = self.parent[node];
        }
        node
    }

    pub fn node(&mut self, term: &Term) -> usize {
        if let Term::Field(base, off) = term {
            let b = self.node(base);
            return self.target(b, *off);
        }
        if let Some(&id) = self.ids.get(term) {
            return id;
        }
        let id = self.new_node();
        self.ids.insert(term.clone(), id);
        self.slots[id].push(term.clone());
        id
    }

    pub fn field_mut(&mut self, node: usize, offset: i64) -> &mut Field {
        let root = self.find(node);
        self.fields[root].entry(offset).or_default()
    }

    pub fn target(&mut self, node: usize, offset: i64) -> usize {
        let root = self.find(node);
        if let Some(t) = self.fields[root].get(&offset).and_then(|f| f.target) {
            return t;
        }
        let t = self.new_node();
        self.fields[root].entry(offset).or_default().target = Some(t);
        t
    }

    pub fn compatible(&mut self, a: usize, b: usize) -> bool {
        let mut stack = vec![(a, b)];
        let mut seen: HashSet<(usize, usize)> = HashSet::new();
        while let Some((x0, y0)) = stack.pop() {
            let x = self.find(x0);
            let y = self.find(y0);
            if x == y || !seen.insert((x, y)) {
                continue;
            }
            for (&off, &ex_node) in &self.embeds[x] {
                if let Some(&ey_node) = self.embeds[y].get(&off) {
                    stack.push((ex_node, ey_node));
                }
            }
            // Iterate smaller map for speed
            let (small, big) = if self.fields[x].len() <= self.fields[y].len() {
                (&self.fields[x], &self.fields[y])
            } else {
                (&self.fields[y], &self.fields[x])
            };
            for (&off, fx) in small {
                if let Some(fy) = big.get(&off) {
                    let wx = fx.widths_mask();
                    let wy = fy.widths_mask();
                    if wx != 0 && wy != 0 && wx != wy {
                        return false;
                    }
                    if let (Some(tx), Some(ty)) = (fx.target, fy.target) {
                        stack.push((tx, ty));
                    }
                }
            }
        }
        true
    }

    pub fn embed(&mut self, outer: usize, offset: i64, inner: usize) -> bool {
        let root = self.find(outer);
        if let Some(&existing) = self.embeds[root].get(&offset) {
            return self.join(existing, inner);
        }
        self.embeds[root].insert(offset, inner);
        true
    }

    pub fn join(&mut self, a: usize, b: usize) -> bool {
        if self.find(a) == self.find(b) {
            return true;
        }
        if !self.compatible(a, b) {
            self.refused += 1;
            return false;
        }
        self.joined += 1;
        let mut work = vec![(a, b)];
        while let Some((x0, y0)) = work.pop() {
            let mut x = self.find(x0);
            let mut y = self.find(y0);
            if x == y {
                continue;
            }
            if self.fields[x].len() > self.fields[y].len() {
                std::mem::swap(&mut x, &mut y);
            }
            self.parent[x] = y;
            let sx = std::mem::take(&mut self.slots[x]);
            for t in sx {
                if !self.slots[y].contains(&t) {
                    self.slots[y].push(t);
                }
            }
            let fx = std::mem::take(&mut self.fields[x]);
            for (offset, field) in fx {
                if let Some(other) = self.fields[y].get_mut(&offset) {
                    for (u, c) in field.uses {
                        *other.uses.entry(u).or_insert(0) += c;
                    }
                    other.functions.extend(field.functions);
                    for (s, c) in field.strides {
                        *other.strides.entry(s).or_insert(0) += c;
                    }
                    if let Some(ft) = field.target {
                        if let Some(ot) = other.target {
                            work.push((ft, ot));
                        } else {
                            other.target = Some(ft);
                        }
                    }
                } else {
                    self.fields[y].insert(offset, field);
                }
            }
            let ex = std::mem::take(&mut self.embeds[x]);
            for (offset, inner) in ex {
                if let Some(&existing) = self.embeds[y].get(&offset) {
                    work.push((inner, existing));
                } else {
                    self.embeds[y].insert(offset, inner);
                }
            }
        }
        true
    }
}

#[inline]
fn sign32(v: i64) -> i64 {
    (v as u32) as i32 as i64
}

#[inline]
fn word_at(image: &[u8], base: u32, pc: u32) -> u32 {
    read_word(image, base, pc).unwrap_or(0)
}

fn access_info(m: Mnemonic) -> Option<(u8, UseKind, Option<bool>, bool)> {
    use Mnemonic::*;
    use UseKind::*;
    Some(match m {
        Lb => (1, Int, Some(true), false),
        Lbu => (1, Int, Some(false), false),
        Lh => (2, Int, Some(true), false),
        Lhu => (2, Int, Some(false), false),
        Lw => (4, Int, Some(true), false),
        Lwu => (4, Int, Some(false), false),
        Ld => (8, Int, Some(false), false),
        Lq => (16, Int, Some(false), false),
        Lwc1 => (4, Float, None, false),
        Sb => (1, Int, None, true),
        Sh => (2, Int, None, true),
        Sw => (4, Int, None, true),
        Sd => (8, Int, None, true),
        Sq => (16, Int, None, true),
        Swc1 => (4, Float, None, true),
        _ => return None,
    })
}

/// Exact port of structs.argument_use.
fn argument_use(funcs: &[FuncInfo], image: &[u8], base: u32) -> HashSet<(u32, u8)> {
    let func_set: HashSet<u32> = funcs.iter().filter(|f| f.size > 0).map(|f| f.addr).collect();
    let mut used: HashSet<(u32, u8)> = HashSet::new();
    let mut passes: HashMap<(u32, u8), Vec<(u32, u8)>> = HashMap::new();

    for func in funcs.iter().filter(|f| f.size > 0) {
        let (start, end) = (func.addr, func.end);
        // reg -> original arg index (0..7)
        let mut orig: [Option<u8>; 32] = [None; 32];
        for (idx, &reg) in ARG_REGS.iter().enumerate() {
            orig[reg as usize] = Some(idx as u8);
        }
        let mut addr = start;
        while addr < end {
            let ins = decode(word_at(image, base, addr), addr);
            let mut seq = [ins, ins];
            let slen;
            if ins.has_delay_slot() && addr + 4 < end {
                seq[0] = decode(word_at(image, base, addr + 4), addr + 4);
                seq[1] = ins;
                slen = 2;
            } else {
                slen = 1;
            }
            for step in &seq[..slen] {
                if step.is_call() || (step.is_jump() && step.mnem == Mnemonic::J) {
                    if step.target >= 0 {
                        let target = step.target as u32;
                        if func_set.contains(&target) && !(start <= target && target < end) {
                            for (arg_pos, &reg) in ARG_REGS.iter().enumerate() {
                                if let Some(orig_idx) = orig[reg as usize] {
                                    passes.entry((target, arg_pos as u8)).or_default().push((start, orig_idx));
                                }
                            }
                        }
                    }
                    if step.is_call() {
                        for r in 0..32u8 {
                            if (CALLER_SAVED_MASK >> r) & 1 != 0 {
                                orig[r as usize] = None;
                            }
                        }
                    }
                    continue;
                }
                let rmask = read_registers_mask(step);
                for r in 0..32u8 {
                    if (rmask >> r) & 1 != 0 {
                        if let Some(orig_idx) = orig[r as usize] {
                            used.insert((start, orig_idx));
                        }
                    }
                }
                if let Some(w) = written_register(step) {
                    orig[w as usize] = None;
                }
            }
            addr += if slen == 2 { 8 } else { 4 };
        }
    }

    let mut work: Vec<(u32, u8)> = used.iter().copied().collect();
    while let Some(slot) = work.pop() {
        if let Some(callers) = passes.get(&slot) {
            for &caller in callers {
                if used.insert(caller) {
                    work.push(caller);
                }
            }
        }
    }
    used
}

#[derive(Clone, Debug)]
enum Event {
    Access {
        owner: u32,
        term: Term,
        offset: i64,
        width: u8,
        kind: UseKind,
        signed: Option<bool>,
        is_store: bool,
    },
    Link {
        a: Term,
        b: Term,
        callee: Option<u32>,
    },
    Embed {
        outer: Term,
        offset: i64,
        inner: Term,
        callee: Option<u32>,
    },
}

type RegState = [Option<(Term, i64)>; 32];

fn intersect_states(states: &[RegState]) -> RegState {
    let mut out: RegState = std::array::from_fn(|_| None);
    if states.is_empty() {
        return out;
    }
    for r in 0..32 {
        if let Some(ref first) = states[0][r] {
            if states[1..].iter().all(|s| s[r].as_ref() == Some(first)) {
                out[r] = Some(first.clone());
            }
        }
    }
    out
}

fn scan(
    func: &FuncInfo,
    image: &[u8],
    base: u32,
    layout: &Layout,
    func_set: &HashSet<u32>,
    used: &HashSet<(u32, u8)>,
    events: &mut Vec<Event>,
    callers: &mut HashMap<u32, HashSet<u32>>,
) {
    let (start, end) = (func.addr, func.end);
    let mut loop_kill: HashMap<u32, u32> = HashMap::new();
    let mut has_jump_table = false;
    let mut addr = start;
    while addr < end {
        let ins = decode(word_at(image, base, addr), addr);
        if ins.mnem == Mnemonic::Jr && ins.rs != 31 {
            has_jump_table = true;
        }
        if (ins.is_branch() || ins.is_jump())
            && ins.target >= start as i64
            && ins.target <= addr as i64
        {
            let target = ins.target as u32;
            let limit = end.min(addr + 8);
            let entry = loop_kill.entry(target).or_insert(0);
            let mut inner = target;
            while inner < limit {
                if let Some(r) = written_register(&decode(word_at(image, base, inner), inner)) {
                    *entry |= 1u32 << r;
                }
                inner += 4;
            }
        }
        addr += 4;
    }

    let mut pending: HashMap<u32, Vec<RegState>> = HashMap::new();
    let mut state: RegState = std::array::from_fn(|_| None);
    for (idx, &reg) in ARG_REGS.iter().enumerate() {
        state[reg as usize] = Some((Term::Arg(start, idx as u8), 0));
    }
    state[GP as usize] = Some((Term::Globals, layout.gp as i64));
    let mut reachable = true;

    let apply = |ins: &Insn, st: &mut RegState, evs: &mut Vec<Event>| {
        let m = ins.mnem;
        if let Some((width, kind, signed, is_store)) = access_info(m) {
            let held = st[ins.rs as usize].clone();
            let mut offset = 0i64;
            if let Some((ref base_term, disp)) = held {
                offset = disp + ins.imm as i64;
                let stored_kind = if is_store && ins.rt == 0 { UseKind::Zero } else { kind };
                evs.push(Event::Access {
                    owner: start,
                    term: base_term.clone(),
                    offset,
                    width,
                    kind: stored_kind,
                    signed,
                    is_store,
                });
            }
            if is_store {
                if let (Some((base_term, _)), Some((val_term, val_disp))) =
                    (&held, &st[ins.rt as usize])
                {
                    if *val_disp == 0
                        && width == 4
                        && kind == UseKind::Int
                        && ins.rt != 0
                        && base_term.depth() < MAX_TERM_DEPTH
                    {
                        evs.push(Event::Link {
                            a: Term::Field(Box::new(base_term.clone()), offset),
                            b: val_term.clone(),
                            callee: None,
                        });
                    }
                }
                return;
            }
            if kind == UseKind::Float {
                return;
            }
            if let Some((base_term, _)) = held {
                if width == 4 && base_term.depth() < MAX_TERM_DEPTH {
                    st[ins.rt as usize] = Some((Term::Field(Box::new(base_term), offset), 0));
                    return;
                }
            }
            st[ins.rt as usize] = None;
            return;
        }
        if matches!(m, Mnemonic::Daddu | Mnemonic::Addu | Mnemonic::Or | Mnemonic::Dadd) && ins.rd != 0 {
            if ins.rt == 0 && st[ins.rs as usize].is_some() {
                st[ins.rd as usize] = st[ins.rs as usize].clone();
                return;
            }
            if ins.rs == 0 && st[ins.rt as usize].is_some() {
                st[ins.rd as usize] = st[ins.rt as usize].clone();
                return;
            }
        }
        if matches!(m, Mnemonic::Addiu | Mnemonic::Daddiu) {
            if let Some((ref term, disp)) = st[ins.rs as usize] {
                if *term == Term::Globals || (disp + ins.imm as i64).abs() <= MAX_DISPLACEMENT {
                    let next = (term.clone(), sign32(disp + ins.imm as i64));
                    st[ins.rt as usize] = Some(next);
                    return;
                }
            }
        }
        if m == Mnemonic::Lui {
            st[ins.rt as usize] = Some((Term::Globals, sign32((ins.imm as i64) << 16)));
            return;
        }
        if m == Mnemonic::Ori {
            if let Some((Term::Globals, disp)) = st[ins.rs as usize] {
                // Match structs.py:278 / r5900.py:772 where ori carries signed imm.
                st[ins.rt as usize] = Some((Term::Globals, sign32(disp | ins.imm as i64)));
                return;
            }
        }
        if let Some(r) = written_register(ins) {
            st[r as usize] = None;
        }
    };

    let link_call = |target: u32,
                     st: &RegState,
                     evs: &mut Vec<Event>,
                     callers_map: &mut HashMap<u32, HashSet<u32>>| {
        for (idx, &reg) in ARG_REGS.iter().enumerate() {
            let Some((ref term, disp)) = st[reg as usize] else { continue };
            if !used.contains(&(target, idx as u8)) {
                continue;
            }
            if disp == 0 {
                evs.push(Event::Link {
                    a: term.clone(),
                    b: Term::Arg(target, idx as u8),
                    callee: Some(target),
                });
                callers_map.entry(target).or_default().insert(start);
            } else if disp > 0 {
                evs.push(Event::Embed {
                    outer: term.clone(),
                    offset: disp,
                    inner: Term::Arg(target, idx as u8),
                    callee: Some(target),
                });
                callers_map.entry(target).or_default().insert(start);
            }
        }
    };

    let mut address = start;
    while address < end {
        let has_pending = pending.contains_key(&address);
        let kill_mask = loop_kill.get(&address).copied();
        if has_pending || kill_mask.is_some() || !reachable {
            let mut incoming = pending.remove(&address).unwrap_or_default();
            if reachable {
                incoming.push(state);
            }
            state = intersect_states(&incoming);
            if let Some(km) = kill_mask {
                for r in 0..32u8 {
                    if (km >> r) & 1 != 0 {
                        state[r as usize] = None;
                    }
                }
            }
            reachable = !incoming.is_empty() || has_jump_table;
        }

        let ins = decode(word_at(image, base, address), address);
        if !ins.has_delay_slot() || address + 4 >= end {
            apply(&ins, &mut state, events);
            address += 4;
            continue;
        }
        let delay = decode(word_at(image, base, address + 4), address + 4);

        if ins.is_call() {
            apply(&delay, &mut state, events);
            let target = if ins.mnem == Mnemonic::Jal && ins.target >= 0 {
                ins.target as u32
            } else {
                u32::MAX
            };
            if func_set.contains(&target) {
                link_call(target, &state, events, callers);
            }
            for r in 0..32u8 {
                if (CALLER_SAVED_MASK >> r) & 1 != 0 {
                    state[r as usize] = None;
                }
            }
            if func_set.contains(&target) {
                state[2] = Some((Term::Ret(target), 0));
            }
        } else if ins.is_return() {
            apply(&delay, &mut state, events);
            if let Some((ref term, 0)) = state[2] {
                events.push(Event::Link {
                    a: term.clone(),
                    b: Term::Ret(start),
                    callee: None,
                });
            }
            reachable = false;
        } else if ins.is_branch() {
            let mut taken = state.clone();
            apply(&delay, &mut taken, events);
            if ins.target > address as i64 && ins.target < end as i64 {
                pending.entry(ins.target as u32).or_default().push(taken.clone());
            }
            state = if ins.is_likely() {
                intersect_states(&[state, taken])
            } else {
                taken
            };
        } else {
            apply(&delay, &mut state, events);
            if ins.target > address as i64 && ins.target < end as i64 {
                pending.entry(ins.target as u32).or_default().push(state.clone());
            } else if ins.mnem == Mnemonic::J && ins.target >= 0 {
                let t = ins.target as u32;
                if func_set.contains(&t) {
                    link_call(t, &state, events, callers);
                    events.push(Event::Link {
                        a: Term::Ret(t),
                        b: Term::Ret(start),
                        callee: Some(t),
                    });
                    callers.entry(t).or_default().insert(start);
                }
            }
            reachable = false;
        }
        address += 8;
    }
}

/// Exact port of structs.recover(database, image, base).
pub fn recover(funcs: &[FuncInfo], image: &[u8], base: u32, layout: &Layout) -> TypeGraph {
    let func_set: HashSet<u32> = funcs.iter().filter(|f| f.size > 0).map(|f| f.addr).collect();
    let used = argument_use(funcs, image, base);
    let mut callers: HashMap<u32, HashSet<u32>> = HashMap::new();
    let mut events: Vec<Event> = Vec::new();
    for func in funcs.iter().filter(|f| f.size > 0) {
        scan(func, image, base, layout, &func_set, &used, &mut events, &mut callers);
    }

    let mut graph = TypeGraph::default();
    let mut links: Vec<Event> = Vec::new();
    for ev in events {
        match ev {
            Event::Access { owner, term, offset, width, kind, signed, is_store } => {
                let n = graph.node(&term);
                let f = graph.field_mut(n, offset);
                *f.uses.entry(FieldUse { width, kind, signed, is_store }).or_insert(0) += 1;
                f.functions.insert(owner);
            }
            link_or_embed => links.push(link_or_embed),
        }
    }
    // Stable sort by caller count, matching Python list.sort
    links.sort_by_key(|ev| match ev {
        Event::Link { callee: Some(c), .. } | Event::Embed { callee: Some(c), .. } => {
            callers.get(c).map(|s| s.len()).unwrap_or(0)
        }
        _ => 0,
    });
    for ev in links {
        match ev {
            Event::Link { a, b, .. } => {
                let na = graph.node(&a);
                let nb = graph.node(&b);
                graph.join(na, nb);
            }
            Event::Embed { outer, offset, inner, .. } => {
                let no = graph.node(&outer);
                let ni = graph.node(&inner);
                graph.embed(no, offset, ni);
            }
            Event::Access { .. } => {}
        }
    }
    graph
}

pub fn global_pointers(graph: &TypeGraph) -> Vec<u32> {
    let Some(&gid) = graph.ids.get(&Term::Globals) else { return Vec::new() };
    let root = graph.find_ro(gid);
    let mut out = Vec::new();
    for (&addr, field) in &graph.fields[root] {
        if field.target.is_some() && (field.widths_mask() & (1 << 4)) != 0 {
            out.push(addr as u32);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

pub fn offset_name(offset: i64) -> String {
    if offset >= 0 {
        format!("{:X}", offset)
    } else {
        format!("m{:X}", -offset)
    }
}

/// Precomputed, read-only Catalog matching structs.Catalog exactly.
pub struct Catalog {
    pub graph: TypeGraph,
    pub roots: HashSet<usize>,
    pub names: HashMap<usize, String>,
    pub globals: Option<usize>,
    // Precomputed per-root caches (all computed lazily or eagerly at construction)
    pub embedded_map: HashMap<usize, BTreeMap<i64, usize>>,
    pub covering_data: HashMap<usize, (Vec<i64>, Vec<(i64, usize)>, Vec<i64>, i64)>,
    pub arrays_map: HashMap<usize, BTreeMap<i64, (i64, Option<usize>)>>,
    // Precomputed field properties: (root, offset) -> (read_flavour, write_width)
    pub flavours: HashMap<(usize, i64), Option<(u8, bool)>>,
    pub write_widths: HashMap<(usize, i64), Option<u8>>,
    pub arg_slots: HashMap<(u32, u8), usize>,
}

impl Catalog {
    pub fn build(mut graph: TypeGraph) -> Self {
        let mut roots: HashSet<usize> = HashSet::new();
        for node in 0..graph.parent.len() {
            if graph.find(node) == node && !graph.fields[node].is_empty() {
                roots.insert(node);
            }
        }
        let mut names: HashMap<usize, String> = HashMap::new();
        let mut globals = None;
        if let Some(&gid) = graph.ids.get(&Term::Globals) {
            let root = graph.find(gid);
            roots.insert(root);
            globals = Some(root);
            names.insert(root, "globals".to_string());
        }

        let mut named: Vec<(String, usize)> = Vec::new();
        for &root in &roots {
            let mut terms: Vec<(u8, u32, u8)> = graph.slots[root]
                .iter()
                .filter_map(|t| t.slot_sort_key())
                .collect();
            terms.sort_unstable();
            if let Some(&(kind, addr, idx)) = terms.first() {
                let name = if kind == 0 {
                    format!("S_{:08X}_a{}", addr, idx)
                } else {
                    format!("S_{:08X}_r", addr)
                };
                named.push((name, root));
            }
        }
        named.sort();
        for (name, root) in named {
            names.insert(root, name);
        }

        // Precompute embedded_map
        let mut embedded_map: HashMap<usize, BTreeMap<i64, usize>> = HashMap::new();
        for &root in &roots {
            let mut found = BTreeMap::new();
            let emb: Vec<(i64, usize)> = graph.embeds[root].iter().map(|(&o, &n)| (o, n)).collect();
            for (offset, node) in emb {
                let inner = graph.find(node);
                if roots.contains(&inner) && inner != root {
                    found.insert(offset, inner);
                }
            }
            embedded_map.insert(root, found);
        }

        // BFS naming for pointer-only and embedded-only types
        let mut frontier: Vec<(String, usize)> = names.iter().map(|(&r, n)| (n.clone(), r)).collect();
        frontier.sort();
        let mut frontier: Vec<usize> = frontier.into_iter().map(|(_, r)| r).collect();
        while !frontier.is_empty() {
            let mut following = Vec::new();
            for root in frontier {
                let mut offsets: Vec<i64> = graph.fields[root].keys().copied().collect();
                offsets.sort_unstable();
                for offset in offsets {
                    if let Some(t) = graph.fields[root][&offset].target {
                        let target = graph.find(t);
                        if roots.contains(&target) && !names.contains_key(&target) {
                            let name = if Some(root) == globals {
                                format!("S_g{:08X}", offset as u32)
                            } else {
                                format!("{}_p{}", names[&root], offset_name(offset))
                            };
                            names.insert(target, name);
                            following.push(target);
                        }
                    }
                }
                if let Some(emb) = embedded_map.get(&root) {
                    for (&offset, &inner) in emb {
                        if !names.contains_key(&inner) {
                            let name = if Some(root) == globals {
                                format!("S_g{:08X}_obj", offset as u32)
                            } else {
                                format!("{}_e{}", names[&root], offset_name(offset))
                            };
                            names.insert(inner, name);
                            following.push(inner);
                        }
                    }
                }
            }
            frontier = following;
        }
        let mut sorted_roots: Vec<usize> = roots.iter().copied().collect();
        sorted_roots.sort_unstable();
        for root in &sorted_roots {
            names.entry(*root).or_insert_with(|| format!("S_node{}", root));
        }

        // Precompute field flavours & write widths
        let mut flavours = HashMap::new();
        let mut write_widths = HashMap::new();
        let mut extent_map = HashMap::new();
        for &root in &sorted_roots {
            let mut max_end = i64::MIN;
            for (&offset, field) in &graph.fields[root] {
                flavours.insert((root, offset), Self::compute_read_flavour(field));
                write_widths.insert((root, offset), Self::compute_write_width(field));
                let end = offset + field.max_width_or_4();
                if end > max_end {
                    max_end = end;
                }
            }
            if max_end != i64::MIN {
                extent_map.insert(root, max_end);
            }
        }

        // Precompute covering_data
        let mut covering_data = HashMap::new();
        for &root in &sorted_roots {
            if let Some(emb) = embedded_map.get(&root) {
                let items: Vec<(i64, usize)> = emb.iter().map(|(&a, &i)| (a, i)).collect();
                let starts: Vec<i64> = items.iter().map(|&(a, _)| a).collect();
                let spans: Vec<i64> = items.iter().map(|&(_, inner)| extent_map.get(&inner).copied().unwrap_or(0)).collect();
                let widest = spans.iter().copied().max().unwrap_or(0);
                covering_data.insert(root, (starts, items, spans, widest));
            }
        }

        // Precompute arrays_map
        let mut arrays_map = HashMap::new();
        for &root in &sorted_roots {
            let mut found: BTreeMap<i64, (i64, Option<usize>)> = BTreeMap::new();
            for (&offset, field) in &graph.fields[root] {
                if !field.strides.is_empty() {
                    let mut strides: Vec<(i64, usize)> = field.strides.iter().map(|(&s, &c)| (s, c)).collect();
                    strides.sort_by_key(|&(s, _)| s);
                    // Python max(sorted(field.strides), key=lambda s: field.strides[s])
                    // On ties, Python max keeps the FIRST (smallest s)!
                    let mut best_s = strides[0].0;
                    let mut best_c = strides[0].1;
                    for &(s, c) in &strides[1..] {
                        if c > best_c {
                            best_s = s;
                            best_c = c;
                        }
                    }
                    found.insert(offset, (best_s, None));
                }
            }
            if Some(root) != globals {
                let runs = Self::compute_runs(root, &graph.fields[root], &found, &flavours, &write_widths);
                for (k, v) in runs {
                    found.insert(k, v);
                }
            }
            arrays_map.insert(root, found);
        }

        // Precompute arg_slots for O(1) slot(func, index)
        let mut arg_slots = HashMap::new();
        let ids_copy: Vec<(u32, u8, usize)> = graph
            .ids
            .iter()
            .filter_map(|(t, &id)| match *t {
                Term::Arg(f, i) => Some((f, i, id)),
                _ => None,
            })
            .collect();
        for (f, i, id) in ids_copy {
            let r = graph.find(id);
            if roots.contains(&r) {
                arg_slots.insert((f, i), r);
            }
        }

        Catalog {
            graph,
            roots,
            names,
            globals,
            embedded_map,
            covering_data,
            arrays_map,
            flavours,
            write_widths,
            arg_slots,
        }
    }

    fn compute_read_flavour(field: &Field) -> Option<(u8, bool)> {
        let mut loads: BTreeMap<(u8, bool), usize> = BTreeMap::new();
        for (u, &count) in &field.uses {
            if u.is_store || u.width == BLOCK_WIDTH {
                continue;
            }
            *loads.entry((u.width, u.signed.unwrap_or(false))).or_insert(0) += count;
        }
        if loads.is_empty() {
            return None;
        }
        let mut best: Option<((u8, bool), usize)> = None;
        for (k, c) in loads {
            if best.map(|(_, bc)| c > bc).unwrap_or(true) {
                best = Some((k, c));
            }
        }
        best.map(|(k, _)| k)
    }

    fn compute_write_width(field: &Field) -> Option<u8> {
        let mut widths: BTreeMap<u8, usize> = BTreeMap::new();
        for (u, &count) in &field.uses {
            if u.is_store && u.width != BLOCK_WIDTH {
                *widths.entry(u.width).or_insert(0) += count;
            }
        }
        if widths.is_empty() {
            return None;
        }
        let mut best: Option<(u8, usize)> = None;
        for (w, c) in widths {
            if best.map(|(_, bc)| c > bc).unwrap_or(true) {
                best = Some((w, c));
            }
        }
        best.map(|(w, _)| w)
    }

    fn compute_runs(
        root: usize,
        fields: &HashMap<i64, Field>,
        taken: &BTreeMap<i64, (i64, Option<usize>)>,
        flavours: &HashMap<(usize, i64), Option<(u8, bool)>>,
        write_widths: &HashMap<(usize, i64), Option<u8>>,
    ) -> BTreeMap<i64, (i64, Option<usize>)> {
        let mut by_shape: HashMap<(Option<(u8, bool)>, Option<u8>), Vec<i64>> = HashMap::new();
        for &offset in fields.keys() {
            let shape = (
                flavours.get(&(root, offset)).copied().flatten(),
                write_widths.get(&(root, offset)).copied().flatten(),
            );
            by_shape.entry(shape).or_default().push(offset);
        }
        let mut runs = BTreeMap::new();
        for (shape, mut offsets) in by_shape {
            let width = shape.0.map(|(w, _)| w).or(shape.1).unwrap_or(0) as i64;
            if width == 0 {
                continue;
            }
            offsets.sort_unstable();
            let members: HashSet<i64> = offsets.iter().copied().collect();
            let mut claimed: HashSet<i64> = HashSet::new();
            for (pos, &start) in offsets.iter().enumerate() {
                if claimed.contains(&start) || taken.contains_key(&start) {
                    continue;
                }
                let mut best: (usize, i64) = (0, 0);
                let end_slice = (pos + 9).min(offsets.len());
                for &following in &offsets[pos + 1..end_slice] {
                    let stride = following - start;
                    if stride < width || stride > 0x10000 {
                        continue;
                    }
                    let mut count = 1usize;
                    while members.contains(&(start + (count as i64) * stride)) {
                        count += 1;
                    }
                    let cand = (count, -stride);
                    if cand > best {
                        best = cand;
                    }
                }
                let (count, stride) = (best.0, -best.1);
                let needed = if stride == width { 16 } else { 6 };
                if count >= needed {
                    runs.insert(start, (stride, Some(count)));
                    for i in 0..count {
                        claimed.insert(start + (i as i64) * stride);
                    }
                }
            }
        }
        runs
    }

    #[inline]
    pub fn slot(&self, function: u32, index: u8) -> Option<usize> {
        self.arg_slots.get(&(function, index)).copied()
    }

    #[inline]
    pub fn field(&self, root: usize, offset: i64) -> Option<&Field> {
        self.graph.fields.get(root)?.get(&offset)
    }

    #[inline]
    pub fn read_flavour(&self, root: usize, offset: i64) -> Option<(u8, bool)> {
        self.flavours.get(&(root, offset)).copied().flatten()
    }

    #[inline]
    pub fn write_width(&self, root: usize, offset: i64) -> Option<u8> {
        self.write_widths.get(&(root, offset)).copied().flatten()
    }

    pub fn pointee(&self, root: usize, offset: i64) -> Option<usize> {
        let t = self.field(root, offset)?.target?;
        let target = self.graph.find_ro(t);
        if self.roots.contains(&target) { Some(target) } else { None }
    }

    pub fn arrays(&self, root: usize) -> Option<&BTreeMap<i64, (i64, Option<usize>)>> {
        self.arrays_map.get(&root)
    }

    pub fn covering(&self, root: usize, offset: i64) -> Vec<(i64, usize)> {
        let Some((starts, items, spans, widest)) = self.covering_data.get(&root) else {
            return Vec::new();
        };
        let mut found = Vec::new();
        let pos = starts.partition_point(|&s| s <= offset);
        let mut idx = pos as isize - 1;
        while idx >= 0 {
            let i = idx as usize;
            if offset - starts[i] >= *widest {
                break;
            }
            if offset < starts[i] + spans[i] {
                found.push(items[i]);
            }
            idx -= 1;
        }
        found
    }

    #[allow(dead_code)]
    pub fn locate(&self, root: usize, offset: i64) -> Option<(Vec<(i64, usize)>, usize, i64)> {
        if self.field(root, offset).is_some() {
            return Some((Vec::new(), root, offset));
        }
        for (at, inner) in self.covering(root, offset) {
            if let Some((mut path, owner, local)) = self.locate(inner, offset - at) {
                path.insert(0, (at, inner));
                return Some((path, owner, local));
            }
        }
        None
    }

    pub fn element(&self, root: usize, offset: i64) -> Option<(i64, i64)> {
        let arrays = self.arrays(root)?;
        for (&start, &(stride, count)) in arrays {
            let Some(cnt) = count else { continue };
            if offset < start {
                continue;
            }
            let diff = offset - start;
            if diff % stride == 0 {
                let idx = diff / stride;
                if (idx as usize) < cnt {
                    return Some((start, idx));
                }
            }
        }
        None
    }

    pub fn candidates(&self, root: usize, offset: i64) -> Vec<(Vec<(i64, usize)>, usize, i64)> {
        let direct = self.field(root, offset).map(|_| (Vec::new(), root, offset));
        let mut nested = Vec::new();
        for (at, inner) in self.covering(root, offset) {
            for (mut path, owner, local) in self.candidates(inner, offset - at) {
                path.insert(0, (at, inner));
                nested.push((path, owner, local));
            }
        }
        if Some(root) == self.globals {
            if let Some(d) = direct {
                nested.push(d);
            }
            nested
        } else {
            let mut out = Vec::with_capacity(nested.len() + 1);
            if let Some(d) = direct {
                out.push(d);
            }
            out.extend(nested);
            out
        }
    }

    pub fn kind(field: &Field) -> &'static str {
        let mut has_float = false;
        let mut has_int = false;
        for u in field.uses.keys() {
            if u.width == BLOCK_WIDTH || matches!(u.kind, UseKind::Zero | UseKind::Derived) {
                continue;
            }
            match u.kind {
                UseKind::Float => has_float = true,
                UseKind::Int => has_int = true,
                _ => {}
            }
        }
        match (has_float, has_int) {
            (true, false) => "float",
            (false, true) => "int",
            (true, true) => "mixed",
            (false, false) => "unknown",
        }
    }

    pub fn functions_count(&self, root: usize) -> usize {
        let mut found: BTreeSet<u32> = BTreeSet::new();
        for field in self.graph.fields[root].values() {
            for &f in &field.functions {
                found.insert(f);
            }
        }
        found.len()
    }
}
