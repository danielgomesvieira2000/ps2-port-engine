//! Symbolic path execution, loop derivation, branch merging, and sequential evaluation,
//! matching ps2decomp/paths.py and ps2decomp/symexec.py exactly.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use crate::analysis;
use crate::calls::{self, FuncGraph, Parameters};
use crate::emu::{s32, sx32, Machine, Memory, M32};
use crate::expr::{
    fpr, upper, vf_lane, BinOp, CmpOp, EvalEnv, ExprArena, ExprId, ExprKind, FloatBinOp,
    FloatPredOp, IntDivOp, PredOp, VuOpKind, ARG_COUNT, CALL_FLOAT, FLOAT_ARG_BASE,
    FLOAT_ARG_REGS, FP_ACC, FP_COND, INT_ARG_REGS, REG_HI, REG_LO, UPPER_BASE, V0_IN, VACC_BASE,
    VC_BASE, VF_BASE,
};
use crate::model::{FuncInfo, Layout, MAX_FRAME_SIZE};
use crate::r5900::{
    decode, float_operands_mask, read_word, vu_written, written_register, Insn, Mnemonic,
};
use crate::vu0;

pub const MAX_PATHS: usize = 256;
pub const MAX_UNROLL: usize = 64;
pub const MAX_PATH_STEPS: usize = 2048;
pub const MAX_TOTAL_STEPS: i64 = 150_000;
pub const MAX_EXPR_SIZE: u32 = 4000;
pub const MAX_ITERATIONS: usize = 20_000;

const CALLER_SAVED: [u16; 16] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25];

#[derive(Clone, Debug)]
pub enum DeriveErr {
    Unsupported(String),
    FloatResult,
}

impl DeriveErr {
    pub fn unsupported(msg: impl Into<String>) -> Self {
        DeriveErr::Unsupported(msg.into())
    }
    pub fn message(&self) -> &str {
        match self {
            DeriveErr::Unsupported(s) => s,
            DeriveErr::FloatResult => "returns a float in $f0",
        }
    }
}

pub type DResult<T> = Result<T, DeriveErr>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Store {
    pub address: ExprId,
    pub value: ExprId,
    pub size: u8,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Call {
    pub index: u32,
    pub target: i64, // -1 for indirect call
    pub arguments: Vec<(u8, ExprId)>,
    pub pointer: Option<ExprId>,
    pub sp: Option<u32>,
    pub v0: Option<ExprId>,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct Loop {
    pub id: u32,
    pub head: u32,
    pub init: Vec<(u16, ExprId)>,
    pub carried: Vec<u16>,
    pub body: Vec<Stmt>,
    pub head_epoch: u32,
    pub after_epoch: u32,
    pub exits: usize,
}

#[derive(Clone, Debug)]
pub enum MarkKind {
    Cond(ExprId),
    Call(Call),
    Barrier(u32),
    Loop(Box<Loop>),
}

#[derive(Clone, Debug)]
pub struct Mark {
    pub store_count: usize,
    pub kind: MarkKind,
}

#[derive(Clone, Debug)]
pub enum Leaf {
    Continue(u32, Vec<(u16, ExprId)>),
    Break(u32, u32),
    Unreachable,
    Trap(u32),
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Store(Store),
    Call(Call),
    Barrier(u32),
    Loop(Box<Loop>),
    If { cond: ExprId, then_branch: Vec<Stmt>, else_branch: Vec<Stmt> },
    Continue(u32, Vec<(u16, ExprId)>),
    Break(u32, u32),
    Unreachable,
    Trap(u32),
    Return(Option<ExprId>),
}

#[derive(Clone, Debug)]
pub struct Path {
    pub conditions: Vec<ExprId>,
    pub expression: Option<ExprId>,
    pub stores: Vec<Store>,
    pub marks: Vec<Mark>,
    pub leaf: Option<Leaf>,
}

impl Path {
    pub fn end_stmt(&self) -> Stmt {
        match &self.leaf {
            Some(Leaf::Continue(l, a)) => Stmt::Continue(*l, a.clone()),
            Some(Leaf::Break(l, e)) => Stmt::Break(*l, *e),
            Some(Leaf::Unreachable) => Stmt::Unreachable,
            Some(Leaf::Trap(addr)) => Stmt::Trap(*addr),
            None => Stmt::Return(self.expression),
        }
    }

    pub fn events(&self) -> Vec<Event> {
        let mut out = Vec::with_capacity(self.stores.len() + self.marks.len());
        let mut pos = 0usize;
        for (count, &store) in self.stores.iter().enumerate() {
            while pos < self.marks.len() && self.marks[pos].store_count <= count {
                out.push(Event::from_mark(&self.marks[pos].kind));
                pos += 1;
            }
            out.push(Event::Store(store));
        }
        for m in &self.marks[pos..] {
            out.push(Event::from_mark(&m.kind));
        }
        out
    }

    pub fn calls(&self) -> impl Iterator<Item = &Call> {
        self.marks.iter().filter_map(|m| match &m.kind {
            MarkKind::Call(c) => Some(c),
            _ => None,
        })
    }
}

#[derive(Clone, Debug)]
pub enum Event {
    Store(Store),
    Cond(ExprId),
    Call(Call),
    Barrier(u32),
    Loop(Box<Loop>),
}

impl Event {
    fn from_mark(k: &MarkKind) -> Self {
        match k {
            MarkKind::Cond(e) => Event::Cond(*e),
            MarkKind::Call(c) => Event::Call(c.clone()),
            MarkKind::Barrier(idx) => Event::Barrier(*idx),
            MarkKind::Loop(l) => Event::Loop(l.clone()),
        }
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct PathDerivation {
    pub address: u32,
    pub arena: ExprArena,
    pub paths: Vec<Path>,
    pub returns_float: bool,
    pub cached_tree: Option<Vec<Stmt>>,
}

impl PathDerivation {
    pub fn is_straight_line(&self) -> bool {
        self.paths.len() == 1 && self.paths[0].conditions.is_empty()
    }

    pub fn is_void(&self) -> bool {
        self.paths.iter().all(|p| p.expression.is_none())
    }

    pub fn sequential(&self) -> bool {
        self.paths.iter().any(|p| {
            p.marks.iter().any(|m| {
                matches!(m.kind, MarkKind::Call(_) | MarkKind::Barrier(_) | MarkKind::Loop(_))
            })
        })
    }

    pub fn has_loop_mark(&self) -> bool {
        self.paths.iter().any(|p| p.marks.iter().any(|m| matches!(m.kind, MarkKind::Loop(_))))
    }

    pub fn build_tree(&mut self) -> DResult<Vec<Stmt>> {
        if let Some(ref t) = self.cached_tree {
            return Ok(t.clone());
        }
        let group: Vec<(Vec<Event>, Stmt)> = self
            .paths
            .iter()
            .map(|p| (p.events(), p.end_stmt()))
            .collect();
        let tree = build_tree(&mut self.arena, &group)?;
        self.cached_tree = Some(tree.clone());
        Ok(tree)
    }

    pub fn derivation_args_mask(&self) -> u32 {
        let mut mask = 0u32;
        for path in &self.paths {
            for m in &path.marks {
                if let MarkKind::Loop(l) = &m.kind {
                    for expr in loop_expressions(l) {
                        mask |= self.arena.args_mask(expr);
                    }
                }
            }
            if let Some(expr) = path.expression {
                mask |= self.arena.args_mask(expr);
            }
            for &pred in &path.conditions {
                mask |= self.arena.args_mask(pred);
            }
            for store in &path.stores {
                mask |= self.arena.args_mask(store.address);
                mask |= self.arena.args_mask(store.value);
            }
            for call in path.calls() {
                for &(_i, expr) in &call.arguments {
                    mask |= self.arena.args_mask(expr);
                }
                if let Some(ptr) = call.pointer {
                    mask |= self.arena.args_mask(ptr);
                }
                if let Some(v0) = call.v0 {
                    if (self.arena.args_mask(v0) >> V0_IN) & 1 != 0 && path_uses_call(&self.arena, path, call.index) {
                        mask |= 1u32 << V0_IN;
                    }
                }
            }
        }
        mask
    }

    pub fn evaluate_non_sequential(
        &mut self,
        args: &[u64],
        memory: &mut Memory,
    ) -> Result<(Option<i64>, Vec<(u32, u64, usize)>), String> {
        let mut env = DirectMemEnv { memory };
        let mut selected = None;
        for (idx, path) in self.paths.iter().enumerate() {
            let mut ok = true;
            for &cond in &path.conditions {
                if self.arena.evaluate(cond, args, &mut env)? == 0 {
                    ok = false;
                    break;
                }
            }
            if ok {
                selected = Some(idx);
                break;
            }
        }
        let Some(pidx) = selected else {
            return Err("no path matched: the condition set is incomplete".into());
        };
        if let Some(Leaf::Trap(addr)) = self.paths[pidx].leaf {
            return Err(format!("reached the trap at 0x{:08X}", addr));
        }
        let expr_opt = self.paths[pidx].expression;
        let stores: Vec<Store> = self.paths[pidx].stores.clone();

        let result = if let Some(expr) = expr_opt {
            let s = self.arena.simplify(expr);
            let mut env = DirectMemEnv { memory };
            let v = self.arena.evaluate(s, args, &mut env)?;
            Some(s32(v & M32))
        } else {
            None
        };

        let mut writes = Vec::with_capacity(stores.len());
        for st in stores {
            let sa = self.arena.simplify(st.address);
            let sv = self.arena.simplify(st.value);
            let mut env = DirectMemEnv { memory };
            let addr = (self.arena.evaluate(sa, args, &mut env)? & M32) as u32;
            let val = self.arena.evaluate(sv, args, &mut env)?;
            let mask = if st.size == 8 { u64::MAX } else { (1u64 << (st.size as u32 * 8)) - 1 };
            writes.push((addr, val & mask, st.size as usize));
        }
        Ok((result, writes))
    }

    pub fn run_sequential(
        &mut self,
        args: &[u64],
        machine: &mut Machine,
        budget: i64,
    ) -> Result<Option<i64>, String> {
        let tree = self.build_tree().map_err(|e| e.message().to_string())?;
        let mut exec = Execution::new(machine, budget);
        let res = run_tree(&mut self.arena, &tree, args, &mut exec)?;
        exec.flush()?;
        match res {
            RunOutcome::Returned(Some(v)) => Ok(Some(s32(v & M32))),
            _ => Ok(None),
        }
    }
}

struct DirectMemEnv<'a> {
    memory: &'a mut Memory,
}

impl<'a> EvalEnv for DirectMemEnv<'a> {
    fn read(&mut self, addr: u32, size: usize, signed: bool, _epoch: u32) -> Result<u64, String> {
        self.memory.read_int(addr, size, signed).map(|v| v as u64).map_err(|e| e.message())
    }
    fn call_result(&self, _: u32) -> Result<u64, String> { Err("no call result".into()) }
    fn call_float_result(&self, _: u32) -> Result<u64, String> { Err("no call float result".into()) }
    fn var(&self, _: u32, _: u16) -> Result<u64, String> { Err("no var".into()) }
    fn exit_taken(&self, _: u32) -> Option<u32> { None }
}

pub struct Execution<'a> {
    pub machine: &'a mut Machine,
    pub budget: i64,
    pub markers: HashMap<u32, usize>,
    pub results: HashMap<u32, u64>,
    pub float_results: HashMap<u32, u64>,
    pub pending: Vec<(u32, u64, usize)>,
    pub vars: HashMap<(u32, u16), u64>,
    pub exits: HashMap<u32, u32>,
}

impl<'a> Execution<'a> {
    pub fn new(machine: &'a mut Machine, budget: i64) -> Self {
        let mut markers = HashMap::new();
        markers.insert(0, machine.memory.journal_mark());
        Execution {
            machine,
            budget,
            markers,
            results: HashMap::new(),
            float_results: HashMap::new(),
            pending: Vec::new(),
            vars: HashMap::new(),
            exits: HashMap::new(),
        }
    }

    pub fn store(&mut self, addr: u32, val: u64, size: usize) {
        self.pending.push((addr, val, size));
    }

    pub fn flush(&mut self) -> Result<(), String> {
        for (addr, val, size) in self.pending.drain(..) {
            self.machine.memory.write_int(addr, val, size).map_err(|e| e.message())?;
        }
        Ok(())
    }

    pub fn barrier(&mut self, index: u32) -> Result<(), String> {
        self.flush()?;
        self.markers.insert(index, self.machine.memory.journal_mark());
        Ok(())
    }

    pub fn call(&mut self, index: u32, target: u32, vector: &[u64; 17], sp: Option<u32>) -> Result<(), String> {
        self.flush()?;
        let stack_top = Some(sp.unwrap_or_else(|| self.machine.layout.callee_stack_top()));
        self.machine
            .call(target, vector, self.budget, stack_top)
            .map_err(|e| e.message())?;
        self.results.insert(index, self.machine.get(2));
        self.float_results.insert(index, self.machine.fpr[0] & M32);
        self.markers.insert(index, self.machine.memory.journal_mark());
        Ok(())
    }
}

impl<'a> EvalEnv for Execution<'a> {
    fn read(&mut self, addr: u32, size: usize, signed: bool, epoch: u32) -> Result<u64, String> {
        let marker = *self.markers.get(&epoch).ok_or_else(|| format!("KeyError: {}", epoch))?;
        self.machine
            .memory
            .read_int_at_marker(addr, size, signed, marker)
            .map(|v| v as u64)
            .map_err(|e| e.message())
    }
    fn call_result(&self, index: u32) -> Result<u64, String> {
        self.results.get(&index).copied().ok_or_else(|| format!("KeyError: {}", index))
    }
    fn call_float_result(&self, index: u32) -> Result<u64, String> {
        self.float_results.get(&index).copied().ok_or_else(|| format!("KeyError: {}", index))
    }
    fn var(&self, loop_id: u32, register: u16) -> Result<u64, String> {
        self.vars.get(&(loop_id, register)).copied().ok_or_else(|| format!("KeyError: ({}, {})", loop_id, register))
    }
    fn exit_taken(&self, loop_id: u32) -> Option<u32> {
        self.exits.get(&loop_id).copied()
    }
}

enum RunOutcome {
    None,
    Returned(Option<u64>),
    Continue,
    Break,
}

fn run_tree(
    arena: &mut ExprArena,
    stmts: &[Stmt],
    args: &[u64],
    exec: &mut Execution,
) -> Result<RunOutcome, String> {
    for stmt in stmts {
        match stmt {
            Stmt::Store(st) => {
                let sa = arena.simplify(st.address);
                let sv = arena.simplify(st.value);
                let addr = (arena.evaluate(sa, args, exec)? & M32) as u32;
                let val = arena.evaluate(sv, args, exec)?;
                exec.store(addr, val, st.size as usize);
            }
            Stmt::Call(call) => {
                let mut vec = [0u64; 17];
                for &(idx, expr) in &call.arguments {
                    let s = arena.simplify(expr);
                    vec[idx as usize] = arena.evaluate(s, args, exec)?;
                }
                if let Some(v0) = call.v0 {
                    let s = arena.simplify(v0);
                    vec[V0_IN as usize] = arena.evaluate(s, args, exec)?;
                }
                let target = if let Some(ptr) = call.pointer {
                    let s = arena.simplify(ptr);
                    (arena.evaluate(s, args, exec)? & M32) as u32
                } else {
                    call.target as u32
                };
                exec.call(call.index, target, &vec, call.sp)?;
            }
            Stmt::Barrier(idx) => {
                exec.barrier(*idx)?;
            }
            Stmt::Loop(lp) => {
                let out = run_loop(arena, lp, args, exec)?;
                if !matches!(out, RunOutcome::None) {
                    return Ok(out);
                }
            }
            Stmt::If { cond, then_branch, else_branch } => {
                let taken = arena.evaluate(*cond, args, exec)? != 0;
                return run_tree(arena, if taken { then_branch } else { else_branch }, args, exec);
            }
            Stmt::Continue(loop_id, assignments) => {
                let mut vals = Vec::with_capacity(assignments.len());
                for &(reg, expr) in assignments {
                    let s = arena.simplify(expr);
                    vals.push((reg, arena.evaluate(s, args, exec)?));
                }
                for (reg, val) in vals {
                    exec.vars.insert((*loop_id, reg), val);
                }
                return Ok(RunOutcome::Continue);
            }
            Stmt::Break(loop_id, exit_idx) => {
                exec.exits.insert(*loop_id, *exit_idx);
                return Ok(RunOutcome::Break);
            }
            Stmt::Unreachable => return Ok(RunOutcome::None),
            Stmt::Trap(addr) => return Err(format!("reached the trap at 0x{:08X}", addr)),
            Stmt::Return(expr_opt) => {
                if let Some(expr) = expr_opt {
                    let s = arena.simplify(*expr);
                    return Ok(RunOutcome::Returned(Some(arena.evaluate(s, args, exec)?)));
                }
                return Ok(RunOutcome::Returned(None));
            }
        }
    }
    Ok(RunOutcome::None)
}

fn run_loop(
    arena: &mut ExprArena,
    lp: &Loop,
    args: &[u64],
    exec: &mut Execution,
) -> Result<RunOutcome, String> {
    let init_map: HashMap<u16, ExprId> = lp.init.iter().copied().collect();
    let mut vals = Vec::with_capacity(lp.carried.len());
    for &reg in &lp.carried {
        let v = if let Some(&e) = init_map.get(&reg) {
            let s = arena.simplify(e);
            arena.evaluate(s, args, exec)?
        } else {
            0
        };
        vals.push((reg, v));
    }
    for (reg, val) in vals {
        exec.vars.insert((lp.id, reg), val);
    }
    for _ in 0..MAX_ITERATIONS {
        exec.barrier(lp.head_epoch)?;
        match run_tree(arena, &lp.body, args, exec)? {
            RunOutcome::Continue => continue,
            RunOutcome::Break => {
                exec.barrier(lp.after_epoch)?;
                return Ok(RunOutcome::None);
            }
            ret @ RunOutcome::Returned(_) => return Ok(ret),
            RunOutcome::None => return Err("a loop body ended without continuing or leaving".into()),
        }
    }
    Err(format!("a loop ran more than {} iterations", MAX_ITERATIONS))
}

// -- tree helpers ------------------------------------------------------------

pub fn tree_expressions(stmts: &[Stmt], out: &mut Vec<ExprId>) {
    for stmt in stmts {
        match stmt {
            Stmt::Store(s) => {
                out.push(s.address);
                out.push(s.value);
            }
            Stmt::Call(c) => {
                for &(_i, e) in &c.arguments {
                    out.push(e);
                }
                if let Some(ptr) = c.pointer {
                    out.push(ptr);
                }
            }
            Stmt::If { cond, then_branch, else_branch } => {
                out.push(*cond);
                tree_expressions(then_branch, out);
                tree_expressions(else_branch, out);
            }
            Stmt::Loop(l) => {
                for &(_r, e) in &l.init {
                    out.push(e);
                }
                tree_expressions(&l.body, out);
            }
            Stmt::Continue(_, assigns) => {
                for &(_r, e) in assigns {
                    out.push(e);
                }
            }
            Stmt::Return(Some(e)) => out.push(*e),
            _ => {}
        }
    }
}

pub fn loop_expressions(l: &Loop) -> Vec<ExprId> {
    let mut out = Vec::new();
    for &(_r, e) in &l.init {
        out.push(e);
    }
    tree_expressions(&l.body, &mut out);
    out
}

pub fn mentions_call(arena: &ExprArena, expr: ExprId, index: u32, register: Option<u16>) -> bool {
    let mut seen = HashSet::new();
    let mut stack = vec![expr];
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        if let ExprKind::CallResult { index: ci, register: cr, .. } = arena.kind(node) {
            if *ci == index && (register.is_none() || register == Some(*cr)) {
                return true;
            }
        }
        let (kids, len) = arena.children_of(node);
        for i in 0..len {
            stack.push(kids[i]);
        }
    }
    false
}

pub fn path_uses_call(arena: &ExprArena, path: &Path, index: u32) -> bool {
    if let Some(e) = path.expression {
        if mentions_call(arena, e, index, Some(2)) { return true; }
    }
    for &c in &path.conditions {
        if mentions_call(arena, c, index, Some(2)) { return true; }
    }
    for s in &path.stores {
        if mentions_call(arena, s.address, index, Some(2)) || mentions_call(arena, s.value, index, Some(2)) {
            return true;
        }
    }
    for call in path.calls() {
        for &(_i, e) in &call.arguments {
            if mentions_call(arena, e, index, Some(2)) { return true; }
        }
        if let Some(p) = call.pointer {
            if mentions_call(arena, p, index, Some(2)) { return true; }
        }
        if let Some(v0) = call.v0 {
            if mentions_call(arena, v0, index, Some(2)) { return true; }
        }
    }
    for m in &path.marks {
        if let MarkKind::Loop(l) = &m.kind {
            for e in loop_expressions(l) {
                if mentions_call(arena, e, index, Some(2)) { return true; }
            }
        }
    }
    false
}

fn same_event(arena: &ExprArena, a: &Event, b: &Event) -> bool {
    match (a, b) {
        (Event::Store(x), Event::Store(y)) => {
            x.size == y.size && arena.eq_expr(x.address, y.address) && arena.eq_expr(x.value, y.value)
        }
        (Event::Cond(x), Event::Cond(y)) => arena.eq_expr(*x, *y),
        (Event::Barrier(x), Event::Barrier(y)) => x == y,
        (Event::Call(x), Event::Call(y)) => {
            x.index == y.index
                && x.target == y.target
                && x.sp == y.sp
                && x.arguments.len() == y.arguments.len()
                && x.arguments.iter().zip(&y.arguments).all(|((i1, e1), (i2, e2))| i1 == i2 && arena.eq_expr(*e1, *e2))
                && match (x.pointer, y.pointer) { (Some(p1), Some(p2)) => arena.eq_expr(p1, p2), (None, None) => true, _ => false }
                && match (x.v0, y.v0) { (Some(v1), Some(v2)) => arena.eq_expr(v1, v2), (None, None) => true, _ => false }
        }
        (Event::Loop(x), Event::Loop(y)) => x.id == y.id,
        _ => false,
    }
}

fn build_tree(arena: &mut ExprArena, group: &[(Vec<Event>, Stmt)]) -> DResult<Vec<Stmt>> {
    let mut statements = Vec::new();
    let mut pos = 0usize;
    loop {
        let mut all_none = true;
        for (evs, _) in group {
            if pos < evs.len() {
                all_none = false;
                break;
            }
        }
        if all_none {
            statements.push(group[0].1.clone());
            return Ok(statements);
        }
        let first = group[0].0.get(pos);
        if let Some(f) = first {
            if group[1..].iter().all(|(evs, _)| evs.get(pos).map(|h| same_event(arena, h, f)).unwrap_or(false)) {
                statements.push(match f {
                    Event::Store(s) => Stmt::Store(*s),
                    Event::Call(c) => Stmt::Call(c.clone()),
                    Event::Barrier(b) => Stmt::Barrier(*b),
                    Event::Loop(l) => Stmt::Loop(l.clone()),
                    Event::Cond(_) => {
                        // Shouldn't happen as a statement, but Python appends ("cond", ...) which never occurs
                        // unless all paths have identical condition; skip or break.
                        return Err(DeriveErr::unsupported("unexpected shared condition"));
                    }
                });
                pos += 1;
                continue;
            }
        }
        let mut sides: Vec<(ExprId, Vec<(Vec<Event>, Stmt)>)> = Vec::new();
        for (evs, res) in group {
            let Some(Event::Cond(cond)) = evs.get(pos) else {
                return Err(DeriveErr::unsupported("paths diverge without a condition"));
            };
            let rest = (evs[pos + 1..].to_vec(), res.clone());
            if let Some(side) = sides.iter_mut().find(|(sc, _)| arena.eq_expr(*sc, *cond)) {
                side.1.push(rest);
            } else {
                sides.push((*cond, vec![rest]));
            }
        }
        if sides.len() != 2 || !arena.negates(sides[0].0, sides[1].0) {
            return Err(DeriveErr::unsupported("paths part on conditions that are not complements"));
        }
        let (cond, taken) = (sides[0].0, &sides[0].1);
        let untaken = &sides[1].1;
        let then_branch = build_tree(arena, taken)?;
        let else_branch = build_tree(arena, untaken)?;
        statements.push(Stmt::If { cond, then_branch, else_branch });
        return Ok(statements);
    }
}

// -- aliasing, frame, overlay ------------------------------------------------

pub fn is_frame_address(arena: &mut ExprArena, expr: ExprId, layout: &Layout) -> bool {
    let folded = arena.simplify(expr);
    let ExprKind::Const(v) = *arena.kind(folded) else { return false };
    let top = layout.stack_top as u64;
    let low = top.wrapping_sub(MAX_FRAME_SIZE as u64);
    v >= low && v <= top + 0x10
}

pub fn split_address(arena: &mut ExprArena, address: ExprId) -> (Option<ExprId>, u32) {
    let folded = arena.address_of(address);
    match *arena.kind(folded) {
        ExprKind::Const(v) => (None, v as u32),
        ExprKind::Binary { op: BinOp::Add, left, right } => {
            if let ExprKind::Const(rv) = *arena.kind(right) {
                return (Some(left), rv as u32);
            }
            if let ExprKind::Const(lv) = *arena.kind(left) {
                return (Some(right), lv as u32);
            }
            (Some(folded), 0)
        }
        _ => (Some(folded), 0),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Relation {
    Same,
    Disjoint,
    Overlap,
    Unknown,
}

pub fn relation(
    arena: &mut ExprArena,
    first: ExprId,
    first_size: u8,
    second: ExprId,
    second_size: u8,
) -> Relation {
    let (base_a, offset_a) = split_address(arena, first);
    let (base_b, offset_b) = split_address(arena, second);
    if base_a.is_none() != base_b.is_none() {
        return Relation::Unknown;
    }
    if let (Some(ba), Some(bb)) = (base_a, base_b) {
        if !arena.eq_expr(ba, bb) {
            return Relation::Unknown;
        }
    }
    let distance = (offset_b.wrapping_sub(offset_a)) as u64;
    if distance == 0 && first_size == second_size {
        return Relation::Same;
    }
    let addr_space = 1u64 << 32;
    if distance >= first_size as u64 && (addr_space - distance) >= second_size as u64 {
        return Relation::Disjoint;
    }
    Relation::Overlap
}

fn forward(arena: &mut ExprArena, value: ExprId, size: u8, signed: bool) -> DResult<ExprId> {
    match size {
        8 => Ok(value),
        4 => {
            if signed {
                Ok(arena.sext32(value))
            } else {
                let m = arena.c(0xFFFF_FFFF);
                Ok(arena.bin(BinOp::And, value, m))
            }
        }
        1 | 2 => {
            if signed {
                let sh = arena.c((64 - 8 * size as u32) as u64);
                let l = arena.bin(BinOp::Dshl, value, sh);
                Ok(arena.bin(BinOp::Dsar, l, sh))
            } else {
                let m = arena.c((1u64 << (8 * size as u32)) - 1);
                Ok(arena.bin(BinOp::And, value, m))
            }
        }
        _ => Err(DeriveErr::unsupported(format!("cannot forward a {}-byte store", size))),
    }
}

#[derive(Clone)]
struct Overlay {
    // Ordered oldest to newest
    entries: Vec<(ExprId, u8, ExprId)>,
    epoch: u32,
    raised: Vec<Mark>,
}

impl Overlay {
    fn new(epoch: u32) -> Self {
        Overlay { entries: Vec::new(), epoch, raised: Vec::new() }
    }

    fn fork(&self) -> Self {
        Overlay { entries: self.entries.clone(), epoch: self.epoch, raised: Vec::new() }
    }

    fn record_store(&mut self, arena: &ExprArena, target: ExprId, size: u8, value: ExprId) {
        if let Some(pos) = self.entries.iter().position(|&(a, s, _)| s == size && arena.eq_expr(a, target)) {
            self.entries.remove(pos);
        }
        self.entries.push((target, size, value));
    }

    fn barrier(&mut self, store_count: usize, epochs: &mut u32) -> u32 {
        self.entries.clear();
        *epochs += 1;
        self.epoch = *epochs;
        self.raised.push(Mark { store_count, kind: MarkKind::Barrier(self.epoch) });
        self.epoch
    }

    fn drain(&mut self, marks: &mut Vec<Mark>) {
        if !self.raised.is_empty() {
            marks.extend(self.raised.drain(..));
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FrameVal {
    Expr(ExprId),
    UnknownHalf,
}

#[derive(Clone)]
struct Frame {
    entries: Vec<(u64, u8, FrameVal)>,
    escaped: bool,
    frozen: bool,
}

impl Frame {
    fn new() -> Self {
        Frame { entries: Vec::new(), escaped: false, frozen: false }
    }

    fn fork(&self) -> Self {
        self.clone()
    }

    fn write(&mut self, address: u64, size: u8, val: FrameVal) -> DResult<()> {
        if self.frozen {
            return Err(DeriveErr::unsupported("a loop writes the stack frame"));
        }
        if let Some(pos) = self.entries.iter().position(|&(a, s, _)| a == address && s == size) {
            self.entries.remove(pos);
        }
        self.entries.push((address, size, val));
        Ok(())
    }

    fn spill_quad(&mut self, address: u64, low: ExprId, high: Option<ExprId>) -> DResult<()> {
        self.write(address, 8, FrameVal::Expr(low))?;
        let hi = match high { Some(h) => FrameVal::Expr(h), None => FrameVal::UnknownHalf };
        self.write(address.wrapping_add(8), 8, hi)
    }

    fn symbolic(&self, address: u64, size: u8) -> bool {
        if !self.escaped {
            return true;
        }
        let end = address.wrapping_add(size as u64);
        self.entries.iter().any(|&(w, width, _)| {
            let wend = w.wrapping_add(width as u64);
            !(end <= w || wend <= address)
        })
    }

    fn get_exact(&self, address: u64, size: u8) -> Option<FrameVal> {
        self.entries.iter().rev().find(|&&(a, s, _)| a == address && s == size).map(|&(_, _, v)| v)
    }

    fn escape(
        &mut self,
        arena: &mut ExprArena,
        seeds: &HashSet<ExprId>,
        stores: &mut Vec<Store>,
        memory: &mut Overlay,
    ) -> DResult<()> {
        if self.escaped {
            return Ok(());
        }
        if self.frozen {
            return Err(DeriveErr::unsupported("a loop passes the address of a local"));
        }
        let mut remaining = Vec::new();
        let snapshot = self.entries.clone();
        for &(address, size, val) in &snapshot {
            match val {
                FrameVal::Expr(eid) if seeds.contains(&eid) => {
                    remaining.push((address, size, val));
                }
                FrameVal::UnknownHalf => {
                    if let Some(FrameVal::Expr(lo_id)) = self.get_exact(address.wrapping_sub(8), 8) {
                        if seeds.contains(&lo_id) {
                            remaining.push((address, size, val));
                            continue;
                        }
                    }
                    return Err(DeriveErr::unsupported("128-bit store to real memory"));
                }
                FrameVal::Expr(eid) => {
                    let addr_c = arena.c(address);
                    let list = as_stores(arena, addr_c, eid, size)?;
                    for st in list {
                        stores.push(st);
                        memory.record_store(arena, st.address, st.size, st.value);
                    }
                }
            }
        }
        self.entries = remaining;
        self.escaped = true;
        Ok(())
    }

    fn read(&self, arena: &mut ExprArena, address: u64, size: u8, signed: bool) -> DResult<ExprId> {
        let mut pieces: Vec<Option<(u64, u8, FrameVal)>> = Vec::with_capacity(size as usize);
        for offset in 0..(size as u64) {
            let byte = address.wrapping_add(offset);
            let mut hit = None;
            for &(written, width, val) in self.entries.iter().rev() {
                if written <= byte && byte < written.wrapping_add(width as u64) {
                    hit = Some((written, width, val));
                    break;
                }
            }
            pieces.push(hit);
        }
        if pieces.iter().all(|p| p.is_none()) {
            return Err(DeriveErr::unsupported("reads an unwritten stack slot"));
        }
        if pieces.iter().any(|p| p.is_none()) {
            return Err(DeriveErr::unsupported("reads a partly overwritten stack slot"));
        }
        if pieces.iter().any(|p| matches!(p, Some((_, _, FrameVal::UnknownHalf)))) {
            return Err(DeriveErr::unsupported("reads beyond the modelled 64 bits of a stack slot"));
        }
        let (written, width, FrameVal::Expr(mut value)) = pieces[0].unwrap() else { unreachable!() };
        if pieces.iter().all(|p| { let (w, wi, _) = p.unwrap(); w == written && wi == width }) {
            if size == width && size >= 8 {
                return Ok(value);
            }
            let delta = address.wrapping_sub(written);
            if delta != 0 {
                let sh = arena.c(8 * delta);
                let shifted = arena.bin(BinOp::Dshr, value, sh);
                value = arena.simplify(shifted);
            }
            return forward(arena, value, size, signed);
        }
        let mut result: Option<ExprId> = None;
        let mut offset = 0usize;
        while offset < size as usize {
            let (w, wi, FrameVal::Expr(v)) = pieces[offset].unwrap() else { unreachable!() };
            let mut run = 1usize;
            while offset + run < size as usize {
                let (w2, wi2, _) = pieces[offset + run].unwrap();
                if w2 == w && wi2 == wi { run += 1; } else { break; }
            }
            let mut part = v;
            let delta = address.wrapping_add(offset as u64).wrapping_sub(w);
            if delta != 0 {
                let sh = arena.c(8 * delta);
                part = arena.bin(BinOp::Dshr, part, sh);
            }
            if run < 8 {
                let m = arena.c((1u64 << (8 * run)) - 1);
                part = arena.bin(BinOp::And, part, m);
            }
            if offset != 0 {
                let sh = arena.c((8 * offset) as u64);
                part = arena.bin(BinOp::Dshl, part, sh);
            }
            result = Some(match result {
                None => part,
                Some(prev) => arena.bin(BinOp::Or, prev, part),
            });
            offset += run;
        }
        let simplified = arena.simplify(result.unwrap());
        forward(arena, simplified, size, signed)
    }
}

fn as_stores(arena: &mut ExprArena, address: ExprId, value: ExprId, size: u8) -> DResult<Vec<Store>> {
    if size <= 8 {
        return Ok(vec![Store { address, value, size }]);
    }
    if size == 16 {
        if let ExprKind::Load { address: laddr, size: 16, epoch, .. } = *arena.kind(value) {
            let eight = arena.c(8);
            let hi_dst = arena.bin(BinOp::Add, address, eight);
            let hi_dst = arena.address_of(hi_dst);
            let hi_src = arena.bin(BinOp::Add, laddr, eight);
            let hi_src = arena.address_of(hi_src);
            let lo_load = arena.load(laddr, 8, false, epoch);
            let hi_load = arena.load(hi_src, 8, false, epoch);
            return Ok(vec![
                Store { address, value: lo_load, size: 8 },
                Store { address: hi_dst, value: hi_load, size: 8 },
            ]);
        }
    }
    Err(DeriveErr::unsupported(format!("{}-bit store to real memory", 8 * size as u32)))
}

// -- register map helpers ----------------------------------------------------

type RegMap = HashMap<u16, ExprId>;

fn reg_get(arena: &mut ExprArena, regs: &RegMap, index: u16) -> DResult<ExprId> {
    if index == 0 {
        return Ok(arena.c(0));
    }
    if index == fpr(0) && !regs.contains_key(&index) {
        if let Some(&v) = regs.get(&CALL_FLOAT) {
            return Ok(v);
        }
    }
    if let Some(&v) = regs.get(&index) {
        return Ok(v);
    }
    if (UPPER_BASE..UPPER_BASE + 32).contains(&index) {
        return Err(DeriveErr::unsupported(format!(
            "reads the upper half of ${}, which it did not write",
            index - UPPER_BASE
        )));
    }
    Err(DeriveErr::unsupported(format!("reads uninitialised register ${}", index)))
}

fn upper_or_zero(arena: &mut ExprArena, regs: &RegMap, index: u16) -> DResult<ExprId> {
    if index == 0 {
        Ok(arena.c(0))
    } else {
        reg_get(arena, regs, upper(index))
    }
}

fn arg_register(index: u8) -> u16 {
    if index < FLOAT_ARG_BASE {
        INT_ARG_REGS[index as usize]
    } else {
        fpr(FLOAT_ARG_REGS[(index - FLOAT_ARG_BASE) as usize])
    }
}

// -- symbolic instruction semantics ------------------------------------------

fn load_size(m: Mnemonic) -> Option<(u8, bool)> {
    use Mnemonic::*;
    Some(match m {
        Lb => (1, true), Lbu => (1, false),
        Lh => (2, true), Lhu => (2, false),
        Lw => (4, true), Lwu => (4, false),
        Ld => (8, false), Lq => (16, false),
        _ => return None,
    })
}

fn store_size(m: Mnemonic) -> Option<u8> {
    use Mnemonic::*;
    Some(match m {
        Sb => 1, Sh => 2, Sw => 4, Sd => 8, Sq => 16,
        _ => return None,
    })
}

fn read_through(
    arena: &mut ExprArena,
    memory: &mut Overlay,
    target: ExprId,
    size: u8,
    signed: bool,
    store_count: usize,
    epochs: &mut u32,
) -> DResult<ExprId> {
    let entries_len = memory.entries.len();
    for i in (0..entries_len).rev() {
        let (addr, written_size, value) = memory.entries[i];
        match relation(arena, addr, written_size, target, size) {
            Relation::Disjoint => continue,
            Relation::Same => {
                if let Ok(fwd) = forward(arena, value, size, signed) {
                    return Ok(fwd);
                }
            }
            Relation::Overlap | Relation::Unknown => {}
        }
        let ep = memory.barrier(store_count, epochs);
        return Ok(arena.load(target, size, signed, ep));
    }
    Ok(arena.load(target, size, signed, memory.epoch))
}

fn apply_vu0(arena: &mut ExprArena, regs: &mut RegMap, ins: &Insn) -> DResult<()> {
    let word = ins.raw;
    let fd = ((word >> 6) & 0x1F) as u16;
    let fs = ((word >> 11) & 0x1F) as u16;
    let ft = ((word >> 16) & 0x1F) as u16;
    let dest = (word >> 21) & 0xF;
    let lane_active = |w: u16| (dest & [8, 4, 2, 1][w as usize]) != 0;

    let lane = |arena: &mut ExprArena, regs: &RegMap, index: u16, which: u16| -> DResult<ExprId> {
        if index == 0 {
            let v = if which == 3 { vu0::ONE } else { 0 };
            Ok(arena.c(v))
        } else {
            reg_get(arena, regs, vf_lane(index, which))
        }
    };

    match ins.mnem {
        Mnemonic::Qmtc2 => {
            let index = fs;
            if index != 0 {
                let low = if ins.rt != 0 { reg_get(arena, regs, ins.rt as u16)? } else { arena.c(0) };
                let high = if ins.rt != 0 { upper_or_zero(arena, regs, ins.rt as u16).ok() } else { Some(arena.c(0)) };
                let mask32 = arena.c(M32);
                let sh32 = arena.c(32);
                let specs = [(Some(low), false), (Some(low), true), (high, false), (high, true)];
                for (which, (half_opt, shift)) in specs.into_iter().enumerate() {
                    let key = vf_lane(index, which as u16);
                    let Some(half) = half_opt else {
                        regs.remove(&key);
                        continue;
                    };
                    let part = if shift { arena.bin(BinOp::Dshr, half, sh32) } else { half };
                    regs.insert(key, arena.bin(BinOp::And, part, mask32));
                }
            }
            return Ok(());
        }
        Mnemonic::Qmfc2 => {
            let index = fs;
            if ins.rt != 0 {
                let x = lane(arena, regs, index, 0)?;
                let y = lane(arena, regs, index, 1)?;
                let z = lane(arena, regs, index, 2)?;
                let w = lane(arena, regs, index, 3)?;
                let sh32 = arena.c(32);
                let ysh = arena.bin(BinOp::Dshl, y, sh32);
                let wsh = arena.bin(BinOp::Dshl, w, sh32);
                regs.insert(ins.rt as u16, arena.bin(BinOp::Or, x, ysh));
                regs.insert(upper(ins.rt as u16), arena.bin(BinOp::Or, z, wsh));
            }
            return Ok(());
        }
        Mnemonic::Cfc2 => {
            let index = fs as usize;
            if vu0::UNREADABLE.contains(&index) {
                return Err(DeriveErr::unsupported("cfc2 of an unmodelled VU0 flag register"));
            }
            if ins.rt != 0 {
                let val = if index != 0 {
                    let v = reg_get(arena, regs, VC_BASE + index as u16)?;
                    arena.sext32(v)
                } else {
                    arena.c(0)
                };
                regs.insert(ins.rt as u16, val);
            }
            return Ok(());
        }
        Mnemonic::Ctc2 => {
            let index = fs as usize;
            let val = if ins.rt != 0 { reg_get(arena, regs, ins.rt as u16)? } else { arena.c(0) };
            if index < 16 {
                if index != 0 {
                    let m = arena.c(0xFFFF);
                    regs.insert(VC_BASE + index as u16, arena.bin(BinOp::And, val, m));
                }
            } else if index == vu0::REG_R {
                let m = arena.c(0x7F_FFFF);
                let one = arena.c(vu0::ONE);
                let masked = arena.bin(BinOp::And, val, m);
                regs.insert(VC_BASE + index as u16, arena.bin(BinOp::Or, masked, one));
            } else {
                let m = arena.c(M32);
                regs.insert(VC_BASE + index as u16, arena.bin(BinOp::And, val, m));
            }
            return Ok(());
        }
        Mnemonic::Cop2Special => {}
        _ => return Err(DeriveErr::unsupported(format!("no symbolic rule for {}", ins.mnem.name()))),
    }

    let base = ins.cop2_base();
    if base != "vopmula" && base != "vopmsub" {
        if let Some((fmac_op, to_acc, operand)) = vu0::split_fmac(base) {
            let op_kind = match fmac_op {
                vu0::Fmac::Add => VuOpKind::Add,
                vu0::Fmac::Sub => VuOpKind::Sub,
                vu0::Fmac::Mul => VuOpKind::Mul,
                vu0::Fmac::Max => VuOpKind::Max,
                vu0::Fmac::Mini => VuOpKind::Mini,
                vu0::Fmac::Madd => VuOpKind::Madd,
                vu0::Fmac::Msub => VuOpKind::Msub,
            };
            let broadcast = match operand {
                "x" => Some(lane(arena, regs, ft, 0)?),
                "y" => Some(lane(arena, regs, ft, 1)?),
                "z" => Some(lane(arena, regs, ft, 2)?),
                "w" => Some(lane(arena, regs, ft, 3)?),
                "q" => Some(reg_get(arena, regs, VC_BASE + vu0::REG_Q as u16)?),
                "i" => Some(reg_get(arena, regs, VC_BASE + vu0::REG_I as u16)?),
                "" => None,
                _ => return Err(DeriveErr::unsupported(format!("VU0 {}", base))),
            };
            let mut out = [ExprId(0); 4];
            for which in 0..4u16 {
                if !lane_active(which) { continue; }
                let a = lane(arena, regs, fs, which)?;
                let b = match broadcast { Some(x) => x, None => lane(arena, regs, ft, which)? };
                out[which as usize] = if matches!(op_kind, VuOpKind::Madd | VuOpKind::Msub) {
                    let acc = reg_get(arena, regs, VACC_BASE + which)?;
                    arena.mk(ExprKind::VuOp { op: op_kind, left: acc, right: Some(a), third: Some(b), shift: 0 })
                } else {
                    arena.mk(ExprKind::VuOp { op: op_kind, left: a, right: Some(b), third: None, shift: 0 })
                };
            }
            if to_acc {
                for which in 0..4u16 {
                    if lane_active(which) { regs.insert(VACC_BASE + which, out[which as usize]); }
                }
            } else if fd != 0 {
                for which in 0..4u16 {
                    if lane_active(which) { regs.insert(vf_lane(fd, which), out[which as usize]); }
                }
            }
            return Ok(());
        }
    }

    if base == "vopmula" {
        let pairs = [(1u16, 2u16), (2, 0), (0, 1)];
        for which in 0..3u16 {
            if lane_active(which) {
                let (i, j) = pairs[which as usize];
                let a = lane(arena, regs, fs, i)?;
                let b = lane(arena, regs, ft, j)?;
                let v = arena.mk(ExprKind::VuOp { op: VuOpKind::Mul, left: a, right: Some(b), third: None, shift: 0 });
                regs.insert(VACC_BASE + which, v);
            }
        }
        return Ok(());
    }
    if base == "vopmsub" {
        let pairs = [(1u16, 2u16), (2, 0), (0, 1)];
        let mut out = [ExprId(0); 3];
        for which in 0..3u16 {
            if lane_active(which) {
                let (i, j) = pairs[which as usize];
                let acc = reg_get(arena, regs, VACC_BASE + which)?;
                let a = lane(arena, regs, fs, i)?;
                let b = lane(arena, regs, ft, j)?;
                out[which as usize] = arena.mk(ExprKind::VuOp { op: VuOpKind::Msub, left: acc, right: Some(a), third: Some(b), shift: 0 });
            }
        }
        if fd != 0 {
            for which in 0..3u16 {
                if lane_active(which) { regs.insert(vf_lane(fd, which), out[which as usize]); }
            }
        }
        return Ok(());
    }
    if base == "vmove" || base == "vmr32" {
        let rot = if base == "vmr32" { 1 } else { 0 };
        let mut vals = [ExprId(0); 4];
        for which in 0..4u16 {
            vals[which as usize] = lane(arena, regs, fs, (which + rot) % 4)?;
        }
        if ft != 0 {
            for which in 0..4u16 {
                if lane_active(which) { regs.insert(vf_lane(ft, which), vals[which as usize]); }
            }
        }
        return Ok(());
    }
    if base == "vabs" {
        let mut vals = [ExprId(0); 4];
        for which in 0..4u16 {
            let a = lane(arena, regs, fs, which)?;
            vals[which as usize] = arena.mk(ExprKind::VuOp { op: VuOpKind::Abs, left: a, right: None, third: None, shift: 0 });
        }
        if ft != 0 {
            for which in 0..4u16 {
                if lane_active(which) { regs.insert(vf_lane(ft, which), vals[which as usize]); }
            }
        }
        return Ok(());
    }
    if base.starts_with("vitof") || base.starts_with("vftoi") {
        let op = if base.starts_with("vitof") { VuOpKind::Itof } else { VuOpKind::Ftoi };
        let shift: u32 = base[5..].parse().unwrap_or(0);
        let mut vals = [ExprId(0); 4];
        for which in 0..4u16 {
            let a = lane(arena, regs, fs, which)?;
            vals[which as usize] = arena.mk(ExprKind::VuOp { op, left: a, right: None, third: None, shift });
        }
        if ft != 0 {
            for which in 0..4u16 {
                if lane_active(which) { regs.insert(vf_lane(ft, which), vals[which as usize]); }
            }
        }
        return Ok(());
    }
    if base == "vnop" || base == "vwaitq" {
        return Ok(());
    }
    let fsf = ((word >> 21) & 3) as u16;
    let ftf = ((word >> 23) & 3) as u16;
    if base == "vdiv" {
        let a = lane(arena, regs, fs, fsf)?;
        let b = lane(arena, regs, ft, ftf)?;
        let v = arena.mk(ExprKind::VuOp { op: VuOpKind::Div, left: a, right: Some(b), third: None, shift: 0 });
        regs.insert(VC_BASE + vu0::REG_Q as u16, v);
        return Ok(());
    }
    if base == "vsqrt" {
        let b = lane(arena, regs, ft, ftf)?;
        let v = arena.mk(ExprKind::VuOp { op: VuOpKind::Sqrt, left: b, right: None, third: None, shift: 0 });
        regs.insert(VC_BASE + vu0::REG_Q as u16, v);
        return Ok(());
    }
    if base == "vrsqrt" {
        let a = lane(arena, regs, fs, fsf)?;
        let b = lane(arena, regs, ft, ftf)?;
        let v = arena.mk(ExprKind::VuOp { op: VuOpKind::Rsqrt, left: a, right: Some(b), third: None, shift: 0 });
        regs.insert(VC_BASE + vu0::REG_Q as u16, v);
        return Ok(());
    }
    Err(DeriveErr::unsupported(format!("no symbolic rule for {}", base)))
}

fn apply_quad(arena: &mut ExprArena, regs: &mut RegMap, ins: &Insn) -> DResult<()> {
    use Mnemonic::*;
    let (rd, rs, rt) = (ins.rd as u16, ins.rs as u16, ins.rt as u16);
    if rd == 0 {
        return Ok(());
    }
    let (low, high) = match ins.mnem {
        Pcpyld => (reg_get(arena, regs, rt)?, Some(reg_get(arena, regs, rs)?)),
        Pcpyud => (upper_or_zero(arena, regs, rs)?, Some(upper_or_zero(arena, regs, rt)?)),
        Por | Pand | Pxor | Pnor => {
            let op = match ins.mnem { Por | Pnor => BinOp::Or, Pand => BinOp::And, _ => BinOp::Xor };
            let ls = reg_get(arena, regs, rs)?;
            let lt = reg_get(arena, regs, rt)?;
            let mut lo = arena.bin(op, ls, lt);
            let mut hi = match (upper_or_zero(arena, regs, rs), upper_or_zero(arena, regs, rt)) {
                (Ok(hs), Ok(ht)) => Some(arena.bin(op, hs, ht)),
                _ => None,
            };
            if ins.mnem == Pnor {
                lo = arena.bit_not(lo);
                hi = hi.map(|h| arena.bit_not(h));
            }
            (lo, hi)
        }
        _ => unreachable!(),
    };
    regs.insert(rd, low);
    if let Some(h) = high {
        regs.insert(upper(rd), h);
    } else {
        regs.remove(&upper(rd));
    }
    Ok(())
}

fn apply_insn(arena: &mut ExprArena, regs: &mut RegMap, ins: &Insn, epoch: u32) -> DResult<()> {
    use Mnemonic::*;
    let (rs, rt, rd) = (ins.rs as u16, ins.rt as u16, ins.rd as u16);

    if ins.mnem == Lq {
        let base_r = reg_get(arena, regs, rs)?;
        let imm_c = arena.c(ins.imm as i64 as u64);
        let sum = arena.bin(BinOp::Add, base_r, imm_c);
        let align = arena.c(!0xFu64);
        let masked = arena.bin(BinOp::And, sum, align);
        let address = arena.address_of(masked);
        if rt != 0 {
            let lo = arena.load(address, 8, false, epoch);
            let eight = arena.c(8);
            let hi_sum = arena.bin(BinOp::Add, address, eight);
            let hi_addr = arena.address_of(hi_sum);
            let hi = arena.load(hi_addr, 8, false, epoch);
            regs.insert(rt, lo);
            regs.insert(upper(rt), hi);
        }
        return Ok(());
    }
    if matches!(ins.mnem, Pcpyld | Pcpyud | Por | Pand | Pxor | Pnor) {
        return apply_quad(arena, regs, ins);
    }
    if ins.raw >> 26 == 0x12 {
        return apply_vu0(arena, regs, ins);
    }
    if let Some((size, signed)) = load_size(ins.mnem) {
        let base_r = reg_get(arena, regs, rs)?;
        let imm_c = arena.c(ins.imm as i64 as u64);
        let sum = arena.bin(BinOp::Add, base_r, imm_c);
        let address = arena.address_of(sum);
        let ld = arena.load(address, size, signed, epoch);
        regs.insert(rt, ld);
        return Ok(());
    }

    match ins.mnem {
        Lui => {
            let v = sx32(((ins.imm as u64) & 0xFFFF) << 16);
            let c = arena.c(v);
            regs.insert(rt, c);
        }
        Addiu | Addi => {
            let a = reg_get(arena, regs, rs)?;
            let b = arena.c(ins.imm as i64 as u64);
            let sum = arena.bin(BinOp::Add, a, b);
            let r = arena.sext32(sum);
            regs.insert(rt, r);
        }
        Daddiu | Daddi => {
            let a = reg_get(arena, regs, rs)?;
            let b = arena.c(ins.imm as i64 as u64);
            let r = arena.bin(BinOp::Add, a, b);
            regs.insert(rt, r);
        }
        Andi | Ori | Xori => {
            let op = match ins.mnem { Andi => BinOp::And, Ori => BinOp::Or, _ => BinOp::Xor };
            let a = reg_get(arena, regs, rs)?;
            let b = arena.c((ins.imm as u64) & 0xFFFF);
            let r = arena.bin(op, a, b);
            regs.insert(rt, r);
        }
        Sltiu | Slti => {
            let op = if ins.mnem == Sltiu { CmpOp::Ltu } else { CmpOp::Lt };
            let a = reg_get(arena, regs, rs)?;
            let b = arena.c(ins.imm as i64 as u64);
            let r = arena.cmp(op, a, b);
            regs.insert(rt, r);
        }
        Addu | Add | Subu | Sub => {
            let op = if matches!(ins.mnem, Addu | Add) { BinOp::Add } else { BinOp::Sub };
            let a = reg_get(arena, regs, rs)?;
            let b = reg_get(arena, regs, rt)?;
            let x = arena.bin(op, a, b);
            let r = arena.sext32(x);
            regs.insert(rd, r);
        }
        Daddu | Dadd | Dsubu | Dsub | And | Or | Xor => {
            let op = match ins.mnem {
                Daddu | Dadd => BinOp::Add, Dsubu | Dsub => BinOp::Sub,
                And => BinOp::And, Or => BinOp::Or, _ => BinOp::Xor,
            };
            let a = reg_get(arena, regs, rs)?;
            let b = reg_get(arena, regs, rt)?;
            let r = arena.bin(op, a, b);
            regs.insert(rd, r);
        }
        Sltu | Slt => {
            let op = if ins.mnem == Sltu { CmpOp::Ltu } else { CmpOp::Lt };
            let a = reg_get(arena, regs, rs)?;
            let b = reg_get(arena, regs, rt)?;
            let r = arena.cmp(op, a, b);
            regs.insert(rd, r);
        }
        Sll | Srl | Sra => {
            let a = reg_get(arena, regs, rt)?;
            let b = arena.c(ins.imm as u64);
            let r = match ins.mnem {
                Sll => { let x = arena.bin(BinOp::Shl, a, b); arena.sext32(x) }
                Srl => { let x = arena.bin(BinOp::Shr, a, b); arena.sext32(x) }
                _ => arena.bin(BinOp::Sar, a, b),
            };
            regs.insert(rd, r);
        }
        Dsll | Dsrl | Dsra | Dsll32 | Dsrl32 | Dsra32 => {
            let a = reg_get(arena, regs, rt)?;
            let extra = if matches!(ins.mnem, Dsll32 | Dsrl32 | Dsra32) { 32 } else { 0 };
            let b = arena.c((ins.imm + extra) as u64);
            let op = match ins.mnem {
                Dsll | Dsll32 => BinOp::Dshl,
                Dsrl | Dsrl32 => BinOp::Dshr,
                _ => BinOp::Dsar,
            };
            let r = arena.bin(op, a, b);
            regs.insert(rd, r);
        }
        Sllv | Srlv | Srav => {
            let a = reg_get(arena, regs, rt)?;
            let b = reg_get(arena, regs, rs)?;
            let r = match ins.mnem {
                Sllv => { let x = arena.bin(BinOp::Shl, a, b); arena.sext32(x) }
                Srlv => { let x = arena.bin(BinOp::Shr, a, b); arena.sext32(x) }
                _ => arena.bin(BinOp::Sar, a, b),
            };
            regs.insert(rd, r);
        }
        Dsllv | Dsrlv | Dsrav => {
            let a = reg_get(arena, regs, rt)?;
            let b = reg_get(arena, regs, rs)?;
            let op = match ins.mnem { Dsllv => BinOp::Dshl, Dsrlv => BinOp::Dshr, _ => BinOp::Dsar };
            let r = arena.bin(op, a, b);
            regs.insert(rd, r);
        }
        Nor => {
            let a = reg_get(arena, regs, rs)?;
            let b = reg_get(arena, regs, rt)?;
            let x = arena.bin(BinOp::Or, a, b);
            let r = arena.bit_not(x);
            regs.insert(rd, r);
        }
        Movz | Movn => {
            let Some(&prev) = regs.get(&rd) else {
                return Err(DeriveErr::unsupported("conditional move over an uninitialised destination"));
            };
            let op = if ins.mnem == Movz { PredOp::Eq } else { PredOp::Ne };
            let t = reg_get(arena, regs, rt)?;
            let s = reg_get(arena, regs, rs)?;
            let z = arena.c(0);
            let cond = arena.pred(op, t, z);
            let r = arena.select(cond, s, prev);
            regs.insert(rd, r);
        }
        Mult => {
            let a = reg_get(arena, regs, rs)?;
            let b = reg_get(arena, regs, rt)?;
            let sa = arena.sext32(a);
            let sb = arena.sext32(b);
            let prod = arena.bin(BinOp::Mul, sa, sb);
            let lo = arena.sext32(prod);
            let c32 = arena.c(32);
            let hi_sh = arena.bin(BinOp::Dsar, prod, c32);
            let hi = arena.sext32(hi_sh);
            regs.insert(REG_LO, lo);
            regs.insert(REG_HI, hi);
            if rd != 0 { regs.insert(rd, lo); }
        }
        Multu => {
            let a = reg_get(arena, regs, rs)?;
            let b = reg_get(arena, regs, rt)?;
            let m32 = arena.c(M32);
            let ua = arena.bin(BinOp::And, a, m32);
            let ub = arena.bin(BinOp::And, b, m32);
            let prod = arena.bin(BinOp::Mul, ua, ub);
            let lo = arena.sext32(prod);
            let c32 = arena.c(32);
            let hi_sh = arena.bin(BinOp::Dshr, prod, c32);
            let hi = arena.sext32(hi_sh);
            regs.insert(REG_LO, lo);
            regs.insert(REG_HI, hi);
            if rd != 0 { regs.insert(rd, lo); }
        }
        Div | Divu => {
            let a = reg_get(arena, regs, rs)?;
            let b = reg_get(arena, regs, rt)?;
            let (qop, rop) = if ins.mnem == Divu { (IntDivOp::QuotU, IntDivOp::RemU) } else { (IntDivOp::Quot, IntDivOp::Rem) };
            let q = arena.mk(ExprKind::IntDiv { op: qop, left: a, right: b });
            let r = arena.mk(ExprKind::IntDiv { op: rop, left: a, right: b });
            regs.insert(REG_LO, q);
            regs.insert(REG_HI, r);
        }
        AddS | SubS | MulS | DivS | MaxS | MinS => {
            let op = match ins.mnem {
                AddS => FloatBinOp::Add, SubS => FloatBinOp::Sub, MulS => FloatBinOp::Mul,
                DivS => FloatBinOp::Div, MaxS => FloatBinOp::Max, _ => FloatBinOp::Min,
            };
            let a = reg_get(arena, regs, fpr(ins.fs() as u16))?;
            let b = reg_get(arena, regs, fpr(ins.ft() as u16))?;
            let v = arena.mk(ExprKind::FloatOp { op, left: a, right: Some(b), third: None });
            regs.insert(fpr(ins.fd() as u16), v);
        }
        AddaS | SubaS | MulaS | MaddaS | MsubaS | MaddS | MsubS => {
            let (op, to_acc) = match ins.mnem {
                AddaS => (FloatBinOp::Add, true), SubaS => (FloatBinOp::Sub, true),
                MulaS => (FloatBinOp::Mul, true), MaddaS => (FloatBinOp::Madd, true),
                MsubaS => (FloatBinOp::Msub, true), MaddS => (FloatBinOp::Madd, false),
                _ => (FloatBinOp::Msub, false),
            };
            let a = reg_get(arena, regs, fpr(ins.fs() as u16))?;
            let b = reg_get(arena, regs, fpr(ins.ft() as u16))?;
            let v = if matches!(op, FloatBinOp::Madd | FloatBinOp::Msub) {
                let acc = reg_get(arena, regs, FP_ACC)?;
                arena.mk(ExprKind::FloatOp { op, left: acc, right: Some(a), third: Some(b) })
            } else {
                arena.mk(ExprKind::FloatOp { op, left: a, right: Some(b), third: None })
            };
            let dst = if to_acc { FP_ACC } else { fpr(ins.fd() as u16) };
            regs.insert(dst, v);
        }
        MovS | NegS | AbsS | SqrtS => {
            let op = match ins.mnem {
                MovS => FloatBinOp::Mov, NegS => FloatBinOp::Neg,
                AbsS => FloatBinOp::Abs, _ => FloatBinOp::Sqrt,
            };
            let src_reg = if ins.mnem == SqrtS { ins.ft() } else { ins.fs() };
            let a = reg_get(arena, regs, fpr(src_reg as u16))?;
            let v = arena.mk(ExprKind::FloatOp { op, left: a, right: None, third: None });
            regs.insert(fpr(ins.fd() as u16), v);
        }
        CvtSW => {
            let a = reg_get(arena, regs, fpr(ins.fs() as u16))?;
            let v = arena.mk(ExprKind::IntToFloat(a));
            regs.insert(fpr(ins.fd() as u16), v);
        }
        CvtWS => {
            let a = reg_get(arena, regs, fpr(ins.fs() as u16))?;
            let v = arena.mk(ExprKind::FloatToInt(a));
            regs.insert(fpr(ins.fd() as u16), v);
        }
        CEqS | CLtS | CLeS | CFS => {
            let op = match ins.mnem {
                CEqS => FloatPredOp::Eq, CLtS => FloatPredOp::Lt,
                CLeS => FloatPredOp::Le, _ => FloatPredOp::False,
            };
            let a = reg_get(arena, regs, fpr(ins.fs() as u16))?;
            let b = reg_get(arena, regs, fpr(ins.ft() as u16))?;
            let v = arena.mk(ExprKind::FloatPredicate { op, left: a, right: b });
            regs.insert(FP_COND, v);
        }
        Mtc1 => {
            let v = reg_get(arena, regs, rt)?;
            regs.insert(fpr(rd), v);
        }
        Mfc1 => {
            let v = reg_get(arena, regs, fpr(rd))?;
            let r = arena.sext32(v);
            regs.insert(rt, r);
        }
        Mfhi => { let v = reg_get(arena, regs, REG_HI)?; regs.insert(rd, v); }
        Mflo => { let v = reg_get(arena, regs, REG_LO)?; regs.insert(rd, v); }
        Mthi => { let v = reg_get(arena, regs, rs)?; regs.insert(REG_HI, v); }
        Mtlo => { let v = reg_get(arena, regs, rs)?; regs.insert(REG_LO, v); }
        _ => return Err(DeriveErr::unsupported(format!("no symbolic rule for {}", ins.mnem.name()))),
    }
    Ok(())
}

fn step_insn(
    arena: &mut ExprArena,
    regs: &mut RegMap,
    stores: &mut Vec<Store>,
    frame: &mut Frame,
    memory: &mut Overlay,
    ins: &Insn,
    layout: &Layout,
    seeds: &HashSet<ExprId>,
    epochs: &mut u32,
) -> DResult<()> {
    use Mnemonic::*;
    let epoch = memory.epoch;
    if matches!(ins.mnem, Nop | Sync) {
        return Ok(());
    }

    if ins.mnem == Swc1 {
        let base_r = reg_get(arena, regs, ins.rs as u16)?;
        let imm_c = arena.c(ins.imm as i64 as u64);
        let sum = arena.bin(BinOp::Add, base_r, imm_c);
        let target = arena.address_of(sum);
        let value = reg_get(arena, regs, fpr(ins.rt as u16))?;
        if is_frame_address(arena, target, layout) {
            let target_s = arena.simplify(target);
            let slot = match *arena.kind(target_s) { ExprKind::Const(v) => v, _ => unreachable!() };
            if frame.symbolic(slot, 4) {
                frame.write(slot, 4, FrameVal::Expr(value))?;
                return Ok(());
            }
        }
        stores.push(Store { address: target, value, size: 4 });
        memory.record_store(arena, target, 4, value);
        return Ok(());
    }

    if matches!(ins.mnem, Lqc2 | Sqc2) {
        let base_r = reg_get(arena, regs, ins.rs as u16)?;
        let imm_c = arena.c(ins.imm as i64 as u64);
        let sum = arena.bin(BinOp::Add, base_r, imm_c);
        let align = arena.c(!0xFu64);
        let masked = arena.bin(BinOp::And, sum, align);
        let base_addr = arena.address_of(masked);
        for which in 0..4u16 {
            let off_c = arena.c(4 * which as u64);
            let t_sum = arena.bin(BinOp::Add, base_addr, off_c);
            let target = arena.address_of(t_sum);
            if is_frame_address(arena, target, layout) {
                let target_s = arena.simplify(target);
            let slot = match *arena.kind(target_s) { ExprKind::Const(v) => v, _ => unreachable!() };
                if !frame.symbolic(slot, 4) {
                    return Err(DeriveErr::unsupported("VU0 register spilled to the stack frame"));
                }
                if ins.mnem == Lqc2 {
                    if ins.rt != 0 {
                        let v = frame.read(arena, slot, 4, false)?;
                        regs.insert(vf_lane(ins.rt as u16, which), v);
                    }
                } else {
                    let value = if ins.rt == 0 {
                        arena.c(if which == 3 { 0x3F80_0000 } else { 0 })
                    } else {
                        reg_get(arena, regs, vf_lane(ins.rt as u16, which))?
                    };
                    frame.write(slot, 4, FrameVal::Expr(value))?;
                }
                continue;
            }
            if ins.mnem == Lqc2 {
                if ins.rt != 0 {
                    let v = read_through(arena, memory, target, 4, false, stores.len(), epochs)?;
                    regs.insert(vf_lane(ins.rt as u16, which), v);
                }
            } else {
                let value = if ins.rt == 0 {
                    arena.c(if which == 3 { 0x3F80_0000 } else { 0 })
                } else {
                    reg_get(arena, regs, vf_lane(ins.rt as u16, which))?
                };
                stores.push(Store { address: target, value, size: 4 });
                memory.record_store(arena, target, 4, value);
            }
        }
        return Ok(());
    }

    if ins.mnem == Lwc1 {
        let base_r = reg_get(arena, regs, ins.rs as u16)?;
        let imm_c = arena.c(ins.imm as i64 as u64);
        let sum = arena.bin(BinOp::Add, base_r, imm_c);
        let target = arena.address_of(sum);
        if is_frame_address(arena, target, layout) {
            let target_s = arena.simplify(target);
            let slot = match *arena.kind(target_s) { ExprKind::Const(v) => v, _ => unreachable!() };
            if frame.symbolic(slot, 4) {
                let v = frame.read(arena, slot, 4, false)?;
                regs.insert(fpr(ins.rt as u16), v);
                return Ok(());
            }
        }
        let v = read_through(arena, memory, target, 4, false, stores.len(), epochs)?;
        regs.insert(fpr(ins.rt as u16), v);
        return Ok(());
    }

    if let Some(size) = store_size(ins.mnem) {
        let base_r = reg_get(arena, regs, ins.rs as u16)?;
        let imm_c = arena.c(ins.imm as i64 as u64);
        let sum = arena.bin(BinOp::Add, base_r, imm_c);
        let target = arena.address_of(sum);
        let target_is_frame = is_frame_address(arena, target, layout);
        if target_is_frame {
            let target_s = arena.simplify(target);
            let slot = match *arena.kind(target_s) { ExprKind::Const(v) => v, _ => unreachable!() };
            if frame.symbolic(slot, size) {
                let value = reg_get(arena, regs, ins.rt as u16)?;
                if size == 16 {
                    let high = if ins.rt == 0 { Some(arena.c(0)) } else { regs.get(&upper(ins.rt as u16)).copied() };
                    frame.spill_quad(slot, value, high)?;
                } else {
                    frame.write(slot, size, FrameVal::Expr(value))?;
                }
                return Ok(());
            }
        }
        let value = reg_get(arena, regs, ins.rt as u16)?;
        if size <= 8 && is_frame_address(arena, value, layout) {
            frame.escape(arena, seeds, stores, memory)?;
        }
        let is_seed_spill = target_is_frame && seeds.contains(&value);
        if size == 16 && (ins.rt == 0 || regs.contains_key(&upper(ins.rt as u16))) && !is_seed_spill {
            let align = arena.c(!0xFu64);
            let masked = arena.bin(BinOp::And, target, align);
            let aligned = arena.address_of(masked);
            let high = if ins.rt == 0 { arena.c(0) } else { regs[&upper(ins.rt as u16)] };
            let eight = arena.c(8);
            let hi_sum = arena.bin(BinOp::Add, aligned, eight);
            let hi_addr = arena.address_of(hi_sum);
            for (addr, half) in [(aligned, value), (hi_addr, high)] {
                stores.push(Store { address: addr, value: half, size: 8 });
                memory.record_store(arena, addr, 8, half);
            }
            return Ok(());
        }
        if size == 16 {
            if is_seed_spill {
                let target_s = arena.simplify(target);
            let slot = match *arena.kind(target_s) { ExprKind::Const(v) => v, _ => unreachable!() };
                let high = regs.get(&upper(ins.rt as u16)).copied();
                frame.spill_quad(slot, value, high)?;
                return Ok(());
            }
            for st in as_stores(arena, target, value, size)? {
                stores.push(st);
                memory.record_store(arena, st.address, st.size, st.value);
            }
            return Ok(());
        }
        stores.push(Store { address: target, value, size });
        memory.record_store(arena, target, size, value);
        return Ok(());
    }

    if let Some((size, signed_load)) = load_size(ins.mnem) {
        let base_r = reg_get(arena, regs, ins.rs as u16)?;
        let imm_c = arena.c(ins.imm as i64 as u64);
        let sum = arena.bin(BinOp::Add, base_r, imm_c);
        let target = arena.address_of(sum);
        if is_frame_address(arena, target, layout) {
            let target_s = arena.simplify(target);
            let slot = match *arena.kind(target_s) { ExprKind::Const(v) => v, _ => unreachable!() };
            if frame.symbolic(slot, size) {
                if ins.mnem == Lq {
                    let lo = frame.read(arena, slot, 8, false)?;
                    regs.insert(ins.rt as u16, lo);
                    match frame.read(arena, slot.wrapping_add(8), 8, false) {
                        Ok(hi) => { regs.insert(upper(ins.rt as u16), hi); }
                        Err(_) => { regs.remove(&upper(ins.rt as u16)); }
                    }
                    return Ok(());
                }
                let v = frame.read(arena, slot, size, signed_load)?;
                regs.insert(ins.rt as u16, v);
                return Ok(());
            }
        }
        if ins.mnem == Lq && !memory.entries.is_empty() {
            let align = arena.c(!0xFu64);
            let masked = arena.bin(BinOp::And, target, align);
            let aligned = arena.address_of(masked);
            if ins.rt != 0 {
                let lo = read_through(arena, memory, aligned, 8, false, stores.len(), epochs)?;
                let eight = arena.c(8);
                let hi_sum = arena.bin(BinOp::Add, aligned, eight);
                let hi_addr = arena.address_of(hi_sum);
                let hi = read_through(arena, memory, hi_addr, 8, false, stores.len(), epochs)?;
                regs.insert(ins.rt as u16, lo);
                regs.insert(upper(ins.rt as u16), hi);
            }
            return Ok(());
        }
        if !memory.entries.is_empty() {
            let v = read_through(arena, memory, target, size, signed_load, stores.len(), epochs)?;
            regs.insert(ins.rt as u16, v);
            return Ok(());
        }
    }

    if ins.is_branch() || ins.is_jump() || ins.is_call() {
        return Err(DeriveErr::unsupported("branch in a delay slot"));
    }
    apply_insn(arena, regs, ins, epoch)
}

// -- unaligned fusion, loop info, join points --------------------------------

fn unaligned_half(m: Mnemonic) -> Option<(Mnemonic, u32, i32, bool, bool)> {
    // (other, whole_opcode, span, is_load, is_left)
    use Mnemonic::*;
    Some(match m {
        Ldl => (Ldr, 0x37, 7, true, true),
        Ldr => (Ldl, 0x37, 7, true, false),
        Lwl => (Lwr, 0x23, 3, true, true),
        Lwr => (Lwl, 0x23, 3, true, false),
        Sdl => (Sdr, 0x3F, 7, false, true),
        Sdr => (Sdl, 0x3F, 7, false, false),
        Swl => (Swr, 0x2B, 3, false, true),
        Swr => (Swl, 0x2B, 3, false, false),
        _ => return None,
    })
}

fn unaligned_pair(first: &Insn, second: &Insn) -> Option<u32> {
    let (other, opcode, span, is_load, is_left) = unaligned_half(first.mnem)?;
    if second.mnem != other || second.rt != first.rt || second.rs != first.rs {
        return None;
    }
    if is_load && (first.rt == first.rs || first.rt == 0) {
        return None;
    }
    let (high, low) = if is_left { (first, second) } else { (second, first) };
    if high.imm - low.imm != span {
        return None;
    }
    Some((opcode << 26) | ((low.rs as u32) << 21) | ((low.rt as u32) << 16) | ((low.imm as u32) & 0xFFFF))
}

fn fuse_unaligned(image: &[u8], base: u32, start: u32, end: u32) -> HashMap<u32, u32> {
    if start < base || (end - base) as usize > image.len() {
        return HashMap::new();
    }
    let mut code: Vec<(u32, Insn)> = Vec::with_capacity(((end - start) / 4) as usize);
    let mut addr = start;
    while addr < end {
        let w = read_word(image, base, addr).unwrap_or(0);
        code.push((addr, decode(w, addr)));
        addr += 4;
    }
    let by_idx = |a: u32| -> Option<&Insn> {
        if a >= start && a < end && ((a - start) & 3) == 0 {
            Some(&code[((a - start) >> 2) as usize].1)
        } else {
            None
        }
    };
    let mut targets: HashSet<u32> = HashSet::new();
    for &(a, ref ins) in &code {
        if (ins.is_branch() || ins.is_jump()) && ins.target >= 0 {
            targets.insert(ins.target as u32);
        }
        if ins.mnem == Mnemonic::Jr && !ins.is_return() {
            if let Some(ts) = analysis::jump_table(image, base, a, ins.rs) {
                targets.extend(ts);
            }
        }
    }
    let mut fused = HashMap::new();
    for &(a, ref ins) in &code {
        if unaligned_half(ins.mnem).is_none() || fused.contains_key(&a) {
            continue;
        }
        if let Some(before) = a.checked_sub(4).and_then(by_idx) {
            if before.has_delay_slot() {
                continue;
            }
        }
        let Some(nxt) = by_idx(a + 4) else { continue };
        if let Some(whole) = unaligned_pair(ins, nxt) {
            if !targets.contains(&(a + 4)) {
                fused.insert(a, whole);
                fused.insert(a + 4, 0);
                continue;
            }
        }
        let Some(slot) = by_idx(a + 8) else { continue };
        let is_store = matches!(ins.mnem, Mnemonic::Sdl | Mnemonic::Sdr | Mnemonic::Swl | Mnemonic::Swr);
        if !nxt.has_delay_slot() || nxt.is_likely() || !is_store
            || targets.contains(&(a + 4)) || targets.contains(&(a + 8))
        {
            continue;
        }
        if let Some(whole) = unaligned_pair(ins, slot) {
            fused.insert(a, whole);
            fused.insert(a + 8, 0);
        }
    }
    fused
}

pub fn has_loop(image: &[u8], base: u32, start: u32, end: u32) -> bool {
    let mut addr = start;
    while addr < end {
        let ins = decode(read_word(image, base, addr).unwrap_or(0), addr);
        if (ins.is_branch() || (ins.is_jump() && !ins.is_call()))
            && ins.target >= start as i64
            && ins.target <= addr as i64
        {
            return true;
        }
        addr += 4;
    }
    false
}

pub fn direct_callees(image: &[u8], base: u32, start: u32, end: u32) -> HashSet<u32> {
    let mut found = HashSet::new();
    let mut addr = start;
    while addr < end {
        let ins = decode(read_word(image, base, addr).unwrap_or(0), addr);
        if ins.target >= 0 && (ins.is_call() || ins.is_jump()) {
            let t = ins.target as u32;
            if !(start <= t && t < end) {
                found.insert(t);
            }
        }
        addr += 4;
    }
    found
}

struct LoopInfoEntry {
    body: HashSet<u32>,
    carried: Vec<u16>,
    moves_sp: bool,
}

fn loop_info(image: &[u8], base: u32, start: u32, end: u32) -> DResult<HashMap<u32, LoopInfoEntry>> {
    let mut last: HashMap<u32, u32> = HashMap::new();
    let mut addr = start;
    while addr < end {
        let ins = decode(read_word(image, base, addr).unwrap_or(0), addr);
        if (ins.is_branch() || (ins.is_jump() && !ins.is_call()))
            && ins.target >= start as i64
            && ins.target <= addr as i64
        {
            let head = ins.target as u32;
            let entry = last.entry(head).or_insert(0);
            if addr > *entry { *entry = addr; }
        }
        addr += 4;
    }
    let mut info = HashMap::new();
    let mut vu_buf = Vec::new();
    for (head, back) in last {
        let limit = end.min(back + 8);
        let mut body = HashSet::new();
        let mut carried: BTreeSet<u16> = BTreeSet::new();
        let mut moves_sp = false;
        let mut has_call = false;
        let mut uses_vu = false;
        let mut a = head;
        while a < limit {
            body.insert(a);
            let ins = decode(read_word(image, base, a).unwrap_or(0), a);
            if let Some(w) = written_register(&ins) {
                if w != 0 {
                    carried.insert(w as u16);
                    if w == 29 { moves_sp = true; }
                }
            }
            let (_fr, fw) = float_operands_mask(&ins);
            for r in 0..32u16 {
                if (fw >> r) & 1 != 0 { carried.insert(fpr(r)); }
            }
            if matches!(ins.raw >> 26, 0x12 | 0x36 | 0x3E) {
                uses_vu = true;
            }
            vu_buf.clear();
            vu_written(&ins, &mut vu_buf);
            for &v in &vu_buf { carried.insert(v); }
            match ins.mnem {
                Mnemonic::Lq => if ins.rt != 0 { carried.insert(upper(ins.rt as u16)); },
                Mnemonic::Pcpyld | Mnemonic::Pcpyud | Mnemonic::Por | Mnemonic::Pand | Mnemonic::Pxor | Mnemonic::Pnor => {
                    if ins.rd != 0 { carried.insert(upper(ins.rd as u16)); }
                }
                _ => {}
            }
            if matches!(
                ins.mnem,
                Mnemonic::Mult | Mnemonic::Multu | Mnemonic::Mult1 | Mnemonic::Multu1
                    | Mnemonic::Div | Mnemonic::Divu | Mnemonic::Div1 | Mnemonic::Divu1
                    | Mnemonic::Madd | Mnemonic::Maddu | Mnemonic::Madd1 | Mnemonic::Maddu1
                    | Mnemonic::MaddS | Mnemonic::MaddaS
                    | Mnemonic::Mthi | Mnemonic::Mtlo | Mnemonic::Mthi1 | Mnemonic::Mtlo1
            ) {
                carried.insert(REG_HI);
                carried.insert(REG_LO);
            }
            if matches!(ins.mnem, Mnemonic::CFS | Mnemonic::CEqS | Mnemonic::CLtS | Mnemonic::CLeS) {
                carried.insert(FP_COND);
            }
            if ins.is_call() { has_call = true; }
            a += 4;
        }
        if has_call && uses_vu {
            return Err(DeriveErr::unsupported("a loop calls and uses VU0"));
        }
        if has_call {
            for &r in &CALLER_SAVED {
                carried.insert(r);
                carried.insert(upper(r));
            }
            for i in 0..20u16 { carried.insert(fpr(i)); }
            carried.insert(REG_HI);
            carried.insert(REG_LO);
            carried.insert(FP_COND);
            carried.insert(31);
        }
        carried.remove(&0);
        info.insert(head, LoopInfoEntry { body, carried: carried.into_iter().collect(), moves_sp });
    }
    Ok(info)
}

fn join_points(image: &[u8], base: u32, start: u32, end: u32) -> HashMap<u32, u32> {
    const EXIT: i64 = -1;
    let mut successors: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut slots: HashSet<u32> = HashSet::new();
    let mut branches: Vec<(u32, i64)> = Vec::new();
    let mut addr = start;
    while addr < end {
        if slots.contains(&addr) {
            addr += 4;
            continue;
        }
        let ins = decode(read_word(image, base, addr).unwrap_or(0), addr);
        if !ins.has_delay_slot() || addr + 4 >= end {
            successors.insert(addr as i64, vec![if addr + 4 < end { (addr + 4) as i64 } else { EXIT }]);
            addr += 4;
            continue;
        }
        let slot = addr + 4;
        let after = (addr + 8) as i64;
        let target = ins.target;
        slots.insert(slot);
        let inside = target >= start as i64 && target < end as i64;
        if ins.is_call() {
            successors.insert(addr as i64, vec![slot as i64]);
            successors.insert(slot as i64, vec![after]);
        } else if ins.is_return() || matches!(ins.mnem, Mnemonic::Jr | Mnemonic::J | Mnemonic::B)
            || (ins.is_jump() && !ins.is_branch())
        {
            successors.insert(addr as i64, vec![slot as i64]);
            let t = if matches!(ins.mnem, Mnemonic::J | Mnemonic::B) && inside { target } else { EXIT };
            successors.insert(slot as i64, vec![t]);
        } else if ins.is_branch() {
            let t = if inside { target } else { EXIT };
            if ins.is_likely() {
                successors.insert(addr as i64, vec![slot as i64, after]);
                successors.insert(slot as i64, vec![t]);
                branches.push((addr, addr as i64));
            } else {
                successors.insert(addr as i64, vec![slot as i64]);
                successors.insert(slot as i64, vec![t, after]);
                branches.push((addr, slot as i64));
            }
        } else {
            successors.insert(addr as i64, vec![slot as i64]);
            successors.insert(slot as i64, vec![after]);
        }
        addr += 4;
    }

    for targets in successors.values_mut() {
        for t in targets.iter_mut() {
            if *t != EXIT && !(*t >= start as i64 && *t < end as i64) {
                *t = EXIT;
            }
        }
    }

    let mut nodes: Vec<i64> = successors.keys().copied().collect();
    nodes.push(EXIT);
    let n = nodes.len();
    let exit_idx = n - 1;
    let index: HashMap<i64, usize> = nodes.iter().enumerate().map(|(i, &nd)| (nd, i)).collect();

    let words = (n + 63) / 64;
    let last_mask = if n % 64 == 0 { u64::MAX } else { (1u64 << (n % 64)) - 1 };
    let mut full = vec![u64::MAX; words];
    full[words - 1] = last_mask;

    let mut pdom: Vec<Vec<u64>> = vec![full.clone(); n];
    pdom[exit_idx] = vec![0u64; words];
    pdom[exit_idx][exit_idx / 64] |= 1u64 << (exit_idx % 64);

    let succ_indices: Vec<Vec<usize>> = nodes[..exit_idx]
        .iter()
        .map(|nd| {
            successors[nd]
                .iter()
                .map(|s| index.get(s).copied().unwrap_or(exit_idx))
                .collect()
        })
        .collect();

    let mut meet = vec![0u64; words];
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..exit_idx).rev() {
            meet.copy_from_slice(&full);
            for &s in &succ_indices[i] {
                for w in 0..words {
                    meet[w] &= pdom[s][w];
                }
            }
            meet[i / 64] |= 1u64 << (i % 64);
            if meet != pdom[i] {
                pdom[i].copy_from_slice(&meet);
                changed = true;
            }
        }
    }

    let mut joins = HashMap::new();
    let mut strict = vec![0u64; words];
    for (branch, parting) in branches {
        let pidx = index[&parting];
        strict.copy_from_slice(&pdom[pidx]);
        strict[pidx / 64] &= !(1u64 << (pidx % 64));
        for (cidx, &cand) in nodes.iter().enumerate() {
            if ((strict[cidx / 64] >> (cidx % 64)) & 1 != 0) && pdom[cidx] == strict {
                if cand != EXIT {
                    joins.insert(branch, cand as u32);
                }
                break;
            }
        }
    }
    joins
}

// -- condition, callee helpers -----------------------------------------------

fn condition_for(arena: &mut ExprArena, ins: &Insn, regs: &RegMap) -> DResult<ExprId> {
    use Mnemonic::*;
    if matches!(ins.mnem, Bc1t | Bc1tl) {
        return reg_get(arena, regs, FP_COND);
    }
    if matches!(ins.mnem, Bc1f | Bc1fl) {
        let c = reg_get(arena, regs, FP_COND)?;
        return Ok(arena.not1(c));
    }
    let (op, two_reg) = match ins.mnem {
        Beq | Beql => (PredOp::Eq, true),
        Bne | Bnel => (PredOp::Ne, true),
        Blez | Blezl => (PredOp::Le, false),
        Bgtz | Bgtzl => (PredOp::Gt, false),
        Bltz | Bltzl => (PredOp::Lt, false),
        Bgez | Bgezl => (PredOp::Ge, false),
        _ => return Err(DeriveErr::unsupported(format!("no condition rule for {}", ins.mnem.name()))),
    };
    let left = reg_get(arena, regs, ins.rs as u16)?;
    let right = if two_reg { reg_get(arena, regs, ins.rt as u16)? } else { arena.c(0) };
    Ok(arena.pred(op, left, right))
}

fn call_arguments(regs: &RegMap) -> [Option<ExprId>; 17] {
    let mut args = [None; 17];
    for (i, &reg) in INT_ARG_REGS.iter().enumerate() {
        args[i] = regs.get(&reg).copied();
    }
    for (k, &reg) in FLOAT_ARG_REGS.iter().enumerate() {
        args[FLOAT_ARG_BASE as usize + k] = regs.get(&fpr(reg)).copied();
    }
    args[V0_IN as usize] = regs.get(&2).copied();
    args
}

fn preserved_across(
    arena: &ExprArena,
    regs: &RegMap,
    target: Option<u32>,
    parameters: Option<&Parameters>,
    own_mask: u32,
) -> Vec<(u16, ExprId)> {
    let (Some(t), Some(params)) = (target, parameters) else { return Vec::new() };
    let Some(pres) = params.preserved.get(&t) else { return Vec::new() };
    let mut kept = Vec::new();
    for &idx in pres {
        for key in [idx as u16, upper(idx as u16)] {
            if let Some(&val) = regs.get(&key) {
                if (arena.args_mask(val) & !own_mask) == 0 {
                    kept.push((key, val));
                }
            }
        }
    }
    kept
}

fn check_v0_known(callee: &PathDerivation, arguments: &[Option<ExprId>; 17]) -> DResult<()> {
    if arguments[V0_IN as usize].is_some() {
        return Ok(());
    }
    let v0_bit = 1u32 << V0_IN;
    for path in &callee.paths {
        if let Some(e) = path.expression {
            if callee.arena.args_mask(e) & v0_bit != 0 {
                return Err(DeriveErr::unsupported("passes an unknown $v0 to a callee that reads it"));
            }
        }
        for &c in &path.conditions {
            if callee.arena.args_mask(c) & v0_bit != 0 {
                return Err(DeriveErr::unsupported("passes an unknown $v0 to a callee that reads it"));
            }
        }
        for s in &path.stores {
            if (callee.arena.args_mask(s.address) | callee.arena.args_mask(s.value)) & v0_bit != 0 {
                return Err(DeriveErr::unsupported("passes an unknown $v0 to a callee that reads it"));
            }
        }
        for call in path.calls() {
            for &(_i, e) in &call.arguments {
                if callee.arena.args_mask(e) & v0_bit != 0 {
                    return Err(DeriveErr::unsupported("passes an unknown $v0 to a callee that reads it"));
                }
            }
            if let Some(v0) = call.v0 {
                if callee.arena.args_mask(v0) & v0_bit != 0 {
                    return Err(DeriveErr::unsupported("passes an unknown $v0 to a callee that reads it"));
                }
            }
        }
        for m in &path.marks {
            if let MarkKind::Loop(l) = &m.kind {
                for e in loop_expressions(l) {
                    if callee.arena.args_mask(e) & v0_bit != 0 {
                        return Err(DeriveErr::unsupported("passes an unknown $v0 to a callee that reads it"));
                    }
                }
            }
        }
    }
    Ok(())
}

fn loads_are_disjoint(arena: &mut ExprArena, expr: ExprId, memory: &Overlay) -> bool {
    if !arena.has_load(expr) {
        return true;
    }
    if let ExprKind::Load { address, size, .. } = *arena.kind(expr) {
        for &(written, written_size, _) in &memory.entries {
            if relation(arena, written, written_size, address, size) != Relation::Disjoint {
                return false;
            }
        }
    }
    let (kids, len) = arena.children_of(expr);
    for i in 0..len {
        if !loads_are_disjoint(arena, kids[i], memory) {
            return false;
        }
    }
    true
}

fn check_callee_loads_are_safe(
    arena: &mut ExprArena,
    callee: &PathDerivation,
    arguments: &[Option<ExprId>; 17],
    memory: &Overlay,
    epoch: u32,
) -> DResult<()> {
    if memory.entries.is_empty() {
        return Ok(());
    }
    for path in &callee.paths {
        let mut memo = HashMap::new();
        let mut check = |e: ExprId, arena: &mut ExprArena| -> DResult<()> {
            let moved = arena.import_in_caller(&callee.arena, e, arguments, epoch, &mut memo);
            if !arena.has_load(moved) {
                return Ok(());
            }
            if !loads_are_disjoint(arena, moved, memory) {
                return Err(DeriveErr::unsupported("callee may read a location the caller wrote"));
            }
            Ok(())
        };
        if let Some(e) = path.expression { check(e, arena)?; }
        for &c in &path.conditions { check(c, arena)?; }
        for s in &path.stores {
            check(s.address, arena)?;
            check(s.value, arena)?;
        }
    }
    Ok(())
}

fn settle_for_callee(
    arena: &mut ExprArena,
    callee: &PathDerivation,
    arguments: &[Option<ExprId>; 17],
    memory: &mut Overlay,
    stores: &mut Vec<Store>,
    marks: &mut Vec<Mark>,
    frame: &mut Frame,
    layout: &Layout,
    seeds: &HashSet<ExprId>,
    epochs: &mut u32,
) -> DResult<u32> {
    if arguments.iter().flatten().any(|&v| is_frame_address(arena, v, layout)) {
        frame.escape(arena, seeds, stores, memory)?;
        memory.barrier(stores.len(), epochs);
        memory.drain(marks);
    }
    if check_callee_loads_are_safe(arena, callee, arguments, memory, memory.epoch).is_err() {
        memory.barrier(stores.len(), epochs);
        memory.drain(marks);
    }
    Ok(memory.epoch)
}

fn apply_callee_path(
    arena: &mut ExprArena,
    callee_arena: &ExprArena,
    callee_path: &Path,
    arguments: &[Option<ExprId>; 17],
    stores: &mut Vec<Store>,
    memory: &mut Overlay,
    epoch: u32,
) -> Vec<ExprId> {
    let mut memo = HashMap::new();
    for st in &callee_path.stores {
        let a = arena.import_in_caller(callee_arena, st.address, arguments, epoch, &mut memo);
        let addr = arena.address_of(a);
        let v = arena.import_in_caller(callee_arena, st.value, arguments, epoch, &mut memo);
        let val = arena.simplify(v);
        let moved = Store { address: addr, value: val, size: st.size };
        stores.push(moved);
        memory.record_store(arena, moved.address, moved.size, moved.value);
    }
    let mut extra = Vec::with_capacity(callee_path.conditions.len());
    for &c in &callee_path.conditions {
        let imported = arena.import_in_caller(callee_arena, c, arguments, epoch, &mut memo);
        extra.push(arena.simplify(imported));
    }
    extra
}

// -- loop variable pruning ---------------------------------------------------

fn prune_loop_variables(
    arena: &ExprArena,
    identity: u32,
    carried: &[u16],
    tree: Vec<Stmt>,
    exits: &[(u32, RegMap)],
    dead_at: &mut impl FnMut(u32) -> HashSet<u16>,
) -> (Vec<u16>, Vec<Stmt>) {
    fn mentions(arena: &ExprArena, identity: u32, expr: ExprId, wanted: &HashSet<u16>, out: &mut HashSet<u16>) {
        let mut seen = HashSet::new();
        let mut stack = vec![expr];
        while let Some(node) = stack.pop() {
            if !seen.insert(node) { continue; }
            if let ExprKind::Var { loop_id, register } = *arena.kind(node) {
                if loop_id == identity && wanted.contains(&register) {
                    out.insert(register);
                }
            }
            let (kids, len) = arena.children_of(node);
            for i in 0..len { stack.push(kids[i]); }
        }
    }

    fn readers(arena: &ExprArena, identity: u32, stmts: &[Stmt], wanted: &HashSet<u16>, out: &mut HashSet<u16>) {
        for stmt in stmts {
            match stmt {
                Stmt::Continue(lid, assigns) if *lid == identity => {
                    for &(reg, expr) in assigns {
                        let mut w = wanted.clone();
                        w.remove(&reg);
                        mentions(arena, identity, expr, &w, out);
                    }
                }
                Stmt::Continue(_, _) => {}
                Stmt::If { cond, then_branch, else_branch } => {
                    mentions(arena, identity, *cond, wanted, out);
                    readers(arena, identity, then_branch, wanted, out);
                    readers(arena, identity, else_branch, wanted, out);
                }
                other => {
                    let mut exprs = Vec::new();
                    tree_expressions(std::slice::from_ref(other), &mut exprs);
                    for e in exprs {
                        mentions(arena, identity, e, wanted, out);
                    }
                }
            }
        }
    }

    fn rewrite(identity: u32, stmts: Vec<Stmt>, keep: &HashSet<u16>) -> Vec<Stmt> {
        stmts
            .into_iter()
            .map(|stmt| match stmt {
                Stmt::Continue(lid, assigns) if lid == identity => {
                    let filtered = assigns.into_iter().filter(|(r, _)| keep.contains(r)).collect();
                    Stmt::Continue(lid, filtered)
                }
                Stmt::If { cond, then_branch, else_branch } => Stmt::If {
                    cond,
                    then_branch: rewrite(identity, then_branch, keep),
                    else_branch: rewrite(identity, else_branch, keep),
                },
                other => other,
            })
            .collect()
    }

    let pruned_exits: Vec<(u32, RegMap)> = exits
        .iter()
        .map(|(addr, regs)| {
            let dead = dead_at(*addr);
            let filtered = regs.iter().filter(|(r, _)| !dead.contains(r)).map(|(&k, &v)| (k, v)).collect();
            (*addr, filtered)
        })
        .collect();

    let mut keep: HashSet<u16> = carried.iter().copied().collect();
    loop {
        let mut used = HashSet::new();
        readers(arena, identity, &tree, &keep, &mut used);
        for (_, regs) in &pruned_exits {
            for &reg in &keep {
                if let Some(&v) = regs.get(&reg) {
                    mentions(arena, identity, v, &keep, &mut used);
                }
            }
            for &val in regs.values() {
                mentions(arena, identity, val, &keep, &mut used);
            }
        }
        if keep.is_subset(&used) {
            break;
        }
        keep.retain(|r| used.contains(r));
    }
    let kept: Vec<u16> = carried.iter().copied().filter(|r| keep.contains(r)).collect();
    let new_tree = rewrite(identity, tree, &keep);
    (kept, new_tree)
}

// -- main path walker --------------------------------------------------------

struct LoopCtx {
    id: u32,
    head: u32,
    body: HashSet<u32>,
    carried: Vec<u16>,
    exits: Vec<(u32, RegMap)>,
}

struct JoinState {
    regs: RegMap,
    stores: Vec<Store>,
    frame: Frame,
    memory: Overlay,
    marks: Vec<Mark>,
}

enum SinkItem {
    Path(Path),
    Join(JoinState),
}

struct Walker<'a> {
    image: &'a [u8],
    base: u32,
    start: u32,
    end: u32,
    layout: &'a Layout,
    known: &'a HashMap<u32, Arc<PathDerivation>>,
    parameters: Option<&'a Parameters>,
    func_set: &'a HashSet<u32>,
    returns_float: bool,
    leftover_void: bool,
    fused: HashMap<u32, u32>,
    own_mask: u32,
    arena: ExprArena,
    seeds: HashSet<ExprId>,
    budget: i64,
    epochs: u32,
    loop_ids: u32,
    loop_info: HashMap<u32, LoopInfoEntry>,
    joins: HashMap<u32, u32>,
    liveness_cache: Option<(FuncGraph, Vec<u16>)>,
}

impl<'a> Walker<'a> {
    fn word_at(&self, addr: u32) -> DResult<u32> {
        if addr < self.base || ((addr - self.base) as usize) + 4 > self.image.len() {
            return Err(DeriveErr::unsupported("address outside the image"));
        }
        if let Some(&w) = self.fused.get(&addr) {
            return Ok(w);
        }
        let off = (addr - self.base) as usize;
        Ok(u32::from_le_bytes([
            self.image[off],
            self.image[off + 1],
            self.image[off + 2],
            self.image[off + 3],
        ]))
    }

    fn shared_code(&self, address: u32) -> bool {
        let Some(params) = self.parameters else { return false };
        !params.args.contains_key(&address)
            && !self.known.contains_key(&address)
            && address >= self.base
            && ((address - self.base) as usize) + 4 <= self.image.len()
    }

    fn dead_arguments(&mut self, address: u32) -> HashSet<u16> {
        let Some(params) = self.parameters else { return HashSet::new() };
        if !(self.start <= address && address < self.end) {
            return HashSet::new();
        }
        if self.liveness_cache.is_none() {
            let g = calls::build_graph(self.start, self.end, self.image, self.base, self.func_set);
            let live = calls::live_map_vec(&g, &params.arg_masks);
            self.liveness_cache = Some((g, live));
        }
        let (g, live) = self.liveness_cache.as_ref().unwrap();
        let Some(&idx) = g.pc_to_idx.get(&address) else { return HashSet::new() };
        let mask = live[idx];
        let mut dead = HashSet::new();
        for i in 0..ARG_COUNT {
            if (mask >> i) & 1 == 0 {
                let reg = arg_register(i);
                dead.insert(reg);
                if i < FLOAT_ARG_BASE {
                    dead.insert(upper(reg));
                }
            }
        }
        dead
    }

    fn opaque_call(
        &mut self,
        target: i64,
        regs: &mut RegMap,
        stores: &mut Vec<Store>,
        marks: &mut Vec<Mark>,
        frame: &mut Frame,
        memory: &mut Overlay,
        pointer: Option<ExprId>,
    ) -> DResult<u32> {
        let indices: Vec<u8> = if pointer.is_some() {
            let changed = |arena: &ExprArena, regs: &RegMap, i: u8| -> bool {
                let r = arg_register(i);
                regs.get(&r).map(|&e| !matches!(*arena.kind(e), ExprKind::Arg(ai) if ai == i)).unwrap_or(false)
            };
            let mut highest = 0u8;
            for i in 0..FLOAT_ARG_BASE {
                if changed(&self.arena, regs, i) {
                    highest = i;
                }
            }
            let mut idx = Vec::new();
            for i in 0..=highest {
                if regs.contains_key(&arg_register(i)) {
                    idx.push(i);
                }
            }
            for i in FLOAT_ARG_BASE..ARG_COUNT {
                if changed(&self.arena, regs, i) {
                    idx.push(i);
                }
            }
            idx
        } else {
            let params = self.parameters.ok_or_else(|| {
                DeriveErr::unsupported(format!("calls an underived function: 0x{:08X}", target))
            })?;
            let t = target as u32;
            let Some(ind) = params.args.get(&t) else {
                return Err(DeriveErr::unsupported("calls an address that is not a known function start"));
            };
            if params.stack_readers.contains(&t) {
                frame.escape(&mut self.arena, &self.seeds, stores, memory)?;
            }
            ind.clone()
        };

        let mut arguments = Vec::with_capacity(indices.len());
        for idx in indices {
            let reg = arg_register(idx);
            let Some(&val) = regs.get(&reg) else {
                arguments.push((idx, self.arena.c(0)));
                continue;
            };
            if is_frame_address(&mut self.arena, val, self.layout) {
                frame.escape(&mut self.arena, &self.seeds, stores, memory)?;
            }
            arguments.push((idx, val));
        }

        self.epochs += 1;
        let call_index = self.epochs;
        let sp = regs.get(&29).copied().and_then(|stack| {
            if is_frame_address(&mut self.arena, stack, self.layout) {
                let s = self.arena.simplify(stack);
                if let ExprKind::Const(v) = *self.arena.kind(s) {
                    return Some((v & M32) as u32);
                }
            }
            None
        });
        let v0 = if pointer.is_none() {
            let sets_v0 = self.parameters.map(|p| p.sets_v0.contains(&(target as u32))).unwrap_or(false);
            if !sets_v0 { regs.get(&2).copied() } else { None }
        } else {
            None
        };
        let call = Call { index: call_index, target, arguments, pointer, sp, v0 };
        let before_v0 = regs.get(&2).copied();
        let kept = preserved_across(
            &self.arena,
            regs,
            if pointer.is_none() { Some(target as u32) } else { None },
            self.parameters,
            self.own_mask,
        );
        for &r in &CALLER_SAVED {
            regs.remove(&r);
            regs.remove(&upper(r));
        }
        regs.remove(&REG_HI);
        regs.remove(&REG_LO);
        regs.remove(&FP_COND);
        for k in (VF_BASE + 4)..(VACC_BASE + 4) {
            regs.remove(&k);
        }
        for i in 0..20u16 {
            regs.remove(&fpr(i));
        }
        let preserves_v0 = pointer.is_none()
            && self.parameters.map(|p| p.preserves_v0.contains(&(target as u32))).unwrap_or(false);
        if preserves_v0 {
            if let Some(bv) = before_v0 {
                regs.insert(2, bv);
            }
        } else {
            let cr = self.arena.call_result(call_index, target, 2);
            regs.insert(2, cr);
        }
        for (k, v) in kept {
            regs.insert(k, v);
        }
        let cfr = self.arena.call_result(call_index, target, fpr(0));
        regs.insert(CALL_FLOAT, cfr);
        marks.push(Mark { store_count: stores.len(), kind: MarkKind::Call(call) });
        Ok(call_index)
    }

    fn enter_loop(
        &mut self,
        head: u32,
        regs: &RegMap,
        stores: &mut Vec<Store>,
        frame: &mut Frame,
        memory: &mut Overlay,
        conditions: &[ExprId],
        visited: &HashMap<u32, usize>,
        steps: usize,
        marks: &[Mark],
        outer: Option<&mut LoopCtx>,
        sink: &mut Vec<SinkItem>,
    ) -> DResult<()> {
        let entry = &self.loop_info[&head];
        if entry.moves_sp {
            return Err(DeriveErr::unsupported("a loop moves the stack pointer"));
        }
        let body_set = entry.body.clone();
        let carried = entry.carried.clone();

        self.loop_ids += 1;
        let identity = self.loop_ids;
        self.epochs += 1;
        let mut head_epoch = self.epochs;

        let init: Vec<(u16, ExprId)> = carried
            .iter()
            .filter_map(|&r| regs.get(&r).map(|&v| (r, v)))
            .collect();
        let mut body_regs = regs.clone();
        for &r in &carried {
            let v = self.arena.var(identity, r);
            body_regs.insert(r, v);
        }

        let mut ctx = LoopCtx { id: identity, head, body: body_set.clone(), carried: carried.clone(), exits: Vec::new() };
        let mut body_sink = Vec::new();
        let mut body_frame = frame.fork();
        body_frame.frozen = true;

        let walk_res = self.walk(
            head,
            body_regs.clone(),
            Vec::new(),
            body_frame,
            Overlay::new(head_epoch),
            Vec::new(),
            HashMap::new(),
            0,
            Vec::new(),
            Some(&mut ctx),
            &mut body_sink,
            None,
        );

        let mut body_paths: Vec<Path> = Vec::new();
        match walk_res {
            Ok(()) => {
                for item in body_sink {
                    if let SinkItem::Path(p) = item { body_paths.push(p); }
                }
            }
            Err(DeriveErr::Unsupported(ref msg))
                if (msg == "a loop writes the stack frame" || msg == "a loop passes the address of a local")
                    && !frame.frozen =>
            {
                frame.escaped = false;
                frame.escape(&mut self.arena, &self.seeds, stores, memory)?;
                self.epochs += 1;
                head_epoch = self.epochs;
                ctx = LoopCtx { id: identity, head, body: body_set, carried: carried.clone(), exits: Vec::new() };
                let mut retry_sink = Vec::new();
                let mut retry_frame = frame.fork();
                retry_frame.frozen = true;
                self.walk(
                    head,
                    body_regs,
                    Vec::new(),
                    retry_frame,
                    Overlay::new(head_epoch),
                    Vec::new(),
                    HashMap::new(),
                    0,
                    Vec::new(),
                    Some(&mut ctx),
                    &mut retry_sink,
                    None,
                )?;
                for item in retry_sink {
                    if let SinkItem::Path(p) = item { body_paths.push(p); }
                }
            }
            Err(e) => return Err(e),
        }

        let group: Vec<(Vec<Event>, Stmt)> = body_paths.iter().map(|p| (p.events(), p.end_stmt())).collect();
        let tree = build_tree(&mut self.arena, &group)?;

        // Precompute dead_at for exit addresses so we don't borrow self mutably inside prune
        let exit_addrs: Vec<u32> = ctx.exits.iter().map(|(a, _)| *a).collect();
        let mut dead_map: HashMap<u32, HashSet<u16>> = HashMap::new();
        for a in exit_addrs {
            dead_map.entry(a).or_insert_with(|| self.dead_arguments(a));
        }
        let (pruned_carried, pruned_tree) = prune_loop_variables(
            &self.arena,
            identity,
            &carried,
            tree,
            &ctx.exits,
            &mut |a| dead_map.get(&a).cloned().unwrap_or_default(),
        );
        let carried_set: HashSet<u16> = pruned_carried.iter().copied().collect();
        let pruned_init: Vec<(u16, ExprId)> = init.into_iter().filter(|(r, _)| carried_set.contains(r)).collect();

        self.epochs += 1;
        let after_epoch = self.epochs;
        let exit_count = ctx.exits.len();
        let node = Box::new(Loop {
            id: identity,
            head,
            init: pruned_init,
            carried: pruned_carried,
            body: pruned_tree,
            head_epoch,
            after_epoch,
            exits: exit_count,
        });
        let loop_mark = Mark { store_count: stores.len(), kind: MarkKind::Loop(node) };

        if exit_count == 0 {
            let mut m = marks.to_vec();
            m.push(loop_mark);
            sink.push(SinkItem::Path(Path {
                conditions: conditions.to_vec(),
                expression: None,
                stores: stores.clone(),
                marks: m,
                leaf: Some(Leaf::Unreachable),
            }));
            return Ok(());
        }

        // We need to pass `outer` across multiple exits; reborrow via Option<&mut LoopCtx>
        let mut outer = outer;
        for (index, (exit_address, exit_regs)) in ctx.exits.into_iter().enumerate() {
            let mut guards = Vec::with_capacity(index + 1);
            for j in 0..index {
                let le = self.arena.loop_exit(identity, j as u32);
                guards.push(self.arena.not1(le));
            }
            if index < exit_count - 1 {
                guards.push(self.arena.loop_exit(identity, index as u32));
            }
            let dead = dead_map.get(&exit_address).cloned().unwrap_or_default();
            let filtered_regs: RegMap = exit_regs
                .into_iter()
                .filter(|(r, _)| !dead.contains(r))
                .collect();
            let mut next_conds = conditions.to_vec();
            next_conds.extend_from_slice(&guards);
            let mut next_marks = marks.to_vec();
            next_marks.push(loop_mark.clone());
            for &g in &guards {
                next_marks.push(Mark { store_count: stores.len(), kind: MarkKind::Cond(g) });
            }
            self.walk(
                exit_address,
                filtered_regs,
                stores.clone(),
                frame.fork(),
                Overlay::new(after_epoch),
                next_conds,
                visited.clone(),
                steps,
                next_marks,
                outer.as_deref_mut(),
                sink,
                None,
            )?;
        }
        Ok(())
    }

    fn merge_branch(
        &mut self,
        addr: u32,
        ins: &Insn,
        predicate: ExprId,
        slot: &Insn,
        regs: &RegMap,
        stores: &[Store],
        frame: &Frame,
        memory: &Overlay,
        conditions: &[ExprId],
        visited: &HashMap<u32, usize>,
        steps: usize,
        marks: &[Mark],
        mut loop_ctx: Option<&mut LoopCtx>,
    ) -> Option<(u32, RegMap)> {
        let join = *self.joins.get(&addr)?;
        let mut region: Vec<SinkItem> = Vec::new();
        for taken in [true, false] {
            let mut side_regs = regs.clone();
            let mut side_stores = stores.to_vec();
            let mut side_frame = frame.fork();
            let mut side_memory = memory.fork();
            if taken || !ins.is_likely() {
                if step_insn(
                    &mut self.arena,
                    &mut side_regs,
                    &mut side_stores,
                    &mut side_frame,
                    &mut side_memory,
                    slot,
                    self.layout,
                    &self.seeds,
                    &mut self.epochs,
                ).is_err() {
                    return None;
                }
            }
            let next_addr = if taken { ins.target as u32 } else { addr + 8 };
            if self.walk(
                next_addr,
                side_regs,
                side_stores,
                side_frame,
                side_memory,
                conditions.to_vec(),
                visited.clone(),
                steps,
                marks.to_vec(),
                loop_ctx.as_deref_mut(),
                &mut region,
                Some(join),
            ).is_err() {
                return None;
            }
        }
        if region.len() != 2 {
            return None;
        }
        let mut iter = region.into_iter();
        let SinkItem::Join(s0) = iter.next().unwrap() else { return None };
        let SinkItem::Join(s1) = iter.next().unwrap() else { return None };

        let frame_eq = |a: &Frame, b: &Frame| -> bool {
            if a.entries.len() != b.entries.len() { return false; }
            a.entries.iter().all(|&(addr, sz, v)| b.get_exact(addr, sz) == Some(v))
        };

        for st in [&s0, &s1] {
            if st.stores.len() != stores.len()
                || st.marks.len() != marks.len()
                || st.memory.epoch != memory.epoch
                || st.memory.entries.len() != memory.entries.len()
                || !frame_eq(&st.frame, frame)
            {
                return None;
            }
        }
        let mut merged = RegMap::new();
        for (&r, &a) in &s0.regs {
            if let Some(&b) = s1.regs.get(&r) {
                let v = if self.arena.eq_expr(a, b) { a } else { self.arena.select(predicate, a, b) };
                merged.insert(r, v);
            }
        }
        Some((join, merged))
    }

    #[allow(clippy::too_many_arguments)]
    fn walk(
        &mut self,
        mut addr: u32,
        mut regs: RegMap,
        mut stores: Vec<Store>,
        mut frame: Frame,
        mut memory: Overlay,
        conditions: Vec<ExprId>,
        mut visited: HashMap<u32, usize>,
        mut steps: usize,
        mut marks: Vec<Mark>,
        mut loop_ctx: Option<&mut LoopCtx>,
        sink: &mut Vec<SinkItem>,
        stop: Option<u32>,
    ) -> DResult<()> {
        if sink.len() > MAX_PATHS {
            return Err(DeriveErr::unsupported("too many paths"));
        }

        loop {
            if let Some(st) = stop {
                if addr == st {
                    sink.push(SinkItem::Join(JoinState { regs, stores, frame, memory, marks }));
                    return Ok(());
                }
            }
            let count = visited.get(&addr).copied().unwrap_or(0) + 1;
            if count > MAX_UNROLL {
                return Err(DeriveErr::unsupported("loop"));
            }
            steps += 1;
            if steps > MAX_PATH_STEPS {
                return Err(DeriveErr::unsupported("path too long"));
            }
            self.budget -= 1;
            if self.budget < 0 {
                return Err(DeriveErr::unsupported("exploration budget exhausted"));
            }
            for &val in regs.values() {
                if self.arena.tree_size(val) > MAX_EXPR_SIZE {
                    return Err(DeriveErr::unsupported("expression too large"));
                }
            }
            if let Some(lc) = loop_ctx.as_deref_mut() {
                if addr == lc.head && visited.contains_key(&addr) {
                    let assigns: Vec<(u16, ExprId)> = lc
                        .carried
                        .iter()
                        .map(|&r| (r, regs.get(&r).copied().unwrap_or_else(|| self.arena.c(0))))
                        .collect();
                    sink.push(SinkItem::Path(Path {
                        conditions,
                        expression: None,
                        stores,
                        marks,
                        leaf: Some(Leaf::Continue(lc.id, assigns)),
                    }));
                    return Ok(());
                }
                if !lc.body.contains(&addr) {
                    let exit_idx = lc.exits.len() as u32;
                    lc.exits.push((addr, regs));
                    sink.push(SinkItem::Path(Path {
                        conditions,
                        expression: None,
                        stores,
                        marks,
                        leaf: Some(Leaf::Break(lc.id, exit_idx)),
                    }));
                    return Ok(());
                }
            }
            if self.loop_info.contains_key(&addr)
                && !loop_ctx.as_ref().map(|lc| lc.head == addr).unwrap_or(false)
            {
                return self.enter_loop(
                    addr,
                    &regs,
                    &mut stores,
                    &mut frame,
                    &mut memory,
                    &conditions,
                    &visited,
                    steps,
                    &marks,
                    loop_ctx,
                    sink,
                );
            }
            if !(self.start <= addr && addr < self.end) && !self.shared_code(addr) {
                return Err(DeriveErr::unsupported("control flow leaves the function"));
            }
            visited.insert(addr, count);
            let ins = decode(self.word_at(addr)?, addr);

            if matches!(ins.mnem, Mnemonic::Nop | Mnemonic::Sync) {
                addr += 4;
                continue;
            }

            if ins.mnem == Mnemonic::Break {
                memory.drain(&mut marks);
                sink.push(SinkItem::Path(Path {
                    conditions,
                    expression: None,
                    stores,
                    marks,
                    leaf: Some(Leaf::Trap(addr)),
                }));
                return Ok(());
            }

            if ins.mnem == Mnemonic::Jr && !ins.is_return() {
                let Some(cases) = analysis::jump_table(self.image, self.base, addr, ins.rs) else {
                    return Err(DeriveErr::unsupported("indirect jump"));
                };
                if cases.is_empty() {
                    return Err(DeriveErr::unsupported("indirect jump"));
                }
                let jump = reg_get(&mut self.arena, &regs, ins.rs as u16)?;
                let slot = decode(self.word_at(addr + 4)?, addr + 4);
                step_insn(&mut self.arena, &mut regs, &mut stores, &mut frame, &mut memory, &slot, self.layout, &self.seeds, &mut self.epochs)?;
                memory.drain(&mut marks);

                let mut ordered = cases;
                ordered.sort_unstable();
                ordered.dedup();
                for &case in &ordered {
                    if !(self.start <= case && case < self.end) && !self.shared_code(case) {
                        return Err(DeriveErr::unsupported("control flow leaves the function"));
                    }
                }
                let mut ladder = conditions;
                let mut ladder_marks = marks;
                for (i, &case) in ordered.iter().enumerate() {
                    let mut case_mem = memory.fork();
                    if i == ordered.len() - 1 {
                        case_mem.drain(&mut ladder_marks);
                        return self.walk(
                            case, regs, stores, frame.fork(), case_mem,
                            ladder, visited, steps, ladder_marks,
                            loop_ctx, sink, stop,
                        );
                    }
                    let c_val = self.arena.c(case as u64);
                    let predicate = self.arena.pred(PredOp::Eq, jump, c_val);
                    let mut c_conds = ladder.clone();
                    c_conds.push(predicate);
                    let mut c_marks = ladder_marks.clone();
                    c_marks.push(Mark { store_count: stores.len(), kind: MarkKind::Cond(predicate) });
                    case_mem.drain(&mut c_marks);
                    self.walk(
                        case, regs.clone(), stores.clone(), frame.fork(), case_mem,
                        c_conds, visited.clone(), steps, c_marks,
                        loop_ctx.as_deref_mut(), sink, stop,
                    )?;
                    let negated = self.arena.negate(predicate).map_err(|_| DeriveErr::unsupported("deriver error: AttributeError"))?;
                    ladder.push(negated);
                    ladder_marks.push(Mark { store_count: stores.len(), kind: MarkKind::Cond(negated) });
                }
                return Ok(());
            }

            if ins.mnem == Mnemonic::Jr {
                let slot = decode(self.word_at(addr + 4)?, addr + 4);
                step_insn(&mut self.arena, &mut regs, &mut stores, &mut frame, &mut memory, &slot, self.layout, &self.seeds, &mut self.epochs)?;
                memory.drain(&mut marks);
                if self.returns_float {
                    let result = reg_get(&mut self.arena, &regs, fpr(0))?;
                    sink.push(SinkItem::Path(Path { conditions, expression: Some(result), stores, marks, leaf: None }));
                    return Ok(());
                }
                let result = reg_get(&mut self.arena, &regs, 2).ok();
                if let Some(res_id) = result {
                    if matches!(self.arena.kind(res_id), ExprKind::CallResult { register: 2, .. })
                        && regs.contains_key(&fpr(0))
                    {
                        if self.leftover_void {
                            sink.push(SinkItem::Path(Path { conditions, expression: None, stores, marks, leaf: None }));
                            return Ok(());
                        }
                        let is_int_ret = self.parameters.map(|p| p.returns_int.contains(&self.start)).unwrap_or(false);
                        if !is_int_ret {
                            return Err(DeriveErr::FloatResult);
                        }
                        return Err(DeriveErr::unsupported("returns a float in $f0"));
                    }
                }
                sink.push(SinkItem::Path(Path { conditions, expression: result, stores, marks, leaf: None }));
                return Ok(());
            }

            if ins.is_branch() {
                let predicate = condition_for(&mut self.arena, &ins, &regs)?;
                let slot = decode(self.word_at(addr + 4)?, addr + 4);
                let slot_traps = slot.mnem == Mnemonic::Break;
                let decided = self.arena.constant_truth(predicate);
                if decided == Some(true) {
                    if slot_traps {
                        memory.drain(&mut marks);
                        sink.push(SinkItem::Path(Path { conditions, expression: None, stores, marks, leaf: Some(Leaf::Trap(addr + 4)) }));
                        return Ok(());
                    }
                    step_insn(&mut self.arena, &mut regs, &mut stores, &mut frame, &mut memory, &slot, self.layout, &self.seeds, &mut self.epochs)?;
                    memory.drain(&mut marks);
                    addr = ins.target as u32;
                    continue;
                }
                if decided == Some(false) {
                    if !ins.is_likely() {
                        if slot_traps {
                            memory.drain(&mut marks);
                            sink.push(SinkItem::Path(Path { conditions, expression: None, stores, marks, leaf: Some(Leaf::Trap(addr + 4)) }));
                            return Ok(());
                        }
                        step_insn(&mut self.arena, &mut regs, &mut stores, &mut frame, &mut memory, &slot, self.layout, &self.seeds, &mut self.epochs)?;
                    }
                    memory.drain(&mut marks);
                    addr += 8;
                    continue;
                }

                if !self.joins.is_empty() && !slot_traps {
                    if let Some((join_addr, merged_regs)) = self.merge_branch(
                        addr, &ins, predicate, &slot, &regs, &stores, &frame, &memory,
                        &conditions, &visited, steps, &marks, loop_ctx.as_deref_mut(),
                    ) {
                        addr = join_addr;
                        regs = merged_regs;
                        continue;
                    }
                }

                // Taken branch
                let mut taken_regs = regs.clone();
                let mut taken_stores = stores.clone();
                let mut taken_frame = frame.fork();
                let mut taken_memory = memory.fork();
                let mut taken_conds = conditions.clone();
                taken_conds.push(predicate);
                let mut taken_marks = marks.clone();
                taken_marks.push(Mark { store_count: stores.len(), kind: MarkKind::Cond(predicate) });
                if slot_traps {
                    taken_memory.drain(&mut taken_marks);
                    sink.push(SinkItem::Path(Path {
                        conditions: taken_conds,
                        expression: None,
                        stores: stores.clone(),
                        marks: taken_marks,
                        leaf: Some(Leaf::Trap(addr + 4)),
                    }));
                } else {
                    step_insn(&mut self.arena, &mut taken_regs, &mut taken_stores, &mut taken_frame, &mut taken_memory, &slot, self.layout, &self.seeds, &mut self.epochs)?;
                    taken_memory.drain(&mut taken_marks);
                    self.walk(
                        ins.target as u32, taken_regs, taken_stores, taken_frame, taken_memory,
                        taken_conds, visited.clone(), steps, taken_marks,
                        loop_ctx.as_deref_mut(), sink, stop,
                    )?;
                }

                // Fall-through branch
                let negated = self.arena.negate(predicate).map_err(|_| DeriveErr::unsupported("deriver error: AttributeError"))?;
                let mut fall_conds = conditions;
                fall_conds.push(negated);
                let mut fall_marks = marks;
                fall_marks.push(Mark { store_count: stores.len(), kind: MarkKind::Cond(negated) });
                if !ins.is_likely() {
                    if slot_traps {
                        memory.drain(&mut fall_marks);
                        sink.push(SinkItem::Path(Path {
                            conditions: fall_conds,
                            expression: None,
                            stores,
                            marks: fall_marks,
                            leaf: Some(Leaf::Trap(addr + 4)),
                        }));
                        return Ok(());
                    }
                    step_insn(&mut self.arena, &mut regs, &mut stores, &mut frame, &mut memory, &slot, self.layout, &self.seeds, &mut self.epochs)?;
                }
                memory.drain(&mut fall_marks);
                return self.walk(
                    addr + 8, regs, stores, frame, memory,
                    fall_conds, visited, steps, fall_marks,
                    loop_ctx, sink, stop,
                );
            }

            if matches!(ins.mnem, Mnemonic::B | Mnemonic::J) {
                let slot = decode(self.word_at(addr + 4)?, addr + 4);
                step_insn(&mut self.arena, &mut regs, &mut stores, &mut frame, &mut memory, &slot, self.layout, &self.seeds, &mut self.epochs)?;
                memory.drain(&mut marks);
                let target = ins.target as u32;
                if (self.start <= target && target < self.end) || self.shared_code(target) {
                    addr = target;
                    continue;
                }
                if let Some(callee) = self.known.get(&target).cloned() {
                    if callee.returns_float != self.returns_float && !callee.is_void() {
                        return Err(DeriveErr::unsupported("tail-calls a function returning the other kind"));
                    }
                    let arguments = call_arguments(&regs);
                    check_v0_known(&callee, &arguments)?;
                    let ep = settle_for_callee(
                        &mut self.arena, &callee, &arguments, &mut memory, &mut stores,
                        &mut marks, &mut frame, self.layout, &self.seeds, &mut self.epochs,
                    )?;
                    for callee_path in &callee.paths {
                        let mut b_stores = stores.clone();
                        let mut b_mem = memory.fork();
                        let before = stores.len();
                        let extra = apply_callee_path(
                            &mut self.arena, &callee.arena, callee_path, &arguments,
                            &mut b_stores, &mut b_mem, ep,
                        );
                        let result = callee_path.expression.map(|e| {
                            let mut memo = HashMap::new();
                            let imp = self.arena.import_in_caller(&callee.arena, e, &arguments, ep, &mut memo);
                            self.arena.simplify(imp)
                        });
                        let mut p_conds = conditions.clone();
                        p_conds.extend_from_slice(&extra);
                        let mut p_marks = marks.clone();
                        for &c in &extra {
                            p_marks.push(Mark { store_count: before, kind: MarkKind::Cond(c) });
                        }
                        sink.push(SinkItem::Path(Path {
                            conditions: p_conds,
                            expression: result,
                            stores: b_stores,
                            marks: p_marks,
                            leaf: None,
                        }));
                    }
                    return Ok(());
                } else {
                    if self.parameters.is_none() {
                        return Err(DeriveErr::unsupported(format!("tail-calls an underived function: 0x{:08X}", target)));
                    }
                    self.opaque_call(target as i64, &mut regs, &mut stores, &mut marks, &mut frame, &mut memory, None)?;
                    let result = if self.returns_float { regs.get(&CALL_FLOAT).copied() } else { regs.get(&2).copied() };
                    sink.push(SinkItem::Path(Path { conditions, expression: result, stores, marks, leaf: None }));
                    return Ok(());
                }
            }

            if ins.is_call() {
                if ins.target < 0 {
                    if self.parameters.is_none() || ins.mnem != Mnemonic::Jalr {
                        return Err(DeriveErr::unsupported("calls through a register"));
                    }
                    let pointer = reg_get(&mut self.arena, &regs, ins.rs as u16)?;
                    let slot = decode(self.word_at(addr + 4)?, addr + 4);
                    step_insn(&mut self.arena, &mut regs, &mut stores, &mut frame, &mut memory, &slot, self.layout, &self.seeds, &mut self.epochs)?;
                    memory.drain(&mut marks);
                    let ep = self.opaque_call(-1, &mut regs, &mut stores, &mut marks, &mut frame, &mut memory, Some(pointer))?;
                    memory = Overlay::new(ep);
                    addr += 8;
                    continue;
                }
                let target = ins.target as u32;
                let slot = decode(self.word_at(addr + 4)?, addr + 4);
                if let Some(callee) = self.known.get(&target).cloned() {
                    step_insn(&mut self.arena, &mut regs, &mut stores, &mut frame, &mut memory, &slot, self.layout, &self.seeds, &mut self.epochs)?;
                    memory.drain(&mut marks);
                    let arguments = call_arguments(&regs);
                    check_v0_known(&callee, &arguments)?;
                    let ep = settle_for_callee(
                        &mut self.arena, &callee, &arguments, &mut memory, &mut stores,
                        &mut marks, &mut frame, self.layout, &self.seeds, &mut self.epochs,
                    )?;
                    for callee_path in &callee.paths {
                        let mut b_regs = regs.clone();
                        let mut b_stores = stores.clone();
                        let b_frame = frame.fork();
                        let mut b_mem = memory.fork();
                        let before = stores.len();
                        let extra = apply_callee_path(
                            &mut self.arena, &callee.arena, callee_path, &arguments,
                            &mut b_stores, &mut b_mem, ep,
                        );
                        let kept = preserved_across(&self.arena, &b_regs, Some(target), self.parameters, self.own_mask);
                        for &r in &CALLER_SAVED {
                            b_regs.remove(&r);
                            b_regs.remove(&upper(r));
                        }
                        for k in (VF_BASE + 4)..(VACC_BASE + 4) {
                            b_regs.remove(&k);
                        }
                        for (k, v) in kept {
                            b_regs.insert(k, v);
                        }
                        if let Some(ce) = callee_path.expression {
                            let mut memo = HashMap::new();
                            let imp = self.arena.import_in_caller(&callee.arena, ce, &arguments, ep, &mut memo);
                            let simp = self.arena.simplify(imp);
                            let dst = if callee.returns_float { fpr(0) } else { 2 };
                            b_regs.insert(dst, simp);
                        }
                        let mut p_conds = conditions.clone();
                        p_conds.extend_from_slice(&extra);
                        let mut p_marks = marks.clone();
                        for &c in &extra {
                            p_marks.push(Mark { store_count: before, kind: MarkKind::Cond(c) });
                        }
                        self.walk(
                            addr + 8, b_regs, b_stores, b_frame, b_mem,
                            p_conds, visited.clone(), steps, p_marks,
                            loop_ctx.as_deref_mut(), sink, stop,
                        )?;
                    }
                    return Ok(());
                } else {
                    if self.parameters.is_none() {
                        return Err(DeriveErr::unsupported(format!("calls an underived function: 0x{:08X}", target)));
                    }
                    step_insn(&mut self.arena, &mut regs, &mut stores, &mut frame, &mut memory, &slot, self.layout, &self.seeds, &mut self.epochs)?;
                    memory.drain(&mut marks);
                    let ep = self.opaque_call(target as i64, &mut regs, &mut stores, &mut marks, &mut frame, &mut memory, None)?;
                    memory = Overlay::new(ep);
                    addr += 8;
                    continue;
                }
            }

            if ins.is_jump() {
                return Err(DeriveErr::unsupported("unhandled jump"));
            }

            step_insn(&mut self.arena, &mut regs, &mut stores, &mut frame, &mut memory, &ins, self.layout, &self.seeds, &mut self.epochs)?;
            memory.drain(&mut marks);
            addr += 4;
        }
    }
}

fn returned_values(paths: &[Path], out: &mut Vec<Option<ExprId>>) {
    fn tree_returns(stmts: &[Stmt], out: &mut Vec<Option<ExprId>>) {
        for s in stmts {
            match s {
                Stmt::Return(v) => out.push(*v),
                Stmt::If { then_branch, else_branch, .. } => {
                    tree_returns(then_branch, out);
                    tree_returns(else_branch, out);
                }
                Stmt::Loop(l) => tree_returns(&l.body, out),
                _ => {}
            }
        }
    }
    for p in paths {
        if p.leaf.is_none() {
            out.push(p.expression);
        }
        for m in &p.marks {
            if let MarkKind::Loop(l) = &m.kind {
                tree_returns(&l.body, out);
            }
        }
    }
}

fn touches_frame_memory(arena: &mut ExprArena, paths: &[Path], layout: &Layout) -> bool {
    let mut stack = Vec::new();
    for path in paths {
        stack.extend_from_slice(&path.conditions);
        if let Some(e) = path.expression { stack.push(e); }
        for st in &path.stores {
            if is_frame_address(arena, st.address, layout) {
                return true;
            }
            stack.push(st.address);
            stack.push(st.value);
        }
    }
    let mut seen = HashSet::new();
    while let Some(node) = stack.pop() {
        if !seen.insert(node) { continue; }
        if let ExprKind::Load { address, .. } = *arena.kind(node) {
            if is_frame_address(arena, address, layout) {
                return true;
            }
        }
        let (kids, len) = arena.children_of(node);
        for i in 0..len { stack.push(kids[i]); }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn derive_paths_inner(
    image: &[u8],
    base: u32,
    start: u32,
    end: u32,
    layout: &Layout,
    known: &HashMap<u32, Arc<PathDerivation>>,
    parameters: Option<&Parameters>,
    func_set: &HashSet<u32>,
    loops: bool,
    merge: bool,
    force_float: bool,
    leftover_void: bool,
) -> DResult<PathDerivation> {
    let returns_float = force_float
        || parameters.map(|p| p.returns_float.contains(&start)).unwrap_or(false);
    let fused = fuse_unaligned(image, base, start, end);
    let own_mask = parameters.and_then(|p| p.arg_masks.get(&start).copied()).unwrap_or(0) as u32;
    let linfo = if loops { loop_info(image, base, start, end)? } else { HashMap::new() };
    let joins = if merge { join_points(image, base, start, end) } else { HashMap::new() };

    let mut arena = ExprArena::new();
    let mut regs = RegMap::new();
    let c0 = arena.c(0);
    let cgp = arena.c(layout.gp);
    let csp = arena.c(layout.stack_top as u64);
    regs.insert(0, c0);
    regs.insert(28, cgp);
    regs.insert(29, csp);

    let mut seeds = HashSet::new();
    for r in [16u16, 17, 18, 19, 20, 21, 22, 23, 30] {
        let s = arena.mk_seed_const(0);
        regs.insert(r, s);
        seeds.insert(s);
    }
    let ra_seed = arena.mk_seed_const(layout.return_sentinel as u64);
    regs.insert(31, ra_seed);
    seeds.insert(ra_seed);
    for i in 20..32u16 {
        let s = arena.mk_seed_const(0);
        regs.insert(fpr(i), s);
        seeds.insert(s);
    }
    for (i, &reg) in INT_ARG_REGS.iter().enumerate() {
        let a = arena.arg(i as u8);
        regs.insert(reg, a);
    }
    for (k, &reg) in FLOAT_ARG_REGS.iter().enumerate() {
        let a = arena.arg(FLOAT_ARG_BASE + k as u8);
        regs.insert(fpr(reg), a);
    }
    let v0_in = arena.arg(V0_IN);
    regs.insert(2, v0_in);

    let mut walker = Walker {
        image,
        base,
        start,
        end,
        layout,
        known,
        parameters,
        func_set,
        returns_float,
        leftover_void,
        fused,
        own_mask,
        arena,
        seeds,
        budget: MAX_TOTAL_STEPS,
        epochs: 0,
        loop_ids: 0,
        loop_info: linfo,
        joins,
        liveness_cache: None,
    };

    let mut sink = Vec::new();
    walker.walk(
        start,
        regs,
        Vec::new(),
        Frame::new(),
        Overlay::new(0),
        Vec::new(),
        HashMap::new(),
        0,
        Vec::new(),
        None,
        &mut sink,
        None,
    )?;

    let mut paths: Vec<Path> = sink
        .into_iter()
        .filter_map(|item| match item { SinkItem::Path(p) => Some(p), SinkItem::Join(_) => None })
        .collect();

    if paths.is_empty() {
        return Err(DeriveErr::unsupported("no return reached"));
    }
    if paths.iter().all(|p| matches!(p.leaf, Some(Leaf::Trap(_)))) {
        return Err(DeriveErr::unsupported("every path traps"));
    }

    let found = paths.clone();
    for path in &mut paths {
        if path.leaf.is_none() {
            if let Some(e) = path.expression {
                if matches!(walker.arena.kind(e), ExprKind::Arg(i) if *i == V0_IN) {
                    path.expression = None;
                }
            }
        }
    }
    if paths.iter().any(|p| p.expression.is_none()) {
        let unread = !parameters.map(|p| p.returns_int.contains(&start)).unwrap_or(false)
            && !parameters.map(|p| p.address_taken.contains(&start)).unwrap_or(false);
        for path in &mut paths {
            if let Some(e) = path.expression {
                if let ExprKind::CallResult { index, .. } = *walker.arena.kind(e) {
                    let last_call = path.calls().last().map(|c| c.index);
                    if let Some(lc) = last_call {
                        if unread || index == lc {
                            path.expression = None;
                            path.leaf = None;
                        }
                    }
                }
            }
        }
    }

    let mut ret_vals = Vec::new();
    returned_values(&paths, &mut ret_vals);
    let void_count = ret_vals.iter().filter(|v| v.is_none()).count();
    if void_count > 0 && void_count != ret_vals.len() {
        let mut found_rets = Vec::new();
        returned_values(&found, &mut found_rets);
        if found_rets.iter().any(|v| v.is_none()) {
            return Err(DeriveErr::unsupported("inconsistent void and value-returning paths"));
        }
        paths = found;
    }

    let mut derivation = PathDerivation {
        address: start,
        arena: walker.arena,
        paths,
        returns_float,
        cached_tree: None,
    };
    if !derivation.sequential() && touches_frame_memory(&mut derivation.arena, &derivation.paths, layout) {
        return Err(DeriveErr::unsupported("accesses the stack frame through memory"));
    }
    Ok(derivation)
}

pub fn derive_paths(
    image: &[u8],
    base: u32,
    start: u32,
    end: u32,
    layout: &Layout,
    known: &HashMap<u32, Arc<PathDerivation>>,
    parameters: Option<&Parameters>,
    func_set: &HashSet<u32>,
    loops: bool,
    merge: bool,
) -> DResult<PathDerivation> {
    match derive_paths_inner(image, base, start, end, layout, known, parameters, func_set, loops, merge, false, false) {
        Ok(d) => Ok(d),
        Err(DeriveErr::FloatResult) => {
            match derive_paths_inner(image, base, start, end, layout, known, parameters, func_set, loops, merge, true, false) {
                Ok(d) => Ok(d),
                Err(DeriveErr::Unsupported(ref msg)) if msg == "reads uninitialised register $128" => {
                    derive_paths_inner(image, base, start, end, layout, known, parameters, func_set, loops, merge, false, true)
                }
                Err(e) => Err(e),
            }
        }
        Err(e) => Err(e),
    }
}

fn is_loop_shaped(msg: &str) -> bool {
    matches!(
        msg,
        "loop" | "too many paths" | "exploration budget exhausted" | "path too long" | "expression too large"
    )
}

pub fn derive_function(
    image: &[u8],
    base: u32,
    func: &FuncInfo,
    layout: &Layout,
    known: &HashMap<u32, Arc<PathDerivation>>,
    parameters: Option<&Parameters>,
    func_set: &HashSet<u32>,
) -> DResult<PathDerivation> {
    let looped = has_loop(image, base, func.addr, func.end);
    let mut attempts: Vec<(bool, bool)> = vec![(false, false)];
    if looped {
        attempts.push((true, false));
    }
    attempts.push((looped, true));

    let last_idx = attempts.len() - 1;
    for (idx, (lp, mg)) in attempts.into_iter().enumerate() {
        match derive_paths(image, base, func.addr, func.end, layout, known, parameters, func_set, lp, mg) {
            Ok(d) => return Ok(d),
            Err(e) => {
                if !is_loop_shaped(e.message()) || idx == last_idx {
                    return Err(e);
                }
            }
        }
    }
    unreachable!()
}
