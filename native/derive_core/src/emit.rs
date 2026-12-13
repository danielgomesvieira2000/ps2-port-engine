//! C++ code emission (accessors.cpp + types.h), StatementEmitter, loop re-rolling,
//! and fixed-point signature resolution, matching engine/tools/derive.py exactly.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path as FsPath;

use crate::collect::VerifiedFunc;
use crate::emu::s32;
use crate::expr::{
    arg_name, register_name, render_const, writer_name, BinOp, ExprArena, ExprId, ExprKind,
    HelperRenderHooks, FLOAT_ARG_BASE, FLOAT_RESULT, V0_IN,
};
use crate::model::Layout;
use crate::paths::{
    is_frame_address, mentions_call, relation, tree_expressions, Call, Loop, Path, PathDerivation,
    Relation, Stmt, Store,
};
use crate::structs::Catalog;
use crate::testplan::blank_numbers;
use crate::typed::{self, IndexVal, Typing, WriteIndex};

const MIN_ITERATIONS: usize = 3;
const MAX_LOOP_BODY: usize = 16;

struct EmitState {
    signatures: HashMap<u32, (&'static str, Vec<u8>)>,
    externs: BTreeMap<u32, Vec<u8>>,
    float_externs: HashSet<u32>,
    integer_externs: HashSet<u32>,
    v0_externs: HashSet<u32>,
    layout: Layout,
}

fn render_cpp(arena: &mut ExprArena, typing: Option<&mut Typing>, expr: ExprId) -> Result<String, String> {
    let s = arena.simplify(expr);
    if let Some(t) = typing {
        t.render_expr(arena, s)
    } else {
        let mut hooks = HelperRenderHooks;
        arena.render_with(s, &mut hooks)
    }
}

fn store_value(arena: &mut ExprArena, typing: Option<&mut Typing>, store: Store) -> Result<String, String> {
    let mut val = arena.simplify(store.value);
    if store.size <= 4 {
        let l = arena.low32(val);
        val = arena.simplify(l);
    }
    if store.size < 8 {
        if let ExprKind::Const(cv) = *arena.kind(val) {
            let mask = (1u64 << (8 * store.size as u32)) - 1;
            return Ok(render_const(cv & mask));
        }
    }
    render_cpp(arena, typing, val)
}

fn render_result(arena: &mut ExprArena, typing: Option<&mut Typing>, expr: ExprId) -> Result<String, String> {
    let s1 = arena.simplify(expr);
    let l = arena.low32(s1);
    let val = arena.simplify(l);
    if let ExprKind::Const(cv) = *arena.kind(val) {
        return Ok(s32(cv).to_string());
    }
    render_cpp(arena, typing, val)
}

fn parse_element_write(stmt: &str) -> Option<((String, String), i64)> {
    // Matches: ^(?P<head>(?:.*\.)?set_[fg]_[0-9A-Fm]+\()(?P<index>\d+), (?P<rest>.*)$
    let pos = stmt.find("set_")?;
    if pos > 0 && !stmt[..pos].ends_with('.') {
        return None;
    }
    let after_set = &stmt[pos + 4..];
    let bytes = after_set.as_bytes();
    if bytes.len() < 3 || !matches!(bytes[0], b'f' | b'g') || bytes[1] != b'_' {
        return None;
    }
    let mut i = 2;
    let hex_start = i;
    while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'm') {
        i += 1;
    }
    if i == hex_start || i >= bytes.len() || bytes[i] != b'(' {
        return None;
    }
    let head_end = pos + 4 + i + 1;
    let after_paren = &stmt[head_end..];
    let comma_pos = after_paren.find(", ")?;
    let idx_str = &after_paren[..comma_pos];
    if idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: i64 = idx_str.parse().ok()?;
    let head = stmt[..head_end].to_string();
    let rest = after_paren[comma_pos + 2..].to_string();
    Some(((head, rest), idx))
}

fn loop_index_text(offset: i64, step: i64) -> String {
    let scaled = if step == 1 { "i".to_string() } else { format!("{} * i", step) };
    if offset == 0 {
        scaled
    } else if offset > 0 {
        format!("{} + {}", scaled, offset)
    } else {
        format!("{} - {}", scaled, -offset)
    }
}

pub fn reroll(statements: &[String]) -> Vec<String> {
    let shapes: Vec<Option<((String, String), i64)>> = statements.iter().map(|s| parse_element_write(s)).collect();
    let mut out = Vec::with_capacity(statements.len());
    let mut pos = 0usize;
    let n = statements.len();
    while pos < n {
        let mut best: Option<(usize, usize, i64)> = None;
        for body in 1..=MAX_LOOP_BODY {
            if pos + 2 * body > n {
                break;
            }
            if shapes[pos..pos + body].iter().any(|s| s.is_none()) {
                break;
            }
            if shapes[pos + body..pos + 2 * body].iter().any(|s| s.is_none()) {
                continue;
            }
            let first0 = shapes[pos].as_ref().unwrap();
            let second0 = shapes[pos + body].as_ref().unwrap();
            let step = second0.1 - first0.1;
            if step < 1 {
                continue;
            }
            let mut iterations = 1usize;
            while pos + (iterations + 1) * body <= n {
                let mut ok = true;
                for k in 0..body {
                    let Some(ref sh) = shapes[pos + iterations * body + k] else { ok = false; break; };
                    let fk = shapes[pos + k].as_ref().unwrap();
                    if sh.0 != fk.0 || sh.1 != fk.1 + (iterations as i64) * step {
                        ok = false;
                        break;
                    }
                }
                if !ok { break; }
                iterations += 1;
            }
            if iterations >= MIN_ITERATIONS {
                if best.map(|b| iterations * body > b.0 * b.1).unwrap_or(true) {
                    best = Some((iterations, body, step));
                }
            }
        }
        let Some((iterations, body, step)) = best else {
            out.push(statements[pos].clone());
            pos += 1;
            continue;
        };
        let origin = if step == 1 {
            let o = shapes[pos].as_ref().unwrap().1;
            out.push(format!("for (u64 i = {}; i < {}; i++) {{", o, o + iterations as i64));
            o
        } else {
            out.push(format!("for (u64 i = 0; i < {}; i++) {{", iterations));
            0
        };
        for k in 0..body {
            let ((head, rest), idx) = shapes[pos + k].as_ref().unwrap();
            out.push(format!("    {}{}, {}", head, loop_index_text(*idx - origin, step), rest));
        }
        out.push("}".to_string());
        pos += iterations * body;
    }
    out
}

fn render_path_body(
    arena: &mut ExprArena,
    mut typing: Option<&mut Typing>,
    path: &Path,
    prefix: &str,
    final_path: bool,
) -> Result<Vec<String>, String> {
    for st in &path.stores {
        if writer_name(st.size).is_none() {
            return Err(format!("no writer for {}-byte store", st.size));
        }
    }
    if path.expression.is_none() && path.stores.len() <= 1 {
        let mut lines = Vec::new();
        for &st in &path.stores {
            let target = typing.as_ref().and_then(|t| t.store_target(arena, st));
            if let Some(acc) = target {
                let sv = store_value(arena, typing.as_deref_mut(), st)?;
                let line = typing.as_deref_mut().unwrap().write(
                    arena, None, acc.base, &acc.path, acc.local, &sv, &WriteIndex::Val(&acc.index),
                )?;
                lines.push(line);
            } else {
                let addr = render_cpp(arena, typing.as_deref_mut(), st.address)?;
                let sv = store_value(arena, typing.as_deref_mut(), st)?;
                lines.push(format!("{}({}, {});", writer_name(st.size).unwrap(), addr, sv));
            }
        }
        if !final_path {
            lines.push("return;".to_string());
        }
        if lines.is_empty() {
            return Ok(vec!["/* no observable effect */".to_string()]);
        }
        return Ok(lines);
    }

    if let Some(expr) = path.expression {
        if path.stores.is_empty() {
            return Ok(vec![format!("return {};", render_result(arena, typing, expr)?)]);
        }
    }

    let mut lines = Vec::new();
    let mut returned = String::new();
    if let Some(expr) = path.expression {
        if arena.has_load(expr) {
            let r = render_result(arena, typing.as_deref_mut(), expr)?;
            lines.push(format!("const s32 {}result = {};", prefix, r));
            returned = format!("{}result", prefix);
        } else {
            returned = render_result(arena, typing.as_deref_mut(), expr)?;
        }
    }

    let mut writes = Vec::new();
    let mut holders: HashMap<String, String> = HashMap::new();
    for (index, &st) in path.stores.iter().enumerate() {
        let value = if arena.has_load(st.value) {
            let sv = store_value(arena, typing.as_deref_mut(), st)?;
            lines.push(format!("const u64 {}val{} = {};", prefix, index, sv));
            format!("{}val{}", prefix, index)
        } else {
            store_value(arena, typing.as_deref_mut(), st)?
        };
        let target = typing.as_ref().and_then(|t| t.store_target(arena, st));
        if let Some(acc) = target {
            let mut holder_opt: Option<String> = None;
            if Typing::needs_capture(arena, acc.base) {
                let view = typing.as_deref_mut().unwrap().object(arena, acc.base, &acc.path)?;
                let h = if let Some(existing) = holders.get(&view) {
                    existing.clone()
                } else {
                    let name = format!("{}obj{}", prefix, index);
                    let tname = typing.as_ref().unwrap().type_name(acc.owner).to_string();
                    lines.push(format!("const {} {} = {};", tname, name, view));
                    holders.insert(view, name.clone());
                    name
                };
                holder_opt = Some(h);
            }
            let captured_idx: Option<String> = if let IndexVal::Expr(ie) = acc.index {
                if arena.has_load(ie) {
                    let idx_s = render_cpp(arena, typing.as_deref_mut(), ie)?;
                    let cname = format!("{}idx{}", prefix, index);
                    lines.push(format!("const u64 {} = {};", cname, idx_s));
                    Some(cname)
                } else {
                    None
                }
            } else {
                None
            };
            let widx = match captured_idx.as_deref() {
                Some(s) => WriteIndex::Captured(s),
                None => WriteIndex::Val(&acc.index),
            };
            writes.push(typing.as_deref_mut().unwrap().write(
                arena, holder_opt.as_deref(), acc.base, &acc.path, acc.local, &value, &widx,
            )?);
        } else if arena.has_load(st.address) {
            let a = render_cpp(arena, typing.as_deref_mut(), st.address)?;
            lines.push(format!("const u32 {}addr{} = {};", prefix, index, a));
            writes.push(format!("{}({}addr{}, {});", writer_name(st.size).unwrap(), prefix, index, value));
        } else {
            let a = render_cpp(arena, typing.as_deref_mut(), st.address)?;
            writes.push(format!("{}({}, {});", writer_name(st.size).unwrap(), a, value));
        }
    }

    if !lines.is_empty() {
        let mut header_lines = vec![
            "/* Captured before any store: every expression below refers to".to_string(),
            "   memory as it stood on entry. */".to_string(),
        ];
        header_lines.extend(lines);
        lines = header_lines;
    }
    lines.extend(reroll(&writes));
    if path.expression.is_some() {
        lines.push(format!("return {};", returned));
    } else if !final_path {
        lines.push("return;".to_string());
    }
    Ok(lines)
}

// -- StatementEmitter --------------------------------------------------------

fn frame_size(arena: &mut ExprArena, exprs: &[ExprId], layout: &Layout) -> u64 {
    let mut lowest: Option<u64> = None;
    let mut seen = HashSet::new();
    let mut stack = exprs.to_vec();
    while let Some(node) = stack.pop() {
        if !seen.insert(node) { continue; }
        if matches!(arena.kind(node), ExprKind::Const(_)) && is_frame_address(arena, node, layout) {
            let ExprKind::Const(v) = *arena.kind(node) else { unreachable!() };
            lowest = Some(match lowest { Some(l) => l.min(v), None => v });
        }
        let (kids, len) = arena.children_of(node);
        for i in 0..len { stack.push(kids[i]); }
    }
    let top = layout.stack_top as u64;
    let Some(lo) = lowest else { return 0 };
    if lo >= top { return 0; }
    (top - lo + 15) & !15
}

fn call_stack_pointers(stmts: &[Stmt], out: &mut Vec<u32>) {
    for s in stmts {
        match s {
            Stmt::Call(c) => if let Some(sp) = c.sp { out.push(sp); },
            Stmt::If { then_branch, else_branch, .. } => {
                call_stack_pointers(then_branch, out);
                call_stack_pointers(else_branch, out);
            }
            Stmt::Loop(l) => call_stack_pointers(&l.body, out),
            _ => {}
        }
    }
}

fn calls_in(stmts: &[Stmt], out: &mut HashSet<u32>) {
    for s in stmts {
        match s {
            Stmt::Call(c) => { out.insert(c.index); }
            Stmt::If { then_branch, else_branch, .. } => {
                calls_in(then_branch, out);
                calls_in(else_branch, out);
            }
            Stmt::Loop(l) => calls_in(&l.body, out),
            _ => {}
        }
    }
}

fn breaks_in(stmts: &[Stmt], out: &mut HashSet<u32>) {
    for s in stmts {
        match s {
            Stmt::Break(lid, _) => { out.insert(*lid); }
            Stmt::If { then_branch, else_branch, .. } => {
                breaks_in(then_branch, out);
                breaks_in(else_branch, out);
            }
            Stmt::Loop(l) => breaks_in(&l.body, out),
            _ => {}
        }
    }
}

fn writes_memory(stmts: &[Stmt]) -> bool {
    for s in stmts {
        match s {
            Stmt::Store(_) | Stmt::Call(_) => return true,
            Stmt::If { then_branch, else_branch, .. } => {
                if writes_memory(then_branch) || writes_memory(else_branch) { return true; }
            }
            Stmt::Loop(l) => if writes_memory(&l.body) { return true; },
            _ => {}
        }
    }
    false
}

fn relative_to_sp(
    arena: &mut ExprArena,
    expr: ExprId,
    frame_sz: u64,
    layout: &Layout,
    memo: &mut HashMap<ExprId, ExprId>,
) -> ExprId {
    if let Some(&res) = memo.get(&expr) {
        return res;
    }
    let (kids, len) = arena.children_of(expr);
    let res = if len == 0 && matches!(arena.kind(expr), ExprKind::Const(_)) && is_frame_address(arena, expr, layout) {
        let ExprKind::Const(v) = *arena.kind(expr) else { unreachable!() };
        let base_sp = (layout.stack_top as u64).wrapping_sub(frame_sz);
        let sp_t = arena.temp("sp".to_string());
        let off = arena.c(v.wrapping_sub(base_sp));
        arena.bin(BinOp::Add, sp_t, off)
    } else if len > 0 {
        let mut new_kids = [ExprId(0); 3];
        for i in 0..len {
            new_kids[i] = relative_to_sp(arena, kids[i], frame_sz, layout, memo);
        }
        arena.rebuild(expr, &new_kids[..len])
    } else {
        expr
    };
    memo.insert(expr, res);
    res
}

fn beyond_static(arena: &ExprArena, node: ExprId, epoch: u32) -> bool {
    match *arena.kind(node) {
        ExprKind::Load { epoch: ep, .. } => ep > epoch,
        ExprKind::CallResult { index, .. } => index > epoch,
        _ => false,
    }
}

struct StatementEmitter<'a, 'b> {
    arena: ExprArena,
    tree: Vec<Stmt>,
    is_void: bool,
    v0_declared: bool,
    replaced: HashMap<ExprId, ExprId>,
    counter: usize,
    frame_sz: u64,
    layout: Layout,
    loops_exits: HashMap<u32, usize>,
    active: Vec<u32>,
    hoisted: HashSet<u32>,
    declared: Vec<String>,
    exit_captures: HashMap<u32, Vec<(ExprId, String)>>,
    typing: Option<&'a mut Typing<'b>>,
    state: &'a mut EmitState,
}

impl<'a, 'b> StatementEmitter<'a, 'b> {
    fn new(
        derivation: &PathDerivation,
        typing: Option<&'a mut Typing<'b>>,
        state: &'a mut EmitState,
    ) -> Result<Self, String> {
        let mut cloned = derivation.clone();
        let tree = cloned.build_tree().map_err(|e| e.message().to_string())?;
        let is_void = cloned.is_void();
        let v0_declared = ((cloned.derivation_args_mask() >> V0_IN) & 1) != 0;
        let layout = state.layout;

        let mut all_exprs = Vec::new();
        tree_expressions(&tree, &mut all_exprs);
        let simplified: Vec<ExprId> = all_exprs.into_iter().map(|e| cloned.arena.simplify(e)).collect();
        let mut fsz = frame_size(&mut cloned.arena, &simplified, &layout);
        let mut sps = Vec::new();
        call_stack_pointers(&tree, &mut sps);
        if let Some(&deepest) = sps.iter().min() {
            if deepest < layout.stack_top {
                fsz = fsz.max((layout.stack_top - deepest) as u64);
            }
        }

        Ok(StatementEmitter {
            arena: cloned.arena,
            tree,
            is_void,
            v0_declared,
            replaced: HashMap::new(),
            counter: 0,
            frame_sz: fsz,
            layout,
            loops_exits: HashMap::new(),
            active: Vec::new(),
            hoisted: HashSet::new(),
            declared: Vec::new(),
            exit_captures: HashMap::new(),
            typing,
            state,
        })
    }

    fn render(&mut self) -> Result<Vec<String>, String> {
        let tree = self.tree.clone();
        let mut lines = self.block(&tree, 0)?;
        let mut out: Vec<String> = Vec::with_capacity(self.declared.len() + lines.len() + 1);
        if self.frame_sz != 0 {
            out.push(format!("const u64 sp = StackEnter(0x{:X});", self.frame_sz));
        }
        for name in &self.declared {
            out.push(format!("u64 {} = 0;", name));
        }
        out.append(&mut lines);
        Ok(out)
    }

    fn apply_repl(&mut self, expr: ExprId) -> ExprId {
        fn walk(
            arena: &mut ExprArena,
            replaced: &HashMap<ExprId, ExprId>,
            node: ExprId,
            memo: &mut HashMap<ExprId, ExprId>,
        ) -> ExprId {
            if let Some(&r) = replaced.get(&node) { return r; }
            if let Some(&m) = memo.get(&node) { return m; }
            let (kids, len) = arena.children_of(node);
            let res = if len > 0 {
                let mut nk = [ExprId(0); 3];
                for i in 0..len {
                    nk[i] = walk(arena, replaced, kids[i], memo);
                }
                arena.rebuild(node, &nk[..len])
            } else {
                node
            };
            memo.insert(node, res);
            res
        }
        let mut memo = HashMap::new();
        let res = walk(&mut self.arena, &self.replaced, expr, &mut memo);
        if self.frame_sz == 0 {
            return res;
        }
        let simp = self.arena.simplify(res);
        let mut rmemo = HashMap::new();
        relative_to_sp(&mut self.arena, simp, self.frame_sz, &self.layout, &mut rmemo)
    }

    fn beyond(&self, node: ExprId, epoch: u32) -> bool {
        if let ExprKind::Var { loop_id, .. } = *self.arena.kind(node) {
            return !self.active.contains(&loop_id);
        }
        beyond_static(&self.arena, node, epoch)
    }

    fn capture_exprs<F, G>(&mut self, later: &[ExprId], mut affected: F, future: G) -> Result<Vec<String>, String>
    where
        F: FnMut(&mut ExprArena, ExprId, u8, u32) -> bool,
        G: Fn(&StatementEmitter<'a, 'b>, ExprId) -> bool,
    {
        let mut state_map: HashMap<ExprId, (bool, bool)> = HashMap::new();

        fn contains<'a, 'b, F, G>(
            em: &mut StatementEmitter<'a, 'b>,
            node: ExprId,
            affected: &mut F,
            future: &G,
            state_map: &mut HashMap<ExprId, (bool, bool)>,
        ) -> (bool, bool)
        where
            F: FnMut(&mut ExprArena, ExprId, u8, u32) -> bool,
            G: Fn(&StatementEmitter<'a, 'b>, ExprId) -> bool,
        {
            if em.replaced.contains_key(&node) {
                return (false, false);
            }
            if let Some(&st) = state_map.get(&node) {
                return st;
            }
            let mut hit = if let ExprKind::Load { address, size, epoch, .. } = *em.arena.kind(node) {
                affected(&mut em.arena, address, size, epoch)
            } else {
                false
            };
            let mut ahead = future(em, node);
            let (kids, len) = em.arena.children_of(node);
            for i in 0..len {
                let (ch, ca) = contains(em, kids[i], affected, future, state_map);
                hit |= ch;
                ahead |= ca;
            }
            state_map.insert(node, (hit, ahead));
            (hit, ahead)
        }

        let mut lines = Vec::new();
        fn visit<'a, 'b, F, G>(
            em: &mut StatementEmitter<'a, 'b>,
            node: ExprId,
            affected: &mut F,
            future: &G,
            state_map: &mut HashMap<ExprId, (bool, bool)>,
            lines: &mut Vec<String>,
        ) -> Result<(), String>
        where
            F: FnMut(&mut ExprArena, ExprId, u8, u32) -> bool,
            G: Fn(&StatementEmitter<'a, 'b>, ExprId) -> bool,
        {
            if em.replaced.contains_key(&node) {
                return Ok(());
            }
            let (hit, ahead) = contains(em, node, affected, future, state_map);
            if !hit {
                return Ok(());
            }
            if !ahead {
                em.counter += 1;
                let tname = format!("t{}", em.counter);
                let applied = em.apply_repl(node);
                let rendered = render_cpp(&mut em.arena, em.typing.as_deref_mut(), applied)?;
                lines.push(format!("const u64 {} = {};", tname, rendered));
                let t_expr = em.arena.temp(tname);
                em.replaced.insert(node, t_expr);
                return Ok(());
            }
            let (kids, len) = em.arena.children_of(node);
            for i in 0..len {
                visit(em, kids[i], affected, future, state_map, lines)?;
            }
            Ok(())
        }

        for &expr in later {
            visit(self, expr, &mut affected, &future, &mut state_map, &mut lines)?;
        }
        Ok(lines)
    }

    fn maximal_in_loop(
        &self,
        later: &[ExprId],
        head_epoch: u32,
        after_epoch: u32,
    ) -> Vec<ExprId> {
        let mut state_map: HashMap<ExprId, (bool, bool)> = HashMap::new();
        fn contains(
            arena: &ExprArena,
            replaced: &HashMap<ExprId, ExprId>,
            node: ExprId,
            head_epoch: u32,
            after_epoch: u32,
            state_map: &mut HashMap<ExprId, (bool, bool)>,
        ) -> (bool, bool) {
            if replaced.contains_key(&node) { return (false, false); }
            if let Some(&st) = state_map.get(&node) { return st; }
            let mut hit = matches!(arena.kind(node), ExprKind::Load { epoch, .. } if *epoch >= head_epoch && *epoch < after_epoch);
            let mut ahead = beyond_static(arena, node, after_epoch.saturating_sub(1));
            let (kids, len) = arena.children_of(node);
            for i in 0..len {
                let (ch, ca) = contains(arena, replaced, kids[i], head_epoch, after_epoch, state_map);
                hit |= ch;
                ahead |= ca;
            }
            state_map.insert(node, (hit, ahead));
            (hit, ahead)
        }
        let mut found = Vec::new();
        let mut seen = HashSet::new();
        fn visit(
            arena: &ExprArena,
            replaced: &HashMap<ExprId, ExprId>,
            node: ExprId,
            head_epoch: u32,
            after_epoch: u32,
            state_map: &mut HashMap<ExprId, (bool, bool)>,
            seen: &mut HashSet<ExprId>,
            found: &mut Vec<ExprId>,
        ) {
            let (hit, ahead) = contains(arena, replaced, node, head_epoch, after_epoch, state_map);
            if !hit || seen.contains(&node) { return; }
            if !ahead {
                seen.insert(node);
                found.push(node);
                return;
            }
            let (kids, len) = arena.children_of(node);
            for i in 0..len {
                visit(arena, replaced, kids[i], head_epoch, after_epoch, state_map, seen, found);
            }
        }
        for &expr in later {
            visit(&self.arena, &self.replaced, expr, head_epoch, after_epoch, &mut state_map, &mut seen, &mut found);
        }
        found
    }

    fn block(&mut self, stmts: &[Stmt], mut epoch: u32) -> Result<Vec<String>, String> {
        let mut lines = Vec::new();
        for (pos, stmt) in stmts.iter().enumerate() {
            let rest = &stmts[pos + 1..];
            let mut later = Vec::new();
            tree_expressions(rest, &mut later);
            let mut brks = HashSet::new();
            breaks_in(rest, &mut brks);
            for lid in brks {
                if let Some(caps) = self.exit_captures.get(&lid) {
                    for &(node, _) in caps {
                        later.push(node);
                    }
                }
            }

            match stmt {
                Stmt::Store(st) => {
                    let st_addr = st.address;
                    let st_size = st.size;
                    let cur_ep = epoch;
                    let cap = self.capture_exprs(
                        &later,
                        |arena, laddr, lsize, lepoch| {
                            lepoch <= cur_ep && relation(arena, st_addr, st_size, laddr, lsize) != Relation::Disjoint
                        },
                        |em, node| em.beyond(node, cur_ep),
                    )?;
                    lines.extend(cap);
                    lines.extend(self.emit_store(*st)?);
                }
                Stmt::Call(call) => {
                    let cidx = call.index;
                    let cap = self.capture_exprs(
                        &later,
                        |_arena, _laddr, _lsize, lepoch| lepoch < cidx,
                        |em, node| em.beyond(node, cidx.saturating_sub(1)),
                    )?;
                    lines.extend(cap);
                    lines.push(self.emit_call(call, &later)?);
                    epoch = cidx;
                }
                Stmt::Barrier(bidx) => {
                    epoch = *bidx;
                }
                Stmt::Loop(lp) => {
                    lines.extend(self.emit_loop(lp, &later, epoch)?);
                    epoch = lp.after_epoch;
                }
                Stmt::Continue(lid, assigns) => {
                    lines.extend(self.emit_continue(*lid, assigns)?);
                }
                Stmt::Break(lid, exit_idx) => {
                    let caps = self.exit_captures.get(lid).cloned().unwrap_or_default();
                    let exits_count = self.loops_exits.get(lid).copied().unwrap_or(0);
                    for (node, name) in caps {
                        if self.beyond(node, epoch) {
                            if exits_count > 1 {
                                continue;
                            }
                            return Err("uses a value after a loop that its exit did not read".into());
                        }
                        let app = self.apply_repl(node);
                        let rendered = render_cpp(&mut self.arena, self.typing.as_deref_mut(), app)?;
                        lines.push(format!("{} = {};", name, rendered));
                    }
                    if exits_count > 1 {
                        lines.push(format!("l{}_exit = {};", lid, exit_idx));
                    }
                    lines.push("break;".to_string());
                }
                Stmt::Unreachable => continue,
                Stmt::Trap(addr) => {
                    lines.push(format!("TrapAt(0x{:08X}u);", addr));
                    lines.push(if self.is_void { "return;" } else { "return 0;" }.to_string());
                }
                Stmt::If { cond, then_branch, else_branch } => {
                    let app = self.apply_repl(*cond);
                    let ctext = render_cpp(&mut self.arena, self.typing.as_deref_mut(), app)?;
                    lines.push(format!("if ({}) {{", ctext));
                    let outer = self.replaced.clone();
                    for line in self.block(then_branch, epoch)? {
                        lines.push(format!("    {}", line));
                    }
                    self.replaced = outer.clone();
                    lines.push("} else {".to_string());
                    for line in self.block(else_branch, epoch)? {
                        lines.push(format!("    {}", line));
                    }
                    self.replaced = outer;
                    lines.push("}".to_string());
                }
                Stmt::Return(expr_opt) => {
                    if self.frame_sz != 0 {
                        lines.push(format!("StackLeave(0x{:X});", self.frame_sz));
                    }
                    if self.is_void || expr_opt.is_none() {
                        lines.push("return;".to_string());
                    } else {
                        let app = self.apply_repl(expr_opt.unwrap());
                        let r = render_result(&mut self.arena, self.typing.as_deref_mut(), app)?;
                        lines.push(format!("return {};", r));
                    }
                }
            }
        }
        Ok(lines)
    }

    fn emit_loop(&mut self, lp: &Loop, later: &[ExprId], epoch: u32) -> Result<Vec<String>, String> {
        self.loops_exits.insert(lp.id, lp.exits);
        let mut lines = self.capture_exprs(
            later,
            |_arena, _laddr, _lsize, lepoch| lepoch <= epoch,
            |em, node| em.beyond(node, epoch),
        )?;
        let mut body_calls_set = HashSet::new();
        calls_in(&lp.body, &mut body_calls_set);
        let mut body_calls: Vec<u32> = body_calls_set.into_iter().collect();
        body_calls.sort_unstable();
        for index in body_calls {
            if later.iter().any(|&e| mentions_call(&self.arena, e, index, Some(FLOAT_RESULT))) {
                return Err("uses the float result of a call in a loop".into());
            }
            if self.hoisted.insert(index) {
                lines.push(format!("u64 r{} = 0;", index));
            }
        }

        let mut captures = Vec::new();
        if writes_memory(&lp.body) {
            for node in self.maximal_in_loop(later, lp.head_epoch, lp.after_epoch) {
                let name = format!("l{}_out{}", lp.id, captures.len());
                self.declared.push(name.clone());
                captures.push((node, name));
            }
        }
        self.exit_captures.insert(lp.id, captures.clone());

        let init_map: HashMap<u16, ExprId> = lp.init.iter().copied().collect();
        for &reg in &lp.carried {
            let value = if let Some(&e) = init_map.get(&reg) {
                let app = self.apply_repl(e);
                render_cpp(&mut self.arena, self.typing.as_deref_mut(), app)?
            } else {
                "0".to_string()
            };
            let name = format!("l{}_{}", lp.id, register_name(reg));
            if !self.declared.contains(&name) {
                self.declared.push(name.clone());
            }
            lines.push(format!("{} = {};", name, value));
        }
        if lp.exits > 1 {
            let name = format!("l{}_exit", lp.id);
            if !self.declared.contains(&name) {
                self.declared.push(name.clone());
            }
            lines.push(format!("{} = 0;", name));
        }
        lines.push("for (;;) {".to_string());
        let outer = self.replaced.clone();
        self.active.push(lp.id);
        for line in self.block(&lp.body, lp.head_epoch)? {
            lines.push(format!("    {}", line));
        }
        self.active.pop();
        self.replaced = outer;
        for (node, name) in captures {
            let t = self.arena.temp(name);
            self.replaced.insert(node, t);
        }
        lines.push("}".to_string());
        Ok(lines)
    }

    fn emit_continue(&mut self, loop_id: u32, assignments: &[(u16, ExprId)]) -> Result<Vec<String>, String> {
        let mut changed = Vec::new();
        for &(reg, expr) in assignments {
            if !matches!(self.arena.kind(expr), ExprKind::Var { loop_id: l, register: r } if *l == loop_id && *r == reg) {
                changed.push((reg, expr));
            }
        }
        if changed.is_empty() {
            return Ok(vec!["continue;".to_string()]);
        }
        let mut inner = Vec::with_capacity(changed.len() * 2);
        for &(reg, expr) in &changed {
            let app = self.apply_repl(expr);
            let rendered = render_cpp(&mut self.arena, self.typing.as_deref_mut(), app)?;
            inner.push(format!("const u64 l{}_next_{} = {};", loop_id, register_name(reg), rendered));
        }
        for &(reg, _) in &changed {
            let rname = register_name(reg);
            inner.push(format!("l{}_{} = l{}_next_{};", loop_id, rname, loop_id, rname));
        }
        let mut out = Vec::with_capacity(inner.len() + 3);
        out.push("{".to_string());
        for line in inner {
            out.push(format!("    {}", line));
        }
        out.push("    continue;".to_string());
        out.push("}".to_string());
        Ok(out)
    }

    fn emit_store(&mut self, st: Store) -> Result<Vec<String>, String> {
        let addr = self.apply_repl(st.address);
        let val = self.apply_repl(st.value);
        let moved = Store { address: addr, value: val, size: st.size };
        let value = store_value(&mut self.arena, self.typing.as_deref_mut(), moved)?;
        let target = self.typing.as_ref().and_then(|t| t.store_target(&mut self.arena, moved));
        if let Some(acc) = target {
            let line = self.typing.as_deref_mut().unwrap().write(
                &mut self.arena, None, acc.base, &acc.path, acc.local, &value, &WriteIndex::Val(&acc.index),
            )?;
            return Ok(vec![line]);
        }
        let Some(writer) = writer_name(st.size) else {
            return Err(format!("no writer for {}-byte store", st.size));
        };
        let a_str = render_cpp(&mut self.arena, self.typing.as_deref_mut(), addr)?;
        Ok(vec![format!("{}({}, {});", writer, a_str, value)])
    }

    fn v0_expr(&mut self, v0: ExprId) -> ExprId {
        if self.v0_declared {
            return v0;
        }
        let mut subs = [None; 17];
        subs[V0_IN as usize] = Some(self.arena.c(0));
        let mut memo = HashMap::new();
        self.arena.substitute(v0, &subs, &mut memo)
    }

    fn emit_call(&mut self, call: &Call, later: &[ExprId]) -> Result<String, String> {
        let mut passed: HashMap<u8, ExprId> = call.arguments.iter().copied().collect();
        if let Some(ptr) = call.pointer {
            let last = passed.keys().copied().max().map(|m| m as i32).unwrap_or(-1);
            let app_ptr = self.apply_repl(ptr);
            let mut arg_strs = vec![render_cpp(&mut self.arena, self.typing.as_deref_mut(), app_ptr)?];
            for idx in 0..=last {
                let s = if let Some(&e) = passed.get(&(idx as u8)) {
                    let app = self.apply_repl(e);
                    render_cpp(&mut self.arena, self.typing.as_deref_mut(), app)?
                } else {
                    "0".to_string()
                };
                arg_strs.push(s);
            }
            let text = format!("CallPointer({})", arg_strs.join(", "));
            if later.iter().any(|&e| mentions_call(&self.arena, e, call.index, Some(FLOAT_RESULT))) {
                return Err("uses the float result of a call through a pointer".into());
            }
            if self.hoisted.contains(&call.index) {
                return Ok(format!("r{} = {};", call.index, text));
            }
            if !later.iter().any(|&e| mentions_call(&self.arena, e, call.index, None)) {
                return Ok(format!("{};", text));
            }
            return Ok(format!("const u64 r{} = {};", call.index, text));
        }

        let target = call.target as u32;
        let sig = self.state.signatures.get(&target).cloned();
        let (indices, returns_value, float_callee) = if let Some((ret_ty, sig_indices)) = sig {
            if sig_indices.contains(&V0_IN) {
                if let Some(v0) = call.v0 {
                    let v0e = self.v0_expr(v0);
                    passed.insert(V0_IN, v0e);
                }
            }
            if sig_indices.iter().any(|i| !passed.contains_key(i)) {
                return Err("callee declares an argument the call does not pass".into());
            }
            (sig_indices, ret_ty != "void", ret_ty == "u32")
        } else {
            let mut ind: Vec<u8> = call.arguments.iter().map(|&(i, _)| i).collect();
            self.state.externs.insert(target, ind.clone());
            if let Some(v0) = call.v0 {
                if later.iter().any(|&e| mentions_call(&self.arena, e, call.index, Some(2))) {
                    self.state.v0_externs.insert(target);
                    let v0e = self.v0_expr(v0);
                    passed.insert(V0_IN, v0e);
                    ind.push(V0_IN);
                }
            }
            (ind, true, false)
        };

        let mut arg_strs = Vec::with_capacity(indices.len());
        for &idx in &indices {
            let app = self.apply_repl(passed[&idx]);
            arg_strs.push(render_cpp(&mut self.arena, self.typing.as_deref_mut(), app)?);
        }
        let text = format!("func_{:08X}({})", target, arg_strs.join(", "));
        let used = later.iter().any(|&e| mentions_call(&self.arena, e, call.index, Some(2)));
        let has_sig = self.state.signatures.contains_key(&target);

        if used && float_callee {
            return Err("uses $v0 after calling a function that returns a float".into());
        }
        if later.iter().any(|&e| mentions_call(&self.arena, e, call.index, Some(FLOAT_RESULT))) {
            if used {
                return Err("uses both the integer and the float result of a call".into());
            }
            if has_sig && !float_callee {
                return Err("uses the float result of a derived function".into());
            }
            if self.hoisted.contains(&call.index) {
                return Err("uses the float result of a call in a loop".into());
            }
            if self.state.integer_externs.contains(&target) {
                return Err("a callee's result is used as an integer and as a float".into());
            }
            self.state.float_externs.insert(target);
            return Ok(format!("const u32 rf{} = {};", call.index, text));
        }
        if !has_sig && (used || self.hoisted.contains(&call.index)) {
            if self.state.float_externs.contains(&target) {
                return Err("a callee's result is used as an integer and as a float".into());
            }
            self.state.integer_externs.insert(target);
        }
        if used && !returns_value {
            return Err("uses the result of a call to a void function".into());
        }
        if !used && !(self.hoisted.contains(&call.index) && returns_value) {
            return Ok(format!("{};", text));
        }
        if self.hoisted.contains(&call.index) {
            return Ok(format!("r{} = {};", call.index, text));
        }
        Ok(format!("const u64 r{} = {};", call.index, text))
    }
}

fn render_body<'a>(
    derivation: &PathDerivation,
    mut typing: Option<&mut Typing<'a>>,
    state: &mut EmitState,
) -> Result<Vec<String>, String> {
    if derivation.sequential() {
        let mut emitter = StatementEmitter::new(derivation, typing, state)?;
        return emitter.render();
    }
    let mut arena = derivation.arena.clone();
    if derivation.is_straight_line() {
        return render_path_body(&mut arena, typing, &derivation.paths[0], "", true);
    }
    let mut lines = Vec::new();
    let last_idx = derivation.paths.len() - 1;
    for (idx, path) in derivation.paths[..last_idx].iter().enumerate() {
        let mut cond_parts = Vec::with_capacity(path.conditions.len());
        for &pred in &path.conditions {
            let s = render_cpp(&mut arena, typing.as_deref_mut(), pred)?;
            cond_parts.push(format!("({})", s));
        }
        lines.push(format!("if ({}) {{", cond_parts.join(" && ")));
        let prefix = format!("p{}_", idx);
        for line in render_path_body(&mut arena, typing.as_deref_mut(), path, &prefix, false)? {
            lines.push(format!("    {}", line));
        }
        lines.push("}".to_string());
    }
    lines.extend(render_path_body(&mut arena, typing, &derivation.paths[last_idx], "end_", true)?);
    Ok(lines)
}

/// Render a one-line summary for top derivations display (untyped).
pub fn render_summary(derivation: &PathDerivation, layout: Layout) -> Option<String> {
    let mut state = EmitState {
        signatures: HashMap::new(),
        externs: BTreeMap::new(),
        float_externs: HashSet::new(),
        integer_externs: HashSet::new(),
        v0_externs: HashSet::new(),
        layout,
    };
    let lines = render_body(derivation, None, &mut state).ok()?;
    let summary: String = lines
        .into_iter()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.starts_with("/*") && !l.starts_with("memory as"))
        .collect::<Vec<_>>()
        .join(" ");
    Some(summary.chars().take(96).collect())
}

struct SignatureInfo {
    return_type: &'static str,
    params: String,
    indices: Vec<u8>,
    roots: HashSet<usize>,
}

fn signature_of(
    func_addr: u32,
    derivation: &PathDerivation,
    catalog: Option<&Catalog>,
) -> SignatureInfo {
    let mask = derivation.derivation_args_mask();
    let mut indices = Vec::new();
    for i in 0..=V0_IN {
        if (mask >> i) & 1 != 0 {
            indices.push(i);
        }
    }
    let mut params = Vec::with_capacity(indices.len());
    let mut roots = HashSet::new();
    for &idx in &indices {
        let root = if idx < FLOAT_ARG_BASE {
            catalog.and_then(|c| c.slot(func_addr, idx))
        } else {
            None
        };
        if let Some(r) = root {
            roots.insert(r);
            params.push(format!("{} {}", catalog.unwrap().names[&r], arg_name(idx)));
        } else {
            params.push(format!("u64 {}", arg_name(idx)));
        }
    }
    let return_type = if derivation.is_void() {
        "void"
    } else if derivation.returns_float {
        "u32"
    } else {
        "s32"
    };
    let params_str = if params.is_empty() { "void".to_string() } else { params.join(", ") };
    SignatureInfo { return_type, params: params_str, indices, roots }
}

/// Exact port of derive.check_signatures(text).
fn check_signatures(chunks: &[(u32, &str, &str, &[String])]) -> Result<(), String> {
    let mut problems = Vec::new();
    for &(addr, ret_ty, params, body_lines) in chunks {
        if ret_ty != "s32" && ret_ty != "void" {
            continue;
        }
        let declared = extract_arg_tokens(params);
        let mut used = HashSet::new();
        for line in body_lines {
            for tok in extract_arg_tokens(line) {
                used.insert(tok);
            }
        }
        let mut missing: Vec<String> = used.into_iter().filter(|t| !declared.contains(t)).collect();
        if !missing.is_empty() {
            missing.sort();
            problems.push(format!("func_{:08X} uses undeclared {}", addr, missing.join(", ")));
        }
    }
    if !problems.is_empty() {
        return Err(format!("refusing to write generated source:\n  {}", problems.join("\n  ")));
    }
    Ok(())
}

fn extract_arg_tokens(s: &str) -> HashSet<String> {
    let mut found = HashSet::new();
    let bytes = s.as_bytes();
    let n = bytes.len();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut i = 0;
    while i < n {
        if is_word(bytes[i]) {
            let start = i;
            while i < n && is_word(bytes[i]) {
                i += 1;
            }
            let tok = &s[start..i];
            let rest = tok.strip_prefix("farg").or_else(|| tok.strip_prefix("arg"));
            if let Some(digits) = rest {
                if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                    found.insert(tok.to_string());
                }
            }
        } else {
            i += 1;
        }
    }
    found
}

pub struct EmitResult {
    pub emitted_addrs: Vec<u32>,
    pub not_emitted: HashMap<u32, String>,
}

/// Exact port of derive.emit(verified, out_dir, source_name, catalog).
pub fn emit(
    verified: &[VerifiedFunc],
    out_dir: &str,
    source_name: &str,
    catalog: Option<&Catalog>,
    layout: Layout,
    verbose: bool,
) -> Result<EmitResult, String> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let acc_path = FsPath::new(out_dir).join("accessors.cpp");

    let mut sorted_verified: Vec<&VerifiedFunc> = verified.iter().collect();
    sorted_verified.sort_unstable_by_key(|v| v.func.addr);

    let mut emitted: Vec<&VerifiedFunc> = sorted_verified.clone();
    let mut excluded: HashSet<u32> = HashSet::new();
    let mut not_emitted: HashMap<u32, String> = HashMap::new();
    let mut why_dropped: HashMap<String, usize> = HashMap::new();
    let mut retries = 0usize;

    let mut state = EmitState {
        signatures: HashMap::new(),
        externs: BTreeMap::new(),
        float_externs: HashSet::new(),
        integer_externs: HashSet::new(),
        v0_externs: HashSet::new(),
        layout,
    };

    let (
        final_headers,
        final_chunks,
        final_used_types,
        final_used_globals,
        final_used_objects,
        final_used_global_arrays,
    ) = loop {
        state.signatures.clear();
        state.externs.clear();
        state.float_externs.clear();
        state.integer_externs.clear();
        state.v0_externs.clear();

        let mut headers: HashMap<u32, SignatureInfo> = HashMap::with_capacity(emitted.len());
        for vf in &emitted {
            let sig = signature_of(vf.func.addr, &vf.derivation, catalog);
            state.signatures.insert(vf.func.addr, (sig.return_type, sig.indices.clone()));
            headers.insert(vf.func.addr, sig);
        }

        let mut used_types: HashSet<usize> = HashSet::new();
        let mut used_globals: HashSet<i64> = HashSet::new();
        let mut used_objects: HashSet<(i64, usize)> = HashSet::new();
        let mut used_global_arrays: HashSet<i64> = HashSet::new();
        let mut chunks: Vec<(u32, Vec<String>, Vec<String>)> = Vec::with_capacity(emitted.len());
        let mut dropped: Vec<u32> = Vec::new();

        for vf in &emitted {
            let addr = vf.func.addr;
            let sig = &headers[&addr];
            let mut typing_opt = catalog.map(|c| {
                let mut t = Typing::new(c, addr, layout);
                t.used.extend(&sig.roots);
                t
            });
            match render_body(&vf.derivation, typing_opt.as_mut(), &mut state) {
                Ok(body_lines) => {
                    if let Some(t) = typing_opt {
                        used_types.extend(t.used);
                        used_globals.extend(t.used_globals);
                        used_objects.extend(t.used_objects);
                        used_global_arrays.extend(t.used_global_arrays);
                    }
                    let note = if vf.strong {
                        format!("differential-tested over {} argument sets", vf.tested)
                    } else {
                        "argument-independent: derived, test near-vacuous".to_string()
                    };
                    let float_note = if sig.return_type == "u32" {
                        "; returns a float, as its bits"
                    } else {
                        ""
                    };
                    let header_lines = vec![
                        format!("/* 0x{:08X}  {} caller(s)  {}{} */", addr, vf.func.callers_count, note, float_note),
                        format!("{} func_{:08X}({}) {{", sig.return_type, addr, sig.params),
                    ];
                    chunks.push((addr, header_lines, body_lines));
                }
                Err(exc) => {
                    not_emitted.insert(addr, format!("not emitted: {}", exc));
                    let cat = blank_numbers(&exc);
                    *why_dropped.entry(cat).or_insert(0) += 1;
                    dropped.push(addr);
                }
            }
        }

        if !dropped.is_empty() {
            for a in dropped {
                excluded.insert(a);
            }
            emitted.retain(|vf| !excluded.contains(&vf.func.addr));
            continue;
        }

        // Try readmitting excluded functions against final signatures (up to 4 retries)
        let mut back = Vec::new();
        if retries < 4 && !excluded.is_empty() {
            for vf in &sorted_verified {
                if !excluded.contains(&vf.func.addr) {
                    continue;
                }
                let mut probe_state = EmitState {
                    signatures: state.signatures.clone(),
                    externs: state.externs.clone(),
                    float_externs: state.float_externs.clone(),
                    integer_externs: state.integer_externs.clone(),
                    v0_externs: state.v0_externs.clone(),
                    layout,
                };
                let mut typing_opt = catalog.map(|c| Typing::new(c, vf.func.addr, layout));
                if render_body(&vf.derivation, typing_opt.as_mut(), &mut probe_state).is_ok() {
                    back.push(vf.func.addr);
                }
            }
        }
        if back.is_empty() {
            break (
                headers,
                chunks,
                used_types,
                used_globals,
                used_objects,
                used_global_arrays,
            );
        }
        retries += 1;
        for a in back {
            excluded.remove(&a);
        }
        emitted = sorted_verified
            .iter()
            .copied()
            .filter(|vf| !excluded.contains(&vf.func.addr))
            .collect();
    };

    for vf in &emitted {
        not_emitted.remove(&vf.func.addr);
    }

    if verbose {
        let mut reasons_sorted: Vec<(String, usize)> = why_dropped.into_iter().collect();
        reasons_sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (reason, count) in reasons_sorted.into_iter().take(8) {
            println!("  not emitted: {:5}  {}", count, reason);
        }
    }

    // Check signatures before writing
    let sig_check_list: Vec<(u32, &str, &str, &[String])> = final_chunks
        .iter()
        .map(|(addr, _, body)| {
            let h = &final_headers[addr];
            (*addr, h.return_type, h.params.as_str(), body.as_slice())
        })
        .collect();
    check_signatures(&sig_check_list)?;

    // Assemble accessors.cpp
    let mut out = String::with_capacity(final_chunks.len() * 256);
    out.push_str("/*\n");
    out.push_str(" * Derived accessor functions - GENERATED, do not edit by hand.\n");
    out.push_str(" *\n");
    out.push_str(&format!(" * Produced by engine/tools/derive.py from {}.\n", source_name));
    out.push_str(" * Each function was symbolically derived from the original machine code and\n");
    out.push_str(" * then differential-tested against it in the R5900 interpreter; only\n");
    out.push_str(" * derivations that agreed on every argument set appear here.\n");
    out.push_str(" *\n");
    out.push_str(" * Pointer arguments are typed with the struct types recovered in types.h, so\n");
    out.push_str(" * field reads and writes go through named accessors; anything the recovery\n");
    out.push_str(" * could not place stays a plain Read or Write helper call on the address. The\n");
    out.push_str(" * compiled form of every function is run against the original as well.\n");
    out.push_str(" *\n");
    out.push_str(" * The names are placeholders. The behaviour is verified, but what each\n");
    out.push_str(" * function and field is *for* has not been worked out, and a descriptive\n");
    out.push_str(" * name invented now would read as a finding later.\n");
    out.push_str(" *\n");
    out.push_str(" * Regenerate with:\n");
    out.push_str(" *     python engine/tools/derive.py --emit --csv\n");
    out.push_str(" */\n\n");
    out.push_str("#include \"ps2rt/generated.h\"\n");
    if catalog.is_some() {
        out.push_str("#include \"types.h\"\n");
    }
    out.push_str("\n/* Every value here is a u64 register image, so narrowing one to a u32 address\n");
    out.push_str("   or float word is the intended truncation, not an accident; MSVC warns about\n");
    out.push_str("   each of the thousands of them. */\n");
    out.push_str("#ifdef _MSC_VER\n#pragma warning(disable : 4244)\n#endif\n\n");
    out.push_str("namespace generated {\n\n");
    out.push_str("/* Every emitted function, so they can call one another in any order. */\n");
    for vf in &emitted {
        let h = &final_headers[&vf.func.addr];
        out.push_str(&format!("{} func_{:08X}({});\n", h.return_type, vf.func.addr, h.params));
    }
    out.push('\n');

    if !state.externs.is_empty() {
        out.push_str("/* Functions not derived yet. The code above calls them as the original\n");
        out.push_str("   did; a port links them to their eventual reconstructions, and the\n");
        out.push_str("   compiled check links them to the original machine code. */\n");
        for (&addr, indices) in &state.externs {
            let mut params = indices
                .iter()
                .map(|&i| format!("u64 {}", arg_name(i)))
                .collect::<Vec<_>>()
                .join(", ");
            if state.v0_externs.contains(&addr) {
                if !params.is_empty() {
                    params.push_str(", ");
                }
                params.push_str("u64 v0 = 0");
            }
            if params.is_empty() {
                params = "void".to_string();
            }
            if state.float_externs.contains(&addr) {
                out.push_str(&format!(
                    "u32 func_{:08X}({});  /* not yet derived; returns a float, as its bits */\n",
                    addr, params
                ));
            } else {
                out.push_str(&format!("u64 func_{:08X}({});  /* not yet derived */\n", addr, params));
            }
        }
        out.push('\n');
    }

    for (_addr, header_lines, body_lines) in &final_chunks {
        for l in header_lines {
            out.push_str(l);
            out.push('\n');
        }
        for l in body_lines {
            out.push_str("    ");
            out.push_str(l);
            out.push('\n');
        }
        out.push_str("}\n\n");
    }
    out.push_str("}  // namespace generated\n");

    fs::write(&acc_path, &out).map_err(|e| e.to_string())?;

    let types_path = FsPath::new(out_dir).join("types.h");
    let _types_count = if let Some(cat) = catalog {
        let htext = typed::header(
            cat,
            &final_used_types,
            source_name,
            &final_used_globals,
            &final_used_objects,
            &final_used_global_arrays,
        );
        fs::write(&types_path, &htext).map_err(|e| e.to_string())?;
        if verbose {
            println!("wrote {} ({} recovered types)", types_path.display(), final_used_types.len());
        }
        final_used_types.len()
    } else {
        if types_path.exists() {
            let _ = fs::remove_file(&types_path);
        }
        0
    };

    if verbose {
        println!(
            "wrote {} ({} functions, signature self-check passed)",
            acc_path.display(),
            emitted.len()
        );
    }

    Ok(EmitResult {
        emitted_addrs: emitted.iter().map(|v| v.func.addr).collect(),
        not_emitted,
    })
}
