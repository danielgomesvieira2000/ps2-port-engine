//! Struct-typed expression rendering, derived type evidence, and types.h generation,
//! matching ps2decomp/typed.py exactly.

use std::collections::{BTreeSet, HashSet};

use crate::collect::VerifiedFunc;
use crate::expr::{
    arg_name, reader_name, writer_name, BinOp, ExprArena, ExprId, ExprKind, RenderHooks,
};
use crate::model::Layout;
use crate::paths::{split_address, PathDerivation, Store};
use crate::structs::{offset_name, Catalog, FieldUse, Term, TypeGraph, UseKind};

const MAX_STRIDE: u64 = 0x10000;

fn hex_offset(value: i64, signed: bool) -> String {
    let text = format!("0x{:X}", value.unsigned_abs());
    if value < 0 {
        format!("-{}", text)
    } else if signed {
        format!("+{}", text)
    } else {
        text
    }
}

fn value_type_name(size: u8, signed: bool) -> &'static str {
    match (size, signed) {
        (1, true) => "s8", (1, false) => "u8",
        (2, true) => "s16", (2, false) => "u16",
        (4, true) => "s32", (4, false) => "u32",
        (8, false) => "u64",
        _ => "u64",
    }
}

#[inline]
fn signed_offset(offset: u32) -> i64 {
    offset as i32 as i64
}

pub fn global_name(address: i64) -> String {
    format!("g_{:08X}", address as u32)
}

pub fn object_name(address: i64) -> String {
    format!("g_{:08X}_obj", address as u32)
}

pub fn embedded_accessor(offset: i64) -> String {
    format!("e_{}", offset_name(offset))
}

pub fn accessor(offset: i64) -> String {
    format!("f_{}", offset_name(offset))
}

fn sum_terms(arena: &ExprArena, expr: ExprId, out: &mut Vec<ExprId>) {
    if let ExprKind::Binary { op: BinOp::Add, left, right } = *arena.kind(expr) {
        sum_terms(arena, left, out);
        sum_terms(arena, right, out);
    } else {
        out.push(expr);
    }
}

fn combine(
    arena: &ExprArena,
    a: (u64, Option<ExprId>, u64),
    b: (u64, Option<ExprId>, u64),
    sign: i64,
) -> Option<(u64, Option<ExprId>, u64)> {
    if let (Some(aa), Some(ba)) = (a.1, b.1) {
        if !arena.eq_expr(aa, ba) {
            return None;
        }
    }
    let coeff = if sign >= 0 { a.0.wrapping_add(b.0) } else { a.0.wrapping_sub(b.0) };
    let constant = if sign >= 0 { a.2.wrapping_add(b.2) } else { a.2.wrapping_sub(b.2) };
    Some((coeff, a.1.or(b.1), constant))
}

pub fn linear(arena: &ExprArena, expr: ExprId) -> Option<(u64, Option<ExprId>, u64)> {
    match *arena.kind(expr) {
        ExprKind::Const(v) => Some((0, None, v)),
        ExprKind::Binary { op: BinOp::Add | BinOp::Sub, left, right } => {
            let l = linear(arena, left)?;
            let r = linear(arena, right)?;
            let sign = if matches!(arena.kind(expr), ExprKind::Binary { op: BinOp::Add, .. }) { 1 } else { -1 };
            combine(arena, l, r, sign)
        }
        ExprKind::Binary { op: op @ (BinOp::Shl | BinOp::Dshl), left, right } => {
            if let ExprKind::Const(rv) = *arena.kind(right) {
                let inner = linear(arena, left)?;
                let shift = (rv & if op == BinOp::Shl { 31 } else { 63 }) as u32;
                let factor = 1u64.wrapping_shl(shift);
                return Some((inner.0.wrapping_mul(factor), inner.1, inner.2.wrapping_mul(factor)));
            }
            Some((1, Some(expr), 0))
        }
        ExprKind::Binary { op: BinOp::Mul, left, right } => {
            let (cv, other) = if let ExprKind::Const(v) = *arena.kind(right) {
                (v, left)
            } else if let ExprKind::Const(v) = *arena.kind(left) {
                (v, right)
            } else {
                return Some((1, Some(expr), 0));
            };
            let inner = linear(arena, other)?;
            Some((inner.0.wrapping_mul(cv), inner.1, inner.2.wrapping_mul(cv)))
        }
        _ => Some((1, Some(expr), 0)),
    }
}

#[derive(Clone, Debug)]
pub enum IndexVal {
    None,
    Const(i64),
    Expr(ExprId),
}

#[derive(Clone, Debug)]
pub struct AccessInfo {
    pub base: Option<ExprId>,
    pub path: Vec<(i64, usize)>,
    pub owner: usize,
    pub local: i64,
    pub index: IndexVal,
}

pub struct Typing<'a> {
    pub catalog: &'a Catalog,
    pub function: u32,
    pub layout: Layout,
    pub used: HashSet<usize>,
    pub used_globals: HashSet<i64>,
    pub used_objects: HashSet<(i64, usize)>,
    pub used_global_arrays: HashSet<i64>,
}

impl<'a> Typing<'a> {
    pub fn new(catalog: &'a Catalog, function: u32, layout: Layout) -> Self {
        Typing {
            catalog,
            function,
            layout,
            used: HashSet::new(),
            used_globals: HashSet::new(),
            used_objects: HashSet::new(),
            used_global_arrays: HashSet::new(),
        }
    }

    pub fn type_of(&self, arena: &mut ExprArena, expr: ExprId) -> Option<usize> {
        match *arena.kind(expr) {
            ExprKind::Arg(idx) => self.catalog.slot(self.function, idx),
            ExprKind::Load { address, size, signed, .. } => {
                let acc = self.access(arena, address, size, signed)?;
                self.catalog.pointee(acc.owner, acc.local)
            }
            _ => None,
        }
    }

    pub fn decompose(
        &self,
        arena: &mut ExprArena,
        address: ExprId,
    ) -> Option<(Option<ExprId>, usize, i64, i64, ExprId)> {
        let addr_canon = arena.address_of(address);
        let mut terms = Vec::new();
        sum_terms(arena, addr_canon, &mut terms);

        let mut base: Option<ExprId> = None;
        let mut root: Option<usize> = self.catalog.globals;
        let mut rest = Vec::new();
        for &term in &terms {
            let typed_root = if matches!(arena.kind(term), ExprKind::Const(_)) {
                None
            } else {
                self.type_of(arena, term)
            };
            if typed_root.is_some() && base.is_none() {
                base = Some(term);
                root = typed_root;
            } else {
                rest.push(term);
            }
        }
        let root = root?;
        let mut form = (0u64, None, 0u64);
        for term in rest {
            let part = linear(arena, term)?;
            form = combine(arena, form, part, 1)?;
        }
        let (coeff, idx_opt, constant) = form;
        let index = idx_opt?;
        if !(1..=MAX_STRIDE).contains(&coeff) {
            return None;
        }
        let c32 = constant as u32;
        if base.is_none() && !(self.layout.image_start <= c32 && c32 < self.layout.image_end) {
            return None;
        }
        Some((base, root, signed_offset(c32), coeff as i64, index))
    }

    fn candidates(&self, arena: &mut ExprArena, address: ExprId) -> Vec<AccessInfo> {
        if let Some((base, root, offset, stride, index)) = self.decompose(arena, address) {
            if self.catalog.field(root, offset).is_some() {
                if let Some(arrs) = self.catalog.arrays(root) {
                    if arrs.get(&offset).map(|&(s, _)| s) == Some(stride) {
                        return vec![AccessInfo {
                            base,
                            path: Vec::new(),
                            owner: root,
                            local: offset,
                            index: IndexVal::Expr(index),
                        }];
                    }
                }
            }
            return Vec::new();
        }
        let (base, offset_u32) = split_address(arena, address);
        let root = match base {
            None => self.catalog.globals,
            Some(b) => self.type_of(arena, b),
        };
        let Some(root) = root else { return Vec::new() };
        let offset = signed_offset(offset_u32);
        let mut out = Vec::new();
        if let Some((start, idx)) = self.catalog.element(root, offset) {
            if self.catalog.field(root, start).is_some() {
                out.push(AccessInfo {
                    base,
                    path: Vec::new(),
                    owner: root,
                    local: start,
                    index: IndexVal::Const(idx),
                });
            }
        }
        for (path, owner, local) in self.catalog.candidates(root, offset) {
            out.push(AccessInfo { base, path, owner, local, index: IndexVal::None });
        }
        out
    }

    pub fn access(
        &self,
        arena: &mut ExprArena,
        address: ExprId,
        size: u8,
        signed: bool,
    ) -> Option<AccessInfo> {
        for cand in self.candidates(arena, address) {
            if self.catalog.read_flavour(cand.owner, cand.local) == Some((size, signed)) {
                return Some(cand);
            }
        }
        None
    }

    pub fn store_target(&self, arena: &mut ExprArena, store: Store) -> Option<AccessInfo> {
        for cand in self.candidates(arena, store.address) {
            if self.catalog.write_width(cand.owner, cand.local) == Some(store.size) {
                return Some(cand);
            }
        }
        None
    }

    pub fn object(
        &mut self,
        arena: &mut ExprArena,
        base: Option<ExprId>,
        path: &[(i64, usize)],
    ) -> Result<String, String> {
        let (mut text, slice) = if let Some(b) = base {
            (self.view(arena, b)?, path)
        } else {
            let (at, inner) = path[0];
            self.used.insert(inner);
            self.used_objects.insert((at, inner));
            (object_name(at), &path[1..])
        };
        for &(at, inner) in slice {
            self.used.insert(inner);
            text.push('.');
            text.push_str(&embedded_accessor(at));
            text.push_str("()");
        }
        Ok(text)
    }

    pub fn index_text(&mut self, arena: &mut ExprArena, index: &IndexVal) -> Result<String, String> {
        match index {
            IndexVal::None => Ok(String::new()),
            IndexVal::Const(n) => Ok(n.to_string()),
            IndexVal::Expr(e) => {
                let s = arena.simplify(*e);
                self.render_expr(arena, s)
            }
        }
    }

    pub fn read(
        &mut self,
        arena: &mut ExprArena,
        base: Option<ExprId>,
        path: &[(i64, usize)],
        local: i64,
        index: &IndexVal,
    ) -> Result<String, String> {
        let arguments = self.index_text(arena, index)?;
        if base.is_none() && path.is_empty() {
            if !matches!(index, IndexVal::None) {
                self.used_global_arrays.insert(local);
            } else {
                self.used_globals.insert(local);
            }
            return Ok(format!("{}({})", global_name(local), arguments));
        }
        let obj = self.object(arena, base, path)?;
        Ok(format!("{}.{}({})", obj, accessor(local), arguments))
    }

    pub fn write(
        &mut self,
        arena: &mut ExprArena,
        holder: Option<&str>,
        base: Option<ExprId>,
        path: &[(i64, usize)],
        local: i64,
        value: &str,
        index: &WriteIndex,
    ) -> Result<String, String> {
        let has_index = !matches!(index, WriteIndex::Val(IndexVal::None));
        let arguments = match index {
            WriteIndex::Val(IndexVal::None) => value.to_string(),
            WriteIndex::Captured(s) => format!("{}, {}", s, value),
            WriteIndex::Val(iv) => format!("{}, {}", self.index_text(arena, iv)?, value),
        };
        if base.is_none() && path.is_empty() {
            if has_index {
                self.used_global_arrays.insert(local);
            } else {
                self.used_globals.insert(local);
            }
            return Ok(format!("set_{}({});", global_name(local), arguments));
        }
        let obj = match holder {
            Some(h) => h.to_string(),
            None => self.object(arena, base, path)?,
        };
        Ok(format!("{}.set_{}({});", obj, accessor(local), arguments))
    }

    pub fn needs_capture(arena: &ExprArena, base: Option<ExprId>) -> bool {
        match base {
            Some(b) => !matches!(arena.kind(b), ExprKind::Arg(_)),
            None => false,
        }
    }

    pub fn view(&mut self, arena: &mut ExprArena, expr: ExprId) -> Result<String, String> {
        let root = self.type_of(arena, expr).ok_or_else(|| "untyped view".to_string())?;
        self.used.insert(root);
        if let ExprKind::Arg(idx) = *arena.kind(expr) {
            return Ok(arg_name(idx));
        }
        let ExprKind::Load { address, size, signed, .. } = *arena.kind(expr) else {
            return Err("unexpected view expr".into());
        };
        let acc = self.access(arena, address, size, signed).ok_or_else(|| "untyped load view".to_string())?;
        self.used.insert(acc.owner);
        self.read(arena, acc.base, &acc.path, acc.local, &acc.index)
    }

    pub fn type_name(&self, root: usize) -> &str {
        &self.catalog.names[&root]
    }

    pub fn render_expr(&mut self, arena: &mut ExprArena, id: ExprId) -> Result<String, String> {
        // Need mutable arena for type_of/access inside render_load, so we render using a tiny recursive helper
        // that holds both `&mut ExprArena` and `&mut Typing`.
        render_typed_expr(arena, self, id)
    }
}

pub enum WriteIndex<'a> {
    Captured(&'a str),
    Val(&'a IndexVal),
}

/// Render an expression with `Typing` hooks (needs `&mut ExprArena` because `Typing.decompose` calls `address_of`).
fn render_typed_expr(arena: &mut ExprArena, typing: &mut Typing, id: ExprId) -> Result<String, String> {
    // First ensure all sub-addresses are simplified/canonicalized so we can use `&ExprArena` in `render_with`?
    // Even cleaner: pre-simplify loads or pass a small adapter. Actually, `ExprArena::render_with` only needs
    // `&ExprArena` except `Typing::render_load` needs `address_of` on `Load.address`!
    // Pre-calling `address_of` on every Load address (and `simplify` on every Load) guarantees `address_of` is
    // already cached — OR we can simply render Load nodes directly using `render_with_mut`!
    // Wait: let's implement a thin wrapper that pre-resolves or does `TypingHooks` with a cloned/mutable arena?
    // Wait: in `render_cpp(expr)`, `simplify(expr)` was ALREADY called! And `simplify(Load(addr))` calls
    // `address_of(addr)`! Still, `decompose` may call `address_of` on inner Load addresses during `type_of`.
    // Let's write a small `ensure_simplified` pre-pass on loads, OR even better, let's check if we need
    // `&mut ExprArena` at all in `address_of`: we can write a pure read-only `split_address_ro` / `address_of`?
    // No, simplest & 100% exact: `render_with_typing` on `&mut ExprArena`! Wait: `ExprArena::render_with` is
    // already written cleanly — we only need `Typing::render_load` to have `&mut ExprArena`!
    // Let's pre-populate `AccessInfo` for every `Load` reachable from `id` in one tiny pass, then call
    // `arena.render_with(id, &mut hooks)` with ZERO cloning!
    let mut load_info: std::collections::HashMap<ExprId, (Option<AccessInfo>, Option<usize>)> =
        std::collections::HashMap::new();
    let mut stack = vec![id];
    let mut visited = HashSet::new();
    while let Some(node) = stack.pop() {
        if !visited.insert(node) { continue; }
        if let ExprKind::Load { address, size, signed, .. } = *arena.kind(node) {
            let acc = typing.access(arena, address, size, signed);
            let ty = acc.as_ref().and_then(|a| typing.catalog.pointee(a.owner, a.local));
            if let Some(ref a) = acc {
                if let IndexVal::Expr(ie) = a.index {
                    let sie = arena.simplify(ie);
                    stack.push(sie);
                }
                if let Some(b) = a.base {
                    stack.push(b);
                }
            }
            load_info.insert(node, (acc, ty));
        }
        let (kids, len) = arena.children_of(node);
        for i in 0..len {
            stack.push(kids[i]);
        }
    }

    // Also pre-simplify index expressions inside cached AccessInfos so we can render with `&ExprArena`!
    let mut resolved_loads: std::collections::HashMap<ExprId, (Option<AccessInfo>, Option<usize>)> =
        std::collections::HashMap::with_capacity(load_info.len());
    for (node, (acc_opt, ty)) in load_info {
        let acc_opt = acc_opt.map(|mut a| {
            if let IndexVal::Expr(ie) = a.index {
                a.index = IndexVal::Expr(arena.simplify(ie));
            }
            a
        });
        resolved_loads.insert(node, (acc_opt, ty));
    }

    struct ResolvedTypingHooks<'a, 'b> {
        typing: &'a mut Typing<'b>,
        loads: &'a std::collections::HashMap<ExprId, (Option<AccessInfo>, Option<usize>)>,
    }

    impl<'a, 'b> ResolvedTypingHooks<'a, 'b> {
        fn render_view(&mut self, arena: &ExprArena, expr: ExprId) -> Result<String, String> {
            match *arena.kind(expr) {
                ExprKind::Arg(idx) => {
                    if let Some(r) = self.typing.catalog.slot(self.typing.function, idx) {
                        self.typing.used.insert(r);
                    }
                    Ok(arg_name(idx))
                }
                ExprKind::Load { .. } => {
                    let (acc_opt, ty) = &self.loads[&expr];
                    if let Some(r) = *ty {
                        self.typing.used.insert(r);
                    }
                    let acc = acc_opt.as_ref().ok_or_else(|| "untyped view load".to_string())?;
                    self.typing.used.insert(acc.owner);
                    self.render_read(arena, acc)
                }
                _ => Err("unexpected view".into()),
            }
        }

        fn render_object(
            &mut self,
            arena: &ExprArena,
            base: Option<ExprId>,
            path: &[(i64, usize)],
        ) -> Result<String, String> {
            let (mut text, slice) = if let Some(b) = base {
                (self.render_view(arena, b)?, path)
            } else {
                let (at, inner) = path[0];
                self.typing.used.insert(inner);
                self.typing.used_objects.insert((at, inner));
                (object_name(at), &path[1..])
            };
            for &(at, inner) in slice {
                self.typing.used.insert(inner);
                text.push('.');
                text.push_str(&embedded_accessor(at));
                text.push_str("()");
            }
            Ok(text)
        }

        fn render_read(&mut self, arena: &ExprArena, acc: &AccessInfo) -> Result<String, String> {
            let arguments = match acc.index {
                IndexVal::None => String::new(),
                IndexVal::Const(n) => n.to_string(),
                IndexVal::Expr(e) => arena.render_with(e, self)?,
            };
            if acc.base.is_none() && acc.path.is_empty() {
                if !matches!(acc.index, IndexVal::None) {
                    self.typing.used_global_arrays.insert(acc.local);
                } else {
                    self.typing.used_globals.insert(acc.local);
                }
                return Ok(format!("{}({})", global_name(acc.local), arguments));
            }
            let obj = self.render_object(arena, acc.base, &acc.path)?;
            Ok(format!("{}.{}({})", obj, accessor(acc.local), arguments))
        }
    }

    impl<'a, 'b> RenderHooks for ResolvedTypingHooks<'a, 'b> {
        fn render_arg(&mut self, index: u8) -> String {
            if let Some(root) = self.typing.catalog.slot(self.typing.function, index) {
                self.typing.used.insert(root);
                format!("{}.address", arg_name(index))
            } else {
                arg_name(index)
            }
        }

        fn render_load(
            &mut self,
            arena: &ExprArena,
            node: ExprId,
            address: ExprId,
            size: u8,
            signed: bool,
            _epoch: u32,
        ) -> Result<String, String> {
            if let Some((Some(acc), ty)) = self.loads.get(&node) {
                let acc = acc.clone();
                let ty = *ty;
                self.typing.used.insert(acc.owner);
                let text = self.render_read(arena, &acc)?;
                if let Some(r) = ty {
                    self.typing.used.insert(r);
                    return Ok(format!("{}.address", text));
                }
                return Ok(text);
            }
            let reader = reader_name(size, signed)
                .ok_or_else(|| format!("no reader for {}-byte load", size))?;
            let addr = arena.render_with(address, self)?;
            Ok(format!("{}({})", reader, addr))
        }
    }

    let mut hooks = ResolvedTypingHooks { typing, loads: &resolved_loads };
    arena.render_with(id, &mut hooks)
}

// -- derived evidence --------------------------------------------------------

fn collect_accesses(derivation: &PathDerivation) -> Vec<(ExprId, u8, Option<bool>, bool)> {
    let mut out = Vec::new();
    let mut seen_loads: HashSet<ExprId> = HashSet::new();
    let mut visited: HashSet<ExprId> = HashSet::new();
    let mut stack: Vec<ExprId> = Vec::new();

    for path in &derivation.paths {
        stack.clear();
        stack.extend_from_slice(&path.conditions);
        for st in &path.stores {
            stack.push(st.address);
            stack.push(st.value);
        }
        if let Some(e) = path.expression {
            stack.push(e);
        }
        // Traverse each root in pre-order (using visited per-function for DAG speed, matching unique Loads)
        while let Some(node) = stack.pop() {
            if !visited.insert(node) {
                continue;
            }
            if let ExprKind::Load { address, size, signed, .. } = *derivation.arena.kind(node) {
                if seen_loads.insert(node) {
                    out.push((address, size, Some(signed), false));
                }
            }
            let (kids, len) = derivation.arena.children_of(node);
            for i in (0..len).rev() {
                stack.push(kids[i]);
            }
        }
        for st in &path.stores {
            out.push((st.address, st.size, None, true));
        }
    }
    out
}

fn untyped_indexed(
    arena: &mut ExprArena,
    typing: &Typing,
    func_addr: u32,
    address: ExprId,
    graph: &mut TypeGraph,
) -> Option<(usize, i64, i64)> {
    let addr_canon = arena.address_of(address);
    let mut terms = Vec::new();
    sum_terms(arena, addr_canon, &mut terms);
    for (ti, &term) in terms.iter().enumerate() {
        if let ExprKind::Arg(idx) = *arena.kind(term) {
            if typing.type_of(arena, term).is_none() {
                let mut form = Some((0u64, None, 0u64));
                for (oi, &other) in terms.iter().enumerate() {
                    if oi == ti { continue; }
                    let part = linear(arena, other);
                    form = match (form, part) {
                        (Some(f), Some(p)) => combine(arena, f, p, 1),
                        _ => None,
                    };
                }
                let (coeff, idx_opt, constant) = form?;
                idx_opt?;
                if !(1..=MAX_STRIDE).contains(&coeff) {
                    return None;
                }
                let node = graph.node(&Term::Arg(func_addr, idx));
                return Some((node, signed_offset(constant as u32), coeff as i64));
            }
        }
    }
    None
}

fn live_locate(catalog: &Catalog, graph: &TypeGraph, root: usize, offset: i64) -> bool {
    if catalog.roots.contains(&root) && graph.fields[root].contains_key(&offset) {
        return true;
    }
    for (at, inner) in catalog.covering(root, offset) {
        if live_locate(catalog, graph, inner, offset - at) {
            return true;
        }
    }
    false
}

/// Exact port of typed.add_derived_evidence(graph, verified, rounds=4).
pub fn add_derived_evidence(
    graph: &mut TypeGraph,
    verified: &[VerifiedFunc],
    layout: Layout,
    rounds: usize,
) -> usize {
    // Pre-extract accesses per function (immutable once derived)
    let per_func_accesses: Vec<(u32, ExprArena, Vec<(ExprId, u8, Option<bool>, bool)>)> = verified
        .iter()
        .map(|vf| (vf.func.addr, vf.derivation.arena.clone(), collect_accesses(&vf.derivation)))
        .collect();
    let mut arenas: Vec<ExprArena> = per_func_accesses.iter().map(|(_, a, _)| a.clone()).collect();

    let mut added = 0usize;
    for _round in 0..rounds {
        let catalog = Catalog::build(graph.clone());
        let before = added;
        for (idx, (func_addr, _, accesses)) in per_func_accesses.iter().enumerate() {
            let arena = &mut arenas[idx];
            let typing = Typing::new(&catalog, *func_addr, layout);
            for &(address, size, signed, is_store) in accesses {
                if !matches!(size, 1 | 2 | 4 | 8) {
                    continue;
                }
                if let Some((_base, root, offset, stride, _index)) = typing.decompose(arena, address) {
                    let field = graph.field_mut(root, offset);
                    if field.strides.is_empty() {
                        added += 1;
                    }
                    *field.strides.entry(stride).or_insert(0) += 1;
                    let u = FieldUse {
                        width: size,
                        kind: UseKind::Derived,
                        signed: if is_store { None } else { Some(signed.unwrap_or(false)) },
                        is_store,
                    };
                    *field.uses.entry(u).or_insert(0) += 1;
                    field.functions.insert(*func_addr);
                    continue;
                }
                if let Some((node, offset, stride)) = untyped_indexed(arena, &typing, *func_addr, address, graph) {
                    let field = graph.field_mut(node, offset);
                    if field.strides.is_empty() {
                        added += 1;
                    }
                    *field.strides.entry(stride).or_insert(0) += 1;
                    let u = FieldUse {
                        width: size,
                        kind: UseKind::Derived,
                        signed: if is_store { None } else { Some(signed.unwrap_or(false)) },
                        is_store,
                    };
                    *field.uses.entry(u).or_insert(0) += 1;
                    field.functions.insert(*func_addr);
                    continue;
                }
                let (base, off_u32) = split_address(arena, address);
                let offset = signed_offset(off_u32);
                let root = match base {
                    Some(b) => typing.type_of(arena, b),
                    None => catalog.globals,
                };
                let node = if base.is_none() && root.is_none() {
                    graph.node(&Term::Globals)
                } else if let Some(r) = root {
                    if live_locate(&catalog, graph, r, offset) {
                        continue;
                    }
                    r
                } else {
                    let Some(b) = base else { continue };
                    let ExprKind::Arg(arg_idx) = *arena.kind(b) else { continue };
                    graph.node(&Term::Arg(*func_addr, arg_idx))
                };
                let field = graph.field_mut(node, offset);
                if field.uses.is_empty() {
                    added += 1;
                }
                let u = FieldUse {
                    width: size,
                    kind: UseKind::Derived,
                    signed: if is_store { None } else { Some(signed.unwrap_or(false)) },
                    is_store,
                };
                *field.uses.entry(u).or_insert(0) += 1;
                field.functions.insert(*func_addr);
            }
        }
        if added == before {
            break;
        }
    }
    added
}

// -- types.h header generation -----------------------------------------------

pub fn header(
    catalog: &Catalog,
    used_roots: &HashSet<usize>,
    source_name: &str,
    globals_used: &HashSet<i64>,
    objects: &HashSet<(i64, usize)>,
    global_arrays: &HashSet<i64>,
) -> String {
    let mut roots: Vec<usize> = used_roots
        .iter()
        .copied()
        .filter(|&r| Some(r) != catalog.globals)
        .collect();
    roots.sort_by(|a, b| catalog.names[a].cmp(&catalog.names[b]));
    let included: HashSet<usize> = roots.iter().copied().collect();

    let mut lines: Vec<String> = vec![
        "/*".into(),
        " * Recovered struct types - GENERATED, do not edit by hand.".into(),
        " *".into(),
        format!(" * Produced by engine/tools/derive.py from {}, using the type recovery in", source_name),
        " * tools/ps2decomp/structs.py. Each type was inferred from how the original code".into(),
        " * uses pointers: the offsets and widths it accesses, and the arguments, return".into(),
        " * values and pointer fields that carry the same object between functions.".into(),
        " *".into(),
        " * A type is a *view* over a guest address rather than a C++ struct with the".into(),
        " * original layout, because the derived code runs against an emulated address".into(),
        " * space. Each accessor reads or writes one field; a pointer field returns the".into(),
        " * view of the type it points to. Only types the derived functions use are".into(),
        " * listed, each with every field the recovery found, including fields no".into(),
        " * derived function touches yet.".into(),
        " *".into(),
        " * The names are placeholders derived from the evidence: S_0035F0A0_a0 is the".into(),
        " * type of argument 0 of func_0035F0A0, and S_..._p1C is what its field 0x1C".into(),
        " * points to. Global variables are named by address: g_004876E8() reads the".into(),
        " * one at 0x4876E8, S_g004876E8 is what it points to, and g_0049A278_obj is a".into(),
        " * global object of a recovered type.".into(),
        " */".into(),
        "".into(),
        "#ifndef B3_GENERATED_TYPES_H".into(),
        "#define B3_GENERATED_TYPES_H".into(),
        "".into(),
        "#include \"ps2rt/generated.h\"".into(),
        "".into(),
        "namespace generated {".into(),
        "".into(),
        "/* Every view is a guest address; this is the shared base. */".into(),
        "struct View {".into(),
        "    u64 address;".into(),
        "    View(u64 value = 0) : address(value) {}".into(),
        "};".into(),
        "".into(),
    ];

    for &root in &roots {
        lines.push(format!("struct {};", catalog.names[&root]));
    }
    lines.push(String::new());

    let mut definitions: Vec<String> = Vec::new();
    for &root in &roots {
        let name = &catalog.names[&root];
        let fields = &catalog.graph.fields[root];
        let mut offsets: Vec<i64> = fields.keys().copied().collect();
        offsets.sort_unstable();
        lines.push(format!(
            "/* {} function(s); {} field(s) at {}..{} */",
            catalog.functions_count(root),
            fields.len(),
            hex_offset(offsets[0], false),
            hex_offset(*offsets.last().unwrap(), false),
        ));
        lines.push(format!("struct {} : View {{", name));
        lines.push("    using View::View;".into());

        for &offset in &offsets {
            let field = &fields[&offset];
            let flavour = catalog.read_flavour(root, offset);
            let width = catalog.write_width(root, offset);
            let target = catalog.pointee(root, offset);
            let kind = Catalog::kind(field);
            let note = format!("{} function(s)", field.functions.len());
            let disp = if offset > 0 {
                format!("address + 0x{:X}", offset)
            } else if offset < 0 {
                format!("address - 0x{:X}", -offset)
            } else {
                "address".to_string()
            };
            if let Some((sz, sg)) = flavour {
                if let Some(reader) = reader_name(sz, sg) {
                    let (returns, describe) = if let Some(t) = target {
                        if included.contains(&t) {
                            let rn = catalog.names[&t].clone();
                            let d = format!("-> {}", rn);
                            (rn, d)
                        } else {
                            ("u64".to_string(), format!("pointer to {}", catalog.names[&t]))
                        }
                    } else {
                        let d = if kind == "float" {
                            "f32 bits".to_string()
                        } else {
                            value_type_name(sz, sg).to_string()
                        };
                        ("u64".to_string(), d)
                    };
                    let acc = accessor(offset);
                    lines.push(format!(
                        "    {} {}() const;  /* {}  {}, {} */",
                        returns, acc, hex_offset(offset, true), describe, note
                    ));
                    definitions.push(format!(
                        "inline {} {}::{}() const {{ return {}({}); }}",
                        returns, name, acc, reader, disp
                    ));
                }
            }
            if let Some(w) = width {
                if let Some(writer) = writer_name(w) {
                    let acc = accessor(offset);
                    lines.push(format!("    void set_{}(u64 value) const;", acc));
                    definitions.push(format!(
                        "inline void {}::set_{}(u64 value) const {{ {}({}, value); }}",
                        name, acc, writer, disp
                    ));
                }
            }
        }

        if let Some(arrs) = catalog.arrays(root) {
            for (&start, &(stride, count)) in arrs {
                let flavour = catalog.read_flavour(root, start);
                let width = catalog.write_width(root, start);
                let target = catalog.pointee(root, start);
                let element = if start >= 0 {
                    format!("address + 0x{:X} + index * 0x{:X}", start, stride)
                } else {
                    format!("address - 0x{:X} + index * 0x{:X}", -start, stride)
                };
                let extent = match count {
                    Some(c) => format!("{} elements", c),
                    None => "length unknown".to_string(),
                };
                let acc = accessor(start);
                if let Some((sz, sg)) = flavour {
                    if let Some(reader) = reader_name(sz, sg) {
                        let returns = match target {
                            Some(t) if included.contains(&t) => catalog.names[&t].as_str(),
                            _ => "u64",
                        };
                        lines.push(format!(
                            "    {} {}(u64 index) const;  /* array: every 0x{:X} bytes, {} */",
                            returns, acc, stride, extent
                        ));
                        definitions.push(format!(
                            "inline {} {}::{}(u64 index) const {{ return {}({}); }}",
                            returns, name, acc, reader, element
                        ));
                    }
                }
                if let Some(w) = width {
                    if let Some(writer) = writer_name(w) {
                        lines.push(format!("    void set_{}(u64 index, u64 value) const;", acc));
                        definitions.push(format!(
                            "inline void {}::set_{}(u64 index, u64 value) const {{ {}({}, value); }}",
                            name, acc, writer, element
                        ));
                    }
                }
            }
        }

        if let Some(emb) = catalog.embedded_map.get(&root) {
            for (&at, &inner) in emb {
                if !included.contains(&inner) {
                    continue;
                }
                let iname = &catalog.names[&inner];
                let eacc = embedded_accessor(at);
                lines.push(format!(
                    "    {} {}() const;  /* {}  embedded {} */",
                    iname, eacc, hex_offset(at, true), iname
                ));
                definitions.push(format!(
                    "inline {} {}::{}() const {{ return {}(address + 0x{:X}); }}",
                    iname, name, eacc, iname, at
                ));
            }
        }
        lines.push("};".into());
        lines.push(String::new());
    }

    lines.push("/* Accessor definitions, after every type is complete. */".into());
    lines.extend(definitions);

    // Global section
    lines.push(String::new());
    lines.push("/* Global variables, by address. */".into());
    if let Some(groot) = catalog.globals {
        let fields = &catalog.graph.fields[groot];
        let sorted_globals: BTreeSet<i64> = globals_used.iter().copied().collect();
        for address in sorted_globals {
            let field = &fields[&address];
            let flavour = catalog.read_flavour(groot, address);
            let width = catalog.write_width(groot, address);
            let target = catalog.pointee(groot, address);
            let name = global_name(address);
            let location = format!("0x{:X}", address as u32);
            let note = format!("{} function(s)", field.functions.len());
            let has_reader = flavour.and_then(|(s, sg)| reader_name(s, sg)).is_some();
            if let Some((sz, sg)) = flavour {
                if let Some(reader) = reader_name(sz, sg) {
                    let (returns, describe) = if let Some(t) = target {
                        if included.contains(&t) {
                            let rn = catalog.names[&t].clone();
                            let d = format!("-> {}", rn);
                            (rn, d)
                        } else {
                            let d = if Catalog::kind(field) == "float" {
                                "f32 bits".to_string()
                            } else {
                                value_type_name(sz, sg).to_string()
                            };
                            ("u64".to_string(), d)
                        }
                    } else {
                        let d = if Catalog::kind(field) == "float" {
                            "f32 bits".to_string()
                        } else {
                            value_type_name(sz, sg).to_string()
                        };
                        ("u64".to_string(), d)
                    };
                    lines.push(format!("/* {}  {}, {} */", location, describe, note));
                    lines.push(format!("inline {} {}() {{ return {}({}); }}", returns, name, reader, location));
                }
            }
            if let Some(w) = width {
                if let Some(writer) = writer_name(w) {
                    if !has_reader {
                        lines.push(format!("/* {}  written only, {} */", location, note));
                    }
                    lines.push(format!("inline void set_{}(u64 value) {{ {}({}, value); }}", name, writer, location));
                }
            }
        }

        if !global_arrays.is_empty() {
            lines.push(String::new());
            lines.push("/* Global arrays, by address of element 0. */".into());
            let arrays = catalog.arrays(groot);
            let sorted_garrs: BTreeSet<i64> = global_arrays.iter().copied().collect();
            for address in sorted_garrs {
                let field = &fields[&address];
                let stride = arrays.and_then(|a| a.get(&address)).map(|&(s, _)| s).unwrap_or(4);
                let flavour = catalog.read_flavour(groot, address);
                let width = catalog.write_width(groot, address);
                let target = catalog.pointee(groot, address);
                let element = format!("0x{:X} + index * 0x{:X}", address as u32, stride);
                lines.push(format!(
                    "/* 0x{:X}  every 0x{:X} bytes, {} function(s) */",
                    address as u32, stride, field.functions.len()
                ));
                if let Some((sz, sg)) = flavour {
                    if let Some(reader) = reader_name(sz, sg) {
                        let returns = match target {
                            Some(t) if included.contains(&t) => catalog.names[&t].as_str(),
                            _ => "u64",
                        };
                        lines.push(format!(
                            "inline {} {}(u64 index) {{ return {}({}); }}",
                            returns, global_name(address), reader, element
                        ));
                    }
                }
                if let Some(w) = width {
                    if let Some(writer) = writer_name(w) {
                        lines.push(format!(
                            "inline void set_{}(u64 index, u64 value) {{ {}({}, value); }}",
                            global_name(address), writer, element
                        ));
                    }
                }
            }
        }
    }

    if !objects.is_empty() {
        lines.push(String::new());
        lines.push("/* Global objects, by address. */".into());
        let sorted_objs: BTreeSet<(i64, usize)> = objects.iter().copied().collect();
        for (address, inner) in sorted_objs {
            lines.push(format!(
                "inline const {} {}{{0x{:X}}};",
                catalog.names[&inner], object_name(address), address as u32
            ));
        }
    }

    lines.push(String::new());
    lines.push("}  // namespace generated".into());
    lines.push(String::new());
    lines.push("#endif  /* B3_GENERATED_TYPES_H */".into());
    lines.push(String::new());
    lines.join("\n")
}
