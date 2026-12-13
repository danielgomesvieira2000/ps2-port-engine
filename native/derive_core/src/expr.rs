//! Arena-allocated symbolic expression DAG, simplifier, evaluator, and C++ renderer,
//! matching ps2decomp/symexec.py exactly.

use std::collections::HashMap;

use crate::emu::{divide, f32r, from_bits, py_sqrt, s32, s64, sx32, to_bits, M32};
use crate::vu0;

pub const FLOAT_ARG_BASE: u8 = 8;
pub const ARG_COUNT: u8 = 16;
pub const V0_IN: u8 = 16;
pub const INT_ARG_REGS: [u16; 8] = [4, 5, 6, 7, 8, 9, 10, 11];
pub const FLOAT_ARG_REGS: [u16; 8] = [12, 13, 14, 15, 16, 17, 18, 19];

pub const REG_HI: u16 = 64;
pub const REG_LO: u16 = 65;
pub const FP_ACC: u16 = 126;
pub const FP_COND: u16 = 127;
pub const FPR_BASE: u16 = 128;
pub const FLOAT_RESULT: u16 = FPR_BASE;
pub const UPPER_BASE: u16 = 192;
pub const VF_BASE: u16 = 256;
pub const VC_BASE: u16 = 384;
pub const VACC_BASE: u16 = 416;
pub const CALL_FLOAT: u16 = 1000;

#[inline] pub const fn fpr(i: u16) -> u16 { FPR_BASE + i }
#[inline] pub const fn upper(i: u16) -> u16 { UPPER_BASE + i }
#[inline] pub const fn vf_lane(i: u16, lane: u16) -> u16 { VF_BASE + 4 * i + lane }

pub const S32_MIN: i64 = -(1i64 << 31);
pub const S32_MAX: i64 = (1i64 << 31) - 1;
pub const ATOM_PRECEDENCE: u8 = 12;

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct ExprId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BinOp {
    Add, Sub, Mul,
    Shl, Shr, Sar,
    Dshl, Dshr, Dsar,
    And, Or, Xor,
}

impl BinOp {
    pub fn symbol(self) -> &'static str {
        match self {
            BinOp::Add => "+", BinOp::Sub => "-", BinOp::Mul => "*",
            BinOp::Shl | BinOp::Dshl => "<<",
            BinOp::Shr | BinOp::Sar | BinOp::Dshr | BinOp::Dsar => ">>",
            BinOp::And => "&", BinOp::Or => "|", BinOp::Xor => "^",
        }
    }

    pub fn precedence(self) -> u8 {
        match self {
            BinOp::Mul => 10,
            BinOp::Add | BinOp::Sub => 9,
            BinOp::Shl | BinOp::Shr | BinOp::Sar | BinOp::Dshl | BinOp::Dshr | BinOp::Dsar => 8,
            BinOp::And => 4,
            BinOp::Xor => 3,
            BinOp::Or => 2,
        }
    }

    pub fn is_low_bits_only(self) -> bool {
        matches!(
            self,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Shl | BinOp::And
                | BinOp::Or | BinOp::Xor | BinOp::Shr | BinOp::Sar
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CmpOp {
    Lt,
    Ltu,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PredOp {
    Eq, Ne, Lt, Le, Gt, Ge, Ltu, Geu,
}

impl PredOp {
    pub fn symbol(self) -> &'static str {
        match self {
            PredOp::Eq => "==", PredOp::Ne => "!=",
            PredOp::Lt | PredOp::Ltu => "<",
            PredOp::Le => "<=",
            PredOp::Gt => ">",
            PredOp::Ge | PredOp::Geu => ">=",
        }
    }

    pub fn precedence(self) -> u8 {
        match self {
            PredOp::Eq | PredOp::Ne => 5,
            PredOp::Lt | PredOp::Le | PredOp::Gt | PredOp::Ge | PredOp::Ltu | PredOp::Geu => 6,
        }
    }

    pub fn negate(self) -> Self {
        match self {
            PredOp::Eq => PredOp::Ne, PredOp::Ne => PredOp::Eq,
            PredOp::Lt => PredOp::Ge, PredOp::Ge => PredOp::Lt,
            PredOp::Le => PredOp::Gt, PredOp::Gt => PredOp::Le,
            PredOp::Ltu => PredOp::Geu, PredOp::Geu => PredOp::Ltu,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FloatBinOp {
    Add, Sub, Mul, Div, Min, Max,
    Neg, Abs, Sqrt, Mov,
    Madd, Msub,
}

impl FloatBinOp {
    pub fn cpp_name(self) -> &'static str {
        match self {
            FloatBinOp::Add => "FloatAdd", FloatBinOp::Sub => "FloatSub",
            FloatBinOp::Mul => "FloatMul", FloatBinOp::Div => "FloatDiv",
            FloatBinOp::Min => "FloatMin", FloatBinOp::Max => "FloatMax",
            FloatBinOp::Neg => "FloatNeg", FloatBinOp::Abs => "FloatAbs",
            FloatBinOp::Sqrt => "FloatSqrt", FloatBinOp::Mov => "FloatMove",
            FloatBinOp::Madd => "FloatMulAdd", FloatBinOp::Msub => "FloatMulSub",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FloatPredOp {
    Eq, Lt, Le, False,
}

impl FloatPredOp {
    pub fn symbol(self) -> &'static str {
        match self {
            FloatPredOp::Eq => "==", FloatPredOp::Lt => "<",
            FloatPredOp::Le => "<=", FloatPredOp::False => "false",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum IntDivOp {
    Quot, Rem, QuotU, RemU,
}

impl IntDivOp {
    pub fn cpp_name(self) -> &'static str {
        match self {
            IntDivOp::Quot => "DivQuot", IntDivOp::Rem => "DivRem",
            IntDivOp::QuotU => "DivQuotU", IntDivOp::RemU => "DivRemU",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum VuOpKind {
    Add, Sub, Mul, Max, Mini, Madd, Msub, Abs, Itof, Ftoi, Div, Sqrt, Rsqrt,
}

impl VuOpKind {
    pub fn cpp_name(self) -> &'static str {
        match self {
            VuOpKind::Add => "VuAdd", VuOpKind::Sub => "VuSub", VuOpKind::Mul => "VuMul",
            VuOpKind::Max => "VuMax", VuOpKind::Mini => "VuMin",
            VuOpKind::Madd => "VuMadd", VuOpKind::Msub => "VuMsub",
            VuOpKind::Abs => "VuAbs", VuOpKind::Itof => "VuItof", VuOpKind::Ftoi => "VuFtoi",
            VuOpKind::Div => "VuDiv", VuOpKind::Sqrt => "VuSqrt", VuOpKind::Rsqrt => "VuRsqrt",
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum ExprKind {
    Arg(u8),
    Const(u64),
    Load { address: ExprId, size: u8, signed: bool, epoch: u32 },
    CallResult { index: u32, target: i64, register: u16 },
    Var { loop_id: u32, register: u16 },
    LoopExit { loop_id: u32, index: u32 },
    Temp(String),
    Binary { op: BinOp, left: ExprId, right: ExprId },
    Compare { op: CmpOp, left: ExprId, right: ExprId },
    FloatOp { op: FloatBinOp, left: ExprId, right: Option<ExprId>, third: Option<ExprId> },
    IntDiv { op: IntDivOp, left: ExprId, right: ExprId },
    VuOp { op: VuOpKind, left: ExprId, right: Option<ExprId>, third: Option<ExprId>, shift: u32 },
    IntToFloat(ExprId),
    FloatToInt(ExprId),
    FloatPredicate { op: FloatPredOp, left: ExprId, right: ExprId },
    Not1(ExprId),
    SignExtend32(ExprId),
    Not(ExprId),
    Select { condition: ExprId, when_true: ExprId, when_false: ExprId },
    Predicate { op: PredOp, left: ExprId, right: ExprId },
}

#[derive(Clone, Debug)]
pub struct ExprEntry {
    pub kind: ExprKind,
    pub tree_size: u32,
    pub args_mask: u32,
    pub has_load: bool,
    pub const_only: bool,
    pub simplified: Option<ExprId>,
    pub low32: Option<ExprId>,
    pub range_cached: Option<Option<(i64, i64)>>,
}

#[derive(Clone, Debug, Default)]
pub struct ExprArena {
    pub nodes: Vec<ExprEntry>,
    intern: HashMap<ExprKind, ExprId>,
}

impl ExprArena {
    pub fn new() -> Self {
        ExprArena {
            nodes: Vec::with_capacity(256),
            intern: HashMap::with_capacity(256),
        }
    }

    pub fn children_of(&self, id: ExprId) -> ([ExprId; 3], usize) {
        let d = ExprId(0);
        match &self.nodes[id.0 as usize].kind {
            ExprKind::Arg(_) | ExprKind::Const(_) | ExprKind::CallResult { .. }
            | ExprKind::Var { .. } | ExprKind::LoopExit { .. } | ExprKind::Temp(_) => ([d, d, d], 0),
            ExprKind::Load { address, .. } => ([*address, d, d], 1),
            ExprKind::Not(v) | ExprKind::Not1(v) | ExprKind::SignExtend32(v)
            | ExprKind::IntToFloat(v) | ExprKind::FloatToInt(v) => ([*v, d, d], 1),
            ExprKind::Select { condition, when_true, when_false } => ([*condition, *when_true, *when_false], 3),
            ExprKind::FloatOp { left, right, third, .. } => match (right, third) {
                (Some(r), Some(t)) => ([*left, *r, *t], 3),
                (Some(r), None) => ([*left, *r, d], 2),
                _ => ([*left, d, d], 1),
            },
            ExprKind::VuOp { left, right, third, .. } => match (right, third) {
                (Some(r), Some(t)) => ([*left, *r, *t], 3),
                (Some(r), None) => ([*left, *r, d], 2),
                _ => ([*left, d, d], 1),
            },
            ExprKind::IntDiv { left, right, .. }
            | ExprKind::Binary { left, right, .. }
            | ExprKind::Compare { left, right, .. }
            | ExprKind::Predicate { left, right, .. }
            | ExprKind::FloatPredicate { left, right, .. } => ([*left, *right, d], 2),
        }
    }

    fn push_raw(&mut self, kind: ExprKind) -> ExprId {
        let mut tree_size: u64 = 1;
        let mut args_mask: u32 = 0;
        let mut has_load = false;
        let mut const_only = true;

        let mut add_child = |c: ExprId, nodes: &[ExprEntry]| {
            let e = &nodes[c.0 as usize];
            tree_size = (tree_size + e.tree_size as u64).min(1 << 30);
            args_mask |= e.args_mask;
            has_load |= e.has_load;
            const_only &= e.const_only;
        };

        match &kind {
            ExprKind::Arg(i) => {
                args_mask = 1u32 << *i;
                const_only = false;
            }
            ExprKind::Const(_) => {}
            ExprKind::CallResult { .. } | ExprKind::Var { .. } | ExprKind::LoopExit { .. } | ExprKind::Temp(_) => {
                const_only = false;
            }
            ExprKind::Load { address, .. } => {
                add_child(*address, &self.nodes);
                has_load = true;
                const_only = false;
            }
            ExprKind::Not(v) | ExprKind::Not1(v) | ExprKind::SignExtend32(v)
            | ExprKind::IntToFloat(v) | ExprKind::FloatToInt(v) => {
                add_child(*v, &self.nodes);
            }
            ExprKind::Select { condition, when_true, when_false } => {
                add_child(*condition, &self.nodes);
                add_child(*when_true, &self.nodes);
                add_child(*when_false, &self.nodes);
            }
            ExprKind::FloatOp { left, right, third, .. } | ExprKind::VuOp { left, right, third, .. } => {
                add_child(*left, &self.nodes);
                if let Some(r) = right { add_child(*r, &self.nodes); }
                if let Some(t) = third { add_child(*t, &self.nodes); }
            }
            ExprKind::IntDiv { left, right, .. }
            | ExprKind::Binary { left, right, .. }
            | ExprKind::Compare { left, right, .. }
            | ExprKind::Predicate { left, right, .. }
            | ExprKind::FloatPredicate { left, right, .. } => {
                add_child(*left, &self.nodes);
                add_child(*right, &self.nodes);
            }
        }

        let id = ExprId(self.nodes.len() as u32);
        self.nodes.push(ExprEntry {
            kind,
            tree_size: tree_size as u32,
            args_mask,
            has_load,
            const_only,
            simplified: None,
            low32: None,
            range_cached: None,
        });
        id
    }

    /// Interned node construction (O(1) hash-consing).
    pub fn mk(&mut self, kind: ExprKind) -> ExprId {
        if let Some(&id) = self.intern.get(&kind) {
            return id;
        }
        let id = self.push_raw(kind.clone());
        self.intern.insert(kind, id);
        id
    }

    /// Non-interned Const node for callee-saved register seeds (so Frame.seeds identity matches Python).
    pub fn mk_seed_const(&mut self, val: u64) -> ExprId {
        let id = self.push_raw(ExprKind::Const(val));
        self.nodes[id.0 as usize].simplified = Some(id);
        id
    }

    #[inline] pub fn arg(&mut self, i: u8) -> ExprId { self.mk(ExprKind::Arg(i)) }
    #[inline] pub fn c(&mut self, v: u64) -> ExprId { self.mk(ExprKind::Const(v)) }
    #[inline] pub fn bin(&mut self, op: BinOp, left: ExprId, right: ExprId) -> ExprId {
        self.mk(ExprKind::Binary { op, left, right })
    }
    #[inline] pub fn load(&mut self, address: ExprId, size: u8, signed: bool, epoch: u32) -> ExprId {
        self.mk(ExprKind::Load { address, size, signed, epoch })
    }
    #[inline] pub fn sext32(&mut self, v: ExprId) -> ExprId { self.mk(ExprKind::SignExtend32(v)) }
    #[inline] pub fn bit_not(&mut self, v: ExprId) -> ExprId { self.mk(ExprKind::Not(v)) }
    #[inline] pub fn not1(&mut self, v: ExprId) -> ExprId { self.mk(ExprKind::Not1(v)) }
    #[inline] pub fn cmp(&mut self, op: CmpOp, left: ExprId, right: ExprId) -> ExprId {
        self.mk(ExprKind::Compare { op, left, right })
    }
    #[inline] pub fn pred(&mut self, op: PredOp, left: ExprId, right: ExprId) -> ExprId {
        self.mk(ExprKind::Predicate { op, left, right })
    }
    #[inline] pub fn select(&mut self, condition: ExprId, when_true: ExprId, when_false: ExprId) -> ExprId {
        self.mk(ExprKind::Select { condition, when_true, when_false })
    }
    #[inline] pub fn var(&mut self, loop_id: u32, register: u16) -> ExprId {
        self.mk(ExprKind::Var { loop_id, register })
    }
    #[inline] pub fn loop_exit(&mut self, loop_id: u32, index: u32) -> ExprId {
        self.mk(ExprKind::LoopExit { loop_id, index })
    }
    #[inline] pub fn call_result(&mut self, index: u32, target: i64, register: u16) -> ExprId {
        self.mk(ExprKind::CallResult { index, target, register })
    }
    #[inline] pub fn temp(&mut self, name: String) -> ExprId {
        self.mk(ExprKind::Temp(name))
    }

    #[inline] pub fn kind(&self, id: ExprId) -> &ExprKind { &self.nodes[id.0 as usize].kind }
    #[inline] pub fn tree_size(&self, id: ExprId) -> u32 { self.nodes[id.0 as usize].tree_size }
    #[inline] pub fn args_mask(&self, id: ExprId) -> u32 { self.nodes[id.0 as usize].args_mask }
    #[inline] pub fn has_load(&self, id: ExprId) -> bool { self.nodes[id.0 as usize].has_load }
    #[inline] pub fn is_const_only(&self, id: ExprId) -> bool { self.nodes[id.0 as usize].const_only }

    /// Structural equality, accounting for non-interned seed Const nodes.
    pub fn eq_expr(&self, a: ExprId, b: ExprId) -> bool {
        if a == b {
            return true;
        }
        match (self.kind(a), self.kind(b)) {
            (ExprKind::Const(x), ExprKind::Const(y)) => x == y,
            (ExprKind::Arg(x), ExprKind::Arg(y)) => x == y,
            (ExprKind::Load { address: a1, size: s1, signed: sg1, epoch: e1 },
             ExprKind::Load { address: a2, size: s2, signed: sg2, epoch: e2 }) => {
                s1 == s2 && sg1 == sg2 && e1 == e2 && self.eq_expr(*a1, *a2)
            }
            (ExprKind::CallResult { index: i1, target: t1, register: r1 },
             ExprKind::CallResult { index: i2, target: t2, register: r2 }) => {
                i1 == i2 && t1 == t2 && r1 == r2
            }
            (ExprKind::Var { loop_id: l1, register: r1 },
             ExprKind::Var { loop_id: l2, register: r2 }) => l1 == l2 && r1 == r2,
            (ExprKind::LoopExit { loop_id: l1, index: i1 },
             ExprKind::LoopExit { loop_id: l2, index: i2 }) => l1 == l2 && i1 == i2,
            (ExprKind::Temp(s1), ExprKind::Temp(s2)) => s1 == s2,
            (ExprKind::Binary { op: o1, left: l1, right: r1 },
             ExprKind::Binary { op: o2, left: l2, right: r2 }) => {
                o1 == o2 && self.eq_expr(*l1, *l2) && self.eq_expr(*r1, *r2)
            }
            (ExprKind::Compare { op: o1, left: l1, right: r1 },
             ExprKind::Compare { op: o2, left: l2, right: r2 }) => {
                o1 == o2 && self.eq_expr(*l1, *l2) && self.eq_expr(*r1, *r2)
            }
            (ExprKind::Predicate { op: o1, left: l1, right: r1 },
             ExprKind::Predicate { op: o2, left: l2, right: r2 }) => {
                o1 == o2 && self.eq_expr(*l1, *l2) && self.eq_expr(*r1, *r2)
            }
            (ExprKind::FloatPredicate { op: o1, left: l1, right: r1 },
             ExprKind::FloatPredicate { op: o2, left: l2, right: r2 }) => {
                o1 == o2 && self.eq_expr(*l1, *l2) && self.eq_expr(*r1, *r2)
            }
            (ExprKind::IntDiv { op: o1, left: l1, right: r1 },
             ExprKind::IntDiv { op: o2, left: l2, right: r2 }) => {
                o1 == o2 && self.eq_expr(*l1, *l2) && self.eq_expr(*r1, *r2)
            }
            (ExprKind::FloatOp { op: o1, left: l1, right: r1, third: t1 },
             ExprKind::FloatOp { op: o2, left: l2, right: r2, third: t2 }) => {
                o1 == o2
                    && self.eq_expr(*l1, *l2)
                    && match (r1, r2) { (Some(x), Some(y)) => self.eq_expr(*x, *y), (None, None) => true, _ => false }
                    && match (t1, t2) { (Some(x), Some(y)) => self.eq_expr(*x, *y), (None, None) => true, _ => false }
            }
            (ExprKind::VuOp { op: o1, left: l1, right: r1, third: t1, shift: sh1 },
             ExprKind::VuOp { op: o2, left: l2, right: r2, third: t2, shift: sh2 }) => {
                o1 == o2 && sh1 == sh2
                    && self.eq_expr(*l1, *l2)
                    && match (r1, r2) { (Some(x), Some(y)) => self.eq_expr(*x, *y), (None, None) => true, _ => false }
                    && match (t1, t2) { (Some(x), Some(y)) => self.eq_expr(*x, *y), (None, None) => true, _ => false }
            }
            (ExprKind::IntToFloat(x), ExprKind::IntToFloat(y))
            | (ExprKind::FloatToInt(x), ExprKind::FloatToInt(y))
            | (ExprKind::Not1(x), ExprKind::Not1(y))
            | (ExprKind::SignExtend32(x), ExprKind::SignExtend32(y))
            | (ExprKind::Not(x), ExprKind::Not(y)) => self.eq_expr(*x, *y),
            (ExprKind::Select { condition: c1, when_true: t1, when_false: f1 },
             ExprKind::Select { condition: c2, when_true: t2, when_false: f2 }) => {
                self.eq_expr(*c1, *c2) && self.eq_expr(*t1, *t2) && self.eq_expr(*f1, *f2)
            }
            _ => false,
        }
    }

    pub fn rebuild(&mut self, id: ExprId, kids: &[ExprId]) -> ExprId {
        match self.nodes[id.0 as usize].kind.clone() {
            ExprKind::Arg(_) | ExprKind::Const(_) | ExprKind::CallResult { .. }
            | ExprKind::Var { .. } | ExprKind::LoopExit { .. } | ExprKind::Temp(_) => id,
            ExprKind::Load { size, signed, epoch, .. } => self.load(kids[0], size, signed, epoch),
            ExprKind::Not(_) => self.bit_not(kids[0]),
            ExprKind::Not1(_) => self.not1(kids[0]),
            ExprKind::SignExtend32(_) => self.sext32(kids[0]),
            ExprKind::IntToFloat(_) => self.mk(ExprKind::IntToFloat(kids[0])),
            ExprKind::FloatToInt(_) => self.mk(ExprKind::FloatToInt(kids[0])),
            ExprKind::Select { .. } => self.select(kids[0], kids[1], kids[2]),
            ExprKind::FloatOp { op, right, third, .. } => self.mk(ExprKind::FloatOp {
                op,
                left: kids[0],
                right: right.map(|_| kids[1]),
                third: third.map(|_| kids[2]),
            }),
            ExprKind::VuOp { op, right, third, shift, .. } => self.mk(ExprKind::VuOp {
                op,
                left: kids[0],
                right: right.map(|_| kids[1]),
                third: third.map(|_| kids[2]),
                shift,
            }),
            ExprKind::IntDiv { op, .. } => self.mk(ExprKind::IntDiv { op, left: kids[0], right: kids[1] }),
            ExprKind::Binary { op, .. } => self.bin(op, kids[0], kids[1]),
            ExprKind::Compare { op, .. } => self.cmp(op, kids[0], kids[1]),
            ExprKind::Predicate { op, .. } => self.pred(op, kids[0], kids[1]),
            ExprKind::FloatPredicate { op, .. } => self.mk(ExprKind::FloatPredicate { op, left: kids[0], right: kids[1] }),
        }
    }

    pub fn negate(&mut self, id: ExprId) -> Result<ExprId, String> {
        match self.nodes[id.0 as usize].kind.clone() {
            ExprKind::Predicate { op, left, right } => Ok(self.pred(op.negate(), left, right)),
            ExprKind::FloatPredicate { .. } | ExprKind::LoopExit { .. } | ExprKind::Var { .. } => Ok(self.not1(id)),
            ExprKind::Not1(v) => Ok(v),
            _ => Err("cannot negate expression".into()),
        }
    }

    pub fn negates(&mut self, a: ExprId, b: ExprId) -> bool {
        if let Ok(na) = self.negate(a) {
            if self.eq_expr(na, b) {
                return true;
            }
        }
        if let Ok(nb) = self.negate(b) {
            if self.eq_expr(nb, a) {
                return true;
            }
        }
        false
    }

    pub fn substitute(&mut self, id: ExprId, args: &[Option<ExprId>; 17], memo: &mut HashMap<ExprId, ExprId>) -> ExprId {
        if let Some(&res) = memo.get(&id) {
            return res;
        }
        if let ExprKind::Arg(idx) = self.nodes[id.0 as usize].kind {
            let res = args[idx as usize].unwrap_or(id);
            memo.insert(id, res);
            return res;
        }
        let (kids, len) = self.children_of(id);
        if len == 0 {
            return id;
        }
        let mut new_kids = [ExprId(0); 3];
        let mut changed = false;
        for i in 0..len {
            new_kids[i] = self.substitute(kids[i], args, memo);
            if new_kids[i] != kids[i] {
                changed = true;
            }
        }
        let res = if changed { self.rebuild(id, &new_kids[..len]) } else { id };
        memo.insert(id, res);
        res
    }

    /// Import an expression from another arena (e.g. a known callee's arena) into `self`,
    /// simultaneously retagging entry-memory loads to `epoch` and substituting `args`.
    pub fn import_in_caller(
        &mut self,
        src: &ExprArena,
        id: ExprId,
        args: &[Option<ExprId>; 17],
        epoch: u32,
        memo: &mut HashMap<ExprId, ExprId>,
    ) -> ExprId {
        if let Some(&res) = memo.get(&id) {
            return res;
        }
        let res = match &src.nodes[id.0 as usize].kind {
            ExprKind::Arg(idx) => args[*idx as usize].unwrap_or_else(|| self.arg(*idx)),
            ExprKind::Const(v) => self.c(*v),
            ExprKind::Load { address, size, signed, epoch: orig_ep } => {
                let addr = self.import_in_caller(src, *address, args, epoch, memo);
                let ep = if epoch != 0 { epoch } else { *orig_ep };
                self.load(addr, *size, *signed, ep)
            }
            ExprKind::CallResult { index, target, register } => {
                self.call_result(*index, *target, *register)
            }
            ExprKind::Var { loop_id, register } => self.var(*loop_id, *register),
            ExprKind::LoopExit { loop_id, index } => self.loop_exit(*loop_id, *index),
            ExprKind::Temp(s) => self.temp(s.clone()),
            ExprKind::Binary { op, left, right } => {
                let l = self.import_in_caller(src, *left, args, epoch, memo);
                let r = self.import_in_caller(src, *right, args, epoch, memo);
                self.bin(*op, l, r)
            }
            ExprKind::Compare { op, left, right } => {
                let l = self.import_in_caller(src, *left, args, epoch, memo);
                let r = self.import_in_caller(src, *right, args, epoch, memo);
                self.cmp(*op, l, r)
            }
            ExprKind::FloatOp { op, left, right, third } => {
                let l = self.import_in_caller(src, *left, args, epoch, memo);
                let r = right.map(|x| self.import_in_caller(src, x, args, epoch, memo));
                let t = third.map(|x| self.import_in_caller(src, x, args, epoch, memo));
                self.mk(ExprKind::FloatOp { op: *op, left: l, right: r, third: t })
            }
            ExprKind::IntDiv { op, left, right } => {
                let l = self.import_in_caller(src, *left, args, epoch, memo);
                let r = self.import_in_caller(src, *right, args, epoch, memo);
                self.mk(ExprKind::IntDiv { op: *op, left: l, right: r })
            }
            ExprKind::VuOp { op, left, right, third, shift } => {
                let l = self.import_in_caller(src, *left, args, epoch, memo);
                let r = right.map(|x| self.import_in_caller(src, x, args, epoch, memo));
                let t = third.map(|x| self.import_in_caller(src, x, args, epoch, memo));
                self.mk(ExprKind::VuOp { op: *op, left: l, right: r, third: t, shift: *shift })
            }
            ExprKind::IntToFloat(v) => {
                let inner = self.import_in_caller(src, *v, args, epoch, memo);
                self.mk(ExprKind::IntToFloat(inner))
            }
            ExprKind::FloatToInt(v) => {
                let inner = self.import_in_caller(src, *v, args, epoch, memo);
                self.mk(ExprKind::FloatToInt(inner))
            }
            ExprKind::FloatPredicate { op, left, right } => {
                let l = self.import_in_caller(src, *left, args, epoch, memo);
                let r = self.import_in_caller(src, *right, args, epoch, memo);
                self.mk(ExprKind::FloatPredicate { op: *op, left: l, right: r })
            }
            ExprKind::Not1(v) => {
                let inner = self.import_in_caller(src, *v, args, epoch, memo);
                self.not1(inner)
            }
            ExprKind::SignExtend32(v) => {
                let inner = self.import_in_caller(src, *v, args, epoch, memo);
                self.sext32(inner)
            }
            ExprKind::Not(v) => {
                let inner = self.import_in_caller(src, *v, args, epoch, memo);
                self.bit_not(inner)
            }
            ExprKind::Select { condition, when_true, when_false } => {
                let c = self.import_in_caller(src, *condition, args, epoch, memo);
                let t = self.import_in_caller(src, *when_true, args, epoch, memo);
                let f = self.import_in_caller(src, *when_false, args, epoch, memo);
                self.select(c, t, f)
            }
            ExprKind::Predicate { op, left, right } => {
                let l = self.import_in_caller(src, *left, args, epoch, memo);
                let r = self.import_in_caller(src, *right, args, epoch, memo);
                self.pred(*op, l, r)
            }
        };
        memo.insert(id, res);
        res
    }

    // -- simplify, low32, address_of, value_range -------------------------

    pub fn simplify(&mut self, id: ExprId) -> ExprId {
        if let Some(s) = self.nodes[id.0 as usize].simplified {
            return s;
        }
        let result = self.simplify_inner(id);
        self.nodes[id.0 as usize].simplified = Some(result);
        if self.nodes[result.0 as usize].simplified.is_none() {
            self.nodes[result.0 as usize].simplified = Some(result);
        }
        result
    }

    fn simplify_inner(&mut self, id: ExprId) -> ExprId {
        match self.nodes[id.0 as usize].kind.clone() {
            ExprKind::Binary { op, left, right } => {
                let l = self.simplify(left);
                let r = self.simplify(right);
                if let (ExprKind::Const(lv), ExprKind::Const(rv)) = (self.kind(l), self.kind(r)) {
                    let folded = eval_binary(op, *lv, *rv);
                    return self.c(folded);
                }
                if let ExprKind::Const(0) = self.kind(r) {
                    if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Or | BinOp::Xor | BinOp::Shl | BinOp::Shr | BinOp::Sar) {
                        return l;
                    }
                }
                if let ExprKind::Const(0) = self.kind(l) {
                    if matches!(op, BinOp::Add | BinOp::Or | BinOp::Xor) {
                        return r;
                    }
                }
                if op == BinOp::Add {
                    if let ExprKind::Const(rv) = *self.kind(r) {
                        if let ExprKind::Binary { op: BinOp::Add, left: ll, right: lr } = *self.kind(l) {
                            if let ExprKind::Const(lrv) = *self.kind(lr) {
                                let sum = self.c(lrv.wrapping_add(rv));
                                let combined = self.bin(BinOp::Add, ll, sum);
                                return self.simplify(combined);
                            }
                        }
                    }
                }
                self.bin(op, l, r)
            }
            ExprKind::Load { address, size, signed, epoch } => {
                let addr = self.address_of(address);
                self.load(addr, size, signed, epoch)
            }
            ExprKind::Compare { op, left, right } => {
                let l = self.simplify(left);
                let r = self.simplify(right);
                self.cmp(op, l, r)
            }
            ExprKind::SignExtend32(val) => {
                let simplified = self.simplify(val);
                let mut inner = self.low32(simplified);
                if inner != simplified {
                    inner = self.simplify(inner);
                }
                if let ExprKind::Const(v) = *self.kind(inner) {
                    return self.c(sx32(v));
                }
                if matches!(self.kind(inner), ExprKind::SignExtend32(_)) || self.fits_s32(inner) {
                    return inner;
                }
                self.sext32(inner)
            }
            ExprKind::FloatOp { .. } | ExprKind::VuOp { .. } | ExprKind::IntDiv { .. }
            | ExprKind::IntToFloat(_) | ExprKind::FloatToInt(_) | ExprKind::FloatPredicate { .. }
            | ExprKind::Not1(_) | ExprKind::Not(_) | ExprKind::Select { .. } => {
                let (kids, len) = self.children_of(id);
                if len == 0 {
                    return id;
                }
                let mut new_kids = [ExprId(0); 3];
                for i in 0..len {
                    new_kids[i] = self.simplify(kids[i]);
                }
                self.rebuild(id, &new_kids[..len])
            }
            ExprKind::Predicate { op, left, right } => {
                let l = self.simplify(left);
                let r = self.simplify(right);
                if let (ExprKind::Compare { op: cop, left: cl, right: cr }, ExprKind::Const(0)) =
                    (self.kind(l).clone(), self.kind(r).clone())
                {
                    let inner_op = match cop { CmpOp::Lt => PredOp::Lt, CmpOp::Ltu => PredOp::Ltu };
                    if op == PredOp::Ne {
                        return self.pred(inner_op, cl, cr);
                    }
                    if op == PredOp::Eq {
                        return self.pred(inner_op.negate(), cl, cr);
                    }
                }
                self.pred(op, l, r)
            }
            _ => id,
        }
    }

    pub fn low32(&mut self, id: ExprId) -> ExprId {
        if let Some(res) = self.nodes[id.0 as usize].low32 {
            return res;
        }
        let res = match self.nodes[id.0 as usize].kind.clone() {
            ExprKind::SignExtend32(v) => self.low32(v),
            ExprKind::Binary { op, left, right } if op.is_low_bits_only() => {
                let l = self.low32(left);
                let r = self.low32(right);
                if l == left && r == right { id } else { self.bin(op, l, r) }
            }
            ExprKind::Not(v) => {
                let inner = self.low32(v);
                if inner == v { id } else { self.bit_not(inner) }
            }
            _ => id,
        };
        self.nodes[id.0 as usize].low32 = Some(res);
        res
    }

    pub fn address_of(&mut self, id: ExprId) -> ExprId {
        let s1 = self.simplify(id);
        let l = self.low32(s1);
        self.simplify(l)
    }

    pub fn value_range(&mut self, id: ExprId) -> Option<(i64, i64)> {
        if let Some(cached) = self.nodes[id.0 as usize].range_cached {
            return cached;
        }
        let res = self.compute_value_range(id);
        self.nodes[id.0 as usize].range_cached = Some(res);
        res
    }

    fn compute_value_range(&mut self, id: ExprId) -> Option<(i64, i64)> {
        match self.nodes[id.0 as usize].kind.clone() {
            ExprKind::Const(v) => {
                let s = s64(v);
                Some((s, s))
            }
            ExprKind::Load { size, signed, .. } => {
                if size > 4 {
                    return None;
                }
                let bits = 8 * size as u32;
                if signed {
                    Some((-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1))
                } else {
                    Some((0, (1i64 << bits) - 1))
                }
            }
            ExprKind::SignExtend32(_) => Some((S32_MIN, S32_MAX)),
            ExprKind::Compare { .. } | ExprKind::Predicate { .. }
            | ExprKind::FloatPredicate { .. } | ExprKind::Not1(_) => Some((0, 1)),
            ExprKind::FloatOp { .. } | ExprKind::VuOp { .. }
            | ExprKind::IntToFloat(_) | ExprKind::FloatToInt(_) => Some((0, M32 as i64)),
            ExprKind::Arg(i) if i >= FLOAT_ARG_BASE => Some((0, M32 as i64)),
            ExprKind::Select { when_true, when_false, .. } => {
                let a = self.value_range(when_true)?;
                let b = self.value_range(when_false)?;
                Some((a.0.min(b.0), a.1.max(b.1)))
            }
            ExprKind::Not(v) => {
                let inner = self.value_range(v)?;
                let lo = -(inner.1 as i128) - 1;
                let hi = -(inner.0 as i128) - 1;
                if lo < i64::MIN as i128 || hi > i64::MAX as i128 {
                    None
                } else {
                    Some((lo as i64, hi as i64))
                }
            }
            ExprKind::Binary { op, left, right } => {
                if op == BinOp::Shr {
                    if let ExprKind::Const(rv) = *self.kind(right) {
                        return Some((0, (M32 >> (rv & 0x1F)) as i64));
                    }
                    return Some((0, M32 as i64));
                }
                if op == BinOp::Sar {
                    return Some((S32_MIN, S32_MAX));
                }
                if op == BinOp::Dshr {
                    if let ExprKind::Const(rv) = *self.kind(right) {
                        let sh = rv & 0x3F;
                        if sh != 0 {
                            return Some((0, (u64::MAX >> sh) as i64));
                        }
                    }
                }
                let a = self.value_range(left);
                let b = self.value_range(right);
                if op == BinOp::And {
                    let mut min_hi: Option<i64> = None;
                    for r in [a, b].into_iter().flatten() {
                        if r.0 >= 0 {
                            min_hi = Some(match min_hi { Some(m) => m.min(r.1), None => r.1 });
                        }
                    }
                    if let Some(hi) = min_hi {
                        return Some((0, hi));
                    }
                    if within_s32(a) && within_s32(b) {
                        return Some((S32_MIN, S32_MAX));
                    }
                    return None;
                }
                let (a, b) = (a?, b?);
                if matches!(op, BinOp::Or | BinOp::Xor) {
                    if a.0 >= 0 && b.0 >= 0 {
                        let m = a.1.max(b.1) as u64;
                        let bit_len = 64 - m.leading_zeros();
                        let hi = if bit_len >= 63 { i64::MAX } else { (1i64 << bit_len) - 1 };
                        return Some((0, hi));
                    }
                    if within_s32(Some(a)) && within_s32(Some(b)) {
                        return Some((S32_MIN, S32_MAX));
                    }
                    return None;
                }
                let (lo, hi): (i128, i128) = match op {
                    BinOp::Add => (a.0 as i128 + b.0 as i128, a.1 as i128 + b.1 as i128),
                    BinOp::Sub => (a.0 as i128 - b.1 as i128, a.1 as i128 - b.0 as i128),
                    BinOp::Mul => {
                        let p0 = a.0 as i128 * b.0 as i128;
                        let p1 = a.0 as i128 * b.1 as i128;
                        let p2 = a.1 as i128 * b.0 as i128;
                        let p3 = a.1 as i128 * b.1 as i128;
                        (p0.min(p1).min(p2).min(p3), p0.max(p1).max(p2).max(p3))
                    }
                    BinOp::Shl | BinOp::Dshl => {
                        let ExprKind::Const(rv) = *self.kind(right) else { return None };
                        let shift = (rv & if op == BinOp::Shl { 0x1F } else { 0x3F }) as u32;
                        let factor = 1i128 << shift;
                        (a.0 as i128 * factor, a.1 as i128 * factor)
                    }
                    _ => return None,
                };
                if lo < i64::MIN as i128 || hi > i64::MAX as i128 {
                    None
                } else {
                    Some((lo as i64, hi as i64))
                }
            }
            _ => None,
        }
    }

    pub fn fits_s32(&mut self, id: ExprId) -> bool {
        within_s32(self.value_range(id))
    }

    pub fn fits_u32(&self, id: ExprId) -> bool {
        match self.kind(id) {
            ExprKind::Const(v) => *v <= M32,
            ExprKind::Load { size, signed, .. } => !*signed && *size <= 4,
            ExprKind::Compare { .. } | ExprKind::Predicate { .. } | ExprKind::FloatPredicate { .. }
            | ExprKind::Not1(_) | ExprKind::FloatOp { .. } | ExprKind::VuOp { .. }
            | ExprKind::IntToFloat(_) | ExprKind::FloatToInt(_) => true,
            ExprKind::Binary { op, left, right } => match op {
                BinOp::Shr => true,
                BinOp::And => self.fits_u32(*left) || self.fits_u32(*right),
                BinOp::Or | BinOp::Xor => self.fits_u32(*left) && self.fits_u32(*right),
                BinOp::Dshr => match self.kind(*right) {
                    ExprKind::Const(v) => (*v & 0x3F) >= 32,
                    _ => false,
                },
                _ => false,
            },
            ExprKind::Select { when_true, when_false, .. } => {
                self.fits_u32(*when_true) && self.fits_u32(*when_false)
            }
            _ => false,
        }
    }

    pub fn nonnegative(&self, id: ExprId) -> bool {
        if self.fits_u32(id) {
            return true;
        }
        match self.kind(id) {
            ExprKind::Const(v) => s64(*v) >= 0,
            ExprKind::Binary { op, left, right } => match op {
                BinOp::Dshr => match self.kind(*right) {
                    ExprKind::Const(v) => (*v & 0x3F) >= 1,
                    _ => false,
                },
                BinOp::And => self.nonnegative(*left) || self.nonnegative(*right),
                BinOp::Or | BinOp::Xor => self.nonnegative(*left) && self.nonnegative(*right),
                _ => false,
            },
            _ => false,
        }
    }

    pub fn narrow_in_cpp(&self, id: ExprId) -> bool {
        match self.kind(id) {
            ExprKind::Const(_) | ExprKind::FloatOp { .. } | ExprKind::VuOp { .. }
            | ExprKind::IntToFloat(_) | ExprKind::FloatToInt(_) => true,
            ExprKind::Binary { op: BinOp::And | BinOp::Or | BinOp::Xor, left, right } => {
                self.narrow_in_cpp(*left) && self.narrow_in_cpp(*right)
            }
            _ => false,
        }
    }

    pub fn precedence(&self, id: ExprId) -> u8 {
        match self.kind(id) {
            ExprKind::Binary { op: BinOp::Sar | BinOp::Dsar, .. } => ATOM_PRECEDENCE,
            ExprKind::Binary { op, .. } => op.precedence(),
            ExprKind::Compare { .. } => 6,
            ExprKind::Predicate { op, .. } => op.precedence(),
            ExprKind::Select { .. } => 1,
            _ => ATOM_PRECEDENCE,
        }
    }

    // -- concrete evaluation ----------------------------------------------

    pub fn evaluate<E: EvalEnv>(&self, id: ExprId, args: &[u64], env: &mut E) -> Result<u64, String> {
        match self.kind(id) {
            ExprKind::Arg(idx) => Ok(args.get(*idx as usize).copied().unwrap_or(0)),
            ExprKind::Const(v) => Ok(*v),
            ExprKind::Load { address, size, signed, epoch } => {
                let addr = (self.evaluate(*address, args, env)? & M32) as u32;
                env.read(addr, *size as usize, *signed, *epoch)
            }
            ExprKind::CallResult { index, register, .. } => {
                if *register == 2 {
                    env.call_result(*index)
                } else {
                    Ok(env.call_float_result(*index)? & M32)
                }
            }
            ExprKind::Var { loop_id, register } => env.var(*loop_id, *register),
            ExprKind::LoopExit { loop_id, index } => {
                Ok(if env.exit_taken(*loop_id) == Some(*index) { 1 } else { 0 })
            }
            ExprKind::Temp(_) => Err("a rendering temporary has no value of its own".into()),
            ExprKind::Binary { op, left, right } => {
                let a = self.evaluate(*left, args, env)?;
                let b = self.evaluate(*right, args, env)?;
                Ok(eval_binary(*op, a, b))
            }
            ExprKind::Compare { op, left, right } => {
                let a = self.evaluate(*left, args, env)?;
                let b = self.evaluate(*right, args, env)?;
                Ok(match op {
                    CmpOp::Ltu => if a < b { 1 } else { 0 },
                    CmpOp::Lt => if s64(a) < s64(b) { 1 } else { 0 },
                })
            }
            ExprKind::FloatOp { op, left, right, third } => {
                let a_bits = self.evaluate(*left, args, env)?;
                let a = from_bits(a_bits);
                if let (Some(r), Some(t)) = (right, third) {
                    let rb = self.evaluate(*r, args, env)?;
                    let tb = self.evaluate(*t, args, env)?;
                    let prod = from_bits(rb) * from_bits(tb);
                    let res = if *op == FloatBinOp::Madd { a + prod } else { a - prod };
                    return Ok(to_bits(f32r(res)));
                }
                if right.is_none() {
                    let res = match op {
                        FloatBinOp::Neg => -a,
                        FloatBinOp::Abs => a.abs(),
                        FloatBinOp::Mov => a,
                        FloatBinOp::Sqrt => if a >= 0.0 { py_sqrt(a) } else { 0.0 },
                        _ => unreachable!(),
                    };
                    return Ok(to_bits(f32r(res)));
                }
                let b_bits = self.evaluate(right.unwrap(), args, env)?;
                let b = from_bits(b_bits);
                if *op == FloatBinOp::Div {
                    if b == 0.0 {
                        return Ok(((a_bits ^ b_bits) & 0x8000_0000) | 0x7F7F_FFFF);
                    }
                    return Ok(to_bits(f32r(a / b)));
                }
                let res = match op {
                    FloatBinOp::Add => a + b,
                    FloatBinOp::Sub => a - b,
                    FloatBinOp::Mul => a * b,
                    FloatBinOp::Min => if b < a { b } else { a },
                    FloatBinOp::Max => if b > a { b } else { a },
                    _ => unreachable!(),
                };
                Ok(to_bits(f32r(res)))
            }
            ExprKind::IntDiv { op, left, right } => {
                let a = self.evaluate(*left, args, env)?;
                let b = self.evaluate(*right, args, env)?;
                let signed = matches!(op, IntDivOp::Quot | IntDivOp::Rem);
                let (lo, hi) = divide(a, b, signed);
                Ok(match op {
                    IntDivOp::Quot | IntDivOp::QuotU => lo,
                    IntDivOp::Rem | IntDivOp::RemU => hi,
                })
            }
            ExprKind::VuOp { op, left, right, third, shift } => {
                let v0 = self.evaluate(*left, args, env)? & M32;
                let v1 = match right { Some(r) => self.evaluate(*r, args, env)? & M32, None => 0 };
                let v2 = match third { Some(t) => self.evaluate(*t, args, env)? & M32, None => 0 };
                Ok(match op {
                    VuOpKind::Add => vu0::binary(vu0::Fmac::Add, v0, v1, 0),
                    VuOpKind::Sub => vu0::binary(vu0::Fmac::Sub, v0, v1, 0),
                    VuOpKind::Mul => vu0::binary(vu0::Fmac::Mul, v0, v1, 0),
                    VuOpKind::Max => vu0::binary(vu0::Fmac::Max, v0, v1, 0),
                    VuOpKind::Mini => vu0::binary(vu0::Fmac::Mini, v0, v1, 0),
                    VuOpKind::Madd => vu0::binary(vu0::Fmac::Madd, v1, v2, v0),
                    VuOpKind::Msub => vu0::binary(vu0::Fmac::Msub, v1, v2, v0),
                    VuOpKind::Abs => vu0::vu_abs(v0),
                    VuOpKind::Itof => vu0::vu_itof(v0, *shift),
                    VuOpKind::Ftoi => vu0::vu_ftoi(v0, *shift),
                    VuOpKind::Div => vu0::vu_div(v0, v1),
                    VuOpKind::Sqrt => vu0::vu_sqrt(v0),
                    VuOpKind::Rsqrt => vu0::vu_rsqrt(v0, v1),
                })
            }
            ExprKind::IntToFloat(v) => {
                let x = self.evaluate(*v, args, env)?;
                Ok(to_bits(f32r(s32(x) as f64)))
            }
            ExprKind::FloatToInt(v) => {
                let bits = self.evaluate(*v, args, env)? & M32;
                if (bits & 0x7F80_0000) <= 0x4E80_0000 {
                    Ok((from_bits(bits).trunc() as i64 as u64) & M32)
                } else if bits & 0x8000_0000 != 0 {
                    Ok(0x8000_0000)
                } else {
                    Ok(0x7FFF_FFFF)
                }
            }
            ExprKind::FloatPredicate { op, left, right } => {
                if *op == FloatPredOp::False {
                    return Ok(0);
                }
                let a = from_bits(self.evaluate(*left, args, env)?);
                let b = from_bits(self.evaluate(*right, args, env)?);
                let ok = match op {
                    FloatPredOp::Eq => a == b,
                    FloatPredOp::Lt => a < b,
                    FloatPredOp::Le => a <= b,
                    FloatPredOp::False => false,
                };
                Ok(if ok { 1 } else { 0 })
            }
            ExprKind::Not1(v) => Ok(if self.evaluate(*v, args, env)? == 0 { 1 } else { 0 }),
            ExprKind::SignExtend32(v) => Ok(sx32(self.evaluate(*v, args, env)?)),
            ExprKind::Not(v) => Ok(!self.evaluate(*v, args, env)?),
            ExprKind::Select { condition, when_true, when_false } => {
                let taken = self.evaluate(*condition, args, env)? != 0;
                self.evaluate(if taken { *when_true } else { *when_false }, args, env)
            }
            ExprKind::Predicate { op, left, right } => {
                let a = self.evaluate(*left, args, env)?;
                let b = self.evaluate(*right, args, env)?;
                let ok = match op {
                    PredOp::Ltu => a < b,
                    PredOp::Geu => a >= b,
                    PredOp::Eq => s64(a) == s64(b),
                    PredOp::Ne => s64(a) != s64(b),
                    PredOp::Lt => s64(a) < s64(b),
                    PredOp::Le => s64(a) <= s64(b),
                    PredOp::Gt => s64(a) > s64(b),
                    PredOp::Ge => s64(a) >= s64(b),
                };
                Ok(if ok { 1 } else { 0 })
            }
        }
    }

    pub fn constant_truth(&self, id: ExprId) -> Option<bool> {
        if !self.is_const_only(id) {
            return None;
        }
        let mut env = NullEnv;
        self.evaluate(id, &[0, 0, 0, 0], &mut env).ok().map(|v| v != 0)
    }

    // -- C++ rendering with optional load/arg hooks -----------------------

    pub fn render_with<H: RenderHooks>(&self, id: ExprId, hooks: &mut H) -> Result<String, String> {
        match self.kind(id) {
            ExprKind::Arg(i) => Ok(hooks.render_arg(*i)),
            ExprKind::Const(v) => Ok(render_const(*v)),
            ExprKind::Load { address, size, signed, epoch } => {
                hooks.render_load(self, id, *address, *size, *signed, *epoch)
            }
            ExprKind::CallResult { index, register, .. } => {
                Ok(if *register == 2 { format!("r{}", index) } else { format!("rf{}", index) })
            }
            ExprKind::Var { loop_id, register } => {
                Ok(format!("l{}_{}", loop_id, register_name(*register)))
            }
            ExprKind::LoopExit { loop_id, index } => Ok(format!("l{}_exit == {}", loop_id, index)),
            ExprKind::Temp(name) => Ok(name.clone()),
            ExprKind::Binary { op, left, right } => {
                let level = op.precedence();
                if matches!(op, BinOp::Sar | BinOp::Dsar) {
                    let (cast, bits) = if *op == BinOp::Sar { ("s32", 32) } else { ("s64", 64) };
                    let l = self.wrap_with(*left, ATOM_PRECEDENCE, hooks)?;
                    let r = self.shift_amount_with(*right, bits, hooks)?;
                    return Ok(format!("(u64)(({}){} >> {})", cast, l, r));
                }
                if matches!(op, BinOp::Shl | BinOp::Shr | BinOp::Dshl | BinOp::Dshr) {
                    let bits = if matches!(op, BinOp::Shl | BinOp::Shr) { 32 } else { 64 };
                    let mut left_str = self.wrap_with(*left, level, hooks)?;
                    if let ExprKind::Const(lv) = *self.kind(*left) {
                        if s64(lv) < 0 {
                            left_str = format!("0x{:X}ull", lv);
                        } else {
                            let base = render_const(lv);
                            left_str = format!("{}ull", base.trim_start_matches('-'));
                        }
                    }
                    if matches!(self.kind(*left), ExprKind::Binary { op: BinOp::Add | BinOp::Sub, .. }) {
                        left_str = format!("({})", left_str);
                    }
                    if *op == BinOp::Shr && !self.fits_u32(*left) {
                        left_str = format!("({} & 0xFFFFFFFF)", self.render_with(*left, hooks)?);
                    }
                    if matches!(op, BinOp::Dshl | BinOp::Dshr) && self.narrow_in_cpp(*left) {
                        left_str = format!("(u64){}", self.wrap_with(*left, ATOM_PRECEDENCE, hooks)?);
                    }
                    let r = self.shift_amount_with(*right, bits, hooks)?;
                    return Ok(format!("{} {} {}", left_str, op.symbol(), r));
                }
                let l = self.wrap_with(*left, level, hooks)?;
                let r = self.wrap_with(*right, level + 1, hooks)?;
                Ok(format!("{} {} {}", l, op.symbol(), r))
            }
            ExprKind::Compare { op, left, right } => {
                let pop = match op { CmpOp::Lt => PredOp::Lt, CmpOp::Ltu => PredOp::Ltu };
                Ok(format!("(u64)({})", self.render_order_with(pop, *left, *right, "<", 6, hooks)?))
            }
            ExprKind::FloatOp { op, left, right, third } => {
                let name = op.cpp_name();
                let l = self.float_operand_with(*left, hooks)?;
                if let (Some(r), Some(t)) = (right, third) {
                    let rs = self.float_operand_with(*r, hooks)?;
                    let ts = self.float_operand_with(*t, hooks)?;
                    return Ok(format!("{}({}, {}, {})", name, l, rs, ts));
                }
                if let Some(r) = right {
                    let rs = self.float_operand_with(*r, hooks)?;
                    return Ok(format!("{}({}, {})", name, l, rs));
                }
                Ok(format!("{}({})", name, l))
            }
            ExprKind::IntDiv { op, left, right } => {
                let l = self.render_with(*left, hooks)?;
                let r = self.render_with(*right, hooks)?;
                Ok(format!("{}({}, {})", op.cpp_name(), l, r))
            }
            ExprKind::VuOp { op, left, right, third, shift } => {
                let mut parts = vec![self.float_operand_with(*left, hooks)?];
                if let Some(r) = right { parts.push(self.float_operand_with(*r, hooks)?); }
                if let Some(t) = third { parts.push(self.float_operand_with(*t, hooks)?); }
                if matches!(op, VuOpKind::Itof | VuOpKind::Ftoi) {
                    parts.push(shift.to_string());
                }
                Ok(format!("{}({})", op.cpp_name(), parts.join(", ")))
            }
            ExprKind::IntToFloat(v) => {
                if let ExprKind::Const(cv) = *self.kind(*v) {
                    Ok(format!("FloatFromInt({})", s32(cv)))
                } else {
                    Ok(format!("FloatFromInt({})", self.render_with(*v, hooks)?))
                }
            }
            ExprKind::FloatToInt(v) => {
                Ok(format!("IntFromFloat({})", self.float_operand_with(*v, hooks)?))
            }
            ExprKind::FloatPredicate { op, left, right } => {
                if *op == FloatPredOp::False {
                    return Ok("false".to_string());
                }
                let l = self.float_operand_with(*left, hooks)?;
                let r = self.float_operand_with(*right, hooks)?;
                Ok(format!("FloatValue({}) {} FloatValue({})", l, op.symbol(), r))
            }
            ExprKind::Not1(v) => Ok(format!("!({})", self.render_with(*v, hooks)?)),
            ExprKind::SignExtend32(v) => {
                Ok(format!("(u64)(s32){}", self.wrap_with(*v, ATOM_PRECEDENCE, hooks)?))
            }
            ExprKind::Not(v) => Ok(format!("~{}", self.wrap_with(*v, ATOM_PRECEDENCE, hooks)?)),
            ExprKind::Select { condition, when_true, when_false } => {
                let c = self.wrap_with(*condition, 7, hooks)?;
                let t = self.wrap_with(*when_true, 7, hooks)?;
                let f = self.wrap_with(*when_false, 7, hooks)?;
                Ok(format!("{} ? {} : {}", c, t, f))
            }
            ExprKind::Predicate { op, left, right } => {
                self.render_order_with(*op, *left, *right, op.symbol(), 7, hooks)
            }
        }
    }

    fn wrap_with<H: RenderHooks>(&self, id: ExprId, limit: u8, hooks: &mut H) -> Result<String, String> {
        let text = self.render_with(id, hooks)?;
        if self.precedence(id) < limit {
            Ok(format!("({})", text))
        } else {
            Ok(text)
        }
    }

    fn shift_amount_with<H: RenderHooks>(&self, id: ExprId, bits: u64, hooks: &mut H) -> Result<String, String> {
        let mask = bits - 1;
        if let ExprKind::Const(v) = *self.kind(id) {
            return Ok((v & mask).to_string());
        }
        Ok(format!("({} & {})", self.render_with(id, hooks)?, mask))
    }

    fn signed_operand_with<H: RenderHooks>(&self, id: ExprId, hooks: &mut H) -> Result<String, String> {
        match *self.kind(id) {
            ExprKind::Const(v) => Ok(signed_literal(v)),
            ExprKind::SignExtend32(inner) => {
                Ok(format!("(s32){}", self.wrap_with(inner, ATOM_PRECEDENCE, hooks)?))
            }
            _ => Ok(format!("(s64){}", self.wrap_with(id, ATOM_PRECEDENCE, hooks)?)),
        }
    }

    fn render_order_with<H: RenderHooks>(
        &self,
        op: PredOp,
        left: ExprId,
        right: ExprId,
        symbol: &str,
        level: u8,
        hooks: &mut H,
    ) -> Result<String, String> {
        if matches!(op, PredOp::Eq | PredOp::Ne | PredOp::Ltu | PredOp::Geu)
            || (self.nonnegative(left) && self.nonnegative(right))
        {
            let l = self.wrap_with(left, level, hooks)?;
            let r = self.wrap_with(right, level + 1, hooks)?;
            Ok(format!("{} {} {}", l, symbol, r))
        } else {
            let l = self.signed_operand_with(left, hooks)?;
            let r = self.signed_operand_with(right, hooks)?;
            Ok(format!("{} {} {}", l, symbol, r))
        }
    }

    fn float_operand_with<H: RenderHooks>(&self, id: ExprId, hooks: &mut H) -> Result<String, String> {
        let ExprKind::Const(v) = *self.kind(id) else {
            return self.render_with(id, hooks);
        };
        Ok(format_float_const((v & M32) as u32))
    }
}

pub trait EvalEnv {
    fn read(&mut self, addr: u32, size: usize, signed: bool, epoch: u32) -> Result<u64, String>;
    fn call_result(&self, index: u32) -> Result<u64, String>;
    fn call_float_result(&self, index: u32) -> Result<u64, String>;
    fn var(&self, loop_id: u32, register: u16) -> Result<u64, String>;
    fn exit_taken(&self, loop_id: u32) -> Option<u32>;
}

struct NullEnv;
impl EvalEnv for NullEnv {
    fn read(&mut self, _: u32, _: usize, _: bool, _: u32) -> Result<u64, String> { Err("no memory".into()) }
    fn call_result(&self, _: u32) -> Result<u64, String> { Err("no call result".into()) }
    fn call_float_result(&self, _: u32) -> Result<u64, String> { Err("no call float result".into()) }
    fn var(&self, _: u32, _: u16) -> Result<u64, String> { Err("no var".into()) }
    fn exit_taken(&self, _: u32) -> Option<u32> { None }
}

pub trait RenderHooks {
    fn render_arg(&mut self, index: u8) -> String;
    fn render_load(
        &mut self,
        arena: &ExprArena,
        node: ExprId,
        address: ExprId,
        size: u8,
        signed: bool,
        epoch: u32,
    ) -> Result<String, String>;
}

pub struct HelperRenderHooks;

impl RenderHooks for HelperRenderHooks {
    fn render_arg(&mut self, index: u8) -> String {
        arg_name(index)
    }

    fn render_load(
        &mut self,
        arena: &ExprArena,
        _node: ExprId,
        address: ExprId,
        size: u8,
        signed: bool,
        _epoch: u32,
    ) -> Result<String, String> {
        let reader = reader_name(size, signed)
            .ok_or_else(|| format!("no reader for {}-byte load", size))?;
        let addr = arena.render_with(address, self)?;
        Ok(format!("{}({})", reader, addr))
    }
}

pub fn reader_name(size: u8, signed: bool) -> Option<&'static str> {
    Some(match (size, signed) {
        (1, true) => "ReadS8", (1, false) => "ReadU8",
        (2, true) => "ReadS16", (2, false) => "ReadU16",
        (4, true) => "ReadS32", (4, false) => "ReadU32",
        (8, false) => "ReadU64",
        _ => return None,
    })
}

pub fn writer_name(size: u8) -> Option<&'static str> {
    Some(match size {
        1 => "Write8", 2 => "Write16", 4 => "Write32", 8 => "Write64",
        _ => return None,
    })
}

#[inline]
fn within_s32(bounds: Option<(i64, i64)>) -> bool {
    matches!(bounds, Some((lo, hi)) if lo >= S32_MIN && hi <= S32_MAX)
}

#[inline]
pub fn eval_binary(op: BinOp, a: u64, b: u64) -> u64 {
    match op {
        BinOp::Add => a.wrapping_add(b),
        BinOp::Sub => a.wrapping_sub(b),
        BinOp::Mul => a.wrapping_mul(b),
        BinOp::Shl => a.wrapping_shl((b & 0x1F) as u32),
        BinOp::Shr => (a & M32) >> ((b & 0x1F) as u32),
        BinOp::Sar => (s32(a) >> ((b & 0x1F) as u32)) as u64,
        BinOp::Dshl => a.wrapping_shl((b & 0x3F) as u32),
        BinOp::Dshr => a >> ((b & 0x3F) as u32),
        BinOp::Dsar => (s64(a) >> ((b & 0x3F) as u32)) as u64,
        BinOp::And => a & b,
        BinOp::Or => a | b,
        BinOp::Xor => a ^ b,
    }
}

pub fn arg_name(index: u8) -> String {
    if index == V0_IN {
        "v0_in".to_string()
    } else if index >= FLOAT_ARG_BASE {
        format!("farg{}", index - FLOAT_ARG_BASE)
    } else {
        format!("arg{}", index)
    }
}

const REG_NAMES: [&str; 32] = [
    "zero", "at", "v0", "v1", "a0", "a1", "a2", "a3",
    "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7",
    "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
    "t8", "t9", "k0", "k1", "gp", "sp", "fp", "ra",
];

pub fn register_name(index: u16) -> String {
    if index < 32 {
        return REG_NAMES[index as usize].to_string();
    }
    if index == REG_HI { return "hi".to_string(); }
    if index == REG_LO { return "lo".to_string(); }
    if index == FP_COND { return "fcc".to_string(); }
    if index == FP_ACC { return "facc".to_string(); }
    if (UPPER_BASE..UPPER_BASE + 32).contains(&index) {
        return format!("{}_hi", REG_NAMES[(index - UPPER_BASE) as usize]);
    }
    if (VF_BASE..VC_BASE).contains(&index) {
        let reg = (index - VF_BASE) / 4;
        let lane = ['x', 'y', 'z', 'w'][((index - VF_BASE) % 4) as usize];
        return format!("vf{}{}", reg, lane);
    }
    if (VC_BASE..VACC_BASE).contains(&index) {
        return format!("vc{}", index - VC_BASE);
    }
    if (VACC_BASE..VACC_BASE + 4).contains(&index) {
        return format!("vacc{}", ['x', 'y', 'z', 'w'][(index - VACC_BASE) as usize]);
    }
    if index >= FPR_BASE {
        return format!("f{}", index - FPR_BASE);
    }
    format!("r{}", index)
}

pub fn render_const(value: u64) -> String {
    let s = s64(value);
    if -256 < s && s < 256 {
        s.to_string()
    } else {
        format!("0x{:X}", value)
    }
}

pub fn signed_literal(value: u64) -> String {
    let s = s64(value);
    if s == i64::MIN {
        return "INT64_MIN".to_string();
    }
    if s < 0 {
        return s.to_string();
    }
    render_const(value)
}

unsafe extern "C" {
    fn snprintf(s: *mut u8, n: usize, format: *const u8, ...) -> i32;
}

/// Format float constant matching Python's symexec._float_operand.
pub fn format_float_const(bits: u32) -> String {
    let val = f32::from_bits(bits) as f64;
    if val.is_nan() || val.is_infinite() {
        return format!("0x{:08X}", bits);
    }
    let mut text = String::new();
    let mut buf = [0u8; 64];
    for digits in 1..10i32 {
        let len = unsafe { snprintf(buf.as_mut_ptr(), buf.len(), b"%.*g\0".as_ptr(), digits, val) };
        if len > 0 && (len as usize) < buf.len() {
            let s = std::str::from_utf8(&buf[..len as usize]).unwrap_or("0");
            text = s.to_string();
            if let Ok(parsed) = s.parse::<f64>() {
                if (parsed as f32).to_bits() == bits {
                    break;
                }
            }
        }
    }
    if !text.contains('.') && !text.contains('e') && !text.contains('n') {
        text.push_str(".0");
    }
    format!("FloatBits({}f)", text)
}
