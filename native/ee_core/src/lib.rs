//! The run loop of ps2decomp's R5900 interpreter (emu.py), in Rust.
//!
//! Only the loop and the common instructions live here. Everything else stays
//! with the Python interpreter, which remains the reference:
//!   - memory is the Python `Memory` object: loads and stores go to its own
//!     bytearray, and stores append to its own journal list, so rollback,
//!     undo_to and the effect digests work unchanged;
//!   - decoding is the Python decoder's (`Machine._decode`), cached by address
//!     and word, so the two can never disagree on what an instruction is;
//!   - an instruction this file does not implement (MMI, traps, syscalls, the
//!     COP2 operations vu0.py refuses, a branch whose delay slot is one of
//!     those...) is run by the Python
//!     `Machine.step` itself, with the register state handed over and back.
//! Every handler below mirrors the Python handler of the same name in emu.py.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList};
use std::cell::RefCell;
use std::collections::HashMap;

mod vu0;
use vu0::{Vu, V};

const M32: u64 = 0xFFFF_FFFF;
const SENTINEL: u64 = 0xDEAD_0000;
const PAGE_SIZE: i64 = 0x1000;
const PAGE_MASK: i64 = PAGE_SIZE - 1;
const FLOAT_MAX: f64 = 3.4028234663852886e38; // 0x7F7FFFFF
const FCR31_CONDITION: u64 = 1 << 23;
const FPU_IMPLEMENTATION: u64 = 0x2E00;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum K {
    Slow, // run by Python's step()
    Cop2(V),
    Lqc2, Sqc2,
    Nop,
    // control transfers
    J, B, Jal, Jr, Jalr,
    Beq, Bne, Beql, Bnel, Blez, Bgtz, Blezl, Bgtzl, Bltz, Bgez, Bltzl, Bgezl, Bltzal, Bgezal,
    Bc0t, Bc0tl, Bc0f, Bc0fl, Bc1t, Bc1tl, Bc1f, Bc1fl,
    // integer
    Addiu, Daddiu, Lui, Andi, Ori, Xori, Slti, Sltiu,
    Addu, Subu, And, Or, Xor, Nor, Daddu, Dsubu, Slt, Sltu, Movz, Movn,
    Sll, Srl, Sra, Sllv, Srlv, Srav, Dsll, Dsrl, Dsra, Dsll32, Dsrl32, Dsra32, Dsllv, Dsrlv, Dsrav,
    Mult, Multu, Div, Divu, Mfhi, Mflo, Mthi, Mtlo, Madd, Maddu,
    Mult1, Multu1, Div1, Divu1, Mfhi1, Mflo1, Mthi1, Mtlo1, Madd1, Maddu1,
    // memory
    Lb, Lbu, Lh, Lhu, Lw, Lwu, Ld, Sb, Sh, Sw, Sd, Lq, Sq,
    Lwl, Lwr, Ldl, Ldr, Swl, Swr, Sdl, Sdr,
    // COP1
    Lwc1, Swc1, Mtc1, Mfc1, Cfc1, Ctc1,
    AddS, SubS, MulS, DivS, MaxS, MinS, MovS, NegS, AbsS, SqrtS, CvtWS, CvtSW,
    CEqS, CLtS, CLeS, CFS, AddaS, SubaS, MulaS, MaddaS, MsubaS, MaddS, MsubS,
}

fn kind_of(mnemonic: &str, raw: u32, vu_supported: bool) -> K {
    use K::*;
    // emu._execute's order: no-effect first, then COP2, then the handlers.
    match mnemonic {
        "nop" | "sync" | "cache" | "pref" => return Nop,
        _ => {}
    }
    if raw >> 26 == 0x12 {
        return match vu0::classify(mnemonic, raw, vu_supported) { Some(v) => Cop2(v), None => Slow };
    }
    match mnemonic {
        "j" => J, "b" => B, "jal" => Jal, "jr" => Jr, "jalr" => Jalr,
        "beq" => Beq, "bne" => Bne, "beql" => Beql, "bnel" => Bnel,
        "blez" => Blez, "bgtz" => Bgtz, "blezl" => Blezl, "bgtzl" => Bgtzl,
        "bltz" => Bltz, "bgez" => Bgez, "bltzl" => Bltzl, "bgezl" => Bgezl,
        "bltzal" => Bltzal, "bgezal" => Bgezal,
        "bc0t" => Bc0t, "bc0tl" => Bc0tl, "bc0f" => Bc0f, "bc0fl" => Bc0fl,
        "bc1t" => Bc1t, "bc1tl" => Bc1tl, "bc1f" => Bc1f, "bc1fl" => Bc1fl,
        "addiu" | "addi" => Addiu, "daddiu" | "daddi" => Daddiu, "lui" => Lui,
        "andi" => Andi, "ori" => Ori, "xori" => Xori, "slti" => Slti, "sltiu" => Sltiu,
        "addu" | "add" => Addu, "subu" | "sub" => Subu, "and" => And, "or" => Or,
        "xor" => Xor, "nor" => Nor, "daddu" | "dadd" => Daddu, "dsubu" | "dsub" => Dsubu,
        "slt" => Slt, "sltu" => Sltu, "movz" => Movz, "movn" => Movn,
        "sll" => Sll, "srl" => Srl, "sra" => Sra, "sllv" => Sllv, "srlv" => Srlv, "srav" => Srav,
        "dsll" => Dsll, "dsrl" => Dsrl, "dsra" => Dsra, "dsll32" => Dsll32, "dsrl32" => Dsrl32,
        "dsra32" => Dsra32, "dsllv" => Dsllv, "dsrlv" => Dsrlv, "dsrav" => Dsrav,
        "mult" => Mult, "multu" => Multu, "div" => Div, "divu" => Divu,
        "mfhi" => Mfhi, "mflo" => Mflo, "mthi" => Mthi, "mtlo" => Mtlo,
        "madd" => Madd, "maddu" => Maddu,
        "mult1" => Mult1, "multu1" => Multu1, "div1" => Div1, "divu1" => Divu1,
        "mfhi1" => Mfhi1, "mflo1" => Mflo1, "mthi1" => Mthi1, "mtlo1" => Mtlo1,
        "madd1" => Madd1, "maddu1" => Maddu1,
        "lb" => Lb, "lbu" => Lbu, "lh" => Lh, "lhu" => Lhu, "lw" => Lw, "lwu" => Lwu, "ld" => Ld,
        "sb" => Sb, "sh" => Sh, "sw" => Sw, "sd" => Sd, "lq" => Lq, "sq" => Sq,
        "lwl" => Lwl, "lwr" => Lwr, "ldl" => Ldl, "ldr" => Ldr,
        "swl" => Swl, "swr" => Swr, "sdl" => Sdl, "sdr" => Sdr,
        "lwc1" => Lwc1, "swc1" => Swc1, "mtc1" => Mtc1, "mfc1" => Mfc1, "cfc1" => Cfc1, "ctc1" => Ctc1,
        "add.s" => AddS, "sub.s" => SubS, "mul.s" => MulS, "div.s" => DivS,
        "max.s" => MaxS, "min.s" => MinS, "mov.s" => MovS, "neg.s" => NegS, "abs.s" => AbsS,
        "sqrt.s" => SqrtS, "cvt.w.s" => CvtWS, "cvt.s.w" => CvtSW,
        "c.eq.s" => CEqS, "c.lt.s" => CLtS, "c.le.s" => CLeS, "c.f.s" => CFS,
        "adda.s" => AddaS, "suba.s" => SubaS, "mula.s" => MulaS, "madda.s" => MaddaS,
        "msuba.s" => MsubaS, "madd.s" => MaddS, "msub.s" => MsubS,
        "lqc2" => Lqc2, "sqc2" => Sqc2,
        _ => Slow,
    }
}

#[derive(Clone, Copy)]
struct Op {
    word: u32,
    kind: K,
    valid: bool,
    delay: bool,
    likely: bool,
    call: bool,
    rs: usize,
    rt: usize,
    rd: usize,
    imm: i64,
    target: i64,
    raw: u32,
}

impl Op {
    fn is_branch_kind(&self) -> bool {
        use K::*;
        matches!(self.kind, J | B | Jal | Jr | Jalr | Beq | Bne | Beql | Bnel | Blez | Bgtz
            | Blezl | Bgtzl | Bltz | Bgez | Bltzl | Bgezl | Bltzal | Bgezal
            | Bc0t | Bc0tl | Bc0f | Bc0fl | Bc1t | Bc1tl | Bc1f | Bc1fl)
    }
    fn fd(&self) -> usize { ((self.raw >> 6) & 0x1F) as usize }
    fn fs(&self) -> usize { ((self.raw >> 11) & 0x1F) as usize }
    fn ft(&self) -> usize { ((self.raw >> 16) & 0x1F) as usize }
}

struct IdHash(u64);
impl std::hash::Hasher for IdHash {
    fn finish(&self) -> u64 { self.0.wrapping_mul(0x9E37_79B9_7F4A_7C15) }
    fn write(&mut self, _: &[u8]) { unreachable!() }
    fn write_u64(&mut self, n: u64) { self.0 = n }
}
#[derive(Default, Clone, Copy)]
struct BuildId;
impl std::hash::BuildHasher for BuildId {
    type Hasher = IdHash;
    fn build_hasher(&self) -> IdHash { IdHash(0) }
}

thread_local! {
    // Decoded instructions by address, like emu._DECODED: decoding is a pure
    // function of (word, address), so one cache serves every Machine.
    static DECODED: RefCell<HashMap<u64, Op, BuildId>> = RefCell::new(HashMap::with_hasher(BuildId));
}

/// Why a run stopped early. Turned into the Python exception emu.py raises.
enum Stop {
    Fault { addr: i64, size: i64, store: bool },
    Emu(String),
    Limit(String),
    Unsupported { addr: u64, word: u32, mnemonic: String },
    Py(PyErr),
}
impl From<PyErr> for Stop {
    fn from(e: PyErr) -> Self { Stop::Py(e) }
}
type R<T> = Result<T, Stop>;

struct Mem<'py> {
    obj: Bound<'py, PyAny>,
    buf: Bound<'py, PyByteArray>,
    base: i64,
    size: i64,
    windows: Vec<(i64, i64, i64)>,
    pages: Bound<'py, PyDict>,
    page_cache: HashMap<i64, Option<i64>, BuildId>,
    journal: Option<Bound<'py, PyList>>,
    jbytes: i64,
    jlimit: i64,
    watch_zero: bool,
    last_zero: Option<i64>, // Some: changed during this run
}

impl<'py> Mem<'py> {
    fn load(obj: Bound<'py, PyAny>) -> PyResult<Self> {
        let buf = obj.getattr("bytes")?.cast_into::<PyByteArray>()?;
        let mut windows = Vec::new();
        for w in obj.getattr("windows")?.try_iter()? {
            let (s, e, a): (i64, i64, i64) = w?.extract()?;
            windows.push((s, e, a));
        }
        let journal = obj.getattr("_journal")?;
        let journal = if journal.is_none() { None } else { Some(journal.cast_into::<PyList>()?) };
        let jbytes = if journal.is_some() { obj.getattr("_journal_bytes")?.extract()? } else { 0 };
        Ok(Mem {
            base: obj.getattr("base")?.extract()?,
            size: obj.getattr("size")?.extract()?,
            windows,
            pages: obj.getattr("pages")?.cast_into::<PyDict>()?,
            page_cache: HashMap::with_hasher(BuildId),
            journal,
            jbytes,
            jlimit: obj.getattr("JOURNAL_LIMIT")?.extract()?,
            watch_zero: obj.getattr("watch_zero")?.is_truthy()?,
            last_zero: None,
            buf,
            obj,
        })
    }

    /// Hand the counters Python keeps back to the Memory object.
    fn store(&mut self) -> PyResult<()> {
        if self.journal.is_some() {
            self.obj.setattr("_journal_bytes", self.jbytes)?;
        }
        if let Some(a) = self.last_zero.take() {
            self.obj.setattr("last_zero_read", a)?;
        }
        Ok(())
    }

    /// Take them back after Python ran a step (it may have changed them).
    fn reload(&mut self) -> PyResult<()> {
        self.buf = self.obj.getattr("bytes")?.cast_into::<PyByteArray>()?;
        let journal = self.obj.getattr("_journal")?;
        self.journal = if journal.is_none() { None } else { Some(journal.cast_into::<PyList>()?) };
        self.jbytes = if self.journal.is_some() { self.obj.getattr("_journal_bytes")?.extract()? } else { 0 };
        Ok(())
    }

    // Memory._offset
    fn offset(&mut self, addr: i64, size: i64, store: bool) -> R<usize> {
        let off = addr - self.base;
        if 0 <= off && off + size <= self.size {
            return Ok(off as usize);
        }
        for &(start, end, at) in &self.windows {
            if start <= addr && addr + size <= end {
                return Ok((at + addr - start) as usize);
            }
        }
        let page = addr & !PAGE_MASK;
        let at = match self.page_cache.get(&page) {
            Some(v) => *v,
            None => {
                let v = match self.pages.get_item(page)? {
                    Some(x) => Some(x.extract::<i64>()?),
                    None => None,
                };
                self.page_cache.insert(page, v);
                v
            }
        };
        if let Some(at) = at {
            if (addr & PAGE_MASK) + size <= PAGE_SIZE {
                return Ok((at + (addr & PAGE_MASK)) as usize);
            }
        }
        Err(Stop::Fault { addr, size, store })
    }

    fn bytes(&self) -> &mut [u8] {
        // Safe while the GIL is held and nothing resizes the bytearray: only
        // Python code does (map_page, unmap_to), never during a run.
        unsafe { self.buf.as_bytes_mut() }
    }

    fn read_int(&mut self, addr: i64, size: i64, signed: bool) -> R<i64> {
        let off = self.offset(addr, size, false)?;
        let b = &self.bytes()[off..off + size as usize];
        let mut v: u64 = 0;
        for (i, x) in b.iter().enumerate() {
            v |= (*x as u64) << (8 * i);
        }
        let value = if signed && size < 8 {
            let shift = 64 - 8 * size;
            (((v << shift) as i64) >> shift) as i64
        } else {
            v as i64 // size 8 unsigned: the u64 bits; callers mask to 64 bits
        };
        if self.watch_zero && value == 0 && size == 4 {
            self.last_zero = Some(addr);
        }
        Ok(value)
    }

    /// The raw word at `addr` without read_int's side effects, or None.
    fn peek_word(&mut self, addr: i64) -> Option<u32> {
        match self.offset(addr, 4, false) {
            Ok(off) => {
                let b = &self.bytes()[off..off + 4];
                Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            Err(_) => None,
        }
    }

    fn write(&mut self, addr: i64, payload: &[u8]) -> R<()> {
        let n = payload.len();
        let off = self.offset(addr, n as i64, true)?;
        if let Some(journal) = &self.journal {
            self.jbytes += n as i64;
            if self.jbytes > self.jlimit {
                return Err(Stop::Emu(format!("a test wrote more than {} bytes", self.jlimit)));
            }
            let py = journal.py();
            let previous = PyBytes::new(py, &self.bytes()[off..off + n]);
            journal.append((off, previous))?;
        }
        self.bytes()[off..off + n].copy_from_slice(payload);
        Ok(())
    }

    fn write_int(&mut self, addr: i64, value: u64, size: usize) -> R<()> {
        let b = value.to_le_bytes();
        self.write(addr, &b[..size])
    }
}

struct Cpu {
    regs: [u64; 32],
    regs_hi: [u64; 32],
    hi: u64, lo: u64, hi1: u64, lo1: u64,
    fpr: [u64; 32],
    fp_cond: bool,
    fp_acc: u64,
    pc: u64,
    code_start: u64,
    code_end: u64,
    stubbed_calls: i64,
    executed: i64,
}

fn list_u64(obj: &Bound<'_, PyAny>, out: &mut [u64; 32]) -> PyResult<()> {
    let list = obj.cast::<PyList>()?;
    if list.len() != 32 {
        return Err(PyRuntimeError::new_err("register list is not 32 long"));
    }
    for (i, item) in list.iter().enumerate() {
        out[i] = item.extract()?;
    }
    Ok(())
}

fn store_list(obj: &Bound<'_, PyAny>, values: &[u64; 32]) -> PyResult<()> {
    let list = obj.cast::<PyList>()?;
    for (i, v) in values.iter().enumerate() {
        list.set_item(i, *v)?;
    }
    Ok(())
}

impl Cpu {
    fn load(m: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut c = Cpu {
            regs: [0; 32], regs_hi: [0; 32], hi: 0, lo: 0, hi1: 0, lo1: 0, fpr: [0; 32],
            fp_cond: false, fp_acc: 0, pc: 0, code_start: 0, code_end: 0, stubbed_calls: 0,
            executed: 0,
        };
        c.reload(m)?;
        c.code_start = m.getattr("code_start")?.extract()?;
        c.code_end = m.getattr("code_end")?.extract()?;
        c.executed = m.getattr("instructions_executed")?.extract()?;
        Ok(c)
    }

    fn reload(&mut self, m: &Bound<'_, PyAny>) -> PyResult<()> {
        list_u64(&m.getattr("regs")?, &mut self.regs)?;
        list_u64(&m.getattr("regs_hi")?, &mut self.regs_hi)?;
        list_u64(&m.getattr("fpr")?, &mut self.fpr)?;
        self.hi = m.getattr("hi")?.extract()?;
        self.lo = m.getattr("lo")?.extract()?;
        self.hi1 = m.getattr("hi1")?.extract()?;
        self.lo1 = m.getattr("lo1")?.extract()?;
        self.fp_cond = m.getattr("fp_cond")?.is_truthy()?;
        self.fp_acc = m.getattr("fp_acc")?.extract()?;
        self.pc = m.getattr("pc")?.extract()?;
        self.stubbed_calls = m.getattr("stubbed_calls")?.extract()?;
        Ok(())
    }

    fn store(&self, m: &Bound<'_, PyAny>, with_executed: bool) -> PyResult<()> {
        store_list(&m.getattr("regs")?, &self.regs)?;
        store_list(&m.getattr("regs_hi")?, &self.regs_hi)?;
        store_list(&m.getattr("fpr")?, &self.fpr)?;
        m.setattr("hi", self.hi)?;
        m.setattr("lo", self.lo)?;
        m.setattr("hi1", self.hi1)?;
        m.setattr("lo1", self.lo1)?;
        m.setattr("fp_cond", self.fp_cond)?;
        m.setattr("fp_acc", self.fp_acc)?;
        m.setattr("pc", self.pc)?;
        m.setattr("stubbed_calls", self.stubbed_calls)?;
        if with_executed {
            m.setattr("instructions_executed", self.executed)?;
        }
        Ok(())
    }

    #[inline] fn get(&self, i: usize) -> u64 { if i == 0 { 0 } else { self.regs[i] } }
    #[inline] fn set(&mut self, i: usize, v: u64) { if i != 0 { self.regs[i] = v } }
    #[inline] fn get32(&self, i: usize) -> u64 { self.get(i) & M32 }
    #[inline] fn set32(&mut self, i: usize, v: u64) { self.set(i, sx32(v)) }
    fn is_code(&self, a: u64) -> bool { self.code_start <= a && a < self.code_end }
}

#[inline] fn sx32(v: u64) -> u64 { (v as u32) as i32 as i64 as u64 }
#[inline] fn s32(v: u64) -> i64 { (v as u32) as i32 as i64 }
#[inline] fn s64(v: u64) -> i64 { v as i64 }

// -- floats, as emu.py's helpers ------------------------------------------
#[inline] fn from_bits(b: u64) -> f64 { f32::from_bits((b & M32) as u32) as f64 }
#[inline] fn f32r(v: f64) -> f64 {
    if v.is_nan() { return 0.0; }
    if v > FLOAT_MAX { return FLOAT_MAX; }
    if v < -FLOAT_MAX { return -FLOAT_MAX; }
    (v as f32) as f64
}
#[inline] fn to_bits(v: f64) -> u64 { (v as f32).to_bits() as u64 }

unsafe extern "C" {
    fn pow(x: f64, y: f64) -> f64;
}

/// Python's `a ** 0.5` for a >= 0 (float_pow's special cases, then C pow).
fn py_sqrt(a: f64) -> f64 {
    if a == 0.0 { return 0.0; }
    if a.is_infinite() { return f64::INFINITY; }
    // black_box: keep LLVM from turning pow(x, 0.5) into sqrt(x).
    unsafe { pow(a, std::hint::black_box(0.5)) }
}

fn divide(a: u64, b: u64, signed: bool) -> (u64, u64) {
    if signed {
        let (a, b) = (s32(a), s32(b));
        if b == 0 {
            return ((if a < 0 { 1i64 } else { -1i64 }) as u64, a as u64);
        }
        let mut q = a.abs() / b.abs();
        if (a < 0) != (b < 0) { q = -q; }
        return (sx32(q as u64), sx32((a - b * q) as u64));
    }
    let (a, b) = (a & M32, b & M32);
    if b == 0 {
        return (u64::MAX, sx32(a));
    }
    (sx32(a / b), sx32(a % b))
}

struct Run<'py, 'a> {
    py: Python<'py>,
    m: &'a Bound<'py, PyAny>,
    emu: &'a Bound<'py, PyAny>,
    cpu: Cpu,
    mem: Mem<'py>,
    vu: Option<Box<Vu>>, // VU0 state, loaded from Python when first used
}

fn load_vu(m: &Bound<'_, PyAny>) -> PyResult<Box<Vu>> {
    let mut vu = Box::new(Vu { vf: [[0; 4]; 32], vc: [0; 32], vacc: [0; 4] });
    let vf = m.getattr("vf")?;
    let vf = vf.cast::<PyList>()?;
    if vf.len() != 32 { return Err(PyRuntimeError::new_err("vf is not 32 long")); }
    for (i, row) in vf.iter().enumerate() {
        let row = row.cast_into::<PyList>()?;
        if row.len() != 4 { return Err(PyRuntimeError::new_err("a vf row is not 4 long")); }
        for (j, x) in row.iter().enumerate() { vu.vf[i][j] = x.extract()?; }
    }
    list_u64(&m.getattr("vc")?, &mut vu.vc)?;
    let vacc = m.getattr("vacc")?;
    let vacc = vacc.cast::<PyList>()?;
    if vacc.len() != 4 { return Err(PyRuntimeError::new_err("vacc is not 4 long")); }
    for (j, x) in vacc.iter().enumerate() { vu.vacc[j] = x.extract()?; }
    Ok(vu)
}

fn store_vu(m: &Bound<'_, PyAny>, vu: &Vu) -> PyResult<()> {
    let vf = m.getattr("vf")?;
    let vf = vf.cast::<PyList>()?;
    for i in 0..32 {
        let row = vf.get_item(i)?;
        let row = row.cast::<PyList>()?;
        for j in 0..4 {
            // Only what changed: the rows Python replaced stay the objects they are.
            if row.get_item(j)?.extract::<u64>()? != vu.vf[i][j] { row.set_item(j, vu.vf[i][j])?; }
        }
    }
    store_list(&m.getattr("vc")?, &vu.vc)?;
    let vacc = m.getattr("vacc")?;
    let vacc = vacc.cast::<PyList>()?;
    for j in 0..4 { vacc.set_item(j, vu.vacc[j])?; }
    Ok(())
}

impl<'py, 'a> Run<'py, 'a> {
    fn decode(&mut self, pc: u64, word: u32) -> R<Op> {
        let hit = DECODED.with(|d| d.borrow().get(&pc).copied());
        if let Some(op) = hit {
            if op.word == word {
                return Ok(op);
            }
        }
        let ins = self.m.call_method1("_decode", (word, pc))?;
        let mnemonic: String = ins.getattr("mnemonic")?.extract()?;
        let raw: u32 = ins.getattr("raw")?.extract()?;
        let base = mnemonic.split('.').next().unwrap_or("");
        let supported = raw >> 26 == 0x12
            && self.emu.getattr("vu0")?.getattr("SUPPORTED")?.contains(base)?;
        let op = Op {
            word,
            kind: kind_of(&mnemonic, raw, supported),
            valid: ins.getattr("is_valid")?.is_truthy()?,
            delay: ins.getattr("has_delay_slot")?.is_truthy()?,
            likely: ins.getattr("is_likely")?.is_truthy()?,
            call: ins.getattr("is_call")?.is_truthy()?,
            rs: ins.getattr("rs")?.extract()?,
            rt: ins.getattr("rt")?.extract()?,
            rd: ins.getattr("rd")?.extract()?,
            imm: ins.getattr("imm")?.extract()?,
            target: ins.getattr("target")?.extract()?,
            raw,
        };
        if op.rs > 31 || op.rt > 31 || op.rd > 31 {
            return Err(Stop::Py(PyRuntimeError::new_err("register field out of range")));
        }
        DECODED.with(|d| d.borrow_mut().insert(pc, op));
        Ok(op)
    }

    /// One step by the Python interpreter itself, with the state handed over.
    fn slow_step(&mut self) -> R<()> {
        self.cpu.store(self.m, false)?;
        self.mem.store()?;
        if let Some(vu) = &self.vu { store_vu(self.m, vu)?; }
        let result = self.m.call_method0("step");
        if self.vu.is_some() { self.vu = Some(load_vu(self.m)?); }
        self.cpu.reload(self.m)?;
        self.mem.reload()?;
        self.mem.page_cache.clear();
        result?;
        Ok(())
    }

    // Machine._resolve_transfer: (target, link, nullify)
    fn resolve(&self, op: &Op) -> (Option<u64>, bool, bool) {
        use K::*;
        let c = &self.cpu;
        let pc = c.pc;
        let t = op.target as u64;
        match op.kind {
            J | B => return (Some(t), false, false),
            Jal => return (Some(t), true, false),
            Jr => return (Some(c.get32(op.rs)), false, false),
            Jalr => return (Some(c.get32(op.rs)), true, false),
            Bc0t | Bc0tl => return (Some(t), false, false),
            Bc0f => return (None, false, false),
            Bc0fl => return (Some(pc + 8), false, true),
            Bc1t | Bc1tl | Bc1f | Bc1fl => {
                let taken = if matches!(op.kind, Bc1t | Bc1tl) { c.fp_cond } else { !c.fp_cond };
                if taken { return (Some(t), false, false); }
                return if matches!(op.kind, Bc1tl | Bc1fl) { (Some(pc + 8), false, true) } else { (None, false, false) };
            }
            _ => {}
        }
        let rs = s64(c.get(op.rs));
        let rt = s64(c.get(op.rt));
        let link = op.call;
        let taken = match op.kind {
            Beq | Beql => rs == rt,
            Bne | Bnel => rs != rt,
            Blez | Blezl => rs <= 0,
            Bgtz | Bgtzl => rs > 0,
            Bltz | Bltzl | Bltzal => rs < 0,
            Bgez | Bgezl | Bgezal => rs >= 0,
            _ => unreachable!(),
        };
        if taken { return (Some(t), link, false); }
        if op.likely { return (Some(pc + 8), link, true); }
        (None, link, false)
    }

    fn step(&mut self) -> R<()> {
        let pc = self.cpu.pc;
        if !self.cpu.is_code(pc) {
            return Err(Stop::Emu(format!("execution left the program at 0x{:08X}", pc)));
        }
        let word = self.mem.read_int(pc as i64, 4, false)? as u32;
        let op = self.decode(pc, word)?;
        if !op.valid {
            return Err(Stop::Unsupported { addr: pc, word, mnemonic: ".word".into() });
        }
        if op.delay {
            if !op.is_branch_kind() {
                return self.slow_step();
            }
            let (target, link, nullify) = self.resolve(&op);
            let slot_pc = pc + 4;
            let mut slot = None;
            if !nullify {
                let slot_word = match self.mem.peek_word(slot_pc as i64) {
                    Some(w) => w,
                    None => return self.slow_step(),
                };
                let s = self.decode(slot_pc, slot_word)?;
                if s.delay || s.kind == K::Slow {
                    return self.slow_step();
                }
                slot = Some(s);
            }
            if let Some(s) = slot {
                // The fetch Python makes with read_int (its zero-read watch).
                self.mem.read_int(slot_pc as i64, 4, false)?;
                self.cpu.pc = slot_pc;
                self.execute(&s)?;
            }
            if link {
                self.cpu.set(31, pc + 8);
            }
            self.cpu.pc = target.unwrap_or(pc + 8);
            let indirect = op.kind == K::Jalr || (op.kind == K::Jr && op.rs != 31);
            if indirect {
                let t = target.unwrap();
                if t != SENTINEL && !self.cpu.is_code(t) {
                    self.cpu.stubbed_calls += 1;
                    self.cpu.set(2, 0);
                    self.cpu.pc = if op.kind == K::Jalr { pc + 8 } else { self.cpu.get32(31) };
                }
            }
            return Ok(());
        }
        if op.kind == K::Slow {
            return self.slow_step();
        }
        self.execute(&op)?;
        self.cpu.pc = pc + 4;
        Ok(())
    }

    fn vu(&mut self) -> R<&mut Vu> {
        if self.vu.is_none() {
            self.vu = Some(load_vu(self.m)?);
        }
        Ok(self.vu.as_mut().unwrap())
    }

    fn addr(&self, op: &Op) -> i64 {
        (self.cpu.get32(op.rs).wrapping_add(op.imm as u64) & M32) as i64
    }

    fn execute(&mut self, op: &Op) -> R<()> {
        use K::*;
        let c = &mut self.cpu;
        let (rs, rt, rd) = (op.rs, op.rt, op.rd);
        match op.kind {
            Nop => {}
            Addiu => { let v = c.get32(rs).wrapping_add(op.imm as u64); c.set32(rt, v) }
            Daddiu => { let v = c.get(rs).wrapping_add(op.imm as u64); c.set(rt, v) }
            Lui => c.set32(rt, ((op.imm as u64) & 0xFFFF) << 16),
            Andi => { let v = c.get(rs) & ((op.imm as u64) & 0xFFFF); c.set(rt, v) }
            Ori => { let v = c.get(rs) | ((op.imm as u64) & 0xFFFF); c.set(rt, v) }
            Xori => { let v = c.get(rs) ^ ((op.imm as u64) & 0xFFFF); c.set(rt, v) }
            Slti => { let v = (s64(c.get(rs)) < op.imm) as u64; c.set32(rt, v) }
            Sltiu => { let v = (c.get(rs) < op.imm as u64) as u64; c.set32(rt, v) }
            Addu => { let v = c.get32(rs).wrapping_add(c.get32(rt)); c.set32(rd, v) }
            Subu => { let v = c.get32(rs).wrapping_sub(c.get32(rt)); c.set32(rd, v) }
            And => { let v = c.get(rs) & c.get(rt); c.set(rd, v) }
            Or => { let v = c.get(rs) | c.get(rt); c.set(rd, v) }
            Xor => { let v = c.get(rs) ^ c.get(rt); c.set(rd, v) }
            Nor => { let v = !(c.get(rs) | c.get(rt)); c.set(rd, v) }
            Daddu => { let v = c.get(rs).wrapping_add(c.get(rt)); c.set(rd, v) }
            Dsubu => { let v = c.get(rs).wrapping_sub(c.get(rt)); c.set(rd, v) }
            Slt => { let v = (s64(c.get(rs)) < s64(c.get(rt))) as u64; c.set32(rd, v) }
            Sltu => { let v = (c.get(rs) < c.get(rt)) as u64; c.set32(rd, v) }
            Movz => if c.get(rt) == 0 { let v = c.get(rs); c.set(rd, v) },
            Movn => if c.get(rt) != 0 { let v = c.get(rs); c.set(rd, v) },
            Sll | Srl | Sra | Sllv | Srlv | Srav => {
                let n = if matches!(op.kind, Sllv | Srlv | Srav) { c.get(rs) & 31 } else { op.imm as u64 };
                let v = c.get32(rt);
                let r = match op.kind {
                    Sll | Sllv => ((v as u128) << n) as u64,
                    Srl | Srlv => (v & M32) >> n,
                    _ => (s32(v) >> n) as u64,
                };
                c.set32(rd, r)
            }
            Dsll | Dsrl | Dsra | Dsll32 | Dsrl32 | Dsra32 | Dsllv | Dsrlv | Dsrav => {
                let n = if matches!(op.kind, Dsllv | Dsrlv | Dsrav) { c.get(rs) & 63 } else { op.imm as u64 };
                let n = if matches!(op.kind, Dsll32 | Dsrl32 | Dsra32) { n + 32 } else { n };
                let v = c.get(rt);
                let r = match op.kind {
                    Dsll | Dsll32 | Dsllv => ((v as u128) << n) as u64,
                    Dsrl | Dsrl32 | Dsrlv => ((v as u128) >> n) as u64,
                    _ => ((s64(v) as i128) >> n) as u64,
                };
                c.set(rd, r)
            }
            Mult | Multu | Div | Divu | Mfhi | Mflo | Mthi | Mtlo | Madd | Maddu => self.muldiv(op, op.kind),
            Mult1 | Multu1 | Div1 | Divu1 | Mfhi1 | Mflo1 | Mthi1 | Mtlo1 | Madd1 | Maddu1 => {
                let base = match op.kind {
                    Mult1 => Mult, Multu1 => Multu, Div1 => Div, Divu1 => Divu, Mfhi1 => Mfhi,
                    Mflo1 => Mflo, Mthi1 => Mthi, Mtlo1 => Mtlo, Madd1 => Madd, _ => Maddu,
                };
                let c = &mut self.cpu;
                std::mem::swap(&mut c.hi, &mut c.hi1);
                std::mem::swap(&mut c.lo, &mut c.lo1);
                self.muldiv(op, base);
                let c = &mut self.cpu;
                std::mem::swap(&mut c.hi, &mut c.hi1);
                std::mem::swap(&mut c.lo, &mut c.lo1);
            }
            Lb | Lbu | Lh | Lhu | Lw | Lwu | Ld => {
                let (size, signed) = match op.kind {
                    Lb => (1, true), Lbu => (1, false), Lh => (2, true), Lhu => (2, false),
                    Lw => (4, true), Lwu => (4, false), _ => (8, false),
                };
                let a = self.addr(op);
                let v = self.mem.read_int(a, size, signed)? as u64;
                if size == 8 || !signed { self.cpu.set(rt, v) } else { self.cpu.set32(rt, v) }
            }
            Sb | Sh | Sw | Sd => {
                let size = match op.kind { Sb => 1, Sh => 2, Sw => 4, _ => 8 };
                let a = self.addr(op);
                let v = self.cpu.get(rt);
                self.mem.write_int(a, v, size)?;
            }
            Lq => {
                let a = self.addr(op) & !0xF;
                let lo = self.mem.read_int(a, 8, false)? as u64;
                self.cpu.set(rt, lo);
                let hi = self.mem.read_int(a + 8, 8, false)? as u64;
                self.cpu.regs_hi[rt] = hi;
            }
            Sq => {
                let a = self.addr(op) & !0xF;
                let (lo, hi) = (self.cpu.get(rt), self.cpu.regs_hi[rt]);
                self.mem.write_int(a, lo, 8)?;
                self.mem.write_int(a + 8, hi, 8)?;
            }
            Lwl => {
                let a = self.addr(op);
                let keep = (3 - (a & 3)) * 8;
                let word = self.mem.read_int(a & !3, 4, false)? as u64;
                let c = &mut self.cpu;
                let v = (word << keep) | (c.get32(rt) & ((1u64 << keep) - 1));
                c.set32(rt, v)
            }
            Lwr => {
                let a = self.addr(op);
                let drop = (a & 3) * 8;
                let word = self.mem.read_int(a & !3, 4, false)? as u64;
                let c = &mut self.cpu;
                let merged = ((word >> drop) | (c.get32(rt) & !(M32 >> drop))) & M32;
                if drop == 0 { c.set32(rt, merged) } else { let v = (c.get(rt) & !M32) | merged; c.set(rt, v) }
            }
            Ldl => {
                let a = self.addr(op);
                let keep = (7 - (a & 7)) * 8;
                let d = self.mem.read_int(a & !7, 8, false)? as u64;
                let c = &mut self.cpu;
                let v = (((d as u128) << keep) as u64) | (c.get(rt) & (((1u128 << keep) - 1) as u64));
                c.set(rt, v)
            }
            Ldr => {
                let a = self.addr(op);
                let drop = (a & 7) * 8;
                let d = self.mem.read_int(a & !7, 8, false)? as u64;
                let c = &mut self.cpu;
                let v = (d >> drop) | (c.get(rt) & !(u64::MAX >> drop));
                c.set(rt, v)
            }
            Swl | Sdl => {
                let size: i64 = if op.kind == Swl { 4 } else { 8 };
                let a = self.addr(op);
                let offset = a & (size - 1);
                let count = offset + 1;
                let masked = if size == 8 { self.cpu.get(rt) } else { self.cpu.get(rt) & M32 };
                let value = masked >> (8 * (size - count));
                self.mem.write(a - offset, &value.to_le_bytes()[..count as usize])?;
            }
            Swr | Sdr => {
                let size: i64 = if op.kind == Swr { 4 } else { 8 };
                let a = self.addr(op);
                let count = size - (a & (size - 1));
                let value = self.cpu.get(rt);
                self.mem.write(a, &value.to_le_bytes()[..count as usize])?;
            }
            Lwc1 => {
                let a = self.addr(op);
                let v = self.mem.read_int(a, 4, false)? as u64;
                self.cpu.fpr[rt] = v;
            }
            Swc1 => {
                let a = self.addr(op);
                let v = self.cpu.fpr[rt] & M32;
                self.mem.write_int(a, v, 4)?;
            }
            Mtc1 => c.fpr[rd] = c.get32(rt),
            Mfc1 => { let v = c.fpr[rd] & M32; c.set32(rt, v) }
            Cfc1 => {
                let v = if rd == 0 { FPU_IMPLEMENTATION } else if rd == 31 { if c.fp_cond { FCR31_CONDITION } else { 0 } } else { 0 };
                c.set32(rt, v)
            }
            Ctc1 => if rd == 31 { c.fp_cond = c.get32(rt) & FCR31_CONDITION != 0 },
            AddS | SubS | MulS | MaxS | MinS => {
                let a = from_bits(c.fpr[op.fs()]);
                let b = from_bits(c.fpr[op.ft()]);
                let v = match op.kind {
                    AddS => a + b, SubS => a - b, MulS => a * b,
                    MaxS => if b > a { b } else { a },
                    _ => if b < a { b } else { a },
                };
                c.fpr[op.fd()] = to_bits(f32r(v));
            }
            DivS => {
                let a = c.fpr[op.fs()];
                let b = c.fpr[op.ft()];
                let divisor = from_bits(b);
                c.fpr[op.fd()] = if divisor == 0.0 {
                    ((a ^ b) & 0x8000_0000) | 0x7F7F_FFFF
                } else {
                    to_bits(f32r(from_bits(a) / divisor))
                };
            }
            MovS | NegS | AbsS => {
                let a = from_bits(c.fpr[op.fs()]);
                let v = match op.kind { MovS => a, NegS => -a, _ => a.abs() };
                c.fpr[op.fd()] = to_bits(f32r(v));
            }
            SqrtS => {
                let a = from_bits(c.fpr[op.ft()]);
                c.fpr[op.fd()] = to_bits(f32r(if a >= 0.0 { py_sqrt(a) } else { 0.0 }));
            }
            CvtWS => {
                let bits = c.fpr[op.fs()] & M32;
                c.fpr[op.fd()] = if (bits & 0x7F80_0000) <= 0x4E80_0000 {
                    (from_bits(bits).trunc() as i64 as u64) & M32
                } else if bits & 0x8000_0000 != 0 { 0x8000_0000 } else { 0x7FFF_FFFF };
            }
            CvtSW => c.fpr[op.fd()] = to_bits(f32r(s32(c.fpr[op.fs()]) as f64)),
            CEqS | CLtS | CLeS | CFS => {
                let a = from_bits(c.fpr[op.fs()]);
                let b = from_bits(c.fpr[op.ft()]);
                c.fp_cond = match op.kind { CEqS => a == b, CLtS => a < b, CLeS => a <= b, _ => false };
            }
            AddaS | SubaS | MulaS | MaddaS | MsubaS | MaddS | MsubS => {
                let a = from_bits(c.fpr[op.fs()]);
                let b = from_bits(c.fpr[op.ft()]);
                let acc = from_bits(c.fp_acc);
                let v = f32r(match op.kind {
                    AddaS => a + b, SubaS => a - b, MulaS => a * b,
                    MaddaS | MaddS => acc + a * b,
                    _ => acc - a * b,
                });
                if matches!(op.kind, MaddS | MsubS) { c.fpr[op.fd()] = to_bits(v) } else { c.fp_acc = to_bits(v) }
            }
            Lqc2 => {
                let a = self.addr(op) & !0xF;
                let mut lanes = [0u64; 4];
                for i in 0..4 { lanes[i] = self.mem.read_int(a + 4 * i as i64, 4, false)? as u64; }
                if rt != 0 { self.vu()?.vf[rt] = lanes; }
            }
            Sqc2 => {
                let a = self.addr(op) & !0xF;
                let lanes = self.vu()?.vf[rt];
                let mut b = [0u8; 16];
                for i in 0..4 {
                    if lanes[i] > M32 { return Err(Stop::Py(PyRuntimeError::new_err("a vf lane is wider than 32 bits"))); }
                    b[4 * i..4 * i + 4].copy_from_slice(&(lanes[i] as u32).to_le_bytes());
                }
                self.mem.write(a, &b)?;
            }
            Cop2(v) => {
                let word = op.raw;
                match v {
                    V::Qmtc2 | V::Ctc2 => {
                        let (lo, hi) = (self.cpu.get(rt), self.cpu.regs_hi[rt]);
                        self.vu()?.move_to(word, v == V::Qmtc2, lo, hi);
                    }
                    V::Qmfc2 => {
                        let index = ((word >> 11) & 0x1F) as usize;
                        let row = self.vu()?.vf[index];
                        if rt != 0 {
                            self.cpu.regs[rt] = (row[0] | (row[1] << 32)) & u64::MAX;
                            self.cpu.regs_hi[rt] = row[2] | (row[3] << 32);
                        }
                    }
                    V::Cfc2 => {
                        let index = ((word >> 11) & 0x1F) as usize;
                        let low = if index == vu0::REG_VPU_STAT { 0 } else { self.vu()?.vc[index] };
                        self.cpu.set32(rt, low);
                    }
                    _ => self.vu()?.execute(v, word),
                }
            }
            _ => unreachable!("{:?} reached execute", op.kind),
        }
        Ok(())
    }

    fn muldiv(&mut self, op: &Op, kind: K) {
        use K::*;
        let c = &mut self.cpu;
        let (rs, rt, rd) = (op.rs, op.rt, op.rd);
        match kind {
            Mult | Multu => {
                let p: i128 = if kind == Mult { s32(c.get32(rs)) as i128 * s32(c.get32(rt)) as i128 }
                              else { c.get32(rs) as i128 * c.get32(rt) as i128 };
                c.lo = sx32(p as u64);
                c.hi = sx32((p >> 32) as u64);
                if rd != 0 { c.set32(rd, p as u64) }
            }
            Div | Divu => {
                let (lo, hi) = divide(c.get32(rs), c.get32(rt), kind == Div);
                c.lo = lo; c.hi = hi;
            }
            Mfhi => { let v = c.hi; c.set(rd, v) }
            Mflo => { let v = c.lo; c.set(rd, v) }
            Mthi => c.hi = c.get(rs),
            Mtlo => c.lo = c.get(rs),
            Madd | Maddu => {
                let p: i128 = if kind == Madd { s32(c.get32(rs)) as i128 * s32(c.get32(rt)) as i128 }
                              else { c.get32(rs) as i128 * c.get32(rt) as i128 };
                let total = ((((c.hi & M32) << 32) | (c.lo & M32)) as i128) + p;
                c.lo = sx32(total as u64);
                c.hi = sx32((total >> 32) as u64);
                if rd != 0 { let v = c.lo; c.set(rd, v) }
            }
            _ => unreachable!(),
        }
    }
}

/// Run the interpreter loop on `machine` (an emu.Machine), from its state as it is.
///
/// mode 0: Machine._call_once's loop: until $pc reaches the return sentinel,
///         counting instructions_executed against `budget` (a);
/// mode 1: Machine.run_to_return's loop: until $pc is `return_address` (b) with
///         $sp >= `entry_sp` (c), at most `max_instructions` (a);
/// mode 2: one step (for the equivalence tests).
#[pyfunction]
fn run(py: Python<'_>, machine: &Bound<'_, PyAny>, emu: &Bound<'_, PyAny>, mode: u32, a: i64, b: u64, c: u64) -> PyResult<()> {
    let mem = Mem::load(machine.getattr("memory")?)?;
    let cpu = Cpu::load(machine)?;
    let mut run = Run { py, m: machine, emu, cpu, mem, vu: None };
    let result: R<()> = (|| {
        match mode {
            0 => loop {
                if run.cpu.pc == SENTINEL { return Ok(()); }
                run.step()?;
                run.cpu.executed += 1;
                if run.cpu.executed > a {
                    return Err(Stop::Limit(format!("exceeded {} instructions; likely an infinite loop", a)));
                }
            },
            1 => {
                let mut executed = 0i64;
                while !(run.cpu.pc == b && run.cpu.get32(29) >= c) {
                    run.step()?;
                    executed += 1;
                    if executed > a {
                        return Err(Stop::Limit(format!("exceeded {} instructions; likely an infinite loop", a)));
                    }
                }
                Ok(())
            }
            _ => run.step(),
        }
    })();
    run.cpu.store(machine, mode == 0)?;
    if let Some(vu) = &run.vu { store_vu(machine, vu)?; }
    run.mem.store()?;
    let _ = run.py;
    match result {
        Ok(()) => Ok(()),
        Err(Stop::Py(e)) => Err(e),
        Err(Stop::Fault { addr, size, store }) => Err(PyErr::from_value(emu.getattr("MemoryFault")?.call1((addr, size, store))?)),
        Err(Stop::Emu(msg)) => Err(PyErr::from_value(emu.getattr("EmulationError")?.call1((msg,))?)),
        Err(Stop::Limit(msg)) => Err(PyErr::from_value(emu.getattr("ExecutionLimit")?.call1((msg,))?)),
        Err(Stop::Unsupported { addr, word, mnemonic }) =>
            Err(PyErr::from_value(emu.getattr("UnsupportedInstruction")?.call1((addr, word, mnemonic))?)),
    }
}

/// Whether this file runs an instruction itself (else Python's step does).
#[pyfunction]
fn is_native(mnemonic: &str, raw: u32, vu_supported: bool) -> bool {
    kind_of(mnemonic, raw, vu_supported) != K::Slow
}

#[pyfunction]
fn clear_cache() {
    DECODED.with(|d| d.borrow_mut().clear());
}

#[pymodule]
fn ee_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add_function(wrap_pyfunction!(clear_cache, m)?)?;
    m.add_function(wrap_pyfunction!(is_native, m)?)?;
    Ok(())
}
