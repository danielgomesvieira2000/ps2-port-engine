//! Pure-Rust R5900 interpreter and journalled Memory, matching ps2decomp/emu.py 100%.

use std::collections::HashMap;
use std::sync::Arc;

use crate::model::Layout;
use crate::r5900::{decode, Insn, Mnemonic};
use crate::testmem;
use crate::vu0::{self, Vu};

pub const M32: u64 = 0xFFFF_FFFF;
pub const PAGE_SIZE: u32 = 0x1000;
pub const PAGE_MASK: u32 = PAGE_SIZE - 1;
pub const MAX_PAGES: usize = 16384;
pub const JOURNAL_LIMIT: usize = 1 << 20;
pub const FAULT_RETRIES: usize = 16;
pub const FLOAT_MAX: f64 = 3.4028234663852886e38; // 0x7F7FFFFF
const FCR31_CONDITION: u64 = 1 << 23;
const FPU_IMPLEMENTATION: u64 = 0x2E00;

const WINDOWS: [(u32, u32); 2] = [
    (0x1000_0000, 0x1001_0000), // EE hardware registers
    (0x7000_0000, 0x7000_4000), // scratchpad RAM
];

#[derive(Clone, Debug)]
pub enum EmuError {
    MemoryFault { addr: u32, size: usize, store: bool },
    ExecutionLimit(String),
    UnsupportedInstruction { addr: u32, word: u32, mnemonic: String },
    EmulationError(String),
}

impl EmuError {
    pub fn type_name(&self) -> &'static str {
        match self {
            EmuError::MemoryFault { .. } => "MemoryFault",
            EmuError::ExecutionLimit(_) => "ExecutionLimit",
            EmuError::UnsupportedInstruction { .. } => "UnsupportedInstruction",
            EmuError::EmulationError(_) => "EmulationError",
        }
    }

    pub fn message(&self) -> String {
        match self {
            EmuError::MemoryFault { addr, size, store } => format!(
                "{} of {} byte(s) at unmapped 0x{:08X}",
                if *store { "store" } else { "load" },
                size,
                addr
            ),
            EmuError::ExecutionLimit(s) => s.clone(),
            EmuError::UnsupportedInstruction { addr, word, mnemonic } => {
                format!("unsupported instruction at 0x{:08X}: {:08x} ({})", addr, word, mnemonic)
            }
            EmuError::EmulationError(s) => s.clone(),
        }
    }
}

pub type EmuResult<T> = Result<T, EmuError>;

#[derive(Clone, Copy)]
pub struct JournalEntry {
    pub offset: usize,
    pub data_start: u32,
    pub len: u32,
}

#[derive(Clone)]
pub struct Memory {
    pub base: u32,
    pub size: usize,
    pub windows: [(u32, u32, usize); 2],
    pub bytes: Vec<u8>,
    pub pages: HashMap<u32, usize>,
    pub page_order: Vec<u32>,
    pub page_source_enabled: bool,
    pub pages_exhausted: bool,
    pub layout: Layout,
    pub watch_zero: bool,
    pub last_zero_read: Option<u32>,
    // Flat allocation-free journal
    pub journal_active: bool,
    pub journal: Vec<JournalEntry>,
    pub journal_saved: Vec<u8>,
    pub journal_bytes: usize,
}

impl Memory {
    pub fn new(base: u32, data: &[u8], total_size: usize, layout: Layout) -> Self {
        let size = total_size.max(data.len());
        let mut at = size;
        let mut windows = [(0u32, 0u32, 0usize); 2];
        for (i, &(start, end)) in WINDOWS.iter().enumerate() {
            windows[i] = (start, end, at);
            at += (end - start) as usize;
        }
        let mut bytes = vec![0u8; at];
        bytes[..data.len()].copy_from_slice(data);
        Memory {
            base,
            size,
            windows,
            bytes,
            pages: HashMap::new(),
            page_order: Vec::new(),
            page_source_enabled: false,
            pages_exhausted: false,
            layout,
            watch_zero: false,
            last_zero_read: None,
            journal_active: false,
            journal: Vec::with_capacity(256),
            journal_saved: Vec::with_capacity(2048),
            journal_bytes: 0,
        }
    }

    #[inline]
    pub fn offset(&self, addr: u32, size: usize, store: bool) -> EmuResult<usize> {
        if addr >= self.base {
            let off = (addr - self.base) as usize;
            if off + size <= self.size {
                return Ok(off);
            }
        }
        for &(start, end, at) in &self.windows {
            if addr >= start && (addr as u64) + (size as u64) <= end as u64 {
                return Ok(at + (addr - start) as usize);
            }
        }
        let page = addr & !PAGE_MASK;
        if let Some(&at) = self.pages.get(&page) {
            let within = (addr & PAGE_MASK) as usize;
            if within + size <= PAGE_SIZE as usize {
                return Ok(at + within);
            }
        }
        Err(EmuError::MemoryFault { addr, size, store })
    }

    #[allow(dead_code)]
    #[inline]
    pub fn offset_of(&self, addr: u32) -> EmuResult<usize> {
        self.offset(addr, 1, false)
    }

    #[inline]
    pub fn address_at(&self, offset: usize) -> u32 {
        if offset < self.size {
            return self.base.wrapping_add(offset as u32);
        }
        for &(start, end, at) in &self.windows {
            let len = (end - start) as usize;
            if offset >= at && offset < at + len {
                return start + (offset - at) as u32;
            }
        }
        let last = self.windows[1];
        let page_area = last.2 + (last.1 - last.0) as usize;
        let rel = offset - page_area;
        let idx = rel / PAGE_SIZE as usize;
        let within = rel % PAGE_SIZE as usize;
        self.page_order[idx] + within as u32
    }

    pub fn map_page(&mut self, addr: u32) -> bool {
        let page = addr & !PAGE_MASK;
        if !self.page_source_enabled || self.pages.contains_key(&page) {
            return false;
        }
        if self.pages.len() >= MAX_PAGES {
            if !self.pages_exhausted {
                self.pages_exhausted = true;
            }
            return false;
        }
        let at = self.bytes.len();
        self.pages.insert(page, at);
        self.page_order.push(page);
        let contents = testmem::page_contents(page, &self.layout);
        self.bytes.extend_from_slice(&contents);
        true
    }

    #[inline]
    pub fn page_mark(&self) -> (usize, usize) {
        (self.pages.len(), self.bytes.len())
    }

    pub fn unmap_to(&mut self, mark: (usize, usize)) {
        debug_assert!(!self.journal_active, "unmapping inside a journal");
        let (count, byte_len) = mark;
        for &page in &self.page_order[count..] {
            self.pages.remove(&page);
        }
        self.page_order.truncate(count);
        self.bytes.truncate(byte_len);
    }

    #[inline]
    pub fn begin_journal(&mut self) {
        self.journal_active = true;
        self.journal.clear();
        self.journal_saved.clear();
        self.journal_bytes = 0;
    }

    #[inline]
    pub fn end_journal(&mut self) {
        self.journal_active = false;
        self.journal.clear();
        self.journal_saved.clear();
        self.journal_bytes = 0;
    }

    #[inline]
    pub fn journal_mark(&self) -> usize {
        self.journal.len()
    }

    #[inline]
    pub fn undo_to(&mut self, mark: usize) {
        while self.journal.len() > mark {
            let e = self.journal.pop().unwrap();
            let start = e.data_start as usize;
            let len = e.len as usize;
            self.bytes[e.offset..e.offset + len]
                .copy_from_slice(&self.journal_saved[start..start + len]);
            self.journal_saved.truncate(start);
            self.journal_bytes -= len;
        }
    }

    #[inline]
    pub fn rollback(&mut self) {
        if !self.journal_active {
            return;
        }
        for e in self.journal.iter().rev() {
            let start = e.data_start as usize;
            let len = e.len as usize;
            self.bytes[e.offset..e.offset + len]
                .copy_from_slice(&self.journal_saved[start..start + len]);
        }
        self.journal.clear();
        self.journal_saved.clear();
        self.journal_bytes = 0;
    }

    #[inline]
    #[allow(dead_code)]
    pub fn read_bytes(&self, addr: u32, size: usize, out: &mut [u8]) -> EmuResult<()> {
        let off = self.offset(addr, size, false)?;
        out[..size].copy_from_slice(&self.bytes[off..off + size]);
        Ok(())
    }

    #[inline]
    pub fn read_int(&mut self, addr: u32, size: usize, signed: bool) -> EmuResult<i64> {
        let off = self.offset(addr, size, false)?;
        let b = &self.bytes[off..off + size];
        let mut v = 0u64;
        for (i, &x) in b.iter().enumerate() {
            v |= (x as u64) << (8 * i);
        }
        let value = if signed && size < 8 {
            let shift = 64 - 8 * size;
            ((v << shift) as i64) >> shift
        } else {
            v as i64
        };
        if self.watch_zero && value == 0 && size == 4 {
            self.last_zero_read = Some(addr);
        }
        Ok(value)
    }

    #[allow(dead_code)]
    #[inline]
    pub fn peek_word(&self, addr: u32) -> Option<u32> {
        let off = self.offset(addr, 4, false).ok()?;
        let b = &self.bytes[off..off + 4];
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    pub fn write(&mut self, addr: u32, payload: &[u8]) -> EmuResult<()> {
        let n = payload.len();
        let off = self.offset(addr, n, true)?;
        if self.journal_active {
            self.journal_bytes += n;
            if self.journal_bytes > JOURNAL_LIMIT {
                return Err(EmuError::EmulationError(format!(
                    "a test wrote more than {} bytes",
                    JOURNAL_LIMIT
                )));
            }
            let data_start = self.journal_saved.len() as u32;
            self.journal_saved.extend_from_slice(&self.bytes[off..off + n]);
            self.journal.push(JournalEntry { offset: off, data_start, len: n as u32 });
        }
        self.bytes[off..off + n].copy_from_slice(payload);
        Ok(())
    }

    #[inline]
    pub fn write_int(&mut self, addr: u32, value: u64, size: usize) -> EmuResult<()> {
        let b = value.to_le_bytes();
        self.write(addr, &b[..size])
    }

    /// Read memory as it stood at journal marker `marker` (for paths.Execution epoch reads).
    pub fn read_int_at_marker(&self, addr: u32, size: usize, signed: bool, marker: usize) -> EmuResult<i64> {
        let off = self.offset(addr, size, false)?;
        let mut raw = [0u8; 8];
        raw[..size].copy_from_slice(&self.bytes[off..off + size]);
        if self.journal_active && marker < self.journal.len() {
            for e in self.journal[marker..].iter().rev() {
                let elen = e.len as usize;
                // Quick non-overlap check
                if e.offset + elen <= off || e.offset >= off + size {
                    continue;
                }
                let saved = &self.journal_saved[e.data_start as usize..e.data_start as usize + elen];
                for (i, &byte) in saved.iter().enumerate() {
                    let pos = e.offset + i;
                    if pos >= off && pos < off + size {
                        raw[pos - off] = byte;
                    }
                }
            }
        }
        let mut v = 0u64;
        for i in 0..size {
            v |= (raw[i] as u64) << (8 * i);
        }
        let value = if signed && size < 8 {
            let shift = 64 - 8 * size;
            ((v << shift) as i64) >> shift
        } else {
            v as i64
        };
        Ok(value)
    }
}

/// Pre-decoded flat instruction table for the executable image (shared Arc across all threads!).
pub struct DecodedImage {
    pub base: u32,
    pub insns: Vec<Insn>,
}

impl DecodedImage {
    pub fn new(base: u32, image: &[u8]) -> Self {
        let count = image.len() / 4;
        let mut insns = Vec::with_capacity(count);
        for i in 0..count {
            let off = i * 4;
            let w = u32::from_le_bytes([image[off], image[off + 1], image[off + 2], image[off + 3]]);
            insns.push(decode(w, base + off as u32));
        }
        DecodedImage { base, insns }
    }

    #[inline]
    pub fn get(&self, addr: u32, word: u32) -> Insn {
        if addr >= self.base && ((addr - self.base) & 3) == 0 {
            let idx = ((addr - self.base) >> 2) as usize;
            if idx < self.insns.len() {
                let ins = self.insns[idx];
                if ins.raw == word {
                    return ins;
                }
            }
        }
        decode(word, addr)
    }
}

#[inline] pub fn sx32(v: u64) -> u64 { (v as u32) as i32 as i64 as u64 }
#[inline] pub fn s32(v: u64) -> i64 { (v as u32) as i32 as i64 }
#[inline] pub fn s64(v: u64) -> i64 { v as i64 }
#[inline] pub fn from_bits(b: u64) -> f64 { f32::from_bits((b & M32) as u32) as f64 }
#[inline] pub fn f32r(v: f64) -> f64 {
    if v.is_nan() { return 0.0; }
    if v > FLOAT_MAX { return FLOAT_MAX; }
    if v < -FLOAT_MAX { return -FLOAT_MAX; }
    (v as f32) as f64
}
#[inline] pub fn to_bits(v: f64) -> u64 { (v as f32).to_bits() as u64 }

unsafe extern "C" {
    fn pow(x: f64, y: f64) -> f64;
}

pub fn py_sqrt(a: f64) -> f64 {
    if a == 0.0 { return 0.0; }
    if a.is_infinite() { return f64::INFINITY; }
    unsafe { pow(a, std::hint::black_box(0.5)) }
}

pub fn divide(a: u64, b: u64, signed: bool) -> (u64, u64) {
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

#[derive(Clone)]
pub struct Machine {
    pub memory: Memory,
    pub decoded: Arc<DecodedImage>,
    pub code_start: u32,
    pub code_end: u32,
    pub layout: Layout,
    pub regs: [u64; 32],
    pub regs_hi: [u64; 32],
    pub hi: u64,
    pub lo: u64,
    pub hi1: u64,
    pub lo1: u64,
    pub fpr: [u64; 32],
    pub fp_cond: bool,
    pub fp_acc: u64,
    pub vu: Vu,
    pub sa: u64,
    pub pc: u64,
    pub stubbed_calls: i64,
    pub instructions_executed: i64,
    pub map_faults: bool,
}

impl Machine {
    pub fn new(
        base: u32,
        data: &[u8],
        total_size: usize,
        layout: Layout,
        decoded: Arc<DecodedImage>,
    ) -> Self {
        Machine {
            memory: Memory::new(base, data, total_size, layout),
            decoded,
            code_start: base,
            code_end: base.wrapping_add(data.len() as u32),
            layout,
            regs: [0; 32],
            regs_hi: [0; 32],
            hi: 0, lo: 0, hi1: 0, lo1: 0,
            fpr: [0; 32],
            fp_cond: false,
            fp_acc: 0,
            vu: Vu::initial(),
            sa: 0,
            pc: 0,
            stubbed_calls: 0,
            instructions_executed: 0,
            map_faults: false,
        }
    }

    #[inline] pub fn get(&self, i: usize) -> u64 { if i == 0 { 0 } else { self.regs[i] } }
    #[inline] pub fn set(&mut self, i: usize, v: u64) { if i != 0 { self.regs[i] = v } }
    #[inline] pub fn get32(&self, i: usize) -> u64 { self.get(i) & M32 }
    #[inline] pub fn set32(&mut self, i: usize, v: u64) { self.set(i, sx32(v)) }
    #[inline] fn q_get(&self, i: usize) -> u128 { ((self.regs_hi[i] as u128) << 64) | (self.get(i) as u128) }
    #[inline] fn q_set(&mut self, i: usize, v: u128) {
        if i != 0 {
            self.regs[i] = v as u64;
            self.regs_hi[i] = (v >> 64) as u64;
        }
    }
    #[inline] fn is_code(&self, a: u64) -> bool {
        a >= self.code_start as u64 && a < self.code_end as u64
    }

    pub fn call(
        &mut self,
        addr: u32,
        args: &[u64],
        max_instructions: i64,
        stack_top: Option<u32>,
    ) -> EmuResult<i32> {
        for _ in 0..FAULT_RETRIES {
            let mark = if self.memory.journal_active {
                Some(self.memory.journal_mark())
            } else {
                None
            };
            match self.call_once(addr, args, max_instructions, stack_top) {
                Ok(v) => return Ok(v),
                Err(EmuError::MemoryFault { addr: fault_addr, size, store }) => {
                    if !self.map_faults || mark.is_none() || !self.memory.map_page(fault_addr) {
                        return Err(EmuError::MemoryFault { addr: fault_addr, size, store });
                    }
                    self.memory.undo_to(mark.unwrap());
                }
                Err(e) => return Err(e),
            }
        }
        self.call_once(addr, args, max_instructions, stack_top)
    }

    pub fn call_once(
        &mut self,
        addr: u32,
        args: &[u64],
        max_instructions: i64,
        stack_top: Option<u32>,
    ) -> EmuResult<i32> {
        if args.len() > 17 {
            return Err(EmuError::EmulationError("only register arguments are supported".into()));
        }
        self.regs = [0; 32];
        self.regs_hi = [0; 32];
        self.hi = 0; self.lo = 0; self.hi1 = 0; self.lo1 = 0;
        self.fpr = [0; 32];
        self.fp_cond = false;
        self.fp_acc = 0;
        self.vu.reset();
        self.sa = 0;

        const INT_ARG_REGS: [usize; 8] = [4, 5, 6, 7, 8, 9, 10, 11];
        for (i, &val) in args.iter().enumerate() {
            if i < 8 {
                self.regs[INT_ARG_REGS[i]] = val;
            } else if i < 16 {
                self.fpr[12 + i - 8] = val & M32;
            } else {
                self.regs[2] = val;
            }
        }
        self.regs[28] = self.layout.gp;
        self.regs[29] = stack_top.unwrap_or(self.layout.stack_top) as u64;
        self.regs[31] = self.layout.return_sentinel as u64;
        self.pc = addr as u64;
        self.instructions_executed = 0;

        if !self.is_code(self.pc) {
            self.stubbed_calls += 1;
            self.regs[2] = 0;
            return Ok(0);
        }

        loop {
            if self.pc == self.layout.return_sentinel as u64 {
                return Ok(s32(self.get32(2)) as i32);
            }
            self.step()?;
            self.instructions_executed += 1;
            if self.instructions_executed > max_instructions {
                return Err(EmuError::ExecutionLimit(format!(
                    "exceeded {} instructions; likely an infinite loop",
                    max_instructions
                )));
            }
        }
    }

    fn resolve(&self, ins: &Insn) -> EmuResult<(Option<u64>, bool, bool)> {
        use Mnemonic::*;
        let pc = self.pc;
        let t = ins.target as u64;
        match ins.mnem {
            J | B => return Ok((Some(t), false, false)),
            Jal => return Ok((Some(t), true, false)),
            Jr => return Ok((Some(self.get32(ins.rs as usize)), false, false)),
            Jalr => return Ok((Some(self.get32(ins.rs as usize)), true, false)),
            Bc0t | Bc0tl => return Ok((Some(t), false, false)),
            Bc0f => return Ok((None, false, false)),
            Bc0fl => return Ok((Some(pc + 8), false, true)),
            Bc1t | Bc1tl | Bc1f | Bc1fl => {
                let taken = if matches!(ins.mnem, Bc1t | Bc1tl) { self.fp_cond } else { !self.fp_cond };
                if taken { return Ok((Some(t), false, false)); }
                return Ok(if matches!(ins.mnem, Bc1tl | Bc1fl) { (Some(pc + 8), false, true) } else { (None, false, false) });
            }
            _ => {}
        }
        let rs = s64(self.get(ins.rs as usize));
        let rt = s64(self.get(ins.rt as usize));
        let link = ins.is_call();
        let taken = match ins.mnem {
            Beq | Beql => rs == rt,
            Bne | Bnel => rs != rt,
            Blez | Blezl => rs <= 0,
            Bgtz | Bgtzl => rs > 0,
            Bltz | Bltzl | Bltzal => rs < 0,
            Bgez | Bgezl | Bgezal => rs >= 0,
            _ => {
                return Err(EmuError::UnsupportedInstruction {
                    addr: pc as u32,
                    word: ins.raw,
                    mnemonic: ins.mnemonic_string(),
                });
            }
        };
        if taken { return Ok((Some(t), link, false)); }
        if ins.is_likely() { return Ok((Some(pc + 8), link, true)); }
        Ok((None, link, false))
    }

    fn step(&mut self) -> EmuResult<()> {
        let pc = self.pc;
        if !self.is_code(pc) {
            return Err(EmuError::EmulationError(format!(
                "execution left the program at 0x{:08X}",
                pc
            )));
        }
        let word = self.memory.read_int(pc as u32, 4, false)? as u32;
        let ins = self.decoded.get(pc as u32, word);
        if !ins.is_valid() {
            return Err(EmuError::UnsupportedInstruction {
                addr: pc as u32,
                word,
                mnemonic: ".word".into(),
            });
        }
        if ins.has_delay_slot() {
            let (target, link, nullify) = self.resolve(&ins)?;
            let slot_pc = pc + 4;
            if !nullify {
                let slot_word = self.memory.read_int(slot_pc as u32, 4, false)? as u32;
                let slot = self.decoded.get(slot_pc as u32, slot_word);
                if slot.has_delay_slot() {
                    return Err(EmuError::UnsupportedInstruction {
                        addr: slot_pc as u32,
                        word: slot_word,
                        mnemonic: "branch in delay slot".into(),
                    });
                }
                self.pc = slot_pc;
                self.execute(&slot)?;
            }
            if link {
                self.set(31, pc + 8);
            }
            self.pc = target.unwrap_or(pc + 8);
            let indirect = ins.mnem == Mnemonic::Jalr || (ins.mnem == Mnemonic::Jr && ins.rs != 31);
            if indirect {
                let t = target.unwrap();
                if t != self.layout.return_sentinel as u64 && !self.is_code(t) {
                    self.stubbed_calls += 1;
                    self.set(2, 0);
                    self.pc = if ins.mnem == Mnemonic::Jalr { pc + 8 } else { self.get32(31) };
                }
            }
            return Ok(());
        }
        self.execute(&ins)?;
        self.pc = pc + 4;
        Ok(())
    }

    #[inline]
    fn addr(&self, ins: &Insn) -> u32 {
        self.get32(ins.rs as usize).wrapping_add(ins.imm as i64 as u64) as u32
    }

    fn muldiv(&mut self, ins: &Insn, kind: Mnemonic) {
        use Mnemonic::*;
        let (rs, rt, rd) = (ins.rs as usize, ins.rt as usize, ins.rd as usize);
        match kind {
            Mult | Multu => {
                let p: i128 = if kind == Mult {
                    s32(self.get32(rs)) as i128 * s32(self.get32(rt)) as i128
                } else {
                    self.get32(rs) as i128 * self.get32(rt) as i128
                };
                self.lo = sx32(p as u64);
                self.hi = sx32((p >> 32) as u64);
                if rd != 0 { self.set32(rd, p as u64); }
            }
            Div | Divu => {
                let (lo, hi) = divide(self.get32(rs), self.get32(rt), kind == Div);
                self.lo = lo;
                self.hi = hi;
            }
            Mfhi => { let v = self.hi; self.set(rd, v); }
            Mflo => { let v = self.lo; self.set(rd, v); }
            Mthi => self.hi = self.get(rs),
            Mtlo => self.lo = self.get(rs),
            Madd | Maddu => {
                let p: i128 = if kind == Madd {
                    s32(self.get32(rs)) as i128 * s32(self.get32(rt)) as i128
                } else {
                    self.get32(rs) as i128 * self.get32(rt) as i128
                };
                let total = ((((self.hi & M32) << 32) | (self.lo & M32)) as i128) + p;
                self.lo = sx32(total as u64);
                self.hi = sx32((total >> 32) as u64);
                if rd != 0 { let v = self.lo; self.set(rd, v); }
            }
            _ => unreachable!(),
        }
    }

    fn execute(&mut self, ins: &Insn) -> EmuResult<()> {
        use Mnemonic::*;
        let (rs, rt, rd) = (ins.rs as usize, ins.rt as usize, ins.rd as usize);
        match ins.mnem {
            Nop | Sync | Cache | Pref | Ei | Di | Mtc0 => {}
            Syscall => {
                let service = s32(self.get32(3));
                let res = match service {
                    0x7A | 0x7C => 0xFFFF_FFFFu64,
                    _ => 0,
                };
                self.set32(2, res);
            }
            Mfc0 => self.set(rt, 0),
            Break | Teq | Tne | Tge | Tgeu | Tlt | Tltu => {
                let a = self.get(rs);
                let b = self.get(rt);
                let fire = match ins.mnem {
                    Break => true,
                    Teq => a == b,
                    Tne => a != b,
                    Tge => s64(a) >= s64(b),
                    Tgeu => a >= b,
                    Tlt => s64(a) < s64(b),
                    Tltu => a < b,
                    _ => false,
                };
                if fire {
                    return Err(EmuError::EmulationError(format!(
                        "trap ({}) at 0x{:08X}",
                        ins.mnem.name(),
                        ins.addr
                    )));
                }
            }
            Addiu | Addi => { let v = self.get32(rs).wrapping_add(ins.imm as i64 as u64); self.set32(rt, v) }
            Daddiu | Daddi => { let v = self.get(rs).wrapping_add(ins.imm as i64 as u64); self.set(rt, v) }
            Lui => self.set32(rt, ((ins.imm as u64) & 0xFFFF) << 16),
            Andi => { let v = self.get(rs) & ((ins.imm as u64) & 0xFFFF); self.set(rt, v) }
            Ori => { let v = self.get(rs) | ((ins.imm as u64) & 0xFFFF); self.set(rt, v) }
            Xori => { let v = self.get(rs) ^ ((ins.imm as u64) & 0xFFFF); self.set(rt, v) }
            Slti => { let v = (s64(self.get(rs)) < ins.imm as i64) as u64; self.set32(rt, v) }
            Sltiu => { let v = (self.get(rs) < ins.imm as i64 as u64) as u64; self.set32(rt, v) }
            Addu | Add => { let v = self.get32(rs).wrapping_add(self.get32(rt)); self.set32(rd, v) }
            Subu | Sub => { let v = self.get32(rs).wrapping_sub(self.get32(rt)); self.set32(rd, v) }
            And => { let v = self.get(rs) & self.get(rt); self.set(rd, v) }
            Or => { let v = self.get(rs) | self.get(rt); self.set(rd, v) }
            Xor => { let v = self.get(rs) ^ self.get(rt); self.set(rd, v) }
            Nor => { let v = !(self.get(rs) | self.get(rt)); self.set(rd, v) }
            Daddu | Dadd => { let v = self.get(rs).wrapping_add(self.get(rt)); self.set(rd, v) }
            Dsubu | Dsub => { let v = self.get(rs).wrapping_sub(self.get(rt)); self.set(rd, v) }
            Slt => { let v = (s64(self.get(rs)) < s64(self.get(rt))) as u64; self.set32(rd, v) }
            Sltu => { let v = (self.get(rs) < self.get(rt)) as u64; self.set32(rd, v) }
            Movz => if self.get(rt) == 0 { let v = self.get(rs); self.set(rd, v) },
            Movn => if self.get(rt) != 0 { let v = self.get(rs); self.set(rd, v) },
            Sll | Srl | Sra | Sllv | Srlv | Srav => {
                let n = if matches!(ins.mnem, Sllv | Srlv | Srav) { self.get(rs) & 31 } else { ins.imm as u64 };
                let v = self.get32(rt);
                let r = match ins.mnem {
                    Sll | Sllv => ((v as u128) << n) as u64,
                    Srl | Srlv => (v & M32) >> n,
                    _ => (s32(v) >> n) as u64,
                };
                self.set32(rd, r);
            }
            Dsll | Dsrl | Dsra | Dsll32 | Dsrl32 | Dsra32 | Dsllv | Dsrlv | Dsrav => {
                let n = if matches!(ins.mnem, Dsllv | Dsrlv | Dsrav) { self.get(rs) & 63 } else { ins.imm as u64 };
                let n = if matches!(ins.mnem, Dsll32 | Dsrl32 | Dsra32) { n + 32 } else { n };
                let v = self.get(rt);
                let r = match ins.mnem {
                    Dsll | Dsll32 | Dsllv => ((v as u128) << n) as u64,
                    Dsrl | Dsrl32 | Dsrlv => ((v as u128) >> n) as u64,
                    _ => ((s64(v) as i128) >> n) as u64,
                };
                self.set(rd, r);
            }
            Mult | Multu | Div | Divu | Mfhi | Mflo | Mthi | Mtlo | Madd | Maddu => self.muldiv(ins, ins.mnem),
            Mult1 | Multu1 | Div1 | Divu1 | Mfhi1 | Mflo1 | Mthi1 | Mtlo1 | Madd1 | Maddu1 => {
                let base = match ins.mnem {
                    Mult1 => Mult, Multu1 => Multu, Div1 => Div, Divu1 => Divu, Mfhi1 => Mfhi,
                    Mflo1 => Mflo, Mthi1 => Mthi, Mtlo1 => Mtlo, Madd1 => Madd, _ => Maddu,
                };
                std::mem::swap(&mut self.hi, &mut self.hi1);
                std::mem::swap(&mut self.lo, &mut self.lo1);
                self.muldiv(ins, base);
                std::mem::swap(&mut self.hi, &mut self.hi1);
                std::mem::swap(&mut self.lo, &mut self.lo1);
            }
            Lb | Lbu | Lh | Lhu | Lw | Lwu | Ld => {
                let (size, signed) = match ins.mnem {
                    Lb => (1, true), Lbu => (1, false), Lh => (2, true), Lhu => (2, false),
                    Lw => (4, true), Lwu => (4, false), _ => (8, false),
                };
                let a = self.addr(ins);
                let v = self.memory.read_int(a, size, signed)? as u64;
                if size == 8 || !signed { self.set(rt, v) } else { self.set32(rt, v) }
            }
            Sb | Sh | Sw | Sd => {
                let size = match ins.mnem { Sb => 1, Sh => 2, Sw => 4, _ => 8 };
                let a = self.addr(ins);
                let v = self.get(rt);
                self.memory.write_int(a, v, size)?;
            }
            Lq => {
                let a = self.addr(ins) & !0xF;
                let lo = self.memory.read_int(a, 8, false)? as u64;
                self.set(rt, lo);
                let hi = self.memory.read_int(a.wrapping_add(8), 8, false)? as u64;
                self.regs_hi[rt] = hi;
            }
            Sq => {
                let a = self.addr(ins) & !0xF;
                let (lo, hi) = (self.get(rt), self.regs_hi[rt]);
                self.memory.write_int(a, lo, 8)?;
                self.memory.write_int(a.wrapping_add(8), hi, 8)?;
            }
            Lwl => {
                let a = self.addr(ins);
                let keep = (3 - (a & 3)) * 8;
                let word = self.memory.read_int(a & !3, 4, false)? as u64;
                let v = (word << keep) | (self.get32(rt) & ((1u64 << keep) - 1));
                self.set32(rt, v);
            }
            Lwr => {
                let a = self.addr(ins);
                let drop = (a & 3) * 8;
                let word = self.memory.read_int(a & !3, 4, false)? as u64;
                let merged = ((word >> drop) | (self.get32(rt) & !(M32 >> drop))) & M32;
                if drop == 0 {
                    self.set32(rt, merged);
                } else {
                    let v = (self.get(rt) & !M32) | merged;
                    self.set(rt, v);
                }
            }
            Ldl => {
                let a = self.addr(ins);
                let keep = (7 - (a & 7)) * 8;
                let d = self.memory.read_int(a & !7, 8, false)? as u64;
                let v = (((d as u128) << keep) as u64) | (self.get(rt) & (((1u128 << keep) - 1) as u64));
                self.set(rt, v);
            }
            Ldr => {
                let a = self.addr(ins);
                let drop = (a & 7) * 8;
                let d = self.memory.read_int(a & !7, 8, false)? as u64;
                let v = (d >> drop) | (self.get(rt) & !(u64::MAX >> drop));
                self.set(rt, v);
            }
            Swl | Sdl => {
                let size: u32 = if ins.mnem == Swl { 4 } else { 8 };
                let a = self.addr(ins);
                let offset = a & (size - 1);
                let count = offset + 1;
                let masked = if size == 8 { self.get(rt) } else { self.get(rt) & M32 };
                let value = masked >> (8 * (size - count));
                self.memory.write(a - offset, &value.to_le_bytes()[..count as usize])?;
            }
            Swr | Sdr => {
                let size: u32 = if ins.mnem == Swr { 4 } else { 8 };
                let a = self.addr(ins);
                let count = size - (a & (size - 1));
                let value = self.get(rt);
                self.memory.write(a, &value.to_le_bytes()[..count as usize])?;
            }
            Lwc1 => {
                let a = self.addr(ins);
                let v = self.memory.read_int(a, 4, false)? as u64;
                self.fpr[rt] = v;
            }
            Swc1 => {
                let a = self.addr(ins);
                let v = self.fpr[rt] & M32;
                self.memory.write_int(a, v, 4)?;
            }
            Mtc1 => self.fpr[rd] = self.get32(rt),
            Mfc1 => { let v = self.fpr[rd] & M32; self.set32(rt, v) }
            Cfc1 => {
                let v = if rd == 0 {
                    FPU_IMPLEMENTATION
                } else if rd == 31 {
                    if self.fp_cond { FCR31_CONDITION } else { 0 }
                } else {
                    0
                };
                self.set32(rt, v);
            }
            Ctc1 => if rd == 31 { self.fp_cond = self.get32(rt) & FCR31_CONDITION != 0 },
            AddS | SubS | MulS | MaxS | MinS => {
                let a = from_bits(self.fpr[ins.fs() as usize]);
                let b = from_bits(self.fpr[ins.ft() as usize]);
                let v = match ins.mnem {
                    AddS => a + b, SubS => a - b, MulS => a * b,
                    MaxS => if b > a { b } else { a },
                    _ => if b < a { b } else { a },
                };
                self.fpr[ins.fd() as usize] = to_bits(f32r(v));
            }
            DivS => {
                let a = self.fpr[ins.fs() as usize];
                let b = self.fpr[ins.ft() as usize];
                let divisor = from_bits(b);
                self.fpr[ins.fd() as usize] = if divisor == 0.0 {
                    ((a ^ b) & 0x8000_0000) | 0x7F7F_FFFF
                } else {
                    to_bits(f32r(from_bits(a) / divisor))
                };
            }
            MovS | NegS | AbsS => {
                let a = from_bits(self.fpr[ins.fs() as usize]);
                let v = match ins.mnem { MovS => a, NegS => -a, _ => a.abs() };
                self.fpr[ins.fd() as usize] = to_bits(f32r(v));
            }
            SqrtS => {
                let a = from_bits(self.fpr[ins.ft() as usize]);
                self.fpr[ins.fd() as usize] = to_bits(f32r(if a >= 0.0 { py_sqrt(a) } else { 0.0 }));
            }
            RsqrtS => {
                let num = self.fpr[ins.fs() as usize];
                let root = py_sqrt(from_bits(self.fpr[ins.ft() as usize]).abs());
                self.fpr[ins.fd() as usize] = if root == 0.0 {
                    (num & 0x8000_0000) | 0x7F7F_FFFF
                } else {
                    to_bits(f32r(from_bits(num) / root))
                };
            }
            CvtWS => {
                let bits = self.fpr[ins.fs() as usize] & M32;
                self.fpr[ins.fd() as usize] = if (bits & 0x7F80_0000) <= 0x4E80_0000 {
                    (from_bits(bits).trunc() as i64 as u64) & M32
                } else if bits & 0x8000_0000 != 0 {
                    0x8000_0000
                } else {
                    0x7FFF_FFFF
                };
            }
            CvtSW => self.fpr[ins.fd() as usize] = to_bits(f32r(s32(self.fpr[ins.fs() as usize]) as f64)),
            CEqS | CLtS | CLeS | CFS => {
                let a = from_bits(self.fpr[ins.fs() as usize]);
                let b = from_bits(self.fpr[ins.ft() as usize]);
                self.fp_cond = match ins.mnem {
                    CEqS => a == b, CLtS => a < b, CLeS => a <= b, _ => false,
                };
            }
            AddaS | SubaS | MulaS | MaddaS | MsubaS | MaddS | MsubS => {
                let a = from_bits(self.fpr[ins.fs() as usize]);
                let b = from_bits(self.fpr[ins.ft() as usize]);
                let acc = from_bits(self.fp_acc);
                let v = f32r(match ins.mnem {
                    AddaS => a + b, SubaS => a - b, MulaS => a * b,
                    MaddaS | MaddS => acc + a * b,
                    _ => acc - a * b,
                });
                if matches!(ins.mnem, MaddS | MsubS) {
                    self.fpr[ins.fd() as usize] = to_bits(v);
                } else {
                    self.fp_acc = to_bits(v);
                }
            }
            Lqc2 => {
                let a = self.addr(ins) & !0xF;
                let mut lanes = [0u64; 4];
                for i in 0..4 {
                    lanes[i] = self.memory.read_int(a.wrapping_add(4 * i as u32), 4, false)? as u64;
                }
                if rt != 0 { self.vu.vf[rt] = lanes; }
            }
            Sqc2 => {
                let a = self.addr(ins) & !0xF;
                let lanes = self.vu.vf[rt];
                let mut b = [0u8; 16];
                for i in 0..4 {
                    b[4 * i..4 * i + 4].copy_from_slice(&(lanes[i] as u32).to_le_bytes());
                }
                self.memory.write(a, &b)?;
            }
            Qmtc2 | Ctc2 => {
                let (lo, hi) = (self.get(rt), self.regs_hi[rt]);
                self.vu.move_to(ins.raw, ins.mnem == Qmtc2, lo, hi);
            }
            Qmfc2 => {
                let index = ((ins.raw >> 11) & 0x1F) as usize;
                let row = self.vu.vf[index];
                if rt != 0 {
                    self.regs[rt] = row[0] | (row[1] << 32);
                    self.regs_hi[rt] = row[2] | (row[3] << 32);
                }
            }
            Cfc2 => {
                let index = ((ins.raw >> 11) & 0x1F) as usize;
                if vu0::UNREADABLE.contains(&index) {
                    return Err(EmuError::UnsupportedInstruction {
                        addr: ins.addr, word: ins.raw, mnemonic: "cfc2".into(),
                    });
                }
                let low = if index == vu0::REG_VPU_STAT { 0 } else { self.vu.vc[index] };
                self.set32(rt, low);
            }
            Cop2Special => {
                let base = ins.cop2_base();
                match vu0::classify_base(base) {
                    Some(v) => self.vu.execute(v, ins.raw),
                    None => {
                        return Err(EmuError::UnsupportedInstruction {
                            addr: ins.addr, word: ins.raw, mnemonic: ins.mnemonic_string(),
                        });
                    }
                }
            }
            // MMI instructions matching emu.py _HANDLERS
            Pand => { let v = self.q_get(rs) & self.q_get(rt); self.q_set(rd, v); }
            Por => { let v = self.q_get(rs) | self.q_get(rt); self.q_set(rd, v); }
            Pxor => { let v = self.q_get(rs) ^ self.q_get(rt); self.q_set(rd, v); }
            Pnor => { let v = !(self.q_get(rs) | self.q_get(rt)); self.q_set(rd, v); }
            Pcpyld => {
                if rd != 0 {
                    let (lo, hi) = (self.get(rt), self.get(rs));
                    self.regs[rd] = lo;
                    self.regs_hi[rd] = hi;
                }
            }
            Pcpyud => {
                if rd != 0 {
                    let (lo, hi) = (self.regs_hi[rs], self.regs_hi[rt]);
                    self.regs[rd] = lo;
                    self.regs_hi[rd] = hi;
                }
            }
            Pcpyh => {
                let val = self.q_get(rt);
                let lo_h = val & 0xFFFF;
                let hi_h = (val >> 64) & 0xFFFF;
                let mut out = 0u128;
                for lane in 0..4 {
                    out |= lo_h << (lane * 16);
                    out |= hi_h << (64 + lane * 16);
                }
                self.q_set(rd, out);
            }
            Paddb | Psubb | Paddub => {
                let (a, b) = (self.q_get(rs), self.q_get(rt));
                let mut out = 0u128;
                for lane in 0..16 {
                    let sh = lane * 8;
                    let x = ((a >> sh) & 0xFF) as u32;
                    let y = ((b >> sh) & 0xFF) as u32;
                    let r = match ins.mnem {
                        Paddb => x.wrapping_add(y) & 0xFF,
                        Psubb => x.wrapping_sub(y) & 0xFF,
                        _ => (x + y).min(0xFF),
                    };
                    out |= (r as u128) << sh;
                }
                self.q_set(rd, out);
            }
            Paddh | Pmaxh | Pminh => {
                let (a, b) = (self.q_get(rs), self.q_get(rt));
                let mut out = 0u128;
                for lane in 0..8 {
                    let sh = lane * 16;
                    let x = ((a >> sh) & 0xFFFF) as u16;
                    let y = ((b >> sh) & 0xFFFF) as u16;
                    let r = match ins.mnem {
                        Paddh => x.wrapping_add(y),
                        Pmaxh => if (x as i16) >= (y as i16) { x } else { y },
                        _ => if (x as i16) <= (y as i16) { x } else { y },
                    };
                    out |= (r as u128) << sh;
                }
                self.q_set(rd, out);
            }
            Paddw | Psubw | Pmaxw | Pminw | Padduw | Pabsw => {
                let (a, b) = (self.q_get(rs), self.q_get(rt));
                let mut out = 0u128;
                for lane in 0..4 {
                    let sh = lane * 32;
                    let x = ((a >> sh) & 0xFFFF_FFFF) as u32;
                    let y = ((b >> sh) & 0xFFFF_FFFF) as u32;
                    let r = match ins.mnem {
                        Paddw => x.wrapping_add(y),
                        Psubw => x.wrapping_sub(y),
                        Pmaxw => if (x as i32) >= (y as i32) { x } else { y },
                        Pminw => if (x as i32) <= (y as i32) { x } else { y },
                        Padduw => (x as u64 + y as u64).min(0xFFFF_FFFF) as u32,
                        _ => ((y as i32 as i64).abs().min(0x7FFF_FFFF)) as u32,
                    };
                    out |= (r as u128) << sh;
                }
                self.q_set(rd, out);
            }
            Pcgtb | Pceqb => {
                let (a, b) = (self.q_get(rs), self.q_get(rt));
                let mut out = 0u128;
                for lane in 0..16 {
                    let sh = lane * 8;
                    let x = ((a >> sh) & 0xFF) as u8;
                    let y = ((b >> sh) & 0xFF) as u8;
                    let ok = if ins.mnem == Pcgtb { (x as i8) > (y as i8) } else { x == y };
                    if ok { out |= 0xFFu128 << sh; }
                }
                self.q_set(rd, out);
            }
            Pcgth | Pceqh => {
                let (a, b) = (self.q_get(rs), self.q_get(rt));
                let mut out = 0u128;
                for lane in 0..8 {
                    let sh = lane * 16;
                    let x = ((a >> sh) & 0xFFFF) as u16;
                    let y = ((b >> sh) & 0xFFFF) as u16;
                    let ok = if ins.mnem == Pcgth { (x as i16) > (y as i16) } else { x == y };
                    if ok { out |= 0xFFFFu128 << sh; }
                }
                self.q_set(rd, out);
            }
            Pcgtw | Pceqw => {
                let (a, b) = (self.q_get(rs), self.q_get(rt));
                let mut out = 0u128;
                for lane in 0..4 {
                    let sh = lane * 32;
                    let x = ((a >> sh) & 0xFFFF_FFFF) as u32;
                    let y = ((b >> sh) & 0xFFFF_FFFF) as u32;
                    let ok = if ins.mnem == Pcgtw { (x as i32) > (y as i32) } else { x == y };
                    if ok { out |= 0xFFFF_FFFFu128 << sh; }
                }
                self.q_set(rd, out);
            }
            Psllh | Psrlh | Psrah => {
                let val = self.q_get(rt);
                let amt = (ins.imm as u32) & 0xF;
                let mut out = 0u128;
                for lane in 0..8 {
                    let sh = lane * 16;
                    let x = ((val >> sh) & 0xFFFF) as u16;
                    let r = match ins.mnem {
                        Psllh => x << amt,
                        Psrlh => x >> amt,
                        _ => ((x as i16) >> amt) as u16,
                    };
                    out |= (r as u128) << sh;
                }
                self.q_set(rd, out);
            }
            Psllw | Psrlw | Psraw => {
                let val = self.q_get(rt);
                let amt = (ins.imm as u32) & 0x1F;
                let mut out = 0u128;
                for lane in 0..4 {
                    let sh = lane * 32;
                    let x = ((val >> sh) & 0xFFFF_FFFF) as u32;
                    let r = match ins.mnem {
                        Psllw => x << amt,
                        Psrlw => x >> amt,
                        _ => ((x as i32) >> amt) as u32,
                    };
                    out |= (r as u128) << sh;
                }
                self.q_set(rd, out);
            }
            Pextlb => {
                let (a, b) = (self.get(rs), self.get(rt));
                let mut out = 0u128;
                for i in 0..8 {
                    out |= (((b >> (i * 8)) & 0xFF) as u128) << (2 * i * 8);
                    out |= (((a >> (i * 8)) & 0xFF) as u128) << ((2 * i + 1) * 8);
                }
                self.q_set(rd, out);
            }
            Pextlh => {
                let (a, b) = (self.get(rs), self.get(rt));
                let mut out = 0u128;
                for i in 0..4 {
                    out |= (((b >> (i * 16)) & 0xFFFF) as u128) << (2 * i * 16);
                    out |= (((a >> (i * 16)) & 0xFFFF) as u128) << ((2 * i + 1) * 16);
                }
                self.q_set(rd, out);
            }
            Pextlw => {
                let (a, b) = (self.get(rs), self.get(rt));
                let out = ((b & M32) as u128)
                    | (((a & M32) as u128) << 32)
                    | (((b >> 32) as u128) << 64)
                    | (((a >> 32) as u128) << 96);
                self.q_set(rd, out);
            }
            Pextub => {
                let (a, b) = (self.regs_hi[rs], self.regs_hi[rt]);
                let mut out = 0u128;
                for i in 0..8 {
                    out |= (((b >> (8 * i)) & 0xFF) as u128) << (16 * i);
                    out |= (((a >> (8 * i)) & 0xFF) as u128) << (16 * i + 8);
                }
                self.q_set(rd, out);
            }
            Pextuh => {
                let (a, b) = (self.regs_hi[rs], self.regs_hi[rt]);
                let mut out = 0u128;
                for i in 0..4 {
                    out |= (((b >> (16 * i)) & 0xFFFF) as u128) << (32 * i);
                    out |= (((a >> (16 * i)) & 0xFFFF) as u128) << (32 * i + 16);
                }
                self.q_set(rd, out);
            }
            Pextuw => {
                let (a, b) = (self.regs_hi[rs], self.regs_hi[rt]);
                let out = ((b & M32) as u128)
                    | (((a & M32) as u128) << 32)
                    | (((b >> 32) as u128) << 64)
                    | (((a >> 32) as u128) << 96);
                self.q_set(rd, out);
            }
            Ppacb => {
                let (a, b) = (self.q_get(rs), self.q_get(rt));
                let mut out = 0u128;
                for i in 0..8 {
                    out |= ((b >> (16 * i)) & 0xFF) << (8 * i);
                    out |= ((a >> (16 * i)) & 0xFF) << (64 + 8 * i);
                }
                self.q_set(rd, out);
            }
            Ppach => {
                let (a, b) = (self.q_get(rs), self.q_get(rt));
                let mut out = 0u128;
                for i in 0..4 {
                    out |= ((b >> (32 * i)) & 0xFFFF) << (16 * i);
                    out |= ((a >> (32 * i)) & 0xFFFF) << (64 + 16 * i);
                }
                self.q_set(rd, out);
            }
            Qfsrv => {
                let hi = self.q_get(rs);
                let lo = self.q_get(rt);
                let s = (self.sa & 0xFF) as u32;
                let out = if s == 0 {
                    lo
                } else if s < 128 {
                    (lo >> s) | (hi << (128 - s))
                } else {
                    hi >> (s - 128)
                };
                self.q_set(rd, out);
            }
            Mtsab => self.sa = ((self.get(rs) ^ (ins.imm as u64 & 0xFFFF)) & 0xF) * 8,
            Mtsah => self.sa = ((self.get(rs) ^ (ins.imm as u64 & 0xFFFF)) & 0x7) * 16,
            Pmulth => {
                let (a, b) = (self.q_get(rs), self.q_get(rt));
                let mut p = [0u64; 8];
                for i in 0..8 {
                    let x = ((a >> (16 * i)) & 0xFFFF) as u16 as i16 as i64;
                    let y = ((b >> (16 * i)) & 0xFFFF) as u16 as i16 as i64;
                    p[i] = (x * y) as u32 as u64;
                }
                self.lo = p[0] | (p[1] << 32);
                self.hi = p[2] | (p[3] << 32);
                self.lo1 = p[4] | (p[5] << 32);
                self.hi1 = p[6] | (p[7] << 32);
                let out = (p[0] as u128)
                    | ((p[2] as u128) << 32)
                    | ((p[4] as u128) << 64)
                    | ((p[6] as u128) << 96);
                self.q_set(rd, out);
            }
            _ => {
                return Err(EmuError::UnsupportedInstruction {
                    addr: ins.addr,
                    word: ins.raw,
                    mnemonic: ins.mnemonic_string(),
                });
            }
        }
        Ok(())
    }
}
