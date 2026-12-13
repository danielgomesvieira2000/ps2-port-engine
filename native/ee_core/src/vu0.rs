//! VU0 in macro mode: vu0.py, operation by operation.

pub const M32: u64 = 0xFFFF_FFFF;
const SIGN: u64 = 0x8000_0000;
const MAX: u64 = 0x7F7F_FFFF;
pub const ONE: u64 = 0x3F80_0000;
pub const REG_R: usize = 20;
pub const REG_I: usize = 21;
pub const REG_Q: usize = 22;
pub const REG_VPU_STAT: usize = 29;
pub const UNREADABLE: [usize; 4] = [16, 17, 18, 26];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fmac { Add, Sub, Mul, Madd, Msub, Max, Mini }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum V {
    /// operation, operand (0: vector, 1-4: x/y/z/w broadcast, 5: Q, 6: I), to the accumulator
    Fmac(Fmac, u8, bool),
    Opmula, Opmsub, Move, Mr32, Abs, Itof(u32), Ftoi(u32), Nop, Div, Sqrt, Rsqrt,
    Mtir, Mfir, Iadd, Isub, Iand, Ior, Iaddi, Rinit, Rxor, Rget, Rnext,
    Qmtc2, Ctc2, Qmfc2, Cfc2,
}

/// vu0._split
fn split(base: &str) -> Option<(Fmac, bool, &str)> {
    let name = &base[1..];
    for (text, op) in [("madd", Fmac::Madd), ("msub", Fmac::Msub), ("mini", Fmac::Mini),
                       ("max", Fmac::Max), ("add", Fmac::Add), ("sub", Fmac::Sub), ("mul", Fmac::Mul)] {
        if let Some(rest) = name.strip_prefix(text) {
            let to_acc = rest.starts_with('a') && !matches!(op, Fmac::Max | Fmac::Mini);
            return Some((op, to_acc, if to_acc { &rest[1..] } else { rest }));
        }
    }
    None
}

/// The operation for a COP2 mnemonic, as emu._cop2 and vu0.execute choose it;
/// None where they refuse (left to Python, which raises).
pub fn classify(mnemonic: &str, word: u32, supported: bool) -> Option<V> {
    match mnemonic {
        "qmtc2" => return Some(V::Qmtc2),
        "ctc2" => return Some(V::Ctc2),
        "qmfc2" => return Some(V::Qmfc2),
        "cfc2" => {
            let index = ((word >> 11) & 0x1F) as usize;
            return if UNREADABLE.contains(&index) { None } else { Some(V::Cfc2) };
        }
        _ => {}
    }
    if !supported {
        return None;
    }
    let base = mnemonic.split('.').next().unwrap();
    if base != "vopmula" && base != "vopmsub" {
        if let Some((op, to_acc, operand)) = split(base) {
            let b = match operand { "" => 0, "x" => 1, "y" => 2, "z" => 3, "w" => 4, "q" => 5, "i" => 6, _ => return None };
            return Some(V::Fmac(op, b, to_acc));
        }
    }
    Some(match base {
        "vopmula" => V::Opmula, "vopmsub" => V::Opmsub, "vmove" => V::Move, "vmr32" => V::Mr32,
        "vabs" => V::Abs,
        "vitof0" => V::Itof(0), "vitof4" => V::Itof(4), "vitof12" => V::Itof(12), "vitof15" => V::Itof(15),
        "vftoi0" => V::Ftoi(0), "vftoi4" => V::Ftoi(4), "vftoi12" => V::Ftoi(12), "vftoi15" => V::Ftoi(15),
        "vnop" | "vwaitq" | "vclipw" => V::Nop,
        "vdiv" => V::Div, "vsqrt" => V::Sqrt, "vrsqrt" => V::Rsqrt, "vmtir" => V::Mtir, "vmfir" => V::Mfir,
        "viadd" => V::Iadd, "visub" => V::Isub, "viand" => V::Iand, "vior" => V::Ior, "viaddi" => V::Iaddi,
        "vrinit" => V::Rinit, "vrxor" => V::Rxor, "vrget" => V::Rget, "vrnext" => V::Rnext,
        _ => return None,
    })
}

pub fn clean(bits: u64) -> u64 {
    let exponent = bits & 0x7F80_0000;
    if exponent == 0 { return bits & SIGN; }
    if exponent == 0x7F80_0000 { return (bits & SIGN) | MAX; }
    bits & M32
}

pub fn value(bits: u64) -> f64 { f32::from_bits(clean(bits) as u32) as f64 }

pub fn result(number: f64) -> u64 {
    if number.is_nan() { return MAX; }
    let bits = (number as f32).to_bits() as u64;
    if bits & 0x7F80_0000 == 0x7F80_0000 { return (bits & SIGN) | MAX; }
    if bits & 0x7F80_0000 == 0 { return bits & SIGN; }
    bits
}

fn order(bits: u64) -> i64 {
    let magnitude = (bits & 0x7FFF_FFFF) as i64;
    if bits & SIGN != 0 { -magnitude } else { magnitude }
}

pub fn binary(op: Fmac, a: u64, b: u64, acc: u64) -> u64 {
    let (x, y) = (value(a), value(b));
    match op {
        Fmac::Add => result(x + y),
        Fmac::Sub => result(x - y),
        Fmac::Mul => result(x * y),
        Fmac::Madd => result(value(acc) + value(result(x * y))),
        Fmac::Msub => result(value(acc) - value(result(x * y))),
        Fmac::Max => (if order(a) < order(b) { b } else { a }) & M32,
        Fmac::Mini => (if order(b) < order(a) { b } else { a }) & M32,
    }
}

fn s32(x: u64) -> i64 { (x as u32) as i32 as i64 }

fn float_to_int(number: f64) -> u64 {
    if number >= 2147483647.0 { return 0x7FFF_FFFF; }
    if number <= -2147483648.0 { return 0x8000_0000; }
    (number.trunc() as i64 as u64) & M32
}

pub struct Vu {
    pub vf: [[u64; 4]; 32],
    pub vc: [u64; 32],
    pub vacc: [u64; 4],
}

impl Vu {
    fn write(&mut self, word: u32, index: usize, values: [u64; 4]) {
        if index != 0 {
            let dest = (word >> 21) & 0xF;
            for (lane, bit) in [8, 4, 2, 1].iter().enumerate() {
                if dest & bit != 0 { self.vf[index][lane] = values[lane] & M32; }
            }
        }
    }

    /// vu0.execute, for an operation classify accepted.
    pub fn execute(&mut self, v: V, word: u32) {
        let (fd, fs, ft) = (((word >> 6) & 0x1F) as usize, ((word >> 11) & 0x1F) as usize, ((word >> 16) & 0x1F) as usize);
        let dest = (word >> 21) & 0xF;
        let lanes = |lane: usize| dest & [8, 4, 2, 1][lane] != 0;
        let fsf = ((word >> 21) & 3) as usize;
        let ftf = ((word >> 23) & 3) as usize;
        match v {
            V::Fmac(op, operand, to_acc) => {
                let b = match operand {
                    0 => self.vf[ft],
                    1..=4 => [self.vf[ft][operand as usize - 1]; 4],
                    5 => [self.vc[REG_Q]; 4],
                    _ => [self.vc[REG_I]; 4],
                };
                let a = self.vf[fs];
                let mut out = [0u64; 4];
                for lane in 0..4 { out[lane] = binary(op, a[lane], b[lane], self.vacc[lane]); }
                if to_acc {
                    for lane in 0..4 { if lanes(lane) { self.vacc[lane] = out[lane]; } }
                } else {
                    self.write(word, fd, out);
                }
            }
            V::Opmula => {
                let (a, b) = (self.vf[fs], self.vf[ft]);
                let out = [result(value(a[1]) * value(b[2])), result(value(a[2]) * value(b[0])),
                           result(value(a[0]) * value(b[1]))];
                for lane in 0..3 { if lanes(lane) { self.vacc[lane] = out[lane]; } }
            }
            V::Opmsub => {
                let (a, b, acc) = (self.vf[fs], self.vf[ft], self.vacc);
                let out = [binary(Fmac::Msub, a[1], b[2], acc[0]), binary(Fmac::Msub, a[2], b[0], acc[1]),
                           binary(Fmac::Msub, a[0], b[1], acc[2])];
                if fd != 0 { for lane in 0..3 { if lanes(lane) { self.vf[fd][lane] = out[lane]; } } }
            }
            V::Move => { let a = self.vf[fs]; self.write(word, ft, a) }
            V::Mr32 => { let a = self.vf[fs]; self.write(word, ft, [a[1], a[2], a[3], a[0]]) }
            V::Abs => { let a = self.vf[fs]; self.write(word, ft, a.map(|x| clean(x) & !SIGN & M32)) }
            V::Itof(n) => { let a = self.vf[fs]; self.write(word, ft, a.map(|x| result(s32(x) as f64 / (1u64 << n) as f64))) }
            V::Ftoi(n) => { let a = self.vf[fs]; self.write(word, ft, a.map(|x| float_to_int(value(x) * (1u64 << n) as f64))) }
            V::Nop => {}
            V::Div => {
                let (num, den) = (self.vf[fs][fsf], self.vf[ft][ftf]);
                self.vc[REG_Q] = if value(den) == 0.0 { ((num ^ den) & SIGN) | MAX } else { result(value(num) / value(den)) };
            }
            V::Sqrt => self.vc[REG_Q] = result(value(self.vf[ft][ftf]).abs().sqrt()),
            V::Rsqrt => {
                let (num, den) = (self.vf[fs][fsf], self.vf[ft][ftf]);
                let root = value(den).abs().sqrt();
                self.vc[REG_Q] = if root == 0.0 { (num & SIGN) | MAX } else { result(value(num) / root) };
            }
            V::Mtir => if ft != 0 && ft < 16 { self.vc[ft] = self.vf[fs][fsf] & 0xFFFF },
            V::Mfir => {
                let mut e = self.vc[fs] & 0xFFFF;
                if e & 0x8000 != 0 { e = e.wrapping_sub(0x10000) & M32; }
                self.write(word, ft, [e; 4]);
            }
            V::Iadd | V::Isub | V::Iand | V::Ior => {
                let (a, b) = (self.vc[fs], self.vc[ft]);
                let out = match v { V::Iadd => a.wrapping_add(b), V::Isub => a.wrapping_sub(b), V::Iand => a & b, _ => a | b };
                if 0 < fd && fd < 16 { self.vc[fd] = out & 0xFFFF; }
            }
            V::Iaddi => {
                let imm: i64 = if fd & 0x10 != 0 { fd as i64 - 32 } else { fd as i64 };
                if 0 < ft && ft < 16 { self.vc[ft] = self.vc[fs].wrapping_add(imm as u64) & 0xFFFF; }
            }
            V::Rinit => self.vc[REG_R] = ONE | (self.vf[fs][fsf] & 0x7F_FFFF),
            V::Rxor => self.vc[REG_R] = ONE | ((self.vc[REG_R] ^ self.vf[fs][fsf]) & 0x7F_FFFF),
            V::Rget => { let r = self.vc[REG_R]; self.write(word, ft, [r; 4]) }
            V::Rnext => {
                if ft != 0 {
                    let r = self.vc[REG_R];
                    let bit = ((r >> 4) & 1) ^ ((r >> 22) & 1);
                    self.vc[REG_R] = ONE | ((((r << 1) & M32) ^ bit) & 0x7F_FFFF);
                    let r = self.vc[REG_R];
                    self.write(word, ft, [r; 4]);
                }
            }
            _ => unreachable!(),
        }
    }

    /// vu0.move_to
    pub fn move_to(&mut self, word: u32, qmtc2: bool, rt_value: u64, rt_high: u64) {
        let index = ((word >> 11) & 0x1F) as usize;
        if qmtc2 {
            if index != 0 {
                self.vf[index] = [rt_value & M32, (rt_value >> 32) & M32, rt_high & M32, (rt_high >> 32) & M32];
            }
            return;
        }
        if index < 16 {
            if index != 0 { self.vc[index] = rt_value & 0xFFFF; }
        } else if index == REG_R {
            self.vc[REG_R] = ONE | (rt_value & 0x7F_FFFF);
        } else {
            self.vc[index] = rt_value & M32;
        }
    }
}
