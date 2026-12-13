//! VU0 macro mode operations, matching ps2decomp/vu0.py and ee_core/src/vu0.rs.

pub const M32: u64 = 0xFFFF_FFFF;
const SIGN: u64 = 0x8000_0000;
const MAX: u64 = 0x7F7F_FFFF;
pub const ONE: u64 = 0x3F80_0000;
pub const REG_R: usize = 20;
pub const REG_I: usize = 21;
pub const REG_Q: usize = 22;
pub const REG_VPU_STAT: usize = 29;
pub const UNREADABLE: [usize; 4] = [16, 17, 18, 26];

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Fmac {
    Add,
    Sub,
    Mul,
    Madd,
    Msub,
    Max,
    Mini,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)]
pub enum V {
    /// operation, operand (0: vector, 1-4: x/y/z/w broadcast, 5: Q, 6: I), to the accumulator
    Fmac(Fmac, u8, bool),
    Opmula, Opmsub, Move, Mr32, Abs, Itof(u32), Ftoi(u32), Nop, Div, Sqrt, Rsqrt,
    Mtir, Mfir, Iadd, Isub, Iand, Ior, Iaddi, Rinit, Rxor, Rget, Rnext,
    Qmtc2, Ctc2, Qmfc2, Cfc2,
}

/// vu0._split
pub fn split_fmac(base: &str) -> Option<(Fmac, bool, &str)> {
    if !base.starts_with('v') {
        return None;
    }
    let name = &base[1..];
    for (text, op) in [
        ("madd", Fmac::Madd), ("msub", Fmac::Msub), ("mini", Fmac::Mini),
        ("max", Fmac::Max), ("add", Fmac::Add), ("sub", Fmac::Sub), ("mul", Fmac::Mul),
    ] {
        if let Some(rest) = name.strip_prefix(text) {
            let to_acc = rest.starts_with('a') && !matches!(op, Fmac::Max | Fmac::Mini);
            return Some((op, to_acc, if to_acc { &rest[1..] } else { rest }));
        }
    }
    None
}

pub fn is_supported_base(base: &str) -> bool {
    if matches!(
        base,
        "vopmula" | "vopmsub" | "vmove" | "vmr32" | "vabs"
            | "vitof0" | "vitof4" | "vitof12" | "vitof15"
            | "vftoi0" | "vftoi4" | "vftoi12" | "vftoi15"
            | "vnop" | "vwaitq" | "vclipw"
            | "vdiv" | "vsqrt" | "vrsqrt"
            | "vmtir" | "vmfir" | "viadd" | "visub" | "viand" | "vior" | "viaddi"
            | "vrinit" | "vrxor" | "vrget" | "vrnext"
    ) {
        return true;
    }
    if let Some((_op, _to_acc, operand)) = split_fmac(base) {
        return matches!(operand, "" | "x" | "y" | "z" | "w" | "q" | "i");
    }
    false
}

pub fn classify_base(base: &str) -> Option<V> {
    if !is_supported_base(base) {
        return None;
    }
    if base != "vopmula" && base != "vopmsub" {
        if let Some((op, to_acc, operand)) = split_fmac(base) {
            let b = match operand {
                "" => 0, "x" => 1, "y" => 2, "z" => 3, "w" => 4, "q" => 5, "i" => 6,
                _ => return None,
            };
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

#[inline]
pub fn clean(bits: u64) -> u64 {
    let exponent = bits & 0x7F80_0000;
    if exponent == 0 { return bits & SIGN; }
    if exponent == 0x7F80_0000 { return (bits & SIGN) | MAX; }
    bits & M32
}

#[inline]
pub fn value(bits: u64) -> f64 {
    f32::from_bits(clean(bits) as u32) as f64
}

#[inline]
pub fn result(number: f64) -> u64 {
    if number.is_nan() { return MAX; }
    let bits = (number as f32).to_bits() as u64;
    if bits & 0x7F80_0000 == 0x7F80_0000 { return (bits & SIGN) | MAX; }
    if bits & 0x7F80_0000 == 0 { return bits & SIGN; }
    bits
}

#[inline]
fn order(bits: u64) -> i64 {
    let magnitude = (bits & 0x7FFF_FFFF) as i64;
    if bits & SIGN != 0 { -magnitude } else { magnitude }
}

#[inline]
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

#[inline]
fn s32(x: u64) -> i64 { (x as u32) as i32 as i64 }

#[inline]
pub fn vu_abs(a: u64) -> u64 { clean(a) & !SIGN & M32 }

#[inline]
pub fn vu_itof(a: u64, shift: u32) -> u64 {
    result(s32(a) as f64 / (1u64 << shift) as f64)
}

#[inline]
pub fn vu_ftoi(a: u64, shift: u32) -> u64 {
    let number = value(a) * (1u64 << shift) as f64;
    if number >= 2147483647.0 { return 0x7FFF_FFFF; }
    if number <= -2147483648.0 { return 0x8000_0000; }
    (number.trunc() as i64 as u64) & M32
}

#[inline]
pub fn vu_div(num: u64, den: u64) -> u64 {
    if value(den) == 0.0 {
        ((num ^ den) & SIGN) | MAX
    } else {
        result(value(num) / value(den))
    }
}

#[inline]
pub fn vu_sqrt(a: u64) -> u64 {
    result(value(a).abs().sqrt())
}

#[inline]
pub fn vu_rsqrt(num: u64, den: u64) -> u64 {
    let root = value(den).abs().sqrt();
    if root == 0.0 {
        (num & SIGN) | MAX
    } else {
        result(value(num) / root)
    }
}

#[derive(Clone, Debug)]
pub struct Vu {
    pub vf: [[u64; 4]; 32],
    pub vc: [u64; 32],
    pub vacc: [u64; 4],
}

impl Vu {
    pub fn initial() -> Self {
        let mut vf = [[0u64; 4]; 32];
        vf[0] = [0, 0, 0, ONE];
        let mut vc = [0u64; 32];
        vc[REG_R] = ONE;
        vc[REG_Q] = ONE;
        Vu { vf, vc, vacc: [0; 4] }
    }

    pub fn reset(&mut self) {
        self.vf = [[0u64; 4]; 32];
        self.vf[0] = [0, 0, 0, ONE];
        self.vc = [0u64; 32];
        self.vc[REG_R] = ONE;
        self.vc[REG_Q] = ONE;
        self.vacc = [0; 4];
    }

    fn write(&mut self, word: u32, index: usize, values: [u64; 4]) {
        if index != 0 {
            let dest = (word >> 21) & 0xF;
            for (lane, bit) in [8, 4, 2, 1].iter().enumerate() {
                if dest & bit != 0 {
                    self.vf[index][lane] = values[lane] & M32;
                }
            }
        }
    }

    pub fn execute(&mut self, v: V, word: u32) {
        let (fd, fs, ft) = (
            ((word >> 6) & 0x1F) as usize,
            ((word >> 11) & 0x1F) as usize,
            ((word >> 16) & 0x1F) as usize,
        );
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
                for lane in 0..4 {
                    out[lane] = binary(op, a[lane], b[lane], self.vacc[lane]);
                }
                if to_acc {
                    for lane in 0..4 {
                        if lanes(lane) { self.vacc[lane] = out[lane]; }
                    }
                } else {
                    self.write(word, fd, out);
                }
            }
            V::Opmula => {
                let (a, b) = (self.vf[fs], self.vf[ft]);
                let out = [
                    result(value(a[1]) * value(b[2])),
                    result(value(a[2]) * value(b[0])),
                    result(value(a[0]) * value(b[1])),
                ];
                for lane in 0..3 { if lanes(lane) { self.vacc[lane] = out[lane]; } }
            }
            V::Opmsub => {
                let (a, b, acc) = (self.vf[fs], self.vf[ft], self.vacc);
                let out = [
                    binary(Fmac::Msub, a[1], b[2], acc[0]),
                    binary(Fmac::Msub, a[2], b[0], acc[1]),
                    binary(Fmac::Msub, a[0], b[1], acc[2]),
                ];
                if fd != 0 {
                    for lane in 0..3 { if lanes(lane) { self.vf[fd][lane] = out[lane]; } }
                }
            }
            V::Move => { let a = self.vf[fs]; self.write(word, ft, a) }
            V::Mr32 => { let a = self.vf[fs]; self.write(word, ft, [a[1], a[2], a[3], a[0]]) }
            V::Abs => { let a = self.vf[fs]; self.write(word, ft, a.map(vu_abs)) }
            V::Itof(n) => { let a = self.vf[fs]; self.write(word, ft, a.map(|x| vu_itof(x, n))) }
            V::Ftoi(n) => { let a = self.vf[fs]; self.write(word, ft, a.map(|x| vu_ftoi(x, n))) }
            V::Nop => {}
            V::Div => self.vc[REG_Q] = vu_div(self.vf[fs][fsf], self.vf[ft][ftf]),
            V::Sqrt => self.vc[REG_Q] = vu_sqrt(self.vf[ft][ftf]),
            V::Rsqrt => self.vc[REG_Q] = vu_rsqrt(self.vf[fs][fsf], self.vf[ft][ftf]),
            V::Mtir => if ft != 0 && ft < 16 { self.vc[ft] = self.vf[fs][fsf] & 0xFFFF },
            V::Mfir => {
                let mut e = self.vc[fs] & 0xFFFF;
                if e & 0x8000 != 0 { e = e.wrapping_sub(0x10000) & M32; }
                self.write(word, ft, [e; 4]);
            }
            V::Iadd | V::Isub | V::Iand | V::Ior => {
                let (a, b) = (self.vc[fs], self.vc[ft]);
                let out = match v {
                    V::Iadd => a.wrapping_add(b),
                    V::Isub => a.wrapping_sub(b),
                    V::Iand => a & b,
                    _ => a | b,
                };
                if 0 < fd && fd < 16 { self.vc[fd] = out & 0xFFFF; }
            }
            V::Iaddi => {
                let imm: i64 = if fd & 0x10 != 0 { fd as i64 - 32 } else { fd as i64 };
                if 0 < ft && ft < 16 {
                    self.vc[ft] = self.vc[fs].wrapping_add(imm as u64) & 0xFFFF;
                }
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

    pub fn move_to(&mut self, word: u32, qmtc2: bool, rt_value: u64, rt_high: u64) {
        let index = ((word >> 11) & 0x1F) as usize;
        if qmtc2 {
            if index != 0 {
                self.vf[index] = [
                    rt_value & M32,
                    (rt_value >> 32) & M32,
                    rt_high & M32,
                    (rt_high >> 32) & M32,
                ];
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
