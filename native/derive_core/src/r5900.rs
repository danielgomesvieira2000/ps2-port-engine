//! R5900 instruction decoder and operand classification, matching ps2decomp/r5900.py.

use crate::vu0;

pub const FLAG_BRANCH: u16 = 1 << 0;
pub const FLAG_JUMP: u16 = 1 << 1;
pub const FLAG_CALL: u16 = 1 << 2;
pub const FLAG_RETURN: u16 = 1 << 3;
pub const FLAG_LIKELY: u16 = 1 << 4;
pub const FLAG_LOAD: u16 = 1 << 5;
pub const FLAG_STORE: u16 = 1 << 6;
pub const FLAG_FLOAT: u16 = 1 << 7;
pub const FLAG_HAS_DELAY_SLOT: u16 = 1 << 8;
pub const FLAG_TRAP: u16 = 1 << 9;
pub const FLAG_INVALID: u16 = 1 << 10;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u16)]
pub enum Mnemonic {
    Invalid,
    Nop,
    // SPECIAL
    Sll, Srl, Sra, Sllv, Srlv, Srav,
    Jr, Jalr, Movz, Movn, Syscall, Break, Sync,
    Mfhi, Mthi, Mflo, Mtlo,
    Dsllv, Dsrlv, Dsrav,
    Mult, Multu, Div, Divu, Dmult, Dmultu, Ddiv, Ddivu,
    Add, Addu, Sub, Subu, And, Or, Xor, Nor,
    Mfsa, Mtsa, Slt, Sltu, Dadd, Daddu, Dsub, Dsubu,
    Tge, Tgeu, Tlt, Tltu, Teq, Tne,
    Dsll, Dsrl, Dsra, Dsll32, Dsrl32, Dsra32,
    // REGIMM
    Bltz, Bgez, Bltzl, Bgezl,
    Tgei, Tgeiu, Tlti, Tltiu, Teqi, Tnei,
    Bltzal, Bgezal, Bltzall, Bgezall,
    Mtsab, Mtsah,
    // J / JAL / branches
    J, Jal, B,
    Beq, Bne, Blez, Bgtz, Beql, Bnel, Blezl, Bgtzl,
    // I-type
    Addi, Addiu, Slti, Sltiu, Andi, Ori, Xori, Lui, Daddi, Daddiu,
    // Memory
    Lb, Lh, Lwl, Lw, Lbu, Lhu, Lwr, Lwu,
    Sb, Sh, Swl, Sw, Sdl, Sdr, Swr,
    Lwc0, Lwc1, Pref, Cache, Lqc2, Ld, Swc1, Sqc2, Sd,
    Ldl, Ldr, Lq, Sq,
    // COP0
    Mfc0, Mtc0, Bc0f, Bc0t, Bc0fl, Bc0tl, Bc0Unknown,
    Tlbr, Tlbwi, Tlbwr, Tlbp, Eret, Ei, Di,
    // COP1
    Mfc1, Cfc1, Mtc1, Ctc1,
    Bc1f, Bc1t, Bc1fl, Bc1tl, Bc1Unknown,
    AddS, SubS, MulS, DivS, SqrtS, AbsS, MovS, NegS, RsqrtS,
    AddaS, SubaS, MulaS, MaddS, MsubS, MaddaS, MsubaS,
    CvtWS, MaxS, MinS, CFS, CEqS, CLtS, CLeS, CvtSW,
    // COP2 (VU0)
    Qmfc2, Cfc2, Qmtc2, Ctc2,
    Bc2f, Bc2t, Bc2fl, Bc2tl, Bc2Unknown,
    Cop2Special,
    // MMI
    Madd, Maddu, Plzcw,
    Mfhi1, Mthi1, Mflo1, Mtlo1,
    Mult1, Multu1, Div1, Divu1, Madd1, Maddu1,
    PmfhlLw, PmfhlUw, PmfhlSlw, PmfhlLh, PmfhlSh, PmthlLw,
    Psllh, Psrlh, Psrah, Psllw, Psrlw, Psraw,
    // MMI0
    Paddw, Psubw, Pcgtw, Pmaxw, Paddh, Psubh, Pcgth, Pmaxh, Paddb, Psubb, Pcgtb,
    Paddsw, Psubsw, Pextlw, Ppacw, Paddsh, Psubsh, Pextlh, Ppach,
    Paddsb, Psubsb, Pextlb, Ppacb, Pext5, Ppac5,
    // MMI1
    Pabsw, Pceqw, Pminw, Padsbh, Pabsh, Pceqh, Pminh, Pceqb,
    Padduw, Psubuw, Pextuw, Padduh, Psubuh, Pextuh, Paddub, Psubub, Pextub, Qfsrv,
    // MMI2
    Pmaddw, Psllvw, Psrlvw, Pmsubw, Pmfhi, Pmflo, Pinth, Pmultw, Pdivw, Pcpyld,
    Pmaddh, Phmadh, Pand, Pxor, Pmsubh, Phmsbh,
    Pexeh, Prevh, Pmulth, Pdivbw, Pexew, Prot3w,
    // MMI3
    Pmadduw, Psravw, Pmthi, Pmtlo, Pinteh, Pmultuw, Pdivuw, Pcpyud,
    Por, Pnor, Pexch, Pcpyh, Pexcw,
}

impl Mnemonic {
    pub fn name(self) -> &'static str {
        use Mnemonic::*;
        match self {
            Invalid => ".word",
            Nop => "nop",
            Sll => "sll", Srl => "srl", Sra => "sra", Sllv => "sllv", Srlv => "srlv", Srav => "srav",
            Jr => "jr", Jalr => "jalr", Movz => "movz", Movn => "movn",
            Syscall => "syscall", Break => "break", Sync => "sync",
            Mfhi => "mfhi", Mthi => "mthi", Mflo => "mflo", Mtlo => "mtlo",
            Dsllv => "dsllv", Dsrlv => "dsrlv", Dsrav => "dsrav",
            Mult => "mult", Multu => "multu", Div => "div", Divu => "divu",
            Dmult => "dmult", Dmultu => "dmultu", Ddiv => "ddiv", Ddivu => "ddivu",
            Add => "add", Addu => "addu", Sub => "sub", Subu => "subu",
            And => "and", Or => "or", Xor => "xor", Nor => "nor",
            Mfsa => "mfsa", Mtsa => "mtsa", Slt => "slt", Sltu => "sltu",
            Dadd => "dadd", Daddu => "daddu", Dsub => "dsub", Dsubu => "dsubu",
            Tge => "tge", Tgeu => "tgeu", Tlt => "tlt", Tltu => "tltu", Teq => "teq", Tne => "tne",
            Dsll => "dsll", Dsrl => "dsrl", Dsra => "dsra",
            Dsll32 => "dsll32", Dsrl32 => "dsrl32", Dsra32 => "dsra32",
            Bltz => "bltz", Bgez => "bgez", Bltzl => "bltzl", Bgezl => "bgezl",
            Tgei => "tgei", Tgeiu => "tgeiu", Tlti => "tlti", Tltiu => "tltiu",
            Teqi => "teqi", Tnei => "tnei",
            Bltzal => "bltzal", Bgezal => "bgezal", Bltzall => "bltzall", Bgezall => "bgezall",
            Mtsab => "mtsab", Mtsah => "mtsah",
            J => "j", Jal => "jal", B => "b",
            Beq => "beq", Bne => "bne", Blez => "blez", Bgtz => "bgtz",
            Beql => "beql", Bnel => "bnel", Blezl => "blezl", Bgtzl => "bgtzl",
            Addi => "addi", Addiu => "addiu", Slti => "slti", Sltiu => "sltiu",
            Andi => "andi", Ori => "ori", Xori => "xori", Lui => "lui",
            Daddi => "daddi", Daddiu => "daddiu",
            Lb => "lb", Lh => "lh", Lwl => "lwl", Lw => "lw",
            Lbu => "lbu", Lhu => "lhu", Lwr => "lwr", Lwu => "lwu",
            Sb => "sb", Sh => "sh", Swl => "swl", Sw => "sw",
            Sdl => "sdl", Sdr => "sdr", Swr => "swr",
            Lwc0 => "lwc0", Lwc1 => "lwc1", Pref => "pref", Cache => "cache",
            Lqc2 => "lqc2", Ld => "ld", Swc1 => "swc1", Sqc2 => "sqc2", Sd => "sd",
            Ldl => "ldl", Ldr => "ldr", Lq => "lq", Sq => "sq",
            Mfc0 => "mfc0", Mtc0 => "mtc0",
            Bc0f => "bc0f", Bc0t => "bc0t", Bc0fl => "bc0fl", Bc0tl => "bc0tl", Bc0Unknown => "bc0?",
            Tlbr => "tlbr", Tlbwi => "tlbwi", Tlbwr => "tlbwr", Tlbp => "tlbp",
            Eret => "eret", Ei => "ei", Di => "di",
            Mfc1 => "mfc1", Cfc1 => "cfc1", Mtc1 => "mtc1", Ctc1 => "ctc1",
            Bc1f => "bc1f", Bc1t => "bc1t", Bc1fl => "bc1fl", Bc1tl => "bc1tl", Bc1Unknown => "bc1?",
            AddS => "add.s", SubS => "sub.s", MulS => "mul.s", DivS => "div.s",
            SqrtS => "sqrt.s", AbsS => "abs.s", MovS => "mov.s", NegS => "neg.s", RsqrtS => "rsqrt.s",
            AddaS => "adda.s", SubaS => "suba.s", MulaS => "mula.s",
            MaddS => "madd.s", MsubS => "msub.s", MaddaS => "madda.s", MsubaS => "msuba.s",
            CvtWS => "cvt.w.s", MaxS => "max.s", MinS => "min.s",
            CFS => "c.f.s", CEqS => "c.eq.s", CLtS => "c.lt.s", CLeS => "c.le.s", CvtSW => "cvt.s.w",
            Qmfc2 => "qmfc2", Cfc2 => "cfc2", Qmtc2 => "qmtc2", Ctc2 => "ctc2",
            Bc2f => "bc2f", Bc2t => "bc2t", Bc2fl => "bc2fl", Bc2tl => "bc2tl", Bc2Unknown => "bc2?",
            Cop2Special => "cop2",
            Madd => "madd", Maddu => "maddu", Plzcw => "plzcw",
            Mfhi1 => "mfhi1", Mthi1 => "mthi1", Mflo1 => "mflo1", Mtlo1 => "mtlo1",
            Mult1 => "mult1", Multu1 => "multu1", Div1 => "div1", Divu1 => "divu1",
            Madd1 => "madd1", Maddu1 => "maddu1",
            PmfhlLw => "pmfhl.lw", PmfhlUw => "pmfhl.uw", PmfhlSlw => "pmfhl.slw",
            PmfhlLh => "pmfhl.lh", PmfhlSh => "pmfhl.sh", PmthlLw => "pmthl.lw",
            Psllh => "psllh", Psrlh => "psrlh", Psrah => "psrah",
            Psllw => "psllw", Psrlw => "psrlw", Psraw => "psraw",
            Paddw => "paddw", Psubw => "psubw", Pcgtw => "pcgtw", Pmaxw => "pmaxw",
            Paddh => "paddh", Psubh => "psubh", Pcgth => "pcgth", Pmaxh => "pmaxh",
            Paddb => "paddb", Psubb => "psubb", Pcgtb => "pcgtb",
            Paddsw => "paddsw", Psubsw => "psubsw", Pextlw => "pextlw", Ppacw => "ppacw",
            Paddsh => "paddsh", Psubsh => "psubsh", Pextlh => "pextlh", Ppach => "ppach",
            Paddsb => "paddsb", Psubsb => "psubsb", Pextlb => "pextlb", Ppacb => "ppacb",
            Pext5 => "pext5", Ppac5 => "ppac5",
            Pabsw => "pabsw", Pceqw => "pceqw", Pminw => "pminw", Padsbh => "padsbh",
            Pabsh => "pabsh", Pceqh => "pceqh", Pminh => "pminh", Pceqb => "pceqb",
            Padduw => "padduw", Psubuw => "psubuw", Pextuw => "pextuw",
            Padduh => "padduh", Psubuh => "psubuh", Pextuh => "pextuh",
            Paddub => "paddub", Psubub => "psubub", Pextub => "pextub", Qfsrv => "qfsrv",
            Pmaddw => "pmaddw", Psllvw => "psllvw", Psrlvw => "psrlvw", Pmsubw => "pmsubw",
            Pmfhi => "pmfhi", Pmflo => "pmflo", Pinth => "pinth",
            Pmultw => "pmultw", Pdivw => "pdivw", Pcpyld => "pcpyld",
            Pmaddh => "pmaddh", Phmadh => "phmadh", Pand => "pand", Pxor => "pxor",
            Pmsubh => "pmsubh", Phmsbh => "phmsbh",
            Pexeh => "pexeh", Prevh => "prevh", Pmulth => "pmulth", Pdivbw => "pdivbw",
            Pexew => "pexew", Prot3w => "prot3w",
            Pmadduw => "pmadduw", Psravw => "psravw", Pmthi => "pmthi", Pmtlo => "pmtlo",
            Pinteh => "pinteh", Pmultuw => "pmultuw", Pdivuw => "pdivuw", Pcpyud => "pcpyud",
            Por => "por", Pnor => "pnor", Pexch => "pexch", Pcpyh => "pcpyh", Pexcw => "pexcw",
        }
    }
}

/// Decoded R5900 instruction, matching r5900.Instruction fields.
#[derive(Clone, Copy, Debug)]
pub struct Insn {
    pub addr: u32,
    pub raw: u32,
    pub mnem: Mnemonic,
    pub flags: u16,
    pub target: i64, // -1 if none
    pub rs: u8,
    pub rt: u8,
    pub rd: u8,
    pub imm: i32,
}

impl Insn {
    #[inline] pub fn is_branch(&self) -> bool { self.flags & FLAG_BRANCH != 0 }
    #[inline] pub fn is_jump(&self) -> bool { self.flags & FLAG_JUMP != 0 }
    #[inline] pub fn is_call(&self) -> bool { self.flags & FLAG_CALL != 0 }
    #[inline] pub fn is_return(&self) -> bool { self.flags & FLAG_RETURN != 0 }
    #[inline] pub fn is_likely(&self) -> bool { self.flags & FLAG_LIKELY != 0 }
    #[inline] pub fn has_delay_slot(&self) -> bool { self.flags & FLAG_HAS_DELAY_SLOT != 0 }
    #[inline] pub fn is_valid(&self) -> bool { self.flags & FLAG_INVALID == 0 }
    #[inline] pub fn ends_block(&self) -> bool {
        self.is_return() || (self.is_jump() && !self.is_call())
    }
    #[inline] pub fn fd(&self) -> u8 { ((self.raw >> 6) & 0x1F) as u8 }
    #[inline] pub fn fs(&self) -> u8 { ((self.raw >> 11) & 0x1F) as u8 }
    #[inline] pub fn ft(&self) -> u8 { ((self.raw >> 16) & 0x1F) as u8 }

    /// For COP2 special instructions, returns the base mnemonic (e.g. "vaddx", "cop2").
    pub fn cop2_base(&self) -> &'static str {
        cop2_base_name(self.raw)
    }

    pub fn mnemonic_string(&self) -> String {
        if self.mnem == Mnemonic::Cop2Special {
            let base = cop2_base_name(self.raw);
            if base == "cop2" {
                return "cop2".to_string();
            }
            let funct = self.raw & 0x3F;
            if funct >= 0x3C {
                if matches!(base, "vclipw" | "vnop" | "vdiv" | "vsqrt" | "vrsqrt"
                    | "vwaitq" | "vmtir" | "vrinit" | "vrxor") {
                    return base.to_string();
                }
            } else if matches!(base, "viadd" | "visub" | "viaddi" | "viand" | "vior"
                | "vcallms" | "vcallmsr") {
                return base.to_string();
            }
            let dest = (self.raw >> 21) & 0xF;
            let mut mask = String::with_capacity(4);
            if dest & 8 != 0 { mask.push('x'); }
            if dest & 4 != 0 { mask.push('y'); }
            if dest & 2 != 0 { mask.push('z'); }
            if dest & 1 != 0 { mask.push('w'); }
            if mask.is_empty() { mask.push_str("xyzw"); }
            format!("{}.{}", base, mask)
        } else {
            self.mnem.name().to_string()
        }
    }
}

pub fn cop2_base_name(word: u32) -> &'static str {
    let funct = word & 0x3F;
    if funct >= 0x3C {
        let index = (word & 0x3) | ((word >> 4) & 0x7C);
        match index {
            0x00 => "vaddax", 0x01 => "vadday", 0x02 => "vaddaz", 0x03 => "vaddaw",
            0x04 => "vsubax", 0x05 => "vsubay", 0x06 => "vsubaz", 0x07 => "vsubaw",
            0x08 => "vmaddax", 0x09 => "vmadday", 0x0A => "vmaddaz", 0x0B => "vmaddaw",
            0x0C => "vmsubax", 0x0D => "vmsubay", 0x0E => "vmsubaz", 0x0F => "vmsubaw",
            0x10 => "vitof0", 0x11 => "vitof4", 0x12 => "vitof12", 0x13 => "vitof15",
            0x14 => "vftoi0", 0x15 => "vftoi4", 0x16 => "vftoi12", 0x17 => "vftoi15",
            0x18 => "vmulax", 0x19 => "vmulay", 0x1A => "vmulaz", 0x1B => "vmulaw",
            0x1C => "vmulaq", 0x1D => "vabs", 0x1E => "vmulai", 0x1F => "vclipw",
            0x20 => "vaddaq", 0x21 => "vmaddaq", 0x22 => "vaddai", 0x23 => "vmaddai",
            0x24 => "vsubaq", 0x25 => "vmsubaq", 0x26 => "vsubai", 0x27 => "vmsubai",
            0x28 => "vadda", 0x29 => "vmadda", 0x2A => "vmula",
            0x2C => "vsuba", 0x2D => "vmsuba", 0x2E => "vopmula", 0x2F => "vnop",
            0x30 => "vmove", 0x31 => "vmr32",
            0x34 => "vlqi", 0x35 => "vsqi", 0x36 => "vlqd", 0x37 => "vsqd",
            0x38 => "vdiv", 0x39 => "vsqrt", 0x3A => "vrsqrt", 0x3B => "vwaitq",
            0x3C => "vmtir", 0x3D => "vmfir", 0x3E => "vilwr", 0x3F => "viswr",
            0x40 => "vrnext", 0x41 => "vrget", 0x42 => "vrinit", 0x43 => "vrxor",
            _ => "cop2",
        }
    } else {
        match funct {
            0x00 => "vaddx", 0x01 => "vaddy", 0x02 => "vaddz", 0x03 => "vaddw",
            0x04 => "vsubx", 0x05 => "vsuby", 0x06 => "vsubz", 0x07 => "vsubw",
            0x08 => "vmaddx", 0x09 => "vmaddy", 0x0A => "vmaddz", 0x0B => "vmaddw",
            0x0C => "vmsubx", 0x0D => "vmsuby", 0x0E => "vmsubz", 0x0F => "vmsubw",
            0x10 => "vmaxx", 0x11 => "vmaxy", 0x12 => "vmaxz", 0x13 => "vmaxw",
            0x14 => "vminix", 0x15 => "vminiy", 0x16 => "vminiz", 0x17 => "vminiw",
            0x18 => "vmulx", 0x19 => "vmuly", 0x1A => "vmulz", 0x1B => "vmulw",
            0x1C => "vmulq", 0x1D => "vmaxi", 0x1E => "vmuli", 0x1F => "vminii",
            0x20 => "vaddq", 0x21 => "vmaddq", 0x22 => "vaddi", 0x23 => "vmaddi",
            0x24 => "vsubq", 0x25 => "vmsubq", 0x26 => "vsubi", 0x27 => "vmsubi",
            0x28 => "vadd", 0x29 => "vmadd", 0x2A => "vmul", 0x2B => "vmax",
            0x2C => "vsub", 0x2D => "vmsub", 0x2E => "vopmsub", 0x2F => "vmini",
            0x30 => "viadd", 0x31 => "visub", 0x32 => "viaddi",
            0x34 => "viand", 0x35 => "vior",
            0x38 => "vcallms", 0x39 => "vcallmsr",
            _ => "cop2",
        }
    }
}

#[inline] fn simm(w: u32) -> i32 { (w as u16) as i16 as i32 }
#[inline] fn branch_target(w: u32, addr: u32) -> i64 {
    (addr as i64) + 4 + ((simm(w) as i64) << 2)
}
#[inline] fn jump_target(w: u32, addr: u32) -> i64 {
    (((addr as i64) + 4) & 0xF000_0000) | (((w & 0x03FF_FFFF) as i64) << 2)
}

#[inline]
fn invalid(word: u32, addr: u32) -> Insn {
    Insn { addr, raw: word, mnem: Mnemonic::Invalid, flags: FLAG_INVALID, target: -1, rs: 0, rt: 0, rd: 0, imm: 0 }
}

pub fn decode(word: u32, addr: u32) -> Insn {
    use Mnemonic::*;
    if word == 0 {
        return Insn { addr, raw: 0, mnem: Nop, flags: 0, target: -1, rs: 0, rt: 0, rd: 0, imm: 0 };
    }
    let op = (word >> 26) & 0x3F;
    let rs = ((word >> 21) & 0x1F) as u8;
    let rt = ((word >> 16) & 0x1F) as u8;
    let rd = ((word >> 11) & 0x1F) as u8;
    let sa = ((word >> 6) & 0x1F) as i32;
    let funct = word & 0x3F;

    match op {
        0x00 => {
            if funct == 0x08 {
                let mut flags = FLAG_JUMP | FLAG_HAS_DELAY_SLOT;
                if rs == 31 { flags |= FLAG_RETURN; }
                return Insn { addr, raw: word, mnem: Jr, flags, target: -1, rs, rt: 0, rd: 0, imm: 0 };
            }
            if funct == 0x09 {
                return Insn { addr, raw: word, mnem: Jalr, flags: FLAG_JUMP | FLAG_CALL | FLAG_HAS_DELAY_SLOT, target: -1, rs, rt: 0, rd, imm: 0 };
            }
            if funct == 0x18 || funct == 0x19 {
                return Insn { addr, raw: word, mnem: if funct == 0x18 { Mult } else { Multu }, flags: 0, target: -1, rs, rt, rd, imm: 0 };
            }
            if funct == 0x0C || funct == 0x0D || funct == 0x0F {
                let mnem = match funct { 0x0C => Syscall, 0x0D => Break, _ => Sync };
                return Insn { addr, raw: word, mnem, flags: 0, target: -1, rs: 0, rt: 0, rd: 0, imm: 0 };
            }
            let mnem = match funct {
                0x00 => Sll, 0x02 => Srl, 0x03 => Sra,
                0x04 => Sllv, 0x06 => Srlv, 0x07 => Srav,
                0x0A => Movz, 0x0B => Movn,
                0x10 => Mfhi, 0x11 => Mthi, 0x12 => Mflo, 0x13 => Mtlo,
                0x14 => Dsllv, 0x16 => Dsrlv, 0x17 => Dsrav,
                0x1A => Div, 0x1B => Divu, 0x1C => Dmult, 0x1D => Dmultu, 0x1E => Ddiv, 0x1F => Ddivu,
                0x20 => Add, 0x21 => Addu, 0x22 => Sub, 0x23 => Subu,
                0x24 => And, 0x25 => Or, 0x26 => Xor, 0x27 => Nor,
                0x28 => Mfsa, 0x29 => Mtsa, 0x2A => Slt, 0x2B => Sltu,
                0x2C => Dadd, 0x2D => Daddu, 0x2E => Dsub, 0x2F => Dsubu,
                0x30 => Tge, 0x31 => Tgeu, 0x32 => Tlt, 0x33 => Tltu, 0x34 => Teq, 0x36 => Tne,
                0x38 => Dsll, 0x3A => Dsrl, 0x3B => Dsra,
                0x3C => Dsll32, 0x3E => Dsrl32, 0x3F => Dsra32,
                _ => return invalid(word, addr),
            };
            let flags = if (0x30..=0x36).contains(&funct) { FLAG_TRAP } else { 0 };
            Insn { addr, raw: word, mnem, flags, target: -1, rs, rt, rd, imm: sa }
        }
        0x01 => {
            let mnem = match rt {
                0x00 => Bltz, 0x01 => Bgez, 0x02 => Bltzl, 0x03 => Bgezl,
                0x08 => Tgei, 0x09 => Tgeiu, 0x0A => Tlti, 0x0B => Tltiu, 0x0C => Teqi, 0x0E => Tnei,
                0x10 => Bltzal, 0x11 => Bgezal, 0x12 => Bltzall, 0x13 => Bgezall,
                0x18 => Mtsab, 0x19 => Mtsah,
                _ => return invalid(word, addr),
            };
            if matches!(mnem, Mtsab | Mtsah) {
                return Insn { addr, raw: word, mnem, flags: 0, target: -1, rs, rt: 0, rd: 0, imm: (word & 0xFFFF) as i32 };
            }
            if matches!(mnem, Tgei | Tgeiu | Tlti | Tltiu | Teqi | Tnei) {
                return Insn { addr, raw: word, mnem, flags: FLAG_TRAP, target: -1, rs, rt: 0, rd: 0, imm: 0 };
            }
            let target = branch_target(word, addr);
            let mut flags = FLAG_BRANCH | FLAG_HAS_DELAY_SLOT;
            if matches!(mnem, Bltzl | Bgezl | Bltzall | Bgezall) { flags |= FLAG_LIKELY; }
            if matches!(mnem, Bltzal | Bgezal | Bltzall | Bgezall) { flags |= FLAG_CALL; }
            Insn { addr, raw: word, mnem, flags, target, rs, rt: 0, rd: 0, imm: 0 }
        }
        0x02 => Insn { addr, raw: word, mnem: J, flags: FLAG_JUMP | FLAG_HAS_DELAY_SLOT, target: jump_target(word, addr), rs: 0, rt: 0, rd: 0, imm: 0 },
        0x03 => Insn { addr, raw: word, mnem: Jal, flags: FLAG_JUMP | FLAG_CALL | FLAG_HAS_DELAY_SLOT, target: jump_target(word, addr), rs: 0, rt: 0, rd: 0, imm: 0 },
        0x04 | 0x05 | 0x06 | 0x07 | 0x14 | 0x15 | 0x16 | 0x17 => {
            let target = branch_target(word, addr);
            if op == 0x04 && rs == 0 && rt == 0 {
                return Insn { addr, raw: word, mnem: B, flags: FLAG_JUMP | FLAG_HAS_DELAY_SLOT, target, rs: 0, rt: 0, rd: 0, imm: 0 };
            }
            let (mnem, likely) = match op {
                0x04 => (Beq, false), 0x05 => (Bne, false), 0x06 => (Blez, false), 0x07 => (Bgtz, false),
                0x14 => (Beql, true), 0x15 => (Bnel, true), 0x16 => (Blezl, true), _ => (Bgtzl, true),
            };
            let flags = FLAG_BRANCH | FLAG_HAS_DELAY_SLOT | if likely { FLAG_LIKELY } else { 0 };
            Insn { addr, raw: word, mnem, flags, target, rs, rt, rd: 0, imm: 0 }
        }
        0x0F => Insn { addr, raw: word, mnem: Lui, flags: 0, target: -1, rs: 0, rt, rd: 0, imm: (word & 0xFFFF) as i32 },
        0x10 => {
            match rs {
                0x00 => Insn { addr, raw: word, mnem: Mfc0, flags: 0, target: -1, rs: 0, rt, rd, imm: 0 },
                0x04 => Insn { addr, raw: word, mnem: Mtc0, flags: 0, target: -1, rs: 0, rt, rd, imm: 0 },
                0x08 => {
                    let target = branch_target(word, addr);
                    let mnem = match rt { 0 => Bc0f, 1 => Bc0t, 2 => Bc0fl, 3 => Bc0tl, _ => Bc0Unknown };
                    Insn { addr, raw: word, mnem, flags: FLAG_BRANCH | FLAG_HAS_DELAY_SLOT, target, rs: 0, rt: 0, rd: 0, imm: 0 }
                }
                0x10 => {
                    let mnem = match funct {
                        0x01 => Tlbr, 0x02 => Tlbwi, 0x06 => Tlbwr, 0x08 => Tlbp,
                        0x18 => Eret, 0x38 => Ei, 0x39 => Di,
                        _ => return invalid(word, addr),
                    };
                    let flags = if mnem == Eret { FLAG_JUMP } else { 0 };
                    Insn { addr, raw: word, mnem, flags, target: -1, rs: 0, rt: 0, rd: 0, imm: 0 }
                }
                _ => invalid(word, addr),
            }
        }
        0x11 => {
            match rs {
                0x00 => Insn { addr, raw: word, mnem: Mfc1, flags: FLAG_FLOAT, target: -1, rs: 0, rt, rd, imm: 0 },
                0x02 => Insn { addr, raw: word, mnem: Cfc1, flags: FLAG_FLOAT, target: -1, rs: 0, rt, rd, imm: 0 },
                0x04 => Insn { addr, raw: word, mnem: Mtc1, flags: FLAG_FLOAT, target: -1, rs: 0, rt, rd, imm: 0 },
                0x06 => Insn { addr, raw: word, mnem: Ctc1, flags: FLAG_FLOAT, target: -1, rs: 0, rt, rd, imm: 0 },
                0x08 => {
                    let target = branch_target(word, addr);
                    let mnem = match rt { 0 => Bc1f, 1 => Bc1t, 2 => Bc1fl, 3 => Bc1tl, _ => Bc1Unknown };
                    let mut flags = FLAG_BRANCH | FLAG_HAS_DELAY_SLOT | FLAG_FLOAT;
                    if rt >= 2 { flags |= FLAG_LIKELY; }
                    Insn { addr, raw: word, mnem, flags, target, rs: 0, rt: 0, rd: 0, imm: 0 }
                }
                0x10 => {
                    let mnem = match funct {
                        0x00 => AddS, 0x01 => SubS, 0x02 => MulS, 0x03 => DivS,
                        0x04 => SqrtS, 0x05 => AbsS, 0x06 => MovS, 0x07 => NegS,
                        0x16 => RsqrtS, 0x18 => AddaS, 0x19 => SubaS, 0x1A => MulaS,
                        0x1C => MaddS, 0x1D => MsubS, 0x1E => MaddaS, 0x1F => MsubaS,
                        0x24 => CvtWS, 0x28 => MaxS, 0x29 => MinS,
                        0x30 => CFS, 0x32 => CEqS, 0x34 => CLtS, 0x36 => CLeS,
                        _ => return invalid(word, addr),
                    };
                    Insn { addr, raw: word, mnem, flags: FLAG_FLOAT, target: -1, rs: 0, rt: 0, rd: 0, imm: 0 }
                }
                0x14 if funct == 0x20 => {
                    Insn { addr, raw: word, mnem: CvtSW, flags: FLAG_FLOAT, target: -1, rs: 0, rt: 0, rd: 0, imm: 0 }
                }
                _ => invalid(word, addr),
            }
        }
        0x12 => {
            match rs {
                0x01 => Insn { addr, raw: word, mnem: Qmfc2, flags: 0, target: -1, rs: 0, rt, rd, imm: 0 },
                0x02 => Insn { addr, raw: word, mnem: Cfc2, flags: 0, target: -1, rs: 0, rt, rd, imm: 0 },
                0x05 => Insn { addr, raw: word, mnem: Qmtc2, flags: 0, target: -1, rs: 0, rt, rd, imm: 0 },
                0x06 => Insn { addr, raw: word, mnem: Ctc2, flags: 0, target: -1, rs: 0, rt, rd, imm: 0 },
                0x08 => {
                    let target = branch_target(word, addr);
                    let mnem = match rt { 0 => Bc2f, 1 => Bc2t, 2 => Bc2fl, 3 => Bc2tl, _ => Bc2Unknown };
                    Insn { addr, raw: word, mnem, flags: FLAG_BRANCH | FLAG_HAS_DELAY_SLOT, target, rs: 0, rt: 0, rd: 0, imm: 0 }
                }
                _ if rs & 0x10 != 0 => {
                    Insn { addr, raw: word, mnem: Cop2Special, flags: 0, target: -1, rs: 0, rt: 0, rd: 0, imm: 0 }
                }
                _ => invalid(word, addr),
            }
        }
        0x1C => {
            let sub = (word >> 6) & 0x1F;
            match funct {
                0x08 => {
                    let mnem = match sub {
                        0x00 => Paddw, 0x01 => Psubw, 0x02 => Pcgtw, 0x03 => Pmaxw,
                        0x04 => Paddh, 0x05 => Psubh, 0x06 => Pcgth, 0x07 => Pmaxh,
                        0x08 => Paddb, 0x09 => Psubb, 0x0A => Pcgtb,
                        0x10 => Paddsw, 0x11 => Psubsw, 0x12 => Pextlw, 0x13 => Ppacw,
                        0x14 => Paddsh, 0x15 => Psubsh, 0x16 => Pextlh, 0x17 => Ppach,
                        0x18 => Paddsb, 0x19 => Psubsb, 0x1A => Pextlb, 0x1B => Ppacb,
                        0x1E => Pext5, 0x1F => Ppac5,
                        _ => return invalid(word, addr),
                    };
                    Insn { addr, raw: word, mnem, flags: 0, target: -1, rs, rt, rd, imm: 0 }
                }
                0x28 => {
                    let mnem = match sub {
                        0x01 => Pabsw, 0x02 => Pceqw, 0x03 => Pminw,
                        0x04 => Padsbh, 0x05 => Pabsh, 0x06 => Pceqh, 0x07 => Pminh,
                        0x0A => Pceqb,
                        0x10 => Padduw, 0x11 => Psubuw, 0x12 => Pextuw,
                        0x14 => Padduh, 0x15 => Psubuh, 0x16 => Pextuh,
                        0x18 => Paddub, 0x19 => Psubub, 0x1A => Pextub, 0x1B => Qfsrv,
                        _ => return invalid(word, addr),
                    };
                    Insn { addr, raw: word, mnem, flags: 0, target: -1, rs, rt, rd, imm: 0 }
                }
                0x09 => {
                    let mnem = match sub {
                        0x00 => Pmaddw, 0x02 => Psllvw, 0x03 => Psrlvw,
                        0x04 => Pmsubw, 0x08 => Pmfhi, 0x09 => Pmflo, 0x0A => Pinth,
                        0x0C => Pmultw, 0x0D => Pdivw, 0x0E => Pcpyld,
                        0x10 => Pmaddh, 0x11 => Phmadh, 0x12 => Pand, 0x13 => Pxor,
                        0x14 => Pmsubh, 0x15 => Phmsbh,
                        0x1A => Pexeh, 0x1B => Prevh, 0x1C => Pmulth, 0x1D => Pdivbw,
                        0x1E => Pexew, 0x1F => Prot3w,
                        _ => return invalid(word, addr),
                    };
                    if matches!(mnem, Pmfhi | Pmflo) {
                        Insn { addr, raw: word, mnem, flags: 0, target: -1, rs: 0, rt: 0, rd, imm: 0 }
                    } else {
                        Insn { addr, raw: word, mnem, flags: 0, target: -1, rs, rt, rd, imm: 0 }
                    }
                }
                0x29 => {
                    let mnem = match sub {
                        0x00 => Pmadduw, 0x03 => Psravw,
                        0x08 => Pmthi, 0x09 => Pmtlo, 0x0A => Pinteh,
                        0x0C => Pmultuw, 0x0D => Pdivuw, 0x0E => Pcpyud,
                        0x12 => Por, 0x13 => Pnor,
                        0x1A => Pexch, 0x1B => Pcpyh, 0x1E => Pexcw,
                        _ => return invalid(word, addr),
                    };
                    if matches!(mnem, Pmthi | Pmtlo) {
                        Insn { addr, raw: word, mnem, flags: 0, target: -1, rs, rt: 0, rd: 0, imm: 0 }
                    } else if mnem == Pcpyh {
                        Insn { addr, raw: word, mnem, flags: 0, target: -1, rs: 0, rt, rd, imm: 0 }
                    } else {
                        Insn { addr, raw: word, mnem, flags: 0, target: -1, rs, rt, rd, imm: 0 }
                    }
                }
                0x30 => {
                    let mnem = match sub {
                        0x00 => PmfhlLw, 0x01 => PmfhlUw, 0x02 => PmfhlSlw,
                        0x03 => PmfhlLh, 0x04 => PmfhlSh,
                        _ => return invalid(word, addr),
                    };
                    Insn { addr, raw: word, mnem, flags: 0, target: -1, rs: 0, rt: 0, rd, imm: 0 }
                }
                0x31 => Insn { addr, raw: word, mnem: PmthlLw, flags: 0, target: -1, rs, rt: 0, rd: 0, imm: 0 },
                _ => {
                    let mnem = match funct {
                        0x00 => Madd, 0x01 => Maddu, 0x04 => Plzcw,
                        0x10 => Mfhi1, 0x11 => Mthi1, 0x12 => Mflo1, 0x13 => Mtlo1,
                        0x18 => Mult1, 0x19 => Multu1, 0x1A => Div1, 0x1B => Divu1,
                        0x20 => Madd1, 0x21 => Maddu1,
                        0x34 => Psllh, 0x36 => Psrlh, 0x37 => Psrah,
                        0x3C => Psllw, 0x3E => Psrlw, 0x3F => Psraw,
                        _ => return invalid(word, addr),
                    };
                    Insn { addr, raw: word, mnem, flags: 0, target: -1, rs, rt, rd, imm: sa }
                }
            }
        }
        0x08 | 0x09 | 0x0A | 0x0B | 0x0C | 0x0D | 0x0E | 0x18 | 0x19 => {
            let mnem = match op {
                0x08 => Addi, 0x09 => Addiu, 0x0A => Slti, 0x0B => Sltiu,
                0x0C => Andi, 0x0D => Ori, 0x0E => Xori, 0x18 => Daddi, _ => Daddiu,
            };
            Insn { addr, raw: word, mnem, flags: 0, target: -1, rs, rt, rd: 0, imm: simm(word) }
        }
        0x20 | 0x21 | 0x22 | 0x23 | 0x24 | 0x25 | 0x26 | 0x27 |
        0x28 | 0x29 | 0x2A | 0x2B | 0x2C | 0x2D | 0x2E | 0x2F |
        0x30 | 0x31 | 0x33 | 0x36 | 0x37 | 0x39 | 0x3E | 0x3F |
        0x1A | 0x1B | 0x1E | 0x1F => {
            let (mnem, is_store, is_float) = match op {
                0x20 => (Lb, false, false), 0x21 => (Lh, false, false),
                0x22 => (Lwl, false, false), 0x23 => (Lw, false, false),
                0x24 => (Lbu, false, false), 0x25 => (Lhu, false, false),
                0x26 => (Lwr, false, false), 0x27 => (Lwu, false, false),
                0x28 => (Sb, true, false), 0x29 => (Sh, true, false),
                0x2A => (Swl, true, false), 0x2B => (Sw, true, false),
                0x2C => (Sdl, true, false), 0x2D => (Sdr, true, false),
                0x2E => (Swr, true, false), 0x2F => (Cache, false, false),
                0x30 => (Lwc0, false, false), 0x31 => (Lwc1, false, true),
                0x33 => (Pref, false, false), 0x36 => (Lqc2, false, false),
                0x37 => (Ld, false, false), 0x39 => (Swc1, true, true),
                0x3E => (Sqc2, true, false), 0x3F => (Sd, true, false),
                0x1A => (Ldl, false, false), 0x1B => (Ldr, false, false),
                0x1E => (Lq, false, false), _ => (Sq, true, false),
            };
            let mut flags = if is_store { FLAG_STORE } else { FLAG_LOAD };
            if is_float { flags |= FLAG_FLOAT; }
            Insn { addr, raw: word, mnem, flags, target: -1, rs, rt, rd: 0, imm: simm(word) }
        }
        _ => invalid(word, addr),
    }
}

/// Exact equivalent of structs._written_register(ins).
pub fn written_register(ins: &Insn) -> Option<u8> {
    use Mnemonic::*;
    if ins.is_call() {
        return Some(31);
    }
    if matches!(ins.mnem, Sb | Sh | Sw | Sd | Sq | Swc1)
        || ins.is_branch()
        || (ins.is_jump() && !ins.is_call())
    {
        return None;
    }
    if matches!(ins.mnem, Lwc1 | Mtc1 | Ctc1 | AddS | SubS | MulS | DivS | CFS | CEqS | CLtS | CLeS) {
        return None;
    }
    if matches!(
        ins.mnem,
        Lb | Lbu | Lh | Lhu | Lw | Lwu | Ld | Lq
            | Lui | Addiu | Addi | Daddiu | Daddi | Andi | Ori | Xori | Slti | Sltiu
            | Mfc1 | Qmfc2 | Cfc1
    ) {
        return Some(ins.rt);
    }
    if ins.rd != 0 {
        return Some(ins.rd);
    }
    None
}

/// GPRs appearing in `ins.operands` in exact order, matching r5900.py's operand tuple.
/// Returns (regs, count).
fn gpr_operands(ins: &Insn) -> ([u8; 3], usize) {
    use Mnemonic::*;
    let (rs, rt, rd) = (ins.rs, ins.rt, ins.rd);
    match ins.mnem {
        Invalid | Nop | Syscall | Break | Sync | J | Jal | B
        | Bc0f | Bc0t | Bc0fl | Bc0tl | Bc0Unknown
        | Tlbr | Tlbwi | Tlbwr | Tlbp | Eret | Ei | Di
        | Bc1f | Bc1t | Bc1fl | Bc1tl | Bc1Unknown
        | AddS | SubS | MulS | DivS | SqrtS | AbsS | MovS | NegS | RsqrtS
        | AddaS | SubaS | MulaS | MaddS | MsubS | MaddaS | MsubaS
        | CvtWS | MaxS | MinS | CFS | CEqS | CLtS | CLeS | CvtSW
        | Bc2f | Bc2t | Bc2fl | Bc2tl | Bc2Unknown | Cop2Special => ([0; 3], 0),

        // 1 GPR: d
        Mfhi | Mflo | Mfsa | Mfhi1 | Mflo1 | Pmfhi | Pmflo
        | PmfhlLw | PmfhlUw | PmfhlSlw | PmfhlLh | PmfhlSh => ([rd, 0, 0], 1),
        // 1 GPR: s
        Jr | Mthi | Mtlo | Mtsa | Mthi1 | Mtlo1 | Pmthi | Pmtlo | PmthlLw
        | Bltz | Bgez | Bltzl | Bgezl | Bltzal | Bgezal | Bltzall | Bgezall
        | Blez | Bgtz | Blezl | Bgtzl | Tgei | Tgeiu | Tlti | Tltiu | Teqi | Tnei
        | Mtsab | Mtsah => ([rs, 0, 0], 1),
        // 1 GPR: t
        Lui | Mfc0 | Mtc0 | Mfc1 | Cfc1 | Mtc1 | Ctc1 | Qmfc2 | Cfc2 | Qmtc2 | Ctc2 => ([rt, 0, 0], 1),
        // 1 GPR: mem with non-GPR rt (lwc1, swc1, lqc2, sqc2, pref, cache) -> only base rs
        Lwc1 | Swc1 | Lqc2 | Sqc2 | Pref | Cache => ([rs, 0, 0], 1),

        // jalr: (rd, rs) if rd != 31 else (rs,)
        Jalr => if rd != 31 { ([rd, rs, 0], 2) } else { ([rs, 0, 0], 1) },
        // mult/multu: (rd, rs, rt) if rd != 0 else (rs, rt)
        Mult | Multu => if rd != 0 { ([rd, rs, rt], 3) } else { ([rs, rt, 0], 2) },
        // d,t,a shifts
        Sll | Srl | Sra | Dsll | Dsrl | Dsra | Dsll32 | Dsrl32 | Dsra32
        | Psllh | Psrlh | Psrah | Psllw | Psrlw | Psraw | Pcpyh => ([rd, rt, 0], 2),
        // d,s
        Plzcw => ([rd, rs, 0], 2),
        // s,t
        Div | Divu | Dmult | Dmultu | Ddiv | Ddivu | Div1 | Divu1
        | Tge | Tgeu | Tlt | Tltu | Teq | Tne
        | Beq | Bne | Beql | Bnel => ([rs, rt, 0], 2),
        // t,s (I-type and integer mem)
        Addi | Addiu | Slti | Sltiu | Andi | Ori | Xori | Daddi | Daddiu
        | Lb | Lh | Lwl | Lw | Lbu | Lhu | Lwr | Lwu | Lwc0 | Ld | Ldl | Ldr | Lq
        | Sb | Sh | Swl | Sw | Sdl | Sdr | Swr | Sd | Sq => ([rt, rs, 0], 2),
        // d,t,s
        Sllv | Srlv | Srav | Dsllv | Dsrlv | Dsrav => ([rd, rt, rs], 3),
        // d,s,t (everything else: ALU, Movz/Movn, Madd/Maddu/Mult1/Multu1/Madd1/Maddu1, MMI0..3)
        _ => ([rd, rs, rt], 3),
    }
}

/// Bitmask of GPRs read by `ins`, matching structs._read_registers(ins) exactly.
pub fn read_registers_mask(ins: &Insn) -> u32 {
    let (ops, len) = gpr_operands(ins);
    if len == 0 {
        return 0;
    }
    let written = written_register(ins);
    let mut start = 0usize;
    if let Some(w) = written {
        if ops[0] == w {
            let count = (0..len).filter(|&i| ops[i] == w).count();
            if count == 1 {
                start = 1;
            }
        }
    }
    let mut mask = 0u32;
    for i in start..len {
        mask |= 1u32 << ops[i];
    }
    mask
}

/// Bitmasks (read_mask, written_mask) of FPRs $f0..$f31, matching calls._float_operands(ins).
pub fn float_operands_mask(ins: &Insn) -> (u32, u32) {
    use Mnemonic::*;
    let (fd, fs, ft) = (ins.fd(), ins.fs(), ins.ft());
    match ins.mnem {
        Swc1 => (1u32 << ins.rt, 0),
        Mfc1 => (1u32 << ins.rd, 0),
        CFS | CEqS | CLtS | CLeS => ((1u32 << fs) | (1u32 << ft), 0),
        Lwc1 => (0, 1u32 << ins.rt),
        Mtc1 => (0, 1u32 << ins.rd),
        // Note: ctc1 has operands (GPR[rt], "$rd") - no $fN! So names is empty.
        AddaS | SubaS | MulaS | MaddaS | MsubaS => ((1u32 << fs) | (1u32 << ft), 0),
        AddS | SubS | MulS | DivS | RsqrtS | MaddS | MsubS | MaxS | MinS => {
            ((1u32 << fs) | (1u32 << ft), 1u32 << fd)
        }
        SqrtS => (1u32 << ft, 1u32 << fd),
        AbsS | MovS | NegS | CvtWS | CvtSW => (1u32 << fs, 1u32 << fd),
        _ => (0, 0),
    }
}

/// Exact equivalent of calls._may_write(ins).
pub fn may_write(ins: &Insn) -> Option<u8> {
    use Mnemonic::*;
    if ins.is_call() {
        return Some(31);
    }
    if ins.is_branch() || ins.is_jump() {
        return None;
    }
    if matches!(
        ins.mnem,
        Sb | Sh | Sw | Sd | Sq | Swl | Swr | Sdl | Sdr | Swc1 | Sqc2
            | Mtc0 | Mtc1 | Ctc1 | Qmtc2 | Ctc2
            | Mthi | Mtlo | Mthi1 | Mtlo1 | Mtsa | Mtsab | Mtsah
            | Pmthi | Pmtlo | PmthlLw | Jr | Cache | Pref | Sync
    ) {
        return None;
    }
    let (ops, len) = gpr_operands(ins);
    if len > 0 { Some(ops[0]) } else { None }
}

/// Exact equivalent of symexec.vu_written(ins) — pushes register keys into `out`.
pub fn vu_written(ins: &Insn, out: &mut Vec<u16>) {
    const VF_BASE: u16 = 256;
    const VC_BASE: u16 = 384;
    const VACC_BASE: u16 = 416;
    let op = ins.raw >> 26;
    if op == 0x36 {
        if ins.rt != 0 {
            for lane in 0..4u16 {
                out.push(VF_BASE + 4 * (ins.rt as u16) + lane);
            }
        }
        return;
    }
    if op != 0x12 {
        return;
    }
    let word = ins.raw;
    let fd = ((word >> 6) & 0x1F) as u16;
    let ft = ((word >> 16) & 0x1F) as u16;
    let index = ((word >> 11) & 0x1F) as u16;
    let dest = (word >> 21) & 0xF;
    let lane_mask = |lane: u16| (dest & [8, 4, 2, 1][lane as usize]) != 0;
    match ins.mnem {
        Mnemonic::Qmtc2 => {
            if index != 0 {
                for lane in 0..4u16 { out.push(VF_BASE + 4 * index + lane); }
            }
            return;
        }
        Mnemonic::Ctc2 => {
            out.push(VC_BASE + index);
            return;
        }
        Mnemonic::Qmfc2 | Mnemonic::Cfc2 => return,
        Mnemonic::Cop2Special => {}
        _ => return,
    }
    let base = cop2_base_name(word);
    if base == "vopmula" {
        for lane in 0..3u16 {
            if lane_mask(lane) { out.push(VACC_BASE + lane); }
        }
        return;
    }
    if base == "vopmsub" {
        if fd != 0 {
            for lane in 0..3u16 {
                if lane_mask(lane) { out.push(VF_BASE + 4 * fd + lane); }
            }
        }
        return;
    }
    if let Some((_op, to_acc, _operand)) = vu0::split_fmac(base) {
        if to_acc {
            for lane in 0..4u16 {
                if lane_mask(lane) { out.push(VACC_BASE + lane); }
            }
        } else if fd != 0 {
            for lane in 0..4u16 {
                if lane_mask(lane) { out.push(VF_BASE + 4 * fd + lane); }
            }
        }
        return;
    }
    if matches!(base, "vmove" | "vmr32" | "vabs")
        || base.starts_with("vitof")
        || base.starts_with("vftoi")
    {
        if ft != 0 {
            for lane in 0..4u16 {
                if lane_mask(lane) { out.push(VF_BASE + 4 * ft + lane); }
            }
        }
        return;
    }
    if matches!(base, "vdiv" | "vsqrt" | "vrsqrt") {
        out.push(VC_BASE + vu0::REG_Q as u16);
    }
}

/// Read little-endian u32 word from `image` at `addr`, given `base`.
#[inline]
pub fn read_word(image: &[u8], base: u32, addr: u32) -> Option<u32> {
    if addr < base || (addr - base) & 3 != 0 {
        return None;
    }
    let off = (addr - base) as usize;
    if off + 4 > image.len() {
        return None;
    }
    Some(u32::from_le_bytes([image[off], image[off + 1], image[off + 2], image[off + 3]]))
}
