//! Switch jump-table recovery, matching ps2decomp/analysis.py ImageAnalyzer.jump_table.

use crate::r5900::{decode, read_word, Insn, Mnemonic};

const JUMP_TABLE_WINDOW: usize = 32;
const MAX_CASES: usize = 1024;
const BRANCH_SEARCH: u32 = 256;

#[inline]
fn contains(image: &[u8], base: u32, addr: u32) -> bool {
    addr >= base && ((addr - base) as usize) < image.len()
}

#[inline]
fn word_at(image: &[u8], base: u32, addr: u32) -> u32 {
    read_word(image, base, addr).unwrap_or(0)
}

fn before(image: &[u8], base: u32, addr: u32) -> Option<u32> {
    if addr < 8 {
        return Some(addr.wrapping_sub(4));
    }
    let jump = addr - 8;
    if !contains(image, base, jump) || !decode(word_at(image, base, jump), jump).ends_block() {
        return Some(addr - 4);
    }
    let low_bound = base.max(jump.saturating_sub(4 * BRANCH_SEARCH));
    let mut at = jump.wrapping_sub(4);
    while at >= low_bound {
        let ins = decode(word_at(image, base, at), at);
        if ins.is_branch() && ins.target == addr as i64 {
            return Some(at + 4);
        }
        if at < 4 || at == low_bound {
            break;
        }
        at -= 4;
    }
    None
}

/// Exact port of ImageAnalyzer(image, base).jump_table(jr_addr, register).
pub fn jump_table(image: &[u8], base: u32, jr_addr: u32, register: u8) -> Option<Vec<u32>> {
    use Mnemonic::*;
    let mut load: Option<Insn> = None;
    let mut index: Option<(u8, u8)> = None;
    let mut low: Option<(u8, i32)> = None;
    let mut table: Option<u32> = None;
    let mut bound: Option<i32> = None;
    let mut cases: u32 = 0; // bitmask of registers 0..31
    let mut register_of_sum = register;

    let mut addr = jr_addr.checked_sub(4)?;
    for _ in 0..JUMP_TABLE_WINDOW {
        if !contains(image, base, addr) {
            break;
        }
        let ins = decode(word_at(image, base, addr), addr);
        if !ins.is_valid() || ins.is_call() {
            break;
        }
        let m = ins.mnem;
        if let Some((i0, i1)) = index {
            let rd_in_cases = (cases >> ins.rd) & 1 != 0;
            let sll_seed = m == Sll && cases == 0 && (ins.rd == i0 || ins.rd == i1);
            if rd_in_cases || sll_seed {
                if matches!(m, Sll | Sra | Dsll32 | Dsra32) {
                    cases |= 1u32 << ins.rt;
                } else if matches!(m, Addu | Daddu | Or) && (ins.rs == 0 || ins.rt == 0) {
                    let src = if ins.rs != 0 { ins.rs } else { ins.rt };
                    cases |= 1u32 << src;
                }
            }
        }
        if load.is_none() {
            if m == Lw && ins.rt == register_of_sum {
                load = Some(ins);
                register_of_sum = ins.rs;
            }
        } else if table.is_none() {
            if index.is_none() && matches!(m, Addu | Daddu) && ins.rd == register_of_sum {
                index = Some((ins.rs, ins.rt));
            } else if let Some((i0, i1)) = index {
                if low.is_none() && m == Addiu && (ins.rt == i0 || ins.rt == i1) {
                    low = Some((ins.rs, ins.imm));
                } else if m == Lui
                    && ((low.is_some() && ins.rt == low.unwrap().0)
                        || (low.is_none() && (ins.rt == i0 || ins.rt == i1)))
                {
                    let lo_imm = low.map(|l| l.1 as i64).unwrap_or(0);
                    let load_imm = load.unwrap().imm as i64;
                    let t = (((ins.imm as i64) << 16) + lo_imm + load_imm) as u32;
                    table = Some(t);
                }
            }
        } else if m == Sltiu && (cases == 0 || ((cases >> ins.rs) & 1 != 0)) {
            bound = Some(ins.imm);
            break;
        }
        match before(image, base, addr) {
            Some(prev) => addr = prev,
            None => break,
        }
    }

    let table_addr = table?;
    let bound_val = bound?;
    if bound_val <= 0 || (bound_val as usize) > MAX_CASES {
        return None;
    }
    let mut targets = Vec::with_capacity(bound_val as usize);
    for i in 0..(bound_val as u32) {
        let target = word_at(image, base, table_addr.wrapping_add(4 * i));
        if !contains(image, base, target) || (target & 3) != 0 {
            return None;
        }
        targets.push(target);
    }
    Some(targets)
}
