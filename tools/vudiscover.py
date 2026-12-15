#!/usr/bin/env python3
"""Statically discover VU0/VU1 microprograms embedded in a PS2 ELF executable.

Scans the player's extracted ELF (e.g. games/ac2/extracted/SLUS_200.14) for:
  1. Named `.vutext` sections (if present).
  2. VIF `MPG` packets (`0x4Axxxxxx`) embedded in allocated PROGBITS sections
     (`.rodata`, `.data`, `.text`), stitching multi-chunk uploads (> 256 pairs)
     and harvesting adjacent `MSCAL`/`MSCALF` entry points plus post-E-bit
     continuation entries.

Writes a manifest in the exact format of `--vu-record` (`vu_programs.txt`),
into the game's gitignored build directory (`build/vu_discovered.txt`), so
`vurecomp.py` can AOT-compile them on fresh local builds without committing
any game-derived data.

    python engine/tools/vudiscover.py --game games/ac2 --out games/ac2/build/vu_discovered.txt
    python engine/tools/vudiscover.py --elf path/to/SLUS_200.14 --out vu_discovered.txt
"""

from __future__ import annotations

import argparse
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

from ps2decomp import game as game_config  # noqa: E402
from ps2decomp.elf import ElfFile, SHT_NOBITS  # noqa: E402
from ps2decomp.vu import (  # noqa: E402
    FLAG_E,
    FLAG_I,
    FLAG_M,
    LOWER_NOP,
    UPPER_NOP_BASE,
    decode_bundle,
)

# VU1-only lower mnemonics (VU0 has no XGKICK, XTOP, XITOP, or EFU).
_VU1_ONLY_LOWER = frozenset({
    "xgkick", "xtop", "xitop", "mfp",
    "esadd", "ersadd", "eleng", "erleng", "eatanxy", "eatanxz", "esum",
    "esqrt", "ersqrt", "ercpr", "waitp", "esin", "eatan", "eexp",
})


def _imm11(word: int) -> int:
    value = word & 0x7FF
    return value - 0x800 if value & 0x400 else value


def _is_branch(lower: int, upper: int):
    if upper & FLAG_I:
        return False, False, False
    op = lower >> 25
    conditional = op in (0x28, 0x29, 0x2C, 0x2D, 0x2E, 0x2F)
    known = op in (0x20, 0x21) or conditional
    return (known or op in (0x24, 0x25)), conditional, known


def _is_nop_pair(lower: int, upper: int) -> bool:
    if lower == 0 and upper == 0:
        return True
    if lower == LOWER_NOP and (upper & 0x07FFFFFF) == UPPER_NOP_BASE:
        return True
    return False


def reachable_pairs(image: dict, entry: int, mask: int) -> dict | None:
    """Pairs reachable from `entry` in `image` ({pc: (lower, upper)}), matching
    vu.cpp's Reachable. Returns None if execution walks outside `image`."""
    if entry not in image:
        return None
    seen = {}          # pc -> 1 (followed) | 2 (included only)
    work = [(entry, True)]
    while work:
        pc, follow = work.pop()
        mark = seen.get(pc, 0)
        if (mark & 1) or (not follow and mark):
            continue
        if pc not in image:
            return None
        seen[pc] = mark | (1 if follow else 2)
        if not follow:
            continue
        lower, upper = image[pc]
        nxt = (pc + 8) & mask
        is_br, conditional, known = _is_branch(lower, upper)
        if upper & FLAG_E:
            work.append((nxt, False))
        elif is_br:
            work.append((nxt, False))
            if known:
                work.append(((pc + 8 + _imm11(lower) * 8) & mask, True))
            if conditional:
                work.append(((pc + 16) & mask, True))
        else:
            work.append((nxt, True))
    return {pc: image[pc] for pc in sorted(seen)}


def _validate_pairs(pairs: list[tuple[int, int]]) -> tuple[bool, bool, bool, bool]:
    """Validate a candidate sequence of VU (lower, upper) pairs.
    Returns (valid, has_end, has_vu1_only, has_m_bit)."""
    n = len(pairs)
    if n < 2:
        return False, False, False, False
    zero_pairs = 0
    known_both = 0
    nop_markers = 0
    real_bundles = 0
    has_end = False
    has_vu1_only = False
    has_m_bit = False
    for idx, (lower, upper) in enumerate(pairs):
        if lower == 0 and upper == 0:
            zero_pairs += 1
            continue
        real_bundles += 1
        b = decode_bundle(lower, upper, idx * 8)
        if b.upper.known and b.lower.known:
            known_both += 1
        if lower == LOWER_NOP or (upper & 0x07FFFFFF) == UPPER_NOP_BASE:
            nop_markers += 1
        if upper & FLAG_E:
            has_end = True
        if upper & FLAG_M:
            has_m_bit = True
        if b.lower.mnemonic in _VU1_ONLY_LOWER:
            has_vu1_only = True
    if real_bundles < 2:
        return False, False, False, False
    if zero_pairs * 4 > n:
        return False, False, False, False
    if known_both * 20 < real_bundles * 19:     # >= 95% valid upper & lower
        return False, False, False, False
    # Require strong VU microcode evidence: at least one VU NOP half or E bit.
    if not has_end and nop_markers < 2:
        return False, False, False, False
    return True, has_end, has_vu1_only, has_m_bit


def _vif_cmd_extra_words(word: int) -> int | None:
    """Data words following a non-MPG, non-UNPACK VIF command, or None if invalid/data."""
    cmd = (word >> 24) & 0x7F
    if cmd in (0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
               0x10, 0x11, 0x13, 0x14, 0x15, 0x17):
        return 0
    if cmd == 0x20:
        return 1    # STMASK
    if cmd in (0x30, 0x31):
        return 4    # STROW, STCOL
    return None


def _discover_mpg_in_blob(data: bytes) -> list[tuple[dict, set[int], bool, bool]]:
    """Scan `data` for VIF MPG microprogram uploads.
    Returns list of (image {pc: (lower, upper)}, explicit_entries, has_vu1_only, has_m_bit)."""
    nwords = len(data) // 4
    if nwords < 5:
        return []
    words = struct.unpack_from("<%dI" % nwords, data, 0)
    results = []
    i = 0
    while i < nwords:
        w = words[i]
        # VIF MPG: bits 30..24 == 0x4A, bit 31 (irq) usually 0.
        if (w >> 24) & 0x7F != 0x4A:
            i += 1
            continue
        num = (w >> 16) & 0xFF
        count = num if num else 256
        addr = (w & 0xFFFF) * 8
        if addr + count * 8 > 0x4000 or i + 1 + count * 2 > nwords:
            i += 1
            continue
        chunk = [(words[i + 1 + 2 * k], words[i + 2 + 2 * k]) for k in range(count)]
        ok, has_end, vu1_only, has_m = _validate_pairs(chunk)
        if not ok:
            i += 1
            continue

        # Stitch consecutive MPGs in the same VIF packet/stream (e.g. > 256 pairs).
        image = {addr + 8 * k: pair for k, pair in enumerate(chunk)}
        entries = set()
        any_end = has_end
        any_vu1 = vu1_only or (addr + count * 8 > 0x1000)
        any_m = has_m
        cursor = i + 1 + count * 2

        while cursor < nwords:
            cw = words[cursor]
            ccmd = (cw >> 24) & 0x7F
            if ccmd == 0x4A:
                cnum = (cw >> 16) & 0xFF
                ccount = cnum if cnum else 256
                caddr = (cw & 0xFFFF) * 8
                if (caddr + ccount * 8 <= 0x4000 and cursor + 1 + ccount * 2 <= nwords
                        and not any((caddr + 8 * k) in image for k in range(ccount))):
                    cchunk = [(words[cursor + 1 + 2 * k], words[cursor + 2 + 2 * k]) for k in range(ccount)]
                    cok, cend, cvu1, cm = _validate_pairs(cchunk)
                    if cok:
                        for k, pair in enumerate(cchunk):
                            image[caddr + 8 * k] = pair
                        any_end = any_end or cend
                        any_vu1 = any_vu1 or cvu1 or (caddr + ccount * 8 > 0x1000)
                        any_m = any_m or cm
                        cursor += 1 + ccount * 2
                        continue
                break
            if ccmd in (0x14, 0x15):        # MSCAL / MSCALF
                target = (cw & 0xFFFF) * 8
                if target in image:
                    entries.add(target)
                cursor += 1
                continue
            extra = _vif_cmd_extra_words(cw)
            if extra is not None and cursor + 1 + extra <= nwords:
                cursor += 1 + extra
                continue
            break

        if any_end:
            results.append((image, entries, any_vu1, any_m))
            i = cursor
        else:
            i += 1
    return results


def _harvest_entries(image: dict, explicit: set[int], mask: int) -> list[int]:
    """Candidate program entry PCs inside a loaded VU microcode image."""
    entries = set(explicit)
    if image:
        first = min(image)
        if image[first] != (0, 0):
            entries.add(first)
    pcs = sorted(image)
    for pc in pcs:
        _lower, upper = image[pc]
        if upper & FLAG_E:
            # Delay slot is pc + 8; next subprogram (or MSCNT) starts at pc + 16 (past NOP padding).
            nxt = (pc + 16) & mask
            while nxt in image and _is_nop_pair(*image[nxt]):
                nxt = (nxt + 8) & mask
            if nxt in image:
                entries.add(nxt)
    return sorted(entries)


def _format_manifest_line(unit: int, entry: int, pairs: dict) -> str:
    runs = []
    for pc in sorted(pairs):
        lower, upper = pairs[pc]
        if runs and runs[-1][0] + 4 * len(runs[-1][1]) == pc:
            runs[-1][1].extend((lower, upper))
        else:
            runs.append((pc, [lower, upper]))
    body = ";".join("%X:%s" % (base, ",".join("%X" % w for w in ws)) for base, ws in runs)
    return "vu%d %X %s" % (unit, entry, body)


def discover_elf(elf_path: str) -> list[str]:
    """Discover VU0/VU1 microprograms in `elf_path`; returns sorted manifest lines."""
    elf = ElfFile.load(elf_path)
    lines = set()

    # 1. Explicit `.vutext` section, if present.
    vutext = elf.section(".vutext")
    if vutext is not None and vutext.size >= 16:
        blob = elf.section_data(vutext)
        count = min(len(blob) // 8, 0x4000 // 8)
        pairs_list = [struct.unpack_from("<II", blob, 8 * k) for k in range(count)]
        ok, has_end, vu1_only, has_m = _validate_pairs(pairs_list)
        if ok and has_end:
            image = {8 * k: pair for k, pair in enumerate(pairs_list)}
            units = [1] if (vu1_only or count * 8 > 0x1000) else ([0] if has_m else [1, 0])
            for unit in units:
                mask = 0x3FFF if unit == 1 else 0xFFF
                for entry in _harvest_entries(image, set(), mask):
                    reach = reachable_pairs(image, entry, mask)
                    if reach and any(u & FLAG_E for _, u in reach.values()):
                        lines.add(_format_manifest_line(unit, entry, reach))

    # 2. VIF MPG packets in allocated PROGBITS sections.
    for section in elf.sections:
        if not section.is_alloc or section.type == SHT_NOBITS or section.size < 20:
            continue
        if section.name == ".vutext":
            continue
        blob = elf.section_data(section)
        for image, explicit, vu1_only, has_m in _discover_mpg_in_blob(blob):
            max_pc = max(image)
            if vu1_only or max_pc >= 0x1000:
                units = [1]
            elif has_m:
                units = [0]
            else:
                units = [1, 0]
            for unit in units:
                mask = 0x3FFF if unit == 1 else 0xFFF
                for entry in _harvest_entries(image, explicit, mask):
                    reach = reachable_pairs(image, entry, mask)
                    if reach and any(u & FLAG_E for _, u in reach.values()):
                        lines.add(_format_manifest_line(unit, entry, reach))

    return sorted(lines)


def write_if_changed(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    old = open(path, encoding="utf-8").read() if os.path.exists(path) else None
    if text != old:
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    game_config.add_argument(parser)
    parser.add_argument("--elf", help="PS2 ELF path (default: the game's extracted executable)")
    parser.add_argument("--out", help="manifest path to write (default: <game>/<build>/vu_discovered.txt)")
    args = parser.parse_args(argv)

    if args.elf:
        elf_path = args.elf
        out_path = args.out
    else:
        game = game_config.from_args(args)
        elf_path = game.elf_path
        out_path = args.out or game.path(os.path.join(game.build, "vu_discovered.txt"))

    if not os.path.exists(elf_path):
        if out_path:
            write_if_changed(out_path, "")
        print("vudiscover: %s not found; 0 programs" % elf_path)
        return 0

    lines = discover_elf(elf_path)
    text = ("\n".join(lines) + "\n") if lines else ""
    if out_path:
        write_if_changed(out_path, text)
    print("vudiscover: %d entry points from %s" % (len(lines), os.path.basename(elf_path)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
