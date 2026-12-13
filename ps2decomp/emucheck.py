"""Checks that the interpreter's native run loop (ee_core) behaves as emu.py does.

The Python interpreter is the reference every verdict rests on, so the native
loop is only used because these checks find no difference. Two machines are
prepared identically, one running the Python loop and the other ee_core, and
after every case they must agree on:

- the outcome: the value returned, or the exception's type and message;
- the whole register state: GPRs (both halves), HI/LO and HI1/LO1, FPRs, the
  FPU condition and accumulator, VU0's VF/VI/ACC, SA, pc, the instruction and
  stub counts;
- memory: the journal (every offset written and the bytes it held), the bytes
  now at each offset written, the pages mapped, the zero-read watch; and the
  whole of memory, hashed, every SAMPLE cases and at the end.

Three kinds of case: single instructions (and branch + delay-slot pairs) drawn
from every mnemonic the decoder produces, an equal share per operation, over
random state biased to edge values; every float operation on every pair of
edge values; and, with a game, every test case of its functions through
Machine.call. tools/emucheck.py runs them on a game, tests/test_emucheck.py on
synthetic code.
"""

from __future__ import annotations

import hashlib
import random
import struct

from . import emu, vu0
from .r5900 import DISASM

SAMPLE = 50

SPECIAL_F = [0, 0x80000000, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000,
             0xFF800000, 0x7FC00000, 0x7F800001, 0xFFFFFFFF, 0x00000001, 0x807FFFFF,
             0x00800000, 0x4F000000, 0xCF000000, 0x4E800000, 0x4EFFFFFF, 0x3F000000,
             0x5F7FFFFF, 0x1F800000, 0x34000000]
SPECIAL_I = [0, 1, 2, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0xFFFFFFFF80000000,
             0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF, 0x100000000, 31, 32, 63]
EDGE_ACCUMULATORS = (0, 0x80000000, 0x3F800000, 0x7F7FFFFF)

# Primary opcodes of loads and stores: their offsets are made small, so most
# accesses land in the random memory around scratch rather than fault.
MEMORY_OPS = {0x1A, 0x1B, 0x1E, 0x1F, 0x36, 0x37, 0x3E, 0x3F, 0x31, 0x39} | set(range(0x20, 0x2F))


def available() -> bool:
    return emu._ee_core is not None


def state(m):
    return (list(m.regs), list(m.regs_hi), m.hi, m.lo, m.hi1, m.lo1, list(m.fpr),
            bool(m.fp_cond), m.fp_acc, [list(v) for v in m.vf], list(m.vc), list(m.vacc),
            m.sa, m.pc, m.instructions_executed, m.stubbed_calls)


def memory_view(m):
    mem = m.memory
    journal = list(mem._journal) if mem._journal is not None else None
    written = {off: bytes(mem.bytes[off:off + len(prev)]) for off, prev in journal or ()}
    return (journal, written, getattr(mem, "_journal_bytes", None), mem.last_zero_read,
            dict(mem.pages), list(mem.page_order), len(mem.bytes))


def outcome(fn):
    try:
        return ("ok", fn())
    except Exception as exc:          # the exception is the outcome being compared
        return (type(exc).__name__, str(exc))


def digest(m) -> str:
    return hashlib.sha256(m.memory.bytes).hexdigest()


FIELDS = ("regs", "regs_hi", "hi", "lo", "hi1", "lo1", "fpr", "fp_cond", "fp_acc", "vf", "vc",
          "vacc", "sa", "pc", "instructions_executed", "stubbed_calls")
MEMORY_FIELDS = ("journal", "bytes written", "journal_bytes", "last_zero_read", "pages",
                 "page_order", "buffer length")


def compare(label, a, b) -> None:
    """Raise with the first difference between two (outcome, state, memory) triples."""
    if a[0] != b[0]:
        raise AssertionError("%s: outcome: python %r, rust %r" % (label, a[0], b[0]))
    for name, x, y in zip(FIELDS, a[1], b[1]):
        if x != y:
            raise AssertionError("%s: %s differs:\n  python %r\n  rust   %r" % (label, name, x, y))
    for name, x, y in zip(MEMORY_FIELDS, a[2], b[2]):
        if x != y:
            if isinstance(x, list) and isinstance(y, list):
                for i, (p, q) in enumerate(zip(x, y)):
                    if p != q:
                        raise AssertionError("%s: %s[%d]: python %r, rust %r" % (label, name, i, p, q))
            if isinstance(x, (list, dict)) and isinstance(y, (list, dict)):
                raise AssertionError("%s: %s differs (python %d, rust %d entries)"
                                     % (label, name, len(x), len(y)))
            raise AssertionError("%s: %s differs: python %r, rust %r" % (label, name, x, y))


def _step(m):
    """One step, by the machine's own loop."""
    if m.use_rust:
        return emu._ee_core.run(m, emu, 2, 0, 0, 0)
    return m.step()


# -- random instructions ------------------------------------------------------

def rand_int(rng, scratch):
    pick = rng.random()
    if pick < 0.3:
        return rng.choice(SPECIAL_I)
    if pick < 0.55:
        return (scratch + rng.randrange(0, 0x8000)) & ~rng.choice((0, 0, 1, 3, 7, 15))
    if pick < 0.7:
        return rng.randrange(-64, 64) & emu.MASK64
    if pick < 0.85:
        return emu._sign32(rng.getrandbits(32)) & emu.MASK64
    return rng.getrandbits(64)


def rand_float(rng):
    pick = rng.random()
    if pick < 0.12:
        return rng.choice((0, 0x80000000))      # the two zeros: ties in max/min, signs
    if pick < 0.4:
        return rng.choice(SPECIAL_F)
    if pick < 0.8:
        return struct.unpack("<I", struct.pack("<f", rng.uniform(-1e4, 1e4)))[0]
    return rng.getrandbits(32)


_OPCODES = ([0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F,
             0x11, 0x11, 0x11, 0x11, 0x14, 0x15, 0x16, 0x17, 0x19, 0x1A, 0x1B, 0x1C,
             0x1E, 0x1F, 0x20, 0x21, 0x23, 0x24, 0x25, 0x27, 0x28, 0x29, 0x2A, 0x2B,
             0x2C, 0x2D, 0x2E, 0x31, 0x37, 0x39, 0x3F, 0x12, 0x12, 0x12, 0x12, 0x12, 0x36, 0x3E]
            + list(range(64)))


def rand_word(rng) -> int:
    """A random instruction word, weighted toward the opcodes real code uses."""
    op = rng.choice(_OPCODES)
    word = (rng.getrandbits(32) & 0x03FFFFFF) | (op << 26)
    if op == 0x11 and rng.random() < 0.7:          # COP1: mostly the S format and moves
        fmt = rng.choice([0x10, 0x10, 0x10, 0x00, 0x04, 0x02, 0x06, 0x14, 0x08])
        word = (word & ~(0x1F << 21)) | (fmt << 21)
    return word


_BUCKETS = {}


def buckets(at: int, samples: int = 1_500_000):
    """Instruction words grouped by operation (a VU mnemonic's lane masks are one
    group), so each operation gets the same share of cases: (native, others)."""
    key = (at, samples)
    if key not in _BUCKETS:
        rng = random.Random(12345)
        found = {}
        for _ in range(samples):
            word = rand_word(rng)
            words = found.setdefault(DISASM.decode(word, at).mnemonic, [])
            if len(words) < 400:
                words.append(word)
        native, others = {}, {}
        for name, words in sorted(found.items()):
            base = name.split(".")[0]
            supported = words[0] >> 26 == 0x12 and base in vu0.SUPPORTED
            group = native if emu._ee_core.is_native(name, words[0], supported) else others
            group.setdefault(base, []).extend(words)
        _BUCKETS[key] = list(native.values()), list(others.values())
    return _BUCKETS[key]


def _pick_word(rng, groups):
    native, others = groups
    word = rng.choice(rng.choice(native if rng.random() < 0.85 else others))
    if word >> 26 in MEMORY_OPS and rng.random() < 0.7:
        word = (word & ~0xFFFF) | (rng.randrange(-64, 64) & 0xFFFF)
    return word


def check_instructions(py, rs, at: int, scratch: int, count: int, seed: int,
                       samples: int = 1_500_000, progress=None) -> int:
    """`count` random instructions at `at` (in the code), each from random state;
    returns the number of distinct mnemonics run. Raises at the first difference."""
    rng = random.Random(seed)
    groups = buckets(at, samples)
    for m in (py, rs):
        m.memory.write(scratch - 0x10000, random.Random(1).randbytes(0x28000))
    mnemonics = set()
    for n in range(count):
        word = _pick_word(rng, groups)
        slot = _pick_word(rng, groups) if rng.random() < 0.7 else rng.choice([0, 0x24420001])
        regs = [rand_int(rng, scratch) for _ in range(32)]
        regs[0] = 0
        regs_hi = [rand_int(rng, scratch) for _ in range(32)]
        fpr = [rand_float(rng) for _ in range(32)]
        vf = [[rand_float(rng) for _ in range(4)] for _ in range(32)]
        vf[0] = [0, 0, 0, vu0.ONE]
        vc = [rand_int(rng, scratch) & rng.choice((0xFFFF, 0xFFFFFFFF)) for _ in range(32)]
        vacc = [rand_float(rng) for _ in range(4)]
        hilo = [rand_int(rng, scratch) for _ in range(4)]
        fp_cond, fp_acc = rng.random() < 0.5, rand_float(rng)
        watch = rng.random() < 0.5
        results = []
        for m in (py, rs):
            m.memory.end_journal()
            m.memory.write(at, struct.pack("<II", word, slot))
            m.regs[:], m.regs_hi[:], m.fpr[:] = regs, regs_hi, fpr
            m.hi, m.lo, m.hi1, m.lo1 = hilo
            m.fp_cond, m.fp_acc = fp_cond, fp_acc
            m.vf = [list(row) for row in vf]
            m.vc, m.vacc = list(vc), list(vacc)
            m.pc = at
            m.instructions_executed = 0
            m.memory.watch_zero = watch
            m.memory.last_zero_read = None
            m.memory.begin_journal()
            results.append((outcome(lambda: _step(m)), state(m), memory_view(m)))
        ins = DISASM.decode(word, at)
        mnemonics.add(ins.mnemonic)
        compare("instruction #%d: %08x (%s), slot %08x" % (n, word, ins, slot), *results)
        for m in (py, rs):
            m.memory.rollback()
            m.memory.end_journal()
            m.memory.watch_zero = False
        if progress and n and n % 20000 == 0:
            progress("  %d instructions" % n)
    if digest(py) != digest(rs):
        raise AssertionError("instructions: the whole of memory differs at the end")
    return len(mnemonics)


def check_float_edges(py, rs, at: int, values=SPECIAL_F, accumulators=EDGE_ACCUMULATORS,
                      samples: int = 1_500_000) -> int:
    """Every native COP1 and COP2 operation on every pair of `values` (FPRs, VF
    lanes, Q and I) with every accumulator; returns the number of cases."""
    count = 0
    for words in buckets(at, samples)[0]:
        word = words[0]
        if word >> 26 not in (0x11, 0x12):
            continue
        ins = DISASM.decode(word, at)
        if ins.has_delay_slot:
            continue
        fs, ft = (word >> 11) & 0x1F, (word >> 16) & 0x1F
        for a in values:
            for b in values:
                for acc in accumulators:
                    results = []
                    for m in (py, rs):
                        m.memory.end_journal()
                        m.memory.write(at, struct.pack("<II", word, 0))
                        m.regs[:] = [0] * 32
                        m.fpr[:] = [0x40000000 + i for i in range(32)]
                        m.fpr[fs], m.fpr[ft] = a, b
                        m.fp_acc = acc
                        m.vf = [[0x40400000 + i, 0x40800000 + i, 0x40A00000 + i, 0x40C00000 + i]
                                for i in range(32)]
                        m.vf[0] = [0, 0, 0, vu0.ONE]
                        if fs:
                            m.vf[fs] = [a, b, a ^ 0x80000000, b]
                        if ft:
                            m.vf[ft] = [b, a, b, a ^ 0x80000000]
                        m.vc = vu0.initial_vc()
                        m.vc[vu0.REG_Q], m.vc[vu0.REG_I] = b, a
                        m.vacc = [acc, acc ^ 0x80000000, a, b]
                        m.pc = at
                        m.memory.begin_journal()
                        results.append((outcome(lambda: _step(m)), state(m), memory_view(m)))
                    compare("%s a=%08x b=%08x acc=%08x" % (ins, a, b, acc), *results)
                    for m in (py, rs):
                        m.memory.rollback()
                    count += 1
    return count


# -- whole functions ------------------------------------------------------------

def check_calls(py, rs, cases, scratch_write, budget: int, timings=None) -> dict:
    """Machine.call on both for each (label, address, args, scratch contents);
    returns a count of outcomes. `scratch_write(m, contents)` sets the memory a
    case starts from, outside the journal."""
    outcomes = {}
    for number, (label, address, args, contents) in enumerate(cases, 1):
        results = []
        for m in (py, rs):
            m.memory.end_journal()
            scratch_write(m, contents)
            m.memory.begin_journal()
            if timings is not None:
                import time
                started = time.perf_counter()
            results.append((outcome(lambda: m.call(address, args, max_instructions=budget)),
                            state(m), memory_view(m)))
            if timings is not None:
                timings[m.use_rust] = timings.get(m.use_rust, 0.0) + time.perf_counter() - started
        compare(label, *results)
        kind = results[0][0][0]
        outcomes[kind] = outcomes.get(kind, 0) + 1
        for m in (py, rs):
            m.memory.rollback()
            m.memory.end_journal()
        if number % SAMPLE == 0 and digest(py) != digest(rs):
            raise AssertionError("%s: the whole of memory differs after rollback" % label)
    if digest(py) != digest(rs):
        raise AssertionError("calls: the whole of memory differs at the end")
    return outcomes
