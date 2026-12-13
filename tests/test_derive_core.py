"""The native derivation pipeline (derive_core) against Python's derive.py.

Skipped when derive_core is not built (tools/build_native.py).
"""

import os
import random
import struct
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

import derive  # noqa: E402
from ps2decomp import cppcheck, layout, structs, testmem, typed  # noqa: E402
from ps2decomp.emu import Machine  # noqa: E402

try:
    from ps2decomp import derive_core
except ImportError:
    derive_core = None

BASE = 0x00100000
JR_RA = 0x03E00008


def itype(op, rs, rt, imm):
    return (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)


def rtype(funct, rs, rt, rd, sa=0):
    return (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct


def jtype(op, target):
    return (op << 26) | ((target >> 2) & 0x03FFFFFF)


def cop1_s(funct, fs, ft, fd):
    return (0x11 << 26) | (0x10 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | funct


def cop2_special1(funct, dest, ft, fs, fd):
    return (0x12 << 26) | (1 << 25) | ((dest & 0xF) << 21) | (ft << 16) | (fs << 11) | (fd << 6) | funct


def _build_synthetic_program():
    """Assemble a small suite of synthetic PS2 functions and matching database."""
    words = []
    funcs = []

    def add_func(instrs, callers=()):
        addr = BASE + 4 * len(words)
        words.extend(instrs)
        end = BASE + 4 * len(words)
        funcs.append({
            "addr": addr,
            "end": end,
            "size": end - addr,
            "has_return": True,
            "callers": list(callers),
        })
        return addr

    # 1. Leaf struct accessor: return *(s32*)(a0 + 4) + a1
    f_leaf = add_func([
        itype(0x23, 4, 2, 4),        # lw $v0, 4($a0)
        JR_RA,
        rtype(0x21, 2, 5, 2),        # addu $v0, $v0, $a1
    ], callers=[0x00100100, 0x00100200])

    # 2. Branching max(a0, a1)
    add_func([
        rtype(0x2A, 4, 5, 8),        # slt $t0, $a0, $a1
        itype(0x04, 8, 0, 2),        # beq $t0, $zero, +2 (to addu $v0, $a0, $zero)
        0,                           # nop
        JR_RA,
        rtype(0x21, 5, 0, 2),        # addu $v0, $a1, $zero
        JR_RA,
        rtype(0x21, 4, 0, 2),        # addu $v0, $a0, $zero
    ], callers=[0x00100300])

    # 3. Struct write + read: *(s32*)(a0 + 8) = a1; return *(s32*)(a0 + 4)
    add_func([
        itype(0x2B, 4, 5, 8),        # sw $a1, 8($a0)
        JR_RA,
        itype(0x23, 4, 2, 4),        # lw $v0, 4($a0)
    ])

    # 4. Caller inlining f_leaf with stack frame spill/restore
    add_func([
        itype(0x09, 29, 29, -0x10),  # addiu $sp, $sp, -0x10
        itype(0x3F, 29, 31, 0),      # sd $ra, 0($sp)
        jtype(0x03, f_leaf),         # jal f_leaf
        itype(0x09, 5, 5, 1),        # addiu $a1, $a1, 1
        itype(0x37, 29, 31, 0),      # ld $ra, 0($sp)
        JR_RA,
        itype(0x09, 29, 29, 0x10),   # addiu $sp, $sp, 0x10
    ])

    # 5. Counted loop summing (a1 & 7) words starting at a0
    add_func([
        itype(0x0C, 5, 5, 7),        # andi $a1, $a1, 7
        rtype(0x21, 0, 0, 2),        # addu $v0, $zero, $zero
        itype(0x04, 5, 0, 5),        # beq $a1, $zero, done
        0,                           # nop
        # loop:
        itype(0x23, 4, 8, 0),        # lw $t0, 0($a0)
        itype(0x09, 5, 5, -1),       # addiu $a1, $a1, -1
        itype(0x09, 4, 4, 4),        # addiu $a0, $a0, 4
        itype(0x05, 5, 0, -4),       # bne $a1, $zero, loop
        rtype(0x21, 2, 8, 2),        # addu $v0, $v0, $t0
        # done:
        JR_RA,
        0,
    ])

    # 6. Float return: return f12 + f13
    add_func([
        cop1_s(0x00, 12, 13, 0),     # add.s $f0, $f12, $f13
        JR_RA,
        0,
    ])

    # 7. VU0 vector add: *(vf*)(a0) = *(vf*)(a1) + *(vf*)(a2)
    add_func([
        itype(0x36, 5, 1, 0),        # lqc2 $vf1, 0($a1)
        itype(0x36, 6, 2, 0),        # lqc2 $vf2, 0($a2)
        cop2_special1(0x28, 0xF, 2, 1, 3),  # vadd.xyzw $vf3, $vf1, $vf2
        JR_RA,
        itype(0x3E, 4, 3, 0),        # sqc2 $vf3, 0($a0)
    ])

    image = bytearray(0x4000)
    image[: 4 * len(words)] = struct.pack("<%dI" % len(words), *words)
    db = {
        "meta": {"source": "synthetic.elf"},
        "functions": funcs,
        "external_functions": [],
        "xrefs": [],
    }
    return db, bytes(image)


@unittest.skipUnless(derive_core is not None, "derive_core is not built")
class TestDeriveCoreRngAndProfiles(unittest.TestCase):
    def test_pyrandom_u64_matches_python(self):
        for seed in (0, 1, 0xB3, 0x00100000, 0x12345678, (1 << 32) + 7):
            py_rng = random.Random(seed)
            expected = [py_rng.getrandbits(32) for _ in range(32)]
            actual = derive_core.test_pyrandom_u64(seed, 32)
            self.assertEqual(actual, expected, f"mismatch for u64 seed {seed:#x}")

    def test_pyrandom_str_matches_python(self):
        for seed in ("", "mixed:0", "pointers:123456", "float_neg:42"):
            py_rng = random.Random(seed)
            expected = [py_rng.getrandbits(32) for _ in range(32)]
            actual = derive_core.test_pyrandom_str(seed, 32)
            self.assertEqual(actual, expected, f"mismatch for str seed {seed!r}")

    def test_profiles_match_python_byte_for_byte(self):
        for kind in testmem.PROFILES:
            for seed in (0x00100000, 0x00123456):
                expected = testmem.build(kind, seed)
                actual = bytes(derive_core.test_build_profile(kind, seed, layout.CURRENT))
                self.assertEqual(actual, expected, f"profile {kind} seed {seed:#x}")

    def test_page_contents_match_python_byte_for_byte(self):
        for page in (0x02000000, 0x03456000, 0x10009000):
            expected = testmem.page_contents(page)
            actual = bytes(derive_core.test_page_contents(page, layout.CURRENT))
            self.assertEqual(actual, expected, f"page {page:#x}")


@unittest.skipUnless(derive_core is not None, "derive_core is not built")
class TestDeriveCorePipeline(unittest.TestCase):
    def test_parity_with_python_and_compiled_check(self):
        db, image = _build_synthetic_program()
        total_mem = max(
            len(image),
            layout.CURRENT.stack_top + layout.CURRENT.stack_size - BASE,
        )

        # Python reference run
        py_machine = Machine(BASE, image, total_mem)
        py_verified, py_rejected = derive.collect(db, image, BASE, py_machine, verbose=False)
        py_addrs = [f["addr"] for f, _d, _t, _s in py_verified]
        self.assertEqual(len(py_addrs), len(db["functions"]))
        self.assertEqual(py_rejected["mismatch"], 0)

        # Rust serial (jobs=1) and parallel (jobs=4) runs
        for jobs in (1, 4):
            session = derive_core.DeriveSession.run(
                db, image, BASE, total_mem, layout.CURRENT, False, jobs, verbose=False
            )
            stats = session.stats()
            self.assertEqual(stats["verified"], len(py_addrs))
            self.assertEqual(stats["mismatch"], 0)
            self.assertEqual(stats["unsupported"], 0)
            self.assertEqual(stats["untestable"], 0)
            rust_addrs = [addr for addr, _t, _s in session.verified_rows()]
            self.assertEqual(rust_addrs, py_addrs)

        # Emit both Python and Rust into temp dirs and compare outputs
        with tempfile.TemporaryDirectory() as tmp:
            py_dir = os.path.join(tmp, "py")
            rust_dir = os.path.join(tmp, "rust")
            work_dir = os.path.join(tmp, "cppcheck")

            py_graph = structs.recover(db, image, BASE)
            typed.add_derived_evidence(py_graph, py_verified)
            py_cat = structs.Catalog(py_graph)
            derive.emit(py_verified, py_dir, db["meta"]["source"], py_cat)

            session = derive_core.DeriveSession.run(
                db, image, BASE, total_mem, layout.CURRENT, False, 2, verbose=False
            )
            n_types, _ev, _el = session.build_catalog()
            self.assertEqual(n_types, len(py_cat.roots))
            emitted_count = session.emit(rust_dir, untyped=False, verbose=False)
            self.assertEqual(emitted_count, len(py_addrs))

            with open(os.path.join(py_dir, "accessors.cpp"), encoding="utf-8") as fh:
                py_cpp = fh.read()
            with open(os.path.join(rust_dir, "accessors.cpp"), encoding="utf-8") as fh:
                rust_cpp = fh.read()
            self.assertEqual(rust_cpp, py_cpp)

            with open(os.path.join(py_dir, "types.h"), encoding="utf-8") as fh:
                py_h = fh.read()
            with open(os.path.join(rust_dir, "types.h"), encoding="utf-8") as fh:
                rust_h = fh.read()
            self.assertEqual(rust_h, py_h)

            # Native compiled C++ verification via ffi_check.rs
            try:
                cppcheck.require_compiler()
            except cppcheck.CompilerUnavailable:
                return
            dll, _ = cppcheck.build(
                os.path.join(rust_dir, "accessors.cpp"),
                cppcheck.RUNTIME_SOURCES,
                os.path.join(cppcheck.RUNTIME, "include"),
                work_dir,
            )
            kept, disagreed, untestable = session.run_compiled_check(dll)
            self.assertEqual(disagreed, [])
            self.assertEqual(untestable, [])
            self.assertEqual(kept, py_addrs)


if __name__ == "__main__":
    unittest.main()
