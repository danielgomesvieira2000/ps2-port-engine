#!/usr/bin/env python3
"""Verify hand-decompiled functions against the original and the lifted form.

    python engine/tools/decomp.py --game games/<name>             # verify, report
    python engine/tools/decomp.py --game games/<name> --only 0x00138F50
    python engine/tools/decomp.py --game games/<name> --emit      # + the port's list

A decompiled function is source a person wrote from the machine code - named,
typed, its control flow as a programmer wrote it - over guest memory
(ps2rt/decomp.h). It lives in the game's `decomp/` directory, one file per
original source file as far as that is known, each function ending in its entry
and a DECOMP line:

    void D_00138F50(lifted::Context& c) {
        decomp::Entry e(c);
        SoundBankStep(c);
    }
    DECOMP(0x00138F50, D_00138F50, "SoundBankStep", void)

It is checked twice, at the calling convention - what a caller can see:

1. Against the original machine code, in the interpreter, on the test cases the
   lifted form was verified on (liftverify's plan): its callees are the
   original code.
2. Against the plain lifted form, natively, on equivalence.CASES random
   inputs (as structured forms are, ps2decomp/equivalence.py): its callees are
   stubs whose results depend on the call's target, its place in the sequence
   and the arguments the callee reads.

What is compared is the result the DECOMP line declares (nothing for void, $v0's
low word for int, $v0 for int64, $f0 for float, $v0 and $v1 for pair), $sp, $gp,
$ra, the callee-saved registers whole and $f20-$f31, every byte written outside
the function's own frame, and the calls made in order with the arguments each
callee reads (calls.live_parameters). A register the original leaves behind by
accident - $v1 after a void function, a dead temporary in $a2 at a call that
takes one argument - is not compared: no caller can read it, and a person's
source does not reproduce it. A case the lifted form does not finish (its loop
budget, a fault) is not counted; a case where the lifted form finishes and the
decompiled one does not is a difference.

Only a function that passes both is `decompiled`; --emit writes the list the
port installs (build/port/generated/decomp_verified.cpp), so a function that
fails, or was never checked, stays lifted in the game.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import lift as lift_tool  # noqa: E402  (engine/tools/lift.py)
from ps2decomp import callfacts, calls, cppcheck, equivalence, liftcheck, liftverify, testplan  # noqa: E402
from ps2decomp import game as game_config  # noqa: E402
from ps2decomp import lift  # noqa: E402
from ps2decomp.emu import Machine  # noqa: E402

ENTRY = re.compile(r"^void D_([0-9A-F]{8})\(lifted::Context& c\) \{$", re.M)
LINE = re.compile(r'^DECOMP\(0x([0-9A-Fa-f]{8}),\s*D_([0-9A-F]{8}),\s*"([^"]*)",\s*'
                  r'(void|int|int64|float|pair)\)', re.M)
RETURNS = {"void": 0, "int": 1, "int64": 2, "float": 3, "pair": 4}
# Fewer native cases than this, after those the lifted form did not finish are
# set aside, and the native check has not said enough.
MIN_NATIVE = 200
# Native cases per function, and the time they may take. Far more than the
# structured forms get (equivalence.CASES): a person's source differs from the
# machine code in ways a rewrite does not, and the edge a branch tests is often
# reached only when several of the function's constants line up - Resident
# Evil Outbreak File #2's sound bank loader, a slot compared with 16 one past
# its end, differed first at case 19,553.
CASES = 50000
SECONDS = 5.0
LOOP_BUDGET = 4000               # loop iterations a native case may spend (harness g_budget)
LONG_BUDGET_FACTOR = 64          # the second pass's, for functions that finished too few


def read_sources(directory: str) -> list:
    """[(path, text, [(address, name, returns)])] for every decomp/*.cpp."""
    found = []
    if not os.path.isdir(directory):
        return found
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".cpp"):
            continue
        path = os.path.join(directory, name)
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        entries = set(int(a, 16) for a in ENTRY.findall(text))
        declared = []
        for address, entry, label, returns in LINE.findall(text):
            if int(address, 16) != int(entry, 16):
                raise SystemExit("%s: DECOMP(0x%s, D_%s): the address and the entry differ"
                                 % (path, address, entry))
            if int(entry, 16) not in entries:
                raise SystemExit("%s: DECOMP names D_%s, which is not defined as "
                                 "`void D_%s(lifted::Context& c) {`" % (path, entry, entry))
            declared.append((int(address, 16), label, returns))
        missing = entries - {a for a, _l, _r in declared}
        if missing:
            raise SystemExit("%s: no DECOMP line for %s" % (
                path, ", ".join("D_%08X" % a for a in sorted(missing))))
        found.append((path, text, declared))
    return found


def verification_text(text: str) -> str:
    """The file as the checks compile it: entries named as lifted functions are,
    and the registrations (the port's) left out."""
    return "#define PS2RT_DECOMP_VERIFY\n" + ENTRY.sub(
        lambda m: "void F_%s(lifted::Context& c) {" % m.group(1), text)


# ---- 1. against the original, in the interpreter ----------------------------

def view(state, returns: int):
    """What a caller can see of a register state (liftcheck's tuple), for a
    function returning `returns`."""
    regs, upper, fpr = state[0], state[1], state[6]
    result = ()
    if returns == 1:
        result = (regs[2] & 0xFFFFFFFF,)
    elif returns == 2:
        result = (regs[2],)
    elif returns == 3:
        result = (fpr[0],)
    elif returns == 4:
        result = (regs[2], regs[3])
    kept = (28, 29, 31) + liftverify.CALLEE_SAVED_REGS
    return (result, tuple(regs[i] for i in kept),
            tuple(upper[i] for i in liftverify.CALLEE_SAVED_REGS),
            tuple(fpr[i] for i in range(20, 32)))


def _against_original(func, machine, library, returns: int, cases_of) -> str:
    mark = machine.memory.page_mark()
    cases = cases_of()
    if not cases:
        return "untestable: " + testplan.failure_reason()
    tested, failure = _check(func, machine, library, returns, cases)
    if failure is None and tested < liftverify.MIN_CASES:
        more, failure = _check(func, machine, library, returns,
                               liftverify._search(func, machine, liftverify.CASES))
        tested += more
    if failure is not None:
        return failure
    if tested < liftverify.MIN_CASES:
        return "untestable: only %d cases ran" % tested
    return "verified (%d cases)" % tested


def against_original(func, machine, library, returns: int, pool=(0, 1, -1), seeds=(),
                     arity=None, words=()) -> str:
    """'verified (N cases)', or why not: liftverify's cases and its way of
    running the original, compared at the calling convention. A function the
    standard plan cannot run is tried again with its callees stood in for
    (CalleeStandIn: its own code is checked, its calls compared), then on
    inputs chosen so that its loops and allocations finish with the real
    callees (see bounded_cases); the same comparison is made each time."""
    outcome = _against_original(func, machine, library, returns,
                                lambda: liftverify._cases(func, machine))
    if not outcome.startswith("untestable"):
        return outcome
    stood = None
    if arity is not None:
        stood = with_callees_stood_in(func, machine, library, returns, pool, arity, words)
        if stood.startswith("verified"):
            return stood
    bounded = _bounded(func, machine, library, returns, pool, seeds, outcome)
    # A difference found with the callees stood in for is kept over an
    # untestable verdict: it is what the source must answer.
    if bounded.startswith("untestable") and stood is not None and not stood.startswith("untestable"):
        return stood
    return bounded


# Cases with the callees stood in for: each input the plan (or the bounded
# search) found, under this many seeds - what the callees answer, and the
# memory, differ with each. They cost little (only the function's own code
# runs), and a function that returns early on most answers - a sound that
# will not stop, a player that will not start - is still run to its end on some.
STOOD_IN_SEEDS = 12


def _reseeded(cases) -> list:
    return [(args, profile, seed + 7919 * k) for k in range(STOOD_IN_SEEDS)
            for args, profile, seed in cases]


LOADS = {"lb", "lbu", "lh", "lhu", "lw", "lwu", "ld", "lq", "lwc1", "ldl", "ldr", "lwl", "lwr"}


def global_words(func, image: bytes, base: int, code) -> list:
    """The words of fixed addresses the function reads, or reaches through an
    address it builds (lui, then addiu/ori or a load's offset), outside the
    code (`code`: the functions' sorted (start, end)): the globals a stand-in's
    case fills (CalleeStandIn.place)."""
    import bisect
    from ps2decomp.r5900 import DISASM
    start = func["addr"] - base
    data = image[start:start + size_of(func)]
    upper, found = {}, []
    for offset in range(0, len(data) - 3, 4):
        ins = DISASM.decode(int.from_bytes(data[offset:offset + 4], "little"), func["addr"] + offset)
        m, low = ins.mnemonic, ins.imm & 0xFFFF
        signed = low - 0x10000 if low & 0x8000 else low
        address = None
        if m == "lui":
            upper[ins.rt] = (low << 16) & 0xFFFFFFFF
            continue
        if m in ("addiu", "daddiu", "ori") and ins.rs in upper:
            address = (upper[ins.rs] | low) if m == "ori" else (upper[ins.rs] + signed) & 0xFFFFFFFF
            upper[ins.rt] = address
        elif m in LOADS and ins.rs in upper:
            address = (upper[ins.rs] + signed) & 0xFFFFFFFF
            upper.pop(ins.rt, None)
        if address is not None:
            address &= ~3
            k = bisect.bisect_right(code, (address, 0xFFFFFFFF)) - 1
            inside = k >= 0 and code[k][0] <= address < code[k][1]
            if not inside and address not in found:
                found.append(address)
    return found[:64]


def with_callees_stood_in(func, machine, library, returns: int, pool, arity, words=()) -> str:
    machine.stand_in = CalleeStandIn(func, arity, pool, words)
    try:
        outcome = _against_original(func, machine, library, returns,
                                    lambda: _reseeded(liftverify._cases(func, machine) or []))
        if outcome.startswith("untestable"):
            outcome = _against_original(
                func, machine, library, returns,
                lambda: _reseeded(bounded_cases(func, machine, pool, liftverify.CASES)))
    finally:
        machine.stand_in = None
    return outcome + " [callees stood in for]"


def _bounded(func, machine, library, returns: int, pool, seeds, outcome) -> str:
    seeded = _Seeded(machine, seeds)
    saved = testplan.VERIFY_BUDGET, library.budget
    testplan.VERIFY_BUDGET = library.budget = BOUNDED_BUDGET
    try:
        retry = _against_original(func, machine, library, returns,
                                  lambda: bounded_cases(func, machine, pool, liftverify.CASES))
    finally:
        testplan.VERIFY_BUDGET, library.budget = saved
        seeded.restore()
    return outcome if retry.startswith("untestable") else retry + " [bounded inputs]"


# Inputs for a function the standard plan cannot run: its arguments drawn from
# small counts, the constants in its code and pointers into scratch, each
# argument on its own, so that a length or a loop bound is small; the memory the
# game gives (decomp/interpreter.json: a heap's bounds, say, so that an
# allocation succeeds); and a longer budget, for a lookup that really is long.
# A case counts only if the original finishes on it (as liftverify's search
# does) and the decompiled form is compared on exactly that case, so the check
# is no weaker: there are only more inputs to run the original on. Fewer than
# liftverify.MIN_CASES finished cases is still untestable.
BOUNDED_ATTEMPTS = 150
BOUNDED_COUNTS = (0, 1, 2, 3, 4, 5, 8, 12, 16, 24, 32, 48, 64, 0x80, 0x100)
BOUNDED_BUDGET = 3_000_000       # instructions one case may take, callees included
BOUNDED_SEARCH = 20_000          # the first attempts' budget; those that fail grow it


class _Seeded:
    """Words written into memory for a retry, and the bytes they replaced."""

    def __init__(self, machine, seeds) -> None:
        self.memory, self.saved = machine.memory, []
        for address, words in seeds:
            old = self.memory.read(address, 4 * len(words))
            self.saved.append((address, old))
            self.memory.write(address, b"".join((w & 0xFFFFFFFF).to_bytes(4, "little")
                                                for w in words))

    def restore(self) -> None:
        for address, old in reversed(self.saved):
            self.memory.write(address, old)


def interpreter_seeds(game) -> list:
    """[(address, [words])] from decomp/interpreter.json of the game and of the
    game an overlay belongs to: {"memory": [{"address": "0x..", "words": [..],
    "why": ".."}]}."""
    seeds = []
    for g in (game.base, game):
        if g is None:
            continue
        path = g.path(os.path.join("decomp", "interpreter.json"))
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                for item in json.load(handle).get("memory", ()):
                    seeds.append((int(item["address"], 0), [int(w, 0) for w in item["words"]]))
    return seeds


def interpreter_images(game) -> list:
    """[(path, address, size)] from the "images" of the game's (an overlay's)
    decomp/interpreter.json: other overlays the game has in memory whenever this
    one's code runs - the game overlay, whose code submain's drawing calls, say.
    Only the interpreter's check sees them: the port and its analysis do not."""
    path = game.path(os.path.join("decomp", "interpreter.json"))
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        described = json.load(handle).get("images", ())
    return [(os.path.normpath(game.path(item["image"])), int(item["address"], 0),
             int(item.get("size", "0"), 0)) for item in described]


def load_images(machine, game) -> None:
    for path, address, size in interpreter_images(game):
        with open(path, "rb") as handle:
            data = handle.read()
        machine.memory.write(address, data + bytes(max(0, size - len(data))))
        # Its code runs as the program's (the interpreter runs only addresses
        # inside the program's code).
        machine.code_end = max(machine.code_end, address + len(data))


# ---- inputs of the game's own making (decomp/check_inputs.py) ----
#
# Some functions no random input fits: one that walks a list to its -1 or a table
# to its 0xFF never ends on words nobody made, and the search for inputs that
# finish takes half an hour; one reads a byte that is 0, 1 or 2 in the game and,
# past those, goes on with what earlier calls left on the stack. For these a
# game (an overlay) says in decomp/check_inputs.py what they are given:
#
#     def faces(rng, base):                # base: the scratch region
#         return (arguments, [(address, bytes), ...])
#     INPUTS = {0x00595910: faces}
#
# The arguments (integers, then up to eight floats as bits from index 8) and the
# bytes laid over the case's random memory are all it decides. The original and
# the decompiled form run on them, with the real callees, and are compared as in
# every other case. The native check takes them only where its own cases do not
# finish. The verdict says so.
OWN_INPUTS_CASES = 30
OWN_INPUTS_MIN = 20              # of them the original must finish


def own_inputs_path(game) -> str:
    return game.path(os.path.join("decomp", "check_inputs.py"))


def own_inputs(game) -> dict:
    """{function: what gives its inputs}."""
    path = own_inputs_path(game)
    if not os.path.exists(path):
        return {}
    scope = {"__name__": "check_inputs", "__file__": path}
    with open(path, encoding="utf-8") as handle:
        exec(compile(handle.read(), path, "exec"), scope)
    return dict(scope["INPUTS"])


def against_original_on(give, func, machine, library, returns: int) -> str:
    """The original's check on inputs `give` makes."""
    testmem, memory = liftverify.testmem, machine.memory
    base = liftverify.layout.CURRENT.scratch
    size = liftverify.layout.CURRENT.scratch_size
    tested, plain, profiles = 0, testmem.build, testmem.PROFILES
    for number in range(OWN_INPUTS_CASES):
        rng = random.Random(func["addr"] * 1000 + number)
        given, laid = give(rng, base)
        args = tuple(testmem.arguments(rng))
        # The integers sign-extended, as every word operation of the game leaves them; the floats' bits as they are.
        args = tuple(args[i] if i >= len(given) or given[i] is None else
                     given[i] & 0xFFFFFFFF if i >= 8 else (given[i] + 0x80000000 & 0xFFFFFFFF) - 0x80000000
                     for i in range(len(args)))
        inside = [(a, b) for a, b in laid if base <= a and a + len(b) <= base + size]
        outside = [(a, memory.read(a, len(b)), b) for a, b in laid if (a, b) not in inside]

        def build(profile, seed):
            data = bytearray(plain(profile, seed))
            for address, piece in inside:
                data[address - base:address - base + len(piece)] = piece
            return bytes(data)

        testmem.build = build
        for address, _old, piece in outside:
            memory.write(address, piece)
        try:
            profile = profiles[number % 4]
            testmem.PROFILES = (profile,)            # the inputs are the point, not another memory
            ran, failure = _case(func, machine, library, returns, args, profile, number, tested)
        finally:
            testmem.build, testmem.PROFILES = plain, profiles
            for address, old, _piece in reversed(outside):
                memory.write(address, old)
        if failure is not None:
            return failure + " [inputs of its own]"
        tested += ran
    if tested < OWN_INPUTS_MIN:
        return "untestable: only %d of %d cases ran [inputs of its own]" % (tested, OWN_INPUTS_CASES)
    return "verified (%d cases) [inputs of its own]" % tested


def bounded_cases(func, machine, pool, want: int) -> list:
    """Up to `want` (arguments, profile, seed) the original completes on, from
    arguments drawn per position as a scratch pointer, a small count or a
    constant of the function (a pointer the likeliest, as in the standard plan)."""
    rng = random.Random(func["addr"] ^ 0xB0DED)
    memory = machine.memory
    scratch, size = liftverify.layout.CURRENT.scratch, liftverify.layout.CURRENT.scratch_size
    found = []
    for attempt in range(BOUNDED_ATTEMPTS):
        integers = []
        for _ in range(8):
            pick = rng.randrange(5)
            if pick < 2:
                integers.append(scratch + rng.randrange(0, size // 2, 16))
            elif pick < 4:
                integers.append(rng.choice(BOUNDED_COUNTS))
            else:
                integers.append(rng.choice(pool) & 0xFFFFFFFF)
        args = tuple(integers) + tuple(liftverify.testmem.float_bits(rng) for _ in range(8))
        seed = func["addr"] + 2000 + attempt
        # The first attempts are cheap; a long one is given to the argument
        # sets of the second half only, so a function nothing finishes on costs
        # little (as liftverify's search).
        budget = BOUNDED_SEARCH if attempt < BOUNDED_ATTEMPTS // 2 else BOUNDED_BUDGET
        if attempt >= BOUNDED_ATTEMPTS // 2 + 12:
            break
        mark = memory.page_mark()
        ran = False
        for profile in liftverify.testmem.PROFILES:
            memory.end_journal()
            memory.write(liftverify.layout.CURRENT.scratch, liftverify.testmem.build(profile, seed))
            memory.begin_journal()
            try:
                machine.call(func["addr"], args, max_instructions=budget)
                ran = True
            except Exception:
                ran = False
            memory.rollback()
            memory.end_journal()
            if ran:
                found.append((args, profile, seed))
                break
        if not ran:
            memory.unmap_to(mark)
        if len(found) >= want:
            break
    return found


class CalleeStandIn:
    """What answers a function's calls when its callees are stood in for
    (Machine.stand_in): the original's calls in the interpreter and the
    decompiled form's alike. The function's own code is all that runs - a
    callee that searches a route or plays a movie no longer decides whether the
    function can be checked - and the calls are compared instead: each one's
    target and the arguments its callee reads (exact_parameters; only the target
    for a callee whose arguments are not known, whose arguments the native check
    compares). What a call leaves depends on those alone, as the native check's
    stubs: the registers a callee may change, its result drawn from hashed
    words, small counts, the function's constants and pointers into scratch, so
    that the branches on a result are taken both ways. Each callee is checked on
    its own, against its own original."""

    UNKNOWN = 0xFFFFFFFF
    FLOATS = (0x00000000, 0x3F800000, 0xBF800000, 0x3F000000, 0x40000000, 0x42C80000)

    def __init__(self, func, arity: dict, pool, words=()) -> None:
        self.span = (func["addr"], func["addr"] + size_of(func))
        self.kept = getattr(arity, "kept", {})
        self.wide = getattr(arity, "wide", frozenset())
        self.arity = arity
        self.pool = tuple(pool) or (0,)
        self.words = tuple(words)
        self.calls = []
        # The case's seed (_check sets it): what the callees answer differs from
        # case to case, so the function's branches on them are taken both ways.
        self.seed = 0

    def reset(self) -> None:
        self.calls = []

    # What the globals the function reads hold in a case (place): with its
    # callees stood in for, nothing writes them - a player a callee would have
    # created, a flag it would have set - so the function's paths past them
    # would never run. Each case gives them words of its own: zero, small
    # counts, the function's constants, pointers into scratch. Both forms see
    # the same; they are put back after the case.
    def place(self, memory, seed: int) -> list:
        saved = []
        layout = liftverify.layout.CURRENT
        for address in self.words:
            h = self._mix(seed * 0x9E3779B97F4A7C15 ^ address)
            pick = h % 4
            if pick == 0:
                value = 0
            elif pick == 1:
                value = BOUNDED_COUNTS[(h >> 8) % len(BOUNDED_COUNTS)]
            elif pick == 2:
                value = self.pool[(h >> 8) % len(self.pool)]
            else:
                value = layout.scratch + ((h >> 8) % (layout.scratch_size // 2)) // 16 * 16
            try:
                old = memory.read(address, 4)
                memory.write(address, (value & 0xFFFFFFFF).to_bytes(4, "little"))
            except Exception:
                continue
            saved.append((address, old))
        return saved

    @staticmethod
    def unplace(memory, saved) -> None:
        for address, old in reversed(saved):
            memory.write(address, old)

    @staticmethod
    def _mix(x: int) -> int:
        x &= 0xFFFFFFFFFFFFFFFF
        x ^= x >> 31
        x = (x * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return x ^ (x >> 29)

    def __call__(self, machine, target: int) -> None:
        mask = self.arity.get(target, self.UNKNOWN)
        key = [target, len(self.calls)]
        if mask != self.UNKNOWN:
            key += [machine.get(4 + i) for i in range(8) if mask >> i & 1]
            key += [machine.fpr[12 + i] & 0xFFFFFFFF for i in range(8) if mask >> (8 + i) & 1]
        self.calls.append(tuple(key))
        h = int.from_bytes(hashlib.blake2b(repr((self.seed, key)).encode(), digest_size=8).digest(),
                           "little")
        mix = self._mix
        kept = self.kept.get(target, 0)
        for r in (1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25):
            if not kept >> r & 1:
                machine.set32(r, mix(h + r))
        pick = h % 5
        if pick == 0:
            result = mix(h + 2)
        elif pick == 1:
            result = BOUNDED_COUNTS[mix(h + 2) % len(BOUNDED_COUNTS)]
        elif pick == 2:
            result = self.pool[mix(h + 2) % len(self.pool)]
        elif pick == 3:
            layout = liftverify.layout.CURRENT
            result = layout.scratch + (mix(h + 2) % (layout.scratch_size // 2)) // 16 * 16
        else:
            result = (0, 1, -1)[mix(h + 2) % 3]
        if target in self.wide:
            machine.set(2, mix(h + 2))
        elif not kept >> 2 & 1:
            machine.set32(2, result)
        machine.hi, machine.lo = mix(h + 40), mix(h + 41)
        for f in range(20):
            bits = mix(h + 60 + f) & 0xFFFFFFFF
            if (bits >> 23) & 0xFF == 0xFF:      # a float the EE holds (no 255 exponent)
                bits ^= 1 << 23
            if not kept >> (callfacts.FLOAT + f) & 1:
                machine.fpr[f] = bits
        if (h >> 8) % 2 and not kept >> callfacts.FLOAT & 1:
            machine.fpr[0] = self.FLOATS[mix(h + 59) % len(self.FLOATS)]
        machine.fp_cond = bool(h >> 16 & 1)


def _check(func, machine, library, returns, cases):
    tested = 0
    for args, profile, seed in cases:
        stand_in = machine.stand_in
        placed = None
        if stand_in is not None:
            stand_in.seed = seed
            placed = stand_in.place(machine.memory, seed)
        try:
            ran, failure = _case(func, machine, library, returns, args, profile, seed, tested)
        finally:
            if placed:
                stand_in.unplace(machine.memory, placed)
        if failure is not None:
            return tested, failure
        tested += ran
    return tested, None


def _case(func, machine, library, returns, args, profile, seed, tested):
    """(1 if the original ran on the case and the decompiled form agreed, 0 if
    the original did not run; the disagreement or None)."""
    memory = machine.memory
    others = tuple(p for p in liftverify.testmem.PROFILES if p != profile)
    if not liftverify._run_original(func, machine, args, (profile,) + others, seed):
        return 0, None
    expected = liftcheck.machine_state(machine)
    effects = testplan._effects_digest(memory)
    stand_in = machine.stand_in
    called = None
    if stand_in is not None:
        called = list(stand_in.calls)
        stand_in.reset()
    memory.rollback()
    context = liftcheck.entry_context(args)
    why = library.run(func["addr"], context)
    if why is not None:
        memory.rollback()
        memory.end_journal()
        return 0, "decompiled run failed: " + why
    actual = liftcheck.context_state(context)
    replayed = testplan._effects_digest(memory)
    memory.rollback()
    memory.end_journal()
    a, b = view(actual, returns), view(expected, returns)
    if a != b:
        part = next(i for i in range(4) if a[i] != b[i])
        return 0, "disagrees with the original: %s (case %d: %s, original %s)" % (
            ("result", "kept registers", "upper halves", "$f20-$f31")[part], tested,
            _show(a[part]), _show(b[part]))
    if replayed != effects:
        return 0, "disagrees with the original: memory (case %d)" % tested
    if called is not None and stand_in.calls != called:
        first = next((i for i, (x, y) in enumerate(zip(called, stand_in.calls)) if x != y),
                     min(len(called), len(stand_in.calls)))
        return 0, "disagrees with the original: call %d (case %d: %s, original %s)" % (
            first, tested, _show(stand_in.calls[first]) if first < len(stand_in.calls) else "none",
            _show(called[first]) if first < len(called) else "none")
    return 1, None


def _show(values) -> str:
    return "(" + ", ".join("0x%X" % v for v in values) + ")"


# ---- 2. against the lifted form, natively ----------------------------------

HARNESS = r'''
#include <chrono>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>
#include "ps2rt/lifted.h"

namespace {
std::unordered_map<u32, u8> g_written;
std::vector<u64> g_calls;
u64 g_seed = 0;
bool g_small = false;
// Cases of the last two kinds read memory, and take callees' results, from the
// function's own constants - what it compares with, each one off either side:
// random words almost never equal a state of 1 or a slot of 14, so the edges
// its branches test would otherwise go untried.
const s64* g_pool = nullptr;
int g_pool_n = 0;
struct Runaway {};
struct Unbounded {};
constexpr u64 kMaxSteps = 4000000;
u64 g_steps = 0;
constexpr std::size_t kMaxWritten = 1 << 16, kMaxCalls = 4096 * 17;

// The functions' jump tables, as the image has them: constant data their
// control flow depends on, where hashed memory would send the lifted form's
// jump anywhere.
struct Constant { u32 address; u32 value; };
static const Constant kConstants[] = {
%(constants)s
};
const std::unordered_map<u32, u8>& ConstantBytes() {
    static std::unordered_map<u32, u8> map = [] {
        std::unordered_map<u32, u8> m;
        for (const Constant& k : kConstants)
            for (u32 i = 0; i < 4; ++i) m[k.address + i] = u8(k.value >> (8 * i));
        return m;
    }();
    return map;
}

// A case of the game's own making (decomp/check_inputs.py): the arguments it
// gives and the bytes laid over the case's memory.
struct Given { std::vector<long long> args; u32 mask; std::unordered_map<u32, u8> laid; };
std::vector<Given> g_given;
const Given* g_case = nullptr;

u8 Byte(u32 a) {
    auto f = g_written.find(a);
    if (f != g_written.end()) return f->second;
    if (g_case) {
        auto l = g_case->laid.find(a);
        if (l != g_case->laid.end()) return l->second;
    }
    auto k = ConstantBytes().find(a);
    if (k != ConstantBytes().end()) return k->second;
    u64 x = (u64(a & (g_small ? ~3u : ~0u)) * 0x9E3779B97F4A7C15ull) ^ g_seed;
    x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 32;
    if (g_small) return (a & 3) == 0 ? u8(x %% 9) : 0;
    return u8(x);
}
u64 Mix(u64 x);
u64 Pooled(u64 key) { return u64(g_pool[Mix(key ^ g_seed) %% u64(g_pool_n)]); }
u64 Load(u32 a, u32 n) {
    if (++g_steps > kMaxSteps) throw Unbounded{};
    if (g_pool) {
        bool written = false;
        for (u32 i = 0; i < n; ++i) written = written || g_written.count(a + i);
        if (!written && !ConstantBytes().count(a)) {
            const u64 v = Pooled(a);
            return n == 8 ? v : v & ((1ull << (8 * n)) - 1);
        }
    }
    u64 v = 0;
    for (u32 i = 0; i < n; ++i) v |= u64(Byte(a + i)) << (8 * i);
    return v;
}
void Store(u32 a, u64 v, u32 n) {
    if (++g_steps > kMaxSteps) throw Unbounded{};
    for (u32 i = 0; i < n; ++i) g_written[a + i] = u8(v >> (8 * i));
    if (g_written.size() > kMaxWritten) throw Runaway{};
}
u64 Mix(u64 x) { x ^= x >> 31; x *= 0x94D049BB133111EBull; x ^= x >> 29; return x; }

// The argument-vector indices each callee reads (bits 0-7 $a0-$t3, 8-15
// $f12-$f19; calls.live_parameters); a target not listed reads them all.
// And what it leaves (ps2decomp/callfacts.py): the registers it keeps as they
// were (bit n: $n, bit 32 + n: $f<n>), and whether its result is wider than a
// word.
struct Arity { u32 address; u32 mask; u64 kept; bool wide; };
static const Arity kArity[] = {
%(arity)s
};
constexpr u32 kUnknownArity = 0xFFFFFFFFu;
const Arity& ArityOf(u32 target) {
    static const Arity unknown{0, kUnknownArity, 0, false};
    static std::unordered_map<u32, Arity> map = [] {
        std::unordered_map<u32, Arity> m;
        for (const Arity& a : kArity) m[a.address] = a;
        return m;
    }();
    auto f = map.find(target);
    return f == map.end() ? unknown : f->second;
}
u32 MaskOf(u32 target) { return ArityOf(target).mask; }
}

namespace generated {
u8* ram_base = nullptr;
bool ram_watched = false;
u8* scratchpad_base = nullptr;
u8* port_windows[kPortWindows] = {};
u64 PortRead(u32 a, u32 n, bool is_signed) {
    const u64 v = Load(a, n);
    if (!is_signed || n == 8) return v;
    const u32 shift = 64 - 8 * n;
    return u64(s64(v << shift) >> shift);
}
void PortWrite(u32 a, u64 v, u32 n) { Store(a, v, n); }
u64 StackEnter(u32) { return 0; }
void StackLeave(u32) {}
u64 CallPointer(u32, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) { return 0; }
}

// What the decompiled form's calls passed (decomp::detail::NoteCall, before
// each call), recorded in its run, which comes first; the lifted form's run
// compares each call over the same arguments.
namespace {
bool g_decompiled_run = false;
u32 g_note = 0;
bool g_noted = false, g_variadic = false, g_short = false;
u32 g_short_target = 0, g_short_passed = 0, g_short_live = 0;
std::size_t g_call_index = 0;
std::vector<std::pair<u32, u32>> g_compared;    // (target, mask) per call

u32 CompareMask(u32 target) {
    const std::size_t k = g_call_index++;
    if (g_decompiled_run) {
        const u32 live = MaskOf(target);
        const u32 passed = g_noted ? g_note : 0xFFFFu;
        // A callee that reads an argument the call did not pass reads whatever
        // was left there: a difference. Unless it is variadic, or what it reads
        // is not known (exact_parameters: it, or a callee of its, calls through
        // a pointer or makes a syscall with arguments the analysis cannot
        // follow): then the call's own are compared, and the interpreter's
        // check, with the real callees, is what tests the claim.
        const bool unknown = g_variadic || live == kUnknownArity;
        if (!unknown && (live & ~passed) && !g_short) {
            g_short = true; g_short_target = target; g_short_passed = passed; g_short_live = live;
        }
        const u32 mask = unknown ? passed : live;
        g_noted = g_variadic = false;
        g_compared.emplace_back(target, mask);
        return mask;
    }
    if (k < g_compared.size() && g_compared[k].first == target) return g_compared[k].second;
    return MaskOf(target);
}

}

namespace decomp { namespace detail {
void NoteCall(u32 passed, bool variadic) { g_note = passed; g_noted = true; g_variadic = variadic; }
} }

namespace lifted {
// A callee: what it leaves depends on its target, its place in the sequence
// and the arguments it reads - only those, so a dead temporary the original
// leaves in an argument register it does not read changes nothing.
void Call(Context& c, u32 target) {
    if (g_calls.size() > kMaxCalls) throw Runaway{};
    u32 mask = CompareMask(target);
    if (mask == kUnknownArity) mask = 0xFFFFu;
    u64 h = Mix(g_seed ^ (u64(target) << 20) ^ g_calls.size());
    g_calls.push_back(target);
    for (int i = 0; i < 8; ++i)
        if (mask >> i & 1) { g_calls.push_back(c.r[4 + i]); h = Mix(h ^ c.r[4 + i]); }
    for (int i = 0; i < 8; ++i)
        if (mask >> (8 + i) & 1) { g_calls.push_back(c.f[12 + i]); h = Mix(h ^ c.f[12 + i]); }
    // The registers the callee never touches stay: the machine code reads them
    // after the call, and source that reads anything else there is wrong.
    const Arity& callee = ArityOf(target);
    for (int r : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25})
        if (!(callee.kept >> r & 1)) c.r[r] = r == 2 || r == 3 ? lifted::Sx32(Mix(h + r)) : Mix(h + r);
    // A result as the game's functions return one: a word, sign-extended (an
    // int compared whole, `bgtz $v0`, reads the same as its low word).
    if (callee.wide) c.r[2] = Mix(h + 2);
    else if (g_pool && !(callee.kept >> 2 & 1)) c.r[2] = Pooled(h);
    c.hi = Mix(h + 40); c.lo = Mix(h + 41);
    // Floats the EE can hold (FloatMove: no exponent of 255, as mov.s and a
    // real callee leave them) - else source keeping a result where the
    // machine code moved it differs on a value no callee returns.
    for (int f = 0; f < 20; ++f) if (!(callee.kept >> (32 + f) & 1)) c.f[f] = generated::FloatMove(u32(Mix(h + 60 + f)));
    c.fcc = u32(h & 1);
}
void TailCall(Context& c, u32 target, u32, u32) { Call(c, target); }
void Syscall(Context& c) { c.r[2] = Mix(g_seed ^ c.r[3]); }
void Vcallms(Context& c, u32 address) {
    g_calls.push_back(0xC0000000ull | address);
    const u64 h = Mix(g_seed ^ address ^ g_calls.size());
    for (int r = 1; r < 32; ++r)
        for (int lane = 0; lane < 4; ++lane) c.vf[r][lane] = u32(Mix(h + 4 * r + lane));
}
}

using Fn = void (*)(lifted::Context&);
struct Pair { u32 address; Fn plain, decompiled; int returns; const s64* pool; int pool_n; u64 relied; };
%(declarations)s
static const Pair kPairs[] = {
%(pairs)s
};

namespace {
struct Outcome {
    int status;                      // 0 ran, 1 aborted (trap, budget, fault), 2 unbounded
    lifted::Context c;
    std::unordered_map<u32, u8> written;
    std::vector<u64> calls;
};

// The loop iterations a case may spend (Context::budget). A function whose
// loops are long by design (128 things of 4 parts each, packed into a save)
// finishes none of its cases in the first; decomp_set_budget raises it for a
// second pass over those alone.
s64 g_budget = 4000;

Outcome Run(Fn f, const lifted::Context& start, u64 seed, bool decompiled) {
    Outcome o{0, start, {}, {}};
    g_written.clear(); g_calls.clear(); g_seed = seed; g_steps = 0;
    g_decompiled_run = decompiled; g_call_index = 0; g_noted = g_variadic = false;
    if (decompiled) { g_compared.clear(); g_short = false; }
    o.c.budget = g_budget;
    try { f(o.c); } catch (const Unbounded&) { o.status = 2; } catch (...) { o.status = 1; }
    o.written = g_written; o.calls = g_calls;
    return o;
}

std::unordered_map<u32, u8> Visible(const std::unordered_map<u32, u8>& written, u32 sp) {
    std::unordered_map<u32, u8> out;
    for (const auto& [address, value] : written)
        if (!(address < sp && address >= sp - 0x40000u)) out[address] = value;
    return out;
}

// 0 when a caller could not tell them apart; else 1 the decompiled one did not
// finish, 2 memory, 3 the calls, 4 the result, 5 a call passed fewer arguments
// than its callee reads, 100 + n kept register n, 200 + n float register n.
// `relied`: the temporaries the original keeps and some caller reads after it.
int Differ(const Outcome& a, const Outcome& b, int returns, u32 sp, bool short_call, u64 relied) {
    if (b.status) return 1;
    if (short_call) return 5;
    if (Visible(a.written, sp) != Visible(b.written, sp)) return 2;
    if (a.calls != b.calls) return 3;
    switch (returns) {
    case 1: if (u32(a.c.r[2]) != u32(b.c.r[2])) return 4; break;
    case 2: if (a.c.r[2] != b.c.r[2]) return 4; break;
    case 3: if (a.c.f[0] != b.c.f[0]) return 4; break;
    case 4: if (a.c.r[2] != b.c.r[2] || a.c.r[3] != b.c.r[3]) return 4; break;
    }
    static const int kept[] = {16, 17, 18, 19, 20, 21, 22, 23, 28, 29, 30, 31};
    for (int r : kept) if (a.c.r[r] != b.c.r[r] || a.c.rh[r] != b.c.rh[r]) return 100 + r;
    for (int f = 20; f < 32; ++f) if (a.c.f[f] != b.c.f[f]) return 200 + f;
    for (int r = 1; r < 32; ++r) if (relied >> r & 1 && a.c.r[r] != b.c.r[r]) return 100 + r;
    for (int f = 0; f < 20; ++f) if (relied >> (32 + f) & 1 && a.c.f[f] != b.c.f[f]) return 200 + f;
    return 0;
}
}

/* For each pair: the first case that differs (case * 1000 + Differ's code) or
   -1; how many cases ran; how many of them were compared (the lifted form
   finished). */
extern "C" __declspec(dllexport) void decomp_set_budget(long long budget) { g_budget = budget; }

/* The cases from here on are these, in turn; decomp_give_none: the random ones again. */
extern "C" __declspec(dllexport) void decomp_give(const long long* args, int count, unsigned mask,
                                                 const unsigned* at, const unsigned char* bytes, int laid) {
    Given one{{args, args + count}, mask, {}};
    for (int i = 0; i < laid; ++i) one.laid[at[i]] = bytes[i];
    g_given.push_back(std::move(one));
}
extern "C" __declspec(dllexport) void decomp_give_none() { g_given.clear(); g_case = nullptr; }

extern "C" __declspec(dllexport) int decomp_run(int cases, double seconds, long long* first_difference,
                                                int* ran, int* compared, int* ticks, int first, int last) {
    const int count = int(sizeof kPairs / sizeof kPairs[0]);
    for (int i = first; i < last && i < count; ++i) {
        first_difference[i] = -1;
        ran[i] = 0;
        compared[i] = 0;
        ticks[i] = 0;
        const auto started = std::chrono::steady_clock::now();
        for (int k = 0; k < cases; ++k) {
            // The time allowed ends the cases only once enough were compared
            // (or at twelve times it): a slow function on a busy machine is
            // still compared on as many cases as on a quiet one, so the
            // outcome does not depend on the load.
            if ((k & 63) == 0) {
                const double spent = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - started).count();
                if (spent > seconds && (compared[i] >= 1000 || spent > seconds * 12)) break;
            }
            ran[i] = k + 1;
            const u64 seed = Mix(u64(kPairs[i].address) * 7919 + u64(k));
            lifted::Context start{};
            // Six kinds of case, in turn: hashed everything; small memory;
            // small registers; both small; memory and callees' results from
            // the function's constants; and its registers from them too.
            const int kind = g_given.empty() ? k %% 6 : 0;
            g_case = g_given.empty() ? nullptr : &g_given[std::size_t(k) %% g_given.size()];
            g_small = kind == 1 || kind == 3;
            g_pool = kind >= 4 ? kPairs[i].pool : nullptr;
            g_pool_n = kPairs[i].pool_n;
            for (int r = 1; r < 32; ++r)
                start.r[r] = kind == 2 || kind == 3 ? Mix(seed + r) %% 9
                           : kind == 5 ? u64(kPairs[i].pool[Mix(seed + r) %% u64(g_pool_n)])
                           : Mix(seed + r);
            start.r[29] = 0x01F00000u - (u32(seed) & 0xFF0);
            start.r[31] = 0x00100000u + (u32(seed >> 8) & 0x3FFFFCu);
            start.r[28] = 0x00480000u + (u32(seed >> 16) & 0xFFF0u);
            for (int f = 0; f < 32; ++f) start.f[f] = generated::FloatMove(u32(Mix(seed + 100 + f)));
            start.hi = Mix(seed + 200); start.lo = Mix(seed + 201);
            // VU0: VF0 is 0, 0, 0, 1; the others hold what earlier code left.
            for (int r = 1; r < 32; ++r)
                for (int lane = 0; lane < 4; ++lane) start.vf[r][lane] = u32(Mix(seed + 300 + 4 * r + lane));
            start.vf[0][3] = 0x3F800000u;
            // Arguments as a caller passes them: an int, a pointer, a word -
            // sign-extended into its register, as every word operation leaves
            // one. Wider garbage there is nothing a caller of the game makes,
            // and source taking an int would differ from the machine code on it.
            for (int r = 4; r < 12; ++r) start.r[r] = lifted::Sx32(start.r[r]);
            for (u32 n = 0; g_case && n < g_case->args.size() && n < 16; ++n) {
                if (!(g_case->mask >> n & 1)) continue;
                if (n < 8) start.r[4 + n] = lifted::Sx32(u64(g_case->args[n]));
                else start.f[12 + n - 8] = generated::FloatMove(u32(g_case->args[n]));
            }
            const Outcome b = Run(kPairs[i].decompiled, start, seed, true);
            const bool short_call = g_short;
            const Outcome a = Run(kPairs[i].plain, start, seed, false);
            if (a.status) continue;              // the lifted form did not finish
            compared[i] += 1;
            // The loop ticks each spent (LoopTick where the lifted form's loop
            // heads are): not a difference a caller sees, but a --virtual-time
            // run's clock advances by them, so a function ticking otherwise
            // shifts what comes after it in a scripted run - File #2's sound
            // loader and stream update, right in every other way, changed a
            // run's sound. Counted, and reported.
            if (a.c.budget != b.c.budget) ticks[i] += 1;
            if (const int what = Differ(a, b, kPairs[i].returns, u32(start.r[29]), short_call,
                                        kPairs[i].relied)) {
                if (what == 5)
                    std::fprintf(stderr, "    0x%%08X calls 0x%%08X passing %%X; it reads %%X\n",
                                 kPairs[i].address, g_short_target, g_short_passed, g_short_live);
                if (what == 2) {                 // the first bytes that differ
                    const auto va = Visible(a.written, u32(start.r[29]));
                    const auto vb = Visible(b.written, u32(start.r[29]));
                    int shown = 0;
                    for (const auto& [address, value] : va) {
                        auto other = vb.find(address);
                        if ((other == vb.end() || other->second != value) && shown++ < 8)
                            std::fprintf(stderr, "    0x%%08X wrote %%08X: lifted %%02X, decompiled %%s\n",
                                         kPairs[i].address, address, value,
                                         other == vb.end() ? "nothing" : "different");
                    }
                    for (const auto& [address, value] : vb)
                        if (!va.count(address) && shown++ < 8)
                            std::fprintf(stderr, "    0x%%08X wrote %%08X: lifted nothing, decompiled %%02X\n",
                                         kPairs[i].address, address, value);
                }
                if (what == 3) {                 // the two sequences, for the report
                    std::size_t at = 0;
                    while (at < a.calls.size() && at < b.calls.size() && a.calls[at] == b.calls[at]) ++at;
                    const std::size_t from = at > 12 ? at - 12 : 0;
                    for (const Outcome* o : {&a, &b}) {
                        std::fprintf(stderr, "    0x%%08X %%s calls:", kPairs[i].address,
                                     o == &a ? "lifted    " : "decompiled");
                        if (from) std::fprintf(stderr, " ...");
                        for (std::size_t n = from; n < o->calls.size() && n < at + 12; ++n)
                            std::fprintf(stderr, n == at ? " [%%llX]" : " %%llX", (unsigned long long)o->calls[n]);
                        std::fprintf(stderr, "\n");
                    }
                }
                first_difference[i] = (long long)k * 1000 + what;
                break;
            }
        }
    }
    return count;
}
'''

_F_NAME = re.compile(r"\bvoid F_([0-9A-F]{8})\(lifted::Context& c\)")


def shipped_forms(game, addresses) -> dict:
    """{address: C++} of the translated functions the port compiles
    (src/lifted, from lift.py --emit), for those of `addresses` it has."""
    wanted = set(addresses)
    directory = game.path(os.path.join(os.path.dirname(game.generated), "lifted"))
    found = {}
    if not os.path.isdir(directory):
        return found
    start = re.compile(r"^void F_([0-9A-F]{8})\(lifted::Context& c\) \{$", re.M)
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".cpp"):
            continue
        with open(os.path.join(directory, name), encoding="utf-8") as handle:
            text = handle.read()
        for match in start.finditer(text):
            address = int(match.group(1), 16)
            if address in wanted:
                end = text.index("\n}\n", match.end())
                found[address] = text[match.start():end + 3]
    return found


def size_of(func) -> int:
    """Its code bytes, its chunks' included."""
    return func["size"] + sum(high - low for low, high in func.get("chunks", ()))


def jump_table_words(image: bytes, base: int, functions, regions) -> dict:
    """{address: word} for every word outside code that points inside one of
    `functions` past its entry: their jump tables."""
    code = [(r["start"], r["end"]) for r in regions if r["kind"] == "code"]
    spans = [(f["addr"] + 1, f["end"]) for f in functions]
    spans += [(low, high) for f in functions for low, high in f.get("chunks", ())]
    found = {}
    for offset in range(0, len(image) - 3, 4):
        word = int.from_bytes(image[offset:offset + 4], "little")
        if not any(low <= word < high for low, high in spans):
            continue
        address = base + offset
        if any(low <= address < high for low, high in code):
            continue
        found[address] = word
    return found


def walked_tables(game, image: bytes, base: int, functions) -> dict:
    """{address: word} of the tables these functions walk to their end mark, as
    decomp/interpreter.json names them: {"tables": [{"function": "0x..",
    "address": "0x..", "size": "0x..", "why": ".."}]}. On random words they
    never end; the native check shows them the image's, as it does jump tables."""
    path = game.path(os.path.join("decomp", "interpreter.json"))
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        named = json.load(handle).get("tables", ())
    addresses = {f["addr"] for f in functions}
    return {a: int.from_bytes(image[a - base:a - base + 4], "little")
            for t in named if int(t["function"], 0) in addresses
            for a in range(int(t["address"], 0), int(t["address"], 0) + int(t["size"], 0), 4)}


def exact_parameters(database, image: bytes, base: int, kept=None):
    """({function: argument-vector indices it reads}, the functions for which
    that is not known exactly).

    calls.live_parameters is conservative: a call through a register or a
    syscall reads every argument, and so does every caller that passes its own
    on to one - where, from source, the arguments a call passes are what it
    passes. Solved a second time with those reading none, a function whose
    answer changes reads what the analysis cannot follow: its arity is
    unknown, and its calls are compared on what they pass.
    """
    # An overlay's callees in the executable and the overlays resident with it
    # are analysed with its own (as calls.parameters does).
    if database.get("external_functions"):
        database = dict(database, functions=database["functions"] + database["external_functions"])
    # An argument register read after a call that leaves it alone is still the
    # caller's argument (callfacts).
    if kept is None:
        kept = callfacts.kept_registers(database, image, base)
    left = {a: (m >> 4 & 0xFF) | (m >> (callfacts.FLOAT + 12) & 0xFF) << 8 for a, m in kept.items()}
    sure = calls.live_parameters(database, image, base, kept=left)
    functions = {f["addr"]: f for f in database["functions"] if f["size"]}
    nothing = -1
    graphs = {}
    for address, func in functions.items():
        nodes = calls._graph(func, image, base, functions, kept=left)
        for key, (first, defs, successors, is_call) in list(nodes.items()):
            if is_call and first is None:
                nodes[key] = (nothing, defs, successors, True)
            elif isinstance(key, int) and not is_call:
                word = int.from_bytes(image[key - base:key - base + 4], "little")
                if word & 0xFC00003F == 0x0C:            # syscall
                    nodes[key] = (0, defs, successors, False)
        graphs[address] = nodes
    # A variadic function (printf's family, CRI's error reporters) saves every
    # argument register for its va_list, $t0-$t3 among them, so liveness has
    # it reading all of them and so every caller that passes its own on.
    variadic = set()
    for address, func in functions.items():
        saved = set()
        for at in range(address, min(func["end"], address + 128), 4):
            word = int.from_bytes(image[at - base:at - base + 4], "little")
            op, rs, rt = word >> 26, (word >> 21) & 31, (word >> 16) & 31
            if op in (0x2B, 0x3F, 0x1F) and rs == 29 and 8 <= rt <= 11:     # sw/sd/sq ..($sp)
                saved.add(rt)
        if len(saved) == 4:
            variadic.add(address)
    optimistic = {address: () for address in functions}
    optimistic[nothing] = ()
    for _round in range(40):
        changed = False
        for address, nodes in graphs.items():
            if address in variadic:
                continue
            mask = calls.live_map(nodes, optimistic).get(address, 0)
            found = tuple(i for i in range(16) if mask >> i & 1)
            if found != optimistic[address]:
                optimistic[address] = found
                changed = True
        if not changed:
            break
    unknown = variadic | {a for a in functions if tuple(sure.get(a, ())) != optimistic[a]}
    return sure, unknown


class Arity(dict):
    """{callee: the argument-vector indices it reads, or 0xFFFFFFFF}, with what
    calls leave (callfacts): kept, relied, wide."""


FACTS_VERSION = "1"


def _overlays(game) -> dict:
    """{directory: (start, end, image, the images in memory with it, {function
    starts})} of the overlays of a game (or of the game an overlay is of), those
    analysed."""
    base = game.base or game
    found = {}
    for relative in base.overlays:
        directory = os.path.normpath(base.path(relative))
        described = os.path.join(directory, "game.json")
        analysed = os.path.join(directory, "build", "functions.json")
        if not (os.path.exists(described) and os.path.exists(analysed)):
            continue
        with open(described, encoding="utf-8") as handle:
            overlay = json.load(handle)["overlay"]
        image = lambda entry: os.path.normcase(os.path.normpath(os.path.join(directory, entry["image"])))
        with open(analysed, encoding="utf-8") as handle:
            starts = {f["addr"] for f in json.load(handle)["functions"]}
        start = int(overlay["address"], 0)
        size = int(overlay.get("size", "0"), 0) or os.path.getsize(image(overlay))
        found[directory] = (start, start + size, image(overlay),
                            {image(e) for e in overlay.get("resident", ())}, starts)
    return found


def _ambiguous_starts(game) -> frozenset:
    """Where a function outside this program is another one in another overlay
    that may be loaded there instead: a call to it is not known to be to the one
    this program was analysed with, and nothing is said of what it reads."""
    if game.base is None:
        return frozenset()
    overlays = _overlays(game)
    own = overlays.get(os.path.normpath(game.directory))
    if own is None:
        return frozenset()
    beside = [o for o in overlays.values() if o[2] in own[3]]
    others = [o for o in overlays.values() if o[2] not in own[3] and o is not own]
    return frozenset(a for b in beside for o in others for a in b[4] & o[4]
                     if o[0] <= a < o[1])


def calls_of(func, image: bytes, base: int) -> set:
    """Every function a function calls: the analysis's list, and what its
    machine code names besides - an overlay's functions, the executable's calls
    to which its own analysis cannot know."""
    found = set(func.get("calls", ()))
    for low, high in calls.pieces(func):
        for address in range(low, min(high, base + len(image) - 3), 4):
            word = int.from_bytes(image[address - base:address - base + 4], "little")
            if word >> 26 == 3:
                found.add((word & 0x03FFFFFF) << 2)
    return found


def callee_facts(game, database, image: bytes, base: int, functions) -> Arity:
    """What a check of these functions is told of their callees and of what
    their callers rely on. A callee in an overlay is known when just one overlay
    has a function there, by that overlay's facts as last found."""
    facts = call_facts(game, database, image, base)
    parameters, unknown = facts["parameters"], facts["unknown"]
    arity = Arity()
    arity.kept, arity.wide, arity.relied = dict(facts["kept"]), set(facts["wide"]), dict(facts["relied"])
    elsewhere = {}
    for target in set().union(*(calls_of(f, image, base) for f in functions)) if functions else ():
        if target in parameters:
            arity[target] = 0xFFFFFFFF if target in unknown else sum(1 << i for i in parameters[target])
        else:
            elsewhere[target] = None
            arity[target] = 0xFFFFFFFF
    if elsewhere:
        overlays = _overlays(game)
        for directory, overlay in overlays.items():
            here = [t for t in elsewhere if t in overlay[4] and
                    sum(t in o[4] for o in overlays.values()) == 1]
            path = os.path.join(directory, "build", "decomp_call_facts.json")
            if not here or not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as handle:
                theirs = json.load(handle)
            lost, wide = set(theirs["unknown"]), set(theirs["wide"])
            for target in here:
                name = str(target)
                if target not in lost and name in theirs["parameters"]:
                    arity[target] = sum(1 << i for i in theirs["parameters"][name])
                arity.kept[target] = theirs["kept"].get(name, 0)
                if target in wide:
                    arity.wide.add(target)
    for address, mask in overlay_reliance(game).items():
        arity.relied[address] = arity.relied.get(address, 0) | mask & arity.kept.get(address, 0)
    return arity


def facts_key(func, arity, image: bytes, base: int) -> str:
    """The facts one function's check rests on: a stored outcome is reused only
    while they are what they were."""
    rows = sorted((t, arity.get(t, 0xFFFFFFFF), arity.kept.get(t, 0), t in arity.wide)
                  for t in calls_of(func, image, base))
    rows = [r for r in rows if r[1:] != (0xFFFFFFFF, 0, False)]          # nothing known
    return hashlib.sha256(repr((rows, arity.relied.get(func["addr"], 0))).encode()).hexdigest()[:16]


def call_facts(game, database, image: bytes, base: int) -> dict:
    """exact_parameters' and callfacts' answers for a program, kept in its build
    directory under the image, its analysis and the code that finds them: a
    check of one file does not solve the whole call graph again."""
    ambiguous = _ambiguous_starts(game)
    digest = hashlib.sha256(("%s %s" % (FACTS_VERSION, sorted(ambiguous))).encode())
    _hash_files(digest, [os.path.abspath(__file__), game.elf_path, game.database_path] +
                [os.path.join(ENGINE, "ps2decomp", n) for n in ("analysis.py", "callfacts.py", "calls.py", "structs.py", "r5900.py")])
    key = digest.hexdigest()
    path = game.path(os.path.join(game.build, "decomp_call_facts.json"))
    kept_facts = None
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as handle:
                kept_facts = json.load(handle)
        except (OSError, ValueError):
            kept_facts = None
    if kept_facts is None or kept_facts.get("key") != key:
        database = dict(database, external_functions=[
            f for f in database.get("external_functions") or () if f["addr"] not in ambiguous])
        whole = callfacts.with_externals(database)
        kept = callfacts.kept_registers(whole, image, base)
        parameters, unknown = exact_parameters(database, image, base, kept)
        relied = callfacts.relied_registers(whole, image, base, kept, parameters)
        kept_facts = {"key": key, "kept": {str(a): m for a, m in kept.items()},
                      "parameters": {str(a): list(p) for a, p in parameters.items()},
                      "unknown": sorted(unknown), "relied": {str(a): m for a, m in relied.items()},
                      "wide": sorted(callfacts.wide_results(whole, image, base))}
        temporary = path + ".%d" % os.getpid()
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(kept_facts, handle)
        try:
            os.replace(temporary, path)
        except OSError:                          # another check is reading it
            os.remove(temporary)
    numbered = lambda d: {int(a): v for a, v in d.items()}
    return {"kept": numbered(kept_facts["kept"]), "parameters": numbered(kept_facts["parameters"]),
            "relied": numbered(kept_facts["relied"]), "unknown": frozenset(kept_facts["unknown"]),
            "wide": frozenset(kept_facts["wide"])}


def overlay_reliance(game) -> dict:
    """{function: registers} the overlays' code relies on this program keeping
    (their call facts, as last found): an overlay calls the executable."""
    found = {}
    directory = game.path("overlays")
    if game.base is None and os.path.isdir(directory):
        for name in sorted(os.listdir(directory)):
            path = os.path.join(directory, name, "build", "decomp_call_facts.json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as handle:
                    for address, mask in json.load(handle)["relied"].items():
                        found[int(address)] = found.get(int(address), 0) | mask
    return found


def constant_pool(image: bytes, base: int, func) -> tuple:
    """The values a function compares with or loads as immediates (slti, sltiu,
    andi, li), each with its neighbours, and 0, 1, 2, -1: what the native
    check's constant cases read."""
    values = {0, 1, 2, -1}
    for address in range(func["addr"], func["end"], 4):
        word = int.from_bytes(image[address - base:address - base + 4], "little")
        op, rs, imm = word >> 26, (word >> 21) & 31, word & 0xFFFF
        signed = imm - 0x10000 if imm & 0x8000 else imm
        if op in (0x0A, 0x0B) or (op in (0x09, 0x19) and rs == 0):
            values.update((signed - 1, signed, signed + 1))
        elif op == 0x0C or (op == 0x0D and rs == 0):
            values.update((imm - 1, imm, imm + 1))
    return tuple(sorted(values))[:128]


def against_lifted(plain: dict, files: list, returns: dict, arity: dict, work: str,
                   cases: int = CASES, constants=None, pools=None, jump_tables=None, inputs=None) -> dict:
    """{address: 'equivalent (N of M cases compared)' or why not}, natively."""
    work = os.path.abspath(work)
    os.makedirs(work, exist_ok=True)
    addresses = sorted(returns)
    declarations = "\n".join("void P_%08X(lifted::Context& c);\nvoid F_%08X(lifted::Context& c);"
                             % (a, a) for a in addresses)
    pools = "\n".join("static const s64 kPool_%08X[] = {%s};"
                      % (a, ", ".join("%dll" % v for v in (pools or {}).get(a, (0, 1, -1))))
                      for a in addresses)
    kept, wide = getattr(arity, "kept", {}), getattr(arity, "wide", ())
    relied = getattr(arity, "relied", {})
    pairs = "\n".join("    {0x%08Xu, P_%08X, F_%08X, %d, kPool_%08X, int(sizeof kPool_%08X / 8), 0x%Xull},"
                      % (a, a, a, returns[a], a, a, relied.get(a, 0)) for a in addresses)
    table = "\n".join("    {0x%08Xu, 0x%Xu, 0x%Xull, %s}," % (t, m, kept.get(t, 0), "true" if t in wide else "false")
                      for t, m in sorted(arity.items())) or "    {0xFFFFFFFFu, 0xFFFFFFFFu, 0ull, false},"
    words = "\n".join("    {0x%08Xu, 0x%08Xu}," % (a, w) for a, w in sorted((constants or {}).items()))
    driver = HARNESS % {"declarations": declarations + "\n" + pools, "pairs": pairs, "arity": table,
                        "constants": words or "    {0u, 0u},"}
    preamble = '#include "ps2rt/lifted.h"\nusing namespace generated;\nusing namespace lifted;\n'
    plains = preamble + "\n".join(_F_NAME.sub(r"void P_\1(lifted::Context& c)", plain[a])
                                  for a in addresses)
    paths = []
    noted = ["#define PS2RT_DECOMP_NOTE\n" + verification_text(t) for t in files]
    for number, text in enumerate([driver, plains] + noted):
        path = os.path.join(work, "decomp_native_%03d.cpp" % number)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        paths.append(path)
    library = ctypes.CDLL(equivalence._build(paths, work))
    library.decomp_run.restype = ctypes.c_int
    library.decomp_run.argtypes = [ctypes.c_int, ctypes.c_double,
                                   ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_int),
                                   ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                                   ctypes.c_int, ctypes.c_int]
    count = len(addresses)
    first = (ctypes.c_longlong * count)()
    ran = (ctypes.c_int * count)()
    compared = (ctypes.c_int * count)()
    ticks = (ctypes.c_int * count)()
    library.decomp_run(cases, SECONDS, first, ran, compared, ticks, 0, count)
    # A function whose lifted form finished too few cases in the loop budget
    # is run again alone with a budget LONG_BUDGET_FACTOR times as long: long
    # loops by design (a save's 128 things of 4 parts) rather than a case
    # wandering forever. The same cases, compared the same way.
    library.decomp_set_budget.argtypes = [ctypes.c_longlong]
    long_budget = set()
    for i in range(count):
        if first[i] < 0 and compared[i] < MIN_NATIVE:
            library.decomp_set_budget(LOOP_BUDGET * LONG_BUDGET_FACTOR)
            library.decomp_run(cases, SECONDS, first, ran, compared, ticks, i, i + 1)
            library.decomp_set_budget(LOOP_BUDGET)
            long_budget.add(i)
    # One that still finished too few, and that the game says the inputs of
    # (check_inputs.py): on those, in the longer budget.
    own = set()
    for i in range(count):
        if first[i] < 0 and compared[i] < MIN_NATIVE and addresses[i] in (inputs or {}):
            give_natively(library, inputs[addresses[i]], addresses[i])
            library.decomp_set_budget(LOOP_BUDGET * LONG_BUDGET_FACTOR)
            library.decomp_run(min(cases, NATIVE_OWN_CASES), SECONDS, first, ran, compared, ticks, i, i + 1)
            library.decomp_set_budget(LOOP_BUDGET)
            library.decomp_give_none()
            own.add(i)
    outcomes = {}
    for i, address in enumerate(addresses):
        longer = (", loop budget x%d" % LONG_BUDGET_FACTOR) if i in long_budget else ""
        longer += ", inputs of its own" if i in own else ""
        if first[i] >= 0:
            case, what = divmod(first[i], 1000)
            outcomes[address] = "differs from the lifted form: case %d, %s%s" % (case, _what(what), longer)
        elif compared[i] < MIN_NATIVE:
            outcomes[address] = ("untestable natively: the lifted form finished %d of %d cases%s"
                                 % (compared[i], ran[i], longer))
        else:
            outcomes[address] = "equivalent (%d of %d cases compared%s)" % (compared[i], ran[i], longer)
            if ticks[i]:
                outcomes[address] += (" - loop ticks differ in %d: a --virtual-time run shifts"
                                      % ticks[i])
    return outcomes


NATIVE_OWN_CASES = 3000


def give_natively(library, give, address: int) -> None:
    """The native check's cases for `address` are NATIVE_OWN_CASES of those `give` makes."""
    library.decomp_give.argtypes = [ctypes.POINTER(ctypes.c_longlong), ctypes.c_int, ctypes.c_uint,
                                    ctypes.POINTER(ctypes.c_uint), ctypes.c_char_p, ctypes.c_int]
    for number in range(NATIVE_OWN_CASES):
        given, laid = give(random.Random(address * 1000 + number), liftverify.layout.CURRENT.scratch)
        mask = sum(1 << i for i, v in enumerate(given) if v is not None)
        at = [a + i for a, piece in laid for i in range(len(piece))]
        library.decomp_give((ctypes.c_longlong * len(given))(*(v or 0 for v in given)), len(given), mask,
                            (ctypes.c_uint * len(at))(*at), b"".join(bytes(p) for _a, p in laid), len(at))


def _what(code: int) -> str:
    if code == 1:
        return "the decompiled form did not finish"
    if code == 2:
        return "memory"
    if code == 3:
        return "the calls or their arguments"
    if code == 4:
        return "the result"
    if code == 6:
        return "the loop ticks (LoopTick where the lifted form's loop heads are)"
    if code == 5:
        return "a call passes fewer arguments than its callee reads"
    if 100 <= code < 200:
        return "kept register %s" % lift_tool_name(code - 100)
    return "$f%d" % (code - 200)


def lift_tool_name(n: int) -> str:
    return "$" + ("zero", "at", "v0", "v1", "a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3", "t4",
                  "t5", "t6", "t7", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "t8", "t9",
                  "k0", "k1", "gp", "sp", "fp", "ra")[n]


# ---- the port's list --------------------------------------------------------

def write_verified(game, verified: list) -> str:
    """The functions the port installs, and no others: this part's list kept
    (build/decomp_verified/<part>.json of the game an overlay belongs to), then
    every part's written as one file the port compiles -
    build/port/generated/decomp_verified.cpp, each function with the overlay
    it is in (nullptr for the executable: ps2host::Override, else
    OverrideInOverlay)."""
    base = game.base or game
    part = os.path.basename(os.path.normpath(game.directory)) if game.base else ""
    lists = base.path(os.path.join(base.build, "decomp_verified"))
    os.makedirs(lists, exist_ok=True)
    with open(os.path.join(lists, (part or "executable") + ".json"), "w",
              encoding="utf-8") as handle:
        json.dump({"overlay": part, "verified": ["0x%08X" % a for a in verified]}, handle,
                  indent=0)
    entries = []
    for name in sorted(os.listdir(lists)):
        if name.endswith(".json"):
            with open(os.path.join(lists, name), encoding="utf-8") as handle:
                listed = json.load(handle)
            label = '"%s"' % listed["overlay"] if listed["overlay"] else "nullptr"
            entries += ["    {%s, %su}," % (label, a) for a in listed["verified"]]
    path = base.path(os.path.join(base.build, "port", "generated", "decomp_verified.cpp"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = ["// GENERATED by engine/tools/decomp.py --emit: the decompiled functions",
             "// that passed both checks, of the executable and each overlay. The port",
             "// installs these and no others.",
             '#include "ps2rt/types.h"', "",
             "struct DecompVerified { const char* overlay; u32 address; };",
             "extern const DecompVerified kDecompVerified[] = {"]
    lines += entries or ["    {nullptr, 0u},"]
    lines += ["};", "extern const unsigned kDecompVerifiedCount = %d;" % len(entries), ""]
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))
    return path


# ---- --emit: each file on its own, in parallel, remembered -------------------
#
# A file's functions are checked with just that file compiled and the test
# memory prepared for just its functions (as --file does), so its outcome
# depends on nothing but what goes into the key below: the file, the shared
# headers, the runtime's headers, these tools, the image and its analysis, the
# interpreter's seeds, the forms it is compared with, and the number of cases -
# and, function by function, what is known of its callees and callers (facts_key).
# An outcome whose key is unchanged is reused; every other file is checked
# again, several at a time.

ENGINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _hash_files(digest, paths) -> None:
    for path in sorted(paths):
        digest.update(os.path.relpath(path, ENGINE).replace(os.sep, "/").encode())
        with open(path, "rb") as handle:
            digest.update(hashlib.sha256(handle.read()).digest())


def _tree(directory, suffixes) -> list:
    found = []
    for root, _dirs, names in os.walk(directory):
        found += [os.path.join(root, n) for n in names if n.endswith(suffixes)]
    return found


# The checks' version. Outcomes are kept under it rather than under the tools'
# own bytes: an edit to the tools that does not change what the checks decide
# (a report's wording, a faster search, a new option) then re-checks nothing,
# where it re-checked every function, hours of them. Change it whenever an edit
# can change an outcome - what is run, compared, or counted - or run with
# --recheck.
CHECK_VERSION = "2026-12-22.1 callees leave what the real ones leave"

# The original check's own version, which keys the untestable verdicts: change
# it only with an edit that can change what the interpreter run of an original
# decides (not the native check's), since those verdicts are the dearest kept.
ORIGINAL_CHECK_VERSION = "2026-12-19.1 callees stood in for"


# Headers only some sources include: they key those files' outcomes, not every
# file's (a change to one leaves the rest as they are).
OWN_KEY_HEADERS = ("ps2rt/vu_vec.h",)

# A game's shared headers in a folder of this name (decomp/include/<any>/structs/)
# are the same: they key the files that include them, themselves or by another of
# them. Every other header of decomp/include is part of every file's key.
OWN_KEY_FOLDER = "/structs/"


def own_key_headers(text: str, directories) -> list:
    """The headers of OWN_KEY_FOLDER that a source includes, with those they include."""
    found, todo = {}, re.findall(r'#include "([^"]+)"', text)
    while todo:
        name = todo.pop()
        if OWN_KEY_FOLDER not in "/" + name or name in found:
            continue
        for directory in directories:
            path = os.path.join(directory, *name.split("/"))
            if os.path.exists(path):
                with open(path, encoding="utf-8") as handle:
                    found[name] = handle.read()
                todo += re.findall(r'#include "([^"]+)"', found[name])
                break
    return [(name, found[name]) for name in sorted(found)]

# The VU0 registers a native case starts with; keys the outcomes of functions
# whose lifted form has VU0 code (for the others nothing reads them).
VF_VERSION = "2026-12-22.1 VF0 as the hardware's, the others random"


def common_key(game, cases: int) -> bytes:
    """What every file's outcome depends on."""
    digest = hashlib.sha256(b"decomp-emit-2 %d %s" % (cases, CHECK_VERSION.encode()))
    paths = [p for p in _tree(os.path.join(ENGINE, "runtime", "include"), (".h", ".hpp", ".inc"))
             if not p.replace(os.sep, "/").endswith(OWN_KEY_HEADERS)]
    for g in (game, game.base):
        if g is None:
            continue
        paths += [p for p in _tree(g.path(os.path.join("decomp", "include")), (".h", ".hpp", ".inc"))
                  if OWN_KEY_FOLDER not in p.replace(os.sep, "/")]
        seeds = g.path(os.path.join("decomp", "interpreter.json"))
        if os.path.exists(seeds):
            paths.append(seeds)
    paths += [game.elf_path, game.database_path] + [p for p, _a, _s in interpreter_images(game)]
    _hash_files(digest, [p for p in paths if os.path.exists(p)])
    return digest.digest()


_COMMENT = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"', re.S)


def code_only(text: str) -> str:
    """The source without its comments or blank lines: a file whose notes were
    edited is not checked again."""
    text = _COMMENT.sub(lambda m: m.group(0) if m.group(0).startswith('"') else "", text)
    return "\n".join(line.rstrip() for line in text.splitlines() if line.strip())


def file_key(common: bytes, text: str, forms: dict, addresses, inputs=(), inputs_text=b"") -> str:
    digest = hashlib.sha256(common)
    digest.update(code_only(text).encode("utf-8"))
    for address in sorted(addresses):
        digest.update(b"%08X" % address)
        digest.update(forms.get(address, "(lifted afresh)").encode("utf-8"))
    if any("vf[" in forms.get(address, "") for address in addresses):
        digest.update(VF_VERSION.encode("utf-8"))
    for address in sorted(set(addresses) & set(inputs)):
        digest.update(b"inputs, natively too %08X" % address + inputs_text)
    own = [os.path.join(ENGINE, "runtime", "include", *h.split("/")) for h in OWN_KEY_HEADERS if '"%s"' % h in text]
    if own:
        _hash_files(digest, own)
    for name, body in own_key_headers(text, cppcheck.EXTRA_INCLUDES):
        digest.update(name.encode("utf-8") + code_only(body).encode("utf-8"))
    return digest.hexdigest()


class UntestableVerdicts:
    """A function whose original the interpreter cannot run, kept as such.

    That a function is untestable is learnt from its original alone, never from
    the source that decompiles it, and finding it out is the dearest thing the
    checks do: every plan, every memory profile, budgets of millions of
    instructions - an hour for a file of creatures whose callees search a route.
    So it is kept per function, under its machine code, the image and memory it
    runs on and ORIGINAL_CHECK_VERSION, and paid once: a file checked again because one of
    its other functions changed, or because the tools did, skips it. A function
    that later passes (its source changed nothing of this) is never asked again
    while the key holds; --recheck asks again."""

    def __init__(self, game, image: bytes, base: int, recheck: bool) -> None:
        self.directory = game.path(os.path.join(game.build, "decomp_cache", "untestable"))
        self.image, self.base, self.recheck = image, base, recheck
        digest = hashlib.sha256(ORIGINAL_CHECK_VERSION.encode())
        paths = [game.elf_path] + [p for p, _a, _s in interpreter_images(game)]
        for g in (game, game.base):
            if g is not None:
                paths.append(g.path(os.path.join("decomp", "interpreter.json")))
        _hash_files(digest, [p for p in paths if os.path.exists(p)])
        self.common = digest.digest()

    def _key(self, func) -> str:
        start = func["addr"] - self.base
        digest = hashlib.sha256(self.common)
        digest.update(self.image[start:start + size_of(func)])
        return digest.hexdigest()

    def _path(self, func) -> str:
        return os.path.join(self.directory, "%08X.json" % func["addr"])

    def get(self, func):
        if self.recheck or not os.path.exists(self._path(func)):
            return None
        try:
            with open(self._path(func), encoding="utf-8") as handle:
                kept = json.load(handle)
        except (OSError, ValueError):
            return None
        return kept["outcome"] + " [kept]" if kept.get("key") == self._key(func) else None

    def put(self, func, outcome: str) -> None:
        if not outcome.startswith("untestable") or outcome.endswith(" [kept]"):
            return
        os.makedirs(self.directory, exist_ok=True)
        temporary = self._path(func) + ".%d" % os.getpid()
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump({"key": self._key(func), "outcome": outcome}, handle)
        os.replace(temporary, self._path(func))


def emit_parallel(game, args, sources) -> int:
    """--emit: every file's outcome, reused or checked again (args.jobs at a
    time), then the port's list."""
    cache = game.path(os.path.join(game.build, "decomp_cache"))
    os.makedirs(cache, exist_ok=True)
    common = common_key(game, args.cases)
    forms = shipped_forms(game, [a for _p, _t, entries in sources for a, _l, _r in entries])
    database = game.load_database()
    section = game.load_elf().exec_sections[0]
    image = game.load_elf().section_data(section)
    functions = [f for f in database["functions"]
                 if f["addr"] in {a for _p, _t, entries in sources for a, _l, _r in entries}]
    arity = callee_facts(game, database, image, section.addr, functions)
    facts = {"0x%08X" % f["addr"]: facts_key(f, arity, image, section.addr) for f in functions}
    report, todo, reused = {}, [], 0
    inputs, inputs_text = own_inputs(game), b""
    if inputs:
        with open(own_inputs_path(game), "rb") as handle:
            inputs_text = handle.read()
    for path, text, entries in sources:
        name = os.path.basename(path)
        key = file_key(common, text, forms, [a for a, _l, _r in entries], inputs, inputs_text)
        stored = os.path.join(cache, name + ".json")
        outcome = None
        if os.path.exists(stored):
            with open(stored, encoding="utf-8") as handle:
                outcome = json.load(handle)
        if outcome is not None and not args.recheck and outcome.get("key") == key and \
                set(outcome["functions"]) == {"0x%08X" % a for a, _l, _r in entries}:
            # Of a file that is the same, just the functions told something
            # else of their callees or callers are checked again.
            stale = [a for a in outcome["functions"]
                     if outcome.get("facts", {}).get(a) != facts.get(a)]
            if not stale:
                report.update(outcome["functions"])
                reused += 1
            else:
                todo.append((name, key, stored, stale, outcome["functions"]))
        else:
            todo.append((name, key, stored, (), {}))
    aside = [item[0] for item in todo if item[0] in set(args.leave_out or ())]
    todo = [item for item in todo if item[0] not in aside]
    print("  %d files: %d unchanged (outcomes reused), %d to check, %d at a time"
          % (len(sources), reused, len(todo), args.jobs))
    started = time.time()

    def check(item):
        name, key, stored, stale, before = item
        out = os.path.join(cache, name + ".new.json")
        if os.path.exists(out):
            os.remove(out)
        command = [sys.executable, os.path.abspath(__file__), "--game", game.directory,
                   "--file", name, "--cases", str(args.cases), "--report", out] + \
            [word for a in stale for word in ("--only", a)] + (["--recheck"] if args.recheck else [])
        run = subprocess.run(command, capture_output=True, text=True)
        if not os.path.exists(out):
            return name, None, (run.stdout + run.stderr).strip().splitlines()[-12:]
        with open(out, encoding="utf-8") as handle:
            functions = {**before, **json.load(handle)}
        os.remove(out)
        with open(stored, "w", encoding="utf-8") as handle:
            json.dump({"key": key, "facts": {a: facts.get(a) for a in functions},
                       "functions": functions}, handle, indent=1)
        return name, functions, None

    broken = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for name, functions, why in pool.map(check, todo):
            if functions is None:
                broken.append(name)
                print("  %s: no outcome - %s" % (name, " / ".join(why or ["?"])))
                continue
            report.update(functions)
            failed = [a for a, o in functions.items() if not o["decompiled"]]
            print("  %-34s %d of %d%s" % (name, len(functions) - len(failed), len(functions),
                                        (" - not: " + ", ".join(failed)) if failed else ""))
    verified = sorted(int(a, 16) for a, o in report.items() if o["decompiled"])
    for address in sorted(report):
        outcome = report[address]
        if not outcome["decompiled"]:
            print("FAIL %s %-32s %s; %s" % (address, outcome["name"], outcome["original"],
                                            outcome["lifted"]))
    size = sum(o["bytes"] for o in report.values() if o["decompiled"])
    print("decompiled and verified: %d of %d functions, %s bytes  (%.0fs)"
          % (len(verified), len(report), format(size, ","), time.time() - started))
    with open(os.path.join(game.path(game.build), "decomp_outcomes.json"), "w",
              encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    if aside:
        print("left out, their functions not installed: %s" % ", ".join(aside))
    if broken:
        # A file that could not be checked (it does not compile, say) keeps
        # nothing of it installed, and the list is still written for the rest.
        print("could not check: %s" % ", ".join(broken))
    print("wrote %s" % write_verified(game, verified))
    return 0 if len(verified) == len(report) and not broken and not aside else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    game_config.add_argument(parser)
    parser.add_argument("--file", action="append",
                        help="check just the functions of this decomp/ file (its name); "
                             "repeatable - the others are not compiled")
    parser.add_argument("--only", type=lambda text: int(text, 16), action="append",
                        help="check just this function (hex address); repeatable")
    parser.add_argument("--emit", action="store_true",
                        help="write the port's list of verified decompiled functions")
    parser.add_argument("--add", action="store_true",
                        help="with --file or --only: take these outcomes into the kept ones and the port's list, nothing else checked")
    parser.add_argument("--cases", type=int, default=CASES,
                        help="native cases per function (default %(default)s)")
    parser.add_argument("--jobs", type=int, default=6,
                        help="--emit: files checked at a time (default %(default)s)")
    parser.add_argument("--leave-out", action="append", metavar="FILE",
                        help="--emit: do not check this file now if it needs it (a slow one that "
                             "would hold a build up): its functions stay the lifted ones")
    parser.add_argument("--report", default=None,
                        help="write each function's outcome to this JSON file")
    parser.add_argument("--whole", action="store_true",
                        help="--emit: check every function in one run, as before "
                             "(no parallel files, no reuse)")
    parser.add_argument("--native-only", action="store_true",
                        help="just the native check against the lifted form, minutes for a "
                             "whole game: finds what an edit to it finds, verifies nothing")
    parser.add_argument("--recheck", action="store_true",
                        help="check everything again: no outcome or untestable verdict kept "
                             "from an earlier run is reused")
    parser.add_argument("--sources", default=None,
                        help="check the .cpp files of this directory instead of the game's "
                             "decomp/ (drafts, say); nothing is written for the port")
    args = parser.parse_args(argv)

    game = game_config.from_args(args)
    directory = os.path.abspath(args.sources) if args.sources else game.path("decomp")
    # Shared headers: the game's decomp/include, and an overlay's base game's.
    cppcheck.EXTRA_INCLUDES[:] = [g.path(os.path.join("decomp", "include"))
                                  for g in (game, game.base) if g is not None]
    sources = read_sources(directory)
    if args.file:
        wanted = {os.path.basename(name) for name in args.file}
        sources = [s for s in sources if os.path.basename(s[0]) in wanted]
        if len(sources) != len(wanted):
            raise SystemExit("no such file in %s: %s" % (directory, ", ".join(sorted(
                wanted - {os.path.basename(s[0]) for s in sources}))))
    declared = {a: (label, returns) for _p, _t, entries in sources
                for a, label, returns in entries}
    file_of = {a: os.path.basename(path) for path, _t, entries in sources for a, _l, _r in entries}
    if args.only:
        declared = {a: v for a, v in declared.items() if a in set(args.only)}
        # Only their files: all of them are more than a command line holds.
        sources = [s for s in sources if any(a in declared for a, _l, _r in s[2])]
    if args.emit and not (args.only or args.file or args.sources or args.whole):
        return emit_parallel(game, args, sources)
    if not declared:
        print("no decompiled functions in %s" % directory)
        return 0
    started = time.time()

    database = game.load_database()
    elf = game.load_elf()
    section = elf.exec_sections[0]
    image = elf.section_data(section)
    lift.use_sections(lift_tool._other_sections(elf, section))
    lift.use_function_starts(f["addr"] for f in database["functions"])
    by_address = {f["addr"]: f for f in database["functions"]}
    unknown = [a for a in declared if a not in by_address]
    if unknown:
        raise SystemExit("not a function the analysis knows: %s"
                         % ", ".join("0x%08X" % a for a in unknown))
    functions = [by_address[a] for a in sorted(declared)]
    machine = Machine.from_elf(elf)
    load_images(machine, game)
    testplan.prepare_test_memory(machine, database, image, section.addr, functions)
    # A directory of its own: several checks may run at once (one per file).
    work = game.path(os.path.join(game.build, "decomp", "run_%d" % os.getpid()))
    os.makedirs(work, exist_ok=True)

    # Compared with the form the port ships (src/lifted: structured where that
    # verified), so what it says of loop ticks is what a run of the game
    # sees; lifted afresh where the game has no translation yet.
    plain = shipped_forms(game, [f["addr"] for f in functions])
    fresh, refused = lift_tool.lift_all([f for f in functions if f["addr"] not in plain],
                                        image, section.addr)
    plain.update(fresh)
    print("  compared with: %d shipped forms, %d lifted afresh" % (len(plain) - len(fresh), len(fresh)))
    if refused:
        print("  the lifter refused %d of them: %s" % (sum(refused.values()), dict(refused)))

    texts = [verification_text(t) for _p, t, _e in sources]
    paths = []
    for number, text in enumerate(texts):
        path = os.path.join(work, "decomp_%03d.cpp" % number)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        paths.append(path)
    try:
        dll = liftcheck.build(paths, work)
    except cppcheck.CompileError as exc:
        print("the decompiled sources do not compile:\n  " + "\n  ".join(str(exc).splitlines()))
        return 1
    library = liftcheck.LiftedFunctions(dll, machine, testplan.VERIFY_BUDGET)
    returns = {a: RETURNS[r] for a, (_l, r) in declared.items()}

    arity = callee_facts(game, database, image, section.addr, functions)

    seeds = interpreter_seeds(game)
    code = sorted((f["addr"], f["addr"] + size_of(f)) for f in database["functions"])
    original = {}
    untestable = UntestableVerdicts(game, image, section.addr, args.recheck)
    cached = set()
    inputs = own_inputs(game)
    for func in functions:
        if args.native_only:
            original[func["addr"]] = "not run (--native-only)"
            cached.add(func["addr"])
            continue
        if func["addr"] in inputs:
            original[func["addr"]] = against_original_on(inputs[func["addr"]], func, machine, library,
                                                         returns[func["addr"]])
            cached.add(func["addr"])
            continue
        known = untestable.get(func)
        if known is not None:
            original[func["addr"]] = known
            cached.add(func["addr"])
            continue
        original[func["addr"]] = against_original(
            func, machine, library, returns[func["addr"]],
            constant_pool(image, section.addr, func), seeds, arity,
            global_words(func, image, section.addr, code))
    # The null global pointers seeded for testing are found by running every
    # function of the check, so a larger check seeds more of them, and a seed
    # one function needs can make another's original trap or loop. A function
    # the shared memory cannot run is tried again on memory prepared for it
    # alone - what checking just that function (--only) gives.
    if len(functions) > 1:
        for func in functions:
            if not original[func["addr"]].startswith("untestable") or func["addr"] in cached:
                continue
            alone = Machine.from_elf(elf)
            load_images(alone, game)
            testplan.prepare_test_memory(alone, database, image, section.addr, [func])
            library.machine = alone
            try:
                retry = against_original(func, alone, library, returns[func["addr"]],
                                         constant_pool(image, section.addr, func), seeds, arity,
                                         global_words(func, image, section.addr, code))
            finally:
                library.machine = machine
            if not retry.startswith("untestable"):
                original[func["addr"]] = retry + " [memory prepared for it alone]"
    for func in functions:
        if func["addr"] not in inputs:
            untestable.put(func, original[func["addr"]])

    native = {}
    testable = {a: returns[a] for a in returns if a in plain}
    if testable:
        constants = {**jump_table_words(image, section.addr, functions, database["regions"]),
                     **walked_tables(game, image, section.addr, functions)}
        with_tables = {f["addr"] for f in functions
                       if jump_table_words(image, section.addr, [f], database["regions"])}
        native = against_lifted(plain, [t for _p, t, _e in sources], testable, arity,
                                os.path.join(work, "native"), args.cases, constants,
                                {f["addr"]: constant_pool(image, section.addr, f) for f in functions},
                                with_tables, inputs)

    verified = []
    report = {}
    width = max(len(label) for label, _r in declared.values())
    for address in sorted(declared):
        label = declared[address][0]
        first = original[address]
        second = native.get(address, "not compared: the lifter refused it")
        ok = first.startswith("verified") and second.startswith("equivalent")
        if ok:
            verified.append(address)
        report["0x%08X" % address] = {"name": label, "original": first, "lifted": second,
                                      "decompiled": ok, "file": file_of[address],
                                      "bytes": size_of(by_address[address])}
        print("%s 0x%08X %-*s  %s; %s" % ("OK  " if ok else "FAIL", address, width, label,
                                          first, second))
    size = sum(size_of(by_address[a]) for a in verified)
    print("decompiled and verified: %d of %d functions, %s bytes  (%.0fs)"
          % (len(verified), len(declared), format(size, ","), time.time() - started))
    if args.report:
        with open(args.report, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    if args.add and not args.sources:
        kept = os.path.join(game.path(game.build), "decomp_outcomes.json")
        with open(kept, encoding="utf-8") as handle:
            outcomes = json.load(handle)
        outcomes.update(report)
        with open(kept, "w", encoding="utf-8") as handle:
            json.dump(outcomes, handle, indent=1)
        print("wrote %s" % write_verified(game, sorted(int(x, 16) for x, o in outcomes.items() if o["decompiled"])))
    if args.only or args.file or args.sources:
        return 0 if len(verified) == len(declared) else 1
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    with open(os.path.join(game.path(game.build), "decomp_outcomes.json"), "w",
              encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    if args.emit:
        if args.only:
            raise SystemExit("--emit lists every verified function: run it without --only")
        print("wrote %s" % write_verified(game, verified))
    return 0 if len(verified) == len(declared) else 1


if __name__ == "__main__":
    raise SystemExit(main())
