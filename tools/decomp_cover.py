#!/usr/bin/env python3
"""What decomp.py's native check reaches of each function, and the rest of it.

    python engine/tools/decomp_cover.py --game games/<name>                  # every file
    python engine/tools/decomp_cover.py --game ... --file menu.cpp --only 0x00138F50
    python engine/tools/decomp_cover.py --game ... --sources <drafts> --out <directory>

decomp.py compares a decompiled function with its lifted form on 50,000 cases of
hashed memory. A branch those cases never take is a branch nobody compared: a
menu that asks for a depth of 2, a screen of 7 and a button at once passes with
anything written there. So, for each function:

1. The lifted form - the original's control flow, not the source's - is compiled
   with its branches (each side), calls and jump table targets counted, and
   decomp.py's own cases are run, unchanged. What they never reach is reported.
   Only cases the lifted form finishes count: the others are not compared.
2. The rest is steered to. A case is a seed and a list of overrides: bytes of
   memory, argument registers, what the nth call returns, and what it writes.
   Cases that reach something new are kept; to get past a branch, one that came
   to it is changed in what it had read by then - to the other operand of a
   comparison made on the way, a constant of the function's, a bit of one - until
   the other side is reached or the budget ends (as coverage-guided fuzzers do).
   What the lifted form reads defines the memory, so both forms see the same.
3. The decompiled form is compared on every steered case, as decomp.py does, and
   goes on being compared for a while after everything was reached. A pointer into
   the function's own frame is compared by what is there, too: the bytes the callee
   reads through it (PassedReads), as they are at the call. A difference
   is made as small as it goes - the fewest overrides that still show it.

A difference is a question, not a verdict: the overrides may be nothing the game
ever has there (two structures on top of each other, a callee that writes what
it never does - those are marked). A branch never reached is one too: some are
contradictions the compiler left. For `void` functions $v0 and $f0 are compared
as well and listed as notes: most hold leavings nobody reads (decomp_results.py
says which are read).

Outcomes are kept in the game's build directory (decomp_cover/), per source
file, until the file, a header, the image, a lifted form or this tool changes.
Nothing here decides what the port installs. The exit code is 1 when anything
differed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import decomp  # noqa: E402
import lift as lift_tool  # noqa: E402  (engine/tools/lift.py)
from ps2decomp import callfacts, cppcheck, equivalence, lift  # noqa: E402
from ps2decomp.emu import Machine  # noqa: E402
from ps2decomp.r5900 import DISASM  # noqa: E402
from ps2decomp.structs import _read_registers, _written_register  # noqa: E402
from ps2decomp import game as game_config  # noqa: E402

STEERED = 60000                 # steered cases after the last one that reached something new
SECONDS = 20.0                  # and the most time a function's may take

# ---- the lifted form, counted -------------------------------------------------

HEADER = r'''
#pragma once
#include <type_traits>
#include "ps2rt/lifted.h"
namespace cover {
// A point: one side of a branch, a call, a jump table's target.
void Reach(int point, int group);
void Compared(u64 left, u64 right, bool is_float);
void Begin();
void Commit();
inline bool B(int point, bool v) { Reach(point + (v ? 1 : 0), point); return v; }
inline lifted::Context& C(int point, lifted::Context& c) { Reach(point, -1); return c; }
inline u32 J(int point, const u32* targets, int count, u32 jump) {
    for (int i = 0; i < count; ++i) if (targets[i] == jump) { Reach(point + i, point); break; }
    return jump;
}
template <class T> inline u64 Bits(T v) {
    if constexpr (std::is_floating_point_v<T>) return generated::FloatBits(float(v));
    else return u64(v);
}
// A comparison's operands, as it is made: `kO << a < b`.
template <class T> struct Left {
    T v;
    template <class R> bool Note(R r, bool result) const {
        if constexpr (!std::is_same_v<T, bool>) Compared(Bits(v), Bits(r), std::is_floating_point_v<T>);
        return result;
    }
    template <class R> bool operator==(R r) const { return Note(r, v == r); }
    template <class R> bool operator!=(R r) const { return Note(r, v != r); }
    template <class R> bool operator<(R r) const { return Note(r, v < r); }
    template <class R> bool operator<=(R r) const { return Note(r, v <= r); }
    template <class R> bool operator>(R r) const { return Note(r, v > r); }
    template <class R> bool operator>=(R r) const { return Note(r, v >= r); }
};
struct Start { template <class T> Left<T> operator<<(T v) const { return {v}; } };
constexpr Start kO{};
}
'''

_COMPARE = re.compile(r" (?:==|!=|<=|>=|<|>) ")
_BRANCH = re.compile(r"\b(?:if|while) \(")
_CALL = re.compile(r"(?<!\w)((?:lifted::)?(?:Tail)?Call\()c, ")
_DISPATCH = re.compile(r"\bswitch \(jump\) \{")
_CASE = re.compile(r"\bcase 0x([0-9A-Fa-f]{8})u:")
_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)


def _close(text: str, at: int) -> int:
    """The index of the parenthesis that closes the one at `at`."""
    depth = 0
    for i in range(at, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if not depth:
                return i
    raise ValueError("unbalanced: %s" % text[at:at + 80])


def _compares(line: str) -> list:
    """Where in a line an expression starts that is one comparison."""
    starts = [m.end() for m in re.finditer(r"\bt = ", line)]
    found = []
    groups = [(i + 1, None) for i, ch in enumerate(line) if ch == "("] + [(s, 0) for s in starts]
    for begin, plain in groups:
        if plain is None:
            try:
                end = _close(line, begin - 1)
            except ValueError:
                continue
        else:
            end = line.index(";", begin)
        depth, flat = 0, []
        for ch in line[begin:end]:
            if ch in ")]":
                depth -= 1
            flat.append(ch if not depth else "_")
            if ch in "([":
                depth += 1
        flat = "".join(flat)
        if len(_COMPARE.findall(flat)) == 1 and not re.search(r"[?,;{&|^]", flat) \
                and not flat.startswith("jump <= "):
            found.append(begin)
    return found


_JUMPS = re.compile(r"\bgoto (\w+);")
_LABEL = re.compile(r"^\s*(\w+):")


def dead_lines(text: str, targets=()) -> set:
    """The numbers of the lines nothing leads to: the lifter gives every
    instruction a label for a jump that is computed, and a delay slot reached
    by one is code of its own, which no jump of the original takes. `targets`:
    where the function's jump tables lead."""
    lines = [_COMMENT.sub("", line) for line in text.split("\n")]
    at = {m.group(1): i for i, m in ((i, _LABEL.match(line)) for i, line in enumerate(lines)) if m}
    live, todo = set(), [0]
    while todo:
        i = todo.pop()
        while i < len(lines) and i not in live:
            live.add(i)
            line = lines[i].strip()
            if _DISPATCH.search(line):
                todo += [at["L_%08X" % t] for t in targets if "L_%08X" % t in at]
                break
            todo += [at[name] for name in _JUMPS.findall(line) if name in at]
            whole = line[1:-1].strip() if line.startswith("{") and line.endswith("}") else line
            last = whole.rstrip(";").split(";")[-1].strip()
            if not line.startswith(("if ", "{ bool t")) and re.match(r"(goto|return|continue|break)\b", last) \
                    and whole.endswith(";"):
                # What closes a block may be come to from inside it.
                j = i + 1
                while j < len(lines) and not lines[j].strip().startswith("}"):
                    if _LABEL.match(lines[j]) and lines[j].strip():
                        j = len(lines)
                    j += 1
                if j < len(lines):
                    todo.append(j)
                break
            i += 1
    return {i + 1 for i in range(len(lines)) if i not in live}


def instrument(text: str, first: int, tables=()) -> tuple:
    """(the lifted function counted, [(kind, line number, side, line)]): points
    numbered from `first`. `tables`: the words of its jump tables."""
    points, out = [], []
    labels = {int(a, 16) for a in _CASE.findall(text)}
    targets = sorted(set(tables) & labels)
    lines = text.split("\n")
    dead = dead_lines(text, targets)
    for number, line in enumerate(lines, 1):
        if number in dead:
            out.append(line)
            continue
        code = _COMMENT.sub(lambda m: " " * len(m.group(0)), line)
        shown = line.strip()[:150]
        inserts = []                        # (at, order, text)
        dispatch = _DISPATCH.search(code)
        if dispatch:
            if targets:
                inserts.append((dispatch.start() + len("switch ("), 0,
                                "cover::J(%d, kTargets, %d, " % (first + len(points), len(targets))))
                inserts.append((dispatch.end() - len(") {"), 0, ")"))
                points += [("jump", number, "to 0x%08X" % t, "jump table") for t in targets]
            code = code[:dispatch.start()]
        if "auto out = " in code or "auto in = " in code or "auto leave = " in code:
            out.append(line)
            continue
        for match in _BRANCH.finditer(code):
            begin = match.end()
            end = _close(code, begin - 1)
            if code[begin:end].startswith("jump <= "):      # the loop tick at a computed jump
                continue
            inserts.append((begin, 0, "cover::B(%d, bool(" % (first + len(points))))
            inserts.append((end, 1, "))"))
            after = code[end + 1:].lstrip(" {")
            if not after and number < len(lines):
                after = lines[number].strip()
            trap = re.match(r"(?:lifted::)?Trap\(", after)
            points += [("branch", number, "not taken", shown),
                       ("trap" if trap else "branch", number, "taken", shown)]
        for begin in _compares(code):
            inserts.append((begin, 2, "cover::kO << "))
        for match in _CALL.finditer(code):
            at = match.end(1)
            inserts.append((at, 3, "cover::C(%d, " % (first + len(points))))
            inserts.append((at + 1, 0, ")"))
            points.append(("call", number, "", shown))
        for at, _order, piece in sorted(inserts, key=lambda i: (i[0], i[1]), reverse=True):
            line = line[:at] + piece + line[at:]
        out.append(line)
    text = "\n".join(out)
    if targets:
        text = "static const u32 kTargets[] = {%s};\n%s" % (
            ", ".join("0x%08Xu" % t for t in targets), text)
    return text, points


def constants_of(text: str) -> list:
    """What a lifted function compares with, loads and adds: the literals of its
    code, but for the addresses of code."""
    text = _COMMENT.sub("", text)
    inside = {int(a, 16) for a in re.findall(r"\bL_([0-9A-F]{8})\b", text) + _CASE.findall(text)}
    text = re.sub(r"\bcase 0x\w+:( goto \w+;)?", "", text)
    text = re.sub(r"\bc\.r\[31\] = 0x\w+;", "", text)       # where a call returns to
    text = re.sub(r"\b(?:Tail)?Call\([^;]*|\bTick\([^;]*|\bTrap\([^;]*|\bL_\w+", "", text)
    values = {0, 1, 2, 3, -1}
    for word in re.findall(r"\b(0x[0-9A-Fa-f]+|\d+)(?:u|ull|ll)?\b", text):
        value = int(word, 0) & 0xFFFFFFFF
        value = value - (1 << 32) if value >> 31 else value
        values.update((value - 1, value, value + 1) if abs(value) < 1 << 24 else (value,))
    # None that leads into the function itself: its loop heads, its calls' returns.
    values -= {v + k for v in inside for k in (-1, 0, 1)}
    return sorted(values, key=lambda v: (abs(v), v))[:700]


def table_words(image: bytes, base: int, functions, regions) -> dict:
    """decomp.jump_table_words, looking only at the words that could be one."""
    code = [(r["start"], r["end"]) for r in regions if r["kind"] == "code"]
    spans = [(f["addr"] + 1, f["end"]) for f in functions]
    spans += [(low, high) for f in functions for low, high in f.get("chunks", ())]
    lowest, highest = min(low for low, _h in spans), max(high for _l, high in spans)
    words = struct.unpack("<%dI" % (len(image) // 4), image[:len(image) // 4 * 4])
    return {base + 4 * i: word for i, word in enumerate(words) if lowest <= word < highest
            and any(low <= word < high for low, high in spans)
            and not any(low <= base + 4 * i < high for low, high in code)}


# ---- the native side ------------------------------------------------------------

# decomp.py's harness is compiled as it is, its memory and callees under other
# names; those the forms reach are chosen by what is running.
RENAMED = ("PortRead", "PortWrite", "Call", "TailCall", "Syscall", "Vcallms", "NoteCall")

STEER = r'''
#include <algorithm>
#include <cstdarg>
#include <string>
namespace steer {

// ---- bytes by address, emptied at once
struct Bytes {
    static constexpr u32 kSize = 1u << 17;
    std::vector<u32> key, stamp; std::vector<u16> value; std::vector<u32> used; u32 now = 1;
    Bytes() : key(kSize), stamp(kSize), value(kSize) {}
    void Clear() { ++now; used.clear(); }
    u32 At(u32 a) const {
        u32 i = (a * 0x9E3779B1u) >> 15;
        while (stamp[i] == now && key[i] != a) i = (i + 1) & (kSize - 1);
        return i;
    }
    u16* Find(u32 a) { const u32 i = At(a); return stamp[i] == now ? &value[i] : nullptr; }
    void Put(u32 a, u16 v) {
        const u32 i = At(a);
        if (stamp[i] != now) {
            if (used.size() > kSize / 2) throw Runaway{};
            stamp[i] = now; key[i] = a; used.push_back(a);
        }
        value[i] = v;
    }
};

// The tables of functions the forms may call through, as the image has them (and
// the jump tables): a steered case neither makes up nor changes where code is.
static const Constant kTables[] = {
%(tables)s
    {0u, 0u}
};
const std::unordered_map<u32, u8>& Fixed() {
    static const std::unordered_map<u32, u8> map = [] {
        std::unordered_map<u32, u8> m = ConstantBytes();
        for (const Constant& k : kTables)
            if (k.address) for (u32 i = 0; i < 4; ++i) m[k.address + i] = u8(k.value >> (8 * i));
        return m;
    }();
    return map;
}

enum Type : u8 { kMemory, kRegister, kFloatRegister, kResult, kFloatResult, kReread };
struct Override { u8 type; bool poke; u8 n; u32 at; u32 call; u64 v;
                  mutable bool done = false; };     // a callee's write, made in the lifted form's run
struct Input { u64 seed; int kind; std::vector<Override> over; };
struct Event { u8 type, n; u32 at, call; u64 v; };
struct Compare { u64 l, r; bool is_float; u32 events; };
struct Visit { int group; u32 events, compares; };
struct CallMade { u32 target, passed; bool variadic; u64 a[8]; u32 f[8];
                  std::vector<u16> frame[8]; };          // what the arguments into the frame point at
// What a callee reads through an argument (the bytes' offsets), and whether that
// is all of it: the pointer may go where the analysis does not follow.
struct Passed { u32 target; int argument; bool all; const u16* offsets; int count; };
%(passed_offsets)s
static const Passed kPassed[] = {
%(passed)s
    {0, 0, false, nullptr, 0}
};
const Passed* PassedBy(u32 target, int argument) {
    static const std::unordered_map<u64, const Passed*> map = [] {
        std::unordered_map<u64, const Passed*> m;
        for (const Passed& p : kPassed) if (p.target) m[u64(p.target) << 8 | u64(p.argument)] = &p;
        return m;
    }();
    auto f = map.find(u64(target) << 8 | u64(argument));
    return f == map.end() ? nullptr : f->second;
}
constexpr u32 kMostPassed = 0x100;           // of what is not known to be read
constexpr u16 kRead = 0x100;
constexpr std::size_t kMost = 1500;

bool on = false, lifted_run = false;
const Input* input = nullptr;
const s64* pool = nullptr; int pool_n = 0;
Bytes base, written[2];
u32 entry_sp = 0;
std::vector<CallMade> made[2];
struct Wrote { u32 calls, at; u8 v; };       // a byte written, after how many calls
std::vector<Wrote> journal[2];
void Note(u32 at, u8 v) {
    const int side = lifted_run ? 0 : 1;
    if (!(at < entry_sp && at >= entry_sp - 0x40000u)) journal[side].push_back({u32(made[side].size()), at, v});
}
std::vector<Event> events;
std::vector<Compare> compares;
std::vector<Visit> visits;                  // the first and the last time at each group
std::vector<int> touched;                   // points of this run
std::vector<u32> point_run, group_run, group_visit;
std::vector<int> path;                      // the points, in order (a report's)
bool keep_path = false;
u32 run_number = 1;
u64 steps = 0, most_steps = 0;
u32 note = 0; bool noted = false, variadic = false;

u64 Default(u32 a, u32 n) {
    const int kind = input->kind;
    if (kind >= 4) {
        const u64 v = u64(pool[Mix(a ^ input->seed) %% u64(pool_n)]);
        return n == 8 ? v : v & ((1ull << (8 * n)) - 1);
    }
    u64 v = 0;
    for (u32 i = 0; i < n; ++i) {
        const u32 b = a + i;
        const bool small = kind == 1 || kind == 3;
        const u64 x = Mix(Mix((u64(small ? b & ~3u : b) * 0x9E3779B97F4A7C15ull) ^ input->seed));
        v |= u64(small ? ((b & 3) ? 0 : u8(x %% 9)) : u8(x)) << (8 * i);
    }
    return v;
}
u64 Read(u32 a, u32 n) {
    if (++steps > most_steps) throw Unbounded{};
    Bytes& w = written[lifted_run ? 0 : 1];
    u64 v = 0; u32 missing = 0; bool fresh = false;
    for (u32 i = 0; i < n; ++i) {
        if (u16* p = w.Find(a + i)) { v |= u64(u8(*p)) << (8 * i); continue; }
        u16* p = base.Find(a + i);
        if (!p) { auto k = Fixed().find(a + i);
                  if (k != Fixed().end()) { v |= u64(k->second) << (8 * i); continue; } }
        if (!p) { missing |= 1u << i; fresh = true; continue; }
        if (!(*p & kRead)) { fresh = true; *p |= kRead; }
        v |= u64(u8(*p)) << (8 * i);
    }
    if (missing) {
        const u64 d = Default(a, n);
        for (u32 i = 0; i < n; ++i) if (missing >> i & 1) {
            base.Put(a + i, u16(u8(d >> (8 * i))) | kRead);
            v |= u64(u8(d >> (8 * i))) << (8 * i);
        }
    }
    if (lifted_run && events.size() < kMost && (fresh || !made[0].empty()))
        events.push_back({u8(fresh ? kMemory : kReread), u8(n), a, u32(made[0].size()), v});
    return v;
}
void Write(u32 a, u64 v, u32 n) {
    if (++steps > most_steps) throw Unbounded{};
    for (u32 i = 0; i < n; ++i) { written[lifted_run ? 0 : 1].Put(a + i, u8(v >> (8 * i))); Note(a + i, u8(v >> (8 * i))); }
}
void Leave(lifted::Context& c, u32 target) {
    auto& calls = made[lifted_run ? 0 : 1];
    if (calls.size() > 4096) throw Runaway{};
    const u32 index = u32(calls.size());
    CallMade m{target, noted ? note : 0xFFFFu, variadic, {}, {}};
    noted = variadic = false;
    for (int i = 0; i < 8; ++i) { m.a[i] = c.r[4 + i]; m.f[i] = c.f[12 + i]; }
    for (int i = 0; i < 8; ++i) {            // a byte: its value, | 0x100 if this form wrote it
        const u32 a = u32(c.r[4 + i]);
        if (!(MaskOf(target) >> i & 1) || !(a < entry_sp && a >= entry_sp - 0x40000u)) continue;
        Bytes& w = written[lifted_run ? 0 : 1];
        auto put = [&](u32 at) { u16* p = w.Find(at); m.frame[i].push_back(p ? u16(u8(*p) | 0x100) : u16(0)); };
        const Passed* p = PassedBy(target, i);
        if (p) for (int k = 0; k < p->count; ++k) put(a + p->offsets[k]);
        if (!p || !p->all) for (u32 k = 0; k < kMostPassed && a + k < entry_sp; ++k) put(a + k);
    }
    calls.push_back(m);
    const u64 h = Mix(input->seed ^ (u64(target) << 20) ^ (index * 0x9E3779B97F4A7C15ull));
    const Arity& callee = ArityOf(target);
    for (int r : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25})
        if (!(callee.kept >> r & 1)) c.r[r] = r == 2 || r == 3 ? lifted::Sx32(Mix(h + r)) : Mix(h + r);
    if (callee.wide) c.r[2] = Mix(h + 2);
    else if (!(callee.kept >> 2 & 1)) {
        if (input->kind >= 4) c.r[2] = lifted::Sx32(u64(pool[Mix(h) %% u64(pool_n)]));
        else if (input->kind & 1) c.r[2] = Mix(h + 2) %% 4;
    }
    c.hi = Mix(h + 40); c.lo = Mix(h + 41);
    for (int f = 0; f < 20; ++f) if (!(callee.kept >> (32 + f) & 1)) c.f[f] = generated::FloatMove(u32(Mix(h + 60 + f)));
    c.fcc = u32(h & 1);
    for (const Override& o : input->over) {
        if (o.call != index) continue;
        // A callee writes in the frame only through what it was given (as the lifted
        // form gives it), and never where a table is.
        if (o.poke && lifted_run) {
            o.done = !(o.at < 0x01F00000u && o.at >= 0x01EC0000u);
            if (!o.done && callee.mask != kUnknownArity)
                for (int i = 0; i < 8; ++i)
                    o.done = o.done || ((callee.mask >> i & 1) && o.at - u32(m.a[i]) < 0x40u);
            for (u32 i = 0; i < o.n; ++i) o.done = o.done && !Fixed().count(o.at + i);
        }
        if (o.poke && !o.done) continue;
        if (o.poke) for (u32 i = 0; i < o.n; ++i) { written[lifted_run ? 0 : 1].Put(o.at + i, u8(o.v >> (8 * i))); Note(o.at + i, u8(o.v >> (8 * i))); }
        else if (o.type == kResult && !(callee.kept >> 2 & 1)) c.r[2] = callee.wide ? o.v : lifted::Sx32(o.v);
        else if (o.type == kFloatResult && !(callee.kept >> 32 & 1)) c.f[0] = generated::FloatMove(u32(o.v));
    }
    if (lifted_run && events.size() < kMost) {
        if (!(callee.kept >> 2 & 1)) events.push_back({kResult, 4, target, index, c.r[2]});
        if (!(callee.kept >> 32 & 1)) events.push_back({kFloatResult, 4, target, index, c.f[0]});
    }
}
}

// ---- what the forms are compiled against
namespace generated {
u64 PortRead(u32 a, u32 n, bool is_signed) {
    if (!steer::on) return PortReadOrdinary(a, n, is_signed);
    const u64 v = steer::Read(a, n);
    if (!is_signed || n == 8) return v;
    const u32 shift = 64 - 8 * n;
    return u64(s64(v << shift) >> shift);
}
void PortWrite(u32 a, u64 v, u32 n) { if (steer::on) steer::Write(a, v, n); else PortWriteOrdinary(a, v, n); }
}
namespace decomp { namespace detail {
void NoteCall(u32 passed, bool variadic) {
    if (!steer::on) return NoteCallOrdinary(passed, variadic);
    steer::note = passed; steer::noted = true; steer::variadic = variadic;
}
} }
namespace lifted {
void Call(Context& c, u32 target) { if (steer::on) steer::Leave(c, target); else CallOrdinary(c, target); }
void TailCall(Context& c, u32 target, u32, u32) { Call(c, target); }
void Syscall(Context& c) { if (steer::on) c.r[2] = Mix(steer::input->seed ^ c.r[3]); else SyscallOrdinary(c); }
void Vcallms(Context& c, u32 address) {
    if (!steer::on) return VcallmsOrdinary(c, address);
    lifted::Context before = c;
    steer::Leave(c, 0xC0000000u | address);
    const u64 h = Mix(steer::input->seed ^ address ^ steer::made[steer::lifted_run ? 0 : 1].size());
    for (int i = 0; i < 32; ++i) { c.r[i] = before.r[i]; c.f[i] = before.f[i]; }
    c.hi = before.hi; c.lo = before.lo; c.fcc = before.fcc;
    for (int r = 1; r < 32; ++r) for (int lane = 0; lane < 4; ++lane) c.vf[r][lane] = u32(Mix(h + 4 * r + lane));
}
}

namespace cover {
constexpr int kPoints = %(points)d;
std::vector<u8> ordinary(kPoints + 1), finished(kPoints + 1), explored(kPoints + 1);
void Reach(int point, int group) {
    using namespace steer;
    if (point_run[point] != run_number) { point_run[point] = run_number; touched.push_back(point); }
    if (!on) return;
    if (keep_path && path.size() < 100000) path.push_back(point);
    if (group < 0) return;
    if (group_run[group] != run_number) {
        group_run[group] = run_number; group_visit[group] = u32(visits.size());
        visits.push_back({group, u32(events.size()), u32(compares.size())});
        visits.push_back({group, u32(events.size()), u32(compares.size())});
    } else visits[group_visit[group] + 1] = {group, u32(events.size()), u32(compares.size())};
}
void Compared(u64 l, u64 r, bool is_float) {
    using namespace steer;
    if (on && compares.size() < kMost) compares.push_back({l, r, is_float, u32(events.size())});
}
void Begin() { steer::touched.clear(); ++steer::run_number; }
void Commit() { if (!steer::on) for (int p : steer::touched) ordinary[p] = 1; }
}

namespace steer {
struct Known {                               // one function's steering data
    int first, last;                         // its points
    const s64* pool; int pool_n;
};
static const Known kKnown[] = {
%(known)s
};
// The points that make up each group (a branch's two sides, a table's targets).
static const int kGroups[][3] = {            // function, first point, how many
%(groups)s
    {-1, 0, 0}
};

struct Result { int status; lifted::Context c; };
int Caught(Fn f, lifted::Context* c) {
    try { f(*c); } catch (const Unbounded&) { return 2; } catch (...) { return 1; }
    return 0;
}
// A host fault (a table of the source's own indexed past its end) is a failure
// of the form that made it, not of the check.
int Guarded(Fn f, lifted::Context* c) {
    __try { return Caught(f, c); } __except (1) { return 3; }
}

u64 random_state = 1;
u32 R(u32 m) { random_state = random_state * 6364136223846793005ull + 1442695040888963407ull;
               return u32(Mix(random_state) >> 16) %% m; }

lifted::Context StartOf(const Input& in) {
    lifted::Context s{};
    for (int r = 1; r < 32; ++r)
        s.r[r] = in.kind == 2 || in.kind == 3 ? Mix(in.seed + r) %% 9
               : in.kind == 5 ? u64(pool[Mix(in.seed + r) %% u64(pool_n)]) : Mix(in.seed + r);
    s.r[29] = 0x01F00000u - (u32(in.seed) & 0xFF0);
    s.r[31] = 0x00100000u + (u32(in.seed >> 8) & 0x3FFFFCu);
    s.r[28] = 0x00480000u + (u32(in.seed >> 16) & 0xFFF0u);
    for (int f = 0; f < 32; ++f) s.f[f] = generated::FloatMove(u32(Mix(in.seed + 100 + f)));
    s.hi = Mix(in.seed + 200); s.lo = Mix(in.seed + 201);
    // VU0: VF0 is 0, 0, 0, 1; the others hold what earlier code left.
    for (int r = 1; r < 32; ++r)
        for (int lane = 0; lane < 4; ++lane) s.vf[r][lane] = u32(Mix(in.seed + 300 + 4 * r + lane));
    s.vf[0][3] = 0x3F800000u;
    for (const Override& o : in.over) {
        if (o.type == kRegister) s.r[o.at] = o.v;
        if (o.type == kFloatRegister) s.f[o.at] = generated::FloatMove(u32(o.v));
    }
    for (int r = 4; r < 12; ++r) s.r[r] = lifted::Sx32(s.r[r]);
    return s;
}

s64 budget = 4000;
Result RunForm(Fn f, const lifted::Context& start, bool plain) {
    Result r{0, start};
    r.c.budget = budget;
    lifted_run = plain; steps = 0; most_steps = plain ? 300000 : 700000;
    noted = variadic = false;
    written[plain ? 0 : 1].Clear(); made[plain ? 0 : 1].clear(); journal[plain ? 0 : 1].clear();
    r.status = Guarded(f, &r.c);
    return r;
}

std::string text;
void Say(const char* format, ...) {
    char line[1024]; va_list list; va_start(list, format);
    std::vsnprintf(line, sizeof line, format, list); va_end(list); text += line;
}

// Where the last comparison found its difference: a call and its argument, an address.
u64 where = 0;
bool upper = false;                         // an argument's upper half alone

bool Hidden(u32 a, u32 sp) { return a < sp && a >= sp - 0x40000u; }
// As decomp.py's Differ, its codes; `say` describes it.
int Compare2(const Pair& pair, const Result& a, const Result& b, u32 sp, bool say) {
    where = 0; upper = false;
    if (b.status) { if (say) Say("      the decompiled form ended with %%d\n", b.status); return 1; }
    const std::size_t n = std::min(made[0].size(), made[1].size());
    for (std::size_t i = 0; i < n; ++i) {
        const CallMade& x = made[0][i]; const CallMade& y = made[1][i];
        if (x.target != y.target) {
            where = x.target;
            if (say) Say("      call %%zu: lifted 0x%%08X, decompiled 0x%%08X\n", i, x.target, y.target);
            return 3;
        }
        const u32 live = MaskOf(x.target);
        const bool unknown = y.variadic || live == kUnknownArity;
        if (!unknown && (live & ~y.passed)) {
            if (say) Say("      call %%zu to 0x%%08X passes %%X; it reads %%X\n", i, x.target, y.passed, live);
            return 5;
        }
        const u32 mask = unknown ? y.passed : live;
        for (int k = 0; k < 8; ++k) {
            if ((mask >> k & 1) && x.a[k] != y.a[k]) {
                where = u64(x.target) << 8 | u64(k); upper = u32(x.a[k]) == u32(y.a[k]);
                if (say) Say("      call %%zu to 0x%%08X, integer argument %%d: lifted %%llX, decompiled %%llX\n", i,
                             x.target, k, (unsigned long long)x.a[k], (unsigned long long)y.a[k]);
                return 3;
            }
            if ((mask >> (8 + k) & 1) && x.f[k] != y.f[k]) {
                where = u64(x.target) << 8 | u64(k + 8);
                if (say) Say("      call %%zu to 0x%%08X, float argument %%d: lifted %%08X, decompiled %%08X\n", i,
                             x.target, k, x.f[k], y.f[k]);
                return 3;
            }
        }
    }
    // The bytes passed in the frame. Those the callee reads: the lifted form's must be
    // there. The rest, where its reads are not known: only what both wrote, unbroken
    // from the pointer on.
    for (std::size_t i = 0; i < n; ++i) for (int k = 0; k < 8; ++k) {
        const CallMade& x = made[0][i]; const CallMade& y = made[1][i];
        if (y.frame[k].size() != x.frame[k].size()) continue;
        const Passed* p = PassedBy(x.target, k);
        const std::size_t known = p ? std::size_t(p->count) : 0;
        for (std::size_t b = 0; b < x.frame[k].size(); ++b) {
            const u16 l = x.frame[k][b], d = y.frame[k][b];
            if (b >= known && !((l & d) & 0x100)) break;
            if (!(l & 0x100) || l == d) continue;
            const u32 offset = b < known ? p->offsets[b] : u32(b - known);
            where = u64(x.target) << 8 | u64(k);
            if (say) Say("      call %%zu to 0x%%08X, integer argument %%d points into the frame; byte %%X there: lifted %%02X, "
                         "decompiled %%s%%02X%%s\n", i, x.target, k, offset, u8(l), d & 0x100 ? "" : "never wrote it ", u8(d),
                         b < known ? "" : " (whether the callee reads it is not known)");
            return b < known ? 7 : 8;
        }
    }
    if (made[0].size() != made[1].size()) {
        if (say) {
            const auto& m = made[made[0].size() > n ? 0 : 1];
            Say("      calls made: lifted %%zu, decompiled %%zu; the first extra is to 0x%%08X\n",
                made[0].size(), made[1].size(), m[n].target);
        }
        return 3;
    }
    int shown = 0;
    for (int side = 0; side < 2; ++side) for (u32 at : written[side].used) {
        if (Hidden(at, sp)) continue;
        u16* x = written[0].Find(at); u16* y = written[1].Find(at);
        if (x && y && u8(*x) == u8(*y)) continue;
        if (!where && at >= 0x00100000u && at < 0x02000000u) where = at & ~15u;
        if (!say) return 2;
        if (side == 1 && x) continue;
        if (shown++ < 8) {
            Say("      wrote %%08X:", at);
            if (x) Say(" lifted %%02X,", u8(*x)); else Say(" lifted nothing,");
            if (y) Say(" decompiled %%02X\n", u8(*y)); else Say(" decompiled nothing\n");
        }
    }
    if (shown) return 2;
    const u64 v0 = a.c.r[2], w0 = b.c.r[2];
    bool same = true;
    switch (pair.returns) {
    case 1: same = u32(v0) == u32(w0); break;
    case 2: same = v0 == w0; break;
    case 3: same = a.c.f[0] == b.c.f[0]; break;
    case 4: same = v0 == w0 && a.c.r[3] == b.c.r[3]; break;
    }
    if (!same) {
        if (say) Say("      the result: lifted %%llX (float %%08X), decompiled %%llX (float %%08X)\n",
                     (unsigned long long)v0, a.c.f[0], (unsigned long long)w0, b.c.f[0]);
        return 4;
    }
    int what = 0;
    for (int r : {16, 17, 18, 19, 20, 21, 22, 23, 28, 29, 30, 31})
        if (!what && (a.c.r[r] != b.c.r[r] || a.c.rh[r] != b.c.rh[r])) what = 100 + r;
    for (int f = 20; f < 32; ++f) if (!what && a.c.f[f] != b.c.f[f]) what = 200 + f;
    for (int r = 1; r < 32; ++r) if (!what && (pair.relied >> r & 1) && a.c.r[r] != b.c.r[r]) what = 100 + r;
    for (int f = 0; f < 20; ++f) if (!what && (pair.relied >> (32 + f) & 1) && a.c.f[f] != b.c.f[f]) what = 200 + f;
    if (what && say) {
        const int n = what %% 100;
        if (what < 200) Say("      $%%d: lifted %%llX %%llX, decompiled %%llX %%llX\n", n, (unsigned long long)a.c.rh[n],
                            (unsigned long long)a.c.r[n], (unsigned long long)b.c.rh[n], (unsigned long long)b.c.r[n]);
        else Say("      $f%%d: lifted %%08X, decompiled %%08X\n", n, a.c.f[n], b.c.f[n]);
    }
    return what;
}

// What a callee, or one of its own callees, reads before it wrote it or stores to:
// through an argument (its index, the offset) or, as argument 8, at an address.
struct Uses { u32 target; int argument; u32 offset; };
static const Uses kUses[] = {
%(uses)s
    {0, 0, 0}
};
bool UsedBy(const CallMade& call, u32 at) {
    static const std::vector<std::pair<u64, u32>> all = [] {
        std::vector<std::pair<u64, u32>> v;
        for (const Uses& w : kUses) v.push_back({u64(w.target) << 8 | u64(w.argument), w.offset});
        std::sort(v.begin(), v.end());
        return v;
    }();
    auto uses = [&](int argument, u32 offset) {
        return std::binary_search(all.begin(), all.end(), std::make_pair(u64(call.target) << 8 | u64(argument), offset));
    };
    for (int i = 0; i < 8; ++i)
        if ((MaskOf(call.target) >> i & 1) && at - u32(call.a[i]) < 0x4000u && uses(i, at - u32(call.a[i]))) return true;
    return uses(8, at);
}
// Forms that end alike: whether the memory was alike at every call too. 9 where the
// callee uses a place that was not; else the first such place is a note (`late`).
struct Late { u32 call, target, at; int argument; bool ours; };
std::vector<Late> late;
int Order(bool say) {
    static std::unordered_map<u32, int> now[2];
    static std::unordered_map<u32, bool> apart;
    late.clear();
    if (made[0].empty() || (journal[0].empty() && journal[1].empty())) return 0;
    now[0].clear(); now[1].clear(); apart.clear();
    std::size_t at[2] = {0, 0};
    for (u32 call = 0; call < made[0].size(); ++call) {
        for (int side = 0; side < 2; ++side) for (; at[side] < journal[side].size() && journal[side][at[side]].calls <= call; ++at[side]) {
            const Wrote& w = journal[side][at[side]];
            now[side][w.at] = w.v; apart[w.at] = true;
        }
        const CallMade& m = made[0][call];
        for (auto i = apart.begin(); i != apart.end();) {
            const u32 a = i->first;
            u16* was = base.Find(a);
            auto value = [&](int side) { auto f = now[side].find(a); return f != now[side].end() ? f->second : was ? int(u8(*was)) : -1; };
            const int x = value(0), y = value(1);
            if (x == y) { i = apart.erase(i); continue; }
            ++i;
            if (UsedBy(m, a)) {
                int argument = 8; u32 offset = a;
                for (int k = 0; k < 8; ++k) if ((MaskOf(m.target) >> k & 1) && a - u32(m.a[k]) < offset && a - u32(m.a[k]) < 0x4000u) { argument = k; offset = a - u32(m.a[k]); }
                where = u64(m.target) << 20 ^ u64(argument) << 16 ^ offset;
                if (say) Say("      at call %%u, to 0x%%08X, which uses it, %%08X (argument %%d + %%X) holds %%X in the lifted form, %%X in the decompiled\n",
                             call, m.target, a, argument, offset, x, y);
                return 9;
            }
            if (late.size() < 4) {
                int argument = 8;
                for (int k = 0; k < 8; ++k) if ((MaskOf(m.target) >> k & 1) && a - u32(m.a[k]) < 0x2000u) { argument = k; break; }
                late.push_back({call, m.target, argument < 8 ? a - u32(m.a[argument]) : a, argument, now[1].count(a) && !now[0].count(a)});
            }
        }
    }
    return 0;
}

struct Ran { int status, what; bool v0, f0; };
// The lifted form first: what it reads is the memory.
Ran Run(const Pair& pair, const Input& in, bool compare, bool say = false) {
    input = &in;
    ++run_number; touched.clear(); events.clear(); compares.clear(); visits.clear(); path.clear();
    base.Clear();
    for (const Override& o : in.over) if (o.type == kMemory && !o.poke)
        for (u32 i = 0; i < o.n; ++i) if (!Fixed().count(o.at + i)) base.Put(o.at + i, u8(o.v >> (8 * i)));
    const lifted::Context start = StartOf(in);
    entry_sp = u32(start.r[29]);
    for (int r = 4; r < 12; ++r) events.push_back({kRegister, 4, u32(r), 0, start.r[r]});
    for (int f = 12; f < 16; ++f) events.push_back({kFloatRegister, 4, u32(f), 0, start.f[f]});
    const Result a = RunForm(pair.plain, start, true);
    Ran out{a.status, 0, false, false};
    if (a.status || !compare) return out;
    const Result b = RunForm(pair.decompiled, start, false);
    out.what = Compare2(pair, a, b, u32(start.r[29]), say);
    late.clear();
    if (!out.what) out.what = Order(say);
    if (!out.what && pair.returns == 0) {
        out.v0 = u32(a.c.r[2]) != u32(b.c.r[2]);
        out.f0 = a.c.f[0] != b.c.f[0];
    }
    return out;
}

struct Kept { Input in; std::vector<CallMade> calls; std::vector<Event> events; std::vector<Compare> compares; std::vector<Visit> visits; };

// What a callee, or one of its own callees, stores to: through an argument (its
// index, the offset) or, as argument 8, at an address (PassedReads).
struct Writes { u32 target; int argument; u32 offset; };
static const Writes kWrites[] = {
%(writes)s
    {0, 0, 0}
};
bool MayWrite(const CallMade& call, const Event& e) {
    static const std::vector<std::pair<u64, u32>> all = [] {
        std::vector<std::pair<u64, u32>> v;
        for (const Writes& w : kWrites) v.push_back({u64(w.target) << 8 | u64(w.argument), w.offset});
        std::sort(v.begin(), v.end());
        return v;
    }();
    auto stores = [&](int argument, u32 offset) {
        return std::binary_search(all.begin(), all.end(), std::make_pair(u64(call.target) << 8 | u64(argument), offset));
    };
    const bool frame = e.at < 0x01F00000u && e.at >= 0x01EC0000u;
    for (int i = 0; i < 8; ++i) {
        if (!(MaskOf(call.target) >> i & 1)) continue;
        const u32 offset = e.at - u32(call.a[i]);
        if (offset < 0x4000u && stores(i, offset)) return true;
        const Passed* p = PassedBy(call.target, i);
        if (frame && offset < 0x40u && (!p || !p->all)) return true;    // where it goes is not known
    }
    return stores(8, e.at);
}

const u32 kFloats[] = {0, 0x80000000, 0x3F800000, 0xBF800000, 0x3F000000, 0x40000000, 0x41200000, 0x42C80000,
                       0xC2C80000, 0x447A0000, 0x3DCCCCCD, 0x40490FDB, 0xC0490FDB, 0x461C4000, 0x00800000, 0x7F7FFFFF};

u64 Low(u64 v, u32 n) { return n >= 8 ? v : v & ((1ull << (8 * n)) - 1); }

// One override more: something read before `visit`, given another value.
void Mutate(Input& in, const Kept& from, const Visit* visit, bool pokes) {
    const std::size_t seen = visit ? std::min<std::size_t>(visit->events, from.events.size()) : from.events.size();
    const std::size_t compared = visit ? std::min<std::size_t>(visit->compares, from.compares.size()) : from.compares.size();
    if (!seen) return;
    const Event* e = nullptr;
    const Compare* c = nullptr;
    if (compared && R(100) < 65) {
        std::size_t back = 0;
        while (back + 1 < compared && back < 12 && R(5) < 2) ++back;
        c = &from.compares[compared - 1 - back];
    }
    bool matched_left = true;
    if (c && R(10) < 7) {                    // what was read that is an operand
        const Event* found[8]; bool left[8]; int n = 0;
        for (std::size_t i = seen; i-- > 0 && n < 8;) {
            const Event& x = from.events[i];
            if (Low(x.v, x.n) == Low(c->l, x.n)) { left[n] = true; found[n++] = &x; }
            else if (Low(x.v, x.n) == Low(c->r, x.n)) { left[n] = false; found[n++] = &x; }
        }
        if (n) { const int k = R(3) ? 0 : int(R(u32(n))); e = found[k]; matched_left = left[k]; }
    }
    const bool matched = e != nullptr;
    if (!e) {
        std::size_t i = R(u32(seen));
        if (R(10) < 6) { i = 0; while (i + 1 < seen && i < 40 && R(6)) ++i; i = seen - 1 - i; }
        e = &from.events[i];
    }
    if (e->type == kReread && !pokes) return;
    u64 v = 0;
    const u32 way = R(100);
    const s64 nudge = R(2) ? 0 : R(2) ? 1 : -1;
    const Event& other = from.events[R(u32(seen))];
    if (c && matched && way < 75) v = (matched_left ? c->r : c->l) + nudge;
    else if (c && way < 35) {
        if (c->is_float) v = (R(2) ? c->l : c->r) + nudge;
        else if (R(3) == 0) v = (R(2) ? c->l : c->r) + nudge;
        else v = e->v + u64((s64(c->r - c->l) >> (R(2) ? 0 : R(9))) + nudge) * (R(8) ? 1 : ~0ull);
    }
    else if (way < 55) v = u64(pool[R(u32(pool_n))]);
    else if (way < 63) { const u64 k = u64(pool[R(u32(pool_n))]); const u32 m = R(3); v = m == 0 ? e->v ^ k : m == 1 ? e->v | k : e->v & ~k; }
    else if (way < 70) v = e->v ^ (1ull << R(8u * std::min<u32>(e->n, 4)));
    else if (way < 78) v = other.v + nudge;
    else if (way < 90) v = R(R(2) ? 20 : 130);
    else if (way < 95) v = kFloats[R(sizeof kFloats / sizeof kFloats[0])];
    else v = Mix(random_state);
    if (u32(v) >= 0x01EC0000u && u32(v) < 0x01F00000u) return;      // nobody points into a frame to come
    Override o{e->type, false, e->n, e->at, 0xFFFFFFFFu, v};
    if (e->type == kResult || e->type == kFloatResult) { o.call = e->call; o.at = e->at; }
    else if (e->type == kReread || (pokes && e->type == kMemory && e->call && R(8) == 0)) {
        // One of the calls before it that may have written there, a late one mostly.
        const u32 calls = std::min(e->call, u32(from.calls.size()));
        u32 found[16]; u32 n = 0;
        for (u32 k = calls; k-- > 0 && n < 16;) if (MayWrite(from.calls[k], *e)) found[n++] = k;
        if (n) { o.type = kMemory; o.poke = true; o.call = found[R(2) ? 0 : R(n)]; }
        else if (e->type == kReread) return;
    }
    for (Override& x : in.over) if (x.type == o.type && x.poke == o.poke && x.at == o.at && x.call == o.call) { x = o; return; }
    if (in.over.size() < 60) in.over.push_back(o);
}

// The case just run with every structure it reached through a pointer moved to a
// place of its own, contents and all: random pointers put structures on top of
// each other, or of the program's globals, and what differs only then is nothing
// the game does. Pointers that were equal stay equal.
// `left`: whether some pointer still led to where it was.
Input Apart(const Input& in, bool& left) {
    constexpr u32 kReach = 0x2000;
    std::vector<u32> places;                 // what was accessed
    for (const Event& e : events) if (e.type == kMemory || e.type == kReread) places.push_back(e.at);
    for (u32 a : written[0].used) places.push_back(a);
    std::sort(places.begin(), places.end());
    auto reached = [&](u32 v) {
        auto f = std::lower_bound(places.begin(), places.end(), v);
        if (f == places.end()) f = places.begin();      // past the last address, the first
        return f != places.end() && *f - v < kReach;
    };
    std::vector<u32> pointers;
    for (const Event& e : events)
        if (e.n == 4 && (e.type == kMemory || e.type == kRegister || e.type == kResult) && reached(u32(e.v)) &&
            !(u32(e.v) >= 0x01EC0000u && u32(e.v) < 0x01F00000u))
            pointers.push_back(u32(e.v));
    std::sort(pointers.begin(), pointers.end());
    pointers.erase(std::unique(pointers.begin(), pointers.end()), pointers.end());
    left = false;
    for (u32 v : pointers) left = left || v < 0x02000000u || v >= 0x02000000u + 0x10000u * 4096u;
    auto moved = [&](u32 a) {                // an address, where its structure went
        auto f = std::upper_bound(pointers.begin(), pointers.end(), a);
        if (pointers.empty()) return a;
        if (f == pointers.begin()) f = pointers.end();
        --f;
        return a - *f < kReach ? 0x02000000u + u32(f - pointers.begin()) * 0x10000u + (*f & 15) + (a - *f) : a;
    };
    auto value = [&](const Event& e) {
        const bool pointer = e.n == 4 && std::binary_search(pointers.begin(), pointers.end(), u32(e.v));
        return pointer ? u64(moved(u32(e.v))) : e.v;
    };
    Input out{in.seed, in.kind, {}};
    for (const Event& e : events) {
        if (e.type == kReread) continue;
        const bool memory = e.type == kMemory;
        out.over.push_back({e.type, false, e.n, memory ? moved(e.at) : e.at,
                            e.type == kResult || e.type == kFloatResult ? e.call : 0xFFFFFFFFu, value(e)});
    }
    for (const Override& o : in.over) if (o.poke) { out.over.push_back(o); out.over.back().at = moved(o.at); }
    return out;
}

void Describe(const Input& in) {
    static const char* const names[] = {"memory", "$", "$f", "result", "float result", "?"};
    Say("      case: seed %%llX, kind %%d\n", (unsigned long long)in.seed, in.kind);
    for (const Override& o : in.over) {
        if (o.poke) Say("        call %%u writes %%08X = %%llX (%%d bytes)\n", o.call, o.at, (unsigned long long)Low(o.v, o.n), o.n);
        else if (o.type == kMemory) Say("        memory %%08X = %%llX (%%d bytes)\n", o.at, (unsigned long long)Low(o.v, o.n), o.n);
        else if (o.type == kResult || o.type == kFloatResult)
            Say("        call %%u (0x%%08X) %%s %%llX\n", o.call, o.at, names[o.type], (unsigned long long)Low(o.v, 4));
        else Say("        %%s%%u = %%llX\n", names[o.type], o.at, (unsigned long long)Low(o.v, 4));
    }
}
}

extern "C" __declspec(dllexport) void cover_begin() {
    steer::point_run.assign(cover::kPoints + 1, 0);
    steer::group_run.assign(cover::kPoints + 1, 0);
    steer::group_visit.assign(cover::kPoints + 1, 0);
}
extern "C" __declspec(dllexport) const unsigned char* cover_points(int which) {
    return (which == 0 ? cover::ordinary : which == 1 ? cover::finished : cover::explored).data();
}
extern "C" __declspec(dllexport) const char* cover_text() { return steer::text.c_str(); }

/* Steers function i; numbers[]: cases, compared, void functions' $v0 and $f0
   that differed, how many differences, the case that last reached something. */
extern "C" __declspec(dllexport) void cover_steer(int i, int patience, double seconds, long long* numbers) {
    using namespace steer;
    const Pair& pair = kPairs[i];
    const Known& known = kKnown[i];
    pool = known.pool; pool_n = known.pool_n;
    text.clear(); budget = 4000;
    random_state = Mix(u64(pair.address) * 104729 + 12345);
    std::vector<Kept> kept;
    struct Group { int first, count; std::vector<int> from; long long tries; };
    std::vector<Group> groups;
    std::unordered_map<int, int> group_of;
    for (int g = 0; kGroups[g][0] >= 0; ++g) if (kGroups[g][0] == i) {
        group_of[kGroups[g][1]] = int(groups.size());
        groups.push_back({kGroups[g][1], kGroups[g][2], {}, 0});
    }
    long long cases = 0, compared = 0, last_new = 0, v0 = 0, f0 = 0;
    int differences = 0, poked_differences = 0; bool pokes = true;
    std::vector<std::string> told; int tellings = 0;
    std::vector<Late> order;
    const auto started = std::chrono::steady_clock::now();
    auto spent = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(); };
    on = true;
    auto wanted = [&](const Group& g) {
        bool some = false, all = true;
        for (int p = g.first; p < g.first + g.count; ++p) { some = some || cover::explored[p]; all = all && cover::finished[p]; }
        return some && !all;
    };
    auto keep = [&](const Input& in) {
        kept.push_back({in, made[0], events, compares, visits});
        for (std::size_t v = 0; v < visits.size(); v += 2) {
            Group& g = groups[group_of[visits[v].group]];
            if (g.from.size() < 16) g.from.push_back(int(kept.size()) - 1);
            else g.from[R(16)] = int(kept.size()) - 1;
        }
    };
    auto tell = [&](Input in, int what) {
        // As few overrides as still show a difference; without a callee's writes if it can be.
        for (int round = 0; round < 3; ++round)
            for (std::size_t k = in.over.size(); k-- > 0;) {
                Input less = in; less.over.erase(less.over.begin() + k);
                if (Run(pair, less, true).what) in = less;
            }
        bool poked = false;
        for (const Override& o : in.over) poked = poked || o.poke;
        keep_path = true;
        const std::size_t at = text.size();
        what = Run(pair, in, true).what;
        if (poked && ++poked_differences >= 60) pokes = false;
        const u64 here = where;
        const bool half = upper;
        bool small = true, left = true, same_way = true;
        const std::vector<int> way = path;
        Input apart = in;
        for (int round = 0; round < 4 && left; ++round) {
            apart = Apart(apart, left);
            if (left && Run(pair, apart, true).what != what) { same_way = path == way; break; }
            if (!left) small = false;
        }
        where = here; upper = half;
        const std::string key = std::to_string(what) + (poked ? "p" : "") + (small ? "s" : "") + std::to_string(where);
        for (auto& t : told) if (t == key) { keep_path = false; return; }
        told.push_back(key);
        ++differences;
        Say("DIFFERENCE %%d%%s%%s%%s\n", what, poked ? " (only if a callee writes there)" : "",
            !small ? "" : same_way ? " (only with structures on top of each other)" : " (apart, its structures lead elsewhere)",
            upper ? " (an argument's upper half alone)" : "");
        Run(pair, in, true, true);
        Describe(in);
        Say("PATH");
        const std::size_t from = path.size() > 60 ? path.size() - 60 : 0;
        for (std::size_t k = from; k < path.size(); ++k) Say(" %%d", path[k]);
        Say("\n");
        keep_path = false;
        (void)at;
    };
    auto one = [&](const Input& in) {
        ++cases;
        const Ran r = Run(pair, in, true);
        bool fresh = false;
        for (int p : touched) {
            if (!cover::explored[p]) { cover::explored[p] = 1; fresh = true; }
            if (!r.status && !cover::finished[p]) { cover::finished[p] = 1; fresh = true; }
        }
        if (fresh) last_new = cases;
        if (fresh || kept.size() < 24) keep(in);
        else if (R(64) == 0) {                      // others that come to an open branch
            for (std::size_t v = 0; v < visits.size(); v += 2)
                if (kept.size() < 3000 && wanted(groups[group_of[visits[v].group]])) { keep(in); break; }
        }
        if (r.status) return;
        ++compared; v0 += r.v0; f0 += r.f0;
        for (const Late& l : late) {
            if (order.size() >= 12) break;
            if (l.argument == 8 && !(l.at >= 0x00100000u && l.at < 0x01EC0000u)) continue;     // somewhere by chance
            bool known = false;
            for (const Late& o : order) known = known || (o.target == l.target && o.argument == l.argument && (o.at & ~3u) == (l.at & ~3u));
            if (!known) order.push_back(l);
        }
        if (r.what && differences < 8 && tellings++ < 400) tell(in, r.what);
    };
    const int openers = 900;
    for (int k = 0; k < openers; ++k) {
        Input in{Mix(u64(pair.address) * 7919 + 1000003ull * u64(k + 1)), k %% 6, {}};
        one(in);
        if (k == 299 && compared < 30) budget *= 64;    // long loops by design
        if ((k & 15) == 0 && spent() > seconds / 2) break;
    }
    std::vector<int> open;
    for (long long k = 0; ; ++k) {
        if ((k & 15) == 0 && spent() > seconds) break;
        if ((k & 255) == 0 || cases == last_new) {
            open.clear();
            for (std::size_t g = 0; g < groups.size(); ++g)
                if (wanted(groups[g]) && !groups[g].from.empty()) open.push_back(int(g));
        }
        // Everything reached: a third of the patience more, for the values.
        if (cases - last_new > (open.empty() ? patience / 3 : patience)) break;
        const Kept* from = nullptr; const Visit* visit = nullptr;
        if (!open.empty() && R(100) < 88) {
            int g = open[R(u32(open.size()))];
            const int h = open[R(u32(open.size()))];
            if (groups[h].tries < groups[g].tries) g = h;
            ++groups[g].tries;
            from = &kept[groups[g].from[R(u32(groups[g].from.size()))]];
            for (std::size_t v = 0; v < from->visits.size(); v += 2)
                if (from->visits[v].group == groups[g].first) visit = &from->visits[v + R(2)];
        } else from = &kept[R(u32(kept.size()))];
        Input in = from->in;
        for (int n = R(10) < 6 ? 1 : R(10) < 9 ? 2 + int(R(2)) : 6; n > 0; --n) Mutate(in, *from, visit, pokes);
        if (R(40) == 0) in.kind = int(R(6));
        if (R(20) == 0 && !in.over.empty()) in.over.erase(in.over.begin() + R(u32(in.over.size())));
        one(in);
    }
    on = false;
    for (const Late& l : order) {
        Say("ORDER call to 0x%%08X: ", l.target);
        if (l.argument < 8) Say("argument %%d + %%X", l.argument, l.at); else Say("%%08X", l.at);
        Say(" written %%s it in the decompiled form alone\n", l.ours ? "before" : "not yet, or otherwise,");
    }
    numbers[0] = cases; numbers[1] = compared; numbers[2] = v0; numbers[3] = f0;
    numbers[4] = differences; numbers[5] = last_new;
}
'''


def _driver(addresses, returns, arity, constants, pools, wide_pools, points, spans, groups, writes, passed, tables, uses) -> str:
    """decomp.py's harness, its data as against_lifted writes it, and the steering."""
    kept, wide = getattr(arity, "kept", {}), getattr(arity, "wide", ())
    relied = getattr(arity, "relied", {})
    row = lambda name, values: "static const s64 %s[] = {%s};" % (name, ", ".join("%dll" % v for v in values))
    declarations = "\n".join("void P_%08X(lifted::Context& c);\nvoid F_%08X(lifted::Context& c);\n%s\n%s"
                             % (a, a, row("kPool_%08X" % a, pools[a]), row("kWide_%08X" % a, wide_pools[a]))
                             for a in addresses)
    pairs = "\n".join("    {0x%08Xu, P_%08X, F_%08X, %d, kPool_%08X, int(sizeof kPool_%08X / 8), 0x%Xull},"
                      % (a, a, a, returns[a], a, a, relied.get(a, 0)) for a in addresses)
    table = "\n".join("    {0x%08Xu, 0x%Xu, 0x%Xull, %s}," % (t, m, kept.get(t, 0), "true" if t in wide else "false")
                      for t, m in sorted(arity.items())) or "    {0u, 0xFFFFu, 0ull, false},"
    words = "\n".join("    {0x%08Xu, 0x%08Xu}," % (a, w) for a, w in sorted(constants.items()))
    ordinary = decomp.HARNESS % {"declarations": declarations, "pairs": pairs, "arity": table,
                                 "constants": words or "    {0u, 0u},"}
    known = "\n".join("    {%d, %d, kWide_%08X, int(sizeof kWide_%08X / 8)}," % (*spans[a], a, a) for a in addresses)
    steering = STEER % {"points": points, "known": known,
                        "passed_offsets": "\n".join("static const u16 kPassed_%08X_%d[] = {%s};" % (
                            t, i, ", ".join(map(str, sorted(o) or [0]))) for (t, i), (o, _all) in sorted(passed.items())),
                        "passed": "\n".join("    {0x%08Xu, %d, %s, kPassed_%08X_%d, %d}," % (
                            t, i, "true" if whole else "false", t, i, len(o))
                            for (t, i), (o, whole) in sorted(passed.items())),
                        "tables": "\n".join("    {0x%08Xu, 0x%08Xu}," % w for w in sorted(tables.items())),
                        "uses": "\n".join("    {0x%08Xu, %d, 0x%Xu}," % w for w in sorted(uses)),
                        "writes": "\n".join("    {0x%08Xu, %d, 0x%Xu}," % w for w in sorted(writes)),
                        "groups": "\n".join("    {%d, %d, %d}," % g for g in groups)}
    includes = "".join("#include <%s>\n" % n for n in ("chrono", "cstdio", "cstring", "unordered_map", "vector"))
    return ('#include "cover.h"\n' + includes +
            "".join("#define %s %sOrdinary\n" % (n, n) for n in RENAMED) + ordinary +
            "".join("#undef %s\n" % n for n in RENAMED) + steering)


def _what(code: int) -> str:
    if code in (7, 8):
        return "what is in the frame where a call's argument points"
    if code == 9:
        return "what a callee uses, when it is called"
    return decomp._what(code)


def examine(plain: dict, files: list, returns: dict, arity, work: str, constants=None, pools=None,
            cases: int = decomp.CASES, steered: int = STEERED, seconds: float = SECONDS, progress=None, writes=(),
            passed=None, tables=None, uses=()) -> dict:
    """{address: outcome} for the functions of `returns`: `plain` their lifted
    forms, `files` the decompiled sources (decomp.against_lifted's arguments),
    `writes` what callees store to ([(target, argument or 8, offset or address)]), `passed`
    what callees read through their arguments ({(target, argument): (offsets,
    whether that is all)}, PassedReads), `tables` {address: word} of the image's
    tables of functions, `uses` what callees read or store to (as `writes`): a place
    of these written before a call in one form and after it in the other differs."""
    work = os.path.abspath(work)
    os.makedirs(work, exist_ok=True)
    constants, pools = constants or {}, pools or {}
    addresses = sorted(returns)
    points, spans, groups, bodies = [], {}, [], []
    for index, address in enumerate(addresses):
        first = len(points)
        text, own = instrument(plain[address], first, constants.values())
        k = 0
        while k < len(own):
            kind, number = own[k][0], own[k][1]
            count = 1
            if kind == "branch":
                count = 2
            elif kind == "jump":
                while k + count < len(own) and own[k + count][:2] == (kind, number):
                    count += 1
            if kind != "call":
                groups.append((index, first + k, count))
            k += count
        points += own
        spans[address] = (first, len(points))
        bodies.append("namespace n_%08X {\n%s}\nvoid P_%08X(lifted::Context& c) { cover::Begin(); n_%08X::F_%08X(c); "
                      "cover::Commit(); }\n" % (address, text, address, address, address))
    wide_pools = {a: constants_of(plain[a]) for a in addresses}
    pools = {a: tuple(pools.get(a, (0, 1, -1))) for a in addresses}
    preamble = '#include "cover.h"\nusing namespace generated;\nusing namespace lifted;\n'
    texts = [_driver(addresses, returns, arity, constants, pools, wide_pools, len(points), spans, groups, writes, passed or {}, tables or {}, uses)]
    # Each in a namespace of its own: the decompiled forms have the names outside.
    texts.append(preamble + "\n".join(bodies))
    texts += ["#define PS2RT_DECOMP_NOTE\n" + decomp.verification_text(t) for t in files]
    with open(os.path.join(work, "cover.h"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(HEADER)
    paths = []
    for number, text in enumerate(texts):
        path = os.path.join(work, "cover_%03d.cpp" % number)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        paths.append(path)
    started = time.time()
    library = ctypes.CDLL(equivalence._build(paths, work))
    print("  built in %.0fs" % (time.time() - started), flush=True)
    integers, longs = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_longlong)
    library.decomp_run.argtypes = [ctypes.c_int, ctypes.c_double, longs, integers, integers, integers,
                                   ctypes.c_int, ctypes.c_int]
    library.decomp_set_budget.argtypes = [ctypes.c_longlong]
    library.cover_points.restype = ctypes.POINTER(ctypes.c_ubyte)
    library.cover_points.argtypes = [ctypes.c_int]
    library.cover_text.restype = ctypes.c_char_p
    library.cover_steer.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, longs]
    library.cover_begin()
    count = len(addresses)
    first = (ctypes.c_longlong * count)()
    ran, compared, ticks = ((ctypes.c_int * count)() for _ in range(3))
    outcomes = {}
    for i, address in enumerate(addresses):
        low, high = spans[address]
        started = time.time()
        library.decomp_run(cases, decomp.SECONDS, first, ran, compared, ticks, i, i + 1)
        if first[i] < 0 and compared[i] < decomp.MIN_NATIVE:
            library.decomp_set_budget(decomp.LOOP_BUDGET * decomp.LONG_BUDGET_FACTOR)
            library.decomp_run(cases, decomp.SECONDS, first, ran, compared, ticks, i, i + 1)
            library.decomp_set_budget(decomp.LOOP_BUDGET)
        numbers = (ctypes.c_longlong * 6)()
        library.cover_steer(i, steered, seconds, numbers)
        ordinary, finished, explored = (library.cover_points(k) for k in range(3))
        wanted = [p for p in range(low, high) if points[p][0] != "trap"]
        name = lambda p: "%d %s: %s" % (points[p][1], points[p][2] or "call", points[p][3])
        differences, order = [], []
        for line in library.cover_text().decode("utf-8", "replace").splitlines():
            if line.startswith("DIFFERENCE"):
                differences.append(["%s: %s" % (_what(int(line.split()[1])), line)])
            elif line.startswith("ORDER "):
                order.append(line[6:])
            elif line.startswith("PATH"):
                differences[-1].append("      path (lines of the lifted form): " + " ".join(
                    "%d%s" % (points[p][1], {"taken": "+", "not taken": "-"}.get(points[p][2], ""))
                    for p in map(int, line.split()[1:])))
            else:
                differences[-1].append(line)
        outcomes[address] = {
            "points": len(wanted),
            "ordinary": sum(ordinary[p] for p in wanted),
            "either": sum(1 for p in wanted if ordinary[p] or finished[p]),
            "ordinary_missed": [name(p) for p in wanted if not ordinary[p]],
            "missed": [name(p) + (" (only in cases that do not end)" if explored[p] else "")
                       for p in wanted if not (ordinary[p] or finished[p])],
            "ordinary_difference": decomp._what(first[i] % 1000) if first[i] >= 0 else "",
            "cases": numbers[0], "compared": numbers[1],
            "v0_differs": numbers[2], "f0_differs": numbers[3],
            "differences": ["\n".join(d) for d in differences], "order": order,
            "seconds": round(time.time() - started, 1)}
        if progress:
            progress(address, outcomes[address])
    return outcomes


# sb, sh, swl, sw, sdl, sdr, swr, swc1, sqc2, sd, sq: the bytes each writes.
_STORES = {0x28: 1, 0x29: 2, 0x2A: 4, 0x2B: 4, 0x2C: 8, 0x2D: 8, 0x2E: 4, 0x39: 4, 0x3E: 16, 0x3F: 8, 0x1F: 16}


def function_tables(forms, read, functions, reach: int = 0x800) -> dict:
    """{address: word} of the words that are a function's address, near the
    addresses the lifted `forms` name: where they may call through a table."""
    near = set()
    for form in forms:
        for value in constants_of(form):
            if value >= 0x10000:            # an address named whole, or its parts
                near.add(value & ~3)
        for high in {int(h, 16) for h in re.findall(r"\b0x([0-9A-Fa-f]{1,4}0000)ull", form)}:
            for low in {int(w, 16) for w in re.findall(r"\+ 0x([0-9A-Fa-f]{1,8})u\b", form)}:
                near.add(high + low & 0xFFFFFFFC)
    found = {}
    for start in sorted(near):
        try:
            words = struct.unpack("<%dI" % (reach // 4), bytes(read(start, reach)))
        except Exception:                   # past the memory there is
            continue
        gap = 0
        for i, word in enumerate(words):
            if word in functions:
                found[start + 4 * i] = word
                gap = 0
            else:
                gap += 1
                if gap > 8:                 # that was the table, or there was none
                    break
    return found


# lb, lbu, lh, lhu, lw, lwu, lwc1, ld, lq, lqc2: the bytes each reads; and the pairs
# of an unaligned load or store, which cover a word or a doubleword together.
_LOADS = {0x20: 1, 0x24: 1, 0x21: 2, 0x25: 2, 0x23: 4, 0x27: 4, 0x31: 4, 0x37: 8, 0x1E: 16, 0x36: 16,
          0x22: 4, 0x26: 4, 0x1A: 8, 0x1B: 8}
_LEFT = (0x22, 0x2A, 0x1A, 0x2C)        # lwl, swl, ldl, sdl: named by their last byte


class PassedReads:
    """What functions read through their pointer arguments: summary(address) is
    {argument: (offsets read before the function wrote them, offsets surely written
    when it returns, whether the reads are all of them, offsets it may store to)},
    and under 8 the addresses it reads and stores to by themselves. Followed through copies of
    the pointer, its stack slots, and the calls it is passed on to; a pointer that is
    indexed, stored elsewhere or passed through a pointer is not (its reads are then
    not all). The code is followed from the entry, wherever its branches lead."""

    MOST = 6000                         # instructions followed in one function

    def __init__(self, read) -> None:
        self.read, self.known = read, {}

    def summary(self, entry: int) -> dict:
        if entry not in self.known:
            self.known[entry] = {i: (frozenset(), frozenset(), False, frozenset()) for i in range(9)}     # while it recurses
            self.known[entry] = self._follow(entry)
        return self.known[entry]

    def _decode(self, address: int):
        try:
            return DISASM.decode(struct.unpack("<I", bytes(self.read(address, 4)))[0], address)
        except Exception:               # outside the memory there is
            return None

    def _follow(self, entry: int) -> dict:
        reads, stores = {i: set() for i in range(9)}, {i: set() for i in range(9)}
        partial, exits = set(), []
        # A state: {register or ("slot", offset): (argument, offset)} - argument 8 and
        # an address: a constant -, the stack
        # pointer's own move, and what was surely written, per argument.
        states = {}
        todo = [(entry, ({4 + i: (i, 0) for i in range(8)}, 0, (frozenset(),) * 9))]
        steps = 0

        def go(address, state):
            old = states.get(address)
            if old is not None:
                held, sp, wrote = state
                # Moved on by a loop: what it reads from its second round on is not followed.
                partial.update(v[0] for k, v in old[0].items() if k in held and held[k][0] == v[0] and held[k] != v)
                state = ({k: v for k, v in old[0].items() if held.get(k) == v},
                         old[1] if old[1] == sp else None,
                         tuple(a & b for a, b in zip(old[2], wrote)))
                if state == old:
                    return
            states[address] = state
            todo.append((address, state))

        def step(ins, state):
            """One instruction that is no jump."""
            held, sp, wrote = dict(state[0]), state[1], list(state[2])
            op, rs, rt = ins.raw >> 26, ins.raw >> 21 & 31, ins.raw >> 16 & 31
            imm = (ins.raw & 0xFFFF) - (ins.raw << 1 & 0x10000)
            size = _LOADS.get(op) or _STORES.get(op)
            written = _written_register(ins)
            if size:
                low = imm - size + 1 if op in _LEFT else imm
                span = range(low, low + size)
                pointer = held.get(rs)
                if op in _STORES:
                    if op not in (0x39, 0x3E) and rt in held:       # the pointer itself stored
                        if rs == 29 and sp is not None:
                            held["slot", sp + imm] = held[rt]
                        else:
                            partial.add(held[rt][0])
                    elif rs == 29 and sp is not None:
                        held.pop(("slot", sp + imm), None)
                    if pointer:
                        stores[pointer[0]].update(pointer[1] + b for b in span)
                        wrote[pointer[0]] = wrote[pointer[0]] | {pointer[1] + b for b in span}
                    return held, sp, tuple(wrote)
                if pointer:
                    reads[pointer[0]].update({pointer[1] + b for b in span} - wrote[pointer[0]])
                if written is not None:
                    slot = held.get(("slot", sp + imm)) if rs == 29 and sp is not None else None
                    held.pop(written, None)
                    if slot and size >= 4:
                        held[written] = slot
                return held, sp, tuple(wrote)
            if written is None:
                return held, sp, tuple(wrote)
            copy = None
            if op == 0x0F:                                          # lui
                copy = (8, (ins.raw & 0xFFFF) << 16)
            elif op == 0x0D and rs in held and held[rs][0] == 8:    # ori
                copy = (8, held[rs][1] | ins.raw & 0xFFFF)
            elif op in (0x09, 0x19, 0x08, 0x18):                      # addiu, daddiu
                if rs == 29 and rt == 29:
                    return held, None if sp is None else sp + imm, tuple(wrote)
                if rs in held:
                    copy = (held[rs][0], held[rs][1] + imm)
            elif op == 0 and ins.raw & 63 in (0x20, 0x21, 0x25, 0x2C, 0x2D) and 0 in (rs, rt):   # a move
                copy = held.get(rs or rt)
            elif ins.mnemonic not in ("slt", "sltu", "slti", "sltiu"):
                partial.update(held[r][0] for r in _read_registers(ins) if r in held)
            if written == 29:
                sp = None
            held.pop(written, None)
            if copy:
                held[written] = copy
            return held, sp, tuple(wrote)

        def call(target, state):
            """The state after a call; None for a target not known."""
            held, sp, wrote = dict(state[0]), state[1], list(state[2])
            theirs = self.summary(target) if target is not None else {}
            stores[8] |= theirs[8][3] if theirs else set()
            reads[8] |= theirs[8][0] - wrote[8] if theirs else set()
            for i in range(8):
                if 4 + i in held:
                    argument, offset = held[4 + i]
                    read, left, whole, stored = theirs.get(i, (frozenset(), frozenset(), False, ()))
                    stores[argument].update(offset + b for b in stored)
                    reads[argument].update({offset + b for b in read} - wrote[argument])
                    if not whole:
                        partial.add(argument)
                    wrote[argument] = wrote[argument] | {offset + b for b in left}
            for r in (*range(1, 16), 24, 25):
                held.pop(r, None)
            return held, sp, tuple(wrote)

        states[entry] = todo[0][1]
        while todo:
            address, state = todo.pop(0)    # the shortest way first: a loop's first round before what its end leaves
            steps += 1
            ins = self._decode(address) if steps < self.MOST else None
            if ins is None:
                partial.update(range(8))
                break
            if not ins.has_delay_slot:
                go(address + 4, step(ins, state))
                continue
            slot = self._decode(address + 4)
            if slot is None or slot.has_delay_slot:
                partial.update(range(8))
                break
            after = step(slot, state)
            if ins.is_call:
                go(address + 8, call(ins.target if ins.mnemonic == "jal" else None, after))
            elif ins.is_return:
                exits.append(after[2])
            elif ins.is_branch:
                go(ins.target, after)
                go(address + 8, state if ins.is_likely else after)
            elif ins.mnemonic in ("j", "b"):
                # Out of the function (a tail call) or on in it: followed all the same.
                go(ins.target, after)
            else:                                                   # a computed jump
                partial.update(range(8))
                exits.append((frozenset(),) * 9)
        surely = [frozenset.intersection(*(e[i] for e in exits)) if exits else frozenset() for i in range(8)]
        found = {i: (frozenset(b for b in reads[i] if 0 <= b < 0x4000), surely[i], i not in partial,
                     frozenset(b for b in stores[i] if 0 <= b < 0x4000)) for i in range(8)}
        found[8] = (frozenset(a & 0xFFFFFFFF for a in reads[8]), frozenset(), False, frozenset(a & 0xFFFFFFFF for a in stores[8]))
        return found


# ---- a game's files ---------------------------------------------------------------

def check_file(game, path: str, args) -> dict:
    """One source file's outcomes, from the game's image and analysis."""
    source = next(s for s in decomp.read_sources(os.path.dirname(path))
                  if os.path.basename(s[0]) == os.path.basename(path))
    _path, text, entries = source
    if args.only:
        entries = [e for e in entries if e[0] in args.only]
    cppcheck.EXTRA_INCLUDES[:] = [g.path(os.path.join("decomp", "include"))
                                  for g in (game, game.base) if g is not None]
    database = game.load_database()
    elf = game.load_elf()
    section = elf.exec_sections[0]
    image = elf.section_data(section)
    lift.use_sections(lift_tool._other_sections(elf, section))
    lift.use_function_starts(f["addr"] for f in database["functions"])
    by_address = {f["addr"]: f for f in database["functions"]}
    functions = [by_address[a] for a, _l, _r in entries if a in by_address]
    plain = decomp.shipped_forms(game, [f["addr"] for f in functions])
    fresh, _refused = lift_tool.lift_all([f for f in functions if f["addr"] not in plain], image, section.addr)
    plain.update(fresh)
    facts = decomp.call_facts(game, database, image, section.addr)
    targets = {t for f in functions for t in f.get("calls", ())}
    for form in plain.values():             # and those past a function's listed end
        targets.update(int(t, 16) for t in re.findall(r"Call\(c, 0x([0-9A-Fa-f]+)u", form))
    arity = decomp.Arity({t: 0xFFFFFFFF if t in facts["unknown"] or t not in facts["parameters"]
                          else sum(1 << i for i in facts["parameters"][t]) for t in targets})
    arity.kept, arity.wide, arity.relied = facts["kept"], facts["wide"], dict(facts["relied"])
    for address, mask in decomp.overlay_reliance(game).items():
        arity.relied[address] = arity.relied.get(address, 0) | mask & facts["kept"].get(address, 0)
    returns = {a: decomp.RETURNS[r] for a, _l, r in entries if a in plain}
    constants = {**table_words(image, section.addr, functions, database["regions"]),
                 **decomp.walked_tables(game, image, section.addr, functions)}
    pools = {f["addr"]: decomp.constant_pool(image, section.addr, f) for f in functions}
    machine = Machine.from_elf(elf)
    decomp.load_images(machine, game)
    everything = {f["addr"]: f for f in callfacts.with_externals(database)["functions"] if f["size"]}
    tables = {a: w for a, w in function_tables(plain.values(), machine.memory.read, everything).items()
              if a not in constants}
    # What is called through them reads and keeps what it does as any callee.
    for t in set(tables.values()) - set(arity):
        arity[t] = (0xFFFFFFFF if t in facts["unknown"] or t not in facts["parameters"]
                    else sum(1 << i for i in facts["parameters"][t]))
    targets |= set(tables.values())
    summaries, passed, writes, uses = PassedReads(machine.memory.read), {}, [], set()
    for target in targets:
        if target in everything:
            for i, (offsets, _left, whole, stored) in summaries.summary(target).items():
                if i < 8:
                    passed[target, i] = ({o for o in offsets if o < 0x400}, whole)
                writes += [(target, i, offset) for offset in stored]
                uses.update((target, i, offset) for offset in {*offsets, *stored})
    work = game.path(os.path.join(game.build, "decomp", "cover_%d" % os.getpid()))
    names = {a: label for a, label, _r in entries}

    def progress(address, o):
        print("  0x%08X %-32s %d of %d by the usual cases, %d in all%s%s  (%.0fs)"
              % (address, names[address], o["ordinary"], o["points"], o["either"],
                 "; DIFFERS" if o["differences"] else "",
                 "; the usual cases DIFFER" if o["ordinary_difference"] else "", o["seconds"]), flush=True)

    try:
        found = examine(plain, [text], returns, arity, work, constants, pools, args.cases, args.steered,
                        args.seconds, progress, writes, passed, tables, uses)
    finally:
        # The library stays loaded until the process ends; the rest goes now.
        for name in os.listdir(work) if os.path.isdir(work) else ():
            if not name.endswith(".dll") and not args.keep:
                try:
                    os.remove(os.path.join(work, name))
                except OSError:
                    pass
    return {"0x%08X" % a: dict(o, name=names[a], returns=dict((x, r) for x, _l, r in entries)[a])
            for a, o in found.items()}


# Outcomes are kept under this and under what the examination uses of the other
# tools (the harness's text, the facts about a function's callees), not under any
# tool's bytes. Change it with every edit that can change an outcome.
COVER_VERSION = "4 what is read through a list's pointer"


def callee_facts(game, sources) -> dict:
    """{address: decomp.facts_key} of the functions of `sources`."""
    addresses = {a for _p, _t, entries in sources for a, _l, _r in entries}
    database = game.load_database()
    elf = game.load_elf()
    section = elf.exec_sections[0]
    image = elf.section_data(section)
    functions = [f for f in database["functions"] if f["addr"] in addresses]
    arity = decomp.callee_facts(game, database, image, section.addr, functions)
    return {f["addr"]: decomp.facts_key(f, arity, image, section.addr) for f in functions}


def file_key(common: bytes, facts: dict, game, text: str, entries, args) -> str:
    digest = hashlib.sha256(common)
    digest.update(COVER_VERSION.encode() + hashlib.sha256(decomp.HARNESS.encode()).digest())
    digest.update(b"%d %f" % (args.steered, args.seconds))
    digest.update(repr([(a, facts.get(a)) for a, _l, _r in entries]).encode())
    forms = decomp.shipped_forms(game, [a for a, _l, _r in entries])
    return decomp.file_key(digest.digest(), text, forms, [a for a, _l, _r in entries])


def summary(report: dict) -> list:
    """The lines of a report over {file: {address: outcome}}."""
    rows = [(f, a, o) for f, functions in report.items() for a, o in functions.items()]
    if not rows:
        return ["nothing examined"]
    share = lambda n, of: "%d of %d (%.1f%%)" % (n, of, 100.0 * n / max(of, 1))
    total = sum(o["points"] for _f, _a, o in rows)
    lines = ["functions examined: %d" % len(rows),
             "everything reached by the usual cases: "
             + share(sum(not o["ordinary_missed"] for _f, _a, o in rows), len(rows)),
             "everything reached with the steered ones: "
             + share(sum(not o["missed"] for _f, _a, o in rows), len(rows)),
             "branch sides, calls and jump targets: %s by the usual cases, %s in all"
             % (share(sum(o["ordinary"] for _f, _a, o in rows), total),
                share(sum(o["either"] for _f, _a, o in rows), total))]
    worst = sorted((r for r in rows if r[2]["ordinary_missed"]),
                   key=lambda r: -len(r[2]["ordinary_missed"]))[:15]
    lines += ["least reached by the usual cases:"] + [
        "  %s %-32s %d of %d, %d in all  (%s)" % (a, o["name"], o["ordinary"], o["points"], o["either"], f)
        for f, a, o in worst]
    leftovers = [r for r in rows if r[2]["v0_differs"] or r[2]["f0_differs"]]
    lines.append("void functions that leave another $v0 or $f0 (a fault only if a caller reads it: "
                 "decomp_results.py): %d" % len(leftovers))
    lines += ["  %s %-32s $v0 in %d, $f0 in %d of %d cases  (%s)"
              % (a, o["name"], o["v0_differs"], o["f0_differs"], o["compared"], f) for f, a, o in leftovers]
    late = [r for r in rows if r[2].get("order")]
    lines.append("memory otherwise at a call whose callee is not known to use it (a note): %d" % len(late))
    lines += ["  %s %-32s %s  (%s)" % (a, o["name"], "; ".join(o["order"][:3]), f) for f, a, o in late]
    differing = [(f, a, o) for f, a, o in rows if o["differences"] or o["ordinary_difference"]]
    lines.append("differing: %d" % len(differing))
    for f, a, o in differing:
        lines.append("  %s %s (%s)" % (a, o["name"], f))
        if o["ordinary_difference"]:
            lines.append("    the usual cases: " + o["ordinary_difference"])
        lines += ["    " + d for d in o["differences"]]
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    game_config.add_argument(parser)
    parser.add_argument("--file", action="append", help="just this decomp/ file (its name); repeatable, in this order")
    parser.add_argument("--only", type=lambda t: int(t, 16), action="append",
                        help="just this function (hex address); repeatable; not kept")
    parser.add_argument("--sources", default=None, help="the .cpp files of this directory instead of the game's decomp/")
    parser.add_argument("--cases", type=int, default=decomp.CASES, help="usual cases (default %(default)s)")
    parser.add_argument("--steered", type=int, default=STEERED,
                        help="steered cases after the last that reached something new (default %(default)s)")
    parser.add_argument("--seconds", type=float, default=SECONDS, help="the most time to steer one function (default %(default)s)")
    parser.add_argument("--jobs", type=int, default=3, help="files examined at a time (default %(default)s)")
    parser.add_argument("--out", default=None, help="also write each file's outcome here, as it comes")
    parser.add_argument("--recheck", action="store_true", help="examine files whose kept outcome still holds, too")
    parser.add_argument("--missed", action="store_true", help="list every point not reached at all")
    parser.add_argument("--keep", action="store_true", help="keep the generated sources")
    parser.add_argument("--one", default=None, help=argparse.SUPPRESS)      # a subprocess: this file, to this JSON
    args = parser.parse_args(argv)
    game = game_config.from_args(args)
    directory = os.path.abspath(args.sources) if args.sources else game.path("decomp")

    if args.one:
        outcome = check_file(game, os.path.join(directory, args.file[0]), args)
        with open(args.one, "w", encoding="utf-8") as handle:
            json.dump(outcome, handle)
        return 0

    sources = {os.path.basename(p): (p, t, e) for p, t, e in decomp.read_sources(directory)}
    names = [os.path.basename(f) for f in args.file] if args.file else sorted(sources)
    unknown = [n for n in names if n not in sources]
    if unknown:
        raise SystemExit("no such file in %s: %s" % (directory, ", ".join(unknown)))
    if args.only:
        names = [n for n in names if any(a in args.only for a, _l, _r in sources[n][2])]
    cache = game.path(os.path.join(game.build, "decomp_cover"))
    for d in (cache, args.out):
        if d:
            os.makedirs(d, exist_ok=True)
    report, started = {}, time.time()
    common = decomp.common_key(game, args.cases)
    facts = {} if args.only else callee_facts(game, [sources[n] for n in names])

    def examine_file(name):
        _path, text, entries = sources[name]
        key = None if args.only else file_key(common, facts, game, text, entries, args)
        stored = os.path.join(cache, name + ".json")
        if key and not args.recheck and os.path.exists(stored):
            with open(stored, encoding="utf-8") as handle:
                kept = json.load(handle)
            if kept.get("key") == key:
                return name, kept["functions"], ["  (kept)"]
        out = os.path.join(cache, "%s.%d.new" % (name, os.getpid()))
        command = [sys.executable, os.path.abspath(__file__), "--game", game.directory, "--sources", directory,
                   "--file", name, "--one", out, "--cases", str(args.cases), "--steered", str(args.steered),
                   "--seconds", str(args.seconds)] + (["--keep"] if args.keep else [])
        for address in args.only or ():
            command += ["--only", "0x%X" % address]
        run = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        said = run.communicate()[0]
        work = game.path(os.path.join(game.build, "decomp", "cover_%d" % run.pid))
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
        if not os.path.exists(out):
            return name, None, ["  no outcome (exit %s): %s" % (run.returncode, " / ".join(said.strip().splitlines()[-8:]))]
        with open(out, encoding="utf-8") as handle:
            functions = json.load(handle)
        os.remove(out)
        if key:
            with open(stored + ".new", "w", encoding="utf-8") as handle:
                json.dump({"key": key, "functions": functions}, handle, indent=1)
            os.replace(stored + ".new", stored)
        return name, functions, [line for line in said.splitlines() if line.startswith("  0x")]

    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as threads:
        for future in concurrent.futures.as_completed([threads.submit(examine_file, n) for n in names]):
            name, functions, lines = future.result()
            print("%s  [%.0fs]\n%s" % (name, time.time() - started, "\n".join(lines)), flush=True)
            if functions is None:
                failed.append(name)
                continue
            report[name] = functions
            if args.out:
                with open(os.path.join(args.out, name + ".json"), "w", encoding="utf-8") as handle:
                    json.dump(functions, handle, indent=1)
    lines = summary(report)
    if args.missed:
        lines += ["not reached:"] + ["  %s %s %s" % (a, o["name"], m) for functions in report.values()
                                     for a, o in functions.items() for m in o["missed"]]
    if failed:
        lines.append("no outcome: %s" % ", ".join(failed))
    print("\n".join(lines))
    differing = any(o["differences"] or o["ordinary_difference"] for f in report.values() for o in f.values())
    return 1 if differing or failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
