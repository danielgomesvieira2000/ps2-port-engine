#!/usr/bin/env python3
"""Write a first draft of a decompiled function, mechanically, in ps2rt/decomp.h's shape.

    python engine/tools/decomp_draft.py --game games/<name> --addr 0x00138F50 [--addr ...]
    python engine/tools/decomp_draft.py --game games/<name>/overlays/game \\
        --range 0x00686460-0x0068C078 -o draft.cpp
    python engine/tools/decomp_draft.py ... --split DIR    # a file per function

A person (or an agent) decompiling a function starts from its disassembly and
its lifted form; most of what they then write is bookkeeping the machine code
already says: which arguments it takes, what it returns, which calls pass
what, where the loops are. This writes that part, so what is left is naming,
restructuring and simplifying. The draft is meant to pass engine/tools/
decomp.py's two checks unedited - correct before it is pretty - and each
rewrite of it can then be checked again.

What it does, on the structured form (ps2decomp/structure.py: loops and ifs,
registers as locals, the callee-saved saves elided, temporaries folded):

* **Arguments** are the argument registers ($a0-$t3, $f12-$f19) live at the
  entry, typed: a register every value of which is a sign-extended word is an
  `s32` (a caller passes words so), else `u64`; float registers are `Float`.
* **The result** (void, int, float) is what callers read after calling it
  (calls.int_returning, float_returning); else int when the function sets
  $v0 itself on every path to a return (after its last call, or a call or
  tail jump to a function returning one) - what $v0 holds alone says
  nothing, being also the result of every call it made. Else void. Where
  this is a guess, a comment says so: the check compares only what the
  DECOMP line declares, so a result drafted void is not tested.
* **Registers** are locals of the same names (a0, s2, f20...), typed as the
  arguments are; one set once to a constant is the constant. A register read
  before it is set (no caller should rely on one) is taken from the context,
  said in a comment.
* **Calls** become `Invoke` / `InvokeFloat` passing exactly the arguments the
  callee reads (decomp.py's exact_parameters, so the same claim the check
  holds it to), the result taken only where it is used after the call. A
  callee whose arity is not known (it calls through a pointer, say) is
  passed the argument registers the function names.
* **Memory** is `Load<T>` and `Store`; **floats** are `Float`s with the EE's
  arithmetic; a function with a stack frame allocates it with `Frame`, so
  locals whose address is passed on are where the original had them.
* **A register kept across a call**: one the function reads after a call
  without passing it is read back from the context (`a3 = c.r[7];`), the
  callee may have left it as it was - and where the function set it since the
  context last had it, it goes into the context before the call
  (`c.r[7] = a3;`). $v0 likewise, when the callee leaves $v0 alone.
* **Loops** tick (`LoopTick`) exactly where the form the port ships does
  (src/lifted): laid out as its structured form was (the same blocks copied,
  the same gotos backward), or - its plain form, a function with a jump table
  - first thing in each block a backward branch lands on.
* **Jump tables** (a jr through a register): a `switch` on the target to
  gotos, the cases what the image's words and the function's address
  constants name; first `if (target <= jr) LoopTick(c, target)`, as the lifted
  form ticks; a target outside the function is a tail transfer through the
  pointer, one inside it that nothing names stops the run (lifted::Trap).

What it refuses, saying why: a linking branch, a jump into a
delay slot (the structured form's own refusals), a tail transfer into the
middle of another function, VU0 or 128-bit register state, a syscall, a frame
that grows other than at the entry. Struct types are not recovered here yet:
memory is addressed as the machine code does, base plus offset.

Checking drafts: write them outside any decomp/ directory (a port's build
globs those) and point decomp.py at them:

    python engine/tools/decomp_draft.py --game G --range LO-HI --split D
    python engine/tools/decomp.py --game G --sources D
"""

from __future__ import annotations

import argparse
import os
import re
import struct as struct_module
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import lift as lift_tool  # noqa: E402  (engine/tools/lift.py)
from ps2decomp import calls, liveness, naming, structure  # noqa: E402
from ps2decomp import game as game_config  # noqa: E402
from ps2decomp import lift  # noqa: E402
from ps2decomp.r5900 import DISASM  # noqa: E402

# A call the draft writes (`v0 = Invoke(c, ...)`) reads and writes memory: no
# temporary that reads memory folds across it (liveness.fold's barrier).
liveness._BARRIER = re.compile(liveness._BARRIER.pattern + r"|\bInvoke\w*\(|\bc\.")
# And it sets every register a callee may: a temporary in $a0 does not fold
# across it into a use after it (`s0 = a0; Invoke(...); if (s0 != 0)`).
_PLAIN_USES_DEFS = liveness.uses_defs


def _uses_defs(statement, synced, returned):
    used, defined = _PLAIN_USES_DEFS(statement, synced, returned)
    if re.search(r"\bInvoke\w*\(", statement):
        defined = defined | set(CALLER_SAVED)
    return used, defined


liveness.uses_defs = _uses_defs

GPRS = structure.GPR_NAMES
ARG_GPRS = ("a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3")
ARG_FPRS = tuple("f%d" % i for i in range(12, 20))
CALLER_SAVED = ("at", "v0", "v1") + ARG_GPRS + ("t4", "t5", "t6", "t7", "t8", "t9") + \
    tuple("f%d" % i for i in range(20)) + ("hi", "lo", "fcc")


class Refused(Exception):
    """The draft generator does not write this function; the message says why."""


# ---- expressions -------------------------------------------------------------
#
# The structured form's statements are C++ over u64 registers and u32 float
# bits. They are parsed and written again over typed locals: each node knows
# the type it had there (`lt`, what the check compares against) and the type
# of what is written now (`et`); where the two would convert differently, a
# cast to the old type keeps the value.

TYPES = ("u64", "s64", "u32", "s32", "int", "u16", "s16", "u8", "s8", "bool", "float", "F")
SIGNED = {"s64", "s32", "int", "s16", "s8"}
NARROW = {"u16": "int", "s16": "int", "u8": "int", "s8": "int", "bool": "int", "s32": "int"}
HELPERS_GENERATED, HELPERS_LIFTED = set(), set()


def _helpers():
    include = os.path.join(os.path.dirname(HERE), "runtime", "include", "ps2rt")
    found = {}
    for name, target in (("generated.h", HELPERS_GENERATED), ("lifted.h", HELPERS_LIFTED),
                         ("vu_math.h", HELPERS_LIFTED)):
        path = os.path.join(include, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                target.update(re.findall(r"^(?:inline |static inline )?[\w:<>]+[ *&]+(\w+)\(",
                                         handle.read(), re.M))
    return found


_helpers()


def promote(t):
    return NARROW.get(t, t)


def common(a, b):
    a, b = promote(a), promote(b)
    if "u64" in (a, b):
        return "u64"
    if "s64" in (a, b):
        return "s64"
    if "u32" in (a, b):
        return "u32"
    return "int"


class Node:
    __slots__ = ("kind", "value", "args", "text")

    def __init__(self, kind, value=None, args=(), text=None):
        self.kind, self.value, self.args, self.text = kind, value, list(args), text


_TOKEN = re.compile(r"\s*(0x[0-9A-Fa-f]+(?:ull|ll|u)?|\d+(?:ull|ll|u)?|[A-Za-z_][\w:]*|"
                    r"<<=|>>=|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^~!<>=?:(),.\[\]])")
CASTS = {"u64", "s64", "u32", "s32", "u16", "s16", "u8", "s8", "bool", "int"}
BINARY = [("?",), ("||",), ("&&",), ("|",), ("^",), ("&",), ("==", "!="),
          ("<", "<=", ">", ">="), ("<<", ">>"), ("+", "-"), ("*", "/", "%")]


class ParseError(Exception):
    pass


def tokenize(text):
    tokens, at = [], 0
    text = text.rstrip()
    while at < len(text):
        m = _TOKEN.match(text, at)
        if not m or m.end() == at:
            if text[at:].strip() == "":
                break
            raise ParseError("token at %r" % text[at:at + 20])
        tokens.append(m.group(1))
        at = m.end()
    return tokens


class Parser:
    def __init__(self, tokens):
        self.t, self.i = tokens, 0

    def peek(self, k=0):
        return self.t[self.i + k] if self.i + k < len(self.t) else None

    def take(self, want=None):
        tok = self.peek()
        if tok is None or (want is not None and tok != want):
            raise ParseError("expected %s, found %s" % (want, tok))
        self.i += 1
        return tok

    def expression(self, level=0):
        if level == 0:
            cond = self.expression(1)
            if self.peek() == "?":
                self.take("?")
                a = self.expression(0)
                self.take(":")
                b = self.expression(0)
                return Node("?", args=(cond, a, b))
            return cond
        if level >= len(BINARY):
            return self.unary()
        left = self.expression(level + 1)
        while self.peek() in BINARY[level]:
            op = self.take()
            right = self.expression(level + 1)
            left = Node("bin", op, (left, right))
        return left

    def unary(self):
        tok = self.peek()
        if tok in ("-", "!", "~"):
            self.take()
            return Node("un", tok, (self.unary(),))
        if tok == "(" and self.peek(1) in CASTS and self.peek(2) == ")":
            self.take("(")
            kind = self.take()
            self.take(")")
            return Node("cast", kind, (self.unary(),))
        return self.postfix()

    def postfix(self):
        node = self.primary()
        while True:
            tok = self.peek()
            if tok == "(" and node.kind == "name":
                self.take("(")
                args = []
                if self.peek() != ")":
                    args.append(self.expression())
                    while self.peek() == ",":
                        self.take(",")
                        args.append(self.expression())
                self.take(")")
                node = Node("call", node.value, args)
            elif tok == "[":
                self.take("[")
                index = self.expression()
                self.take("]")
                node = Node("index", None, (node, index))
            elif tok == ".":
                self.take(".")
                node = Node("member", self.take(), (node,))
            else:
                return node

    def primary(self):
        tok = self.take()
        if tok == "(":
            node = self.expression()
            self.take(")")
            return node
        if re.match(r"0x|\d", tok):
            m = re.match(r"(0x[0-9A-Fa-f]+|\d+)(ull|ll|u)?$", tok)
            value = int(m.group(1), 0)
            suffix = m.group(2) or ""
            kind = {"ull": "u64", "ll": "s64", "u": "u32" if value < 1 << 32 else "u64"}.get(
                suffix, "int" if value < 1 << 31 else "s64")
            return Node("num", value, text=kind)
        return Node("name", tok)


def parse(text):
    p = Parser(tokenize(text))
    node = p.expression()
    if p.peek() is not None:
        raise ParseError("trailing %s" % p.peek())
    return node


def is_word_value(value):
    value &= (1 << 64) - 1
    return value < 1 << 31 or value >= (1 << 64) - (1 << 31)


def float_literal(bits):
    """A C++ float literal with exactly these bits, or None."""
    exponent = (bits >> 23) & 0xFF
    if exponent == 0xFF or (exponent == 0 and bits & 0x7FFFFF):
        return None
    value = struct_module.unpack("<f", struct_module.pack("<I", bits))[0]
    for digits in range(1, 10):
        text = "%.*g" % (digits, value)
        if struct_module.unpack("<I", struct_module.pack("<f", float(text)))[0] == bits:
            if "e" not in text and "." not in text:
                text += ".0"
            return text + "f"
    return None


class Writer:
    """Writes parsed statements over typed locals."""

    def __init__(self, types, strings, names):
        self.types = types            # local -> its type: s32, u64, F, bool
        self.strings = strings
        self.names = names            # address -> a callee's constant's name

    # The type a name had in the structured form.
    @staticmethod
    def old_type(name):
        if re.match(r"^f\d+$", name):
            return "u32"
        if name in ("fcc", "acc", "sa"):
            return "u32"
        return "u64"

    def num(self, value, kind):
        value &= (1 << 64) - 1
        if kind == "int":
            return str(value) if value < 10 else "0x%X" % value
        if kind == "u32":
            return "0x%Xu" % value
        if kind == "s64":
            if value >> 63:
                return "-0x%Xll" % ((1 << 64) - value)
            return "0x%Xll" % value
        return "0x%Xull" % value

    def note_string(self, value):
        text = self.strings.get(value & 0xFFFFFFFF)
        if text is None:
            return ""
        shown = text if len(text) <= 40 else text[:37] + "..."
        return ' /* "%s" */' % shown.encode("unicode_escape").decode("ascii").replace("*/", "*\\/")

    # ---- constant folding (an address MIPS builds in two steps) -------------
    def fold(self, node):
        node.args = [self.fold(a) for a in node.args]
        if node.kind == "cast" and node.args[0].kind == "num":
            v = node.args[0].value
            bits = {"u32": 32, "u16": 16, "u8": 8, "u64": 64, "s64": 64}.get(node.value)
            if bits:
                v &= (1 << bits) - 1
                return Node("num", v, text=node.value if node.value != "u16" else "u32")
        if node.kind == "bin" and node.value == ">>" and node.args[1].kind == "num" and \
                node.args[0].kind in ("bin", "cast"):
            inner, signed = node.args[0], False
            if inner.kind == "cast" and inner.value == "s64":
                inner, signed = inner.args[0], True
            k = node.args[1].value
            if inner.kind == "bin" and inner.value == "<<" and inner.args[1].kind == "num" \
                    and inner.args[1].value == k and k in (32, 48, 56) and \
                    (signed or self.lt(inner.args[0]) == "u64"):
                kind = ("s" if signed else "u") + str(64 - k)
                return Node("cast", kind, (inner.args[0],))
        compare = ("==", "!=", "<", "<=", ">", ">=")
        if node.kind == "cast" and node.value in ("u64", "s64", "bool") and \
                node.args[0].kind == "bin" and node.args[0].value in compare + ("&&", "||"):
            return node.args[0]
        if node.kind == "bin" and node.value in ("==", "!=") and node.args[1].kind == "num" and \
                node.args[1].value == 0 and node.args[0].kind == "bin" and node.args[0].value in compare:
            inner = node.args[0]
            return inner if node.value == "!=" else self.fold(Node("un", "!", (inner,)))
        if node.kind == "un" and node.value == "!" and node.args[0].kind == "bin" and \
                node.args[0].value in ("==", "!="):
            inner = node.args[0]
            return Node("bin", "!=" if inner.value == "==" else "==", inner.args)
        if node.kind == "un" and node.value == "!" and node.args[0].kind == "un" and \
                node.args[0].value == "!" and node.args[0].args[0].kind == "bin" and \
                node.args[0].args[0].value in compare:
            return node.args[0].args[0]
        if node.kind == "call" and node.value == "Sx32" and node.args[0].kind == "num":
            v = node.args[0].value & 0xFFFFFFFF
            if v & 0x80000000:
                v |= 0xFFFFFFFF00000000
            return Node("num", v, text="u64")
        if node.kind == "bin" and node.value in ("+", "-", "|") and all(a.kind == "num" for a in node.args):
            a, b = node.args
            t = common(a.text, b.text)
            v = {"+": a.value + b.value, "-": a.value - b.value, "|": a.value | b.value}[node.value]
            v &= (1 << 64) - 1 if t in ("u64", "s64") else 0xFFFFFFFF
            return Node("num", v, text=t if t != "int" else "u32")
        return node

    # ---- the old type, and whether a value is a sign-extended word ----------
    def lt(self, node):
        k = node.kind
        if k == "num":
            return node.text
        if k == "name":
            return self.old_type(node.value)
        if k == "cast":
            return node.value
        if k == "un":
            return "bool" if node.value == "!" else promote(self.lt(node.args[0]))
        if k == "bin":
            op = node.value
            if op in ("==", "!=", "<", "<=", ">", ">=", "&&", "||"):
                return "bool"
            if op in ("<<", ">>"):
                return promote(self.lt(node.args[0]))
            return common(self.lt(node.args[0]), self.lt(node.args[1]))
        if k == "?":
            return common(self.lt(node.args[1]), self.lt(node.args[2]))
        if k == "call":
            name = node.value
            if name == "FloatValue":
                return "float"
            if name.startswith("Float") or name in ("IntFromFloat",):
                return "u32"
            return "u64"
        return "u64"

    def is_word(self, node, words):
        """Whether the value, as a u64 register, is a sign-extended word."""
        k = node.kind
        if k == "num":
            return is_word_value(node.value) or node.text in ("u32",) and node.value < 1 << 31
        if k == "name":
            return node.value in words
        if k == "call":
            return node.value in ("Sx32", "ReadS8", "ReadU8", "ReadS16", "ReadU16", "ReadS32")
        if k == "cast":
            if node.value in ("s64", "u64"):
                return self.is_word(node.args[0], words)
            return node.value in ("bool", "s32", "int", "u16", "s16", "u8", "s8")
        if k == "un":
            return node.value == "!" or (node.value == "~" and self.is_word(node.args[0], words))
        if k == "bin":
            op, (a, b) = node.value, node.args
            if op in ("==", "!=", "<", "<=", ">", ">=", "&&", "||"):
                return True
            if op == "&":
                return (self.is_word(a, words) and self.is_word(b, words)) or any(
                    x.kind == "num" and x.value < 1 << 31 for x in (a, b))
            if op in ("|", "^"):
                return self.is_word(a, words) and self.is_word(b, words)
            if op == ">>" and a.kind == "cast" and a.value == "s64":
                return self.is_word(a.args[0], words)
            return False
        if k == "?":
            return self.is_word(node.args[1], words) and self.is_word(node.args[2], words)
        return False

    # ---- writing ------------------------------------------------------------
    def to_type(self, text, et, lt, want):
        """`text` (written type et, old type lt) as a value of type `want`
        converting as the old one did."""
        if et == "F":
            if want == "F":
                return text
            text, et = "%s.bits" % self.paren(text), "u32"
            if want in ("u32",):
                return text
        if want == "F":
            if et == "float":
                raise ParseError("a float value as bits")
            return "Float::Bits(%s)" % (text if et == "u32" else "u32(%s)" % text)
        if et == want:
            return text
        if et != lt and promote(lt) != promote(want) and lt not in ("float",):
            text, et = "%s(%s)" % (lt, text), lt
        if want in ("u64", "s64", "u32", "s32", "int") and promote(et) == promote(want):
            return text
        return text

    @staticmethod
    def paren(text):
        if re.match(r"^[\w.:]+(\[[^\]]*\])?$", text) or (text.startswith("(") and _balanced(text[1:-1])
                                                          and text.endswith(")")):
            return text
        if re.match(r"^[\w:<>]+\((.*)\)$", text) and _balanced(text[text.index("(") + 1:-1]):
            return text
        return "(%s)" % text

    def address(self, node):
        """A guest address: only its low 32 bits matter."""
        if node.kind == "cast" and node.value == "u32":
            node = node.args[0]
        if node.kind == "num":
            return "0x%08Xu" % (node.value & 0xFFFFFFFF) + self.note_string(node.value)
        text, _et = self.write(node, low=True)
        return text

    def write(self, node, low=False, want_float=False):
        """(C++ text, its type). `low`: only the value's low 32 bits are used."""
        k = node.kind
        if k == "num":
            if want_float:
                lit = float_literal(node.value & 0xFFFFFFFF)
                if lit is not None:
                    return "Float(%s)" % lit, "F"
                return "Float::Bits(0x%08Xu)" % (node.value & 0xFFFFFFFF), "F"
            if low and node.text in ("u64", "s64"):
                v = node.value & 0xFFFFFFFF
                return self.num(v, "u32") + self.note_string(v), "u32"
            return self.num(node.value, node.text) + (
                self.note_string(node.value) if node.value > 0xFFFF else ""), node.text
        if k == "name":
            t = self.types.get(node.value)
            if t is None:
                return node.value, self.old_type(node.value)
            return node.value, t
        if k == "cast":
            inner = node.args[0]
            if node.value == "u32" and (low or want_float):
                if want_float:
                    return self.as_float(inner)
                return self.write(inner, low=True)
            if node.value == "s64" and inner.kind == "name" and self.types.get(inner.value) == "s32":
                return inner.value, "s32"
            text, et = self.write(inner, low=node.value in ("u32", "s32", "u16", "s16", "u8", "s8"))
            if et == "F":
                text, et = "%s.bits" % self.paren(text), "u32"
            if et == node.value:
                return text, et
            # A cast that changes nothing the value converts to: left out.
            if node.value in ("u64", "s64") and et != "bool" and \
                    _same_conversion(et, self.lt(inner), node.value):
                return text, et
            if (et in ("u8", "u16") and node.value in ("u16", "u32", "s32", "int")) or (
                    et in ("s8", "s16") and node.value in ("s16", "s32", "int")):
                if et != node.value and not (et == "u16" and node.value == "s16"):
                    return text, et
            if node.value == "bool":
                return "bool(%s)" % text, "bool"
            if node.value in ("u64", "s64") and et == "bool":
                return text, "bool"
            return "%s(%s)" % (node.value, text), node.value
        if k == "un":
            op = node.value
            text, et = self.write(node.args[0], low=low and op in ("-", "~"))
            if et == "F":
                if op == "-":
                    return "-" + self.paren(text), "F"
                text, et = "%s.bits" % self.paren(text), "u32"
            lt = promote(self.lt(node.args[0]))
            if op == "!":
                return "!" + self.paren(text), "bool"
            if promote(et) != lt and not low:
                text, et = "%s(%s)" % (lt, text), lt
            if low and promote(et) == "int":
                text, et = "u32(%s)" % text, "u32"
            return op + self.paren(text), promote(et)
        if k == "bin":
            return self.binary(node, low)
        if k == "?":
            ct, cet = self.write(node.args[0])
            at, aet = self.write(node.args[1], low)
            bt, bet = self.write(node.args[2], low)
            lt = self.lt(node)
            at = self.to_type(at, aet, self.lt(node.args[1]), lt) if aet != lt else at
            bt = self.to_type(bt, bet, self.lt(node.args[2]), lt) if bet != lt else bt
            if aet != bet:
                at, bt = ("%s(%s)" % (lt, x) if e != lt else x for x, e in ((at, aet), (bt, bet)))
                aet = lt
            return "%s ? %s : %s" % (self.paren(ct), self.paren(at), self.paren(bt)), aet
        if k == "call":
            return self.call(node, low)
        if k == "index" or k == "member":
            return self.raw(node), "u64"
        raise ParseError(k)

    def raw(self, node):
        k = node.kind
        if k == "num":
            return self.num(node.value, node.text)
        if k == "name":
            return node.value
        if k == "index":
            return "%s[%s]" % (self.raw(node.args[0]), self.raw(node.args[1]))
        if k == "member":
            return "%s.%s" % (self.raw(node.args[0]), node.value)
        if k == "call":
            return "%s(%s)" % (node.value, ", ".join(self.raw(a) for a in node.args))
        if k == "cast":
            return "(%s)%s" % (node.value, self.raw(node.args[0]))
        if k == "un":
            return node.value + self.raw(node.args[0])
        if k == "bin":
            return "(%s %s %s)" % (self.raw(node.args[0]), node.value, self.raw(node.args[1]))
        return "(%s ? %s : %s)" % tuple(self.raw(a) for a in node.args)

    def binary(self, node, low):
        op, (a, b) = node.value, node.args
        if op in ("&&", "||"):
            at, _ = self.write(a)
            bt, _ = self.write(b)
            return "%s %s %s" % (self.paren(at), op, self.paren(bt)), "bool"
        # Only the low 32 bits of these depend only on the operands' low bits.
        keep_low = low and op in ("+", "-", "*", "&", "|", "^", "<<")
        la, lb = self.lt(a), self.lt(b)
        if keep_low and b.kind == "num" and op in ("+", "-", "&", "|", "^"):
            at, aet = self.write(a, low=True)
            if at.endswith(".bits") or aet == "F":
                at, aet = self.to_type(at, aet, la, "u32"), "u32"
            v = b.value & 0xFFFFFFFF
            if op in ("+", "-") and v >= 0x80000000:
                op, v = "-" if op == "+" else "+", (1 << 32) - v
            literal = "%du" % v if v < 10 else "0x%Xu" % v
            if promote(aet) in ("u64", "s64"):
                literal = literal[:-1] if v < 1 << 31 else literal
                return "%s %s %s" % (self.paren(at), op, literal), aet
            return "%s %s %s" % (self.paren(at), op, literal), "u32"
        at, aet = self.write(a, low=keep_low)
        bt, bet = self.write(b, low=keep_low or op in ("<<", ">>"))
        if aet == "F" and bet == "F" and op in ("==", "!=", "<", "<=", ">", ">=") and \
                la == "float" and lb == "float":
            return "%s %s %s" % (self.paren(at), op, self.paren(bt)), "bool"
        if aet == "F":
            at, aet = "%s.bits" % self.paren(at), "u32"
        if bet == "F":
            bt, bet = "%s.bits" % self.paren(bt), "u32"
        if op in ("<<", ">>"):
            if b.kind == "num":
                bt = str(b.value)
            if keep_low:
                if promote(aet) not in ("u32", "u64"):
                    at, aet = "u32(%s)" % at, "u32"
                return "%s << %s" % (self.paren(at), self.paren(bt)), promote(aet)
            if not _same_conversion(aet, la, promote(la)):
                at, aet = "%s(%s)" % (promote(la), at), promote(la)
            elif promote(aet) != promote(la):
                at, aet = "%s(%s)" % (promote(la), at), promote(la)
            if promote(aet) == "int" and op == "<<":
                at, aet = "u32(%s)" % at, "u32"
            return "%s %s %s" % (self.paren(at), op, self.paren(bt)), promote(aet)
        if keep_low:
            # Wrapping 32-bit arithmetic: unsigned, so it cannot overflow.
            small = all(t in ("u8", "s8", "u16", "s16", "bool") for t in (aet, bet))
            tiny = all(t in ("u8", "s8", "bool") for t in (aet, bet))
            if common(aet, bet) == "int" and op in ("+", "-", "*") and not (
                    small and op != "*" or tiny):
                at, aet = "u32(%s)" % at, "u32"
            return "%s %s %s" % (self.paren(at), op, self.paren(bt)), common(aet, bet)
        cl = common(la, lb)
        fixed = []
        for text, et, lt, n in ((at, aet, la, a), (bt, bet, lb, b)):
            if n.kind == "num":
                fixed.append((text, et))
                continue
            if not _same_conversion(et, lt, cl):
                text, et = "%s(%s)" % (lt if lt != "bool" else "int", text), lt
            fixed.append((text, et))
        (at, aet), (bt, bet) = fixed
        # A constant reads as a plain number beside a 64-bit operand, or as a mask.
        for side in (0, 1):
            n = (a, b)[side]
            other = (aet, bet)[1 - side]
            if n.kind == "num" and n.value < 1 << 31 and (promote(other) in ("u64", "s64") or (
                    op == "&" and other not in ("u32",))):
                literal = str(n.value) if n.value < 10 else "0x%X" % n.value
                if side:
                    bt, bet = literal, "int"
                else:
                    at, aet = literal, "int"
        ce = common(aet, bet)
        comparison = op in ("==", "!=", "<", "<=", ">", ">=")
        if comparison and b.kind == "num" and op in ("==", "!=") and promote(aet) in ("int", "u32") \
                and is_word_value(b.value):
            # Equality with a constant reads the same in the narrower type.
            v = b.value & ((1 << 64) - 1)
            sv = v - (1 << 64) if v >> 63 else v
            if aet in SIGNED or promote(aet) == "int":
                if -(1 << 31) <= sv < (1 << 31) and not (la == "u32" and sv < 0):
                    literal = str(sv) if -10 < sv < 10 else ("0x%X" % sv if sv >= 0 else "-0x%X" % -sv)
                    return "%s %s %s" % (self.paren(at), op, literal), "bool"
            elif 0 <= sv < 1 << 32:
                return "%s %s %s" % (self.paren(at), op, "%d" % sv if sv < 10 else "0x%Xu" % sv), "bool"
        if ce != cl:
            signed_both = ce in ("int", "s64") and cl in ("int", "s64")
            if comparison and (signed_both or op in ("==", "!=")):
                pass
            elif op == "&" or (op in ("|", "^") and (aet in SIGNED or promote(aet) == "int") ==
                               (bet in SIGNED or promote(bet) == "int") and "u32" not in (aet, bet)):
                pass
            else:
                if promote(aet) != cl:
                    at, aet = "%s(%s)" % (cl, at), cl
                if promote(bet) != cl and b.kind != "num":
                    bt, bet = "%s(%s)" % (cl, bt), cl
                ce = common(aet, bet)
        if a.kind == "num" and b.kind != "num" and op in ("+", "*", "&", "|", "^", "==", "!="):
            at, bt = bt, at
        result = "bool" if comparison else ce
        return "%s %s %s" % (self.paren(at), op, self.paren(bt)), result

    LOADS = {"ReadS8": "s8", "ReadU8": "u8", "ReadS16": "s16", "ReadU16": "u16",
             "ReadS32": "s32", "ReadU32": "u32", "ReadU64": "u64", "Read64": "u64"}
    FLOAT_OPS = {"FloatAdd": "+", "FloatSub": "-", "FloatMul": "*", "FloatDiv": "/"}

    def as_float(self, node):
        """A value used as a float: Float, its bits read as one."""
        if node.kind == "cast" and node.value == "u32":
            node = node.args[0]
        if node.kind == "call" and node.value in ("ReadU32", "ReadS32"):
            return "Load<Float>(%s)" % self.address(node.args[0]), "F"
        if node.kind == "num":
            return self.write(node, want_float=True)
        text, et = self.write(node)
        if et == "F":
            return text, "F"
        return self.to_type(text, et, self.lt(node), "F"), "F"

    def call(self, node, low):
        name, args = node.value, node.args
        if name == "Sx32":
            text, et = self.write(args[0], low=True)
            if low and et != "F":
                return text, et
            if et == "F":
                return "s32(%s.bits)" % self.paren(text), "s32"
            if et in ("s32",) or (promote(et) == "int" and et != "bool"):
                return text, "s32" if et == "int" else et
            return "s32(%s)" % text, "s32"
        if name in self.LOADS:
            return "Load<%s>(%s)" % (self.LOADS[name], self.address(args[0])), self.LOADS[name]
        if name in self.FLOAT_OPS:
            at, _ = self.as_float(args[0])
            bt, _ = self.as_float(args[1])
            return "%s %s %s" % (self.paren(at), self.FLOAT_OPS[name], self.paren(bt)), "F"
        if name == "FloatNeg":
            at, _ = self.as_float(args[0])
            return "-" + self.paren(at), "F"
        if name == "FloatValue":
            at, _ = self.as_float(args[0])
            return at, "F"
        if name == "FloatFromInt":
            text, et = self.write(args[0], low=True)
            if et == "F":
                text, et = "%s.bits" % self.paren(text), "u32"
            return "ToFloat(%s)" % (text if et == "s32" else "s32(%s)" % text), "F"
        if name == "IntFromFloat":
            at, _ = self.as_float(args[0])
            return "ToInt(%s)" % at, "s32"
        if name.startswith("Float") and name != "FloatBits":
            parts = []
            for a in args:
                if a.kind == "name" and a.value in ("true", "false"):
                    parts.append(a.value)
                    continue
                t, _ = self.as_float(a)
                parts.append("%s.bits" % self.paren(t))
            space = "lifted::" if name == "FloatMulAdd" and len(args) == 4 or \
                name not in HELPERS_GENERATED else "generated::"
            return "Float::Bits(%s%s(%s))" % (space, name, ", ".join(parts)), "F"
        if name == "Tick":
            return "LoopTick(c, 0x%08X)" % args[1].value, "void"
        space = "generated::" if name in HELPERS_GENERATED else "lifted::" if name in HELPERS_LIFTED else ""
        if name == "FloatMulAdd" and len(args) == 4:
            space = "lifted::"
        written = []
        for a in args:
            if a.kind == "name" and a.value in ("hi", "lo", "hi1", "lo1", "c", "true", "false"):
                written.append(a.value)
                continue
            t, et = self.write(a)
            lt = self.lt(a)
            if et == "F":
                t, et = "%s.bits" % self.paren(t), "u32"
            if et != lt and lt not in ("bool",):
                t = "%s(%s)" % (lt, t)
            written.append(t)
        return "%s%s(%s)" % (space, name, ", ".join(written)), self.lt(node)

    # ---- statements ---------------------------------------------------------
    STORES = {"Write8": "u8", "Write16": "u16", "Write32": "u32", "Write64": "u64"}

    def assignment(self, target, node):
        t = self.types.get(target, self.old_type(target))
        if t == "F":
            text, _ = self.as_float(node)
            return "%s = %s;" % (target, text)
        if t == "s32":
            if node.kind == "call" and node.value == "Sx32":
                text, et = self.write(node.args[0], low=True)
            else:
                text, et = self.write(node, low=True)
            if et == "F":
                text, et = "%s.bits" % self.paren(text), "u32"
            if et in ("u64", "s64", "u32") and not (node.kind == "num"):
                text = "s32(%s)" % text
            elif node.kind == "num":
                v = node.value & 0xFFFFFFFF
                sv = v - (1 << 32) if v >> 31 else v
                text = str(sv) if -10 < sv < 10 else ("0x%X" % sv if sv >= 0 else "-0x%X" % -sv)
                text += self.note_string(v) if v > 0xFFFF else ""
            return "%s = %s;" % (target, text)
        if t == "bool":
            text, et = self.write(node)
            if et == "F":
                text = "%s.bits" % self.paren(text)
            return "%s = %s;" % (target, text)
        text, et = self.write(node)
        lt = self.lt(node)
        if et == "F":
            text, et = "%s.bits" % self.paren(text), "u32"
        if not _same_conversion(et, lt, t):
            text = "%s(%s)" % (lt, text)
        return "%s = %s;" % (target, text)

    def statement(self, text):
        """One statement of the structured form, written again; raises
        ParseError for what it does not know."""
        text = text.strip()
        m = re.match(r"^if \((.*)\) (\w+) = (.*);$", text)
        if m and _balanced(m.group(1)):
            cond = self.condition(m.group(1))
            return "if (%s) %s" % (cond, self.assignment(m.group(2), self.fold(parse(m.group(3)))))
        m = re.match(r"^(\w+) = (.*);$", text)
        if m and liveness._WHOLE_NAME.match(m.group(1)):
            return self.assignment(m.group(1), self.fold(parse(m.group(2))))
        m = re.match(r"^(Write(?:8|16|32|64))\((.*)\);$", text)
        if m:
            node = self.fold(parse("%s(%s)" % (m.group(1), m.group(2))))
            if len(node.args) == 2:
                address = self.address(node.args[0])
                want = self.STORES[m.group(1)]
                value = node.args[1]
                if want == "u32" and self._floaty(value):
                    vt, _ = self.as_float(value)
                    return "Store(%s, %s);" % (address, vt)
                vt, et = self.write(value, low=True)
                if et == "F":
                    if want == "u32":
                        return "Store(%s, %s);" % (address, vt)
                    vt, et = "%s.bits" % self.paren(vt), "u32"
                if want == "u64" and et != "u64":
                    vt = "u64(%s)" % (vt if et == self.lt(value) or self.lt(value) == "u64"
                                      else "%s(%s)" % (self.lt(value), vt))
                elif want != "u64" and et != want:
                    if value.kind == "num":
                        bits = {"u8": 0xFF, "u16": 0xFFFF, "u32": 0xFFFFFFFF}[want]
                        v = value.value & bits
                        literal = str(v) if v < 10 else "0x%X" % v
                        vt = "%s(%s)" % (want, literal) if want != "u32" else (
                            literal + "u" if v >= 10 else "%du" % v)
                    else:
                        vt = "%s(%s)" % (want, vt)
                return "Store(%s, %s);" % (address, vt)
        if re.match(r"^\w+\(.*\);$", text):
            node = self.fold(parse(text[:-1]))
            out, _ = self.write(node)
            return out + ";"
        raise ParseError("statement %r" % text[:60])

    def _floaty(self, node):
        return (node.kind == "name" and self.types.get(node.value) == "F") or (
            node.kind == "call" and (node.value in self.FLOAT_OPS or node.value in ("FloatNeg",)))

    def condition(self, text):
        node = self.fold(parse(text))
        out, et = self.write(node)
        if et == "F":
            out = "%s.bits != 0" % self.paren(out)
        return out


def _same_conversion(et, lt, to):
    """Whether a value of type et, which converts to lt as the old value, also
    converts to `to` as the old value did (through lt)."""
    if et == lt or lt == to or (lt in ("int", "s32") and to == "int"):
        return True
    if {lt, to} in ({"u64", "s64"}, {"u32", "s32"}, {"u32", "int"}):
        return et not in ("u64", "s64") or {lt, to} == {"u64", "s64"}   # a reinterpretation
    if et in ("u8", "u16", "bool") and lt in ("u32", "u64", "s64", "int", "s32"):
        return True
    if et == "u32" and lt in ("u32", "u64", "s64"):
        return True
    width = {"s8": 8, "s16": 16, "s32": 32, "int": 32, "s64": 64}
    return _signed(et) and _signed(lt) and width.get(lt, 0) >= width.get(et, 99)


def _signed(t):
    return t in SIGNED or t in ("s8", "s16")


def _balanced(text):
    depth = 0
    for ch in text:
        depth += ch == "("
        depth -= ch == ")"
        if depth < 0:
            return False
    return depth == 0


def split_arguments(text):
    """The top-level comma-separated arguments of a call's inside."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(text[start:i].strip())
            start = i + 1
    out.append(text[start:].strip())
    return [a for a in out if a]


def reindent(lines):
    """Four spaces a brace."""
    out, depth = [], 1
    for line in lines:
        s = line.strip()
        if not s:
            continue
        lead = len(s) - len(s.lstrip("}"))
        if s.startswith("} else"):
            lead = 1
        depth -= lead
        label = re.match(r"^L_[0-9A-F]{8}:;$", s)
        out.append("    " * max(depth - (1 if label else 0), 0) + s)
        depth += s.count("{") - s.count("}") + lead
    return out


def split_statements(text):
    """`a; b;` -> ['a;', 'b;'] at the top level (braces kept whole)."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        elif ch == ";" and depth == 0:
            piece = text[start:i + 1].strip()
            if piece:
                out.append(piece)
            start = i + 1
    rest = text[start:].strip()
    if rest:
        out.append(rest)
    return out


# ---- the game ----------------------------------------------------------------

class Program:
    """A game (or overlay) loaded for drafting."""

    def __init__(self, game):
        import decomp as decomp_tool    # engine/tools/decomp.py: exact_parameters
        self.game = game
        self.database = game.load_database()
        elf = game.load_elf()
        section = elf.exec_sections[0]
        self.image = elf.section_data(section)
        self.base = section.addr
        lift.use_sections(lift_tool._other_sections(elf, section))
        lift.use_function_starts(f["addr"] for f in self.database["functions"])
        self.functions = {f["addr"]: f for f in self.database["functions"]}
        everything = self.database["functions"] + self.database.get("external_functions", [])
        self.starts = {f["addr"] for f in everything}
        self.strings = {e["addr"]: e["text"] for e in self.database.get("strings", ())}
        self.parameters, self.unknown_arity = decomp_tool.exact_parameters(
            self.database, self.image, self.base)
        found = calls.parameters(self.database, self.image, self.base)
        self.returns_int = found.returns_int
        self.returns_float = found.returns_float
        self.sets_v0 = found.sets_v0
        self.preserves_v0 = found.preserves_v0
        self.address_taken = found.address_taken
        self.names = {}
        self._called = None
        self._shipped = None
        for g in (game.base, game):
            if g is None:
                continue
            for address, (name, _source) in naming.load(g.path(os.path.join("config", "names.csv"))).items():
                self.names[address] = name
        for g in (game.base,):
            if g is not None:
                try:
                    base_db = g.load_database()
                    self.strings.update({e["addr"]: e["text"] for e in base_db.get("strings", ())})
                except Exception:
                    pass

    def shipped(self, address):
        """The function as the port ships it (src/lifted), or None."""
        if self._shipped is None:
            import decomp as decomp_tool
            self._shipped = decomp_tool.shipped_forms(self.game, list(self.functions))
        return self._shipped.get(address)

    def has_callers(self, address):
        if self._called is None:
            self._called = set()
            for f in self.database["functions"] + self.database.get("external_functions", []):
                self._called.update(f.get("calls", ()))
        return address in self._called

    def name_of(self, address):
        name = self.names.get(address)
        if name and re.match(r"^[A-Za-z_]\w*$", name):
            return name
        return "func_%08X" % address


def constant_name(name):
    if name.startswith("func_"):
        return "k_%s" % name[5:]
    return "k" + name[0].upper() + name[1:]


# ---- jump tables -----------------------------------------------------------------
#
# A `jr` through a register other than $ra is a block of its own kind,
# "switch": its successors are the places in the function a table (or an
# address constant) names - lift.jump_targets' superset - and the draft writes
# it as the lifted form runs it: the register read, the delay slot, a tick when
# the jump goes backward, then a goto to the case; a target outside the
# function is a tail transfer through a pointer, and one inside it that no
# table names stops the run (lifted::Trap) rather than going a wrong way.

_PLAIN_SUCCESSORS = structure._successors


def _successors_with_cases(block, blocks):
    out = _PLAIN_SUCCESSORS(block, blocks)
    for target in getattr(block, "cases", ()):
        if target in blocks and target not in out:
            out.append(target)
    return out


# Only blocks the draft makes carry `cases`: for every other block (and every
# other user of structure.py in this process) nothing changes.
structure._successors = _successors_with_cases


def jump_cases(program, code, start):
    """The function's own addresses a jr through a register may reach: words of
    the image that point at one of its instructions (its tables), and the
    address constants it builds - not its calls' return points or its entry,
    which jump_targets adds for the lifted form's sake, unless a word names
    them."""
    import bisect
    addresses = {ins.addr for ins in code}
    low, high = min(addresses), max(addresses) + 4
    words = lift._pointer_words(program.image, program.base)
    named = {w for w in words[bisect.bisect_left(words, low):bisect.bisect_left(words, high)]
             if w in addresses}
    returns = {ins.addr + 8 for ins in code if ins.is_call}
    found = lift.jump_targets(program.image, program.base, code)
    return sorted(t for t in found if t in named or (t not in returns and t != start))


def draft_blocks(program, code, start, end, ranges):
    """structure._blocks, with a jr through a register a "switch" block (its
    `jr` address, the register `reg` and the `cases` it may go to) where that
    refuses a jump table."""
    jumps = [ins for ins in code if ins.has_delay_slot and ins.mnemonic == "jr" and ins.rs != 31]
    if not jumps:
        return structure._blocks(code, start, end, ranges)
    inside = lambda address: any(first <= address < last for first, last in ranges)
    by_address = {ins.addr: ins for ins in code}
    for ins in jumps:
        slot = by_address.get(ins.addr + 4)
        if slot is None or structure._written_gpr(slot) == ins.rs:
            raise Refused("a jump table whose delay slot changes the jump's register")
    cases = [t for t in jump_cases(program, code, start) if inside(t)]
    leaders = {start} | {first for first, _last in ranges} | set(cases)
    for ins in code:
        if ins.has_delay_slot:
            if ins.mnemonic in ("bltzal", "bgezal", "bltzall", "bgezall"):
                raise Refused("linking branch")
            if not ins.is_call and ins.mnemonic not in ("jr", "jalr") and inside(ins.target):
                leaders.add(ins.target)
            if not ins.is_call:
                leaders.add(ins.addr + 8)
    slots = {ins.addr + 4 for ins in code if ins.has_delay_slot}
    if leaders & slots:
        raise Refused("a jump lands in a delay slot")
    leaders = sorted(a for a in leaders if inside(a))
    blocks = {}
    for i, first in enumerate(leaders):
        block = structure.Block(first)
        piece_end = next(last for f, last in ranges if f <= first < last)
        limit = min(leaders[i + 1], piece_end) if i + 1 < len(leaders) else piece_end
        address = first
        while address < limit:
            ins = by_address[address]
            if not ins.has_delay_slot:
                block.code.append(lift.statement(ins))
                address += 4
                continue
            slot = lift.statement(by_address[address + 4])
            m = ins.mnemonic
            after = address + 8
            link = "c.r[31] = 0x%08Xull;" % after
            if m == "jal":
                block.code += [slot, link, "lifted::Call(c, 0x%08Xu);" % ins.target]
                address = after
                continue
            if m == "jalr":
                block.code += ["{ u32 target = (u32)%s;" % lift._r(ins.rs), slot, link,
                               "lifted::Call(c, target); }"]
                address = after
                continue
            block.slot = slot
            if m == "jr" and ins.rs != 31:
                block.kind = "switch"
                block.jr, block.reg, block.cases = address, GPRS[ins.rs], cases
            elif m == "jr":
                block.kind = "return"
            elif m in ("j", "b"):
                if inside(ins.target):
                    block.kind, block.next = "jump", ins.target
                else:
                    block.kind, block.tail = "tail", ins.target
            else:
                block.kind = "cond"
                block.condition = lift._CONDITIONS[m] % {"a": lift._r(ins.rs), "b": lift._r(ins.rt)}
                block.likely = m.endswith("l")
                block.taken = ins.target
                block.next = after
            address = after
            break
        else:
            block.next = limit
        blocks[first] = block
    return blocks


# ---- ticks -----------------------------------------------------------------------
#
# The check compares the draft's loop ticks with the form the port ships
# (src/lifted): the structured form where that verified, ticking at its loops'
# heads and on the gotos it writes backward - which depend on how its emitter
# laid the function out, and that on the size of each block it saw - else the
# plain lifted form, ticking whenever a backward branch's target is reached.
# The draft does the same: laid out with the shipped form's block sizes, or a
# tick at the entry of each block the plain form ticks at.

_SHIPPED_FORMS = (dict(elide=True, readable=True), dict(elide=True), dict(elide=False))
_TICK_SKELETON = re.compile(r"Tick\(c,0x([0-9A-F]{8})u?\)|\bL_([0-9A-F]{8}):|goto L_([0-9A-F]{8})")


def tick_skeleton(text):
    """The ticks, labels and gotos of a function, in order: what its layout is,
    as far as ticking goes."""
    out = []
    for line in text.splitlines():
        for m in _TICK_SKELETON.finditer(line):
            if m.group(1):
                out.append(("goto tick" if "goto" in line else "tick", m.group(1)))
            elif m.group(2):
                out.append(("label", m.group(2)))
            else:
                out.append(("goto", m.group(3)))
    return out


def shipped_layout(program, func, code, ranges):
    """("plain", {addresses it ticks at}), ("structured", {block: (statements,
    has a delay slot)} as its emitter saw them), or (None, None) when the
    shipped form is not found or not reproduced."""
    text = program.shipped(func["addr"])
    if text is None:
        return None, None
    if "auto out = " not in text:
        return "plain", {int(a, 16) for a in
                         re.findall(r"^\s*lifted::Tick\(c, 0x([0-9A-F]{8})u\);$", text, re.M)}
    start, end = func["addr"], func["end"]
    chunks = tuple(func.get("chunks", ()))
    want = tick_skeleton(text)
    for options in _SHIPPED_FORMS:
        try:
            again = structure.structure_function(program.image, program.base, start, end,
                                                 strings=program.strings, chunks=chunks, **options)
        except lift.Refused:
            continue
        if tick_skeleton(again) != want:
            continue
        # The blocks as structure_function had them when it laid them out.
        blocks = structure._blocks(code, start, end, ranges)
        if options.get("readable"):
            slots = structure._save_slots(code, start)
            elide = options["elide"] and slots is not None
            elide = elide and not any(
                b.kind == "tail" or (b.taken is not None and b.taken not in blocks)
                or (b.next is not None and b.next not in blocks and b.kind != "return")
                for b in blocks.values())
            structure._prepare_readable(blocks, elide, slots)
        return "structured", {a: (len([s for s in b.code if s]), bool(b.slot))
                              for a, b in blocks.items()}
    return None, None


class DraftEmitter(structure._Emitter):
    """structure's emitter, laying the function out as the shipped form's did
    (`sizes`: its blocks' statement counts, which decide what is copied and
    what is emitted at a loop's exit), and writing a switch block with
    `render_switch(block, pad)`."""

    def __init__(self, blocks, start, end, sizes=None, render_switch=None):
        self.sizes = sizes
        self.render_switch = render_switch
        super().__init__(blocks, start, end)
        if any(b.kind == "switch" for b in blocks.values()):
            # A switch can leave the function (a target outside it): its block
            # reaches the exit too, for the post-dominators.
            reachable = set(self.order)
            exit_node = "exit"
            rsuccs = {exit_node: []}
            for a in reachable:
                rsuccs.setdefault(a, [])
                outs = list(self.succs[a])
                if not outs or blocks[a].kind in ("return", "tail", "switch") or (
                        blocks[a].kind in ("fall", "cond") and blocks[a].next not in blocks):
                    outs = outs + [exit_node]
                for s in outs:
                    rsuccs.setdefault(s, []).append(a)
            rorder = structure._reverse_postorder(exit_node, rsuccs)
            rpred = {n: [] for n in rorder}
            for n in rorder:
                for s in rsuccs.get(n, []):
                    if s in rpred:
                        rpred[s].append(n)
            self.ipdom = structure._dominators(rorder, rpred, exit_node)

    def _size(self, node):
        if self.sizes is not None and node in self.sizes:
            return self.sizes[node]
        block = self.blocks[node]
        return len([s for s in block.code if s]), bool(block.slot)

    def _duplicable(self, node):
        block = self.blocks.get(node)
        if block is None or node in self.headers or self.copies_left <= 0:
            return False
        if self._size(node)[0] > 6 or block.kind == "cond":
            return False
        self.copies_left -= 1
        return True

    def _returns_soon(self, node, budget=6):
        block = self.blocks.get(node)
        if block is None or node in self.headers:
            return False
        statements, slot = self._size(node)
        size = statements + (1 if slot else 0)
        if size > budget:
            return False
        if block.kind in ("return", "tail"):
            return True
        if block.kind in ("fall", "jump") and block.next in self.blocks:
            return self._returns_soon(block.next, budget - size)
        return False

    def _chain(self, node, stop, loops, depth, copy=False):
        block = self.blocks[node]
        if block.kind != "switch":
            return super()._chain(node, stop, loops, depth, copy)
        pad = "    " * depth
        self.emitted.add(node)
        lines = [] if copy else ["@L_%08X" % node]
        lines += [pad + s for s in block.code if s]
        if block.slot:
            lines.append(pad + block.slot)
        self.labels.update(t for t in block.cases if t in self.blocks)
        lines += self.render_switch(block, pad)
        return lines, None


# ---- one function --------------------------------------------------------------

_CALL = re.compile(r"^out\(\); Call\(c, 0x([0-9A-F]{8})u\); in\(\);$")
_POINTER_CALL = re.compile(r"^out\(\); Call\(c, target\);(?: in\(\);)? \}(?: in\(\);)?$")
_FRAME = re.compile(r"^sp = Sx32\(sp \+ 0x([0-9A-F]+)u\);$")
_LINK = re.compile(r"^ra = 0x[0-9A-F]+ull;$")
FLOAT_ARG = "FloatArgument"    # marks a float argument while temporaries fold
_INVOKE = re.compile(r"^(?:(\w+) = )?(Invoke\w*)\((.*)\);$")
_CAPTURE = re.compile(r"^(\w+) = (?:c\.\w+(?:\[\d+\])?|Float::Bits\(c\.f\[\d+\]\));$")


def draft(program, address, constants):
    """(C++ of the function, its entry and DECOMP line, notes) for one function."""
    func = program.functions.get(address)
    if func is None:
        raise Refused("not a function the analysis knows")
    image, base = program.image, program.base
    start, end = func["addr"], func["end"]
    chunks = tuple(func.get("chunks", ()))
    try:
        lift.lift_function(image, base, start, end, chunks)
    except lift.Refused as exc:
        raise Refused("the lifter refuses it: %s" % exc)
    ranges = [(start, end)] + sorted((s, e) for s, e in chunks if e > s)
    code = []
    for first, last in ranges:
        words = struct_module.unpack_from("<%dI" % ((last - first) // 4), image, first - base)
        code += [DISASM.decode(word, first + 4 * i) for i, word in enumerate(words)]
    try:
        blocks = draft_blocks(program, code, start, end, ranges)
    except lift.Refused as exc:
        raise Refused(str(exc))
    switches = [b for b in blocks.values() if b.kind == "switch"]
    layout, layout_info = shipped_layout(program, func, code, ranges)
    if switches and layout is None:
        # Lifted afresh, a function with a jump table is the plain form (the
        # structured one refuses it): it ticks at its backward branches' targets.
        layout, layout_info = "plain", {
            ins.target for ins in code
            if ins.has_delay_slot and not ins.is_call and ins.mnemonic not in ("jr", "jalr")
            and any(f <= ins.target < l for f, l in ranges) and ins.target <= ins.addr}
    if switches and layout != "plain":
        raise Refused("a jump table, and no plain lifted form shipped to tick as")
    if layout == "plain" and any(a not in blocks for a in layout_info):
        raise Refused("the lifted form ticks where the draft has no block")
    slots = save_slots(code)
    if slots is None:
        raise Refused("it changes a callee-saved register it does not save")
    float_slots = float_save_slots(code)

    def float_spill(text):
        m = _FLOAT_SAVE.match(text) or _FLOAT_RESTORE.match(text)
        return bool(m) and (m.group("reg"), int(m.group("off") or "0", 16)) in float_slots
    for b in blocks.values():
        targets = [t for t in (b.tail, b.taken, b.next) if t is not None and t not in blocks]
        for t in targets:
            if b.kind == "return" and t == b.next:
                continue
            if t not in program.starts and not (b.kind in ("fall",) and t == end):
                raise Refused("a tail transfer into another function's body (0x%08X)" % t)
            if b.kind in ("fall", "cond") and t == b.next and t not in program.starts:
                raise Refused("it runs off its end")

    notes = []

    # Statements in local-variable form, saves elided.
    gprs, fprs, scalars = set(), set(), set()
    frame = set()

    def finish(text):
        text = structure.tidy(structure._localize(text, gprs, fprs, scalars))
        if structure._TAKES_CONTEXT.search(text) and "out();" not in text:
            text = "out(); %s in();" % text.strip()
        return text

    for block in blocks.values():
        out = []
        for s in block.code:
            if not s:
                continue
            for piece in [finish(s)]:
                if structure._is_spill(piece, slots) or _LINK.match(piece) or float_spill(piece):
                    continue
                m = _FRAME.match(piece)
                if m:
                    frame.add(int(m.group(1), 16))
                    continue
                out.append(piece)
        block.code = out
        if block.slot:
            block.slot = finish(block.slot)
            m = _FRAME.match(block.slot)
            if structure._is_spill(block.slot, slots) or _LINK.match(block.slot) or \
                    float_spill(block.slot):
                block.slot = ""
            elif m:
                frame.add(int(m.group(1), 16))
                block.slot = ""
        if block.condition:
            block.condition = finish(block.condition)
    for block in switches:
        gprs.add(GPRS.index(block.reg))
    sizes = {(1 << 32) - v for v in frame if v & 0x80000000}
    releases = {v for v in frame if not v & 0x80000000}
    if len(sizes) > 1 or (sizes and releases - sizes):
        raise Refused("its stack frame changes size")
    frame_size = sizes.pop() if sizes else 0

    # Calls: what they pass, and which results are read.
    every = [s for b in blocks.values() for s in b.code + [b.slot or "", b.condition or ""]]
    for s in every:
        if re.search(r"\b(Syscall|Cop2Move|Vcallms|Trap)\(", s) or re.search(r"\bc\.(?!r\[|f\[)", s) \
                or "c.rh[" in s or re.search(r"\bc\.(?:vf|vi|vc)\b", s):
            raise Refused("VU0, 128-bit registers, a syscall or a trap")
    gprs.discard(0)
    names = {GPRS[i] for i in gprs} | {"f%d" % i for i in fprs} | set(scalars)
    names.discard("ra")

    # What a call to a callee of unknown arity passes (one through a pointer,
    # or one that is itself variadic or calls through one): the argument
    # registers this function names - not all eight and eight.
    def call_args(target):
        if target is None or target in program.unknown_arity or target not in program.parameters:
            live = [i for i, r in enumerate(ARG_GPRS) if r in names] + \
                   [8 + i for i, r in enumerate(ARG_FPRS) if r in names]
        else:
            live = program.parameters[target]
        ints = [i for i in live if i < 8]
        floats = [i - 8 for i in live if i >= 8]
        args = list(ARG_GPRS[:max(ints) + 1]) if ints else []
        args += list(ARG_FPRS[:max(floats) + 1]) if floats else []
        return args

    def switch_use(block):
        """What a switch block's end reads: the jump's register, and the
        arguments a tail transfer through it passes."""
        return ("USE", None, [block.reg] + call_args(None))

    callees = set()
    for block in blocks.values():
        new = []
        pending_pointer = None
        for s in block.code:
            m = _CALL.match(s)
            if m:
                target = int(m.group(1), 16)
                callees.add(target)
                new.append(("CALL", target, call_args(target)))
                continue
            m = re.match(r"^\{ u32 target = \(u32\)(\w+);$", s)
            if m:
                pending_pointer = m.group(1)
                new.append("{ const u32 target = u32(%s);" % m.group(1))
                continue
            if pending_pointer and _POINTER_CALL.match(s):
                new.append(("CALL", None, call_args(None)))
                new.append("}")
                pending_pointer = None
                continue
            if "out();" in s or "in();" in s:
                raise Refused("a statement that hands over the context: %s" % s[:50])
            new.append(s)
        block.code = new

    # The result: what callers read after calling it (int_returning,
    # float_returning); else $v0 set by the function itself - not left by a
    # call - on every path to a return, which reads as a result a person
    # wrote (`return 0;`). A callee's $v0 passed on counts when that callee
    # returns an int.
    if address in program.returns_float and address in program.returns_int:
        returns = "int"
        notes.append("callers read both $v0 and $f0 after it: drafted as int")
    elif address in program.returns_float:
        returns = "float"
    elif address in program.returns_int:
        returns = "int"
    elif (set_on_return(blocks, start, program.returns_int, program.sets_v0)
          or (set_on_return(blocks, start, program.returns_float, (), "f0")
              and set_on_return(blocks, start, (), (), "f0", unread=True))):
        # No caller says. A result left undeclared is never compared, one
        # declared needlessly only compares more: so a register set on every
        # path counts, $f0 as much as $v0 - $f0 only when nothing in the
        # function reads its last value again (else it is a temporary). Both
        # set, $f0 wins when $v0's last value is read again ($v0 is often an
        # address on the way to a float).
        v0 = set_on_return(blocks, start, program.returns_int, program.sets_v0)
        f0 = set_on_return(blocks, start, program.returns_float, (), "f0") and             set_on_return(blocks, start, (), (), "f0", unread=True)
        if f0 and (not v0 or not set_on_return(blocks, start, (), (), "v0", unread=True)):
            returns = "float"
            notes.append("no caller is seen reading its result, but it sets $f0 on every path%s: "
                         "drafted as float" % (" (and $v0, which it reads again)" if v0 else ""))
        else:
            returns = "int"
            notes.append("no caller is seen reading its result, but it sets $v0 on every path%s: "
                         "drafted as int" % (" (and $f0: check which)" if f0 else ""))
    else:
        returns = "void"
        if address in program.address_taken or not program.has_callers(address):
            notes.append("no caller is seen calling it directly: drafted as void, which "
                         "may be int or float (its callers through pointers would say)")
    returned = {"int": {"v0"}, "float": {"f0"}, "void": set()}[returns]

    # Liveness: a call reads its arguments and sets what a callee may set.
    # A callee that leaves $v0 alone (calls.preserves_v0): what the function
    # had there before the call it has after it - the call does not set it.
    by_constant = {name: target for target, name in constants.items()}

    def call_defs(target):
        if target is not None and target in program.preserves_v0:
            return set(CALLER_SAVED) - {"v0"}
        return set(CALLER_SAVED)

    def uses_defs(s):
        if isinstance(s, tuple):
            if s[0] == "USE":
                return set(s[2]), set()
            return set(s[2]) | ({"target"} if s[1] is None else set()), call_defs(s[1])
        m = _INVOKE.match(s)
        if m:
            callee = split_arguments(m.group(3))[1:2]
            return liveness.names(m.group(3)) | ({"target"} if "target" in m.group(3) else set()), \
                call_defs(by_constant.get(callee[0]) if callee else None)
        m = _CAPTURE.match(s)
        if m:
            return set(), {m.group(1)}
        u, d = _PLAIN_USES_DEFS(s, names, returned)
        if re.match(r"^\s*(?:lifted::)?(Divide\(|Multiply\(.*, false\);)", s):
            u = u - liveness.outputs(s)      # it sets hi and lo without reading them
        return u, d

    synced = set(names)
    succs = {a: structure._successors(b, blocks) for a, b in blocks.items()}

    def live_out():
        use, define, leaving = {}, {}, {}
        for a, b in blocks.items():
            seq = list(b.code)
            if b.condition:
                seq.append("if (%s)" % b.condition)
            if b.slot:
                seq.append(b.slot)
            if b.kind == "return":
                seq.append("leave(); return;")
            elif b.kind == "switch":
                seq.append(switch_use(b))
            elif b.kind == "tail" or (b.next is not None and b.next not in blocks
                                      and b.kind in ("fall", "jump", "cond")) or (
                    b.taken is not None and b.taken not in blocks):
                t = b.tail if b.kind == "tail" else (b.taken if b.taken not in blocks else b.next)
                seq.append(("CALL", t, call_args(t)))
                seq.append("leave(); return;")
            u, d = set(), set()
            for s in seq:
                su, sd = uses_defs(s)
                u |= su - d
                d |= sd
            use[a], define[a] = u, d
        live_in = {a: set(use[a]) for a in blocks}
        out = {a: set() for a in blocks}
        changed = True
        while changed:
            changed = False
            for a in blocks:
                new_out = set()
                for s in succs.get(a, ()):
                    new_out |= live_in.get(s, set())
                if new_out != out[a]:
                    out[a] = new_out
                    changed = True
                new_in = use[a] | (new_out - define[a])
                if new_in != live_in[a]:
                    live_in[a] = new_in
                    changed = True
        return out, live_in

    live, live_in = live_out()

    def captures_after(block, index, live_after_block):
        """The registers live right after statement `index` of `block`."""
        live_now = set(live_after_block)
        seq_after = block.code[index + 1:]
        tail = []
        if block.condition:
            tail.append("if (%s)" % block.condition)
        if block.slot:
            tail.append(block.slot)
        if block.kind == "return":
            tail.append("leave(); return;")
        elif block.kind == "switch":
            tail.append(switch_use(block))
        for s in reversed(seq_after + tail):
            su, sd = uses_defs(s)
            live_now = (live_now - sd) | su
        return live_now

    # The caller-saved registers whose local may differ from the context's: set
    # by the function itself since the context last had them (the entry, a
    # call that passed them or after which they were read back).
    context_gprs = set(GPRS) & set(CALLER_SAVED)

    def dirty_after(s, dirty):
        if isinstance(s, tuple):
            return dirty - context_gprs
        for piece in split_statements(s):
            m = re.match(r"^(\w+) = ", piece)
            if _CAPTURE.match(piece):
                dirty = dirty - {m.group(1)}
            elif m and m.group(1) in context_gprs:
                dirty = dirty | {m.group(1)}
            dirty = dirty | (liveness.outputs(piece) & context_gprs)
        return dirty

    dirty_in = {a: set() for a in blocks}
    changed = True
    while changed:
        changed = False
        for a, b in blocks.items():
            d = set(dirty_in[a])
            for s in b.code + ([b.slot] if b.slot else []):
                d = dirty_after(s, d)
            for t in succs[a]:
                if not d <= dirty_in[t]:
                    dirty_in[t] |= d
                    changed = True

    for a, block in blocks.items():
        new = []
        dirty = set(dirty_in[a])
        for i, s in enumerate(block.code):
            before, dirty = dirty, dirty_after(s, dirty)
            if not isinstance(s, tuple):
                new.append(s)
                continue
            _k, target, args = s
            after = captures_after(block, i, live[a] if block.kind != "tail" else set())
            kept = []
            if target is not None and target in program.preserves_v0 and "v0" in after:
                # The callee leaves $v0 alone and the function reads it after
                # the call: what it had there goes into the context, and is read
                # back after (so a callee that does set it, as the check's
                # stand-ins do, is read as the lifted form reads it).
                after.discard("v0")
                kept = ["v0"]
                if "v0" in before:
                    new.append("{ c.r[2] = v0; }")
            elif target is not None and target in program.preserves_v0:
                after.discard("v0")
            # Any other register read from the context after the call, which the
            # function set itself and does not pass: a callee may leave it as it
            # was (0x0068FA90's keeps the block in $a3 across one), so what the
            # function had there goes into the context first.
            for r in sorted(after & before):
                if r not in args and r != "v0":
                    new.append("{ c.r[%d] = %s; }" % (GPRS.index(r), r))
            if target is not None and target not in constants:
                constants[target] = constant_name(program.name_of(target))
            callee = constants[target] if target is not None else "target"
            call_text = "%s, %s" % ("c", callee) + "".join(
                ", " + (FLOAT_ARG + "(%s)" % x if x.startswith("f") else x) for x in args)
            extra = []
            if "v0" in after:
                text = "v0 = Invoke(%s);" % call_text
                after.discard("v0")
            elif "f0" in after:
                text = "f0 = InvokeFloat(%s);" % call_text
                after.discard("f0")
            else:
                text = "Invoke(%s);" % call_text
            for r in kept + sorted(after & set(CALLER_SAVED)):
                if r.startswith("f"):
                    extra.append("%s = Float::Bits(c.f[%s]);" % (r, r[1:]))
                elif r in ("hi", "lo", "fcc"):
                    extra.append("%s = c.%s;" % (r, r))
                else:
                    extra.append("%s = c.r[%d];" % (r, GPRS.index(r)))
            new.append(text)
            new += extra
        block.code = new

    # Fold single-use temporaries, then drop dead plain assignments.
    for block in blocks.values():
        block.code = structure.fold_constants(block.code)
    live, live_in = live_out()
    for a, block in blocks.items():
        later = [block.slot] if block.slot else []
        # What the block's end reads: the result as it returns, a tail call's
        # arguments.
        after = set(live[a])
        if block.kind == "return":
            after |= returned
        elif block.kind == "tail":
            after |= set(call_args(block.tail)) | returned
        elif block.kind == "switch":
            after |= set(switch_use(block)[2])
        block.code, block.condition = liveness.fold(block.code, block.condition,
                                                    after, synced, returned, later)
    for _round in range(4):
        live, live_in = live_out()
        changed = False
        for a, block in blocks.items():
            keep = []
            live_now = set(live[a])
            tail = []
            if block.condition:
                tail.append("if (%s)" % block.condition)
            if block.slot:
                tail.append(block.slot)
            if block.kind == "return":
                tail.append("leave(); return;")
            elif block.kind == "tail":
                tail.append(("CALL", block.tail, call_args(block.tail)))
            elif block.kind == "switch":
                tail.append(switch_use(block))
            for s in reversed(tail):
                su, sd = uses_defs(s)
                live_now = (live_now - sd) | su
            for s in reversed(block.code):
                m = liveness._SIMPLE.match(s) or re.match(r"^\s*(\w+) = (c\.\w+(?:\[\d+\])?|Float::Bits\(c\.f\[\d+\]\));$", s)
                if m and m.group(1) not in live_now and not re.search(r"\bInvoke", s) \
                        and m.group(1) not in ("sp",):
                    changed = True
                    continue
                su, sd = uses_defs(s)
                live_now = (live_now - sd) | su
                keep.append(s)
            block.code = list(reversed(keep))
        if not changed:
            break
    live, live_in = live_out()
    # A register set once in the whole function, to a constant, and not live
    # at its entry: every use is reached from that one definition - the
    # constant (an address's upper half, set before a branch, say).
    defs = {}
    for b in blocks.values():
        for s in b.code + ([b.slot] if b.slot else []):
            for piece in split_statements(s):
                for r in set(re.findall(r"\b(%s) = " % liveness.REGISTER, piece)) | liveness.outputs(piece):
                    defs.setdefault(r, []).append((s, piece))
    # Not one read where no statement's text names it: the result, a tail
    # transfer's arguments, a switch's register.
    read_unwritten = set(returned)
    for b in blocks.values():
        if b.kind == "switch":
            read_unwritten |= set(switch_use(b)[2])
        for t in (b.tail, b.taken, b.next):
            if t is not None and t not in blocks:
                read_unwritten |= set(call_args(t))
    for r, found in defs.items():
        if len(found) != 1 or r in live_in[start] or r == "sp" or r in read_unwritten:
            continue
        whole, piece = found[0]
        m = re.match(r"^(\w+) = (0x[0-9A-F]+ull|\d+);(?:  /\*.*\*/)?$", piece)
        if not m or m.group(1) != r or whole.strip() != piece:
            continue
        use = re.compile(r"\b%s\b(?!\s*=[^=])" % r)
        for b in blocks.values():
            b.code = [use.sub("(%s)" % m.group(2), x) for x in b.code if x is not whole]
            if b.slot is whole:
                b.slot = ""
            elif b.slot:
                b.slot = use.sub("(%s)" % m.group(2), b.slot)
            if b.condition:
                b.condition = use.sub("(%s)" % m.group(2), b.condition)
    live, live_in = live_out()
    entry_live = live_in[start]
    params = [r for r in ARG_GPRS if r in entry_live]
    fparams = [r for r in ARG_FPRS if r in entry_live]
    if params:
        params = list(ARG_GPRS[:ARG_GPRS.index(params[-1]) + 1])
    if fparams:
        fparams = list(ARG_FPRS[:ARG_FPRS.index(fparams[-1]) + 1])
    from_context = sorted(r for r in entry_live - set(params) - set(fparams)
                          if r not in ("sp", "target"))

    # Types: a register every value of which is a sign-extended word is an s32.
    statements = [s for b in blocks.values() for s in b.code + ([b.slot] if b.slot else [])]
    assigned = {}
    for s in statements:
        for piece in split_statements(s):
            m = re.match(r"^(?:if \(.*\) )?(\w+) = (.*);$", piece)
            if m and liveness._WHOLE_NAME.match(m.group(1)):
                assigned.setdefault(m.group(1), []).append(m.group(2))
            for out_reg in liveness.outputs(piece):
                assigned.setdefault(out_reg, []).append(None)
    used = set()
    for s in statements + [b.condition for b in blocks.values() if b.condition]:
        used |= liveness.names(s)
    used |= set(params) | set(fparams) | set(from_context)
    for block in switches:
        used |= set(switch_use(block)[2])
    used.discard("sp")
    used.discard("ra")
    writer = Writer({}, program.strings, constants)
    words = {r for r in used if not r.startswith("f") or r in ("fcc",)} - set(from_context)
    words -= {"hi", "lo", "hi1", "lo1", "acc", "sa", "fcc"}
    parsed = {}
    changed = True
    while changed:
        changed = False
        for r in list(words):
            for expr in assigned.get(r, ()):
                if expr is None:
                    ok = False
                else:
                    if re.match(r"^Invoke\w*\(", expr):
                        ok = expr.startswith("Invoke(")
                    elif expr.startswith("c."):
                        ok = False
                    else:
                        try:
                            node = parsed.get(expr)
                            if node is None:
                                node = parsed[expr] = writer.fold(parse(expr))
                            ok = writer.is_word(node, words)
                        except ParseError:
                            ok = False
                if not ok:
                    words.discard(r)
                    changed = True
                    break
    types = {}
    for r in used:
        if re.match(r"^f\d+$", r):
            types[r] = "F"
        elif r == "fcc":
            types[r] = "bool"
        elif r in ("acc", "sa"):
            types[r] = "u32"
        else:
            types[r] = "s32" if r in words else "u64"
    writer.types = types

    # Write each statement over the typed locals.
    def rewrite(s):
        pieces = split_statements(s)
        out = []
        for piece in pieces:
            m = _INVOKE.match(piece)
            if m:
                out.append(write_invoke(m))
                continue
            m = re.match(r"^\{ c\.r\[(\d+)\] = (.+); \}$", piece)
            if m:
                # A register handed to a callee that leaves it alone: as an
                # argument is placed, sign-extended where it is a word.
                text = write_invoke(_INVOKE.match("Invoke(c, x, %s);" % m.group(2)))
                out.append("c.r[%s] = %s;" % (m.group(1), text[len("Invoke(c, x, "):-2]))
                continue
            m = re.match(r"^(\w+) = c\.r\[(\d+)\];$", piece)
            if m:
                out.append("%s = %s(c.r[%s]);" % (m.group(1), types.get(m.group(1), "u64"), m.group(2))
                           if types.get(m.group(1)) == "s32" else piece)
                continue
            if piece in ("}",):
                out.append(piece)
                continue
            m = re.match(r"^\{ const u32 target = u32\((\w+)\);$", piece)
            if m:
                out.append("{ const u32 target = %s;" % (
                    m.group(1) if types.get(m.group(1)) == "s32" else "u32(%s)" % m.group(1)))
                continue
            if piece.startswith("const u32 target") or piece.startswith("Float::Bits") or \
                    re.match(r"^\w+ = Float::Bits\(c\.f", piece) or re.match(r"^\w+ = c\.\w+;$", piece):
                out.append(piece)
                continue
            try:
                out.append(writer.statement(piece))
            except ParseError as exc:
                raise Refused("a statement the draft cannot write: %s (%s)" % (piece[:60], exc))
        return " ".join(out)

    def write_invoke(m):
        target, how, inside = m.groups()
        args = split_arguments(inside)
        written = args[:2]
        for a in args[2:]:
            if a.startswith(FLOAT_ARG + "("):
                try:
                    text, _ = writer.as_float(writer.fold(parse(a[len(FLOAT_ARG) + 1:-1])))
                except ParseError as exc:
                    raise Refused("an argument the draft cannot write: %s (%s)" % (a, exc))
                written.append(text)
                continue
            try:
                node = writer.fold(parse(a))
                text, et = writer.write(node)
            except ParseError as exc:
                raise Refused("an argument the draft cannot write: %s (%s)" % (a, exc))
            if node.kind == "num" and is_word_value(node.value):
                v = node.value & ((1 << 64) - 1)
                v = v - (1 << 64) if v >> 63 else v      # an int: sign-extended as passed
                written.append(str(v) if -10 < v < 10 else "%s0x%X" % ("-" if v < 0 else "", abs(v))
                               + (writer.note_string(v) if v > 0xFFFF else ""))
                continue
            if et == "F":
                text, et = "%s.bits" % writer.paren(text), "u32"
            lt = writer.lt(node)
            if not _same_conversion(et, lt, "u64"):
                text = "u64(%s(%s))" % (lt, text)
            elif et in ("u32", "bool", "float"):
                text = "u64(%s)" % text      # Register(u32) would sign-extend it
            written.append(text)
        call = "%s(%s);" % (how, ", ".join(written))
        if target is None:
            return call
        return "%s = %s" % (target, call)

    for block in blocks.values():
        block.code = [rewrite(s) for s in block.code]
        if block.slot:
            block.slot = rewrite(block.slot)
        if block.condition:
            try:
                block.condition = writer.condition(block.condition)
            except ParseError as exc:
                raise Refused("a condition the draft cannot write: %s" % exc)

    def render_switch(block, pad):
        """A jr through a register, as the lifted form runs it."""
        value = "u32(%s)" % block.reg
        cases = [t for t in block.cases if t in blocks]
        out = [pad + "if (%s <= 0x%08Xu) LoopTick(c, %s);  // a jump backward" % (value, block.jr, value)]
        if cases:
            out.append(pad + "switch (%s) {" % value)
            out += [pad + "case 0x%08Xu: goto L_%08X;" % (t, t) for t in cases]
            out.append(pad + "default: break;")
            out.append(pad + "}")
        out.append(pad + "if (%s) lifted::Trap(%s);  // in this function, but no table names it"
                   % (" || ".join("(%s >= 0x%08Xu && %s < 0x%08Xu)" % (value, f, value, l)
                                  for f, l in ranges), value))
        call_text = "c, %s%s" % (value, "".join(", " + x for x in call_args(None)))
        if returns == "int":
            out.append(pad + "return Invoke(%s);  // a tail transfer" % call_text)
        elif returns == "float":
            out.append(pad + "return InvokeFloat(%s);  // a tail transfer" % call_text)
        else:
            out.append(pad + "Invoke(%s); return;  // a tail transfer" % call_text)
        return out

    if layout == "plain":
        # The plain form ticks wherever a backward branch lands, however it is
        # reached: so does the draft, first thing in that block.
        for head in sorted(layout_info):
            blocks[head].code.insert(0, "LoopTick(c, 0x%08X);" % head)
    emitter = DraftEmitter(blocks, start, end, layout_info if layout == "structured" else None,
                           render_switch)
    body = emitter.emit(start, None, [], 1)
    for node in emitter.order:
        if node not in emitter.emitted:
            body += emitter.emit(node, None, [], 1)
    if layout == "plain":
        body = [line for line in body
                if not re.match(r"^\s*lifted::Tick\(c, 0x[0-9A-F]{8}u\);$", line)]
    else:
        # As structure_function tidies it: loop_guards knows a loop's head by
        # its `Tick(c, ` (and makes `while (C) { Tick; ...}` of it, which ticks
        # only when C holds - as the shipped form does).
        body = [line.replace("lifted::Tick(c, ", "Tick(c, ") for line in body]
    lines = []
    for line in body:
        if line.startswith("@L_"):
            label = int(line[3:], 16)
            if label in emitter.labels:
                tick = "Tick(c, 0x%08Xu);" % label
                if lines and lines[-1].strip().endswith(tick):
                    lines.insert(len(lines) - 1, "L_%08X:;" % label)
                else:
                    lines.append("L_%08X:;" % label)
            continue
        lines.append(line)
    lines = structure.drop_empty_else(structure.hoist_delay_slots(lines))
    lines = structure.loop_guards(structure.loops_to_do_while(structure.invert_empty_then(lines)))
    if layout != "plain":
        lines = structure.tick_backward_gotos(lines)

    result_type = {"int": "s32", "float": "Float", "void": "void"}[returns]
    result_value = {"int": "v0", "float": "f0", "void": ""}[returns]
    if returns == "int" and "v0" not in types:
        types["v0"] = "s32"
    if returns == "float" and "f0" not in types:
        types["f0"] = "F"

    def tail_call(target):
        args = call_args(target)
        if target not in constants:
            constants[target] = constant_name(program.name_of(target))
        callee = constants[target]
        call_text = "c, %s%s" % (callee, "".join(", " + x for x in args))
        if returns == "int":
            return "return Invoke(%s);" % call_text
        if returns == "float":
            return "return InvokeFloat(%s);" % call_text
        return "Invoke(%s); return;" % call_text

    final = []
    for line in lines:
        pad = line[:len(line) - len(line.lstrip())]
        s = line.strip()
        if s == "out(); return;":
            if returns == "void":
                final.append(pad + "return;")
            elif returns == "int" and types.get("v0") != "s32":
                final.append(pad + "return s32(v0);")
            else:
                final.append(pad + "return %s;" % result_value)
            continue
        m = re.match(r"^out\(\); lifted::TailCall\(c, 0x([0-9A-F]{8})u, entry_ra, entry_sp\); return;(.*)$", s)
        if m:
            target = int(m.group(1), 16)
            callees.add(target)
            final.append(pad + tail_call(target) + m.group(2))
            continue
        if "out();" in s or "in();" in s or "entry_ra" in s:
            raise Refused("a transfer the draft cannot write: %s" % s[:60])
        s = re.sub(r"\b(?:lifted::)?Tick\(c, (0x[0-9A-F]+)u\);", r"LoopTick(c, \1);", s)
        final.append(pad + s)

    # The stack frame: its slots read as the frame's.
    text = "\n".join(final)
    if layout == "structured" and tick_skeleton(text) != tick_skeleton(program.shipped(address)):
        notes.append("its loop ticks are not laid out as the lifted form's: check them")
    elif layout is None:
        notes.append("no shipped lifted form to tick as: its loop ticks may differ")
    if frame_size:
        text = re.sub(r"\bsp \+ (0x[0-9A-F]+)u\b", r"frame.at(\1)", text)
        text = re.sub(r"(?<![\w.])sp\b(?!\s*=)", "frame.at(0)", text)
    elif re.search(r"\bsp\b", text):
        text = re.sub(r"\bsp \+ (0x[0-9A-F]+)u\b", r"u32(c.r[29]) + \1", text)
        text = re.sub(r"(?<![\w.(])sp\b", "u32(c.r[29])", text)
    final = reindent(text.split("\n"))

    # The function, its locals and its entry.
    name = program.name_of(address)
    fn = "%s" % name
    signature = ["Context& c"] + ["%s %s" % (types.get(r, "s32") if types.get(r) != "F" else "Float", r)
                                  for r in params] + ["Float %s" % r for r in fparams]
    out = []
    size = func["size"] + sum(e - s for s, e in chunks)
    out.append("// 0x%08X-0x%08X (%d bytes)%s: drafted by decomp_draft.py, unedited."
               % (start, end, size, " + %d chunk(s)" % len(chunks) if chunks else ""))
    for note in notes:
        out.append("// " + note + ".")
    out.append("%s %s(%s) {" % (result_type, fn, ", ".join(signature)))
    if frame_size:
        out.append("    Frame frame(c, 0x%X);" % frame_size)
    declared = sorted((r for r in used | ({"v0"} if returns == "int" else set()) |
                       ({"f0"} if returns == "float" else set())
                       if r not in params and r not in fparams and r not in ("target",)),
                      key=_register_order)
    by_type = {}
    for r in declared:
        if r in from_context:
            continue
        by_type.setdefault(types.get(r, "u64"), []).append(r)
    for t in ("s32", "u64", "F", "bool", "u32"):
        group = by_type.get(t)
        if not group:
            continue
        ctype = "Float" if t == "F" else t
        init = "" if t == "F" else " = 0"
        out.append("    %s %s;" % (ctype, ", ".join("%s%s" % (r, init) for r in group)))
    for r in from_context:
        if r.startswith("f") and r[1:].isdigit():
            out.append("    Float %s = Float::Bits(c.f[%s]);  // read before it is set" % (r, r[1:]))
        elif r in structure.SCALARS and r != "fcc":
            out.append("    %s %s = c.%s;  // read before it is set" % (types.get(r, "u64"), r, r))
        elif r == "fcc":
            out.append("    bool fcc = c.fcc != 0;  // read before it is set")
        else:
            t = types.get(r, "u64")
            out.append("    %s %s = %s(c.r[%d]);  // read before it is set" % (t, r, t, GPRS.index(r)))
    out += final
    if returns != "void":
        last = final[-1].strip() if final else ""
        if not (last.startswith("return") or last.startswith("goto")):
            out.append("    return %s;" % (result_value if types.get(result_value) in ("s32", "F")
                                           else "s32(%s)" % result_value))
    out.append("}")
    # The entry.
    entry_args = ["c"]
    for i, r in enumerate(params):
        entry_args.append("e.arg(%d)" % i if types.get(r, "s32") == "s32" else "u64(e.arg64(%d))" % i)
    for i, r in enumerate(fparams):
        entry_args.append("e.farg(%d)" % i)
    call = "draft::%s(%s)" % (fn, ", ".join(entry_args))
    entry = ["void D_%08X(lifted::Context& c) {" % address,
             "    Entry e(c);",
             "    %s;" % (call if returns == "void" else "e.ret(%s)" % call),
             "}",
             'DECOMP(0x%08X, D_%08X, "%s", %s)' % (address, address, name, returns)]
    return "\n".join(out), "\n".join(entry), callees, size


def save_slots(code):
    """structure._save_slots, the prologue ending after the delay slot of its
    first branch, jump or call: `jal` with `sq $s0, 0($sp)` in its slot saves
    $s0 before the call as surely as the stores before it."""
    slots, saved, written = set(), set(), set()
    ends = None
    for ins in code:
        in_prologue = ends is None or ins.addr <= ends
        if in_prologue and ins.mnemonic in ("sd", "sq", "sw") and ins.rs == 29 \
                and (ins.rt in structure.CALLEE_SAVED or ins.rt == 31) and ins.rt not in written:
            slots.add((GPRS[ins.rt], ins.imm & 0xFFFF))
            saved.add(ins.rt)
        if ends is None and (ins.is_branch or ins.is_jump or ins.is_call):
            ends = ins.addr + 4
        if ins.mnemonic in ("qmfc2", "qmtc2", "cfc2", "ctc2") and ins.rt in structure.CALLEE_SAVED:
            return None
        rd = structure._written_gpr(ins)
        if rd in structure.CALLEE_SAVED:
            written.add(rd)
            wide = ins.mnemonic == "lq" or (ins.mnemonic.startswith("p") and ins.mnemonic != "pref")
            if wide and not (ins.mnemonic == "lq" and ins.rs == 29
                             and (GPRS[rd], ins.imm & 0xFFFF) in slots):
                return None
    return slots if written <= saved else None


_FLOAT_SAVE = re.compile(r"^Write32\(\(u32\)sp(?: \+ (?P<off>0x[0-9A-F]+)u)?, (?P<reg>f\d+)\);$")
_FLOAT_RESTORE = re.compile(r"^(?P<reg>f\d+) = \(u32\)ReadU32\(\(u32\)sp(?: \+ (?P<off>0x[0-9A-F]+)u)?\);$")


def float_save_slots(code):
    """{(register, stack offset)}: the callee-saved float registers ($f20-$f31)
    the prologue stores (swc1) before it sets them - bookkeeping, like the
    integer saves."""
    slots, written = set(), set()
    ends = None
    for ins in code:
        if (ends is None or ins.addr <= ends) and ins.mnemonic == "swc1" and ins.rs == 29 \
                and 20 <= ins.rt <= 31 and ins.rt not in written:
            slots.add(("f%d" % ins.rt, ins.imm & 0xFFFF))
        if ends is None and (ins.is_branch or ins.is_jump or ins.is_call):
            ends = ins.addr + 4
        for f in range(20, 32):
            if ins.mnemonic not in ("swc1", "sdc1") and re.search(r"\$f%d\b" % f, str(ins).split(",")[0]):
                written.add(f)
    return slots


def set_on_return(blocks, start, returning, sets, register="v0", unread=False):
    """Whether every path from the entry to a return sets `register` ($v0 or
    $f0) itself after its last call (or calls a function returning one last, or
    ends in a jump to one that sets it - handing its result back). `unread`:
    and nothing reads that value again before the return."""
    assign = re.compile(r"^%s = " % register)
    mention = re.compile(r"\b%s\b" % register)
    def transfer(block, state):
        for x in block.code:
            if isinstance(x, tuple):
                if unread and mention.search(str(x[2:])):
                    state = False
                state = x[1] in returning
            elif assign.match(x):
                state = True
            elif unread and mention.search(x):
                state = False
        if block.slot and not block.likely:
            if assign.match(block.slot):
                state = True
            elif unread and mention.search(block.slot):
                state = False
        return state
    succs = {a: structure._successors(b, blocks) for a, b in blocks.items()}
    state_in = {a: True for a in blocks}
    state_in[start] = False
    changed = True
    while changed:
        changed = False
        for a, b in blocks.items():
            out = transfer(b, state_in[a])
            for t in succs[a]:
                if state_in[t] and not out and t != start:
                    state_in[t] = False
                    changed = True
    returns = [a for a, b in blocks.items() if b.kind == "return"]
    tails = [b for b in blocks.values() if b.kind == "tail"]
    if any(b.kind == "switch" for b in blocks.values()):
        return False        # a transfer through a table may leave with anything
    return bool(returns or tails) and all(transfer(blocks[a], state_in[a]) for a in returns) \
        and all(b.tail in returning or b.tail in sets for b in tails)


def _register_order(name):
    order = list(GPRS) + ["f%d" % i for i in range(32)] + list(structure.SCALARS)
    return order.index(name) if name in order else 999


# ---- files ---------------------------------------------------------------------

def write_file(program, addresses, path, title):
    """Drafts of these functions in one file; returns {address: why refused}."""
    # Constants for every callee with a name: computed in a first pass.
    constants = {}
    callees_all = set()
    for address in addresses:
        func = program.functions.get(address)
        if func:
            callees_all.update(func.get("calls", ()))
    for target in sorted(callees_all):
        name = program.name_of(target)
        constants[target] = constant_name(name)
    bodies, entries, refused, used_constants, sizes = [], [], {}, set(), {}
    for address in addresses:
        try:
            body, entry, callees, size = draft(program, address, constants)
        except Refused as exc:
            refused[address] = str(exc)
            continue
        except Exception as exc:        # a bug of the generator's: said, not fatal
            refused[address] = "internal error: %s: %s" % (type(exc).__name__, exc)
            continue
        bodies.append(body)
        entries.append(entry)
        used_constants |= callees
        sizes[address] = (size, body.count("\n") + 1)
    lines = ["// %s" % title,
             "// First drafts (engine/tools/decomp_draft.py): name, restructure and simplify,",
             "// then check with engine/tools/decomp.py.",
             '#include "ps2rt/decomp.h"', "", "using namespace decomp;", "", "namespace draft {", ""]
    seen = set()
    for target in sorted(used_constants):
        if target is None:
            continue
        name = constants.get(target)
        if name in seen:
            continue
        seen.add(name)
        here = target in program.functions
        lines.append("constexpr u32 %s = 0x%08X;%s" % (name, target, "" if here else "  // the executable's"
                                                                   if program.game.base else ""))
    if seen:
        lines.append("")
    for body in bodies:
        lines += [body, ""]
    lines += ["}  // namespace draft", ""]
    for entry in entries:
        lines += [entry, ""]
    for address, why in refused.items():
        lines.append("// 0x%08X not drafted: %s" % (address, why))
    if path is None:
        sys.stdout.write("\n".join(lines).rstrip() + "\n")
    else:
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(lines).rstrip() + "\n")
    return refused, sizes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    game_config.add_argument(parser)
    parser.add_argument("--addr", type=lambda t: int(t, 16), action="append", default=[],
                        help="a function to draft (hex address); repeatable")
    parser.add_argument("--range", action="append", default=[],
                        help="every function starting in LOW-HIGH (hex)")
    parser.add_argument("-o", "--output", default=None, help="the file to write (default: stdout)")
    parser.add_argument("--split", default=None,
                        help="write a file per function into this directory instead")
    args = parser.parse_args(argv)
    game = game_config.from_args(args)
    program = Program(game)
    addresses = list(args.addr)
    for text in args.range:
        low, high = (int(x, 16) for x in text.split("-"))
        addresses += sorted(a for a in program.functions if low <= a < high and program.functions[a]["size"])
    if not addresses:
        raise SystemExit("nothing to draft: give --addr or --range")
    refused, sizes = {}, {}
    if args.split:
        os.makedirs(args.split, exist_ok=True)
        for address in addresses:
            r, s = write_file(program, [address], os.path.join(args.split, "draft_%08X.cpp" % address),
                              "0x%08X" % address)
            refused.update(r)
            sizes.update(s)
            if r:
                os.remove(os.path.join(args.split, "draft_%08X.cpp" % address))
    else:
        refused, sizes = write_file(program, addresses, args.output, "%d functions" % len(addresses))
    report = sys.stdout if args.output or args.split else sys.stderr
    for address, why in sorted(refused.items()):
        print("refused 0x%08X: %s" % (address, why), file=report)
    total_bytes = sum(s for s, _l in sizes.values())
    total_lines = sum(l for _s, l in sizes.values())
    print("drafted %d of %d functions (%d bytes of code, %d lines of draft)"
          % (len(sizes), len(addresses), total_bytes, total_lines), file=report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
