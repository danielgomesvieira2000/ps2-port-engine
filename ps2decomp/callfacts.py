"""What a call leaves behind, for checking source against the machine code.

The calling convention says a call destroys the temporaries and returns a word.
The compiler knew better wherever it had seen the callee: it leaves a value in
$a3 across a call to a function that never touches $a3, and reads it after; it
passes its own $a1-$t1 on to a second callee without naming them; and a result
may be 64 bits wide (a double's bits, from the float library). Source that takes
the convention at its word is then wrong, and a check whose stand-in callees do
too cannot see it: File #2's inventory lost its icons to a call that did not pass
the place and the brightness its callee reads after a first call of its own.

    kept     the registers a function leaves as its caller had them ($v0 too)
    relied   of those, the ones some caller reads after the call
    wide     the functions whose $v0 may hold more than a sign-extended word

Registers are numbered 0-31 for the general ones and 32 + n for $f<n>.
"""

from __future__ import annotations

import struct

from . import calls
from .r5900 import DISASM
from .structs import _read_registers, _written_register

FLOAT = 32
TEMPORARIES = (2,) + calls.PRESERVABLE + tuple(FLOAT + n for n in range(20))
_TEMPORARY_MASK = sum(1 << r for r in TEMPORARIES)


def with_externals(database) -> dict:
    """An overlay's functions with those of the images resident with it."""
    if database.get("external_functions"):
        return dict(database, functions=database["functions"] + database["external_functions"])
    return database


def _decode(image, base, pc):
    return DISASM.decode(struct.unpack_from("<I", image, pc - base)[0], pc)


def kept_registers(database, image, base) -> dict:
    """{function: mask of the TEMPORARIES it leaves as the caller had them}."""
    kept = {a: sum(1 << r for r in regs)
            for a, regs in calls.preserved_registers(database, image, base).items()}
    for a, regs in calls.preserved_floats(database, image, base).items():
        kept[a] = kept.get(a, 0) | sum(1 << (FLOAT + r) for r in regs)
    for a in calls.v0_preserving(database, image, base):
        kept[a] = kept.get(a, 0) | 1 << 2
    return kept


# ---- registers a caller reads after a call ----------------------------------

def _all_effects(ins) -> tuple:
    """(uses, defs) of an instruction over all 64 registers."""
    uses = sum(1 << r for r in _read_registers(ins) if r)
    written = _written_register(ins)
    if written and ins.mnemonic in ("movz", "movn"):
        uses |= 1 << written                      # may leave it as it was
        written = None
    defs = 1 << written if written else 0
    read, wrote = calls._float_operands(ins)
    return (uses | sum(1 << (FLOAT + r) for r in read),
            defs | sum(1 << (FLOAT + r) for r in wrote))


def relied_registers(database, image, base, kept: dict, parameters: dict) -> dict:
    """{function: mask of the registers it keeps that some caller reads after
    calling it}. Passed down: a function that keeps a register its own caller
    relies on needs it kept by what it calls."""
    functions = {f["addr"]: f for f in database["functions"] if f["size"]}
    returning = calls.int_returning(database, image, base)
    floats = calls.float_returning(database, image, base)
    argument = [4 + i for i in range(8)] + [FLOAT + 12 + i for i in range(8)]
    read_by = {a: sum(1 << argument[i] for i in p) for a, p in parameters.items()}
    relied, callees, seen = {}, {}, set()

    def look(func):
        address = func["addr"]
        nodes = calls._graph(func, image, base, functions, _all_effects)
        seen.update(k if isinstance(k, int) else k[1] for k in nodes)
        at_return = (1 << 2 if address in returning else 0) | \
                    (1 << FLOAT if address in floats else 0)
        live = dict.fromkeys(nodes, 0)
        order = [k for k in nodes if not isinstance(k, int)] + \
            sorted((k for k in nodes if isinstance(k, int)), reverse=True)
        fixed = {}
        for key, (first, defs, successors, is_call) in nodes.items():
            if is_call:
                known = first is not None
                fixed[key] = (read_by.get(first, 0) if known else 0,
                              _TEMPORARY_MASK & ~(kept.get(first, 0) if known else 0))
                if known:
                    callees.setdefault(address, set()).add(first)
            else:
                fixed[key] = (first, defs)
        changed = True
        while changed:
            changed = False
            for key in order:
                successors = nodes[key][2]
                out = 0 if successors else at_return
                for successor in successors:
                    out |= live.get(successor, 0)
                uses, defs = fixed[key]
                value = uses | (out & ~defs)
                if value != live[key]:
                    live[key] = value
                    changed = True
        for key, (first, _defs, successors, is_call) in nodes.items():
            if is_call and first is not None and kept.get(first):
                after = 0 if successors else at_return
                for successor in successors:
                    after |= live.get(successor, 0)
                found = after & kept[first]
                if found:
                    relied[first] = relied.get(first, 0) | found

    for func in functions.values():
        look(func)
    # Code the analysis has in no function calls them as well.
    outside = {f["addr"] for f in database.get("external_functions") or ()}
    own = [f for a, f in functions.items() if a not in outside]
    for low, high in calls.loose_code(own, seen, image, base):
        look({"addr": low, "end": high})
    work = list(relied)
    while work:
        address = work.pop()
        for callee in callees.get(address, ()):
            passed = relied[address] & kept.get(callee, 0)
            if passed & ~relied.get(callee, 0):
                relied[callee] = relied.get(callee, 0) | passed
                work.append(callee)
    return relied


# ---- results wider than a word -----------------------------------------------

_WORDS = frozenset({
    "lb", "lbu", "lh", "lhu", "lw", "lui", "addu", "addiu", "addi", "add", "sub", "subu",
    "sll", "srl", "sra", "sllv", "srlv", "srav", "slt", "sltu", "slti", "sltiu", "andi",
    "mult", "multu", "mult1", "multu1", "madd", "maddu", "mflo", "mfhi", "mflo1", "mfhi1",
    "mfc1", "cfc1", "mfc0", "dsra32", "li", "plzcw",
})
_JOINS = frozenset({"or", "and", "xor", "nor", "ori", "xori", "movz", "movn", "move", "dmove"})
_WIDE_MOVES = frozenset({"daddu", "daddiu", "dadd", "daddi", "dsubu", "dsub"})


def wide_results(database, image, base) -> frozenset:
    """The functions whose $v0 may, at a return, hold something that is not a
    sign-extended word: loaded with ld, shifted or added as 64 bits, or what
    another of them returned. Arguments and registers kept from the caller are
    taken for words; a value spilled to the frame keeps its width."""
    functions = {f["addr"]: f for f in database["functions"] if f["size"]}
    graphs = {}
    for address, func in functions.items():
        nodes = calls._graph(func, image, base, functions, lambda ins: (ins, 0))
        order = sorted(nodes, key=lambda k: k if isinstance(k, int) else
                       k[1] + (0 if k[0] == "slot" else 6))
        graphs[address] = (nodes, order)
    callers = {}
    for address, (nodes, _order) in graphs.items():
        for first, _d, _s, is_call in nodes.values():
            if is_call and first is not None:
                callers.setdefault(first, set()).add(address)

    def solve(address, wide) -> bool:
        nodes, order = graphs[address]
        into = {address: 0}
        slots, result, changed = set(), False, True
        while changed:
            changed = False
            for key in order:
                if key not in into:
                    continue
                state = into[key]
                first, _defs, successors, is_call = nodes[key]
                if is_call:
                    state &= ~_TEMPORARY_MASK
                    if first in wide:
                        state |= 1 << 2
                else:
                    state = _width_step(first, state, slots)
                if not successors and state >> 2 & 1:
                    result = True
                for successor in successors:
                    if successor in nodes:
                        old = into.get(successor)
                        if old is None or state & ~old:
                            into[successor] = (old or 0) | state
                            changed = True
        return result

    wide = set()
    work = set(functions)
    while work:
        found = {a for a in work if a not in wide and solve(a, wide)}
        wide |= found
        work = {c for a in found for c in callers.get(a, ()) if c not in wide}
    return frozenset(wide)


def _width_step(ins, state: int, slots: set) -> int:
    m = ins.mnemonic
    if m == "sd" and ins.rs == 29 and state >> ins.rt & 1:
        slots.add(ins.imm & 0xFFFF)
        return state
    written = _written_register(ins)
    if not written or ins.is_call:
        return state
    bit = 1 << written
    if m in _WORDS or m.startswith(("div", "rem")):
        wide = False
    elif m == "ld" and ins.rs == 29:
        wide = (ins.imm & 0xFFFF) in slots
    elif m in _JOINS:
        wide = any(state >> r & 1 for r in _read_registers(ins))
        if m in ("movz", "movn"):
            wide = bool(state >> ins.rs & 1 or state & bit)
    elif m in _WIDE_MOVES:
        # `daddu rd, rs, $zero` is the compiler's move; adding in 64 bits what
        # are words is how it adds longs.
        immediate = m in ("daddiu", "daddi")
        if immediate:
            wide = bool(ins.rs) and (ins.imm & 0xFFFF != 0 or bool(state >> ins.rs & 1))
        elif ins.rt == 0 or ins.rs == 0:
            wide = bool(state >> (ins.rs or ins.rt) & 1)
        else:
            wide = True
    elif m == "dsrl32":
        wide = (ins.raw >> 6 & 31) == 0
    else:
        wide = True
    return state | bit if wide else state & ~bit
