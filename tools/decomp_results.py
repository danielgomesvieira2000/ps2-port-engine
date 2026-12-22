#!/usr/bin/env python3
"""Decompiled functions declared `void` whose result a caller reads.

    python engine/tools/decomp_results.py --game games/<name>
    python engine/tools/decomp_results.py --game games/<name>/overlays/<overlay>
    python engine/tools/decomp_results.py --game ... --sources <directory> [...]

decomp.py compares what a DECOMP line declares, and nothing for `void`: a
function declared void that really returns something passes, and in the port its
callers read whatever its last call left in $v0. Nor do its callers' checks see
it: the callees they are given always return something proper. A person makes the
mistake most easily with a function reached only through a table, where no call
names it.

So the callers are asked, in the machine code: after which calls is $v0 or $f0
read before anything writes it? Over the executable and every overlay together:

* a direct call, along every path after it (not only straight on), wherever in
  the function it is: the cases of a jump table and the cold blocks are pieces of
  their own in the database, outside the function's bounds. Code the database
  has in no function is asked as well;
* through a call in between that leaves the register alone (v = f(); g(); use v);
* passed down: a caller that hands the result on as its own (returned, or by a
  tail call) wants it if its own callers do;
* a call through a pointer loaded from a table the code names: every function
  the table holds.

A function that leaves the register as its caller had it returns nothing: what
the caller reads there is its own value. Those are listed with --verbose only.

Overlays that take each other's place may both have a function where a call from
outside them leads, and nothing here says which is meant: what rests on such a
call alone is listed with --verbose only, too.

A pointer from anywhere else (an object's field, a parameter) is not resolved;
--verbose counts the calls that read a result from one. Finding nothing is
therefore no proof, but what is found is worth reading: the exit code is 1.

With --game an executable's directory, its decomp/ and its overlays' are looked
at; with an overlay's, that overlay's alone (its callers everywhere). --sources
takes other directories in their place. What the machine code says is kept in
the game's build directory (decomp_results.json) until an image, an analysis or
this tool changes: the first run takes up to a minute, the others about a second.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import functools
import hashlib
import json
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

from ps2decomp import callfacts, calls  # noqa: E402
from ps2decomp import game as game_config  # noqa: E402
from ps2decomp.r5900 import DISASM  # noqa: E402
from ps2decomp.structs import _read_registers, _written_register  # noqa: E402

ENGINE = os.path.dirname(HERE)
V0, F0 = 1 << 2, 1 << callfacts.FLOAT
RESULT = V0 | F0
LANE = 64                       # a second set of registers: live if the function's own result is
CALLER_SAVED = frozenset((2,) + calls.PRESERVABLE)
TABLE_GAP = 12                  # words in a row that are no pointer, and a table has ended
TABLE_WORDS = 600
DECLARED = re.compile(r'^DECOMP\(0x([0-9A-Fa-f]{8}),\s*D_[0-9A-F]{8},\s*"([^"]*)",\s*(\w+)\)', re.M)


@dataclasses.dataclass
class Program:
    """An executable or an overlay: its functions, and the memory it runs in."""
    name: str
    database: dict               # with external_functions, an overlay's
    image: bytes
    base: int
    path: str = ""               # its image
    span: tuple = (0, 1 << 32)   # the addresses it is loaded over
    beside: tuple = ()           # an overlay's: the images in memory with it, the last laid on top


# ---- one program ------------------------------------------------------------

@dataclasses.dataclass
class Site:
    """A call: which results are read after it, and which only if the function's
    own are (what it returns, or hands to a tail call)."""
    address: int
    targets: tuple
    read: int
    passed: int
    through: bool                # a pointer, not a direct call


def sites_of(program: Program, keeps=()) -> dict:
    """{function: its Sites}, for the program's own functions and, under the
    address it starts at, each stretch of code between them that is in none.
    `keeps` says which results a function leaves as they were (kept_by)."""
    image, base = program.image, program.base
    whole = callfacts.with_externals(program.database)
    functions = {f["addr"]: f for f in whole["functions"] if f["size"]}

    @functools.lru_cache(maxsize=None)
    def of_word(raw, mnemonic):
        return callfacts._all_effects(instruction[0])

    instruction = [None]

    def effects(ins):
        instruction[0] = ins
        uses, defs = of_word(ins.raw, ins.mnemonic)
        uses, defs = uses & RESULT, defs & RESULT
        return uses | uses << LANE, defs | defs << LANE

    found, seen = {}, set()
    own = [f for f in program.database["functions"] if f["size"]]

    def look(func):
        nodes = _graph(program, func, functions, effects, dict(keeps))
        seen.update(k if isinstance(k, int) else k[1] for k in nodes)
        made = [k for k in nodes if nodes[k][3]]
        if not made:
            return
        sites = found[func["addr"]] = []
        order = made + sorted((k for k in nodes if not nodes[k][3]), reverse=True,
                              key=lambda k: k if isinstance(k, int) else k[1])
        after = _live_after(nodes, order)
        for key in made:
            live = after(key)
            read, passed = live & RESULT, live >> LANE & RESULT
            if not read | passed:
                continue
            callee, through = nodes[key][0], False
            targets = () if callee is None else (callee,)
            if callee is None:
                ins = _decode(image, base, key[1])
                if ins.mnemonic in ("jal", "j"):       # to what is not in its analysis
                    targets = (ins.target,)
                elif ins.mnemonic in ("jalr", "jr"):
                    targets = pointers(program, _piece_start(ranges_of(func), key[1]),
                                       key[1], ins.rs)
                    through = True
                else:
                    continue
            sites.append(Site(key[1], tuple(targets), read, passed & ~read, through))

    for func in own:
        look(func)
    for low, high in _between(program, own, seen):
        look({"addr": low, "end": high})
    return found


def _between(program, functions, seen) -> list:
    """The stretches between the functions that hold a call and are in none."""
    stretches, start = [], None
    low = max(min((f["addr"] for f in functions), default=0), program.base)
    high = min(max((f["end"] for f in functions), default=0),
               program.base + len(program.image) - 3)
    for address in range(low, high, 4):
        if address in seen:
            start = None
        elif start is None:
            start = address
            stretches.append([address, address + 4])
        else:
            stretches[-1][1] = address + 4
    word = lambda a: struct.unpack_from("<I", program.image, a - program.base)[0]
    return [(a, b) for a, b in stretches if any(word(at) >> 26 == 3 for at in range(a, b, 4))]


def ranges_of(func) -> list:
    """The function's pieces: its body, and the ones out of line - the cases of a
    jump table, the cold blocks (analysis.py `chunks`)."""
    return [(func["addr"], func["end"])] + sorted(
        (low, high) for low, high in func.get("chunks") or () if high > low)


def _piece_start(ranges, address) -> int:
    """Where the code running up to an address begins: its piece's start, or that
    of the pieces before it with no more than an alignment word or two between."""
    start = next((low for low, high in ranges if low <= address < high), None)
    if start is None:
        return address - 0x40                     # code in no piece: not far back
    while True:
        before = [low for low, high in ranges if low < start and 0 <= start - high <= 8]
        if not before:
            return start
        start = min(before)


def _graph(program, func, functions, effects, keeps) -> dict:
    """The function as nodes {key: (uses or callee, defs, successors, is_call)}:
    calls._graph's, but over every piece of the function and through its jump
    tables. (That one stops at the body's end, which is all a question about
    arguments needs: a jump out of it reads everything. Here the calls made in
    the cases count.) A jump through a register whose table is not found may go
    to any piece; code that is in no piece and no function is followed where a
    path leads there. A key is an address, ("slot", address) for a delay slot run
    with its jump, ("call", address) or ("tail", address). A call's defs are what
    it may write of the results: all but its `keeps`."""
    image, base = program.image, program.base
    held_in = lambda a: base <= a and a + 4 <= base + len(image)
    ranges = [(low, high) for low, high in ranges_of(func) if held_in(low) and held_in(high - 4)]
    nodes = {}

    def add(address):
        """The node of the instruction there; where the code goes on after it."""
        ins = _decode(image, base, address)
        uses, defs = effects(ins)
        leaves = ("tail", address)

        def to(target):
            if target != func["addr"] and target in functions or not held_in(target):
                nodes[leaves] = (target if target in functions else None, 0, [], True)
                return leaves
            return target

        if not ins.has_delay_slot or not held_in(address + 4):
            nodes[address] = (uses, defs, [to(address + 4)] if not ins.is_jump else [], False)
            return
        slot, after = ("slot", address + 4), address + 8
        if ins.is_call:
            callee = ins.target if ins.mnemonic == "jal" and ins.target in functions else None
            left = keeps.get(callee, 0)
            nodes["call", address] = (callee, RESULT & ~left | (RESULT & ~left) << LANE,
                                      [to(after)], True)
            taken = [("call", address)]
        elif ins.is_return:
            taken = []
        elif ins.is_branch:
            taken = [to(ins.target)]
            if ins.mnemonic != "b" and not ins.is_likely:
                taken.append(to(after) if taken[0] != leaves else after)
        elif ins.mnemonic == "jr":
            held = pointers(program, _piece_start(ranges, address), address, ins.rs)
            # (what is read past the table's end is another's: with a case of its
            # own among them, only its own count)
            taken = [a for a in held if any(low <= a < high for low, high in ranges)]
            if not taken:
                taken = [] if held else [low for low, _high in ranges[1:]]
                nodes[leaves] = (None, 0, [], True)
                taken.append(leaves)
        else:
            taken = [to(ins.target)]
        nodes[address] = (uses, defs, [slot] + ([after] if ins.is_likely else []), False)
        nodes[slot] = (*effects(_decode(image, base, address + 4)), taken, False)

    for low, high in ranges:
        address = low
        while address < high:                    # a slot is run by itself only if jumped to
            add(address)
            address += 8 if ("slot", address + 4) in nodes else 4
    ahead = [a for node in list(nodes.values()) for a in node[2]]
    beyond = 0
    while ahead:
        address = ahead.pop()
        if address in nodes or not isinstance(address, int):
            continue
        if beyond == _BEYOND or not held_in(address):
            nodes[address] = (0, 0, [], False)
            continue
        beyond += 1
        known = set(nodes)
        add(address)
        ahead += [a for key in set(nodes) - known for a in nodes[key][2]]
    return nodes


# As much code outside a function's known pieces is followed (what is not code
# would lead anywhere).
_BEYOND = 2048


def _live_after(nodes, order):
    """A function giving what is read after a node: in the low lane as it is, in
    the high one had the function's own result a reader."""
    live = dict.fromkeys(nodes, 0)

    def after(key):
        successors = nodes[key][2]
        out = 0 if successors else RESULT << LANE
        for successor in successors:
            out |= live.get(successor, 0)
        return out

    changed = True
    while changed:
        changed = False
        for key in order:
            uses, defs, _successors, is_call = nodes[key]
            if is_call:
                uses = 0
            value = uses | after(key) & ~defs
            if value != live[key]:
                live[key] = value
                changed = True
    return after


def _decode(image, base, pc):
    return DISASM.decode(struct.unpack_from("<I", image, pc - base)[0], pc)


# ---- calls through tables ----------------------------------------------------

def pointers(program: Program, start: int, call: int, register: int) -> tuple:
    """What `register` may hold at a call, when it was loaded from a table (or a
    word) whose address the function makes from constants; () when it was not.
    The nearest writer above is taken for the one that reached the call."""
    values, _indexed = _value(program, start, call, register, 0)
    return tuple(sorted(values))


_UNKNOWN = (frozenset(), False)


def _value(program, start, pc, register, depth):
    """(constants, whether an index was added to them) of a register before pc."""
    if register == 0:
        return frozenset([0]), False
    if depth > 10:
        return _UNKNOWN
    again = lambda at, r: _value(program, start, at, r, depth + 1)
    while pc > start:
        pc -= 4
        ins = _decode(program.image, program.base, pc)
        if ins.is_call and register in CALLER_SAVED and pc + 4 != start:
            return _UNKNOWN
        if _written_register(ins) != register:
            continue
        m = ins.mnemonic
        if m == "lui":
            return frozenset([(ins.imm & 0xFFFF) << 16]), False
        if m in ("addiu", "daddiu"):
            values, indexed = again(pc, ins.rs)
            return frozenset(v + _signed(ins.imm) & 0xFFFFFFFF for v in values), indexed
        if m in ("addu", "daddu"):
            if ins.rt == 0 or ins.rs == 0:
                return again(pc, ins.rs or ins.rt)
            for side in (ins.rs, ins.rt):
                values, _indexed = again(pc, side)
                if values and min(values) >= program.base:
                    return values, True
            return _UNKNOWN
        if m == "lw":
            values, indexed = again(pc, ins.rs)
            loaded = set()
            for address in values:
                loaded |= _loaded(program, address + _signed(ins.imm) & 0xFFFFFFFF, indexed)
            return frozenset(loaded), False
        return _UNKNOWN
    return _UNKNOWN


def _signed(value: int) -> int:
    value &= 0xFFFF
    return value - 0x10000 if value & 0x8000 else value


def _loaded(program, address: int, table: bool) -> set:
    """The pointers at an address: one, or a table's from there on."""
    found, gap = set(), 0
    end = program.base + len(program.image)
    for at in range(address, address + 4 * (TABLE_WORDS if table else 1), 4):
        if not program.base <= at <= end - 4 or at % 4:
            break
        word = struct.unpack_from("<I", program.image, at - program.base)[0]
        if program.base <= word < end and word % 4 == 0:
            found.add(word)
            gap = 0
        elif word >= 0x1000 or gap == TABLE_GAP:
            break
        else:
            gap += 1
    return found


# ---- all of them together ----------------------------------------------------

def owners(programs) -> "callable":
    """owner(program, target) -> the names of the programs whose function a call
    from `program` reaches. More than one when overlays that take each other's
    place have a function there."""
    starts = {p.name: {f["addr"] for f in p.database["functions"] if f["size"]} for p in programs}
    by_path = {p.path: p for p in programs}
    inside = lambda p, target: p.span[0] <= target < p.span[1]

    @functools.lru_cache(maxsize=None)
    def owner(name, target):
        program = by_name[name]
        if target in starts[name]:
            return (name,)
        for path in reversed(program.beside):            # what lies over it in this memory
            resident = by_path.get(path)
            if resident and resident is not program and inside(resident, target):
                return (resident.name,) if target in starts[resident.name] else ()
        if program is not executable and target in starts[executable.name]:
            return (executable.name,)
        return tuple(p.name for p in programs             # what is loaded beside it
                     if (program is executable or program.path in p.beside)
                     and p is not program and p is not executable
                     and inside(p, target) and target in starts[p.name])

    by_name = {p.name: p for p in programs}
    executable = next((p for p in programs if not p.beside), programs[0])
    return owner


def wanted(programs, jobs: int = 1) -> dict:
    """What the machine code reads:

        results     {(program, function): [mask, kept mask, readers, doubtful]}:
                    the results some caller reads that the function may set,
                    and those it leaves as they were; readers are (program,
                    function, call, whether through a pointer); doubtful is a
                    mask too, of those read only if a call that may lead to
                    several overlays leads to this one
        unresolved  {program: calls through a pointer not found, result read}
    """
    if jobs > 1 and len(programs) > 1:
        with concurrent.futures.ProcessPoolExecutor(min(jobs, len(programs))) as pool:
            parts = list(pool.map(_part, programs))
    else:
        parts = [_part(p) for p in programs]
    owner = owners(programs)
    sites = {p.name: part[0] for p, part in zip(programs, parts)}
    keeps = {(p.name, a): m for p, part in zip(programs, parts) for a, m in part[1].items()}

    def solve(every):
        demand, kept, readers = {}, {}, {}
        work = [(name, a) for name in sites for a in sites[name]]
        while work:
            again = set()
            for name, address in work:
                own = demand.get((name, address), 0)
                for site in sites[name].get(address, ()):
                    live = site.read | site.passed & own
                    if not live:
                        continue
                    for target in site.targets:
                        places = owner(name, target)
                        for program in places if every or len(places) == 1 else ():
                            callee = (program, target)
                            left = live & keeps.get(callee, 0)
                            kept[callee] = kept.get(callee, 0) | left
                            if not live & ~left:
                                continue
                            readers.setdefault(callee, set()).add(
                                (name, address, site.address, site.through))
                            if live & ~left & ~demand.get(callee, 0):
                                demand[callee] = demand.get(callee, 0) | live & ~left
                                again.add(callee)
            work = [k for k in again if k[1] in sites[k[0]]]
        return demand, kept, readers

    demand, kept, readers = solve(False)
    possible, _kept, possible_readers = solve(True)
    results = {}
    for key in set(possible) | {k for k, m in kept.items() if m}:
        mask = demand.get(key, 0)
        doubtful = possible.get(key, 0) & ~mask
        results[key] = [mask, kept.get(key, 0),
                        sorted((readers if mask else possible_readers).get(key, ())), doubtful]
    unresolved = {name: sum(1 for listed in found.values() for s in listed
                            if s.through and s.read and not s.targets)
                  for name, found in sites.items()}
    return {"results": results, "unresolved": unresolved}


def _part(program: Program) -> tuple:
    """(sites_of, {own function: which of $v0 and $f0 it keeps})."""
    keeps = kept_by(program)
    own = {f["addr"] for f in program.database["functions"]}
    return sites_of(program, keeps), {a: m for a, m in keeps.items() if a in own}


def kept_by(program: Program) -> dict:
    """{function: which of $v0 and $f0 it leaves as they were}. (Not
    calls.v0_preserving: that reads the body alone, not the pieces out of line.)"""
    whole = callfacts.with_externals(program.database)
    keeps = {a: V0 for a in calls.preserved_registers(whole, program.image, program.base,
                                                      frozenset((2,)))}
    for a, registers in calls.preserved_floats(whole, program.image, program.base).items():
        if 0 in registers:
            keeps[a] = keeps.get(a, 0) | F0
    return keeps


# ---- a game's files ------------------------------------------------------------

def games_of(game) -> list:
    """The executable's description and its overlays', those analysed."""
    base = game.base or game
    found = [base]
    for relative in base.overlays:
        directory = base.path(relative)
        if os.path.exists(os.path.join(directory, "game.json")):
            overlay = game_config.load(directory)
            if os.path.exists(overlay.database_path) and os.path.exists(overlay.elf_path):
                found.append(overlay)
    game_config.configure_layout(game)
    return found


def name_of(game) -> str:
    return "" if game.base is None else os.path.basename(os.path.normpath(game.directory))


def load_program(game) -> Program:
    elf = game.load_elf()
    section = elf.exec_sections[0]
    program = Program(name_of(game), game.load_database(), elf.section_data(section), section.addr)
    if game.base is not None:
        with open(os.path.join(game.directory, "game.json"), encoding="utf-8") as handle:
            described = json.load(handle)["overlay"]
        where = lambda entry: os.path.normcase(os.path.normpath(os.path.join(game.directory, entry["image"])))
        number = game_config._number
        start = number(described["address"])
        size = number(described.get("size", 0)) or os.path.getsize(where(described))
        program.path, program.span = where(described), (start, start + size)
        program.beside = tuple(where(e) for e in described.get("resident", [])) + (program.path,)
    return program


def wanted_by(game, jobs: int, fresh: bool = False) -> dict:
    """`wanted` for a game, from its build directory while nothing it depends on
    has changed."""
    games = games_of(game)
    digest = hashlib.sha256()
    paths = [os.path.abspath(__file__)] + [os.path.join(ENGINE, "ps2decomp", n) for n in (
        "callfacts.py", "calls.py", "structs.py", "r5900.py")]
    for g in games:
        paths += [g.elf_path, g.database_path, os.path.join(g.directory, "game.json")]
    for path in paths:
        with open(path, "rb") as handle:
            digest.update(hashlib.sha256(handle.read()).digest())
    key = digest.hexdigest()
    base = games[0]
    path = base.path(os.path.join(base.build, "decomp_results.json"))
    if not fresh and os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as handle:
                kept = json.load(handle)
            if kept.get("key") == key:
                return {"results": {(p, a): v for p, a, v in kept["results"]},
                        "unresolved": kept["unresolved"], "starts": kept["starts"]}
        except (OSError, ValueError, KeyError):
            pass
    programs = [load_program(g) for g in games]
    found = wanted(programs, jobs)
    found["starts"] = {p.name: [f["addr"] for f in p.database["functions"]] for p in programs}
    temporary = path + ".%d" % os.getpid()
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump({"key": key, "results": [[p, a, v] for (p, a), v in found["results"].items()],
                   "unresolved": found["unresolved"], "starts": found["starts"]}, handle)
    try:
        os.replace(temporary, path)
    except OSError:                              # another run is reading it
        os.remove(temporary)
    return found


def declarations(directory: str) -> list:
    """[(address, name, returns, file)] of a directory's DECOMP lines."""
    found = []
    for name in sorted(os.listdir(directory)) if os.path.isdir(directory) else []:
        if name.endswith(".cpp"):
            with open(os.path.join(directory, name), encoding="utf-8") as handle:
                found += [(int(a, 16), label, returns, name)
                          for a, label, returns in DECLARED.findall(handle.read())]
    return found


def lost(found: dict, declared: dict) -> tuple:
    """(faults, kept, doubtful): the void entries of {(program, address): (name,
    returns, file)} whose result is read; those that never touch the register
    read; and those read only by a call that may be to another overlay."""
    faults, kept, unsure = [], [], []
    for key, (_name, returns, _file) in sorted(declared.items()):
        mask, left, _readers, doubtful = found["results"].get(key, (0, 0, (), 0))
        if returns == "void" and mask:
            faults.append(key)
        elif returns == "void" and left:
            kept.append(key)
        elif returns == "void" and doubtful:
            unsure.append(key)
    return faults, kept, unsure


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    game_config.add_argument(parser)
    parser.add_argument("--sources", nargs="+", metavar="DIR", default=None,
                        help="the .cpp files of these directories in place of the game's decomp/")
    parser.add_argument("--jobs", type=int, default=4,
                        help="programs analysed at a time (default %(default)s)")
    parser.add_argument("--fresh", action="store_true", help="do not reuse what an earlier run found")
    parser.add_argument("--verbose", action="store_true",
                        help="also the void functions that leave the register read as it was, "
                             "those only a call to one of several overlays may read, and the calls through pointers not resolved")
    args = parser.parse_args(argv)
    game = game_config.from_args(args)
    found = wanted_by(game, args.jobs, args.fresh)

    declared = {}
    if args.sources:
        for directory in args.sources:
            if not os.path.isdir(directory):
                raise SystemExit("no such directory: %s" % directory)
            for address, name, returns, file in declarations(directory):
                places = [name_of(game)] if game.base is not None else \
                    [p for p, starts in found["starts"].items() if address in set(starts)]
                if len(places) > 1:
                    raise SystemExit("0x%08X is a function of several overlays (%s): choose one with "
                                     "--game" % (address, ", ".join(places)))
                for place in places:
                    declared[place, address] = (name, returns, file)
    else:
        for g in [game] if game.base is not None else games_of(game):
            for address, name, returns, file in declarations(g.path("decomp")):
                declared[name_of(g), address] = (name, returns, file)

    label = lambda key: "%s0x%08X" % (key[0] + ":" if key[0] else "", key[1])

    def show(key, mask):
        name, _returns, file = declared[key]
        print("%s %s (%s): %s" % (label(key), name, file, " and ".join(
            r for bit, r in ((V0, "$v0"), (F0, "$f0")) if mask & bit)))

    faults, kept, unsure = lost(found, declared)
    voids = sum(1 for _n, returns, _f in declared.values() if returns == "void")

    def show_read(key, mask):
        show(key, mask)
        readers = found["results"][key][2]
        for program, function, site, through in readers[:4]:
            print("    read by %s at 0x%08X%s" % (label((program, function)), site,
                                                  ", through a table" if through else ""))
        if len(readers) > 4:
            print("    and %d more" % (len(readers) - 4))

    for key in faults:
        show_read(key, found["results"][key][0])
    if args.verbose:
        if kept:
            print("not faults - these never write the register, and their callers read their own value:")
        for key in kept:
            show(key, found["results"][key][1])
        if unsure:
            print("not counted - read only if a call that may lead to one of several overlays leads here:")
        for key in unsure:
            show_read(key, found["results"][key][3])
        print("calls through a pointer that was not resolved, their result read: %s" % ", ".join(
            "%s %d" % (name or "executable", n) for name, n in sorted(found["unresolved"].items())))
    print("%d of %d void functions have a result some caller reads" % (len(faults), voids))
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
