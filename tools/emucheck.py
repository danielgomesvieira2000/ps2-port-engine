#!/usr/bin/env python3
"""Check the interpreter's native run loop (ee_core) against emu.py on a game's code.

    python engine/tools/emucheck.py --game games/<name>                 # all checks
    python engine/tools/emucheck.py --game games/<name> --stride 1      # every function
    python engine/tools/emucheck.py --game games/<name> --only calls

Run it after building ee_core (tools/build_native.py) or changing it: every
verdict rests on the interpreter, so the native loop is used only while this
finds no difference (ps2decomp/emucheck.py says what is compared). Stops at the
first difference and prints it.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

from ps2decomp import emu, emucheck, layout, testmem, testplan
from ps2decomp import game as game_config

CHECKS = ("instructions", "floats", "discovery", "calls")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    game_config.add_argument(parser)
    parser.add_argument("--only", choices=CHECKS, action="append",
                        help="run just this check; repeatable (default: all)")
    parser.add_argument("--stride", type=int, default=4,
                        help="calls and discovery: every Nth function (default 4)")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--instructions", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    if not emucheck.available():
        print("ee_core is not built (python engine/tools/build_native.py), or PS2_EMU=python")
        return 1

    game = game_config.from_args(args)
    database = game.load_database()
    elf = game.load_elf()
    section = elf.exec_sections[0]
    image = elf.section_data(section)
    functions = sorted(database["functions"], key=lambda f: f["addr"])
    chosen = functions[args.offset::args.stride]

    def machine(rust, seeds=None):
        m = emu.Machine.from_elf(elf)
        m.use_rust = rust
        if seeds is not None:
            testplan.prepare_test_memory(m, database, image, section.addr, [], seeds=seeds)
        return m

    checks = args.only or CHECKS
    # Single instructions go at the start of the code, past whatever runs there.
    at = section.addr + 0x100
    if "instructions" in checks:
        started = time.time()
        distinct = emucheck.check_instructions(
            machine(False), machine(True), at, layout.CURRENT.scratch, args.instructions,
            args.seed, progress=lambda text: print(text, flush=True))
        print("instructions: %d (%d mnemonics), identical (%.0fs)"
              % (args.instructions, distinct, time.time() - started), flush=True)
    if "floats" in checks:
        started = time.time()
        count = emucheck.check_float_edges(machine(False), machine(True), at)
        print("float edge values: %d cases, identical (%.0fs)" % (count, time.time() - started),
              flush=True)
    if "discovery" in checks:
        # testmem.discover_null_pointers: the zero-read watch, faults as data.
        funcs = [f for f in chosen if f["size"] // 4 <= 512 and f["has_return"]]
        results = []
        for rust in (False, True):
            m = machine(rust)
            started = time.time()
            seeds = testplan.prepare_test_memory(m, database, image, section.addr, funcs)
            results.append((seeds, emucheck.digest(m), emucheck.state(m), time.time() - started))
        if results[0][:3] != results[1][:3]:
            raise AssertionError("null-pointer discovery differs")
        print("discovery: %d functions, %d seeds, identical (python %.1fs, rust %.1fs)"
              % (len(funcs), len(results[0][0]), results[0][3], results[1][3]), flush=True)
    if "calls" in checks:
        # The seeds a run would use: discovery on one machine, replayed on both.
        seeds = testplan.prepare_test_memory(machine(False), database, image, section.addr, [])
        py, rs = machine(False, seeds), machine(True, seeds)
        cases = []
        for func in chosen:
            if func["end"] <= func["addr"]:
                continue
            rng = random.Random(func["addr"])
            for case in range(testplan.ARG_SETS - 1):
                profile = testmem.PROFILES[case % len(testmem.PROFILES)]
                cases.append(("func 0x%08X case %d (%s)" % (func["addr"], case, profile),
                              func["addr"], testmem.arguments(rng), (profile, func["addr"] + case)))

        def scratch_write(m, contents):
            m.memory.write(layout.CURRENT.scratch, testmem.build(*contents))

        timings = {}
        outcomes = emucheck.check_calls(py, rs, cases, scratch_write, testplan.VERIFY_BUDGET,
                                        timings)
        print("calls: %d functions, %d cases, identical; %s"
              % (len({c[1] for c in cases}), len(cases),
                 ", ".join("%s %d" % item for item in sorted(outcomes.items()))))
        print("  interpreter time: python %.1fs, rust %.2fs"
              % (timings.get(False, 0.0), timings.get(True, 0.0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
