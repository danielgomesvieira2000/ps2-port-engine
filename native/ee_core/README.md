# ee_core: the R5900 interpreter's run loop in Rust

A Python extension (PyO3) that runs the loops of `Machine._call_once` and
`Machine.run_to_return` in `ps2decomp/emu.py`, many times faster: on Armored
Core 2's functions the interpreter is about 24 times faster, derive about 2.7
times and lift about 5.5 times, with the same outputs.

The Python interpreter stays the reference, and in charge of everything around
the loop:

- **Memory** is still the Python `Memory` object. ee_core reads and writes its
  `bytearray` in place and appends `(offset, previous bytes)` to its own
  journal, so `rollback`, `undo_to`, `map_page`, the effect digests and
  `call()`'s fault-and-retry work unchanged.
- **Decoding** is the Python decoder's (`Machine._decode`), cached per address
  and word, so the two cannot disagree on what an instruction is.
- **Anything not implemented here** (MMI, traps, syscall, mfc0, ei/di, the COP2
  operations vu0.py refuses, a branch whose delay slot is one of those) is run
  by Python's own `Machine.step`, with the register and VU0 state handed over
  and back.
- Native: the integer core, loads and stores (unaligned, lq/sq included),
  mult/div and the second pipeline, branches and jumps with their delay slots,
  the COP1 FPU (the EE's saturating model), and VU0 macro mode (`src/vu0.rs`,
  vu0.py operation by operation) with lqc2/sqc2 and the COP2 moves.

Every handler mirrors the Python one of the same name; a change to either must
be made to both.

## Build and check

    python engine/tools/build_native.py              # needs Rust (cargo)
    python engine/tools/emucheck.py --game games/<name>

The build puts `ee_core.<python suffix>` in `ps2decomp/`; emu.py uses it when
it is there. `PS2_EMU=python` runs the Python loop instead, `PS2_EMU=rust`
refuses to run without ee_core. `emucheck` compares the two on random
instructions, every float operation on edge values, null-pointer discovery and
every test case of a game's functions (`ps2decomp/emucheck.py` says what is
compared); `tests/test_emucheck.py` does the same on synthetic code. The crate's
source is part of the verdict fingerprint (`verdicts.py`), so changing it
re-verifies every remembered verdict.

Built and checked on Linux (x86-64, Python 3.14). Windows should build the same
way (the build copies `ee_core.dll` to a `.pyd`); macOS needs pyo3's extension
link arguments and is untested.
