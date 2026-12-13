# derive_core: the symbolic derivation pipeline in Rust

A Python extension (PyO3) that ports the full `engine/tools/derive.py`
pipeline into native Rust: R5900 decoding, interprocedural parameter and
switch analysis, Steensgaard struct type recovery, the R5900/FPU/VU0
differential test interpreter and memory profiles, symbolic path and loop
derivation, parallel bottom-up verification, typed C++ emission
(`accessors.cpp` and `types.h`), and native compiled-DLL verification.

On Armored Core 2 (`SLUS_200.14`, 4,588 candidate functions, 14 threads),
the end-to-end derivation, type recovery, and C++ emission (`--emit
--no-compile`) drops from ~900s in Python to ~40s in Rust (~22x faster):

- Bottom-up derivation & verification: 392s -> ~15s
- Struct recovery & derived evidence: 72s -> ~6s
- C++ emission (836k lines): 436s -> ~18s

The Python implementation stays the reference: `PS2_DERIVE=python` runs
the original Python pipeline, and `PS2_DERIVE=rust` refuses to run without
`derive_core`.

## Modules

- `r5900.rs` — R5900 decoder and register/operand helpers (`ps2decomp/r5900.py`)
- `analysis.rs`, `calls.rs` — jump-table and interprocedural parameter analysis
- `structs.rs` — Steensgaard type graph recovery and `Catalog`
- `emu.rs`, `vu0.rs` — pure-Rust R5900/COP1/VU0 interpreter with flat
  journalled memory and on-demand paging
- `testmem.rs`, `testplan.rs` — bit-exact CPython MT19937 RNG, shared memory
  profile pool, null-pointer discovery, and differential test planner
- `expr.rs`, `paths.rs` — arena-allocated, hash-consed expression IR,
  symbolic path/loop walker, branch merging, and sequential evaluator
- `collect.rs` — Tarjan SCC call-graph layering and parallel worker pool
- `typed.rs`, `emit.rs` — derived type evidence, `types.h` and
  `accessors.cpp` emission with signature self-check
- `ffi_check.rs` — direct `dlopen`/`LoadLibrary` runner for `cppcheck`'s
  compiled shared library

## Build and test

    python engine/tools/build_native.py              # builds ee_core and derive_core
    python engine/tools/build_native.py derive_core  # builds derive_core only
    python -m pytest engine/tests/test_derive_core.py

The build places `derive_core.<python suffix>` in `engine/ps2decomp/`, where
`engine/tools/derive.py` picks it up automatically.
