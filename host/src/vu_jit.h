#pragma once
/*
 * Runtime native x86-64 (SSE4.1) JIT compiler for VU0 and VU1 microprograms.
 *
 * Compiles any VU0 or VU1 microprogram not covered by AOT vurecomp.py output
 * (fresh local builds without vu_programs.txt, unrecorded entry points such as
 * VU0 vcallmsr, disc-loaded or runtime-modified microcode, and indirect JR/JALR
 * targets) directly to W^X native x86-64 machine code on first execution.
 *
 * Exact to the cycle with Vu::Interpret (registers, flags, pipeline stalls,
 * Q/P latencies, flag queue, delay slots, E bits, and data memory) and supports
 * VU1 --vu-fast dead MAC/STATUS flag elimination.
 *
 * Set PS2HOST_VU_JIT=0 (or --vu-interpret) to disable the JIT for A/B checks.
 */

#include "ps2host/vu.h"

namespace ps2host {

/* Runs VU0/VU1 from `state.pc` in native JITted x86-64 code (returns true if
   any pairs executed). Safe no-op (returns false) on non-x86-64 hosts or when
   disabled via PS2HOST_VU_JIT=0. */
bool VuJitRun(Vu& vu, VuRunState& state, Vu::u64 limit);

/* Number of distinct VU programs compiled by the JIT in this process. */
Vu::u64 VuJitCompiledCount();

}  // namespace ps2host
