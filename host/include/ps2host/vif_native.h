#pragma once
/*
 * Native VIF1 segmenter and bypass registry (docs/NATIVE_RENDERER.md):
 * intercepts VIF1 UNPACK + MSCAL/MSCNT segments keyed by the active VU1
 * microprogram before CPU UNPACK expansion into VU1 data memory.
 *
 * When a registered VifNativeProgram matches the VU1 microcode currently in
 * instruction memory (checked once per Vu::micro_generation()), the segmenter
 * defers selected UNPACK commands as zero-copy raw packed spans (referencing
 * the DMA chain words directly when intra-run, or staged when split across
 * runs) and dispatches the whole segment to the native handler on MSCAL/MSCNT.
 *
 *   - Taken (returns true): the deferred UNPACKs are never expanded into VU1
 *     data memory and Vu::Run is bypassed; VIF1 double-buffer state (TOP/TOPS/
 *     DBF/ITOP) is advanced as hardware does.
 *   - Declined (returns false): the segmenter transparently replays all
 *     deferred UNPACKs into VU1 data memory in stream order and runs the
 *     emulated VU1 microprogram.
 *
 * Environment controls:
 *   PS2HOST_VIF_NATIVE=on|off|check   (default: on)
 *     - on:    active native handlers bypass UNPACK + VU1 when taken.
 *     - off:   emulated VIF1 UNPACK + VU1 always runs.
 *     - check: runs native handler and emulated UNPACK + VU1 side by side,
 *              comparing kicked GIF words and reporting exact agreement.
 *   PS2HOST_VIF_PROFILE=1
 *     Logs a per-format UNPACK census and per-microcode segment counts at exit.
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ps2host/vif.h"
#include "ps2host/vu.h"

namespace ps2host {

/* Metadata for one UNPACK command inside a VIF1 segment. */
struct VifUnpackInfo {
    std::uint32_t command_word = 0;     /* raw 32-bit UNPACK VIFcode */
    std::uint32_t address = 0;          /* effective VU1 quadword address (tops added if flg) */
    std::uint32_t format = 0;           /* 0x0..0xF (vn<<2 | vl) */
    std::uint32_t num = 0;              /* 1..256 elements */
    std::uint32_t word_count = 0;       /* packed payload length in 32-bit words */
    std::uint32_t cl = 0, wl = 0;       /* STCYCL at time of UNPACK */
    std::uint32_t mode = 0;             /* STMOD (0 normal, 1 offset, 2 diff) */
    std::uint32_t mask = 0;             /* STMASK */
    std::uint32_t row[4] = {};          /* STROW */
    std::uint32_t col[4] = {};          /* STCOL */
    std::uint32_t tops = 0;             /* VIF1 TOPS when UNPACK was issued */
    bool masked = false;                /* CMD bit 4 */
    bool unsigned_ = false;             /* IMMEDIATE bit 14 (USN) */
    bool flg = false;                   /* IMMEDIATE bit 15 (FLG: relative to TOPS) */
};

/* A deferred UNPACK inside a VifSegment, pointing to raw packed DMA words. */
struct VifUnpackSpan {
    VifUnpackInfo info;
    const std::uint32_t* data = nullptr; /* raw packed words (valid during VifNativeProgram::run) */
};

/* One VIF1 draw/compute segment: all deferred UNPACKs leading up to MSCAL/MSCNT. */
struct VifSegment {
    std::uint32_t pc = 0;               /* byte PC of MSCAL/MSCALF/MSCNT */
    std::uint32_t top = 0;              /* TOP after buffer flip (what XTOP reads) */
    std::uint32_t itop = 0;             /* ITOP latched for this kick (what XITOP reads) */
    std::vector<VifUnpackSpan> unpacks;
};

struct VifNativeProgram {
    const char* name = nullptr;
    /* Whether VU1's instruction memory holds the microcode this handler replaces. */
    bool (*holds)(const Vu& vu) = nullptr;
    /* Optional predicate deciding whether a given UNPACK should be deferred
       (bypassed) rather than eagerly unpacked into VU1 data memory. If null,
       every non-STMOD-2 UNPACK while this program is active is deferred. */
    bool (*should_defer)(const VifUnpackInfo& info) = nullptr;
    /* Execute the segment from raw packed UNPACK spans. Return true if handled
       (bypassing emulated UNPACK + VU1), or false to transparently replay
       deferred UNPACKs into VU1 data memory and run emulated VU1. */
    bool (*run)(const VifSegment& segment, Vu& vu, VifStream& vif, std::uint32_t pc) = nullptr;
};

enum class VifNativeMode { kOff, kOn, kCheck };

/* Register a native VIF1 segment handler (returns its index, or removes via
   UnregisterVifNative for scoped unit tests). */
int RegisterVifNative(const VifNativeProgram& program);
void UnregisterVifNative(int handle);

/* Override/inspect mode (defaults to PS2HOST_VIF_NATIVE env var / kOn). */
VifNativeMode GetVifNativeMode();
void SetVifNativeMode(VifNativeMode mode);

/* True if at least one handler is registered and mode != kOff. */
bool VifNativeEnabled();

/* Statistics for a registered handler (used by tests and VifNativeReport). */
struct VifNativeStats {
    std::uint64_t taken = 0;
    std::uint64_t declined = 0;
    std::uint64_t agreed = 0;
    std::uint64_t differed = 0;
    std::uint64_t unpacks_bypassed = 0;
    std::uint64_t words_bypassed = 0;
};
bool GetVifNativeStats(int handle, VifNativeStats* out);

/* True when PS2HOST_VIF_PROFILE=1 is enabled. */
bool VifProfileEnabled();

/* Log native VIF1 bypass statistics and (if PS2HOST_VIF_PROFILE=1) the
   per-format UNPACK & microprogram census. */
void VifNativeReport();

}  // namespace ps2host
