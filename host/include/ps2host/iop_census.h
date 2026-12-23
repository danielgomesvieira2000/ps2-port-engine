/*
 * What of the PS2's second processor a run still uses (PS2HOST_IOP_CENSUS):
 * its RPC servers bound and called, the SIF's transfers and commands, the
 * modules loaded or interpreted, and whatever a port counts of its own (a
 * library's server functions). Printed when the run ends, by group.
 *
 * PS2HOST_IOP_CENSUS=1: one count a line; =<frame,frame,...>: a column for
 * each span between those frames (boot, menus, a load, play). Off, a call to
 * Count costs one test.
 */

#ifndef PS2HOST_IOP_CENSUS_H
#define PS2HOST_IOP_CENSUS_H

#include <cstdint>
#include <string>

namespace ps2host::iop_census {

bool On();
/* One more of `what` in `group`, with `bytes` it moved. */
void Count(const char* group, const std::string& what, std::uint64_t bytes = 0);
/* The counts, as the run ends (host.cpp). */
void Report();

}  // namespace ps2host::iop_census

#endif  /* PS2HOST_IOP_CENSUS_H */
