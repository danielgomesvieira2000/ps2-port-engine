/*
 * What of the console a game still leans on, and who leans on it
 * (PS2HOST_SYSTEM_CENSUS=1): every hardware register read or written, every
 * kernel service, every interrupt handler run, every IOP RPC - each with the
 * guest function that did it and its callers, printed as the run ends.
 *
 * A line is `[census] kind what count function < caller < caller`, for a
 * script to sort by owner: the host does not know which of a game's functions
 * are its own and which a library's.
 */

#ifndef PS2HOST_SYSTEM_CENSUS_H
#define PS2HOST_SYSTEM_CENSUS_H

#include "ps2rt/types.h"

namespace ps2host::census {

enum class Kind : u32 { Read, Write, Syscall, IntcHandler, DmacHandler, Alarm, Rpc };

namespace detail {
extern const bool wanted;
}
inline bool On() { return detail::wanted; }

/* One more of `what` (an address, a service's number, a cause and its
   handler), by the guest function running now. The EE's thread only. */
void Count(Kind kind, u32 what, u32 second = 0);

/* The counts, and the frames they were made in, to stdout. */
void Report();

}  // namespace ps2host::census

#endif
