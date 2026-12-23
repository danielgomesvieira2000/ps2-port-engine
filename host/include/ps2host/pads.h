/*
 * The controllers without the console's libraries: a port that answers its
 * game's pad library itself (the calls the game makes: is one there, its
 * buttons, its motors) asks here - no server on the I/O processor, no data
 * blocks written into guest memory, no socket.
 *
 * A report is the DualShock 2's 18 bytes (dbc.cpp): the buttons (two bytes,
 * a pressed one's bit 0), the sticks (right X, Y, left X, Y), 12 pressures.
 * It is made once a frame, where the libraries' blocks are written: the same
 * devices, script, hooks, holds and recording, the same frame's.
 */

#ifndef PS2HOST_PADS_H
#define PS2HOST_PADS_H

#include "ps2rt/types.h"

namespace ps2host {

constexpr u32 kPadReportBytes = 18;

/* From now on port `port`'s report is made each frame. */
void TakePadReports(u32 port);
/* Whether a controller is there. */
bool PadConnected(u32 port);
/* The last frame's report; false while there is none yet. */
bool PadReport(u32 port, u8* report);
/* A port's motors: the large one's force, the small one 0 or 255. */
void SetPadMotors(u32 port, u8 large, u8 small);

}  // namespace ps2host

#endif
