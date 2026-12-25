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

struct HostPadState;                    // run.h

constexpr u32 kPadReportBytes = 18;

/* From now on port `port`'s report is made each frame. */
void TakePadReports(u32 port);
/* Whether a controller is there. */
bool PadConnected(u32 port);
/* The last frame's report; false while there is none yet. */
bool PadReport(u32 port, u8* report);
/* The same for a game's step, which reads it once. In steady time
   (high_fps.h) steps and frames are apart - a slow PC's picture takes several
   frames, its steps are then made at once -: the reports made since the last
   step's are gone through, but a button's change is not passed over by the
   next one of the same button, which waits for the next step (half a second
   at most). So a press between two steps is seen, once. */
bool PadReportForStep(u32 port, u8* report);
/* The same for one device (run.h's HostDevicePad) and for the keyboard, for a
   game that reads its players' own devices - a split screen's. Each reader (a
   number of the game's, up to kStepReaders) goes through all that was pressed
   on its own: what one has read another still sees. A device is kept for a
   reader from its first read on; outside steady time both read the device as
   it is now. StepDevicesNow: what the reader has not read yet is let go. */
constexpr u32 kStepReaders = 4;
bool HostDevicePadForStep(u32 reader, u32 id, HostPadState* state);
void HostKeysForStep(u32 reader);                   // the keyboard goes on to this step's
bool HostStepKeyDown(u32 reader, int key);          // ... a key in it (HostKeyDown's)
void StepDevicesNow(u32 reader);
/* A port's motors: the large one's force, the small one 0 or 255. */
void SetPadMotors(u32 port, u8 large, u8 small);

}  // namespace ps2host

#endif
