#pragma once
/*
 * High frame rates for a ported game: more pictures a second than the
 * game's own, the game still stepping at its own rate (its physics, timers
 * and menus as on the console), the pictures between its steps drawn with
 * what moves placed between them. The FRAME RATE setting ("frame_rate":
 * "60", "120" or "display", the screen's own refresh; PS2HOST_FRAME_RATE
 * instead).
 *
 * The engine keeps the rate (the vertical blanks: SetFastForward's whole
 * multiples, SetBlankRate's others), the steps a picture asks for, where the
 * picture is between the game's last two steps, the transforms and camera
 * values taken down after each step, placed for each picture and put back,
 * cuts, stepping down where the machine cannot keep up, and a trace. A game
 * says where its things are (HighFpsGame) and calls in at five places of its
 * own loop (the hooks below, from its overrides). The skill
 * `ps2-high-fps` (engine/.claude/skills) is how a game's are found.
 *
 * Test switches: PS2HOST_HIGH_FPS_FROM=<frame> (60 until then: a scripted
 * run's presses land as at 60), PS2HOST_HIGH_FPS_NO_BLEND=1 (nothing
 * placed), PS2HOST_HIGH_FPS_TRACE=<file> (a CSV line a frame:
 * engine/tools/high_fps_trace.py), PS2HOST_HIGH_FPS_POKE=<hex address> (+0.5
 * to the float there before each picture's draw: whether the draw reads it).
 */

#include <vector>

#include "ps2rt/types.h"

namespace ps2host {

/* Where a game's transforms are: memory scanned after each step for
   RenderWare's RwMatrix (right, up, at, pos - four floats each; the first
   three orthonormal), every 16 bytes. Only memory that holds the game's
   objects: a scan that blends a buffer of something else (a movie's)
   breaks it. */
struct HighFpsRegion {
    u32 begin, end;
};

/* A camera's own values (where it is, the way it looks, its field of view):
   the floats from `address`, blended one by one (only values of 1e-6 to
   1e6 either way: a pointer, a count or a flag reads as a far smaller
   float), its position at float `position` (x, y, z) and the way it looks
   at `direction` (-1: none) - those two for its cuts. `quaternion`: the
   way it looks is a rotation's quaternion (x, y, z, w from `direction`),
   blended as one - q and -q are the same rotation, and blended one by one
   across that sign the in-between passed near zero, no rotation at all. */
struct HighFpsCamera {
    u32 address;
    int floats = 16;
    int position = 12;
    int direction = 8;
    bool quaternion = false;
};

struct HighFpsGame {
    // The game's steps a vertical blank on the console: 1 for a game that
    // steps 60 times a second (Burnout 3), 0.5 for one that draws 30 pictures
    // a second, a step each (Resident Evil Outbreak) - its own picture rate
    // 60 or 30; above it, a high frame rate (FRAME RATE 60 is one for it).
    double steps_per_blank = 1.0;
    // FRAME RATE's value when the setting is not set: the game's own rate.
    const char* default_rate = "60";
    std::vector<HighFpsRegion> transforms;
    std::vector<HighFpsCamera> cameras;
    // Further a step than this (in the game's units): a cut, not motion.
    float cut = 50.0f;
    // The game's own frames going on (HighFpsFrameSteps) within this many
    // HighFpsPicture calls: it is running; else 60 again.
    int running = 8;
    // Down to 60 only after this many HighFpsPicture calls wanting it.
    int settle = 30;
    // Blanks (at 60: so many more above it) without a frame of the game's:
    // it has stopped (a loading screen, a movie) - 60 again (HighFpsBlank).
    int gone = 30;
    // The game can make several steps for one picture and leave a picture
    // out (HighFpsSteady): its speed is kept whatever the PC manages.
    bool steady = false;
    // For the trace only: where things the player watches are (3 floats, a
    // position the game keeps - a player's car), each traced through the
    // transform nearest it - how its drawn place went from picture to
    // picture against the camera's.
    std::vector<u32> subjects;
};

/* The game's, once, at start-up. */
void HighFpsConfigure(const HighFpsGame& game);

// ------------------------------------------------------------ the hooks
//
// In the order a frame of the game's runs them:

/* 1. Its frame starting, before its steps: what was placed for the last
   picture put back (only what is still as placed: what its draw wrote
   anew stays). */
void HighFpsFrameStart();

/* 2. Its steps run; then, once a frame, after them: `steps_so_far` - the
   game's own count of the steps it has run (any counter it keeps, that
   goes up by one a step) - and `blanks`, the vertical blanks the last
   picture took. True: the frame ran a step (at 60, always) - its
   once-a-frame logic that must go once a step runs, then HighFpsStepped. */
bool HighFpsFrameSteps(u32 steps_so_far, unsigned blanks);
void HighFpsStepped();

/* 3. Before its draw, each picture: the rate chosen (as the setting, and
   whether the game is running), what moves placed for the picture. May be
   called more than once a picture. */
void HighFpsPicture();

/* 4. Where it works out how many steps its next frame runs: above 60, as
   many as 60 a second asks for the blanks the picture took (`blanks`), up
   to `most`; -1 at 60 (the game's own count). */
int HighFpsSteps(unsigned blanks, int most);

/* 5. Each vertical blank's start, in every mode of the game (its blank
   handler): back to 60 when its frames have stopped. */
void HighFpsBlank();

/* Back to the game's own rate at once, where the game knows its frames
   should not be above it from now - not after HighFpsBlank's wait (`gone`
   blanks): a movie starting (Resident Evil Outbreak's, played half a second
   at the wrong cadence, ran short). */
void HighFpsLeave(const char* why);

/* Pictures the game was too late to make, besides those shown late: they
   count when the rate steps down (a game that makes its own pictures between
   steps can be held up by its processor, with the pictures it has shown in
   time). */
void HighFpsLate(unsigned pictures);

/* On: the rate found to be too much for this machine stays so for three
   minutes - twice as long each time it is found again - or until FRAME RATE
   is set anew, however often the game's frames stop - for a game whose frames stop at every door, where trying the full
   rate each time cost seconds of late pictures. And one picture in ten late:
   60 at once, not by way of 120. Off (as it is unless called):
   forgotten at each stop. Each call forgets what was found. */
void HighFpsKeepLimit(bool on);

/* Above the game's own rate: the rate (pictures a second; 0 at its own). */
double HighFpsRate();

/* Where the picture drawn now is between the game's last two steps (1: as
   the last left it) - for a game that makes its pictures between steps
   itself (from its display lists: ps2host/display_list.h). */
float HighFpsPictureTime();

/* The game's speed kept whatever the PC manages (PS2HOST_STEADY_TIME, on
   unless 0; never in virtual time): FRAME RATE is then a limit. The blanks
   that were lost count (HighFpsBlanks), a picture may take several steps
   (HighFpsSteps' `most`: kHighFpsMostSteps; past them the time is let go, no
   rush after a stop), and the rate is not stepped down for late pictures.
   The game steps those before the last without drawing them, and makes no
   picture while two are waiting to be drawn (HighFpsQueued). */
bool HighFpsSteady();
constexpr int kHighFpsMostSteps = 7;
/* The blanks that have come since the start, those lost with them. */
u64 HighFpsBlanks();
/* A picture's lists have all been sent; those not yet drawn, by the frames'
   ends that have gone after them. */
void HighFpsPictureSent();
unsigned HighFpsQueued();
/* The longest time between two drawn since this was asked last, ms. */
double HighFpsDrawnGap();
/* The longest a picture took from being sent to being drawn since this was
   asked last, ms: how far a film's picture is behind its sound. */
double HighFpsDrawnBehind();
/* ... and the mean of the last some sixteen. */
double HighFpsDrawnUsually();

/* PS2HOST_SPEED_LOG=1: a line each real second - the game's steps, the
   pictures made, the blanks and how many were lost. A game's hooks count its
   steps and its pictures here. */
void SpeedStep();
void SpeedPicture();
/* The pictures counted so far, and how many a second are asked for: FRAME RATE's, or the game's own. Any thread. */
std::uint64_t SpeedPictures();
double SpeedRate();
/* A test's slow PC: PS2HOST_TEST_SLOW=WHERE:MS[,MS2,N] - each picture held up
   MS more (every Nth MS2), "ee" in the game's thread, "gs" in the drawing's.
   Called there with its name; nothing without the switch or in virtual time. */
void TestSlow(const char* where);

/* The game's own picture rate (60, 30) - 0 when it has not configured a
   high frame rate (HighFpsConfigure): the F9 panel's FRAME RATE row. */
double HighFpsOwnRate();

}  // namespace ps2host
