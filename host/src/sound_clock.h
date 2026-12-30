/*
 * The sound's clock and its worker, with no emulation in them: what a native
 * sound driver (ps2host/libsd.h) runs on, in every build.
 *
 * The clock: a driver's ticks (libsd::AddHostTimer) and the port's own mixer
 * (mixer.h), run on to the present wherever the scheduler looks after them
 * (threads.cpp, vif1_worker.cpp). Where the second processor is emulated its
 * loop calls the two parts in the midst of its own (iop_vm.cpp); without it
 * (PS2HOST_NATIVE_ONLY) Run is the whole of the loop, in the same order.
 */

#ifndef PS2HOST_SOUND_CLOCK_H
#define PS2HOST_SOUND_CLOCK_H

#include <cstdint>
#include <functional>

namespace ps2host {
struct MixTaken;
}

namespace ps2host::sound_clock {

/* The emulated time in microseconds since it was first asked for. */
std::uint64_t NowUs();

/* The sound is heard (or recorded): mixed from the start, driver or none. */
void Hear();
bool Heard();

/* A driver's ticks: whether there are any; those due by `now_us`, each posted
   to the sound worker in order with the samples. */
bool HasTicks();
void Ticks(std::uint64_t now_us);

/* The mixer on to `now_us`: the samples due counted, the host's inputs taken
   for them, the mixing posted. True while a sample or more is still due. */
bool Mix(std::uint64_t now_us);

/* Both, to the present. */
void Run();

/* Held around the game's thread's work on the sound (PS2HOST_SOUND_TIME). */
struct GameThreadTime {
    GameThreadTime();
    ~GameThreadTime();
    std::uint64_t begun = 0;
};

#if !PS2HOST_NATIVE_ONLY
/* The emulated sound chip as the mixer's reference (sound_check.h): the same
   `count` frames mixed by it; it is made before the worker starts, to be let
   go after it (iop_libs.cpp). */
void MixReference(std::uint64_t first, std::uint32_t count, const MixTaken& taken);
void MakeReference();
#endif

}  // namespace ps2host::sound_clock

#endif  /* PS2HOST_SOUND_CLOCK_H */
