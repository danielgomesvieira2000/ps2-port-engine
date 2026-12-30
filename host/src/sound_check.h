/*
 * The port's own mixer against the SPU2's model, as they play
 * (PS2HOST_SOUND_NATIVE=check=<files' prefix>, a test's): the driver commands
 * both, the mixer is heard and recorded, and written beside it:
 *
 *   <prefix>.ref.wav      the SPU2's sound of the same samples (the streams in it as ever)
 *   <prefix>.notes.csv    a line a note: which voice and sample, its level on
 *                         each, the difference of the two, the first sample
 *                         each is heard at, the most the two differ
 *   <prefix>.effects.f32  the effects alone, 4 floats a frame: the SPU2's left and right, the mixer's
 *   <prefix>.reverb.f32   core 1's reverb alone, the same way
 *
 * and in the log, every time the driver read something back (a voice's level,
 * its end) that was not the same on both. Never on in play: it costs both.
 */

#ifndef PS2HOST_SOUND_CHECK_H
#define PS2HOST_SOUND_CHECK_H

#include <cstdint>
#include <string>

namespace ps2host {
struct MixTaken;
namespace iop {
class Spu2;
}
}  // namespace ps2host

namespace ps2host::sound_check {

#if PS2HOST_NATIVE_ONLY
/* (no model to compare with in a native-only build) */
inline void Started(int, int, int, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t) {}
inline void Same(const char*, int, int, int, int) {}
inline void Close() {}
#else
/* Before the first note, with mixer::UsePath(Check). */
void Open(const std::string& prefix);
void Started(int core, int voice, int bank, std::uint32_t sample, std::uint32_t pitch, std::uint32_t left, std::uint32_t right);
void Same(const char* what, int core, int voice, int reference, int native);
/* The reference's `count` frames mixed; then, the mixer's being mixed too, the two compared. */
void Mix(iop::Spu2& spu, std::uint64_t first, std::uint32_t count, const MixTaken& taken);
void Compare(std::uint64_t first, std::uint32_t count);

/* The files finished, the values read back counted in the log. */
void Close();
#endif

}  // namespace ps2host::sound_check

#endif  // PS2HOST_SOUND_CHECK_H
