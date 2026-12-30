/*
 * libsd for native code: what a game's sound driver on the IOP asks of Sony's
 * sound library (sceSdSetParam, sceSdSetSwitch, ...), callable from the host
 * - a native driver in place of an interpreted module (a port's, Sony's
 * hardware synthesizer: ps2host/hsyn.h) writes the SPU2 exactly as the
 * module did, through the same library the host answers it with
 * (iop_libs.cpp). The entries are libsd's: SD_VP_VOLL | voice << 1 | core,
 * SD_S_KON | core, SD_VA_SSA | voice << 1 | core, ...
 *
 * And the IOP's clock for it: AddHostTimer runs a function every `period_us`
 * of the IOP's time, where the IOP's own hardware timers fire (sound_clock.cpp) -
 * a driver's 240 Hz tick at the moments the module's thread was woken.
 */
#pragma once

#include <cstdint>
#include <functional>

namespace ps2host::libsd {

using u32 = std::uint32_t;
using s32 = std::int32_t;

#if PS2HOST_NATIVE_ONLY
/* A native-only build has no model of the sound chip to write: the mixer
   (mixer.h) is all that plays, and nothing asks for one (mixer::Spu2 is
   false). */
inline void Init() {}
inline void SetParam(u32, u32) {}
inline u32 GetParam(u32) { return 0; }
inline void SetSwitch(u32, u32) {}
inline u32 GetSwitch(u32) { return 0; }
inline void SetAddr(u32, u32) {}
inline u32 GetAddr(u32) { return 0; }
inline void SetCoreAttr(u32, u32) {}
inline void SetEffectAttr(u32, u32, s32, s32, u32, u32) {}
inline void Write(u32, const std::uint8_t*, u32) {}
inline void SetNativeMix(bool) {}
inline void SetOffEffectIdle(bool) {}
#else
/* sceSdInit(0): every voice of both cores mixed dry and into the effect. */
void Init();
void SetParam(u32 entry, u32 value);
u32 GetParam(u32 entry);
void SetSwitch(u32 entry, u32 value);
u32 GetSwitch(u32 entry);
void SetAddr(u32 entry, u32 value);
u32 GetAddr(u32 entry);
void SetCoreAttr(u32 entry, u32 value);
/* sceSdSetEffectAttr(core, {mode, depth L/R, delay, feedback}); mode | 0x100
   clears the effect's work area as libsd does. */
void SetEffectAttr(u32 core, u32 mode, s32 depth_left, s32 depth_right, u32 delay, u32 feedback);
/* Sound memory written (a sceSdVoiceTrans's effect). */
void Write(u32 spu_address, const std::uint8_t* data, u32 size);

/* The SPU2 mixed for a native driver: without the capture rings an IOP
   driver could read back (Spu2::SetNativeMix) - the same sound, less work. */
void SetNativeMix(bool on);
/* A core whose effect is OFF takes no reverb steps: they give no sound, but
   write zeros at its work area's end - inside the other core's when a game
   gives both the same end (Outbreak: clicks in the reverb, now and then). */
void SetOffEffectIdle(bool on);
#endif

/* sceSdNote2Pitch(center note, center fine, note, fine). */
u32 Note2Pitch(u32 center_note, u32 center_fine, u32 note, u32 fine);

/* A function run every `period_us` of the IOP's time, from the IOP's timer
   service, until the program ends. */
void AddHostTimer(std::uint64_t period_us, std::function<void()> tick);

/* The sound off the thread that runs the game: a sound worker mixes the SPU2
   and runs what is posted to it (the timers' ticks, a native driver's work,
   every Set and Write above), in the order posted, at the samples the IOP's
   thread counted for them - the same sound, sample for sample, as on that
   thread, which then only counts the samples and takes the host's streams
   for them. Only with no IOP code driving the SPU2 (native drivers). Gets
   from other threads wait for the worker to catch up. */
void RunOffThread(bool on);
bool OffThread();                       // on: and this is not the worker
void Post(std::function<void()> work);  // run on the worker in order (now, if off)
void Flush();                           // hand what was posted to the worker (each IOP run's samples)
void Drain();                           // wait for what was posted
void Finish();                          // ...the last of it, as the program ends (PS2HOST_SOUND_TIME: said how long it took)

}  // namespace ps2host::libsd

namespace ps2host::libsd::entry {
// The entries native drivers use (libsd.h's values).
constexpr u32 kVolL = 0x0000, kVolR = 0x0100, kPitch = 0x0200, kAdsr1 = 0x0300, kAdsr2 = 0x0400, kEnvx = 0x0500,
              kVolXL = 0x0600, kVolXR = 0x0700;
constexpr u32 kPitchMod = 0x1300, kNoiseOn = 0x1400, kKeyOn = 0x1500, kKeyOff = 0x1600, kEndX = 0x1700,
              kVmixL = 0x1800, kVmixEL = 0x1900, kVmixR = 0x1A00, kVmixER = 0x1B00;
constexpr u32 kSsa = 0x2040;
// A core's (| core): main volume, mix, the inputs' volumes.
constexpr u32 kMmix = 0x0800, kMvolL = 0x0980, kMvolR = 0x0A80, kAvolL = 0x0D80, kAvolR = 0x0E80, kBvolL = 0x0F80,
              kBvolR = 0x1080;
// Core attributes (| core): sceSdSetCoreAttr's.
constexpr u32 kAttrEffectEnable = 0x2, kAttrIrqEnable = 0x4, kAttrMute = 0x6, kAttrNoiseClock = 0x8, kAttrSpdif = 0xA;
inline u32 Voice(u32 entry, u32 core, u32 voice) { return entry | voice << 1 | core; }
}  // namespace ps2host::libsd::entry
