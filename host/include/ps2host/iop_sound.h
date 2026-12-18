/*
 * Sound drivers of a port's own: host code in place of a game's IOP sound
 * modules (iop_vm.h runs those in the interpreter).
 *
 * The driver drives the same SPU2 the interpreter's libsd does (iop_libs.cpp),
 * through the same functions: entries and values exactly as sceSd* takes them
 * (ps2sdk libsd-common.h), IOP addresses as IOP RAM addresses. A module still
 * in the interpreter and the host driver share it.
 *
 * Time is the IOP's (NowUs). The driver's work comes three ways, all on the
 * EE's host thread, none at the same time as another:
 *   - its RPC servers (RegisterRpcServer), which call SoundCatchUp first, as
 *     the IOP would have run up to the request before its server saw it;
 *   - its tick (SetSoundTicker), run at its own time: the SPU2 has played up
 *     to the tick's moment when it runs, so what it keys on sounds from there;
 *   - a block transfer's half (SdSetBlockHalfHandler), at the sample the SPU2
 *     reads into the half, the one before free to refill.
 * With EnableNativeSound, iop::Run takes the SPU2 and the tick on to the
 * present though no IOP thread runs (every vertical blank, and as the EE
 * idles), and its output goes out as the interpreter's did (--audio,
 * --audio-wav).
 *
 * PS2HOST_SD_LOG=<file>: a line per libsd call that changes the SPU2, from
 * the interpreter's modules and from host code alike (PS2HOST_SD_LOG_ALL=1
 * adds the reads) - two runs' logs compare with engine/tools/sdlogdiff.py.
 */

#ifndef PS2HOST_IOP_SOUND_H
#define PS2HOST_IOP_SOUND_H

#include <functional>

#include "ps2host/host.h"

namespace ps2host::iop {

// libsd for host code: the same `S()` state and the same Spu2 the VM's libsd uses. EE host thread only.
void SdInit();
void SdSetParam(u32 entry, u32 value);    u32 SdGetParam(u32 entry);
void SdSetSwitch(u32 entry, u32 value);   u32 SdGetSwitch(u32 entry);
void SdSetAddr(u32 entry, u32 value);
void SdSetCoreAttr(u32 entry, u32 value);
int  SdSetEffectAttr(u32 core, u32 mode, s32 depth_l, s32 depth_r, u32 delay, u32 feedback);
void SdGetEffectAttr(u32 core, u32 out[6]);                  // {core, mode, depth_l, depth_r, delay, feedback}
u32  SdVoiceTrans(u32 ch, u32 mode, u32 iop_address, u32 spu_address, u32 size);   // returns size; NO completion event to host handlers
u32  SdBlockTrans(u32 ch, u32 mode, u32 iop_address, u32 size);
u32  SdBlockTransStatus(u32 ch);
/* Monotonic 48 kHz stereo sample count played by core `ch`'s block transfer
   (used by native video A/V sync against sdr Core 0 movie PCM). */
bool SdBlockTransActive(u32 ch);
u64  SdBlockTransPlayedSamples(u32 ch);
void SdSetBlockHalfHandler(u32 core, std::function<void(u32 core)> fn);   // fires inside Spu2::Advance at the half sample;
                                                                          // takes precedence over a guest transfer callback
// The native ticker: runs fn(now_us) every period_ns of IOP time while set; the SPU2 is advanced to each tick's time first.
void SetSoundTicker(u64 period_ns, std::function<void(u64 now_us)> fn);   // period 0 / null fn = stop
u64  NowUs();
void SoundCatchUp();                                         // advance SPU2 + owed ticks + half events to NowUs()
void EnableNativeSound(bool on);                            // makes iop::Run drive AdvanceNative even with an empty VM

/* Optional host audio mixer in place of the emulated SPU2 (NATIVE_RENDERER.md):
   when registered via SetNativeAudioMixer, AdvanceNative advances it instead
   of the emulated SPU2, EnableSound connects AudioFrames to it (detaching
   Spu2), and SetPcmInputVolume forwards to it. Pass nullptr to restore Spu2. */
struct NativeAudioMixer {
    using Output = std::function<void(const s16* frames, u32 count)>;
    using OutputFloat = std::function<void(const float* frames, u32 count, u32 channels)>;
    virtual ~NativeAudioMixer() = default;
    // Advance playback toward `now_us`; may stop early at a stream half boundary
    // so a host refill callback runs before playback resumes.
    virtual void Advance(u64 now_us) = 0;
    virtual u64  PlayedUs() const = 0;
    virtual void SetOutput(Output output) = 0;
    virtual void SetOutputFloat(OutputFloat output) { (void)output; }
    virtual void SetInputVolume(u32 core, u32 percent) { (void)core; (void)percent; }
};
void SetNativeAudioMixer(NativeAudioMixer* mixer);

}  // namespace ps2host::iop

#endif  /* PS2HOST_IOP_SOUND_H */
