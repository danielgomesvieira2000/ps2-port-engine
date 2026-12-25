/*
 * Sony's hardware synthesizer (modhsyn, "SPU2_Synthesizer_Module" 1.04, with
 * modmsin's message input), natively: what an IOP sound driver - Resident
 * Evil Outbreak's (Capcom's, games/re_outbreak2/port/sound_driver.cpp) -
 * plays its MIDI messages through, from banks in Sony's HD/BD format, onto
 * the SPU2's voices through libsd (ps2host/libsd.h): the writes the module
 * made, the module no longer interpreted - or on the port's own mixer's
 * (ps2host/mixer.h: mixer::Native()), told of notes, not registers.
 *
 * What is here is what such a driver uses: MIDI mode (not modhsyn's SE
 * sequences), note on/off with layered splits, sample sets and samples,
 * program change, pitch bend, CC 1/2/7/10/11/64/120/121/123, the reverb
 * NRPNs, the per-note F9/FD messages; voice allocation (each core's voices
 * from 23 down, freed ones to the back), stealing by priority, key-on on the
 * tick after, volume and pitch refreshed each tick and written on change, a
 * voice freed when its envelope has ended. Not here (none of File #2's banks
 * use them - checked as they load, and said in the log): LFOs, portamento,
 * envelope key-follow, key and velocity crossfades, modhsyn's SE mode.
 */
#pragma once

#include <cstdint>
#include <vector>

namespace ps2host::hsyn {

using u8 = std::uint8_t;
using u32 = std::uint32_t;

constexpr int kPorts = 16;

/* modhsyn#4: the synthesizer reset - every port's 16 channels, both cores'
   24 voices free. */
void Init();
/* modhsyn#6: port `port`'s bank: its HD (copied), its BD at `spu_address` in
   sound memory (already there) and, for the port's own mixer (ps2host/mixer.h),
   the BD itself. False if the HD is not Sony's. */
bool Load(int port, u32 spu_address, const std::vector<u8>& hd, const std::vector<u8>& bd = {});
/* A core's reverb (sceSdSetEffectAttr's numbers: mode | 0x100 clears its memory),
   on whichever plays the voices. */
void SetReverb(u32 core, u32 mode, std::int32_t depth, u32 delay, u32 feedback);
/* modmsin#7: a channel message (status | d1 << 8 | d2 << 16) for `port`. */
void ShortMessage(int port, u32 message);
/* modmsin#9: a special message, F9 (5 bytes) or FD (7). */
void SpecialMessage(int port, const u8* bytes);
/* modhsyn#5: a tick - the ports' messages, the voices to key on, every
   voice's volume and pitch, the voices ended. */
void Tick();
/* modhsyn#10, #12, #13: a port's volume (0x100 full), its notes off, its sound off. */
void SetVolume(int port, u32 volume);
void AllNotesOff(int port);
void AllSoundOff(int port);
/* modhsyn#17: each channel's state - bit 0 voices held, bit 1 sustained, bit 2 released. */
void ChannelState(int port, u8 out[16]);
/* modhsyn#18: 0 mono (pan ignored), 1 stereo. */
void SetOutputMode(int stereo);

/* The synthesizer of each of the mixer's parts (mixer.h: UsePart says whose is
   meant by all of the above). */
/* Part `to`, set up as `from` is - its banks, channels, volumes and reverbs -
   with nothing sounding; its mixer too. */
void CopyPart(int from, int to);
/* One port's bank and channels, from a part to another, whose voices of it are cut. */
void CopyPort(int from, int to, int port);
/* The two change places, their mixers too. */
void SwapParts(int a, int b);

}  // namespace ps2host::hsyn
