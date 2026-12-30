# Sound without the sound hardware

A PS2 game's sound runs on the IOP: sound drivers there (Sony's libsd, a
game's own driver, CRI's ADX driver) are fed commands and PCM by the EE over
SIF, and drive the SPU2 - 48 voices of ADPCM with envelopes and reverb, and a
sound-data input for streamed PCM. The host interprets those IOP modules
(`iop_vm.cpp`) and emulates the SPU2 (`spu2.cpp`) - faithfully, but at a
cost (File #2: IOP 5.5%, SPU2 4.6%, polling 4.4% of the game thread), and
bound to what the console could play. The aim (P2 of docs/native/ROADMAP.md):
the game's sound answered natively at its libraries' boundaries, as its
movies are (MOVIES.md).

## The two halves (Resident Evil Outbreak File #2; File #1 is the same)

| Half | On the console | Natively |
|---|---|---|
| Streams: music, voices, ambience (CRI ADXT 8.92) | ADX decoded on the EE, the PCM sent over SIF (DTX) to CRI_ADX_Driver on the IOP, which feeds the SPU2's core 1 sound-data input (AutoDMA, dry: no reverb) | **Done (2026-12-19).** ADXT's API answered (`games/re_outbreak2/port/streams.cpp`), ADX decoded by `ps2host/adx.h`, mixed by the host (`HostStream*` in `ps2host/music.h`) |
| Sound effects: banks of PS-ADPCM, Capcom's driver | commands queued on the EE (a 12-byte ring at 0x00359640) sent once a frame by SIF RPC (server 0, procedure 0) to Capcom's driver - a sequencer: each sound a short script, run at 240 Hz into MIDI messages - and Sony's hardware synthesizer (modhsyn, modmsin), which plays them from Sony's HD/BD banks on SPU2 voices | **Step 1 done (2026-12-19):** the driver answered on the host (`games/re_outbreak2/port/sound_driver.cpp`), Sony's synthesizer natively (`ps2host/hsyn.h`), the SPU2 written through libsd for native code (`ps2host/libsd.h`) - no IOP code. **Step 2 built, off by default (2026-12-22):** the port's own mixer (`ps2host/mixer.h`) in the SPU2's place - "The port's own mixer" below |

## Effects, step 1: the drivers native, the SPU2 kept

- What the game sends (Capcom's opcodes, the bank format, the scripts, the
  synthesizer's formulas) was read from the modules' code and real banks;
  `sound_driver.cpp` and `hsyn.cpp` say it where they do it.
- The check is the SPU2's own: `PS2HOST_SPU2_TRACE=<file>` writes every
  write to it (parameter, switch, address, core attribute, effect, sound
  memory) with the emulated clock's time; `engine/tools/spu2_trace_diff.py`
  sets two in order. `desperate_times`, the interpreted modules against the
  native driver: **598 writes of 598 the same, in the same order, with the
  same values**; the voices' at the same milliseconds, the banks' uploads
  17-147 ms sooner (they load at once: no IOP transfer thread), a few
  start-up writes 26 ms later (the driver starts at the game's first
  command). The recordings: in step, the level 0.00 dB apart.
- What took finding: the HD's Head chunk (after its tag: chunk size, HD size,
  BD size, then the Prog/Sset/Smpl/Vagi offsets); the module keys each
  core's queued voices on together, core 0 first; the reverb's mode is set
  without the work area's clear flag; voices are taken from 23 down and
  freed to the back; the silence at 0x5080 is four ADPCM blocks, the first
  flagged 7.
- The IOP's share: 4.9% to 3.6% (CRI's idle driver is what is left of it).
- The game waits less for its banks (none pending), so later frames of the
  scripted runs shift; recorded again.

## No IOP code for sound (2026-12-19)

- CRI's IOP driver (server 0x90000200), idle with the streams and movies
  native, is answered too: its only calls are the EE library's start (six
  procedures making its transfer objects; each answered with IOP memory of
  the size the module gave). `PS2HOST_RPC_TRACE=<sid>` logs a module
  server's calls and answers - how its answers were read.
- With no module left, the SPU2 still plays from boot (`iop::Run` keeps going
  while the sound is on).
- The IOP's share: 3.6% to 0.1%. The sound: sample for sample the same up to
  the first stream; after that a stream can land up to 14 ms (under a frame)
  apart from the effects, as the SPU2 was played to a different point when
  the frame started it; every second's level the same (spread 0.11 dB).
- The SPU2 mixed for native drivers (`libsd::SetNativeMix`): no capture rings
  written back to sound memory; the output byte for byte the same.
- Scripted runs: the driver's interrupts (48 a second) were stopping points
  for `--virtual-time`'s jumps to the next event; without them one cutscene
  (`flashback`) runs about a frame differently (the same scenes, in step
  again by its end), and the 120 fps walk after it with it - recorded again.
- `PS2HOST_CRI_DRIVER=emulated` runs CRI's module again (as do
  `PS2HOST_STREAMS=emulated` and `PS2HOST_MOVIES=emulated`).

## The sound off the game's thread (2026-12-19)

With no IOP code driving the SPU2, a sound worker mixes it
(`libsd::RunOffThread`, `sound_clock.cpp`). The game's thread only:

- counts the samples due at each IOP run (`Spu2::Due`, the clock's same
  arithmetic) and takes the host's streams, the movie's sound and the music
  for them (`MusicTake`: their clocks move on there, as the game reads them);
- posts, in order: the mixing of those samples (`Spu2::Mix`, then
  `MusicApply` - the same sums), every libsd Set and Write, each 240 Hz tick
  of the native driver, each frame's commands (the banks they load copied
  from EE memory first) - handed over a batch per IOP run.

The worker runs them in that order, so the sound is the same sample for
sample as mixed on the game's thread: `desperate_times` and `main_menu`
recorded both ways, byte for byte the same. The game's thread: SPU2 12.7%
of it to ~1.3% (the counting and taking; the profile's SPU2 line now the
worker's - its sections add every thread's). Wall time of `desperate_times`
9.25 s to 8.6-8.8 s (it runs some 14x real time, the worker at times
behind it; at real time the worker has room to spare). At most 1,024
batches queue ahead of the worker. Drained at exit, before the audio
device and the WAV close. `PS2HOST_SOUND_THREAD=off` mixes on the game's
thread again.

`PS2HOST_SOUND_DRIVER=emulated` runs Capcom's and Sony's modules again;
`PS2HOST_SOUND_LOG=1` logs each bank loaded and each sound started.

## The port's own mixer (2026-12-22, off by default)

With `native_sound=1` in the PC settings (or `PS2HOST_SOUND_NATIVE=1`) no
part of the SPU2 is emulated: the driver and the synthesizer tell a mixer of
the port's own (`mixer.cpp`) of banks, notes, volumes and reverbs.

What it is:

- Floating point, 48 kHz (the output's rate), on the sound worker's thread.
- A **voice** has a sample, a place in it, a rate, a gain a side, an envelope
  and where it is sent (dry, reverb, each side).
- A **sample** is decoded once from the bank's ADPCM, when first played, and
  kept while the bank is. A looped one's passes are laid out until two are
  the same (the ADPCM's decoder carries on through the loop, so the first
  times round can differ a little), then the last is repeated.
- The **envelope** follows the bank's own numbers in the console's steps of
  1/32768: the driver reads it back to know when a note has ended, so it is
  exact.
- The **reverb** is an effect with its own memory: libsd's ten presets (the
  game uses "studio C" on bus 1, at a depth per area), at the console's 24 kHz.
- **Two buses**, as the driver set the two cores up: bus 0's mix goes into bus
  1's, dry and into its reverb. Sums are limited where the console's were.
- The ADX **streams**, a movie's own sound and the player's music are inputs of
  the same mix, as they are.

It is made to sound the same, not better: the console's 4-point Gaussian
interpolation (a gentle low-pass) is the only one there is, 24 voices a bus
with the console's stealing, gains that change at the driver's 240 Hz ticks
without smoothing. One fault of the console is left out, as the user decided
(2026-12-22): the driver puts both cores' reverbs at the same place in sound
memory, and core 0's, "off" but running, writes zeros over the last 8 samples
of core 1's - some echo lost, a faint tick, once a turn of the memory (0.6 s
for "studio C"). The mixer's echo has no such gap, and so differs from the
console's by that much (about 26 dB under it). Measuring against the SPU2's
model (`check=`, below, and the host tests) puts the fault back, so that
everything else can be held to the model.

What still goes through the SPU2's registers:

- With the setting off (the default): everything but the streams, as before.
- With it on: nothing. `PS2HOST_SOUND_DRIVER`, `_STREAMS`, `_MOVIES` or
  `_CRI_DRIVER=emulated` (an IOP module that drives the SPU2 itself) turns it
  off, and says so.

What differs, on purpose:

- **Rounding.** The SPU2 rounds every product down, which adds a steady few
  units of 32,768 a voice. The mixer does not.
- **A mute command** (0x41) is played by neither: the SPU2's model never did.
  The game sends it once, at the start, on and off at once.

### The check

`PS2HOST_SOUND_NATIVE=check=<prefix>` runs both side by side in one game run:
the driver commands both, the mixer is heard, and every value the driver reads
back (a voice's level, its sample's end) is compared as it is read. It writes
the SPU2's sound, a line a note, the effects alone and the reverb alone
(`sound_check.h`); `engine/tools/sound_check.py <prefix>` measures them against
fixed limits, and `--wav off.wav on.wav` two recordings of separate runs.
`ps2host_tests` has the same check on made-up samples: every filter, loops,
random envelopes, rates and volumes, notes let go, cut and started over, all
ten reverbs. `PS2HOST_SOUND_TIME=1` prints the processor time of the sound
worker and the game's thread's share.

Measured on five recorded runs of File #2 (menus, zoo_street, dt_licker,
items_pick and the opening movie). The limits were set before the first
recording was measured and have not been moved.

| | limit | menus | zoo_street | dt_licker | items_pick | movie |
|---|---|---|---|---|---|---|
| **What is heard** (16 bits, on against off): a second's level, most apart | 0.1 dB | 0.060 | 0.060 | 0.068 | 0.068 | 0.000 |
| the difference in a second, most | -70 dBFS | -84.4 | -84.1 | -84.6 | -84.8 | none |
| spectra alike, least | 0.99 | 0.9985 | 0.9985 | 0.9985 | 0.9985 | 1 |
| **Notes** heard | | 419 | 354 | 375 | 93 | 0 |
| a note's level, most apart | 0.1 dB | 0.010 | 0.020 | 0.008 | 0.008 | |
| the difference against the note, most | -40 dB | -43.8 | -43.1 | -44.9 | -46.2 | |
| the same with its steady part | | **-35.2** | **-35.8** | **-36.1** | **-37.2** | |
| first heard, most apart | 48 samples | **68** | **55** | **89** | **163** | |
| notes past that | | 3 | 1 | 3 | 1 | |
| **Reverb alone**: a second's level, most apart | 0.5 dB | 0.012 | 0.012 | 0.017 | 0.012 | |
| the difference against it, most | -25 dB | -34.6 | -34.6 | -34.6 | -34.6 | |
| spectra alike, least | 0.98 | **0.896** | **0.896** | **0.893** | **0.896** | |
| **Effects alone**: spectra alike, least | 0.99 | **0.895** | **0.895** | **0.842** | **0.631** | |
| Values the driver read back, not the same | 0 | 0 of 24,650 | 0 of 21,249 | 0 of 23,291 | 0 of 8,653 | none read |

What is heard is within every limit. In bold, what is past one:

- The spectra of the effects and the reverb alone: these two are taken before
  the mixer's output is made 16 bits, while the SPU2's are 16 bits already, so
  its rounding noise is compared with nearly nothing in the bands the sound
  leaves empty. With the mixer's rounded the same way, one second of the 283
  under the limit stays under it (0.973, items_pick).
- 8 notes of 1,241 pass -72 dBFS 1 to 3.4 ms apart. All start in step (their
  levels and differences are within the limits); the SPU2's downward rounding
  most likely carries a slow beginning over that line a little sooner or later.
- A note's difference is judged with its steady part taken out, as a second's
  is. That was changed after the first measurement; as first defined, some
  quiet notes are past the limit (the row "with its steady part").

An early version failed on the reverb: the console's oddity above was missing,
then fell in the wrong place after a silence. Both were found by this check.

Processor time of the sound worker, off and on: menus 4.3 and 1.1 s,
zoo_street 3.5 and 0.8, dt_licker 5.3 and 1.7, items_pick 3.9 and 0.8, the
movie 2.1 and 0.2. The game's thread on sound: 0.45-0.94 s and 0.08-0.29 s.
(One run each, three side by side on a shared computer.)

The recorded runs' pictures (47 checks, both renderers) are as recorded with
the mixer off and on. The recorded sound with it off is the same bytes as
before the mixer was made (zoo_street, dt_licker, items_pick). A player's movie
with its own sound track: the same with both. Not tried: a sound device, File
#1, Linux and Android builds, play over the network.

### A build without the console's parts

`PS2HOST_NATIVE_ONLY` (CMake, off unless asked for; `port.py build --native-only`, which builds in
`build/port/cmake-native`) leaves out of the program what a wholly native port no longer runs: the IOP's interpreter,
its libraries and its servers (`iop_vm`, `iop_libs`, `iop_inet`, `iop`, `cdvd`, `fileio`, `loadfile`, `iopheap`,
`mcserv`), the SPU2 (`spu2`, and `sound_check`, which measures against it) and the IPU (`ipu`). They are not compiled.

- The sound needs none of them. In native play nothing is written to the SPU2's registers and nothing read back, so
  there is no store of them either: `mixer::Native()` is always true, and the driver's libsd calls are empty.
- What the driver still needs is `sound_clock.cpp`, in both builds: the sound worker, the 240 Hz ticks and the count of
  the samples due. With the IOP in the build its loop (`iop::Run`) calls the ticks and the mixing between its own
  steps; without it `sound_clock::Run` is the loop, in the same order.
- `without_iop.cpp` answers what the scheduler and the devices ask of the IOP: nothing waits, nothing comes. The
  controllers' server (`dbc.cpp`) and a port's own (`RegisterRpcServer`) stay, called where the game asks
  (`BoundRpcServer`, `AnswerRpc`, `rpc_servers.cpp`).
- The port must do the rest natively: files, streams, movies, the sound driver, the memory card. One that runs a
  module of its game's (`iop::RunModule`) does not link in this build. `native_sound=0` and `PS2HOST_SOUND_NATIVE=0` or
  `=check` are said in the log and passed over.
- The host's tests of the left out parts are left out too.

### Several of them at once: parts

A game that runs more than one world in one program (a split screen whose players are in different rooms) can give each
its own sounds. The mixer has up to four **parts** (`mixer::UsePart`, `PartBegins`, `PartLevel`, `PartEnds`), each a whole
mixer - voices, both reverbs, volumes - with a level that fades, and `ps2host::hsyn` has a synthesizer (ports, banks) for
each; both speak of the part in use. A part at level 0 is not worked out: its voices stand still and go on later.
`hsyn::CopyPart` gives a part the banks of another, not its notes, so nothing sounds twice. All of it belongs to the
sound's thread. With part 0 alone, at full, the samples are the ones there were before (compared bit for bit).

### Possible improvements (not done: they change the sound)

- A better interpolation (6-point or windowed sinc): brighter, less aliasing.
- More than 24 voices a bus: no note cut short for another.
- Volume and pan smoothed between the driver's ticks: no zipper steps on fast fades.
- No limit inside the buses: loud scenes mixed with headroom, limited once at the end.
- The reverb without the console's faint ticks (`Reverb::Beside` left out).
- The reverb at 48 kHz: its tail is cut at 12 kHz now.

## Streams, as done

- The boundary: ADXT's API, which only the game's sound module
  (0x00139xxx-0x0013Axxx) and Sofdec call - Create, StartAfs, EntryAfs,
  StartSeamless, SetSeamlessLp, ResetEntry, GetNumFiles, Stop, Pause, GetStat,
  SetWaitPlayStart, IsReadyPlayStart, SetOutVol, GetOutPan, GetErrCode, three
  setters; its server 0x00186AF8 still runs (ADXF reads the sound banks with
  it), each native player moved on after it.
- The game sees CRI's states: header (DECINFO), preparing (PREP; held there
  while told to wait - a cutscene's voice, let go on its cue), playing,
  decoded to the end, played to the end - a step a frame.
- Files: found as ADXF finds them (`port/afs.h`), read from the disc as they
  play. File #2's 4,186 ADX files: standard ADX, unencrypted; voices mono
  24 kHz, music and ambience stereo 48 kHz, 18 looping (they loop at their
  loop points until stopped).
- Decoded a third of a second ahead, to 48 kHz (4-point Hermite), into a host
  stream; the SPU2's output takes it by the emulated clock, as it took the IOP
  driver's - the game's other sound and the movies' pictures keep that clock.
- Volume: ADXT's tenths of a dB as a linear gain; CRI's chain was unity
  (measured: the same level to 0.01 dB).

## How it was checked

- `engine/tools/audio_compare.py`: two `--audio-wav` recordings lined up and
  compared a second at a time - level and spectrum (a native path cannot be
  byte-for-byte the emulated one).
- Every ADX file on the disc decoded to its declared length (743 million
  frames, 7,000x real time); a looping one played past its loop.
- `main_menu`: 18 seconds of music, level median +0.01 dB, spectra 1.000
  alike. `desperate_times` (menus, a cutscene with its voice track, the area's
  looping music, the sound effects): 83 seconds, median +0.06 dB, every
  second alike but the first quarter second of the opening's music (the
  native stream starts some 40-70 ms sooner: no IOP buffering).
- Real time with the audio device: the output never ran dry, 0 frames
  dropped.
- The IOP's share of the game thread: 10.3% to 5.0% (CRI's driver idle).
- Scripted runs: a stream ready sooner moves what waits on it, so the runs'
  later pictures shift by a few frames (looked at side by side: the same
  scenes); the runs were recorded again.

A player's own sound: `mods\sound\<name>.<ext>` plays in place of the stream
of that name (partition 3's names, else `p<partition>_<file>`): WAV, MP3
(minimp3), ADX, Opus in WebM/MKV (`webm_file.cpp`, sound alone) on every
system, the system's formats on Windows (Media Foundation); looped from its
start where the game's loops. Checked: an MP3, an Opus WebM and a WAV each
heard in its place in `desperate_times` (their tones found in the
recording), the game's own ADX around them.

`PS2HOST_STREAMS=emulated` plays streams the old way; `PS2HOST_STREAM_LOG=1`
logs each start, its name, file and format; `PS2HOST_SOUND_DIR` looks in
another folder (a test's).
