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
| Sound effects: banks of PS-ADPCM, Capcom's driver | commands queued on the EE (a 12-byte ring at 0x00359640: key on with velocity/pan/pitch, volumes, reverb 0x44, bank upload 0x4D/0x4F) sent once a frame by SIF RPC (server 0, procedure 0) to Capcom's driver and Sony's hardware synth (modhsyn, modmsin) on the IOP, which play them on SPU2 voices | To do: the RPC answered on the host, the banks (Sony's HD/BD/SQ) read from EE memory, a native voice mixer (the SPU2's voice and reverb arithmetic, without its registers, DMA or the IOP) |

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
