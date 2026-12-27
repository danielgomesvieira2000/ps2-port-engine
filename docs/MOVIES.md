# Movies without the movie hardware

A PS2 game plays its movies through a library on the EE (CRI Sofdec, Sony's
libmpeg, ...) that drives the IPU - the EE's MPEG decoder - by DMA. The host
emulates the IPU (`host/src/ipu.cpp`), and that works, but a movie then costs
most of the game thread (55-67% for Resident Evil Outbreak File #2's) and can
only ever show what the console could: a 512 x 448 frame. The pieces below
let a port answer the game's movie library itself instead, and play a
player's own videos in place of the game's.

## The pieces (engine/host)

| Piece | What it does |
|---|---|
| `ps2host/mpeg_video.h` - `VideoDecoder` | MPEG-1/2 video, progressive pictures (all a PS2 game's movies use): I/P/B, both quantisations, intra VLC tables, scans, matrices. Its pixels are the IPU's to the bit - the same IDCT (`host/src/mpeg_idct.h`, shared with `ipu.cpp`), dequantisation and mismatch control; `ToRgba` is the IPU's CSC. Damaged slices are concealed (the previous picture's pixels) and counted; interlaced streams are refused (`Failed`). ~1,600 pictures a second at 512 x 320 on one core. |
| `ps2host/mpeg_video.h` - `ProgramStream` | An MPEG program stream (MPEG-1 system layer - Sofdec's .sfd - or MPEG-2's) split into its video and first audio stream; an elementary stream (.m2v) passed through. |
| `ps2host/mpeg_video.h` - `AudioDecoder` | MPEG audio layers I-III (minimp3) to 16-bit stereo at 48 kHz. |
| `ps2host/media_file.h` | A modern file: AV1 + Opus in WebM or Matroska decoded by the engine itself on every system (`host/src/webm_file.cpp`: a streaming Matroska reader, dav1d 1.5.1 and libopus 1.5.2 - BSD, pinned, built by `host/av1_opus.cmake`, dav1d's C paths without its assembly: 1080p in real time); else, on Windows, the system's (Media Foundation: MP4, MOV, MKV...; H.264, HEVC, VP9; AAC, MP3). Pictures as BGRA, sound as stereo 48 kHz; `Decoder()` says whose. |
| `ps2host/run.h` - `SetMoviePicture` | A movie's picture in place of the game's, at its own resolution, letterboxed into the picture's shape; every presenter and the frame dumps show it. The window's display keeps it as a texture (`Display::SetPage`): sent once a picture, not once a blank; `SetPagePicture` lays one over the game's picture the same way (`PS2HOST_NO_PAGE=1`: by the processor, as where the display cannot). |
| `ps2host/music.h` - `MovieSound*` | A movie's own sound in place of the game's (muted under it), mixed into the SPU2's output by the emulated clock; `MovieSoundPosition` is the clock the movie's pictures follow. |

## A port's side (Resident Evil Outbreak File #2: `games/re_outbreak2/port/movies.cpp`)

1. Find the movie library's API the game's own code calls - the boundary -
   from the library's error strings (CRI's name every function), and the
   call sites. File #2: `mwPlyCreateSofdec`, its method table
   (Destroy/Stop/GetStat/GetTime/Pause), `mwPlyEntryAfs`, `StartSeamless`,
   `ReleaseSeamless`, `SetLpFlg`, `StartAfs(Lp)`, `GetCurFrm`/`RelCurFrm`.
2. Override each; leave the library's own init and idle hooks running.
3. Read the movie's file from the disc (`GuestDisc`) as the library would
   locate it (File #2: the ADXF partition table), decode, and hand the game
   each picture in the layout its upload code expects (File #2: RGBA in
   16 x 16 macroblocks, column by column) - the game draws it as it always
   did, so nothing else changes.
4. Time the pictures by `ClockNs` (what the SPU2 - and so the game's own
   sound for the movie - runs by), rounded to whole blanks, from the first
   picture the game asks for. Count pictures passed over.
5. A replacement: show it with `SetMoviePicture` (the game's frame gets a
   smaller copy), its sound through `MovieSound*` started with its first
   picture - taken by the same clock, so the pictures keep the step-4 timing
   (timing them by the sound's position instead passed pictures over: it
   moves in the SPU2's bursts).

## How it was checked (File #2, 2026-12-19)

- All 182 movies on the disc decoded with a standalone probe: 233,909
  pictures, one damaged slice concealed.
- Scripted runs: the pictures' checksums as recorded with the emulated IPU
  once the start lines up (Sofdec shows its first picture about 0.4 s after
  the movie starts, filling its buffers; the native player at once - so the
  runs were recorded again).
- Real time: 0 pictures passed over in the opening (1,254 pictures) and a
  title movie (360); the movie's ADX starts on the same frame as its first
  picture (33 ms before it is shown: the game first asks two blanks after
  starting the movie).
- Replacements: an H.264/AAC MP4 (720p), an MPEG-2/MP2 .mpg (1080p), an
  AV1/Opus WebM (1080p, 30 fps) and MKV (720p, 29.97) with a flash and a beep
  each second: in real time every picture shown (360 of 360, 299 of 299),
  picture and sound within 10-17 ms. Timed by the sound's position instead
  (it moves in the SPU2's bursts) pictures were passed over; a 30 fps movie
  on the game's 29.97 asks needs the oldest due picture shown, not the
  newest.

## Not yet

- H.264/HEVC MP4 off Windows: the system's decoders (macOS: AVFoundation;
  Linux: FFmpeg's libraries, whose layouts change with each release) - not
  yet; AV1 + Opus WebM plays everywhere.
- dav1d's assembly (NASM): several times faster, for 4K.
- File #1's movies (the same library; its addresses to map).
- A player's video with an interlaced or field-coded MPEG-2 stream is
  refused (the game's own plays instead).
