/*
 * Music of the host's own: an MP3 played over the console's sound.
 *
 * Mixed into the SPU2's output as it comes (AudioFrames), so it keeps the
 * emulated clock: it pauses when the game does not run, and a recording
 * (--audio-wav) has it too. One song at a time; a game's port decides when
 * (Burnout 3's custom EA Trax songs: games/burnout3/port/custom_songs.cpp).
 */

#ifndef PS2HOST_MUSIC_H
#define PS2HOST_MUSIC_H

#include <cstddef>
#include <string>
#include <vector>

namespace ps2host {

/* Plays the MP3 at `path` from `from_seconds` in (its start by default), in
   place of any playing; false (and nothing playing) if it cannot be read or
   holds no MP3 frames. Paused from the start with `paused`. */
bool MusicPlay(const std::string& path, double from_seconds = 0, bool paused = false);
void MusicStop();
/* Held where it is (and silent) while paused. */
void MusicPause(bool paused);
/* 0 to 1, reached over a few milliseconds (no click). */
void MusicSetVolume(float volume);
/* A song started and not stopped: playing, paused, or played to its end. */
bool MusicLoaded();
/* Played to its end since MusicPlay. */
bool MusicEnded();
/* The seconds played, and the song's length (0 until it is known: the file's
   frames counted as it is opened). */
double MusicPosition();
double MusicLength();

/* A movie's own sound (a port's replacement movie with a sound track): the
   game's sound muted while it plays, and in its place these frames (stereo,
   48 kHz), pushed as they are decoded - a few tenths of a second ahead is
   plenty. Taken by the same clock as the rest (the SPU2's output, or the
   blanks with no sound going out) as the movie's pictures are (ClockNs):
   started together, they cannot drift apart. MovieSoundPosition - the
   seconds of it played - says how far it is. Running dry plays silence and
   holds the position. */
void MovieSoundStart();
void MovieSoundPush(const short* frames, std::size_t count);
std::size_t MovieSoundQueued();
double MovieSoundPosition();
void MovieSoundStop();

/* Streams of the host's own: a port's native answer to a game's streamed
   sound (File #2's CRI ADXT players: music, voices, ambience), mixed into the
   SPU2's output with the rest of the game's sound - where the SPU2's
   sound-data input would have put them. Each is stereo 48 kHz frames pushed
   by the game's thread (a few tenths of a second ahead), taken by the same
   clock as MovieSound's; a gain per side (linear); paused, it holds where it
   is; running dry, it is silent. `HostStreamPlayed` - its frames taken so far
   - says how far it is. */
constexpr int kHostStreams = 24;
void HostStreamPush(int id, const short* frames, std::size_t count);
std::size_t HostStreamQueued(int id);
void HostStreamGain(int id, float left, float right);
void HostStreamPause(int id, bool paused);
/* Its queued frames dropped (a stop, a new start); its count of played from 0. */
void HostStreamClear(int id);
unsigned long long HostStreamPlayed(int id);

/* The SPU2's frames (stereo, 48 kHz) with the music mixed in: audio.cpp's,
   before they go out. */
void MusicMix(short* frames, unsigned count);
/* MusicMix in two: what `count` frames take from the host's streams, the
   movie's sound and the music - taken now, their clocks moved on - and that
   added to the game's frames later, the same sums (a sound worker mixes the
   game's sound off the thread that runs it: iop_libs.cpp). */
struct MixTaken {
    bool loading = false;                       // a port's loading screen: the game's sound unheard
    bool mixing = false;                        // anything of the host's to add
    std::vector<std::vector<int>> streams;      // each stream's additions, frame by frame (L, R)
    struct Input {                              // ...or, taken for the port's own mixer (mixer.h), as they are:
        std::vector<short> frames;              //    its frames, and its gain a side
        float left = 1.0f, right = 1.0f;
    };
    std::vector<Input> inputs;
    bool movie = false;                         // a movie's sound in the game's place
    std::vector<short> movie_frames;            // ...its frames (the rest silence)
    std::vector<int> music;                     // the music's additions, while it lasts
};
MixTaken MusicTake(unsigned count, bool for_mixer = false);     // (for_mixer: `inputs`, not `streams`)
void MusicApply(const MixTaken& taken, short* frames, unsigned count);
bool MusicMixing();
/* A vertical blank (devices.cpp's FrameDone): with no sound going out (no
   device, no --audio-wav), nothing mixes, so the song goes on by the
   emulated clock instead - silent, and ending when it would have. */
void MusicBlank();

}  // namespace ps2host

#endif  // PS2HOST_MUSIC_H
