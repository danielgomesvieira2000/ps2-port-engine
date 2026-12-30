/*
 * The port's own sound mixer: what a game's native sound driver (Resident
 * Evil Outbreak's: ps2host/hsyn.h, its port's sound_driver.cpp) plays its
 * voices on, in place of the SPU2's model (spu2.cpp). Floating point, at the
 * output's 48 kHz; no sound memory, no registers: a voice is given a sample
 * (decoded once from the bank's ADPCM, kept while the bank is), a rate, its
 * two sides' gains, an envelope and where it is sent; the streams (ADX), a
 * movie's sound and the player's music are inputs of the same mix.
 *
 * It is to sound as the console did, not better: the same interpolation (the
 * console's 4-point Gaussian curve, a gentle low-pass), the envelope's steps
 * those the bank's numbers mean, the reverb the same network at the same
 * 24 kHz, the sums limited where the console's were. What a driver reads back
 * - a voice's level, whether its sample has ended - is exactly what the SPU2
 * would say, so a driver runs the same on either (sound_check.h compares them
 * as they play).
 *
 * The two buses are the console's two cores, as such a driver sets them up:
 * bus 0's mix goes into bus 1's, dry and into its reverb; bus 1's is heard.
 *
 * Used from one thread (the sound worker's: ps2host/libsd.h).
 */
#pragma once

#include <functional>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ps2host {
struct MixTaken;
}

namespace ps2host::mixer {

constexpr int kRate = 48000, kBuses = 2, kVoices = 24;      // (voices a bus)

/* A sample decoded, ready to play. A looped one's passes are laid out one
   after another until two are the same (the ADPCM's decoder goes on through
   the loop with what it had, so the first times round can differ a little):
   the last is played again and again. */
struct Sample {
    static constexpr std::size_t kBefore = 3, kAfter = 4;
    // kBefore silent samples, `length` samples, and - looped - kAfter more of
    // the loop's start, so that an interpolation across the join reads on.
    std::vector<float> pcm;
    std::size_t length = 0;
    std::size_t loop = 0;               // where a looped one goes back to
    std::size_t first_end = 0;          // the end of its first pass
    bool looped = false;
    bool ended_early = false;           // (the data ran out before an end was marked)
};
using SamplePtr = std::shared_ptr<const Sample>;

/* PS-ADPCM (16-byte blocks of 28 samples, the banks' format) from `data`, to its end mark. */
SamplePtr DecodeAdpcm(const std::uint8_t* data, std::size_t size);

/* A voice's loudness over time, by a bank's two envelope numbers: up (attack),
   down to a level (decay), then as the second says until let go (sustain),
   and away (release). The level goes in steps of 1/32768, one every so many
   samples; an exponential phase's steps are in proportion to it (going up,
   four times slower above three quarters). */
class Envelope {
public:
    void Start(std::uint32_t attack_decay, std::uint32_t sustain_release);
    void Release();
    /* Let go fast: gone in under a hundredth of a second. */
    void Cut();
    void Stop();
    bool Off() const { return phase_ == Phase::Off; }
    int Level() const { return level_; }            // 0-32767
    /* How many samples, this one included, sound at Level() before Step changes it. */
    std::uint32_t Hold() const;
    /* `samples` gone by, at most Hold(). */
    void Step(std::uint32_t samples);

private:
    enum class Phase : std::uint8_t { Off, Attack, Decay, Sustain, Release };
    struct Rate {
        int step = 0;                   // the level's change (exponential: in 1/32768 of the level going down)
        std::uint32_t progress = 0;     // of kWhole, a sample; 0 holds it
        std::uint32_t shift = 0;
        bool down = false, exponential = false;
    };
    static constexpr std::uint32_t kWhole = 0x8000;
    static Rate MakeRate(std::uint32_t shift, std::uint32_t fine, bool down, bool exponential);
    const Rate& Now() const { return rates_[int(phase_) - 1]; }
    std::uint32_t Progress(const Rate& rate) const;
    bool AtSustain() const { return phase_ == Phase::Decay && level_ <= sustain_level_; }
    Rate rates_[4];
    int sustain_level_ = 0, level_ = 0;
    std::uint32_t progress_ = 0;        // towards the next step
    Phase phase_ = Phase::Off;
};

/* The reverb: at 24 kHz, two reflections a side with a wall that takes the
   high notes, four echoes, two all-pass filters - the console's presets
   (off, room, studio A, B, C, hall, space, echo, delay, pipe: 0-9). */
class Reverb {
public:
    Reverb();
    /* `clear`: its memory emptied; else what is in it sounds on. False for no such preset. */
    bool Set(int preset, int delay, int feedback, bool clear);
    /* From sample number `from`, the console's other reverb runs beside this
       one: the driver gave both cores' the same end of sound memory, and core
       0's, off but running, writes zeros over the last 8 samples of core 1's -
       some of the echo lost, a faint tick, once a turn of the memory. A fault
       of the console's, not in the game's sound here: only for measuring this
       reverb against the SPU2's (Mixer::ConsoleEcho). */
    void Beside(bool on, std::uint64_t from) { beside_ = on; beside_from_ = from; }
    /* `count` frames of its input, stereo, from sample number `first`; adds its output at the gains. */
    /* What is in it gone. */
    void Clear();
    void Process(const float* in, float* out, std::size_t count, std::uint64_t first, float left, float right,
                 float* solo = nullptr);

private:
    void Step(float in_left, float in_right);
    void Overrun(std::uint64_t step);
    std::vector<float> memory_;
    // Its memory: `size_` samples from base_. Places in it are counted in half
    // samples, and a turn is half a sample short of the whole (`turn_`), as the
    // console counted: so where the turns meet moves as it did there.
    std::size_t base_ = 0, size_ = 8, turn_ = 15, at_ = 0;
    bool beside_ = false;
    std::uint64_t beside_from_ = 0;
    // Gains, and places in the memory (past at_).
    float in_left_ = 0, in_right_ = 0, damp_ = 0, wall_ = 0, echo_gain_[4] = {}, pass_gain_[2] = {};
    struct Side {
        std::size_t same = 0, same_from = 0, cross = 0, cross_from = 0, echo[4] = {}, pass[2] = {}, pass_from[2] = {};
    } side_[2];
    float out_[2] = {};
    float down_[2][64] = {}, up_[2][64] = {};           // the last samples in at 48 kHz, and out (a zero between each)
    std::uint32_t ring_ = 0;
    std::size_t quiet_ = 0;                             // steps since anything was in it
    bool asleep_ = true;
};

/* A note's voice, as it starts. */
struct Note {
    SamplePtr sample;
    double rate = 1.0;                          // samples of it a sample out
    float left = 0, right = 0;
    std::uint32_t attack_decay = 0, sustain_release = 0;    // the bank's envelope numbers
    bool dry_left = true, dry_right = true, wet_left = false, wet_right = false;
};

class Mixer {
public:
    Mixer();
    /* Every voice silent, the buses at full, the reverbs off. */
    void Reset();
    /* Set up as `other` is - its buses' volumes, its reverbs, empty - with nothing sounding. */
    void SetUpAs(const Mixer& other);

    void Start(int bus, int voice, const Note& note);
    void Gains(int bus, int voice, float left, float right);
    void Rate(int bus, int voice, double rate);
    void Release(int bus, int voice);           // let go: its envelope's release
    void Cut(int bus, int voice);               // gone at once (a few samples' fade)
    void StopAll();
    /* The voice's envelope now, 0-32767 (0: silent); its sample's end reached
       (a loop's once) since it started. */
    int Level(int bus, int voice) const { return buses_[bus].voices[voice].envelope.Level(); }
    bool Ended(int bus, int voice) const { return buses_[bus].voices[voice].ended; }

    void Volume(int bus, float left, float right);
    /* The bus's reverb: a preset, how loud it is heard, echo's and delay's own two numbers. */
    bool SetReverb(int bus, int preset, float left, float right, int delay, int feedback, bool clear);

    /* A test's: the console's fault in the echo too (Reverb::Beside), to
       compare with the SPU2's model. Off unless asked for; Reset keeps it. */
    void ConsoleEcho(bool on);

    /* The next `count` frames (stereo, 1.0 full) onto out[0..2*count), from
       sample number `first` of the sound's clock; with the host's inputs
       taken for them (MusicTake(count, true)), if any. */
    void Mix(std::uint64_t first, std::size_t count, const MixTaken* inputs, float* out);

    /* A test's: each voice alone and each reverb alone, as sent to its bus
       (stereo; `voices` 48 * 2 * count, bus by bus; `reverbs` 2 * 2 * count),
       and the mix without the host's inputs. */
    struct Solo {
        std::vector<float> voices, reverbs, effects;
    };
    void SetSolo(Solo* solo) { solo_ = solo; }

    /* Mix's last step alone: the host's inputs onto the game's effects. */
    static void AddInputs(const MixTaken& inputs, std::size_t count, float* out);

private:
    struct Voice {
        SamplePtr sample;
        std::uint64_t at = 0, step = 0;         // 32.32: samples into it, and a sample out's step
        float left = 0, right = 0;
        Envelope envelope;
        bool dry_left = true, dry_right = true, wet_left = false, wet_right = false;
        bool ended = false;
    };
    struct Bus {
        Voice voices[kVoices];
        float left = 1, right = 1;
        float reverb_left = 0, reverb_right = 0;
        Reverb reverb;
    };
    bool Render(Voice& v, std::size_t count, float* out);
    void MixBlock(std::uint64_t first, std::size_t count, float* out, std::size_t total, std::size_t offset);
    Bus buses_[kBuses];
    std::uint64_t next_ = 0;            // the sample number after the last mixed
    Solo* solo_ = nullptr;
    bool console_echo_ = false;
    bool bus0_off_ = true;              // bus 0's reverb off: where the console's fault came from
};

/* Which makes the game's sound, for native drivers: the SPU2's model (the
   default), this mixer, or both side by side (a test's: the mixer heard, the
   SPU2 its reference - sound_check.h). Asked once, as the driver starts:
   PS2HOST_SOUND_NATIVE=1 (or `check=<files' prefix>`), else the setting native_sound=1. */
enum class Path { Spu2, Native, Check };
Path AskedPath();
void UsePath(Path path);
/* A sound driver's own choice, made once the settings are loaded: it is
   registered before they are (the host calls SettingsLoaded). */
void ChooseWith(std::function<Path()> choose);
void SettingsLoaded();
#if PS2HOST_NATIVE_ONLY
/* (a native-only build has no model: Native, whatever is asked - and said in the log) */
constexpr bool Native() { return true; }
constexpr bool Spu2() { return false; }
#else
bool Native();                  // the mixer plays (Native, Check)
bool Spu2();                    // the SPU2's model is driven (Spu2, Check)
#endif
/* The mixer that is heard: the part's in use. */
Mixer& Main();

/* PARTS: a game that runs as several at once in one program (two rooms of it,
   each with sounds of its own) has a mixer and a synthesizer (hsyn.h) for
   each. One part, 0, is what a game has as long as nobody asks for more, and
   the mix is then that mixer's own. All of this is for the sound worker's
   thread (libsd::Post). */
constexpr int kParts = 4;
/* Whose Main() is, and hsyn's state, from now on. */
void UsePart(int part);
int PartInUse();
/* Mixed from now on, at `level` from the first sample. */
void PartBegins(int part, float level);
/* Its level (1 full) reached over `seconds`. At 0 the part stands still:
   nothing of it is mixed, and all goes on from there at the next level; its
   driver does not step it either (PartStands). */
void PartLevel(int part, float level, float seconds);
bool PartStands(int part);
/* Faded away over `seconds`, and then no part any more. */
void PartEnds(int part, float seconds);
/* The two change places: mixer, level and all. */
void SwapParts(int a, int b);
/* The next `count` frames of every part, and the host's inputs. */
void MixParts(std::uint64_t first, std::size_t count, const MixTaken* inputs, float* out);

/* The samples due by the emulated clock, counted (what Spu2::Due counts). */
class SampleClock {
public:
    /* Those due by `now_us` and not yet counted; the first's number. */
    std::uint32_t Due(std::uint64_t now_us, std::uint64_t* first);
    std::uint64_t PlayedUs() const { return start_us_ + count_ * 1000000 / kRate; }

private:
    std::uint64_t start_us_ = 0, count_ = 0;
};

}  // namespace ps2host::mixer
