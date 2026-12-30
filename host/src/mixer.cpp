/* The port's own sound mixer (ps2host/mixer.h). */

#include "ps2host/mixer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "ps2host/music.h"
#include "ps2host/settings.h"
#include "sound_check.h"
#include "sound_tables.h"

namespace ps2host::mixer {

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using s32 = std::int32_t;

constexpr float kUnit = 1.0f / 32768.0f;
constexpr float kTop = 32767.0f / 32768.0f;
constexpr std::size_t kBlock = 256;             // frames mixed at a time
constexpr std::size_t kBlockSamples = 28, kBlockBytes = 16;     // PS-ADPCM's

float Limit(float v) { return std::min(kTop, std::max(-1.0f, v)); }

/* The four weights (oldest first) for each of 256 places between two samples. */
struct Curve {
    float w[256][4];
    Curve() {
        using sound_tables::kGauss;
        for (int f = 0; f < 256; ++f) {
            w[f][0] = kGauss[0x0FF - f] * kUnit;
            w[f][1] = kGauss[0x1FF - f] * kUnit;
            w[f][2] = kGauss[0x100 + f] * kUnit;
            w[f][3] = kGauss[f] * kUnit;
        }
    }
};
const Curve& TheCurve() {
    static const Curve curve;
    return curve;
}

/* A block's 28 samples; the decoder's last two carried in `older`, `old`. */
void DecodeBlock(const std::uint8_t* block, s32* older, s32* old, std::vector<float>& out) {
    static constexpr s32 kNear[5] = {0, 60, 115, 98, 122}, kFar[5] = {0, 0, -52, -55, -60};
    const u32 range = (block[0] & 15) > 12 ? 9 : block[0] & 15;
    const u32 filter = std::min<u32>((block[0] >> 4) & 7, 4);
    for (std::size_t i = 0; i < kBlockSamples; ++i) {
        const u32 nibble = (block[2 + i / 2] >> ((i & 1) * 4)) & 15;
        s32 s = (s32(nibble ^ 8) - 8) * 4096 >> range;
        s += (*old * kNear[filter] + *older * kFar[filter] + 32) >> 6;
        s = std::clamp(s, -32768, 32767);
        *older = *old;
        *old = s;
        out.push_back(float(s) * kUnit);
    }
}

}  // namespace

// ---------------------------------------------------------------- samples

SamplePtr DecodeAdpcm(const std::uint8_t* data, std::size_t size) {
    auto sample = std::make_shared<Sample>();
    std::vector<float>& pcm = sample->pcm;
    pcm.assign(Sample::kBefore, 0.0f);
    // A block's flags: 1 the end, 2 (with it) back to the loop's start, 4 the loop's start.
    const std::size_t blocks = size / kBlockBytes;
    std::size_t start = 0, end = blocks;
    s32 older = 0, old = 0, start_older = 0, start_old = 0;
    bool marked = false;
    for (std::size_t b = 0; b < blocks; ++b) {
        const std::uint8_t* block = data + b * kBlockBytes;
        if (block[1] & 4) {
            start = b;
            start_older = older;
            start_old = old;
        }
        DecodeBlock(block, &older, &old, pcm);
        if (block[1] & 1) {
            sample->looped = (block[1] & 2) != 0;
            end = b + 1;
            marked = true;
            break;
        }
    }
    sample->ended_early = !marked;
    sample->first_end = end * kBlockSamples;
    sample->loop = start * kBlockSamples;
    if (sample->looped) {
        // Round again until a pass begins as the one before it did.
        constexpr int kMostPasses = 8;
        for (int pass = 0; pass < kMostPasses && (older != start_older || old != start_old); ++pass) {
            sample->loop = pcm.size() - Sample::kBefore;
            start_older = older;
            start_old = old;
            for (std::size_t b = start; b < end; ++b) DecodeBlock(data + b * kBlockBytes, &older, &old, pcm);
        }
    }
    sample->length = pcm.size() - Sample::kBefore;
    for (std::size_t i = 0; i < Sample::kAfter; ++i)
        pcm.push_back(sample->looped ? pcm[Sample::kBefore + sample->loop + i] : 0.0f);
    pcm.shrink_to_fit();
    return sample;
}

// ---------------------------------------------------------------- the envelope

Envelope::Rate Envelope::MakeRate(u32 shift, u32 fine, bool down, bool exponential) {
    Rate r;
    r.step = down ? -8 + int(fine) : 7 - int(fine);
    if (shift < 11) r.step *= 1 << (11 - shift);
    r.progress = shift <= 11 ? kWhole : shift - 11 >= 16 ? 0 : kWhole >> (shift - 11);
    r.shift = shift;
    r.down = down;
    r.exponential = exponential;
    return r;
}

void Envelope::Start(u32 attack_decay, u32 sustain_release) {
    const u32 a = attack_decay, s = sustain_release;
    rates_[0] = MakeRate((a >> 10) & 31, (a >> 8) & 3, false, (a & 0x8000) != 0);
    rates_[1] = MakeRate((a >> 4) & 15, 0, true, true);
    rates_[2] = MakeRate((s >> 8) & 31, (s >> 6) & 3, (s & 0x4000) != 0, (s & 0x8000) != 0);
    rates_[3] = MakeRate(s & 31, 0, true, (s & 0x20) != 0);
    sustain_level_ = std::min(0x7FFF, int((a & 15) + 1) * 0x800);
    level_ = 0;
    progress_ = 0;
    phase_ = Phase::Attack;
}

void Envelope::Release() {
    if (phase_ != Phase::Off) phase_ = Phase::Release;
}

void Envelope::Cut() {
    rates_[3] = MakeRate(1, 0, true, true);
    Release();
}

void Envelope::Stop() {
    phase_ = Phase::Off;
    level_ = 0;
}

/* How far a sample goes towards the next step: slower, exponentially going up, near the top. */
u32 Envelope::Progress(const Rate& r) const {
    if (!r.exponential || r.down || level_ < 0x6000 || r.shift < 10) return r.progress;
    return r.shift == 10 ? r.progress >> 1 : r.progress >> 2;
}

u32 Envelope::Hold() const {
    if (phase_ == Phase::Off) return ~0u;
    if (AtSustain()) return 1;
    const u32 progress = Progress(Now());
    return progress ? (kWhole - progress_ + progress - 1) / progress : ~0u;
}

void Envelope::Step(u32 samples) {
    if (phase_ == Phase::Off || !samples) return;
    if (AtSustain()) {
        phase_ = Phase::Sustain;
        return;
    }
    const Rate& r = Now();
    const u32 progress = Progress(r);
    if (!progress) return;
    progress_ += progress * samples;
    if (progress_ < kWhole) return;
    progress_ = 0;
    int step = r.step;
    if (r.exponential) {
        if (r.down) step = int((std::int64_t(step) * level_) >> 15);
        else if (level_ >= 0x6000) step >>= r.shift < 10 ? 2 : r.shift == 10 ? 1 : 0;
    }
    level_ = std::clamp(level_ + step, 0, 0x7FFF);
    if (phase_ == Phase::Attack && level_ == 0x7FFF) phase_ = Phase::Decay;
    else if (phase_ == Phase::Decay && level_ <= sustain_level_) phase_ = Phase::Sustain;
    else if (phase_ == Phase::Release && level_ == 0) phase_ = Phase::Off;
}

// ---------------------------------------------------------------- the reverb

namespace {
using namespace sound_tables;
constexpr std::size_t kReverbMemory = 0x1804 * 8;       // the largest preset's (echo), samples
constexpr float kNothing = 1e-7f;                       // -140 dB

/* The half-band filter's taps to the sides of its middle, every other one of
   which is 0; its middle is one half. */
struct SideTaps {
    float w[10];
    SideTaps() {
        for (int i = 0; i < 10; ++i) w[i] = kReverbFir[2 * i + 1] * kUnit;
    }
};
float Sides(const float* ring, u32 middle) {
    static const SideTaps taps;
    float sum = 0;
    for (u32 i = 0; i < 10; ++i) sum += taps.w[i] * (ring[(middle - 2 * i - 1) & 63] + ring[(middle + 2 * i + 1) & 63]);
    return sum;
}
}  // namespace

Reverb::Reverb() : memory_(kReverbMemory) {}

void Reverb::Clear() {
    std::fill(memory_.begin(), memory_.end(), 0.0f);
    std::memset(down_, 0, sizeof down_);
    std::memset(up_, 0, sizeof up_);
    asleep_ = true;
}

bool Reverb::Set(int preset, int delay, int feedback, bool clear) {
    if (preset < 0 || preset > 9) return false;
    std::uint16_t data[32];
    for (int i = 0; i < 32; ++i) data[i] = std::uint16_t(kEffectParams[preset][i / 2] >> (i & 1 ? 16 : 0));
    if (preset == 7 || preset == 8) {                   // echo, delay: their own delay and feedback, as libsd places them
        const std::uint16_t d = std::uint16_t((delay + 1) << 5);
        data[kVWall] = std::uint16_t(((feedback << 7) + feedback) << 1);
        data[kMLSame] = std::uint16_t((d << 1) - data[kDApf1]);
        data[kMRSame] = std::uint16_t(d - data[kDApf2]);
        data[kDLSame] = std::uint16_t(data[kDRSame] + d);
        data[kMLComb1] = std::uint16_t(data[kMRComb1] + d);
        data[kMRApf1] = std::uint16_t(data[kMRApf2] + d);
        data[kMLApf1] = std::uint16_t(data[kMLApf2] + d);
    }
    size_ = std::size_t(kEffectSizes[preset]) * 8;
    turn_ = 2 * size_ - 1;
    base_ = kReverbMemory - size_;
    at_ = 0;
    const auto gain = [&](int i) { return std::int16_t(data[i]) * kUnit; };
    const auto place = [&](int i) { return std::size_t(data[i]) * 8 % turn_; };
    const auto back = [&](std::size_t p, std::size_t by) { return (p + turn_ - by % turn_) % turn_; };
    in_left_ = gain(kVLIn);
    in_right_ = gain(kVRIn);
    damp_ = gain(kVIir);
    wall_ = gain(kVWall);
    for (int i = 0; i < 4; ++i) echo_gain_[i] = gain(kVComb1 + i);
    pass_gain_[0] = gain(kVApf1);
    pass_gain_[1] = gain(kVApf2);
    for (int s = 0; s < 2; ++s) {
        Side& side = side_[s];
        side.same = place(kMLSame + s);
        side.same_from = place(kDLSame + s);
        side.cross = place(kMLDiff + s);
        side.cross_from = place(kDRDiff - s);           // from the other side
        side.echo[0] = place(kMLComb1 + s);
        side.echo[1] = place(kMLComb2 + s);
        side.echo[2] = place(kMLComb3 + s);
        side.echo[3] = place(kMLComb4 + s);
        side.pass[0] = place(kMLApf1 + s);
        side.pass[1] = place(kMLApf2 + s);
        side.pass_from[0] = back(side.pass[0], place(kDApf1));
        side.pass_from[1] = back(side.pass[1], place(kDApf2));
    }
    if (clear) std::fill(memory_.begin(), memory_.end(), 0.0f);
    quiet_ = 0;
    asleep_ = preset == 0;                              // off: nothing in it ever sounds
    return true;
}

void Reverb::Step(float in_left, float in_right) {
    float* const m = memory_.data() + base_;
    const std::size_t at = at_, turn = turn_;
    const auto cell = [=](std::size_t place) -> float& {
        const std::size_t i = at + place;
        return m[((i < turn ? i : i - turn) + 1) >> 1];
    };
    const auto before = [=](std::size_t place) { return cell(place >= 2 ? place - 2 : place + turn - 2); };
    float most = 0;
    const auto keep = [&](std::size_t place, float v) {
        v = Limit(v);
        most = std::max(most, std::fabs(v));
        cell(place) = v;
        return v;
    };
    const float in[2] = {in_left * in_left_, in_right * in_right_};
    // The reflections: a side's own, and the other side's; each through the
    // wall (its gain) and the damping (a one-pole low-pass). Read before written.
    float same[2], cross[2];
    for (int s = 0; s < 2; ++s) {
        const Side& side = side_[s];
        const float was = before(side.same), was_cross = before(side.cross);
        same[s] = (in[s] + cell(side.same_from) * wall_ - was) * damp_ + was;
        cross[s] = (in[s] + cell(side.cross_from) * wall_ - was_cross) * damp_ + was_cross;
    }
    for (int s = 0; s < 2; ++s) {
        keep(side_[s].same, same[s]);
        keep(side_[s].cross, cross[s]);
    }
    for (int s = 0; s < 2; ++s) {
        const Side& side = side_[s];
        float v = 0;
        for (int i = 0; i < 4; ++i) v += cell(side.echo[i]) * echo_gain_[i];
        for (int i = 0; i < 2; ++i) {                   // the all-pass filters
            const float g = pass_gain_[i], late = cell(side.pass_from[i]);
            v = keep(side.pass[i], v - late * g) * g + late;
        }
        out_[s] = Limit(v);
    }
    at_ = at + 2 < turn ? at + 2 : at + 2 - turn;
    // All of its memory gone over with nothing worth hearing: it sleeps until something comes in.
    if (most > kNothing || std::fabs(in[0]) > kNothing || std::fabs(in[1]) > kNothing) quiet_ = 0;
    else ++quiet_;
}

/* The other core's reverb's step number `step`, off: over a memory of 8
   samples, the last 8 of this one's, it writes a 0 and moves one sample on. */
void Reverb::Overrun(u64 step) {
    float* const m = memory_.data() + kReverbMemory - 8;
    const auto cell = [&](std::size_t place) -> float& { return m[((2 * step + place) % 15 + 1) >> 1]; };
    cell(8) = cell(6);
    cell(0) = 0.0f;
}

void Reverb::Process(const float* in, float* out, std::size_t count, u64 first, float left, float right, float* solo) {
    if (damp_ == 0 && echo_gain_[0] == 0) return;       // off
    if (asleep_) {
        float most = 0;
        for (std::size_t i = 0; i < 2 * count; ++i) most = std::max(most, std::fabs(in[i]));
        if (most <= kNothing) {
            // (Its place moves on: where it is over the last 8 samples matters - Overrun.)
            at_ = std::size_t((at_ + 2 * (((first + count) >> 1) - (first >> 1))) % turn_);
            return;
        }
        asleep_ = false;
        quiet_ = 0;
    }
    for (std::size_t n = 0; n < count; ++n) {
        // In at 48 kHz, filtered down to a step every other sample; its steps
        // filtered back up (a zero between each, twice the filter's gain).
        const u32 now = ++ring_, middle = now - 19;
        down_[0][now & 63] = Limit(in[2 * n]);
        down_[1][now & 63] = Limit(in[2 * n + 1]);
        float wet[2];
        if ((first + n) & 1) {
            if (beside_) Overrun(((first + n) >> 1) - (beside_from_ >> 1));
            Step(Limit(down_[0][middle & 63] * 0.5f + Sides(down_[0], middle)),
                 Limit(down_[1][middle & 63] * 0.5f + Sides(down_[1], middle)));
            for (int s = 0; s < 2; ++s) {
                up_[s][now & 63] = out_[s];
                wet[s] = Limit(2.0f * Sides(up_[s], middle));
            }
        } else {
            for (int s = 0; s < 2; ++s) {
                up_[s][now & 63] = 0.0f;
                wet[s] = up_[s][middle & 63];
            }
        }
        out[2 * n] += wet[0] * left;
        out[2 * n + 1] += wet[1] * right;
        if (solo) {
            solo[2 * n] = wet[0] * left;
            solo[2 * n + 1] = wet[1] * right;
        }
    }
    if (quiet_ > size_ + 64) {
        asleep_ = true;
        std::fill(memory_.begin(), memory_.end(), 0.0f);
        std::memset(down_, 0, sizeof down_);
        std::memset(up_, 0, sizeof up_);
    }
}

// ---------------------------------------------------------------- the mixer

Mixer::Mixer() {
    TheCurve();
    Reset();
}

void Mixer::Reset() {
    for (Bus& b : buses_) b = Bus();
    bus0_off_ = true;
    buses_[1].reverb.Beside(console_echo_, next_);
}

void Mixer::ConsoleEcho(bool on) {
    console_echo_ = on;
    buses_[1].reverb.Beside(on && bus0_off_, next_);
}

void Mixer::SetUpAs(const Mixer& other) {
    console_echo_ = other.console_echo_;
    bus0_off_ = other.bus0_off_;
    next_ = other.next_;
    for (int k = 0; k < kBuses; ++k) {
        Bus& b = buses_[k];
        for (Voice& v : b.voices) v = Voice();
        const Bus& from = other.buses_[k];
        b.left = from.left, b.right = from.right;
        b.reverb_left = from.reverb_left, b.reverb_right = from.reverb_right;
        b.reverb = from.reverb;
        b.reverb.Clear();
    }
}

void Mixer::Start(int bus, int voice, const Note& note) {
    Voice& v = buses_[bus].voices[voice];
    v = Voice();
    v.sample = note.sample;
    v.left = note.left;
    v.right = note.right;
    v.dry_left = note.dry_left;
    v.dry_right = note.dry_right;
    v.wet_left = note.wet_left;
    v.wet_right = note.wet_right;
    if (!v.sample || !v.sample->length) {
        v.ended = true;
        return;
    }
    v.envelope.Start(note.attack_decay, note.sustain_release);
    Rate(bus, voice, note.rate);
}

void Mixer::Gains(int bus, int voice, float left, float right) {
    buses_[bus].voices[voice].left = left;
    buses_[bus].voices[voice].right = right;
}

void Mixer::Rate(int bus, int voice, double rate) {
    buses_[bus].voices[voice].step = u64(std::clamp(rate, 0.0, 16.0) * 4294967296.0 + 0.5);
}

void Mixer::Release(int bus, int voice) { buses_[bus].voices[voice].envelope.Release(); }
void Mixer::Cut(int bus, int voice) { buses_[bus].voices[voice].envelope.Cut(); }

void Mixer::StopAll() {
    for (Bus& b : buses_)
        for (Voice& v : b.voices) {
            v.envelope.Stop();
            v.ended = true;
        }
}

void Mixer::Volume(int bus, float left, float right) {
    buses_[bus].left = left;
    buses_[bus].right = right;
}

bool Mixer::SetReverb(int bus, int preset, float left, float right, int delay, int feedback, bool clear) {
    Bus& b = buses_[bus];
    if (!b.reverb.Set(preset, delay, feedback, clear)) return false;
    b.reverb_left = left;
    b.reverb_right = right;
    if (bus == 0) {
        bus0_off_ = preset == 0;
        buses_[1].reverb.Beside(console_echo_ && bus0_off_, next_);
    }
    return true;
}

/* A voice's next `count` samples, shaped by its envelope, onto `out` (all of
   it written); false, and nothing written, if it is silent throughout. */
bool Mixer::Render(Voice& v, std::size_t count, float* out) {
    if (v.envelope.Off() || !v.step) return false;
    const Sample& s = *v.sample;
    const Curve& curve = TheCurve();
    const float* const pcm = s.pcm.data();              // (pcm[i + 3] is the sample i)
    // A loop's join is crossed three samples late, where what the
    // interpolation looks back on is the same on both sides.
    const u64 limit = u64(s.looped ? s.length + 3 : s.length) << 32;
    const u64 back = u64(s.length - s.loop) << 32;
    const bool heard = v.left != 0 || v.right != 0;
    bool any = false;
    std::size_t i = 0;
    while (i < count && !v.envelope.Off()) {
        // A run at one level, up to the sample's end or the loop's.
        std::size_t n = std::min<std::size_t>(v.envelope.Hold(), count - i);
        if (v.at + v.step * n >= limit) n = std::min<std::size_t>(n, std::size_t((limit - v.at + v.step - 1) / v.step));
        const int level = v.envelope.Level();
        if (level && heard) {
            if (!any) {
                std::fill(out, out + i, 0.0f);
                any = true;
            }
            const float gain = float(level) * kUnit;
            u64 at = v.at;
            for (std::size_t k = 0; k < n; ++k, at += v.step) {
                const float* p = pcm + (at >> 32);
                const float* w = curve.w[(at >> 24) & 255];
                out[i + k] = (p[0] * w[0] + p[1] * w[1] + p[2] * w[2] + p[3] * w[3]) * gain;
            }
        } else if (any) {
            std::fill(out + i, out + i + n, 0.0f);
        }
        i += n;
        v.at += v.step * n;
        v.envelope.Step(u32(n));
        if ((v.at >> 32) >= s.first_end) v.ended = true;
        if (v.at >= limit) {
            if (s.looped) v.at -= back;
            else v.envelope.Stop();
        }
    }
    if (any) std::fill(out + i, out + count, 0.0f);
    return any;
}

void Mixer::MixBlock(u64 first, std::size_t count, float* out, std::size_t total, std::size_t offset) {
    float voice[kBlock], dry[2 * kBlock], wet[2 * kBlock], sent[2 * kBlock];
    for (int k = 0; k < kBuses; ++k) {
        Bus& b = buses_[k];
        std::fill(dry, dry + 2 * count, 0.0f);
        std::fill(wet, wet + 2 * count, 0.0f);
        for (int i = 0; i < kVoices; ++i) {
            Voice& v = b.voices[i];
            if (!Render(v, count, voice)) continue;
            const auto add = [&](float* to, float left, float right) {
                for (std::size_t n = 0; n < count; ++n) {
                    to[2 * n] += voice[n] * left;
                    to[2 * n + 1] += voice[n] * right;
                }
            };
            if (v.dry_left || v.dry_right) add(dry, v.dry_left ? v.left : 0.0f, v.dry_right ? v.right : 0.0f);
            if (v.wet_left || v.wet_right) add(wet, v.wet_left ? v.left : 0.0f, v.wet_right ? v.right : 0.0f);
            if (solo_) add(&solo_->voices[2 * (std::size_t(k * kVoices + i) * total + offset)], v.left, v.right);
        }
        for (std::size_t n = 0; n < 2 * count; ++n) {
            dry[n] = Limit(dry[n]);
            wet[n] = Limit(wet[n]);
        }
        if (k > 0)                                      // the bus before's mix, dry and into the reverb
            for (std::size_t n = 0; n < 2 * count; ++n) {
                dry[n] += sent[n];
                wet[n] += sent[n];
            }
        b.reverb.Process(wet, dry, count, first, b.reverb_left, b.reverb_right,
                         solo_ ? &solo_->reverbs[2 * (std::size_t(k) * total + offset)] : nullptr);
        for (std::size_t n = 0; n < count; ++n) {
            sent[2 * n] = Limit(dry[2 * n]) * b.left;
            sent[2 * n + 1] = Limit(dry[2 * n + 1]) * b.right;
        }
    }
    std::copy(sent, sent + 2 * count, out);
}

/* The host's inputs over the game's effects: the streams added, each sum
   limited (as the console's stream input was added to its voices); a movie's
   sound in the place of all of it; the player's music on top. */
void Mixer::AddInputs(const MixTaken& taken, std::size_t count, float* out) {
    for (const MixTaken::Input& in : taken.inputs) {
        const std::size_t n = std::min(count, in.frames.size() / 2);
        const float left = in.left * kUnit, right = in.right * kUnit;
        for (std::size_t k = 0; k < n; ++k) {
            out[2 * k] = Limit(out[2 * k] + in.frames[2 * k] * left);
            out[2 * k + 1] = Limit(out[2 * k + 1] + in.frames[2 * k + 1] * right);
        }
    }
    if (taken.movie) {
        const std::size_t n = std::min(2 * count, taken.movie_frames.size());
        for (std::size_t k = 0; k < n; ++k) out[k] = taken.movie_frames[k] * kUnit;
        std::fill(out + n, out + 2 * count, 0.0f);
    }
    const std::size_t n = std::min(2 * count, taken.music.size());
    for (std::size_t k = 0; k < n; ++k) out[k] = Limit(out[k] + taken.music[k] * kUnit);
}

void Mixer::Mix(u64 first, std::size_t count, const MixTaken* inputs, float* out) {
    if (solo_) {
        solo_->voices.assign(std::size_t(kBuses * kVoices) * 2 * count, 0.0f);
        solo_->reverbs.assign(std::size_t(kBuses) * 2 * count, 0.0f);
    }
    for (std::size_t done = 0; done < count; done += kBlock)
        MixBlock(first + done, std::min(kBlock, count - done), out + 2 * done, count, done);
    next_ = first + count;
    if (solo_) solo_->effects.assign(out, out + 2 * count);
    if (inputs) AddInputs(*inputs, count, out);
}

// ---------------------------------------------------------------- which plays

namespace {
std::function<Path()> g_choose;
}

void ChooseWith(std::function<Path()> choose) { g_choose = std::move(choose); }
void SettingsLoaded() {
    if (g_choose) UsePath(g_choose());
}

#if PS2HOST_NATIVE_ONLY
Path AskedPath() {
    const char* asked = std::getenv("PS2HOST_SOUND_NATIVE");
    const std::string value = asked ? asked : Setting("native_sound", "1");
    if (value != "1" && value != "on")
        std::fprintf(stderr, "[sound] %s=%s: this build does not have the sound chip's model; the port's own mixer plays\n",
                     asked ? "PS2HOST_SOUND_NATIVE" : "native_sound", value.c_str());
    return Path::Native;
}
void UsePath(Path) {}
#else
namespace {
Path g_path = Path::Spu2;
}

Path AskedPath() {
    const char* asked = std::getenv("PS2HOST_SOUND_NATIVE");
    if (asked && std::strncmp(asked, "check", 5) == 0) return Path::Check;
    const std::string value = asked ? asked : Setting("native_sound", "0");
    return value == "1" || value == "on" ? Path::Native : Path::Spu2;
}

void UsePath(Path path) {
    g_path = path;
    if (path != Path::Check) return;
    Main().ConsoleEcho(true);                           // (measured against the SPU2's, fault and all)
    const char* asked = std::getenv("PS2HOST_SOUND_NATIVE");
    sound_check::Open(asked && std::strncmp(asked, "check=", 6) == 0 ? asked + 6 : "sound_check");
}
bool Native() { return g_path != Path::Spu2; }
bool Spu2() { return g_path != Path::Native; }
#endif

namespace {
struct Part {
    Mixer* mixer = nullptr;             // (kept: the sound worker runs to the program's end)
    bool on = false, ends = false;
    float level = 1, to = 1, step = 0;  // (step: a sample)
};
struct Parts {
    Part part[kParts];
    int now = 0;
    bool several = false;               // another than part 0, or that one not at full
    Parts() { part[0].on = true; }
    void Note() {
        several = !part[0].on || part[0].level != 1 || part[0].to != 1;
        for (int i = 1; i < kParts; ++i) several = several || part[i].on;
    }
};
Parts& P() {
    static Parts* const parts = new Parts;
    return *parts;
}
Mixer& Of(int part) {
    Part& p = P().part[part];
    if (!p.mixer) p.mixer = new Mixer;
    return *p.mixer;
}
/* Several rooms' sounds together go over full scale where one's seldom does. Turned down for the moment instead of cut off:
   down within 2 ms before a peak (as far as these frames reach back), up again in about 0.3 s. */
void TurnDown(float* out, std::size_t count) {
    constexpr float kMost = 0.97f, kDown = 1.0f / 96, kUp = 1.0f / 14400;
    static float now = 1;
    static std::vector<float>* const gains = new std::vector<float>;
    std::vector<float>& gain = *gains;
    gain.resize(count);
    float later = 1;
    for (std::size_t n = count; n-- > 0;) {
        const float peak = std::max(std::fabs(out[2 * n]), std::fabs(out[2 * n + 1]));
        later = std::min(later + kDown, peak > kMost ? kMost / peak : 1.0f);
        gain[n] = later;
    }
    for (std::size_t n = 0; n < count; ++n) {
        now = std::min({now + kUp, gain[n], 1.0f});
        out[2 * n] *= now, out[2 * n + 1] *= now;
    }
}
bool IsPart(int part) { return part >= 0 && part < kParts; }
}  // namespace

Mixer& Main() { return Of(P().now); }
void UsePart(int part) { if (IsPart(part)) P().now = part; }
int PartInUse() { return P().now; }
void PartBegins(int part, float level) {
    if (!IsPart(part)) return;
    Part& p = P().part[part];
    p.on = true, p.ends = false;
    p.level = p.to = level, p.step = 0;
    P().Note();
}
void PartLevel(int part, float level, float seconds) {
    if (!IsPart(part) || P().part[part].ends) return;
    Part& p = P().part[part];
    if (p.to == level && (p.step != 0 || p.level == level)) return;
    p.to = level;
    p.step = (level - p.level) / std::max(1.0f, seconds * float(kRate));
    if (p.step == 0) p.level = level;
    P().Note();
}
bool PartStands(int part) {
    if (!IsPart(part)) return true;
    const Part& p = P().part[part];
    return !p.on || (p.level == 0 && p.to == 0);
}
void PartEnds(int part, float seconds) {
    if (!IsPart(part) || !P().part[part].on) return;
    PartLevel(part, 0, seconds);
    Part& p = P().part[part];
    p.ends = true;
    if (p.level == 0) p = Part{p.mixer};
    P().Note();
}
void SwapParts(int a, int b) {
    if (!IsPart(a) || !IsPart(b)) return;
    std::swap(P().part[a], P().part[b]);
    P().Note();
}
void MixParts(u64 first, std::size_t count, const MixTaken* inputs, float* out) {
    Parts& all = P();
    if (!all.several) return Of(0).Mix(first, count, inputs, out);
    static std::vector<float>* const one = new std::vector<float>;
    std::fill(out, out + 2 * count, 0.0f);
    for (int i = 0; i < kParts; ++i) {
        Part& p = all.part[i];
        if (!p.on || (p.level == 0 && p.to == 0)) continue;
        one->assign(2 * count, 0.0f);
        Of(i).Mix(first, count, nullptr, one->data());
        for (std::size_t n = 0; n < count; ++n) {
            if (p.level != p.to) {
                p.level += p.step;
                if (p.step > 0 ? p.level >= p.to : p.level <= p.to) p.level = p.to, p.step = 0;
            }
            out[2 * n] += (*one)[2 * n] * p.level;
            out[2 * n + 1] += (*one)[2 * n + 1] * p.level;
        }
        if (p.ends && p.level == 0) p = Part{p.mixer};
    }
    if (inputs) {
        one->assign(2 * count, 0.0f);
        Mixer::AddInputs(*inputs, count, one->data());
        for (std::size_t n = 0; n < 2 * count; ++n) out[n] += (*one)[n];
    }
    TurnDown(out, count);
    all.Note();
}

u32 SampleClock::Due(u64 now_us, u64* first) {
    // From the clock's first moment past 0, in whole samples; after a stall
    // of over a second, the last second's.
    if (!start_us_) start_us_ = now_us;
    if (!start_us_) return 0;
    const u64 due = (now_us - std::min(now_us, start_us_)) * kRate / 1000000;
    if (due <= count_) return 0;
    if (due - count_ > u64(kRate)) count_ = due - u64(kRate);
    const u32 count = u32(due - count_);
    *first = count_;
    count_ += count;
    return count;
}

}  // namespace ps2host::mixer
