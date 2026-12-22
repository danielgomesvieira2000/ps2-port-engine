/* The port's own mixer against the SPU2's model (sound_check.h). */

#include "sound_check.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <ctime>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

#include "ps2host/mixer.h"
#include "ps2host/music.h"
#include "spu2.h"

namespace ps2host::sound_check {

namespace {

constexpr float kHeard = 8.0f / 32768.0f;       // -72 dBFS

struct Note {
    bool on = false;
    int bank = 0;
    std::uint32_t sample = 0, pitch = 0, left = 0, right = 0;
    std::uint64_t start = 0;
    double reference = 0, native = 0, error = 0;            // energies
    double steady[2] = {}, moving = 0;                      // the difference's part below some 20 Hz, and the rest's energy
    float most = 0, peak = 0;
    long long heard_reference = -1, heard_native = -1;      // samples after the start
    std::uint64_t frames = 0;
};

struct Check {
    std::FILE *wav = nullptr, *notes = nullptr, *effects = nullptr, *reverb = nullptr;
    std::uint64_t wav_frames = 0, now = 0, readbacks = 0, different = 0;
    Note voices[2][24];
    iop::Spu2::Solo reference;
    mixer::Mixer::Solo native;
    std::vector<short> mixed;
    std::vector<float> effects_alone;

    void Header() {
        const std::uint32_t bytes = std::uint32_t(wav_frames * 4);
        std::uint8_t h[44] = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ', 16, 0, 0, 0, 1, 0, 2, 0,
                              0x80, 0xBB, 0, 0, 0, 0xEE, 2, 0, 4, 0, 16, 0, 'd', 'a', 't', 'a', 0, 0, 0, 0};
        for (int i = 0; i < 4; ++i) {
            h[4 + i] = std::uint8_t((bytes + 36) >> (8 * i));
            h[40 + i] = std::uint8_t(bytes >> (8 * i));
        }
        std::fseek(wav, 0, SEEK_SET);
        std::fwrite(h, 1, sizeof h, wav);
    }
    void End(int core, int voice) {
        Note& n = voices[core][voice];
        if (n.on && notes)
            std::fprintf(notes, "%llu,%d,%d,%d,%u,%u,%u,%u,%llu,%.9g,%.9g,%.9g,%.9g,%.6g,%.6g,%lld,%lld\n",
                         (unsigned long long)n.start, core, voice, n.bank, unsigned(n.sample), unsigned(n.pitch), unsigned(n.left),
                         unsigned(n.right), (unsigned long long)n.frames, n.reference, n.native, n.error, n.moving, double(n.most),
                         double(n.peak), n.heard_reference, n.heard_native);
        n = Note();
    }
    void Close() {
        if (!wav) return;
        for (int core = 0; core < 2; ++core)
            for (int v = 0; v < 24; ++v) End(core, v);
        Header();
        std::fclose(wav);
        std::fclose(notes);
        std::fclose(effects);
        std::fclose(reverb);
        wav = nullptr;
        std::fprintf(stderr, "[sound] check: %llu frames; %llu values read back by the driver, %llu not the same\n",
                     (unsigned long long)wav_frames, (unsigned long long)readbacks, (unsigned long long)different);
    }
};

Check& C() {
    static Check* const c = new Check;
    return *c;
}

void Four(std::FILE* file, const float* a, const float* b, std::uint32_t count) {
    static thread_local std::vector<float> out;
    out.resize(4 * std::size_t(count));
    for (std::size_t n = 0; n < count; ++n) {
        out[4 * n] = a[2 * n];
        out[4 * n + 1] = a[2 * n + 1];
        out[4 * n + 2] = b[2 * n];
        out[4 * n + 3] = b[2 * n + 1];
    }
    std::fwrite(out.data(), 16, count, file);
}

}  // namespace

void Open(const std::string& prefix) {
    Check& c = C();
    c.wav = std::fopen((prefix + ".ref.wav").c_str(), "wb");
    c.notes = std::fopen((prefix + ".notes.csv").c_str(), "w");
    c.effects = std::fopen((prefix + ".effects.f32").c_str(), "wb");
    c.reverb = std::fopen((prefix + ".reverb.f32").c_str(), "wb");
    if (!c.wav || !c.notes || !c.effects || !c.reverb) {
        std::fprintf(stderr, "[sound] check: %s.* not written\n", prefix.c_str());
        std::exit(1);
    }
    c.Header();
    std::fprintf(c.notes, "start,core,voice,bank,sample,pitch,left,right,frames,reference,native,error,moving,most,peak,heard_reference,heard_native\n");
    mixer::Main().SetSolo(&c.native);
}

void Started(int core, int voice, int bank, std::uint32_t sample, std::uint32_t pitch, std::uint32_t left, std::uint32_t right) {
    Check& c = C();
    if (!c.wav) return;
    c.End(core, voice);
    Note& n = c.voices[core][voice];
    n.on = true;
    n.bank = bank;
    n.sample = sample;
    n.pitch = pitch;
    n.left = left;
    n.right = right;
    n.start = c.now;
}

void Same(const char* what, int core, int voice, int reference, int native) {
    Check& c = C();
    ++c.readbacks;
    if (reference == native) return;
    if (c.different++ < 20)
        std::fprintf(stderr, "[sound] check: %s of core %d voice %d at sample %llu: the SPU2 %d, the mixer %d\n", what, core, voice,
                     (unsigned long long)c.now, reference, native);
}

void Mix(iop::Spu2& spu, std::uint64_t first, std::uint32_t count, const MixTaken& taken) {
    Check& c = C();
    const std::function<void(iop::Spu2::u32)> none = [](iop::Spu2::u32) {};
    spu.SetSolo(&c.reference);
    spu.PendingIrqs(none);
    spu.Mix(first, count, none, none);
    c.mixed.assign(spu.Mixed(), spu.Mixed() + 2 * std::size_t(count));
    c.effects_alone.resize(c.mixed.size());
    for (std::size_t i = 0; i < c.mixed.size(); ++i) c.effects_alone[i] = float(c.mixed[i]) / 32768.0f;
    // The host's inputs as MusicMix adds them.
    if (taken.loading) std::fill(c.mixed.begin(), c.mixed.end(), short(0));
    else if (taken.mixing) {
        MixTaken sums = taken;
        for (const MixTaken::Input& in : taken.inputs) {
            std::vector<int> add(in.frames.size());
            for (std::size_t i = 0; i < add.size(); ++i) add[i] = int(std::lround(in.frames[i] * (i & 1 ? in.right : in.left)));
            sums.streams.push_back(std::move(add));
        }
        MusicApply(sums, c.mixed.data(), count);
    }
}

void Compare(std::uint64_t first, std::uint32_t count) {
    Check& c = C();
    if (!c.wav) return;
    // The effects alone: the reference's, and the mixer's without the host's inputs.
    Four(c.effects, c.effects_alone.data(), c.native.effects.data(), count);
    Four(c.reverb, &c.reference.reverbs[2 * std::size_t(count)], &c.native.reverbs[2 * std::size_t(count)], count);
    for (int core = 0; core < 2; ++core)
        for (int v = 0; v < 24; ++v) {
            Note& note = c.voices[core][v];
            if (!note.on) continue;
            const std::size_t at = 2 * std::size_t(core * 24 + v) * count;
            const float *a = &c.reference.voices[at], *b = &c.native.voices[at];
            for (std::uint32_t n = 0; n < count; ++n) {
                for (int s = 0; s < 2; ++s) {
                    const float x = a[2 * n + s], y = b[2 * n + s], d = y - x;
                    note.reference += double(x) * x;
                    note.native += double(y) * y;
                    note.error += double(d) * d;
                    note.steady[s] += (d - note.steady[s]) * 0.0026;
                    note.moving += (d - note.steady[s]) * (d - note.steady[s]);
                    note.most = std::max(note.most, std::fabs(d));
                    note.peak = std::max(note.peak, std::fabs(x));
                    if (note.heard_reference < 0 && std::fabs(x) >= kHeard) note.heard_reference = (long long)(first + n - note.start);
                    if (note.heard_native < 0 && std::fabs(y) >= kHeard) note.heard_native = (long long)(first + n - note.start);
                }
            }
            note.frames += count;
        }
    std::fwrite(c.mixed.data(), 4, count, c.wav);
    c.wav_frames += count;
    c.now = first + count;
}

void Close() { C().Close(); }

double ThreadSeconds() {
#ifdef _WIN32
    FILETIME a, b, kernel, user;
    GetThreadTimes(GetCurrentThread(), &a, &b, &kernel, &user);
    const auto seconds = [](const FILETIME& t) { return double(std::uint64_t(t.dwHighDateTime) << 32 | t.dwLowDateTime) / 1e7; };
    return seconds(kernel) + seconds(user);
#else
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return double(t.tv_sec) + double(t.tv_nsec) / 1e9;
#endif
}

}  // namespace ps2host::sound_check
