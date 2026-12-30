/* The sound's clock and its worker (sound_clock.h, ps2host/libsd.h). */

#include "sound_clock.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "ps2host/host.h"
#include "ps2host/libsd.h"
#include "ps2host/mixer.h"
#include "ps2host/music.h"
#include "ps2host/profile.h"
#include "ps2host/run.h"
#include "sound_check.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <ctime>
#endif

namespace ps2host::sound_clock {

namespace {

struct Tick {
    u64 period_us = 0, due_us = 0;
    std::function<void()> tick;
};
std::vector<Tick>& TicksThere() {
    static std::vector<Tick> ticks;
    return ticks;
}

bool g_heard = false;

/* PS2HOST_SOUND_TIME=1: the game's thread's time spent on the sound, and (as
   the program ends) the sound worker's processor time. */
bool g_time_sound = false;
u64 g_sound_ns = 0;

u64 WallNs() {
    return u64(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

/* This thread's processor time so far. */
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

}  // namespace

u64 NowUs() {
    static const u64 start = ClockNs();
    return (ClockNs() - start) / 1000;
}

void Hear() { g_heard = true; }
bool Heard() { return g_heard; }

GameThreadTime::GameThreadTime() { if (g_time_sound) begun = WallNs(); }
GameThreadTime::~GameThreadTime() { if (g_time_sound) g_sound_ns += WallNs() - begun; }

bool HasTicks() { return !TicksThere().empty(); }

void Ticks(u64 now_us) {
    for (Tick& t : TicksThere()) {
        if (now_us < t.due_us) continue;
        libsd::Post(t.tick);                // on the sound worker, in order with the samples (or here)
        t.due_us = std::max(t.due_us + t.period_us, now_us);
    }
}

bool Mix(u64 now_us) {
    static mixer::SampleClock clock;
    u64 first = 0;
    const u32 count = clock.Due(now_us, &first);
    if (count) {
        auto taken = std::make_shared<MixTaken>();
        const bool heard = g_heard;
        if (heard) *taken = AudioTake(count, true);
        libsd::Post([first, count, taken, heard] {
            Timed timed(Section::Spu2);
            static thread_local std::vector<float> frames;      // (the worker's: it outlives the program's end)
            frames.assign(2 * std::size_t(count), 0.0f);
#if !PS2HOST_NATIVE_ONLY
            if (mixer::Spu2()) MixReference(first, count, *taken);      // (for the same frames)
#endif
            mixer::MixParts(first, count, taken->loading ? nullptr : taken.get(), frames.data());
            if (taken->loading) std::fill(frames.begin(), frames.end(), 0.0f);
#if !PS2HOST_NATIVE_ONLY
            if (mixer::Spu2()) sound_check::Compare(first, count);
#endif
            if (heard) AudioFramesMixed(frames.data(), count);
        });
        libsd::Flush();
    }
    return clock.PlayedUs() + 21 < now_us;
}

void Run() {
    if (!HasTicks() && !g_heard) return;
    for (;;) {
        bool behind;
        {
            const GameThreadTime timed_here;
            behind = Mix(NowUs());
        }
        Ticks(NowUs());
        if (!behind) return;
    }
}

}  // namespace ps2host::sound_clock

// ---------------------------------------------------------------- the worker (ps2host/libsd.h)

namespace ps2host::libsd {

namespace {
// The sound worker: a queue run in order on its own thread. Kept for the
// process's life (never destroyed: it is drained at exit, before the audio
// device and what it plays go).
struct Worker {
    std::mutex lock;
    std::condition_variable wake, done;
    std::deque<std::vector<std::function<void()>>> queue;    // batches
    bool busy = false;
    std::vector<std::function<void()>> gathering;            // the clock's thread's, not yet handed over
};
Worker& W() {
    static Worker* worker = new Worker;
    return *worker;
}
std::atomic<bool> g_off_thread{false};
thread_local bool t_worker = false;
constexpr std::size_t kMostQueued = 1024;    // batches ahead of the worker (seconds of sound): the clock's thread waits

void WorkerLoop() {
    t_worker = true;
    Worker& w = W();
    for (;;) {
        std::vector<std::function<void()>> batch;
        {
            std::unique_lock<std::mutex> hold(w.lock);
            w.wake.wait(hold, [&] { return !w.queue.empty(); });
            batch = std::move(w.queue.front());
            w.queue.pop_front();
            w.busy = true;
        }
        for (auto& work : batch) work();
        {
            std::lock_guard<std::mutex> hold(w.lock);
            w.busy = false;
        }
        w.done.notify_all();
    }
}

void DrainAtExit() {
    Finish();
    g_off_thread = false;               // what comes after (nothing, as a rule) runs where it is
}
}  // namespace

void AddHostTimer(u64 period_us, std::function<void()> tick) {
    sound_clock::TicksThere().push_back({period_us, sound_clock::NowUs() + period_us, std::move(tick)});
}

void Finish() {
    if (sound_clock::g_time_sound)
        Post([] {
            std::fprintf(stderr, "[sound] the worker's processor time %.2f s; the game's thread on the sound %.2f s\n",
                         sound_clock::ThreadSeconds(), double(sound_clock::g_sound_ns) / 1e9);
        });
    sound_clock::g_time_sound = false;
    Drain();
}

void RunOffThread(bool on) {
    if (!on || g_off_thread) return;
    // The audio device (and the emulated sound chip) made before the exit hook
    // is set: their destructors then run after it (the worker drained into them).
    (void)AudioActive();
#if !PS2HOST_NATIVE_ONLY
    sound_clock::MakeReference();
#endif
    sound_clock::g_time_sound = std::getenv("PS2HOST_SOUND_TIME") != nullptr;
    std::thread(WorkerLoop).detach();
    std::atexit(DrainAtExit);
    g_off_thread = true;
}

bool OffThread() { return g_off_thread && !t_worker; }

void Post(std::function<void()> work) {
    if (!OffThread()) {
        work();
        return;
    }
    // Gathered; handed over a batch at a time (Flush: each run's samples).
    W().gathering.push_back(std::move(work));
}

void Flush() {
    if (!OffThread()) return;
    Worker& w = W();
    if (w.gathering.empty()) return;
    {
        std::unique_lock<std::mutex> hold(w.lock);
        w.done.wait(hold, [&] { return w.queue.size() < kMostQueued; });
        w.queue.push_back(std::move(w.gathering));
    }
    w.gathering.clear();
    w.wake.notify_one();
}

void Drain() {
    if (!OffThread()) return;
    Flush();
    Worker& w = W();
    std::unique_lock<std::mutex> hold(w.lock);
    w.done.wait(hold, [&] { return w.queue.empty() && !w.busy; });
}

u32 Note2Pitch(u32 center_note, u32 center_fine, u32 note, u32 fine) {
    // Pitch: 0x1000 plays a sample at its recorded rate; a semitone is 2^(1/12).
    const double semitones = (double(s32(note & 0xFFFF)) - double(center_note & 0xFFFF)) +
                             (double(std::int16_t(fine & 0xFFFF)) - double(center_fine & 0xFFFF)) / 128.0;
    const double pitch = 4096.0 * std::pow(2.0, semitones / 12.0);
    return u32(pitch > 0x3FFF ? 0x3FFF : pitch);
}

}  // namespace ps2host::libsd
