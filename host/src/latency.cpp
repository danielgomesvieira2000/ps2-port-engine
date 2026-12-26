/* The way of an input to the screen, noted, and inputs at set times (latency.h). */

#include "ps2host/latency.h"

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "ps2host/run.h"

namespace ps2host {
namespace latency {
namespace {
std::FILE* File() {
    static std::FILE* const file = [] {
        const char* e = std::getenv("PS2HOST_LATENCY_LOG");
        return e && *e ? std::fopen(e, "w") : nullptr;
    }();
    return file;
}
}  // namespace

bool On() { return File() != nullptr; }

std::uint64_t Now() {
    return std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

void Note(const char* what, std::uint64_t ns, const char* format, ...) {
    std::FILE* const file = File();
    if (!file) return;
    char text[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(text, sizeof text, format, args);
    va_end(args);
    static std::mutex lock;
    std::lock_guard<std::mutex> hold(lock);
    std::fprintf(file, "%s,%llu,%s\n", what, (unsigned long long)(ns ? ns : Now()), text);
    static unsigned lines = 0;
    if (++lines % 256 == 0) std::fflush(file);
}
}  // namespace latency

namespace {
struct Input {
    std::uint64_t ns = 0;           // from the start
    bool mouse = false;
    float dx = 0, dy = 0;
    unsigned buttons = 0;
    int sticks[4] = {128, 128, 128, 128};
};
struct Inputs {
    std::vector<Input> all;
    std::uint64_t began = 0;
    std::size_t mouse = 0, pad = 0;     // the next not taken
    Input held;
};
Inputs& TheInputs() {
    static Inputs inputs = [] {
        Inputs read;
        const char* e = std::getenv("PS2HOST_TEST_INPUT");
        std::ifstream file(e ? e : "");
        for (std::string line; e && std::getline(file, line);) {
            std::istringstream in(line);
            double ms = 0;
            std::string kind;
            Input one;
            if (!(in >> ms >> kind)) continue;
            one.ns = std::uint64_t(ms * 1e6);
            one.mouse = kind == "mouse";
            if (one.mouse) in >> one.dx >> one.dy;
            else in >> std::hex >> one.buttons >> std::dec >> one.sticks[0] >> one.sticks[1] >> one.sticks[2] >> one.sticks[3];
            read.all.push_back(one);
        }
        return read;
    }();
    return inputs;
}
/* The time since the inputs began, 0: not yet. */
std::uint64_t Since(Inputs& inputs) {
    if (!inputs.began) {
        static const unsigned long long from = std::getenv("PS2HOST_TEST_INPUT_FROM") ? std::strtoull(std::getenv("PS2HOST_TEST_INPUT_FROM"), nullptr, 10) : 0;
        if (VirtualClock() || FrameNumber() < from) return 0;
        inputs.began = latency::Now();
    }
    return latency::Now() - inputs.began;
}
}  // namespace

bool TestInputOn() { return !TheInputs().all.empty(); }

void TestInputMouse(float* dx, float* dy) {
    Inputs& inputs = TheInputs();
    if (inputs.all.empty()) return;
    const std::uint64_t now = Since(inputs);
    for (; now && inputs.mouse < inputs.all.size() && inputs.all[inputs.mouse].ns <= now; ++inputs.mouse) {
        const Input& one = inputs.all[inputs.mouse];
        if (!one.mouse) continue;
        *dx += one.dx, *dy += one.dy;
        latency::Note("mouse", inputs.began + one.ns, "%zu,%llu,%.2f,%.2f", inputs.mouse, (unsigned long long)latency::Now(), one.dx, one.dy);
    }
}

bool TestInputPad(HostPadState* pad) {
    Inputs& inputs = TheInputs();
    if (inputs.all.empty()) return false;
    const std::uint64_t now = Since(inputs);
    for (; now && inputs.pad < inputs.all.size() && inputs.all[inputs.pad].ns <= now; ++inputs.pad) {
        const Input& one = inputs.all[inputs.pad];
        if (one.mouse) continue;
        inputs.held = one;
        latency::Note("pad", inputs.began + one.ns, "%zu,%llu,%X,%d,%d,%d,%d", inputs.pad, (unsigned long long)latency::Now(), one.buttons,
                      one.sticks[0], one.sticks[1], one.sticks[2], one.sticks[3]);
    }
    if (!now) return true;                  // (there, nothing pressed)
    pad->buttons = std::uint16_t(inputs.held.buttons);
    for (int i = 0; i < 4; ++i) pad->sticks[i] = std::uint8_t(inputs.held.sticks[i]);
    if (pad->buttons & (1u << 8)) pad->l2 = 255;
    if (pad->buttons & (1u << 9)) pad->r2 = 255;
    return true;
}

}  // namespace ps2host
