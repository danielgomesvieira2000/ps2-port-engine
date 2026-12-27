/*
 * A phone's figures for its log (phone_log.h): every ten seconds one line - the pictures' times, the GPU's, each
 * thread's processor time and the core it was last on, the cores' clocks, how warm the phone is, the memory - read by a
 * thread of its own from what the system lets an app read. What it does not let is left out of the line.
 */
#include "ps2host/phone_log.h"

#ifdef __ANDROID__

#include <dirent.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/system_properties.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ps2host/run.h"
#ifdef PS2HOST_SELF_CHECK
int HostTests();                // tests/host_tests.cpp, built in
#endif

namespace ps2host {
namespace {

using Clock = std::chrono::steady_clock;

std::mutex g_lock;
std::vector<float> g_times;     // between pictures (ms), since the last line
Clock::time_point g_last{};
std::string g_short;            // PhoneLine's

std::string FirstLine(const std::string& path) {
    std::string text;
    if (std::FILE* f = std::fopen(path.c_str(), "r")) {
        char line[512];
        if (std::fgets(line, sizeof line, f)) text = line;
        std::fclose(f);
    }
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
    return text;
}
std::string Property(const char* name) {
    char value[PROP_VALUE_MAX] = {};
    __system_property_get(name, value);
    return value;
}

/* The system's own word on the heat (Android 11: the status; 12: how near the limit, 1.0 being throttled hard). */
struct Thermal {
    void* manager = nullptr;
    int (*status)(void*) = nullptr;
    float (*headroom)(void*, int) = nullptr;
    Thermal() {
        void* android = dlopen("libandroid.so", RTLD_NOW);
        if (!android) return;
        const auto acquire = reinterpret_cast<void* (*)()>(dlsym(android, "AThermal_acquireManager"));
        status = reinterpret_cast<int (*)(void*)>(dlsym(android, "AThermal_getCurrentThermalStatus"));
        headroom = reinterpret_cast<float (*)(void*, int)>(dlsym(android, "AThermal_getThermalHeadroom"));
        if (acquire) manager = acquire();
    }
};

/* The processor time each thread took since the last look, the busiest first: "name 41% on 6". */
std::string Threads(double seconds) {
    static std::map<int, unsigned long long> before;
    struct Used { double share; std::string text; };
    std::vector<Used> all;
    std::map<int, unsigned long long> now;
    const double tick = 1.0 / double(sysconf(_SC_CLK_TCK));
    if (DIR* dir = opendir("/proc/self/task")) {
        while (const dirent* entry = readdir(dir)) {
            const int id = std::atoi(entry->d_name);
            if (id <= 0) continue;
            const std::string line = FirstLine("/proc/self/task/" + std::string(entry->d_name) + "/stat");
            const std::size_t open = line.find('('), close = line.rfind(')');
            if (open == std::string::npos || close == std::string::npos) continue;
            // (fields 3 on, behind the name: utime 14, stime 15, the core 39)
            unsigned long long value[40] = {};
            const char* at = line.c_str() + close + 2;
            for (int field = 3; field < 40 && *at; ++field) {
                value[field] = std::strtoull(at, nullptr, 10);
                while (*at && *at != ' ') ++at;
                while (*at == ' ') ++at;
            }
            const unsigned long long ticks = value[14] + value[15];
            now[id] = ticks;
            const auto was = before.find(id);
            const double share = 100.0 * double(ticks - (was == before.end() ? 0 : was->second)) * tick / seconds;
            char text[64];
            std::snprintf(text, sizeof text, "%s %.0f%% on %llu", line.substr(open + 1, close - open - 1).c_str(), share, value[39]);
            if (share >= 1.0) all.push_back({share, text});
        }
        closedir(dir);
    }
    before = std::move(now);
    std::sort(all.begin(), all.end(), [](const Used& a, const Used& b) { return a.share > b.share; });
    std::string out;
    for (std::size_t i = 0; i < all.size() && i < 8; ++i) out += (i ? ", " : "") + all[i].text;
    return out;
}

/* The clocks of the cores, one figure for each group running together: "1.80/2.35/2.85 GHz". */
std::string Clocks() {
    std::string out;
    std::string last;
    for (int core = 0; core < 16; ++core) {
        const std::string at = "/sys/devices/system/cpu/cpu" + std::to_string(core) + "/cpufreq/";
        const std::string group = FirstLine(at + "related_cpus"), now = FirstLine(at + "scaling_cur_freq");
        if (now.empty() || (!group.empty() && group == last)) continue;
        last = group;
        char one[32];
        std::snprintf(one, sizeof one, "%s%.2f", out.empty() ? "" : "/", std::atof(now.c_str()) / 1e6);
        out += one;
    }
    return out;
}

long Megabytes(const char* of) {
    long found = 0;
    if (std::FILE* f = std::fopen("/proc/self/status", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f))
            if (std::strncmp(line, of, std::strlen(of)) == 0) found = std::atol(line + std::strlen(of)) / 1024;
        std::fclose(f);
    }
    return found;
}

void Watch() {
    pthread_setname_np(pthread_self(), "phone log");
    Thermal thermal;
    std::fprintf(stderr, "[phone] %s %s, Android %s, %s, %u cores\n", Property("ro.product.manufacturer").c_str(),
                 Property("ro.product.model").c_str(), Property("ro.build.version.release").c_str(),
                 Property("ro.soc.model").c_str(), std::thread::hardware_concurrency());
    for (int core = 0; core < 16; ++core) {
        const std::string at = "/sys/devices/system/cpu/cpu" + std::to_string(core) + "/cpufreq/";
        const std::string most = FirstLine(at + "cpuinfo_max_freq");
        if (!most.empty()) std::fprintf(stderr, "[phone] core %d up to %.2f GHz\n", core, std::atof(most.c_str()) / 1e6);
    }
    u64 gpu_before = GpuBusyMicroseconds(), late_before = LatePictures();
    Threads(1.0);
    auto from = Clock::now();
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(10));
        const auto now = Clock::now();
        const double seconds = std::chrono::duration<double>(now - from).count();
        from = now;
        std::vector<float> times;
        {
            std::lock_guard<std::mutex> hold(g_lock);
            times.swap(g_times);
        }
        const u64 gpu = GpuBusyMicroseconds(), late = LatePictures();
        const double pictures = double(times.size());
        std::sort(times.begin(), times.end());
        const auto at = [&](double part) { return times.empty() ? 0.0 : double(times[std::size_t(double(times.size() - 1) * part)]); };
        const double gpu_ms = pictures > 0 ? double(gpu - gpu_before) / 1000.0 / pictures : 0.0;
        const int status = thermal.manager && thermal.status ? thermal.status(thermal.manager) : -1;
        const float near = thermal.manager && thermal.headroom ? thermal.headroom(thermal.manager, 10) : NAN;
        std::string line;
        char part[256];
        std::snprintf(part, sizeof part, "%.1f pictures/s (ms: middle %.1f, 95%% %.1f, longest %.0f; %llu late); GPU %.1f ms a picture, busy %.0f%%",
                      pictures / seconds, at(0.5), at(0.95), at(1.0), static_cast<unsigned long long>(late - late_before),
                      gpu_ms, 100.0 * double(gpu - gpu_before) / 1e6 / seconds);
        line = part;
        std::snprintf(part, sizeof part, "; 3D %d%%", WorldScaleNow());
        line += part;
        const std::string clocks = Clocks();
        if (!clocks.empty()) line += "; cores " + clocks + " GHz";
        static const char* const kHeat[] = {"none", "light", "moderate", "severe", "critical", "emergency", "shutdown"};
        if (status >= 0 && status < 7) line += std::string("; heat ") + kHeat[status];
        if (!std::isnan(near)) std::snprintf(part, sizeof part, " (%.2f of the limit)", near), line += part;
        std::snprintf(part, sizeof part, "; memory %ld MB (most %ld)", Megabytes("VmRSS:"), Megabytes("VmHWM:"));
        line += part;
        std::fprintf(stderr, "[phone] %s; threads: %s\n", line.c_str(), Threads(seconds).c_str());
        std::snprintf(part, sizeof part, "GPU %.1f ms  95%% %.1f ms%s%s", gpu_ms, at(0.95), status > 0 && status < 7 ? "  heat " : "",
                      status > 0 && status < 7 ? kHeat[status] : "");
        {
            std::lock_guard<std::mutex> hold(g_lock);
            g_short = part;
        }
        gpu_before = gpu, late_before = late;
    }
}

}  // namespace

void PhoneLogStart() {
    static std::once_flag once;
    std::call_once(once, [] { std::thread(Watch).detach(); });
}

void PhoneLogPicture() {
    const auto now = Clock::now();
    std::lock_guard<std::mutex> hold(g_lock);
    if (g_last.time_since_epoch().count() && g_times.size() < 100000)
        g_times.push_back(std::chrono::duration<float, std::milli>(now - g_last).count());
    g_last = now;
}

std::string PhoneLine() {
    std::lock_guard<std::mutex> hold(g_lock);
    return g_short;
}

void SelfCheck(const std::string& folder, const std::string& version) {
#ifdef PS2HOST_SELF_CHECK
    // Once a version: a copy of this process runs the tests (they use the emulated memory, the settings, the renderer's
    // state as they like), with the game going on; its words go to a file, and its result to the log.
    const std::string passed = folder + "/self_check.txt";
    if (FirstLine(passed) == version + ": passed") return;
    std::fprintf(stderr, "[check] this processor's arithmetic: checked once, beside the game\n");
    const std::string temporary = folder + "/self_check";
    const pid_t child = fork();
    if (child == 0) {
        setpriority(PRIO_PROCESS, 0, 10);
        mkdir(temporary.c_str(), 0700);
        setenv("TMPDIR", temporary.c_str(), 1);
        if (chdir(temporary.c_str()) != 0) _exit(3);
        alarm(600);
        _exit(HostTests() == 0 ? 0 : 1);
    }
    if (child < 0) {
        std::fprintf(stderr, "[check] could not be started\n");
        return;
    }
    std::thread([child, passed, version] {
        const auto began = Clock::now();
        int how = 0;
        if (waitpid(child, &how, 0) != child) return;
        const double seconds = std::chrono::duration<double>(Clock::now() - began).count();
        const bool good = WIFEXITED(how) && WEXITSTATUS(how) == 0;
        if (good) std::fprintf(stderr, "[check] PASSED: this processor computes as the PC does (%.0f s)\n", seconds);
        else std::fprintf(stderr, "[check] FAILED (%s %d, %.0f s): the lines with FAIL say what\n",
                          WIFSIGNALED(how) ? "signal" : "code", WIFSIGNALED(how) ? WTERMSIG(how) : WEXITSTATUS(how), seconds);
        if (std::FILE* f = std::fopen(passed.c_str(), "w")) {
            std::fprintf(f, "%s: %s\n", version.c_str(), good ? "passed" : "FAILED");
            std::fclose(f);
        }
    }).detach();
#else
    (void)folder, (void)version;
#endif
}

}  // namespace ps2host

#endif  // __ANDROID__
