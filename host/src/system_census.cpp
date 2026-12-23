/* PS2HOST_SYSTEM_CENSUS (system_census.h). */

#include "ps2host/system_census.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

#include "ps2host/run.h"

namespace ps2host::census {

const bool detail::wanted = std::getenv("PS2HOST_SYSTEM_CENSUS") != nullptr;

namespace {

constexpr std::size_t kCallers = 8;
using Key = std::array<u32, 3 + kCallers>;      // kind, what, second, the calls (innermost first)

std::map<Key, u64>& Counts() {
    static std::map<Key, u64> counts;
    return counts;
}

const char* const kNames[] = {"read", "write", "syscall", "intc", "dmac", "alarm", "rpc"};

}  // namespace

void Count(Kind kind, u32 what, u32 second) {
    Key key{};
    key[0] = u32(kind);
    key[1] = what;
    key[2] = second;
    const std::vector<u32>& calls = CurrentCalls();
    for (std::size_t i = 0; i < kCallers && i < calls.size(); ++i) key[3 + i] = calls[calls.size() - 1 - i];
    ++Counts()[key];
}

void Report() {
    if (!On()) return;
    std::printf("[census] frames %llu\n", static_cast<unsigned long long>(FrameNumber()));
    for (const auto& [key, count] : Counts()) {
        const Kind kind = Kind(key[0]);
        // (a line at once: other threads print too)
        char line[256];
        int at = std::snprintf(line, sizeof line, "[census] %s %s%s0x%08X 0x%08X %llu", kNames[key[0]],
                               kind == Kind::Syscall ? SyscallName(s32(key[1])) : "", kind == Kind::Syscall ? " " : "",
                               unsigned(key[1]), unsigned(key[2]), static_cast<unsigned long long>(count));
        for (std::size_t i = 0; i < kCallers && key[3 + i]; ++i)
            at += std::snprintf(line + at, sizeof line - at, " %08X", unsigned(key[3 + i]));
        std::printf("%s\n", line);
    }
}

}  // namespace ps2host::census
