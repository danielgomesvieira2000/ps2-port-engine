/* The count of what a run uses of the IOP (iop_census.h). */

#include "ps2host/iop_census.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "ps2host/host.h"
#include "ps2host/run.h"

namespace ps2host::iop_census {

namespace {

struct Line {
    std::vector<std::uint64_t> counts;          // by span
    std::uint64_t total = 0, bytes = 0, first = 0, last = 0;
};

struct Census {
    std::vector<std::uint64_t> spans;           // the frames they end at
    std::map<std::pair<std::string, std::string>, Line> lines;
    std::mutex lock;                            // (the sound's worker may count too)
};

Census& C() {
    static Census* const census = new Census;   // (kept: printed at the very end)
    return *census;
}

void Print() {
    Census& c = C();
    const std::lock_guard<std::mutex> guard(c.lock);
    std::fprintf(stderr, "[iop] census to frame %llu: %zu kinds of use\n", (unsigned long long)FrameNumber(), c.lines.size());
    if (!c.spans.empty()) {
        std::fprintf(stderr, "[iop]   columns: to frame");
        for (const std::uint64_t end : c.spans) std::fprintf(stderr, " %llu,", (unsigned long long)end);
        std::fprintf(stderr, " the end\n");
    }
    std::string group;
    for (const auto& [name, line] : c.lines) {
        if (name.first != group) std::fprintf(stderr, "[iop] %s\n", (group = name.first).c_str());
        std::fprintf(stderr, "[iop]   %-52s %8llu", name.second.c_str(), (unsigned long long)line.total);
        if (!c.spans.empty()) {
            std::fprintf(stderr, "  (");
            for (std::size_t i = 0; i <= c.spans.size(); ++i)
                std::fprintf(stderr, "%s%llu", i ? " " : "", (unsigned long long)(i < line.counts.size() ? line.counts[i] : 0));
            std::fprintf(stderr, ")");
        }
        if (line.bytes) std::fprintf(stderr, "  %llu bytes", (unsigned long long)line.bytes);
        std::fprintf(stderr, "  frames %llu-%llu\n", (unsigned long long)line.first, (unsigned long long)line.last);
    }
}

}  // namespace

bool On() {
    static const bool on = [] {
        const char* text = std::getenv("PS2HOST_IOP_CENSUS");
        if (!text || !*text || std::string(text) == "0") return false;
        if (std::string(text) != "1")
            for (const char* at = text; *at;) {
                char* end = nullptr;
                C().spans.push_back(std::strtoull(at, &end, 10));
                if (end == at) break;
                at = *end == ',' ? end + 1 : end;
            }
        return true;
    }();
    return on;
}

void Count(const char* group, const std::string& what, std::uint64_t bytes) {
    if (!On()) return;
    Census& c = C();
    const std::uint64_t frame = FrameNumber();
    const std::lock_guard<std::mutex> guard(c.lock);
    Line& line = c.lines[{group, what}];
    if (!line.total) {
        line.first = frame;
        line.counts.resize(c.spans.size() + 1);
    }
    std::size_t span = 0;
    while (span < c.spans.size() && frame >= c.spans[span]) ++span;
    ++line.counts[span];
    ++line.total;
    line.bytes += bytes;
    line.last = frame;
}

void Report() {
    if (On()) Print();
}

}  // namespace ps2host::iop_census
