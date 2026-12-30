/* The disc drive's clock and its speed (run.h): what a port answers for the
   drive natively needs too, beside the drive's services (cdvd.cpp). */

#include <algorithm>
#include <array>
#include <cstdlib>
#include <ctime>

#include "ps2host/platform.h"
#include "ps2host/host.h"
#include "ps2host/run.h"

namespace ps2host {

namespace {
u8 Bcd(int value) { return u8(((value / 10) << 4) | (value % 10)); }
}  // namespace

// With --virtual-time the clock starts at a fixed date and follows the virtual
// clock: games seed their random choices from it (Burnout 3 its EA Trax
// playlist), and a scripted run must repeat.
std::array<u8, 8> DiscClock() {
    std::tm local{};
    if (VirtualClock()) {
        const std::time_t start = 1094558400;   // 2004-09-07 12:00:00 UTC, Burnout 3's release
        const std::time_t now = start + std::time_t(ClockNs() / 1000000000ull);
        gmtime_s(&local, &now);
    } else {
        const std::time_t now = std::time(nullptr);
        localtime_s(&local, &now);
    }
    return {0, Bcd(local.tm_sec), Bcd(local.tm_min), Bcd(local.tm_hour), 0,
            Bcd(local.tm_mday), Bcd(local.tm_mon + 1), Bcd(local.tm_year % 100)};
}

// How long a read takes the drive: a 24x CD's 3.6 MB/s, after a seek. Games
// time things by it - Mister Mosquito's stage loader moves a sound bank a
// jingle still plays from, which the seconds its reads take let end first.
// Fast (FastDisc): an SSD's - the image is read in the time the RPC takes.
// PS2HOST_DISC_SPEED=n: the drive n times as fast, for measuring what the
// drive's time costs a loading screen.
u64 DiscReadNs(std::size_t bytes) {
    constexpr u64 kSeekNs = 2000000, kBytesPerSecond = 3686400;
    static const double speed = [] {
        const char* text = std::getenv("PS2HOST_DISC_SPEED");
        return text ? std::max(1.0, std::atof(text)) : 1.0;
    }();
    if (FastDisc()) return 50000 + u64(bytes) * 1000000000ull / (400ull << 20);
    return u64(double(kSeekNs + u64(bytes) * 1000000000ull / kBytesPerSecond) / speed);
}

}  // namespace ps2host
