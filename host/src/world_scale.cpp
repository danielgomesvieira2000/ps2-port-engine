/* The world's scale by the GPU's time (world_scale.h). */

#include "ps2host/world_scale.h"

#include <algorithm>
#include <cmath>

namespace ps2host {

namespace {
constexpr double kLook = 0.25;              // seconds
constexpr std::uint64_t kPictures = 6;      // ...and pictures, at least
constexpr double kStall = 2.0;              // a look this long is no look: a room was loaded
constexpr double kTooMuch = 0.90;           // of a picture's time
constexpr double kAim = 0.80;               // where a fall is to land
constexpr double kRoom = 0.76;              // what the next step up may cost at most
constexpr double kWait = 3, kMostWait = 60; // seconds of it before a rise
constexpr double kPlenty = 0.60, kSoon = 1; // ...and where it costs no more than this, so long
constexpr double kTakenBack = 10;           // a fall so soon after a rise takes it back
constexpr double kHeld = 30;                // a rise that held so long: the wait is short again
constexpr int kMostSteps = 4;               // of one fall
}  // namespace

void WorldScaleRule::Again(double now, double busy_ms, std::uint64_t pictures) { from_ = now, busy_ = busy_ms, pictures_ = pictures; }

void WorldScaleRule::Start(int percent) {
    percent_ = std::clamp(percent / kStep * kStep, kLeast, kMost);
    begun_ = false, over_ = 0, room_since_ = -1, rose_ = -1e9, wait_ = kWait;
}

int WorldScaleRule::Look(double now, double busy_ms, std::uint64_t pictures, double rate, int least) {
    least = std::clamp((least + kStep - 1) / kStep * kStep, kLeast, kMost);
    if (!begun_ || rate != rate_ || busy_ms < busy_ || pictures < pictures_) {
        begun_ = true, rate_ = rate, over_ = 0, room_since_ = -1;
        Again(now, busy_ms, pictures);
        return percent_ = std::max(percent_, least);
    }
    percent_ = std::max(percent_, least);
    const double seconds = now - from_;
    if (seconds < kLook || (pictures - pictures_ < kPictures && seconds < kStall)) return percent_;
    const std::uint64_t made = pictures - pictures_;
    const double spent = busy_ms - busy_;
    Again(now, busy_ms, pictures);
    if (seconds >= kStall || made < kPictures || rate <= 0 || spent <= 0) {
        over_ = 0, room_since_ = -1, settle_ = false;
        return percent_;
    }
    if (settle_) {                          // (the pictures of the old scale were still among these)
        settle_ = false;
        return percent_;
    }
    load_ = spent / double(made) * rate / 1000.0;
    if (rose_ > 0 && now - rose_ > kHeld) wait_ = kWait, rose_ = -1e9;
    if (load_ > kTooMuch) {
        room_since_ = -1;
        // (one look alone may be a hitch - a room's things coming in - and the smaller of two is what the scene costs)
        least_over_ = over_ ? std::min(least_over_, load_) : load_;
        if (++over_ < 2) return percent_;
        over_ = 0;
        if (percent_ <= least) return percent_;
        const int to = int(percent_ * std::sqrt(kAim / least_over_)) / kStep * kStep;
        percent_ = std::max({least, percent_ - kMostSteps * kStep, std::min(to, percent_ - kStep)});
        if (now - rose_ < kTakenBack) wait_ = std::min(2 * wait_, kMostWait);
        rose_ = -1e9;
        settle_ = true;
        return percent_;
    }
    over_ = 0;
    const double next = double(percent_ + kStep) / percent_;
    if (percent_ >= kMost || load_ * next * next > kRoom) {
        room_since_ = -1;
        return percent_;
    }
    if (room_since_ < 0) room_since_ = now;
    const bool plenty = load_ * next * next < kPlenty && wait_ <= kWait;
    if (now - room_since_ < (plenty ? kSoon : wait_)) return percent_;
    percent_ += kStep;
    room_since_ = -1, rose_ = now, settle_ = true;
    return percent_;
}

}  // namespace ps2host
