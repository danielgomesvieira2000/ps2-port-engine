/*
 * The world drawn at fewer pixels than the text over it (docs: ps2gpu::GsRenderer::BeginWorld), and how many: fixed, or by the
 * GPU's own time. A graphics chip that cannot draw a window's every pixel in time draws the rooms and the people at 50 to 95
 * of 100 pixels each way instead; letters, menus and maps stay at the window's own.
 */

#ifndef PS2HOST_WORLD_SCALE_H
#define PS2HOST_WORLD_SCALE_H

#include <cstdint>

namespace ps2host {

/* The rule of "auto": down as soon as two looks in a row (a quarter of a second each) say the pictures cost the GPU nearly all
   the time they have, up a step at a time and only after seconds in which the next step would have fitted with room to spare.
   A rise that had to be taken back doubles the wait before the next. A picture's own cost counts, not the GPU's idle time: a
   slow processor changes nothing. No clock and no GPU of its own: it is told both (and so can be tested). */
class WorldScaleRule {
public:
    static constexpr int kStep = 5, kLeast = 50, kMost = 100;
    /* Once a picture or oftener: the seconds now, the GPU's work so far (ms), the pictures so far, the pictures a second asked
       for; the least it may go down to. What is to be drawn from now on, in hundredths. */
    int Look(double now, double busy_ms, std::uint64_t pictures, double rate, int least);
    int percent() const { return percent_; }
    /* Begun again from here (the first start's measure, a last run's). */
    void Start(int percent);
    double load() const { return load_; }           // of the last look: 1 a picture takes all of its time

private:
    void Again(double now, double busy_ms, std::uint64_t pictures);
    int percent_ = kMost;
    bool begun_ = false, settle_ = false;
    double from_ = 0, busy_ = 0, load_ = 0, rate_ = 0;
    std::uint64_t pictures_ = 0;
    double least_over_ = 0;                         // the least load of the looks over_ counts
    int over_ = 0;                                  // looks in a row that were too much
    double room_since_ = -1;                        // since when the next step up would have fitted
    double rose_ = -1e9, wait_ = 3;
};

}  // namespace ps2host

#endif  /* PS2HOST_WORLD_SCALE_H */
