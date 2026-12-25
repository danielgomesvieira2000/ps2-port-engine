#pragma once
/*
 * How a film is laid on the picture, whatever the two shapes: enlarged evenly
 * until it fills the picture, what sticks out cut off; never stretched, not
 * by a hair, and black beside it only where filling would cut too much. The
 * arithmetic alone, for a port that asks for it (Outbreak File #2's
 * port/film_fit.cpp): nothing here draws.
 */

#include <algorithm>

namespace ps2host {

struct FitBox {
    double x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    double Width() const { return x1 - x0; }
    double Height() const { return y1 - y0; }
};

struct PictureFit {
    FitBox from;                    // the part of the film that is seen, in its own pixels
    FitBox to;                      // where it is, 0 to 1 across and down the picture; black beside it
};

/* `film`: the film without its own black bars, in its pixels. `pixel`: how wide one of them is shown for each unit it is
   high (1 for square ones). `picture`: the picture's shape, width over height. `keep`: a part that may not be cut (words;
   empty: none). `most`: how much of its width, or of its height, may be cut at most: beyond that black is left. The film's
   middle in the picture's, but for what must be moved to have `keep` in it. */
inline PictureFit FitPicture(const FitBox& film, double pixel, double picture, const FitBox& keep = {}, double most = 0.5) {
    PictureFit fit;
    fit.from = film, fit.to = {0, 0, 1, 1};
    if (!(film.Width() > 0) || !(film.Height() > 0) || !(pixel > 0) || !(picture > 0)) return fit;
    // One scale for both ways: the picture is `picture` wide and 1 high, a film's pixel `pixel` wide and 1 high times it.
    const double across = picture / (film.Width() * pixel), down = 1 / film.Height();
    const double whole = std::min(across, down);
    double scale = std::min(std::max(across, down), whole / (1 - std::clamp(most, 0.0, 0.99)));
    const bool kept = keep.Width() > 0 && keep.Height() > 0;
    if (kept) scale = std::max(whole, std::min({scale, picture / (keep.Width() * pixel), 1 / keep.Height()}));
    const auto place = [kept](double a, double b, double k0, double k1, double seen, double* from0, double* from1, double* to0, double* to1) {
        if (seen >= b - a) {                                        // (`seen`: how many of the film's pixels the picture has room for)
            const double beside = (1 - (b - a) / seen) / 2;
            *from0 = a, *from1 = b, *to0 = beside, *to1 = 1 - beside;
            return;
        }
        double at = (a + b - seen) / 2;
        if (kept) at = std::clamp(at, std::min(k1 - seen, k0), std::max(k1 - seen, k0));
        at = std::clamp(at, a, b - seen);
        *from0 = at, *from1 = at + seen, *to0 = 0, *to1 = 1;
    };
    place(film.x0, film.x1, keep.x0, keep.x1, picture / (scale * pixel), &fit.from.x0, &fit.from.x1, &fit.to.x0, &fit.to.x1);
    place(film.y0, film.y1, keep.y0, keep.y1, 1 / scale, &fit.from.y0, &fit.from.y1, &fit.to.y0, &fit.to.y1);
    return fit;
}

/* What a fit comes to: how wide a pixel of the film is shown for each unit it is high. FitPicture's is always `pixel`. */
inline double ShownPixel(const PictureFit& fit, double picture) {
    return fit.to.Width() * picture / fit.from.Width() / (fit.to.Height() / fit.from.Height());
}

}  // namespace ps2host
