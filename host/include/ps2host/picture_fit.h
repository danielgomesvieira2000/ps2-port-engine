#pragma once
/*
 * How a film is laid on the picture, whatever the two shapes: whole, enlarged
 * evenly until it touches two opposite edges, in the middle; never cut, never
 * stretched, not by a hair, black where the shapes differ. The arithmetic
 * alone, for a port that asks for it (Outbreak File #2's port/film_fit.cpp):
 * nothing here draws.
 */

#include <algorithm>

namespace ps2host {

struct FitBox {
    double x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    double Width() const { return x1 - x0; }
    double Height() const { return y1 - y0; }
};

struct PictureFit {
    FitBox from;                    // what of the film is shown, in its own pixels: all it was given
    FitBox to;                      // where it is, 0 to 1 across and down the picture; black beside it
};

/* `film`: what is to be seen, in the film's pixels. `pixel`: how wide one of them is shown for each unit it is high (1 for
   square ones). `picture`: the picture's shape, width over height. */
inline PictureFit FitPicture(const FitBox& film, double pixel, double picture) {
    PictureFit fit;
    fit.from = film, fit.to = {0, 0, 1, 1};
    if (!(film.Width() > 0) || !(film.Height() > 0) || !(pixel > 0) || !(picture > 0)) return fit;
    // One scale for both ways: the picture is `picture` wide and 1 high, a film's pixel `pixel` wide and 1 high times it.
    const double scale = std::min(picture / (film.Width() * pixel), 1 / film.Height());
    const double across = std::min(1.0, film.Width() * pixel * scale / picture), down = std::min(1.0, film.Height() * scale);
    fit.to = {(1 - across) / 2, (1 - down) / 2, (1 + across) / 2, (1 + down) / 2};
    return fit;
}

/* A film of a console's, which has its place on a 4:3 television's picture: all of its frame (`frame`, its own black bars too),
   its pixel shown `console` wide. `film` and `pixel`: the frame without those bars, and the shape its pixels were made for. */
struct ConsoleFilm {
    FitBox frame, film;
    double console = 1, pixel = 1;
};

/* On a picture of 4:3 a film is what the console shows, and in a narrower one that whole picture. */
inline bool AsOnConsole(double picture) { return picture <= 4.0 / 3 * 1.001; }

/* On a wider one it is without its bars, in the shape it was made for. */
inline PictureFit FitConsoleFilm(const ConsoleFilm& f, double picture) {
    return AsOnConsole(picture) ? FitPicture(f.frame, f.console, picture) : FitPicture(f.film, f.pixel, picture);
}

/* What a fit comes to: how wide a pixel of the film is shown for each unit it is high. */
inline double ShownPixel(const PictureFit& fit, double picture) {
    return fit.to.Width() * picture / fit.from.Width() / (fit.to.Height() / fit.from.Height());
}

}  // namespace ps2host
