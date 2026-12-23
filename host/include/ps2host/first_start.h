/*
 * A game's first start (game.json's "first_start"): one small window before
 * the game's own, asking for its disc images, then showing how far the GPU's
 * pipelines are while the game's window, still hidden, makes them
 * (window.cpp's WaitForGpuPipelines). Once that is done it closes, the game's
 * window opens in its place, and a setting says it never comes again - only
 * a disc image gone brings it back, asking for that one.
 *
 * Windows alone (first_start.cpp: Direct2D and DirectWrite, the system's
 * own); elsewhere FirstStart says kNone and the start is as it was.
 */

#ifndef PS2HOST_FIRST_START_H
#define PS2HOST_FIRST_START_H

#include <functional>
#include <string>
#include <vector>

namespace ps2host {

/* What StartWindow::which says of an image that is none of the discs. */
constexpr int kOtherDisc = -1, kNoDisc = -2;

struct StartDisc {
    std::string name;           // as the window says it
    std::string path;           // the image chosen ("" for none yet)
    bool asked = true;          // a row of its own (else known already: only its name is needed)
};

struct StartWindow {
    std::string title;
    std::vector<StartDisc> discs;       // the rows, from the top
    bool build = false;                 // goes on to "Building the game" until CloseFirstStart
    /* Which of `discs` the image at a path is, or kOtherDisc, kNoDisc. */
    std::function<int(const std::string&)> which;
    /* An image of disc `n` lying beside `path` ("" for none). */
    std::function<std::string(int, const std::string&)> beside;
    /* Disc `n`'s image is right: to be remembered, whatever comes after. */
    std::function<void(int, const std::string&)> keep;
};

enum class FirstStartEnd { kChosen, kQuit, kNone };
/* Shows the window until every disc is right and the player goes on
   (`discs` then has the paths) or quits; kNone where there is no such
   window. It runs on a thread of its own and with `build` stays open, the
   player closing it then ending the process: nothing is begun. */
FirstStartEnd FirstStart(StartWindow& window);
void CloseFirstStart();

/* The game's window is to open hidden, `end` called when it is shown
   (EndStartScreen): with true when every pipeline was made. */
void SetStartScreen(std::function<void(bool made)> end);
void EndStartScreen(bool made);         // nothing when there is none (any more)

}  // namespace ps2host

#endif  /* PS2HOST_FIRST_START_H */
