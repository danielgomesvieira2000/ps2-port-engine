/*
 * The port's display: a window showing the console's picture, and the keyboard,
 * game controller and window events that come with it.
 *
 * Display is what the host talks to; VulkanDisplay (SDL3 + Vulkan) is the one
 * implementation so far. Stage one presents a finished picture - the software
 * GS's - scaled to the window; a GPU GS renderer will draw into the same
 * swapchain later.
 */

#ifndef PS2GPU_DISPLAY_H
#define PS2GPU_DISPLAY_H

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ps2gpu {

class Display {
public:
    virtual ~Display() = default;

    /* Shows a picture: 32-bit pixels, BGRA in memory (B first), rows top-down,
       scaled to the window. False when the window is gone. */
    virtual bool Present(const std::uint32_t* pixels, std::uint32_t width, std::uint32_t height) = 0;

    /* Shows a picture the GPU already has: the top-left width x height of a
       VkImage (on the display's own device, as its 64-bit handle), in
       `layout` (a VkImageLayout) and left in it, copied to the window on the
       GPU - no read-back, no upload. Whatever drew into it must have been
       submitted to the queue before. False when the window is gone, or a
       display cannot. */
    virtual bool PresentImage(std::uint64_t image, int layout, std::uint32_t width, std::uint32_t height) {
        (void)image, (void)layout, (void)width, (void)height;
        return false;
    }

    /* PresentImage, the picture shown at `due` (a steady_clock time, in
       nanoseconds since its epoch) rather than now: the image is copied at
       once (it may be drawn over next), and a thread of the display's shows
       it then - so pictures reach the screen evenly however unevenly they
       were finished. The newest picture wins: one not yet shown when the
       next comes is never shown. */
    virtual bool PresentImageAt(std::uint64_t image, int layout, std::uint32_t width, std::uint32_t height,
                                std::uint64_t due_ns) {
        (void)due_ns;
        return PresentImage(image, layout, width, height);
    }
    /* PresentImageAt in two halves: the image copied now and held - not
       shown, and not given up for a newer one - its slot returned (-1: none
       to hold it in); ShowHeld gives it its time later, after pictures sent
       meanwhile (a picture made between two: the later one copied before the
       one between was drawn over it, shown after it). */
    virtual int HoldImage(std::uint64_t image, int layout, std::uint32_t width, std::uint32_t height) {
        (void)image, (void)layout, (void)width, (void)height;
        return -1;
    }
    virtual void ShowHeld(int slot, std::uint64_t due_ns) { (void)slot, (void)due_ns; }

    /* Handles the window's events; false once it has been closed. Alt+Enter
       toggles fullscreen. */
    virtual bool Pump() = 0;
    /* The GPU's device lost (DeviceLost): made again, the window kept - false where it cannot be (or there is
       none to make: not Vulkan's). The renderer on it must be gone first. */
    virtual bool ResetDevice() { return false; }

    /* How evenly pictures went to the screen since the last call (--frame-times):
       presents, and the time between them - mean, standard deviation and
       longest, in milliseconds. */
    struct Pacing { std::uint64_t presents = 0; double mean_ms = 0, jitter_ms = 0, longest_ms = 0; };
    virtual Pacing TakePacing() { return {}; }
    /* Pictures shown a second, over the last half second or so: the FPS
       counter's (F1), apart from TakePacing so it takes nothing from it. */
    virtual double PresentsPerSecond() const { return 0.0; }

    /* Vertical sync: each picture waits for the screen's refresh (no
       tearing, FIFO), or goes at once (IMMEDIATE, or MAILBOX where that is
       all there is). */
    virtual void SetVsync(bool on) { (void)on; }
    virtual bool Vsync() const { return false; }
    /* A variable refresh screen (G-Sync, FreeSync): without vertical sync,
       each picture goes at once (IMMEDIATE, never MAILBOX - which shows at
       the screen's highest refresh and drops pictures, uneven under VRR). */
    virtual void SetVrr(bool on) { (void)on; }
    virtual bool Vrr() const { return false; }
    /* The GPU's clocks kept up while a game is light (NVIDIA's low-latency
       boost, VK_NV_low_latency2, where the driver has it): from a loading
       screen's idle clocks, a scene's first frames took half a second at a
       tenth of the memory's speed - late pictures at every change of scene.
       On by default; off saves power on a laptop's battery. */
    virtual void SetGpuBoost(bool on) { (void)on; }
    /* Whether the boost is on now: wanted, and the driver took it. */
    virtual bool GpuBoosted() const { return false; }

    /* The refresh rate of the screen the window is on, in its present mode
       (fullscreen's own, EvenMode's), in Hz: 0 when not known. */
    virtual float RefreshRate() const { return 0.0f; }
    /* The screen's refresh as measured (a thread waiting on each of its
       vertical blanks, their times fitted to a line: vblank_fit.h): the
       period, and the time of one of its blanks on the steady clock, in
       nanoseconds. False when not known: not yet, no such screen found, or
       blanks too uneven to say. */
    virtual bool RefreshTiming(double* period_ns, std::uint64_t* blank_ns) const {
        (void)period_ns, (void)blank_ns;
        return false;
    }

    /* The window's height in the screen's pixels (0 when not known). */
    virtual std::uint32_t PixelHeight() const { return 0; }

    /* Fullscreen (borderless, the desktop's resolution) or a window. */
    virtual void SetFullscreen(bool on) { (void)on; }
    /* Shows a window opened hidden (OpenHidden), in front. */
    virtual void Show() {}
    /* Fullscreen at the desktop's own mode (borderless: 144 Hz kept), not
       one that 60 divides evenly (120 Hz on a 144 Hz screen, taken by
       switching the screen); taken again now if fullscreen. The host keeps
       it on unless the player asks for exclusive fullscreen. */
    virtual void SetKeepRefresh(bool keep) { (void)keep; }
    virtual bool Fullscreen() const { return false; }
    /* The picture's shape on the screen, width over height: 4:3 as a
       television showed it (the default), 16:9, or 0 - the window's own
       shape, filled. Letterboxed or pillarboxed in the window otherwise. */
    virtual void SetAspect(float aspect) { (void)aspect; }
    /* Anti-aliasing: the picture shown as drawn (the default); its edges
       smoothed (FXAA, or SMAA's three passes) before it is scaled to the
       window; or, drawn larger than shown (supersampling), averaged down to
       the shown size rather than scaled. */
    enum class AntiAliasing { kOff, kFxaa, kDownsample, kSmaa };
    virtual void SetAntiAliasing(AntiAliasing mode) { (void)mode; }
    /* The window's shape in the screen's pixels, width over height (0 when
       not known). */
    virtual float WindowAspect() const { return 0.0f; }
    /* A panel over the picture, at the window's top left: BGRA pixels
       (opaque), rows top-down; none when empty. */
    virtual void SetOverlay(std::vector<std::uint32_t> pixels, std::uint32_t width, std::uint32_t height) {
        (void)pixels, (void)width, (void)height;
    }
    /* The overlay at the top right (a badge: a game's few words) instead of
       the top left (a panel); kept until set again. */
    virtual void SetOverlayRight(bool right) { (void)right; }
    /* The overlay in the window's middle (the PC settings panel), not its corner. */
    virtual void SetOverlayCentred(bool centred) { (void)centred; }
    /* A reticle in the picture's middle (a first-person game's dot), under the
       overlay: BGRA pixels, rows top-down - those with alpha 0 not drawn (the
       rest copied, not blended); none when empty. At most 64 x 64. */
    virtual void SetReticle(std::vector<std::uint32_t> pixels, std::uint32_t width, std::uint32_t height) {
        (void)pixels, (void)width, (void)height;
    }
    /* Small pictures over the picture (names over heads), at the window's own resolution, under the reticle: for the next
       PresentImage, PresentImageAt or HoldImage alone, which shows them with its image. Each is 0xAARRGGBB, rows top-down,
       the colours multiplied by the alpha, a pixel of it one of the window's; `x` and `y` say where the middle of its
       lower edge is, as shares of the picture shown (0 to 1). At most kLabels, kLabelPixels in all. */
    struct Label {
        std::shared_ptr<const std::vector<std::uint32_t>> pixels;
        std::uint32_t width = 0, height = 0;
        float x = 0, y = 0, alpha = 1;
    };
    static constexpr std::size_t kLabels = 8, kLabelPixels = 4096 * 1024;
    virtual void SetLabels(std::vector<Label> labels) { (void)labels; }
    /* A page of the caller's own over every picture shown from now on, filling the picture's place: 0xAARRGGBB, rows
       top-down, any size; `over`: the picture is seen through it (the colours multiplied by the alpha), else it hides the
       picture. `light` 0 to 1: how much of it is there (a fade: over black, or over the picture). Sent to the GPU only
       when `made` is another. No pixels: none. False where the display cannot (the caller puts them together itself). */
    struct Page {
        std::shared_ptr<const std::vector<std::uint32_t>> pixels;
        std::uint32_t width = 0, height = 0;
        std::uint64_t made = 0;
        float light = 1.0f;
        bool over = false;
    };
    virtual bool SetPage(const Page& page) { return !page.pixels; }
    /* The page alone (one that hides the picture), now. False: as Present. */
    virtual bool PresentPage() { return true; }
    virtual std::uint32_t PixelWidth() const { return 0; }
    /* What is shown beside the picture - overlay, reticle, shape, smoothing, the window's size - as a number: another one,
       and the same picture must be shown again. 0: not known. */
    virtual std::uint64_t Beside() const { return 0; }
    /* The mouse for a panel over the game (its own clicks: not the game's
       TakeMouse) - the pointer in the window's pixels, the buttons gone down
       and the wheel turned since the last call. */
    struct PanelMouse {
        bool over = false;
        float px = 0.0f, py = 0.0f;
        std::uint32_t held = 0, pressed = 0;
        float wheel = 0.0f;
        bool moved = false;
    };
    virtual bool TakePanelMouse(PanelMouse* state) { (void)state; return false; }
    /* The window's title (taken up by the window's own thread, in Pump). */
    virtual void SetTitle(const std::string& title) { (void)title; }
    /* The window placed (applied at the next Pump): its client area at x, y
       on the desktop, w x h pixels, framed or borderless - a split screen's
       half. Out of fullscreen first. */
    virtual void SetPlacement(int x, int y, int w, int h, bool borderless) { (void)x, (void)y, (void)w, (void)h, (void)borderless; }
    /* The usable area (the taskbar left out) of the screen the window is on. */
    virtual bool DesktopArea(int* x, int* y, int* w, int* h) const { (void)x, (void)y, (void)w, (void)h; return false; }
    /* The window brought to the front, the keyboard's (at the next Pump). */
    virtual void Raise() {}
    /* F12, or L3 with R3 on a controller, since the last call: a capture asked for. */
    virtual bool TakeCapture() { return false; }
    /* Whether L3 with R3 asks for one (F12 always does). */
    virtual void SetPadCapture(bool on) { (void)on; }
    /* Tab since the last call: the texture pack turned on or off. */
    virtual bool TakeTexturePackToggle() { return false; }
    /* The files dropped on the window since the last call (paths, UTF-8). */
    virtual std::vector<std::string> TakeDroppedFiles() { return {}; }
    /* F1 since the last call: the FPS counter turned on or off. */
    virtual bool TakeFpsToggle() { return false; }

    /* Whether the window has the keyboard, and whether a key is down - by SDL
       scancode (SDL_SCANCODE_*), which names keys by position. */
    virtual bool Focused() const = 0;
    virtual bool KeyDown(int scancode) const = 0;
    /* Whether the window is minimised (nothing of it shown). */
    virtual bool Minimized() const { return false; }

    /* The first game controller, as a DualShock 2 reads: false when none is
       plugged in. */
    struct PadState {
        std::uint16_t buttons = 0;      // bit n: DualShock 2 input n held (libpad's order:
                                        // Select L3 R3 Start Up Right Down Left L2 R2 L1 R1
                                        // Triangle Circle Cross Square)
        std::uint8_t sticks[4] = {0x80, 0x80, 0x80, 0x80};   // right X, Y, left X, Y; 0x80 centred
        std::uint8_t l2 = 0, r2 = 0;    // the triggers' travel, 0-255
        std::uint8_t family = 0;        // whose it is (its buttons' names): ControllerFamily
    };
    enum ControllerFamily : std::uint8_t { kOtherController, kPlayStationController, kXboxController };
    virtual bool Pad(PadState* state) const { (void)state; return false; }
    /* Every controller plugged in, in the order they were (SDL's id, the
       name it gives, its family) - and one's own state by its id: false when
       it is gone. */
    struct ControllerInfo {
        std::uint32_t id = 0;
        std::string name;
        std::uint8_t family = 0;
        std::string path;       // its device's path: the same in every process (a split screen's copies)
    };
    virtual std::vector<ControllerInfo> Controllers() const { return {}; }
    virtual bool PadOf(std::uint32_t id, PadState* state) const { (void)id, (void)state; return false; }
    /* A key or a button that went down reads as down until this is called,
       though it was let go meanwhile: a press between two of the game's
       frames, when a slow PC loses some, is in the next one's report. */
    virtual void PressesRead() {}
    /* A test's: a controller of its own, and a button (an SDL_GamepadButton)
       pressed and let go between two frames. */
    virtual void TestTap(int button, int with = -1) { (void)button, (void)with; }
    /* The controller's motors, 0-65535 each (the low-frequency, large one;
       the high-frequency, small one), until set again - 0, 0 stops them.
       Taken up by the window's own thread (Pump). SetRumble sets every
       controller's, SetRumbleOf one's. */
    virtual void SetRumble(std::uint16_t large, std::uint16_t small) { (void)large, (void)small; }
    virtual void SetRumbleOf(std::uint32_t id, std::uint16_t large, std::uint16_t small) {
        (void)id, (void)large, (void)small;
    }
    /* The controllers SetTriggerEffects is for: none named, every one. */
    virtual void SetTriggerTargets(std::vector<std::uint32_t> ids) { (void)ids; }
    /* A controller's adaptive triggers (a DualSense's; others have none):
       off, a resistance from `start` (0-255 of the travel) of `force`
       (0-255), or a vibration from `start` of `force` at `frequency` (Hz);
       or by zones, the travel in ten: each zone's resistance (kZones), or
       each zone's vibration at `frequency` (kZoneVibration), 0 none to 8 -
       until set again. Taken up by the window's own thread (Pump), and
       again when a controller is plugged in. */
    struct TriggerEffect {
        enum Kind : std::uint8_t { kOff, kResistance, kVibration, kZones, kZoneVibration } kind = kOff;
        std::uint8_t start = 0, force = 0, frequency = 0;
        std::uint8_t zones[10] = {};
        bool operator==(const TriggerEffect& o) const {
            if (kind != o.kind || start != o.start || force != o.force || frequency != o.frequency) return false;
            for (int i = 0; i < 10; ++i)
                if (zones[i] != o.zones[i]) return false;
            return true;
        }
    };
    virtual void SetTriggerEffects(TriggerEffect left, TriggerEffect right) { (void)left, (void)right; }
    /* The controller left as it was found, at once (the game is ending):
       its motors stopped, its triggers' effects off. */
    virtual void ReleaseController() {}

    /* The mouse over the window, in the picture's terms: x and y from 0 to 1
       across the game's picture as it is shown (inside its letterbox; outside
       it they go past 0 or 1). `held` the buttons down (bit 0 left, 1 middle,
       2 right), `pressed` those that went down since the last call, `wheel`
       the notches turned since (up positive), `moved` whether it moved. */
    struct MouseState {
        bool over = false;              // the pointer is in the window
        float x = 0.0f, y = 0.0f;
        std::uint32_t held = 0, pressed = 0;
        float wheel = 0.0f;
        bool moved = false;
        float dx = 0.0f, dy = 0.0f;     // its moves since the last TakeMouse, in pixels (captured too)
    };
    virtual bool TakeMouse(MouseState* state) { (void)state; return false; }
    /* The mouse captured: hidden, held in the window, only its moves read
       (a game's mouse look) - at the next Pump; let go while the window has
       not the focus. */
    virtual void SetMouseCaptured(bool on) { (void)on; }
    /* The game's own mouse pointer: RGBA pixels (rows top-down), the point
       that clicks at (hot_x, hot_y); scaled with the window. Shown while
       ShowGameCursor(true) - otherwise the system's (hidden in fullscreen). */
    virtual void SetCursorArt(std::vector<std::uint32_t> rgba, std::uint32_t width, std::uint32_t height,
                              std::uint32_t hot_x, std::uint32_t hot_y) {
        (void)rgba, (void)width, (void)height, (void)hot_x, (void)hot_y;
    }
    virtual void ShowGameCursor(bool on) { (void)on; }
    /* No pointer over the window at all (the game's nor the system's) while set. */
    virtual void HidePointer(bool hidden) { (void)hidden; }

    /* Told each picture PresentImageAt was given: shown (when it was due, when
       it was), or dropped unshown (shown_ns 0) - on the presenting thread. */
    using PresentObserver = std::function<void(std::uint64_t due_ns, std::uint64_t shown_ns, bool dropped)>;
    virtual void SetPresentObserver(PresentObserver observer) { (void)observer; }
    /* Told the time of every present, paced or not (on the presenting
       thread; set before the first). */
    using ShownObserver = std::function<void(std::uint64_t shown_ns)>;
    virtual void SetShownObserver(ShownObserver observer) { (void)observer; }
    /* Told when each picture's GPU work was done - all drawn before its
       present, and the present's own copy: from then the screen's next
       refresh can show it - with the tag SetPresentTag gave it (the host:
       its blank), on a thread of the display's own. A present untagged (0)
       is not told. Set before the first. */
    using GpuDoneObserver = std::function<void(std::uint64_t tag, std::uint64_t done_ns)>;
    virtual void SetGpuDoneObserver(GpuDoneObserver observer) { (void)observer; }
    /* The tag of the next present (PresentImage, on the thread that makes it). */
    virtual void SetPresentTag(std::uint64_t tag) { (void)tag; }

    /* The GPU and driver, for the report. */
    virtual std::string Describe() const = 0;

    /* The window's device as a Gpu, for a GsRenderer to draw with: one
       Vulkan instance and device for both (owned by the display). */
    virtual class Gpu* SharedGpu() = 0;
};

/* A window with a Vulkan swapchain; null, with `error` saying why, when there is
   no Vulkan device or window to be had. */
/* The next window opens hidden, until its Show (a game whose first start has
   a window of its own up meanwhile). */
void OpenHidden(bool hidden);
std::unique_ptr<Display> CreateVulkanDisplay(const char* title, int width, int height, std::string* error);
/* A window drawn with Direct3D 11 (Windows; feature level 11_0): its device
   a Gpu of Api::kD3D11 (SharedGpu). Null, with `error`, when there is none. */
std::unique_ptr<Display> CreateD3D11Display(const char* title, int width, int height, std::string* error);
/* A window drawn with SDL's own 2D renderer (OpenGL, or its software one):
   the last resort, without a GPU for the GS (SharedGpu null; Present's
   pixels only). Null, with `error`, when SDL has no window or renderer. */
std::unique_ptr<Display> CreateSdlDisplay(const char* title, int width, int height, std::string* error);

/* On-screen controls (a touch screen's: Android's activity draws them, over
   the picture) as one more controller, a DualShock 2's: its state as they
   hold it, and whether they are shown - listed among the controllers
   (Controllers, id kTouchPadId, PlayStation marks) only then. */
/* Whether a window reads the PC's controllers (the default). A scripted
   run's does not: a controller the player is using for something else would
   press in it. Before the window opens. */
void UseControllers(bool use);

constexpr std::uint32_t kTouchPadId = 0x7F000001u;
void SetTouchPad(const Display::PadState& state);
void ShowTouchPad(bool shown);
bool TouchPadShown();
/* Whether the app came back from the background in the last three seconds, said once (Android: the run stood still
   meanwhile). */
bool TakeCameBack();

}  // namespace ps2gpu

#endif  /* PS2GPU_DISPLAY_H */
