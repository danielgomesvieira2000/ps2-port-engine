/* SdlWindowDisplay: what every display backend shares - the SDL3 window, its
   events, the keyboard, controllers (rumble, a DualSense's triggers), the
   mouse and the game's pointer, fullscreen, the screen's refresh and its
   measured blanks, the title and the overlay's pixels. A backend (Vulkan,
   Direct3D 11) adds the picture: its device, swapchain and presents. */

#ifndef PS2GPU_WINDOW_DISPLAY_H
#define PS2GPU_WINDOW_DISPLAY_H

#include "ps2gpu/display.h"
#include "ps2gpu/vblank_fit.h"

#include <SDL3/SDL.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace ps2gpu {

/* The screen's vertical blanks (RefreshTiming): a thread waits on each of
   the window's screen's (DXGI's WaitForVBlank) and puts its time into the
   fit. Shared with the thread, which the display leaves to end by itself (a
   wait on a screen gone to sleep may not come back soon). */
struct VblankWatch {
    std::mutex lock;
    VblankFit fit;
    std::atomic<bool> stop{false};
    std::atomic<float> nominal_hz{0.0f};        // the mode's refresh (Pump's)
};

std::uint64_t SteadyNs();

class SdlWindowDisplay : public Display {
public:
    ~SdlWindowDisplay() override;
    bool Pump() override;
    void SetFullscreen(bool on) override;
    void Show() override;
    bool Fullscreen() const override;
    bool TakeCapture() override {
        const bool asked = capture_;
        capture_ = false;
        return asked;
    }
    void SetPadCapture(bool on) override { pad_capture_ = on; }
    bool TakeTexturePackToggle() override {
        const bool asked = texture_pack_;
        texture_pack_ = false;
        return asked;
    }
    std::vector<std::string> TakeDroppedFiles() override {
        std::vector<std::string> files;
        files.swap(dropped_);
        return files;
    }
    bool TakeFpsToggle() override {
        const bool asked = fps_toggle_;
        fps_toggle_ = false;
        return asked;
    }
    void SetAspect(float aspect) override { aspect_.store(aspect); }
    void SetAntiAliasing(AntiAliasing mode) override { anti_aliasing_.store(int(mode)); }
    void SetOverlay(std::vector<std::uint32_t> pixels, std::uint32_t width, std::uint32_t height) override {
        std::lock_guard<std::mutex> hold(overlay_lock_);
        overlay_ = std::move(pixels);
        overlay_width_ = width;
        overlay_height_ = height;
        ++overlay_generation_;
    }
    std::uint64_t Beside() const override {
        std::uint64_t all = 0xCBF29CE484222325ull;
        const auto add = [&all](std::uint64_t one) { all = (all ^ one) * 0x100000001B3ull; };
        {
            std::lock_guard<std::mutex> hold(overlay_lock_);
            add(overlay_generation_), add(reticle_generation_);
            if (page_.pixels) add(page_.made), add(std::uint64_t(page_.light * 256.0f) << 1 | std::uint64_t(page_.over));
        }
        add(overlay_right_.load() | overlay_centred_.load() << 1), add(std::uint64_t(anti_aliasing_.load()));
        add(std::uint64_t(aspect_.load() * 4096.0f)), add(PixelWidth()), add(PixelHeight());
        return all | 1;
    }
    void SetOverlayRight(bool right) override { overlay_right_.store(right); }
    void SetOverlayCentred(bool centred) override { overlay_centred_.store(centred); }
    void SetReticle(std::vector<std::uint32_t> pixels, std::uint32_t width, std::uint32_t height) override {
        std::lock_guard<std::mutex> hold(overlay_lock_);
        if (width > 64 || height > 64 || pixels.size() < std::size_t(width) * height) pixels.clear();
        reticle_ = std::move(pixels);
        reticle_width_ = reticle_.empty() ? 0 : width;
        reticle_height_ = reticle_.empty() ? 0 : height;
        ++reticle_generation_;
    }
    void SetLabels(std::vector<Label> labels) override {
        std::lock_guard<std::mutex> hold(overlay_lock_);
        labels_.clear();
        std::size_t pixels = 0;
        for (Label& l : labels) {
            const std::size_t own = std::size_t(l.width) * l.height;
            if (!own || !l.pixels || l.pixels->size() < own || l.alpha <= 0.0f) continue;
            if (labels_.size() >= kLabels || pixels + own > kLabelPixels) {
                static bool told = false;
                if (!std::exchange(told, true))
                    std::fprintf(stderr, "[display] a label of %u x %u left out: %zu there, of %zu pixels\n", unsigned(l.width),
                                 unsigned(l.height), labels_.size(), pixels);
                break;
            }
            pixels += own;
            labels_.push_back(std::move(l));
        }
    }
    bool SetPage(const Page& page) override {
        std::lock_guard<std::mutex> hold(overlay_lock_);
        const bool can = !page.pixels || (!page_failed_ && page.width && page.height &&
                                          page.pixels->size() >= std::size_t(page.width) * page.height);
        page_ = can ? page : Page{};
        return can;
    }
    std::uint32_t PixelWidth() const override {
        int w = 0, h = 0;
        if (!window_ || !SDL_GetWindowSizeInPixels(window_, &w, &h)) return 0;
        return std::uint32_t(w > 0 ? w : 0);
    }
    bool TakePanelMouse(PanelMouse* state) override {
        std::lock_guard<std::mutex> hold(mouse_lock_);
        *state = panel_mouse_;
        panel_mouse_.pressed = 0;
        panel_mouse_.wheel = 0.0f;
        panel_mouse_.moved = false;
        return window_ != nullptr;
    }
    void SetTitle(const std::string& title) override {
        std::lock_guard<std::mutex> hold(title_lock_);
        title_ = title;
        title_changed_ = true;
    }
    void SetPlacement(int x, int y, int w, int h, bool borderless) override {
        std::lock_guard<std::mutex> hold(placement_lock_);
        placement_ = {x, y, w, h, borderless, true};
    }
    bool DesktopArea(int* x, int* y, int* w, int* h) const override {
        std::lock_guard<std::mutex> hold(placement_lock_);
        if (desktop_[2] <= 0) return false;
        *x = desktop_[0], *y = desktop_[1], *w = desktop_[2], *h = desktop_[3];
        return true;
    }
    void Raise() override { raise_ = true; }
    void SetMouseCaptured(bool on) override { capture_mouse_ = on; }
    float WindowAspect() const override {
        int w = 0, h = 0;
        if (!window_ || !SDL_GetWindowSizeInPixels(window_, &w, &h) || w <= 0 || h <= 0) return 0.0f;
        return float(w) / float(h);
    }
    std::uint32_t PixelHeight() const override {
        int w = 0, h = 0;
        if (!window_ || !SDL_GetWindowSizeInPixels(window_, &w, &h)) return 0;
        return std::uint32_t(h > 0 ? h : 0);
    }
    float RefreshRate() const override { return refresh_hz_.load(std::memory_order_relaxed); }
    bool RefreshTiming(double* period_ns, std::uint64_t* blank_ns) const override;
    void SetKeepRefresh(bool keep) override {
        if (keep_refresh_ == keep) return;
        keep_refresh_ = keep;
        if (Fullscreen()) SetFullscreen(true);
    }
    bool Focused() const override;
    bool KeyDown(int scancode) const override;
    bool Minimized() const override {
        return window_ && (SDL_GetWindowFlags(window_) & SDL_WINDOW_MINIMIZED) != 0;
    }
    bool Pad(PadState* state) const override;
    bool PadOf(std::uint32_t id, PadState* state) const override;
    void PressesRead() override { presses_read_.store(true); }
    void TestTap(int button, int with) override;
    std::vector<ControllerInfo> Controllers() const override;
    void SetRumble(std::uint16_t large, std::uint16_t small) override {
        std::lock_guard<std::mutex> hold(pads_lock_);
        for (Gamepad& g : pads_) g.rumble = std::uint32_t(large) << 16 | small;
    }
    void SetRumbleOf(std::uint32_t id, std::uint16_t large, std::uint16_t small) override {
        std::lock_guard<std::mutex> hold(pads_lock_);
        for (Gamepad& g : pads_)
            if (g.id == id) g.rumble = std::uint32_t(large) << 16 | small;
    }
    void SetTriggerEffects(TriggerEffect left, TriggerEffect right) override {
        std::lock_guard<std::mutex> hold(triggers_lock_);
        triggers_[0] = left;
        triggers_[1] = right;
    }
    void SetTriggerTargets(std::vector<std::uint32_t> ids) override {
        std::lock_guard<std::mutex> hold(triggers_lock_);
        trigger_targets_ = std::move(ids);
    }
    void ReleaseController() override;
    bool TakeMouse(MouseState* state) override {
        std::lock_guard<std::mutex> hold(mouse_lock_);
        *state = mouse_;
        mouse_.pressed = 0;
        mouse_.wheel = 0.0f;
        mouse_.dx = mouse_.dy = 0.0f;
        mouse_.moved = false;
        return true;
    }
    void SetCursorArt(std::vector<std::uint32_t> rgba, std::uint32_t width, std::uint32_t height,
                      std::uint32_t hot_x, std::uint32_t hot_y) override {
        std::lock_guard<std::mutex> hold(mouse_lock_);
        cursor_art_ = std::move(rgba);
        cursor_width_ = width;
        cursor_height_ = height;
        cursor_hot_x_ = hot_x;
        cursor_hot_y_ = hot_y;
        cursor_size_ = 0;                   // made again at the window's size
    }
    void ShowGameCursor(bool on) override { cursor_wanted_.store(on); }
    void HidePointer(bool hidden) override { pointer_hidden_.store(hidden); }
    std::string error() const {
        std::lock_guard<std::mutex> hold(error_lock_);
        return error_;
    }

protected:
    /* SDL, its controllers and the window (`graphics`: SDL_WINDOW_VULKAN, or
       none for a backend that takes the window's handle), and the thread
       watching the screen's blanks. False, with error_ set, when there is
       none. */
    bool OpenWindow(const char* title, int width, int height, SDL_WindowFlags graphics);
    /* The picture's place in the window, in pixels, as a present put it (the
       mouse's position over the picture, the pointer's size). */
    void SetShownRect(std::int32_t x0, std::int32_t y0, std::int32_t w, std::int32_t h) {
        shown_x0_.store(x0);
        shown_y0_.store(y0);
        shown_w_.store(w);
        shown_h_.store(h);
    }

    SDL_Window* window_ = nullptr;
    struct Placement {
        int x = 0, y = 0, w = 0, h = 0;
        bool borderless = false, pending = false;
    };
    mutable std::mutex placement_lock_;
    Placement placement_;
    int desktop_[4] = {0, 0, 0, 0};         // the usable area, Pump's (DesktopArea)
    unsigned desktop_age_ = 0;
    std::atomic<bool> raise_{false};
    std::atomic<bool> capture_mouse_{false};
    bool mouse_captured_ = false;           // as SDL has it (Pump's)
    void ApplyPlacement();
    std::string describe_, error_;
    mutable std::mutex error_lock_;
    /* What failed last: said by the renderer's thread and the present's. */
    void SetError(std::string what) {
        std::lock_guard<std::mutex> hold(error_lock_);
        error_ = std::move(what);
    }
    // Set by Pump (the main thread), read where pictures are presented (the
    // GS thread, when it presents): the window closed, or its swapchain to be
    // made again (its size, fullscreen, its present mode).
    std::atomic<bool> closed_{false}, stale_{false};
    std::atomic<bool> surface_gone_{false};     // its surface is to be made again (Android: the app was in the background)
    bool keep_refresh_ = false;                 // SetKeepRefresh's
    std::atomic<float> aspect_{4.0f / 3.0f};
    std::atomic<int> anti_aliasing_{int(AntiAliasing::kOff)};
    // SetOverlay's panel, copied by the backend's present.
    mutable std::mutex overlay_lock_;
    std::vector<std::uint32_t> overlay_;
    std::uint32_t overlay_width_ = 0, overlay_height_ = 0;
    std::uint64_t overlay_generation_ = 1;      // a SetOverlay's
    std::atomic<bool> overlay_right_{false};    // SetOverlayRight's: the top right
    std::atomic<bool> overlay_centred_{false};  // SetOverlayCentred's: the middle
    std::vector<std::uint32_t> reticle_;        // SetReticle's (overlay_lock_)
    std::uint32_t reticle_width_ = 0, reticle_height_ = 0;
    std::uint64_t reticle_generation_ = 1;
    std::vector<Label> labels_;                 // SetLabels', the next image's (overlay_lock_)
    std::vector<Label> TakeLabels() {
        std::lock_guard<std::mutex> hold(overlay_lock_);
        return std::exchange(labels_, {});
    }
    Page page_;                                 // SetPage's (overlay_lock_)
    bool page_failed_ = std::getenv("PS2HOST_NO_PAGE") != nullptr;     // it could not be made: no page is taken any more (the switch: a test of that)
    Page PageNow() {
        std::lock_guard<std::mutex> hold(overlay_lock_);
        return page_;
    }
    void PageFailed() {
        std::lock_guard<std::mutex> hold(overlay_lock_);
        if (!std::exchange(page_failed_, true)) std::fprintf(stderr, "[display] no page over the picture: put together by the processor\n");
        page_ = {};
    }
    PanelMouse panel_mouse_;                    // TakePanelMouse's (mouse_lock_)
    std::shared_ptr<VblankWatch> vblank_watch_;     // RefreshTiming's (null: no such thread)
    std::atomic<std::int32_t> shown_x0_{0}, shown_y0_{0}, shown_w_{1}, shown_h_{1};

private:
    std::vector<std::string> dropped_;
    bool capture_ = false, texture_pack_ = false, fps_toggle_ = false;
    bool pad_capture_ = true;               // SetPadCapture
    std::mutex title_lock_;
    std::string title_;
    bool title_changed_ = false;
    std::atomic<float> refresh_hz_{0.0f};       // Pump's
    unsigned refresh_looks_ = 0;
    // Every controller plugged in, in the order they were: opened and closed
    // by the window's thread (Pump), read from the EE's - under pads_lock_.
    struct Gamepad {
        SDL_Gamepad* pad = nullptr;
        std::uint32_t id = 0;
        std::uint32_t rumble = 0;           // as wanted: large << 16 | small
        std::uint32_t rumble_sent = 0;
        std::uint64_t rumble_renewed = 0;   // when SDL was last told (ms): its rumble lasts a while
        bool triggers_unsent = true;        // (plugged in since they were sent)
        TriggerEffect triggers_sent[2];
        std::uint16_t tapped = 0;           // went down since the last PressesRead (PadState's bits)
    };
    std::atomic<bool> presses_read_{false};
    std::atomic<bool> tapped_keys_[512] = {};
    SDL_Joystick* test_pad_ = nullptr;      // TestTap's
    int test_held_[2] = {};                 // ...two buttons held, and until when (SDL's ticks; 0: none)
    std::atomic<std::uint64_t> test_until_{0};
    mutable std::mutex pads_lock_;
    std::vector<Gamepad> pads_;
    std::vector<std::uint32_t> trigger_targets_;        // SetTriggerTargets: none, every controller
    const Gamepad* FindPad(std::uint32_t id) const {
        for (const Gamepad& g : pads_)
            if (g.id == id) return &g;
        return nullptr;
    }
    std::mutex triggers_lock_;
    TriggerEffect triggers_[2];                         // left, right: wanted
    void SendTriggers(SDL_Gamepad* pad, const TriggerEffect& left, const TriggerEffect& right);
    // The mouse (TakeMouse), from the window's events.
    std::mutex mouse_lock_;
    MouseState mouse_;
    float mouse_px_ = 0.0f, mouse_py_ = 0.0f;   // the pointer, in the window's pixels
    void MouseAt(float x, float y);
    // The game's pointer: its art, and the cursor made from it at a size.
    std::vector<std::uint32_t> cursor_art_;
    std::uint32_t cursor_width_ = 0, cursor_height_ = 0, cursor_hot_x_ = 0, cursor_hot_y_ = 0;
    std::uint32_t cursor_size_ = 0;
    SDL_Cursor* cursor_ = nullptr;
    std::atomic<bool> cursor_wanted_{false};
    std::atomic<bool> pointer_hidden_{false};
    int cursor_showing_ = -1;               // what the window shows: -1 not yet set, 0 the system's, 1 the game's, 2 none
    bool fullscreen_cursor_stale_ = false;
    void UpdateCursor();
};

}  // namespace ps2gpu

#endif  /* PS2GPU_WINDOW_DISPLAY_H */
