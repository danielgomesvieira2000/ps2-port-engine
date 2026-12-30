/*
 * The port's window (--window): the GS's displayed picture, every vertical
 * blank, scaled to the window, and the keyboard the controller reads.
 *
 * With the GPU display built in (PS2HOST_VULKAN, engine/gpu) the window is an
 * SDL3 window presenting through Vulkan, or Direct3D 11 where there is no
 * Vulkan 1.2 device (or the "renderer" setting asks for it: auto, vulkan,
 * d3d11; PS2HOST_RENDERER overrides it); without either, a plain Win32 window
 * drawn with GDI. Each is pumped on the host's thread at each frame
 * (FrameDone).
 */

#include "ps2host/phone_log.h"
#include "ps2host/latency.h"
#include "ps2host/platform.h"
#include "stb_easy_font.h"      // the overlay's text where there is no GDI; the loading screen's
#ifndef _WIN32
#include "fiber.h"              // OnThreadStack
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <functional>
#include <vector>

#include "ps2host/first_start.h"
#include "ps2host/gs.h"
#include "ps2host/timeline.h"
#include "ps2host/run.h"
#include "ps2host/settings.h"
#include "ps2host/texture_pack.h"

#ifdef PS2HOST_VULKAN
#include <SDL3/SDL_messagebox.h>
#include <SDL3/SDL_scancode.h>

#include "ps2gpu/display.h"
#include "ps2gpu/gs_renderer.h"     // PipelineWarmProgress
#endif

namespace ps2host {

#ifdef PS2HOST_VULKAN
// Fullscreen keeps the screen's own mode (borderless) unless the player asks
// for "exclusive" (the "fullscreen_mode" setting): a mode 60 divides evenly,
// taken by switching the screen - a black flicker, and lost on a click on
// another screen. Always the screen's own for DISPLAY's frame rate and VRR.
static bool KeepRefresh(bool display_rate) {
    return display_rate || SettingOn("vrr") || Setting("fullscreen_mode", "borderless") != "exclusive";
}
#endif

std::atomic<std::uint64_t> g_left_out_ns{0};      // PictureLeftOut's
std::atomic<std::uint64_t> g_late_pictures{0};    // LatePictures

namespace {

#ifdef _WIN32
HWND g_window = nullptr;        // GDI's window, without a Vulkan display
#else
void* g_window = nullptr;       // (none: Vulkan's display or nothing)
#endif
bool g_closed = false;

#ifdef PS2HOST_VULKAN
std::unique_ptr<ps2gpu::Display> g_display;
std::function<void(const std::string&)> g_file_drop;       // SetFileDropHandler's
std::mutex g_notice_lock;
std::string g_notice_words;                                 // ShowWindowNotice's, not yet shown
int g_notice_seconds = 0;

bool TakeNotice(std::string* words, std::chrono::steady_clock::time_point* until) {
    std::lock_guard<std::mutex> hold(g_notice_lock);
    if (g_notice_words.empty()) return false;
    *until = std::chrono::steady_clock::now() + std::chrono::seconds(g_notice_seconds);
    words->swap(g_notice_words);
    g_notice_words.clear();
    return true;
}
std::thread::id g_window_thread;                    // the one that opened it, and pumps it
std::atomic<std::int64_t> g_answered_ns{0};         // when it last looked at its events
std::atomic<unsigned long> g_window_tid{0};         // (its thread, Windows' id: the freeze watch's)
bool g_pipelines_behind = false;    // the first start went on before its pipelines were all made

// The keys the controller reads, as Win32 virtual keys, by position.
/* A Win32 virtual key as SDL's scancode: the key in that place on a US
   keyboard (SDL names keys by place). The punctuation's virtual keys are a
   US layout's. */
int Scancode(int key) {
    switch (key) {
        case VK_BACK: return SDL_SCANCODE_BACKSPACE;
        case VK_TAB: return SDL_SCANCODE_TAB;
        case VK_RETURN: return SDL_SCANCODE_RETURN;
        case VK_ESCAPE: return SDL_SCANCODE_ESCAPE;      // the PC settings panel's
        case VK_SPACE: return SDL_SCANCODE_SPACE;
        case VK_UP: return SDL_SCANCODE_UP;
        case VK_DOWN: return SDL_SCANCODE_DOWN;
        case VK_LEFT: return SDL_SCANCODE_LEFT;
        case VK_RIGHT: return SDL_SCANCODE_RIGHT;
        case VK_PRIOR: return SDL_SCANCODE_PAGEUP;
        case VK_NEXT: return SDL_SCANCODE_PAGEDOWN;
        case VK_HOME: return SDL_SCANCODE_HOME;
        case VK_END: return SDL_SCANCODE_END;
        case VK_INSERT: return SDL_SCANCODE_INSERT;
        case VK_DELETE: return SDL_SCANCODE_DELETE;
        case VK_CAPITAL: return SDL_SCANCODE_CAPSLOCK;
        case VK_LSHIFT: return SDL_SCANCODE_LSHIFT;
        case VK_RSHIFT: return SDL_SCANCODE_RSHIFT;
        case VK_LCONTROL: return SDL_SCANCODE_LCTRL;
        case VK_RCONTROL: return SDL_SCANCODE_RCTRL;
        case VK_LMENU: return SDL_SCANCODE_LALT;
        case VK_RMENU: return SDL_SCANCODE_RALT;
        case VK_NUMPAD0: return SDL_SCANCODE_KP_0;
        case VK_DECIMAL: return SDL_SCANCODE_KP_PERIOD;
        case VK_ADD: return SDL_SCANCODE_KP_PLUS;
        case VK_SUBTRACT: return SDL_SCANCODE_KP_MINUS;
        case VK_MULTIPLY: return SDL_SCANCODE_KP_MULTIPLY;
        case VK_DIVIDE: return SDL_SCANCODE_KP_DIVIDE;
        case VK_OEM_1: return SDL_SCANCODE_SEMICOLON;
        case VK_OEM_PLUS: return SDL_SCANCODE_EQUALS;
        case VK_OEM_COMMA: return SDL_SCANCODE_COMMA;
        case VK_OEM_MINUS: return SDL_SCANCODE_MINUS;
        case VK_OEM_PERIOD: return SDL_SCANCODE_PERIOD;
        case VK_OEM_2: return SDL_SCANCODE_SLASH;
        case VK_OEM_3: return SDL_SCANCODE_GRAVE;
        case VK_OEM_4: return SDL_SCANCODE_LEFTBRACKET;
        case VK_OEM_5: return SDL_SCANCODE_BACKSLASH;
        case VK_OEM_6: return SDL_SCANCODE_RIGHTBRACKET;
        case VK_OEM_7: return SDL_SCANCODE_APOSTROPHE;
        default: break;
    }
    if (key >= VK_F1 && key <= VK_F12) return SDL_SCANCODE_F1 + (key - VK_F1);
    if (key >= 'A' && key <= 'Z') return SDL_SCANCODE_A + (key - 'A');
    if (key >= '1' && key <= '9') return SDL_SCANCODE_1 + (key - '1');
    if (key == '0') return SDL_SCANCODE_0;
    if (key >= VK_NUMPAD1 && key <= VK_NUMPAD9) return SDL_SCANCODE_KP_1 + (key - VK_NUMPAD1);
    return -1;
}
#endif

#ifdef _WIN32
LRESULT CALLBACK WindowProc(HWND window, UINT message, WPARAM w, LPARAM l) {
    switch (message) {
        case WM_CLOSE:
            g_closed = true;
            DestroyWindow(window);
            return 0;
        case WM_DESTROY:
            g_window = nullptr;
            return 0;
        default:
            return DefWindowProcW(window, message, w, l);
    }
}

bool OpenGdiWindow(const wchar_t* title, int width, int height) {
    WNDCLASSW wc = {};
    wc.lpfnWndProc = WindowProc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = L"ps2host";
    RegisterClassW(&wc);
    RECT r = {0, 0, width, height};
    AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
    g_window = CreateWindowW(L"ps2host", title, WS_OVERLAPPEDWINDOW | WS_VISIBLE, CW_USEDEFAULT,
                             CW_USEDEFAULT, r.right - r.left, r.bottom - r.top, nullptr, nullptr,
                             wc.hInstance, nullptr);
    return g_window != nullptr;
}

void PresentGdi() {
    MSG message;
    while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
        TranslateMessage(&message);
        DispatchMessageW(&message);
    }
    if (!g_window) return;
    std::vector<u32> pixels;
    u32 w = 0, h = 0;
    if (!gs::TheGs().Picture(&pixels, &w, &h)) return;
    BITMAPINFO info = {};
    info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth = LONG(w);
    info.bmiHeader.biHeight = -LONG(h);                 // top-down rows
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    info.bmiHeader.biCompression = BI_RGB;
    RECT client;
    GetClientRect(g_window, &client);
    HDC dc = GetDC(g_window);
    SetStretchBltMode(dc, HALFTONE);
    StretchDIBits(dc, 0, 0, client.right, client.bottom, 0, 0, LONG(w), LONG(h), pixels.data(), &info,
                  DIB_RGB_COLORS, SRCCOPY);
    ReleaseDC(g_window, dc);
}
#else
bool OpenGdiWindow(const wchar_t*, int, int) { return false; }
void PresentGdi() {}
#endif

#ifdef PS2HOST_VULKAN
/* The "antialiasing" setting as the display takes it: supersampling's
   pictures (drawn larger, SupersamplingFactor) averaged down. */
ps2gpu::Display::AntiAliasing DisplayAntiAliasing(const std::string& mode) {
    using AA = ps2gpu::Display::AntiAliasing;
    return mode == "fxaa"                        ? AA::kFxaa
           : mode == "smaa"                      ? AA::kSmaa
           : mode == "ssaa2" || mode == "ssaa4" ? AA::kDownsample
                                                 : AA::kOff;
}
#endif

/* The "aspect" setting as the display takes it: "4:3" (the default), "16:9",
   any other "W:H" (21:9, 32:9: an ultrawide screen's), or "auto" (0, the
   window's own shape). */
float SettingAspect() {
    const std::string aspect = Setting("aspect", "4:3");
    if (aspect == "auto") return 0.0f;
    float width = 0.0f, height = 0.0f;
    if (std::sscanf(aspect.c_str(), "%f:%f", &width, &height) == 2 && width > 0.0f && height > 0.0f) {
        const float shape = width / height;
        if (shape >= 1.0f && shape <= 4.0f) return shape;
    }
    return 4.0f / 3.0f;
}

}  // namespace

std::string g_title;                // the window's title as opened (SetWindowStatus adds to it)
void ApplyCursorArt();               // the game's pointer to a window opened after it was set

std::string& GameTitleText() {
    static std::string title;
    return title;
}

void SetGameTitle(const std::string& title) { GameTitleText() = title; }
const std::string& GameTitle() { return GameTitleText(); }

/* PS2HOST_REFRESH_LOG=1: every 600 pictures shown, the screen's refreshes
   they went to (each the first of its blanks after the picture was handed
   over, RefreshTiming's): pictures handed over in a refresh that already had
   one (a picture dropped, or shown a refresh late), refreshes none was handed
   over in (the one before shown twice - at the screen's own rate, a
   stutter), and the nearest a picture came to a blank (near one, a wake-up's
   error decides which refresh it goes to). */
void NoteRefreshes(std::uint64_t shown_ns) {
    static const bool on = std::getenv("PS2HOST_REFRESH_LOG") != nullptr;
    if (!on) return;
    double period = 0;
    u64 anchor = 0;
    if (!WindowRefreshTiming(&period, &anchor)) return;
    static double last_blank = 0;               // the blank the last picture went to
    static unsigned shown = 0, doubled = 0, missed = 0;
    static double nearest = 1e18;
    const double since = double(shown_ns) - double(anchor);
    const double into = since - std::floor(since / period) * period;
    const double blank = double(shown_ns) + (period - into);
    nearest = std::min(nearest, std::min(into, period - into));
    if (last_blank > 0) {
        const long long apart = std::llround((blank - last_blank) / period);
        if (apart <= 0) ++doubled;
        else missed += unsigned(apart - 1);
    }
    last_blank = blank;
    if (++shown < 600) return;
    double locked_period = 0;
    u64 locked_anchor = 0;
    std::fprintf(stderr,
                 "[refresh] 600 pictures on a %.4f ms refresh: %u to a refresh that had one, %u refreshes without "
                 "one; nearest a blank %.2f ms; blanks %s\n",
                 period / 1e6, doubled, missed, nearest / 1e6,
                 RefreshLocked(&locked_period, &locked_anchor) ? "locked to the screen's" : "by the processor's clock");
    shown = doubled = missed = 0;
    nearest = 1e18;
}

/* Each picture's GPU work done (Display::SetGpuDoneObserver), `tag` its
   blank: the lead the locked blanks keep (SetRefreshLead) - the longest
   blank-to-done of the last two seconds, a millisecond and a tenth more,
   as the screen's refreshes go (a 9 ms picture at 144: 3 ms - done before
   the second refresh after its blank, never on one). Every picture then
   waits that long, the longest's time and the margin: taken only where that
   is a millisecond under what they wait with the blanks on the screen's
   (each to the refresh after it is done) - a 60 Hz screen's pictures done
   3 ms after their blank: 6 ms against 16.7. At 144 a 3x picture's 5.5 ms,
   now and then 8.5, is quicker on the refresh after: none. Not with frame pacing
   (FrameDue times its pictures: a lead would only move them); nor with
   PS2HOST_REFRESH_LEAD=0. With
   PS2HOST_REFRESH_LOG, each 600 pictures: blank to shown (the screen's next
   refresh after done), what a press waits for beyond the game. */
void NoteGpuDone(std::uint64_t tag, std::uint64_t done_ns) {
    latency::Note("done", done_ns, "%llu", (unsigned long long)tag);
    if (done_ns <= tag) return;
    double period = 0;
    u64 anchor = 0;
    if (!WindowRefreshTiming(&period, &anchor) || !(period > 0)) return;
    const u64 lag = done_ns - tag;
    struct Seen { u64 at, lag; };
    static std::vector<Seen> seen;              // the last two seconds'
    seen.push_back({done_ns, lag});
    std::size_t old = 0;
    while (old < seen.size() && seen[old].at + 2'000'000'000ull < done_ns) ++old;
    seen.erase(seen.begin(), seen.begin() + std::ptrdiff_t(old));
    u64 most = 0;
    double unled = 0;                           // waited on average with the blanks on the screen's
    for (const Seen& s : seen) {
        most = std::max(most, s.lag);
        unled += std::ceil(double(s.lag) / period) * period;
    }
    unled /= double(seen.size());
    const double led = double(most) * 1.1 + 1e6;   // waited by every picture with the lead
    static bool leading = false;
    leading = leading ? led < unled : led < unled - 1e6;
    const double lead = leading ? std::fmod(led, period) : 0.0;
    static const char* forced = std::getenv("PS2HOST_REFRESH_LEAD");     // (=0: none, to compare)
    const bool wanted = !(forced && forced[0] == '0') && !SettingOn("frame_pacing", FramePacingDefault());
    SetRefreshLead(wanted ? u64(lead) : 0);
    static const bool log = std::getenv("PS2HOST_REFRESH_LOG") != nullptr;
    if (!log) return;
    const double since = double(done_ns) - double(anchor);
    const double shown = double(done_ns) + (period - (since - std::floor(since / period) * period));
    static double sum = 0, longest = 0, lag_sum = 0;
    static unsigned n = 0;
    sum += shown - double(tag);
    longest = std::max(longest, shown - double(tag));
    lag_sum += double(lag);
    if (++n < 600) return;
    std::fprintf(stderr,
                 "[latency] 600 pictures: blank to shown %.2f ms (longest %.2f), blank to done on the GPU %.2f ms; "
                 "the blanks' lead %.2f ms\n",
                 sum / n / 1e6, longest / 1e6, lag_sum / n / 1e6, lead / 1e6);
    sum = longest = lag_sum = 0;
    n = 0;
}

namespace {
std::function<void(bool)> g_start_screen;       // SetStartScreen's: the first start's own window is up
}  // namespace

void SetStartScreen(std::function<void(bool)> end) { g_start_screen = std::move(end); }

void EndStartScreen(bool made) {
    if (!g_start_screen) return;
    const std::function<void(bool)> end = std::move(g_start_screen);
    g_start_screen = nullptr;
#ifdef PS2HOST_VULKAN
    // The game's window first, the other behind it gone then: nothing of the desktop between.
    if (g_display) {
        g_display->Show();
        if (SettingOn("fullscreen")) g_display->SetFullscreen(true);
    }
#endif
    end(made);
}

bool OpenWindow(const wchar_t* title, int width, int height) {
#ifdef PS2HOST_VULKAN
    std::string narrow;
    for (const wchar_t* p = title; *p; ++p) narrow += char(*p < 128 ? *p : '?');
    if (!GameTitle().empty()) narrow = GameTitle();
    g_title = narrow;
    // The backend: the setting's, else Vulkan, then Direct3D 11 (Windows),
    // then SDL's 2D renderer with the software GS (sdl: that one alone).
    std::string want = Setting("renderer", "auto");
    if (const char* forced = std::getenv("PS2HOST_RENDERER")) want = forced;
    // A scripted run (--virtual-time) takes only its own presses: not those
    // of a controller in use on the PC (PS2HOST_REAL_PADS=1: it reads them).
    ps2gpu::UseControllers(!VirtualClock() || std::getenv("PS2HOST_REAL_PADS") != nullptr);
    // (shown by EndStartScreen; PS2HOST_HIDDEN_WINDOW=1: by whoever tests it, out of the way of who uses the PC)
    ps2gpu::OpenHidden(bool(g_start_screen) || std::getenv("PS2HOST_HIDDEN_WINDOW") != nullptr);
    std::string error, why_not;
    const char* api = "Vulkan";
#if PS2HOST_NATIVE_ONLY
    // Vulkan, then Direct3D 11, or the one asked for before the other; then Direct3D on the processor. Nothing else draws here.
    // (PS2HOST_TEST_NO_CARD=vulkan,d3d11,processor: as on a PC without them, a test's)
    const char* const none = std::getenv("PS2HOST_TEST_NO_CARD");
    const auto there = [&](const char* what) { return !none || !std::strstr(none, what) || (error = "a test", false); };
    const auto vulkan = [&] {
        if (there("vulkan")) g_display = ps2gpu::CreateVulkanDisplay(narrow.c_str(), width, height, &error);
        if (!g_display) why_not += " (no Vulkan: " + error + ")";
    };
    if (want != "d3d11") vulkan();
#ifdef _WIN32
    for (const bool processor : {false, true}) {
        if (g_display) break;
        ps2gpu::SetD3D11OnProcessor(processor);
        if (there(processor ? "processor" : "d3d11")) g_display = ps2gpu::CreateD3D11Display(narrow.c_str(), width, height, &error);
        api = processor ? "Direct3D 11 on the processor" : "Direct3D 11";
        if (!g_display) why_not += std::string(" (no ") + api + ": " + error + ")";
        if (!g_display && !processor && want == "d3d11") api = "Vulkan", vulkan();
    }
#endif
    if (!g_display) {
        Note("window", "window: nothing to draw with" + why_not);
        return false;
    }
#else
    if (want != "d3d11" && want != "sdl") g_display = ps2gpu::CreateVulkanDisplay(narrow.c_str(), width, height, &error);
#ifdef _WIN32
    if (!g_display && want != "vulkan" && want != "sdl") {
        if (want != "d3d11") why_not = " (no Vulkan display: " + error + ")";
        g_display = ps2gpu::CreateD3D11Display(narrow.c_str(), width, height, &error);
        api = "Direct3D 11";
    }
#endif
    if (!g_display && want != "vulkan" && want != "d3d11") {
        if (want != "sdl") why_not += " (no GPU display: " + error + ")";
        g_display = ps2gpu::CreateSdlDisplay(narrow.c_str(), width, height, &error);
        api = "SDL";
    }
#endif
    if (g_display) {
        g_window_thread = std::this_thread::get_id();
#ifdef _WIN32
        g_window_tid = GetCurrentThreadId();
        // No ghost window ("not responding", its title greyed) for a moment
        // the game waits on the GPU: a game's own stall is not a hang.
        DisableProcessWindowsGhosting();
#endif
        Note("window", std::string("window: ") + api + " on " + g_display->Describe() + why_not);
        g_display->SetVrr(SettingOn("vrr"));
        g_display->SetGpuBoost(SettingOn("gpu_boost", true));      // (the GPU's clocks kept up)
        g_display->SetKeepRefresh(KeepRefresh(Setting("frame_rate", "60") == "display"));
        if (SettingOn("fullscreen") && !g_start_screen) g_display->SetFullscreen(true);
        ApplyCursorArt();
        g_display->SetPresentObserver([](std::uint64_t due_ns, std::uint64_t shown_ns, bool dropped) {
            // Shown on the display's own thread (its lane named so); dropped
            // on the thread handing it a newer one.
            thread_local bool named = false;
            if (!dropped && !named) {
                timeline::NameThread("present");
                named = true;
            }
            latency::Note(dropped ? "dropped" : "shown", shown_ns, "%llu", (unsigned long long)due_ns);
            if (!dropped) FrameShown(due_ns, shown_ns);
            if (dropped) timeline::Dropped(due_ns);
            else timeline::Presented(due_ns, shown_ns);
            // A picture dropped, or shown more than a period and a half
            // after the one before (the one before shown again meanwhile).
            static std::uint64_t last_shown = 0;
            if (dropped) {
                g_late_pictures.fetch_add(1, std::memory_order_relaxed);
            } else {
                // (one left out, being the one shown already, was there on time)
                const std::uint64_t there = std::max(last_shown, std::min(shown_ns, g_left_out_ns.load(std::memory_order_relaxed)));
                if (last_shown && shown_ns - there > BlankPeriodNs() * 3 / 2)
                    g_late_pictures.fetch_add(1, std::memory_order_relaxed);
                last_shown = shown_ns;
            }
        });
        if (std::getenv("PS2HOST_REFRESH_LOG")) g_display->SetShownObserver(NoteRefreshes);
        g_display->SetGpuDoneObserver(NoteGpuDone);
        if (SettingOn("vsync")) g_display->SetVsync(true);
        g_display->SetAspect(SettingAspect());
        g_display->SetAntiAliasing(DisplayAntiAliasing(Setting("antialiasing", "off")));
        return true;
    }
    Note("window", "window: no GPU display (" + error + ")" + why_not + "; drawing with GDI");
#endif
    return OpenGdiWindow(title, width, height);
}

void SayToPlayer(const std::string& text, bool error) {
    std::fprintf(stderr, "[host] said to the player: %s\n", text.c_str());
    if (VirtualClock() || std::getenv("PS2HOST_HIDDEN_WINDOW")) return;     // (a test's: no one to answer)
#ifdef PS2HOST_VULKAN
    const std::string title = GameTitle().empty() ? "PS2 port" : GameTitle();
    SDL_ShowSimpleMessageBox(error ? SDL_MESSAGEBOX_ERROR : SDL_MESSAGEBOX_INFORMATION, title.c_str(), text.c_str(), nullptr);
#endif
}

bool WindowOpen() {
#ifdef PS2HOST_VULKAN
    if (g_display) return !g_closed;
#endif
    return g_window != nullptr;
}

bool WindowFocused() {
#ifdef PS2HOST_VULKAN
    if (g_display) return g_display->Focused();
#endif
#ifdef _WIN32
    return g_window && GetForegroundWindow() == g_window;
#else
    return false;
#endif
}

bool TakeCameBack() {
#ifdef PS2HOST_VULKAN
    return ps2gpu::TakeCameBack();
#else
    return false;
#endif
}

bool WindowMinimized() {
#ifdef PS2HOST_VULKAN
    if (g_display) return g_display->Minimized();
#endif
#ifdef _WIN32
    return g_window && IsIconic(g_window);
#else
    return false;
#endif
}

bool WindowClosed() { return g_closed; }

// A game's own EXIT GAME: as if the window had been closed.
void QuitGame() { g_closed = true; }

bool HostKeyDown(int key) {
    // --key: a run with scripted keys sees those alone - not whatever the
    // person at the PC types meanwhile (read with the window behind).
    if (KeysScripted()) return ScriptedKeyDown(key);
#ifdef PS2HOST_VULKAN
    if (g_display) return g_display->KeyDown(Scancode(key));
#endif
#ifdef _WIN32
    return (GetAsyncKeyState(key) & 0x8000) != 0;
#else
    return false;
#endif
}

void HostTriggerEffects(const HostTriggerEffect& left, const HostTriggerEffect& right) {
#ifdef PS2HOST_VULKAN
    if (g_display) {
        auto effect = [](const HostTriggerEffect& e) {
            ps2gpu::Display::TriggerEffect t;
            t.kind = ps2gpu::Display::TriggerEffect::Kind(e.kind);
            t.start = e.start;
            t.force = e.force;
            t.frequency = e.frequency;
            for (int i = 0; i < 10; ++i) t.zones[i] = e.zones[i];
            return t;
        };
        g_display->SetTriggerEffects(effect(left), effect(right));
    }
#else
    (void)left, (void)right;
#endif
}

void ReleaseController() {
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->ReleaseController();
#endif
}

void HostRumble(u8 large, u8 small) {
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->SetRumble(u16(large * 257), u16(small * 257));
#else
    (void)large, (void)small;
#endif
}

#ifdef PS2HOST_VULKAN
// What came with a move taken by itself (TakeHostMouseMove), for the next TakeHostMouse.
ps2gpu::Display::MouseState g_mouse_waits;
#endif

void TakeHostMouseMove(float* dx, float* dy, u32* pressed) {
#ifdef PS2HOST_VULKAN
    ps2gpu::Display::MouseState m;
    if (!g_display || !g_display->TakeMouse(&m)) return;
    *dx += m.dx, *dy += m.dy;
    if (pressed) *pressed |= u32(m.pressed);
    g_mouse_waits.pressed |= m.pressed;
    g_mouse_waits.wheel += m.wheel;
    g_mouse_waits.moved |= m.moved;
#else
    (void)dx, (void)dy, (void)pressed;
#endif
}

bool TakeHostMouse(HostMouseState* state) {
    if (ScriptedMouse(state)) return true;      // --mouse
#ifdef PS2HOST_VULKAN
    ps2gpu::Display::MouseState m;
    if (g_display && g_display->TakeMouse(&m)) {
        m.pressed |= g_mouse_waits.pressed;
        m.wheel += g_mouse_waits.wheel;
        m.moved |= g_mouse_waits.moved;
        g_mouse_waits = {};
        state->over = m.over;
        state->x = m.x;
        state->y = m.y;
        state->held = m.held;
        state->pressed = m.pressed;
        state->wheel = m.wheel;
        state->moved = m.moved;
        state->dx = m.dx;
        state->dy = m.dy;
        return true;
    }
#endif
    (void)state;
    return false;
}

// The game's pointer (SetHostCursor), kept for a window opened after it is set.
struct CursorArt {
    std::vector<u32> rgba;
    u32 width = 0, height = 0, hot_x = 0, hot_y = 0;
};
CursorArt& TheCursorArt() {
    static CursorArt art;
    return art;
}

void ApplyCursorArt() {
#ifdef PS2HOST_VULKAN
    const CursorArt& a = TheCursorArt();
    if (g_display && !a.rgba.empty())
        g_display->SetCursorArt(std::vector<std::uint32_t>(a.rgba.begin(), a.rgba.end()), a.width, a.height,
                                a.hot_x, a.hot_y);
#endif
}

void SetHostCursor(const u32* rgba, u32 width, u32 height, u32 hot_x, u32 hot_y) {
    TheCursorArt() = CursorArt{std::vector<u32>(rgba, rgba + std::size_t(width) * height), width, height, hot_x, hot_y};
    ApplyCursorArt();
}

void ShowHostCursor(bool on) {
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->ShowGameCursor(on);
#else
    (void)on;
#endif
}

void HideHostPointer(bool hidden) {
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->HidePointer(hidden);
#else
    (void)hidden;
#endif
}

#ifdef PS2HOST_VULKAN
namespace {
ControllerFamily Family(std::uint8_t family) {
    return family == ps2gpu::Display::kPlayStationController ? ControllerFamily::kPlayStation
           : family == ps2gpu::Display::kXboxController      ? ControllerFamily::kXbox
                                                             : ControllerFamily::kOther;
}
void Convert(const ps2gpu::Display::PadState& pad, HostPadState* state) {
    state->buttons = pad.buttons;
    for (int i = 0; i < 4; ++i) state->sticks[i] = pad.sticks[i];
    state->l2 = pad.l2;
    state->r2 = pad.r2;
    state->family = Family(pad.family);
}
}  // namespace
#endif

bool HostPad(HostPadState* state) {
#ifdef PS2HOST_VULKAN
    ps2gpu::Display::PadState pad;
    if (g_display && g_display->Pad(&pad)) {
        Convert(pad, state);
        return true;
    }
#endif
    (void)state;
    return false;   // the GDI window has none
}

std::vector<HostDevice> WindowControllers() {
    std::vector<HostDevice> list;
#ifdef PS2HOST_VULKAN
    if (g_display)
        for (const auto& c : g_display->Controllers()) list.push_back({c.id, c.name, Family(c.family), c.path});
#endif
    return list;
}

void SetWindowPlacement(int x, int y, int w, int h, bool borderless) {
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->SetPlacement(x, y, w, h, borderless);
#endif
    (void)x, (void)y, (void)w, (void)h, (void)borderless;
}

bool WindowDesktopArea(int* x, int* y, int* w, int* h) {
#ifdef PS2HOST_VULKAN
    if (g_display) return g_display->DesktopArea(x, y, w, h);
#endif
    (void)x, (void)y, (void)w, (void)h;
    return false;
}

void SetMouseCaptured(bool on) {
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->SetMouseCaptured(on);
#endif
    (void)on;
}

void RaiseWindow() {
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->Raise();
#endif
}

void WindowPressesRead(u64 frame) {
#ifdef PS2HOST_VULKAN
    if (!g_display) return;
    g_display->PressesRead();
    /* A test's: PS2HOST_TEST_TAPS=BUTTON[+BUTTON]@FRAME,... - a controller of its own in the window, its buttons (SDL's
       numbers: 0 Cross, 1 Circle, 6 Start, 7 L3, 8 R3; two of them together, held an eighth of a second) pressed and let go. */
    static std::multimap<u64, std::pair<int, int>> taps = [] {
        std::multimap<u64, std::pair<int, int>> all;
        const char* at = std::getenv("PS2HOST_TEST_TAPS");
        int button, used;
        unsigned long long when;
        int with;
        while (at && *at) {
            if (std::sscanf(at, "%d+%d@%llu%n", &with, &button, &when, &used) == 3) all.emplace(when, std::pair(button, with));
            else if (std::sscanf(at, "%d@%llu%n", &button, &when, &used) == 2) all.emplace(when, std::pair(button, -1));
            else break;
            at += used + (at[used] == ',');
        }
        return all;
    }();
    static bool there = false;
    if (!taps.empty() && !there) there = true, g_display->TestTap(-1);
    while (!taps.empty() && taps.begin()->first <= frame) g_display->TestTap(taps.begin()->second.first, taps.begin()->second.second), taps.erase(taps.begin());
#else
    (void)frame;
#endif
}

bool WindowControllerPad(u32 id, HostPadState* state) {
#ifdef PS2HOST_VULKAN
    ps2gpu::Display::PadState pad;
    if (g_display && g_display->PadOf(id, &pad)) {
        Convert(pad, state);
        return true;
    }
#endif
    (void)id, (void)state;
    return false;
}

void HostRumbleOf(u32 id, u8 large, u8 small) {
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->SetRumbleOf(id, u16(large * 257), u16(small * 257));
#else
    (void)id, (void)large, (void)small;
#endif
}

void HostTriggerTargets(const std::vector<u32>& ids) {
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->SetTriggerTargets(std::vector<std::uint32_t>(ids.begin(), ids.end()));
#else
    (void)ids;
#endif
}

namespace {
// --gpu-show: where the window's picture comes from instead of the software GS.
std::function<bool(std::vector<u32>*, u32*, u32*)> g_picture_source;
}  // namespace

#ifdef PS2HOST_VULKAN
ps2gpu::Gpu* WindowGpu() { return g_display ? g_display->SharedGpu() : nullptr; }
// A window that shows pixels alone (SDL's 2D renderer: no GPU display to be had).
bool WindowPixelsOnly() { return g_display && !g_display->SharedGpu(); }
#endif

void SetPictureSource(std::function<bool(std::vector<u32>*, u32*, u32*)> source) {
    g_picture_source = std::move(source);
}

namespace {
void RefreshOverlay(bool force = false);      // the overlay's lines and the FPS counter's, drawn
}  // namespace

// Alt+Enter changes fullscreen in the display's Pump: saved as the setting.
void KeepFullscreenSetting() {
#ifdef PS2HOST_VULKAN
    static int last = -1;
    const int now = g_display && g_display->Fullscreen() ? 1 : 0;
    if (last >= 0 && now != last) SetSettingOn("fullscreen", now != 0);
    last = now;
#endif
}

#ifdef PS2HOST_VULKAN
/* The display's events (SDL's, which on Android call into Java) on the
   thread's own stack, not an EE fiber's. */
static bool PumpDisplay() {
#ifdef _WIN32
    return g_display->Pump();
#else
    bool open = true;
    OnThreadStack([](void* p) { *static_cast<bool*>(p) = g_display->Pump(); }, &open);
    return open;
#endif
}
#endif

namespace {
std::int64_t NowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
}  // namespace

void KeepWindowAnswering() {
#if defined(PS2HOST_VULKAN) && defined(_WIN32)
    if (!g_display || std::this_thread::get_id() != g_window_thread) return;
    const std::int64_t now = NowNs();
    if (now - g_answered_ns.load(std::memory_order_relaxed) < 250'000'000) return;
    g_answered_ns.store(now, std::memory_order_relaxed);
    // (Looked at, not taken: Windows counts the window as answering; its
    // events wait for the next PumpWindow.)
    MSG msg;
    PeekMessageW(&msg, nullptr, 0, 0, PM_NOREMOVE);
#endif
}

std::int64_t WindowAnsweredNs() {
#ifdef PS2HOST_VULKAN
    return g_display ? g_answered_ns.load(std::memory_order_relaxed) : 0;
#else
    return 0;
#endif
}

unsigned long WindowThreadId() {
#ifdef PS2HOST_VULKAN
    return g_window_tid.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}

namespace {
/* PS2HOST_TEST_HANG=AFTER:FOR (run.h): the window's thread asleep FOR
   seconds, once, AFTER seconds after its first pump. */
void TestHang() {
    static const char* v = std::getenv("PS2HOST_TEST_HANG");
    if (!v) return;
    static const double after = std::atof(v), length = std::strchr(v, ':') ? std::atof(std::strchr(v, ':') + 1) : 0.0;
    static const auto began = std::chrono::steady_clock::now();
    static bool done = false;
    if (done || std::chrono::steady_clock::now() - began < std::chrono::duration<double>(after)) return;
    done = true;
    std::fprintf(stderr, "[test] the window's thread stops answering for %.0f s\n", length);
    std::this_thread::sleep_for(std::chrono::duration<double>(length));
    std::fprintf(stderr, "[test] the window's thread answers again\n");
}
}  // namespace

namespace { std::atomic<bool> g_pad_capture{true}; }
void SetPadCapture(bool on) { g_pad_capture = on; }

bool PumpWindow() {
#ifdef PS2HOST_VULKAN
    if (g_display) {
        TestHang();
        g_answered_ns.store(NowNs(), std::memory_order_relaxed);
        if (!PumpDisplay()) g_closed = true;
        KeepFullscreenSetting();
        g_display->SetPadCapture(g_pad_capture.load(std::memory_order_relaxed));
        if (g_display->TakeCapture()) RequestCapture();
        UpdatePcMenu();                     // F9: the PC settings panel (pc_menu.cpp)
        // F1: the FPS counter on or off; its figure redrawn twice a second.
        static std::chrono::steady_clock::time_point fps_drawn{};
        const auto now = std::chrono::steady_clock::now();
        if (g_display->TakeFpsToggle()) {
            SetSettingOn("fps_counter", !SettingOn("fps_counter", false));
            RefreshOverlay();
            fps_drawn = now;
        } else if (now - fps_drawn >= std::chrono::milliseconds(500)) {
            RefreshOverlay();
            fps_drawn = now;
        }
        // Tab: the texture pack on or off, said on the screen for two seconds.
        static std::chrono::steady_clock::time_point notice_until{};
        static bool notice = false;
        for (const std::string& file : g_display->TakeDroppedFiles())
            if (g_file_drop) g_file_drop(file);
        if (std::string words; TakeNotice(&words, &notice_until)) {
            SetWindowOverlay({words});
            notice = true;
        }
        if (g_display->TakeTexturePackToggle() && texture_pack::Count()) {
            const bool on = !texture_pack::Enabled();
            texture_pack::SetEnabled(on);
            SetSettingOn("texture_pack", on);
            SetWindowOverlay({on ? "TEXTURE PACK ON  (Tab)" : "TEXTURE PACK OFF  (Tab)"});
            notice = true;
            notice_until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        }
        if (notice && std::chrono::steady_clock::now() >= notice_until) {
            notice = false;
            if (!PcMenuOpen()) SetWindowOverlay({});
        }
        // A first start that went on before all its pipelines were made
        // (WaitForGpuPipelines' limit): said on the screen until the rest are
        // (a stutter meanwhile is why), its count redrawn twice a second.
        static std::chrono::steady_clock::time_point behind_drawn{};
        if (g_pipelines_behind && !notice && !PcMenuOpen() && now - behind_drawn >= std::chrono::milliseconds(500)) {
            behind_drawn = now;
            std::size_t made = 0, total = 0;
            if (ps2gpu::PipelineWarmProgress(&made, &total)) {
                char line[64];
                std::snprintf(line, sizeof line, "PREPARING GRAPHICS  %zu of %zu", made, total);
                SetWindowOverlay({line});
            } else {
                g_pipelines_behind = false;
                SetWindowOverlay({});
                std::fprintf(stderr, "[window] first start: all %zu GPU pipelines made\n", total);
            }
        }
        return !g_closed;
    }
#endif
    if (g_window) PresentGdi();
    return !g_closed;                  // a game's EXIT GAME (QuitGame) with no window too
}

void SetWindowFullscreen(bool on) {
    SetSettingOn("fullscreen", on);
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->SetFullscreen(on);
#endif
}

bool g_panel_shown = false;      // SetWindowPanel's picture is the overlay (RefreshOverlay leaves it)

namespace {

std::vector<std::string> g_overlay_lines;      // SetWindowOverlay's: the panel's, a notice's
std::string g_badge;                            // SetWindowBadge's: a few words at the top right
constexpr char kYellow = '\x01';                // a line in yellow, the mark not drawn (the badge's)

// Draws the lines as the window's overlay (none when empty).
void DrawOverlay(const std::vector<std::string>& lines) {
#ifdef PS2HOST_VULKAN
    if (!g_display) return;
    if (lines.empty()) {
        g_display->SetOverlay({}, 0, 0);
        return;
    }
    // Text as Windows draws it, sized to the window (a 1080-line screen:
    // 22-pixel lines), white on a dark panel; a line starting with '>' in
    // yellow (the one chosen).
    const std::uint32_t screen = std::max(480u, g_display->PixelHeight());
#ifdef __ANDROID__
    const int line = std::max(14, int(screen / 30));      // (a phone: a small screen)
#else
    const int line = std::max(14, int(screen / 48));
#endif
#ifdef _WIN32
    HDC dc = CreateCompatibleDC(nullptr);
    HFONT font = CreateFontA(-(line - 4), 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, ANSI_CHARSET, OUT_DEFAULT_PRECIS,
                             CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, FIXED_PITCH | FF_MODERN, "Consolas");
    HGDIOBJ old_font = SelectObject(dc, font);
    int width = 0;
    for (const std::string& text : lines) {
        SIZE size{};
        const int bare = !text.empty() && text[0] == kYellow ? 1 : 0;
        GetTextExtentPoint32A(dc, text.c_str() + bare, int(text.size()) - bare, &size);
        width = std::max(width, int(size.cx));
    }
    width = std::min(1280, width + line);
    const int height = std::min(720, int(lines.size()) * line + line / 2);
    BITMAPINFO info{};
    info.bmiHeader.biSize = sizeof info.bmiHeader;
    info.bmiHeader.biWidth = width;
    info.bmiHeader.biHeight = -height;
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    info.bmiHeader.biCompression = BI_RGB;
    void* bits = nullptr;
    HBITMAP bitmap = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
    std::vector<std::uint32_t> pixels;
    if (bitmap && bits) {
        HGDIOBJ old_bitmap = SelectObject(dc, bitmap);
        const RECT all{0, 0, width, height};
        HBRUSH panel = CreateSolidBrush(RGB(16, 20, 32));
        FillRect(dc, &all, panel);
        DeleteObject(panel);
        SetBkMode(dc, TRANSPARENT);
        for (std::size_t i = 0; i < lines.size(); ++i) {
            const bool chosen = !lines[i].empty() && (lines[i][0] == '>' || lines[i][0] == kYellow);
            const bool bare = !lines[i].empty() && lines[i][0] == kYellow;     // (its mark not drawn)
            SetTextColor(dc, chosen ? RGB(255, 210, 60) : i == 0 ? RGB(120, 190, 255) : RGB(235, 235, 235));
            TextOutA(dc, line / 2, int(i) * line + line / 4, lines[i].c_str() + (bare ? 1 : 0),
                     int(lines[i].size()) - (bare ? 1 : 0));
        }
        GdiFlush();
        pixels.assign(static_cast<const std::uint32_t*>(bits), static_cast<const std::uint32_t*>(bits) + width * height);
        for (std::uint32_t& p : pixels) p |= 0xFF000000u;
        SelectObject(dc, old_bitmap);
        DeleteObject(bitmap);
    }
    SelectObject(dc, old_font);
    DeleteObject(font);
    DeleteDC(dc);
#else
    // stb_easy_font's strokes (each glyph quads on a 7-unit-tall cell),
    // scaled to the line and filled in.
    const int scale = std::max(1, (line - 4) / 9);
    int width = 0;
    for (const std::string& text : lines)
        width = std::max(width, stb_easy_font_width(const_cast<char*>(text.c_str())) * scale);
    width = std::min(1280, width + line);
    const int height = std::min(720, int(lines.size()) * line + line / 2);
    std::vector<std::uint32_t> pixels(std::size_t(width) * height, 0xFF101420u);    // RGB(16, 20, 32), as GDI leaves it
    std::vector<float> quads(4 * 1024 * 4);
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const bool bare = !lines[i].empty() && lines[i][0] == kYellow;     // (its mark not drawn)
        const bool chosen = bare || (!lines[i].empty() && lines[i][0] == '>');
        const std::uint32_t colour = chosen ? 0xFFFFD23Cu : i == 0 ? 0xFF78BEFFu : 0xFFEBEBEBu;  // (0xAARRGGBB, GDI's order)
        unsigned char unused[4] = {255, 255, 255, 255};
        const int n = stb_easy_font_print(0, 0, const_cast<char*>(lines[i].c_str()) + (bare ? 1 : 0), unused, quads.data(),
                                          int(quads.size() * sizeof(float)));
        const int x0 = line / 2, y0 = int(i) * line + line / 4 + 1;
        for (int q = 0; q < n; ++q) {
            const float* v = &quads[std::size_t(q) * 16];      // 4 vertices: x y z colour
            const int left = x0 + int(v[0] * scale), top = y0 + int(v[1] * scale);
            const int right = x0 + int(v[8] * scale), bottom = y0 + int(v[9] * scale);
            for (int y = std::max(0, top); y < std::min(height, bottom); ++y)
                for (int x = std::max(0, left); x < std::min(width, right); ++x)
                    pixels[std::size_t(y) * width + x] = colour;
        }
    }
#endif
    g_display->SetOverlay(std::move(pixels), std::uint32_t(width), std::uint32_t(height));
#else
    (void)lines;
#endif
}

// The FPS counter (F1, setting "fps_counter", off unless turned on): the
// pictures shown a second, a line under whatever else the overlay says.
void RefreshOverlay(bool force) {
    if (g_panel_shown) return;     // (the panel's picture over it)
    std::vector<std::string> lines = g_overlay_lines;
#ifdef PS2HOST_VULKAN
    if (g_display && SettingOn("fps_counter", false)) {
        const double fps = g_display->PresentsPerSecond();
        char text[32];
        if (fps > 0) std::snprintf(text, sizeof text, "FPS %.1f", fps);
        else std::snprintf(text, sizeof text, "FPS --");
        lines.push_back(text);
        // "fps_detail" (a phone's PERFORMANCE OVERLAY at FPS + CPU): which
        // part is busy - the one near 100% the limit.
#ifdef __ANDROID__
        constexpr bool kDetail = true;
#else
        constexpr bool kDetail = false;
#endif
        if (SettingOn("fps_detail", kDetail)) {
            const std::string load = HeavyThreadLoad();
            if (!load.empty()) lines.push_back(load);
            // The GPU's own time on the game's drawing (its timestamps): near
            // 100% it is the limit, not the processor.
            static std::uint64_t last_ns = 0;
            static auto last_at = std::chrono::steady_clock::now();
            const std::uint64_t busy = ps2gpu::GpuBusyNanoseconds();
            const auto now = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(now - last_at).count();
            if (last_ns && busy >= last_ns && seconds > 0) {
                char gpu[48];
                std::snprintf(gpu, sizeof gpu, "GPU %d%%", int(100.0 * double(busy - last_ns) / 1e9 / seconds + 0.5));
                lines.push_back(gpu);
            }
            last_ns = busy;
            last_at = now;
        }
#ifdef __ANDROID__
        if (const std::string phone = PhoneLine(); !phone.empty()) lines.push_back(phone);
#endif
    }
#endif
    // A badge (a game's few words, at the top right) when no panel is up;
    // the FPS counter goes under it there while it shows.
    const bool badge = g_overlay_lines.empty() && !g_badge.empty();
    if (badge) lines.insert(lines.begin(), std::string(1, kYellow) + g_badge);
    static std::vector<std::string> shown;
    static bool shown_right = false;
    if (!force && lines == shown && badge == shown_right) return;     // drawn again only when it changes
    shown = lines;
    shown_right = badge;
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->SetOverlayRight(badge);
#endif
    DrawOverlay(lines);
}

}  // namespace

void SetWindowPanel(std::vector<u32> pixels, u32 width, u32 height) {
#ifdef PS2HOST_VULKAN
    if (!g_display) return;
    if (pixels.empty()) {
        if (!g_panel_shown) return;
        g_panel_shown = false;
        g_display->SetOverlayCentred(false);
        g_display->SetOverlay({}, 0, 0);
        RefreshOverlay(true);
        return;
    }
    g_panel_shown = true;
    g_display->SetOverlayCentred(true);
    g_display->SetOverlayRight(false);
    g_display->SetOverlay(std::move(pixels), width, height);
#else
    (void)pixels, (void)width, (void)height;
#endif
}

void SetWindowReticle(std::vector<u32> pixels, u32 width, u32 height) {
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->SetReticle(std::vector<std::uint32_t>(pixels.begin(), pixels.end()), width, height);
#else
    (void)pixels, (void)width, (void)height;
#endif
}

bool WindowPixelSize(u32* width, u32* height) {
#ifdef PS2HOST_VULKAN
    if (g_display) {
        *width = g_display->PixelWidth();
        *height = g_display->PixelHeight();
        return *width && *height;
    }
#endif
    (void)width, (void)height;
    return false;
}

bool TakePanelMouse(PanelMouseState* state) {
    // --mouse in a run with a window: the panel's pointer too, its x and y
    // the window's fractions (a test of the panel's tabs and rows)
    HostMouseState scripted;
    u32 ww = 0, wh = 0;
    if (ScriptedMouse(&scripted) && WindowPixelSize(&ww, &wh)) {
        state->over = scripted.over;
        state->px = scripted.x * float(ww);
        state->py = scripted.y * float(wh);
        state->held = 0;
        state->pressed = scripted.pressed;
        state->wheel = scripted.wheel;
        state->moved = scripted.moved;
        return true;
    }
#ifdef PS2HOST_VULKAN
    ps2gpu::Display::PanelMouse m;
    if (g_display && g_display->TakePanelMouse(&m)) {
        state->over = m.over;
        state->px = m.px;
        state->py = m.py;
        state->held = m.held;
        state->pressed = m.pressed;
        state->wheel = m.wheel;
        state->moved = m.moved;
        return true;
    }
#endif
    (void)state;
    return false;
}

void SetWindowOverlay(const std::vector<std::string>& lines) {
    g_overlay_lines = lines;
    RefreshOverlay();
}

void SetFileDropHandler(std::function<void(const std::string&)> handler) {
#ifdef PS2HOST_VULKAN
    g_file_drop = std::move(handler);
#else
    (void)handler;
#endif
}

void ShowWindowNotice(const std::string& words, int seconds) {
#ifdef PS2HOST_VULKAN
    std::lock_guard<std::mutex> hold(g_notice_lock);
    g_notice_words = words;
    g_notice_seconds = seconds;
#else
    (void)words, (void)seconds;
#endif
}

void SetWindowBadge(const std::string& text) {
    if (text == g_badge) return;
    g_badge = text;
    RefreshOverlay();
}

void SetWindowStatus(const std::string& status) {
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->SetTitle(status.empty() ? g_title : g_title + "  -  " + status);
#else
    (void)status;
#endif
}

void SetWindowAspect(const std::string& aspect) {
    SetSetting("aspect", aspect);
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->SetAspect(SettingAspect());
#endif
}

void RunWindowAspect(const std::string& aspect) {
    RunSetting("aspect", aspect);
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->SetAspect(SettingAspect());
#endif
}

void SetWindowAntiAliasing(const std::string& mode) {
    SetSetting("antialiasing", mode);
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->SetAntiAliasing(DisplayAntiAliasing(mode));
#endif
}

u32 SupersamplingFactor() {
    const std::string mode = Setting("antialiasing", "off");
    return mode == "ssaa2" ? 2 : mode == "ssaa4" ? 4 : 1;
}

/* PS2HOST_TEST_PICTURE=<width>x<height>: the window's size for a run without one. */
static bool TestPicture(u32* width, u32* height) {
    static const char* const asked = std::getenv("PS2HOST_TEST_PICTURE");
    unsigned w = 0, h = 0;
    if (!asked || std::sscanf(asked, "%ux%u", &w, &h) != 2 || !w || !h) return false;
    *width = w, *height = h;
    return true;
}

bool ShownPixelSize(u32* width, u32* height) {
    u32 w = 0, h = 0;
    if (!WindowPixelSize(&w, &h) && !TestPicture(&w, &h)) return false;
    // (as the display places it: FinishPresent)
    if (const float aspect = SettingAspect(); aspect > 0.0f) {
        if (float(w) > float(h) * aspect) w = u32(float(h) * aspect + 0.5f);
        else h = u32(float(w) / aspect + 0.5f);
    }
    const u32 more = std::max(1u, std::min(SupersamplingFactor(), 8192u / std::max({w, h, 1u})));
    *width = w * more, *height = h * more;
    return w && h;
}

float PictureAspect() {
    const float aspect = SettingAspect();
    if (aspect > 0.0f) return aspect;
#ifdef PS2HOST_VULKAN
    if (g_display) {
        const float window = g_display->WindowAspect();
        if (window > 0.0f) return window;
    }
#endif
    u32 w = 0, h = 0;
    if (TestPicture(&w, &h)) return float(w) / float(h);
    return 4.0f / 3.0f;
}

void SetWindowVsync(bool on) {
    SetSettingOn("vsync", on);
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->SetVsync(on);
#endif
}

bool WindowVsync() {
#ifdef PS2HOST_VULKAN
    if (g_display) return g_display->Vsync();
#endif
    return SettingOn("vsync");
}

bool WindowFullscreen() {
#ifdef PS2HOST_VULKAN
    if (g_display) return g_display->Fullscreen();
#endif
    return SettingOn("fullscreen");
}

void SetWindowKeepRefresh(bool keep) {
#ifdef PS2HOST_VULKAN
    // (On a VRR screen, always: its own refresh is the most it can follow.)
    if (g_display) g_display->SetKeepRefresh(KeepRefresh(keep));
#endif
    (void)keep;
}

void SetWindowVrr(bool on) {
    SetSettingOn("vrr", on);
#ifdef PS2HOST_VULKAN
    if (g_display) {
        g_display->SetVrr(on);
        g_display->SetKeepRefresh(KeepRefresh(Setting("frame_rate", "60") == "display"));
    }
#endif
}

bool WindowVrr() { return SettingOn("vrr"); }

void SetWindowFullscreenMode(const std::string& mode) {
    SetSetting("fullscreen_mode", mode);
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->SetKeepRefresh(KeepRefresh(Setting("frame_rate", "60") == "display"));
#endif
}

void SetWindowGpuBoost(bool on) {
    SetSettingOn("gpu_boost", on);
#ifdef PS2HOST_VULKAN
    if (g_display) g_display->SetGpuBoost(on);
#endif
}

bool WindowGpuBoost() { return SettingOn("gpu_boost", true); }

bool WindowGpuBoosted() {
#ifdef PS2HOST_VULKAN
    if (g_display) return g_display->GpuBoosted();
#endif
    return false;
}

void PictureLeftOut(std::uint64_t due_ns) {
    g_left_out_ns.store(due_ns, std::memory_order_relaxed);
    FrameShown(due_ns, due_ns);
}
std::uint64_t LatePictures() { return g_late_pictures.load(std::memory_order_relaxed); }

float WindowRefreshRate() {
#ifdef PS2HOST_VULKAN
    if (g_display) return g_display->RefreshRate();
#endif
    return 0.0f;
}

bool WindowRefreshTiming(double* period_ns, u64* blank_ns) {
#ifdef PS2HOST_VULKAN
    std::uint64_t blank = 0;
    if (g_display && g_display->RefreshTiming(period_ns, &blank)) {
        *blank_ns = blank;
        return true;
    }
#endif
    (void)period_ns, (void)blank_ns;
    return false;
}

ps2gpu::Display* WindowDisplay() {
#ifdef PS2HOST_VULKAN
    return g_display.get();
#else
    return nullptr;
#endif
}

#ifdef PS2HOST_VULKAN
namespace {

/* `text` into a 640 x 448 picture (R in the low byte), centred on `y`
   (as if it were `centred_as`, when given), stb_easy_font's strokes `scale`
   times. */
void PictureText(std::vector<u32>& picture, const char* text, int y, int scale, u32 colour,
                 const char* centred_as = nullptr) {
    std::vector<float> quads(4 * 1024 * 4);
    unsigned char unused[4] = {255, 255, 255, 255};
    const int n = stb_easy_font_print(0, 0, const_cast<char*>(text), unused, quads.data(),
                                      int(quads.size() * sizeof(float)));
    const int x0 = (640 - stb_easy_font_width(const_cast<char*>(centred_as ? centred_as : text)) * scale) / 2;
    for (int q = 0; q < n; ++q) {
        const float* v = &quads[std::size_t(q) * 16];
        const int left = x0 + int(v[0] * scale), top = y + int(v[1] * scale);
        const int right = x0 + int(v[8] * scale), bottom = y + int(v[9] * scale);
        for (int py = std::max(0, top); py < std::min(448, bottom); ++py)
            for (int px = std::max(0, left); px < std::min(640, right); ++px) picture[std::size_t(py) * 640 + px] = colour;
    }
}

}  // namespace
#endif

/* A first start on a device (or after a new driver): the GPU's pipelines
   compiled before the game starts, a loading screen saying so meanwhile -
   a phone's driver takes seconds to a minute, which would otherwise be a
   black screen and then stutter. A start whose pipelines come from the
   cache is through before anything is shown. On a PC the wait is at most
   10 s, the rest made in the background as the game starts (the way
   before the screen: a driver with no cache of its own took long enough
   that players took the game for hung - issue #29); the log says how far
   it got every 2 s. PS2HOST_PIPELINE_WAIT_S: that limit (0: none).
   Since the native renderer (a cold NVIDIA driver: the whole shader's
   pipeline half a minute, the rest a minute or more on four workers) the
   screen is up while the renderer itself is made too (`preparing`, on
   another thread: the window answering, not "not responding"), and stays
   until all are made - two minutes at most: a pipeline made in the middle
   of the game froze it for seconds.
   With a first start's own window up (SetStartScreen) that one shows the
   progress, this one hidden and nothing drawn in it; after five minutes the
   game's window opens all the same and this screen goes on from there. */
void WaitForGpuPipelines(const std::atomic<bool>* preparing) {
#ifdef PS2HOST_VULKAN
    auto still_preparing = [&] { return preparing && preparing->load(); };
    if (!g_display) {
        while (still_preparing()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return;
    }
    const auto began = std::chrono::steady_clock::now();
    std::size_t made = 0, total = 0;
    bool shown = false;
    // PS2HOST_LOADING_HOLD=ms: the screen shown at once and kept that long (to see it).
    const char* hold_env = std::getenv("PS2HOST_LOADING_HOLD");
    const auto hold = std::chrono::milliseconds(hold_env ? std::atoi(hold_env) : 0);
#ifdef __ANDROID__
    int limit_s = 0;
#else
    int limit_s = 120;
#endif
    if (const char* limit = std::getenv("PS2HOST_PIPELINE_WAIT_S")) limit_s = std::atoi(limit);
    auto said = began;
    for (;;) {
        const bool warming = ps2gpu::PipelineWarmProgress(&made, &total);
        if (!warming && !still_preparing() && std::chrono::steady_clock::now() - began >= hold) break;
        const auto now = std::chrono::steady_clock::now();
        if (now - said >= std::chrono::seconds(2)) {
            said = now;
            std::fprintf(stderr, "[window] first start: %zu of %zu GPU pipelines made after %.0f s\n", made, total,
                         std::chrono::duration<double>(now - began).count());
            std::fflush(stderr);
        }
        if (g_start_screen) {
            const int start_s = std::getenv("PS2HOST_PIPELINE_WAIT_S") ? limit_s : 300;
            if (start_s <= 0 || now - began < std::chrono::seconds(start_s)) {
                g_answered_ns.store(NowNs(), std::memory_order_relaxed);
                g_display->Pump();
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            std::fprintf(stderr, "[window] first start: not built after %d s; the game's window opens\n", start_s);
            EndStartScreen(false);
        }
        if (limit_s > 0 && !still_preparing() && now - began >= std::chrono::seconds(limit_s) && now - began >= hold) {
            std::fprintf(stderr, "[window] first start: the game goes on after %d s, %zu of %zu GPU pipelines made "
                         "(the rest in the background)\n", limit_s, made, total);
            g_pipelines_behind = true;      // said on the screen until made (PumpWindow)
            break;
        }
        if (hold_env || now - began >= std::chrono::milliseconds(300)) {
            shown = true;
            std::vector<u32> picture(640 * 448, 0xFF201410u);         // a dark blue
            PictureText(picture, "PREPARING GRAPHICS", 150, 4, 0xFFFFFFFFu);
            PictureText(picture, "first start on this device only", 200, 2, 0xFFC0C0C0u);
            // The bar: made of total.
            const int bar_x = 120, bar_w = 400, bar_y = 250, bar_h = 14;
            const int filled = total ? int(std::int64_t(bar_w) * std::int64_t(made) / std::int64_t(total)) : 0;
            for (int y = bar_y; y < bar_y + bar_h; ++y)
                for (int x = bar_x; x < bar_x + bar_w; ++x) {
                    const bool edge = y == bar_y || y == bar_y + bar_h - 1 || x == bar_x || x == bar_x + bar_w - 1;
                    picture[std::size_t(y) * 640 + x] = edge ? 0xFFC0C0C0u : x - bar_x < filled ? 0xFF3C8CFFu : 0xFF302018u;
                }
            char count[64];
            std::snprintf(count, sizeof count, "%zu of %zu", made, total);
            PictureText(picture, count, 280, 2, 0xFFC0C0C0u);
            if (!g_display->Present(picture.data(), 640, 448) && !still_preparing()) break;
        }
        g_answered_ns.store(NowNs(), std::memory_order_relaxed);
        if (!g_display->Pump()) {
            g_closed = true;
            // (Closed while the renderer is still being made: nothing of the
            // game's begun, nothing to keep - gone at once, not after it.)
            if (still_preparing()) {
                std::fflush(nullptr);
                std::_Exit(0);
            }
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(shown ? 30 : 5));
    }
    if (g_start_screen) {
        std::fprintf(stderr, "[window] first start: %zu GPU pipelines made in %.1f s behind the first start's window\n",
                     total, std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count());
        // (None at all is a renderer that could not be made: not a game built.)
        EndStartScreen(total > 0 && made == total);
    }
    if (shown && made == total)
        std::fprintf(stderr, "[window] first start: %zu GPU pipelines made in %.1f s behind the loading screen\n", total,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count());
#endif
}

namespace {
std::mutex g_loading_mutex;
std::vector<std::string> g_loading_lines;      // SetLoadingScreen's
std::vector<u32> g_loading_picture;            // SetLoadingPicture's, 640 x 448
std::atomic<bool> g_loading_shown{false};
}  // namespace

namespace {
std::mutex g_movie_mutex;
CoverPicture g_cover;                       // SetMoviePicture's, letterboxed, or SetPagePicture's
u64 g_page_made = 0;

void SetCover(std::vector<u32> pixels, u32 width, u32 height, u32 light, bool over, bool live) {
    CoverPicture cover{std::make_shared<const std::vector<u32>>(std::move(pixels)), width, height, std::min(light, 256u), 0, over, live};
    {
        std::lock_guard<std::mutex> lock(g_movie_mutex);
        cover.made = ++g_page_made;
        std::swap(g_cover, cover);
    }                                       // (the one before let go here, not under the lock)
}

/* Its pixels as light as they are to be shown. */
void Lit(const CoverPicture& cover, std::vector<u32>* pixels) {
    *pixels = *cover.pixels;
    if (cover.light >= 256) return;
    for (u32& p : *pixels) {
        const u32 alpha = cover.over ? (p >> 24) * cover.light >> 8 : 255u;
        p = alpha << 24 | ((p & 0xFF00FFu) * cover.light >> 8 & 0xFF00FFu) | ((p & 0x00FF00u) * cover.light >> 8 & 0x00FF00u);
    }
}

/* Two colours, `part` of 256 of the second. */
inline u32 Between(u32 a, u32 b, u32 part) {
    const u32 rest = 256 - part;
    return (((a & 0xFF00FFu) * rest + (b & 0xFF00FFu) * part) >> 8 & 0xFF00FFu) |
           (((a & 0x00FF00u) * rest + (b & 0x00FF00u) * part) >> 8 & 0x00FF00u);
}
}  // namespace

void SetPagePicture(const std::vector<u32>& pixels, u32 width, u32 height, bool live, u32 light) {
    if (!width || !height || pixels.size() < std::size_t(width) * height) return ClearMoviePicture();
    SetCover(pixels, width, height, light, true, live);
}

void SetPageLight(u32 light) {
    std::lock_guard<std::mutex> lock(g_movie_mutex);
    g_cover.light = std::min(light, 256u);
}

u64 PictureMade() {
    std::lock_guard<std::mutex> lock(g_movie_mutex);
    return g_page_made;
}

CoverPicture CoverNow() {
    std::lock_guard<std::mutex> lock(g_movie_mutex);
    return g_cover;
}

bool PageShown(u64* made, bool* live) {
    std::lock_guard<std::mutex> lock(g_movie_mutex);
    if (made) *made = g_page_made << 9 | g_cover.light;
    if (live) *live = g_cover.live;
    return g_cover.pixels && g_cover.over;
}

bool PagePicture(std::vector<u32>* pixels, u32* width, u32* height) {
    const CoverPicture cover = CoverNow();
    if (!cover.pixels || !cover.over) return false;
    Lit(cover, pixels);
    *width = cover.width;
    *height = cover.height;
    return true;
}

void PageOverPicture(const std::vector<u32>& page, u32 page_w, u32 page_h, const std::vector<u32>& game, u32 game_w,
                     u32 game_h, std::vector<u32>* out) {
    out->resize(std::size_t(page_w) * page_h);
    const bool none = !game_w || !game_h || game.size() < std::size_t(game_w) * game_h;
    // Where each point is in the game's picture, in 256ths, between two of its points.
    const auto place = [](u32 i, u32 to, u32 from) {
        const long long at = ((2LL * i + 1) * from * 256 / to - 256) / 2;
        return u32(std::clamp<long long>(at, 0, (long long)(from - 1) * 256));
    };
    std::vector<u32> across(page_w), row(none ? 0 : game_w + 1);
    if (!none) for (u32 x = 0; x < page_w; ++x) across[x] = place(x, page_w, game_w);
    for (u32 y = 0; y < page_h; ++y) {
        if (!none) {
            const u32 at = place(y, page_h, game_h);
            const u32* above = &game[std::size_t(at >> 8) * game_w];
            const u32* below = &game[std::size_t(std::min((at >> 8) + 1, game_h - 1)) * game_w];
            for (u32 x = 0; x < game_w; ++x) row[x] = Between(above[x], below[x], at & 0xFF);
            row[game_w] = row[game_w - 1];
        }
        const u32* over = &page[std::size_t(y) * page_w];
        u32* to = &(*out)[std::size_t(y) * page_w];
        for (u32 x = 0; x < page_w; ++x) {
            const u32 alpha = over[x] >> 24;
            if (alpha == 255 || none) {
                to[x] = 0xFF000000u | over[x];
                continue;
            }
            const u32 under = Between(row[across[x] >> 8], row[(across[x] >> 8) + 1], across[x] & 0xFF), rest = 256 - alpha - (alpha >> 7);
            to[x] = 0xFF000000u | ((over[x] & 0xFFFFFFu) + ((under & 0xFF00FFu) * rest >> 8 & 0xFF00FFu) + ((under & 0x00FF00u) * rest >> 8 & 0x00FF00u));
        }
    }
}

void SetMoviePicture(const std::vector<u32>& pixels, u32 width, u32 height, u32 light) {
    if (!width || !height || pixels.size() < std::size_t(width) * height) return ClearMoviePicture();
    // Letterboxed (or pillarboxed) into the picture's shape: the display
    // stretches what it is given to that shape.
    const double aspect = PictureAspect(), own = double(width) / height;
    u32 w = width, h = height;
    if (own > aspect + 1e-3) h = u32(std::lround(width / aspect));
    else if (own < aspect - 1e-3) w = u32(std::lround(height * aspect));
    w = std::max(w, width);
    h = std::max(h, height);
    std::vector<u32> canvas;
    if (w == width && h == height) {
        canvas = pixels;
    } else {
        canvas.assign(std::size_t(w) * h, 0xFF000000u);
        const u32 x0 = (w - width) / 2, y0 = (h - height) / 2;
        for (u32 y = 0; y < height; ++y)
            std::memcpy(&canvas[std::size_t(y0 + y) * w + x0], &pixels[std::size_t(y) * width], width * sizeof(u32));
    }
    SetCover(std::move(canvas), w, h, light, false, false);
}

void SetFittedPicture(const std::vector<u32>& pixels, u32 width, u32 height) {
    if (!width || !height || pixels.size() < std::size_t(width) * height) return ClearMoviePicture();
    SetCover(pixels, width, height, 256, false, false);
}

void ClearMoviePicture() {
    CoverPicture none;
    std::lock_guard<std::mutex> lock(g_movie_mutex);
    std::swap(g_cover, none);
    ++g_page_made;
}

bool MoviePicture(std::vector<u32>* pixels, u32* width, u32* height) {
    const CoverPicture cover = CoverNow();
    if (!cover.pixels || cover.over) return false;
    Lit(cover, pixels);
    *width = cover.width;
    *height = cover.height;
    return true;
}

void SetLoadingScreen(const std::vector<std::string>& lines) {
    std::lock_guard<std::mutex> lock(g_loading_mutex);
    g_loading_lines = lines;
    g_loading_picture.clear();
    g_loading_shown = !lines.empty();
}

void SetLoadingPicture(const std::vector<u32>& pixels, u32 width, u32 height) {
    std::vector<u32> scaled;
    if (width && height && pixels.size() >= std::size_t(width) * height) {
        scaled.resize(640 * 448);
        for (u32 y = 0; y < 448; ++y)
            for (u32 x = 0; x < 640; ++x)
                scaled[std::size_t(y) * 640 + x] = pixels[std::size_t(y * height / 448) * width + x * width / 640];
    }
    std::lock_guard<std::mutex> lock(g_loading_mutex);
    g_loading_lines.clear();
    g_loading_picture = std::move(scaled);
    g_loading_shown = !g_loading_picture.empty();
}

bool LoadingScreenShown() { return g_loading_shown; }

bool LoadingScreen(std::vector<u32>* pixels) {
#ifdef PS2HOST_VULKAN
    std::vector<std::string> lines;
    {
        std::lock_guard<std::mutex> lock(g_loading_mutex);
        if (!g_loading_picture.empty()) {
            *pixels = g_loading_picture;
            return true;
        }
        if (g_loading_lines.empty()) return false;
        lines = g_loading_lines;
    }
    pixels->assign(640 * 448, 0xFF000000u);
    // The heading, its dots counting the time (that it is not hung).
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count();
    const std::string heading = lines[0] + std::string(std::size_t(ms / 400 % 4), '.');
    PictureText(*pixels, heading.c_str(), 190, 4, 0xFFFFFFFFu, (lines[0] + "...").c_str());   // (still as they count)
    for (std::size_t i = 1; i < lines.size(); ++i)
        PictureText(*pixels, lines[i].c_str(), 240 + int(i - 1) * 24, 2, 0xFFB0B0B0u);
    return true;
#else
    (void)pixels;
    return false;
#endif
}

void PresentFrame() {
#ifdef PS2HOST_VULKAN
    if (g_display) {
        if (!PumpDisplay()) {
            g_closed = true;
            return;
        }
        KeepFullscreenSetting();
        std::vector<u32> pixels;
        u32 w = 0, h = 0;
        bool got = MoviePicture(&pixels, &w, &h);   // a port's movie at its own resolution
        if (!got && (got = LoadingScreen(&pixels))) w = 640, h = 448;   // a port's loading screen in the game's place
        else got = (g_picture_source && g_picture_source(&pixels, &w, &h)) || gs::TheGs().Picture(&pixels, &w, &h);
        std::vector<u32> page, both;
        u32 page_w = 0, page_h = 0;
        if (PagePicture(&page, &page_w, &page_h)) {     // a port's page over the game's
            PageOverPicture(page, page_w, page_h, pixels, w, h, &both);
            pixels = std::move(both), w = page_w, h = page_h, got = true;
        }
        // (A lost device is no closed window: made again at the frame's start, gpu_bridge's RecoverLostGpu.)
        // (One not shown - no memory for it - is left out; a window that shows none any more counts as closed.)
        static int missed = 0;
        if (!got || g_display->Present(pixels.data(), w, h) || ps2gpu::DeviceLost()) {
            missed = 0;
        } else if (++missed >= 100) {
            std::fprintf(stderr, "[window] %d pictures could not be shown one after another: the window closed\n", missed);
            g_closed = true;
        }
        return;
    }
#endif
    if (g_window) PresentGdi();
}

}  // namespace ps2host
