/*
 * The first start's window (first_start.h): plain Win32, drawn with Direct2D
 * and DirectWrite, on a thread of its own - so it moves and answers while the
 * game's thread is in a driver's compiler.
 */

#include "ps2host/first_start.h"

#ifndef _WIN32

namespace ps2host {
FirstStartEnd FirstStart(StartWindow&) { return FirstStartEnd::kNone; }
void CloseFirstStart() {}
}  // namespace ps2host

#else

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <windowsx.h>
#include <d2d1.h>
#include <dwmapi.h>
#include <dwrite.h>
#include <shobjidl.h>
#include <wincodec.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <mutex>
#include <thread>

#ifdef PS2HOST_VULKAN
#include "ps2gpu/gs_renderer.h"     // PipelineWarmProgress
#endif

#pragma comment(lib, "d2d1.lib")
#pragma comment(lib, "dwrite.lib")
#pragma comment(lib, "dwmapi.lib")
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")

namespace ps2host {
namespace {

// The look: one flat surface, thin lines, one accent (the collection page's teal).
constexpr UINT32 kSurface = 0x0C101C, kRow = 0x131929, kRowLine = 0x232C44, kButton = 0x1D2539, kButtonOver = 0x28324C;
constexpr UINT32 kAccent = 0x4CC0B4, kAccentOver = 0x66D2C7, kWhite = 0xEEF2FC, kGrey = 0x8C97B4, kDim = 0x566079, kRed = 0xE5736B;

// In 96ths of an inch, as Direct2D draws.
constexpr float kWidth = 620, kMargin = 36, kRowsTop = 88, kRowHeight = 76, kRowGap = 12;

constexpr UINT kCloseMessage = WM_APP + 1;
constexpr UINT_PTR kFrameTimer = 1, kTestTimer = 2;

template <class T>
void Release(T*& it) {
    if (it) it->Release();
    it = nullptr;
}

std::wstring Wide(const std::string& text) {
    std::wstring out(std::size_t(MultiByteToWideChar(CP_ACP, 0, text.data(), int(text.size()), nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_ACP, 0, text.data(), int(text.size()), out.data(), int(out.size()));
    return out;
}

std::string Narrow(const std::wstring& text) {
    std::string out(std::size_t(WideCharToMultiByte(CP_ACP, 0, text.data(), int(text.size()), nullptr, 0, nullptr, nullptr)), '\0');
    WideCharToMultiByte(CP_ACP, 0, text.data(), int(text.size()), out.data(), int(out.size()), nullptr, nullptr);
    return out;
}

/* A path as the program's files are opened: in its code page - UTF-8, by the
   manifest (utf8.manifest); on a Windows before that (1903), a name the code
   page has not by its short one. */
std::string NarrowPath(const std::wstring& path) {
    const std::string narrow = Narrow(path);
    if (Wide(narrow) == path) return narrow;
    wchar_t brief[MAX_PATH] = {};
    return GetShortPathNameW(path.c_str(), brief, MAX_PATH) ? Narrow(brief) : narrow;
}

struct Box {
    float x = 0, y = 0, w = 0, h = 0;
    bool Has(float px, float py) const { return px >= x && px < x + w && py >= y && py < y + h; }
    D2D1_RECT_F Rect() const { return {x, y, x + w, y + h}; }
};

class Window {
public:
    explicit Window(StartWindow& what) : what_(what) {
        for (std::size_t i = 0; i < what.discs.size(); ++i)
            if (what.discs[i].asked) rows_.push_back({int(i)});
    }

    /* The thread's whole life. */
    void Run() {
        // (This thread's alone: SDL sets the process's when the game's window opens.)
        SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        const bool com = SUCCEEDED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE));
        if (Open()) {
            MSG message;
            while (GetMessageW(&message, nullptr, 0, 0) > 0) {
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
        }
        End(FirstStartEnd::kNone);          // (nothing said yet: it could not open)
        Release(target_), Release(round_), Release(title_font_), Release(name_font_), Release(small_font_), Release(button_font_);
        Release(write_), Release(factory_);
        if (com) CoUninitialize();
    }

    FirstStartEnd Wait() {
        std::unique_lock<std::mutex> hold(lock_);
        said_.wait(hold, [&] { return ended_; });
        return end_;
    }

    void Close() {
        std::lock_guard<std::mutex> hold(lock_);
        if (window_) PostMessageW(window_, kCloseMessage, 0, 0);
    }

private:
    struct Row {
        int disc = 0;
        int is = kNoDisc;           // which disc the image is
        bool given = false;
        bool Right() const { return given && is == disc; }
    };

    // ---- the window ----

    bool Open() {
        if (FAILED(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, &factory_))) return false;
        if (FAILED(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory), reinterpret_cast<IUnknown**>(&write_)))) return false;
        const wchar_t* face = Face();
        title_font_ = Font(face, DWRITE_FONT_WEIGHT_SEMI_BOLD, 23);
        name_font_ = Font(face, DWRITE_FONT_WEIGHT_SEMI_BOLD, 15);
        small_font_ = Font(face, DWRITE_FONT_WEIGHT_NORMAL, 13);
        button_font_ = Font(face, DWRITE_FONT_WEIGHT_SEMI_BOLD, 13);
        if (!title_font_ || !name_font_ || !small_font_ || !button_font_) return false;
        button_font_->SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER);
        D2D1_STROKE_STYLE_PROPERTIES round = {};
        round.startCap = round.endCap = round.dashCap = D2D1_CAP_STYLE_ROUND;
        round.lineJoin = D2D1_LINE_JOIN_ROUND;
        round.miterLimit = 10;
        factory_->CreateStrokeStyle(round, nullptr, 0, &round_);

        if (const char* steps = std::getenv("PS2HOST_FIRST_START_TEST")) test_ = steps, testing_ = true;
        WNDCLASSEXW type = {sizeof type};
        type.lpfnWndProc = Handle;
        type.hInstance = GetModuleHandleW(nullptr);
        type.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));       // IDC_ARROW
        type.hIcon = LoadIconW(type.hInstance, MAKEINTRESOURCEW(1));        // the port's own (CMakeLists.txt's .rc)
        type.lpszClassName = L"Ps2PortFirstStart";
        RegisterClassExW(&type);
        for (std::size_t i = 0; i < rows_.size(); ++i) {
            const StartDisc& disc = Disc(i);
            if (!disc.path.empty()) Look(i, disc.path);
        }
        FillBeside();
        Settle();

        POINT mouse = {};
        GetCursorPos(&mouse);
        const HMONITOR monitor = MonitorFromPoint(mouse, MONITOR_DEFAULTTOPRIMARY);
        MONITORINFO on = {sizeof on};
        GetMonitorInfoW(monitor, &on);
        // Made on that screen first, for its scale; then its size, centred.
        const HWND made = CreateWindowExW(0, type.lpszClassName, Wide(what_.title).c_str(), kStyle, on.rcWork.left, on.rcWork.top, 100, 100,
                                          nullptr, nullptr, type.hInstance, this);
        if (!made) return false;
        const RECT size = Outer(GetDpiForWindow(made));
        const int w = size.right - size.left, h = size.bottom - size.top;
        SetWindowPos(made, nullptr, (on.rcWork.left + on.rcWork.right - w) / 2, (on.rcWork.top + on.rcWork.bottom - h) / 2, w, h,
                     SWP_NOZORDER | SWP_NOACTIVATE);
        // Windows 11's own frame, dark and in the surface's colour (10: dark at most; each is left out where unknown).
        const BOOL dark = TRUE;
        const DWORD corners = 2;                                            // DWMWCP_ROUND
        const COLORREF caption = RGB(kSurface >> 16, kSurface >> 8 & 0xFF, kSurface & 0xFF);
        DwmSetWindowAttribute(made, 20, &dark, sizeof dark);                // DWMWA_USE_IMMERSIVE_DARK_MODE
        DwmSetWindowAttribute(made, 33, &corners, sizeof corners);          // DWMWA_WINDOW_CORNER_PREFERENCE
        DwmSetWindowAttribute(made, 35, &caption, sizeof caption);          // DWMWA_CAPTION_COLOR
        ShowWindow(made, testing_ ? SW_SHOWNOACTIVATE : SW_SHOW);
        if (!testing_) SetForegroundWindow(made);
        if (testing_) SetTimer(made, kTestTimer, 250, nullptr);
        return true;
    }

    static constexpr DWORD kStyle = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;

    float Height() const { return RowsEnd() + 28 + 36 + 32; }
    float RowsEnd() const { return kRowsTop + float(rows_.size()) * (kRowHeight + kRowGap) - kRowGap; }

    RECT Outer(UINT dpi) const {
        RECT r = {0, 0, LONG(std::lround(kWidth * float(dpi) / 96)), LONG(std::lround(Height() * float(dpi) / 96))};
        AdjustWindowRectExForDpi(&r, kStyle, FALSE, 0, dpi);
        return r;
    }

    void End(FirstStartEnd how) {
        std::lock_guard<std::mutex> hold(lock_);
        if (ended_) return;
        ended_ = true;
        end_ = how;
        said_.notify_all();
    }

    // ---- the discs ----

    StartDisc& Disc(std::size_t row) { return what_.discs[std::size_t(rows_[row].disc)]; }

    void Look(std::size_t row, const std::string& path) {
        Disc(row).path = path;
        rows_[row].given = true;
        rows_[row].is = what_.which(path);
    }

    /* Rows without an image: one lying beside a right one is taken. */
    void FillBeside() {
        for (std::size_t from = 0; from < rows_.size(); ++from)
            for (std::size_t to = 0; to < rows_.size(); ++to) {
                if (!rows_[from].Right() || rows_[to].given) continue;
                const std::string found = what_.beside(rows_[to].disc, Disc(from).path);
                if (!found.empty()) Look(to, found);
            }
    }

    /* What is right is kept at once; the keyboard's next step is offered. */
    void Settle() {
        for (std::size_t i = 0; i < rows_.size(); ++i)
            if (rows_[i].Right()) what_.keep(rows_[i].disc, Disc(i).path);
        focus_ = Buttons() - 1;
        for (std::size_t i = rows_.size(); i-- > 0;)
            if (!rows_[i].Right()) focus_ = int(i);
        Repaint();
    }

    void Give(std::size_t row, const std::string& path) {
        Look(row, path);
        // Each other's: put right.
        for (std::size_t other = 0; other < rows_.size(); ++other)
            if (other != row && rows_[row].is == rows_[other].disc && rows_[other].given && rows_[other].is == rows_[row].disc) {
                std::swap(Disc(row).path, Disc(other).path);
                std::swap(rows_[row].is, rows_[other].is);
                break;
            }
        FillBeside();
        Settle();
    }

    bool AllRight() const {
        return std::all_of(rows_.begin(), rows_.end(), [](const Row& r) { return r.Right(); });
    }

    void Browse(std::size_t row) {
        IFileOpenDialog* dialog = nullptr;
        if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dialog)))) return;
        const COMDLG_FILTERSPEC kinds[] = {{L"Disc images (*.iso; *.cue; *.bin)", L"*.iso;*.cue;*.bin"}, {L"All files (*.*)", L"*.*"}};
        dialog->SetFileTypes(2, kinds);
        dialog->SetTitle(Wide("Choose your " + Disc(row).name + " disc image").c_str());
        DWORD options = 0;
        dialog->GetOptions(&options);
        dialog->SetOptions(options | FOS_FORCEFILESYSTEM | FOS_FILEMUSTEXIST | FOS_NOCHANGEDIR);
        std::wstring chosen;
        if (SUCCEEDED(dialog->Show(window_))) {
            IShellItem* item = nullptr;
            wchar_t* path = nullptr;
            if (SUCCEEDED(dialog->GetResult(&item)) && SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path))) chosen = path;
            CoTaskMemFree(path);
            Release(item);
        }
        Release(dialog);
        if (!chosen.empty()) Give(row, NarrowPath(chosen));
    }

    void GoOn() {
        if (!AllRight() || building_) return;
        if (!what_.build) {
            End(FirstStartEnd::kChosen);
            DestroyWindow(window_);
            return;
        }
        building_ = true;
        SetTimer(window_, kFrameTimer, 16, nullptr);
        End(FirstStartEnd::kChosen);
        Repaint();
    }

    void Quit() {
        if (building_) {
            // The game's thread is in the driver: nothing of the game's begun,
            // nothing to keep (as WaitForGpuPipelines' own way out).
            std::fprintf(stderr, "[port] closed while the game was being built\n");
            std::fflush(nullptr);
            TerminateProcess(GetCurrentProcess(), 0);
        }
        End(FirstStartEnd::kQuit);
        DestroyWindow(window_);
    }

    // ---- the buttons: a Browse a row, then Continue ----

    int Buttons() const { return int(rows_.size()) + 1; }
    Box RowBox(std::size_t i) const { return {kMargin, kRowsTop + float(i) * (kRowHeight + kRowGap), kWidth - 2 * kMargin, kRowHeight}; }
    Box Button(int i) const {
        if (i == Buttons() - 1) return {kWidth - kMargin - 128, RowsEnd() + 28, 128, 36};
        const Box row = RowBox(std::size_t(i));
        return {row.x + row.w - 18 - 88, row.y + (row.h - 32) / 2, 88, 32};
    }
    int ButtonAt(float x, float y) const {
        if (!building_)
            for (int i = 0; i < Buttons(); ++i)
                if (Button(i).Has(x, y) && (i < Buttons() - 1 || AllRight())) return i;
        return -1;
    }
    void Press(int i) {
        if (building_ || i < 0) return;
        if (i == Buttons() - 1) GoOn();
        else Browse(std::size_t(i));
    }

    void Key(WPARAM key) {
        if (key == VK_ESCAPE) return Quit();
        if (building_) return;
        if (key == VK_RETURN || key == VK_SPACE) return Press(focus_);
        const bool back = key == VK_UP || key == VK_LEFT || (key == VK_TAB && GetKeyState(VK_SHIFT) < 0);
        if (key != VK_TAB && !back && key != VK_DOWN && key != VK_RIGHT) return;
        ring_ = true;
        const int all = Buttons() - (AllRight() ? 0 : 1);
        focus_ = (std::min(focus_, all) + (back ? all - 1 : 1)) % all;
        Repaint();
    }

    // ---- the picture ----

    const wchar_t* Face() {
        IDWriteFontCollection* fonts = nullptr;
        UINT32 at = 0;
        BOOL there = FALSE;
        if (SUCCEEDED(write_->GetSystemFontCollection(&fonts))) fonts->FindFamilyName(L"Segoe UI Variable Text", &at, &there);
        Release(fonts);
        return there ? L"Segoe UI Variable Text" : L"Segoe UI";
    }
    IDWriteTextFormat* Font(const wchar_t* face, DWRITE_FONT_WEIGHT weight, float size) {
        IDWriteTextFormat* font = nullptr;
        write_->CreateTextFormat(face, nullptr, weight, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, size, L"en-us", &font);
        if (!font) return nullptr;
        font->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
        font->SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
        DWRITE_TRIMMING trimming = {DWRITE_TRIMMING_GRANULARITY_CHARACTER, 0, 0};
        IDWriteInlineObject* dots = nullptr;
        write_->CreateEllipsisTrimmingSign(font, &dots);
        font->SetTrimming(&trimming, dots);
        Release(dots);
        return font;
    }

    void Repaint() {
        if (window_) InvalidateRect(window_, nullptr, FALSE);
    }

    ID2D1SolidColorBrush* Ink(UINT32 colour) {
        ink_->SetColor(D2D1::ColorF(colour));
        return ink_;
    }
    void Text(IDWriteTextFormat* font, const std::wstring& text, const Box& in, UINT32 colour) {
        target_->DrawText(text.c_str(), UINT32(text.size()), font, in.Rect(), Ink(colour), D2D1_DRAW_TEXT_OPTIONS_CLIP);
    }
    void Fill(const Box& in, float radius, UINT32 colour) { target_->FillRoundedRectangle({in.Rect(), radius, radius}, Ink(colour)); }
    void Outline(const Box& in, float radius, UINT32 colour, float width) {
        const D2D1_RECT_F r = {in.x + width / 2, in.y + width / 2, in.x + in.w - width / 2, in.y + in.h - width / 2};
        target_->DrawRoundedRectangle({r, radius, radius}, Ink(colour), width);
    }

    void Paint() {
        PAINTSTRUCT paint;
        BeginPaint(window_, &paint);
        RECT client = {};
        GetClientRect(window_, &client);
        const D2D1_SIZE_U size = {UINT32(client.right), UINT32(client.bottom)};
        const float dpi = float(GetDpiForWindow(window_));
        if (!target_) {
            factory_->CreateHwndRenderTarget(D2D1::RenderTargetProperties(), D2D1::HwndRenderTargetProperties(window_, size), &target_);
            if (target_) target_->CreateSolidColorBrush(D2D1::ColorF(0), &ink_);
        }
        if (target_ && ink_) {
            if (const D2D1_SIZE_U now = target_->GetPixelSize(); now.width != size.width || now.height != size.height) target_->Resize(size);
            target_->SetDpi(dpi, dpi);
            target_->BeginDraw();
            target_->Clear(D2D1::ColorF(kSurface));
            if (building_) Building();
            else Discs();
            if (target_->EndDraw() == D2DERR_RECREATE_TARGET) {
                Release(ink_), Release(target_);
                Repaint();
            }
        }
        EndPaint(window_, &paint);
    }

    void Discs() {
        const bool gone = rows_.size() < what_.discs.size();
        Text(title_font_, gone ? L"This disc image is gone" : L"Choose your disc images", {kMargin, 32, kWidth - 2 * kMargin, 32}, kWhite);
        for (std::size_t i = 0; i < rows_.size(); ++i) {
            const Row& row = rows_[i];
            const Box box = RowBox(i), browse = Button(int(i));
            Fill(box, 8, kRow);
            Outline(box, 8, kRowLine, 1);
            const float text = browse.x - 52 - (box.x + 20);
            Text(name_font_, Wide(Disc(i).name), {box.x + 20, box.y + 15, text, 22}, kWhite);
            std::wstring state = L"Not chosen";
            UINT32 colour = kGrey;
            if (row.given) {
                const std::wstring path = Wide(Disc(i).path);
                state = path.substr(path.find_last_of(L"\\/") + 1);
                if (!row.Right()) {
                    state = row.is >= 0 ? L"This is " + Wide(what_.discs[std::size_t(row.is)].name)
                            : row.is == kOtherDisc ? L"This is not that disc: " + state
                                                   : L"This is not a disc image: " + state;
                    colour = kRed;
                }
            }
            Text(small_font_, state, {box.x + 20, box.y + 39, text, 20}, colour);
            if (row.Right()) {
                const float x = browse.x - 36, y = box.y + box.h / 2;
                target_->DrawLine({x, y + 0.5f}, {x + 5, y + 5.5f}, Ink(kAccent), 2, round_);
                target_->DrawLine({x + 5, y + 5.5f}, {x + 15, y - 5.5f}, Ink(kAccent), 2, round_);
            }
            Fill(browse, 6, over_ == int(i) ? kButtonOver : kButton);
            Text(button_font_, L"Browse", browse, kWhite);
        }
        const int last = Buttons() - 1;
        const bool ready = AllRight();
        Fill(Button(last), 6, !ready ? kRow : over_ == last ? kAccentOver : kAccent);
        Text(button_font_, L"Continue", Button(last), ready ? kSurface : kDim);
        if (ring_) {
            Box ring = Button(focus_);
            ring = {ring.x - 3, ring.y - 3, ring.w + 6, ring.h + 6};
            Outline(ring, 8, kWhite, 1.5f);
        }
    }

    void Building() {
        const float middle = Height() / 2;
        Text(title_font_, L"Building the game", {kMargin, middle - 46, kWidth - 2 * kMargin, 32}, kWhite);
        const Box bar = {kMargin, middle + 8, kWidth - 2 * kMargin, 4};
        Fill(bar, 2, kRowLine);
        if (shown_ > 0) Fill({bar.x, bar.y, std::max(4.0f, bar.w * shown_), bar.h}, 2, kAccent);
    }

    /* The bar: pipelines made of all there are, the renderer's own first ones
       counted as one more; gliding to where that is. */
    void Frame() {
        float is = 0;
#ifdef PS2HOST_VULKAN
        std::size_t made = 0, total = 0;
        ps2gpu::PipelineWarmProgress(&made, &total);
        if (total) is = float(made) / float(total + 1);
#endif
        if (const float next = shown_ + (is - shown_) * 0.15f; std::fabs(next - shown_) > 0.0001f) {
            shown_ = next;
            Repaint();
        }
    }

    // ---- a test's steps (PS2HOST_FIRST_START_TEST): "give0:<path>|shot:<png>|continue|..." ----

    void TestStep() {
        if (test_.empty()) return;
        const std::size_t bar = test_.find('|');
        const std::string step = test_.substr(0, bar);
        test_ = bar == std::string::npos ? "" : test_.substr(bar + 1);
        const std::string value = step.substr(std::min(step.size(), step.find(':') + 1));
        const auto is = [&](const char* name) { return step.rfind(name, 0) == 0; };
        if (is("give")) Give(std::size_t(step[4] - '0') % rows_.size(), value);
        else if (is("shot")) Shot(value);
        else if (is("key")) PostMessageW(window_, WM_KEYDOWN, WPARAM(std::atoi(value.c_str())), 0);
        else if (is("click")) {
            int x = 0, y = 0;
            std::sscanf(value.c_str(), "%d,%d", &x, &y);
            const float scale = float(GetDpiForWindow(window_)) / 96;
            const LPARAM at = MAKELPARAM(int(float(x) * scale), int(float(y) * scale));
            PostMessageW(window_, WM_LBUTTONDOWN, 0, at);
            PostMessageW(window_, WM_LBUTTONUP, 0, at);
        } else if (is("continue")) GoOn();
        else if (is("quit")) Quit();
        // (anything else: a step's time, waited)
    }

    /* The window as it is on the screen, frame and all. */
    void Shot(const std::string& file) {
        UpdateWindow(window_);
        DwmFlush();
        RECT whole = {}, seen = {};
        GetWindowRect(window_, &whole);
        if (FAILED(DwmGetWindowAttribute(window_, DWMWA_EXTENDED_FRAME_BOUNDS, &seen, sizeof seen))) seen = whole;
        BITMAPINFO info = {};
        info.bmiHeader = {sizeof info.bmiHeader, whole.right - whole.left, whole.top - whole.bottom, 1, 32, BI_RGB};
        void* bits = nullptr;
        const HDC screen = GetDC(nullptr), memory = CreateCompatibleDC(screen);
        const HBITMAP bitmap = CreateDIBSection(screen, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
        const HGDIOBJ before = SelectObject(memory, bitmap);
        PrintWindow(window_, memory, 2);                    // PW_RENDERFULLCONTENT
        GdiFlush();
        IWICImagingFactory* wic = nullptr;
        IWICStream* stream = nullptr;
        IWICBitmapEncoder* encoder = nullptr;
        IWICBitmapFrameEncode* frame = nullptr;
        const UINT w = UINT(seen.right - seen.left), h = UINT(seen.bottom - seen.top), pitch = UINT(whole.right - whole.left) * 4;
        WICPixelFormatGUID format = GUID_WICPixelFormat32bppBGR;
        if (bits && SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic))) &&
            SUCCEEDED(wic->CreateStream(&stream)) && SUCCEEDED(stream->InitializeFromFilename(Wide(file).c_str(), GENERIC_WRITE)) &&
            SUCCEEDED(wic->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder)) &&
            SUCCEEDED(encoder->Initialize(stream, WICBitmapEncoderNoCache)) && SUCCEEDED(encoder->CreateNewFrame(&frame, nullptr)) &&
            SUCCEEDED(frame->Initialize(nullptr)) && SUCCEEDED(frame->SetSize(w, h)) && SUCCEEDED(frame->SetPixelFormat(&format))) {
            IWICBitmap* picture = nullptr;
            BYTE* from = static_cast<BYTE*>(bits) + std::size_t(seen.top - whole.top) * pitch + std::size_t(seen.left - whole.left) * 4;
            if (SUCCEEDED(wic->CreateBitmapFromMemory(w, h, GUID_WICPixelFormat32bppBGR, pitch, pitch * h - UINT(seen.left - whole.left) * 4, from, &picture)))
                frame->WriteSource(picture, nullptr);
            Release(picture);
            frame->Commit();
            encoder->Commit();
        }
        Release(frame), Release(encoder), Release(stream), Release(wic);
        SelectObject(memory, before);
        DeleteObject(bitmap);
        DeleteDC(memory);
        ReleaseDC(nullptr, screen);
    }

    // ---- the messages ----

    static LRESULT CALLBACK Handle(HWND window, UINT message, WPARAM w, LPARAM l) {
        if (message == WM_NCCREATE) {
            auto* self = static_cast<Window*>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams);
            SetWindowLongPtrW(window, GWLP_USERDATA, LONG_PTR(self));
            std::lock_guard<std::mutex> hold(self->lock_);
            self->window_ = window;
        }
        auto* self = reinterpret_cast<Window*>(GetWindowLongPtrW(window, GWLP_USERDATA));
        return self ? self->Message(message, w, l) : DefWindowProcW(window, message, w, l);
    }

    LRESULT Message(UINT message, WPARAM w, LPARAM l) {
        const HWND window = window_;
        const float scale = 96.0f / float(std::max(1u, GetDpiForWindow(window)));
        switch (message) {
            case WM_PAINT: Paint(); return 0;
            case WM_ERASEBKGND: return 1;
            case WM_DPICHANGED: {
                const RECT* to = reinterpret_cast<const RECT*>(l);
                SetWindowPos(window, nullptr, to->left, to->top, to->right - to->left, to->bottom - to->top, SWP_NOZORDER | SWP_NOACTIVATE);
                Repaint();
                return 0;
            }
            case WM_GETDPISCALEDSIZE: {
                const RECT size = Outer(UINT(w));
                *reinterpret_cast<SIZE*>(l) = {size.right - size.left, size.bottom - size.top};
                return TRUE;
            }
            case WM_MOUSEMOVE: {
                const int at = ButtonAt(float(GET_X_LPARAM(l)) * scale, float(GET_Y_LPARAM(l)) * scale);
                if (at != over_) {
                    over_ = at;
                    Repaint();
                }
                TRACKMOUSEEVENT leave = {sizeof leave, TME_LEAVE, window, 0};
                TrackMouseEvent(&leave);
                return 0;
            }
            case WM_MOUSELEAVE:
                over_ = -1;
                Repaint();
                return 0;
            case WM_LBUTTONDOWN:
                down_ = ButtonAt(float(GET_X_LPARAM(l)) * scale, float(GET_Y_LPARAM(l)) * scale);
                ring_ = false;
                Repaint();
                return 0;
            case WM_LBUTTONUP: {
                const int at = ButtonAt(float(GET_X_LPARAM(l)) * scale, float(GET_Y_LPARAM(l)) * scale), down = down_;
                down_ = -1;
                if (at >= 0 && at == down) Press(at);
                return 0;
            }
            case WM_KEYDOWN: Key(w); return 0;
            case WM_TIMER:
                if (w == kFrameTimer) Frame();
                else TestStep();
                return 0;
            case WM_CLOSE: Quit(); return 0;
            case kCloseMessage: DestroyWindow(window); return 0;
            case WM_DESTROY: {
                Release(ink_), Release(target_);
                PostQuitMessage(0);
                std::lock_guard<std::mutex> hold(lock_);
                window_ = nullptr;
                return 0;
            }
            default: return DefWindowProcW(window, message, w, l);
        }
    }

    StartWindow& what_;
    std::vector<Row> rows_;
    int focus_ = 0, over_ = -1, down_ = -1;
    bool ring_ = false;             // the keyboard's in use: its button shown
    bool building_ = false, testing_ = false;
    float shown_ = 0;               // the bar, 0 to 1
    std::string test_;

    HWND window_ = nullptr;
    ID2D1Factory* factory_ = nullptr;
    ID2D1HwndRenderTarget* target_ = nullptr;
    ID2D1SolidColorBrush* ink_ = nullptr;
    ID2D1StrokeStyle* round_ = nullptr;
    IDWriteFactory* write_ = nullptr;
    IDWriteTextFormat *title_font_ = nullptr, *name_font_ = nullptr, *small_font_ = nullptr, *button_font_ = nullptr;

    std::mutex lock_;               // window_ (its thread's to write), ended_, end_
    std::condition_variable said_;
    bool ended_ = false;
    FirstStartEnd end_ = FirstStartEnd::kNone;
};

StartWindow g_what;                 // the window's own copy: it outlives the asking
Window* g_window = nullptr;
std::thread g_thread;

}  // namespace

FirstStartEnd FirstStart(StartWindow& window) {
    g_what = window;
    g_window = new Window(g_what);
    g_thread = std::thread([] { g_window->Run(); });
    const FirstStartEnd end = g_window->Wait();
    window.discs = g_what.discs;
    if (end != FirstStartEnd::kChosen || !window.build) CloseFirstStart();
    return end;
}

void CloseFirstStart() {
    if (!g_window) return;
    g_window->Close();
    g_thread.join();
    delete g_window;
    g_window = nullptr;
}

}  // namespace ps2host

#endif  // _WIN32
