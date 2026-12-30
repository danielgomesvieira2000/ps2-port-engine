/*
 * D3D11Display: the window's picture through Direct3D 11 - for a PC without a
 * Vulkan 1.2 driver (Intel HD 4000/4600 and Iris on Windows have none: issue
 * #24), or chosen (renderer=d3d11).
 *
 * The window, input and refresh are SdlWindowDisplay's. A flip-model
 * swapchain (FLIP_DISCARD, three buffers, BGRA8 as the pictures come) is
 * drawn into each present: cleared, the picture drawn scaled into its place
 * (4:3, 16:9 or the window's shape: SetAspect) with a linear sampler, the
 * overlay 1:1 at the top left. Without vertical sync it presents at once -
 * with tearing where DXGI allows it (a VRR screen's own pacing, as Vulkan's
 * IMMEDIATE), else at the next refresh without waiting for it.
 *
 * Shaders are compiled from the HLSL below when the display is made
 * (d3dcompiler_47.dll, part of Windows); ANTI-ALIASING's passes - FXAA, SMAA's
 * three, supersampling's average - are the Vulkan display's compute shaders,
 * their HLSL built with the GS renderer's (gpu/CMakeLists.txt).
 */

#ifdef _WIN32

#include "window_display.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_5.h>
#undef small
#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "d3dcompiler.lib")

#include <algorithm>
#include <atomic>
#include <chrono>
#include <initializer_list>
#include <cmath>
#include <cstdio>
#include <deque>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#include "d3d11_gpu.h"
#include "gpu_shared.h"
#ifdef PS2GPU_D3D11
#include "AreaTex.h"             // gpu/third_party/smaa
#include "SearchTex.h"
#include "d3d_downsample_dxbc.h"
#include "d3d_fxaa_dxbc.h"
#include "d3d_smaa_blend_dxbc.h"
#include "d3d_smaa_edges_dxbc.h"
#include "d3d_smaa_weights_dxbc.h"
#endif

namespace ps2gpu {

namespace {

template <typename T>
void Release(T*& p) {
    if (p) p->Release();
    p = nullptr;
}

// A triangle over the viewport, sampling its texture across it.
const char kBlitHlsl[] = R"(
Texture2D picture : register(t0);
SamplerState sampled : register(s0);
struct Out { float4 position : SV_Position; float2 uv : TEXCOORD0; };
Out vs_main(uint id : SV_VertexID) {
    Out o;
    o.uv = float2((id << 1) & 2, id & 2);
    o.position = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
float4 ps_main(Out i) : SV_Target { return picture.Sample(sampled, i.uv); }
cbuffer Page : register(b0) { float light; };
float4 ps_page(Out i) : SV_Target { return picture.Sample(sampled, i.uv) * light; }
)";

class D3D11Display final : public SdlWindowDisplay {
public:
    ~D3D11Display() override;
    bool Init(const char* title, int width, int height);
    bool Present(const std::uint32_t* pixels, std::uint32_t width, std::uint32_t height) override;
    bool PresentImage(std::uint64_t image, int layout, std::uint32_t width, std::uint32_t height) override;
    bool PresentImageAt(std::uint64_t image, int layout, std::uint32_t width, std::uint32_t height,
                        std::uint64_t due_ns) override;
    bool SetPage(const Page& page) override;
    bool PresentPage() override;
    int HoldImage(std::uint64_t image, int layout, std::uint32_t width, std::uint32_t height) override;
    void ShowHeld(int slot, std::uint64_t due_ns) override;
    void SetPresentObserver(PresentObserver observer) override {
        std::lock_guard<std::mutex> hold(paced_lock_);
        observer_ = std::move(observer);
    }
    void SetVsync(bool on) override { vsync_ = on; }
    bool Vsync() const override { return vsync_; }
    void SetVrr(bool on) override { vrr_ = on; }
    bool Vrr() const override { return vrr_; }
    Pacing TakePacing() override;
    double PresentsPerSecond() const override { return fps_.load(); }
    std::string Describe() const override { return describe_; }
    Gpu* SharedGpu() override { return gpu_.device ? &gpu_ : nullptr; }
    bool ResetDevice() override;

private:
    /* What is made on the device: its shaders and the swapchain; and all of it let go, the presents' thread ended. */
    bool MakeParts();
    void LetGoParts();
    bool Fail(HRESULT hr, const char* what);
    bool EnsureSwapchain();
    bool EnsurePicture(std::uint32_t width, std::uint32_t height);
    /* The picture (an SRV, width x height of it used) and the overlay into the
       back buffer, and presented. */
    void WaitForScreen();
    bool Show(ID3D11ShaderResourceView* picture, std::uint32_t width, std::uint32_t height,
              std::uint32_t texture_width, std::uint32_t texture_height);
    void DrawOverlay(std::uint32_t target_width, std::uint32_t target_height);
    /* The reticle (SetReticle's) in the target's middle, blended by its alpha (0: the picture), under the overlay. */
    void DrawReticle(std::uint32_t target_width, std::uint32_t target_height);
    /* The labels of the image being shown (SetLabels'), in the shown rectangle; under present_lock_. */
    void DrawLabels(std::int32_t x0, std::int32_t y0, std::int32_t w, std::int32_t h);
    std::vector<Label> showing_;
    ID3D11BlendState* over_blend_ = nullptr;
    bool EnsureOverBlend();
    /* SetPage's page in the shown rectangle; under present_lock_. Its texture is made as the page is set, on the caller's
       thread (the device's, not the context's), and taken by the next picture shown (overlay_lock_). */
    void DrawPage(const Page& page, std::int32_t x0, std::int32_t y0, std::int32_t w, std::int32_t h);
    ID3D11ShaderResourceView* page_view_ = nullptr;
    std::uint64_t page_made_ = 0;           // whose it is
    ID3D11PixelShader* page_ps_ = nullptr;
    ID3D11Buffer* page_light_ = nullptr;
    void CountPresent();
    /* The display's own GPU time (GpuTimed), as the Vulkan display's: a present's begun, smoothed, done; a paced copy's
       begun, done. A ring of them, each read as its place comes round again. All under the context's lock. */
    struct Stamps {
        ID3D11Query* clock = nullptr;
        ID3D11Query* at[3] = {};
        bool copy = false, used = false;
    };
    static constexpr int kStamps = 16;
    Stamps stamps_[kStamps];
    int stamp_next_ = 0;
    Stamps* StampsBegin(bool copy);
    void StampsEnd(Stamps* s, int last);
    void Stamp(Stamps* s, int i) {
        if (s) gpu_.context->End(s->at[i]);
    }
    /* ANTI-ALIASING: the picture's used part copied into post_in_, then
       FXAA or SMAA into post_out_ (its size), or supersampling's average
       down to the shown size; the picture shown is then post_out_. False
       (shown as drawn) where the passes cannot be made. */
    bool Smooth(ID3D11ShaderResourceView** picture, std::uint32_t* width, std::uint32_t* height,
                std::uint32_t* texture_width, std::uint32_t* texture_height, std::uint32_t shown_width,
                std::uint32_t shown_height);
    struct PostImage {
        ID3D11Texture2D* texture = nullptr;
        ID3D11ShaderResourceView* srv = nullptr;
        ID3D11UnorderedAccessView* uav = nullptr;
        std::uint32_t width = 0, height = 0;
        DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    };
    bool EnsurePostImage(PostImage& image, std::uint32_t width, std::uint32_t height, bool uav,
                         DXGI_FORMAT format = DXGI_FORMAT_R8G8B8A8_UNORM);
    void ReleasePostImage(PostImage& image);
    void Dispatch(ID3D11ComputeShader* shader, std::initializer_list<ID3D11ShaderResourceView*> srvs,
                  ID3D11UnorderedAccessView* uav, UINT uav_slot, const void* params, std::uint32_t width,
                  std::uint32_t height);
    void LetGoSmooth();                     // the passes and their images
    bool post_made_ = false, post_failed_ = false;
    std::uint32_t post_wait_ = 0;           // (failed: so many pictures before they are asked for again)
    ID3D11ComputeShader* fxaa_ = nullptr;
    ID3D11ComputeShader* downsample_ = nullptr;
    ID3D11ComputeShader* smaa_[3] = {};
    ID3D11Buffer* post_params_ = nullptr;
    PostImage post_in_, post_out_, smaa_edges_, smaa_weights_;
    ID3D11Texture2D* smaa_tables_[2] = {};
    ID3D11ShaderResourceView* smaa_table_views_[2] = {};

    D3D11Gpu gpu_;                          // the device (SharedGpu: what a D3D11 GS renderer draws with)
    HWND hwnd_ = nullptr;
    IDXGISwapChain1* swapchain_ = nullptr;
    ID3D11RenderTargetView* back_ = nullptr;
    int not_sized_ = 0;                     // pictures since the back buffer could not be made
    HANDLE waitable_ = nullptr;
    bool waited_ = false;                   // for the next present already (WaitForScreen)
    std::uint32_t back_width_ = 0, back_height_ = 0;
    bool tearing_ = false;                  // DXGI_FEATURE_PRESENT_ALLOW_TEARING
    std::atomic<bool> vsync_{false}, vrr_{false};
    ID3D11VertexShader* vs_ = nullptr;
    ID3D11PixelShader* ps_ = nullptr;
    ID3D11SamplerState* linear_ = nullptr;
    ID3D11SamplerState* point_ = nullptr;
    ID3D11Texture2D* picture_ = nullptr;
    ID3D11ShaderResourceView* picture_view_ = nullptr;
    std::uint32_t picture_width_ = 0, picture_height_ = 0;
    ID3D11Texture2D* overlay_texture_ = nullptr;
    ID3D11ShaderResourceView* overlay_view_ = nullptr;
    std::uint32_t overlay_texture_width_ = 0, overlay_texture_height_ = 0;
    std::uint64_t overlay_uploaded_ = 0;
    ID3D11Texture2D* reticle_texture_ = nullptr;
    ID3D11ShaderResourceView* reticle_view_ = nullptr;
    std::uint32_t reticle_texture_width_ = 0, reticle_texture_height_ = 0;
    std::uint64_t reticle_uploaded_ = 0;
    ID3D11BlendState* alpha_blend_ = nullptr;
    std::mutex present_lock_;
    /* PresentImageAt's pictures: copies of the renderer's images (it may draw
       over them next), shown by a thread of the display's at their time - the
       newest winning: one still waiting when the next comes is dropped. One
       held (HoldImage) until ShowHeld gives it its time. */
    static constexpr int kPaced = 5;          // (two waiting, one being shown, one held: HoldImage, one filled)
    struct Paced {
        ID3D11Texture2D* texture = nullptr;
        ID3D11ShaderResourceView* view = nullptr;
        std::uint32_t width = 0, height = 0, texture_width = 0, texture_height = 0;
        std::uint64_t due_ns = 0;
        std::vector<Label> labels;
    };
    Paced paced_[kPaced];
    std::mutex paced_lock_;                 // ready_, held_, taken_, stop_, observer_
    std::condition_variable paced_wake_;
    std::deque<int> ready_;                 // pictures waiting to be shown, oldest first: two at the most
    int held_ = -1, taken_ = -1;
    bool stop_ = false;
    std::thread present_thread_;
    PresentObserver observer_;
    /* The image copied into a free slot (-1: none): the caller holds present_lock_. */
    int CopyPaced(std::uint64_t image, std::uint32_t width, std::uint32_t height);
    void Ready(int slot, std::uint64_t due_ns);
    void PresentLoop();
    // TakePacing's and PresentsPerSecond's.
    std::mutex pacing_lock_;
    std::chrono::steady_clock::time_point last_present_{};
    std::uint64_t presents_ = 0;
    double interval_sum_ = 0, interval_squares_ = 0, interval_longest_ = 0;
    std::atomic<double> fps_{0.0};
    std::chrono::steady_clock::time_point fps_since_{};
    std::uint64_t fps_presents_ = 0;
};

bool D3D11Display::Fail(HRESULT hr, const char* what) {
    char text[160];
    std::snprintf(text, sizeof text, "%s failed (HRESULT 0x%08lX)", what, static_cast<unsigned long>(hr));
    SetError(text);
    std::fprintf(stderr, "[display] %s\n", text);
    return false;
}

bool D3D11Display::Init(const char* title, int width, int height) {
    std::string why;
    if (!gpu_.Init(&why)) {
        SetError(why);
        return false;
    }
    if (!OpenWindow(title, width, height, 0)) return false;
    hwnd_ = static_cast<HWND>(
        SDL_GetPointerProperty(SDL_GetWindowProperties(window_), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
    if (!hwnd_) {
        SetError("no window handle");
        return false;
    }
    return MakeParts();
}

bool D3D11Display::MakeParts() {
    describe_ = gpu_.Describe();
    IDXGIFactory5* factory5 = nullptr;
    if (SUCCEEDED(gpu_.factory->QueryInterface(__uuidof(IDXGIFactory5), reinterpret_cast<void**>(&factory5)))) {
        BOOL allow = FALSE;
        tearing_ = SUCCEEDED(factory5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allow, sizeof allow)) &&
                   allow;
        factory5->Release();
    }
    ID3DBlob* code = nullptr;
    ID3DBlob* errors = nullptr;
    HRESULT hr = D3DCompile(kBlitHlsl, sizeof kBlitHlsl - 1, "blit", nullptr, nullptr, "vs_main", "vs_4_0", 0, 0,
                            &code, &errors);
    if (FAILED(hr)) {
        if (errors) std::fprintf(stderr, "[display] %s\n", static_cast<const char*>(errors->GetBufferPointer()));
        Release(errors);
        return Fail(hr, "D3DCompile (the blit's vertex shader)");
    }
    hr = gpu_.device->CreateVertexShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &vs_);
    Release(code);
    if (FAILED(hr)) return Fail(hr, "CreateVertexShader");
    hr = D3DCompile(kBlitHlsl, sizeof kBlitHlsl - 1, "blit", nullptr, nullptr, "ps_main", "ps_4_0", 0, 0, &code,
                    &errors);
    Release(errors);
    if (FAILED(hr)) return Fail(hr, "D3DCompile (the blit's pixel shader)");
    hr = gpu_.device->CreatePixelShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &ps_);
    Release(code);
    if (FAILED(hr)) return Fail(hr, "CreatePixelShader");
    D3D11_SAMPLER_DESC sd{};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    if (FAILED(hr = gpu_.device->CreateSamplerState(&sd, &linear_))) return Fail(hr, "CreateSamplerState");
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
    if (FAILED(hr = gpu_.device->CreateSamplerState(&sd, &point_))) return Fail(hr, "CreateSamplerState");
    std::fprintf(stderr, "[display] Direct3D 11 on %s%s\n", describe_.c_str(),
                 tearing_ ? " (tearing allowed: VRR, unsynced presents)" : "");
    return EnsureSwapchain();
}

bool D3D11Display::EnsureSwapchain() {
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(window_, &w, &h);
    w = std::max(w, 1);
    h = std::max(h, 1);
    if (swapchain_ && back_ && !stale_ && std::uint32_t(w) == back_width_ && std::uint32_t(h) == back_height_) return true;
    stale_ = false;
    Release(back_);
    const UINT flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT |
                       (tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u);
    HRESULT hr;
    if (!swapchain_) {
        DXGI_SWAP_CHAIN_DESC1 desc{};
        desc.Width = UINT(w);
        desc.Height = UINT(h);
        desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        desc.BufferCount = 3;
        desc.Scaling = DXGI_SCALING_STRETCH;
        desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        desc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
        desc.Flags = flags;
        hr = gpu_.factory->CreateSwapChainForHwnd(gpu_.device, hwnd_, &desc, nullptr, nullptr, &swapchain_);
        if (FAILED(hr)) return Fail(hr, "CreateSwapChainForHwnd");
        gpu_.factory->MakeWindowAssociation(hwnd_, DXGI_MWA_NO_ALT_ENTER);     // (SDL's Alt+Enter)
        IDXGISwapChain2* two = nullptr;
        if (SUCCEEDED(swapchain_->QueryInterface(__uuidof(IDXGISwapChain2), reinterpret_cast<void**>(&two)))) {
            two->SetMaximumFrameLatency(2);
            waitable_ = two->GetFrameLatencyWaitableObject();
            two->Release();
        }
    } else {
        gpu_.context->OMSetRenderTargets(0, nullptr, nullptr);
        gpu_.context->Flush();
        hr = swapchain_->ResizeBuffers(0, UINT(w), UINT(h), DXGI_FORMAT_UNKNOWN, flags);
        if (FAILED(hr)) return Fail(hr, "ResizeBuffers");
    }
    ID3D11Texture2D* buffer = nullptr;
    if (FAILED(hr = swapchain_->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&buffer))))
        return Fail(hr, "GetBuffer");
    hr = gpu_.device->CreateRenderTargetView(buffer, nullptr, &back_);
    buffer->Release();
    if (FAILED(hr)) return Fail(hr, "CreateRenderTargetView");
    back_width_ = std::uint32_t(w);
    back_height_ = std::uint32_t(h);
    std::fprintf(stderr, "[display] swapchain %ux%u (Direct3D 11, flip model)\n", back_width_, back_height_);
    return true;
}

bool D3D11Display::EnsurePicture(std::uint32_t width, std::uint32_t height) {
    if (picture_ && picture_width_ == width && picture_height_ == height) return true;
    Release(picture_view_);
    Release(picture_);
    D3D11_TEXTURE2D_DESC td{};
    td.Width = width;
    td.Height = height;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    HRESULT hr = gpu_.device->CreateTexture2D(&td, nullptr, &picture_);
    if (FAILED(hr)) return Fail(hr, "CreateTexture2D (the picture)");
    if (FAILED(hr = gpu_.device->CreateShaderResourceView(picture_, nullptr, &picture_view_)))
        return Fail(hr, "CreateShaderResourceView (the picture)");
    picture_width_ = width;
    picture_height_ = height;
    return true;
}

bool D3D11Display::Present(const std::uint32_t* pixels, std::uint32_t width, std::uint32_t height) {
    if (!width || !height) return !closed_;
    std::lock_guard<std::mutex> hold(present_lock_);
    std::lock_guard<std::mutex> context(gpu_.context_lock);
    if (Lost()) return !closed_;
    if (!EnsurePicture(width, height)) return !NoteRemoved(gpu_.device) && !closed_;
    gpu_.context->UpdateSubresource(picture_, 0, nullptr, pixels, width * 4, 0);
    showing_.clear();
    return Show(picture_view_, width, height, width, height);
}

bool D3D11Display::PresentImage(std::uint64_t image, int layout, std::uint32_t width, std::uint32_t height) {
    (void)layout;
    if (!width || !height || !image) return !closed_;
    // The GS renderer's target: an image of gfx_d3d11.cpp's, on this device.
    std::uint32_t texture_width = 0, texture_height = 0;
    ID3D11ShaderResourceView* view = d3d11::ImageSrv(image, &texture_width, &texture_height);
    if (!view) return !closed_;
    std::lock_guard<std::mutex> hold(present_lock_);
    std::lock_guard<std::mutex> context(gpu_.context_lock);
    showing_ = TakeLabels();
    return Show(view, width, height, texture_width, texture_height);
}

D3D11Display::Stamps* D3D11Display::StampsBegin(bool copy) {
    if (!GpuTimed()) return nullptr;
    Stamps& s = stamps_[stamp_next_];
    stamp_next_ = (stamp_next_ + 1) % kStamps;
    ID3D11DeviceContext* c = gpu_.context;
    if (!s.clock) {
        const D3D11_QUERY_DESC clock{D3D11_QUERY_TIMESTAMP_DISJOINT, 0}, stamp{D3D11_QUERY_TIMESTAMP, 0};
        bool ok = SUCCEEDED(gpu_.device->CreateQuery(&clock, &s.clock));
        for (ID3D11Query*& q : s.at) ok = ok && SUCCEEDED(gpu_.device->CreateQuery(&stamp, &q));
        if (!ok) return nullptr;
    } else if (s.used) {
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT clock{};
        std::uint64_t t[3] = {};
        bool read = c->GetData(s.clock, &clock, sizeof clock, D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK && !clock.Disjoint;
        for (int i = 0; i < (s.copy ? 2 : 3); ++i)
            read = read && c->GetData(s.at[i], &t[i], sizeof t[i], D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK;
        if (read) {
            const auto ns = [&](int a, int b) {
                return t[b] > t[a] ? std::uint64_t(double(t[b] - t[a]) * 1e9 / double(clock.Frequency)) : 0;
            };
            if (s.copy) g_display_ns[kDisplayCopy] += ns(0, 1);
            else g_display_ns[kDisplaySmooth] += ns(0, 1), g_display_ns[kDisplayWindow] += ns(1, 2), ++g_display_pictures;
        }
    }
    s.copy = copy;
    s.used = true;
    c->Begin(s.clock);
    c->End(s.at[0]);
    return &s;
}

void D3D11Display::StampsEnd(Stamps* s, int last) {
    if (!s) return;
    Stamp(s, last);
    gpu_.context->End(s->clock);
}

/* Until the swapchain has room for a picture: once a present (under present_lock_). */
void D3D11Display::WaitForScreen() {
    if (waited_ || !waitable_ || Minimized()) return;
    WaitForSingleObjectEx(waitable_, 100, TRUE);
    waited_ = true;
}

bool D3D11Display::Show(ID3D11ShaderResourceView* picture, std::uint32_t width, std::uint32_t height,
                        std::uint32_t texture_width, std::uint32_t texture_height) {
    if (closed_) return false;
    if (Minimized() || Lost()) return true;         // (lost: nothing shown until it is made again, ResetDevice)
    if (!EnsureSwapchain()) {
        // A size not taken at this moment (the driver short of memory, the window between two sizes): asked for again
        // with the next picture, a few seconds long. Without the device, or for longer, there is nothing to show on.
        constexpr int kTries = 300;
        if (!NoteRemoved(gpu_.device)) return !closed_;
        return swapchain_ && ++not_sized_ < kTries && !closed_;
    }
    not_sized_ = 0;
    WaitForScreen();
    waited_ = false;
    ID3D11DeviceContext* c = gpu_.context;
    Stamps* const timed = StampsBegin(false);
    // 4:3 as a television shows it, 16:9, or the window's own shape (SetAspect),
    // centred in the window.
    const std::int32_t w = std::int32_t(back_width_), h = std::int32_t(back_height_);
    std::int32_t dw = w, dh = h;
    const float aspect = aspect_.load();
    if (aspect > 0.0f) {
        if (float(w) > float(h) * aspect) dw = std::int32_t(float(h) * aspect + 0.5f);
        else dh = std::int32_t(float(w) / aspect + 0.5f);
    }
    const std::int32_t x0 = (w - dw) / 2, y0 = (h - dh) / 2;
    SetShownRect(x0, y0, std::max(dw, 1), std::max(dh, 1));
    const Page page = PageNow();
    if (page.pixels && !page.over) picture = nullptr;       // (hidden)
    if (picture)
        Smooth(&picture, &width, &height, &texture_width, &texture_height, std::uint32_t(std::max(dw, 1)),
               std::uint32_t(std::max(dh, 1)));
    Stamp(timed, 1);
    // Black where the picture does not reach; where it covers the window, what was there is said to be done with.
    if (dw < w || dh < h || !picture) {
        const float black[4] = {0, 0, 0, 1};
        c->ClearRenderTargetView(back_, black);
    } else {
        gpu_.Discard(back_);
    }
    // The picture's used part stretched over the shown rectangle: the
    // viewport is as much larger as the texture is past the part.
    const float sx = float(dw) / float(width), sy = float(dh) / float(height);
    const D3D11_VIEWPORT vp{float(x0), float(y0), float(texture_width) * sx, float(texture_height) * sy, 0.0f, 1.0f};
    const D3D11_RECT scissor{x0, y0, x0 + dw, y0 + dh};
    c->OMSetRenderTargets(1, &back_, nullptr);
    c->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
    c->OMSetDepthStencilState(nullptr, 0);
    c->RSSetState(gpu_.scissored);
    c->RSSetViewports(1, &vp);
    c->RSSetScissorRects(1, &scissor);
    c->IASetInputLayout(nullptr);
    c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c->VSSetShader(vs_, nullptr, 0);
    c->PSSetShader(ps_, nullptr, 0);
    c->PSSetShaderResources(0, 1, &picture);
    c->PSSetSamplers(0, 1, &linear_);
    if (picture) c->Draw(3, 0);
    if (page.pixels) DrawPage(page, x0, y0, std::max(dw, 1), std::max(dh, 1));
    else DrawLabels(x0, y0, dw, dh);
    DrawReticle(back_width_, back_height_);
    DrawOverlay(back_width_, back_height_);
    // (What it bound unbound: the GS renderer draws on this context too.)
    ID3D11ShaderResourceView* none = nullptr;
    ID3D11SamplerState* no_sampler = nullptr;
    c->PSSetShaderResources(0, 1, &none);
    c->PSSetSamplers(0, 1, &no_sampler);
    StampsEnd(timed, 2);
    const bool sync = vsync_.load();
    const HRESULT hr = swapchain_->Present(sync ? 1 : 0, !sync && tearing_ && !Fullscreen() ? DXGI_PRESENT_ALLOW_TEARING
                                                                                              : 0);
    if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) {
        Fail(hr, "Present (the device was lost)");
        NoteRemoved(gpu_.device);
        return !closed_;
    }
    CountPresent();
    return !closed_;
}

bool D3D11Display::EnsureOverBlend() {
    if (over_blend_) return true;
    D3D11_BLEND_DESC bd{};
    bd.RenderTarget[0].BlendEnable = TRUE;
    bd.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;          // (the colours are multiplied by the alpha)
    bd.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    bd.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    bd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ZERO;
    bd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ONE;
    bd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    return SUCCEEDED(gpu_.device->CreateBlendState(&bd, &over_blend_));
}

bool D3D11Display::SetPage(const Page& page) {
    ID3D11ShaderResourceView* view = nullptr;
    if (!page.pixels) {
        {
            std::lock_guard<std::mutex> hold(overlay_lock_);
            std::swap(page_view_, view);
            page_made_ = 0;
        }
        Release(view);
        return SdlWindowDisplay::SetPage(page);
    }
    if (page_failed_ || page.pixels->size() < std::size_t(page.width) * page.height) return SdlWindowDisplay::SetPage(page);
    if (page.made == page_made_) return SdlWindowDisplay::SetPage(page);        // (page_made_: written on this thread alone, ResetDevice's too)
    D3D11_TEXTURE2D_DESC td{};
    td.Width = page.width;
    td.Height = page.height;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    const D3D11_SUBRESOURCE_DATA data{page.pixels->data(), page.width * 4, 0};
    ID3D11Texture2D* texture = nullptr;
    const bool made = SUCCEEDED(gpu_.device->CreateTexture2D(&td, &data, &texture)) &&
                      SUCCEEDED(gpu_.device->CreateShaderResourceView(texture, nullptr, &view));
    Release(texture);                       // (the view keeps it)
    if (!made) {
        Release(view);
        if (!NoteRemoved(gpu_.device)) return SdlWindowDisplay::SetPage(page);      // (made with the device again)
        PageFailed();
        return false;
    }
    {
        std::lock_guard<std::mutex> hold(overlay_lock_);
        std::swap(page_view_, view);
        page_made_ = page.made;
        page_ = page;                       // (with its texture: a picture may be shown meanwhile)
    }
    Release(view);
    return true;
}

bool D3D11Display::PresentPage() {
    std::lock_guard<std::mutex> hold(present_lock_);
    std::lock_guard<std::mutex> context(gpu_.context_lock);
    showing_.clear();
    return Show(nullptr, 1, 1, 1, 1);
}

void D3D11Display::DrawPage(const Page& page, std::int32_t x0, std::int32_t y0, std::int32_t w, std::int32_t h) {
    if (!page_ps_) {
        ID3DBlob* code = nullptr;
        ID3DBlob* errors = nullptr;
        const HRESULT hr = D3DCompile(kBlitHlsl, sizeof kBlitHlsl - 1, "page", nullptr, nullptr, "ps_page", "ps_4_0", 0, 0, &code, &errors);
        Release(errors);
        if (SUCCEEDED(hr)) gpu_.device->CreatePixelShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &page_ps_);
        Release(code);
        const D3D11_BUFFER_DESC bd{16, D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
        if (page_ps_ && FAILED(gpu_.device->CreateBuffer(&bd, nullptr, &page_light_))) Release(page_ps_);
    }
    ID3D11ShaderResourceView* view = nullptr;
    {
        std::lock_guard<std::mutex> hold(overlay_lock_);
        if ((view = page_view_)) view->AddRef();
    }
    if (!view) return;                      // (taken away meanwhile)
    if (!page_ps_ || !EnsureOverBlend()) {
        Release(view);
        if (NoteRemoved(gpu_.device)) PageFailed();
        return;
    }
    ID3D11DeviceContext* c = gpu_.context;
    const float light[4] = {page.light, 0, 0, 0};
    c->UpdateSubresource(page_light_, 0, nullptr, light, 0, 0);
    const D3D11_VIEWPORT vp{float(x0), float(y0), float(w), float(h), 0.0f, 1.0f};
    const D3D11_RECT scissor{x0, y0, x0 + w, y0 + h};
    c->OMSetBlendState(over_blend_, nullptr, 0xFFFFFFFFu);
    c->RSSetViewports(1, &vp);
    c->RSSetScissorRects(1, &scissor);
    c->PSSetShader(page_ps_, nullptr, 0);
    c->PSSetConstantBuffers(0, 1, &page_light_);
    c->PSSetShaderResources(0, 1, &view);
    c->PSSetSamplers(0, 1, &linear_);
    c->Draw(3, 0);
    ID3D11Buffer* none = nullptr;
    c->PSSetConstantBuffers(0, 1, &none);
    c->PSSetShader(ps_, nullptr, 0);
    c->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
    Release(view);
}

void D3D11Display::DrawLabels(std::int32_t x0, std::int32_t y0, std::int32_t w, std::int32_t h) {
    if (showing_.empty() || !EnsureOverBlend()) return;
    ID3D11DeviceContext* c = gpu_.context;
    const D3D11_RECT scissor{x0, y0, x0 + w, y0 + h};
    c->OMSetBlendState(over_blend_, nullptr, 0xFFFFFFFFu);
    c->RSSetScissorRects(1, &scissor);
    c->PSSetSamplers(0, 1, &linear_);
    static thread_local std::vector<std::uint32_t> faded;
    for (const Label& l : showing_) {
        const std::uint32_t* pixels = l.pixels->data();
        if (l.alpha < 0.999f) {
            faded.assign(pixels, pixels + std::size_t(l.width) * l.height);
            for (std::uint32_t& p : faded) {
                std::uint32_t v = 0;
                for (int k = 0; k < 32; k += 8) v |= std::uint32_t(float((p >> k) & 0xFF) * l.alpha + 0.5f) << k;
                p = v;
            }
            pixels = faded.data();
        }
        D3D11_TEXTURE2D_DESC td{};
        td.Width = l.width;
        td.Height = l.height;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_IMMUTABLE;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        const D3D11_SUBRESOURCE_DATA data{pixels, l.width * 4, 0};
        ID3D11Texture2D* texture = nullptr;
        ID3D11ShaderResourceView* view = nullptr;
        if (SUCCEEDED(gpu_.device->CreateTexture2D(&td, &data, &texture)) &&
            SUCCEEDED(gpu_.device->CreateShaderResourceView(texture, nullptr, &view))) {
            const D3D11_VIEWPORT vp{float(x0) + l.x * float(w) - float(l.width) / 2, float(y0) + l.y * float(h) - float(l.height),
                                    float(l.width), float(l.height), 0.0f, 1.0f};
            c->RSSetViewports(1, &vp);
            c->PSSetShaderResources(0, 1, &view);
            c->Draw(3, 0);
        }
        Release(view);
        Release(texture);
    }
    c->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
}

void D3D11Display::DrawReticle(std::uint32_t target_width, std::uint32_t target_height) {
    std::lock_guard<std::mutex> hold(overlay_lock_);
    if (reticle_.empty() || !reticle_width_ || !reticle_height_) return;
    if (target_width < reticle_width_ || target_height < reticle_height_) return;
    if (reticle_uploaded_ != reticle_generation_) {
        if (!reticle_texture_ || reticle_texture_width_ != reticle_width_ || reticle_texture_height_ != reticle_height_) {
            Release(reticle_view_);
            Release(reticle_texture_);
            D3D11_TEXTURE2D_DESC td{};
            td.Width = reticle_width_;
            td.Height = reticle_height_;
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            if (FAILED(gpu_.device->CreateTexture2D(&td, nullptr, &reticle_texture_)) ||
                FAILED(gpu_.device->CreateShaderResourceView(reticle_texture_, nullptr, &reticle_view_))) {
                Release(reticle_texture_);
                return;
            }
            reticle_texture_width_ = reticle_width_;
            reticle_texture_height_ = reticle_height_;
        }
        gpu_.context->UpdateSubresource(reticle_texture_, 0, nullptr, reticle_.data(), reticle_width_ * 4, 0);
        reticle_uploaded_ = reticle_generation_;
    }
    if (!alpha_blend_) {
        D3D11_BLEND_DESC bd{};
        bd.RenderTarget[0].BlendEnable = TRUE;
        bd.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
        bd.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
        bd.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
        bd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ZERO;
        bd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ONE;
        bd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
        bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
        if (FAILED(gpu_.device->CreateBlendState(&bd, &alpha_blend_))) return;
    }
    const std::uint32_t x = (target_width - reticle_width_) / 2, y = (target_height - reticle_height_) / 2;
    const D3D11_VIEWPORT vp{float(x), float(y), float(reticle_width_), float(reticle_height_), 0.0f, 1.0f};
    const D3D11_RECT scissor{LONG(x), LONG(y), LONG(x + reticle_width_), LONG(y + reticle_height_)};
    ID3D11DeviceContext* c = gpu_.context;
    c->OMSetBlendState(alpha_blend_, nullptr, 0xFFFFFFFFu);
    c->RSSetViewports(1, &vp);
    c->RSSetScissorRects(1, &scissor);
    c->PSSetShaderResources(0, 1, &reticle_view_);
    c->PSSetSamplers(0, 1, &point_);
    c->Draw(3, 0);
    c->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
}

void D3D11Display::DrawOverlay(std::uint32_t target_width, std::uint32_t target_height) {
    std::lock_guard<std::mutex> hold(overlay_lock_);
    if (overlay_.empty() || !overlay_width_ || !overlay_height_) return;
    if (overlay_uploaded_ != overlay_generation_) {
        if (!overlay_texture_ || overlay_texture_width_ != overlay_width_ || overlay_texture_height_ != overlay_height_) {
            Release(overlay_view_);
            Release(overlay_texture_);
            D3D11_TEXTURE2D_DESC td{};
            td.Width = overlay_width_;
            td.Height = overlay_height_;
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            if (FAILED(gpu_.device->CreateTexture2D(&td, nullptr, &overlay_texture_)) ||
                FAILED(gpu_.device->CreateShaderResourceView(overlay_texture_, nullptr, &overlay_view_))) {
                Release(overlay_texture_);
                return;
            }
            overlay_texture_width_ = overlay_width_;
            overlay_texture_height_ = overlay_height_;
        }
        gpu_.context->UpdateSubresource(overlay_texture_, 0, nullptr, overlay_.data(), overlay_width_ * 4, 0);
        overlay_uploaded_ = overlay_generation_;
    }
    std::uint32_t x = 16, y = 16;
    if (overlay_right_.load() && target_width > overlay_width_ + 32) x = target_width - overlay_width_ - 16;
    if (overlay_centred_.load() && target_width > overlay_width_ && target_height > overlay_height_) {
        x = (target_width - overlay_width_) / 2;
        y = (target_height - overlay_height_) / 2;
    }
    if (x + 16 >= target_width) x = 16;
    if (y + 16 >= target_height) y = 16;
    const D3D11_VIEWPORT vp{float(x), float(y), float(overlay_width_), float(overlay_height_), 0.0f, 1.0f};
    const D3D11_RECT scissor{LONG(x), LONG(y), LONG(std::min(target_width, x + overlay_width_)),
                             LONG(std::min(target_height, y + overlay_height_))};
    ID3D11DeviceContext* c = gpu_.context;
    c->RSSetViewports(1, &vp);
    c->RSSetScissorRects(1, &scissor);
    c->PSSetShaderResources(0, 1, &overlay_view_);
    c->PSSetSamplers(0, 1, &point_);
    c->Draw(3, 0);
}

bool D3D11Display::EnsurePostImage(PostImage& image, std::uint32_t width, std::uint32_t height, bool uav,
                                   DXGI_FORMAT format) {
    if (image.texture && image.width == width && image.height == height && image.format == format) return true;
    ReleasePostImage(image);
    D3D11_TEXTURE2D_DESC td{};
    td.Width = width;
    td.Height = height;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = format;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | (uav ? D3D11_BIND_UNORDERED_ACCESS : 0u);
    if (FAILED(gpu_.device->CreateTexture2D(&td, nullptr, &image.texture)) ||
        FAILED(gpu_.device->CreateShaderResourceView(image.texture, nullptr, &image.srv)) ||
        (uav && FAILED(gpu_.device->CreateUnorderedAccessView(image.texture, nullptr, &image.uav)))) {
        ReleasePostImage(image);
        return false;
    }
    image.width = width;
    image.height = height;
    image.format = format;
    return true;
}

void D3D11Display::LetGoSmooth() {
    ReleasePostImage(post_in_);
    ReleasePostImage(post_out_);
    ReleasePostImage(smaa_edges_);
    ReleasePostImage(smaa_weights_);
    for (int i = 0; i < 2; ++i) {
        Release(smaa_table_views_[i]);
        Release(smaa_tables_[i]);
    }
    for (ID3D11ComputeShader*& s : smaa_) Release(s);
    Release(fxaa_);
    Release(downsample_);
    Release(post_params_);
    post_made_ = post_failed_ = false;
}

void D3D11Display::ReleasePostImage(PostImage& image) {
    Release(image.uav);
    Release(image.srv);
    Release(image.texture);
    image.width = image.height = 0;
}

void D3D11Display::Dispatch(ID3D11ComputeShader* shader, std::initializer_list<ID3D11ShaderResourceView*> srvs,
                            ID3D11UnorderedAccessView* uav, UINT uav_slot, const void* params, std::uint32_t width,
                            std::uint32_t height) {
    ID3D11DeviceContext* c = gpu_.context;
    c->UpdateSubresource(post_params_, 0, nullptr, params, 0, 0);
    ID3D11SamplerState* samplers[3] = {linear_, linear_, point_};      // (SMAA's search table: point-sampled)
    c->CSSetShader(shader, nullptr, 0);
    c->CSSetConstantBuffers(0, 1, &post_params_);
    c->CSSetSamplers(0, 3, samplers);
    ID3D11ShaderResourceView* views[3] = {};
    UINT n = 0;
    for (ID3D11ShaderResourceView* v : srvs) views[n++] = v;
    c->CSSetShaderResources(0, n, views);
    c->CSSetUnorderedAccessViews(uav_slot, 1, &uav, nullptr);
    c->Dispatch((width + 7) / 8, (height + 7) / 8, 1);
    ID3D11ShaderResourceView* none[3] = {};
    ID3D11UnorderedAccessView* no_uav = nullptr;
    ID3D11SamplerState* no_samplers[3] = {};
    ID3D11Buffer* no_params = nullptr;
    c->CSSetShaderResources(0, 3, none);
    c->CSSetUnorderedAccessViews(uav_slot, 1, &no_uav, nullptr);
    c->CSSetSamplers(0, 3, no_samplers);
    c->CSSetConstantBuffers(0, 1, &no_params);
}

bool D3D11Display::Smooth(ID3D11ShaderResourceView** picture, std::uint32_t* width, std::uint32_t* height,
                          std::uint32_t* texture_width, std::uint32_t* texture_height, std::uint32_t shown_width,
                          std::uint32_t shown_height) {
#ifdef PS2GPU_D3D11
    const AntiAliasing mode = AntiAliasing(anti_aliasing_.load());
    const bool larger = *width > shown_width || *height > shown_height;
    if (mode == AntiAliasing::kOff || (mode == AntiAliasing::kDownsample && !larger)) return false;
    if (post_failed_) {
        if (post_wait_ && --post_wait_) return false;
        LetGoSmooth();
    }
    ID3D11Device* dev = gpu_.device;
    if (!post_made_) {
        post_made_ = true;
        auto cs = [&](const void* code, std::size_t bytes, ID3D11ComputeShader** out) {
            return SUCCEEDED(dev->CreateComputeShader(code, bytes, nullptr, out));
        };
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = 16;
        bd.Usage = D3D11_USAGE_DEFAULT;
        bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        bool ok = !NoMemory("anti-aliasing") && cs(dxbc_d3d_fxaa, sizeof dxbc_d3d_fxaa, &fxaa_) &&
                  cs(dxbc_d3d_downsample, sizeof dxbc_d3d_downsample, &downsample_) &&
                  cs(dxbc_d3d_smaa_edges, sizeof dxbc_d3d_smaa_edges, &smaa_[0]) &&
                  cs(dxbc_d3d_smaa_weights, sizeof dxbc_d3d_smaa_weights, &smaa_[1]) &&
                  cs(dxbc_d3d_smaa_blend, sizeof dxbc_d3d_smaa_blend, &smaa_[2]) &&
                  SUCCEEDED(dev->CreateBuffer(&bd, nullptr, &post_params_));
        // SMAA's area (RG8) and search (R8) tables.
        const struct { DXGI_FORMAT format; UINT w, h, pitch; const void* bytes; } tables[2] = {
            {DXGI_FORMAT_R8G8_UNORM, AREATEX_WIDTH, AREATEX_HEIGHT, AREATEX_PITCH, areaTexBytes},
            {DXGI_FORMAT_R8_UNORM, SEARCHTEX_WIDTH, SEARCHTEX_HEIGHT, SEARCHTEX_PITCH, searchTexBytes}};
        for (int i = 0; i < 2 && ok; ++i) {
            D3D11_TEXTURE2D_DESC td{};
            td.Width = tables[i].w;
            td.Height = tables[i].h;
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = tables[i].format;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_IMMUTABLE;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            const D3D11_SUBRESOURCE_DATA data{tables[i].bytes, tables[i].pitch, 0};
            ok = SUCCEEDED(dev->CreateTexture2D(&td, &data, &smaa_tables_[i])) &&
                 SUCCEEDED(dev->CreateShaderResourceView(smaa_tables_[i], nullptr, &smaa_table_views_[i]));
        }
        if (!ok) {
            post_failed_ = true, post_wait_ = kAskAgain;
            std::fprintf(stderr, "[display] anti-aliasing's passes could not be made: pictures shown as drawn\n");
            return false;
        }
    }
    const std::uint32_t w = *width, h = *height;
    // The picture's used part, alone, as the passes read it: in its own order of colours (the renderer's are RGBA, one of
    // the processor's BGRA), or the copy would not be made.
    D3D11_SHADER_RESOURCE_VIEW_DESC seen{};
    (*picture)->GetDesc(&seen);
    if (!EnsurePostImage(post_in_, w, h, false, seen.Format == DXGI_FORMAT_B8G8R8A8_UNORM ? seen.Format : DXGI_FORMAT_R8G8B8A8_UNORM))
        return false;
    ID3D11Resource* source = nullptr;
    (*picture)->GetResource(&source);
    const D3D11_BOX box{0, 0, 0, w, h, 1};
    gpu_.context->CopySubresourceRegion(post_in_.texture, 0, 0, 0, 0, source, 0, &box);
    source->Release();
    if (mode == AntiAliasing::kDownsample) {
        if (!EnsurePostImage(post_out_, shown_width, shown_height, true)) return false;
        const struct { float texel[2]; std::int32_t size[2]; } params{{1.0f / float(w), 1.0f / float(h)},
                                                                       {std::int32_t(shown_width), std::int32_t(shown_height)}};
        Dispatch(downsample_, {post_in_.srv}, post_out_.uav, 1, &params, shown_width, shown_height);
        *width = *texture_width = shown_width;
        *height = *texture_height = shown_height;
    } else if (mode == AntiAliasing::kFxaa) {
        if (!EnsurePostImage(post_out_, w, h, true)) return false;
        const struct { float texel[2]; std::int32_t size[2]; } params{{1.0f / float(w), 1.0f / float(h)},
                                                                       {std::int32_t(w), std::int32_t(h)}};
        Dispatch(fxaa_, {post_in_.srv}, post_out_.uav, 1, &params, w, h);
        *texture_width = w;
        *texture_height = h;
    } else {
        if (!EnsurePostImage(post_out_, w, h, true) || !EnsurePostImage(smaa_edges_, w, h, true) ||
            !EnsurePostImage(smaa_weights_, w, h, true))
            return false;
        const float metrics[4] = {1.0f / float(w), 1.0f / float(h), float(w), float(h)};
        // (Pixels with no edge keep what was there: cleared first, as Vulkan's.)
        const float zero[4] = {};
        gpu_.context->ClearUnorderedAccessViewFloat(smaa_edges_.uav, zero);
        gpu_.context->ClearUnorderedAccessViewFloat(smaa_weights_.uav, zero);
        Dispatch(smaa_[0], {post_in_.srv}, smaa_edges_.uav, 3, metrics, w, h);
        Dispatch(smaa_[1], {smaa_edges_.srv, smaa_table_views_[0], smaa_table_views_[1]}, smaa_weights_.uav, 3, metrics,
                 w, h);
        Dispatch(smaa_[2], {post_in_.srv, smaa_weights_.srv}, post_out_.uav, 3, metrics, w, h);
        *texture_width = w;
        *texture_height = h;
    }
    *picture = post_out_.srv;
    return true;
#else
    (void)picture, (void)width, (void)height, (void)texture_width, (void)texture_height, (void)shown_width,
        (void)shown_height;
    return false;
#endif
}

int D3D11Display::CopyPaced(std::uint64_t image, std::uint32_t width, std::uint32_t height) {
    std::uint32_t texture_width = 0, texture_height = 0;
    ID3D11ShaderResourceView* view = d3d11::ImageSrv(image, &texture_width, &texture_height);
    if (!view) return -1;
    int slot = -1;
    {
        std::lock_guard<std::mutex> hold(paced_lock_);
        for (int i = 0; i < kPaced && slot < 0; ++i)
            if (i != held_ && i != taken_ && std::find(ready_.begin(), ready_.end(), i) == ready_.end()) slot = i;
    }
    if (slot < 0) return -1;
    Paced& p = paced_[slot];
    if (!p.texture || p.texture_width != width || p.texture_height != height) {
        Release(p.view);
        Release(p.texture);
        D3D11_TEXTURE2D_DESC td{};
        td.Width = width;
        td.Height = height;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(gpu_.device->CreateTexture2D(&td, nullptr, &p.texture)) ||
            FAILED(gpu_.device->CreateShaderResourceView(p.texture, nullptr, &p.view))) {
            Release(p.texture);
            return -1;
        }
        p.texture_width = width;
        p.texture_height = height;
    }
    ID3D11Resource* source = nullptr;
    view->GetResource(&source);
    const D3D11_BOX box{0, 0, 0, std::min(width, texture_width), std::min(height, texture_height), 1};
    {
        std::lock_guard<std::mutex> context(gpu_.context_lock);
        Stamps* const timed = StampsBegin(true);
        gpu_.context->CopySubresourceRegion(p.texture, 0, 0, 0, 0, source, 0, &box);
        StampsEnd(timed, 1);
    }
    source->Release();
    p.width = width;
    p.height = height;
    p.labels = TakeLabels();
    if (!present_thread_.joinable()) present_thread_ = std::thread([this] { PresentLoop(); });
    return slot;
}

void D3D11Display::Ready(int slot, std::uint64_t due_ns) {
    PresentObserver observer;
    std::uint64_t dropped_due = 0;
    {
        std::lock_guard<std::mutex> hold(paced_lock_);
        // Two wait at the most, as Vulkan's (FrameDue holds a picture back up to two periods of the blanks): with room
        // for one, each picture held back longer than a period was dropped by the next - every second one, for good.
        if (ready_.size() >= 2) {
            dropped_due = paced_[ready_.front()].due_ns;
            ready_.pop_front();
            observer = observer_;
        }
        paced_[slot].due_ns = due_ns;
        ready_.push_back(slot);
    }
    if (observer) observer(dropped_due, 0, true);
    paced_wake_.notify_all();
}

bool D3D11Display::PresentImageAt(std::uint64_t image, int layout, std::uint32_t width, std::uint32_t height,
                                  std::uint64_t due_ns) {
    if (!width || !height || !image) return !closed_;
    const int slot = CopyPaced(image, width, height);
    if (slot < 0) return PresentImage(image, layout, width, height);
    Ready(slot, due_ns);
    return !closed_;
}

int D3D11Display::HoldImage(std::uint64_t image, int layout, std::uint32_t width, std::uint32_t height) {
    (void)layout;
    if (!width || !height || !image) return -1;
    const int slot = CopyPaced(image, width, height);
    if (slot >= 0) {
        std::lock_guard<std::mutex> hold(paced_lock_);
        held_ = slot;
    }
    return slot;
}

void D3D11Display::ShowHeld(int slot, std::uint64_t due_ns) {
    if (slot < 0 || slot >= kPaced) return;
    {
        std::lock_guard<std::mutex> hold(paced_lock_);
        if (held_ == slot) held_ = -1;
    }
    Ready(slot, due_ns);
}

void D3D11Display::PresentLoop() {
    using Clock = std::chrono::steady_clock;
    // Each picture shown at its time: the highest priority (asleep almost always).
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    for (;;) {
        std::uint64_t due_ns;
        {
            std::unique_lock<std::mutex> hold(paced_lock_);
            paced_wake_.wait(hold, [&] { return stop_ || !ready_.empty(); });
            if (stop_) return;
            due_ns = paced_[ready_.front()].due_ns;
        }
        // Asleep until just before it is due, the last moment spun (Windows'
        // sleeps end a millisecond or more late).
        const Clock::time_point due = std::min(Clock::time_point{std::chrono::nanoseconds(due_ns)},
                                               Clock::now() + std::chrono::milliseconds(50));
        if (Clock::now() + std::chrono::microseconds(1500) < due)
            std::this_thread::sleep_until(due - std::chrono::microseconds(1200));
        while (Clock::now() < due) std::this_thread::yield();
        int slot;
        PresentObserver observer;
        {
            std::lock_guard<std::mutex> hold(paced_lock_);
            if (stop_) return;
            if (ready_.empty()) continue;
            slot = ready_.front();
            ready_.pop_front();
            taken_ = slot;
            observer = observer_;
        }
        {
            std::lock_guard<std::mutex> hold(present_lock_);
            // (the wait for the screen before the context is taken: the renderer draws on it meanwhile)
            WaitForScreen();
            std::lock_guard<std::mutex> context(gpu_.context_lock);
            const Paced& p = paced_[slot];
            showing_ = p.labels;
            Show(p.view, p.width, p.height, p.texture_width, p.texture_height);
        }
        if (observer)
            observer(paced_[slot].due_ns,
                     std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
                                       .count()),
                     false);
        {
            std::lock_guard<std::mutex> hold(paced_lock_);
            taken_ = -1;
        }
    }
}

void D3D11Display::CountPresent() {
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> hold(pacing_lock_);
        if (last_present_.time_since_epoch().count()) {
            const double ms = std::chrono::duration<double, std::milli>(now - last_present_).count();
            interval_sum_ += ms;
            interval_squares_ += ms * ms;
            interval_longest_ = std::max(interval_longest_, ms);
            ++presents_;
        }
        last_present_ = now;
    }
    ++fps_presents_;
    if (!fps_since_.time_since_epoch().count()) fps_since_ = now;
    const double seconds = std::chrono::duration<double>(now - fps_since_).count();
    if (seconds >= 0.5) {
        fps_.store(double(fps_presents_) / seconds);
        fps_presents_ = 0;
        fps_since_ = now;
    }
}

Display::Pacing D3D11Display::TakePacing() {
    std::lock_guard<std::mutex> hold(pacing_lock_);
    Pacing p;
    p.presents = presents_;
    if (presents_) {
        p.mean_ms = interval_sum_ / double(presents_);
        p.jitter_ms = std::sqrt(std::max(0.0, interval_squares_ / double(presents_) - p.mean_ms * p.mean_ms));
        p.longest_ms = interval_longest_;
    }
    presents_ = 0;
    interval_sum_ = interval_squares_ = interval_longest_ = 0;
    return p;
}

D3D11Display::~D3D11Display() {
    LetGoParts();
    // (the window, after the swapchain: SdlWindowDisplay's destructor)
}

/* The device lost: everything made on it given back - the renderer's is gone already - and made again on a new one, the
   window kept. */
bool D3D11Display::ResetDevice() {
    LetGoParts();
    gpu_.LetGo();
    {
        std::lock_guard<std::mutex> hold(paced_lock_);
        stop_ = false;
    }
    g_device_lost = false;
    std::string why;
    std::lock_guard<std::mutex> hold(present_lock_);
    if (!gpu_.Init(&why) || !MakeParts()) {
        g_device_lost = true;               // (none to draw with: lost still, for whoever asks)
        std::fprintf(stderr, "[display] the device could not be made again: %s\n", why.empty() ? error().c_str() : why.c_str());
        return false;
    }
    std::fprintf(stderr, "[display] the device made again (%s)\n", describe_.c_str());
    return true;
}

void D3D11Display::LetGoParts() {
    {
        std::lock_guard<std::mutex> hold(paced_lock_);
        stop_ = true;
    }
    paced_wake_.notify_all();
    if (present_thread_.joinable()) present_thread_.join();
    ready_.clear(), held_ = taken_ = -1;
    for (Paced& p : paced_) {
        Release(p.view);
        Release(p.texture);
        p = {};
    }
    for (Stamps& s : stamps_) {
        Release(s.clock);
        for (ID3D11Query*& q : s.at) Release(q);
        s = {};
    }
    if (gpu_.context) {
        gpu_.context->ClearState();
        gpu_.context->Flush();
    }
    Release(overlay_view_);
    Release(overlay_texture_);
    Release(over_blend_);
    Release(page_view_);
    Release(page_ps_);
    Release(page_light_);
    Release(reticle_view_);
    Release(reticle_texture_);
    Release(alpha_blend_);
    LetGoSmooth();
    Release(picture_view_);
    Release(picture_);
    Release(linear_);
    Release(point_);
    Release(ps_);
    Release(vs_);
    Release(back_);
    if (swapchain_) {
        swapchain_->SetFullscreenState(FALSE, nullptr);
        Release(swapchain_);
    }
    if (waitable_) CloseHandle(waitable_);
    waitable_ = nullptr, waited_ = false;
    if (gpu_.context) gpu_.context->Flush();        // (the window has one swapchain at a time: this one gone for good)
    picture_width_ = picture_height_ = overlay_texture_width_ = overlay_texture_height_ = 0;
    reticle_texture_width_ = reticle_texture_height_ = back_width_ = back_height_ = 0;
    overlay_uploaded_ = reticle_uploaded_ = page_made_ = 0;
    not_sized_ = 0;
}

}  // namespace

std::unique_ptr<Display> CreateD3D11Display(const char* title, int width, int height, std::string* error) {
    auto display = std::make_unique<D3D11Display>();
    if (!display->Init(title, width, height)) {
        if (error) *error = display->error();
        return nullptr;
    }
    return display;
}

}  // namespace ps2gpu

#else  // !_WIN32

#include "ps2gpu/display.h"

namespace ps2gpu {
std::unique_ptr<Display> CreateD3D11Display(const char*, int, int, std::string* error) {
    if (error) *error = "Direct3D 11 is Windows's";
    return nullptr;
}
}  // namespace ps2gpu

#endif
