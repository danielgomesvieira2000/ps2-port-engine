/* D3D11Gpu: a Direct3D 11 device and its immediate context - the D3D11
   display's, and what a D3D11 GS renderer draws with (Gpu::Api::kD3D11).
   Windows only. */

#ifndef PS2GPU_D3D11_GPU_H
#define PS2GPU_D3D11_GPU_H

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11_1.h>
#include <dxgi1_2.h>
#undef small

#include <memory>
#include <mutex>
#include <string>

#include "gfx.h"
#include "ps2gpu/gs_renderer.h"

namespace ps2gpu {

class D3D11Gpu final : public Gpu {
public:
    ~D3D11Gpu() override;
    /* A hardware device at feature level 11_0 or above (11_1 where there is
       one), on PS2HOST_GPU's adapter if it names one, else the first. */
    bool Init(std::string* error);
    /* All of it given back (the device lost: Init makes another). */
    void LetGo();
    std::string Describe() const override { return describe_; }
    Api api() const override { return Api::kD3D11; }

    ID3D11Device* device = nullptr;
    ID3D11DeviceContext* context = nullptr;
    IDXGIFactory2* factory = nullptr;
    IDXGIAdapter1* adapter = nullptr;
    D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
    /* The immediate context is one thread's at a time: the display's
       presents and the renderer's work hold this. */
    std::mutex context_lock;
    /* What is in the view's image is not needed any more: the GPU neither loads nor keeps it (Direct3D 11.1; else
       nothing). Under the context's lock. */
    void Discard(ID3D11View* view) {
        if (context1) context1->DiscardView(view);
    }
    ID3D11DeviceContext1* context1 = nullptr;       // null before Direct3D 11.1
    ID3D11RasterizerState* scissored = nullptr;     // no culling, scissor on
    bool logic_op = false;          // D3D11.1's output-merger logic ops (UNORM targets: OutputMergerLogicOp)
    /* The renderers' device on this one (gfx_d3d11.cpp): made by
       CreateD3D11GsRenderer. */
    std::unique_ptr<gfx::Device> renderers;

private:
    std::string describe_;
};

/* Whether the device is there still; the first time it is not - the driver was reset or changed, the GPU taken away -
   it counts as lost (gpu_shared.h), and its renderer and display are made again. Any thread. */
bool NoteRemoved(ID3D11Device* device);

/* gfx on this device (gfx_d3d11.cpp); an image of its (Device::NativeImage)
   as the display shows it (its whole, sampled; its size). */
namespace d3d11 {
std::unique_ptr<gfx::Device> MakeDevice(D3D11Gpu& gpu, std::string* error);
ID3D11ShaderResourceView* ImageSrv(std::uint64_t image, std::uint32_t* width, std::uint32_t* height);
}  // namespace d3d11

}  // namespace ps2gpu

#endif  // _WIN32
#endif  // PS2GPU_D3D11_GPU_H
