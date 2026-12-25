/*
 * The GS renderer on Direct3D 11 (BACKENDS_ROADMAP.md, X3): the one renderer
 * (gs_renderer.cpp) on gfx's Direct3D 11 device (gfx_d3d11.cpp), which is the
 * D3D11 display's. What it cannot do there (a pipeline with no HLSL) it goes
 * without, as on a Vulkan device without that feature.
 */

#include "gfx.h"
#include "gpu_shared.h"

#ifdef _WIN32
#include "d3d11_gpu.h"
#endif

namespace ps2gpu {

std::unique_ptr<Gpu> CreateD3D11Gpu(std::string* error) {
#if defined(_WIN32) && defined(PS2GPU_D3D11)
    auto gpu = std::make_unique<D3D11Gpu>();
    if (!gpu->Init(error)) return nullptr;
    return gpu;
#else
    if (error) *error = "no Direct3D 11 in this build";
    return nullptr;
#endif
}

std::unique_ptr<GsRenderer> CreateD3D11GsRenderer(Gpu& gpu, std::string* error) {
#if defined(_WIN32) && defined(PS2GPU_D3D11)
    auto& d3d = static_cast<D3D11Gpu&>(gpu);
    if (!d3d.renderers) d3d.renderers = d3d11::MakeDevice(d3d, error);
    return d3d.renderers ? MakeGsRenderer(*d3d.renderers, error) : nullptr;
#else
    (void)gpu;
    if (error) *error = "no Direct3D 11 GS renderer in this build";
    return nullptr;
#endif
}

}  // namespace ps2gpu
