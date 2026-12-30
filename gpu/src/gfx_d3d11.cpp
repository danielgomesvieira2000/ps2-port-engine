/*
 * gfx on Direct3D 11 (gfx.h): D3D11Device and its command lists, on the
 * D3D11 display's device - the renderers above the same as on Vulkan, so the
 * two draw the same pictures by the same rules.
 *
 *   - images are textures, views their SRVs, UAVs, RTVs and DSVs (made when
 *     first used); an RGBA8 storage image is also a R32_UINT UAV (the
 *     swizzle's words: feature level 11_0 loads no RGBA8 from a UAV);
 *   - host memory is the process's own: a buffer in it is copied to its GPU
 *     twin when the GPU reads it (a draw's vertices, a copy's source); what
 *     the GPU copies into it is read back through a staging resource when
 *     its submission is waited for (Caps::copies_host_memory);
 *   - pipelines are their shaders - the fxc-compiled HLSL of the same GLSL,
 *     found by the SPIR-V the renderer hands over (gpu/CMakeLists.txt's
 *     ps2gpu_hlsl) - and the blend, rasterizer, depth-stencil and input
 *     layout states their descriptions say; a compute shader's constants
 *     are left to the shader's defaults (the whole shader: the same
 *     pictures);
 *   - descriptor set s's slot b is register s * 7 + b of the kind the
 *     shader declares (the HLSL's reflection says t, u or s); pushed
 *     constants are constant buffer b0;
 *   - a command list is a list of steps, run on the immediate context when
 *     it is submitted; barriers are Direct3D 11's own business.
 *
 * What it does not do fails as a device without the feature would (a
 * pipeline whose shader has no HLSL is not made: the renderer then goes
 * without) and is said once in the log.
 */

#if defined(_WIN32) && defined(PS2GPU_D3D11)

#include "gfx.h"
#include "gpu_shared.h"
#include "d3d11_gpu.h"
#include "whole_file.h"
#include "ps2gpu/render_census.h"

#include <condition_variable>
#include <d3d11_4.h>
#include <d3dcompiler.h>
#pragma comment(lib, "d3dcompiler.lib")

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <tuple>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

// The SPIR-V the renderer hands over, and the HLSL compiled from the same GLSL.
#include "gs_vert.h"
#include "gs_frag.h"
#include "gs_frag_single.h"
#include "gs_frag_blend.h"
#include "date_vert.h"
#include "date_frag.h"
#include "depth_load_frag.h"
#include "swizzle_comp.h"
#include "swizzle_image_comp.h"
#include "swizzle_depth_comp.h"
#include "decode_comp.h"
#include "decode_image_comp.h"
#include "mipgen_comp.h"
#include "patch_comp.h"
#include "d3d_gs_vert_dxbc.h"
#include "world_vert.h"
#include "flat_vert.h"
#include "flat_frag.h"
#include "flat_holes_frag.h"
#include "flat_under_frag.h"
#include "world_under_frag.h"
#include "world_soft_frag.h"
#include "world_frag.h"
#include "world_holes_frag.h"
#include "world_detail_frag.h"
#include "world_holes_detail_frag.h"
#include "figure_vert.h"
#include "figure_frag.h"
#include "figure_holes_frag.h"
#include "figure_detail_frag.h"
#include "figure_holes_detail_frag.h"
#include "world_shadow_vert.h"
#include "thing_shadow_vert.h"
#include "world_shadow_frag.h"
#include "scene_shadows_comp.h"
#include "scene_shadows_light_comp.h"
#include "d3d_world_vert_dxbc.h"
#include "d3d_flat_vert_dxbc.h"
#include "d3d_flat_frag_dxbc.h"
#include "d3d_flat_holes_frag_dxbc.h"
#include "d3d_flat_under_frag_dxbc.h"
#include "d3d_world_under_frag_dxbc.h"
#include "d3d_world_soft_frag_dxbc.h"
#include "d3d_world_frag_dxbc.h"
#include "d3d_world_holes_frag_dxbc.h"
#include "d3d_world_detail_frag_dxbc.h"
#include "d3d_world_holes_detail_frag_dxbc.h"
#include "d3d_figure_vert_dxbc.h"
#include "d3d_figure_frag_dxbc.h"
#include "d3d_figure_holes_frag_dxbc.h"
#include "d3d_figure_detail_frag_dxbc.h"
#include "d3d_figure_holes_detail_frag_dxbc.h"
#include "d3d_world_shadow_vert_dxbc.h"
#include "d3d_thing_shadow_vert_dxbc.h"
#include "d3d_world_shadow_frag_dxbc.h"
#include "d3d_scene_shadows_dxbc.h"
#include "d3d_scene_shadows_light_dxbc.h"
#include "d3d_gs_frag_dxbc.h"
#include "d3d_gs_frag_single_dxbc.h"
#include "d3d_gs_frag_blend_dxbc.h"
#include "d3d_gs_frag_uint_dxbc.h"
#include "d3d_gs_frag_hlsl.h"
#include "d3d_gs_frag_single_hlsl.h"
#include "d3d_gs_frag_blend_hlsl.h"
#include "d3d_gs_frag_uint_hlsl.h"
#include "gs_mesh_clip_vert.h"
#include "gs_mesh_gen_clip_vert.h"
#include "gs_mesh_chars_gen_vert.h"
#include "gs_mesh_chars_vert.h"
#include "gs_mesh_rw_nofma_vert.h"
#include "gs_mesh_rw_gen_nofma_vert.h"
#include "gs_mesh_enh_vert.h"
#include "gs_mesh_chars_enh_vert.h"
#include "gs_frag_lit.h"
#include "gs_frag_single_lit.h"
#include "gs_frag_blend_lit.h"
#include "d3d_gs_mesh_vert_dxbc.h"
#include "d3d_gs_mesh_gen_vert_dxbc.h"
#include "d3d_gs_mesh_chars_gen_vert_dxbc.h"
#include "d3d_gs_mesh_chars_vert_dxbc.h"
#include "d3d_gs_mesh_rw_vert_dxbc.h"
#include "d3d_gs_mesh_rw_gen_vert_dxbc.h"
#include "d3d_gs_mesh_enh_vert_dxbc.h"
#include "d3d_gs_mesh_chars_enh_vert_dxbc.h"
#include "d3d_gs_frag_lit_dxbc.h"
#include "d3d_gs_frag_single_lit_dxbc.h"
#include "d3d_gs_frag_blend_lit_dxbc.h"
#include "d3d_gs_frag_uint_lit_dxbc.h"
#include "d3d_gs_frag_lit_hlsl.h"
#include "d3d_gs_frag_single_lit_hlsl.h"
#include "d3d_gs_frag_blend_lit_hlsl.h"
#include "d3d_gs_frag_uint_lit_hlsl.h"
#include "d3d_gs_mesh_fused_vert_dxbc.h"
#include "d3d_gs_mesh_chars_fused_vert_dxbc.h"
#include "d3d_gs_mesh_rw_fused_vert_dxbc.h"
#include "d3d_gs_mesh_enh_fused_vert_dxbc.h"
#include "d3d_gs_mesh_chars_enh_fused_vert_dxbc.h"
#include "d3d_date_vert_dxbc.h"
#include "d3d_date_frag_dxbc.h"
#include "d3d_depth_load_frag_dxbc.h"
#include "d3d_swizzle_dxbc.h"
#include "d3d_swizzle_image_dxbc.h"
#include "d3d_swizzle_depth_dxbc.h"
#include "d3d_decode_dxbc.h"
#include "d3d_decode_image_dxbc.h"
#include "d3d_mipgen_dxbc.h"
#include "d3d_patch_dxbc.h"
#include "shuffle_comp.h"
#include "d3d_shuffle_dxbc.h"
#include "effects_0.h"
#include "d3d_effects_0_dxbc.h"
#include "effects_1.h"
#include "d3d_effects_1_dxbc.h"
#include "effects_2.h"
#include "d3d_effects_2_dxbc.h"
#include "effects_3.h"
#include "d3d_effects_3_dxbc.h"
#include "effects_4.h"
#include "d3d_effects_4_dxbc.h"
#include "effects_5.h"
#include "d3d_effects_5_dxbc.h"
#include "effects_6.h"
#include "d3d_effects_6_dxbc.h"
#include "effects_7.h"
#include "d3d_effects_7_dxbc.h"
#include "effects_8.h"
#include "d3d_effects_8_dxbc.h"
#include "effects_9.h"
#include "d3d_effects_9_dxbc.h"
#include "effects_10.h"
#include "d3d_effects_10_dxbc.h"
#include "effects_11.h"
#include "d3d_effects_11_dxbc.h"
#include "effects_12.h"
#include "d3d_effects_12_dxbc.h"
#include "effects_13.h"
#include "d3d_effects_13_dxbc.h"
#include "effects_14.h"
#include "d3d_effects_14_dxbc.h"
#include "effects_15.h"
#include "d3d_effects_15_dxbc.h"
#include "effects_16.h"
#include "d3d_effects_16_dxbc.h"
#include "effects_17.h"
#include "d3d_effects_17_dxbc.h"
#include "effects_18.h"
#include "d3d_effects_18_dxbc.h"
#include "effects_19.h"
#include "d3d_effects_19_dxbc.h"
#include "effects_20.h"
#include "d3d_effects_20_dxbc.h"
#include "effects_21.h"
#include "d3d_effects_21_dxbc.h"
#include "effects_22.h"
#include "d3d_effects_22_dxbc.h"
#include "effects_23.h"
#include "d3d_effects_23_dxbc.h"
#include "effects_24.h"
#include "d3d_effects_24_dxbc.h"
#include "effects_25.h"
#include "d3d_effects_25_dxbc.h"
#include "effects_26.h"
#include "d3d_effects_26_dxbc.h"
#include "effects_27.h"
#include "d3d_effects_27_dxbc.h"
#include "effects_28.h"
#include "d3d_effects_28_dxbc.h"
#include "effects_29.h"
#include "d3d_effects_29_dxbc.h"
#include "effects_30.h"
#include "d3d_effects_30_dxbc.h"
#include "effects_31.h"
#include "d3d_effects_31_dxbc.h"
#include "figure_motion_vert.h"
#include "figure_motion_frag.h"
#include "d3d_figure_motion_vert_dxbc.h"
#include "d3d_figure_motion_frag_dxbc.h"

namespace ps2gpu {
namespace d3d11 {

using render_census::Add;

namespace {

D3D11Gpu* g_gpu = nullptr;

template <typename T>
void Release(T*& p) {
    if (p) p->Release();
    p = nullptr;
}

void Unsupported(const char* what) {
    static std::mutex lock;
    static std::set<std::string> said;
    std::lock_guard<std::mutex> hold(lock);
    if (said.insert(what).second) std::fprintf(stderr, "[d3d11] not done: %s\n", what);
}

std::uint64_t Fnv(const void* data, std::size_t bytes) {
    std::uint64_t h = 0xCBF29CE484222325ull;
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 0x100000001B3ull;
    }
    return h;
}

// ------------------------------------------------------------------ objects

struct Buffer {
    std::uint64_t size = 0;
    std::uint32_t use = 0;                  // gfx::Use
    bool in_host = false;
    std::vector<std::uint8_t> memory;       // a host buffer's
    ID3D11Buffer* gpu = nullptr;            // the GPU's (a host buffer's twin, when the GPU reads it)
    bool dynamic = false, mapped_once = false;      // a DYNAMIC twin (MakeGpuBuffer), and mapped before
    // Its host writes said by HostWrote (the native meshes' blocks: 32 MB, a mesh written once and
    // drawn for many pictures): copied to the twin then, not the parts drawn at every submission.
    bool flushed = false;
    std::map<std::pair<std::uint64_t, std::uint64_t>, ID3D11ShaderResourceView*> srvs;
    std::map<std::pair<std::uint64_t, std::uint64_t>, ID3D11UnorderedAccessView*> uavs;
    bool host() const { return in_host; }
    std::uint8_t* bytes() { return memory.data(); }
};

struct Image {
    gfx::Format format = gfx::Format::kNone;
    std::uint32_t width = 0, height = 0, levels = 1;
    std::uint32_t use = 0;                  // gfx::Use
    ID3D11Texture2D* texture = nullptr;
    bool depth = false;
};

struct View {
    Image* image = nullptr;
    gfx::Format format = gfx::Format::kNone;
    std::uint32_t aspect = 0;               // gfx::Aspect
    std::uint32_t base = 0, levels = 1;
    ID3D11ShaderResourceView* srv = nullptr;
    ID3D11UnorderedAccessView* uav_float = nullptr;
    ID3D11UnorderedAccessView* uav_uint = nullptr;
    ID3D11RenderTargetView* rtv = nullptr;
    ID3D11RenderTargetView* rtv_uint = nullptr;     // (an RGBA8 image's, for logic ops)
    ID3D11DepthStencilView* dsv = nullptr;
    bool made_srv = false;
};

struct Sampler {
    ID3D11SamplerState* state = nullptr;
};

struct Slot;
std::vector<Slot> Reflect(const void* dxbc, std::size_t bytes);

struct Descriptor {
    gfx::Binding type = gfx::Binding::kSampledImage;
    View* view = nullptr;
    Sampler* sampler = nullptr;
    Buffer* buffer = nullptr;
    std::uint64_t offset = 0, range = 0;    // (range 0: to the end)
};

struct DescriptorSet {
    std::map<std::uint32_t, Descriptor> bindings;
};
/* Counts descriptor writes: a stage's resources bound from sets that have
   not been written since are as they were. */
std::atomic<std::uint64_t> g_descriptor_version{1};

struct DescriptorPool {
    std::set<DescriptorSet*> sets;
};

struct ShaderModule {
    const void* dxbc = nullptr;             // null: no HLSL for it
    std::size_t dxbc_bytes = 0;
    // gs.frag's colour as bytes (UINT_OUTPUT), for a pipeline with a logic op.
    const void* uint_dxbc = nullptr;
    std::size_t uint_dxbc_bytes = 0;
    // The HLSL (gs.frag's), compiled again for a pipeline's specialisation
    // (Specialised); and its UINT_OUTPUT's.
    const char* hlsl = nullptr;
    const char* uint_hlsl = nullptr;
};

/* A pipeline's specialisation of gs.frag (its kFeatures, constant 0)
   compiled from its HLSL: the whole shader - every feature, its loops
   unrolled by fxc - is 490 KB of DXBC, a variant a twentieth to a third of
   it, and on an integrated GPU the whole one halved the rate. Compiled on
   the thread making the pipeline (a player's: the pipeline workers, the
   whole shader drawing meanwhile), kept in memory and in files beside the
   pipeline cache (else in %TEMP%), by the HLSL's hash and the value. */
struct Variant {
    std::vector<std::uint8_t> dxbc;
};
std::mutex g_variants_lock;
std::condition_variable g_variants_made;
std::map<std::tuple<const char*, std::uint32_t, bool>, std::shared_ptr<Variant>> g_variants;    // (null: another thread's at it)

std::filesystem::path VariantDir() {
    std::filesystem::path dir = PipelineCacheDir();
    if (dir.empty()) {
        const char* temp = std::getenv("TEMP");
        dir = std::filesystem::path(temp ? temp : ".") / "ps2gpu_d3d11";
    } else {
        dir /= "d3d11_shaders";
    }
    std::error_code ignored;
    std::filesystem::create_directories(dir, ignored);
    return dir;
}

/* Whether a kept shader is all there: Direct3D's container - its name, and its own size at byte 24 (its checksum
   Direct3D looks at itself). */
bool WholeDxbc(const std::vector<std::uint8_t>& code) {
    std::uint32_t size = 0;
    if (code.size() < 32 || std::memcmp(code.data(), "DXBC", 4) != 0) return false;
    std::memcpy(&size, code.data() + 24, 4);
    return size == code.size();
}

std::shared_ptr<Variant> Specialised(const char* hlsl, std::uint32_t value, bool tags) {
    {
        std::unique_lock<std::mutex> hold(g_variants_lock);
        std::shared_ptr<Variant>& at = g_variants[{hlsl, value, tags}];
        static std::set<const void*> asked;
        if (!asked.insert(&at).second) {
            g_variants_made.wait(hold, [&] { return at != nullptr; });
            return at;
        }
    }
    auto v = std::make_shared<Variant>();
    const std::size_t length = std::strlen(hlsl);
    char name[64];
    std::snprintf(name, sizeof name, "%016llx_%08x%s.dxbc", static_cast<unsigned long long>(Fnv(hlsl, length)), value,
                  tags ? "" : "_plain");
    const std::filesystem::path file = VariantDir() / name;
    if (std::ifstream in{file, std::ios::binary}) v->dxbc.assign(std::istreambuf_iterator<char>(in), {});
    if (!v->dxbc.empty() && !WholeDxbc(v->dxbc)) {
        std::fprintf(stderr, "[d3d11] a damaged shader in the cache (%s): made again\n", name);
        v->dxbc.clear();
    }
    if (v->dxbc.empty()) {
        char define[32];
        std::snprintf(define, sizeof define, "%uu", value);
        const D3D_SHADER_MACRO macros[] = {{"SPIRV_CROSS_CONSTANT_ID_0", define},
                                           {"SPIRV_CROSS_CONSTANT_ID_1", tags ? "1u" : "0u"},
                                           {nullptr, nullptr}};
        ID3DBlob* code = nullptr;
        ID3DBlob* errors = nullptr;
        const auto began = std::chrono::steady_clock::now();
        if (SUCCEEDED(D3DCompile(hlsl, length, "gs.frag", macros, nullptr, "main", "ps_5_0",
                                 D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &errors))) {
            const auto* bytes = static_cast<const std::uint8_t*>(code->GetBufferPointer());
            v->dxbc.assign(bytes, bytes + code->GetBufferSize());
            PutWhole(file, v->dxbc.data(), v->dxbc.size());
            static const bool log = std::getenv("PS2HOST_PIPELINE_LOG") != nullptr;
            if (log)
                std::fprintf(stderr, "[d3d11] gs.frag for features %03X%s: %zu KB, compiled in %.0f ms\n", unsigned(value & 0xFFF),
                             tags ? " with the tags" : "", v->dxbc.size() / 1024,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
        } else {
            if (errors) std::fprintf(stderr, "%s\n", static_cast<const char*>(errors->GetBufferPointer()));
            Unsupported("a specialisation of gs.frag that fxc did not compile (the whole shader draws)");
        }
        Release(code);
        Release(errors);
    }
    {
        std::lock_guard<std::mutex> hold(g_variants_lock);
        g_variants[{hlsl, value, tags}] = v;
    }
    g_variants_made.notify_all();
    return v;
}

/* Whether a vertex shader's mad is a fused multiply-add here. Direct3D 11 leaves it to the GPU (either rounding is
   allowed), and the native meshes' vertex shaders need a product's exact error (gs_mesh_common.glsl): by one mad where it
   is fused, else by Dekker's splitting, several times the work. Tried once on the device: products of 1,024 pairs, each
   one's error drawn as a point and compared with the processor's fma. */
const char kFusedProbe[] = R"(
cbuffer Bits : register(b0) { uint4 k; };
struct Out { float4 at : SV_Position; nointerpolation uint bits : TEXCOORD0; };
Out vs_main(uint id : SV_VertexID) {
    const uint ha = (id + 1) * k.x, hb = (id + 1) * k.y;
    const float a = asfloat((ha & 0x807FFFFF) | (112 + (ha >> 23) % 30) << 23), b = asfloat((hb & 0x807FFFFF) | (112 + (hb >> 23) % 30) << 23);
    precise float r = a * b;
    precise float e = mad(a, b, -r);
    Out o;
    o.at = float4((id + 0.5) / 512.0 - 1.0, 0, 0, 1);
    o.bits = asuint(e);
    return o;
}
uint ps_main(Out i) : SV_Target { return i.bits; }
)";
constexpr UINT kProbes = 1024;

template <typename T>
struct Held {                               // (released as it goes)
    T* p = nullptr;
    ~Held() { if (p) p->Release(); }
};

bool ProbeFused() {
    ID3D11Device* dev = g_gpu->device;
    ID3D11DeviceContext* c = g_gpu->context;
    Held<ID3DBlob> vs_code, ps_code;
    Held<ID3D11VertexShader> vs;
    Held<ID3D11PixelShader> ps;
    Held<ID3D11Buffer> bits;
    Held<ID3D11Texture2D> target, staging;
    Held<ID3D11RenderTargetView> view;
    const std::uint32_t k[4] = {0x9E3779B1u, 0x85EBCA77u, 0, 0};
    const D3D11_SUBRESOURCE_DATA data{k, 0, 0};
    const D3D11_BUFFER_DESC bd{sizeof k, D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    D3D11_TEXTURE2D_DESC td{};
    td.Width = kProbes;
    td.Height = td.MipLevels = td.ArraySize = td.SampleDesc.Count = 1;
    td.Format = DXGI_FORMAT_R32_UINT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET;
    D3D11_TEXTURE2D_DESC sd = td;
    sd.BindFlags = 0;
    sd.Usage = D3D11_USAGE_STAGING;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    constexpr UINT kBest = D3DCOMPILE_OPTIMIZATION_LEVEL3;
    if (FAILED(D3DCompile(kFusedProbe, sizeof kFusedProbe - 1, "fused", nullptr, nullptr, "vs_main", "vs_5_0", kBest, 0, &vs_code.p, nullptr)) ||
        FAILED(D3DCompile(kFusedProbe, sizeof kFusedProbe - 1, "fused", nullptr, nullptr, "ps_main", "ps_5_0", kBest, 0, &ps_code.p, nullptr)) ||
        FAILED(dev->CreateVertexShader(vs_code.p->GetBufferPointer(), vs_code.p->GetBufferSize(), nullptr, &vs.p)) ||
        FAILED(dev->CreatePixelShader(ps_code.p->GetBufferPointer(), ps_code.p->GetBufferSize(), nullptr, &ps.p)) ||
        FAILED(dev->CreateBuffer(&bd, &data, &bits.p)) || FAILED(dev->CreateTexture2D(&td, nullptr, &target.p)) ||
        FAILED(dev->CreateTexture2D(&sd, nullptr, &staging.p)) ||
        FAILED(dev->CreateRenderTargetView(target.p, nullptr, &view.p)))
        return false;
    const float clear[4] = {};
    const D3D11_VIEWPORT vp{0, 0, float(kProbes), 1, 0, 1};
    c->ClearState();
    c->ClearRenderTargetView(view.p, clear);
    c->OMSetRenderTargets(1, &view.p, nullptr);
    c->RSSetViewports(1, &vp);
    c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_POINTLIST);
    c->VSSetShader(vs.p, nullptr, 0);
    c->VSSetConstantBuffers(0, 1, &bits.p);
    c->PSSetShader(ps.p, nullptr, 0);
    c->Draw(kProbes, 0);
    c->ClearState();
    c->CopyResource(staging.p, target.p);
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(c->Map(staging.p, 0, D3D11_MAP_READ, 0, &m))) return false;
    bool fused = true;
    for (UINT id = 0; id < kProbes && fused; ++id) {
        const auto value = [](std::uint32_t h) {
            const std::uint32_t w = (h & 0x807FFFFFu) | (112 + (h >> 23) % 30) << 23;
            float f;
            std::memcpy(&f, &w, 4);
            return f;
        };
        const float a = value((id + 1) * k[0]), b = value((id + 1) * k[1]);
        const volatile float r = a * b;
        const float e = std::fma(a, b, -r);
        float drawn;
        std::memcpy(&drawn, static_cast<const std::uint8_t*>(m.pData) + id * 4, 4);
        fused = drawn == e;                 // (a zero's sign aside)
    }
    c->Unmap(staging.p, 0);
    return fused;
}
/* (Asked as the renderer's shaders are made: on its thread, before anything is drawn.) */
int g_fused = -1;                           // (-1: not asked of this device yet)
bool Fused() {
    std::lock_guard<std::mutex> hold(g_gpu->context_lock);
    if (g_fused < 0) {
        const char* e = std::getenv("PS2HOST_D3D11_FUSED");             // (0, 1: to compare)
        const bool found = ProbeFused();
        std::fprintf(stderr, "[d3d11] a vertex shader's multiply-add is %s%s\n", found ? "fused" : "not fused", e ? " (PS2HOST_D3D11_FUSED set)" : "");
        g_fused = e && *e ? *e == '1' : found;
    }
    return g_fused == 1;
}

/* A shader's resources by register, from its reflection. */
struct Slot {
    D3D_SHADER_INPUT_TYPE type;
    std::uint32_t reg;
    bool uint_uav = false;                  // a typed UAV of uints (the words view)
};

/* A pixel shader and what it reads, by register. */
struct MadeShader {
    ID3D11PixelShader* shader = nullptr;
    std::vector<Slot> slots;
};
MadeShader MakePixelShader(const void* code, std::size_t bytes) {
    MadeShader made;
    if (FAILED(g_gpu->device->CreatePixelShader(code, bytes, nullptr, &made.shader))) made.shader = nullptr;
    else made.slots = Reflect(code, bytes);
    return made;
}
/* The whole gs.frag, one for all pipelines (490 KB for the driver to compile): what draws until a variant is there. */
std::mutex g_whole_shaders_lock;
std::map<const void*, MadeShader> g_whole_shaders;
MadeShader WholeShader(const void* code, std::size_t bytes, bool made_only = false) {
    std::lock_guard<std::mutex> hold(g_whole_shaders_lock);
    auto found = g_whole_shaders.find(code);
    if (found == g_whole_shaders.end() && made_only) return {};
    if (found == g_whole_shaders.end()) found = g_whole_shaders.emplace(code, MakePixelShader(code, bytes)).first;
    if (found->second.shader) found->second.shader->AddRef();
    return found->second;
}

struct Pipeline {
    bool compute = false;
    ID3D11ComputeShader* cs = nullptr;
    ID3D11VertexShader* vs = nullptr;
    ID3D11PixelShader* ps = nullptr;
    ID3D11InputLayout* layout = nullptr;
    ID3D11BlendState* blend = nullptr;
    float blend_constant = 0.0f;
    std::vector<Slot> vs_slots, ps_slots, cs_slots;
    /* gs.frag without a game's tags (its kTags 0), for the draws whose blend_ops carry none; `ps` is then the whole
       shader, or none, until a draw with a tag asked for the variant with them (Tagged). Null: `ps` draws everything. */
    ID3D11PixelShader* plain = nullptr;
    std::vector<Slot> plain_slots;
    const char* hlsl = nullptr;
    std::uint32_t features = 0;
    bool tagged_asked = false;
    std::future<MadeShader> tagged;
    std::uint32_t strides[4] = {};
    // Depth and stencil as made, or the command list's (dynamic:
    // GraphicsDesc::set_depth_stencil).
    bool depth_test = false, depth_write = false, stencil_test = false;
    gfx::Compare depth_compare = gfx::Compare::kAlways;
    gfx::Stencil stencil;
    bool dynamic = false;
    bool logic = false;                     // a logic op: drawn into the target's UINT view
    bool dyn_stride = false;                // GraphicsDesc::set_strides: the strides bound stay
};

/* Its variant with the tags made aside. */
void MakeTagged(Pipeline* p, std::launch how) {
    p->tagged_asked = true;
    p->tagged = std::async(how, [hlsl = p->hlsl, features = p->features] {
        const std::shared_ptr<Variant> v = Specialised(hlsl, features, true);
        return v->dxbc.empty() ? MadeShader{} : MakePixelShader(v->dxbc.data(), v->dxbc.size());
    });
    if (how == std::launch::deferred) p->tagged.wait();
}

/* A read-back: what the GPU copied into a staging resource, to go into host
   memory once waited for. */
struct Readback {
    ID3D11Resource* staging = nullptr;
    std::uint8_t* to = nullptr;
    std::uint32_t row_bytes = 0, rows = 0, dst_pitch = 0, texel = 0, keep = 0;   // keep: bytes of each texel kept
    bool buffer = false;
};

struct Exec;
using Step = std::function<void(Exec&)>;

/* Timestamps (GpuBusyNanoseconds, PS2HOST_GPU_PROFILE): a timestamp query
   each, read with the disjoint query around its submission - its ticks a
   second, and whether the GPU's clock held. Read as nanoseconds (the device's
   ticks a second divided out). */
struct Disjoint {
    ID3D11Query* query = nullptr;
    ~Disjoint() { if (query) query->Release(); }
};
struct QueryPool {
    std::vector<ID3D11Query*> queries;
    std::vector<std::shared_ptr<Disjoint>> of;      // each one's submission
};

struct CommandBuffer final : gfx::Commands {
    std::vector<Step> steps;
    /* The host buffers its draws read, the part of each (lo, hi): copied to
       their GPU twins once as the buffer is submitted, not a draw at a time
       (a race's thousands of batches). Kept from what is recorded: the
       vertex buffers and strides bound, as the steps will have them. */
    std::map<Buffer*, std::pair<std::uint64_t, std::uint64_t>> uploads;
    struct Bound { Buffer* buffer = nullptr; std::uint64_t offset = 0; std::uint32_t stride = 0; } bound[4];
    struct BoundIndex { Buffer* buffer = nullptr; std::uint64_t offset = 0; } index;
    void Reads(Buffer* b, std::uint64_t lo, std::uint64_t hi) {
        if (!b || !b->host() || b->flushed || hi <= lo) return;
        auto [at, made] = uploads.try_emplace(b, lo, hi);
        if (!made) {
            at->second.first = std::min(at->second.first, lo);
            at->second.second = std::max(at->second.second, hi);
        }
    }
    void Clear() {
        steps.clear();
        uploads.clear();
        for (Bound& b : bound) b = Bound{};
        index = BoundIndex{};
    }

    void Barrier(gfx::Scope, gfx::Scope) override;
    void Move(gfx::Image image, std::uint32_t aspects, std::uint32_t levels, gfx::State from, gfx::State to,
              gfx::Stage readers) override;
    void FillBuffer(gfx::Buffer to, std::uint64_t offset, std::uint64_t bytes, std::uint32_t value) override;
    void UpdateBuffer(gfx::Buffer to, std::uint64_t offset, std::uint64_t bytes, const void* data) override;
    void CopyBuffer(gfx::Buffer from, std::uint64_t from_offset, gfx::Buffer to, std::uint64_t to_offset,
                    std::uint64_t bytes) override;
    void CopyToImage(gfx::Buffer from, gfx::Image to, const gfx::BufferImageCopy* copies, std::uint32_t count) override;
    void CopyToBuffer(gfx::Image from, gfx::Buffer to, const gfx::BufferImageCopy& copy) override;
    void CopyImage(gfx::Image from, gfx::Image to, const gfx::Rect& area, gfx::Offset by) override;
    void ClearColour(gfx::Image image, const float colour[4]) override;
    void ClearDepthStencil(gfx::Image image, float depth, std::uint32_t stencil) override;
    void Dispatch(std::uint32_t gx, std::uint32_t gy, std::uint32_t gz) override;
    void BindPipeline(gfx::Point point, gfx::Pipeline pipeline) override;
    void BindSets(gfx::Point point, gfx::PipelineLayout layout, std::uint32_t first, std::uint32_t count,
                  const gfx::Set* sets, std::uint32_t offset_count, const std::uint32_t* offsets) override;
    void Push(gfx::PipelineLayout layout, std::uint32_t stages, std::uint32_t offset, std::uint32_t bytes,
              const void* data) override;
    void LabelBegin(const char*) override {}
    void LabelEnd() override {}
    void BeginPass(const gfx::Pass& pass) override;
    void EndPass() override;
    void Execute(gfx::Commands* secondary) override;
    void SetViewport(const gfx::Viewport& viewport) override;
    void SetScissor(const gfx::Rect& rect) override;
    void SetDepthTest(bool on) override;
    void SetDepthWrite(bool on) override;
    void SetDepthCompare(gfx::Compare compare) override;
    void SetStencilTest(bool on) override;
    void SetStencil(const gfx::Stencil& stencil) override;
    void BindVertexBuffers(std::uint32_t count, const gfx::Buffer* buffers, const std::uint64_t* offsets,
                           const std::uint64_t* strides) override;
    void BindIndices(gfx::Buffer buffer, std::uint64_t offset) override;
    void Draw(std::uint32_t vertices, std::uint32_t first) override;
    void DrawIndexed(std::uint32_t indices, std::uint32_t first, std::int32_t base, std::uint32_t instances,
                     std::uint32_t first_instance) override;
    void End() override {}
};

/* A submission's end. */
struct Fence {
    std::vector<Readback> readbacks;
    ID3D11Query* done = nullptr;            // the submission's end on the GPU (an event query)...
    std::uint64_t value = 0;                // ...or g_fence's value then (Direct3D 11.4: waited asleep)
};

/* Direct3D 11.4's fence (Windows 10): a submission's end signalled on it, a
   wait for it asleep on an event - a query has only polling, which kept the
   renderer's thread busy while it waited. */
ID3D11Fence* g_fence = nullptr;
ID3D11DeviceContext4* g_context4 = nullptr;
std::uint64_t g_fence_value = 0;
bool g_fence_tried = false;
bool KernelFence() {
    if (g_fence_tried) return g_fence != nullptr;
    g_fence_tried = true;
    ID3D11Device5* device5 = nullptr;
    if (FAILED(g_gpu->device->QueryInterface(__uuidof(ID3D11Device5), reinterpret_cast<void**>(&device5)))) return false;
    const bool made = SUCCEEDED(device5->CreateFence(0, D3D11_FENCE_FLAG_NONE, __uuidof(ID3D11Fence),
                                                     reinterpret_cast<void**>(&g_fence))) &&
                      SUCCEEDED(g_gpu->context->QueryInterface(__uuidof(ID3D11DeviceContext4),
                                                               reinterpret_cast<void**>(&g_context4)));
    device5->Release();
    if (!made) {
        Release(g_fence);
        Release(g_context4);
    }
    return g_fence != nullptr;
}

// ----------------------------------------------------------------- formats

DXGI_FORMAT ViewFormat(gfx::Format f) {
    switch (f) {
        case gfx::Format::kRgba8: return DXGI_FORMAT_R8G8B8A8_UNORM;
        case gfx::Format::kR32Uint: return DXGI_FORMAT_R32_UINT;
        case gfx::Format::kR8: return DXGI_FORMAT_R8_UNORM;
        case gfx::Format::kR8Uint: return DXGI_FORMAT_R8_UINT;
        case gfx::Format::kRgba16Float: return DXGI_FORMAT_R16G16B16A16_FLOAT;
        case gfx::Format::kRgba32Float: return DXGI_FORMAT_R32G32B32A32_FLOAT;
        case gfx::Format::kRg32Float: return DXGI_FORMAT_R32G32_FLOAT;
        case gfx::Format::kBc1: return DXGI_FORMAT_BC1_UNORM;
        case gfx::Format::kBc2: return DXGI_FORMAT_BC2_UNORM;
        case gfx::Format::kBc3: return DXGI_FORMAT_BC3_UNORM;
        case gfx::Format::kBc7: return DXGI_FORMAT_BC7_UNORM;
        case gfx::Format::kDepth32Stencil8: return DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
        default: return DXGI_FORMAT_UNKNOWN;
    }
}

DXGI_FORMAT TextureFormat(gfx::Format f) {
    if (f == gfx::Format::kRgba8) return DXGI_FORMAT_R8G8B8A8_TYPELESS;    // (its R32_UINT UAV)
    if (f == gfx::Format::kDepth32Stencil8) return DXGI_FORMAT_R32G8X24_TYPELESS;
    return ViewFormat(f);
}

bool Block(gfx::Format f) {
    return f == gfx::Format::kBc1 || f == gfx::Format::kBc2 || f == gfx::Format::kBc3 ||
           f == gfx::Format::kBc7;
}

/* Bytes a texel (a 4x4 block's for BC). */
std::uint32_t TexelBytes(gfx::Format f) {
    switch (f) {
        case gfx::Format::kR8: case gfx::Format::kR8Uint: return 1;
        case gfx::Format::kRgba16Float: case gfx::Format::kRg32Float: return 8;
        case gfx::Format::kRgba32Float: return 16;
        case gfx::Format::kBc1: return 8;
        case gfx::Format::kBc2: case gfx::Format::kBc3: case gfx::Format::kBc7: return 16;
        case gfx::Format::kDepth32Stencil8: return 8;
        default: return 4;
    }
}

DXGI_FORMAT AttributeFormat(gfx::Format f) {
    switch (f) {
        case gfx::Format::kRg32Float: return DXGI_FORMAT_R32G32_FLOAT;
        case gfx::Format::kRgb32Float: return DXGI_FORMAT_R32G32B32_FLOAT;
        case gfx::Format::kRgba32Float: return DXGI_FORMAT_R32G32B32A32_FLOAT;
        case gfx::Format::kRgba8: return DXGI_FORMAT_R8G8B8A8_UNORM;
        case gfx::Format::kR32Uint: return DXGI_FORMAT_R32_UINT;
        case gfx::Format::kR8: return DXGI_FORMAT_R8_UNORM;
        default: return DXGI_FORMAT_UNKNOWN;
    }
}

D3D11_COMPARISON_FUNC Compare(gfx::Compare op) {
    switch (op) {
        case gfx::Compare::kNever: return D3D11_COMPARISON_NEVER;
        case gfx::Compare::kAlways: return D3D11_COMPARISON_ALWAYS;
        case gfx::Compare::kGreaterOrEqual: return D3D11_COMPARISON_GREATER_EQUAL;
        case gfx::Compare::kGreater: return D3D11_COMPARISON_GREATER;
        case gfx::Compare::kEqual: return D3D11_COMPARISON_EQUAL;
    }
    return D3D11_COMPARISON_ALWAYS;
}

D3D11_BLEND BlendFactor(gfx::Factor f) {
    switch (f) {
        case gfx::Factor::kZero: return D3D11_BLEND_ZERO;
        case gfx::Factor::kOne: return D3D11_BLEND_ONE;
        case gfx::Factor::kSourceAlpha: return D3D11_BLEND_SRC_ALPHA;
        case gfx::Factor::kOneMinusSourceAlpha: return D3D11_BLEND_INV_SRC_ALPHA;
        case gfx::Factor::kDestAlpha: return D3D11_BLEND_DEST_ALPHA;
        case gfx::Factor::kOneMinusDestAlpha: return D3D11_BLEND_INV_DEST_ALPHA;
        case gfx::Factor::kSecondAlpha: return D3D11_BLEND_SRC1_ALPHA;
        case gfx::Factor::kOneMinusSecondAlpha: return D3D11_BLEND_INV_SRC1_ALPHA;
        case gfx::Factor::kConstant: return D3D11_BLEND_BLEND_FACTOR;
    }
    return D3D11_BLEND_ONE;
}

D3D11_BLEND_OP BlendOp(gfx::BlendOp op) {
    return op == gfx::BlendOp::kSubtract          ? D3D11_BLEND_OP_SUBTRACT
           : op == gfx::BlendOp::kReverseSubtract ? D3D11_BLEND_OP_REV_SUBTRACT
                                                  : D3D11_BLEND_OP_ADD;
}

// --------------------------------------------------------------- shaders

struct KnownShader {
    const std::uint32_t* spirv;
    std::size_t spirv_bytes;
    const void* dxbc;
    std::size_t dxbc_bytes;
    const void* fused = nullptr;            // the same for a GPU whose mad is fused (Fused): the same results, less work
    std::size_t fused_bytes = 0;
};

#define PS2GPU_SHADER(spv, hlsl) {spv, sizeof spv, hlsl, sizeof hlsl}
#define PS2GPU_SHADER_FUSED(spv, hlsl, with) {spv, sizeof spv, hlsl, sizeof hlsl, with, sizeof with}
const KnownShader kShaders[] = {
    // (the native meshes': the renderer's modules, their DXBC made without fused multiply-adds)
    PS2GPU_SHADER_FUSED(spirv_gs_mesh_clip_vert, dxbc_d3d_gs_mesh_vert, dxbc_d3d_gs_mesh_fused_vert),
    PS2GPU_SHADER(spirv_gs_mesh_gen_clip_vert, dxbc_d3d_gs_mesh_gen_vert),     // (PS2HOST_MESH_GENERATED)
    PS2GPU_SHADER(spirv_gs_mesh_chars_gen_vert, dxbc_d3d_gs_mesh_chars_gen_vert),
    PS2GPU_SHADER_FUSED(spirv_gs_mesh_chars_vert, dxbc_d3d_gs_mesh_chars_vert, dxbc_d3d_gs_mesh_chars_fused_vert),
    PS2GPU_SHADER_FUSED(spirv_gs_mesh_rw_nofma_vert, dxbc_d3d_gs_mesh_rw_vert, dxbc_d3d_gs_mesh_rw_fused_vert),
    PS2GPU_SHADER(spirv_gs_mesh_rw_gen_nofma_vert, dxbc_d3d_gs_mesh_rw_gen_vert),     // (PS2HOST_MESH_GENERATED)
    PS2GPU_SHADER_FUSED(spirv_gs_mesh_enh_vert, dxbc_d3d_gs_mesh_enh_vert, dxbc_d3d_gs_mesh_enh_fused_vert),
    PS2GPU_SHADER_FUSED(spirv_gs_mesh_chars_enh_vert, dxbc_d3d_gs_mesh_chars_enh_vert, dxbc_d3d_gs_mesh_chars_enh_fused_vert),
    PS2GPU_SHADER(spirv_gs_frag_lit, dxbc_d3d_gs_frag_lit),
    PS2GPU_SHADER(spirv_gs_frag_single_lit, dxbc_d3d_gs_frag_single_lit),
    PS2GPU_SHADER(spirv_gs_frag_blend_lit, dxbc_d3d_gs_frag_blend_lit),
    PS2GPU_SHADER(spirv_world_vert, dxbc_d3d_world_vert),       // (the own renderer's: scene_renderer.cpp)
    PS2GPU_SHADER(spirv_world_frag, dxbc_d3d_world_frag),
    PS2GPU_SHADER(spirv_world_holes_frag, dxbc_d3d_world_holes_frag),
    PS2GPU_SHADER(spirv_world_detail_frag, dxbc_d3d_world_detail_frag),
    PS2GPU_SHADER(spirv_world_holes_detail_frag, dxbc_d3d_world_holes_detail_frag),
    PS2GPU_SHADER(spirv_flat_vert, dxbc_d3d_flat_vert),
    PS2GPU_SHADER(spirv_flat_frag, dxbc_d3d_flat_frag),
    PS2GPU_SHADER(spirv_flat_holes_frag, dxbc_d3d_flat_holes_frag),
    PS2GPU_SHADER(spirv_flat_under_frag, dxbc_d3d_flat_under_frag),
    PS2GPU_SHADER(spirv_world_under_frag, dxbc_d3d_world_under_frag),
    PS2GPU_SHADER(spirv_world_soft_frag, dxbc_d3d_world_soft_frag),
    PS2GPU_SHADER(spirv_figure_vert, dxbc_d3d_figure_vert),
    PS2GPU_SHADER(spirv_figure_frag, dxbc_d3d_figure_frag),
    PS2GPU_SHADER(spirv_figure_holes_frag, dxbc_d3d_figure_holes_frag),
    PS2GPU_SHADER(spirv_figure_detail_frag, dxbc_d3d_figure_detail_frag),
    PS2GPU_SHADER(spirv_figure_holes_detail_frag, dxbc_d3d_figure_holes_detail_frag),
    PS2GPU_SHADER(spirv_world_shadow_vert, dxbc_d3d_world_shadow_vert),
    PS2GPU_SHADER(spirv_thing_shadow_vert, dxbc_d3d_thing_shadow_vert),
    PS2GPU_SHADER(spirv_world_shadow_frag, dxbc_d3d_world_shadow_frag),
    PS2GPU_SHADER(spirv_scene_shadows_comp, dxbc_d3d_scene_shadows),
    PS2GPU_SHADER(spirv_scene_shadows_light_comp, dxbc_d3d_scene_shadows_light),
    PS2GPU_SHADER(spirv_gs_vert, dxbc_d3d_gs_vert),
    PS2GPU_SHADER(spirv_gs_frag, dxbc_d3d_gs_frag),
    PS2GPU_SHADER(spirv_gs_frag_single, dxbc_d3d_gs_frag_single),
    PS2GPU_SHADER(spirv_gs_frag_blend, dxbc_d3d_gs_frag_blend),
    PS2GPU_SHADER(spirv_date_vert, dxbc_d3d_date_vert),
    PS2GPU_SHADER(spirv_date_frag, dxbc_d3d_date_frag),
    PS2GPU_SHADER(spirv_depth_load_frag, dxbc_d3d_depth_load_frag),
    PS2GPU_SHADER(spirv_swizzle_comp, dxbc_d3d_swizzle),
    PS2GPU_SHADER(spirv_swizzle_image_comp, dxbc_d3d_swizzle_image),
    PS2GPU_SHADER(spirv_swizzle_depth_comp, dxbc_d3d_swizzle_depth),
    PS2GPU_SHADER(spirv_decode_comp, dxbc_d3d_decode),
    PS2GPU_SHADER(spirv_decode_image_comp, dxbc_d3d_decode_image),
    PS2GPU_SHADER(spirv_mipgen_comp, dxbc_d3d_mipgen),
    PS2GPU_SHADER(spirv_patch_comp, dxbc_d3d_patch),
    PS2GPU_SHADER(spirv_shuffle_comp, dxbc_d3d_shuffle),
    PS2GPU_SHADER(spirv_effects_0, dxbc_d3d_effects_0),
    PS2GPU_SHADER(spirv_effects_1, dxbc_d3d_effects_1),
    PS2GPU_SHADER(spirv_effects_2, dxbc_d3d_effects_2),
    PS2GPU_SHADER(spirv_effects_3, dxbc_d3d_effects_3),
    PS2GPU_SHADER(spirv_effects_4, dxbc_d3d_effects_4),
    PS2GPU_SHADER(spirv_effects_5, dxbc_d3d_effects_5),
    PS2GPU_SHADER(spirv_effects_6, dxbc_d3d_effects_6),
    PS2GPU_SHADER(spirv_effects_7, dxbc_d3d_effects_7),
    PS2GPU_SHADER(spirv_effects_8, dxbc_d3d_effects_8),
    PS2GPU_SHADER(spirv_effects_9, dxbc_d3d_effects_9),
    PS2GPU_SHADER(spirv_effects_10, dxbc_d3d_effects_10),
    PS2GPU_SHADER(spirv_effects_11, dxbc_d3d_effects_11),
    PS2GPU_SHADER(spirv_effects_12, dxbc_d3d_effects_12),
    PS2GPU_SHADER(spirv_effects_13, dxbc_d3d_effects_13),
    PS2GPU_SHADER(spirv_effects_14, dxbc_d3d_effects_14),
    PS2GPU_SHADER(spirv_effects_15, dxbc_d3d_effects_15),
    PS2GPU_SHADER(spirv_effects_16, dxbc_d3d_effects_16),
    PS2GPU_SHADER(spirv_effects_17, dxbc_d3d_effects_17),
    PS2GPU_SHADER(spirv_effects_18, dxbc_d3d_effects_18),
    PS2GPU_SHADER(spirv_effects_19, dxbc_d3d_effects_19),
    PS2GPU_SHADER(spirv_effects_20, dxbc_d3d_effects_20),
    PS2GPU_SHADER(spirv_effects_21, dxbc_d3d_effects_21),
    PS2GPU_SHADER(spirv_effects_22, dxbc_d3d_effects_22),
    PS2GPU_SHADER(spirv_effects_23, dxbc_d3d_effects_23),
    PS2GPU_SHADER(spirv_effects_24, dxbc_d3d_effects_24),
    PS2GPU_SHADER(spirv_effects_25, dxbc_d3d_effects_25),
    PS2GPU_SHADER(spirv_effects_26, dxbc_d3d_effects_26),
    PS2GPU_SHADER(spirv_effects_27, dxbc_d3d_effects_27),
    PS2GPU_SHADER(spirv_effects_28, dxbc_d3d_effects_28),
    PS2GPU_SHADER(spirv_effects_29, dxbc_d3d_effects_29),
    PS2GPU_SHADER(spirv_effects_30, dxbc_d3d_effects_30),
    PS2GPU_SHADER(spirv_effects_31, dxbc_d3d_effects_31),
    PS2GPU_SHADER(spirv_figure_motion_vert, dxbc_d3d_figure_motion_vert),
    PS2GPU_SHADER(spirv_figure_motion_frag, dxbc_d3d_figure_motion_frag),
};
#undef PS2GPU_SHADER
#undef PS2GPU_SHADER_FUSED

std::vector<Slot> Reflect(const void* dxbc, std::size_t bytes) {
    std::vector<Slot> slots;
    ID3D11ShaderReflection* reflection = nullptr;
    if (FAILED(D3DReflect(dxbc, bytes, __uuidof(ID3D11ShaderReflection), reinterpret_cast<void**>(&reflection))))
        return slots;
    D3D11_SHADER_DESC desc{};
    reflection->GetDesc(&desc);
    for (UINT i = 0; i < desc.BoundResources; ++i) {
        D3D11_SHADER_INPUT_BIND_DESC b{};
        reflection->GetResourceBindingDesc(i, &b);
        if (b.Type == D3D_SIT_CBUFFER) continue;
        Slot s{b.Type, b.BindPoint, b.Type == D3D_SIT_UAV_RWTYPED && b.ReturnType == D3D_RETURN_TYPE_UINT};
        slots.push_back(s);
    }
    reflection->Release();
    return slots;
}

// --------------------------------------------------------- views, made lazily

ID3D11ShaderResourceView* SrvOf(View* v) {
    if (!v || !v->image || !v->image->texture) return nullptr;
    if (v->made_srv) return v->srv;
    v->made_srv = true;
    Image& img = *v->image;
    if (!(img.use & gfx::kUseSampled)) return nullptr;
    D3D11_SHADER_RESOURCE_VIEW_DESC d{};
    d.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    d.Texture2D.MostDetailedMip = v->base;
    d.Texture2D.MipLevels = v->levels;
    if (img.depth) {
        d.Format = (v->aspect & gfx::kStencil) && !(v->aspect & gfx::kDepth)
                       ? DXGI_FORMAT_X32_TYPELESS_G8X24_UINT
                       : DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    } else {
        // (An RGBA8 image's view as 32-bit words is not one Direct3D 11 makes:
        // the HLSL never reads it - gs.frag's D3D11 gather.)
        if (v->format != img.format && img.format == gfx::Format::kRgba8) return nullptr;
        d.Format = ViewFormat(v->format);
    }
    if (FAILED(g_gpu->device->CreateShaderResourceView(img.texture, &d, &v->srv))) {
        Unsupported("a shader resource view of an image's format");
        v->srv = nullptr;
    }
    return v->srv;
}

ID3D11UnorderedAccessView* UavOf(View* v, bool uint_words) {
    if (!v || !v->image || !v->image->texture) return nullptr;
    ID3D11UnorderedAccessView*& out = uint_words ? v->uav_uint : v->uav_float;
    if (out) return out;
    D3D11_UNORDERED_ACCESS_VIEW_DESC d{};
    d.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
    d.Texture2D.MipSlice = v->base;
    d.Format = uint_words && v->image->format == gfx::Format::kRgba8 ? DXGI_FORMAT_R32_UINT
                                                                         : ViewFormat(v->format);
    if (FAILED(g_gpu->device->CreateUnorderedAccessView(v->image->texture, &d, &out))) {
        Unsupported("an unordered-access view of an image's format");
        out = nullptr;
    }
    return out;
}

ID3D11RenderTargetView* RtvOf(View* v, bool uint_bytes = false) {
    if (!v || !v->image || !v->image->texture) return nullptr;
    uint_bytes = uint_bytes && v->image->format == gfx::Format::kRgba8;
    ID3D11RenderTargetView*& out = uint_bytes ? v->rtv_uint : v->rtv;
    if (out) return out;
    D3D11_RENDER_TARGET_VIEW_DESC d{};
    d.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
    d.Texture2D.MipSlice = v->base;
    d.Format = uint_bytes ? DXGI_FORMAT_R8G8B8A8_UINT : ViewFormat(v->format);
    if (FAILED(g_gpu->device->CreateRenderTargetView(v->image->texture, &d, &out))) out = nullptr;
    return out;
}

ID3D11DepthStencilView* DsvOf(View* v) {
    if (!v || !v->image || !v->image->texture) return nullptr;
    if (v->dsv) return v->dsv;
    D3D11_DEPTH_STENCIL_VIEW_DESC d{};
    d.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
    d.Format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    if (FAILED(g_gpu->device->CreateDepthStencilView(v->image->texture, &d, &v->dsv))) v->dsv = nullptr;
    return v->dsv;
}

/* A target of a depth buffer's size for a pass whose target is not (Direct3D 11 binds them only alike; Vulkan
   draws where both are): its colour the pass's own over the part they share, copied in as the pass begins and back
   as it ends - what draws outside it the Vulkan pass's area leaves out too. Kept by format and size. A multisampled
   target has none (Direct3D 11 copies such an image only whole). */
void LetGo(Image* image, View* view);       // (their Direct3D objects, below)
struct Kept {
    Image image;
    View view;
    std::uint64_t used = 0;
};
std::map<std::tuple<gfx::Format, std::uint32_t, std::uint32_t>, std::unique_ptr<Kept>> g_stand_ins;
View* StandIn(View* colour, std::uint32_t width, std::uint32_t height) {
    auto& kept = g_stand_ins;
    constexpr std::size_t kMost = 8;            // (each a screen's size: a changed resolution's went on lying there)
    static std::uint64_t uses = 0;
    D3D11_TEXTURE2D_DESC d{};
    colour->image->texture->GetDesc(&d);
    if (d.SampleDesc.Count > 1) return nullptr;
    std::unique_ptr<Kept>& k = kept[{colour->image->format, width, height}];
    if (!k) {
        auto made = std::make_unique<Kept>();
        d.Width = width;
        d.Height = height;
        d.MipLevels = 1;
        d.ArraySize = 1;
        d.MiscFlags = 0;
        if (FAILED(g_gpu->device->CreateTexture2D(&d, nullptr, &made->image.texture))) return nullptr;
        made->image.format = colour->image->format;
        made->image.width = width;
        made->image.height = height;
        made->image.use = colour->image->use;
        made->view.image = &made->image;
        made->view.format = colour->format;
        made->view.aspect = colour->aspect;
        k = std::move(made);
        if (kept.size() > kMost) {
            auto oldest = kept.end();
            for (auto it = kept.begin(); it != kept.end(); ++it)
                if (it->second && it->second != k && (oldest == kept.end() || it->second->used < oldest->second->used)) oldest = it;
            if (oldest != kept.end()) {
                LetGo(&oldest->second->image, &oldest->second->view);
                kept.erase(oldest);         // (k stays: a map's other places do)
            }
        }
    }
    k->used = ++uses;
    return &k->view;
}

/* The part a target and its stand-in share, from one to the other. */
void CopyShared(View* from, View* to) {
    const std::uint32_t w = std::min(from->image->width >> from->base, to->image->width >> to->base);
    const std::uint32_t h = std::min(from->image->height >> from->base, to->image->height >> to->base);
    const D3D11_BOX box{0, 0, 0, w, h, 1};
    g_gpu->context->CopySubresourceRegion(to->image->texture, to->base, 0, 0, 0, from->image->texture, from->base, &box);
}

/* An image's own view of it all (copies, clears), kept with it. */
std::map<Image*, std::unique_ptr<View>> g_whole_views;
std::mutex g_whole_lock;                // (the display's present asks for one from its own thread)
View* WholeView(Image* image) {
    std::lock_guard<std::mutex> hold(g_whole_lock);
    auto& v = g_whole_views[image];
    if (!v) {
        v = std::make_unique<View>();
        v->image = image;
        v->format = image->format;
        v->aspect = image->depth ? std::uint32_t(gfx::kDepth | gfx::kStencil) : gfx::kColour;
        v->levels = image->levels;
    }
    return v.get();
}

void DestroyViewObjects(View* v) {
    Release(v->srv);
    Release(v->uav_float);
    Release(v->uav_uint);
    Release(v->rtv);
    Release(v->rtv_uint);
    Release(v->dsv);
}

void LetGo(Image* image, View* view) {
    {
        std::lock_guard<std::mutex> hold(g_whole_lock);
        auto whole = g_whole_views.find(image);
        if (whole != g_whole_views.end()) {
            DestroyViewObjects(whole->second.get());
            g_whole_views.erase(whole);
        }
    }
    DestroyViewObjects(view);
    Release(image->texture);
}

/* A buffer's GPU twin (made at bind), and its raw views. */
bool MakeGpuBuffer(Buffer* b) {
    if (b->gpu) return true;
    D3D11_BUFFER_DESC d{};
    d.ByteWidth = UINT((b->size + 15) & ~std::uint64_t(15));
    d.Usage = D3D11_USAGE_DEFAULT;
    if (b->use & gfx::kUseVertices) d.BindFlags |= D3D11_BIND_VERTEX_BUFFER;
    if (b->use & gfx::kUseIndices) d.BindFlags |= D3D11_BIND_INDEX_BUFFER;
    // A host buffer of vertices alone (the renderer's vertex rings): its twin
    // DYNAMIC, written in place with NO_OVERWRITE - the ring hands a part out
    // again only once the GPU is past it (the fences wait for the GPU).
    b->dynamic = b->host() && b->use == gfx::kUseVertices;
    if (b->dynamic) {
        d.Usage = D3D11_USAGE_DYNAMIC;
        d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    }
    if (b->use & gfx::kUseStorage) {
        d.BindFlags |= D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        d.MiscFlags |= D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    }
    if (FAILED(g_gpu->device->CreateBuffer(&d, nullptr, &b->gpu))) {
        b->gpu = nullptr;
        return false;
    }
    return true;
}

ID3D11ShaderResourceView* BufferSrv(Buffer* b, std::uint64_t offset, std::uint64_t range) {
    if (!b || !MakeGpuBuffer(b)) return nullptr;
    if (!range) range = b->size - offset;
    auto& view = b->srvs[{offset, range}];
    if (view) return view;
    D3D11_SHADER_RESOURCE_VIEW_DESC d{};
    d.Format = DXGI_FORMAT_R32_TYPELESS;
    d.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
    d.BufferEx.FirstElement = UINT(offset / 4);
    d.BufferEx.NumElements = UINT(range / 4);
    d.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
    if (FAILED(g_gpu->device->CreateShaderResourceView(b->gpu, &d, &view))) view = nullptr;
    return view;
}

ID3D11UnorderedAccessView* BufferUav(Buffer* b, std::uint64_t offset, std::uint64_t range) {
    if (!b || !MakeGpuBuffer(b)) return nullptr;
    if (!range) range = b->size - offset;
    auto& view = b->uavs[{offset, range}];
    if (view) return view;
    D3D11_UNORDERED_ACCESS_VIEW_DESC d{};
    d.Format = DXGI_FORMAT_R32_TYPELESS;
    d.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    d.Buffer.FirstElement = UINT(offset / 4);
    d.Buffer.NumElements = UINT(range / 4);
    d.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
    if (FAILED(g_gpu->device->CreateUnorderedAccessView(b->gpu, &d, &view))) view = nullptr;
    return view;
}

/* A host buffer's bytes [from, from + bytes) to its GPU twin. */
void Upload(Buffer* b, std::uint64_t from, std::uint64_t bytes) {
    if (!b->host() || !bytes || !MakeGpuBuffer(b)) return;
    from = std::min(from, b->size);
    bytes = std::min(bytes, b->size - from);
    if (!bytes) return;
    if (b->dynamic) {
        D3D11_MAPPED_SUBRESOURCE m;
        const D3D11_MAP how = b->mapped_once ? D3D11_MAP_WRITE_NO_OVERWRITE : D3D11_MAP_WRITE_DISCARD;
        if (SUCCEEDED(g_gpu->context->Map(b->gpu, 0, how, 0, &m))) {
            // (The first map's DISCARD: the whole of it, as the buffer is new.)
            if (!b->mapped_once) std::memcpy(m.pData, b->bytes(), std::size_t(b->size));
            else std::memcpy(static_cast<std::uint8_t*>(m.pData) + from, b->bytes() + from, std::size_t(bytes));
            g_gpu->context->Unmap(b->gpu, 0);
            b->mapped_once = true;
        }
        return;
    }
    const D3D11_BOX box{UINT(from), 0, 0, UINT(from + bytes), 1, 1};
    g_gpu->context->UpdateSubresource(b->gpu, 0, &box, b->bytes() + from, 0, 0);
}

/* Bytes into a GPU buffer on the GPU's timeline (UpdateBuffer, a host
   buffer copied into a device one): written into an upload ring with
   NO_OVERWRITE, then copied on the GPU. UpdateSubresource into a buffer the
   GPU still reads made a driver wait (an integrated GPU's: a CLUT loaded a
   primitive, each a wait). DISCARD as the ring wraps. */
constexpr UINT kUploadRing = 8u << 20;
ID3D11Buffer* g_upload_ring = nullptr;
UINT g_upload_at = kUploadRing;
bool g_upload_ring_failed = false;

void UpdateOnGpu(ID3D11Buffer* dst, UINT offset, const void* data, UINT bytes) {
    ID3D11DeviceContext* c = g_gpu->context;
    if (!g_upload_ring && !g_upload_ring_failed) {
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = kUploadRing;
        d.Usage = D3D11_USAGE_DYNAMIC;
        d.BindFlags = D3D11_BIND_VERTEX_BUFFER;         // (a dynamic buffer needs one)
        d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        g_upload_ring_failed = FAILED(g_gpu->device->CreateBuffer(&d, nullptr, &g_upload_ring));
    }
    if (!g_upload_ring || bytes > kUploadRing / 4) {
        const D3D11_BOX box{offset, 0, 0, offset + bytes, 1, 1};
        c->UpdateSubresource(dst, 0, &box, data, 0, 0);
        return;
    }
    const bool wrap = g_upload_at + bytes > kUploadRing;
    if (wrap) g_upload_at = 0;
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(c->Map(g_upload_ring, 0, wrap ? D3D11_MAP_WRITE_DISCARD : D3D11_MAP_WRITE_NO_OVERWRITE, 0, &m))) return;
    std::memcpy(static_cast<std::uint8_t*>(m.pData) + g_upload_at, data, bytes);
    c->Unmap(g_upload_ring, 0);
    const D3D11_BOX box{g_upload_at, 0, 0, g_upload_at + bytes, 1, 1};
    c->CopySubresourceRegion(dst, 0, offset, 0, 0, g_upload_ring, 0, &box);
    g_upload_at = (g_upload_at + bytes + 15) & ~15u;
}

// ------------------------------------------------------------- execution

/* What a command buffer has set, as its steps run. */
struct Exec {
    Pipeline* graphics = nullptr;
    Pipeline* compute = nullptr;
    DescriptorSet* sets[2][4] = {};         // [graphics, compute][set]
    /* The push constants, the graphics stages' [0] and compute's [1] apart:
       Vulkan keeps them by stage, and the renderer pushes the target's size
       once for a run of draws - a compute dispatch between them (a CLUT
       loaded on the GPU) pushing its own must leave it. */
    std::uint8_t push[2][256] = {};
    bool push_dirty[2] = {true, true};
    UINT push_offset[2] = {~0u, ~0u};       // each one's block in the ring (PushRing)...
    std::uint64_t push_generation[2] = {};  // ...written in this pass of the ring
    int push_buffer_holds = -1;             // (without the ring: which one the buffer holds)
    UINT push_bound_graphics = ~0u, push_bound_compute = ~0u;      // ...as bound to the stages
    struct VertexBinding { Buffer* buffer = nullptr; std::uint64_t offset = 0; std::uint32_t stride = 0; } vbs[4];
    bool depth_test = false, depth_write = false, stencil_test = false;
    gfx::Compare depth_compare = gfx::Compare::kAlways;
    gfx::Stencil stencil{false, gfx::Compare::kAlways, 0xFF, 0xFF, 0};
    D3D11_VIEWPORT viewport{};
    D3D11_RECT scissor{};
    std::vector<Readback>* readbacks = nullptr;
    Pipeline* applied = nullptr;            // the graphics pipeline last put on the context
    View* colour = nullptr;                 // the open pass's attachments
    View* stood_in = nullptr;               // ...its target, when colour is a stand-in (StandIn)
    ID3D11DepthStencilView* dsv = nullptr;
    bool colour_uint = false;               // ...its colour bound as its UINT view (a logic op's)
    // What is on the context already: set again only when it changes.
    Buffer* vb_bound[2] = {};
    UINT vb_offset[2] = {}, vb_stride[2] = {};
    UINT dynamic_at = 0;                    // the draw's dynamic offset (BindSets)
    UINT dynamic_bound = ~0u;               // ...as b12's table is bound
    Buffer* ib = nullptr;                   // BindIndices'
    std::uint64_t ib_offset = 0;
    Buffer* ib_bound = nullptr;             // ...on the context
    UINT ib_bound_offset = ~0u;
    DescriptorSet* stage_sets[4] = {};      // the graphics stages' resources as bound from these
    Pipeline* stage_pipeline = nullptr;
    // ...register by register, of the vertex and the pixel stage: what is there is not set again. (Nowhere: not known.)
    static constexpr UINT kRegisters = 28;
    ID3D11ShaderResourceView* stage_views[2][kRegisters];
    ID3D11SamplerState* stage_samplers[2][kRegisters];
    void ForgetStages() {
        stage_pipeline = nullptr;
        std::memset(stage_views, 0xFF, sizeof stage_views), std::memset(stage_samplers, 0xFF, sizeof stage_samplers);
    }
    Exec() { ForgetStages(); }
    ID3D11PixelShader* ps_applied = nullptr;
    std::uint64_t stage_version = 0;
    ID3D11DepthStencilState* depth_bound = nullptr;
    UINT reference_bound = ~0u;
    D3D11_VIEWPORT viewport_bound{-1, -1, -1, -1, -1, -1};
    D3D11_RECT scissor_bound{-1, -1, -1, -1};
    std::shared_ptr<Disjoint> disjoint;     // begun at the submission's first timestamp
    // The context set by something else (a secondary's steps, the depth
    // upload's own draw): everything above set again at the next draw.
    void ForgetBound() {
        applied = nullptr;
        push_bound_graphics = push_bound_compute = ~0u;
        for (int i = 0; i < 2; ++i) {
            vb_bound[i] = nullptr;
            vb_offset[i] = vb_stride[i] = ~0u;
        }
        ForgetStages();
        ib_bound = nullptr;
        dynamic_bound = ~0u;
        depth_bound = nullptr;
        reference_bound = ~0u;
        viewport_bound = D3D11_VIEWPORT{-1, -1, -1, -1, -1, -1};
        scissor_bound = D3D11_RECT{-1, -1, -1, -1};
    }
};

ID3D11Buffer* g_push_buffer = nullptr;      // b0: the push constants
std::map<std::uint64_t, ID3D11DepthStencilState*> g_depth_states;

/* The push constants' ring (Direct3D 11.1's constant buffer offsets): each
   draw's or dispatch's block written at the next 256 bytes with
   NO_OVERWRITE, bound by its offset - a DISCARD only as the ring wraps. A
   map with DISCARD a draw (the plain buffer) made the driver wait for the
   GPU at most of a race's thousands of batches. */
constexpr UINT kPushRing = 256 * 1024;
ID3D11Buffer* g_push_ring = nullptr;
ID3D11DeviceContext1* g_context1 = nullptr;
UINT g_push_at = kPushRing;                 // the next block's offset (kPushRing: wrap first)
std::uint64_t g_push_generation = 0;        // the ring's wraps (each DISCARDs what was in it)
bool g_push_ring_tried = false;

bool PushRing() {
    if (g_push_ring_tried) return g_push_ring != nullptr;
    g_push_ring_tried = true;
    D3D11_FEATURE_DATA_D3D11_OPTIONS options{};
    if (FAILED(g_gpu->device->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS, &options, sizeof options)) ||
        !options.ConstantBufferOffsetting || !options.MapNoOverwriteOnDynamicConstantBuffer)
        return false;
    if (FAILED(g_gpu->context->QueryInterface(__uuidof(ID3D11DeviceContext1), reinterpret_cast<void**>(&g_context1))))
        return false;
    D3D11_BUFFER_DESC d{};
    d.ByteWidth = kPushRing;
    d.Usage = D3D11_USAGE_DYNAMIC;
    d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(g_gpu->device->CreateBuffer(&d, nullptr, &g_push_ring))) {
        Release(g_context1);
        g_push_ring = nullptr;
    }
    return g_push_ring != nullptr;
}

void PushConstants(Exec& x, bool compute) {
    const int k = compute ? 1 : 0;
    const std::uint8_t* values = x.push[k];
    constexpr UINT kBytes = sizeof x.push[0];
    if (PushRing()) {
        ID3D11DeviceContext1* c = g_context1;
        // (A wrap's DISCARD loses every block written before it, any Exec's.)
        if (x.push_dirty[k] || x.push_offset[k] == ~0u || x.push_generation[k] != g_push_generation) {
            const bool wrap = g_push_at + kBytes > kPushRing;
            if (wrap) {
                g_push_at = 0;
                ++g_push_generation;
            }
            D3D11_MAPPED_SUBRESOURCE m;
            if (FAILED(c->Map(g_push_ring, 0, wrap ? D3D11_MAP_WRITE_DISCARD : D3D11_MAP_WRITE_NO_OVERWRITE, 0, &m)))
                return;
            std::memcpy(static_cast<std::uint8_t*>(m.pData) + g_push_at, values, kBytes);
            c->Unmap(g_push_ring, 0);
            x.push_offset[k] = g_push_at;
            x.push_generation[k] = g_push_generation;
            g_push_at += kBytes;
            x.push_dirty[k] = false;
            if (wrap) x.push_bound_graphics = x.push_bound_compute = ~0u;
        }
        UINT& bound = compute ? x.push_bound_compute : x.push_bound_graphics;
        if (bound == x.push_offset[k]) return;
        const UINT first = x.push_offset[k] / 16, constants = kBytes / 16;
        if (compute) {
            c->CSSetConstantBuffers1(0, 1, &g_push_ring, &first, &constants);
        } else {
            c->VSSetConstantBuffers1(0, 1, &g_push_ring, &first, &constants);
            c->PSSetConstantBuffers1(0, 1, &g_push_ring, &first, &constants);
        }
        bound = x.push_offset[k];
        return;
    }
    if (!g_push_buffer) {
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = kBytes;
        d.Usage = D3D11_USAGE_DYNAMIC;
        d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        if (FAILED(g_gpu->device->CreateBuffer(&d, nullptr, &g_push_buffer))) return;
    }
    ID3D11DeviceContext* c = g_gpu->context;
    if (x.push_dirty[k] || x.push_buffer_holds != k) {
        D3D11_MAPPED_SUBRESOURCE m;
        if (SUCCEEDED(c->Map(g_push_buffer, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
            std::memcpy(m.pData, values, kBytes);
            c->Unmap(g_push_buffer, 0);
        }
        x.push_dirty[k] = false;
        x.push_buffer_holds = k;
    }
    if (compute) {
        c->CSSetConstantBuffers(0, 1, &g_push_buffer);
    } else {
        c->VSSetConstantBuffers(0, 1, &g_push_buffer);
        c->PSSetConstantBuffers(0, 1, &g_push_buffer);
    }
}

/* The native meshes' header read at the draw's dynamic offset (spirv_to_hlsl: b12's first uint): a constant buffer
   whose 16-constant block k holds k * 256 - every offset the ring hands out is a multiple of 256 - bound at the
   draw's block (Direct3D 11.1's offsets: no map a draw, where pushing the offset mapped the push ring each draw -
   the NVIDIA driver's 15% of the renderer's thread at 144). Made larger when an offset is past it. */
ID3D11Buffer* g_dynamic_table = nullptr;
UINT g_dynamic_table_bytes = 0;
void BindDynamic(Exec& x) {
    const UINT at = x.dynamic_at & ~255u;
    if (!g_context1) return;
    if (at + 256 > g_dynamic_table_bytes) {
        const UINT bytes = std::max<UINT>(8u << 20, (at + 256 + (1u << 20) - 1) & ~((1u << 20) - 1));
        std::vector<std::uint32_t> words(bytes / 4, 0);
        for (UINT k = 0; k < bytes / 256; ++k) words[std::size_t(k) * 64] = k * 256;
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = bytes;
        d.Usage = D3D11_USAGE_IMMUTABLE;
        d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        const D3D11_SUBRESOURCE_DATA data{words.data(), 0, 0};
        ID3D11Buffer* table = nullptr;
        if (FAILED(g_gpu->device->CreateBuffer(&d, &data, &table))) return;
        Release(g_dynamic_table);
        g_dynamic_table = table;
        g_dynamic_table_bytes = bytes;
    }
    const UINT first = at / 16, constants = 16;
    g_context1->VSSetConstantBuffers1(12, 1, &g_dynamic_table, &first, &constants);
    g_context1->PSSetConstantBuffers1(12, 1, &g_dynamic_table, &first, &constants);
    x.dynamic_bound = x.dynamic_at;
}

const Descriptor* Find(DescriptorSet* const* sets, std::uint32_t reg) {
    DescriptorSet* set = sets[std::min<std::uint32_t>(reg / 7, 3)];
    if (!set) return nullptr;
    auto found = set->bindings.find(reg % 7);
    return found == set->bindings.end() ? nullptr : &found->second;
}

/* A stage's resources from the bound sets, by its reflection; `unchanged`: the sets whose are there already. */
template <typename SetSrvs, typename SetSamplers>
void BindStage(DescriptorSet* const* sets, const std::vector<Slot>& slots, SetSrvs set_srv, SetSamplers set_sampler,
               ID3D11UnorderedAccessView** uavs, UINT* uav_count, const bool* unchanged = nullptr) {
    for (const Slot& s : slots) {
        if (unchanged && unchanged[std::min<std::uint32_t>(s.reg / 7, 3)]) continue;
        const Descriptor* d = Find(sets, s.reg);
        switch (s.type) {
            case D3D_SIT_TEXTURE: {
                ID3D11ShaderResourceView* srv = d && d->view ? SrvOf(d->view) : nullptr;
                set_srv(s.reg, srv);
                break;
            }
            case D3D_SIT_BYTEADDRESS:
            case D3D_SIT_STRUCTURED: {
                // (a dynamic one - the native meshes' header - whole: the shader adds the draw's offset, kept in the
                // push constants' byte 252 - spirv_to_hlsl - and its bytes copied as it is bound, BindSets)
                const bool dynamic = d && (d->type == gfx::Binding::kStorageBufferDynamic);
                if (d && d->buffer && d->buffer->host() && !d->buffer->flushed && !dynamic)
                    Upload(d->buffer, d->offset, d->range ? d->range : d->buffer->size - d->offset);
                set_srv(s.reg, d && d->buffer ? dynamic ? BufferSrv(d->buffer, 0, 0)
                                                        : BufferSrv(d->buffer, d->offset, d->range)
                                              : nullptr);
                break;
            }
            case D3D_SIT_SAMPLER: {
                ID3D11SamplerState* state = d && d->sampler ? d->sampler->state : nullptr;
                set_sampler(s.reg, state);
                break;
            }
            case D3D_SIT_UAV_RWTYPED:
                if (uavs && s.reg < 8) {
                    uavs[s.reg] = d && d->view ? UavOf(d->view, s.uint_uav) : nullptr;
                    *uav_count = std::max<UINT>(*uav_count, s.reg + 1);
                }
                break;
            case D3D_SIT_UAV_RWBYTEADDRESS:
            case D3D_SIT_UAV_RWSTRUCTURED:
                if (uavs && s.reg < 8) {
                    uavs[s.reg] = d && d->buffer ? BufferUav(d->buffer, d->offset, d->range) : nullptr;
                    *uav_count = std::max<UINT>(*uav_count, s.reg + 1);
                }
                break;
            default:
                Unsupported("a shader resource kind");
        }
    }
}

ID3D11DepthStencilState* DepthState(const Exec& x, const Pipeline& p) {
    const bool test = p.dynamic ? x.depth_test : p.depth_test;
    const bool write = p.dynamic ? x.depth_write : p.depth_write;
    const gfx::Compare compare = p.dynamic ? x.depth_compare : p.depth_compare;
    const bool stencil = p.dynamic ? x.stencil_test : p.stencil_test;
    const gfx::Stencil& s = p.dynamic ? x.stencil : p.stencil;
    const std::uint32_t read_mask = s.read_mask & 0xFF, write_mask = s.write_mask & 0xFF;
    const std::uint64_t key = std::uint64_t(test) | std::uint64_t(write) << 1 | std::uint64_t(compare) << 2 |
                              std::uint64_t(stencil) << 5 | std::uint64_t(s.replace) << 6 |
                              std::uint64_t(s.compare) << 15 | std::uint64_t(read_mask) << 18 |
                              std::uint64_t(write_mask) << 26;
    auto& state = g_depth_states[key];
    if (state) return state;
    D3D11_DEPTH_STENCIL_DESC d{};
    d.DepthEnable = test || write;          // (depth is written only where its test is on, as on Vulkan)
    d.DepthWriteMask = write && test ? D3D11_DEPTH_WRITE_MASK_ALL : D3D11_DEPTH_WRITE_MASK_ZERO;
    d.DepthFunc = test ? Compare(compare) : D3D11_COMPARISON_ALWAYS;
    if (!test) d.DepthEnable = FALSE;
    d.StencilEnable = stencil;
    d.StencilReadMask = UINT8(read_mask);
    d.StencilWriteMask = UINT8(write_mask);
    d.FrontFace = {D3D11_STENCIL_OP_KEEP, D3D11_STENCIL_OP_KEEP,
                   s.replace ? D3D11_STENCIL_OP_REPLACE : D3D11_STENCIL_OP_KEEP, Compare(s.compare)};
    d.BackFace = d.FrontFace;
    if (FAILED(g_gpu->device->CreateDepthStencilState(&d, &state))) state = nullptr;
    return state;
}

constexpr std::size_t kBlendOpsAt = 120;    // gs.frag's Params: blend_ops
constexpr std::uint32_t kTagBits = 1u << 19 | 1u << 21 | 1u << 27;      // (what gs.frag asks Told for)

/* The variant with the tags, for a pipeline a tagged draw came to: compiled aside (the whole shader draws meanwhile,
   where it is made already - else the draw waits: the variant is a fraction of it), or at once in a scripted run,
   whose pictures must not hang on when. */
void Tagged(Pipeline* p) {
    if (!p->tagged_asked) MakeTagged(p, PipelineCacheDir().empty() ? std::launch::deferred : std::launch::async);
    if (p->tagged.valid() && !p->ps) p->tagged.wait();
    if (!p->tagged.valid() || p->tagged.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    MadeShader made = p->tagged.get();
    if (!made.shader) {                     // (none: the whole one goes on, or the one without the tags)
        if (!p->ps && p->plain) (p->ps = p->plain)->AddRef(), p->ps_slots = p->plain_slots;
        return;
    }
    Release(p->ps);
    p->ps = made.shader;
    p->ps_slots = std::move(made.slots);
}

void ApplyGraphics(Exec& x) {
    Pipeline* p = x.graphics;
    ID3D11DeviceContext* c = g_gpu->context;
    if (x.colour && p->logic != x.colour_uint) {
        ID3D11RenderTargetView* rtv = RtvOf(x.colour, p->logic);
        c->OMSetRenderTargets(rtv ? 1 : 0, rtv ? &rtv : nullptr, x.dsv);
        x.colour_uint = p->logic;
    }
    // The pixel shader by this draw's own bits.
    std::uint32_t blend_ops;
    std::memcpy(&blend_ops, x.push[0] + kBlendOpsAt, 4);
    const bool plain = p->plain && !(blend_ops & kTagBits);
    if (p->plain && !plain) Tagged(p);
    ID3D11PixelShader* const ps = plain ? p->plain : p->ps;
    if (x.applied != p || x.ps_applied != ps) {
        c->PSSetShader(ps, nullptr, 0);
        if (x.ps_applied != ps) x.stage_pipeline = nullptr;     // (its resources' registers its own)
        x.ps_applied = ps;
    }
    if (x.applied != p) {
        c->IASetInputLayout(p->layout);
        c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        c->VSSetShader(p->vs, nullptr, 0);
        const float k = p->blend_constant, factor[4] = {k, k, k, k};
        c->OMSetBlendState(p->blend, factor, 0xFFFFFFFFu);
        c->RSSetState(g_gpu->scissored);
        x.applied = p;
    }
    ID3D11DepthStencilState* depth = DepthState(x, *p);
    const UINT reference = p->dynamic ? x.stencil.reference : p->stencil.reference;
    if (depth != x.depth_bound || reference != x.reference_bound) {
        c->OMSetDepthStencilState(depth, reference);
        x.depth_bound = depth;
        x.reference_bound = reference;
    }
    const std::uint64_t version = g_descriptor_version.load(std::memory_order_relaxed);
    // The stages' resources, unless bound from the same sets, unwritten
    // since, for this pipeline (anything binding an output - a pass, a
    // dispatch - forgets them: Direct3D 11 unbinds what becomes an output).
    if (x.stage_pipeline != p || x.stage_version != version ||
        !std::equal(std::begin(x.stage_sets), std::end(x.stage_sets), x.sets[0])) {
        // (Only the sets that are others, for the same pipeline - most often one image; and of any, only what is not there.)
        bool unchanged[4] = {};
        if (x.stage_pipeline == p && x.stage_version == version)
            for (int i = 0; i < 4; ++i) unchanged[i] = x.stage_sets[i] == x.sets[0][i];
        x.stage_pipeline = p;
        x.stage_version = version;
        std::copy(x.sets[0], x.sets[0] + 4, x.stage_sets);
        const auto other = [](auto& bound, UINT reg, auto* now) {
            if (reg >= Exec::kRegisters) return true;
            if (bound[reg] == now) return false;
            return bound[reg] = now, true;
        };
        BindStage(x.sets[0], p->vs_slots,
                  [&](UINT reg, ID3D11ShaderResourceView* v) { if (other(x.stage_views[0], reg, v)) c->VSSetShaderResources(reg, 1, &v); },
                  [&](UINT reg, ID3D11SamplerState* s) { if (other(x.stage_samplers[0], reg, s)) c->VSSetSamplers(reg, 1, &s); }, nullptr, nullptr, unchanged);
        BindStage(x.sets[0], plain ? p->plain_slots : p->ps_slots,
                  [&](UINT reg, ID3D11ShaderResourceView* v) { if (other(x.stage_views[1], reg, v)) c->PSSetShaderResources(reg, 1, &v); },
                  [&](UINT reg, ID3D11SamplerState* s) { if (other(x.stage_samplers[1], reg, s)) c->PSSetSamplers(reg, 1, &s); }, nullptr, nullptr, unchanged);
    }
    PushConstants(x, false);
    if (x.dynamic_at != x.dynamic_bound) BindDynamic(x);       // (cheap: a native draw changes it, others do not)
    if (std::memcmp(&x.viewport, &x.viewport_bound, sizeof x.viewport) != 0) {
        c->RSSetViewports(1, &x.viewport);
        x.viewport_bound = x.viewport;
    }
    if (std::memcmp(&x.scissor, &x.scissor_bound, sizeof x.scissor) != 0) {
        c->RSSetScissorRects(1, &x.scissor);
        x.scissor_bound = x.scissor;
    }
    // The vertices (a host buffer's drawn part went to its GPU twin as the
    // command buffer was submitted: CommandBuffer::uploads).
    for (std::uint32_t i = 0; i < 2; ++i) {
        Exec::VertexBinding& vb = x.vbs[i];
        if (!vb.buffer || !p->layout || !MakeGpuBuffer(vb.buffer)) continue;
        const UINT offset = UINT(vb.offset), s = vb.stride;
        if (x.vb_bound[i] == vb.buffer && x.vb_offset[i] == offset && x.vb_stride[i] == s) continue;
        c->IASetVertexBuffers(i, 1, &vb.buffer->gpu, &s, &offset);
        x.vb_bound[i] = vb.buffer;
        x.vb_offset[i] = offset;
        x.vb_stride[i] = s;
    }
}

/* A texture a dispatch both samples and writes (gfx::State::kStorage:
   the effects' target, read filtered beside its storage view): Direct3D 11
   unbinds a resource's SRV while it is a UAV, so the SRV reads a copy made
   just before - what the dispatch read anyway, as no invocation waits for
   another's writes. Copies kept by size and format, the last used of them. */
struct ReadingCopy {
    ID3D11Texture2D* first = nullptr;
    ID3D11ShaderResourceView* second = nullptr;
    std::uint64_t used = 0;
};
std::map<std::tuple<UINT, UINT, UINT, DXGI_FORMAT>, ReadingCopy> g_copies;
constexpr std::size_t kMostCopies = 16;             // (a dispatch reads eight at most)
std::uint64_t g_copy_uses = 0;

ID3D11ShaderResourceView* CopyForReading(ID3D11ShaderResourceView* srv) {
    ID3D11Resource* resource = nullptr;
    srv->GetResource(&resource);
    ID3D11Texture2D* source = nullptr;
    if (FAILED(resource->QueryInterface(__uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&source)))) {
        resource->Release();
        return nullptr;
    }
    resource->Release();
    D3D11_TEXTURE2D_DESC td{};
    source->GetDesc(&td);
    D3D11_SHADER_RESOURCE_VIEW_DESC vd{};
    srv->GetDesc(&vd);
    auto& copy = g_copies[{td.Width, td.Height, td.MipLevels, vd.Format}];
    if (!copy.first) {
        D3D11_TEXTURE2D_DESC cd = td;
        cd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        cd.MiscFlags = 0;
        cd.CPUAccessFlags = 0;
        cd.Usage = D3D11_USAGE_DEFAULT;
        if (FAILED(g_gpu->device->CreateTexture2D(&cd, nullptr, &copy.first)) ||
            FAILED(g_gpu->device->CreateShaderResourceView(copy.first, &vd, &copy.second))) {
            Release(copy.first);
            source->Release();
            return nullptr;
        }
        if (g_copies.size() > kMostCopies) {
            auto oldest = g_copies.end();
            for (auto it = g_copies.begin(); it != g_copies.end(); ++it)
                if (&it->second != &copy && (oldest == g_copies.end() || it->second.used < oldest->second.used)) oldest = it;
            Release(oldest->second.second);
            Release(oldest->second.first);
            g_copies.erase(oldest);
        }
    }
    copy.used = ++g_copy_uses;
    g_gpu->context->CopyResource(copy.first, source);
    source->Release();
    return copy.second;
}

bool SameResource(ID3D11View* a, ID3D11View* b) {
    if (!a || !b) return false;
    ID3D11Resource* ra = nullptr;
    ID3D11Resource* rb = nullptr;
    a->GetResource(&ra);
    b->GetResource(&rb);
    const bool same = ra == rb;
    ra->Release();
    rb->Release();
    return same;
}

void RunCompute(Exec& x, std::uint32_t gx, std::uint32_t gy, std::uint32_t gz) {
    Pipeline* p = x.compute;
    if (!p || !p->cs) return;
    ID3D11DeviceContext* c = g_gpu->context;
    x.ForgetStages();                       // (its outputs unbound from the draws' inputs)
    c->CSSetShader(p->cs, nullptr, 0);
    PushConstants(x, true);
    ID3D11UnorderedAccessView* uavs[8] = {};
    UINT uav_count = 0;
    ID3D11ShaderResourceView* srvs[16] = {};
    UINT srv_count = 0;
    BindStage(x.sets[1], p->cs_slots,
              [&](UINT reg, ID3D11ShaderResourceView* v) {
                  if (reg < 16) {
                      srvs[reg] = v;
                      srv_count = std::max<UINT>(srv_count, reg + 1);
                  }
              },
              [&](UINT reg, ID3D11SamplerState* s) { c->CSSetSamplers(reg, 1, &s); }, uavs, &uav_count);
    // An image both read and written here: read from a copy.
    for (UINT i = 0; i < srv_count; ++i)
        for (UINT u = 0; u < uav_count && srvs[i]; ++u)
            if (SameResource(srvs[i], uavs[u])) {
                srvs[i] = CopyForReading(srvs[i]);
                break;
            }
    // (Unbound first: an image read here may still be a UAV of the last.)
    ID3D11UnorderedAccessView* none_uav[8] = {};
    c->CSSetUnorderedAccessViews(0, 8, none_uav, nullptr);
    if (srv_count) c->CSSetShaderResources(0, srv_count, srvs);
    if (uav_count) c->CSSetUnorderedAccessViews(0, uav_count, uavs, nullptr);
    c->Dispatch(gx, gy, gz);
    ID3D11ShaderResourceView* none_srv[16] = {};
    if (srv_count) c->CSSetShaderResources(0, srv_count, none_srv);
    if (uav_count) c->CSSetUnorderedAccessViews(0, uav_count, none_uav, nullptr);
}

/* A device buffer's words into an RGBA8 image (CopyToImage from
   the GPU's own memory: Direct3D 11 copies no buffer to a texture). */
ID3D11ComputeShader* g_buffer_to_image = nullptr;
ID3D11Buffer* g_copy_params = nullptr;
bool g_buffer_to_image_failed = false;
const char kBufferToImage[] = R"(
ByteAddressBuffer src : register(t0);
RWTexture2D<uint> dst : register(u0);
cbuffer Copy : register(b1) { uint first, row_length, x0, y0, w, h, pad0, pad1; };
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= w || id.y >= h) return;
    dst[uint2(x0 + id.x, y0 + id.y)] = src.Load((first + id.y * row_length + id.x) * 4);
}
)";

bool CopyBufferWordsToImage(Buffer* b, Image* image, const gfx::BufferImageCopy& r) {
    if (image->format != gfx::Format::kRgba8) return false;
    if (!g_buffer_to_image && !g_buffer_to_image_failed) {
        ID3DBlob* code = nullptr;
        if (FAILED(D3DCompile(kBufferToImage, sizeof kBufferToImage - 1, "buffer_to_image", nullptr, nullptr, "main",
                              "cs_5_0", 0, 0, &code, nullptr)) ||
            FAILED(g_gpu->device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr,
                                                      &g_buffer_to_image)))
            g_buffer_to_image_failed = true;
        Release(code);
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = 32;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        if (!g_buffer_to_image_failed && FAILED(g_gpu->device->CreateBuffer(&d, nullptr, &g_copy_params)))
            g_buffer_to_image_failed = true;
    }
    if (g_buffer_to_image_failed) return false;
    View* view = WholeView(image);
    ID3D11UnorderedAccessView* uav = UavOf(view, true);
    ID3D11ShaderResourceView* srv = BufferSrv(b, 0, 0);
    if (!uav || !srv) return false;
    const std::uint32_t params[8] = {std::uint32_t(r.offset / 4), r.row ? r.row : r.width, std::uint32_t(r.x),
                                     std::uint32_t(r.y), r.width, r.height, 0, 0};
    ID3D11DeviceContext* c = g_gpu->context;
    c->UpdateSubresource(g_copy_params, 0, nullptr, params, 0, 0);
    ID3D11UnorderedAccessView* none_uav[8] = {};
    c->CSSetUnorderedAccessViews(0, 8, none_uav, nullptr);
    c->CSSetShader(g_buffer_to_image, nullptr, 0);
    c->CSSetConstantBuffers(1, 1, &g_copy_params);
    c->CSSetShaderResources(0, 1, &srv);
    c->CSSetUnorderedAccessViews(0, 1, &uav, nullptr);
    c->Dispatch((r.width + 7) / 8, (r.height + 7) / 8, 1);
    ID3D11ShaderResourceView* none = nullptr;
    c->CSSetShaderResources(0, 1, &none);
    c->CSSetUnorderedAccessViews(0, 1, none_uav, nullptr);
    return true;
}

/* Depth from host memory into a depth buffer (CopyToImage of its
   depth: Direct3D 11 updates no depth-stencil resource) - the floats into a
   texture, drawn into the depth with SV_Depth; the stencil as it was. */
struct DepthUpload {
    ID3D11VertexShader* vs = nullptr;
    ID3D11PixelShader* ps = nullptr;
    ID3D11DepthStencilState* write = nullptr;
    ID3D11BlendState* none = nullptr;
    bool failed = false;
} g_depth_upload;
const char kDepthUpload[] = R"(
Texture2D<float> depth : register(t0);
cbuffer Place : register(b1) { int2 origin; int2 pad; };
float4 vs_main(uint id : SV_VertexID) : SV_Position {
    const float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
float ps_main(float4 at : SV_Position) : SV_Depth { return depth.Load(int3(int2(at.xy) - origin, 0)); }
)";

void UploadDepth(Image* img, const std::uint8_t* from, const gfx::BufferImageCopy& r) {
    DepthUpload& u = g_depth_upload;
    ID3D11Device* dev = g_gpu->device;
    if (!u.vs && !u.failed) {
        ID3DBlob* code = nullptr;
        u.failed = FAILED(D3DCompile(kDepthUpload, sizeof kDepthUpload - 1, "depth_upload", nullptr, nullptr, "vs_main",
                                     "vs_5_0", 0, 0, &code, nullptr)) ||
                   FAILED(dev->CreateVertexShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &u.vs));
        Release(code);
        u.failed = u.failed ||
                   FAILED(D3DCompile(kDepthUpload, sizeof kDepthUpload - 1, "depth_upload", nullptr, nullptr, "ps_main",
                                     "ps_5_0", 0, 0, &code, nullptr)) ||
                   FAILED(dev->CreatePixelShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &u.ps));
        Release(code);
        D3D11_DEPTH_STENCIL_DESC dd{};
        dd.DepthEnable = TRUE;
        dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
        dd.DepthFunc = D3D11_COMPARISON_ALWAYS;
        u.failed = u.failed || FAILED(dev->CreateDepthStencilState(&dd, &u.write));
        D3D11_BLEND_DESC bd{};
        bd.RenderTarget[0].SrcBlend = bd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
        bd.RenderTarget[0].DestBlend = bd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
        bd.RenderTarget[0].BlendOp = bd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
        u.failed = u.failed || FAILED(dev->CreateBlendState(&bd, &u.none));
    }
    if (u.failed) {
        Unsupported("a buffer copied into a depth buffer");
        return;
    }
    const UINT w = r.width, h = r.height;
    const UINT row = r.row ? r.row : w;
    D3D11_TEXTURE2D_DESC td{};
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R32_FLOAT;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    const D3D11_SUBRESOURCE_DATA data{from, row * 4, 0};
    ID3D11Texture2D* texture = nullptr;
    ID3D11ShaderResourceView* srv = nullptr;
    if (FAILED(dev->CreateTexture2D(&td, &data, &texture)) ||
        FAILED(dev->CreateShaderResourceView(texture, nullptr, &srv))) {
        Release(texture);
        return;
    }
    ID3D11Buffer* place = nullptr;
    const std::int32_t origin[4] = {r.x, r.y, 0, 0};
    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = sizeof origin;
    bd.Usage = D3D11_USAGE_IMMUTABLE;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    const D3D11_SUBRESOURCE_DATA place_data{origin, 0, 0};
    dev->CreateBuffer(&bd, &place_data, &place);
    ID3D11DeviceContext* c = g_gpu->context;
    ID3D11DepthStencilView* dsv = DsvOf(WholeView(img));
    c->OMSetRenderTargets(0, nullptr, dsv);
    c->OMSetDepthStencilState(u.write, 0);
    const float factor[4] = {};
    c->OMSetBlendState(u.none, factor, 0xFFFFFFFFu);
    c->RSSetState(g_gpu->scissored);
    const D3D11_VIEWPORT vp{float(r.x), float(r.y), float(w), float(h), 0.0f, 1.0f};
    const D3D11_RECT scissor{r.x, r.y, LONG(r.x + std::int32_t(w)),
                             LONG(r.y + std::int32_t(h))};
    c->RSSetViewports(1, &vp);
    c->RSSetScissorRects(1, &scissor);
    c->IASetInputLayout(nullptr);
    c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c->VSSetShader(u.vs, nullptr, 0);
    c->PSSetShader(u.ps, nullptr, 0);
    c->PSSetShaderResources(0, 1, &srv);
    c->PSSetConstantBuffers(1, 1, &place);
    c->Draw(3, 0);
    ID3D11ShaderResourceView* none = nullptr;
    c->PSSetShaderResources(0, 1, &none);
    c->OMSetRenderTargets(0, nullptr, nullptr);
    Release(place);
    Release(srv);
    Release(texture);
}

/* A staging texture or buffer for a read-back, made a copy. */
ID3D11Texture2D* StagingTexture(DXGI_FORMAT format, UINT width, UINT height) {
    D3D11_TEXTURE2D_DESC d{};
    d.Width = width;
    d.Height = height;
    d.MipLevels = 1;
    d.ArraySize = 1;
    d.Format = format;
    d.SampleDesc.Count = 1;
    d.Usage = D3D11_USAGE_STAGING;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ID3D11Texture2D* t = nullptr;
    if (FAILED(g_gpu->device->CreateTexture2D(&d, nullptr, &t))) return nullptr;
    return t;
}

ID3D11Buffer* StagingBuffer(UINT bytes) {
    D3D11_BUFFER_DESC d{};
    d.ByteWidth = (bytes + 15) & ~15u;
    d.Usage = D3D11_USAGE_STAGING;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ID3D11Buffer* b = nullptr;
    if (FAILED(g_gpu->device->CreateBuffer(&d, nullptr, &b))) return nullptr;
    return b;
}

void FinishReadback(Readback& r) {
    ID3D11DeviceContext* c = g_gpu->context;
    D3D11_MAPPED_SUBRESOURCE m;
    if (SUCCEEDED(c->Map(r.staging, 0, D3D11_MAP_READ, 0, &m))) {
        const auto* from = static_cast<const std::uint8_t*>(m.pData);
        if (r.buffer) {
            std::memcpy(r.to, from, r.row_bytes);
        } else {
            for (std::uint32_t y = 0; y < r.rows; ++y) {
                const std::uint8_t* row = from + std::size_t(y) * m.RowPitch;
                std::uint8_t* to = r.to + std::size_t(y) * r.dst_pitch;
                if (r.keep == r.texel) {
                    std::memcpy(to, row, r.row_bytes);
                } else {
                    const std::uint32_t texels = r.row_bytes / r.texel;
                    for (std::uint32_t i = 0; i < texels; ++i) std::memcpy(to + i * r.keep, row + i * r.texel, r.keep);
                }
            }
        }
        c->Unmap(r.staging, 0);
    }
    Release(r.staging);
}

std::mutex g_objects_lock;              // the descriptor pools' sets (made from more than one thread)

/* PS2HOST_D3D11_DEBUG=1 (the device made with the SDK's debug layer): its
   messages to the log at each submission, each once. */
void SayDebugMessages() {
    Held<ID3D11InfoQueue> queue_of;
    if (FAILED(g_gpu->device->QueryInterface(__uuidof(ID3D11InfoQueue), reinterpret_cast<void**>(&queue_of.p)))) return;
    ID3D11InfoQueue* const queue = queue_of.p;
    static std::set<std::string> said;
    const UINT64 count = queue->GetNumStoredMessages();
    for (UINT64 i = 0; i < count; ++i) {
        SIZE_T bytes = 0;
        queue->GetMessage(i, nullptr, &bytes);
        std::vector<char> buffer(bytes);
        auto* m = reinterpret_cast<D3D11_MESSAGE*>(buffer.data());
        if (FAILED(queue->GetMessage(i, m, &bytes))) continue;
        std::string text(m->pDescription, m->DescriptionByteLength ? m->DescriptionByteLength - 1 : 0);
        if (said.size() < 200 && said.insert(text).second) std::fprintf(stderr, "[d3d11 debug] %s\n", text.c_str());
    }
    queue->ClearStoredMessages();
}

// ----------------------------------------------------------- gfx's commands

Buffer* Of(gfx::Buffer b) { return reinterpret_cast<Buffer*>(b); }
Image* Of(gfx::Image i) { return reinterpret_cast<Image*>(i); }
View* Of(gfx::View v) { return reinterpret_cast<View*>(v); }

// (Direct3D 11 orders its own work.)
void CommandBuffer::Barrier(gfx::Scope, gfx::Scope) { Add(render_census::kBarriers); }
void CommandBuffer::Move(gfx::Image, std::uint32_t, std::uint32_t, gfx::State, gfx::State, gfx::Stage) {
    Add(render_census::kBarriers);
}

void CommandBuffer::BindPipeline(gfx::Point point, gfx::Pipeline pipeline) {
    Add(render_census::kPipelines);
    auto* p = reinterpret_cast<Pipeline*>(pipeline);
    const bool compute = point == gfx::Point::kCompute;
    // (A pipeline with dynamic strides keeps those bound - the renderer binds
    // its ranges' stream at stride 0 and leaves it bound across pipelines.)
    if (!compute && p && !p->dyn_stride)
        for (int i = 0; i < 4; ++i) bound[i].stride = p->strides[i];
    steps.push_back([p, compute](Exec& x) {
        if (compute) {
            x.compute = p;
        } else {
            x.graphics = p;
            // The vertex strides as made (a pipeline without dynamic ones).
            if (p && !p->dyn_stride)
                for (int i = 0; i < 4; ++i) x.vbs[i].stride = p->strides[i];
        }
    });
}

void CommandBuffer::BindSets(gfx::Point point, gfx::PipelineLayout, std::uint32_t first, std::uint32_t count,
                             const gfx::Set* sets, std::uint32_t dynamic_count, const std::uint32_t* dynamic_offsets) {
    Add(render_census::kDescriptors);
    DescriptorSet* bound[4] = {};
    for (std::uint32_t i = 0; i < count && first + i < 4; ++i) bound[i] = reinterpret_cast<DescriptorSet*>(sets[i]);
    const int which = point == gfx::Point::kCompute ? 1 : 0;
    // The dynamic descriptors' offsets, in their order (set by set, binding by binding): the first one's byte offset
    // the draw's (spirv_to_hlsl's _ps2gpu_dynamic: the native meshes' header, set 3's
    // binding 1 - the only dynamic one the renderer has; b12 bound from the table of offsets there: ApplyGraphics),
    // its bytes read by this command buffer.
    bool has_dynamic = false;
    std::uint32_t dynamic_at = 0;
    std::uint32_t used = 0;
    for (std::uint32_t i = 0; i < count && first + i < 4; ++i) {
        if (!bound[i]) continue;
        for (const auto& [binding, d] : bound[i]->bindings) {
            if (d.type != gfx::Binding::kStorageBufferDynamic)
                continue;
            const std::uint32_t offset = used < dynamic_count && dynamic_offsets ? dynamic_offsets[used] : 0;
            ++used;
            if (has_dynamic) {
                Unsupported("a second dynamic descriptor");
                continue;
            }
            has_dynamic = true;
            dynamic_at = std::uint32_t(d.offset) + offset;
            const std::uint64_t range = !d.range && d.buffer ? d.buffer->size - dynamic_at : d.range;
            Reads(d.buffer, dynamic_at, dynamic_at + range);
        }
    }
    steps.push_back([which, first, count, b0 = bound[0], b1 = bound[1], b2 = bound[2], b3 = bound[3],
                              has_dynamic, dynamic_at](Exec& x) {
        DescriptorSet* b[4] = {b0, b1, b2, b3};
        for (std::uint32_t i = 0; i < count && first + i < 4; ++i) x.sets[which][first + i] = b[i];
        if (has_dynamic && which == 0) x.dynamic_at = dynamic_at;
    });
}

void CommandBuffer::BindIndices(gfx::Buffer buffer, std::uint64_t offset) {
    Add(render_census::kIndexBuffers);
    Buffer* b = Of(buffer);
    index = BoundIndex{b, offset};
    steps.push_back([b, offset](Exec& x) {
        x.ib = b;
        x.ib_offset = offset;
    });
}

void CommandBuffer::DrawIndexed(std::uint32_t indices, std::uint32_t first, std::int32_t base, std::uint32_t instances,
                                std::uint32_t first_instance) {
    Add(render_census::kVkDraws);
    const std::uint64_t from = index.offset + std::uint64_t(first) * 4;
    Reads(index.buffer, from, from + std::uint64_t(indices) * 4);
    steps.push_back([=](Exec& x) {
        if (!x.graphics || !x.ib || !MakeGpuBuffer(x.ib)) return;
        ApplyGraphics(x);
        const UINT offset = UINT(x.ib_offset);
        if (x.ib_bound != x.ib || x.ib_bound_offset != offset) {
            g_gpu->context->IASetIndexBuffer(x.ib->gpu, DXGI_FORMAT_R32_UINT, offset);
            x.ib_bound = x.ib;
            x.ib_bound_offset = offset;
        }
        if (instances == 1 && !first_instance) g_gpu->context->DrawIndexed(indices, first, base);
        else g_gpu->context->DrawIndexedInstanced(indices, instances, first, base, first_instance);
    });
}

void CommandBuffer::Push(gfx::PipelineLayout, std::uint32_t stages, std::uint32_t offset, std::uint32_t size,
                         const void* values) {
    Add(render_census::kPushes);
    Add(render_census::kPushBytes, size);
    std::array<std::uint8_t, 256> bytes;
    offset = std::min<std::uint32_t>(offset, 256);
    size = std::min<std::uint32_t>(size, 256 - offset);
    std::memcpy(bytes.data(), values, size);
    const bool graphics = (stages & (gfx::kVertexStage | gfx::kFragmentStage)) != 0;
    const bool compute = (stages & gfx::kComputeStage) != 0;
    steps.push_back([offset, size, bytes, graphics, compute](Exec& x) {
        for (int k = 0; k < 2; ++k) {
            if (!(k ? compute : graphics)) continue;
            std::memcpy(x.push[k] + offset, bytes.data(), size);
            x.push_dirty[k] = true;
        }
    });
}

void CommandBuffer::BindVertexBuffers(std::uint32_t count, const gfx::Buffer* buffers, const std::uint64_t* offsets,
                                      const std::uint64_t* strides) {
    Add(render_census::kVertexBuffers);
    for (std::uint32_t slot = 0; slot < count && slot < 4; ++slot) {
        Buffer* b = Of(buffers[slot]);
        const std::uint64_t offset = offsets[slot];
        const bool has_stride = strides != nullptr;
        const std::uint32_t stride = strides ? std::uint32_t(strides[slot]) : 0;
        Bound& at = bound[slot];
        at.buffer = b;
        at.offset = offset;
        if (has_stride) at.stride = stride;
        steps.push_back([=](Exec& x) {
            x.vbs[slot].buffer = b;
            x.vbs[slot].offset = offset;
            if (has_stride) x.vbs[slot].stride = stride;
        });
    }
}

void CommandBuffer::SetViewport(const gfx::Viewport& v) {
    Add(render_census::kViewports);
    const D3D11_VIEWPORT vp{v.x, v.y, v.width, v.height, v.nearest, v.farthest};
    steps.push_back([vp](Exec& x) { x.viewport = vp; });
}

void CommandBuffer::SetScissor(const gfx::Rect& r) {
    Add(render_census::kScissors);
    const D3D11_RECT rect{LONG(r.offset.x), LONG(r.offset.y), LONG(r.offset.x + std::int32_t(r.extent.width)),
                          LONG(r.offset.y + std::int32_t(r.extent.height))};
    steps.push_back([rect](Exec& x) { x.scissor = rect; });
}

void CommandBuffer::SetDepthTest(bool on) {
    Add(render_census::kStates);
    steps.push_back([on](Exec& x) { x.depth_test = on; });
}
void CommandBuffer::SetDepthWrite(bool on) {
    Add(render_census::kStates);
    steps.push_back([on](Exec& x) { x.depth_write = on; });
}
void CommandBuffer::SetDepthCompare(gfx::Compare compare) {
    Add(render_census::kStates);
    steps.push_back([compare](Exec& x) { x.depth_compare = compare; });
}
void CommandBuffer::SetStencilTest(bool on) {
    steps.push_back([on](Exec& x) { x.stencil_test = on; });
}
void CommandBuffer::SetStencil(const gfx::Stencil& stencil) {
    steps.push_back([stencil](Exec& x) { x.stencil = stencil; });
}

void CommandBuffer::Draw(std::uint32_t vertices, std::uint32_t first) {
    Add(render_census::kVkDraws);
    for (const Bound& b : bound) {
        if (!b.buffer) continue;
        const std::uint64_t lo = b.offset + std::uint64_t(first) * b.stride;
        Reads(b.buffer, lo, lo + (b.stride ? std::uint64_t(vertices) * b.stride : 64));
    }
    steps.push_back([=](Exec& x) {
        if (!x.graphics) return;
        ApplyGraphics(x);
        g_gpu->context->Draw(vertices, first);
    });
}

void CommandBuffer::Dispatch(std::uint32_t gx, std::uint32_t gy, std::uint32_t gz) {
    Add(render_census::kDispatches);
    steps.push_back([=](Exec& x) { RunCompute(x, gx, gy, gz); });
}

void CommandBuffer::BeginPass(const gfx::Pass& pass) {
    Add(render_census::kPassBegins);
    View* colour = pass.colour ? Of(pass.colour->view) : nullptr;
    const gfx::Attachment* z = pass.depth;
    const gfx::Attachment* s = pass.stencil ? pass.stencil : z;
    View* depth = z ? Of(z->view) : nullptr;
    const bool clear_colour = colour && pass.colour->load == gfx::Load::kClear;
    std::array<float, 4> colour_value{};
    if (colour) std::memcpy(colour_value.data(), pass.colour->clear.colour, sizeof colour_value);
    const bool clear_depth = z && z->load == gfx::Load::kClear;
    const bool clear_stencil = s && s->load == gfx::Load::kClear;
    const float depth_value = z ? z->clear.depth : 0.0f;
    const std::uint32_t stencil_value = s ? s->clear.stencil : 0;
    steps.push_back([=](Exec& x) {
        ID3D11DeviceContext* c = g_gpu->context;
        // (What a draw sampled may be drawn into now: unbound first.)
        ID3D11ShaderResourceView* none[16] = {};
        c->PSSetShaderResources(0, 16, none);
        x.ForgetStages();
        ID3D11RenderTargetView* rtv = RtvOf(colour);
        ID3D11DepthStencilView* dsv = DsvOf(depth);
        // (Direct3D 11 binds a depth buffer only with a target of its own size, where Vulkan draws where both are: a
        // target taller than its depth buffer (Flush's kDepthRows), drawn through a stand-in of the depth buffer's.
        // Refused, the pass is not drawn: said once.)
        View* drawn = colour;
        if (rtv && dsv && colour->image && depth->image &&
            ((colour->image->width >> colour->base) != depth->image->width ||
             (colour->image->height >> colour->base) != depth->image->height)) {
            View* stand_in = StandIn(colour, depth->image->width, depth->image->height);
            if (stand_in && (rtv = RtvOf(stand_in))) {
                if (!clear_colour) CopyShared(colour, stand_in);
                drawn = stand_in;
                x.stood_in = colour;
            } else {
                static bool said = false;
                if (!said)
                    std::fprintf(stderr, "[d3d11] a pass's target (%ux%u) and depth buffer (%ux%u) of different "
                                 "sizes: not drawn\n", colour->image->width, colour->image->height,
                                 depth->image->width, depth->image->height);
                said = true;
            }
        }
        c->OMSetRenderTargets(rtv ? 1 : 0, rtv ? &rtv : nullptr, dsv);
        x.colour = drawn;
        x.dsv = dsv;
        x.colour_uint = false;
        if (rtv && clear_colour) c->ClearRenderTargetView(rtv, colour_value.data());
        if (dsv && (clear_depth || clear_stencil))
            c->ClearDepthStencilView(dsv, (clear_depth ? D3D11_CLEAR_DEPTH : 0) | (clear_stencil ? D3D11_CLEAR_STENCIL : 0),
                                     depth_value, UINT8(stencil_value));
        x.applied = nullptr;
    });
}

void CommandBuffer::EndPass() {
    steps.push_back([](Exec& x) {
        g_gpu->context->OMSetRenderTargets(0, nullptr, nullptr);
        if (x.stood_in) CopyShared(x.colour, x.stood_in);     // (the stand-in's drawing into the target)
        x.stood_in = nullptr;
        x.colour = nullptr;
        x.dsv = nullptr;
        x.colour_uint = false;
    });
}

void CommandBuffer::Execute(gfx::Commands* secondary) {
    auto* list = static_cast<CommandBuffer*>(secondary);
    for (const auto& [b, range] : list->uploads) Reads(b, range.first, range.second);
    steps.push_back([list](Exec& x) {
        Exec inner;                     // (a secondary inherits no state but its pass)
        inner.readbacks = x.readbacks;
        inner.colour = x.colour;
        inner.dsv = x.dsv;
        inner.colour_uint = x.colour_uint;
        inner.disjoint = x.disjoint;    // (one timestamp clock a submission)
        for (Step& step : list->steps) step(inner);
        x.disjoint = std::move(inner.disjoint);
        // (Its draws left their own pipeline, push constants, vertices and
        // states on the context: what x had bound isn't any more.)
        x.ForgetBound();
    });
}

void CommandBuffer::CopyBuffer(gfx::Buffer from, std::uint64_t from_offset, gfx::Buffer to, std::uint64_t to_offset,
                               std::uint64_t bytes) {
    Buffer* s = Of(from);
    Buffer* d = Of(to);
    steps.push_back([=](Exec& x) {
        ID3D11DeviceContext* c = g_gpu->context;
        if (s->host() && !d->host()) {
            UpdateOnGpu(d->gpu, UINT(to_offset), s->bytes() + from_offset, UINT(bytes));
        } else if (!s->host() && d->host()) {
            ID3D11Buffer* staging = StagingBuffer(UINT(bytes));
            if (!staging) return;
            const D3D11_BOX box{UINT(from_offset), 0, 0, UINT(from_offset + bytes), 1, 1};
            c->CopySubresourceRegion(staging, 0, 0, 0, 0, s->gpu, 0, &box);
            Readback rb;
            rb.staging = staging;
            rb.to = d->bytes() + to_offset;
            rb.row_bytes = UINT(bytes);
            rb.buffer = true;
            if (x.readbacks) x.readbacks->push_back(rb);
        } else if (!s->host() && !d->host()) {
            const D3D11_BOX box{UINT(from_offset), 0, 0, UINT(from_offset + bytes), 1, 1};
            c->CopySubresourceRegion(d->gpu, 0, UINT(to_offset), 0, 0, s->gpu, 0, &box);
        } else {
            std::memcpy(d->bytes() + to_offset, s->bytes() + from_offset, std::size_t(bytes));
        }
    });
}

void CommandBuffer::UpdateBuffer(gfx::Buffer to, std::uint64_t offset, std::uint64_t size, const void* data) {
    Buffer* d = Of(to);
    std::vector<std::uint8_t> bytes(static_cast<const std::uint8_t*>(data),
                                    static_cast<const std::uint8_t*>(data) + size);
    steps.push_back([d, offset, bytes](Exec&) {
        if (d->host()) {
            std::memcpy(d->bytes() + offset, bytes.data(), bytes.size());
            return;
        }
        UpdateOnGpu(d->gpu, UINT(offset), bytes.data(), UINT(bytes.size()));
    });
}

void CommandBuffer::FillBuffer(gfx::Buffer to, std::uint64_t offset, std::uint64_t bytes, std::uint32_t value) {
    Buffer* d = Of(to);
    steps.push_back([d, offset, bytes, value](Exec&) {
        if (d->host()) {
            for (std::uint64_t i = 0; i + 4 <= bytes; i += 4) std::memcpy(d->bytes() + offset + i, &value, 4);
            return;
        }
        ID3D11UnorderedAccessView* uav = BufferUav(d, offset, bytes);
        if (uav) {
            const UINT v[4] = {value, value, value, value};
            g_gpu->context->ClearUnorderedAccessViewUint(uav, v);
        } else {
            std::vector<std::uint32_t> words(std::size_t(bytes / 4), value);
            const D3D11_BOX box{UINT(offset), 0, 0, UINT(offset + bytes), 1, 1};
            g_gpu->context->UpdateSubresource(d->gpu, 0, &box, words.data(), 0, 0);
        }
    });
}

void CommandBuffer::CopyToImage(gfx::Buffer from, gfx::Image to, const gfx::BufferImageCopy* regions,
                                std::uint32_t count) {
    Add(render_census::kImageUploads);
    Buffer* s = Of(from);
    Image* img = Of(to);
    std::vector<gfx::BufferImageCopy> copies(regions, regions + count);
    steps.push_back([s, img, copies](Exec& x) {
        ID3D11DeviceContext* c = g_gpu->context;
        for (const gfx::BufferImageCopy& r : copies) {
            if (img->depth) {
                if (s->host()) UploadDepth(img, s->bytes() + r.offset, r);
                else Unsupported("a GPU buffer copied into a depth buffer");
                x.ForgetBound();                // (its own shaders and states set)
                continue;
            }
            if (!s->host()) {
                if (!CopyBufferWordsToImage(s, img, r)) Unsupported("a GPU buffer copied into a non-RGBA8 image");
                x.ForgetStages();
                continue;
            }
            const std::uint32_t row_texels = r.row ? r.row : r.width;
            const std::uint32_t rows = r.height;
            std::uint32_t pitch = row_texels * TexelBytes(img->format);
            std::uint32_t slice = pitch * rows;
            if (Block(img->format)) {
                pitch = ((row_texels + 3) / 4) * TexelBytes(img->format);
                slice = pitch * ((rows + 3) / 4);
            }
            // (compressed: whole blocks, a level's last ones past its edge - refused otherwise, the level left empty)
            const UINT whole = Block(img->format) ? 3 : 0;
            const D3D11_BOX box{UINT(r.x), UINT(r.y), 0,
                                (UINT(r.x) + r.width + whole) & ~whole, (UINT(r.y) + r.height + whole) & ~whole,
                                1};
            c->UpdateSubresource(img->texture, D3D11CalcSubresource(r.level, 0, img->levels), &box,
                                 s->bytes() + r.offset, pitch, slice);
        }
    });
}

void CommandBuffer::CopyToBuffer(gfx::Image from, gfx::Buffer to, const gfx::BufferImageCopy& r) {
    Add(render_census::kReadBacks);
    Image* img = Of(from);
    Buffer* d = Of(to);
    steps.push_back([img, d, r](Exec& x) {
        if (!d->host()) {
            Unsupported("an image copied into a GPU buffer");
            return;
        }
        ID3D11DeviceContext* c = g_gpu->context;
        const UINT w = r.width, h = r.height;
        // A depth buffer's whole (Direct3D 11 copies no part of one),
        // its depth kept - four bytes of each eight.
        const bool whole = img->depth;
        ID3D11Texture2D* staging = StagingTexture(TextureFormat(img->format), whole ? img->width : w,
                                                  whole ? img->height : h);
        if (!staging) return;
        const UINT sub = D3D11CalcSubresource(r.level, 0, img->levels);
        if (whole) {
            c->CopySubresourceRegion(staging, 0, 0, 0, 0, img->texture, sub, nullptr);
        } else {
            const D3D11_BOX box{UINT(r.x), UINT(r.y), 0, UINT(r.x) + w,
                                UINT(r.y) + h, 1};
            c->CopySubresourceRegion(staging, 0, 0, 0, 0, img->texture, sub, &box);
        }
        Readback rb;
        rb.staging = staging;
        rb.texel = TexelBytes(img->format);
        rb.keep = img->depth ? 4 : rb.texel;
        rb.to = d->bytes() + r.offset;
        rb.rows = h;
        rb.row_bytes = w * rb.texel;
        rb.dst_pitch = (r.row ? r.row : w) * rb.keep;
        if (x.readbacks) x.readbacks->push_back(rb);
        else Release(rb.staging);
    });
}

void CommandBuffer::CopyImage(gfx::Image from, gfx::Image to, const gfx::Rect& area, gfx::Offset by) {
    Add(render_census::kImageCopies);
    Image* s = Of(from);
    Image* d = Of(to);
    steps.push_back([s, d, area, by](Exec&) {
        const UINT x = UINT(area.offset.x), y = UINT(area.offset.y);
        const D3D11_BOX box{x, y, 0, x + area.extent.width, y + area.extent.height, 1};
        g_gpu->context->CopySubresourceRegion(d->texture, 0, x + UINT(by.x), y + UINT(by.y), 0, s->texture, 0, s->depth ? nullptr : &box);
    });
}

void CommandBuffer::ClearColour(gfx::Image image, const float colour[4]) {
    Image* img = Of(image);
    const std::array<float, 4> v{colour[0], colour[1], colour[2], colour[3]};
    steps.push_back([img, v](Exec&) {
        View* view = WholeView(img);
        if (ID3D11RenderTargetView* rtv = RtvOf(view)) {
            g_gpu->context->ClearRenderTargetView(rtv, v.data());
        } else if (ID3D11UnorderedAccessView* uav = UavOf(view, false)) {
            g_gpu->context->ClearUnorderedAccessViewFloat(uav, v.data());
        } else {
            Unsupported("a clear of an image with no view to clear it through");
        }
    });
}

void CommandBuffer::ClearDepthStencil(gfx::Image image, float depth, std::uint32_t stencil) {
    Image* img = Of(image);
    steps.push_back([=](Exec&) {
        if (ID3D11DepthStencilView* dsv = DsvOf(WholeView(img)))
            g_gpu->context->ClearDepthStencilView(dsv, D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, depth, UINT8(stencil));
    });
}

void Stamp(CommandBuffer& list, QueryPool* p, std::uint32_t index) {
    if (index >= p->queries.size()) return;
    list.steps.push_back([p, index](Exec& x) {
        ID3D11Device* device = g_gpu->device;
        if (!x.disjoint) {
            auto d = std::make_shared<Disjoint>();
            D3D11_QUERY_DESC qd{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
            if (FAILED(device->CreateQuery(&qd, &d->query))) return;
            g_gpu->context->Begin(d->query);
            x.disjoint = std::move(d);
        }
        if (!p->queries[index]) {
            D3D11_QUERY_DESC qd{D3D11_QUERY_TIMESTAMP, 0};
            if (FAILED(device->CreateQuery(&qd, &p->queries[index]))) return;
        }
        g_gpu->context->End(p->queries[index]);
        p->of[index] = x.disjoint;
    });
}

// ------------------------------------------------------------ the GPU's end

/* The submission waited for, and what it read back put into host memory. */
void Wait(Fence* f) {
    // The GPU past the submission: what it read of host memory's twins (the
    // vertex rings, written with NO_OVERWRITE) may be written again.
    if (f->value && g_fence) {
        // (Looked at again after each wait: an event may still be set by a wait before this one. A lost device's fence says
        // all is done; a GPU that never answers is taken as lost, as the other backend's.)
        thread_local HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        for (int waits = 0; !Lost() && g_fence->GetCompletedValue() < f->value; ++waits) {
            if (waits == 15) {
                if (!g_device_lost.exchange(true)) std::fprintf(stderr, "[d3d11] the GPU did not answer for 15 s: taken as lost\n");
            } else if (FAILED(g_fence->SetEventOnCompletion(f->value, event))) {
                Sleep(1);
            } else {
                WaitForSingleObject(event, 1000);
            }
        }
    } else if (f->done) {
        for (int spins = 0;; ++spins) {
            HRESULT hr;
            {
                std::lock_guard<std::mutex> hold(g_gpu->context_lock);
                hr = g_gpu->context->GetData(f->done, nullptr, 0, 0);
            }
            if (hr != S_FALSE) break;
            if (spins < 64) SwitchToThread();
            else Sleep(0);
        }
    }
    if (!f->readbacks.empty()) {
        std::lock_guard<std::mutex> hold(g_gpu->context_lock);
        for (Readback& r : f->readbacks) FinishReadback(r);
        f->readbacks.clear();
    }
}

// (Asked for once the submission's fence is waited for: the queries are done
// or about to be.)
template <typename T>
bool QueryData(ID3D11Query* q, T* out) {
    for (int spins = 0; spins < 1000; ++spins) {
        HRESULT hr;
        {
            std::lock_guard<std::mutex> hold(g_gpu->context_lock);
            hr = g_gpu->context->GetData(q, out, sizeof *out, 0);
        }
        if (hr == S_OK) return true;
        if (hr != S_FALSE) return false;
        SwitchToThread();
    }
    return false;
}

/* `count` timestamps from `first`, in nanoseconds; false where there is none (or the clock did not hold). */
bool Stamps(QueryPool& p, std::uint32_t first, std::uint32_t count, std::uint64_t* out) {
    Disjoint* checked = nullptr;
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT clock{};
    for (std::uint32_t i = 0; i < count; ++i) {
        ID3D11Query* q = p.queries[first + i];
        Disjoint* d = p.of[first + i].get();
        if (!q || !d) return false;
        if (d != checked) {
            if (!QueryData(d->query, &clock) || clock.Disjoint || clock.Frequency == 0) return false;
            checked = d;
        }
        std::uint64_t ticks = 0;
        if (!QueryData(q, &ticks)) return false;
        // (In two parts: ticks * 1e9 overflows.)
        out[i] = ticks / clock.Frequency * 1000000000ull + ticks % clock.Frequency * 1000000000ull / clock.Frequency;
    }
    return true;
}

// ------------------------------------------------------------- the pipelines

bool MakeGraphics(const gfx::GraphicsDesc& desc, Pipeline* p) {
    const auto* vs = reinterpret_cast<const ShaderModule*>(desc.vertex);
    const auto* ps = reinterpret_cast<const ShaderModule*>(desc.fragment);
    if (!vs || !vs->dxbc || !ps || !ps->dxbc) {
        Unsupported("a graphics pipeline whose shader has no HLSL");
        return false;
    }
    ID3D11Device* dev = g_gpu->device;
    if (FAILED(dev->CreateVertexShader(vs->dxbc, vs->dxbc_bytes, nullptr, &p->vs))) return false;
    p->vs_slots = Reflect(vs->dxbc, vs->dxbc_bytes);
    p->logic = desc.logic != gfx::Logic::kNone;
    if (p->logic && (!g_gpu->logic_op || !ps->uint_dxbc)) {
        Unsupported("a logic op without Direct3D 11.1's");
        return false;
    }
    {
        const void* code = p->logic ? ps->uint_dxbc : ps->dxbc;
        std::size_t bytes = p->logic ? ps->uint_dxbc_bytes : ps->dxbc_bytes;
        // gs.frag's features (constant 0) other than all of them: its variant.
        const char* hlsl = p->logic ? ps->uint_hlsl : ps->hlsl;
        const std::uint32_t features = desc.fragment_constant ? *desc.fragment_constant : 0xFFFFFFFFu;
        std::shared_ptr<Variant> variant;
        static const bool whole = std::getenv("PS2HOST_D3D11_WHOLE_SHADER") != nullptr;    // (to compare)
        static const bool tagged_all = std::getenv("PS2HOST_D3D11_TAGGED") != nullptr;      // (to compare)
        if (hlsl && features != 0xFFFFFFFFu && !whole) {
            variant = Specialised(hlsl, features, tagged_all);
            if (!variant->dxbc.empty() && !tagged_all) {
                MadeShader made = MakePixelShader(variant->dxbc.data(), variant->dxbc.size());
                p->plain = made.shader;             // (none, the kept one damaged: the whole shader draws)
                p->plain_slots = std::move(made.slots);
                p->hlsl = hlsl;
                p->features = features;
                // The one with the tags asked for with it where a player's draws may carry them - a soft particle
                // (blended, no mesh), a texture pack's surface detail (a mesh's replaced texture) - not waited for
                // as the first comes.
                const bool mesh = !desc.vertex_field_count;
                if (p->plain && !PipelineCacheDir().empty() && (mesh ? (features & 2u) != 0 : desc.blend.on && (features & 1u)))
                    MakeTagged(p, std::launch::async);
            } else if (!variant->dxbc.empty()) {
                code = variant->dxbc.data();
                bytes = variant->dxbc.size();
            }
        }
        const void* const all = p->logic ? ps->uint_dxbc : ps->dxbc;
        const std::size_t all_bytes = p->logic ? ps->uint_dxbc_bytes : ps->dxbc_bytes;
        MadeShader made;
        if (code != all) made = MakePixelShader(code, bytes);
        // (Beside a variant without the tags only if there is one: a native mesh's took an integrated GPU 6 s.)
        if (!made.shader) made = hlsl ? WholeShader(all, all_bytes, p->plain != nullptr) : MakePixelShader(all, all_bytes);     // (a kept one damaged: too)
        if (!made.shader && !p->plain) return false;
        p->ps = made.shader;
        p->ps_slots = std::move(made.slots);
    }
    // The vertex input: location n is TEXCOORDn (SPIRV-Cross's naming).
    if (desc.vertex_field_count) {
        std::vector<D3D11_INPUT_ELEMENT_DESC> elements;
        for (std::uint32_t i = 0; i < desc.vertex_field_count; ++i) {
            const gfx::VertexField& a = desc.vertex_fields[i];
            D3D11_INPUT_ELEMENT_DESC e{};
            e.SemanticName = "TEXCOORD";
            e.SemanticIndex = a.location;
            e.Format = AttributeFormat(a.format);
            e.InputSlot = a.slot;
            e.AlignedByteOffset = a.offset;
            e.InputSlotClass = D3D11_INPUT_PER_VERTEX_DATA;
            for (std::uint32_t b = 0; b < desc.vertex_buffer_count && b < 4; ++b)
                if (desc.vertex_buffers[b].slot == a.slot && desc.vertex_buffers[b].per_instance)
                    e.InputSlotClass = D3D11_INPUT_PER_INSTANCE_DATA, e.InstanceDataStepRate = 1;
            elements.push_back(e);
        }
        for (std::uint32_t b = 0; b < desc.vertex_buffer_count && b < 4; ++b)
            p->strides[desc.vertex_buffers[b].slot & 3] = desc.vertex_buffers[b].stride;
        if (FAILED(dev->CreateInputLayout(elements.data(), UINT(elements.size()), vs->dxbc, vs->dxbc_bytes, &p->layout)))
            return false;
    }
    D3D11_BLEND_DESC1 bd{};
    D3D11_RENDER_TARGET_BLEND_DESC1& rt = bd.RenderTarget[0];
    rt.RenderTargetWriteMask = 0;
    if (desc.colour) {
        const gfx::Blend& a = desc.blend;
        rt.BlendEnable = a.on;
        rt.SrcBlend = BlendFactor(a.source);
        rt.DestBlend = BlendFactor(a.dest);
        rt.BlendOp = BlendOp(a.op);
        rt.SrcBlendAlpha = BlendFactor(a.source_alpha);
        rt.DestBlendAlpha = BlendFactor(a.dest_alpha);
        rt.BlendOpAlpha = D3D11_BLEND_OP_ADD;
        rt.RenderTargetWriteMask = UINT8(a.channels & 0xF);
    }
    if (!rt.BlendEnable || p->logic) {
        rt.BlendEnable = FALSE;
        rt.SrcBlend = rt.SrcBlendAlpha = D3D11_BLEND_ONE;
        rt.DestBlend = rt.DestBlendAlpha = D3D11_BLEND_ZERO;
        rt.BlendOp = rt.BlendOpAlpha = D3D11_BLEND_OP_ADD;
    }
    rt.LogicOp = D3D11_LOGIC_OP_NOOP;
    if (p->logic) {
        rt.LogicOpEnable = TRUE;
        rt.LogicOp = desc.logic == gfx::Logic::kAnd ? D3D11_LOGIC_OP_AND : D3D11_LOGIC_OP_OR;
    }
    ID3D11Device1* dev1 = nullptr;
    if (FAILED(dev->QueryInterface(__uuidof(ID3D11Device1), reinterpret_cast<void**>(&dev1))))
        return false;
    ID3D11BlendState1* blend = nullptr;
    const HRESULT made = dev1->CreateBlendState1(&bd, &blend);
    dev1->Release();
    if (FAILED(made)) return false;
    p->blend = blend;
    p->blend_constant = desc.blend.constant;
    p->depth_test = desc.depth_test;
    p->depth_write = desc.depth_write;
    p->depth_compare = desc.depth_compare;
    p->stencil_test = desc.stencil_test;
    p->stencil = desc.stencil;
    p->dynamic = desc.set_depth_stencil;
    p->dyn_stride = desc.set_strides;
    return true;
}

void DestroyPipelineObjects(Pipeline* p) {
    if (p->tagged.valid()) {                // (asked for, never drawn with)
        MadeShader made = p->tagged.get();
        Release(made.shader);
    }
    Release(p->cs);
    Release(p->vs);
    Release(p->ps);
    Release(p->plain);
    Release(p->layout);
    Release(p->blend);
}

// --------------------------------------------------------------- the device

/* What the functions above keep from one use to the next is the device's it was made on: let go with it, and as at the
   start, so that the next device (one made after another was let go) makes its own. Kept, the next one's push constants
   went to the last one's context: every dispatch and draw of it did nothing. */
void ForgetDevice() {
    Release(g_fence);
    Release(g_context4);
    g_fence_value = 0;
    g_fence_tried = false;
    Release(g_upload_ring);
    g_upload_at = kUploadRing;
    g_upload_ring_failed = false;
    Release(g_push_buffer);
    Release(g_push_ring);
    Release(g_context1);
    g_push_at = kPushRing;
    ++g_push_generation;
    g_push_ring_tried = false;
    Release(g_dynamic_table);
    g_dynamic_table_bytes = 0;
    for (auto& [key, state] : g_depth_states) Release(state);
    g_depth_states.clear();
    for (auto& [key, copy] : g_copies) {
        Release(copy.second);
        Release(copy.first);
    }
    g_copies.clear();
    Release(g_buffer_to_image);
    Release(g_copy_params);
    g_buffer_to_image_failed = false;
    Release(g_depth_upload.vs);
    Release(g_depth_upload.ps);
    Release(g_depth_upload.write);
    Release(g_depth_upload.none);
    g_depth_upload.failed = false;
    for (auto& [key, kept] : g_stand_ins)
        if (kept) LetGo(&kept->image, &kept->view);
    g_stand_ins.clear();
    g_fused = -1;
    std::lock_guard<std::mutex> whole(g_whole_shaders_lock);
    for (auto& [code, made] : g_whole_shaders) Release(made.shader);
    g_whole_shaders.clear();
}

/* gfx's device on a D3D11Gpu. The command lists of the ring are the CPU's until they are submitted; each slot's
   Fence says when the GPU is past it. (Of one device at a time: what the functions above share is the process's.) */
class D3D11Device final : public gfx::Device {
public:
    explicit D3D11Device(D3D11Gpu& gpu) {
        g_gpu = &gpu;
        caps_.dual_source = true;
        caps_.logic_op = gpu.logic_op;                  // (11.1's, through the target's UINT view)
        caps_.bc = true;
        // (SV_ClipDistance: the native meshes' guard band - gs_mesh.vert's GUARD_CLIP; only with Direct3D 11.1's
        // constant buffer offsets, which their header's dynamic offset is bound by - BindDynamic)
        caps_.clip_distance = PushRing();
        caps_.anisotropy = 16.0f;
        caps_.store_none = true;                        // (nothing stored or not here: harmless)
        caps_.copies_host_memory = caps_.clears_whole_images = true;
        caps_.local_memory = std::uint64_t(4) << 30;
        // (a GPU on the processor has little of its own and draws from the PC's)
        DXGI_ADAPTER_DESC1 card{};
        if (gpu.adapter && SUCCEEDED(gpu.adapter->GetDesc1(&card)))
            caps_.card_memory = card.DedicatedVideoMemory >= (SIZE_T(1) << 30)
                                    ? card.DedicatedVideoMemory
                                    : std::max(card.DedicatedVideoMemory, card.SharedSystemMemory);
        timestamps_.queries.assign(2 * kSlots, nullptr);                    // (made as first written)
        timestamps_.of.resize(2 * kSlots);
        profiling_ = std::getenv("PS2HOST_GPU_PROFILE") != nullptr;
        if (profiling_) {
            profile_.queries.assign(kMarks * kSlots, nullptr);
            profile_.of.resize(kMarks * kSlots);
        }
    }
    ~D3D11Device() override {
        WaitIdle();
        std::lock_guard<std::mutex> hold(g_gpu->context_lock);
        for (Slot& s : slots_) {
            for (Readback& r : s.fence.readbacks) Release(r.staging);
            Release(s.fence.done);
        }
        for (QueryPool* p : {&timestamps_, &profile_})
            for (ID3D11Query*& q : p->queries) Release(q);
        ForgetDevice();
    }

    gfx::Made MakeImage(const gfx::ImageDesc& desc, gfx::Image* made) override {
        *made = nullptr;
        auto* img = new Image;
        img->format = desc.format;
        img->width = desc.width;
        img->height = desc.height;
        img->levels = desc.levels;
        img->use = desc.use;
        img->depth = desc.format == gfx::Format::kDepth32Stencil8;
        D3D11_TEXTURE2D_DESC d{};
        d.Width = std::max(1u, img->width);
        d.Height = std::max(1u, img->height);
        d.MipLevels = img->levels;
        d.ArraySize = 1;
        d.Format = TextureFormat(desc.format);
        d.SampleDesc.Count = 1;
        d.Usage = D3D11_USAGE_DEFAULT;
        if (desc.use & gfx::kUseSampled) d.BindFlags |= D3D11_BIND_SHADER_RESOURCE;
        if (desc.use & gfx::kUseStorage) d.BindFlags |= D3D11_BIND_UNORDERED_ACCESS;
        if (desc.use & gfx::kUseColour) d.BindFlags |= D3D11_BIND_RENDER_TARGET;
        if (desc.use & gfx::kUseDepth) d.BindFlags |= D3D11_BIND_DEPTH_STENCIL;
        // (A clear of a colour image goes through a render target view.)
        if (!img->depth && !Block(desc.format) && (desc.use & gfx::kUseCopyTo) &&
            !(d.BindFlags & D3D11_BIND_UNORDERED_ACCESS))
            d.BindFlags |= D3D11_BIND_RENDER_TARGET;
        const HRESULT hr = d.Format == DXGI_FORMAT_UNKNOWN ? E_INVALIDARG
                                                           : g_gpu->device->CreateTexture2D(&d, nullptr, &img->texture);
        if (FAILED(hr)) {
            delete img;
            return hr == E_OUTOFMEMORY ? gfx::Made::kNoMemory : gfx::Made::kNo;
        }
        *made = reinterpret_cast<gfx::Image>(img);
        return gfx::Made::kYes;
    }

    gfx::View MakeView(gfx::Image image, gfx::Format format, std::uint32_t aspects, std::uint32_t levels) override {
        if (!image) return nullptr;
        auto* v = new View;
        v->image = Of(image);
        v->format = format;
        v->aspect = aspects;
        v->levels = levels;
        return reinterpret_cast<gfx::View>(v);
    }

    gfx::Buffer MakeBuffer(std::uint64_t bytes, std::uint32_t use, gfx::Memory memory, void** mapped) override {
        if (mapped) *mapped = nullptr;
        auto* b = new Buffer;
        b->size = bytes;
        b->use = use;
        b->in_host = memory == gfx::Memory::kHost;
        // A buffer of the GPU's is its resource; a host one gets a twin only
        // when the GPU reads it (MakeGpuBuffer, on first use).
        if (b->in_host) {
            b->memory.assign(std::size_t(bytes), 0);
            if (mapped) *mapped = b->memory.data();
        } else if (!MakeGpuBuffer(b)) {
            delete b;
            return nullptr;
        }
        return reinterpret_cast<gfx::Buffer>(b);
    }

    /* The host's writes there, for the GPU now: copied to the buffer's twin (UploadMesh's, a native mesh's bytes),
       which is copied so only from then on. */
    void HostWrote(gfx::Buffer buffer, std::uint64_t offset, std::uint64_t bytes) override {
        Buffer* b = Of(buffer);
        if (!b->host()) return;
        if (!(b->use & ~(gfx::kUseCopyFrom | gfx::kUseCopyTo))) return;     // (only copied from: read from host memory as it is copied)
        std::lock_guard<std::mutex> hold(g_gpu->context_lock);              // (a display's thread may be presenting)
        b->flushed = true;
        Upload(b, offset, bytes);
    }
    // (Direct3D 11 has its images' memory to itself.)
    std::size_t LetGoSpareMemory() override { return 0; }
    std::size_t MemoryBlocks() const override { return 0; }

    gfx::Sampler MakeSampler(const gfx::SamplerDesc& desc) override {
        const D3D11_FILTER_TYPE within = desc.linear ? D3D11_FILTER_TYPE_LINEAR : D3D11_FILTER_TYPE_POINT;
        D3D11_SAMPLER_DESC d{};
        d.MaxAnisotropy = 1;
        if (desc.anisotropy > 1.0f) {
            d.Filter = D3D11_FILTER_ANISOTROPIC;
            d.MaxAnisotropy = UINT(std::min(desc.anisotropy, caps_.anisotropy));
        } else {
            d.Filter = D3D11_ENCODE_BASIC_FILTER(within, within,
                                                 desc.linear_levels ? D3D11_FILTER_TYPE_LINEAR : D3D11_FILTER_TYPE_POINT,
                                                 D3D11_FILTER_REDUCTION_TYPE_STANDARD);
        }
        d.AddressU = desc.clamp_x ? D3D11_TEXTURE_ADDRESS_CLAMP : D3D11_TEXTURE_ADDRESS_WRAP;
        d.AddressV = desc.clamp_y ? D3D11_TEXTURE_ADDRESS_CLAMP : D3D11_TEXTURE_ADDRESS_WRAP;
        d.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        d.ComparisonFunc = D3D11_COMPARISON_NEVER;
        d.MaxLOD = desc.last_level;
        auto* s = new Sampler;
        if (FAILED(g_gpu->device->CreateSamplerState(&d, &s->state))) {
            delete s;
            return nullptr;
        }
        return reinterpret_cast<gfx::Sampler>(s);
    }

    gfx::Shader MakeShader(const std::uint32_t* words, std::size_t bytes) override {
        auto* m = new ShaderModule;
        const std::uint64_t hash = Fnv(words, bytes);
        for (const KnownShader& k : kShaders)
            if (k.spirv_bytes == bytes && Fnv(k.spirv, k.spirv_bytes) == hash) {
                m->dxbc = k.dxbc;
                m->dxbc_bytes = k.dxbc_bytes;
                if (k.fused && Fused()) m->dxbc = k.fused, m->dxbc_bytes = k.fused_bytes;
                if (k.dxbc == dxbc_d3d_gs_frag || k.dxbc == dxbc_d3d_gs_frag_single) {
                    m->uint_dxbc = dxbc_d3d_gs_frag_uint;
                    m->uint_dxbc_bytes = sizeof dxbc_d3d_gs_frag_uint;
                    m->uint_hlsl = hlsl_d3d_gs_frag_uint;
                    m->hlsl = k.dxbc == dxbc_d3d_gs_frag ? hlsl_d3d_gs_frag : hlsl_d3d_gs_frag_single;
                }
                if (k.dxbc == dxbc_d3d_gs_frag_blend) m->hlsl = hlsl_d3d_gs_frag_blend;
                if (k.dxbc == dxbc_d3d_gs_frag_lit || k.dxbc == dxbc_d3d_gs_frag_single_lit) {
                    m->uint_dxbc = dxbc_d3d_gs_frag_uint_lit;
                    m->uint_dxbc_bytes = sizeof dxbc_d3d_gs_frag_uint_lit;
                    m->uint_hlsl = hlsl_d3d_gs_frag_uint_lit;
                    m->hlsl = k.dxbc == dxbc_d3d_gs_frag_lit ? hlsl_d3d_gs_frag_lit : hlsl_d3d_gs_frag_single_lit;
                }
                if (k.dxbc == dxbc_d3d_gs_frag_blend_lit) m->hlsl = hlsl_d3d_gs_frag_blend_lit;
                break;
            }
        return reinterpret_cast<gfx::Shader>(m);
    }

    // (The shaders' registers say what goes where: layouts hold nothing.)
    gfx::SetLayout MakeSetLayout(const gfx::SetLayoutEntry*, std::uint32_t) override {
        static int tag;
        return reinterpret_cast<gfx::SetLayout>(&tag);
    }
    gfx::PipelineLayout MakePipelineLayout(const gfx::SetLayout*, std::uint32_t, const gfx::PushRange*,
                                           std::uint32_t) override {
        static int tag;
        return reinterpret_cast<gfx::PipelineLayout>(&tag);
    }

    gfx::SetPool MakeSetPool(std::uint32_t, const gfx::SetPoolSize*, std::uint32_t, bool) override {
        return reinterpret_cast<gfx::SetPool>(new DescriptorPool);
    }
    void ResetSetPool(gfx::SetPool pool) override {
        auto* p = reinterpret_cast<DescriptorPool*>(pool);
        std::lock_guard<std::mutex> hold(g_objects_lock);
        for (DescriptorSet* s : p->sets) delete s;
        p->sets.clear();
    }
    gfx::Set MakeSet(gfx::SetPool pool, gfx::SetLayout) override {
        auto* p = reinterpret_cast<DescriptorPool*>(pool);
        if (!p) return nullptr;
        auto* s = new DescriptorSet;
        std::lock_guard<std::mutex> hold(g_objects_lock);
        p->sets.insert(s);
        return reinterpret_cast<gfx::Set>(s);
    }
    void FreeSet(gfx::SetPool pool, gfx::Set set) override {
        auto* s = reinterpret_cast<DescriptorSet*>(set);
        if (!s) return;
        std::lock_guard<std::mutex> hold(g_objects_lock);
        reinterpret_cast<DescriptorPool*>(pool)->sets.erase(s);
        delete s;
    }
    void WriteSet(gfx::Set to, const gfx::SetWrite* writes, std::uint32_t count) override {
        g_descriptor_version.fetch_add(1, std::memory_order_relaxed);
        auto* set = reinterpret_cast<DescriptorSet*>(to);
        for (std::uint32_t i = 0; i < count; ++i) {
            const gfx::SetWrite& w = writes[i];
            Descriptor& d = set->bindings[w.slot];
            d.type = w.kind;
            if (w.kind == gfx::Binding::kSampledImage || w.kind == gfx::Binding::kStorageImage) {
                d.view = Of(w.view);
                d.sampler = reinterpret_cast<Sampler*>(w.sampler);
            } else {
                d.buffer = Of(w.buffer);
                d.offset = w.offset;
                d.range = w.bytes;
            }
        }
    }

    gfx::Pipeline MakeGraphicsPipeline(const gfx::GraphicsDesc& desc, gfx::PipelineCache) override {
        auto* p = new Pipeline;
        if (!MakeGraphics(desc, p)) {
            DestroyPipelineObjects(p);
            delete p;
            return nullptr;
        }
        return reinterpret_cast<gfx::Pipeline>(p);
    }
    gfx::Pipeline MakeComputePipeline(gfx::Shader shader, gfx::PipelineLayout, gfx::PipelineCache, const std::uint32_t*,
                                      std::uint32_t) override {
        const auto* m = reinterpret_cast<const ShaderModule*>(shader);
        if (!m || !m->dxbc) {
            Unsupported("a compute pipeline whose shader has no HLSL");
            return nullptr;
        }
        auto* p = new Pipeline;
        p->compute = true;
        if (FAILED(g_gpu->device->CreateComputeShader(m->dxbc, m->dxbc_bytes, nullptr, &p->cs))) {
            delete p;
            return nullptr;
        }
        p->cs_slots = Reflect(m->dxbc, m->dxbc_bytes);
        return reinterpret_cast<gfx::Pipeline>(p);
    }
    // (None: the driver keeps its own; gs.frag's variants in files, Specialised.)
    gfx::PipelineCache MakePipelineCache(const void*, std::size_t) override {
        static int tag;
        return reinterpret_cast<gfx::PipelineCache>(&tag);
    }
    std::vector<char> PipelineCacheData(gfx::PipelineCache) override { return {}; }

    void Destroy(gfx::Image image) override {
        auto* img = reinterpret_cast<Image*>(image);
        if (!img) return;
        {
            std::lock_guard<std::mutex> hold(g_whole_lock);
            auto whole = g_whole_views.find(img);
            if (whole != g_whole_views.end()) {
                DestroyViewObjects(whole->second.get());
                g_whole_views.erase(whole);
            }
        }
        Release(img->texture);
        delete img;
    }
    void Destroy(gfx::View view) override {
        View* v = Of(view);
        if (!v) return;
        DestroyViewObjects(v);
        delete v;
    }
    void Destroy(gfx::Buffer buffer) override {
        Buffer* b = Of(buffer);
        if (!b) return;
        for (auto& [k, v] : b->srvs) Release(v);
        for (auto& [k, v] : b->uavs) Release(v);
        Release(b->gpu);
        delete b;
    }
    void Destroy(gfx::Sampler sampler) override {
        auto* s = reinterpret_cast<Sampler*>(sampler);
        if (!s) return;
        Release(s->state);
        delete s;
    }
    void Destroy(gfx::Shader shader) override { delete reinterpret_cast<ShaderModule*>(shader); }
    void Destroy(gfx::SetLayout) override {}
    void Destroy(gfx::SetPool pool) override {
        auto* p = reinterpret_cast<DescriptorPool*>(pool);
        if (!p) return;
        std::lock_guard<std::mutex> hold(g_objects_lock);
        for (DescriptorSet* s : p->sets) delete s;
        delete p;
    }
    void Destroy(gfx::PipelineLayout) override {}
    void Destroy(gfx::Pipeline pipeline) override {
        auto* p = reinterpret_cast<Pipeline*>(pipeline);
        if (!p) return;
        DestroyPipelineObjects(p);
        delete p;
    }
    void Destroy(gfx::PipelineCache) override {}

    std::uint64_t NativeImage(gfx::Image image) const override { return reinterpret_cast<std::uint64_t>(image); }
    int NativeState(gfx::State state) const override { return int(state); }     // (the display needs none)

    bool Flush() override {
        if (!open_) return true;
        if (end_pass) end_pass(open_);
        Mark(open_, kProfOther);
        open_ = nullptr;
        Slot& s = slots_[current_];
        if (Lost()) {                       // (the device taken as lost: what waited on this work runs now)
            RunDone(after_submit_);
            return false;
        }
        Stamp(s.list, &timestamps_, 2 * std::uint32_t(current_) + 1);
        s.stamped = true;
        Run(s);
        ++g_submits;
        s.in_flight = true;
        s.done.swap(after_submit_);
        current_ = (current_ + 1) % kSlots;
        return Retire(current_, "a full ring");
    }
    bool Submit(const char* why) override {
        bool ok = Flush();
        // Oldest first: current_ is free, the one after it was handed over first.
        for (int i = 1; i <= kSlots; ++i) ok = Retire((current_ + i) % kSlots, why) && ok;
        RunDone(after_submit_);             // (waited on nothing recorded)
        return ok;
    }
    /* What was handed over, done and read back; what waited on it runs as its slot is retired. */
    void WaitIdle() override {
        for (Slot& s : slots_)
            if (s.in_flight && !s.waited) {
                Wait(&s.fence);
                s.waited = true;
            }
    }

    gfx::Commands* BeginSecondary() override {
        Slot& s = slots_[current_];
        if (s.secondary_used == s.secondaries.size()) s.secondaries.push_back(std::make_unique<CommandBuffer>());
        CommandBuffer* c = s.secondaries[s.secondary_used++].get();
        c->Clear();
        return c;
    }

private:
    struct Slot {
        CommandBuffer list;
        std::vector<std::unique_ptr<CommandBuffer>> secondaries;
        std::size_t secondary_used = 0;
        Fence fence;
        bool in_flight = false, waited = false, stamped = false;
        std::vector<int> marks;
        std::vector<std::uint32_t> tags;
        std::vector<std::function<void()>> done;
    };
    static constexpr std::uint32_t kMarks = 8192;
    Slot slots_[kSlots];
    CommandBuffer* open_ = nullptr;
    // Two timestamps a slot (as its list starts and as it ends); PS2HOST_GPU_PROFILE's marks.
    QueryPool timestamps_, profile_;

    static void RunDone(std::vector<std::function<void()>>& waiting) {
        std::vector<std::function<void()>> done;
        done.swap(waiting);
        for (auto& f : done) f();
    }

    gfx::Commands* Open() override {
        if (open_) return open_;
        Slot& s = slots_[current_];
        s.list.Clear();
        s.secondary_used = 0;
        s.marks.clear();
        s.tags.clear();
        open_ = &s.list;
        ++recordings_;
        Stamp(s.list, &timestamps_, 2 * std::uint32_t(current_));
        Mark(open_, kProfOther);
        return open_;
    }

    void WriteMark(gfx::Commands* c, int kind, std::uint32_t tag) override {
        Slot& s = slots_[current_];
        if (s.marks.size() >= kMarks) return;
        Stamp(*static_cast<CommandBuffer*>(c), &profile_,
              std::uint32_t(current_) * kMarks + std::uint32_t(s.marks.size()));
        s.marks.push_back(kind);
        s.tags.push_back(tag);
    }

    /* The slot's steps on the immediate context, and its end signalled. */
    static void Run(Slot& s) {
        std::lock_guard<std::mutex> hold(g_gpu->context_lock);
        {
            CommandBuffer& cb = s.list;
            Fence* f = &s.fence;
            std::vector<Readback>& readbacks = f->readbacks;
            readbacks.clear();
            // The pixel shaders' samplers as a command list finds
            // them: none of another's (a window's display shares this
            // context and had left its own in slot 0).
            ID3D11SamplerState* no_samplers[D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT] = {};
            g_gpu->context->PSSetSamplers(0, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT, no_samplers);
            for (const auto& [b, range] : cb.uploads) Upload(b, range.first, range.second - range.first);
            Exec x;
            x.readbacks = &readbacks;
            for (Step& step : cb.steps) step(x);
            if (x.disjoint) g_gpu->context->End(x.disjoint->query);
            // (What the last pass drew into goes back to being read.)
            g_gpu->context->OMSetRenderTargets(0, nullptr, nullptr);
            if (KernelFence()) {
                f->value = ++g_fence_value;
                g_context4->Signal(g_fence, f->value);
            } else {
                if (!f->done) {
                    D3D11_QUERY_DESC qd{D3D11_QUERY_EVENT, 0};
                    g_gpu->device->CreateQuery(&qd, &f->done);
                }
                if (f->done) g_gpu->context->End(f->done);
            }
        }
        s.waited = false;
        g_gpu->context->Flush();
        NoteRemoved(g_gpu->device);
        static const bool debug = std::getenv("PS2HOST_D3D11_DEBUG") != nullptr;
        if (debug) SayDebugMessages();
    }

    /* Waits for a slot's work, if handed over, and runs what waited on it; the time it waited goes to `why`. */
    bool Retire(int slot, const char* why) {
        Slot& s = slots_[slot];
        if (!s.in_flight) return true;
        const auto start = std::chrono::steady_clock::now();
        if (!s.waited) Wait(&s.fence);
        const auto end = std::chrono::steady_clock::now();
        const double waited = std::chrono::duration<double>(end - start).count();
        g_wait_seconds += waited;
        if (g_wait_observer && waited > 0.0001)
            g_wait_observer(why, std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count()),
                            std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count()));
        CountWait(why, waited);
        s.in_flight = false;
        std::uint64_t ns[2] = {};
        if (s.stamped && Stamps(timestamps_, 2 * std::uint32_t(slot), 2, ns) && ns[1] > ns[0]) g_gpu_ns += ns[1] - ns[0];
        s.stamped = false;
        if (s.marks.size() > 1) {
            std::vector<std::uint64_t> at(s.marks.size());
            if (Stamps(profile_, std::uint32_t(slot) * kMarks, std::uint32_t(at.size()), at.data()))
                for (std::size_t i = 1; i < at.size(); ++i)
                    if (at[i] > at[i - 1]) {
                        g_profile_ns[s.marks[i]] += at[i] - at[i - 1];
                        if (s.marks[i] == kProfDraw) {
                            std::lock_guard<std::mutex> hold(g_draw_ns_lock);
                            g_draw_ns[s.tags[i]] += at[i] - at[i - 1];
                        }
                    }
        }
        s.marks.clear();
        s.tags.clear();
        RunDone(s.done);
        return !Lost();
    }
};

}  // namespace

std::unique_ptr<gfx::Device> MakeDevice(D3D11Gpu& gpu, std::string*) { return std::make_unique<D3D11Device>(gpu); }

ID3D11ShaderResourceView* ImageSrv(std::uint64_t image, std::uint32_t* width, std::uint32_t* height) {
    auto* img = reinterpret_cast<Image*>(image);
    if (!img || !img->texture) return nullptr;
    if (width) *width = img->width;
    if (height) *height = img->height;
    return SrvOf(WholeView(img));
}

}  // namespace d3d11
}  // namespace ps2gpu

#endif  // _WIN32
