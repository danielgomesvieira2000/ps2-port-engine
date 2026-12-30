/*
 * GsRenderer's class (gs_renderer.h), for the files it is written in:
 *   gs_renderer.cpp  its pictures, passes and textures, the own renderer beside it (scene_renderer.h), the effects
 *   gs_draws.cpp     its own way of drawing: the GS's triangles and the native meshes, by the GS's rules (gs.vert, gs.frag)
 *   gs_memory.cpp    the GS's local memory on the GPU: pictures, depth, textures and palettes into it and out of it
 * The last two are not in a build whose port draws all by the own renderer (PS2HOST_NATIVE_ONLY, docs/NATIVE_ONLY.md).
 */

#ifndef PS2GPU_GS_RENDERER_CLASS_H
#define PS2GPU_GS_RENDERER_CLASS_H

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "gfx.h"
#include "scene_renderer.h"
#include "scene_shadows.h"
#include "scene_motion.h"
#include "gpu_shared.h"
#include "effects.h"
#include "whole_file.h"
#include "ps2gpu/render_census.h"
#include "flat_edges.h"

namespace ps2gpu {
namespace gs {


struct PackedVertex {
    float x, y;
    std::uint8_t r, g, b, a;
    float s, t, q;
    std::uint32_t z;
    std::uint8_t fog, pad[3];
};
// A sprite's S, T at its first and last pixels (gs.vert's `range`), in a
// stream of its own: only a sprite or a flat quad on a target drawn larger
// reads it (gs.frag's snap), so every other batch binds one value for all
// its vertices (stride 0) - the vertex half the size it was with it inside,
// half the bytes written, copied to the GPU and fetched there.
struct VertexRange {
    float range[4];
};
constexpr VertexRange kNoRange{{-1e9f, -1e9f, 1e9f, 1e9f}};
// The vertex ring hands out 256-byte aligned runs, a batch's first vertex
// found by its offset: whole vertices to 256 bytes.
static_assert(256 % sizeof(PackedVertex) == 0, "a vertex must divide the ring's alignment");

/* A batch's vertices so far: room handed out a primitive at a time (Grow)
   and its fields written in place - no vertex built and then copied, nor
   its padding cleared (the vertex shader reads none of it). A splitscreen
   race appends ~400,000 a picture: push_back's temporary and copy were a
   twelfth of the GS thread. */
class PendingVertices {
public:
    std::size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    void clear() { size_ = 0; }
    PackedVertex* data() { return data_.get(); }
    PackedVertex& operator[](std::size_t i) { return data_[i]; }
    PackedVertex* Grow(std::size_t n) {
        if (size_ + n > capacity_) {
            const std::size_t capacity = std::max<std::size_t>(capacity_ * 2, std::max<std::size_t>(size_ + n, 4096));
            std::unique_ptr<PackedVertex[]> data(new PackedVertex[capacity]);
            if (size_) std::memcpy(data.get(), data_.get(), size_ * sizeof(PackedVertex));
            data_ = std::move(data);
            capacity_ = capacity;
        }
        PackedVertex* at = data_.get() + size_;
        size_ += n;
        return at;
    }

private:
    std::unique_ptr<PackedVertex[]> data_;
    std::size_t size_ = 0, capacity_ = 0;
};

/* A batch's ranges so far, in step with its vertices - kept only for a
   batch that can read them (VulkanGsRenderer::RangesWanted). */
class PendingRanges {
public:
    std::size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    void clear() { size_ = 0; }
    VertexRange* data() { return data_.get(); }
    VertexRange& operator[](std::size_t i) { return data_[i]; }
    VertexRange* Grow(std::size_t n) {
        if (size_ + n > capacity_) {
            const std::size_t capacity = std::max<std::size_t>(capacity_ * 2, std::max<std::size_t>(size_ + n, 4096));
            std::unique_ptr<VertexRange[]> data(new VertexRange[capacity]);
            if (size_) std::memcpy(data.get(), data_.get(), size_ * sizeof(VertexRange));
            data_ = std::move(data);
            capacity_ = capacity;
        }
        VertexRange* at = data_.get() + size_;
        size_ += n;
        return at;
    }

private:
    std::unique_ptr<VertexRange[]> data_;
    std::size_t size_ = 0, capacity_ = 0;
};

/* How many pixels an image has to a GS pixel, each way: `scale`; or `x` and `y`, a target in a size of its own
   (SetTargetPixels), `scale` then only what goes by "drawn larger than the GS's" (2 or more). */
struct Fine {
    std::uint32_t scale = 1;
    float x = 0, y = 0;
    Fine(std::uint32_t s = 1) : scale(s) {}
};

struct Image {
    gfx::Image image = nullptr;
    gfx::View view = nullptr;
    gfx::View words = nullptr;              /* an RGBA8 image's texels as 32-bit words (gs.frag's gather) */
    std::uint32_t width = 0, height = 0;    // in GS pixels
    std::uint32_t scale = 1;                // the image's pixels to a GS pixel, each way (targets, depth)
    std::uint32_t levels = 1;               // mipmap levels (a texture pack's replacements)
    float own_x = 0, own_y = 0;             // (Fine's x and y)
    Fine fine() const { Fine f(scale); f.x = own_x, f.y = own_y; return f; }
    /* A place in GS pixels in the image's own. */
    std::int32_t Across(std::int32_t x) const { return own_x > 0 ? std::int32_t(std::lround(float(x) * own_x)) : x * std::int32_t(scale); }
    std::int32_t Down(std::int32_t y) const { return own_y > 0 ? std::int32_t(std::lround(float(y) * own_y)) : y * std::int32_t(scale); }
    gfx::Rect Pixels(std::int32_t x0, std::int32_t y0, std::int32_t x1, std::int32_t y1) const {     // (ends exclusive)
        const std::int32_t l = Across(x0), t = Down(y0);
        return {{l, t}, {std::uint32_t(std::max(0, Across(x1) - l)), std::uint32_t(std::max(0, Down(y1) - t))}};
    }
    std::uint32_t pw() const { return own_x > 0 ? std::max(1u, std::uint32_t(std::ceil(float(width) * own_x - 0.01f))) : width * scale; }
    std::uint32_t ph() const { return own_y > 0 ? std::max(1u, std::uint32_t(std::ceil(float(height) * own_y - 0.01f))) : height * scale; }
    gfx::State state = gfx::State::kUndefined;
    std::uint32_t use = 0;                  /* gfx::Use, as made (MakeImage) */
    std::uint32_t aspects = gfx::kColour;
    gfx::Set sampled = nullptr;   /* a target read by the DATE setup pass */
    gfx::Set storage = nullptr;   /* a target as the swizzle's storage image */
    gfx::View depth_view = nullptr;    /* a depth buffer's depth alone, to sample */
    gfx::View stencil_view = nullptr;  /* ...and its stencil alone (bit 2: a car's paint) */
    gfx::Set depth_sampled = nullptr;     /* ...for the swizzle */
    /* ANTI-ALIASING's MSAA (SetGpuMsaa): a target's (or depth buffer's) multisampled copy, which its passes
       draw into and resolve from - `msaa_stale` when this image was written otherwise since (it is filled
       again, ExpandTwins, before the next such pass). */
    struct Image* msaa = nullptr;
    bool msaa_stale = true;
    bool msaa_failed = false;                   // (no memory for one: not asked again)
};

inline std::uint64_t g_msaa_expands = 0;               // (MSAA: twins filled again from their images)

// (MSAA: the renderer's own state changes of an image with a twin - not a write that makes the twin stale)
inline bool g_msaa_quiet = false;

// Depth with stencil: the stencil carries the destination alpha test.
constexpr gfx::Format kDepthFormat = gfx::Format::kDepth32Stencil8;

// The GS's Z as the depth images hold it, and back: gs_depth.glsl's mapping
// (Z / 2^33 below FF800000, each Z from there its own float 2^-24 apart -
// Z / 2^32 told the top's apart to 256 only), the same on the CPU.
constexpr std::uint32_t kDepthTop = 0xFF800000u;
constexpr double kDepthTopAt = 0.4990234375;    // kDepthTop / 2^33

/* A draw that only clears its whole target, first in its pass: made the pass's own clear (its load operation), which a GPU
   does without touching the pixels. PS2HOST_PASS_CLEARS=1 (docs/design/RENDERER.md 19). */
inline bool PassClears() {
    static const bool on = [] {
        const char* e = std::getenv("PS2HOST_PASS_CLEARS");
        return e && *e && *e != '0';
    }();
    return on;
}
inline std::uint64_t g_pass_clears = 0;

inline float DepthOfZ(std::uint32_t z) {
    return z < kDepthTop ? float(double(z) / 8589934592.0) : float(kDepthTopAt + double(z - kDepthTop) / 16777216.0);
}

// (Rounded to the nearest.)
inline std::uint32_t ZOfDepth(float depth) {
    const double d = depth;
    if (d < kDepthTopAt) {
        const double v = d * 8589934592.0 + 0.5;
        return v <= 0.0 ? 0u : std::uint32_t(v);
    }
    return kDepthTop + std::uint32_t(std::min((d - kDepthTopAt) * 16777216.0 + 0.5, 8388607.0));
}

struct Texture {
    Image image;
    gfx::Set sets[28] = {};      /* by sampler (samplers_, then replacement_samplers_) */
    /* A texture drawn as a texture pack's replacement (UseReplacement): its
       id, 0 for none. A replacement itself (replacements_): gs.frag's
       tex_format for it - bit 8, levels - 1 in bits 9-11 - when it was last
       drawn (frames, Kick's), its size in memory. */
    std::uint64_t replacement = 0;
    std::uint32_t replaced = 0;
    std::uint64_t last_used = 0;
    std::uint64_t bytes = 0;
    /* Every texel's alpha is 0x80 or more (UploadTexture): never so by default. */
    bool solid = false;
};

// What the frames' command buffers hold (RendererCounters, PS2HOST_GPU_LOG).
inline std::uint64_t g_barriers = 0, g_transitions = 0, g_dispatches = 0, g_draws = 0, g_passes = 0, g_feedback = 0;
inline std::uint64_t g_feedback_blend = 0;     // of them, for the shader's blending alone (its own pixel: no texture of itself)
// Why each pass ended (RendererCounters): a draw's destination alpha test,
// its copy of its own target, a source to make readable, another target,
// another depth buffer; anything else recorded (gfx::Device::end_pass).
enum PassEnd { kEndDate, kEndFeedback, kEndSource, kEndTarget, kEndDepth, kEndOther, kEndWhys };
inline std::uint64_t g_pass_ends[kEndWhys] = {};
// Deferred passes (PS2HOST_GPU_COUNT): the pixels their render areas took, of
// their images' whole; the depth-stencils neither stored nor loaded.
inline std::uint64_t g_area_used = 0, g_area_whole = 0, g_depth_unstored = 0, g_depth_unloaded = 0;
inline std::uint64_t g_area_cuts = 0;                  // passes cut to their attachments (Within): none, drawn rightly
inline std::uint64_t g_beside = 0;     // work recorded beside an open deferred pass (RecordBeside)
inline std::uint64_t g_renamed = 0;    // textures decoded into another image for it (TextureFromMemory)

inline std::atomic<bool> g_say_targets{false};         // GpuReport: the renderer lists its targets at the next Kick

/* PS2HOST_DRAW_LIST=FILE (a check): a line for each native room draw as it is drawn - "M" by this renderer, in its numbers,
   "S" by the own one, in its - and "P" as each picture ends (games/re_outbreak2/tools/own_renderer_check.py). */
inline std::FILE* DrawList() {
    static std::FILE* const file = [] {
        const char* e = std::getenv("PS2HOST_DRAW_LIST");
        return e && *e ? std::fopen(e, "w") : nullptr;
    }();
    return file;
}

/* An image ready for `to` (read by `readers`' shaders, where that is what it is for), what was written to it seen. */
inline void Transition(gfx::Commands* cmd, Image& t, gfx::State to, gfx::Stage readers = gfx::kFragmentStage) {
    // (written otherwise than through its twin: the twin stale)
    if (t.msaa && !g_msaa_quiet &&
        (to == gfx::State::kCopyTo || to == gfx::State::kStorage || to == gfx::State::kColourTarget ||
         to == gfx::State::kDepthTarget))
        t.msaa_stale = true;
    if (t.state == to) return;
    ++g_transitions;
    cmd->Move(t.image, t.aspects, t.levels, t.state, to, readers);
    t.state = to;
}

/* Everything written so far, visible to everything after. */
inline void MemoryBarrier(gfx::Commands* cmd) {
    ++g_barriers;
    cmd->Barrier(gfx::Scope::kAll, gfx::Scope::kAll);
}

constexpr std::uint32_t kDepthRows = 512;   // a depth buffer's rows (DrawTriangles; the bridge's)
constexpr std::uint64_t kLocalMemory = 4u << 20;
constexpr std::uint64_t kLinear = std::uint64_t(2048) * 1024 * 4;    // the largest image, a value a pixel (at scale 1)
// WarmPipelines' progress (PipelineWarmProgress): asked, and made by the workers.
inline std::atomic<std::size_t> g_warm_total{0}, g_warm_made{0};
inline std::string g_pipeline_cache_dir;    // SetPipelineCacheDir
inline std::string CacheFile(const char* name) { return g_pipeline_cache_dir + "/" + name; }
constexpr std::uint32_t kMsaaKey = 1u << 31;    // a multisampled pass's pipeline (MSAA: the renderer's samples)
inline bool Is16Bit(std::uint32_t psm) { return psm == 0x02 || psm == 0x0A || psm == 0x32 || psm == 0x3A; }
/* Whether two draws can be of one batch. */
bool SameBatch(const GsDrawState& x, const GsDrawState& y);     // (gs_renderer.cpp)
constexpr std::uint32_t kMaxScale = 8;      // 4 the resolution's, twice that supersampled

struct SwizzleParams;                       // (gs_memory.cpp)

// (Vulkan by name only: from when it was the one API.)
class VulkanGsRenderer final : public GsRenderer {
public:
    explicit VulkanGsRenderer(gfx::Device& gpu) : g_(gpu) {}
    ~VulkanGsRenderer() override;
    bool Init(std::string* error);
    void UploadTexture(std::uint64_t key, const std::uint32_t* pixels, std::uint32_t width,
                       std::uint32_t height) override;
    void UploadTextureLevels(std::uint64_t key, std::uint32_t width, std::uint32_t height, std::uint32_t levels,
                             const std::uint8_t* data, std::size_t bytes) override;
    bool UploadReplacement(std::uint64_t id, std::uint32_t format, std::uint32_t width, std::uint32_t height,
                           std::uint32_t levels, const std::uint8_t* data, std::size_t bytes) override;
    // (any thread: the threaded renderer asks it each draw without waiting
    // for its queue - replacements_ is the renderer thread's)
    bool HasReplacement(std::uint64_t id) const override {
        std::lock_guard<std::mutex> hold(resident_lock_);
        return resident_.count(id) != 0;
    }
    void UseReplacement(std::uint64_t key, std::uint64_t id) override { textures_[key].replacement = id; }
    void UseMaterial(std::uint64_t id, std::uint64_t material) override {
        if (material) materials_[id] = material;
        else materials_.erase(id);
    }
    void UseSurface(std::uint64_t key, std::uint64_t id, std::uint8_t kind) override { surfaces_[key] = {id, kind}; }
    bool BlockCompression() const override { return g_.caps().bc; }
#if !PS2HOST_NATIVE_ONLY
    void UploadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, const std::uint32_t* z) override;
    void UploadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, const std::uint32_t* pixels,
                      std::uint32_t width, std::uint32_t height) override;
#endif
    void ReleaseTexture(std::uint64_t key) override;
#if !PS2HOST_NATIVE_ONLY
    bool DrawsMeshes() const override { return mesh_vert_ && mesh_pool_; }
    bool MakesTextureLevels() const override { return decode_image_pipeline_ && mipgen_pipeline_; }
#endif
    /* A quarter of the largest device-local heap, 256 MB to 2 GB (an 8 GB card: 2 GB; an integrated GPU's
       shared heap: its quarter) - the rest for the targets at the internal resolution, MSAA's twins, the
       meshes, the effects. PS2HOST_TEXTURE_BUDGET_MB to test another. */
    std::uint64_t TextureBudget() const override {
        if (const char* mb = std::getenv("PS2HOST_TEXTURE_BUDGET_MB")) return std::uint64_t(std::atoll(mb)) << 20;
        const std::uint64_t largest = g_.caps().local_memory;
        return std::clamp<std::uint64_t>(largest / 4, std::uint64_t(256) << 20, std::uint64_t(2) << 30);
    }
#if !PS2HOST_NATIVE_ONLY
    bool DrawsEnhancedMeshes() const override {
        return DrawsMeshes() && mesh_enh_vert_ && mesh_chars_enh_vert_ && frag_lit_ && frag_blend_lit_;
    }
    bool MeshDrawable(const GsDrawState& state) const override;
    void UploadMesh(std::uint64_t key, const void* quads, std::size_t quad_count, const std::uint32_t* indices,
                    std::size_t index_count) override;
    void ReleaseMesh(std::uint64_t key) override;
    void DrawMesh(const GsDrawState& state, std::uint64_t key, const float* header) override {
        DrawMeshWith(state, key, MeshCall{kMeshRoom, header, kMeshHeaderFloats, nullptr, 0});
    }
    void DrawMeshWith(const GsDrawState& state, std::uint64_t key, const MeshCall& call) override;
#endif
    bool StartScene() override;
    void UploadSceneMesh(std::uint64_t key, const scene::Vertex* vertices, std::size_t count, const std::uint32_t* indices,
                         std::size_t index_count) override {
        if (scene_) scene_->UploadMesh(key, vertices, count, indices, index_count);
    }
    void ReleaseSceneMesh(std::uint64_t key) override;
    void UploadSceneFigure(std::uint64_t key, const scene::FigureVertex* vertices, std::size_t count, const std::uint32_t* indices,
                           std::size_t index_count) override {
        if (scene_) scene_->UploadMesh(key, vertices, count, indices, index_count);
    }
    void DrawScene(const GsDrawState& state, const scene::Draw& draw, const scene::Extra& extra) override;
    void DrawSceneFlat(const GsDrawState& state, const scene::Flat& flat, const GsVertex* vertices, std::size_t count) override;
    bool HasTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm) const override {
        return targets_.count(Key{fbp, fbw, psm}) != 0;
    }
#if !PS2HOST_NATIVE_ONLY
    void DrawTriangles(const GsDrawState& state, const GsVertex* vertices, std::size_t count) override;
    void DrawTriangleRun(const GsDrawState& state, const GsVertex* vertices, std::size_t per,
                         std::size_t prims) override;
    /* The batch's vertices (and ranges, where it keeps them) for `count`
       vertices, three a triangle, each with `range`. */
    void Append(const GsDrawState& state, const GsVertex* v, std::size_t count, const float* range);
#endif
    void Flush() override {
        FlushScene();
#if !PS2HOST_NATIVE_ONLY
        FlushDraws();
#endif
    }
    void Kick() override {
        Flush();
        if (std::FILE* list = DrawList()) std::fputs("P\n", list), std::fflush(list);
        const render_census::Timed timed(render_census::kRenderer, render_census::kSubmit);
        render_census::PictureEnds();
        stretched_ = nullptr;
        if (GpuMsaa() != msaa_asked_) ApplyMsaa();
        if (g_say_targets.exchange(false)) SayTargets();
        g_.Flush();
        ++frame_;
        if (scene_ && shadows_asked_ && frame_ > shadows_asked_ + 600) scene_->KeepCasters(false), shadows_asked_ = 0;
        EvictReplacements();
        SavePipelineCache();
    }
    void SayTargets() const;
#if !PS2HOST_NATIVE_ONLY
    void TargetRowsFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                              std::uint32_t height, std::uint32_t first_row, std::uint32_t rows, std::uint32_t first_col,
                              std::uint32_t end_col) override;
    void ReloadKeepsColour(bool keep) override { keep_colour_ = keep; }
    void DepthRowsFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                             std::uint32_t zpsm, std::uint32_t first_row, std::uint32_t rows) override;
#endif
    bool DisplayTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint64_t* image, int* layout,
                       std::uint32_t* width, std::uint32_t* height) override {
        auto found = targets_.find(Key{fbp, fbw, psm});
        if (found == targets_.end() || !found->second.image || found->second.state == gfx::State::kUndefined)
            return false;
        Kick();                         // the drawing, on the queue before the picture's copy
        const Image& t = found->second;
        *image = g_.NativeImage(t.image);
        *layout = g_.NativeState(t.state);
        *width = t.pw();
        *height = t.ph();
        return true;
    }
    bool ReadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::vector<std::uint32_t>* z) override;
    std::uint32_t Scale() const override { return scale_; }
    void SetScale(std::uint32_t scale) override;
    void SetScaleRule(std::uint32_t fbp_begin, std::uint32_t fbp_end, std::uint32_t max_fbw) override;
    void SetTargetPixels(std::uint32_t fbp, std::uint32_t gs_width, std::uint32_t gs_height, std::uint32_t width,
                         std::uint32_t height) override;
    void CopyTarget(const TargetCopy& copy) override;
    void BeginWorld(const World& world) override;
    void EndWorld() override;
    double MeasurePixel() override;
#if !PS2HOST_NATIVE_ONLY
    void MemoryWrite(std::uint32_t begin, std::uint32_t end, const std::uint8_t* bytes) override;
    void MemoryRead(std::uint32_t begin, std::uint32_t end, std::uint8_t* bytes) override;
    void MemoryPatch(const std::uint32_t* words, std::size_t count) override;
    bool TargetToMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t cols,
                        std::uint32_t rows, std::uint32_t first_row, std::uint32_t first_col) override;
    void TargetFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                          std::uint32_t height) override;
    bool DepthToMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                       std::uint32_t zpsm, std::uint32_t cols, std::uint32_t rows, std::uint32_t first_row,
                       std::uint32_t first_col) override;
    void DepthFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                         std::uint32_t zpsm) override;
    void TextureFromMemory(std::uint64_t key, const GsTextureDecode& decode) override;
    void ClutFromMemory(const GsClutLoad& load) override;
    void ClutRows(const std::uint32_t* clut, std::uint32_t rows) override;
    bool CanShuffle() const override { return shuffle_pipeline_ != nullptr; }
    void ChannelShuffle(const GsShuffle& shuffle) override;
#endif
    bool CanRunEffects() const override { return effects_.ready(); }
    void RunEffect(const GsEffect& effect) override;
    bool ReadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::vector<std::uint32_t>* pixels,
                    std::uint32_t* width, std::uint32_t* height) override;
    bool ReadTargetFull(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::vector<std::uint32_t>* pixels,
                        std::uint32_t* width, std::uint32_t* height) override;
    bool LookAtTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t gs_rows,
                      std::function<void(std::uint32_t, float)> seen) override;
    bool ReadTexture(std::uint64_t key, std::vector<std::uint32_t>* pixels, std::uint32_t* width,
                     std::uint32_t* height) override;
    bool ReadImage(Image& image, std::vector<std::uint32_t>* pixels);

private:
    using Key = std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>;
    Image* TargetFor(const GsDrawState& state);
    /* The depth buffer a draw uses: ZBP's, or the target's own when it tests
       nothing (dynamic rendering wants one attachment layout throughout). */
    Image* DepthFor(std::uint32_t key, std::uint32_t width, std::uint32_t height, std::uint32_t own = 0);
    Image* FeedbackFor(const Image& t);
    /* (`use`: gfx::Use) */
    bool MakeImage(Image& image, std::uint32_t width, std::uint32_t height, std::uint32_t use,
                   gfx::Format format = gfx::Format::kRgba8, Fine fine = {}, std::uint32_t levels = 1,
                   std::uint32_t samples = 1);
    /* An image, once more after what is spare is let go where the GPU's memory is short. */
    bool NewImage(const gfx::ImageDesc& desc, gfx::Image* image);
    void DestroyImage(Image& image);
    /* What can go when the GPU's memory is short: the pooled textures (their
       images, sets) and the memory left spare by them. */
    void FreeSpareImages();
    void Fill(Texture& texture, const std::uint32_t* pixels);
    gfx::Pipeline PipelineFor(std::uint32_t key);
    /* Without extended dynamic state (gfx::Caps::states_in_pipelines): a GS draw's
       pipeline with its depth and stencil states and the ranges' stride made
       in - Baked's bits beside the key - rather than set per batch. Known by
       BakedId; made by the worker as the dynamic ones are (the whole shader's
       with the same states standing in), the last runs' from the start
       (gpu_pipelines_baked.txt). */
    static constexpr std::uint32_t kDynamicStates = ~0u;
    static constexpr std::uint32_t kBakedDepthTest = 1, kBakedDepthWrite = 2, kBakedRanges = 64;
    static std::uint32_t Baked(int depth_test, int depth_write, int compare, int stencil_test, bool ranges) {
        return (depth_test ? kBakedDepthTest : 0) | (depth_write ? kBakedDepthWrite : 0) | std::uint32_t(compare) << 2 |
               std::uint32_t(stencil_test) << 4 | (ranges ? kBakedRanges : 0);
    }
    gfx::Pipeline BakedPipelineFor(std::uint32_t key, std::uint32_t baked);
    /* A pipeline's id for the worker and the lists: the key, and above it
       its baked states + 1 (0: the dynamic pipeline). */
    static std::uint64_t BakedId(std::uint32_t key, std::uint32_t baked) {
        return (std::uint64_t(baked) + 1) << 32 | key;
    }
    void KeepBaked(std::uint64_t id, gfx::Pipeline pipeline);
    std::unordered_map<std::uint64_t, gfx::Pipeline> baked_pipelines_;
    std::set<std::uint64_t> known_baked_;
    std::uint64_t last_baked_key_ = ~0ull;
    gfx::Pipeline last_baked_ = nullptr;
    /* The pipeline cache (SetPipelineCacheDir): every pipeline is made
       through it; the keys PipelineFor has made, kept to make again at the
       next start (WarmPipelines); written back now and then as they grow
       (SavePipelineCache: on a thread of its own, the frame not waiting). */
    gfx::PipelineCache cache_ = nullptr;
    std::set<std::uint32_t> known_keys_;
    bool cache_dirty_ = false;
    std::size_t scene_pipelines_kept_ = 0;  // (how many of the own renderer's it was last written with)
    std::chrono::steady_clock::time_point cache_saved_{};
    std::atomic<bool> cache_saving_{false};
    void OpenPipelineCache();
    void WarmPipelines();
    void SavePipelineCache();
    /* The destination alpha test's setup pass: stencil 1 where the target's
       alpha bit equals DATM. */
    bool MakeDatePipeline();
    void DateSetup(gfx::Commands* cmd, Image& target, Image& depth, std::uint32_t datm);
    /* A target's descriptor for sampling it. */
    gfx::Set SampledSet(Image& image);
    /* Copies of the target being drawn, when it is also the texture: one a
       size, kept (one image resized in turn - the race alternates targets of
       several sizes - waited for the GPU each time: 32 s of a race script). */
    std::map<std::pair<std::uint32_t, std::uint32_t>, Image> feedbacks_;
    /* A game has tagged its paint to be marked in the stencil (tag bit 3). */
    bool paint_mask_ = false;
    Image* feedback_ = nullptr;     /* the one the batch being recorded copies into */
    /* A batch that samples its own target reads one copy, made as it begins;
       the GS reads each primitive's texels as the ones before it left them.
       What the batch has drawn so far (GS pixels), so a primitive that reads
       there starts a batch of its own, with a new copy (Burnout 3's speed
       blur: layers each drawn over the last, as one batch read all from the
       picture before them - a fainter blur). */
    bool drawn_any_ = false;
    int drawn_x0_ = 0, drawn_y0_ = 0, drawn_x1_ = 0, drawn_y1_ = 0;     /* pixels, inclusive */
    /* How far into its texture each of the batch's sprites and flat quads reads (flat_edges.h). */
    FlatEdges edges_;
    FlatEdges::Drawn EdgesOf(const GsDrawState& state) const;
    /* ...and what it reads of its target (texels; for blending in the shader
       the pixels it draws), so the copy is of that alone - a whole target a
       copy was 60 a race frame, ten megabytes each at 3x. read_all_: what it
       reads is not a rectangle (REPEAT past the texture, REGION_REPEAT). */
    bool read_any_ = false, read_all_ = false;
    int read_x0_ = 0, read_y0_ = 0, read_x1_ = 0, read_y1_ = 0;
    void Reads(int x0, int y0, int x1, int y1) {
        if (!read_any_) {
            read_x0_ = x0;
            read_y0_ = y0;
            read_x1_ = x1;
            read_y1_ = y1;
            read_any_ = true;
            return;
        }
        read_x0_ = std::min(read_x0_, x0);
        read_y0_ = std::min(read_y0_, y0);
        read_x1_ = std::max(read_x1_, x1);
        read_y1_ = std::max(read_y1_, y1);
    }
    /* The rendering pass the last batch left open, so the next one into the
       same target and depth buffer goes on in it (thousands of batches a
       frame, each beginning and ending its own, cost the GPU most of its
       time); anything else recorded ends it (gfx::Device::end_pass). */
    std::uint32_t scale_ = 1;        // the internal resolution: targets' pixels to a GS pixel
    /* The scale an image of this width is drawn at (targets and depth
       buffers alike: one width, one scale, so the images a key names agree):
       the internal resolution, but a small one's - 320 wide or less: a
       game's scratch targets for its glow, blur and reflections, which it
       only reads blurred - at the PS2's own. Burnout 3's glow bounces
       through 64-320-wide views of one memory some fifty times a frame,
       each brought back from memory: at 4x those were a third of the GPU's
       time, and the upscaled glow ghosted (a second, offset outline around
       its words). 1024 wide or more (FBW 16 and up) too: wider than any
       picture the GS shows, a view of memory as texture pages - Burnout 3's
       1024x256 over its glow's memory, read as PSMT8H, brought back from
       memory 18 times a splitscreen frame and never drawn into: at 3x its
       reloads were a third of the swizzles. */
    std::uint32_t ScaleOf(std::uint32_t width, std::uint32_t fbp) const {
        if (fbp >= rule_begin_ && fbp < rule_end_ && width <= rule_max_fbw_ * 64) return scale_;
        return width <= 320 || width >= 1024 ? 1u : scale_;
    }
    std::uint32_t rule_begin_ = 0, rule_end_ = 0, rule_max_fbw_ = 0;       // SetScaleRule
    /* The targets in a size of their own (SetTargetPixels), two at most in use: a target's depth buffer is its own too,
       by the number (from 1) of its place here. */
    struct OwnSize { std::uint32_t fbp = 0, gs_width = 0, gs_height = 0, width = 0, height = 0; };
    std::vector<OwnSize> own_sizes_;
    /* The world's images (BeginWorld): a few sizes kept, the one in use in the target's place in targets_ (`whole` then holds
       the target's own). Their depth buffers are their own too: numbers past the targets' (kWorldOwn on). */
    struct WorldImage {
        Image image;                        // the world's; while it is drawn, the target's own
        World is;                           // ...as asked for
        std::uint64_t used = 0;
    };
    static constexpr std::uint32_t kWorldOwn = 8, kWorldImages = 3;
    WorldImage worlds_[kWorldImages];
    std::uint64_t world_count_ = 0;
    int world_ = -1;                        // the one being drawn into
    bool world_drawn_ = false;              // ...and something was
    const Image* stretched_ = nullptr;      // a target a world was put over since the last frame's end: its 2D needs no MSAA
    void DropWorld(std::uint32_t at, bool idle);
    void EmptyDepth(gfx::Commands* cmd, const World& of, const Image& target);
    std::uint32_t OwnOf(std::uint32_t fbp) const {
        if (world_ >= 0 && worlds_[world_].is.fbp == fbp) return kWorldOwn + std::uint32_t(world_);
        for (std::size_t i = 0; i < own_sizes_.size(); ++i)
            if (own_sizes_[i].width && own_sizes_[i].fbp == fbp) return std::uint32_t(i + 1);
        return 0;
    }
    Fine FineOf(std::uint32_t own) const {
        if (own >= kWorldOwn) {
            const World& w = worlds_[own - kWorldOwn].is;
            Fine f(2);
            f.x = float(w.width) / float(w.gs_width), f.y = float(w.height) / float(w.gs_height);
            return f;
        }
        const OwnSize& s = own_sizes_[own - 1];
        Fine f(2);
        f.x = float(s.width) / float(s.gs_width), f.y = float(s.height) / float(s.gs_height);
        return f;
    }
    /* Whether anything is drawn larger than the GS's. */
    bool Larger() const {
        for (const OwnSize& s : own_sizes_)
            if (s.width) return true;
        return scale_ > 1 || world_ >= 0;
    }
    void LetGo(Image& image);
    void DropImages();
    bool ClearsAll(const PackedVertex* v, std::size_t count, const Image& t, gfx::Rect* area, gfx::ClearValue* colour, gfx::ClearValue* z);
    bool open_cut_ = false;                 // (the open pass's area a clear's: pass_limit_, less than its images)
    Image* open_target_ = nullptr;
    Image* open_depth_ = nullptr;
    bool open_msaa_ = false;                // (the open pass draws into their twins)
    /* Whether the batch's scissor lets it draw past the open pass's area (pass_limit_), in `t`. */
    bool Reaches(const Image& t) const {
        const std::int32_t x0 = t.Across(std::max(0, state_.scissor_x0)), y0 = t.Down(std::max(0, state_.scissor_y0));
        const std::int32_t x1 = t.Across(std::min(std::int32_t(t.width), state_.scissor_x1 + 1));
        const std::int32_t y1 = t.Down(std::min(std::int32_t(t.height), state_.scissor_y1 + 1));
        return x0 < pass_limit_.offset.x || y0 < pass_limit_.offset.y ||
               x1 > pass_limit_.offset.x + std::int32_t(pass_limit_.extent.width) ||
               y1 > pass_limit_.offset.y + std::int32_t(pass_limit_.extent.height);
    }
    /* MSAA (SetGpuMsaa): the samples now (1 none); the pair's twins made (false: not this pair - too small,
       no sampled depth, no memory); a stale twin filled again from its image (its own pass, before the
       pass that draws into it); the samples changed - the twins and multisampled pipelines let go. */
    std::uint32_t msaa_samples_ = 1, msaa_asked_ = 1;
    bool Twins(Image& t, Image& depth);
    void ExpandTwins(gfx::Commands* cmd, Image& t, Image& depth);
    void ApplyMsaa(bool starting = false);
    gfx::Pipeline msaa_expand_[3] = {};        // colour and depth, colour alone, depth alone
    gfx::PipelineLayout msaa_expand_layout_ = nullptr;
    gfx::SetLayout msaa_set_layout_ = nullptr;
    gfx::SetPool msaa_pool_ = nullptr;
    gfx::Sampler msaa_sampler_ = nullptr;
    std::map<std::pair<gfx::View, gfx::View>, gfx::Set> msaa_sets_;
    bool MakeMsaaExpand();
    void OpenPass(gfx::Commands* cmd, Image* t, Image* depth, bool msaa, bool clears_colour, bool clears_depth,
                  bool* was_cleared, bool* depth_was_cleared);
    /* The own renderer (StartScene): its draws wait in it, all for the picture scene_state_ names, until anything else is
       drawn or asked (Flush, DrawTriangles) - it and pending_ never both hold something. */
    std::unique_ptr<SceneRenderer> scene_;
    std::unique_ptr<SceneShadows> scene_shadows_;
    std::unique_ptr<SceneMotion> scene_motion_;
    bool blur_waits_ = false;               // the figures are kept for the blur too
    std::uint64_t shadows_asked_ = 0;       // the picture they were asked for last (frame_)
    GsDrawState scene_state_;
    Image* scene_picture_ = nullptr;
    std::vector<gfx::Image> scene_sampled_;     // (a deferred pass's: what they sample)
    void FlushScene();
    void FlushDraws();                      // (gs_draws.cpp: pending_, or mesh_draw_)
    bool SceneInto(const GsDrawState& state, bool reads);
    void CopyUnder(gfx::Commands* cmd, Image& t, Image& copy, int x0, int y0, int x1, int y1);
    int under_[4] = {};                     // the pixels the one that reads the picture is drawn over (inclusive)
    bool SceneImage(const GsDrawState& state, bool lit, scene::Material* material, SceneRenderer::Images* given, bool* finer);
    FlatEdges flat_edges_;                  // (edges_, of the flat pieces waiting in it)
    GsDrawState flat_state_;
    /* The first of what waits in it, where it only covers all with one colour and one depth: OpenPass's (scene_clears_:
       while it opens the pass for that). */
    std::vector<PackedVertex> scene_clear_;
    bool scene_clears_ = false, scene_clear_depth_ = false, scene_clear_colour_ = false;
    Image* scene_source_ = nullptr;         // another picture what waits is sampled from, alone then
    bool flat_before_ = false;              // the last draw it was given is one
    std::unordered_map<std::uint64_t, Texture> levelled_;       // (UploadTextureLevels', by the texture's key)
    void LetGoLevels(std::uint64_t key);
    bool LevelledTexture(std::uint32_t format, std::uint32_t width, std::uint32_t height, std::uint32_t levels,
                         const std::uint8_t* data, std::size_t bytes, Texture* made, std::uint64_t* size_made);
    void EndPass(gfx::Commands* cmd, PassEnd why = kEndOther) {
        if (!open_target_) return;
        ++g_pass_ends[why];
        if (pass_cmd_) {
            BeginDeferredPass(cmd);
        } else {
            cmd->EndPass();
        }
        g_.Mark(cmd, kProfPassEnd);
        open_target_ = open_depth_ = nullptr;
        open_msaa_ = false;
    }
    /* A pass begun, within its attachments (Within). */
    void BeginPass(gfx::Commands* cmd, gfx::Pass pass);
    /* No pass draws outside an attachment of its own - a pass larger than one writes past its memory, into
       the images beside it in their block (ImageMemory), or loses the device (the DATE setup's, over a target
       taller than its depth buffer: a room's textures noise after an item picked up, then VK_ERROR_DEVICE_LOST).
       Kept here, for every pass whatever asks for it: each attachment's size by its view (MakeImage,
       DestroyImage); a pass's area cut to the smallest of its own (Within, BeginPass); a draw's scissor
       cut to the pass's area (SetScissor). A cut is told (the first few): what asked was wrong. */
    std::unordered_map<gfx::View, gfx::Extent> attachment_extents_;
    gfx::Rect pass_limit_{};                 // the open pass's area (an empty one: nothing of it drawn)
    gfx::Extent AttachmentsExtent(const gfx::Pass& pass) const;
    gfx::Rect Within(const gfx::Pass& pass) const;
    void SetScissor(gfx::Commands* cmd, gfx::Rect rect) {
        rect = Clip(rect, pass_limit_);
        cmd->SetScissor(rect);
    }
    static gfx::Rect Clip(const gfx::Rect& rect, const gfx::Rect& limit) {
        const std::int64_t x0 = std::max<std::int64_t>(rect.offset.x, limit.offset.x);
        const std::int64_t y0 = std::max<std::int64_t>(rect.offset.y, limit.offset.y);
        const std::int64_t x1 = std::min<std::int64_t>(std::int64_t(rect.offset.x) + rect.extent.width,
                                                       std::int64_t(limit.offset.x) + limit.extent.width);
        const std::int64_t y1 = std::min<std::int64_t>(std::int64_t(rect.offset.y) + rect.extent.height,
                                                       std::int64_t(limit.offset.y) + limit.extent.height);
        if (x1 <= x0 || y1 <= y0) return gfx::Rect{{limit.offset.x, limit.offset.y}, {0, 0}};
        return gfx::Rect{{std::int32_t(x0), std::int32_t(y0)}, {std::uint32_t(x1 - x0), std::uint32_t(y1 - y0)}};
    }
    /* Deferred passes (a tiler's - Android's - or PS2HOST_GPU_DEFER_PASSES=1):
       a pass's draws recorded into a secondary command buffer, the pass
       itself begun only as it ends - its render area then the draws' own
       (tiles outside it neither loaded nor stored), the depth-stencil
       stored only if a draw wrote it, loaded only if one read it. */
    bool defer_passes_ = false;
    gfx::Commands* pass_cmd_ = nullptr;
    gfx::Attachment pass_colour_, pass_z_;
    gfx::Rect pass_area_{};                  // the image's whole, at the pass's start
    std::int32_t pass_x0_ = 0, pass_y0_ = 0, pass_x1_ = 0, pass_y1_ = 0;    // the draws' bounds (x1, y1 past)
    bool pass_drew_ = false, pass_depth_read_ = false, pass_depth_written_ = false;
    std::vector<gfx::Image> pass_sampled_;  // the images the open deferred pass's draws read
    /* Work recorded beside the open deferred pass - ahead of it, the pass
       left open - where it writes nothing the pass's draws read: no image of
       theirs (`image`, or none: null) and not the CLUT buffer
       (`clut`), which every draw reads (gs.frag's set 1). Else the pass ends
       first, as always. */
    template <typename F>
    void RecordBeside(gfx::Image image, bool clut, F&& record) {
        if (pass_cmd_ && !clut &&
            (!image || std::find(pass_sampled_.begin(), pass_sampled_.end(), image) == pass_sampled_.end())) {
            ++g_beside;
            g_.RecordInPass(std::forward<F>(record));
        } else {
            g_.Record(std::forward<F>(record));
        }
    }
    void BeginDeferredPass(gfx::Commands* cmd) {
        pass_cmd_->End();
        gfx::Commands* const drawn = pass_cmd_;
        pass_cmd_ = nullptr;
        if (!pass_drew_) return;                // (nothing drawn: no pass at all)
        const std::int32_t right = std::int32_t(pass_area_.extent.width), bottom = std::int32_t(pass_area_.extent.height);
        const std::int32_t x0 = std::clamp(pass_x0_, 0, right), y0 = std::clamp(pass_y0_, 0, bottom);
        const std::int32_t x1 = std::clamp(pass_x1_, x0, right), y1 = std::clamp(pass_y1_, y0, bottom);
        if (x1 <= x0 || y1 <= y0) return;
        gfx::Attachment colour = pass_colour_, z = pass_z_;
        if (!pass_depth_written_ && g_.caps().store_none) {
            z.store = gfx::Store::kNone;
            ++g_depth_unstored;
        }
        if (!pass_depth_read_ && !pass_depth_written_ && g_.caps().load_none) {
            z.load = gfx::Load::kNone;
            ++g_depth_unloaded;
        }
        g_area_used += std::uint64_t(x1 - x0) * std::uint64_t(y1 - y0);
        g_area_whole += std::uint64_t(right) * std::uint64_t(bottom);
        gfx::Pass pass;
        pass.area = {{x0, y0}, {std::uint32_t(x1 - x0), std::uint32_t(y1 - y0)}};
        pass.whole = pass_area_.extent;
        pass.colour = &colour;
        pass.depth = pass.stencil = &z;
        pass.secondary = true;
        BeginPass(cmd, pass);
        cmd->Execute(drawn);
        cmd->EndPass();
    }
    gfx::Pipeline date_pipeline_ = nullptr;
    gfx::Set SetFor(Texture& texture, int sampler);
    void RetireTexture(Texture texture);
    void WriteTextureSet(gfx::Set set, gfx::Sampler sampler, const Image& image);
    /* A mapped buffer (`use`: gfx::Use), let go with g_.Destroy. */
    gfx::Buffer Buffer(std::uint64_t bytes, std::uint32_t use, void** mapped);

    gfx::Device& g_;
    gfx::Shader vert_ = nullptr, frag_ = nullptr, frag_blend_ = nullptr;
    /* A native microprogram's mesh drawn (gs_mesh.vert; docs/NATIVE_RENDERER.md): its vertex stage, and set 3 -
       the mesh and the header, storage buffers (the module where the device has shaderCullDistance). Not drawn
       with yet. */
    gfx::Shader mesh_vert_ = nullptr, mesh_chars_vert_ = nullptr, mesh_rw_vert_ = nullptr;
    // (the enhanced draws': gs_mesh_enhanced.glsl - where the device has shaderClipDistance too)
    gfx::Shader mesh_enh_vert_ = nullptr, mesh_chars_enh_vert_ = nullptr,
                   frag_lit_ = nullptr, frag_blend_lit_ = nullptr;
    gfx::SetLayout mesh_set_layout_ = nullptr;
    gfx::SetPool mesh_pool_ = nullptr;          // the first of mesh_pools_ (DrawsMeshes)
    // Set 3's pools: another made when the last is full (a scene's meshes, each with a set per ring chunk its
    // headers were in - File #1's zombies: past 4,096 sets, and a mesh draw without one was dropped).
    std::vector<gfx::SetPool> mesh_pools_;
    // Mesh memory: blocks of 32 MB (host visible), meshes placed one after another; a block let go once the
    // meshes in it are (the last, the one filled, kept).
    struct MeshBlock {
        gfx::Buffer buffer = nullptr;
        void* mapped = nullptr;
        std::uint64_t size = 0, used = 0;
        std::uint32_t live = 0;
    };
    std::vector<MeshBlock*> mesh_blocks_;
    MeshBlock* MeshPlace(std::uint64_t bytes, std::uint64_t* offset);
    void MeshLetGo(MeshBlock* block);
    gfx::SetPool MeshPool(bool another);
    gfx::Set MeshSet(gfx::SetPool* pool);
    struct Mesh {
        // Its vertices and indices in a block of mesh memory (MeshBlock): one allocation a block, not two a mesh
        // (a driver's allocations are a few thousand: a scene's meshes went past them).
        struct MeshBlock* block = nullptr;
        std::uint64_t vertex_offset = 0, vertex_bytes = 0, index_offset = 0;
        std::uint32_t index_count = 0;
        float room_alpha = 0;           // the least of its vertices' alphas, read as a room's (gs_mesh.vert); 0: one is none
        // Set 3 by the vertex ring's chunk its header is in (a dynamic offset within it), and the header's size.
        struct Set { gfx::Buffer chunk; gfx::Set set; gfx::SetPool pool; };
        std::vector<Set> sets;
        std::vector<Set> large_sets;     // (the characters' headers)
    };
    std::unordered_map<std::uint64_t, Mesh> meshes_;
    void RetireMesh(Mesh mesh);
    // The mesh Flush draws instead of pending_ (DrawMesh's, for its one Flush).
    struct MeshDraw {
        const Mesh* mesh = nullptr;
        gfx::Set set = nullptr;
        std::uint32_t offset = 0;
        std::uint32_t program = kMeshRoom;
        gfx::Buffer indices = nullptr;          // this draw's own (else the mesh's)
        std::uint64_t index_offset = 0;
        std::uint32_t index_count = 0;
        std::uint32_t judged = 0;               // so many vertices, no indices (MeshCall::judged)
        bool enhanced = false;                  // (gs_mesh_enhanced.glsl's)
        std::uint32_t alpha_low = 1, alpha_high = 0;    // (its vertices' alpha, for render_census.h; not known)
        std::uint32_t alpha_least = 0;          // no vertex has less (0: not known)
    };
    MeshDraw mesh_draw_;
    gfx::SetLayout set_layout_ = nullptr;
    gfx::SetPool pool_ = nullptr;
    bool keep_colour_ = false;      /* ReloadKeepsColour */
    gfx::Sampler samplers_[28] = {};   /* bilinear << 2 | clamp_s << 1 | clamp_t; from 8 a texture pack's
                                       (ReplacementSampler) */
    /* A texture pack's replacement, filtered by the GPU (gs.frag's
       ReplacedSample): linear in and between its levels, CLAMP's REPEAT or
       CLAMP each way (clamp_s << 1 | clamp_t) and 1, 2, 4, 8 or 16 taps of
       anisotropy (the player's ANISOTROPIC: GsDrawState::tag bits 8-12) -
       one of samplers_' from 8. */
    static int ReplacementSampler(const GsDrawState& s) {
        const int clamps = int((s.wms & 1u) << 1 | (s.wmt & 1u));
        const int taps = ((s.tag >> 11) & 3u) == 3u ? int(std::min((s.tag >> 8) & 7u, 4u)) : 0;
        return 8 + clamps * 5 + taps;
    }
    gfx::PipelineLayout layout_ = nullptr;
    std::map<std::uint32_t, gfx::Pipeline> pipelines_;
    std::uint32_t last_pipeline_key_ = ~0u;
    gfx::Pipeline last_pipeline_ = nullptr;
    /* A pipeline for a kind of draw (a key with features, Features) made by
       a thread of its own while playing: until it is ready the batch draws
       with the whole shader (the same pictures) - none made in the middle of
       a frame. Scripted runs (no pipeline cache) make them at once. */
    bool async_pipelines_ = false;
    std::vector<std::thread> pipeline_workers_;
    std::mutex pipeline_lock_;
    std::condition_variable pipeline_wake_;
    std::deque<std::uint64_t> pipeline_queue_;         // (keys, and BakedIds)
    std::vector<std::pair<std::uint64_t, gfx::Pipeline>> pipelines_made_;
    std::set<std::uint64_t> pipelines_asked_;          // (keys, and BakedIds)
    std::atomic<bool> pipelines_ready_{false};
    bool pipeline_stop_ = false;
    /* The shaders a key's pipeline compiles (its modules and features -
       ShaderGroup): a driver compiles each such once, and a pipeline of the
       same after it takes a millisecond. Being made by one thread at a time
       (MakeGrouped, the workers): a cold NVIDIA driver took 28 s for the
       whole shader's, and five threads made it at once, 42 s each. */
    static std::uint32_t ShaderGroup(std::uint64_t id);
    std::unordered_set<std::uint32_t> groups_busy_;     // (pipeline_lock_'s)
    gfx::Pipeline MakeGrouped(std::uint64_t id);
    gfx::Pipeline StandIn(std::uint64_t id);
    bool states_compile_ = false;       // (a pipeline of made shaders with other states was slow to make too)
    std::unordered_map<std::uint64_t, gfx::Pipeline> stand_ins_;       // (StandIn's, until the worker's next come)
    gfx::Pipeline MakePipeline(std::uint32_t key, std::uint32_t baked = kDynamicStates);
    void AskWorker(std::uint64_t id, bool soon);
    std::unordered_set<std::uint64_t> warm_waited_;     // WarmPipelines' still to come, that the start waits for (pipeline_lock_'s)
    std::chrono::steady_clock::time_point warm_began_{};
    void KeepPipeline(std::uint32_t key, gfx::Pipeline pipeline, double ms);
    void TakeMadePipelines();
    std::map<Key, Image> targets_;
    std::map<Key, Image> depths_;   /* by (ZBP or a target's own, width, height) */
    std::map<std::uint64_t, Texture> textures_;
    /* A texture pack's replacements, by id (UploadReplacement); those not
       drawn for the longest go when they come to over ReplacementBudget(). */
    std::unordered_map<std::uint64_t, Texture> replacements_;
    std::unordered_map<std::uint64_t, std::uint64_t> materials_;     // a replacement's surface detail (UseMaterial)
    struct Surface {
        std::uint64_t id = 0;
        std::uint8_t kind = 0;
    };
    std::unordered_map<std::uint64_t, Surface> surfaces_;            // a texture's own (UseSurface)
    std::uint64_t replacement_bytes_ = 0;
    // Their ids, for HasReplacement from another thread.
    mutable std::mutex resident_lock_;
    std::unordered_set<std::uint64_t> resident_;
    void Resident(std::uint64_t id, bool in) {
        std::lock_guard<std::mutex> hold(resident_lock_);
        if (in) resident_.insert(id);
        else resident_.erase(id);
    }
    std::uint64_t frame_ = 0;
    static constexpr std::uint64_t kReplacementBudget = std::uint64_t(1536) << 20;
    /* The smaller of kReplacementBudget and a third of the GPU's memory, no less than 256 MB.
       PS2HOST_REPLACEMENT_BUDGET_MB to test another. */
    std::uint64_t ReplacementBudget() const {
        static const char* const mb = std::getenv("PS2HOST_REPLACEMENT_BUDGET_MB");
        if (mb) return std::uint64_t(std::max(0, std::atoi(mb))) << 20;
        const std::uint64_t card = g_.caps().card_memory;
        return card ? std::clamp<std::uint64_t>(card / 3, std::uint64_t(256) << 20, kReplacementBudget) : kReplacementBudget;
    }
    void EvictReplacements();
    void DestroyTexture(Texture texture);
    Texture blank_;                 /* bound when nothing is textured */
    GsDrawState state_;
    PendingVertices pending_;
    PendingRanges ranges_;          // empty, or as many as pending_ (RangesWanted)
    /* Whether a batch can read its ranges: textured on a target drawn larger,
       a sprite or a flat quad (DrawTriangles) - at the PS2's own resolution
       none. */
    bool RangesWanted(const GsDrawState& s) const {
        return s.textured && (s.sprite || !s.texture_target) && Larger();
    }
    /* Vertex data for what is recorded: appended to chunks of host-visible
       memory, all reusable once the submission that reads them has run. */
    struct VertexChunk {
        gfx::Buffer buffer;
        void* mapped;
        std::uint64_t size;
    };
    // One ring a command buffer slot: a slot's vertices are free again once
    // its submission has run, whatever the others are doing.
    struct VertexRing {
        std::vector<VertexChunk> chunks;
        std::size_t chunk = 0;
        std::uint64_t used = 0;
        bool reset_pending = false;
    };
    VertexRing vertex_rings_[gfx::Device::kSlots];
    void* Vertices(std::uint64_t bytes, gfx::Buffer* buffer, std::uint64_t* offset);
    /* Upload data, the same way: a slot's chunks, free again once its
       submission has run. A staging buffer an upload, freed (or kept, 64 at
       most, of one size) after the submission, was the driver allocating and
       freeing memory hundreds of times a frame in a race. */
    VertexRing staging_rings_[gfx::Device::kSlots];
    /* Released textures by size (width << 32 | height), image, memory, view and
       descriptor sets whole, for the next texture of that size: a race releases
       and makes textures by the hundred a frame, and each made one was a driver
       allocation and each released one a free. At most kPooledTextures kept. */
    std::unordered_map<std::uint64_t, std::vector<Texture>> texture_pool_;
    std::size_t pooled_textures_ = 0;
    std::uint64_t pooled_bytes_ = 0;        // no more than a quarter of what the textures in use may take (TextureBudget)
    static std::uint64_t SpareBytes(const Texture& t) { return std::uint64_t(t.image.width) * t.image.height * 16 / 3; }
    static constexpr std::size_t kPooledTextures = 1024;
    void* Staging(std::uint64_t bytes, gfx::Buffer* buffer, std::uint64_t* offset);
    void* RingAlloc(VertexRing* rings, std::uint32_t use, std::uint64_t bytes, gfx::Buffer* buffer,
                    std::uint64_t* offset);
    /* GS local memory on the GPU (swizzle.comp): the memory itself, and the
       linear buffer texture decodes go through (images go to and from
       memory straight: SwizzleImage, DepthOut, DepthIn). */
    bool InitMemory(std::string* error);
    bool InitDraws(std::string* error);     // (gs_draws.cpp: the shaders, the layouts, the first pipelines)
    void MsaaPipelines(bool starting);      // (...those of the new number of samples)
    void ForgetMsaaPipelines();
    /* A texture image of this size under `key`, made (or made again) if need be. */
    Texture* TextureImage(std::uint64_t key, std::uint32_t width, std::uint32_t height);
    /* The state a command buffer's draws last set: set again only when it
       changes (a race records ~2,000 batches a picture, and most set what
       the one before did - a dozen calls into the driver each). */
    struct DrawState {
        std::uint64_t recording = ~0ull;
        gfx::Pipeline pipeline = nullptr;
        gfx::Set sets[2] = {};
        gfx::Set set2 = nullptr;     // gs.frag's set 2
        int depth_test = -1, stencil_test = -1, compare = -1, depth_write = -1;
        gfx::Viewport viewport{};
        gfx::Rect scissor{};
        float size[3] = {-1, -1, -1};      // the target's, and gs.vert's edge
        gfx::Buffer vertices = nullptr;
        gfx::Buffer ranges = nullptr;       // bound for all the vertices (stride 0), with `vertices`
    } drawn_;
    // kNoRange, for a batch whose ranges are read but keep nothing in.
    gfx::Buffer no_range_ = nullptr;
    // The CLUT for the draws (gs.frag's set 1): a target read as PSMT8H.
    gfx::SetLayout clut_set_layout_ = nullptr;
    gfx::Set clut_set_ = nullptr;
    gfx::Buffer gsmem_ = nullptr, linear_ = nullptr, clut_ = nullptr;
    gfx::Buffer tables_ = nullptr;          // decode.comp's layout tables
    gfx::Shader decode_ = nullptr;
    /* The decode into a texture's own image (storage image, set 1 - the
       swizzle's image layout), each texture's set from texture_storage_pool_;
       null where it would not build: the staging buffer and a copy then. */
    gfx::Shader decode_image_ = nullptr;
    // (a texture's automatic levels, made in its image: mipgen.comp)
    gfx::Shader mipgen_ = nullptr;
    gfx::Pipeline mipgen_pipeline_ = nullptr;
    gfx::Pipeline decode_image_pipeline_ = nullptr;
    gfx::SetPool texture_storage_pool_ = nullptr;
    gfx::Set TextureStorageSet(Image& image);
    gfx::Pipeline decode_pipeline_ = nullptr;
    gfx::Shader swizzle_ = nullptr;
    gfx::SetLayout swizzle_set_layout_ = nullptr;
    gfx::SetPool swizzle_pool_ = nullptr;
    gfx::Set swizzle_set_ = nullptr;
    gfx::PipelineLayout swizzle_layout_ = nullptr;
    gfx::Pipeline swizzle_pipeline_ = nullptr;
    /* The swizzle straight to and from a colour target (StorageSet). */
    gfx::Shader swizzle_image_ = nullptr;
    gfx::SetLayout image_set_layout_ = nullptr;
    gfx::SetPool storage_pool_ = nullptr;
    gfx::PipelineLayout swizzle_image_layout_ = nullptr;
    // MemoryPatch's: memory's set (the swizzle's), eight words in the push constants.
    gfx::Shader patch_ = nullptr;
    gfx::PipelineLayout patch_layout_ = nullptr;
    gfx::Pipeline patch_pipeline_ = nullptr;
    gfx::Pipeline swizzle_image_pipeline_ = nullptr;
    /* The same for a colour format, direction and scale (InitMemory): by
       kSpecialisedFormats' index, to memory or not, scale - 1. */
    static constexpr std::uint32_t kSpecialisedFormats[4] = {0x00, 0x01, 0x02, 0x0A};    // CT32, CT24, CT16, CT16S
    gfx::Pipeline swizzle_image_specialised_[4][2][4] = {};
    gfx::Set StorageSet(Image& image);
    void SwizzleImage(gfx::Commands* cmd, const SwizzleParams& params, Image& image);
    /* Depth buffers: to memory sampled (the swizzle's DEPTH_IMAGE), back drawn
       (depth_load.frag) - no copy through a linear buffer either way. */
    gfx::Shader swizzle_depth_ = nullptr, depth_load_vert_ = nullptr,
                   depth_load_frag_ = nullptr;
    gfx::SetLayout depth_set_layout_ = nullptr;
    gfx::PipelineLayout swizzle_depth_layout_ = nullptr, depth_load_layout_ = nullptr;
    gfx::Pipeline swizzle_depth_pipeline_ = nullptr, depth_load_pipeline_ = nullptr;
    gfx::Set DepthSampledSet(Image& image);
    void DepthOut(gfx::Commands* cmd, const SwizzleParams& params, Image& depth);
    void DepthIn(gfx::Commands* cmd, const SwizzleParams& params, Image& depth);
    bool MakeDepthPipelines();
    /* The channel shuffle (shuffle.comp): the target as storage (set 0), the
       depth buffer sampled (set 1). None if it did not build: shuffles are
       then drawn as they are. */
    gfx::Shader shuffle_ = nullptr;
    gfx::PipelineLayout shuffle_layout_ = nullptr;
    gfx::Pipeline shuffle_pipeline_ = nullptr;
    void MakeShufflePipeline();
    /* Shuffles one after another, alike but for their columns - a comb of
       sprites, `run` wide every `period` (Burnout 3's fog: 40, 8 wide every
       16) - wait to be one dispatch: recorded by the next anything else
       (Flush, DrawTriangles). */
    bool shuffle_pending_ = false;
    GsShuffle shuffle_wait_;
    std::int32_t shuffle_period_ = 0, shuffle_count_ = 0;
    void RecordShuffle();
    /* The PC's effects (RunEffect, effects.cpp). */
    GsEffects effects_{g_};
    /* The scene's depth GsEffects saved, as gs.frag's set 2 (soft
       particles): made again when its view changes; null for none. */
    gfx::Set scene_set_ = nullptr;
    std::uint32_t scene_made_ = 0;
    gfx::Set SceneDepthSet() {
        const gfx::View view = effects_.SceneDepth();
        if (!view) return nullptr;
        if (scene_made_ == effects_.SceneDepthMade() && scene_set_) return scene_set_;
        // (another one, not the old written over: draws before this may still be on their way with it)
        if (scene_set_) g_.AfterSubmit([this, old = scene_set_] { g_.FreeSet(pool_, old); });
        if (!(scene_set_ = g_.MakeSet(pool_, set_layout_))) return nullptr;
        const gfx::SetWrite writes[2] = {gfx::SetWrite::Sampled(0, samplers_[3], view, gfx::State::kStorage),
                                         gfx::SetWrite::Sampled(1, samplers_[3], blank_.image.words)};
        g_.WriteSet(scene_set_, writes, blank_.image.words ? 2 : 1);
        scene_made_ = effects_.SceneDepthMade();
        return scene_set_;
    }
};

}  // namespace gs
}  // namespace ps2gpu

#endif  /* PS2GPU_GS_RENDERER_CLASS_H */
