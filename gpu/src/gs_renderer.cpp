/*
 * GsRenderer on a GPU (gs_renderer.h), through gfx (gfx.h: Vulkan, Direct3D 11): the pictures, one per (FBP, FBW, PSM) in
 * R8G8B8A8, their depth buffers and passes, the textures, the effects, and the own renderer's draws put into them
 * (gs_renderer_class.h says what is where).
 */

#include "gs_renderer_class.h"
#include "msaa_expand_vert.h"
#include "msaa_expand_frag.h"

namespace ps2gpu {
namespace gs {

bool SameBatch(const GsDrawState& x, const GsDrawState& y) {
    // Most primitives come with the very state of the one before (the
    // bridge's fast path): the same bytes are the same fields, at once.
    if (std::memcmp(&x, &y, sizeof x) == 0) return true;
    return x.tag == y.tag && x.fbp == y.fbp && x.fbw == y.fbw && x.psm == y.psm && x.fbmsk == y.fbmsk && x.scissor_x0 == y.scissor_x0 &&
           x.scissor_y0 == y.scissor_y0 && x.scissor_x1 == y.scissor_x1 && x.scissor_y1 == y.scissor_y1 &&
           x.textured == y.textured && (!x.textured || (x.texture == y.texture && x.tfx == y.tfx &&
           x.tcc == y.tcc && x.bilinear == y.bilinear && x.mip == y.mip && x.wms == y.wms && x.wmt == y.wmt && x.minu == y.minu &&
           x.maxu == y.maxu && x.minv == y.minv && x.maxv == y.maxv && x.tw == y.tw && x.th == y.th &&
           x.texture_target == y.texture_target && x.tex_fbp == y.tex_fbp && x.tex_fbw == y.tex_fbw &&
           x.tex_target_psm == y.tex_target_psm && x.tex_format == y.tex_format && x.ta0 == y.ta0 &&
           x.ta1 == y.ta1 && x.aem == y.aem)) &&
           x.alpha_test == y.alpha_test && (!x.alpha_test || (x.atst == y.atst && x.aref == y.aref && x.afail == y.afail)) &&
           // PipelineKey's inputs compared rather than two keys built a
           // primitive: the format, mask, width and sprite kind are compared
           // already, and the blend's operands and FIX are here.
           x.blend == y.blend && (!x.blend || (x.a == y.a && x.b == y.b && x.c == y.c && x.d == y.d &&
           x.fix == y.fix && x.pabe == y.pabe)) && x.depth == y.depth &&
           (!x.depth || (x.zbp == y.zbp && x.ztst == y.ztst && x.depth_write == y.depth_write)) &&
           x.fog == y.fog && (!x.fog || x.fogcol == y.fogcol) && x.date == y.date && (!x.date || x.datm == y.datm) &&
           x.sprite == y.sprite && x.sprite_prim == y.sprite_prim;
}

void* VulkanGsRenderer::Vertices(std::uint64_t bytes, gfx::Buffer* buffer, std::uint64_t* offset) {
    // (and a mesh draw's header: read as a storage buffer)
    return RingAlloc(vertex_rings_, gfx::kUseVertices | gfx::kUseStorage | gfx::kUseIndices, bytes, buffer, offset);
}

void* VulkanGsRenderer::Staging(std::uint64_t bytes, gfx::Buffer* buffer, std::uint64_t* offset) {
    return RingAlloc(staging_rings_, gfx::kUseCopyFrom | gfx::kUseCopyTo, bytes, buffer, offset);
}

void* VulkanGsRenderer::RingAlloc(VertexRing* rings, std::uint32_t use, std::uint64_t bytes,
                                  gfx::Buffer* buffer, std::uint64_t* offset) {
    render_census::Add(use & gfx::kUseVertices ? render_census::kRingBytes : render_census::kStagingBytes, bytes);
    // The slot the commands using these are recorded into.
    VertexRing& ring = rings[g_.slot()];
    if (!ring.reset_pending) {
        ring.reset_pending = true;
        g_.AfterSubmit([&ring] {
            ring.chunk = 0;
            ring.used = 0;
            ring.reset_pending = false;
        });
    }
    const std::uint64_t aligned = (bytes + 255) & ~std::uint64_t(255);
    while (ring.chunk < ring.chunks.size() && ring.used + aligned > ring.chunks[ring.chunk].size) {
        ++ring.chunk;
        ring.used = 0;
    }
    if (ring.chunk == ring.chunks.size()) {
        VertexChunk chunk{};
        chunk.size = std::max<std::uint64_t>(std::uint64_t(8) << 20, aligned);
        if (!(chunk.buffer = Buffer(chunk.size, use, &chunk.mapped))) return nullptr;
        ring.chunks.push_back(chunk);
        ring.used = 0;
    }
    VertexChunk& chunk = ring.chunks[ring.chunk];
    *buffer = chunk.buffer;
    *offset = ring.used;
    void* at = static_cast<std::uint8_t*>(chunk.mapped) + ring.used;
    ring.used += aligned;
    return at;
}

gfx::Buffer VulkanGsRenderer::Buffer(std::uint64_t bytes, std::uint32_t use, void** mapped) {
    return g_.MakeBuffer(bytes, use, gfx::Memory::kHost, mapped);
}

bool VulkanGsRenderer::MakeImage(Image& t, std::uint32_t width, std::uint32_t height, std::uint32_t use,
                                 gfx::Format format, Fine fine, std::uint32_t levels,
                                 std::uint32_t samples) {
    // Not made, nothing of it is left (an image without its memory or its view, drawn into or read, is a device
    // lost): the caller's `t` empty again, its size too - asked again, tried again.
    auto unmade = [&] {
        DestroyImage(t);
        return false;
    };
    t.width = width;
    t.height = height;
    t.scale = std::max(1u, fine.scale);
    t.own_x = fine.x, t.own_y = fine.y;
    t.levels = std::max(1u, levels);
    t.aspects = format == kDepthFormat ? gfx::kDepth | gfx::kStencil : gfx::kColour;
    t.use = use;
    // An RGBA8 image a draw reads is read as 32-bit words as well: four
    // texels in one gather (gs.frag's Sample).
    const bool words = format == gfx::Format::kRgba8 && (use & gfx::kUseSampled);
    gfx::ImageDesc desc;
    desc.width = t.pw();
    desc.height = t.ph();
    desc.levels = t.levels;
    desc.samples = samples;
    desc.format = format;
    desc.use = use;
    desc.words = words;
    if (!NewImage(desc, &t.image)) return unmade();
    if (!(t.view = g_.MakeView(t.image, format, t.aspects, t.levels))) return unmade();
    if (use & (gfx::kUseColour | gfx::kUseDepth)) attachment_extents_[t.view] = {t.pw(), t.ph()};
    if (words && !(t.words = g_.MakeView(t.image, gfx::Format::kR32Uint, t.aspects, t.levels))) return unmade();
    if (format == kDepthFormat && (use & gfx::kUseSampled)) {
        if (!(t.depth_view = g_.MakeView(t.image, format, gfx::kDepth, 1))) return unmade();
        if (!(t.stencil_view = g_.MakeView(t.image, format, gfx::kStencil, 1))) return unmade();
    }
    return true;
}

/* MSAA: the pair's twins (made the first time: a frame buffer's - 256 x 192 GS pixels or more - with a depth
   buffer the expansion can read). */
bool VulkanGsRenderer::Twins(Image& t, Image& depth) {
    if (t.width < 256 || t.height < 192 || !depth.depth_view || t.msaa_failed || depth.msaa_failed || &t == stretched_) return false;
    auto make = [&](Image& image, gfx::Format format, std::uint32_t use) {
        if (image.msaa) return true;
        Image* twin = new Image;
        if (!MakeImage(*twin, image.width, image.height, use, format, image.fine(), 1, msaa_samples_)) {
            DestroyImage(*twin);
            delete twin;
            image.msaa_failed = true;
            static int told = 0;
            if (told++ < 3) std::fprintf(stderr, "[ps2gpu] MSAA: no %ux%u multisampled image\n", image.pw(), image.ph());
            return false;
        }
        image.msaa = twin;
        image.msaa_stale = true;
        return true;
    };
    return make(t, gfx::Format::kRgba8, gfx::kUseColour) && make(depth, kDepthFormat, gfx::kUseDepth);
}

/* The stale twins filled again from their images: a pass of their own (the images read, not resolved into),
   each sample its pixel's colour and depth; a stale depth's stencil 0 (DATE sets it again where it is used). */
void VulkanGsRenderer::ExpandTwins(gfx::Commands* cmd, Image& t, Image& depth) {
    gfx::Set& set = msaa_sets_[{t.view, depth.view}];
    if (!set) {
        set = g_.MakeSet(msaa_pool_, msaa_set_layout_);
        if (set) {
            const gfx::SetWrite writes[2] = {
                gfx::SetWrite::Sampled(0, msaa_sampler_, t.view),
                gfx::SetWrite::Sampled(1, msaa_sampler_, depth.depth_view, gfx::State::kDepthSampled)};
            g_.WriteSet(set, writes, 2);
        }
    }
    const bool colour_stale = t.msaa_stale, depth_stale = depth.msaa_stale;
    t.msaa_stale = depth.msaa_stale = false;
    if (!set) return;
    g_msaa_quiet = true;
    Transition(cmd, t, gfx::State::kSampled);
    Transition(cmd, depth, gfx::State::kDepthSampled);
    Transition(cmd, *t.msaa, gfx::State::kColourTarget);
    Transition(cmd, *depth.msaa, gfx::State::kDepthTarget);
    g_msaa_quiet = false;
    gfx::Attachment colour;
    colour.view = t.msaa->view;
    colour.load = colour_stale ? gfx::Load::kAny : gfx::Load::kKeep;
    gfx::Attachment z;
    z.view = depth.msaa->view;
    z.load = depth_stale ? gfx::Load::kClear : gfx::Load::kKeep;
    gfx::Pass pass;
    pass.area = {{0, 0}, {std::min(t.pw(), depth.pw()), std::min(t.ph(), depth.ph())}};
    pass.whole = pass.area.extent;
    pass.colour = &colour;
    pass.depth = pass.stencil = &z;
    BeginPass(cmd, pass);
    cmd->BindPipeline(gfx::Point::kGraphics, msaa_expand_[colour_stale && depth_stale ? 0 : colour_stale ? 1 : 2]);
    cmd->BindSets(gfx::Point::kGraphics, msaa_expand_layout_, 0, 1, &set);
    const gfx::Viewport viewport{0.0f, 0.0f, float(pass.area.extent.width), float(pass.area.extent.height), 0.0f, 1.0f};
    cmd->SetViewport(viewport);
    SetScissor(cmd, pass.area);
    cmd->Draw(3, 0);
    cmd->EndPass();
    g_.Mark(cmd, kProfExpand);
    ++g_msaa_expands;
    drawn_ = DrawState{};
}

/* The expansion's pipelines, for the samples now (msaa_samples_), and what they bind. */
bool VulkanGsRenderer::MakeMsaaExpand() {
    for (gfx::Pipeline& p : msaa_expand_)
        g_.Destroy(p), p = nullptr;
    if (!msaa_set_layout_) {
        const gfx::SetLayoutEntry entries[2] = {{0, gfx::Binding::kSampledImage, gfx::kFragmentStage},
                                                {1, gfx::Binding::kSampledImage, gfx::kFragmentStage}};
        const gfx::SetPoolSize size{gfx::Binding::kSampledImage, 512};
        if (!(msaa_set_layout_ = g_.MakeSetLayout(entries, 2))) return false;
        if (!(msaa_pool_ = g_.MakeSetPool(256, &size, 1, true))) return false;
        if (!(msaa_sampler_ = g_.MakeSampler(gfx::SamplerDesc{}))) return false;
        if (!(msaa_expand_layout_ = g_.MakePipelineLayout(&msaa_set_layout_, 1, nullptr, 0))) return false;
    }
    const gfx::Shader vert = g_.MakeShader(spirv_msaa_expand_vert, sizeof spirv_msaa_expand_vert);
    const gfx::Shader frag = g_.MakeShader(spirv_msaa_expand_frag, sizeof spirv_msaa_expand_frag);
    bool ok = vert && frag;
    for (int i = 0; i < 3 && ok; ++i) {
        gfx::GraphicsDesc desc;
        desc.vertex = vert;
        desc.fragment = frag;
        desc.layout = msaa_expand_layout_;
        desc.samples = msaa_samples_;
        desc.blend.channels = i == 2 ? 0u : 0xFu;
        desc.depth_test = true;
        desc.depth_write = i != 1;
        desc.depth_compare = gfx::Compare::kAlways;
        ok = (msaa_expand_[i] = g_.MakeGraphicsPipeline(desc, cache_)) != nullptr;
    }
    g_.Destroy(vert);
    g_.Destroy(frag);
    return ok;
}

/* The player's MSAA (GpuMsaa) taken, at a frame's end: the samples the device has (at most), the twins and
   multisampled pipelines of the samples before let go - the images hold the picture (each pass resolved). */
void VulkanGsRenderer::ApplyMsaa(bool starting) {
    msaa_asked_ = GpuMsaa();
    std::uint32_t want = msaa_asked_;
    if (defer_passes_) want = 1;
    const std::uint32_t can = g_.caps().samples;
    while (want > 1 && !(can & want)) want >>= 1;
    if (want == msaa_samples_) return;
    EndWorld();
    g_.Record([&](gfx::Commands* cmd) { EndPass(cmd); });
    g_.Submit();
    g_.WaitIdle();
    for (auto& [key, t] : targets_) {
        if (t.msaa) DestroyImage(*t.msaa), delete t.msaa, t.msaa = nullptr;
        t.msaa_failed = false;
    }
    for (WorldImage& w : worlds_) {
        if (w.image.msaa) DestroyImage(*w.image.msaa), delete w.image.msaa, w.image.msaa = nullptr;
        w.image.msaa_failed = false;
    }
    for (auto& [key, d] : depths_) {
        if (d.msaa) DestroyImage(*d.msaa), delete d.msaa, d.msaa = nullptr;
        d.msaa_failed = false;
    }
    for (auto& [views, set] : msaa_sets_) g_.FreeSet(msaa_pool_, set);
    msaa_sets_.clear();
#if !PS2HOST_NATIVE_ONLY
    ForgetMsaaPipelines();
#endif
    drawn_ = DrawState{};
    open_target_ = open_depth_ = nullptr;
    open_msaa_ = false;
    msaa_samples_ = want;
    if (want > 1 && !MakeMsaaExpand()) {
        std::fprintf(stderr, "[ps2gpu] MSAA: its expansion did not load - off\n");
        msaa_samples_ = 1;
    }
    if (scene_) scene_->SetSamples(msaa_samples_);       // (the new number: its passes are of these samples from now)
    std::fprintf(stderr, "[ps2gpu] MSAA: %ux\n", msaa_samples_);
#if !PS2HOST_NATIVE_ONLY
    MsaaPipelines(starting);
#endif
}

void VulkanGsRenderer::DestroyImage(Image& t) {
    if (t.msaa) {
        Image* twin = t.msaa;
        t.msaa = nullptr;
        for (auto it = msaa_sets_.begin(); it != msaa_sets_.end();)
            if (it->first.first == t.view || it->first.second == t.view) {
                g_.FreeSet(msaa_pool_, it->second);
                it = msaa_sets_.erase(it);
            } else {
                ++it;
            }
        DestroyImage(*twin);
        delete twin;
    }
    effects_.ForgetView(t.view);
    if (t.view) attachment_extents_.erase(t.view);
    g_.Destroy(t.view);
    g_.Destroy(t.words);
    g_.Destroy(t.depth_view);
    if (t.stencil_view) effects_.ForgetView(t.stencil_view);
    g_.Destroy(t.stencil_view);
    g_.Destroy(t.image);
    t = Image{};
}

/* The device's, and on a failure (the GPU's memory short) once more after
   what is spare is let go - not an image missing at once. */
bool VulkanGsRenderer::NewImage(const gfx::ImageDesc& desc, gfx::Image* image) {
    // PS2HOST_GPU_MEMORY_SHORT=n (a test): every nth image's first try taken as failed - what is spare let go.
    static const int short_every = std::getenv("PS2HOST_GPU_MEMORY_SHORT") ? std::atoi(std::getenv("PS2HOST_GPU_MEMORY_SHORT")) : 0;
    static int tries = 0;
    const bool pretend = short_every > 0 && ++tries % short_every == 0;
    // PS2HOST_GPU_MEMORY_NONE=n (a test): every nth image not made at all - what asked for it goes without.
    static const int none_every = std::getenv("PS2HOST_GPU_MEMORY_NONE") ? std::atoi(std::getenv("PS2HOST_GPU_MEMORY_NONE")) : 0;
    static int asked = 0;
    if (none_every > 0 && ++asked % none_every == 0) return false;
    if (!pretend) {
        const gfx::Made made = g_.MakeImage(desc, image);
        if (made != gfx::Made::kNoMemory) return made == gfx::Made::kYes;
    }
    FreeSpareImages();
    const gfx::Made made = g_.MakeImage(desc, image);
    if (made != gfx::Made::kNoMemory) return made == gfx::Made::kYes;
    static int told = 0;
    if (told++ < 5)
        std::fprintf(stderr, "[ps2gpu] no GPU memory for an image of %ux%u (%zu textures, %zu blocks)\n", desc.width,
                     desc.height, textures_.size(), g_.MemoryBlocks());
    return false;
}

void VulkanGsRenderer::FreeSpareImages() {
    std::size_t freed = 0;
    std::uint64_t freed_bytes = 0;
    for (auto& [size, list] : texture_pool_) {
        for (Texture& texture : list) {
            for (gfx::Set& set : texture.sets)
                if (set) g_.FreeSet(pool_, set);
            if (texture.image.storage) g_.FreeSet(texture_storage_pool_, texture.image.storage);
            texture.image.storage = nullptr;
            freed_bytes += SpareBytes(texture);
            DestroyImage(texture.image);
            ++freed;
        }
        list.clear();
    }
    pooled_textures_ -= std::min(pooled_textures_, freed);
    pooled_bytes_ -= std::min(pooled_bytes_, freed_bytes);
    const std::size_t left = g_.LetGoSpareMemory();
    std::fprintf(stderr, "[ps2gpu] the GPU's memory short: %zu spare textures let go (%zu blocks left)\n", freed, left);
}

bool VulkanGsRenderer::Init(std::string* error) {
    // Deferred passes: a tiler's (a phone's); PS2HOST_GPU_DEFER_PASSES=1 or 0 decides.
    if (const char* defer = std::getenv("PS2HOST_GPU_DEFER_PASSES")) defer_passes_ = defer[0] == '1';
#ifdef __ANDROID__
    else defer_passes_ = true;
#endif
    OpenPipelineCache();
    // The image a draw reads, and the same as 32-bit words (an image that
    // has none: the blank texture's).
    const gfx::SetLayoutEntry entries[2] = {{0, gfx::Binding::kSampledImage, gfx::kFragmentStage},
                                            {1, gfx::Binding::kSampledImage, gfx::kFragmentStage}};
    set_layout_ = g_.MakeSetLayout(entries, 2);
    const gfx::SetPoolSize sizes[2] = {{gfx::Binding::kSampledImage, 2 * 8192}, {gfx::Binding::kStorageBuffer, 4}};
    pool_ = g_.MakeSetPool(8192 + 4, sizes, 2, true);
    for (int i = 0; i < 8; ++i) {
        gfx::SamplerDesc desc;
        desc.linear = (i & 4) != 0;
        desc.clamp_x = (i & 2) != 0;
        desc.clamp_y = (i & 1) != 0;
        samplers_[i] = g_.MakeSampler(desc);
    }
    for (int i = 0; i < 20; ++i) {              // ReplacementSampler's
        const int clamps = i / 5, taps = 1 << (i % 5);
        gfx::SamplerDesc desc;
        desc.linear = desc.linear_levels = true;
        desc.clamp_x = (clamps & 2) != 0;
        desc.clamp_y = (clamps & 1) != 0;
        desc.last_level = 16.0f;
        desc.anisotropy = float(taps);
        samplers_[8 + i] = g_.MakeSampler(desc);
    }
#if !PS2HOST_NATIVE_ONLY
    if (!InitDraws(error)) return false;
#endif
    const std::uint32_t white = 0xFFFFFFFFu;
    if (!MakeImage(blank_.image, 1, 1, gfx::kUseSampled | gfx::kUseCopyTo)) {
        if (error) *error = "no image for the blank texture";
        return false;
    }
    Fill(blank_, &white);
    g_.end_pass = [this](gfx::Commands* cmd) { EndPass(cmd); };
#if !PS2HOST_NATIVE_ONLY
    if (!InitMemory(error)) return false;
#endif
    effects_.Init(cache_);
    if (GpuMsaa() > 1) ApplyMsaa(true);         // (the player's already: before the first picture)
    return true;
}

gfx::Extent VulkanGsRenderer::AttachmentsExtent(const gfx::Pass& pass) const {
    gfx::Extent most{UINT32_MAX, UINT32_MAX};
    auto take = [&](gfx::View view) {
        if (!view) return;
        auto found = attachment_extents_.find(view);
        // (a view not MakeImage's: none is drawn into - nothing of it known, nothing drawn)
        const gfx::Extent extent = found != attachment_extents_.end() ? found->second : gfx::Extent{0, 0};
        most.width = std::min(most.width, extent.width);
        most.height = std::min(most.height, extent.height);
    };
    for (const gfx::Attachment* a : {pass.colour, pass.depth, pass.stencil}) {
        if (!a) continue;
        take(a->view);
        take(a->resolve);
    }
    if (most.width == UINT32_MAX) most = {0, 0};       // (no attachment at all)
    return most;
}

gfx::Rect VulkanGsRenderer::Within(const gfx::Pass& pass) const {
    const gfx::Extent most = AttachmentsExtent(pass);
    const gfx::Rect cut = Clip(pass.area, gfx::Rect{{0, 0}, most});
    if (std::memcmp(&cut, &pass.area, sizeof cut) != 0) {
        ++g_area_cuts;
        static int told = 0;
        if (told++ < 8)
            std::fprintf(stderr,
                         "[ps2gpu] a pass's area cut to its attachments': %ux%u at %d,%d asked, the smallest "
                         "attachment %ux%u (%u colour, depth %s)\n",
                         pass.area.extent.width, pass.area.extent.height, pass.area.offset.x, pass.area.offset.y,
                         most.width, most.height, pass.colour ? 1u : 0u, pass.depth ? "yes" : "no");
    }
    return cut;
}

void VulkanGsRenderer::BeginPass(gfx::Commands* cmd, gfx::Pass pass) {
    const gfx::Rect asked = pass.area;
    pass_limit_ = pass.area = Within(pass);
    // (a pass has an area: one with nothing left of it a pixel's, in which no scissor lets a draw - pass_limit_)
    const gfx::Extent most = AttachmentsExtent(pass);
    if (!pass.area.extent.width || !pass.area.extent.height) {
        if (!most.width || !most.height) {
            // (an attachment unknown or without a pixel: no pass can be begun on it - and one must be, for what
            // follows ends it. None is made so: told, each time.)
            std::fprintf(stderr, "[ps2gpu] a pass on an attachment not made: begun as asked\n");
            pass.area = asked;
        } else {
            pass.area = {{0, 0}, {1, 1}};
        }
    }
    if (most.width && most.height) {
        pass.whole.width = std::min(pass.whole.width, most.width);
        pass.whole.height = std::min(pass.whole.height, most.height);
    }
    cmd->BeginPass(pass);
}

void VulkanGsRenderer::RunEffect(const GsEffect& e) {
    if (!effects_.ready()) return;
    if (e.id == GsEffectId::kShadows && e.params[2] != 0.0f) {      // (a scene begins: its figures are those to come)
        if (!scene_) return;
        float up[3];
        SceneShadows::Camera::From(e.params + 4).Up(up);
        scene_->KeepCasters(true, up), scene_->ForgetCasters(), shadows_asked_ = frame_ + 1;
        if (scene_shadows_) scene_shadows_->ForgetBodies();
        return;
    }
    if (e.id == GsEffectId::kFlares && e.params[21] >= 0.0f) return effects_.Flare(e);
    if (e.id == GsEffectId::kFogWake) return effects_.Wake(e);
    if (e.id == GsEffectId::kSceneBlur && e.params[0] == 0.0f) {
        if (!scene_) return;
        float up[3];
        SceneShadows::Camera::From(e.params + 4).Up(up);
        scene_->KeepCasters(true, up), scene_->ForgetCasters(), shadows_asked_ = frame_ + 1, blur_waits_ = true;
        return;
    }
    Flush();                                    // the draws before it, recorded
    if (e.id == GsEffectId::kLamps) {
        if (scene_) scene_->SetLamps(e.params[0] > 0.0f ? scene::FindRoomLight(std::uint32_t(e.params[0])) : nullptr, e.params + 4);
        drawn_ = DrawState{};
        return;
    }
    const std::shared_ptr<const scene::RoomLight> room = e.id == GsEffectId::kBeams ? scene::FindRoomLight(std::uint32_t(e.params[0])) : nullptr;
    if (e.id == GsEffectId::kBeams && (!room || std::none_of(room->lamps.begin(), room->lamps.end(), [](const auto& l) { return l.beam[0] + l.beam[1] + l.beam[2] > 0; }))) return;
    // (MSAA: the effect writes the image - its twin filled again from it)
    auto target = targets_.find(Key{e.fbp, e.fbw, e.psm});
    if (target == targets_.end() || !target->second.image) return;
    Image& t = target->second;
    t.msaa_stale = true;
    Image* d = nullptr;
    if (e.depth) {
        auto depth = depths_.find(Key{e.zbp, e.zwidth | OwnOf(e.fbp) << 16, e.zheight});
        if (depth != depths_.end() && depth->second.depth_view) d = &depth->second;
    }
    GsEffects::Target view;
    view.view = t.view;
    view.pw = t.pw();
    view.ph = t.ph();
    view.scale = t.scale;
    if (e.id == GsEffectId::kShadows) {
        if (!scene_) return;
        if (!scene_shadows_) {
            scene_shadows_ = std::make_unique<SceneShadows>(g_);
            if (!scene_shadows_->Init(cache_)) std::fprintf(stderr, "[ps2gpu] no shadows of the figures: something of theirs could not be made\n");
        }
        // PS2HOST_SHADOWS_LOG=1: what there was to throw one, now and then.
        static const bool log = std::getenv("PS2HOST_SHADOWS_LOG") != nullptr;
        static std::uint64_t told = 0;
        if (log && told++ % 30 == 0) scene_shadows_->Say(scene_->casters(), d != nullptr);
        if (!d || scene_->casters().meshes.empty()) return;
    }
    if (t.own_x > 0) view.scale = std::max(1u, std::uint32_t(std::lround(t.own_y))), view.area = t.Pixels(e.x0, e.y0, e.x1, e.y1);
    g_.Record([&](gfx::Commands* cmd) {
        drawn_ = DrawState{};
        if (d) {
            Transition(cmd, *d, gfx::State::kDepthSampled, gfx::kComputeStage);
            view.depth_view = d->depth_view;
            view.stencil_view = d->stencil_view;
        }
        if (t.state == gfx::State::kStorage) {
            ++g_barriers;
            cmd->Barrier(gfx::Scope::kAll, gfx::Scope::kCompute);
        }
        Transition(cmd, t, gfx::State::kStorage);
        gfx::View motion = nullptr;
        if (e.id == GsEffectId::kSceneBlur && scene_ && d) {
            if (!scene_motion_) {
                scene_motion_ = std::make_unique<SceneMotion>(g_);
                if (!scene_motion_->Init(cache_)) std::fprintf(stderr, "[ps2gpu] no blur of the figures: something of theirs could not be made\n");
            }
            SceneMotion::How how;
            how.view = int(e.params[19]), how.cut = e.params[21] != 0.0f, how.whole = e.params[20] != 0.0f, how.back = e.params + 4;
            how.viewport[0] = t.own_x > 0 ? float(t.width) * t.own_x : float(t.pw());
            how.viewport[1] = t.own_y > 0 ? float(t.height) * t.own_y : float(t.ph());
            how.area = t.own_x > 0 ? view.area : gfx::Rect{{std::int32_t(e.x0 * view.scale), std::int32_t(e.y0 * view.scale)}, {std::uint32_t(e.x1 - e.x0) * view.scale, std::uint32_t(e.y1 - e.y0) * view.scale}};
            const gfx::View was = scene_motion_->view();
            motion = scene_motion_->Record(cmd, scene_->casters(), how, GsEffects::SceneBlurDiv(how.area.extent.width));
            if (was && was != scene_motion_->view()) effects_.ForgetView(was);
            blur_waits_ = false;
            scene_->ForgetCasters();
        }
        if (e.id == GsEffectId::kShadows) {
            SceneShadows::Target on;
            on.colour = t.view, on.depth = view.depth_view;
            on.viewport[0] = t.own_x > 0 ? float(t.width) * t.own_x : float(t.pw());
            on.viewport[1] = t.own_y > 0 ? float(t.height) * t.own_y : float(t.ph());
            on.picture[0] = float(t.width), on.picture[1] = float(t.height);
            on.area = t.Pixels(e.x0, e.y0, e.x1, e.y1);
            on.width = t.pw(), on.height = t.ph();
            g_draws += scene_shadows_->Record(cmd, scene_->casters(), on, {e.params[0], e.params[1], e.params[3], e.params[13] != 0.0f, SceneShadows::Camera::From(e.params + 4)});
            if (!blur_waits_) scene_->ForgetCasters();
        } else {
            if (e.id == GsEffectId::kBeams) {
                effects_.Bodies(scene_shadows_ ? &scene_shadows_->bodies() : nullptr);
                if (scene_shadows_) scene_shadows_->ForgetBodies();
            }
            effects_.Record(cmd, e, view, room.get(), motion);
        }
        MemoryBarrier(cmd);                     // (what it wrote, to the draws after: the scene's depth)
        ++g_dispatches;
        g_.Mark(cmd, kProfEffects);
    });
}

void VulkanGsRenderer::SetScaleRule(std::uint32_t fbp_begin, std::uint32_t fbp_end, std::uint32_t max_fbw) {
    if (fbp_begin == rule_begin_ && fbp_end == rule_end_ && max_fbw == rule_max_fbw_) return;
    DropImages();
    rule_begin_ = fbp_begin;
    rule_end_ = fbp_end;
    rule_max_fbw_ = max_fbw;
}

/* An image let go with what is bound for it. (The GPU idle, nothing pending.) */
void VulkanGsRenderer::LetGo(Image& image) {
    if (image.sampled) g_.FreeSet(pool_, image.sampled);
    if (image.storage) g_.FreeSet(storage_pool_, image.storage);
    if (image.depth_sampled) g_.FreeSet(pool_, image.depth_sampled);
    DestroyImage(image);
}

void VulkanGsRenderer::SetTargetPixels(std::uint32_t fbp, std::uint32_t gs_width, std::uint32_t gs_height, std::uint32_t width,
                                       std::uint32_t height) {
    if (!gs_width || !gs_height || !height) width = 0;
    EndWorld();
    std::uint32_t own = OwnOf(fbp);
    if (!own && !width) return;
    if (own) {
        const OwnSize& s = own_sizes_[own - 1];
        if (width && s.gs_width == gs_width && s.gs_height == gs_height && s.width == width && s.height == height) return;
    }
    Flush();
    g_.Submit();
    g_.WaitIdle();
    drawn_ = DrawState{};
    open_target_ = open_depth_ = nullptr;
    feedback_ = nullptr;
    for (auto it = targets_.begin(); it != targets_.end();)
        if (std::get<0>(it->first) == fbp) LetGo(it->second), it = targets_.erase(it);
        else ++it;
    if (own)
        for (auto it = depths_.begin(); it != depths_.end();)
            if (std::get<1>(it->first) >> 16 == own) LetGo(it->second), it = depths_.erase(it);
            else ++it;
    for (auto& [size, copy] : feedbacks_) LetGo(copy);
    feedbacks_.clear();
    effects_.Forget();
    if (!own) {
        for (own = 1; own <= own_sizes_.size() && own_sizes_[own - 1].width; ++own) {}
        if (own > own_sizes_.size()) own_sizes_.push_back({});
    }
    own_sizes_[own - 1] = {fbp, gs_width, gs_height, width, height};
}

/* A world's image let go, and what was made for it: at once with the device idle, else when what was recorded has run. */
void VulkanGsRenderer::DropWorld(std::uint32_t at, bool idle) {
    WorldImage& w = worlds_[at];
    if (!w.image.image) return;
    std::vector<Image> gone{w.image};
    for (auto it = depths_.begin(); it != depths_.end();)
        if (std::get<1>(it->first) >> 16 == kWorldOwn + at) gone.push_back(it->second), it = depths_.erase(it);
        else ++it;
    const std::uint32_t width = w.is.width, height = w.is.height;
    w = WorldImage{};
    auto go = [this, gone, width, height]() mutable {
        for (Image& image : gone) LetGo(image);
        effects_.ForgetSize(width, height);
    };
    if (idle) go();
    else g_.AfterSubmit(go);
}

void VulkanGsRenderer::EmptyDepth(gfx::Commands* cmd, const World& of, const Image& target) {
    const auto depth = depths_.find(Key{of.zbp, target.width | OwnOf(of.fbp) << 16, std::min(target.height, kDepthRows)});
    if (depth == depths_.end() || !depth->second.image) return;             // (made empty)
    Transition(cmd, depth->second, gfx::State::kCopyTo);
    cmd->ClearDepthStencil(depth->second.image, 0.0f, 0);
}

void VulkanGsRenderer::BeginWorld(const World& asked) {
    EndWorld();
    stretched_ = nullptr;
    if (!effects_.ready() || !asked.width || !asked.height || !asked.gs_width || !asked.gs_height) return;
    Flush();
    GsDrawState state;
    state.fbp = asked.fbp, state.fbw = asked.fbw, state.psm = asked.psm;
    state.width = asked.target_width, state.height = asked.target_height;
    Image* t = TargetFor(state);
    if (!t || std::int32_t(asked.width) >= t->Across(std::int32_t(asked.gs_width)) ||
        std::int32_t(asked.height) >= t->Down(std::int32_t(asked.gs_height))) return;
    // Its image: the one of its size, or a new one in the place of the one not used for longest.
    std::uint32_t at = 0;
    const auto fits = [&](const WorldImage& w) {
        return w.image.image && w.image.width == t->width && w.image.height == t->height && w.is.gs_width == asked.gs_width &&
               w.is.gs_height == asked.gs_height && w.is.width == asked.width && w.is.height == asked.height;
    };
    while (at < kWorldImages && !fits(worlds_[at])) ++at;
    if (at == kWorldImages) {
        at = 0;
        for (std::uint32_t i = 1; i < kWorldImages; ++i)
            if (worlds_[i].used < worlds_[at].used) at = i;
        DropWorld(at, false);
        if (effects_.Full()) {
            g_.Submit();
            g_.WaitIdle();
            effects_.Renew();
        }
        WorldImage& w = worlds_[at];
        w.is = asked;
        if (!MakeImage(w.image, t->width, t->height,
                       gfx::kUseColour | gfx::kUseCopyFrom | gfx::kUseCopyTo | gfx::kUseSampled | gfx::kUseStorage,
                       gfx::Format::kRgba8, FineOf(kWorldOwn + at))) {
            w = WorldImage{};               // (no memory for it: the world at the target's own pixels)
            return;
        }
        g_.Record([&](gfx::Commands* cmd) {
            Transition(cmd, w.image, gfx::State::kCopyTo);
            const float zero[4] = {};
            cmd->ClearColour(w.image.image, zero);
            g_.Mark(cmd, kProfClear);
        });
    }
    g_.Record([&](gfx::Commands* cmd) { EndPass(cmd, kEndTarget); });
    WorldImage& w = worlds_[at];
    w.is = asked;
    w.used = ++world_count_;
    std::swap(*t, w.image);
    world_ = int(at);
    world_drawn_ = false;
    // (a game may empty its depth buffer as a picture ends, for the next: that went to the target's own)
    g_.Record([&](gfx::Commands* cmd) { EmptyDepth(cmd, w.is, *t); });
    drawn_ = DrawState{};
    feedback_ = nullptr;
}

double VulkanGsRenderer::MeasurePixel() {
    if (!effects_.ready()) return 0;
    EndWorld();
    Flush();
    constexpr std::uint32_t kWidth = 1920, kHeight = 1080, kTimes = 8;
    const std::uint32_t use = gfx::kUseCopyTo | gfx::kUseSampled | gfx::kUseStorage;
    Image from, to;
    double ns = 0;
    if (MakeImage(from, kWidth / 2, kHeight / 2, use, gfx::Format::kRgba8, Fine()) &&
        MakeImage(to, kWidth, kHeight, use, gfx::Format::kRgba8, Fine())) {
        g_.Submit();
        g_.WaitIdle();
        const std::uint64_t before = g_gpu_ns.load();
        g_.Record([&](gfx::Commands* cmd) {
            const float grey[4] = {0.5f, 0.5f, 0.5f, 0.5f};
            Transition(cmd, from, gfx::State::kCopyTo);
            cmd->ClearColour(from.image, grey);
            Transition(cmd, from, gfx::State::kStorage);
            Transition(cmd, to, gfx::State::kStorage);
            for (std::uint32_t i = 0; i < kTimes; ++i) {
                effects_.Stretch(cmd, from.view, kWidth / 2, kHeight / 2, to.view, kWidth, kHeight, 0.5f);
                MemoryBarrier(cmd);
            }
        });
        g_.Submit();
        g_.WaitIdle();
        ns = double(g_gpu_ns.load() - before) / double(kWidth * kHeight * kTimes);
    }
    LetGo(from);
    LetGo(to);
    drawn_ = DrawState{};
    return ns;
}

void VulkanGsRenderer::EndWorld() {
    if (world_ < 0) return;
    Flush();                                // (its last draws: into its image)
    WorldImage& w = worlds_[world_];
    world_ = -1;
    drawn_ = DrawState{};
    feedback_ = nullptr;
    const auto found = targets_.find(Key{w.is.fbp, w.is.fbw, w.is.psm});
    if (found == targets_.end()) return;
    g_.Record([&](gfx::Commands* cmd) { EndPass(cmd, kEndTarget); });
    std::swap(found->second, w.image);
    Image &to = found->second, &from = w.image;
    if (!to.image || !from.image) return;
    if (!world_drawn_) {
        // (Nothing was drawn into it: what was meant for it went to another target. The target stays as it is - an empty
        // world put over it is a black picture with the game going on behind it.)
        static int told = 0;
        if (told++ < 5) std::fprintf(stderr, "[ps2gpu] a world with nothing drawn into it (FBP %X): left out\n", w.is.fbp);
        return;
    }
    stretched_ = &to;
    g_.Record([&](gfx::Commands* cmd) {
        g_msaa_quiet = true;                // (read, not written: its twin is as good as before)
        Transition(cmd, from, gfx::State::kStorage);
        g_msaa_quiet = false;
        if (to.state == gfx::State::kStorage) {
            ++g_barriers;
            cmd->Barrier(gfx::Scope::kAll, gfx::Scope::kCompute);
        }
        Transition(cmd, to, gfx::State::kStorage);
        effects_.Stretch(cmd, from.view, w.is.width, w.is.height, to.view, std::uint32_t(to.Across(std::int32_t(w.is.gs_width))),
                         std::uint32_t(to.Down(std::int32_t(w.is.gs_height))), w.is.sharpness);
        MemoryBarrier(cmd);
        ++g_dispatches;
        // (the target's own depth buffer: an earlier picture's. Empty: what is drawn over the world is before it)
        EmptyDepth(cmd, w.is, to);
        g_.Mark(cmd, kProfEffects);
    });
}

void VulkanGsRenderer::CopyTarget(const TargetCopy& c) {
    Flush();
    const auto from = targets_.find(Key{c.from_fbp, c.from_fbw, c.from_psm});
    if (from == targets_.end()) return;
    GsDrawState state;
    state.fbp = c.to_fbp, state.fbw = c.to_fbw, state.psm = c.to_psm;
    state.width = from->second.width, state.height = from->second.height;
    Image* to = TargetFor(state);
    if (!to || to == &from->second || c.x >= to->pw() || c.y >= to->ph()) return;
    const gfx::Rect area{{0, 0}, {std::min({c.width, from->second.pw(), to->pw() - c.x}), std::min({c.height, from->second.ph(), to->ph() - c.y})}};
    if (!area.extent.width || !area.extent.height) return;
    g_.Record([&](gfx::Commands* cmd) {
        Transition(cmd, from->second, gfx::State::kCopyFrom);
        Transition(cmd, *to, gfx::State::kCopyTo);
        cmd->CopyImage(from->second.image, to->image, area, gfx::Offset{std::int32_t(c.x), std::int32_t(c.y)});
        g_.Mark(cmd, kProfFeedback);
    });
}

void VulkanGsRenderer::SetScale(std::uint32_t scale) {
    scale = std::min(std::max(1u, scale), kMaxScale);
    if (scale == scale_) return;
    DropImages();
    scale_ = scale;
}

void VulkanGsRenderer::DropImages() {
    // Every target, depth buffer and feedback copy goes (the caller has had
    // what the GPU drew written to its local memory first); they come back
    // at the new size, from memory, as they are next asked for. The linear
    // buffer holds an image's own pixels: it grows with the scale.
    EndWorld();
    Flush();
    g_.Submit();
    g_.WaitIdle();
    drawn_ = DrawState{};
    open_target_ = open_depth_ = nullptr;
    feedback_ = nullptr;
    for (auto& [key, t] : targets_) LetGo(t);
    for (auto& [key, d] : depths_) LetGo(d);
    for (auto& [size, copy] : feedbacks_) LetGo(copy);
    targets_.clear();
    depths_.clear();
    for (std::uint32_t i = 0; i < kWorldImages; ++i) DropWorld(i, true);
    stretched_ = nullptr;
    feedbacks_.clear();
    effects_.Forget();
}


void VulkanGsRenderer::OpenPipelineCache() {
    // What a last run left (taken if it is this device's own).
    std::vector<char> data;
    if (!g_pipeline_cache_dir.empty()) {
        std::ifstream in(CacheFile("gpu_pipeline_cache.bin"), std::ios::binary);
        if (in) data.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    cache_ = g_.MakePipelineCache(data.data(), data.size());
    cache_saved_ = std::chrono::steady_clock::now();
}

gfx::Set VulkanGsRenderer::SampledSet(Image& image) {
    if (image.sampled) return image.sampled;
    if (!image.view) return nullptr;             // (no image made: no set of nothing)
    if (!(image.sampled = g_.MakeSet(pool_, set_layout_))) return nullptr;
    WriteTextureSet(image.sampled, samplers_[3], image);
    return image.sampled;
}

/* A set of set_layout_: the image with its sampler, and its words (the
   blank texture's for an image without: a texture pack's compressed one). */
void VulkanGsRenderer::WriteTextureSet(gfx::Set set, gfx::Sampler sampler, const Image& image) {
    const gfx::View words = image.words ? image.words : blank_.image.words;
    const gfx::SetWrite writes[2] = {gfx::SetWrite::Sampled(0, sampler, image.view),
                                     gfx::SetWrite::Sampled(1, samplers_[3], words)};
    g_.WriteSet(set, writes, words ? 2 : 1);
}

/* The cache and the keys, written when new pipelines came, at most every
   five seconds, by a thread of their own; a run ends by being ended
   (TerminateProcess), not by a destructor, so this is where they are kept. */
void VulkanGsRenderer::SavePipelineCache() {
    // (the own renderer's pipelines are made through it too)
    if (const std::size_t made = g_scene_pipelines_done.load(std::memory_order_relaxed); made != scene_pipelines_kept_) scene_pipelines_kept_ = made, cache_dirty_ = true;
    if (!cache_dirty_ || !cache_ || g_pipeline_cache_dir.empty() || cache_saving_.load()) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - cache_saved_ < std::chrono::seconds(5)) return;
    cache_saved_ = now;
    cache_dirty_ = false;
    std::string keys;
    for (std::uint32_t key : known_keys_) {
        char text[12];
        std::snprintf(text, sizeof text, "%08X\n", unsigned(key));
        keys += text;
    }
    std::string baked;
    for (std::uint64_t id : known_baked_) {
        char text[20];
        std::snprintf(text, sizeof text, "%016llX\n", static_cast<unsigned long long>(id));
        baked += text;
    }
    cache_saving_ = true;
    std::thread([this, cache = cache_, keys = std::move(keys), baked = std::move(baked)] {
        const std::vector<char> data = g_.PipelineCacheData(cache);
        // Each written beside, then put in place: a run ended halfway leaves
        // the last whole one.
        auto write = [](const std::string& path, const char* bytes, std::size_t count) {
            PutWhole(path, bytes, count);
        };
        if (!data.empty()) write(CacheFile("gpu_pipeline_cache.bin"), data.data(), data.size());
        if (!keys.empty()) write(CacheFile("gpu_pipelines.txt"), keys.data(), keys.size());
        if (!baked.empty()) write(CacheFile("gpu_pipelines_baked.txt"), baked.data(), baked.size());
        cache_saving_ = false;
    }).detach();
}

gfx::Set VulkanGsRenderer::SetFor(Texture& texture, int sampler) {
    gfx::Set& set = texture.sets[sampler];
    if (set) return set;
    if (!texture.image.view) return nullptr;     // (no image made: no set of nothing)
    if (!(set = g_.MakeSet(pool_, set_layout_))) return nullptr;
    WriteTextureSet(set, samplers_[sampler], texture.image);
    return set;
}

void VulkanGsRenderer::Fill(Texture& texture, const std::uint32_t* pixels) {
    Image& t = texture.image;
    const std::uint64_t bytes = std::uint64_t(t.width) * t.height * 4;
    gfx::Buffer buffer = nullptr;
    std::uint64_t offset = 0;
    void* mapped = Staging(bytes, &buffer, &offset);
    if (!mapped) return;
    std::memcpy(mapped, pixels, bytes);
    g_.Record([&](gfx::Commands* cmd) {
        Transition(cmd, t, gfx::State::kCopyTo);
        gfx::BufferImageCopy copy{};
        copy.offset = offset;
        copy.width = t.width;
        copy.height = t.height;
        cmd->CopyToImage(buffer, t.image, &copy, 1);
        g_.Mark(cmd, kProfUpload);
        Transition(cmd, t, gfx::State::kSampled);
    });
}

void VulkanGsRenderer::UploadTexture(std::uint64_t key, const std::uint32_t* pixels, std::uint32_t width,
                                     std::uint32_t height) {
    Flush();                        // what is pending may sample the old contents
    Texture* texture = TextureImage(key, width, height);
    if (!texture) return;
    texture->replacement = 0;
    const render_census::Timed timed(render_census::kRenderer, render_census::kUploads);
    std::uint32_t all = ~0u;
    for (std::uint64_t i = 0, n = std::uint64_t(width) * height; i < n; ++i) all &= pixels[i];
    texture->solid = all >> 31;
    Fill(*texture, pixels);
    render_census::Texture(key, pixels, std::uint64_t(width) * height);
}

/* An image with its levels one after another in `data`; `size`: what they take of it. No image: false, `made` as it was. */
bool VulkanGsRenderer::LevelledTexture(std::uint32_t format, std::uint32_t width, std::uint32_t height, std::uint32_t levels,
                                       const std::uint8_t* data, std::size_t bytes, Texture* made, std::uint64_t* size_made) {
    static const gfx::Format kFormats[] = {gfx::Format::kRgba8, gfx::Format::kBc1, gfx::Format::kBc2,
                                           gfx::Format::kBc3, gfx::Format::kBc7};
    if (format > 4 || (format != 0 && !g_.caps().bc) || width == 0 || height == 0) return false;
    levels = std::min(8u, std::max(1u, levels));
    // Each level's place in `data`.
    std::vector<gfx::BufferImageCopy> copies;
    std::uint64_t at = 0;
    for (std::uint32_t n = 0; n < levels; ++n) {
        const std::uint32_t w = std::max(1u, width >> n), h = std::max(1u, height >> n);
        const std::uint64_t size = format == 0 ? std::uint64_t(w) * h * 4
                                              : std::uint64_t((w + 3) / 4) * ((h + 3) / 4) * (format == 1 ? 8 : 16);
        if (at + size > bytes) break;
        gfx::BufferImageCopy copy{};
        copy.offset = at;
        copy.level = n;
        copy.width = w;
        copy.height = h;
        copies.push_back(copy);
        at += size;
    }
    if (copies.empty()) return false;
    Texture texture;
    if (!MakeImage(texture.image, width, height, gfx::kUseSampled | gfx::kUseCopyTo,
                   kFormats[format], 1, std::uint32_t(copies.size()))) {
        DestroyTexture(texture);
        return false;
    }
    gfx::Buffer buffer = nullptr;
    std::uint64_t offset = 0;
    void* mapped = Staging(at, &buffer, &offset);
    if (!mapped) {
        DestroyTexture(texture);
        return false;
    }
    std::memcpy(mapped, data, std::size_t(at));
    for (gfx::BufferImageCopy& copy : copies) copy.offset += offset;
    Image& t = texture.image;
    g_.Record([&](gfx::Commands* cmd) {
        Transition(cmd, t, gfx::State::kCopyTo);
        cmd->CopyToImage(buffer, t.image, copies.data(), std::uint32_t(copies.size()));
        g_.Mark(cmd, kProfUpload);
        Transition(cmd, t, gfx::State::kSampled);
    });
    texture.replaced = 0x100u | (std::uint32_t(copies.size()) - 1) << 9;
    texture.bytes = at;
    *made = texture, *size_made = at;
    return true;
}

bool VulkanGsRenderer::UploadReplacement(std::uint64_t id, std::uint32_t format, std::uint32_t width,
                                         std::uint32_t height, std::uint32_t levels, const std::uint8_t* data,
                                         std::size_t bytes) {
    // (one that cannot be made at all - the format, or not even its first level there - leaves the one before it)
    if (format > 4 || (format != 0 && !g_.caps().bc) || width == 0 || height == 0) return false;
    if (bytes < (format == 0 ? std::uint64_t(width) * height * 4 : std::uint64_t((width + 3) / 4) * ((height + 3) / 4) * (format == 1 ? 8 : 16)))
        return false;
    Flush();
    auto old = replacements_.find(id);
    if (old != replacements_.end()) {
        replacement_bytes_ -= old->second.bytes;
        DestroyTexture(old->second);
        replacements_.erase(old);
        Resident(id, false);
    }
    Texture texture;
    std::uint64_t at = 0;
    if (!LevelledTexture(format, width, height, levels, data, bytes, &texture, &at)) return false;
    texture.last_used = frame_;
    replacement_bytes_ += at;
    replacements_[id] = texture;
    Resident(id, true);
    return true;
}

void VulkanGsRenderer::UploadTextureLevels(std::uint64_t key, std::uint32_t width, std::uint32_t height, std::uint32_t levels,
                                           const std::uint8_t* data, std::size_t bytes) {
    Texture texture;
    std::uint64_t at = 0;
    LetGoLevels(key);
    if (LevelledTexture(0, width, height, levels, data, bytes, &texture, &at)) levelled_[key] = texture;
}

void VulkanGsRenderer::LetGoLevels(std::uint64_t key) {
    const auto found = levelled_.find(key);
    if (found == levelled_.end()) return;
    Flush();
    DestroyTexture(found->second);
    levelled_.erase(found);
}

void VulkanGsRenderer::EvictReplacements() {
    const std::uint64_t budget = ReplacementBudget();
    if (replacement_bytes_ <= budget) return;
    // The longest undrawn first, down to three quarters of the budget; none
    // drawn this frame or the one before.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> by_age;     // last_used, id
    for (const auto& [id, texture] : replacements_) by_age.emplace_back(texture.last_used, id);
    std::sort(by_age.begin(), by_age.end());
    for (const auto& [used, id] : by_age) {
        if (replacement_bytes_ <= budget / 4 * 3 || used + 2 > frame_) break;
        auto found = replacements_.find(id);
        replacement_bytes_ -= found->second.bytes;
        DestroyTexture(found->second);
        replacements_.erase(found);
        Resident(id, false);
    }
}

void VulkanGsRenderer::DestroyTexture(Texture texture) {
    // Recorded draws may still sample it: it goes after they have run.
    g_.AfterSubmit([this, texture]() mutable {
        for (gfx::Set& set : texture.sets)
            if (set) g_.FreeSet(pool_, set);
        if (texture.image.storage) g_.FreeSet(texture_storage_pool_, texture.image.storage);
        g_.Destroy(texture.image.view);
        g_.Destroy(texture.image.words);
        g_.Destroy(texture.image.image);
    });
}

Texture* VulkanGsRenderer::TextureImage(std::uint64_t key, std::uint32_t width, std::uint32_t height) {
    Texture& texture = textures_[key];
    texture.solid = false;
    // (Or none made of it yet: its memory was not to be had - asked for again.)
    if (texture.image.width != width || texture.image.height != height || !texture.image.view) {
        if (texture.image.image) g_.Submit("a texture resized");   // recorded draws may still sample it
        for (gfx::Set& set : texture.sets)
            if (set) {
                g_.FreeSet(pool_, set);
                set = nullptr;
            }
        if (texture.image.storage) g_.FreeSet(texture_storage_pool_, texture.image.storage);
        texture.image.storage = nullptr;
        DestroyImage(texture.image);
        auto pooled = texture_pool_.find(std::uint64_t(width) << 32 | height);
        if (pooled != texture_pool_.end() && !pooled->second.empty()) {
            texture = pooled->second.back();
            pooled->second.pop_back();
            --pooled_textures_;
            texture.solid = false;
            pooled_bytes_ -= std::min(pooled_bytes_, SpareBytes(texture));
            return &texture;
        }
        if (!MakeImage(texture.image, width, height,
                       gfx::kUseSampled | gfx::kUseCopyTo | gfx::kUseCopyFrom |
                           (decode_image_pipeline_ ? gfx::kUseStorage : 0)))
            return nullptr;
    }
    return &texture;
}

void VulkanGsRenderer::ReleaseTexture(std::uint64_t key) {
    LetGoLevels(key);
    surfaces_.erase(key);
    auto found = textures_.find(key);
    if (found == textures_.end()) return;
    Flush();
    Texture texture = found->second;
    textures_.erase(found);
    RetireTexture(texture);
}

void VulkanGsRenderer::RetireTexture(Texture texture) {
    texture.replacement = 0;
    // Recorded draws may still sample it: it goes after they have run - into
    // the pool, or away.
    if (texture.image.image && pooled_textures_ < kPooledTextures && pooled_bytes_ + SpareBytes(texture) <= TextureBudget() / 4) {
        ++pooled_textures_;
        pooled_bytes_ += SpareBytes(texture);
        g_.AfterSubmit([this, texture] {
            texture_pool_[std::uint64_t(texture.image.width) << 32 | texture.image.height].push_back(texture);
        });
        return;
    }
    g_.AfterSubmit([this, texture]() mutable {
        for (gfx::Set& set : texture.sets)
            if (set) g_.FreeSet(pool_, set);
        if (texture.image.storage) g_.FreeSet(texture_storage_pool_, texture.image.storage);
        g_.Destroy(texture.image.view);
        g_.Destroy(texture.image.words);
        g_.Destroy(texture.image.image);
    });
}

Image* VulkanGsRenderer::TargetFor(const GsDrawState& state) {
    Image& t = targets_[Key{state.fbp, state.fbw, state.psm}];
    if (t.image) return &t;
    const std::uint32_t own = OwnOf(state.fbp);
    if (!MakeImage(t, state.width, state.height,
                   gfx::kUseColour | gfx::kUseCopyFrom |
                       gfx::kUseCopyTo | gfx::kUseSampled | gfx::kUseStorage,
                   gfx::Format::kRgba8, own ? FineOf(own) : Fine(ScaleOf(state.width, state.fbp)))) {
        // (None: what asked goes without - a draw dropped, not one into an image half made. Asked again next time.)
        targets_.erase(Key{state.fbp, state.fbw, state.psm});
        static int told = 0;
        if (told++ < 5)
            std::fprintf(stderr, "[ps2gpu] no target of %ux%u made (FBP %X): what draws into it dropped\n",
                         state.width, state.height, state.fbp);
        return nullptr;
    }
    // Local memory starts as zeros.
    g_.Record([&](gfx::Commands* cmd) {
        Transition(cmd, t, gfx::State::kCopyTo);
        const float zero[4] = {};
        cmd->ClearColour(t.image, zero);
        g_.Mark(cmd, kProfClear);
    });
    return &t;
}

/* A target's copy, read by a batch drawing into it (its texture, or the blend's in the shader): an image of the
   target's own size in pixels - by its GS size alone, two targets of a size drawn at different scales shared one,
   and the larger's copy went past the smaller's image (into the images beside it). None made: null. */
Image* VulkanGsRenderer::FeedbackFor(const Image& t) {
    Image& copy = feedbacks_[{t.pw(), t.ph()}];
    if (copy.image) return &copy;
    if (!MakeImage(copy, t.width, t.height, gfx::kUseSampled | gfx::kUseCopyTo,
                   gfx::Format::kRgba8, t.fine())) {
        feedbacks_.erase({t.pw(), t.ph()});
        return nullptr;
    }
    return &copy;
}

Image* VulkanGsRenderer::DepthFor(std::uint32_t key, std::uint32_t width, std::uint32_t height, std::uint32_t own) {
    const Key place{key, width | own << 16, height};
    Image& d = depths_[place];
    if (d.image) return &d;
    if (!MakeImage(d, width, height,
                   gfx::kUseDepth | gfx::kUseCopyTo |
                       gfx::kUseCopyFrom | gfx::kUseSampled,
                   kDepthFormat, own ? FineOf(own) : Fine(ScaleOf(width, key & 0xFFFFu)))) {
        depths_.erase(place);
        static int told = 0;
        if (told++ < 5)
            std::fprintf(stderr, "[ps2gpu] no depth buffer of %ux%u made: what draws with it dropped\n", width, height);
        return nullptr;
    }
    // Local memory starts as zeros: the farthest Z.
    g_.Record([&](gfx::Commands* cmd) {
        Transition(cmd, d, gfx::State::kCopyTo);
        cmd->ClearDepthStencil(d.image, 0.0f, 0);
        g_.Mark(cmd, kProfClear);
    });
    return &d;
}

/* The batch, one of a clear's state (Flush), is one colour and one Z over all its scissor lets it reach - `area`, in the
   target's own pixels: what it writes, as a pass's clear. Its triangles: rectangles of two, as sprites come (each three corners of the same box), laid side by side or
   one, that cover the area by its size - none over another. */
bool VulkanGsRenderer::ClearsAll(const PackedVertex* v, std::size_t count, const Image& t, gfx::Rect* area, gfx::ClearValue* colour, gfx::ClearValue* z) {
    if (!count || count % 6 || count > 6 * 64) return false;
    const std::int32_t left = std::max(0, state_.scissor_x0), top = std::max(0, state_.scissor_y0);
    const std::int32_t right = std::min(std::int32_t(t.width), state_.scissor_x1 + 1), bottom = std::min(std::int32_t(t.height), state_.scissor_y1 + 1);
    if (left >= right || top >= bottom) return false;
    const std::int32_t k = std::int32_t(t.scale);
    *area = t.Pixels(left, top, right, bottom);
    float reached = float(left);            // (the area covered from the left by whole columns, or all by one)
    for (std::size_t i = 0; i < count; i += 6) {
        float x0 = v[i].x, x1 = x0, y0 = v[i].y, y1 = y0;
        for (std::size_t k = 0; k < 6; ++k) {
            const PackedVertex& p = v[i + k];
            if (p.r != v[0].r || p.g != v[0].g || p.b != v[0].b || p.a != v[0].a || p.z != v[0].z) return false;
            x0 = std::min(x0, p.x), x1 = std::max(x1, p.x), y0 = std::min(y0, p.y), y1 = std::max(y1, p.y);
        }
        std::uint32_t corners[2] = {};
        for (std::size_t k = 0; k < 6; ++k) {
            const PackedVertex& p = v[i + k];
            if ((p.x != x0 && p.x != x1) || (p.y != y0 && p.y != y1)) return false;
            corners[k / 3] |= 1u << ((p.x == x1 ? 1 : 0) + (p.y == y1 ? 2 : 0));
        }
        // (two halves of one box: three corners each, and all four between them, the diagonal shared)
        const std::uint32_t both = corners[0] & corners[1];
        if ((corners[0] | corners[1]) != 0xFu || (both != 0x9u && both != 0x6u)) return false;
        // (the first row and column of a larger picture: gs.vert's reach, or a rectangle from before 0)
        const float edge = k > 1 && !GpuEdgeReach() ? -0.5f : 0.0f;
        if (y0 > float(top) + (top ? -0.5f : edge) || y1 < float(bottom) || x0 > (i ? reached : float(left) + (left ? -0.5f : edge))) return false;
        reached = std::max(reached, x1);
    }
    if (reached < float(right)) return false;
    std::uint8_t c[3] = {v[0].r, v[0].g, v[0].b};
    for (int k = 0; k < 3; ++k) colour->colour[k] = float(Is16Bit(state_.psm) ? c[k] & 0xF8 : c[k]) / 255.0f;
    colour->colour[3] = float(v[0].a) / 255.0f;
    z->depth = DepthOfZ(v[0].z);
    return true;
}

/* A pass into `t` and `depth` (or their twins) begun, none being open: what they hold kept - but where the draw it is for,
   which waits in pending_, only clears it all (`clears_colour`, `clears_depth`): then the pass's own clear does that,
   `cleared` and `depth_cleared` saying what of it is done. */
void VulkanGsRenderer::OpenPass(gfx::Commands* cmd, Image* t, Image* depth, bool msaa, bool clears_colour, bool clears_depth,
                                bool* was_cleared, bool* depth_was_cleared) {
    bool cleared = false, depth_cleared = false;
    if (msaa && (t->msaa_stale || depth->msaa_stale)) ExpandTwins(cmd, *t, *depth);
    if (!msaa) {
        // (drawn into the image itself: its twin, if it has one, no longer the same)
        if (t->msaa) t->msaa_stale = true;
        if (depth->msaa) depth->msaa_stale = true;
    }
    g_msaa_quiet = msaa;
    if (msaa) {
        Transition(cmd, *t->msaa, gfx::State::kColourTarget);
        Transition(cmd, *depth->msaa, gfx::State::kDepthTarget);
    }
    Transition(cmd, *t, gfx::State::kColourTarget);
    gfx::Attachment colour;
    colour.view = t->view;
    Transition(cmd, *depth, gfx::State::kDepthTarget);
    gfx::Attachment z;
    z.view = depth->view;
    g_msaa_quiet = false;
    if (msaa) {
        // (the twins drawn into, resolved into the images as the pass ends: the colour averaged, the depth
        // and stencil sample 0's)
        colour.view = t->msaa->view;
        colour.resolve = t->view;
        z.view = depth->msaa->view;
        z.resolve = depth->view;
    }
    gfx::Pass pass;
    pass.area = {{0, 0}, {std::min(t->pw(), depth->pw()), std::min(t->ph(), depth->ph())}};
    pass.whole = pass.area.extent;
    pass.colour = &colour;
    pass.depth = pass.stencil = &z;
    pass_limit_ = pass.area = Within(pass);   // (a deferred pass's draws too, before it is begun)
    gfx::Rect area{};
    gfx::ClearValue clear_colour{}, clear_z{};
    open_cut_ = false;
    if ((clears_colour || clears_depth) && !msaa && (scene_clears_ ? ClearsAll(scene_clear_.data(), scene_clear_.size(), *t, &area, &clear_colour, &clear_z)
                                                                   : ClearsAll(pending_.data(), pending_.size(), *t, &area, &clear_colour, &clear_z))) {
        // (where a pass clears its images whole, as on Direct3D 11: a pass's own buffer, of use only where it is cleared, or all of one)
        area = Clip(area, pass.area);
        const bool all = std::memcmp(&area, &pass.area, sizeof area) == 0;
        if (area.extent.width && area.extent.height && (all || !g_.caps().clears_whole_images || (state_.fbp >= 512 && !clears_depth))) {
            cleared = clears_colour, depth_cleared = clears_depth;
            if (cleared) colour.load = gfx::Load::kClear, colour.clear = clear_colour;
            // (the stencil with it, to 0: the destination alpha test sets it anew where it is used)
            if (depth_cleared) z.load = gfx::Load::kClear, z.clear = clear_z;
            pass_limit_ = pass.area = area;
            open_cut_ = !all;
            ++g_pass_clears;
        }
    }
    ++g_passes;
    if (defer_passes_)
        pass_cmd_ = g_.BeginSecondary();
    if (pass_cmd_) {
        pass_colour_ = colour;
        pass_z_ = z;
        pass_area_ = pass.area;
        pass_x0_ = pass_y0_ = INT32_MAX;
        pass_x1_ = pass_y1_ = INT32_MIN;
        pass_drew_ = pass_depth_read_ = pass_depth_written_ = false;
        if (cleared || depth_cleared) {
            // (its images' whole as before; the area the clear's, which no draw after it goes past - open_cut_)
            pass_area_ = {{0, 0}, {std::min(t->pw(), depth->pw()), std::min(t->ph(), depth->ph())}};
            pass_x0_ = area.offset.x, pass_y0_ = area.offset.y;
            pass_x1_ = area.offset.x + std::int32_t(area.extent.width), pass_y1_ = area.offset.y + std::int32_t(area.extent.height);
            pass_drew_ = true, pass_depth_written_ = depth_cleared;
        }
        pass_sampled_.clear();
        drawn_ = DrawState{};           // (a secondary inherits no state)
    } else {
        BeginPass(cmd, pass);
        g_.Mark(cmd, kProfPassBegin);
    }
    open_target_ = t;
    open_depth_ = depth;
    open_msaa_ = msaa;
    *was_cleared = cleared, *depth_was_cleared = depth_cleared;
}

FlatEdges::Drawn VulkanGsRenderer::EdgesOf(const GsDrawState& state) const {
    FlatEdges::Drawn d;
    d.sprite = state.sprite;
    d.quads = Larger() && state.textured && !state.sprite && !state.texture_target;
    if (!d.sprite && !d.quads) return d;
    d.bilinear = state.bilinear;
    d.width = float(state.tw ? state.tw : 2048), d.height = float(state.th ? state.th : 2048);
    const std::uint32_t own = OwnOf(state.fbp);
    if (own) {
        const Fine fine = FineOf(own);
        d.own_size = true, d.across = fine.x, d.down = fine.y;
    } else {
        d.across = d.down = float(scale_);
        d.whole = scale_ > 1 && !state.texture_target && GpuWholeSprites();
    }
    return d;
}

// ------------------------------------------------- the own renderer beside this one (scene_renderer.h)

bool VulkanGsRenderer::StartScene() {
    if (scene_) return true;
    // PS2HOST_TEST_SCENE=start: it cannot be started; =again: not a second time (a device lost).
    static const std::string fails = std::getenv("PS2HOST_TEST_SCENE") ? std::getenv("PS2HOST_TEST_SCENE") : "";
    static bool before = false;
    if (fails == "start" || (fails == "again" && before)) return false;
    before = true;
    const gfx::Set blank = SetFor(blank_, 7);
    auto scene = std::make_unique<SceneRenderer>(g_, set_layout_);
    if (!blank || !scene->Init(cache_, blank)) return false;
    scene_ = std::move(scene);
    scene_->SetSamples(msaa_samples_);
    return true;
}

void VulkanGsRenderer::ReleaseSceneMesh(std::uint64_t key) {
    if (!scene_) return;
    FlushScene();
    scene_->ReleaseMesh(key);
}

/* The own renderer's next draw is for this picture: what waits for another, or was drawn by this one, first. */
bool VulkanGsRenderer::SceneInto(const GsDrawState& state, bool reads) {
    if (scene_->Empty()) {
        Flush();                            // (what was drawn before it, first)
    } else if (state.fbp != scene_state_.fbp || state.fbw != scene_state_.fbw || state.psm != scene_state_.psm ||
               state.width != scene_state_.width || state.height != scene_state_.height || state.depth != scene_state_.depth ||
               state.zbp != scene_state_.zbp || state.scissor_x0 != scene_state_.scissor_x0 ||
               state.scissor_x1 != scene_state_.scissor_x1 || state.scissor_y0 != scene_state_.scissor_y0 ||
               state.scissor_y1 != scene_state_.scissor_y1 || scene_->Waiting() >= 1024 || reads || scene_->Reading() || scene_source_) {
        FlushScene();
    }
    if (scene_->Empty()) {
        scene_state_ = state;
        scene_picture_ = TargetFor(scene_state_);
        if (!scene_picture_) return false;
    }
    return true;
}

/* What it samples, and how: the image under the state's key, or the finer one in its place. False: there is none. */
bool VulkanGsRenderer::SceneImage(const GsDrawState& state, bool lit, scene::Material* material, SceneRenderer::Images* given, bool* finer) {
    SceneRenderer::Images& images = *given;
    scene::Material& m = *material;
    images.opaque = 128.0f / 255.0f;        // (this renderer's images: the console's alpha)
    if (m.textured) {
        auto found = textures_.find(state.texture);
        Texture* texture = found == textures_.end() ? nullptr : &found->second;
        Texture* detail = nullptr;
        if (texture && texture->replacement) {
            const std::uint64_t id = texture->replacement;
            auto replacement = replacements_.find(id);
            if (replacement != replacements_.end()) texture = &replacement->second, texture->last_used = frame_;
            if (lit) {
                auto material = materials_.find(id);
                auto with = material == materials_.end() ? replacements_.end() : replacements_.find(material->second);
                if (with != replacements_.end()) detail = &with->second, detail->last_used = frame_;
            }
        }
        if (const auto surface = detail ? surfaces_.end() : surfaces_.find(state.texture); surface != surfaces_.end())
            if (const auto with = replacements_.find(surface->second.id); with != replacements_.end()) {
                with->second.last_used = frame_;
                if (lit) detail = &with->second, images.kind = surface->second.kind;
            }
        if (state.mip && texture && !(texture->replaced & 0x100u))
            if (const auto levels = levelled_.find(state.texture); levels != levelled_.end()) {
                images.least_alpha = texture->solid ? 128 : 0;
                texture = &levels->second;
            }
        if (!texture || !texture->image.view) return false;
        const int clamps = (m.clamp_x ? 2 : 0) | (m.clamp_y ? 1 : 0);
        int sampler = 4 | clamps;
        *finer = (texture->replaced & 0x100u) != 0;
        if (state.mip && (texture->replaced & 0x100u) && levelled_.count(state.texture) &&
            texture == &levelled_[state.texture]) {
            m.filter = scene::Filter::kTaps;
            m.anisotropy = std::uint8_t(1u << std::min((state.tag >> 8) & 7u, 4u));
            sampler = 8 + clamps * 5;
        } else if (texture->replaced & 0x100u) {
            // (one with levels of its own, filtered by the GPU: the player's filter, or the game's own)
            const std::uint32_t chosen = (state.tag >> 11) & 3u;
            m.filter = chosen == 1u || (!chosen && !state.bilinear) ? scene::Filter::kNearest
                       : chosen == 2u ? scene::Filter::kBilinear : scene::Filter::kTrilinear;
            sampler = 8 + clamps * 5 + (chosen == 3u ? int(std::min((state.tag >> 8) & 7u, 4u)) : 0);
        } else {
            m.filter = state.bilinear ? scene::Filter::kGame : scene::Filter::kNearest;
            if (texture->solid) images.least_alpha = 128;
        }
        images.width = state.tw, images.height = state.th;
        images.image = SetFor(*texture, sampler);
        if (detail) images.detail = SetFor(*detail, 8 + clamps * 5 + (((state.tag >> 11) & 3u) == 3u ? int(std::min((state.tag >> 8) & 7u, 4u)) : 0));
        if (defer_passes_) {
            scene_sampled_.push_back(texture->image.image);
            if (detail) scene_sampled_.push_back(detail->image.image);
        }
    }
    return true;
}

void VulkanGsRenderer::DrawScene(const GsDrawState& state, const scene::Draw& given, const scene::Extra& extra) {
    if (!scene_ || !scene_->HasMesh(given.mesh)) return;
    const bool reads = scene::Reads(given.material);
    if (!SceneInto(state, reads)) return;
    const render_census::Timed timed(render_census::kRenderer, state.part);
    scene::Draw draw = given;
    scene::Material& m = draw.material;
    SceneRenderer::Images images;
    bool finer = false;
    if (!SceneImage(state, draw.thing.lit == scene::Thing::kPixels, &m, &images, &finer)) return;
    if (reads) {
        Image* copy = FeedbackFor(*scene_picture_);
        if (!copy) return;
        images.under = SampledSet(*copy);
        under_[0] = 0, under_[1] = 0, under_[2] = int(scene_picture_->width) - 1, under_[3] = int(scene_picture_->height) - 1;
    }
    if (m.soft > 0.0f) images.behind = SceneDepthSet();
    flat_before_ = false;
    scene_->Add(draw, extra, images, float(scene_picture_->width), float(scene_picture_->height));
    if (std::FILE* list = DrawList())
        std::fprintf(list, "S %016llX %llX %d %u %u %d %d %d %d %d\n", static_cast<unsigned long long>(draw.mesh),
                     static_cast<unsigned long long>(m.textured ? state.texture : 0), int(m.blend), unsigned(m.alpha_least),
                     unsigned(m.alpha_most), int(m.depth), int(m.depth_write), int(m.fogged), int(m.textured && m.clamp_x),
                     int(m.textured && m.clamp_y));
}

void VulkanGsRenderer::DrawSceneFlat(const GsDrawState& state, const scene::Flat& given, const GsVertex* v, std::size_t count) {
    if (!scene_ || count < 3) return;
    const bool waiting = !scene_->Empty();
    const bool reads = scene::Reads(given.material), other = given.material.textured && state.texture_target;
    if (!SceneInto(state, reads || other)) return;
    const render_census::Timed timed(render_census::kRenderer, state.part);
    // (its neighbours are those drawn with it: the same image the same way, nothing between)
    if (!waiting || scene_->Empty() || !flat_before_ || !SameBatch(state, flat_state_)) flat_edges_.Clear();
    flat_before_ = true, flat_state_ = state;
    scene::Flat flat = given;
    SceneRenderer::Images images;
    bool finer = false;
    Image* source = nullptr;
    if (flat.material.textured && state.texture_target) {
        // (a picture drawn before, in its own pixels)
        const auto found = targets_.find(Key{state.tex_fbp, state.tex_fbw, state.tex_target_psm});
        if (found == targets_.end() || &found->second == scene_picture_) return;
        source = &found->second;
        images.image = SampledSet(*source);
        images.opaque = 128.0f / 255.0f;
        const float x = float(source->pw()) / float(source->width), y = float(source->ph()) / float(source->height);
        images.width = float(state.tw) * x, images.height = float(state.th) * y;
        flat.material.filter = state.bilinear ? scene::Filter::kGame : scene::Filter::kNearest;
        flat.material.clamp_x = flat.material.clamp_y = true;
        flat.low[0] = flat.low[1] = 0;
        flat.high[0] = std::uint16_t(source->pw() - 1), flat.high[1] = std::uint16_t(source->ph() - 1);
        if (defer_passes_) scene_sampled_.push_back(source->image);
    } else if (!SceneImage(state, false, &flat.material, &images, &finer)) {
        return;
    }
    if (reads) {
        Image* copy = FeedbackFor(*scene_picture_);
        if (!copy) return;
        images.under = SampledSet(*copy);
        float low[2] = {v[0].x, v[0].y}, high[2] = {v[0].x, v[0].y};
        for (std::size_t i = 1; i < count; ++i)
            low[0] = std::min(low[0], v[i].x), low[1] = std::min(low[1], v[i].y), high[0] = std::max(high[0], v[i].x), high[1] = std::max(high[1], v[i].y);
        const int most[2] = {int(scene_picture_->width) - 1, int(scene_picture_->height) - 1};
        for (int l = 0; l < 2; ++l)
            under_[l] = int(std::clamp(std::floor(low[l]), 0.0f, float(most[l]))), under_[2 + l] = int(std::clamp(std::ceil(high[l]), 0.0f, float(most[l])));
    }
    float range[4] = {-1e9f, -1e9f, 1e9f, 1e9f};
    flat_edges_.Of(EdgesOf(state), v, count, scene_->Flats(), range, [this](std::size_t at) { return scene_->Kept(at); });
    scene::FlatVertex made[6];
    for (std::size_t at = 0; at + 2 < count; at += 6) {
        const std::size_t n = std::min<std::size_t>(count - at, 6) / 3 * 3;
        for (std::size_t i = 0; i < n; ++i) {
            const GsVertex& p = v[at + i];
            GsVertex c = state.gouraud ? p : v[at + i / 3 * 3 + 2];
            if (flat.plain) c.r = c.g = c.b = c.a = 128;
            if (Is16Bit(state.psm))             // (what a picture of five bits a colour takes: less is cut off, and cut the other way taken away)
                for (std::uint8_t* k : {&c.r, &c.g, &c.b})
                    *k = std::uint8_t(flat.material.blend == scene::Blend::kSubtract ? std::min(255, (*k + 7) / 8 * 8) : *k & 0xF8);
            made[i] = {{p.x, p.y, DepthOfZ(p.z)}, {c.r, c.g, c.b, c.a}, {p.s, p.t, p.q}, {range[0], range[1], range[2], range[3]}};
            if (state.fog)
                for (int k = 0; k < 4; ++k) made[i].fog[k] = k < 3 ? std::uint8_t(state.fogcol >> (8 * k)) : c.fog;
        }
        const bool larger = scene_picture_->scale > 1, first = scene_->Empty();
        scene_->AddFlat(flat, made, n, images, finer, larger, larger && GpuEdgeReach() ? 0.5f : 0.0f, float(scene_picture_->width),
                        float(scene_picture_->height));
        // (the first of a pass: perhaps its clear)
        const scene::Material& m = flat.material;
        const bool covers = PassClears() && !m.textured && (m.blend == scene::Blend::kNone || m.blend == scene::Blend::kDepthAlone) && m.depth == scene::DepthTest::kAlways && !reads &&
                            !m.alpha_least && m.alpha_most == 255 && !paint_mask_;
        if (covers && (first || (!scene_clear_.empty() && scene_->Waiting() == 1))) {
            scene_clear_depth_ = m.depth_write, scene_clear_colour_ = m.blend == scene::Blend::kNone;
            for (std::size_t i = 0; i < n; ++i) {
                const GsVertex &p = v[at + i], &c = state.gouraud ? p : v[at + i / 3 * 3 + 2];
                PackedVertex k{};
                k.x = p.x, k.y = p.y, k.r = c.r, k.g = c.g, k.b = c.b, k.a = c.a, k.z = p.z;
                scene_clear_.push_back(k);
            }
        }
    }
    scene_source_ = source;
}

/* `t` as it is, over the game's pixels from x0, y0 to x1, y1 and one around, into `copy`, to be sampled. */
void VulkanGsRenderer::CopyUnder(gfx::Commands* cmd, Image& t, Image& copy, int x0, int y0, int x1, int y1) {
    Transition(cmd, t, gfx::State::kCopyFrom);
    Transition(cmd, copy, gfx::State::kCopyTo);
    const auto across = [&](int x) { return std::clamp(x, 0, int(t.width) - 1); };
    const auto down = [&](int y) { return std::clamp(y, 0, int(t.height) - 1); };
    const gfx::Rect region = Clip(t.Pixels(across(x0 - 1), down(y0 - 1), across(x1 + 1) + 1, down(y1 + 1) + 1),
                                  gfx::Rect{{0, 0}, {std::min(t.pw(), copy.pw()), std::min(t.ph(), copy.ph())}});
    if (region.extent.width && region.extent.height) cmd->CopyImage(t.image, copy.image, region);
    g_.Mark(cmd, kProfFeedback);
    Transition(cmd, copy, gfx::State::kSampled);
}

/* What the own renderer was given, drawn into this one's picture: its pass gone on with, or begun. */
void VulkanGsRenderer::FlushScene() {
    if (!scene_ || scene_->Empty()) return;
    const render_census::Timed timed(render_census::kRenderer, scene_state_.part);
    state_ = scene_state_;
    Image* t = TargetFor(state_);
    if (t && world_ >= 0 && OwnOf(state_.fbp) >= kWorldOwn) world_drawn_ = true;
    Image* depth = t ? DepthFor(state_.depth ? state_.zbp : 0x10000u + state_.fbp, t->width,
                                state_.depth ? std::min(t->height, kDepthRows) : t->height, OwnOf(state_.fbp)) : nullptr;
    g_.RecordInPass([&](gfx::Commands* cmd) {
        bool read_depth = false, wrote_depth = false;
        if (!t || !depth) return;
        const bool reads = scene_->Reading();
        const bool msaa = msaa_samples_ > 1 && !defer_passes_ && !reads && Twins(*t, *depth);
        const bool past = open_target_ && open_cut_ && Reaches(*t);
        if (reads || open_target_ != t || open_depth_ != depth || open_msaa_ != msaa || past)
            EndPass(cmd, reads ? kEndFeedback : open_target_ != t ? kEndTarget : kEndDepth);
        if (reads) {
            Image* copy = FeedbackFor(*t);
            if (!copy) return;
            ++g_feedback, ++g_feedback_blend;
            CopyUnder(cmd, *t, *copy, under_[0], under_[1], under_[2], under_[3]);
        }
        if (scene_source_ && scene_source_->state != gfx::State::kSampled) {
            EndPass(cmd, kEndSource);
            Transition(cmd, *scene_source_, gfx::State::kSampled);
        }
        if (!open_target_) {
            bool colour = false, z = false;
            scene_clears_ = !scene_clear_.empty();
            OpenPass(cmd, t, depth, msaa, scene_clears_ && scene_clear_colour_, scene_clears_ && scene_clear_depth_, &colour, &z);
            scene_clears_ = false;
            if (colour || z) scene_->Skip();
        }
        gfx::Commands* into = pass_cmd_ ? pass_cmd_ : cmd;
        into->SetViewport({0, 0, t->own_x > 0 ? float(t->width) * t->own_x : float(t->pw()),
                           t->own_y > 0 ? float(t->height) * t->own_y : float(t->ph()), 0, 1});
        const std::int32_t x0 = std::max(0, state_.scissor_x0), y0 = std::max(0, state_.scissor_y0);
        const std::int32_t x1 = std::min(std::int32_t(t->width) - 1, state_.scissor_x1);
        const std::int32_t y1 = std::min(std::int32_t(std::min(t->height, depth->height)) - 1, state_.scissor_y1);
        const gfx::Rect sc = Clip(t->Pixels(x0, y0, std::max(x0, x1 + 1), std::max(y0, y1 + 1)), pass_limit_);
        into->SetScissor(sc);
        const std::uint32_t tag = render_census::Any() ? state_.part << 20 | 0x800u : (state_.fbp & 0x1FFu) << 20 | 0x800u;
        g_.MarkBefore(into, tag);
        g_.CountPixels(into, true, tag);
        g_draws += scene_->Record(into, msaa ? msaa_samples_ : 1, &read_depth, &wrote_depth);
        g_.CountPixels(into, false, tag);
        g_.Mark(into, kProfDraw, tag, true);
        if (pass_cmd_ && sc.extent.width && sc.extent.height) {
            pass_drew_ = true;
            for (gfx::Image image : scene_sampled_)
                if (std::find(pass_sampled_.begin(), pass_sampled_.end(), image) == pass_sampled_.end()) pass_sampled_.push_back(image);
            pass_x0_ = std::min(pass_x0_, sc.offset.x), pass_y0_ = std::min(pass_y0_, sc.offset.y);
            pass_x1_ = std::max(pass_x1_, sc.offset.x + std::int32_t(sc.extent.width));
            pass_y1_ = std::max(pass_y1_, sc.offset.y + std::int32_t(sc.extent.height));
            pass_depth_read_ |= read_depth, pass_depth_written_ |= wrote_depth;
        }
        drawn_ = DrawState{};               // (all that was set is another's now)
    });
    scene_->Drop();
    scene_sampled_.clear();
    scene_clear_.clear();
    scene_source_ = nullptr;
    flat_before_ = false;
}

bool VulkanGsRenderer::ReadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                                 std::vector<std::uint32_t>* z) {
    Flush();
    auto found = depths_.find(Key{zbp, width, height});
    if (found == depths_.end()) return false;
    Image& d = found->second;
    const std::uint64_t bytes = std::uint64_t(d.pw()) * d.ph() * 4;
    void* mapped = nullptr;
    const gfx::Buffer buffer = Buffer(bytes, gfx::kUseCopyTo, &mapped);
    if (!buffer) return false;
    g_.Run([&](gfx::Commands* cmd) {
        Transition(cmd, d, gfx::State::kCopyFrom);
        gfx::BufferImageCopy copy{};
        copy.aspect = gfx::kDepth;
        copy.width = d.pw();
        copy.height = d.ph();
        cmd->CopyToBuffer(d.image, buffer, copy);
        g_.Mark(cmd, kProfReadback);
    }, "a depth read-back");
    // Back to the GS's Z, a GS pixel each (the middle of each square).
    const float* in = static_cast<const float*>(mapped);
    z->resize(std::size_t(width) * height);
    for (std::uint32_t y = 0; y < height; ++y)
        for (std::uint32_t x = 0; x < width; ++x)
            (*z)[std::size_t(y) * width + x] =
                ZOfDepth(in[std::size_t(y * d.scale + d.scale / 2) * d.pw() + x * d.scale + d.scale / 2]);
    g_.Destroy(buffer);
    return true;
}

bool VulkanGsRenderer::ReadImage(Image& t, std::vector<std::uint32_t>* pixels) {
    Flush();
    const std::uint64_t bytes = std::uint64_t(t.width) * t.height * 4;
    void* mapped = nullptr;
    const gfx::Buffer buffer = Buffer(bytes, gfx::kUseCopyTo, &mapped);
    if (!buffer) return false;
    g_.Run([&](gfx::Commands* cmd) {
        Transition(cmd, t, gfx::State::kCopyFrom);
        gfx::BufferImageCopy copy{};
        copy.width = t.width;
        copy.height = t.height;
        cmd->CopyToBuffer(t.image, buffer, copy);
        g_.Mark(cmd, kProfReadback);
    }, "a texture read-back");
    pixels->assign(std::size_t(t.width) * t.height, 0);
    std::memcpy(pixels->data(), mapped, bytes);
    g_.Destroy(buffer);
    return true;
}

bool VulkanGsRenderer::ReadTexture(std::uint64_t key, std::vector<std::uint32_t>* pixels, std::uint32_t* width,
                                   std::uint32_t* height) {
    auto found = textures_.find(key);
    if (found == textures_.end() || !found->second.image.image) return false;
    *width = found->second.image.width;
    *height = found->second.image.height;
    return ReadImage(found->second.image, pixels);
}

bool VulkanGsRenderer::ReadTargetFull(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                      std::vector<std::uint32_t>* pixels, std::uint32_t* width,
                                      std::uint32_t* height) {
    Flush();
    auto found = targets_.find(Key{fbp, fbw, psm});
    if (found == targets_.end()) return false;
    Image& t = found->second;
    const std::uint64_t bytes = std::uint64_t(t.pw()) * t.ph() * 4;
    void* mapped = nullptr;
    const gfx::Buffer buffer = Buffer(bytes, gfx::kUseCopyTo, &mapped);
    if (!buffer) return false;
    g_.Run([&](gfx::Commands* cmd) {
        Transition(cmd, t, gfx::State::kCopyFrom);
        gfx::BufferImageCopy copy{};
        copy.width = t.pw();
        copy.height = t.ph();
        cmd->CopyToBuffer(t.image, buffer, copy);
        g_.Mark(cmd, kProfReadback);
    }, "a target read-back");
    const std::uint32_t* from = static_cast<const std::uint32_t*>(mapped);
    pixels->assign(from, from + std::size_t(t.pw()) * t.ph());
    *width = t.pw();
    *height = t.ph();
    g_.Destroy(buffer);
    return true;
}

bool VulkanGsRenderer::LookAtTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t gs_rows,
                                    std::function<void(std::uint32_t, float)> seen) {
    constexpr std::uint32_t kRows = 12;
    auto found = targets_.find(Key{fbp, fbw, psm});
    if (found == targets_.end() || !found->second.image || found->second.state == gfx::State::kUndefined) return false;
    Kick();                                 // (what was drawn into it, before the copy)
    Image& t = found->second;
    const std::uint32_t width = t.pw(), rows = std::min(std::uint32_t(t.Down(std::int32_t(gs_rows))), t.ph());
    if (!width || rows < kRows) return false;
    void* mapped = nullptr;
    const gfx::Buffer buffer = Buffer(std::uint64_t(width) * kRows * 4, gfx::kUseCopyTo, &mapped);
    if (!buffer) return false;
    g_.Record([&](gfx::Commands* cmd) {
        const gfx::State was = t.state;
        g_msaa_quiet = true;                // (read alone)
        Transition(cmd, t, gfx::State::kCopyFrom);
        for (std::uint32_t i = 0; i < kRows; ++i) {
            gfx::BufferImageCopy copy{};
            copy.offset = std::uint64_t(width) * i * 4;
            copy.y = std::int32_t((2 * i + 1) * rows / (2 * kRows));
            copy.width = width;
            copy.height = 1;
            cmd->CopyToBuffer(t.image, buffer, copy);
        }
        Transition(cmd, t, was);
        g_msaa_quiet = false;
        g_.Mark(cmd, kProfReadback);
    });
    g_.AfterSubmit([this, buffer, mapped, width, seen = std::move(seen)] {
        const std::uint32_t* from = static_cast<const std::uint32_t*>(mapped);
        std::uint32_t most = 0;
        std::uint64_t sum = 0;
        for (std::uint32_t i = 0; i < width * kRows; ++i)
            for (int shift = 0; shift < 24; shift += 8) {
                const std::uint32_t c = from[i] >> shift & 0xFF;
                most = std::max(most, c), sum += c;
            }
        g_.Destroy(buffer);
        seen(most, float(double(sum) / (3.0 * width * kRows)));
    });
    return true;
}

bool VulkanGsRenderer::ReadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                  std::vector<std::uint32_t>* pixels, std::uint32_t* width, std::uint32_t* height) {
    Flush();
    auto found = targets_.find(Key{fbp, fbw, psm});
    if (found == targets_.end()) return false;
    Image& t = found->second;
    const std::uint64_t bytes = std::uint64_t(t.pw()) * t.ph() * 4;
    void* mapped = nullptr;
    const gfx::Buffer buffer = Buffer(bytes, gfx::kUseCopyTo, &mapped);
    if (!buffer) return false;
    g_.Run([&](gfx::Commands* cmd) {
        Transition(cmd, t, gfx::State::kCopyFrom);
        gfx::BufferImageCopy copy{};
        copy.width = t.pw();
        copy.height = t.ph();
        cmd->CopyToBuffer(t.image, buffer, copy);
        g_.Mark(cmd, kProfReadback);
    }, "a target read-back");
    pixels->assign(std::size_t(t.width) * t.height, 0);
    {
        const std::uint32_t* from = static_cast<const std::uint32_t*>(mapped);
        for (std::uint32_t y = 0; y < t.height; ++y)
            for (std::uint32_t x = 0; x < t.width; ++x)
                (*pixels)[std::size_t(y) * t.width + x] =
                    t.own_x > 0 ? from[std::size_t(std::min(t.ph() - 1, std::uint32_t((float(y) + 0.5f) * t.own_y))) * t.pw() +
                                       std::min(t.pw() - 1, std::uint32_t((float(x) + 0.5f) * t.own_x))]
                                : from[std::size_t(y * t.scale + t.scale / 2) * t.pw() + x * t.scale + t.scale / 2];
    }
    *width = t.width;
    *height = t.height;
    g_.Destroy(buffer);
    return true;
}

VulkanGsRenderer::~VulkanGsRenderer() {
    if (!pipeline_workers_.empty()) {
        {
            std::lock_guard<std::mutex> hold(pipeline_lock_);
            pipeline_stop_ = true;
        }
        pipeline_wake_.notify_all();
        for (std::thread& worker : pipeline_workers_) worker.join();
    }
    for (const auto& [id, pipeline] : pipelines_made_)
        if (pipeline && (id >> 32 ? !baked_pipelines_.emplace(id, pipeline).second
                                  : !pipelines_.emplace(std::uint32_t(id), pipeline).second))
            g_.Destroy(pipeline);
    while (cache_saving_.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    g_.Submit();
    g_.WaitIdle();
    scene_shadows_.reset();
    scene_motion_.reset();
    scene_.reset();
    for (auto& [key, t] : levelled_) DestroyTexture(t);
    for (auto& [key, t] : targets_) DestroyImage(t);
    for (WorldImage& w : worlds_) DestroyImage(w.image);
    for (auto& [key, d] : depths_) DestroyImage(d);
    for (auto& [key, texture] : textures_) DestroyImage(texture.image);
    for (auto& [size, list] : texture_pool_)
        for (Texture& texture : list) DestroyImage(texture.image);
    DestroyImage(blank_.image);
    for (auto& [size, copy] : feedbacks_) DestroyImage(copy);
    for (auto& [id, replacement] : replacements_) DestroyImage(replacement.image);      // (a texture pack's)
    g_.LetGoSpareMemory();
    for (VertexRing* rings : {vertex_rings_, staging_rings_})
        for (int slot = 0; slot < gfx::Device::kSlots; ++slot)
        for (VertexChunk& chunk : rings[slot].chunks) {
            g_.Destroy(chunk.buffer);
        }
    for (auto& [key, pipeline] : pipelines_) g_.Destroy(pipeline);
    for (auto& [key, pipeline] : baked_pipelines_) g_.Destroy(pipeline);
    g_.Destroy(date_pipeline_);
    for (gfx::Sampler s : samplers_)
        g_.Destroy(s);
    g_.Destroy(pool_);
    g_.Destroy(set_layout_);
    g_.Destroy(clut_set_layout_);
    g_.Destroy(mesh_set_layout_);
    for (MeshBlock* block : mesh_blocks_) {
        g_.Destroy(block->buffer);
        delete block;
    }
    for (gfx::SetPool pool : mesh_pools_) g_.Destroy(pool);
    g_.Destroy(layout_);
    g_.Destroy(vert_);
    g_.Destroy(mesh_vert_);
    g_.Destroy(mesh_chars_vert_);
    g_.Destroy(mesh_rw_vert_);
    for (gfx::Shader m : {mesh_enh_vert_, mesh_chars_enh_vert_, frag_lit_, frag_blend_lit_})
        g_.Destroy(m);
    for (gfx::Pipeline p : msaa_expand_)
        g_.Destroy(p);
    g_.Destroy(msaa_expand_layout_);
    g_.Destroy(msaa_pool_);
    g_.Destroy(msaa_set_layout_);
    g_.Destroy(msaa_sampler_);
    g_.Destroy(frag_);
    g_.Destroy(frag_blend_);
    g_.Destroy(swizzle_pipeline_);
    g_.Destroy(shuffle_pipeline_);
    g_.Destroy(shuffle_layout_);
    g_.Destroy(shuffle_);
    // The swizzle and decode to and from images, the memory patch, depth out and back.
    for (gfx::Pipeline p : {swizzle_image_pipeline_, decode_image_pipeline_, mipgen_pipeline_, patch_pipeline_,
                         swizzle_depth_pipeline_, depth_load_pipeline_})
        g_.Destroy(p);
    for (gfx::PipelineLayout l : {swizzle_image_layout_, patch_layout_, swizzle_depth_layout_, depth_load_layout_})
        g_.Destroy(l);
    for (gfx::Shader m : {swizzle_image_, decode_image_, mipgen_, patch_, swizzle_depth_, depth_load_vert_, depth_load_frag_})
        g_.Destroy(m);
    for (gfx::SetLayout l : {image_set_layout_, depth_set_layout_})
        g_.Destroy(l);
    g_.Destroy(storage_pool_);
    for (auto& format : swizzle_image_specialised_)
        for (auto& direction : format)
            for (gfx::Pipeline pipeline : direction)
                g_.Destroy(pipeline);
    g_.Destroy(swizzle_layout_);
    g_.Destroy(swizzle_pool_);
    g_.Destroy(texture_storage_pool_);
    g_.Destroy(cache_);
    g_.Destroy(swizzle_set_layout_);
    g_.Destroy(swizzle_);
    g_.Destroy(decode_pipeline_);
    g_.Destroy(decode_);
    for (gfx::Buffer buffer : {gsmem_, linear_, clut_, tables_, no_range_}) g_.Destroy(buffer);
}

}  // namespace gs

using namespace gs;

std::uint64_t GpuBusyNanoseconds() { return g_gpu_ns.load(); }

std::string GpuProfileReport() {
    static const char* const kNames[kProfKinds] = {"other", "draws", "swizzle", "image<->linear", "memory copies",
                                                   "feedback copies", "decodes", "uploads", "clears", "DATE",
                                                   "read-backs", "effects", "passes begun", "passes ended", "MSAA filled"};
    std::uint64_t total = 0, ns[kProfKinds];
    for (int i = 0; i < kProfKinds; ++i) total += ns[i] = g_profile_ns[i].exchange(0);
    if (!total) return "";
    std::string out = "GPU " + std::to_string(total / 1000000) + " ms:";
    for (int i = 0; i < kProfKinds; ++i) {
        if (!ns[i]) continue;
        char text[64];
        std::snprintf(text, sizeof text, " %s %.1f%%", kNames[i], 100.0 * double(ns[i]) / double(total));
        out += text;
    }
    // The dearest kinds of draw: target (FBP, PSM), texture (none, a target
    // by its FBP, memory), the shader's blending.
    std::vector<std::pair<std::uint64_t, std::uint32_t>> draws;
    {
        std::lock_guard<std::mutex> hold(g_draw_ns_lock);
        for (const auto& [tag, t] : g_draw_ns) draws.emplace_back(t, tag);
        g_draw_ns.clear();
    }
    std::sort(draws.rbegin(), draws.rend());
    for (std::size_t i = 0; i < draws.size() && i < 12; ++i) {
        const std::uint32_t tag = draws[i].second;
        const std::uint32_t texture = tag & 0x1FFFu;
        char what[48];
        if (!texture) std::snprintf(what, sizeof what, "untextured");
        else if (texture & (1u << 12)) std::snprintf(what, sizeof what, "from target %X", unsigned(texture & 0x1FFu));
        else std::snprintf(what, sizeof what, "textured");
        char text[128];
        std::snprintf(text, sizeof text, "\n[gpu]     draws into %X/%02X, %s%s: %.1f%%", unsigned(tag >> 20),
                      unsigned((tag >> 14) & 0x3Fu), what, (tag >> 13) & 1u ? ", shader blend" : "",
                      100.0 * double(draws[i].first) / double(total));
        out += text;
    }
    return out;
}

namespace gs {
void VulkanGsRenderer::SayTargets() const {
    double bytes = 0;
    const auto say = [&](const char* what, std::uint32_t at, const Image& t, double texel) {
        const double own = double(t.pw()) * t.ph() * texel, twin = t.msaa ? own * msaa_samples_ : 0;
        bytes += own + twin;
        std::fprintf(stderr, "[gpu report] target %s %X: %ux%u, %.0f bytes a pixel, %.1f MB%s\n", what, unsigned(at), t.pw(), t.ph(), texel,
                     (own + twin) / 1048576.0, t.msaa ? " with its samples" : "");
    };
    for (const auto& [key, t] : targets_) if (t.image) say("colour", std::get<0>(key), t, 4);
    for (const auto& [key, t] : depths_) if (t.image) say("depth", std::get<0>(key), t, 8);
    for (const auto& [size, t] : feedbacks_) if (t.image) say("copy", 0, t, 4);
    std::fprintf(stderr, "[gpu report] targets in all %.0f MB\n", bytes / 1048576.0);
}
}  // namespace gs

std::string GpuReport(double pictures, bool begin) {
    static std::uint64_t busy = 0;
    const std::uint64_t now = g_gpu_ns.load();
    std::uint64_t kinds[kProfKinds], works[kDisplayWorks];
    for (int i = 0; i < kProfKinds; ++i) kinds[i] = g_profile_ns[i].exchange(0);
    for (int i = 0; i < kDisplayWorks; ++i) works[i] = g_display_ns[i].exchange(0);
    const std::uint64_t shown = g_display_pictures.exchange(0);
    std::unordered_map<std::uint32_t, std::uint64_t> ns;
    std::unordered_map<std::uint32_t, DrawnPixels> pixels;
    {
        std::lock_guard<std::mutex> hold(g_draw_ns_lock);
        ns.swap(g_draw_ns), pixels.swap(g_draw_pixels);
    }
    const std::string counters = RendererCounters();
    const double ms = double(now - busy) / 1e6 / pictures;
    busy = now;
    if (begin) return "";
    g_say_targets = true;
    static const char* const kNames[kProfKinds] = {"other", "", "swizzle", "linear", "memory", "copies", "decodes", "uploads", "clears", "date",
                                                   "read-backs", "effects", "pass-begin", "pass-end", "msaa-fill"};
    char text[200];
    std::snprintf(text, sizeof text, "[gpu report] over %.0f: busy %.3f ms each\n", pictures, ms);
    std::string out = text;
    for (int i = 0; i < kProfKinds; ++i) {
        if (i == kProfDraw || !kinds[i]) continue;
        std::snprintf(text, sizeof text, "[gpu report] work %s: %.4f ms\n", kNames[i], double(kinds[i]) / 1e6 / pictures);
        out += text;
    }
    for (const auto& [tag, d] : pixels) ns.try_emplace(tag, 0);
    for (const auto& [tag, t] : ns) {
        const auto drawn = pixels.find(tag);
        const DrawnPixels d = drawn == pixels.end() ? DrawnPixels{} : drawn->second;
        std::snprintf(text, sizeof text, "[gpu report] draws %u/%u/%u: %.4f ms, %.1f draws, %.0f pixels\n", unsigned(tag >> 20),
                      unsigned((tag >> 14) & 1), unsigned((tag >> 11) & 1), double(t) / 1e6 / pictures, double(d.draws) / pictures, double(d.pixels) / pictures);
        out += text;
    }
    if (shown) {
        std::snprintf(text, sizeof text, "[gpu report] display, each of %llu shown: copy %.3f ms, smoothing %.3f ms, window %.3f ms\n", (unsigned long long)shown,
                      double(works[0]) / 1e6 / double(shown), double(works[1]) / 1e6 / double(shown), double(works[2]) / 1e6 / double(shown));
        out += text;
    }
    return out + "[gpu report] counts in all: " + counters;
}

std::string RendererCounters() {
    static std::uint64_t last[7] = {};
    const std::uint64_t now[7] = {g_barriers, g_transitions, g_dispatches, g_draws, g_passes, g_feedback, g_feedback_blend};
    char text[240];
    std::snprintf(text, sizeof text, "%llu barriers, %llu transitions, %llu dispatches, %llu draws, %llu passes, "
                  "%llu feedback copies (%llu for blending alone)",
                  (unsigned long long)(now[0] - last[0]), (unsigned long long)(now[1] - last[1]),
                  (unsigned long long)(now[2] - last[2]), (unsigned long long)(now[3] - last[3]),
                  (unsigned long long)(now[4] - last[4]), (unsigned long long)(now[5] - last[5]),
                  (unsigned long long)(now[6] - last[6]));
    for (int i = 0; i < 7; ++i) last[i] = now[i];
    static std::uint64_t last_ends[kEndWhys] = {};
    char ends[200];
    std::snprintf(ends, sizeof ends, "; passes ended by: alpha test %llu, own copy %llu, a source %llu, target %llu, "
                  "depth %llu, other work %llu",
                  (unsigned long long)(g_pass_ends[0] - last_ends[0]), (unsigned long long)(g_pass_ends[1] - last_ends[1]),
                  (unsigned long long)(g_pass_ends[2] - last_ends[2]), (unsigned long long)(g_pass_ends[3] - last_ends[3]),
                  (unsigned long long)(g_pass_ends[4] - last_ends[4]), (unsigned long long)(g_pass_ends[5] - last_ends[5]));
    for (int i = 0; i < kEndWhys; ++i) last_ends[i] = g_pass_ends[i];
    static std::uint64_t last_clears = 0;
    if (g_pass_clears != last_clears) {
        const std::size_t at = std::strlen(ends);
        std::snprintf(ends + at, sizeof ends - at, "; %llu clears", (unsigned long long)(g_pass_clears - last_clears));
        last_clears = g_pass_clears;
    }
    char deferred[256] = "";
    if (g_area_whole)
        std::snprintf(deferred, sizeof deferred, "; deferred passes: %.0f%% of their area drawn, depth not stored %llu, "
                      "not loaded %llu, work beside them %llu, textures renamed %llu (in all)",
                      100.0 * double(g_area_used) / double(g_area_whole),
                      (unsigned long long)g_depth_unstored, (unsigned long long)g_depth_unloaded,
                      (unsigned long long)g_beside, (unsigned long long)g_renamed);
    return std::string(text) + ends + deferred;
}

std::string SubmitStats() {
    char text[160];
    std::snprintf(text, sizeof text, "%llu submissions, the GPU busy %.1f s, %.1f s waiting for them",
                  static_cast<unsigned long long>(g_submits), double(g_gpu_ns.load()) / 1e9, g_wait_seconds);
    std::string out = text;
    for (const WaitReason& w : g_waits) {
        if (!w.why || !w.count) continue;
        std::snprintf(text, sizeof text, "; %s %llu, %.1f s", w.why, static_cast<unsigned long long>(w.count),
                      w.seconds);
        out += text;
    }
    return out;
}

void SetPipelineCacheDir(const std::string& dir) { g_pipeline_cache_dir = dir; }

std::string PipelineCacheDir() { return g_pipeline_cache_dir; }

bool DeviceLost() { return g_device_lost.load(); }
void DeviceMadeAgain() { g_device_lost = false; }
void LoseDevice() {
    if (!g_device_lost.exchange(true)) std::fprintf(stderr, "[ps2gpu] the GPU's device taken as lost\n");
}

bool PipelineWarmProgress(std::size_t* made, std::size_t* total) {
    const std::size_t scene_all = g_scene_pipelines_asked.load();
    const std::size_t all = g_warm_total.load() + scene_all;
    const std::size_t done = std::min(all, std::min(g_warm_total.load(), g_warm_made.load()) + std::min(scene_all, g_scene_pipelines_made.load()));
    if (made) *made = done;
    if (total) *total = all;
    return done < all;
}

std::unique_ptr<GsRenderer> MakeGsRenderer(gfx::Device& device, std::string* error) {
    auto renderer = std::make_unique<VulkanGsRenderer>(device);
    if (!renderer->Init(error)) return nullptr;
    return renderer;
}

}  // namespace ps2gpu
