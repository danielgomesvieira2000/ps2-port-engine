/*
 * The GS's local memory on the GPU (gs_renderer_class.h): 4 MB as the GS lays it out, pictures and depth buffers taken into it and
 * out of it, textures and palettes decoded from it, all by compute shaders (swizzle.comp, decode.comp, patch.comp, shuffle.comp).
 *
 * Not in a build whose port draws all by the own renderer (docs/NATIVE_ONLY.md).
 */

#include "gs_renderer_class.h"
#include "date_vert.h"
#include "swizzle_comp.h"
#include "swizzle_image_comp.h"
#include "swizzle_depth_comp.h"
#include "depth_load_frag.h"
#include "decode_comp.h"
#include "decode_image_comp.h"
#include "mipgen_comp.h"
#include "patch_comp.h"
#include "shuffle_comp.h"

namespace ps2gpu {
namespace gs {

/* swizzle.comp's push constants. */
struct SwizzleParams {
    std::uint32_t bp, bw, psm, cols, rows, stride, to_memory, depth, row0;
    std::uint32_t scale = 1;    // the image's pixels to a GS pixel: one taken to memory, a square filled from it
    std::uint32_t keep_colour = 0;  // from memory: the square's colour kept where memory differs in alpha alone
    std::uint32_t col0 = 0;         // the first column moved (`cols` the end): a write-back of the pages drawn
    float own_x = 0, own_y = 0;     // (a target in a size of its own)
};

namespace {
/* decode.comp's push constants: GsTextureDecode without the CLUT. */
struct DecodeParams {
    std::uint32_t tbp, tbw, psm, tw, th, wms, wmt, minu, maxu, minv, maxv, texa_lo, ta1, csa;
    std::uint32_t mode = 0;     // 0 a texture, 1 a CLUT load
    std::uint32_t row0 = 0;     // into the image (decode_image_pipeline_): the level's first row
};


/* shuffle.comp's push constants (ChannelShuffle). */
struct ShuffleParams {
    std::uint32_t dst_bp, dst_bw, dst_view;
    std::uint32_t view_bp;
    std::uint32_t rx0, ry0, cols, rows;
    std::int32_t qx0, qy0, qx1, qy1;
    std::int32_t period, run;
    std::int32_t du, dv;
    std::uint32_t src_bp, src_bw, src_view;
    std::uint32_t img_bp, img_w, img_h;
    std::uint32_t write16;
    std::uint32_t ta0, ta1, flags;
    std::uint32_t scale;
};

}  // namespace

bool VulkanGsRenderer::InitMemory(std::string* error) {
    const std::uint32_t use = gfx::kUseStorage | gfx::kUseCopyFrom | gfx::kUseCopyTo;
    gsmem_ = g_.MakeBuffer(kLocalMemory, use, gfx::Memory::kGpu);
    linear_ = g_.MakeBuffer(kLinear, use, gfx::Memory::kGpu);
    clut_ = g_.MakeBuffer(1024, use, gfx::Memory::kGpu);
    tables_ = g_.MakeBuffer(4096, use, gfx::Memory::kGpu);
    if (!gsmem_ || !linear_ || !clut_ || !tables_) {
        if (error) *error = "no GPU memory for GS local memory";
        return false;
    }
    {
        if (!(clut_set_ = g_.MakeSet(pool_, clut_set_layout_))) {
            if (error) *error = "no descriptor set for the CLUT";
            return false;
        }
        const gfx::SetWrite write = gfx::SetWrite::Data(0, clut_);
        g_.WriteSet(clut_set_, &write, 1);
    }
    swizzle_ = g_.MakeShader(spirv_swizzle_comp, sizeof spirv_swizzle_comp);
    gfx::SetLayoutEntry entries[4];                 // (3: decode.comp's tables)
    for (std::uint32_t i = 0; i < 4; ++i)
        entries[i] = {i, gfx::Binding::kStorageBuffer, gfx::kComputeStage | gfx::kFragmentStage};
    swizzle_set_layout_ = g_.MakeSetLayout(entries, 4);
    const gfx::SetPoolSize size{gfx::Binding::kStorageBuffer, 4};
    swizzle_pool_ = g_.MakeSetPool(1, &size, 1, false);
    if (!(swizzle_set_ = g_.MakeSet(swizzle_pool_, swizzle_set_layout_))) {
        if (error) *error = "no descriptor set for GS local memory";
        return false;
    }
    const gfx::SetWrite writes[4] = {gfx::SetWrite::Data(0, gsmem_), gfx::SetWrite::Data(1, linear_),
                                     gfx::SetWrite::Data(2, clut_), gfx::SetWrite::Data(3, tables_)};
    g_.WriteSet(swizzle_set_, writes, 4);
    const gfx::PushRange push{gfx::kComputeStage, 0, std::uint32_t(std::max(sizeof(SwizzleParams), sizeof(DecodeParams)))};
    swizzle_layout_ = g_.MakePipelineLayout(&swizzle_set_layout_, 1, &push, 1);
    if (!(swizzle_pipeline_ = g_.MakeComputePipeline(swizzle_, swizzle_layout_, cache_))) {
        if (error) *error = "the swizzle shader did not load";
        return false;
    }
    {
        // The swizzle on a target's image: set 1 the image.
        swizzle_image_ = g_.MakeShader(spirv_swizzle_image_comp, sizeof spirv_swizzle_image_comp);
        const gfx::SetLayoutEntry image_entry{0, gfx::Binding::kStorageImage, gfx::kComputeStage};
        image_set_layout_ = g_.MakeSetLayout(&image_entry, 1);
        const gfx::SetPoolSize image_size{gfx::Binding::kStorageImage, 1024};
        storage_pool_ = g_.MakeSetPool(1024, &image_size, 1, true);
        const gfx::SetLayout layouts[2] = {swizzle_set_layout_, image_set_layout_};
        swizzle_image_layout_ = g_.MakePipelineLayout(layouts, 2, &push, 1);
        if (!(swizzle_image_pipeline_ = g_.MakeComputePipeline(swizzle_image_, swizzle_image_layout_, cache_))) {
            if (error) *error = "the swizzle shader (images) did not load";
            return false;
        }
        // The common colour transfers (CT32, CT24, CT16, CT16S; each way; at
        // 1x-4x) made at start as pipelines of their own, the format,
        // direction and scale constants (swizzle.comp's specialisation) so
        // the driver drops the branches the rest take. One that fails to
        // build leaves that transfer to the general pipeline.
        // Side by side: an integrated GPU's cold driver takes a tenth of a second for each.
        std::atomic<std::uint32_t> next{0};
        const auto make = [&] {
            for (std::uint32_t i; (i = next.fetch_add(1)) < 32;) {
                const std::uint32_t f = i & 3, direction = i >> 2 & 1, scale = (i >> 3) + 1;
                const std::uint32_t values[] = {kSpecialisedFormats[f], direction, scale, 0};
                swizzle_image_specialised_[f][direction][scale - 1] =
                    g_.MakeComputePipeline(swizzle_image_, swizzle_image_layout_, cache_, values, 4);
            }
        };
        std::vector<std::thread> makers(std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u) - 1);
        for (std::thread& maker : makers) maker = std::thread(make);
        make();
        for (std::thread& maker : makers) maker.join();
    }
    if (!MakeDepthPipelines()) {
        if (error) *error = "the depth buffer shaders did not load";
        return false;
    }
    MakeShufflePipeline();
    {
        patch_ = g_.MakeShader(spirv_patch_comp, sizeof spirv_patch_comp);
        const gfx::PushRange words{gfx::kComputeStage, 0, 128};
        patch_layout_ = g_.MakePipelineLayout(&swizzle_set_layout_, 1, &words, 1);
        if (!(patch_pipeline_ = g_.MakeComputePipeline(patch_, patch_layout_, cache_))) {
            if (error) *error = "the memory patch shader did not load";
            return false;
        }
    }
    decode_ = g_.MakeShader(spirv_decode_comp, sizeof spirv_decode_comp);
    if (!(decode_pipeline_ = g_.MakeComputePipeline(decode_, swizzle_layout_, cache_))) {
        if (error) *error = "the texture decode shader did not load";
        return false;
    }
    if (swizzle_image_layout_) {
        decode_image_ = g_.MakeShader(spirv_decode_image_comp, sizeof spirv_decode_image_comp);
        decode_image_pipeline_ = g_.MakeComputePipeline(decode_image_, swizzle_image_layout_, cache_);
        mipgen_ = g_.MakeShader(spirv_mipgen_comp, sizeof spirv_mipgen_comp);
        mipgen_pipeline_ = g_.MakeComputePipeline(mipgen_, swizzle_image_layout_, cache_);
        // A set for every texture there may be: the bridge's cache, the pool of
        // spare images, and room.
        const gfx::SetPoolSize size{gfx::Binding::kStorageImage, 8192};
        if (!(texture_storage_pool_ = g_.MakeSetPool(8192, &size, 1, true))) {
            g_.Destroy(decode_image_pipeline_);
            decode_image_pipeline_ = nullptr;
        }
    }
    // Local memory starts as zeros, the CPU's copy too; decode.comp's
    // tables copied to their buffer (mode 2), once.
    g_.Record([&](gfx::Commands* cmd) {
        cmd->FillBuffer(gsmem_, 0, kLocalMemory, 0);
        DecodeParams params{};
        params.mode = 2;
        cmd->BindPipeline(gfx::Point::kCompute, decode_pipeline_);
        cmd->BindSets(gfx::Point::kCompute, swizzle_layout_, 0, 1, &swizzle_set_);
        cmd->Push(swizzle_layout_, gfx::kComputeStage, 0, sizeof params, &params);
        cmd->Dispatch(768 / 8, 1, 1);
        MemoryBarrier(cmd);
    });
    return true;
}

void VulkanGsRenderer::MakeShufflePipeline() {
    if (!(shuffle_ = g_.MakeShader(spirv_shuffle_comp, sizeof spirv_shuffle_comp))) return;
    const gfx::SetLayout layouts[2] = {image_set_layout_, depth_set_layout_};
    const gfx::PushRange push{gfx::kComputeStage, 0, sizeof(ShuffleParams)};
    if (!(shuffle_layout_ = g_.MakePipelineLayout(layouts, 2, &push, 1))) return;
    shuffle_pipeline_ = g_.MakeComputePipeline(shuffle_, shuffle_layout_, cache_);
}

bool VulkanGsRenderer::MakeDepthPipelines() {
    swizzle_depth_ = g_.MakeShader(spirv_swizzle_depth_comp, sizeof spirv_swizzle_depth_comp);
    depth_load_vert_ = g_.MakeShader(spirv_date_vert, sizeof spirv_date_vert);
    depth_load_frag_ = g_.MakeShader(spirv_depth_load_frag, sizeof spirv_depth_load_frag);
    if (!swizzle_depth_ || !depth_load_vert_ || !depth_load_frag_) return false;
    // To memory: the swizzle with the depth buffer sampled as set 1.
    const gfx::SetLayoutEntry entry{0, gfx::Binding::kSampledImage, gfx::kComputeStage};
    if (!(depth_set_layout_ = g_.MakeSetLayout(&entry, 1))) return false;
    const gfx::PushRange push{gfx::kComputeStage, 0, std::uint32_t(std::max(sizeof(SwizzleParams), sizeof(DecodeParams)))};
    const gfx::SetLayout layouts[2] = {swizzle_set_layout_, depth_set_layout_};
    if (!(swizzle_depth_layout_ = g_.MakePipelineLayout(layouts, 2, &push, 1))) return false;
    if (!(swizzle_depth_pipeline_ = g_.MakeComputePipeline(swizzle_depth_, swizzle_depth_layout_, cache_))) return false;
    // Back: drawn, Z from memory as the depth, every pixel (ALWAYS) - the
    // stencil as it was.
    const gfx::PushRange fragment_push{gfx::kFragmentStage, 0, sizeof(SwizzleParams)};
    if (!(depth_load_layout_ = g_.MakePipelineLayout(&swizzle_set_layout_, 1, &fragment_push, 1))) return false;
    gfx::GraphicsDesc desc;
    desc.vertex = depth_load_vert_;
    desc.fragment = depth_load_frag_;
    desc.layout = depth_load_layout_;
    desc.colour = false;
    desc.depth_test = desc.depth_write = true;
    desc.depth_compare = gfx::Compare::kAlways;
    return (depth_load_pipeline_ = g_.MakeGraphicsPipeline(desc, cache_)) != nullptr;
}

gfx::Set VulkanGsRenderer::DepthSampledSet(Image& image) {
    if (image.depth_sampled) return image.depth_sampled;
    if (!image.depth_view) return nullptr;       // (no image made: no set of nothing)
    if (!(image.depth_sampled = g_.MakeSet(pool_, depth_set_layout_))) return nullptr;
    const gfx::SetWrite write = gfx::SetWrite::Sampled(0, samplers_[3], image.depth_view, gfx::State::kDepthSampled);
    g_.WriteSet(image.depth_sampled, &write, 1);
    return image.depth_sampled;
}

void VulkanGsRenderer::DepthOut(gfx::Commands* cmd, const SwizzleParams& params, Image& d) {
    drawn_ = DrawState{};
    Transition(cmd, d, gfx::State::kDepthSampled, gfx::kComputeStage);
    const gfx::Set sets[2] = {swizzle_set_, DepthSampledSet(d)};
    if (!sets[0] || !sets[1]) return;      // (no set to be had: nothing bound in its place)
    cmd->BindPipeline(gfx::Point::kCompute, swizzle_depth_pipeline_);
    cmd->BindSets(gfx::Point::kCompute, swizzle_depth_layout_, 0, 2, sets);
    cmd->Push(swizzle_depth_layout_, gfx::kComputeStage, 0, sizeof params, &params);
    ++g_dispatches;
    cmd->Dispatch((params.cols - params.col0 + 7) / 8, (params.rows + 7) / 8, 1);
    g_.Mark(cmd, kProfSwizzle);
}

void VulkanGsRenderer::DepthIn(gfx::Commands* cmd, const SwizzleParams& params, Image& d) {
    drawn_ = DrawState{};
    d.msaa_stale = true;
    Transition(cmd, d, gfx::State::kDepthTarget);
    gfx::Attachment z;
    z.view = d.view;
    gfx::Pass pass;
    pass.area = {{0, 0}, {d.pw(), d.ph()}};
    pass.whole = pass.area.extent;
    pass.depth = pass.stencil = &z;
    BeginPass(cmd, pass);
    cmd->BindPipeline(gfx::Point::kGraphics, depth_load_pipeline_);
    cmd->BindSets(gfx::Point::kGraphics, depth_load_layout_, 0, 1, &swizzle_set_);
    cmd->Push(depth_load_layout_, gfx::kFragmentStage, 0, sizeof params, &params);
    const gfx::Viewport vp{0, 0, float(d.pw()), float(d.ph()), 0, 1};
    cmd->SetViewport(vp);
    const std::uint32_t k = d.scale;
    const std::uint32_t y0 = std::min(params.row0, d.height) * k;
    const std::uint32_t y1 = std::min(params.row0 + params.rows, d.height) * k;
    const gfx::Rect sc{{0, std::int32_t(y0)}, {std::min(params.cols, d.width) * k, y1 - std::min(y0, y1)}};
    SetScissor(cmd, sc);
    cmd->Draw(3, 0);
    cmd->EndPass();
    g_.Mark(cmd, kProfSwizzle);
}

gfx::Set VulkanGsRenderer::StorageSet(Image& image) {
    if (image.storage) return image.storage;
    if (!image.view) return nullptr;             // (no image made: no set of nothing)
    if (!(image.storage = g_.MakeSet(storage_pool_, image_set_layout_))) return nullptr;
    const gfx::SetWrite write = gfx::SetWrite::Storage(0, image.view);
    g_.WriteSet(image.storage, &write, 1);
    return image.storage;
}

/* A texture's image as the decode's storage image (TextureFromMemory). */
gfx::Set VulkanGsRenderer::TextureStorageSet(Image& image) {
    if (image.storage) return image.storage;
    if (!image.view) return nullptr;             // (no image made: no set of nothing)
    if (!(image.storage = g_.MakeSet(texture_storage_pool_, image_set_layout_))) return nullptr;
    const gfx::SetWrite write = gfx::SetWrite::Storage(0, image.view);
    g_.WriteSet(image.storage, &write, 1);
    return image.storage;
}

/* The swizzle on a colour target's image itself (GENERAL, as storage). */
void VulkanGsRenderer::SwizzleImage(gfx::Commands* cmd, const SwizzleParams& params, Image& image) {
    drawn_ = DrawState{};
    Transition(cmd, image, gfx::State::kStorage);
    const gfx::Set sets[2] = {swizzle_set_, StorageSet(image)};
    if (!sets[0] || !sets[1]) return;      // (no set to be had: nothing bound in its place)
    gfx::Pipeline pipeline = swizzle_image_pipeline_;
    if (params.depth == 0 && params.to_memory <= 1 && params.scale >= 1 && params.scale <= 4 && image.own_x <= 0)
        for (std::uint32_t f = 0; f < 4; ++f)
            if (params.psm == kSpecialisedFormats[f] && swizzle_image_specialised_[f][params.to_memory][params.scale - 1])
                pipeline = swizzle_image_specialised_[f][params.to_memory][params.scale - 1];
    cmd->BindPipeline(gfx::Point::kCompute, pipeline);
    cmd->BindSets(gfx::Point::kCompute, swizzle_image_layout_, 0, 2, sets);
    SwizzleParams with = params;
    with.own_x = image.own_x, with.own_y = image.own_y;
    cmd->Push(swizzle_image_layout_, gfx::kComputeStage, 0, sizeof with, &with);
    ++g_dispatches;
    cmd->Dispatch((params.cols - params.col0 + 7) / 8, (params.rows + 7) / 8, 1);
    g_.Mark(cmd, kProfSwizzle);
}

void VulkanGsRenderer::MemoryWrite(std::uint32_t begin, std::uint32_t end, const std::uint8_t* bytes) {
    // (Within local memory only: a copy past the buffer's end is the GPU's memory beside it.)
    end = std::min<std::uint32_t>(end, std::uint32_t(kLocalMemory / 256));
    if (end <= begin) return;
    Flush();
    const std::uint64_t size = std::uint64_t(end - begin) * 256;
    gfx::Buffer buffer = nullptr;
    std::uint64_t offset = 0;
    void* mapped = Staging(size, &buffer, &offset);
    if (!mapped) return;
    std::memcpy(mapped, bytes, std::size_t(size));
    // (Local memory: read by decodes, swizzles and reloads, never by a draw.)
    RecordBeside(nullptr, false, [&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        cmd->CopyBuffer(buffer, offset, gsmem_, std::uint64_t(begin) * 256, size);
        g_.Mark(cmd, kProfMemory);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::MemoryPatch(const std::uint32_t* words, std::size_t count) {
    if (!count || !patch_pipeline_) return;
    Flush();
    // (Vulkan: what is pushed by one layout leaves the others' undefined - the target's size, the next draw's, pushed
    // again. An integrated GPU's draw after it went elsewhere.)
    drawn_.size[0] = -1;
    g_.Record([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        cmd->BindPipeline(gfx::Point::kCompute, patch_pipeline_);
        cmd->BindSets(gfx::Point::kCompute, patch_layout_, 0, 1, &swizzle_set_);
        for (std::size_t i = 0; i < count; i += 8) {
            std::uint32_t push[32] = {};
            for (std::size_t k = 0; k < 8 && i + k < count; ++k) {
                if (words[3 * (i + k) + 0] >= kLocalMemory / 4) continue;       // (past local memory: no word)
                push[4 * k + 0] = words[3 * (i + k) + 0];
                push[4 * k + 1] = words[3 * (i + k) + 1];
                push[4 * k + 2] = words[3 * (i + k) + 2];
            }
            cmd->Push(patch_layout_, gfx::kComputeStage, 0, sizeof push, push);
            ++g_dispatches;
            cmd->Dispatch(1, 1, 1);
        }
        g_.Mark(cmd, kProfMemory);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::MemoryRead(std::uint32_t begin, std::uint32_t end, std::uint8_t* bytes) {
    if (end > kLocalMemory / 256) {     // (past local memory: nothing there, read as zero)
        const std::uint32_t last = std::uint32_t(kLocalMemory / 256), from = std::max(begin, last);
        std::memset(bytes + std::size_t(from - begin) * 256, 0, std::size_t(end - from) * 256);
        end = last;
    }
    if (end <= begin) return;
    Flush();
    const std::uint64_t size = std::uint64_t(end - begin) * 256;
    void* mapped = nullptr;
    const gfx::Buffer buffer = Buffer(size, gfx::kUseCopyTo, &mapped);
    if (!buffer) return;
    g_.Run([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        cmd->CopyBuffer(gsmem_, std::uint64_t(begin) * 256, buffer, 0, size);
        g_.Mark(cmd, kProfMemory);
        MemoryBarrier(cmd);
    }, "a memory read-back");
    std::memcpy(bytes, mapped, std::size_t(size));
    g_.Destroy(buffer);
}

bool VulkanGsRenderer::TargetToMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t cols,
                                      std::uint32_t rows, std::uint32_t first_row, std::uint32_t first_col) {
    // The batch pending first: a target it draws into for the first time is
    // made as it goes (and the answer is the same however far behind a
    // threaded caller's queue is - MakeThreadedGsRenderer).
    Flush();
    auto found = targets_.find(Key{fbp, fbw, psm});
    if (found == targets_.end()) return false;
    Image& t = found->second;
    cols = std::min(cols, t.width);
    rows = std::min(rows, t.height);
    if (first_row >= rows) return true;
    rows -= first_row;
    if (first_col >= cols) return true;
    g_.Record([&](gfx::Commands* cmd) {
        SwizzleParams params{fbp * 32, fbw, psm, cols, rows, t.pw(), 1, 0, first_row, t.scale};
        params.col0 = first_col;
        SwizzleImage(cmd, params, t);
        MemoryBarrier(cmd);
    });
    return true;
}

void VulkanGsRenderer::TargetFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                        std::uint32_t width, std::uint32_t height) {
    Flush();
    GsDrawState state;
    state.fbp = fbp;
    state.fbw = fbw;
    state.psm = psm;
    state.width = width;
    state.height = height;
    const bool existed = targets_.count(Key{fbp, fbw, psm}) != 0;
    Image* t = TargetFor(state);
    if (!t) return;
    SwizzleParams params{fbp * 32, fbw, psm, t->width, t->height, t->pw(), 0, 0, 0, t->scale};
    params.keep_colour = existed && keep_colour_ && t->scale > 1;
    g_.Record([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        SwizzleImage(cmd, params, *t);
        MemoryBarrier(cmd);
    });
}

bool VulkanGsRenderer::DepthToMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                                     std::uint32_t zpsm, std::uint32_t cols, std::uint32_t rows,
                                     std::uint32_t first_row, std::uint32_t first_col) {
    Flush();                        // (as TargetToMemory)
    auto found = depths_.find(Key{zbp, width, height});
    if (found == depths_.end()) return false;
    Image& d = found->second;
    cols = std::min(cols, d.width);
    rows = std::min(rows, d.height);
    if (first_row >= rows) return true;
    rows -= first_row;
    if (first_col >= cols) return true;
    g_.Record([&](gfx::Commands* cmd) {
        SwizzleParams params{zbp * 32, fbw, zpsm, cols, rows, d.pw(), 1, 1, first_row, d.scale};
        params.col0 = first_col;
        DepthOut(cmd, params, d);
        MemoryBarrier(cmd);
    });
    return true;
}

void VulkanGsRenderer::ChannelShuffle(const GsShuffle& s) {
    if (shuffle_pending_) {
        const GsShuffle& p = shuffle_wait_;
        const bool alike = s.fbp == p.fbp && s.fbw == p.fbw && s.view_fbp == p.view_fbp &&
                           s.view_psm == p.view_psm && s.y0 == p.y0 &&
                           s.y1 == p.y1 && s.du == p.du && s.dv == p.dv && s.tbp == p.tbp && s.tbw == p.tbw &&
                           s.tex_psm == p.tex_psm && s.zbp == p.zbp && s.zwidth == p.zwidth &&
                           s.zheight == p.zheight && s.write16 == p.write16 && s.ta0 == p.ta0 && s.ta1 == p.ta1 &&
                           s.aem == p.aem && s.fba == p.fba;
        const std::int32_t run = shuffle_wait_.x1 - shuffle_wait_.x0;
        const std::int32_t at = shuffle_wait_.x0 + shuffle_count_ * shuffle_period_;
        if (alike && s.x1 - s.x0 == run &&
            (shuffle_count_ == 1 ? s.x0 >= shuffle_wait_.x0 + run : s.x0 == at)) {
            if (shuffle_count_ == 1) shuffle_period_ = s.x0 - shuffle_wait_.x0;
            ++shuffle_count_;
            return;
        }
    }
    Flush();                        // (the one pending first)
    shuffle_wait_ = s;
    shuffle_period_ = s.x1 - s.x0;
    shuffle_count_ = 1;
    shuffle_pending_ = true;
}

void VulkanGsRenderer::RecordShuffle() {
    if (!shuffle_pending_) return;
    shuffle_pending_ = false;
    GsShuffle s = shuffle_wait_;
    const std::int32_t run = s.x1 - s.x0, period = shuffle_period_;
    s.x1 = s.x0 + (shuffle_count_ - 1) * period + run;
    auto target = targets_.find(Key{s.fbp, s.fbw, 0x00});
    auto depth = depths_.find(Key{s.zbp, s.zwidth, s.zheight});
    if (!shuffle_pipeline_ || target == targets_.end() || depth == depths_.end()) return;
    Image& t = target->second;
    Image& d = depth->second;
    // The pixels to visit: the 32-bit pages the sprite's 16-bit pages are
    // (a page is 64 by 64 16-bit pixels, 64 by 32 32-bit ones, the same
    // memory) - its pixels lie among them; the view's rows into the target.
    const std::uint32_t down = s.view_fbp > s.fbp ? (s.view_fbp - s.fbp) / std::max(1u, s.fbw) * 32 : 0;
    const std::uint32_t px0 = std::uint32_t(std::max(s.x0, 0)) / 64, px1 = (std::uint32_t(std::max(s.x1, 0)) + 63) / 64;
    const std::uint32_t py0 = std::uint32_t(std::max(s.y0, 0)) / 64, py1 = (std::uint32_t(std::max(s.y1, 0)) + 63) / 64;
    const std::uint32_t rx0 = std::min(px0 * 64, t.width), rx1 = std::min(px1 * 64, t.width);
    const std::uint32_t ry0 = std::min(down + py0 * 32, t.height), ry1 = std::min(down + py1 * 32, t.height);
    if (rx1 <= rx0 || ry1 <= ry0) return;
    const ShuffleParams params{s.fbp * 32, s.fbw, s.view_psm, s.view_fbp * 32, rx0, ry0, rx1 - rx0, ry1 - ry0,
                               s.x0, s.y0, s.x1, s.y1, std::max(period, 1), run, s.du, s.dv, s.tbp, s.tbw, s.tex_psm,
                               s.zbp * 32, d.width, d.height, s.write16, s.ta0, s.ta1,
                               (s.aem ? 1u : 0u) | (s.fba ? 2u : 0u), t.scale};
    g_.Record([&](gfx::Commands* cmd) {
        drawn_ = DrawState{};
        // One after another on the same image (two sprites can write the two
        // halves of a pixel): what the one before wrote, first.
        if (t.state == gfx::State::kStorage) {
            ++g_barriers;
            cmd->Barrier(gfx::Scope::kCompute, gfx::Scope::kCompute);
        }
        Transition(cmd, d, gfx::State::kDepthSampled, gfx::kComputeStage);
        Transition(cmd, t, gfx::State::kStorage);
        const gfx::Set sets[2] = {StorageSet(t), DepthSampledSet(d)};
        if (!sets[0] || !sets[1]) return;      // (no set to be had: nothing bound in its place)
        cmd->BindPipeline(gfx::Point::kCompute, shuffle_pipeline_);
        cmd->BindSets(gfx::Point::kCompute, shuffle_layout_, 0, 2, sets);
        cmd->Push(shuffle_layout_, gfx::kComputeStage, 0, sizeof params, &params);
        ++g_dispatches;
        cmd->Dispatch((params.cols * t.scale + 7) / 8, (params.rows * t.scale + 7) / 8, 1);
        g_.Mark(cmd, kProfSwizzle);
    });
}

void VulkanGsRenderer::TargetRowsFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                            std::uint32_t width, std::uint32_t height, std::uint32_t first_row,
                                            std::uint32_t rows, std::uint32_t first_col, std::uint32_t end_col) {
    // An image not made yet holds nothing: all of it, then.
    if (!targets_.count(Key{fbp, fbw, psm})) return TargetFromMemory(fbp, fbw, psm, width, height);
    Flush();
    GsDrawState state;
    state.fbp = fbp;
    state.fbw = fbw;
    state.psm = psm;
    state.width = width;
    state.height = height;
    Image* t = TargetFor(state);
    if (!t || first_row >= t->height) return;
    rows = std::min(rows, t->height - first_row);
    SwizzleParams params{fbp * 32, fbw, psm, std::min(end_col, t->width), rows, t->pw(), 0, 0, first_row, t->scale};
    params.col0 = first_col;
    if (params.col0 >= params.cols) return;
    params.keep_colour = keep_colour_ && t->scale > 1;
    g_.Record([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        SwizzleImage(cmd, params, *t);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::DepthRowsFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                                           std::uint32_t fbw, std::uint32_t zpsm, std::uint32_t first_row,
                                           std::uint32_t rows) {
    // The depth images are kept by size as well: one not made yet for this
    // size holds nothing, and comes whole.
    if (!depths_.count(Key{zbp, width, height})) return DepthFromMemory(zbp, width, height, fbw, zpsm);
    Flush();
    Image* d = DepthFor(zbp, width, height);
    if (!d || first_row >= d->height) return;
    rows = std::min(rows, d->height - first_row);
    g_.Record([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        DepthIn(cmd, SwizzleParams{zbp * 32, fbw, zpsm, d->width, rows, d->pw(), 0, 1, first_row, d->scale}, *d);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::DepthFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                                       std::uint32_t fbw, std::uint32_t zpsm) {
    Flush();
    Image* d = DepthFor(zbp, width, height);
    if (!d) return;
    g_.Record([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        DepthIn(cmd, SwizzleParams{zbp * 32, fbw, zpsm, d->width, d->height, d->pw(), 0, 1, 0, d->scale}, *d);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::TextureFromMemory(std::uint64_t key, const GsTextureDecode& d) {
    Flush();                        // what is pending may sample the old contents
    // Mipmap levels below level 0, each at the left edge (gs.frag's Texel); a texture without its own, the ones
    // asked for made from level 0 (auto_levels: mipgen.comp, after the decode).
    const std::uint32_t levels = std::min(7u, std::max(1u, d.levels));
    const std::uint32_t made = levels == 1 && MakesTextureLevels() ? std::min(7u, std::max(1u, d.auto_levels)) : 1u;
    std::uint32_t height = 0;
    for (std::uint32_t n = 0; n < std::max(levels, made); ++n) height += std::max(1u, d.th >> n);
    Texture* texture = TextureImage(key, d.tw, height);
    if (!texture) return;
    // A deferred pass's draws sampled it already: they keep its image (and
    // their sets), retired once they have run; the new contents go into
    // another - the pass left open, not ended for the decode.
    if (pass_cmd_ && texture->image.image &&
        std::find(pass_sampled_.begin(), pass_sampled_.end(), texture->image.image) != pass_sampled_.end()) {
        const Texture old = *texture;
        *texture = Texture{};
        texture = TextureImage(key, d.tw, height);
        if (!texture || !texture->image.image) {
            if (texture) *texture = old;        // (no image to be had: the pass ends after all)
            else textures_[key] = old;
            texture = &textures_[key];
        } else {
            texture->replaced = old.replaced;
            texture->last_used = old.last_used;
            RetireTexture(old);
            ++g_renamed;
        }
    }
    texture->replacement = 0;
    Image& t = texture->image;
    // Straight into the image where it can be (see decode_image_pipeline_):
    // one barrier for what wrote local memory and the CLUT before, the
    // image's layout changes around the levels' dispatches - not a staging
    // buffer, a copy and two full barriers a level, which on an integrated
    // GPU were more than half its frame.
    const gfx::Set direct =
        decode_image_pipeline_ && (t.use & gfx::kUseStorage) ? TextureStorageSet(t) : nullptr;
    // (Through the linear buffer otherwise: no level larger than it holds.)
    if (!direct && std::uint64_t(d.tw) * d.th * 4 > kLinear) return;
    if (direct) {
        RecordBeside(t.image, d.clut != nullptr, [&](gfx::Commands* cmd) {
            MemoryBarrier(cmd);
            if (d.clut) {
                cmd->UpdateBuffer(clut_, 0, 1024, d.clut);
                MemoryBarrier(cmd);
            }
            drawn_ = DrawState{};
            Transition(cmd, t, gfx::State::kStorage);
            const gfx::Set sets[2] = {swizzle_set_, direct};
            cmd->BindPipeline(gfx::Point::kCompute, decode_image_pipeline_);
            cmd->BindSets(gfx::Point::kCompute, swizzle_image_layout_, 0, 2, sets);
            std::uint32_t y = 0;
            for (std::uint32_t n = 0; n < levels; ++n) {
                const std::uint32_t w = std::max(1u, d.tw >> n), h = std::max(1u, d.th >> n);
                DecodeParams params{n ? d.level_tbp[n] : d.tbp, n ? std::max(1u, d.level_tbw[n]) : d.tbw, d.psm,
                                    w, h, d.wms, d.wmt, d.minu >> n, d.maxu >> n, d.minv >> n, d.maxv >> n,
                                    d.texa_lo, d.ta1, d.csa};
                params.row0 = y;
                cmd->Push(swizzle_image_layout_, gfx::kComputeStage, 0, sizeof params, &params);
                ++g_dispatches;
                cmd->Dispatch((w + 7) / 8, (h + 7) / 8, 1);
                g_.Mark(cmd, kProfDecode);
                y += h;
            }
            if (made > 1) {
                // The levels made: each from the one above, written before it is read.
                cmd->BindPipeline(gfx::Point::kCompute, mipgen_pipeline_);
                std::uint32_t src_row = 0;
                for (std::uint32_t n = 1; n < made; ++n) {
                    MemoryBarrier(cmd);
                    const std::uint32_t sw = std::max(1u, d.tw >> (n - 1)), sh = std::max(1u, d.th >> (n - 1));
                    const std::uint32_t mg[6] = {std::max(1u, d.tw >> n), std::max(1u, d.th >> n), src_row, src_row + sh,
                                                 sw, sh};
                    cmd->Push(swizzle_image_layout_, gfx::kComputeStage, 0, sizeof mg, mg);
                    ++g_dispatches;
                    cmd->Dispatch((mg[0] + 7) / 8, (mg[1] + 7) / 8, 1);
                    src_row += sh;
                }
                g_.Mark(cmd, kProfDecode);
            }
            Transition(cmd, t, gfx::State::kSampled);
        });
        return;
    }
    RecordBeside(t.image, d.clut != nullptr, [&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        if (d.clut) cmd->UpdateBuffer(clut_, 0, 1024, d.clut);
        MemoryBarrier(cmd);
        drawn_ = DrawState{};
        std::uint32_t y = 0;
        for (std::uint32_t n = 0; n < levels; ++n) {
            const std::uint32_t w = std::max(1u, d.tw >> n), h = std::max(1u, d.th >> n);
            const DecodeParams params{n ? d.level_tbp[n] : d.tbp, n ? std::max(1u, d.level_tbw[n]) : d.tbw, d.psm,
                                      w, h, d.wms, d.wmt, d.minu >> n, d.maxu >> n, d.minv >> n, d.maxv >> n,
                                      d.texa_lo, d.ta1, d.csa};
            cmd->BindPipeline(gfx::Point::kCompute, decode_pipeline_);
            cmd->BindSets(gfx::Point::kCompute, swizzle_layout_, 0, 1, &swizzle_set_);
            cmd->Push(swizzle_layout_, gfx::kComputeStage, 0, sizeof params, &params);
            ++g_dispatches;
            cmd->Dispatch((w + 7) / 8, (h + 7) / 8, 1);
            g_.Mark(cmd, kProfDecode);
            MemoryBarrier(cmd);
            Transition(cmd, t, gfx::State::kCopyTo);
            gfx::BufferImageCopy copy{};
            copy.row = w;
            copy.y = std::int32_t(y);
            copy.width = std::min(w, t.width);
            copy.height = std::min(h, t.height - y);
            cmd->CopyToImage(linear_, t.image, &copy, 1);
            g_.Mark(cmd, kProfDecode);
            y += h;
            // The next level's decode writes where this copy reads.
            if (n + 1 < levels) MemoryBarrier(cmd);
        }
        Transition(cmd, t, gfx::State::kSampled);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::ClutFromMemory(const GsClutLoad& load) {
    Flush();                        // what is pending may draw the CLUT, or sample through the old one
    DecodeParams params{load.cbp, 1, load.cpsm, load.eight ? 256u : 16u, 1, 0, 0, 0, 0, 0, 0,
                        load.texa_lo, load.ta1, load.csa};
    params.mode = 1;
    g_.Record([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        drawn_ = DrawState{};
        cmd->BindPipeline(gfx::Point::kCompute, decode_pipeline_);
        cmd->BindSets(gfx::Point::kCompute, swizzle_layout_, 0, 1, &swizzle_set_);
        cmd->Push(swizzle_layout_, gfx::kComputeStage, 0, sizeof params, &params);
        cmd->Dispatch((params.tw + 7) / 8, 1, 1);
        g_.Mark(cmd, kProfDecode);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::ClutRows(const std::uint32_t* clut, std::uint32_t rows) {
    rows &= 0xFFFF;
    if (!rows) return;
    Flush();                        // what is pending samples through the old rows
    g_.Record([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        for (std::uint32_t r = 0; r < 16;) {
            if (!(rows >> r & 1)) {
                ++r;
                continue;
            }
            std::uint32_t e = r;
            while (e < 16 && (rows >> e & 1)) ++e;
            cmd->UpdateBuffer(clut_, std::uint64_t(r) * 64, std::uint64_t(e - r) * 64, clut + r * 16);
            r = e;
        }
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::UploadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                    const std::uint32_t* pixels, std::uint32_t width, std::uint32_t height) {
    Flush();                        // what is pending draws into the old contents first
    GsDrawState state;
    state.fbp = fbp;
    state.fbw = fbw;
    state.psm = psm;
    state.width = width;
    state.height = height;
    Image* t = TargetFor(state);
    if (!t) return;
    const std::uint32_t w = std::min(width, t->width), h = std::min(height, t->height);
    const std::uint64_t bytes = std::uint64_t(w) * h * 4;
    gfx::Buffer buffer = nullptr;
    std::uint64_t offset = 0;
    void* mapped = Staging(bytes, &buffer, &offset);
    if (!mapped) return;
    for (std::uint32_t y = 0; y < h; ++y)
        std::memcpy(static_cast<std::uint8_t*>(mapped) + std::size_t(y) * w * 4, pixels + std::size_t(y) * width,
                    std::size_t(w) * 4);
    g_.Record([&](gfx::Commands* cmd) {
        Transition(cmd, *t, gfx::State::kCopyTo);
        gfx::BufferImageCopy copy{};
        copy.offset = offset;
        copy.width = w;
        copy.height = h;
        cmd->CopyToImage(buffer, t->image, &copy, 1);
        g_.Mark(cmd, kProfUpload);
    });
}

void VulkanGsRenderer::UploadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                                   const std::uint32_t* z) {
    Flush();
    Image* d = DepthFor(zbp, width, height);
    if (!d) return;
    const std::uint64_t bytes = std::uint64_t(width) * height * 4;
    gfx::Buffer buffer = nullptr;
    std::uint64_t offset = 0;
    void* mapped = Staging(bytes, &buffer, &offset);
    if (!mapped) return;
    float* out = static_cast<float*>(mapped);
    for (std::size_t i = 0; i < std::size_t(width) * height; ++i) out[i] = DepthOfZ(z[i]);
    g_.Record([&](gfx::Commands* cmd) {
        Transition(cmd, *d, gfx::State::kCopyTo);
        gfx::BufferImageCopy copy{};
        copy.offset = offset;
        copy.aspect = gfx::kDepth;
        copy.width = width;
        copy.height = height;
        cmd->CopyToImage(buffer, d->image, &copy, 1);
        g_.Mark(cmd, kProfUpload);
    });
}

}  // namespace gs
}  // namespace ps2gpu
