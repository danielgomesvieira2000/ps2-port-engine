#include "scene_motion.h"
#include "gpu_shared.h"

#include "figure_motion_vert.h"
#include "figure_motion_frag.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ps2gpu {

SceneMotion::~SceneMotion() {
    Forget();
    for (Ring& r : rings_)
        for (Chunk& c : r.chunks) g_.Destroy(c.buffer);
    g_.Destroy(pool_), g_.Destroy(draw_), g_.Destroy(layout_), g_.Destroy(rows_layout_), g_.Destroy(vertex_), g_.Destroy(pixel_);
}

void SceneMotion::Forget() {
    g_.Destroy(view_), g_.Destroy(image_), g_.Destroy(depth_view_), g_.Destroy(depth_);
    view_ = depth_view_ = nullptr, image_ = depth_ = nullptr, w_ = h_ = 0;
    state_ = depth_state_ = gfx::State::kUndefined;
}

bool SceneMotion::Init(gfx::PipelineCache cache) {
    if (ready_ || failed_) return ready_;
    failed_ = true;
    vertex_ = g_.MakeShader(spirv_figure_motion_vert, sizeof spirv_figure_motion_vert);
    pixel_ = g_.MakeShader(spirv_figure_motion_frag, sizeof spirv_figure_motion_frag);
    if (!vertex_ || !pixel_) return false;
    const gfx::SetLayoutEntry rows{0, gfx::Binding::kStorageBuffer, gfx::kVertexStage};
    if (!(rows_layout_ = g_.MakeSetLayout(&rows, 1))) return false;
    const gfx::PushRange push[2] = {{gfx::kVertexStage, 0, 16}, {gfx::kFragmentStage, 16, 8}};
    if (!(layout_ = g_.MakePipelineLayout(&rows_layout_, 1, push, 2))) return false;
    const gfx::VertexBuffer buffer{0, std::uint32_t(sizeof(scene::FigureVertex))};
    const gfx::VertexField fields[3] = {{0, 0, gfx::Format::kRgb32Float, 0}, {1, 0, gfx::Format::kRgba32Float, 32}, {2, 0, gfx::Format::kR32Uint, 48}};
    gfx::GraphicsDesc d;
    d.vertex = vertex_, d.fragment = pixel_, d.layout = layout_;
    d.vertex_buffers = &buffer, d.vertex_buffer_count = 1;
    d.vertex_fields = fields, d.vertex_field_count = 3;
    d.depth_test = d.depth_write = true, d.depth_compare = gfx::Compare::kGreaterOrEqual;
    if (!(draw_ = g_.MakeGraphicsPipeline(d, cache))) return false;
    const gfx::SetPoolSize one{gfx::Binding::kStorageBuffer, 64};
    if (!(pool_ = g_.MakeSetPool(64, &one, 1, false))) return false;
    failed_ = false, ready_ = true;
    return true;
}

SceneMotion::Chunk* SceneMotion::Room() {
    Ring& ring = rings_[g_.slot()];
    if (!ring.reset_pending) {
        ring.reset_pending = true;
        g_.AfterSubmit([&ring] { ring.used = 0, ring.reset_pending = false; });
    }
    if (ring.used >= 8) return nullptr;
    if (ring.used == ring.chunks.size()) {
        Chunk c;
        void* mapped = nullptr;
        c.buffer = g_.MakeBuffer(kBytes, gfx::kUseStorage, gfx::Memory::kHost, &mapped);
        c.rows = mapped ? g_.MakeSet(pool_, rows_layout_) : nullptr;
        if (!c.rows) return g_.Destroy(c.buffer), nullptr;
        c.mapped = static_cast<std::uint8_t*>(mapped);
        const gfx::SetWrite write = gfx::SetWrite::Data(0, c.buffer);
        g_.WriteSet(c.rows, &write, 1);
        ring.chunks.push_back(c);
    }
    return &ring.chunks[ring.used++];
}

gfx::View SceneMotion::Record(gfx::Commands* cmd, const SceneRenderer::Casters& casters, const How& how, std::uint32_t div) {
    Before& before = before_[std::clamp(how.view, 0, 4)];
    if (wait_ && --wait_) return nullptr;
    if (!ready_ || casters.meshes.empty() || !how.area.extent.width || !how.area.extent.height) {
        before = Before{};
        return nullptr;
    }
    // This picture's: its view (a place the camera sees to -1 to 1 over the picture's part, times the distance; the distance), its meshes.
    Before now;
    const float (*m)[4] = casters.view.to_picture;
    for (int l = 0; l < 4; ++l) {
        const float w = m[l][3];
        for (int c = 0; c < 2; ++c) {
            const float per = how.viewport[c] / casters.picture[c], from = float(c ? how.area.offset.y : how.area.offset.x),
                        size = float(c ? how.area.extent.height : how.area.extent.width);
            now.view[4 * c + l] = ((m[l][c] - casters.view.corner[c] * w) * per - from * w) * 2.0f / size - w;
        }
        now.view[8 + l] = w;
    }
    now.known = true, now.rows = casters.rows;
    struct Draw { const SceneRenderer::Caster* caster; const Was* is; const Was* was; };
    std::vector<Draw> draws;
    std::map<Mesh, std::uint32_t> times;
    for (const SceneRenderer::Caster& c : casters.meshes) {
        Mesh key{c.buffer, c.base, c.first, c.count, 0};
        key.nth = times[key]++;
        Was& is = now.meshes[key];
        is.row = c.first_row, is.rows = c.rows;
        for (int l = 0; l < 3; ++l) is.middle[l] = 0.5f * (c.low[l] + c.high[l]);
        const auto had = before.meshes.find(key);
        const bool good = !how.cut && before.known && had != before.meshes.end() && had->second.rows == c.rows;
        draws.push_back({&c, &is, good ? &had->second : nullptr});
    }
    if (how.cut || !before.known) {
        before = std::move(now);
        return nullptr;
    }
    const std::uint32_t w = (how.area.extent.width + div - 1) / div, h = (how.area.extent.height + div - 1) / div;
    if (w > w_ || h > h_) {
        // (it only grows, as the views of a split screen come one after the other)
        const std::uint32_t wide = std::max(w, w_), high = std::max(h, h_);
        g_.AfterSubmit([this, a = view_, b = image_, c = depth_view_, d = depth_] { g_.Destroy(a), g_.Destroy(b), g_.Destroy(c), g_.Destroy(d); });
        view_ = depth_view_ = nullptr, image_ = depth_ = nullptr;
        state_ = depth_state_ = gfx::State::kUndefined;
        gfx::ImageDesc image;
        image.width = w_ = wide, image.height = h_ = high;
        image.format = gfx::Format::kRgba8, image.use = gfx::kUseColour | gfx::kUseSampled;
        image.alone = true;
        gfx::ImageDesc deep = image;
        deep.format = gfx::Format::kDepth32Stencil8, deep.use = gfx::kUseDepth;
        if (NoMemory("motion") || g_.MakeImage(image, &image_) != gfx::Made::kYes || g_.MakeImage(deep, &depth_) != gfx::Made::kYes ||
            !(view_ = g_.MakeView(image_, image.format, gfx::kColour, 1)) || !(depth_view_ = g_.MakeView(depth_, deep.format, gfx::kDepth | gfx::kStencil, 1))) {
            Forget();                       // (what was made of them: nothing has drawn with it yet)
            for (Before& b : before_) b = Before{};
            wait_ = kAskAgain;
            return nullptr;
        }
    }
    Chunk* chunk = Room();
    const std::size_t is_floats = casters.rows.size(), was_floats = before.rows.size();
    if (!chunk || (24 + is_floats + was_floats + is_floats) * 4 > kBytes) {
        before = std::move(now);
        return nullptr;
    }
    // The rows: the two views, the bones as they are, as they were; and for what was not there before (or goes as one piece) the
    // bones as they are, put where they were.
    float* const to = reinterpret_cast<float*>(chunk->mapped);
    std::copy(now.view, now.view + 12, to), std::copy(before.view, before.view + 12, to + 12);
    std::copy(casters.rows.begin(), casters.rows.end(), to + 24);
    std::copy(before.rows.begin(), before.rows.end(), to + 24 + is_floats);
    const std::uint32_t is_at = 6, was_at = 6 + std::uint32_t(is_floats / 4);
    std::uint32_t own_at = was_at + std::uint32_t(was_floats / 4);
    // A place the camera sees now, to where it was from the camera before if it stood still. (The figures' z is behind the camera; `back` has it ahead.)
    const auto still = [&](const float* p, float* out) {
        const float v[4] = {p[0], p[1], -p[2], 1.0f};
        for (int r = 0; r < 3; ++r) {
            float sum = 0;
            for (int l = 0; l < 4; ++l) sum += how.back[4 * r + l] * v[l];
            out[r] = r == 2 ? -sum : sum;
        }
    };
    const auto turned = [&](const float* p, float* out) {           // (a direction)
        const float none[3] = {};
        float a[3], b[3];
        still(p, a), still(none, b);
        for (int l = 0; l < 3; ++l) out[l] = a[l] - b[l];
    };
    std::vector<std::uint32_t> was_rows(draws.size());
    for (std::size_t i = 0; i < draws.size();) {
        // (the meshes of one figure come one after the other, under one light)
        std::size_t end = i;
        float moved[3] = {}, all = 0;
        bool limbs = !how.whole;
        for (; end < draws.size() && !std::memcmp(&draws[end].caster->light, &draws[i].caster->light, sizeof(scene::FigureLight)); ++end) {
            const Draw& d = draws[end];
            if (!d.was) continue;
            float at[3];
            still(d.is->middle, at);
            const float by[3] = {d.was->middle[0] - at[0], d.was->middle[1] - at[1], d.was->middle[2] - at[2]};
            const float weight = float(d.caster->count);
            for (int l = 0; l < 3; ++l) moved[l] += by[l] * weight;
            all += weight;
        }
        for (int l = 0; l < 3 && all > 0; ++l) moved[l] /= all;
        // (put somewhere else, or another one's place in the order: as if it stood)
        const bool jumped = moved[0] * moved[0] + moved[1] * moved[1] + moved[2] * moved[2] > 80.0f * 80.0f;
        static const bool log = std::getenv("PS2HOST_MOTION_LOG") != nullptr;
        if (log) std::fprintf(stderr, "[motion] view %d: meshes %zu to %zu, %d known, at %.0f %.0f %.0f, moved %.1f %.1f %.1f%s\n", how.view, i, end, int(all > 0), double(draws[i].is->middle[0]), double(draws[i].is->middle[1]), double(draws[i].is->middle[2]), double(moved[0]), double(moved[1]), double(moved[2]), jumped ? ", jumped" : "");
        if (jumped) moved[0] = moved[1] = moved[2] = 0, limbs = false;
        for (; i < end; ++i) {
            const Draw& d = draws[i];
            if (limbs && d.was) {
                was_rows[i] = was_at + d.was->row;
                continue;
            }
            if (i && draws[i - 1].is->row == d.is->row && was_rows[i - 1] >= own_at - d.is->rows && was_rows[i - 1] < own_at && !limbs) {
                was_rows[i] = was_rows[i - 1];
                continue;
            }
            if ((std::size_t(own_at) + d.is->rows) * 16 > kBytes) {
                was_rows[i] = is_at + d.is->row;
                continue;
            }
            was_rows[i] = own_at;
            const float* from = &casters.rows[std::size_t(d.is->row) * 4];
            float* put = to + std::size_t(own_at) * 4;
            for (std::uint32_t r = 0; r < d.is->rows; ++r) {
                float out[3];
                if (r % 4 == 3) {
                    still(from + r * 4, out);
                    for (int l = 0; l < 3; ++l) out[l] += moved[l];
                } else {
                    turned(from + r * 4, out);
                }
                put[r * 4] = out[0], put[r * 4 + 1] = out[1], put[r * 4 + 2] = out[2], put[r * 4 + 3] = from[r * 4 + 3];
            }
            own_at += d.is->rows;
        }
    }
    g_.HostWrote(chunk->buffer, 0, std::size_t(own_at) * 16);

    const std::uint32_t aspects = gfx::kDepth | gfx::kStencil;
    cmd->Move(image_, gfx::kColour, 1, state_, gfx::State::kColourTarget, gfx::kComputeStage);
    cmd->Move(depth_, aspects, 1, depth_state_, gfx::State::kDepthTarget, gfx::kComputeStage);
    gfx::Attachment colour, depth;
    colour.view = view_, colour.load = gfx::Load::kClear, colour.store = gfx::Store::kKeep;
    depth.view = depth_view_, depth.load = gfx::Load::kClear, depth.store = gfx::Store::kAny;
    gfx::Pass pass;
    pass.area = {{0, 0}, {w, h}}, pass.whole = {w_, h_}, pass.colour = &colour, pass.depth = &depth;
    cmd->BeginPass(pass);
    cmd->BindPipeline(gfx::Point::kGraphics, draw_);
    cmd->BindSets(gfx::Point::kGraphics, layout_, 0, 1, &chunk->rows);
    cmd->SetViewport({0, 0, float(how.area.extent.width) / float(div), float(how.area.extent.height) / float(div), 0, 1});
    cmd->SetScissor({{0, 0}, {w, h}});
    const float half_size[2] = {0.5f * float(how.area.extent.width), 0.5f * float(how.area.extent.height)};
    cmd->Push(layout_, gfx::kFragmentStage, 16, 8, half_size);
    gfx::Buffer meshes = nullptr;
    for (std::size_t i = 0; i < draws.size(); ++i) {
        const SceneRenderer::Caster& c = *draws[i].caster;
        if (c.buffer != meshes) {
            meshes = c.buffer;
            const std::uint64_t none = 0;
            cmd->BindVertexBuffers(1, &meshes, &none, nullptr);
            cmd->BindIndices(meshes, 0);
        }
        const std::uint32_t which[4] = {0, is_at + c.first_row - c.first_bone, was_rows[i] - c.first_bone, 0};
        cmd->Push(layout_, gfx::kVertexStage, 0, 16, which);
        cmd->DrawIndexed(c.count, c.first, c.base);
    }
    cmd->EndPass();
    cmd->Move(image_, gfx::kColour, 1, gfx::State::kColourTarget, state_ = gfx::State::kStorage, gfx::kComputeStage);
    depth_state_ = gfx::State::kDepthTarget;
    before = std::move(now);
    return view_;
}

}  // namespace ps2gpu
