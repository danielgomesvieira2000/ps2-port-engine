#include "scene_renderer.h"

#include "world_vert.h"
#include "world_frag.h"
#include "world_holes_frag.h"
#include "world_detail_frag.h"
#include "world_holes_detail_frag.h"
#include "world_noclip_vert.h"
#include "world_noclip_frag.h"
#include "world_noclip_holes_frag.h"
#include "world_noclip_detail_frag.h"
#include "world_noclip_holes_detail_frag.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ps2gpu {

std::atomic<std::size_t> g_scene_pipelines_made{0}, g_scene_pipelines_asked{0};

namespace scene {
const char* WhyDeclined(Declined why) {
    static const char* const kNames[] = {"drawn", "its mesh", "its target", "its blend", "channels kept", "its image", "its filter",
                                         "its alpha test", "its place"};
    static_assert(sizeof kNames / sizeof kNames[0] == std::size_t(Declined::kCount));
    return kNames[std::size_t(why)];
}
}  // namespace scene

namespace {

constexpr gfx::Factor kOpaque = gfx::Factor::kConstant;
// The alpha that is opaque in a picture the console's renderer draws into too: 0x80 of 255.
constexpr float kSharedOpaque = 128.0f / 255.0f;

gfx::Blend BlendOf(scene::Blend blend) {
    gfx::Blend b;
    b.channels = 0xF;
    if (blend == scene::Blend::kNone) return b;
    b.on = true;
    const bool by_alpha = blend == scene::Blend::kAlpha || blend == scene::Blend::kAddAlpha || blend == scene::Blend::kSubtractAlpha;
    b.source = by_alpha ? gfx::Factor::kSourceAlpha : gfx::Factor::kOne;
    b.dest = blend == scene::Blend::kAlpha ? gfx::Factor::kOneMinusSourceAlpha : gfx::Factor::kOne;
    if (blend == scene::Blend::kSubtractAlpha || blend == scene::Blend::kSubtract) b.op = gfx::BlendOp::kReverseSubtract;
    b.source_alpha = kOpaque;
    b.dest_alpha = gfx::Factor::kZero;
    b.constant = kSharedOpaque;
    return b;
}

/* Where x, y and w of `m` times (p, 1) are all 0: the camera. */
void EyeOf(const float m[4][4], float eye[3]) {
    double a[3][4];
    const int rows[3] = {0, 1, 3};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) a[r][c] = m[c][rows[r]];
        a[r][3] = -double(m[3][rows[r]]);
    }
    eye[0] = eye[1] = eye[2] = 0.0f;
    for (int c = 0; c < 3; ++c) {
        int best = c;
        for (int r = c + 1; r < 3; ++r)
            if (std::fabs(a[r][c]) > std::fabs(a[best][c])) best = r;
        if (std::fabs(a[best][c]) < 1e-30) return;
        for (int k = 0; k < 4; ++k) std::swap(a[c][k], a[best][k]);
        for (int r = 0; r < 3; ++r) {
            if (r == c) continue;
            const double f = a[r][c] / a[c][c];
            for (int k = c; k < 4; ++k) a[r][k] -= f * a[c][k];
        }
    }
    for (int c = 0; c < 3; ++c) eye[c] = float(a[c][3] / a[c][c]);
}

}  // namespace

// --------------------------------------------------------------- its start

bool SceneRenderer::Init(gfx::PipelineCache cache, gfx::Set blank) {
    cache_ = cache, blank_ = blank;
    const auto shader = [&](const std::uint32_t* words, std::size_t bytes) { return g_.MakeShader(words, bytes); };
    if (g_.caps().clip_distance) {
        vertex_ = shader(spirv_world_vert, sizeof spirv_world_vert);
        pixel_[0] = shader(spirv_world_frag, sizeof spirv_world_frag);
        pixel_[1] = shader(spirv_world_holes_frag, sizeof spirv_world_holes_frag);
        pixel_[2] = shader(spirv_world_detail_frag, sizeof spirv_world_detail_frag);
        pixel_[3] = shader(spirv_world_holes_detail_frag, sizeof spirv_world_holes_detail_frag);
    } else {
        vertex_ = shader(spirv_world_noclip_vert, sizeof spirv_world_noclip_vert);
        pixel_[0] = shader(spirv_world_noclip_frag, sizeof spirv_world_noclip_frag);
        pixel_[1] = shader(spirv_world_noclip_holes_frag, sizeof spirv_world_noclip_holes_frag);
        pixel_[2] = shader(spirv_world_noclip_detail_frag, sizeof spirv_world_noclip_detail_frag);
        pixel_[3] = shader(spirv_world_noclip_holes_detail_frag, sizeof spirv_world_noclip_holes_detail_frag);
    }
    if (!vertex_ || !pixel_[0] || !pixel_[1] || !pixel_[2] || !pixel_[3]) return false;
    const gfx::SetLayoutEntry entries[2] = {
        {0, gfx::Binding::kStorageBuffer, gfx::kVertexStage | gfx::kFragmentStage},
        {1, gfx::Binding::kStorageBuffer, gfx::kVertexStage | gfx::kFragmentStage}};
    records_layout_ = g_.MakeSetLayout(entries, 2);
    const gfx::SetPoolSize size{gfx::Binding::kStorageBuffer, 2 * 256};
    pool_ = g_.MakeSetPool(256, &size, 1, false);
    const gfx::SetLayout layouts[3] = {images_, images_, records_layout_};
    layout_ = g_.MakePipelineLayout(layouts, 3, nullptr, 0);
    void* mapped = nullptr;
    numbers_ = g_.MakeBuffer(kDraws * 4, gfx::kUseVertices, gfx::Memory::kHost, &mapped);
    if (!records_layout_ || !pool_ || !layout_ || !numbers_ || !mapped) return false;
    for (std::uint32_t i = 0; i < kDraws; ++i) static_cast<std::uint32_t*>(mapped)[i] = i;
    g_.HostWrote(numbers_, 0, kDraws * 4);
    AskAll();
    return true;
}

SceneRenderer::~SceneRenderer() {
    {
        std::lock_guard<std::mutex> hold(lock_);
        stop_ = true;
    }
    wake_.notify_all();
    for (std::thread& t : workers_) t.join();
    for (auto& [key, made] : pipelines_) g_.Destroy(made.pipeline);
    for (Block* b : blocks_) g_.Destroy(b->buffer), delete b;
    for (Ring& ring : rings_)
        for (Chunk& c : ring.chunks) g_.Destroy(c.things), g_.Destroy(c.draws);
    g_.Destroy(numbers_);
    g_.Destroy(pool_);
    g_.Destroy(layout_);
    g_.Destroy(records_layout_);
    g_.Destroy(vertex_);
    for (gfx::Shader s : pixel_) g_.Destroy(s);
}

// -------------------------------------------------------------- pipelines

gfx::Pipeline SceneRenderer::Make(std::uint32_t key, std::uint32_t samples) {
    const gfx::VertexBuffer buffers[2] = {{0, sizeof(scene::Vertex)}, {1, 4, true}};
    const gfx::VertexField fields[5] = {{0, 0, gfx::Format::kRgb32Float, 0},
                                        {1, 0, gfx::Format::kRgb32Float, 12},
                                        {2, 0, gfx::Format::kRgba8, 24},
                                        {3, 0, gfx::Format::kRg32Float, 28},
                                        {4, 1, gfx::Format::kR32Uint, 0}};
    gfx::GraphicsDesc d;
    d.vertex = vertex_;
    d.fragment = pixel_[(key & kHoles ? 1 : 0) | (key & kDetail ? 2 : 0)];
    d.layout = layout_;
    d.vertex_buffers = buffers, d.vertex_buffer_count = 2;
    d.vertex_fields = fields, d.vertex_field_count = 5;
    d.samples = samples;
    d.blend = BlendOf(scene::Blend(key & 7));
    d.depth_test = true, d.depth_write = true, d.depth_compare = gfx::Compare::kGreaterOrEqual;
    if (g_.caps().states_in_pipelines) {
        const auto test = scene::DepthTest((key >> kDepthShift) & 3);
        d.depth_write = (key & kDepthWrites) != 0;
        d.depth_test = test != scene::DepthTest::kAlways || d.depth_write;
        d.depth_compare = test == scene::DepthTest::kAlways ? gfx::Compare::kAlways
                          : test == scene::DepthTest::kNearer ? gfx::Compare::kGreater : gfx::Compare::kGreaterOrEqual;
    } else {
        d.set_depth_stencil = true;
    }
    return g_.MakeGraphicsPipeline(d, cache_);
}

void SceneRenderer::Work() {
    std::unique_lock<std::mutex> hold(lock_);
    for (;;) {
        wake_.wait(hold, [&] { return stop_ || !queue_.empty(); });
        if (stop_) return;
        const std::uint32_t key = queue_.front(), samples = key & kSamples ? samples_ : 1;
        queue_.pop_front();
        ++working_;
        hold.unlock();
        const gfx::Pipeline made = Make(key, samples);
        hold.lock();
        --working_;
        Made& entry = pipelines_[key];
        entry.pipeline = made, entry.done = true;
        if (entry.waited) g_scene_pipelines_made.fetch_add(1);
        wake_.notify_all();
    }
}

void SceneRenderer::Ask(std::uint32_t key, bool waited) {
    // (lock_ held)
    auto [at, fresh] = pipelines_.try_emplace(key);
    if (!fresh) return;
    at->second.waited = waited;
    if (waited) g_scene_pipelines_asked.fetch_add(1);
    queue_.push_back(key);
}

void SceneRenderer::AskAll() {
    {
        std::lock_guard<std::mutex> hold(lock_);
        for (const std::uint32_t detail : {0u, kDetail})
            for (std::uint32_t blend = 0; blend < std::uint32_t(scene::Blend::kCount); ++blend)
                for (const std::uint32_t holes : {0u, kHoles}) {
                    const std::uint32_t key = blend | holes | detail | (samples_ > 1 ? kSamples : 0u);
                    if (!g_.caps().states_in_pipelines) Ask(key, !detail);
                    else
                        for (const std::uint32_t write : {0u, kDepthWrites})
                            Ask(key | std::uint32_t(scene::DepthTest::kNearerOrEqual) << kDepthShift | write, !detail);
                }
    }
    if (workers_.empty()) {
        const unsigned n = std::clamp(std::thread::hardware_concurrency() / 4, 1u, 4u);
        for (unsigned i = 0; i < n; ++i) workers_.emplace_back([this] { Work(); });
    }
    wake_.notify_all();
}

void SceneRenderer::SetSamples(std::uint32_t samples) {
    if (samples == samples_) return;
    {
        std::unique_lock<std::mutex> hold(lock_);
        for (const std::uint32_t key : queue_) {        // (not begun: not to be made)
            auto at = pipelines_.find(key);
            if (at->second.waited) g_scene_pipelines_made.fetch_add(1);
            pipelines_.erase(at);
        }
        queue_.clear();
        wake_.wait(hold, [&] { return working_ == 0; });
        for (auto& [key, made] : pipelines_) g_.Destroy(made.pipeline);
        pipelines_.clear();
        samples_ = samples;
    }
    known_.fill(nullptr);
    AskAll();
}

gfx::Pipeline SceneRenderer::PipelineFor(std::uint32_t key) {
    gfx::Pipeline& known = known_[key];
    if (known) return known;
    std::unique_lock<std::mutex> hold(lock_);
    auto at = pipelines_.find(key);
    if (at == pipelines_.end()) {
        Ask(key, false);
        at = pipelines_.find(key);
    }
    if (!at->second.done) {
        // (the next one made)
        const auto queued = std::find(queue_.begin(), queue_.end(), key);
        if (queued != queue_.end()) queue_.erase(queued), queue_.push_front(key);
        wake_.notify_all();
        wake_.wait(hold, [&] { return at->second.done; });
    }
    return known = at->second.pipeline;
}

// ----------------------------------------------------------------- meshes

void SceneRenderer::UploadMesh(std::uint64_t key, const scene::Vertex* vertices, std::size_t count, const std::uint32_t* indices,
                               std::size_t index_count) {
    if (!count || !index_count || meshes_.count(key)) return;
    const std::uint64_t stride = sizeof(scene::Vertex);
    const std::uint64_t vertex_bytes = count * stride, index_bytes = index_count * 4, most = vertex_bytes + index_bytes + stride + 4;
    Block* block = blocks_.empty() ? nullptr : blocks_.back();
    if (!block || block->used + most > block->size) {
        block = new Block;
        block->size = std::max<std::uint64_t>(std::uint64_t(16) << 20, most);
        void* mapped = nullptr;
        block->buffer = g_.MakeBuffer(block->size, gfx::kUseVertices | gfx::kUseIndices, gfx::Memory::kHost, &mapped);
        if (!block->buffer || !mapped) {
            g_.Destroy(block->buffer);
            delete block;
            return;
        }
        block->mapped = static_cast<std::uint8_t*>(mapped);
        blocks_.push_back(block);
    }
    Mesh mesh;
    mesh.block = block;
    const std::uint64_t vertex_at = (block->used + stride - 1) / stride * stride;
    const std::uint64_t index_at = (vertex_at + vertex_bytes + 3) & ~std::uint64_t(3);
    mesh.base = std::int32_t(vertex_at / stride);
    mesh.first = std::uint32_t(index_at / 4), mesh.count = std::uint32_t(index_count);
    std::memcpy(block->mapped + vertex_at, vertices, vertex_bytes);
    std::memcpy(block->mapped + index_at, indices, index_bytes);
    g_.HostWrote(block->buffer, vertex_at, index_at + index_bytes - vertex_at);
    mesh.least_alpha = 255;
    for (std::size_t i = 0; i < index_count; ++i) mesh.least_alpha = std::min<std::uint32_t>(mesh.least_alpha, vertices[indices[i]].colour[3]);
    block->used = index_at + index_bytes;
    ++block->live;
    meshes_.emplace(key, mesh);
}

void SceneRenderer::ReleaseMesh(std::uint64_t key) {
    auto found = meshes_.find(key);
    if (found == meshes_.end()) return;
    Block* block = found->second.block;
    meshes_.erase(found);
    g_.AfterSubmit([this, block] {
        if (--block->live || block == blocks_.back()) return;
        blocks_.erase(std::find(blocks_.begin(), blocks_.end(), block));
        g_.Destroy(block->buffer);
        delete block;
    });
}

// ------------------------------------------------------------------ draws

void SceneRenderer::Add(const scene::Draw& draw, const Images& images, float picture_width, float picture_height) {
    auto found = meshes_.find(draw.mesh);
    if (found == meshes_.end()) return;
    const scene::Thing& t = draw.thing;
    const scene::Material& m = draw.material;
    if (things_.empty() || picture_width != last_picture_[0] || picture_height != last_picture_[1] ||
        std::memcmp(&t, &last_thing_, sizeof t) != 0) {
        std::memcpy(&last_thing_, &t, sizeof t);
        last_picture_[0] = picture_width, last_picture_[1] = picture_height;
        ThingRecord r{};
        for (int c = 0; c < 4; ++c) {
            const float* from = t.to_picture[c];
            r.to_clip[c][0] = from[0] * (2.0f / picture_width) - from[3];
            r.to_clip[c][1] = from[1] * (2.0f / picture_height) - from[3];
            r.to_clip[c][2] = from[2], r.to_clip[c][3] = from[3];
        }
        for (int c = 0; c < 3; ++c) r.uv_x[c] = t.uv[c][0], r.uv_y[c] = t.uv[c][1];
        r.uv_x[3] = t.nearest, r.uv_y[3] = t.farthest;
        for (int l = 0; l < 3; ++l)
            r.ambient[l] = t.ambient[l], r.light[l] = t.light[l], r.colour[l] = t.colour[l], r.light_place[l] = t.light_place[l];
        r.ambient[3] = t.reach, r.light[3] = t.fog_far, r.colour[3] = t.fog_scale;
        std::memcpy(r.tint, t.tint, sizeof r.tint);
        r.light_place[3] = t.lit == scene::Thing::kPixels ? 1.0f : t.lit == scene::Thing::kVertices ? 0.0f : -1.0f;
        EyeOf(t.to_picture, r.eye);
        r.eye[3] = t.whole_places ? 1.0f : 0.0f;
        r.picture[0] = picture_width, r.picture[1] = picture_height;
        for (int l = 0; l < 4; ++l) r.bounds[l] = t.bounds[l] * 2.0f / (l & 1 ? picture_height : picture_width) - 1.0f;
        things_.push_back(r);
    }
    const Mesh& mesh = found->second;
    DrawRecord d{};
    d.thing = std::uint32_t(things_.size() - 1);
    // (a test no pixel of this mesh fails is none: what is hidden is then not shaded)
    bool holes = m.alpha_least > 0 || m.alpha_most < 255;
    if (holes && m.alpha_most == 255 && m.alpha_least <= 1) {
        const std::uint32_t image = m.textured ? images.least_alpha : 128;
        if (float(mesh.least_alpha) * draw.alpha_unit * t.tint[3] >= 2.0f && image >= 128) holes = false;
    }
    d.flags = (m.textured ? 1u : 0u) | (m.fogged ? 2u : 0u) | (m.clamp_x ? 32u : 0u) |
              (m.clamp_y ? 64u : 0u) | std::uint32_t(m.filter) << 2 | std::uint32_t(std::min<int>(m.anisotropy, 16)) << 8 | std::uint32_t(m.alpha_least) << 16 |
              std::uint32_t(m.alpha_most) << 24;
    d.amount = m.blend == scene::Blend::kAdd || m.blend == scene::Blend::kSubtract ? m.amount : 1.0f;
    d.alpha = m.blend == scene::Blend::kNone ? kSharedOpaque / 128.0f : 1.0f / 128.0f;
    for (int l = 0; l < 3; ++l) d.fog_colour[l] = m.fog_colour[l] * 255.0f;
    d.fog_colour[3] = images.opaque;
    d.image[0] = float(images.width), d.image[1] = float(images.height);
    d.image[2] = 1.0f / d.image[0], d.image[3] = 1.0f / d.image[1];
    d.unit[0] = 255.0f * draw.colour_unit, d.unit[1] = 255.0f * draw.alpha_unit;
    records_.push_back(d);
    std::uint32_t key = std::uint32_t(m.blend) | (holes ? kHoles : 0u) | (images.detail ? kDetail : 0u);
    draws_.push_back({&mesh, images.image ? images.image : blank_, images.detail ? images.detail : blank_, key, m.depth, m.depth_write});
}

SceneRenderer::Chunk* SceneRenderer::Room(std::uint32_t things, std::uint32_t draws, std::uint32_t* first_thing,
                                          std::uint32_t* first_draw) {
    Ring& ring = rings_[g_.slot()];
    if (!ring.reset_pending) {
        ring.reset_pending = true;
        g_.AfterSubmit([&ring] { ring.chunk = 0, ring.things = ring.draws = 0, ring.reset_pending = false; });
    }
    if (ring.chunk < ring.chunks.size() && (ring.things + things > kThings || ring.draws + draws > kDraws))
        ++ring.chunk, ring.things = ring.draws = 0;
    if (ring.chunk == ring.chunks.size()) {
        Chunk c;
        void *a = nullptr, *b = nullptr;
        c.things = g_.MakeBuffer(kThings * sizeof(ThingRecord), gfx::kUseStorage, gfx::Memory::kHost, &a);
        c.draws = g_.MakeBuffer(kDraws * sizeof(DrawRecord), gfx::kUseStorage, gfx::Memory::kHost, &b);
        c.set = a && b ? g_.MakeSet(pool_, records_layout_) : nullptr;
        if (!c.set) {
            g_.Destroy(c.things), g_.Destroy(c.draws);
            return nullptr;
        }
        c.things_at = static_cast<std::uint8_t*>(a), c.draws_at = static_cast<std::uint8_t*>(b);
        const gfx::SetWrite writes[2] = {gfx::SetWrite::Data(0, c.things), gfx::SetWrite::Data(1, c.draws)};
        g_.WriteSet(c.set, writes, 2);
        ring.chunks.push_back(c);
        ring.things = ring.draws = 0;
    }
    *first_thing = ring.things, *first_draw = ring.draws;
    ring.things += things, ring.draws += draws;
    return &ring.chunks[ring.chunk];
}

std::size_t SceneRenderer::Record(gfx::Commands* cmd, std::uint32_t samples, bool* read_depth, bool* wrote_depth) {
    const bool baked = g_.caps().states_in_pipelines;
    gfx::Pipeline pipeline = nullptr;
    gfx::Set image = nullptr, detail = nullptr;
    gfx::Buffer meshes = nullptr;
    int test = -1, write = -1;
    std::size_t drawn = 0;
    if (!baked) {
        cmd->SetStencilTest(false);
        cmd->SetStencil({false, gfx::Compare::kAlways, 0, 0, 0});
    }
    for (std::size_t at = 0; at < draws_.size();) {
        // (as many as a chunk holds: a picture's are one or two such lots)
        const std::size_t n = std::min<std::size_t>(draws_.size() - at, kThings);
        const std::uint32_t low = records_[at].thing, things = records_[at + n - 1].thing + 1 - low;
        std::uint32_t first_thing = 0, first_draw = 0;
        Chunk* chunk = Room(things, std::uint32_t(n), &first_thing, &first_draw);
        if (!chunk) break;
        for (std::size_t i = at; i < at + n; ++i) records_[i].thing += first_thing - low;
        std::memcpy(chunk->things_at + first_thing * sizeof(ThingRecord), &things_[low], things * sizeof(ThingRecord));
        std::memcpy(chunk->draws_at + first_draw * sizeof(DrawRecord), &records_[at], n * sizeof(DrawRecord));
        g_.HostWrote(chunk->things, first_thing * sizeof(ThingRecord), things * sizeof(ThingRecord));
        g_.HostWrote(chunk->draws, first_draw * sizeof(DrawRecord), n * sizeof(DrawRecord));
        cmd->BindSets(gfx::Point::kGraphics, layout_, 2, 1, &chunk->set);
        for (std::size_t i = 0; i < n; ++i) {
            const Waiting_& d = draws_[at + i];
            std::uint32_t key = d.pipeline | (samples > 1 ? kSamples : 0u);
            const bool always = d.depth == scene::DepthTest::kAlways;
            if (baked) {
                key |= std::uint32_t(d.depth) << kDepthShift | (d.depth_write ? kDepthWrites : 0u);
            } else {
                const int want = always ? (d.depth_write ? 1 : 0) : d.depth == scene::DepthTest::kNearer ? 2 : 3;
                if (want != test) {
                    test = want;
                    cmd->SetDepthTest(want != 0);
                    cmd->SetDepthCompare(want <= 1 ? gfx::Compare::kAlways : want == 2 ? gfx::Compare::kGreater : gfx::Compare::kGreaterOrEqual);
                }
                if (int(d.depth_write) != write) cmd->SetDepthWrite((write = d.depth_write) != 0);
            }
            *read_depth |= !always, *wrote_depth |= d.depth_write;
            const gfx::Pipeline wanted = PipelineFor(key);
            if (!wanted) continue;
            if (wanted != pipeline) cmd->BindPipeline(gfx::Point::kGraphics, pipeline = wanted);
            if (d.image != image) cmd->BindSets(gfx::Point::kGraphics, layout_, 0, 1, &(image = d.image));
            if (d.detail != detail) cmd->BindSets(gfx::Point::kGraphics, layout_, 1, 1, &(detail = d.detail));
            if (d.mesh->block->buffer != meshes) {
                meshes = d.mesh->block->buffer;
                const gfx::Buffer buffers[2] = {meshes, numbers_};
                const std::uint64_t offsets[2] = {0, 0};
                cmd->BindVertexBuffers(2, buffers, offsets, nullptr);
                cmd->BindIndices(meshes, 0);
            }
            cmd->DrawIndexed(d.mesh->count, d.mesh->first, d.mesh->base, 1, first_draw + std::uint32_t(i));
            ++drawn;
        }
        at += n;
    }
    Drop();
    return drawn;
}

}  // namespace ps2gpu
