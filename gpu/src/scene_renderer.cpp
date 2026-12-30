#include "scene_renderer.h"
#include "gpu_shared.h"

#include "world_vert.h"
#include "world_frag.h"
#include "world_holes_frag.h"
#include "world_detail_frag.h"
#include "world_holes_detail_frag.h"
#include "figure_vert.h"
#include "figure_frag.h"
#include "figure_holes_frag.h"
#include "figure_detail_frag.h"
#include "figure_holes_detail_frag.h"
#include "flat_vert.h"
#include "flat_frag.h"
#include "flat_holes_frag.h"
#include "flat_under_frag.h"
#include "world_under_frag.h"
#include "world_noclip_under_frag.h"
#include "world_soft_frag.h"
#include "world_noclip_soft_frag.h"
#include "world_noclip_vert.h"
#include "world_noclip_frag.h"
#include "world_noclip_holes_frag.h"
#include "world_noclip_detail_frag.h"
#include "world_noclip_holes_detail_frag.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ps2gpu {

std::atomic<std::size_t> g_scene_pipelines_made{0}, g_scene_pipelines_asked{0}, g_scene_pipelines_done{0};
std::atomic<bool> g_scene_broken{false};
bool SceneBroken() { return g_scene_broken.load(std::memory_order_relaxed); }

namespace scene {
namespace {
std::mutex g_room_lights_lock;
/* The lights the drawing may still name, each room's own: a room whose lamps are steady puts no new one, and its last stays however
   many another room puts meanwhile. */
struct RoomLights {
    std::deque<std::shared_ptr<const RoomLight>> known;         // the newest last
    std::size_t unread = 0;                                     // put since one was last asked for
} g_room_lights[RoomLight::kSlots];
}  // namespace

void PutRoomLight(std::shared_ptr<const RoomLight> light) {
    if (!light || light->slot >= RoomLight::kSlots) return;
    // (the drawing may be a queue's length behind; where nobody draws with them, a few are enough)
    constexpr std::size_t kMost = 40, kUnread = 4;
    std::lock_guard<std::mutex> hold(g_room_lights_lock);
    RoomLights& of = g_room_lights[light->slot];
    of.known.push_back(std::move(light));
    const std::size_t most = ++of.unread > kMost ? kUnread : kMost;
    while (of.known.size() > most) of.known.pop_front();
}
std::shared_ptr<const RoomLight> FindRoomLight(std::uint32_t number) {
    constexpr std::size_t kBefore = 3;                          // (a picture may be drawn again)
    std::lock_guard<std::mutex> hold(g_room_lights_lock);
    for (RoomLights& of : g_room_lights)
        for (std::size_t i = of.known.size(); i-- > 0;) {
            if (of.known[i]->number != number) continue;
            std::shared_ptr<const RoomLight> found = of.known[i];
            // (the drawing goes on from here: those before it are not asked for any more)
            for (; i > kBefore; --i) of.known.pop_front();
            of.unread = 0;
            return found;
        }
    static int told = 0;
    if (told++ < 5) std::fprintf(stderr, "[ps2gpu] a room's light (%u) not known any more: drawn without its lamps\n", number);
    return nullptr;
}
void RoomLight::Lamp::BeamWay(float way[3], float across[3]) const {
    way[0] = facing[0], way[1] = facing[1], way[2] = facing[2];
    if (way[0] == 0 && way[1] == 0 && way[2] == 0) way[1] = -1;     // (to all sides: down)
    else way[1] -= sinks;
    const float l = std::max(std::sqrt(way[0] * way[0] + way[1] * way[1] + way[2] * way[2]), 1e-3f);
    for (int k = 0; k < 3; ++k) way[k] /= l;
    // (across it and level; across it and to the side where it goes up or down)
    if (std::fabs(way[1]) < 0.9f) across[0] = way[2], across[1] = 0, across[2] = -way[0];
    else across[0] = 0, across[1] = -way[2], across[2] = way[1];
    const float a = std::sqrt(across[0] * across[0] + across[1] * across[1] + across[2] * across[2]);
    for (int k = 0; k < 3; ++k) across[k] /= a;
}

float RoomLight::Seen(const Lamp& lamp, const float place[3]) const {
    if (lamp.column < 0 || !grid || !grid->columns || std::uint32_t(lamp.column) >= grid->columns) return 1.0f;
    std::uint32_t at[3], next[3];
    float part[3];
    for (int l = 0; l < 3; ++l) {
        const float x = std::clamp((place[l] + grid_from[l] - grid->low[l]) / grid->step, 0.0f, float(grid->count[l] - 1));
        at[l] = std::min(std::uint32_t(x), grid->count[l] - 1), next[l] = std::min(at[l] + 1, grid->count[l] - 1), part[l] = x - float(at[l]);
    }
    float sum = 0.0f;
    for (int c = 0; c < 8; ++c) {
        const std::uint32_t x = c & 1 ? next[0] : at[0], y = c & 2 ? next[1] : at[1], z = c & 4 ? next[2] : at[2];
        const float by = (c & 1 ? part[0] : 1 - part[0]) * (c & 2 ? part[1] : 1 - part[1]) * (c & 4 ? part[2] : 1 - part[2]);
        if (by > 0) sum += by * float(grid->seen[((std::size_t(z) * grid->count[1] + y) * grid->count[0] + x) * grid->columns + std::size_t(lamp.column)]);
    }
    return sum / 255.0f;
}
const char* WhyDeclined(Declined why) {
    static const char* const kNames[] = {"drawn", "its mesh", "its target", "its blend", "channels kept", "its image", "its filter",
                                         "its alpha test", "its place", "its bones"};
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
    if (blend == scene::Blend::kDepthAlone) b.channels = 0;
    if (blend == scene::Blend::kNone || blend == scene::Blend::kDepthAlone) return b;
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
    figure_vertex_ = shader(spirv_figure_vert, sizeof spirv_figure_vert);
    figure_pixel_[0] = shader(spirv_figure_frag, sizeof spirv_figure_frag);
    figure_pixel_[1] = shader(spirv_figure_holes_frag, sizeof spirv_figure_holes_frag);
    figure_pixel_[2] = shader(spirv_figure_detail_frag, sizeof spirv_figure_detail_frag);
    figure_pixel_[3] = shader(spirv_figure_holes_detail_frag, sizeof spirv_figure_holes_detail_frag);
    flat_vertex_ = shader(spirv_flat_vert, sizeof spirv_flat_vert);
    flat_pixel_[0] = shader(spirv_flat_frag, sizeof spirv_flat_frag);
    flat_pixel_[1] = shader(spirv_flat_holes_frag, sizeof spirv_flat_holes_frag);
    under_[0] = g_.caps().clip_distance ? shader(spirv_world_under_frag, sizeof spirv_world_under_frag)
                                        : shader(spirv_world_noclip_under_frag, sizeof spirv_world_noclip_under_frag);
    soft_ = g_.caps().clip_distance ? shader(spirv_world_soft_frag, sizeof spirv_world_soft_frag)
                                    : shader(spirv_world_noclip_soft_frag, sizeof spirv_world_noclip_soft_frag);
    under_[1] = shader(spirv_flat_under_frag, sizeof spirv_flat_under_frag);
    if (!flat_vertex_ || !flat_pixel_[0] || !flat_pixel_[1] || !under_[0] || !under_[1] || !soft_) return false;
    if (!figure_vertex_ || !figure_pixel_[0] || !figure_pixel_[1] || !figure_pixel_[2] || !figure_pixel_[3]) return false;
    if (!vertex_ || !pixel_[0] || !pixel_[1] || !pixel_[2] || !pixel_[3]) return false;
    const gfx::SetLayoutEntry entries[4] = {
        {0, gfx::Binding::kStorageBuffer, gfx::kVertexStage | gfx::kFragmentStage},
        {1, gfx::Binding::kStorageBuffer, gfx::kVertexStage | gfx::kFragmentStage},
        {2, gfx::Binding::kStorageBuffer, gfx::kVertexStage | gfx::kFragmentStage},
        {3, gfx::Binding::kStorageBuffer, gfx::kFragmentStage}};
    records_layout_ = g_.MakeSetLayout(entries, 4);
    lights_ = g_.MakeBuffer(256, gfx::kUseStorage | gfx::kUseCopyTo, gfx::Memory::kGpu);
    if (!lights_) return false;
    const gfx::SetPoolSize size{gfx::Binding::kStorageBuffer, 4 * 256};
    pool_ = g_.MakeSetPool(256, &size, 1, false);
    const gfx::SetLayout layouts[3] = {images_, images_, records_layout_};
    layout_ = g_.MakePipelineLayout(layouts, 3, nullptr, 0);
    void* mapped = nullptr;
    constexpr std::uint32_t kNumbers = std::max(kDraws, kFlats);
    numbers_ = g_.MakeBuffer(kNumbers * 4, gfx::kUseVertices | gfx::kUseIndices, gfx::Memory::kHost, &mapped);
    if (!records_layout_ || !pool_ || !layout_ || !numbers_ || !mapped) return false;
    for (std::uint32_t i = 0; i < kNumbers; ++i) static_cast<std::uint32_t*>(mapped)[i] = i;
    g_.HostWrote(numbers_, 0, kNumbers * 4);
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
        for (Chunk& c : ring.chunks) g_.Destroy(c.flats), g_.Destroy(c.things), g_.Destroy(c.draws), g_.Destroy(c.rows), g_.Destroy(c.lists);
    g_.Destroy(numbers_);
    g_.Destroy(lights_);
    g_.Destroy(pool_);
    g_.Destroy(layout_);
    g_.Destroy(records_layout_);
    g_.Destroy(vertex_);
    for (gfx::Shader s : pixel_) g_.Destroy(s);
    g_.Destroy(figure_vertex_);
    for (gfx::Shader s : figure_pixel_) g_.Destroy(s);
    g_.Destroy(flat_vertex_);
    for (gfx::Shader s : flat_pixel_) g_.Destroy(s);
    for (gfx::Shader s : under_) g_.Destroy(s);
    g_.Destroy(soft_);
}

// -------------------------------------------------------------- pipelines

gfx::Pipeline SceneRenderer::Make(std::uint32_t key, std::uint32_t samples) {
    const bool figure = (key & kFigure) != 0, flat = (key & kFlat) != 0;
    const gfx::VertexBuffer buffers[2] = {{0, std::uint32_t(flat ? sizeof(scene::FlatVertex) : figure ? sizeof(scene::FigureVertex) : sizeof(scene::Vertex))}, {1, 4, true}};
    const gfx::VertexField fields[6] = {{0, 0, gfx::Format::kRgb32Float, 0},
                                        {1, 0, gfx::Format::kRgb32Float, 12},
                                        {2, 0, gfx::Format::kRgba8, 24},
                                        {3, 0, gfx::Format::kRg32Float, 28},
                                        {4, 1, gfx::Format::kR32Uint, 0},
                                        {5, 0, gfx::Format::kR32Uint, 36}};
    const gfx::VertexField figure_fields[6] = {{0, 0, gfx::Format::kRgb32Float, 0},
                                               {1, 0, gfx::Format::kRgb32Float, 12},
                                               {2, 0, gfx::Format::kRgba32Float, 32},
                                               {3, 0, gfx::Format::kRg32Float, 24},
                                               {4, 1, gfx::Format::kR32Uint, 0},
                                               {5, 0, gfx::Format::kR32Uint, 48}};
    const gfx::VertexField flat_fields[6] = {{0, 0, gfx::Format::kRgb32Float, 0},
                                             {1, 0, gfx::Format::kRgba8, 12},
                                             {2, 0, gfx::Format::kRgb32Float, 16},
                                             {3, 0, gfx::Format::kRgba32Float, 28},
                                             {4, 1, gfx::Format::kR32Uint, 0},
                                             {5, 0, gfx::Format::kRgba8, 44}};
    gfx::GraphicsDesc d;
    d.vertex = figure ? figure_vertex_ : vertex_;
    d.fragment = (figure ? figure_pixel_ : pixel_)[(key & kHoles ? 1 : 0) | (key & kDetail ? 2 : 0)];
    d.layout = layout_;
    d.vertex_buffers = buffers, d.vertex_buffer_count = 2;
    d.vertex_fields = figure ? figure_fields : fields, d.vertex_field_count = 6;
    if (flat) d.vertex = flat_vertex_, d.fragment = flat_pixel_[key & kHoles ? 1 : 0], d.vertex_fields = flat_fields;
    if (key & kUnder) d.fragment = under_[flat ? 1 : 0];
    if (key & kSoft) d.fragment = soft_;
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
    // PS2HOST_TEST_SCENE=pipeline: as if the driver could not make those with holes.
    static const bool fails = std::getenv("PS2HOST_TEST_SCENE") && !std::strcmp(std::getenv("PS2HOST_TEST_SCENE"), "pipeline");
    if (fails && (key & kHoles)) return nullptr;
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
        if (!made) {                                // (what it would draw is missing: the one who asks draws all some other way, if there is one)
            std::fprintf(stderr, "[gpu] the scene's pipeline %03X could not be made: what it draws is missing\n", key);
            g_scene_broken = true;
        }
        g_scene_pipelines_done.fetch_add(1, std::memory_order_relaxed);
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
        for (const std::uint32_t figure : {0u, kFigure, kFlat})
          for (const std::uint32_t detail : {0u, kDetail}) {
            if (figure == kFlat && detail) continue;
            for (std::uint32_t blend = 0; blend < std::uint32_t(scene::Blend::kCount); ++blend)
                for (const std::uint32_t holes : {0u, kHoles}) {
                    const std::uint32_t key = blend | holes | detail | figure | (samples_ > 1 ? kSamples : 0u);
                    if (!g_.caps().states_in_pipelines) Ask(key, !detail);
                    else
                        for (const std::uint32_t write : {0u, kDepthWrites})
                            Ask(key | std::uint32_t(figure == kFlat && !write ? scene::DepthTest::kAlways : scene::DepthTest::kNearerOrEqual) << kDepthShift | write, !detail);
                }
          }
        for (const scene::Blend blend : {scene::Blend::kAlpha, scene::Blend::kAddAlpha, scene::Blend::kAdd}) {
            const std::uint32_t key = std::uint32_t(blend) | kSoft | (samples_ > 1 ? kSamples : 0u);
            Ask(g_.caps().states_in_pipelines ? key | std::uint32_t(scene::DepthTest::kNearerOrEqual) << kDepthShift : key, true);
        }
        for (const std::uint32_t flat : {0u, kFlat}) {          // (those that read the picture, whose pass has one sample)
            const std::uint32_t key = kUnder | flat;
            if (!g_.caps().states_in_pipelines) Ask(key, true);
            else Ask(key | std::uint32_t(flat ? scene::DepthTest::kAlways : scene::DepthTest::kNearerOrEqual) << kDepthShift, true);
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
        const auto began = std::chrono::steady_clock::now();
        wake_.wait(hold, [&] { return at->second.done; });
        static const bool log = std::getenv("PS2HOST_PIPELINE_LOG") != nullptr;
        if (log)
            std::fprintf(stderr, "[gpu] the scene's pipeline %03X waited for: %.1f ms\n", key,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
    }
    return known = at->second.pipeline;
}

// ----------------------------------------------------------------- meshes

void SceneRenderer::UploadMesh(std::uint64_t key, const scene::Vertex* vertices, std::size_t count, const std::uint32_t* indices,
                               std::size_t index_count) {
    std::uint32_t least = 255;
    const bool fresh = !meshes_.count(key);
    for (std::size_t i = 0; i < index_count; ++i) least = std::min<std::uint32_t>(least, vertices[indices[i]].colour[3]);
    Hold(key, vertices, count, sizeof *vertices, indices, index_count, least, false);
    const auto held = meshes_.find(key);
    if (!fresh || held == meshes_.end()) return;
    float* const box = held->second.box;
    for (int l = 0; l < 3; ++l) box[l] = 1e30f, box[3 + l] = -1e30f;
    held->second.in_light_map = vertices[indices[0]].light[0] != 0 || vertices[indices[0]].light[1] != 0;
    for (std::size_t i = 0; i < index_count; ++i)
        for (int l = 0; l < 3; ++l) {
            const float v = vertices[indices[i]].place[l];
            box[l] = std::min(box[l], v), box[3 + l] = std::max(box[3 + l], v);
        }
}

void SceneRenderer::UploadMesh(std::uint64_t key, const scene::FigureVertex* vertices, std::size_t count, const std::uint32_t* indices,
                               std::size_t index_count) {
    const bool fresh = !meshes_.count(key);
    Hold(key, vertices, count, sizeof *vertices, indices, index_count, 1, true);        // (its alpha is the draw's)
    const auto held = meshes_.find(key);
    if (!fresh || held == meshes_.end()) return;
    // What each bone moves: a box, its ball.
    std::map<std::uint32_t, std::array<float, 6>> boxes;
    for (std::size_t i = 0; i < index_count; ++i) {
        const scene::FigureVertex& v = vertices[indices[i]];
        const bool mixed = v.weights[0] != 0.0f || v.weights[1] != 0.0f || v.weights[2] != 0.0f || v.weights[3] != 0.0f;
        for (int k = 0; k < (mixed ? 4 : 1); ++k) {
            if (mixed && v.weights[k] == 0.0f) continue;
            const auto [at, first] = boxes.try_emplace(v.bones[k]);
            for (int l = 0; l < 3; ++l) {
                at->second[l] = first ? v.place[l] : std::min(at->second[l], v.place[l]);
                at->second[3 + l] = first ? v.place[l] : std::max(at->second[3 + l], v.place[l]);
            }
        }
    }
    for (const auto& [bone, box] : boxes) {
        std::array<float, 7> ball{};
        for (int l = 0; l < 3; ++l) {
            ball[l] = (box[l] + box[3 + l]) * 0.5f;
            ball[4 + l] = box[3 + l] - ball[l];
            ball[3] += ball[4 + l] * ball[4 + l];
        }
        ball[3] = std::sqrt(ball[3]);
        held->second.parts.emplace_back(bone, ball);
    }
}

/* A figure's mesh kept for its shadow: a solid one, all its triangles - those turned from the camera throw one too. */
void SceneRenderer::AddCaster(const Mesh& mesh, const scene::Draw& draw, const scene::Extra& extra, float width, float height) {
    const bool solid = draw.material.blend == scene::Blend::kNone || draw.material.blend == scene::Blend::kAlpha;
    if (!draw.material.depth_write || !solid || casters_.meshes.size() >= 1024) return;
    if (!casters_.meshes.empty() && (std::memcmp(casters_.view.to_picture, draw.thing.to_picture, sizeof draw.thing.to_picture) != 0 ||
                                     casters_.picture[0] != width || casters_.picture[1] != height))
        ForgetFigures();                    // (another view: a menu's figure)
    if (casters_.meshes.empty()) casters_.view = draw.thing, casters_.picture[0] = width, casters_.picture[1] = height;
    Caster c;
    c.buffer = mesh.block->buffer, c.base = mesh.base, c.first = mesh.first, c.count = mesh.count;
    c.light = lamps_ ? LampsOn(mesh, draw, extra).three : *extra.light, c.first_bone = draw.first_bone, c.rows = extra.bone_rows;
    std::memcpy(c.ambient, draw.thing.ambient, sizeof c.ambient);
    c.solid = draw.material.blend == scene::Blend::kAlpha ? std::min(draw.thing.tint[3] / 128.0f, 1.0f) : 1.0f;
    const std::size_t floats = std::size_t(extra.bone_rows) * 4;
    if (!casters_.meshes.empty() && casters_.meshes.back().rows == c.rows &&
        !std::memcmp(&casters_.rows[casters_.rows.size() - floats], extra.bones, floats * 4)) {
        c.first_row = casters_.meshes.back().first_row;
    } else {
        c.first_row = std::uint32_t(casters_.rows.size() / 4);
        casters_.rows.insert(casters_.rows.end(), extra.bones, extra.bones + floats);
    }
    c.first_ball = std::uint32_t(casters_.balls.size() / 4);
    for (int l = 0; l < 3; ++l) c.low[l] = 1e30f, c.high[l] = -1e30f;
    for (const auto& [bone, ball] : mesh.parts) {
        if (bone < c.first_bone || bone - c.first_bone + 4 > c.rows) continue;
        const float* row = extra.bones + std::size_t(bone - c.first_bone) * 4;
        float at[4] = {}, most = 0.0f;
        for (int k = 0; k < 3; ++k) most = std::max(most, row[k * 4] * row[k * 4] + row[k * 4 + 1] * row[k * 4 + 1] + row[k * 4 + 2] * row[k * 4 + 2]);
        at[3] = ball[3] * std::sqrt(most);
        for (int l = 0; l < 3; ++l) {
            at[l] = row[l] * ball[0] + row[4 + l] * ball[1] + row[8 + l] * ball[2] + row[12 + l];
            c.low[l] = std::min(c.low[l], at[l] - at[3]), c.high[l] = std::max(c.high[l], at[l] + at[3]);
        }
        const float* up = casters_.up;
        const auto high = [&](const float* a) { return a[0] * up[0] + a[1] * up[1] + a[2] * up[2]; };
        c.floor = std::min(c.floor, high(at) - std::fabs(high(row)) * ball[4] - std::fabs(high(row + 4)) * ball[5] - std::fabs(high(row + 8)) * ball[6]);
        if (!(std::fabs(at[0]) + std::fabs(at[1]) + std::fabs(at[2]) + at[3] < 1e7f)) return;     // (nowhere)
        casters_.balls.insert(casters_.balls.end(), at, at + 4), ++c.balls;
    }
    if (c.balls) casters_.meshes.push_back(c);
}

void SceneRenderer::Hold(std::uint64_t key, const void* vertices, std::size_t count, std::size_t stride, const std::uint32_t* indices,
                         std::size_t index_count, std::uint32_t least_alpha, bool figure) {
    if (!count || !index_count || meshes_.count(key)) return;
    const std::uint64_t vertex_bytes = count * stride, index_bytes = index_count * 4, most = vertex_bytes + index_bytes + stride + 4;
    Block* block = blocks_.empty() ? nullptr : blocks_.back();
    if (block && !block->live) {            // (nothing of it is drawn any more)
        block->used = 0;
        if (most > block->size) g_.Destroy(block->buffer), blocks_.pop_back(), delete block, block = nullptr;
    }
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
    mesh.least_alpha = least_alpha, mesh.figure = figure;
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

/* A room's thing kept for its shadow. */
void SceneRenderer::AddCasterThing(const Mesh& mesh, const scene::Draw& draw) {
    const bool solid = draw.material.blend == scene::Blend::kNone || draw.material.blend == scene::Blend::kAlpha;
    if (!draw.material.depth_write || !solid || casters_.things.size() >= 256) return;
    CasterThing c;
    c.buffer = mesh.block->buffer, c.base = mesh.base, c.first = mesh.first, c.count = mesh.count;
    std::copy(mesh.box, mesh.box + 3, c.low), std::copy(mesh.box + 3, mesh.box + 6, c.high);
    std::memcpy(c.to_picture, draw.thing.to_picture, sizeof c.to_picture);
    c.casts = std::min(draw.casts, 1.0f);
    casters_.things.push_back(c);
}

// ------------------------------------------------------------------ lamps

void SceneRenderer::SetLamps(std::shared_ptr<const scene::RoomLight> light, const float* nine) {
    figure_lamps_.clear();
    lamps_ = std::move(light);
    if (!lamps_) return;
    float (&c)[4][3] = lamps_camera_;
    std::copy(nine, nine + 3, c[0]), std::copy(nine + 3, nine + 6, c[1]), std::copy(nine + 6, nine + 9, c[3]);
    for (int l = 0; l < 3; ++l) c[2][l] = c[0][(l + 1) % 3] * c[1][(l + 2) % 3] - c[0][(l + 2) % 3] * c[1][(l + 1) % 3];
    if (!lamps_->texels || lamps_->texels->empty() || lamps_->slot >= scene::RoomLight::kSlots) return;
    constexpr std::uint64_t kSlot = std::uint64_t(scene::RoomLight::kWidth) * scene::RoomLight::kMostRows * 4;
    if (!lights_ready_ && (!lights_wait_ || !--lights_wait_)) {
        // (the first one ever: the buffer they are all in, in place of a few bytes)
        g_.Submit("lamps");
        g_.WaitIdle();
        const gfx::Buffer whole = NoMemory("lamps") ? nullptr : g_.MakeBuffer(kSlot * scene::RoomLight::kSlots, gfx::kUseStorage | gfx::kUseCopyTo, gfx::Memory::kGpu);
        if (!whole) {
            lights_wait_ = kAskAgain;
            static int told = 0;
            if (told++ < 5) std::fprintf(stderr, "[ps2gpu] no memory for the rooms' light maps: without them for a while\n");
        } else {
            g_.Destroy(lights_);
            lights_ = whole;
            for (Ring& ring : rings_)
                for (Chunk& chunk : ring.chunks) {
                    const gfx::SetWrite write = gfx::SetWrite::Data(3, lights_);
                    g_.WriteSet(chunk.set, &write, 1);
                }
            lights_ready_ = true;
        }
    }
    if (!lights_ready_) return void(lamps_ = nullptr);
    HeldLight& held = lights_held_[lamps_->slot];
    if (held.number == lamps_->texels_number) return;
    // Only the rows that are others than those there: a lamp that flickers lights a part of the map.
    constexpr std::size_t kRow = scene::RoomLight::kWidth, kApart = 8;      // (nearer than so many rows: one copy)
    const std::vector<std::uint32_t>& now = *lamps_->texels;
    const std::size_t texels = std::min<std::size_t>(now.size(), kSlot / 4), known = held.texels ? std::min(held.texels->size(), texels) : 0;
    struct Run { std::size_t from, to; };
    std::vector<Run> runs;
    for (std::size_t at = 0; at < texels; at += kRow) {
        const std::size_t end = std::min(at + kRow, texels);
        if (end <= known && !std::memcmp(now.data() + at, held.texels->data() + at, (end - at) * 4)) continue;
        if (!runs.empty() && at - runs.back().to <= kApart * kRow) runs.back().to = end;
        else runs.push_back({at, end});
    }
    std::uint64_t bytes = 0;
    for (const Run& run : runs) bytes += (run.to - run.from) * 4;
    if (!bytes) return void(held = {lamps_->texels_number, lamps_->texels});
    void* mapped = nullptr;
    const gfx::Buffer from = g_.MakeBuffer(bytes, gfx::kUseCopyFrom, gfx::Memory::kHost, &mapped);
    if (!from || !mapped) return g_.Destroy(from), void(lamps_ = nullptr);
    held = {lamps_->texels_number, lamps_->texels};
    std::size_t put = 0;
    for (const Run& run : runs) std::memcpy(static_cast<std::uint8_t*>(mapped) + put, now.data() + run.from, (run.to - run.from) * 4), put += (run.to - run.from) * 4;
    g_.HostWrote(from, 0, bytes);
    g_.Record([&](gfx::Commands* cmd) {
        cmd->Barrier(gfx::Scope::kAll, gfx::Scope::kAll);
        std::uint64_t at = 0;
        for (const Run& run : runs) cmd->CopyBuffer(from, at, lights_, lamps_->slot * kSlot + run.from * 4, (run.to - run.from) * 4), at += (run.to - run.from) * 4;
        cmd->Barrier(gfx::Scope::kAll, gfx::Scope::kAll);
    });
    g_.AfterSubmit([this, from] { g_.Destroy(from); });
}

const SceneRenderer::FigureLamps& SceneRenderer::LampsOn(const Mesh& mesh, const scene::Draw& draw, const scene::Extra& extra) {
    // Where it is: the middle of what its bones move.
    float middle[3] = {}, parts = 0.0f;
    for (const auto& [bone, ball] : mesh.parts) {
        if (bone < draw.first_bone || bone - draw.first_bone + 4 > extra.bone_rows) continue;
        const float* row = extra.bones + std::size_t(bone - draw.first_bone) * 4;
        for (int l = 0; l < 3; ++l) middle[l] += row[l] * ball[0] + row[4 + l] * ball[1] + row[8 + l] * ball[2] + row[12 + l];
        parts += 1.0f;
    }
    for (float& m : middle) m /= std::max(parts, 1.0f);
    // (all the parts of one figure in the same light: no seam between a sleeve and its hand)
    for (const FigureLamps& f : figure_lamps_) {
        const float x = f.middle[0] - middle[0], y = f.middle[1] - middle[1], z = f.middle[2] - middle[2];
        if (x * x + y * y + z * z < 130.0f * 130.0f && !std::memcmp(&f.own, extra.light, sizeof f.own) && !std::memcmp(f.ambient, draw.thing.ambient, sizeof f.ambient)) return f;
    }
    const scene::RoomLight& room = *lamps_;
    const auto& c = lamps_camera_;
    const auto to_camera = [&](const float* v, float* to, bool place) {
        for (int r = 0; r < 3; ++r) to[r] = v[0] * c[r][0] + v[1] * c[r][1] + v[2] * c[r][2] + (place ? c[3][r] : 0.0f);
    };
    FigureLamps f;
    f.own = *extra.light;
    std::copy(middle, middle + 3, f.middle), std::memcpy(f.ambient, draw.thing.ambient, sizeof f.ambient);
    float world[3];
    for (int l = 0; l < 3; ++l) {
        world[l] = 0.0f;
        for (int r = 0; r < 3; ++r) world[l] += (middle[r] - c[3][r]) * c[r][l];
    }
    struct Found { const scene::RoomLight::Lamp* lamp; float bright, by, away; };
    std::vector<Found> found;
    for (const scene::RoomLight::Lamp& lamp : room.lamps) {
        float way[3], away = 0.0f, toward = 0.0f;
        for (int l = 0; l < 3; ++l) way[l] = world[l] - lamp.place[l], away += way[l] * way[l];
        away = std::sqrt(away);
        float by = scene::RoomLight::Falls(away, lamp.half, lamp.reach);
        if (by <= 0.0f) continue;
        for (int l = 0; l < 3; ++l) toward += way[l] * lamp.facing[l];
        if (lamp.facing[0] != 0 || lamp.facing[1] != 0 || lamp.facing[2] != 0) by *= std::clamp(0.35f + 0.65f * toward / std::max(away, 1.0f), 0.0f, 1.0f);
        by *= room.Seen(lamp, world);
        const float bright = by * (0.3f * lamp.colour[0] + 0.59f * lamp.colour[1] + 0.11f * lamp.colour[2]);
        if (bright > 0.004f) found.push_back({&lamp, bright, by, away});
    }
    std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.bright > b.bright; });
    // (one more than there is room for goes by degrees: what the last one has over it)
    const float left_out = found.size() > kMostLamps ? found[kMostLamps].bright : 0.0f;
    if (found.size() > kMostLamps) found.resize(kMostLamps);
    // (the room's lamps light nobody much more than the game did, close by one; a shot or a fire may)
    {
        const auto grey = [](const float* c) { return 0.3f * c[0] + 0.59f * c[1] + 0.11f * c[2]; };
        float game = 0.0f, lamps = 0.0f;
        for (int i = 0; i < 3; ++i) game += grey(extra.light->angle[i]) + grey(extra.light->around[i]);
        for (const Found& one : found) if (one.lamp->column >= 0) lamps += one.bright * 128.0f;
        const float most = 14.0f + 0.55f * game, by = lamps > 0.0f ? most * (1.0f - std::exp(-lamps / most)) / lamps : 1.0f;
        for (Found& one : found) if (one.lamp->column >= 0) one.by *= by, one.bright *= by;
    }
    float* to = f.rows;
    f.three = *extra.light;
    // The game's own three lights are one here, from where its first comes: what is left of them.
    float rest[3];
    for (int l = 0; l < 3; ++l) {
        const float own = extra.light->angle[0][l];
        rest[l] = own * (1.0f + (room.figures_painted - 1.0f) * room.come);
        f.three.angle[0][l] = rest[l], f.three.around[0][l] = 0.0f;
        for (int i = 1; i < 3; ++i) f.three.angle[i][l] = f.three.around[i][l] = 0.0f;
    }
    std::memcpy(to, extra.light->from[0], 12), to[3] = 0.0f;
    std::memcpy(to + 4, rest, 12);
    to += 12, f.count = 1;
    // Its other two only as far as the lamps give less than they did: in a doorway no lamp reaches nobody is black.
    const auto grey = [](const float* c) { return 0.3f * c[0] + 0.59f * c[1] + 0.11f * c[2]; };
    float before = 0.0f, now = 0.0f;
    for (int i = 1; i < 3; ++i) before += grey(extra.light->angle[i]) + grey(extra.light->around[i]);
    for (const Found& one : found) now += one.bright * 128.0f;
    float keep = before > 1.0f && room.figures_painted > 0.0f ? std::clamp(1.0f - now / before, 0.0f, 1.0f) * 0.9f : 0.0f;
    keep += (1.0f - keep) * (1.0f - room.come);
    int slot = 1;
    for (int i = 1; i < 3 && keep > 0.02f; ++i) {
        if (grey(extra.light->angle[i]) + grey(extra.light->around[i]) < 0.5f) continue;
        std::memcpy(to, extra.light->from[i], 12), to[3] = extra.light->reach[i];
        for (int l = 0; l < 3; ++l) to[4 + l] = extra.light->angle[i][l] * keep, to[8 + l] = extra.light->around[i][l] * keep;
        if (keep > 0.5f && slot < 3) {
            std::memcpy(f.three.from[slot], to, 12), f.three.reach[slot] = to[3];
            std::memcpy(f.three.angle[slot], to + 4, 12), std::memcpy(f.three.around[slot], to + 8, 12), ++slot;
        }
        to += 12, ++f.count;
    }
    for (std::size_t i = 0; i < found.size(); ++i, to += 12, ++f.count) {
        const auto& [lamp, bright, by, away] = found[i];
        const float share = by * (left_out > 0.0f ? std::max(bright - left_out, 0.0f) / bright : 1.0f) * 128.0f;
        to_camera(lamp->place, to, true);
        // (nearer than some steps the light would grow without end on the side towards it)
        to[3] = std::max(away, 60.0f);
        for (int l = 0; l < 3; ++l) to[4 + l] = lamp->colour[l] * extra.light->own[l] * share * 0.75f, to[8 + l] = lamp->colour[l] * extra.light->own[l] * share * 0.25f;
        if (slot < 3) {
            std::memcpy(f.three.from[slot], to, 12), f.three.reach[slot] = to[3];
            std::memcpy(f.three.angle[slot], to + 4, 12), std::memcpy(f.three.around[slot], to + 8, 12), ++slot;
        }
    }
    static const bool log = std::getenv("PS2HOST_LIGHTS_LOG") != nullptr;
    static unsigned told = 0;
    if (log && told++ % 40 == 0) {
        std::fprintf(stderr, "[lamps] a figure at %.0f %.0f %.0f: ambient %.0f %.0f %.0f, the game's %.0f %.0f %.0f, %.0f %.0f %.0f, %.0f %.0f %.0f;", double(world[0]), double(world[1]), double(world[2]), double(f.ambient[0]), double(f.ambient[1]),
                     double(f.ambient[2]), double(f.own.angle[0][0]), double(f.own.angle[0][1]), double(f.own.angle[0][2]), double(f.own.angle[1][0]), double(f.own.angle[1][1]), double(f.own.angle[1][2]), double(f.own.angle[2][0]),
                     double(f.own.angle[2][1]), double(f.own.angle[2][2]));
        for (const Found& one : found) std::fprintf(stderr, " lamp %td %.2f at %.0f sees %.2f", one.lamp - room.lamps.data(), double(one.bright), double(one.away), double(room.Seen(*one.lamp, world)));
        std::fprintf(stderr, "\n");
    }
    if (figure_lamps_.size() >= 32) figure_lamps_.erase(figure_lamps_.begin());
    figure_lamps_.push_back(f);
    return figure_lamps_.back();
}

// ------------------------------------------------------------------ draws

void SceneRenderer::Add(const scene::Draw& draw, const scene::Extra& extra, const Images& images, float picture_width, float picture_height) {
    auto found = meshes_.find(draw.mesh);
    if (found == meshes_.end()) return;
    if (found->second.figure && scene::Reads(draw.material)) return;
    if (found->second.figure && (!extra.light || !extra.bones || extra.bone_rows + (3 + kMostLamps) * 3 > kRows)) return;
    if (extra.index_count > kIndices) return;
    if (draw.casts > 0.0f && keep_casters_ && !found->second.figure) AddCasterThing(found->second, draw);
    if (draw.unseen) return;
    const scene::Thing& t = draw.thing;
    const scene::Material& m = draw.material;
    if (things_.empty() || picture_width != last_picture_[0] || picture_height != last_picture_[1] ||
        std::memcmp(&t, &last_thing_, sizeof t) != 0) {
        std::memcpy(&last_thing_, &t, sizeof t);
        last_picture_[0] = picture_width, last_picture_[1] = picture_height;
        ThingRecord r{};
        for (int c = 0; c < 4; ++c) {
            std::memcpy(r.to_space[c], t.to_picture[c], sizeof r.to_space[c]);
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
        r.picture[0] = picture_width, r.picture[1] = picture_height, r.picture[2] = t.corner[0], r.picture[3] = t.corner[1];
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
              std::uint32_t(m.alpha_most) << 24 | (m.blend != scene::Blend::kNone && m.blend != scene::Blend::kAlpha ? 128u : 0u) |
              (images.detail && mesh.figure && images.kind < 3 ? std::uint32_t(images.kind) << 13 : 0u);
    d.amount = m.blend == scene::Blend::kAdd || m.blend == scene::Blend::kSubtract ? m.amount : 1.0f;
    d.alpha = m.blend == scene::Blend::kNone ? kSharedOpaque / 128.0f : 1.0f / 128.0f;
    const bool reads = scene::Reads(m);
    if (reads) d.alpha = float(std::uint32_t(m.blend) + 16 * std::uint32_t(m.where)), reads_ = true;
    for (int l = 0; l < 3; ++l) d.fog_colour[l] = m.fog_colour[l] * 255.0f;
    d.fog_colour[3] = images.opaque;
    d.image[0] = images.width, d.image[1] = images.height;
    d.image[2] = 1.0f / d.image[0], d.image[3] = 1.0f / d.image[1];
    d.unit[0] = 255.0f * draw.colour_unit, d.unit[1] = 255.0f * draw.alpha_unit;
    if (mesh.figure) {
        const FigureLamps* lamps = lamps_ ? &LampsOn(mesh, draw, extra) : nullptr;
        const std::uint32_t light_rows = lamps ? lamps->count * 3 : kLightRows;
        const std::size_t at = rows_.size(), n = (std::size_t(light_rows) + extra.bone_rows) * 4;
        rows_.resize(at + n);
        float* to = rows_.data() + at;
        if (lamps) std::memcpy(to, lamps->rows, std::size_t(light_rows) * 16), to += std::size_t(light_rows) * 4;
        for (int i = 0; i < 3 && !lamps; ++i, to += 12) {
            std::memcpy(to, extra.light->from[i], 12), to[3] = extra.light->reach[i];
            std::memcpy(to + 4, extra.light->angle[i], 12), to[7] = 0.0f;
            std::memcpy(to + 8, extra.light->around[i], 12), to[11] = 0.0f;
        }
        rows_[at + 7] = float(light_rows / 3);  // (how many)
        std::memcpy(to, extra.bones, std::size_t(extra.bone_rows) * 16);
        // (a figure's meshes stand by the same bones: once)
        if (at - std::size_t(rows_begin_) * 4 == n && std::memcmp(rows_.data() + std::size_t(rows_begin_) * 4, rows_.data() + at, n * 4) == 0)
            rows_.resize(at);
        else
            rows_begin_ = std::uint32_t(at / 4);
        d.light = rows_begin_, d.bones = rows_begin_ + light_rows - draw.first_bone;
    } else if (lamps_ && lamps_->texels && mesh.in_light_map && !reads) {
        static const bool log = std::getenv("PS2HOST_LIGHTS_LOG") != nullptr;
        static unsigned told = 0;
        if (log && told++ % 20000 == 0) std::fprintf(stderr, "[lamps] a room's mesh: ambient %.2f %.2f %.2f, tint %.2f, light %.2f, colour %.2f, unit %.1f\n", double(draw.thing.ambient[0]), double(draw.thing.ambient[1]), double(draw.thing.ambient[2]), double(draw.thing.tint[0]), double(draw.thing.light[0]), double(draw.thing.colour[0]), double(d.unit[0]));
        d.flags |= 1u << 13;
        const auto part = [](float f) { return std::uint32_t(std::clamp(f, 0.0f, 1.0f) * 65535.0f + 0.5f); };
        d.light = part(lamps_->painted) | part(lamps_->come) << 16;
        d.bones = lamps_->slot * scene::RoomLight::kWidth * scene::RoomLight::kMostRows;
    }
    records_.push_back(d);
    if (keep_casters_ && mesh.figure) AddCaster(mesh, draw, extra, picture_width, picture_height);
    const std::uint32_t list = std::uint32_t(lists_.size());
    if (extra.indices) lists_.insert(lists_.end(), extra.indices, extra.indices + extra.index_count);
    std::uint32_t key = reads ? kUnder : std::uint32_t(m.blend) | (holes ? kHoles : 0u) | (images.detail ? kDetail : 0u) | (mesh.figure ? kFigure : 0u);
    const bool behind = m.soft > 0.0f && images.behind, soft = !reads && !mesh.figure && (behind || m.near_fade > 0.0f);
    if (soft) {
        key = std::uint32_t(m.blend) | kSoft;
        DrawRecord& r = records_.back();
        const float within = behind ? m.soft : 0.0f;
        std::memcpy(&r.light, &within, 4);
        r.flags &= ~(1u << 13);             // (no lamps' light: its places are these two)
        r.bones = (m.blend == scene::Blend::kAdd || m.blend == scene::Blend::kSubtract ? 1u : 0u) | std::uint32_t(m.near_fade) << 1;
    }
    const gfx::Set second = reads ? images.under : soft ? (behind ? images.behind : nullptr) : images.detail;
    draws_.push_back({&mesh, images.image ? images.image : blank_, second ? second : blank_, key, m.depth, m.depth_write,
                      rows_begin_, std::uint32_t(rows_.size() / 4), list, std::uint32_t(lists_.size()),
                      std::uint32_t(flats_.size()), std::uint32_t(flats_.size())});
}

std::size_t SceneRenderer::AddFlat(const scene::Flat& flat, const scene::FlatVertex* vertices, std::size_t count, const Images& images,
                                   bool finer, bool kept, float edge, float picture_width, float picture_height) {
    const scene::Material& m = flat.material;
    const std::size_t first = flats_.size();
    if (!count || count > kFlats) return first;
    if (things_.empty()) things_.push_back({}), last_picture_[0] = -1.0f;       // (a draw names one; no mesh's is like it)
    std::uint32_t least = 255;
    for (std::size_t i = 0; i < count; ++i) least = std::min<std::uint32_t>(least, vertices[i].colour[3]);
    bool holes = m.alpha_least > 0 || m.alpha_most < 255;
    if (holes && m.alpha_most == 255 && m.alpha_least <= 1 && least >= 2 && (!m.textured || images.least_alpha >= 128)) holes = false;
    DrawRecord d{};
    d.thing = std::uint32_t(things_.size() - 1);
    d.flags = (m.textured ? 1u : 0u) | (m.fogged ? 2u : 0u) | std::uint32_t(m.filter) << 2 | (m.clamp_x ? 32u : 0u) | (m.clamp_y ? 64u : 0u) |
              std::uint32_t(std::min<int>(m.anisotropy, 16)) << 8 | (kept ? 1u << 13 : 0u) | (finer ? 1u << 14 : 0u) | (flat.fives ? 1u << 15 : 0u) |
              std::uint32_t(m.alpha_least) << 16 | std::uint32_t(m.alpha_most) << 24;
    d.amount = m.blend == scene::Blend::kAdd || m.blend == scene::Blend::kSubtract ? m.amount : 1.0f;
    d.alpha = m.blend == scene::Blend::kNone ? kSharedOpaque / 128.0f : 1.0f / 128.0f;
    const bool reads = scene::Reads(m);
    if (reads) d.alpha = float(std::uint32_t(m.blend) + 16 * std::uint32_t(m.where)), reads_ = true;
    d.fog_colour[0] = picture_width, d.fog_colour[1] = picture_height, d.fog_colour[3] = images.opaque;
    d.image[0] = images.width, d.image[1] = images.height;
    d.image[2] = 1.0f / d.image[0], d.image[3] = 1.0f / d.image[1];
    d.light = std::uint32_t(flat.low[0]) | std::uint32_t(flat.high[0]) << 16;
    d.bones = std::uint32_t(flat.low[1]) | std::uint32_t(flat.high[1]) << 16;
    flats_.insert(flats_.end(), vertices, vertices + count);
    if (edge > 0.0f)
        for (std::size_t i = first; i < flats_.size(); ++i)
            for (int l = 0; l < 2; ++l)
                if (flats_[i].place[l] <= 0.0f) flats_[i].place[l] -= edge;
    const gfx::Set image = images.image ? images.image : blank_;
    if (reads) holes = false;                   // (its shader tests as it is)
    const std::uint32_t key = reads ? kUnder | kFlat : std::uint32_t(m.blend) | kFlat;
    const gfx::Set second = reads && images.under ? images.under : blank_;
    // (a letter after a letter is one draw with it - one with holes and one without too)
    if (!draws_.empty() && !draws_.back().mesh && !reads) {
        Waiting_& last = draws_.back();
        if (last.image == image && (last.pipeline & ~kHoles) == key && last.depth == m.depth && last.depth_write == m.depth_write &&
            last.flat_end - last.flat + count <= kFlats / 2 && std::memcmp(&records_.back(), &d, sizeof d) == 0) {
            last.flat_end = std::uint32_t(flats_.size());
            if (holes) last.pipeline |= kHoles;
            return first;
        }
    }
    records_.push_back(d);
    draws_.push_back({nullptr, image, second, key | (holes ? kHoles : 0u), m.depth, m.depth_write, rows_begin_, std::uint32_t(rows_.size() / 4),
                      std::uint32_t(lists_.size()), std::uint32_t(lists_.size()), std::uint32_t(first), std::uint32_t(flats_.size())});
    return first;
}

SceneRenderer::Chunk* SceneRenderer::Room(const Lot& lot, Lot* first) {
    Ring& ring = rings_[g_.slot()];
    if (!ring.reset_pending) {
        ring.reset_pending = true;
        g_.AfterSubmit([&ring] { ring.chunk = 0, ring.things = ring.draws = ring.rows = ring.indices = ring.flats = 0, ring.reset_pending = false; });
    }
    if (ring.chunk < ring.chunks.size() && (ring.things + lot.things > kThings || ring.draws + lot.draws > kDraws ||
                                            ring.rows + lot.rows > kRows || ring.indices + lot.indices > kIndices ||
                                            ring.flats + lot.flats > kFlats))
        ++ring.chunk, ring.things = ring.draws = ring.rows = ring.indices = ring.flats = 0;
    if (ring.chunk == ring.chunks.size()) {
        Chunk c;
        void *a = nullptr, *b = nullptr, *r = nullptr, *l = nullptr, *f = nullptr;
        c.things = g_.MakeBuffer(kThings * sizeof(ThingRecord), gfx::kUseStorage, gfx::Memory::kHost, &a);
        c.draws = g_.MakeBuffer(kDraws * sizeof(DrawRecord), gfx::kUseStorage, gfx::Memory::kHost, &b);
        c.rows = g_.MakeBuffer(kRows * 16, gfx::kUseStorage, gfx::Memory::kHost, &r);
        c.lists = g_.MakeBuffer(kIndices * 4, gfx::kUseIndices, gfx::Memory::kHost, &l);
        c.flats = g_.MakeBuffer(kFlats * sizeof(scene::FlatVertex), gfx::kUseVertices, gfx::Memory::kHost, &f);
        c.set = a && b && r && l && f ? g_.MakeSet(pool_, records_layout_) : nullptr;
        if (!c.set) {
            g_.Destroy(c.things), g_.Destroy(c.draws), g_.Destroy(c.rows), g_.Destroy(c.lists), g_.Destroy(c.flats);
            return nullptr;
        }
        c.things_at = static_cast<std::uint8_t*>(a), c.draws_at = static_cast<std::uint8_t*>(b);
        c.rows_at = static_cast<std::uint8_t*>(r), c.lists_at = static_cast<std::uint8_t*>(l);
        c.flats_at = static_cast<std::uint8_t*>(f);
        const gfx::SetWrite writes[4] = {gfx::SetWrite::Data(0, c.things), gfx::SetWrite::Data(1, c.draws), gfx::SetWrite::Data(2, c.rows), gfx::SetWrite::Data(3, lights_)};
        g_.WriteSet(c.set, writes, 4);
        ring.chunks.push_back(c);
        ring.things = ring.draws = ring.rows = ring.indices = ring.flats = 0;
    }
    *first = {ring.things, ring.draws, ring.rows, ring.indices, ring.flats};
    ring.things += lot.things, ring.draws += lot.draws, ring.rows += lot.rows, ring.indices += lot.indices;
    ring.flats += lot.flats;
    return &ring.chunks[ring.chunk];
}

std::size_t SceneRenderer::Record(gfx::Commands* cmd, std::uint32_t samples, bool* read_depth, bool* wrote_depth) {
    const bool baked = g_.caps().states_in_pipelines;
    gfx::Pipeline pipeline = nullptr;
    gfx::Set image = nullptr, detail = nullptr;
    gfx::Buffer meshes = nullptr, indices = nullptr;
    int test = -1, write = -1;
    std::size_t drawn = 0;
    if (!baked) {
        cmd->SetStencilTest(false);
        cmd->SetStencil({false, gfx::Compare::kAlways, 0, 0, 0});
    }
    for (std::size_t at = 0; at < draws_.size();) {
        // (as many as a chunk holds: a picture's are one or two such lots)
        std::size_t n = std::min<std::size_t>(draws_.size() - at, kThings);
        const std::uint32_t low_row = draws_[at].rows, low_index = draws_[at].list, low_flat = draws_[at].flat;
        while (n > 1 && (draws_[at + n - 1].flat_end - low_flat > kFlats || draws_[at + n - 1].rows_end - low_row > kRows || draws_[at + n - 1].list_end - low_index > kIndices)) n -= n / 2;
        const std::uint32_t low = records_[at].thing, things = records_[at + n - 1].thing + 1 - low;
        const std::uint32_t rows = draws_[at + n - 1].rows_end - low_row, listed = draws_[at + n - 1].list_end - low_index;
        const std::uint32_t flats = draws_[at + n - 1].flat_end - low_flat;
        Lot first;
        Chunk* chunk = Room({things, std::uint32_t(n), rows, listed, flats}, &first);
        if (!chunk) break;
        const std::uint32_t first_thing = first.things, first_draw = first.draws;
        for (std::size_t i = at; i < at + n; ++i) {
            records_[i].thing += first_thing - low;
            if (draws_[i].mesh && draws_[i].mesh->figure) records_[i].light += first.rows - low_row, records_[i].bones += first.rows - low_row;
        }
        if (rows) {
            std::memcpy(chunk->rows_at + std::size_t(first.rows) * 16, rows_.data() + std::size_t(low_row) * 4, std::size_t(rows) * 16);
            g_.HostWrote(chunk->rows, first.rows * 16, rows * 16);
        }
        if (flats) {
            std::memcpy(chunk->flats_at + std::size_t(first.flats) * sizeof(scene::FlatVertex), flats_.data() + low_flat, std::size_t(flats) * sizeof(scene::FlatVertex));
            g_.HostWrote(chunk->flats, std::uint64_t(first.flats) * sizeof(scene::FlatVertex), std::uint64_t(flats) * sizeof(scene::FlatVertex));
        }
        if (listed) {
            std::memcpy(chunk->lists_at + std::size_t(first.indices) * 4, lists_.data() + low_index, std::size_t(listed) * 4);
            g_.HostWrote(chunk->lists, first.indices * 4, listed * 4);
        }
        std::memcpy(chunk->things_at + first_thing * sizeof(ThingRecord), &things_[low], things * sizeof(ThingRecord));
        std::memcpy(chunk->draws_at + first_draw * sizeof(DrawRecord), &records_[at], n * sizeof(DrawRecord));
        g_.HostWrote(chunk->things, first_thing * sizeof(ThingRecord), things * sizeof(ThingRecord));
        g_.HostWrote(chunk->draws, first_draw * sizeof(DrawRecord), n * sizeof(DrawRecord));
        cmd->BindSets(gfx::Point::kGraphics, layout_, 2, 1, &chunk->set);
        for (std::size_t i = 0; i < n; ++i) {
            const Waiting_& d = draws_[at + i];
            if (!d.mesh && d.flat == d.flat_end) continue;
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
            const gfx::Buffer vertices = d.mesh ? d.mesh->block->buffer : chunk->flats;
            if (vertices != meshes) {
                meshes = vertices;
                const gfx::Buffer buffers[2] = {meshes, numbers_};
                const std::uint64_t offsets[2] = {0, 0};
                cmd->BindVertexBuffers(2, buffers, offsets, nullptr);
            }
            if (!d.mesh) {
                if (numbers_ != indices) cmd->BindIndices(indices = numbers_, 0);
                cmd->DrawIndexed(d.flat_end - d.flat, 0, std::int32_t(first.flats + d.flat - low_flat), 1, first_draw + std::uint32_t(i));
                ++drawn;
                continue;
            }
            const std::uint32_t own = d.list_end - d.list;
            const gfx::Buffer from = own ? chunk->lists : meshes;
            if (from != indices) cmd->BindIndices(indices = from, 0);
            cmd->DrawIndexed(own ? own : d.mesh->count, own ? first.indices + d.list - low_index : d.mesh->first, d.mesh->base, 1,
                             first_draw + std::uint32_t(i));
            ++drawn;
        }
        at += n;
    }
    Drop();
    return drawn;
}

}  // namespace ps2gpu
