#include "scene_shadows.h"

#include "world_shadow_vert.h"
#include "thing_shadow_vert.h"
#include "world_shadow_frag.h"
#include "scene_shadows_comp.h"
#include "scene_shadows_light_comp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ps2gpu {

namespace {

struct V3 {
    float x = 0, y = 0, z = 0;
};
V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 operator*(V3 a, float k) { return {a.x * k, a.y * k, a.z * k}; }
float Dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 Cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
V3 Unit(V3 a) {
    const float l = std::sqrt(Dot(a, a));
    return l > 1e-12f ? a * (1.0f / l) : V3{0, 1, 0};
}
float Bright(const float c[3]) { return std::max(0.0f, 0.3f * c[0] + 0.59f * c[1] + 0.11f * c[2]); }

/* One figure: the meshes under one light, near one another. */
struct Figure {
    std::vector<std::size_t> meshes;
    const scene::FigureLight* light;
    const float* ambient;
    V3 low, high;
    bool thing = false;                     // (a room's: one mesh or more by one matrix)
    float casts = 1.0f;
    float part[3] = {1, 1, 1};              // how much of each of its lights this shadow is of
    int lamp = -1;                          // (one lamp's alone: which)
    float least = 0.72f;                    // how high its light stands at least
    float strong = 1.0f;
};

struct FigureRecord {
    float across[4], down[4], toward[4], light[4], square[4], size[4];
};
struct LayRecord {
    std::int32_t area[4];
    float eye[4], along_x[4], along_y[4], along[4], depths[4], up[4];
};
static_assert(sizeof(FigureRecord) == 96 && sizeof(LayRecord) == 112);

/* How bright one of a figure's lights is at `middle`, and the way to it. */
float BrightOf(const Figure& f, int i, V3 middle, V3* way) {
    V3 l{f.light->from[i][0], f.light->from[i][1], f.light->from[i][2]};
    float bright = Bright(f.light->angle[i]);
    if (i) {
        l = l - middle;
        const float away = std::sqrt(Dot(l, l));
        bright *= std::min(f.light->reach[i] / std::max(away, 1e-6f), 1.0f);
    }
    *way = l;
    return bright;
}
float Between(float from, float to, float x) {
    const float t = std::clamp((x - from) / (to - from), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

/* A lamp near a figure - a shot's flash, a fire, any other - that gives it a good part of its light throws a shadow of its own:
   out of `f`, the figure's own, goes that part, and as dark as it was are the two together. Not one in its own hand. The parts
   go over into one another, not from one to the other: nothing jumps as it walks past a lamp. */
void OwnLamps(Figure* f, std::vector<Figure>* lamps) {
    const V3 middle = (f->low + f->high) * 0.5f, size = f->high - f->low;
    const float large = std::max({size.x, size.y, size.z});
    float bright[3], all = 0.0f, left = 0.0f, away[3];
    for (int i = 0; i < 3; ++i) {
        V3 way;
        all += bright[i] = BrightOf(*f, i, middle, &way), away[i] = std::sqrt(Dot(way, way));
    }
    if (!(all > 0.0f)) return;
    const float share = 1.0f / (all + Bright(f->ambient));
    for (int i = 1; i < 3; ++i) {
        const float own = Between(0.18f, 0.4f, bright[i] * share) * Between(0.45f, 0.65f, away[i] / std::max(large, 1.0f));
        if (own < 0.02f) continue;
        Figure one = *f;
        for (int k = 0; k < 3; ++k) one.part[k] = k == i ? 1.0f : 0.0f;
        one.lamp = i, one.least = 0.3f, one.strong = std::pow(own * bright[i] / all, 0.6f);
        lamps->push_back(std::move(one));
        f->part[i] = 1.0f - own;
    }
    for (int i = 0; i < 3; ++i) left += bright[i] * f->part[i];
    f->strong = std::pow(left / all, 0.6f);
}

/* Where the light on a figure comes from, all three taken together by how bright each is there; and how much of all the
   light that is. Never from lower than some 45 degrees up: a lamp at the height of a face would throw a shadow through the
   whole room, and the walls that stop it are not looked at. */
V3 From(const Figure& f, V3 up, float* share) {
    const V3 middle = (f.low + f.high) * 0.5f;
    V3 sum;
    float all = 0.0f;
    for (int i = 0; i < 3; ++i) {
        V3 l;
        const float bright = BrightOf(f, i, middle, &l);
        if (Dot(l, l) < 1e-12f || !(bright > 0.0f)) continue;
        sum = sum + Unit(l) * (bright * f.part[i]);
        all += bright;
    }
    const float around = Bright(f.ambient);
    *share = all > 0.0f ? all / (all + around) : 0.0f;
    if (all <= 0.0f || Dot(sum, sum) < 1e-8f * all * all) return up;
    V3 way = Unit(sum);
    const float kLeast = f.least;
    if (Dot(way, up) < kLeast) {
        const V3 flat = way - up * Dot(way, up);
        way = Dot(flat, flat) > 1e-12f ? Unit(flat) * std::sqrt(1.0f - kLeast * kLeast) + up * kLeast : up;
    }
    return way;
}

}  // namespace

SceneShadows::Camera SceneShadows::Camera::From(const float* nine) {
    Camera c;
    const V3 x{nine[0], nine[1], nine[2]}, y{nine[3], nine[4], nine[5]};
    if (Dot(x, x) < 0.5f || Dot(y, y) < 0.5f) return c;
    const V3 z = Cross(x, y);
    const auto put = [](float* to, V3 v) { to[0] = v.x, to[1] = v.y, to[2] = v.z; };
    put(c.across, x), put(c.up, y), put(c.behind, z), put(c.middle, {nine[6], nine[7], nine[8]});
    return c;
}

SceneShadows::~SceneShadows() {
    for (Ring& r : rings_) {
        for (Chunk& c : r.chunks) g_.Destroy(c.buffer);
        g_.Destroy(r.pool);
    }
    g_.Destroy(rows_pool_);
    g_.Destroy(draw_), g_.Destroy(draw_thing_), g_.Destroy(lay_[0]), g_.Destroy(lay_[1]);
    g_.Destroy(draw_layout_), g_.Destroy(lay_pipeline_layout_);
    g_.Destroy(rows_layout_), g_.Destroy(lay_layout_);
    g_.Destroy(vertex_), g_.Destroy(thing_), g_.Destroy(pixel_), g_.Destroy(compute_[0]), g_.Destroy(compute_[1]);
    g_.Destroy(nearest_);
    g_.Destroy(view_), g_.Destroy(image_);
}

bool SceneShadows::Init(gfx::PipelineCache cache) {
    if (ready_ || failed_) return ready_;
    failed_ = true;
    gfx::ImageDesc image;
    image.width = image.height = kSize;
    image.format = gfx::Format::kDepth32Stencil8;
    image.use = gfx::kUseDepth | gfx::kUseSampled;
    image.alone = true;
    if (g_.MakeImage(image, &image_) != gfx::Made::kYes) return false;
    if (!(view_ = g_.MakeView(image_, image.format, gfx::kDepth, 1))) return false;
    vertex_ = g_.MakeShader(spirv_world_shadow_vert, sizeof spirv_world_shadow_vert);
    thing_ = g_.MakeShader(spirv_thing_shadow_vert, sizeof spirv_thing_shadow_vert);
    pixel_ = g_.MakeShader(spirv_world_shadow_frag, sizeof spirv_world_shadow_frag);
    compute_[0] = g_.MakeShader(spirv_scene_shadows_comp, sizeof spirv_scene_shadows_comp);
    compute_[1] = g_.MakeShader(spirv_scene_shadows_light_comp, sizeof spirv_scene_shadows_light_comp);
    if (!vertex_ || !thing_ || !pixel_ || !compute_[0] || !compute_[1]) return false;
    const gfx::SetLayoutEntry rows{0, gfx::Binding::kStorageBuffer, gfx::kVertexStage};
    const gfx::SetLayoutEntry lay[4] = {{0, gfx::Binding::kStorageImage, gfx::kComputeStage},
                                        {1, gfx::Binding::kSampledImage, gfx::kComputeStage},
                                        {2, gfx::Binding::kSampledImage, gfx::kComputeStage},
                                        {3, gfx::Binding::kStorageBuffer, gfx::kComputeStage}};
    rows_layout_ = g_.MakeSetLayout(&rows, 1), lay_layout_ = g_.MakeSetLayout(lay, 4);
    if (!rows_layout_ || !lay_layout_) return false;
    const gfx::PushRange push{gfx::kVertexStage, 0, 8};
    draw_layout_ = g_.MakePipelineLayout(&rows_layout_, 1, &push, 1);
    lay_pipeline_layout_ = g_.MakePipelineLayout(&lay_layout_, 1, nullptr, 0);
    if (!draw_layout_ || !lay_pipeline_layout_) return false;
    const gfx::VertexBuffer buffer{0, std::uint32_t(sizeof(scene::FigureVertex))};
    const gfx::VertexField fields[3] = {{0, 0, gfx::Format::kRgb32Float, 0},
                                        {1, 0, gfx::Format::kRgba32Float, 32},
                                        {2, 0, gfx::Format::kR32Uint, 48}};
    gfx::GraphicsDesc d;
    d.vertex = vertex_, d.fragment = pixel_, d.layout = draw_layout_;
    d.vertex_buffers = &buffer, d.vertex_buffer_count = 1;
    d.vertex_fields = fields, d.vertex_field_count = 3;
    d.colour = false;
    d.depth_test = d.depth_write = true, d.depth_compare = gfx::Compare::kGreaterOrEqual;
    if (!(draw_ = g_.MakeGraphicsPipeline(d, cache))) return false;
    const gfx::VertexBuffer things{0, std::uint32_t(sizeof(scene::Vertex))};
    d.vertex = thing_, d.vertex_buffers = &things, d.vertex_field_count = 1;
    if (!(draw_thing_ = g_.MakeGraphicsPipeline(d, cache))) return false;
    for (int i = 0; i < 2; ++i)
        if (!(lay_[i] = g_.MakeComputePipeline(compute_[i], lay_pipeline_layout_, cache))) return false;
    const gfx::SetPoolSize one{gfx::Binding::kStorageBuffer, 64};
    if (!(rows_pool_ = g_.MakeSetPool(64, &one, 1, false))) return false;
    const gfx::SetPoolSize sizes[3] = {{gfx::Binding::kStorageImage, kSets}, {gfx::Binding::kSampledImage, 2 * kSets},
                                       {gfx::Binding::kStorageBuffer, kSets}};
    for (Ring& r : rings_)
        if (!(r.pool = g_.MakeSetPool(kSets, sizes, 3, false))) return false;
    if (!(nearest_ = g_.MakeSampler({}))) return false;
    failed_ = false, ready_ = true;
    return true;
}

void SceneShadows::Follow(const float at[3], int kind, const float lamp[3], float from[3], float* share) {
    const float now = now_;
    // (the time goes round at kTimeRound: two looks at one place are never that far apart)
    const auto seconds = [&](const Followed& f) { return now < f.when ? now - f.when + kTimeRound : now - f.when; };
    followed_.erase(std::remove_if(followed_.begin(), followed_.end(), [&](const Followed& f) { return seconds(f) > 0.5f; }),
                    followed_.end());
    Followed* mine = nullptr;
    float nearest = 60.0f * 60.0f;
    for (Followed& f : followed_) {
        const float x = f.at[0] - at[0], y = f.at[1] - at[1], z = f.at[2] - at[2], d = x * x + y * y + z * z;
        if (f.kind != kind || !(d < nearest)) continue;
        const float lx = f.lamp[0] - lamp[0], ly = f.lamp[1] - lamp[1], lz = f.lamp[2] - lamp[2];
        if (lx * lx + ly * ly + lz * lz < 40.0f * 40.0f) nearest = d, mine = &f;
    }
    if (!mine) {
        followed_.push_back({{at[0], at[1], at[2]}, {from[0], from[1], from[2]}, *share, now, kind, {lamp[0], lamp[1], lamp[2]}});
        return;
    }
    constexpr float kTime = 0.7f;           // (seconds; a lamp's flicker is some tenths of one)
    const float part = 1.0f - std::exp(-seconds(*mine) / kTime);
    const V3 was{mine->from[0], mine->from[1], mine->from[2]}, is{from[0], from[1], from[2]};
    const V3 to = Unit(was + (is - was) * part);
    *share = mine->share += (*share - mine->share) * part;
    from[0] = mine->from[0] = to.x, from[1] = mine->from[1] = to.y, from[2] = mine->from[2] = to.z;
    std::copy(at, at + 3, mine->at), std::copy(lamp, lamp + 3, mine->lamp), mine->when = now;
}

SceneShadows::Chunk* SceneShadows::Room(std::uint32_t bytes, std::uint32_t* at) {
    Ring& ring = rings_[g_.slot()];
    if (!ring.reset_pending) {
        ring.reset_pending = true;
        g_.AfterSubmit([this, &ring] {
            ring.chunk = 0, ring.used = 0, ring.sets = 0, ring.reset_pending = false;
            g_.ResetSetPool(ring.pool);
        });
    }
    bytes = (bytes + 255) & ~255u;
    if (bytes > kBytes || ring.sets >= kSets) return nullptr;
    if (ring.chunk < ring.chunks.size() && ring.used + bytes > kBytes) ++ring.chunk, ring.used = 0;
    if (ring.chunk == ring.chunks.size()) {
        Chunk c;
        void* mapped = nullptr;
        c.buffer = g_.MakeBuffer(kBytes, gfx::kUseStorage, gfx::Memory::kHost, &mapped);
        c.rows = mapped ? g_.MakeSet(rows_pool_, rows_layout_) : nullptr;
        if (!c.rows) return g_.Destroy(c.buffer), nullptr;
        c.mapped = static_cast<std::uint8_t*>(mapped);
        const gfx::SetWrite write = gfx::SetWrite::Data(0, c.buffer);
        g_.WriteSet(c.rows, &write, 1);
        ring.chunks.push_back(c), ring.used = 0;
    }
    *at = ring.used;
    ring.used += bytes;
    return &ring.chunks[ring.chunk];
}

void SceneShadows::Say(const SceneRenderer::Casters& casters, bool depth) const {
    std::fprintf(stderr, "[shadows] %s, depth %d, %zu meshes, %zu things\n", ready_ ? "ready" : "not ready", int(depth), casters.meshes.size(), casters.things.size());
    for (const SceneRenderer::CasterThing& c : casters.things)
        std::fprintf(stderr, "[shadows]  a thing of %u triangles, %g of one, its box %g %g %g to %g %g %g\n", c.count / 3, c.casts, c.low[0], c.low[1], c.low[2], c.high[0], c.high[1], c.high[2]);
    const scene::FigureLight* last = nullptr;
    for (const SceneRenderer::Caster& c : casters.meshes) {
        if (last && !std::memcmp(last, &c.light, sizeof c.light)) continue;
        last = &c.light;
        std::fprintf(stderr, "[shadows]  %u triangles, %u balls, %u rows of bones\n", c.count / 3, c.balls, c.rows);
        Figure f{{}, &c.light, c.ambient, {c.low[0], c.low[1], c.low[2]}, {c.high[0], c.high[1], c.high[2]}};
        float share = 0.0f;
        const V3 from = From(f, {casters.up[0], casters.up[1], casters.up[2]}, &share);
        std::fprintf(stderr, "[shadows]  %g %g %g to %g %g %g, solid %g, ambient %g; light from %g %g %g, %g of all\n", c.low[0], c.low[1], c.low[2],
                     c.high[0], c.high[1], c.high[2], c.solid, Bright(c.ambient), from.x, from.y, from.z, share);
        for (int i = 0; i < 3; ++i)
            std::fprintf(stderr, "[shadows]    %d: %g %g %g reach %g bright %g, around %g\n", i, c.light.from[i][0], c.light.from[i][1], c.light.from[i][2],
                         c.light.reach[i], Bright(c.light.angle[i]), Bright(c.light.around[i]));
    }
}

std::size_t SceneShadows::Record(gfx::Commands* cmd, const SceneRenderer::Casters& casters, const Target& target, const How& how) {
    if (!ready_ || casters.meshes.empty() || !target.area.extent.width || !target.area.extent.height) return 0;
    const float strength = how.strength, look = how.look, now = how.now;
    const V3 up{casters.up[0], casters.up[1], casters.up[2]};
    const V3 across_{how.camera.across[0], how.camera.across[1], how.camera.across[2]}, up_{how.camera.up[0], how.camera.up[1], how.camera.up[2]},
        behind_{how.camera.behind[0], how.camera.behind[1], how.camera.behind[2]};
    const auto to_world = [&](V3 v) { return across_ * v.x + up_ * v.y + behind_ * v.z; };
    const auto to_camera = [&](V3 v) { return V3{Dot(v, across_), Dot(v, up_), Dot(v, behind_)}; };
    now_ = now > 0.0f ? now
                      : float(std::fmod(std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(), double(kTimeRound)));
    constexpr float kGone = 380.0f;         // (how far below one its shadow ends: scene_shadows.comp's)
    constexpr std::size_t kBody = 6;        // (the parts a body has at least)
    constexpr float kThing = 80.0f;         // (the longest thing in a hand)
    // The figures: a mesh belongs to the one before it under the same light whose place it touches (a hand's thing, hair).
    std::vector<Figure> figures;
    for (std::size_t i = 0; i < casters.meshes.size(); ++i) {
        const SceneRenderer::Caster& c = casters.meshes[i];
        const V3 low{c.low[0], c.low[1], c.low[2]}, high{c.high[0], c.high[1], c.high[2]}, size = high - low;
        if (c.balls < kBody && std::max({size.x, size.y, size.z}) > kThing) continue;       // (a crate, a door: see below)
        Figure* to = nullptr;
        for (std::size_t k = figures.size(); k-- > 0 && !to;) {
            Figure& f = figures[k];
            if (std::memcmp(f.light, &c.light, sizeof c.light) != 0) continue;
            const float apart = 25.0f;
            if (low.x < f.high.x + apart && high.x > f.low.x - apart && low.y < f.high.y + apart && high.y > f.low.y - apart &&
                low.z < f.high.z + apart && high.z > f.low.z - apart)
                to = &f;
        }
        if (!to) figures.push_back({{}, &c.light, c.ambient, low, high}), to = &figures.back();
        to->meshes.push_back(i);
        to->low = {std::min(to->low.x, low.x), std::min(to->low.y, low.y), std::min(to->low.z, low.z)};
        to->high = {std::max(to->high.x, high.x), std::max(to->high.y, high.y), std::max(to->high.z, high.z)};
    }
    // Bodies alone throw one, and the small things on them (a gun has its own light): a crate or a door the game draws the same
    // way stands in a room whose picture has its shadow already.
    const auto parts = [&](const Figure& f) {
        std::size_t n = 0;
        for (const std::size_t i : f.meshes) n += casters.meshes[i].balls;
        return n;
    };
    for (std::size_t k = figures.size(); k-- > 0;) {
        if (parts(figures[k]) >= kBody) continue;
        const Figure thing = std::move(figures[k]);
        figures.erase(figures.begin() + std::ptrdiff_t(k));
        const V3 at = (thing.low + thing.high) * 0.5f;
        for (Figure& f : figures) {
            constexpr float kNear = 12.0f;
            if (parts(f) < kBody || at.x < f.low.x - kNear || at.x > f.high.x + kNear || at.y < f.low.y - kNear || at.y > f.high.y + kNear ||
                at.z < f.low.z - kNear || at.z > f.high.z + kNear)
                continue;
            f.meshes.insert(f.meshes.end(), thing.meshes.begin(), thing.meshes.end());
            break;
        }
    }
    bodies_.clear();
    for (const Figure& f : figures) {
        if (parts(f) < kBody) continue;
        const V3 middle = (f.low + f.high) * 0.5f;
        float floor = 1e30f;
        for (const std::size_t i : f.meshes) floor = std::min(floor, casters.meshes[i].floor);
        const float half = Dot(middle, up) - floor;
        if (!(half > 0.0f) || half > 300.0f) continue;
        const V3 feet = middle - up * half, head = middle + up * half;
        bodies_.push_back({{feet.x, feet.y, feet.z}, {head.x, head.y, head.z}});
    }
    if (figures.empty()) return 0;
    // The camera, from the view all of them were drawn by: x and y in the game's pixels times w, z, w.
    const float (*m)[4] = casters.view.to_picture;
    const V3 ax{m[0][0], m[1][0], m[2][0]}, ay{m[0][1], m[1][1], m[2][1]}, az{m[0][2], m[1][2], m[2][2]}, aw{m[0][3], m[1][3], m[2][3]};
    const V3 c0 = Cross(ay, aw), c1 = Cross(aw, ax), c2 = Cross(ax, ay);        // (the inverse's columns, times det)
    const double det = double(ax.x) * c0.x + double(ax.y) * c0.y + double(ax.z) * c0.z;
    const float ww = Dot(aw, aw);
    if (!(std::fabs(det) > 1e-20) || !(ww > 1e-20f)) return 0;
    const float over = float(1.0 / det);
    const V3 ix = c0 * over, iy = c1 * over, iw = c2 * over;
    const V3 eye = (ix * m[3][0] + iy * m[3][1] + iw * m[3][3]) * -1.0f;
    const float alpha = Dot(az, aw) / ww;                           // depth = alpha + beta / distance
    const float beta = m[3][2] - alpha * m[3][3];
    if (beta == 0.0f) return 0;
    const float px = target.picture[0] / target.viewport[0], py = target.picture[1] / target.viewport[1];
    const V3 along_x = ix * px, along_y = iy * py, along = ix * casters.view.corner[0] + iy * casters.view.corner[1] + iw;

    // The nearest first: a square each for as many as there are.
    const auto away = [&](const Figure& f) { return Dot((f.low + f.high) * 0.5f - eye, (f.low + f.high) * 0.5f - eye); };
    std::sort(figures.begin(), figures.end(), [&](const Figure& a, const Figure& b) { return away(a) < away(b); });
    // Shadows of single lamps, of the nearest figures: SOFT's alone.
    std::vector<Figure> lamps;
    static const bool one_only = std::getenv("PS2HOST_SHADOWS_LAMPS") && *std::getenv("PS2HOST_SHADOWS_LAMPS") == '0';      // (to compare)
    for (std::size_t k = 0; k < std::min<std::size_t>(figures.size(), 6) && !how.light && !one_only && lamps.size() < 6; ++k) OwnLamps(&figures[k], &lamps);
    // And the room's things that throw one (a crate that is pushed, a door that stands open), in the camera's space as the
    // figures are: a thing's matrix to the picture without the camera's. The light on it is the nearest figure's, from there.
    struct Thing {
        SceneRenderer::Caster caster;
        float rows[16], corners[32];
    };
    std::vector<Thing> things;
    things.reserve(casters.things.size());          // (pointed into)
    const std::size_t bodies = figures.size(), first_thing = casters.meshes.size();
    std::vector<Figure> more;
    for (const SceneRenderer::CasterThing& c : casters.things) {
        if (c.high[1] - c.low[1] < 2.0f) continue;                  // (a shadow painted on a plate, a car's: it lies there already)
        Thing t{};
        const auto row = [&](int r) {
            const float x = c.to_picture[r][0] - (r == 3 ? m[3][0] : 0), y = c.to_picture[r][1] - (r == 3 ? m[3][1] : 0),
                        w = c.to_picture[r][3] - (r == 3 ? m[3][3] : 0);
            return ix * x + iy * y + iw * w;
        };
        const V3 rows_[4] = {row(0), row(1), row(2), row(3)};
        for (int r = 0; r < 4; ++r) t.rows[r * 4] = rows_[r].x, t.rows[r * 4 + 1] = rows_[r].y, t.rows[r * 4 + 2] = rows_[r].z, t.rows[r * 4 + 3] = r == 3;
        t.caster.buffer = c.buffer, t.caster.base = c.base, t.caster.first = c.first, t.caster.count = c.count;
        t.caster.rows = 4, t.caster.balls = 8;
        V3 low{1e30f, 1e30f, 1e30f}, high{-1e30f, -1e30f, -1e30f};
        for (int k = 0; k < 8; ++k) {
            const V3 p = rows_[0] * (k & 1 ? c.high : c.low)[0] + rows_[1] * (k & 2 ? c.high : c.low)[1] + rows_[2] * (k & 4 ? c.high : c.low)[2] + rows_[3];
            t.corners[k * 4] = p.x, t.corners[k * 4 + 1] = p.y, t.corners[k * 4 + 2] = p.z;
            low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)}, high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
            t.caster.floor = std::min(t.caster.floor, Dot(p, up));
        }
        const V3 size = high - low, middle = (low + high) * 0.5f;
        constexpr float kLargest = 1500.0f, kFar = 4000.0f;     // (the half of a room that sinks is no thing)
        if (!(std::max({size.x, size.y, size.z}) < kLargest) || !(Dot(middle - eye, middle - eye) < kFar * kFar)) continue;
        const Figure* by = nullptr;
        for (std::size_t k = 0; k < bodies; ++k) {
            const V3 to = (figures[k].low + figures[k].high) * 0.5f - middle;
            const V3 best = by ? (by->low + by->high) * 0.5f - middle : V3{};
            if (!by || Dot(to, to) < Dot(best, best)) by = &figures[k];
        }
        // (the meshes of one model come one after another, by the same matrix)
        if (more.empty() || std::memcmp(things.back().rows, t.rows, sizeof t.rows) != 0) {
            more.push_back({{}, by->light, by->ambient, low, high});       // (all its lights as one)
            more.back().thing = true, more.back().casts = c.casts;
        }
        Figure& f = more.back();
        f.meshes.push_back(first_thing + things.size());
        f.low = {std::min(f.low.x, low.x), std::min(f.low.y, low.y), std::min(f.low.z, low.z)};
        f.high = {std::max(f.high.x, high.x), std::max(f.high.y, high.y), std::max(f.high.z, high.z)};
        things.push_back(t);
    }
    std::sort(more.begin(), more.end(), [&](const Figure& a, const Figure& b) { return away(a) < away(b); });
    constexpr std::size_t kThings = 8;
    if (more.size() > kThings) more.resize(kThings);
    figures.insert(figures.end(), lamps.begin(), lamps.end());
    figures.insert(figures.end(), more.begin(), more.end());
    if (figures.size() > kAcross * kAcross) figures.resize(kAcross * kAcross);
    const auto mesh_ = [&](std::size_t i) -> const SceneRenderer::Caster& { return i < first_thing ? casters.meshes[i] : things[i - first_thing].caster; };
    if (figures.size() > kAcross * kAcross) figures.resize(kAcross * kAcross);

    if (look >= 10.0f) {                    // (a test's: one figure's alone)
        const std::size_t one = std::size_t(look) - 10;
        if (one >= figures.size()) return 0;
        figures = {figures[one]};
        for (const std::size_t i : figures[0].meshes)
            std::fprintf(stderr, "[shadows] alone: %u triangles, %u balls, %g %g %g to %g %g %g\n", mesh_(i).count / 3, mesh_(i).balls, mesh_(i).low[0],
                         mesh_(i).low[1], mesh_(i).low[2], mesh_(i).high[0], mesh_(i).high[1], mesh_(i).high[2]);
    }
    // Their records, and the rows their meshes stand by.
    std::size_t rows = figures.size() * 3;
    for (const Figure& f : figures)
        for (const std::size_t i : f.meshes) rows += mesh_(i).rows;
    const std::uint32_t lay_bytes = std::uint32_t(sizeof(LayRecord) + figures.size() * sizeof(FigureRecord));
    const std::uint32_t lay_room = (lay_bytes + 255) & ~255u;
    std::uint32_t at = 0;
    Chunk* chunk = Room(lay_room + std::uint32_t(rows * 16), &at);
    if (!chunk) return 0;
    LayRecord lay{};
    std::vector<FigureRecord> records(figures.size());
    float* to_rows = reinterpret_cast<float*>(chunk->mapped + at + lay_room);
    std::uint32_t row = (at + lay_room) / 16;
    struct Draw {
        const SceneRenderer::Caster* caster;
        std::uint32_t which[2], square;
        bool thing;
    };
    std::vector<Draw> draws;
    // (what of the picture the shadows can reach: the corners of each one's box and of where it ends)
    float left = 1e30f, top = 1e30f, right = -1e30f, bottom = -1e30f;
    std::uint32_t seen = 0;                 // (those whose shadow can be in it)
    const gfx::Rect& area = target.area;
    const float ax0 = float(area.offset.x), ay0 = float(area.offset.y), ax1 = ax0 + float(area.extent.width), ay1 = ay0 + float(area.extent.height);
    const auto put = [&](const void* from, std::size_t count) { std::memcpy(to_rows, from, count * 16), to_rows += count * 4, row += std::uint32_t(count); };
    for (std::size_t k = 0; k < figures.size(); ++k) {
        const Figure& f = figures[k];
        float share = 0.0f;
        V3 light = to_world(From(f, up, &share));
        const V3 middle = to_world((f.low + f.high) * 0.5f - V3{how.camera.middle[0], how.camera.middle[1], how.camera.middle[2]});
        V3 lamp;
        if (f.lamp >= 0) lamp = to_world(V3{f.light->from[f.lamp][0], f.light->from[f.lamp][1], f.light->from[f.lamp][2]} - V3{how.camera.middle[0], how.camera.middle[1], how.camera.middle[2]});
        Follow(&middle.x, f.lamp >= 0 ? 2 : f.thing ? 1 : 0, &lamp.x, &light.x, &share);
        // (its square lies by the world: it does not turn about under the shadow's edge as the camera does)
        const V3 across = Unit(std::fabs(light.y) < 0.99f ? Cross({0, 1, 0}, light) : Cross({1, 0, 0}, light));
        light = to_camera(light);
        const V3 side = to_camera(across), other = Cross(light, side);
        float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
        float solid = 0.0f, floor = 1e30f;
        for (const std::size_t i : f.meshes) {
            const SceneRenderer::Caster& c = mesh_(i);
            solid = std::max(solid, c.solid * f.casts), floor = std::min(floor, c.floor);
            for (std::uint32_t s = 0; s < c.balls; ++s) {
                const float* ball = f.thing ? &things[i - first_thing].corners[s * 4] : &casters.balls[(std::size_t(c.first_ball) + s) * 4];
                const V3 p{ball[0], ball[1], ball[2]};
                const float on[3] = {Dot(p, side), Dot(p, other), Dot(p, light)};
                for (int l = 0; l < 3; ++l) lo[l] = std::min(lo[l], on[l] - ball[3]), hi[l] = std::max(hi[l], on[l] + ball[3]);
            }
        }
        const float wide = std::max({hi[0] - lo[0], hi[1] - lo[1], 1.0f}) * 1.02f + 32.0f;      // (room for the soft edge)
        const float deep = std::max(hi[2] - lo[2], 1.0f) * 1.01f + 1.0f;
        const float mx = (lo[0] + hi[0]) * 0.5f, my = (lo[1] + hi[1]) * 0.5f;
        // What of the picture its square and all below it can be in, cut off before the camera; none of it: it is passed over.
        float within[4] = {1e30f, 1e30f, -1e30f, -1e30f};
        const auto corner = [&](int c) {
            return side * (mx + (c & 1 ? 0.5f : -0.5f) * wide) + other * (my + (c & 2 ? 0.5f : -0.5f) * wide) + light * (c & 4 ? hi[2] : lo[2] - kGone);
        };
        const auto reaches = [&](V3 p, float w) {
            const float x = ((Dot(p, ax) + m[3][0]) / w - casters.view.corner[0]) / px, y = ((Dot(p, ay) + m[3][1]) / w - casters.view.corner[1]) / py;
            within[0] = std::min(within[0], x), within[1] = std::min(within[1], y), within[2] = std::max(within[2], x), within[3] = std::max(within[3], y);
        };
        for (int c = 0; c < 8; ++c) {
            constexpr float kBefore = 1.0f;
            const V3 p = corner(c);
            const float w = Dot(p, aw) + m[3][3];
            if (w >= kBefore) reaches(p, w);
            for (int bit = 1; bit < 8; bit <<= 1) {
                if (c & bit) continue;
                const V3 q = corner(c | bit);
                const float v = Dot(q, aw) + m[3][3];
                if ((w < kBefore) != (v < kBefore)) reaches(p + (q - p) * ((kBefore - w) / (v - w)), kBefore);
            }
        }
        if (!(within[0] < ax1 && within[2] > ax0 && within[1] < ay1 && within[3] > ay0) && look != 3.0f) continue;
        left = std::min(left, within[0]), top = std::min(top, within[1]), right = std::max(right, within[2]), bottom = std::max(bottom, within[3]);
        FigureRecord& r = records[seen];
        const auto line = [](float* to, V3 v, float by, float add) { to[0] = v.x * by, to[1] = v.y * by, to[2] = v.z * by, to[3] = add; };
        line(r.across, side, 1.0f / wide, 0.5f - mx / wide);
        line(r.down, other, 1.0f / wide, 0.5f - my / wide);
        line(r.toward, light, 1.0f / deep, (0.5f - lo[2]) / deep);
        r.light[0] = light.x, r.light[1] = light.y, r.light[2] = light.z;
        const float dark = std::clamp((0.38f + 0.42f * share) * strength * solid, 0.0f, 1.0f);
        r.light[3] = dark * f.strong;
        const std::uint32_t square = seen++;
        r.square[0] = float(square % kAcross) / kAcross, r.square[1] = float(square / kAcross) / kAcross;
        r.square[2] = 1.0f / kAcross, r.square[3] = float(kSquare);
        r.size[0] = wide, r.size[1] = deep, r.size[2] = floor, r.size[3] = f.lamp >= 0 ? 0.0f : dark;
        const std::uint32_t light_row = row;
        put(r.across, 3);
        for (const std::size_t i : f.meshes) {
            const SceneRenderer::Caster& c = mesh_(i);
            const std::uint32_t bones = row - c.first_bone;
            put(f.thing ? things[i - first_thing].rows : &casters.rows[std::size_t(c.first_row) * 4], c.rows);
            draws.push_back({&c, {light_row, bones}, square, f.thing});
        }
    }
    if (!seen) return 0;
    if (look == 3.0f) left = ax0, top = ay0, right = ax1, bottom = ay1;
    lay.area[0] = std::int32_t(std::clamp(std::floor(left) - 1.0f, ax0, ax1)), lay.area[1] = std::int32_t(std::clamp(std::floor(top) - 1.0f, ay0, ay1));
    lay.area[2] = std::int32_t(std::clamp(std::ceil(right) + 1.0f, ax0, ax1)), lay.area[3] = std::int32_t(std::clamp(std::ceil(bottom) + 1.0f, ay0, ay1));
    if (lay.area[2] <= lay.area[0] || lay.area[3] <= lay.area[1]) return 0;
    const auto three = [](float* to, V3 v, float fourth) { to[0] = v.x, to[1] = v.y, to[2] = v.z, to[3] = fourth; };
    three(lay.eye, eye, float(seen));
    three(lay.along_x, along_x, 0), three(lay.along_y, along_y, 0), three(lay.along, along, 1e8f);
    lay.depths[0] = beta, lay.depths[1] = alpha, lay.depths[2] = look;
    three(lay.up, up, 0);
    std::memcpy(chunk->mapped + at, &lay, sizeof lay);
    std::memcpy(chunk->mapped + at + sizeof lay, records.data(), records.size() * sizeof records[0]);
    g_.HostWrote(chunk->buffer, at, lay_room + rows * 16);

    // As the lights see them.
    const std::uint32_t aspects = gfx::kDepth | gfx::kStencil;
    cmd->Move(image_, aspects, 1, state_, gfx::State::kDepthTarget, gfx::kComputeStage);
    gfx::Attachment depth;
    depth.view = view_, depth.load = gfx::Load::kClear, depth.store = gfx::Store::kKeep;
    gfx::Pass pass;
    // (the squares in use alone: the rest is not looked at)
    const std::uint32_t used = seen, rows_used = (used + kAcross - 1) / kAcross;
    pass.area = {{0, 0}, {std::min(used, kAcross) * kSquare, rows_used * kSquare}}, pass.whole = {kSize, kSize}, pass.depth = &depth;
    cmd->BeginPass(pass);
    cmd->BindPipeline(gfx::Point::kGraphics, draw_);
    cmd->BindSets(gfx::Point::kGraphics, draw_layout_, 0, 1, &chunk->rows);
    std::uint32_t square = ~0u;
    gfx::Buffer meshes = nullptr;
    bool thing = false;
    for (const Draw& d : draws) {
        if (d.thing != thing) thing = d.thing, meshes = nullptr, cmd->BindPipeline(gfx::Point::kGraphics, thing ? draw_thing_ : draw_);
        if (d.square != square) {
            square = d.square;
            const std::int32_t x = std::int32_t(square % kAcross * kSquare), y = std::int32_t(square / kAcross * kSquare);
            cmd->SetViewport({float(x), float(y), float(kSquare), float(kSquare), 0, 1});
            cmd->SetScissor({{x, y}, {kSquare, kSquare}});
        }
        if (d.caster->buffer != meshes) {
            meshes = d.caster->buffer;
            const std::uint64_t none = 0;
            cmd->BindVertexBuffers(1, &meshes, &none, nullptr);
            cmd->BindIndices(meshes, 0);
        }
        cmd->Push(draw_layout_, gfx::kVertexStage, 0, 8, d.which);
        cmd->DrawIndexed(d.caster->count, d.caster->first, d.caster->base);
    }
    cmd->EndPass();
    cmd->Move(image_, aspects, 1, gfx::State::kDepthTarget, state_ = gfx::State::kDepthSampled, gfx::kComputeStage);

    // And on the picture.
    Ring& ring = rings_[g_.slot()];
    const gfx::Set set = g_.MakeSet(ring.pool, lay_layout_);
    if (!set) return 0;
    ++ring.sets;
    const gfx::SetWrite writes[4] = {gfx::SetWrite::Storage(0, target.colour),
                                     gfx::SetWrite::Sampled(1, nearest_, target.depth, gfx::State::kDepthSampled),
                                     gfx::SetWrite::Sampled(2, nearest_, view_, gfx::State::kDepthSampled),
                                     gfx::SetWrite::Data(3, chunk->buffer, at, lay_bytes)};
    g_.WriteSet(set, writes, 4);
    cmd->BindPipeline(gfx::Point::kCompute, lay_[how.light ? 1 : 0]);
    cmd->BindSets(gfx::Point::kCompute, lay_pipeline_layout_, 0, 1, &set);
    const std::uint32_t group = how.light ? 16 : 8;     // (pixels across: the light one takes four at once)
    cmd->Dispatch((std::uint32_t(lay.area[2] - lay.area[0]) + group - 1) / group, (std::uint32_t(lay.area[3] - lay.area[1]) + group - 1) / group, 1);
    return seen;
}

}  // namespace ps2gpu
