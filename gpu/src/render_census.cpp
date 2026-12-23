#include "ps2gpu/render_census.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <tuple>
#include <vector>

#include "ps2gpu/gs_renderer.h"

namespace ps2gpu::render_census {
namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

// A material as it is asked for: the names the report's columns have.
constexpr const char* kNames[] = {"part", "psm", "fbmsk", "blend", "a", "b", "c", "d", "fix", "pabe", "atst", "aref", "afail",
                                  "ztst", "zwrite", "date", "tex", "tfx", "tcc", "bilinear", "mip", "wms", "wmt", "fog",
                                  "gouraud", "program", "chosen", "shaderblend", "copies", "tag", "own", "talpha", "valpha", "see_through"};
constexpr std::size_t kFields = sizeof kNames / sizeof *kNames;
using Material = std::array<u32, kFields>;
struct Total {
    u64 draws = 0, triangles = 0, pictures = 0, last = ~0ull, textures_w = 0;
};

const char* const kCountNames[kCounts] = {"pipelines", "descriptors", "pushes", "push_bytes", "vertex_buffers", "index_buffers",
                                          "scissors", "viewports", "states", "barriers", "passes", "dispatches", "image_copies",
                                          "image_uploads", "read_backs", "vk_draws", "ring_bytes", "staging_bytes", "meshes",
                                          "mesh_bytes"};

std::atomic<u64> g_count[kCounts];
u64 g_before[kCounts] = {};
std::atomic<u64> g_ns[kSides][128], g_calls[kSides][128];
std::atomic<u64> g_pictures{0};

// A picture's own numbers.
enum Own { kDraws, kMeshDraws, kChosenDraws, kTriangles, kMeshTriangles, kChosenTriangles, kOpaque, kBlended, kCutOut, kNotKnown, kDistinctMeshes,
           kMeshAgain, kSameAgain, kMaterials, kMaterialTextures, kTextures, kChangesNow, kGroups, kGroupsTextured, kTargets,
           kTargetChanges, kOwn };
const char* const kOwnNames[kOwn] = {"draws", "mesh_draws", "chosen_draws", "triangles", "mesh_triangles", "chosen_triangles",
                                     "opaque_draws", "blended_draws", "of_the_opaque_with_holes", "of_the_blended_not_known", "distinct_meshes", "mesh_drawn_again",
                                     "mesh_material_texture_again", "materials", "material_textures", "textures",
                                     "material_changes_in_order", "groups_if_sorted", "groups_if_sorted_by_texture_too", "targets",
                                     "target_changes"};

struct Census {
    std::map<Material, Total> materials;
    std::map<u64, u32> texture_alpha;                                       // 1: some 0, 2: some between, 4: 0x80, 8: more
    std::map<u64, std::pair<float, float>> mesh_alpha;
    std::map<std::tuple<u32, u32, u32, u32, u32, u32>, Total> targets;      // fbp, fbw, psm, w, h, scale
    std::map<std::tuple<u32, u32, u32>, Total> sizes;                       // a texture's size, its kind
    std::vector<std::array<u32, kOwn>> pictures;
    std::vector<std::array<u64, kCounts>> counts;

    std::array<u32, kOwn> own{};
    std::set<const void*> meshes;
    std::set<std::tuple<const void*, Material, u64>> same;
    std::set<Material> now, opaque;
    std::set<std::pair<Material, u64>> now_textures, opaque_textures;
    std::set<u64> textures;
    std::set<u32> picture_targets;
    Material last{};
    Material last_blended{};
    u64 last_blended_texture = 0;
    u32 last_target = ~0u;
    bool opaque_open = false;           // (a blended draw ends what may be sorted before it, in one target)
    u64 picture = 0;
};
Census& C() {
    static Census census;
    return census;
}

/* What the blend leaves is the source: (A - B) * C + D. */
bool SourceOnly(const GsDrawState& s) {
    return !s.blend || (s.a == s.b && s.d == BlendColour::Source) ||
           (s.c == BlendAlpha::Fix && s.fix == 0x80 && s.a == BlendColour::Source && s.b == s.d);
}

}  // namespace

bool On() {
    static const bool on = [] {
        const char* e = std::getenv("PS2HOST_RENDER_CENSUS");
        return e && *e && std::strcmp(e, "0") != 0 && std::strcmp(e, "time") != 0;
    }();
    return on;
}

bool Timing() {
    static const bool on = [] {
        const char* e = std::getenv("PS2HOST_RENDER_CENSUS");
        return e && !std::strcmp(e, "time");
    }();
    return on;
}

u64 Timed::Now() {
    return u64(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

void Timed::Spent(Side side, u32 part, u64 ns) {
    g_ns[side][part & 127].fetch_add(ns, std::memory_order_relaxed);
    g_calls[side][part & 127].fetch_add(1, std::memory_order_relaxed);
}

void Add(Count what, u64 n) {
    if (On()) g_count[what].fetch_add(n, std::memory_order_relaxed);
}

void Texture(u64 key, const u32* pixels, u64 count) {
    if (!On()) return;
    u32 kinds = 0;
    for (u64 i = 0; i < count; ++i) {
        const u32 a = pixels[i] >> 24;
        kinds |= !a ? 1 : a < 0x80 ? 2 : a == 0x80 ? 4 : 8;
    }
    C().texture_alpha[key] = kinds;
}

void Mesh(u64 key, const void* quads, u64 quad_count) {
    if (!On()) return;
    const float* q = static_cast<const float*>(quads);
    float low = 1e30f, high = -1e30f;
    // (its first two vertices are the kept ones' places: empty)
    for (u64 v = 8; v + 4 <= quad_count; v += 4) {
        const float a = q[v * 4 + 11];
        if (!(a >= 0.0f)) continue;
        low = std::min(low, a), high = std::max(high, a);
    }
    C().mesh_alpha[key] = {low, high};
}

void MeshAlpha(u64 key, float factor, u32* low, u32* high) {
    if (!On()) return;
    const auto found = C().mesh_alpha.find(key);
    if (found == C().mesh_alpha.end() || found->second.first > found->second.second) return;
    *low = u32(std::min(found->second.first, 128.0f) * factor);
    *high = u32(std::min(found->second.second, 128.0f) * factor);
}

void Add(const Draw& d) {
    if (!On()) return;
    Census& c = C();
    const GsDrawState& s = *d.state;
    const bool source = SourceOnly(s);
    const bool tested = s.alpha_test && s.atst != 1;
    const u32 kind = !s.textured ? 0 : s.texture_target ? 2 + s.tex_format : 1;
    // What its alphas are: the texture's kinds, the vertices' (1 all 0x80, 2 less, 4 more, 0 not known), and whether the
    // blend shows what is behind: 0 nowhere, 1 only through holes (and their filtered edges), 2 it does, 3 not known.
    u32 texture_kinds = 0;
    if (s.textured && s.tcc && !s.texture_target) {
        const auto found = c.texture_alpha.find(s.texture);
        texture_kinds = found == c.texture_alpha.end() ? 0 : found->second;
    }
    const u32 vertex_kinds = d.alpha_low > d.alpha_high ? 0 : (d.alpha_low < 0x80 ? 2u : 0u) | (d.alpha_high > 0x80 ? 4u : 0u) |
                             (d.alpha_low <= 0x80 && d.alpha_high >= 0x80 ? 1u : 0u);
    u32 through = 3;
    if (source) through = 0;
    else if (!(s.a == BlendColour::Source && s.b == s.d && s.b == BlendColour::Dest && s.c == BlendAlpha::Source)) through = 2;
    else if (vertex_kinds & 6) through = 2;
    else if (vertex_kinds == 1)
        through = !s.textured || !s.tcc ? 0 : !texture_kinds ? 3 : texture_kinds & 10 ? 2 : texture_kinds & 1 ? 1 : 0;
    Material m = {s.part, s.psm, s.fbmsk, u32(!source), source ? 0 : u32(s.a), source ? 0 : u32(s.b), source ? 0 : u32(s.c),
                  source ? 0 : u32(s.d), !source && s.c == BlendAlpha::Fix ? s.fix : 0, u32(s.blend && s.pabe),
                  tested ? s.atst : 1, tested ? s.aref : 0, tested ? s.afail : 0, s.depth ? s.ztst : 1,
                  u32(s.depth && s.depth_write), u32(s.date) + u32(s.date && s.datm), kind, s.textured ? u32(s.tfx) : 0,
                  u32(s.textured && s.tcc), u32(s.textured && s.bilinear), s.textured ? s.mip & 0x3FF : 0, s.textured ? s.wms : 0,
                  s.textured ? s.wmt : 0, u32(s.fog), u32(s.gouraud), d.mesh ? 1 + d.program : 0, u32(d.chosen),
                  u32(d.shader_blend), u32(d.copies), s.tag, u32(s.fbp >= 512),
                  texture_kinds, vertex_kinds, through};
    const auto count = [&](Total& t) {
        ++t.draws;
        t.triangles += d.vertices / 3;
        if (t.last != c.picture) ++t.pictures, t.last = c.picture;
    };
    count(c.materials[m]);
    count(c.targets[{s.fbp, s.fbw, s.psm, s.width, s.height, d.scale}]);
    if (s.textured) count(c.sizes[{d.width, d.height, kind}]);

    auto& o = c.own;

    const u32 triangles = d.vertices / 3;
    const u64 texture = !s.textured ? 0 : s.texture_target ? (1ull << 63 | s.tex_fbp) : s.texture;
    Material plain = m;                 // (whoever draws it, however its triangles came: one pipeline and one set of constants)
    plain[0] = plain[26] = plain[31] = plain[32] = plain[33] = 0;
    ++o[kDraws], o[kTriangles] += triangles;
    if (d.mesh) {
        ++o[kMeshDraws], o[kMeshTriangles] += triangles;
        if (d.chosen) ++o[kChosenDraws], o[kChosenTriangles] += triangles;
        if (!c.meshes.insert(d.mesh).second) ++o[kMeshAgain];
        if (!d.chosen && !c.same.insert({d.mesh, plain, texture}).second) ++o[kSameAgain];
    }
    const bool solid = through == 0 || (through == 1 && tested);
    ++o[solid ? kOpaque : kBlended];
    if (through == 1) ++o[kCutOut];
    if (through == 3) ++o[kNotKnown];
    c.now.insert(plain);
    c.now_textures.insert({plain, texture});
    if (s.textured) c.textures.insert(texture);
    if (plain != c.last) ++o[kChangesNow], c.last = plain;
    const u32 target = s.fbp << 8 | s.psm;
    c.picture_targets.insert(target);
    if (target != c.last_target) {
        ++o[kTargetChanges];
        c.last_target = target;
        c.opaque.clear(), c.opaque_textures.clear();
        c.last_blended = Material{};
    }
    // Drawn as few groups as the game's order allows: opaque ones that test and write depth by material, whatever their
    // place in the target's pass; the rest in the game's order, joined where neighbours are alike.
    if (solid && s.depth && s.depth_write && s.ztst >= 2) {
        if (c.opaque.insert(plain).second) ++o[kGroups];
        if (c.opaque_textures.insert({plain, texture}).second) ++o[kGroupsTextured];
    } else {
        if (plain != c.last_blended) ++o[kGroups];
        if (plain != c.last_blended || texture != c.last_blended_texture) ++o[kGroupsTextured];
        c.last_blended = plain, c.last_blended_texture = texture;
    }
}

void PictureEnds() {
    if (Timing()) ++g_pictures;
    if (!On()) return;
    Census& c = C();
    if (!c.own[kDraws]) return;
    c.own[kDistinctMeshes] = u32(c.meshes.size());
    c.own[kMaterials] = u32(c.now.size());
    c.own[kMaterialTextures] = u32(c.now_textures.size());
    c.own[kTextures] = u32(c.textures.size());
    c.own[kTargets] = u32(c.picture_targets.size());
    c.pictures.push_back(c.own);
    std::array<u64, kCounts> counts;
    for (int i = 0; i < kCounts; ++i) {
        const u64 now = g_count[i].load(std::memory_order_relaxed);
        counts[i] = now - g_before[i];
        g_before[i] = now;
    }
    c.counts.push_back(counts);
    c.own = {};
    c.meshes.clear(), c.same.clear(), c.now.clear(), c.opaque.clear(), c.now_textures.clear(), c.opaque_textures.clear();
    c.textures.clear(), c.picture_targets.clear();
    c.last = c.last_blended = Material{};
    c.last_target = ~0u;
    ++c.picture;
}

std::string Report() {
    if (Timing()) {
        std::string out = "\n[render census] kicks " + std::to_string(g_pictures.load());
        for (int side = 0; side < kSides; ++side)
            for (u32 part = 0; part < 128; ++part) {
                if (!g_calls[side][part]) continue;
                char text[160];
                std::snprintf(text, sizeof text, "\n[render census] time side=%s part=%u ms=%.2f calls=%llu", side ? "renderer" : "bridge",
                              part, double(g_ns[side][part].load()) / 1e6, (unsigned long long)g_calls[side][part].load());
                out += text;
            }
        return out;
    }
    if (!On()) return "";
    Census& c = C();
    std::string out = "\n[render census] pictures " + std::to_string(c.pictures.size());
    char text[256];
    const auto line = [&](const char* name, std::vector<u64> v) {
        if (v.empty()) return;
        u64 sum = 0;
        for (u64 n : v) sum += n;
        std::sort(v.begin(), v.end());
        std::snprintf(text, sizeof text, "\n[render census] picture %s all %llu mean %.1f median %llu p95 %llu most %llu", name,
                      (unsigned long long)sum, double(sum) / double(v.size()), (unsigned long long)v[v.size() / 2],
                      (unsigned long long)v[v.size() * 95 / 100], (unsigned long long)v.back());
        out += text;
    };
    for (int i = 0; i < kOwn; ++i) {
        std::vector<u64> v;
        for (const auto& p : c.pictures) v.push_back(p[i]);
        line(kOwnNames[i], std::move(v));
    }
    for (int i = 0; i < kCounts; ++i) {
        std::vector<u64> v;
        for (const auto& p : c.counts) v.push_back(p[i]);
        line(kCountNames[i], std::move(v));
    }
    const auto totals = [&](const Total& t) {
        std::snprintf(text, sizeof text, " draws=%llu triangles=%llu pictures=%llu", (unsigned long long)t.draws,
                      (unsigned long long)t.triangles, (unsigned long long)t.pictures);
        out += text;
    };
    for (const auto& [m, t] : c.materials) {
        out += "\n[render census] material";
        for (std::size_t i = 0; i < kFields; ++i) {
            std::snprintf(text, sizeof text, " %s=%u", kNames[i], unsigned(m[i]));
            out += text;
        }
        totals(t);
    }
    for (const auto& [k, t] : c.targets) {
        const auto& [fbp, fbw, psm, w, h, scale] = k;
        std::snprintf(text, sizeof text, "\n[render census] target fbp=%u fbw=%u psm=%u w=%u h=%u scale=%u", fbp, fbw, psm, w, h, scale);
        out += text;
        totals(t);
    }
    for (const auto& [k, t] : c.sizes) {
        const auto& [w, h, kind] = k;
        std::snprintf(text, sizeof text, "\n[render census] texture w=%u h=%u tex=%u", w, h, kind);
        out += text;
        totals(t);
    }
    return out;
}

}  // namespace ps2gpu::render_census
