/*
 * Display lists blended (ps2host/display_list.h).
 */

#include "ps2host/display_list.h"
#include "ps2host/run.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ps2host {
namespace {

struct Code {
    u32 at;         // the code's word
    u32 code;
    u32 words;      // its data's, after it
    bool floats;    // an UNPACK V4-32: four floats a vector
};

struct Segment {
    u64 key;        // its codes'
    u32 first, end; // its codes
    // Its work alone: its UNPACKs, STCYCLs and microprogram calls (MSCAL,
    // MSCALF, MSCNT), to its last call - not the next thing's set-up that
    // may come at its end (its registers' DIRECT, a texture's DIRECTHL, an
    // MPG with BASE and OFFSET, a last UNPACK), which changes its key from
    // step to step though the thing is the same (File #1's floor items,
    // lamp glows, shadows: unmatched, stepped while the room blended).
    u64 work;
    // A MARK in it (a port's own, VifStream::on_mark): it names the thing.
    // The work is then the name and the first code alone, and its match is
    // looked for in the whole list, however far it moved.
    bool named;
};

bool Unpack(u32 code);

u64 WorkKey(const std::vector<Code>& codes, u32 first, u32 end, bool* named) {
    u32 last = end;
    *named = false;
    for (u32 j = first; j < end; ++j) {
        const u32 cmd = (codes[j].code >> 24) & 0x7F;
        if (cmd == 0x07) {
            *named = true;
            return ((1469598103934665603ull ^ codes[first].code) * 1099511628211ull ^ codes[j].code) * 1099511628211ull;
        }
        if (cmd == 0x14 || cmd == 0x15 || cmd == 0x17) last = j + 1;
    }
    u64 key = 1469598103934665603ull;
    for (u32 j = first; j < last; ++j) {
        const u32 code = codes[j].code, cmd = (code >> 24) & 0x7F;
        if (Unpack(code) || cmd == 0x01 || cmd == 0x14 || cmd == 0x15 || cmd == 0x17)
            key = (key ^ code) * 1099511628211ull;
    }
    return key;
}

/* A VIF code's data, in words after it. `cl`, `wl`: STCYCL's cycle - an
   UNPACK writing more than it reads (WL > CL, filling: Mister Mosquito's)
   reads CL vectors of each WL it writes. */
u32 DataWords(u32 code, u32 cl, u32 wl) {
    const u32 cmd = (code >> 24) & 0x7F;
    const u32 num = (code >> 16) & 0xFF;
    const u32 imm = code & 0xFFFF;
    if ((cmd & 0x60) == 0x60) {         // UNPACK: vn, vl - num vectors written
        const u32 vl = cmd & 3, vn = (cmd >> 2) & 3;
        u32 vectors = num ? num : 256;
        if (wl > cl) vectors = cl * (vectors / wl) + std::min(vectors % wl, cl);
        const u32 bits = (32u >> vl) * (vn + 1) * vectors;
        return (bits + 31) / 32;
    }
    switch (cmd) {
    case 0x20: return 1;                // STMASK
    case 0x30: case 0x31: return 4;     // STROW, STCOL
    case 0x4A: return 2 * (num ? num : 256);                        // MPG
    case 0x50: case 0x51: return 4 * (imm ? imm : 65536);           // DIRECT, DIRECTHL
    default: return 0;
    }
}

bool Unpack(u32 code) { return ((code >> 24) & 0x60) == 0x60; }

void Parse(const std::vector<u32>& w, std::vector<Code>& codes) {
    codes.clear();
    size_t i = 0;
    u32 cl = 1, wl = 1;     // STCYCL's (the VIF's reset values are 0; 1/1 reads as written)
    while (i < w.size()) {
        const u32 code = w[i];
        const u32 cmd = (code >> 24) & 0x7F;
        if (cmd == 0x01) {
            cl = code & 0xFF;
            wl = (code >> 8) & 0xFF;
        }
        const u32 words = DataWords(code, cl, wl);
        if (i + 1 + words > w.size()) break;
        codes.push_back({u32(i), code, words, Unpack(code) && (cmd & 0x0F) == 0x0C});
        i += 1 + words;
    }
}

void Split(const std::vector<Code>& codes, int address, std::vector<Segment>& segments) {
    segments.clear();
    u32 first = 0;
    u64 key = 1469598103934665603ull;
    for (u32 j = 0; j < codes.size(); ++j) {
        const u32 code = codes[j].code;
        // (an UNPACK's address with FLG set is the double buffer's: a batch of
        // vertices within a thing, not a thing's start)
        if (j > first && address >= 0 && Unpack(code) && !(code & 0x8000) && int(code & 0x3FF) == address) {
            bool named;
            const u64 work = WorkKey(codes, first, j, &named);
            segments.push_back({key, first, j, work, named});
            first = j;
            key = 1469598103934665603ull;
        }
        // (a NOP's low bits: a port's data for the MARK after it, another each step - VifStream::on_mark)
        key = (key ^ (((code >> 24) & 0x7F) == 0 ? code & 0xFF000000u : code)) * 1099511628211ull;
    }
    if (first < codes.size()) {
        bool named;
        const u64 work = WorkKey(codes, first, u32(codes.size()), &named);
        segments.push_back({key, first, u32(codes.size()), work, named});
    }
}

bool Plausible(float v) { return v == 0.0f || (std::fabs(v) > 1e-6f && std::fabs(v) < 1e9f); }

float Float(u32 w) {
    float v;
    std::memcpy(&v, &w, 4);
    return v;
}

// ------------------------------------------------------------ in the world
//
// 4x4 matrices column-major (m[4 * column + row]), as the VU's: v' = c0 x +
// c1 y + c2 z + c3 w, each column a row (quadword) of the UNPACK.

void MatMul(const float* x, const float* y, float* out) {
    float r[16];
    for (int c = 0; c < 4; ++c)
        for (int i = 0; i < 4; ++i) {
            double v = 0.0;
            for (int k = 0; k < 4; ++k) v += double(x[4 * k + i]) * double(y[4 * c + k]);
            r[4 * c + i] = float(v);
        }
    std::memcpy(out, r, sizeof r);
}

void MatVec(const float* m, const float* v, float* out) {
    double r[4];
    for (int i = 0; i < 4; ++i)
        r[i] = double(m[i]) * v[0] + double(m[4 + i]) * v[1] + double(m[8 + i]) * v[2] + double(m[12 + i]) * v[3];
    for (int i = 0; i < 4; ++i) out[i] = float(r[i]);
}

/* m's inverse (Gauss-Jordan in doubles): false when singular. */
bool MatInvert(const float* m, float* out) {
    double a[4][8];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            a[i][j] = m[4 * j + i];
            a[i][4 + j] = i == j ? 1.0 : 0.0;
        }
    for (int c = 0; c < 4; ++c) {
        int pivot = c;
        for (int i = c + 1; i < 4; ++i)
            if (std::fabs(a[i][c]) > std::fabs(a[pivot][c])) pivot = i;
        if (std::fabs(a[pivot][c]) < 1e-30) return false;
        if (pivot != c)
            for (int j = 0; j < 8; ++j) std::swap(a[c][j], a[pivot][j]);
        const double d = a[c][c];
        for (int j = 0; j < 8; ++j) a[c][j] /= d;
        for (int i = 0; i < 4; ++i) {
            if (i == c) continue;
            const double f = a[i][c];
            if (f != 0.0)
                for (int j = 0; j < 8; ++j) a[i][j] -= f * a[c][j];
        }
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) out[4 * j + i] = float(a[i][4 + j]);
    return true;
}

float Length4(const float* v) {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
}

/* The heading camera at a bearing: a turn about y by -bearing. */
void HeadingCamera(float bearing, float* out) {
    const float c = std::cos(-bearing), sn = std::sin(-bearing);
    const float m[16] = {c, 0, -sn, 0, 0, 1, 0, 0, sn, 0, c, 0, 0, 0, 0, 1};
    std::memcpy(out, m, sizeof m);
}

/* The camera's move `t` of the way (ListBlendPlan's screw): a 4x4. */
void ScrewAt(const ListBlendPlan& plan, float t, float* out) {
    const float* u = plan.axis;
    const float th = plan.angle * t, c = std::cos(th), sn = std::sin(th), k = 1.0f - c;
    float r[9];     // row-major Rodrigues
    r[0] = c + u[0] * u[0] * k;        r[1] = u[0] * u[1] * k - u[2] * sn; r[2] = u[0] * u[2] * k + u[1] * sn;
    r[3] = u[1] * u[0] * k + u[2] * sn; r[4] = c + u[1] * u[1] * k;        r[5] = u[1] * u[2] * k - u[0] * sn;
    r[6] = u[2] * u[0] * k - u[1] * sn; r[7] = u[2] * u[1] * k + u[0] * sn; r[8] = c + u[2] * u[2] * k;
    const float* q = plan.point;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) out[4 * j + i] = r[3 * i + j];
        out[12 + i] = q[i] - (r[3 * i] * q[0] + r[3 * i + 1] * q[1] + r[3 * i + 2] * q[2]) +
                      t * (plan.slide * u[i] + plan.move[i]);
        out[4 * i + 3] = 0.0f;
    }
    out[15] = 1.0f;
    if (plan.straight) {
        // The eye in a line: the move takes the eye at t to the older eye
        // (V_t = V_a D(t), V_a's eye V_a^-1's 0) - D(t) x = R(t) x + e_a - R(t) e_t.
        float e[3];
        for (int i = 0; i < 3; ++i) e[i] = plan.eye_a[i] + t * (plan.eye_b[i] - plan.eye_a[i]);
        for (int i = 0; i < 3; ++i)
            out[12 + i] = plan.eye_a[i] - (r[3 * i] * e[0] + r[3 * i + 1] * e[1] + r[3 * i + 2] * e[2]);
    }
}

/* The cameras of the camera's segment (ListBlendOptions::world_cameras) in
   the two steps, and its move between them as a screw: false (none) unless
   the move is rigid (C_a^-1 C_b: the projection cancels - a turn and a
   move; a zoom, a field of view changing, is not), the same for every
   camera, and the screw found makes it again. */
bool WorldCameras(const std::vector<u32>& a, const std::vector<Code>& ca, u32 sa, const std::vector<u32>& b,
                  const std::vector<Code>& cb, const Segment& s, const ListBlendOptions& o, ListBlendPlan& plan) {
    plan.cameras.clear();
    const bool known = !o.cameras_known.empty() && o.cameras_known.size() >= o.world_cameras.size();
    plan.known_only = known ? u32(o.cameras_known.size() - o.world_cameras.size()) : 0;
    for (size_t c = 0; known && c < o.cameras_known.size(); ++c) {
        ListBlendPlan::Camera cam;
        std::memcpy(cam.a, o.cameras_known[c].a, sizeof cam.a);
        std::memcpy(cam.b, o.cameras_known[c].b, sizeof cam.b);
        if (!MatInvert(cam.a, cam.inverse_a) || !MatInvert(cam.b, cam.inverse_b)) return false;
        plan.cameras.push_back(cam);
    }
    for (u32 j = s.first; j < s.end && !known; ++j) {
        const Code& y = cb[j];
        const Code& x = ca[sa + (j - s.first)];
        if (!y.floats || !y.words || (y.code & 0x8000)) continue;
        if (x.words != y.words) return false;
        for (u32 first : o.world_cameras) {
            if ((first + 4) * 4 > y.words) return false;
            ListBlendPlan::Camera cam;
            for (u32 k = 0; k < 16; ++k) {
                cam.a[k] = Float(a[x.at + 1 + first * 4 + k]);
                cam.b[k] = Float(b[y.at + 1 + first * 4 + k]);
                if (!Plausible(cam.a[k]) || !Plausible(cam.b[k])) return false;
            }
            if (!MatInvert(cam.a, cam.inverse_a) || !MatInvert(cam.b, cam.inverse_b)) return false;
            plan.cameras.push_back(cam);
        }
        break;
    }
    if (plan.cameras.empty()) return false;
    float d[16];
    const bool by_view = o.world_view >= 0 && size_t(o.world_view) < plan.cameras.size();
    if (by_view) {
        // The view from the clip camera's lanes: x and y scaled (normalised
        // by their axes' length), depth as it is; then each camera's
        // projection, the camera times the view's inverse.
        float va[16], vb[16];
        const auto view_of = [](const float* k, float* v) {
            const int lanes[3] = {0, 1, 3};
            for (int i = 0; i < 3; ++i) {
                const int l = lanes[i];
                const float n = std::sqrt(k[l] * k[l] + k[4 + l] * k[4 + l] + k[8 + l] * k[8 + l]);
                for (int c = 0; c < 4; ++c) v[4 * c + i] = n > 0.0f ? k[4 * c + l] / n : 0.0f;
            }
            for (int c = 0; c < 4; ++c) v[4 * c + 3] = c == 3 ? 1.0f : 0.0f;
        };
        view_of(plan.cameras[size_t(o.world_view)].a, va);
        view_of(plan.cameras[size_t(o.world_view)].b, vb);
        float ia[16], ib[16];
        if (!MatInvert(va, ia) || !MatInvert(vb, ib)) return false;
        MatMul(ia, vb, d);
        std::memcpy(plan.view_a, va, sizeof va);
        for (ListBlendPlan::Camera& c : plan.cameras) {
            MatMul(c.a, ia, c.projection_a);
            MatMul(c.b, ib, c.projection_b);
        }
        // (the eye: -R^T t, R the view's turn, t its move - column-major, R(i, j) = v[4 j + i])
        const auto eye_of = [](const float* v, float* e) {
            for (int j = 0; j < 3; ++j) e[j] = -(v[4 * j + 0] * v[12] + v[4 * j + 1] * v[13] + v[4 * j + 2] * v[14]);
        };
        eye_of(va, plan.eye_a);
        eye_of(vb, plan.eye_b);
        plan.placed = true;
        plan.heading = false;
        if (o.world_heading) {
            // (the view's forward in the world: its third row)
            plan.heading_a = std::atan2(va[2], va[10]);
            plan.heading_b = std::atan2(vb[2], vb[10]);
            ListBlendPlan::Camera h;
            HeadingCamera(plan.heading_a, h.a);
            HeadingCamera(plan.heading_b, h.b);
            if (!MatInvert(h.a, h.inverse_a) || !MatInvert(h.b, h.inverse_b)) return false;
            std::memcpy(h.projection_a, h.a, sizeof h.a);
            std::memcpy(h.projection_b, h.b, sizeof h.b);
            plan.cameras.push_back(h);
            plan.heading = true;
        }
    } else {
        MatMul(plan.cameras[0].inverse_a, plan.cameras[0].b, d);
        const float identity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        std::memcpy(plan.view_a, identity, sizeof identity);
        plan.placed = false;
        for (ListBlendPlan::Camera& c : plan.cameras) {
            std::memcpy(c.projection_a, c.a, sizeof c.a);
            std::memcpy(c.projection_b, c.a, sizeof c.a);
        }
    }
    // Rigid: its turn orthonormal, its last row 0 0 0 1.
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            float dot = 0.0f;
            for (int k = 0; k < 3; ++k) dot += d[4 * i + k] * d[4 * j + k];
            if (std::fabs(dot - (i == j ? 1.0f : 0.0f)) > 2e-3f) return false;
        }
    const float reach = std::max(1.0f, std::sqrt(d[12] * d[12] + d[13] * d[13] + d[14] * d[14]));
    if (std::fabs(d[3]) > 1e-4f || std::fabs(d[7]) > 1e-4f || std::fabs(d[11]) > 1e-4f ||
        std::fabs(d[15] - 1.0f) > 1e-4f)
        return false;
    // Every camera the same move (the clip's and the screen's: one view) - by
    // the view, each its own projection.
    for (size_t c = 1; c < plan.cameras.size() && !by_view; ++c) {
        float e[16];
        MatMul(plan.cameras[c].inverse_a, plan.cameras[c].b, e);
        for (int k = 0; k < 16; ++k)
            if (std::fabs(e[k] - d[k]) > (k >= 12 ? 1e-3f * reach : 2e-3f)) return false;
    }
    // The screw: the turn's axis and angle, the point it turns about, the slide along it.
    // (The angle by its sine and cosine: by the cosine alone a small one is lost in the rounding - a turn of nothing read
    // as 0.001, and RE4's camera walking bounced a pixel past the newer step before it.)
    const float trace = d[0] + d[5] + d[10];
    const float turn[3] = {d[6] - d[9], d[8] - d[2], d[1] - d[4]};      // (the axis, by 2 sin)
    const float angle = std::atan2(std::sqrt(turn[0] * turn[0] + turn[1] * turn[1] + turn[2] * turn[2]), trace - 1.0f);
    const float tau[3] = {d[12], d[13], d[14]};
    plan.angle = angle;
    plan.slide = 0.0f;
    for (int i = 0; i < 3; ++i) plan.point[i] = plan.move[i] = 0.0f;
    if (angle < 1e-5f) {
        plan.angle = 0.0f;
        plan.axis[0] = 0.0f, plan.axis[1] = 0.0f, plan.axis[2] = 1.0f;
        for (int i = 0; i < 3; ++i) plan.move[i] = tau[i];
    } else {
        if (angle > o.world_most || angle > 3.0f) return false;
        // (R(i, j) = d[4 * j + i])
        float u[3] = {turn[0], turn[1], turn[2]};
        const float n = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        if (n < 1e-9f) return false;
        for (float& v : u) v /= n;
        const float along = u[0] * tau[0] + u[1] * tau[1] + u[2] * tau[2];
        const float flat[3] = {tau[0] - along * u[0], tau[1] - along * u[1], tau[2] - along * u[2]};
        const float cot = 1.0f / std::tan(angle * 0.5f);
        const float cross[3] = {u[1] * flat[2] - u[2] * flat[1], u[2] * flat[0] - u[0] * flat[2],
                                u[0] * flat[1] - u[1] * flat[0]};
        for (int i = 0; i < 3; ++i) {
            plan.axis[i] = u[i];
            plan.point[i] = 0.5f * (flat[i] + cot * cross[i]);
        }
        plan.slide = along;
    }
    // The screw's eye half way against the eye in a line: strayed by more than
    // a quarter of the eye's way (a move in, as aiming, about a far axis) - in
    // a line (an orbit's arc strays 8% of its chord at 35 degrees: kept).
    plan.straight = false;
    if (plan.placed && plan.angle > 0.0f) {
        float half[16], inverse[16];
        ScrewAt(plan, 0.5f, half);
        if (MatInvert(half, inverse)) {
            float ea[4] = {plan.eye_a[0], plan.eye_a[1], plan.eye_a[2], 1.0f}, es[4];
            MatVec(inverse, ea, es);
            float stray = 0.0f, way = 0.0f;
            for (int i = 0; i < 3; ++i) {
                const float line = 0.5f * (plan.eye_a[i] + plan.eye_b[i]);
                stray += (es[i] - line) * (es[i] - line);
                way += (plan.eye_b[i] - plan.eye_a[i]) * (plan.eye_b[i] - plan.eye_a[i]);
            }
            plan.straight = std::sqrt(stray) > 0.25f * std::sqrt(way) + 1e-3f;
        }
    }
    // ...made again at t = 1, or none.
    float back[16];
    ScrewAt(plan, 1.0f, back);
    for (int k = 0; k < 16; ++k)
        if (std::fabs(back[k] - d[k]) > (k >= 12 ? 1e-3f * reach : 2e-3f)) {
            plan.cameras.clear();
            return false;
        }
    // ...and every camera made again at t = 1 (its projection b, the view a moved all the way).
    for (size_t ci = 0; ci < plan.cameras.size() - (plan.heading ? 1 : 0); ++ci) {
        const ListBlendPlan::Camera& c = plan.cameras[ci];
        float vt[16], cam[16];
        MatMul(plan.view_a, back, vt);
        MatMul(c.projection_b, vt, cam);
        float most = 0.0f;
        for (int k = 0; k < 16; ++k) most = std::max(most, std::fabs(c.b[k]));
        for (int k = 0; k < 16; ++k)
            if (std::fabs(cam[k] - c.b[k]) > 1e-3f * most) {
                plan.cameras.clear();
                return false;
            }
    }
    return true;
}

// The plan whose cameras this list's things are judged by (PlanListBlend sets it: none, not in the world).
thread_local const ListBlendPlan* t_world = nullptr;


// This step's matched things' rows in the world, by their first UNPACK's
// words: how many were seen, and how many of each row a camera carried (by
// camera) - for a thing new this step, its rows by its kind's (WorldNew).
struct WorldKind {
    u32 seen = 0;
    std::vector<u32> carried;       // [row * 4 + camera]
};
thread_local std::unordered_map<u32, WorldKind> t_world_kinds;

/* The rows of a thing's first UNPACK of floats that are a camera times a
   world column: each such row's world columns in the two steps added to
   `plan.world`, and `rows` set for it (the rest of the thing left out of
   them). A row whose world column changes by less than a tenth as much as
   the row itself: a thing standing (or moving) in the world, the camera
   turning. A row as the camera's own (identical camera rows, the camera's
   segment): skipped here, planned apart. */
void WorldRows(const std::vector<u32>& a, const Code& x, const std::vector<u32>& b, const Code& y,
               ListBlendPlan& plan, std::vector<u8>& rows, u32 segment, const ListBlendOptions& o) {
    const ListBlendPlan& from = *t_world;
    const u32 n = y.words / 4;
    rows.assign(n, 0);
    const size_t start = plan.world.size();
    u32 others = 0, moving = 0, unfit_places = 0;     // rows that moved and are no camera's; rows that moved; places of them
    static thread_local std::vector<u32> carried_by;
    static thread_local std::vector<u8> unfit;
    carried_by.assign(n, ~0u);
    unfit.assign(n, 0);
    const auto lights = [&](u32 r) {
        for (const auto& q : o.step_rows)
            if (q.words == y.words && r >= q.first_row && r < q.end_row) return true;
        return false;
    };
    const size_t heading = from.heading ? from.cameras.size() - 1 : ~size_t(0);
    for (u32 r = 0; r < n; ++r) {
        float ma[4], mb[4];
        bool ok = true, same = true;
        for (u32 k = 0; k < 4; ++k) {
            const u32 wa = a[x.at + 1 + 4 * r + k], wb = b[y.at + 1 + 4 * r + k];
            ma[k] = Float(wa);
            mb[k] = Float(wb);
            ok &= Plausible(ma[k]) && Plausible(mb[k]);
            same &= wa == wb;
        }
        if (!ok || same) continue;
        float dm[4] = {mb[0] - ma[0], mb[1] - ma[1], mb[2] - ma[2], mb[3] - ma[3]};
        const float size = std::max(Length4(ma), Length4(mb));
        if (size <= 0.0f) continue;
        const float moved = Length4(dm) / size;
        if (lights(r)) continue;            // (its lights: in a line, whatever they do)
        // A row that hardly moved (a camera creeping on as the player walks,
        // a float's last bits) tells no camera from another: its world column
        // "hardly changes" through any of them, and a clip row or one of no
        // camera's at all was taken for the screen's - shown through an inverse
        // not its own, a thing across the street (File #2, walking, 2026-11-19).
        // In a line it is right as it is.
        if (moved < 1e-3f) continue;
        if (moved > 0.02f) ++moving;
        float best = 1e30f;
        int camera = -1;
        float best_a[4], best_b[4];
        for (size_t c = 0; c < from.cameras.size(); ++c) {
            if (c != heading && c + from.known_only + (from.heading ? 1 : 0) >= from.cameras.size()) continue;
            float wa[4], wb[4];
            MatVec(from.cameras[c].inverse_a, ma, wa);
            MatVec(from.cameras[c].inverse_b, mb, wb);
            const float dw[4] = {wb[0] - wa[0], wb[1] - wa[1], wb[2] - wa[2], wb[3] - wa[3]};
            const float wsize = std::max(Length4(wa), Length4(wb));
            if (wsize <= 0.0f) continue;
            float relative = Length4(dw) / wsize;
            // A place (its w not 0) by a camera with a place of its own: its
            // move against its distance from the eye, not from the world's
            // middle - a small value through the clip camera's inverse lands
            // near the eye, far from the middle (1,500 away), and a texture's
            // cell (0.75 to 0, 1/8s) changing "hardly moved": the picture
            // white for one picture (File #2's street).
            if (from.placed && c != heading && std::fabs(wa[3]) > 1e-3f && std::fabs(wb[3]) > 1e-3f) {
                if (std::fabs(wa[3] - wb[3]) > 0.01f * std::max(std::fabs(wa[3]), std::fabs(wb[3]))) continue;
                float pa[3], pb[3], da = 0.0f, db = 0.0f, d = 0.0f;
                for (int k = 0; k < 3; ++k) {
                    pa[k] = wa[k] / wa[3];
                    pb[k] = wb[k] / wb[3];
                    da += (pa[k] - from.eye_a[k]) * (pa[k] - from.eye_a[k]);
                    db += (pb[k] - from.eye_b[k]) * (pb[k] - from.eye_b[k]);
                    d += (pb[k] - pa[k]) * (pb[k] - pa[k]);
                }
                relative = std::sqrt(d) / std::max(std::sqrt(std::max(da, db)), 1e-3f);
            }
            // (within a tenth of the row's move; the heading's, half: its animation too)
            const float changed = relative / ((c == heading ? 0.5f : 0.1f) * std::max(moved, 1e-12f));
            if (changed < 1.0f && changed < best) {
                best = changed;
                camera = int(c);
                std::memcpy(best_a, wa, sizeof wa);
                std::memcpy(best_b, wb, sizeof wb);
            }
        }
        if (camera < 0) {
            if (moved > 0.02f) {
                ++others;
                unfit[r] = 1;
                // (a place - w 1 - fitting no camera: no neighbour's camera
                // makes it one; File #1's bones' places, in a frame of their
                // own, given the heading's put a character's vertices across
                // the room)
                if (ma[3] == 1.0f || mb[3] == 1.0f) ++unfit_places;
            }
            continue;
        }
        ListBlendPlan::WorldRow w;
        w.at = y.at + 1 + 4 * r;
        w.camera = u32(camera);
        w.segment = segment;
        std::memcpy(w.a, best_a, sizeof w.a);
        std::memcpy(w.b, best_b, sizeof w.b);
        plan.world.push_back(w);
        rows[r] = 1;
        carried_by[r] = u32(camera);
    }
    // In the world whole, or not at all: a thing some of whose moving rows
    // are no camera's (a character's bones, in a frame of their own that
    // turns with the camera) had its matrices turned in the world while the
    // rest went in a straight line - a gun laid across the street for two
    // pictures. As before, then (the room's things are wholly a camera's).
    // In the world when most of its moving rows are (world_share; all of
    // them without the heading camera): the others by their nearest row's
    // camera when that is the heading's - a bone animated past the loose
    // test is a bone still. One by a screen's or a clip's row fitting
    // neither is no bone (a direction of the thing's own, given the
    // screen's camera, swung across the picture aiming): the thing stays out.
    u32 fills = 0;
    for (u32 r = 0; r < n && from.heading; ++r) {
        if (!unfit[r]) continue;
        u32 near = ~0u;
        for (u32 q = 1; q < n && near == ~0u; ++q) {
            if (r >= q && carried_by[r - q] != ~0u) near = carried_by[r - q];
            else if (r + q < n && carried_by[r + q] != ~0u) near = carried_by[r + q];
        }
        if (near == heading) ++fills;
    }
    const bool whole = from.heading ? unfit_places == 0 && fills == others &&
                                          float(moving - others) >= o.world_share * float(moving)
                                    : others == 0;
    if (!whole || plan.world.size() == start) {
        plan.world.resize(start);
        rows.assign(n, 0);
        return;
    }
    for (u32 r = 0; r < n && others; ++r) {
        if (!unfit[r]) continue;
        u32 near = ~0u;
        for (u32 q = 1; q < n && near == ~0u; ++q) {
            if (r >= q && carried_by[r - q] != ~0u) near = carried_by[r - q];
            else if (r + q < n && carried_by[r + q] != ~0u) near = carried_by[r + q];
        }
        if (near == ~0u || near != heading) continue;
        float ma[4], mb[4];
        for (u32 k = 0; k < 4; ++k) {
            ma[k] = Float(a[x.at + 1 + 4 * r + k]);
            mb[k] = Float(b[y.at + 1 + 4 * r + k]);
        }
        ListBlendPlan::WorldRow w;
        w.at = y.at + 1 + 4 * r;
        w.camera = near;
        w.segment = segment;
        MatVec(from.cameras[near].inverse_a, ma, w.a);
        MatVec(from.cameras[near].inverse_b, mb, w.b);
        plan.world.push_back(w);
        rows[r] = 1;
    }
    WorldKind& kind = t_world_kinds[y.words];
    ++kind.seen;
    kind.carried.resize(size_t(n) * 4, 0);
    for (u32 r = 0; r < n; ++r)
        if (carried_by[r] < 4) ++kind.carried[size_t(r) * 4 + carried_by[r]];
}

/* A named thing's matrices (ListBlendOptions::placed_rows) held in the world:
   their world columns in the two steps, from the older step's `x` and the
   newer's `y` - or from the newer's alone (no `x`: a thing the older step had
   not; or one put elsewhere, `there` set then). `rows`: set for each.
   False, nothing added: its rows not known, or no matrix there (its
   axes' w not 0, its place's not 1, through the camera's inverse). */
bool WorldPlaced(const std::vector<u32>& a, const Code* x, const std::vector<u32>& b, const Code& y,
                 ListBlendPlan& plan, std::vector<u8>& rows, u32 segment, const ListBlendOptions& o, bool* there) {
    const size_t start = plan.world.size();
    rows.assign(y.words / 4, 0);
    bool held = false;
    const size_t cameras = t_world->cameras.size() - (t_world->heading ? 1 : 0);
    for (const ListBlendOptions::PlacedRows& p : o.placed_rows) {
        if (p.words != y.words || p.camera >= cameras || (p.first_row + p.rows) * 4 > y.words) continue;
        const ListBlendPlan::Camera& camera = t_world->cameras[p.camera];
        ListBlendPlan::WorldRow w[4];
        bool ok = true, any = false;
        const u32 count = std::min(p.rows, 4u);
        for (u32 r = 0; r < count && ok; ++r) {
            float ma[4], mb[4];
            for (u32 k = 0; k < 4; ++k) {
                mb[k] = Float(b[y.at + 1 + 4 * (p.first_row + r) + k]);
                ma[k] = x ? Float(a[x->at + 1 + 4 * (p.first_row + r) + k]) : 0.0f;
                // (not Plausible's: a lane of an axis passing through 0 as the camera turns is as small as it comes)
                ok &= std::fabs(ma[k]) < 1e9f && std::fabs(mb[k]) < 1e9f;
                any |= mb[k] != 0.0f;
            }
            w[r].at = y.at + 1 + 4 * (p.first_row + r);
            w[r].camera = p.camera;
            w[r].segment = segment;
            MatVec(camera.inverse_b, mb, w[r].b);
            if (x) MatVec(camera.inverse_a, ma, w[r].a);
            else std::memcpy(w[r].a, w[r].b, sizeof w[r].a);
            const float want = r == 3 ? 1.0f : 0.0f;
            for (const float* v : {w[r].a, w[r].b}) ok &= std::fabs(v[3] - want) < 2e-2f;
        }
        if (p.some && (!ok || !any)) continue;
        if (!ok) {
            plan.world.resize(start);
            rows.assign(y.words / 4, 0);
            return false;
        }
        if (x && count == 4) {
            float d = 0.0f;
            for (int k = 0; k < 3; ++k) d += (w[3].b[k] - w[3].a[k]) * (w[3].b[k] - w[3].a[k]);
            if (d > o.placed_most * o.placed_most) held = true;
        }
        for (u32 r = 0; r < count; ++r) {
            plan.world.push_back(w[r]);
            rows[p.first_row + r] = 1;
        }
    }
    if (held)
        for (size_t i = start; i < plan.world.size(); ++i) std::memcpy(plan.world[i].a, plan.world[i].b, sizeof plan.world[i].a);
    if (there) *there = held;
    if (plan.world.size() == start) return false;
    if (x) {
        // (a thing of its kind seen, for one with no name new this step: WorldNew)
        WorldKind& kind = t_world_kinds[y.words];
        ++kind.seen;
        kind.carried.resize(size_t(y.words / 4) * 4, 0);
        for (size_t i = start; i < plan.world.size(); ++i)
            if (plan.world[i].camera < 4) ++kind.carried[size_t((plan.world[i].at - y.at - 1) / 4) * 4 + plan.world[i].camera];
    }
    return true;
}

/* A thing new this step (no match in the older list: come into the
   picture as the camera turned): the rows its kind's matched things had in
   the world (most of them, three or more seen) held where they are in the
   world and shown through the camera moved t of the way - drawn as the newer
   step has them, it stood at its newer place on the screen while the
   picture between turned (a lamp post across the street for two pictures). */
void WorldNew(const std::vector<u32>& b, const Code& y, ListBlendPlan& plan, u32 segment) {
    const auto k = t_world_kinds.find(y.words);
    if (k == t_world_kinds.end() || k->second.seen < 3) return;
    const WorldKind& kind = k->second;
    for (u32 r = 0; r < y.words / 4 && size_t(r) * 4 + 3 < kind.carried.size(); ++r)
        for (u32 c = 0; c < 4 && c < t_world->cameras.size(); ++c) {
            if (kind.carried[size_t(r) * 4 + c] * 10 < kind.seen * 9) continue;
            float m[4];
            bool ok = true;
            for (u32 q = 0; q < 4; ++q) {
                m[q] = Float(b[y.at + 1 + 4 * r + q]);
                ok &= Plausible(m[q]);
            }
            if (!ok) break;
            ListBlendPlan::WorldRow w;
            w.at = y.at + 1 + 4 * r;
            w.camera = c;
            w.segment = segment;
            MatVec(t_world->cameras[c].inverse_b, m, w.a);
            std::memcpy(w.b, w.a, sizeof w.a);
            plan.world.push_back(w);
            break;
        }
}

/* How far apart two segments' first UNPACKs are (each thing's matrices):
   0 the same, ~1 a value a word unlike; `words` the words that differ. */
float Distance(const std::vector<u32>& a, const Code& ca, const std::vector<u32>& b, const Code& cb, u32* words) {
    *words = 0;
    if (!ca.floats || ca.words != cb.words) return 0.0f;
    float d = 0.0f;
    for (u32 k = 1; k <= ca.words; ++k) {
        const u32 wa = a[ca.at + k], wb = b[cb.at + k];
        if (wa == wb) continue;
        ++*words;
        const float x = Float(wa), y = Float(wb);
        if (!Plausible(x) || !Plausible(y)) { d += 1.0f; continue; }
        d += std::fabs(y - x) / (std::fabs(x) + std::fabs(y) + 1.0f);
    }
    return d;
}

/* A matched pair's words to blend, added to `plan` - false (none added) if
   one jumps. The newer list's words [skip_lo, skip_hi) are left out (the
   camera's view, planned apart: PlanCamera). */
// The plan before's changes (ListBlendPlan::changed), by the older list's
// word (the plan before's newer list): this step's PlanListBlend's.
thread_local const std::vector<std::pair<u32, float>>* t_before = nullptr;
// The camera's segment moved this step and did not cut (PlanListBlend sets it
// once the camera's planned): every thing's place moves with it.
thread_local bool t_camera_moved = false;

bool ChangedBefore(u32 at, float* change) {
    if (!t_before || t_before->empty()) return false;
    const auto p = std::lower_bound(t_before->begin(), t_before->end(), std::make_pair(at, -1e30f));
    if (p == t_before->end() || p->first != at) return false;
    *change = p->second;
    return true;
}

bool PlanPair(const std::vector<u32>& a, const std::vector<Code>& ca, u32 sa, const std::vector<u32>& b,
              const std::vector<Code>& cb, const Segment& s, const ListBlendOptions& o, ListBlendPlan& plan,
              const std::vector<u32>* moving, u32 skip_lo = 0, u32 skip_hi = 0, float* worst = nullptr,
              u32 segment = 0, const std::vector<u32>* pairing = nullptr) {
    // The older list's code for the newer's j: the same place in the
    // segment, or `pairing`'s (~0u: none).
    const auto older = [&](u32 j) { return pairing ? (*pairing)[j - s.first] : sa + (j - s.first); };
    const size_t mark = plan.at.size(), changed_mark = plan.changed.size(), world_mark = plan.world.size();
    float most = 0.0f;              // the largest move, as a share of its jump
    const auto skipped = [&](u32 at) { return at >= skip_lo && at < skip_hi; };
    // (blended in the world: the rows of its first UNPACK of floats a camera carries - WorldRows)
    static thread_local std::vector<u8> world_rows;
    bool header = true;
    bool placed = false;            // a named thing's, its matrices known: what jumps beside them steps by its row alone
    for (u32 j = s.first; j < s.end; ++j) {
        if (older(j) == ~0u) continue;
        const Code& y = cb[j];
        const Code& x = ca[older(j)];
        const bool first_floats = header && y.floats && y.words && !(y.code & 0x8000);
        if (first_floats) header = false;
        world_rows.clear();
        if (first_floats && t_world && x.words == y.words && skip_hi == 0) {
            bool elsewhere = false;
            placed = s.named && WorldPlaced(a, &x, b, y, plan, world_rows, segment, o, &elsewhere);
            if (placed && elsewhere) return true;       // (put elsewhere, not moved: the newer step's, held in the world)
            if (!placed && std::memcmp(&a[x.at + 1], &b[y.at + 1], y.words * 4) != 0)
                WorldRows(a, x, b, y, plan, world_rows, segment, o);
        }
        const auto in_world = [&](u32 k) { return !world_rows.empty() && world_rows[k / 4]; };
        // (Not an UNPACK to the double buffer, FLG: a batch's own data -
        // model-space vertices, the same each step, and where not, values
        // the program reads as other than coordinates: Outbreak's decal
        // under a character took its CLUT from one, blended a black, then a
        // white square on the floor. ListBlendOptions::blend_flg: blended.)
        if (!y.floats || !y.words || ((y.code & 0x8000) && !o.blend_flg)) continue;
        if (std::memcmp(&a[x.at + 1], &b[y.at + 1], y.words * 4) == 0) continue;
        float scale[4] = {0, 0, 0, 0};
        for (u32 k = 0; k < y.words; ++k) {
            if (skipped(y.at + 1 + k)) continue;
            const float fa = Float(a[x.at + 1 + k]), fb = Float(b[y.at + 1 + k]);
            if (Plausible(fa)) scale[k & 3] = std::max(scale[k & 3], std::fabs(fa));
            if (Plausible(fb)) scale[k & 3] = std::max(scale[k & 3], std::fabs(fb));
        }
        u32 row_skipped = 0;        // a row stepped alone: its words up to here left the newer step's
        const auto steps_alone = [&](u32 row) {
            for (const auto& r : o.step_rows)
                if (r.words == y.words && row >= r.first_row && row < r.end_row) return true;
            return false;
        };
        for (u32 k = 0; k < y.words; ++k) {
            const u32 wa = a[x.at + 1 + k], wb = b[y.at + 1 + k];
            if (k < row_skipped || wa == wb || skipped(y.at + 1 + k) || in_world(k)) continue;
            const float fa = Float(wa), fb = Float(wb);
            if (!Plausible(fa) || !Plausible(fb)) continue;
            float before = 0.0f;
            const bool had_before = ChangedBefore(x.at + 1 + k, &before);
            const float change = fb - fa;
            if (o.buffer_before) {
                // (as the newer's buffer had it last: that buffer's own)
                const std::vector<u32>& r = *o.buffer_before;
                const size_t at = y.at + 1 + k;
                if (at < r.size() && r[y.at] == b[y.at] && r[at] == wb) {
                    if (!plan.carry) plan.changed.push_back({y.at + 1 + k, change});
                    else if (had_before) plan.changed.push_back({y.at + 1 + k, before});
                    continue;
                }
            }
            bool past_cut = !(std::fabs(change) < o.cut);
            // The camera moving on (not cut): a thing's move past the cut but
            // within the jump's reach is the camera's motion - a turn begun,
            // sped up or slowing (more than 3 times the step before's, past
            // cut_steady's), the far things' places moving most: judged "not
            // motion", a score of things stood as the game steps them for
            // that step while those near the middle blended - the room
            // shaking against itself as the player turned (2026-11-14).
            // PS2HOST_BLEND_CUT_ALWAYS=1: the cut whatever the camera did (before).
            static const bool cut_always = std::getenv("PS2HOST_BLEND_CUT_ALWAYS") != nullptr;
            // (within a tenth of the lane's largest: a turn moves the far things 2%; two
            // alike things swapped in the list - the zoo gate's lantern glows - 14%, a
            // jump still, paired again below: blended as moved, they met in the middle)
            if (past_cut && t_camera_moved && !cut_always && std::fabs(change) <= 0.1f * scale[k & 3]) past_cut = false;
            if (past_cut && o.cut_steady && had_before && (before > 0) == (change > 0) &&
                std::fabs(before) * 3.0f >= std::fabs(change) && std::fabs(before) <= 3.0f * std::fabs(change))
                past_cut = false;           // (moving on steadily: blended)
            if (past_cut && !o.cut_steady) continue;
            if (!plan.carry) plan.changed.push_back({y.at + 1 + k, change});
            else if (had_before) plan.changed.push_back({y.at + 1 + k, before});
            // A texture's cell (a multiple of 1/64 within 0-1 at both ends:
            // an animated sprite's cell in its atlas, File #2's smoke, 0.25
            // and 0.125 steps) is the newer step's: blended, half of two
            // cells, and at the atlas's wrap an unrelated one. The rest of
            // the thing blends on (the puff rising smoothly).
            if (fa >= 0.0f && fa <= 1.0f && fb >= 0.0f && fb <= 1.0f && std::floor(fa * 64.0f) == fa * 64.0f &&
                std::floor(fb * 64.0f) == fb * 64.0f)
                continue;
            // A value moving on as it moved the step before is motion, not a jump.
            const bool steady = had_before && (before > 0) == (fb - fa > 0) &&
                                std::fabs((fb - fa) - before) <= o.steady * std::fabs(fb - fa);
            // (one word so is enough: a flickering light's billboard, its w
            // jumping, blended is a beam across the room). A value within 0-1
            // at both ends, moving the step before, that moves by more than
            // half is an offset wrapping round - a texture scrolled 1/24 a
            // step, from 23/24 to 0 (Below Freezing Point's lights): blended,
            // half a turn away for a picture, a flash. Its lane's largest (a
            // translation's 1e6 in the same UNPACK) would never call it a
            // jump. Still the step before, it is a switch (a light on, 0 to
            // 1, in every lit thing's values): blended with the rest - stepped
            // in some things and blended in others, the layers of one wall
            // apart for a picture.
            // (A wrap turns a small steady motion back - +1/24, then -23/24 - not
            // any value of 0-1 that moved and moves by more than half: a bone's
            // rotation, a light's direction, a prop's row moving fast stepped
            // whole characters.)
            (void)moving;
            const bool wraps = fa >= 0.0f && fa <= 1.0f && fb >= 0.0f && fb <= 1.0f && std::fabs(fb - fa) > 0.5f &&
                               had_before && (before > 0) != (fb - fa > 0) && std::fabs(before) < 0.5f;
            const bool jumps = wraps || past_cut || (!steady && std::fabs(fb - fa) > o.jump * scale[k & 3]);
            if (jumps && (placed || steps_alone(k / 4))) {
                // This row alone the newer step's (its words already planned taken back).
                const u32 row_at = y.at + 1 + (k / 4) * 4;
                while (plan.at.size() > mark && plan.at.back() >= row_at) {
                    plan.at.pop_back();
                    plan.from.pop_back();
                    plan.to.pop_back();
                    plan.segment.pop_back();
                }
                row_skipped = (k / 4 + 1) * 4;
                continue;
            }
            if (jumps) {
                static const bool jump_log = std::getenv("PS2HOST_BLEND_JUMPS") != nullptr;
                if (jump_log)
                    std::fprintf(stderr, "[jump] frame %llu segment %u words %u word %u: %g -> %g (scale %g, before %g%s)%s%s%s\n",
                                 (unsigned long long)FrameNumber(), segment, y.words, k, fa, fb,
                                 scale[k & 3], had_before ? before : 0.0f, had_before ? "" : " none", wraps ? " wraps" : "", past_cut ? " past the cut" : "", t_camera_moved ? " (the camera moving)" : "");
                plan.at.resize(mark);
                plan.from.resize(mark);
                plan.to.resize(mark);
                plan.segment.resize(mark);
                plan.world.resize(world_mark);
                // (its changes kept all the same: the next step's steady test)
                for (u32 q = j; q < s.end; ++q) {
                    if (older(q) == ~0u) continue;
                    const Code& yq = cb[q];
                    const Code& xq = ca[older(q)];
                    if (!yq.floats || !yq.words || ((yq.code & 0x8000) && !o.blend_flg)) continue;
                    for (u32 r = q == j ? k + 1 : 0; r < yq.words; ++r) {
                        const float ga = Float(a[xq.at + 1 + r]), gb = Float(b[yq.at + 1 + r]);
                        if (a[xq.at + 1 + r] == b[yq.at + 1 + r] || !Plausible(ga) || !Plausible(gb)) continue;
                        float was = 0.0f;
                        if (!plan.carry) plan.changed.push_back({yq.at + 1 + r, gb - ga});
                        else if (ChangedBefore(xq.at + 1 + r, &was)) plan.changed.push_back({yq.at + 1 + r, was});
                    }
                }
                (void)changed_mark;
                // The thing's jump is the newer step's (shown at the step, as
                // the game) - but between, it goes on as it moved the step
                // before: each word its newer value less what is left of the
                // last step's move (from - before to the newer). Left still at
                // the newer step's, a flickering lamp's glow (its place
                // swinging 7% each step) stood while the camera turned and
                // the room slid past it: the light juddering, worst turning
                // in the RE4 style (2026-11-13). Only where the step before's
                // moves are this thing's own: most of its words that did not
                // jump moving on as they moved then (else the history is
                // another thing's - a thing come or gone before it in the
                // list - and its moves, carried over, smeared the street
                // across the picture). A word with no move before as the
                // newer step has it.
                // Every word carried so, those that are no place (a texture's
                // cell, an offset, a count as a float) moved on too - for
                // single pictures the whole screen a texture's noise (120 fps
                // turning in the RE4 style, 2026-11-14; blend_glitches.py:
                // 1,969 pixels unlike both neighbours, 932 without).
                // PS2HOST_BLEND_JUMP_CARRY=rows: only the thing's place on the screen carried:
                // its first values' view rows (view_first to view_end - the
                // camera's own, File #2's rows 3-6: the world to the screen),
                // nothing else of it (safe, but in File #2's street under 16 levels of a
                // pixel different: OFF by default). =all: every
                // word (the noise above); =0: none.
                static const int carry = [] {
                    const char* e = std::getenv("PS2HOST_BLEND_JUMP_CARRY");
                    return !e ? 0 : std::strcmp(e, "all") == 0 ? 2 : std::strcmp(e, "rows") == 0 ? 1 : 0;
                }();
                if (carry && (carry == 2 || o.view_end > o.view_first)) {
                    const size_t carry_mark = plan.at.size();
                    u32 moving_on = 0, moved = 0;
                    bool first_values = true;
                    for (u32 q = s.first; q < s.end; ++q) {
                        if (older(q) == ~0u) continue;
                        const Code& yq = cb[q];
                        const Code& xq = ca[older(q)];
                        if (!yq.floats || !yq.words || ((yq.code & 0x8000) && !o.blend_flg) || xq.words != yq.words) continue;
                        if (carry == 1 && !first_values) break;
                        first_values = false;
                        const u32 r_from = carry == 1 ? std::min(4 * o.view_first, yq.words) : 0;
                        const u32 r_end = carry == 1 ? std::min(4 * o.view_end, yq.words) : yq.words;
                        float lane[4] = {0, 0, 0, 0};       // (each lane's largest, as `scale` above)
                        for (u32 r = 0; r < yq.words; ++r) {
                            const float ga = Float(a[xq.at + 1 + r]), gb = Float(b[yq.at + 1 + r]);
                            if (Plausible(ga)) lane[r & 3] = std::max(lane[r & 3], std::fabs(ga));
                            if (Plausible(gb)) lane[r & 3] = std::max(lane[r & 3], std::fabs(gb));
                        }
                        for (u32 r = r_from; r < r_end; ++r) {
                            if (skipped(yq.at + 1 + r)) continue;
                            const float ga = Float(a[xq.at + 1 + r]), gb = Float(b[yq.at + 1 + r]);
                            float was = 0.0f;
                            if (!Plausible(gb) || !Plausible(ga) || !ChangedBefore(xq.at + 1 + r, &was) || was == 0.0f) continue;
                            // (only a move: a step before that jumped too is no motion to go on with)
                            if (!(std::fabs(was) <= o.jump * lane[r & 3])) continue;
                            const float now = gb - ga;
                            if (std::fabs(now) <= o.jump * lane[r & 3] && now != 0.0f) {
                                ++moved;
                                if (std::fabs(now - was) <= 0.5f * std::max(std::fabs(now), std::fabs(was))) ++moving_on;
                            }
                            plan.at.push_back(yq.at + 1 + r);
                            plan.from.push_back(gb - was);
                            plan.to.push_back(gb);
                            plan.segment.push_back(segment);
                        }
                    }
                    if (moved < 4 || moving_on * 4 < moved * 3) {     // (its history not its own)
                        plan.at.resize(carry_mark);
                        plan.from.resize(carry_mark);
                        plan.to.resize(carry_mark);
                        plan.segment.resize(carry_mark);
                    }
                }
                return false;
            }
            if (scale[k & 3] > 0.0f && !steady) most = std::max(most, std::fabs(fb - fa) / (o.jump * scale[k & 3]));
            plan.at.push_back(y.at + 1 + k);
            plan.from.push_back(fa);
            plan.to.push_back(fb);
            plan.segment.push_back(segment);
        }
    }
    if (worst) *worst = most;
    return true;
}

/* PS2HOST_BLEND_XYZ_LOG=1 (a measurement's): GS vertices' places in packets that differ step to step, counted. */
bool XyzMeasured() {
    static const bool on = std::getenv("PS2HOST_BLEND_XYZ_LOG") != nullptr;
    return on;
}

/* A matched pair's colours to blend (ListBlendOptions::blend_colors): in each
   of its DIRECTs and DIRECTHLs, the same code in both, the GIF packets whose
   tags are the same in both - their RGBAQ writes that differ (PACKED's
   RGBAQ, its four words' low bytes; A+D's to RGBAQ, 0x01; REGLIST's, its
   first word). */
void PlanColors(const std::vector<u32>& a, const std::vector<Code>& ca, u32 sa, const std::vector<u32>& b,
                const std::vector<Code>& cb, const Segment& s, ListBlendPlan& plan) {
    for (u32 j = s.first; j < s.end; ++j) {
        const u32 older = sa + (j - s.first);
        if (older >= ca.size()) break;
        const Code& x = ca[older];
        const Code& y = cb[j];
        const u32 cmd = (y.code >> 24) & 0x7F;
        if ((cmd != 0x50 && cmd != 0x51) || x.code != y.code || x.words != y.words) continue;
        const auto color = [&](u32 ia, u32 ib, u32 bytes) {
            if (a[ia] != b[ib]) plan.colors.push_back({ib, a[ia], b[ib], bytes});
        };
        u32 ia = x.at + 1, ib = y.at + 1;
        const u32 end = y.at + 1 + y.words;
        while (ib + 4 <= end) {
            // (another packet: no more of this code's. Bits 16-45 are no part of a tag: scene_2d.h's number there,
            // another when the texture is - a mist's next picture - is the same packet)
            if (((a[ia] ^ b[ib]) & 0xFFFF) || ((a[ia + 1] ^ b[ib + 1]) & 0xFFFFC000u) || a[ia + 2] != b[ib + 2] ||
                a[ia + 3] != b[ib + 3])
                break;
            const u64 tag = b[ib] | u64(b[ib + 1]) << 32;
            const u64 regs = b[ib + 2] | u64(b[ib + 3]) << 32;
            ia += 4;
            ib += 4;
            const u32 nloop = u32(tag & 0x7FFF), flg = u32(tag >> 58) & 3;
            const u32 nreg = u32(tag >> 60) ? u32(tag >> 60) : 16;
            if (flg == 0) {
                for (u32 l = 0; l < nloop && ib + 4 <= end; ++l)
                    for (u32 r = 0; r < nreg && ib + 4 <= end; ++r, ia += 4, ib += 4) {
                        const u32 d = u32(regs >> (4 * r)) & 0xF;
                        if (XyzMeasured() && (d == 0x4 || d == 0x5 || d == 0xC || d == 0xD) && (a[ia] != b[ib] || a[ia + 1] != b[ib + 1])) {
                            // (a GS vertex's place in a packet, unlike the step before: not blended)
                            static unsigned long long n = 0;
                            if (++n % 200 == 1)
                                std::fprintf(stderr, "[xyz] %llu so far; code %u reg %X: (%u %u) -> (%u %u)\n", n, j, d,
                                             a[ia] & 0xFFFF, a[ia + 1] & 0xFFFF, b[ib] & 0xFFFF, b[ib + 1] & 0xFFFF);
                        }
                        if (d == 0x1) {
                            for (u32 k = 0; k < 4; ++k) color(ia + k, ib + k, 1);
                        } else if (d == 0xE && (b[ib + 2] & 0xFF) == 0x01 && (a[ia + 2] & 0xFF) == 0x01) {
                            color(ia, ib, 4);
                        }
                    }
            } else if (flg == 1) {
                const u32 n = nloop * nreg;
                for (u32 r = 0; r < n && ib + 2 <= end; ++r, ia += 2, ib += 2)
                    if (((regs >> (4 * (r % nreg))) & 0xF) == 0x1) color(ia, ib, 4);
                const u32 pad = (n & 1) ? 2 : 0;    // (to the next quadword)
                ia += pad;
                ib += pad;
            } else {
                ia += nloop * 4;
                ib += nloop * 4;
            }
        }
    }
}

/* The camera's segment: its view (rows view_first to view_end of its first
   UNPACK of floats) blended whatever it does - its cut is judged apart
   (ViewJumps) - and the rest as any thing's, left as the game steps it where
   a value jumps: its lights' rows. A light switched on (0 to 1 in every
   lit thing's segment, stepping there) blended in the camera's alone was
   between on and off for a picture: Below Freezing Point's gate at 144. */
void PlanCamera(const std::vector<u32>& a, const std::vector<Code>& ca, u32 sa, const std::vector<u32>& b,
                const std::vector<Code>& cb, const Segment& s, const ListBlendOptions& o, ListBlendPlan& plan,
                const std::vector<u32>* moving, float* worst, u32 segment) {
    u32 lo = 0, hi = 0;
    for (u32 j = s.first; j < s.end; ++j) {
        const Code& y = cb[j];
        const Code& x = ca[sa + (j - s.first)];
        if (!y.floats || !y.words || (y.code & 0x8000)) continue;
        const u32 rows = y.words / 4;
        if (!plan.cameras.empty()) {
            // In the world: the cameras' rows the camera moved t of the way
            // (their world columns the axes), the rest as any thing's.
            u32 first = ~0u, end = 0;
            for (u32 c = 0; c < o.world_cameras.size(); ++c) {
                const u32 r0 = o.world_cameras[c];
                first = std::min(first, r0);
                end = std::max(end, r0 + 4);
                for (u32 k = 0; k < 4; ++k) {
                    ListBlendPlan::WorldRow w;
                    w.at = y.at + 1 + 4 * (r0 + k);
                    w.camera = c;
                    w.segment = ~0u;        // (the camera's own: never stepped by the near test)
                    for (u32 i = 0; i < 4; ++i) w.a[i] = w.b[i] = i == k ? 1.0f : 0.0f;
                    if (!o.cameras_known.empty() && 4 * (r0 + k) + 4 <= y.words) {
                        // (the cameras the port's: the rows are the thing's own through them)
                        float ma[4], mb[4];
                        for (u32 i = 0; i < 4; ++i) {
                            ma[i] = Float(a[x.at + 1 + 4 * (r0 + k) + i]);
                            mb[i] = Float(b[y.at + 1 + 4 * (r0 + k) + i]);
                        }
                        MatVec(plan.cameras[c].inverse_a, ma, w.a);
                        MatVec(plan.cameras[c].inverse_b, mb, w.b);
                    }
                    plan.world.push_back(w);
                }
            }
            lo = y.at + 1 + 4 * std::min(first, rows);
            hi = y.at + 1 + 4 * std::min(end, rows);
            break;
        }
        lo = y.at + 1 + 4 * std::min(o.view_first, rows);
        hi = y.at + 1 + 4 * std::min(o.view_end, rows);
        for (u32 at = lo; at < hi; ++at) {
            const u32 wa = a[x.at + (at - y.at)], wb = b[at];
            if (wa == wb) continue;
            const float fa = Float(wa), fb = Float(wb);
            // (with cut_steady, the view whatever its move: its cut is ViewJumps')
            if (!Plausible(fa) || !Plausible(fb) || (!o.cut_steady && !(std::fabs(fb - fa) < o.cut))) continue;
            plan.at.push_back(at);
            plan.from.push_back(fa);
            plan.to.push_back(fb);
            plan.segment.push_back(segment);
        }
        break;
    }
    PlanPair(a, ca, sa, b, cb, s, o, plan, moving, lo, hi, worst, segment);
}

/* The camera's segment's view (rows `first` to `end` of its first UNPACK of
   floats) turned or moved by more than `jump` of a row's own length - its
   axes' rows (`first` to `axes_end`) by their length together: the camera
   cut. Its lanes' largest are its translations' (a projection's reach 2e7),
   by which no turn is a jump - a cut from one corner of a room to another
   blended through the walls. */
bool ViewJumps(const std::vector<u32>& a, const std::vector<Code>& ca, u32 sa, const std::vector<u32>& b,
               const std::vector<Code>& cb, const Segment& s, float jump, u32 first, u32 axes_end, u32 end,
               float* share) {
    for (u32 j = s.first; j < s.end; ++j) {
        const Code& y = cb[j];
        const Code& x = ca[sa + (j - s.first)];
        if (!y.floats || !y.words || x.words != y.words) continue;
        bool cut = false;
        // (rows of one group: the axes, then each row on alone)
        const auto judge = [&](u32 from, u32 to) {
            float d = 0.0f, la = 0.0f, lb = 0.0f;
            bool plausible = true;
            for (u32 k = from * 4; k < to * 4 && k < y.words; ++k) {
                const float fa = Float(a[x.at + 1 + k]), fb = Float(b[y.at + 1 + k]);
                plausible &= Plausible(fa) && Plausible(fb);
                d += (fb - fa) * (fb - fa);
                la += fa * fa;
                lb += fb * fb;
            }
            if (!plausible || std::max(la, lb) <= 1e-6f) return;
            *share = std::max(*share, std::sqrt(d / std::max(la, lb)) / jump);
            if (d > jump * jump * std::max(la, lb)) cut = true;
        };
        u32 row = first;
        if (axes_end > first) {
            if (u32(axes_end) * 4 <= y.words) judge(first, std::min(axes_end, end));
            row = std::min(axes_end, end);
        }
        for (; row < end && (row + 1) * 4 <= y.words; ++row) judge(row, row + 1);
        return cut;
    }
    return false;
}

}  // namespace

ListBlend PlanListBlend(const Vif1Chain& a, const Vif1Chain& b, const ListBlendOptions& o, ListBlendPlan& plan,
                        const std::vector<u32>* moving) {
    plan.at.clear();
    plan.from.clear();
    plan.to.clear();
    plan.segment.clear();
    plan.colors.clear();
    plan.world.clear();
    plan.cameras.clear();
    plan.words = b.words.size();
    // In the world: another list's cameras (the scene's), or the camera segment's below.
    t_world = nullptr;
    t_world_kinds.clear();
    if (o.world_from && !o.world_from->cameras.empty()) {
        plan.cameras = o.world_from->cameras;
        std::memcpy(plan.axis, o.world_from->axis, sizeof plan.axis);
        std::memcpy(plan.point, o.world_from->point, sizeof plan.point);
        std::memcpy(plan.move, o.world_from->move, sizeof plan.move);
        std::memcpy(plan.view_a, o.world_from->view_a, sizeof plan.view_a);
        plan.heading = o.world_from->heading;
        plan.placed = o.world_from->placed;
        plan.straight = o.world_from->straight;
        plan.known_only = o.world_from->known_only;
        std::memcpy(plan.eye_a, o.world_from->eye_a, sizeof plan.eye_a);
        std::memcpy(plan.eye_b, o.world_from->eye_b, sizeof plan.eye_b);
        plan.heading_a = o.world_from->heading_a;
        plan.heading_b = o.world_from->heading_b;
        plan.angle = o.world_from->angle;
        plan.slide = o.world_from->slide;
        t_world = &plan;
    }
    // The changes the plan before found (this plan's, a step ago) for its
    // steady test, then this step's anew.
    static thread_local std::vector<std::pair<u32, float>> before;
    before.swap(plan.changed);
    plan.changed.clear();
    t_before = &before;
    t_camera_moved = o.cut_segment < 0 && o.camera_moving;     // (a list with no camera: the scene's verdict)
    struct Forget {
        ~Forget() { t_before = nullptr, t_camera_moved = false, t_world = nullptr; }
    } forget;
    ListBlend& r = plan.stats;
    const float view_before = r.view;     // (this plan's a step ago: the camera's move then)
    r = ListBlend{};
    static thread_local std::vector<Code> ca, cb;
    static thread_local std::vector<Segment> sa, sb;
    Parse(a.words, ca);
    Parse(b.words, cb);
    Split(ca, o.segment_address, sa);
    Split(cb, o.segment_address, sb);
    r.codes = cb.size();
    r.segments = u32(sb.size());
    r.whole = ca.size() == cb.size() && std::equal(ca.begin(), ca.end(), cb.begin(),
                                                   [](const Code& x, const Code& y) { return x.code == y.code; });

    // The older list's segments by key, in order: (key, index).
    static thread_local std::vector<std::pair<u64, u32>> keys;
    keys.clear();
    for (u32 i = 0; i < sa.size(); ++i) keys.push_back({sa[i].key, i});
    std::sort(keys.begin(), keys.end());
    static thread_local std::vector<bool> used;
    used.assign(sa.size(), false);

    u32 expected = 0, matched = 0;
    bool camera_cut = false;        // (options.cut_segment's)
    bool world_turned = false;      // (the camera's move in the world, the port's own: no sudden cut)
    static thread_local std::vector<std::pair<u32, u32>> unmatched;     // (newer segment, where its match was expected)
    unmatched.clear();
    struct Jumped { u32 newer, older; float d; };
    static thread_local std::vector<Jumped> jumped;                     // matched, but jumping (PlanPair: none of it blended)
    jumped.clear();
    for (u32 jb = 0; jb < sb.size(); ++jb) {
        const Segment& s = sb[jb];
        const bool camera = int(jb) == o.cut_segment;
        auto lo = std::lower_bound(keys.begin(), keys.end(), std::make_pair(s.key, 0u));
        auto hi = std::upper_bound(keys.begin(), keys.end(), std::make_pair(s.key, ~0u));
        // Its place first; else the nearest values among the unused nearby.
        u32 best = ~0u, best_words = 0;
        float best_d = 0.0f;
        const auto at = std::lower_bound(lo, hi, std::make_pair(s.key, expected));
        auto try_one = [&](u32 i) {
            if (used[i]) return;
            u32 words = 0;
            const float d = Distance(a.words, ca[sa[i].first], b.words, cb[s.first], &words);
            const bool nearer = best == ~0u || d < best_d ||
                                (d == best_d && (i > expected ? i - expected : expected - i) <
                                                    (best > expected ? best - expected : expected - best));
            if (nearer) { best = i; best_d = d; best_words = words; }
        };
        // The list's order first: the first unused one of its codes from where
        // the last match left off, a few places on at most.
        u32 in_order = ~0u;
        for (auto p = at; p != hi && p->second <= expected + o.skip_window; ++p)
            if (!used[p->second]) {
                in_order = p->second;
                break;
            }
        int n = 0;
        for (auto p = at; p != hi && n < 16; ++p, ++n) try_one(p->second);
        n = 0;
        for (auto p = at; p != lo && n < 16; ++n) try_one((--p)->second);
        // Out of its place, only a near match: one far (a thing whose own
        // match drew with other codes this step - more batches, its detail -
        // paired with another of the codes it now has) is not one. (The
        // camera is one of a kind, and its lights may flash.)
        const auto near = [&](float d, u32 words) { return d <= o.moved_distance * float(std::max(1u, words)); };
        bool far_nearer = false;
        if (in_order != ~0u && in_order != best) {
            u32 words = 0;
            const float d = Distance(a.words, ca[sa[in_order].first], b.words, cb[s.first], &words);
            // In order wins, unless it is far while a near one is elsewhere -
            // in its place too: a row of things alike the game draws in
            // another order each step (File #2's train's straps, sorted by
            // their distance) paired by place each with another, blended
            // half way across the car (2026-11-12). (The camera is one of a
            // kind: its place.)
            const bool near_elsewhere = best != ~0u && near(best_d, best_words);
            // ...or far while one elsewhere is a quarter as far or less, near
            // or not: things alike at much the same distance from the camera
            // (File #2's street lamps, their glows) swap places in the list
            // as it turns, a few each step, each moving 7% of the screen a
            // step - none "near" its own, so each kept the one in its place,
            // jumped, and stood as the game steps it while the room slid past
            // between steps: lights juddering, turning in the RE4 style
            // (2026-11-14). PS2HOST_BLEND_ORDER_FIRST=1: in order (before).
            static const bool order_first = std::getenv("PS2HOST_BLEND_ORDER_FIRST") != nullptr;
            far_nearer = !order_first && !camera && best != ~0u && !near(d, words) && best_d * 4.0f < d;
            if ((camera && in_order == expected) || near(d, words) || (!near_elsewhere && !far_nearer))
                best = in_order, best_d = d, best_words = words;
        }
        if (best != ~0u && best != expected && best != in_order && !camera && !near(best_d, best_words) && !far_nearer)
            best = ~0u;
        if (best == ~0u) {
            ++r.unmatched;
            if (camera) {
                // Another thing than the step before's, a named one, the cameras known: no cut by itself - where
                // most of the list's named things were in the step before's (else another scene, or the first
                // step after a loading screen: a cut), and the eye was near.
                const auto same_scene = [&] {
                    u32 named = 0, there = 0;
                    for (const Segment& n : sb) {
                        if (!n.named) continue;
                        ++named;
                        for (const Segment& before_it : sa)
                            if (before_it.named && before_it.work == n.work) {
                                ++there;
                                break;
                            }
                    }
                    return there * 2 > named;
                };
                const auto eye_near = [&] {
                    float d = 0.0f;
                    for (int k = 0; k < 3; ++k) d += (plan.eye_b[k] - plan.eye_a[k]) * (plan.eye_b[k] - plan.eye_a[k]);
                    return plan.placed && d <= o.placed_most * o.placed_most;
                };
                if (s.named && !o.cameras_known.empty() && o.world_turns && !o.world_cameras.empty() && same_scene() &&
                    WorldCameras(a.words, ca, 0, b.words, cb, s, o, plan) && eye_near()) {
                    t_world = &plan;
                    world_turned = t_camera_moved = true;
                } else {
                    camera_cut = true;
                    plan.cameras.clear();
                }
            }
            if (!camera || !camera_cut) unmatched.push_back({jb, expected});
            continue;
        }
        used[best] = true;
        ++matched;
        if (o.blend_colors) PlanColors(a.words, ca, sa[best].first, b.words, cb, s, plan);
        else if (XyzMeasured()) {
            // (the measurement's alone: its colours not planned)
            static thread_local ListBlendPlan unused;
            unused.colors.clear();
            PlanColors(a.words, ca, sa[best].first, b.words, cb, s, unused);
        }
        const bool moved = best != expected;
        if (moved) ++r.moved;
        expected = best + 1;
        if (camera) {
            // The camera judged by its view's rows alone (ViewJumps): by its
            // lanes, a translation passing through 0 - the camera moving on
            // steadily - was a jump, and every such step a cut (the camera
            // still for a step, then on).
            // (Out of its place is no cut: a thing before it came or went -
            // the virus gauge.)
            bool view_cut = ViewJumps(a.words, ca, sa[best].first, b.words, cb, s, o.jump, o.view_first,
                                      o.view_axes_end, o.view_end, &r.view);
            // In the world: the cameras and their move (a still camera: as before, nothing in the world).
            if (!o.world_cameras.empty() && r.view > std::max(1e-4f, o.world_least) &&
                WorldCameras(a.words, ca, sa[best].first, b.words, cb, s, o, plan)) {
                t_world = &plan;
                world_turned = true;
                if (o.world_turns) view_cut = false;    // (the port's own camera: its turn no cut)
            }
            camera_cut |= view_cut;
            t_camera_moved = !camera_cut && r.view > 1e-4f;
            float worst = 0.0f;
            PlanCamera(a.words, ca, sa[best].first, b.words, cb, s, o, plan, moving, &worst, jb);
            if (worst > r.worst) r.worst = worst, r.worst_segment = jb;
            continue;
        }
        float worst = 0.0f;
        if (!PlanPair(a.words, ca, sa[best].first, b.words, cb, s, o, plan, moving, 0, 0, &worst, jb)) {
            ++r.jumps;
            jumped.push_back({jb, best, best_d / float(std::max(1u, best_words))});
            static const bool pair_log = std::getenv("PS2HOST_BLEND_JUMPS") != nullptr;
            if (pair_log) {
                // (the jump's pairing: the older one taken, and those alike near it - their distances)
                std::fprintf(stderr, "[jump] segment %u paired with %u (in order %d, d %g/%u words);", jb, best,
                             in_order == ~0u ? -1 : int(in_order), best_d, best_words);
                for (auto p = lo; p != hi; ++p) {
                    if (p->second + 6 < best || p->second > best + 6) continue;
                    u32 words = 0;
                    const float d = Distance(a.words, ca[sa[p->second].first], b.words, cb[s.first], &words);
                    std::fprintf(stderr, " %u%s: %g/%u", p->second, used[p->second] ? "u" : "", d, words);
                }
                std::fprintf(stderr, "\n");
            }
            continue;
        }
        if (worst > 0.5f) ++r.near;
        if (worst > r.worst) r.worst = worst, r.worst_segment = jb;
    }
    // Second: the things left unmatched by their work alone (Segment::work),
    // among the unused near where each was expected - the nearest values,
    // near enough - their UNPACKs paired in order.
    static thread_local std::vector<u32> pairing, older_unpacks, still_new;
    still_new.clear();
    for (const auto& [jb, near_at] : unmatched) {
        const Segment& s = sb[jb];
        u32 best = ~0u, best_words = 0;
        float best_d = 0.0f;
        const u32 from = near_at > o.skip_window && !s.named ? near_at - o.skip_window : 0;
        for (u32 i = from; i < sa.size() && (s.named || i <= near_at + o.skip_window); ++i) {
            if (used[i] || sa[i].work != s.work || ca[sa[i].first].code != cb[s.first].code ||
                ca[sa[i].first].words != cb[s.first].words || !cb[s.first].floats)
                continue;
            u32 words = 0;
            const float d = Distance(a.words, ca[sa[i].first], b.words, cb[s.first], &words);
            if (best == ~0u || d < best_d) best = i, best_d = d, best_words = words;
        }
        if (best == ~0u || (!s.named && best_d > 0.1f * float(std::max(1u, best_words)))) {
            still_new.push_back(jb);
            continue;
        }
        older_unpacks.clear();
        for (u32 i = sa[best].first; i < sa[best].end; ++i)
            if (Unpack(ca[i].code)) older_unpacks.push_back(i);
        pairing.assign(s.end - s.first, ~0u);
        size_t n = 0;
        for (u32 j = s.first; j < s.end && n < older_unpacks.size(); ++j) {
            if (!Unpack(cb[j].code)) continue;
            if (ca[older_unpacks[n]].code == cb[j].code && ca[older_unpacks[n]].words == cb[j].words)
                pairing[j - s.first] = older_unpacks[n];
            ++n;
        }
        used[best] = true;
        ++matched;
        ++r.moved;
        --r.unmatched;
        float worst = 0.0f;
        if (!PlanPair(a.words, ca, sa[best].first, b.words, cb, s, o, plan, moving, 0, 0, &worst, jb, &pairing)) {
            ++r.jumps;
            continue;
        }
        if (worst > 0.5f) ++r.near;
        if (worst > r.worst) r.worst = worst, r.worst_segment = jb;
    }
    // The things still new (come into the picture), in the world: as their kind's.
    if (t_world)
        for (u32 jb : still_new) {
            const Segment& s = sb[jb];
            for (u32 j = s.first; j < s.end; ++j) {
                const Code& y = cb[j];
                if (!y.floats || !y.words || (y.code & 0x8000)) continue;
                static thread_local std::vector<u8> rows;
                if (!s.named || !WorldPlaced(a.words, nullptr, b.words, y, plan, rows, jb, o, nullptr))
                    WorldNew(b.words, y, plan, jb);
                break;
            }
        }
    // Third: a thing that jumped paired again with a far nearer one near its
    // partner, of any key (its UNPACKs paired in order, as the second pass
    // does): alike things that swap places in the list as the camera turns
    // (File #2's street lamps at much the same distance from it) need not
    // share their codes - a lamp's drawn in another number of batches - so
    // in order each took the other's place, jumped, and stood as the game
    // steps it while the room slid past between steps: the lights juddering,
    // turning in the RE4 style (2026-11-14). A jumped thing adds nothing to
    // the plan: paired again it can only be blended, or stay as it was. Its
    // new partner unused, or another jumped one's (two that swapped).
    // PS2HOST_BLEND_ORDER_FIRST=1: none.
    bool repaired = false;
    {
        static const bool order_first = std::getenv("PS2HOST_BLEND_ORDER_FIRST") != nullptr;
        static thread_local std::vector<bool> jumped_partner;
        jumped_partner.assign(sa.size(), false);
        for (const Jumped& j : jumped) jumped_partner[j.older] = true;
        for (const Jumped& j : order_first ? std::vector<Jumped>{} : jumped) {
            const Segment& s = sb[j.newer];
            const Code& y = cb[s.first];
            if (s.named || !y.floats || !y.words) continue;     // (a named thing's match is its own)
            u32 best = ~0u;
            float best_d = 0.0f;
            const u32 from = j.older > 8 ? j.older - 8 : 0;
            for (u32 i = from; i < sa.size() && i <= j.older + 8; ++i) {
                if (i == j.older || sa[i].named || (used[i] && !jumped_partner[i])) continue;
                const Code& x = ca[sa[i].first];
                if (x.code != y.code || x.words != y.words) continue;
                u32 words = 0;
                const float d = Distance(a.words, x, b.words, y, &words) / float(std::max(1u, words));
                if (best == ~0u || d < best_d) best = i, best_d = d;
            }
            if (best == ~0u || best_d * 4.0f > j.d) continue;
            older_unpacks.clear();
            for (u32 i = sa[best].first; i < sa[best].end; ++i)
                if (Unpack(ca[i].code)) older_unpacks.push_back(i);
            pairing.assign(s.end - s.first, ~0u);
            size_t n = 0;
            for (u32 q = s.first; q < s.end && n < older_unpacks.size(); ++q) {
                if (!Unpack(cb[q].code)) continue;
                if (ca[older_unpacks[n]].code == cb[q].code && ca[older_unpacks[n]].words == cb[q].words)
                    pairing[q - s.first] = older_unpacks[n];
                ++n;
            }
            // (the changes kept for the next step's steady test: the first pairing's, or - paired again - this one's;
            // a failed pairing again leaves the first's)
            const u32 lo_at = cb[s.first].at, hi_at = s.end < cb.size() ? cb[s.end].at : u32(b.words.size());
            const size_t changed_mark = plan.changed.size();
            float worst = 0.0f;
            if (!PlanPair(a.words, ca, sa[best].first, b.words, cb, s, o, plan, moving, 0, 0, &worst, j.newer, &pairing)) {
                plan.changed.resize(changed_mark);
                continue;
            }
            plan.changed.erase(std::remove_if(plan.changed.begin(), plan.changed.begin() + std::ptrdiff_t(changed_mark),
                                              [&](const std::pair<u32, float>& c) { return c.first >= lo_at && c.first < hi_at; }),
                               plan.changed.begin() + std::ptrdiff_t(changed_mark));
            static const bool pair_log = std::getenv("PS2HOST_BLEND_JUMPS") != nullptr;
            if (pair_log)
                std::fprintf(stderr, "[jump] segment %u paired again: with %u (d %g a word, was %u's %g)\n", j.newer, best,
                             best_d, j.older, j.d);
            used[best] = true;
            --r.jumps;
            ++r.moved;
            repaired = true;
            if (worst > 0.5f) ++r.near;
            if (worst > r.worst) r.worst = worst, r.worst_segment = j.newer;
        }
    }
    if (!unmatched.empty() || repaired) {
        // (the plan in the newer list's order again: its words, and its changes searched)
        static thread_local std::vector<u32> order;
        order.resize(plan.at.size());
        for (u32 i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](u32 x, u32 y) { return plan.at[x] < plan.at[y]; });
        ListBlendPlan sorted;
        sorted.at.reserve(order.size());
        for (u32 i : order) {
            sorted.at.push_back(plan.at[i]);
            sorted.from.push_back(plan.from[i]);
            sorted.to.push_back(plan.to[i]);
            sorted.segment.push_back(plan.segment[i]);
        }
        plan.at.swap(sorted.at);
        plan.from.swap(sorted.from);
        plan.to.swap(sorted.to);
        plan.segment.swap(sorted.segment);
        std::sort(plan.changed.begin(), plan.changed.end());
    }
    if (o.cut_segment >= 0 && r.view >= o.new_view && float(r.unmatched) >= o.new_share * float(r.segments))
        camera_cut = true;
    if (o.cut_segment >= 0 && o.view_sudden > 0.0f && r.view >= o.view_sudden_least &&
        r.view >= o.view_sudden * (view_before + 0.01f) && !(world_turned && o.world_turns))
        camera_cut = true;
    if (o.cut_segment == -2 ? false
                            : o.cut_segment >= 0 ? camera_cut : matched && float(r.jumps + r.moved) > o.cut_share * float(matched)) {
        r.cut = true;
        plan.at.clear();
        plan.from.clear();
        plan.to.clear();
        plan.segment.clear();
        plan.colors.clear();
        plan.world.clear();
        plan.cameras.clear();
    }
    if (plan.world.empty()) plan.cameras.clear();
    r.blended = plan.at.size() + 4 * plan.world.size();
    return r;
}

bool ListBlendViewAt(const ListBlendPlan& plan, float t, float view[16]) {
    if (plan.cameras.empty()) return false;
    float screw[16];
    ScrewAt(plan, t, screw);
    MatMul(plan.view_a, screw, view);
    return true;
}

bool ListBlendCameraAt(const ListBlendPlan& plan, float t, size_t camera, float out[16]) {
    if (camera >= plan.cameras.size() || camera >= 4) return false;
    if (plan.heading && camera + 1 == plan.cameras.size()) return false;
    float screw[16], view[16], projection[16];
    ScrewAt(plan, t, screw);
    MatMul(plan.view_a, screw, view);
    for (int k = 0; k < 16; ++k)
        projection[k] = plan.cameras[camera].projection_a[k] +
                        t * (plan.cameras[camera].projection_b[k] - plan.cameras[camera].projection_a[k]);
    MatMul(projection, view, out);
    return true;
}

void ApplyListBlend(const ListBlendPlan& plan, float t, std::vector<u32>& words, size_t offset) {
    if (offset > words.size() || words.size() - offset != plan.words) return;       // (not the list it was planned for)
    for (size_t i = 0; i < plan.at.size(); ++i) {
        const size_t at = offset + plan.at[i];
        if (at >= words.size()) continue;
        const float v = plan.from[i] + t * (plan.to[i] - plan.from[i]);
        std::memcpy(&words[at], &v, 4);
    }
    if (!plan.cameras.empty() && !plan.world.empty()) {
        float screw[16];
        ScrewAt(plan, t, screw);
        float now[4][16];
        const size_t cams = std::min<size_t>(plan.cameras.size(), 4);
        float view[16];
        MatMul(plan.view_a, screw, view);
        for (size_t c = 0; c < cams; ++c) {
            if (plan.heading && c + 1 == plan.cameras.size()) {
                float turn = plan.heading_b - plan.heading_a;
                while (turn > 3.14159265f) turn -= 6.2831853f;
                while (turn < -3.14159265f) turn += 6.2831853f;
                HeadingCamera(plan.heading_a + t * turn, now[c]);
                continue;
            }
            float projection[16];
            for (int k = 0; k < 16; ++k)
                projection[k] = plan.cameras[c].projection_a[k] +
                                t * (plan.cameras[c].projection_b[k] - plan.cameras[c].projection_a[k]);
            MatMul(projection, view, now[c]);
        }
        // Thing by thing (its rows together): the camera turned on its arc
        // between two places it was kept out of things at may pass by or
        // through one near it (MODERN's orbit and a lamp post beside it: the
        // post filled the picture at half a step). A thing whose place comes
        // nearer the camera than half its nearer step's (by the eye, known;
        // else by its depth: its place's w, a world column ...1's) is shown
        // as the newer step has it - stepped, as the game.
        const auto& rows = plan.world;
        float eye[3] = {0, 0, 0};       // (the eye at t: V_t = V_a D(t), D rigid)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) eye[j] += screw[4 * j + k] * (plan.eye_a[k] - screw[12 + k]);
        for (size_t i = 0; i < rows.size();) {
            size_t end = i + 1;
            while (end < rows.size() && rows[end].segment == rows[i].segment) ++end;
            bool near = false;
            for (size_t q = i; q < end && !near && rows[i].segment != ~0u; ++q) {
                const ListBlendPlan::WorldRow& w = rows[q];
                if (w.camera >= cams || std::fabs(w.a[3] - 1.0f) > 1e-3f || std::fabs(w.b[3] - 1.0f) > 1e-3f) continue;
                if (plan.placed && !(plan.heading && w.camera + 1 == plan.cameras.size())) {
                    // (by how far from the eye it is, not its depth: a turn alone takes the depth of the room's
                    // large pieces through 0 - a wall by the zoo's gate stood where the next step has it, a hole
                    // beside it)
                    const auto away = [](const float* e, const float* p) {
                        const float d[3] = {p[0] - e[0], p[1] - e[1], p[2] - e[2]};
                        return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                    };
                    const float between[3] = {w.a[0] + t * (w.b[0] - w.a[0]), w.a[1] + t * (w.b[1] - w.a[1]),
                                              w.a[2] + t * (w.b[2] - w.a[2])};
                    near = away(eye, between) < 0.5f * std::min(away(plan.eye_a, w.a), away(plan.eye_b, w.b));
                    continue;
                }
                float ma[4], mb[4], mt[4];
                MatVec(plan.cameras[w.camera].a, w.a, ma);
                MatVec(plan.cameras[w.camera].b, w.b, mb);
                const float v[4] = {w.a[0] + t * (w.b[0] - w.a[0]), w.a[1] + t * (w.b[1] - w.a[1]),
                                    w.a[2] + t * (w.b[2] - w.a[2]), 1.0f};
                MatVec(now[w.camera], v, mt);
                const float nearer = std::min(ma[3], mb[3]);
                if (nearer > 0.0f && mt[3] < 0.5f * nearer) near = true;
                // (in front of the camera at one step, behind it at the other: half behind it between)
                if ((ma[3] > 0.0f) != (mb[3] > 0.0f)) near = true;
            }
            for (size_t q = i; q < end; ++q) {
                const ListBlendPlan::WorldRow& w = rows[q];
                const size_t at = offset + w.at;
                if (w.camera >= cams || at + 4 > words.size()) continue;
                float m[4];
                if (near) {
                    MatVec(plan.cameras[w.camera].b, w.b, m);
                } else {
                    const float v[4] = {w.a[0] + t * (w.b[0] - w.a[0]), w.a[1] + t * (w.b[1] - w.a[1]),
                                        w.a[2] + t * (w.b[2] - w.a[2]), w.a[3] + t * (w.b[3] - w.a[3])};
                    MatVec(now[w.camera], v, m);
                }
                if (!std::isfinite(m[0]) || !std::isfinite(m[1]) || !std::isfinite(m[2]) || !std::isfinite(m[3])) continue;
                std::memcpy(&words[at], m, sizeof m);
            }
            i = end;
        }
    }
    for (const ListBlendPlan::Color& c : plan.colors) {
        const size_t at = offset + c.at;
        if (at >= words.size()) continue;
        u32 w = c.to;
        for (u32 k = 0; k < c.bytes; ++k) {
            const float from = float((c.from >> (8 * k)) & 0xFF), to = float((c.to >> (8 * k)) & 0xFF);
            const u32 v = u32(std::lround(from + t * (to - from))) & 0xFF;
            w = (w & ~(0xFFu << (8 * k))) | (v << (8 * k));
        }
        words[at] = w;
    }
}

void GsRegisterWrites(const std::vector<u32>& words, const std::vector<u32>& registers, std::vector<u32>& at) {
    at.clear();
    std::vector<Code> codes;
    Parse(words, codes);
    for (const Code& c : codes) {
        const u32 cmd = (c.code >> 24) & 0x7F;
        if (cmd != 0x50 && cmd != 0x51) continue;
        // The DIRECT's GIF packets: their tags, and in a PACKED one each
        // A+D (descriptor 0xE) - its value's two words, its register's byte.
        u32 i = c.at + 1;
        const u32 end = c.at + 1 + c.words;
        while (i + 4 <= end) {
            const u64 tag = words[i] | u64(words[i + 1]) << 32;
            const u64 regs = words[i + 2] | u64(words[i + 3]) << 32;
            i += 4;
            const u32 nloop = u32(tag & 0x7FFF), flg = u32(tag >> 58) & 3;
            const u32 nreg = u32(tag >> 60) ? u32(tag >> 60) : 16;
            if (flg == 0) {
                for (u32 l = 0; l < nloop && i + 4 <= end; ++l)
                    for (u32 r = 0; r < nreg && i + 4 <= end; ++r, i += 4) {
                        const u32 reg = words[i + 2] & 0xFF;
                        if (((regs >> (4 * r)) & 0xF) == 0xE &&
                            std::find(registers.begin(), registers.end(), reg) != registers.end())
                            at.push_back(i);
                    }
            } else if (flg == 1) {
                i += (nloop * nreg * 2 + 3) & ~3u;
            } else {
                i += nloop * 4;
            }
        }
    }
}

void ListMotion::Picture(const std::vector<u32>& words, size_t end, int segment_address, unsigned long long frame,
                         float t, bool step, FILE* file) {
    if (!file) return;
    static thread_local std::vector<u32> part;
    part.assign(words.begin(), words.begin() + std::min(end, words.size()));
    static thread_local std::vector<Code> codes;
    static thread_local std::vector<Segment> segments;
    Parse(part, codes);
    Split(codes, segment_address, segments);
    std::unordered_map<u64, std::vector<float>> now;
    std::unordered_map<u64, u32> copies;
    for (u32 i = 0; i < segments.size(); ++i) {
        const Segment& s = segments[i];
        const u32 copy = copies[s.key]++;
        const u64 id = s.key * 31 + copy;
        const Code* first = nullptr;
        for (u32 j = s.first; j < s.end && !first; ++j)
            if (codes[j].floats && codes[j].words && !(codes[j].code & 0x8000)) first = &codes[j];
        if (!first) continue;
        std::vector<float>& v = now[id];
        v.resize(first->words);
        for (u32 k = 0; k < first->words; ++k) {
            const float f = Float(part[first->at + 1 + k]);
            v[k] = Plausible(f) && std::fabs(f) < 1e8f ? f : 0.0f;
        }
        const auto was = last_.find(id);
        if (was == last_.end() || was->second.size() != v.size()) continue;
        double d = 0.0, n = 0.0;
        for (size_t k = 0; k < v.size(); ++k) {
            // (a word 0 in either picture left out: a double buffer's
            // leftovers, 0 in one half and not in the other - not drawn, but
            // their change every step a "judder" at 144)
            if (v[k] == 0.0f || was->second[k] == 0.0f) continue;
            d += double(v[k] - was->second[k]) * (v[k] - was->second[k]);
            n += double(v[k]) * v[k];
        }
        std::fprintf(file, "%llu,%u,%016llx,%u,%u,%.6g,%.6g,%.3f,%d\n", frame, i, (unsigned long long)s.key, copy,
                     first->words, std::sqrt(d), std::sqrt(n), t, step ? 1 : 0);
    }
    last_.swap(now);
}

ListBlend BlendVif1Chains(const Vif1Chain& a, const Vif1Chain& b, float t, float cut, Vif1Chain& out) {
    ListBlendOptions options;
    options.cut = cut;
    ListBlendPlan plan;
    PlanListBlend(a, b, options, plan);
    out = b;
    ApplyListBlend(plan, t, out.words);
    return plan.stats;
}

}  // namespace ps2host
