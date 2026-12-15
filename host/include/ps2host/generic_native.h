/*
 * Clean-room generic native mesh & direct native batch contract
 * (engine/gpu/shaders/gs_mesh_generic.vert and engine/host/src/gpu_bridge.cpp).
 *
 * Allows lifted game rendering code to submit:
 *   1. Persistent GPU-resident meshes with GPU-side MVP, 3-light diffuse +
 *      ambient shading, perspective texture projection, and fog (kNativeGeneric).
 *   2. Direct pre-transformed triangle/sprite batches (kNativeDirectBatch)
 *      routed straight into OnDrawRun with zero GIF encoding/decoding while
 *      inheriting all current GS registers (FRAME, ZBUF, SCISSOR, TEST, ALPHA,
 *      TEX0/1, CLAMP, FOGCOL, PABE, XYOFFSET).
 */

#ifndef PS2HOST_GENERIC_NATIVE_H
#define PS2HOST_GENERIC_NATIVE_H

#include "ps2host/gs.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ps2host {
namespace generic_native {

// Gs::Native payload flag bits (words[0]).
constexpr std::uint32_t kFlagUpload = 1u << 0;
constexpr std::uint32_t kFlagReleaseKind = 1u << 1;
constexpr std::uint32_t kFlagNoPacket = 1u << 2;
constexpr std::uint32_t kFlagVarHeader = 1u << 8;       // variable-header layout
constexpr std::uint32_t kFlagGenericMesh = 1u << 10;    // use gs_mesh_generic.vert (with kFlagVarHeader)
constexpr std::uint32_t kFlagDirectBatch = 1u << 11;    // direct pre-transformed Gs::Vertex run

// Header shader flags (header.q[0].z bits).
constexpr std::uint32_t kGenericLit = 1u << 0;
constexpr std::uint32_t kGenericFog = 1u << 1;
constexpr std::uint32_t kGenericPerspectiveTex = 1u << 2;
constexpr std::uint32_t kGenericScreenSpace = 1u << 3;
constexpr std::uint32_t kGenericCullW = 1u << 4;

// Header quadword count (64 floats = 16 vec4s).
constexpr std::uint32_t kHeaderQuads = 16;

// Vertex layout in the Mesh SSBO: 4 vec4s (16 floats / 64 bytes) per vertex.
struct MeshVertex {
    float pos[4];         // object (x, y, z, 1) or screen (gs_x, gs_y, gs_z, q)
    float normal_fog[4];  // (nx, ny, nz, fog_0_255)
    float uv_extra[4];    // (u, v, q_or_1, 0)
    float color[4];       // (r, g, b, a) in GS 0..255 scale
};
static_assert(sizeof(MeshVertex) == 64, "MeshVertex must be 4 quadwords");

// Header layout in the Header SSBO: 16 vec4s (64 floats / 256 bytes).
struct MeshHeader {
    float misc[4] = {};        // [0..1] filled by bridge with ofx/ofy; [2] uintBitsToFloat(flags); [3] 0
    float mvp[4][4] = {};      // column vectors: clip = mvp[0]*x + mvp[1]*y + mvp[2]*z + mvp[3]
    float viewport[4] = {};    // (scale_x, scale_y, offset_x, offset_y) in GS 1/16 px
    float depth_fog[4] = {};   // (z_scale, z_offset, fog_scale, fog_offset)
    float light_dir[3][4] = {};
    float light_col[3][4] = {};
    float ambient[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    float material[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float uv_params[4] = {1.0f, 1.0f, 0.0f, 0.0f};
};
static_assert(sizeof(MeshHeader) == kHeaderQuads * 16, "MeshHeader must be 16 quadwords");

inline void SetHeaderFlags(MeshHeader* h, std::uint32_t flags) {
    std::memcpy(&h->misc[2], &flags, 4);
}

// Packed vertex for kFlagDirectBatch (8 u32s = 32 bytes each).
struct DirectVertex {
    float x, y;
    std::uint32_t z;
    std::uint32_t rgba;  // r | (g << 8) | (b << 16) | (a << 24)
    float s, t, q;
    std::uint32_t fog;   // 0..255
};
static_assert(sizeof(DirectVertex) == 32, "DirectVertex must be 8 u32s");

// CPU twin of gs_mesh_generic.vert (used when the GPU declines a draw with
// kFlagNoPacket, or under PS2HOST_NATIVE_FALLBACK=1). Returns false if culled.
inline bool EvaluateVertex(const float* h, const float* vtx, std::uint32_t ofx, std::uint32_t ofy, gs::Vertex* out) {
    std::uint32_t flags = 0;
    std::memcpy(&flags, h + 2, 4);
    const float* pos = vtx + 0;
    const float* nrm = vtx + 4;
    const float* uv_in = vtx + 8;
    const float* col = vtx + 12;

    float gs_x = 0.0f, gs_y = 0.0f, q = 1.0f;
    std::uint32_t z_int = 0;
    if (flags & kGenericScreenSpace) {
        gs_x = pos[0];
        gs_y = pos[1];
        z_int = std::uint32_t(std::clamp(pos[2], 0.0f, 16777215.0f));
        q = pos[3];
    } else {
        const float* m0 = h + 4;
        const float* m1 = h + 8;
        const float* m2 = h + 12;
        const float* m3 = h + 16;
        const float cx = m0[0] * pos[0] + m1[0] * pos[1] + m2[0] * pos[2] + m3[0];
        const float cy = m0[1] * pos[0] + m1[1] * pos[1] + m2[1] * pos[2] + m3[1];
        const float cz = m0[2] * pos[0] + m1[2] * pos[1] + m2[2] * pos[2] + m3[2];
        const float cw = m0[3] * pos[0] + m1[3] * pos[1] + m2[3] * pos[2] + m3[3];
        if ((flags & kGenericCullW) && cw <= 0.0f) return false;
        q = cw != 0.0f ? (1.0f / cw) : 0.0f;
        const float* vp = h + 20;
        const float* df = h + 24;
        gs_x = (cx * q * vp[0] + vp[2] - float(ofx)) / 16.0f;
        gs_y = (cy * q * vp[1] + vp[3] - float(ofy)) / 16.0f;
        z_int = std::uint32_t(std::clamp(cz * q * df[0] + df[1], 0.0f, 16777215.0f));
    }

    const float* mat = h + 56;
    float rgba[4];
    if (flags & kGenericLit) {
        const float* amb = h + 52;
        float lit[3] = {amb[0], amb[1], amb[2]};
        for (int k = 0; k < 3; ++k) {
            const float* ld = h + 28 + k * 4;
            const float* lc = h + 40 + k * 4;
            const float d = std::max(0.0f, nrm[0] * ld[0] + nrm[1] * ld[1] + nrm[2] * ld[2]);
            lit[0] += d * lc[0];
            lit[1] += d * lc[1];
            lit[2] += d * lc[2];
        }
        rgba[0] = lit[0] * (col[0] / 128.0f) * mat[0];
        rgba[1] = lit[1] * (col[1] / 128.0f) * mat[1];
        rgba[2] = lit[2] * (col[2] / 128.0f) * mat[2];
        rgba[3] = col[3] * mat[3] * amb[3];
    } else {
        for (int i = 0; i < 4; ++i) rgba[i] = col[i] * mat[i];
    }
    auto byte_of = [](float v) -> std::uint8_t {
        return std::uint8_t(std::clamp(std::floor(v + 0.5f), 0.0f, 255.0f));
    };

    const float* uv_p = h + 60;
    const float u = uv_in[0] * uv_p[0] + uv_p[2];
    const float v = uv_in[1] * uv_p[1] + uv_p[3];

    out->x = gs_x;
    out->y = gs_y;
    out->z = z_int;
    out->r = byte_of(rgba[0]);
    out->g = byte_of(rgba[1]);
    out->b = byte_of(rgba[2]);
    out->a = byte_of(rgba[3]);
    if (flags & kGenericPerspectiveTex) {
        out->s = u * q;
        out->t = v * q;
        out->q = q;
    } else {
        out->s = u;
        out->t = v;
        out->q = 1.0f;
    }
    const float* df = h + 24;
    const float f = (flags & kGenericFog) ? std::clamp(q * df[2] + df[3], 0.0f, 255.0f)
                                          : std::clamp(nrm[3], 0.0f, 255.0f);
    out->fog = byte_of(f);
    return true;
}

// Helper to build a Gs::Native payload for a kFlagGenericMesh draw.
// Mesh keys have bit 63 set so they participate in variable-header lifecycle.
inline void BuildGenericMeshPayload(std::uint64_t key, std::uint64_t tag_prim, const MeshHeader& header,
                                    const std::uint32_t* indices, std::uint32_t index_count,
                                    const MeshVertex* upload_vertices, std::uint32_t upload_vertex_count,
                                    bool release_kind, std::vector<std::uint32_t>* out) {
    key |= (1ull << 63);
    std::uint32_t flags = kFlagVarHeader | kFlagGenericMesh | kFlagNoPacket;
    if (upload_vertices && upload_vertex_count) flags |= kFlagUpload;
    if (release_kind) flags |= kFlagReleaseKind;
    const std::uint32_t upload_quads = upload_vertices ? upload_vertex_count * 4 : 0;
    const std::size_t total = 7 + kHeaderQuads * 4 + index_count + (upload_quads ? 1 + upload_quads * 4 : 0);
    out->resize(total);
    std::uint32_t* w = out->data();
    w[0] = flags;
    w[1] = std::uint32_t(key);
    w[2] = std::uint32_t(key >> 32);
    w[3] = std::uint32_t(tag_prim);
    w[4] = std::uint32_t(tag_prim >> 32);
    w[5] = kHeaderQuads;
    w[6] = index_count;
    std::memcpy(w + 7, &header, sizeof(header));
    if (index_count) std::memcpy(w + 7 + kHeaderQuads * 4, indices, std::size_t(index_count) * 4);
    if (upload_quads) {
        const std::size_t at = 7 + kHeaderQuads * 4 + index_count;
        w[at] = upload_quads;
        std::memcpy(w + at + 1, upload_vertices, std::size_t(upload_vertex_count) * sizeof(MeshVertex));
    }
}

// Helper to build a Gs::Native payload for a kFlagDirectBatch draw.
inline void BuildDirectBatchPayload(std::uint64_t tag_prim, std::uint32_t per, const DirectVertex* vertices,
                                    std::uint32_t prims, std::vector<std::uint32_t>* out) {
    const std::size_t total_verts = std::size_t(per) * prims;
    out->resize(7 + total_verts * 8);
    std::uint32_t* w = out->data();
    w[0] = kFlagDirectBatch | kFlagNoPacket;
    w[1] = 0;
    w[2] = 0;
    w[3] = std::uint32_t(tag_prim);
    w[4] = std::uint32_t(tag_prim >> 32);
    w[5] = per;
    w[6] = prims;
    if (total_verts) std::memcpy(w + 7, vertices, total_verts * sizeof(DirectVertex));
}

}  // namespace generic_native
}  // namespace ps2host

#endif  /* PS2HOST_GENERIC_NATIVE_H */
