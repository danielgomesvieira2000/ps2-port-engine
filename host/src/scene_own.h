#pragma once
/*
 * The own renderer's side of the bridge (ps2gpu/scene.h): a native room draw -
 * its header's rows, the state the bridge made for it - said as a thing and a
 * material, once, here. Past this file nothing of the draw is the console's.
 *
 * PS2HOST_OWN_RENDERER=1 (or its parts by name: rooms, figures, flat): off unless asked.
 */

#include "ps2gpu/gs_renderer.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ps2host::scene_own {

enum Part : std::uint32_t { kRooms = 1, kFigures = 2, kFlat = 4 };
bool Asked(Part part);

/* A room's mesh (four quadwords a vertex; its first two vertices stand for the ones before it, and are empty) as the own
   renderer's. False: something in it that has no place there. */
struct MeshFacts {
    float colour_unit = 1.0f, alpha_unit = 1.0f;        // (Draw's)
    float most_alpha = -1.0f;                           // its vertices' largest; below 0: not one of the own renderer's
    std::uint32_t vertices = 0;                         // how many it has, the first two (empty) with them
    std::uint32_t first_bone = 0, bones_end = 0;        // (a figure's: the rows its vertices name)
};
bool MeshOf(const std::uint32_t* quads, std::size_t quad_count, const std::uint32_t* indices, std::size_t index_count,
            std::vector<ps2gpu::scene::Vertex>* vertices, MeshFacts* facts);

/* `header`: as ps2gpu's room meshes take it (GsRenderer::DrawMesh). kNo: `draw` is the draw, but for its mesh -
   or it covers nothing at all (`nothing`, else left alone). */
ps2gpu::scene::Declined DrawOf(const ps2gpu::GsDrawState& state, const float* header, const MeshFacts& mesh, ps2gpu::scene::Draw* draw,
                               bool* nothing);

/* Whether triangles chosen for a draw can be drawn from the mesh's own vertices (its first two are not). */
bool Drawable(const MeshFacts& mesh, const std::uint32_t* indices, std::size_t count);

/* The same for a character's (five quadwords a vertex: ps2host/native_chars.h). `header`: its floats, `rows` quadwords. */
bool FigureMeshOf(const std::uint32_t* quads, std::size_t quad_count, const std::uint32_t* indices, std::size_t index_count,
                  std::vector<ps2gpu::scene::FigureVertex>* vertices, MeshFacts* facts);
ps2gpu::scene::Declined FigureOf(const ps2gpu::GsDrawState& state, const float* header, std::size_t quads, const MeshFacts& mesh,
                                 ps2gpu::scene::Draw* draw, ps2gpu::scene::FigureLight* light, ps2gpu::scene::Extra* extra);

/* A flat piece's (text, a menu, the HUD): how it is drawn. */
/* `vertices`: its first ones; `by_them`: whether the answer is theirs and not only the state's. */
ps2gpu::scene::Declined FlatOf(const ps2gpu::GsDrawState& state, const ps2gpu::GsVertex* vertices, std::size_t count, ps2gpu::scene::Flat* flat,
                                bool* by_them);

/* PS2HOST_OWN_RENDERER_DRAWS=<from>-<to>: only the meshes whose number - 0 to 65535, made of the key, the same in every run -
   is of those, the others left to the other renderer: to find, by halving, the one a difference comes from. */
bool Wanted(std::uint64_t mesh);

/* Counted, and said now and then (PS2HOST_OWN_RENDERER_LOG=1: each kind's first ones too). */
void Count(ps2gpu::scene::Declined why, const ps2gpu::GsDrawState& state);

}  // namespace ps2host::scene_own
