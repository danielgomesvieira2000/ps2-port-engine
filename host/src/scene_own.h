#pragma once
/*
 * The own renderer's side of the bridge (ps2gpu/scene.h): a native room draw -
 * its header's rows, the state the bridge made for it - said as a thing and a
 * material, once, here. Past this file nothing of the draw is the console's.
 *
 * PS2HOST_OWN_RENDERER=1 (or its parts by name: rooms): off unless asked.
 */

#include "ps2gpu/gs_renderer.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ps2host::scene_own {

enum Part : std::uint32_t { kRooms = 1 };
bool Asked(Part part);

/* A room's mesh (four quadwords a vertex; its first two vertices stand for the ones before it, and are empty) as the own
   renderer's. False: something in it that has no place there. */
struct MeshFacts {
    float colour_unit = 1.0f, alpha_unit = 1.0f;        // (Draw's)
    float most_alpha = -1.0f;                           // its vertices' largest; below 0: not one of the own renderer's
};
bool MeshOf(const std::uint32_t* quads, std::size_t quad_count, const std::uint32_t* indices, std::size_t index_count,
            std::vector<ps2gpu::scene::Vertex>* vertices, MeshFacts* facts);

/* `header`: as ps2gpu's room meshes take it (GsRenderer::DrawMesh). kNo: `draw` is the draw, but for its mesh. */
ps2gpu::scene::Declined DrawOf(const ps2gpu::GsDrawState& state, const float* header, const MeshFacts& mesh, ps2gpu::scene::Draw* draw);

/* PS2HOST_OWN_RENDERER_DRAWS=<from>-<to>: of a frame's draws only those, the others left to the other renderer - to find the
   one a difference comes from. */
bool Wanted(std::uint64_t frame);

/* Counted, and said now and then (PS2HOST_OWN_RENDERER_LOG=1: each kind's first ones too). */
void Count(ps2gpu::scene::Declined why, const ps2gpu::GsDrawState& state);

}  // namespace ps2host::scene_own
