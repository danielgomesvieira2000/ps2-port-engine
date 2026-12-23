/*
 * What the renderer is asked to draw, counted (PS2HOST_RENDER_CENSUS=1): the
 * materials, the targets, the draws, what is bound and uploaded, by picture
 * and in all. For the plan of a renderer of the game's own (Outbreak File #2's
 * docs/native/RENDERER.md, 7.2). Off, a test of one bool a call; on, the
 * pictures are the same. The renderer's thread.
 */

#ifndef PS2GPU_RENDER_CENSUS_H
#define PS2GPU_RENDER_CENSUS_H

#include <cstdint>
#include <string>

namespace ps2gpu {
struct GsDrawState;

namespace render_census {

/* Who draws (GsDrawState::part): a native model's kind (1-63), or: */
enum Part : std::uint32_t { kPacket = 0, k2D = 100, kPass = 101, kNative = 102,
                          kSubmit = 120, kUploads = 121 };

enum Count { kPipelines, kDescriptors, kPushes, kPushBytes, kVertexBuffers, kIndexBuffers, kScissors, kViewports, kStates,
             kBarriers, kPassBegins, kDispatches, kImageCopies, kImageUploads, kReadBacks, kVkDraws,
             kRingBytes, kStagingBytes, kMeshes, kMeshBytes, kCounts };

bool On();
/* PS2HOST_RENDER_CENSUS=time: nothing counted, the CPU's time of each part's draws instead, in the bridge and in the
   renderer; the GPU profile's tags (PS2HOST_GPU_PROFILE) are the parts either way. */
bool Timing();
inline bool Any() { return On() || Timing(); }
enum Side { kBridge, kRenderer, kSides };
class Timed {
public:
    Timed(Side side, std::uint32_t part) : side_(side), part_(part), from_(Timing() ? Now() : 0) {}
    ~Timed() { if (from_) Spent(side_, part_, Now() - from_); }
    Timed(const Timed&) = delete;
    Timed& operator=(const Timed&) = delete;

private:
    static std::uint64_t Now();
    static void Spent(Side side, std::uint32_t part, std::uint64_t ns);
    Side side_;
    std::uint32_t part_;
    std::uint64_t from_;
};
void Add(Count what, std::uint64_t n = 1);

struct Draw {
    const GsDrawState* state;
    const void* mesh;                   /* null: triangles made on the CPU */
    std::uint32_t program, vertices, passes, scale;
    bool chosen;                        /* a mesh's triangles, chosen on the CPU */
    bool shader_blend, copies, enhanced;
    std::uint32_t width, height;        /* the texture's */
    std::uint32_t alpha_low, alpha_high;    /* the vertices' alpha (0x80 is 1); low > high: not known */
};
void Add(const Draw& draw);
/* A texture as it is uploaded: which alphas it has (0x80 is 1). A room's mesh: the least and most of its colours' alpha. */
void Texture(std::uint64_t key, const std::uint32_t* pixels, std::uint64_t count);
void Mesh(std::uint64_t key, const void* quads, std::uint64_t quad_count);
void MeshAlpha(std::uint64_t key, float factor, std::uint32_t* low, std::uint32_t* high);
/* The picture so far handed to the GPU: with nothing drawn since the last, no picture. */
void PictureEnds();
/* The lines "[render census] ..." of the run, "" when off. */
std::string Report();

}  // namespace render_census
}  // namespace ps2gpu

#endif
