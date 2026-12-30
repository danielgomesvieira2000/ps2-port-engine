#pragma once
/*
 * How a scene's figures move from one picture to the next (GsEffectId::kSceneBlur): what the own renderer drew of them
 * (SceneRenderer's casters) drawn once more, small, each place by its bones as they are and as they were in the last picture of
 * the same view; what comes of it is how far each pixel of them has moved, for effects.comp's PASS_MOTION.
 */

#include "gfx.h"
#include "scene_renderer.h"

#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

namespace ps2gpu {

class SceneMotion {
public:
    explicit SceneMotion(gfx::Device& device) : g_(device) {}
    ~SceneMotion();
    bool Init(gfx::PipelineCache cache);
    struct How {
        int view = 0;                       // whose picture (a split screen has more than one)
        bool cut = false;                   // nothing of the last picture counts
        bool whole = false;                 // a figure goes as one piece: its limbs' own movement is left out
        const float* back = nullptr;        // a place the camera sees, to where it was from the camera before: three rows of four, z ahead
        gfx::Rect area;                     // the picture's part, in pixels of it
        float viewport[2] = {1, 1};         // the pixels the whole picture is wide and high
    };
    /* The image (kStorage; four bytes a pixel, `div` pixels of the picture each way), or null: no figure, or nothing known of before. */
    gfx::View Record(gfx::Commands* cmd, const SceneRenderer::Casters& casters, const How& how, std::uint32_t div);
    gfx::View view() const { return view_; }
    void Forget();                          // (the device idle: another resolution)

private:
    static constexpr std::uint32_t kBytes = 1u << 20;
    struct Chunk {
        gfx::Buffer buffer = nullptr;
        std::uint8_t* mapped = nullptr;
        gfx::Set rows = nullptr;
    };
    struct Ring {
        std::vector<Chunk> chunks;
        std::size_t used = 0;
        bool reset_pending = false;
    };
    struct Mesh {
        gfx::Buffer buffer;
        std::int32_t base;
        std::uint32_t first, count, nth;    // (nth: the same mesh again, another figure's)
        bool operator<(const Mesh& o) const {
            return std::tie(buffer, base, first, count, nth) < std::tie(o.buffer, o.base, o.first, o.count, o.nth);
        }
    };
    struct Was {
        std::uint32_t row = 0, rows = 0;
        float middle[3] = {};
    };
    struct Before {
        std::map<Mesh, Was> meshes;
        std::vector<float> rows;
        float view[12] = {};
        bool known = false;
    };
    Chunk* Room();

    gfx::Device& g_;
    bool ready_ = false, failed_ = false;
    std::uint32_t wait_ = 0;                // (no memory for the images: so many pictures before they are asked for again)
    gfx::Shader vertex_ = nullptr, pixel_ = nullptr;
    gfx::SetLayout rows_layout_ = nullptr;
    gfx::PipelineLayout layout_ = nullptr;
    gfx::Pipeline draw_ = nullptr;
    gfx::SetPool pool_ = nullptr;
    gfx::Image image_ = nullptr, depth_ = nullptr;
    gfx::View view_ = nullptr, depth_view_ = nullptr;
    std::uint32_t w_ = 0, h_ = 0;
    gfx::State state_ = gfx::State::kUndefined, depth_state_ = gfx::State::kUndefined;
    Before before_[5];
    Ring rings_[gfx::Device::kSlots];
};

}  // namespace ps2gpu
