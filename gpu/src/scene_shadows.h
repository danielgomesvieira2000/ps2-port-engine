#pragma once
/*
 * The shadows of a scene's figures (GsEffectId::kShadows; Outbreak's docs/design/RENDERER.md, section 23): what the own renderer
 * drew of them (SceneRenderer's casters) drawn once more as each one's light sees it, into a square of its own of one depth
 * image, and laid on the picture by its depth buffer (shaders/scene_shadows.comp).
 */

#include "gfx.h"
#include "scene_renderer.h"

#include <cstdint>
#include <vector>

namespace ps2gpu {

class SceneShadows {
public:
    explicit SceneShadows(gfx::Device& device) : g_(device) {}
    ~SceneShadows();
    bool Init(gfx::PipelineCache cache);
    /* The picture (its view in kStorage) and its depth (in kDepthSampled); the image pixels its viewport is wide and high, the
       game's pixels it has across them; the image pixels to be looked at. */
    struct Target {
        gfx::View colour = nullptr, depth = nullptr;
        float viewport[2] = {1, 1}, picture[2] = {1, 1};
        gfx::Rect area;
        std::uint32_t width = 0, height = 0;    // the images'
    };
    /* `strength`: 1 as the light says. `look`: a test's (scene_shadows.comp's depths.z). How many figures threw one. */
    std::size_t Record(gfx::Commands* cmd, const SceneRenderer::Casters& casters, const Target& target, float strength, float look, float now);
    void Say(const SceneRenderer::Casters& casters, bool depth) const;      // (a log's)

private:
    static constexpr std::uint32_t kAcross = 4, kSquare = 384, kSize = kAcross * kSquare;      // 16 figures
    static constexpr std::uint32_t kBytes = 1u << 20;
    struct Chunk {
        gfx::Buffer buffer = nullptr;
        std::uint8_t* mapped = nullptr;
        gfx::Set rows = nullptr;
    };
    struct Ring {
        gfx::SetPool pool = nullptr;        // the picture's sets
        std::uint32_t sets = 0;
        std::vector<Chunk> chunks;
        std::size_t chunk = 0;
        std::uint32_t used = 0;
        bool reset_pending = false;
    };
    static constexpr std::uint32_t kSets = 64;
    /* Where the light on a figure came from a moment ago, that a flickering lamp does not swing the shadow about: it follows. */
    struct Followed {
        float at[3], from[3], share;
        float when;
    };
    static constexpr float kTimeRound = 4096.0f;
    float now_ = 0;                 // seconds, going round
    std::vector<Followed> followed_;
    void Follow(const float at[3], float from[3], float* share);
    Chunk* Room(std::uint32_t bytes, std::uint32_t* at);

    gfx::Device& g_;
    bool ready_ = false, failed_ = false;
    gfx::Image image_ = nullptr;
    gfx::View view_ = nullptr;
    gfx::State state_ = gfx::State::kUndefined;
    gfx::Shader vertex_ = nullptr, pixel_ = nullptr, compute_ = nullptr;
    gfx::SetLayout rows_layout_ = nullptr, lay_layout_ = nullptr;
    gfx::PipelineLayout draw_layout_ = nullptr, lay_pipeline_layout_ = nullptr;
    gfx::Pipeline draw_ = nullptr, lay_ = nullptr;
    gfx::SetPool rows_pool_ = nullptr;
    gfx::Sampler nearest_ = nullptr;
    Ring rings_[gfx::Device::kSlots];
};

}  // namespace ps2gpu
