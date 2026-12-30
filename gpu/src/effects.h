/* The PC's effects on a game's picture (GsRenderer::RunEffect): compute
   passes (shaders/effects.comp) on a target and its depth buffer, with
   scratch images of their own - ambient occlusion, a camera's motion blur, a
   glow, a grade. For gs_renderer.cpp, which hands over the images in the
   layouts named. */
#ifndef PS2GPU_EFFECTS_H
#define PS2GPU_EFFECTS_H

#include <array>
#include <cstdint>
#include <map>
#include <vector>

#include "scene_shadows.h"
#include "gfx.h"
#include "ps2gpu/gs_renderer.h"
#include "ps2gpu/scene.h"

namespace ps2gpu {

class GsEffects {
public:
    explicit GsEffects(gfx::Device& gpu) : g_(gpu) {}
    ~GsEffects();
    bool Init(gfx::PipelineCache cache);
    bool ready() const { return ready_; }
    /* The target (`view` a storage-capable RGBA8 view, in kStorage) and its
       depth buffer (`depth_view` its depth alone, in
       kDepthSampled; null for none), each `scale` image
       pixels to a GS pixel; the effect's rectangle in GS pixels. */
    struct Target {
        gfx::View view = nullptr;
        std::uint32_t pw = 0, ph = 0, scale = 1;
        gfx::View depth_view = nullptr;
        gfx::View stencil_view = nullptr;    // the depth buffer's stencil (bit 2: paint)
        gfx::Rect area{};                    // the effect's rectangle in image pixels, of a target with a size of its own
    };
    /* A lamp's flare for the next kFlares (GsEffectId::kFlares' with params[21] not below 0). */
    void Flare(const GsEffect& e) {
        if (e.params[21] < 0.5f) flares_.clear();
        if (flares_.size() < 8) flares_.push_back(e);
    }
    /* Who walked through the next kGroundFog (GsEffectId::kFogWake). */
    void Wake(const GsEffect& e) {
        if (e.params[21] != 0.0f) wakes_.clear();
        if (wakes_.size() < 12) wakes_.push_back(e);
    }
    /* Who stands in the next kBeams (SceneShadows': only with the shadows of the figures on), or null. */
    void Bodies(const std::vector<SceneShadows::Body>* bodies) { bodies_ = bodies ? *bodies : std::vector<SceneShadows::Body>{}; }
    /* `room`: kBeams' lamps. `motion`: kSceneBlur's figures (scene_motion.h), at SceneBlurDiv's size, or null. */
    void Record(gfx::Commands* cmd, const GsEffect& effect, const Target& target, const scene::RoomLight* room = nullptr, gfx::View motion = nullptr);
    static std::uint32_t SceneBlurDiv(std::uint32_t w) { return w >= 4u * 640u ? 3u : 2u; }     // (as SetFor)
    /* The first from_w by from_h pixels of `from` stretched over the first w by h of `to` (GsRenderer::EndWorld); both in
       kStorage, storage-capable. */
    void Stretch(gfx::Commands* cmd, gfx::View from, std::uint32_t from_w, std::uint32_t from_h, gfx::View to,
                 std::uint32_t w, std::uint32_t h, float sharpness);
    /* The scratch images of a view of this size: gone (the work that used them done). */
    void ForgetSize(std::uint32_t w, std::uint32_t h);
    /* Descriptor sets are made as images come and are not given back one by one: true, they are nearly used up, and Renew -
       the device idle - makes room. */
    bool Full() const { return made_ >= 960; }
    void Renew();
    /* Drops every scratch image and descriptor set (the device idle: a new
       internal resolution). */
    void Forget();
    /* An image view going: the descriptor sets naming it with it. */
    void ForgetView(gfx::View view);
    /* The scene's depth the last kSceneDepth saved (kStorage, pixel for pixel the
       target's, or larger), or null; and which one it is, counted: another count, another image. */
    gfx::View SceneDepth() const { return scene_.view; }
    std::uint32_t SceneDepthMade() const { return scene_made_; }

private:
    struct Scratch {
        gfx::Image image = nullptr;
        gfx::View view = nullptr;
        std::uint32_t w = 0, h = 0;
    };
    /* A view's scratch images, by its size in image pixels. */
    struct Set {
        Scratch full, half_a, half_b;      // half_*: the occlusion's, 1/ao_div of the view
        Scratch kept;                       // ...and its distances, kept for what is drawn after (kept_now)
        bool kept_now = false;
        std::uint32_t ao_div = 2;
        std::vector<Scratch> down, up;      // the glow's chain
    };
    enum Pass { kTint, kAo, kAoBlurX, kAoBlurY, kAoApply, kBlur, kCopy, kBloomDown, kBloomUp, kBloomApply, kGrade,
                kSceneDepth, kDof, kSsr, kSsrApply, kAoDepth, kStretch, kFogLight, kFogLightBlur, kFog, kFogApply, kBeam, kBeamApply,
                kFlareLamp, kFlare, kFlareApply, kMotion, kMotionTile, kMotionNear, kSceneBlur, kFogWake, kBeamBodies, kPasses };
    struct Push {
        std::int32_t rect[4];
        std::int32_t size[4];
        float p[22];
    };
    static_assert(sizeof(Push) <= 128, "push constants");

    /* False: no memory, `s` empty; then no other is tried for the next kWait effects. */
    bool MakeScratch(Scratch& s, std::uint32_t w, std::uint32_t h, gfx::Commands* cmd,
                     gfx::Format format = gfx::Format::kRgba16Float);
    void DestroyScratch(Scratch& s);
    void Beams(gfx::Commands* cmd, const Target& t, const scene::RoomLight& room, std::uint32_t w, std::uint32_t h, Push push);
    /* The view's images, all of them; null: there is no memory for them. */
    Set* SetFor(std::uint32_t w, std::uint32_t h, gfx::Commands* cmd);
    gfx::Set Descriptors(const Target& t, gfx::View dst, gfx::View a, gfx::View b);
    void Dispatch(gfx::Commands* cmd, Pass pass, gfx::Set set, const Push& push, std::uint32_t w,
                  std::uint32_t h);
    static void Barrier(gfx::Commands* cmd);

    gfx::Device& g_;
    bool ready_ = false;
    gfx::SetLayout layout_ = nullptr;
    gfx::PipelineLayout pipeline_layout_ = nullptr;
    gfx::Pipeline pipelines_[kPasses] = {};
    gfx::Shader modules_[kPasses] = {};
    gfx::SetPool pool_ = nullptr;
    gfx::Sampler linear_ = nullptr, nearest_ = nullptr;
    Scratch dummy_;                         // what a pass does not use is bound to
    std::vector<SceneShadows::Body> bodies_;
    Scratch bodies_image_;                  // ...two texels each: feet, head, as ViewPos has them
    std::vector<GsEffect> wakes_;           // (Wake)
    Scratch wake_[2];                       // ...the floor around the camera with them on it
    Scratch dummy_mask_;                    // ...the stencil's binding, without one (R8_UINT)
    Scratch scene_;                         // the scene's depth (SceneDepth)
    std::uint32_t scene_made_ = 0;
    std::map<std::uint64_t, Set> sets_;     // by w << 32 | h
    std::map<std::array<gfx::View, 6>, gfx::Set> descriptors_;
    std::uint32_t made_ = 0;                // descriptor sets of the pool's 1024
    std::uint32_t frame_ = 0;
    static constexpr std::uint32_t kWait = 600;     // (some seconds of pictures)
    std::uint32_t wait_ = 0;
    std::vector<GsEffect> flares_;
};

}  // namespace ps2gpu

#endif  /* PS2GPU_EFFECTS_H */
