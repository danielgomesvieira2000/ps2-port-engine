/* The PC's effects on a game's picture: effects.h. */

#include "effects.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "effects_0.h"
#include "effects_1.h"
#include "effects_2.h"
#include "effects_3.h"
#include "effects_4.h"
#include "effects_5.h"
#include "effects_6.h"
#include "effects_7.h"
#include "effects_8.h"
#include "effects_9.h"
#include "effects_10.h"
#include "effects_11.h"
#include "effects_12.h"
#include "effects_13.h"
#include "effects_14.h"
#include "effects_15.h"
#include "effects_16.h"
#include "effects_17.h"
#include "effects_18.h"
#include "effects_19.h"
#include "effects_20.h"
#include "effects_21.h"
#include "effects_22.h"
#include "effects_23.h"
#include "effects_24.h"
#include "effects_25.h"
#include "effects_26.h"
#include "effects_27.h"
#include "effects_28.h"
#include "effects_29.h"
#include "effects_30.h"
#include "effects_31.h"

namespace ps2gpu {

namespace {

struct Code {
    const std::uint32_t* words;
    std::size_t bytes;
};

constexpr int kBloomLevels = 6;

}  // namespace

GsEffects::~GsEffects() {
    Forget();
    DestroyScratch(dummy_);
    DestroyScratch(dummy_mask_);
    DestroyScratch(scene_);
    for (int i = 0; i < kPasses; ++i) {
        g_.Destroy(pipelines_[i]);
        g_.Destroy(modules_[i]);
    }
    g_.Destroy(pipeline_layout_);
    g_.Destroy(layout_);
    g_.Destroy(pool_);
    g_.Destroy(linear_);
    g_.Destroy(nearest_);
}

bool GsEffects::Init(gfx::PipelineCache cache) {
    gfx::SetLayoutEntry b[7];
    for (std::uint32_t i = 0; i < 7; ++i)
        b[i] = {i, i < 2 ? gfx::Binding::kStorageImage : gfx::Binding::kSampledImage, gfx::kComputeStage};
    if (!(layout_ = g_.MakeSetLayout(b, 7))) return false;
    const gfx::PushRange push{gfx::kComputeStage, 0, sizeof(Push)};
    if (!(pipeline_layout_ = g_.MakePipelineLayout(&layout_, 1, &push, 1))) return false;
    const Code code[kPasses] = {
        {spirv_effects_0, sizeof spirv_effects_0}, {spirv_effects_1, sizeof spirv_effects_1},
        {spirv_effects_2, sizeof spirv_effects_2}, {spirv_effects_3, sizeof spirv_effects_3},
        {spirv_effects_4, sizeof spirv_effects_4}, {spirv_effects_5, sizeof spirv_effects_5},
        {spirv_effects_6, sizeof spirv_effects_6}, {spirv_effects_7, sizeof spirv_effects_7},
        {spirv_effects_8, sizeof spirv_effects_8}, {spirv_effects_9, sizeof spirv_effects_9},
        {spirv_effects_10, sizeof spirv_effects_10}, {spirv_effects_11, sizeof spirv_effects_11},
        {spirv_effects_12, sizeof spirv_effects_12}, {spirv_effects_13, sizeof spirv_effects_13},
        {spirv_effects_14, sizeof spirv_effects_14}, {spirv_effects_15, sizeof spirv_effects_15},
        {spirv_effects_16, sizeof spirv_effects_16}, {spirv_effects_17, sizeof spirv_effects_17},
        {spirv_effects_18, sizeof spirv_effects_18}, {spirv_effects_19, sizeof spirv_effects_19},
        {spirv_effects_20, sizeof spirv_effects_20}, {spirv_effects_21, sizeof spirv_effects_21},
        {spirv_effects_22, sizeof spirv_effects_22},
        {spirv_effects_23, sizeof spirv_effects_23},
        {spirv_effects_24, sizeof spirv_effects_24},
        {spirv_effects_25, sizeof spirv_effects_25},
        {spirv_effects_26, sizeof spirv_effects_26},
        {spirv_effects_27, sizeof spirv_effects_27},
        {spirv_effects_28, sizeof spirv_effects_28},
        {spirv_effects_29, sizeof spirv_effects_29},
        {spirv_effects_30, sizeof spirv_effects_30},
        {spirv_effects_31, sizeof spirv_effects_31},
    };
    for (int i = 0; i < kPasses; ++i) {
        if (!(modules_[i] = g_.MakeShader(code[i].words, code[i].bytes))) return false;
        if (!(pipelines_[i] = g_.MakeComputePipeline(modules_[i], pipeline_layout_, cache))) return false;
    }
    const gfx::SetPoolSize sizes[2] = {{gfx::Binding::kStorageImage, 2 * 1024}, {gfx::Binding::kSampledImage, 5 * 1024}};
    if (!(pool_ = g_.MakeSetPool(1024, sizes, 2, false))) return false;
    gfx::SamplerDesc sampler;
    sampler.linear = true;
    if (!(linear_ = g_.MakeSampler(sampler))) return false;
    sampler.linear = false;
    if (!(nearest_ = g_.MakeSampler(sampler))) return false;
    ready_ = true;
    return true;
}

bool GsEffects::MakeScratch(Scratch& s, std::uint32_t w, std::uint32_t h, gfx::Commands* cmd, gfx::Format format) {
    s = Scratch{};
    if (wait_ && std::max(w, h) > 1) return false;
    gfx::ImageDesc desc;
    desc.width = std::max(1u, w);
    desc.height = std::max(1u, h);
    desc.format = format;
    desc.use = format == gfx::Format::kRgba16Float ? gfx::kUseStorage | gfx::kUseSampled : gfx::kUseSampled;
    desc.alone = true;                      // (as long-lived as the resolution)
    // PS2HOST_EFFECT_IMAGES_NONE=n (a test): the first n of the views' images not made, as with the GPU's memory full.
    static int none = std::getenv("PS2HOST_EFFECT_IMAGES_NONE") ? std::atoi(std::getenv("PS2HOST_EFFECT_IMAGES_NONE")) : 0;
    const bool made = !(w > 192 && none > 0 && none--) && g_.MakeImage(desc, &s.image) == gfx::Made::kYes;
    if (!made || !(s.view = g_.MakeView(s.image, format, gfx::kColour, 1))) {
        g_.Destroy(s.image);
        s = Scratch{};
        wait_ = kWait;
        static int told = 0;
        if (told++ < 5) std::fprintf(stderr, "[ps2gpu] no memory for an effect's image (%u x %u): its effects left out for a while\n", desc.width, desc.height);
        return false;
    }
    s.w = desc.width, s.h = desc.height;
    // kStorage from the start, for good: written and read by the passes alike.
    cmd->Move(s.image, gfx::kColour, 1, gfx::State::kUndefined, gfx::State::kStorage, gfx::kComputeStage);
    return true;
}

void GsEffects::DestroyScratch(Scratch& s) {
    g_.Destroy(s.view);
    g_.Destroy(s.image);
    s = Scratch{};
}

void GsEffects::Forget() {
    for (auto& [key, set] : sets_) {
        DestroyScratch(set.full);
        DestroyScratch(set.half_a);
        DestroyScratch(set.half_b);
        DestroyScratch(set.kept);
        for (Scratch& s : set.down) DestroyScratch(s);
        for (Scratch& s : set.up) DestroyScratch(s);
    }
    sets_.clear();
    DestroyScratch(scene_);
    for (Scratch& s : wake_) DestroyScratch(s);
    DestroyScratch(bodies_image_);
    Renew();
}

void GsEffects::Renew() {
    descriptors_.clear();
    if (pool_) g_.ResetSetPool(pool_);
    made_ = 0;
}

void GsEffects::ForgetSize(std::uint32_t w, std::uint32_t h) {
    const auto found = sets_.find(std::uint64_t(w) << 32 | h);
    if (found == sets_.end()) return;
    const auto gone = [&](Scratch& s) {
        ForgetView(s.view);
        DestroyScratch(s);
    };
    Set& set = found->second;
    gone(set.full), gone(set.half_a), gone(set.half_b), gone(set.kept);
    for (Scratch& s : set.down) gone(s);
    for (Scratch& s : set.up) gone(s);
    sets_.erase(found);
}

void GsEffects::Stretch(gfx::Commands* cmd, gfx::View from, std::uint32_t from_w, std::uint32_t from_h, gfx::View to,
                        std::uint32_t w, std::uint32_t h, float sharpness) {
    if (!ready_ || !from || !to) return;
    if (!dummy_.image) MakeScratch(dummy_, 1, 1, cmd);
    if (!dummy_mask_.image) MakeScratch(dummy_mask_, 1, 1, cmd, gfx::Format::kR8Uint);
    if (!dummy_.view || !dummy_mask_.view) return;
    Target t;
    t.view = to;
    Push push{};
    push.rect[2] = std::int32_t(w), push.rect[3] = std::int32_t(h);
    push.size[0] = std::int32_t(from_w), push.size[1] = std::int32_t(from_h);
    push.p[0] = sharpness;
    Dispatch(cmd, kStretch, Descriptors(t, nullptr, from, nullptr), push, w, h);
}

void GsEffects::ForgetView(gfx::View view) {
    if (!view || descriptors_.empty()) return;
    for (auto at = descriptors_.begin(); at != descriptors_.end();) {
        if (std::find(at->first.begin(), at->first.end(), view) != at->first.end()) at = descriptors_.erase(at);
        else ++at;
    }
}

GsEffects::Set* GsEffects::SetFor(std::uint32_t w, std::uint32_t h, gfx::Commands* cmd) {
    const std::uint64_t key = std::uint64_t(w) << 32 | h;
    if (const auto found = sets_.find(key); found != sets_.end()) return &found->second;
    Set set;
    bool whole = MakeScratch(set.full, w, h, cmd);
    // The occlusion at half the view's pixels, a third from 4x up: about
    // the PS2's own count or more - it is soft, and at 4x it was the
    // effects' dearest (2 ms of 4.5 on an RTX 4070 laptop).
    set.ao_div = SceneBlurDiv(w);
    const std::uint32_t d = set.ao_div;
    for (Scratch* s : {&set.half_a, &set.half_b, &set.kept}) whole = whole && MakeScratch(*s, (w + d - 1) / d, (h + d - 1) / d, cmd);
    std::uint32_t lw = w, lh = h;
    for (int i = 0; whole && i < kBloomLevels && lw >= 8 && lh >= 8; ++i) {
        lw = (lw + 1) / 2;
        lh = (lh + 1) / 2;
        set.down.emplace_back();
        set.up.emplace_back();
        whole = MakeScratch(set.down.back(), lw, lh, cmd) && MakeScratch(set.up.back(), lw, lh, cmd);
    }
    if (whole) return &sets_.emplace(key, std::move(set)).first->second;
    // (all of them or none: those made are in the commands already)
    std::vector<Scratch> made{set.full, set.half_a, set.half_b, set.kept};
    made.insert(made.end(), set.down.begin(), set.down.end()), made.insert(made.end(), set.up.begin(), set.up.end());
    g_.AfterSubmit([this, made]() mutable { for (Scratch& s : made) DestroyScratch(s); });
    return nullptr;
}

gfx::Set GsEffects::Descriptors(const Target& t, gfx::View dst, gfx::View a, gfx::View b) {
    if (!dst) dst = dummy_.view;
    if (!a) a = dummy_.view;
    if (!b) b = dummy_.view;
    const gfx::View depth = t.depth_view ? t.depth_view : dummy_.view;
    const gfx::View mask = t.stencil_view ? t.stencil_view : dummy_mask_.view;
    const std::array<gfx::View, 6> key{t.view, dst, depth, a, b, mask};
    if (auto found = descriptors_.find(key); found != descriptors_.end()) return found->second;
    if (descriptors_.size() >= 1000) {          // (images come and go with the scale alone)
        descriptors_.clear();
        g_.ResetSetPool(pool_);
        made_ = 0;
    }
    const gfx::Set set = g_.MakeSet(pool_, layout_);
    if (!set) return nullptr;
    ++made_;
    const gfx::State kStorage = gfx::State::kStorage, kDepthSampled = gfx::State::kDepthSampled;
    const gfx::SetWrite writes[7] = {
        gfx::SetWrite::Storage(0, t.view),
        gfx::SetWrite::Storage(1, dst),
        gfx::SetWrite::Sampled(2, linear_, t.view, kStorage),
        gfx::SetWrite::Sampled(3, nearest_, depth, t.depth_view ? kDepthSampled : kStorage),
        gfx::SetWrite::Sampled(4, linear_, a, kStorage),
        gfx::SetWrite::Sampled(5, linear_, b, kStorage),
        gfx::SetWrite::Sampled(6, nearest_, mask, t.stencil_view ? kDepthSampled : kStorage),
    };
    g_.WriteSet(set, writes, 7);
    descriptors_.emplace(key, set);
    return set;
}

void GsEffects::Barrier(gfx::Commands* cmd) {
    cmd->Barrier(gfx::Scope::kCompute, gfx::Scope::kCompute);
}

void GsEffects::Dispatch(gfx::Commands* cmd, Pass pass, gfx::Set set, const Push& push, std::uint32_t w,
                         std::uint32_t h) {
    if (!set || !w || !h) return;
    cmd->BindPipeline(gfx::Point::kCompute, pipelines_[pass]);
    cmd->BindSets(gfx::Point::kCompute, pipeline_layout_, 0, 1, &set);
    cmd->Push(pipeline_layout_, gfx::kComputeStage, 0, sizeof push, &push);
    cmd->Dispatch((w + 7) / 8, (h + 7) / 8, 1);
}

/* The beams of the room's strongest few in view, one lamp's laid on the others' (two images in turn), then all of them on the picture. */
void GsEffects::Beams(gfx::Commands* cmd, const Target& t, const scene::RoomLight& room, std::uint32_t w, std::uint32_t h, Push push) {
    const bool fine = push.p[21] > 0.5f;
    const std::size_t most = 10;                                        // (the same coarse or fine: none may come and go with the setting)
    float c[3][3], from[3] = {push.p[10], push.p[11], push.p[12]};      // across, up, behind: the camera's in the world
    std::copy(push.p + 4, push.p + 10, &c[0][0]);
    for (int l = 0; l < 3; ++l) c[2][l] = c[0][(l + 1) % 3] * c[1][(l + 2) % 3] - c[0][(l + 2) % 3] * c[1][(l + 1) % 3];
    const float map[4] = {push.p[13], push.p[14], push.p[15], push.p[16]};
    struct Beam { float p[13], score, across[3]; int who = 0, many = 0; const scene::RoomLight::Cut* cut = nullptr; };
    std::vector<Beam> beams;
    for (const scene::RoomLight::Lamp& lamp : room.lamps) {
        const float bright = std::max({lamp.beam[0], lamp.beam[1], lamp.beam[2]}) * room.come;
        if (bright < 0.004f) continue;
        Beam b{};
        float facing[3], across[3];
        lamp.BeamWay(facing, across);
        for (int r = 0; r < 3; ++r) {
            b.p[r] = from[r];
            for (int l = 0; l < 3; ++l) b.p[r] += c[r][l] * lamp.place[l], b.p[3 + r] += c[r][l] * facing[l], b.across[r] += c[r][l] * across[l];
        }
        b.p[2] = -b.p[2], b.p[5] = -b.p[5], b.across[2] = -b.across[2];                             // (ahead of the camera, as ViewPos has it)
        b.p[6] = lamp.BeamLong();                  // how long,
        b.p[7] = lamp.kBeamWider;                                                 // how much wider a unit,
        b.p[8] = lamp.BeamWide();                             // and how wide at the lamp
        for (int l = 0; l < 3; ++l) b.p[9 + l] = lamp.beam[l] * room.come;
        // (its middle: behind the camera, or far to a side, it cannot be seen)
        const float z = b.p[2] + b.p[5] * b.p[6] * 0.5f, round = b.p[6] * 0.7f + b.p[8];
        if (z < -round) continue;
        const float x = b.p[0] + b.p[3] * b.p[6] * 0.5f, y = b.p[1] + b.p[4] * b.p[6] * 0.5f;
        if (std::fabs(x) - round * 1.5f > std::max(z + round, 0.0f) * map[2] || std::fabs(y) - round * 1.5f > std::max(z + round, 0.0f) * map[3]) continue;
        b.score = bright / (200.0f + std::sqrt(x * x + y * y + z * z));
        if (room.cuts && lamp.cut >= 0 && std::size_t(lamp.cut) < room.cuts->size()) b.cut = &(*room.cuts)[std::size_t(lamp.cut)];
        beams.push_back(b);
    }
    if (beams.empty()) return;
    std::sort(beams.begin(), beams.end(), [](const Beam& x, const Beam& y) { return x.score > y.score; });
    if (beams.size() > most) beams.resize(most);
    Set* const whole = SetFor(w, h, cmd);
    if (!whole || whole->down.size() < 2) return;
    Set& set = *whole;
    const Scratch* images[2] = {fine ? &set.half_a : &set.down[1], fine ? &set.half_b : &set.up[1]};
    const std::uint32_t div = fine ? set.ao_div : 4;
    std::copy(map, map + 4, push.p);
    push.size[0] = std::int32_t(images[0]->w), push.size[1] = std::int32_t(images[0]->h), push.size[3] = std::int32_t(div);
    // Who stands in them: up to four a beam, their places told by an image.
    std::vector<SceneShadows::Body> all = std::move(bodies_);
    bodies_.clear();
    if (all.size() > 8) all.resize(8);                                  // (the nearest first)
    for (SceneShadows::Body& one : all) one.feet[2] = -one.feet[2], one.head[2] = -one.head[2];
    bool any = false;
    for (Beam& b : beams)
        for (std::size_t i = 0; i < all.size() && b.many < 4; ++i) {
            float at[3], along = 0, off = 0, tall = 0;
            for (int l = 0; l < 3; ++l) at[l] = (all[i].feet[l] + all[i].head[l]) * 0.5f - b.p[l], along += at[l] * b.p[3 + l], tall = std::max(tall, std::fabs(all[i].head[l] - all[i].feet[l]));
            for (int l = 0; l < 3; ++l) off += (at[l] - b.p[3 + l] * along) * (at[l] - b.p[3 + l] * along);
            if (along < -tall || along > b.p[6] + tall || std::sqrt(off) > b.p[8] + b.p[7] * std::max(along + tall * 0.5f, 0.0f) + tall * 0.5f + 25.0f) continue;
            b.who |= int(i) << (3 * b.many++), any = true;
        }
    // (its first row the bodies, then a row a beam: where its rays end)
    const bool cut = std::any_of(beams.begin(), beams.end(), [](const Beam& b) { return b.cut; });
    if (any || cut) {
        if (!bodies_image_.image && !MakeScratch(bodies_image_, 17, std::uint32_t(most) + 1, cmd)) return;
        Barrier(cmd);
    }
    for (std::size_t n = 0; n < beams.size(); ++n) {
        if (!beams[n].cut) continue;
        Push put = push;
        put.size[0] = 17, put.size[1] = std::int32_t(n) + 1;
        static_assert(sizeof(scene::RoomLight::Cut) == 16 * sizeof(float));
        scene::RoomLight::Cut rays = *beams[n].cut;
        for (std::size_t i = 3; i < rays.size(); i += 4) rays[i] = std::uint8_t(rays[i] & 0xFE);      // (as numbers go: none of them is "no number")
        std::memcpy(put.p, rays.data(), sizeof rays);
        std::copy_n(beams[n].across, 3, put.p + 16);
        put.p[20] = -1;
        Dispatch(cmd, kBeamBodies, Descriptors(t, bodies_image_.view, nullptr, nullptr), put, 17, std::uint32_t(n) + 2);
    }
    if (any) {
        Push put = push;
        put.size[0] = 17, put.size[1] = 0;
        for (std::size_t first = 0; first < all.size() * 2; first += 5) {
            const std::size_t many = std::min<std::size_t>(5, all.size() * 2 - first);
            for (std::size_t i = 0; i < many; ++i) {
                const SceneShadows::Body& one = all[(first + i) / 2];
                std::copy_n((first + i) & 1 ? one.head : one.feet, 3, put.p + 4 * i), put.p[4 * i + 3] = 0;
            }
            put.p[20] = float(first), put.p[21] = float(many);
            Dispatch(cmd, kBeamBodies, Descriptors(t, bodies_image_.view, nullptr, nullptr), put, 8, 1);
        }
    }
    for (std::size_t n = 0; n < beams.size(); ++n) {
        push.p[18] = float(beams[n].many) + (beams[n].cut ? 8.0f * float(n + 1) : 0.0f), push.p[19] = float(beams[n].who);
        std::copy(beams[n].p, beams[n].p + 13, push.p + 4);
        push.p[17] = n ? 1.0f : 0.0f;                                   // (the first: nothing under it)
        Barrier(cmd);
        Dispatch(cmd, kBeam, Descriptors(t, images[n & 1]->view, n ? images[(n - 1) & 1]->view : nullptr, beams[n].many || beams[n].cut ? bodies_image_.view : nullptr), push, images[0]->w, images[0]->h);
    }
    push.size[0] = std::int32_t(w), push.size[1] = std::int32_t(h);
    Barrier(cmd);
    Dispatch(cmd, kBeamApply, Descriptors(t, nullptr, images[(beams.size() - 1) & 1]->view, nullptr), push, w, h);
}

void GsEffects::Record(gfx::Commands* cmd, const GsEffect& e, const Target& t, const scene::RoomLight* room, gfx::View motion) {
    if (!ready_ || !t.view) return;
    if (!dummy_.image) MakeScratch(dummy_, 1, 1, cmd);
    if (!dummy_mask_.image) MakeScratch(dummy_mask_, 1, 1, cmd, gfx::Format::kR8Uint);
    if (!dummy_.view || !dummy_mask_.view) return;
    // (each effect a frame - the noise turned for each - but the reflections:
    // turned on, they would change the blur's and the occlusion's noise)
    if (e.id != GsEffectId::kReflections) ++frame_;
    if (wait_) --wait_;
    const std::uint32_t k = t.scale;
    std::uint32_t x0 = std::min(std::uint32_t(std::max(e.x0, 0)) * k, t.pw);
    std::uint32_t y0 = std::min(std::uint32_t(std::max(e.y0, 0)) * k, t.ph);
    std::uint32_t x1 = std::min(std::uint32_t(std::max(e.x1, 0)) * k, t.pw);
    std::uint32_t y1 = std::min(std::uint32_t(std::max(e.y1, 0)) * k, t.ph);
    if (t.area.extent.width) {
        x0 = std::uint32_t(t.area.offset.x), y0 = std::uint32_t(t.area.offset.y);
        x1 = std::min(x0 + t.area.extent.width, t.pw), y1 = std::min(y0 + t.area.extent.height, t.ph);
    }
    if (x1 <= x0 || y1 <= y0) return;
    const std::uint32_t w = x1 - x0, h = y1 - y0;
    Push push{};
    push.rect[0] = std::int32_t(x0);
    push.rect[1] = std::int32_t(y0);
    push.rect[2] = std::int32_t(x1);
    push.rect[3] = std::int32_t(y1);
    push.size[0] = std::int32_t(w);
    push.size[1] = std::int32_t(h);
    push.size[2] = std::int32_t(frame_);
    push.size[3] = std::int32_t(k);
    std::memcpy(push.p, e.params, sizeof push.p);
    // What the game drew before, finished (the target was handed over in
    // kStorage by a barrier of its own).
    switch (e.id) {
        case GsEffectId::kTint:
            Dispatch(cmd, kTint, Descriptors(t, nullptr, nullptr, nullptr), push, w, h);
            break;
        case GsEffectId::kOcclusion: {
            if (!t.depth_view) return;
            Set* const whole = SetFor(w, h, cmd);
            if (!whole) return;
            Set& set = *whole;
            const std::uint32_t hw = set.half_a.w, hh = set.half_a.h;
            push.size[0] = std::int32_t(hw);
            push.size[1] = std::int32_t(hh);
            push.size[3] = std::int32_t(set.ao_div);       // (its passes: the occlusion's divisor)
            // Its distances first, one a pixel of its own (half_b), read by
            // its samples: the full depth buffer's scattered reads were a
            // fifth of its time at 3x (0.9 ms a picture -> 0.75 in the
            // explosion; the rest its own arithmetic, the sun's 0.17).
            // (kept, but p15 under 0: that one is for what was drawn since)
            const bool since = push.p[15] < 0.0f;
            if (since && !set.kept_now) return;
            const gfx::View distances = since ? set.half_b.view : set.kept.view;
            set.kept_now = !since;
            Barrier(cmd);
            Dispatch(cmd, kAoDepth, Descriptors(t, distances, nullptr, nullptr), push, hw, hh);
            Barrier(cmd);
            Dispatch(cmd, kAo, Descriptors(t, set.half_a.view, distances, since ? set.kept.view : nullptr), push, hw, hh);
            Barrier(cmd);
            Dispatch(cmd, kAoBlurX, Descriptors(t, set.half_b.view, set.half_a.view, nullptr), push, hw, hh);
            Barrier(cmd);
            Dispatch(cmd, kAoBlurY, Descriptors(t, set.half_a.view, set.half_b.view, nullptr), push, hw, hh);
            Barrier(cmd);
            push.size[0] = std::int32_t(w);
            push.size[1] = std::int32_t(h);
            Dispatch(cmd, kAoApply, Descriptors(t, nullptr, set.half_a.view, nullptr), push, w, h);
            break;
        }
        case GsEffectId::kMotionBlur: {
            if (!t.depth_view) return;
            Set* const whole = SetFor(w, h, cmd);
            if (!whole) return;
            Set& set = *whole;
            Dispatch(cmd, kBlur, Descriptors(t, set.full.view, nullptr, nullptr), push, w, h);
            Barrier(cmd);
            Dispatch(cmd, kCopy, Descriptors(t, nullptr, set.full.view, nullptr), push, w, h);
            break;
        }
        case GsEffectId::kBloom: {
            Set* const whole = SetFor(w, h, cmd);
            if (!whole) return;
            Set& set = *whole;
            const std::size_t n = set.down.size();
            if (!n) return;
            for (std::size_t i = 0; i < n; ++i) {
                push.size[0] = std::int32_t(set.down[i].w);
                push.size[1] = std::int32_t(set.down[i].h);
                push.p[10] = i == 0 ? 1.0f : 0.0f;
                Dispatch(cmd, kBloomDown, Descriptors(t, set.down[i].view, i ? set.down[i - 1].view : nullptr, nullptr),
                         push, set.down[i].w, set.down[i].h);
                Barrier(cmd);
            }
            push.p[11] = 1.0f;
            for (std::size_t i = n - 1; i-- > 0;) {
                const gfx::View below = i == n - 2 ? set.down[n - 1].view : set.up[i + 1].view;
                push.size[0] = std::int32_t(set.up[i].w);
                push.size[1] = std::int32_t(set.up[i].h);
                Dispatch(cmd, kBloomUp, Descriptors(t, set.up[i].view, below, set.down[i].view), push, set.up[i].w,
                         set.up[i].h);
                Barrier(cmd);
            }
            push.size[0] = std::int32_t(w);
            push.size[1] = std::int32_t(h);
            const gfx::View top = n > 1 ? set.up[0].view : set.down[0].view;
            // (sharpening, p17, or debanding, p18: into the scratch, then copied back)
            const bool sharpen = push.p[17] > 0.0f || push.p[18] > 0.0f;
            Dispatch(cmd, kBloomApply, Descriptors(t, sharpen ? set.full.view : nullptr, top, nullptr), push, w, h);
            if (sharpen) {
                Barrier(cmd);
                Dispatch(cmd, kCopy, Descriptors(t, nullptr, set.full.view, nullptr), push, w, h);
            }
            break;
        }
        case GsEffectId::kGrade:
            if (Set* const whole = push.p[17] > 0.0f || push.p[18] > 0.0f ? SetFor(w, h, cmd) : nullptr) {
                Set& set = *whole;
                Dispatch(cmd, kGrade, Descriptors(t, set.full.view, nullptr, nullptr), push, w, h);
                Barrier(cmd);
                Dispatch(cmd, kCopy, Descriptors(t, nullptr, set.full.view, nullptr), push, w, h);
            } else {
                push.p[17] = push.p[18] = 0.0f;         // (no image to do these two by: the rest of the grade all the same)
                Dispatch(cmd, kGrade, Descriptors(t, nullptr, nullptr, nullptr), push, w, h);
            }
            break;
        case GsEffectId::kDepthOfField: {
            if (!t.depth_view) return;
            Set* const whole = SetFor(w, h, cmd);
            if (!whole) return;
            Set& set = *whole;
            Dispatch(cmd, kDof, Descriptors(t, set.full.view, nullptr, nullptr), push, w, h);
            Barrier(cmd);
            Dispatch(cmd, kCopy, Descriptors(t, nullptr, set.full.view, nullptr), push, w, h);
            break;
        }
        case GsEffectId::kReflections: {
            if (!t.depth_view) return;
            Set* const whole = SetFor(w, h, cmd);
            if (!whole) return;
            Set& set = *whole;
            Barrier(cmd);       // (the occlusion's images, used just before)
            push.p[15] = float(k);      // (the target's scale: the normal's footprint)
            // p16: traced at the full resolution (HIGH), else the occlusion's (LOW)
            const bool full = push.p[16] > 0.0f;
            const Scratch& into = full ? set.full : set.half_a;
            push.size[0] = std::int32_t(into.w);
            push.size[1] = std::int32_t(into.h);
            push.size[3] = full ? 1 : std::int32_t(set.ao_div);
            Dispatch(cmd, kSsr, Descriptors(t, into.view, nullptr, nullptr), push, into.w, into.h);
            Barrier(cmd);
            push.size[0] = std::int32_t(w);
            push.size[1] = std::int32_t(h);
            Dispatch(cmd, kSsrApply, Descriptors(t, nullptr, into.view, nullptr), push, w, h);
            break;
        }
        case GsEffectId::kBeams:
            if (t.depth_view && room) Beams(cmd, t, *room, w, h, push);
            break;
        case GsEffectId::kFlares: {
            Set* const whole = SetFor(w, h, cmd);
            if (!whole) return;
            Set& set = *whole;
            if (!t.depth_view || flares_.empty() || set.down.size() < 3) break;
            const Scratch &rows = set.down[2], &small = set.half_a;
            std::memcpy(push.p, flares_[0].params, sizeof push.p);
            for (std::size_t n = 0; n < flares_.size(); ++n) {
                std::memcpy(push.p, flares_[n].params, sizeof push.p);
                push.p[21] = float(n);
                if (!n) Barrier(cmd);
                Dispatch(cmd, kFlareLamp, Descriptors(t, rows.view, nullptr, nullptr), push, 1, 1);
            }
            push.p[21] = float(flares_.size());
            push.size[0] = std::int32_t(small.w), push.size[1] = std::int32_t(small.h), push.size[3] = std::int32_t(set.ao_div);
            Barrier(cmd);
            Dispatch(cmd, kFlare, Descriptors(t, small.view, rows.view, nullptr), push, small.w, small.h);
            Barrier(cmd);
            Dispatch(cmd, kFlareApply, Descriptors(t, nullptr, small.view, nullptr), push, w, h);
            flares_.clear();
            break;
        }
        case GsEffectId::kSceneBlur: {
            Set* const whole = SetFor(w, h, cmd);
            if (!whole) return;
            Set& set = *whole;
            if (!t.depth_view || !(push.p[16] > 0.0f)) break;
            // (the squares the farthest movement is looked for in: as large as half of the most there is)
            std::size_t level = 3;
            while (level < 6 && float(1u << level) < 0.5f * push.p[17] * float(h)) ++level;
            if (set.down.size() < level) break;
            const Scratch &moved = set.half_a, &tile = set.down[level - 1], &near_ = set.up[level - 1];
            push.size[0] = std::int32_t(moved.w), push.size[1] = std::int32_t(moved.h), push.size[3] = std::int32_t(set.ao_div);
            push.p[18] = motion ? 1.0f : 0.0f;
            Barrier(cmd);
            Dispatch(cmd, kMotion, Descriptors(t, moved.view, motion, nullptr), push, moved.w, moved.h);
            push.p[18] = float(1u << level);
            push.size[0] = std::int32_t(tile.w), push.size[1] = std::int32_t(tile.h);
            Barrier(cmd);
            Dispatch(cmd, kMotionTile, Descriptors(t, tile.view, moved.view, nullptr), push, tile.w, tile.h);
            Barrier(cmd);
            Dispatch(cmd, kMotionNear, Descriptors(t, near_.view, tile.view, nullptr), push, tile.w, tile.h);
            Barrier(cmd);
            Dispatch(cmd, kSceneBlur, Descriptors(t, set.full.view, moved.view, near_.view), push, w, h);
            Barrier(cmd);
            Dispatch(cmd, kCopy, Descriptors(t, nullptr, set.full.view, nullptr), push, w, h);
            break;
        }
        case GsEffectId::kGroundFog: {
            if (!t.depth_view) return;
            Set* const whole = SetFor(w, h, cmd);
            if (!whole) return;
            Set& set = *whole;
            if (set.down.size() < 4) return;
            const bool fine = push.p[21] > 0.5f;
            const Scratch &small = set.down[3], &soft = set.up[3], &fog = fine ? set.half_a : set.down[1];
            const auto pass = [&](Pass which, const Scratch* to, std::uint32_t div, gfx::View a, gfx::View b) {
                const std::uint32_t tw = to ? to->w : w, th = to ? to->h : h;
                push.size[0] = std::int32_t(tw), push.size[1] = std::int32_t(th), push.size[3] = std::int32_t(div);
                Barrier(cmd);
                Dispatch(cmd, which, Descriptors(t, to ? to->view : nullptr, a, b), push, tw, th);
            };
            const std::uint32_t div = fine ? set.ao_div : 4;
            pass(kFogLight, &small, 16, nullptr, nullptr);              // how light it is, roughly,
            pass(kFogLightBlur, &soft, 16, small.view, nullptr);        // and softly
            gfx::View wake = nullptr;
            for (std::size_t n = 0; n < wakes_.size(); ++n) {
                constexpr std::uint32_t kCells = 192;
                for (Scratch& s : wake_)
                    if (!s.image) MakeScratch(s, kCells, kCells, cmd);
                if (!wake_[0].view || !wake_[1].view) break;
                Push stamp = push;
                stamp.size[0] = stamp.size[1] = std::int32_t(kCells);
                std::memcpy(stamp.p, wakes_[n].params, sizeof stamp.p);
                stamp.p[21] = n ? 0.0f : 1.0f;
                Barrier(cmd);
                Dispatch(cmd, kFogWake, Descriptors(t, wake_[n & 1].view, wake, nullptr), stamp, kCells, kCells);
                wake = wake_[n & 1].view;
            }
            wakes_.clear();
            push.size[2] = wake ? 1 : 0;
            pass(kFog, &fog, div, wake, nullptr);
            pass(kFogApply, nullptr, div, fog.view, soft.view);
            break;
        }
        case GsEffectId::kSceneDepth:
            if (!t.depth_view) return;
            if (scene_.w < t.pw || scene_.h < t.ph) {
                // (it only grows: the world's part of a picture has a size of its own, another every few seconds)
                const std::uint32_t wide = std::max(scene_.w, t.pw), high = std::max(scene_.h, t.ph);
                if (scene_.view) {
                    ForgetView(scene_.view);
                    g_.AfterSubmit([this, old = scene_]() mutable { DestroyScratch(old); });
                }
                scene_ = Scratch{};
                ++scene_made_;
                if (!MakeScratch(scene_, wide, high, cmd)) return;
            }
            Dispatch(cmd, kSceneDepth, Descriptors(t, scene_.view, nullptr, nullptr), push, w, h);
            break;
    }
}

}  // namespace ps2gpu
