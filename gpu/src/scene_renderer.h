#pragma once
/*
 * The own renderer (Outbreak's docs/design/RENDERER.md, section 22): a game's
 * scene drawn from ps2gpu/scene.h's things and materials, on gfx.h alone -
 * nothing of the console's graphics chip in it.
 *
 * Meshes stand in vertex and index buffers of many. A picture's things and
 * draws are two arrays the shaders read; a draw's number comes with it as an
 * instance's, so what changes between two draws is at most the image and the
 * pipeline - and pipelines are few: a blend, holes or none, a pack's detail or
 * none, all known and made at the start.
 *
 * It draws into a pass that is open (Record): whose, it does not ask. While
 * another renderer shares the picture that one opens it, and draws are handed
 * over in the game's order.
 */

#include "gfx.h"
#include "ps2gpu/scene.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ps2gpu {

/* Pipelines asked for at a start and those of them made (PipelineWarmProgress). */
extern std::atomic<std::size_t> g_scene_pipelines_made, g_scene_pipelines_asked, g_scene_pipelines_done;     // (waited for: made, asked; and all that were made)

class SceneRenderer {
public:
    /* `images`: the layout of an image's set - binding 0, sampled in the fragment stage. */
    SceneRenderer(gfx::Device& device, gfx::SetLayout images) : g_(device), images_(images) {}
    ~SceneRenderer();                       // (the GPU done with all)
    /* False: this device cannot draw so. `cache` may be null; it outlives this. */
    bool Init(gfx::PipelineCache cache, gfx::Set blank);
    /* The pipelines for a pass of so many samples, made from now on; those of another number go (the GPU idle). */
    void SetSamples(std::uint32_t samples);

    /* A mesh of these triangles, under its key for good; the same key again: nothing. */
    void UploadMesh(std::uint64_t key, const scene::Vertex* vertices, std::size_t count, const std::uint32_t* indices,
                    std::size_t index_count);
    void UploadMesh(std::uint64_t key, const scene::FigureVertex* vertices, std::size_t count, const std::uint32_t* indices,
                    std::size_t index_count);
    void ReleaseMesh(std::uint64_t key);
    bool HasMesh(std::uint64_t key) const { return meshes_.count(key) != 0; }

    /* What a draw is sampled from: the image's set (its sampler with it), its size in the game's texels, the alpha of
       it that is opaque, a pack's detail or null. */
    struct Images {
        gfx::Set image = nullptr, detail = nullptr;
        gfx::Set under = nullptr;           // the picture as it is before the draw, for one that reads it (scene::Reads)
        gfx::Set behind = nullptr;          // the scene's distances, for one that is soft (Material::soft)
        float width = 1, height = 1;
        float opaque = 1.0f;
        std::uint32_t least_alpha = 0;      // no texel's is less, in 128ths
        std::uint8_t kind = 0;              // with `detail`, a figure's: 1 skin, 2 hair
    };
    /* A draw after those before it, in a picture of this size. */
    void Add(const scene::Draw& draw, const scene::Extra& extra, const Images& images, float picture_width, float picture_height);
    /* A flat piece's triangles after them, `edge` further out where they are on the picture's upper or left edge (a picture
       drawn larger has pixels before the game's first). `finer`: the image is one in place of the game's. The piece's first
       vertex among those waiting. */
    std::size_t AddFlat(const scene::Flat& flat, const scene::FlatVertex* vertices, std::size_t count, const Images& images, bool finer,
                        bool kept, float edge, float picture_width, float picture_height);
    std::size_t Flats() const { return flats_.size(); }
    /* Where a waiting flat vertex keeps what it reads (scene::FlatVertex::kept). */
    float* Kept(std::size_t vertex) { return vertex < flats_.size() ? flats_[vertex].kept : nullptr; }
    bool Empty() const { return draws_.empty(); }
    std::size_t Waiting() const { return draws_.size(); }
    /* What was added and not recorded, forgotten. */
    void Drop() { things_.clear(), records_.clear(), draws_.clear(), rows_.clear(), lists_.clear(), flats_.clear(), rows_begin_ = 0, reads_ = false; }
    /* The first of what waits is done some other way (a pass's clear): not drawn. */
    void Skip() { if (!draws_.empty()) draws_[0].flat_end = draws_[0].flat; }
    /* Whether what waits reads the picture: it is alone then. */
    bool Reading() const { return reads_; }
    /* All that was added, into the open pass: viewport and scissor are set already, everything else is set here. How many
       draws. `wrote_depth`, `read_depth`: whether any did. */
    std::size_t Record(gfx::Commands* cmd, std::uint32_t samples, bool* read_depth, bool* wrote_depth);

    /* The figures of a picture as they were added, for their shadows (scene_shadows.h): each mesh with its bones' rows, the
       light on it and what of the world it fills. Kept while they are asked for (KeepCasters), until the next picture or view. */
    struct Caster {
        gfx::Buffer buffer = nullptr;
        std::int32_t base = 0;
        std::uint32_t first = 0, count = 0;
        std::uint32_t first_row = 0, rows = 0, first_bone = 0;      // in Casters::rows; what its vertices call the first
        std::uint32_t first_ball = 0, balls = 0;                    // in Casters::balls: what its vertices are within
        float floor = 1e30f;                // the lowest of it: what it stands on
        float solid = 1.0f;                 // (a figure fading away: less)
        scene::FigureLight light;
        float ambient[3] = {}, low[3] = {}, high[3] = {};
    };
    /* A room's thing that throws one too (scene::Draw::casts): it comes with no light and no place but the picture's. */
    struct CasterThing {
        gfx::Buffer buffer = nullptr;
        std::int32_t base = 0;
        std::uint32_t first = 0, count = 0;
        float low[3] = {}, high[3] = {};    // its box, in its own space
        float to_picture[4][4] = {};
        float casts = 0.0f;
    };
    struct Casters {
        std::vector<Caster> meshes;
        std::vector<CasterThing> things;
        std::vector<float> rows, balls;
        scene::Thing view;                  // the view they were drawn by
        float picture[2] = {};
        float up[3] = {0, 1, 0};            // the way up, in the space the figures come in
    };
    void KeepCasters(bool keep, const float* up = nullptr) {
        keep_casters_ = keep;
        if (up) std::copy(up, up + 3, casters_.up);
        if (!keep) ForgetCasters();
    }
    void ForgetCasters() { ForgetFigures(), casters_.things.clear(); }
    void ForgetFigures() { casters_.meshes.clear(), casters_.rows.clear(), casters_.balls.clear(); }
    const Casters& casters() const { return casters_; }

    /* The light what is added from here on stands in (null: the game's alone). `nine`: the camera (SceneShadows::Camera). Its map is
       brought to the GPU outside of a pass: nothing waits to be recorded. */
    void SetLamps(std::shared_ptr<const scene::RoomLight> light, const float* nine);

private:
    static constexpr std::uint32_t kMostLamps = 7;
    /* The records, as shaders/world.glsl has them. */
    struct ThingRecord {
        float to_space[4][4], uv_x[4], uv_y[4], ambient[4], light[4], colour[4], tint[4], light_place[4], eye[4], picture[4],
            bounds[4];
    };
    struct DrawRecord {
        std::uint32_t thing, flags;
        float amount, alpha, fog_colour[4], image[4], unit[2];
        std::uint32_t light, bones;
    };
    static_assert(sizeof(ThingRecord) == 224 && sizeof(DrawRecord) == 64);

    // ------------------------------------------------------------- meshes
    struct Block {
        gfx::Buffer buffer = nullptr;
        std::uint8_t* mapped = nullptr;
        std::uint64_t size = 0, used = 0;
        std::uint32_t live = 0;
    };
    struct Mesh {
        Block* block = nullptr;
        std::int32_t base = 0;              // its first vertex
        std::uint32_t first = 0, count = 0; // its indices
        std::uint32_t least_alpha = 0;
        bool figure = false, in_light_map = false;
        float box[6] = {};                  // a room's: its corners
        /* A figure's: what of it each bone moves, a ball about it in the mesh's space (its row; x, y, z, how far). */
        std::vector<std::pair<std::uint32_t, std::array<float, 7>>> parts;
    };
    void AddCaster(const Mesh& mesh, const scene::Draw& draw, const scene::Extra& extra, float width, float height);
    void AddCasterThing(const Mesh& mesh, const scene::Draw& draw);
    /* A figure's lights where the room's lamps are ours: the game's three, less of them, and the lamps that reach it. */
    struct FigureLamps {
        scene::FigureLight own;                 // the game's, as they came
        float middle[3] = {}, ambient[3] = {};
        scene::FigureLight three;               // for its shadow: the game's first, the two strongest lamps
        std::uint32_t count = 0;                // rows of three in `rows`
        float rows[(3 + kMostLamps) * 12] = {};
    };
    const FigureLamps& LampsOn(const Mesh& mesh, const scene::Draw& draw, const scene::Extra& extra);
    std::vector<FigureLamps> figure_lamps_;     // the last few figures'
    std::shared_ptr<const scene::RoomLight> lamps_;
    float lamps_camera_[4][3] = {};             // across, up, behind; where the world's middle is
    gfx::Buffer lights_ = nullptr;              // the maps, a slot after the other (or a few bytes, as long as there is none)
    bool lights_ready_ = false;
    std::uint32_t lights_wait_ = 0;             // (no memory for them: so often before it is asked for again)
    struct HeldLight {
        std::uint64_t number = 0;
        std::shared_ptr<const std::vector<std::uint32_t>> texels;
    } lights_held_[scene::RoomLight::kSlots];   // what is there of each
    bool keep_casters_ = false;
    Casters casters_;
    void Hold(std::uint64_t key, const void* vertices, std::size_t count, std::size_t stride, const std::uint32_t* indices,
              std::size_t index_count, std::uint32_t least_alpha, bool figure);
    std::unordered_map<std::uint64_t, Mesh> meshes_;
    std::vector<Block*> blocks_;

    // ---------------------------------------------------------- pipelines
    /* A pipeline's number: the blend, kHoles, kDetail, kSamples; with Caps::states_in_pipelines the depth's test and write. */
    static constexpr std::uint32_t kHoles = 8, kDetail = 16, kSamples = 32, kDepthShift = 6, kDepthWrites = 1u << 8,
                                   kFigure = 1u << 9, kFlat = 1u << 10, kUnder = 1u << 11, kSoft = 1u << 12;
    gfx::Pipeline Make(std::uint32_t key, std::uint32_t samples);
    gfx::Pipeline PipelineFor(std::uint32_t key);
    void Ask(std::uint32_t key, bool waited);
    void AskAll();
    void Work();
    struct Made {
        gfx::Pipeline pipeline = nullptr;
        bool done = false, waited = false;
    };
    std::map<std::uint32_t, Made> pipelines_;       // (lock_'s, with all below)
    std::deque<std::uint32_t> queue_;
    std::uint32_t samples_ = 1;
    int working_ = 0;
    bool stop_ = false;
    std::mutex lock_;
    std::condition_variable wake_;
    std::vector<std::thread> workers_;
    std::array<gfx::Pipeline, 8192> known_{};        // (the renderer's thread's: PipelineFor's answers)

    // ------------------------------------------------------------ records
    /* A slot's buffers of records, free again once its commands have run. */
    struct Chunk {
        gfx::Buffer things = nullptr, draws = nullptr, rows = nullptr, lists = nullptr, flats = nullptr;
        std::uint8_t *things_at = nullptr, *draws_at = nullptr, *rows_at = nullptr, *lists_at = nullptr, *flats_at = nullptr;
        gfx::Set set = nullptr;
    };
    static constexpr std::uint32_t kThings = 2048, kDraws = 4096, kRows = 1u << 15, kIndices = 1u << 19, kFlats = 1u << 15;
    static constexpr std::uint32_t kLightRows = 9;      // (a figure's rows: its light's - more with lamps -, then its bones')
    struct Ring {
        std::vector<Chunk> chunks;
        std::size_t chunk = 0;
        std::uint32_t things = 0, draws = 0, rows = 0, indices = 0, flats = 0;
        bool reset_pending = false;
    };
    Ring rings_[gfx::Device::kSlots];
    struct Lot { std::uint32_t things = 0, draws = 0, rows = 0, indices = 0, flats = 0; };
    Chunk* Room(const Lot& lot, Lot* first);

    struct Waiting_ {
        const Mesh* mesh;                           // null: a flat piece
        gfx::Set image, detail;
        std::uint32_t pipeline;
        scene::DepthTest depth;
        bool depth_write;
        std::uint32_t rows, rows_end;               // in rows_ (a room's: where the last figure's began)
        std::uint32_t list, list_end;               // in lists_ (none: the mesh's own triangles)
        std::uint32_t flat, flat_end;               // in flats_ (a mesh's: where the last piece's ended)
    };
    std::vector<ThingRecord> things_;
    std::vector<DrawRecord> records_;
    std::vector<Waiting_> draws_;
    std::vector<float> rows_;
    std::uint32_t rows_begin_ = 0;      // the last figure's, in rows
    std::vector<std::uint32_t> lists_;
    std::vector<scene::FlatVertex> flats_;
    bool reads_ = false;
    scene::Thing last_thing_;
    float last_picture_[2] = {};

    gfx::Device& g_;
    gfx::SetLayout images_ = nullptr, records_layout_ = nullptr;
    gfx::SetPool pool_ = nullptr;
    gfx::PipelineLayout layout_ = nullptr;
    gfx::PipelineCache cache_ = nullptr;
    gfx::Set blank_ = nullptr;
    gfx::Shader vertex_ = nullptr, pixel_[4] = {};  // (HOLES 1, DETAIL 2)
    gfx::Shader figure_vertex_ = nullptr, figure_pixel_[4] = {};
    gfx::Shader flat_vertex_ = nullptr, flat_pixel_[2] = {}, under_[2] = {}, soft_ = nullptr;       // (under_: a mesh's, a flat piece's)
    gfx::Buffer numbers_ = nullptr;                 // 0, 1, 2...: an instance's number, whatever it is the first of; the flat pieces' indices
};

}  // namespace ps2gpu
