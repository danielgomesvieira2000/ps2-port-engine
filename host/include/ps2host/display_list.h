#pragma once
/*
 * A game's display lists - the VIF1 chains it sends each picture (Vif1Chain,
 * SetVif1ChainFilter) - blended: a picture between two of its steps made from
 * the lists of the two, for a game whose drawing is written into one list
 * while its update runs (Resident Evil Outbreak), where no draw can be run
 * apart from the step (skill ps2-high-fps).
 *
 * Each list is cut into the things it draws - a segment from each UNPACK to
 * one VU address (`segment_address`: where the game puts each thing's
 * matrices; not one to the double buffer, FLG) to the next. Each of the newer
 * list's segments is matched with one of the older list's of the same VIF
 * codes - the one in its place, or, where the game drew its things in another
 * order (two billboards that traded places), the one whose first values are
 * nearest. A segment with a MARK in it is the thing the MARK names (a port's
 * own number for it, VifStream::on_mark's word) and is matched with that one
 * alone, wherever it is in the older list: two things alike - the same model
 * drawn twice - are never taken for each other. In a matched pair the UNPACK data (not those to the double buffer,
 * FLG: a batch's own, read as more than coordinates) that are plausible
 * floats (0, or 1e-6 to 1e9 either way - a projection's translations reach
 * 2e7: a GIF tag, a count, a colour read as a far smaller or odd float) and
 * differ by less than `cut` are blended - unless one of the pair's values
 * jumps by more than `jump` of the largest in its lane (x, y, z or w) of its
 * UNPACK: a different thing in that place, a sign turned over (w through 0:
 * vertices thrown across the screen), a flickering light's billboard - or if
 * a value within 0-1 that was moving moves by more than half (a texture's
 * offset wrapping round). That segment (stepping as the game does), a segment with no match
 * (what came into the picture) and every other word are the newer list's.
 * Where the camera's own segment jumps (`cut_segment`: its view's rows, each
 * by its own length), or else where many segments jump or move at once
 * (`cut_share` of them), the camera has cut: nothing is blended.
 *
 * A pair's blend is planned once (PlanListBlend: the words to blend, from and
 * to) and made for each picture between the two steps (ApplyListBlend).
 * PS2HOST_BLEND_JUMPS=1 logs each thing that jumps: the word, its values,
 * its lane's scale and its change the step before.
 */

#include "ps2host/run.h"

#include <cstdio>
#include <unordered_map>
#include <vector>

namespace ps2host {

struct ListBlendPlan;

struct ListBlendOptions {
    float cut = 100000.0f;      // a value changing by more: not motion (not blended)
    // A value changing by more than `cut` blended all the same where it moves
    // on as it moved the step before (the same way, a third to three times
    // as far) - else its thing jumps (steps whole). A camera turning behind
    // the shoulder (Outbreak's RE4 style) moves every thing's screen
    // translations by 1e6 a step, steadily: past the cut, each prop stepped
    // while the room turned. A lamp's glow given another lamp's place moves
    // as far at once: left out alone, it was put between the two.
    bool cut_steady = false;
    // A value moving on as it moved the step before - the same way, its
    // change within this share of it of the change before - is motion, not
    // a jump (ListBlendPlan::changed). A camera easing to a stop (Outbreak's
    // RE4 camera, 0.8 of its move a step) changes by ~20% a step and more
    // where it passes 0: a quarter stepped its things as it came to rest.
    float steady = 0.25f;
    int segment_address = 0;    // a segment starts at each UNPACK to this VU address (-1: one segment)
    float jump = 0.5f;          // of a lane's largest value: a jump - the segment not blended
    float cut_share = 0.2f;     // segments jumping or moved, of those matched: the camera cut
    float moved_distance = 0.02f;   // a match out of its place: its first values this far a word at most
    // A segment's match in the list's order first: the first unused one of its
    // codes at most this many places on from where the last match left off
    // (things come and go before it), whatever its values - the nearest
    // values took another copy of the same model and lost the list's order
    // for every thing after it (Outbreak File #2's street: 19 of 63 things
    // stepped at once). Out of its place and far, a near one elsewhere wins.
    u32 skip_window = 8;
    // The segment that is the camera (its view's matrices: Outbreak's 1, the
    // first after the list's start): its jump the cut, and only it (a flash
    // of light makes many things jump at once); -1: `cut_share` decides; -2:
    // never a cut (a list whose cut another list decides: Outbreak's others,
    // their camera list 0's - File #2's characters' list's segment 1 is a
    // tree, and its going unmatched cancelled the list's blend).
    int cut_segment = -1;
    // Its view: these rows (quadwords) of its first UNPACK of floats, each
    // turned or moved by more than `jump` of its own length the cut (not its
    // lights' rows: a shot's flash). The rest of it blended whole.
    unsigned view_first = 0, view_end = ~0u;
    // Of those, the rows from view_first to here are its axes (a projection
    // times a rotation: x, y and z), judged together - moved by more than
    // `jump` of their length as one (a turn keeps it). Each alone, a turning
    // camera's axis passing its depth (Outbreak's x and z: 2,000 across the
    // screen, ~1 in depth) was short, its step a "jump": a cut every 60
    // degrees of a turn, the whole picture stepped (RE4's camera behind the
    // shoulder). view_first: none - every row alone.
    unsigned view_axes_end = 0;
    // A sudden move of the view the cut: its move (ListBlend::view, a share
    // of a cut's) `view_sudden` times the step before's (+0.01) or more, and
    // at least `view_sudden_least` - a still camera put somewhere else,
    // nearer than a cut's length (Outbreak File #2's street: 0.28 after
    // 0.0001, blended, a picture swung between the two views). A turn or a
    // pan comes on gradually: Outbreak's RE4 camera eases in (3x at most).
    // 0: off.
    float view_sudden = 0.0f, view_sudden_least = 0.15f;
    // A cut the view's rows miss: most of the things new (`new_share` of the
    // segments: another room's or shot's) while the camera's view moved by
    // `new_view` of a cut or more. Outbreak (played 2026-10-24): two steps
    // in 22 minutes, a picture between two shots each; a still camera over
    // a room whose things come and go (a fire's) is no cut.
    float new_share = 0.5f, new_view = 0.3f;
    // The double buffer's data (UNPACK with FLG) blended too, as any thing's:
    // for a game that writes vertices it moved itself there (Mister
    // Mosquito's bodies, deformed by the EE each step). Off: a batch's own
    // data may be read as other than coordinates (Outbreak's decal CLUTs).
    bool blend_flg = false;
    // Rows (quadwords) a jump steps alone, the rest of the thing blended:
    // UNPACKs of `words` words, rows first_row to end_row. Outbreak's things'
    // 992-word headers have their lights at rows 14-23 (bones from 24): a
    // light's slot given to another lamp stepped the whole character.
    struct StepRows {
        u32 words, first_row, end_row;
    };
    std::vector<StepRows> step_rows;
    // The colours (RGBAQ's R, G, B and A) of a matched pair's GIF packets
    // (its DIRECTs and DIRECTHLs, their tags the same in both) blended too:
    // a fade is a sprite over the screen whose alpha the game steps (File
    // #2's, 0x10 a step: the picture brightened at 30 a second at 120).
    bool blend_colors = false;
    // The two lists made in different buffers (a double buffer's halves, its
    // memory each half's own): the last list made in the newer's buffer
    // before it. A value the newer has as that one had it, at the same place
    // under the same code, is the newer buffer's own - the newer's, neither
    // blended nor a jump; the thing blends on. Outbreak's lists keep each
    // half's leftovers in words the VU never reads (a character's 992-word
    // header: 0 in one half, 128 in the other); at 144 a step's half
    // alternated (4.8 pictures a step), and those words "jumped" every step:
    // the characters, 19 of the 59 things, stepped at 30.
    const std::vector<u32>* buffer_before = nullptr;
    // The camera moved this step and did not cut - another list's verdict
    // (the scene's, by its camera's segment), for a list with no camera of
    // its own (cut_segment < 0): its things' moves past the cut but within
    // the jump's reach are the camera's motion, as in the scene's list.
    bool camera_moving = false;
    // Blended in the world: the camera's matrices in its segment's first
    // UNPACK of floats (cut_segment's), each 4 rows from one of these -
    // each row a column (the VU's v' = c0 x + c1 y + c2 z + c3 w). Where the
    // camera's move from the older step to the newer is rigid (C_a^-1 C_b:
    // the projection cancels - a turn and a move), a thing's row that is a
    // camera times a world column (C^-1 m changes far less than m) is
    // blended as that world column and shown through the camera moved that
    // much of the way, as a screw (a turn about an axis, and along it): a
    // fast turn behind the shoulder (Outbreak's MODERN, 30 degrees a step)
    // turned every thing's screen rows by more than a jump and stepped the
    // picture at 30; blended in a straight line the picture between shrank.
    // Empty: none (as before). Outbreak: 3, the screen's; 7, the clip's.
    std::vector<u32> world_cameras;
    // A list with no camera of its own: the plan whose cameras (and move)
    // its things are judged by - the scene list's, planned first.
    const ListBlendPlan* world_from = nullptr;
    // The camera is the port's own, following the player (Outbreak's RE4,
    // RE7, MODERN): its turns are no cut - a rigid move of at most
    // `world_most` radians a step is blended in the world whatever its view's
    // rows did (ViewJumps, view_sudden: a fast turn's every step a cut). The
    // port tells its own cuts (a snap) apart.
    bool world_turns = false;
    float world_most = 1.05f;
    // The camera (of world_cameras, by its place there) whose lanes 0, 1 and
    // 3 are the view's x, y and depth, scaled - a perspective's clip matrix
    // (Outbreak's 1: rows 7-10). Set, the move is the view's (V_a^-1 V_b,
    // rigid), and each camera's projection (the camera times V^-1) blended
    // in a line: a zoom (MODERN's aim, the field of view easing in) blends
    // too, where C_a^-1 C_b was no turn and the step a cut. -1: the cameras'
    // move as they are (a zoom no world).
    int world_view = -1;
    // The cameras themselves in the two steps, as `world_cameras` (a: the
    // older step's), where the port knows them: read from the camera segment
    // they are its thing's matrix times them, and a thing that moves there -
    // the first of the zoo's street began to turn - is taken for the camera
    // moving: everything shown a little beside its way, unevenly. Empty: read.
    // More of them than `world_cameras`: cameras of placed_rows' alone (the
    // view, for matrices without a projection), no row guessed to be theirs.
    struct KnownCamera {
        float a[16], b[16];
    };
    std::vector<KnownCamera> cameras_known;
    // With world_view: one more camera, the view's heading alone - a turn
    // about the world's y by the view's forward's bearing, no tilt, no move.
    // Outbreak's characters' bones (992-word headers, rows 24 on) are in a
    // frame turned so: each step's bones the last's turned by the camera's
    // own turn (35 degrees a step) and their animation. Its rows judged
    // more loosely (their animation changes them too: within half their
    // move), and a thing is in the world when most of its moving rows are
    // (world_share): the rest by the camera of their nearest row, step_rows
    // (its lights) blended in a line.
    bool world_heading = false;
    float world_share = 0.7f;
    // Only a camera that moved this much (its view's move, a share of a
    // cut's: ListBlend::view) is blended in the world: a camera creeping on
    // (the player walking, its follow) moves every row about as much
    // through any camera - the test tells nothing, a row taken for the
    // wrong camera's threw a thing across the picture - and in a line its
    // small move is right. A slow mouse turn is ~0.24, a fast one past 1.
    float world_least = 0.02f;
    // Where a thing named by a port (a MARK in it: its own identity, the same
    // each step and no other thing's) has its matrix in its first UNPACK of
    // floats, by that one's words: 4 rows from `first_row`, seen through the
    // camera `camera` (of world_cameras). Known so, they are blended in the
    // world whatever the rows did (a turn's jump, a light's row beside them
    // that fits no camera), what else of the thing jumps steps by its row
    // alone, and a named thing the older step had not (or had more than
    // `placed_most` away: put elsewhere, not moved) is held where the newer
    // step has it in the world, the camera's move between the steps its own.
    // `rows` 3: axes alone (a matrix's turn). `some`: one of many (a
    // character's bones), left as any row where there is no matrix in it.
    struct PlacedRows {
        u32 words, first_row, camera;
        u32 rows = 4;
        bool some = false;
    };
    std::vector<PlacedRows> placed_rows;
    float placed_most = 200.0f;
};

struct ListBlend {
    u64 codes = 0;          // VIF codes in the newer list
    u64 blended = 0;        // words blended
    u32 segments = 0;       // the newer list's segments
    u32 moved = 0;          // matched out of their place
    u32 unmatched = 0;      // with no match
    u32 jumps = 0;          // matched but jumping: not blended
    bool cut = false;       // the camera cut: nothing blended
    bool whole = false;     // the lists' codes the same to their end
    // How near the blend came to its limits (a trace's, to find the moves
    // that look wrong): the largest move of a blended value, as a share of
    // the jump that would have stepped its segment (1: it would have), and
    // whose segment; segments blended with a move above half of it; the
    // camera's view's largest row move as a share of the cut's (1: a cut).
    float worst = 0.0f;
    u32 worst_segment = 0;
    u32 near = 0;
    float view = 0.0f;
};

struct ListBlendPlan {
    std::vector<u32> at;    // the newer list's words to blend
    std::vector<float> from, to;
    std::vector<u32> segment;   // each word's segment (the newer list's), in order
    // The newer list's length: the plan is that list's alone (ApplyListBlend
    // leaves any other as it is - a plan kept past its list, its words'
    // places another list's tags and codes).
    size_t words = 0;
    ListBlend stats;
    // Every value of a matched pair that changed (blended or not): the newer
    // list's word and its change - the next plan's (the same plan planned
    // again a step on) to tell steady motion from a jump. A value moving on
    // as it moved (within a quarter of its change, the same way) is motion:
    // a thing's translation passing through 0 as the camera pans steadily
    // was a jump by its lane's largest, the thing stepped while the room
    // blended (File #1's bar: props shaking at 30 a second).
    std::vector<std::pair<u32, float>> changed;
    // Set before planning: this step's moves are not motion (a camera's snap
    // the game told of, the step shown whole) - `changed` carries each
    // value's change of the step before on, not this step's. Its moves as
    // the next step's history, every thing moving on ordinarily after it was
    // "unsteady" and stepped (Outbreak's RE4 camera pulled in at a hedge: 44
    // things the step after).
    bool carry = false;
    // The colours to blend (ListBlendOptions::blend_colors): the newer list's
    // word, its value in each list, and its bytes blended (4: an RGBA word;
    // 1: a PACKED RGBAQ's colour, its low byte).
    struct Color {
        u32 at, from, to, bytes;
    };
    std::vector<Color> colors;
    // Blended in the world (ListBlendOptions::world_cameras): the cameras of
    // the two steps (column-major 4x4: a[4 * column + row]), the camera's
    // move between them as a screw - a turn by `angle` about `axis` through
    // `point`, and `slide` along it (in the older camera's world) - and the
    // rows shown through the camera moved `t` of the way: each a row's
    // world column in the two steps (the camera's own rows: its axes, 1 0 0 0
    // ... unchanged). No cameras: nothing in the world.
    struct Camera {
        float a[16], b[16];
        float inverse_a[16], inverse_b[16];
        float projection_a[16], projection_b[16];   // the camera times V^-1 (world_view), else a, a
    };
    float view_a[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};   // the older view (identity: none)
    // The heading camera's (world_heading: the last of `cameras`): its bearing in the two steps.
    bool heading = false;
    float heading_a = 0.0f, heading_b = 0.0f;
    // The camera's place in the world in the two steps (world_view: -R^T t of the view).
    bool placed = false;
    float eye_a[3] = {0, 0, 0}, eye_b[3] = {0, 0, 0};
    // The camera's place in a line between them (its turn as the screw's)
    // where the screw's path strays from it: a camera moving in on the
    // player as it aims turned about an axis far away, its place swung on a
    // wide arc through the player's body between steps.
    bool straight = false;
    u32 known_only = 0;     // of `cameras`, those after the ones read (ListBlendOptions::cameras_known)
    std::vector<Camera> cameras;
    float axis[3] = {0, 0, 1}, point[3] = {0, 0, 0}, angle = 0.0f, slide = 0.0f, move[3] = {0, 0, 0};
    struct WorldRow {
        u32 at;
        u32 camera;
        u32 segment;    // its thing's (a thing's rows together, in order)
        float a[4], b[4];
    };
    std::vector<WorldRow> world;
};

/* The blend of `a` (older) into `b` (newer), planned. `moving`: the words of
   `a` blended the step before (the plan that made `a`'s `at`, in order) -
   a value within 0-1 moving by more than half jumps only where it was moving
   then (a texture's offset scrolling round), not where it was still (a
   light switched on, 0 to 1: blended with the rest of its light). None: no
   such jumps. */
ListBlend PlanListBlend(const Vif1Chain& a, const Vif1Chain& b, const ListBlendOptions& options, ListBlendPlan& plan,
                        const std::vector<u32>* moving = nullptr);

/* `words` (b's own, from `offset` in them) made `t` of the way from a's (0:
   a's values, 1: b's). */
void ApplyListBlend(const ListBlendPlan& plan, float t, std::vector<u32>& words, size_t offset = 0);

/* The view the plan shows its world rows through at `t` (the older view
   moved along the camera's screw that far: column-major, as `view_a`), for
   a port drawing things from world state between steps in step with them
   (Outbreak's native renderer, docs/native/RENDERER.md R2). False: the plan
   has no cameras (nothing blended in the world). */
bool ListBlendViewAt(const ListBlendPlan& plan, float t, float view[16]);
/* Camera `camera` (of world_cameras, by its place there) as the plan shows
   its world rows through it at `t` (column-major: the VU's rows as stored) -
   Outbreak's 0 its screen rows' (V times the screen matrix). False: no such
   camera, or the heading camera. */
bool ListBlendCameraAt(const ListBlendPlan& plan, float t, size_t camera, float out[16]);

/* Where `words` (a VIF1 list) writes the GS registers `registers` (0x4C:
   FRAME_1, and so on) with A+D in its DIRECTs' GIF packets: each value's
   first word. A list made for one of a double buffer's halves draws to its
   own half where it names it (Outbreak's light composited after its shadow
   pass): a picture between steps drawn into the other half has them
   changed. */
void GsRegisterWrites(const std::vector<u32>& words, const std::vector<u32>& registers, std::vector<u32>& at);

/* Both at once: `out` = `b` blended `t` of the way from `a`. */
ListBlend BlendVif1Chains(const Vif1Chain& a, const Vif1Chain& b, float t, float cut, Vif1Chain& out);

/* A profile of the pictures' motion, thing by thing: each picture's list as
   sent (its first `end` words), cut as the blend cuts it, each thing's first
   UNPACK of floats (its matrices) against the picture before's same thing
   (its codes', and the how-manyth of them). A line a thing a picture to
   `file` (CSV: frame, segment, key, copy, words, change, size, t, step): its
   change the length of its values' move, `size` theirs. Blended, a thing's
   change is even from picture to picture; stepping as the game's, it moves
   on a step's pictures and stands on the others' - a judder
   (engine/tools/list_motion.py ranks them). */
class ListMotion {
public:
    void Picture(const std::vector<u32>& words, size_t end, int segment_address, unsigned long long frame, float t,
                 bool step, FILE* file);

private:
    std::unordered_map<u64, std::vector<float>> last_;
};

}  // namespace ps2host
