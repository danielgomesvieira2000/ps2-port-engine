/*
 * gfx: the renderers' graphics API - what a renderer of this library asks of
 * a GPU, and nothing of the API it is asked through (docs/GRAPHICS_API.md).
 * Images, buffers, samplers, descriptor sets, pipelines, passes, draws,
 * barriers, uploads, timestamps, and the frame's work handed over in a ring.
 *
 * Implemented on Vulkan (VulkanGpu: gpu_internal.h, gfx_vulkan.cpp, gpu.cpp)
 * and on Direct3D 11 (D3D11Device: gfx_d3d11.cpp).
 *
 * Required of a GPU: what Vulkan 1.1 and Direct3D 11 (feature level 11_0)
 * both have. Everything else is in Caps, and a renderer does without it.
 *
 * No header of a graphics API is included here, nor by what uses this.
 */

#ifndef PS2GPU_GFX_H
#define PS2GPU_GFX_H

#include <string>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace ps2gpu {
namespace gfx {

/* Handles: null for none. Each is the implementation's own; made and
   destroyed by the Device, and none goes by itself: a renderer destroys what
   the GPU may still use after the work that uses it (Device::AfterSubmit). */
using Image = struct ImageObject*;          // an image and its memory
using View = struct ViewObject*;            // an image, or an aspect of it, as a shader or a pass sees it
using Buffer = struct BufferObject*;        // a buffer and its memory
using Sampler = struct SamplerObject*;
using Shader = struct ShaderObject*;
using SetLayout = struct SetLayoutObject*;
using SetPool = struct SetPoolObject*;
using Set = struct SetObject*;              // a descriptor set
using PipelineLayout = struct PipelineLayoutObject*;
using Pipeline = struct PipelineObject*;
using PipelineCache = struct PipelineCacheObject*;

enum class Format : std::uint8_t {
    kNone, kRgba8, kR32Uint, kR8Uint, kRgba16Float,
    kBc1, kBc2, kBc3, kBc7,                                     // Caps::bc
    kDepth32Stencil8,
    kR8, kRg32Float, kRgb32Float, kRgba32Float                  // (vertices')
};

/* What an image or a buffer is made for. */
enum Use : std::uint32_t {
    kUseSampled = 1, kUseStorage = 2, kUseColour = 4, kUseDepth = 8, kUseCopyFrom = 16, kUseCopyTo = 32,
    kUseVertices = 64, kUseIndices = 128
};
enum Aspect : std::uint32_t { kColour = 1, kDepth = 2, kStencil = 4 };
enum Stage : std::uint32_t { kVertexStage = 1, kFragmentStage = 2, kComputeStage = 4 };

/* What an image is ready for (a layout, on the APIs that have them); the
   renderer keeps each image's own and moves it (Commands::Move). */
enum class State : std::uint8_t {
    kUndefined,             // nothing in it worth keeping
    kCopyFrom, kCopyTo,
    kSampled,               // read by shaders
    kDepthSampled,          // a depth-stencil's, read by shaders
    kStorage,               // read and written by compute shaders, sampled too
    kColourTarget, kDepthTarget
};

struct ImageDesc {
    std::uint32_t width = 0, height = 0, levels = 1, samples = 1;
    Format format = Format::kRgba8;
    std::uint32_t use = 0;                  // Use
    bool words = false;                     // an RGBA8 image a view of kR32Uint is made of too
    bool alone = false;                     // memory of its own, not a piece of a block (it stays)
};
enum class Made { kYes, kNoMemory, kNo };

/* Where a buffer is: the GPU's own memory, or the CPU's to write and read
   (mapped as long as it lives, seen by the GPU without a flush but for
   Caps::copies_host_memory). */
enum class Memory { kGpu, kHost };

struct SamplerDesc {
    bool linear = false, linear_levels = false;
    bool clamp_x = true, clamp_y = true;    // else repeated
    float last_level = 0.0f;
    float anisotropy = 1.0f;                // Caps::anisotropy at most
};

enum class Binding : std::uint8_t { kSampledImage /* with its sampler */, kStorageImage, kStorageBuffer,
                                    kStorageBufferDynamic /* its offset given as it is bound */ };
struct SetLayoutEntry {
    std::uint32_t slot;
    Binding kind;
    std::uint32_t stages;                   // Stage
};
struct SetPoolSize {
    Binding kind;
    std::uint32_t count;
};
struct SetWrite {
    std::uint32_t slot = 0;
    Binding kind = Binding::kSampledImage;
    View view = nullptr;                    // an image's: with the state it is in as it is read
    State state = State::kSampled;
    Sampler sampler = nullptr;
    Buffer buffer = nullptr;                // a buffer's; bytes 0: to its end
    std::uint64_t offset = 0, bytes = 0;

    static SetWrite Sampled(std::uint32_t slot, Sampler sampler, View view, State state = State::kSampled) {
        SetWrite w;
        w.slot = slot, w.kind = Binding::kSampledImage, w.view = view, w.state = state, w.sampler = sampler;
        return w;
    }
    static SetWrite Storage(std::uint32_t slot, View view) {
        SetWrite w;
        w.slot = slot, w.kind = Binding::kStorageImage, w.view = view, w.state = State::kStorage;
        return w;
    }
    static SetWrite Data(std::uint32_t slot, Buffer buffer, std::uint64_t offset = 0, std::uint64_t bytes = 0,
                         Binding kind = Binding::kStorageBuffer) {
        SetWrite w;
        w.slot = slot, w.kind = kind, w.buffer = buffer, w.offset = offset, w.bytes = bytes;
        return w;
    }
};
/* Constants pushed with the commands: at most 128 bytes in all. */
struct PushRange {
    std::uint32_t stages, offset, bytes;
};

/* ------------------------------------------------------------ pipelines */

enum class Compare : std::uint8_t { kNever, kAlways, kGreaterOrEqual, kGreater, kEqual };
enum class Factor : std::uint8_t {
    kZero, kOne, kSourceAlpha, kOneMinusSourceAlpha, kDestAlpha, kOneMinusDestAlpha,
    kSecondAlpha, kOneMinusSecondAlpha,     // the fragment shader's second output (Caps::dual_source)
    kConstant                               // Blend::constant
};
enum class BlendOp : std::uint8_t { kAdd, kSubtract /* source - dest */, kReverseSubtract };
struct Blend {
    bool on = false;
    Factor source = Factor::kZero, dest = Factor::kZero;                // (off, as Vulkan's zeros)
    BlendOp op = BlendOp::kAdd;
    Factor source_alpha = Factor::kZero, dest_alpha = Factor::kZero;    // (added)
    std::uint32_t channels = 0;             // written: R, G, B, A in bits 0-3
    float constant = 0.0f;                  // kConstant's, for every channel
};
enum class Logic : std::uint8_t { kNone, kAnd, kOr };                   // Caps::logic_op

/* The stencil, both faces alike; a failed test keeps what is there. */
struct Stencil {
    bool replace = false;                   // passed: the reference written (else kept)
    Compare compare = Compare::kNever;
    std::uint32_t read_mask = 0, write_mask = 0, reference = 0;
};

struct VertexBuffer {
    std::uint32_t slot, stride;
    bool per_instance = false;              // stepped an instance, not a vertex
};
struct VertexField {
    std::uint32_t location, slot;
    Format format;
    std::uint32_t offset;
};

/* Triangles, both faces drawn, viewport and scissor set by the commands. */
struct GraphicsDesc {
    Shader vertex = nullptr, fragment = nullptr;
    const std::uint32_t* fragment_constant = nullptr;                   // specialisation constant 0
    PipelineLayout layout = nullptr;
    const VertexBuffer* vertex_buffers = nullptr;
    const VertexField* vertex_fields = nullptr;
    std::uint32_t vertex_buffer_count = 0, vertex_field_count = 0;
    std::uint32_t samples = 1;
    bool colour = true;                     // a colour target (RGBA8) beside the depth-stencil (kDepth32Stencil8)
    Blend blend;
    Logic logic = Logic::kNone;             // (in place of blending)
    bool depth_test = false, depth_write = false;
    Compare depth_compare = Compare::kNever;
    bool stencil_test = false;
    Stencil stencil;
    /* Depth and stencil set by the commands (SetDepthTest ... SetStencil),
       and the vertex buffers' strides with them (BindVertexBuffers) - not
       with Caps::states_in_pipelines. */
    bool set_depth_stencil = false, set_strides = false;
};

/* ------------------------------------------------------------- commands */

struct Offset {
    std::int32_t x = 0, y = 0;
};
struct Extent {
    std::uint32_t width = 0, height = 0;
};
struct Rect {
    Offset offset;
    Extent extent;
};
struct Viewport {
    float x = 0, y = 0, width = 0, height = 0, nearest = 0, farthest = 0;
};

enum class Load : std::uint8_t { kKeep, kClear, kAny /* what is there is not read */,
                                 kNone /* nor touched: Caps::load_none */ };
enum class Store : std::uint8_t { kKeep, kAny, kNone /* not written: Caps::store_none */ };
struct ClearValue {
    float colour[4] = {};
    float depth = 0.0f;
    std::uint32_t stencil = 0;
};
struct Attachment {
    View view = nullptr;
    Load load = Load::kKeep;
    Store store = Store::kKeep;
    ClearValue clear;
    /* A multisampled one's image, written as the pass ends: a colour's
       samples averaged, a depth-stencil's first (Caps::samples). */
    View resolve = nullptr;
};
struct Pass {
    Rect area;
    Extent whole;                           // the attachments' common size, `area` within it
    const Attachment* colour = nullptr;     // one, or none
    const Attachment* depth = nullptr;
    const Attachment* stencil = nullptr;    // the depth's image, its stencil's load and store
    bool secondary = false;                 // its draws in a command list of their own (BeginSecondary, Execute)
};

/* A place in a buffer and in an image, for the copies between them. */
struct BufferImageCopy {
    std::uint64_t offset = 0;
    std::uint32_t row = 0;                  // a row's pixels in the buffer; 0: `width`
    std::uint32_t aspect = kColour, level = 0;
    std::int32_t x = 0, y = 0;
    std::uint32_t width = 0, height = 0;
};

/* What a barrier waits for, and what waits: all work, or compute shaders. */
enum class Scope : std::uint8_t { kAll, kCompute };
enum class Point : std::uint8_t { kGraphics, kCompute };

/* A command list being recorded (Device::Record hands it over). */
class Commands {
public:
    virtual ~Commands() = default;

    // Between passes.
    virtual void Barrier(Scope before, Scope after) = 0;
    /* `readers`: who reads a kSampled or kDepthSampled image. */
    virtual void Move(Image image, std::uint32_t aspects, std::uint32_t levels, State from, State to,
                      Stage readers) = 0;
    virtual void FillBuffer(Buffer to, std::uint64_t offset, std::uint64_t bytes, std::uint32_t value) = 0;
    virtual void UpdateBuffer(Buffer to, std::uint64_t offset, std::uint64_t bytes, const void* data) = 0;  // 64 KB
    virtual void CopyBuffer(Buffer from, std::uint64_t from_offset, Buffer to, std::uint64_t to_offset,
                            std::uint64_t bytes) = 0;
    virtual void CopyToImage(Buffer from, Image to, const BufferImageCopy* copies, std::uint32_t count) = 0;
    virtual void CopyToBuffer(Image from, Buffer to, const BufferImageCopy& copy) = 0;
    virtual void CopyImage(Image from, Image to, const Rect& area, Offset by = {}) = 0;    // to the same place in the other, moved `by`
    virtual void ClearColour(Image image, const float colour[4]) = 0;           // (kCopyTo)
    virtual void ClearDepthStencil(Image image, float depth, std::uint32_t stencil) = 0;
    virtual void Dispatch(std::uint32_t x, std::uint32_t y, std::uint32_t z) = 0;

    // Anywhere.
    virtual void BindPipeline(Point point, Pipeline pipeline) = 0;
    virtual void BindSets(Point point, PipelineLayout layout, std::uint32_t first, std::uint32_t count,
                          const Set* sets, std::uint32_t offset_count = 0, const std::uint32_t* offsets = nullptr) = 0;
    virtual void Push(PipelineLayout layout, std::uint32_t stages, std::uint32_t offset, std::uint32_t bytes,
                      const void* data) = 0;
    virtual void LabelBegin(const char* text) = 0;      // (Caps::labels; else nothing)
    virtual void LabelEnd() = 0;

    // A pass.
    virtual void BeginPass(const Pass& pass) = 0;
    virtual void EndPass() = 0;
    virtual void Execute(Commands* secondary) = 0;
    virtual void SetViewport(const Viewport& viewport) = 0;
    virtual void SetScissor(const Rect& rect) = 0;
    virtual void SetDepthTest(bool on) = 0;
    virtual void SetDepthWrite(bool on) = 0;
    virtual void SetDepthCompare(Compare compare) = 0;
    virtual void SetStencilTest(bool on) = 0;
    virtual void SetStencil(const Stencil& stencil) = 0;
    /* From slot 0; `strides` null where the pipelines have them. */
    virtual void BindVertexBuffers(std::uint32_t count, const Buffer* buffers, const std::uint64_t* offsets,
                                   const std::uint64_t* strides) = 0;
    virtual void BindIndices(Buffer buffer, std::uint64_t offset) = 0;          // 32 bits each
    virtual void Draw(std::uint32_t vertices, std::uint32_t first) = 0;
    /* From index `first` on, `base` added to each; `instances` from number `first_instance` on - which only what is read
       from a VertexBuffer::per_instance sees: Direct3D's own instance number begins at 0. */
    virtual void DrawIndexed(std::uint32_t indices, std::uint32_t first = 0, std::int32_t base = 0, std::uint32_t instances = 1,
                             std::uint32_t first_instance = 0) = 0;

    virtual void End() = 0;                             // (a secondary's: Device::BeginSecondary)
};

/* --------------------------------------------------------------- device */

/* What a GPU has beyond what is required, and how it is best used. */
struct Caps {
    bool dual_source = false;               // a second fragment output as a blend factor
    bool logic_op = false;
    bool bc = false;                        // BC1-3 and BC7 images
    bool cull_distance = false, clip_distance = false;      // in vertex shaders
    float anisotropy = 1.0f;                // samplers' most (1: none)
    std::uint32_t samples = 1;              // multisampled passes, resolved as they end: the counts, a bit each
    bool load_none = false, store_none = false;             // Load::kNone, Store::kNone
    /* Depth and stencil and strides are made into pipelines, not set by the
       commands (Vulkan without extended dynamic state). */
    bool states_in_pipelines = false;
    /* Memory::kHost is copied to the GPU, not shared: what is written once
       and read often is said (Device::HostWrote). */
    bool copies_host_memory = false;
    /* A pass clears its images whole, whatever its area (Direct3D 11). */
    bool clears_whole_images = false;
    bool labels = false;                    // Commands::LabelBegin is shown somewhere
    std::uint64_t local_memory = 0;         // the largest heap of the GPU's own, bytes (Direct3D 11: a number for all)
    std::uint64_t card_memory = 0;          // what the GPU has, as the system says it (0: not known)
};

class Device {
public:
    virtual ~Device() = default;
    const Caps& caps() const { return caps_; }

    /* An image with its memory; `image` null when not made. kNoMemory: the
       GPU's is short - LetGoSpareMemory after what can go went, and once more. */
    virtual Made MakeImage(const ImageDesc& desc, Image* image) = 0;
    virtual View MakeView(Image image, Format format, std::uint32_t aspects, std::uint32_t levels) = 0;
    /* `mapped`: a kHost buffer's memory. Null where there is none. */
    virtual Buffer MakeBuffer(std::uint64_t bytes, std::uint32_t use, Memory memory, void** mapped = nullptr) = 0;
    virtual void HostWrote(Buffer buffer, std::uint64_t offset, std::uint64_t bytes) = 0;
    /* The images' memory kept for others like them, back to the driver;
       how many blocks are left. */
    virtual std::size_t LetGoSpareMemory() = 0;
    virtual std::size_t MemoryBlocks() const = 0;

    virtual Sampler MakeSampler(const SamplerDesc& desc) = 0;
    /* A shader, as SPIR-V 1.3 (its entry point main); an implementation may
       have its own form of it, found by these words. */
    virtual Shader MakeShader(const std::uint32_t* words, std::size_t bytes) = 0;
    virtual SetLayout MakeSetLayout(const SetLayoutEntry* entries, std::uint32_t count) = 0;
    virtual SetPool MakeSetPool(std::uint32_t sets, const SetPoolSize* sizes, std::uint32_t count, bool sets_freed) = 0;
    virtual void ResetSetPool(SetPool pool) = 0;
    virtual Set MakeSet(SetPool pool, SetLayout layout) = 0;                    // null: the pool is full
    virtual void FreeSet(SetPool pool, Set set) = 0;
    virtual void WriteSet(Set set, const SetWrite* writes, std::uint32_t count) = 0;     // 8 at most
    virtual PipelineLayout MakePipelineLayout(const SetLayout* sets, std::uint32_t set_count, const PushRange* pushes,
                                              std::uint32_t push_count) = 0;

    /* Pipelines, from any thread. `cache` may be null. A compute shader's
       specialisation constants are numbered from 0. */
    virtual Pipeline MakeGraphicsPipeline(const GraphicsDesc& desc, PipelineCache cache) = 0;
    virtual Pipeline MakeComputePipeline(Shader shader, PipelineLayout layout, PipelineCache cache,
                                         const std::uint32_t* constants = nullptr, std::uint32_t constant_count = 0) = 0;
    /* From what a run before left (PipelineCacheData), taken or not. */
    virtual PipelineCache MakePipelineCache(const void* data, std::size_t bytes) = 0;
    virtual std::vector<char> PipelineCacheData(PipelineCache cache) = 0;       // any thread

    // Each takes null, too.
    virtual void Destroy(Image image) = 0;
    virtual void Destroy(View view) = 0;
    virtual void Destroy(Buffer buffer) = 0;
    virtual void Destroy(Sampler sampler) = 0;
    virtual void Destroy(Shader shader) = 0;
    virtual void Destroy(SetLayout layout) = 0;
    virtual void Destroy(SetPool pool) = 0;
    virtual void Destroy(PipelineLayout layout) = 0;
    virtual void Destroy(Pipeline pipeline) = 0;
    virtual void Destroy(PipelineCache cache) = 0;

    /* An image and its state as the display that shares the device takes
       them (GsRenderer::DisplayTarget). */
    virtual std::uint64_t NativeImage(Image image) const = 0;
    virtual int NativeState(State state) const = 0;

    /* Records into the open command list (opening one if none is), to run at
       the next Submit: a frame's work goes to the GPU in one submission. A
       pass left open (RecordInPass) is ended first. */
    template <typename F>
    void Record(F&& record) {
        RecordInPass([&](Commands* c) {
            if (end_pass) end_pass(c);
            record(c);
        });
    }
    /* The same, leaving a pass a previous call left open: for draws that
       continue it (end_pass says how to end one). */
    template <typename F>
    void RecordInPass(F&& record) {
        if (Commands* c = Open()) record(c);
    }
    std::function<void(Commands*)> end_pass;
    /* Runs what has been recorded and waits for it, and for everything Flush
       handed over before; then what was waiting for that (AfterSubmit:
       freeing staging buffers, say) runs. */
    virtual bool Submit(const char* why = "other") = 0;
    /* Hands what has been recorded to the GPU without waiting for it, so
       that the GPU works while the CPU goes on: the next recording goes into
       the next of kSlots command lists (waiting only if that one is still
       running). What waited on the work handed over runs once it has run. */
    virtual bool Flush() = 0;
    /* Records with `record`, submits, and waits for it to finish. */
    template <typename F>
    bool Run(F&& record, const char* why = "other") {
        Record(std::forward<F>(record));
        return Submit(why);
    }
    void AfterSubmit(std::function<void()> done) { after_submit_.push_back(std::move(done)); }
    /* The GPU done with everything, the display's work too. */
    virtual void WaitIdle() = 0;
    /* Counts command lists begun: what was set in one is not in the next. */
    std::uint64_t recording_id() const { return recordings_; }
    static constexpr int kSlots = 3;
    /* The command list recording goes into (or will). */
    int slot() const { return current_; }
    /* A command list of this slot's, begun to continue a pass into an RGBA8
       colour and a depth-stencil (Pass::secondary): free again once the
       slot's own is. Null where there is none. */
    virtual Commands* BeginSecondary() = 0;

    /* PS2HOST_GPU_PROFILE: the GPU's time since the last mark (or the
       command list's start) counted as `kind` (gpu_shared.h), a draw's with
       its tag - a timestamp as the work before it ends. */
    void Mark(Commands* c, int kind, std::uint32_t tag = 0, bool draw = false) {
        if (!profiling_) return;
        if (draw && by_part_) {
            waiting_ = true, waiting_kind_ = kind, waiting_tag_ = tag;
            return;
        }
        MarkWaiting(c);
        WriteMark(c, kind, tag);
    }
    /* PS2HOST_GPU_PROFILE=parts: the draws one after another of one part are timed as one (a timestamp a draw keeps
       the GPU from working on several at once: a picture of many small draws took nearly twice as long, timed so). */
    void MarkBefore(Commands* c, std::uint32_t tag) {
        if (waiting_ && waiting_tag_ != tag) MarkWaiting(c);
    }
    /* PS2HOST_GPU_PIXELS: how many pixels the shader ran for in the draws between the two, counted by `tag`. */
    void CountPixels(Commands* c, bool begin, std::uint32_t tag) {
        if (counting_) WriteCount(c, begin, tag);
    }

protected:
    virtual Commands* Open() = 0;
    virtual void WriteMark(Commands* c, int kind, std::uint32_t tag) = 0;
    void MarkWaiting(Commands* c) {
        if (waiting_) waiting_ = false, WriteMark(c, waiting_kind_, waiting_tag_);
    }
    bool by_part_ = std::getenv("PS2HOST_GPU_PROFILE") && std::string(std::getenv("PS2HOST_GPU_PROFILE")) == "parts";
    bool waiting_ = false;
    int waiting_kind_ = 0;
    std::uint32_t waiting_tag_ = 0;
    virtual void WriteCount(Commands* c, bool begin, std::uint32_t tag) { (void)c, (void)begin, (void)tag; }
    Caps caps_;
    bool profiling_ = false, counting_ = false;
    std::uint64_t recordings_ = 0;
    int current_ = 0;
    std::vector<std::function<void()>> after_submit_;
};

}  // namespace gfx
}  // namespace ps2gpu

#endif  /* PS2GPU_GFX_H */
