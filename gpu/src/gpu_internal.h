/* The Vulkan objects behind ps2gpu::Gpu, for the library's own sources. */

#ifndef PS2GPU_GPU_INTERNAL_H
#define PS2GPU_GPU_INTERNAL_H

#include <volk.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <string>
#include <utility>
#include <vector>

#include "gfx.h"
#include "gpu_shared.h"
#include "ps2gpu/gs_renderer.h"

namespace ps2gpu {

/* The one queue the renderer and the display share: Vulkan wants its
   submissions, presents and the device's wait-idle from one thread at a
   time, and the display presents from a thread of its own. */
inline std::mutex g_queue_lock;
inline void NoteResult(VkResult result) {
    if (result == VK_ERROR_DEVICE_LOST && !g_device_lost.exchange(true))
        std::fprintf(stderr, "[ps2gpu] the GPU's device was lost (VK_ERROR_DEVICE_LOST)\n");
}
/* The longest a submission's work is waited for: past it the GPU hangs without saying so, and the device counts as
   lost (made again, as one the driver says is) rather than the game waiting for good. */
constexpr std::uint64_t kGpuHangNanoseconds = 15'000'000'000ull;
/* A fence waited for no longer than that, and not at all on a lost device (VK_ERROR_DEVICE_LOST then; a time-out
   counts the device lost). */
inline VkResult WaitForFence(VkDevice device, VkFence fence, const char* why) {
    if (Lost()) return VK_ERROR_DEVICE_LOST;
    const VkResult result = vkWaitForFences(device, 1, &fence, VK_TRUE, kGpuHangNanoseconds);
    NoteResult(result);
    if (result == VK_TIMEOUT && !g_device_lost.exchange(true))
        std::fprintf(stderr, "[ps2gpu] the GPU answered nothing for %d s (%s): its device counted as lost\n",
                     int(kGpuHangNanoseconds / 1'000'000'000ull), why);
    return result == VK_TIMEOUT ? VK_ERROR_DEVICE_LOST : result;
}
/* The device's wait for all its work, not asked of a lost one (a hung GPU's may never return). The caller holds
   g_queue_lock where another thread may submit. */
inline void WaitIdle(VkDevice device) {
    if (!Lost()) NoteResult(vkDeviceWaitIdle(device));
}
/* The device takes VK_ATTACHMENT_LOAD_OP_NONE (VK_EXT/KHR_load_store_op_none,
   enabled by the Display where offered): an attachment a pass never reads. */
inline bool g_load_op_none = false;

/* Which Vulkan the device draws with (vk_device.cpp): 1.3; 1.2 with
   VK_KHR_dynamic_rendering; 1.1 or 1.2 with render passes (VulkanGpu's
   BeginRenderPass). PS2HOST_VK_LEGACY=1|2 takes the second or third on a 1.3 GPU. */
enum VkPath { kVk13, kVk12Dynamic, kVk12RenderPass };
inline VkPath g_vk_path = kVk13;
/* Without VK_EXT_extended_dynamic_state (older phones' drivers): depth's test,
   write and comparison, the stencil's and the ranges' stride made into the
   GS draws' pipelines rather than set per batch (gs_renderer.cpp's
   BakedPipelineFor). PS2HOST_VK_BAKED=1 takes it on any device. */
inline bool g_vk_baked_states = false;
/* VkImageFormatListCreateInfo may be chained (1.2, or VK_KHR_image_format_list
   enabled: VkDeviceSetup::Fill). */
inline bool g_image_format_list = true;
/* PS2HOST_VK_LABELS=1: VK_EXT_debug_utils on the instance (VkDebugExtensions
   adds it, VkDebugStart takes the validation layer's messages and prints
   them with the labels around them) - the renderer's batches each a labelled
   region (what they draw into and with), for the layer's messages and for
   RenderDoc's captures. Off, it costs a test a batch. */
inline bool g_vk_labels = false;
void VkDebugExtensions(std::vector<const char*>* extensions);
void VkDebugStart(VkInstance instance);
inline void VkLabelBegin(VkCommandBuffer cmd, const char* text) {
    if (!g_vk_labels) return;
    VkDebugUtilsLabelEXT label{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
    label.pLabelName = text;
    vkCmdBeginDebugUtilsLabelEXT(cmd, &label);
}
inline void VkLabelEnd(VkCommandBuffer cmd) {
    if (g_vk_labels) vkCmdEndDebugUtilsLabelEXT(cmd);
}
/* VK_ATTACHMENT_STORE_OP_NONE can be used (1.3, dynamic rendering, or the
   load_store_op_none extensions). */
inline bool g_store_op_none = true;
const char* VkPathName(VkPath path, bool baked = false);
int VkLegacyForced();                       // PS2HOST_VK_LEGACY: 0, 1 or 2
std::uint32_t VkInstanceVersion();          // 1.2 when the legacy path is forced, else 1.3
int VkDeviceScore(const VkPhysicalDeviceProperties& p);      // PS2HOST_GPU's, then a discrete GPU
/* Whether `gpu` can draw the GS, and on which path (`baked`: without extended
   dynamic state); why not, when not. */
bool VkDevicePath(VkPhysicalDevice gpu, VkPath* path, bool* baked, std::string* why);
/* What a device on a path is made with: its features' chain (features, for
   VkDeviceCreateInfo::pNext) and its extensions, to which a caller adds its
   own. Not to be copied (the chain points into it). */
struct VkDeviceSetup {
    VkDeviceSetup() = default;
    VkDeviceSetup(const VkDeviceSetup&) = delete;
    VkDeviceSetup& operator=(const VkDeviceSetup&) = delete;
    void Fill(VkPhysicalDevice gpu, VkPath path, bool baked);
    VkPhysicalDeviceFeatures supported{};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceDynamicRenderingFeaturesKHR dynamic_rendering{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR};
    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT dynamic_state{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT};
    std::vector<const char*> extensions;
    const char* load_none = nullptr;        // a load_store_op_none extension, if offered
};
/* After the device is made: the path taken, and on 1.2 the core names the
   renderer calls pointed at the extensions' entries. */
void VkUseLegacyFunctions(VkPath path, bool baked);

/* gfx's handles as Vulkan's: the same number, but an image's and a buffer's, which are objects (with their memory). */
struct gfx::ImageObject {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    // Where in `memory` (ImageMemory: a piece of a block, of a size class - class 0 its own allocation), and of which
    // memory type.
    VkDeviceSize offset = 0;
    std::uint32_t piece_class = 0, memory_type = 0;
};
struct gfx::BufferObject {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    bool mapped = false;
};
inline VkImage Vk(gfx::Image i) { return i ? i->image : VK_NULL_HANDLE; }
inline VkBuffer Vk(gfx::Buffer b) { return b ? b->buffer : VK_NULL_HANDLE; }
#define PS2GPU_SAME_HANDLE(Name, Type)                                         \
    inline Type Vk(gfx::Name h) { return reinterpret_cast<Type>(h); }          \
    inline gfx::Name Gfx(Type h) { return reinterpret_cast<gfx::Name>(h); }
PS2GPU_SAME_HANDLE(View, VkImageView)
PS2GPU_SAME_HANDLE(Sampler, VkSampler)
PS2GPU_SAME_HANDLE(Shader, VkShaderModule)
PS2GPU_SAME_HANDLE(SetLayout, VkDescriptorSetLayout)
PS2GPU_SAME_HANDLE(SetPool, VkDescriptorPool)
PS2GPU_SAME_HANDLE(Set, VkDescriptorSet)
PS2GPU_SAME_HANDLE(PipelineLayout, VkPipelineLayout)
PS2GPU_SAME_HANDLE(Pipeline, VkPipeline)
PS2GPU_SAME_HANDLE(PipelineCache, VkPipelineCache)
#undef PS2GPU_SAME_HANDLE

class VulkanGpu;

/* A command buffer (gfx_vulkan.cpp). */
class VulkanCommands final : public gfx::Commands {
public:
    explicit VulkanCommands(VulkanGpu& gpu) : g_(gpu) {}
    VkCommandBuffer cmd = VK_NULL_HANDLE;

    void Barrier(gfx::Scope before, gfx::Scope after) override;
    void Move(gfx::Image image, std::uint32_t aspects, std::uint32_t levels, gfx::State from, gfx::State to,
              gfx::Stage readers) override;
    void FillBuffer(gfx::Buffer to, std::uint64_t offset, std::uint64_t bytes, std::uint32_t value) override;
    void UpdateBuffer(gfx::Buffer to, std::uint64_t offset, std::uint64_t bytes, const void* data) override;
    void CopyBuffer(gfx::Buffer from, std::uint64_t from_offset, gfx::Buffer to, std::uint64_t to_offset,
                    std::uint64_t bytes) override;
    void CopyToImage(gfx::Buffer from, gfx::Image to, const gfx::BufferImageCopy* copies, std::uint32_t count) override;
    void CopyToBuffer(gfx::Image from, gfx::Buffer to, const gfx::BufferImageCopy& copy) override;
    void CopyImage(gfx::Image from, gfx::Image to, const gfx::Rect& area, gfx::Offset by) override;
    void ClearColour(gfx::Image image, const float colour[4]) override;
    void ClearDepthStencil(gfx::Image image, float depth, std::uint32_t stencil) override;
    void Dispatch(std::uint32_t x, std::uint32_t y, std::uint32_t z) override;
    void BindPipeline(gfx::Point point, gfx::Pipeline pipeline) override;
    void BindSets(gfx::Point point, gfx::PipelineLayout layout, std::uint32_t first, std::uint32_t count,
                  const gfx::Set* sets, std::uint32_t offset_count, const std::uint32_t* offsets) override;
    void Push(gfx::PipelineLayout layout, std::uint32_t stages, std::uint32_t offset, std::uint32_t bytes,
              const void* data) override;
    void LabelBegin(const char* text) override { VkLabelBegin(cmd, text); }
    void LabelEnd() override { VkLabelEnd(cmd); }
    void BeginPass(const gfx::Pass& pass) override;
    void EndPass() override;
    void Execute(gfx::Commands* secondary) override;
    void SetViewport(const gfx::Viewport& viewport) override;
    void SetScissor(const gfx::Rect& rect) override;
    void SetDepthTest(bool on) override;
    void SetDepthWrite(bool on) override;
    void SetDepthCompare(gfx::Compare compare) override;
    void SetStencilTest(bool on) override;
    void SetStencil(const gfx::Stencil& stencil) override;
    void BindVertexBuffers(std::uint32_t count, const gfx::Buffer* buffers, const std::uint64_t* offsets,
                           const std::uint64_t* strides) override;
    void BindIndices(gfx::Buffer buffer, std::uint64_t offset) override;
    void Draw(std::uint32_t vertices, std::uint32_t first) override;
    void DrawIndexed(std::uint32_t indices, std::uint32_t first, std::int32_t base, std::uint32_t instances,
                     std::uint32_t first_instance) override;
    void End() override;

private:
    VulkanGpu& g_;
};
inline VkCommandBuffer Vk(gfx::Commands* c) { return static_cast<VulkanCommands*>(c)->cmd; }

/* A Vulkan device as the renderers draw with it: its frame ring (gpu.cpp), and gfx's objects (gfx_vulkan.cpp). */
class VulkanGpu final : public Gpu, public gfx::Device {
public:
    ~VulkanGpu() override;
    bool Init(std::string* error);
    /* On a device someone else made and keeps (a Display's): only the command
       pool, command buffers and fences are this one's own. */
    bool InitShared(VkInstance instance, VkPhysicalDevice gpu, VkDevice device, std::uint32_t family, VkQueue queue,
                    bool dual_source, const std::string& describe, std::string* error);
    std::string Describe() const override { return describe_; }
    std::uint32_t FindMemory(std::uint32_t bits, VkMemoryPropertyFlags wanted) const;

    gfx::Made MakeImage(const gfx::ImageDesc& desc, gfx::Image* image) override;
    gfx::View MakeView(gfx::Image image, gfx::Format format, std::uint32_t aspects, std::uint32_t levels) override;
    gfx::Buffer MakeBuffer(std::uint64_t bytes, std::uint32_t use, gfx::Memory memory, void** mapped = nullptr) override;
    void HostWrote(gfx::Buffer buffer, std::uint64_t offset, std::uint64_t bytes) override;
    std::size_t LetGoSpareMemory() override;
    std::size_t MemoryBlocks() const override { return image_blocks_.size(); }
    gfx::Sampler MakeSampler(const gfx::SamplerDesc& desc) override;
    gfx::Shader MakeShader(const std::uint32_t* words, std::size_t bytes) override;
    gfx::SetLayout MakeSetLayout(const gfx::SetLayoutEntry* entries, std::uint32_t count) override;
    gfx::SetPool MakeSetPool(std::uint32_t sets, const gfx::SetPoolSize* sizes, std::uint32_t count,
                             bool sets_freed) override;
    void ResetSetPool(gfx::SetPool pool) override;
    gfx::Set MakeSet(gfx::SetPool pool, gfx::SetLayout layout) override;
    void FreeSet(gfx::SetPool pool, gfx::Set set) override;
    void WriteSet(gfx::Set set, const gfx::SetWrite* writes, std::uint32_t count) override;
    gfx::PipelineLayout MakePipelineLayout(const gfx::SetLayout* sets, std::uint32_t set_count,
                                           const gfx::PushRange* pushes, std::uint32_t push_count) override;
    gfx::Pipeline MakeGraphicsPipeline(const gfx::GraphicsDesc& desc, gfx::PipelineCache cache) override;
    gfx::Pipeline MakeComputePipeline(gfx::Shader shader, gfx::PipelineLayout layout, gfx::PipelineCache cache,
                                      const std::uint32_t* constants = nullptr, std::uint32_t constant_count = 0) override;
    gfx::PipelineCache MakePipelineCache(const void* data, std::size_t bytes) override;
    std::vector<char> PipelineCacheData(gfx::PipelineCache cache) override;
    void Destroy(gfx::Image image) override;
    void Destroy(gfx::View view) override;
    void Destroy(gfx::Buffer buffer) override;
    void Destroy(gfx::Sampler sampler) override;
    void Destroy(gfx::Shader shader) override;
    void Destroy(gfx::SetLayout layout) override;
    void Destroy(gfx::SetPool pool) override;
    void Destroy(gfx::PipelineLayout layout) override;
    void Destroy(gfx::Pipeline pipeline) override;
    void Destroy(gfx::PipelineCache cache) override;
    std::uint64_t NativeImage(gfx::Image image) const override { return reinterpret_cast<std::uint64_t>(Vk(image)); }
    int NativeState(gfx::State state) const override;

    bool Submit(const char* why = "other") override;
    bool Flush() override;
    void WaitIdle() override;
    gfx::Commands* BeginSecondary() override;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    std::uint32_t family = 0;
    VkQueue queue = VK_NULL_HANDLE;
    bool owns_device = true;

private:
    friend class VulkanCommands;
    gfx::Commands* Open() override;
    void WriteMark(gfx::Commands* c, int kind, std::uint32_t tag) override;
    void WriteCount(gfx::Commands* c, bool begin, std::uint32_t tag) override;
    bool MakeRing(std::string* error);
    void FillCaps(const VkPhysicalDeviceFeatures& features, bool dual_source);

    std::string describe_;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    std::unique_ptr<VulkanCommands> lists_[kSlots];
    VkFence fences_[kSlots] = {};
    VulkanCommands* open_ = nullptr;        // being recorded into
    std::vector<std::unique_ptr<VulkanCommands>> secondaries_[kSlots + 1];     // BeginSecondary's (the last: the spare's)
    std::size_t secondary_used_[kSlots + 1] = {};
    /* The device lost (g_device_lost), what is recorded goes into this command buffer, never handed to the GPU: the
       slots' own may be the GPU's still (pending - not to be reset, begun or handed over again), and the renderer
       goes on as it would until the device is made again (Display::ResetDevice, and with it this). */
    std::unique_ptr<VulkanCommands> spare_;
    bool spare_open_ = false;           // the open recording is the spare's
    // Two timestamps a slot: as its command buffer starts and as it ends.
    VkQueryPool timestamps_ = VK_NULL_HANDLE;
    double timestamp_ns_ = 0;               // a tick, in nanoseconds
    bool stamped_[kSlots] = {};
    void MakeTimestamps();
    static constexpr std::uint32_t kMarks = 8192;
    VkQueryPool profile_ = VK_NULL_HANDLE;
    std::vector<int> marks_[kSlots];
    std::vector<std::uint32_t> tags_[kSlots];
    VkQueryPool counts_ = VK_NULL_HANDLE;           // PS2HOST_GPU_PIXELS
    std::vector<std::uint32_t> count_tags_[kSlots];
    bool count_open_ = false;
    bool in_flight_[kSlots] = {};
    std::vector<std::function<void()>> slot_done_[kSlots];
    /* Waits for a slot's work, if handed over, and runs what waited on it;
       the time it waited goes to `why`. */
    bool Retire(int slot, const char* why);

    /* Device-local memory for images: pieces of 64 MB blocks, a power of two
       (64 KB to 16 MB) each, kept for reuse once freed - the textures that
       come and go a frame (a full cache, a new area of a track) made no
       allocation of the driver's each (vkAllocateMemory goes to the system's
       kernel). Larger, an allocation of its own. */
    bool ImageMemory(const VkMemoryRequirements& req, std::uint32_t type, bool alone, gfx::ImageObject& image);
    void FreeImageMemory(const gfx::ImageObject& image);
    std::map<std::uint64_t, std::vector<std::pair<VkDeviceMemory, VkDeviceSize>>> image_pieces_;   // (type, class) -> free
    std::vector<VkDeviceMemory> image_blocks_;
    /* A block's pieces in use, and its kind's blocks: a block none of whose
       pieces is used goes back to the driver (one of each kind kept) - kept
       for ever, a long game's blocks of every size it had ever used came to
       the GPU's whole memory (8 GB, the TEXTURE FILTER changed a few times:
       each its textures' sizes), and its next image was not made (a texture
       white, MSAA's target missing). */
    struct BlockUse {
        std::uint64_t kind = 0;         // image_pieces_'s key
        std::uint32_t live = 0;
    };
    std::unordered_map<VkDeviceMemory, BlockUse> image_block_use_;
    std::map<std::uint64_t, std::uint32_t> image_kind_blocks_;

    /* Render passes (kVk12RenderPass): a compatible one for each attachment
       set - [0] depth-stencil alone, [1] colour and depth-stencil - that
       pipelines and secondaries are made for; the ones begun, by their
       attachments' load and store ops; framebuffers by their views and size,
       dropped with their views (Destroy). */
    VkRenderPass compatible_passes_[2] = {};
    std::unordered_map<std::uint32_t, VkRenderPass> render_passes_;
    struct FramebufferKey {
        VkImageView colour, depth;
        std::uint32_t width, height;
        bool operator==(const FramebufferKey& o) const {
            return colour == o.colour && depth == o.depth && width == o.width && height == o.height;
        }
    };
    struct FramebufferKeyHash {
        std::size_t operator()(const FramebufferKey& k) const {
            return std::hash<const void*>()(reinterpret_cast<const void*>(k.colour)) * 31 ^
                   std::hash<const void*>()(reinterpret_cast<const void*>(k.depth)) ^
                   (std::size_t(k.width) << 20 | k.height);
        }
    };
    std::unordered_map<FramebufferKey, VkFramebuffer, FramebufferKeyHash> framebuffers_;
    VkRenderPass RenderPass(bool colour, std::uint32_t ops);
    bool MakeCompatiblePasses();
    /* What a pipeline or a secondary drawing into colour and depth (or depth
       alone) is made for: the compatible render pass on kVk12RenderPass,
       else none (dynamic rendering). */
    VkRenderPass CompatiblePass(bool colour) const {
        return g_vk_path == kVk12RenderPass ? compatible_passes_[colour ? 1 : 0] : VK_NULL_HANDLE;
    }
    void BeginRenderPass(VkCommandBuffer cmd, const gfx::Pass& pass);
};

}  // namespace ps2gpu

#endif  /* PS2GPU_GPU_INTERNAL_H */
