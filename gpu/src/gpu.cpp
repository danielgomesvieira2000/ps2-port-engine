/*
 * VulkanGpu: an instance and a device with one graphics queue, no window.
 * Vulkan 1.3, else 1.2 (vk_device.cpp).
 */

#include "gpu_internal.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ps2gpu {

void SetGpuWaitObserver(GpuWaitObserver observer) { g_wait_observer = observer; }
namespace {
std::atomic<std::uint32_t> g_mesh_enhancements{0};
}
void SetMeshEnhancements(std::uint32_t bits) { g_mesh_enhancements.store(bits, std::memory_order_relaxed); }
std::uint32_t MeshEnhancements() { return g_mesh_enhancements.load(std::memory_order_relaxed); }
namespace {
std::atomic<std::uint32_t> g_msaa{1};
}
void SetGpuMsaa(std::uint32_t samples) { g_msaa.store(samples < 2 ? 1u : samples, std::memory_order_relaxed); }
namespace {
std::atomic<bool> g_whole_sprites{false};
}
void SetGpuWholeSprites(bool on) { g_whole_sprites.store(on, std::memory_order_relaxed); }
bool GpuWholeSprites() { return g_whole_sprites.load(std::memory_order_relaxed); }
namespace {
std::atomic<bool> g_edge_reach{true};
}
void SetGpuEdgeReach(bool on) { g_edge_reach.store(on, std::memory_order_relaxed); }
bool GpuEdgeReach() { return g_edge_reach.load(std::memory_order_relaxed); }
std::uint32_t GpuMsaa() { return g_msaa.load(std::memory_order_relaxed); }
void (*g_renderer_thread_start)() = nullptr;
void SetRendererThreadStart(void (*start)()) { g_renderer_thread_start = start; }

bool VulkanGpu::Init(std::string* error) {
    auto fail = [&](const char* what, VkResult r) {
        char text[160];
        std::snprintf(text, sizeof text, "%s failed (VkResult %d)", what, int(r));
        if (error) *error = text;
        return false;
    };
    VkResult r = volkInitialize();
    if (r != VK_SUCCESS) return fail("volkInitialize (is there a Vulkan driver?)", r);
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "ps2gpu";
    app.apiVersion = VkInstanceVersion();
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    std::vector<const char*> instance_extensions;
    VkDebugExtensions(&instance_extensions);
    ici.enabledExtensionCount = std::uint32_t(instance_extensions.size());
    ici.ppEnabledExtensionNames = instance_extensions.data();
    if ((r = vkCreateInstance(&ici, nullptr, &instance)) != VK_SUCCESS) return fail("vkCreateInstance", r);
    volkLoadInstance(instance);
    VkDebugStart(instance);

    std::uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    std::vector<VkPhysicalDevice> list(n);
    vkEnumeratePhysicalDevices(instance, &n, list.data());
    int best = -1;
    VkPath path = kVk13;
    bool baked = false;
    std::string passed_over;
    for (VkPhysicalDevice candidate : list) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(candidate, &p);
        VkPath candidate_path;
        bool candidate_baked = false;
        std::string why;
        if (!VkDevicePath(candidate, &candidate_path, &candidate_baked, &why)) {
            passed_over += std::string(passed_over.empty() ? "" : ", ") + p.deviceName + " (" + why + ")";
            continue;
        }
        std::uint32_t families = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, nullptr);
        std::vector<VkQueueFamilyProperties> props(families);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, props.data());
        for (std::uint32_t f = 0; f < families; ++f) {
            if (!(props[f].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
            const int score = VkDeviceScore(p);
            if (score > best) {
                best = score;
                gpu = candidate;
                family = f;
                path = candidate_path;
                baked = candidate_baked;
            }
            break;
        }
    }
    if (!gpu) {
        if (error) *error = "no Vulkan 1.1 device with a graphics queue" + (passed_over.empty() ? std::string()
                                                                         : "; passed over: " + passed_over);
        return false;
    }
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(gpu, &p);
    describe_ = std::string(p.deviceName) + " (" + VkPathName(path, baked) + ")";

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkDeviceSetup setup;
    setup.Fill(gpu, path, baked);
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &setup.features;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = std::uint32_t(setup.extensions.size());
    dci.ppEnabledExtensionNames = setup.extensions.data();
    if ((r = vkCreateDevice(gpu, &dci, nullptr, &device)) != VK_SUCCESS) return fail("vkCreateDevice", r);
    g_load_op_none = setup.load_none != nullptr;
    VkUseLegacyFunctions(path, baked);
    // Device functions stay the loader's (volkLoadInstance): they dispatch by
    // handle, so the window's device and this one can live side by side. volk
    // keeps one global table; loading a device into it would point the other
    // device's calls at this one's driver entries (--window with --gpu-shadow
    // crashed so).
    vkGetDeviceQueue(device, family, 0, &queue);

    FillCaps(setup.supported, setup.supported.dualSrcBlend == VK_TRUE);
    return MakeRing(error);
}

void VulkanGpu::FillCaps(const VkPhysicalDeviceFeatures& features, bool dual_source) {
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(gpu, &properties);
    caps_.dual_source = dual_source;                                    // dualSrcBlend: the GS's blending
    caps_.logic_op = features.logicOp == VK_TRUE;                       // FBMSK's partly masked channels
    caps_.bc = features.textureCompressionBC == VK_TRUE;                // texture packs' DDS uploaded as they are
    caps_.cull_distance = features.shaderCullDistance == VK_TRUE;       // native mesh draws (gs_mesh.vert)
    caps_.clip_distance = features.shaderClipDistance == VK_TRUE;       // their enhanced draws (gs_mesh_enhanced.glsl)
    // PS2HOST_GPU_AS=mali (a test): without what Arm's Mali lacks - neither distance, no BC textures - as a phone draws.
    if (const char* as = std::getenv("PS2HOST_GPU_AS"); as && std::string(as) == "mali")
        caps_.cull_distance = caps_.clip_distance = caps_.bc = false;
    // Anisotropy for texture packs' and ANISOTROPIC's samplers.
    if (features.samplerAnisotropy) caps_.anisotropy = properties.limits.maxSamplerAnisotropy;
    // (MSAA's passes, resolved as they end: the dynamic rendering path's alone)
    if (g_vk_path != kVk12RenderPass)
        caps_.samples = properties.limits.framebufferColorSampleCounts & properties.limits.framebufferDepthSampleCounts &
                        properties.limits.framebufferStencilSampleCounts;
    caps_.load_none = g_load_op_none;
    caps_.store_none = g_store_op_none;
    caps_.states_in_pipelines = g_vk_baked_states;
    caps_.labels = g_vk_labels;
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
    for (std::uint32_t i = 0; i < mp.memoryHeapCount; ++i)
        if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            caps_.local_memory = std::max<std::uint64_t>(caps_.local_memory, mp.memoryHeaps[i].size);
    caps_.card_memory = caps_.local_memory;
}

/* The command pool, the slots' command buffers and fences, the spare's, the timestamps. */
bool VulkanGpu::MakeRing(std::string* error) {
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family;
    if (vkCreateCommandPool(device, &pci, nullptr, &pool_) != VK_SUCCESS) {
        if (error) *error = "vkCreateCommandPool failed";
        return false;
    }
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool_;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    for (int i = 0; i < kSlots; ++i) {
        lists_[i] = std::make_unique<VulkanCommands>(*this);
        if (vkAllocateCommandBuffers(device, &cai, &lists_[i]->cmd) != VK_SUCCESS ||
            vkCreateFence(device, &fci, nullptr, &fences_[i]) != VK_SUCCESS) {
            if (error) *error = "no command buffer or fence";
            return false;
        }
    }
    spare_ = std::make_unique<VulkanCommands>(*this);
    if (vkAllocateCommandBuffers(device, &cai, &spare_->cmd) != VK_SUCCESS) spare_.reset();
    MakeTimestamps();
    if (g_vk_path == kVk12RenderPass && !MakeCompatiblePasses()) {
        if (error) *error = "vkCreateRenderPass failed";
        return false;
    }
    return true;
}

void VulkanGpu::MakeTimestamps() {
    // Only where the queue keeps time (timestampValidBits) and says how fast.
    std::uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, families.data());
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(gpu, &properties);
    if (family >= count || families[family].timestampValidBits == 0 || properties.limits.timestampPeriod <= 0)
        return;
    VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = 2 * kSlots;
    if (vkCreateQueryPool(device, &qci, nullptr, &timestamps_) != VK_SUCCESS) {
        timestamps_ = VK_NULL_HANDLE;
        return;
    }
    timestamp_ns_ = properties.limits.timestampPeriod;
    if (std::getenv("PS2HOST_GPU_PROFILE")) {
        qci.queryCount = kMarks * kSlots;
        if (vkCreateQueryPool(device, &qci, nullptr, &profile_) != VK_SUCCESS) profile_ = VK_NULL_HANDLE;
        profiling_ = profile_ != VK_NULL_HANDLE;
    }
    if (std::getenv("PS2HOST_GPU_PIXELS")) {
        VkPhysicalDeviceFeatures supported;
        vkGetPhysicalDeviceFeatures(gpu, &supported);
        qci.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
        qci.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
        qci.queryCount = kMarks * kSlots;
        if (supported.pipelineStatisticsQuery && vkCreateQueryPool(device, &qci, nullptr, &counts_) != VK_SUCCESS)
            counts_ = VK_NULL_HANDLE;
        counting_ = counts_ != VK_NULL_HANDLE;
    }
}

bool VulkanGpu::InitShared(VkInstance shared_instance, VkPhysicalDevice shared_gpu, VkDevice shared_device,
                           std::uint32_t shared_family, VkQueue shared_queue, bool shared_dual_source,
                           const std::string& describe, std::string* error) {
    owns_device = false;
    instance = shared_instance;
    gpu = shared_gpu;
    device = shared_device;
    family = shared_family;
    queue = shared_queue;
    describe_ = describe;
    VkPhysicalDeviceFeatures supported;                 // the Display enables these where there are (VkDeviceSetup)
    vkGetPhysicalDeviceFeatures(shared_gpu, &supported);
    FillCaps(supported, shared_dual_source);
    return MakeRing(error);
}

std::uint32_t VulkanGpu::FindMemory(std::uint32_t bits, VkMemoryPropertyFlags wanted) const {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
    for (std::uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & wanted) == wanted) return i;
    return ~0u;
}

VulkanGpu::~VulkanGpu() {
    if (device) {
        {
            std::lock_guard<std::mutex> hold(g_queue_lock);
            ps2gpu::WaitIdle(device);
        }
        for (auto& [key, framebuffer] : framebuffers_) vkDestroyFramebuffer(device, framebuffer, nullptr);
        for (auto& [key, pass] : render_passes_) vkDestroyRenderPass(device, pass, nullptr);
        for (VkDeviceMemory block : image_blocks_) vkFreeMemory(device, block, nullptr);
        for (VkFence f : fences_)
            if (f) vkDestroyFence(device, f, nullptr);
        if (timestamps_) vkDestroyQueryPool(device, timestamps_, nullptr);
        if (profile_) vkDestroyQueryPool(device, profile_, nullptr);
        if (counts_) vkDestroyQueryPool(device, counts_, nullptr);
        if (pool_) vkDestroyCommandPool(device, pool_, nullptr);
        if (owns_device) vkDestroyDevice(device, nullptr);
    }
    if (instance && owns_device) vkDestroyInstance(instance, nullptr);
}

void VulkanGpu::WaitIdle() {
    std::lock_guard<std::mutex> hold(g_queue_lock);
    ps2gpu::WaitIdle(device);
}

gfx::Commands* VulkanGpu::Open() {
    if (open_) return open_;
    spare_open_ = Lost();
    VulkanCommands* list = spare_open_ ? spare_.get() : lists_[current_].get();
    if (!list) return nullptr;                  // (none made: nothing recorded)
    const VkCommandBuffer cmd = list->cmd;
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin);
    open_ = list;
    ++recordings_;
    secondary_used_[spare_open_ ? kSlots : current_] = 0;
    if (timestamps_ && !spare_open_) {
        vkCmdResetQueryPool(cmd, timestamps_, 2 * std::uint32_t(current_), 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestamps_, 2 * std::uint32_t(current_));
    }
    if (profile_ && !spare_open_) {
        vkCmdResetQueryPool(cmd, profile_, std::uint32_t(current_) * kMarks, kMarks);
        marks_[current_].clear();
        tags_[current_].clear();
        Mark(open_, kProfOther);
    }
    if (counts_ && !spare_open_) {
        vkCmdResetQueryPool(cmd, counts_, std::uint32_t(current_) * kMarks, kMarks);
        count_tags_[current_].clear();
    }
    return open_;
}

void VulkanGpu::WriteCount(gfx::Commands* c, bool begin, std::uint32_t tag) {
    auto& tags = count_tags_[current_];
    if (!counts_ || spare_open_ || (begin && tags.size() >= kMarks)) return;
    if (begin) {
        vkCmdBeginQuery(Vk(c), counts_, std::uint32_t(current_) * kMarks + std::uint32_t(tags.size()), 0);
        tags.push_back(tag);
        count_open_ = true;
    } else if (count_open_) {
        vkCmdEndQuery(Vk(c), counts_, std::uint32_t(current_) * kMarks + std::uint32_t(tags.size()) - 1);
        count_open_ = false;
    }
}

void VulkanGpu::WriteMark(gfx::Commands* c, int kind, std::uint32_t tag) {
    if (!profile_ || spare_open_ || marks_[current_].size() >= kMarks) return;
    vkCmdWriteTimestamp(Vk(c), VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profile_,
                        std::uint32_t(current_) * kMarks + std::uint32_t(marks_[current_].size()));
    marks_[current_].push_back(kind);
    tags_[current_].push_back(tag);
}

gfx::Commands* VulkanGpu::BeginSecondary() {
    // (The device lost: the spare's own, never a slot's - those may be the GPU's still.)
    const int of = spare_open_ ? kSlots : current_;
    auto& list = secondaries_[of];
    if (secondary_used_[of] == list.size()) {
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool_;
        cai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        cai.commandBufferCount = 1;
        auto made = std::make_unique<VulkanCommands>(*this);
        if (vkAllocateCommandBuffers(device, &cai, &made->cmd) != VK_SUCCESS) return nullptr;
        list.push_back(std::move(made));
    }
    VulkanCommands* c = list[secondary_used_[of]++].get();
    vkResetCommandBuffer(c->cmd, 0);
    const VkFormat colour = VK_FORMAT_R8G8B8A8_UNORM, depth = VK_FORMAT_D32_SFLOAT_S8_UINT;
    VkCommandBufferInheritanceRenderingInfo rendering{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO};
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &colour;
    rendering.depthAttachmentFormat = depth;
    rendering.stencilAttachmentFormat = depth;
    rendering.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkCommandBufferInheritanceInfo inherit{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
    // (Without dynamic rendering, a compatible render pass: its subpass is what it continues.)
    if (const VkRenderPass pass = CompatiblePass(true)) inherit.renderPass = pass;
    else inherit.pNext = &rendering;
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT | VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
    begin.pInheritanceInfo = &inherit;
    vkBeginCommandBuffer(c->cmd, &begin);
    return c;
}

bool VulkanGpu::Retire(int slot, const char* why) {
    if (!in_flight_[slot]) return true;
    const auto start = std::chrono::steady_clock::now();
    const bool ok = WaitForFence(device, fences_[slot], why) == VK_SUCCESS;
    const auto end = std::chrono::steady_clock::now();
    const double waited = std::chrono::duration<double>(end - start).count();
    g_wait_seconds += waited;
    if (g_wait_observer && waited > 0.0001)
        g_wait_observer(why, std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count()),
                        std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count()));
    CountWait(why, waited);
    in_flight_[slot] = false;
    if (!ok) {                          // (the device lost: its queries hold nothing)
        stamped_[slot] = false;
        marks_[slot].clear();
        tags_[slot].clear();
    }
    if (stamped_[slot]) {
        std::uint64_t ticks[2] = {};
        if (vkGetQueryPoolResults(device, timestamps_, 2 * std::uint32_t(slot), 2, sizeof ticks, ticks,
                                  sizeof ticks[0], VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && ticks[1] > ticks[0])
            g_gpu_ns += std::uint64_t(double(ticks[1] - ticks[0]) * timestamp_ns_);
        stamped_[slot] = false;
    }
    if (profile_ && marks_[slot].size() > 1) {
        std::vector<std::uint64_t> ticks(marks_[slot].size());
        if (vkGetQueryPoolResults(device, profile_, std::uint32_t(slot) * kMarks, std::uint32_t(ticks.size()),
                                  ticks.size() * sizeof ticks[0], ticks.data(), sizeof ticks[0],
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            for (std::size_t i = 1; i < ticks.size(); ++i)
                if (ticks[i] > ticks[i - 1]) {
                    const std::uint64_t ns = std::uint64_t(double(ticks[i] - ticks[i - 1]) * timestamp_ns_);
                    g_profile_ns[marks_[slot][i]] += ns;
                    if (marks_[slot][i] == kProfDraw) {
                        std::lock_guard<std::mutex> hold(g_draw_ns_lock);
                        g_draw_ns[tags_[slot][i]] += ns;
                    }
                }
        marks_[slot].clear();
        tags_[slot].clear();
    }
    if (counts_ && ok && !count_tags_[slot].empty()) {
        std::vector<std::uint64_t> pixels(count_tags_[slot].size());
        if (vkGetQueryPoolResults(device, counts_, std::uint32_t(slot) * kMarks, std::uint32_t(pixels.size()),
                                  pixels.size() * sizeof pixels[0], pixels.data(), sizeof pixels[0],
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            std::lock_guard<std::mutex> hold(g_draw_ns_lock);
            for (std::size_t i = 0; i < pixels.size(); ++i) {
                DrawnPixels& d = g_draw_pixels[count_tags_[slot][i]];
                ++d.draws, d.pixels += pixels[i];
            }
        }
    }
    if (counts_) count_tags_[slot].clear();
    std::vector<std::function<void()>> done;
    done.swap(slot_done_[slot]);
    for (auto& f : done) f();
    return ok;
}

bool VulkanGpu::Flush() {
    if (!open_) return true;
    if (end_pass) end_pass(open_);
    Mark(open_, kProfOther);
    const VkCommandBuffer cmd = open_->cmd;
    open_ = nullptr;
    if (spare_open_ || Lost()) {
        // The device lost: nothing handed to it, and the ring where it is (a slot's command buffer begun before
        // the loss was never the GPU's: ended, it waits for the device's end). What waited on this work runs now.
        vkEndCommandBuffer(cmd);
        spare_open_ = false;
        std::vector<std::function<void()>> done;
        done.swap(after_submit_);
        for (auto& f : done) f();
        return false;
    }
    if (timestamps_) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestamps_, 2 * std::uint32_t(current_) + 1);
        stamped_[current_] = true;
    }
    vkEndCommandBuffer(cmd);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    vkResetFences(device, 1, &fences_[current_]);
    bool ok;
    {
        std::lock_guard<std::mutex> hold(g_queue_lock);
        const VkResult result = vkQueueSubmit(queue, 1, &submit, fences_[current_]);
        NoteResult(result);
        ok = result == VK_SUCCESS;
        static int told = 0;
        if (!ok && told++ < 3) std::fprintf(stderr, "[ps2gpu] vkQueueSubmit failed: %d (the device lost?)\n", int(result));
    }
    ++g_submits;
    in_flight_[current_] = ok;
    slot_done_[current_].swap(after_submit_);
    if (!ok) {                                      // nothing will run: nothing to wait for
        for (auto& f : slot_done_[current_]) f();
        slot_done_[current_].clear();
    }
    current_ = (current_ + 1) % kSlots;
    return Retire(current_, "a full ring") && ok;
}

bool VulkanGpu::Submit(const char* why) {
    bool ok = Flush();
    // Oldest first: current_ is free, the one after it was handed over first.
    for (int i = 1; i <= kSlots; ++i) ok = Retire((current_ + i) % kSlots, why) && ok;
    std::vector<std::function<void()>> done;        // waited on nothing recorded
    done.swap(after_submit_);
    for (auto& f : done) f();
    return ok;
}

std::unique_ptr<GsRenderer> CreateGsRenderer(Gpu& gpu, std::string* error) {
    if (gpu.api() == Gpu::Api::kD3D11) return CreateD3D11GsRenderer(gpu, error);
    return MakeGsRenderer(static_cast<VulkanGpu&>(gpu), error);
}

std::unique_ptr<Gpu> CreateGpu(std::string* error) {
    auto gpu = std::make_unique<VulkanGpu>();
    if (!gpu->Init(error)) return nullptr;
    return gpu;
}

}  // namespace ps2gpu
