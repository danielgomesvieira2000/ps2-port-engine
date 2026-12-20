/*
 * VulkanGpu: an instance and a device with one graphics queue, no window.
 * Vulkan 1.3, else 1.2 (vk_device.cpp).
 */

#include "gpu_internal.h"
#include "video_yuv_comp.h"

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

#ifdef __APPLE__
    // MoltenVK is a portability driver: the loader lists it only for an
    // instance that asks for portability enumeration.
    {
        std::uint32_t count = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
        std::vector<VkExtensionProperties> offered(count);
        vkEnumerateInstanceExtensionProperties(nullptr, &count, offered.data());
        for (const VkExtensionProperties& e : offered) {
            if (std::strcmp(e.extensionName, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) != 0) continue;
            instance_extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            ici.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
            break;
        }
    }
#endif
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
    dual_source = setup.supported.dualSrcBlend == VK_TRUE;
    logic_op = setup.supported.logicOp == VK_TRUE;
    bc = setup.supported.textureCompressionBC == VK_TRUE;
    cull_distance = setup.supported.shaderCullDistance == VK_TRUE;
    clip_distance = setup.supported.shaderClipDistance == VK_TRUE;
    if (setup.supported.samplerAnisotropy) anisotropy = p.limits.maxSamplerAnisotropy;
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

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family;
    if ((r = vkCreateCommandPool(device, &pci, nullptr, &pool)) != VK_SUCCESS)
        return fail("vkCreateCommandPool", r);
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = kSlots;
    if ((r = vkAllocateCommandBuffers(device, &cai, cmds)) != VK_SUCCESS)
        return fail("vkAllocateCommandBuffers", r);
    cmd = cmds[0];
    MakeSpare();
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    for (VkFence& f : fences)
        if ((r = vkCreateFence(device, &fci, nullptr, &f)) != VK_SUCCESS) return fail("vkCreateFence", r);
    MakeTimestamps();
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
    dual_source = shared_dual_source;
    VkPhysicalDeviceFeatures supported;                 // the Display enables these where there are (VkDeviceSetup)
    vkGetPhysicalDeviceFeatures(shared_gpu, &supported);
    logic_op = supported.logicOp == VK_TRUE;
    bc = supported.textureCompressionBC == VK_TRUE;
    cull_distance = supported.shaderCullDistance == VK_TRUE;
    clip_distance = supported.shaderClipDistance == VK_TRUE;
    // Anisotropy for texture packs' and ANISOTROPIC's samplers, as the
    // headless device has it (a window's device kept 1: no anisotropy).
    if (supported.samplerAnisotropy) {
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(shared_gpu, &properties);
        anisotropy = properties.limits.maxSamplerAnisotropy;
    }
    describe_ = describe;
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family;
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateCommandPool(device, &pci, nullptr, &pool) != VK_SUCCESS) {
        if (error) *error = "vkCreateCommandPool failed";
        return false;
    }
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = kSlots;
    bool made = vkAllocateCommandBuffers(device, &cai, cmds) == VK_SUCCESS;
    for (VkFence& f : fences) made = made && vkCreateFence(device, &fci, nullptr, &f) == VK_SUCCESS;
    if (!made) {
        if (error) *error = "no command buffer or fence";
        return false;
    }
    cmd = cmds[0];
    MakeSpare();
    MakeTimestamps();
    return true;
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
            WaitIdle(device);
        }
        for (VkFence f : fences)
            if (f) vkDestroyFence(device, f, nullptr);
        if (timestamps_) vkDestroyQueryPool(device, timestamps_, nullptr);
        if (profile_) vkDestroyQueryPool(device, profile_, nullptr);
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (owns_device) vkDestroyDevice(device, nullptr);
    }
    if (instance && owns_device) vkDestroyInstance(instance, nullptr);
}

std::unique_ptr<Gpu> CreateGpu(std::string* error) {
    auto gpu = std::make_unique<VulkanGpu>();
    if (!gpu->Init(error)) return nullptr;
    return gpu;
}

bool ConvertYuv420OnGpu(Gpu& base_gpu, const std::uint8_t* y, std::uint32_t y_stride,
                        const std::uint8_t* cb, const std::uint8_t* cr, std::uint32_t c_stride,
                        std::uint32_t width, std::uint32_t height, bool nearest_chroma,
                        std::vector<std::uint32_t>* out_rgba) {
    if (base_gpu.api() != Gpu::Api::kVulkan || !y || !cb || !cr || !out_rgba || width < 2 || height < 2) return false;
    VulkanGpu& vg = static_cast<VulkanGpu&>(base_gpu);
    VkDevice dev = vg.device;
    const std::uint32_t cw = (width + 1u) / 2u, ch = (height + 1u) / 2u;
    const VkDeviceSize y_bytes = VkDeviceSize(width) * height;
    const VkDeviceSize c_bytes = VkDeviceSize(cw) * ch;
    const VkDeviceSize in_bytes = y_bytes + c_bytes * 2;
    const VkDeviceSize out_bytes = VkDeviceSize(width) * height * 4;

    VkBuffer in_buf = VK_NULL_HANDLE, out_buf = VK_NULL_HANDLE;
    VkDeviceMemory in_mem = VK_NULL_HANDLE, out_mem = VK_NULL_HANDLE;
    VkImage planes[3] = {}, out_img = VK_NULL_HANDLE;
    VkDeviceMemory plane_mem[3] = {}, out_img_mem = VK_NULL_HANDLE;
    VkImageView plane_views[3] = {}, out_img_view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;

    auto cleanup = [&] {
        if (fence) vkDestroyFence(dev, fence, nullptr);
        if (cmd) vkFreeCommandBuffers(dev, vg.pool, 1, &cmd);
        if (pipeline) vkDestroyPipeline(dev, pipeline, nullptr);
        if (pipe_layout) vkDestroyPipelineLayout(dev, pipe_layout, nullptr);
        if (desc_pool) vkDestroyDescriptorPool(dev, desc_pool, nullptr);
        if (set_layout) vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
        if (sampler) vkDestroySampler(dev, sampler, nullptr);
        if (out_img_view) vkDestroyImageView(dev, out_img_view, nullptr);
        if (out_img) vkDestroyImage(dev, out_img, nullptr);
        if (out_img_mem) vkFreeMemory(dev, out_img_mem, nullptr);
        for (int i = 0; i < 3; ++i) {
            if (plane_views[i]) vkDestroyImageView(dev, plane_views[i], nullptr);
            if (planes[i]) vkDestroyImage(dev, planes[i], nullptr);
            if (plane_mem[i]) vkFreeMemory(dev, plane_mem[i], nullptr);
        }
        if (in_buf) vkDestroyBuffer(dev, in_buf, nullptr);
        if (in_mem) vkFreeMemory(dev, in_mem, nullptr);
        if (out_buf) vkDestroyBuffer(dev, out_buf, nullptr);
        if (out_mem) vkFreeMemory(dev, out_mem, nullptr);
    };

    auto make_buf = [&](VkDeviceSize sz, VkBufferUsageFlags usage, VkBuffer* buf, VkDeviceMemory* mem) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz;
        bci.usage = usage;
        if (vkCreateBuffer(dev, &bci, nullptr, buf) != VK_SUCCESS) return false;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, *buf, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = vg.FindMemory(req.memoryTypeBits,
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mai.memoryTypeIndex == ~0u || vkAllocateMemory(dev, &mai, nullptr, mem) != VK_SUCCESS) return false;
        return vkBindBufferMemory(dev, *buf, *mem, 0) == VK_SUCCESS;
    };

    auto make_img = [&](VkFormat fmt, VkImageUsageFlags usage, std::uint32_t w, std::uint32_t h,
                        VkImage* img, VkDeviceMemory* mem, VkImageView* view) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {w, h, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(dev, &ici, nullptr, img) != VK_SUCCESS) return false;
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(dev, *img, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = vg.FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mai.memoryTypeIndex == ~0u || vkAllocateMemory(dev, &mai, nullptr, mem) != VK_SUCCESS) return false;
        if (vkBindImageMemory(dev, *img, *mem, 0) != VK_SUCCESS) return false;
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = *img;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = fmt;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        return vkCreateImageView(dev, &vci, nullptr, view) == VK_SUCCESS;
    };

    auto barrier = [&](VkImage img, VkImageLayout old_l, VkImageLayout new_l, VkAccessFlags src_a, VkAccessFlags dst_a,
                       VkPipelineStageFlags src_s, VkPipelineStageFlags dst_s) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = src_a;
        b.dstAccessMask = dst_a;
        b.oldLayout = old_l;
        b.newLayout = new_l;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, src_s, dst_s, 0, 0, nullptr, 0, nullptr, 1, &b);
    };

    if (!make_buf(in_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &in_buf, &in_mem) ||
        !make_buf(out_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &out_buf, &out_mem) ||
        !make_img(VK_FORMAT_R8_UNORM, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, width, height,
                  &planes[0], &plane_mem[0], &plane_views[0]) ||
        !make_img(VK_FORMAT_R8_UNORM, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, cw, ch,
                  &planes[1], &plane_mem[1], &plane_views[1]) ||
        !make_img(VK_FORMAT_R8_UNORM, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, cw, ch,
                  &planes[2], &plane_mem[2], &plane_views[2]) ||
        !make_img(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, width, height,
                  &out_img, &out_img_mem, &out_img_view)) {
        cleanup();
        return false;
    }

    void* mapped = nullptr;
    if (vkMapMemory(dev, in_mem, 0, in_bytes, 0, &mapped) != VK_SUCCESS) {
        cleanup();
        return false;
    }
    auto* dst = static_cast<std::uint8_t*>(mapped);
    for (std::uint32_t r = 0; r < height; ++r)
        std::memcpy(dst + std::size_t(r) * width, y + std::size_t(r) * y_stride, width);
    for (std::uint32_t r = 0; r < ch; ++r) {
        std::memcpy(dst + y_bytes + std::size_t(r) * cw, cb + std::size_t(r) * c_stride, cw);
        std::memcpy(dst + y_bytes + c_bytes + std::size_t(r) * cw, cr + std::size_t(r) * c_stride, cw);
    }
    vkUnmapMemory(dev, in_mem);

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkDescriptorSetLayoutBinding bindings[4] = {};
    for (std::uint32_t i = 0; i < 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    bindings[3].binding = 3;
    bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[3].descriptorCount = 1;
    bindings[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    lci.bindingCount = 4;
    lci.pBindings = bindings;
    const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3},
                                           {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 1;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = sizes;
    const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VkShaderModule module = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = sizeof spirv_video_yuv_comp;
    smi.pCode = spirv_video_yuv_comp;

    if (vkCreateSampler(dev, &sci, nullptr, &sampler) != VK_SUCCESS ||
        vkCreateDescriptorSetLayout(dev, &lci, nullptr, &set_layout) != VK_SUCCESS ||
        vkCreateDescriptorPool(dev, &dpi, nullptr, &desc_pool) != VK_SUCCESS) {
        cleanup();
        return false;
    }
    pli.pSetLayouts = &set_layout;
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = desc_pool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &set_layout;
    if (vkAllocateDescriptorSets(dev, &dai, &desc_set) != VK_SUCCESS ||
        vkCreatePipelineLayout(dev, &pli, nullptr, &pipe_layout) != VK_SUCCESS ||
        vkCreateShaderModule(dev, &smi, nullptr, &module) != VK_SUCCESS) {
        if (module) vkDestroyShaderModule(dev, module, nullptr);
        cleanup();
        return false;
    }
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = pipe_layout;
    const VkResult pr = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipeline);
    vkDestroyShaderModule(dev, module, nullptr);
    if (pr != VK_SUCCESS) {
        cleanup();
        return false;
    }

    VkDescriptorImageInfo infos[4] = {};
    for (int i = 0; i < 3; ++i) infos[i] = {sampler, plane_views[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    infos[3] = {VK_NULL_HANDLE, out_img_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[4] = {};
    for (std::uint32_t i = 0; i < 4; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = desc_set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType =
            i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[i].pImageInfo = &infos[i];
    }
    vkUpdateDescriptorSets(dev, 4, writes, 0, nullptr);

    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = vg.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkAllocateCommandBuffers(dev, &cai, &cmd) != VK_SUCCESS || vkCreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS) {
        cleanup();
        return false;
    }

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    const VkDeviceSize offsets[3] = {0, y_bytes, y_bytes + c_bytes};
    const std::uint32_t pw[3] = {width, cw, cw};
    const std::uint32_t ph[3] = {height, ch, ch};
    for (int i = 0; i < 3; ++i) {
        barrier(planes[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy copy{};
        copy.bufferOffset = offsets[i];
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {pw[i], ph[i], 1};
        vkCmdCopyBufferToImage(cmd, in_buf, planes[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        barrier(planes[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    barrier(out_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &desc_set, 0, nullptr);
    const struct {
        std::int32_t size[2];
        std::uint32_t flags;
        std::uint32_t pad;
    } params{{std::int32_t(width), std::int32_t(height)}, nearest_chroma ? 1u : 0u, 0u};
    vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, &params);
    vkCmdDispatch(cmd, (width + 7) / 8, (height + 7) / 8, 1);
    barrier(out_img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy readback{};
    readback.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    readback.imageExtent = {width, height, 1};
    vkCmdCopyImageToBuffer(cmd, out_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out_buf, 1, &readback);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    {
        std::lock_guard<std::mutex> hold(g_queue_lock);
        if (vkQueueSubmit(vg.queue, 1, &si, fence) != VK_SUCCESS) {
            cleanup();
            return false;
        }
    }
    if (WaitForFence(dev, fence, "video YUV test") != VK_SUCCESS) {
        cleanup();
        return false;
    }

    void* out_mapped = nullptr;
    if (vkMapMemory(dev, out_mem, 0, out_bytes, 0, &out_mapped) != VK_SUCCESS) {
        cleanup();
        return false;
    }
    out_rgba->resize(std::size_t(width) * height);
    std::memcpy(out_rgba->data(), out_mapped, out_bytes);
    vkUnmapMemory(dev, out_mem);
    cleanup();
    return true;
}

}  // namespace ps2gpu
