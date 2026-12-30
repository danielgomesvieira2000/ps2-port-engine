/*
 * gfx on Vulkan (gfx.h): VulkanGpu's objects - images and their memory,
 * buffers, sets, pipelines - and VulkanCommands. The device and the frame
 * ring are gpu.cpp's; which Vulkan it is, vk_device.cpp's.
 */

#include "gpu_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "ps2gpu/render_census.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {
/* PS2HOST_SPEED_LOG=1: a pipeline that took over 5 ms to make, told - on the drawing's thread the game's pictures stood. */
struct PipelineTime {
    const char* kind;
    std::chrono::steady_clock::time_point from = std::chrono::steady_clock::now();
    explicit PipelineTime(const char* k) : kind(k) {}
    ~PipelineTime() {
        static const bool on = std::getenv("PS2HOST_SPEED_LOG") != nullptr;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        if (on && ms > 5.0) std::fprintf(stderr, "[pipeline] a %s one made in %.0f ms\n", kind, ms);
    }
};
}  // namespace

namespace ps2gpu {

using render_census::Add;

namespace {

constexpr VkFormat kColourFormat = VK_FORMAT_R8G8B8A8_UNORM;
// Depth with stencil: the stencil carries the destination alpha test.
constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;

VkFormat FormatOf(gfx::Format f) {
    switch (f) {
        case gfx::Format::kNone: break;
        case gfx::Format::kRgba8: return VK_FORMAT_R8G8B8A8_UNORM;
        case gfx::Format::kR32Uint: return VK_FORMAT_R32_UINT;
        case gfx::Format::kR8Uint: return VK_FORMAT_R8_UINT;
        case gfx::Format::kRgba16Float: return VK_FORMAT_R16G16B16A16_SFLOAT;
        case gfx::Format::kBc1: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        case gfx::Format::kBc2: return VK_FORMAT_BC2_UNORM_BLOCK;
        case gfx::Format::kBc3: return VK_FORMAT_BC3_UNORM_BLOCK;
        case gfx::Format::kBc7: return VK_FORMAT_BC7_UNORM_BLOCK;
        case gfx::Format::kDepth32Stencil8: return kDepthFormat;
        case gfx::Format::kR8: return VK_FORMAT_R8_UNORM;
        case gfx::Format::kRg32Float: return VK_FORMAT_R32G32_SFLOAT;
        case gfx::Format::kRgb32Float: return VK_FORMAT_R32G32B32_SFLOAT;
        case gfx::Format::kRgba32Float: return VK_FORMAT_R32G32B32A32_SFLOAT;
    }
    return VK_FORMAT_UNDEFINED;
}

VkImageAspectFlags AspectsOf(std::uint32_t aspects) {
    return (aspects & gfx::kColour ? VK_IMAGE_ASPECT_COLOR_BIT : 0u) | (aspects & gfx::kDepth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0u) |
           (aspects & gfx::kStencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u);
}

VkShaderStageFlags StagesOf(std::uint32_t stages) {
    return (stages & gfx::kVertexStage ? VK_SHADER_STAGE_VERTEX_BIT : 0u) |
           (stages & gfx::kFragmentStage ? VK_SHADER_STAGE_FRAGMENT_BIT : 0u) |
           (stages & gfx::kComputeStage ? VK_SHADER_STAGE_COMPUTE_BIT : 0u);
}

VkImageLayout LayoutOf(gfx::State state) {
    switch (state) {
        case gfx::State::kUndefined: break;
        case gfx::State::kCopyFrom: return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        case gfx::State::kCopyTo: return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        case gfx::State::kSampled: return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        case gfx::State::kDepthSampled: return VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        case gfx::State::kStorage: return VK_IMAGE_LAYOUT_GENERAL;
        case gfx::State::kColourTarget: return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        case gfx::State::kDepthTarget: return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    }
    return VK_IMAGE_LAYOUT_UNDEFINED;
}

VkDescriptorType TypeOf(gfx::Binding kind) {
    switch (kind) {
        case gfx::Binding::kSampledImage: break;
        case gfx::Binding::kStorageImage: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        case gfx::Binding::kStorageBuffer: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        case gfx::Binding::kStorageBufferDynamic: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
    }
    return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
}

VkCompareOp CompareOf(gfx::Compare c) {
    switch (c) {
        case gfx::Compare::kNever: break;
        case gfx::Compare::kAlways: return VK_COMPARE_OP_ALWAYS;
        case gfx::Compare::kGreaterOrEqual: return VK_COMPARE_OP_GREATER_OR_EQUAL;
        case gfx::Compare::kGreater: return VK_COMPARE_OP_GREATER;
        case gfx::Compare::kEqual: return VK_COMPARE_OP_EQUAL;
    }
    return VK_COMPARE_OP_NEVER;
}

VkBlendFactor FactorOf(gfx::Factor f) {
    switch (f) {
        case gfx::Factor::kZero: break;
        case gfx::Factor::kOne: return VK_BLEND_FACTOR_ONE;
        case gfx::Factor::kSourceAlpha: return VK_BLEND_FACTOR_SRC_ALPHA;
        case gfx::Factor::kOneMinusSourceAlpha: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case gfx::Factor::kDestAlpha: return VK_BLEND_FACTOR_DST_ALPHA;
        case gfx::Factor::kOneMinusDestAlpha: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        case gfx::Factor::kSecondAlpha: return VK_BLEND_FACTOR_SRC1_ALPHA;
        case gfx::Factor::kOneMinusSecondAlpha: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
        case gfx::Factor::kConstant: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    }
    return VK_BLEND_FACTOR_ZERO;
}

VkAttachmentLoadOp LoadOf(gfx::Load load) {
    static const VkAttachmentLoadOp kOps[4] = {VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_CLEAR,
                                               VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_LOAD_OP_NONE_EXT};
    return kOps[std::uint32_t(load) & 3];
}
VkAttachmentStoreOp StoreOf(gfx::Store store) {
    static const VkAttachmentStoreOp kOps[3] = {VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                                VK_ATTACHMENT_STORE_OP_NONE};
    return kOps[std::min(std::uint32_t(store) & 3, 2u)];
}

VkRect2D RectOf(const gfx::Rect& r) {
    return VkRect2D{{r.offset.x, r.offset.y}, {r.extent.width, r.extent.height}};
}

}  // namespace

int VulkanGpu::NativeState(gfx::State state) const { return int(LayoutOf(state)); }

/* ------------------------------------------------------ images, buffers */

gfx::Made VulkanGpu::MakeImage(const gfx::ImageDesc& desc, gfx::Image* made) {
    *made = nullptr;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = FormatOf(desc.format);
    ici.extent = {desc.width, desc.height, 1};
    ici.mipLevels = desc.levels;
    ici.arrayLayers = 1;
    ici.samples = VkSampleCountFlagBits(desc.samples);
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = (desc.use & gfx::kUseSampled ? VK_IMAGE_USAGE_SAMPLED_BIT : 0u) |
                (desc.use & gfx::kUseStorage ? VK_IMAGE_USAGE_STORAGE_BIT : 0u) |
                (desc.use & gfx::kUseColour ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : 0u) |
                (desc.use & gfx::kUseDepth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : 0u) |
                (desc.use & gfx::kUseCopyFrom ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u) |
                (desc.use & gfx::kUseCopyTo ? VK_IMAGE_USAGE_TRANSFER_DST_BIT : 0u);
    // The two formats named, so a driver can keep its compression.
    const VkFormat both[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R32_UINT};
    VkImageFormatListCreateInfo formats{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    formats.viewFormatCount = 2;
    formats.pViewFormats = both;
    if (desc.words) {
        ici.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        if (g_image_format_list) ici.pNext = &formats;
    }
    gfx::ImageObject t;
    if (vkCreateImage(device, &ici, nullptr, &t.image) != VK_SUCCESS) return gfx::Made::kNo;
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device, t.image, &req);
    if (!ImageMemory(req, FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), desc.alone, t)) {
        vkDestroyImage(device, t.image, nullptr);
        return gfx::Made::kNoMemory;
    }
    if (vkBindImageMemory(device, t.image, t.memory, t.offset) != VK_SUCCESS) {
        vkDestroyImage(device, t.image, nullptr);
        FreeImageMemory(t);
        return gfx::Made::kNo;
    }
    *made = new gfx::ImageObject(t);
    return gfx::Made::kYes;
}

void VulkanGpu::Destroy(gfx::Image image) {
    if (!image) return;
    vkDestroyImage(device, image->image, nullptr);
    FreeImageMemory(*image);
    delete image;
}

gfx::View VulkanGpu::MakeView(gfx::Image image, gfx::Format format, std::uint32_t aspects, std::uint32_t levels) {
    if (!image) return nullptr;
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = image->image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = FormatOf(format);
    vci.subresourceRange = {AspectsOf(aspects), 0, levels, 0, 1};
    VkImageView view = VK_NULL_HANDLE;
    return vkCreateImageView(device, &vci, nullptr, &view) == VK_SUCCESS ? Gfx(view) : nullptr;
}

void VulkanGpu::Destroy(gfx::View view) {
    if (!view) return;
    for (auto it = framebuffers_.begin(); it != framebuffers_.end();) {
        if (it->first.colour == Vk(view) || it->first.depth == Vk(view)) {
            vkDestroyFramebuffer(device, it->second, nullptr);
            it = framebuffers_.erase(it);
        } else {
            ++it;
        }
    }
    vkDestroyImageView(device, Vk(view), nullptr);
}

bool VulkanGpu::ImageMemory(const VkMemoryRequirements& req, std::uint32_t type, bool alone, gfx::ImageObject& t) {
    constexpr VkDeviceSize kBlock = VkDeviceSize(64) << 20, kLargest = VkDeviceSize(16) << 20;
    std::uint32_t piece_class = 16;                 // 64 KB
    while ((VkDeviceSize(1) << piece_class) < std::max(req.size, req.alignment)) ++piece_class;
    t.memory_type = type;
    if (alone || (VkDeviceSize(1) << piece_class) > kLargest) {
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        t.piece_class = 0;
        t.offset = 0;
        return vkAllocateMemory(device, &mai, nullptr, &t.memory) == VK_SUCCESS;
    }
    const std::uint64_t kind = std::uint64_t(type) << 32 | piece_class;
    auto& free = image_pieces_[kind];
    if (free.empty()) {
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = kBlock;
        mai.memoryTypeIndex = type;
        VkDeviceMemory block = VK_NULL_HANDLE;
        if (vkAllocateMemory(device, &mai, nullptr, &block) != VK_SUCCESS) return false;
        image_blocks_.push_back(block);
        image_block_use_[block] = BlockUse{kind, 0};
        ++image_kind_blocks_[kind];
        const VkDeviceSize piece = VkDeviceSize(1) << piece_class;
        for (VkDeviceSize at = kBlock; at >= piece; at -= piece) free.emplace_back(block, at - piece);
    }
    t.memory = free.back().first;
    t.offset = free.back().second;
    t.piece_class = piece_class;
    free.pop_back();
    ++image_block_use_[t.memory].live;
    return true;
}

void VulkanGpu::FreeImageMemory(const gfx::ImageObject& t) {
    if (!t.piece_class) {
        vkFreeMemory(device, t.memory, nullptr);
        return;
    }
    const std::uint64_t kind = std::uint64_t(t.memory_type) << 32 | t.piece_class;
    auto& free = image_pieces_[kind];
    free.emplace_back(t.memory, t.offset);
    auto use = image_block_use_.find(t.memory);
    static const bool keep_blocks = std::getenv("PS2HOST_GPU_KEEP_BLOCKS") != nullptr;      // (a test: as before)
    if (use == image_block_use_.end() || --use->second.live || image_kind_blocks_[kind] <= 1 || keep_blocks) return;
    // (none of its pieces used, and another of its kind kept: back to the driver)
    free.erase(std::remove_if(free.begin(), free.end(), [&](const auto& piece) { return piece.first == t.memory; }),
               free.end());
    image_blocks_.erase(std::find(image_blocks_.begin(), image_blocks_.end(), t.memory));
    image_block_use_.erase(use);
    --image_kind_blocks_[kind];
    vkFreeMemory(device, t.memory, nullptr);
}

std::size_t VulkanGpu::LetGoSpareMemory() {
    // (the kinds' last blocks too, when empty)
    for (auto it = image_block_use_.begin(); it != image_block_use_.end();) {
        if (it->second.live) {
            ++it;
            continue;
        }
        const VkDeviceMemory block = it->first;
        auto& free = image_pieces_[it->second.kind];
        free.erase(std::remove_if(free.begin(), free.end(), [&](const auto& piece) { return piece.first == block; }),
                   free.end());
        image_blocks_.erase(std::find(image_blocks_.begin(), image_blocks_.end(), block));
        --image_kind_blocks_[it->second.kind];
        vkFreeMemory(device, block, nullptr);
        it = image_block_use_.erase(it);
    }
    return image_blocks_.size();
}

gfx::Buffer VulkanGpu::MakeBuffer(std::uint64_t bytes, std::uint32_t use, gfx::Memory memory, void** mapped) {
    if (mapped) *mapped = nullptr;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = (use & gfx::kUseVertices ? VK_BUFFER_USAGE_VERTEX_BUFFER_BIT : 0u) |
                (use & gfx::kUseIndices ? VK_BUFFER_USAGE_INDEX_BUFFER_BIT : 0u) |
                (use & gfx::kUseStorage ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : 0u) |
                (use & gfx::kUseCopyFrom ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : 0u) |
                (use & gfx::kUseCopyTo ? VK_BUFFER_USAGE_TRANSFER_DST_BIT : 0u);
    gfx::BufferObject b;
    if (vkCreateBuffer(device, &bci, nullptr, &b.buffer) != VK_SUCCESS) return nullptr;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, b.buffer, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemory(req.memoryTypeBits, memory == gfx::Memory::kGpu
                                                             ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                                                             : VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    bool made = vkAllocateMemory(device, &mai, nullptr, &b.memory) == VK_SUCCESS &&
                vkBindBufferMemory(device, b.buffer, b.memory, 0) == VK_SUCCESS;
    if (made && memory == gfx::Memory::kHost && mapped)
        made = b.mapped = vkMapMemory(device, b.memory, 0, bytes, 0, mapped) == VK_SUCCESS;
    if (!made) {                        // (nothing of it left)
        vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device, b.memory, nullptr);
        if (mapped) *mapped = nullptr;
        return nullptr;
    }
    return new gfx::BufferObject(b);
}

void VulkanGpu::Destroy(gfx::Buffer buffer) {
    if (!buffer) return;
    if (buffer->mapped) vkUnmapMemory(device, buffer->memory);
    vkDestroyBuffer(device, buffer->buffer, nullptr);
    vkFreeMemory(device, buffer->memory, nullptr);
    delete buffer;
}

// (Host memory here is the GPU's to see: kHost is coherent.)
void VulkanGpu::HostWrote(gfx::Buffer, std::uint64_t, std::uint64_t) {}

/* --------------------------------------------- samplers, shaders, sets */

gfx::Sampler VulkanGpu::MakeSampler(const gfx::SamplerDesc& desc) {
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = sci.minFilter = desc.linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sci.mipmapMode = desc.linear_levels ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = desc.clamp_x ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeV = desc.clamp_y ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = desc.last_level;
    if (desc.anisotropy > 1.0f && caps_.anisotropy > 1.0f) {
        sci.anisotropyEnable = VK_TRUE;
        sci.maxAnisotropy = std::min(desc.anisotropy, caps_.anisotropy);
    }
    VkSampler sampler = VK_NULL_HANDLE;
    return vkCreateSampler(device, &sci, nullptr, &sampler) == VK_SUCCESS ? Gfx(sampler) : nullptr;
}

gfx::Shader VulkanGpu::MakeShader(const std::uint32_t* words, std::size_t bytes) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = bytes;
    ci.pCode = words;
    VkShaderModule m = VK_NULL_HANDLE;
    return vkCreateShaderModule(device, &ci, nullptr, &m) == VK_SUCCESS ? Gfx(m) : nullptr;
}

gfx::SetLayout VulkanGpu::MakeSetLayout(const gfx::SetLayoutEntry* entries, std::uint32_t count) {
    std::vector<VkDescriptorSetLayoutBinding> bindings(count);
    for (std::uint32_t i = 0; i < count; ++i)
        bindings[i] = {entries[i].slot, TypeOf(entries[i].kind), 1, StagesOf(entries[i].stages), nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = count;
    li.pBindings = bindings.data();
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    return vkCreateDescriptorSetLayout(device, &li, nullptr, &layout) == VK_SUCCESS ? Gfx(layout) : nullptr;
}

gfx::SetPool VulkanGpu::MakeSetPool(std::uint32_t sets, const gfx::SetPoolSize* sizes, std::uint32_t count,
                                    bool sets_freed) {
    std::vector<VkDescriptorPoolSize> each(count);
    for (std::uint32_t i = 0; i < count; ++i) each[i] = {TypeOf(sizes[i].kind), sizes[i].count};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    if (sets_freed) pi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pi.maxSets = sets;
    pi.poolSizeCount = count;
    pi.pPoolSizes = each.data();
    VkDescriptorPool pool = VK_NULL_HANDLE;
    return vkCreateDescriptorPool(device, &pi, nullptr, &pool) == VK_SUCCESS ? Gfx(pool) : nullptr;
}

void VulkanGpu::ResetSetPool(gfx::SetPool pool) { vkResetDescriptorPool(device, Vk(pool), 0); }

gfx::Set VulkanGpu::MakeSet(gfx::SetPool pool, gfx::SetLayout layout) {
    const VkDescriptorSetLayout of = Vk(layout);
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = Vk(pool);
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &of;
    VkDescriptorSet set = VK_NULL_HANDLE;
    return vkAllocateDescriptorSets(device, &ai, &set) == VK_SUCCESS ? Gfx(set) : nullptr;
}

void VulkanGpu::FreeSet(gfx::SetPool pool, gfx::Set set) {
    if (!set) return;
    const VkDescriptorSet s = Vk(set);
    vkFreeDescriptorSets(device, Vk(pool), 1, &s);
}

void VulkanGpu::WriteSet(gfx::Set set, const gfx::SetWrite* writes, std::uint32_t count) {
    VkWriteDescriptorSet out[8];
    VkDescriptorImageInfo images[8];
    VkDescriptorBufferInfo buffers[8];
    count = std::min(count, 8u);
    for (std::uint32_t i = 0; i < count; ++i) {
        const gfx::SetWrite& w = writes[i];
        out[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        out[i].dstSet = Vk(set);
        out[i].dstBinding = w.slot;
        out[i].descriptorCount = 1;
        out[i].descriptorType = TypeOf(w.kind);
        if (w.kind == gfx::Binding::kSampledImage || w.kind == gfx::Binding::kStorageImage) {
            images[i] = {Vk(w.sampler), Vk(w.view), LayoutOf(w.state)};
            out[i].pImageInfo = &images[i];
        } else {
            buffers[i] = {Vk(w.buffer), w.offset, w.bytes ? w.bytes : VK_WHOLE_SIZE};
            out[i].pBufferInfo = &buffers[i];
        }
    }
    vkUpdateDescriptorSets(device, count, out, 0, nullptr);
}

gfx::PipelineLayout VulkanGpu::MakePipelineLayout(const gfx::SetLayout* sets, std::uint32_t set_count,
                                                  const gfx::PushRange* pushes, std::uint32_t push_count) {
    std::vector<VkDescriptorSetLayout> layouts(set_count);
    for (std::uint32_t i = 0; i < set_count; ++i) layouts[i] = Vk(sets[i]);
    std::vector<VkPushConstantRange> ranges(push_count);
    for (std::uint32_t i = 0; i < push_count; ++i) ranges[i] = {StagesOf(pushes[i].stages), pushes[i].offset, pushes[i].bytes};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = set_count;
    li.pSetLayouts = layouts.data();
    li.pushConstantRangeCount = push_count;
    li.pPushConstantRanges = ranges.data();
    VkPipelineLayout layout = VK_NULL_HANDLE;
    return vkCreatePipelineLayout(device, &li, nullptr, &layout) == VK_SUCCESS ? Gfx(layout) : nullptr;
}

void VulkanGpu::Destroy(gfx::Sampler sampler) { if (sampler) vkDestroySampler(device, Vk(sampler), nullptr); }
void VulkanGpu::Destroy(gfx::Shader shader) { if (shader) vkDestroyShaderModule(device, Vk(shader), nullptr); }
void VulkanGpu::Destroy(gfx::SetLayout layout) { if (layout) vkDestroyDescriptorSetLayout(device, Vk(layout), nullptr); }
void VulkanGpu::Destroy(gfx::SetPool pool) { if (pool) vkDestroyDescriptorPool(device, Vk(pool), nullptr); }
void VulkanGpu::Destroy(gfx::PipelineLayout layout) { if (layout) vkDestroyPipelineLayout(device, Vk(layout), nullptr); }
void VulkanGpu::Destroy(gfx::Pipeline pipeline) { if (pipeline) vkDestroyPipeline(device, Vk(pipeline), nullptr); }
void VulkanGpu::Destroy(gfx::PipelineCache cache) { if (cache) vkDestroyPipelineCache(device, Vk(cache), nullptr); }

/* ------------------------------------------------------------ pipelines */

gfx::Pipeline VulkanGpu::MakeGraphicsPipeline(const gfx::GraphicsDesc& d, gfx::PipelineCache cache) {
    VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                                 {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = Vk(d.vertex);
    stages[0].pName = "main";
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = Vk(d.fragment);
    stages[1].pName = "main";
    const VkSpecializationMapEntry entry{0, 0, sizeof(std::uint32_t)};
    const VkSpecializationInfo specialisation{1, &entry, sizeof(std::uint32_t), d.fragment_constant};
    if (d.fragment_constant) stages[1].pSpecializationInfo = &specialisation;
    VkVertexInputBindingDescription bindings[4];
    VkVertexInputAttributeDescription attributes[8];
    for (std::uint32_t i = 0; i < std::min(d.vertex_buffer_count, 4u); ++i)
        bindings[i] = {d.vertex_buffers[i].slot, d.vertex_buffers[i].stride,
                       d.vertex_buffers[i].per_instance ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX};
    for (std::uint32_t i = 0; i < std::min(d.vertex_field_count, 8u); ++i)
        attributes[i] = {d.vertex_fields[i].location, d.vertex_fields[i].slot, FormatOf(d.vertex_fields[i].format),
                         d.vertex_fields[i].offset};
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    input.vertexBindingDescriptionCount = std::min(d.vertex_buffer_count, 4u);
    input.pVertexBindingDescriptions = bindings;
    input.vertexAttributeDescriptionCount = std::min(d.vertex_field_count, 8u);
    input.pVertexAttributeDescriptions = attributes;
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VkSampleCountFlagBits(d.samples);
    VkPipelineColorBlendAttachmentState blend{};
    blend.blendEnable = d.blend.on ? VK_TRUE : VK_FALSE;
    blend.srcColorBlendFactor = FactorOf(d.blend.source);
    blend.dstColorBlendFactor = FactorOf(d.blend.dest);
    blend.colorBlendOp = d.blend.op == gfx::BlendOp::kSubtract          ? VK_BLEND_OP_SUBTRACT
                         : d.blend.op == gfx::BlendOp::kReverseSubtract ? VK_BLEND_OP_REVERSE_SUBTRACT
                                                                        : VK_BLEND_OP_ADD;
    blend.srcAlphaBlendFactor = FactorOf(d.blend.source_alpha);
    blend.dstAlphaBlendFactor = FactorOf(d.blend.dest_alpha);
    blend.alphaBlendOp = VK_BLEND_OP_ADD;
    blend.colorWriteMask = d.blend.channels;        // (R, G, B, A are bits 0-3, as Vulkan has them)
    VkPipelineColorBlendStateCreateInfo blending{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    if (d.logic != gfx::Logic::kNone) {
        blending.logicOpEnable = VK_TRUE;
        blending.logicOp = d.logic == gfx::Logic::kAnd ? VK_LOGIC_OP_AND : VK_LOGIC_OP_OR;
    }
    blending.attachmentCount = d.colour ? 1 : 0;
    blending.pAttachments = d.colour ? &blend : nullptr;
    for (float& c : blending.blendConstants) c = d.blend.constant;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = d.depth_test ? VK_TRUE : VK_FALSE;
    depth.depthWriteEnable = d.depth_write ? VK_TRUE : VK_FALSE;
    depth.depthCompareOp = CompareOf(d.depth_compare);
    depth.stencilTestEnable = d.stencil_test ? VK_TRUE : VK_FALSE;
    depth.front = {VK_STENCIL_OP_KEEP, d.stencil.replace ? VK_STENCIL_OP_REPLACE : VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                   CompareOf(d.stencil.compare), d.stencil.read_mask, d.stencil.write_mask, d.stencil.reference};
    depth.back = depth.front;
    VkDynamicState dynamic_states[11] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                         VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
                                         VK_DYNAMIC_STATE_DEPTH_COMPARE_OP, VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
                                         VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE, VK_DYNAMIC_STATE_STENCIL_OP,
                                         VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
                                         VK_DYNAMIC_STATE_STENCIL_REFERENCE};
    std::uint32_t dynamic_count = 2;
    if (d.set_depth_stencil) {
        dynamic_count = 11;
        if (!d.set_strides) {                       // (a mesh's: no vertex input, no stride to set)
            dynamic_states[6] = dynamic_states[10];
            dynamic_count = 10;
        }
    }
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = dynamic_count;
    dynamic.pDynamicStates = dynamic_states;
    const VkFormat format = kColourFormat;
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = d.colour ? 1 : 0;
    rendering.pColorAttachmentFormats = d.colour ? &format : nullptr;
    rendering.depthAttachmentFormat = kDepthFormat;
    rendering.stencilAttachmentFormat = kDepthFormat;
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pci.renderPass = CompatiblePass(d.colour);
    if (!pci.renderPass) pci.pNext = &rendering;
    pci.stageCount = 2;
    pci.pStages = stages;
    pci.pVertexInputState = &input;
    pci.pInputAssemblyState = &assembly;
    pci.pViewportState = &viewport;
    pci.pRasterizationState = &raster;
    pci.pMultisampleState = &multisample;
    pci.pColorBlendState = &blending;
    pci.pDepthStencilState = &depth;
    pci.pDynamicState = &dynamic;
    pci.layout = Vk(d.layout);
    VkPipeline pipeline = VK_NULL_HANDLE;
    const PipelineTime time("graphics");
    if (vkCreateGraphicsPipelines(device, Vk(cache), 1, &pci, nullptr, &pipeline) != VK_SUCCESS) return nullptr;
    return Gfx(pipeline);
}

gfx::Pipeline VulkanGpu::MakeComputePipeline(gfx::Shader shader, gfx::PipelineLayout layout, gfx::PipelineCache cache,
                                             const std::uint32_t* constants, std::uint32_t constant_count) {
    if (!shader) return nullptr;
    VkSpecializationMapEntry entries[8];
    constant_count = std::min(constant_count, 8u);
    for (std::uint32_t i = 0; i < constant_count; ++i) entries[i] = {i, i * 4, 4};
    const VkSpecializationInfo info{constant_count, entries, constant_count * 4, constants};
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = Vk(shader);
    cpi.stage.pName = "main";
    if (constant_count) cpi.stage.pSpecializationInfo = &info;
    cpi.layout = Vk(layout);
    VkPipeline pipeline = VK_NULL_HANDLE;
    const PipelineTime time("compute");
    if (vkCreateComputePipelines(device, Vk(cache), 1, &cpi, nullptr, &pipeline) != VK_SUCCESS) return nullptr;
    return Gfx(pipeline);
}

gfx::PipelineCache VulkanGpu::MakePipelineCache(const void* data, std::size_t bytes) {
    // (The driver checks it is its own, and ignores it if not - another GPU, another driver.)
    VkPipelineCache cache = VK_NULL_HANDLE;
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    ci.initialDataSize = bytes;
    ci.pInitialData = bytes ? data : nullptr;
    if (vkCreatePipelineCache(device, &ci, nullptr, &cache) != VK_SUCCESS) {
        ci.initialDataSize = 0;
        ci.pInitialData = nullptr;
        if (vkCreatePipelineCache(device, &ci, nullptr, &cache) != VK_SUCCESS) cache = VK_NULL_HANDLE;
    }
    return Gfx(cache);
}

std::vector<char> VulkanGpu::PipelineCacheData(gfx::PipelineCache cache) {
    std::size_t size = 0;
    std::vector<char> data;
    if (vkGetPipelineCacheData(device, Vk(cache), &size, nullptr) == VK_SUCCESS && size) {
        data.resize(size);
        if (vkGetPipelineCacheData(device, Vk(cache), &size, data.data()) != VK_SUCCESS) size = 0;
        data.resize(size);
    }
    return data;
}

/* --------------------------------------------------------------- passes */

/* A render pass of one subpass drawing into colour (RGBA8, if `colour`) and
   the depth-stencil. `ops`: colour's load and store in bits 0-3, depth's in
   4-7, stencil's in 8-11 (gfx::Load, gfx::Store). Every attachment starts and
   ends in its attachment layout: the renderer moves images between states
   itself, outside passes. */
VkRenderPass VulkanGpu::RenderPass(bool colour, std::uint32_t ops) {
    const std::uint32_t key = ops << 1 | (colour ? 1u : 0u);
    if (auto found = render_passes_.find(key); found != render_passes_.end()) return found->second;
    auto load = [&](int shift) { return LoadOf(gfx::Load(ops >> shift & 3)); };
    auto store = [&](int shift) { return StoreOf(gfx::Store(ops >> shift & 3)); };
    VkAttachmentDescription attachments[2] = {};
    const VkAttachmentReference colour_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkAttachmentReference depth_ref{colour ? 1u : 0u, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    std::uint32_t count = 0;
    if (colour) {
        VkAttachmentDescription& c = attachments[count++];
        c.format = kColourFormat;
        c.samples = VK_SAMPLE_COUNT_1_BIT;
        c.loadOp = load(0);
        c.storeOp = store(2);
        c.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        c.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        c.initialLayout = c.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    VkAttachmentDescription& z = attachments[count++];
    z.format = kDepthFormat;
    z.samples = VK_SAMPLE_COUNT_1_BIT;
    z.loadOp = load(4);
    z.storeOp = store(6);
    z.stencilLoadOp = load(8);
    z.stencilStoreOp = store(10);
    z.initialLayout = z.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = colour ? 1 : 0;
    subpass.pColorAttachments = colour ? &colour_ref : nullptr;
    subpass.pDepthStencilAttachment = &depth_ref;
    VkRenderPassCreateInfo rci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rci.attachmentCount = count;
    rci.pAttachments = attachments;
    rci.subpassCount = 1;
    rci.pSubpasses = &subpass;
    VkRenderPass pass = VK_NULL_HANDLE;
    if (vkCreateRenderPass(device, &rci, nullptr, &pass) != VK_SUCCESS) return VK_NULL_HANDLE;
    render_passes_.emplace(key, pass);
    return pass;
}

bool VulkanGpu::MakeCompatiblePasses() {
    // (Load and store ops do not make passes incompatible: the all-LOAD,
    // all-STORE ones serve, kept in render_passes_ like the rest.)
    compatible_passes_[0] = RenderPass(false, 0);
    compatible_passes_[1] = RenderPass(true, 0);
    std::fprintf(stderr, "[ps2gpu] drawing with render passes (Vulkan 1.2 without dynamic rendering)\n");
    return compatible_passes_[0] && compatible_passes_[1];
}

/* A pass begun as a render pass with its framebuffer, whose size is the pass's `whole` (kVk12RenderPass). */
void VulkanGpu::BeginRenderPass(VkCommandBuffer cmd, const gfx::Pass& pass) {
    const gfx::Attachment* colour = pass.colour;
    const gfx::Attachment* depth = pass.depth;
    const gfx::Attachment* stencil = pass.stencil ? pass.stencil : depth;
    std::uint32_t ops = 0;
    if (colour) ops |= std::uint32_t(colour->load) | std::uint32_t(colour->store) << 2;
    ops |= std::uint32_t(depth->load) << 4 | std::uint32_t(depth->store) << 6;
    ops |= std::uint32_t(stencil->load) << 8 | std::uint32_t(stencil->store) << 10;
    const VkRenderPass made = RenderPass(colour != nullptr, ops);
    const VkImageView views[2] = {colour ? Vk(colour->view) : VK_NULL_HANDLE, Vk(depth->view)};
    VkFramebuffer& framebuffer = framebuffers_[FramebufferKey{views[0], views[1], pass.whole.width, pass.whole.height}];
    if (!framebuffer) {
        VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fci.renderPass = CompatiblePass(colour != nullptr);
        fci.attachmentCount = colour ? 2 : 1;
        fci.pAttachments = colour ? views : views + 1;
        fci.width = pass.whole.width;
        fci.height = pass.whole.height;
        fci.layers = 1;
        vkCreateFramebuffer(device, &fci, nullptr, &framebuffer);
    }
    VkClearValue clears[2] = {};
    if (colour) std::memcpy(clears[0].color.float32, colour->clear.colour, sizeof colour->clear.colour);
    clears[colour ? 1 : 0].depthStencil = {depth->clear.depth, stencil->clear.stencil};
    VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rbi.renderPass = made;
    rbi.framebuffer = framebuffer;
    rbi.renderArea = RectOf(pass.area);
    rbi.clearValueCount = colour ? 2 : 1;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(cmd, &rbi, pass.secondary ? VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS
                                                   : VK_SUBPASS_CONTENTS_INLINE);
}

void VulkanCommands::BeginPass(const gfx::Pass& pass) {
    Add(render_census::kPassBegins);
    if (g_vk_path == kVk12RenderPass) return g_.BeginRenderPass(cmd, pass);
    auto attachment = [](const gfx::Attachment* a, bool colour) {
        VkRenderingAttachmentInfo out{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        if (!a) return out;
        const VkImageLayout layout =
            colour ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        out.imageView = Vk(a->view);
        out.imageLayout = layout;
        out.loadOp = LoadOf(a->load);
        out.storeOp = StoreOf(a->store);
        if (colour) std::memcpy(out.clearValue.color.float32, a->clear.colour, sizeof a->clear.colour);
        else out.clearValue.depthStencil = {a->clear.depth, a->clear.stencil};
        if (a->resolve) {
            out.resolveMode = colour ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
            out.resolveImageView = Vk(a->resolve);
            out.resolveImageLayout = layout;
        }
        return out;
    };
    const VkRenderingAttachmentInfo colour = attachment(pass.colour, true), depth = attachment(pass.depth, false),
                                    stencil = attachment(pass.stencil, false);
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    if (pass.secondary) ri.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
    ri.renderArea = RectOf(pass.area);
    ri.layerCount = 1;
    ri.colorAttachmentCount = pass.colour ? 1 : 0;
    ri.pColorAttachments = pass.colour ? &colour : nullptr;
    ri.pDepthAttachment = pass.depth ? &depth : nullptr;
    ri.pStencilAttachment = pass.stencil ? &stencil : nullptr;
    vkCmdBeginRendering(cmd, &ri);
}

void VulkanCommands::EndPass() {
    if (g_vk_path == kVk12RenderPass) vkCmdEndRenderPass(cmd);
    else vkCmdEndRendering(cmd);
}

void VulkanCommands::Execute(gfx::Commands* secondary) {
    const VkCommandBuffer drawn = Vk(secondary);
    vkCmdExecuteCommands(cmd, 1, &drawn);
}

void VulkanCommands::End() { vkEndCommandBuffer(cmd); }

/* ------------------------------------------------ barriers and copies */

void VulkanCommands::Barrier(gfx::Scope before, gfx::Scope after) {
    Add(render_census::kBarriers);
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    const bool all_before = before == gfx::Scope::kAll, all_after = after == gfx::Scope::kAll;
    b.srcAccessMask = all_before ? VK_ACCESS_MEMORY_WRITE_BIT : VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = all_after ? VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT
                                : VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, all_before ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         all_after ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0,
                         nullptr, 0, nullptr);
}

void VulkanCommands::Move(gfx::Image image, std::uint32_t aspects, std::uint32_t levels, gfx::State from, gfx::State to,
                          gfx::Stage readers) {
    Add(render_census::kBarriers);
    const VkPipelineStageFlags shaders =
        readers == gfx::kComputeStage ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    switch (to) {
        case gfx::State::kUndefined: return;
        case gfx::State::kCopyFrom:
            b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT, stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            break;
        case gfx::State::kCopyTo:
            b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            break;
        case gfx::State::kSampled:
        case gfx::State::kDepthSampled:
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT, stage = shaders;
            break;
        case gfx::State::kStorage:
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            break;
        case gfx::State::kColourTarget:
            b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
            stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            break;
        case gfx::State::kDepthTarget:
            b.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            break;
    }
    b.oldLayout = LayoutOf(from);
    b.newLayout = LayoutOf(to);
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = Vk(image);
    b.subresourceRange = {AspectsOf(aspects), 0, levels, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, stage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void VulkanCommands::FillBuffer(gfx::Buffer to, std::uint64_t offset, std::uint64_t bytes, std::uint32_t value) {
    vkCmdFillBuffer(cmd, Vk(to), offset, bytes, value);
}

void VulkanCommands::UpdateBuffer(gfx::Buffer to, std::uint64_t offset, std::uint64_t bytes, const void* data) {
    vkCmdUpdateBuffer(cmd, Vk(to), offset, bytes, data);
}

void VulkanCommands::CopyBuffer(gfx::Buffer from, std::uint64_t from_offset, gfx::Buffer to, std::uint64_t to_offset,
                                std::uint64_t bytes) {
    const VkBufferCopy copy{from_offset, to_offset, bytes};
    vkCmdCopyBuffer(cmd, Vk(from), Vk(to), 1, &copy);
}

namespace {
VkBufferImageCopy CopyOf(const gfx::BufferImageCopy& c) {
    VkBufferImageCopy copy{};
    copy.bufferOffset = c.offset;
    copy.bufferRowLength = c.row;
    copy.imageSubresource = {AspectsOf(c.aspect), c.level, 0, 1};
    copy.imageOffset = {c.x, c.y, 0};
    copy.imageExtent = {c.width, c.height, 1};
    return copy;
}
}  // namespace

void VulkanCommands::CopyToImage(gfx::Buffer from, gfx::Image to, const gfx::BufferImageCopy* copies, std::uint32_t count) {
    Add(render_census::kImageUploads);
    VkBufferImageCopy out[16];
    count = std::min(count, 16u);
    for (std::uint32_t i = 0; i < count; ++i) out[i] = CopyOf(copies[i]);
    vkCmdCopyBufferToImage(cmd, Vk(from), Vk(to), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, count, out);
}

void VulkanCommands::CopyToBuffer(gfx::Image from, gfx::Buffer to, const gfx::BufferImageCopy& c) {
    Add(render_census::kReadBacks);
    const VkBufferImageCopy copy = CopyOf(c);
    vkCmdCopyImageToBuffer(cmd, Vk(from), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, Vk(to), 1, &copy);
}

void VulkanCommands::CopyImage(gfx::Image from, gfx::Image to, const gfx::Rect& area, gfx::Offset by) {
    Add(render_census::kImageCopies);
    VkImageCopy region{};
    region.srcSubresource = region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.srcOffset = {area.offset.x, area.offset.y, 0};
    region.dstOffset = {area.offset.x + by.x, area.offset.y + by.y, 0};
    region.extent = {area.extent.width, area.extent.height, 1};
    vkCmdCopyImage(cmd, Vk(from), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, Vk(to), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                   &region);
}

void VulkanCommands::ClearColour(gfx::Image image, const float colour[4]) {
    VkClearColorValue value;
    std::memcpy(value.float32, colour, sizeof value.float32);
    const VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, Vk(image), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &value, 1, &all);
}

void VulkanCommands::ClearDepthStencil(gfx::Image image, float depth, std::uint32_t stencil) {
    const VkClearDepthStencilValue value{depth, stencil};
    const VkImageSubresourceRange all{VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
    vkCmdClearDepthStencilImage(cmd, Vk(image), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &value, 1, &all);
}

/* ------------------------------------------------- binding and drawing */

namespace {
VkPipelineBindPoint PointOf(gfx::Point point) {
    return point == gfx::Point::kCompute ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS;
}
constexpr VkStencilFaceFlags kBothFaces = VK_STENCIL_FACE_FRONT_AND_BACK;
}  // namespace

void VulkanCommands::Dispatch(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    Add(render_census::kDispatches);
    vkCmdDispatch(cmd, x, y, z);
}

void VulkanCommands::BindPipeline(gfx::Point point, gfx::Pipeline pipeline) {
    Add(render_census::kPipelines);
    vkCmdBindPipeline(cmd, PointOf(point), Vk(pipeline));
}

void VulkanCommands::BindSets(gfx::Point point, gfx::PipelineLayout layout, std::uint32_t first, std::uint32_t count,
                              const gfx::Set* sets, std::uint32_t offset_count, const std::uint32_t* offsets) {
    Add(render_census::kDescriptors);
    VkDescriptorSet out[4];
    count = std::min(count, 4u);
    for (std::uint32_t i = 0; i < count; ++i) out[i] = Vk(sets[i]);
    vkCmdBindDescriptorSets(cmd, PointOf(point), Vk(layout), first, count, out, offset_count, offsets);
}

void VulkanCommands::Push(gfx::PipelineLayout layout, std::uint32_t stages, std::uint32_t offset, std::uint32_t bytes,
                          const void* data) {
    Add(render_census::kPushes);
    Add(render_census::kPushBytes, bytes);
    vkCmdPushConstants(cmd, Vk(layout), StagesOf(stages), offset, bytes, data);
}

void VulkanCommands::SetViewport(const gfx::Viewport& v) {
    Add(render_census::kViewports);
    const VkViewport viewport{v.x, v.y, v.width, v.height, v.nearest, v.farthest};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
}

void VulkanCommands::SetScissor(const gfx::Rect& r) {
    Add(render_census::kScissors);
    const VkRect2D rect = RectOf(r);
    vkCmdSetScissor(cmd, 0, 1, &rect);
}

void VulkanCommands::SetDepthTest(bool on) {
    Add(render_census::kStates);
    vkCmdSetDepthTestEnable(cmd, on ? VK_TRUE : VK_FALSE);
}

void VulkanCommands::SetDepthWrite(bool on) {
    Add(render_census::kStates);
    vkCmdSetDepthWriteEnable(cmd, on ? VK_TRUE : VK_FALSE);
}

void VulkanCommands::SetDepthCompare(gfx::Compare compare) {
    Add(render_census::kStates);
    vkCmdSetDepthCompareOp(cmd, CompareOf(compare));
}

void VulkanCommands::SetStencilTest(bool on) { vkCmdSetStencilTestEnable(cmd, on ? VK_TRUE : VK_FALSE); }

void VulkanCommands::SetStencil(const gfx::Stencil& s) {
    vkCmdSetStencilOp(cmd, kBothFaces, VK_STENCIL_OP_KEEP, s.replace ? VK_STENCIL_OP_REPLACE : VK_STENCIL_OP_KEEP,
                      VK_STENCIL_OP_KEEP, CompareOf(s.compare));
    vkCmdSetStencilCompareMask(cmd, kBothFaces, s.read_mask);
    vkCmdSetStencilWriteMask(cmd, kBothFaces, s.write_mask);
    vkCmdSetStencilReference(cmd, kBothFaces, s.reference);
}

void VulkanCommands::BindVertexBuffers(std::uint32_t count, const gfx::Buffer* buffers, const std::uint64_t* offsets,
                                       const std::uint64_t* strides) {
    Add(render_census::kVertexBuffers);
    VkBuffer out[4];
    VkDeviceSize at[4], each[4];
    count = std::min(count, 4u);
    for (std::uint32_t i = 0; i < count; ++i) out[i] = Vk(buffers[i]), at[i] = offsets[i], each[i] = strides ? strides[i] : 0;
    if (strides) vkCmdBindVertexBuffers2(cmd, 0, count, out, at, nullptr, each);
    else vkCmdBindVertexBuffers(cmd, 0, count, out, at);
}

void VulkanCommands::BindIndices(gfx::Buffer buffer, std::uint64_t offset) {
    Add(render_census::kIndexBuffers);
    vkCmdBindIndexBuffer(cmd, Vk(buffer), offset, VK_INDEX_TYPE_UINT32);
}

void VulkanCommands::Draw(std::uint32_t vertices, std::uint32_t first) {
    Add(render_census::kVkDraws);
    vkCmdDraw(cmd, vertices, 1, first, 0);
}

void VulkanCommands::DrawIndexed(std::uint32_t indices, std::uint32_t first, std::int32_t base, std::uint32_t instances,
                                 std::uint32_t first_instance) {
    Add(render_census::kVkDraws);
    vkCmdDrawIndexed(cmd, indices, instances, first, base, first_instance);
}

}  // namespace ps2gpu
