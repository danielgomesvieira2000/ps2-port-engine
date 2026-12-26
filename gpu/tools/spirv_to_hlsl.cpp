/*
 * spirv_to_hlsl: a shader's SPIR-V (glslang's, the Vulkan build's own) as
 * HLSL for Direct3D 11 (shader model 5.0), at build time - fxc then compiles
 * it. SPIRV-Cross does the translation; this names the registers:
 *
 *   - a resource at (set, binding) is register set * 7 + binding of its kind
 *     (t for textures and read-only buffers, s for their samplers, u for
 *     storage images and buffers): Direct3D 11 has no sets;
 *   - the push constants are constant buffer b0;
 *   - set 3's binding 1 (the native meshes' header: a STORAGE_BUFFER_DYNAMIC
 *     in Vulkan) is constant buffer b13, bound at the draw's offset (Direct3D
 *     11.1's VSSetConstantBuffers1): the same few rows for every vertex, which
 *     a GPU has at hand as constants and fetches a load at a time from a raw
 *     buffer. Its Loads become reads of its words.
 *
 *   spirv_to_hlsl in.spv out.hlsl [out.h name]
 *
 * With out.h, the HLSL is also written there as a C array (hlsl_<name>):
 * a shader the D3D11 layer compiles again for a pipeline's specialisation.
 */

#include <spirv_hlsl.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

// The header's most rows (GsRenderer::kMeshHeaderMost floats, up to a multiple of the 16 a binding counts by).
constexpr int kHeaderRows = 1072;

int main(int argc, char** argv) {
    if (argc != 3 && argc != 5) {
        std::fprintf(stderr, "usage: spirv_to_hlsl in.spv out.hlsl [out.h name]\n");
        return 2;
    }
    std::ifstream in(argv[1], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (bytes.empty() || bytes.size() % 4) {
        std::fprintf(stderr, "spirv_to_hlsl: %s is not SPIR-V\n", argv[1]);
        return 1;
    }
    std::vector<std::uint32_t> words(bytes.size() / 4);
    std::memcpy(words.data(), bytes.data(), bytes.size());
    try {
        spirv_cross::CompilerHLSL compiler(std::move(words));
        spirv_cross::CompilerHLSL::Options options;
        options.shader_model = 50;
        compiler.set_hlsl_options(options);
        const spv::ExecutionModel model = compiler.get_execution_model();
        // Vulkan's clip space has Y down, Direct3D's up: a vertex shader's
        // position flipped, so the same pixels are covered.
        spirv_cross::CompilerGLSL::Options common = compiler.get_common_options();
        common.vertex.flip_vert_y = model == spv::ExecutionModelVertex;
        compiler.set_common_options(common);
        const spirv_cross::ShaderResources resources = compiler.get_shader_resources();
        auto bind = [&](const spirv_cross::Resource& r) {
            const std::uint32_t set = compiler.get_decoration(r.id, spv::DecorationDescriptorSet);
            const std::uint32_t binding = compiler.get_decoration(r.id, spv::DecorationBinding);
            spirv_cross::HLSLResourceBinding b;
            b.stage = model;
            b.desc_set = set;
            b.binding = binding;
            const std::uint32_t reg = set * 7 + binding;
            b.cbv.register_binding = b.srv.register_binding = b.uav.register_binding = b.sampler.register_binding = reg;
            compiler.add_hlsl_resource_binding(b);
        };
        for (const auto* list : {&resources.sampled_images, &resources.separate_images, &resources.separate_samplers,
                                 &resources.storage_images, &resources.storage_buffers, &resources.uniform_buffers})
            for (const spirv_cross::Resource& r : *list) bind(r);
        spirv_cross::HLSLResourceBinding push;
        push.stage = model;
        push.desc_set = spirv_cross::ResourceBindingPushConstantDescriptorSet;
        push.binding = spirv_cross::ResourceBindingPushConstantBinding;
        push.cbv.register_binding = 0;
        compiler.add_hlsl_resource_binding(push);
        std::string hlsl = compiler.compile();
        // The header (set 3, binding 1): constants.
        std::string header;
        for (const spirv_cross::Resource& r : resources.storage_buffers)
            if (compiler.get_decoration(r.id, spv::DecorationDescriptorSet) == 3 &&
                compiler.get_decoration(r.id, spv::DecorationBinding) == 1)
                header = compiler.get_name(r.id);
        if (!header.empty()) {
            const std::string rows = std::to_string(kHeaderRows);
            const std::regex declared("ByteAddressBuffer " + header + " : register\\(t\\d+\\);");
            if (!std::regex_search(hlsl, declared)) throw std::runtime_error("the header's declaration not found");
            hlsl = std::regex_replace(hlsl, declared,
                                      "cbuffer PS2GPU_Header : register(b13)\n{\n    uint4 _ps2gpu_header[" + rows + "];\n};\n"
                                      "uint _ps2gpu_header_load(uint at) { return _ps2gpu_header[at >> 4][(at >> 2) & 3]; }\n"
                                      "uint4 _ps2gpu_header_load4(uint at) { return _ps2gpu_header[at >> 4]; }");
            hlsl = std::regex_replace(hlsl, std::regex("\\b" + header + "\\.Load(4?)\\("), "_ps2gpu_header_load$1(");
            hlsl = std::regex_replace(hlsl, std::regex("\\b" + header + "\\.GetDimensions\\((\\w+)\\);"), "$1 = " + rows + "u * 16u;");
            if (std::regex_search(hlsl, std::regex("\\b" + header + "\\."))) throw std::runtime_error("a use of the header not known");
        }
        // A fused multiply-add's result as `precise` as the shader has it (SPIRV-Cross keeps that for the plain operations,
        // not for mad): the native meshes' exact errors, which the compiler may otherwise work out another way.
        hlsl = std::regex_replace(hlsl, std::regex("(\\n\\s*)(float[234]? \\w+ = mad\\()"), "$1precise $2");
        std::ofstream out(argv[2], std::ios::binary);
        out << hlsl;
        if (!out) return 1;
        if (argc == 5) {
            std::ofstream header(argv[3], std::ios::binary);
            header << "static const char hlsl_" << argv[4] << "[] = {";
            for (std::size_t i = 0; i < hlsl.size(); ++i)
                header << (i % 24 ? "" : "\n    ") << int(static_cast<unsigned char>(hlsl[i])) << ",";
            header << "\n    0};\n";
            if (!header) return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "spirv_to_hlsl: %s: %s\n", argv[1], e.what());
        return 1;
    }
}
