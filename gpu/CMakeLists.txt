# The port's display on the GPU: SDL3 for the window, input and events, Vulkan
# for the picture. Vulkan reaches every platform the port aims at - Windows,
# Linux and Android natively, macOS through MoltenVK - and gives the control a GS
# renderer needs; SDL3 hides each platform's window and input. Both come from
# their releases at configure time (FetchContent), so nothing is installed on
# the machine and nothing of theirs is committed.
#
# Stage one presents the software GS's picture (a copy and a scaled blit, no
# shaders). The GPU GS renderer builds on this device and swapchain.

cmake_minimum_required(VERSION 3.20)
project(ps2gpu CXX C)

include(FetchContent)
set(FETCHCONTENT_QUIET ON)

FetchContent_Declare(vulkan_headers
    GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
    GIT_TAG v1.4.363
    GIT_SHALLOW TRUE)
FetchContent_Declare(volk
    GIT_REPOSITORY https://github.com/zeux/volk.git
    GIT_TAG vulkan-sdk-1.4.363.0
    GIT_SHALLOW TRUE)
FetchContent_Declare(sdl3
    GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
    GIT_TAG release-3.4.18
    GIT_SHALLOW TRUE)

set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
set(VOLK_PULL_IN_VULKAN ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(vulkan_headers)
set(VOLK_HEADERS_ONLY OFF CACHE BOOL "" FORCE)
set(VULKAN_HEADERS_INSTALL_DIR "${vulkan_headers_SOURCE_DIR}" CACHE PATH "" FORCE)
FetchContent_MakeAvailable(volk sdl3)

# Shaders: GLSL compiled to SPIR-V at build time by glslang, from its release
# like the others, and embedded as arrays (glslang --vn). A build for another
# machine (Android's) runs the PC's: PS2_HOST_GLSLANG, the glslang a PC build
# made (engine/tools/port.py's android passes it).
set(PS2_HOST_GLSLANG "" CACHE FILEPATH "glslang to run at build time (a cross build's: the PC's)")
if(PS2_HOST_GLSLANG)
    set(GLSLANG ${PS2_HOST_GLSLANG})
else()
    set(GLSLANG glslang-standalone)
FetchContent_Declare(glslang
    GIT_REPOSITORY https://github.com/KhronosGroup/glslang.git
    GIT_TAG vulkan-sdk-1.4.363.0
    GIT_SHALLOW TRUE)
set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
set(ENABLE_HLSL OFF CACHE BOOL "" FORCE)
set(ENABLE_GLSLANG_BINARIES ON CACHE BOOL "" FORCE)
set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(glslang)
endif()

set(PS2GPU_SHADER_DIR ${CMAKE_CURRENT_BINARY_DIR}/shaders)
# (the functions engine/tools/vutrans derived from the microcode, checked in: gs_mesh.vert's GENERATED)
file(GLOB PS2GPU_GENERATED_GLSL ${CMAKE_CURRENT_LIST_DIR}/shaders/generated/*.glsl)
file(MAKE_DIRECTORY ${PS2GPU_SHADER_DIR})
set(PS2GPU_SHADER_HEADERS)
foreach(shader gs.vert gs_mesh.vert gs_mesh_chars.vert gs_mesh_rw.vert gs.frag date.vert date.frag swizzle.comp decode.comp mipgen.comp msaa_expand.vert msaa_expand.frag depth_load.frag patch.comp shuffle.comp fxaa.comp downsample.comp
               smaa_edges.comp smaa_weights.comp smaa_blend.comp labels.comp page.comp)
    string(REPLACE "." "_" name ${shader})
    set(out ${PS2GPU_SHADER_DIR}/${name}.h)
    add_custom_command(OUTPUT ${out}
        COMMAND ${GLSLANG} -V --target-env vulkan1.1 --vn spirv_${name}
                -I${CMAKE_CURRENT_LIST_DIR}/third_party/smaa
                -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/${shader}
        DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/${shader} ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_address.glsl
                ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_depth.glsl ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_mesh_common.glsl ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_mesh_judge.glsl
                ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_mesh_enhanced.glsl ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_mesh_rw.glsl
                ${PS2GPU_GENERATED_GLSL}
                ${CMAKE_CURRENT_LIST_DIR}/shaders/smaa_common.glsl ${CMAKE_CURRENT_LIST_DIR}/third_party/smaa/SMAA.glsl
                ${GLSLANG}
        COMMENT "glslang ${shader}")
    list(APPEND PS2GPU_SHADER_HEADERS ${out})
endforeach()
# The enhanced native draws (gs_mesh_enhanced.glsl): the mesh programs with ENHANCED, the fragment shader's
# three with MESH_LIT (lit per pixel).
foreach(variant "gs_mesh_enh_vert gs_mesh.vert -DENHANCED"
                "gs_mesh_clip_vert gs_mesh.vert -DGUARD_CLIP"
                "gs_mesh_none_vert gs_mesh.vert -DGUARD_NONE"
                "gs_mesh_nofma_vert gs_mesh.vert -DNO_FMA"
                "gs_mesh_gen_vert gs_mesh.vert -DGENERATED"
                "gs_mesh_gen_clip_vert gs_mesh.vert -DGENERATED -DGUARD_CLIP"
                "gs_mesh_gen_nofma_vert gs_mesh.vert -DGENERATED -DNO_FMA"
                "gs_mesh_chars_gen_vert gs_mesh_chars.vert -DGENERATED"
                "gs_mesh_chars_gen_nofma_vert gs_mesh_chars.vert -DGENERATED -DNO_FMA"
                "gs_mesh_chars_nofma_vert gs_mesh_chars.vert -DNO_FMA"
                "gs_mesh_rw_nofma_vert gs_mesh_rw.vert -DNO_FMA"
                "gs_mesh_rw_gen_vert gs_mesh_rw.vert -DGENERATED"
                "gs_mesh_rw_gen_nofma_vert gs_mesh_rw.vert -DGENERATED -DNO_FMA"
                "gs_mesh_chars_enh_vert gs_mesh_chars.vert -DENHANCED"
                "gs_frag_lit gs.frag -DMESH_LIT"
                "gs_frag_single_lit gs.frag -DMESH_LIT -DSINGLE_OUTPUT"
                "gs_frag_blend_lit gs.frag -DMESH_LIT -DSHADER_BLEND")
    separate_arguments(parts UNIX_COMMAND "${variant}")
    list(GET parts 0 name)
    list(GET parts 1 shader)
    list(SUBLIST parts 2 -1 defines)
    set(out ${PS2GPU_SHADER_DIR}/${name}.h)
    add_custom_command(OUTPUT ${out}
        COMMAND ${GLSLANG} -V --target-env vulkan1.1 ${defines} --vn spirv_${name}
                -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/${shader}
        DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/${shader} ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_address.glsl
                ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_depth.glsl ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_mesh_common.glsl ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_mesh_judge.glsl
                ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_mesh_enhanced.glsl ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_mesh_rw.glsl
                ${PS2GPU_GENERATED_GLSL} ${GLSLANG}
        COMMENT "glslang ${shader} (${defines})")
    list(APPEND PS2GPU_SHADER_HEADERS ${out})
endforeach()
# The own renderer's (src/scene_renderer.cpp).
foreach(variant "world_vert world.vert -DCLIP" "world_noclip_vert world.vert -DNO_CLIP"
                "world_frag world.frag -DCLIP" "world_noclip_frag world.frag -DNO_CLIP"
                "world_holes_frag world.frag -DHOLES" "world_noclip_holes_frag world.frag -DHOLES -DNO_CLIP"
                "world_detail_frag world.frag -DDETAIL" "world_noclip_detail_frag world.frag -DDETAIL -DNO_CLIP"
                "world_holes_detail_frag world.frag -DHOLES -DDETAIL"
                "world_noclip_holes_detail_frag world.frag -DHOLES -DDETAIL -DNO_CLIP"
                "figure_vert world.vert -DFIGURE -DNO_CLIP" "figure_frag world.frag -DFIGURE"
                "figure_holes_frag world.frag -DFIGURE -DHOLES" "figure_detail_frag world.frag -DFIGURE -DDETAIL"
                "figure_holes_detail_frag world.frag -DFIGURE -DHOLES -DDETAIL"
                "world_shadow_vert world_shadow.vert -DSHADOW" "thing_shadow_vert world_shadow.vert -DTHING"
                "world_shadow_frag world_shadow.frag -DSHADOW"
                "flat_vert flat.vert -DFLAT" "flat_frag flat.frag -DFLAT" "flat_holes_frag flat.frag -DHOLES"
                "flat_under_frag flat.frag -DHOLES -DUNDER" "world_under_frag world.frag -DHOLES -DUNDER"
                "world_noclip_under_frag world.frag -DHOLES -DUNDER -DNO_CLIP"
                "world_soft_frag world.frag -DHOLES -DSOFT" "world_noclip_soft_frag world.frag -DHOLES -DSOFT -DNO_CLIP"
                "scene_shadows_comp scene_shadows.comp -DSHADOW" "scene_shadows_light_comp scene_shadows.comp -DLIGHT"
                "figure_motion_vert figure_motion.vert -DMOTION" "figure_motion_frag figure_motion.frag -DMOTION")
    separate_arguments(parts UNIX_COMMAND "${variant}")
    list(GET parts 0 name)
    list(GET parts 1 shader)
    list(SUBLIST parts 2 -1 defines)
    set(out ${PS2GPU_SHADER_DIR}/${name}.h)
    add_custom_command(OUTPUT ${out}
        COMMAND ${GLSLANG} -V --target-env vulkan1.1 ${defines} --vn spirv_${name}
                -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/${shader}
        DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/${shader} ${CMAKE_CURRENT_LIST_DIR}/shaders/world.glsl ${CMAKE_CURRENT_LIST_DIR}/shaders/sums.glsl
                ${CMAKE_CURRENT_LIST_DIR}/shaders/filters.glsl ${CMAKE_CURRENT_LIST_DIR}/shaders/under.glsl ${GLSLANG}
        COMMENT "glslang ${shader} (${defines})")
    list(APPEND PS2GPU_SHADER_HEADERS ${out})
endforeach()
# The fragment shader without its second output, for devices without
# dual-source blending.
set(out ${PS2GPU_SHADER_DIR}/gs_frag_single.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${GLSLANG} -V --target-env vulkan1.1 -DSINGLE_OUTPUT --vn spirv_gs_frag_single
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/gs.frag
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/gs.frag ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_depth.glsl ${GLSLANG}
    COMMENT "glslang gs.frag (single output)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# The swizzle straight to and from a colour target (a storage image).
set(out ${PS2GPU_SHADER_DIR}/swizzle_image_comp.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${GLSLANG} -V --target-env vulkan1.1 -DIMAGE --vn spirv_swizzle_image_comp
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/swizzle.comp
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/swizzle.comp ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_address.glsl
            ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_depth.glsl
            ${GLSLANG}
    COMMENT "glslang swizzle.comp (a target's image)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# The texture decode straight into a texture's image (a storage image).
set(out ${PS2GPU_SHADER_DIR}/decode_image_comp.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${GLSLANG} -V --target-env vulkan1.1 -DTO_IMAGE --vn spirv_decode_image_comp
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/decode.comp
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/decode.comp ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_address.glsl
            ${GLSLANG}
    COMMENT "glslang decode.comp (into a texture's image)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# ...and from a depth buffer, sampled.
set(out ${PS2GPU_SHADER_DIR}/swizzle_depth_comp.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${GLSLANG} -V --target-env vulkan1.1 -DDEPTH_IMAGE --vn spirv_swizzle_depth_comp
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/swizzle.comp
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/swizzle.comp ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_address.glsl
            ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_depth.glsl
            ${GLSLANG}
    COMMENT "glslang swizzle.comp (a depth buffer)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# ...and blending in the shader, from a copy of the target (a factor over 1).
set(out ${PS2GPU_SHADER_DIR}/gs_frag_blend.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${GLSLANG} -V --target-env vulkan1.1 -DSHADER_BLEND --vn spirv_gs_frag_blend
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/gs.frag
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/gs.frag ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_depth.glsl ${GLSLANG}
    COMMENT "glslang gs.frag (blending in the shader)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# The PC's effects (effects.cpp): effects.comp once for each pass.
foreach(pass RANGE 0 31)
    set(out ${PS2GPU_SHADER_DIR}/effects_${pass}.h)
    add_custom_command(OUTPUT ${out}
        COMMAND ${GLSLANG} -V --target-env vulkan1.1 -DPASS=${pass} --vn spirv_effects_${pass}
                -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/effects.comp
        DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/effects.comp ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_depth.glsl ${GLSLANG}
        COMMENT "glslang effects.comp (pass ${pass})")
    list(APPEND PS2GPU_SHADER_HEADERS ${out})
endforeach()
# Direct3D 11's shaders (Windows): the same GLSL, its SPIR-V turned into HLSL
# by SPIRV-Cross (tools/spirv_to_hlsl.cpp names the registers) and compiled
# by fxc (the Windows SDK's) at shader model 5.0, embedded as arrays (dxbc_*).
# A cross build (Android's) has no Direct3D.
set(PS2GPU_D3D11 OFF)
if(WIN32 AND NOT PS2_HOST_GLSLANG)
    find_program(PS2GPU_FXC fxc HINTS "$ENV{WindowsSdkVerBinPath}x64" "$ENV{WindowsSdkBinPath}x64")
    if(NOT PS2GPU_FXC)
        file(GLOB PS2GPU_FXC_FOUND "C:/Program Files (x86)/Windows Kits/10/bin/10.*/x64/fxc.exe")
        if(PS2GPU_FXC_FOUND)
            list(SORT PS2GPU_FXC_FOUND)
            list(GET PS2GPU_FXC_FOUND -1 PS2GPU_FXC)
        endif()
    endif()
    if(PS2GPU_FXC)
        set(PS2GPU_D3D11 ON)
    else()
        message(WARNING "no fxc.exe (Windows SDK): Direct3D 11's GS renderer left out")
    endif()
endif()
if(PS2GPU_D3D11)
    FetchContent_Declare(spirv_cross
        GIT_REPOSITORY https://github.com/KhronosGroup/SPIRV-Cross.git
        GIT_TAG vulkan-sdk-1.4.363.0
        GIT_SHALLOW TRUE)
    set(SPIRV_CROSS_CLI OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_MSL OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_CPP OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_REFLECT OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_C_API OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_UTIL OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_SKIP_INSTALL ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(spirv_cross)
    add_executable(ps2gpu_spirv_to_hlsl ${CMAKE_CURRENT_LIST_DIR}/tools/spirv_to_hlsl.cpp)
    target_link_libraries(ps2gpu_spirv_to_hlsl PRIVATE spirv-cross-hlsl spirv-cross-glsl spirv-cross-core)
    # ps2gpu_hlsl(<name> <source> <fxc profile> [glslang -D...]): dxbc_<name> in <name>_dxbc.h.
    function(ps2gpu_hlsl name source profile)
        set(spv ${PS2GPU_SHADER_DIR}/${name}.spv)
        set(hlsl ${PS2GPU_SHADER_DIR}/${name}.hlsl)
        set(out ${PS2GPU_SHADER_DIR}/${name}_dxbc.h)
        # (the HLSL as an array too, for every shader: ${name}_hlsl.h)
        # (what it includes: the own renderer's by itself - the others take minutes)
        if(source MATCHES "^(world|scene|flat)")
            set(parts ${CMAKE_CURRENT_LIST_DIR}/shaders/filters.glsl ${CMAKE_CURRENT_LIST_DIR}/shaders/under.glsl ${CMAKE_CURRENT_LIST_DIR}/shaders/world.glsl ${CMAKE_CURRENT_LIST_DIR}/shaders/sums.glsl)
        else()
            set(parts ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_address.glsl
                    ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_depth.glsl ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_mesh_common.glsl ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_mesh_judge.glsl
                    ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_mesh_enhanced.glsl ${PS2GPU_GENERATED_GLSL}
                    ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_mesh_rw.glsl
                    ${CMAKE_CURRENT_LIST_DIR}/shaders/smaa_common.glsl ${CMAKE_CURRENT_LIST_DIR}/third_party/smaa/SMAA.glsl)
        endif()
        add_custom_command(OUTPUT ${out} ${PS2GPU_SHADER_DIR}/${name}_hlsl.h
            COMMAND ${GLSLANG} -V --target-env vulkan1.1 -DD3D11 ${ARGN}
                    -I${CMAKE_CURRENT_LIST_DIR}/third_party/smaa -o ${spv} ${CMAKE_CURRENT_LIST_DIR}/shaders/${source}
            COMMAND ps2gpu_spirv_to_hlsl ${spv} ${hlsl} ${PS2GPU_SHADER_DIR}/${name}_hlsl.h ${name}
            COMMAND ${PS2GPU_FXC} /nologo /O3 /T ${profile} /E main /Fh ${out} /Vn dxbc_${name} ${hlsl}
            DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/${source} ${parts}
                    ${CMAKE_CURRENT_LIST_DIR}/tools/spirv_to_hlsl.cpp ${GLSLANG} ps2gpu_spirv_to_hlsl
            COMMENT "HLSL ${name} (${source})")
        set(PS2GPU_SHADER_HEADERS ${PS2GPU_SHADER_HEADERS} ${out} PARENT_SCOPE)
    endfunction()
    ps2gpu_hlsl(d3d_world_vert world.vert vs_5_0 -DNO_FMA)
    ps2gpu_hlsl(d3d_world_frag world.frag ps_5_0)
    ps2gpu_hlsl(d3d_world_holes_frag world.frag ps_5_0 -DHOLES)
    ps2gpu_hlsl(d3d_world_detail_frag world.frag ps_5_0 -DDETAIL)
    ps2gpu_hlsl(d3d_world_holes_detail_frag world.frag ps_5_0 -DHOLES -DDETAIL)
    ps2gpu_hlsl(d3d_figure_vert world.vert vs_5_0 -DFIGURE -DNO_CLIP -DNO_FMA)
    ps2gpu_hlsl(d3d_figure_frag world.frag ps_5_0 -DFIGURE)
    ps2gpu_hlsl(d3d_figure_holes_frag world.frag ps_5_0 -DFIGURE -DHOLES)
    ps2gpu_hlsl(d3d_figure_detail_frag world.frag ps_5_0 -DFIGURE -DDETAIL)
    ps2gpu_hlsl(d3d_figure_holes_detail_frag world.frag ps_5_0 -DFIGURE -DHOLES -DDETAIL)
    ps2gpu_hlsl(d3d_flat_vert flat.vert vs_5_0)
    ps2gpu_hlsl(d3d_flat_frag flat.frag ps_5_0)
    ps2gpu_hlsl(d3d_flat_holes_frag flat.frag ps_5_0 -DHOLES)
    ps2gpu_hlsl(d3d_flat_under_frag flat.frag ps_5_0 -DHOLES -DUNDER)
    ps2gpu_hlsl(d3d_world_under_frag world.frag ps_5_0 -DHOLES -DUNDER)
    ps2gpu_hlsl(d3d_world_soft_frag world.frag ps_5_0 -DHOLES -DSOFT)
    ps2gpu_hlsl(d3d_world_shadow_vert world_shadow.vert vs_5_0)
    ps2gpu_hlsl(d3d_thing_shadow_vert world_shadow.vert vs_5_0 -DTHING)
    ps2gpu_hlsl(d3d_world_shadow_frag world_shadow.frag ps_5_0)
    ps2gpu_hlsl(d3d_figure_motion_vert figure_motion.vert vs_5_0)
    ps2gpu_hlsl(d3d_figure_motion_frag figure_motion.frag ps_5_0)
    ps2gpu_hlsl(d3d_scene_shadows scene_shadows.comp cs_5_0)
    ps2gpu_hlsl(d3d_scene_shadows_light scene_shadows.comp cs_5_0 -DLIGHT)
    ps2gpu_hlsl(d3d_gs_vert gs.vert vs_5_0)
    ps2gpu_hlsl(d3d_gs_frag gs.frag ps_5_0)
    ps2gpu_hlsl(d3d_gs_frag_single gs.frag ps_5_0 -DSINGLE_OUTPUT)
    ps2gpu_hlsl(d3d_gs_frag_blend gs.frag ps_5_0 -DSHADER_BLEND)
    ps2gpu_hlsl(d3d_gs_frag_uint gs.frag ps_5_0 -DSINGLE_OUTPUT -DUINT_OUTPUT)
    # The native meshes (gs_mesh*.vert, gs.frag's MESH_LIT): their rounding without fused multiply-adds (NO_FMA:
    # Direct3D 11 has none for floats), the room's guard band by clip distances (GUARD_CLIP), the header's dynamic
    # offset added by spirv_to_hlsl (set 3's binding 1).
    ps2gpu_hlsl(d3d_gs_mesh_vert gs_mesh.vert vs_5_0 -DGUARD_CLIP -DNO_FMA)
    ps2gpu_hlsl(d3d_gs_mesh_gen_vert gs_mesh.vert vs_5_0 -DGUARD_CLIP -DNO_FMA -DGENERATED)
    ps2gpu_hlsl(d3d_gs_mesh_chars_gen_vert gs_mesh_chars.vert vs_5_0 -DNO_FMA -DGENERATED)
    ps2gpu_hlsl(d3d_gs_mesh_chars_vert gs_mesh_chars.vert vs_5_0 -DNO_FMA)
    ps2gpu_hlsl(d3d_gs_mesh_rw_vert gs_mesh_rw.vert vs_5_0 -DNO_FMA)
    ps2gpu_hlsl(d3d_gs_mesh_rw_gen_vert gs_mesh_rw.vert vs_5_0 -DNO_FMA -DGENERATED)
    ps2gpu_hlsl(d3d_gs_mesh_enh_vert gs_mesh.vert vs_5_0 -DENHANCED -DNO_FMA)
    ps2gpu_hlsl(d3d_gs_mesh_chars_enh_vert gs_mesh_chars.vert vs_5_0 -DENHANCED -DNO_FMA)
    # ...and with them, HLSL's mad, for a GPU that fuses it (gfx_d3d11.cpp's Fused): the same values, half the instructions.
    ps2gpu_hlsl(d3d_gs_mesh_fused_vert gs_mesh.vert vs_5_0 -DGUARD_CLIP)
    ps2gpu_hlsl(d3d_gs_mesh_chars_fused_vert gs_mesh_chars.vert vs_5_0)
    ps2gpu_hlsl(d3d_gs_mesh_rw_fused_vert gs_mesh_rw.vert vs_5_0)
    ps2gpu_hlsl(d3d_gs_mesh_enh_fused_vert gs_mesh.vert vs_5_0 -DENHANCED)
    ps2gpu_hlsl(d3d_gs_mesh_chars_enh_fused_vert gs_mesh_chars.vert vs_5_0 -DENHANCED)
    ps2gpu_hlsl(d3d_gs_frag_lit gs.frag ps_5_0 -DMESH_LIT)
    ps2gpu_hlsl(d3d_gs_frag_single_lit gs.frag ps_5_0 -DMESH_LIT -DSINGLE_OUTPUT)
    ps2gpu_hlsl(d3d_gs_frag_blend_lit gs.frag ps_5_0 -DMESH_LIT -DSHADER_BLEND)
    ps2gpu_hlsl(d3d_gs_frag_uint_lit gs.frag ps_5_0 -DMESH_LIT -DSINGLE_OUTPUT -DUINT_OUTPUT)
    ps2gpu_hlsl(d3d_date_vert date.vert vs_5_0)
    ps2gpu_hlsl(d3d_date_frag date.frag ps_5_0)
    ps2gpu_hlsl(d3d_depth_load_frag depth_load.frag ps_5_0)
    ps2gpu_hlsl(d3d_swizzle swizzle.comp cs_5_0)
    ps2gpu_hlsl(d3d_swizzle_image swizzle.comp cs_5_0 -DIMAGE -DWORD_IMAGE)
    ps2gpu_hlsl(d3d_swizzle_depth swizzle.comp cs_5_0 -DDEPTH_IMAGE)
    ps2gpu_hlsl(d3d_decode decode.comp cs_5_0)
    ps2gpu_hlsl(d3d_decode_image decode.comp cs_5_0 -DTO_IMAGE)
    ps2gpu_hlsl(d3d_mipgen mipgen.comp cs_5_0)
    ps2gpu_hlsl(d3d_patch patch.comp cs_5_0)
    ps2gpu_hlsl(d3d_shuffle shuffle.comp cs_5_0)
    ps2gpu_hlsl(d3d_fxaa fxaa.comp cs_5_0)
    ps2gpu_hlsl(d3d_downsample downsample.comp cs_5_0)
    ps2gpu_hlsl(d3d_smaa_edges smaa_edges.comp cs_5_0)
    ps2gpu_hlsl(d3d_smaa_weights smaa_weights.comp cs_5_0)
    ps2gpu_hlsl(d3d_smaa_blend smaa_blend.comp cs_5_0)
    foreach(pass RANGE 0 31)
        ps2gpu_hlsl(d3d_effects_${pass} effects.comp cs_5_0 -DPASS=${pass})
    endforeach()
endif()
add_custom_target(ps2gpu_shaders DEPENDS ${PS2GPU_SHADER_HEADERS})

add_library(ps2gpu STATIC
    ${CMAKE_CURRENT_LIST_DIR}/src/window_display.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/vulkan_display.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/d3d11_gpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/d3d11_display.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/d3d11_renderer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/gfx_d3d11.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/sdl_display.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/gpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/gfx_vulkan.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/vk_device.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/gs_renderer.cpp
    $<$<NOT:$<BOOL:${PS2HOST_NATIVE_ONLY}>>:${CMAKE_CURRENT_LIST_DIR}/src/gs_draws.cpp>
    $<$<NOT:$<BOOL:${PS2HOST_NATIVE_ONLY}>>:${CMAKE_CURRENT_LIST_DIR}/src/gs_memory.cpp>
    ${CMAKE_CURRENT_LIST_DIR}/src/scene_renderer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/scene_shadows.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/scene_motion.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/render_census.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/effects.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/threaded_renderer.cpp)
add_dependencies(ps2gpu ps2gpu_shaders)
target_include_directories(ps2gpu PUBLIC ${CMAKE_CURRENT_LIST_DIR}/include PRIVATE ${PS2GPU_SHADER_DIR}
                           ${CMAKE_CURRENT_LIST_DIR}/third_party/smaa)
target_compile_features(ps2gpu PUBLIC cxx_std_17)
target_link_libraries(ps2gpu PUBLIC SDL3::SDL3-static PRIVATE volk::volk Vulkan::Headers)
if(PS2GPU_D3D11)
    target_compile_definitions(ps2gpu PRIVATE PS2GPU_D3D11=1)
endif()
if(PS2HOST_NATIVE_ONLY)          # (host/CMakeLists.txt: all is drawn by the own renderer, scene_renderer.cpp)
    target_compile_definitions(ps2gpu PUBLIC PS2HOST_NATIVE_ONLY=1)
endif()
if(MSVC)
    target_compile_options(ps2gpu PRIVATE /W3 /Z7)        # symbols for --sample, as ps2host has
endif()

if(NOT ANDROID AND NOT PS2HOST_NATIVE_ONLY)
    add_executable(ps2gpu_smoke ${CMAKE_CURRENT_LIST_DIR}/tests/display_smoke.cpp)
    target_link_libraries(ps2gpu_smoke PRIVATE ps2gpu)
    add_executable(ps2gpu_tests ${CMAKE_CURRENT_LIST_DIR}/tests/renderer_tests.cpp)
    target_link_libraries(ps2gpu_tests PRIVATE ps2gpu)
    add_executable(ps2gpu_warm ${CMAKE_CURRENT_LIST_DIR}/tests/pipeline_warm.cpp)
    target_link_libraries(ps2gpu_warm PRIVATE ps2gpu)
endif()
