# A player's own movies in AV1 + Opus (WebM, MKV) on every system
# (host/src/webm_file.cpp): dav1d 1.5.1 (BSD-2-Clause; AV1) and libopus 1.5.2
# (BSD-3-Clause; Opus), pinned releases downloaded by hash and built here.
#
# dav1d is a Meson project: its C sources are built here directly, without
# its assembly (no NASM needed anywhere; the C paths are its reference ones,
# every platform alike), its templates once for 8-bit and once for 10/12-bit
# pictures. libopus builds with its own CMake.
#
# PS2HOST_AV1=OFF leaves them out (media_file.h then has the system's
# decoders alone).

# (Off by default on Android until an APK build has been tried with it.)
if(ANDROID)
    set(ps2_av1_default OFF)
else()
    set(ps2_av1_default ON)
endif()
option(PS2HOST_AV1 "AV1 + Opus movies on every system (dav1d, libopus)" ${ps2_av1_default})
if(NOT PS2HOST_AV1)
    return()
endif()
enable_language(C)

set(av1_dir ${CMAKE_CURRENT_BINARY_DIR}/third_party)
foreach(entry
        "dav1d-1.5.1|dav1d-1.5.1.tar.xz|https://downloads.videolan.org/pub/videolan/dav1d/1.5.1/dav1d-1.5.1.tar.xz|401813f1f89fa8fd4295805aa5284d9aed9bc7fc1fdbe554af4292f64cbabe21"
        "opus-1.5.2|opus-1.5.2.tar.gz|https://downloads.xiph.org/releases/opus/opus-1.5.2.tar.gz|65c1d2f78b9f2fb20082c38cbe47c951ad5839345876e46941612ee87f9a7ce1")
    string(REPLACE "|" ";" parts "${entry}")
    list(GET parts 0 folder)
    list(GET parts 1 archive)
    list(GET parts 2 url)
    list(GET parts 3 sha)
    if(NOT EXISTS ${av1_dir}/${folder})
        if(NOT EXISTS ${av1_dir}/${archive})
            file(DOWNLOAD ${url} ${av1_dir}/${archive} EXPECTED_HASH SHA256=${sha} TLS_VERIFY ON)
        endif()
        file(ARCHIVE_EXTRACT INPUT ${av1_dir}/${archive} DESTINATION ${av1_dir})
    endif()
endforeach()

# ---- dav1d
set(dav1d_root ${av1_dir}/dav1d-1.5.1)
set(dav1d_config ${av1_dir}/dav1d_config)
if(WIN32)
    set(dav1d_unix 0)
else()
    set(dav1d_unix 1)
endif()
file(WRITE ${dav1d_config}/config.h.new
"/* dav1d's config.h, as its Meson build would make it: C only, no assembly. */
#define ARCH_AARCH64 0
#define ARCH_ARM 0
#define ARCH_LOONGARCH 0
#define ARCH_LOONGARCH32 0
#define ARCH_LOONGARCH64 0
#define ARCH_PPC64LE 0
#define ARCH_RISCV 0
#define ARCH_RV32 0
#define ARCH_RV64 0
#define ARCH_X86 0
#define ARCH_X86_32 0
#define ARCH_X86_64 0
#define CONFIG_16BPC 1
#define CONFIG_8BPC 1
#define CONFIG_LOG 0
#define CONFIG_MACOS_KPERF 0
#define ENDIANNESS_BIG 0
#define HAVE_ASM 0
#define HAVE_ALIGNED_ALLOC 0
#define HAVE_POSIX_MEMALIGN ${dav1d_unix}
#define HAVE_MEMALIGN 0
#define HAVE_DLSYM 0
#define HAVE_UNISTD_H ${dav1d_unix}
#define HAVE_IO_H 0
#define HAVE_SYS_TYPES_H 1
#define HAVE_PTHREAD_NP_H 0
#define HAVE_PTHREAD_GETAFFINITY_NP 0
#define HAVE_PTHREAD_SETAFFINITY_NP 0
#define HAVE_PTHREAD_SETNAME_NP 0
#define HAVE_PTHREAD_SET_NAME_NP 0
#define HAVE_GETAUXVAL 0
#define HAVE_ELF_AUX_INFO 0
#define HAVE_CLOCK_GETTIME ${dav1d_unix}
#define HAVE_C11_GENERIC 1
#define TRIM_DSP_FUNCTIONS 0
")
file(WRITE ${dav1d_config}/vcs_version.h.new "#define DAV1D_VERSION \"1.5.1\"\n")
foreach(name config.h vcs_version.h)
    configure_file(${dav1d_config}/${name}.new ${dav1d_config}/${name} COPYONLY)
endforeach()

set(dav1d_sources cdf.c cpu.c ctx.c data.c decode.c dequant_tables.c getbits.c intra_edge.c itx_1d.c lf_mask.c
    lib.c log.c mem.c msac.c obu.c pal.c picture.c qm.c ref.c refmvs.c scan.c tables.c thread_task.c warpmv.c wedge.c)
set(dav1d_templates cdef_apply_tmpl.c cdef_tmpl.c fg_apply_tmpl.c filmgrain_tmpl.c ipred_prepare_tmpl.c ipred_tmpl.c
    itx_tmpl.c lf_apply_tmpl.c loopfilter_tmpl.c looprestoration_tmpl.c lr_apply_tmpl.c mc_tmpl.c recon_tmpl.c)
list(TRANSFORM dav1d_sources PREPEND ${dav1d_root}/src/)
list(TRANSFORM dav1d_templates PREPEND ${dav1d_root}/src/)
if(WIN32)
    list(APPEND dav1d_sources ${dav1d_root}/src/win32/thread.c)
endif()

function(ps2_dav1d_target target)
    target_include_directories(${target} PRIVATE ${dav1d_config} ${dav1d_root} ${dav1d_root}/include ${dav1d_root}/src)
    set_target_properties(${target} PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS _CRT_DECLARE_NONSTDC_NAMES)
    if(WIN32)
        target_compile_definitions(${target} PRIVATE _WIN32_WINNT=0x0601 UNICODE _UNICODE)
    else()
        target_compile_definitions(${target} PRIVATE _GNU_SOURCE)
    endif()
    if(MSVC)
        target_compile_options(${target} PRIVATE /W0)
    else()
        target_compile_options(${target} PRIVATE -w)
    endif()
endfunction()

add_library(ps2_dav1d_8 OBJECT ${dav1d_templates})
target_compile_definitions(ps2_dav1d_8 PRIVATE BITDEPTH=8)
ps2_dav1d_target(ps2_dav1d_8)
add_library(ps2_dav1d_16 OBJECT ${dav1d_templates})
target_compile_definitions(ps2_dav1d_16 PRIVATE BITDEPTH=16)
ps2_dav1d_target(ps2_dav1d_16)
add_library(ps2_dav1d STATIC ${dav1d_sources} $<TARGET_OBJECTS:ps2_dav1d_8> $<TARGET_OBJECTS:ps2_dav1d_16>)
ps2_dav1d_target(ps2_dav1d)
target_include_directories(ps2_dav1d INTERFACE ${dav1d_root}/include)
if(NOT WIN32)
    find_package(Threads REQUIRED)
    target_link_libraries(ps2_dav1d PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
    if(NOT APPLE AND NOT ANDROID)
        target_link_libraries(ps2_dav1d PUBLIC m)
    endif()
endif()

# ---- libopus
set(OPUS_BUILD_SHARED_LIBRARY OFF CACHE BOOL "" FORCE)
# (Its x86 intrinsics: per-file SSE4.1 flags clang-cl does not take - and a
# movie's sound needs a fraction of a percent of a processor without them.)
set(OPUS_DISABLE_INTRINSICS ON CACHE BOOL "" FORCE)
set(OPUS_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(OPUS_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
set(OPUS_INSTALL_PKG_CONFIG_MODULE OFF CACHE BOOL "" FORCE)
set(OPUS_INSTALL_CMAKE_CONFIG_MODULE OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
add_subdirectory(${av1_dir}/opus-1.5.2 ${CMAKE_CURRENT_BINARY_DIR}/opus EXCLUDE_FROM_ALL)
if(MSVC)
    target_compile_options(opus PRIVATE /W0)
else()
    # (its asserts name their file: without the folder it was built in, which may be a machine's own)
    target_compile_options(opus PRIVATE -w "-ffile-prefix-map=${av1_dir}/=")
endif()

target_sources(ps2host PRIVATE ${CMAKE_CURRENT_LIST_DIR}/src/webm_file.cpp)
target_link_libraries(ps2host PRIVATE ps2_dav1d opus)
target_compile_definitions(ps2host PRIVATE PS2HOST_AV1=1)
