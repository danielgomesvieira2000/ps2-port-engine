# libchdr, the decoder of MAME's compressed disc images (.chd): the form many
# players keep their discs in. From its source at configure time like the
# GPU's libraries, the archive pinned by its digest. Static by default (the
# host links chdr-static); a caller that wants libchdr as a shared library
# (tools/libchdr, for the Python tools) sets BUILD_SHARED_LIBS ON first.
include_guard(GLOBAL)
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)     # (the archive's files dated when extracted)
endif()

set(WITH_SYSTEM_ZLIB OFF CACHE BOOL "" FORCE)
set(WITH_SYSTEM_ZSTD OFF CACHE BOOL "" FORCE)
set(INSTALL_STATIC_LIBS OFF CACHE BOOL "" FORCE)
# (its x64 Windows LZMA is MASM, which a clang-cl cross build has no assembler for)
set(WITH_LZMA_ASM OFF CACHE BOOL "" FORCE)
FetchContent_Declare(libchdr
    URL https://github.com/rtissera/libchdr/archive/6cde5348eb118da3baf94f75a69577a005a484fd.tar.gz
    URL_HASH SHA256=a222b1f1c842f988c2aad51e5f56ba94a423ed87ccab71f1abdb757caa7444f5)
FetchContent_MakeAvailable(libchdr)
# (its benchmark is built with it otherwise)
if(TARGET chdr-benchmark)
    set_target_properties(chdr-benchmark PROPERTIES EXCLUDE_FROM_ALL TRUE)
endif()
