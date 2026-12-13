# libchdr as a shared library, for the Python tools (ps2decomp/chd.py builds
# it here on first need, into engine/build/libchdr): the same pinned source
# as the port's.
cmake_minimum_required(VERSION 3.20)
project(ps2_libchdr C)
set(BUILD_SHARED_LIBS ON)
include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/libchdr.cmake)
if(WIN32)
    set_target_properties(chdr PROPERTIES PREFIX "")    # chdr.dll whatever the compiler (MinGW's: libchdr.dll)
endif()
foreach(kind RUNTIME LIBRARY)
    foreach(config "" _DEBUG _RELEASE _RELWITHDEBINFO _MINSIZEREL)
        set_target_properties(chdr PROPERTIES ${kind}_OUTPUT_DIRECTORY${config} ${CMAKE_BINARY_DIR})
    endforeach()
endforeach()
