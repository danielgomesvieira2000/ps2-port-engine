# Steam Audio (ValveSoftware/steam-audio, Apache-2.0): HRTF binaural and 5.1/7.1
# surround spatialization. The C SDK archive is pinned by SHA-256 and fetched
# once (shared via engine/tools/deps_cache.py). Headers are exposed via the
# `steamaudio_headers` INTERFACE target; the runtime shared library (phonon.dll
# / libphonon.so) is loaded dynamically at runtime so executables carry no new
# DT_NEEDED / PE import dependencies and degrade cleanly if absent.
include_guard(GLOBAL)
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

FetchContent_Declare(steamaudio
    URL https://github.com/ValveSoftware/steam-audio/releases/download/v4.8.1/steamaudio_4.8.1.zip
    URL_HASH SHA256=4a0aa5ec1176f38f0b0993a37c2259d9e86f27e22d5e24f83ec4c3cb9a1d5449)
FetchContent_MakeAvailable(steamaudio)

if(NOT TARGET steamaudio_headers)
    add_library(steamaudio_headers INTERFACE)
    target_include_directories(steamaudio_headers INTERFACE ${steamaudio_SOURCE_DIR}/include)
endif()

set(_sa_runtime_lib "")
if(WIN32)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(_sa_runtime_lib "${steamaudio_SOURCE_DIR}/lib/windows-x64/phonon.dll")
    else()
        set(_sa_runtime_lib "${steamaudio_SOURCE_DIR}/lib/windows-x86/phonon.dll")
    endif()
elseif(ANDROID)
    if(CMAKE_ANDROID_ARCH_ABI STREQUAL "arm64-v8a")
        set(_sa_runtime_lib "${steamaudio_SOURCE_DIR}/lib/android-armv8/libphonon.so")
    elseif(CMAKE_ANDROID_ARCH_ABI STREQUAL "armeabi-v7a")
        set(_sa_runtime_lib "${steamaudio_SOURCE_DIR}/lib/android-armv7/libphonon.so")
    elseif(CMAKE_ANDROID_ARCH_ABI STREQUAL "x86_64")
        set(_sa_runtime_lib "${steamaudio_SOURCE_DIR}/lib/android-x64/libphonon.so")
    endif()
elseif(APPLE)
    set(_sa_runtime_lib "${steamaudio_SOURCE_DIR}/lib/osx/libphonon.dylib")
elseif(UNIX)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        set(_sa_runtime_lib "${steamaudio_SOURCE_DIR}/lib/linux-x64/libphonon.so")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(i.86|x86)$")
        set(_sa_runtime_lib "${steamaudio_SOURCE_DIR}/lib/linux-x86/libphonon.so")
    endif()
endif()
set_target_properties(steamaudio_headers PROPERTIES PS2_STEAMAUDIO_RUNTIME_LIB "${_sa_runtime_lib}")

function(ps2_copy_steam_audio_runtime target)
    get_target_property(_sa_runtime steamaudio_headers PS2_STEAMAUDIO_RUNTIME_LIB)
    if(_sa_runtime AND EXISTS "${_sa_runtime}")
        get_filename_component(_sa_name "${_sa_runtime}" NAME)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${_sa_runtime}"
                    "$<TARGET_FILE_DIR:${target}>/${_sa_name}"
            COMMENT "Copying Steam Audio runtime (${_sa_name}) beside ${target}")
    endif()
endfunction()
