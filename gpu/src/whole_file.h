/* A file written whole: beside its place, flushed to the disk, then put there in one step - a power cut or a full disk
   leaves the one before, never half a one. (The host's own is save::PutWhole; this library stands without the host.) */
#pragma once

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <system_error>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace ps2gpu {

inline bool PutWhole(const std::filesystem::path& path, const void* bytes, std::size_t count) {
    std::filesystem::path fresh = path;
    fresh += ".new";
#ifdef _WIN32
    std::FILE* f = _wfopen(fresh.c_str(), L"wb");
#else
    std::FILE* f = std::fopen(fresh.c_str(), "wb");
#endif
    if (!f) return false;
    bool good = std::fwrite(bytes, 1, count, f) == count && std::fflush(f) == 0;
#ifdef _WIN32
    good = good && _commit(_fileno(f)) == 0;
#else
    good = good && fsync(fileno(f)) == 0;
#endif
    good = std::fclose(f) == 0 && good;
    std::error_code error;
    if (good) std::filesystem::rename(fresh, path, error);      // (over the one there, on Windows too)
    if (good && !error) return true;
    std::filesystem::remove(fresh, error);
    return false;
}

}  // namespace ps2gpu
