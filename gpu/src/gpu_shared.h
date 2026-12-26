/* What the library's sources share whatever the graphics API: the device
   lost, and what the GPU's work was counted as. */

#ifndef PS2GPU_GPU_SHARED_H
#define PS2GPU_GPU_SHARED_H

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "ps2gpu/gs_renderer.h"

namespace ps2gpu {

namespace gfx {
class Device;
}

/* A submission, present or wait found the device lost (VK_ERROR_DEVICE_LOST: the GPU hung or faulted, the driver
   reset it): DeviceLost (gs_renderer.h) says so until the device is made again (Display::ResetDevice). */
inline std::atomic<bool> g_device_lost{false};
inline bool Lost() { return g_device_lost.load(std::memory_order_relaxed); }
/* SubmitStats: submissions, the time spent waiting for the GPU, and what
   waited (a read-back of which kind, a resize, a full ring). */
inline std::uint64_t g_submits = 0;
inline double g_wait_seconds = 0;
inline GpuWaitObserver g_wait_observer = nullptr;      // SetGpuWaitObserver
/* The GPU's time on the command buffers handed over, in all (timestamps at
   each one's start and end; GpuBusyNanoseconds). */
inline std::atomic<std::uint64_t> g_gpu_ns{0};
/* PS2HOST_GPU_PROFILE: the GPU's time by what it did (GpuProfileReport). */
enum ProfileKind { kProfOther, kProfDraw, kProfSwizzle, kProfLinear, kProfMemory, kProfFeedback, kProfDecode,
                   kProfUpload, kProfClear, kProfDate, kProfReadback, kProfEffects, kProfPassBegin, kProfPassEnd, kProfExpand,
                   kProfKinds };
inline std::atomic<std::uint64_t> g_profile_ns[kProfKinds] = {};
/* PS2HOST_GPU_PROFILE: the draws' time by their tag too (Mark: the
   renderer's - its target and what kind of draw), for the report's list of
   the dearest. Only where the slots are retired, under the lock. */
inline std::mutex g_draw_ns_lock;
inline std::unordered_map<std::uint32_t, std::uint64_t> g_draw_ns;
/* PS2HOST_GPU_PIXELS (Vulkan): the draws of each tag and the pixels their shaders ran for, under the lock too. */
struct DrawnPixels { std::uint64_t draws = 0, pixels = 0; };
inline std::unordered_map<std::uint32_t, DrawnPixels> g_draw_pixels;
/* The display's own GPU time (Vulkan, with PS2HOST_GPU_PROFILE or _REPORT): the picture's copy, its smoothing, the way to the window. */
enum DisplayWork { kDisplayCopy, kDisplaySmooth, kDisplayWindow, kDisplayWorks };
inline std::atomic<std::uint64_t> g_display_ns[kDisplayWorks] = {};
inline std::atomic<std::uint64_t> g_display_pictures{0};
inline bool GpuTimed() {
    static const bool on = std::getenv("PS2HOST_GPU_PROFILE") || std::getenv("PS2HOST_GPU_REPORT");
    return on;
}
struct WaitReason { const char* why; std::uint64_t count; double seconds; };
inline WaitReason g_waits[16] = {};
inline void CountWait(const char* why, double seconds) {
    for (WaitReason& w : g_waits) {
        if (!w.why) w.why = why;
        if (w.why == why || std::string(w.why) == why) {
            ++w.count;
            w.seconds += seconds;
            return;
        }
    }
}

/* SetPipelineCacheDir's directory ("" for none: a scripted run's). */
std::string PipelineCacheDir();

/* The GS renderer on a device (gs_renderer.cpp). */
std::unique_ptr<GsRenderer> MakeGsRenderer(gfx::Device& device, std::string* error);
/* The GS renderer on a D3D11Gpu (d3d11_renderer.cpp). */
std::unique_ptr<GsRenderer> CreateD3D11GsRenderer(Gpu& gpu, std::string* error);

}  // namespace ps2gpu

#endif  /* PS2GPU_GPU_SHARED_H */
