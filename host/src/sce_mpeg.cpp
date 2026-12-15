/*
 * Native Sony PS2 SDK libmpeg (sceMpeg*) HLE (ps2host/native_video.h).
 *
 * Replaces guest libmpeg + per-macroblock IPU hardware emulation with our
 * clean-room native Mpeg2Decoder + PssDemuxer + direct-to-GPU YUV420 texture
 * presenter, while preserving the game's own disc streaming, audio callbacks
 * (sdr Core 0 PCM), and input/skip control flow.
 *
 * When PS2HOST_NATIVE_VIDEO=0 (or `native_video=off`), every sceMpeg* hook
 * transparently delegates back to the original lifted guest function so the
 * emulated ipu.cpp path remains available for A/B testing.
 */

#include "ps2host/native_video.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "ps2host/host.h"
#include "ps2host/iop_sound.h"
#include "ps2host/ipu.h"
#include "ps2host/memory.h"
#include "ps2host/run.h"

namespace ps2host {

namespace {

// Sony PS2 libmpeg callback types & stream types (ee/include/libmpeg.h).
constexpr s32 kCbNodata = 1;
constexpr s32 kCbBackground = 4;
constexpr s32 kCbTimeStamp = 5;
constexpr s32 kCbStr = 5;
constexpr s32 kStrAdpcm = 1;
constexpr s32 kStrPcm = 2;

// Standard Sony PS2 sceMpeg struct offsets (EE 64-bit long alignment).
constexpr u32 kOffWidth = 0x00;
constexpr u32 kOffHeight = 0x04;
constexpr u32 kOffFrameCount = 0x08;
constexpr u32 kOffPts = 0x10;
constexpr u32 kOffDts = 0x18;
constexpr u32 kOffFlags = 0x20;
constexpr u32 kOffPtsValid = 0x28;
constexpr u32 kOffDtsValid = 0x30;

// Scratch area inside guest work_area reserved for synthetic sceMpegCbData* structs.
constexpr u32 kCbScratchSize = 64;

struct CallbackEntry {
    u32 fn = 0;
    u32 data = 0;
};

struct StrCallbackKey {
    s32 type = 0;
    s32 ch = 0;
    bool operator==(const StrCallbackKey& o) const { return type == o.type && ch == o.ch; }
};

struct StrCallbackKeyHash {
    std::size_t operator()(const StrCallbackKey& k) const {
        return std::size_t((u32(k.type) << 8) ^ u32(k.ch));
    }
};

struct MpegSession {
    u32 mp_addr = 0;
    u32 work_addr = 0;
    u32 work_size = 0;
    bool ended = false;
    bool ref_i_err = false;
    u32 frame_count = 0;
    Mpeg2Decoder decoder;
    PssDemuxer demuxer;
    NativeVideoSync sync;
    Yuv420Frame last_frame;
    bool has_last_frame = false;
    std::unordered_map<s32, CallbackEntry> callbacks;
    std::unordered_map<StrCallbackKey, CallbackEntry, StrCallbackKeyHash> str_callbacks;
};

struct State {
    std::unordered_map<u32, std::unique_ptr<MpegSession>> sessions;
    std::unordered_map<u32, GuestFunction> originals;  // address -> lifted guest function (fallback)
    const FunctionEntry* table = nullptr;
    std::size_t table_count = 0;
    bool fill_vobuf = false;
};

State& S() {
    static State s;
    return s;
}

std::atomic<bool> g_sce_mpeg_native_active{false};

void ReturnI32(lifted::Context& c, s32 value) { c.r[2] = u64(s64(value)); }

bool FallbackIfDisabled(lifted::Context& c) {
    if (NativeVideoEnabled()) return false;
    const auto& stack = CurrentCalls();
    if (stack.empty()) return false;
    const u32 addr = stack.back();
    auto it = S().originals.find(addr);
    if (it != S().originals.end() && it->second) {
        it->second(c);
        return true;
    }
    return false;
}

MpegSession* FindSession(u32 mp_addr) {
    auto it = S().sessions.find(mp_addr);
    return it == S().sessions.end() ? nullptr : it->second.get();
}

// Invokes a guest callback fn(mp, cbdata, user_data) safely on the live EE
// thread Context `c` (never a stack copy: threads.cpp's LoopHead requires
// `&c == &s.current->context` whenever a loop ticks or interrupts fire).
// When `cbdata` is 0, stages a 64-byte synthetic sceMpegCbData struct on the
// guest stack (carrying `cb_type` at +0) so it never collides with guest work_area.
s32 CallGuestCb(lifted::Context& c, u32 fn, u32 mp, u32 cbdata, u32 user_data, s32 cb_type = 0,
                u64* out_pts = nullptr) {
    if (!fn) return 1;
    const lifted::Context saved = c;
    u32 scratch = cbdata;
    if (!scratch) {
        c.r[29] = lifted::Sx32(u32(c.r[29]) - kCbScratchSize);
        scratch = u32(c.r[29]);
        Memory& m = GuestMemory();
        u8 zeros[kCbScratchSize] = {};
        m.WriteBytes(scratch, zeros, sizeof zeros);
        m.Write(scratch + 0x00, u32(cb_type), 4);
    }
    c.r[4] = mp;
    c.r[5] = scratch;
    c.r[6] = user_data;
    Dispatch(c, fn);
    const s32 res = s32(c.r[2]);
    if (out_pts && scratch) {
        *out_pts = GuestMemory().Read(scratch + 0x08, 8);
    }
    // Restore caller registers while keeping scheduler-owned budget/attention live.
    const s64 live_budget = c.budget;
    const u32 live_attention = c.attention;
    c = saved;
    c.budget = live_budget;
    c.attention = live_attention;
    return res;
}

void WriteMpegFields(MpegSession& sess, const Yuv420Frame& frame) {
    Memory& m = GuestMemory();
    const u32 mp = sess.mp_addr;
    if (!mp) return;
    m.Write(mp + kOffWidth, frame.width, 4);
    m.Write(mp + kOffHeight, frame.height, 4);
    m.Write(mp + kOffFrameCount, sess.frame_count, 4);
    m.Write(mp + kOffPts, frame.pts_90khz, 8);
    m.Write(mp + kOffDts, frame.pts_90khz, 8);
    m.Write(mp + kOffPtsValid, frame.has_pts ? 1ull : 0ull, 8);
    m.Write(mp + kOffDtsValid, frame.has_pts ? 1ull : 0ull, 8);
}

// ---------------------------------------------------------------- sceMpeg* HLE entry points

void HleSceMpegInit(lifted::Context& c) {
    if (FallbackIfDisabled(c)) return;
    S().fill_vobuf = std::getenv("PS2HOST_NATIVE_VIDEO_FILL_VOBUF") != nullptr;
    ReturnI32(c, 0);
}

void HleSceMpegCreate(lifted::Context& c) {
    if (FallbackIfDisabled(c)) return;
    const u32 mp = u32(c.r[4]);
    const u32 work = u32(c.r[5]);
    const u32 work_size = u32(c.r[6]);
    // Run the original guest sceMpegCreate first when available so mp->sys and
    // its stream callback table remain valid for games that keep their own
    // lifted sceMpegDemuxPssRing / sceMpegAddStrCallback.
    const auto& stack = CurrentCalls();
    if (!stack.empty()) {
        auto it = S().originals.find(stack.back());
        if (it != S().originals.end() && it->second) {
            it->second(c);
        }
    }
    auto sess = std::make_unique<MpegSession>();
    sess->mp_addr = mp;
    sess->work_addr = work;
    sess->work_size = work_size;
    sess->sync.Reset();
    MpegSession* raw = sess.get();
    sess->demuxer.SetVideoCallback([raw](const u8* data, std::size_t size, u64 pts, bool has_pts) {
        raw->decoder.Feed(data, size, pts, has_pts);
    });
    S().sessions[mp] = std::move(sess);
    g_sce_mpeg_native_active.store(true, std::memory_order_release);
    if (mp) {
        Memory& m = GuestMemory();
        m.Write(mp + kOffWidth, 0u, 4);
        m.Write(mp + kOffHeight, 0u, 4);
        m.Write(mp + kOffFrameCount, 0u, 4);
        m.Write(mp + kOffFlags, 0ull, 8);
    }
    Note("native_video sceMpegCreate", "native video: sceMpegCreate intercepted (GPU YUV420 path active)");
    ReturnI32(c, s32(mp));
}

void HleSceMpegDelete(lifted::Context& c) {
    if (FallbackIfDisabled(c)) return;
    const u32 mp = u32(c.r[4]);
    S().sessions.erase(mp);
    if (S().sessions.empty()) {
        g_sce_mpeg_native_active.store(false, std::memory_order_release);
        ClearNativeVideoFrame();
    }
    ReturnI32(c, 0);
}

void HleSceMpegAddCallback(lifted::Context& c) {
    if (FallbackIfDisabled(c)) return;
    const u32 mp = u32(c.r[4]);
    const s32 type = s32(c.r[5]);
    const u32 cb = u32(c.r[6]);
    const u32 data = u32(c.r[7]);
    if (MpegSession* sess = FindSession(mp)) {
        sess->callbacks[type] = CallbackEntry{cb, data};
    }
    ReturnI32(c, 0);
}

void HleSceMpegAddStrCallback(lifted::Context& c) {
    if (FallbackIfDisabled(c)) return;
    const u32 mp = u32(c.r[4]);
    const s32 str_type = s32(c.r[5]);
    const s32 ch = s32(c.r[6]);
    const u32 cb = u32(c.r[7]);
    // 5th argument ($a4 = r[8] on EE O32/N32/EABI64) is user data.
    const u32 data = u32(c.r[8]);
    if (MpegSession* sess = FindSession(mp)) {
        sess->str_callbacks[StrCallbackKey{str_type, ch}] = CallbackEntry{cb, data};
    }
    ReturnI32(c, 0);
}

void HleSceMpegReset(lifted::Context& c) {
    if (FallbackIfDisabled(c)) return;
    const u32 mp = u32(c.r[4]);
    if (MpegSession* sess = FindSession(mp)) {
        sess->decoder.Reset();
        sess->demuxer.Reset();
        sess->sync.Reset();
        sess->ended = false;
        sess->ref_i_err = false;
        sess->frame_count = 0;
        sess->has_last_frame = false;
    }
    IpuResetState();
    ReturnI32(c, 0);
}

void HleSceMpegIsEnd(lifted::Context& c) {
    if (FallbackIfDisabled(c)) return;
    const u32 mp = u32(c.r[4]);
    const MpegSession* sess = FindSession(mp);
    ReturnI32(c, (sess && sess->ended) ? 1 : 0);
}

void HleSceMpegIsRefIErr(lifted::Context& c) {
    if (FallbackIfDisabled(c)) return;
    const u32 mp = u32(c.r[4]);
    const MpegSession* sess = FindSession(mp);
    ReturnI32(c, (sess && sess->ref_i_err) ? 1 : 0);
}

void HleSceMpegSetDecodeMode(lifted::Context& c) {
    if (FallbackIfDisabled(c)) return;
    ReturnI32(c, 0);
}

// sceMpegDemuxPssRing(mp, bss, size, ring, ring_size) / sceMpegDemuxPss(mp, bss, size)
void DemuxImpl(lifted::Context& c, bool is_ring) {
    const u32 mp = u32(c.r[4]);
    const u32 bss = u32(c.r[5]);
    const u32 size = u32(c.r[6]);
    const u32 ring = is_ring ? u32(c.r[7]) : bss;
    const u32 ring_size = is_ring ? u32(c.r[8]) : size;
    MpegSession* sess = FindSession(mp);
    if (!sess || size == 0) {
        ReturnI32(c, 0);
        return;
    }

    Memory& m = GuestMemory();
    // Copy the demuxed slice (handling ring wrap cleanly).
    std::vector<u8> chunk(size);
    if (is_ring && ring_size > 0 && bss >= ring && bss < ring + ring_size) {
        const u32 first = std::min(size, (ring + ring_size) - bss);
        if (const u8* p = m.Translate(bss, first)) std::memcpy(chunk.data(), p, first);
        if (first < size) {
            const u32 rem = size - first;
            if (const u8* p = m.Translate(ring, rem)) std::memcpy(chunk.data() + first, p, rem);
        }
    } else {
        if (const u8* p = m.Translate(bss, size)) std::memcpy(chunk.data(), p, size);
    }

    // Forward audio private stream 1 payloads to any guest sceMpegStrPCM callback
    // so AC2's native sdr Core 0 PCM ring stays fed by the game's own callback.
    sess->demuxer.SetAudioCallback([&](u8 sub_id, const u8* payload, std::size_t len, u64 pts, bool has_pts) {
        auto it = sess->str_callbacks.find(StrCallbackKey{kStrPcm, s32(sub_id & 0x0F)});
        if (it == sess->str_callbacks.end())
            it = sess->str_callbacks.find(StrCallbackKey{kStrAdpcm, s32(sub_id & 0x0F)});
        if (it == sess->str_callbacks.end() || !it->second.fn || !sess->work_addr || sess->work_size < kCbScratchSize + 256)
            return;
        // Stage audio payload inside the tail of work_area (unused in native mode) and
        // populate sceMpegCbDataStr { s32 type, u32 header, u32 data, u32 len, u64 pts, u64 dts }.
        const u32 cb_addr = sess->work_addr;
        const u32 data_addr = sess->work_addr + kCbScratchSize;
        const u32 cap = sess->work_size - kCbScratchSize;
        std::size_t off = 0;
        while (off < len) {
            const u32 piece = u32(std::min<std::size_t>(len - off, cap));
            m.WriteBytes(data_addr, payload + off, piece);
            m.Write(cb_addr + 0x00, u32(kCbStr), 4);
            m.Write(cb_addr + 0x04, 0u, 4);          // header
            m.Write(cb_addr + 0x08, data_addr, 4);   // data
            m.Write(cb_addr + 0x0C, piece, 4);       // len
            m.Write(cb_addr + 0x10, has_pts ? pts : ~0ull, 8);
            m.Write(cb_addr + 0x18, ~0ull, 8);
            CallGuestCb(c, it->second.fn, mp, cb_addr, it->second.data);
            off += piece;
        }
    });

    sess->demuxer.Feed(chunk.data(), chunk.size());
    if (sess->demuxer.Ended()) sess->ended = true;
    ReturnI32(c, s32(size));
}

void HleSceMpegDemuxPssRing(lifted::Context& c) {
    if (FallbackIfDisabled(c)) return;
    DemuxImpl(c, true);
}

void HleSceMpegDemuxPss(lifted::Context& c) {
    if (FallbackIfDisabled(c)) return;
    DemuxImpl(c, false);
}

// sceMpegGetPicture(mp, rgb32, mbcount): decodes one progressive frame via our
// native Mpeg2Decoder and publishes it straight to the GPU YUV420 presenter.
void HleSceMpegGetPicture(lifted::Context& c) {
    if (FallbackIfDisabled(c)) return;
    const u32 mp = u32(c.r[4]);
    const u32 rgb32_addr = u32(c.r[5]);
    const u32 mbcount = u32(c.r[6]);
    MpegSession* sess = FindSession(mp);
    if (!sess) {
        ReturnI32(c, -1);
        return;
    }

    auto invoke_bg = [&]() {
        const auto bg = sess->callbacks.find(kCbBackground);
        if (bg != sess->callbacks.end() && bg->second.fn) {
            CallGuestCb(c, bg->second.fn, mp, 0, bg->second.data, kCbBackground);
        }
    };
    auto drain_dma4 = [&]() -> bool {
        std::vector<u8> chunk;
        const std::size_t drained = IpuDrainToChannel(&chunk, 16384);
        if (drained > 0) {
            sess->decoder.Feed(chunk.data(), chunk.size());
            return true;
        }
        return false;
    };

    // Pump guest background callback (sound tick / audio-disc streaming) once per picture.
    invoke_bg();

    Yuv420Frame frame;
    bool got = sess->decoder.DecodeNextFrame(&frame);
    if (!got && drain_dma4()) {
        got = sess->decoder.DecodeNextFrame(&frame);
    }

    // If more video ES bytes are needed, drain DMA channel 4 (TO_IPU) and invoke
    // guest sceMpegCbNodata so the game's streaming/reader thread feeds the next
    // chunk (either via sceMpegDemuxPssRing or via viBuf -> DMA channel 4).
    const auto nodata_it = sess->callbacks.find(kCbNodata);
    for (int tries = 0; !got && tries < 4096; ++tries) {
        if (sess->demuxer.Ended() || sess->decoder.SequenceEnded()) break;
        if (drain_dma4()) {
            got = sess->decoder.DecodeNextFrame(&frame);
            if (got) break;
        }
        if (nodata_it == sess->callbacks.end() || !nodata_it->second.fn) break;
        const s32 res = CallGuestCb(c, nodata_it->second.fn, mp, 0, nodata_it->second.data, kCbNodata);
        if (drain_dma4()) {
            got = sess->decoder.DecodeNextFrame(&frame);
            if (got) break;
        }
        got = sess->decoder.DecodeNextFrame(&frame);
        if (got || res <= 0 || sess->demuxer.Ended() || sess->decoder.SequenceEnded()) break;
        if ((tries & 15) == 15) invoke_bg();
    }
    if (!got && (sess->demuxer.Ended() || sess->decoder.SequenceEnded())) {
        got = sess->decoder.Flush(&frame);
        if (!got) sess->ended = true;
    }
    if (!got) {
        if (sess->decoder.SequenceEnded()) sess->ended = true;
        ReturnI32(c, 0);
        return;
    }

    // Query guest timestamp callback if registered (keeps viBuf's TS ring drained).
    const auto ts_it = sess->callbacks.find(kCbTimeStamp);
    if (ts_it != sess->callbacks.end() && ts_it->second.fn) {
        u64 pts = ~0ull;
        CallGuestCb(c, ts_it->second.fn, mp, 0, ts_it->second.data, kCbTimeStamp, &pts);
        if (!frame.has_pts && s64(pts) >= 0) {
            frame.pts_90khz = pts;
            frame.has_pts = true;
        }
    }

    ++sess->frame_count;
    sess->last_frame = frame;
    sess->has_last_frame = true;
    WriteMpegFields(*sess, frame);

    // Publish progressive YUV420 frame directly to the GPU presenter.
    PublishNativeVideoFrame(frame);

    // Optional compatibility mode: populate guest voBuf (sceIpuRGB32 macroblocks)
    // if requested for games that composite GS UI directly over decoded macroblocks.
    if (S().fill_vobuf && rgb32_addr && mbcount > 0) {
        const std::size_t bytes = std::size_t(mbcount) * 1024u;
        if (u8* dst = GuestMemory().Translate(rgb32_addr, bytes)) {
            Yuv420ToIpuMacroblocks(frame, reinterpret_cast<u32*>(dst), mbcount, NativeVideoNearestChroma());
        }
    }

    ReturnI32(c, 0);
}

struct MpegRoutine {
    const char* name;
    GuestFunction fn;
};

const MpegRoutine kMpegRoutines[] = {
    {"sceMpegInit", HleSceMpegInit},
    {"sceMpegCreate", HleSceMpegCreate},
    {"sceMpegDelete", HleSceMpegDelete},
    {"sceMpegAddCallback", HleSceMpegAddCallback},
    {"sceMpegAddStrCallback", HleSceMpegAddStrCallback},
    {"sceMpegReset", HleSceMpegReset},
    {"sceMpegIsEnd", HleSceMpegIsEnd},
    {"sceMpegIsRefIErr", HleSceMpegIsRefIErr},
    {"sceMpegSetDecodeMode", HleSceMpegSetDecodeMode},
    {"sceMpegDemuxPssRing", HleSceMpegDemuxPssRing},
    {"sceMpegDemuxPss", HleSceMpegDemuxPss},
    {"sceMpegGetPicture", HleSceMpegGetPicture},
    {"sceMpegGetPictureRAW8", HleSceMpegGetPicture},
};

}  // namespace

void InstallSceMpegOverrides(const FunctionEntry* table, std::size_t count) {
    S().table = table;
    S().table_count = count;
    if (!table || count == 0) return;
    for (std::size_t i = 0; i < count; ++i) {
        if (!table[i].name) continue;
        for (const MpegRoutine& r : kMpegRoutines) {
            if (std::strcmp(table[i].name, r.name) == 0) {
                S().originals[table[i].address] = table[i].function;
                Override(table[i].address, r.fn, r.name);
                Note(std::string("sdk ") + r.name,
                     std::string("SDK routine ") + r.name + " runs via native MPEG-2 video HLE");
                break;
            }
        }
    }
}

bool RegisterSceMpegFunction(const char* name, u32 address) {
    if (!name || !address) return false;
    for (const MpegRoutine& r : kMpegRoutines) {
        if (std::strcmp(name, r.name) == 0) {
            if (S().table) {
                for (std::size_t i = 0; i < S().table_count; ++i) {
                    if (S().table[i].address == address && S().table[i].function) {
                        S().originals[address] = S().table[i].function;
                        break;
                    }
                }
            }
            Override(address, r.fn, r.name);
            return true;
        }
    }
    return false;
}

bool SceMpegNativeActive() {
    return NativeVideoEnabled() && g_sce_mpeg_native_active.load(std::memory_order_acquire) && HasNativeVideoFrame();
}

void OnFmvPlaybackEnd() {
    g_sce_mpeg_native_active.store(false, std::memory_order_release);
    ClearNativeVideoFrame();
}

}  // namespace ps2host
