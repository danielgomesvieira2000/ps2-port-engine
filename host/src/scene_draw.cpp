// A game's own images for its native draws (scene_draw.h): the table between
// the port, which makes them on the EE's thread, and the bridge, which uploads
// them on the GS's as they are first drawn.

#include "ps2host/scene_draw.h"

#include <cstdio>
#include <set>
#include <string>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <unordered_map>

#include "ps2host/run.h"
#include "ps2host/texture_pack.h"

namespace ps2host::scene {
namespace {

std::mutex g_lock;
struct Held {
    std::shared_ptr<const Image> image;
    std::uint64_t used = 0;
};
std::unordered_map<std::uint64_t, Held> g_images;
std::uint64_t g_uses = 0, g_bytes = 0;
std::deque<std::shared_ptr<const Image>> g_moving;      // (a moving picture's last: kMoving)
constexpr std::uint64_t kIdleBytes = std::uint64_t(128) << 20;
std::uint64_t BytesOf(const Image& image) { return (image.rgba.size() + (image.surface ? image.surface->rgba.size() : 0)) * 4; }

/* The images nothing but this table holds, the least recently used first,
   until the table is back under its share. */
void Trim() {
    while (g_bytes > kIdleBytes) {
        auto oldest = g_images.end();
        for (auto it = g_images.begin(); it != g_images.end(); ++it)
            if (it->second.image.use_count() == 1 && (oldest == g_images.end() || it->second.used < oldest->second.used))
                oldest = it;
        if (oldest == g_images.end()) return;
        g_bytes -= BytesOf(*oldest->second.image);
        g_images.erase(oldest);
    }
}

}  // namespace

void PutImage(std::shared_ptr<const Image> image) {
    if (!image || !image->key) return;
    if (image->moving) {
        bool full;
        {
            std::lock_guard<std::mutex> hold(g_lock);
            g_moving.push_back(std::move(image));
            full = g_moving.size() > kMovingMost;
        }
        if (!full) return;
        // (all that was sent is drawn after this, and what was not drawn by then never will be)
        SyncGs();
        std::lock_guard<std::mutex> hold(g_lock);
        while (g_moving.size() > kMoving) g_moving.pop_front();
        return;
    }
    std::lock_guard<std::mutex> hold(g_lock);
    Held& h = g_images[image->key];
    h.used = ++g_uses;
    if (h.image) return;                    // (the same key: the same pixels)
    g_bytes += BytesOf(*image);
    h.image = std::move(image);
    Trim();
}

void MovingDrawn(std::uint64_t key) {
    std::lock_guard<std::mutex> hold(g_lock);
    std::size_t at = 0;
    while (at < g_moving.size() && g_moving[at]->key != key) ++at;
    if (at == g_moving.size()) return;
    for (; at && g_moving.size() > kMoving; --at) g_moving.pop_front();
}

std::shared_ptr<const Image> FindImage(std::uint64_t key) {
    std::lock_guard<std::mutex> hold(g_lock);
    auto found = g_images.find(key);
    if (found == g_images.end()) {
        for (const auto& image : g_moving)
            if (image->key == key) return image;
        return nullptr;
    }
    found->second.used = ++g_uses;
    return found->second.image;
}

JudgedOnCpu g_judged_on_cpu = nullptr;

bool ImagesReplaced() { return texture_pack::Active(); }

static const char* DumpFolder() {
    static const char* const folder = std::getenv("PS2HOST_TEXTURE_DUMP");
    return folder;
}

bool ImagesWantNames() {
    static const bool check = std::getenv("PS2HOST_SCENE_CHECK") != nullptr;
    return check || DumpFolder() || texture_pack::Count() != 0 || texture_pack::Active();
}

namespace {

/* PS2HOST_TEXTURE_DUMP=<folder> (gpu_bridge.cpp has it for what the GS draws): each image of the game's own once, as a pack's
   replacement for it would be named, <name>.png - its alpha as the GS's (0x80 is solid), as packs have it. */
void Dump(const std::string& name, const texture_pack::GameImage& game) {
    static std::mutex lock;
    static std::set<std::string> done;
    std::lock_guard<std::mutex> hold(lock);
    if (!done.insert(name).second) return;
    const u32 w = 1u << game.log2_width, h = 1u << game.log2_height;
    std::vector<std::uint8_t> rows;
    for (u32 y = 0; y < h; ++y) {
        rows.push_back(0);
        for (u32 x = 0; x < w; ++x) {
            const std::size_t i = std::size_t(y) * w + x;
            u32 c = 0;
            if (game.psm == 0) std::memcpy(&c, game.texels + 4 * i, 4);
            else if (game.psm == 1) std::memcpy(&c, game.texels + 4 * i, 3), c |= 0x80000000u;
            else if (game.psm == 0x13) c = game.colours[game.texels[i]];
            else if (game.psm == 0x14) c = game.colours[game.texels[i / 2] >> (4 * (i & 1)) & 15];
            else {
                const u32 t = game.texels[2 * i] | u32(game.texels[2 * i + 1]) << 8;
                c = (t & 31) << 3 | (t >> 5 & 31) << 11 | (t >> 10 & 31) << 19 | (t >> 15 ? 0x80000000u : 0);
            }
            for (int k = 0; k < 32; k += 8) rows.push_back(std::uint8_t(c >> k));
        }
    }
    std::vector<std::uint8_t> out = {0x89, 'P', 'N', 'G', 13, 10, 26, 10};
    const auto put = [](std::vector<std::uint8_t>* to, u32 v) { for (int k = 24; k >= 0; k -= 8) to->push_back(std::uint8_t(v >> k)); };
    const auto chunk = [&](const char* tag, const std::vector<std::uint8_t>& data) {
        put(&out, u32(data.size()));
        const std::size_t from = out.size();
        out.insert(out.end(), tag, tag + 4);
        out.insert(out.end(), data.begin(), data.end());
        u32 crc = ~0u;
        for (std::size_t i = from; i < out.size(); ++i) {
            crc ^= out[i];
            for (int k = 0; k < 8; ++k) crc = crc & 1 ? crc >> 1 ^ 0xEDB88320u : crc >> 1;
        }
        put(&out, ~crc);
    };
    std::vector<std::uint8_t> head;
    put(&head, w), put(&head, h);
    head.insert(head.end(), {8, 6, 0, 0, 0});
    // (deflate's plain blocks: nothing is packed)
    std::vector<std::uint8_t> data = {0x78, 0x01};
    u32 a = 1, b = 0;
    for (const std::uint8_t byte : rows) a = (a + byte) % 65521, b = (b + a) % 65521;
    for (std::size_t at = 0; at < rows.size();) {
        const u32 n = u32(std::min<std::size_t>(65535, rows.size() - at));
        data.insert(data.end(), {std::uint8_t(at + n == rows.size()), std::uint8_t(n), std::uint8_t(n >> 8), std::uint8_t(~n), std::uint8_t(~n >> 8)});
        data.insert(data.end(), rows.begin() + std::ptrdiff_t(at), rows.begin() + std::ptrdiff_t(at + n));
        at += n;
    }
    put(&data, b << 16 | a);
    chunk("IHDR", head), chunk("IDAT", data), chunk("IEND", {});
    if (std::FILE* file = std::fopen((std::string(DumpFolder()) + "/" + name + ".png").c_str(), "wb")) {
        std::fwrite(out.data(), 1, out.size(), file);
        std::fclose(file);
    }
}

}  // namespace

void NameImage(Image* image, const texture_pack::GameImage& game, const std::uint8_t* palette, std::size_t palette_bytes) {
    if (!ImagesWantNames()) return;
    std::uint64_t h = image->key;
    const auto mix = [&h](const std::uint8_t* at, std::size_t bytes) {
        for (std::size_t i = 0; at && i < bytes; i += 8) {
            std::uint64_t word = 0;
            std::memcpy(&word, at + i, std::min<std::size_t>(8, bytes - i));
            h = (h ^ word) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 32;
        }
    };
    mix(game.texels, game.bytes);
    mix(palette, palette_bytes);
    image->key = h ? h : 1;
    image->pack = texture_pack::NameOf(game);
    if (DumpFolder() && image->pack.bits) Dump(image->pack.Text(), game);
}

}  // namespace ps2host::scene
