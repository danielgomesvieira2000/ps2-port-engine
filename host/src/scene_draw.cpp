// A game's own images for its native draws (scene_draw.h): the table between
// the port, which makes them on the EE's thread, and the bridge, which uploads
// them on the GS's as they are first drawn.

#include "ps2host/scene_draw.h"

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

/* The images nothing but this table holds, the least recently used first,
   until the table is back under its share. */
void Trim() {
    while (g_bytes > kIdleBytes) {
        auto oldest = g_images.end();
        for (auto it = g_images.begin(); it != g_images.end(); ++it)
            if (it->second.image.use_count() == 1 && (oldest == g_images.end() || it->second.used < oldest->second.used))
                oldest = it;
        if (oldest == g_images.end()) return;
        g_bytes -= oldest->second.image->rgba.size() * 4;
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
    g_bytes += image->rgba.size() * 4;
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

bool ImagesWantNames() {
    static const bool check = std::getenv("PS2HOST_SCENE_CHECK") != nullptr;
    return check || texture_pack::Count() != 0 || texture_pack::Active();
}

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
}

}  // namespace ps2host::scene
