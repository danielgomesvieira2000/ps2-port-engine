/* ps2host/system.h, for Windows and for the systems SDL knows. */

#include "ps2host/system.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <system_error>

#include "ps2host/settings.h"

#ifdef _WIN32
#include "ps2host/platform.h"
#include <bcrypt.h>
#elif defined(PS2HOST_VULKAN)
#include <SDL3/SDL.h>
#endif

namespace ps2host {

namespace {

/* A key's place as the keyboard gives it (set 1); 0: one that is the same in every layout. */
int PlaceOf(int key) {
    static constexpr unsigned char kLetters[] = {0x1E, 0x30, 0x2E, 0x20, 0x12, 0x21, 0x22, 0x23, 0x17, 0x24, 0x25, 0x26, 0x32,
                                                 0x31, 0x18, 0x19, 0x10, 0x13, 0x1F, 0x14, 0x16, 0x2F, 0x11, 0x2D, 0x15, 0x2C};
    if (key >= 'A' && key <= 'Z') return kLetters[key - 'A'];
    if (key >= '1' && key <= '9') return key - '1' + 2;
    switch (key) {
    case '0': return 0x0B;
    case 0x20: return 0x39;
    case 0xBA: return 0x27;
    case 0xBB: return 0x0D;
    case 0xBC: return 0x33;
    case 0xBD: return 0x0C;
    case 0xBE: return 0x34;
    case 0xBF: return 0x35;
    case 0xC0: return 0x29;
    case 0xDB: return 0x1A;
    case 0xDC: return 0x2B;
    case 0xDD: return 0x1B;
    case 0xDE: return 0x28;
    default: return 0;
    }
}

}  // namespace

std::filesystem::path ProgramPath() {
#ifdef _WIN32
    std::wstring name(MAX_PATH, L'\0');
    for (;;) {
        const DWORD size = GetModuleFileNameW(nullptr, name.data(), DWORD(name.size()));
        if (size == 0) return {};
        if (size < name.size()) return name.resize(size), std::filesystem::path(name);
        name.resize(name.size() * 2);           // (a long path: cut off without an error)
    }
#else
    std::error_code unread;
    return std::filesystem::read_symlink("/proc/self/exe", unread);
#endif
}

std::filesystem::path PlayerFolder() {
#ifdef _WIN32
    return ProgramPath().parent_path();
#else
    const std::string& settings = SettingsPath();
    return settings.empty() ? std::filesystem::current_path() : std::filesystem::absolute(settings).parent_path();
#endif
}

bool SetClipboardText(const std::string& text) {
#ifdef _WIN32
    if (!OpenClipboard(nullptr)) return false;
    EmptyClipboard();
    HGLOBAL memory = GlobalAlloc(GMEM_MOVEABLE, text.size() + 1);
    bool done = false;
    if (void* at = memory ? GlobalLock(memory) : nullptr) {
        std::memcpy(at, text.c_str(), text.size() + 1);
        GlobalUnlock(memory);
        done = SetClipboardData(CF_TEXT, memory) != nullptr;
    }
    if (memory && !done) GlobalFree(memory);
    CloseClipboard();
    return done;
#elif defined(PS2HOST_VULKAN)
    return SDL_SetClipboardText(text.c_str());
#else
    (void)text;
    return false;
#endif
}

std::string ClipboardText(std::size_t most) {
    std::string text;
#ifdef _WIN32
    if (!OpenClipboard(nullptr)) return text;
    if (const HANDLE memory = GetClipboardData(CF_TEXT))
        if (const char* at = static_cast<const char*>(GlobalLock(memory))) {
            text.assign(at, strnlen(at, most));
            GlobalUnlock(memory);
        }
    CloseClipboard();
#elif defined(PS2HOST_VULKAN)
    if (char* at = SDL_GetClipboardText()) {
        text.assign(at, strnlen(at, most));
        SDL_free(at);
    }
#else
    (void)most;
#endif
    return text;
}

bool SystemRandom(void* to, std::size_t size) {
#ifdef _WIN32
    return BCryptGenRandom(nullptr, static_cast<PUCHAR>(to), ULONG(size), BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0;
#else
    std::FILE* const file = std::fopen("/dev/urandom", "rb");
    const bool good = file && std::fread(to, 1, size, file) == size;
    if (file) std::fclose(file);
    return good;
#endif
}

void SetEnvironment(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if (*value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

std::tm LocalTime(std::time_t at) {
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &at);
#else
    localtime_r(&at, &local);
#endif
    return local;
}

bool KeyText(int key, bool shift, bool alt_gr, std::string* text) {
    text->clear();
    const int place = PlaceOf(key);
    if (!place) return false;
#ifdef _WIN32
    BYTE keys[256] = {};
    if (shift) keys[VK_SHIFT] = 0x80;
    if (GetKeyState(VK_CAPITAL) & 1) keys[VK_CAPITAL] = 1;
    if (alt_gr) keys[VK_CONTROL] = keys[VK_MENU] = 0x80;
    wchar_t wide[8] = {};
    // (4: the system's own state of a dead key is left alone)
    const int count = ToUnicode(MapVirtualKeyW(UINT(place), MAPVK_VSC_TO_VK), UINT(place), keys, wide, 7, 4);
    if (count <= 0) return true;
    char out[32] = {};
    const int size = WideCharToMultiByte(CP_UTF8, 0, wide, count, out, sizeof out - 1, nullptr, nullptr);
    text->assign(out, std::size_t(size > 0 ? size : 0));
    return true;
#elif defined(PS2HOST_VULKAN)
    // SDL's scancodes are the USB ones: the letters in order, then the figures from 1.
    static constexpr struct { int key; SDL_Scancode code; } kMarks[] = {
        {0x20, SDL_SCANCODE_SPACE}, {0xBA, SDL_SCANCODE_SEMICOLON}, {0xBB, SDL_SCANCODE_EQUALS}, {0xBC, SDL_SCANCODE_COMMA},
        {0xBD, SDL_SCANCODE_MINUS}, {0xBE, SDL_SCANCODE_PERIOD}, {0xBF, SDL_SCANCODE_SLASH}, {0xC0, SDL_SCANCODE_GRAVE},
        {0xDB, SDL_SCANCODE_LEFTBRACKET}, {0xDC, SDL_SCANCODE_BACKSLASH}, {0xDD, SDL_SCANCODE_RIGHTBRACKET}, {0xDE, SDL_SCANCODE_APOSTROPHE}};
    SDL_Scancode code = SDL_SCANCODE_UNKNOWN;
    if (key >= 'A' && key <= 'Z') code = SDL_Scancode(SDL_SCANCODE_A + (key - 'A'));
    else if (key == '0') code = SDL_SCANCODE_0;
    else if (key >= '1' && key <= '9') code = SDL_Scancode(SDL_SCANCODE_1 + (key - '1'));
    for (const auto& mark : kMarks) if (mark.key == key) code = mark.code;
    const SDL_Keymod held = SDL_Keymod((shift ? SDL_KMOD_LSHIFT : 0) | (alt_gr ? SDL_KMOD_MODE : 0) | (SDL_GetModState() & SDL_KMOD_CAPS));
    const SDL_Keycode letter = SDL_GetKeyFromScancode(code, held, false);
    if (letter == SDLK_UNKNOWN || (letter & (SDLK_SCANCODE_MASK | SDLK_EXTENDED_MASK))) return true;
    char out[8] = {};
    *SDL_UCS4ToUTF8(letter, out) = 0;
    *text = out;
    return true;
#else
    (void)shift, (void)alt_gr;
    return false;
#endif
}

}  // namespace ps2host
