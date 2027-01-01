/*
 * Every game port's entry point. The game supplies its translated functions (the
 * table engine/tools/port.py generates) and its overrides; the rest is shared.
 *
 * On Android the port is a library SDL's activity loads (engine/android's
 * PortActivity): its main is SDL_main, run on the activity's own thread,
 * given the app's folder (--android-home) - where the PC port's files beside
 * its executable go - and the player's disc image asked of the activity
 * (its file picker), which keeps the choice.
 */

#include <cctype>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <sys/stat.h>
#include <string>
#include <vector>

#include "ps2host/platform.h"
#ifdef _WIN32
#include <io.h>
#include <commdlg.h>
#else
#include <unistd.h>
#endif
#ifdef __ANDROID__
#include <chrono>
#include <initializer_list>
#include <thread>
#include <jni.h>
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>      // main is SDL_main, which the activity calls
#include "ps2gpu/display.h"
#elif defined(__linux__)
#include <SDL3/SDL.h>           // (a player's messages: SDL's message box)
#endif

#include "ps2host/crash_report.h"
#include "ps2host/disc.h"
#include "ps2host/first_start.h"
#include "ps2host/host.h"
#include "ps2host/phone_log.h"
#include "ps2host/run.h"
#include "ps2host/settings.h"
#include "ps2host/updater.h"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

extern const ps2host::FunctionEntry kGuestFunctions[];
extern const std::size_t kGuestFunctionCount;
extern const ps2host::OverlayEntry kGuestOverlays[];
extern const std::size_t kGuestOverlayCount;
#ifdef PS2HOST_PGO_GENERATE
extern "C" int __llvm_profile_write_file(void);   // PS2HOST_PGO=generate (LLVM's profile runtime)
extern "C" void __llvm_profile_set_filename(const char*);
#endif

/* The game's host implementations of guest functions (its port's overrides.cpp). */
void RegisterGameOverrides();

namespace {

/* The port is built for AVX2 (engine/host/CMakeLists.txt; the VU's lanes and
   the rest take its three-operand forms): a processor without it is told so
   rather than stopped by an illegal instruction somewhere. */
bool HasAvx2() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && defined(__AVX2__)
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] >> 27) & 1, avx = (info[2] >> 28) & 1;
    if (!osxsave || !avx) return false;
    if ((_xgetbv(0) & 6) != 6) return false;        // the OS saves the YMM registers
    __cpuidex(info, 7, 0);
    return (info[1] >> 5) & 1;
#else
    return true;
#endif
}

std::string g_log;     // the log a run started without arguments writes
std::filesystem::path g_here;      // ...beside the game, with the player's files

#ifdef PS2HOST_GAME_EXECUTABLE
/* Whether `path` is an image of the game's disc: the executable it boots is
   the one the port was translated from (game.json's) - or of its second
   disc, another game's the port plays parts of (game.json's "second_disc"). */
std::string BootExecutable(ps2host::Disc& disc) {
    std::string boot = disc.BootPath();
    const std::size_t semicolon = boot.find(';');
    if (semicolon != std::string::npos) boot.resize(semicolon);
    while (!boot.empty() && (boot[0] == '\\' || boot[0] == '/')) boot.erase(0, 1);
    return boot;
}
bool IsGameDisc(const std::string& path, const char* executable = PS2HOST_GAME_EXECUTABLE) {
    ps2host::Disc disc;
    return disc.Open(path) && _stricmp(BootExecutable(disc).c_str(), executable) == 0;
}

#ifdef __ANDROID__
/* One of the activity's methods taking texts (PortActivity's), its answer ("" for none). */
std::string AskActivity(const char* name, std::initializer_list<std::string> texts, bool answers = true) {
    JNIEnv* env = static_cast<JNIEnv*>(SDL_GetAndroidJNIEnv());
    jobject activity = static_cast<jobject>(SDL_GetAndroidActivity());
    if (!env || !activity) return {};
    jclass type = env->GetObjectClass(activity);
    std::string signature = "(", said;
    for (std::size_t i = 0; i < texts.size(); ++i) signature += "Ljava/lang/String;";
    signature += answers ? ")Ljava/lang/String;" : ")V";
    if (jmethodID method = env->GetMethodID(type, name, signature.c_str())) {
        std::vector<jvalue> values;
        for (const std::string& text : texts) {
            jvalue v;
            v.l = env->NewStringUTF(text.c_str());
            values.push_back(v);
        }
        if (answers) {
            auto answer = static_cast<jstring>(env->CallObjectMethodA(activity, method, values.data()));
            if (!env->ExceptionCheck() && answer) {
                const char* text = env->GetStringUTFChars(answer, nullptr);
                said = text ? text : "";
                env->ReleaseStringUTFChars(answer, text);
                env->DeleteLocalRef(answer);
            }
        } else {
            env->CallVoidMethodA(activity, method, values.data());
        }
        for (jvalue& v : values) env->DeleteLocalRef(v.l);
    }
    if (env->ExceptionCheck()) env->ExceptionClear();
    env->DeleteLocalRef(type);
    env->DeleteLocalRef(activity);
    return said;
}
#elif defined(_WIN32)
/* The player's disc image, from a file dialog; "" if they cancel. */
std::string PickDisc(const std::string& name) {
    char file[MAX_PATH] = {};
    const std::string title = "Choose your " + name + " disc image";
    OPENFILENAMEA dialog = {};
    dialog.lStructSize = sizeof dialog;
    dialog.lpstrFilter = "Disc images (*.iso; *.cue; *.bin)\0*.iso;*.cue;*.bin\0All files (*.*)\0*.*\0";
    dialog.lpstrFile = file;
    dialog.nMaxFile = MAX_PATH;
    dialog.lpstrTitle = title.c_str();
    dialog.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_HIDEREADONLY | OFN_NOCHANGEDIR;
    return GetOpenFileNameA(&dialog) ? std::string(file) : std::string();
}
#elif defined(__linux__)
/* The player's disc image, from the desktop's file dialog (zenity, GNOME's
   and most desktops'; kdialog, KDE's); "" if they cancel or there is none. */
std::string PickDisc(const std::string& name) {
    const std::string title = "Choose your " + name + " disc image";
    const std::string commands[] = {
        "zenity --file-selection --title=\"" + title + "\" --file-filter=\"Disc images | *.iso *.ISO *.cue *.CUE *.bin *.BIN\" 2>/dev/null",
        "kdialog --getopenfilename \"$HOME\" \"*.iso *.cue *.bin|Disc images\" --title \"" + title + "\" 2>/dev/null",
    };
    for (const std::string& command : commands) {
        const std::string tool = command.substr(0, command.find(' '));
        if (std::system(("command -v " + tool + " >/dev/null 2>&1").c_str()) != 0) continue;
        std::FILE* pipe = popen(command.c_str(), "r");
        if (!pipe) continue;
        std::string path;
        char chunk[512];
        while (std::fgets(chunk, sizeof chunk, pipe)) path += chunk;
        pclose(pipe);
        while (!path.empty() && (path.back() == '\n' || path.back() == '\r')) path.pop_back();
        return path;
    }
    const std::string text = "Put an image of your " + name + " disc (.iso, or .cue with its .bin) in the "
                             "folder beside this program, or start it with --disc <image>.";
    SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_INFORMATION, PS2HOST_GAME_NAME, text.c_str(), nullptr);
    return {};
}

/* Where a player's files go: beside the program, as on Windows (a folder
   unpacked from the release), else - where it may not write (installed for
   every user) - $XDG_DATA_HOME/<target>, ~/.local/share/<target>. */
std::filesystem::path PlayerFolder(const std::filesystem::path& program) {
    std::error_code error;
    if (access(program.c_str(), W_OK) == 0) return program;
    const char* data = std::getenv("XDG_DATA_HOME");
    const char* home = std::getenv("HOME");
    std::filesystem::path folder = data && *data ? std::filesystem::path(data)
                                   : std::filesystem::path(home ? home : ".") / ".local" / "share";
    folder /= PS2HOST_GAME_TARGET;
    std::filesystem::create_directories(folder, error);
    return folder;
}
#endif
#endif

/* What the run says, to `log` (no terminal to read): opened once, shared, and
   given to both streams - their lines in the order they were written. */
void LogTo(const std::string& log) {
    // The run before's log kept as <name>.prev.log: a game that froze or
    // crashed is started again at once, and its log was the one report of it.
    {
        std::error_code error;
        std::filesystem::path prev(log);
        prev.replace_extension(".prev.log");
        if (std::filesystem::exists(log, error)) std::filesystem::rename(log, prev, error);
    }
#ifdef _WIN32
    std::FILE* stream = nullptr;
    freopen_s(&stream, "NUL", "w", stdout);    // streams with descriptors, in a windowed program
    freopen_s(&stream, "NUL", "w", stderr);
    const int file = _open(log.c_str(), _O_WRONLY | _O_CREAT | _O_TRUNC | _O_TEXT, _S_IREAD | _S_IWRITE);
    if (file >= 0) {
        _dup2(file, _fileno(stdout));
        _dup2(file, _fileno(stderr));
        _close(file);
    }
#else
    const int file = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (file >= 0) {
        dup2(file, fileno(stdout));
        dup2(file, fileno(stderr));
        close(file);
    }
#endif
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // a run ended by force loses nothing
    std::setvbuf(stderr, nullptr, _IONBF, 0);
}

#if defined(__ANDROID__) && defined(PS2HOST_GAME_EXECUTABLE)
struct AndroidDisc {
    const char *key, *setting, *name, *executable;      // the activity's setting, the port's, how a player knows it
    std::string path;
};

/* How fast an image is read, for the log: a piece in order, then small ones here and there. */
void SayReadingSpeed(const AndroidDisc& of) {
    using Clock = std::chrono::steady_clock;
    ps2host::Disc disc;
    if (!disc.Open(of.path)) return;
    const std::uint32_t all = disc.Sectors(), piece = 512, pieces = 16;
    if (all < 200000) return;
    std::vector<unsigned char> to(std::size_t(piece) * ps2host::kSectorSize);
    const std::uint32_t from = 100000 + std::uint32_t(Clock::now().time_since_epoch().count() / 1000) % (all - 150000);
    const auto t0 = Clock::now();
    for (std::uint32_t i = 0; i < pieces; ++i) disc.Read(from + i * piece, piece, to.data());
    const auto t1 = Clock::now();
    std::uint32_t at = from;
    for (int i = 0; i < 64; ++i) disc.Read(at = std::uint32_t((std::uint64_t(at) * 1664525u + 1013904223u) % all), 1, to.data());
    const auto t2 = Clock::now();
    std::fprintf(stderr, "[disc] %s: %.0f MB/s in order, %.2f ms a small read\n", of.name,
                 double(piece) * pieces * ps2host::kSectorSize / 1e6 / std::chrono::duration<double>(t1 - t0).count(),
                 std::chrono::duration<double, std::milli>(t2 - t1).count() / 64);
}

/* The discs' images, `discs` one or two: those kept from before, those lying in the app's folder, else asked for
   until every one is there - whichever is given first taken for what it is. False: the player gave up. */
bool AndroidDiscs(const std::filesystem::path& here, std::vector<AndroidDisc>& discs) {
    for (AndroidDisc& d : discs) {
        d.path = AskActivity("keptDisc", {d.key});
        if (IsGameDisc(d.path, d.executable)) continue;
        d.path.clear();
        std::error_code missing;
        for (std::filesystem::directory_iterator at(here, missing), end; !missing && at != end && d.path.empty(); at.increment(missing)) {
            std::string ext = at->path().extension().string();
            for (char& ch : ext) ch = char(tolower(static_cast<unsigned char>(ch)));
            if ((ext == ".iso" || ext == ".bin") && IsGameDisc(at->path().string(), d.executable)) d.path = at->path().string();
        }
    }
    std::string wrong;
    for (;;) {
        const AndroidDisc* wanted = nullptr;
        std::string text = wrong;
        for (const AndroidDisc& d : discs)
            if (d.path.empty() && !wanted) wanted = &d;
        if (!wanted) return true;
        if (discs.size() > 1) {
            text += "This game needs images of both of your own discs:\n\n";
            for (const AndroidDisc& d : discs) text += std::string(d.path.empty() ? "\xE2\x97\x8B  " : "\xE2\x9C\x93  ") + d.name + (d.path.empty() ? "\n" : " - found\n");
            text += "\nNow choose the image (.iso) of " + std::string(wanted->name) + ". ";
        } else {
            text += "Choose your own " + std::string(wanted->name) + " disc image (.iso). ";
        }
        text += "It stays where it is on your device; the game reads it from there.";
        const std::string given = AskActivity("askDisc", {std::string(PS2HOST_GAME_TITLE), text});
        if (given.empty()) return false;
        ps2host::Disc image;
        const std::string boot = image.Open(given) ? BootExecutable(image) : std::string();
        wrong = boot.empty() ? "\"%FILE%\" is not the image of a PlayStation 2 disc.\n\n"
                             : "\"%FILE%\" is the image of another disc (" + boot + ").\n\n";
        for (AndroidDisc& d : discs) {
            if (_stricmp(boot.c_str(), d.executable) != 0) continue;
            wrong = d.path.empty() ? "" : "\"%FILE%\" is " + std::string(d.name) + " again.\n\n";
            if (d.path.empty()) d.path = given, AskActivity("keepDisc", {d.key}, false);
        }
        if (!wrong.empty()) std::fprintf(stderr, "[port] a file chosen is not a disc wanted (%s)\n", boot.empty() ? "no disc" : boot.c_str());
    }
}

/* Android's: as PlayArguments below, in the app's folder `home` (the
   activity's --android-home), the disc images the activity's. */
std::vector<std::string> AndroidPlayArguments(const char* self, const std::string& home) {
    const std::filesystem::path here(home);
    std::error_code error;
    std::filesystem::create_directories(here, error);
    std::filesystem::current_path(here, error);
    ps2host::LoadSettings((here / "pc_settings.ini").string());
    g_log = std::string(PS2HOST_GAME_TARGET) + ".log";
    LogTo((here / g_log).string());
#ifdef PS2HOST_START_DISC
    std::vector<AndroidDisc> discs = {{"disc_uri", "disc", PS2HOST_START_DISC, PS2HOST_GAME_EXECUTABLE, {}}};
#else
    std::vector<AndroidDisc> discs = {{"disc_uri", "disc", PS2HOST_GAME_NAME, PS2HOST_GAME_EXECUTABLE, {}}};
#endif
#if defined(PS2HOST_START_SECOND)
    discs.insert(discs.begin(), {"disc2_uri", "disc2", PS2HOST_START_SECOND, PS2HOST_SECOND_EXECUTABLE, {}});
#elif defined(PS2HOST_SECOND_EXECUTABLE)
    discs.insert(discs.begin(), {"disc2_uri", "disc2", PS2HOST_SECOND_NAME, PS2HOST_SECOND_EXECUTABLE, {}});
#endif
    if (!AndroidDiscs(here, discs)) return {};
    std::string disc;
    for (const AndroidDisc& d : discs) {
        std::fprintf(stderr, "[port] %s: %s\n", d.setting, d.path.c_str());
        SayReadingSpeed(d);
        if (d.path != ps2host::Setting(d.setting)) ps2host::SetSetting(d.setting, d.path);
        disc = d.path;                              // (the game's own is the last)
    }
    ps2host::SelfCheck(here.string(), PS2HOST_GAME_VERSION);       // (before the game's threads: it is a copy of this process)
    ps2host::PhoneLogStart();
    std::vector<std::string> args = {self, "--disc", disc, "--memcard", (here / "memcard").string(),
                                     "--window", "--gpu", "--audio", "--timeout", "315360000"};  // ten years
    // A test's options (a scripted run's, port/runs/<run>.args), pushed with
    // adb to args.txt beside the settings: added after these, so they win
    // (the last --memcard is the one taken).
    if (std::FILE* file = std::fopen((here / "args.txt").string().c_str(), "r")) {
        char word[1024];
        while (std::fscanf(file, "%1023s", word) == 1) {
            // (a test switch: PS2HOST_<name>=<value>, as in a PC's environment)
            if (char* is = std::strchr(word, '='); is && !std::strncmp(word, "PS2HOST_", 8)) {
                *is = '\0';
                setenv(word, is + 1, 1);
            } else {
                args.push_back(word);
            }
        }
        std::fclose(file);
        std::fprintf(stderr, "[port] args.txt: %zu options added\n", args.size() - 10);
    }
    return args;
}
#endif

#if defined(PS2HOST_GAME_EXECUTABLE) && (defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__)))
/* A disc image the settings name under `key`; none yet, or gone: one lying in
   `folders`, taken without asking; else asked for until it is the right one,
   or "" when the player gives up. */
std::string ChooseDisc(const char* key, const std::string& name, const char* executable,
                       const std::vector<std::filesystem::path>& folders) {
    std::string disc = ps2host::Setting(key);
    std::error_code missing;
    bool found = IsGameDisc(disc, executable);
    for (const std::filesystem::path& folder : folders) {
        if (found) break;
        for (std::filesystem::directory_iterator at(folder, missing), end; !missing && at != end; at.increment(missing)) {
            const std::filesystem::directory_entry& entry = *at;
            std::string ext;
            try {
                (void)entry.path().string();
                ext = entry.path().extension().string();
            } catch (const std::system_error&) { continue; }        // (a name that is no text, half a letter)
            for (char& ch : ext) ch = char(tolower(static_cast<unsigned char>(ch)));
            if ((ext == ".iso" || ext == ".bin" || ext == ".cue") && IsGameDisc(entry.path().string(), executable)) {
                disc = entry.path().string();
                found = true;
                break;
            }
        }
    }
    while (!found) {
#ifdef _WIN32
        const bool there = !disc.empty() && GetFileAttributesA(disc.c_str()) != INVALID_FILE_ATTRIBUTES;
#else
        const bool there = !disc.empty() && std::filesystem::exists(disc, missing);
#endif
        if (there) {
            const std::string text = "This is not an image of the " + name + " disc (" + executable + "):\n\n" + disc;
#ifdef _WIN32
            MessageBoxA(nullptr, text.c_str(), PS2HOST_GAME_NAME, MB_OK | MB_ICONWARNING);
#else
            SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_WARNING, PS2HOST_GAME_NAME, text.c_str(), nullptr);
#endif
        }
        disc = PickDisc(name);
        if (disc.empty()) return {};
        found = IsGameDisc(disc, executable);
    }
    if (disc != ps2host::Setting(key)) ps2host::SetSetting(key, disc);
    return disc;
}
#endif

#ifdef PS2HOST_FIRST_START
/* An image of the disc booting `executable` lying in `folder`, "" for none. */
std::string DiscIn(const std::filesystem::path& folder, const char* executable) {
    std::error_code missing;
    for (std::filesystem::directory_iterator at(folder, missing), end; !missing && at != end; at.increment(missing)) {
        std::wstring ext = at->path().extension().wstring();
        for (wchar_t& ch : ext) ch = wchar_t(towlower(ch));
        if (ext != L".iso" && ext != L".bin" && ext != L".cue") continue;
        try {
            const std::string path = at->path().string();
            if (IsGameDisc(path, executable)) return path;
        } catch (const std::system_error&) {}       // (a name the code page has not: a Windows before the manifest's)
    }
    return {};
}

/* The two discs by the first start's window (ps2host/first_start.h): both
   rows until it has been gone through once, then only one whose image is
   gone. `disc`: the game's image. False: the player left. */
bool FirstStartDiscs(const std::filesystem::path& here, std::string* disc) {
    // The setting: "done" once the pipelines were all made behind the window;
    // "discs" when that failed or took too long - the discs known, the rest
    // PREPARING GRAPHICS' from then on: no window again either way.
    constexpr const char* kDone = "first_start";
    struct Known { const char *name, *key, *executable; };
    static const Known kDiscs[2] = {{PS2HOST_FIRST_START_SECOND, "disc2", PS2HOST_SECOND_EXECUTABLE},
                                    {PS2HOST_FIRST_START_DISC, "disc", PS2HOST_GAME_EXECUTABLE}};
    const bool done = !ps2host::Setting(kDone).empty();
    std::string paths[2];
    for (int i = 0; i < 2; ++i) {
        const std::string kept = ps2host::Setting(kDiscs[i].key);
        if (IsGameDisc(kept, kDiscs[i].executable)) paths[i] = kept;
        else if (!kept.empty() && MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, kept.data(), int(kept.size()), nullptr, 0) == 0) {
            // Kept before the program's strings were UTF-8: in the system's code page.
            DWORD page = 1252;
            GetLocaleInfoEx(LOCALE_NAME_SYSTEM_DEFAULT, LOCALE_IDEFAULTANSICODEPAGE | LOCALE_RETURN_NUMBER,
                            reinterpret_cast<wchar_t*>(&page), sizeof page / sizeof(wchar_t));
            std::wstring wide(kept.size(), L'\0');
            wide.resize(std::size_t(MultiByteToWideChar(page, 0, kept.data(), int(kept.size()), wide.data(), int(wide.size()))));
            const std::string path = std::filesystem::path(wide).u8string();
            if (IsGameDisc(path, kDiscs[i].executable)) paths[i] = path;
        }
    }
    const auto beside = [](int i, const std::string& path) {
        return DiscIn(std::filesystem::path(path).parent_path(), kDiscs[i].executable);
    };
    for (int i = 0; i < 2; ++i)
        if (paths[i].empty()) paths[i] = DiscIn(here, kDiscs[i].executable);
    for (int i = 0; i < 2; ++i)
        if (paths[i].empty() && !paths[1 - i].empty()) paths[i] = beside(i, paths[1 - i]);
    const auto keep = [](int i, const std::string& path) {
        if (path != ps2host::Setting(kDiscs[i].key)) ps2host::SetSetting(kDiscs[i].key, path);
    };
    if (!done || paths[0].empty() || paths[1].empty()) {
        ps2host::StartWindow window;
        window.title = PS2HOST_FIRST_START;
        window.build = !done;
        for (int i = 0; i < 2; ++i) window.discs.push_back({kDiscs[i].name, paths[i], !done || paths[i].empty()});
        window.which = [](const std::string& path) {
            ps2host::Disc image;
            if (!image.Open(path)) return ps2host::kNoDisc;
            const std::string boot = BootExecutable(image);
            for (int i = 0; i < 2; ++i)
                if (_stricmp(boot.c_str(), kDiscs[i].executable) == 0) return i;
            return boot.empty() ? ps2host::kNoDisc : ps2host::kOtherDisc;
        };
        window.beside = beside;
        window.keep = keep;
        switch (ps2host::FirstStart(window)) {
            case ps2host::FirstStartEnd::kQuit: return false;
            case ps2host::FirstStartEnd::kChosen:
                for (int i = 0; i < 2; ++i) paths[i] = window.discs[std::size_t(i)].path;
                if (window.build)
                    ps2host::SetStartScreen([](bool made) {
                        ps2host::SetSetting(kDone, made ? "done" : "discs");
                        ps2host::CloseFirstStart();
                    });
                break;
            case ps2host::FirstStartEnd::kNone:         // (no window to be had: the dialogs alone)
                *disc = ChooseDisc("disc", PS2HOST_GAME_NAME, PS2HOST_GAME_EXECUTABLE, {here});
                return !disc->empty() && !ChooseDisc("disc2", PS2HOST_SECOND_NAME, PS2HOST_SECOND_EXECUTABLE,
                                                     {here, std::filesystem::path(*disc).parent_path()}).empty();
        }
    }
    for (int i = 0; i < 2; ++i) keep(i, paths[i]);
    *disc = paths[1];
    return true;
}
#endif

/* Started without arguments - from Explorer, a shortcut - the port plays its
   game from the player's own disc image: the one chosen before (kept in the
   PC settings, beside the executable), or asked for and checked to be the
   game's disc; the memory card a directory beside it too. In a window, with
   sound, on the GPU, with no time limit (the default is for test runs).
   An empty list: the player gave none. */
std::vector<std::string> PlayArguments(const char* self) {
#if defined(PS2HOST_GAME_EXECUTABLE) && (defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__)))
#ifdef _WIN32
    wchar_t exe[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    const std::filesystem::path here = std::filesystem::path(exe).parent_path();
    const std::filesystem::path& program = here;
#else
    std::error_code error;
    const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", error);
    const std::filesystem::path program = error ? std::filesystem::current_path() : exe.parent_path();
    const std::filesystem::path here = PlayerFolder(program);
#endif
    ps2host::LoadSettings((here / "pc_settings.ini").string());     // where --memcard puts them
#ifdef PS2HOST_FIRST_START
    std::string disc;
    if (!FirstStartDiscs(here, &disc)) return {};
#else
    // (an image beside the program is found also where the player's files are elsewhere)
    const std::string disc = ChooseDisc("disc", PS2HOST_GAME_NAME, PS2HOST_GAME_EXECUTABLE, {here, program});
    if (disc.empty()) return {};
#endif
#if defined(PS2HOST_SECOND_EXECUTABLE) && !defined(PS2HOST_FIRST_START)
    // The port plays parts of another game: its disc is needed as well.
    if (ChooseDisc("disc2", PS2HOST_SECOND_NAME, PS2HOST_SECOND_EXECUTABLE,
                   {here, program, std::filesystem::path(disc).parent_path()}).empty()) return {};
#endif
    // No terminal to read: what the run says goes to a log beside it. Opened
    // once, shared (fopen's would lock the file to one stream), and given to
    // both: their lines in the order they were written.
    g_log = std::filesystem::path(exe).stem().string() + ".log";     // (on Linux: the program's name, .log)
    g_here = here;
    LogTo((here / g_log).string());
    std::fprintf(stderr, "[port] disc %s\n", disc.c_str());
    return {self, "--disc", disc, "--memcard", (here / "memcard").string(), "--window", "--gpu",
            "--audio", "--timeout", "315360000"};     // ten years
#else
    return {self};
#endif
}

}  // namespace

/* A port built as a windowed program has no console of its own. Started from
   a terminal its output goes to that one; redirected (a file, a pipe: the
   tools' runs), where it was sent. */
void AttachTerminal() {
#ifdef _WIN32
    const HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
    if (out != nullptr && out != INVALID_HANDLE_VALUE) return;
    if (!AttachConsole(ATTACH_PARENT_PROCESS)) return;
    std::FILE* stream = nullptr;
    freopen_s(&stream, "CONOUT$", "w", stdout);
    freopen_s(&stream, "CONOUT$", "w", stderr);
#endif
}

/* A message for the player (a run without a terminal). */
void Tell(const std::string& text, bool error) {
#ifdef _WIN32
    MessageBoxA(nullptr, text.c_str(), ps2host::GameTitle().empty() ? "PS2 port" : ps2host::GameTitle().c_str(),
                MB_OK | (error ? MB_ICONERROR : MB_ICONWARNING));
#elif defined(__ANDROID__)
    SDL_ShowSimpleMessageBox(error ? SDL_MESSAGEBOX_ERROR : SDL_MESSAGEBOX_WARNING,
                             ps2host::GameTitle().empty() ? "PS2 port" : ps2host::GameTitle().c_str(), text.c_str(),
                             nullptr);
#else
    std::fprintf(stderr, "%s\n", text.c_str());
#endif
}

#ifdef __ANDROID__
/* The activity's on-screen controls (PortActivity.nativeTouchPad /
   nativeTouchShown): one more controller (ps2gpu::SetTouchPad). */
extern "C" JNIEXPORT void JNICALL Java_org_ps2port_PortActivity_nativeTouchPad(JNIEnv*, jclass, jint buttons,
                                                                               jint lx, jint ly, jint rx, jint ry) {
    ps2gpu::Display::PadState state;
    state.buttons = std::uint16_t(buttons);
    state.sticks[0] = std::uint8_t(rx), state.sticks[1] = std::uint8_t(ry);
    state.sticks[2] = std::uint8_t(lx), state.sticks[3] = std::uint8_t(ly);
    state.l2 = (buttons & (1 << 8)) ? 255 : 0;          // L2, R2: a trigger all the way
    state.r2 = (buttons & (1 << 9)) ? 255 : 0;
    ps2gpu::SetTouchPad(state);
}
extern "C" JNIEXPORT void JNICALL Java_org_ps2port_PortActivity_nativeTouchShown(JNIEnv*, jclass, jboolean shown) {
    ps2gpu::ShowTouchPad(shown != JNI_FALSE);
}
#endif

int main(int argc, char** argv) {
    AttachTerminal();
#ifdef PS2HOST_GAME_GITHUB
    const ps2host::ReportGame report{PS2HOST_GAME_TITLE, PS2HOST_GAME_VERSION, PS2HOST_GAME_TARGET, PS2HOST_GAME_GITHUB};
    // A crashed run's report (ps2host/crash_report.h: this program started again by the crash).
    if (ps2host::IsCrashReportHelper(argc, argv)) return ps2host::CrashReportHelper(argc, argv, report);
#endif
#ifndef _WIN32
    // A send to a peer that went away (a LAN player leaving) an error, not
    // the end of the process.
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::vector<std::string> play;
    std::vector<char*> play_argv;
#ifdef __ANDROID__
    if (argc == 3 && std::string(argv[1]) == "--android-home") {
#ifdef PS2HOST_GAME_EXECUTABLE
        play = AndroidPlayArguments(argv[0], argv[2]);
#endif
#ifdef PS2HOST_PGO_GENERATE
        // The counts beside the settings, a file a run (android.py pgo pulls them).
        static const std::string counts = std::string(argv[2]) + "/pgo-%p.profraw";
        __llvm_profile_set_filename(counts.c_str());
#endif
        if (play.empty()) {
            AskActivity("leave", {}, false);
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            return 0;
        }
        ps2host::SetPlayersRun();
        for (std::string& arg : play) play_argv.push_back(arg.data());
        play_argv.push_back(nullptr);
        argc = int(play.size());
        argv = play_argv.data();
    }
#endif
    if (argc == 1) {
        play = PlayArguments(argv[0]);
        if (play.empty()) return 0;
        ps2host::SetPlayersRun();
#if defined(_WIN32) && defined(PS2HOST_GAME_GITHUB)
        // A player's run: its crashes reported, and a newer release offered
        // (ps2host/crash_report.h, ps2host/updater.h) - installed, it starts
        // in this one's place.
        ps2host::ArmCrashReports(g_here, g_log, report);
        if (ps2host::CheckForUpdate(g_here, {PS2HOST_GAME_TITLE, PS2HOST_GAME_VERSION, PS2HOST_GAME_TARGET,
                                             PS2HOST_GAME_GITHUB, PS2HOST_GAME_RELEASE}))
            return 0;
#endif
        for (std::string& arg : play) play_argv.push_back(arg.data());
        play_argv.push_back(nullptr);
        argc = int(play.size());
        argv = play_argv.data();
    }
    if (!HasAvx2()) {
        std::fprintf(stderr, "This build needs a processor with AVX2 (Intel Haswell, AMD Excavator or later).\n");
        return 70;
    }
#ifdef PS2HOST_GAME_TITLE
    ps2host::SetGameTitle(PS2HOST_GAME_TITLE);      // the window's (game.json's "title")
#endif
#ifdef PS2HOST_GAME_VERSION
    std::fprintf(stderr, "[port] %s, version %s\n", PS2HOST_GAME_TITLE, PS2HOST_GAME_VERSION);
#endif
    ps2host::RegisterFunctions(kGuestFunctions, kGuestFunctionCount);
    ps2host::RegisterOverlays(kGuestOverlays, kGuestOverlayCount);
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--gpu") ps2host::SetDrawsWithGpu(true);
    RegisterGameOverrides();
    const int code = ps2host::Main(argc, argv);
    if (!play.empty() && code != 0 && code != ps2host::kPlayerTold) {         // closing the window ends a run with 0
        std::fflush(nullptr);
        const std::string text = "The game stopped because of an error. What happened is in " +
                                 g_log + ", beside the game.";
        if (!ps2host::ReportStop(code)) Tell(text, true);       // (a player's run: a crash report)
    }
    // What must be finished is (the report written, the settings and the
    // memory card saved as they changed, the WAV's header here); the rest -
    // the window, the GPU device, the threads - goes with the process.
    // Taken down one by one at exit, the Vulkan device's could hang
    // (vkDestroyDevice with the driver's threads and the renderer's images
    // still about), leaving a window that never closed.
    ps2host::RunAtEnd();
    ps2host::CloseAudio();
    ps2host::ReleaseController();
    std::fflush(nullptr);
#ifdef __ANDROID__
    AskActivity("leave", {}, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
#endif
#ifdef PS2HOST_PGO_GENERATE
    __llvm_profile_write_file();            // (the profile's own writer runs at exit, which this skips)
#endif
#ifdef _WIN32
    TerminateProcess(GetCurrentProcess(), UINT(code));
#else
    std::_Exit(code);
#endif
    return code;
}
