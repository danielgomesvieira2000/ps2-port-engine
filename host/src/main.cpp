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
#include <jni.h>
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>      // main is SDL_main, which the activity calls
#include "ps2gpu/display.h"
#elif defined(__linux__)
#include <SDL3/SDL.h>           // (a player's messages: SDL's message box)
#endif

#include "ps2host/crash_report.h"
#include "ps2host/disc.h"
#include "ps2host/host.h"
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
#ifndef PS2HOST_GAME_EXECUTABLE_SHA256
#define PS2HOST_GAME_EXECUTABLE_SHA256 ""
#endif
/* Whether `path` is an image of the game's disc: the executable it boots is
   the one the port was translated from (game.json's), and when configured,
   its SHA-256 matches `executable_sha256`. */
bool IsGameDisc(const std::string& path, std::string* problem = nullptr) {
    ps2host::Disc disc;
    if (!disc.Open(path)) {
        if (problem) *problem = "cannot be read as a disc image";
        return false;
    }
    return disc.VerifyBootExecutable(PS2HOST_GAME_EXECUTABLE, PS2HOST_GAME_EXECUTABLE_SHA256, problem);
}

#ifdef __ANDROID__
/* The player's disc image, from the activity (PortActivity.pickDisc: the
   one chosen before, or its file picker's): a path to it, "" if they quit.
   `rejected`: the last one was not the game's (the activity says so and
   forgets it). */
std::string PickDisc(const std::string& rejected) {
    JNIEnv* env = static_cast<JNIEnv*>(SDL_GetAndroidJNIEnv());
    jobject activity = static_cast<jobject>(SDL_GetAndroidActivity());
    if (!env || !activity) return {};
    jclass type = env->GetObjectClass(activity);
    jmethodID pick = env->GetMethodID(type, "pickDisc", "(Ljava/lang/String;Ljava/lang/String;)Ljava/lang/String;");
    std::string path;
    if (pick) {
        jstring said = env->NewStringUTF(rejected.c_str());
        jstring name = env->NewStringUTF(PS2HOST_GAME_TITLE);
        auto answer = static_cast<jstring>(env->CallObjectMethod(activity, pick, said, name));
        if (env->ExceptionCheck()) env->ExceptionClear();
        if (answer) {
            const char* text = env->GetStringUTFChars(answer, nullptr);
            path = text ? text : "";
            env->ReleaseStringUTFChars(answer, text);
            env->DeleteLocalRef(answer);
        }
        env->DeleteLocalRef(said);
        env->DeleteLocalRef(name);
    }
    env->DeleteLocalRef(type);
    env->DeleteLocalRef(activity);
    return path;
}
#elif defined(_WIN32)
/* The player's disc image, from a file dialog; "" if they cancel. */
std::string PickDisc() {
    char file[MAX_PATH] = {};
    OPENFILENAMEA dialog = {};
    dialog.lStructSize = sizeof dialog;
    dialog.lpstrFilter = "Disc images (*.iso; *.chd; *.cue; *.bin)\0*.iso;*.chd;*.cue;*.bin\0All files (*.*)\0*.*\0";
    dialog.lpstrFile = file;
    dialog.nMaxFile = MAX_PATH;
    dialog.lpstrTitle = "Choose your " PS2HOST_GAME_NAME " disc image";
    dialog.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_HIDEREADONLY | OFN_NOCHANGEDIR;
    return GetOpenFileNameA(&dialog) ? std::string(file) : std::string();
}
#elif defined(__linux__)
/* The player's disc image, from the desktop's file dialog (zenity, GNOME's
   and most desktops'; kdialog, KDE's); "" if they cancel or there is none. */
std::string PickDisc() {
    const std::string title = "Choose your " PS2HOST_GAME_NAME " disc image";
    const std::string commands[] = {
        "zenity --file-selection --title=\"" + title + "\" --file-filter=\"Disc images | *.iso *.ISO *.chd *.CHD *.cue *.CUE *.bin *.BIN\" 2>/dev/null",
        "kdialog --getopenfilename \"$HOME\" \"*.iso *.chd *.cue *.bin|Disc images\" --title \"" + title + "\" 2>/dev/null",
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
    SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_INFORMATION, PS2HOST_GAME_NAME,
                             "Put an image of your " PS2HOST_GAME_NAME " disc (.iso, .chd, or .cue with its .bin) in the "
                             "folder beside this program, or start it with --disc <image>.",
                             nullptr);
    return {};
}

/* Where a player's files go: beside the program, as on Windows (a folder
   unpacked from the release), else - where it may not write (installed for
   every user, or inside an AppImage whose mount or extracted directory is
   read-only or ephemeral) - $XDG_DATA_HOME/<target>, ~/.local/share/<target>. */
std::filesystem::path PlayerFolder(const std::filesystem::path& program) {
    std::error_code error;
    const char* appimage = std::getenv("APPIMAGE");
    const char* appdir = std::getenv("APPDIR");
    const bool in_appimage = (appimage && *appimage) || (appdir && *appdir);
    if (!in_appimage && access(program.c_str(), W_OK) == 0) return program;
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
/* Android's: as PlayArguments below, in the app's folder `home` (the
   activity's --android-home), the disc image the activity's. */
std::vector<std::string> AndroidPlayArguments(const char* self, const std::string& home) {
    const std::filesystem::path here(home);
    std::error_code error;
    std::filesystem::create_directories(here, error);
    std::filesystem::current_path(here, error);
    ps2host::LoadSettings((here / "pc_settings.ini").string());
    g_log = std::string(PS2HOST_GAME_TARGET) + ".log";
    LogTo((here / g_log).string());
    std::string disc = PickDisc("");
    std::string problem;
    while (!disc.empty() && !IsGameDisc(disc, &problem)) {
        std::fprintf(stderr, "[port] %s is not a valid image of the game's disc (%s)\n", disc.c_str(),
                     problem.empty() ? "cannot be read" : problem.c_str());
        disc = PickDisc(disc);
    }
    if (disc.empty()) return {};
    std::fprintf(stderr, "[port] disc %s\n", disc.c_str());
    std::vector<std::string> args = {self, "--disc", disc, "--memcard", (here / "memcard").string(),
                                     "--window", "--gpu", "--audio", "--timeout", "315360000"};  // ten years
    // A test's options (a scripted run's, port/runs/<run>.args), pushed with
    // adb to args.txt beside the settings: added after these, so they win
    // (the last --memcard is the one taken).
    if (std::FILE* file = std::fopen((here / "args.txt").string().c_str(), "r")) {
        char word[1024];
        while (std::fscanf(file, "%1023s", word) == 1) args.push_back(word);
        std::fclose(file);
        std::fprintf(stderr, "[port] args.txt: %zu options added\n", args.size() - 10);
    }
    return args;
}
#endif

#if defined(PS2HOST_GAME_EXECUTABLE) && (defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__)))
std::string FindDiscBeside(const std::filesystem::path& primary, const std::filesystem::path& secondary) {
    auto scan = [](const std::filesystem::path& dir) -> std::string {
        std::error_code missing;
        for (const auto& entry : std::filesystem::directory_iterator(dir, missing)) {
            std::string ext = entry.path().extension().string();
            for (char& ch : ext) ch = char(tolower(static_cast<unsigned char>(ch)));
            if ((ext == ".iso" || ext == ".chd" || ext == ".bin" || ext == ".cue") &&
                IsGameDisc(entry.path().string())) {
                return entry.path().string();
            }
        }
        return {};
    };
    std::string found = scan(primary);
    if (found.empty() && !secondary.empty() && secondary != primary) found = scan(secondary);
#if defined(__linux__) && !defined(__ANDROID__)
    if (found.empty()) {
        if (const char* appimage = std::getenv("APPIMAGE"); appimage && *appimage) {
            const std::filesystem::path appimage_dir = std::filesystem::path(appimage).parent_path();
            if (!appimage_dir.empty() && appimage_dir != primary && appimage_dir != secondary)
                found = scan(appimage_dir);
        }
    }
#endif
    return found;
}

void ResolvePlayerPaths(std::filesystem::path* out_exe, std::filesystem::path* out_program,
                        std::filesystem::path* out_here, const std::string& data_override = {}) {
#ifdef _WIN32
    wchar_t exe_buf[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, exe_buf, MAX_PATH);
    *out_exe = std::filesystem::path(exe_buf);
    *out_program = out_exe->parent_path();
#else
    std::error_code error;
    *out_exe = std::filesystem::read_symlink("/proc/self/exe", error);
    *out_program = error ? std::filesystem::current_path() : out_exe->parent_path();
#endif
    std::string data_dir = data_override;
    if (data_dir.empty()) {
        if (const char* env_data = std::getenv("RECOMPLAUNCHER_DATA"); env_data && *env_data)
            data_dir = env_data;
    }
    if (!data_dir.empty()) {
        std::error_code ec;
        *out_here = std::filesystem::u8path(data_dir);
        std::filesystem::create_directories(*out_here, ec);
        return;
    }
#ifdef _WIN32
    *out_here = *out_program;
#else
    *out_here = PlayerFolder(*out_program);
#endif
}
#endif

/* Started without arguments when the port provides a native in-window launcher:
   loads settings, discovers any existing disc image without blocking on an OS
   dialog, and boots straight into the launcher inside the game window. */
std::vector<std::string> LauncherPlayArguments(const char* self, const std::string& disc_override = {},
                                               const std::string& data_override = {}) {
#if defined(PS2HOST_GAME_EXECUTABLE) && (defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__)))
    std::filesystem::path exe, program, here;
    ResolvePlayerPaths(&exe, &program, &here, data_override);
    ps2host::LoadSettings((here / "pc_settings.ini").string());
    ps2host::SetGameIdentity(PS2HOST_GAME_TITLE, PS2HOST_GAME_VERSION, PS2HOST_GAME_EXECUTABLE,
                             PS2HOST_GAME_EXECUTABLE_SHA256, here.string(), program.string());
    std::string disc = !disc_override.empty() ? disc_override : ps2host::Setting("disc");
    if (!disc.empty()) {
        std::filesystem::path dp(disc);
        if (dp.is_relative()) disc = (program / dp).lexically_normal().string();
    }
    if (disc.empty()) disc = FindDiscBeside(here, program);
    g_log = exe.stem().string() + ".log";
    g_here = here;
    LogTo((here / g_log).string());
    if (!disc.empty()) std::fprintf(stderr, "[port] disc candidate %s\n", disc.c_str());
    std::vector<std::string> args = {self, "--launcher", "--memcard", (here / "memcard").string(), "--window",
                                     "--gpu", "--audio", "--timeout", "315360000"};
    if (!disc.empty()) {
        args.push_back("--disc");
        args.push_back(disc);
    }
    return args;
#else
    (void)disc_override;
    (void)data_override;
    return {self};
#endif
}

/* Started without arguments - from Explorer, a shortcut - or with player launch
   flags (--no-launcher, --game, --data): the port plays its game from the
   player's own disc image (the one passed via --game, chosen before in
   pc_settings.ini, or asked for and checked to be the game's disc); the memory
   card a directory in the player data folder too. In a window, with sound, on
   the GPU, with no time limit (the default is for test runs).
   An empty list: the player gave none (exit_code is set on explicit errors). */
std::vector<std::string> PlayArguments(const char* self, const std::string& disc_override = {},
                                       const std::string& data_override = {}, int* exit_code = nullptr) {
#if defined(PS2HOST_GAME_EXECUTABLE) && (defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__)))
    std::filesystem::path exe, program, here;
    ResolvePlayerPaths(&exe, &program, &here, data_override);
    ps2host::LoadSettings((here / "pc_settings.ini").string());     // where --memcard puts them
    ps2host::SetGameIdentity(PS2HOST_GAME_TITLE, PS2HOST_GAME_VERSION, PS2HOST_GAME_EXECUTABLE,
                             PS2HOST_GAME_EXECUTABLE_SHA256, here.string(), program.string());
    std::string disc = !disc_override.empty() ? disc_override : ps2host::Setting("disc");
    if (!disc.empty()) {
        std::filesystem::path dp(disc);
        if (dp.is_relative()) disc = (program / dp).lexically_normal().string();
    }
    // None chosen yet, or gone: an image of the game's disc beside the
    // executable (or beside the .AppImage on Linux) is taken without asking.
    if (disc_override.empty() && !IsGameDisc(disc)) {
        const std::string beside = FindDiscBeside(here, program);
        if (!beside.empty()) disc = beside;
    }
    g_log = std::filesystem::path(exe).stem().string() + ".log";     // (on Linux: the program's name, .log)
    g_here = here;
    std::string problem;
    if (!disc_override.empty()) {
        if (!IsGameDisc(disc, &problem)) {
            LogTo((here / g_log).string());
            std::error_code ec;
            const bool exists = std::filesystem::exists(std::filesystem::u8path(disc), ec);
            std::fprintf(stderr, "[port] %s cannot be used for %s (%s): %s\n", disc.c_str(), PS2HOST_GAME_NAME,
                         PS2HOST_GAME_EXECUTABLE,
                         problem.empty() ? (exists ? "invalid disc image" : "file not found") : problem.c_str());
            if (exit_code) *exit_code = exists ? 65 : 66;
            return {};
        }
    } else {
        while (!IsGameDisc(disc, &problem)) {
#ifdef _WIN32
            const bool there = !disc.empty() && GetFileAttributesA(disc.c_str()) != INVALID_FILE_ATTRIBUTES;
#else
            std::error_code missing;
            const bool there = !disc.empty() && std::filesystem::exists(disc, missing);
#endif
            if (there) {
                std::string text = "This disc image cannot be used for " PS2HOST_GAME_NAME
                                   " (" PS2HOST_GAME_EXECUTABLE ")";
                if (!problem.empty()) text += ":\n" + problem;
                text += "\n\n" + disc;
#ifdef _WIN32
                MessageBoxA(nullptr, text.c_str(), PS2HOST_GAME_NAME, MB_OK | MB_ICONWARNING);
#else
                SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_WARNING, PS2HOST_GAME_NAME, text.c_str(), nullptr);
#endif
            }
            disc = PickDisc();
            if (disc.empty()) return {};
        }
    }
    if (disc != ps2host::Setting("disc")) ps2host::SetSetting("disc", disc);
    // No terminal to read: what the run says goes to a log beside it. Opened
    // once, shared (fopen's would lock the file to one stream), and given to
    // both: their lines in the order they were written.
    LogTo((here / g_log).string());
    std::fprintf(stderr, "[port] disc %s\n", disc.c_str());
    return {self, "--disc", disc, "--memcard", (here / "memcard").string(), "--window", "--gpu",
            "--audio", "--timeout", "315360000"};     // ten years
#else
    (void)disc_override;
    (void)data_override;
    (void)exit_code;
    return {self};
#endif
}

bool UnderRecompLauncher() {
    const char* v = std::getenv("RECOMPLAUNCHER");
    return v && *v && std::strcmp(v, "0") != 0;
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
        if (play.empty()) return 0;
        for (std::string& arg : play) play_argv.push_back(arg.data());
        play_argv.push_back(nullptr);
        argc = int(play.size());
        argv = play_argv.data();
    }
#endif
    if (!HasAvx2()) {
        std::fprintf(stderr, "This build needs a processor with AVX2 (Intel Haswell, AMD Excavator or later).\n");
        return 70;
    }
#ifdef PS2HOST_GAME_TITLE
    ps2host::SetGameTitle(PS2HOST_GAME_TITLE);      // the window's (game.json's "title")
#endif
#ifdef PS2HOST_GAME_EXECUTABLE
    ps2host::SetGameIdentity(
#ifdef PS2HOST_GAME_TITLE
        PS2HOST_GAME_TITLE,
#else
        "",
#endif
#ifdef PS2HOST_GAME_VERSION
        PS2HOST_GAME_VERSION,
#else
        "",
#endif
        PS2HOST_GAME_EXECUTABLE, PS2HOST_GAME_EXECUTABLE_SHA256);
#endif
    ps2host::RegisterFunctions(kGuestFunctions, kGuestFunctionCount);
    ps2host::RegisterOverlays(kGuestOverlays, kGuestOverlayCount);
    RegisterGameOverrides();
    bool direct_play = false;
    bool explicit_launcher = false;
    bool has_player_flag = false;
    std::string game_override;
    std::string data_override;
    std::vector<std::string> extra_args;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--no-launcher") {
            direct_play = true;
            has_player_flag = true;
        } else if (arg == "--launcher") {
            explicit_launcher = true;
            has_player_flag = true;
        } else if (arg == "--game" && i + 1 < argc) {
            game_override = argv[++i];
            has_player_flag = true;
        } else if (arg.rfind("--game=", 0) == 0) {
            game_override = arg.substr(7);
            has_player_flag = true;
        } else if (arg == "--data" && i + 1 < argc) {
            data_override = argv[++i];
            has_player_flag = true;
        } else if (arg.rfind("--data=", 0) == 0) {
            data_override = arg.substr(7);
            has_player_flag = true;
        } else {
            extra_args.push_back(arg);
        }
    }
    const bool under_rl = UnderRecompLauncher();
    if (argc == 1 || has_player_flag) {
        const char* no_launcher_env = std::getenv("PS2HOST_NO_LAUNCHER");
        const bool skip_launcher = direct_play || !game_override.empty() ||
                                   (no_launcher_env && no_launcher_env[0] != '\0' && no_launcher_env[0] != '0');
        const bool use_launcher = explicit_launcher || (!skip_launcher && ps2host::HasCustomLauncher());
        int setup_exit = 0;
        play = use_launcher ? LauncherPlayArguments(argv[0], game_override, data_override)
                            : PlayArguments(argv[0], game_override, data_override, &setup_exit);
        if (play.empty()) return setup_exit;
        for (const std::string& extra : extra_args) play.push_back(extra);
#if defined(_WIN32) && defined(PS2HOST_GAME_GITHUB)
        // A player's run: its crashes reported, and a newer release offered
        // (ps2host/crash_report.h, ps2host/updater.h) - installed, it starts
        // in this one's place. Under RecompLauncher, the launcher owns updates
        // and crash reporting.
        if (!under_rl) {
            ps2host::ArmCrashReports(g_here, g_log, report);
            if (ps2host::CheckForUpdate(g_here, {PS2HOST_GAME_TITLE, PS2HOST_GAME_VERSION, PS2HOST_GAME_TARGET,
                                                 PS2HOST_GAME_GITHUB, PS2HOST_GAME_RELEASE}))
                return 0;
        }
#endif
        for (std::string& arg : play) play_argv.push_back(arg.data());
        play_argv.push_back(nullptr);
        argc = int(play.size());
        argv = play_argv.data();
    }
#ifdef PS2HOST_GAME_VERSION
    std::fprintf(stderr, "[port] %s, version %s\n", PS2HOST_GAME_TITLE, PS2HOST_GAME_VERSION);
#endif
    const int code = ps2host::Main(argc, argv);
    if (!play.empty() && code != 0 && !under_rl) {         // closing the window ends a run with 0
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
    ps2host::CloseAudio();
    ps2host::ReleaseController();
    std::fflush(nullptr);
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
