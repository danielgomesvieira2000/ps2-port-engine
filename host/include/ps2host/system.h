/*
 * What a port asks of the system it runs on, one place for each: its own file
 * and folder, the clipboard, random numbers, the environment, the clock on the
 * wall, a key's letter in the player's own keyboard layout. A port's code asks
 * here and names no system itself.
 */

#pragma once

#include <cstddef>
#include <ctime>
#include <filesystem>
#include <string>

namespace ps2host {

std::filesystem::path ProgramPath();            // the program's own file; empty where it cannot be told

/* The folder a player keeps things in (mods, films, music): the program's; elsewhere than on Windows the one the
 * settings are in, since the program may be anywhere there. */
std::filesystem::path PlayerFolder();

bool SetClipboardText(const std::string& text);
std::string ClipboardText(std::size_t most);    // at most `most` bytes; "" with none

bool SystemRandom(void* to, std::size_t size);  // fit for keys; false: the system gives none

void SetEnvironment(const char* name, const char* value);       // "": as if it had not been set

std::tm LocalTime(std::time_t at);

/* What a key (a Win32 virtual key by its place on an American keyboard, as HostKeyDown's) writes in the player's
 * layout, in UTF-8. False: the system cannot say (the caller has its own table); true with "": it writes nothing. */
bool KeyText(int key, bool shift, bool alt_gr, std::string* text);

}  // namespace ps2host
