/*
 * The port's own settings: the PC enhancements a player chooses (fullscreen,
 * ...), kept between runs in a small text file of `key=value` lines and
 * written whenever one changes. A game's hooks offer them in its own menus
 * (Burnout 3: port/overrides.cpp, "PC SETTINGS"); the host applies them.
 */

#ifndef PS2HOST_SETTINGS_H
#define PS2HOST_SETTINGS_H

#include <cstdint>
#include <string>

namespace ps2host {

/* Reads the settings from `path` (none yet is no error) and keeps it as the
   file later changes go to. Damaged or gone, the copy from before the last
   change is used. */
void LoadSettings(const std::string& path);
/* Whether LoadSettings found none, nor a copy: the first start. */
bool SettingsWereNew();
/* Where they are kept ("" before LoadSettings). */
const std::string& SettingsPath();

/* A setting's value, or `fallback` when it has none. */
std::string Setting(const std::string& key, const std::string& fallback = "");
bool SettingOn(const std::string& key, bool fallback = false);
/* Whether a player started the game (without arguments, or on Android) rather
   than a tool: a setting's default may ask, so that a test never touches what
   is the player's, such as a save beside the settings. */
bool PlayersRun();
void SetPlayersRun();
/* Sets one and writes the file: as it is then (another program may have
   changed it), this one changed. One that could not be written goes with the
   next that is. */
void SetSetting(const std::string& key, const std::string& value);
void SetSettingOn(const std::string& key, bool on);
/* Changes are not in the file: it cannot be written. */
bool SettingsNotWritten();
/* Sets one for this run only (--setting): the file is not written. */
void RunSetting(const std::string& key, const std::string& value);
/* Sets one for a session (a LAN game's host's, say): read before the file's
   value, never written to the file, until ClearSessionSettings. */
void SessionSetting(const std::string& key, const std::string& value);
void ClearSessionSettings();
/* --setting-at KEY=VALUE@FRAME: a scripted run's setting changed at a frame
   (a mod turned on or off mid-race), as RunSetting; applied as that frame's
   blank is delivered (ApplyScheduledSettings). */
void ScheduleSetting(const std::string& key, const std::string& value, std::uint64_t frame);
void ApplyScheduledSettings(std::uint64_t frame);

}  // namespace ps2host

#endif  /* PS2HOST_SETTINGS_H */
