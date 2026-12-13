"""CHD disc images (MAME's compressed format), read through libchdr.

A CHD keeps a DVD as the .iso's bytes in compressed hunks, or a CD as frames of
2352 + 96 bytes (sector, subcode) with its tracks described in metadata. A
`ChdStream` is the image a CHD holds, as the plain or raw image it was made
from: a DVD's bytes, or a CD's first (data) track - its sectors 2048 bytes
(MODE1, MODE2_FORM1) or 2352 (MODE1_RAW, MODE2_RAW). The engine's own reader
(host/src/disc.cpp) maps a CHD the same way.

libchdr is found as PS2_LIBCHDR names it, then as built here before
(engine/build/libchdr), then the system's; failing those it is built there with
CMake, once, from the source the port pins (engine/cmake/libchdr.cmake).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import io
import os
import shutil
import subprocess
import sys
import threading

ENGINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ENGINE, "build", "libchdr")
MAGIC = b"MComprHD"
FRAME = 2448                    # a CD's frame: 2352 bytes of sector, 96 of subcode
SECTOR = {"MODE1": 2048, "MODE2_FORM1": 2048, "MODE1_RAW": 2352, "MODE2_RAW": 2352}
CHD_OPEN_READ = 1


def _tag(text: str) -> int:
    return int.from_bytes(text.encode("ascii"), "big")


class ChdError(OSError):
    """A CHD that cannot be read: libchdr missing, the file damaged, or a form not read here."""


class _Header(ctypes.Structure):
    # The start of libchdr's chd_header (chd.h), as far as is read.
    _fields_ = [("length", ctypes.c_uint32), ("version", ctypes.c_uint32), ("flags", ctypes.c_uint32),
                ("compression", ctypes.c_uint32 * 4), ("hunkbytes", ctypes.c_uint32),
                ("totalhunks", ctypes.c_uint32), ("logicalbytes", ctypes.c_uint64)]


_lock = threading.Lock()
_lib = None


def is_chd(path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(len(MAGIC)) == MAGIC
    except OSError:
        return False


def _library_name() -> str:
    if sys.platform == "win32":
        return "chdr.dll"
    return "libchdr.dylib" if sys.platform == "darwin" else "libchdr.so"


def _cmake() -> str | None:
    found = shutil.which("cmake")
    if found or os.name != "nt":
        return found
    try:            # (the CMake Visual Studio installs, as port.py builds with)
        from . import cppcheck
        root = os.path.abspath(os.path.join(os.path.dirname(cppcheck.find_vcvars()), "..", "..", ".."))
        found = os.path.join(root, "Common7", "IDE", "CommonExtensions", "Microsoft", "CMake", "CMake", "bin",
                             "cmake.exe")
        return found if os.path.exists(found) else None
    except Exception:
        return None


def _build() -> str:
    cmake = _cmake()
    if not cmake:
        raise ChdError("reading a .chd needs libchdr: install CMake and a C compiler (it is then built once, "
                       "into %s), install your system's libchdr, or set PS2_LIBCHDR to one" % BUILD)
    source = os.path.join(ENGINE, "tools", "libchdr")
    for command in ([cmake, "-S", source, "-B", BUILD, "-DCMAKE_BUILD_TYPE=Release"],
                    [cmake, "--build", BUILD, "--config", "Release"]):
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-15:])
            raise ChdError("building libchdr for reading a .chd failed:\n%s" % tail)
    return os.path.join(BUILD, _library_name())


def library() -> ctypes.CDLL:
    """libchdr, loaded once (built first if there is none)."""
    global _lib
    with _lock:
        if _lib is not None:
            return _lib
        built = os.path.join(BUILD, _library_name())
        path = os.environ.get("PS2_LIBCHDR") or (built if os.path.exists(built) else None) \
            or ctypes.util.find_library("chdr") or _build()
        try:
            lib = ctypes.CDLL(path)
        except OSError as e:
            raise ChdError("libchdr could not be loaded from %s: %s" % (path, e)) from e
        lib.chd_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.chd_close.argtypes = [ctypes.c_void_p]
        lib.chd_close.restype = None
        lib.chd_get_header.argtypes = [ctypes.c_void_p]
        lib.chd_get_header.restype = ctypes.POINTER(_Header)
        lib.chd_read.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        lib.chd_get_metadata.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
                                         ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p,
                                         ctypes.c_void_p]
        lib.chd_error_string.argtypes = [ctypes.c_int]
        lib.chd_error_string.restype = ctypes.c_char_p
        _lib = lib
        return lib


class ChdStream(io.RawIOBase):
    """A read-only stream of the image a CHD holds (see the module's doc)."""

    def __init__(self, path) -> None:
        super().__init__()
        path = os.fspath(path)
        self._lib = lib = library()
        self._chd = ctypes.c_void_p()
        # (narrow, as the engine opens a disc: the ANSI code page's on Windows)
        name = path.encode("mbcs") if os.name == "nt" else os.fsencode(path)
        error = lib.chd_open(name, CHD_OPEN_READ, None, ctypes.byref(self._chd))
        if error:
            self._chd = None
            raise ChdError("%s: %s" % (path, lib.chd_error_string(error).decode("ascii", "replace")))
        try:
            header = lib.chd_get_header(self._chd).contents
            self._hunk_bytes = header.hunkbytes
            self._frame, self._sector, self._first = 0, 0, 0
            self._size = header.logicalbytes
            meta = self._metadata("CHT2") or self._metadata("CHTR")
            if meta is None and self._metadata("CHCD") is not None:
                raise ChdError("%s: a CD CHD of the oldest form, not read here" % path)
            if meta is not None:
                fields = dict(part.split(":", 1) for part in meta.split() if ":" in part)
                kind = fields.get("TYPE", "")
                if kind not in SECTOR:
                    raise ChdError("%s: its first track is %s, not a data track read here" % (path, kind or "?"))
                frames = int(fields.get("FRAMES", "0"))
                pregap = int(fields.get("PREGAP", "0"))
                # A pregap of type V is stored, in the track's frames before its first sector.
                self._first = pregap if fields.get("PGTYPE", "").startswith("V") else 0
                if frames <= self._first:
                    raise ChdError("%s: its first track has no sectors" % path)
                self._frame, self._sector = FRAME, SECTOR[kind]
                self._size = (frames - self._first) * self._sector
        except Exception:
            self.close()
            raise
        self._hunk = ctypes.create_string_buffer(self._hunk_bytes)
        self._hunk_index = None
        self._pos = 0

    def _metadata(self, tag: str) -> str | None:
        buffer = ctypes.create_string_buffer(256)
        length = ctypes.c_uint32()
        if self._lib.chd_get_metadata(self._chd, _tag(tag), 0, buffer, 255, ctypes.byref(length), None, None):
            return None
        return buffer.value.decode("ascii", "replace")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            self._pos = offset
        elif whence == os.SEEK_CUR:
            self._pos += offset
        elif whence == os.SEEK_END:
            self._pos = self._size + offset
        else:
            raise ValueError("whence %r" % whence)
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self._size - self._pos
        size = max(0, min(size, self._size - self._pos))
        out = bytearray()
        while size > 0:
            # Where the byte is in the CHD's own: a CD's sector within its frame.
            at, take = self._pos, size
            if self._frame:
                sector, within = divmod(self._pos, self._sector)
                at = (sector + self._first) * self._frame + within
                take = min(take, self._sector - within)
            hunk, within = divmod(at, self._hunk_bytes)
            take = min(take, self._hunk_bytes - within)
            if hunk != self._hunk_index:
                self._hunk_index = None
                error = self._lib.chd_read(self._chd, hunk, self._hunk)
                if error:
                    raise ChdError("reading hunk %d: %s" % (hunk, self._lib.chd_error_string(error).decode()))
                self._hunk_index = hunk
            out += self._hunk.raw[within:within + take]
            self._pos += take
            size -= take
        return bytes(out)

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def close(self) -> None:
        if getattr(self, "_chd", None):
            self._lib.chd_close(self._chd)
            self._chd = None
        super().close()
