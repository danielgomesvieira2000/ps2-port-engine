"""Tests for ps2decomp/chd.py: CHDs (uncompressed ones, made here) read as the images they hold."""

import os
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from ps2decomp import chd  # noqa: E402
from ps2decomp.discimage import RAW_SIZE, SYNC, open_image  # noqa: E402

SECTORS = 24


def make_chd(data: bytes, hunk: int, unit: int, tag: str = None, meta: str = None) -> bytes:
    """An uncompressed CHD (v5) of `data`, with one metadata entry when `meta` is given."""
    hunks = (len(data) + hunk - 1) // hunk
    text = meta.encode("ascii") + b"\0" if meta else b""
    map_at = 124
    meta_at = map_at + 4 * hunks
    first = (meta_at + 16 + len(text) + hunk - 1) // hunk * hunk
    out = bytearray(first + hunks * hunk)
    out[0:8] = chd.MAGIC
    out[8:16] = (124).to_bytes(4, "big") + (5).to_bytes(4, "big")
    out[32:56] = len(data).to_bytes(8, "big") + map_at.to_bytes(8, "big") + (meta_at if meta else 0).to_bytes(8, "big")
    out[56:64] = hunk.to_bytes(4, "big") + unit.to_bytes(4, "big")
    for i in range(hunks):
        out[map_at + 4 * i:map_at + 4 * i + 4] = (first // hunk + i).to_bytes(4, "big")
    if meta:
        out[meta_at:meta_at + 8] = tag.encode("ascii") + len(text).to_bytes(4, "big")
        out[meta_at + 16:meta_at + 16 + len(text)] = text
    out[first:first + len(data)] = data
    return bytes(out)


def frames(sectors: list, lead: int = 0) -> bytes:
    """A CD's frames: each sector padded to 2448 bytes (its subcode, zero)."""
    return b"".join(s.ljust(chd.FRAME, b"\0") for s in [b""] * lead + sectors)


class ChdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            chd.library()
        except chd.ChdError as e:
            raise unittest.SkipTest(str(e))
        # Each sector says which it is.
        cls.sectors = [("sector %d" % i).encode("ascii").ljust(2048, b".") for i in range(SECTORS)]
        cls.dir = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def write(self, data: bytes) -> str:
        path = os.path.join(self.dir.name, "disc.chd")
        with open(path, "wb") as f:
            f.write(data)
        return path

    def check_image(self, path: str):
        with open_image(path) as stream:
            stream.seek(0, os.SEEK_END)
            self.assertEqual(stream.tell(), SECTORS * 2048)
            stream.seek(21 * 2048 - 5)
            self.assertEqual(stream.read(5 + 9), self.sectors[20][-5:] + b"sector 21")
            stream.seek((SECTORS - 1) * 2048)
            self.assertEqual(stream.read(4096), self.sectors[-1])

    def test_dvd(self):
        self.check_image(self.write(make_chd(b"".join(self.sectors), 4 * 2048, 2048)))

    def test_cd_of_2048_byte_sectors(self):
        meta = "TRACK:1 TYPE:MODE1 SUBTYPE:NONE FRAMES:%d" % SECTORS
        self.check_image(self.write(make_chd(frames(self.sectors), 8 * chd.FRAME, chd.FRAME, "CHTR", meta)))

    def test_cd_of_raw_sectors(self):
        raw = [SYNC + b"\0\0\0\x02" + b"\0" * 8 + s + b"\0" * (RAW_SIZE - 2072) for s in self.sectors]
        meta = "TRACK:1 TYPE:MODE2_RAW SUBTYPE:NONE FRAMES:%d PREGAP:0 PGTYPE:MODE2_RAW PGSUB:NONE POSTGAP:0" % SECTORS
        self.check_image(self.write(make_chd(frames(raw), 8 * chd.FRAME, chd.FRAME, "CHT2", meta)))

    def test_cd_with_its_pregap_stored(self):
        meta = "TRACK:1 TYPE:MODE1 SUBTYPE:NONE FRAMES:%d PREGAP:3 PGTYPE:VMODE1 PGSUB:NONE POSTGAP:0" % (SECTORS + 3)
        self.check_image(self.write(make_chd(frames(self.sectors, 3), 8 * chd.FRAME, chd.FRAME, "CHT2", meta)))

    def test_audio_cd_refused(self):
        meta = "TRACK:1 TYPE:AUDIO SUBTYPE:NONE FRAMES:%d" % SECTORS
        path = self.write(make_chd(frames(self.sectors), 8 * chd.FRAME, chd.FRAME, "CHTR", meta))
        with self.assertRaises(chd.ChdError):
            open_image(path)

    def test_damaged_refused(self):
        with self.assertRaises(chd.ChdError):
            open_image(self.write(chd.MAGIC + b" and nothing more"))


if __name__ == "__main__":
    unittest.main()
