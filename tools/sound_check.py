#!/usr/bin/env python3
"""The port's own mixer against the SPU2's model: a check run's files, or two
recordings of one run, measured against fixed limits.

    PS2HOST_SOUND_NATIVE=check=out/zoo <exe> ... --audio-wav out/zoo.wav
    python engine/tools/sound_check.py out/zoo              # that run's own files (engine/host/src/sound_check.h)
    python engine/tools/sound_check.py --wav off.wav on.wav # two runs of the same script, --audio-wav, the mixer off and on

Both mixers play the same samples of the same run, so nothing is lined up:
a sound early or late by a sample shows as an error. Measured: each note (the
first sample it is heard at, its level, the difference of the two), and each
second of the whole and of the reverb alone (level, the difference with its
steady part - the SPU2 rounds every product down - taken out, how alike the
spectra are in 48 bands). Exit 1 if any limit is passed. The recordings are
the game's sound: keep them out of any repository.
"""

import argparse
import csv
import os
import sys
import wave

import numpy as np

# The limits, set before the first game recording was measured.
ONSET = 48              # samples (1 ms) between a note heard (-72 dBFS) on the one and on the other
NOTE_LEVEL = 0.1        # dB, a note above -60 dBFS
QUIET_LEVEL = 0.5       # dB, a quieter one heard at all
NOTE_ERROR = -40.0      # dB, the difference against the note itself (above -60 dBFS)
MIX_LEVEL = 0.1         # dB, a second of the whole above -60 dBFS
MIX_ERROR = -70.0       # dBFS, the difference in a second of the whole
MIX_ALIKE = 0.99        # the spectra's correlation, a second above -60 dBFS
REVERB_LEVEL = 0.5      # dB, a second of the reverb alone above -60 dBFS
REVERB_ERROR = -25.0    # dB, the difference against the reverb itself
REVERB_ALIKE = 0.98

RATE = 48000


def db(energy):
    return 10 * np.log10(np.maximum(energy, 1e-18))


def bands(x, count=48):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / RATE)
    edges = np.geomspace(40, RATE / 2, count + 1)
    # (Bands far below the rest hold rounding: 90 dB under the loudest is the floor.)
    out = np.array([spec[(freqs >= lo) & (freqs < hi)].sum() for lo, hi in zip(edges[:-1], edges[1:])])
    return 10 * np.log10(np.maximum(out, out.max() * 1e-9 + 1e-15))


def wav(path):
    with wave.open(path, "rb") as w:
        if (w.getsampwidth(), w.getnchannels(), w.getframerate()) != (2, 2, RATE):
            raise SystemExit("%s: 16-bit stereo at 48 kHz only" % path)
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2).astype(np.float32) / 32768


def seconds(name, a, b, level, error, alike, relative, detail):
    """A second at a time; how many pass a limit."""
    n = min(len(a), len(b))
    if len(a) != len(b):
        print("  %s: the lengths differ, %d and %d frames" % (name, len(a), len(b)))
    levels, errors, likes, bad = [], [], [], []
    steady = []
    for s in range(0, n - RATE + 1, RATE):
        x, y = a[s: s + RATE].astype(np.float64), b[s: s + RATE].astype(np.float64)
        d = y - x
        # The steady part: a second's difference below some 20 Hz (its mean over 50 ms).
        w = RATE // 20
        slow = np.repeat(d.reshape(-1, w, 2).mean(axis=1), w, axis=0)
        steady.append(np.abs(slow).max())
        e = db(((d - slow) ** 2).mean())
        lx, ly = db((x ** 2).mean()), db((y ** 2).mean())
        loud = lx > -60 or ly > -60
        out = False
        if loud:
            like = float(np.corrcoef(bands(x.mean(axis=1)), bands(y.mean(axis=1)))[0, 1])
            levels.append(ly - lx)
            likes.append(like)
            out = abs(ly - lx) > level or like < alike
        if relative:
            if loud:
                errors.append(e - lx)
                out = out or e - lx > error
        else:
            errors.append(e)
            out = out or e > error
        if out:
            bad.append((s // RATE, lx, ly, e, likes[-1] if loud else 1.0))
    if not levels:
        print("  %s: nothing above -60 dBFS" % name)
        return 0
    levels, errors = np.array(levels), np.array(errors)
    print("  %s: %d seconds above -60 dBFS: level median %+.3f dB, most %.3f (limit %.2f); the difference median %.1f %s, "
          "most %.1f (limit %.0f); steady part at most %.1f units of 32,768; spectra alike %.4f at least (limit %.2f); %d seconds pass a limit" % (
              name, len(levels), np.median(levels), np.abs(levels).max(), level, np.median(errors), "dB of it" if relative else "dBFS",
              errors.max(), error, 32768 * max(steady), min(likes), alike, len(bad)))
    for t, lx, ly, e, like in bad[:detail]:
        print("    %d s: %.1f and %.1f dBFS, the difference %.1f dBFS, alike %.4f" % (t, lx, ly, e, like))
    return len(bad)


def notes(path, detail):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k: (float(v) if k in ("reference", "native", "error", "moving", "most", "peak") else int(v)) for k, v in r.items()})
    heard = [r for r in rows if r["heard_reference"] >= 0 or r["heard_native"] >= 0]
    bad, onsets, loud_levels, quiet_levels, errors, raw = [], [], [], [], [], []
    for r in heard:
        frames = max(1, r["frames"])
        one = (r["heard_reference"] < 0) != (r["heard_native"] < 0)
        # (A note only just reaching -72 dBFS may on one of them stay a unit under.)
        onset = 0 if one and r["peak"] < 10 / 32768 else 10 ** 9 if one else abs(r["heard_reference"] - r["heard_native"])
        # Its level over the time it sounded is not known apart from the silence after it: over
        # its frames, no more than RATE of them.
        lx = db(r["reference"] / (2 * min(frames, RATE)))
        level = float(db(r["native"]) - db(r["reference"]))
        error = float(db(r["moving"]) - db(r["reference"]))         # (its steady part taken out, as of the whole)
        onsets.append(onset)
        wrong = onset > ONSET
        if lx > -60:
            loud_levels.append(abs(level))
            errors.append(error)
            raw.append(float(db(r["error"]) - db(r["reference"])))
            wrong = wrong or abs(level) > NOTE_LEVEL or error > NOTE_ERROR
        else:
            quiet_levels.append(abs(level))
            wrong = wrong or abs(level) > QUIET_LEVEL
        if wrong:
            bad.append((r, lx, level, error, onset))
    if not heard:
        print("  notes: %d, none heard" % len(rows))
        return 0
    print("  notes: %d, %d heard: %d begin on the same sample, the most apart %d samples (limit %d); level apart: %s; quieter ones %s; "
          "the difference against the note median %.1f dB, most %.1f (limit %.0f; with its steady part %.1f, %.1f); %d pass a limit" % (
              len(rows), len(heard), sum(o == 0 for o in onsets), max(onsets), ONSET,
              "median %.4f dB, most %.3f (limit %.2f), %d above -60 dBFS" % (np.median(loud_levels), max(loud_levels), NOTE_LEVEL, len(loud_levels)) if loud_levels else "none above -60 dBFS",
              "most %.3f dB (limit %.1f)" % (max(quiet_levels), QUIET_LEVEL) if quiet_levels else "none",
              np.median(errors) if errors else 0, max(errors) if errors else 0, NOTE_ERROR,
              np.median(raw) if raw else 0, max(raw) if raw else 0, len(bad)))
    for r, lx, level, error, onset in bad[:detail]:
        print("    at %.3f s, core %d voice %d, bank %d sample %X pitch %X: %.1f dBFS, level %+.3f dB, the difference %.1f dB, onset %d" % (
            r["start"] / RATE, r["core"], r["voice"], r["bank"], r["sample"], r["pitch"], lx, level, error, onset))
    return len(bad)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("prefix", nargs="?", help="a check run's files")
    p.add_argument("--wav", nargs=2, metavar=("OFF", "ON"))
    p.add_argument("--detail", type=int, default=10, help="how many of those past a limit to list")
    args = p.parse_args()
    bad = 0
    if args.wav:
        print("%s against %s" % (os.path.basename(args.wav[1]), os.path.basename(args.wav[0])))
        bad += seconds("the whole", wav(args.wav[0]), wav(args.wav[1]), MIX_LEVEL, MIX_ERROR, MIX_ALIKE, False, args.detail)
    if args.prefix:
        print(os.path.basename(args.prefix))
        bad += notes(args.prefix + ".notes.csv", args.detail)
        for name, file, limits in (("the effects", ".effects.f32", (MIX_LEVEL, MIX_ERROR, MIX_ALIKE, False)),
                                   ("the reverb alone", ".reverb.f32", (REVERB_LEVEL, REVERB_ERROR, REVERB_ALIKE, True))):
            four = np.memmap(args.prefix + file, dtype=np.float32, mode="r").reshape(-1, 4)
            bad += seconds(name, four[:, :2], four[:, 2:], *limits, args.detail)
    print("within the limits" if not bad else "%d past a limit" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
