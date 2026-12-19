#!/usr/bin/env python3
"""Two recordings of a run's sound compared, where a byte-for-byte check can
no longer be: the sound made another way (a native mixer, a native decoder in
place of the emulated one) is to be the same sound, not the same bytes.

    python engine/tools/audio_compare.py before.wav after.wav [--from S] [--to S] [--every S]

Both are --audio-wav recordings (16-bit stereo, 48 kHz). The second is first
lined up with the first (its loudness envelope against the first's, within
--most-lag seconds); then, a second at a time (--every), the level of each
(dBFS, RMS), their difference, and how alike their spectra are (the
correlation of their log spectra in 48 bands, 0-1; only where either is above
-60 dBFS). The summary: the lag, the median level difference, and the
seconds that differ - more than --level dB apart, or spectra less alike than
--alike. Exit 1 when any second differs.
"""

import argparse
import sys
import wave

import numpy as np


def load(path):
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise SystemExit("%s: 16-bit only" % path)
        rate, ch = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
    return data.reshape(-1, ch).mean(axis=1), rate


def envelope(x, rate, step=0.01):
    n = int(rate * step)
    frames = len(x) // n
    e = np.sqrt((x[: frames * n].reshape(frames, n) ** 2).mean(axis=1) + 1e-12)
    return 20 * np.log10(e)


def lag_of(a, b, rate, most):
    """How many samples b is late against a (a positive lag: b's sound comes later)."""
    ea, eb = envelope(a, rate), envelope(b, rate)
    n = min(len(ea), len(eb))
    ea, eb = ea[:n] - ea[:n].mean(), eb[:n] - eb[:n].mean()
    best, best_lag = -1e18, 0
    steps = int(most / 0.01)
    for k in range(-steps, steps + 1):
        if k >= 0:
            v = float(np.dot(ea[: n - k], eb[k:]))
        else:
            v = float(np.dot(ea[-k:], eb[: n + k]))
        if v > best:
            best, best_lag = v, k
    # Refined to the sample around the envelope's best step.
    coarse = best_lag * int(rate * 0.01)
    window = int(rate * 0.012)
    seg = slice(rate, min(len(a), len(b)) - rate - abs(coarse) - window)
    if seg.stop - seg.start < rate:
        return coarse
    best, fine = -1e18, coarse
    for k in range(coarse - window, coarse + window + 1, 4):
        if k >= 0:
            v = float(np.dot(a[seg.start: seg.stop], b[seg.start + k: seg.stop + k]))
        else:
            v = float(np.dot(a[seg.start - k: seg.stop - k], b[seg.start: seg.stop]))
        if v > best:
            best, fine = v, k
    return fine


def bands(x, rate, count=48):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / rate)
    edges = np.geomspace(40, rate / 2, count + 1)
    out = np.array([spec[(freqs >= lo) & (freqs < hi)].sum() for lo, hi in zip(edges[:-1], edges[1:])])
    return 10 * np.log10(out + 1e-12)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--from", dest="start", type=float, default=0.0)
    p.add_argument("--to", type=float, default=None)
    p.add_argument("--every", type=float, default=1.0)
    p.add_argument("--most-lag", type=float, default=2.0)
    p.add_argument("--level", type=float, default=3.0, help="dB apart that counts as different")
    p.add_argument("--alike", type=float, default=0.9, help="spectra correlation below which a second differs")
    p.add_argument("--quiet", action="store_true", help="the summary only")
    args = p.parse_args(argv)
    a, rate = load(args.before)
    b, rate_b = load(args.after)
    if rate != rate_b:
        raise SystemExit("the rates differ")
    lag = lag_of(a, b, rate, args.most_lag)
    if lag > 0:
        b = b[lag:]
    elif lag < 0:
        a = a[-lag:]
    n = min(len(a), len(b))
    end = int((args.to if args.to else n / rate) * rate)
    step = int(args.every * rate)
    diffs, bad = [], []
    print("lag: %+.1f ms (the second recording %s)" % (1000.0 * lag / rate, "later" if lag > 0 else "earlier" if lag < 0 else "in step"))
    for s in range(int(args.start * rate), min(end, n) - step + 1, step):
        x, y = a[s: s + step], b[s: s + step]
        lx = 10 * np.log10((x ** 2).mean() + 1e-12)
        ly = 10 * np.log10((y ** 2).mean() + 1e-12)
        if max(lx, ly) < -60:
            continue
        bx, by = bands(x, rate), bands(y, rate)
        alike = float(np.corrcoef(bx, by)[0, 1])
        d = ly - lx
        diffs.append(d)
        odd = abs(d) > args.level or alike < args.alike
        if odd:
            bad.append(s / rate)
        if not args.quiet:
            print("%7.1f s  %6.1f dB  %6.1f dB  %+5.1f dB  alike %.3f%s" % (s / rate, lx, ly, d, alike, "  <-" if odd else ""))
    if diffs:
        print("%d seconds compared: level difference median %+.2f dB (spread %.2f); %d differ%s" % (
            len(diffs), float(np.median(diffs)), float(np.std(diffs)), len(bad),
            (": " + ", ".join("%.0f" % t for t in bad[:20])) if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
