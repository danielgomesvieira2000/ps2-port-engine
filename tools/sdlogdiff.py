#!/usr/bin/env python3
"""Two runs' libsd calls (PS2HOST_SD_LOG), compared window by window.

    PS2HOST_SD_LOG=vm.log  ac2 ... --virtual-time --press ...   # sound in the IOP interpreter
    PS2HOST_SD_LOG=nat.log ac2 ... --virtual-time --press ...   # the same script, the host's driver
    python engine/tools/sdlogdiff.py vm.log nat.log             # per frame, a window of slack
    python engine/tools/sdlogdiff.py vm.log nat.log --window 4194.66 --slack 2 --show 50

A log line is `<us> <call> <fields...>` (iop_sound.h). The two runs need not
make their calls in the same order, nor at quite the same moment: the IOP's
interpreter runs its tick in bursts at each frame, a host driver at the tick's
own time. So each run's calls are put in windows of time (a frame by default)
and matched as a multiset: a call of one run matches the same call (the same
fields; IOP addresses, iop=, left out as the heap differs) of the other within
`--slack` windows. What is left is a divergence: the first ones are shown, with
how many calls of each kind each run made.
"""

from __future__ import annotations

import argparse
import collections
import sys


def read_log(path: str, keep_iop: bool):
    calls = []
    with open(path, encoding="ascii", errors="replace") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) < 2 or not fields[0].isdigit():
                continue
            if not keep_iop:
                fields = [f for f in fields if not f.startswith("iop=")]
            calls.append((int(fields[0]), " ".join(fields[1:])))
    return calls


def compare(a, b, window: float, slack: int):
    """The calls of `a` and `b` ((us, call) lists) left unmatched: (window, 'a'|'b', us, call), in time order."""
    windows = collections.defaultdict(lambda: ([], []))
    for side, calls in ((0, a), (1, b)):
        for us, call in calls:
            windows[int(us // window)][side].append((us, call))
    pending = (collections.defaultdict(collections.deque), collections.defaultdict(collections.deque))
    left = []

    def expire(before):
        for side in (0, 1):
            for call, waiting in list(pending[side].items()):
                while waiting and waiting[0][0] < before:
                    w, us = waiting.popleft()
                    left.append((w, "ab"[side], us, call))
                if not waiting:
                    del pending[side][call]

    for w in sorted(windows):
        expire(w - slack)
        for side in (0, 1):
            other = pending[1 - side]
            for us, call in windows[w][side]:
                if other.get(call):
                    other[call].popleft()
                else:
                    pending[side][call].append((w, us))
    expire(float("inf"))
    left.sort(key=lambda item: (item[0], item[2]))
    return left


def self_test():
    a = [(0, "SetParam 0x0000 0x3FFF"), (10, "SetSwitch 0x1500 0x000001"), (20000, "Init")]
    b = [(5, "SetSwitch 0x1500 0x000001"), (6, "SetParam 0x0000 0x3FFF"), (40000, "Init"), (50000, "Init")]
    assert compare(a, b, 16683.3, 1) == [(2, "b", 50000, "Init")], compare(a, b, 16683.3, 1)
    assert compare(a, b, 16683.3, 0) == [(1, "a", 20000, "Init"), (2, "b", 40000, "Init"), (2, "b", 50000, "Init")]
    assert compare(a, a, 1, 0) == []
    print("sdlogdiff: self-test passed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", nargs="?")
    parser.add_argument("b", nargs="?")
    parser.add_argument("--window", type=float, default=1e6 / 59.94, help="us a window (default a frame)")
    parser.add_argument("--slack", type=int, default=1, help="windows a call may be early or late (default 1)")
    parser.add_argument("--show", type=int, default=30, help="divergences shown (default 30)")
    parser.add_argument("--from", dest="start", type=int, default=0, help="only calls at or after this us")
    parser.add_argument("--keep-iop", action="store_true", help="compare IOP addresses too")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.a or not args.b:
        parser.error("two logs to compare")
    a = [c for c in read_log(args.a, args.keep_iop) if c[0] >= args.start]
    b = [c for c in read_log(args.b, args.keep_iop) if c[0] >= args.start]
    left = compare(a, b, args.window, args.slack)

    counts = collections.defaultdict(lambda: [0, 0])
    for side, calls in ((0, a), (1, b)):
        for _, call in calls:
            counts[call.split()[0]][side] += 1
    print("%-18s %9s %9s %9s" % ("call", "a", "b", "b-a"))
    for call in sorted(counts):
        n_a, n_b = counts[call]
        print("%-18s %9d %9d %+9d" % (call, n_a, n_b, n_b - n_a))
    print("a: %s, %d calls; b: %s, %d calls" % (args.a, len(a), args.b, len(b)))
    if not left:
        print("no divergence (windows of %.1f us, slack %d)" % (args.window, args.slack))
        return 0
    print("%d calls unmatched (%d only in a, %d only in b); the first %d:" % (
        len(left), sum(1 for x in left if x[1] == "a"), sum(1 for x in left if x[1] == "b"), min(args.show, len(left))))
    for w, side, us, call in left[:args.show]:
        print("  window %7d  %12d us  only in %s: %s" % (w, us, side, call))
    return 1


if __name__ == "__main__":
    sys.exit(main())
