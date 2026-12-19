#!/usr/bin/env python3
"""Two SPU2 write traces (PS2HOST_SPU2_TRACE) compared in order: how a sound
driver answered natively writes the SPU2 against how the interpreted one did.

    python engine/tools/spu2_trace_diff.py before.txt after.txt [--show 20] [--ms 50]

Writes are compared by kind, entry and value, in order; their times only
within --ms (the two drivers' ticks fall a little apart). The first
differences are shown with what led to them.
"""

import argparse
import difflib
import sys


def load(path):
    out = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) == 4:
                out.append((float(parts[0]), parts[1], parts[2], parts[3]))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--show", type=int, default=12)
    p.add_argument("--ms", type=float, default=50.0)
    args = p.parse_args(argv)
    a, b = load(args.before), load(args.after)
    ka = [(w[1], w[2], w[3]) for w in a]
    kb = [(w[1], w[2], w[3]) for w in b]
    matcher = difflib.SequenceMatcher(None, ka, kb, autojunk=False)
    same = sum(block.size for block in matcher.get_matching_blocks())
    late = 0
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            if abs(a[block.a + k][0] - b[block.b + k][0]) > args.ms:
                late += 1
    print("before %d writes, after %d; %d alike in order (%.1f%%), %d of them more than %.0f ms apart"
          % (len(a), len(b), same, 100.0 * same / max(1, max(len(a), len(b))), late, args.ms))
    shown = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        print("--- %s: before %d-%d, after %d-%d" % (tag, i1, i2, j1, j2))
        for w in a[max(0, i1 - 2): i2][:10]:
            print("  before %10.3f %-8s %6s %s" % w)
        for w in b[max(0, j1 - 2): j2][:10]:
            print("  after  %10.3f %-8s %6s %s" % w)
        shown += 1
        if shown >= args.show:
            break
    return 0 if same == len(a) == len(b) else 1


if __name__ == "__main__":
    sys.exit(main())
