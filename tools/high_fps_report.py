#!/usr/bin/env python3
"""A high frame rate's problems, run by run, on one page.

    python engine/tools/high_fps_report.py --game games/<game> RUN [RUN ...] | --suite
        [--from F] [--to T] [--exe EXE] [--out DIR] [--keep]

Each RUN (port/runs/<run>.args, a run at FRAME RATE 60, 120, 144...) is
played with every picture saved (--frames-every 1 from --from, the run's own
--frames-from, or 600 frames before its end) and a game's high frame rate
traces on - for Resident Evil Outbreak RE_STEP_LOG (each picture's blanks,
step, time), RE_BLEND_TRACE (each step's blend: cuts, jumps, the view's
move). Then, picture by picture:

  late steps     a step more pictures after the one before than most are
                 (a step's frame two blanks long): one picture repeated,
                 then a double move - a hitch
  stood          a picture that hardly differs from the one before while
                 the pictures around it move: something stepping at the
                 game's rate (a cut the blend did not show, things that
                 jumped) - "x 0 0 0" at 120
  glitches       pixels unlike both neighbours where those agree: a thing
                 placed where neither step had it (blend_glitches.py's
                 measure; noisy in a fast turn, where a pattern slides)
  cuts, jumps    the blend's own verdicts, step by step (list 0)

--suite: the game's port/runs/high_fps_suite.txt (a run a line, its window
FROM TO optional) - before a release, beside regress_all.py.

Under --virtual-time a step's frame is charged the emulated EE's time: a
heavy step may take two blanks at 120 (a "late step") where in real time,
on a fast PC, it takes none (both Files, 2026-11-19: 0 in 550 pictures).

Written to DIR (default build/high_fps_report/ of the game): index.html,
each worst picture with its neighbours as thumbnails, and summary.json. The
pictures themselves are deleted after (--keep: kept in DIR/<run>/).
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ps2decomp import game as game_config  # noqa: E402


def strip_frames(args: list[str]) -> tuple[list[str], int | None, int | None]:
    """The run's own picture options out (ours put in); its --frames-from and --until-frame."""
    out, frames_from, until = [], None, None
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("--frames-every", "--frames-from", "--frames-limit", "--frames") and i + 1 < len(args):
            if a == "--frames-from":
                frames_from = int(args[i + 1])
            i += 2
            continue
        if a == "--until-frame" and i + 1 < len(args):
            until = int(args[i + 1])
        out.append(a)
        i += 1
    return out, frames_from, until


def luma(path: str):
    try:
        return np.asarray(Image.open(path).convert("L"), dtype=np.int16)
    except Exception:
        return None


def thumb(src: str, dst: str, width: int = 256) -> None:
    im = Image.open(src)
    h = int(im.height * width / im.width)
    im.resize((width, h)).save(dst)


def analyse(pictures: str, step_log: str, blend_trace: str, threshold: int) -> dict:
    names = sorted(n for n in os.listdir(pictures) if n.startswith("frame_") and n.endswith(".bmp"))
    frames = [int(n[6:-4]) for n in names]
    imgs = [luma(os.path.join(pictures, n)) for n in names]
    # motion: each picture against the one before
    diff = [0.0]
    for a, b in zip(imgs, imgs[1:]):
        diff.append(float(np.abs(b - a).mean()) if a is not None and b is not None and a.shape == b.shape else 0.0)
    stood = []
    for i in range(1, len(diff) - 1):
        around = min(diff[i - 1], diff[i + 1])     # (moving on both sides: not a motion's start or end)
        if around > 1.0 and diff[i] < 0.15 * around:
            stood.append({"frame": frames[i], "move": round(diff[i], 3), "around": round(around, 3)})
    # glitches: unlike both neighbours where they agree
    glitches = []
    for i in range(1, len(imgs) - 1):
        a, m, b = imgs[i - 1], imgs[i], imgs[i + 1]
        if a is None or m is None or b is None or not (a.shape == m.shape == b.shape):
            continue
        agree = np.abs(a - b) <= 4
        odd = agree & (np.abs(m - a) > threshold) & (np.abs(m - b) > threshold)
        glitches.append({"frame": frames[i], "pixels": int(odd.sum())})
    glitches.sort(key=lambda g: -g["pixels"])
    # steps: from the step log
    late, intervals, double = [], [], []
    if os.path.exists(step_log):
        with open(step_log, newline="") as f:
            rows = [r for r in csv.DictReader(f)]
        steps = [int(r["frame"]) for r in rows if r["step"] == "1"]
        for r in rows:
            if int(r["blanks"]) > 1:
                double.append({"frame": int(r["frame"]), "blanks": int(r["blanks"]), "step": r["step"] == "1"})
        intervals = [b - a for a, b in zip(steps, steps[1:])]
        if intervals:
            usual = int(np.median(intervals))
            for a, b in zip(steps, steps[1:]):
                if b - a > usual:
                    late.append({"step": b, "after": b - a, "usual": usual})
    # the blend's verdicts
    cuts, jumpy = [], []
    if os.path.exists(blend_trace):
        with open(blend_trace, newline="") as f:
            for r in csv.DictReader(f):
                if r["list"] != "0":
                    continue
                fr = int(r["frame"])
                if frames and not (frames[0] <= fr <= frames[-1]):
                    continue
                if r["cut"] == "1":
                    cuts.append(fr)
                segs = max(1, int(r["segments"]))
                if int(r["jumps"]) > 0.05 * segs:
                    jumpy.append({"frame": fr, "jumps": int(r["jumps"]), "segments": segs})
    moving = [d for d in diff[1:] if d > 1.0]
    return {
        "pictures": len(names), "first": frames[0] if frames else None, "last": frames[-1] if frames else None,
        "moving_pictures": len(moving), "stood": stood, "glitches_top": glitches[:12],
        "glitch_median": int(np.median([g["pixels"] for g in glitches])) if glitches else 0,
        "late_steps": late, "long_frames": double, "step_interval_usual": int(np.median(intervals)) if intervals else None,
        "cuts": cuts, "jumpy_steps": jumpy, "frames": frames, "names": names,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    game_config.add_argument(p)
    p.add_argument("runs", nargs="*")
    p.add_argument("--suite", action="store_true", help="the runs of port/runs/high_fps_suite.txt")
    p.add_argument("--from", dest="first", type=int)
    p.add_argument("--to", dest="last", type=int)
    p.add_argument("--exe")
    p.add_argument("--out")
    p.add_argument("--keep", action="store_true")
    p.add_argument("--threshold", type=int, default=40)
    p.add_argument("--gpu", action="store_true", default=True)
    a = p.parse_args(argv)
    game = game_config.from_args(a)
    executable = a.exe or game.path(os.path.join(game.build, "port", "cmake", os.path.basename(
        os.path.normpath(game.directory)) + ".exe"))
    elf = game.path(os.path.join(game.extracted, game.executable))
    disc = game.path(game.iso) if game.iso else ""
    out = a.out or game.path(os.path.join(game.build, "high_fps_report"))
    os.makedirs(out, exist_ok=True)
    summary = {}
    sections = []
    runs = [(r, None, None) for r in a.runs]
    if a.suite:
        with open(game.path(os.path.join("port", "runs", "high_fps_suite.txt")), encoding="utf-8") as f:
            for line in f:
                words = line.split("#")[0].split()
                if words:
                    runs.append((words[0], int(words[1]) if len(words) > 1 else None,
                                 int(words[2]) if len(words) > 2 else None))
    for run, run_first, run_last in runs:
        with open(game.path(os.path.join("port", "runs", run + ".args")), encoding="utf-8") as f:
            run_args = f.read().split()
        run_args, own_from, until = strip_frames(run_args)
        first = (a.first if a.first is not None else run_first if run_first is not None else
                 own_from if own_from is not None else max(0, (until or 600) - 600))
        last = a.last if a.last is not None else run_last if run_last is not None else until
        work = os.path.join(out, run)
        shutil.rmtree(work, ignore_errors=True)
        pictures = os.path.join(work, "pictures")
        os.makedirs(pictures)
        card = os.path.join(tempfile.mkdtemp(prefix="hfr_card_"), "card")     # (the settings are read beside it)
        os.mkdir(card)
        run_args = [x.replace("{memcard}", card) for x in run_args]
        if last is not None:
            limit = last - first + 1
            run_args += ["--frames-limit", str(limit)]
        env = dict(os.environ)
        step_log = os.path.join(work, "steps.csv")
        trace = os.path.join(work, "blend.csv")
        env["RE_STEP_LOG"] = step_log
        env["RE_BLEND_TRACE"] = trace
        cmd = [executable, elf] + (["--disc", disc] if disc and os.path.exists(disc) else []) + run_args + [
            "--timeout", "14400", "--frames", pictures, "--frames-every", "1", "--frames-from", str(first)]
        if a.gpu:
            cmd.append("--gpu")
        print("%s: frames %s to %s ..." % (run, first, last), flush=True)
        subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
        shutil.rmtree(os.path.dirname(card), ignore_errors=True)
        r = analyse(pictures, step_log, trace, a.threshold)
        # thumbnails of the worst
        shots = os.path.join(work, "shots")
        os.makedirs(shots, exist_ok=True)
        index = {f: i for i, f in enumerate(r["frames"])}

        def strip_of(frame: int) -> list[str]:
            i = index.get(frame)
            if i is None:
                return []
            names = []
            for j in (i - 1, i, i + 1):
                if 0 <= j < len(r["names"]):
                    dst = os.path.join(shots, r["names"][j].replace(".bmp", ".png"))
                    if not os.path.exists(dst):
                        thumb(os.path.join(pictures, r["names"][j]), dst)
                    names.append(os.path.relpath(dst, out).replace(os.sep, "/"))
            return names

        rows = []
        for g in r["glitches_top"][:6]:
            rows.append(("glitch: %d pixels" % g["pixels"], g["frame"], strip_of(g["frame"])))
        for s in r["stood"][:6]:
            rows.append(("stood: moved %.2f, around %.2f" % (s["move"], s["around"]), s["frame"], strip_of(s["frame"])))
        for s in r["late_steps"][:6]:
            rows.append(("late step: %d pictures after the last (usual %d)" % (s["after"], s["usual"]), s["step"],
                         strip_of(s["step"])))
        if not a.keep:
            shutil.rmtree(pictures, ignore_errors=True)
        del r["frames"], r["names"]
        summary[run] = r
        parts = ["<h2>%s</h2>" % html.escape(run),
                 "<p>%d pictures (%s-%s), %d moving. Steps every %s pictures; <b>%d late steps</b>, %d frames longer "
                 "than a blank; <b>%d stood pictures</b>; glitch pixels median %d, worst %d; %d cuts, %d steps "
                 "with many jumps.</p>" % (
                     r["pictures"], r["first"], r["last"], r["moving_pictures"], r["step_interval_usual"],
                     len(r["late_steps"]), len(r["long_frames"]), len(r["stood"]), r["glitch_median"],
                     r["glitches_top"][0]["pixels"] if r["glitches_top"] else 0, len(r["cuts"]), len(r["jumpy_steps"]))]
        for title, frame, imgs in rows:
            parts.append("<div class='row'><div class='t'>%s<br>frame %d</div>%s</div>" % (
                html.escape(title), frame, "".join("<img src='%s'>" % x for x in imgs)))
        sections.append("\n".join(parts))
        print("  %d late steps, %d stood, glitches worst %d" % (
            len(r["late_steps"]), len(r["stood"]), r["glitches_top"][0]["pixels"] if r["glitches_top"] else 0))
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write("<!doctype html><meta charset='utf-8'><title>High frame rate report</title><style>"
                "body{font:14px sans-serif;background:#111;color:#ddd;margin:16px}"
                ".row{display:flex;gap:6px;align-items:center;margin:6px 0}.t{width:220px}"
                "img{width:256px}</style><h1>High frame rate report</h1>" + "\n".join(sections))
    print("report:", os.path.join(out, "index.html"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
