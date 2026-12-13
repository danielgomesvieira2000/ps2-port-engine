#!/usr/bin/env python3
"""Build the native run loop of the R5900 interpreter (engine/native/ee_core).

    python engine/tools/build_native.py

Needs Rust (cargo). Builds the extension for the Python running this script and
puts it in engine/ps2decomp/, where emu.py finds it. Without it, or with
PS2_EMU=python, the interpreter runs in Python - the same results, slower. Run
`python engine/tools/emucheck.py --game games/<name>` after building, to check
the two agree on that game's code.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import sysconfig

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
CRATE = os.path.join(ENGINE, "native", "ee_core")
PACKAGE = os.path.join(ENGINE, "ps2decomp")


def main() -> int:
    if shutil.which("cargo") is None:
        print("cargo not found: install Rust (https://rustup.rs) to build ee_core")
        return 1
    # pyo3 builds against the Python it is pointed at: this one.
    env = dict(os.environ, PYO3_PYTHON=sys.executable)
    subprocess.run(["cargo", "build", "--release"], cwd=CRATE, env=env, check=True)
    release = os.path.join(CRATE, "target", "release")
    built = [path for pattern in ("libee_core.so", "libee_core.dylib", "ee_core.dll")
             for path in glob.glob(os.path.join(release, pattern))]
    if not built:
        print("no library found in %s" % release)
        return 1
    target = os.path.join(PACKAGE, "ee_core" + sysconfig.get_config_var("EXT_SUFFIX"))
    # Copied to a new file and renamed: a process that has the old one loaded
    # keeps it, and the next one loads the new.
    shutil.copyfile(built[0], target + ".new")
    os.replace(target + ".new", target)
    print("built %s" % os.path.relpath(target, os.path.dirname(ENGINE)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
