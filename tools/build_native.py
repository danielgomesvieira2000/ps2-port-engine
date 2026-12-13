#!/usr/bin/env python3
"""Build the native Rust extensions (engine/native/ee_core and derive_core).

    python engine/tools/build_native.py
    python engine/tools/build_native.py ee_core
    python engine/tools/build_native.py derive_core

Needs Rust (cargo). Builds each extension for the Python running this script and
puts it in engine/ps2decomp/, where emu.py and derive.py find them. Without them,
or with PS2_EMU=python / PS2_DERIVE=python, both run in Python - the same results,
slower.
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
NATIVE = os.path.join(ENGINE, "native")
PACKAGE = os.path.join(ENGINE, "ps2decomp")
CRATES = ("ee_core", "derive_core")


def build_crate(name: str, env: dict[str, str]) -> int:
    crate = os.path.join(NATIVE, name)
    subprocess.run(["cargo", "build", "--release"], cwd=crate, env=env, check=True)
    release = os.path.join(crate, "target", "release")
    patterns = (f"lib{name}.so", f"lib{name}.dylib", f"{name}.dll")
    built = [path for pattern in patterns
             for path in glob.glob(os.path.join(release, pattern))]
    if not built:
        print("no library found for %s in %s" % (name, release))
        return 1
    target = os.path.join(PACKAGE, name + sysconfig.get_config_var("EXT_SUFFIX"))
    # Copied to a new file and renamed: a process that has the old one loaded
    # keeps it, and the next one loads the new.
    shutil.copyfile(built[0], target + ".new")
    os.replace(target + ".new", target)
    print("built %s" % os.path.relpath(target, os.path.dirname(ENGINE)))
    return 0


def main(argv: list[str] | None = None) -> int:
    if shutil.which("cargo") is None:
        print("cargo not found: install Rust (https://rustup.rs) to build native extensions")
        return 1
    requested = argv if argv is not None else sys.argv[1:]
    names = tuple(requested) if requested else CRATES
    unknown = [n for n in names if n not in CRATES]
    if unknown:
        print("unknown crate(s): %s (expected one of: %s)" % (", ".join(unknown), ", ".join(CRATES)))
        return 1
    # pyo3 builds against the Python it is pointed at: this one.
    env = dict(os.environ, PYO3_PYTHON=sys.executable)
    for name in names:
        rc = build_crate(name, env)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
