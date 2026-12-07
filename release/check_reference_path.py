#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""The kernel and reference-path tests with the compiled kernels switched off.

numba is a core dependency since 0.3.0, so the NumPy/Python reference path runs only
with ``CABLEXSEC_DISABLE_NUMBA=1``. This gate runs the tests of the kernels and of
their reference implementations (the list of ``check_coverage.py``) and the tests of
the other modules that select a NumPy path when the kernels are off (clamp layer,
kinematics, station coupling, along-wire, distributed core friction) on that path, so
that the reference path stays complete and gives the results the tests require.

Usage: ``python release/check_reference_path.py [--numprocesses auto]``
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

from check_coverage import KERNEL_TESTS, ROOT

# Modules with a NumPy path of their own when the kernels are off (HAVE_NUMBA false).
REFERENCE_PATH_TESTS = (
    "tests/test_clamp_layer.py",
    "tests/test_clamp_progressive_inputs.py",
    "tests/test_kinematics.py",
    "tests/test_core_coupled_slip.py",
    "tests/test_along_wire.py",
    "tests/test_core_friction_distributed.py",
    "tests/test_robustness_inputs.py",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-n",
        "--numprocesses",
        default=None,
        help="pytest-xdist workers (a number, auto or logical); serial when omitted",
    )
    args = parser.parse_args()
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "--durations=25",
    ]
    if args.numprocesses is not None:
        command += ["-n", args.numprocesses, "--dist", "worksteal"]
    command += [*KERNEL_TESTS, *REFERENCE_PATH_TESTS]
    env = os.environ.copy()
    env.update(CABLEXSEC_DISABLE_NUMBA="1", MPLBACKEND="Agg")
    print("+ CABLEXSEC_DISABLE_NUMBA=1", " ".join(command), flush=True)
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
