# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""Mutation pilot: does the test suite notice a planted physics error?

Run from a checkout: python validation/scripts/mutation_pilot.py [--jobs N]
[--only ID ...] [--validation] [--out FILE].

Each mutation plants one error of the kind a reviewer would look for (a sign,
a convention, a dropped term). The package source is copied to a temporary
directory, the edits are applied there (each must match its expected number of
places, or the run stops), and the test suite runs against the copy with
``PYTHONPATH`` pointing at it; the checkout is never changed. A mutation is
*killed* when a test fails, *survives* when the whole suite passes. With
``--validation`` a survivor is also checked against the validation report
(``run_validation.py --check``): a changed report kills it there.

The unmutated copy runs first and must pass, so a killed mutation is the
mutation's doing.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "cablexsec"


@dataclass(frozen=True)
class Edit:
    """Replace ``old`` by ``new`` in ``path`` (under ``src/cablexsec``)."""

    path: str
    old: str
    new: str
    count: int = 1


@dataclass(frozen=True)
class Mutation:
    key: str
    description: str
    edits: tuple[Edit, ...]


MUTATIONS: tuple[Mutation, ...] = (
    Mutation(
        "friction-sign",
        "direction-tied friction: stick increment with the wrong sign",
        (
            Edit(
                "mechanics/fast_slip.py",
                "trial = force[w] + k * (drive - old_drive[w])",
                "trial = force[w] - k * (drive - old_drive[w])",
                count=3,
            ),
        ),
    ),
    Mutation(
        "thrust-removed",
        "capacity grid: end-cap pressure thrust of a true tension dropped",
        (
            Edit(
                "analysis/capacity_check.py",
                "else float(p_ext_Pa) * math.pi * _outer_radius(cable) ** 2",
                "else 0.0",
            ),
        ),
    ),
    Mutation(
        "thrust-twice",
        "capacity grid: end-cap pressure thrust of a true tension applied twice",
        (
            Edit(
                "analysis/capacity_check.py",
                "else float(p_ext_Pa) * math.pi * _outer_radius(cable) ** 2",
                "else 2.0 * float(p_ext_Pa) * math.pi * _outer_radius(cable) ** 2",
            ),
        ),
    ),
    Mutation(
        "tension-convention",
        "true tension from effective: pressure terms with swapped signs",
        (
            Edit(
                "mechanics/section_conventions.py",
                "effective + inside * internal_area_m2 - outside * external_area_m2",
                "effective - inside * internal_area_m2 + outside * external_area_m2",
            ),
        ),
    ),
    Mutation(
        "max-to-mean",
        "wire damage: mean over the fibres instead of the largest",
        (
            Edit(
                "analysis/fatigue.py",
                "db = fibre_damage[np.arange(n_eval), critical_indices]",
                "db = fibre_damage.mean(axis=1)",
            ),
            Edit(
                "analysis/fatigue.py",
                "adjusted_db = amplified_damage[np.arange(n_eval), adjusted_indices]",
                "adjusted_db = amplified_damage.mean(axis=1)",
            ),
        ),
    ),
    Mutation(
        "termination-scf",
        "termination stress concentration factor not applied",
        (
            Edit(
                "analysis/fatigue.py",
                "amplify = layer.termination and layer.SCF != 1.0",
                "amplify = False",
            ),
        ),
    ),
    Mutation(
        "grid-boundary",
        "capacity-grid interpolation: tensions outside the grid not clamped",
        (
            Edit(
                "analysis/capacity_check.py",
                "xc = np.clip(x, grid[0], grid[-1])",
                "xc = x",
            ),
        ),
    ),
    Mutation(
        "thermal-expansion",
        "radial model: thermal expansion strain omitted",
        (
            Edit(
                "mechanics/radial_cable.py",
                'free += library.get_property(material, "alpha_T_K") * (t - T_ref_C)',
                "free += 0.0",
            ),
        ),
    ),
    Mutation(
        "curvature-swap",
        "fatigue: curvature components kappa_x and kappa_y swapped on input",
        (
            Edit(
                "analysis/fatigue.py",
                '    kx = real_array(kappa_x, "kappa_x")\n'
                '    ky = real_array(kappa_y, "kappa_y")\n'
                "    if (\n"
                "        isinstance(n_fibres",
                '    kx = real_array(kappa_y, "kappa_y")\n'
                '    ky = real_array(kappa_x, "kappa_x")\n'
                "    if (\n"
                "        isinstance(n_fibres",
            ),
        ),
    ),
)

_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.nbi", "*.nbc")
_FAILED = re.compile(r"^(?:FAILED|ERROR) (\S+)", re.MULTILINE)


def _copy(mutation: Mutation | None, work: Path) -> Path:
    """The package with ``mutation`` applied, in a fresh ``work/src``."""
    src = work / "src"
    if src.exists():
        shutil.rmtree(src)
    target = src / "cablexsec"
    shutil.copytree(PACKAGE, target, ignore=_IGNORE)
    for edit in () if mutation is None else mutation.edits:
        path = target / edit.path
        text = path.read_text(encoding="utf-8")
        found = text.count(edit.old)
        if found != edit.count:
            raise SystemExit(
                f"{mutation.key if mutation else 'baseline'}: {edit.path} has "
                f"{found} places for the edit, expected {edit.count}"
            )
        path.write_text(text.replace(edit.old, edit.new), encoding="utf-8")
    return src


def _env(src: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _check_import(src: Path) -> None:
    out = subprocess.run(
        [sys.executable, "-c", "import cablexsec; print(cablexsec.__file__)"],
        env=_env(src),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not Path(out).resolve().is_relative_to(src.resolve()):
        raise SystemExit(f"cablexsec imported from {out}, not from the mutated copy")


def _pytest(
    src: Path, jobs: int, tests: list[str], first: bool
) -> tuple[int, str, float]:
    command = [
        sys.executable,
        "-m",
        "pytest",
        *(["-x"] if first else []),
        "-q",
        "-p",
        "no:cacheprovider",
        "-rfE",
        *(["-n", str(jobs)] if jobs > 1 else []),
        *tests,
    ]
    start = time.perf_counter()
    run = subprocess.run(
        command, env=_env(src), cwd=ROOT, capture_output=True, text=True
    )
    return run.returncode, run.stdout + run.stderr, time.perf_counter() - start


def _validation(src: Path, jobs: int) -> int:
    script = ROOT / "validation" / "scripts" / "run_validation.py"
    return subprocess.run(
        [sys.executable, str(script), "--check", f"--jobs={jobs}"],
        env=_env(src),
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).returncode


#: Exit codes of ``run_validation.py --check`` for a report that matches the
#: code: 0 every row passes, 3 rows FAIL as recorded.
_REPORT_CURRENT = (0, 3)


def _baseline_report(work: Path, jobs: int) -> int:
    """``--check`` exit code of the unmutated copy; it must be a current report.

    Without this, a report that is already stale (or a validation environment
    that fails) would credit every mutation that passes the suite as killed.
    """
    src = _copy(None, work / "baseline")
    _check_import(src)
    code = _validation(src, jobs)
    if code not in _REPORT_CURRENT:
        raise SystemExit(
            f"the unmutated validation report is not current (exit {code}); "
            "regenerate it before checking survivors against it"
        )
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=4, help="pytest-xdist workers")
    parser.add_argument("--only", nargs="*", default=None, help="mutation keys")
    parser.add_argument(
        "--validation",
        action="store_true",
        help="check survivors against the validation report",
    )
    parser.add_argument("--tests", nargs="*", default=["tests"], help="test paths")
    parser.add_argument(
        "--first",
        action="store_true",
        help="stop each run at its first failing test (faster, records one)",
    )
    parser.add_argument("--out", type=Path, default=None, help="Markdown table")
    args = parser.parse_args(argv)
    keys = {m.key for m in MUTATIONS}
    unknown = set(args.only or ()) - keys
    if unknown:
        parser.error(f"unknown mutations: {', '.join(sorted(unknown))}")
    chosen = [m for m in MUTATIONS if args.only is None or m.key in args.only]

    rows = []
    baseline_report: int | None = None
    with tempfile.TemporaryDirectory(prefix="cablexsec-mutation-") as tmp:
        work = Path(tmp)
        src = _copy(None, work)
        _check_import(src)
        code, output, seconds = _pytest(src, args.jobs, args.tests, args.first)
        if code != 0:
            print(output[-4000:])
            raise SystemExit(f"the unmutated suite did not pass (exit {code})")
        print(f"baseline: passed in {seconds:.0f} s", flush=True)
        for mutation in chosen:
            src = _copy(mutation, work)
            _check_import(src)
            code, output, seconds = _pytest(src, args.jobs, args.tests, args.first)
            failed = sorted(set(_FAILED.findall(output)))
            if code == 0:
                verdict = "survived"
                if args.validation:
                    if baseline_report is None:
                        baseline_report = _baseline_report(work, args.jobs)
                    report = _validation(src, args.jobs)
                    if report != baseline_report:
                        verdict, failed = "killed", ["validation report"]
            elif code in (1, 2):
                verdict = "killed"
                failed = failed or [f"pytest exit {code}"]
            else:
                print(output[-4000:])
                raise SystemExit(f"{mutation.key}: pytest exit {code}")
            rows.append((mutation, verdict, failed))
            print(
                f"{mutation.key}: {verdict}, {len(failed)} failing ({seconds:.0f} s)",
                flush=True,
            )

    lines = [
        "| Mutation | Planted error | Result | Failing tests | Test modules |",
        "|---|---|---|---|---|",
    ]
    for m, verdict, failed in rows:
        modules = sorted({f"`{Path(node.split('::')[0]).name}`" for node in failed})
        lines.append(
            f"| `{m.key}` | {m.description} | {verdict} | {len(failed)} | "
            f"{', '.join(modules) or '-'} |"
        )
    lines += ["", "Failing tests of each mutation:", ""]
    for m, _, failed in rows:
        lines.append(f"- `{m.key}`: " + (", ".join(f"`{n}`" for n in failed) or "-"))
    table = "\n".join(lines)
    print(table)
    if args.out is not None:
        args.out.write_text(table + "\n", encoding="utf-8")
    return 0 if all(verdict == "killed" for _, verdict, _ in rows) else 3


if __name__ == "__main__":
    raise SystemExit(main())
