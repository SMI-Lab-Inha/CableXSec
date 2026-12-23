<!-- SPDX-License-Identifier: Apache-2.0 -->

# CableXSec v0.3.3 release record

This record lists what was built and tested for the v0.3.3 release: the environments, the test
results and the release checks. Case definitions and pass criteria are in
[`VALIDATION.md`](../VALIDATION.md). The SHA-256 hashes of the published assets are those of
the `SHA256SUMS.txt` that the release workflow attaches to the GitHub release.

## Source

| Item | Value |
| --- | --- |
| CableXSec | `0.3.3` |
| Scope | the solver kernel (`cablexsec`) and its post-processing tools, the `cablexsec-batch` command, the tests, examples, validation data and scripts; no desktop application |
| Changes since 0.3.2 | verification infrastructure: metamorphic relations and convergence records (#95), the comparison of the two armour friction models near the `auto` switch (#96), the rerun of CI jobs that never acquired a runner (#97), validation row Z-EI-T (#98), the mutation pilot (#99); corrections: a layer with `xi = 0` on every friction path (#100), the Nasution citations (#101), the face-specific bulk stress of the opt-in conductor critical-distance rule (#102). Results change only where [`CHANGELOG.md`](../CHANGELOG.md) says so |

## Environments of the local gates

Each environment is a new conda environment (conda-forge Python) into which the package and its
`dev` and `contact` extras were installed with pip from the package index, as in CI; `numba`
came in as a dependency.

| Item | Python 3.11 | Python 3.12 |
| --- | --- | --- |
| Operating system | Windows 11 (x86-64), one thread per process (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMBA_NUM_THREADS` = 1) | same |
| Python | 3.11.18 | 3.12.16 |
| Runtime | NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.2, Pydantic 2.14.4, Matplotlib 3.11.2, PyYAML 6.0.5, rainflow 3.3.0, numba 0.68.1 | NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, Pydantic 2.14.4, Matplotlib 3.11.2, PyYAML 6.0.5, rainflow 3.3.0, numba 0.68.1 |
| Optional | Clarabel 0.11.1 | Clarabel 0.11.1 |
| Tools | pytest 9.2.0, pytest-cov 7.1.0, pytest-xdist 3.9.0, Ruff 0.15.22, mypy 2.5.0, build 1.6.1, Twine 7.0.0, setuptools 84.2.1 | the same, and Sphinx 9.0.4, MyST-Parser 5.1.0 |

## Test results

The gates ran on at most four worker processes each, and on at most eight together.

| Gate | Result |
| --- | --- |
| Test suite, Python 3.12 (`python -m pytest -n 4`) | 5283 tests collected: 5280 passed, 3 skipped (the three `test_distributed_fast` tests that replace kernel functions and so run only without numba; the coverage pass with `NUMBA_DISABLE_JIT=1` runs them); exit status 0 |
| Line and branch coverage of `cablexsec`, Python 3.11 (`release/check_coverage.py -n 4`: whole suite, then the kernel tests with `NUMBA_DISABLE_JIT=1`) | 96.42 %; gate 95 % |
| Ruff lint and format check (`src`, `tests`, `examples`, `validation`, `release`, `doc`), Python 3.11 and 3.12 | clean |
| mypy, strict, package `cablexsec` (the CI configuration, Python 3.11 with NumPy 2.4.6) | no issues in 124 source files |
| Validation report (`validation/scripts/run_validation.py --check --jobs=4`, Python 3.11 and 3.12) | the committed report is current in both environments (exit status 3: current, with registered FAIL rows); 74 rows: 51 pass, 7 fail (BM1-loop, BM1-ID, Z-EI, HU-3PB, WITZ-ID, SV11-PLANE, SV11-GJ; registered targets unchanged), 13 stated without a target (info), 1 partial (BM5), 1 not comparable (HU-uniform), 1 not validated (BM4); taxonomy 1469 `analytical_sanity`, 105 `independent_method`, 64 `full_scale` tests |
| Sphinx documentation (`-W --keep-going`), Python 3.12 | built with no warnings |
| Release-tree audit (`release/audit_release_tree.py --tree .` and `--archive-ref HEAD`) | passed |
| Release metadata (`release/check_release_metadata.py`), pre-commit hooks, `git diff --check` | passed |
| Python distributions (`python -m build` with `SOURCE_DATE_EPOCH` set, `twine check`) | sdist and wheel pass; both carry LICENSE and NOTICE; the wheel holds only `cablexsec` and its metadata |
| Wheel in a new conda environment (Python 3.12), sdist in another (Python 3.11), each without extras | in both: `numba` installed as a dependency; `cablexsec` imported from the environment, not the source tree; `release/smoke_test_wheel.py`; `cablexsec-batch --help`; the README quick start, with output identical to the README; all twelve examples, the four tutorial and the ten how-to scripts of the manual, from an exported copy of the release tree without `src/` |

Against 0.3.2, one row is added: Z-EI-T (pass), registered in a commit of its own before it was
computed but with its outcome known. No other row changes status or value; Z-EI keeps its
registered definition and result. The taxonomy grows by 12 `analytical_sanity` tests and one
`full_scale` test, all added by the changes listed above.

The CI matrix (`.github/workflows/python.yml`: Ubuntu, Windows and macOS with Python 3.11 and
3.12, a run without the compiled kernels, coverage, the validation report, distributions and
documentation) runs on the release pull request.
