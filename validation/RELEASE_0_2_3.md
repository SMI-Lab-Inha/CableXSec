<!-- SPDX-License-Identifier: Apache-2.0 -->

# CableXSec v0.2.3 release record

This record lists what was built and tested for the v0.2.3 release: the environments, the test
results and the release checks. Case definitions and pass criteria are in
[`VALIDATION.md`](../VALIDATION.md). The SHA-256 hashes of the published assets are those of
the `SHA256SUMS.txt` that the release workflow attaches to the GitHub release.

## Source

| Item | Value |
| --- | --- |
| CableXSec | `0.2.3` |
| Scope | the solver kernel (`cablexsec`) and its post-processing tools, the `cablexsec-batch` command, the tests, examples, validation data and scripts; no desktop application |
| Changes since 0.2.2 | the provenance record of the global analysis (`cablexsec.io.global_provenance`) and the wave-grid policy for the analysed line (`check_wave_kinematics`, `wave_grid_check`), which by default refuses a CableDyn run whose record shows the line outside the wave grid; reading FAST.Farm's CableDyn table (`<root>.FarmCD.out`); the sea-state batch records each run's provenance and policy outcome; the two slowest tests build only the validation rows they check, and a report computes the SV11 predictions once. Mechanical, thermal, fatigue and contact results are unchanged; see [`CHANGELOG.md`](../CHANGELOG.md) |

## Environments of the local gates

Each environment is a new conda environment (conda-forge Python) into which the package and its
`dev`, `fast` and `contact` extras were installed with pip from the package index, as in CI.

| Item | Python 3.11 | Python 3.12 |
| --- | --- | --- |
| Operating system | Windows 11 (x86-64), one thread per process (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMBA_NUM_THREADS` = 1) | same |
| Python | 3.11.18 | 3.12.16 |
| Runtime | NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.2, Pydantic 2.14.4, Matplotlib 3.11.2, PyYAML 6.0.4, rainflow 3.3.0 | NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, Pydantic 2.14.4, Matplotlib 3.11.2, PyYAML 6.0.4, rainflow 3.3.0 |
| Optional | numba 0.68.1, Clarabel 0.11.1 | numba 0.68.1, Clarabel 0.11.1 |
| Tools | pytest 9.2.0, pytest-cov 7.1.0, pytest-xdist 3.8.0, Ruff 0.15.22, mypy 2.4.1, build 1.6.1, Twine 7.0.0, setuptools 84.2.1 | the same, and Sphinx 9.0.4, MyST-Parser 5.1.0 |

## Test results

The gates ran on at most four worker processes on a machine that was also running other solver
jobs.

| Gate | Result |
| --- | --- |
| Test suite, Python 3.12 (`python -m pytest -n 4`) | 5155 tests collected: 5152 passed, 3 skipped (the three `test_distributed_fast` tests that replace kernel functions and so run only without numba; the coverage pass with `NUMBA_DISABLE_JIT=1` runs them); exit status 0 |
| Line and branch coverage of `cablexsec`, Python 3.11 (`release/check_coverage.py -n 4`: whole suite, then the kernel tests with `NUMBA_DISABLE_JIT=1`) | 96.39 %; gate 95 % |
| Ruff lint and format check (`src`, `tests`, `examples`, `validation`, `release`, `doc`), Python 3.11 and 3.12 | clean |
| mypy, strict, package `cablexsec` (the CI configuration, Python 3.11 with NumPy 2.4.6) | no issues in 124 source files |
| Validation report (`validation/scripts/run_validation.py --check --jobs=4`, Python 3.11 and 3.12) | the committed report is current in both environments; 73 rows: 50 pass, 7 fail (BM1-loop, BM1-ID, Z-EI, HU-3PB, WITZ-ID, SV11-PLANE, SV11-GJ; registered targets unchanged), 13 stated without a target (info), 1 partial (BM5), 1 not comparable (HU-uniform), 1 not validated (BM4); taxonomy 1426 `analytical_sanity`, 105 `independent_method`, 63 `full_scale` tests. The script exits with status 1 while registered FAIL rows exist, as in CI |
| Sphinx documentation (`-W --keep-going`), Python 3.12 | built with no warnings |
| Release-tree audit (`release/audit_release_tree.py --tree .` and `--archive-ref HEAD`) | passed |
| Release metadata (`release/check_release_metadata.py`) | passed |
| Python distributions (`python -m build` with `SOURCE_DATE_EPOCH` set, `twine check`) | sdist and wheel pass; both carry LICENSE and NOTICE; the wheel holds only `cablexsec` and its metadata |
| Wheel in a new conda environment (Python 3.12), sdist in another (Python 3.11), each with the `fast` extra | in both: `cablexsec` imported from the environment, not the source tree; `release/smoke_test_wheel.py`; `cablexsec-batch --help`; the README quick start, with output identical to the README (apart from Windows line ends); all twelve examples, the four tutorial and the ten how-to scripts of the manual from a separate folder that holds their data but no source |

Against 0.2.2, the validation table is unchanged: no row is added or removed, and no row changes
status or value. The taxonomy grows by the provenance and wave-grid tests (70 more
`analytical_sanity` tests) and the SV11 cache test (one more `full_scale` test).

The CI matrix (`.github/workflows/python.yml`: Ubuntu, Windows and macOS with Python 3.11 and
3.12, a run without numba, coverage, the validation report, distributions and documentation)
runs on the release pull request.
