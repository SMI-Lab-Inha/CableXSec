<!-- SPDX-License-Identifier: Apache-2.0 -->

# CableXSec v0.2.2 release record

This record lists what was built and tested for the v0.2.2 release: the environments, the test
results and the release checks. Case definitions and pass criteria are in
[`VALIDATION.md`](../VALIDATION.md). The SHA-256 hashes of the published assets are those of
the `SHA256SUMS.txt` that the release workflow attaches to the GitHub release.

## Source

| Item | Value |
| --- | --- |
| CableXSec | `0.2.2` |
| Scope | the solver kernel (`cablexsec`) and its post-processing tools, the `cablexsec-batch` command, the tests, examples, validation data and scripts; no desktop application |
| Changes since 0.2.1 | the thermal rating to IEC 60287-1-1:2023 and IEC 60287-2-1:2023 with IEC 60228:2023 resistances (a change that moves thermal results), CIGRE TB 880 Case studies 2 and 8, the CIGRE TB 862 block programme and specimen checks, the SV11 measurement rows and the coupled core slip row SK23-T1, the rename of `read_riflex_ascii` to `read_ascii_columns`; see [`CHANGELOG.md`](../CHANGELOG.md) |

## Environments of the local gates

Each environment is a new conda environment (conda-forge Python) into which the package and its
`dev`, `fast` and `contact` extras were installed with pip from the package index, as in CI.

| Item | Python 3.11 | Python 3.12 |
| --- | --- | --- |
| Operating system | Windows 11 (x86-64), one thread per process (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMBA_NUM_THREADS` = 1) | same |
| Python | 3.11.18 | 3.12.16 |
| Runtime | NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.1, Pydantic 2.14.4, Matplotlib 3.11.2, PyYAML 6.0.4, rainflow 3.3.0 | NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, Pydantic 2.14.4, Matplotlib 3.11.2, PyYAML 6.0.4, rainflow 3.3.0 |
| Optional | numba 0.68.1, Clarabel 0.11.1 | numba 0.68.1, Clarabel 0.11.1 |
| Tools | pytest 9.2.0, pytest-cov 7.1.0, pytest-xdist 3.8.0, Ruff 0.15.22, mypy 2.4.1, build 1.6.1, Twine 7.0.0, setuptools 84.2.1 | the same, and Sphinx 9.0.4, MyST-Parser 5.1.0 |

## Test results

The gates ran one process at a time on a machine that was also running other solver jobs.

| Gate | Result |
| --- | --- |
| Test suite, Python 3.12 (`python -m pytest`, serial) | 5083 tests collected; exit status 0 (no failure or error) |
| Line and branch coverage of `cablexsec`, Python 3.11 (`release/check_coverage.py`: whole suite, then the kernel tests with `NUMBA_DISABLE_JIT=1`) | 96.50 %; gate 95 % |
| Ruff lint and format check (`src`, `tests`, `examples`, `validation`, `release`, `doc`) | clean |
| mypy, strict, package `cablexsec` (the CI configuration, Python 3.11 with NumPy 2.4.6) | no issues in 123 source files |
| Validation report (`validation/scripts/run_validation.py --check`, Python 3.11 and 3.12) | the committed report is current in both environments; 73 rows: 50 pass, 7 fail (BM1-loop, BM1-ID, Z-EI, HU-3PB, WITZ-ID, SV11-PLANE, SV11-GJ; registered targets unchanged), 13 stated without a target (info), 1 partial (BM5), 1 not comparable (HU-uniform), 1 not validated (BM4); taxonomy 1356 `analytical_sanity`, 105 `independent_method`, 62 `full_scale` tests. The script exits with status 1 while registered FAIL rows exist, as in CI |
| Sphinx documentation (`-W --keep-going`), Python 3.12 | built with no warnings |
| Release-tree audit (`release/audit_release_tree.py --tree .` and `--archive-ref HEAD`) | passed |
| Release metadata (`release/check_release_metadata.py`) | passed |
| Python distributions (`python -m build` with `SOURCE_DATE_EPOCH` set, `twine check`) | sdist and wheel pass; both carry LICENSE and NOTICE; the wheel holds only `cablexsec` and its metadata |
| Wheel in a new conda environment (Python 3.12), sdist in another (Python 3.11), each with the `fast` extra | in both: `cablexsec` imported from the environment, not the source tree; `release/smoke_test_wheel.py`; `cablexsec-batch --help`; the README quick start, with output identical to the README (apart from Windows line ends); all twelve examples, the four tutorial and the ten how-to scripts of the manual from a separate folder that holds their data but no source |

Against 0.2.1, the new rows are TB880-C2 and TB880-C8 (pass), and SV11-LK, SV11-SIDE, SV11-SUB,
SV11-NORM and SK23-T1 (info). No existing row changes status.

The CI matrix (`.github/workflows/python.yml`: Ubuntu, Windows and macOS with Python 3.11 and
3.12, a run without numba, coverage, the validation report, distributions and documentation)
runs on the release pull request.
