# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""Test configuration: make the validation scripts importable by name.

Under pytest-xdist every worker writes its own numba cache directory, set before
numba is imported: numba numbers a new cache entry from the index it last read, so
two processes that compile the same kernel for different signatures at the same
time can overwrite each other's entries. The directory is a subdirectory of
``NUMBA_CACHE_DIR`` when that is set, else of the temporary directory, and is
removed at the end of the run. A serial run keeps numba's own location.

The property-based tests draw their examples with Hypothesis. The default profile
``ci`` is derandomised and keeps no example database, so every run checks the same
examples; ``HYPOTHESIS_PROFILE=explore`` draws random examples, 500 per relation
of ``test_metamorphic.py``.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

_WORKER = os.environ.get("PYTEST_XDIST_WORKER")
_NUMBA_CACHE: Path | None = None
if _WORKER:
    _RUN = os.environ.get("PYTEST_XDIST_TESTRUNUID", "run")
    _ROOT = os.environ.get("NUMBA_CACHE_DIR") or tempfile.gettempdir()
    # Short: numba's cache file names repeat the source path, and a long folder
    # name overflows the 260-character path limit of Windows.
    _NUMBA_CACHE = Path(_ROOT) / f"cxnb-{_RUN[:8]}-{_WORKER}"
    os.environ["NUMBA_CACHE_DIR"] = str(_NUMBA_CACHE)

# The sea-state batch workers keep persistent numba caches in the user cache
# directory; the tests give them a folder of this process, removed at the end.
_BATCH_CACHE: Path | None = None
if "CABLEXSEC_BATCH_CACHE_DIR" not in os.environ:
    _BATCH_CACHE = Path(tempfile.gettempdir()) / f"cxbt-{os.getpid()}"
    os.environ["CABLEXSEC_BATCH_CACHE_DIR"] = str(_BATCH_CACHE)

try:
    from hypothesis import HealthCheck, settings
except ImportError:  # the property-based tests need the dev extra
    pass
else:
    settings.register_profile(
        "ci",
        derandomize=True,
        database=None,
        deadline=None,
        print_blob=True,
        suppress_health_check=[HealthCheck.too_slow],
    )
    settings.register_profile(
        "explore",
        max_examples=500,
        deadline=None,
        print_blob=True,
        suppress_health_check=[HealthCheck.too_slow],
    )
    settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))

_SCRIPTS = Path(__file__).resolve().parents[1] / "validation" / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))


def pytest_unconfigure(config: object) -> None:
    """Remove the numba caches of this process at the end of the run."""
    for folder in (_NUMBA_CACHE, _BATCH_CACHE):
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)
