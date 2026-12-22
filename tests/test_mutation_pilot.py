"""The mutation pilot's verdicts, with the test and validation runs stubbed."""

from __future__ import annotations

from pathlib import Path

import mutation_pilot as mp
import pytest


def _stub(
    monkeypatch: pytest.MonkeyPatch, reports: dict[str, int], suite_exit: int = 0
) -> list[str]:
    """Every mutant passes the suite with ``suite_exit``; the validation check
    of the copy in ``<work>/<name>`` exits with ``reports[name]``."""
    calls: list[str] = []

    def copy(mutation: mp.Mutation | None, work: Path) -> Path:
        name = "mutant" if mutation is not None else work.name
        return work / name

    def pytest_run(
        src: Path, jobs: int, tests: list[str], first: bool
    ) -> tuple[int, str, float]:
        return (0 if src.name != "mutant" else suite_exit), "", 0.0

    def validation(src: Path, jobs: int) -> int:
        calls.append(src.name)
        return reports[src.name]

    monkeypatch.setattr(mp, "_copy", copy)
    monkeypatch.setattr(mp, "_check_import", lambda src: None)
    monkeypatch.setattr(mp, "_pytest", pytest_run)
    monkeypatch.setattr(mp, "_validation", validation)
    return calls


def test_a_stale_unmutated_report_stops_the_pilot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub(monkeypatch, {"baseline": 1, "mutant": 1})
    with pytest.raises(SystemExit, match="unmutated validation report"):
        mp.main(["--only", "grid-boundary", "--validation"])


@pytest.mark.parametrize("current", [0, 3])
def test_a_survivor_is_killed_only_when_the_report_changes(
    monkeypatch: pytest.MonkeyPatch, current: int
) -> None:
    calls = _stub(monkeypatch, {"baseline": current, "mutant": current})
    assert mp.main(["--only", "grid-boundary", "--validation"]) == 3
    assert calls == ["baseline", "mutant"]

    _stub(monkeypatch, {"baseline": current, "mutant": 1})
    assert mp.main(["--only", "grid-boundary", "--validation"]) == 0


def test_the_report_is_not_run_when_the_suite_kills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stub(monkeypatch, {"baseline": 1, "mutant": 1}, suite_exit=1)
    assert mp.main(["--only", "grid-boundary", "--validation"]) == 0
    assert calls == []
