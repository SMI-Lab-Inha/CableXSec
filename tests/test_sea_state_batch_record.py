# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""Sea-state batch: optional history retention and the persisted warning record."""

from __future__ import annotations

import dataclasses
import json
import warnings

import numpy as np
import pytest
from test_sea_state_batch import _runs

import cablexsec as cx
import cablexsec.analysis.sea_state_batch as batch
from cablexsec.analysis.sea_state_batch import (
    SeaStateBatchOptions,
    SectionRequest,
    run_sea_state_batch,
)
from cablexsec.exceptions import CableInputError

OPTIONS = SeaStateBatchOptions(tension_basis="true")
SECTIONS = [SectionRequest("a", 2.0), SectionRequest("b", 7.5)]


@pytest.fixture(scope="module")
def cable():
    return cx.load_cable(cx.iea_task49_66kv_yaml_path(), geometry_override=None)


@pytest.fixture(scope="module")
def stiffness(cable):
    return cx.compute_stiffness(cable)


def _run(cable, runs, options, out):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_sea_state_batch(
            cable, runs, SECTIONS, output_directory=out, options=options
        )
    return result, caught


def test_dropping_histories_keeps_every_result(tmp_path, cable, stiffness):
    runs = _runs(tmp_path, stiffness)
    kept, _ = _run(cable, runs, OPTIONS, tmp_path / "kept")
    lean, _ = _run(
        cable,
        runs,
        dataclasses.replace(OPTIONS, keep_histories=False),
        tmp_path / "lean",
    )
    assert kept.histories and not lean.histories
    for name in ("a", "b"):
        a, b = kept.sections[name], lean.sections[name]
        assert a.long_term.annual_damage == b.long_term.annual_damage
        np.testing.assert_array_equal(
            a.long_term.annual_damage_per_fibre["outer_armour"],
            b.long_term.annual_damage_per_fibre["outer_armour"],
        )
        assert a.runs == b.runs
    # Same inputs, same identity: the option only decides what is kept.
    assert kept.manifest["inputs_sha256"] == lean.manifest["inputs_sha256"]
    assert kept.manifest["histories_written"] is True
    assert lean.manifest["histories_written"] is False
    assert sorted(p.name for p in (tmp_path / "kept").glob("*_history.npz"))
    assert not list((tmp_path / "lean").glob("*_history.npz"))
    # Everything else is written the same.
    kept_rest = {p.name for p in (tmp_path / "kept").iterdir()} - {
        p.name for p in (tmp_path / "kept").glob("*_history.npz")
    }
    assert kept_rest == {p.name for p in (tmp_path / "lean").iterdir()}


def test_keep_histories_must_be_bool():
    with pytest.raises(CableInputError, match="keep_histories"):
        SeaStateBatchOptions(keep_histories="no")  # type: ignore[arg-type]


def test_warnings_are_kept_in_the_manifest(tmp_path, cable, stiffness, monkeypatch):
    runs = _runs(tmp_path, stiffness)
    original = batch._evaluate

    def warning_evaluate(task):
        # Two identical warnings in one run: recorded once.
        for _ in range(2):
            warnings.warn(f"probe {task.run.name}", UserWarning, stacklevel=1)
        return original(task)

    monkeypatch.setattr(batch, "_evaluate", warning_evaluate)
    result, caught = _run(cable, runs, OPTIONS, tmp_path / "o")
    record = result.manifest["warnings"]
    probes = [e for e in record if e["message"].startswith("probe ")]
    assert probes == [
        {"run": run.name, "category": "UserWarning", "message": f"probe {run.name}"}
        for run in runs
    ]
    # The record holds what the caller saw, once per run and message.
    issued = {(w.category.__name__, str(w.message)) for w in caught}
    assert {(e["category"], e["message"]) for e in record} <= issued
    keys = [(e["run"], e["category"], e["message"]) for e in record]
    assert len(keys) == len(set(keys))
    on_disk = json.loads((tmp_path / "o" / "manifest.json").read_text("utf-8"))
    assert on_disk["warnings"] == record


def test_each_run_records_its_friction_models(tmp_path, cable, stiffness):
    from cablexsec.analysis.fatigue import (
        _near_planar_switch,
        curvature_path_out_of_plane_ratio,
    )

    runs = _runs(tmp_path, stiffness)
    result, _ = _run(cable, runs, OPTIONS, tmp_path / "o")
    for name, section in result.sections.items():
        for run in runs:
            record = section.runs[run.name]
            assert set(record["friction_models"]) == set(
                section.long_term.annual_damage_per_fibre
            )
            assert set(record["friction_models"].values()) <= {
                "direction_tied",
                "distributed",
            }
            kx, ky = result.histories[name][run.name].strain_gradient()
            assert record["out_of_plane_ratio"] == pytest.approx(
                curvature_path_out_of_plane_ratio(kx, ky), rel=1e-12
            )
            # The other model is evaluated only near the switch of "auto".
            comparison = record["friction_model_comparison"]
            assert bool(comparison) == _near_planar_switch(record["out_of_plane_ratio"])
            for layer, entry in comparison.items():
                assert entry["model"] != record["friction_models"][layer]
                assert entry["damage_ratio"] is None or entry["damage_ratio"] >= 0.0
    on_disk = json.loads((tmp_path / "o" / "manifest.json").read_text("utf-8"))
    assert (
        on_disk["results"]["a"]["runs"]["ss0"]["friction_models"]
        == (result.sections["a"].runs["ss0"]["friction_models"])
    )
