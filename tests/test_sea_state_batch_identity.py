# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""Sea-state batch: damage basis, lead-in, input identity and output names."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from test_sea_state_batch import _runs

import cablexsec as cx
from cablexsec.analysis.sea_state_batch import (
    SeaStateBatchOptions,
    SectionRequest,
    run_sea_state_batch,
)
from cablexsec.analysis.thermal_coupling import ThermalHistory
from cablexsec.exceptions import CableInputError
from cablexsec.materials.sn_curves import (
    SNcurve,
    get_sn_curve,
    register_sn_curve,
    unregister_sn_curve,
)

OPTIONS = SeaStateBatchOptions(tension_basis="true")


@pytest.fixture(scope="module")
def cable():
    return cx.load_cable(cx.iea_task49_66kv_yaml_path(), geometry_override=None)


@pytest.fixture(scope="module")
def stiffness(cable):
    return cx.compute_stiffness(cable)


def _with_scf(cable, scf):
    layers = tuple(
        layer.model_copy(update={"termination_scf": scf})
        if layer.name == "outer_armour"
        else layer
        for layer in cable.layers
    )
    return cable.model_copy(update={"layers": layers})


def _run(cable, runs, options=OPTIONS, sections=None, **kw):
    return run_sea_state_batch(
        cable, runs, sections or [SectionRequest("a", 2.0)], options=options, **kw
    )


@pytest.mark.analytical_sanity
def test_termination_scf_enters_the_batch_damage(tmp_path, cable, stiffness):
    runs = _runs(tmp_path, stiffness)
    one = _run(_with_scf(cable, 1.0), runs).sections["a"]
    three = _run(_with_scf(cable, 3.0), runs).sections["a"]
    bulk = _run(
        _with_scf(cable, 3.0),
        runs,
        dataclasses.replace(OPTIONS, damage_basis="bulk"),
    ).sections["a"]
    # The default basis counts the amplified ranges; "bulk" leaves them out.
    assert three.long_term.damage_basis == "bulk_with_termination"
    assert three.long_term.annual_damage > 2.0 * one.long_term.annual_damage
    assert bulk.long_term.annual_damage == pytest.approx(
        one.long_term.annual_damage, rel=1e-12
    )
    # Per-run maxima and critical layers use the same field as the long-term sum.
    for result in (three, bulk):
        for record in result.runs.values():
            assert record["damage_basis"] == result.long_term.damage_basis
            assert record["critical_layer"] in result.long_term.annual_damage_per_fibre
        assert result.life_years == pytest.approx(1.0 / result.long_term.annual_damage)


def test_without_termination_scf_both_bases_agree(tmp_path, cable, stiffness):
    runs = _runs(tmp_path, stiffness)
    default = _run(cable, runs)
    bulk = _run(cable, runs, dataclasses.replace(OPTIONS, damage_basis="bulk"))
    assert default.sections["a"].long_term.annual_damage == (
        bulk.sections["a"].long_term.annual_damage
    )
    # Identical inputs of the result: identical identity.
    assert default.manifest["inputs_sha256"] == bulk.manifest["inputs_sha256"]


def test_carried_lead_in_counts_the_retained_window(tmp_path, cable, stiffness):
    runs = _runs(tmp_path, stiffness)  # start_time_s = 1.0
    trim = _run(cable, runs)
    carry = _run(cable, runs, dataclasses.replace(OPTIONS, lead_in="carry"))
    section = SectionRequest("a", 2.0)
    for run in runs:
        history = carry.histories["a"][run.name]
        full = trim.histories["a"][run.name]
        np.testing.assert_array_equal(history.time_s, full.time_s)
    # The carried result is compute_fatigue on the whole record counted from
    # the first retained sample.
    area = np.pi * carry.manifest["external_diameter_m"] ** 2 / 4
    from cablexsec.io.cabledyn import read_cabledyn_sections

    run = runs[0]
    read = read_cabledyn_sections(run.out_root, run.deck, {section.name: 2.0})
    whole = read.histories["a"]
    kept = whole.window(run.start_time_s)
    kx, ky = whole.strain_gradient()
    direct = cx.compute_fatigue(
        cable,
        kx,
        ky,
        tension_N=whole.true_tension_N(area),
        count_from_sample=whole.time_s.size - kept.time_s.size,
    )
    expected = max(float(np.max(v)) for v in direct.D_bulk_per_fibre.values())
    assert carry.sections["a"].runs[run.name]["record_damage_max"] == pytest.approx(
        expected, rel=1e-12
    )
    assert carry.manifest["inputs_sha256"] != trim.manifest["inputs_sha256"]
    assert carry.manifest["options"]["lead_in"] == "carry"
    assert "lead_in" not in trim.manifest["options"]


def test_retained_window_enters_the_identity(tmp_path, cable, stiffness):
    runs = _runs(tmp_path, stiffness)
    later = [dataclasses.replace(run, start_time_s=2.0) for run in runs]
    a = _run(cable, runs)
    b = _run(cable, later)
    assert a.sections["a"].long_term.annual_damage != (
        b.sections["a"].long_term.annual_damage
    )
    assert a.manifest["inputs_sha256"] != b.manifest["inputs_sha256"]
    assert (
        a.sections["a"].long_term.case_contributions_at_critical_per_year
        != b.sections["a"].long_term.case_contributions_at_critical_per_year
    )


def test_user_curve_definition_enters_the_identity(tmp_path, cable, stiffness):
    runs = _runs(tmp_path, stiffness)
    base = get_sn_curve("saevik_2011_flat_steel")
    name = "review_user_curve"
    sections = [SectionRequest("a", 2.0, sn_curves={"outer_armour": name})]
    digests, damages = [], []
    try:
        for log_c in (11.0, 12.0):
            curve = SNcurve(
                name=name,
                stress_unit="MPa",
                m1=base.m1,
                log_C1=log_c,
                environment="air",
                reference="[ModelAssumption] test curve",
            )
            register_sn_curve(curve, replace_existing=True)
            result = _run(cable, runs, sections=sections)
            digests.append(result.manifest["inputs_sha256"])
            damages.append(result.sections["a"].long_term.annual_damage)
            assert result.manifest["inputs_sha256"]
    finally:
        unregister_sn_curve(name)
    assert damages[0] != damages[1]
    assert digests[0] != digests[1]


def test_thermal_settings_enter_the_section_record(tmp_path, cable, stiffness):
    from cablexsec.analysis.sea_state_batch import _thermal_record

    t = np.array([0.0, 10.0])
    temps = {layer.name: np.array([40.0, 40.0]) for layer in cable.layers}
    on = ThermalHistory(t, temps)
    off = dataclasses.replace(on, thermal_expansion=False)
    relaxed = dataclasses.replace(on, polymer_relaxation_factor=0.5)
    records = [_thermal_record(state) for state in (on, off, relaxed)]
    assert records[0] != records[1] != records[2] != records[0]
    # Defaults leave the record of earlier releases.
    assert "thermal_expansion" not in records[0]


def test_colliding_output_names_are_refused_before_any_run(tmp_path, cable, stiffness):
    runs = _runs(tmp_path, stiffness)
    runs = [
        dataclasses.replace(runs[0], name="b_c"),
        dataclasses.replace(runs[1], name="c"),
    ]
    sections = [SectionRequest("a", 2.0), SectionRequest("a_b", 3.0)]
    with pytest.raises(CableInputError, match="same output file"):
        _run(cable, runs, sections=sections, output_directory=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_output_set_is_written_whole(tmp_path, cable, stiffness):
    runs = _runs(tmp_path, stiffness)
    out = tmp_path / "set"
    _run(cable, runs, output_directory=out)
    assert (out / "manifest.json").is_file()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".set.partial-")]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"damage_basis": "termination"}, "damage_basis"),
        ({"lead_in": "keep"}, "lead_in"),
    ],
)
def test_new_options_are_checked(change, match):
    with pytest.raises(CableInputError, match=match):
        SeaStateBatchOptions(**change)


def _slack_lead_in_run(tmp_path, stiffness):
    """Compression in the first 0.5 s only; the retained window starts at 1 s."""
    from test_cabledyn_reader import _bending_case, _write_case

    from cablexsec.analysis.sea_state_batch import SeaStateRun

    nt = 61
    t = np.arange(nt) * 0.1
    positions = _bending_case(0.03 + 0.01 * np.sin(2 * np.pi * t / 1.7), 0 * t, nt)
    line = np.where(t < 0.5, -5000.0, 30000.0 + 4000.0 * np.sin(2 * np.pi * t / 2.0))
    root, deck = _write_case(
        tmp_path,
        positions,
        tension=np.tile(line[:, None], (1, 100)),
        root="slack",
        deck_kwargs={
            "ea": stiffness.ea_fixed_N,
            "ei": stiffness.ei_min_Nm2,
            "t_max": 6.0,
        },
    )
    return [SeaStateRun("slack", root, deck, 1.0, start_time_s=1.0)]


def test_compression_in_the_lead_in_is_refused_only_when_carried(
    tmp_path, cable, stiffness
):
    from cablexsec.exceptions import CableSchemaError

    runs = _slack_lead_in_run(tmp_path, stiffness)
    _run(cable, runs)  # trimmed: the compression is outside the record
    with pytest.raises(CableSchemaError, match=r"lead-in \(lead_in='carry'"):
        _run(cable, runs, dataclasses.replace(OPTIONS, lead_in="carry"))
