# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""``friction_model="auto"`` near its planarity switch warns, evaluates both
applicable models and reports their disagreement."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import cablexsec as cx
from cablexsec.analysis import fatigue
from cablexsec.analysis.fatigue import (
    PLANAR_PATH_TOLERANCE,
    PLANAR_SWITCH_PROXIMITY,
    FrictionModelComparison,
    _near_planar_switch,
    compute_fatigue,
    curvature_path_out_of_plane_ratio,
    wire_stress_field,
)
from cablexsec.cable_adapters import cable_to_fatigue_layers
from cablexsec.exceptions import CableInputError
from cablexsec.mechanics.friction_law import FrictionLaw
from cablexsec.mechanics.papailiou import slip_onset_curvature
from cablexsec.provenance import FrictionModelProximityWarning


@pytest.fixture(scope="module")
def inner():
    cable = cx.load_cable(cx.iea_task49_66kv_yaml_path(), geometry_override=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cable_to_fatigue_layers(cable, contact_tension_N=100e3)[0]


def _ellipse(layer, ratio, n=49):
    """One revolution of an ellipse about the origin: out-of-plane ratio ``ratio``."""
    radius = 2.0 * slip_onset_curvature(layer.spec)
    th = np.linspace(0.0, 2.0 * math.pi, n)
    return radius * np.cos(th), ratio * radius * np.sin(th)


def _proximity(record):
    return [w for w in record if issubclass(w.category, FrictionModelProximityWarning)]


@pytest.mark.analytical_sanity
def test_band_is_a_factor_of_ten_either_side():
    assert PLANAR_SWITCH_PROXIMITY == 10.0
    low = PLANAR_PATH_TOLERANCE / PLANAR_SWITCH_PROXIMITY
    high = PLANAR_PATH_TOLERANCE * PLANAR_SWITCH_PROXIMITY
    assert _near_planar_switch(low) and _near_planar_switch(high)
    assert _near_planar_switch(PLANAR_PATH_TOLERANCE)
    assert not _near_planar_switch(np.nextafter(low, 0.0))
    assert not _near_planar_switch(np.nextafter(high, 1.0))
    assert not _near_planar_switch(0.0)


@pytest.mark.parametrize(
    ("ratio", "model"),
    [(3e-4, "direction_tied"), (3e-3, "distributed")],
)
def test_auto_near_the_switch_warns(inner, ratio, model):
    kx, ky = _ellipse(inner, ratio)
    assert curvature_path_out_of_plane_ratio(kx, ky) == pytest.approx(ratio, rel=1e-6)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = compute_fatigue([inner], kx, ky, friction_model="auto")
    calls = _proximity(record)
    assert len(calls) == 1
    assert calls[0].filename == __file__
    assert "within a factor of 10" in str(calls[0].message)
    assert f"inner_armour: {model}" in result.provenance.method
    assert result.friction_model_per_layer == {"inner_armour": model}
    assert result.curvature_path_out_of_plane_ratio == pytest.approx(ratio, rel=1e-6)
    notes = [x for x in result.provenance.limitations if "within a factor" in x]
    assert len(notes) == 1
    # The warning changes nothing: the damage is the chosen model's.
    explicit = compute_fatigue([inner], kx, ky, friction_model=model)
    for name in result.D_total_per_wire:
        np.testing.assert_array_equal(
            result.D_total_per_wire[name], explicit.D_total_per_wire[name]
        )
    # Both models are evaluated and their disagreement reported.
    other = "distributed" if model == "direction_tied" else "direction_tied"
    alternative = compute_fatigue([inner], kx, ky, friction_model=other)
    comparison = result.friction_model_comparison["inner_armour"]
    assert isinstance(comparison, FrictionModelComparison)
    assert comparison.model == other
    peak = {
        name: float(np.max(r.D_bulk_with_termination_per_fibre["inner_armour"]))
        for name, r in (("chosen", explicit), ("other", alternative))
    }
    assert comparison.chosen_damage_max == peak["chosen"]
    assert comparison.damage_max == peak["other"]
    assert comparison.damage_ratio == peak["other"] / peak["chosen"]
    text = f"{comparison.damage_ratio:.3g} times the largest damage of inner_armour"
    assert text in str(calls[0].message)
    assert text in notes[0]


def test_a_failed_comparison_does_not_abort_the_chosen_model(inner, monkeypatch):
    """The comparison is a check on the chosen result: if the other model
    fails, the chosen damage is returned and the failure is reported."""
    kx, ky = _ellipse(inner, 3e-4)
    expected = compute_fatigue([inner], kx, ky, friction_model="direction_tied")
    original = fatigue.wire_stress_field

    def failing(*args, **kwargs):
        if kwargs.get("friction_model") == "distributed":
            raise CableInputError("distributed friction increment did not converge")
        return original(*args, **kwargs)

    monkeypatch.setattr(fatigue, "wire_stress_field", failing)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = compute_fatigue([inner], kx, ky, friction_model="auto")
    assert result.friction_model_per_layer == {"inner_armour": "direction_tied"}
    assert result.friction_model_comparison == {}
    np.testing.assert_array_equal(
        result.D_total_per_wire["inner_armour"],
        expected.D_total_per_wire["inner_armour"],
    )
    text = (
        "the other model could not be evaluated for inner_armour (distributed: "
        "distributed friction increment did not converge)"
    )
    calls = _proximity(record)
    assert len(calls) == 1
    assert text in str(calls[0].message)
    assert any(text in note for note in result.provenance.limitations)


@pytest.mark.parametrize("ratio", [0.0, 0.5])
def test_auto_far_from_the_switch_is_quiet(inner, ratio):
    kx, ky = _ellipse(inner, ratio)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = compute_fatigue([inner], kx, ky, friction_model="auto")
    assert not _proximity(record)
    assert not [x for x in result.provenance.limitations if "within a factor" in x]
    assert result.friction_model_comparison == {}


def test_explicit_model_does_not_warn(inner):
    kx, ky = _ellipse(inner, 3e-3)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = compute_fatigue([inner], kx, ky, friction_model="direction_tied")
        wire_stress_field(inner, kx, ky, friction_model="distributed")
    assert not _proximity(record)
    assert result.friction_model_comparison == {}


@pytest.mark.parametrize("ratio", [3e-4, 3e-3])
def test_no_comparison_where_the_distributed_model_does_not_apply(inner, ratio):
    """A rate-dependent friction law keeps the direction-tied model; the
    distributed model does not cover it, so there is nothing to compare."""
    kx, ky = _ellipse(inner, ratio)
    law = FrictionLaw(rate_coefficient=0.05)
    time = np.linspace(0.0, 10.0, kx.size)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = compute_fatigue(
            [inner], kx, ky, friction_law=law, time_s=time, friction_model="auto"
        )
    assert result.friction_model_per_layer == {"inner_armour": "direction_tied"}
    assert result.friction_model_comparison == {}
    calls = _proximity(record)
    assert len(calls) == 1
    assert "the other model gives" not in str(calls[0].message)


@pytest.mark.analytical_sanity
@pytest.mark.parametrize(
    ("other", "chosen", "ratio"),
    [(2.0, 4.0, 0.5), (0.0, 0.0, 1.0), (1.0, 0.0, math.inf)],
)
def test_comparison_ratio(other, chosen, ratio):
    comparison = FrictionModelComparison.of("distributed", other, chosen)
    assert comparison.damage_ratio == ratio


def test_wire_stress_field_auto_warns_too(inner):
    kx, ky = _ellipse(inner, 3e-3)
    with pytest.warns(FrictionModelProximityWarning, match="distributed") as record:
        wire_stress_field(inner, kx, ky, friction_model="auto")
    calls = _proximity(record)
    assert len(calls) == 1 and calls[0].filename == __file__


def _peak(result):
    return max(float(np.max(v)) for v in result.D_total_per_wire.values())


@pytest.mark.analytical_sanity
def test_the_step_at_the_switch_is_the_model_difference(inner):
    """Each model is continuous across the switch; only "auto" steps."""
    below = _ellipse(inner, 0.9 * PLANAR_PATH_TOLERANCE)
    above = _ellipse(inner, 1.1 * PLANAR_PATH_TOLERANCE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FrictionModelProximityWarning)
        auto = [
            _peak(compute_fatigue([inner], *k, friction_model="auto"))
            for k in (below, above)
        ]
    for model in ("direction_tied", "distributed"):
        a, b = (
            _peak(compute_fatigue([inner], *k, friction_model=model))
            for k in (below, above)
        )
        assert b == pytest.approx(a, rel=1e-3)
    tied = _peak(compute_fatigue([inner], *below, friction_model="direction_tied"))
    distributed = _peak(compute_fatigue([inner], *above, friction_model="distributed"))
    assert auto == [tied, distributed]
    # The step is the planar difference of the models (0.87 for this case).
    assert 0.5 < distributed / tied < 1.0


def test_the_step_can_be_large():
    """Ménard cable, 300 kN, cycles of five times the slip onset: about 0.59."""
    cable = cx.load_cable(cx.menard2023_yaml_path(), geometry_override=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        layers = cable_to_fatigue_layers(cable, contact_tension_N=300e3)
        onset = min(slip_onset_curvature(layer.spec) for layer in layers)
        th = np.linspace(0.0, 12.0 * math.pi, 541)
        kx = 5.0 * onset * np.cos(th)
        ky = 1.1e-3 * kx.max() * np.sin(th)
        tension = np.full(th.size, 300e3)
        tied, distributed = (
            max(
                float(np.max(v))
                for v in cx.compute_fatigue(
                    cable, kx, ky, tension_N=tension, friction_model=model
                ).D_bulk_per_fibre.values()
            )
            for model in ("direction_tied", "distributed")
        )
    # Measured 0.585: "auto" steps by 41 % across the switch here.
    assert 0.5 < distributed / tied < 0.7
