# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""Metamorphic relations: how results must change when the inputs are transformed.

Each test draws physically admissible inputs with Hypothesis, transforms them in a
way whose effect on the result is known exactly, and compares the two
calculations. The relations hold to round-off, so they gate at machine precision.
``doc/verification.md`` lists every relation with its test, including those
tested elsewhere (worker count, calculation identity) and the sampling relation,
which holds exactly only on planar constant-tension paths.

The draws are derandomised (``tests/conftest.py``): every run checks the same
examples. ``HYPOTHESIS_PROFILE=explore`` draws more and random examples.
"""

from __future__ import annotations

import math
import os
import warnings
from functools import cache
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import cablexsec as cx
from cablexsec.analysis.capacity_check import build_capacity_envelope
from cablexsec.analysis.compression import _outer_radius
from cablexsec.analysis.long_term import FatigueLoadCase, compute_long_term_fatigue
from cablexsec.analysis.thermal_coupling import ThermalHistory
from cablexsec.materials.sn_curves import SNcurve
from cablexsec.mechanics.distributed_friction import DEFAULT_MAX_INCREMENT

pytestmark = pytest.mark.analytical_sanity

#: Examples per relation under ``HYPOTHESIS_PROFILE=explore``. An explicit
#: ``max_examples`` on a test overrides the profile, so every test asks here.
EXPLORE_EXAMPLES = 500

N_SAMPLES = 120
DURATION_S = 60.0
CABLES = ("single_core", "three_core")
FRICTION_MODELS = ("direction_tied", "distributed")


@cache
def _cable(name: str) -> Any:
    path = (
        cx.inter_array_single_core_yaml_path()
        if name == "single_core"
        else cx.inter_array_three_core_yaml_path()
    )
    return cx.load_cable(path)


def _examples(ci: int) -> int:
    """Examples of one relation: ``ci`` in the default profile, more to explore."""
    explore = os.environ.get("HYPOTHESIS_PROFILE") == "explore"
    return EXPLORE_EXAMPLES if explore else ci


def _quiet(func: Any, *args: Any, **kwargs: Any) -> Any:
    """Call ``func`` with the model-scope warnings of the bundled cables silenced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return func(*args, **kwargs)


@st.composite
def histories(
    draw: Any, *, planar: bool = False, constant_tension: bool = False
) -> dict:
    """A smooth two-period curvature and tension record of ``N_SAMPLES`` samples."""
    t = np.linspace(0.0, DURATION_S, N_SAMPLES)
    amp = draw(st.floats(0.005, 0.05))
    period = draw(st.floats(5.0, 15.0))
    phase = draw(st.floats(0.0, 2.0 * math.pi))
    offset = draw(st.floats(-0.01, 0.01))
    kappa = offset + amp * np.sin(2.0 * np.pi * t / period + phase)
    if planar:
        direction = draw(st.floats(0.0, 2.0 * math.pi))
        kx, ky = kappa * math.cos(direction), kappa * math.sin(direction)
    else:
        amp_y = draw(st.floats(0.005, 0.04))
        period_y = draw(st.floats(5.0, 15.0))
        kx, ky = kappa, amp_y * np.cos(2.0 * np.pi * t / period_y)
    mean_tension = draw(st.floats(50e3, 300e3))
    if constant_tension:
        tension = np.full(N_SAMPLES, mean_tension)
    else:
        swing = draw(st.floats(0.0, 0.3)) * mean_tension
        period_t = draw(st.floats(5.0, 15.0))
        tension = mean_tension + swing * np.sin(2.0 * np.pi * t / period_t)
    return {"t": t, "kx": kx, "ky": ky, "T": tension}


def _same(a: np.ndarray, b: np.ndarray, rtol: float = 1e-9) -> None:
    """Equal to ``rtol`` of the largest value (absolute where all are zero)."""
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-300)
    np.testing.assert_allclose(a, b, rtol=0.0, atol=rtol * scale)


def _substep_rtol(model: str, halved: Any, base: Any, layer: str) -> float:
    """Tolerance of a relation that holds exactly for the continuous equations.

    Direction-tied: round-off, 1e-9 of the largest damage. Distributed: twice the
    change of the largest damage when the substep is halved, and at least 1e-7.
    The floor follows from the solver, which treats a helix node within 1e-9 of
    its friction bound as on the bound: a round-off change of the path can move
    a node across that band, and the damage, a power of up to six of the stress,
    carries it at about 1e-8."""
    if model != "distributed":
        return 1e-9
    damage = base.D_bulk_per_wire[layer]
    change = float(np.max(np.abs(halved.D_bulk_per_wire[layer] - damage)))
    return max(1e-7, 2.0 * change / float(np.max(damage)))


# --- fatigue -----------------------------------------------------------------


@settings(max_examples=_examples(12))
@given(
    cable=st.sampled_from(CABLES),
    model=st.sampled_from(FRICTION_MODELS),
    record=histories(),
    pitches=st.integers(1, 3),
    sign=st.sampled_from((1, -1)),
)
def test_rotation_by_whole_wire_pitches_shifts_the_wire_damage(
    cable: str, model: str, record: dict, pitches: int, sign: int
) -> None:
    """Rotating the curvature path by ``k`` wire pitches moves each wire's damage
    ``k`` wires on: the layer is invariant under that rotation.

    The direction-tied model holds this to round-off. The distributed model
    subdivides each sample step adaptively; the round-off of the rotated input can
    change a substep count, so there the shift holds within the substep
    discretisation error, estimated from the same record with half the increment.
    """
    data = _cable(cable)

    def run(
        kx: np.ndarray, ky: np.ndarray, increment: float = DEFAULT_MAX_INCREMENT
    ) -> Any:
        return _quiet(
            cx.compute_fatigue,
            data,
            kx,
            ky,
            tension_N=record["T"],
            friction_model=model,
            distributed_max_increment=increment,
        )

    base = run(record["kx"], record["ky"])
    halved = (
        run(record["kx"], record["ky"], DEFAULT_MAX_INCREMENT / 2.0)
        if model == "distributed"
        else base
    )
    for layer, damage in base.D_bulk_per_wire.items():
        rtol = _substep_rtol(model, halved, base, layer)
        angle = sign * pitches * 2.0 * math.pi / damage.size
        c, s = math.cos(angle), math.sin(angle)
        rotated = run(
            c * record["kx"] - s * record["ky"], s * record["kx"] + c * record["ky"]
        )
        _same(
            rotated.D_bulk_per_wire[layer], np.roll(damage, sign * pitches), rtol=rtol
        )


@settings(max_examples=_examples(12))
@given(
    cable=st.sampled_from(CABLES),
    model=st.sampled_from(FRICTION_MODELS),
    record=histories(planar=True, constant_tension=True),
    inserts=st.lists(
        st.tuples(st.integers(0, N_SAMPLES - 2), st.floats(0.05, 0.95)),
        min_size=1,
        max_size=40,
    ),
)
def test_samples_inserted_on_a_planar_constant_tension_path_change_nothing(
    cable: str, model: str, record: dict, inserts: list[tuple[int, float]]
) -> None:
    """The friction laws are rate-independent: a sample inserted on a straight
    stretch of a planar path at constant tension leaves the damage unchanged.

    The direction-tied model holds this to round-off. An inserted sample moves the
    substep boundaries of the distributed model, so there it holds within the
    substep discretisation error (as for the rotation). On a biaxial path or with
    a varying tension the damage depends on the sample spacing and converges as
    the record is refined (``doc/verification.md``)."""
    data = _cable(cable)
    t = record["t"]
    extra = np.array([t[i] + f * (t[i + 1] - t[i]) for i, f in inserts])
    fine = np.unique(np.concatenate([t, extra]))

    def run(times: np.ndarray, increment: float = DEFAULT_MAX_INCREMENT) -> Any:
        return _quiet(
            cx.compute_fatigue,
            data,
            np.interp(times, t, record["kx"]),
            np.interp(times, t, record["ky"]),
            tension_N=np.interp(times, t, record["T"]),
            friction_model=model,
            distributed_max_increment=increment,
        )

    base, refined = run(t), run(fine)
    halved = run(t, DEFAULT_MAX_INCREMENT / 2.0) if model == "distributed" else base
    for layer, damage in base.D_bulk_per_wire.items():
        _same(
            refined.D_bulk_per_wire[layer],
            damage,
            rtol=_substep_rtol(model, halved, base, layer),
        )


@settings(max_examples=_examples(12))
@given(
    cable=st.sampled_from(CABLES),
    record=histories(constant_tension=True),
    scale=st.floats(0.25, 4.0),
    slope=st.floats(3.0, 6.0),
)
def test_without_friction_damage_scales_with_the_curve_slope(
    cable: str, record: dict, scale: float, slope: float
) -> None:
    """Without friction the bending stress is linear in curvature, so at constant
    tension (no mean-stress correction, the default) scaling the curvature by
    ``s`` on a single-slope S-N curve scales the damage by ``s**m``."""
    data = _cable(cable)
    curve = SNcurve(
        name="metamorphic_single_slope",
        stress_unit="MPa",
        m1=slope,
        log_C1=13.0,
        reference="synthetic single-slope curve of this test",
    )
    probe = _quiet(
        cx.compute_fatigue, data, record["kx"], record["ky"], tension_N=record["T"]
    )
    curves = dict.fromkeys(probe.D_bulk_per_wire, curve)

    def run(factor: float) -> Any:
        return _quiet(
            cx.compute_fatigue,
            data,
            factor * record["kx"],
            factor * record["ky"],
            tension_N=record["T"],
            mu=0.0,
            sn_curves=curves,
        )

    base, scaled = run(1.0), run(scale)
    for layer, damage in base.D_bulk_per_wire.items():
        _same(scaled.D_bulk_per_wire[layer], damage * scale**slope)


@settings(max_examples=_examples(12))
@given(
    cable=st.sampled_from(CABLES),
    model=st.sampled_from(FRICTION_MODELS),
    record=histories(),
    picks=st.lists(st.integers(0, 359), min_size=1, max_size=6, unique=True),
)
def test_selected_wires_equal_their_rows_of_the_full_evaluation(
    cable: str, model: str, record: dict, picks: list[int]
) -> None:
    """Evaluating chosen wires gives the same damage as extracting their rows."""
    data = _cable(cable)
    kwargs = {"tension_N": record["T"], "friction_model": model}
    full = _quiet(cx.compute_fatigue, data, record["kx"], record["ky"], **kwargs)
    part = _quiet(
        cx.compute_fatigue,
        data,
        record["kx"],
        record["ky"],
        wire_positions=[float(p) for p in picks],
        **kwargs,
    )
    for layer, damage in part.D_bulk_per_wire.items():
        np.testing.assert_array_equal(
            damage, full.D_bulk_per_wire[layer][part.wire_index[layer]]
        )


@settings(max_examples=_examples(5))
@given(cable=st.sampled_from(CABLES), record=histories(), t_ref=st.floats(5.0, 35.0))
def test_every_layer_at_the_reference_temperature_is_the_unheated_result(
    cable: str, record: dict, t_ref: float
) -> None:
    """With every layer at the stress-free temperature, held over several time
    nodes, there is no thermal strain: the damage is, bit for bit, that of the
    unenergised analysis with the solved contact model (the model a thermal input
    selects). The temperature-dependent moduli are switched off for a drawn
    reference (a modulus law away from 20 deg C changes the moduli);
    ``isothermal`` keeps them on at the laboratory reference."""
    data = _cable(cable)
    cold = _quiet(
        cx.compute_fatigue,
        data,
        record["kx"],
        record["ky"],
        tension_N=record["T"],
        contact_model="solved",
    )
    kwargs = {"tension_N": record["T"], "time_s": record["t"]}
    held = ThermalHistory.uniform(
        data,
        [0.0, DURATION_S / 2.0, DURATION_S],
        t_ref,
        T_ref_C=t_ref,
        temperature_dependent_modulus=False,
    )
    warm = _quiet(
        cx.compute_fatigue, data, record["kx"], record["ky"], thermal=held, **kwargs
    )
    reference = _quiet(
        cx.compute_fatigue,
        data,
        record["kx"],
        record["ky"],
        thermal=ThermalHistory.isothermal(data),
        **kwargs,
    )
    for layer, damage in cold.D_bulk_per_wire.items():
        np.testing.assert_array_equal(warm.D_bulk_per_wire[layer], damage)
        np.testing.assert_array_equal(reference.D_bulk_per_wire[layer], damage)


# --- long-term sum -----------------------------------------------------------


@settings(max_examples=_examples(15))
@given(
    first=histories(),
    second=histories(),
    probability=st.floats(0.05, 0.95),
    split=st.floats(0.05, 0.95),
)
def test_splitting_a_sea_state_into_two_weighted_copies_keeps_the_annual_damage(
    first: dict, second: dict, probability: float, split: float
) -> None:
    """A sea state given twice with probabilities ``f p`` and ``(1 - f) p`` is the
    same exposure as the sea state once with ``p``; the order of the cases does
    not matter."""
    data = _cable("single_core")
    a = _quiet(cx.compute_fatigue, data, first["kx"], first["ky"], tension_N=first["T"])
    b = _quiet(
        cx.compute_fatigue, data, second["kx"], second["ky"], tension_N=second["T"]
    )

    def case(name: str, result: Any, p: float) -> FatigueLoadCase:
        return FatigueLoadCase(name, result, DURATION_S, p, "metamorphic")

    once = compute_long_term_fatigue(
        [case("a", a, probability), case("b", b, 1.0 - probability)],
        exposure_years=25.0,
    )
    split_cases = [
        case("b", b, 1.0 - probability),
        case("a2", a, (1.0 - split) * probability),
        case("a1", a, split * probability),
    ]
    twice = compute_long_term_fatigue(split_cases, exposure_years=25.0)
    assert twice.annual_damage == pytest.approx(once.annual_damage, rel=1e-12)
    for layer, field in once.annual_damage_per_fibre.items():
        _same(twice.annual_damage_per_fibre[layer], field, rtol=1e-12)


# --- capacity envelope -------------------------------------------------------

_GRID = np.array([-300e3, -100e3, 0.0, 200e3, 600e3])
_CURVATURES = np.array([0.0, 0.02, 0.1, 0.3, 0.6])


def _utilisation_at(envelope: Any, tension: float) -> np.ndarray:
    return envelope.utilisation(
        np.full(_CURVATURES.size, tension), _CURVATURES, out_of_range="clamp"
    )[0]


@settings(max_examples=_examples(6))
@given(
    cable=st.sampled_from(CABLES),
    extra=st.lists(st.floats(-290e3, 590e3), min_size=1, max_size=4, unique=True),
)
def test_a_refined_tension_grid_keeps_every_original_grid_value(
    cable: str, extra: list[float]
) -> None:
    """Grid points added to a capacity envelope leave the utilisation at the
    original grid tensions unchanged."""
    data = _cable(cable)
    added = [x for x in extra if np.min(np.abs(_GRID - x)) > 1e3]
    if not added:
        return
    coarse = _quiet(build_capacity_envelope, data, _GRID)
    fine = _quiet(
        build_capacity_envelope, data, np.sort(np.concatenate([_GRID, added]))
    )
    for tension in _GRID:
        _same(
            _utilisation_at(fine, tension), _utilisation_at(coarse, tension), rtol=1e-12
        )


@settings(max_examples=_examples(6))
@given(
    cable=st.sampled_from(CABLES),
    beyond=st.floats(1e3, 1e6),
    above=st.booleans(),
)
def test_a_clamped_tension_beyond_the_grid_is_the_grid_edge(
    cable: str, beyond: float, above: bool
) -> None:
    """With ``out_of_range="clamp"`` a tension beyond the envelope grid takes
    the utilisation of the nearest grid end, and is counted as outside."""
    envelope = _quiet(build_capacity_envelope, _cable(cable), _GRID)
    edge = _GRID[-1] if above else _GRID[0]
    tension = edge + beyond if above else edge - beyond
    n = _CURVATURES.size
    at_edge = envelope.utilisation(np.full(n, edge), _CURVATURES)
    clamped = envelope.utilisation(
        np.full(n, tension), _CURVATURES, out_of_range="clamp"
    )
    np.testing.assert_array_equal(clamped[0], at_edge[0])
    np.testing.assert_array_equal(clamped[1], at_edge[1])
    assert clamped[2]["outside_tension_grid"] == n
    assert at_edge[2]["outside_tension_grid"] == 0


@settings(max_examples=_examples(6))
@given(
    cable=st.sampled_from(CABLES),
    annulus=st.sampled_from(("flooded", "sealed")),
    pressure=st.floats(0.0, 10e6),
)
def test_true_tension_with_its_thrust_is_the_effective_tension(
    cable: str, annulus: str, pressure: float
) -> None:
    """A grid of true tension ``T`` at external pressure ``p`` is the grid of
    effective tension ``T + p A_o``."""
    data = _cable(cable)
    thrust = pressure * math.pi * _outer_radius(data) ** 2
    as_true = _quiet(
        build_capacity_envelope,
        data,
        _GRID,
        tension_kind="true",
        annulus=annulus,
        p_ext_Pa=pressure,
    )
    as_effective = _quiet(
        build_capacity_envelope,
        data,
        _GRID + thrust,
        annulus=annulus,
        p_ext_Pa=pressure,
    )
    for tension in _GRID:
        _same(
            _utilisation_at(as_true, tension),
            _utilisation_at(as_effective, tension + thrust),
            rtol=1e-12,
        )
