# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""The distributed friction model at a contact pressure near zero.

The model scales the record by the slip-onset curvature, which is proportional
to the reference contact pressure, and subdivides every sample step in units of
it. An unclamped layer at zero tension returns a contact pressure of round-off
size (about 1e-9 Pa); scaled by it, a record of a few samples would take some
1e17 substeps. A reference pressure at round-off now counts as zero (no
friction, as an exact zero and the direction-tied law), a record that would
take more substeps than its budget (``MAX_SUBSTEPS_PER_SAMPLE`` per sample, at
least ``MIN_SUBSTEP_BUDGET``) is refused, and ``friction_model="auto"`` keeps
the direction-tied law for such a layer.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import replace

import numpy as np
import pytest

import cablexsec as cx
from cablexsec.analysis.fatigue import compute_fatigue
from cablexsec.cable_adapters import cable_to_fatigue_layers
from cablexsec.exceptions import CableInputError
from cablexsec.mechanics.distributed_friction import (
    MAX_SUBSTEPS_PER_SAMPLE,
    MIN_SUBSTEP_BUDGET,
    PRESSURE_ROUNDOFF_FRACTION,
    distributed_friction_history,
    distributed_substep_budget,
    distributed_substep_count,
)
from cablexsec.mechanics.papailiou import slip_onset_curvature
from cablexsec.provenance import FrictionModelFallbackWarning


@pytest.fixture(scope="module")
def inner():
    cable = cx.load_cable(cx.iea_task49_66kv_yaml_path(), geometry_override=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cable_to_fatigue_layers(cable, contact_tension_N=100e3)[0]


def _rotation(radius: float, n: int = 48) -> tuple[np.ndarray, np.ndarray]:
    th = np.linspace(0.0, 2.0 * math.pi, n)
    return radius * np.cos(th), radius * np.sin(th)


def _unclamped(layer):
    return replace(layer, spec=replace(layer.spec, contact_pressure_Pa=0.0))


@pytest.mark.analytical_sanity
def test_roundoff_pressure_is_zero_pressure(inner):
    spec = _unclamped(inner).spec
    kx, ky = _rotation(2.0 * slip_onset_curvature(inner.spec))
    floor = PRESSURE_ROUNDOFF_FRACTION * spec.E_wire_Pa
    exact = distributed_friction_history(
        spec, kx, ky, contact_pressure_Pa=np.zeros(kx.size)
    )
    for level in (5.3e-10, floor):
        start = time.perf_counter()
        roundoff = distributed_friction_history(
            spec, kx, ky, contact_pressure_Pa=np.full(kx.size, level)
        )
        assert time.perf_counter() - start < 5.0
        assert not np.any(roundoff.stress_Pa)
        assert np.array_equal(roundoff.stress_Pa, exact.stress_Pa)
        assert roundoff.parameters["reference_pressure_Pa"] == 0.0
        assert roundoff.parameters["substeps"] == 0
        assert (
            distributed_substep_count(
                spec, kx, ky, contact_pressure_Pa=np.full(kx.size, level)
            )
            == 0
        )


@pytest.mark.analytical_sanity
def test_substep_count_is_the_kernel_count(inner):
    on = slip_onset_curvature(inner.spec)
    kx, ky = _rotation(3.0 * on, 60)
    for increment in (0.1, 0.5, math.inf):
        history = distributed_friction_history(
            inner.spec, kx, ky, max_increment=increment
        )
        assert history.parameters["substeps"] == distributed_substep_count(
            inner.spec, kx, ky, max_increment=increment
        )


@pytest.mark.analytical_sanity
def test_tiny_pressure_is_refused_not_solved(inner):
    spec = _unclamped(inner).spec
    kx, ky = _rotation(2.0 * slip_onset_curvature(inner.spec))
    # Real but tiny (above the round-off floor): the slip onset is about 1e-7
    # of the clamped layer's, far below the record's curvature steps.
    tiny = np.full(kx.size, 1.0e-7 * inner.spec.contact_pressure_Pa)
    count = distributed_substep_count(spec, kx, ky, contact_pressure_Pa=tiny)
    assert count > distributed_substep_budget(kx.size)
    start = time.perf_counter()
    with pytest.raises(CableInputError, match="slip-onset curvature"):
        distributed_friction_history(spec, kx, ky, contact_pressure_Pa=tiny)
    assert time.perf_counter() - start < 5.0


@pytest.mark.analytical_sanity
def test_a_coarse_record_within_the_budget_floor_is_solved(inner):
    """Few samples with large steps (a rig-test load path) may take more than
    MAX_SUBSTEPS_PER_SAMPLE per sample; the floor of the budget admits them."""
    on = slip_onset_curvature(inner.spec)
    kx = np.array([0.0, 1500.0 * on, -1500.0 * on])
    ky = np.array([0.0, 300.0 * on, 0.0])
    count = distributed_substep_count(inner.spec, kx, ky)
    assert MAX_SUBSTEPS_PER_SAMPLE * kx.size < count <= MIN_SUBSTEP_BUDGET
    assert distributed_substep_budget(kx.size) == MIN_SUBSTEP_BUDGET
    history = distributed_friction_history(inner.spec, kx, ky)
    assert history.parameters["substeps"] == count
    assert np.isfinite(history.stress_Pa).all() and np.any(history.stress_Pa)


@pytest.mark.analytical_sanity
def test_auto_keeps_the_direction_tied_law_at_tiny_pressure(inner):
    layer = _unclamped(inner)
    kx, ky = _rotation(2.0 * slip_onset_curvature(inner.spec))
    tiny = {layer.name: np.full(kx.size, 1.0e-7 * inner.spec.contact_pressure_Pa)}
    with pytest.warns(FrictionModelFallbackWarning, match="slip-onset curvature"):
        auto = compute_fatigue(
            [layer], kx, ky, contact_pressure_Pa=tiny, friction_model="auto"
        )
    explicit = compute_fatigue(
        [layer], kx, ky, contact_pressure_Pa=tiny, friction_model="direction_tied"
    )
    for name, damage in explicit.D_total_per_wire.items():
        assert np.array_equal(auto.D_total_per_wire[name], damage)
    assert "inner_armour: direction_tied" in auto.provenance.method
    with pytest.raises(CableInputError, match="slip-onset curvature"):
        compute_fatigue(
            [layer], kx, ky, contact_pressure_Pa=tiny, friction_model="distributed"
        )


@pytest.mark.analytical_sanity
def test_unclamped_cable_at_zero_tension_completes():
    """The case that hung: the 66 kV template (no manufacturing clamping) at
    zero tension under the solved contact model, biaxial curvature."""
    cable = cx.load_cable(cx.iea_task49_66kv_yaml_path(), geometry_override=None)
    t = np.arange(50, dtype=float)
    rng = np.random.default_rng(7)
    kx = 0.004 * np.sin(2 * np.pi * t / 10) + 4e-4 * rng.standard_normal(t.size)
    ky = 0.002 * np.sin(2 * np.pi * t / 13 + 0.4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        start = time.perf_counter()
        auto = cx.compute_fatigue(
            cable, kx, ky, contact_model="solved", friction_model="auto"
        )
        assert time.perf_counter() - start < 60.0
        tied = cx.compute_fatigue(
            cable, kx, ky, contact_model="solved", friction_model="direction_tied"
        )
    for name, damage in tied.D_total_per_wire.items():
        assert np.allclose(auto.D_total_per_wire[name], damage, rtol=1e-9, atol=0.0)
