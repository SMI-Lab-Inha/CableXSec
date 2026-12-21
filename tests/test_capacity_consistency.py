# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""Capacity envelope consistency: grid points, grid refinement, tension kinds."""

from __future__ import annotations

import math

import numpy as np
import pytest

import cablexsec as cx
from cablexsec.analysis.capacity_check import (
    _interp_rows,
    build_capacity_envelope,
    check_capacity,
)
from cablexsec.analysis.compression import _outer_radius
from cablexsec.exceptions import CableInputError

pytestmark = pytest.mark.analytical_sanity

T2 = np.array([0.0, 1.0])


@pytest.fixture(scope="module")
def three_core():
    return cx.load_cable(cx.inter_array_three_core_yaml_path())


def test_every_grid_value_is_recovered_exactly() -> None:
    grid = np.array([-3.0, -2.0, -1.0, 0.0])
    rows = np.array(
        [
            [1.0, 2.0, np.inf, np.inf],
            [np.inf, 0.5, 0.25, np.inf],
            [0.0, 0.0, np.inf, 3.0],
        ]
    )
    for hold in (False, True):
        values, _ = _interp_rows(grid, grid, rows, "raise", hold_finite=hold)
        np.testing.assert_array_equal(values, rows)


def test_one_infinite_end_holds_the_finite_curvature_limit() -> None:
    grid = np.array([-2.0, -1.0, 0.0])
    rows = np.array([[1.0, 2.0, np.inf], [np.inf, 4.0, 6.0]])
    x = np.array([-1.5, -0.5])
    spread, _ = _interp_rows(x, grid, rows, "raise")
    held, _ = _interp_rows(x, grid, rows, "raise", hold_finite=True)
    np.testing.assert_array_equal(spread, [[1.5, np.inf], [np.inf, 5.0]])
    np.testing.assert_array_equal(held, [[1.5, 2.0], [4.0, 5.0]])


def test_lateral_buckling_survives_a_coarse_grid(three_core) -> None:
    # A compression grid point next to a tension point without first slip
    # (infinite) must keep its own slip curvature: refining the grid between
    # them must not change the utilisation at the shared grid point.
    tension = [-200e3, -200e3]
    kappa = [3.7045e-4, 3.7045e-4]
    coarse = build_capacity_envelope(three_core, [-600e3, -200e3, 0.0])
    fine = build_capacity_envelope(three_core, [-600e3, -200e3, -100e3, 0.0])
    assert math.isinf(coarse.first_slip_curvature_1_m[-1])
    r_coarse = check_capacity(coarse, T2, tension, kappa)
    r_fine = check_capacity(fine, T2, tension, kappa)
    assert r_coarse.governing_at_max == r_fine.governing_at_max == "lateral_buckling"
    assert r_coarse.max_utilisation == pytest.approx(r_fine.max_utilisation, rel=1e-12)
    assert r_coarse.max_utilisation > 1.0


def test_grid_refinement_keeps_every_shared_grid_point(three_core) -> None:
    coarse_grid = np.array([-600e3, -200e3, 0.0, 200e3])
    fine_grid = np.array([-600e3, -400e3, -200e3, -100e3, 0.0, 100e3, 200e3])
    coarse = build_capacity_envelope(three_core, coarse_grid)
    fine = build_capacity_envelope(three_core, fine_grid)
    kappa = np.array([0.0, 1.0e-4, 3.7e-4, 1.0e-3, 5.0e-3, 2.0e-2])
    for t in coarse_grid:
        tension = np.full(kappa.size, t)
        u_c, g_c, _ = coarse.utilisation(tension, kappa)
        u_f, g_f, _ = fine.utilisation(tension, kappa)
        np.testing.assert_allclose(u_c, u_f, rtol=1e-12, atol=1e-15)
        np.testing.assert_array_equal(g_c, g_f)


@pytest.mark.parametrize("kind", ["true", "material"])
@pytest.mark.parametrize("annulus", ["sealed", "flooded"])
def test_true_and_effective_tension_give_one_result(three_core, kind, annulus) -> None:
    p_ext = 5.0e6
    thrust = p_ext * math.pi * _outer_radius(three_core) ** 2
    true_grid = np.array([0.0, 100e3, 200e3, 300e3, 400e3])
    effective = build_capacity_envelope(
        three_core, true_grid + thrust, annulus=annulus, p_ext_Pa=p_ext
    )
    wall = build_capacity_envelope(
        three_core, true_grid, tension_kind=kind, annulus=annulus, p_ext_Pa=p_ext
    )
    np.testing.assert_allclose(
        wall.kappa_capacity_1_m, effective.kappa_capacity_1_m, rtol=1e-12
    )
    for t_true in (50e3, 200e3, 350e3):
        r_e = check_capacity(effective, T2, [t_true + thrust] * 2, [0.07, 0.07])
        r_w = check_capacity(wall, T2, [t_true] * 2, [0.07, 0.07], tension_kind=kind)
        assert r_w.max_utilisation == pytest.approx(r_e.max_utilisation, rel=1e-12)
        assert r_w.governing_at_max == r_e.governing_at_max


def test_sealed_effective_tension_still_removes_the_thrust_once(three_core) -> None:
    p_ext = 5.0e6
    thrust = p_ext * math.pi * _outer_radius(three_core) ** 2
    env = build_capacity_envelope(
        three_core, [200e3 + thrust], annulus="sealed", p_ext_Pa=p_ext
    )
    flooded_true = build_capacity_envelope(three_core, [200e3])
    np.testing.assert_allclose(
        env.kappa_capacity_1_m, flooded_true.kappa_capacity_1_m, rtol=1e-12
    )


def test_unknown_tension_kind_is_refused(three_core) -> None:
    with pytest.raises(CableInputError, match="tension_kind"):
        build_capacity_envelope(three_core, [0.0], tension_kind="wall")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"out_of_range": "rasie"}, "out_of_range"),
        ({"mbr_m": -1.0, "mbr_source": "s"}, "mbr_m"),
        ({"mbr_m": 0.0, "mbr_source": "s"}, "mbr_m"),
        ({"mbr_m": float("nan"), "mbr_source": "s"}, "mbr_m"),
        ({"mbr_m": True, "mbr_source": "s"}, "mbr_m"),
        ({"blocks": 100}, "two samples or more"),
        ({"blocks": 2, "extreme_duration_s": -5.0}, "extreme_duration_s"),
        ({"blocks": 2, "extreme_duration_s": float("inf")}, "extreme_duration_s"),
        ({"blocks": 2, "extreme_duration_s": 0.5}, "shorter than one block"),
    ],
)
def test_history_inputs_are_refused_before_calculation(kwargs, match) -> None:
    env = cx.analysis.capacity_check.CapacityEnvelope.from_points(
        [0.0, 1.0e5], [0.5, 0.4], source="synthetic test curve"
    )
    time = np.linspace(0.0, 10.0, 11)
    kappa = 0.1 + 0.05 * np.sin(time)
    with pytest.raises(CableInputError, match=match):
        check_capacity(env, time, np.full(time.size, 5e4), kappa, **kwargs)


def test_out_of_range_is_checked_by_the_envelope_too() -> None:
    env = cx.analysis.capacity_check.CapacityEnvelope.from_points(
        [0.0, 1.0e5], [0.5, 0.4], source="synthetic test curve"
    )
    with pytest.raises(CableInputError, match="out_of_range"):
        env.utilisation([5e4], [0.1], out_of_range="clmap")  # type: ignore[arg-type]
