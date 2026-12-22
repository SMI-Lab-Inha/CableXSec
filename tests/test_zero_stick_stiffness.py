# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""A layer with no stick stiffness (xi = 0) and the range of xi.

``xi = 0`` is a legal interface (the slider of a straight bonded face): it
carries no friction stress and never slips. The compiled paths must give the
reference paths' answer, zero, instead of dividing by the stiffness.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

from cablexsec.exceptions import CableInputError
from cablexsec.mechanics.distributed_friction import distributed_friction_history
from cablexsec.mechanics.fast_slip import wire_friction_stress
from cablexsec.mechanics.mkappa import (
    HelicalLayerSpec,
    compute_mkappa_loop,
    energy_closure,
)
from cablexsec.mechanics.papailiou import wire_slip_history
from cablexsec.mechanics.progressive_friction import (
    progressive_wire_friction_stress,
    progressive_wire_history,
)


def _spec(xi: object = 0.3) -> HelicalLayerSpec:
    phi = 2 * np.pi * np.arange(12) / 12
    return HelicalLayerSpec(
        n_wires=12,
        r_helix_m=0.05,
        lay_angle_rad=0.4,
        E_wire_Pa=2.0e11,
        A_wire_m2=2.0e-5,
        xi=xi,  # type: ignore[arg-type]
        mu=0.2,
        F_n_axi_N=0.0,
        shape_g=1.0 + 0.3 * np.cos(phi),
        contact_pressure_Pa=2.0e6,
    )


def _history() -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 10.0, 400)
    return 0.02 * np.sin(t), 0.01 * np.cos(0.7 * t)


@pytest.mark.parametrize("xi", [-0.2, float("nan"), float("inf"), "0.5", None, True])
def test_xi_must_be_a_finite_nonnegative_number(xi):
    with pytest.raises(CableInputError, match="finite number >= 0"):
        _spec(xi)


def test_numpy_and_integer_xi_are_accepted():
    assert _spec(np.float64(0.5)).xi == 0.5
    assert _spec(1).k_f > 0.0
    assert _spec(0.0).k_f == 0.0


def test_zero_stick_stiffness_carries_no_friction_stress_on_every_path():
    """Fast and reference paths agree at xi = 0: zero stress, no warning."""
    spec = _spec(0.0)
    kx, ky = _history()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        results = {
            "reference": wire_slip_history(spec, kx, ky).stress_Pa,
            "fast": wire_friction_stress(spec, kx, ky),
            "progressive reference": progressive_wire_history(spec, kx, ky).stress_Pa,
            "progressive fast": progressive_wire_friction_stress(spec, kx, ky),
            "distributed": distributed_friction_history(spec, kx, ky).stress_Pa,
        }
    for name, stress in results.items():
        assert np.shape(stress) == (12, kx.size), name
        np.testing.assert_array_equal(stress, 0.0, err_msg=name)


def test_a_small_positive_xi_still_runs_the_kernels():
    """The zero branch is only for k_f = 0: a tiny xi takes the kernels and
    agrees with the reference."""
    spec = dataclasses.replace(_spec(), xi=1.0e-6)
    kx, ky = _history()
    ref = wire_slip_history(spec, kx, ky).stress_Pa
    fast = wire_friction_stress(spec, kx, ky)
    scale = max(float(np.abs(ref).max()), 1.0)
    np.testing.assert_allclose(fast, ref, rtol=0.0, atol=1e-9 * scale)
    assert np.abs(fast).max() > 0.0


def test_a_zero_stiffness_layer_adds_nothing_to_the_population_loop():
    """compute_mkappa_loop and energy_closure: a xi = 0 layer adds no moment
    and no dissipation, and its wires count as stuck."""
    live = dataclasses.replace(_spec(), F_n_axi_N=200.0)
    dead = dataclasses.replace(live, xi=0.0)
    kappa = 0.05 * np.sin(np.linspace(0.0, 4.0 * np.pi, 801))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        alone = compute_mkappa_loop([live], kappa, EI_min_Nm2=10.0)
        both = compute_mkappa_loop([live, dead], kappa, EI_min_Nm2=10.0)
        only_dead = compute_mkappa_loop([dead], kappa, EI_min_Nm2=10.0)
        closure = energy_closure([live, dead], 0.05)
    np.testing.assert_array_equal(both.moment_Nm, alone.moment_Nm)
    assert both.W_diss_J_per_m == alone.W_diss_J_per_m > 0.0
    assert both.EI_max_Nm2 == alone.EI_max_Nm2
    np.testing.assert_allclose(both.slip_fraction, alone.slip_fraction / 2.0)
    np.testing.assert_array_equal(only_dead.moment_Nm, 10.0 * kappa)
    assert only_dead.W_diss_J_per_m == 0.0
    np.testing.assert_array_equal(only_dead.slip_fraction, 0.0)
    assert closure == energy_closure([live], 0.05) > 0.0
