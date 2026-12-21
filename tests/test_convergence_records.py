# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""Convergence records of the armour damage (``doc/verification.md``).

Sample spacing, circumferential fibres and distributed helix nodes.

The friction state is updated at the samples of the record, each step a straight
segment in curvature and tension. On a planar path at constant tension that is
exact (``test_metamorphic.py``). On a biaxial path, or with a varying tension, the
curvature direction and the friction capacity change within a step, so the damage
depends on the sample spacing. These tests refine one record by linear
interpolation and gate the convergence: with 16 times the samples the governing
damage is within 1 % of that with 64 times.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import cablexsec as cx

SAMPLES = 300
DURATION_S = 60.0
FACTORS = (1, 16, 64)


def _load(cable_name: str) -> object:
    path = (
        cx.inter_array_single_core_yaml_path()
        if cable_name == "single_core"
        else cx.inter_array_three_core_yaml_path()
    )
    return cx.load_cable(path)


def _wire_counts(cable: object) -> dict[str, int]:
    """Wire count of every armour layer assessed by ``compute_fatigue``."""
    t = np.zeros(4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = cx.compute_fatigue(cable, t, t, tension_N=np.full(4, 100e3))
    return {name: d.size for name, d in result.D_bulk_per_wire.items()}


def _governing_damage(
    cable: object, model: str, constant_tension: bool, factor: int
) -> float:
    t = np.linspace(0.0, DURATION_S, SAMPLES)
    # Periods of 10 s and 7 s: 50 and 35 samples per cycle before refinement.
    kx = 0.03 * np.sin(2.0 * np.pi * t / 10.0) + 0.005
    ky = 0.02 * np.cos(2.0 * np.pi * t / 7.0)
    tension = 150e3 + (0.0 if constant_tension else 40e3) * np.sin(
        2.0 * np.pi * t / 9.0
    )
    fine = np.linspace(0.0, DURATION_S, factor * (SAMPLES - 1) + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = cx.compute_fatigue(
            cable,
            np.interp(fine, t, kx),
            np.interp(fine, t, ky),
            tension_N=np.interp(fine, t, tension),
            friction_model=model,
        )
    return max(float(np.max(d)) for d in result.D_bulk_per_wire.values())


@pytest.mark.parametrize("model", ["direction_tied", "distributed"])
@pytest.mark.parametrize(
    "constant_tension", [True, False], ids=["tension_constant", "tension_varies"]
)
@pytest.mark.parametrize("cable_name", ["single_core", "three_core"])
def test_biaxial_damage_converges_as_the_record_is_refined(
    cable_name: str, constant_tension: bool, model: str
) -> None:
    cable = _load(cable_name)
    coarse, refined, reference = (
        _governing_damage(cable, model, constant_tension, f) for f in FACTORS
    )
    assert abs(refined / reference - 1.0) < 0.01
    # The record as sampled differs by more: the dependence is real, not round-off.
    assert abs(coarse / reference - 1.0) > abs(refined / reference - 1.0)


def _record_damage(cable: object, **kwargs: object) -> float:
    t = np.linspace(0.0, DURATION_S, SAMPLES)
    kx = 0.03 * np.sin(2.0 * np.pi * t / 10.0) + 0.005
    ky = 0.02 * np.cos(2.0 * np.pi * t / 7.0)
    tension = 150e3 + 40e3 * np.sin(2.0 * np.pi * t / 9.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = cx.compute_fatigue(cable, kx, ky, tension_N=tension, **kwargs)
    return max(float(np.max(d)) for d in result.D_bulk_per_wire.values())


@pytest.mark.parametrize("model", ["direction_tied", "distributed"])
@pytest.mark.parametrize("cable_name", ["single_core", "three_core"])
def test_default_fibre_count_is_converged(cable_name: str, model: str) -> None:
    """32 fibres around each wire (the default) against 256: within 0.2 %."""
    cable = _load(cable_name)
    default = _record_damage(cable, friction_model=model)
    fine = _record_damage(cable, friction_model=model, n_fibres=256)
    assert abs(default / fine - 1.0) < 2e-3


@pytest.mark.parametrize("cable_name", ["single_core", "three_core"])
def test_default_helix_nodes_are_converged(cable_name: str) -> None:
    """Four distributed helix nodes per wire (the default) against 32: 0.2 %."""
    cable = _load(cable_name)
    layers = _wire_counts(cable)
    default = _record_damage(cable, friction_model="distributed")
    fine = _record_damage(
        cable,
        friction_model="distributed",
        distributed_nodes_per_pitch={name: 32 * n for name, n in layers.items()},
    )
    assert abs(default / fine - 1.0) < 2e-3
