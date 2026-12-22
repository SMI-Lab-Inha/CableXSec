# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""Conductor fatigue version 3 (gap CF3): the tension-bending gate cases.

Run as ``python validation/scripts/check_conductor_cf3.py`` with this
repository's ``validation/scripts`` on the import path (it reuses the sourced
300 mm^2 inputs of ``check_conductor_strand_slip``). Prints the predicted life
over the test geometric mean and the ring of first failure for the dry
tension-bending groups at both compaction levels (doc/benchmarks.md, "Conductor
fatigue version 3"). Every input is read from its public source; nothing is
fitted to the lives.

- 300 mm^2 (A1, A2): Nasution et al. (2014b) Sec. 2.1 and Table 2, as in
  ``check_conductor_strand_slip``; 30 kN, bending radii 3 and 6.5 m.
- 95 mm^2 (B1, B2): Nasution et al. (2013) Sec. 2.1: 1 + 6 + 12 wires of
  2.5 mm, both layers 220 mm pitch, contra-wound; 9.5 kN; radii 1.5 and 3 m;
  test geometric means 1.28e5 and 1.32e6 cycles (Table 2).
- Curve ``nasution_2013_copper_corrected``, SWT mean stress, the default
  ``CriticalDistanceSpec`` and the compaction factors of Jiang et al. (2022),
  Table 1 (inner rings 1.026 / 1.019, outer ring 1.202 / 1.129).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import replace

import check_conductor_strand_slip as check
import numpy as np

from cablexsec.analysis.conductor_fatigue import (
    CriticalDistanceSpec,
    assess_conductor_fatigue,
)
from cablexsec.materials.mean_stress import MeanStressSpec
from cablexsec.materials.sn_curves import get_sn_curve
from cablexsec.mechanics.strand_slip import ConductorRing

CURVE = "nasution_2013_copper_corrected"
COMPACTION = {"heavy": (1.026, 1.202), "light": (1.019, 1.129)}
D95, T95, PITCH95 = 2.5e-3, 9500.0, 0.220
LAYERS95 = ((6, -1.0), (12, 1.0))  # wires, lay sign (contra-wound)
TESTS95 = {1.5: 1.28e5, 3.0: 1.32e6}


def rings_95() -> tuple[ConductorRing, ...]:
    rings = [ConductorRing(1, D95, 0.0, 0.0)]
    for index, (n, sign) in enumerate(LAYERS95, start=1):
        rings.append(ConductorRing.from_pitch(n, D95, index * D95, PITCH95, sign))
    return tuple(rings)


def compacted(rings: tuple[ConductorRing, ...], level: str) -> tuple:
    inner, outer = COMPACTION[level]
    last = len(rings) - 1
    return tuple(
        ring if i == 0 else replace(ring, compaction_scf=outer if i == last else inner)
        for i, ring in enumerate(rings)
    )


def steady_life(rings, E_Pa: float, tension_N: float, radius_m: float):
    """Per-cycle life of the most damaged ring (cycles 4-5) and that ring."""
    damage = []
    for n in (3, 5):
        t = np.linspace(0.0, 2 * n * math.pi, 200 * n + 1)
        kappa = np.sin(t) / radius_m
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = assess_conductor_fatigue(
                rings,
                E_Pa,
                0.3,
                kappa,
                np.zeros_like(kappa),
                np.full_like(kappa, tension_N),
                sn_bulk=get_sn_curve(CURVE),
                swt_const=None,
                mu_wire=0.2,
                reference_tension_N=tension_N,
                mean_stress=MeanStressSpec(method="swt"),
                critical_distance=CriticalDistanceSpec(),
            )
        damage.append(result.D_total_per_ring)
    per_cycle = (damage[1] - damage[0]) / 2
    return 1.0 / float(per_cycle.max()), int(np.argmax(per_cycle))


def geometric_mean(values) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def cases() -> dict[str, tuple]:
    return {
        "A1": (check.nasution_rings(), check.NAS_E, check.NAS_T, 3.0,
               geometric_mean(check.NAS_TESTS[(3.0, 0.2)])),
        "A2": (check.nasution_rings(), check.NAS_E, check.NAS_T, 6.5,
               geometric_mean(check.NAS_TESTS[(6.5, 0.2)])),
        "B1": (rings_95(), check.NAS_E, T95, 1.5, TESTS95[1.5]),
        "B2": (rings_95(), check.NAS_E, T95, 3.0, TESTS95[3.0]),
    }  # fmt: skip


def main() -> None:
    for level in COMPACTION:
        lives = {}
        for name, (rings, E_Pa, tension, radius, test) in cases().items():
            life, ring = steady_life(compacted(rings, level), E_Pa, tension, radius)
            lives[name] = life
            print(
                f"{level:5s} {name}: life {life:.4g}, test {test:.4g}, "
                f"ratio x{life / test:.3f}, ring {ring}"
            )
        print(
            f"{level:5s} trends A2/A1 {lives['A2'] / lives['A1']:.3f} (3.6), "
            f"B2/B1 {lives['B2'] / lives['B1']:.3f} (10.3)"
        )


if __name__ == "__main__":
    main()
