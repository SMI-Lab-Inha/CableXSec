# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""CIGRE TB 880 (2022) Case studies 2 and 8 against ``compute_thermal``.

Rows TB880-C2 and TB880-C8 of the validation report (targets registered in
``doc/benchmarks.md`` before the first run). The cables are
``tests/data/tb880/case2_30kv.yaml`` (3x630 mm2 18/30 kV, lead sheaths,
galvanised steel wire armour) and ``case8_220kv.yaml`` (3x1000 mm2 220 kV, lead
sheaths, stainless steel wire armour), built from the TB 880 datasheets
(Figs 29 and 40) and the dimensions of its input tables. Reference values
are the brochure's printed results.

Each case is compared in two parts:

* the ladder and loss terms (gated): ``T1``, ``T3``, ``y_s`` and ``W_d`` on
  the datasheet geometry, within 0.5 %; ``y_p`` and ``lambda1'`` in the
  spacing TB 880 uses for them (cores touching, ``s`` = core diameter), with
  the factor 1.5 that TB 880 Guidance Point 25 puts on ``y_s + y_p`` under
  magnetic armour, within 0.5 % and 1 %. TB 880 takes the cores touching for
  ``s`` but the datasheet diameter over the assembled cores for ``x`` of the
  filler factor and for ``c`` of the armour loss; one core offset cannot give
  both, so ``T2`` is stated, not gated.
* the rating (stated): the current at a 90 degC conductor with TB 880's loss
  choices (``lambda1`` with the eddy loss times ``F``, ``lambda2``, the
  Guidance Point 25 factor, the datasheet resistance per metre of core times
  ``C_LL`` in Case 8) and with the IEC defaults of ``compute_thermal``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import cablexsec as cx
from cablexsec.cables.schema import CableData
from cablexsec.mechanics.thermal import ThermalResult, compute_thermal

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data" / "tb880"

#: Registered bands (doc/benchmarks.md, "CIGRE TB 880 Case studies 2 and 8").
BAND_LADDER = 0.005  # T1, T3, y_s, y_p, W_d: relative
BAND_LAMBDA1 = 0.01  # lambda1' in the TB 880 spacing: relative


@dataclass(frozen=True)
class Case:
    """A TB 880 case: inputs and the printed results used here."""

    key: str
    file: str
    current_amps: float
    area_m2: float
    T4: float
    spacing_m: float  # distance between conductor axes TB 880 uses (touching)
    armour_factor: float  # TB 880 GP 25 factor on y_s + y_p (1.5 magnetic armour)
    r20_ohm_m: float | None  # datasheet resistance as compute_thermal reads it
    T1: float
    T2: float
    T3: float
    y_s: float
    y_p: float
    lambda1_circ: float
    W_d: float
    lambda1: float
    lambda2: float


CASES = (
    # TB 880 Section 6: Tables 6-1 to 6-17, steps 6.2 to 6.11.
    Case(
        "C2",
        "case2_30kv.yaml",
        current_amps=838.3399739336,
        area_m2=630e-6,
        T4=0.3617633359,
        spacing_m=0.0621,
        armour_factor=1.5,
        r20_ohm_m=None,  # IEC 60228 Table 4 = datasheet 0.0283 ohm/km per cable
        T1=0.3578707848,
        T2=0.0779300464,
        T3=0.0376252079,
        y_s=0.0601241268,
        y_p=0.0511765348,
        lambda1_circ=0.1408854886,
        W_d=0.1316852157,
        lambda1=0.1628367815,
        lambda2=0.4206526837,
    ),
    # TB 880 Section 12: Tables 12-1 to 12-18; converged values of step 12.11.
    Case(
        "C8",
        "case8_220kv.yaml",
        current_amps=1134.8196615454,
        area_m2=1000e-6,
        T4=0.3107202651,
        spacing_m=0.1046,
        armour_factor=1.0,
        # 0.0176 ohm/km per metre of core, times C_LL = 1.0118110892 (GP 23).
        r20_ohm_m=0.0176e-3 * 1.0118110892,
        T1=0.48728714947,
        T2=0.02641373992,
        T3=0.03170182109,
        y_s=0.1444369104,
        y_p=0.05683893091,
        lambda1_circ=0.3584934634,
        W_d=0.96295182288,
        lambda1=0.4557096608,
        lambda2=0.0,
    ),
)


def _rel(value: float, ref: float) -> float:
    return (value - ref) / ref


def _touching(cable: CableData, spacing_m: float) -> CableData:
    """The cable with its cores touching at ``spacing_m`` between axes."""
    r_offset = spacing_m / math.sqrt(3.0)
    layers = tuple(
        layer.model_copy(update={"r_offset_m": r_offset})
        if layer.layer_type == "cylindrical_offset"
        else layer
        for layer in cable.layers
    )
    return cable.model_copy(update={"layers": layers})


def _thermal(
    case: Case, cable: CableData, current_A: float, **kw: object
) -> ThermalResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the 90 degC range guard near the rating
        return compute_thermal(
            cable,
            current_A,
            case.area_m2,
            T4_external_Km_W=case.T4,
            ambient_C=15.0,
            include_dielectric_loss=True,
            **kw,  # type: ignore[arg-type]
        )


def _rating(case: Case, cable: CableData, **kw: object) -> float:
    """Current at a 90 degC conductor (bisection to 1e-9 A)."""
    lo, hi = 0.25 * case.current_amps, 2.0 * case.current_amps
    while hi - lo > 1e-9:
        mid = 0.5 * (lo + hi)
        if _thermal(case, cable, mid, **kw).T_conductor_C > 90.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def evaluate(case: Case) -> dict[str, float | bool]:
    """Relative deviations of the ladder terms and the ratings of one case."""
    cable = cx.load_cable(DATA / case.file, geometry_override=None)
    base = _thermal(case, cable, case.current_amps)
    assert base.resistances is not None and base.losses is not None
    touch = _touching(cable, case.spacing_m)
    plain = _thermal(case, touch, case.current_amps)
    assert plain.losses is not None
    f = case.armour_factor
    tb_y = {"y_s": f * plain.losses["y_s"], "y_p": f * plain.losses["y_p"]}
    sheath = _thermal(
        case,
        touch,
        case.current_amps,
        conductor_resistance_20C_ohm_m=case.r20_ohm_m,
        **tb_y,
    )
    assert sheath.losses is not None
    out: dict[str, float | bool] = {
        "T1": _rel(base.resistances["T1_Km_W"], case.T1),
        "T2": _rel(base.resistances["T2_Km_W"], case.T2),
        "T3": _rel(base.resistances["T3_Km_W"], case.T3),
        "y_s": _rel(base.losses["y_s"], case.y_s),
        "W_d": _rel(base.losses["W_d_W_m"], case.W_d),
        "y_p": _rel(plain.losses["y_p"], case.y_p),
        "lambda1_circ": _rel(sheath.losses["lambda1"], case.lambda1_circ),
    }
    gated = ("T1", "T3", "y_s", "W_d", "y_p")
    out["pass"] = all(abs(float(out[k])) <= BAND_LADDER for k in gated) and (
        abs(float(out["lambda1_circ"])) <= BAND_LAMBDA1
    )
    tb_choices = {
        "y_s": f * base.losses["y_s"],
        "y_p": f * base.losses["y_p"],
        "lambda1": case.lambda1,
        "lambda2": case.lambda2,
        "conductor_resistance_20C_ohm_m": case.r20_ohm_m,
    }
    out["rating_tb_A"] = _rating(case, cable, **tb_choices)
    out["rating_iec_A"] = _rating(case, cable, lambda2=case.lambda2)
    return out


if __name__ == "__main__":
    for c in CASES:
        result = evaluate(c)
        print(
            c.key,
            {
                k: (
                    f"{v * 100:+.4f} %"
                    if k not in ("pass",) and abs(float(v)) < 1
                    else v
                )
                for k, v in result.items()
            },
        )
