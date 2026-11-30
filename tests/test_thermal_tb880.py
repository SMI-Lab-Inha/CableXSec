# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""CIGRE TB 880 (2022) Case studies 2 and 8 against ``compute_thermal``.

Rows TB880-C2 and TB880-C8 (doc/benchmarks.md, "CIGRE TB 880 Case studies 2
and 8"; validation/scripts/check_tb880.py). The ladder terms are compared with
the brochure's printed results; the registered bands are 0.5 % (T1, T3, y_s,
y_p, W_d) and 1 % (lambda1'). Same formulas and diameters agree to the printed
digits; W_d differs by TB 880's eps0 = 1e-9/(36 pi), +0.137 %.
"""

from __future__ import annotations

import math
import warnings

import check_tb880 as tb
import pytest

import cablexsec as cx
from cablexsec.mechanics.thermal import compute_thermal, iec_conductor_temperature

pytestmark = pytest.mark.independent_method

_CASES = {case.key: case for case in tb.CASES}


@pytest.fixture(scope="module", params=sorted(_CASES))
def evaluated(request):
    case = _CASES[request.param]
    return case, tb.evaluate(case)


def test_registered_bands(evaluated) -> None:
    _case, out = evaluated
    assert out["pass"]


def test_ladder_terms_to_the_printed_digits(evaluated) -> None:
    # Same formulas, diameters and resistivities: round-off of TB 880's 10 digits.
    _case, out = evaluated
    for key in ("T1", "T3", "y_s", "y_p"):
        assert abs(float(out[key])) < 1e-8, key
    assert abs(float(out["lambda1_circ"])) < 1e-5


def test_dielectric_loss_differs_by_the_eps0_of_tb880(evaluated) -> None:
    # TB 880 writes C = eps/(18 ln(D/d)) 1e-9, i.e. eps0 = 1e-9/(36 pi);
    # IEC 60287-1-1:2023 5.2 gives eps0 = 8.854e-12 F/m, as compute_thermal.
    _case, out = evaluated
    ratio = 8.854e-12 / (1e-9 / (36.0 * math.pi))
    assert 1.0 + float(out["W_d"]) == pytest.approx(ratio, rel=1e-9)


def test_stated_ratings_stay_where_recorded(evaluated) -> None:
    # Stated, not gated: regression bounds on the recorded ratings.
    case, out = evaluated
    tb_rating = float(out["rating_tb_A"]) / case.current_amps - 1.0
    iec_rating = float(out["rating_iec_A"]) / case.current_amps - 1.0
    if case.key == "C2":
        # T2 -5.1 %: the cores are touching for s but 134.9 mm for x.
        assert 0.0 < tb_rating < 0.005
    else:
        assert abs(tb_rating) < 0.0005
    assert 0.02 < iec_rating < 0.04  # no eddy loss, no GP 25 factor (IEC defaults)


def _case8():
    return cx.load_cable(tb.DATA / "case8_220kv.yaml", geometry_override=None)


def test_resistances_split_at_the_armour() -> None:
    case = _CASES["C8"]
    cable = _case8()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = compute_thermal(
            cable,
            case.current_amps,
            case.area_m2,
            T4_external_Km_W=case.T4,
            ambient_C=15.0,
        )
    r = res.resistances
    assert r is not None and res.losses is not None
    # T3: the serving over the armour, 237 mm to 245 mm at 6 K m/W.
    assert r["T3_Km_W"] == pytest.approx(
        6.0 / (2 * math.pi) * math.log(245 / 237), rel=1e-12
    )
    assert r["T4_Km_W"] == case.T4
    # Formula (1) with these resistances reproduces the ladder (lambda2 = 0).
    theta = iec_conductor_temperature(
        r["T1_Km_W"],
        r["T2_Km_W"],
        r["T3_Km_W"],
        r["T4_Km_W"],
        W_c=res.losses["W_c_W_m"],
        W_d=res.losses["W_d_W_m"],
        lambda1=res.losses["lambda1"],
        n_conductors=3,
        T_ambient_C=15.0,
    )
    assert theta == pytest.approx(res.T_conductor_C, rel=1e-12)


def test_unarmoured_cable_has_no_t3() -> None:
    cable = _case8()
    layers = tuple(x for x in cable.layers if x.name != "armour")
    bare = cable.model_copy(update={"layers": layers})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = compute_thermal(
            bare, 800.0, 1000e-6, T4_external_Km_W=0.31, ambient_C=15.0
        )
    assert res.resistances is not None
    assert res.resistances["T3_Km_W"] == 0.0
    assert res.resistances["T2_Km_W"] > 0.0


def test_sheath_reactance_carries_the_lay_factor_without_magnetic_armour() -> None:
    # 2026-11-30 (TB880-C8): IEC 60287-1-1 Annex A gives X per metre of cable
    # as the straight-core value times C_LL also on the 5.3.2 route
    # (non-magnetic armour, TB 880 GP 38), as TB 880 Case 8 step 12.4 does.
    case = _CASES["C8"]
    cable = tb._touching(_case8(), case.spacing_m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = compute_thermal(
            cable,
            case.current_amps,
            case.area_m2,
            T4_external_Km_W=case.T4,
            ambient_C=15.0,
            conductor_resistance_20C_ohm_m=case.r20_ohm_m,
            y_s=case.y_s,
            y_p=case.y_p,
        )
    note = next(x for x in res.provenance.limitations if "lambda1'" in x)
    assert "X times C_LL" in note
    assert res.losses["lambda1"] == pytest.approx(case.lambda1_circ, rel=2e-5)


def test_resistances_reproduce_two_armour_cable_with_armour_loss() -> None:
    # 2026-11-30 (PR #69 review): with two armour layers the bedding between
    # them carries half the armour loss; Formula (1) with the returned T1-T4
    # must still reproduce the ladder for a nonzero lambda2.
    cable = cx.load_cable(cx.iea_task49_66kv_yaml_path(), geometry_override=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = compute_thermal(
            cable, 800.0, 630e-6, T4_external_Km_W=0.5, ambient_C=15.0, lambda2=0.3
        )
    r = res.resistances
    assert r is not None and res.losses is not None
    theta = iec_conductor_temperature(
        r["T1_Km_W"],
        r["T2_Km_W"],
        r["T3_Km_W"],
        r["T4_Km_W"],
        W_c=res.losses["W_c_W_m"],
        W_d=res.losses["W_d_W_m"],
        lambda1=res.losses["lambda1"],
        lambda2=res.losses["lambda2"],
        n_conductors=3,
        T_ambient_C=15.0,
    )
    assert theta == pytest.approx(res.T_conductor_C, rel=1e-12)
