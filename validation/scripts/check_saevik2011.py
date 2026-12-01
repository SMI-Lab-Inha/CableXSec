# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""Sævik (2011) FBG armour stresses against CableXSec (gap 2.5, rows SV11-*).

The 8-inch riser of Sævik (2011, Table 1) is packaged as ``saevik2011.yaml``.
Its measured inner-armour stress ranges at 20 Bragg stations near a bellmouth
(Figs 17-23, normalised) and the absolute LC 14 loops of Gjøsteen et al.
(2027, Figs 27-35) are digitised in ``validation/paper_data``. Targets were
registered before any model output (doc/benchmarks.md, Sævik section).

Prediction chain, per load case (tension T, internal pressure p, rocker angle
range A):

1. Section state: bounded contact chain at the wall tension
   ``T + p pi r_b^2`` (closed ends, bore of the seal layer) with ``p`` on the
   seal-layer bore; friction coefficient 0.20 declared (Sævik 1992 via Dai et
   al. 2017). Static stress = inner-armour wire stress of this state.
2. Curvature along the pipe: a tensioned beam (effective tension ``T``) with
   the CableXSec first-loading M-kappa backbone of that state, clamped at the
   end-fitting face 2.305 m before the curved bellmouth section, inside a
   straight bellmouth tube (radial gap 5 mm) followed by the curved profile
   ``kappa_b = 0.067 + 0.11 s`` to ``s = 1.72 m`` (Sævik Eq. 88), with a far
   pin 12.18 m + 3.31 m away (Gjøsteen et al. 2027, Sec. 4.6.1). The rocker
   rotates the clamp and bellmouth by ``A / 2`` about the start of the curved
   section (assumed). Small-slope theory, no gravity. The symmetric cycle
   ``+-A/2`` gives the station curvature range ``2 kappa_peak``.
3. Station stress: fatigue-path wire stress field of the inner armour under
   ``0 -> +k -> -k -> +k -> -k``; range over the last cycle at the station
   azimuth (interpolated between the bracketing wires). (a) sectional,
   (b) with :class:`cablexsec.TerminationSpec` (anchor at the end-fitting
   face, the first-loading peak profile as curvature shape). Axial
   (centroid) range; single-side ranges add the loxodromic lateral bending at
   the 6.25 mm tendon edge (round-wire tangential component x 12.5 / 8.921).

Usage::

    python validation/scripts/check_saevik2011.py OUTPUT_JSON [--mu 0.2] [--identify]
        [--tendons round|rectangular]

``--tendons rectangular`` runs the same chain on ``saevik2011_rect.yaml``
(5 x 12.5 mm tendons, gap G1); the default is the round area-equivalent
definition of the rows on record.

Thread counts are set to one.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

for _name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "validation" / "paper_data"

MU_DECLARED = 0.20  # [DaiSaevikYe2017] Sec. 4.3.1, p. 156, quoting [Saevik1992]
R_BORE_M = 0.1076  # seal-layer bore, [Saevik2011] Table 1 (215.2 mm)
INNER = "inner_tensile_armour"
TENDON_WIDTH_M = 0.0125  # [Saevik2011] Table 1
# Rig (Gjosteen et al. 2027 Sec. 4.6.1; Saevik 2011 Sec. 7.1, Eq. 88)
X_ANCHOR_M = -(3.366 - 1.061)  # end-fitting face; rotation point at x = 0 (assumed)
FREE_LENGTH_M = 12.18  # flexible pipe between the end fittings
RIGID_RIGHT_M = 3.31  # rigid arrangement to the right-hand pin
GAP_M = 0.005  # minimum radial gap pipe-bellmouth [Saevik2011] Sec. 7.1
BELL_END_M = 1.72  # end of the curved profile [Saevik2011] Sec. 7.1
KAPPA_B0, KAPPA_B1 = 0.067, 0.11  # [Saevik2011] Eq. 88
GJ_HALF_ANGLE_DEG = 8.0  # [Gjosteen2027] LC 14, +-8 deg
TENDONS = "round"  # "round" (rows on record) or "rectangular" (gap G1)
K_ANCHOR_N_M: float | None = None  # end-fitting anchor stiffness per wire (rigid)
_POLYMER = {"round": "polymer_saevik2011", "rectangular": "polymer_saevik2011_rect"}


def use_tendons(tendons: str) -> None:
    """Select the tendon definition and clear the cached section results."""
    global TENDONS
    if tendons not in _POLYMER:
        raise ValueError("tendons must be 'round' or 'rectangular'")
    TENDONS = tendons
    cable.cache_clear()
    _clear_results()


def use_anchor(k_anchor_N_m: float | None) -> None:
    """Set the anchor stiffness of the termination correction (None: rigid).

    Sensitivity studies only (``check_saevik2011_anchor.py``); the registered
    rows use the rigid anchor.
    """
    global K_ANCHOR_N_M
    K_ANCHOR_N_M = k_anchor_N_m
    _clear_results()


def _clear_results() -> None:
    """Drop every cached result that depends on the module settings."""
    _gate_values.cache_clear()
    _split_values.cache_clear()


@dataclass(frozen=True)
class LoadCase:
    lc: int
    angle_range_deg: float
    tension_N: float  # noqa: N815
    pressure_Pa: float  # noqa: N815


def _rows(path: Path) -> list[dict[str, str]]:
    lines = [
        ln
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln and not ln.startswith("#")
    ]
    return list(csv.DictReader(lines))


def measured_saevik() -> list[dict[str, str]]:
    """Digitised Figs 17-23 (one row per load case and station)."""
    return _rows(DATA / "saevik2011_figs17_23.csv")


def measured_gjosteen() -> dict[str, float]:
    """Measured LC 14 ranges [MPa] by station (Gjosteen et al. Figs 27-35)."""
    return {
        r["station"]: float(r["range_MPa"])
        for r in _rows(DATA / "gjosteen2027_lc14_ranges.csv")
        if r["series"] == "measured"
    }


def load_cases() -> list[LoadCase]:
    seen: dict[int, LoadCase] = {}
    for r in measured_saevik():
        lc = int(r["load_case"])
        seen.setdefault(
            lc,
            LoadCase(
                lc,
                float(r["angle_range_deg"]),
                float(r["tension_kN"]) * 1e3,
                float(r["pressure_MPa"]) * 1e6,
            ),
        )
    return sorted(seen.values(), key=lambda c: (c.angle_range_deg, c.lc))


def stations() -> list[tuple[str, float, float]]:
    """(station, x [m] from the start of the curved section, azimuth [deg])."""
    out = []
    for r in measured_saevik():
        if r["load_case"] == "14":
            out.append((r["station"], float(r["x_mm"]) / 1e3, float(r["azimuth_deg"])))
    return out


# --------------------------------------------------------------------------- #
# Section                                                                      #
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def cable():  # type: ignore[no-untyped-def]
    import cablexsec as cx  # noqa: PLC0415

    return cx.load_cable(cx.saevik2011_yaml_path(TENDONS), geometry_override=None)


def section(case: LoadCase, mu: float):  # type: ignore[no-untyped-def]
    """Section state, inner-armour fatigue layer and static stress."""
    import cablexsec as cx  # noqa: PLC0415
    from cablexsec.cable_adapters import cable_to_fatigue_layers  # noqa: PLC0415

    cab = cable()
    wall = case.tension_N + case.pressure_Pa * math.pi * R_BORE_M**2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cx.MissingClampingStateWarning)
        state = cx.solve_section_state(
            cab, tension_N=wall, p_int_Pa=case.pressure_Pa, contact_model="bounded"
        )
        layers = cable_to_fatigue_layers(
            cab, mu=mu, contact_model="bounded", section_state=state
        )
    layer = next(x for x in layers if x.name == INNER)
    static = state.layers[INNER].longitudinal_stress_Pa
    return state, layer, static


def backbone(case: LoadCase, mu: float):  # type: ignore[no-untyped-def]
    """First-loading M-kappa of the section state (PCHIP), and its EI bounds."""
    import cablexsec as cx  # noqa: PLC0415

    state, _layer, _static = section(case, mu)
    kappa = np.concatenate([[0.0], np.geomspace(1e-6, 0.6, 360)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cx.MissingClampingStateWarning)
        res = cx.compute_mkappa(cable(), kappa, mu=mu, section_state=state)
    m = np.maximum.accumulate(np.asarray(res.moment_Nm))
    return (
        PchipInterpolator(kappa, m, extrapolate=False),
        float(res.EI_max_Nm2),
        float(res.EI_min_Nm2),
    )


# --------------------------------------------------------------------------- #
# Global tensioned beam in the bellmouth                                       #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Rig:
    """Bellmouth rig geometry of the harness beam [m, 1/m].

    ``x`` is measured from the start of the curved bellmouth section. The beam
    is clamped at ``x_anchor_m`` (the end-fitting face; clamp and bellmouth
    turn together with the rocker), runs ``free_length_m`` of pipe and
    ``rigid_right_m`` of rigid arrangement to a pin. The bellmouth surface is
    ``w = gap + kappa_b0 s^2 / 2 + kappa_b1 s^3 / 6`` for ``0 < s <=
    bell_end_m``; with ``inlet_bounded`` the pipe between the clamp and the
    curved section lies in a straight tube with the same gap, otherwise it is
    free there and only the entrance (``s = 0``) carries the gap. The rocker
    turns the clamp and the bellmouth about ``x_rotation_m``.
    """

    x_anchor_m: float
    free_length_m: float
    rigid_right_m: float
    gap_m: float
    bell_end_m: float
    kappa_b0: float
    kappa_b1: float
    inlet_bounded: bool = True
    x_rotation_m: float = 0.0


def sv11_rig() -> Rig:
    """The SV11 rig from the module constants (read at call time)."""
    return Rig(
        X_ANCHOR_M,
        FREE_LENGTH_M,
        RIGID_RIGHT_M,
        GAP_M,
        BELL_END_M,
        KAPPA_B0,
        KAPPA_B1,
    )


class Beam:
    """Finite-difference tensioned beam with a hysteresis backbone and bounds."""

    def __init__(
        self,
        moment: PchipInterpolator,
        ei_min: float,
        tension_N: float,
        h: float = 0.02,
        rig: Rig | None = None,
    ) -> None:
        rig = sv11_rig() if rig is None else rig
        self.rig = rig
        self.h = h
        x_pin = rig.x_anchor_m + rig.free_length_m + rig.rigid_right_m
        self.x = np.arange(rig.x_anchor_m, x_pin + 0.5 * h, h)
        self.n = self.x.size
        self.T = tension_N
        self.kmax = float(moment.x[-1])
        self.m_end = float(moment(self.kmax))
        self.ei_end = ei_min
        k = np.asarray(moment.x)
        self.moment = moment
        self.dm = moment.derivative()
        self.energy = moment.antiderivative()
        self.rigid = self.x > rig.x_anchor_m + rig.free_length_m
        self.lower = np.full(self.n, -np.inf)
        self.upper = np.full(self.n, np.inf)
        tube = (
            self.x <= 0.0
            if rig.inlet_bounded
            else np.isclose(self.x, 0.0, atol=1e-6 * h)
        )
        if not tube.any():
            raise ValueError(
                "the beam mesh has no node at the bellmouth entrance (x = 0): "
                "choose x_anchor_m as a multiple of the mesh size"
            )
        self.lower[tube], self.upper[tube] = -rig.gap_m, rig.gap_m
        bell = (self.x > 0.0) & (self.x <= rig.bell_end_m)
        s = self.x[bell]
        wb = rig.gap_m + rig.kappa_b0 * s**2 / 2 + rig.kappa_b1 * s**3 / 6
        self.lower[bell], self.upper[bell] = -wb, wb
        self.fixed = np.zeros(self.n, dtype=bool)
        self.fixed[[0, 1, self.n - 1]] = True
        self.residual = math.nan
        del k

    def _law(self, kappa: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a = np.abs(kappa)
        inside = a <= self.kmax
        w = np.where(
            inside,
            self.energy(np.minimum(a, self.kmax)),
            self.energy(self.kmax)
            + self.m_end * (a - self.kmax)
            + 0.5 * self.ei_end * (a - self.kmax) ** 2,
        )
        m = np.where(
            inside,
            self.moment(np.minimum(a, self.kmax)),
            self.m_end + self.ei_end * (a - self.kmax),
        ) * np.sign(kappa)
        t = np.where(inside, self.dm(np.minimum(a, self.kmax)), self.ei_end)
        t = np.maximum(t, self.ei_end)
        return w, m, t

    def _parts(self, w: np.ndarray):  # type: ignore[no-untyped-def]
        h = self.h
        kappa = (w[:-2] - 2 * w[1:-1] + w[2:]) / h**2
        we, m, t = self._law(kappa)
        rigid = self.rigid[1:-1]
        ei_r = 1.0e9
        we = np.where(rigid, 0.5 * ei_r * kappa**2, we)
        m = np.where(rigid, ei_r * kappa, m)
        t = np.where(rigid, ei_r, t)
        slope = np.diff(w) / h
        energy = float(np.sum(we) * h + 0.5 * self.T * np.sum(slope**2) * h)
        grad = np.zeros(self.n)
        c = m * h / h**2
        grad[:-2] += c
        grad[1:-1] -= 2 * c
        grad[2:] += c
        g_t = self.T * slope
        grad[:-1] -= g_t
        grad[1:] += g_t
        d = t * h / h**4
        rows, cols, vals = [], [], []
        idx = np.arange(self.n - 2)
        stencil = ((0, 1.0), (1, -2.0), (2, 1.0))
        for a, ca in stencil:
            for b, cb in stencil:
                rows.append(idx + a)
                cols.append(idx + b)
                vals.append(d * ca * cb)
        e = np.arange(self.n - 1)
        kt = self.T / h
        for a, b, s in ((0, 0, 1), (1, 1, 1), (0, 1, -1), (1, 0, -1)):
            rows.append(e + a)
            cols.append(e + b)
            vals.append(np.full(e.size, kt * s))
        hess = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.n, self.n),
        )
        return energy, grad, hess, kappa

    def solve(
        self,
        half_angle_rad: float,
        w0: np.ndarray | None = None,
        tol: float = 1e-9,
        max_iter: int = 200,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Projected-Newton minimisation of the beam energy at one rocker angle."""
        w = np.zeros(self.n) if w0 is None else w0.copy()
        x_pin = self.x[-1]
        w[0] = w[1] = 0.0
        w[-1] = -(x_pin - self.rig.x_rotation_m) * math.sin(half_angle_rad)
        lo, hi = self.lower.copy(), self.upper.copy()
        lo[self.fixed], hi[self.fixed] = w[self.fixed], w[self.fixed]
        w = np.clip(w, lo, hi)
        energy, grad, hess, kappa = self._parts(w)
        scale = max(1.0, float(np.max(np.abs(grad))))
        for _ in range(max_iter):
            at_lo = (w <= lo + 1e-12) & (grad > 0)
            at_hi = (w >= hi - 1e-12) & (grad < 0)
            active = at_lo | at_hi | self.fixed
            free = ~active
            pg = np.where(free, grad, 0.0)
            if np.max(np.abs(pg)) < tol * scale:
                break
            step = np.zeros(self.n)
            hff = hess[free][:, free].tocsc()
            step[free] = spla.spsolve(hff, -grad[free])
            alpha = 1.0
            for _ls in range(40):
                trial = np.clip(w + alpha * step, lo, hi)
                e_t, g_t, h_t, k_t = self._parts(trial)
                if e_t <= energy + 1e-4 * float(grad @ (trial - w)) or alpha < 1e-8:
                    break
                alpha *= 0.5
            w, energy, grad, hess, kappa = trial, e_t, g_t, h_t, k_t
        at_lo = (w <= lo + 1e-12) & (grad > 0)
        at_hi = (w >= hi - 1e-12) & (grad < 0)
        free = ~(at_lo | at_hi | self.fixed)
        self.residual = float(np.max(np.abs(np.where(free, grad, 0.0))) / scale)
        k_nodes = np.zeros(self.n)
        k_nodes[1:-1] = kappa
        k_nodes[0], k_nodes[-1] = k_nodes[1], k_nodes[-2]
        return w, k_nodes

    def peak_profile(
        self, half_angle_deg: float, steps: int = 12
    ) -> tuple[np.ndarray, np.ndarray]:
        w = None
        k = np.zeros(self.n)
        for j in range(1, steps + 1):
            w, k = self.solve(math.radians(half_angle_deg) * j / steps, w)
        assert w is not None
        return w, k


# --------------------------------------------------------------------------- #
# Station stresses                                                             #
# --------------------------------------------------------------------------- #
def _history(peak: float, per_leg: int = 60) -> np.ndarray:
    legs = [np.linspace(0, peak, per_leg + 1)]
    for a, b in ((peak, -peak), (-peak, peak), (peak, -peak)):
        legs.append(np.linspace(a, b, 2 * per_leg + 1)[1:])
    return np.concatenate(legs)


def _at_azimuth(values: np.ndarray, azimuth_deg: float) -> np.ndarray:
    """Linear interpolation of a (wire, time) field to an azimuth."""
    n = values.shape[0]
    pos = (azimuth_deg % 360.0) / 360.0 * n
    i0 = int(math.floor(pos)) % n
    i1 = (i0 + 1) % n
    f = pos - math.floor(pos)
    return np.asarray((1 - f) * values[i0] + f * values[i1])


@dataclass(frozen=True)
class TermVariant:
    """Termination-correction variant of the decomposition (SV11-SPLIT).

    ``uniform``: uniform curvature from the end-fitting face instead of the
    beam profile (the end-fitting anchor alone). ``setback_m``: straight,
    frictional, uncurved length between the armour anchor and the face (a
    large value removes the end fitting from the solved chain; ``reach_lengths``
    must then cover it). ``inlet``: the profile upstream of the curved
    section as solved (``"beam"``), set to zero (``"zero"``, up to 0.05 m
    before a station in the inlet) or held at the curvature of the start of
    the curved section (``"hold"``: the curvature step removed, the contact
    zone kept). ``stick``: the stick convention of the correction. The
    registered rows use the default.
    """

    uniform: bool = False
    setback_m: float = 0.0
    reach_lengths: float = 8.0
    stick: str = "scaled"
    inlet: str = "beam"


REGISTERED = TermVariant()


def station_ranges(
    layer,
    peak: float,
    x_s: float,
    azimuth_deg: float,  # type: ignore[no-untyped-def]
    profile: tuple[np.ndarray, np.ndarray] | None,
    variant: TermVariant | None = None,
    x_anchor_m: float = X_ANCHOR_M,
) -> dict[str, float]:
    """Axial and single-side ranges [Pa] over the last cycle at one station.

    ``profile=None`` and ``variant=None`` is the sectional result; otherwise
    the termination correction (``variant`` defaults to the registered one),
    with the anchor at ``x_anchor_m`` (the rig's end-fitting face).
    """
    from cablexsec.analysis.fatigue import wire_stress_field  # noqa: PLC0415
    from cablexsec.analysis.termination import TerminationSpec  # noqa: PLC0415

    kx = _history(peak)
    ky = np.zeros_like(kx)
    term = None
    if profile is not None or variant is not None:
        v = REGISTERED if variant is None else variant
        term = TerminationSpec(
            distance_m=x_s - x_anchor_m,
            curvature_profile=None if v.uniform else profile,
            k_anchor_N_m=K_ANCHOR_N_M,
            setback_m=v.setback_m,
            reach_lengths=v.reach_lengths,
            stick=v.stick,
        )
    field = wire_stress_field(layer, kx, ky, termination=term)
    last = slice(kx.size - 4 * 60 - 1, kx.size)
    ratio = (
        TENDON_WIDTH_M / (2 * math.sqrt(layer.spec.A_wire_m2 / math.pi))
        if layer.spec.section is None
        else 1.0  # rectangular section: the edge component is at b/2 already
    )
    out: dict[str, float] = {}
    for sign_label, az in (("p", azimuth_deg), ("m", -azimuth_deg)):
        mean = _at_azimuth(field.mean_Pa, az)[last]
        lat = _at_azimuth(field.tangential_Pa, az)[last] * ratio
        out[f"axial_{sign_label}"] = float(np.ptp(mean))
        out[f"lateral_{sign_label}"] = float(np.ptp(lat))
        out[f"side_lo_{sign_label}"] = float(
            min(np.ptp(mean + lat), np.ptp(mean - lat))
        )
        out[f"side_hi_{sign_label}"] = float(
            max(np.ptp(mean + lat), np.ptp(mean - lat))
        )
    inc = field.termination
    out["termination_applied"] = float(bool(inc is not None and inc.applied))
    out["boundary_layer_m"] = float(inc.boundary_layer_m) if inc is not None else 0.0
    out["reach_m"] = float(inc.reach_m) if inc is not None else 0.0
    out["a_max"] = float(inc.a_max) if inc is not None else 0.0
    return out


def predict_case(
    case: LoadCase,
    mu: float,
    half_angle_deg: float | None = None,
    only: tuple[str, ...] | None = None,
    variant: TermVariant | None = None,
    rig: Rig | None = None,
) -> dict:
    """Station predictions of one load case (all stations, or ``only``).

    ``variant`` and ``rig`` change the termination correction and the rig of
    the curvature profile (decomposition and sensitivity studies only).
    """
    _state, layer, static = section(case, mu)
    moment, ei_max, ei_min = backbone(case, mu)
    beam = Beam(moment, ei_min, case.tension_N, rig=rig)
    half = case.angle_range_deg / 2 if half_angle_deg is None else half_angle_deg
    w, k = beam.peak_profile(half)
    anchor = beam.rig.x_anchor_m
    xp = beam.x - anchor
    profile = (xp, k)
    out = {
        "lc": case.lc,
        "angle_range_deg": 2 * half,
        "tension_N": case.tension_N,
        "pressure_Pa": case.pressure_Pa,
        "mu": mu,
        "static_Pa": static,
        "EI_max_Nm2": ei_max,
        "EI_min_Nm2": ei_min,
        "contact_pressure_Pa": float(layer.spec.contact_pressure_Pa),
        "beam_residual": beam.residual,
        "kappa_profile": {"x_m": beam.x[::5].tolist(), "kappa_1_m": k[::5].tolist()},
        "stations": {},
    }
    for name, x_s, az in stations():
        if only is not None and name not in only:
            continue
        peak = float(np.interp(x_s, beam.x, k))
        sec = station_ranges(layer, peak, x_s, az, None)
        shape = profile
        peak_t = peak
        if variant is not None and variant.inlet != "beam":
            kk = k.copy()
            if variant.inlet == "zero":
                kk[(beam.x <= 0.0) & (beam.x < x_s - 0.05)] = 0.0
            elif variant.inlet == "hold":
                kk[beam.x <= 0.0] = np.interp(0.0, beam.x, k)
            else:
                raise ValueError(f"unknown inlet variant {variant.inlet!r}")
            shape = (xp, kk)
            # The correction normalises the shape at the section; a station in
            # the modified inlet takes the modified curvature as its history,
            # so the field elsewhere (the contact zone) keeps its values.
            peak_t = float(np.interp(x_s, beam.x, kk))
        term = station_ranges(layer, peak_t, x_s, az, shape, variant, anchor)
        out["stations"][name] = {
            "x_m": x_s,
            "azimuth_deg": az,
            "kappa_peak": peak,
            "kappa_peak_termination": peak_t,
            "sectional": sec,
            "termination": term,
        }
    return out


def metrics(results: list[dict]) -> dict:
    """Registered metrics (SV11-PLANE/SEC/MAX/STATION) from the predictions."""
    meas = measured_saevik()
    by = {(int(r["load_case"]), r["station"]): float(r["measured"]) for r in meas}
    out: dict = {"cases": {}}
    logs_t, logs_s = [], []
    for res in results:
        lc = res["lc"]
        plane = [
            s for s, v in res["stations"].items() if v["azimuth_deg"] in (0.0, 180.0)
        ]
        m = np.array([by[(lc, s)] for s in plane])
        pt = (
            np.array([res["stations"][s]["termination"]["axial_p"] for s in plane])
            / res["static_Pa"]
        )
        ps = (
            np.array([res["stations"][s]["sectional"]["axial_p"] for s in plane])
            / res["static_Pa"]
        )
        out["cases"][lc] = {
            "R_termination": float(pt.mean() / m.mean()),
            "R_sectional": float(ps.mean() / m.mean()),
            "max_ratio_termination": float(pt.max() / m.max()),
            "max_ratio_sectional": float(ps.max() / m.max()),
            "stations": {
                s: {
                    "measured": float(a),
                    "termination": float(b),
                    "sectional": float(c),
                }
                for s, a, b, c in zip(plane, m, pt, ps, strict=True)
            },
        }
        logs_t.extend(np.log(pt / m))
        logs_s.extend(np.log(ps / m))
    rt = np.array([v["R_termination"] for v in out["cases"].values()])
    rs = np.array([v["R_sectional"] for v in out["cases"].values()])
    out["median_R_termination"] = float(np.median(rt))
    out["median_R_sectional"] = float(np.median(rs))
    out["count_in_band_termination"] = int(np.sum((rt >= 0.70) & (rt <= 1.43)))
    out["count_in_band_sectional"] = int(np.sum((rs >= 0.70) & (rs <= 1.43)))
    out["rms_log_station_termination"] = float(np.sqrt(np.mean(np.square(logs_t))))
    out["rms_log_station_sectional"] = float(np.sqrt(np.mean(np.square(logs_s))))
    out["gate_plane"] = bool(
        0.85 <= out["median_R_termination"] <= 1.18
        and out["count_in_band_termination"] >= 12
    )
    return out


def plane_stations() -> tuple[str, ...]:
    """The bending-plane stations (*.1 and *.5) used by SV11-PLANE."""
    return tuple(s for s, _x, az in stations() if az in (0.0, 180.0))


def gate_values(mu: float = MU_DECLARED) -> dict:
    """SV11-PLANE and SV11-GJ metrics, bending-plane stations only (cached)."""
    return _gate_values(float(mu))


# The caches are keyed on the value of mu: lru_cache on the public functions
# keyed ``gate_values()`` and ``gate_values(MU_DECLARED)`` apart, so the
# report's SV11 rows computed every prediction twice.
@lru_cache(maxsize=2)
def _gate_values(mu: float) -> dict:
    plane = plane_stations()
    results = [predict_case(c, mu, only=plane) for c in load_cases()]
    return {
        "plane": metrics(results),
        "gjosteen": gjosteen(mu, plane_only=True),
        "static_MPa": {r["lc"]: r["static_Pa"] / 1e6 for r in results},
        "beam_residual": max(r["beam_residual"] for r in results),
    }


def gjosteen(
    mu: float,
    plane_only: bool = False,
    variant: TermVariant | None = None,
    rig: Rig | None = None,
) -> dict:
    """SV11-GJ: LC 14 at +-8 deg, absolute ranges [MPa]."""
    case = next(c for c in load_cases() if c.lc == 14)
    names = ("2.1", "2.5", "3.1", "3.5") + (
        () if plane_only else ("2.2", "2.3", "3.2", "3.3", "3.4")
    )
    res = predict_case(
        case,
        mu,
        half_angle_deg=GJ_HALF_ANGLE_DEG,
        only=names,
        variant=variant,
        rig=rig,
    )
    meas = measured_gjosteen()
    plane = ["2.1", "2.5", "3.1", "3.5"]
    pred = {s: res["stations"][s]["termination"]["axial_p"] / 1e6 for s in plane}
    sec = {s: res["stations"][s]["sectional"]["axial_p"] / 1e6 for s in plane}
    ratio = float(np.mean([pred[s] for s in plane]) / np.mean([meas[s] for s in plane]))
    ratio_s = float(
        np.mean([sec[s] for s in plane]) / np.mean([meas[s] for s in plane])
    )
    others = {}
    for s in names[4:]:
        st = res["stations"][s]["termination"]
        others[s] = {
            "measured_MPa": meas[s],
            "axial_MPa": [st["axial_p"] / 1e6, st["axial_m"] / 1e6],
            "side_MPa": [
                min(st["side_lo_p"], st["side_lo_m"]) / 1e6,
                max(st["side_hi_p"], st["side_hi_m"]) / 1e6,
            ],
            "lateral_MPa": [st["lateral_p"] / 1e6, st["lateral_m"] / 1e6],
        }
    return {
        "plane_pred_MPa": pred,
        "plane_sectional_MPa": sec,
        "plane_measured_MPa": {s: meas[s] for s in plane},
        "ratio_termination": ratio,
        "ratio_sectional": ratio_s,
        "gate": bool(0.72 <= ratio <= 1.38),
        "others": others,
        "static_Pa": res["static_Pa"],
        "kappa_peak": {s: res["stations"][s]["kappa_peak"] for s in res["stations"]},
    }


# --------------------------------------------------------------------------- #
# Measured quantity and normaliser (SV11-LK, SV11-SIDE, SV11-SUB, SV11-NORM)  #
# --------------------------------------------------------------------------- #
LK_STATIONS = ("3.1", "3.2", "3.3", "3.4", "3.5")
#: Coincident bending-plane pairs (one axial position, opposite sides).
PAIRS = (("1.5", "2.1"), ("2.5", "3.1"), ("3.5", "4.1"))
ONE_SIDED = ("2.1", "2.5")  # [Saevik2011] p. 2289: one side lost at 2.1-2.5


def measured_lukassen() -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Lukassen (2019) Figs 2.7-2.11: measured (theta [deg], stress [MPa]) of
    side ``a`` and side ``b`` at stations 3.1-3.5, LC 14 at +-8 deg."""
    raw: dict[str, dict[str, tuple[list[float], list[float]]]] = {}
    for r in _rows(DATA / "lukassen2019_lc14_two_sides.csv"):
        theta, stress = raw.setdefault(r["station"], {}).setdefault(r["side"], ([], []))
        theta.append(float(r["theta_deg"]))
        stress.append(float(r["stress_MPa"]))
    return {
        st: {sd: (np.asarray(t), np.asarray(s)) for sd, (t, s) in sides.items()}
        for st, sides in raw.items()
    }


def _legs(theta: np.ndarray, stress: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Monotonic legs of a record from its first reversal on."""
    sign = np.sign(np.diff(theta))
    moving = np.flatnonzero(sign != 0)
    turns = [
        int(moving[i + 1])
        for i in range(moving.size - 1)
        if sign[moving[i + 1]] != sign[moving[i]]
    ]
    bounds = [*turns, theta.size - 1]
    return [
        (theta[a : b + 1], stress[a : b + 1])
        for a, b in zip(bounds[:-1], bounds[1:], strict=True)
    ]


def lukassen_measured_ranges() -> dict[str, dict[str, float]]:
    """Measured ranges [MPa] at 3.1-3.5 (the SV11-LK registered reduction).

    Each side, the larger side, and the axial (sigma_a + sigma_b) / 2 with the
    two sides paired at equal theta on the same leg (linear interpolation),
    all from the first reversal on.
    """
    out = {}
    for st, sides in measured_lukassen().items():
        legs_a = _legs(*sides["a"])
        legs_b = _legs(*sides["b"])
        if len(legs_a) != len(legs_b):
            raise RuntimeError(f"station {st}: the two sides have different legs")
        axial = []
        for (ta, sa), (tb, sb) in zip(legs_a, legs_b, strict=True):
            lo = max(min(ta[0], ta[-1]), min(tb[0], tb[-1]))
            hi = min(max(ta[0], ta[-1]), max(tb[0], tb[-1]))
            grid = np.linspace(lo, hi, 401)
            oa, ob = np.argsort(ta), np.argsort(tb)
            axial.append(
                0.5
                * (np.interp(grid, ta[oa], sa[oa]) + np.interp(grid, tb[ob], sb[ob]))
            )
        ra = float(np.ptp(np.concatenate([s for _t, s in legs_a])))
        rb = float(np.ptp(np.concatenate([s for _t, s in legs_b])))
        out[st] = {
            "a": ra,
            "b": rb,
            "larger": max(ra, rb),
            "axial": float(np.ptp(np.concatenate(axial))),
        }
    return out


def lukassen_values(mu: float = MU_DECLARED) -> dict:
    """SV11-LK and SV11-SIDE (reported, not gated).

    Lukassen's two-sided LC 14 records against the SV11-GJ chain at +-8 deg,
    and the static stress that Sævik's normalised LC 14 values imply for each
    reading of the two sides.
    """
    case = next(c for c in load_cases() if c.lc == 14)
    res = predict_case(case, mu, half_angle_deg=GJ_HALF_ANGLE_DEG, only=LK_STATIONS)
    meas = lukassen_measured_ranges()
    stations = {}
    for st in LK_STATIONS:
        v = res["stations"][st]
        stations[st] = {
            "measured": meas[st],
            "sectional_axial_MPa": v["sectional"]["axial_p"] / 1e6,
            "termination_axial_MPa": v["termination"]["axial_p"] / 1e6,
            "sectional_side_MPa": v["sectional"]["side_hi_p"] / 1e6,
            "termination_side_MPa": v["termination"]["side_hi_p"] / 1e6,
        }

    def mean_ratio(names: tuple[str, ...], pred: str, quantity: str) -> float:
        p = np.mean([stations[s][pred] for s in names])
        m = np.mean([stations[s]["measured"][quantity] for s in names])
        return float(p / m)

    ratios = {}
    for label, names in (("plane", ("3.1", "3.5")), ("all", LK_STATIONS)):
        ratios[label] = {
            "sectional_axial": mean_ratio(names, "sectional_axial_MPa", "axial"),
            "termination_axial": mean_ratio(names, "termination_axial_MPa", "axial"),
            "sectional_side": mean_ratio(names, "sectional_side_MPa", "larger"),
            "termination_side": mean_ratio(names, "termination_side_MPa", "larger"),
        }
    norm = {
        r["station"]: float(r["measured"])
        for r in measured_saevik()
        if r["load_case"] == "14" and r["station"] in LK_STATIONS
    }
    implied = {}
    for quantity in ("axial", "a", "b", "larger"):
        vals = np.array([meas[s][quantity] / norm[s] for s in LK_STATIONS])
        implied[quantity] = {
            "MPa": dict(zip(LK_STATIONS, vals.tolist(), strict=True)),
            "cv": float(np.std(vals) / np.mean(vals)),
        }
    return {
        "stations": stations,
        "ratios": ratios,
        "implied_static": implied,
        "model_static_MPa": res["static_Pa"] / 1e6,
    }


def _plane_metric(cases: dict, transform: Callable[[int, dict, str], float]) -> dict:
    """SV11-PLANE median and band count after ``transform`` of each case."""
    out = {}
    for kind in ("termination", "sectional"):
        r = np.array([transform(lc, v, kind) for lc, v in cases.items()])
        out[kind] = {
            "median": float(np.median(r)),
            "in_band": int(np.sum((r >= 0.70) & (r <= 1.43))),
            "R": dict(zip(cases, r.tolist(), strict=True)),
        }
    return out


def audit_values(mu: float = MU_DECLARED) -> dict:
    """SV11-SUB and SV11-NORM (reported, not gated; NORM is a hypothesis).

    Recomputed from the registered predictions of :func:`gate_values`; only
    the measured set, the measured values or the normaliser change.
    """
    g = gate_values(mu)
    cases = g["plane"]["cases"]

    def subset(lc: int, v: dict, kind: str) -> float:
        st = {s: x for s, x in v["stations"].items() if s not in ONE_SIDED}
        pred = np.mean([x[kind] for x in st.values()])
        return float(pred / np.mean([x["measured"] for x in st.values()]))

    def paired(lc: int, v: dict, kind: str) -> float:
        meas = {s: x["measured"] for s, x in v["stations"].items()}
        for a, b in PAIRS:
            meas[a] = meas[b] = math.sqrt(meas[a] * meas[b])
        pred = np.mean([x[kind] for x in v["stations"].values()])
        return float(pred / np.mean(list(meas.values())))

    ref = next(
        g["static_MPa"][c.lc]
        for c in load_cases()
        if c.tension_N == 500e3 and c.pressure_Pa == 34e6
    )

    def common(lc: int, v: dict, kind: str) -> float:
        own = v["R_termination" if kind == "termination" else "R_sectional"]
        return float(own * g["static_MPa"][lc] / ref)

    gj = g["gjosteen"]
    plane = ("3.1", "3.5")
    gj_meas = sum(gj["plane_measured_MPa"][s] for s in plane)
    return {
        "without_one_sided": _plane_metric(cases, subset),
        "pair_geometric_mean": _plane_metric(cases, paired),
        "gj_3x": {
            "termination": sum(gj["plane_pred_MPa"][s] for s in plane) / gj_meas,
            "sectional": sum(gj["plane_sectional_MPa"][s] for s in plane) / gj_meas,
        },
        "common_normaliser": _plane_metric(cases, common),
        "reference_static_MPa": ref,
    }


# --------------------------------------------------------------------------- #
# Decomposition of the termination increment (SV11-SPLIT, SV11-REACH)         #
# --------------------------------------------------------------------------- #
FAR_ANCHOR = TermVariant(setback_m=20.0, reach_lengths=30.0)
EF_ONLY = TermVariant(uniform=True)
SMALL_ANGLE_CASES = (7, 8)  # 0.5 and 1 deg


def split_values(mu: float = MU_DECLARED) -> dict:
    """Where the termination increment of SV11 comes from (reported rows).

    (a) The end-fitting anchor alone: the same correction with uniform
    curvature from the end-fitting face, all load cases and SV11-GJ.
    (b) No end fitting: the armour anchored 20 m upstream of the face
    (straight, frictional, uncurved set-back), the bellmouth profile
    unchanged; LC 14 and SV11-GJ against the registered correction.
    (c) Reach of SV11-PLANE: slip demand ``a_max`` of the correction at the
    small angles and the load cases whose sectional ratio is outside the band.
    Cached on the value of mu.
    """
    return _split_values(float(mu))


@lru_cache(maxsize=1)
def _split_values(mu: float) -> dict:
    plane = plane_stations()
    reg = gate_values(mu)
    ef = metrics(
        [predict_case(c, mu, only=plane, variant=EF_ONLY) for c in load_cases()]
    )
    gj_ef = gjosteen(mu, plane_only=True, variant=EF_ONLY)
    lc14 = next(c for c in load_cases() if c.lc == 14)
    far14 = metrics([predict_case(lc14, mu, only=plane, variant=FAR_ANCHOR)])
    gj_far = gjosteen(mu, plane_only=True, variant=FAR_ANCHOR)
    reg_st = reg["plane"]["cases"][14]["stations"]
    far_st = far14["cases"][14]["stations"]
    change = max(
        abs(far_st[s]["termination"] / reg_st[s]["termination"] - 1.0) for s in plane
    )
    reg_gj = reg["gjosteen"]["plane_pred_MPa"]
    gj_change = max(abs(gj_far["plane_pred_MPa"][s] / reg_gj[s] - 1.0) for s in reg_gj)
    cases = reg["plane"]["cases"]
    small = {}
    for case in load_cases():
        if case.lc not in SMALL_ANGLE_CASES:
            continue
        res = predict_case(case, mu, only=plane)
        small[case.lc] = {
            "angle_range_deg": case.angle_range_deg,
            "a_max": max(v["termination"]["a_max"] for v in res["stations"].values()),
            "R": cases[case.lc]["R_termination"],
            "R_sectional": cases[case.lc]["R_sectional"],
        }
    outside = sorted(
        lc for lc, v in cases.items() if not 0.70 <= v["R_sectional"] <= 1.43
    )
    return {
        "ef_only": {
            "median_R": ef["median_R_termination"],
            "count_in_band": ef["count_in_band_termination"],
            "R": {lc: v["R_termination"] for lc, v in ef["cases"].items()},
            "gj_ratio": gj_ef["ratio_termination"],
        },
        "no_end_fitting": {
            "R_lc14": far14["cases"][14]["R_termination"],
            "R_lc14_registered": cases[14]["R_termination"],
            "gj_ratio": gj_far["ratio_termination"],
            "gj_ratio_registered": reg["gjosteen"]["ratio_termination"],
            "largest_station_change": change,
            "largest_gj_change": gj_change,
        },
        "registered": {
            "median_R": reg["plane"]["median_R_termination"],
            "median_R_sectional": reg["plane"]["median_R_sectional"],
            "gj_ratio": reg["gjosteen"]["ratio_termination"],
            "gj_ratio_sectional": reg["gjosteen"]["ratio_sectional"],
        },
        "small_angle": small,
        "sectional_outside_band": outside,
        "R_sectional_outside": {lc: cases[lc]["R_sectional"] for lc in outside},
        "R_termination_outside": {lc: cases[lc]["R_termination"] for lc in outside},
    }


def eq88_consistency() -> dict[str, dict[str, float]]:
    """Radius and slope of Saevik's Eq. 88 at the two published end points.

    Saevik (2011) states a minimum radius of 3.9 m at s = 1.72 m and a slope
    of 16 deg; Gjosteen et al. (2027) the same radius at s = 1.79 m.
    """
    out = {}
    for s_end in (BELL_END_M, 1.79):
        kappa = KAPPA_B0 + KAPPA_B1 * s_end
        slope = KAPPA_B0 * s_end + KAPPA_B1 * s_end**2 / 2
        out[f"{s_end:.2f}"] = {
            "radius_m": 1.0 / kappa,
            "slope_deg": math.degrees(slope),
        }
    out["radius_3.9"] = {"s_m": (1.0 / 3.9 - KAPPA_B0) / KAPPA_B1}
    return out


class _FormerFullStack:
    """Sensitivity only: the Yun shear stack before 2026-11-19.

    The package cuts the stack of a helical layer at the first helical layer
    inside it (``yun_shear_stack``). Before, it summed the shear compliance of
    every cylindrical layer between the helical layer and the axis; in this
    riser that ran through the steel pressure armour into the 8.7 mm pressure
    sheath (tensile-armour ``xi`` 0.52 and 0.51 instead of 0.88 and 0.89).
    Kept to show what the change moves. Not a registered input; undone on exit.
    """

    def __enter__(self) -> None:
        import cablexsec.mechanics.stiffness as stiffness  # noqa: PLC0415
        from cablexsec.cables.schema import (  # noqa: PLC0415
            CylindricalLayer,
            CylindricalOffsetLayer,
        )

        self._original = stiffness.yun_shear_stack

        def former(cable, layer_name):  # type: ignore[no-untyped-def]
            names = [lyr.name for lyr in cable.layers]
            return tuple(
                lyr
                for lyr in cable.layers[: names.index(layer_name)]
                if isinstance(lyr, CylindricalLayer | CylindricalOffsetLayer)
                and stiffness._has_modulus(lyr.material)
                and not stiffness.is_interstitial_filler(lyr, cable)
                and (lyr.r_outer_m or 0.0) - (lyr.r_inner_m or 0.0) > 0.0
            )

        stiffness.yun_shear_stack = former  # type: ignore[assignment]
        _clear_results()

    def __exit__(self, *exc: object) -> None:
        import cablexsec.mechanics.stiffness as stiffness  # noqa: PLC0415

        stiffness.yun_shear_stack = self._original  # type: ignore[assignment]
        _clear_results()


def profile_convergence(
    mu: float = MU_DECLARED, cases: tuple[int, ...] = (7, 14, 18)
) -> dict[int, dict[str, float]]:
    """Station curvatures against solver tolerance and mesh (reported).

    ``tolerance``: largest relative change at 20 mm from the default
    projected-gradient tolerance (1e-9) to 1e-13; ``mesh``: from 20 to 10 mm,
    both at 1e-13.
    """
    out = {}
    for case in load_cases():
        if case.lc not in cases:
            continue
        moment, _ei_max, ei_min = backbone(case, mu)
        peaks = []
        for h, tol in ((0.02, 1e-9), (0.02, 1e-13), (0.01, 1e-13)):
            beam = Beam(moment, ei_min, case.tension_N, h=h)
            w = None
            k = np.zeros(beam.n)
            for j in range(1, 13):
                half = math.radians(case.angle_range_deg / 2 * j / 12)
                w, k = beam.solve(half, w, tol=tol, max_iter=500)
            peaks.append(
                np.array([float(np.interp(x, beam.x, k)) for _n, x, _a in stations()])
            )
        out[case.lc] = {
            "tolerance": float(np.max(np.abs(peaks[1] / peaks[0] - 1.0))),
            "mesh": float(np.max(np.abs(peaks[2] / peaks[1] - 1.0))),
        }
    return out


def sensitivity(mu: float = MU_DECLARED) -> dict:
    """Rig, stick and shear-stack sensitivities of SV11-PLANE and SV11-GJ.

    Reported in doc/benchmarks.md (SV11 decomposition); none is registered.
    """
    plane = plane_stations()
    base = sv11_rig()
    rigs = {
        "registered": base,
        "gap 10 mm": replace(base, gap_m=0.010),
        "bellmouth end 1.79 m": replace(base, bell_end_m=1.79),
        "rotation at the end-fitting face": replace(base, x_rotation_m=base.x_anchor_m),
    }
    out: dict = {}

    def run(label: str, rig: Rig, variant: TermVariant | None) -> None:
        res = metrics(
            [
                predict_case(c, mu, only=plane, variant=variant, rig=rig)
                for c in load_cases()
            ]
        )
        gj = gjosteen(mu, plane_only=True, variant=variant, rig=rig)
        out[label] = {
            "median_R": res["median_R_termination"],
            "count": res["count_in_band_termination"],
            "median_R_sectional": res["median_R_sectional"],
            "count_sectional": res["count_in_band_sectional"],
            "gj": gj["ratio_termination"],
            "gj_sectional": gj["ratio_sectional"],
            "R": {lc: v["R_termination"] for lc, v in res["cases"].items()},
            "R_sectional": {lc: v["R_sectional"] for lc, v in res["cases"].items()},
        }

    for label, rig in rigs.items():
        run(label, rig, None)
    run("inlet curvature zero", base, TermVariant(inlet="zero"))
    run("inlet held at the curved-start curvature", base, TermVariant(inlet="hold"))
    run("rigid stick in the correction", base, TermVariant(stick="rigid"))
    with _FormerFullStack():
        run("former shear stack (through the pressure armour)", base, None)
    return out


def identify_polymer_modulus() -> float:
    """Polymer modulus that makes EI_min equal 72.8 kN m2 ([Saevik2011] Table 1)."""
    from scipy.optimize import brentq  # noqa: PLC0415

    import cablexsec as cx  # noqa: PLC0415
    from cablexsec.materials import library  # noqa: PLC0415

    name = _POLYMER[TENDONS]
    original = library.MATERIALS[name]["E_Pa"]

    def ei(e: float) -> float:
        library.MATERIALS[name]["E_Pa"] = (e, "identification probe")
        return float(
            cx.compute_stiffness(
                cx.load_cable(cx.saevik2011_yaml_path(TENDONS), geometry_override=None)
            ).ei_min_Nm2
        )

    try:
        return float(brentq(lambda e: ei(e) - 72.8e3, 1e7, 1e10, xtol=1e3))
    finally:
        library.MATERIALS[name]["E_Pa"] = original


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--mu", type=float, default=MU_DECLARED)
    parser.add_argument("--cases", type=int, nargs="*", default=None)
    parser.add_argument("--tendons", choices=("round", "rectangular"), default="round")
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="run the decomposition and the rig, stick and shear-stack "
        "sensitivities of doc/benchmarks.md and write them to OUTPUT_JSON",
    )
    parser.add_argument(
        "--identify",
        action="store_true",
        help="also identify mu on LC 14 (SV11-ID) and predict the others",
    )
    args = parser.parse_args()
    use_tendons(args.tendons)
    t0 = time.time()
    if args.sensitivity:
        out_s: dict = {
            "split": split_values(args.mu),
            "eq88": eq88_consistency(),
            "convergence": profile_convergence(args.mu),
            "sensitivity": sensitivity(args.mu),
        }
        out_s["seconds"] = time.time() - t0
        args.output.write_text(json.dumps(out_s, indent=1), encoding="utf-8")
        print(json.dumps(out_s["split"], indent=1))
        for label, v in out_s["sensitivity"].items():
            print(
                f"{label}: median R {v['median_R']:.2f} ({v['count']} of 14), "
                f"sectional {v['median_R_sectional']:.2f} ({v['count_sectional']}); "
                f"GJ {v['gj']:.2f} (sectional {v['gj_sectional']:.2f})"
            )
        return
    cases = [c for c in load_cases() if args.cases is None or c.lc in args.cases]
    results = []
    for case in cases:
        t1 = time.time()
        res = predict_case(case, args.mu)
        results.append(res)
        print(
            f"LC{case.lc} A={case.angle_range_deg} done {time.time() - t1:.1f}s",
            flush=True,
        )
    out = {
        "mu": args.mu,
        "results": results,
        "metrics": metrics(results),
        "gjosteen": gjosteen(args.mu)
        if args.cases is None or 14 in args.cases
        else None,
    }
    if args.identify:
        from scipy.optimize import brentq  # noqa: PLC0415

        lc14 = next(c for c in load_cases() if c.lc == 14)

        def r14(mu: float) -> float:
            return metrics([predict_case(lc14, mu)])["cases"][14]["R_termination"] - 1.0

        mu_id = float(brentq(r14, 0.03, 0.6, xtol=1e-3))
        res_id = [predict_case(c, mu_id) for c in cases]
        out["identified"] = {"mu": mu_id, "metrics": metrics(res_id)}
    out["seconds"] = time.time() - t0
    args.output.write_text(json.dumps(out, indent=1), encoding="utf-8")
    m = out["metrics"]
    print(json.dumps({k: v for k, v in m.items() if k != "cases"}, indent=1))
    for lc, v in m["cases"].items():
        print(
            lc,
            f"R_t {v['R_termination']:.2f} R_s {v['R_sectional']:.2f} "
            f"max_t {v['max_ratio_termination']:.2f}",
        )
    if out["gjosteen"]:
        g = out["gjosteen"]
        print(
            "GJ",
            f"{g['ratio_termination']:.2f} {g['ratio_sectional']:.2f}",
            g["plane_pred_MPa"],
            g["plane_measured_MPa"],
        )


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
