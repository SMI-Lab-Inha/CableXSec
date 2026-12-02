# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
r"""Provenance of global-analysis histories: solver, waves and wave grid.

A global dynamic analysis hands CableXSec tension and curvature histories, but
the histories do not say how the line's wave kinematics were formed. In a
coupled run a line can take its wave kinematics from a precomputed grid: a
node outside the grid then receives the kinematics of the grid boundary, and a
grid too coarse across the wave direction interpolates over a large part of a
wavelength. :class:`GlobalProvenance` records, per run and per line:

* the global solver (name, version, host program and its version);
* the wave route (``seastate_grid``, ``seastate_spectral``, ``deck`` or
  ``none``), the wave seed and input file where the run records them (a
  standalone run), and the fingerprint of the wave components, which
  identifies the sea where the seed is not recorded (a coupled run);
* on the grid route, the grid and, for every line, the nodes found outside it,
  the grid resolution flags and the spectrally weighted velocity ratio of the
  nodes outside (their rms wave velocity over that at the surface).

Sources, in order:

1. the record CableDyn writes next to its output, ``<root>.CD.provenance.json``
   (schema ``cabledyn.provenance/1``, :func:`read_cabledyn_provenance`);
2. failing that, the wave-grid messages of a CableDyn run log
   (:func:`read_cabledyn_log`), when one is given;
3. failing that, what the output itself shows (CableDyn, and the standalone
   driver when it wrote ``<root>.out``), with every other field unknown.

A missing record never fails a read: the unknown fields are listed
(:attr:`GlobalProvenance.unknown_fields`) and the report says so.

Policy (:func:`check_wave_kinematics`). Only the analysed line counts. The run
is refused (``wave_grid_check="error"``, the default) or warned about
(``"warn"``, :class:`~cablexsec.provenance.WaveKinematicsWarning`) when the
record shows that line with nodes outside the grid whose spectrally weighted
velocity ratio exceeds ``wave_grid_tolerance`` (default
:data:`DEFAULT_WAVE_GRID_TOLERANCE`, 1 %; a record without the ratio counts
any node outside), or with a grid resolution flag. Nodes of other lines (for
example mooring lines below the grid) are recorded and pass silently, as does
a line whose record is unknown.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from cablexsec.exceptions import CableSchemaError, WaveKinematicsError
from cablexsec.provenance import UnfinishedRunWarning, WaveKinematicsWarning

__all__ = [
    "DEFAULT_WAVE_GRID_TOLERANCE",
    "PROVENANCE_SCHEMA",
    "GlobalProvenance",
    "LineWaveRecord",
    "OutOfGrid",
    "WaveGrid",
    "WaveGridCheck",
    "WaveKinematicsAssessment",
    "WaveRecord",
    "assess_wave_kinematics",
    "cabledyn_provenance",
    "check_wave_kinematics",
    "declared_provenance",
    "provenance_sidecar",
    "read_cabledyn_log",
    "read_cabledyn_provenance",
    "solver_from_text",
    "unknown_runs_note",
]

#: The record schema this release reads.
PROVENANCE_SCHEMA = "cabledyn.provenance/1"
_SCHEMA_FAMILY = "cabledyn.provenance/"

#: Default largest spectrally weighted velocity ratio (rms wave velocity at a
#: node over that at the surface) of the analysed line's nodes outside the wave
#: grid that is accepted: at 1 % the wave velocity there, and with it the error
#: of the boundary kinematics the node receives, is a hundredth of that at the
#: surface, and the wave drag (quadratic in velocity) about a ten-thousandth.
DEFAULT_WAVE_GRID_TOLERANCE = 0.01

WaveGridCheck = Literal["error", "warn"]
Origin = Literal["sidecar", "log", "declared", "output", "none"]

_HOSTS = ("openfast", "fast.farm", "standalone", "capi")
_ROUTES = ("seastate_grid", "seastate_spectral", "deck", "none")
_GRID_CHECKS = ("error", "warn")
_STATUSES = ("init", "complete")
_FINGERPRINT = re.compile(r"[0-9A-Fa-f]{16}")


# --------------------------------------------------------------------------- #
# Records                                                                     #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class OutOfGrid:
    """Nodes of one line found outside the wave grid during the run.

    ``n_nodes_max`` is the largest number outside at one time, ``first_time_s``
    the first time any was, ``deepest_xyz_m``/``shallowest_xyz_m`` the deepest
    and shallowest of them, and ``weighted_velocity_ratio_max`` the largest
    spectrally weighted velocity ratio among them. Any field may be ``None``
    (not recorded).
    """

    n_nodes_max: int | None = None
    first_time_s: float | None = None
    deepest_xyz_m: tuple[float, float, float] | None = None
    shallowest_xyz_m: tuple[float, float, float] | None = None
    weighted_velocity_ratio_max: float | None = None

    def to_record(self) -> dict[str, Any]:
        """The JSON form, in the field names of the CableDyn record."""
        return {
            "n_nodes_max": self.n_nodes_max,
            "first_time": self.first_time_s,
            "deepest_xyz": None
            if self.deepest_xyz_m is None
            else list(self.deepest_xyz_m),
            "shallowest_xyz": None
            if self.shallowest_xyz_m is None
            else list(self.shallowest_xyz_m),
            "weighted_velocity_ratio_max": self.weighted_velocity_ratio_max,
        }


@dataclass(frozen=True)
class LineWaveRecord:
    """The wave-kinematics findings of one line (or body, rod, buoy) of a run.

    ``line_id`` is the deck ``LINES`` id where the record gives one, else the
    record's label (for example ``"rod 1 of the deck"``).
    """

    line_id: int | str | None
    n_nodes: int | None = None
    out_of_grid: OutOfGrid | None = None
    resolution_flags: tuple[str, ...] = ()
    dropped_velocity_variance_max: float | None = None
    dropped_acceleration_variance_max: float | None = None

    @property
    def affected(self) -> bool:
        """Whether any node was outside the grid or any resolution flag is set."""
        outside = self.out_of_grid is not None and (
            self.out_of_grid.n_nodes_max is None or self.out_of_grid.n_nodes_max > 0
        )
        return outside or bool(self.resolution_flags)

    def to_record(self) -> dict[str, Any]:
        """The JSON form, in the field names of the CableDyn record."""
        return {
            "id": self.line_id,
            "n_nodes": self.n_nodes,
            "out_of_grid": None
            if self.out_of_grid is None
            else self.out_of_grid.to_record(),
            "resolution_flags": list(self.resolution_flags),
            "dropped_velocity_variance_max": self.dropped_velocity_variance_max,
            "dropped_acceleration_variance_max": self.dropped_acceleration_variance_max,
        }


@dataclass(frozen=True)
class WaveGrid:
    """The wave-kinematics grid of a grid-route run and the guard's mode."""

    nx: int | None = None
    ny: int | None = None
    nz: int | None = None
    x_half_width_m: float | None = None
    y_half_width_m: float | None = None
    z_depth_m: float | None = None
    wave_grid_check: str | None = None

    def to_record(self) -> dict[str, Any]:
        """The JSON form, in the field names of the CableDyn record."""
        return {
            "nx": self.nx,
            "ny": self.ny,
            "nz": self.nz,
            "x_half_width": self.x_half_width_m,
            "y_half_width": self.y_half_width_m,
            "z_depth": self.z_depth_m,
            "wave_grid_check": self.wave_grid_check,
        }


@dataclass(frozen=True)
class WaveRecord:
    """The sea of a run: route, identity, input file and spectrum parameters.

    ``component_fingerprint`` is CableDyn's 64-bit FNV-1a hash of the wave
    components (16 hexadecimal digits): two runs with the same fingerprint
    had the same sea. A coupled run records no seed, height, period or input
    file (SeaState does not pass them on); the fingerprint then identifies
    the sea (:attr:`identity`).
    """

    route: str | None = None
    seed: tuple[int | str, ...] | None = None
    source_file: str | None = None
    component_fingerprint: str | None = None
    wave_mod: int | None = None
    hs_m: float | None = None
    tp_s: float | None = None
    direction_deg: float | None = None
    direction_mod: int | None = None
    n_components: int | None = None
    dt_s: float | None = None
    t_max_s: float | None = None
    effective_water_depth_m: float | None = None
    wave_kin_tol: float | None = None

    @property
    def identity(self) -> str | None:
        """The sea's identity for a report: its seed, else its fingerprint."""
        if self.seed is not None:
            return "seed " + ", ".join(str(s) for s in self.seed)
        if self.component_fingerprint is not None:
            return f"components {self.component_fingerprint}"
        return None

    def to_record(self) -> dict[str, Any]:
        """The JSON form, in the field names of the CableDyn record."""
        return {
            "route": self.route,
            "wave_mod": self.wave_mod,
            "wave_seed": None if self.seed is None else list(self.seed),
            "component_fingerprint": self.component_fingerprint,
            "wave_hs": self.hs_m,
            "wave_tp": self.tp_s,
            "wave_dir_deg": self.direction_deg,
            "wave_dir_mod": self.direction_mod,
            "n_components": self.n_components,
            "wave_dt": self.dt_s,
            "wave_tmax": self.t_max_s,
            "effective_water_depth": self.effective_water_depth_m,
            "wave_kin_tol": self.wave_kin_tol,
            "source_file": self.source_file,
        }


@dataclass(frozen=True)
class WaveKinematicsAssessment:
    """The policy outcome for the analysed line (:func:`check_wave_kinematics`).

    ``status`` is ``"pass"`` (the record covers the line and it is not
    affected above the tolerance), ``"affected"`` (refused or warned about),
    ``"unknown"`` (the record does not say: no record, or a log that names only
    some lines). ``reasons`` say why the line is affected; ``notes`` record
    findings that pass (nodes outside below the tolerance, other lines).
    """

    line_id: int | str
    check: WaveGridCheck
    tolerance: float
    status: Literal["pass", "affected", "unknown"]
    reasons: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    other_lines_affected: tuple[str, ...] = ()

    def to_record(self) -> dict[str, Any]:
        """The JSON form written to reports."""
        return {
            "line_id": self.line_id,
            "wave_grid_check": self.check,
            "wave_grid_tolerance": self.tolerance,
            "status": self.status,
            "reasons": list(self.reasons),
            "notes": list(self.notes),
            "other_lines_affected": list(self.other_lines_affected),
        }


#: The top-level fields whose absence makes a record "unknown" in a report.
_KEY_FIELDS = (
    "solver",
    "solver_version",
    "host",
    "wave_route",
    "sea_identity",
    "lines",
)


@dataclass(frozen=True)
class GlobalProvenance:
    """How the global run that produced a set of histories was made.

    Attributes
    ----------
    origin : {"sidecar", "log", "declared", "output", "none"}
        Where the record comes from: CableDyn's provenance file, a run log, a
        declaration by the caller or a comment line of the export, the output
        files alone, or nothing at all.
    solver, solver_version : str or None
        ``"cabledyn"``, ``"orcaflex"`` or the name declared; ``None`` unknown.
    host, host_version : str or None
        The program CableDyn ran in: ``"openfast"``, ``"fast.farm"``,
        ``"standalone"`` or ``"capi"``.
    status : str or None
        ``"complete"``, or ``"init"`` for a run that did not finish.
    waves : WaveRecord
        Route, seed, input file and sea parameters (fields ``None`` when not
        recorded).
    grid : WaveGrid or None
        The wave grid of a grid-route run.
    lines : tuple of LineWaveRecord, or None
        Per-line findings; ``None`` when the source does not list lines.
    lines_complete : bool
        ``False`` when the source lists only some of the affected lines (a log
        message cut short, or one without a per-line list).
    origin_file, origin_sha256 : str or None
        The file read and its SHA-256.
    notes : tuple of str
        What the reader could not establish, and why.
    """

    origin: Origin
    solver: str | None = None
    solver_version: str | None = None
    host: str | None = None
    host_version: str | None = None
    status: str | None = None
    waves: WaveRecord = field(default_factory=WaveRecord)
    grid: WaveGrid | None = None
    lines: tuple[LineWaveRecord, ...] | None = None
    lines_complete: bool = True
    origin_file: str | None = None
    origin_sha256: str | None = None
    notes: tuple[str, ...] = ()

    @property
    def wave_route(self) -> str | None:
        """The wave route, ``None`` when not recorded."""
        return self.waves.route

    @property
    def unknown_fields(self) -> tuple[str, ...]:
        """The key fields the record does not give (empty for a full record).

        ``sea_identity`` is the wave seed or, when the run records none (a
        coupled run), the fingerprint of the wave components.
        """
        values = {
            "solver": self.solver,
            "solver_version": self.solver_version,
            "host": self.host,
            "wave_route": self.waves.route,
            "sea_identity": self.waves.identity,
            "lines": self.lines,
        }
        unknown = [name for name in _KEY_FIELDS if values[name] is None]
        if self.waves.route in ("none", "deck") and "lines" in unknown:
            # Without host waves on a grid there are no per-line grid findings.
            unknown.remove("lines")
        if self.waves.route == "none" and "sea_identity" in unknown:
            unknown.remove("sea_identity")  # still water has no sea to identify
        return tuple(unknown)

    @property
    def known(self) -> bool:
        """Whether the record gives the wave route (a sidecar or a usable log)."""
        return self.waves.route is not None

    def line(self, line_id: int | str) -> LineWaveRecord | None:
        """The record of a line by its deck id (or label), ``None`` if absent."""
        for item in self.lines or ():
            if _same_id(item.line_id, line_id):
                return item
        return None

    def summary(self, line_id: int | str | None = None) -> str:
        """One line for a report: solver, waves and, given a line, its findings."""
        if not self.known:
            unknown = ", ".join(self.unknown_fields) or "none"
            solver = _solver_text(self)
            prefix = f"{solver}; " if solver else ""
            return (
                f"global-analysis provenance unknown ({prefix}not recorded: "
                f"{unknown}; {'; '.join(self.notes) if self.notes else 'no record'})"
            )
        parts = [_solver_text(self) or "solver unknown"]
        waves = f"waves {self.waves.route}"
        if self.waves.identity is not None:
            waves += f", {self.waves.identity}"
        if self.waves.seed is not None and self.waves.component_fingerprint:
            waves += f" (components {self.waves.component_fingerprint})"
        if self.waves.source_file:
            waves += f", from {self.waves.source_file}"
        parts.append(waves)
        if line_id is not None and self.waves.route == "seastate_grid":
            record = self.line(line_id)
            if record is None:
                parts.append(
                    f"line {line_id}: "
                    + (
                        "no findings"
                        if self.lines is not None and self.lines_complete
                        else "not covered by the record"
                    )
                )
            else:
                parts.append(f"line {line_id}: {_line_text(record)}")
        if line_id is not None and self.waves.route == "seastate_spectral":
            record = self.line(line_id)
            velocity = None if record is None else record.dropped_velocity_variance_max
            acceleration = (
                None if record is None else record.dropped_acceleration_variance_max
            )
            if velocity is not None and acceleration is not None:
                parts.append(
                    f"line {line_id}: dropped velocity and acceleration variance "
                    f"up to {velocity:.3g} and {acceleration:.3g} of the sea's"
                )
        if self.status == "init":
            parts.append("the run did not finish")
        source = Path(self.origin_file).name if self.origin_file else self.origin
        return f"global analysis: {'; '.join(parts)} (provenance from {source})"

    def to_record(self) -> dict[str, Any]:
        """The JSON form written to reports and manifests."""
        return {
            "origin": self.origin,
            "file": None
            if self.origin_file is None
            else {"path": self.origin_file, "sha256": self.origin_sha256},
            "solver": self.solver,
            "solver_version": self.solver_version,
            "host": self.host,
            "host_version": self.host_version,
            "status": self.status,
            "waves": self.waves.to_record(),
            "grid": None if self.grid is None else self.grid.to_record(),
            "lines": None
            if self.lines is None
            else [item.to_record() for item in self.lines],
            "lines_complete": self.lines_complete,
            "unknown": list(self.unknown_fields),
            "notes": list(self.notes),
        }


def _same_id(a: int | str | None, b: int | str) -> bool:
    return a is not None and str(a).strip() == str(b).strip()


def _solver_text(record: GlobalProvenance) -> str:
    names = {"cabledyn": "CableDyn", "orcaflex": "OrcaFlex"}
    if record.solver is None:
        return ""
    text = names.get(record.solver, record.solver)
    if record.solver_version:
        text += f" {record.solver_version}"
    if record.host:
        hosts = {"openfast": "OpenFAST", "fast.farm": "FAST.Farm", "capi": "C API"}
        host = hosts.get(record.host, record.host)
        text += f" ({host}" + (
            f" {record.host_version})" if record.host_version else ")"
        )
    return text


def _xyz_text(xyz: tuple[float, float, float] | None) -> str:
    return "?" if xyz is None else "(" + ", ".join(f"{v:.6g}" for v in xyz) + ") m"


def _line_text(record: LineWaveRecord) -> str:
    parts = []
    out = record.out_of_grid
    if out is not None and (out.n_nodes_max is None or out.n_nodes_max > 0):
        count = "nodes" if out.n_nodes_max is None else f"{out.n_nodes_max} node(s)"
        text = f"{count} outside the wave grid"
        if out.first_time_s is not None:
            text += f" from t = {out.first_time_s:g} s"
        if out.deepest_xyz_m is not None:
            text += f", deepest at {_xyz_text(out.deepest_xyz_m)}"
        if out.shallowest_xyz_m is not None:
            text += f", shallowest at {_xyz_text(out.shallowest_xyz_m)}"
        ratio = out.weighted_velocity_ratio_max
        text += (
            ", weighted velocity ratio not recorded"
            if ratio is None
            else f", weighted velocity ratio up to {ratio:.3g}"
        )
        parts.append(text)
    if record.resolution_flags:
        parts.append("resolution flags: " + "; ".join(record.resolution_flags))
    return "; ".join(parts) if parts else "inside the wave grid, no resolution flags"


# --------------------------------------------------------------------------- #
# CableDyn provenance file                                                    #
# --------------------------------------------------------------------------- #
def provenance_sidecar(out_root: str | Path) -> Path:
    """The provenance file CableDyn writes for an output root."""
    return Path(f"{out_root}.CD.provenance.json")


class _Fields:
    """Typed access to one JSON object, naming the key path in errors."""

    def __init__(self, data: Any, where: str, path: Path) -> None:
        if not isinstance(data, dict):
            raise CableSchemaError(f"{path.name}: {where} must be a JSON object")
        self.data: dict[str, Any] = data
        self.where = where
        self.path = path

    def _error(self, key: str, what: str) -> CableSchemaError:
        value = self.data.get(key)
        return CableSchemaError(
            f"{self.path.name}: {self.where}.{key} must be {what} or null, "
            f"not {value!r}"
        )

    def text(self, key: str, choices: Sequence[str] | None = None) -> str | None:
        value = self.data.get(key)
        if value is None:
            return None
        if not isinstance(value, str):
            raise self._error(key, "a string")
        if choices is not None and value not in choices:
            raise CableSchemaError(
                f"{self.path.name}: {self.where}.{key} is {value!r}; "
                f"{PROVENANCE_SCHEMA} allows {', '.join(repr(c) for c in choices)}"
            )
        return value

    def integer(self, key: str) -> int | None:
        value = self.data.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise self._error(key, "an integer")
        return value

    def number(self, key: str) -> float | None:
        value = self.data.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise self._error(key, "a number")
        if not math.isfinite(value):
            raise self._error(key, "a finite number")
        return float(value)

    def point(self, key: str) -> tuple[float, float, float] | None:
        value = self.data.get(key)
        if value is None:
            return None
        if (
            not isinstance(value, list)
            or len(value) != 3
            or any(
                isinstance(v, bool)
                or not isinstance(v, int | float)
                or not math.isfinite(v)
                for v in value
            )
        ):
            raise self._error(key, "a list of three finite numbers")
        return (float(value[0]), float(value[1]), float(value[2]))

    def child(self, key: str) -> _Fields | None:
        value = self.data.get(key)
        if value is None:
            return None
        return _Fields(value, f"{self.where}.{key}", self.path)


def read_cabledyn_provenance(path: str | Path) -> GlobalProvenance:
    """Read and check a CableDyn provenance file (``<root>.CD.provenance.json``).

    The check is strict on what the schema defines and tolerant of the rest:
    every defined field must have its type (or be ``null``), an enumerated
    field one of its values, and ``schema`` must be
    :data:`PROVENANCE_SCHEMA`; keys the schema does not define are ignored, so
    a later CableDyn may add fields. A record with ``status`` ``"init"`` (the
    run did not finish) is read with an
    :class:`~cablexsec.provenance.UnfinishedRunWarning`.

    Raises
    ------
    FileNotFoundError
        When the file does not exist.
    cablexsec.exceptions.CableSchemaError
        For a file that is not JSON, another schema or schema version, or a
        field of the wrong type or value.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"CableDyn provenance file not found: {p}")
    raw = p.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CableSchemaError(
            f"{p.name}: not a JSON provenance record ({error})"
        ) from None
    top = _Fields(data, "record", p)
    schema = top.data.get("schema")
    if not isinstance(schema, str):
        raise CableSchemaError(
            f"{p.name}: no 'schema' string; a CableDyn provenance record names "
            f"{PROVENANCE_SCHEMA!r}"
        )
    if schema != PROVENANCE_SCHEMA:
        if schema.startswith(_SCHEMA_FAMILY):
            raise CableSchemaError(
                f"{p.name}: schema {schema!r}; this CableXSec reads "
                f"{PROVENANCE_SCHEMA!r}. Use a CableXSec release that reads "
                "this version, or rerun with a CableDyn that writes version 1."
            )
        raise CableSchemaError(
            f"{p.name}: schema {schema!r} is not a CableDyn provenance record "
            f"({PROVENANCE_SCHEMA!r})"
        )
    status = top.text("status", _STATUSES)
    waves = _waves(top.child("waves"))
    grid_fields = top.child("grid")
    grid = (
        None
        if grid_fields is None
        else WaveGrid(
            nx=grid_fields.integer("nx"),
            ny=grid_fields.integer("ny"),
            nz=grid_fields.integer("nz"),
            x_half_width_m=grid_fields.number("x_half_width"),
            y_half_width_m=grid_fields.number("y_half_width"),
            z_depth_m=grid_fields.number("z_depth"),
            wave_grid_check=grid_fields.text("wave_grid_check", _GRID_CHECKS),
        )
    )
    raw_lines = top.data.get("lines")
    lines: tuple[LineWaveRecord, ...] | None = None
    if raw_lines is not None:
        if not isinstance(raw_lines, list):
            raise CableSchemaError(f"{p.name}: record.lines must be a list or null")
        lines = tuple(
            _line_record(_Fields(item, f"record.lines[{i}]", p))
            for i, item in enumerate(raw_lines)
        )
    notes: list[str] = []
    if status == "init":
        notes.append(
            "the record has status 'init': the run did not finish, so its "
            "findings cover only the part of the run before it stopped"
        )
        warnings.warn(
            f"{p.name}: status 'init': the CableDyn run did not finish; its "
            "wave-kinematics findings cover only the part before it stopped",
            UnfinishedRunWarning,
            stacklevel=2,
        )
    return GlobalProvenance(
        origin="sidecar",
        solver="cabledyn",
        solver_version=top.text("cabledyn_version"),
        host=top.text("host", _HOSTS),
        host_version=top.text("host_version"),
        status=status,
        waves=waves,
        grid=grid,
        lines=lines,
        origin_file=str(p.resolve()),
        origin_sha256=hashlib.sha256(raw).hexdigest(),
        notes=tuple(notes),
    )


def _waves(fields: _Fields | None) -> WaveRecord:
    if fields is None:
        return WaveRecord()
    seed_value = fields.data.get("wave_seed")
    seed: tuple[int | str, ...] | None = None
    if seed_value is not None:
        if not isinstance(seed_value, list) or any(
            isinstance(s, bool) or not isinstance(s, int | str) for s in seed_value
        ):
            raise CableSchemaError(
                f"{fields.path.name}: {fields.where}.wave_seed must be a list of "
                f"integers or strings, or null, not {seed_value!r}"
            )
        seed = tuple(seed_value)
    fingerprint = fields.text("component_fingerprint")
    if fingerprint is not None:
        if not _FINGERPRINT.fullmatch(fingerprint):
            raise CableSchemaError(
                f"{fields.path.name}: {fields.where}.component_fingerprint must be "
                f"16 hexadecimal digits (a 64-bit FNV-1a hash), or null, not "
                f"{fingerprint!r}"
            )
        fingerprint = fingerprint.lower()
    return WaveRecord(
        route=fields.text("route", _ROUTES),
        seed=seed,
        source_file=fields.text("source_file"),
        component_fingerprint=fingerprint,
        wave_mod=fields.integer("wave_mod"),
        hs_m=fields.number("wave_hs"),
        tp_s=fields.number("wave_tp"),
        direction_deg=fields.number("wave_dir_deg"),
        direction_mod=fields.integer("wave_dir_mod"),
        n_components=fields.integer("n_components"),
        dt_s=fields.number("wave_dt"),
        t_max_s=fields.number("wave_tmax"),
        effective_water_depth_m=fields.number("effective_water_depth"),
        wave_kin_tol=fields.number("wave_kin_tol"),
    )


def _line_record(fields: _Fields) -> LineWaveRecord:
    identifier = fields.data.get("id")
    if identifier is not None and (
        isinstance(identifier, bool) or not isinstance(identifier, int | str)
    ):
        raise CableSchemaError(
            f"{fields.path.name}: {fields.where}.id must be an integer or a "
            f"string, or null, not {identifier!r}"
        )
    out = fields.child("out_of_grid")
    flags = fields.data.get("resolution_flags")
    if flags is not None and (
        not isinstance(flags, list) or any(not isinstance(f, str) for f in flags)
    ):
        raise CableSchemaError(
            f"{fields.path.name}: {fields.where}.resolution_flags must be a list "
            f"of strings or null, not {flags!r}"
        )
    return LineWaveRecord(
        line_id=identifier,
        n_nodes=fields.integer("n_nodes"),
        out_of_grid=None
        if out is None
        else OutOfGrid(
            n_nodes_max=out.integer("n_nodes_max"),
            first_time_s=out.number("first_time"),
            deepest_xyz_m=out.point("deepest_xyz"),
            shallowest_xyz_m=out.point("shallowest_xyz"),
            weighted_velocity_ratio_max=out.number("weighted_velocity_ratio_max"),
        ),
        resolution_flags=tuple(flags or ()),
        dropped_velocity_variance_max=fields.number("dropped_velocity_variance_max"),
        dropped_acceleration_variance_max=fields.number(
            "dropped_acceleration_variance_max"
        ),
    )


# --------------------------------------------------------------------------- #
# CableDyn run log                                                            #
# --------------------------------------------------------------------------- #
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?"
_XYZ = rf"\(x, y, z\) = \(({_NUM}), ({_NUM}), ({_NUM})\) m"
_COVERAGE = re.compile(
    r"CableDyn mooring module: (?P<n>\d+) of the (?P<nwet>\d+) CableDyn sampling "
    r"nodes in the water lie outside the SeaState wave-kinematics grid at "
    rf"t = (?P<t>{_NUM}) s(?P<rest>.*?)(?=CableDyn mooring module:|$)"
)
_RESOLUTION = re.compile(
    r"CableDyn mooring module: the SeaState wave-kinematics grid has "
    r"(?P<grid>.+?) under (?P<sea>.+?), which vary along that axis: .*? "
    r"(?P<n>\d+) of the (?P<nwet>\d+) CableDyn sampling nodes in the water lie "
    r"between grid points there\.(?P<rest>.*?)(?=CableDyn mooring module:|$)"
)
_BY_LINE_COVERAGE = re.compile(r" By line: (.*?)\.(?= Farthest:| In the SeaState)")
_BY_LINE_RESOLUTION = re.compile(r" By line: (.*?)\.(?= A grid with)")
_ITEM = re.compile(
    rf"^(?P<label>.+?), (?P<n>\d+) nodes?, (?:at {_XYZ}|deepest at {_XYZ}, "
    rf"shallowest at {_XYZ})$"
)
_MORE = re.compile(r"^and (\d+) more$")
_LINE_LABEL = re.compile(r"^line (\d+)$")
_WARN_MODE = "(OPTIONS waveGridCheck warn;"
_HYPHEN_BREAK = re.compile(r"(?<=[A-Za-z])- (?=[A-Za-z])")
_CABLEDYN_VERSION = re.compile(r"Running CableDyn \(v?([0-9][^,\s)]*)")
_HOST_VERSION = {
    "fast.farm": re.compile(r"FAST\.Farm-v?([0-9][\w.\-+]*)"),
    "openfast": re.compile(r"OpenFAST-v?([0-9][\w.\-+]*)"),
}


def _label_id(label: str) -> int | str:
    """The deck ``LINES`` id of a message label ``line <id>``, else the label."""
    match = _LINE_LABEL.match(label)
    return int(match[1]) if match else label


def _float(token: str) -> float:
    return float(token.replace("D", "E").replace("d", "e"))


@dataclass
class _LogLine:
    """A line's findings gathered over the messages of a log."""

    n_max: int = 0
    first_time: float | None = None
    deepest: tuple[float, float, float] | None = None
    shallowest: tuple[float, float, float] | None = None
    outside: bool = False
    flags: list[str] = field(default_factory=list)


def _by_line_items(
    text: str, lines: dict[str, _LogLine], *, time_s: float | None, flag: str | None
) -> bool:
    """Merge one message's per-line list; ``False`` when it is cut short."""
    complete = True
    for item in text.split("; "):
        item = item.strip()
        if _MORE.match(item):
            complete = False
            continue
        match = _ITEM.match(item)
        if match is None:
            complete = False
            continue
        values = [g for g in match.groups()[2:] if g is not None]
        points = [
            (_float(values[i]), _float(values[i + 1]), _float(values[i + 2]))
            for i in range(0, len(values), 3)
        ]
        deepest, shallowest = points[0], points[-1]
        entry = lines.setdefault(match["label"], _LogLine())
        if flag is not None:
            if flag not in entry.flags:
                entry.flags.append(flag)
            continue
        entry.outside = True
        entry.n_max = max(entry.n_max, int(match["n"]))
        if time_s is not None and (
            entry.first_time is None or time_s < entry.first_time
        ):
            entry.first_time = time_s
        if entry.deepest is None or deepest[2] < entry.deepest[2]:
            entry.deepest = deepest
        if entry.shallowest is None or shallowest[2] > entry.shallowest[2]:
            entry.shallowest = shallowest
    return complete


def read_cabledyn_log(path: str | Path) -> GlobalProvenance:
    """Recover what a CableDyn run log says about the wave grid.

    A fallback for runs without a provenance file. The log of an OpenFAST or
    FAST.Farm run (its screen output) holds CableDyn's wave-grid messages: the
    nodes outside the SeaState grid, with the time and, line by line, their
    number and the deepest and shallowest of them; and the grid's resolution
    across the waves, with the lines whose nodes lie between grid points.
    Lines wrapped by the host are joined before the messages are read. The
    record lists the lines the messages name; a message that names no lines,
    or cuts its list short (``and N more``), leaves the others unknown
    (``lines_complete`` ``False``). The log gives no spectrally weighted
    velocity ratio, so every node outside counts for the policy.

    A log without wave-grid messages gives no grid findings: it may come from
    a run that passed the checks or from a CableDyn without them, so the wave
    route stays unknown.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"run log not found: {p}")
    raw = p.read_bytes()
    # One line of text: the host wraps long messages at spaces (and some
    # viewers after a hyphen, "wave-" / "kinematics").
    text = " ".join(raw.decode("utf-8", errors="replace").split())
    text = _HYPHEN_BREAK.sub("-", text)
    lines: dict[str, _LogLine] = {}
    complete = True
    modes: set[str] = set()
    found = False
    stopped = False
    for match in _COVERAGE.finditer(text):
        found = True
        rest = match["rest"]
        modes.add("warn" if _WARN_MODE in rest or "(warned once)" in rest else "error")
        stopped |= "set waveGridCheck warn in the OPTIONS" in rest
        by_line = _BY_LINE_COVERAGE.search(rest)
        if by_line is None:
            complete = False  # a CableDyn that did not list the lines
            continue
        complete &= _by_line_items(
            by_line[1], lines, time_s=_float(match["t"]), flag=None
        )
    for match in _RESOLUTION.finditer(text):
        found = True
        rest = match["rest"]
        modes.add("warn" if _WARN_MODE in rest else "error")
        stopped |= "set waveGridCheck warn in the OPTIONS" in rest
        flag = f"{match['grid']} under {match['sea']}"
        by_line = _BY_LINE_RESOLUTION.search(rest)
        if by_line is None:
            complete = False
            continue
        complete &= _by_line_items(by_line[1], lines, time_s=None, flag=flag)

    version = _CABLEDYN_VERSION.search(text)
    host = (
        "fast.farm"
        if "FAST.Farm" in text
        else "openfast"
        if "OpenFAST" in text
        else None
    )
    host_version = None
    if host is not None:
        hit = _HOST_VERSION[host].search(text)
        host_version = hit[1] if hit else None
    notes = [
        "from the run log: only what CableDyn's wave-grid messages state; no "
        "spectrally weighted velocity ratio"
    ]
    if not found:
        notes.append(
            "the log has no wave-grid message: the run passed the checks or "
            "predates them, so the wave route is not known"
        )
    elif not complete:
        notes.append(
            "a wave-grid message names only some lines (or none): the other "
            "lines are not known"
        )
    if stopped:
        notes.append("CableDyn stopped the run at its wave-grid check")
    if "CableDyn" not in text:
        notes.append("the log does not mention CableDyn")
    records = tuple(
        LineWaveRecord(
            line_id=_label_id(label),
            out_of_grid=OutOfGrid(
                n_nodes_max=entry.n_max,
                first_time_s=entry.first_time,
                deepest_xyz_m=entry.deepest,
                shallowest_xyz_m=entry.shallowest,
            )
            if entry.outside
            else None,
            resolution_flags=tuple(entry.flags),
        )
        for label, entry in lines.items()
    )
    return GlobalProvenance(
        origin="log",
        solver="cabledyn" if "CableDyn" in text else None,
        solver_version=version[1] if version else None,
        host=host,
        host_version=host_version,
        status=None,
        waves=WaveRecord(route="seastate_grid" if found else None),
        grid=WaveGrid(wave_grid_check="warn" if modes == {"warn"} else "error")
        if found
        else None,
        lines=records if found else None,
        lines_complete=complete,
        origin_file=str(p.resolve()),
        origin_sha256=hashlib.sha256(raw).hexdigest(),
        notes=tuple(notes),
    )


# --------------------------------------------------------------------------- #
# Discovery and declared records                                              #
# --------------------------------------------------------------------------- #
def cabledyn_provenance(
    out_root: str | Path,
    *,
    log: str | Path | None = None,
    host: str | None = None,
) -> GlobalProvenance:
    """The provenance of a CableDyn run: its file, else its log, else unknown.

    ``<out_root>.CD.provenance.json`` is read when it exists, and the log is
    then not needed (a note records that it was not read). Without it the
    log, when given, is read with :func:`read_cabledyn_log`. Without either
    the record holds only what the output shows: the solver (CableDyn) and,
    with ``host``, the program it ran in; every other field is unknown.
    """
    sidecar = provenance_sidecar(out_root)
    if sidecar.is_file():
        record = read_cabledyn_provenance(sidecar)
        if log is not None:
            record = replace(
                record,
                notes=(
                    *record.notes,
                    f"run log {Path(log).name} not read: the provenance file "
                    "takes precedence",
                ),
            )
        return record
    if log is not None:
        record = read_cabledyn_log(log)
        if record.host is None and host is not None:
            record = replace(record, host=host)
        if record.solver is None:
            record = replace(record, solver="cabledyn")
        return record
    return GlobalProvenance(
        origin="output",
        solver="cabledyn",
        host=host,
        notes=(f"no {sidecar.name} next to the output and no run log given",),
    )


_SOLVER_PATTERNS = (
    (
        "orcaflex",
        re.compile(r"\bOrcaFlex(?:\s+(?:version\s+)?v?(\d+(?:\.\d+)*[a-z]?))?", re.I),
    ),
    (
        "cabledyn",
        re.compile(
            r"\bCableDyn(?:\s+\(?(?:version\s+)?v?(\d+(?:\.\d+)+[\w+-]*))?", re.I
        ),
    ),
)


def solver_from_text(text: str) -> tuple[str, str | None] | None:
    """Recognise a solver name and version in a line of text.

    ``"OrcaFlex 11.6e"`` gives ``("orcaflex", "11.6e")``, ``"CableDyn
    v0.4.3"`` gives ``("cabledyn", "0.4.3")``; a name without a version gives
    ``None`` for it; text naming neither gives ``None``.
    """
    for name, pattern in _SOLVER_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            return name, match[1]
    return None


def declared_provenance(
    declaration: str | GlobalProvenance | None, *, comments: Sequence[str] = ()
) -> GlobalProvenance:
    """The provenance of an exported history (CSV or ASCII columns).

    A :class:`GlobalProvenance` passes through. A string declares the solver
    (``"OrcaFlex 11.6e"``; any other text is kept as the solver name). Without
    a declaration the export's comment lines are searched for a solver name
    and version. An export records no wave route or per-line wave findings,
    so those fields stay unknown.
    """
    if isinstance(declaration, GlobalProvenance):
        return declaration
    if declaration is not None:
        if not isinstance(declaration, str) or not declaration.strip():
            raise CableSchemaError(
                "global_provenance must be a GlobalProvenance, a nonempty solver "
                f"declaration such as 'OrcaFlex 11.6e', or None: {declaration!r}"
            )
        found = solver_from_text(declaration)
        solver, version = found if found else (declaration.strip(), None)
        return GlobalProvenance(
            origin="declared",
            solver=solver,
            solver_version=version,
            notes=("the export records no wave route or per-line wave findings",),
        )
    for line in comments:
        found = solver_from_text(line)
        if found is not None:
            return GlobalProvenance(
                origin="declared",
                solver=found[0],
                solver_version=found[1],
                notes=(
                    "solver from the export's comment lines; the export records "
                    "no wave route or per-line wave findings",
                ),
            )
    return GlobalProvenance(
        origin="none",
        notes=("the export names no solver and none was declared",),
    )


# --------------------------------------------------------------------------- #
# Policy                                                                      #
# --------------------------------------------------------------------------- #
def _check_options(check: str, tolerance: float) -> None:
    if check not in _GRID_CHECKS:
        raise CableSchemaError(f"wave_grid_check must be 'error' or 'warn': {check!r}")
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, int | float)
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise CableSchemaError(
            f"wave_grid_tolerance must be a finite number >= 0: {tolerance!r}"
        )


def assess_wave_kinematics(
    provenance: GlobalProvenance,
    line_id: int | str,
    *,
    wave_grid_check: WaveGridCheck = "error",
    wave_grid_tolerance: float = DEFAULT_WAVE_GRID_TOLERANCE,
) -> WaveKinematicsAssessment:
    """The policy outcome for the analysed line, without acting on it."""
    _check_options(wave_grid_check, wave_grid_tolerance)
    others = tuple(
        str(item.line_id)
        for item in provenance.lines or ()
        if item.affected and not _same_id(item.line_id, line_id)
    )
    record = provenance.line(line_id)
    base: dict[str, Any] = {
        "line_id": line_id,
        "check": wave_grid_check,
        "tolerance": float(wave_grid_tolerance),
        "other_lines_affected": others,
    }
    notes = []
    if others:
        notes.append(
            "other lines with nodes outside the wave grid or resolution flags "
            f"(recorded, not acted on): {', '.join(others)}"
        )
    if record is None:
        known = provenance.lines is not None and provenance.lines_complete
        if known:
            return WaveKinematicsAssessment(status="pass", notes=tuple(notes), **base)
        if provenance.waves.route in ("none", "deck", "seastate_spectral"):
            # No grid kinematics on the line: nothing for the grid policy.
            return WaveKinematicsAssessment(status="pass", notes=tuple(notes), **base)
        notes.insert(
            0,
            f"the record does not say whether line {line_id} had nodes outside "
            "the wave grid or resolution flags",
        )
        return WaveKinematicsAssessment(status="unknown", notes=tuple(notes), **base)
    reasons = []
    out = record.out_of_grid
    if out is not None and (out.n_nodes_max is None or out.n_nodes_max > 0):
        ratio = out.weighted_velocity_ratio_max
        if ratio is None or ratio > wave_grid_tolerance:
            reasons.append(_line_text(replace(record, resolution_flags=())))
        else:
            notes.insert(
                0,
                f"line {line_id}: {_line_text(replace(record, resolution_flags=()))}"
                f", within the tolerance {wave_grid_tolerance:g}",
            )
    if record.resolution_flags:
        reasons.append("resolution flags: " + "; ".join(record.resolution_flags))
    return WaveKinematicsAssessment(
        status="affected" if reasons else "pass",
        reasons=tuple(reasons),
        notes=tuple(notes),
        **base,
    )


def check_wave_kinematics(
    provenance: GlobalProvenance,
    line_id: int | str,
    *,
    wave_grid_check: WaveGridCheck = "error",
    wave_grid_tolerance: float = DEFAULT_WAVE_GRID_TOLERANCE,
    where: str = "",
    stacklevel: int = 2,
) -> WaveKinematicsAssessment:
    """Apply the wave-grid policy to the analysed line of a run.

    The line is affected when the record shows nodes of it outside the wave
    grid whose largest spectrally weighted velocity ratio exceeds
    ``wave_grid_tolerance`` (any node outside when the ratio is not
    recorded), or a grid resolution flag on it. An affected line raises
    :class:`~cablexsec.exceptions.WaveKinematicsError` under
    ``wave_grid_check="error"`` (the default) and warns
    (:class:`~cablexsec.provenance.WaveKinematicsWarning`) under ``"warn"``.
    Other lines never act; a record that does not cover the line gives the
    status ``"unknown"`` and passes.

    Parameters
    ----------
    provenance : GlobalProvenance
        The run's record.
    line_id : int or str
        The analysed line (deck ``LINES`` id).
    wave_grid_check : {"error", "warn"}
        What an affected line does.
    wave_grid_tolerance : float
        Largest accepted spectrally weighted velocity ratio of the line's
        nodes outside the grid (default
        :data:`DEFAULT_WAVE_GRID_TOLERANCE`).
    where : str
        Prefix of the message (the run and its output).

    Returns
    -------
    WaveKinematicsAssessment
    """
    assessment = assess_wave_kinematics(
        provenance,
        line_id,
        wave_grid_check=wave_grid_check,
        wave_grid_tolerance=wave_grid_tolerance,
    )
    if assessment.status != "affected":
        return assessment
    prefix = f"{where}: " if where else ""
    source = Path(provenance.origin_file).name if provenance.origin_file else "record"
    message = (
        f"{prefix}line {line_id} took wave kinematics from the wave grid where "
        f"they are not valid ({source}): {'; '.join(assessment.reasons)}. Its "
        "tension and curvature histories carry the error. Rerun the global "
        "analysis with a grid that covers and resolves the line, or with "
        "grid-free wave kinematics on the lines"
    )
    if wave_grid_check == "error":
        raise WaveKinematicsError(
            message + "; or pass wave_grid_check='warn' to read the run anyway, or "
            "raise wave_grid_tolerance if the weighted velocity ratio is acceptable."
        )
    warnings.warn(message + ".", WaveKinematicsWarning, stacklevel=stacklevel)
    return assessment


def unknown_runs_note(records: Mapping[str, GlobalProvenance]) -> str | None:
    """The one report note for the runs whose wave provenance is unknown."""
    unknown = [name for name, record in records.items() if not record.known]
    if not unknown:
        return None
    return (
        f"global-analysis provenance unknown for {len(unknown)} of "
        f"{len(records)} run(s) ({', '.join(unknown)}): no CableDyn provenance "
        "file and no run log naming the wave grid, so their wave route and "
        "per-line wave-grid findings are not recorded"
    )
