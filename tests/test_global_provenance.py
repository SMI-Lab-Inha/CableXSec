# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""Global-analysis provenance: the CableDyn record, the run log and the policy.

``tests/data/provenance`` holds one CableDyn provenance record
(``<name>.CD.provenance.json``, schema ``cabledyn.provenance/1``) per case of
the wave-grid policy, with the analysed cable as line 1 and two mooring lines
2 and 3, and run logs with CableDyn's wave-grid messages as an OpenFAST run
prints them (wrapped at about 100 columns, once after a hyphen).
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import shutil
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_cabledyn_reader import _bending_case, _write_case
from test_sea_state_batch import _runs

import cablexsec as cx
from cablexsec._project_codec import pack, unpack
from cablexsec.analysis.sea_state_batch import (
    SeaStateBatchOptions,
    SeaStateRun,
    SectionRequest,
    load_batch_spec,
    run_sea_state_batch,
)
from cablexsec.cli import batch_main
from cablexsec.exceptions import (
    CableInputError,
    CableSchemaError,
    WaveKinematicsError,
)
from cablexsec.io.cabledyn import read_cabledyn_sections
from cablexsec.io.cabledyn_components import read_cabledyn_station_table
from cablexsec.io.global_provenance import (
    DEFAULT_WAVE_GRID_TOLERANCE,
    PROVENANCE_SCHEMA,
    GlobalProvenance,
    assess_wave_kinematics,
    cabledyn_provenance,
    check_wave_kinematics,
    declared_provenance,
    provenance_sidecar,
    read_cabledyn_log,
    read_cabledyn_provenance,
    solver_from_text,
)
from cablexsec.provenance import UnfinishedRunWarning, WaveKinematicsWarning

pytestmark = pytest.mark.analytical_sanity

DATA = Path(__file__).parent / "data" / "provenance"


def _sidecar(name: str) -> Path:
    return DATA / f"{name}.CD.provenance.json"


def _driver_sidecar(root) -> Path:
    """The record CableDyn's standalone driver writes beside <root>.out."""
    path = provenance_sidecar(Path(f"{root}.out"))
    assert path.name == f"{Path(root).name}.CD.provenance.json"
    return path


def _quiet_check(record, line_id, **options):
    """check_wave_kinematics, failing on any warning it gives."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return check_wave_kinematics(record, line_id, **options)


# --------------------------------------------------------------------------- #
# Schema                                                                      #
# --------------------------------------------------------------------------- #
def test_full_record_is_read_and_extra_keys_are_ignored():
    path = _sidecar("grid_clean")
    record = read_cabledyn_provenance(path)
    assert record.origin == "sidecar"
    assert (record.solver, record.solver_version) == ("cabledyn", "0.4.4")
    assert (record.host, record.host_version) == ("openfast", "4.1.2")
    assert record.status == "complete"
    assert record.waves.route == "seastate_grid"
    # a coupled run: no seed, Hs, Tp or input file; the fingerprint is the
    # identity of the sea
    assert record.waves.seed is None
    assert record.waves.hs_m is None and record.waves.source_file is None
    assert record.waves.component_fingerprint == "9f3c2a71b4e05d18"
    assert record.waves.identity == "components 9f3c2a71b4e05d18"
    assert "waves seastate_grid, components 9f3c2a71b4e05d18;" in record.summary(1)
    assert record.waves.n_components == 2400
    assert record.waves.wave_kin_tol is None
    assert record.grid is not None
    assert (record.grid.nx, record.grid.ny, record.grid.nz) == (40, 40, 16)
    assert record.grid.wave_grid_check == "error"
    assert [line.line_id for line in record.lines] == [1, 2, 3]
    assert record.line(1).n_nodes == 101
    assert record.unknown_fields == ()
    assert record.known
    assert record.origin_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    # the JSON form keeps the CableDyn field names and survives json.dumps
    out = json.loads(json.dumps(record.to_record()))
    assert out["waves"]["wave_seed"] is None
    assert out["waves"]["component_fingerprint"] == "9f3c2a71b4e05d18"
    assert out["lines"][0]["id"] == 1
    assert out["unknown"] == []
    assert "producer" not in out
    # it returns from the batch's worker processes with the histories
    assert pickle.loads(pickle.dumps(record)) == record


def test_standalone_record_gives_the_seed_and_the_fingerprint():
    record = read_cabledyn_provenance(_sidecar("standalone_deck"))
    assert (record.host, record.waves.route) == ("standalone", "deck")
    assert record.waves.seed == (123456789, "RANLUX")
    assert (record.waves.hs_m, record.waves.tp_s) == (4.0, 10.0)
    assert record.waves.source_file == "lw24.dat"
    # read case-insensitively, recorded in lower case
    assert record.waves.component_fingerprint == "0a1b2c3d4e5f6071"
    assert record.unknown_fields == ()
    assert (
        "waves deck, seed 123456789, RANLUX (components 0a1b2c3d4e5f6071), "
        "from lw24.dat" in record.summary(1)
    )
    assert _quiet_check(record, 1).status == "pass"


def test_another_schema_version_is_refused_by_name():
    with pytest.raises(CableSchemaError, match=r"cabledyn\.provenance/2.*reads"):
        read_cabledyn_provenance(_sidecar("schema_v2"))


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ('{"schema": "moordyn.provenance/1"}', "not a CableDyn provenance record"),
        ('{"cabledyn_version": "0.4.4"}', "no 'schema' string"),
        ("[1, 2]", "must be a JSON object"),
        ("{not json", "not a JSON provenance record"),
    ],
)
def test_a_file_that_is_not_a_record_is_refused(tmp_path, content, match):
    path = tmp_path / "r.CD.provenance.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(CableSchemaError, match=match):
        read_cabledyn_provenance(path)


@pytest.mark.parametrize(
    ("name", "match"),
    [
        ("bad_type", r"record\.lines\[0\]\.n_nodes must be an integer"),
        ("bad_route", r"record\.waves\.route is 'seastate_mesh'"),
        ("bad_fingerprint", r"component_fingerprint must be 16 hexadecimal"),
    ],
)
def test_field_types_and_values_are_checked(name, match):
    with pytest.raises(CableSchemaError, match=match):
        read_cabledyn_provenance(_sidecar(name))


def test_null_fields_are_unknown_not_errors(tmp_path):
    path = tmp_path / "r.CD.provenance.json"
    path.write_text(
        json.dumps(
            {
                "schema": PROVENANCE_SCHEMA,
                "cabledyn_version": None,
                "host": None,
                "waves": {"route": "seastate_grid", "wave_seed": None},
                "grid": None,
                "lines": None,
                "status": None,
            }
        ),
        encoding="utf-8",
    )
    record = read_cabledyn_provenance(path)
    assert record.unknown_fields == (
        "solver_version",
        "host",
        "sea_identity",
        "lines",
    )
    assessment = _quiet_check(record, 1)
    assert assessment.status == "unknown"


def test_an_unfinished_run_warns():
    with pytest.warns(UnfinishedRunWarning, match="did not finish"):
        record = read_cabledyn_provenance(_sidecar("init"))
    assert record.status == "init"
    assert "the run did not finish" in record.summary(1)


def test_a_stopped_restarted_run_warns_and_keeps_its_record():
    with pytest.warns(UnfinishedRunWarning, match="ended on an error"):
        record = read_cabledyn_provenance(_sidecar("stopped_restart"))
    assert record.status == "stopped"
    assert record.restarted_from_s == 1200.0
    assert record.to_record()["restarted_from"] == 1200.0
    assert [line.line_id for line in record.lines] == [1, 2, 3]
    summary = record.summary(1)
    assert "the run did not finish" in summary
    assert "restarted from t = 1200 s" in summary


def test_null_point_components_are_read():
    record = read_cabledyn_provenance(_sidecar("null_xyz"))
    out = record.line(1).out_of_grid
    assert out.deepest_xyz_m == (262.1, None, -35.2)
    assert out.shallowest_xyz_m is None
    with pytest.raises(WaveKinematicsError, match=r"deepest at \(262\.1, \?, -35\.2\)"):
        check_wave_kinematics(record, 1)


def test_a_record_in_windows_1252_is_read_with_a_note():
    record = read_cabledyn_provenance(_sidecar("cp1252"))
    assert record.waves.source_file == "Seegang_ö.dat"
    assert any("not UTF-8" in note for note in record.notes)


@pytest.mark.parametrize(
    ("result", "record", "host"),
    [
        ("x3.CD.out", "x3.CD.provenance.json", "openfast"),
        ("farm.FarmCD.out", "farm.FarmCD.provenance.json", "fast.farm"),
        ("lw24.out", "lw24.CD.provenance.json", "standalone"),
    ],
)
def test_the_record_is_found_beside_each_result_file(tmp_path, result, record, host):
    result_file = tmp_path / result
    assert provenance_sidecar(result_file) == tmp_path / record
    bare = cabledyn_provenance(result_file)
    assert (bare.origin, bare.solver, bare.host) == ("output", "cabledyn", host)
    assert record in bare.notes[0]
    source = DATA / "farm.FarmCD.provenance.json" if "Farm" in result else None
    shutil.copy(source or _sidecar("grid_clean"), tmp_path / record)
    found = cabledyn_provenance(result_file)
    assert found.origin == "sidecar"
    assert Path(found.origin_file).name == record


# --------------------------------------------------------------------------- #
# Policy                                                                      #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("name", "status", "others"),
    [
        ("grid_clean", "pass", ()),
        ("grid_moorings_outside", "pass", ("2", "3")),
        ("grid_cable_outside", "affected", ("2",)),
        ("grid_cable_outside_deep", "pass", ()),
        ("grid_cable_no_ratio", "affected", ()),
        ("grid_cable_resolution", "affected", ()),
        # a coarse grid across the sea concerns every line in the water
        ("grid_mooring_resolution", "affected", ("2",)),
        ("spectral", "pass", ()),
    ],
)
def test_policy_outcome_for_the_analysed_line(name, status, others):
    record = read_cabledyn_provenance(_sidecar(name))
    assessment = assess_wave_kinematics(record, 1)
    assert assessment.status == status
    assert assessment.other_lines_affected == others
    assert assessment.tolerance == DEFAULT_WAVE_GRID_TOLERANCE
    assert bool(assessment.reasons) == (status == "affected")


def test_mooring_lines_outside_the_grid_pass_silently():
    record = read_cabledyn_provenance(_sidecar("grid_moorings_outside"))
    assessment = _quiet_check(record, 1)
    assert assessment.status == "pass"
    assert "recorded, not acted on" in assessment.notes[0]
    # the same record, read for a mooring line, passes too: its nodes outside
    # the grid lie deep, with a weighted velocity ratio below the tolerance
    assert _quiet_check(record, 2).status == "pass"
    with pytest.raises(WaveKinematicsError, match="line 2"):
        check_wave_kinematics(record, 2, wave_grid_tolerance=0.001)


def test_affected_line_is_refused_by_default_and_warned_on_request():
    record = read_cabledyn_provenance(_sidecar("grid_cable_outside"))
    with pytest.raises(WaveKinematicsError, match=r"line 1 .*0\.31") as caught:
        check_wave_kinematics(record, 1, where="x3.CD.out")
    message = str(caught.value)
    assert message.startswith("x3.CD.out: line 1")
    assert "grid_cable_outside.CD.provenance.json" in message
    assert "wave_grid_check='warn'" in message
    assert isinstance(caught.value, CableSchemaError)
    with pytest.warns(WaveKinematicsWarning, match="line 1") as caught_warnings:
        assessment = check_wave_kinematics(record, 1, wave_grid_check="warn")
    assert len(caught_warnings) == 1
    assert assessment.status == "affected"
    assert assessment.to_record()["reasons"] == list(assessment.reasons)


def test_tolerance_applies_to_the_weighted_velocity_ratio():
    deep = read_cabledyn_provenance(_sidecar("grid_cable_outside_deep"))
    passed = _quiet_check(deep, 1)
    assert passed.status == "pass"
    assert "within the tolerance 0.01" in passed.notes[0]
    with pytest.raises(WaveKinematicsError, match="0.004"):
        check_wave_kinematics(deep, 1, wave_grid_tolerance=0.001)
    near_surface = read_cabledyn_provenance(_sidecar("grid_cable_outside"))
    assert _quiet_check(near_surface, 1, wave_grid_tolerance=0.5).status == "pass"
    # without the ratio every node outside counts, whatever the tolerance
    no_ratio = read_cabledyn_provenance(_sidecar("grid_cable_no_ratio"))
    with pytest.raises(WaveKinematicsError, match="ratio not recorded"):
        check_wave_kinematics(no_ratio, 1, wave_grid_tolerance=1.0)


def test_a_resolution_flag_on_the_line_is_refused():
    record = read_cabledyn_provenance(_sidecar("grid_cable_resolution"))
    with pytest.raises(WaveKinematicsError, match="resolution flags: NY = 2"):
        check_wave_kinematics(record, 1, wave_grid_tolerance=1.0)


def test_unknown_provenance_passes_with_a_note():
    record = GlobalProvenance(origin="output", solver="cabledyn", notes=("none",))
    assessment = _quiet_check(record, 1)
    assert assessment.status == "unknown"
    assert "does not say whether line 1" in assessment.notes[0]
    assert not record.known
    assert record.summary(1).startswith("global-analysis provenance unknown")


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"wave_grid_check": "stop"}, "wave_grid_check"),
        ({"wave_grid_tolerance": -0.1}, "wave_grid_tolerance"),
        ({"wave_grid_tolerance": math.nan}, "wave_grid_tolerance"),
    ],
)
def test_policy_options_are_checked(options, match):
    record = read_cabledyn_provenance(_sidecar("grid_clean"))
    with pytest.raises(CableSchemaError, match=match):
        check_wave_kinematics(record, 1, **options)


# --------------------------------------------------------------------------- #
# Run log                                                                     #
# --------------------------------------------------------------------------- #
def test_log_with_mooring_lines_outside_the_grid():
    record = read_cabledyn_log(DATA / "moorings_warn.log.txt")
    assert record.origin == "log"
    assert (record.solver, record.solver_version) == ("cabledyn", "0.4.4")
    assert (record.host, record.host_version) == ("openfast", "4.1.2")
    assert record.waves.route == "seastate_grid"
    assert record.grid is not None and record.grid.wave_grid_check == "warn"
    # under waveGridCheck warn CableDyn warns once: a line not named in that
    # warning may have left the grid later, so the list is not complete
    assert not record.lines_complete
    assert [line.line_id for line in record.lines] == [2, 3]
    out = record.line(3).out_of_grid
    assert out.n_nodes_max == 18
    assert out.first_time_s == 0.0
    assert out.deepest_xyz_m == (367.78, 637.01, -200.01)
    assert out.shallowest_xyz_m == (126.09, 218.4, -121.47)
    assert out.weighted_velocity_ratio_max is None
    assessment = _quiet_check(record, 1)
    assert assessment.status == "unknown"
    assert assessment.other_lines_affected == ("2", "3")
    with pytest.raises(WaveKinematicsError, match="line 2 .*18 node"):
        check_wave_kinematics(record, 2)


@pytest.mark.parametrize("name", ["cable_resolution_error", "resolution_35b0c8f"])
def test_log_with_a_resolution_error_on_the_cable(name):
    record = read_cabledyn_log(DATA / f"{name}.log.txt")
    assert record.grid.wave_grid_check == "error"
    flag = "NY = 2 (3 points 250 m apart in y) under long-crested waves at 30 deg"
    assert record.line(1).resolution_flags == (flag,)
    assert record.resolution_findings == (flag,)
    assert record.line(1).out_of_grid is None
    assert any("stopped the run" in note for note in record.notes)
    with pytest.raises(WaveKinematicsError, match=f"{name}.log.txt"):
        check_wave_kinematics(record, 1)


def test_current_resolution_message_lists_every_line_in_the_water():
    record = read_cabledyn_log(DATA / "cable_resolution_error.log.txt")
    assert [line.line_id for line in record.lines] == [1, 2, 3]
    assert record.line(1).n_nodes is None
    assert record.lines_complete


def test_a_resolution_finding_affects_a_line_the_message_does_not_name():
    record = read_cabledyn_log(DATA / "wavemod6_resolution_warn.log.txt")
    (finding,) = record.resolution_findings
    assert "externally supplied wave kinematics (WaveMod 6)" in finding
    assert record.line(1) is None
    assert not record.lines_complete
    with pytest.raises(WaveKinematicsError, match="WaveMod 6") as caught:
        check_wave_kinematics(record, 1)
    assert "every line in the water" in str(caught.value)


@pytest.mark.parametrize("name", ["old_format", "truncated_warn"])
def test_log_that_does_not_name_every_line_leaves_the_line_unknown(name):
    record = read_cabledyn_log(DATA / f"{name}.log.txt")
    assert record.waves.route == "seastate_grid"
    assert not record.lines_complete
    assessment = _quiet_check(record, 1)
    assert assessment.status == "unknown"
    assert "not covered by the record" in record.summary(1)


def test_log_without_grid_messages_gives_no_wave_route():
    record = read_cabledyn_log(DATA / "clean.log.txt")
    assert record.waves.route is None
    assert record.lines is None
    assert not record.known
    assert _quiet_check(record, 1).status == "unknown"


def test_discovery_prefers_the_provenance_file_to_the_log(tmp_path):
    result = tmp_path / "x3.CD.out"
    record = cabledyn_provenance(result, log=DATA / "moorings_warn.log.txt")
    assert record.origin == "log"
    shutil.copy(_sidecar("grid_clean"), provenance_sidecar(result))
    record = cabledyn_provenance(result, log=DATA / "moorings_warn.log.txt")
    assert record.origin == "sidecar"
    assert "not read" in record.notes[-1]


# --------------------------------------------------------------------------- #
# CableDyn reader                                                             #
# --------------------------------------------------------------------------- #
def _case(tmp_path, root="pv"):
    nt = 11
    kappa = np.full(nt, 0.02)
    positions = _bending_case(kappa, np.zeros(nt), nt)
    return _write_case(tmp_path, positions, root=root)


def test_reader_without_a_record_carries_an_unknown_provenance(tmp_path):
    root, deck = _case(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", WaveKinematicsWarning)
        read = read_cabledyn_sections(root, deck, {"s": 4.0})
    assert read.provenance.origin == "output"
    assert read.provenance.host == "standalone"
    assert read.checks["wave_kinematics"]["status"] == "unknown"
    history = read.histories["s"]
    assert history.global_provenance is read.provenance
    assert any(
        "global-analysis provenance unknown" in item
        for item in history.provenance.limitations
    )
    series = history.to_load_case_series(0.01)
    assert series.global_provenance is read.provenance
    assert history.window(0.2).global_provenance is read.provenance


def test_reader_passes_a_run_whose_moorings_left_the_grid(tmp_path):
    root, deck = _case(tmp_path)
    shutil.copy(_sidecar("grid_moorings_outside"), _driver_sidecar(root))
    with warnings.catch_warnings():
        warnings.simplefilter("error", WaveKinematicsWarning)
        read = read_cabledyn_sections(root, deck, {"s": 4.0})
    check = read.checks["wave_kinematics"]
    assert check["status"] == "pass"
    assert check["other_lines_affected"] == ["2", "3"]
    assert read.provenance.origin == "sidecar"
    assert any(
        "line 1: inside the wave grid" in item
        for item in read.histories["s"].provenance.limitations
    )


def test_reader_refuses_or_warns_when_the_cable_left_the_grid(tmp_path):
    root, deck = _case(tmp_path)
    shutil.copy(_sidecar("grid_cable_outside"), _driver_sidecar(root))
    with pytest.raises(WaveKinematicsError, match=r"pv\.out: line 1"):
        read_cabledyn_sections(root, deck, {"s": 4.0})
    with pytest.warns(WaveKinematicsWarning, match="line 1"):
        read = read_cabledyn_sections(root, deck, {"s": 4.0}, wave_grid_check="warn")
    assert read.checks["wave_kinematics"]["status"] == "affected"
    assert read.histories["s"].time_s.size == 11
    read = read_cabledyn_sections(root, deck, {"s": 4.0}, wave_grid_tolerance=0.5)
    assert read.checks["wave_kinematics"]["wave_grid_tolerance"] == 0.5


def test_reader_falls_back_to_the_run_log(tmp_path):
    root, deck = _case(tmp_path)
    with pytest.raises(WaveKinematicsError, match="cable_resolution_error.log.txt"):
        read_cabledyn_sections(
            root, deck, {"s": 4.0}, log=DATA / "cable_resolution_error.log.txt"
        )
    read = read_cabledyn_sections(
        root, deck, {"s": 4.0}, log=DATA / "moorings_warn.log.txt"
    )
    assert read.provenance.origin == "log"
    assert read.checks["wave_kinematics"]["status"] == "unknown"


def test_the_series_of_a_section_reports_its_line(tmp_path):
    root, deck = _case(tmp_path)
    shutil.copy(_sidecar("grid_moorings_outside"), _driver_sidecar(root))
    read = read_cabledyn_sections(root, deck, {"s": 4.0}, pressure="none")
    assert read.provenance.line_id == 1
    series = read.histories["s"].to_load_case_series(0.01)
    cable = cx.load_cable(cx.iea_task49_66kv_yaml_path(), geometry_override=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = cx.fatigue_from_series(cable, series, n_fibres=8)
    (line,) = [i for i in result.provenance.limitations if "global analysis" in i]
    assert "line 1: inside the wave grid, no resolution flags" in line


# --------------------------------------------------------------------------- #
# Exported histories (OrcaFlex and other global programs)                     #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("OrcaFlex 11.6e", ("orcaflex", "11.6e")),
        ("# exported by OrcaFlex version 11.5c", ("orcaflex", "11.5c")),
        ("OrcaFlex", ("orcaflex", None)),
        ("CableDyn v1.2.0", ("cabledyn", "1.2.0")),
        ("Running CableDyn (v1.3.1, 2026-12-02).", ("cabledyn", "1.3.1")),
        ("station 3 of a CableDyn run", ("cabledyn", None)),
        # the solver named first is the one that wrote the export
        ("CableDyn 0.4.3 run, compared with OrcaFlex 11.6e", ("cabledyn", "0.4.3")),
        ("OrcaFlex 11.6e, compared with CableDyn 0.4.3", ("orcaflex", "11.6e")),
        ("time history", None),
    ],
)
def test_solver_names_and_versions_are_recognised(text, expected):
    assert solver_from_text(text) == expected


def _csv(tmp_path):
    path = tmp_path / "hist.csv"
    t = np.arange(201) * 0.1
    rows = ["Time (s),x curvature (rad/m),y curvature (rad/m),Wall tension (kN)"]
    rows += [
        f"{v:.1f},{0.02 * math.sin(v):.6f},{0.01 * math.cos(v):.6f},"
        f"{60 + 5 * math.sin(v):.4f}"
        for v in t
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_declared_export_solver_is_recorded_and_reported(tmp_path):
    series = cx.read_time_history_csv(
        _csv(tmp_path), global_provenance="OrcaFlex 11.6e"
    )
    record = series.global_provenance
    assert (record.origin, record.solver, record.solver_version) == (
        "declared",
        "orcaflex",
        "11.6e",
    )
    assert record.waves.route is None
    assert "wave_route" in record.unknown_fields
    # unknown wave fields never act: the export has no per-line findings
    assert _quiet_check(record, 1).status == "unknown"
    cable = cx.load_cable(cx.iea_task49_66kv_yaml_path(), geometry_override=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = cx.fatigue_from_series(cable, series, n_fibres=8)
    lines = [item for item in result.provenance.limitations if "OrcaFlex" in item]
    assert len(lines) == 1
    assert lines[0].startswith("global-analysis provenance unknown (OrcaFlex 11.6e")


def test_undeclared_export_records_an_unknown_solver(tmp_path):
    series = cx.read_time_history_csv(_csv(tmp_path))
    assert series.global_provenance.origin == "none"
    assert series.global_provenance.solver is None
    assert "solver" in series.global_provenance.unknown_fields
    with pytest.raises(CableSchemaError, match="global_provenance"):
        cx.read_time_history_csv(_csv(tmp_path), global_provenance="  ")


def test_ascii_export_names_its_solver_in_a_comment(tmp_path):
    path = tmp_path / "hist.txt"
    path.write_text(
        "# OrcaFlex 11.5c time history, Line1 at arc length 12 m\n"
        "0.0 0.01 61000\n0.1 0.012 61500\n0.2 0.011 61200\n",
        encoding="utf-8",
    )
    series = cx.read_ascii_columns(path, tension_kind="true")
    assert (
        series.global_provenance.solver,
        series.global_provenance.solver_version,
    ) == (
        "orcaflex",
        "11.5c",
    )
    declared = GlobalProvenance(origin="declared", solver="orcaflex")
    series = cx.read_ascii_columns(path, global_provenance=declared)
    assert series.global_provenance is declared


def test_station_table_records_cabledyn(tmp_path):
    path = tmp_path / "station.csv"
    body = "time,Ten,CurvX,CurvY\n0,1000,0.01,0\n0.1,1001,0.011,0\n0.2,1002,0.012,0\n"
    path.write_text(body, encoding="utf-8")
    record = read_cabledyn_station_table(path).global_provenance
    assert (record.solver, record.solver_version) == ("cabledyn", None)
    path.write_text("# CableDyn 0.4.3 station 2\n" + body, encoding="utf-8")
    record = read_cabledyn_station_table(path).global_provenance
    assert (record.solver, record.solver_version) == ("cabledyn", "0.4.3")
    assert declared_provenance(record) is record


def test_exchange_csv_carries_the_record(tmp_path):
    series = cx.read_time_history_csv(
        _csv(tmp_path), global_provenance="OrcaFlex 11.6e"
    )
    path = cx.write_series_csv(series, tmp_path / "exchange.csv")
    assert path.read_text("utf-8").startswith("# global_provenance: {")
    back = cx.read_series_csv(path)
    assert back.global_provenance == series.global_provenance
    np.testing.assert_array_equal(back.tension_N, series.tension_N)
    # a full CableDyn record survives too, and a series without one writes the
    # plain table as before
    full = replace(read_cabledyn_provenance(_sidecar("grid_cable_outside")), line_id=1)
    cx.write_series_csv(replace(series, global_provenance=full), path)
    assert cx.read_series_csv(path).global_provenance == full
    cx.write_series_csv(replace(series, global_provenance=None), path)
    assert path.read_text("utf-8").startswith("time_s,")
    assert cx.read_series_csv(path).global_provenance is None
    # an export that names no solver records nothing: the plain table, as
    # earlier releases wrote it
    undeclared = cx.read_time_history_csv(_csv(tmp_path))
    assert undeclared.global_provenance.origin == "none"
    cx.write_series_csv(undeclared, path)
    assert path.read_text("utf-8").startswith("time_s,")


def test_record_survives_its_json_form():
    for name in ("grid_cable_outside", "standalone_deck", "null_xyz", "spectral"):
        record = replace(read_cabledyn_provenance(_sidecar(name)), line_id=1)
        assert GlobalProvenance.from_record(record.to_record()) == record
    log = read_cabledyn_log(DATA / "wavemod6_resolution_warn.log.txt")
    assert GlobalProvenance.from_record(json.loads(json.dumps(log.to_record()))) == log


# --------------------------------------------------------------------------- #
# Projects                                                                    #
# --------------------------------------------------------------------------- #
def _synthetic_series():
    t = np.linspace(0, 20, 41)
    return cx.LoadCaseSeries(
        t,
        0.006 * np.sin(t),
        np.zeros_like(t),
        np.full_like(t, 8e4),
        tension_kind="true",
        source="test load",
    )


def test_a_series_without_a_record_encodes_as_before():
    """Saved projects keep their fingerprints: no new key for a plain series."""
    packed = pack(_synthetic_series())
    assert set(packed["fields"]) == {
        "time_s",
        "curvature_x_1_m",
        "curvature_y_1_m",
        "tension_N",
        "temperature_C",
        "source",
        "provenance",
        "tension_kind",
        "axial_strain",
        "axial_strain_kind",
    }
    assert unpack(packed).global_provenance is None


def test_a_project_saves_a_reader_series_with_its_record(tmp_path):
    reader_series = cx.read_time_history_csv(
        _csv(tmp_path), global_provenance="OrcaFlex 11.6e"
    )
    full = read_cabledyn_provenance(_sidecar("grid_moorings_outside"))
    p = cx.Project("provenance")
    p.set_model(
        "cable", cx.CableModel.from_yaml(cx.inter_array_single_core_yaml_path())
    )
    p.set_load_case("export", reader_series)
    p.set_load_case("coupled", replace(reader_series, global_provenance=full))
    p.set_load_case("plain", _synthetic_series())
    p.set_analysis(
        cx.AnalysisRequest(
            name="fatigue",
            model="cable",
            settings=cx.FatigueSettings(n_fibres=8),
            load_case="coupled",
        )
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = p.run("fatigue")
    assert record.series.global_provenance == full
    path = p.save(tmp_path / "p.cxproj")
    restored = cx.Project.load(path)
    assert restored.load_cases["export"].global_provenance == (
        reader_series.global_provenance
    )
    assert restored.load_cases["coupled"].global_provenance == full
    assert restored.load_cases["plain"].global_provenance is None
    assert not restored.is_stale(restored.records[0])


# --------------------------------------------------------------------------- #
# Report: the sea-state batch manifest                                        #
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def cable():
    return cx.load_cable(cx.iea_task49_66kv_yaml_path(), geometry_override=None)


@pytest.fixture(scope="module")
def stiffness(cable):
    return cx.compute_stiffness(cable)


def test_manifest_records_every_run_and_notes_the_unknown_once(
    tmp_path, cable, stiffness
):
    runs = _runs(tmp_path, stiffness)
    shutil.copy(_sidecar("grid_moorings_outside"), _driver_sidecar(runs[0].out_root))
    options = SeaStateBatchOptions(
        tension_basis="true", n_fibres=8, friction_model="direction_tied"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", WaveKinematicsWarning)
        result = run_sea_state_batch(
            cable,
            runs,
            [SectionRequest("a", 2.0)],
            options=options,
            output_directory=tmp_path / "out",
        )
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text("utf-8"))
    assert manifest == json.loads(json.dumps(result.manifest))
    first, second = manifest["runs"]
    assert first["global_provenance"]["origin"] == "sidecar"
    waves = first["global_provenance"]["waves"]
    assert waves["component_fingerprint"] == "9f3c2a71b4e05d18"
    assert waves["wave_seed"] is None
    assert first["checks"]["wave_kinematics"]["status"] == "pass"
    assert first["checks"]["wave_kinematics"]["other_lines_affected"] == ["2", "3"]
    assert second["global_provenance"]["origin"] == "output"
    assert "wave_route" in second["global_provenance"]["unknown"]
    assert second["checks"]["wave_kinematics"]["status"] == "unknown"
    assert len(manifest["notes"]) == 1
    assert "1 of 2 run(s) (ss1)" in manifest["notes"][0]
    assert manifest["wave_grid_check"] == {"check": "error", "tolerance": 0.01}
    # a check of the read: neither the options digest nor the files change
    assert "wave_grid_check" not in manifest["options"]
    assert all(f["role"] != "provenance" for f in first["files"])


def test_batch_refuses_or_warns_and_reads_the_log_from_the_spec(
    tmp_path, cable, stiffness
):
    (run,) = _runs(tmp_path, stiffness, amplitudes=(0.01,), probabilities=(1.0,))
    spec = {
        "cable": "bundled:iea_task49_66kv",
        "runs": [
            {
                "name": run.name,
                "out_root": run.out_root.name,
                "deck": run.deck.name,
                "probability": 1.0,
                "start_time_s": 1.0,
                "log": str(DATA / "cable_resolution_error.log.txt"),
            }
        ],
        "sections": [{"name": "a", "arc_length_m": 2.0}],
        "options": {
            "n_fibres": 8,
            "tension_basis": "true",
            "friction_model": "direction_tied",
        },
    }
    path = tmp_path / "batch.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    _, runs, _, options, _ = load_batch_spec(path)
    assert runs[0].log == DATA / "cable_resolution_error.log.txt"
    assert options.wave_grid_check == "error"
    with pytest.raises(WaveKinematicsError, match="line 1"):
        batch_main([str(path), "--output-directory", str(tmp_path / "refused")])
    spec["options"]["wave_grid_check"] = "warn"
    path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.warns(WaveKinematicsWarning, match="resolution flags"):
        assert batch_main([str(path), "--output-directory", str(tmp_path / "w")]) == 0
    manifest = json.loads((tmp_path / "w" / "manifest.json").read_text("utf-8"))
    (record,) = manifest["runs"]
    assert record["global_provenance"]["origin"] == "log"
    assert record["checks"]["wave_kinematics"]["status"] == "affected"
    assert manifest["notes"] == []


def test_batch_options_and_runs_check_the_policy_inputs(tmp_path):
    with pytest.raises(CableInputError, match="wave_grid_check"):
        SeaStateBatchOptions(wave_grid_check="ignore")
    with pytest.raises(CableInputError, match="wave_grid_tolerance"):
        SeaStateBatchOptions(wave_grid_tolerance=-1.0)
    run = SeaStateRun("r", tmp_path / "r", tmp_path / "r.dat", 1.0, log="r.log")
    assert run.log == Path("r.log")


def test_command_line_prints_the_unknown_provenance_note(
    tmp_path, cable, stiffness, capsys
):
    (run,) = _runs(tmp_path, stiffness, amplitudes=(0.01,), probabilities=(1.0,))
    spec = {
        "cable": "bundled:iea_task49_66kv",
        "runs": [
            {
                "name": run.name,
                "out_root": run.out_root.name,
                "deck": run.deck.name,
                "probability": 1.0,
                "start_time_s": 1.0,
            }
        ],
        "sections": [{"name": "a", "arc_length_m": 2.0}],
        "options": {
            "n_fibres": 8,
            "tension_basis": "true",
            "friction_model": "direction_tied",
        },
    }
    path = tmp_path / "batch.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    assert batch_main([str(path), "--output-directory", str(tmp_path / "o")]) == 0
    printed = capsys.readouterr().out
    assert printed.count("note: global-analysis provenance unknown") == 1


def test_line_summary_names_a_resolution_finding_of_another_line():
    """A coarse grid across the sea concerns every line in the water: the
    analysed line's summary names it even when only another line is flagged,
    as the policy does (review of #76)."""
    record = read_cabledyn_provenance(_sidecar("grid_mooring_resolution"))
    text = record.summary(1)
    assert "no resolution flags" not in text
    assert "line 1: inside the wave grid; resolution findings of the grid: " in text
    for finding in record.all_resolution_findings:
        assert finding in text
    # the flagged line keeps its own wording, without repeating the finding
    flagged = record.summary(2)
    assert "resolution flags: " in flagged
    assert "resolution findings of the grid" not in flagged
