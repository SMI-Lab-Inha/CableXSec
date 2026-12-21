# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""Inputs are refused rather than coerced: JSON batch specs, YAML, CSV headings."""

from __future__ import annotations

import json

import pytest

import cablexsec as cx
from cablexsec.analysis.sea_state_batch import (
    SeaStateBatchOptions,
    SectionRequest,
    _boolean,
    _integer,
    _number,
    load_batch_spec,
)
from cablexsec.exceptions import CableInputError, CableSchemaError
from cablexsec.io.time_history_csv import read_time_history_csv


@pytest.mark.parametrize(
    ("helper", "record", "match"),
    [
        (_integer, {"line_id": 1.9}, "integer"),
        (_integer, {"line_id": "1"}, "integer"),
        (_integer, {"line_id": True}, "integer"),
        (_boolean, {"fretting": "false"}, "true or false"),
        (_boolean, {"fretting": 0}, "true or false"),
        (_number, {"start_time_s": "4"}, "number"),
        (_number, {"start_time_s": False}, "number"),
    ],
)
def test_json_values_are_not_coerced(helper, record, match):
    key = next(iter(record))
    with pytest.raises(CableInputError, match=match):
        helper(record, key, None if helper is _number else 1, "runs[0]")


def test_json_values_of_the_right_type_pass():
    assert _integer({"line_id": 2}, "line_id", 1, "r") == 2
    assert _integer({}, "line_id", 1, "r") == 1
    assert _boolean({"fretting": True}, "fretting", False, "s") is True
    assert _number({"start_time_s": 4}, "start_time_s", 0.0, "r") == 4.0
    with pytest.raises(CableInputError, match="required"):
        _number({}, "probability", None, "runs[0]")


@pytest.mark.parametrize("name", ["allow_property_mismatch", "twist_stress"])
@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_boolean_options_must_be_booleans(name, value):
    with pytest.raises(CableInputError, match=name):
        SeaStateBatchOptions(**{name: value})


def test_section_fretting_must_be_a_boolean():
    with pytest.raises(CableInputError, match="fretting"):
        SectionRequest("a", 1.0, fretting="false")  # type: ignore[arg-type]


def test_json_spec_refuses_a_key_given_twice(tmp_path):
    spec = tmp_path / "batch.json"
    spec.write_text(
        '{"cable": "bundled:iea_task49_66kv", "cable": "bundled:menard2023", '
        '"runs": [], "sections": []}',
        encoding="utf-8",
    )
    with pytest.raises(CableInputError, match="given twice"):
        load_batch_spec(spec)


def test_json_spec_refuses_a_string_boolean_option(tmp_path):
    spec = tmp_path / "batch.json"
    spec.write_text(
        json.dumps(
            {
                "cable": "bundled:iea_task49_66kv",
                "runs": [],
                "sections": [],
                "options": {"allow_property_mismatch": "false"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CableInputError, match="allow_property_mismatch"):
        load_batch_spec(spec)


def test_cable_yaml_refuses_a_key_given_twice(tmp_path):
    text = cx.menard2023_yaml_path().read_text(encoding="utf-8")
    head, rest = text.split("\ncable:\n", 1)
    doubled = head + "\ncable:\n  name: first\n" + rest
    path = tmp_path / "doubled.yaml"
    path.write_text(doubled, encoding="utf-8")
    with pytest.raises(CableSchemaError, match="given twice"):
        cx.load_cable(path, geometry_override=None)


def test_yaml_merge_overrides_stay_legal():
    import yaml

    from cablexsec.cables.schema import _UniqueKeyLoader

    # An anchored mapping with a merge and an override, consumed through
    # another merge first and then referenced directly (PyYAML flattens the
    # anchored node in place).
    text = "a: {<<: &b {<<: {x: 1}, x: 2}}\nb: *b\nc: {<<: *b, x: 3}\n"
    loaded = yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506
    assert loaded == yaml.safe_load(text)
    assert loaded["b"] == {"x": 2} and loaded["c"] == {"x": 3}
    with pytest.raises(yaml.constructor.ConstructorError, match="given twice"):
        yaml.load("a: {<<: {x: 1}, x: 2, x: 3}\n", Loader=_UniqueKeyLoader)  # noqa: S506
    with pytest.raises(yaml.constructor.ConstructorError, match="given twice"):
        yaml.load("- {k: 1}\n- {k: 1, k: 2}\n", Loader=_UniqueKeyLoader)  # noqa: S506


def test_every_bundled_cable_has_unique_keys():
    from importlib.resources import files

    folder = files("cablexsec") / "cables"
    names = [p.name for p in folder.iterdir() if p.name.endswith(".yaml")]
    assert names
    for name in names:
        cx.load_cable(folder / name, geometry_override=None)


def test_spaced_tension_heading_still_contradicts_a_declared_kind(tmp_path):
    path = tmp_path / "series.csv"
    path.write_text(
        "Time,x curvature,y curvature,Effective   Tension\n"
        "0,0.01,0,100\n1,0.02,0,110\n",
        encoding="utf-8",
    )
    with pytest.raises(CableSchemaError, match="contradicts heading"):
        read_time_history_csv(path, tension_col="tension", tension_kind="true")
    series = read_time_history_csv(path, tension_col="tension")
    assert series.tension_kind == "effective"
