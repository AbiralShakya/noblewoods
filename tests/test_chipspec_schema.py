"""The editor schema (vlsr.chipspec.schema) against the compiler: what it lists compiles, what it fixes is
refused, and it lists every key the compiler accepts."""
import copy

import pytest
import yaml

from vlsr.chipspec import DESIGN_COMPUTE, TOP_KEYS, ChipSpecError, compile_chip, load_spec
from vlsr.chipspec.schema import override_tree, schema

SPECS = ["examples/chips/nw45_final.yaml", "examples/chips/a100_vllm_graph.yaml", "examples/chips/a100_class.yaml"]


def _set(d, path, v):
    *head, last = path.split(".")
    for p in head:
        d = d.setdefault(p, {}) if isinstance(d.get(p), dict) or p not in d else d[p]
        if not isinstance(d, dict):
            return False
    d[last] = v
    return True


def _with(spec, path, v):
    s = copy.deepcopy(spec)
    if path.startswith("compute.arrays.weight_load.") and not isinstance((s.get("compute") or {}).get("arrays", {}).get("weight_load"), dict):
        s.setdefault("compute", {}).setdefault("arrays", {})["weight_load"] = {}
    _set(s, path, v)
    return s


@pytest.mark.parametrize("path", SPECS)
def test_every_listed_choice_compiles(path):
    spec = load_spec(path)
    for f in schema(spec)["fields"]:
        if f["fixed"]:
            continue
        values = f["choices"] if f["type"] == "choice" else []
        if f["type"] == "list":
            values = [[c] for c in f["choices"]]
        for v in values:
            compile_chip(_with(spec, f["path"], v))


@pytest.mark.parametrize("path", SPECS)
def test_fixed_fields_are_refused_when_changed(path):
    spec = load_spec(path)
    for f in schema(spec)["fields"]:
        if f["fixed"] and f["default"] in ("derived",):
            with pytest.raises(ChipSpecError):
                compile_chip(_with(spec, f["path"], 3))


def test_schema_covers_the_compilers_keys():
    paths = {f["path"] for f in schema(load_spec(SPECS[0]))["fields"]}
    for group, keys in DESIGN_COMPUTE.items():
        for k in keys:
            assert any(p.startswith(f"compute.{group}.{k}") for p in paths), (group, k)
    tops = {p.split(".")[0] for p in paths}
    assert set(TOP_KEYS) - tops == {"chip", "base", "overrides", "notes", "schema"}


def test_characterized_rows_come_from_the_measurement_file():
    import json
    from pathlib import Path
    hand = json.loads(Path("vlsr/chipspec/data/ch4_hand_022.json").read_text())
    f = next(f for f in schema(load_spec(SPECS[0]))["fields"] if f["path"].endswith("rows_per_cycle"))
    assert sorted(f["choices"]) == sorted(int(r) for r in hand["broadcast"]["area_mm2_per_array"])


def test_override_tree_is_what_overrides_address():
    spec = load_spec(SPECS[1])
    tree = override_tree(spec)
    lvl = next(m for m in tree["memory"] if m["name"].startswith("hbm"))
    s = copy.deepcopy(spec)
    s["overrides"] = {f"memory.{lvl['name']}.stream_efficiency": 0.8}
    compile_chip(s)
