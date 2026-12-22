"""No chip-spec field may call a hand derivation, fit, bridged or scaled value "characterized"."""
from vlsr.chipspec import load_spec
from vlsr.chipspec.schema import DERIVED_SOURCES, STATUSES, schema
SPECS = ["examples/chips/nw45_final.yaml", "examples/chips/a100_vllm_graph.yaml", "examples/chips/a100_class.yaml"]


def _fields():
    for path in SPECS:
        yield from schema(load_spec(path))["fields"]


def test_no_hand_or_derived_source_is_labelled_characterized():
    bad = []
    for f in _fields():
        if f["status"] != "characterized":
            continue
        src = str(f.get("source") or "")
        choices = f.get("choices") or []
        if (any(d in src for d in DERIVED_SOURCES) or "hand" in choices
                or any(isinstance(c, int) and c != 45 for c in choices if f["path"] == "process.node")):
            bad.append(f["path"])
    assert not bad, f"characterized but drawn from a hand/derived/scaled source: {sorted(set(bad))}"


def test_relabelled_fields():
    # the design base (presets fix their process and carry none of these characterized blocks)
    status = {f["path"]: f["status"] for f in schema(load_spec(SPECS[0]))["fields"]}
    for path in ("process.node", "compute.arrays.accumulator", "compute.arrays.weight_load.rows_per_cycle",
                 "compute.arrays.weight_load.mode", "compute.special_units.exp_unit", "power.clock_gating",
                 "power.dvfs"):
        assert status[path] == "derived", path


def test_every_status_is_known_and_published_fields_cite_a_source():
    for f in _fields():
        assert f["status"] in STATUSES, (f["path"], f["status"])
        if f["status"] == "published":
            assert f.get("source"), f["path"]
    status = {f["path"]: f["status"] for f in schema(load_spec(SPECS[0]))["fields"]}
    assert status["memory.hbm.generation"] == "published"
    assert status["package.technology"] == "published"
