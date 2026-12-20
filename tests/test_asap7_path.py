"""The 7 nm path: the final chip spec compiles on ASAP7 with tiled routed meshes, carried SRAM and port converters."""
import json
from pathlib import Path

import pytest
import yaml

from noblewoods._resources import resource_path
from noblewoods.design import inspect_config

REPO = Path(__file__).resolve().parents[1]
SPEC = REPO / "examples" / "process_packs" / "final_7nm.yaml"


@pytest.fixture(scope="module")
def compiled():
    return inspect_config(str(SPEC))


def test_tiles_the_routed_mesh(compiled):
    mxu, vpu = compiled["compute"]
    comp = json.loads(resource_path("data", "process_nodes", "asap7.json").read_text())["components"]
    mesh_um2 = comp["gemmini_int8_4x4"]["route"]["core_um2"] + comp["gemmini_bf16_4x4"]["route"]["core_um2"]
    assert tuple(mxu["shape"]) == (64, 64) and mxu["count"] == 8
    assert mxu["area_mm2"] == pytest.approx(8 * 16 * 16 * mesh_um2 / 1e6)
    assert mxu["macs_per_pe_per_cycle"] == {"int8": 1.0, "bf16": 1.0}
    assert mxu["freq_ghz"] == pytest.approx(1 / 4.5)
    assert mxu["emulates"]["fp32"]["via"] == "bf16"         # the 45 nm bank's FP32 emulation


def test_port_converters_supply_the_casts(compiled):
    vpu = compiled["compute"][1]
    for op in ("bf16_to_float", "float_to_bf16", "int8_to_float", "float_to_int8"):
        assert vpu["vector_resources"][op] == "port" and vpu["vector_rates"][op] == 16.0   # 128 converters / 8 units
    assert vpu["vector_resources"]["div"] == "pdiv"


def test_matrix_rows_must_tile_the_routed_mesh(tmp_path):
    spec = yaml.safe_load(SPEC.read_text())
    spec["hardware"]["logic"]["matrix_rows"] = 6
    spec["workload"]["model"] = str((SPEC.parent / spec["workload"]["model"]).resolve())
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match="multiple of 4"):
        inspect_config(str(path))


def test_divider_still_requires_the_instruction_it_replaces():
    from noblewoods.vector_circuits import apply

    profile = {"compute": [{"name": "vpu", "kind": "vector", "count": 1, "freq_ghz": 1.0, "vector_rates": {"add": 1.0},
                            "vector_resources": {}, "vector_instructions": {}, "energy_pj_per_vector_op": {},
                            "vector_resource_width": {}, "area_mm2": 0.0, "leakage_w": 0.0}],
               "logic_area_estimate_mm2": 0.0}
    circuit = {"count": 1, "latency_cycles": 9, "energy_pj": 1.0, "area_um2": 1.0, "leakage_w": 0.0,
               "idle_pj_per_cycle": 0.0, "source": "test"}
    with pytest.raises(ValueError, match="no instruction 'div'"):
        apply(profile, {"pipelined_divider": circuit})
    apply(profile, {"port_converters": dict(circuit, latency_cycles=3)})
    assert profile["compute"][0]["vector_resources"]["int8_to_float"] == "port"


def test_vector_bank_replicates_with_its_routed_instruction_set(compiled):
    vpu = compiled["compute"][1]
    bank = json.loads(resource_path("data", "process_nodes", "asap7.json").read_text())["components"]["fpnew_vector_bank"]
    assert vpu["vector_resource_width"]["lanes"] == 4 and vpu["vector_resource_width"]["divider"] == 2
    assert vpu["vector_rates"]["fma"] == 4.0 and vpu["vector_instructions"]["fma"] == 5
    real, rnd = bank["activity"]["real"]["fma"][1], bank["activity"]["random"]["fma"][1]
    assert vpu["energy_pj_per_vector_op"]["fma"] == max(real, rnd)
    assert vpu["energy_pj_per_vector_op"]["reduce"] == vpu["energy_pj_per_vector_op"]["add"]


def test_grid_merges_partial_sums_on_the_vector_unit_like_45nm(compiled):
    mxu = compiled["compute"][0]
    assert mxu["partial_sum_unit"] == "vpu" and mxu["fold_pipelining"] == "none"
    assert mxu["weight_load_rows_per_cycle"] == 1
