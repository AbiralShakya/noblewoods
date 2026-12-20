import json

import pytest

from noblewoods.cli import main
from noblewoods.design import inspect_config
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.mappers.base import declared_traffic, indexed_read_transactions, transfer_times
from noblewoods.run import load_hw, save_workload


def test_tpu_v5e_staged_hbm_granularity_and_unknown_energy():
    hardware = load_hw("google_tpu_v5e")
    mxu = next(unit for unit in hardware.compute if unit.name == "mxu")
    hbm = next(tier for tier in hardware.memory if tier.name == "hbm")
    assert not mxu.energy_pj_per_mac
    assert hbm.leakage_w == 1.2038
    assert hbm.staged_through == ("vmem",)
    assert hbm.access_granularity_bytes == 512
    assert indexed_read_transactions(hbm, ((256, 256), (1024, 1024))) == 3
    fields = inspect_config({"hardware": "google_tpu_v5e"})["fabric"]["input_evidence"]["fields"]
    assert fields["memory.hbm.leakage_w"]["value"] == 1.2038
    assert fields["memory.hbm.leakage_w"]["kind"] == "derived"


def _v5e_design(tmp_path, op, placement):
    workload = tmp_path / "workload.json"
    save_workload(Workload("tpu_inputs", "decode", 1, 1, 1, [op]), workload)
    config = tmp_path / "design.json"
    config.write_text(json.dumps({
        "hardware": "google_tpu_v5e",
        "workload": {"model": workload.name},
        "placement": placement,
        "options": {"mapper": "analytic"},
    }))
    return config


@pytest.mark.parametrize(("row_bytes", "exit_code"), [(256, 2), (2048, 0)])
def test_tpu_v5e_hbm_gather_requires_random_read_characterization(tmp_path, capsys, row_bytes, exit_code):
    table = Tensor("table", "embedding_table", 4096, "bf16")
    output = Tensor("row", "activation", row_bytes, "bf16")
    op = Op("lookup", "gather", "decode", 0, "bf16",
            (Access(table, row_bytes), Access(output, 0, row_bytes)), gather_rows=1, gather_row_bytes=row_bytes)
    config = _v5e_design(tmp_path, op, [
        {"class": "embedding_table", "level": "hbm"}, {"class": "activation", "level": "vmem"},
    ])
    report = tmp_path / "result.json"
    assert main(["design", str(config), "--json-out", str(report)]) == exit_code
    result = json.loads(report.read_text())
    captured = capsys.readouterr()
    if exit_code == 0:
        assert result["results"]["step_time_s"] > 0
        hw = load_hw("google_tpu_v5e")
        levels = {level.name: level for level in hw.memory}
        accesses = declared_traffic(op, {"table": levels["hbm"], "row": levels["vmem"]}, hw)
        assert accesses["hbm"]["table"].read_bytes == 2048
        assert transfer_times(hw, accesses, 1.0)["memory:hbm"] == pytest.approx(2048 / (819e9 * 0.178))
        return
    assert result["kind"] == "design_error"
    assert result["results"]["feasible"] is None
    completion = result["results"]["constraints"]["memory_completion"]
    missing = "memory.hbm.random_access_efficiency"
    assert completion["row_bytes"] == 256
    assert completion["status"] == "incomplete"
    assert completion["missing"] == [missing]
    assert completion["added_kernel_s"] is None
    assert completion["gather_hbm_bound"]["installed_supply_bytes_per_s"] == 819e9
    assert "unpublished" not in completion
    error = result["error"]["message"]
    console = captured.err
    assert error in console
    assert "gather 'lookup' reads 'table' from memory level 'hbm'" in error
    assert error.endswith("missing random-read parameters: random_access_efficiency")
    assert f"Missing: {missing}" in console
    assert "installed peak supply 8.19e+11 B/s" in console
    assert "Added modeled service" not in console
    assert "not published by the vendor" not in console
    assert "Traceback" not in console


def test_tpu_v5e_vmem_matmul_withholds_incomplete_energy(tmp_path, capsys):
    width = 128
    size = 2 * width**2
    lhs, rhs, output = (Tensor(name, "activation", size, "bf16") for name in ("lhs", "rhs", "output"))
    op = Op("square", "matmul", "decode", 2 * width**3, "bf16",
            (Access(lhs, size), Access(rhs, size), Access(output, 0, size)), m=width, n=width, k=width)
    config = _v5e_design(tmp_path, op, [{"class": "activation", "level": "vmem"}])
    report = tmp_path / "result.json"
    assert main(["design", str(config), "--detail", "--json-out", str(report)]) == 0
    result = json.loads(report.read_text())
    assert result["results"]["step_time_s"] > 0
    missing = "compute.mxu.energy_pj_per_mac.bf16"
    assert missing in result["report"]["metric_coverage"]["dynamic_energy"]
    scope = result["results"]["dynamic_energy"]
    assert scope["scope"] == "partial dynamic"
    assert scope["missing"] == result["report"]["metric_coverage"]["dynamic_energy"]
    assert "compute.mxu.weight_load_pj_per_pe.bf16" not in scope["missing"]
    assert "compute.mxu.stationary_write_energy_pj.bf16" not in scope["missing"]
    assert "compute.mxu.leakage_w" not in scope["missing"]
    assert result["report"]["system_energy_j"] is None
    console = capsys.readouterr().out
    assert "energy unavailable" in console
    assert "Energy scope partial dynamic" in console
    assert missing in console
