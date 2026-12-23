import json
from dataclasses import replace

from vlsr.cli import main
from vlsr.ir import Access, Op, Tensor, Workload
from vlsr.mappers.base import declared_traffic
from vlsr.run import load_hw, save_workload

SCOPE = "TPU v6e TensorCore 2,048-byte embedding reads: controller-side request granule"


def test_tpu_v6e_hbm_granule_is_unpublished_and_scales_indexed_reads(tmp_path, capsys):
    hbm = next(tier for tier in load_hw("google_tpu_v6e").memory if tier.name == "hbm")
    assert hbm.access_granularity_bytes is None
    table = Tensor("table", "embedding_table", 4096, "bf16")
    lookup = Op("lookup", "gather", "decode", 0, "bf16", (Access(table, 64),),
                gather_rows=2, gather_row_bytes=32)
    # Explicit test inputs: indexed service and a 32-byte granule isolate the effect of the granule.
    indexed_hbm = replace(hbm, indexed_read_issue_ns=1, access_granularity_bytes=32)
    coarse_hbm = replace(indexed_hbm, access_granularity_bytes=64)
    assert declared_traffic(lookup, {"table": indexed_hbm})["hbm"]["table"].read_bytes == 64
    assert declared_traffic(lookup, {"table": coarse_hbm})["hbm"]["table"].read_bytes == 128

    config = tmp_path / "design.json"
    config.write_text(json.dumps({"hardware": "google_tpu_v6e"}))
    output = tmp_path / "inspection.json"
    assert main(["design", str(config), "--inspect", "--json-out", str(output)]) == 0
    field = "memory.hbm.access_granularity_bytes"
    fabric = json.loads(output.read_text())["fabric"]
    console = capsys.readouterr().out
    assert field not in fabric["input_evidence"]["fields"]
    assert fabric["unpublished_inputs"][field] == {
        "classification": "not published by the vendor",
        "source": "https://docs.cloud.google.com/tpu/docs/v6e",
        "scope": SCOPE,
        "row_bytes": 2048,
        "status": "unavailable",
    }
    assert (
        f"{field} [not published by the vendor] https://docs.cloud.google.com/tpu/docs/v6e | scope {SCOPE} | unavailable"
        in console
    )


def test_tpu_v6e_hbm_gather_names_unpublished_random_read_inputs(tmp_path, capsys):
    table = Tensor("table", "embedding_table", 4096, "bf16")
    output = Tensor("row", "activation", 256, "bf16")
    op = Op("lookup", "gather", "decode", 0, "bf16",
            (Access(table, 256), Access(output, 0, 256)), gather_rows=1, gather_row_bytes=256)
    workload = tmp_path / "workload.json"
    save_workload(Workload("tpu_inputs", "decode", 1, 1, 1, [op]), workload)
    config = tmp_path / "design.json"
    config.write_text(json.dumps({
        "hardware": "google_tpu_v6e",
        "workload": {"model": workload.name},
        "placement": [{"class": "embedding_table", "level": "hbm"}, {"class": "activation", "level": "hbm"}],
        "options": {"mapper": "analytic"},
    }))
    report = tmp_path / "report.json"
    assert main(["design", str(config), "--json-out", str(report)]) == 0
    results = json.loads(report.read_text())["results"]
    bounded = {row["path"]: row for row in results["bounded_inputs"]["inputs"]}
    # The generation of the HBM is not published either, so the page is that of the slowest one.
    assert bounded["memory.hbm.access_granularity_bytes"]["value"] == 1024
    assert "slowest of HBM2, HBM2e and HBM3" in bounded["memory.hbm.random_access_efficiency"]["source"]
    assert any("memory.hbm.random_access_efficiency is not published" in text for text in results["warnings"])
    assert "Traceback" not in capsys.readouterr().err
