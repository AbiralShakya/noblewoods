import json

from noblewoods.cli import main
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.mappers.base import indexed_read_transactions
from noblewoods.run import load_hw, save_workload


def test_tpu_v4_hbm_dma_word_evidence_and_gather(tmp_path, capsys):
    hbm = next(tier for tier in load_hw("google_tpu_v4").memory if tier.name == "hbm")
    assert hbm.access_granularity_bytes == 512
    assert indexed_read_transactions(hbm, ((256, 256), (1024, 1024))) == 3

    config = tmp_path / "design.json"
    config.write_text(json.dumps({"hardware": "google_tpu_v4"}))
    inspection = tmp_path / "inspection.json"
    assert main(["design", str(config), "--inspect", "--json-out", str(inspection)]) == 0
    field = "memory.hbm.access_granularity_bytes"
    granule = json.loads(inspection.read_text())["fabric"]["input_evidence"]["fields"][field]
    assert granule["value"] == 512
    assert granule["kind"] == "derived"
    assert granule["source"] == "https://docs.cloud.google.com/tpu/docs/v4"
    assert any("same core and scaled versions of the same uncore" in item for item in granule["inputs"])
    assert any("native 512B word" in item for item in granule["inputs"])
    assert granule["scope"].startswith("TensorCore-issued HBM accesses")
    console = capsys.readouterr().out
    assert (f"{field} = 512 [derived] {granule['source']} | scope {granule['scope']} | inputs "
            + ", ".join(granule["inputs"])) in console

    table = Tensor("table", "embedding_table", 4096, "bf16")
    row = Tensor("row", "activation", 256, "bf16")
    op = Op("lookup", "gather", "decode", 0, "bf16",
            (Access(table, 256), Access(row, 0, 256)), gather_rows=1, gather_row_bytes=256)
    workload = tmp_path / "workload.json"
    save_workload(Workload("tpu_inputs", "decode", 1, 1, 1, [op]), workload)
    config.write_text(json.dumps({
        "hardware": "google_tpu_v4",
        "workload": {"model": workload.name},
        "placement": [{"class": "embedding_table", "level": "hbm"}, {"class": "activation", "level": "hbm"}],
        "options": {"mapper": "analytic"},
    }))
    report = tmp_path / "partial.json"
    assert main(["design", str(config), "--json-out", str(report)]) == 0
    output = capsys.readouterr()
    constraints = json.loads(report.read_text())["constraints"]
    # The estimated HBM command spacing and controller staging price the indexed HBM read; the
    # staging VMEM tier's undisclosed bandwidth is the remaining input.
    assert constraints["memory_completion"]["missing"] == ["memory.vmem.bandwidth_bytes_per_s"]
    assert constraints["unpriced_operations"] == {"lookup": ["memory.vmem.bandwidth_bytes_per_s"]}
    assert "lookup requires unavailable service: memory.vmem.bandwidth_bytes_per_s" in output.out
    assert "missing random-read parameters" not in output.out + output.err
    assert "Traceback" not in output.err
