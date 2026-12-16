"""Check exact-SKU A100 device evidence and its rendered scope."""

import json

from noblewoods.cli import main


def test_a100_exact_device_evidence(tmp_path, capsys):
    config = tmp_path / "design.yaml"
    config.write_text("hardware: nvidia_a100_sxm4_80gb\n")
    report = tmp_path / "inspection.json"

    assert main(["design", str(config), "--inspect", "--json-out", str(report)]) == 0
    fields = json.loads(report.read_text())["fabric"]["input_evidence"]["fields"]
    console = {line.strip() for line in capsys.readouterr().out.splitlines()}
    disclosure = "https://www.spec.org/accel2023/results/res2023q4/accel2023-20231027-00004.pdf"
    published = {
        "memory.l2.capacity_bytes": (41943040, "3", "L2 Cache Size"),
    }
    for unit in ("sm_tensor", "sm_fp32", "sm_sfu"):
        published[f"compute.{unit}.count"] = (108, "2", "Number of Multiprocessors")
        published[f"compute.{unit}.freq_ghz"] = (1.41, "3", "Clock Rate")

    for path, (value, page, label) in published.items():
        field = fields[path]
        source = field["source"]
        assert field["value"] == value
        assert field["kind"] == "published"
        assert source.startswith(f"{disclosure}#page={page}, p.{page}, nvaccelinfo {label}")
        assert "NVIDIA A100-SXM4-80GB" in source
        assert f"{path} = {value} [published] {source}" in console

    scenarios = {
        "memory.smem.bandwidth": ("180.48GB/s", "banks are read at the SM clock"),
        "memory.l2.bandwidth": ("7.2192TB/s", "is assumed for L2"),
    }
    for path, (value, assumption) in scenarios.items():
        field = fields[path]
        reason = field["reason"]
        assert field["value"] == value
        assert field["kind"] == "asserted"
        assert assumption in reason
        assert disclosure in reason
        assert f"{path} = {value} [asserted] {reason}" in console


def test_a100_hbm_random_access_efficiency_is_exact_sku_derivation(tmp_path, capsys):
    config = tmp_path / "design.yaml"
    config.write_text("hardware: nvidia_a100_sxm4_80gb\n")
    report = tmp_path / "inspection.json"

    assert main(["design", str(config), "--inspect", "--json-out", str(report)]) == 0
    field = json.loads(report.read_text())["fabric"]["input_evidence"]["fields"][
        "memory.hbm.random_access_efficiency"]
    console = {line.strip() for line in capsys.readouterr().out.splitlines()}
    assert field["value"] == 1400 / 2039
    assert field["kind"] == "derived"
    assert field["source"]["document"] == "https://arxiv.org/pdf/2405.11425v1"
    assert "SXM4-80GB" in field["source"]["location"]
    assert "256-byte warp-coalesced reads" in field["scope"]
    assert "1400 / 2039 = 0.6866110838646395" in field["inputs"]
    explanation = (f"{field['source']['document']}, {field['source']['location']} | scope {field['scope']}"
                   f" | inputs {', '.join(field['inputs'])}")
    assert f"memory.hbm.random_access_efficiency = {field['value']} [derived] {explanation}" in console
