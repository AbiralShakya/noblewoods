import json

import pytest

from noblewoods.cli import main
from noblewoods.design import inspect_config
from noblewoods.mappers.base import LevelTraffic, transfer_times
from noblewoods.run import load_hw


def test_tpu_hbm_uses_published_allocatable_capacity():
    hardware = load_hw("google_tpu_v5p")
    hbm = next(tier for tier in hardware.memory if tier.name == "hbm")
    assert hbm.capacity_bytes == 95 * 2**30
    fields = inspect_config({"hardware": "google_tpu_v5p"})["fabric"]["input_evidence"]["fields"]
    assert fields["memory.hbm.capacity"]["kind"] == "published"
    assert "user-allocatable HBM per chip" in fields["memory.hbm.capacity"]["source"]


def test_tpu_v5p_hbm_stream_service(tmp_path, capsys):
    hardware = load_hw("google_tpu_v5p")
    copy = LevelTraffic(read_bytes=466.75e6, write_bytes=466.75e6)
    service_s = transfer_times(hardware, {"hbm": {"relayout": copy}}, 1.0)["memory:hbm"]
    assert service_s == pytest.approx(393.7e-6, rel=0.02)
    assert service_s > copy.bytes / 2.765e12

    for traffic in (LevelTraffic(read_bytes=64e6), LevelTraffic(write_bytes=64e6)):
        service_s = transfer_times(hardware, {"hbm": {"stream": traffic}}, 1.0)["memory:hbm"]
        assert service_s == pytest.approx(traffic.bytes / 2.350e12, rel=2e-4)

    config = tmp_path / "v5p.yaml"
    config.write_text("hardware: google_tpu_v5p\n", encoding="utf-8")
    output = tmp_path / "inspection.json"
    assert main(["design", str(config), "--inspect", "--json-out", str(output)]) == 0
    fields = json.loads(output.read_text())["fabric"]["input_evidence"]["fields"]
    stream = fields["memory.hbm.stream_efficiency"]
    assert stream["value"] == 0.85
    assert stream["kind"] == "asserted"
    assert "2350 GB/s" in stream["reason"]
    assert "XLA roofline scenario" in stream["scope"]
    console = capsys.readouterr().out
    assert "memory.hbm.stream_efficiency = 0.85 [asserted]" in console
    assert stream["reason"] in console
    assert stream["scope"] in console
