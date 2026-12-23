"""Lookup tables off the chip and what a refusal says: bytes, times and waits by hand, against the published measurements."""
import math
from pathlib import Path

import pytest

from vlsr import lookup_tables, memory_advice, split_step
from vlsr.run import make_scenario
from workloads.hf import load_config

ROOT = Path(__file__).resolve().parents[1]
QWEN4, V41 = (str(ROOT / f"data/models/{name}/config.json") for name in ("qwen4_35b_a3b", "deepseek_v4_1_flash"))
A100 = str(ROOT / "examples/chips/a100_vllm_graph.yaml")
LINK = {"name": "PCIe 4.0 x16", "bytes_per_s": 31.5e9}
PUBLISHED = lookup_tables.constants()["measured"]


def graph(model, batch, context=4096, phase="decode", formats="released"):
    cfg = load_config(model)
    return lookup_tables.off_chip(split_step.rank_workload(cfg, make_scenario(phase, batch, context, {}), None, split_step.StepEdit(formats=formats)), "host")


def test_the_tables_by_hand():
    wl, (read,) = graph(QWEN4, 16)
    assert read["table_bytes"] == 160_003_584 * 128 * 2 and read["rows"] == 16 * 16 and read["row_bytes"] == 256
    assert not any(lookup_tables.is_table(name) for name in split_step._on_chip(wl).tensors())
    assert "ngram_table" not in {row["component"] for row in split_step.weight_bytes(wl)}
    _, reads = graph(V41, 128)
    assert [r["consumer"] for r in reads] == ["L1.ple.gather", "L14.ple.gather"]
    assert sum(r["table_bytes"] for r in reads) == pytest.approx(203e9, rel=0.002)                   # the paper's figure: 256 bytes of values and 8 of scales a row
    assert all(r["rows"] == 24 * 128 for r in reads)


def test_read_time_by_hand():
    read = {"rows": 256, "row_bytes": 256}
    lines = 512                                                        # two 128-byte requests a row, 146 bytes each with the header
    carried = min(31.5e9 * 0.776, 256 * 146 / 1.3e-6)
    assert lookup_tables.read_seconds(read, LINK) == pytest.approx(1.3e-6 + lines * 146 / carried)
    assert lookup_tables.read_seconds(read, LINK) == pytest.approx(4.4e-6, rel=0.02)
    spent = lookup_tables.energy(read)
    assert spent["link:host"] == pytest.approx(lines * 146 * 8 * 167.9e-12)


def test_waits_follow_the_published_equation():
    """Table 3 of arXiv:2611.13413: both layers delayed at once. d1 = [T1 - W1]+, d14 = [T14 - W14 - d1]+."""
    windows = [PUBLISHED["window_s"][1], PUBLISHED["window_s"][14]]
    for first, second, measured in ((0.4, 9, 0.12), (0.9, 9, 0.64), (0.9, 12, 2.52), (1.5, 12, 2.51), (1.5, 15, 5.46), (2.5, 15, 5.54)):
        late = sum(lookup_tables.waits([first * 1e-3, second * 1e-3], windows))
        assert late * 1e3 == pytest.approx(measured, abs=0.2)


def test_published_reads():
    """128 sessions on four GPUs: 768 rows of each table a GPU."""
    reads = [{"rows": 768, "row_bytes": 264}] * 2
    host = lookup_tables.finish_times(reads, LINK, "host")
    low, high = PUBLISHED["dram_gather_s"]
    assert low < host[-1] < high                                       # 20 to 160 us measured over loads from 8 to 256 sessions
    disk = lookup_tables.finish_times([{"rows": 600, "row_bytes": 264}] * 2, LINK, "nvme")          # about 600 pages after duplicates are dropped
    assert disk[0] == pytest.approx(PUBLISHED["nvme_read_s"][1], rel=0.05)
    late = sum(lookup_tables.waits(disk, [PUBLISHED["window_s"][1], PUBLISHED["window_s"][14]]))
    assert late / PUBLISHED["step_s"] == pytest.approx(0.064, abs=0.01)                             # +6.4% measured with both tables on one disk


@pytest.fixture(scope="module")
def on_a100():
    import vlsr.asserted
    keep, vlsr.asserted.sensitivities = vlsr.asserted.sensitivities, lambda *a, **k: {}
    try:
        point = dict(phase="decode", batch=16, context=4096, build=None, options=None, precision=None)
        yield [split_step._simulate(QWEN4, A100, split_step.StepEdit(lookup=place), point) for place in (None, "host")]
    finally:
        vlsr.asserted.sensitivities = keep


def test_qwen4_fits_an_a100(on_a100):
    (chip, _), (host, result) = on_a100
    before, after = (r["hooks"]["split_step"] for r in (chip, host))
    assert not before["fits"] and after["fits"]
    assert before["needed_bytes"] - after["needed_bytes"] == pytest.approx(160_003_584 * 256, rel=1e-3)
    assert host["summary"]["step_time_s"] == pytest.approx(chip["summary"]["step_time_s"], rel=1e-3)
    (read,) = after["lookup"]["reads"]
    assert read["waited_s"] == 0 and read["arrives_s"] < read["window_s"]
    names = [op["name"] for op in result["report"]["ops"]]
    assert names.index("L1.ple.host_read") < names.index("L1.ple.gather")


def test_a_chip_without_a_link_says_what_it_needs(tmp_path, monkeypatch):
    import vlsr.asserted
    import yaml
    monkeypatch.setattr(vlsr.asserted, "sensitivities", lambda *a, **k: {})
    spec = yaml.safe_load((ROOT / "examples/chips/nw45_vlsr.yaml").read_text())
    spec["thermal"] = {"mode": "fixed", "junction_c": 25}
    path = tmp_path / "chip.yaml"
    path.write_text(yaml.safe_dump(spec))
    point = dict(phase="decode", batch=16, context=4096, build=None, options=None, precision=None)
    with pytest.raises(ValueError, match="has no host link, and none is assumed.*at least 0.0[0-9] GB/s"):
        split_step._simulate(QWEN4, str(path), split_step.StepEdit(lookup="host"), point)
    report, _ = split_step._simulate(QWEN4, str(path), split_step.StepEdit(lookup="host", host_link={"bytes_per_s": 1e9}), point)
    assert report["hooks"]["split_step"]["lookup"]["link"]["source"] == "stated"


def test_a_wait_lengthens_the_step(on_a100):
    """The same step on a link of 10 MB/s: the read is exposed, and time and leakage grow by the wait."""
    report, result = split_step._simulate(QWEN4, A100, split_step.StepEdit(lookup="host", host_link={"bytes_per_s": 10e6}),
                                          dict(phase="decode", batch=16, context=4096, build=None, options=None, precision=None))
    (_, _), (free, _) = on_a100
    read = report["hooks"]["split_step"]["lookup"]["reads"][0]
    assert read["waited_s"] == pytest.approx(read["arrives_s"] - read["window_s"]) and read["waited_s"] > 1e-3
    assert report["summary"]["step_time_s"] == pytest.approx(free["summary"]["step_time_s"] + read["waited_s"])
    assert report["summary"]["step_energy_j"] > free["summary"]["step_energy_j"]


def test_the_refusal_names_what_fills_memory():
    advice = memory_advice.advise(QWEN4, A100, phase="decode", batch=16, context=4096)
    first, second = advice["by_component"][:2]
    assert (first["name"], second["name"]) == ("experts", "n-gram lookup table")
    assert first["bytes"] == 40 * 256 * 3 * 2048 * 512 * 2 and second["bytes"] == 160_003_584 * 256
    host = next(c for c in advice["options"] if c["ask"] == {"lookup": "host"})
    assert host["fits"] and host["needed_bytes"] == pytest.approx(72.5e9, rel=0.002)
    assert {row["place"] for row in host["by_component"]} == {"chip", "host"}
    from vlsr.roofline import roofline_report
    with lookup_tables.on_chip_only(), pytest.raises(ValueError) as refused:        # without this the step runs with the table in host memory
        roofline_report(QWEN4, A100, phase="decode", batch=16, context=4096)
    text = str(refused.value)
    assert "fits in no memory level" in text and "experts 64.4 GB (bf16), n-gram lookup table 41.0 GB (bf16)" in text and "72.5 GB, 13.4 GB free" in text


def test_chunk_length_defaults_in_a_prefill():
    wl = split_step.rank_workload(load_config(QWEN4), make_scenario("prefill", 1, 512, {}), None, split_step.StepEdit())
    assert {op.m for op in wl.ops if op.name.endswith("chunk_kk")} == {split_step.CHUNK} == {64}
