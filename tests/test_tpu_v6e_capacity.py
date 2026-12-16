from noblewoods.design import inspect_config
from noblewoods.run import load_hw


def test_tpu_hbm_uses_published_allocatable_capacity():
    hardware = load_hw("google_tpu_v6e")
    hbm = next(tier for tier in hardware.memory if tier.name == "hbm")
    assert hbm.capacity_bytes == 31.25 * 2**30
    fields = inspect_config({"hardware": "google_tpu_v6e"})["fabric"]["input_evidence"]["fields"]
    assert fields["memory.hbm.capacity"]["kind"] == "published"
    assert "user-allocatable HBM per chip" in fields["memory.hbm.capacity"]["source"]
