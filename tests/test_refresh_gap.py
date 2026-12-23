"""accuracy.hbm_refresh_gap: products that stream weights wait when HBM refreshes and the stream buffer is empty."""
import pytest

from vlsr import accuracy
from vlsr.array_corrections import stream_buffer
from vlsr.hbm_accuracy import refresh_wait_s

GAP = {"tRFC_ns": 490.0, "tREFI_ns": 3900.0, "refill_ns": 130.0, "buffer_bytes": 256 * 1024}
RATE = 8 * 512 / (3.138e-9 * 1.92)                       # eight skewed loaders of nw45_vlsr_realistic


def test_against_the_rtl():
    """Extra clocks on the 76 one-token experts: 12.9% behind 128 KiB, 6.9% behind 256, none behind 512 (docs/results/array_rtl.md)."""
    for kib, rtl in ((128, 0.129), (256, 0.069), (512, 0.0)):
        assert refresh_wait_s({**GAP, "buffer_bytes": kib * 1024}, RATE, 1.0, 0.5) == pytest.approx(rtl, abs=0.021)


def test_no_wait_where_none_belongs():
    assert refresh_wait_s(GAP, 0, 1.0, 0.0) == 0.0
    assert refresh_wait_s(GAP, RATE / 10, 1.0, 0.1) == 0.0             # a slow reader lives off the buffer
    assert refresh_wait_s(GAP, RATE, 1.0, 0.99) == 0.0                 # HBM is the limit: its share of the pins has refresh in it


def test_a_deeper_buffer_costs_registers():
    with accuracy.scope({"expert_weights": "streamed", "hbm_refresh_gap": "counted"}):
        small = stream_buffer(2)
    with accuracy.scope({"expert_weights": "streamed", "hbm_refresh_gap": "counted_512k"}):
        large = stream_buffer(2)
    assert large["bytes"] == 2 * small["bytes"] == 512 * 1024 and large["area_mm2"] == pytest.approx(2 * small["area_mm2"])


def test_it_needs_the_stream_buffer():
    from vlsr.hbm_accuracy import apply
    record = {"technology": "hbm4", "timings_ns": {"tRFC_all": 490.0, "tREFI": 3900.0}, "instance_capacity_bytes": 1}
    with accuracy.scope({"hbm_refresh_gap": "counted"}), pytest.raises(ValueError, match="expert_weights"):
        apply({"dram_timing": record, "capacity_bytes": 2, "assumptions": {}}, {"hbm_refresh_gap": "counted"})
