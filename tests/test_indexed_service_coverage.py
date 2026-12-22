from dataclasses import replace

import pytest

from vlsr.ir import Access, Op, Tensor
from vlsr.mappers.base import GatherMemoryCharacterizationError, declared_traffic
from vlsr.run import load_hw


def _gather(hw, row_bytes):
    hbm = next(level for level in hw.memory if level.name == "hbm")
    table = Tensor("table", "embedding_table", 4096, "bf16")
    op = Op("lookup", "gather", "decode", 0, "bf16", (Access(table, row_bytes),),
            gather_rows=1, gather_row_bytes=row_bytes)
    return declared_traffic(op, {"table": hbm}, hw)["hbm"]["table"]


@pytest.mark.parametrize(("preset", "row_bytes"), [
    ("aws_trainium2", 4),
    ("aws_trainium2", 2048),
    ("google_tpu_v4", 2048),
    ("google_tpu_v5p", 2048),
    ("google_tpu_v6e", 2048),
    ("nvidia_h100_sxm", 2048),
])
def test_installed_hbm_row_disclosures(preset, row_bytes):
    with pytest.raises(GatherMemoryCharacterizationError) as error:
        _gather(load_hw(preset), row_bytes)
    completion = error.value.memory_completion
    assert completion["row_bytes"] == row_bytes
    assert set(completion["missing"]) == set(completion["unpublished"])
    required = {"memory.hbm.random_access_efficiency"}
    # H100 SXM and TPU v5p state estimated ready-request controllers; the other presets leave them undisclosed.
    controller = "memory.hbm.controller_pipeline"
    if preset in {"nvidia_h100_sxm", "google_tpu_v5p"}:
        assert controller not in completion["missing"]
    else:
        required.add(controller)
    granule = "memory.hbm.access_granularity_bytes"
    # TPU v4 publishes its 512 B tensor-DMA word and states estimated HBM command spacing and
    # controller staging; its delivered indexed intake stays undisclosed.
    # H100 SXM states the 32-byte L2 sector and an estimated random-read rate, and discloses the same intake.
    if preset in {"google_tpu_v4", "nvidia_h100_sxm"}:
        assert not {granule, *required} & set(completion["missing"])
        required = {"memory.hbm.indexed_consumer_intake"}
    else:
        required.add(granule)
    assert required <= set(completion["missing"])
    assert completion["added_kernel_s"] is None
    assert completion["indexed_consumer_intake"]["bytes_per_s"] is None
    assert completion["gather_hbm_bound"]["installed_supply_bytes_per_s"] > 0


def _test_hbm(fields, **inputs):
    # Modify compiled state to exercise missing and alternate inputs independently.
    hw = load_hw("aws_trainium2")
    rows = hw.meta["unpublished_inputs"]
    selected = {f"memory.hbm.{field}": rows[f"memory.hbm.{field}"] for field in fields}
    memory = [replace(level, **inputs) if level.name == "hbm" else level for level in hw.memory]
    return replace(hw, memory=memory, meta={**hw.meta, "unpublished_inputs": selected})


@pytest.mark.parametrize(("declared", "available", "value"), [
    ("indexed_read_issue_ns", "random_access_efficiency", 0.5),
    ("random_access_efficiency", "indexed_read_issue_ns", 2.0),
])
def test_indexed_alternative_with_service_value(declared, available, value):
    hw = _test_hbm([declared], access_granularity_bytes=32, **{available: value})
    traffic = _gather(hw, 4)
    assert traffic.random and traffic.read_bytes == 32


def test_indexed_alternative_with_missing_granule():
    hw = _test_hbm(["indexed_read_issue_ns", "controller_pipeline"])
    with pytest.raises(GatherMemoryCharacterizationError) as error:
        _gather(hw, 4)
    completion = error.value.memory_completion
    assert set(completion["missing"]) == {
        "memory.hbm.access_granularity_bytes", "memory.hbm.indexed_read_issue_ns",
        "memory.hbm.controller_pipeline",
    }
    assert set(completion["unpublished"]) == {
        "memory.hbm.indexed_read_issue_ns", "memory.hbm.controller_pipeline",
    }


def test_indexed_alternatives_without_matching_disclosure():
    hw = _test_hbm(["indexed_read_issue_ns", "controller_pipeline"], access_granularity_bytes=32)
    with pytest.raises(GatherMemoryCharacterizationError) as error:
        _gather(hw, 8)
    completion = error.value.memory_completion
    assert completion["missing"] == ["memory.hbm.random_access_efficiency"]
    assert "unpublished" not in completion


def test_staging_reservation_assertion_replaces_the_estimate_of_its_receiving_tier():
    from vlsr.unpublished import unavailable

    preset = "nvidia_h100_sxm"
    reservation = "memory.hbm.staging_buffer_bytes.l2"
    assertion = {"value": "4KiB", "source": "Test transfer buffer", "scope": "memory.hbm"}
    bare = load_hw(preset)
    # Fills in flight at the rated bandwidth over the measured 353 ns HBM load latency (Little's law).
    estimate = 3.35e12 * 353e-9
    assert next(level for level in bare.memory if level.name == "hbm").staging_buffer_bytes == {
        "l2": pytest.approx(estimate)}
    assert reservation not in bare.meta["unpublished_inputs"]
    hw = load_hw(preset, patch={"asserted": {reservation: assertion}})
    hbm = next(level for level in hw.memory if level.name == "hbm")
    assert hbm.staging_buffer_bytes == {"l2": 4096}
    assert hw.meta["asserted_inputs"][reservation]["value"] == 4096
    assert hw.meta["asserted_inputs"][reservation]["derived_value"] == pytest.approx(estimate)
    assert reservation not in unavailable(hw)
    assert "memory.hbm.indexed_consumer_intake" in unavailable(hw)
    with pytest.raises(ValueError, match="staging_buffer_bytes.smem"):
        load_hw(preset, patch={"asserted": {"memory.hbm.staging_buffer_bytes.smem": assertion}})
