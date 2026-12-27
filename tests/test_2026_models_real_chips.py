"""Every bundled May-Dec 2026 model on every commercial GPU preset: it runs with finite results, or says why not.

Each in the format it was released in, widened where the chip does not multiply it. A model that fits in HBM reports a
positive rate and a finite energy. One that does not is refused as a memory limit.
"""
import json
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from pathlib import Path

import pytest

from vlsr import ui_engine
from vlsr.ir import Access, AddressSpan, Op, Tensor, Workload
from vlsr.evaluate import select_unit
from vlsr.mappers.base import EvaluationError, GatherMemoryCharacterizationError, declared_traffic
from vlsr.mappers.builtin import AnalyticMapper
from vlsr.pipeline import compose_pipeline
from vlsr.run import load_hw

B200, H100, A100, MI300X = CHIPS = ("nvidia_b200", "nvidia_h100_sxm", "nvidia_a100_sxm4_80gb", "amd_mi300x")
# Fewest chips (of 1, 2, 4, 8) whose HBM holds each model, in its released formats, at every point below; None: more than eight.
FEWEST = {
    "muse_glimmer_30b": {B200: 1, H100: 1, A100: 1, MI300X: 1},
    "qwen4_35b_a3b": {B200: 1, H100: 1, A100: 1, MI300X: 1},          # BF16: 111 GB with its n-gram table, which an A100 or an H100 may keep in host memory
    "inkling_2_mini": {B200: 1, H100: 1, A100: 1, MI300X: 1},
    "nemotron_cascade3_30b_a3b": {B200: 1, H100: 1, A100: 1, MI300X: 1},
    "glm5_3_flash": {B200: 2, H100: 4, A100: 4, MI300X: 2},
    # Four A100s or H100s hold it with its n-gram tables in host memory (vlsr.lookup_tables).
    "deepseek_v4_1_flash": {B200: 2, H100: 4, A100: 4, MI300X: 4},
    "deepseek_v4_pro": {B200: 8, H100: None, A100: None, MI300X: 8},
    "kimi_k3_1_pro": {B200: None, H100: None, A100: None, MI300X: None},
}
ONE_USER_ONLY = {("kimi_k3_1_pro", MI300X, 8, "decode", 1, 4096)}          # fits here and at no other point
POINTS = (("decode", 1, 4096), ("decode", 16, 4096), ("prefill", 1, 2048))
BF16 = dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")


def evaluate(model, chip, chips, phase, batch, context, precision=None):
    config = {"hardware": {"extends": chip}, "workload": {
        "model": model, "phase": phase, "batch": batch, "context": context, "parallelism": {"tp": chips},
        **({"precision": precision} if precision else {})}}
    resolved, _ = ui_engine.resolve(config)
    out = ui_engine.run_point(ui_engine.evaluation_config(resolved, hosted=False, local_dir=None), "fast",
                              str(ui_engine.repo_root()))
    keep = ("ok", "kind", "feasible", "tokens_per_s", "j_per_token", "step_time_s", "power_w", "infeasible_category",
            "error_type", "refusal_reason", "infeasible_reason")
    return {key: out.get(key) for key in keep}


def cases():
    """Every point on eight chips, and the first point at the fewest chips that hold the model and at half of that."""
    for model, row in FEWEST.items():
        for chip, fewest in row.items():
            yield from ((model, chip, 8, *point) for point in POINTS)
            if fewest in (1, 2, 4):
                yield model, chip, fewest, *POINTS[0]
            if fewest is None or fewest > 1:
                yield model, chip, (fewest or 2) // 2, *POINTS[0]


CASES = list(cases())
QWEN4_BF16 = [("qwen4_35b_a3b", H100, chips, *POINTS[0], "bf16") for chips in (2, 8)]
INKLING_PREFILL = [("inkling_2_mini", chip, 1, *POINTS[2]) for chip in (B200, H100)]


@pytest.fixture(scope="module")
def results():
    """All points, evaluated in worker processes: the A100 points take tens of seconds each."""
    workers = max(1, min(12, int(os.environ.get("VLSR_WORKERS") or max(1, (os.cpu_count() or 2) - 2))))
    # The slowest first, so that none is left to run alone at the end.
    order = sorted(CASES, key=lambda case: (case[1] != A100, case[2]))
    if workers == 1:
        out = {case: evaluate(*case) for case in order}
        out |= {case: evaluate(*case[:-1], BF16) for case in QWEN4_BF16}
        yield out
        return
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {case: pool.submit(evaluate, *case) for case in order}
        jobs |= {case: pool.submit(evaluate, *case[:-1], BF16) for case in QWEN4_BF16}
        jobs |= {case: pool.submit(evaluate, *case) for case in INKLING_PREFILL}
        yield {case: job.result() for case, job in jobs.items()}


@pytest.mark.parametrize("case", CASES, ids=lambda case: "-".join(map(str, case)))
def test_a_model_runs_or_is_refused_for_memory(results, case):
    model, chip, chips, *_ = case
    out, fewest = results[case], FEWEST[model][chip]
    assert out["ok"] is True
    if case not in ONE_USER_ONLY and (fewest is None or chips < fewest):
        assert out["feasible"] is False and out["infeasible_category"] == "memory", out
        assert out["error_type"] == "CapacityError" and "fits in no memory level" in out["refusal_reason"]
        assert out["infeasible_reason"].startswith("Does not fit") and out["tokens_per_s"] is None
    else:          # Qwen4 on the H100 too: its unpublished lookup rate is taken at the slow end and the range is stated (tests/test_lookup_bound.py)
        assert out["feasible"] is True, out
        for metric in ("tokens_per_s", "j_per_token", "step_time_s", "power_w"):
            assert math.isfinite(out[metric]) and out[metric] > 0, (metric, out)


def test_the_matrix_covers_the_bundled_2026_models():
    root = ui_engine.repo_root()
    catalog = json.loads((root / "data/models/catalog.json").read_text())["models"]
    released = {row["id"] for row in catalog if row.get("released", "") >= "2026-05"}
    assert released == set(FEWEST)


@pytest.mark.parametrize("case", QWEN4_BF16, ids=lambda case: f"{case[2]}-chips")
def test_qwen4_runs_on_h100_when_its_rows_are_wider_than_the_undisclosed_size(results, case):
    out = results[case]
    assert out["feasible"] is True and out["tokens_per_s"] > 0 and out["j_per_token"] > 0


# ---- a newer generation is not slower than the one before it ----

def test_inkling_prefill_on_b200_is_not_slower_than_on_h100(results):
    """B200 ran it 15x slower than H100 while its fp32 attention residuals were padded to Tensor Core tiles."""
    b200, h100 = (results[case]["tokens_per_s"] for case in INKLING_PREFILL)
    assert b200 > h100


@pytest.mark.parametrize("newer, older", [(B200, H100), (H100, A100)])
def test_no_model_runs_slower_on_the_newer_generation(results, newer, older):
    pairs = {(model, *point): [results[(model, chip, 8, *point)]["tokens_per_s"] for chip in (newer, older)]
             for model in FEWEST for point in POINTS}
    pairs = {key: rates for key, rates in pairs.items() if all(rates)}
    assert len(pairs) >= 12          # four models or more run on both chips, at three points each
    slower = {key: rates for key, rates in pairs.items() if rates[0] < 0.85 * rates[1]}
    assert not slower


@pytest.mark.parametrize("chip, unit, fma_per_sm", [(B200, "sm_fp32", 128), (H100, "cuda_cores", 128), (A100, "sm_fp32", 64)])
def test_fp32_matmuls_run_on_the_fp32_lanes_without_tile_padding(chip, unit, fma_per_sm):
    hw = load_hw(chip)
    # Inkling 2 Mini attention residuals: 2,048 tokens, each a 1 x 3 x 2304 product.
    op = Op("scores", "matmul", "prefill", 2 * 2048 * 3 * 2304, "fp32", m=1, n=3, k=2304, count=2048)
    chosen, run, _ = select_unit(hw, op, {}, {})
    assert (chosen.name, run.compute_fmt) == (unit, "fp32")
    cycles = AnalyticMapper().map(op, chosen, hw, {}).cycles
    assert cycles == pytest.approx(2048 * 3 * 2304 / (chosen.count * fma_per_sm))
    bf16, *_ = select_unit(hw, replace(op, compute_fmt="bf16"), {}, {})
    assert bf16.kind == "tensor_core"


@pytest.mark.parametrize("chip", [B200, H100])
def test_nvidia_fp32_lanes_do_not_take_a_matmul_format_no_unit_supports(chip):
    op = Op("scores", "matmul", "prefill", 2.0, "int4", m=1, n=1, k=1)
    with pytest.raises(EvaluationError, match="no matmul unit supports it"):
        select_unit(load_hw(chip), op, {}, {})


@pytest.mark.parametrize("chip, expected_vec", [
    (B200, "sm_fp32"),
    (H100, "cuda_cores"),
    (A100, "sm_fp32"),
    (MI300X, "cu_vector"),
    ("intel_gaudi3", "tpc"),
])
def test_subtile_bf16_matmul_lowers_to_vector_lanes_without_catastrophic_padding(chip, expected_vec):
    """Degenerate sub-tile matmuls (e.g. 1x3 residuals, tiny routers) lower to vector FMA lanes."""
    from vlsr.evaluate import evaluate as eval_wl
    hw = load_hw(chip)
    a = Tensor("a", "activation", 2048 * 1 * 2304 * 2 // 100, "bf16")
    b = Tensor("b", "weight", 2048 * 2304 * 3 * 2 // 100, "bf16")
    c = Tensor("c", "activation", 2048 * 1 * 3 * 2 // 100, "bf16")
    op = Op("res", "matmul", "prefill", 2.0 * 2048 * 3 * 2304, "bf16",
            accesses=(Access(a, a.bytes), Access(b, b.bytes), Access(c, 0, c.bytes)),
            m=1, n=3, k=2304, count=2048)
    rep = eval_wl(hw, Workload("subtile", "prefill", 1, 1, 1, ops=[op]), exclude_terms=("thermal",))
    rec = rep.ops[0]
    assert rec.units == [expected_vec]
    assert rec.time_s < 5e-6
    assert any("lowered skinny" in n for n in rec.notes)


# ---- the H100 random-read inputs ----

def read(hw, row_bytes, level="hbm", spans=(), rows=1, table_bytes=1 << 24):
    table = Tensor("table", "embedding_table", table_bytes, "bf16")
    op = Op("lookup", "gather", "decode", 0, "bf16", (Access(table, rows * row_bytes),), gather_rows=rows,
            gather_row_bytes=row_bytes, ordered_spans=spans)
    return declared_traffic(op, {"table": next(m for m in hw.memory if m.name == level)}, hw)[level]["table"]


def test_h100_random_reads_are_derived_from_hbm3_replays():
    hw = load_hw(H100)
    hbm = next(level for level in hw.memory if level.name == "hbm")
    # Whole rows of 2,048 bytes at random addresses over the rate of a stream, both replayed in Ramulator's HBM3, times the record's stream (docs/results/for_sale.md).
    runs = json.loads((Path(__file__).resolve().parents[1] / "vlsr/backends/ramulator_data/hbm3.json").read_text())["results"]
    stream = next(r for r in runs if r["pattern"] == {"kind": "stream_read"})["bandwidth_fraction"]
    rows = next(r for r in runs if r["pattern"].get("kind") != "stream_read" and 2048 in r["pattern"].values() and r["writes_served"] == 0)["useful_bandwidth_fraction"]
    assert hbm.random_access_efficiency == pytest.approx(rows / stream * 0.931, rel=2e-3)
    assert hbm.staging_buffer_bytes["l2"] == pytest.approx(hbm.bandwidth_bytes_per_s * 353e-9)
    assert read(hw, 128).random and read(hw, 1024).random
    assert not read(hw, 2304).random and not read(hw, 3 << 20).random
    with pytest.raises(GatherMemoryCharacterizationError, match="indexed_consumer_intake"):
        read(hw, 2048)


# ---- rows at known addresses (the sampler's last logit slice) ----

@pytest.mark.parametrize("chip, level", [(A100, "l2"), (MI300X, "infinity_cache")])
def test_a_slice_at_known_addresses_counts_the_granules_it_touches(chip, level):
    hw = load_hw(chip)
    granule = int(next(m for m in hw.memory if m.name == level).access_granularity_bytes)
    offset, size, stride, rows = 399_360, 1512, 400_872, 16           # Inkling 2 Mini, BF16 logits of 16 rows
    touched = sum((offset + i * stride + size - 1) // granule - (offset + i * stride) // granule + 1
                  for i in range(rows))
    traffic = read(hw, size, level, (AddressSpan("table", offset, size, "read", rows, stride),), rows)
    assert traffic.read_bytes == touched * granule and traffic.random
    # Without stated addresses the count depends on the row, so the read is still refused.
    with pytest.raises(GatherMemoryCharacterizationError, match="indexed row addresses are required"):
        read(hw, size, level, rows=rows)


def test_stated_addresses_follow_a_tensor_that_is_renamed():
    span = AddressSpan("table", 0, 64, "read", 2, 128)
    op = Op("load", "gather", "decode", 0, "bf16", (Access(Tensor("table", "activation", 256, "bf16"), 128),),
            gather_rows=2, gather_row_bytes=64, ordered_spans=(span,))
    composed = compose_pipeline([("draft", Workload("draft", "decode", 1, 1, 1, [op], {}))])
    renamed, = composed.ops
    assert renamed.accesses[0].tensor.name != "table"
    assert [row.tensor for row in renamed.ordered_spans] == [renamed.accesses[0].tensor.name]
