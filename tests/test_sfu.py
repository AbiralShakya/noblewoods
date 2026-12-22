"""The special-function unit (physical/openroad/sfu): its arithmetic model, its reciprocal operation class, and how the
chip spec installs it. Each expected value is derived in the comment beside it."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SFU = ROOT / "physical/openroad/sfu"
sys.path.insert(0, str(SFU))
import sfu_model as S  # noqa: E402

from vlsr.backends.vector_roofline import rate_key  # noqa: E402
from vlsr.mappers.base import class_value  # noqa: E402


def test_specials_follow_the_documented_spec():
    # spec in sfu_model.py / sfu.v header: FTZ inputs, rcp(+-0) = +-inf, rcp(+-inf) = +-0, rsqrt(x<0) = qNaN,
    # rsqrt(+-0) = +-inf, rsqrt(+inf) = +0, NaN -> 0x7fc00000, rcp results below 2^-126 flush to signed zero.
    words = np.array([0x00000000, 0x80000000, 0x00000001, 0x7F800000, 0xFF800000, 0x7F800001, 0xBF800000,
                      0x7F000000], np.uint32)
    rcp = S.evaluate("rcp", S.CONFIGS["l12"]["rcp"], words)
    rsq = S.evaluate("rsqrt", S.CONFIGS["l12"]["rsqrt"], words)
    assert [hex(v) for v in rcp[:6]] == [hex(v) for v in (0x7F800000, 0xFF800000, 0x7F800000, 0, 0x80000000,
                                                          0x7FC00000)]
    assert rcp[7] == 0                       # 1/2^127 = 2^-127 is subnormal -> flushed
    # 1/(-1) is not exact (the unit is not correctly rounded): negative, within the exhaustive bound
    bound = json.loads((SFU / "accuracy_exhaustive.json").read_text())["l12.rcp"]["accuracy"]["max_rel"]
    assert rcp[6] >> 31 == 1 and abs(float(S.as_float(rcp[6:7])[0]) + 1) <= bound
    assert [hex(v) for v in rsq[:7]] == [hex(v) for v in (0x7F800000, 0xFF800000, 0x7F800000, 0, 0x7FC00000,
                                                          0x7FC00000, 0x7FC00000)]
    # 1/sqrt(2^127) = 2^-63.5: exponent field 127 - 64 = 63, within the l12 rsqrt bound 6.3e-5 (exhaustive)
    assert rsq[7] >> 23 == 63
    bound = json.loads((SFU / "accuracy_exhaustive.json").read_text())["l12.rsqrt"]["accuracy"]["max_rel"]
    assert abs(float(S.as_float(rsq[7:8])[0]) / 2 ** -63.5 - 1) <= bound


def test_accuracy_within_the_linear_interpolation_bound():
    # Linear interpolation over an interval of width h = 2^-m has error max|f''| h^2 / 8 (Taylor). rcp on [1,2):
    # f'' = 2/X^3 <= 2, m = 5: 2 * 2^-10 / 8 = 2^-12 = 2.44e-4 absolute, relative to f >= 0.5 at most 4.9e-4;
    # centring C0 halves it (minimax of a convex error): <= 2.44e-4. Measured on a 2^20-point sample of significands.
    rng = np.random.default_rng(0)
    f = rng.integers(0, 1 << 23, 1 << 20)
    for fn, ref in (("rcp", lambda x: 1 / x), ("rsqrt", lambda x: 1 / np.sqrt(x))):
        for E in (127, 128):
            bits = ((E << 23) | f).astype(np.uint32)
            x = bits.view(np.float32).astype(np.float64)
            y = S.as_float(S.evaluate(fn, S.CONFIGS["l12"][fn], bits)).astype(np.float64)
            assert np.max(np.abs(y - ref(x)) / ref(x)) < 2.44e-4


def test_rtl_vectors_match_the_model():
    # The RTL testbench compares sfu.v against vectors_l12.txt; the vectors must be the model's own output.
    lines = (SFU / "vectors_l12.txt").read_text().split("\n")[:4000:7]
    for line in filter(None, lines):
        op, x, y = line.split()
        fn = "rsqrt" if op == "1" else "rcp"
        got = S.evaluate(fn, S.CONFIGS["l12"][fn], np.array([int(x, 16)], np.uint32))[0]
        assert int(got) == int(y, 16)


def test_reciprocal_runs_as_a_divide_where_no_unit_lists_it():
    # A reciprocal is a divide with numerator 1: without its own entry it takes the divide's rate and energy, so
    # results on hardware without an SFU are unchanged by the new class.
    table = {"div": 0.25, "div:bf16": 0.5, "fma": 4.0}
    assert class_value(table, "recip", "fp32") == 0.25
    assert class_value(table, "recip", "bf16") == 0.5
    assert class_value({**table, "recip": 1.0}, "recip", "fp32") == 1.0

    class Unit:
        vector_rates = {"div": 0.25}
    assert rate_key(Unit, "recip", "fp32") == "div"


def test_sigmoid_is_a_reciprocal_in_the_workload():
    from workloads.builders import _sigmoid, _silu
    assert _sigmoid(10) == {"exp": 10.0, "add": 10.0, "recip": 10.0}
    assert _silu(10) == {"exp": 10.0, "add": 10.0, "recip": 10.0, "mul": 10.0}


def test_chip_spec_installs_one_sfu_per_fpnew_bank():
    # nw45_sfu = nw45_final + special_units.sfu. The FPnew default bank has 4 lanes and 2 dividers; the runner
    # scales it to 32 banks over 8 arrays (4 per array), so 4 SFUs per array-row, each one result per cycle:
    # reciprocal rate 4 / cycle against the dividers' 8 / 12 = 0.67 / cycle, a factor of 6.
    import vlsr.logic as lg
    from vlsr.chipspec import compile_chip
    from vlsr.chipspec.runner import _design_scope
    card = json.loads((ROOT / "vlsr/chipspec/data/sfu.json").read_text())["simulator_inputs"]
    chip = compile_chip(ROOT / "examples/chips/nw45_sfu.yaml")
    assert chip.design_edits["sfu"]
    with _design_scope({**chip.design_edits, "sfu": False}):      # nw45_final: the same bank without SFUs
        base = lg.vector_bank(4, 2, 3, "fp32")[0]
    with _design_scope(chip.design_edits):
        row = lg.vector_bank(4, 2, 3, "fp32")[0]
    assert row["sfu_units"] == 4 and row["vector_dividers"] == 8
    for op in ("recip", "rsqrt"):
        ins = row["instructions"][op]
        assert (ins["resource"], ins["issue_cycles"], ins["result_latency_cycles"]) == ("sfu", 1, card["latency_cycles"])
        assert ins["dynamic_pj"] == card["energy_pj_per_result"][op]
        assert op not in row["recipes"]
    # area, leakage and idle energy: nw45_final's bank row plus four SFUs
    assert math.isclose(row["leakage_w"], base["leakage_w"] + 4 * card["leakage_w"])
    assert math.isclose(row["core_area_um2"], base["core_area_um2"] + 4 * card["area_um2"])
    assert math.isclose(row["idle_pj_per_cycle"], base["idle_pj_per_cycle"] + 4 * card["idle_pj_per_cycle"])


def test_only_the_measured_sfu_exists():
    from vlsr.chipspec import compile_chip
    import yaml
    spec = yaml.safe_load((ROOT / "examples/chips/nw45_sfu.yaml").read_text())
    spec["compute"]["special_units"]["sfu"] = "fast"
    with pytest.raises(ValueError, match="special_units.sfu"):
        compile_chip(spec)


@pytest.mark.parametrize("choice,impl,policy", [("gumbel_max", "gumbel_max", "categorical"),
                                                 ("greedy", "gumbel_max", "greedy"),
                                                 ("streaming", "streaming", "categorical")])
def test_sampling_choice_overrides_the_base_sampler(choice, impl, policy):
    # The interposer base decodes greedily (workload.build.sampling_policy: greedy); choices.sampling replaces both
    # the sampler and its policy for the chip.
    from types import SimpleNamespace
    from vlsr.chipspec.runner import _mutate
    d = {"workload": {"phase": "decode", "build": {"gdn_chunk_size": 64, "sampling_policy": "greedy"}}, "hardware": {}}
    _mutate(d, SimpleNamespace(design_edits={"sampling": choice}, spec={}), "m")
    b = d["workload"]["build"]
    assert (b["sampling_implementation"], b["sampling_policy"], b["gdn_chunk_size"]) == (impl, policy, 64)


def test_sfu_recipes_replace_the_divider_log_only_with_log2_present():
    from vlsr.vector_recipes import RECIPES, SFU_RECIPES, counts_for, steps_for
    fpnew = {"fma", "mul", "add", "sub", "div", "int_and", "int_add", "int_sub", "int_to_float", "compare", "select"}
    assert steps_for("log_positive_sum", fpnew) is RECIPES["log_positive_sum"]      # divide-based, as before
    assert steps_for("log_positive_sum", fpnew | {"log2"}) is SFU_RECIPES["log_positive_sum"]
    assert counts_for("log_positive_sum", fpnew | {"log2"}).get("div", 0) == 0
    assert steps_for("exp", fpnew | {"exp2"}) is SFU_RECIPES["exp"]
    assert steps_for("exp", fpnew) is RECIPES["exp"]


def _run_sfu_recipe(name, x):
    # The SFU recipe executed step by step in fp32, the log2 / exp2 steps by the bit-accurate SFU model (l12).
    from vlsr.vector_recipes import SFU_RECIPES
    f32 = lambda w: np.asarray(w, np.uint32).view(np.float32)
    st = {"a": S.as_bits(np.asarray(x, np.float32))}
    for res, op, *args in SFU_RECIPES[name]:
        v = [st[a] if isinstance(a, str) else np.full(st["a"].shape, a, np.uint32) for a in args]
        if op in ("log2", "exp2"):
            r = S.evaluate(op, S.CONFIGS["l12"][op], v[0])
        elif op == "int_and":
            r = v[0] & v[1]
        elif op == "compare":
            r = (f32(v[0]) > f32(v[1])).astype(np.uint32)
        elif op == "select":
            r = np.where(v[0] != 0, v[1], v[2]).astype(np.uint32)
        else:
            a, b = f32(v[0]).astype(np.float64), f32(v[1]).astype(np.float64)
            r = S.as_bits({"sub": a - b, "mul": a * b, "fma": a * b + (f32(v[2]) if len(v) > 2 else 0)}[op]
                          .astype(np.float32))
        st[res] = np.asarray(r, np.uint32)
    return f32(st[res]).astype(np.float64)


def test_sfu_natural_log_is_relatively_accurate_near_one():
    # Within |x - 1| < 2^-4 the series' truncation is |t|^4/5 < 3.1e-6 relative (alternating series) plus a few fp32
    # roundings (~2^-22 each): bound 4e-6. Outside, log2's absolute error 1.05e-4 times ln 2 over |ln x| >= 0.0606:
    # bound 1.2e-3 relative, and 1.05e-4 * ln 2 = 7.3e-5 absolute.
    rng = np.random.default_rng(3)
    near = (1 + rng.uniform(-2 ** -4, 2 ** -4, 20000)).astype(np.float32)
    near = near[near != 1]
    far = np.exp(rng.uniform(-40, 40, 20000)).astype(np.float32)
    far = far[np.abs(np.log(far.astype(np.float64))) > 0.0607]
    for x, bound in ((near, 4e-6), (far, 1.2e-3)):
        ref = np.log(x.astype(np.float64))
        got = _run_sfu_recipe("log_positive_sum", x)
        assert np.max(np.abs(got - ref) / np.abs(ref)) < bound


def test_four_function_rtl_vectors_match_the_model():
    lines = (SFU / "vectors4_l12.txt").read_text().split("\n")
    fns = ("rcp", "rsqrt", "log2", "exp2")
    for line in filter(None, lines[::97]):
        op, x, y = line.split()
        fn = fns[int(op)]
        assert int(S.evaluate(fn, S.CONFIGS["l12"][fn], np.array([int(x, 16)], np.uint32))[0]) == int(y, 16)
