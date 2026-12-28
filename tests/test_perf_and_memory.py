"""Startup cost, bounded caches, and reuse that never changes a number."""
import gc
import json
import os
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
LLAMA8 = ROOT / "data/models/llama3_1_8b/config.json"
ENV = {**os.environ, "PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1"}
HEAVY = ("matplotlib", "numba", "scipy", "numpy", "vlsr.evaluate", "vlsr.design")
B200 = "nvidia_b200"


def dumped(value):
    """Every float by its repr, so equal text is equal bits."""
    return json.dumps(value, sort_keys=True, default=repr)


@pytest.fixture(scope="module")
def small_model(tmp_path_factory):
    """Llama 3.1 8B cut to two layers and a small vocabulary: a full evaluation in well under a second."""
    path = tmp_path_factory.mktemp("small_llama") / "config.json"
    path.write_text(json.dumps({**json.loads(LLAMA8.read_text()), "num_hidden_layers": 2, "vocab_size": 2048}))
    return str(path)


@pytest.fixture(autouse=True)
def no_remembered_steps(monkeypatch):
    from vlsr import step_memo

    monkeypatch.delenv("VLSR_NO_CACHE", raising=False)
    step_memo.clear()
    yield
    step_memo.clear()


# ---- startup ---------------------------------------------------------------------------------------------------------
def test_help_starts_without_the_evaluator():
    code = ("import sys\nfrom vlsr.cli import main\n"
            "try:\n    main(['--help'])\nexcept SystemExit as stop:\n    assert stop.code == 0\n"
            f"print('LOADED', [name for name in {HEAVY!r} if name in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], env=ENV, capture_output=True, text=True, check=True).stdout
    assert "usage: vlsr" in out and out.splitlines()[-1] == "LOADED []"


def test_help_takes_little_processor_time():
    """Processor time, best of three: wall time on a shared machine says more about its neighbours."""
    code = ("import time\nfrom vlsr.cli import build_parser\nbuild_parser().format_help()\n"
            "print(time.process_time())")
    seconds = min(float(subprocess.run([sys.executable, "-c", code], env=ENV, capture_output=True, text=True,
                                       check=True).stdout) for _ in range(3))
    assert seconds < 0.25


def test_evaluator_errors_are_still_input_errors():
    from vlsr import cli
    from vlsr.evaluate import EvaluationError

    assert issubclass(EvaluationError, cli._INPUT_ERRORS)


# ---- bounded caches --------------------------------------------------------------------------------------------------
def _module_caches():
    """(name, entries, limit) of every lru_cache of the loaded vlsr and silicon modules."""
    kind = type(lru_cache(lambda: None))
    found = {id(value): (f"{name}.{key}", value) for name, module in list(sys.modules.items())
             if name.split(".")[0] in ("vlsr", "silicon", "workloads") and module is not None
             for key, value in list(vars(module).items()) if isinstance(value, kind)}
    return [(name, cache.cache_info().currsize, cache.cache_info().maxsize) for name, cache in found.values()]


def test_repeated_evaluations_leave_no_growing_cache_or_open_file(small_model):
    from vlsr import api, clock_domains, dram_timing, marginal_trace

    descriptors = Path("/dev/fd")

    def visit(index):
        card = api.run(small_model, B200 if index % 4 else "nvidia_a100_sxm4_80gb", batch=1 + index % 5,
                       context=256 * (1 + index % 7), phase=("decode", "decode", "prefill")[index % 3])
        assert card.feasible, card.infeasible

    for index in range(4):
        visit(index)
    gc.collect()
    opened, objects = len(list(descriptors.iterdir())), len(gc.get_objects())
    for index in range(4, 24):
        visit(index)
    gc.collect()
    assert len(list(descriptors.iterdir())) <= opened
    assert len(gc.get_objects()) < 1.25 * objects           # reports, plans and pricing memos are gone
    for name, entries, limit in _module_caches():
        # Unbounded caches are left only where the keys are few by construction: installed files, nodes, types.
        assert entries <= (limit if limit is not None else 64), name
    assert len(dram_timing._ADDRESSED_RESULTS) <= dram_timing._ADDRESSED_RESULT_LIMIT
    assert len(clock_domains._STITCH_SCHEDULES) <= clock_domains._STITCH_SCHEDULE_LIMIT
    assert len(marginal_trace._long_tuple_keys) <= marginal_trace._LONG_TUPLE_KEYS


def test_caches_keyed_by_a_continuous_value_have_a_limit():
    from vlsr import clock_htree
    from vlsr.backends import ramulator
    from vlsr.derivations import clock_tree

    for cache in (clock_htree._route, clock_tree.tree_tech, clock_tree._square_tile_tree, ramulator._pattern_cached):
        assert cache.cache_info().maxsize is not None, cache.__name__


def test_make_room_drops_the_oldest():
    from silicon.calibrate import _make_room

    cache = {1: "a", 2: "b", 3: "c"}
    _make_room(cache, 2)
    assert cache == {3: "c"}
    _make_room(cache, 2)
    assert cache == {3: "c"}


def test_diagnostic_reports_are_not_collected():
    from types import SimpleNamespace

    from vlsr import clock_domains as clocks

    report = SimpleNamespace(ops=[])
    with clocks.collect_mapped_reports() as (reports, words, _):
        with clocks.isolate_mapped_reports():
            assert clocks._REPORTS.get() is not None        # a nested diagnostic still isolates itself
            clocks._WORDS.get()["kernel"] = {}
            assert clocks.record_mapped_report(report) is report
            assert not clocks._REPORTS.get() and not clocks._WORDS.get()
        clocks.record_mapped_report(report)
    assert reports == [(report, {})]


def test_collector_setting_only_relaxes():
    from vlsr.process_tuning import GC_THRESHOLDS, relax_garbage_collector

    before = gc.get_threshold()
    try:
        gc.set_threshold(700, 10, 10)
        relax_garbage_collector()
        assert gc.get_threshold() == GC_THRESHOLDS
        for chosen in ((0, 10, 10), (10 * GC_THRESHOLDS[0], 5, 5)):
            gc.set_threshold(*chosen)
            relax_garbage_collector()
            assert gc.get_threshold()[:2] == chosen[:2]
    finally:
        gc.set_threshold(*before)


# ---- reuse that changes no number ------------------------------------------------------------------------------------
@pytest.mark.parametrize("phase", ["decode", "train_bwd"])
def test_a_remembered_step_is_fast_and_identical(small_model, phase):
    from vlsr import rack, step_memo

    def sweep():
        start = time.perf_counter()
        rows = rack.sweep(small_model, B200, topology="nvl72", strategy="tp", batch=4, context=1024, phase=phase,
                          gpus=(1, 8, 32))
        return time.perf_counter() - start, rows

    cold_s, cold = sweep()
    warm_s, warm = min((sweep() for _ in range(3)), key=lambda run: run[0])
    assert all("skipped" not in row for row in cold)
    assert dumped(warm) == dumped(cold)
    assert warm_s < cold_s / 5
    step_memo.clear()
    assert dumped(sweep()[1]) == dumped(cold)


def test_a_remembered_step_belongs_to_its_caller_and_its_inputs(small_model, tmp_path, monkeypatch):
    from vlsr import backends, step_memo

    monkeypatch.setattr(backends, "DEFAULT_THERMAL_MODEL", "hotspot")        # whatever a test before this one left
    runs = []

    def ask(model=small_model, chip=B200, **point):
        return step_memo.remembered("report", str(model), chip, point,
                                    lambda: runs.append(point) or {"rows": [len(runs)]})

    ask(batch=1)["rows"].append("edited by a caller")
    ask(batch=1)["rows"].append("edited by another")
    assert ask(batch=1) == {"rows": [1]} and len(runs) == 1
    ask(batch=2)
    ask(batch=1, chip="nvidia_a100_sxm4_80gb")
    assert len(runs) == 3

    model = tmp_path / "config.json"
    model.write_text("{}")
    ask(model)
    model.write_text('{"num_hidden_layers": 2}')
    ask(model)
    (tmp_path / "hf_quant_config.json").write_text("{}")
    ask(model)
    assert len(runs) == 6

    with monkeypatch.context() as patch:        # the workbench's fast mode
        patch.setattr(backends, "DEFAULT_THERMAL_MODEL", None)
        ask(batch=1)
    assert len(runs) == 7
    monkeypatch.setenv("VLSR_NO_CACHE", "1")
    ask(batch=1)
    ask(batch=1)
    assert len(runs) == 9


def test_steps_that_may_read_other_files_are_not_remembered(small_model, tmp_path):
    from vlsr import step_memo

    design = tmp_path / "design.yaml"
    design.write_text(f"hardware: {{extends: {B200}}}\n")
    spec = {"chip": "mine", "base": "file:base.yaml"}
    for chip in (str(design), {"hardware": {"extends": B200}}, spec, "no_such_chip"):
        assert step_memo._key("report", small_model, chip, {}) is None
    assert step_memo._key("report", "org/some-hub-model", B200, {}) is None
    assert step_memo._key("report", small_model, B200, {}) is not None


def test_remembered_steps_are_limited(small_model):
    from vlsr import step_memo

    for batch in range(step_memo.STEPS + 5):
        step_memo.remembered("report", small_model, B200, {"batch": batch}, lambda: batch)
    assert len(step_memo._steps) == step_memo.STEPS

    def refuse():
        raise ValueError("no")

    with pytest.raises(ValueError):
        step_memo.remembered("report", small_model, B200, {"batch": -1}, refuse)
    assert len(step_memo._steps) == step_memo.STEPS


@pytest.mark.parametrize("chip,skips", [(B200, True), ("fabric_hbm", False)])
def test_only_hardware_without_crossings_skips_the_sizing_probe(small_model, chip, skips, monkeypatch):
    """The probe is skipped where it can find nothing; running it anyway gives the same document."""
    from vlsr import design

    passes, mapped, load = [], design._evaluate_mapped, design._load_design_hardware
    monkeypatch.setattr(design, "_evaluate_mapped", lambda *a: passes.append(1) or mapped(*a))
    config = {"hardware": {"extends": chip}, "options": {"estimate_range": False},
              "workload": {"model": small_model, "phase": "decode", "batch": 1, "context": 256}}
    result = design.evaluate_config(config, config_dir=ROOT)
    assert (len(passes) == 1) is skips
    if skips:
        seen = []

        def claims_crossings_once(raw, **options):
            hw = load(raw, **options)
            if not seen:                # only the check of _evaluate_design sees the mark
                seen.append(hw)
                from dataclasses import replace
                return replace(hw, meta={**hw.meta, "_clock_bridges": {"mark": None}})
            return hw

        monkeypatch.setattr(design, "_load_design_hardware", claims_crossings_once)
        passes.clear()
        assert dumped(design.evaluate_config(config, config_dir=ROOT)) == dumped(result)
        assert len(passes) == 2


def test_resized_links_are_reused_exactly():
    from dataclasses import replace

    from silicon.links import characterize_link, resize_link_miller
    from vlsr import link_resizing as sizes
    from vlsr.marginal_trace import Number

    wire = characterize_link("wire", "45nm", "wire_2d", length_mm=1.25)
    sizes._sizes.clear()
    first = sizes.resized_link(wire, 0.75)
    assert first[1] is not None and repr(first) == repr(resize_link_miller(wire, 0.75))
    assert sizes.resized_link(replace(wire), 0.75) is first
    for other, miller in ((wire, 0.5), (replace(wire, copper_r_scale=1.5), 0.75), (replace(wire, name="b"), 0.75)):
        answer = sizes.resized_link(other, miller)
        assert repr(answer) == repr(resize_link_miller(other, miller)) != repr(first)
    assert len(sizes._sizes) == 4
    assert sizes.resized_link(wire, wire.miller) == (wire, None) and len(sizes._sizes) == 4
    traced = replace(wire, copper_r_scale=Number(1.0, 0.5))         # prints like 1.0, but carries a sensitivity
    for link, miller in ((wire, Number(0.75, 0.5)), (traced, 0.75)):
        assert sizes.resized_link(link, miller) is not first and len(sizes._sizes) == 4
    for step in range(sizes.SIZES + 5):
        sizes._sizes[step] = None, None
    sizes.resized_link(wire, 0.6)
    assert len(sizes._sizes) == sizes.SIZES


def test_parsed_yaml_is_a_private_copy_and_errors_repeat():
    from vlsr.config_yaml import parse_yaml
    from vlsr.design import _DesignLoader

    text = "a: &x [1, 2.5]\nb: *x\n"
    first = parse_yaml(text)
    assert first == yaml.safe_load(text) and first["a"] is first["b"]
    first["a"].append(3)
    assert parse_yaml(text) == {"a": [1, 2.5], "b": [1, 2.5]}
    for _ in range(2):
        with pytest.raises(yaml.YAMLError, match="duplicate key 'a'"):
            parse_yaml("a: 1\na: 2\n", _DesignLoader)
    assert parse_yaml("a: 1\na: 2\n") == {"a": 2}
