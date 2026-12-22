"""Thermal slot: model selection from ThermalSpec.model, the HotSpot backend behind it
(vlsr/backends/hotspot.py through backends.builtin.HotSpotThermal), the placement of
unit power on a HotSpot stack (meta.thermal_attribution.power_keys), and the first-order
w_per_mm2 alternative. Tests that run HotSpot skip where the pinned HotSpot is not installed."""

from __future__ import annotations

import dataclasses
import io
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_evaluate_helpers import HOTSPOT, NO_HOTSPOT, TOY, gemm, tiny_decoder, toy_hw, wl_of  # noqa: E402

from vlsr.backends import chosen_backend, register_backend, resolve_backends  # noqa: E402
from vlsr.backends import hotspot as hs  # noqa: E402
from vlsr.backends.builtin import (HotSpotThermal, check_power_keys, place_power,  # noqa: E402
                                         resolve_stack_path)
from vlsr.evaluate import EvaluationError, evaluate, set_path  # noqa: E402
from vlsr.presets import load_preset  # noqa: E402

THERMAL_CASES = ("planar", "interposer", "bonded")


def thermal_case(name):
    """Small explicit thermal fixtures, separate from serving hardware."""
    from vlsr.evaluate import set_path

    stacked = name == "bonded"
    base = load_preset("fabric_direct_dram" if stacked else "fabric_hbm")
    mem = []
    for level in base.memory:
        if level.name == "dram":
            # The preset leaves bonded DRAM access energy to characterization.
            level = dataclasses.replace(level, name="dram3d", area_mm2=110.0, energy_pj_per_bit=4.0)
        if level.name == "sram" and stacked:
            level = dataclasses.replace(level, location="stacked_3d", tiers=2, area_mm2=240.0)
        if level.name == "hbm" and name == "planar":
            level = dataclasses.replace(level, location="off_package")
        if level.name == "local":
            level = dataclasses.replace(level, name="acc")
        if level.location == "on_die":
            level = dataclasses.replace(level, area_mm2=level.area_mm2 / 4)
        mem.append(level)
    units = [dataclasses.replace(unit, area_mm2=unit.area_mm2 / 4) for unit in base.compute]
    package = dataclasses.replace(base.package, area_mm2=210.0)
    # The preset's package network declares no installed endpoint standby.
    links = {**base.links, "fabric_between": dataclasses.replace(base.links["fabric_between"], leakage_w_per_lane=0.01)}
    hw = dataclasses.replace(base, memory=mem, compute=units, package=package, links=links, meta={})
    hw = set_path(hw, "package.kind", "3d" if stacked else ("2d" if name == "planar" else "2.5d"))
    hw = set_path(hw, "package.cooler", "air_hotspot_ref_lid50")
    hw = set_path(hw, "thermal.model", "hotspot")
    hw = set_path(hw, "thermal.policy", "throttle")
    keys = {m.name for m in mem if m.location != "off_package"} | {u.name for u in hw.compute}
    hw = set_path(hw, "thermal.tj_max_c", {key: 90.0 for key in keys})
    hw = set_path(hw, "thermal.assumptions", {"max_w_per_mm2": "first-order test threshold"})
    mapping = {"logic_controller_to_bank": "mxu", "interconnect": "mxu"}
    if stacked:
        mapping["dram_attachment"] = {"mxu": .5, "dram3d": .5}
    else:
        mapping["hbm_attachment"] = {"mxu": .5, ("off_stack" if name == "planar" else "hbm"): .5}
    return dataclasses.replace(hw, meta={"thermal_attribution": {"power_keys": mapping, "link_die_fraction": .5}})


def tile_stack(hw):
    """The stack the thermal slot draws for ``hw`` (live from the spec unless it names a file)."""
    if hw.package.thermal_stack:
        return hs.load_stack(resolve_stack_path(hw.package.thermal_stack), hs.with_cooler(hw.package.cooler))
    return hs.stack_from_hardware(hw, hw.package.cooler)


def with_meta(hw, **thermal_attribution):
    ta = dict(hw.meta["thermal_attribution"], **thermal_attribution)
    return dataclasses.replace(hw, meta=dict(hw.meta, thermal_attribution=ta))


class TestModelSelection(unittest.TestCase):
    def test_package_split_and_network_idle_have_distinct_coverage(self):
        from vlsr.hardware_coverage import coverage

        hw = toy_hw(package={"area_mm2": 100, "static_power_w": 12})
        missing = coverage(hw, (), include_idle=True, network_idle_missing=("phy",))
        network_idle = "links.phy.leakage_w_per_lane"
        package_split = "package.static_on_die_fraction"
        self.assertIn(network_idle, missing["step_energy"])
        self.assertIn(network_idle, missing["board_power"])
        self.assertIn(package_split, missing["die_power"])
        self.assertIn(package_split, missing["power_density"])
        self.assertNotIn(package_split, missing["step_energy"])

    def test_dry_probe_validates_generated_physical_boundaries(self):
        from vlsr.thermal_stack import DEFAULTS

        cases = ("fabric_direct_dram", "fabric_edge", "fabric_hbm", "fabric_hbm_hybrid_cache",
                 "fabric_hbm_in_package", "fabric_speculative", "fabric_sram_mesh", "fabric_wafer_sram")
        backend = HotSpotThermal()
        with patch.object(hs, "LinearResponse", side_effect=AssertionError("dry probe invoked HotSpot")):
            for name in cases:
                with self.subTest(name=name):
                    hw = set_path(load_preset(name), "thermal.ambient_c", 33.0)
                    stack, limits = backend.validate_stack(hw)
                    if name == "fabric_wafer_sram":
                        self.assertTrue(stack)
                        self.assertEqual(set(stack), set(limits))
                    else:
                        self.assertTrue(stack.power_keys())
                        self.assertEqual(stack.cooling.ambient_c, 33.0)
                        self.assertEqual(limits["*"], DEFAULTS["tj_limit_c"][0])
                    with self.assertRaisesRegex(hs.StackError, "unknown"):
                        backend.validate_stack(set_path(hw, "thermal.tj_max_c", {"absent_junction": 90.0}))

    @pytest.mark.skipif(not hs.available(), reason="HotSpot not installed")
    def test_generated_idle_split_changes_heat_without_losing_supply_load(self):
        from vlsr.cli import _print_unchecked_constraints
        from vlsr.thermal import PackageThermal

        hw = load_preset("fabric_hbm_in_package")
        residual = "static:package_static_residual"
        unsourced = {"source": "link test fixture", "package_static_residual": {"destinations": "off_stack"}}
        model = PackageThermal(dataclasses.replace(hw, meta={**hw.meta, "thermal_attribution": unsourced}))
        with self.assertRaisesRegex(EvaluationError, r"package_static_residual\.source"):
            model.place({residual: 12.0})
        for fraction in (0.25, 0.5):
            with self.subTest(fraction=fraction):
                attribution = {"source": "link test fixture", "package_static_residual": {
                    "source": "idle test fixture", "destinations": {"memory:hbm": fraction, "off_stack": 1 - fraction}}}
                model = PackageThermal(dataclasses.replace(hw, meta={**hw.meta, "thermal_attribution": attribution}))
                on_stack, off_stack = model.place({residual: 12.0})
                ranks = model.geometry[2]
                self.assertAlmostEqual(math.fsum(on_stack.values()), 12 * fraction * ranks)
                self.assertAlmostEqual(off_stack[residual], 12 * (1 - fraction) * ranks)
                self.assertAlmostEqual(math.fsum((*on_stack.values(), *off_stack.values())), 12 * ranks)

        hw = toy_hw(package={"kind": "2d", "area_mm2": 100, "power_limit_w": 10,
                             "static_power_w": 12, "static_on_die_fraction": 0.25},
                    thermal={"model": "hotspot", "policy": "throttle"})
        report = evaluate(hw, wl_of([gemm("m", 4, 4, 4)]))
        payload = report.to_dict()
        missing = "meta.thermal_attribution.package_static_residual"
        self.assertIn(missing, payload["thermal_constraint"]["missing"])
        console = io.StringIO()
        _print_unchecked_constraints(payload, file=console)
        self.assertIn(f"Missing: {missing}", console.getvalue())
        self.assertFalse(report.feasible)
        self.assertTrue(any("12 W against a 10 W board limit" in reason for reason in report.infeasibility_reasons))

    @pytest.mark.skipif(not hs.available(), reason="HotSpot not installed")
    def test_stacked_memory_requires_idle_split_with_full_board_load(self):
        from vlsr.cli import _print_unchecked_constraints

        hw = toy_hw(memory=[dict(TOY["memory"][0], location="stacked_3d", tiers=2)], links={},
                    package={"kind": "3d", "area_mm2": 100, "power_limit_w": 10, "static_power_w": 12},
                    thermal={"model": "hotspot", "policy": "throttle"})
        report = evaluate(hw, wl_of([gemm("m", 4, 4, 4)]))
        payload = report.to_dict()
        missing = "package.static_on_die_fraction"
        self.assertIn(missing, report.metric_coverage["die_power"])
        self.assertIn(missing, payload["thermal_constraint"]["missing"])
        console = io.StringIO()
        _print_unchecked_constraints(payload, file=console)
        self.assertIn(f"Missing: {missing}", console.getvalue())
        self.assertFalse(report.feasible)
        self.assertTrue(any("12 W against a 10 W board limit" in reason for reason in report.infeasibility_reasons))

    def test_thermal_model_chooses_the_backend(self):
        for name in THERMAL_CASES:
            self.assertEqual(chosen_backend(thermal_case(name), "thermal"), "hotspot", name)
        h100 = load_preset("nvidia_h100_sxm")              # model not stated, max_w_per_mm2 stated
        self.assertIsNone(h100.thermal.model)
        self.assertEqual(chosen_backend(h100, "thermal"), "w_per_mm2")
        tile = thermal_case("planar")                 # an explicit choice wins over the spec
        self.assertEqual(chosen_backend(tile, "thermal", {"thermal": "w_per_mm2"}), "w_per_mm2")

    def test_unpublished_die_area_keeps_nominal_timing(self):
        from vlsr.design import evaluate_config

        result = evaluate_config(ROOT / "examples/design/tenstorrent_wormhole_n150_decode.yaml")
        self.assertGreater(result["results"]["step_time_s"], 0)
        self.assertEqual(result["constraints"]["thermal"]["status"], "unchecked")
        self.assertIn("package.area_mm2", result["constraints"]["thermal"]["reason"])

    def test_a_rated_board_outline_does_not_imply_a_physical_heat_map(self):
        from vlsr.run import load_hw

        rated = load_hw(ROOT / "validation/gpu/design/a100_pcie_80gb.yaml")
        self.assertEqual(rated.package.kind, "2.5d")
        self.assertEqual(chosen_backend(rated, "thermal"), "w_per_mm2")

    def test_tiles_keep_the_first_order_rule_as_a_labelled_alternative(self):
        for name in THERMAL_CASES:
            hw = thermal_case(name)
            self.assertEqual(hw.thermal.model, "hotspot")
            self.assertIsNotNone(hw.thermal.max_w_per_mm2)
            self.assertIn("first-order", hw.thermal.assumptions["max_w_per_mm2"])
            r = evaluate(hw, tiny_decoder(layers=1), mapper="analytic", backends={"thermal": "w_per_mm2"})
            self.assertTrue(r.thermal_checked)
            self.assertEqual(r.options["backends"]["thermal"], "w_per_mm2")
            self.assertIn("first-order rule", r.model_status["thermal"]["model"])
            self.assertEqual(r.thermal_detail["max_w_per_mm2"], hw.thermal.max_w_per_mm2)

    def test_a_stated_model_without_its_inputs_is_an_error(self):
        hw = set_path(toy_hw(), "thermal.model", "hotspot")
        with self.assertRaises(EvaluationError) as cm:
            HotSpotThermal().unchecked_reason(hw)
        self.assertIn("package.cooler", str(cm.exception))
        hw2 = set_path(set_path(toy_hw(), "thermal.model", "w_per_mm2"), "thermal.max_w_per_mm2", None)
        with self.assertRaises(EvaluationError):
            evaluate(hw2, tiny_decoder(layers=1))
        # model not stated and no cap: thermal unchecked, as before
        r = evaluate(set_path(toy_hw(), "thermal.max_w_per_mm2", None), tiny_decoder(layers=1))
        self.assertFalse(r.thermal_checked)

    def test_a_missing_tool_is_an_error_unless_the_thermal_term_is_excluded(self):
        register_backend("thermal", "hotspot_absent_test", HotSpotThermal, available=lambda: False,
                         hint="install it")
        hw = thermal_case("bonded")
        with self.assertRaises(EvaluationError) as cm:
            evaluate(hw, tiny_decoder(layers=1), mapper="analytic", backends={"thermal": "hotspot_absent_test"})
        self.assertIn("install it", str(cm.exception))
        r = evaluate(hw, tiny_decoder(layers=1), mapper="analytic", backends={"thermal": "hotspot_absent_test"},
                     exclude_terms=("thermal",))
        self.assertFalse(r.thermal_checked)
        self.assertFalse(r.terms["thermal"])
        self.assertEqual(resolve_backends(hw, {"thermal": "hotspot_absent_test"},
                                          excluded=("thermal",))["thermal"].name, "hotspot_absent_test")


class TestPowerPlacement(unittest.TestCase):
    """meta.thermal_attribution.power_keys; HotSpot stacks load without the HotSpot binary."""

    def test_every_unit_of_the_3d_tile_lands_on_its_die(self):
        hw = thermal_case("bonded")
        stack = tile_stack(hw)                               # drawn live: units and levels are its power keys
        self.assertEqual(sorted(stack.power_keys()), ["acc", "dram3d", "mxu", "sram", "vpu"])
        check_power_keys(hw, stack)
        p = {"mxu": 2.0, "vpu": 1.0, "acc": 0.5, "sram": 1.0, "dram3d": 4.0, "dram_attachment": 1.0,
             "logic_controller_to_bank": 0.1}
        on, off = place_power(hw, stack, p)
        rules = hw.meta["thermal_attribution"]["power_keys"]       # the preset's stated (derived) link splits

        def share(link, key):
            r = rules[link]
            return float(r == key) if isinstance(r, str) else float(r.get(key, 0.0))

        links = ("dram_attachment", "logic_controller_to_bank")
        for key, own in (("mxu", 2.0), ("dram3d", 4.0)):
            self.assertAlmostEqual(on[key], own + sum(p[ln] * share(ln, key) for ln in links), places=12)
        self.assertEqual(off, {})
        self.assertAlmostEqual(sum(on.values()), sum(p.values()), places=12)

    def test_names_that_are_stack_keys_need_no_rule(self):
        hw = thermal_case("planar")
        stack = tile_stack(hw)
        self.assertNotIn("sram", hw.meta["thermal_attribution"]["power_keys"])
        on, _ = place_power(hw, stack, {"sram": 1.5, "mxu": 1.0})
        self.assertEqual({k: v for k, v in on.items() if v}, {"mxu": 1.0, "sram": 1.5})

    def test_unplaced_power_bad_fractions_and_idle_dies_raise(self):
        hw = thermal_case("bonded")
        stack = tile_stack(hw)
        keys = dict(hw.meta["thermal_attribution"]["power_keys"])
        no_xing = {k: v for k, v in keys.items() if k != "logic_controller_to_bank"}
        with self.assertRaises(EvaluationError) as cm:          # a link without a placement rule
            place_power(with_meta(hw, power_keys=no_xing), stack, {"logic_controller_to_bank": 1.0})
        self.assertIn("logic_controller_to_bank", str(cm.exception))
        with self.assertRaises(EvaluationError):                 # fractions must sum to 1
            place_power(with_meta(hw, power_keys=dict(keys, dram_attachment={"mxu": 0.5, "dram3d": 0.6})), stack,
                        {"dram_attachment": 1.0})
        with self.assertRaises(EvaluationError):                 # a rule for a unit the chip does not have
            check_power_keys(with_meta(hw, power_keys=dict(keys, tpu_core="mxu")), stack)


class TestTieredLevel(unittest.TestCase):
    """MemoryLevel.tiers: the 3D tile's 16 MiB SRAM is one level built as two bonded tiers, each under
    the compute die; stack_from_hardware draws one die per tier and splits the level's power over
    them by region volume (1/2 each: uniform placement, leakage alike), stated in the stack's source."""

    def test_the_3d_tile_draws_two_sram_tiers_under_the_compute_die(self):
        hw = thermal_case("bonded")
        sram = next(m for m in hw.memory if m.name == "sram")
        self.assertEqual(sram.tiers, 2)
        d = hs.stack_dict_from_hardware(hw, hw.package.cooler)
        self.assertEqual(d["meta"]["die_order_bottom_to_top"], ["dram3d", "__compute__", "sram_t0", "sram_t1"])
        self.assertIn("sram in 2 tiers of", d["source"])
        self.assertIn("1/2 each", d["source"])
        split = hs.stack_from_dict(d).power_split()["sram"]
        self.assertEqual(sorted(r for _, r, _ in split), ["sram_t0", "sram_t1"])
        for _, _, frac in split:
            self.assertAlmostEqual(frac, 0.5, places=9)
        devices = [ly for ly in d["stack"] if "layer" in ly and any(r.get("power") == "sram"
                                                                     for r in ly["layer"].get("regions", ()))]
        self.assertEqual(len(devices), 2)
        for ly in devices:
            reg = next(r for r in ly["layer"]["regions"] if r.get("power") == "sram")
            self.assertAlmostEqual(reg["rect_mm"][2] * reg["rect_mm"][3], sram.area_mm2 / 2, places=3)

    def test_tiers_are_validated(self):
        hw = thermal_case("bonded")
        for bad in (0, 1.5, True):
            with self.assertRaises(ValueError):
                set_path(hw, "memory.sram.tiers", bad).validate()
        with self.assertRaises(ValueError):                                  # stacked_3d levels only
            set_path(thermal_case("planar"), "memory.sram.tiers", 2).validate()
        one = set_path(set_path(hw, "memory.sram.tiers", 1), "memory.sram.area_mm2", 98.0)
        d = hs.stack_dict_from_hardware(one, one.package.cooler)
        self.assertEqual(d["meta"]["die_order_bottom_to_top"], ["dram3d", "__compute__", "sram"])


def solver_grids(solver):
    grids = set()
    for call in solver.call_args_list:
        config = dict(line.split() for line in call.args[0]["stack.config"].splitlines()
                      if line.startswith(("-grid_rows ", "-grid_cols ")))
        grids.add((int(config["-grid_rows"]), int(config["-grid_cols"])))
    return grids


@unittest.skipUnless(HOTSPOT, NO_HOTSPOT or "")
class TestHotSpot(unittest.TestCase):
    def production_grid(self, hw):
        stack = tile_stack(hw)
        width, height = stack.width_m, stack.height_m
        long_side = 32 * 2 ** round(math.log2(max(width, height) / min(width, height)))
        return (32, long_side) if width >= height else (long_side, 32)

    def test_tile_presets_report_junction_temperatures(self):
        for name in THERMAL_CASES:
            hw = thermal_case(name)
            with patch.object(HotSpotThermal, "_responses", {}), patch.object(hs, "run_hotspot",
                                                                             wraps=hs.run_hotspot) as solver:
                r = evaluate(hw, tiny_decoder(layers=1), mapper="analytic")
            self.assertEqual(solver_grids(solver), {self.production_grid(hw)})
            td = r.thermal_detail
            self.assertTrue(r.thermal_checked, name)
            self.assertEqual(r.options["backends"]["thermal"], "hotspot")
            self.assertLessEqual(set(hw.thermal.tj_max_c), set(td["tj_c"]), name)
            for k, t in td["tj_c"].items():
                self.assertGreater(t, td["ambient_c"], (name, k))
                self.assertLess(t, td["tj_max_c"][k], (name, k))
            self.assertEqual(td["cooler"], hw.package.cooler)
            self.assertIn("stack_from_hardware", td["stack_file"])          # drawn live from the preset
            self.assertTrue(r.model_status["thermal"]["model"].startswith("hotspot"))
            self.assertIn("Tj ", r.format())

    def test_throttle_meets_the_junction_limit_as_hotspot_computes_it(self):
        hw = thermal_case("bonded")
        workload = tiny_decoder(layers=1)
        nominal = evaluate(hw, workload, mapper="analytic")
        t_dram = nominal.thermal_detail["tj_c"]["dram3d"]
        amb = nominal.thermal_detail["ambient_c"]
        screens = []
        limit = HotSpotThermal.limit

        def record_screen(backend, hardware, power):
            scale = limit(backend, hardware, power)
            screens.append(backend.details(hardware, power)["tj_c"]["dram3d"])
            return scale

        def evaluate_at_cap(cap):
            limits = {**hw.thermal.tj_max_c, "dram3d": cap}
            return evaluate(set_path(hw, "thermal.tj_max_c", limits), workload, mapper="analytic")

        # A cap at ambient exercises the full-clock screen followed by the zero-clock static screen.
        with patch.object(HotSpotThermal, "limit", record_screen):
            rejected = evaluate_at_cap(amb)
        self.assertTrue(any("static power alone exceeds the thermal budget" in reason
                            for reason in rejected.infeasibility_reasons))
        screened_nominal, t_static = screens[:2]
        self.assertAlmostEqual(screened_nominal, t_dram, places=6)
        self.assertLess(amb, t_static)
        self.assertLess(t_static, t_dram)

        lim = (t_static + t_dram) / 2
        r = evaluate_at_cap(lim)
        td = r.thermal_detail
        self.assertLess(r.throttle_factor, 1.0)
        self.assertEqual(td["limiting"], "dram3d")
        self.assertAlmostEqual(td["tj_c"]["dram3d"], lim, places=6)
        # the same power map through HotSpot itself (no superposition): same junction temperature
        stack = tile_stack(hw)
        with patch.object(hs, "run_hotspot", wraps=hs.run_hotspot) as solver:
            direct = hs.steady_state(stack, td["power_on_stack_w"])
        self.assertEqual(solver_grids(solver), {self.production_grid(hw)})
        dram_junction = max(direct["tmax_c_by_region"][f"{l.name}/{r_.name}"] for l in stack.layers if l.junction
                            for r_ in l.regions if "dram3d" in r_.keys)
        self.assertAlmostEqual(dram_junction, lim, delta=0.02)     # HotSpot prints 0.01 K

    def test_hotspot_runs_once_per_stack_power_key(self):
        hw = thermal_case("planar")
        HotSpotThermal._responses.clear()
        calls = []
        real = hs.run_hotspot

        def counting(*a, **k):
            calls.append(1)
            return real(*a, **k)

        hs.run_hotspot = counting
        try:
            for batch in (1, 4):
                evaluate(hw, tiny_decoder(layers=1, batch=batch), mapper="analytic")
        finally:
            hs.run_hotspot = real
        self.assertEqual(len(calls), len(tile_stack(hw).power_keys()))


@pytest.mark.skipif(not hs.available(), reason="HotSpot not installed")
def test_evaluator_solves_the_declared_hbm_stack_grid():
    stack_name = "example_25d_hbm"
    hw = set_path(thermal_case("interposer"), "package.thermal_stack", stack_name)
    hw = set_path(hw, "thermal.tj_max_c", {"logic": 90.0, "hbm_base": 90.0})
    # Read, write and activation energy must all be stated to heat the HBM array.
    from conftest import characterize_for_test

    hw = characterize_for_test(hw, timing=False)
    hbm = next(level for level in hw.memory if level.name == "hbm")
    assert hbm.activation_energy_pj_per_page > 0
    assert hbm.energy_pj_per_bit > 0 and hbm.write_energy_pj_per_bit > 0
    hw = with_meta(hw, power_keys={
        "mxu": "logic", "vpu": "logic", "acc": "logic", "sram": "logic",
        "hbm": {"hbm_base": .5, "hbm_dram": .5}, "hbm_attachment": "hbm_base",
        "logic_controller_to_bank": "logic", "interconnect": "logic",
    })
    responses = {}
    with patch.object(HotSpotThermal, "_responses", responses), patch.object(hs, "run_hotspot",
                                                                     wraps=hs.run_hotspot) as solver:
        r = evaluate(hw, tiny_decoder(layers=1), mapper="analytic")
    assert solver_grids(solver) == {(64, 64)}
    assert r.thermal_checked
    td = r.thermal_detail
    assert td["stack_file"] == str(resolve_stack_path(stack_name))
    assert set(td["power_on_stack_w"]) == {"logic", "hbm_base", "hbm_dram"}
    assert r.energy_by_component["memory:hbm"] > 0
    assert all(watts > 0 for watts in td["power_on_stack_w"].values())

    # The two explicit limits cover the devices. The default covers the gaps and
    # mold on the same junction layer. The heated HBM bulk is outside that layer.
    response, = responses.values()
    stack = response.stack
    junction_index, = (i for i, layer in enumerate(stack.layers) if layer.junction)
    junction = stack.layers[junction_index]
    maxima = {key: [] for key in ("logic", "hbm_base", "dies_device")}
    regions = [region for region in junction.regions if region.power]
    grid = response.grid_c(td["power_on_stack_w"])[junction_index]
    for i, row in enumerate(grid):
        y = stack.height_m * (1 - (i + 0.5) / stack.grid_rows)
        for j, temperature in enumerate(row):
            x = stack.width_m * (j + 0.5) / stack.grid_cols
            key = next((region.power for region in regions
                        if region.x_m <= x < region.x_m + region.w_m
                        and region.y_m <= y < region.y_m + region.h_m), "dies_device")
            maxima[key].append(temperature)
    assert td["tj_c"] == {key: max(cells) for key, cells in maxima.items()}
    assert td["tj_max_c"] == {"logic": 90.0, "hbm_base": 90.0, "dies_device": 85.0}
    assert all(junction > td["ambient_c"] for junction in td["tj_c"].values())


if __name__ == "__main__":
    unittest.main()
