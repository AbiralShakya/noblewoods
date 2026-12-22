"""vlsr.derivations.memory_depth: hand cases, identities with the code it draws on, and doc/JSON agreement."""
import copy
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from vlsr.derivations import memory_depth as md
from vlsr.derivations import memory_spice_receipts as receipts




@pytest.fixture(scope="module")
def data():
    return json.loads(md.JSON_PATH.read_text())


@pytest.fixture(scope="module")
def tech():
    from silicon.tech import load_tech

    return load_tech(md.SILICON_TECH)


def test_cell_pitch_and_layers_from_the_gds(data):
    cell = data["provenance"]["cell"]
    assert (cell["width_um"], cell["height_um"]) == (0.705, 1.345)
    assert cell["pin_layers"] == {"bl": "m2", "br": "m2", "wl": "m1"}


def test_segments_hand_case(tech):
    geo = md.load_geometries()["freepdk45_w32_d256_b1_1rw"]
    s = md.segments(tech, geo)
    m1, m2, m3 = tech.layer("M1"), tech.layer("M2"), tech.layer("M3")
    assert s["bl_c_ff"] == pytest.approx(1.345 * (m2.c_gnd_ff_per_um + 2 * m2.c_coup_each_ff_per_um))
    assert s["bl_r_ohm"] == pytest.approx(1.345 * 0.25 / 0.07, rel=1e-4)        # RPERSQ / WIDTH
    assert s["wl_c_ff"] == pytest.approx(0.705 * (m1.c_gnd_ff_per_um + 2 * m1.c_coup_each_ff_per_um))
    assert s["ctrl_c_ff"] == pytest.approx(131 * 0.705 * m3.c_total_ff_per_um)
    # Check both wired receipts, including the bitline-only 256-word arm.
    wired = [run for run in receipts.spice_runs(md.GEOM_DIR) if run["variant"] != "base"]
    assert {run["variant"] for run in wired} == {"wire", "wire_bl"}
    for run in wired:
        expected = md.segments(tech, md.load_geometries()[run["macro"]])
        assert run["segments"]["bl_c_ff"] == pytest.approx(expected["bl_c_ff"])
        if run["variant"] == "wire":
            assert run["segments"]["wl_r_ohm"] == pytest.approx(expected["wl_r_ohm"])


def test_intra_macro_hand_case(data):
    r = data["intra_macro"]["freepdk45_w32_d256_b1_1rw"]
    assert (r["rows"], r["cols"], r["cells_per_bitline"], r["cells_per_wordline"]) == (64, 128, 67, 131)
    s = r["segments"]
    c_bl, c_wl = 67 * s["bl_c_ff"], 131 * s["wl_c_ff"]
    e = 1.0 ** 2 * ((128 + 1) * c_bl + c_wl + 3 * s["ctrl_c_ff"]) * 1e-3
    assert r["e_added_pj"] == pytest.approx(e)
    assert e - r["e_added_without_column_select_pj"] == pytest.approx(s["ctrl_c_ff"] * 1e-3)
    assert r["e_added_pj"] == pytest.approx(1.0047, rel=1e-3)                   # 129 x 7.512 fF x 1 V^2 + ...
    assert r["array_efficiency"] == pytest.approx(64 * 128 * 0.705 * 1.345 / r["macro_area_um2"])


@pytest.mark.parametrize("L", [1, 2, 3, 6])
def test_htree_levels_match_the_closed_form(L):
    S = 7.0
    g = md.htree_levels(S, S, 4 ** L)
    assert g["root_to_leaf_mm"] == pytest.approx(S * (1 - 2.0 ** -L))
    assert g["total_mm"] == pytest.approx(1.5 * S * (2 ** L - 1))                # CLOCK_TREE.md's l_total


def test_htree_one_region_is_the_tile_preset(data):
    from vlsr.presets import tile_derivations as td

    r1 = data["htree"]["regions"][0]
    assert r1["regions"] == 1
    tree = td.sram(True)["htree"]
    assert r1["distribution_pj_per_bit"] == pytest.approx(tree["distribution_pj_per_bit"])
    assert r1["model_length_mm"] == pytest.approx(tree["length_mm"])
    assert r1["root_cut_tracks"] == 512 * (64 + 21)
    assert r1["root_cut_any_selection_tracks"] == 1024 * (64 + 21)
    assert r1["root_cut_tracks"] < r1["root_cut_capacity_tracks"] < 1024 * 64
    narrow = data["htree"]["regions"][-1]
    assert narrow["root_cut_tracks"] == 64 + narrow["addr_bits_steered"]
    assert all(level["balanced_tracks"] >= 64 for level in narrow["levels_and_widths"])
    assert data["htree"]["pool"]["service_verified"] is False


def test_routing_study_rejects_incompatible_geometry():
    with pytest.raises(ValueError, match="n_leaves"):
        md.htree_levels(1, 1, 3)
    with pytest.raises(ValueError, match="regions"):
        md.htree_study((3,))


def test_fixed_wire_decks_preserve_repeaters_and_couple_explicitly(data, tmp_path):
    out = tmp_path / "decks"
    md.htree_spice_check(out, prepare_only=True)
    assert len(list(out.glob("*.cir"))) == 4
    for region in data["htree"]["regions"]:
        if region["regions"] not in (1, 16):
            continue
        for miller, mode in ((1, "quiet"), (2, "opposite")):
            design, bench = md.htree_wire_bench(region, data["htree"]["pool"], miller)
            name = out / f"regions-{region['regions']}-miller-{miller}"
            receipt = json.loads(name.with_suffix(".json").read_text())
            deck = name.with_suffix(".cir").read_bytes()
            assert receipt["deck_sha256"] == hashlib.sha256(deck).hexdigest()
            assert receipt["corner"] == "TT" and not receipt["boundary_flops"]
            assert receipt["plan"]["sizes"] == [*design.taper, design.repeater_size]
            assert receipt["plan"]["n_rep"] == design.n_repeaters
            assert receipt["plan"]["neighbor_mode"] == mode
            assert (b"Vadata" in deck) == (miller == 2)
            assert receipt["length_mm"] == region["root_to_leaf_exact_mm"]


def test_regions_scale_as_root_r(data):
    rs = {r["regions"]: r for r in data["htree"]["regions"]}
    assert rs[4]["side_mm"] == pytest.approx(rs[1]["side_mm"] / 2)
    assert rs[16]["model_length_mm"] == pytest.approx(rs[1]["model_length_mm"] / 4)


def test_tag_geometry_is_cache_tier_arithmetic(data):
    g = data["tags"]["example"]["geometry"]
    # 2 KiB / (64 B x 32 ways) = 1 set; 20-bit address - 0 index - 6 offset = 14; 32 x (14 + 2 + 5) = 672
    assert (g["sets"], g["tag_bits"], g["state_bits_per_set"], g["state_words"]) == (1, 14, 672, 11)
    x = data["tags"]["example"]
    tm = x["tag_macro"]
    assert x["state_read_write_pj"] == pytest.approx(11 * (tm["read_energy_pj"] + tm["write_energy_pj"]))
    assert x["lookup_pj_as_charged"] == pytest.approx(x["state_read_write_pj"] + x["control_budget_pj"])


def test_tag_logic_scales_and_hand_case(tech):
    a = md.tag_logic(tech, 14, 32, 1.1, 0.5)
    b = md.tag_logic(tech, 14, 16, 1.1, 0.5)
    assert a["switched_c_ff"]["tag_compare"] == pytest.approx(2 * b["switched_c_ff"]["tag_compare"])
    c0, gam = tech.units.c_in_ff, tech.units.gamma
    # 14 XNORs, 13 internal merges and final valid-gated merge.
    per_way = 14 * (2 * 4 + 4 * gam + 4 / 3) + 13 * ((2 * gam + 1) + (gam + 4 / 3))
    per_way += 4 / 3 + (2 * gam + 1) + gam
    assert a["switched_c_ff"]["tag_compare"] == pytest.approx(32 * per_way * c0)
    assert a["energy_pj"]["tag_compare"] == pytest.approx(0.25 * 32 * per_way * c0 * 1.21e-3)


def test_spice_pairs_read_correctly(data):
    for r in data["spice_check"]:
        for win in ("primary_window", "shifted_quarter"):
            assert r[win]["base"]["all_reads_correct"] and r[win]["wire"]["all_reads_correct"]


def _wired_pair():
    runs = receipts.spice_runs(md.GEOM_DIR)
    wire = copy.deepcopy(next(r for r in runs if r["variant"] == "wire_bl"))
    base = copy.deepcopy(next(r for r in runs if r["variant"] == "base" and
                             all(r[k] == wire[k] for k in ("macro", "period_ns", "edge_ps"))))
    return base, wire


@pytest.mark.parametrize("field,value", [("dout_load_ff", 1), ("temp_c", 26)])
def test_spice_pairing_requires_same_load_and_corner(data, field, value):
    base, wire = _wired_pair()
    wire[field] = value
    pairs, statuses = receipts.pair_runs(data["intra_macro"], [base, wire])
    assert pairs == []
    assert {s["status"] for s in statuses} == {"unpaired"}


@pytest.mark.parametrize("case", ["missing_delay", "missing_bitline", "segment", "unknown_legacy", "geometry"])
def test_invalid_wire_receipts_remain_visible(data, case):
    base, wire = _wired_pair()
    read_zero = next(c for c in wire["cycles"] if c.get("expected") == 0)
    if case == "missing_delay":
        read_zero["clk_to_dout_ns"] = None
    elif case == "missing_bitline":
        read_zero["bl_min"] = None
    elif case == "segment":
        wire["segments"]["bl_c_ff"] *= 2
    elif case == "unknown_legacy":
        wire["legacy_archive"] = False
    elif case == "geometry":
        wire["counts"]["cells_per_bitline"] += 1
    pairs, statuses = receipts.pair_runs(data["intra_macro"], [base, wire])
    assert pairs == []
    assert [s["status"] for s in statuses] == ["unpaired", "rejected"]
    assert "detail" in statuses[1]


def test_archived_receipts_remain_explicit(data):
    assert [r["status"] for r in data["spice_receipts"]].count("paired") == 4
    assert [r["status"] for r in data["spice_receipts"]].count("unpaired") == 2
    assert all(r["basis"] == "legacy archive" for r in data["spice_receipts"])


def test_doc_matches_json(data):
    text = md.DOC_PATH.read_text()
    for name, block in md.render(data).items():
        assert f"<!-- BEGIN {name} (generated) -->\n{block}\n<!-- END {name} -->" in text, name


def test_sense_delay_hand_case(data):
    ic = md.cell_current()
    for r in data["intra_macro"].values():
        t = r["c_bitline_ff"] * 1e-15 * 1.0 / 2 / (md.DISCHARGE_CELLS * md.effective_read_current_ua(ic, 0.5) * 1e-6)
        assert r["t_sense_added_ps"] == pytest.approx(t * 1e12)


def test_cell_current_sweep_is_physical():
    ic = md.cell_current()
    i = [p["i_ua"] for p in ic["sweep"]]
    v = [p["v_bl"] for p in ic["sweep"]]
    assert v[0] == pytest.approx(ic["vdd"]) and v[-1] == pytest.approx(ic["vdd"] / 2)
    assert all(a > b for a, b in zip(i, i[1:]))                       # less drain bias, less current
    assert min(i) < ic["i_mean_ua"] < max(i)
    assert all(0 < p["v_q"] < 0.5 * ic["vdd"] for p in ic["sweep"])  # read-stable: Q stays below the trip


def test_regimes_are_linear_in_rows(data):
    g = data["regimes"]
    for x in g["rows"].values():
        assert x["ratio_per_row"] * x["rows_for_equal"] == pytest.approx(1.0)
        assert x["rows_for_10pct"] == pytest.approx(0.1 * x["rows_for_equal"])
    full, low = g["rows"]["full_swing_trip"], g["rows"]["low_swing_100mV"]
    assert low["rows_for_equal"] == pytest.approx(
        full["rows_for_equal"] * low["dv"] * full["effective_i_ua"] / (full["dv"] * low["effective_i_ua"]))
    assert md.RC_STEP_50 == pytest.approx(0.38, abs=0.002)
    assert data["regimes"]["low_swing_bitline_energy_fraction"] == 0.1


def test_htree_real_data_control_is_the_evaluator(data):
    for b in data["htree_real_data"]["regions"]:
        ctrl = b["rows"][0]
        assert ctrl["distribution_pj_per_bit"] == pytest.approx(b["evaluator_distribution_pj_per_bit"])
        for r in b["rows"][1:]:
            assert r["real_minus_control_pj_per_bit"] == pytest.approx(
                r["distribution_pj_per_bit"] - ctrl["distribution_pj_per_bit"])
            assert r["real_minus_control_pj_per_bit"] == pytest.approx(
                r["activity_only_delta_pj_per_bit"] + r["miller_only_delta_pj_per_bit"] +
                r["interaction_delta_pj_per_bit"])
            if r["activity"] < 0.5 and r["miller_energy"] <= 1.0:
                assert r["over_control"] < 1.0
        assert b["worst_case_timing"]["over_control"] >= 1.0          # larger repeaters, never cheaper


def test_spice_runs_record_their_bench(data):
    for run in receipts.spice_runs(md.GEOM_DIR):
        assert run["returncode"] == 0 and run["ngspice_version"].startswith("ngspice-")
        assert run["edge_ps"] > 0 and run["period_ns"] > 0 and run["stimulus"]["meas"]


# Matplotlib lays a figure out around its text, whose extents FreeType rounds to 1/64 pt (0.0156), and prints coordinates to
# 1e-6: the same data on Linux and macOS can differ in the last digits. The tolerance is one such step; a bar or a point
# that moves by more is another number.
SVG_TOLERANCE_PT = 0.02
SVG_GEOMETRY = {"d", "x", "y", "x1", "y1", "x2", "y2", "width", "height", "viewBox", "transform", "points"}
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _svg_difference(a, b):
    """The first difference between two SVG texts, or None. Elements, their order, text, styles, ids and path commands are
    compared exactly; only the coordinates in geometry attributes have a tolerance."""
    left, right = list(ET.fromstring(a).iter()), list(ET.fromstring(b).iter())
    if [e.tag for e in left] != [e.tag for e in right] or [len(e) for e in left] != [len(e) for e in right]:
        return "different elements"
    for x, y in zip(left, right):
        if (x.text or "").strip() != (y.text or "").strip() or (x.tail or "").strip() != (y.tail or "").strip():
            return f"text {x.text!r} != {y.text!r}"
        if x.keys() != y.keys():
            return f"{x.tag}: attributes {x.keys()} != {y.keys()}"
        for name in x.keys():
            p, q = x.get(name), y.get(name)
            if p == q:
                continue
            where = f"{x.tag} {name}: {p[:80]!r} != {q[:80]!r}"
            if name not in SVG_GEOMETRY or NUMBER.sub("#", p) != NUMBER.sub("#", q):
                return where
            if any(abs(float(m) - float(n)) > SVG_TOLERANCE_PT for m, n in zip(NUMBER.findall(p), NUMBER.findall(q))):
                return where
    return None


def test_svg_comparison_forgives_glyph_rounding_only():
    svg = ('<svg viewBox="0 0 100 50"><path d="M 10.5 20 L 1e1 -3.25" style="stroke-width: 0.8"/>'
           '<text x="4" transform="rotate(-90 4 5)">0.44 pJ</text></svg>')
    assert _svg_difference(svg, svg.replace("10.5 20", "10.51 19.99").replace('"4"', '"4.015625"')) is None
    for old, new in (("10.5 20", "10.6 20"), ("L 1e1", "M 1e1"), ("0.8", "0.81"), ("0.44", "0.45"), ("L 1e1 -3.25", ""),
                     ("<text", "<path/><text"), ("rotate(-90", "rotate(-89")):
        assert _svg_difference(svg, svg.replace(old, new)), (old, new)


def test_figures_match_json(data, tmp_path):
    import matplotlib
    import matplotlib.pyplot as plt
    from vlsr.derivations.memory_figures import FIG_DIR, write_figures

    matplotlib.use("Agg")
    with matplotlib.rc_context({"axes.titleweight": "bold", "figure.dpi": 160, "savefig.dpi": 160}):
        caller = plt.figure()
        try:
            for p in write_figures(data, tmp_path):
                assert _svg_difference(p.read_text(encoding="utf-8"),
                                       (FIG_DIR / p.name).read_text(encoding="utf-8")) is None, p.name
            assert matplotlib.rcParams["axes.titleweight"] == "bold"
            assert matplotlib.rcParams["figure.dpi"] == 160
            assert plt.fignum_exists(caller.number)
        finally:
            plt.close(caller)


def test_tag_scope_and_activity_sizing_endpoints(data, tech):
    direct = md.tag_logic(tech, 1, 1, 1.0, 0.5)
    assert direct["energy_pj"]["lru_update"] == direct["energy_pj"]["hit_encode"] == 0.0
    assert direct["gates"] == 3  # XNOR, valid NAND, inverter
    with pytest.raises(ValueError, match="ways"):
        md.tag_logic(tech, 14, 3, 1.0, 0.5)
    with pytest.raises(ValueError, match="line_bytes"):
        md.tag_geometry(2048, 65, 2, 20)
    x = data["tags"]["example"]
    endpoints = {(r["activity"], r["gate_size_multiple"]): r["pj_per_lookup"]
                 for r in x["counted_gate_sensitivity"]}
    assert endpoints[0.0, 1] == 0.0
    assert endpoints[1.0, 2] == pytest.approx(4 * endpoints[0.5, 1])


def test_render_only_reads_snapshot(data, monkeypatch):
    def unavailable():
        raise AssertionError("render read a live cell current receipt")

    monkeypatch.setattr(md, "cell_current", unavailable)
    assert "84.3 uA" in md.render(data)["CELL"]


def test_all_memory_exports_are_current(data):
    assert md.derive() == data


def test_current_bench_fits_windows_and_probes_direction():
    from physical.openram import intra_macro_wires as wire

    ports = ["din0[0]", "addr0[0]", "dout0[0]", "csb0", "web0", "clk0", "vdd", "gnd"]
    deck, info = wire.bench(Path("sram.sp"), "sram", ports, ["n.inc"], 2, 5, 1, 0.75, 25, 0.2091)
    assert '.include "sram.sp"' in deck
    assert info["end_ns"] > max(m["to_ns"] for m in info["meas"].values()) + 0.5
    assert "TARG v(dout0_0) VAL=0.5 FALL=1" in deck
    assert "CROSS=" not in deck
    reads = [{"op": "r", "correct": True, "expected": 0, "energy_pj": 1, "energy_pj_window_plus_quarter": 1,
              "bl_min": 0.1, "br_min": 0.9, "dout0_at_fall": 0.95, "clk_to_dout_ns": 0.25}]
    assert wire.measurements_complete(reads, 2, 1)
    for name, value in (("clk_to_dout_ns", None), ("clk_to_dout_ns", 1.01), ("br_min", None), ("dout0_at_fall", 0)):
        assert not wire.measurements_complete([{**reads[0], name: value}], 2, 1)


def test_invalid_openram_interface_is_actionable():
    from physical.openram import intra_macro_wires as wire

    with pytest.raises(ValueError, match=r"--netlist.*bank"):
        wire.netlist_counts(".SUBCKT m_bitcell_array\n.ENDS m_bitcell_array", "m")
    with pytest.raises(ValueError, match=r"--netlist.*addr0"):
        wire.top_ports(".SUBCKT m\n+ clk0 csb0 web0 vdd gnd\n.ENDS m", "m")
    with pytest.raises(ValueError, match="Xbit_r"):
        wire.netlist_counts(".SUBCKT m_bitcell_array\nXunexpected bl br wl cell_1rw\n"
                            ".ENDS m_bitcell_array\n.SUBCKT m_bank\n.ENDS m_bank", "m")


def test_bench_outputs_are_relative_and_isolated(tmp_path, monkeypatch):
    from physical.openram import intra_macro_wires as wire

    monkeypatch.chdir(tmp_path)
    top = "sram"
    netlist = Path("sram.sp")
    netlist.write_text(
        ".SUBCKT sram_bitcell_array\nXbit_r0_c0 bl_0_0 br_0_0 wl_0_0 vdd gnd cell_1rw\n.ENDS sram_bitcell_array\n"
        ".SUBCKT sram_bank\nXdata p_en_bar0 w_en0 s_en0 sram_port_data\n.ENDS sram_bank\n"
        ".SUBCKT sram\n+ din0[0] addr0[0] dout0[0] csb0 web0 clk0 vdd gnd\n.ENDS sram\n"
    )
    models = Path("technology/models/tran_models/models_nom")
    models.mkdir(parents=True)
    for name in ("PMOS_VTG.inc", "NMOS_VTG.inc"):
        (models / name).write_text(f"* {name}\n")
    monkeypatch.setattr(wire, "cell_geometry", lambda *_: {})
    monkeypatch.setattr(wire, "freepdk45_layers", lambda *_: {})
    Path("segments.json").write_text(json.dumps({
        "bl_r_ohm": 4, "bl_c_ff": 0.12, "wl_r_ohm": 5, "wl_c_ff": 0.07, "ctrl_c_ff": 6,
    }))
    args = ["--openram-tech", "technology", "--out", "runs/paired", "--netlist", str(netlist),
            "--top", top, "--prepare-only", "--period-ns", "2", "--segments", "segments.json"]
    assert wire.main(args + ["--variant", "base"]) == 0
    assert wire.main(args + ["--variant", "wire"]) == 0
    assert wire.main(args + ["--variant", "wire", "--vdd", "1.1"]) == 0
    with pytest.raises(SystemExit) as duplicate:
        wire.main(args + ["--variant", "base"])
    assert duplicate.value.code == 2

    prepared = [json.loads(p.read_text()) for p in Path("runs/paired").glob("*/receipt.json")]
    assert len(prepared) == len({r["run_id"] for r in prepared}) == 3
    base = next(r for r in prepared if r["variant"] == "base")
    wired = next(r for r in prepared if r["variant"] == "wire" and r["vdd"] == 1.0)
    assert base["bench_sha256"] == wired["bench_sha256"]
    for r in prepared:
        run = Path("runs/paired", f"{r['variant']}-{r['run_id']}")
        deck = (run / "bench.cir").read_text()
        assert all((run / name).is_file() for name in ("sram.sp", *r["card_sha256"]))
        assert all('.include "' + name + '"' in deck for name in ("sram.sp", *r["card_sha256"]))
    wired_sp = next(Path("runs/paired").glob(f"wire-{wired['run_id']}/sram.sp")).read_text()
    assert "Rw_bl_0_0_w0 bl_0_0 bl_0_0_w0 4\n" in wired_sp
    assert "Cw_bl_0_0_w0 bl_0_0_w0 gnd 1.2e-16\n" in wired_sp


def test_versioned_receipts_require_the_staged_wired_circuit(tmp_path):
    from physical.openram import intra_macro_wires as wire

    original = (".SUBCKT sram_bitcell_array\nXbit_r0_c0 bl_0_0 br_0_0 wl_0_0 vdd gnd cell_1rw\n"
                ".ENDS sram_bitcell_array\n.SUBCKT sram_bank\n.ENDS sram_bank\n"
                ".SUBCKT sram\n+ din0[0] addr0[0] dout0[0] csb0 web0 clk0 vdd gnd\n.ENDS sram\n")
    segments = {"bl_r_ohm": 4, "bl_c_ff": 0.12, "wl_r_ohm": 5, "wl_c_ff": 0.07, "ctrl_c_ff": 6}
    digest = lambda content: hashlib.sha256(content.encode()).hexdigest()
    row = {"cell": {}, "counts": wire.netlist_counts(original, "sram"), "segments": segments,
           "netlist_sha256": digest(original), "vdd": 1.0}
    wired = wire.insert_wires(original, "sram", segments, row["counts"], bitlines_only=True)
    deck, info = wire.bench(Path("sram.sp"), "sram", wire.top_ports(original, "sram"), wire.MODEL_CARDS,
                            2.0, 5.0, 1.0, 0.5, 25.0, 0.2091)
    cycles = []
    for cycle in info["meas"].values():
        result = {**cycle, "energy_pj": 1.0, "energy_pj_window_plus_quarter": 1.0}
        if cycle["op"] == "r":
            target = info["expected_dout0"][cycle["cycle"]]
            result.update(expected=target, correct=True, dout0=target, bl_min=0.1, br_min=0.9,
                          clk_to_dout_ns=0.3, dout0_at_fall=1.0)
        cycles.append(result)

    def bundle(variant, netlist, staged_deck=deck, card_suffix=""):
        directory = tmp_path / variant
        directory.mkdir(exist_ok=True)
        cards = {name: f"* {name}{card_suffix}\n" for name in wire.MODEL_CARDS}
        for name, content in {**cards, "sram.sp": netlist, "bench.cir": staged_deck}.items():
            (directory / name).write_text(content)
        record = {**row, "variant": variant, "segments": None if variant == "base" else segments,
                  "macro": "one_word", "top": "sram", "status": "complete", "bench_ok": True, "returncode": 0,
                  "ngspice_version": "fixture", "tool_sha256": "1" * 64, "period_ns": 2.0, "edge_ps": 5.0,
                  "window_shift": 0.5, "temp_c": 25.0, "dout_load_ff": 0.2091, "stimulus": info, "cycles": cycles,
                  "bench_sha256": digest(staged_deck), "deck_sha256": digest(staged_deck),
                  "inserted_netlist_sha256": digest(netlist),
                  "card_sha256": {name: digest(card) for name, card in cards.items()}}
        (directory / "receipt.json").write_text(json.dumps(record))
        return directory

    def compare():
        return receipts.pair_runs({"one_word": row}, receipts.spice_runs(tmp_path))

    bundle("base", original)
    wired_dir = bundle("wire_bl", wired)
    pairs, statuses = compare()
    assert set(pairs[0]) == {"base", "wire_bl"}
    assert [entry["status"] for entry in statuses] == ["paired", "paired"]

    bundle("wire_bl", wired, card_suffix=" changed")
    pairs, statuses = compare()
    assert pairs == [] and [entry["status"] for entry in statuses] == ["unpaired", "unpaired"]

    for candidate, candidate_deck, detail in (
        (original, deck, "wired arms must change it"),
        (original + "* changed without RC\n", deck, "differs from the RC insertion"),
        (wired.replace("bl_0_0_w0 4\n", "bl_0_0_w0 8\n"), deck, "differs from the RC insertion"),
        (wired, deck.replace('.include "sram.sp"', '.include "other.sp"'), "differs from the declared setup"),
    ):
        bundle("wire_bl", candidate, candidate_deck)
        pairs, statuses = compare()
        assert pairs == [] and statuses[1]["status"] == "rejected"
        assert detail in statuses[1]["detail"]

    bundle("wire_bl", wired)
    (wired_dir / wire.MODEL_CARDS[0]).unlink()
    pairs, statuses = compare()
    assert pairs == [] and "cannot read staged" in statuses[1]["detail"]


def test_spice_report_preserves_both_window_offsets(data):
    base, wire = _wired_pair()
    base["window_shift"] = wire["window_shift"] = 0.5
    pred = {base["macro"]: data["intra_macro"][base["macro"]]}
    full = receipts.spice_check(pred, [{"base": base, "wire": wire}])[0]
    assert full["primary_window"]["offset_cycles"] == 0.5
    assert full["shifted_quarter"]["offset_cycles"] == 0.75
    assert receipts.bitlines_only_check(pred, [{"base": base, "wire_bl": wire}])[0]["offset_cycles"] == 0.5
    report = md.render({**data, "spice_check": [full]})["SPICE"]
    assert "| +0.5T |" in report and "| +0.75T |" in report
