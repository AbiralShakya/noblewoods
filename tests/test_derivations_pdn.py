"""Static IR drop of the on-die power grid and the power/ground pad budget (silicon.links, noblewoods.derivations.pdn)."""

import json
import math
import shutil

import numpy as np
import pytest

from noblewoods.derivations import pdn
from silicon import links as L
from silicon.tech import load_tech


@pytest.fixture(scope="module")
def tech():
    return load_tech("45nm")


@pytest.fixture(scope="module")
def grid():
    return L.load_power_grid()


def test_sheet_resistance_from_the_lef_rpersq(tech, grid):
    rx, ry = L.grid_sheet_resistance(tech, grid)
    # one net: metal7 0.075 ohm/sq x 15 / 1.40 in parallel with metal1 0.38 x 2.8 / 0.17; metal4 0.21 x 28 / 0.48
    assert rx == pytest.approx(1.0 / (1.40 / (0.075 * 15.0) + 0.17 / (0.38 * 2.8)), rel=1e-5)  # preset R rounded to 5 digits
    assert ry == pytest.approx(0.21 * 28.0 / 0.48, rel=1e-9)
    hot = L.grid_sheet_resistance(tech, grid, temp_c=tech.corner("TT").temp_c + 100.0)
    assert hot[1] / ry == pytest.approx(1.0 + 100.0 * tech.layer("M4").tcr_per_k, rel=1e-9)
    coarse = L.grid_sheet_resistance(tech, grid, pitch_scale=2.0)
    assert coarse[1] == pytest.approx(2.0 * ry, rel=1e-9)        # followpin rails keep their pitch
    assert rx < coarse[0] < 2.0 * rx


def _dense_lattice_drop(gx, gy, nx, ny, contact, i_node):
    """Direct nodal solve of the periodic lattice (independent of the FFT Green's function)."""
    n = nx * ny
    idx = lambda a, b: (a % nx) * ny + (b % ny)
    G = np.zeros((n, n))
    for a in range(nx):
        for b in range(ny):
            for (c, d), g in (((a + 1, b), gx), ((a, b + 1), gy)):
                i, j = idx(a, b), idx(c, d)
                G[i, i] += g; G[j, j] += g; G[i, j] -= g; G[j, i] -= g
    free = [k for k in range(n) if k not in contact]
    rhs = -i_node * np.ones(len(free)) + 0.0
    v = np.zeros(n)
    v[free] = np.linalg.solve(G[np.ix_(free, free)], rhs)
    return -v


def test_fft_lattice_matches_a_direct_nodal_solve():
    rx, ry = 0.7, 12.0
    c = L.cell_ir_drop(rx, ry, 60.0, 40.0, "disk", 20.0, 1e-6, max_nodes=400)
    nx, ny = c["nodes"]
    s, r = math.sqrt(ry / rx), math.sqrt(rx * ry)
    hx, hy = 60.0 / nx, 40.0 * s / ny
    contact = {a * ny + b for a, b in zip(*np.nonzero(c["drop_map_v"] == 0.0))}
    ref = _dense_lattice_drop((hy / hx) / r, (hx / hy) / r, nx, ny, contact, 1e-6 * 60.0 * 40.0 / (nx * ny))
    assert c["max_v"] == pytest.approx(ref.max(), rel=1e-9)
    assert c["mean_v"] == pytest.approx(ref.mean(), rel=1e-9)
    # loss: sum of node current x drop (Tellegen) equals the dense solve's
    assert c["loss_w"] == pytest.approx(1e-6 * 60.0 * 40.0 / (nx * ny) * ref.sum(), rel=1e-9)


@pytest.mark.parametrize("rxy,cell,shape,pad", [((1.0, 1.0), (420, 420), "disk", 25.0),
                                                ((0.712, 12.25), (420, 420), "disk", 25.0),
                                                ((1.0, 4.0), (840, 420), "disk", 25.0),
                                                ((0.712, 12.25), (200, 200), "square", 5.1),
                                                ((1.0, 4.0), (1000, 300), "square", 5.1)])
def test_hand_formula_bounds_the_lattice(rxy, cell, shape, pad):
    # derived independently (strip spreading + 1-D flow, docs/POWER_DELIVERY.md); nothing is fitted
    lat = L.cell_ir_drop(*rxy, *cell, shape, pad, 1e-7)["max_v"]
    hand = L.cell_ir_drop_closed_form(*rxy, *cell, shape, pad, 1e-7)
    assert hand == pytest.approx(lat, rel=0.15)


def test_square_pad_conformal_radius():
    # a square pad of side c and a disk of radius Gamma(1/4)^2 / (4 pi^1.5) c load the sheet alike (isotropic cell)
    c = 20.0
    radius = math.gamma(0.25) ** 2 / (4.0 * math.pi ** 1.5) * c
    sq = L.cell_ir_drop(1.0, 1.0, 400, 400, "square", c, 1e-7, refine=2)["max_v"]
    disk = L.cell_ir_drop(1.0, 1.0, 400, 400, "disk", 2.0 * radius, 1e-7, refine=2)["max_v"]
    assert disk == pytest.approx(sq, rel=0.03)


def test_lattice_is_converged():
    a = L.cell_ir_drop(0.712, 12.25, 420, 420, "disk", 25.0, 1e-7, landing=(15.0, 1.4))
    b = L.cell_ir_drop(0.712, 12.25, 420, 420, "disk", 25.0, 1e-7, landing=(15.0, 1.4), refine=2.0)
    assert b["max_v"] == pytest.approx(a["max_v"], rel=0.01)


def test_drop_is_linear_in_current_and_grows_with_cell():
    one = L.cell_ir_drop(0.7, 12.0, 300, 300, "disk", 25.0, 1e-7)
    two = L.cell_ir_drop(0.7, 12.0, 300, 300, "disk", 25.0, 2e-7)
    big = L.cell_ir_drop(0.7, 12.0, 400, 400, "disk", 25.0, 1e-7)
    assert two["max_v"] == pytest.approx(2.0 * one["max_v"], rel=1e-9)
    assert big["max_v"] > one["max_v"]


def test_pad_budget_meets_its_budget_and_is_tight(tech, grid):
    b = L.power_pad_budget(tech, "microbump", 50.0, 0.2, ir_budget_frac=0.025, grid=grid)
    assert b["feasible"] and b["static_collapse_v"] <= b["budget_v"]
    k = b["sites_per_pad_cell"]
    looser = L.power_pad_budget(tech, "microbump", 50.0, 0.2, grid=grid, ir_budget_frac=0.05)
    assert looser["sites_per_pad_cell"] >= k
    assert b["pg_site_fraction"] == pytest.approx(2.0 / k ** 2)
    # one more site of spacing breaks the budget
    rx, ry = L.grid_sheet_resistance(tech, grid)
    c = L.cell_ir_drop(rx, ry, (k + 1) * 50.0, (k + 1) * 50.0, "disk", 25.0, 0.2 / tech.vdd_nom * 1e-6,
                       landing=grid.landing())
    r_b = L.bond_resistance_ohm(tech, "microbump", 50.0)
    assert 2.0 * (c["max_v"] + c["i_cell_a"] * r_b) > b["budget_v"]
    hb = L.power_pad_budget(tech, "hybrid_bond", 9.0, 0.2, ir_budget_frac=0.025, grid=grid)
    assert hb["pg_site_fraction"] < b["pg_site_fraction"]      # finer pitch: the same spacing costs fewer sites


def test_infeasible_budget_is_reported(tech, grid):
    b = L.power_pad_budget(tech, "microbump", 50.0, 200.0, ir_budget_frac=0.025, grid=grid)
    assert not b["feasible"] and "budget" in b["reason"]


def test_committed_derivation():
    d = json.loads(pdn.JSON_PATH.read_text())
    tile = d["reference_tile"]
    assert tile["array_clock_w"] > 0
    formats = tile["formats"].values()
    assert sum(row["active_mesh_area_mm2"] for row in formats) == pytest.approx(tile["array_area_mm2"])
    assert sum(row["active_mesh_clock_w"] for row in formats) == pytest.approx(tile["array_clock_w"])
    assert sum(row["active_mesh_leakage_w"] for row in formats) == pytest.approx(tile["array_leakage_w"])
    for row in formats:
        assert row["mac_w"] == pytest.approx(
            row["energy_pj_per_mac"] * 1e-12 * row["macs_per_cycle"] * tile["clock_ghz"] * 1e9)
        assert row["array_w_per_mm2"] == pytest.approx(
            (row["mac_w"] + row["active_mesh_clock_w"] + row["active_mesh_leakage_w"]) / row["active_mesh_area_mm2"])
    assert tile["design_w_per_mm2"] == max(f["array_w_per_mm2"] for f in tile["formats"].values())
    for row in d["options"]:
        assert row["feasible"] and row["static_collapse_v"] <= row["budget_v"]
        lw = row["loss_w_per_mm2"]
        att = row["loss_by_die"]
        assert att["this_die_w_per_mm2"] + att["other_side_w_per_mm2"] == pytest.approx(lw["die_grid"] + lw["bond"])
    for name, bw in d["bandwidth_density"].items():
        assert bw["pdn_data_fraction_max"] < 1.0 and "upper bound" in bw["label"]
    chk = d["spice_check"]
    for row in chk["lattice"]:                       # the solver against ngspice on the identical lattice
        assert abs(row["rel_diff"]) < 1e-6
    on_stripe = [m for m in chk["mesh"] if "between" not in m["case"]]
    for m in on_stripe:                              # homogenised sheet vs explicit stripes and vias: conservative
        assert 0.0 < m["max_rel_diff"] < 0.3
    seg = {m["rail_segment_um"]: m["mesh_max_v"] for m in chk["mesh"] if m["case"].startswith("420x420 microbump")
           and "between" not in m["case"]}
    assert seg[1.4] == pytest.approx(seg[2.8], rel=1e-3)  # insensitive to the rail discretisation


def test_reference_tile_reproduces_the_committed_density():
    committed = json.loads(pdn.JSON_PATH.read_text())["reference_tile"]
    tile = pdn.reference_tile()
    assert tile["design_w_per_mm2"] == pytest.approx(committed["design_w_per_mm2"], rel=1e-12)
    assert tile["design_format"] == committed["design_format"]
    assert tile["formats"].keys() == committed["formats"].keys()
    for fmt, row in tile["formats"].items():
        assert row == pytest.approx(committed["formats"][fmt], rel=1e-12)


def test_reference_tile_counts_an_asserted_array_clock_once(tmp_path):
    from noblewoods.spec import load_yaml

    config = load_yaml(pdn.REPO / pdn.REFERENCE_CONFIG)
    config.setdefault("asserted", {})["compute.mxu.clock_pj_per_cycle"] = {
        "value": 1000.0, "scope": "compute.mxu", "source": "Declared array clock energy per cycle.",
    }
    path = tmp_path / "asserted_clock.json"
    path.write_text(json.dumps(config))
    tile = pdn.reference_tile(str(path))
    assert tile["array_clock_w"] == pytest.approx(tile["clock_ghz"])
    assert sum(row["active_mesh_clock_w"] for row in tile["formats"].values()) == pytest.approx(tile["array_clock_w"])


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not installed")
def test_lattice_netlist_matches_fft_in_ngspice():
    c = L.cell_ir_drop(0.7, 12.0, 40.0, 30.0, "disk", 12.0, 1e-6, max_nodes=200)
    v, _ = pdn._ngspice(pdn.lattice_netlist(0.7, 12.0, 40.0, 30.0, "disk", 12.0, 1e-6, tuple(c["nodes"])))
    assert max(-x for k, x in v.items() if k.startswith("v(n")) == pytest.approx(c["max_v"], rel=1e-6)


def test_data_fraction_opt_in(monkeypatch):
    from noblewoods import fabric

    base = fabric.catalog()
    assert fabric._sku("hybrid_sedram", "attachments")["data_fraction"] == base["attachments"]["hybrid_sedram"]["data_fraction"]
    patched = json.loads(json.dumps(base))
    d = json.loads(pdn.JSON_PATH.read_text())["bandwidth_density"]
    for name in ("hybrid_sedram", "hybrid_sram"):
        patched["attachments"][name].update(data_fraction="pdn", pitch_um=d[name]["pitch_um"])
    monkeypatch.setattr(fabric, "catalog", lambda: patched)
    rec = fabric._sku("hybrid_sedram", "attachments")
    assert rec["data_fraction"] == d["hybrid_sedram"]["pdn_data_fraction_max"]
    assert "upper bound" in rec["data_fraction_source"]
    short = fabric._sku("hybrid_sram_short", "attachments")        # shares hybrid_sram's pads
    assert short["data_fraction"] == d["hybrid_sram"]["pdn_data_fraction_max"]
    patched["attachments"]["hybrid_sedram"]["pitch_um"] = 4
    with pytest.raises(ValueError, match="needs the PDN derivation at its pitch"):
        fabric._sku("hybrid_sedram", "attachments")
