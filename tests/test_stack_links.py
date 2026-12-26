"""The Circuits tab, the package wires: each headline number against something that did not produce it."""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from vlsr.stack.steps import interposer

NGSPICE = shutil.which("ngspice") or "/opt/homebrew/bin/ngspice"


@pytest.fixture(scope="module")
def wires():
    return interposer.data()


# ---- wires in the package -------------------------------------------------------------------------------------------

def test_the_engines_two_refusals(wires):
    """docs/PACKAGING_TECHNOLOGIES.md: the 0.5 um line closes at 5.79 Gb/s over 4 mm; organic C4 needs 34.8 mm of edge, a side has 20.3."""
    lane = wires["lanes"]["si_interposer"]["lengths"]["4"]
    assert lane["rate_gbps"] == pytest.approx(5.79257, abs=1e-4)
    assert 1000 / (lane["flop_ps"] + lane["delay_ps"] + lane["guard_ps"]) == pytest.approx(lane["rate_gbps"], rel=1e-9)
    assert wires["lanes"]["organic_c4"]["edge"]["hbm_edge_mm"] == pytest.approx(34.80, abs=0.01)
    assert wires["edge_share"] * 28.98 == pytest.approx(20.29, abs=0.01)
    for key in ("derived", "si_interposer_hbm", "rdl_interposer", "si_bridge"):
        assert wires["lanes"][key]["lengths"]["4"]["rate_gbps"] >= 8


def three_lines(p, mm, victim, neighbours, sections=40):
    """An ngspice deck of the victim and two neighbours as coupled R, L, C sections, driven as the page's model is."""
    ct, cc = p["c_ff_per_mm"] * mm, p["c_ff_per_mm"] * mm * p["coupling"]
    c = np.array([[ct, -cc / 2, 0], [-cc / 2, ct, -cc / 2], [0, -cc / 2, ct]]) * 1e-15 / (mm * 1e-3)
    ind = p["eps_r"] / interposer.C0 ** 2 * np.linalg.inv(c) * mm * 1e-3 / sections
    near, far = p["c_pad_ff"] + p["c_esd_ff"] + p["c_drv_ff"], p["c_pad_ff"] + p["c_esd_ff"] + p["c_rx_ff"]
    deck = ["* three coupled lines", ".options reltol=1e-4"]
    for i in range(3):
        level = victim if i == 1 else neighbours
        deck += [f"V{i} s{i} 0 PWL(0 0 {p['edge_ps']}p {level})", f"Rd{i} s{i} n{i}_0 {p['r_drv_ohm']}", f"Cn{i} n{i}_0 0 {near}f", f"Cf{i} n{i}_{sections} 0 {far}f"]
        for k in range(sections):
            deck += [f"R{i}_{k} n{i}_{k} m{i}_{k} {p['r_ohm_per_mm'] * mm / sections}", f"L{i}_{k} m{i}_{k} n{i}_{k + 1} {ind[i, i]}"]
        for k in range(sections + 1):
            share = (.5 if k in (0, sections) else 1) / sections
            deck.append(f"Cg{i}_{k} n{i}_{k} 0 {(ct - (cc if i == 1 else cc / 2)) * share}f")
            if i < 2:
                deck.append(f"Cc{i}_{k} n{i}_{k} n{i + 1}_{k} {cc / 2 * share}f")
    for k in range(sections):
        deck += [f"K{i}{j}_{k} L{i}_{k} L{j}_{k} {ind[i, j] / math.sqrt(ind[i, i] * ind[j, j])}" for i, j in ((0, 1), (1, 2), (0, 2))]
    return "\n".join(deck + [".control", "tran 0.5p 1500p", f"wrdata out.txt v(n1_{sections})", ".endc", ".end"])


@pytest.mark.skipif(not Path(NGSPICE).exists(), reason="ngspice is not installed")
@pytest.mark.parametrize("key", ["si_interposer", "rdl_interposer"])
@pytest.mark.parametrize("victim,neighbours,sign", [(1, 0, 0), (1, -1, -1), (0, 1, None)])
def test_coupled_lines_match_ngspice(wires, tmp_path, key, victim, neighbours, sign):
    """The closed form against a 40-section ladder in ngspice, without skin effect: within 0.02 of the supply at every instant."""
    p = wires["lanes"][key]["lengths"]["4"]
    t, own, both = interposer.solve(p, 4, skin=False)
    ours = both if sign is None else own + sign * both
    (tmp_path / "a.cir").write_text(three_lines(p, 4, victim, neighbours))
    subprocess.run([NGSPICE, "-b", "a.cir"], cwd=tmp_path, capture_output=True, timeout=60, check=False)
    theirs = np.loadtxt(tmp_path / "out.txt")
    assert np.abs(np.interp(theirs[:, 0] * 1e12, t, ours) - theirs[:, 1]).max() < 0.02


def test_single_pole_limit():
    """With almost no wire the far end is one RC: it crosses half at ln 2 R C after the middle of a short edge."""
    p = {"r_ohm_per_mm": 1.0, "c_ff_per_mm": 150.0, "coupling": 0.0, "eps_r": 3.9, "rho_ohm_m": 1.678e-8, "width_um": 1, "thickness_um": 1, "c_pad_ff": 100, "c_esd_ff": 0,
         "c_drv_ff": 0, "c_rx_ff": 0, "r_drv_ohm": 500.0, "edge_ps": 2.0}
    t, own, both = interposer.solve(p, 0.01)
    assert interposer.crossing(t, own) - 1 == pytest.approx(math.log(2) * 500 * 201.5e-3, rel=0.01)
    assert np.abs(both).max() < 1e-6


def test_line_loss_against_a_published_interposer(wires):
    """TSMC CoWoS-R (ECTC 2024) reports 0.38 dB/mm at 4.6 GHz; its exact line size is not given, so 25% is the tolerance."""
    assert wires["channels"]["ours_cowos_r_db_per_mm"] == pytest.approx(0.38, rel=0.25)


def test_wires_per_mm_against_a_published_hbm4_route(wires):
    """DesignCon 2025: 192 HBM4 signals in 380 um = 505 per mm on a 48 x 55 um bump map. Ours at 45 um: 461."""
    c = wires["channels"]["hbm_edge"]
    assert wires["lanes"]["si_interposer"]["edge"]["wires_per_mm"] == pytest.approx(1000 * c["signals"] / c["um"], rel=0.10)


# ---- the page ---------------------------------------------------------------------------------------------------------

def test_every_shown_figure_names_its_source(wires):
    for row in wires["phys"]:
        assert row["url"].startswith("https://") and row["title"] and row["authors"] and row["year"] >= 2018, row["part"]
    text = json.dumps(wires)
    assert "NaN" not in text and "Infinity" not in text


def test_views_carry_no_dashes_or_capitals():
    root = Path(__file__).resolve().parents[1] / "ui" / "src" / "stack"
    if not root.exists():
        pytest.skip("the interface source is not here")
    for name in ("interposer", "circuit"):
        text = (root / "views" / f"{name}.ts").read_text()
        assert "\u2014" not in text, name
        assert not re.search(r"\b(?!CTLE|JEDEC|IEEE|TSMC)[A-Z]{7,}\b", text), name
