"""``vlsr circuit --rtl``: a multiply-add given as Verilog. The tools (Docker, Icarus) are optional, so what needs them is skipped without them, and the few minutes of
layout run only with VLSR_RTL_TESTS=1."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from vlsr import rtl_part as r
from vlsr.circuit_parts import PartError
from vlsr.cli import main

RTL = Path(__file__).parent / "fixtures" / "rtl"
tools = pytest.mark.skipif(r.missing() is not None, reason=str(r.missing()))
PORTS = dict(ports="a=x,w=coeff,c=acc_in,y=acc_out,clk=clock", tie="reset=0")


def seen(**changed):
    """Our own cell's numbers, as the flow would return them for a design of the same circuit."""
    return {**r.ours(changed.get("block", "mac:int8"), changed.get("zeros", 0.0)), "zeros": 0.0, "block": "mac:int8", "clock_ns": r.PERIOD_NS, "top": "mine", "files": ["mine.v"], "seconds": 60, **changed}


def outputs(a, w, c, registers=0, wrong=None):
    y = [int(v) & 0xFFFFFFFF for v in (c + a * w if wrong is None else wrong)]
    return [None] * registers + y[:len(y) - registers]


def test_every_pair_of_operands_is_tried_and_registers_are_found():
    a, w, c = r.operations()
    assert len(set(zip(a.tolist(), w.tolist()))) == 65536 and a.min() == w.min() == -128 and a.max() == w.max() == 127
    assert [r.verdict(outputs(a, w, c, k), a, w, c) for k in (0, 1, 3, 8)] == [0, 1, 3, 8]


@pytest.mark.parametrize("wrong, says", [(lambda a, w, c: c + (a & 255) * (w & 255), "reads a and w as unsigned"), (lambda a, w, c: a * w, "never adds c"), (lambda a, w, c: c - a * w, "subtracts the product"),
                                         (lambda a, w, c: 0 * c, "none of its outputs is right")])
def test_a_wrong_one_is_refused_and_says_how(wrong, says):
    a, w, c = r.operations()
    with pytest.raises(PartError, match=says) as e:
        r.verdict(outputs(a, w, c, 2, wrong(a, w, c)), a, w, c)
    assert "was not measured" in str(e.value) and "must give" in str(e.value)


def test_one_wrong_product_in_65536_is_enough():
    a, w, c = r.operations()
    y = c + a * w
    y[(a == -128) & (w == -128)] += 1
    with pytest.raises(PartError, match="65,535 of 65,536 results are right. a = -128, w = -128"):
        r.verdict(outputs(a, w, c, 0, y), a, w, c)


def test_ours_put_back_as_measured_is_ours():
    from vlsr import bundled
    from vlsr.array_corrections import SPICE_SHARE
    from vlsr.ideas.circuits import installed
    own = installed(bundled.chip("nw45_vlsr_realistic"))["mac:int8"]
    same = r.carried(own, seen(), SPICE_SHARE)
    for q in ("energy_pj", "idle_pj", "leakage_w", "area_um2", "registers"):
        assert same[q] == pytest.approx(own[q], rel=1e-12), q
    assert same["period_ns"]["typical"] == pytest.approx(own["period_ns"]["typical"], rel=1e-12)
    half = r.carried(own, seen(pj_per_mac=r.ours()["pj_per_mac"] / 2, pj_per_mac_with_glitches=r.ours()["pj_per_mac_with_glitches"] / 2), SPICE_SHARE)
    assert half["energy_pj"] == pytest.approx(own["energy_pj"] / 2, rel=1e-12)
    assert r.carried(own, seen(), SPICE_SHARE, 0.0)["energy_pj"] < own["energy_pj"] < r.carried(own, seen(), SPICE_SHARE, 1.0)["energy_pj"]


@pytest.mark.parametrize("zeros", [0.0, 0.5])
def test_the_answer_for_our_own_cell_is_no_change(zeros):
    found = r.answer("mac:int8", seen(zeros=zeros), model="qwen3_0p6b", steps=["generating"])
    row = found["steps"][0]
    assert row["energy"] == pytest.approx(1, abs=2e-4) and row["speed"] == pytest.approx(1, abs=1e-9)
    assert row["energy_range"][0] < row["energy"] < row["energy_range"][1]
    shown = r.text(found)
    assert "assumed to hold" in shown and "Gaussian, not captured" in shown and "65,536 products are exact" in shown


def test_what_was_there_does_not_move():
    """The command without --rtl, to the last digit it gave before --rtl existed (main at 1379b91)."""
    from vlsr import circuit_answer as c
    row = c.answer("sram", {"energy": "x0.5"}, model="qwen3_0p6b", steps=["generating"])["steps"][0]
    was = json.loads((RTL / "before.json").read_text())
    assert {k: row[k] for k in was} == was


def test_without_the_tools_one_line_says_what_to_install(monkeypatch, capsys):
    monkeypatch.setattr(r.shutil, "which", lambda name: None)
    assert main(["circuit", "mac:int8", "--rtl", str(RTL / "ours_int8.v")]) == 2
    err = capsys.readouterr().err.strip()
    assert "docker pull openroad/orfs" in err and "Icarus Verilog" in err and "\n" not in err


@pytest.mark.parametrize("args, says", [(["sram", "--rtl", "x.v"], "no port contract"), (["mac:int8", "--rtl", "nothing.v"], "no such file" if r.missing() is None else "needs"), (["mac:int8", "--rtl", "x.v", "--energy", "x0.5"], "leave out --energy"), (["mac:int8", "--top", "m"], "goes with --rtl"),
                                        (["mac:int8", "--rtl", "x.v", "--zeros", "0.4"], "our own cell was measured with")])
def test_a_mistake_gets_one_plain_line(args, says, capsys):
    assert main(["circuit", *args]) == 2
    err = capsys.readouterr().err.strip()
    assert says in err and "\n" not in err


def test_a_design_that_does_not_fit_the_chip_still_shows_what_was_measured(monkeypatch, capsys):
    """Three registers a cell: 29% more area, and this chip has 18 mm2 to spare."""
    monkeypatch.setattr(r, "measure", lambda *a, **k: seen(area_um2=1954.0))
    assert main(["circuit", "mac:int8", "--rtl", "x.v", "--model", "qwen3_0p6b", "--step", "generating"]) == 2
    out, err = capsys.readouterr()
    assert "Measured in 16 routed cells" in out and "1954" in out and "only 840.0 mm² available" in err


def test_the_same_question_is_answered_from_the_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(r, "missing", lambda: None)
    monkeypatch.setattr(r, "read", lambda *a: (_ for _ in ()).throw(PartError("read again")))
    with pytest.raises(PartError, match="read again"):
        r.measure("mac:int8", [RTL / "ours_int8.v"], work=tmp_path)
    keys = []
    monkeypatch.setattr(r.hashlib, "sha256", lambda b, sha=r.hashlib.sha256: keys.append(sha(b).hexdigest()) or sha(b))
    with pytest.raises(PartError):
        r.measure("mac:int8", [RTL / "ours_int8.v"], work=tmp_path)
    (tmp_path / "measured.json").write_text(json.dumps({"asked": keys[0], "pj_per_mac": 1}))
    assert r.measure("mac:int8", [RTL / "ours_int8.v"], work=tmp_path)["pj_per_mac"] == 1
    with pytest.raises(PartError, match="read again"):
        r.measure("mac:int8", [RTL / "ours_int8.v"], zeros=0.5, work=tmp_path)


@tools
def test_a_wrong_multiplier_is_refused_before_layout(capsys, tmp_path):
    assert main(["circuit", "mac:int8", "--rtl", str(RTL / "unsigned_by_mistake.v"), "--work", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "computes the wrong thing" in err and "reads a and w as unsigned" in err and not (tmp_path / "out").exists()


@tools
@pytest.mark.parametrize("how, says", [({}, "--ports a=NAME"), ({"ports": PORTS["ports"]}, "--tie reset=0"), ({**PORTS, "tie": "reset=0,go=1"}, "--tie go"), ({"ports": "b=x"}, "the ports of mac:int8 are"),
                                       ({"ports": "a=acc_in,w=coeff,c=acc_in,y=acc_out,clk=clock"}, "must be an input of 8 bits")])
def test_ports_that_do_not_fit_are_named(how, says, tmp_path):
    with pytest.raises(PartError, match=says):
        r.measure("mac:int8", [RTL / "one_line.v"], "one_line", work=tmp_path, **how)


@tools
def test_a_register_at_the_output_is_found(tmp_path):
    design = r.read(tmp_path, [RTL / "one_line.v"], "mac:int8", None, r._pairs(PORTS["ports"], ""), {"reset": "0"}, {})
    assert design == {"top": "one_line", "registered_output": True, "multipliers": 1} and r.check(tmp_path) == 1


@tools
@pytest.mark.skipif(os.environ.get("VLSR_RTL_TESTS") != "1", reason="a few minutes of layout: VLSR_RTL_TESTS=1")
def test_our_own_cell_comes_back(tmp_path):
    got, was = r.measure("mac:int8", [RTL / "ours_int8.v"], "ours_int8", work=tmp_path), r.ours()
    for key in ("pj_per_mac", "pj_per_mac_with_glitches", "idle_pj_per_cycle", "leakage_w", "area_um2"):
        assert got[key] == pytest.approx(was[key], rel=0.02), key
