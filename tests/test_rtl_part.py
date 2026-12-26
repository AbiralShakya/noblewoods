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


def outputs(block, registers=0, wrong=None):
    right = r.operations(block).right if wrong is None else wrong
    y = [int(v) & 0xFFFFFFFF for v in right]
    return [0] * registers + y[:len(y) - registers]


def test_every_pair_of_operands_is_tried_and_registers_are_found():
    ops = r.operations("mac:int8")
    assert len(set(zip(ops.a.tolist(), ops.w.tolist()))) == 65536 and ops.a.min() == ops.w.min() == -128 and ops.a.max() == ops.w.max() == 127
    assert [r.verdict("mac:int8", outputs("mac:int8", k)) for k in (0, 1, 3, 8)] == [0, 1, 3, 8]
    assert [r.verdict("mac:bf16", outputs("mac:bf16", k)) for k in (0, 2, 8)] == [0, 2, 8]


def test_the_exact_bf16_results_are_those_of_exact_fractions():
    from fractions import Fraction
    import sys
    sys.path.insert(0, str(r.resource_path("physical", "openroad", "sim")))
    from sa_model import bf16_value, f32_bits_value, round_to_f32_bits
    a, w, c = r.operations("mac:bf16").inputs
    assert len({(x & 127, y & 127) for x, y in zip(a.tolist(), w.tolist())}) == 1 << 14            # every product of two significands
    for i in range(0, 1 << 16, 23):
        want = round_to_f32_bits(f32_bits_value(int(c[i])) + Fraction(bf16_value(int(a[i]))) * bf16_value(int(w[i])))
        got = int(r.operations("mac:bf16").right[i])
        assert got == want or got & 0x7FFFFFFF == want == 0, i


WRONG = [("mac:int8", why) for why in r.operations("mac:int8").guesses()] + [("mac:bf16", why) for why in r.operations("mac:bf16").guesses()]


@pytest.mark.parametrize("block, why", WRONG)
def test_a_wrong_one_is_refused_and_says_how(block, why):
    with pytest.raises(PartError) as e:
        r.verdict(block, outputs(block, 2, r.operations(block).guesses()[why]))
    assert f"It looks as if {why}" in str(e.value) and "was not measured" in str(e.value) and "must give" in str(e.value)


def test_nonsense_is_refused_without_a_guess():
    with pytest.raises(PartError, match="none of its outputs is right") as e:
        r.verdict("mac:int8", outputs("mac:int8", 0, np.zeros(65536, dtype=np.int64) + 5))
    assert "It looks as if" not in str(e.value)


def test_one_wrong_product_in_65536_is_enough():
    ops = r.operations("mac:int8")
    y = ops.right.copy()
    y[(ops.a == -128) & (ops.w == -128)] += 1
    with pytest.raises(PartError, match="65,535 of 65,536 results are right. a = -128, w = -128"):
        r.verdict("mac:int8", outputs("mac:int8", 0, y))


@pytest.mark.parametrize("block", ["mac:int8", "mac:bf16"])
def test_ours_put_back_as_measured_is_ours(block):
    from vlsr import bundled
    from vlsr.array_corrections import SPICE_SHARE
    from vlsr.ideas.circuits import installed
    own = installed(bundled.chip("nw45_vlsr_realistic"))[block]
    same = r.carried(block, own, seen(block=block), SPICE_SHARE)
    for q in ("energy_pj", "idle_pj", "leakage_w", "area_um2", "registers"):
        assert same[q] == pytest.approx(own[q], rel=1e-12), q
    assert same["period_ns"]["typical"] == pytest.approx(own["period_ns"]["typical"], rel=1e-12)
    ref = r.ours(block)
    half = r.carried(block, own, seen(block=block, pj_per_mac=ref["pj_per_mac"] / 2, pj_per_mac_with_glitches=ref["pj_per_mac_with_glitches"] / 2), SPICE_SHARE)
    assert half["energy_pj"] == pytest.approx(own["energy_pj"] / 2, rel=1e-12)
    none, every = (r.carried(block, own, seen(block=block), SPICE_SHARE, s)["energy_pj"] for s in (0.0, 1.0))
    assert none < own["energy_pj"] < every
    assert (own["energy_pj"] - none) / (every - none) == pytest.approx(SPICE_SHARE, rel=1e-9)


@pytest.mark.parametrize("block, zeros, phase", [("mac:int8", 0.0, "generating"), ("mac:int8", 0.5, "generating"), ("mac:bf16", 0.0, "forward")])
def test_the_answer_for_our_own_cell_is_no_change(block, zeros, phase):
    found = r.answer(block, seen(block=block, zeros=zeros), model="qwen3_0p6b", steps=[phase])
    row = found["steps"][0]
    assert row["energy"] == pytest.approx(1, abs=2e-4) and row["speed"] == pytest.approx(1, abs=1e-9)
    assert row["energy_range"][0] < row["energy"] < row["energy_range"][1]
    shown = r.text(found)
    assert "assumed to hold" in shown and "Gaussian, not captured" in shown and "right to the last bit" in shown.replace("products are exact", "right to the last bit")
    assert "energy, no glitches" in shown and "energy, all glitches" in shown and "42% is what SPICE kept in our own INT8 cell" in shown and "none to all of its glitches" in shown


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
                                        (["mac:int8", "--rtl", "x.v", "--zeros", "0.4"], "our own cell was measured with"), (["mac:bf16", "--rtl", "x.v", "--zeros", "0.5"], "--zeros is for mac:int8"),
                                        (["mac:int8", "--rtl", "x.v", "--clock", "0.1"], "between 1 and 20 ns")])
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
    assert design == {"top": "one_line", "registered_output": True, "multipliers": 1} and r.check(tmp_path, "mac:int8") == 1


@tools
@pytest.mark.skipif(os.environ.get("VLSR_RTL_TESTS") != "1", reason="a few minutes of layout: VLSR_RTL_TESTS=1")
def test_our_own_cell_comes_back(tmp_path):
    got, was = r.measure("mac:int8", [RTL / "ours_int8.v"], "ours_int8", work=tmp_path), r.ours()
    for key in ("pj_per_mac", "pj_per_mac_with_glitches", "idle_pj_per_cycle", "leakage_w", "area_um2"):
        assert got[key] == pytest.approx(was[key], rel=0.02), key
