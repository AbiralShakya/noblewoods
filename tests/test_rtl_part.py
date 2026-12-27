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


def test_glitches_that_went_through_spice_are_charged_as_spice_kept_them():
    """Half as many kept as in our own cell: half as many charged. As many: no change, though SPICE kept 67% of ours and the chip is charged 42%."""
    ref = r._floating()["spice_glitch_share"]["mac:bf16"]
    assert r._charged("mac:bf16", seen(block="mac:bf16"), 0.42) == 0.42 == pytest.approx(r._charged("mac:bf16", seen(block="mac:bf16", spice_glitch_share=ref), 0.42))
    assert r._charged("mac:bf16", seen(block="mac:bf16", spice_glitch_share=ref / 2), 0.42) == pytest.approx(0.21)
    shown = "\n".join(r.table(seen(block="mac:bf16", spice_glitch_share=ref / 2), 0.42))
    assert "21% of yours, 42% of ours: SPICE kept 34% of yours and 67% of ours" in shown
    assert "simulated" not in shown and "Not measured on yours: --spice does that" in "\n".join(r.table(seen(block="mac:bf16"), 0.42))


def test_a_lane_s_multiply_add_is_exchanged_by_difference():
    from vlsr import bundled
    from vlsr.ideas.circuits import installed
    own, ref = installed(bundled.chip("nw45_vlsr_realistic"))["lane"], r.ours("lane")
    same = r.carried("lane", own, seen(block="lane"), 0.0)
    assert same["energy_pj"] == pytest.approx(own["energy_pj"]) and same["idle_pj"] == pytest.approx(own["idle_pj"]) and same["registers"] == own["registers"]
    less = r.carried("lane", own, seen(block="lane", pj_per_mac=ref["pj_per_mac"] - 5, area_um2=ref["area_um2"] - 1000, period_ns=0.1), 0.0)
    assert less["energy_pj"]["fma"] == pytest.approx(own["energy_pj"]["fma"] - 5) and less["energy_pj"]["int_add"] == own["energy_pj"]["int_add"]
    assert less["energy_pj"]["add"] / own["energy_pj"]["add"] == pytest.approx(less["energy_pj"]["fma"] / own["energy_pj"]["fma"])
    assert less["area_um2"] == pytest.approx(own["area_um2"] - 1000) and less["period_ns"]["typical"] == pytest.approx(own["period_ns"]["typical"] * 7.96 / 10.77)       # the casts come next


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


@pytest.mark.parametrize("block, zeros, phase", [("mac:int8", 0.0, "generating"), ("mac:int8", 0.5, "generating"), ("mac:bf16", 0.0, "forward"), ("lane", 0.0, "forward")])
def test_the_answer_for_our_own_cell_is_no_change(block, zeros, phase):
    found = r.answer(block, seen(block=block, zeros=zeros), model="qwen3_0p6b", steps=[phase])
    row = found["steps"][0]
    assert row["energy"] == pytest.approx(1, abs=2e-4) and row["speed"] == pytest.approx(1, abs=1e-9)
    assert block == "lane" or row["energy_range"][0] < row["energy"] < row["energy_range"][1]
    shown = r.text(found)
    assert found["arrays"] is None and ("assumed to hold" in shown or block == "lane") and "Gaussian, not captured" in shown and "right to the last bit" in shown.replace("products are exact", "right to the last bit")
    assert "energy, no glitches" in shown and "energy, all glitches" in shown and ("42% of them, the share SPICE kept in our own INT8 cell. Not measured on yours" in shown or "lanes are charged none" in shown) and "none to all of" in shown


def test_an_installed_copy_carries_every_file_the_flow_reads():
    import ast
    root = Path(__file__).resolve().parents[1]
    listed = next(ast.literal_eval(n.value) for n in ast.parse((root / "setup.py").read_text()).body if isinstance(n, ast.Assign) and n.targets[0].id == "RESOURCE_PATTERNS")
    packed = {str(p.relative_to(root)) for pattern in listed for p in root.glob(pattern)}
    flow = [f"physical/openroad/number_formats/{n}" for n in (*r._FLOW, "collect.py", "glitch_share.py")] + [f"repro/circuit_corner/{n}" for n in r._BF16]
    assert not {*flow, "physical/openroad/sim/lib2verilog.py", "silicon/cards/freepdk45/NMOS_VTL_nom.inc", "silicon/cards/freepdk45/PMOS_VTL_nom.inc"} - packed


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
    assert "docker pull openroad/orfs" in err and "Icarus Verilog" in err and "vlsr circuit mac:int8 --energy PJ --period NS --area UM2" in err and "\n" not in err


@pytest.mark.skipif(not r.shutil.which("yosys"), reason="no Yosys on this computer")
@pytest.mark.parametrize("design, how, says", [("ours_int8.v", [], "computes the right thing"), ("unsigned_by_mistake.v", [], "computes the wrong thing"), ("one_line.v", [], "--ports a=NAME")])
def test_without_docker_a_design_is_still_checked(design, how, says, monkeypatch, capsys):
    which = r.shutil.which
    monkeypatch.setattr(r.shutil, "which", lambda name: None if name == "docker" else which(name))
    assert main(["circuit", "mac:int8", "--rtl", str(RTL / design), *how]) == 2
    err = capsys.readouterr().err
    assert says in err and ("docker pull" in err) == (says == "computes the right thing")


@pytest.mark.parametrize("args, says", [(["sram", "--rtl", "x.v"], "no port contract"), (["mac:int8", "--include", "x"], "goes with --rtl"), (["mac:int8", "--rtl", "nothing.v"], "no such file"), (["mac:int8", "--rtl", "x.v", "--energy", "x0.5"], "leave out --energy"), (["mac:int8", "--top", "m"], "goes with --rtl"),
                                        (["mac:int8", "--rtl", "x.v", "--zeros", "0.4"], "our own cell was measured with"), (["mac:bf16", "--rtl", "x.v", "--zeros", "0.5"], "--zeros is for mac:int8"),
                                        (["mac:int8", "--rtl", "x.v", "--clock", "0.1"], "between 1 and 20 ns"), (["lane", "--rtl", "x.v", "--spice"], "charged no glitches")])
def test_a_mistake_gets_one_plain_line(args, says, capsys):
    assert main(["circuit", *args]) == 2
    err = capsys.readouterr().err.strip()
    assert says in err and "\n" not in err


def test_a_design_too_large_for_eight_arrays_is_followed_with_the_seven_that_fit():
    """Three registers a cell: 29% more area, and this chip has 18 mm2 to spare."""
    found = r.answer("mac:int8", seen(area_um2=1954.0), model="qwen3_0p6b", steps=["generating"])
    assert found["arrays"] == {"before": 8, "after": 7} and "the die holds 7 arrays, not 8" in r.text(found)
    assert found["steps"][0]["speed"] < 1


def test_a_design_that_fits_in_no_number_still_shows_what_was_measured(monkeypatch, capsys):
    monkeypatch.setattr(r, "measure", lambda *a, **k: seen(area_um2=1.5e6))
    assert main(["circuit", "mac:int8", "--rtl", "x.v", "--model", "qwen3_0p6b", "--step", "generating"]) == 2
    out, err = capsys.readouterr()
    assert "Measured in 16 routed cells" in out and "1.5e+06" in out and "only 840.0 mm² available" in err


def test_the_same_question_is_answered_from_the_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(r, "missing", lambda spice=False: None)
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


ACCUMULATOR = """module acc (input clk, input signed [7:0] a, input signed [7:0] w, input signed [31:0] c, output reg signed [31:0] y);
  reg signed [31:0] s; always @(posedge clk) begin s <= s + a * w; y <= s + c; end
endmodule
"""
SYSTEM_VERILOG = """package widths; localparam int W = 8; typedef struct packed { logic signed [W-1:0] a, w; } pair_t; endpackage
module with_a_package import widths::*; #(parameter int DELAY = 1) (input logic clk, rst_n, input logic signed [W-1:0] a, w, input logic signed [31:0] c, output logic signed [31:0] y);
  pair_t p [DELAY]; logic signed [31:0] s [DELAY];
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) for (int i = 0; i < DELAY; i++) begin p[i] <= '0; s[i] <= '0; end
    else begin p[0] <= '{a: a, w: w}; s[0] <= c; for (int i = 1; i < DELAY; i++) begin p[i] <= p[i-1]; s[i] <= s[i-1]; end end
  assign y = s[DELAY-1] + p[DELAY-1].a * p[DELAY-1].w;
endmodule
"""


@tools
def test_an_accumulator_is_refused_for_what_it_is(tmp_path):
    (tmp_path / "acc.v").write_text(ACCUMULATOR)
    with pytest.raises(PartError, match="depends on its own past"):
        r.measure("mac:int8", [tmp_path / "acc.v"], work=tmp_path / "w")


@tools
def test_systemverilog_with_a_package_parameters_and_an_asynchronous_reset(tmp_path):
    (tmp_path / "p.sv").write_text(SYSTEM_VERILOG)
    design = r.read(tmp_path / "w", [tmp_path / "p.sv"], "mac:int8", "with_a_package", {}, {"rst_n": "1"}, {"DELAY": "3"})
    assert not design["registered_output"] and r.check(tmp_path / "w", "mac:int8") == 3
    (tmp_path / "p.sv").write_text(SYSTEM_VERILOG.replace("endmodule", "assign z = 1; endmodul"))
    with pytest.raises(PartError, match="p.sv:.*error"):
        r.read(tmp_path / "w", [tmp_path / "p.sv"], "mac:int8", "with_a_package", {}, {"rst_n": "1"}, {})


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
