"""Circuit to token, steps "wire" and "mac": the browser's solver against ngspice and hand formulas, and the multiplier against arithmetic.

The solver and the gate-level multiplier are TypeScript without imports, so node runs them as they are."""
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

from vlsr.stack.steps import _wire_spice, mac, wire
from vlsr.stack.steps._wire_tables import CASES, COUPLED, INVERTER

SCENES = Path(__file__).resolve().parents[1] / "ui" / "src" / "stack" / "scenes"


def node(script, given=None):
    exe = shutil.which("node")
    if not exe:
        pytest.skip("node is not installed")
    r = subprocess.run([exe, "--input-type=module", "-e", script], input=json.dumps(given), capture_output=True, text=True, timeout=120)
    if "ERR_UNKNOWN_FILE_EXTENSION" in r.stderr:
        pytest.skip("this node cannot read TypeScript")
    assert r.returncode == 0, r.stderr[-1500:]
    return json.loads(r.stdout)


def solve(wires):
    return node(f"""import {{ readFileSync }} from "fs"; import {{ solve, lineDelay }} from {json.dumps((SCENES / "wireSolve.ts").as_uri())};
const {{ inv, wires }} = JSON.parse(readFileSync(0)); console.log(JSON.stringify(wires.map((w) => {{ const s = solve({{ ...inv[w.corner], ...w.inverter }}, w); return {{ delay: s.delay, fj: s.fjPerBit, line: lineDelay(w.r, w.c, w.mm) }}; }})));""",
                {"inv": INVERTER, "wires": wires})


def test_solver_matches_recorded_ngspice():
    for case, got in zip(CASES, solve(CASES)):
        dense = "x28" in case["id"]                          # large repeaters close together: the table model has no gate-to-drain coupling
        assert got["delay"] == pytest.approx(case["ngspice"]["delay_ps"], rel=.03 if dense else .005), case["id"]
        assert got["fj"] == pytest.approx(case["ngspice"]["fj_per_bit"], rel=.06 if dense else .022), case["id"]


@pytest.mark.skipif(not shutil.which("ngspice"), reason="ngspice is not installed")
@pytest.mark.parametrize("name", ["45 nm M8, 4 repeaters x2", "45 nm M8, no repeaters, driver x4"])
def test_recorded_ngspice_replays(name):
    case = next(c for c in CASES if c["id"] == name)
    again = _wire_spice.wire(case, None, None)
    assert again["delay_ps"] == pytest.approx(case["ngspice"]["delay_ps"], rel=.01)
    assert again["fj_per_bit"] == pytest.approx(case["ngspice"]["fj_per_bit"], rel=.02)


def test_bare_line_follows_038_rcl2():
    """A driver with no resistance to speak of leaves the distributed wire: 50% delay 0.38 r c L^2."""
    r = {"r": 187.5, "c": 157.2, "n": 1, "k": 4000, "edgePs": .5, "corner": "45tt", "inverter": {"c_drain_ff": 0}}
    for got in solve([{**r, "mm": mm} for mm in (3, 7.25, 14.5)]):
        assert got["delay"] == pytest.approx(got["line"], rel=.01)


def test_twice_the_clock_misses_the_slow_corner():
    """The bus study's design for bus_clock_ratio 2 (size 4 every 2 mm) at slow silicon, 125 C, with neighbours opposed; size 6 closes."""
    d = wire.data()
    n, r = d["nodes"]["45"], d["nodes"]["45"]["routes"][0]
    assert (r["id"], d["ratios"]["2"]["k"], d["ratios"]["2"]["spacing"]) == ("M8", 4, 2.0)
    allowed = d["period_ps"] / 2 - n["overhead_ps"]
    slow = {"r": r["r"] * n["rhot"], "c": r["cg"] + 4 * r["cc"], "mm": 7.25, "n": 4, "corner": "45ss"}
    four, six = solve([{**slow, "k": 4}, {**slow, "k": 6}])
    assert six["delay"] < allowed < four["delay"]
    assert COUPLED["4 repeaters x6"] < allowed < COUPLED["4 repeaters x4"] < four["delay"]


def test_low_swing_hop_matches_the_link_study():
    """305 fJ/bit over two 7.25 mm hops, link.lowswing_2hop_300mV in data/techpacks/freepdk45.yaml, comparators included."""
    got = solve([{"r": 187.5, "c": 157.2, "mm": 7.25, "n": 1, "k": 8, "swing": .3, "corner": "45tt"}])[0]
    assert got["fj"] + wire.data()["comparator_fj"]["45"] == pytest.approx(305 / 2, rel=.1)


def test_wire_data():
    d = wire.data()
    m8 = d["nodes"]["45"]["routes"][0]
    assert m8["r"] == pytest.approx(187.5) and m8["cg"] + 2 * m8["cc"] == pytest.approx(157.2, abs=.1)
    for key, n in d["nodes"].items():
        heights = [m[4] for m in n["stack"]]
        assert heights == sorted(heights) and all(a[4] + a[3] <= b[4] + 1e-9 for a, b in zip(n["stack"], n["stack"][1:])), key
        assert all(r["layer"] in [m[0] for m in n["stack"]] for r in n["routes"])
    assert all(p["source"] and p["read"] for p in d["published"])


def test_multiplier_bits():
    """A fifth of the INT8 products, plain and Booth, and of the FP8 ones, every INT4 and FP4 pair, and 4,000 BF16 sums: the last row of gates equals the arithmetic."""
    out = node(f"""import {{ mac, floats, needed, toBf16 }} from {json.dumps((SCENES / "macBits.ts").as_uri())}; const bad = {{}}, add = (k, m) => {{ bad[k] ??= [0, 0]; bad[k][0]++; if (!m.ok) bad[k][1]++; }};
for (const b of [false, true]) {{ for (let a = 0; a < 256; a += 1) for (let w = a % 5; w < 256; w += 5) add("int8", mac("int8", a, w, BigInt((a * 7919 - w * 104729) % 1000000), 32, b)); for (let a = 0; a < 256; a++) for (let w = 0; w < 16; w++) add("int4", mac("int4", a, w, -333n, 17, b)); }}
for (const f of ["fp4", "fp8"]) for (const x of floats(f)) for (const y of floats(f).filter((_, i) => f === "fp4" || i % 5 === 0)) add(f, mac(f, x.code, y.code, -77n, f === "fp4" ? 14 : 43));
let s = 1; const r = () => (s = (s * 48271) % 2147483647) / 2147483647 - 0.5; for (let i = 0; i < 4000; i++) add("bf16", mac("bf16", toBf16(r() * 2 ** (20 * r())), toBf16(r() * 8), Math.fround(r() * 2 ** (20 * r())), 32));
const one = mac("int8", 163, 57, 12345n, 32), wrap = mac("int8", 127, 127, 1032000n, 20);
console.log(JSON.stringify({{ bad, need: {{ int8: needed("int8", 64), sram: needed("int8", 4096), int4: needed("int4", 64), fp4: needed("fp4", 32), fp8: needed("fp8", 64) }}, one: [one.product, Number(one.sum), one.overflow], wrap: wrap.overflow }}));""")
    assert {k: v[1] for k, v in out["bad"].items()} == dict.fromkeys(("int8", "int4", "fp4", "fp8", "bf16"), 0)
    assert out["need"] == {"int8": 21, "sram": 27, "int4": 17, "fp4": 14, "fp8": 43}          # docs/results/number_formats.md
    assert out["one"] == [-5301, 7044, False] and out["wrap"] is True


def test_registers_drawn_match_the_routed_cell():
    """Activation 8, three weight registers, control 8 and the sum: that many DFF_X1 is the routed sequential area."""
    d = mac.data()
    for name, a, w, total in (("w32", 8, 8, 32), ("w21", 8, 8, 21), ("i4i8", 8, 4, 17), ("fp4", 4, 4, 14), ("fp8", 8, 8, 43)):
        assert (a + 3 * w + 8 + total) * d["cell_um2"]["DFF_X1"] == pytest.approx(d["blocks"][name]["sequential_um2"], rel=.001), name


def test_energy_against_published_units():
    """Ours is above a bare multiplier and adder (Horowitz 2014 at 0.9 V, Google 2021 at 7 nm). These ratios are what the page states."""
    d = mac.data()
    h, g, up = d["published"]["horowitz"], d["published"]["google7"], (1.1 / .9) ** 2
    assert d["blocks"]["w32"]["pj_per_mac"] / ((h["mul8"] + h["add32"]) * up) == pytest.approx(2.05, abs=.05)
    assert d["gemmini"]["bf16"]["pj_per_mac"] / ((h["fmul16"] + h["fadd32"]) * up) == pytest.approx(2.66, abs=.05)
    assert d["routed7"]["int8"]["pj_per_mac"] / (g["mul8"] + g["add32"]) == pytest.approx(1.69, abs=.05)
    assert d["routed7"]["bf16"]["pj_per_mac"] / (g["bf16_mul"] + g["fadd32"]) == pytest.approx(2.30, abs=.05)
    assert math.isclose(d["factors"]["45"]["energy"], 1)
