"""The Systolic array, Die floorplan and Heat steps: the browser code itself, run under node, against outside numbers."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

SCENES = Path(__file__).resolve().parents[1] / "ui/src/stack/scenes"


def node(script, **given):
    """Run a script that imports the page's own TypeScript and prints JSON. Node 22.6 or newer reads TypeScript itself."""
    exe = shutil.which("node")
    if not exe:
        pytest.skip("node is not installed")
    version = tuple(int(x) for x in subprocess.run([exe, "--version"], capture_output=True, text=True).stdout.strip("v\n").split(".")[:2])
    if version < (22, 6):
        pytest.skip("node is older than 22.6")
    head = f"import * as A from {json.dumps((SCENES / 'arraysim.ts').as_uri())}; import * as H from {json.dumps((SCENES / 'heatsolve.ts').as_uri())}; const G = {json.dumps(given)};\n"
    flags = ["--experimental-strip-types"] if version < (23, 6) else []
    out = subprocess.run([exe, *flags, "--no-warnings", "--input-type=module", "-e", head + script], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout)


ARRAY = {"rows": 8, "cols": 8, "flow": "weight_stationary", "buffer": "pipelined", "loader": "wave", "load": 4, "hop": 1, "bytesPerWeight": 1}
OPEN = "const c = { busBytes: Infinity, sumBytes: Infinity, ...G.base };\n"


def test_simulated_array_multiplies_correctly_and_no_block_can_start_sooner():
    rows = node("""
const mk = (m, n) => Float64Array.from({ length: m * n }, (_, i) => ((i * 7919) % 13) - 6), out = [];
for (const patch of G.patches) for (const [m, k, n] of [[1, 20, 9], [5, 24, 16], [16, 17, 8]]) {
  const c = { busBytes: Infinity, sumBytes: Infinity, ...G.base, ...patch }, a = mk(m, k), b = mk(k, n), want = new Float64Array(m * n), j = { m, k, n };
  for (let i = 0; i < m; i++) for (let x = 0; x < k; x++) for (let y = 0; y < n; y++) want[i * n + y] += a[i * k + x] * b[x * n + y];
  const right = (s) => s.errors === 0 && want.every((v, i) => v === s.out[i]), s = new A.ArraySim(c, j, { A: a, B: b }).run(), T = A.interval(c, j).cycles;
  const sooner = c.buffer === "pipelined" && T > 1 && A.blockCount(c, j) > 1 ? right(new A.ArraySim(c, j, { A: a, B: b }, T - 1).run()) : false;
  out.push([right(s), s.macs === m * k * n, s.end === A.plan(c, j).cycles, sooner]);
}
console.log(JSON.stringify(out));""", base=ARRAY, patches=[{}, {"load": 1}, {"load": 8}, {"loader": "flat"}, {"loader": "flat", "load": 8}, {"hop": 3}, {"cols": 4},
                                                       {"buffer": "double"}, {"buffer": "single"}, {"flow": "output_stationary"}])
    assert len(rows) == 30 and all(r == [True, True, True, False] for r in rows)


def test_array_cycles_against_scalesim():
    """SCALE-Sim v3.0.0 loads one row per cycle and fills and drains every block. Set up alike, weight-stationary differs by one
    cycle in the whole run. Output-stationary, it also restarts for every block, which this array does not."""
    from vlsr.stack.steps.array import SCALESIM
    got = node("""console.log(JSON.stringify(G.cases.map(([m, k, n]) => { const c = { busBytes: Infinity, sumBytes: Infinity, ...G.base, rows: 64, cols: 64, load: 1 }, j = { m, k, n };
  return [A.plan({ ...c, buffer: "single" }, j).cycles, A.plan({ ...c, flow: "output_stationary" }, j).cycles, A.blockCount({ ...c, flow: "output_stationary" }, j), A.plan({ ...c, load: 32 }, j).cycles]; })));""",
               base=ARRAY, cases=[r[:3] for r in SCALESIM])
    for (m, k, n, ws, os), (ours, ours_os, blocks, overlapped) in zip(SCALESIM, got):
        assert ours == ws + 1
        assert os + 1 == blocks * (k + 126)                          # SCALE-Sim: every block pays the 126 cycles
        assert ours_os == blocks * max(k, 64) + (k - max(k, 64)) + 126  # ours: once
        assert overlapped < ws


def test_array_cycles_against_the_engine():
    """compute:mxu of Qwen4-35B-A3B, batch 16, 4,096 context, decode on nw45_vlsr (this commit), in cycles of its 318.67 MHz clock.
    The engine leaves out the first block's two loading cycles and nothing else."""
    engine = [[16, 8192, 256, 1, 2174], [16, 256, 8192, 1, 1150], [16, 2048, 64, 1, 638], [2, 2048, 1024, 26, 3454], [1, 2048, 1024, 76, 9854],
              [2, 512, 2048, 26, 1790], [16, 2048, 640, 1, 1150], [16, 4096, 2048, 1, 4222]]
    got = node("""console.log(JSON.stringify(G.rows.map(([m, k, n, copies]) => { const panels = copies * Math.ceil(n / 64);
  return A.plan({ busBytes: Infinity, sumBytes: Infinity, ...G.base, rows: 64, cols: 64, load: 32 }, { m, k, n: 64, copies: Math.ceil(panels / 8) }).cycles; })));""", base=ARRAY, rows=engine)
    for (m, k, n, copies, cycles), ours in zip(engine, got):
        assert ours - cycles == 2 - max(0, 2 - m), (m, k, n, copies)


def test_loader_that_writes_all_columns_at_once_needs_95_cycles():
    got = node("""const c = { busBytes: Infinity, sumBytes: Infinity, ...G.base, rows: 64, cols: 64, load: 32 };
console.log(JSON.stringify([A.interval({ ...c, loader: "flat" }, { m: 16, k: 128, n: 64 }).cycles, A.interval(c, { m: 16, k: 128, n: 64 }).cycles, A.skewBits(c)]));""", base=ARRAY)
    assert got[:2] == [95, 16]
    assert got[2] == 2016 * 32 * 8 + (2016 - 32) * 64 * 8


def test_operation_sizes_are_current():
    from vlsr.stack.steps._array_ops import BATCHES, CONTEXTS, OPS, shapes
    b, c = 16, 4096
    at = BATCHES.index(b) * len(CONTEXTS) + CONTEXTS.index(c)
    for model, phase in (("qwen4_35b_a3b", "decode"), ("qwen3_8b", "decode"), ("qwen3_5_2b", "prefill")):
        now = shapes(model, phase, b, c)
        kept = {k: tuple({"b": b, "c": c, "bc": b * c}.get(x, x) if isinstance(x, str) else x[at] if isinstance(x, list) else x for x in v[:4]) + (v[4],)
                for k, v in OPS[model][phase].items()}
        assert {k: v for k, v in kept.items() if v[0] is not None} == now


@pytest.fixture(scope="module")
def heat():
    from vlsr.stack.steps.heat import data
    return data()


def test_heat_solver_is_exact_in_one_dimension():
    ours, exact, balance = node("""const L = (um, k, p) => ({ name: "", um, k, p, w: 10, h: 10 }), c = { layers: [L(2, 119, 50), L(7.1, 3.26), L(775, 119), L(25, 4.17), L(1000, 396)], foot: [10, 10], ambient: 45, rConv: 0.1 }, r = H.solveHeat(c, 12);
console.log(JSON.stringify([r.max[0], H.straightUp(c, 0, 50), r.balance]));""")
    assert ours == pytest.approx(exact, abs=1e-5) and abs(balance) < 1e-6


def test_heat_solver_against_a_published_spreading_formula():
    """S. Lee et al. 1995: 100 W into a 10 mm square on a 60 mm copper plate, 7.9 mm thick, 0.1 K/W to ambient."""
    import math
    k, t, a, b = 396.0, 7.9e-3, 10e-3 / math.sqrt(math.pi), 60e-3 / math.sqrt(math.pi)
    bi, e, tau = b / (0.1 * 0.0036) / k, a / b, t / b
    lam = math.pi + 1 / (math.sqrt(math.pi) * e)
    phi = (math.tanh(lam * tau) + lam / bi) / (1 + lam / bi * math.tanh(lam * tau))
    formula = 100 * (0.1 + (e * tau + (1 - e) * phi) / math.sqrt(math.pi) / (math.sqrt(math.pi) * k * a))
    ours = node("""const cu = Array.from({ length: 10 }, () => ({ name: "", um: 790, k: 396, w: 60, h: 60 }));
console.log(JSON.stringify(H.solveHeat({ layers: [{ name: "", um: 1, k: 1e4, p: 100, w: 10, h: 10 }, ...cu], foot: [10, 10], ambient: 0, rConv: 0.1 }, 16).max[0]));""")
    assert ours == pytest.approx(formula, rel=0.03)


def test_heat_solver_against_stored_hotspot(heat):
    """Two 50 W dies. HotSpot reads 3 to 6.5 C lower: it lumps the copper beyond the die into a few nodes. The step between the two 3D
    bonds, and the drop inside the stack, agree. Nothing here is tuned to match."""
    got = node("""console.log(JSON.stringify(Object.fromEntries(["side", "micro", "hybrid"].map((b) => { const p = H.referencePair(G.materials, G.coolers.reference, b, G.bond_um), r = H.solveHeat(p.c, 16); return [b, p.hot.map((z) => r.max[z])]; }))));""", **heat)
    assert heat["reference"] == {"side": 67.79, "micro": 91.37, "hybrid": 78.52}
    over = {b: got[b][0] - heat["reference"][b] for b in got}
    assert 2 < over["side"] < 3.5 and 5.5 < over["micro"] < 7 and 5.5 < over["hybrid"] < 7
    assert got["micro"][0] - got["hybrid"][0] == pytest.approx(91.37 - 78.52, abs=0.15)
    assert got["micro"][0] - got["micro"][1] == pytest.approx(91.37 - 76.28, abs=0.15)


def test_package_cases_keep_every_watt(heat):
    """The same 60 W die and two 25 W stacks in each package: all of it enters, and memory on the die is the hottest arrangement."""
    got = node("""const S = 29, d = { side: S, rest: 10, blocks: [{ x: -14, y: -12, w: 14, h: 20, p: 30 }, { x: 1, y: -12, w: 12, h: 24, p: 20 }], stackedW: 0, hbmOver: true }, out = {};
for (const [name, kind, over] of [["side", "side", true], ["micro", "micro", true], ["under", "micro", false], ["hybrid", "hybrid", true]]) {
  const hbm = kind === "micro" ? [{ x: -14.3, y: -5.5, w: 14.2, h: 11, p: 25 }, { x: 0.1, y: -5.5, w: 14.2, h: 11, p: 25 }] : [{ x: -14.3, y: -26.1, w: 14.2, h: 11, p: 25 }, { x: 0.1, y: -26.1, w: 14.2, h: 11, p: 25 }];
  const q = H.packageCase(G.materials, G.coolers.air, kind, { ...d, hbm, hbmOver: over }, G.bond_um), r = H.solveHeat(q.c, 16); out[name] = [r.watts, r.balance, r.max[q.logic]]; }
console.log(JSON.stringify(out));""", **heat)
    for watts, balance, _ in got.values():
        assert watts == pytest.approx(110, rel=5e-3) and abs(balance) < 1e-6
    assert got["micro"][2] > max(got["side"][2], got["under"][2], got["hybrid"][2])


def test_bond_pitch_hardly_changes_the_temperature(heat):
    """The materials file has 0.8 um pads at 4 um; the package bonds at 9 um."""
    import math
    m = heat["materials"]

    def k(share):
        return share * m["copper"] + (1 - share) * m["sio2"]
    assert k(math.pi / 4 * 0.2 ** 2) == pytest.approx(m["hybrid_bond"])
    ks = [m["hybrid_bond"], k(math.pi / 4 * (0.8 / 9) ** 2), k(0.569444 ** 2)]
    t = node("""console.log(JSON.stringify(G.ks.map((k) => H.solveHeat(H.referencePair(G.materials, G.coolers.reference, "hybrid", G.bond_um, k).c, 16).max[2])));""", ks=ks, **heat)
    assert t[1] - t[0] == pytest.approx(0.19, abs=0.03) and t[0] - t[2] == pytest.approx(0.07, abs=0.03)


def test_droop_against_the_repository(heat):
    from silicon.links import cell_ir_drop_closed_form
    g = heat["grid"]
    got = node("""console.log(JSON.stringify(Object.values(G.pads).map((p) => { const cell = p.checked.sites * p.pitch_um, j = p.checked.w_per_mm2 / G.vdd * 1e-6, pad = { shape: p.shape, um: p.pad_um, ohm: p.ohm }; return [H.droop(G.grid, pad, cell, j), H.droopMap(G.grid, pad, cell, j, 96).max]; })));""", **heat)
    for p, (hand, lattice) in zip(heat["pads"].values(), got):
        cell, j = p["checked"]["sites"] * p["pitch_um"], p["checked"]["w_per_mm2"] / heat["vdd"] * 1e-6
        assert hand == pytest.approx(cell_ir_drop_closed_form(g["rx"], g["ry"], cell, cell, p["shape"], p["pad_um"], j), rel=1e-5)
        assert lattice == pytest.approx(p["checked"]["grid_drop_v"], rel=0.10)
        assert hand < p["checked"]["grid_drop_v"]


def test_die_step_bus_and_edge():
    """51,232 wires at 0.8 um are wider than the die they start from, and the HBM edge follows from the lane density."""
    from vlsr.fabric_routes import controller_route
    from vlsr.stack.steps.die import data
    d = data()
    _, route = controller_route("bus", 840.0, 8, 0.3186743148502231, 5.221159974506055e12 * 2, 7.25)
    assert route["lane_pitch_um"] == d["bus"]["pitch_um"] and route["lane_count"] == 51232
    assert route["lane_count"] * route["lane_pitch_um"] / 1000 == pytest.approx(40.99, abs=0.01) and 840 ** 0.5 < 29
    assert d["hbm_gbps"] / 2986.6666666666665 == pytest.approx(5.4857, abs=1e-3)
    assert d["arrays"]["64x64"]["int8_share"] == pytest.approx(11.355 / (451.8836 / 8), rel=2e-3)


def test_published_figures_have_sources():
    from vlsr.stack.steps import array, die, heat as h
    for row in (*array.PUBLISHED, *die.PUBLISHED, *h.PUBLISHED):
        assert row["part"] and (len(row["source"]) > 40 or row["source"] == "The same paper, Table 1")
