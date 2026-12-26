"""The collectives, parallel and rack steps of the Circuits tab.

The page answers a slider with its own copy of the rack arithmetic (ui/src/stack/scenes/scale.ts) and draws schedules it
builds itself (schedule.ts). Both files are run here with Node and held to vlsr.rack, vlsr.arch_scale and the stored ASTRA-sim
runs. A schedule is also replayed by an event simulation written here, which knows nothing of how it was made."""
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from vlsr import arch_scale, rack
from vlsr.backends import astrasim
from vlsr.stack.steps import collectives, parallel
from vlsr.stack.steps import rack as rack_step

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "ui" / "src" / "stack" / "scenes"
STEPS = json.loads((ROOT / "data/rack/arch_scale_steps.json").read_text())
QWEN4 = str(ROOT / "examples/chips/qwen4_35b_a3b_config.json")
SHAPES = {"torus2d": "torus2d", "torus3d": "torus3d", "ring": "ring", "fully_connected": "full", "switch": "switch"}


def _node():
    node = shutil.which("node")
    if not node:
        return None
    version = subprocess.run([node, "--version"], capture_output=True, text=True).stdout
    major, minor = map(int, re.match(r"v(\d+)\.(\d+)", version).groups())
    return node if (major, minor) >= (22, 18) else None          # the first that reads TypeScript without a flag


NODE = _node()
needs_node = pytest.mark.skipif(NODE is None, reason="needs Node 22.18 or newer to read the page's TypeScript")


def page(module, body, payload):
    """Run ``body`` (JavaScript, with the module as M and the payload as q) and return what it returns."""
    code = (f"import * as M from {json.dumps((SCENES / module).as_uri())}; let t = ''; for await (const c of process.stdin) t += c;"
            f"const q = JSON.parse(t); console.log(JSON.stringify((() => {{ {body} }})()));")
    done = subprocess.run([NODE, "--input-type=module", "-e", code], input=json.dumps(payload), capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


@pytest.fixture(scope="module")
def constants():
    return json.loads(json.dumps(collectives.data()))


# ---------------------------------------------------------------- schedules

CASES = [(topo, n, coll, algo)
         for topo, algos in (("ring", ("both", "one")), ("torus2d", ("both", "one")), ("torus3d", ("both", "one")), ("mesh2d", ("both",)),
                             ("full", ("direct",)), ("switch", ("ring", "tree", "switch")))
         for n in (4, 8, 16, 32) if not (topo == "torus3d" and n < 8)
         for coll in ("all_gather", "reduce_scatter", "all_reduce", "all_to_all", "broadcast")
         for algo in (("direct",) if coll == "all_to_all" else ("both",) if coll == "broadcast" and topo in ("ring", "torus2d", "torus3d") else algos)
         if not (algo == "tree" and coll != "all_reduce")]


@pytest.fixture(scope="module")
def schedules():
    out = page("schedule.ts", "return q.map(([t, n, c, a]) => { const s = M.schedule(t, n, c, a); return { ...s, load: s.steps.reduce((x, p) => x + M.busiest(s, p), 0) / n }; });",
               CASES)
    return dict(zip(CASES, out))


def _replay(s):
    """Which chips' values end up in which block on which chip, move by move. Halves of a block are followed apart. The switch is
    chip n. Values are sets of sources, so one counted twice or missing shows."""
    n, coll = s["n"], s["coll"]
    hold = {}
    for c in range(n):
        for h in (1, 2):
            if coll in ("all_reduce", "reduce_scatter"):
                hold.update({(c, b, h): [c] for b in range(n)})
            elif coll == "all_gather":
                hold[c, c, h] = [c]
            elif coll == "all_to_all":
                hold.update({(c, c * n + d, h): [c] for d in range(n)})
            elif c == 0:
                hold.update({(0, b, h): [0] for b in range(n)})
    for step in s["steps"]:
        before = {k: list(v) for k, v in hold.items()}
        gone, got = set(), []
        for m in step["moves"]:
            for h in ((1, 2) if m["half"] == 0 else (m["half"],)):
                assert (m["s"], m["b"], h) in before, "a chip sent a block it did not have"
                got.append(((m["d"], m["b"], h), before[m["s"], m["b"], h]))
                if step["part"] in ("reduce", "exchange"):
                    gone.add((m["s"], m["b"], h))
        for k in gone:
            hold.pop(k)
        for k, value in got:
            hold[k] = hold.get(k, []) + value if step["part"] == "reduce" else value
    return hold


@needs_node
@pytest.mark.parametrize("case", CASES, ids=lambda c: "-".join(map(str, c)))
def test_every_schedule_ends_with_the_right_blocks(schedules, case):
    s, (_, n, coll, _) = schedules[case], case
    hold = _replay(s)
    everyone = list(range(n))
    for c in range(n):
        for h in (1, 2):
            if coll == "all_to_all":
                assert all(hold[c, src * n + c, h] == [src] for src in range(n))
            for b in range(n) if coll != "all_to_all" else ():
                if coll == "all_reduce" or (coll == "reduce_scatter" and b == c):
                    assert sorted(hold[c, b, h]) == everyone            # each chip's value once
                elif coll in ("all_gather", "broadcast"):
                    assert hold[c, b, h] == [b if coll == "all_gather" else 0]


@needs_node
def test_moves_use_only_links_that_exist(schedules):
    for (topo, n, _, _), s in schedules.items():
        if topo in ("switch", "full"):
            continue
        dims = s["dims"]

        def at(i):
            out = []
            for k in reversed(dims):
                out.append(i % k)
                i //= k
            return out[::-1]
        for step in s["steps"]:
            for m in step["moves"]:
                gaps = [(abs(a - b), k) for a, b, k in zip(at(m["s"]), at(m["d"]), dims) if a != b]
                assert len(gaps) == 1 and (gaps[0][0] == 1 or (topo != "mesh2d" and gaps[0][0] == gaps[0][1] - 1))


@needs_node
def test_schedule_load_is_the_closed_form(schedules):
    """Bytes on the busiest link, summed over the steps, against vlsr/backends/astrasim.py. Uneven sides leave a routed
    all-to-all up to 14% above its bound; everything else is exact."""
    for (topo, n, coll, algo), s in schedules.items():
        if topo == "switch" or coll == "broadcast":
            continue
        name = {v: k for k, v in SHAPES.items()}.get(topo, topo)
        both = algo == "both" and topo != "mesh2d"
        want = astrasim.alpha_beta_time(coll, 1.0, n, name, 1.0, 0.0, ring_directions=2 if both else 1)["bandwidth_s"]
        if coll == "all_to_all":
            assert want - 1e-9 <= s["load"] <= want + 4 / n
        else:
            assert s["load"] == pytest.approx(want, rel=1e-9), (topo, n, coll, algo)


@needs_node
def test_textbook_times_match_stored_astra_sim_runs():
    """ASTRA-sim 2.0's own times for 1 KiB to 1 GiB on 4 to 64 chips, against the page's formula."""
    sweep = json.loads((astrasim.DATA_DIR / "collectives_sweep.json").read_text())
    cols = sweep["runs"]["columns"]
    rows = [dict(zip(cols, r)) for r in sweep["runs"]["rows"]]
    rows = [r for r in rows if r["backend"] == "congestion_unaware" and r["topology"] != "switch" and 4 <= r["npus"] <= 64 and r["op"] != "all_to_all"
            and r["point"] in ("h100_nvlink4_nvswitch", "tpu_v5e_ici")]
    ask = [[SHAPES[r["topology"]], r["npus"], r["dims"], r["op"], "direct" if r["topology"] == "fully_connected" else "one", r["bytes"],
            sweep["param_points"][r["point"]]["bandwidth_bytes_per_s"], sweep["param_points"][r["point"]]["latency_s"]] for r in rows]
    ours = page("schedule.ts", "return q.map((a) => { const t = M.textbook(...a); return t.latency + t.bytes; });", ask)
    assert len(rows) > 1000
    assert max(abs(a / r["astrasim_s"] - 1) for a, r in zip(ours, rows)) < 1e-3


@needs_node
def test_scaling_book_formulas():
    """The book's AllGather V / W with W both directions of a link, AllReduce twice that, AllToAll a quarter, at many chips."""
    V, W = 1e9, 9e10
    got = page("schedule.ts", "return q.map((a) => M.textbook(...a).bytes);",
               [["ring", 512, [512], c, "both" if c != "all_to_all" else "direct", V, W / 2, 1e-6] for c in ("all_gather", "all_reduce", "all_to_all")])
    assert got[0] == pytest.approx(V / W, rel=0.003)
    assert got[1] == pytest.approx(2 * V / W, rel=0.003)
    # The book's V is the whole array over all chips; ours is one chip's buffer, so its V / (4 W) is n S / (4 W).
    assert got[2] == pytest.approx(512 * V / (4 * W), rel=0.003)


# ---------------------------------------------------------------- the engine's arithmetic on the page

@needs_node
def test_page_rack_is_the_engine_rack(constants):
    """Every strategy, network and size, serving: time, energy, power and efficiency equal vlsr.rack's to rounding."""
    shape = rack.model_shape(QWEN4, "int8")
    one = {**STEPS["qwen4"], "training": None, "memory": None}
    cases = [(n, topo, strat, algo, port)
             for n, topo in ((1, "nvl72"), (2, "nv4_a100"), (4, "nv4_a100"), (8, "dgx_h100_nvswitch"), (16, "dgx_h100_nvswitch"), (8, "nvl72"), (16, "nvl72"),
                             (64, "nvl72"), (72, "nvl72"), (144, "nvl72"), (576, "nvl72"))
             for strat in ("tp", "ep", "pp", "dp") for algo in ("ring", "tree", "switch") for port in (1, 0.125)
             if not (topo == "nv4_a100" and (algo == "switch" or port != 1))]
    want, ask = [], []
    for n, topo, strat, algo, port in cases:
        try:
            want.append(rack.rack(shape, one, n, topo, strat, algo, port))
        except ValueError:
            want.append(None)
        ask.append([n, strat, algo, {"topology": topo, "port": port}])
    got = page("scale.ts", "return q.ask.map(([n, s, a, net]) => M.refusal(q.shape, s, n) ? null : M.rackStep(q.K, q.shape, q.one, n, s, a, net, 1));",
               {"K": constants, "ask": ask, "shape": _shape(shape), "one": _chip(one)})
    assert sum(w is not None for w in want) > 100
    for w, g, case in zip(want, got, cases):
        assert (w is None) == (g is None), case
        if w is None:
            continue
        for ours, theirs in (("compute", "compute_s"), ("comm", "comm_s"), ("step", "step_s"), ("tokens_per_s", "tokens_per_s"),
                             ("efficiency", "scaling_efficiency"), ("j_per_token", "j_per_token"), ("watts", "rack_power_w"), ("tok_s_mw", "tokens_per_s_per_mw")):
            assert g[ours] == pytest.approx(w[theirs], rel=1e-9), (case, ours)
        assert g["energy"]["Switches"] == pytest.approx(sum(v["switch_j"] for v in w["levels"].values()), rel=1e-9), case


@needs_node
def test_page_reads_the_chip_files_network_options(constants):
    """ui/src/stack/scenes/scale.ts networkOf against vlsr/rack.py under each option of accuracy.NETWORK."""
    from vlsr import accuracy
    shape, one = rack.model_shape(QWEN4, "int8"), STEPS["qwen4"]
    asked = [{"switch_chips": "published"}, {"copper_loss": "by_length"}, {"switch_chips": "published", "copper_loss": "by_length"}, {"nvlink5_latency": "fitted"},
             {"optics": "measured_ring"}, {"optics": "modulation_amplitude", "copper_loss": "by_length", "switch_chips": "published", "nvlink5_latency": "fitted"}]
    cases = [(n, s, a, port) for n in (8, 64, 576) for s in ("ep", "dp", "tp") for a in ("ring", "switch") for port in (1, 0.125) if not (s == "tp" and n > 8) and not (s == "ep" and n > 256)]
    got = page("scale.ts", "return q.asked.map((o) => { const K = M.networkOf({ all: { collectives: q.K }, get: (p, d) => (p === 'accuracy' ? o : d) }); return q.ask.map(([n, s, a, port]) => { const r = M.rackStep(K, q.shape, q.one, n, s, a, { topology: 'nvl72', port }, 1); return [r.step, r.j_per_token, r.watts, r.levels[0].switches]; }); });",
               {"K": constants, "asked": asked, "ask": cases, "shape": _shape(shape), "one": _chip(one)})
    for options, rows in zip(asked, got):
        with accuracy.scope(options):
            for (n, s, a, port), g in zip(cases, rows):
                w = rack.rack(shape, one, n, "nvl72", s, a, port)
                assert g == pytest.approx([w["step_s"], w["j_per_token"], w["rack_power_w"], w["network"]["nvl72"]["switches"]], rel=1e-9), (options, n, s, a, port)


def _shape(s):
    return {**{k: s[k] for k in ("hidden", "layers", "moe_runs", "experts", "top_k", "heads", "kv_heads")}, "runs": len(s["schedule"]), "hop_vectors": list(s["hop_vectors"])}


def _chip(one):
    return {"step": one["step_s"], "tokens": one["tokens_per_step"], "energy": one["energy_j_per_step"], "static_w": one["static_w"], "phase": "decode"}


@needs_node
def test_page_uses_the_published_times_as_arch_scale_does(constants):
    shape, one = rack.model_shape(QWEN4, "int8"), STEPS["qwen4"]
    cases = [(n, s, a) for n in (2, 8, 16, 64) for s in ("tp", "ep", "pp") for a in ("ring", "tree", "switch") if not (s in ("tp", "pp") and n == 64)]
    got = page("scale.ts", "return q.ask.map(([n, s, a]) => M.rackStep(q.K, q.shape, q.one, n, s, a, { topology: 'nvl72', latency: 'gb200' }, 1).step);",
               {"K": constants, "ask": cases, "shape": _shape(shape), "one": _chip(one)})
    for (n, s, a), step in zip(cases, got):
        assert step == pytest.approx(arch_scale.scale(shape, one, n, strategy=s, algorithm=a, latency="gb200")["step_s"], rel=1e-9), (n, s, a)


@needs_node
def test_training_passes_match_the_engine(constants):
    """The backward pass sums gradients (data parallel) and the pipeline fills and drains."""
    shape, size = rack.model_shape(str(ROOT / parallel._config("data/models/llama3_1_8b")), "int8"), 3.2e10
    one = {**STEPS["qwen4"], "phase": "train_bwd", "memory": None, "training": {"gradient_bytes": size, "passes": {}}}
    cases = [(8, "dp", size), (8, "tp", 0), (8, "pp", 0)]
    got = page("scale.ts", "return q.ask.map(([n, s, grad]) => M.rackStep(q.K, q.shape, q.one, n, s, 'ring', { topology: 'nvl72' }, 1, grad));",
               {"K": constants, "ask": cases, "shape": _shape(shape), "one": {**_chip(one), "phase": "train_bwd"}})
    for (n, s, _), g in zip(cases, got):
        w = rack.rack(shape, one, n, "nvl72", s, "ring")
        assert (g["step"], g["bubble"], g["comm"]) == pytest.approx((w["step_s"], w["bubble_s"], w["comm_s"]), rel=1e-9), s


@needs_node
def test_refusals_match_the_engine():
    for path in ("data/models/qwen3_5_2b", "data/models/mixtral_8x7b", "data/models/smollm2_135m"):
        shape = rack.model_shape(parallel._config(path), "int8")
        ns = list(range(1, 70))
        got = page("scale.ts", "return q.ns.map((n) => ['tp', 'ep', 'pp'].map((s) => M.refusal(q.shape, s, n) !== null));", {"ns": ns, "shape": _shape(shape)})
        for n, row in zip(ns, got):
            for s, refused in zip(("tp", "ep", "pp"), row):
                try:
                    rack.traffic(shape, s, n, 16)
                    assert not refused, (path, s, n)
                except ValueError:
                    assert refused, (path, s, n)


@needs_node
def test_crossover_and_its_short_form():
    """N* = sqrt(C / (L a1)) when no work repeats and the fixed part is small; vlsr.arch_scale.crossover otherwise."""
    cases = [(0.0221, 0.0, 72, 0.0, 6.76e-6), (0.0221, 0.066, 72, 6.94e-6, 6.76e-6), (0.0256, 0.19, 80, 13.7e-6, 0.0), (0.0256, 0.0, 80, 13.7e-6, 0.0)]
    got = page("scale.ts", "return q.map((a) => M.crossover(...a));", cases)
    for case, n in zip(cases, got):
        want = arch_scale.crossover(*case)
        assert (n is None) == (want is None) and (n is None or n == pytest.approx(want, rel=1e-12))
    C, _, L, _, a1 = cases[0]
    assert got[0] == pytest.approx(math.sqrt(C / (L * a1)), rel=0.08)


def test_known_gap_between_ideal_and_simulated_split():
    """docs/results/link_physics.md, section 3: on the realistic chip Qwen4 on 16 chips is at 75% with an ideal split, 23 to 25% when each chip's share is simulated."""
    d = parallel.data()
    assert d["simulated_at"]["chip"].endswith("nw45_vlsr_realistic.yaml") and d["simulated_at"]["command"] and d["simulated_at"]["date"]
    assert d["ranks"]["qwen3_8b"]["one"] == pytest.approx(0.06131, abs=1e-5) and set(d["ranks"]["qwen3_8b"]["tp"]) == {2, 4, 8, 16, 32}
    rows = [r for r in d["simulated"] if (r["model"], r["strategy"], r["gpus"]) == ("qwen4_35b_a3b", "tp", 16)]
    eff = {(r["compute"], r["latency"]): round(100 * r["scaling_efficiency"]) for r in rows}
    assert eff == {("ideal", "a100"): 75, ("rank graph", "a100"): 23, ("rank graph", "gb200"): 25}


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen4_35b_a3b"])
def test_the_rack_and_the_bundle_start_from_one_chip(model):
    """An efficiency divides by the one-chip step. On 26 December an old 51.03 ms stood beside a new 52.35, and the same case read 132% and 135%."""
    held = json.loads((ROOT / f"bundles/nw45_vlsr_realistic.{model}.b16/bundle.json").read_text())
    step = next(q["value"] for q in held["quantities"] if q["quantity"] == "step_time_s")
    assert parallel.data()["ranks"][model]["one"] == pytest.approx(step, rel=1e-9)


# ---------------------------------------------------------------- published figures

def test_fitted_ring_is_slower_than_the_published_gb200_ring(constants):
    """64 KiB ring all-reduce on 2 to 64 chips: ours over the paper's, as arch_scale.md states (2.3 to 2.5)."""
    level = rack.levels("nvl72", 64)[0]
    for n in (2, 4, 8, 16, 32, 64):
        ratio = rack.flat("all_reduce", 65536, n, level)["seconds"] / arch_scale.published_seconds("all_reduce", 65536, n, "ring")
        assert 2.2 < ratio < 2.5


def test_rack_drawing_adds_up():
    d = rack_step.data()
    trays = {}
    for kind, count in d["order"]:
        trays[kind] = trays.get(kind, 0) + count
    assert (trays["compute"], trays["switch"], trays["compute"] * d["chips_per_tray"]) == (18, 9, 72)
    assert sum(c for _, c in d["order"]) * d["unit_mm"] < d["outline_mm"]["height"]
    # The page's "0.80 m" longest run: the outermost compute tray to the farthest switch tray, within copper's reach.
    kinds = [k for k, count in d["order"] for _ in range(count)]
    far = max(abs(i - j) for i, a in enumerate(kinds) for j, b in enumerate(kinds) if a == "compute" and b == "switch")
    assert far * d["unit_mm"] / 1000 == pytest.approx(0.80, abs=0.005)
    assert 0.80 < rack.copper_reach_m()[0] < 2.0
    # A 1,152-chip fabric at the least switches, beside the published 64 leaf and 48 spine.
    out = rack.levels("nvl72", d["superpod"]["gpus"])[1]
    assert out.switches == 36 + 18
    # The published 18 chips carry the domain's bandwidth; the engine counts 41 smaller ones for the same bytes.
    ours = rack.levels("nvl72", 72)[0]
    assert ours.switches == 41
    assert d["published_switch_chips"] * d["published_switch_bytes_per_s"] == pytest.approx(ours.gpus * 2 * ours.bytes_per_s, rel=1e-9)


@pytest.mark.parametrize("module", [collectives, parallel, rack_step])
def test_every_published_figure_has_its_words_and_source(module):
    for row in module.PUBLISHED:
        assert row["what"] and row["value"] and row["quote"] and row["source"] and row["url"].startswith("http")
