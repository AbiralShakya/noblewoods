"""The workbench's answers as fixed rows, for tests of the front end and for work on it without the engine. Never installed and never served by ``vlsr ui``.

    python tests/workbench_stub.py --port 8123

It is the real app with four routes in front. Only the sum ports, the loader and the users move its numbers; the check numbers are those of docs/results/fixed_area.md
(all 512 ports on Qwen4-35B-A3B at 16 users: 305.6 -> 365.6 tokens/s)."""
import json
from pathlib import Path

KNOBS = [("circuit", "Circuit", [("mac_bf16.period", "BF16 multiply-add, shortest clock", "times ours", "factor", 1.0, {"min": 0.1, "max": 3.0, "step": 0.05, "help": "Shortest clock it works at, times ours."})]),
         ("array", "Array", [("array.count", "Arrays", "arrays", "number", 8, {"min": 1, "max": 32, "step": 1, "path": "compute.arrays.count", "help": "Matrix arrays on the die."}),
                             ("array.load_rows", "Weight rows loaded a clock", "rows", "choice", 8, {"choices": [1, 2, 4, 8, 16, 32], "path": "compute.arrays.weight_load.rows_per_cycle", "help": "How fast the next tile's weights go in."})]),
         ("lanes_memory", "Lanes and memory", [("local.ports", "Sum ports", "accesses of 8 bytes a clock", "number", 256, {"min": 32, "max": 2048, "step": 32, "help": "Partial sums the SRAM at the arrays reads or writes in a clock."})]),
         ("model", "Model", []), ("work", "Work", []), ("scale", "Scale", [])]


def knobs():
    return {"levels": [{"id": i, "name": n, "knobs": [{"id": k, "name": name, "unit": unit, "kind": kind, "value": value, **more} for k, name, unit, kind, value, more in rows]} for i, n, rows in KNOBS],
            "chips": [{"id": "nw45_vlsr_realistic", "name": "Eight 64x64 arrays, baseline"}, {"id": "nw45_vlsr3", "name": "Eight 64x64 arrays, best split"}], "can": ["compare", "order"], "models": [{"id": "qwen4_35b_a3b", "name": "Qwen4-35B-A3B"}, {"id": "qwen3_8b", "name": "Qwen3-8B"}]}


def answer(state, kind):
    s = state["set"]
    known = {k[0] for level in KNOBS for k in level[2]}
    if bad := [k for k in s if k not in known]:
        return {"ok": False, "reason": f"unknown setting {bad[0]}", "fix": [{"label": f"Remove {bad[0]}", "set": {bad[0]: None}}]}
    ports, load, count = s.get("local.ports", 256), s.get("array.load_rows", 8), s.get("array.count", 8)
    used = 821 + (count - 8) * 59 + (load - 8) * 2
    die = {"used_mm2": used, "of_mm2": 840, "parts": [{"name": "arrays", "mm2": 490 + (count - 8) * 59 + (load - 8) * 2}, {"name": "shared SRAM", "mm2": 196}, {"name": "lanes", "mm2": 68}, {"name": "HBM controllers", "mm2": 42}, {"name": "local SRAM", "mm2": 25}]}
    if used > 840:
        return {"ok": False, "reason": f"This design needs {used:.0f} mm2 and the die has 840", "fix": [{"label": "Arrays as it was", "set": {"array.count": None}}]}

    def terms(m, p, r):
        return {"tokens": m, "loader": 64 / r, "sum_ports": 8 * 64 * m * 8 / (8 * p), "bus": 8.0 if m > 2 else 6.0, "wait": 4.0}
    said = {"tokens": "tokens", "loader": "weight loader", "sum_ports": "sum ports", "bus": "bus", "wait": "wait for a sum"}

    def tile(name, title, m):
        a, b = terms(m, 256, 8), terms(m, ports, load)
        ra, rb = (sorted(x, key=x.get, reverse=True) for x in (a, b))
        return {"id": name, "level": "array", "name": title, "unit": "clocks", "better": "lower", "before": max(a.values()), "after": max(b.values()), "ratio": max(a.values()) / max(b.values()), "limit_before": said[ra[0]], "limit_after": said[rb[0]],
                "runner_up": said[rb[1]], "runner_up_ratio": b[rb[1]] / b[rb[0]], "kind": "estimate", "terms": b, "page": "array"}
    more, wide = ports > 256, load > 8

    def row(name, level, title, unit, better, before, after, limits=("", ""), k=kind, page=None):
        return {"id": name, "level": level, "name": title, "unit": unit, "better": better, "before": before, "after": after, "ratio": before / after if better == "lower" else after / before, "limit_before": limits[0], "limit_after": limits[1], "kind": k, "page": page}
    dense, att, exp = 6.7 if more else 12.3, 3.8 if more else 6.4, 14.0 if wide else 20.1
    speed = 365.6 if more and not wide else 305.6 if not more and not wide else 409.0 if more else 340.0
    if kind == "estimate":
        speed *= 1.08 if more else 1.0
    rows = [row("circuit.clock", "circuit", "Clock of the arrays", "ns", "lower", 6.02, 6.02, ("multiply-add", "multiply-add"), "estimate", "clock"), tile("tile.expert", "Tile of an expert", 2), tile("tile.dense", "Tile of a dense product", 16),
            row("layer.experts", "layer", "Experts", "ms a step", "lower", 20.1, exp, ("weight loader", "weight loader"), page="model"), row("layer.attention", "layer", "Attention", "ms a step", "lower", 6.4, att, ("sum ports", "tokens" if more else "sum ports"), page="model"),
            row("layer.dense", "layer", "Dense products", "ms a step", "lower", 12.3, dense, ("sum ports", "tokens" if more else "sum ports"), page="model"),
            row("chip.watts", "chip", "Power", "W", "lower", 57.1, 62.0 if more else 57.1), row("chip.mj_same_traffic", "chip", "Energy at the same traffic", "mJ a token", "lower", 186.8, 186.9 if more else 186.8), row("chip.mj_busy", "chip", "Energy, never idle", "mJ a token", "lower", 186.8, 170.0 if more else 186.8),
            row("chip.tokens_per_s", "chip", "Speed", "tokens/s", "higher", 305.6, speed, ("sum ports", "weight loader"), page="token"), row("step.decode", "step", "One token for every user", "ms", "lower", 1000 * 16 / 305.6, 1000 * 16 / speed, page="token"),
            row("scale.8", "scale", "8 chips, every matrix cut", "ms", "lower", 12.0, 10.9 if more else 12.0, ("network", "network"), "estimate", "parallel"), row("scale.64", "scale", "64 chips, every matrix cut", "ms", "lower", 9.0, 8.8 if more else 9.0, ("network", "network"), "estimate", "parallel")]
    for r, was in zip(rows[-2:], (2000.0, 7000.0)):
        r.update(tokens_per_s_before=was, tokens_per_s_after=was * {8: 1.1, 64: 1.02}[int(r["id"][6:])] if more else was, network_before=0.1, network_after=0.11)
    return {"ok": True, "kind": kind, "die": die, "rows": rows, "next": {"limit": "weight loader", "ratio": 1.12}, "lost": [{"from": "tile.dense", "to": "chip.tokens_per_s", "ratio": 0.6 if more else 1.0}, {"from": "chip.tokens_per_s", "to": "scale.64", "ratio": 0.85 if more else 1.0}],
            "cli": "vlsr follow --chip design.yaml --model qwen4_35b_a3b --phase generating --batch 16 --json"}


def spec(state):
    import yaml

    from vlsr.stack import opening_spec
    s = yaml.safe_load(opening_spec())
    if "array.load_rows" in state["set"]:
        s["compute"]["arrays"]["weight_load"]["rows_per_cycle"] = state["set"]["array.load_rows"]
    if state["set"].get("local.ports", 256) != 256:
        s["overrides"] = {"hardware.tiers.local.regions": 8, "hardware.tiers.local.active_banks_per_region": state["set"]["local.ports"] // 8}
    return yaml.safe_dump(s, sort_keys=False)


def app(wait=0.8, static=None):
    from fastapi import Request
    from fastapi.responses import JSONResponse, PlainTextResponse

    from vlsr import ui_server
    if static:
        ui_server.STATIC_DIR = Path(static)
    real = ui_server.create_app(hosted=False)

    @real.middleware("http")
    async def fixed(request: Request, call_next):
        import asyncio
        path = request.url.path
        if not path.startswith("/api/workbench/"):
            return await call_next(request)
        what = path.rsplit("/", 1)[1]
        if what == "knobs":
            return JSONResponse(knobs())
        if what == "order":
            return JSONResponse({"ok": True, "kind": "estimate", "order": [{"knob": "local.ports", "to": 512, "ratio": 1.2}, {"knob": "array.load_rows", "to": 16, "ratio": 1.12}, {"knob": "mac_bf16.period", "to": 0.7, "ratio": 1.03}, {"knob": "array.count", "to": 16, "ratio": None, "why": "needs 1293 mm2 of 840"}]})
        if what == "chipfile":
            return PlainTextResponse(spec(json.loads(request.query_params["state"])))
        state = (await request.json())["state"]
        if what == "run":
            await asyncio.sleep(wait)
        return JSONResponse(answer(state, "simulation" if what == "run" else "estimate"))
    return real


if __name__ == "__main__":
    import argparse

    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8123)
    p.add_argument("--static", help="a built front end in place of the installed one")
    a = p.parse_args()
    uvicorn.run(app(static=a.static), host="127.0.0.1", port=a.port, log_level="warning")
