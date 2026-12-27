"""Twice the partial-sum ports and nothing else, at 7 and at 5 nm (docs/results/ports_by_node.md).

    python repro/ports_by_node/run.py run       # about 10 minutes on 2 workers; resumes
    python repro/ports_by_node/run.py           # the tables, here and in the page, from points.json

7 nm on ASAP7 and 5 nm on ASAP5, open predictive kits. Two HBM4 stacks, wires counted from the stacks. Simulations; no chip exists. JOBS workers, 2 unless told."""
import importlib.util
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("edge_wires_run", ROOT / "repro/edge_wires/run.py")
edge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(edge)
DIES = {"7 nm, 202 mm2": ((14.2, 14.2), {}, (16, 20, 24, 28)), "7 nm, 840 mm2": ((26.0, 32.3), {}, (32, 48, 64, 96, 120)), "5 nm, 202 mm2": ((14.2, 14.2), dict(node=5, kit="asap5", sides=2), (32, 48, 64))}


def jobs():
    return [(name, a, ports, model) for name, (_, _, counts) in DIES.items() for model in edge.MODELS for a in counts for ports in (32, 64)]


def priced(knobs, outline, model):
    """``edge.node`` with each product planned with its activation function or apart, whichever is faster (vlsr/epilogue.py)."""
    def make():
        study = edge.load("split_by_node_run", ROOT / "repro/split_by_node/run.py")
        inner, five = study.design, knobs.get("node") == 5

        def design(**k):
            spec = inner(**k) if five else edge.with_edge(inner(**k), outline=outline)
            spec.setdefault("choices", {})["epilogue"] = "faster"
            return spec
        study.design = design
        return study.point((knobs, 201.64 if five else None, model))
    return edge.kept(["node", "epilogue faster", knobs, outline, model], make)


def one(job):
    name, arrays, ports, model = job
    outline, more, _ = DIES[name]
    try:
        r = priced(dict(arrays=arrays, ports=ports, load=8, lanes=1, **more), list(outline), model)
        return {"die": name, "arrays": arrays, "ports": ports, "model": model, **{k: r.get(k) for k in ("tokens_per_s", "mj_per_token", "used_mm2", "refused", "bound_ms")}}
    except Exception as error:            # a chip that does not fit is an answer
        return {"die": name, "arrays": arrays, "ports": ports, "model": model, "refused": f"{type(error).__name__}: {error}"[:200]}


def table(rows):
    """Each die's best plain chip, and the same chip with twice the ports. Last: the best of each."""
    out = ["| Die | Model | Arrays | 32 ports | 64 ports | Times as fast | Best of each |", "|---|---|---:|---:|---:|---:|---:|"]
    for name in DIES:
        for model, said in edge.MODELS.items():
            got = {(r["arrays"], r["ports"]): r["tokens_per_s"] for r in rows if (r["die"], r["model"]) == (name, model) and r.get("tokens_per_s")}
            best = max((a for a, p in got if p == 32), key=lambda a: got[a, 32])
            top = max((a for a, p in got if p == 64), key=lambda a: got[a, 64])
            same = got.get((best, 64))
            out.append(f"| {name} | {said} | {best} | {got[best, 32]:.0f} | " + (f"{same:.0f} | **{same / got[best, 32]:.2f}**" if same else "does not fit | ") + f" | {got[top, 64] / got[best, 32]:.2f} ({top} arrays) |")
    return "\n".join(out)


def halves(rows):
    """64 arrays with 32 ports each against 32 arrays with 64: the same number of ports, half of the multipliers."""
    out = ["| Die | Model | 64 arrays, 32 ports: tokens/s, mm2, mJ | 32 arrays, 64 ports | Speed | Logic area | Energy |", "|---|---|---:|---:|---:|---:|---:|"]
    for name in ("7 nm, 840 mm2", "5 nm, 202 mm2"):
        for model, said in edge.MODELS.items():
            x, y = (next(r for r in rows if (r["die"], r["model"], r["arrays"], r["ports"]) == (name, model, *k)) for k in ((64, 32), (32, 64)))
            told = [f"{r['tokens_per_s']:.0f}, {r['used_mm2']:.0f}, {r['mj_per_token']:.0f}" for r in (x, y)]
            out.append(f"| {name} | {said} | {told[0]} | {told[1]} | **{y['tokens_per_s'] / x['tokens_per_s']:.2f}** | {y['used_mm2'] / x['used_mm2']:.2f} | {y['mj_per_token'] / x['mj_per_token']:.2f} |")
    return "\n".join(out)


def pages(rows):
    import re
    page = ROOT / "docs/results/ports_by_node.md"
    if page.exists():
        text = page.read_text()
        for name, made in (("same", table(rows)), ("halves", halves(rows))):
            text = re.sub(rf"(<!-- table:{name} -->\n\n).*?(\n\n<!-- end -->)", lambda m: m[1] + made + m[2], text, flags=re.S)
        page.write_text(text)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        rows = []
        with ProcessPoolExecutor(int(os.environ.get("JOBS", 2))) as pool:
            for f in as_completed([pool.submit(one, j) for j in jobs()]):
                rows.append(f.result())
                print({k: v for k, v in rows[-1].items() if k != "bound_ms"}, flush=True)
        (HERE / "points.json").write_text(json.dumps(sorted(rows, key=lambda r: (r["die"], r["model"], r["arrays"], r["ports"])), indent=1) + "\n")
    kept = json.loads((HERE / "points.json").read_text())
    pages(kept)
    print(table(kept), halves(kept), sep="\n\n")
