"""Useful tokens a kilowatt: four chips, four ways to spread Qwen4-35B-A3B, one mix of requests and its limits (docs/experiments/megawatt.md). Every number is an estimate.
    python repro/megawatt/megawatt.py          # the table and the sweeps, two minutes on 16 cores"""
import functools
import importlib.util
import json
import multiprocessing
from pathlib import Path

from vlsr import estimate, rack
from vlsr.traffic import Server, draw, measure
from vlsr.traffic_prices import Steps
from workloads.expert_routing import busiest_rank

ROOT, MODEL, NEW = Path(__file__).resolve().parents[2], "qwen4_35b_a3b", 300.8          # NEW: tokens of an answer, the mean of MIX
_spec = importlib.util.spec_from_file_location("scale_splits", ROOT / "repro/split_by_scale/scale_splits.py")
scale = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scale)
MIX = [(512, 256)] * 12 + [(1024, 512)] * 5 + [(4096, 128)] * 3          # repro/chip_choice/run.py: assumed, not a trace
CHIPS, WAYS = ("A", "D", "E", "11 of 128x64"), {"alone": (None, 1), "tp 8": ("tp", 8), "apart, alone": (None, 1), "apart, ep 64": ("ep", 64)}


def step(name, split, chips, phase, users, context, busiest=False):
    scale.area.set_buffer(scale.SPLITS[name])
    spec = scale.area.chip(scale.SPLITS[name])
    spec["accuracy"].update({"expert_tokens": "busiest_rank"} if busiest else {})
    with scale.area.arrays_at(1):
        return estimate.estimate(spec, MODEL, phase, users, context, split=split, chips=chips, network="gb200_ring")


@functools.lru_cache(None)
def steps(name, split, chips, late=0.0, busiest=False):
    """The step table of one server and its idle watts. ``late``: seconds added to every step, such as a slower network. A rack only generates here."""
    price = lambda *point: (lambda r: (r["step_s"] + late, r["energy_j"] + late * r["standing_w"]))(step(name, split, chips, *point, busiest))
    many = chips if split == "ep" else 1
    decode = {(b * many, c): price("decode", b, c) for b in (1, 4, 16, 32, 64) + (128, 256) * (split == "tp") for c in (256, 4096)}
    decode.update({(1, c): decode[many, c] for c in (256, 4096)})
    return Steps(decode, {1: decode[1, 256], **({n: price("prompt", 1, n) for n in (128, 512, 2048, 4096)} if many == 1 else {128: decode[1, 256]})}), step(name, split, chips, "decode", 1, 256)["standing_w"]


def side(table, idle, slots, first, share=0.99, load=1.0, at=None, reads=True, writes=True):
    """(requests a second, watts) of one server at ``load`` times the highest rate at which ``share`` of the requests meet the limits, or ``at`` a rate."""
    def seen(rate):
        arrive, prompt, output = draw(MIX, max(1500, int(200 * rate)), 0)
        return measure((arrive, prompt, output if writes else [1] * len(output)), rate, table, Server(slots=slots, tokens=512 if writes else 4096, idle_w=idle, ahead=True, receives=not reads), limit={"first_token_s": first, "per_token_s": 0.2})
    low, high = at or 0.02, at or 0.04
    while not at and seen(high)["met"] >= share:
        low, high = high, 2 * high
    while high / low > 1.02:
        low, high = ((low * high) ** 0.5, high) if seen((low * high) ** 0.5)["met"] >= share else (low, (low * high) ** 0.5)
    got = seen(load * low)
    return load * low, got["j_per_token"] * got["tokens_per_s"]


def facility(name, way, load=1.0, at=None, **how):
    """One server and what it needs: useful tokens a second, chips, watts of the chips, watts of the switches at an eighth of the full port."""
    split, chips = WAYS[way]
    level, slots = rack.levels("nvl72", chips, 1 / 8)[0], {None: 64, "tp": 256, "ep": 64 * chips}[split]
    wires = level.switches * level.switch_w + level.lanes_idle_w(0) if chips > 1 else 0.0
    if not way.startswith("apart"):
        rate, watts = side(*steps(name, split, chips, **how), slots, 10, load=load, at=at)
        return rate * NEW, chips, watts, wires
    rate, watts = side(*steps(name, split, chips, **how), slots, 1, 0.995, load, reads=False)          # 9 s to read and 1 s to find a place: each side may lose half of the 1%
    each, reading = side(*steps(name, None, 1), 64, 9, 0.995, load, writes=False)
    return rate * NEW, chips + rate / each, watts + reading * rate / each, wires


def main():
    picks = json.loads((ROOT / "repro/expert_tokens/picks.json").read_text())
    peak = [busiest_rank(tuple(x / picks["tokens"] for x in row), 8, 2048, 64)["assignments"] / 256 for row in picks["picks_by_layer_and_expert"].values()]
    more = lambda n: (sum(peak) / len(peak) - 1) * sum(o["time_s"] for o in step(n, "ep", 64, "decode", 32, 2048)["ops"] if o["kind"] == "expert")
    jobs = {(n, w, f"load {q}"): (n, w, q) for n in CHIPS for w in WAYS for q in (1.0, 0.25)} | {(n, "alone", f"{r} requests/s"): (n, "alone", 1.0, r) for n in CHIPS[:3] for r in (0.02, 0.05, 0.1, 0.15, 0.2)}
    named = {("E", "apart, ep 64", f"{ms} ms later"): {"late": ms / 1e3} for ms in (-0.46, 5, 10, 28)} | {(n, "apart, ep 64", "busiest, even"): {"busiest": True} for n in CHIPS} | {(n, "apart, ep 64", "busiest, measured"): {"late": more(n)} for n in CHIPS}
    with multiprocessing.get_context("fork").Pool() as pool:
        for k, job in [(k, pool.apply_async(facility, j)) for k, j in jobs.items()] + [(k, pool.apply_async(facility, k[:2], how)) for k, how in named.items()]:
            tokens, chips, watts, wires = job.get()
            print(f"{' | '.join(k):46s} {tokens / chips:6.1f} tokens/s and {watts / chips:5.1f} + {wires / chips:4.1f} W a chip; tokens/s a kW: {1e3 * tokens / (watts + wires):5.0f}, without switches {1e3 * tokens / watts:5.0f}, 50 W of host a chip {1e3 * tokens / (watts + wires + 50 * chips):5.0f}", flush=True)
    print("busiest of 64 chips over the mean, measured routing, 32 users a chip:", round(sum(peak) / len(peak), 2))


if __name__ == "__main__":
    main()
