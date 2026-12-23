"""Two results attacked with arithmetic on stored runs: one HBM stack for Qwen3-8B, and the torus against the switched rack.

usage: python repro/architecture_review/attacks.py        seconds (needs runs/ and rank_steps.json: points.py, rank_steps.py)"""
import json
import sys

from points import HERE, MODELS, REAL, ROOT, load

sys.path.insert(0, str(ROOT))
LANES, RATE = 27168, 1.127e12                            # the realistic chip's controller bus
PINS = 2.048e12                                          # one HBM4 stack


def terms(name):
    d = load(name)
    return d, [(o["time_s"], o["terms_s"]) for o in d["ops"]]


def step(ops, hbm=1.0, bus=1.0):
    """Step seconds with every HBM and bus time multiplied, by the maximum rule on each operation."""
    t = 0.0
    for time_s, row in ops:
        row = {k: v for k, v in row.items() if k != "memory_completion"}
        if not row:
            t += time_s
            continue
        new = {k: v * (hbm if k in ("memory:hbm", "link:hbm_attachment") else bus if k == "link:logic_controller_to_bank" else 1.0) for k, v in row.items()}
        t += time_s - max(row.values()) + max(new.values())
    return t


def refresh_gap(buffer, stacks, trfc=410e-9, trefi=3.9e-6, share=0.68):
    """Share of the time the bus stands still. A stack stops for tRFC every tREFI; two stacks take turns and cover for each other."""
    delivered = stacks * PINS * share / (1 - trfc / trefi)
    left = (stacks - 1) / stacks * delivered                 # what still arrives while one stack refreshes
    short = max(0.0, RATE - left) * trfc - buffer
    return max(0.0, short) / RATE / trefi * stacks


def one_stack():
    out = {}
    print("Qwen3-8B, tok/s and mJ a token")
    for chip in (REAL, "nw45_vlsr"):
        for b in (1, 16):
            two, one = load(f"{chip}:qwen3_8b:{b}"), load(f"{chip}+hbm1:qwen3_8b:{b}")
            r = {"two": [two["tokens_per_s"], 1e3 * two["energy_j_per_token"]], "one": [one["tokens_per_s"], 1e3 * one["energy_j_per_token"]]}
            out[f"{chip} b{b}"] = r
            print(f"  {chip:22s} {b:2d} users: two stacks {r['two'][0]:6.1f}, {r['two'][1]:6.1f}; one {r['one'][0]:6.1f}, {r['one'][1]:6.1f}  "
                  f"(speed {r['one'][0] / r['two'][0] - 1:+.1%}, energy {r['one'][1] / r['two'][1] - 1:+.1%})")
    print("\nWhat it takes to separate them on the realistic chip, 1 / 16 users")
    cases = [("as modelled: 128 requests queued, 0.68 of the pins", 1.0, 1.0), ("64 requests queued, 0.57", 0.68 / 0.57, 1.0), ("half reads, half writes at 64, 0.50", 0.68 / 0.50, 1.0),
             ("two stacks on two die edges, so the bus doubles", 1.0, 0.5)]
    for label, hbm, bus in cases:
        row = []
        for b in (1, 16):
            d2, two = terms(f"{REAL}:qwen3_8b:{b}")
            d1, one = terms(f"{REAL}+hbm1:qwen3_8b:{b}")
            row.append((step(one, hbm, 1.0) / step(two, hbm, bus) - 1))
        out[label] = row
        print(f"  {label:52s} one stack slower by {100 * row[0]:5.1f}% / {100 * row[1]:4.1f}%")
    for kib in (0, 256, 512):
        gaps = [refresh_gap(kib * 1024, n) for n in (1, 2)]
        out[f"refresh {kib} KiB"] = gaps
        print(f"  refresh gaps behind {kib:3d} KiB of buffer: the bus stands still {100 * gaps[0]:4.1f}% of the time with one stack, {100 * gaps[1]:4.1f}% with two that refresh in turn")
    weights, kv = 8.19e9, 36 * 2 * 8 * 128 * 2 * 4096
    for n in (1, 2):
        print(f"  {n} stack(s) hold {int((n * 48 * 2 ** 30 - weights) / kv)} users at 4,096 tokens in BF16")
    return out


def torus():
    from vlsr import accuracy, arch_scale, rack
    steps = json.loads((HERE / "rank_steps.json").read_text())
    shape = rack.model_shape(str(MODELS["qwen4"]), steps["1"].get("activation_format"))
    lanes_w_chip = {}
    rows = {}

    def price(topology, port, options):
        with accuracy.scope(options):
            r = arch_scale.scale(shape, steps["1"], 64, topology=topology, strategy="ep", algorithm="switch", port_fraction=port, latency="gb200", rank=steps["64"])
        e, n = r["energy_j_per_step"], r["rack_tokens_per_step"]
        part = lambda *ends: sum(v for k, v in e.items() if k.endswith(ends)) / n * 1e3
        return {"tok_s": r["tokens_per_s"], "mj": r["j_per_token"] * 1e3, "chips": part("chips_compute_j", "chips_waiting_j"), "switches": part("_switch_j"),
                "lanes": part("_lanes_idle_j", "_link_j"), "step_s": r["step_s"], "tokens": n}
    print("\nQwen4-35B-A3B, 64 realistic chips, expert parallel: mJ a token")
    for port in (1.0, 0.125):
        for name, topology, options in (("switched, 41 switches (derived)", "nvl72", {}), ("switched, 18 (published)", "nvl72", {"switch_chips": "published"}), ("torus 4x4x4", "torus3d:4x4x4", {})):
            r = rows[name, port] = price(topology, port, options)
            print(f"  port {port:<5} {name:32s} {r['tok_s']:8,.0f} tok/s  {r['mj']:6.1f}: chips {r['chips']:.1f}, switches {r['switches']:.1f}, lanes {r['lanes']:.1f}")
    # The two sides are priced from different kinds of evidence. Make them the same, both ways.
    print("\nThe same evidence on both sides")
    switch_w = 747 * 128 / 256
    for port in (1.0, 0.125):
        sw, to = rows["switched, 18 (published)", port], rows["torus 4x4x4", port]
        per_w = to["step_s"] / to["tokens"] * 1e3                         # mJ a token for each watt of rack
        lanes_w = to["lanes"] / per_w / 64                                # watts of one chip's lanes, circuit figure
        # (1) circuits: a switch is its lanes at the figure the chips' lanes use. 18 switches carry the chips' 72 x port lanes back.
        circuits = sw["chips"] + 2 * sw["lanes"]
        # (2) products: a torus chip also routes. Its router passes the chip's whole port, 0.9 TB/s each way at full port, against the switch's 1.6.
        core = switch_w - 128 / 72 * lanes_w / port                       # a switch without its own lanes
        router_w = core * 0.9 * port / 1.6
        product = to["mj"] + 64 * router_w * per_w
        rows["same evidence", port] = {"circuits": circuits, "torus": to["mj"], "switched": sw["mj"], "torus_with_router": product, "router_w": router_w}
        print(f"  port {port:<5} as published here: switched {sw['mj']:.0f}, torus {to['mj']:.0f} ({sw['mj'] / to['mj']:.1f} times)")
        print(f"             both from circuits (a switch is its lanes): {circuits:.0f} and {to['mj']:.0f} ({circuits / to['mj']:.2f} times)")
        print(f"             both from products (a router is {0.9 * port / 1.6:.2f} of a switch's core, {router_w:.0f} W a chip): {sw['mj']:.0f} and {product:.0f} ({sw['mj'] / product:.2f} times)")
    return {f"{a} {b}": v for (a, b), v in rows.items()}


if __name__ == "__main__":
    out = {"one_stack": one_stack(), "torus": torus()}
    (HERE / "attacks.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
