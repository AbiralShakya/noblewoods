"""What each ideal assumption is worth on one chip and step: every correction on, then one off at a time. docs/IDEAL.md.

usage: python repro/ideal_ablation.py [--model qwen3_0p6b] [--phase decode --batch 16] [--workers 4]     (10 to 20 s a row)
       [--only sram_bitline=sensed,sram_leakage=high_threshold]     these rows alone, a name to leave out or a choice to put in its place"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import yaml


def price(job):
    model, phase, batch, off = job
    import vlsr.asserted
    from vlsr import accuracy, bundled
    from vlsr.roofline import roofline_report
    vlsr.asserted.sensitivities = lambda *a, **k: {}
    with open(bundled.chip("nw45_vlsr_realistic")) as handle:
        chip = yaml.safe_load(handle)
    options = accuracy.corrected(45)
    if off == "every correction":
        options = {}
    elif off == "HBM4 timing from Ramulator":
        chip["memory"]["hbm"].pop("timing")
    elif off == "random HBM data":
        options["hbm_data"] = "zeros"
    elif "=" in off:                                       # another choice instead
        options.update([off.split("=")])
    elif off in options:
        options.pop(off)
        if off == "expert_weights":                        # the refresh gap is measured behind its buffer, so both go
            options.pop("hbm_refresh_gap")
    chip.update(chip="ablation", accuracy=options)
    if off != "separate sums":
        chip["compute"]["arrays"]["sums_per_block"] = "best"
    s = roofline_report(bundled.model(model), chip, phase=phase, batch=batch, context=4096)["summary"]
    return off, s["tokens_per_s"], s["j_per_token"]


if __name__ == "__main__":
    from vlsr import accuracy
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3_0p6b")
    p.add_argument("--phase", default="decode")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--only")
    a = p.parse_args()
    rows = ["nothing", *(a.only.split(",") if a.only else ("every correction", "separate sums", "HBM4 timing from Ramulator", "random HBM data", *accuracy.corrected(45)))]
    with ProcessPoolExecutor(a.workers) as pool:
        found = list(pool.map(price, [(a.model, a.phase, a.batch, off) for off in rows]))
    _, speed, energy = found[0]
    print(f"{a.model}, {a.phase}, batch {a.batch}, 4,096 tokens: {speed:.1f} tokens/s, {energy * 1e3:.2f} mJ a token with every correction")
    for off, s, e in found:
        print(f"  {'with   ' if '=' in off else 'without'} {off:32s} speed x {s / speed:.3f}   energy x {e / energy:.3f}")
