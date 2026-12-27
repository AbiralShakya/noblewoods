"""Is another 4 MiB of SRAM worth more than another matrix array? A machine of nobody's: every number below is INVENTED, to be replaced by yours.

    python examples/experiments/phone_sram_or_array.py          a minute or two the first time
"""
import vlsr
from vlsr.study import run_all
from vlsr.study_machine import tables

SAID = {"source": "invented for this example", "kind": "estimate"}
RATE = {**dict.fromkeys(("fma", "add", "mul", "compare", "max", "reduce", "convert"), 1), "rotate": 0.5, "div": 0.25, "exp": 0.25, "rsqrt": 0.25}
PJ = {"fma": 0.9, "add": 0.5, "mul": 0.7, "compare": 0.3, "max": 0.3, "reduce": 0.5, "convert": 0.2, "rotate": 1.6, "div": 4.0, "exp": 5.0, "rsqrt": 4.0}
PHONE = tables("phone", die={"name": "NPU", "area_mm2": 8.0, "other_mm2": 1.5, "clock_ghz": 1.0, **SAID},
               array={"name": "128x128", "count": 1, "rows": 128, "columns": 128, "load_rows": 16, "area_mm2": 1.3, "mac_pj": 0.12, "load_pj": 0.01, "clock_pj": 250, "leakage_w": 0.02, **SAID},
               lanes={"name": "FP32 lanes", "count": 128, "area_mm2": 0.004, "clock_pj": 0.3, "leakage_w": 5e-5, "rate": RATE, "pj": PJ, **SAID},
               sram={"name": "64 KiB, one port", "size": "4MiB", "macros_a_clock": 64, "wire_pj": 0.03, "wire_ns": 0.2, "capacity": "64KiB", "ports": 1, "word_bits": 128, "area_mm2": 0.0203, "read_pj": 3.0, "write_pj": 3.4,
                     "access_ns": 0.7, "cycle_ns": 1.0, "leakage_w": 6e-5, **SAID},
               memory={"name": "LPDDR5X-8533, 64 bits", "capacity": "16GiB", "bytes_per_s": 68.3e9, "read_pj_bit": 4.5, "write_pj_bit": 4.5, "latency_ns": 100, "standby_w": 0.03, "streaming": 0.85, "random": 0.4, "granule": 64, **SAID})


# 7.2 of 8 mm2. Added after the first run: one array already keeps all 64 macros busy with partial sums, so a second one needs the new macros' ports and not their room.
BOTH = {"arrays": 2, "shared_sram.size": "8MiB", "shared_sram.ports": 128}


def pair(model, work, context):
    base = vlsr.study(PHONE, model, users=1, context=context, work=work).replace("mapper", "analytic")         # AccelForge takes minutes for a long prompt
    return base, base.change(chip={"shared_sram.size": "8MiB"}), base.change(chip={"arrays": 2}), base.change(chip=BOTH)


def main():
    points = [(m, *w) for m in ("qwen3_5_2b", "llama3_2_1b", "llama3_1_8b") for w in (("generate", 512), ("generate", 4096), ("prompt", 512), ("prompt", 4096))]
    run_all([s for p in points for s in pair(*p)])              # side by side; what follows reads them
    print(f"{'':28s}{'base, tokens/s':>16s}{'+4 MiB':>8s}{'+array':>8s}{'+both':>8s}   tensors that move in, and traffic saved")
    for model, work, context in points:
        base, sram, array, both = pair(model, work, context)
        why, now = sram.why(base), base.run().tokens_per_s
        saved = sum(o.off_chip_before - o.off_chip_after for o in why.off_chip) / 1e6
        print(f"{model:12s}{work:9s}{context:6,d} {now:16.1f}{sram.run().tokens_per_s / now:8.3f}{array.run().tokens_per_s / now:8.3f}{both.run().tokens_per_s / now:8.3f}   {', '.join(c.tensor for c in why.crossed[:3]) or 'none'}; {saved:,.1f} MB a step")
    base, sram, _, _ = pair("qwen3_5_2b", "generate", 512)
    print("", sram.against(base), sram.why(base), sep="\n\n")
    prompt, _, _, both = pair("llama3_1_8b", "prompt", 4096)
    print("", "Where both together stop paying for a prompt:", both.turns_at("context", prompt, between=(16, 4096)), "Where 4 MiB start to pay for generation:", sram.turns_at("users", base, between=(1, 64)), sep="\n")


if __name__ == "__main__":
    main()
