"""Two chips of the same area. One moves its partial sums twice as fast. How much faster does it write tokens?

    python examples/partial_sums.py                  # three models, 16 users
    python examples/partial_sums.py --users 1        # where it is worth nothing

Both have eleven 64x64 arrays, 2 MiB of shared SRAM and the vector lanes of our published chip: 835 mm2 at 45 nm, INT8 weights, 4,096 tokens of context.
A 64x64 array finishes 64 sums a clock. Each has 4 bytes, and is read, added to and written back. A port moves 8 bytes a clock, so with 32 ports an array the tile takes twice as long to move its sums as to multiply.
First the equation, by hand, for one tile; then the whole step, by the engine. Simulations: nobody has built either chip. docs/results/fair_baseline.md
That page also tries the recurrent state of Qwen4-35B-A3B in HBM and keeps the faster, 371.9 and 431.1 tokens/s there. About five minutes; --model qwen3_8b takes one.
"""
import argparse

import vlsr

CHIP = {"arrays": 11, "array.ports": 32, "local_sram.size": "2816KiB", "shared_sram.size": "2MiB"}
MODELS = {"qwen4_35b_a3b": "Qwen4-35B-A3B", "qwen3_8b": "Qwen3-8B", "muse_glimmer_30b": "Muse Glimmer 30B"}


def tile(vectors, ports, rows=64, columns=64, loaded=8):
    """Clocks for one tile of a dense product: the slowest of the multipliers, the weight loader and the partial sums (4 bytes read and 4 written each, 8 bytes a port)."""
    return max(vectors, rows / loaded, 8 * columns * vectors / (8 * ports))


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--users", type=int, default=16)
    ask.add_argument("--model", action="append", choices=MODELS)
    ask.add_argument("--fused", action="store_true", help="keep each product in one kernel with its activation function: a slower plan for the chip with 32 ports, and a larger gain")
    a = ask.parse_args()
    before, after = tile(a.users, 32), tile(a.users, 64)
    print(f"One tile of a dense product, {a.users} users, by hand: {before:g} clocks with 32 ports, {after:g} with 64. At most {before / after:.2f} times as fast.\n")
    print(f"{'The whole step, simulated':28s}{'32 ports':>12s}{'64 ports':>12s}{'times':>8s}")
    for model in a.model or MODELS:
        plain = vlsr.study("nw45_vlsr_realistic", model, users=a.users, context=4096).change(chip={**CHIP, "plan.epilogue": "fused" if a.fused else "faster"})
        x, y = plain.run(), plain.change(chip={"array.ports": 64}).run()
        print(f"{MODELS[model]:28s}{x.tokens_per_s:12.1f}{y.tokens_per_s:12.1f}{y.tokens_per_s / x.tokens_per_s:8.2f}   tokens/s, on {x.used_mm2:.0f} and {y.used_mm2:.0f} mm2", flush=True)


if __name__ == "__main__":
    main()
