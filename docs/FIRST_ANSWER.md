# First answer: `vlsr run MODEL.json CHIP.yaml`

    pip install .                       # from this checkout (Python 3.10 to 3.13)
    vlsr run examples/chips/qwen4_35b_a3b_config.json examples/chips/nw45_final_fast.yaml --batch 1,16 --context 8192

`nw45_final_fast.yaml` holds every die at 25 °C and needs no extra tools. Specs without a `thermal:` line, such as
`nw45_final.yaml`, need HotSpot ([quickstart](QUICKSTART.md#2-fast-mode-or-full-physics)).

## Output

The command prints a design card, and writes `card.json`, `grid.json` and `regime_map.png` to `--out` (default
`results/<chip>_<model>`). For each requested point, the card gives:
* tok/s and J/token;
* where a token's energy goes;
* what limits it;
* what to change, with the predicted gains;
* flip points, for the 45 nm design family (they need stored per-op ledgers that are not in this repository; without
  them the card says `ppa_optimizer unavailable`);
* how to confirm the result;
* the model's stated error.

## How it is fast

1. **Anchors.** Five full-simulator runs per (chip, model), at batch × context: 1 × 1k, 1 × 128k, 16 × 128k, 256 × 1k
   and 16 × 8k. They are cached under `$VLSR_CACHE` (default `~/.cache/vlsr/anchors`), keyed by the chip
   spec's hash and the model file's hash. Change the spec and they re-run; otherwise they are reused.
2. **Re-timing.** Each op type's time and each energy component is fitted over the anchors, in the basis
   1, b, √b, n, b·n, by non-negative least squares. Leakage, standby and always-on clocks are fitted as power × step
   time. Step time outside the ops (host launches, synchronization) is fitted as its own term. A residual correction,
   weighted by inverse fourth-power distance, makes the model exact at every anchor. Cells outside the anchors' hull are marked
   extrapolated.
3. **Feasibility.** Each re-timed cell that needs more memory than any feasible anchor is checked with the
   simulator's own residency planner, which stops as soon as every tensor is placed.

A first run on a new chip costs the anchors (minutes each on a laptop). After that the grid takes seconds.
`--exact` runs the full simulator at the requested points instead. `--no-run` refuses to start anchors.

**Measured accuracy** (`tests/test_firstanswer_e2e.py`), on 10 re-timed cells of the stored 45 nm Qwen4 decode
sweep:

| | mean error | max error |
|---|---:|---:|
| tok/s | 2.3 % | 4.8 % |
| J/token | 2.9 % | 6.5 % |

The anchors reproduce the stored runs exactly.

## The chip spec

One page of YAML. The schema and every supported field are in the `vlsr/chipspec/__init__.py` docstring; the
examples are in `examples/chips/`.

| field | design base (`design:<packaging>`) | preset base (`preset:<name>`, `file:<yaml>`) |
|---|---|---|
| process | NanGate45 / FreePDK45 only | derived |
| die | derived (area, clock from the routed design) | `clock_ghz` |
| compute | `arrays.count`, `weight_load`, `fold`, `accumulator`; `vector.lanes` (× 128); special units: `pipelined_divider`, `port_converters`, `exp_unit` | `arrays.count` (SMs) |
| memory | `hbm.stacks` (the base's generation) | `hbm.bandwidth`, `capacity`, `stream_efficiency` |
| floorplan | `controller_length_mm` | — |
| package | `kind` (a packaging design) | derived |
| system | single chip (v1) | single chip (v1) |
| choices | `weight_prefetch: auto/on/off` | — |
| overrides | any existing path into the base, e.g. `hardware.tiers.local.size` | any existing path, e.g. `memory.hbm.stream_efficiency` |

* **Unsupported fields** stop compilation with a `ChipSpecError` that names the field, says why, and lists what is
  supported.
* **Your own numbers** go in `overrides`. The path must already exist in the base, so a typo cannot pass silently.

**Example chips:**
* `nw45_final`: our 45 nm final design.
* `a100_class`: the A100 preset with its measured inputs fitted on half of LLMCompass's A100 data.
* `b300_class`: the B200 preset with the B300 SXM6 corrections and the per-kernel lessons measured on one B300, in
  graph mode.

The B300 preset carries no energy model, so its card gives speed only.

**Stated error on the GPU examples.** The B300-class grid is set by per-kernel floors, so time is nearly flat in
context and batch. Leaving out its center anchor gives a +94 % error, and its card states that. The A100-class
example (Qwen3-8B) is launch-bound. Its re-timed batch-1, 8k-context cell is within 7 % of the two batch-1 anchors
that bracket it.
