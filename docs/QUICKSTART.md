# Quickstart: a model on a chip spec

One model and one chip spec, through the commands that show where a step's time and energy go. Presets, the workbench
and the MCP server are in the [README](../README.md). The [chip catalog](../examples/chips/README.md) ships with the
package, so these commands work from any directory; `nw45_vlsr_realistic` is short for `examples/chips/nw45_vlsr_realistic.yaml`:
a 45 nm chip of ours, modelled, with every known correction on (`accuracy: corrected`, [IDEAL.md](IDEAL.md)). `qwen4_35b_a3b`
is a bundled model.

Outputs were recorded with AccelForge installed, at engine behaviour version 10. A run with the analytic mapper or a
later engine will differ. How far the numbers are from measurements: [ERRORS.md](ERRORS.md).

## 1. Install and check the setup

```bash
python3 -m venv vlsr-env && . vlsr-env/bin/activate     # Python 3.10 to 3.14
# in a clone of this repository
pip install ".[ui,mapping]"                                         # Python 3.12+; ".[ui]" on 3.10 and 3.11
pip install -e ".[ui,mapping,test]"                             # instead, from a source checkout for development
vlsr --version
vlsr doctor                                             # --json for scripts
vlsr ui                                                 # optional: the workbench, at http://localhost:8000
```

Each line is `ok`, `optional` (absent, and what happens without it), `warn` (one feature is unavailable) or `fail`
(the evaluator cannot run), with the command that adds what is missing. Two optional tools change numbers:

- **AccelForge** is the contraction mapper (`pip install ".[mapping]"`, Python 3.12+). Without it a run uses the
  analytic mapper.
- **HotSpot** solves the temperatures (`third_party/hotspot/install.sh` on Ubuntu 24.04, then set `VLSR_HOTSPOT` to the
  binary, or use the `full` Docker image). Without it, run chip specs in fast mode.

ngspice and OpenROAD are needed only to re-characterize circuits and routed blocks.

## 2. Fast mode or full physics

| | Fast mode | Full physics |
|---|---|---|
| how | `thermal: {mode: fixed, junction_c: 25}` in the chip spec | the default |
| example | `examples/chips/nw45_vlsr_realistic.yaml` | the same file without its `thermal:` line |
| thermal | every die held at 25 °C; leakage, SRAM and logic energy and DRAM refresh priced there | HotSpot coupled solve: junction temperatures, temperature-dependent leakage and refresh, the junction limit |
| time per point | 45 seconds on 4 cores | about 2 minutes |
| needs HotSpot | no | yes |
| use it for | exploring designs and sweeps | numbers you quote, anything near a thermal limit, stacked packages |

On this chip, Qwen4-35B-A3B at batch 1, fast mode takes 0.5278 J a token. Full physics takes 0.5349 at the same speed, because nothing
throttles. On hot packages (HBM stacked on logic, wide I/O, four chips under one cooler) they differ, and only full physics
can refuse a point.

## 3. Run one point

```
$ vlsr run qwen4_35b_a3b nw45_vlsr_realistic --batch 1 --context 4096 --exact
b1 n4096: 113.73 tok/s, 0.5278 J/token
```

`--exact` runs the simulator at exactly the points asked. Without it, `vlsr run MODEL CHIP` fills a batch-by-context
grid from a few cached simulator runs and writes a design card ([FIRST_ANSWER.md](FIRST_ANSWER.md)).

## 4. Roofline: where the step goes

```bash
vlsr roofline qwen4_35b_a3b nw45_vlsr_realistic --batch 1 --ctx 4096      # --data DIR writes every table as CSV and JSON
```

The report has one row per boundary the data crosses, from the local SRAM out to the HBM, and one per compute unit:
bytes, bandwidth, energy per bit, the time and energy floors, and what the engine charged. The summary names the
boundary with the largest floor and the one that bound the most step time. Here the bus from the HBM controller has the
largest floor, and the matrix arrays bind most of the time:

```
decode, batch 1, context 4096, int8 weights, int8 activations, bf16 cache, int8 products
1 chip: 113.7 tok/s, 0.5278 J/token, 60.0 W
floor-limited by: logic_controller_to_bank (3.078 ms: the largest whole-step bytes/bandwidth or FLOPs/peak floor)
time-bound by: compute:mxu (6.666 ms of the step's operations are bound there, 74 % ahead of the next)
step 8.793 ms, 527.84 mJ; gap to the floor 5.715 ms; energy floor 502.84 mJ
```

`--json` prints the report as JSON ([roofline_schema.md](roofline_schema.md)). Complete outputs for two chips are in
[docs/examples/roofline_vlsr](examples/roofline_vlsr/README.md). `--chips N` with `--topology`, `--strategy` and
`--algorithm` splits the step over N chips and adds the network rows.

## 5. Rack: the same model on N chips

```
$ vlsr rack qwen4_35b_a3b nw45_vlsr_realistic --gpus 1,8,16 --batch 16 --context 4096
qwen4_35b_a3b on nw45_vlsr_realistic: decode, tp, ring, dgx_h100_nvswitch, int8 weights, int8 activations, bf16 cache, int8 products
  N=  1  step   52.349 ms (compute 52.349, comm 0.000)  305.6 tok/s  eff 100.0%      0.06 kW  0.1868 J/tok  5,352,759 tok/s/MW
  N=  8  step   10.901 ms (compute 6.544, comm 4.358)  1,467.7 tok/s  eff 60.0%      1.94 kW  1.321 J/tok  756,745 tok/s/MW
  N= 16  step   11.963 ms (compute 3.272, comm 8.691)  1,337.5 tok/s  eff 27.3%      5.01 kW  3.746 J/tok  266,978 tok/s/MW
```

(Per-level and assumption lines omitted.) Sixteen chips are slower than eight: the exchange grows by more than the compute
shrinks. Tensor parallelism splits the attention heads, so this 16-head model stops at
16 chips; `--strategy ep` (expert parallel) goes further. This is one simulator run of the chip with a network model on top. The
network terms are fitted on up to four A100s; larger counts are extrapolations, and the output labels them.

## 6. Bring your own block

A chip spec can replace one of its blocks with your numbers, as a card under `blocks:`. Field names are the engine's,
and `source` is required. This card halves the arrays' MAC energy:

```yaml
blocks:
  - card: my_mxu
    kind: compute
    replaces: mxu
    node: 45nm
    source: "estimate: half the characterized int8 MAC energy, to see what it buys"
    fields:
      energy_pj_per_mac: {int8: 0.575, bf16: 4.0}
```

Added to a copy of `nw45_vlsr_realistic.yaml`, it moves the batch-1 step of section 4 from 527.84 to 522.70 mJ: at batch 1
most of the energy is clock and static power, not MACs. Values from a card are labelled "asserted (user)" in the result.

## 7. When something is wrong

`run --exact`, `roofline` and `rack` check a chip spec before they simulate it:

- A full-physics spec without HotSpot stops with the two ways out: build HotSpot, or switch to fast mode.
- A misspelled field names the closest supported one and lists the rest.
- `run` with a misspelled chip file names the closest spec in the catalog.

- Without network access, a Hugging Face id that is not cached stops with the name of the bundled copy, if there is
  one (`qwen3_8b` for `Qwen/Qwen3-8B`).
- `vlsr ui` or `vlsr mcp` without its extra prints the `pip install` command that adds it, and exits with code 2.

## 8. Clean up and uninstall

```bash
vlsr cache info                             # each location, what it holds and its size
vlsr cache clear --dry-run                  # what clearing would remove
vlsr cache clear && pip uninstall -y vlsr
```

`cache clear` removes what VLSR can rebuild or download again from `~/.cache/vlsr` and `~/.vlsr`. It lists and keeps
presets you saved from the workbench and tools installed there (`--all` removes both), and locations set with
`VLSR_CACHE`, `VLSR_CACHE_DIR`, `VLSR_HF_CACHE`, `VLSR_HOTSPOT_CACHE` or `VLSR_PRESETS_DIR`. While `vlsr ui` is running
it removes nothing and exits with code 1. `results/` folders are yours: it does not look for them.

## Next

- What each number stands on: [PHYSICS.md](PHYSICS.md)
- The model layer by layer, with results: [VLSR_MAP.md](VLSR_MAP.md)
