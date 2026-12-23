# Quickstart: a model on a chip spec

One model and one chip spec, through the commands that show where a step's time and energy go. Presets, the workbench
and the MCP server are in the [README](../README.md). The [chip catalog](../examples/chips/README.md) ships with the
package, so these commands work from any directory; `nw45_final_fast` is short for `examples/chips/nw45_final_fast.yaml`.

Outputs were recorded with AccelForge installed, at engine behaviour version 6. A run with the analytic mapper or a
later engine will differ.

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
| example | `examples/chips/nw45_final_fast.yaml` | `examples/chips/nw45_final_general.yaml` (same chip) |
| thermal | every die held at 25 °C; leakage, SRAM and logic energy and DRAM refresh priced there | HotSpot coupled solve: junction temperatures, temperature-dependent leakage and refresh, the junction limit |
| time per point | under a minute on a laptop | about 10 minutes |
| needs HotSpot | no | yes |
| use it for | exploring designs and sweeps | numbers you quote, anything near a thermal limit, stacked packages |

On this chip at batch 1 the two agree to 0.3 % in J/token, because nothing throttles. On hot packages (HBM stacked on
logic, wide I/O, four chips under one cooler) they differ, and only full physics can refuse a point.

## 3. Run one point

```
$ vlsr run examples/chips/qwen4_35b_a3b_config.json examples/chips/nw45_final_fast.yaml --batch 1 --context 4096 --exact
b1 n4096: 142.88 tok/s, 0.5457 J/token
```

`--exact` runs the simulator at exactly the points asked. Without it, `vlsr run MODEL CHIP` fills a batch-by-context
grid from a few cached simulator runs and writes a design card ([FIRST_ANSWER.md](FIRST_ANSWER.md)).

## 4. Roofline: where the step goes

```bash
vlsr roofline examples/chips/qwen4_35b_a3b_config.json examples/chips/nw45_final_fast.yaml --batch 1 --ctx 4096
```

The report has one row per boundary the data crosses, from the local SRAM out to the HBM, and one per compute unit:
bytes, bandwidth, energy per bit, the time and energy floors, and what the engine charged. The summary names the
boundary with the largest floor and the one that bound the most step time. Here both are the vector unit:

```
floor-limited by: compute:vpu (3.658 ms: the largest whole-step bytes/bandwidth or FLOPs/peak floor)
time-bound by: compute:vpu (4.009 ms of the step's operations are bound there, 63 % ahead of the next)
step 6.999 ms, 545.71 mJ; gap to the floor 3.341 ms; energy floor 517.02 mJ
```

`--json` prints the report as JSON ([roofline_schema.md](roofline_schema.md)). Complete outputs for two chips are in
[docs/examples/roofline_vlsr](examples/roofline_vlsr/README.md). `--chips N` with `--topology`, `--strategy` and
`--algorithm` splits the step over N chips and adds the network rows.

## 5. Rack: the same model on N chips

```
$ vlsr rack examples/chips/qwen4_35b_a3b_config.json examples/chips/nw45_final_fast.yaml --gpus 1,8,16 --batch 16 --context 4096
qwen4_35b_a3b_config on nw45_final_fast: decode, tp, ring, dgx_h100_nvswitch
  N=  1  step   77.460 ms (compute 77.460, comm 0.000)  206.6 tok/s  eff 100.0%      0.07 kW  0.3449 J/tok  2,899,581 tok/s/MW
  N=  8  step   14.040 ms (compute 9.683, comm 4.358)  1,139.6 tok/s  eff 69.0%      2.08 kW  1.823 J/tok  548,676 tok/s/MW
  N= 16  step   13.532 ms (compute 4.841, comm 8.691)  1,182.3 tok/s  eff 35.8%      5.31 kW  4.491 J/tok  222,678 tok/s/MW
```

(Per-level and assumption lines omitted.) Tensor parallelism splits the attention heads, so this 16-head model stops at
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

Added to `nw45_final_fast.yaml`, it moves the batch-1 step from 545.71 to 543.07 mJ: at batch 1 most of the energy is
clock and static power, not MACs. Values from a card are labelled "asserted (user)" in the result.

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
