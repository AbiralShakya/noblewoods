# Quickstart: a model on a chip spec

The README covers installation, presets, the workbench and the MCP server. This page takes one model and one chip spec
through the commands that ask where a step's time and energy go. Run it from a source checkout, where `examples/chips`
holds the [chip catalog](../examples/chips/README.md).

## 1. Check the setup

```bash
vlsr doctor            # --json for scripts
```

Each line is `ok`, `optional` (absent, and what happens without it), `warn` (one feature is unavailable) or `fail`
(the evaluator cannot run), with the command that adds what is missing. Two optional tools change numbers:

* **AccelForge** is the contraction mapper (`pip install "vlsr[mapping]"`, Python 3.12+). Without it a run uses the
  analytic mapper and says so in its diagnostics.
* **HotSpot** solves the temperatures (`third_party/hotspot/install.sh`, then set `VLSR_HOTSPOT` to the binary).
  Without it, run chip specs in fast mode.

ngspice and OpenROAD are needed only to re-characterize circuits and routed blocks.

## 2. Fast mode or full physics

| | fast mode | full physics |
|---|---|---|
| how | `thermal: {mode: fixed, junction_c: 25}` in the chip spec, as in `examples/chips/nw45_final_fast.yaml` | the default, as in `examples/chips/nw45_final.yaml` |
| thermal | every die held at 25 C; leakage, SRAM and logic energy and DRAM refresh priced there | HotSpot coupled solve: junction temperatures, temperature-dependent leakage and refresh, the junction limit |
| recorded time per point | 26 to 37 s | about 9 min |
| needs HotSpot | no | yes |
| use it for | exploring designs and sweeps | numbers you quote, anything near a thermal limit, stacked packages |

On `nw45_final` at batch 1 the two agreed to 0.3 % in J/token, because nothing throttles. On hot packages (HBM stacked
on logic, wide I/O, four chips under one cooler) they differ, and only full physics can refuse a point.

The times and outputs on this page were recorded on Dec 20, 2026 on a laptop, with AccelForge and HotSpot installed and
the engine at behaviour version 3. Yours will differ with another mapper or a later engine.

## 3. Run one point

```
$ vlsr run examples/chips/qwen4_35b_a3b_config.json examples/chips/nw45_final_fast.yaml --batch 1 --context 4096 --exact
b1 n4096: 142.88 tok/s, 0.5458 J/token
```

`--exact` runs the simulator at exactly the points asked. Without it, `vlsr run` fills a batch by context grid from a
few cached simulator runs and writes a design card ([FIRST_ANSWER.md](FIRST_ANSWER.md)).

## 4. Roofline: where the step goes

```bash
vlsr roofline examples/chips/qwen4_35b_a3b_config.json examples/chips/nw45_final_fast.yaml --batch 1 --ctx 4096
```

One row per boundary the data crosses, from the local SRAM out to the HBM, and one per compute unit: bytes, bandwidth,
energy per bit, the time and energy floors, and what the engine charged. The summary names the boundary with the largest
floor and the one that bound the most step time. `--json` prints the report as JSON
([roofline_schema.md](roofline_schema.md)). Complete outputs for two chips are in
[examples/roofline_vlsr](examples/roofline_vlsr/README.md).

`--chips N` with `--topology`, `--strategy` and `--algorithm` splits the step over N chips and adds the network rows.

## 5. Rack: the same model on N chips

```
$ vlsr rack examples/chips/qwen4_35b_a3b_config.json examples/chips/nw45_final_fast.yaml --gpus 1,8,72 --batch 16 --context 4096
qwen4_35b_a3b_config on nw45_final_fast: decode, tp, ring, dgx_h100_nvswitch
  N=  1  step   77.460 ms (compute 77.460, comm 0.000)  206.6 tok/s  eff 100.0%      0.07 kW  0.3449 J/tok  2,899,000 tok/s/MW
  N=  8  step   14.057 ms (compute 9.683, comm 4.375)  1,138.2 tok/s  eff 68.9%      2.03 kW  1.788 J/tok  559,391 tok/s/MW
  N= 72  step   13.600 ms (compute 1.076, comm 12.524)  1,176.5 tok/s  eff 7.9%     23.32 kW  19.82 J/tok  50,443 tok/s/MW
```

(Per-level lines left out.) One simulator run of the chip, then a model of the network on top. The network terms are
fitted on up to four A100s, so larger counts are extrapolations, and the output labels them.

## 6. Bring your own block

A chip spec can replace one of its blocks with your numbers, a card under `blocks:`. Field names are the engine's and
`source` is required. This halves the arrays' MAC energy:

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

Added to `nw45_final_fast.yaml`, it moved the recorded batch-1 step from 545.78 to 543.14 mJ: at batch 1 the arrays are a
small part of the energy, most of which is clock and static power. Values from a card are labelled "asserted (user)" in
the result.

## 7. When something is wrong

`run --exact`, `roofline` and `rack` check a chip spec before they simulate it. A full-physics spec without HotSpot stops
with the two ways out, build HotSpot or switch to fast mode. A misspelled field names the closest supported one, and a
misspelled file names the closest spec in the catalog.

What each number stands on: [PHYSICS.md](PHYSICS.md). What the studies found: [VLSR_MAP.md](VLSR_MAP.md).
