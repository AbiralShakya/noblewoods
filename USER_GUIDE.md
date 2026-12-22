# User guide

How to run and modify a design from a source checkout. For a first run see the [README](README.md); for a chip spec
taken through `run`, `roofline` and `rack` see the [quickstart](docs/QUICKSTART.md).

## Install

```bash
python -m pip install .                                                                      # core evaluator, Python 3.10 to 3.13
python -m pip install --build-constraint constraints-accelforge-build.txt ".[mapping]"      # adds AccelForge
```

AccelForge, the contraction mapper, needs Python 3.12+ and pip 25.3 or newer. Without it, runs use the analytic mapper.

## Run a design

| Command | Result |
|---|---|
| `vlsr design examples/design/hbm_decode.yaml` | evaluates a self-contained example |
| `vlsr design examples/design/hbm_decode.yaml --inspect` | the physical constraints, without running the workload |
| `vlsr design examples/design/hbm_decode.yaml --json-out decode.json` | also writes the structured report |
| `vlsr design --list` | the named reference systems, exploratory designs and rate presets |
| `vlsr design --show fabric_hbm` | the hardware definition of one reference |

From Python, `vlsr.run(model, chip, batch=..., context=...)` evaluates one point.

## Change the workload or the hardware

- **Workload:** copy an [example configuration](examples/design/README.md) and edit its `workload` fields. File paths
  resolve from the YAML file that declares them.
- **Hardware:** start from a supported design with `hardware: {extends: fabric_hbm}` and adjust named tiers or dies. A
  custom design must describe a physical route between each memory tier and the compute that consumes it.

Invalid inputs and physically infeasible constraints are reported before or during evaluation.

## Sweep a setting

```bash
vlsr sweep examples/sweeps/marginal_switch.yaml --output-dir results
vlsr pareto examples/sweeps/marginal_switch.yaml
```

`vlsr pareto` takes an experiment YAML or the results JSON of an earlier sweep.

## Serving

The [serving examples](examples/serving/README.md) cover prompt and generation separation, attention and feed-forward
partitioning, and speculation. Some of them resolve model or tokenizer metadata from pinned Hugging Face revisions.
Latency, goodput and cost boundaries are defined in [serving economics](docs/SERVING_ECONOMICS.md).

## Read the result

- Bandwidth is reported as both installed supply and logic intake. The effective rate is bounded by every leg the
  workload uses.
- Throughput and energy apply to the stated workload, routes and scheduling assumptions.
- To see the mapper's work on a small case, run the
  [causal attention example](examples/design/causal_attention.yaml); see the
  [AccelForge mapper](docs/backends/ACCELFORGE.md).
