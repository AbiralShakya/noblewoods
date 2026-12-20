# User guide

Run `python -m pip install .` from the repository root with Python 3.10 to 3.13 for the core evaluator, or `python -m pip install --build-constraint constraints-accelforge-build.txt ".[mapping]"` to add AccelForge, the contraction mapper (Python 3.12+; without it the analytic mapper is used) and pip 25.3 or newer. From Python, `noblewoods.run(model, chip, batch=..., context=...)` evaluates one point; see the [README](README.md). Run `noblewoods design examples/design/hbm_decode.yaml` for a self-contained example. The examples evaluate model configuration parameters.

- `noblewoods design --list` lists named reference systems and exploratory designs.
- `noblewoods design --show fabric_hbm` shows the hardware definition for one reference.
- `noblewoods design examples/design/hbm_decode.yaml --inspect` shows the physical constraints.
- `noblewoods design examples/design/hbm_decode.yaml --json-out decode.json` writes the structured report.

To change the workload, copy an [example configuration](examples/design/README.md) and edit its `workload` fields. File paths are resolved from the YAML file that declares them. Use `hardware: {extends: fabric_hbm}` to start from one of the supported hardware designs and adjust named tiers or dies. A custom design must describe a physical route between each memory tier and its consuming compute. The CLI reports invalid inputs and physically infeasible constraints before or during evaluation.

For serving, start with the [serving examples](examples/serving/README.md). These illustrate prompt and generation separation, attention and feed-forward partitioning, and speculation. Some serving examples resolve model or tokenizer metadata from their pinned Hugging Face revisions.

Read the reported bandwidth for both installed supply and logic intake. The effective rate is bounded by each leg used by the workload. The throughput and energy figures apply to the described workload, routes and scheduling assumptions. See [serving economics](docs/SERVING_ECONOMICS.md) for latency, goodput and cost boundaries.

The [AccelForge mapper](docs/backends/ACCELFORGE.md) runs the [causal attention example](examples/design/causal_attention.yaml) after `python -m pip install --build-constraint constraints-accelforge-build.txt ".[mapping]"`.
