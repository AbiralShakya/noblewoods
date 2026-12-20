# VLSR: Very-Large-Scale Roofline

**How fast, and at what energy, would this model run on that chip, and what is actually holding it back?**

VLSR answers that for any Hugging Face model on any accelerator you can describe: a shipping GPU or TPU, a
datasheet you just read, or a chip that only exists as an idea. Give it a model config and a short chip YAML, and in
seconds it reports tokens per second, joules per token, power, and the **binding chain**: the ordered list of what
sets the step time (HBM pin rate, array intake, an SRAM port, a die-to-die link, a thermal limit), each with its
share of the time and the knobs that move it.

It is a roofline that keeps going down. Behind the headline numbers sit routed logic blocks, characterized SRAM
macros, extracted wires, JEDEC DRAM timing and a thermal solver, and every number in the report says where it came
from: characterized, derived, sourced from a datasheet, estimated, or asserted by you.

**Who it is for**

- **Chip and system architects** sizing arrays, SRAM, memory generation and packaging before committing to RTL.
- **Startups pitching silicon** who need defensible tokens/s and J/token numbers, with the assumptions on one card.
- **ML-systems engineers** asking whether a model, batch size or context length is memory-bound, compute-bound or
  thermally limited on the hardware they have, and what would change it.

```bash
pip install vlsr
vlsr run --hw nvidia_a100_sxm4_80gb --model Qwen/Qwen3-8B --phase decode --batch 16 --seq 4096
vlsr ui                       # the workbench in your browser
```

## Quickstart

```bash
pip install vlsr              # Python 3.10 to 3.13; vlsr[ui] for the workbench, vlsr[mcp] for the MCP server
vlsr doctor                   # checks the install and lists which optional backends are available
```

**One design point from the command line**

```bash
vlsr run --hw nvidia_a100_sxm4_80gb --model Qwen/Qwen3-8B --phase decode --batch 1 --seq 4096
vlsr design examples/process_packs/final_45nm.yaml           # a full 45 nm accelerator design, Qwen4 decode
vlsr design examples/process_packs/final_45nm.yaml --inspect # areas, routes, SRAM macros, clocks as installed
vlsr design --list                                           # reference systems to start from
```

`--hw` takes a preset name (`vlsr design --list`) or a YAML path. `--model` takes a Hugging Face id or a local
`config.json`.

**The workbench**

```bash
vlsr ui                       # opens http://localhost:8000
```

Describe a question in plain words ("HBM3 vs direct-bonded DRAM for Qwen3-8B decode, batch 1 to 64"), or start from
a scene, and read the binding chain, the energy breakdown and the assumptions card side by side. Change any
assumption and watch the chain re-order; sweep a parameter and see where the bottleneck crosses over.
See [docs/UI_AND_MCP.md](docs/UI_AND_MCP.md).

**From your coding assistant**

```bash
vlsr mcp                      # MCP server on stdio: evaluate and compare designs from your editor's chat
```

Setup snippets for Claude Code, Codex and Cursor are in [docs/UI_AND_MCP.md](docs/UI_AND_MCP.md#mcp-server).

**With Docker**

```bash
docker build --target full -t vlsr:full .
docker run --rm -p 8000:8000 vlsr:full ui                  # workbench with full thermal verification (HotSpot)
docker run --rm -v "$PWD:/work" -w /work vlsr:full design my_chip.yaml
```

**From Python**

```python
import vlsr

card = vlsr.run("Qwen/Qwen3-8B", "nvidia_a100_sxm4_80gb", batch=16, context=4096)
print(card)                   # tokens/s, J/token, power, energy split, what sets the step time
card.limits[:3]               # [(component, seconds per step), ...], largest first
card.result                   # the full report, the same JSON as --json-out
```

## What you get

- **A binding chain, not just a number.** Every run names what sets the time, in order, with its share: memory
  device, controller, bus, array intake, vector units, on-die SRAM ports, links, collectives. Supplied bandwidth is
  always reported against what the logic can actually consume, so a design with more HBM than its arrays can use
  says so.
- **Energy per token, itemized.** Arrays, vector units, SRAM, HBM devices, memory controllers, wires and links,
  clock trees and leakage, each per token. DRAM energy is counted by default.
- **Real hardware and hypothetical chips through one path.** GPUs, TPUs and the reference accelerators are presets
  in the same schema as your own design. There is no vendor-specific code path; any derived quantity can be
  overridden with a stated value, and the report labels it *asserted*.
- **Open characterization underneath.** The default process is FreePDK45 with NanGate45 cells: routed Gemmini
  systolic arrays and FPnew vector units (OpenROAD), OpenRAM SRAM macros, wires from FasterCap and ngspice, DRAM
  from JEDEC timing and published currents. A predictive 7 nm pack (ASAP7) is included, and every process-dependent
  file lives in one process pack you can replace with your own.
- **Gemmini logic knobs.** Change how the systolic arrays are built and fed, directly in YAML:
  `hardware.logic.fold_pipelining` (`none`, `double_buffered`, `pipelined`), `weight_load_mode` (`shift_chain`,
  `broadcast`), `weight_load_rows_per_cycle`, `split_reduction`, `vector_banks_per_array` and `partial_sum_unit`.
  Each choice changes array timing, area and stationary-register write energy, and the assumptions it implies are
  written into the report.
- **MoE speculative weight prefetch.** `options.weight_prefetch` streams the next memory-bound kernel's weights into
  on-die SRAM while the memory path is idle. For mixture-of-experts layers, `speculate_gathers: true` prefetches
  experts before the router has chosen them, at a stated `hit_rate`, with two models (`speculation: overfetch` or
  `demand`). Wasted bytes cost memory time, staging capacity and energy, so speculation only wins where it should.
  Derivation: [docs/predictions/weight_prefetch_speculation.md](docs/predictions/weight_prefetch_speculation.md).
- **Thermal verification.** With HotSpot installed (included in the Docker image), each physical design gets a
  steady-state junction temperature on its floorplan and temperature-adjusted leakage. Without it, a power-density
  screen runs and the report marks thermal as unchecked.
- **Serving, not just kernels.** Prefill and decode on separate pools, attention/FFN disaggregation, speculative
  decoding, request mixes and latency targets, multi-chip collectives and package networks.
- **Spec sheets in, configs out.** In the workbench, upload a chip datasheet or a kernel description; VLSR extracts
  the rates it can cite, derives the ones it can compute, and lists every gap with its default and how much it
  moves the answer.

## Bundled models

Hugging Face configs (architecture metadata, no weights) for these models ship with the package, each pinned to
the Hub commit it came from ([data/models/](data/models/)). The workbench lists them by name, and the Docker images
resolve their Hub ids with no network access.

| Model | Hub id | Parameters |
|---|---|---|
| Llama-3.2-1B | `unsloth/Llama-3.2-1B` | 1.24 B |
| Qwen3-8B | `Qwen/Qwen3-8B` | 8.19 B |
| Qwen4-35B-A3B (MoE) | `Qwen/Qwen4-35B-A3B` | 35.0 B (+20.5 B n-gram embedding table) |
| Llama-3.1-8B | `unsloth/Meta-Llama-3.1-8B` | 8.03 B |
| Llama-3.1-70B | `NousResearch/Meta-Llama-3.1-70B` | 70.6 B |
| Mixtral-8x7B (MoE) | `mistralai/Mixtral-8x7B-v0.1` | 46.7 B |
| Qwen3-0.6B | `Qwen/Qwen3-0.6B` | 0.60 B |
| SmolLM2-135M | `HuggingFaceTB/SmolLM2-135M` | 0.13 B |

Any other Hugging Face model id works when online, and its config is cached after the first run. Pin a commit with
`workload.revision` for results that cannot drift.

## Limitations

- **Not a cycle-accurate or functional simulator.** VLSR prices work; it does not compute outputs. The schedule is
  the evaluator's model of a good mapping (AccelForge tile search on Python 3.12+, an analytic mapper otherwise),
  not a kernel you could compile and run.
- **Not sign-off.** FreePDK45 and ASAP7 are open, predictive kits. Results on them are estimates and are labelled
  as such; the 7 nm pack still carries some 45 nm data and lists which.
- **GPU presets are sourced, not measured by us end to end.** They start from vendor specifications and are fitted
  on public kernel measurements; GPU comparisons are sanity checks of the timing model, not a benchmark of the card.
- **Estimates are labelled.** Where no measurement exists, VLSR uses a stated engineering estimate and says so in
  the report and on the assumptions card. Read the card before quoting a number.
- **The hosted demo is a screen, not the full stack.** It runs without HotSpot, so thermal results there are a
  power-density screen. For junction temperatures, run the Docker image or install HotSpot locally
  (`third_party/hotspot/install.sh`).

## Documentation

- [Workbench UI, MCP server and hosted deployment](docs/UI_AND_MCP.md)
- [Reference](docs/REFERENCE.md): every feature with one example run, reference estimates and limitations
- [User guide](USER_GUIDE.md), [design examples](examples/design/README.md), [assumptions](docs/ASSUMPTIONS.md),
  [derivations](docs/DERIVATIONS.md), [process nodes](docs/PROCESS_NODES.md), [process packs](docs/TECHPACKS.md),
  [thermal (HotSpot)](docs/backends/HOTSPOT.md)
- Notebook: [Qwen4-35B-A3B on a 45 nm accelerator, an A100-class and a B300-class GPU](examples/notebooks/qwen4_three_chips.ipynb)

MIT License. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES).
