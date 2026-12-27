# Everything VLSR does

The front page is the [README](../README.md): one question, and how far to trust the answer. This page is the reference that used to be there.

## Comparisons with something outside VLSR

The main ones. All of them are in [ERRORS.md](ERRORS.md).

| Question | Checked against | Result |
|---|---|---|
| Whole training passes on an A100 | our eager PyTorch runs, predicted first | 8% too fast to 1% too slow with the calibrated file `a100_train_eager` and `execution_style: eager` ([page](results/a100_muon_whole_steps.md)); the plain preset, which prices a compiled step, gives **a third to a half of the time measured** |
| Which way of splitting attention over 32 to 128 H100s is faster | a published benchmark, predicted first | right in 105 of 105 pairs more than 30% apart, 58 of 82 closer ones; speeds 13% off at the median ([page](results/ideas_parallel.md)) |
| Matrix products on our 45 nm array | our RTL, no silicon | 2 to 8% too fast ([page](results/array_rtl.md)) |
| SRAM read energy | 18 published chips | 0.84 of silicon at the mean; a single chip is off by about 2 times either way (`python -m vlsr.ideas.library.study_circuits_sram`) |
| Published servers under MLPerf | 8 accelerators, predicted first | order right in 25 of 28 pairs; speeds 1.1 to 2 times too high ([page](results/blind_ranking.md)) |
| Reading a long prompt with a hybrid model | a published paper | speedup over full attention 27 to 54% too high ([page](studies/models.md)) |
| Peak memory of a sharded training run (FSDP) | a published table | **refused as shipped**; 18 to 21% too low after four edits ([page](studies/models.md)) |
| Chiplets, and meshes of cores | published silicon | **wrong conclusion**, up to 25 times too fast, unless you give it measured start-up and synchronization costs ([page](studies/architecture.md)) |
| Whole die-to-die interfaces solved from circuits | published silicon | **84 to 92% too cheap**; use a measured interface ([page](results/ideas_circuits.md)) |

To write a chip file, change one of ours: [arrays, ports, SRAM](../examples/chips/README.md#change-the-arrays-the-ports-or-the-sram). A chip file of your own is priced with ideal hardware until it says `accuracy: corrected`, which about halves the speed of our 45 nm chip ([IDEAL.md](IDEAL.md)).

## Install

```bash
pip install .                         # in the checkout: the command line and the Python API
pip install ".[ui]"                   # with the browser workbench
pip install -e ".[ui,mapping,test]"   # for development; mapping needs Python 3.12+ and changes the numbers of our own chips
```

VLSR is not on PyPI yet, so install it from the checkout. Use a virtual environment: it also installs two top-level packages, `silicon` and `workloads`.

| Extra | Adds |
|---|---|
| `vlsr[ui]` | the browser workbench (`vlsr ui`) |
| `vlsr[mcp]` | the MCP server (`vlsr mcp`) |
| `vlsr[mapping]` | AccelForge, the contraction mapper (Python 3.12+, installs from Git); without it the analytic mapper is used |

## Clean up and uninstall

```bash
vlsr cache info                             # what VLSR stored, where, and how large it is (--json for scripts)
vlsr cache clear                            # remove the caches; --dry-run shows what would go
vlsr cache clear && pip uninstall -y vlsr   # remove both the stored state and the package
```

VLSR writes to `~/.cache/vlsr` (simulator runs and downloaded model configs) and `~/.vlsr` (the running workbench's
address and the presets you save). `cache clear` keeps saved presets and says so; `--all` removes them too. It never
touches your `results/`, or a location you set with an environment variable, and it stops if `vlsr ui` is running.
Clear before uninstalling: pip removes only the package. (Matplotlib keeps a font cache of its own, which other
programs share.)

**Commands**

| Command | What it does |
|---|---|
| `vlsr run` | one model on one chip: throughput, energy, power, and what binds |
| `vlsr design` | a full system-and-workload YAML, with every assumption printed (a long report); `--inspect` shows the derived hardware, `--list` the presets |
| `vlsr roofline` | one step itemized by every boundary data crosses, in time and in energy |
| `vlsr bundle` | a named experiment as a folder: exact inputs with hashes, engine, mapper of every operation, both energies, area, timing, sources; `--check` runs it again ([BUNDLES.md](BUNDLES.md)) |
| `vlsr rack` | the same model on N chips: collectives, scaling efficiency, rack power |
| `vlsr circuit` | a circuit of yours in place of one of ours, followed to a whole step, and the most any circuit there could do; `--rtl` takes the Verilog of a multiply-add, checks it, lays it out and measures it ([guide](CIRCUIT.md)) |
| `vlsr follow` | one change, a circuit or an assumed gain, followed to the clock, one chip and hundreds of chips: what is left of it and what took the rest ([guide](FOLLOW.md)) |
| `vlsr layer` | counts what a layer you wrote in PyTorch does, and says on which chips, contexts and numbers of users it wins against another one ([guide](LAYER.md)) |
| `vlsr memory` | where the KV cache should live: HBM, the server's memory, CXL memory, LPDDR or flash, with speed, pauses, energy and capacity ([page](results/memory_tiers.md)) |
| `vlsr traffic` | requests that arrive at random, with real lengths, on one chip, several, or separate chips for reading and generating: time to first token and per token at the median, 95% and 99%, the highest rate within your limits, and why the slow ones were slow ([guide](TRAFFIC.md)) |
| `vlsr compare` | two chips on one model: what fraction of assumed scenarios keep the order, at several sizes of error where a chip was never built ([how](COMPARE.md)) |
| [Ideal hardware](IDEAL.md) | what a chip file assumes to be ideal, what each assumption is worth, and the one word that corrects them |
| `vlsr sweep` | an experiment YAML over a grid of hardware, models and settings |
| `vlsr pareto` | the Pareto front of a sweep |
| `vlsr doctor` | an installation check, with the command that adds what is missing |
| `vlsr cache` | what VLSR stored on this machine (`info`), and its removal (`clear`) |
| `vlsr ui`, `vlsr mcp` | the workbench and the MCP server |

[docs/QUICKSTART.md](QUICKSTART.md) takes one model and one chip spec through `run`, `roofline` and `rack`.

**A complete accelerator design**

```bash
vlsr design examples/process_packs/final_45nm.yaml           # a full 45 nm accelerator, Qwen4 decode
vlsr design examples/process_packs/final_45nm.yaml --inspect # areas, routes, SRAM macros, clocks as installed
```

**The workbench.** Describe a question in plain words ("HBM3 vs direct-bonded DRAM for Qwen3-8B decode, batch 1 to
64") or load a reference chip, then read the bottleneck, energy, thermal and memory views and the source of every
input. Change an assumption and the chain re-orders; sweep a parameter and see where the bottleneck crosses over.
**Data** saves every table as CSV and JSON. The **Circuits** tab draws the solved schematics, layouts and curves
behind each limit of a chip file, from a wire to a rack. See [docs/UI_AND_MCP.md](UI_AND_MCP.md).

**From a coding assistant.** `vlsr mcp` serves design evaluation, sweeps, inspection and floorplans over stdio. Setup
for Claude Code, Codex and Cursor is in [docs/UI_AND_MCP.md](UI_AND_MCP.md#mcp-server).

<a id="change-one-thing"></a>**Change one thing**

```python
from vlsr.ideas import Idea, compare

def one_stack(chip):                       # the chip file as a dict, before it is compiled
    chip["memory"]["hbm"]["stacks"] = 1
    return chip

found = compare(Idea("one HBM stack in place of two", chip=one_stack), "qwen3_0p6b",
                "nw45_vlsr_realistic", phase="decode", batch=16, context=4096)
print(found)                               # time, energy and bytes at every boundary: before, after, ratio
found.save("one_stack")                    # index.html with both steps drawn, a CSV of every table, trace.json
```

With one HBM stack the 0.6-billion-parameter model decodes at 0.950 of the speed (936.6 to 890.1 tokens/s) for 0.827 of the
energy (76.8 to 63.5 mJ a token). One minute on four cores.

**With Docker**

```bash
docker build --target full -t vlsr:full .
docker run --rm -p 127.0.0.1:8000:8000 vlsr:full ui                  # workbench with full thermal verification (HotSpot)
docker run --rm -v "$PWD:/work" -w /work vlsr:full design my_design.yaml
```

**From Python**

```python
import vlsr

card = vlsr.run("qwen3_8b", "nvidia_a100_sxm4_80gb", batch=16, context=4096)     # or a Hugging Face id; format="nvfp4" for a quantized run
print(card)                   # tokens/s, J/token, power, energy split, what sets the step time
card.limits[:3]               # [(component, seconds per step), ...], largest first
card.feasible                 # False when the point cannot run; card.infeasible says why
card.to_dict()                # plain values for json.dumps
card.result                   # the full report, the same JSON as --json-out

ops = vlsr.tables("qwen3_8b", "nw45_vlsr_realistic", batch=16)["operations"]     # pandas.DataFrame(ops): one row an operation,
                                                      # its time, energy, bytes, and the time it asks of each resource
```

Bundled names need no network: `vlsr.run("muse_glimmer_30b", "nw45_vlsr_realistic")`. `vlsr.list_models()`,
`vlsr.list_chips()` and `vlsr.list_presets()` list them.

## What you get

- **A binding chain.** Every run names what sets the time, in order, with its share: memory device, controller, bus,
  array intake, vector units, on-die SRAM ports, links, collectives. Supplied bandwidth is always reported against
  what the logic can consume, so a design with more HBM than its arrays can use says so.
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
- **Weight prefetch, with MoE speculation.** `options.weight_prefetch` streams the next memory-bound kernel's weights
  into on-die SRAM while the memory path is idle. For mixture-of-experts layers, `speculate_gathers: true` prefetches
  experts before the router has chosen them, at a stated `hit_rate`, with two models (`speculation: overfetch` or
  `demand`). Wasted bytes are charged in memory time, staging capacity and energy.
  Derivation: [docs/predictions/weight_prefetch_speculation.md](predictions/weight_prefetch_speculation.md).
- **Thermal verification.** With HotSpot installed (included in the Docker image), each physical design gets a
  steady-state junction temperature on its floorplan and temperature-adjusted leakage. Without it, a power-density
  screen runs and the report marks thermal as unchecked.
- **Serving.** Prefill and decode on separate pools, attention/FFN disaggregation, speculative decoding, request mixes
  and latency targets, multi-chip collectives and package networks.
- **Datasheet ingestion.** In the workbench, upload a chip datasheet or a kernel description; VLSR extracts
  the rates it can cite, derives the ones it can compute, and lists every gap with its default and how much it
  moves the answer.

## Bundled models

Hugging Face configs (architecture metadata, no weights) for these models ship with the package, each pinned to
the Hub commit it came from ([data/models/](../data/models/)). The command line takes their ids (`--model qwen3_8b`), the
workbench lists them, and the Docker images cache their Hub configs: with `HF_HUB_OFFLINE=1`, which the
`hosted` image sets, their Hub ids resolve with no network access.

| Model | Id | Hub id | Architecture | Parameters |
|---|---|---|---|---|
| Muse-Glimmer-1.5-30B | `muse_glimmer_30b` | `meta-models/Muse-Glimmer-1.5-30B` | dense, 16:1 grouped queries, no position encoding on global layers | 27.9 B |
| Qwen4-35B-A3B | `qwen4_35b_a3b` | `Qwen/Qwen4-35B-A3B` | MoE, Gated DeltaNet + sparse attention | 35.0 B, 3.8 B active (+20.5 B n-gram table) |
| Inkling-2-Mini | `inkling_2_mini` | `thinkingmachines/Inkling-2-Mini` | looped MoE | 26.1 B, 3.1 B active |
| DeepSeek-V4.1-Flash | `deepseek_v4_1_flash` | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | MoE, compressed attention shared across layers | 552 B, 16.8 B active (+197 B n-gram tables) |
| DeepSeek-V4-Pro | `deepseek_v4_pro` | `deepseek-ai/DeepSeek-V4-Pro-0813` | MoE, compressed attention | 1,573 B, 49.8 B active |
| Kimi-K3.1-Pro | `kimi_k3_1_pro` | `moonshotai/Kimi-K3.1-Pro` | MoE, linear attention + latent attention (MLA) | 2,780 B, 106 B active |
| GLM-5.3-Flash | `glm5_3_flash` | `zai-org/GLM-5.3-Flash` | MoE, linear attention + latent attention (MLA) | 313 B, 17.4 B active |
| Nemotron-Cascade-3-30B-A3B | `nemotron_cascade3_30b_a3b` | `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` | MoE, Mamba-2 + attention | 31.6 B, 3.6 B active |
| Qwen3-8B | `qwen3_8b` | `Qwen/Qwen3-8B` | dense | 8.19 B |
| Qwen3.5-2B | `qwen3_5_2b` | `Qwen/Qwen3.5-2B` | dense, Gated DeltaNet + attention | 1.88 B |
| Llama-3.1-70B | `llama3_1_70b` | `NousResearch/Meta-Llama-3.1-70B` | dense | 70.6 B |
| Llama-3.1-8B | `llama3_1_8b` | `unsloth/Meta-Llama-3.1-8B` | dense | 8.03 B |
| Llama-3.2-1B | `llama3_2_1b` | `unsloth/Llama-3.2-1B` | dense | 1.24 B |
| Mixtral-8x7B | `mixtral_8x7b` | `mistralai/Mixtral-8x7B-v0.1` | MoE | 46.7 B, 12.9 B active |
| Qwen3-0.6B | `qwen3_0p6b` | `Qwen/Qwen3-0.6B` | dense | 0.60 B |
| SmolLM2-135M | `smollm2_135m` | `HuggingFaceTB/SmolLM2-135M` | dense | 0.13 B |

Any other model of a supported family works when online: Llama, Mistral, Mixtral, Qwen2 to Qwen4, DeepSeek V2 to V4.1, Kimi K2 to K3.1, Kimi Linear, GLM-5.3, Muse Glimmer, Nemotron-H, Inkling 2, Gemma 4, gpt-oss, Phi-3 and Phi-4, OLMo 2, Falcon-H1, Granite 4 ([how the last five were checked](results/five_families.md)). Others are refused, with the field that stopped them. Give its Hub id, `org/repo@revision` or its huggingface.co link
to `--model`, or paste it into the workbench's model menu or prompt; the config is cached after the first run. Gated
models need access on their Hub page and a token (`HF_TOKEN`, or `huggingface-cli login`). Pin a commit with
`workload.revision` for results that cannot drift.

## Limitations

- **Not a cycle-accurate or functional simulator.** VLSR prices work; it does not compute outputs. The schedule is
  the evaluator's model of a good mapping (AccelForge tile search on Python 3.12+, an analytic mapper otherwise),
  not a kernel you could compile and run.
- **Not sign-off.** FreePDK45 and ASAP7 are open, predictive kits. Results on them are estimates and are labelled
  as such; the 7 nm pack still carries some 45 nm data and lists which.
- **GPU presets are sourced and fitted, not benchmarks.** They start from vendor specifications, with a few terms
  fitted on kernel measurements. On one A100 (Qwen3.5-2B decode under vLLM), six held-out operating points came
  within 2.5 % median and 7.2 % worst of the measured step, with `examples/chips/a100_vllm_graph.yaml`
  ([data/validation/a100_vllm_graph.json](../data/validation/a100_vllm_graph.json)). The bare A100 preset was not part of that check. No accelerator design in this
  repository has been checked against silicon.
- **Estimates are labelled.** Where no measurement exists, VLSR uses a stated engineering estimate and says so in
  the report and on the assumptions card. Read the card before quoting a number.
- **The hosted demo is a screen, not the full stack.** It runs without HotSpot, so thermal results there are a
  power-density screen. For junction temperatures, run the Docker image or install HotSpot locally
  (`third_party/hotspot/install.sh`).

## Documentation

| Topic | Read |
|---|---|
| Getting started | [quickstart](QUICKSTART.md), [user guide](../USER_GUIDE.md), [workbench, MCP and deployment](UI_AND_MCP.md) |
| Examples | [chip catalog](../examples/chips/README.md), [designs](../examples/design/README.md), [serving](../examples/serving/README.md) |
| Physics and evidence | [physics reference](PHYSICS.md), [layer map](VLSR_MAP.md), [derivations](DERIVATIONS.md), [assumptions](ASSUMPTIONS.md) |
| Our own chip: how to split 840 mm2 | [the question and the answer](results/fixed_area.md), [the chosen split as one complete chip](results/the_chip.md), [its array laid out beside today's](results/array_layout_d.md) and [at 4 to 16 columns](results/array_width.md), [weights replayed through an HBM model](results/hbm_replay.md), [under real arrivals](results/chip_choice_traffic.md), [what a spreadsheet says](results/what_vlsr_adds.md), [drawings](figures/array_figures.md) |
| Known errors | [every comparison with something outside VLSR, in one table](ERRORS.md), [what 2,164 sanity checks found, fixed and open](results/sanity_sweep.md), [costs our own chips still leave out](results/one_corner.md), [eight GPUs predicted before their benchmarks were read](results/blind_ranking.md), [our array against its RTL](results/array_rtl.md) |
| Number formats | [recipes such as nvfp4, fp8, int4-awq, and what they cost](NUMBER_FORMATS.md) |
| Ideas: change one thing | `vlsr.ideas` (`Idea`, `compare`, `price`; [an example](#change-one-thing), and [the page it saves](../vlsr/ideas/view.html)): [one operation on a machine of your own](YOUR_MACHINE.md), [edits of a machine](results/ideas_machine.md), [one step on many chips](results/ideas_parallel.md), [circuits, links and packaging](results/ideas_circuits.md) |
| Used by others | [a model designer's three questions](studies/models.md), [an architect's three questions](studies/architecture.md), [a circuit designer's three questions](studies/circuits.md), with the published answers and the errors |
| Extending | [adding a token mixer, ReplaySSM](OPEN_MIXERS.md), [GPU attention as a schedule](results/gpu_attention_schedule.md), [loads and compute in decode attention](results/decode_attention_overlap.md), [the GPU sampler](GPU_SAMPLER.md) |
| Technology | [process nodes](PROCESS_NODES.md), [process packs](TECHPACKS.md), [packaging](PACKAGING_TECHNOLOGIES.md), [thermal (HotSpot)](backends/HOTSPOT.md) |
| Reference | [every feature with an example run](REFERENCE.md), [roofline JSON schema](roofline_schema.md) |

Notebook: [Qwen4-35B-A3B on a 45 nm accelerator, an A100-class and a B300-class GPU](../examples/notebooks/qwen4_three_chips.ipynb)
