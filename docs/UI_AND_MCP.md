# Workbench UI, MCP server and hosted deployment

VLSR has three front doors onto the same evaluator: the command line (`vlsr design`, `vlsr run`), the browser
workbench (`vlsr ui`), and an MCP server (`vlsr mcp`) for coding assistants. All three run the same model and
produce the same numbers; the workbench and the MCP server add ways to ask questions and compare answers.

- [The workbench](#the-workbench)
- [MCP server](#mcp-server)
- [Hosted demo and Docker](#hosted-demo-and-docker)

## The workbench

```bash
pip install ".[ui]"       # in the source checkout
vlsr ui                          # http://localhost:8000; --port, --host and --no-browser as needed
```

or, with nothing installed but Docker:

```bash
docker build --target full -t vlsr:full .
docker run --rm -p 127.0.0.1:8000:8000 vlsr:full ui
```

### Asking a question

Type a question the way you would ask a colleague: *"How fast is Qwen3-8B decode on a fast SRAM chip?"* or
*"Compare HBM3 vs direct-bonded DRAM for Qwen3-8B decode across batch 1 to 64."* The workbench turns it into a design
YAML (shown, editable, and diffed against what you had), runs it, and lays out the answer. It also lists the
nearby interpretations it did not pick (for example "SRAM mesh" vs "HBM with SRAM staging"), each one click away,
and anything you asked for that the model does not cover.

A prompt applies to the tab you are on: `batch 16 context 4096` edits the design in a design tab, and sets the
workload of the whole comparison on Overview. A model or setting the workbench does not have is reported, never
replaced with a similar one.

As you type, a grey completion appears; `Tab` or `→` accepts it and `Enter` runs what you typed. Type `/` for commands:

| Command | Example |
|---|---|
| `/compare` | `/compare A100 MI300X with Llama 70B` |
| `/sweep` | `/sweep batch 1..64`, `/sweep context 2k,8k,32k`, `/sweep model qwen4, muse`, `/sweep phase` |
| `/preset` | `/preset B200` |
| `/reset` | undoes every change on the current tab |
| `/export` | `/export csv`, `yaml`, `cli` or `link` |

The starter scenes are ready-made questions with a sweep attached; they are the quickest way to see what the
workbench does.

### Using a model from Hugging Face

Paste a Hugging Face id (`org/repo`, or `org/repo@revision`) or a huggingface.co link into the model menu, or name it in
a prompt. The workbench reads the repository's `config.json` (no weights), selects the model, and keeps it under
**Imported** with its parameters and kind of architecture. The design records the commit, so it gives the same answer
after the repository changes.

A model that cannot be imported says why: it is gated (request access on its page, then set `HF_TOKEN` or run
`huggingface-cli login`), it was not found, its architecture is not supported, or its config is damaged. The token is
sent only to huggingface.co and is never shown or logged.

On Overview, a model too large for one accelerator runs on the fewest chips of its node that hold it, and the row says
how many (*4 of 8 chips*). When no node holds it, the design tab offers a larger system.

### Comparing designs

**Overview** has one row per design: what it is, what limits it, and its numbers. Until the engine has run a point, the row
shows a past run of it from the repository where one is kept, marked *Past run, running again*. All numbers in a row belong to one batch size, the one with the highest throughput
unless you pick another in the bar above. The chart beside the rows plots every batch size, speed for one user against
a metric you choose. A solid dot is the point its row describes, and the grey band is the Pareto frontier.

The rows are the chart's legend. A row's colour key takes its curve off the chart and leaves the row in place, dimmed.
Pointing at a row picks out its curve, and clicking the row opens the design. **Compare to…**, or the pin on a row,
makes one design the baseline, and every other row then shows its difference under each number. **+** in the header adds
a column, including a formula of your own, and **Add chip** adds a design.

**Circuits** beside Overview holds the circuits behind the numbers, one page each, from a wire to a rack: solved
schematics, layouts to scale and curves, drawn from the engine's numbers for the chip file and model shown there.
What limits each one, with its equations, is in [design/circuit_to_token.md](design/circuit_to_token.md).

With a baseline, a row also says in at most how many of 100 assumed scenarios its speed and its energy keep their order when each
chip may be wrong by itself: by x1.04, x1.10 and x1.22 for designs of ours, x1.29 for chips for sale. These are upper bounds;
`vlsr compare` counts every error ([COMPARE.md](COMPARE.md)).

**Number format** in the row of one of our designs adds a row for the same chip in BF16, MXFP8, FP8, INT4, NVFP4 or MXFP4, priced by
`vlsr.number_formats`, and compares it with the format of the chip file. It says how the array area changes and whether the model's quality in
that format was measured. For formats with a scale for each block of values the row has the bits rounded up; the result with them rounded down stands beside it.

**Download** on every page has each drawing as SVG and each table as CSV as it reads, and the unrounded numbers.

A design without results keeps its row, which says why. *Too large* means its memory cannot hold the model, *Too hot* that it
would run too hot, *Cannot be split* that the model cannot be split over its chips that way, and *Infeasible* any other limit.
*Not evaluated* means a figure or a tool is missing and nothing is known against the design. Point at the badge for the
evaluator's full reason.

**Area**, **Power & Thermal** and **Memory** replace the chart with a bar beside each row.

### Binding chain

A design tab puts the headline (tokens/s, mJ/token, power, step time, die area, bottleneck) above one analysis at a
time, next to a plan of the package, to scale, with areas in mm². A design without a floorplan is drawn by area only. Pointing at a
row of a table lights its part of the plan, and pointing at a part marks its rows.

**Bottleneck** is the **binding chain**: the components that set the step time, largest first, each with its share of
the time and the time in milliseconds. A typical decode chain reads *HBM3 pin rate 71%, compute array 18%, ...*. Click
a component to highlight the parameters that move it, so the next question is one click away: raise the batch, change
the prefetch policy, add a memory stack.

**Energy** itemizes each token's energy (memory, compute, on-die wires, NVLink and other off-chip links, clocks,
leakage), with the bytes each memory and link moves. GPUs that sit idle in a multi-GPU box get their own row. Change
**Precision** in the parameters panel to see how the number formats move these. **Area** divides the die between
compute, SRAM and the rest, and **Memory** lists every level with its capacity, bandwidth and energy per bit.

### Assumptions card

Every value that shaped the answer is on the assumptions card, with three things beside it:

- **Origin**: *explicit* (you said it), *inferred* (the workbench filled it in from your question), or *preset*
  (it came from the starting design). Inferred values are highlighted, because they are the ones most worth
  checking.
- **Impact**: how much the headline moves across the value's plausible range, for example *±3.1× tok/s* for batch
  size. The card is sorted so the assumptions that matter most come first.
- **Provenance**: for hardware parameters, whether the value is characterized (from a routed block, a macro or a
  measurement), derived, sourced from a datasheet, estimated, or asserted by you. Any of them can be overridden;
  an override is labelled *asserted* everywhere it appears.

Change a value on the card and the design re-runs. Model, phase, context and batch are set in the bar above it. A
reference chip fixes its own hardware, so for one that bar is all there is and the parameters panel does not show.

### A/B comparisons and sweeps

The **Sweep** tab varies one setting at a time: model, phase, batch, context, or anything else the design lets you
change (memory technology, array count, prefetch hit rate, ...). Pick it in the tab's menu or with the sweep button
beside a parameter. The plot shows tokens/s, energy per token or power across the values, with the design's current
value solid, and says where one bottleneck hands over to another (*Bottleneck changes at 16, to compute array*). The
table below names the component that binds at each value, and the reason wherever a value cannot be built.

Models have no order to plot along, and neither do decode and prefill, so they are rows, with a bar under each number.
A model sweep starts with the featured models and the design's own; add or remove any other, and click a row to use
that model.

While the bar above holds the setting being swept, its control there says so (*Swept 1–64*, *Swept 4 models*) instead
of showing one value. Click it to go back to one value. The sweep stays in its tab.

**Set baseline** keeps the design as it is now. Every change you then make, and every other design you open, shows its
difference from it: beside the headline numbers, in the sweep's table, and as a dashed curve on the sweep's plot.

To see two designs at once, drag one's tab to an edge of the window. Both panes show the same analysis, and the bar and
the parameters panel follow the pane you last touched.

Every view carries the equivalent command (`vlsr design config.yaml`) and the resolved YAML, so anything you find
in the workbench reproduces from the command line.

### Chip and kernel spec ingestion

Drop a chip datasheet or a kernel description (PDF or text) onto the workbench. VLSR reads it and proposes a
hardware or kernel config, with each extracted field marked:

- **cited**: stated in the document, with the page and the quoted text;
- **derived**: computed from stated values, with the formula (*990 TFLOP/s BF16 dense ÷ 2 = 495 TMAC/s*);
- **gap**: not in the document. The field gets a default, the reason it is missing, and how much it moves the
  answer (*HBM stream efficiency, default 0.85, ±14% tok/s*), so you know which missing numbers are worth chasing.

Review the result, run it, and save it as a local preset (stored under `~/.vlsr/presets/`) to reuse it in any
later design. Saving presets is turned off on the hosted demo.

### Thermal verification

The quick evaluation screens power density. **Verify** runs the full HotSpot thermal solve on the design's
floorplan and streams its progress; the result replaces the screen with a junction temperature and
temperature-adjusted leakage. HotSpot is included in the `vlsr:full` image built with `docker build --target full -t vlsr:full .`. A pip install without it, and
the hosted demo, show the screen and say that thermal is unchecked.

### Zero-key mode and bring-your-own key

The workbench needs no API key. With none configured, questions are mapped to designs by a built-in parser that
recognizes models, memory technologies, phases, batch and context ranges and the reference architectures, and the
answer says that no language model was used.

For free-form questions and document ingestion, a language model does better. You can use one in either of two
ways:

- **Per session**: paste a provider key into the workbench settings. It is sent with your requests and is not
  saved by the server.
- **For a local install**: set `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or `GOOGLE_API_KEY` in the environment before
  `vlsr ui` (or in `docker compose`, which passes them through).

The language model only proposes the YAML. Every number still comes from the evaluator, and the YAML it wrote is
shown, diffed and editable before anything is trusted.

## MCP server

```bash
pip install ".[mcp]"      # in the source checkout
vlsr mcp                         # speaks MCP over stdio
```

The server gives any MCP client these tools. All take the design as YAML text, and evaluate it as the command line does:

| Tool | What it answers |
|---|---|
| `vlsr_list_presets` | the presets, reference chips and bundled models a design can name, and which can be evaluated |
| `vlsr_show_preset` | the YAML of one of them, without its sourcing notes unless `full` is set |
| `vlsr_validate_and_inspect` | whether a hardware description is valid, and its compute, memory, links and cost |
| `vlsr_design` | throughput, energy, power, bottlenecks and feasibility of one design |
| `vlsr_compare` | two designs, the second relative to the first (A/B) |
| `vlsr_sweep` | one design at up to 32 values of one setting, including the preset |
| `vlsr_roofline` | one step by every boundary data crosses, time and energy floors beside what was charged; `chips` puts it on a rack |
| `vlsr_floorplan_svg` | the floorplan as SVG |
| `vlsr_show_in_ui` | shows a design or comparison in an open workbench |

A model is a bundled id (`qwen3_8b`), a Hugging Face id, whose config is downloaded once, or a `config.json` path. A
design that cannot run says why in `infeasible_reason`, and which kind of limit it hit in `infeasible_category`:
`memory`, `thermal`, `power`, `geometry`, `topology` or `precision`. A mistake in the configuration comes back as
`{"ok": false, "error": {"type", "message"}}`. The server writes nothing to the directory it runs in.

### Claude Code

```bash
claude mcp add vlsr -- vlsr mcp
# or, from the container:
claude mcp add vlsr -- docker run --rm -i vlsr:full mcp
```

### Codex

In `~/.codex/config.toml`:

```toml
[mcp_servers.vlsr]
command = "vlsr"
args = ["mcp"]
```

### Cursor

In `.cursor/mcp.json` (one project) or `~/.cursor/mcp.json` (every project):

```json
{
  "mcpServers": {
    "vlsr": {
      "command": "vlsr",
      "args": ["mcp"]
    }
  }
}
```

Any other MCP client takes the same command and arguments. If `vlsr` is installed in a virtual environment, give
the full path to its `vlsr` executable, or use the Docker form (`docker` with arguments
`["run", "--rm", "-i", "vlsr:full", "mcp"]`).

## Hosted demo and Docker

The `Dockerfile` has two targets:

| Target | Contents | Use |
|---|---|---|
| `hosted` | Python 3.12, `vlsr[ui]`, the bundled model catalog with its Hub configs pre-cached, non-root user, health check | the public web demo |
| `full` | everything in `hosted`, plus HotSpot 7.0 built from `third_party/hotspot/` and the MCP server | local use with full thermal verification |

```bash
docker build --target full -t vlsr:full .
docker run --rm -p 127.0.0.1:8000:8000 vlsr:full                                  # workbench
docker run --rm -v "$PWD:/work" -w /work vlsr:full design my_design.yaml  # any vlsr command
docker run --rm vlsr:full doctor
```

`docker compose up --build` runs the `full` image on port 8000 with a volume for saved presets;
`docker compose --profile hosted up --build` runs the `hosted` image on port 8001, as the demo is deployed.

### Deploying the hosted demo on Fly.io

`fly.toml` builds the `hosted` target and runs it on one shared-CPU machine with 2 GB of memory, which stops when
idle and starts on the next request.

```bash
fly launch --no-deploy --copy-config --name <your-app>   # once: creates the app and keeps fly.toml
fly deploy                                                # build and roll out
fly open
```

Fly checks `GET /api/health` every 30 seconds and replaces a machine that stops answering. 1 GB is enough for the
small starter scenes; keep 2 GB for the 70B and MoE models and for sweeps.

The same image runs on any container host (Cloud Run, Render, Railway, a VM): expose port 8000 (or set `PORT`) and
point the platform's health check at `/api/health`.

### What hosted mode changes

`VLSR_HOSTED=1` (set in the `hosted` image) makes the server safe to expose publicly:

- saving local presets is refused;
- Hugging Face access is off (`HF_HUB_OFFLINE=1`): the bundled models are served from the image, and importing
  any other Hub model is refused rather than fetched;
- thermal verification reports that HotSpot is not installed and gives the Docker command that runs it.

### Environment variables

| Variable | Default (`hosted` / `full`) | Meaning |
|---|---|---|
| `VLSR_HOSTED` | `1` / `0` | hosted mode, above |
| `HOST`, `PORT` | `0.0.0.0`, `8000` | where `vlsr ui` listens in the container |
| `HF_HUB_OFFLINE` | `1` / unset | forbid Hugging Face downloads |
| `VLSR_HF_CACHE` | `/opt/vlsr/hf-cache` | model config cache, pre-filled with the bundled catalog |
| `VLSR_HOTSPOT` | unset / `/opt/hotspot/bin/hotspot` | HotSpot binary (checked against its install manifest) |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY` | unset | language model for prompts and document ingestion (local installs) |

### Health check

`GET /api/health` returns the version, whether hosted mode is on, which backends are available (core, HotSpot,
AccelForge, Ramulator, ngspice) and whether a language model is configured:

```json
{"ok": true, "version": "1.0.0", "hosted": true,
 "backends": {"core": true, "hotspot": false, "accelforge": false, "ramulator": true, "ngspice": false},
 "llm_configured": false}
```
