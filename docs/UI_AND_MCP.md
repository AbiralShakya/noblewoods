# Workbench UI, MCP server and hosted deployment

VLSR has three front doors onto the same evaluator: the command line (`vlsr design`, `vlsr run`), the browser
workbench (`vlsr ui`), and an MCP server (`vlsr mcp`) for coding assistants. All three run the same model and
produce the same numbers; the workbench and the MCP server add ways to ask questions and compare answers.

- [The workbench](#the-workbench)
- [MCP server](#mcp-server)
- [Hosted demo and Docker](#hosted-demo-and-docker)

## The workbench

```bash
pip install "vlsr[ui]"
vlsr ui                          # http://localhost:8000; --port, --host and --no-browser as needed
```

or, with nothing installed but Docker:

```bash
docker build --target full -t vlsr:full .
docker run --rm -p 8000:8000 vlsr:full ui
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
| `/sweep` | `/sweep batch 1..64`, `/sweep context 2k,8k,32k` |
| `/preset` | `/preset B200` |
| `/reset` | undoes every change on the current tab |
| `/export` | `/export csv`, `yaml`, `cli` or `link` |

The starter scenes are ready-made questions with a sweep attached; they are the quickest way to see what the
workbench does.

### Binding chain

The headline (tokens/s, mJ/token, power, die area, thermal status, cost per million tokens) sits above the
**binding chain**: the components that set the step time, in order, each with its share of the time and the time in
milliseconds. A typical decode chain reads *HBM3 pin rate 71%, compute array 18%, ...*. Each link is tagged by
category (memory, compute, interconnect, thermal) and lists the knobs that move it, so the next question is one
click away: raise the batch, change the prefetch policy, add a memory stack.

Below it, the **energy breakdown** itemizes each token's energy (memory, compute, on-die wires, NVLink and other
off-chip links, clocks, leakage), with the bytes each memory and link moves. GPUs that sit idle in a multi-GPU box
get their own row. Change **Precision** in the parameters panel to see how the number formats move these. The
floorplan view shows where the blocks sit.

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

Change a value on the card and the design re-runs.

### A/B comparisons and sweeps

Any sweepable assumption (batch, context, memory technology, array count, prefetch hit rate, ...) can be swept
from the card. The sweep plots tokens/s, energy per token and power across the values and colours each point by
the component that binds there, so the crossover, where one bottleneck hands over to another, is marked on the
plot (*at batch 16, HBM3 pin rate → compute array*).

Pin the current design as **A**, change something, and the workbench shows **B** beside it: the same headline,
chain and energy breakdown, the YAML diff between them, and, for a sweep, both curves on one plot.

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
- **For a local install**: set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` in the environment before `vlsr ui` (or in
  `docker compose`, which passes both through).

The language model only proposes the YAML. Every number still comes from the evaluator, and the YAML it wrote is
shown, diffed and editable before anything is trusted.

## MCP server

```bash
pip install "vlsr[mcp]"
vlsr mcp                         # speaks MCP over stdio
```

The server exposes the evaluator to any MCP client: evaluate a design YAML, run a sweep, list presets and bundled
models, and explain a result. Answers carry the same binding chain, energy breakdown and provenance as the
workbench.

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
docker build --target full -t vlsr .
docker run --rm -p 8000:8000 vlsr                                  # workbench
docker run --rm -v "$PWD:/work" -w /work vlsr design my_chip.yaml  # any vlsr command
docker run --rm vlsr doctor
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
- Hugging Face access is off (`HF_HUB_OFFLINE=1`): the bundled models are served from the image, and other Hub ids
  are refused rather than fetched;
- thermal verification reports that HotSpot is not installed and gives the Docker command that runs it.

### Environment variables

| Variable | Default (`hosted` / `full`) | Meaning |
|---|---|---|
| `VLSR_HOSTED` | `1` / `0` | hosted mode, above |
| `HOST`, `PORT` | `0.0.0.0`, `8000` | where `vlsr ui` listens in the container |
| `HF_HUB_OFFLINE` | `1` / unset | forbid Hugging Face downloads |
| `VLSR_HF_CACHE` | `/opt/vlsr/hf-cache` | model config cache, pre-filled with the bundled catalog |
| `VLSR_HOTSPOT` | unset / `/opt/hotspot/bin/hotspot` | HotSpot binary (checked against its install manifest) |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` | unset | language model for prompts and document ingestion (local installs) |

### Health check

`GET /api/health` returns the version, whether hosted mode is on, which backends are available (core, HotSpot,
AccelForge, Ramulator, ngspice) and whether a language model is configured:

```json
{"ok": true, "version": "0.3.0", "hosted": true,
 "backends": {"core": true, "hotspot": false, "accelforge": true, "ramulator": false, "ngspice": false},
 "llm_configured": false}
```
