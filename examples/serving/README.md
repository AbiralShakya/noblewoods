# Serving configurations

Run `noblewoods design examples/serving/prefill_decode.yaml` from the source checkout. Evaluation reads pinned model metadata and, for speculation, tokenizer metadata from Hugging Face or the local cache. Use `--inspect` to check the physical layout without loading model assets and `--json-out` to write the report.

| File | What it exercises |
| --- | --- |
| `decode.yaml` | One model stage with the concise single-pool syntax. |
| `mixtral_experts.yaml` | Rank-resolved expert dispatch, expert compute, and return for Mixtral. |
| `prefill_decode.yaml` | Different prompt and generation pools with KV readout, transport and writes. |
| `attention_ffn.yaml` | Attention and KV on HBM hardware, feed-forward weights in SRAM, and activation transfers at layer boundaries. |
| `speculative.yaml` | Proposal and verifier stages sharing a pool, with distinct placement rules and an explicit acceptance policy. |
| `request_distribution.yaml` | Explicit padded batch compositions and an output-weighted SLO screen. |
| `mixed_traffic.yaml` | Prompt chunks and decode calls interleaved on one pool with finite-horizon arrivals. |
| `long_context_128k.yaml` | Two growing decode calls ending at 131,072 positions with static KV pages. |
| `long_context_1m.yaml` | Two growing decode calls ending at 1,048,576 positions with static KV pages. |

The multi-stage examples price each pool and the transfers connecting it to other pools. Each pool reports installed memory supply and its consuming logic's intake per rank. The speculation report counts expected committed output tokens across the batch per round, including the verifier's token, and reports the probability that the draft needs a full-batch catch-up call. The prompt and generation example applies SLO thresholds in seconds to isolated service estimates. Arrival and queue delays require an explicit workload simulation.

The request-distribution, mixed-traffic and long-context examples use four
silicon-interposer packages, each with one 45 nm logic rank and two HBM
stacks. Their memory interface comes from the shared catalog through the
`fabric_hbm` hardware preset. The results below are estimates for the
catalog values and shared-clock controls in those configurations. The shared inputs and their evidence
bases are listed under [Shared inputs](#shared-inputs).

- **Request distribution.** Equal batch weights give two requests and six
  output tokens per batch on average. The mixed cohort uses width three
  and charges two inactive decode positions. At 19.380 ms per average
  batch the isolated pipeline produces 309.60 output tokens/s and
  4.81 tokens/J. The 20 ms TTFT screen qualifies 25% of requests and
  one sixth of output tokens, for 51.60 qualifying tokens/s.
- **Mixed traffic.** Four-token chunks share the pool with decode under
  decode-first priority. The terminal chunk supplies each request's first
  output. The simulation compares regular arrivals at 100 and 1,000
  requests/s over a 0.2 s measurement window with a batching limit of
  two. The report gives emitted tokens, qualifying throughput, utilization,
  and censored arrivals separately for each rate.
- **Long context.** The largest 128k call allocates 4 MiB of KV in SRAM
  and 1,020 MiB in HBM per rank. The 1M call allocates 8 MiB in SRAM and
  32,760 MiB in HBM per rank. At four-way tensor parallelism, one rank
  holds two KV heads. Cache bytes are two tensors × two heads × head
  width × two bytes per BF16 element × positions × layers. The native
  mapper accounts for KV rereads in addition to the resident footprint.
  The 128k pair produces 62.50 tokens/s at 0.9895 tokens/J. The 1M pair
  produces 1.380 tokens/s at 0.02661 tokens/J. Both sum two exact context
  profiles starting with a cached prefix. These rates describe decode.
  Timing a terminal call with a cached prefix covers only the supplied
  final queries. Fresh-prompt TTFT covers the elapsed service of every
  chunk from the empty cache through terminal sampling.
  [Llama 3.2 1B configuration](https://huggingface.co/unsloth/Llama-3.2-1B/resolve/9535bd9b1d1dea6acafbdc4813b728796aeb28da/config.json),
  [Gradient 1048k configuration](https://huggingface.co/gradientai/Llama-3-8B-Instruct-Gradient-1048k/resolve/1c075c43a4dafdbf74a9a89e8f7cf00bb4540389/config.json).

These examples report a central installed-component cost proxy of about
$5,788 for the four ranks. The request distribution and mixed traffic
reports also price their respective isolated and arrival-dependent SLO
goodput denominators. See [serving latency and manufacturing cost](../../docs/SERVING_ECONOMICS.md).

## Shared inputs

The following records govern the four `fabric_hbm` estimates above. A
change to an active catalog record calls for recomputing the affected
figures. Reports identify each default assumption and its basis. Device
and channel qualification requires evidence from a matching circuit or
hardware measurement.

| Shared record | Inputs used by the examples |
| --- | --- |
| [Hardware preset](../../noblewoods/presets/hw/fabric_hbm.yaml) | Compact timing, 840 mm² logic die, eight arrays, 2 MiB local and 16 MiB resident SRAM, and two HBM stacks per rank. Four packages use eight 45 Gb/s lanes on each of two ring ports per rank. The declared limits are 160 W per rank and 0.5 W/mm². |
| [Technology catalog](../../noblewoods/presets/fabric/catalog.yaml), `memory.hbm3_12high` | The JESD238A twelve-die, 16 Gib population yields 24 GiB per stack. Its 1,024 DQ at 5.6 Gb/s give 716.8 GB/s per stack, or 1,433.6 GB/s per rank before command and refresh limits. The 60 ns initial service, 110 mm² footprint and 8 mm edge reservation are separate design budgets. |
| [Technology catalog](../../noblewoods/presets/fabric/catalog.yaml), `memory.sram`, `attachments.on_die`, `attachments.hbm_interposer` and `layout` | The HBM attachment reserves 1,200 Gb/s/mm, with an 8 Gb/s lane ceiling, 4 mm nominal route and 8 mm reach. It charges a conditional 1 pJ per physical data bit and 2 ns aggregate endpoint time. The layout uses 3,000 mm² interposer and 850 mm² reticle budgets, 70% usable die edge, 0.5 mm clearance and 50% on-die link energy allocation. |
| [Technology catalog](../../noblewoods/presets/fabric/catalog.yaml), `attachments.scaleup_board` and [link PHY modes](../../noblewoods/presets/fabric/link_phy.yaml), `serial.cei_112g_lr_pam4` | The 250 mm reference route uses an effective index of two. The aggregate endpoint budgets are 3 pJ per payload bit and 1 µs. The serial mode provides channel reference limits. The declared 45 Gb/s lanes remain conditional at the modeled process node. |
| [Path timing](../../noblewoods/presets/fabric/path_timing.yaml) | Digital request, response and clock-crossing stage budgets are separate from the device commands. Channel occupancy charges payload serialization. Completion adds endpoint delay and propagation. |
| [DRAM timing](../../noblewoods/presets/memory/fabric_timing.yaml) and [energy budgets](../../noblewoods/presets/memory/energy_budgets.yaml) | The selected mode sets bank, channel and burst geometry, with separately disclosed array timing budgets. Directional DQ, ACT/PRE, refresh and installed-device standby have independent array budgets. |
| [Logic](../../noblewoods/presets/fabric/logic.yaml), [execution](../../noblewoods/presets/fabric/execution.yaml), [SRAM derivation](../../noblewoods/presets/tile_derivations.py) and [controller routes](../../noblewoods/presets/fabric/routes.yaml) | The `banked_45nm` array uses characterized matrix and SRAM costs. Vector exponential issue uses seven FMA slots and one multiply. Controller routes use the declared track allocation and derived wire costs. |
| [Design defaults](../../noblewoods/presets/fabric/design_defaults.yaml) and [serving latency](../../noblewoods/presets/fabric/serving_latency.yaml) | An omitted batch and replica count each define one instance. The examples declare arrivals, horizon, priority and attainment where applicable. Per-request latency summaries use the shared 50th, 95th and 99th percentiles. |
| [Installed cost](../../noblewoods/presets/fabric/cost.yaml) | The 45 nm manufacturing scenario uses a 300 mm wafer, 3 mm edge exclusion and 850 mm² reticle. Its central wafer cost is USD 3,000 with 0.3 defects/cm², clustering five and 90% wafer survival. Memory and package assembly use separately scoped purchase scenarios. |

## Mixtral expert routing

`noblewoods design examples/serving/mixtral_experts.yaml --json-out mixtral.json` prices a two-token BF16 decode call across two 45 nm logic ranks. Each rank has two lateral HBM3 stacks on a silicon interposer. The standard's 16 Gb 12-high organization gives 16 channels of 12 Gibit each, or 24 GiB per stack. Each channel has 64 DQ pins. At 6.4 Gb/s per pin, the installed peak is 819.2 GB/s per stack and 1,638.4 GB/s per rank. Table 1 and §2.1 of the model paper give 32 layers, eight experts per layer and two experts per token. The example uses Apache-2.0 model metadata. [JEDEC JESD238A, High Bandwidth Memory DRAM (HBM3), §§2–3 and Table 4](https://www.jedec.org/document_search?search_api_views_fulltext=JESD238A), [JEDEC HBM3 announcement](https://markets.financialcontent.com/wedbush/article/bizwire-2022-1-27-jedec-publishes-hbm3-update-to-high-bandwidth-memory-hbm-standard), [Mixtral of Experts](https://arxiv.org/html/2401.04088#S2).

The illustrative histogram independently selects experts 0 and 1 or experts 4 and 5 for each token. The four equally likely outcomes give four assignments, three distinct experts in expectation, and an expected peak of three rows. Two assignments cross the fabric in expectation. Each sends an 8,192 B BF16 vector and an eight-byte expert ID and returns an 8,192 B vector. This gives 16,400 dispatch bytes and 16,384 return bytes per layer, with source and destination storage service and on-die delivery in both directions.

The example scopes mapped service to bandwidth and compute. HBM service uses the fully striped interface ceiling and the standard's prefetch size. Device command scheduling and PHY latency remain outside this comparison. Console and JSON flag its energy budgets and show how varying them changes throughput and efficiency. Exponential issue follows the vector instruction budget for range reduction, polynomial evaluation and scaling. Thermal checks are disabled. The installed cost proxy prices two ranks and identifies its capital boundary. [Expert routing input and schedule contract](../../docs/EXPERT_ROUTING.md).

With the example's shared-clock control, the modeled call takes 26.160 ms and produces 76.45 output tokens/s at 0.5266 tokens/J. Each rank uses about 45.04 GiB of its 48 GiB HBM. The central installed cost proxy is USD 2,893.81, or 0.02642 output tokens/s per dollar.
