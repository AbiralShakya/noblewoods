# Serving configurations

Run `vlsr design examples/serving/prefill_decode.yaml` from the source checkout. Evaluation reads pinned model metadata and, for speculation, tokenizer metadata from Hugging Face or the local cache. Use `--inspect` to check the physical layout without loading model assets and `--json-out` to write the report.

The two `long_context_*.yaml` examples place KV in static pages, which only the AccelForge mapper supports. Install the
`mapping` extra to evaluate them; `--inspect` works without it.

| File | What it exercises |
| --- | --- |
| `decode.yaml` | One model stage with the concise single-pool syntax. |
| `mixtral_experts.yaml` | Rank-resolved expert dispatch, expert compute, and return for Mixtral. |
| `prefill_decode.yaml` | Different prompt and generation pools with KV readout, transport and writes. |
| `attention_ffn.yaml` | Attention and KV on HBM hardware, feed-forward weights in SRAM, and activation transfers at layer boundaries. |
| `speculative.yaml` | Proposal and verifier stages sharing a pool, with INT4 draft matrix weights, distinct placement rules, and an explicit acceptance policy. |
| `request_distribution.yaml` | Explicit padded batch compositions and an output-weighted SLO screen. |
| `mixed_traffic.yaml` | Prompt chunks and decode calls interleaved on one pool with finite-horizon arrivals. |
| `long_context_128k.yaml` | Two growing decode calls ending at 131,072 positions with static KV pages. |
| `long_context_1m.yaml` | Two growing decode calls ending at 1,048,576 positions with static KV pages. |

The multi-stage examples price each pool and the transfers connecting it to other pools. Each pool reports installed memory supply and its consuming logic's intake per rank. The speculation report counts expected committed output tokens across the batch per round, including the verifier's token, and reports the probability that the draft needs a full-batch catch-up call. The prompt and generation example applies SLO thresholds in seconds to isolated service estimates. Arrival and queue delays require an explicit workload simulation.

The `prefill_decode.yaml` and `attention_ffn.yaml` cross-pool links each use a 100 mm 40GBASE-KR4 backplane route. Four 10.3125 GBd lanes supply 41.25 Gb/s of signaling and 40 Gb/s of nominal MAC service per direction. Full 1,500-byte client frames carry about 4.876 GB/s after the 38-byte wire overhead. The serialization model also charges padding for short frames. The hypothetical endpoint adds 38.4 ns and budgets 3.2 ns for two XLGMII transfers. Effective delivery also depends on endpoint intake. Loaded client DMA, packetization and tail completion, physical endpoint timing, channel compliance, incremental energy and complete PHY idle power remain uncharacterized. The routed DMA bridge study covers the client interface of separate fabric ring ports. [40GBASE-KR4 line and framing inputs](../../vlsr/presets/fabric/link_phy.yaml), [registered endpoint and DMA bridge reference planes](../../physical/openroad/ethernet/README.md).

The request-distribution, mixed-traffic and long-context examples use four
silicon-interposer packages, each with one 45 nm logic rank and two HBM
stacks. Their memory interface comes from the shared catalog through the
`fabric_hbm` hardware preset. Use `--detail` to see throughput, energy,
latency and the binding resources for the installed configuration. The
shared inputs and their evidence bases are listed under [Shared inputs](#shared-inputs).

- **Request distribution.** Equal batch weights give two requests and six
  output tokens per batch on average. The mixed cohort uses width three
  and charges two inactive decode positions. The TTFT screen uses a
  20 ms target and weights service by committed output tokens.
- **Mixed traffic.** Four-token chunks share the pool with decode under
  decode-first priority. The terminal chunk supplies each request's first
  output. The simulation compares regular arrivals at 100 and 1,000
  requests/s over a 0.2 s measurement window with a batching limit of
  two. The report gives emitted tokens, qualifying throughput, utilization,
  and censored arrivals separately for each rate and checks the 80%
  attainment target at each rate.
- **Long context.** The largest 128k call allocates 4 MiB of KV in SRAM
  and 1,020 MiB in HBM per rank. The 1M call allocates 8 MiB in SRAM and
  32,760 MiB in HBM per rank. At four-way tensor parallelism, one rank
  holds two KV heads. Cache bytes are two tensors × two heads × head
  width × two bytes per BF16 element × positions × layers. The native
  mapper accounts for KV rereads in addition to the resident footprint.
  The 128k pair produces 3.404 tokens/s and the 1M pair 0.1337 tokens/s.
  Both sum two exact context profiles starting with a cached prefix. The
  joint heat check bounds back-to-back requests with the characterized
  leakage envelope (51.9 W static per active rank). Request energy is an
  estimate based on leakage over the repeated request at the steady
  temperature of its time-averaged heat map. Over a repeated request the
  stored heat returns to its starting value, so the mean temperature is the
  steady response to the mean power. The 128k request uses 114.9 J
  (0.0174 tokens/J) and the 1M request 2,884 J (0.000694 tokens/J). The
  scheduled power envelope bounds them at 135.5 J and 3,454 J, reported as
  `energy_j_per_request_upper_bound`. The isolated profiles are reported
  under `isolated_profile_energy_j_per_request`. These rates describe decode.
  Timing a terminal call with a cached prefix covers only the supplied
  final queries. Fresh-prompt TTFT covers the elapsed service of every
  chunk from the empty cache through terminal sampling.
  [Llama 3.2 1B configuration](https://huggingface.co/unsloth/Llama-3.2-1B/resolve/9535bd9b1d1dea6acafbdc4813b728796aeb28da/config.json),
  [Gradient 1048k configuration](https://huggingface.co/gradientai/Llama-3-8B-Instruct-Gradient-1048k/resolve/1c075c43a4dafdbf74a9a89e8f7cf00bb4540389/config.json).

These examples report an installed-component cost proxy for four ranks.
The request distribution and mixed traffic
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
| [Hardware preset](../../vlsr/presets/hw/fabric_hbm.yaml) | Compact timing, 840 mm² logic die, eight arrays, 2 MiB local and 16 MiB resident SRAM, and two HBM stacks per rank. Four single-chip packages each have two four-lane 40GBASE-KR4 ring ports. The declared limits are 160 W per rank and 0.5 W/mm². |
| [Technology catalog](../../vlsr/presets/fabric/catalog.yaml), `attachments.scaleup_board_40g_kr4` and [link PHY modes](../../vlsr/presets/fabric/link_phy.yaml), `ethernet.40GBASE-KR4` | Every port has four 10.3125 GBd NRZ lanes, 41.25 Gb/s of installed signaling per direction, and 40 Gb/s of nominal MAC service after PCS coding. Serving timing charges frame overhead and models one-way flight with an effective index of two. The hypothetical registered endpoint takes six cycles (38.4 ns) with Clause 74 FEC disabled. Nominal coded-idle circuit simulation accounts for 20.208285 mW per directly terminated analog TX/RX lane pair in one direction. Physical endpoint timing, incremental traffic energy, complete PHY standby and physical channel compliance remain open. |
| [Technology catalog](../../vlsr/presets/fabric/catalog.yaml), `memory.hbm3_12high`, `memory.sram`, `attachments.on_die`, `attachments.hbm_interposer` and `layout` | Each rank installs two 24 GiB 12-high HBM3 stacks. The HBM attachment reserves 1,200 Gb/s/mm, with an 8 Gb/s lane ceiling, 4 mm nominal route and 8 mm reach. It charges a conditional 1 pJ per physical data bit and 2 ns aggregate endpoint time. The layout uses 3,000 mm² interposer and 850 mm² reticle budgets, 70% usable die edge, 0.5 mm clearance and 50% on-die link energy allocation. |
| [Path timing](../../vlsr/presets/fabric/path_timing.yaml) | Digital request, response and clock-crossing stage budgets are separate from the device commands. Channel occupancy charges payload serialization. Completion adds endpoint delay and propagation. |
| [DRAM timing](../../vlsr/presets/memory/fabric_timing.yaml) and [circuit energy](../../docs/DRAM_ENERGY.md) | The selected mode sets bank, channel and burst geometry, with separately disclosed array timing inputs. Device bursts, DQ, ACT/PRE, refresh and standby require circuit evidence at their respective boundaries. |
| [Logic](../../vlsr/presets/fabric/logic.yaml), [Gemmini](../../docs/backends/GEMMINI.md), [FPnew vector bank](../../docs/backends/VECTOR.md), [SRAM derivation](../../vlsr/presets/tile_derivations.py) and [controller routes](../../vlsr/presets/fabric/routes.yaml) | The `banked_45nm` array uses routed Gemmini compute ceilings and energy, stationary weight loading and characterized SRAM costs. Typed vector operations and FP32 emulation are explicit. Exponential service follows the FPnew instruction sequence and shares its arithmetic lanes. Controller routes use the declared track allocation and derived wire costs. |
| [Design defaults](../../vlsr/presets/fabric/design_defaults.yaml) and [serving latency](../../vlsr/presets/fabric/serving_latency.yaml) | An omitted batch and replica count each define one instance. The examples declare arrivals, horizon, priority and attainment where applicable. Per-request latency summaries use the shared 50th, 95th and 99th percentiles. |
| [Installed cost](../../vlsr/presets/fabric/cost.yaml) | The 45 nm manufacturing scenario uses a 300 mm wafer, 3 mm edge exclusion and 850 mm² reticle. Its central wafer cost is USD 3,000 with 0.3 defects/cm², clustering five and 90% wafer survival. Memory and package assembly use separately scoped purchase scenarios. |

## Mixtral expert routing

`vlsr design examples/serving/mixtral_experts.yaml --json-out mixtral.json` prices a two-token BF16 decode call across two 45 nm logic ranks. Each rank has two lateral HBM3 stacks on a silicon interposer. The standard's 16 Gb 12-high organization gives 16 channels of 12 Gibit each, or 24 GiB per stack. Each channel has 64 DQ pins. At 6.4 Gb/s per pin, the installed peak is 819.2 GB/s per stack and 1,638.4 GB/s per rank. Table 1 and §2.1 of the model paper give 32 layers, eight experts per layer and two experts per token. The example uses Apache-2.0 model metadata. [JEDEC JESD238A, High Bandwidth Memory DRAM (HBM3), §§2–3 and Table 4](https://www.jedec.org/document_search?search_api_views_fulltext=JESD238A), [JEDEC HBM3 announcement](https://markets.financialcontent.com/wedbush/article/bizwire-2022-1-27-jedec-publishes-hbm3-update-to-high-bandwidth-memory-hbm-standard), [Mixtral of Experts](https://arxiv.org/html/2401.04088#S2).

The illustrative histogram independently selects experts 0 and 1 or experts 4 and 5 for each token. The four equally likely outcomes give four assignments, three distinct experts in expectation, and an expected peak of three rows. Two assignments cross the fabric in expectation. Each sends an 8,192 B BF16 vector and an eight-byte expert ID and returns an 8,192 B vector. This gives 16,400 dispatch bytes and 16,384 return bytes per layer, with source and destination storage service and on-die delivery in both directions.

The example scopes mapped service to bandwidth and compute. HBM service uses the fully striped interface ceiling and the standard's prefetch size. Device command scheduling and PHY latency remain outside this comparison. The selected 6.4 Gb/s stack needs matching attachment energy and device dynamic and standby measurements for a complete energy estimate. Console and JSON report the available inputs and sensitivity. Exponentials issue range reduction, polynomial evaluation and scaling on the shared FPnew lanes. Thermal checks are disabled, and the declared 160 W per-rank limit still requires a complete installed-power ledger. The installed cost proxy prices two ranks and identifies its capital boundary. [Expert routing input and schedule contract](../../docs/EXPERT_ROUTING.md), [HBM energy evidence and scope](../../docs/DRAM_ENERGY.md).

Use `--detail` to see expert-kernel and transfer service, per-rank HBM residency, and the installed cost proxy for the selected compute and memory configuration.
