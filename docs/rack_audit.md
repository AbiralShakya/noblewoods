# Rack audit: every constant in the network modules and their example configs

Audited 2026-12-20. "Sourced" means the source named beside the
value was opened and the value is in it, or the value is our own measurement file. "Definition" means a count or
unit conversion that is true by construction. "Unsourced" means neither, including values labelled as a
design budget or allocation.

## Result

* **The eight modules hold almost no physical constants.** network_levels, network_collectives, network_exchange,
  expert_collectives, pipeline_network, floorplan_network and fabric_collectives take every rate, energy, latency
  and power from the YAML. Their literal numbers are definitions (unit conversions, ring step counts, "2 passes
  for all-reduce", full duplex = 2 directions). ethernet.py cites IEEE Std 802.3 by clause for each framing and
  timing constant, and says where 802.3 gives no PHY energy or idle power rather than inventing one.
* **Code constants: 2 sourced (c; IEEE 802.3 §82.2.7), 2 unsourced assumptions (a half-rate forwarded clock and a
  link-die attribution of 1.0, both labelled in the code), the rest definitions** (table below).
* **Example YAML constants: 43 physical values; 16 sourced (all in the A100 NV4 system), 27 unsourced**, plus level
  geometry knobs (lanes, lengths, group sizes) that are design choices, not claims. The 27 are the
  conditional "design budget" numbers of the 45 nm toy networks: package_network_hardware.yaml,
  leaf_spine_network.yaml and two_rank_wire.yaml. They are labelled as budgets in their own `source` text, they set
  the existing tests' networks, and none of them reaches the rack model.
* **Removed:** nothing from the existing files. Deleting the toy budgets would break the tests built on them, and
  they make no claim about real hardware. **The rack layer's numbers** sit in `data/rack/components.yaml`,
  each with a source and a quote or an explicit assumption with a range. Nothing in the old toy YAMLs is reused.

## Code constants

| module | constant | value | status |
|---|---|---|---|
| network_levels | SPEED_OF_LIGHT_MM_PER_NS | 299.792458 | sourced (SI definition of c) |
| network_levels | WIRES_PER_EQUIVALENT_LANE | 1 | definition |
| network_levels | `children < 2` | 2 | definition |
| network_levels | direct-topology ports `min(2, side - 1)` | 2 | definition (two neighbours per ring axis) |
| network_levels | `signals / 2 * lane_rate` | 2 | definition (one TX, one RX signal per duplex lane) |
| network_levels | derived-lane FIFO clock `lane_rate / 2` | 1/2 | **unsourced**: half-rate forwarded clock assumed |
| network_levels | `thermal_attribution.link_die_fraction` default | 1.0 | **unsourced**: labelled "conservative attribution" |
| network_levels | `range(4)` package faces | 4 | definition |
| network_collectives | full-duplex leakage `x 2` | 2 | definition |
| network_collectives | uplink leakage `2 x` | 2 | definition (both ends) |
| network_collectives | p2p needs 2 ranks | 2 | definition |
| network_exchange | `tp > 2` grouping check | 2 | definition |
| expert_collectives | torus degree `min(n - 1, 2)` | 2 | definition |
| expert_collectives | delivery latency `2 x` | 2 | definition (request and return) |
| pipeline_network | _FLAT_RANKS_PER_PACKAGE, _FULL_PORT_SHARE | 1, 1.0 | definition |
| ethernet | 40GBASE-R alignment, 16,383 blocks between markers | 16,383 | sourced (IEEE 802.3-2015 §82.2.7, cited in code) |
| ethernet | 64B/66B, 256B/257B, `8e-9` | — | definitions (IEEE encodings, unit conversion) |
| floorplan_network | `_NS`, `1e9 / 8` | — | definitions (units) |
| fabric_collectives | POINT_TO_POINT_ROUNDS, all-reduce `2` passes, `length // 2` hops | 1, 2 | definition |

## Example configs

| file | constants | status |
|---|---|---|
| examples/systems/nvidia_a100_sxm4_80gb_hgx4.yaml | link 25 GB/s; 12 links/GPU; 4 links/pair | sourced (Ampere whitepaper pp.16-17; nvidia-smi topo -m and nvlink -s in a100_nccl_2_4gpu/env.txt) |
| same | all_reduce, all_gather, reduce_scatter, all_to_all: latency_us, latency_per_peer_us, bandwidth_efficiency (12 numbers counted as 4 rows) | sourced (fit on a100_nccl_2_4gpu nccl-tests; held-out error in docs/predictions/a100_nvlink_collectives.md) |
| same | latency_us 0.68 | sourced (LLMCompass fit, validation/llmcompass_a100/fit.json; the preset's own is 5.19 per link, Yao); unused by the collectives |
| examples/systems/package_network_hardware.yaml | copper attachment: reach 100 mm, 1 Gb/s/lane, 4 Gb/s/mm, 150 mm/ns, 8/10 framing, 20 ns endpoint, 5 pJ/line bit, 1 mW/lane idle | **unsourced** (design budget; the 5 pJ is a C V² ceiling from an assumed 10 pF and 1 V; 150 mm/ns from an assumed permittivity of 4) |
| same | endpoint: 4 KiB buffer, 16 Gb/s, 1 pJ/b, 1 Gop/s add, 1 pJ/add | **unsourced** (design allocation) |
| same | levels: lanes 8/4/4, lengths 25/50/75/100 mm, group sizes | design choices (knobs, not claims) |
| same | cabinet switch: radix 5, 16 Gb/s, 10 ns, 2 pJ/b, 0.1 W, 16 KiB | **unsourced** (design allocation) |
| examples/design/leaf_spine_network.yaml | spine: radix 2, 16 Gb/s, 10 ns, 2 pJ/b, 0.1 W, 16 KiB | **unsourced** (design budget); the leaf/spine *shape* cites the DGX B300 SuperPOD reference architecture |
| examples/systems/two_rank_wire.yaml | ring 1 GB/s, 0.02 us | **unsourced** (fixed transport comparison) |

## What the rack layer uses instead

`data/rack/components.yaml` (each entry names the document opened and quotes the line):

| quantity | value | source |
|---|---|---|
| NVSwitch (NVLink4) radix, bandwidth, lanes | 64 ports, 3.2 TB/s full duplex, 2 x 100 Gb/s per port | Ishii and Wells, Hot Chips 34 (2022), slides 6 and 8 |
| in-switch reduction traffic | "2N send, 2N receive" vs "N+1 send, N+1 receive", "~2x effective NVLink bandwidth" | same, slide 10 |
| DGX H100 domain | 8 GPUs, 4 NVSwitches, 900 GB/s per GPU (full duplex) | same, slides 2 and 16 |
| NVL72 domain | 72 GPUs, 1.8 TB/s per GPU, 130 TB/s | NVIDIA GB200 NVL72 page |
| Quantum-2 QM9700 | 64 x 400 Gb/s; 747 W typical (passive), 1,720 W max (active) | QM9700 datasheet; QM97XX user manual, Specifications |
| ConnectX-7 400G | 24.9 W typical (passive, PCIe Gen5 x16) | ConnectX-7 user manual, Specifications |
| NIC count | one 400 Gb/s port per GPU | Hot Chips 34 slide 16 ("8x 400 Gb/s ConnectX-7") |
| copper link energy | 0.644 + 0.0551 L pJ/b | data/serdes/loss_energy_fit.json (sourced fit, held-out median 28.8 %) |
| optical link energy | mean of liu2025_vlsi (3.51) and li2025_oe (3.07) + gangasani2025_lssc (< 1.1) pJ/b | data/serdes/sourced_links.json |
| tree latency form | logarithmic, same bytes as ring | Jeaugey, NVIDIA blog, 2019-02-04 |

**Assumptions the rack layer still carries (each labelled in the output):** NVSwitch power (not published in what
was read; QM9700 power scaled by SerDes lanes, ~374 W, range 0.5-1.5x); the NVL72 switch count (NVLink5 switch
not read); in-rack copper loss 15 dB (8-30 dB); passive copper reach 2 m (pending the serdes-optics COM result);
every latency term outside the NV4 board (transferred from our NV4 fit); switch port-to-port latency (not stated in
any NVIDIA document read).
