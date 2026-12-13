# Memory hierarchy tables

A design's memory is a ladder. The rung nearest the arithmetic is small, fast and cheap per bit; each rung
further out holds more and costs more to reach. Five numbers describe a rung well enough to reason about a
workload on paper: how much it holds, how fast it delivers, what a bit costs, how long the first word takes,
and which piece of silicon holds the cells. `noblewoods design CONFIG --memory-table` prints those five numbers
for every rung of one configuration, with the source of each.

The table types nothing in. Every number is either a field of the resolved hardware (the same object the
evaluator prices) or the evaluator's own charge for a small probe access. Change an input and the table moves
with it; a test perturbs tier energy and bandwidth and checks the change comes through.

```bash
noblewoods design examples/design/hbm_decode.yaml --memory-table            # one design, console
noblewoods design examples/design/hbm_decode.yaml --memory-table --json-out t.json
python -m noblewoods.derivations.memory_table fabric_hbm nvidia_h100_sxm    # catalog systems by name
python -m noblewoods.derivations.memory_table --write                       # regenerate the reference tables
```

`--write` regenerates [the reference tables](../derivations/memory_tables.md) for every catalog system, rate
preset and example design, and `data/derivations/memory_tables.json` beside it. A test regenerates two of them
and compares them with the committed file.

## The rungs

Rows are ordered nearest first, as the hardware lists its tiers. The class comes from declared structure, never
from a tier's name:

| Class | Rule |
| --- | --- |
| registers | the stationary operand registers of a characterized systolic array, or a nearest SRAM tier that holds partial sums |
| scratchpad | the first on-die SRAM tier after the registers |
| L2 / staging SRAM | a later on-die SRAM tier that another tier is staged through |
| SRAM banks | any other on-die SRAM tier |
| cache | a tagged, hardware-managed tier |
| bonded SRAM | an SRAM tier on a die bonded to the compute die |
| HBM, stacked DRAM, in-package DRAM, board DRAM | DRAM by technology and location |

Each table also lists the classes the configuration does not have.

## Capacity and installed bandwidth

These are the resolved tier fields, scaled to one rank: a `per_unit` tier (one SM's shared memory) is multiplied
by its unit count, and the per-instance values are kept beside the total. The provenance of each field is the
record `--inspect` prints (`hardware_provenance.evidence_for`): published, characterized, derived or asserted,
with its source text and inputs. For a fabric SRAM tier that source is the OpenRAM macro composition
(`backends/openram.py` over `data/openram/freepdk45.json`); for a cache tier it is `cache_tier.characterize`.

## Delivered bandwidth

Installed bandwidth is what the cells can do. What the compute sees is the slowest resource on the way. The
probe is one unloaded streamed tensor of \(N\) bytes (16 MiB, or the tier's capacity when smaller), read and
then written, with any staging tier's copy added by `evaluate.with_staging`. `mappers.base.transfer_times`
returns the seconds each resource is busy, \(t_r(N)\), at the evaluator's charged rate: the tier's port or timed
DRAM service (`dram_timing`), every link on the path, the controller burst port, clock-domain handoffs
(`clock_domains.charges`) and placed floorplan wires (`floorplan_traffic.placed_link_service`). Then

$$
B_\text{read} = \frac{N}{\max_r t_r(N)}, \qquad \text{binding} = \arg\max_r t_r(N).
$$

The JSON keeps every \(N / t_r\) so the second-slowest resource is visible too. For a timed DRAM tier it also
gives the DRAM model's own binding limit and its fraction of the rated pin bandwidth.

Intuition first: if the table shows a tier delivering a few percent of its installed rate, the cells are not
the problem; the named resource is. The reference tables state each such case in a sentence under the table.

## Energy per bit

The same probe is priced at the evaluator's copy boundary (`serving_transport.copy_energy_parts`, which yields
the charges of `copy_energy_terms` with labels). For a tier at the end of links \(\ell_1 \dots \ell_k\):

$$
E_\text{bit} = \frac{1}{8N}\Big(E_\text{device} + E_\text{controller} + E_\text{request}
  + \sum_{i=1}^{k} E_{\ell_i} + E_\text{handoff} + E_\text{placed} + E_\text{staging}\Big).
$$

- \(E_\text{device}\) is `evaluate._level_access_energy_pj`: the tier's read or write energy per bit on the
  bytes it actually moves (whole DRAM bursts), plus activation energy per page where the tier states it.
- \(E_\text{controller}\) is `dram_timing.controller_energy_pj`: the routed controller slice's energy per burst.
- \(E_\text{request}\) is the request packets on host-side request links: \(8 \cdot N \cdot r / g \cdot e_\ell\)
  for \(r\) request bytes per \(g\)-byte burst.
- A derived link is priced as \(e_\ell = e_\text{fixed} + \alpha\, e_\text{switch}\) at its characterized
  activity \(\alpha\). A workload evaluation uses the workload's own toggle rate instead, so the table's
  link energy is the reference point, not the workload's charge.
- A read from a tier whose stated energy already drives the link (an HBM device's I/O) pays only the host-side
  share \(s_\ell\) of the first link, `evaluate.read_host_share`; writes pay the whole link.
- A cache tier is priced on its hit path and adds the tag and replacement-state lookup once per line visit,
  \(E_\text{lookup} / (8 \cdot \text{line bytes})\), as `cache_traffic` charges it. Misses go to its next tier.

Each component carries the resource it belongs to; the device term is dissipated in the memory cells and the
controller term on the host die, so the table never charges memory power to the wrong die. A field the
hardware does not state (most GPU rate presets give no energies) stays missing and is named; it is never
filled in.

## Load-to-use latency

The device latency is the tier's own field: the read response at its port. The load-to-use latency is what the
compute waits for one access granule with nothing else in flight: the first beat at the compute endpoint from
`memory_completion.memory_paths` and `path_timing`, which walk controller request and response cycles, clock
crossings, DFI phase timing, link traversal and the device's first column access from its declared row state.
The JSON keeps the stage trace. A path that still lacks a characterized stage (an analog PHY endpoint, for
example) is marked with `*` and names the stage. A tier that states no latency and has no timed DRAM model
shows none.

## Stationary registers

A weight-stationary array holds one operand per lane in registers. With \(n\) arrays of \(R \times C\)
processing elements, \(m_f\) lanes per element and \(b_f\) bits per value in format \(f\):

$$
\text{capacity} = n\,R\,C\,m_f\,\frac{b_f}{8}, \qquad
B_\text{write} = \frac{n\,R\,C\,m_f\,b_f/8}{\lceil R / L \rceil / f_\text{clk}}, \qquad
E_\text{write} = \frac{w\, e_f}{b_f},
$$

where \(L\) is `weight_load_rows_per_cycle`, \(w\) the register writes per value (`mappers.base.weight_load_writes`:
one for a broadcast load, \(R\) for a shift chain) and \(e_f\) the routed register write energy
(`stationary_write_energy_pj`). Register reads are inside the routed multiply-accumulate energy, so the table
lists no separate read energy for them.

## Occupancy

`python -m noblewoods.derivations.memory_table CONFIG --occupancy` also evaluates the configuration and adds the
bytes the residency plan placed on each tier and the staging and scratch it reserved. KV pages split across
tiers by `kv_extent` when the placement declares `kv_pages`; serving graphs place stage homes with
`pool_residency` and report them in the serving result.

## Where the simplifications break

- The probe is unloaded and alone. Contention between tensors, read/write turnarounds in a mixed stream, and
  queueing behind other ranks appear only in a workload evaluation.
- The link energy is at characterized activity; real tensors toggle less or more (see the link activity and
  coupling derivations).
- A cache row is its hit path. Its effective cost per bit depends on the hit rate, which only the cache traffic
  model of a workload gives.
- Rows are per rank. Package- and system-level links between ranks are in the network tables, not here.
