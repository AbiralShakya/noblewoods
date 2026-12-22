# Process packs

A process pack is one YAML file that names every process-dependent input the evaluator reads. Code reads process data
only through `vlsr.techpack.data_file(role)`, so swapping the pack swaps the process; nothing else changes.

```
data/techpacks/freepdk45.yaml    default: FreePDK45 devices, NanGate45 cells, OpenRAM macros (the historical files)
data/techpacks/asap7.yaml        ASAP7 predictive 7 nm: routed compute, SRAM column and upper-metal wires
```

## Selecting a pack

- In a design: `hardware.process: asap7` (a pack name or a path to your own pack YAML), with the compute die's
  `node: asap7`. A die's node alone selects no pack, so a node without SRAM characterization is still refused
  rather than silently carrying 45 nm macros.
- In Python: `vlsr.run(model, chip, process="asap7")` (also sets the compute dies' node), or
  `with vlsr.techpack.use("my_pack.yaml"): ...` around any evaluator call. `process=` is for chips built from VLSR's
  circuits: a vendor preset refuses it, and a chip spec takes only packs of its own node.
- The default pack changes nothing: the 45 nm reference design compiles and evaluates to the same bytes as before packs
  existed (`tests/test_techpack_golden.py`).

A result evaluated under a non-default pack carries `result["techpack"]`: its name, label, and the roles it carries
from another process.

## Writing your own

Copy `data/techpacks/freepdk45.yaml` and change the `runtime` block:

```yaml
schema: vlsr.techpack/2
runtime:
  name: my_n5
  node: my_n5                    # a node in vlsr/presets/fabric/process_nodes.yaml (routed compute, wires)
  silicon_tech: my_n5            # device and wire preset (silicon/presets) for links and repeaters
  label: "Our N5 characterization, rev 3"
  files:                         # role -> path under data/; each reader validates its own schema
    openroad.gemmini_blocks: my_n5/gemmini_blocks.json
    openroad.fpnew: my_n5/fpnew.json
    openram.temperature_leakage: my_n5/sram_leakage.json
    ...
  carried: [derivations.pdn]     # roles still borrowed from another process; reported with every result
  attachment_technology: 45nm    # optional: off-die PHY lanes priced on this wiring technology
  sram_technology: {openram: freepdk45, wiring: 45nm}   # optional: SRAM macros carried from a characterized process
  carried_technology: 45nm       # optional: the wiring the carried PDN pad study was solved on
```

The roles: `openroad.gemmini_characterization`, `openroad.gemmini_blocks`, `openroad.fpnew`, `openroad.parallel_lane`,
`openroad.clock_handoff_record`, `openroad.clock_handoff_proxy`, `openroad.clock_gate`, `openroad.clkbuf_x3`,
`openroad.buffers`, `openroad.clock_rules`, `openroad.logic_temperature_leakage`, `openroad.inverter_nominal`,
`openroad.cell_internal_energy`, `openroad.bus_wire_reference`, `openroad.async_fifo`, `openroad.pulp_fifo`,
`openroad.pulp_fifo_split`, `openram.temperature_leakage`, `derivations.pdn`.

Below the runtime block, `design_constants` and `process_files` list the process's characterized constants with value,
unit, source and status (`pack.constant(id)` reads one), as written by the characterization flows.

## The ASAP7 pack today

What is ASAP7's own: the routed Gemmini 4×4 meshes and FPnew bank (OpenROAD, ASAP7 r1p7), the SRAM column and the
upper-metal wires (`data/process_nodes/asap7.json`), and the device constants. What is carried from 45 nm, and listed
in every result: SRAM macros (no ASAP7 OpenRAM table), off-die PHY lanes, the PDN pad study, and the runtime cell and
clock files. A 64×64 matrix is built as a 16×16 grid of the routed 4×4 mesh without pricing the wires between meshes,
so ASAP7 matrix energy is a lower bound. The routed ASAP7 cores close at 4.5 ns (0.222 GHz): the flow was not
timing-optimized. See `docs/results/asap7_first_result.md`.
