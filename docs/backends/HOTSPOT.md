# HotSpot thermal backend (`noblewoods/backends/hotspot.py`)

HotSpot 7.0 estimates steady-state temperatures from a physical layer stack and the
power dissipated in each region. The thermal check uses the stated junction-temperature
limits for the dies.

## What HotSpot does and what we use

HotSpot (University of Virginia, https://github.com/uvahotspot/HotSpot) builds a
thermal RC network of a chip stack and solves it. We use its **grid model** in
**steady state** with a **layer configuration file** (LCF: one entry per layer, each
with its own floorplan) and `-detailed_3D on`, which lets every floorplan block carry
its own conductivity (dies, mold, HBM, fill in the same layer). Under the LCF layers
HotSpot adds its package: a square spreader (lid) and a square heat sink base, and one
convection resistance from the sink to ambient spread over the sink area. Its direct
solver (SuperLU) is used.

Modelled: 3D conduction through every die layer, BEOL, bond and TIM, lateral spreading
in each layer, the spreader and sink (lumped periphery outside the die), and per-block
power. Not modelled (each stated in results through `source`):

* Steady state only. Transients (and therefore DVFS dynamics) are refused, not
  approximated: volumetric heat capacity is accepted but not used.
* Conductivities are constant: no temperature dependence (silicon 119 W/mK at 350 K is
  the baseline; 300 K / 400 K values move Tj by about ±0.25 K, see sensitivity), and no
  leakage-temperature feedback (HotSpot's leakage loop is off). The model is therefore
  linear in power, which `LinearResponse` and `max_power_scale` exploit.
* Primary heat path only: HotSpot's secondary path (C4, substrate, solder, PCB) is off,
  so the bottom of the stack is adiabatic. This overestimates Tj slightly.
* No second TIM between lid and heat sink / cold plate (HotSpot has none). Same omission
  for every tile, so comparisons are fair but absolute Tj is low by P x R_TIM2.
* The cooler is HotSpot's lumped one: r_convec spread uniformly over the sink base. A
  cold plate whose fins sit only over the die is better than that; the two liquid
  entries in `physical/hotspot/cooling.yaml` bracket it.
* Anisotropic materials (BEOL, bond layer, HBM stack) are given one isotropic
  conductivity (their vertical value).
* Grid cells straddling two materials get HotSpot's occupancy-weighted parallel mix.

### Pinned install and patches

`third_party/hotspot/install.sh [PREFIX]` (fresh Ubuntu 24.04, root or passwordless
sudo): installs `build-essential git ca-certificates libsuperlu-dev=6.0.1+dfsg1-1build1
libblas-dev=3.12.0-3build1.1` (versions checked after install; if Ubuntu has replaced a
pinned version the script stops, and `HOTSPOT_ALLOW_UNPINNED=1` installs the current one
and records it), clones `https://github.com/uvahotspot/HotSpot.git` at tag `v7.0` =
commit `9f92256f7a45db6057c809e94fcd224ddad9157a` (both checked), applies
`patches/*.patch`, builds with `SUPERLU=1`, and also builds the unpatched commit as
`hotspot-upstream` (used only to reproduce upstream examples). It writes
`PREFIX/hotspot.json` (commit, patch sha256s, binary sha256s, package versions,
compiler, platform, date, command).

Checked in a fresh `ubuntu:24.04` container (`data/hotspot/install_check.json`): 36 s
wall for the whole script (apt, clone, two builds of 12-15 s), and both binaries are
**bit-identical** to the host build (patched sha256 `f72b0a9d...`, upstream
`e4358b46...`), with identical example3 output. The backend finds the binary through
`$NOBLEWOODS_HOTSPOT` or `third_party/hotspot/install/bin/hotspot` and refuses a binary
whose sha256 is not in the manifest, or the unpatched one.

Two patches, both small and both checked:

* **0001 – detailed_3D vertical links (correctness).** Upstream detailed_3D mode links
  vertically adjacent cells through half of each cell's vertical resistance, and for
  the heat sink that resistance includes the cell's share of r_convec. It also uses the
  full (sink + convection) resistance from the sink to ambient. So the sink conduction
  and r_convec under the die are counted 1.5 times. On a 1D column this adds exactly
  0.5 x P x (R_sink + r_convec) (+13.6 K at 100 W in `check_1d`); on HotSpot's own
  example3 it raises block temperatures by 11-25 K. The patch gives the spreader and sink
  the node convention of HotSpot's standard grid model (node at the face toward the die),
  keeping upstream's detailed_3D convention for die layers. After it, the 1D column
  matches hand calculation to HotSpot's 0.01 K print, and an LCF/detailed_3D
  description of example2 reproduces upstream's standard (non-LCF) grid mode, which
  never had the bug, to 0.01 K on every block.
* **0002 – SuperLU options (speed).** The steady conductance matrix is symmetric and
  diagonally dominant; the patch selects a symmetric ordering (MMD on A'+A) with
  diagonal pivots preferred, about 3x faster than upstream's defaults. The environment
  variable `HOTSPOT_SLU_UPSTREAM_OPTIONS=1` restores upstream's options;
  `check_solver_options.py` shows identical grids either way.

Patch 0001 is checked for the configuration the backend generates (secondary path off,
no microchannels; both are fixed in `stack.config` / on the command line). Code reading
shows two other detailed_3D modes the backend never uses still mix node conventions:
microchannel layers (a fluid cell under the spreader still adds half the spreader's
resistance) and the secondary path (substrate/solder centre nodes at mid-layer, their
periphery nodes at a face).

HotSpot's iterative (non-SuperLU) build is not used: on the 1D column its Gauss-Seidel
stopping rule (per-iteration change < 1e-6 K) left a 0.6 K error, and in detailed_3D mode
it did not finish a 16x16 grid within minutes.

## How we drive it: the stack description

A **stack** (YAML; examples in `physical/hotspot/stacks/`) lists layers from the package
substrate (layer 0, farthest from the heat sink) to the layer touching the spreader
(normally TIM1). Two kinds of entries:

* `layer`: one HotSpot layer: `name`, `thickness_um`, default `material`, optional
  `regions` (rectangles with their own material and/or `power` key), `dissipates`,
  `junction`.
* `tier`: dies side by side sharing sub-layer boundaries, expanded into a BEOL layer, a
  thin **device layer** (where power is injected; its node is the junction), and the
  bulk silicon split into `bulk_sublayers`. `face: down` (device side toward the
  substrate: BEOL, device, bulk) or `face: up` (device side toward the sink: bulk,
  device, BEOL). A face-to-face 3D pair is a `face: up` tier, a `bond` layer, and a
  `face: down` tier. Each die gives its rectangle, its materials for the three parts,
  device-layer `blocks` with power keys (or `device_power` for the whole die), and
  optionally `bulk_power` (power spread through the bulk volume, e.g. DRAM in an HBM
  stack). Area of a tier not covered by a die is `fill` material (mold, gap fill,
  structural silicon).

**Power keys.** A region names the key it dissipates (`logic`, `sram`, `hbm_dram`, a
link PHY...). A key spread over several regions is split at uniform volumetric power
density unless `power_fraction` is given. Power maps passed to the backend are keyed by
these names. A key can also be placed where other keys are through `power_aliases`
(`{sram_bus: {logic: 1.0}}`: the link's transceivers sit in the logic die; fractions sum
to 1 and need a source or a listed assumption). A key with no region and no alias
raises, unless the stack lists it in `off_stack_power` (e.g. off-package LPDDR): then it
is accepted, reported, and not put on the die. Nothing is relocated silently, which
removes the old "off-package power charged to the compute die" error.

**Materials** (`physical/hotspot/materials.yaml`) carry conductivity and a `source`
quoting the page that states it, or are derived visibly (`derive:` kinds `bond_layer`:
Cu pads in a dielectric, parallel columns; `series`: a stack of layers, e.g. an HBM
stack; `parallel`; `area_resistance`: k = t / R'' from a datasheet resistance).
**Coolers** (`physical/hotspot/cooling.yaml`) give spreader and sink geometry,
r_convec and the ambient/inlet temperature.

**Sources and assumptions.** Every record follows the base branch's rule: its `source`
covers its numeric fields except those under `assumptions: {field: justification}`,
each saying why the value is used and how it will be replaced. Vague justifications
("typical", "TBD", "from literature", "assumed") are rejected. Every result returns
`source.sources` and `source.assumptions`, the full list of what it relied on.

Generated files (`render_inputs`): one `.flp` per layer (blocks plus fill blocks that
complete the footprint; every block carries its VHC and resistivity), `stack.lcf`,
`stack.config` (every package/cooler value written explicitly: no HotSpot default is
relied on for anything that changes a steady result), `power.ptrace`. Inspect them with

```bash
python physical/hotspot/generate.py physical/hotspot/stacks/tile45_3d_sram_on_top.yaml \
  --cooler air_hotspot_ref --power logic=80 --power sram=20 --out /tmp/hs_tile --run
```

## API (how the evaluator should call it)

```python
from noblewoods.backends import hotspot as hs

stack = hs.load_stack("physical/hotspot/stacks/tile45_3d_sram_on_top.yaml",
                      hs.with_cooler("air_hotspot_ref"))           # or stack_from_dict(d)
power = {"logic": 80.0, "sram": 20.0}       # W for every power key of the stack (0.0 explicitly); keys the stack
                                            # declares off_stack_power (e.g. lpddr in example_25d_hbm) are reported only

res = hs.steady_state(stack, power)
# res["tmax_c_by_layer"], res["tmean_c_by_layer"], res["hotspot_by_layer"][layer] = {x_mm, y_mm, t_c},
# res["tmax_c_by_region"], res["tmax_c_by_group"], res["tj_max_c"], res["tmax_c_spreader"], res["tmax_c_sink"],
# res["power_w"] (on/off stack), res["source"] (backend, HotSpot commit, patches, binary sha256, input sha256s,
# command, platform, date, sources, assumptions, derived materials)

s = hs.max_power_scale(stack, power, tj_max_c=105.0)                # float; > 1 means headroom
s = hs.max_power_scale(stack, power, {"logic": 105.0, "sram": 95.0})  # limit keys: tier, layer, "layer/region"
                                                                      # or power key (cells of its regions)
rep = hs.max_power_scale_report(stack, power, 105.0, fixed_power_by_block={"sram": 5.0})  # + limiting key, margins

resp = hs.LinearResponse(stack)       # one HotSpot run per power key (1-7 s each for these tiles) ...
resp.steady(power); resp.max_power_scale(power, 105.0)   # ... then any power map in milliseconds, exact

hs.limit(hw, power_by_unit)           # thermal slot: hw.meta["hotspot"] = {"stack": path, "cooler": name, "tj_max_c": ...};
                                      # MemoryLevels with location "off_package" are treated as off-stack power
```

* `max_power_scale` follows the brief (bisection): two HotSpot runs give the scaled and
  fixed temperature fields, bisection on their superposition finds the scale to 0.01 K,
  and a third run at that scale confirms it (raises if the model were not linear).
  `LinearResponse.max_power_scale` gives the same number in closed form; use it in sweeps.
* The thermal slot returns an allowed power scale; the evaluator clips at 1 and decides
  what scaling power means (DVFS, bandwidth throttle) under its symmetric-policy rule.
* Failures raise: `HotSpotNotInstalled` (no binary / stale binary / unpatched),
  `HotSpotRunError` (HotSpot exit or output mismatch), `StackError` (missing field, no
  source, unknown or unplaced power key, overlapping regions, vague assumption).

### What the evaluator must provide (proposed spec additions, not made here)

The geometry HotSpot needs does not fit `PackageSpec.area_mm2` / `ThermalSpec.max_w_per_mm2`.
Proposal, following the `source` / `assumptions` rule:

```yaml
package:
  kind: 3d
  area_mm2: 101.745
  thermal_stack: physical/hotspot/stacks/tile45_3d_sram_on_top.yaml   # dies, rectangles, layers, materials
  cooler: air_hotspot_ref                                             # name in physical/hotspot/cooling.yaml
  source: "die areas: arch/tile.py build_tile(...) run, see physical/hotspot/make_tiles.py"
thermal:
  model: hotspot                       # thermal backend name; max_w_per_mm2 stays None
  tj_max_c: {logic: 105.0, sram: 105.0}  # keys: tier, layer, layer/region or power key of the stack
  policy: throttle
  source: "..."                        # the device's stated junction limit
  assumptions: {}
```

and a mapping from evaluator power entries to stack power keys: by default the
`ComputeUnit.name`, `MemoryLevel.name` and link names, with every `MemoryLevel` whose
`location` is `off_package` listed in the stack's `off_stack_power`. Per-unit power must
be average power over the step (energy / step time), split into dynamic and leakage
where the evaluator has both (both are dissipated where the unit sits).
A link's power is dissipated in the dies at its two ends; the required `link_die_fraction` for thermal accounting maps onto a
`power_aliases` entry, e.g. `{sram_bus: {logic: f, sram: 1 - f}}`.
`PackageSpec.static_power_w` (added in d7c04fa) has no location: pass it under its own
key and give the stack a `power_aliases` entry that spreads it over the dies (its
fractions are an assumption until per-die leakage is known), or declare it off-stack;
the backend refuses to drop it.

Every stack power key must appear in the power map (0.0 explicitly), so a unit the
evaluator forgot is an error rather than a silent 0 W. Results carry `warnings`, e.g.
for a region smaller than one grid cell (its temperature is then that cell's average).

## Stacks drawn from a HardwareSpec (`stack_from_hardware`)

`hs.stack_from_hardware(hw, cooler, assume=None, order=None)` builds the layer stack and
floorplan from the spec itself (`stack_dict_from_hardware` returns the YAML-ready dict):

* **From the spec:** `package.kind` and `package.area_mm2` (the compute die); compute units'
  and memory levels' `area_mm2`; each level's `location` — `on_die` levels are blocks on the
  compute die, `stacked_3d` levels are dies in the compute die's stack, `package_25d` levels
  are dies beside it on a silicon interposer, `off_package` levels are `off_stack_power` —
  and `technology` (SRAM, DRAM, HBM).
* **Power keys are the spec's unit and level names** (`mxu`, `vpu`, `acc`, `sram`, `dram3d`,
  `hbm` on the 45 nm tiles), so the evaluator's power by unit and level maps 1:1. Units and
  levels without `area_mm2` (here `vpu`, `acc`) share the compute units' blocks (a region
  may carry several keys; each key spreads at uniform density over every region that lists
  it). Link power still needs a placement rule (`power_aliases` or the evaluator's
  `meta.thermal_attribution.power_keys`), now targeting these keys.
* **Everything the spec does not state is a declared assumption**
  (`physical/hotspot/generator.yaml`, read as `GEN_ASSUMPTIONS`; the same values and reasons
  as the hand-written tiles, each with a `source` or an `assumptions` entry): die thicknesses (150 µm against the
  TIM, 50 µm for TSV dies), BEOL, device layer, bond, interposer and micro-bump thickness,
  the 0.5 mm die gap, fills, the HBM outline (11 × 11 mm, not in the spec) and height
  (720 µm, Samsung), the 3D die order (non-SRAM stacked levels below the compute die, SRAM
  above it; `order=` overrides), which die faces which way, the slab layout of on-die
  blocks, spreading of HBM power through its stack volume, a silicon spacer on columns
  shorter than the tallest die (flat TIM), and the grid rule. Each lands in the stack's
  `assumptions` as `generator.<name>`, and `assume={...}` replaces any value ("caller
  override").
* **Checked:** given the hand-written tiles' areas (logic 101.745 mm², SRAM 87.242 mm²,
  locations on_die / package_25d / stacked_3d, and a DRAM level), it reproduces all five
  hand-written stacks (`tile45_2d`, `tile45_25d`, `tile45_3d_sram_on_top`,
  `tile45_3d_logic_on_top` with `order=["sram", "compute"]`, `tile45_3d_logic_on_dram`):
  identical layer thicknesses, junction flags, footprint and grid, and identical material
  and power key at every sampled point of every layer
  (`tests/test_backend_hotspot.py::test_stack_from_hardware_reproduces_hand_written_tiles`);
  HotSpot gives the same temperatures to 0.01 K
  (`test_generated_tile_matches_hand_written_temperatures`).

### Thermal inputs for a design

Set `thermal.model` to `hotspot` and give a cooler and junction limits for the layout being evaluated. HotSpot uses device areas, placements, heat-source assignments and the cooling stack. Use a stack YAML for assemblies whose relative die positions or physical heat map differ from the geometry the generic stack builder can construct.

## Validation

Scripts in `validation/thermal/`, outputs with provenance in `data/hotspot/`.

<!-- BEGIN:validation -->
| check | against | range | result |
|---|---|---|---|
| 1D column, 7 layers (device, bulk Si, BEOL-like 1.4 W/mK, bond, 2nd die, TIM) + spreader, sink, r_convec; power in the bottom or the middle die | hand-computed series resistance | 100 W, 35 K rise, every layer node | patched: max error 0.011 K (HotSpot prints 0.01 K); upstream detailed_3D: +13.61 K (predicted 0.5 x P x (R_sink + r_convec) = 13.62 K) |
| 3D spreading: 10 W on a 2 x 2 mm source (centred and near a corner) of a 10 x 10 x 0.5 mm silicon plate, uniform h below | exact Fourier-series solution (Muzychka, Culham & Yovanovich 2003) | source rise 29-40 K | source-mean error 1.23-1.40 % at 50x50 cells / 4 sub-layers, 0.39-0.40 % at 100x100 / 16; peak 0.57-0.60 % -> 0.19-0.22 % (HotSpot slightly hot, converging) |
| HotSpot example3 (2 dies + 2 TIMs, LCF, detailed_3D) rebuilt by our generator | the distribution's own files, same upstream binary | 42 blocks | max difference 0.00 K (identical); patch 0001 moves these blocks by -24.6 to -11.3 K |
| HotSpot example2 (EV6, 2D) written as LCF + detailed_3D | upstream's standard grid mode (no LCF), which does not have the detailed_3D package bug | 30 blocks, up to 69.6 C | patched: +0.00 to +0.01 K; upstream detailed_3D: +6.24 to +21.01 K |
| HotSpot examples 1-4 (block, grid, 3D LCF, detailed 3D) | run as shipped (steady state) | all blocks | reproduced; max block 69.86 / 69.63 / 96.27 / 116.75 C; block vs grid model on the same chip agree to 0.23 K at the max |
| patch 0002 (SuperLU ordering) | upstream SuperLU options, same binary | 5 tile stacks, every cell | max difference 0.00 K; solve time 8-19 s -> 2-7 s |
<!-- END:validation -->

Numerical choices (`validation/thermal/sensitivity.py numerics`, `data/hotspot/convergence.json`):

<!-- BEGIN:convergence -->
Numerics (hottest junction, °C, 100 W in the logic die, air_hotspot_ref; change vs base)

| case | tile45_2d | tile45_3d_sram_on_top |
|---|---:|---:|
| base | 71.86 | 75.52 |
| grid_x0.5 | +0.00 | -0.01 |
| grid_x2 | +0.00 | +0.00 |
| bulk_sublayers_1 | +0.00 | +0.00 |
| bulk_sublayers_4 | +0.00 | +0.00 |
| device_um_0.5 | +0.01 | -0.01 |
| device_um_5.0 | -0.01 | +0.01 |
<!-- END:convergence -->

`data/hotspot/tier_convergence.json`): the 3D tile preset with its SRAM level in 2 and in 4 tiers, 100 W spread
over the device area (HBM 0 W), one HotSpot steady-state solve each.

| tiers | grid (short side) | bulk sub-layers | hottest junction °C | change vs 64 / 2 K | solve s |
|---:|---:|---:|---:|---:|---:|
| 2 | 64 | 2 | 72.69 | +0.00 | 425 |
| 2 | 64 | 1 | 72.69 | +0.00 | 134 |
| 2 | 32 | 2 | 72.68 | -0.01 | 18 |
| 2 | 32 | 1 | 72.68 | -0.01 | 11 |
| 2 | 16 | 2 | 72.67 | -0.02 | 1.0 |
| 2 | 16 | 1 | 72.67 | -0.02 | 1.0 |
| 4 | 64 | 2 | 79.44 | +0.00 | 494 |
| 4 | 64 | 1 | 79.44 | +0.00 | 351 |
| 4 | 32 | 2 | 79.41 | -0.03 | 72 |
| 4 | 32 | 1 | 79.41 | -0.03 | 37 |
| 4 | 16 | 2 | 79.30 | -0.14 | 1.6 |
| 4 | 16 | 1 | 79.30 | -0.14 | 0.8 |

The generator's defaults are now 32 cells on the short side and one bulk sub-layer
(`physical/hotspot/generator.yaml`): within 0.03 K of 64 cells, and 13-39 times faster per solve than 64 cells
with 2 sub-layers (11-37 s instead of 425-494 s). Sub-layers change nothing here (0.00 K), and the solve time
grows with the number of tiers drawn, so k-tier sweeps stay tractable. 16 cells stays within 0.14 K and is
another 11-46 times faster; use `stack_from_hardware(assume={"grid": [rows, cols]})` for it.

## Open items

* **Wiring and spec fields.** `noblewoods/backends/__init__.py` registration, the
  proposed `PackageSpec.thermal_stack` / `cooler` and `ThermalSpec.model` / `tj_max_c`
  fields, and the power-key mapping are for the lead to decide; until then `limit()`
  reads `hw.meta["hotspot"]`.
* **Floorplan geometry.** Replace the generated rectangular blocks with a device-level heat map when the physical layout is available. Include matrix, SRAM and PHY regions where their dissipation is known.
* **Assumptions to replace** (all listed in each result's `source.assumptions`): BEOL
  conductivity (imec 3 nm stack) and thickness (matched to a 28 nm measurement), bond
  pad geometry and thickness, die thicknesses, fill material around a smaller 3D die
  (dominant: +33 K if mold), interposer and micro-bump layers, the HBM stack outline and
  internal stack, the cold plate's heated-area behaviour, ambient/inlet temperature, and
  the junction limits (105 °C here is a scenario value).
* **Not modelled:** TIM2, the secondary heat path, temperature-dependent conductivity
  and leakage feedback (a leakage-temperature loop would make the model nonlinear;
  `max_power_scale` would then need HotSpot runs inside the bisection, which its
  structure allows), transients, microfluidic cooling (HotSpot 7 supports it; not used).
* **Grid resolution.** For the tiles (uniform power per die) half and double resolution
  and 1-4 bulk sub-layers change Tj by ≤ 0.01 K. For small hot blocks resolution
  matters: on the 2 mm source of the spreading check HotSpot reads 1.2-1.4 % hot at
  0.2 mm cells and 4 sub-layers, 0.4 % at 0.1 mm and 16. When the evaluator adds
  block-level power maps (MAC array, SRAM banks, PHYs), check them against a doubled
  grid.
* **HotSpot upstream.** Patch 0001 fixes a correctness bug in upstream's detailed_3D
  mode; worth reporting to hotspot@virginia.edu.

## Files

| path | what |
|---|---|
| `noblewoods/backends/hotspot.py` | stack model, YAML builder, `stack_from_hardware`, HotSpot file generator, runner, parser, `steady_state`, `max_power_scale(_report)`, `LinearResponse`, `limit` |
| `third_party/hotspot/install.sh`, `versions.env`, `patches/` | pinned install and the two patches |
| `physical/hotspot/materials.yaml`, `cooling.yaml` | sourced materials and coolers |
| `physical/hotspot/make_tiles.py`, `stacks/tile45_*.yaml` | the 45 nm tiles (generated), `stacks/example_25d_hbm.yaml` (logic + 2 HBM stacks, hand-written, assumptions listed) |
| `physical/hotspot/generate.py` | write / run HotSpot inputs for any stack |
| `physical/hotspot/generator.yaml` | every value `stack_from_hardware` uses where the spec states nothing, sourced or a declared assumption |
| `validation/thermal/*.py` | 1D check, 3D spreading vs exact solution, example reproduction, solver-option check, rule comparison, sensitivity/convergence, table renderer |
| `data/hotspot/*.json` | results with provenance (noblewoods commit, command, HotSpot manifest, inputs); `install_check.json` is the fresh-container install |
| `tests/test_backend_hotspot.py` | offline tests always; HotSpot tests skip when it is not installed |

Python dependencies: `pyyaml` (already a project dependency); the validation scripts
use only the standard library plus `pyyaml`; `make_tiles.py` imports `arch/tile.py`
(needs `numpy`, already a dependency) only to regenerate the tile YAMLs.
