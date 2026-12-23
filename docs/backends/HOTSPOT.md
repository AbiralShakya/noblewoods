# HotSpot thermal backend (`vlsr/backends/hotspot.py`)

> The validation scripts this page names (`check_solver_options.py` and those under `validation/thermal/`) and
> `tests/test_backend_hotspot.py` are not part of this repository. Their outputs are in `data/hotspot/`.

`vlsr design` checks steady-state junction temperatures with HotSpot 7 on physical
package declarations. HotSpot takes the per-chip energy ledger and the evaluated stage
interval. The generated package retains the installed die and memory instances, rank count,
and declared floorplan coordinates and orientations. Without a floorplan, it places blocks
by area, bonds vertical devices over their hosts, and puts lateral memory beside its host.

Run `vlsr design examples/design/causal_attention.yaml` for a small case, or use
`examples/design/hbm_floorplan_decode.yaml` to exercise package-frame placement. The solver
requires the patched executable from `third_party/hotspot/install.sh`. `VLSR_HOTSPOT`
can point to the executable in another installation.

The report gives the spatial peak and mean for each junction layer and die, the hotspot
coordinates, the corresponding temperature limit, and the margin. The `thermal` record in
JSON includes the block powers, off-package heat, and reconciliation with the final stage
energy ledger. Its other layer temperatures describe those layers over the package footprint.
`thermal.max_w_per_mm2` compares average die power density to a screening budget. HotSpot
makes the junction decision independently of that screen.

A package without a named cooler uses declared default heat-removal budgets. The primary
path runs from the junction through the device and stack layers, an equivalent thermal
interface, copper lid and sink base, and the sink-to-coolant boundary. The equivalent
interface resistance includes contacts. The board side is adiabatic. The generated package
uses a uniform inlet and trades local spreading against the declared layout. The results
list the default dimensions, ambient, interfaces, material conductivities and junction
budget. Set `options.assumption_sensitivity: true` to replay the published perturbations
through the same feedback and clock search. The sensitivity records give the clock, margin,
qualified rate change and installed stage energy. Replays share the thermal time budget and
mark exhausted cases in the result.

By default, an over-limit estimate is infeasible. A `thermal.policy: throttle` design tests
lower scheduled clocks within the supported clock range and keeps a point only after the
junction and electrical checks pass at that point. It is the fastest such clock to 1/128 of the rated one
([clock_search.md](../results/clock_search.md)). `thermal.tj_max_c` accepts `"*"` as a
common budget in the generated package. Diagnostic exclusions are available through
`options.exclude_terms`.

The SRAM balance uses the upper normalized response of the sampled OpenRAM FreePDK45
macro at 25–85 °C. It normalizes every sampled process and voltage curve separately at
the compiled reference temperature and replaces the static ledger term at each block.
The power bracket includes interior extrema of this response. The transfer assumes
the supplied absolute reference watts for the installed macro. Temperatures outside
the characterized range give an indeterminate leakage assessment. Routed 45 nm logic
uses the largest normalized temperature change among sampled
Nangate inverter and flop states at nominal voltage. This response is an approximation
for the remaining cell families. DRAM geometry, die thickness, active faces, and missing
spatial power data are scoped assumptions. A wafer with reticle stitching requires a zoned
cooling model and per-reticle heat ledger. Serving reports describe stage averages, with
joint repeated-schedule and transfer heating outside that qualification.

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

`data/hotspot/install_check.json` records a reproducibility check of the build used
for the archived thermal examples. The backend finds the binary through
`$VLSR_HOTSPOT` or `third_party/hotspot/install/bin/hotspot` and refuses a binary
whose sha256 is not in the manifest, or the unpatched one.

The manifest is `hotspot.json` one level above the binary's `bin/` folder. It must record
`tool` (`HotSpot`), `version` (`7.0`), `tag` (`v7.0`), `commit`, `make_flags`
(`SUPERLU=1`), `packages`, `patches` (name and sha256 of each repository patch) and
`binaries.hotspot.sha256` and `binaries.hotspot.patched` (`true`). An install that lacks
any of these fields, such as one written by an older script without `tag`, is refused with
a message naming the missing fields; rerun `third_party/hotspot/install.sh [PREFIX]` and
set `VLSR_HOTSPOT` to `PREFIX/bin/hotspot`.

The installer applies these patches in order.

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
* **0003 – SuperLU transient factor reuse.** For a fixed conductance matrix `G`,
  cell heat capacities `C`, and sample width `h`, the backward-Euler system has
  matrix `G + C/h` and right-hand side `P + C T_previous/h`. HotSpot factors the
  matrix once and uses SuperLU's `dgstrs` for every sample with the same matrix.
  It rebuilds the right-hand side at every sample and invalidates the factors on
  a change of sample width or a rebuild of the thermal model. Conductivity updates
  continue to use the declared material curves.
* **0004 – SuperLU steady factor reuse.** For a fixed thermal grid, HotSpot
  solves the steady equations `G T = P + P_ambient` with the same SuperLU
  options for each power trace. It factors `G` on the first trace and applies
  `dgstrs` to each subsequent right-hand side. The backend starts a fresh
  session if any rendered non-power input, trace header, solver setting, or
  executable or linked-library identity changes. Each trace uses the original
  HotSpot power mapping and output routines. The same solver budget applies
  to each request.

Run the installer again to enable steady reuse. Its manifest authenticates the
four-patch build. Existing two- and three-patch builds remain supported, and carry
their own executable and patch hashes in result provenance.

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

**Sources and assumptions.** Each record's `source`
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
from vlsr.backends import hotspot as hs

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
* The standalone fixture API returns allowed power scale. Physical designs qualify the scheduled shared-clock operating point.
* Failures raise: `HotSpotNotInstalled` (no binary / stale binary / unpatched),
  `HotSpotRunError` (HotSpot exit or output mismatch), `StackError` (missing field, no
  source, unknown or unplaced power key, overlapping regions, vague assumption).

### Explicit stack fixtures

The standalone solver accepts fixture layer geometry and a power map keyed by the
stack's declared power keys. Supply every power key, including zero-watt blocks.
For junction limits, use a common value or name the tiers, layers, regions or power keys
under study. Physical design qualification generates its own geometry and power map.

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

### Cooling inputs for a design

Use `hardware.cooling.cooler` to choose a named boundary that covers the package
outline. The compiler keeps placement, leakage feedback, power ownership, and junction
limits from the design. Use `thermal.ambient_c` to set the inlet explicitly. A fitted
named boundary and a declared floorplan can be used together. Layer and die names are
validated before the solver starts.

The generated stack uses the declared junction limits or the modeling boundary in
`vlsr/presets/fabric/thermal.yaml`. The same geometry and limit validation is
available without running the solver through `HotSpotThermal.validate_stack`.
With aggregate package idle power, `package.static_on_die_fraction` identifies
the portion dissipated by the logic die. Under
`meta.thermal_attribution.package_static_residual`, declare where the rest is
dissipated in `destinations` and cite the characterization or derivation in
`source`. Use a placed non-logic
thermal key, `off_stack`, or a mapping of these keys to fractions summing to one.
The wafer model accepts `off_stack` for heat outside its reticles. All of the
idle power still counts toward the installed electrical supply load.

Zoned wafer studies declare `hardware.cooling.wafer_zones`. Each zone provides reticle
rows, an inlet upper budget, and area-normalized through-plane resistance. The reduced
model reports placed stitch and gateway heat and the steady reticle temperature envelope.
Each zone can declare `local_rise_bound_k_per_w` from its physical spreading analysis.
The result adds the largest local rise to the reticle envelope and uses the upper
in-domain leakage model. Without this bound for every zone, wafer junction qualification
is unavailable.
Serving graphs and routed expert schedules report joint thermal qualification separately
from the nominal service estimates.

## Validation

The outputs, with provenance, are in `data/hotspot/`. The scripts in `validation/thermal/` that made them are not part
of this repository.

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

The archived convergence table describes uniform tile power. In design results, a
junction margin near the screening window triggers mesh refinement on the solved leakage
map. The result records each tested grid and the peak change. Successive-grid uncertainty
that overlaps the junction limit leaves the operating point unqualified. A hotspot
coordinate marks the center of the source rectangle's intersection with the hottest grid
cell. The result also gives the grid cell center and resolution for interpreting that
coordinate.

HotSpot executes each subprocess in a fresh directory and reports hashes of the exact rendered
inputs, the binary, and its patches. The process-local cache reuses grids for identical
inputs, binary and solver options after the grid shape and temperatures pass validation.
Setting `VLSR_HOTSPOT_CACHE` to a directory also stores those grids on disk under the
same key, shared between processes. A stored grid is validated again before reuse, and an
unreadable or invalid entry is solved again.

Package assessments with constant conductivity answer each steady request through
`superposed_steady`. Its anchors and fields belong to one `PackageThermal.assess` call (and
so to one sensitivity replay case), never to the process, so a result and its provenance do not
depend on which designs, cases or threads ran earlier in the same process. A request is solved
exactly when it differs from every stored exact solve (anchor) of the same stack in that
assessment in too many keys without a unit-power field. Otherwise it
is the anchor plus, for each changed key, the power change times that key's field (one exact
solve at 1 kW on the key alone). The steady state is a direct sparse solve that is linear in
power, so the only error is the printed grid resolution: at most 0.005 K from the anchor and
5e-6 K per watt of change per key (at most 0.010 K on every example junction). The number of
fields allowed for one request grows by one with each exact solve forced by missing fields, so
a long leakage iteration ends with a field for every key. Only exact solves are shared between
assessments, through the grid and disk caches above. Such results carry
`source.method` and `source.superposition` (anchor power, probe watts and the input hashes of
every field used). Independent unit-power solves run concurrently, up to
`VLSR_HOTSPOT_JOBS` processes (default: at most 4 usable cores). Transient and
conductivity-coupled solves always run exactly. The qualification budget is charged one projected
exact solve of the request's mesh before each request, however it is answered (exact solve,
grid cache, disk cache or fields), so caching never changes where a budget runs out.
An install manifest identifies the supported
release, patches and sparse-solver build. The qualification budget is projected solver seconds, never elapsed time, so
every host and load reaches the same verdict. Each requested solve is charged the time projected
for its mesh along a power law through two measured anchors of the generated `fabric_hbm`
package (57 layers plus spreader and sink) with HotSpot 7.0 on idle 8-core cluster nodes: the
32 x 32 mesh (60,416 cells) at a median 4.5 s over 96 solves and the 64 x 64 mesh (241,664
cells) at 133 s. One package assessment, including its feedback and clock search, may charge 180
projected solver seconds. The budget is per package assessment: the component and logic
temperature repricing loop runs up to 6 trials plus the final pricing, so up to 7 assessments
of 180 s each. The clock search halves the clock at most 8 times until the limits are met, then raises
it to the fastest that still meets them: two or three more trials where the limit is power or heat, 6
at most, and only while the budget covers another trial and as much again. Each rejected trial faster than the
chosen clock is repriced by its own loop of up to 6 assessments, so one evaluation takes at most
6 + 14 x 6 + 1 = 91 assessments of 180 s each, unless the caller passes one budget for all of them (as a
parameter sensitivity replay does). A mesh above 350,000 cells is refused before it runs. An explicit
sensitivity request has a separate budget of 3,000 projected solver seconds across the thermal
default matrix, with up to 1,800 per replay case for leakage iteration on the finer mesh. It
runs up to two independent replays at once and starts the finest-grid case first. A refused or
exhausted solve names the solve and the projected seconds left. A host hang guard (20 times the
projected seconds, at least one hour) only stops a stalled process: it publishes no thermal
result and no verdict and is reported as an error. A subprocess resource limit caps virtual
address space and output file size.

### Mesh resolution of the default thermal model

The default package mesh is `grid_short_side: 16` (a 32 x 32 square grid over the sink
footprint for the examples). Leakage iterations at that mesh are answered through
superposition. `tests/test_backend_hotspot.py::test_superposed_steady_matches_exact_solves`
checks superposed layer maxima and every grid cell against exact solves of the same stack
to within two printed grids (0.011 C). No committed generator compares mesh resolutions per
example, so this guide gives no per-example mesh-change figures.

The package assessment reports `grid_evaluations`, the number of successful grid requests
across its package groups. Each steady conductivity step counts once, and a transient trace
counts once for the entire series. The leakage feedback reports `solve_evaluations` for
completed package solves in that balance and `bracket_reuses` for unchanged power maps
reused within the same bracket side. These fields describe the same work on a cold or warm
cache. Identical requests can share one subprocess result.

The independent 3D-ICE comparison in `validation/thermal/check_stacked_ice.py` uses
an asymmetric, synthetic two-source stack. Generated designs and the comparison put
the physical lid and sink in the same finite-volume representation as the die layers.
The grid extends over the centered physical sink, and the reported die positions stay
in package coordinates. Thin numerical plates connect the grid to the stated Robin
boundary. Choose `--built-in-package-layers` to reproduce the historical comparison.

Wafer zones can use `source_tiles_per_reticle: compute_banks` to model equal-area
tiles at the compiled bank pitch. The maximum tile temperature is bounded by putting
the reticle's entire mapped load in one tile and omitting lateral cooling there. The
bound describes the stated uniform deposition within each tile. It does not resolve
heat concentration inside a tile.

The wafer preset uses `source_tiles_per_reticle: striped_banks`. Each tile
has one compute bank and the same share of compute leakage. For a tier with
B identical SRAM bank groups in T tiles, at most ceil(B/T) groups occupy one
tile. Their leakage share is at most ceil(B/T)/B. The bound concentrates all
other power, including traffic and gateway heat, on that same tile. This
placement assumption changes the peak temperature bound only. The full reticle
power still enters the wafer energy ledger.

## Scheduled package transients

Install the three-patch build on Ubuntu 24.04 and run the reference design from
the repository root.

```sh
third_party/hotspot/install.sh
VLSR_HOTSPOT="$PWD/third_party/hotspot/install/bin/hotspot" \
  vlsr design examples/design/hbm_transient.yaml --json-out thermal.json
```

This example models a hypothetical silicon-interposer package with placed arrays and SRAM,
HBM, an indium interface and copper heat-removal plates. The example declares
ideal indium contacts and the same package geometry and cooling budgets as
the generated stack. The example's eight-cell short-side mesh is suitable
for inspecting the power map and the timing of this workload. Increase spatial
and temporal resolution to check a junction decision near its limit.

`hardware.thermal.transient` enables the model. Set `samples` to the number of
equal time intervals across one scheduled stage call, including idle intervals
and concurrent operations. The optional power-of-two `grid_short_side`
sets the spatial mesh target. Give every material in the generated stack a
`vhc_j_per_m3k`, measured or derived as density times specific heat, and a
`k_by_c` table of ascending `[°C, W/(m K)]` samples with a `source`. The
generated stack uses the keys `silicon`, `oxide`, `fill`, `tim` and `copper`.
The thermal solver interpolates each table and rejects an operating point
outside its data range.

The power map integrates each scheduled operation's priced joules over its
duration. It accumulates the heat of simultaneous operations and preserves
idle gaps. Where the mapping identifies physical arrays or SRAM banks, it
places compute by issued panel work and SRAM by the priced traffic of the
issued bank or address region. It uses the physical DRAM-instance and link
endpoint ledgers for resolved traffic. Aggregate service terms without
location-specific execution data use the package's declared allocation.
Dynamic and idle heat are accounted for separately on the package and at
off-package destinations. The time integral of both maps is reconciled
with the scheduler ledger.

The continuous operating point iterates a separate conductivity for each
layer and material using the volume-weighted mean over its occupied cells. Each Picard
step solves the HotSpot field and updates the conductivity from the tables.
Convergence requires a maximum relative conductivity change of 0.01% within
20 solves. The report includes the residual history and the properties used.
It also keeps the first solve, which holds every conductivity at its ambient
table value, under `conductivity.constant_conductivity`, with each material
mean temperature and its change at the converged conductivity. The console
prints the largest change.
The finite trace starts at ambient and holds the converged conductivity and
leakage throughout the call. This is a linearization at the continuous
operating point. Large temperature excursions call for time-varying
material and leakage feedback. The generated HotSpot input accounts for
HotSpot 7's internal capacitance factor so each cell stores heat according
to its physical volume and declared volumetric heat capacity.
Both solves rasterize the physical rectangles onto the same mesh.
Each cell uses area-weighted volumetric heat capacity, an area-weighted
isotropic conductivity approximation, and the fraction of each heat source
that overlaps the cell. This preserves heat and material volume when a
floorplan divides one material into multiple rectangles.

The console and JSON give sampled junction temperatures and the sampled
peak and time for each package occupancy. JSON also gives the per-interval
layer peaks, on-package and off-package power maps, energy totals, and
solver provenance. The junction decision includes the steady operating
point and the sampled transient points. For unresolved HBM rail heat, an
additional trace puts each uncertain contribution at both bounding placements
in each interval. The nominal and envelope traces share the nominal fixed
conductivity, equilibrium leakage and ambient initial state. With those
properties, additional heat can only raise the temperature of the passive
grid. A nominal pass with an over-limit envelope leaves HBM rail allocation
unqualified. The envelope also supplies upper temperatures for DRAM refresh
checks. Its extra bounding heat stays outside the charged energy ledger.
A long constant trace tends to the steady solution of the same stack and
materials. Temporal averaging and interval-end sampling set the resolution
for short pulses.

List analytically characterized full-swing copper wires or RDL paths in
`copper_links` to price their operating resistance. For each installed
route, the endpoint junction temperatures approximate its conductor
temperature. The solver applies the fixed-geometry copper coefficient
from NBS Handbook 100 to the distributed line resistance and reprices
the installed driver and repeater arrangement. Delay and slow-edge
switching energy feed the next scheduled hot point. Capacitance, installed
lanes and repeater sizes follow the physical design. The outer loop checks
the endpoint temperature residual against 0.02 °C and reports each
priced trace or plane. Evaluation and fixed-plan replay both verify the
installed SRAM-backed controller read-window budget at pin rate on the
converged priced route. Replay retains the captured allocations. Explicit
read-window credits use the priced return path and their declared slot
count. Hybrid bonds (`hybrid_bond_3d`) apply the same copper
coefficient to the landing stub and the copper bond. Microbumps
(`microbump_3d`) apply it to the stub and need
`solder_resistance: {tcr_per_k, reference_c, source}` under
`hardware.thermal.transient` for the solder bump. With that declaration the
interposer end bumps are priced the same way. Without it they keep their
nominal resistance. Each receipt lists the lumped resistances by material,
the installed lane rate, and the lane rate the hot line sustains.
`hardware.thermal.policy` decides what happens to a route that cannot hold its
installed rate. `throttle`, the default, runs it at the sustainable rate.
`reject` makes the design infeasible. `ignore` keeps the installed rate and
labels the result a counterfactual. The console and JSON report the policy,
the status and the links below their installed rate. [NBS Handbook 100](https://nvlpubs.nist.gov/nistpubs/Legacy/hb/nbshandbook100.pdf#page=16)

The transient scheduler supports rectangular fabric packages with a
static operation schedule. A joint trace across routed ranks, timed
dispatch, or serving stages requires corresponding execution and heat
ledgers. The report identifies stage-call scope. A stage-call trace alone
does not qualify sustained serving or quantify inter-call temperature.
