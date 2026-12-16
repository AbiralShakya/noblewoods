# Floorplans

| Route | Endpoints | Length input or compiled leg | Effect and coverage |
| --- | --- | --- | --- |
| Controller delivery | Each PHY channel-group pin to each consuming array operand pin or the carrier bond | `dies[].controller_length_mm` | The characterized metal stack sizes and prices each branch on its assigned planes at the declared bus clock. |
| Local SRAM | Region H-tree root to the consuming bank's operand pin or the carrier's bond bus pin | Explicit SRAM gap | The region contains its existing characterized H-tree. The M8 gap is shared by request, read and write traffic. A staged copy visits the gap on its write and again on its read. Coincident pins separate no hardware and carry no gap charge. |
| Memory attachments | PHY external pin to the corresponding stack pin | `tiers[].length_mm` | Placement changes propagation and reach. Device and host PHY costs follow their own accounting boundary. Board devices without a package placement use the declared or catalog scalar. |
| Carrier | Carrier delivery wire, projected bond pins, compute-die delivery wire | `dies[].controller_length_mm`, `carrier_link.length_mm` | Each on-die leg uses that die's coordinates. The extension between bond pins changes propagation and reach. Bond energy and pads use the declared attachment. |
| Collective | Port bus pin to bank network pins or a declared attachment, and external pin to the peer | Explicit endpoint legs, `system.within.length_mm`, `system.between.length_mm` | Each hop visits both on-die endpoints. A package trace uses paired chip placements. An inter-package collective uses the declared or catalog scalar for the external segment. |
| Serving | Port bus pin to bank network pins or a declared attachment, and external pin to the peer | `links.<link>.endpoint_length_mm.<pool>`, `links.<link>.length_mm` | The M7 endpoint adapter uses the design graph's installed port and reserves capacity alongside existing conductors. Shared-package endpoints use their common placement frame for external propagation. |
| Wafer stitch | Reticle gateway and directed reticle mesh edges | `system.wafer_stitch` | A stitched wafer uses its reticle mesh geometry and cannot also declare a floorplan. |

A geometry length and a scalar stated by the same design for that route conflict. Geometry can override a scalar inherited from a catalog hardware reference. Inspection shows the source of each length.

## Supply a placement

Add `hardware.floorplan` as an inline mapping or the path to a YAML or JSON mapping. Relative paths start at the file that declares the floorplan, including hardware files loaded through `extends`. A child's floorplan replaces the entire inherited placement.
Use `hardware.floorplan: {file: placement.yaml, bus: {...}}` to reuse a file's geometry with a different bus organization.

```bash
noblewoods design examples/design/hbm_floorplan_decode.yaml --inspect --floorplan-svg floorplan.svg
noblewoods design examples/design/hbm_floorplan_decode.yaml --json-out result.json
```

Each die has `width_mm`, `height_mm`, and `blocks`. Die names match the hardware declarations. A block has `x_mm`, `y_mm`, `width_mm` and `height_mm`. Coordinates start at the lower left of the die or package. Pins are local offsets from the lower left of their block. Use `pins.bus` for the SRAM H-tree root, array operand boundary, or internal network port pin. Use `pins.network` to choose an array's collective and serving boundary. Omitted internal pins use the bus pin or block center. A shoreline port names its `side` and defaults its `external` pin to the midpoint of that edge. Its `source` must explain the rectangle's depth. Use the edge facing the array for an SRAM root and the array boundary that the SRAM leg actually terminates at.

| Block ID | Installed object |
| --- | --- |
| `array/0`, `array/1`, … | One array with its vector bank, indexed by mapper slot |
| `sram/<tier>/<instance>/<region>` | One region and its local H-tree |
| `phy/<tier>/<instance>` | One external memory port |
| `bond/carrier` | The window at each end of the carrier bond |
| `collective/within/<port>`, `collective/between/<port>` | One port on the indicated collective plane |
| `serving/<link>` | One endpoint of the named serving graph link |

All indices start at zero. To repeat a block, add `array: {columns: 4, rows: 2, pitch_mm: [7, 12]}` to an ID ending in a numeric slot. Expansion starts at that slot and walks columns left to right, then rows bottom to top. Explicit indices determine dispatch order independently of YAML key order. Memory striping maps adjacent pseudochannel groups to successive instance IDs. Each bank slot uses the SRAM region indexed by its slot modulo the number of installed regions, counting regions within each instance before the next instance.

A shoreline memory PHY distributes physical channel groups uniformly along its die-facing edge, one group per physical channel. An area-bonded PHY distributes them along the block width. `channel_groups: [{channels: 8, pin_mm: [1, 2]}, {channels: 8, pin_mm: [1, 6]}]` places two groups on a 16-channel PHY. Counts must sum to the device's channels per instance. All pseudochannels in a group share its pin, and each group owns the next contiguous pseudochannel interval within its instance. Group pins use block-local offsets.

A collective or serving port defaults to equal payload shares at the installed banks' network pins. Use `attach_to: array/3` on the port to connect the full port rate to a named fabric attachment at that bank. The port's parallel branches use the slowest normalized bank share and the payload-weighted per-bit energy. A directed hop uses the lower rate of its two bound ports and the external link. It adds the flight time and per-bit energy of those two legs to the external terms. Unpaired ports still use installed resources and draw idle power.

Chips use row-major slots with the first topology axis varying fastest. In a fully connected fabric, port slots enumerate the other chips in ascending order. A ring or mesh axis of length greater than two assigns its first port to the positive neighbor and its second to the negative neighbor. A length-two axis uses one shared port, and a mesh boundary can leave a port unused. A two-package board ring can connect port zero to port one on the peer in each direction when both are installed. A two-chip package uses one paired bridge. Each hop phase reserves both directions of traffic on the bound on-die branches. A shared port completes after its sent and received bytes drain, including final capture. The external hop may cover part of that port work. The routed pipeline's tensor and pipeline axes retain their physical port identities when the workload mapping transposes the allocation.

For manual sizing, use the optional floorplan-level `routes` list. The keys `host`, `from` and `to` match the IDs in inspection. Install an explicit conductor count with `lanes`, or use `rate_gbps` for a payload rate rounded up to whole conductors. A declared width may install spare lanes, with source supply and destination intake still enforced. `via_mm` overrides a route's path with ordered die-local waypoints. A collective endpoint route can declare `separate_directions: true` to install the specified lanes in each direction. Both bundles use tracks, cells and idle power. This declaration sets a detour and a lane allocation.

```yaml
routes:
  - host: logic
    from: phy/hbm/0/channel_group/0
    to: array/0
    lanes: 100
    via_mm: [[4, 12], [8, 12]]
```

A lateral memory stack or bond requires a `package` with `width_mm`, `height_mm`, and `chips` in chip-slot order. Each chip lists a position for each die in `dies`, with `x_mm`, `y_mm`, optional `orientation` and optional integer `layer` (default zero). The position is the lower left of the transformed outline. Orientations use the DEF spellings `N`, `S`, `W`, `E`, `FN`, `FS`, `FW`, and `FE`. Under `devices`, give the rectangle, external pin and layer for each lateral or bonded device, keyed by `<tier>/<instance>`. The same die template applies to every chip. A serving graph that puts placed pools in the same package declares identical outline dimensions and a common `package.frame` name in each pool. Coordinates in that frame must place the modules side by side with clearance.

## Read the route and timing results

The estimator uses a horizontal segment followed by a vertical segment between each pair of successive pins or waypoints. At each terminal block, every entry or exit reserves tracks on the crossed edge. A horizontal conductor uses the west or east edge length and a vertical conductor uses the south or north edge length. A PHY's channel-group pins share the same block budget. Each edge can carry its length times the layer's allocated track share, divided by conductor pitch. A die-wide cut uses the full transverse die extent times that same share. Each metal layer also has one track-area budget based on die area. A detour adds its full characterized length and each repeated crossing. The wire estimator accepts routes up to two die perimeters. Sizing keeps one repeated segment pattern per candidate and expands the selected pattern once. These independent budgets model access and capacity. Extracted pin escape, track continuity, via and bend area, blockages, and signal integrity require implementation-level routing.

Declared lanes reserve resources first. The automatic allocator grows whole-lane bundles by service rate, normalized to each branch's share of balanced traffic. Once a demand is satisfied, it leaves the growth queue. With multiple controller planes, the allocator can move previously placed stripes to maximize the minimum normalized service across outstanding controller demands. It holds installed non-controller bundles fixed and uses spare tracks to grow remaining branches. Inspection and JSON show the binding resource for each branch. The scalar model applies when the hardware has no floorplan.

### Chip clock distribution

The placed compute banks are characterized blocks, and their clock trees are included in their idle energy. The chip adds the tree that reaches every `array/` bank from the centre of the compute die. A means-and-medians tree places each node at the centre of mass of the banks it serves and splits them at the median of the wider spread [(Jackson, Srinivasan and Kuh, DAC 1990)](https://doi.org/10.1145/123186.123406). Each Manhattan edge is a repeated metal7 wire sized at the bank clock with the [on-die link model](../01_SILICON_WIRES_BONDS_AND_TRANSCEIVERS.md). Inspection and JSON (`floorplan.chip_overheads`) show the tree's wire length, its dynamic power and leakage, its insertion delay, and the skew from unequal path delays. These are reported beside the block-sum ledger and are not yet charged to step energy. Power-grid IR drop has no model attached and is reported as not modelled. [Chip assembly](../../noblewoods/chip_assembly.py)

### Controller bus organization

```yaml
bus:
  layers: [M7, M8]
  track_share: 0.5
  clock_ghz: 0.55
```

Put `bus` at the root of a floorplan. `layers` selects distinct characterized layers from the wire technology's metal stack, in preference order when more than one allocation fits. `track_share` sets the controller bus's fraction of the edges, cuts and track area on each selected plane. Where controller and other branches share a plane, the other branches keep their default share and the combined demand fits within the larger of the two shares. Automatic routes may stripe across planes in proportion to their usable lane rates. A fixed lane or rate override on a multi-plane bus names its `plane`. The defaults are M8, a 0.5 track share and the core's nominal frequency. Each other on-die route family keeps its own plane and clock. A serving graph allocates its M7 adapters against the space left by the installed wires.

`clock_ghz` is the controller bus's transfer clock. The compiler sizes repeaters for the allowed planes and checks the declared non-default clock on every branch. When the bus and core clocks differ, `bus.handoff_cycles` budgets receiving-clock stages at each end. The default is two. The traversal costs `handoff_cycles × (1 / core_clock_ghz + 1 / clock_ghz)` ns. The stage budget assumes a continuous, rate-matched handoff with enough parallel endpoint intake. Its register energy, leakage and area come from the characterized flip-flop. Changing from two stages to one or three halves those costs or raises them by half. Implementing the handoff requires a clock-domain crossing design and characterization of its control and storage.

Inspection and evaluation list the default assumptions affecting the placement, with the basis and resource sensitivity for each. For example, edge width, transverse cut width and plane-area budgets scale with the track share before lane rounding. At fixed lane count, the transfer rate scales with clock until the characterized circuit rate binds. Reported wire costs use the FreePDK45 layer resistance and geometry with the extracted capacitance and characterized driver. [Nangate45 technology LEF, routing layers metal6–metal8](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/nangate45/lef/NangateOpenCellLibrary.tech.lef)

The compiler checks outlines, modeled block area, package stack clearances, contiguous port intervals, bond projection and installed route cells. The reticle check uses the catalog area and a 5:4 default aspect ratio as a rectangular study budget. Either die orientation may fit. Vertical bond windows must project onto adjacent layers with enough area for the declared window. Lateral attachments use the catalog's reach and pad constraints.

Each native panel run is expanded into stable bank slots for charging. A partial wave starts at slot zero, and a full wave can contain unequal panels. Each panel's read and write bytes follow the tier's address interleave to its channels. Complete cycles distribute bytes by channel count. Stream tails follow channel order, with independently addressed streams starting at the first pseudochannel, as in DRAM timing. Gather rows advance the channel rotor by stripe, including each row's terminal stripe. The timed controller charges one request flit per device burst on each placed leg of its request path. These outbound bytes use the same service and energy ledger as the useful data on those wires. Each independently addressed access rounds its burst count on the relevant group, including gather tails. The memory attachment's DQ accounting uses padded device bytes. The flit size comes from the selected controller pipeline. Tensor-only payloads use the same channel attribution and are evenly distributed across bank slots.

Each source-to-bank branch has its own lanes, energy and flight time. A wave completes at the slowest participating path, subject to each source's pin supply and each bank's intake. A coincident leg bypasses the wire. Installed idle branches still occupy tracks and dissipate idle power. A separate I/O carrier shares each source-to-bond trunk across destination banks, then the bond and the compute-side bank wires carry that payload once. Independent direct wires that overlap in projection still occupy distinct conductors. The controller route summary reports balanced data-only delivery. The tier delivery summary accounts for full-burst command overhead. The optimistic physical-floor ceiling allows perfectly divisible traffic across the sum of the individual source-group lane rates. Mapped first and last beats use the active source groups and bank slots. Console output summarizes route families after throughput. JSON and `--inspect` include the individual paths, terminal budgets and cut budgets. Use `--detail` to see native bank-slot boundary events.

SRAM gap wires use the bank-interface clock. Staged data passes through the gap toward the region for the write, and crosses it again for the read. The read command uses the existing SRAM port-word command envelope on the shared wires. Each panel's read
commands round independently. Workspace on the compute die can use the same SRAM region across its placed gap. The pure-read gap ceiling divides installed lane rate by the command-plus-payload
traffic per byte. A staged copy also uses the write-side payload. The internal H-tree's existing address and data energy and timing are charged at the SRAM boundary. Each SRAM region reserves a bundle on the H-tree plane using the modeled root-to-leaf length and one address plus one data word per active macro port. The bundle contributes track area and cut occupancy inside the SRAM block. The estimate covers the modeled distribution path and gives a separate ledger for `track_reservations`. A detailed SRAM implementation supplies branch and blockage geometry. A coincident root and array pin incurs zero gap time, energy and track demand. Carrier-hosted SRAM crosses its own gap, the bond, and the compute delivery wire. Carrier-hosted DRAM crosses the memory attachment, carrier wire, bond and compute delivery wire. Read-window reservations use the greater of the installed route round trip and the worst modeled single-transaction completion over every installed bank and PHY channel group, rounded up to a whole DRAM transaction at installed pin rate.

The aggregate attachment model requires equivalent routes between memory instances and their PHYs. External read and write traffic still price the device burst, while the downstream controller wire moves useful payload. Wire service retains a separate source for each placed channel group. Full-group ring and fully connected schedules charge their directed ports individually, and the routed mesh uses its chip coordinates for every hop. Traffic with unspecified peer selection needs an explicit route or equivalent hops with separate direction bundles. The route component ledger lists on-die legs and each external segment at its own boundary. The end-to-end directed-hop ledger adds both on-die legs to the trace propagation and external attachment costs. Placed within-package switching requires switch geometry and a matching pricing policy. Board and optical traces between separate packages retain the declared or catalog scalar. Place SRAM regions on their owning die, including regions on an I/O carrier. Hardware with more installed SRAM
regions than consumer slots needs a mapping for those additional regions.

Placed serving adapters reside on the compute die and draw standby power for the full powered interval on each installed chip and replica. This load participates in stage power and thermal limits. Analytical serving uses the modeled request interval at the stated schedule ceiling. Simulation uses its measurement interval, including time with an empty queue. Both schedulers pace each memory copy and adapter visit at placed endpoints so its dynamic energy on the busiest chip fits within the electrical cap after standby. The cap can extend service time while preserving the payload energy. `options.exclude_terms: [static_power]` excludes adapter standby throughout the graph.

## Export and import

```bash
noblewoods design CONFIG --write-floorplan placement.yaml --phy-depths depths.yaml
noblewoods design CONFIG --floorplan-from placement.def --lef macros.lef --blocks mapping.yaml --write-floorplan placement.yaml
```

Export and import take a standalone design with `hardware`. Use `noblewoods design GRAPH --inspect` to validate serving pool placements in their joint frame. The writer exports a supplied legal placement or attempts a deterministic rectangular placement from the inventory. It checks the complete result through the explicit compiler before writing and prints both the derived distances and the accepted placement distances when both are available. Inventory without a PHY depth needs a YAML record keyed by die and block ID. Use `{depth_mm: <dimension>, source: <drawing or assumption>}` as the leaf. The generator supports shelf placement and a simple lateral stack rail. Carrier transforms, complex chip arrays, and shapes it cannot pack require user geometry.

The importer reads a macro-only LEF and a placement DEF with rectangular `DIEAREA`, `UNITS DISTANCE MICRONS`, and `COMPONENTS` using `PLACED` or `FIXED`. The map names a target `die` and a `components` mapping keyed by DEF instance. Each entry has a `block` ID and a `pins` mapping from pin roles to LEF pin names or `{representative_um: [x, y]}` offsets from the unrotated placement rectangle's lower left. A LEF pin uses the center of its first rectangular PORT shape. Supply a representative pin when a single rectangle cannot describe the intended interface. The importer applies LEF origin, DEF orientation and the DEF die lower-corner translation. The map's optional `floorplan` supplies other dies and package geometry in the same YAML schema. Unsupported statements and unmapped or unplaced components produce file-and-line errors. The emitted YAML passes the same validation as a hand-written layout. [LEF/DEF Language Reference, Version 5.8, reference, Macro Origin and Component Orientation](https://si2.org/?p=385)

## HBM reference

The supplied decode example places two lateral HBM stacks per chip. The hypothetical design takes its memory interface from the fabric catalog through `extends: fabric_hbm`. The compiler reads the configured stack capacity, pin count and supply, and the attachment timing, reach and energy. The floorplan files specify each block's outline and pins in millimetres. Stack capacity is represented in bytes in the result and can be converted to GiB by dividing by `2**30`.

Compare the opposite-edge and same-edge placements at the default bus and with M7 and M8 at 0.55 GHz. Each fast arm reuses its default arm's exact placement. All four keep the workload, precision, sharding, device count, external links, package area, power policy and cost boundary fixed.

```bash
for arm in hbm_floorplan_decode hbm_poor_floorplan_decode hbm_floorplan_fast_bus_decode hbm_poor_floorplan_fast_bus_decode; do
  noblewoods design "examples/design/$arm.yaml" --json-out "$arm.json"
done
```

The opposite-edge placement splits ingress across the west and east shores and brings each SRAM root to its array's operand pin. The same-edge placement feeds the arrays from the west, displaces the main SRAM roots by 0.7 mm and places both board ports on the east. Its SRAM gaps therefore compete with controller wires at the array terminals. Its board ports have shorter access edges. The two configurations model these geometry changes together.

Use the evaluated numbers to reconcile each run:

- Stack payload supply is `device_peak_bytes_per_s` from the tier's `bandwidth` ledger. The controller route's `requested_bytes_per_s` reflects source supply and logic intake. The actual raw wire rate sums each stripe's lanes times its characterized bits per lane per second divided by eight.
- At the default bus share, an 8 mm PHY edge at 0.8 µm pitch holds `floor(8 × 0.5 / 0.0008) = 5,000` conductors. For `N` equal branches from one PHY, the raw balanced rate on that edge is `N × floor(5,000 / N) × lane_rate_bytes_per_s`. Use the number of channel groups printed in the route ledger and the compiled core clock for the rate. The two default examples bind at PHY access.
- In the fast arm, a full-rate lane delivers `0.55e9 / 8` B/s. Calculate the lanes needed per balanced branch from the catalog supply divided by the branch count and that lane rate, rounded up. Candidates share their plane's terminal budgets, die cuts and track area. Compare the reported balanced raw ceiling and the source and intake ceilings to locate the binding resource. For the same-edge placement, subtract the SRAM-gap lanes from the appropriate array edges before allocating the controller lanes there.
- Add the timed command fraction `request_bytes / burst_bytes` to each full useful burst's bus traffic. A capacity of `R` raw B/s can carry at most `R / (1 + request_bytes / burst_bytes)` useful B/s on a leg that carries both. The tier's `controller_path_bytes_per_s` applies this limit alongside source and intake. Sparse accesses may use more commands per useful byte.
- Track area on a plane is the sum of `length_mm × lane_count × lane_pitch_um / 1000` plus reservations for the H-tree. The per-plane rows under `floorplan.track_limits` distinguish edges, cuts and total track area with their own capacities. The route ledger shows the same comparison for the board port without combining it with the external segment.

The live ledger supplies the results for the installed catalog. For a concise comparison, read the four files with the standard library:

```bash
python - <<'PYTHON'
import json
from pathlib import Path

for name in (
    "hbm_floorplan_decode",
    "hbm_poor_floorplan_decode",
    "hbm_floorplan_fast_bus_decode",
    "hbm_poor_floorplan_fast_bus_decode",
):
    result = json.loads(Path(f"{name}.json").read_text())
    fabric = result["hardware"]
    tier = fabric["memory"]["hbm"]["bandwidth"]
    controller = fabric["floorplan"]["route_families"]["controller"]
    print(name)
    print(f"  catalog pin rate:     {tier['device_peak_bytes_per_s'] / 1e9:.2f} GB/s")
    print(f"  balanced data-only:   {controller['effective_bytes_per_s'] / 1e9:.2f} GB/s")
    print(f"  with commands:        {tier['controller_path_bytes_per_s'] / 1e9:.2f} GB/s ({tier['binding']})")
    print(f"  controller resources: {', '.join(controller['binding'])}")
    print(f"  throughput:           {result['results']['tokens_per_s']:.2f} tokens/s")
    print(f"  energy:               {result['results']['j_per_token']:.5f} J/token")
PYTHON
```
