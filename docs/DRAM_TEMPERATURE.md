# DRAM refresh at the solved operating point

A HotSpot design uses the hottest solved die or stack for each timed DRAM tier.
All devices in a tier share one controller timing profile. The model uses the
maximum across those devices, installed chips, and the HBM rail
allocation envelope when present. For standards that use case temperature,
the model uses peak die temperature as a conservative proxy. Off-package
devices retain the reference refresh timing unless a temperature profile is
declared. The thermal receipt identifies these tiers and labels the service
and energy estimates provisional. Evaluating a declared profile requires a
thermal model that resolves the device temperature.
The same requirement applies to an isolated reticle thermal bound or an
explicit stack that reports only an aggregate junction temperature.

| Protocol | Temperature and timing inputs | Source |
|---|---|---|
| DDR4 | Refresh frequency is 1× through 85 °C and 2× above 85 °C through 95 °C. The model uses a fixed base command timing and applies the temperature factor to its refresh interval. | [JEDEC JESD79-4, DDR4 SDRAM, §4.9.2 Table 23 and §12.2 Table 100](https://www.jedec.org/document_search?search_api_views_fulltext=JESD79-4) |
| DDR5 | Refresh frequency doubles above 85 °C through 95 °C. For normal all-bank refresh, the corresponding intervals are 3.9 and 1.95 µs. | [JEDEC JESD79-5B, DDR5 SDRAM, Table 72](https://www.jedec.org/document_search?search_api_views_fulltext=JESD79-5B) |
| LPDDR4/4X | MR4 OP[2:0] gives the interval ratio. Codes 001, 010, 011, 100, 101, and 110 give 4, 2, 1, 0.5, 0.25, and 0.25 times the normal interval. Code 110 adds 1.875 ns to tRCD, tRAS, tRP, and tRRD, and 3.75 ns to tRC. | [JEDEC JESD209-4B, Low Power Double Data Rate 4 (LPDDR4), MR4, Tables 42–43, Tables 101 and 131](https://www.jedec.org/document_search?search_api_views_fulltext=JESD209-4B) |
| LPDDR5/5X | MR4 OP[4:0] encodes interval ratios from 8 down to 0.125. Codes 01101 and 01111 add 1.875 ns to tRCD, tRAS, and tRP and 3.75 ns to tRC. Table 406 specifies no hot tRRD increment. | [JEDEC JESD209-5C, Low Power Double Data Rate 5/5X (LPDDR5/5X), Tables 70, 406 and 411](https://www.jedec.org/document_search?search_api_views_fulltext=JESD209-5C) |
| HBM2/2e | TEMP codes 000, 001, 011, 010, and 110 give interval ratios of 4, 2, 1, 0.5, and 0.25. Trip points and the remaining code meanings are device-defined in JEDEC, with no standard values. Per-bank refresh checks the Table 4 bank address count against the installed channel capacity and stack height before applying the Table 68 cadence. | [JEDEC JESD235C, High Bandwidth Memory (HBM) DRAM, Tables 4, 38, 50, and 68](https://www.jedec.org/document_search?search_api_views_fulltext=JESD235C) |
| HBM3/3e | TEMP codes 00, 01, and 11 give interval ratios of 1, 0.5, and 0.25. Code 10 is reserved. Junction trip points are device-defined in JEDEC, with no standard values. | [JEDEC JESD238A, High Bandwidth Memory DRAM (HBM3), Tables 44, 71, and 93](https://www.jedec.org/document_search?search_api_views_fulltext=JESD238A) |
| GDDR6 | Active refresh uses the normal interval from Table 73. Junction bands use the temperature basis of the on-die sensor. The normal and optional extended limits and any extra active refresh requirement are device-defined in JEDEC, with no standard values. Temperature-controlled self-refresh is a separate operating mode. | [JEDEC JESD250D, Graphics Double Data Rate (GDDR6) SGRAM Standard, §7.17, §7.26 and Tables 19, 60 and 72–73](https://www.jedec.org/document_search?search_api_views_fulltext=JESD250D) |

Configure device-defined values in a timed tier's `dram_timing_overrides.temperature`.
Supply a `source` and ascending `bands` with inclusive `up_to_c` values. Each
HBM or LPDDR band selects a quoted binary `code`. Each GDDR6 band selects a
`refresh_rate_multiplier`, starting at 1. The final band states the design's
operating ceiling. HBM tiers without declared TEMP trip points retain their
reference refresh rate under the generated package's provisional normal-refresh
ceiling. The receipt identifies their provisional refresh timing separately
from the package junction decision. Declaring TEMP bands enables temperature-dependent
HBM service and energy qualification. HBM3 per-bank qualification checks the installed stack
height against its command geometry and checks the specified refresh
duration where Table 93 publishes a value. The LPDDR default is a conservative elevated-temperature
assumption. It uses the normal code through 85 °C and the fastest standardized
code with AC derating through 105 °C. Configure intermediate trip points for
a characterized part. The standard DDR grade starts at 0 °C and the
LPDDR grade starts at −25 °C. Use `minimum_c` to declare a device-specific
lower bound or tighten a standard grade. The coldest attributable device
drives this check. For case-based grades this checks the modeled die proxy.
Qualifying the device's case lower limit requires its case temperature.
For HBM, supply a junction-based minimum. The HBM2 package operating
temperature in JESD235C Table 50 is measured at the center of the package
back side. With an HBM minimum and no TEMP trip points, the tool checks the
minimum and reports refresh qualification as unresolved when the minimum is met.
[JEDEC JESD235C, High Bandwidth Memory (HBM) DRAM, §6.7 and Table 50](https://www.jedec.org/document_search?search_api_views_fulltext=JESD235C).
Thermal GDDR6 qualification also requires
declared device timing values in `timings_ns` for fields outside the standard
refresh interval, with a `dram_timing_overrides.source` citation.
The tool names the required inputs for the selected mode.

Reference timings for DDR4-1600K and LPDDR4-3200 are available in rated
hardware. The DDR4 reference uses x16, 8 Gibit per channel and BL8. The
LPDDR4 reference uses x16, 4 Gibit per channel and BL16. Its array row
timings use single-bank precharge. The implementation adds temperature
offsets to the already-resolved nanosecond timings, which is conservative
where a clock-cycle minimum dominates. [DDR4 addressing and speed bins,
JEDEC JESD79-4, DDR4 SDRAM, §2.7 and Tables 23 and 80](https://www.jedec.org/document_search?search_api_views_fulltext=JESD79-4)
and [LPDDR4 organization and command timings, JEDEC JESD209-4B, Low Power Double Data Rate 4 (LPDDR4), Tables 2–3, 17, 28 and 44–45](https://www.jedec.org/document_search?search_api_views_fulltext=JESD209-4B).

The controller model divides the base refresh interval by the actual
frequency multiplier. With bank occupancy `f = tRFC / tREFI_effective`,
refresh adds `active_service × f / (1 - f)` seconds. Per-bank mode also
applies the refresh occupancy of the row-command issue interval. LPDDR5 checks
the minimum time between per-bank refresh commands independently of the
shorter refresh-to-ACT delay. When the selected interval cannot fit
per-bank commands, the controller uses all-bank refresh unless the user
explicitly requires per-bank mode. An automatic change also requires
`all_bank_nominal_refresh_w` at the same reference rate to qualify energy.
[JEDEC JESD209-5C, Low Power Double Data Rate 5/5X (LPDDR5/5X), Tables 237 and 240](https://www.jedec.org/document_search?search_api_views_fulltext=JESD209-5C).
Derated
array timings flow through the same DRAM model used for mapping, memory
paths, and completion. A user-programmed refresh rate can be a floor for
the controller.

For an energy calculation, `nominal_refresh_w` is the refresh share of the
tier's declared `leakage_w`, measured at the configured reference command
rate. The ledger replaces that share by the same share times the ratio of
applied to reference command rates. This treats incremental command energy
as constant within the selected refresh mode. The tier power, heat map and
step energy use the resulting full standby-plus-refresh power. When the
refresh frequency changes and the energy input is missing, the operating
point is unqualified. The temperature and timing are diagnostic in that
case. A design above its band ceiling is out of specification.

Run the HBM example with the HotSpot installation:

```sh
noblewoods design examples/design/hbm_temperature_refresh.yaml --json-out hbm_temperature_refresh.json
```

The example instantiates a single package with one stack from the HBM reference and hypothetical TEMP
trip points to exercise 2× refresh. The stack uses eight 24 Gibit memory dice and the 240 ns per-bank refresh minimum from JESD238A Table 93. Its 1× refresh allocation is
`192 Gibit × (0.3287984615384616 − 0.31020000000000003) W / 8 Gibit`, using
the HBM3 archive's idle and precharged-standby rows. The resulting 0.446 W
is an assumed split of the tier's nominal power. The reference
idle total and the archived refresh component have different rail scopes.
The example treats the remainder as a fixed background and uses the
archive's refresh component as a sensitivity input. [Archived current model
and organization](../noblewoods/backends/ramulator_data/hbm3.json).

See `constraints.thermal.dram_temperature` for the peak temperature,
selected code, refresh occupancy, and refresh energy, and
`constraints.dram_timing` for the charged service and timing breakdown.
The evaluated schedule and its heat map are repriced until the selected
bands agree. An unresolved band cycle produces an unqualified result.
Both outputs identify the refresh rate and mode charged to the schedule
and show the required band and rejected command setting when available.
Designs evaluated with thermal disabled use their configured reference timing.
