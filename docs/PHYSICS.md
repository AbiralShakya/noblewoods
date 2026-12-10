# Physical model and sources

A hardware reference gives the placements and links that connect memory controllers, logic dies and consuming banks. Installed memory bandwidth is derived from active data width and signaling rate. Routes and consuming logic can impose lower ceilings. The report identifies the effective rate and its binding limit. DRAM service also accounts for refresh, bus turnaround and command timing where the profile provides those inputs.

Use the [fabric catalog](../noblewoods/presets/fabric/catalog.yaml) for device and attachment sources. It includes HBM parameters from NVIDIA and AMD disclosures, LPDDR from the Jetson AGX Orin technical brief, and a directly bonded DRAM example from Jiang et al. The attachment entries cite primary package disclosures and link measurements such as Lin et al.'s LIPINCON work. The [DRAM timing table](../noblewoods/presets/memory/dram_timing.yaml) records device timing assumptions and units. The [logic profiles](../noblewoods/presets/fabric/logic.yaml) describe modeled 45 nm bank and execution geometry and distinguish architectural precedents from chosen dimensions.

Capacity checks reserve resident, staging and scratch allocations that coexist. Energy is distinct from elapsed time and is charged to the exercised memory and link paths using their stated units and boundaries. Thermal and power estimates are scoped by the applicable technology and hardware profile. See [serving economics](SERVING_ECONOMICS.md) for request-level latency and the cost proxy, and [GPU timing checks](backends/GPU_VALIDATION.md) for the scope of reused timing observations.

The packaged input tables include [Nangate45 logic characterization](../data/openroad/nangate45_characterization.json), [FreePDK45 SRAM characterization](../data/openram/freepdk45.json), [structural SRAM leakage versus temperature](../data/openram/temperature_leakage.json), and [field-solver capacitance tables](../data/fastercap/). Each table records its characterization source or a digest of the input measurements.

The [link toggle table](../data/derivations/link_activity.json) stores derived bit-toggle probabilities by tensor class and format. The observations depend on the sampled tensor data and packing orders. Specifying a link with a characterized data-dependent switching term allows the workload to use these observations.

The optional Ramulator access-pattern backend reads [observed HBM stream fractions](../data/derivations/dram_measured_bandwidth.yaml) and the packaged memory-technology tables. The observations identify the device and read fraction used to derive each fraction of rated bandwidth.

See [physical service floors](backends/PHYSICAL_FLOORS.md) and [AccelForge plans](backends/ACCELFORGE.md) for the detailed runtime models.
