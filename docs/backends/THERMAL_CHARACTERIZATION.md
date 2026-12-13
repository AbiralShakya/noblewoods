# Temperature-characterized logic and SRAM

A HotSpot fabric package can attach temperature measurements to named compute units and OpenRAM tiers. Each attachment replaces the component's leakage temperature curve and supplies electrical measurements for its operating point. Layout, wiring, capacity, port widths and clock-domain connectivity come from the hardware declaration.

## Generate the measurements

For the extracted inverter, use lctime 0.0.26, liberty-parser 0.0.29 and ngspice. Supply the Nangate INV_X1 extracted netlist and the applicable nominal VTL model cards. The driver reads the timing and power axes from the shipped Liberty and removes its measurements before using the library as an input template. lctime measures timing and transitions. Its combinational simulator takes a rail-to-rail ramp duration, so the driver divides the tabulated input slew by the threshold span of 0.4 and labels the measured tables using the original 30–70% slews. The ngspice fixture measures cell leakage as the sum of the DC work rates at the supply and input ports. For each output transition it integrates the signed work at VDD and subtracts the stable VDD leakage contributions. The output rise also deducts the external load charge using the measured voltage swing. [lctime 0.0.26](https://pypi.org/project/lctime/0.0.26/) [Nangate45 typical Liberty](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/122fe36e0a435d654791eea9ac736360b24ab3b3/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib)

```bash
python physical/thermal/characterize_inverter.py \
  --lctime "$LCTIME" --typical "$NANGATE_TYPICAL" --spice "$NANGATE_INV_EXTRACTED" \
  --model "$NMOS_VTL_NOMINAL" --model "$PMOS_VTL_NOMINAL" \
  --bounds physical/thermal/nangate45_nominal_bounds.json --work characterization/inverter
```

The nominal FreePDK45 cards must correspond to the characterization corner. NC State documents changes to the HSPICE models in FreePDK45 1.4. The Nangate library uses the 1.3 base kit. Use the nominal comparison and record the hashes of the particular input files. [FreePDK45 release notes](https://eda.ncsu.edu/freepdk/freepdk45/)

The driver writes the measured nominal grid to `nominal.json` and the per-point comparison to `validation.json`. All 98 delays, 98 transitions and both input-state leakages in the recorded 25 °C grid meet the nominal bounds. The maximum absolute errors are 0.574 ps for delay and 0.594 ps for transition. These values describe INV_X1 only. With a high input, VDD supplied 3.868 nW and the input supplied 14.736 nW. The 18.604 nW total matches the shipped cell leakage. All 49 rising-output energy samples meet their bounds. [Extracted INV_X1 record](../../data/openroad/nangate45_inverter_nominal.json) [Historical OSU nominal card](https://raw.githubusercontent.com/stineje/FreePDK_SRC/1c73ad873051c555b12a0daeb761ed15999e1946/osu_freepdk_1.0/lib/files/gpdk45nm.m)

**Known limitation at 25 °C.** Falling-output internal energy misses the nominal tolerance at 32 of 49 points. At 1.17378 ps input slew and 0.365616 fF load, the measurement is −0.263701 fJ against −0.000035 fJ in the shipped Liberty. The largest absolute error is 1.490578 fJ at 198.535 ps and 0.365616 fF, where the measurement is 4.554464 fJ and the shipped value is 3.063886 fJ. The console and both JSON receipts give the failure count and the worst point. The nominal evidence is diagnostic. `physical/thermal/falling_energy_probe.py` evaluates other measurement conventions from one transient per grid point. It takes INV_X1 from the extracted netlist and INV_X4 from the schematic netlist, using the OSU card at 25 °C. With the 30–70% linear ramp, timing passes 49/49 per INV_X1 table and 46–49/49 for INV_X4. Signed VDD work passes 17/49 over the full half period and 21/49 from the input edge to 2% output settling. Positive-only VDD work during the input ramp passes 22/49. Treating the index as a 20–80% span breaks timing, which drops to 21–37/49, and falling energy passes at most 35/49. No window removes both residuals. Fast inputs give about −0.2 to −0.3 fJ of input-coupled charge returned to VDD where the library shows about zero. Slow inputs into light loads run 1.4–1.5 times the library value, while slow inputs into heavy loads agree. With all three cells taken from the layout-extracted netlists (mflowgen freepdk-45nm `stdcells-lpe.spi`, commit ef96dca4) on the same 1.3 nominal card `gpdk45nm.m` that the clock tree bench uses, and NAND2_X1 switched on A1 to match the first Liberty arc, timing passes every scored point. Signed VDD work with the external rise charge removed then passes falling energy at 15/43 points for INV_X1 (six transients exceeded the 300 s per-run limit and were skipped), 15/49 for INV_X4 and 46/49 for NAND2_X1. INV_X1 reproduces the receipt above exactly (4.554 against 3.064 fJ at 198.535 ps and 0.365616 fF). At that point INV_X4 measures 19.04 fJ against 12.73 fJ. The extracted cells and the nominal card are therefore the pairing already scored here, and they do not account for the falling-energy residual. Routed logic temperature characterization requires a passing nominal comparison before the temperature sweep can proceed.

For `ZN = !A`, a rising input belongs to the falling-output energy table. State leakage is keyed by the stable input level. The recorded energy uses signed work at the VDD port. On the rising output, the rail supplies `VDD × C × ΔV` to charge the external load from its low to its high state. For a full swing this is `C × VDD²`. The falling output discharges that load through the pull-down path. [Nangate INV_X1 databook](https://www.cs.upc.edu/~jpetit/CellRouting/nangate/Front_End/Doc/Databook/Cells/INV_X1_NangateOpenCellLibrary_typical_typical.html) [Liberty internal-power conventions](https://media.c3d2.de/mgoblin_media/media_entries/659/Liberty_User_Guides_and_Reference_Manual_Suite_Version_2017.06.pdf#page=303)

The CharLib driver supports configured cell sets. Use CharLib 2.1.0, its pinned PySpice fork and ngspice with the Nangate Open Cell Library netlists and nominal FreePDK45 transistor models. CharLib takes the voltage thresholds as fractions. The exported Liberty records them as percentages. [PySpice source](https://github.com/infinitymdm/PySpice/tree/da81c4d013c9140c8833711be05c52299b260e16) [CharLib 2.1.0 source](https://github.com/stineje/CharLib/tree/987e90f5286b11c3a548749f93b689a7b8723003)

```bash
python physical/thermal/characterize_logic.py \
  --charlib "$CHARLIB" --typical "$NANGATE_TYPICAL" \
  --config physical/thermal/nangate45_inverter.yaml \
  --bounds physical/thermal/nangate45_nominal_bounds.json \
  --work characterization/inverter --jobs 4
```

The 25 °C comparison evaluates every characterized timing, output-transition, state leakage and internal-energy datum. Its receipt includes sample and failure counts, the signed and absolute error distributions, and the underlying arc and operating point for each comparison. The reference is interpolated only within its tabulated slew and load axes. A worst-case unconditioned arc can be compared against the maximum of its matching conditioned reference arcs. Leakage comparisons require matching input-state conditions. OpenSTA reads internal power as energy per transition in units of capacitance × voltage². The Nangate45 units give femtojoules. [OpenSTA Liberty reader](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenSTA/39f9dec68a07d658b38d7d99a493479e077c1c30/liberty/LibertyReader.cc)

The fixture accepts delay and transition absolute error up to 1 ps plus 10% of the reference magnitude. It accepts leakage error up to 1 nW plus 20% and internal-energy error up to 0.05 fJ plus 20%. These are qualification tolerances. Every characterized sample must pass and every compared cell must cover all four classes. Sequential constraint tables use the same tolerance as delay and retain their setup, hold, recovery or removal arc type. The CharLib 2.1.0 sequential procedure supplies timing, while sequential leakage and internal energy require complementary characterization. The workflow stops if the nominal coverage or error gate fails.

Provide a CharLib configuration covering the routed netlist inventory and use `--sweep` after nominal qualification. The driver runs 0, 25, 50, 75, 100 and 125 °C at the same voltage and model corner, and records hashes of the model inputs and each Liberty. Run the routed driver with that manifest and the routed netlist, SDC, SPEF, and a gate-level activity VCD for the workload. Use the same input files at each corner. The VCD scope identifies the routed design under test. The OpenSTA engine is available within OpenROAD. [OpenSTA timing commands](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenSTA/master/search/Search.tcl) [OpenSTA power commands](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenSTA/master/power/Power.tcl)

```bash
python physical/thermal/routed_temperature.py \
  --top "$TOP" --netlist 6_final.v --sdc 6_final.sdc --spef 6_final.spef \
  --vcd workload.vcd --vcd-scope "$VCD_SCOPE" \
  --liberties characterization/logic/liberties.json \
  --logs characterization/sta --output routed-temperature.json -- openroad
```

The result records the minimum period and internal, switching and leakage watts. Qualification requires a single clock, registers on the same edge, nonnegative hold slack, and linked cell types covered by the nominal comparison. Minimum-period analysis includes constrained port paths. The VCD and SPEF must cover connected drivers. [OpenSTA timing commands](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenSTA/39f9dec68a07d658b38d7d99a493479e077c1c30/search/Search.tcl)

Installed routed logic tables require an exact table digest with independently verified coverage of every linked cell's 25 °C Liberty timing arcs and table coordinates, including applicable sequential constraints. The linked cell set must agree at every sweep corner, and the 25 °C routed point must use the validated Liberty hash. No installed routed logic table has this qualification. The retained inverter result is diagnostic.

Use OpenRAM 1.2.48 and the FreePDK45 PDK to compile the installed macro shape at six explicit TT temperatures. The compact table combines OpenRAM clock-to-read and minimum-period measurements with untrimmed-netlist access energy. Energy uses positive and negative data cycles at the characterized period, minus measured structural idle watts times that period. Structural idle leakage uses a deselected macro with precharge enabled and initialized cells at a stable state. The temperature driver averages 22–24 ns and checks agreement with 20–22 ns within 1%. If the power is still changing, increasing `--idle-end-ns` shifts both windows later while keeping their widths and tolerance. [OpenRAM corner selection](https://raw.githubusercontent.com/VLSIDA/OpenRAM/v1.2.48/compiler/characterizer/lib.py) [OpenRAM simulator inputs](https://raw.githubusercontent.com/VLSIDA/OpenRAM/v1.2.48/compiler/characterizer/stimuli.py)

```bash
python physical/openram/temperature.py \
  --word-bits 64 --words 512 --jobs 6 \
  --work characterization/sram --output sram-temperature.json
```

## Use the tables

This attachment example uses the tier `sram` from the HBM fabric. Place the SRAM JSON file beside the hardware YAML.

```yaml
extends: fabric_hbm
thermal:
  characterization:
    memory:sram:
      file: sram-temperature.json
```

Leakage is log-linearly interpolated and normalized to the attached component's existing reference watts. The fixed point uses the temperature of each modeled block. Qualified delay and SRAM access measurements are linearly interpolated within the measured intervals. The maximum measured period over the active block mean-temperature range limits the tested clock, including at any intervening knots. The operating-point search applies the hardware thermal policy to that limit.

Temperature-dependent logic energy is disabled in the evaluator. The HotSpot console and JSON report `not evaluated: cell energy characterization does not yet reproduce the reference library (32 of 49 points outside tolerance)`. The evaluator uses the declared logic energy costs. Existing `energy_field` and `energy_keys` settings have no effect.

SRAM costs use the table's read latency and separate incremental read and write energies on top of each tier's existing distribution costs. The write service still completes on its synchronous acceptance clock. The steady package is solved again after the SRAM costs change. The result provides the temperatures used to charge SRAM service, the values sampled at the solved temperatures, and their residual. The coupled service check requires agreement within 0.02 °C. Temperatures outside the table's domain cannot qualify. An HBM rail-envelope solve can tighten the period check. Transient component timing remains unqualified when the trace provides junction and layer peaks without block temperatures. Thermal assumption replays hold SRAM costs at the nominal solved temperature and label that basis.

An unqualified clock or temperature reports the responsible component and operating point. Designs without a characterization attachment use their declared electrical costs and the package model's regular leakage inputs.
