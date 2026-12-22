# Process nodes

In a fabric configuration, `hardware.dies[].node` selects the owning die's logic and wiring. On-die SRAM follows its host die. An explicit `tiers[].node` on an on-die SRAM tier must agree with that die. External DRAM device technology and its attachment are specified separately. Cross-die routes that require compatible process endpoints must have evidence for both endpoints. Public timing configurations select their on-die wire technology through `hardware.tech`. Relative technology files resolve from the file that declares them, including inherited configurations.

```sh
vlsr design --catalog --json-out process-catalog.json
vlsr design examples/process/registered_ddr5.yaml --offline --detail --json-out projection-result.json
```

| Node | Characterized or modeled components | Unavailable or assumed |
| --- | --- | --- |
| FreePDK45 | Nangate45 logic, FreePDK45 wire models and OpenRAM. The catalog identifies each evidence boundary. | System-level assumptions follow the selected architecture. |
| ASAP7 | Nominal RVT inverter, routed 4×4 INT8 and BF16 Gemmini meshes, one native BF16/FP32 FPnew lane, a 16-lane registered datapath, and M6–M8 wire geometry. | The composed fabric uses modeled register placement and controller storage. Bank-level SRAM, independently qualified chip-to-chip endpoints, and fabrication cost and yield are unavailable. The kit is predictive. |
| 16, 14, 10 nm | Optional device and tight-pitch wire scaling for an unbuffered lane. | **Scaled, not characterized**. The estimate covers the stated lane and modeled switching case. |

The `banked_45nm` profile name identifies an existing fabric architecture. With ASAP7 ownership it selects the routed 4×4 compute scope and ASAP7 clocks and wires. The example prices a 4×4 BF16 projection, including on-die data transfer, register-window area, DDR5 device service and the separately modeled board attachment. The generated controller window pays for outstanding transactions and command state, including powered clock and leakage. The attachment PHY timing is reported as incomplete. The projection establishes the runnable remote-memory scope at the nominal operating point. Larger mappings can require local scratch SRAM.

ASAP7's nominated 512×64 6T122 bank has LEF outline and Liberty access arcs. Xyce supplies held-cell leakage and read-column evidence. An estimated write driver was checked across fin counts and bitline loads. Whole-bank timing and power require decoder, wordline, arbitration, clock and delivery characterization. A request for an unqualified bank reports the affected hardware field. The refusal JSON contains its field, reason and unavailable status. This revision has no process-specific override for SRAM.

The registered lane characterization is scoped to 16 simultaneous on-die lanes with extracted parasitics at 0.70 V and 25 °C. The VCD includes the reset-to-first-word transition and last useful capture. Over 129 clock slots at 500 ps, held, alternating and pseudorandom data deliver 2,048 useful bits and cross 0, 2,032 and 1,019 data transitions at both launch and capture. Dynamic power in the held case covers the powered clock network. The switching increment uses the difference from that powered idle. Leakage is separate.

The wire model retains ground and adjacent coupling terms and prices opposite-switch loading, via resistance and registered endpoint delay. For one-track M7, the controlled comparison holds pitch, length, endpoint loading, vias and switching convention fixed. At 10 and 100 µm respectively, the Xyce median delays for the modeled FasterCap shielded geometry are 16.640 and 187.142 ps. Using independent OpenRCX R and C for the bare LEF geometry gives 15.925 and 172.640 ps, a geometry/model residual of 0.715 and 14.502 ps. Both fit the corresponding twice-first-moment budgets. The tighter M8 point failed the convergence tolerance. M8 uses the accepted two-track geometry. Runtime routes charge each span, including pipelined boundaries and the resulting service rate.

## Predictive nodes for the general chip: 45, 7, 5 and 3 nm

A chip spec on a design base can set `process: {node: 45|7|5|3}` (`nangate45` and `45` are the characterized
library). At 7, 5 and 3 nm `vlsr.node_scaling` scales the characterized 45 nm blocks and every result carries
the scaling record (factors, bands, what stays unscaled); 7, 5 and 3 nm are **predictive**. The routed ASAP7
techpack path above is unchanged.

| block | rule (node / 45 nm) |
| --- | --- |
| logic energy (MAC, FPnew op, idle clock, weight write) | sqrt(CPP·P1) · V² |
| logic area | 45 → 7 nm cell-site area CPP·H; 7 → 5 → 3 nm the foundry's published density gains (1.84×, 1.6×) |
| leakage | simulated inverter leakage ratio (45 nm VTL vs ASAP7 RVT); 5 and 3 nm held at 7 nm (not published) |
| SRAM macros | area as logic to 7 nm, then the published HD bit-cell ratios; energy sqrt(area)·V²; H-tree wires c·V² |
| die outline | 840 mm² × used(node) / used(45 nm), floored by the HBM shoreline (two 14.2 × 11 mm stacks need a 13 mm side) |
| clock | the 45 nm routed clock (iso-clock) |
| HBM interface lanes and devices | unchanged |

The table, with every source sentence and the cells that are not published, is
[node_table.yaml](../data/process_nodes/node_table.yaml). `node_scaling.check_7nm()` predicts each matched ASAP7
block from the 45 nm control and reports the error; that error sets each factor's band. Predictions and measured
results: [docs/predictions/process_nodes.md](predictions/process_nodes.md).

## Circuit replay

The replay manifest records tool and dependency pins, artifact hashes, simulation windows, routed trials, and the FreePDK45 control. Recover files with a `local_file_revisions` entry from that commit using `git show REVISION:PATH`, and verify the recorded digest before replay. The component evidence records setup and hold, area, route legality, annotation, and activity at the selected points. Circuit values are nominal and scoped to the routed configuration. [Replay manifest](../data/process_nodes/asap7_replay.json) · [Component evidence](../data/process_nodes/asap7.json)

1. Use the manifest's ORFS image and matching RVT TT Liberty and PDK views. In `physical/openroad/flow/make_process_config.py`, set the original top, platform and tested period, with `--units-per-ns 1000` on ASAP7 and `--clock clock` for Gemmini. Run ORFS `route` and `do-finish` with `CORNER=TC` on ASAP7. Keep `6_final.{odb,sdc,spef,v}` and verify the empty `5_route_drc.rpt`. Use `NW_RESULTS`, `NW_LIBS`, `NW_TIME_UNIT_NS` and `NW_OUT` with `physical/openroad/scripts/nw_analyze.tcl`. Compare setup and hold at the same SDC boundary. The reference SDC budgets 20% of the period on each I/O boundary.
2. For the lane, convert the same Liberty files with `physical/openroad/sim/lib2verilog.py`. Compile the resulting simulation cells, the final netlist and `physical/openroad/sim/tb_parallel_link.v` with Icarus. Run `vvp` with `+pattern=0`, `1`, and `2` in separate directories. Run OpenSTA with `NW_VCD=activity.vcd NW_SCOPE=tb_parallel_link/dut` and collect each `sim.log`, `timing.json` and annotation sidecar. Run `python physical/openroad/scripts/read_lane_activity.py REPLAY_ROOT activity.json`, where `REPLAY_ROOT` contains directories `0`, `1` and `2`.
3. For the matrix and vector comparison, use the pinned bench sources, the original 4×4 Gemmini elaborations and FPnew with one lane, one divider, three registers and native BF16. The manifest records the RTL and simulation-tool hashes. Use the identical operand bit streams on both process arms. Run the matrix bench `measure_mesh.py` twice per precision, once on the elaborated RTL and once on the routed Verilog with `--cells`. Use `--cases 2`, the pinned matrix operand archive and the period in the manifest. Preserve all three phase VCD windows and check the 512 output elements per case. Use `vector_activity.py --lanes 1 --dividers 1 --pipeline-registers 3 --native-bf16` with the pinned vector operand stream. The matched vector replay uses 256 cycles on both process arms. The ASAP7 runtime record uses a separate 128-cycle activity window with the same retired-operation accounting. Charge idle dynamic, incremental active work and leakage separately. The FreePDK45 activity uses the certified clock, with I/O delays constrained at that clock. The scope of this comparison is the same useful circuit work and charge boundary.
4. Run `python -m physical.fastercap.geom.check_asap7_line XYCE BEOL_JSON DEVICE_JSON OUTPUT --openrcx SPEF_DIR` with the two M7 bare-bus extractions in the manifest. The geometry generator is `physical/fastercap/geom/asap7_beol.py`. The loaded checker uses 32 and 64 distributed sections and reports the geometry residual before selecting the usable wire evidence.
5. Use the pinned 6T122 views with `read_asap7_sram.py`. For the read transient, patch the pinned OpenFinRAM `scripts/characterize_read.py` adaptation from `"level = 110"` to `"level = 107"` in `prep_models`. Use the pinned TT device card and invoke `--mode power --simulator xyce --real-device --depths 256 --vdd 0.7 --models TT_CARD --parasitics-json PARASITICS --sim-exe XYCE --workdir READ_OUT`. The read uses the midpoint of the geometric 0.02588–0.04527 fF per-position bitline bracket. Path-dependent deck includes identify the adapted model. For the write, invoke `probe_asap7_sram_write.py XYCE ADAPTED_TT_CARD OPENFINRAM_SCRIPT PARASITICS WRITE_OUT`. Its output records both imported-input hashes as well as the model hash.

### Rebuild the bare M7 extracts

Use the Linux amd64 image in `sources.openrcx_bare_m7`. The two DEFs have three vertical M7 wires with 0.064 µm center pitch and 0.032 µm LEF width. Use the exact platform LEF and extraction rules. Run from the release checkout.

```sh
mkdir -p replay-inputs
docker run --rm --platform linux/amd64 --user "$(id -u):$(id -g)" \
  -v "$PWD:/replay" -w /replay \
  openroad/orfs@sha256:dbf400f2b7c9efca23c566f4fd0f2033192edaf46bdb096e0428209b23bfc26d \
  bash -ec '
    set -o pipefail
    source /OpenROAD-flow-scripts/env.sh >/dev/null 2>&1
    platform=/OpenROAD-flow-scripts/flow/platforms/asap7
    export NW_TECH_LEF="$platform/lef/asap7_tech_1x_201209.lef"
    export NW_RULES="$platform/rcx_patterns.rules"
    printf "%s\n" \
      "7694bf4f8ef2f9745e4579f454788a0cf048e8605320f32d1d83ec540ed4ca41  $NW_TECH_LEF" \
      "32a117e5e866d3de1406e8f18d65b6f1857781f156638941a4769e25ef5252cc  $NW_RULES" \
      "3c9a28f68c090884601884757d3854425bece54859242b88f42269dc4201a357  physical/openroad/bus/make_bus_def.py" \
      "c7481afc74fe385e2a85c3fc67004cc10f9f61d1345986eeb13aa980ec905525  physical/openroad/bus/bus_rcx.tcl" |
      sha256sum -c
    dbu=$(awk "/DATABASE MICRONS/ {print \$3; exit}" "$NW_TECH_LEF")
    for length in 10 100; do
      export NW_DEF="replay-inputs/M7-$length.def"
      export NW_SPEF="replay-inputs/M7-$length.generated.spef"
      python3 physical/openroad/bus/make_bus_def.py --bits 3 --layer M7 \
        --direction VERTICAL --pitch-um 0.064 --width-um 0.032 \
        --length-um "$length" --dbu "$dbu" --out "$NW_DEF"
      openroad -no_init -exit physical/openroad/bus/bus_rcx.tcl
    done'
```

OpenRCX emits a wall-clock `*DATE` header. Restore the recorded headers when reproducing the archival byte stream. Leave all extracted payload lines intact. Verify the two DEF and both SPEF digests before using `replay-inputs` as `SPEF_DIR` in the loaded checker.

```sh
(
  cd replay-inputs
  for length in 10 100; do
    sed 's/^\*DATE ".*"$/\*DATE "22:13:57 Thursday December 10, 2026"/' \
      "M7-$length.generated.spef" > "M7-$length.spef"
  done
  sha256sum -c <<'SHA256'
9379964ea62df49fe4ee44a7a8f8d8aab1fe453b067f0abf87d8e75cfdf87921  M7-10.def
6b6636665317e5e5b20c248fafa9f84ca80b9074f6372df7463e34fdf0c0faeb  M7-100.def
0d244c3c146743c1519f6c60c093fab3552b64d9916aa707064b0bb9df46f788  M7-10.spef
0b58a805406d4159d6dcaab9f499e9df7b83ce793e656c8e7beef0220ecfff26  M7-100.spef
SHA256
)
```

### Obtain the activity stimuli

Use the [pinned TinyStories release](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add) and obtain access to the [pinned Meta Llama 2 tokenizer](https://huggingface.co/meta-llama/Llama-2-7b-hf/tree/01c7f73d771dfac7d292323805ebc428287df4f9) under the [Llama 2 Community License](https://www.llama.com/llama2/license/). The publisher marks the checkpoint MIT. Use an authenticated Hugging Face account that has been granted tokenizer access. Run from the release checkout.

```sh
mkdir -p replay-inputs
hf download karpathy/tinyllamas stories15M.bin \
  --revision 0bd21da7698eaf29a0d7de3992de8a46ef624add --local-dir replay-inputs
hf download meta-llama/Llama-2-7b-hf tokenizer.model \
  --revision 01c7f73d771dfac7d292323805ebc428287df4f9 --local-dir replay-inputs
(
  cd replay-inputs
  sha256sum -c <<'SHA256'
cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a  stories15M.bin
9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347  tokenizer.model
SHA256
)
```

In a little-endian x86-64 Python environment with NumPy 2.5.5 and SentencePiece 0.2.1, run the two captures independently. Both use 64 samples per site. The vector capture uses 128 tokens. The matrix capture uses 384 tokens across repetitions of the same public-domain excerpt and emits a separate intermediate JSON and matrix provenance sidecar. Only proceed with the measured replay if both output digests match.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python physical/openroad/sim/vector_operands.py \
  replay-inputs/stories15M.bin replay-inputs/tokenizer.model \
  replay-inputs/vector-operands.json --samples 64
python physical/openroad/sim/vector_operands.py \
  replay-inputs/stories15M.bin replay-inputs/tokenizer.model \
  replay-inputs/matrix-vector-intermediate.json --samples 64 \
  --matrix-operands replay-inputs/matrix.npz
(
  cd replay-inputs
  sha256sum -c <<'SHA256'
9bb6c033591faedcd10c2d9dc2f26038ff890a344493a6f4f0f7292705e427a3  vector-operands.json
2f4921151867641b2d6bb2939e4a80f3a2ccb2a1ac78ef2ee662523072dd2ea6  matrix.npz
SHA256
)
```

The matrix and vector stimuli supply bit patterns for both process arms of the published activity comparisons. The operands are separate from the routed timing and area measurements. The SRAM circuit replay requires the exact OpenFinRAM periphery source pinned in the manifest. Obtain that input independently from the [pinned upstream repository](https://github.com/shao-chien-lu/OpenFinRAM/tree/751afff49d7f6ea6071c366732fbbe80c5f4c2e6), for which the pin has no declared root license. Verify the periphery and adapted-deck hashes in the manifest.

## Quick-look wire and device scaling

```sh
vlsr design examples/process/tight_pitch_14nm.yaml --quick-look --json-out quick-look.json
```

Use a `process_quick_look` mapping with `node_nm`, `length_mm` and `lane_gbps`. Use a positive on-die length within the modeled reticle diagonal. Quick look accepts its own JSON output and rejects evaluation and floorplan options. The device comparison uses the nearest eligible characterized inverter, currently ASAP7 for 16, 14 and 10 nm. Device ratios use Stillmaker and Baas, and the wire R, C and via resistance use the 2016 IRDS More Moore tight-pitch roadmap entries. [Device scaling](https://vcl.ece.ucdavis.edu/pubs/2017.02.VLSIintegration.TechScale/) [IRDS roadmap](https://irds.ieee.org/images/files/pdf/2016_MM.pdf#page=15)

The lane uses the nearest eligible full-swing unbuffered driver and receiver anchor, currently FreePDK45. Each result reports the reciprocal of the endpoint and twice-first-moment delay budget, with ideal input steps and modeled opposite switching. A request above the budget is outside this conservative estimate. The actual maximum remains unresolved. Wire transition energy is conditional on the modeled neighbor loading and equal rise and fall counts. The console and JSON include separate endpoint delay, resistance and capacitance sensitivities.
