# Process-node layer: audit (Dec 20, 2026, base 30174db)

What exists before this branch, and what each piece can and cannot answer.

| piece | what it does | limits |
|---|---|---|
| vlsr/process_nodes.py + presets/fabric/process_nodes.yaml | Registry of two nodes (freepdk45, asap7) and their characterized lanes; reads data/process_nodes/{node}.json component evidence | ASAP7 has no bank-level SRAM and no cost scenario (`cost_scenario_nm: null`) |
| vlsr/process_wires.py | Registered on-die spans from ASAP7 routed evidence (M6-M8 geometry, loaded-line checks) | ASAP7 only |
| vlsr/process_routed_logic.py, process_quicklook.py | ASAP7 routed 4×4 Gemmini and one-lane FPnew as engines; quick comparisons | 4×4 meshes only, not the 64×64 arrays of the general chip |
| data/techpacks/{freepdk45,asap7}.yaml | Runtime file roles; ASAP7 carries 19 roles from 45 nm (clock tree, buffers, PDN, FIFOs...) | carried roles are 45 nm numbers labelled as such |
| data/process_nodes/asap7.json, asap7_replay.json | Routed ASAP7 Gemmini INT8/BF16 4×4, FPnew lane, SRAM 512×64 macro area and bit-cell hold leakage, wires; the replay file holds the matched FreePDK45 control on the same stimuli | the matched pairs are the 7 nm check used here |
| asap7_port/RESULTS.md | ngspice BSIM-CMG port of the VLSI studies: FO4, C0, leakage, bus 408 fJ, low swing 235 fJ, bond 1.42 fJ | circuit level, not a chip run |
| vlsr/dollar_model.py + presets/fabric/dollar_model.yaml | $/good die (negative-binomial yield, gross dies), package, $/M tokens; wafer price by node (CSET 2020 for 5/7/16/28/45 nm, trade press for 3 nm) | one defect-density range for all nodes; refuses dies above the reticle |
| vlsr/chipspec | One-page chip spec; `process.node` accepts only nangate45/freepdk45 for design bases | no way to ask for another node |
| quarantine/vlsr-build: node_scaling.py | 5/3 nm "anchors" | unsourced; not used |

Gaps this branch fills: a sourced per-node table (45, 7, 5, 3 nm), block scaling rules checked against the
ASAP7 matched pairs, per-node defect density and reticle/stitching in the dollar model, and `process: {node: ...}`
in chip specs (predictive provenance at 7, 5 and 3 nm for the general chip). The routed ASAP7 techpack path is
not changed.
