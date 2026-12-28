# Other floorplans for two sum macros a column pair

For split D: 64 rows, 16 weight rows loaded a clock, two sum accesses a column pair a clock. Same RTL, macros and synthesis as [README.md](README.md). Results: [array_layout_d.md](../../../docs/results/array_layout_d.md).

`flow_d.tcl` is `flow.tcl` with three changes: the floorplan (`PLAN`), weight pins on metal 4 and metal 6 (on metal 6 alone 1,024 pins do not fit over 8 columns), and a stop after global routing (`GRT_ONLY=1`) that reports overflow instead of failing.

| PLAN | Macros |
|---|---|
| `facing` | The two macros of a column pair stand pin edge to pin edge, 28 um apart, the upper one flipped. The 64 read multiplexers are fixed in that gap under their pins, so a pair sends out one bundle of 64 read lanes |
| `stacked` | As `flow.tcl`: all macros one way up, multiplexers where the placer puts them. The control |
| `sides` | Half of the column pairs have their macros under the mesh, half above it, pins towards the mesh |

`WIDER=60` and `WIDER=130` make the block wider and lower at the same area; at 130 the macros stand two across.

`MARGIN=20` repairs output loads and slews to 20% under the libraries' limits, after placement and twice more on global-routing parasitics after the clock tree, with the typical library beside slow and fast, and holds with `HOLD_MARGIN` ns to spare, 0.005 by default. Without it the routed slices break those limits at hundreds of pins. A margin of 30 ps on hold put in 23,225 hold buffers, so we stopped that run. The second run of A and D takes `MARGIN=30` and the default hold margin, fixed before either result was known.

```bash
X=0 THREADS=14 PLAN=facing WIDER=130 MARGIN=20 bash run_d.sh W flat8r 64 8 16 2 6.2 0.60   # the repaired slice, detailed routing included; then sta.tcl, sim.sh and collect.py as in README.md
X=0 THREADS=5 GRT_ONLY=1 PLAN=facing WIDER=60 bash run_d.sh W facing8 64 8 16 2 6.2 0.60
python3 -I overflow.py W/out/facing8/flow_both.log W/out/facing8/congestion.rpt        # tracks used and over by layer, and where
PLAN=facing bash run_d.sh W facing8 64 8 16 2 6.2 0.60 route                           # detailed routing from the placed block
```
