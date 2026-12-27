# Other floorplans for two sum macros a column pair

For split D: 64 rows, 16 weight rows loaded a clock, two sum accesses a column pair a clock. Same RTL, macros and synthesis as [README.md](README.md). Results: [array_layout_d.md](../../../docs/results/array_layout_d.md).

`flow_d.tcl` is `flow.tcl` with three changes: the floorplan (`PLAN`), weight pins on metal 4 and metal 6 (on metal 6 alone 1,024 pins do not fit over 8 columns), and a stop after global routing (`GRT_ONLY=1`) that reports overflow instead of failing.

| PLAN | Macros |
|---|---|
| `facing` | The two macros of a column pair stand pin edge to pin edge, 28 um apart, the upper one flipped. The 64 read multiplexers are fixed in that gap under their pins, so a pair sends out one bundle of 64 read lanes |
| `stacked` | As `flow.tcl`: all macros one way up, multiplexers where the placer puts them. The control |
| `sides` | Half of the column pairs have their macros under the mesh, half above it, pins towards the mesh |

`WIDER=60` and `WIDER=130` make the block wider and lower at the same area; at 130 the macros stand two across.

```bash
X=0 THREADS=5 GRT_ONLY=1 PLAN=facing WIDER=60 bash run_d.sh W facing8 64 8 16 2 6.2 0.60
python3 -I overflow.py W/out/facing8/flow_both.log W/out/facing8/congestion.rpt        # tracks used and over by layer, and where
PLAN=facing bash run_d.sh W facing8 64 8 16 2 6.2 0.60 route                           # detailed routing from the placed block
```
