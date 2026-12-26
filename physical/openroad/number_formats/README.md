# Routed cells for number formats

One small block per format, all through the same flow on NanGate45, so their ratios can be compared: 4 x 4 cells of a
weight-stationary mesh, and the "foot" that scales a finished block and adds it to an fp32 running sum.

```bash
cd physical/openroad/number_formats    # needs docker (openroad/orfs), iverilog 12, numpy; about 40 minutes on 4 cores
docker run --rm -v $PWD:/w openroad/orfs cp /OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib /w/typ.lib
python3 ../sim/lib2verilog.py typ.lib cells.v --specify --skip-unsupported; echo "module TAPCELL_X1 (); endmodule" >> cells.v
# operands: mesh FMT W GEM, or foot S MODE LSB, for each line of list.txt
python3 vectors.py mesh vec/g32 0 32 1; python3 vectors.py foot vec/f_mxfp4 14 0 -2     # and so on
xargs -d '\n' -P 3 -I{} bash one.sh {} < list.txt        # RTL check, route, gate-level power with cell delays
for n in $(cut -d'|' -f1 list.txt); do bash zd.sh $n; done  # the same with zero delay
python3 collect.py out
```

Two synthesis traps this flow avoids. Written as `b + a*w`, Yosys builds a multiplier as wide as the sum, so the multiplier is a
module of its own. And its adders must map to the library's full adders. Without both, INT8 looked up to twice as costly
against FP8 as it is.

- `format_mesh.v`: INT8, INT4 x INT8, FP4 (E2M1) and FP8 (E4M3) cells with an exact W-bit sum.
- `block_foot.v`: block sum x two block scales, rounded to fp32, added to the running sum.
- `list.txt`: the twelve blocks. The result is `data/number_formats/nangate45_format_blocks.json`.
- `zeros.sh`: a routed INT8 block again with a share of its activations zero. The result is `data/number_formats/int8_zeros.json`.
