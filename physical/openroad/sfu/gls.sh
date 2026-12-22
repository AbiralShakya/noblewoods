#!/bin/bash
# Gate-level simulation of the routed SFU with a corner's SDF (cell and interconnect delays), then OpenSTA power
# from the VCDs (real Qwen4 operand streams and an idle window).
#   OUT=<flow dir> TLIB=<OpenROAD>/test/Nangate45 bash gls.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); cd "$here"
OUT=${OUT:?}; TLIB=${TLIB:?set TLIB to test/Nangate45 of an OpenROAD checkout}; OPENROAD=${OPENROAD:-openroad}
PERIOD=${PERIOD:-3138}
python3 ../sim/lib2verilog.py "$TLIB/Nangate45_typ.lib" "$OUT/cells_spec.v" --specify --skip-unsupported > /dev/null
# the well tap / endcap cell has no Liberty function (and is absent from the corner libraries): an empty module
grep -q "module TAPCELL_X1" "$OUT/cells_spec.v" || echo "module TAPCELL_X1 (); endmodule" >> "$OUT/cells_spec.v"
python3 - "$OUT/routed.v" "$OUT/sfu_wrap.v" <<'PY'
import re, sys
src = open(sys.argv[1]).read()
head = src[:src.index(");")]
ports = [p.strip() for p in head[head.index("(") + 1:].split(",")]
conn = []
for p in ports:
    m = re.match(r"\\(\w+)\[(\d+)\]", p)
    conn.append(f".\\{m.group(1)}[{m.group(2)}] ({m.group(1)}[{m.group(2)}])" if m else f".{p}({p})")
open(sys.argv[2], "w").write(
    "module sfu_wrap(input clk, input rst_n, input valid_i, input [1:0] op_i, input [31:0] x_i,\n"
    "                output valid_o, output [31:0] y_o);\n  sfu u(" + ",\n    ".join(c + " " for c in conn) + ");\nendmodule\n")
PY
iverilog -g2012 -gspecify -ginterconnect -DGLS -s tb_sfu -o "$OUT/gls.vvp" tb_sfu.v "$OUT/sfu_wrap.v" "$OUT/routed.v" "$OUT/cells_spec.v"
python3 -c "print('generating Qwen4 operand vectors')" && PYTHONPATH=../../.. "${PY:-python3}" qwen4_operands.py "$OUT/qv" > /dev/null
# OpenSTA writes (min::max) triples in ns; Icarus 13 truncates fractional ns (see sim/lib2verilog.py): rewrite every
# delay in integer ps, min:typ:max with typ = min (single-corner files: min = max), TIMESCALE 1ps
for c in slow typ fast; do
  python3 - "$OUT/routed_$c.sdf" "$OUT/routed_${c}_ps.sdf" <<'PY'
import re, sys
s = open(sys.argv[1]).read().replace("(TIMESCALE 1ns)", "(TIMESCALE 1ps)")
def ps(m):
    a, b = (float(v) * 1000 for v in (m.group(1), m.group(2)))
    return f"({round(a)}:{round(a)}:{round(b)})"
s = "\n".join(re.sub(r"\((-?[0-9.]+)::(-?[0-9.]+)\)", ps, l) if ("IOPATH" in l or "INTERCONNECT" in l) else l
              for l in s.split("\n"))
open(sys.argv[2], "w").write(s)
PY
done
# all runs in parallel: the full random/edge vector set at each corner, and at typical the switching-activity runs
for c in slow typ fast; do
  vvp -n "$OUT/gls.vvp" +sdf="$OUT/routed_${c}_ps.sdf" +period=$PERIOD +vec=vectors4_l12.txt ${MAXV:+ +max=$MAXV} \
    > "$OUT/gls_${c}_random.log" 2>&1 &
done
for w in rcp rsqrt log2 exp2; do
  vvp -n "$OUT/gls.vvp" +sdf="$OUT/routed_typ_ps.sdf" +period=$PERIOD +vec="$OUT/qv/qwen4_$w.txt" +vcd="$OUT/act_$w.vcd" > "$OUT/gls_act_$w.log" 2>&1 &
done
vvp -n "$OUT/gls.vvp" +sdf="$OUT/routed_typ_ps.sdf" +period=$PERIOD +idle=4000 +vcd="$OUT/act_idle.vcd" > "$OUT/gls_act_idle.log" 2>&1 &
wait
for f in "$OUT"/gls_*.log; do echo "$f: $(grep -E "SFU TB" "$f" | tail -1) $(grep -cE "^(PASS)$" "$f")"; done
for w in rcp rsqrt log2 exp2 idle; do
  OUT=$OUT VCD=$OUT/act_$w.vcd LIB=$TLIB/Nangate45_typ.lib "$OPENROAD" -no_init -exit power.tcl > "$OUT/power_$w.log" 2>&1
  grep -E "^Total|Annotated" "$OUT/power_$w.log"
done
