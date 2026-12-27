# bash width_gates.sh W NAME COLUMNS   a routed slice of D against exact products: zero delay and each cell's mean delay in this layout (mean_delays.py), 7 ns a clock. After width_slice.sh.
# Programs: tiles every 4 clocks with 2 vectors; 16 vectors a tile; and one block too few, which must give wrong sums.
S=$(cd "$(dirname "$0")/../../physical/openroad/array_slice" && pwd); W=$1; O=$W/out/$2; C=$3
[ -s $W/cells_gates.v ] || { python3 $S/../sim/lib2verilog.py $W/typ.lib $O/all.v --specify --skip-unsupported; python3 - $O/all.v $S/clkgate.v > $W/cells_gates.v <<'P'
import re, sys
print(re.sub(r"module CLKGATE_X\d .*?endmodule\n", "", open(sys.argv[1]).read(), flags=re.S) + open(sys.argv[2]).read())
P
}
python3 $S/plain.py $O; python3 $S/wrap.py $O 64 $C 16; python3 $S/mean_delays.py $O/routed.sdf $W/cells_gates.v $O/cells_mean.v
build() { iverilog -g2012 $1 -DGLS -s tb -P tb.R=64 -P tb.C=$C -P tb.LR=16 -P tb.A=2 -P tb.XR=0 -P tb.PER=7000 -o $O/$2.vvp $S/tb_slice.v $O/wrap.v $O/plain.v $S/sram_512x64.v $3 > $O/$2.build.log 2>&1; }
build "" zero $W/cells_gates.v & build -gspecify mean $O/cells_mean.v & wait
rm -f $O/gates_*.txt
while read -r m n p; do (echo "$m $p: $(vvp -n $O/$m.vvp $p | grep checked)" > $O/gates_$m$n.txt) & done <<'P'
zero 1 +B=18 +F=2 +M=2 +P=4 +VS=1
mean 1 +B=18 +F=2 +M=2 +P=4 +VS=1
mean 2 +B=5 +F=2 +M=16 +P=16 +VS=1
zero 3 +B=16 +F=2 +M=2 +P=4 +VS=1
P
wait; cat $O/gates_*.txt; date -u
