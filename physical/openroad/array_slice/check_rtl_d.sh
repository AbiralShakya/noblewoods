# D's RTL against exact products: 64 rows, 16 loaded a clock, two sum accesses. X B M P VS as in check_rtl.sh; the last row is one block too few and must fail.
cd "$(dirname "$0")"; T=$(mktemp -d)
for x in 0 1; do iverilog -g2012 -s tb -P tb.R=64 -P tb.C=4 -P tb.LR=16 -P tb.A=2 -P tb.XR=$x -o $T/$x.vvp tb_slice.v slice.v sram_512x64.v; done
for a in "0 18 2 4 1" "1 18 2 4 1" "0 18 4 4 1" "0 9 8 8 1" "0 5 16 16 1" "1 5 16 16 1" "0 16 2 4 1"; do set -- $a; echo "X=$1 blocks $2 vectors $3 clocks a tile $4: $(vvp -n $T/$1.vvp +B=$2 +M=$3 +P=$4 +VS=$5 | tail -1)"; done
