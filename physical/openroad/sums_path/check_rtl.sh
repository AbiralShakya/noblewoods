# A's slice with a second, far home for its sums, against exact products. F registers each way, HOME (0 local, 1 far, 2 mixed), then B blocks, M vectors, P clocks a tile, VS clocks a vector.
# B P must be at least R + 3 + 2F for far sums: the last three rows are too short and must fail.
cd "$(dirname "$0")"; T=$(mktemp -d)
for f in 1 2 3; do iverilog -g2012 -s tb -P tb.R=64 -P tb.C=4 -P tb.LR=8 -P tb.A=1 -P tb.XR=0 -P tb.FR=$f -o $T/$f.vvp tb_slice.v slice.v ../array_slice/sram_512x64.v; done
for a in "1 0 3 16 32 2" "1 1 5 16 16 1" "1 1 9 2 8 1" "2 1 9 2 8 1" "2 1 5 15 16 1" "3 1 5 16 16 1" "3 1 10 2 8 1" "3 2 4 16 32 2" "3 2 10 2 8 1" "1 1 8 2 8 1" "3 1 9 2 8 1" "3 1 4 16 16 1"; do
  set -- $a; echo "F=$1 HOME=$2 B=$3 M=$4 P=$5 VS=$6: $(vvp -n $T/$1.vvp +HOME=$2 +B=$3 +M=$4 +P=$5 +VS=$6 | tail -1)"; done
