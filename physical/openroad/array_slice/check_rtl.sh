# RTL against exact products: R C LR A, then blocks B, vectors M, clocks a tile P, clocks a vector VS, registers beside the macros X. B P must be at least R + 3 (X = 0) or R + 5: the rows with 64 of 67 or 69 clocks, and 128 of 133, must fail.
cd "$(dirname "$0")"; T=$(mktemp -d)
build() { iverilog -g2012 -s tb -P tb.R=$1 -P tb.C=4 -P tb.LR=$2 -P tb.A=$3 -P tb.XR=$4 -o $T/$1_$2_$3_$4.vvp tb_slice.v slice.v sram_512x64.v; }
build 64 8 1 0 & build 64 8 1 1 & build 64 8 2 0 & build 64 16 2 0 & build 64 16 2 1 & build 64 8 2 1 & build 128 16 2 0 & build 128 16 2 1 & wait
one() { set -- $1; echo "$*: $(vvp -n $T/$1_$3_$4_${9:-1}.vvp +B=$5 +M=$6 +P=$7 +VS=$8 | tail -1)"; }
export -f one; export T
printf '%s\n' "64 4 8 1 10 2 8 1" "64 4 8 1 3 16 32 2" "128 4 16 2 17 2 8 1" "128 4 16 2 9 16 16 1" "64 4 8 1 8 2 8 1" "128 4 16 2 16 2 8 1" "64 4 8 2 10 2 8 1" "64 4 8 2 5 16 16 1" "64 4 8 1 10 2 8 1 0" "64 4 8 1 3 16 32 2 0" "64 4 8 2 5 16 16 1 0" "128 4 16 2 9 16 16 1 0" "64 4 16 2 17 2 4 1 0" "64 4 16 2 5 16 16 1 0" "64 4 16 2 16 2 4 1 0" "64 4 16 2 18 2 4 1" | xargs -P 4 -I{} bash -c 'one "{}"'
