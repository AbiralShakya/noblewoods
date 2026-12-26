# RTL against exact products: R C LR A, then blocks B, vectors M, clocks a tile P, clocks a vector VS, registers beside the macros X. B = 8 on 64 rows and 16 on 128 are one block too few and must fail.
cd "$(dirname "$0")"; T=$(mktemp -d)
one() { set -- $1; X=${9:-1}; iverilog -g2012 -s tb -P tb.R=$1 -P tb.C=$2 -P tb.LR=$3 -P tb.A=$4 -P tb.B=$5 -P tb.M=$6 -P tb.P=$7 -P tb.VS=$8 -P tb.XR=$X -o $T/$1_$4_$5_$6_$X.vvp tb_slice.v slice.v sram_512x64.v && echo "$*: $(vvp -n $T/$1_$4_$5_$6_$X.vvp | tail -1)"; }
export -f one; export T
printf '%s\n' "64 4 8 1 10 2 8 1" "64 4 8 1 3 16 32 2" "128 4 16 2 17 2 8 1" "128 4 16 2 9 16 16 1" "64 4 8 1 8 2 8 1" "128 4 16 2 16 2 8 1" "64 4 8 2 10 2 8 1" "64 4 8 2 5 16 16 1" "64 4 8 1 10 2 8 1 0" "64 4 8 1 3 16 32 2 0" "64 4 8 2 5 16 16 1 0" "128 4 16 2 9 16 16 1 0" | xargs -P 4 -I{} bash -c 'one "{}"'
