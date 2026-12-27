# bash check_rtl_bf16.sh W: the BF16 slice's RTL against exact sums. W holds hf.v and its .vi files (README.md). Each row: S LR NB, then blocks B, folds F, vectors M, clocks a tile P.
# B P must be at least H R + 3 = 195 (S = 2) or 259 (S = 3). The rows marked MUST FAIL are one block too few, and one bit of one operand changed in the expected sums.
S0=$(cd "$(dirname "$0")" && pwd); W=$1; T=$(mktemp -d); export S0 W T
build() { iverilog -g2012 -I$W -s tb -P tb.S=$1 -P tb.LR=$2 -P tb.NB=$3 -o $T/$1_$2_$3.vvp $S0/tb_slice_bf16.v $S0/slice_bf16.v $S0/../array_slice/sram_512x64.v $W/hf.v; }
one() { set -- $1; d=$T/v_$4_$5_$6_$8; [ -s $d/done ] || { python3 -I $S0/exact_sums_bf16.py $d $4 $5 $6 4 64 $8 && touch $d/done && echo x > $d/done; }
  echo "S=$1 rows a clock $2, banks $3, blocks $4, folds $5, vectors $6, clocks a tile $7 ${8:+($8 operand) }${9:-}: $(vvp -n $T/$1_$2_$3.vvp +dir=$d +B=$4 +F=$5 +M=$6 +P=$7 | tail -1)"; }
export -f build one
for a in "2 8 2" "2 16 4" "3 8 2" "3 16 4"; do build $a & done; wait
printf '%s\n' "2 8 2 25 2 2 8" "2 8 2 13 2 16 16" "2 16 4 49 2 2 4" "2 16 4 25 2 8 8" "2 16 4 13 2 16 16" "3 8 2 33 2 2 8" "3 16 4 17 2 16 16" "2 8 2 24 2 2 8" "2 16 4 48 2 2 4" "2 8 2 25 2 4 8 wrong" | xargs -P ${JOBS:-12} -I{} bash -c 'one "{}"'
