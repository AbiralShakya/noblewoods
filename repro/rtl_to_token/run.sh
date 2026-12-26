#!/usr/bin/env bash
# bash run.sh FOLDER [NAME...]   Fetches the public designs of docs/predictions/rtl_to_token.md at their commits into FOLDER and puts each through vlsr circuit --rtl.
# Nothing of theirs is in this repository. Each layout takes 5 to 15 minutes; the ones that are refused take seconds.
set -u; here=$(cd "$(dirname "$0")" && pwd); W=$(mkdir -p "$1" && cd "$1" && pwd); shift
get() { [ -d "$W/$2" ] || { git init -q "$W/$2" && git -C "$W/$2" fetch -q --depth 1 "https://github.com/$1" "$3" && git -C "$W/$2" checkout -q FETCH_HEAD; }; }
get zeroasiccorp/logikbench logikbench 58539b81d9c622a6b55a4cabde5d6b1288b9fe1e                    # MIT
get omar1405/bfloat16-arithmetic bfloat16-arithmetic 0340ba55452429c74efe20aab65b5eb6698263eb      # MIT
get chiplab-research/bf16-fp32-ops bf16-fp32-ops 446a3e4052185c4cf5e159952e1571d3134ff83a          # Apache-2.0
get openhwgroup/cvfpu cvfpu e02e0ad8d9871d0ac3ba032151d9049141a2ea27                               # Solderpad 0.51; vendor/cvw Apache-2.0 with SHL-2.1
get pulp-platform/common_cells common_cells 1281545696eb3fcba50ec5b4275993476a3c710e               # Solderpad 0.51
get Eijz-Lucas/flex-fma flex-fma 443ae4e829f98ab450bfd21dc5aeeb3ce2b87358                          # Apache-2.0
L=$W/logikbench/logikbench/benchmarks/arithmetic; O=$W/bfloat16-arithmetic/rtl; B=$W/bf16-fp32-ops/rtl; C=$W/cvfpu/src; K=$W/common_cells; F=$W/flex-fma/rtl/fma
one() { n=$1; b=$2; shift 2; echo "== $n"; vlsr circuit "$b" "$@" --work "$W/out/$n" --save "$W/answers/$n" 2> >(tee "$W/$n.progress" >&2); }
muladds()  { one muladds mac:int8 --rtl "$L/muladds/rtl/muladds.v" --top muladds --ports w=b,y=out --param DW=8,OW=32; }
muladd()   { one muladd mac:int8 --rtl "$L/muladd/rtl/muladd.v" --top muladd --ports w=b,y=out --param DW=8,OW=32; }
macs()     { one macs mac:int8 --rtl "$L/macs/rtl/macs.v" --top macs --ports w=b --tie clear=0,en=1; }
fp_fma()   { one fp_fma mac:bf16 --rtl "$O"/fp_{fma,delay,delay_stage,normalize,round,shift_right_jam}.v --top fp_fma --ports w=b,y=result --tie rst=0,s_valid=1 --param EXP_W=8,FRAC_W=23,LATENCY=3; }
fmadd32()  { one fmadd32 mac:bf16 --rtl "$L/fmadd32/rtl/fmadd32.v" --top fmadd32 --ports w=b,y=r; }
chiplab()  { one chiplab mac:bf16 --rtl "$B"/a50_{bf16_mul,add32_align,round_pack}.sv "$here/chiplab_bf16.v" --top chiplab_bf16; }
cvfpu()    { one cvfpu mac:bf16 --rtl "$K"/src/{cf_math_pkg,lzc}.sv "$C"/fpnew_{pkg,classifier,rounding}.sv "$W/cvfpu/vendor/cvw/fma/fmalza.sv" "$C/fpnew_fma_multi.sv" "$here/cvfpu_bf16.sv" --top cvfpu_bf16 --include "$K/include"; }
flex_fma() { one flex_fma mac:bf16 --rtl "$F/fma_pkg.sv" $(find "$F" -name '*.sv' ! -name fma_pkg.sv | sort) --top fma_top --ports w=b,y=result --tie rst_n=1,mode=6,round_mode=0,valid_in=1,ready_out=1; }
for n in ${@:-muladd macs flex_fma muladds fp_fma cvfpu chiplab fmadd32}; do "$n"; done
