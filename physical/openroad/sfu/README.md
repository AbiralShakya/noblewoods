# Special-function unit (SFU): fp32 reciprocal, reciprocal square root, log2 and exp2

A general accelerator block, like a GPU's special-function unit: one per FPnew vector bank, beside its lanes and its
iterative divide/sqrt unit. It takes the 1/x of sigmoid and SiLU, the 1/sqrt(x) of the norms, natural logs (log2
plus a series near 1 on the lanes, vector_recipes.SFU_RECIPES) and, where a chip has no exp unit, exp (exp2 after a
lane multiply); true divisions stay on FPnew's IEEE divider.

Current block (`sfu.v` from `gen_rtl4.py`, card `vlsr/chipspec/data/sfu.json`, logs `signoff4/`): op 0 rcp,
1 rsqrt, 2 log2, 3 exp2; 11 stages; closes 3.138 ns at slow (+0.002 ns), typical and fast. The two-function
6-stage unit (`gen_rtl.py`, `signoff/`) is the earlier version, kept for its record.

## Spec
* fp32 in, fp32 out, one result per clock, `op` 0 = reciprocal, 1 = reciprocal square root.
* Method: table-indexed linear interpolation, f(X) ~ C0 - C1 Xl, from S. F. Oberman and M. Y. Siu, "A
  High-Performance Area-Efficient Multifunction Interpolator", ARITH-17, 2005, Sec. 2.2, eq. (1) (without its C2
  term; their Table 1 lists the quadratic configuration we also measured as `q24`). Index: the top 5 significand
  bits (rsqrt: plus the exponent parity), 32 + 64 table entries, C0 17 bits, C1 9 bits.
* Accuracy, exhaustive over every significand (`accuracy_exhaustive.json`): max relative error 1.37e-4 (rcp,
  12.8 good bits) and 6.3e-5 (rsqrt, 14.0 good bits). Not IEEE-exact; at most one bf16 ulp of change in any
  bf16-stored result.
* Specials: subnormal inputs flush to signed zero; rcp(+-0) = +-inf, rcp(+-inf) = +-0, rcp results below 2^-126
  flush to signed zero; rsqrt(+0) = +inf, rsqrt(-0) = -inf, rsqrt(x < 0) = qNaN, rsqrt(+inf) = +0; any NaN input
  gives the canonical qNaN 0x7fc00000.

## Files
| file | what |
|---|---|
| `sfu_model.py` | bit-accurate model and table generation; `accuracy()` is the exhaustive check |
| `measure_numerics.py` | candidates (q24, l16, l12) on real Qwen4 decode operands; `numerics_measured.json` |
| `gen_rtl.py` | the earlier two-function unit and `vectors_l12.txt` |
| `gen_rtl4.py` | writes the four-function `sfu.v` and `vectors4_l12.txt` |
| `measure_numerics_logexp.py`, `measure_gumbel_vocab.py` | log2 / exp2 candidates on Qwen4 operands and at vocabulary scale |
| `tb_sfu.v` | self-checking testbench, RTL or routed netlist with SDF (`-DGLS`) |
| `synth.ys`, `flow.tcl`, `sta.tcl`, `sfu.sdc`, `run_flow.sh` | Yosys + OpenROAD on NanGate45, STA at three corners |
| `gls.sh`, `power.tcl`, `qwen4_operands.py` | gate-level simulation with SDF; switching-activity power on Qwen4 operands |
| `characterize.py` | parses a flow directory into `vlsr/chipspec/data/sfu.json`, the card the engine reads |

## Flow
```
export PLAT=<OpenROAD-flow-scripts>/flow/platforms/nangate45 TLIB=<OpenROAD>/test/Nangate45   # and OPENROAD=<binary> if not on PATH
python gen_rtl4.py l12                       # RTL + vectors; iverilog -g2012 tb_sfu.v sfu.v && vvp a.out
OUT=/tmp/sfu/run bash run_flow.sh            # synthesis, place and route, STA slow / typ / fast
OUT=/tmp/sfu/run PY=<python with numpy> bash gls.sh   # GLS with SDF at each corner, power from VCDs
python characterize.py /tmp/sfu/run --write --signoff=signoff4  # the block card
```
Sign-off rules this flow enforces (the GDN tile of Dec 17-18 failed each of them): signal and clock routing on
metal2-metal7 only (metal8-10 left to the die); repair_design and repair_timing for setup and hold over a slow and a
fast scene; antenna check before and after repair and after detailed route; STA on extracted parasitics at all three
corners; SDF with interconnect delays for gate-level simulation.

Known limits: the NanGate45 tech LEF has no antenna rules, so the antenna check passes vacuously. Icarus Verilog 13
drops fractional delays of an SDF in TIMESCALE 1ns: `gls.sh` rewrites OpenSTA's SDF in integer picoseconds.
Icarus does not evaluate SDF timing checks (setup/hold); timing closure rests on STA, and the gate-level run checks
function under the annotated delays.
