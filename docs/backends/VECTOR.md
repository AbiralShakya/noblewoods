# Nangate45 vector compute

> `elaborate_fpnew.py`, `run_vector.py` and `characterize_vector.sh`, named in the characterization flow below, are external RTL and layout scripts that are not part of this repository. The results ship as package data, so a VLSR run does not need them.

The hypothetical 45 nm fabric places a registered vector bank beside each local matrix array. FPnew supplies floating-point compare, convert, add, multiply, fused multiply-add, divide and square root. Ara supplies integer arithmetic, shifts, comparisons and predicate operations. Set `logic.vector_lanes`, `logic.vector_dividers`, `logic.vector_pipeline_registers` and `logic.vector_arithmetic` using the combinations in `vlsr design --catalog`. `vlsr design CONFIG --inspect` reports the selected clock, area, leakage, operation costs and native issue intervals. [Pinned sources and licenses](../../physical/openroad/upstream/README.md)

FPnew's typed floating-point operations and configurable register placement fit a bank whose operands are already scheduled and delivered by the fabric. An entire Ara or Saturn RVV accelerator would put vector register files and the RISC-V issue and memory machinery inside the measured boundary. FPnew has published silicon measurements. Ara's integer primitives cover full-width ID and predicate work alongside it. Nangate45 evaluation uses detailed-route measurements of the selected organization. [FPnew paper, § V](https://arxiv.org/abs/2007.01530) · [Ara](https://github.com/pulp-platform/ara) · [Saturn manual, § 1](https://saturn-vectors.org/)

## Contract and boundary

The arithmetic path uses FP32 with nearest-even rounding, including subnormals, signed zeros and canonical FP NaNs. The `fp32_bf16` option enables FPnew's parallel BF16 FMA, add and multiply. A kernel that explicitly issues `bf16_fma`, `bf16_add` or `bf16_mul` gets a BF16 result rounded once. The reference workloads keep their FP32 vector arithmetic and BF16 storage casts. FMA rounds once. The approximation recipes use a separate ties-away FP32-to-INT32 conversion to select their range-reduction bin. BF16 is a storage format with a dedicated measured cast in each direction. INT8 conversion uses FPnew's signed INT8 conversion. Signed INT4 input is the selected nibble, sign-extended into FPnew's INT8 converter. FP32-to-INT4 uses an INT32 conversion, signed min/max and a low-nibble mask. Integer arithmetic retains all 32 ID bits. A reduction step shares the FP32 add path. Row reductions can expose dependent steps and use named partial-result storage.

The measured boundary includes operand and result registers, decode, FPnew pipelines and divider state, Ara integer execution and the clock tree. An arithmetic lane has four 32-bit input words and one 32-bit output word. Each divider has two inputs and one output. The model has the same fixed-voltage clock domain for the vector bank and local matrix paths. Its ceiling is the lower of routed vector timing and the matrix clock limit. Thus vector timing can change matrix rate and weight-register intake. The sequencer, register file or operand store, local arbitration and physical cross-lane routing are outside the characterization. The workload charges declared storage and traffic through named memory resources.

An ordinary floating-point `compare` prices one FP32 max step. Typed predicate and index operations use the comparison and select primitives specified by the workload. The MoE router's top-k estimate includes score normalization, one candidate scan, and the declared normalization of the selected weights. The attention indexer prices a comparison and accumulation for each head score and one candidate comparison. Those operation counts describe score scans. Full index ordering and additional permutations require their own instructions and explicit traffic.

## Kernel instruction sequences

The scheduler expands each useful operation into primitive issues and sums its above-idle energy. All arithmetic primitives share the arithmetic port and divide/sqrt share the divider port. The physical floor reports their issue demands, while the mapped service applies the named bank placement and dependency latencies. A mapped panel issues the storage casts for the words it moves on the same port as its arithmetic. `--detail` reports the cost and dependent cycles of each recipe. Ideal results/s assumes independently available inputs and sufficient local storage.

- **Exp.** Compute `n = roundAway(x * log2(e))` with an FP32 multiply and signed conversion. Compute the reduced argument with two FMAs and split `ln(2)`. Evaluate the Arm degree-five approximation to `exp(r) - 1` with multiplications and FMAs. Form the binary32 scale from shifted integer exponents and the binary32 bias. Split the scale when its exponent lies outside the normal range. Reconstruct the result with an FMA and multiply. Comparisons and selects cover saturation and underflow. [Arm expf](https://raw.githubusercontent.com/ARM-software/optimized-routines/60cd7990b5ac254523f973e01747bb89e1a1a3a2/math/aarch64/advsimd/la/expf.c)
- **Expm1.** Use the same range reduction with the cancellation-safe Arm polynomial. Reconstruct with an FMA and `scale - 1`, using split scaling at the upper limit and selecting the input for tiny arguments. [Arm expm1f](https://raw.githubusercontent.com/ARM-software/optimized-routines/60cd7990b5ac254523f973e01747bb89e1a1a3a2/math/aarch64/advsimd/la/v_expm1f_inline.h)
- **Training log-sum-exp.** Decompose the positive shifted exponential sum into a binary exponent and a mantissa in `[1, 2)`. Compute `u = (mantissa - 1)/(mantissa + 1)` and evaluate `2u(1 + u²/3 + … + u¹²/13)` in FMAs. Add the exponent contribution with split `ln(2)`. The 4,638-input check observes at most 2 ULPs on finite sums from 1 through the largest normal binary32 value. Training index tensors carry their declared bytes to the memory path and serve as addresses for gather or loss selection.
- **Reciprocal and reciprocal square root.** Execute `div(1, x)` or `sqrt(x); div(1, root)`. Both rsqrt instructions share one divider port and incur dependent latency.
- **RoPE.** Read the paired activations and resident sine/cosine table. For each output, compute the second product and use native FMSUB to subtract it from the first product with one rounding.

The [instruction dependency graphs](../../vlsr/vector_recipes.py) specify every instruction and constant. The [accuracy runner](../../physical/openroad/sim/vector_accuracy.py) compares them with a 120-digit Decimal evaluation across all binary32 exponent bins, range-reduction transitions, overflow and underflow edges, special values, and seeded random encodings. The maximum error is an observation over this stimulus.

## Characterization

The flow uses Nangate45 TypTyp at 1.10 V and 25 °C, 50% target core utilization, CTS, detailed routing and OpenRCX parasitics. A separate STA run qualifies the usable period at proportional 20% input and output delays. Setup, hold, timing coverage and DRC are checked before collecting data. The gate simulation records accepted and completed requests and compares the result words with an independent software reference. Directed operands include the signed-zero, subnormal, cancellation, signed INT32 ID and saturation cases. Each active switching window follows an initial warmup and reports the count of completed instructions.

The real-operand capture uses the TinyStories Llama 15M checkpoint and a public-domain text. It includes shifted logits, online merges, normalization inputs, RoPE, conversions and sampling. Software instruction traces supply the intermediate bit patterns of each lowered recipe. A random-bit stream gives a separate data sensitivity. Per-operation dynamic energy is the difference between active and idle dynamic energy divided by completed instructions. Clocked idle dynamic energy and leakage are charged once over elapsed time. The zero-delay activity boundary excludes data glitches. The packaged bank measurements use Icarus Verilog 12.0 for the routed activity. The Verilator version in the workflow describes RTL checks. Per-op increments are measured in saturated single-op windows. The mixed window records total retirements, so per-op contributions in that window remain unresolved. [Stimulus generator](../../physical/openroad/sim/vector_operands.py)

The accuracy runner ships here:

```bash
python3 physical/openroad/sim/vector_accuracy.py work/accuracy.json
```

The RTL and layout steps used external scripts:

```bash
# Record of the original run, not a command to copy: these three scripts are not in this repository.
python3 physical/openroad/flow/elaborate_fpnew.py work/fpnew_bank.v
python3 physical/openroad/sim/run_vector.py work/rtl --lanes 1 --dividers 1 \
    --pipeline-registers 3 --verilator --record work/rtl-check.json
physical/openroad/scripts/characterize_vector.sh 1 1 3 2.56 "$IVERILOG_LIB" \
    work/route out/bank work/fpnew_bank.v work/operands.json work/rtl-check.json
```

## Published 45 nm cross-checks

Published figures serve as order-of-magnitude cross-checks. Horowitz's ISSCC 2014 Fig. 1.1.9 gives 0.9 pJ for FP32 add and 3.7 pJ for FP32 multiply at 0.9 V. Holding capacitance and activity fixed while applying `E ∝ V²` would give 1.34 and 5.53 pJ at 1.10 V. The four-lane, one-divider bank measures 21.96 and 22.78 pJ above idle. Its add and multiply share the general FMA pipeline and activate the registered lane interface. The measured windows include the lane's operand and result switching, operation selection and clocked pipeline state. Library, pipeline structure, and operand-distribution differences remain after the voltage normalization. [Horowitz, Fig. 1.1.9](https://pages.cs.wisc.edu/~markhill/restricted/isscc2014_horowitz_power_scaling.pdf#page=5)

Galal's 45 nm throughput-optimized double-precision FMA point is 6.6 pJ per fused result after converting its 0.0033 W/GFLOP using two FLOPs per result. The four-lane, one-divider bank's 24.64 pJ FP32 FMA is 3.7× that separate library and design point. The Galal point is optimized for energy on a different process library and voltage operating point. Saleh and Swartzlander report 3,811 µm² for an FP32 adder, 9,482 µm² for a multiplier and 16,104 µm² for a fused dot-product unit. The measured difference between the one- and four-lane banks is 22,936 µm² of cells per added lane. That difference covers the whole registered arithmetic lane, including integer, conversion and comparison blocks. [Galal, Table 7.1](https://vlsiweb.stanford.edu/people/alum/pdf/1211_SamehGalal_FP_Design.pdf#page=114) · [Saleh and Swartzlander, Tables 1–2](https://iccd.et.tudelft.nl/2008/proceedings/427saleh.pdf#page=4)

## Bank choice and workload sensitivity

| Lanes | Div/sqrt ports | Pipeline registers | Arithmetic | Core mm² | Clock ceiling GHz | Leakage mW | Idle pJ/cycle | FMA pJ | Exp pJ | Ideal Gexp/s at routed ceiling |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 3 | FP32 | 0.08006 | 0.3894 | 0.838 | 17.01 | 24.54 | 355.44 | 0.01498 |
| 1 | 1 | 3 | FP32 + BF16 | 0.08744 | 0.3903 | 0.904 | 18.94 | 25.44 | 374.12 | 0.01501 |
| 1 | 1 | 5 | FP32 | 0.08750 | 0.3931 | 0.891 | 23.28 | 25.14 | 365.93 | 0.01512 |
| 4 | 1 | 3 | FP32 | 0.21527 | 0.3897 | 2.269 | 48.86 | 24.64 | 359.60 | 0.05996 |
| 4 | 2 | 3 | FP32 | 0.25022 | 0.3900 | 2.625 | 54.67 | 24.76 | 361.55 | 0.06000 |
| 8 | 1 | 5 | FP32 | 0.45618 | 0.3849 | 4.738 | 137.05 | 25.21 | 369.38 | 0.11843 |

The default uses four arithmetic lanes, two div/sqrt ports and three FPnew pipeline registers. Exp occupies 26 arithmetic slots, and expm1 occupies 35. Native division and square root each sustain one result every 12 issue cycles per port in the measured stimulus. The deeper single-lane pipeline extends FP32 arithmetic result latency from five to seven cycles. The native BF16 option measures 9.74 pJ per FMA, 9.26 pJ per add and 8.28 pJ per multiply above idle.

### Sensitivity with the eight-row matrix

These results hold the Gemmini 8×8 INT8 and two-stage 8×4 BF16 meshes, shared 0.3255 GHz clock, workloads and memory fixed. Rates are tokens/s.

| Vector lanes / dividers / registers | Arithmetic | HBM decode | LPDDR prefill | Causal attention | Speculative serving |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 / 1 / 3 | FP32 | 10.800 | 64.436 | 448,092 | 1.359 |
| 1 / 1 / 3 | FP32 + BF16 | 10.800 | 64.436 | 448,092 | 1.359 |
| 1 / 1 / 5 | FP32 | 10.796 | 64.436 | 446,785 | 1.359 |
| 4 / 1 / 3 | FP32 | 13.988 | 175.740 | 818,745 | 2.363 |
| 4 / 2 / 3 | FP32 | 14.033 | 178.709 | 1,079,366 | 2.370 |
| 8 / 1 / 5 | FP32 | 14.677 | 246.726 | 943,818 | 2.695 |

The four-lane, two-divider bank gives the highest attention throughput. The eight-lane bank improves LPDDR prefill throughput by 38% and speculative throughput by 14% at 82% more placed vector-bank area. The reference arithmetic stays FP32, so enabling native BF16 at one lane changes area and switching energy while preserving instructions and throughput.

The catalogue and packaged records show the four reference workloads under each qualified vector-bank selection. The comparison holds the workloads, software arithmetic, Gemmini meshes, placement, memory and package fixed. The workload results depend on issue capacity, the shared clock, and the special-function instruction sequences. The packaged records include TTFT and TPOT. [Vector data](../../data/openroad/nangate45_fpnew_characterization.json) · [Gemmini mesh characterization](GEMMINI.md)
