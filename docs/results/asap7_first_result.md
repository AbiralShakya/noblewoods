# The final 45 nm chip spec at 7 nm (ASAP7 predictive): first result

<!-- bundles: dated, a record of December 2026 -->
*A record, kept as it was: these results come from two early design files, not from today's chips. Today's: [bundles](../../bundles/README.md).*

Specs: `examples/process_packs/final_45nm.yaml` and `examples/process_packs/final_7nm.yaml` (Qwen4-35B-A3B decode, batch 16,
4,096-token context, two HBM4 stacks). The 7 nm run uses **ASAP7 predictive numbers** (ASU/Arm r1p7, no foundry
data) for the compute banks, their clock and the on-die wires; it carries from 45 nm, and reports in the result's
`techpack` block: the SRAM macros (no ASAP7 OpenRAM table), off-die PHY lanes, the PDN pad study and the runtime
roles listed in `data/techpacks/asap7.yaml`.

What differs from the 45 nm spec, and why:
- each 64×64 matrix is a 16×16 grid of the routed ASAP7 4×4 Gemmini mesh, inter-mesh wires and clock tree unpriced
  (the 45 nm path prices them from its routed 8×8 block), so 7 nm matrix energy is a lower bound;
- the routed ASAP7 cores close at 4.5 ns (0.222 GHz) against 0.319 GHz at 45 nm: the ASAP7 flow was not
  timing-optimized, so this is a slower clock than a production 7 nm flow would give;
- local SRAM 4 MiB instead of 2 MiB (the controller read windows compile to 3.0 MB at 7 nm);
- the port converters are the 45 nm routed circuits, carried: the ASAP7 vector bank has no cast instructions, so they supply the casts; the 64 pipelined dividers are 45 nm circuits too.

## Hand prediction (written before the 7 nm run)

- **Time per token.** Decode at batch 16 is HBM-bound on this chip, and HBM is unchanged. The matrix peak drops with
  the clock (8 × 4,096 MACs × 0.222 GHz = 7.3 TMAC/s against 10.4) and the vector unit slows by the same 0.70×;
  the GDN engine is a declared circuit at its own clock. Prediction: tokens/s **0.80–1.00×** the 45 nm value.
- **Energy per token.** Per-op logic energy falls about 5× (bf16 MAC 7.99 → 1.39 pJ, FMA 24.8 → 4.9 pJ), matrix
  leakage 4.1 W → 0.03 W, on-die wires 0.34–0.49×; HBM core and PHY energy and SRAM macro energy are carried at their
  45 nm values. With logic about half of the 45 nm token energy, prediction: J/token **0.45–0.70×** the 45 nm value.
- **Compute area.** Matrix banks 450.6 mm² → 55.4 mm² (from the compiled spec, not a prediction); die area is set by
  the carried SRAM and the HBM edge, so it shrinks far less than 8×.

### Correction after the 45 nm run, before the 7 nm run

The 45 nm point (release options only; none of the study's 16-row broadcast weight load) is not HBM-bound: 23.61
tokens/s, 677.7 ms per step, of which the matrix unit's shift-chain weight loads take 281 ms and the vector unit most
of the rest; HBM time is negligible. So the time premise above is wrong. Revised: tokens/s about **0.70×** (the
clock ratio, 0.222 / 0.319), since the step is clocked logic. Energy at 45 nm is 91 % time-paid (static 1.37 J/token = 32 W,
of which leakage at temperature is 7.0 W: matrix 5.1, SRAM 1.8, vector 0.15; the other ~25 W is the stated standby
of memory, controllers and links; matrix clock tree 1.15 J/token = 27 W), so J/token follows
the always-on power: the matrix clock and leakage shrink with ASAP7, carried SRAM and HBM standby do not, and the
step is 1.43× longer. Revised J/token: **0.5–0.8×**, held to the original 0.45–0.70× band for scoring.

## Result (ASAP7 predictive numbers)

`vlsr design examples/process_packs/final_{45,7}nm.yaml --offline`, Qwen4-35B-A3B decode, batch 16, context 4,096:

| | 45 nm (FreePDK45) | 7 nm (ASAP7, predictive) | 7 nm / 45 nm |
|---|---:|---:|---:|
| tokens/s | 23.61 | 19.41 | 0.82× |
| J/token | 2.783 | 1.641 | 0.59× |
| power | 65.7 W | 31.9 W | 0.48× |
| step | 677.7 ms | 824.3 ms | 1.22× |
| matrix time | 281 ms | 392 ms | 1.39× |
| vector time | 295 ms | 357 ms | 1.21× |
| matrix clock tree | 1.15 J/token | 0.17 J/token | 0.14× |
| static (leakage + standby) | 1.37 J/token (32 W) | 1.41 J/token (27 W) | 1.03× |
| matrix leakage at temperature | 5.07 W | 0.03 W |  |

**Against the prediction.**

- **J/token, 0.59×:** inside both the original band (0.45–0.70×) and the revised band (0.5–0.8×).
- **Tokens/s, 0.82×:** inside the original 0.80–1.00× band, but for the wrong reason, since the step is not
  HBM-bound. It misses the revised 0.70×. The matrix slows by about the clock ratio (1.39× against 1.43×). Vector time
  grows less (1.21×). Two candidate causes, not yet separated by a run: the routed ASAP7 BF16 mesh runs at full rate
  (fewer BF16 folds whose partial sums the vector unit merges), and the ASAP7 bank has native BF16 instructions.

**What it says.** At 7 nm a token costs 0.59× the energy, and 86 % of it is static power that the process change did
not touch: HBM standby, controllers, links and SRAM macros are all carried at their 45 nm values. The matrix clock tree
falls from 1.15 to 0.17 J/token and matrix leakage from 5 W to 0.03 W. So the next lever at 7 nm is the always-on
memory side, not the arithmetic.

**Two configuration errors, caught before this result.**

1. My first 7 nm run let each routed 4×4 mesh load its own weight rows (16 rows per cycle into the 64×64 grid,
   against 1 at 45 nm). It also pipelined folds where the 45 nm design does not. It gave 72.25 tokens/s and 0.573
   J/token, but it was not the same chip.
2. The updated configuration resolves the weight loads but did not merge partial sums on the vector unit. It gave 22.86 tokens/s
   and 1.402 J/token: the 45 nm design pays 121 ms of int32 partial-sum adds that this run left out.

The grid now matches the 45 nm mesh on all three: one shift chain, no fold pipelining, and partial sums on the vector
unit (`tests/test_asap7_path.py`).

**Differences that remain**, by construction of the routed ASAP7 circuits:

- the BF16 mesh is full rate, against half rate at 45 nm;
- native BF16 add, multiply and FMA instructions;
- the wires between meshes are not priced;
- the dividers, port converters, GDN engine, SRAM macros and off-die lanes are carried 45 nm circuits.
