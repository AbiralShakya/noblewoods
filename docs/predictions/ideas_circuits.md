# Ideas, circuits: verbs, algebra and predictions

Written 23 December 2026, 10:31 AM Pacific, before any of the verbs existed and before any run that could confirm a number below. The published values were known
when this was written (they are the reason the papers were chosen); the rules were not chosen by them. Where a rule already misses on paper, the miss is stated here.

## 1. The verbs

**Part.** One circuit, per copy: what it takes (`period_ns` at stated corners), what it costs (`energy_pj` an operation at a stated activity, `idle_pj` a clock,
`leakage_w`, `area_um2`), where it was characterized (`node`, `library`, `volts`, `celsius`), its source, and a one-sigma relative error for each quantity.

**swap(chip, block, part).** Puts the part in the chip file. The engine compiles it in place of its own block. With N copies of the block, all others unchanged:

    T_clock   = max over blocks in the domain of period(block, corner of the chip)
    A_used    = A_used + N (a_new - a_old)
    P_leak    = P_leak + N (l_new - l_old)
    P_idle    = P_idle + N (i_new - i_old) / T_clock
    E_op      = e_new for every operation the block does
    die       = fixed (refused when A_used > A_die), or grown at the same utilization: A_die x A_used'/A_used, on-die route x sqrt(A_die'/A_die)

Blocks of the 45 nm designs: `mac:int8`, `mac:bf16` (one cell), `lane` (one vector lane), `sram` (one bit of macro), `bus` (one lane, controllers to banks),
`hbm_phy` (one data lane of the interface). A published chip has no stated critical path: there a part may change energy, and a part slower than the vendor's clock is refused.

**inside(block, cell_old, cell_new, count, on_path).** A cell within a block, by difference, both cells from the same library and corner:

    period = period + on_path (d_new - d_old);   e, i, l, a = + count (new - old)

**carried(part, here, there).** A part characterized elsewhere, moved with a yardstick circuit that was characterized in both places: every quantity times yardstick(here) / yardstick(there).
The yardstick's own spread is added to the error. Without a yardstick a swap across libraries, transistor flavours or nodes is refused.

**supply(part, volts).** Delay ~ V / I(V), I = ln^2a(1 + exp((V - Vt) / (2 n kT/q))) (one expression from below threshold to velocity saturation), E = E0 (V/V0)^2,
leakage ~ V exp(sigma (V - V0) / (n kT/q)). `Vt`, `a`, `n` and `sigma` belong to the part: fitted to its own points if it has them, otherwise those of its transistor card.
An array of N cells uses the threshold of its slowest cell, Vt + z(N) sigma_Vt.

**copies(part, n, sigma, yield).** The slowest of n: d (1 + z sigma), z = Phi^-1(yield^(1/n)). 27,168 receivers at 99%: z = 4.96. 18 MiB of cells, one bad bit: z = 5.3 (one tail).

**link(...).** Driver, line, receiver as a linear network of N sections: x' = A x + B u, solved exactly bit by bit. Outputs: arrival, worst-case eye (sum of the magnitudes of all
cursors but the main one), energy a bit = charge drawn from each supply x its voltage for a random or a given bit stream, lanes that fit an edge or a bond pitch, serializer flops and clock.
Linear drivers only. A repeated wire is its segments in series.

**characterize.** From a SPICE deck (ngspice), a Liberty file, or a table of measured points, to a Part. Mismatch: every transistor's threshold moves by A_vt / sqrt(W L);
failure probabilities below 1e-4 by importance sampling centred on the nearest failure point.

**Error.** Every quantity's error is carried to tokens/s and J/token by running the chip again at plus and minus one sigma, one quantity at a time, and adding in squares. The two ends are reported, not only the width,
because a clock set by a maximum is not symmetric.

## 2. Silicon to be tested against

| | What | Node | Rule | Predicted | Published |
|---|---|---|---|---|---|
| S1 | FP32 multiply-add, energy an operation | 32 nm | our routed lane's (24.8 pJ, glitches x 1.56, clock 3.9 pJ: 42.5 pJ), C ~ sqrt(gate pitch x M1 pitch), V^2: x 0.63 | 26.8 pJ | 38.6 (56 mW at 1.45 GHz, 1.05 V), Kaul et al., ISSCC 2012, text and Fig. 10.3.5 |
| S2 | the same | 28 nm FDSOI | the same, x 0.41 | 17.6 pJ | 16.9 without leakage (17 - 1.6 mW at 910 MHz, 0.9 V), FPMax, arXiv 1606.07852, Table I |
| S3 | the same circuit against supply | 32 nm | supply(), 45 nm card's Vt and slope, nothing fitted | 1.2 V: 1.6 to 1.75 GHz. 0.3 V: within a factor of 3 of 1.75 MHz | 1.8 GHz, 96 mW at 1.2 V; 1.75 MHz, 11 uW at 0.3 V |
| S4 | SRAM access against supply | 45 nm SOI | supply() with the slowest of 512k cells | 0.57 V over 1.2 V: 5 to 10 times. With the typical cell only 2.4 | 8.5 (0.4 to 3.4 ns), Qazi et al., JSSC 2011, abstract |
| S5 | SRAM energy against supply | 40 nm | V^2 | 0.81 V over 1.21 V: 0.448 | 0.473 (25.03 to 11.84 uW/MHz), TCAS-I 2026, 10.1109/tcsi.2025.3649044, abstract |
| S6 | capacitively driven 10 mm pair | 90 nm | link(), R = 0.20 kohm/mm, C = 0.28 pF/mm, 311 fF in series, as the paper states | 1% eye at 0.5 Gb/s driven hard and 1.25 through the capacitor. Wire energy at random data 0.14 to 0.20 pJ/b | 1.35 Gb/s without DFE. 0.28 - 0.12 = 0.16 pJ/b between random and constant data. Mensink et al., JSSC 2010, Figs. 4, 9, 16 |
| S7 | low-swing pulses, a repeater each mm | 45 nm SOI | C of a 0.6 um pitch wire x 0.8 V x swing, one pulse for each 1; swing is not published, taken 0.35 V | 36 fJ/b/mm, 25 to 50 | 40.4, Park et al., DATE 2013, Table I |
| S8 | charge-recycling bus | 16 nm | a C V^2 / 4 with repeaters 0.4 of the wire | 11 fJ/b/mm at 0.8 V, random; 17 at 1.0 V | 6.5 to 23.3 over supply and activity, Wilson et al., ISSCC 2016, abstract |
| S9 | 0.3 V in-package link, 0.6 mm | 16 nm | link(): line and pads at 0.3 V | 7 fJ/b for the line: a tenth of the I/O. The rest is 0.8 V circuitry we do not have | 62 fJ/b I/O, 424 PHY; eye 225 mV of 300, Lin et al., Hot Chips 2016 |
| S10 | hybrid bond, 5.76 um | 12 nm | one signal a bond at 2.4 GHz, 13.5 of 33.5 bonds carry signals; energy of bond, driver and receiver | 3.6 TB/s/mm2. 3 to 4 fJ/b | 3.4 TB/s/mm2 and 20 fJ/b, Sinha et al., IEDM 2020, abstract |
| S11 | 8 x 10 Gb/s over a silicon interposer | 45 nm SOI | link() with 45 nm serializer | under 1.5 pJ/b: about a quarter | 5.3, Dickson et al., JSSC 2012 |
| S12 | slow over typical delay of four cells | 45 nm | Liberty reader on NanGate45 | 3.01, 2.97, 3.32, 3.10 to 1% | docs/results/one_corner.md, first table |

Expected overall: energies set by wire capacitance within 25%. Energies set by circuits we have not drawn (receivers, serializers, clocking) low by 3 to 6 times.
Logic scaled by pitch and V^2 within 35%, low where the published design is much faster than ours, because speed costs gate size and ours are small.

## 3. Into a step

`nw45_vlsr_realistic`, BF16. Known beforehand, from the unedited chip: Qwen3-0.6B, decode, 16 users, 4,096 tokens: 16.58 ms and 1.181 J, of which arrays 0.162 J, clocks 0.208, leakage and
standby 0.55, HBM 0.184, bus 0.037, SRAM 0.010, HBM interface 0.016. Slow periods: BF16 cell 6.02 ns, lane 4.92, INT8 cell 4.33, SRAM 3.75, bus 2.92 (two bits a clock).

| | Edit | Predicted |
|---|---|---|
| E1 | BF16 cell, energy x 0.7 | -4% of a decode step's energy, no time. Forward and backward pass: -8 to -12%, because arrays are a larger share there |
| E2 | BF16 cell, delay x 0.8 | the clock stops at the lane, 4.92 ns, not at 4.82. Decode x 1.15 to 1.2 in speed; energy -7% because leakage is paid for less time |
| E3 | flip-flop, clock energy x 0.7 | -3 to -5% of energy in all three |
| E4 | SRAM macro, energy to 0 | under 1% in decode, under 3% in training. It does not matter |
| E5 | low-swing differential bus, shielded, energy / 2.6 | energy -2%. Lanes halve, because they fill the die edge: decode 10 to 25% slower. The circuit loses |
| E6 | charge-recycling single-ended bus, energy / 3 | -2 to -2.5% of energy, no lanes lost, if it meets the slow corner at half the supply. It will not at 45 nm: V/2 = 0.55 V is 0.17 V above threshold. Half-swing segments need 3 or more times the repeaters |
| E7 | HBM interface 1.4 to 0.5 pJ/b | -4% of decode energy, less in training |
| E8 | Backward against forward | the same ordering of blocks. The backward pass writes gradients, so bus and HBM weigh 1 to 3 points more |
| E9 | 8B against 0.6B | HBM and bus shares grow, arrays' share falls: the BF16 cell matters less and the interface more |

**When the circuit does not matter.** For each block we run an impossible part: no energy, no delay, no area, no leakage, one at a time. That is the ceiling of any idea about that block.
Predicted: in 0.6B decode no single on-die block other than the BF16 cell and its clock has a ceiling above 5% in energy, and none but the cell and the lane any in speed.
