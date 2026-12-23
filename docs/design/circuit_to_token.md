# Circuit to token: the design notes

What limits each step of the workbench's Circuit to token tab, what a designer does about it, and what each change gave. The tab keeps the drawings, the equations with the values of the chip on screen, and the changes to
try; the text is here. Chip: `examples/chips/nw45_vlsr_realistic.yaml` with Qwen3-8B, decode, 16 users, 4,096 tokens, unless a note says otherwise. Results are the engine's as of 22 December 2026, before the read-back wait of partial sums
([sum_readback.md](../results/sum_readback.md)). Everything is modelled.

## Model

### Model, layer by layer

**Limit.** Two kinds of work with opposite demands. Mixing tokens reads the cache or state of every user, so its cost follows context length and arithmetic format. The feed-forward half reads weights, so its cost follows how many tokens share each read.

```text
Y = X W: 2 T d_in d_out FLOP, d_in d_out weights read once
HBM bytes per token = (weights + cache) / tokens per step
share of the step, largest operations
backward: dX = dY Wᵀ, dW = Xᵀ dY
```

**Consequence.** In decode, Qwen3-8B with 16 users spends half of each layer in attention, 0.92 of 1.87 ms, because its products run in BF16 and only 4 queries share each cached key. In training, one sequence of 2,048 tokens keeps 11.4 GB of activations, and Adam's moments take 65.5 GB, 4.3 times the weights.

| Change | Result |
|---|---|
| Backward pass | Qwen3-8B, 2,048 tokens, per layer: forward 293 ms, backward 335 ms, optimizer 70 ms |
| First layer | Mixture-of-experts models often start with dense blocks; Kimi K3.1 Pro has one |

**Not modelled.** A model larger than the chip's memory is timed as if it fitted. Where a product is fused with its activation, the engine runs the arrays' SRAM traffic after the products. That lengthens prefill and the forward pass of training; the size of the error is being measured.

## Circuits

### Transistor and wire

**Limit.** The number of wires that fit across one die edge sets the bandwidth from HBM into the die. Both HBM stacks sit on one 29.0 mm side. Half the tracks of metal 8 and metal 10 there are 27,168 wires, 1.13 TB/s at the bus clock, against 4.1 TB/s at the HBM pins.

```text
B = edge · ½ · Σ 1/pitch · f_bus
t_wire = n · (driver + 0.38 r c (L/n)²)  ≤  1/f_bus − overhead
E = (c L + repeaters) V² / 4 + flip-flops
bus energy per token
```

**Consequence.** Do not widen this bus. A step moves 17.3 GB over it, 15.3 ms of the 60.8, and the SRAM ports set the time. At the array clock it needs repeaters of size 2 in place of 6 and 441 fJ per bit in place of 481, and the step is 1.0% longer.

| Change | Result |
|---|---|
| Bus at the array clock | 260.3 tok/s (−1.0%), 232.8 mJ per token (+0.3%). The bits cost less and the longer step costs more. |
| Bus at three times the array clock, one flip-flop midway | 263.0 tok/s unchanged, 232.2 mJ per token. |
| Metal 8 alone | 262.1 tok/s (−0.3%), 232.4 mJ per token (+0.1%), 18,112 wires |
| Bus of 14.5 mm in place of 7.25 | 263.0 tok/s unchanged, 236.6 mJ per token (+1.9%) |

**Not modelled.** The repeaters close 1,569 ps at the slow corner, but the chip file slows the array clock 1.92 times for that corner and the bus follows it to 3,012 ps. The bus is derated twice, so its bandwidth could be 1.9 times higher. The sweep at three times the clock shows that this workload would not go faster. Metal 10 lanes are priced as metal 8, and the clock tree of a bus spread over the die is not counted.

### Low-swing drivers and receivers

**Limit.** The clocked receiver sets the floor. A StrongARM of 2.5 times minimum size, its strobe buffer and its hold latch use 113 fJ on every clock whether or not the bit changes, so at 50% activity the solved 300 mV link needs 2.8 mm of 45 nm wire before it uses less energy than a repeated full-swing one. The formula for L* leaves out the repeaters' steps and gives 2.5 mm.

```text
E_low = (a/2) c L V V_sw + E_clk
L* = E_clk / ((a/2) c V (V (1 + o) − V_sw))
margin = V_sw/2 − settling − noise − reference error ≥ z σ
bus energy per token
```

**Consequence.** On this bus the two are nearly even. Low swing would save 2.6 of 232 mJ per token, 1.1%, but a grounded shield beside every lane takes half the tracks at the die edge. That leaves 0.56 TB/s, and a bus of that bandwidth makes the step 1.0% longer. We keep full swing, whose margin does not rest on an assumed mismatch. Low swing pays where tracks are spare and the wire is longer than about 3 mm.

| Change | Result |
|---|---|
| Wire of 1.81 mm | 149 fJ per bit against 104 at full swing (+43%) |
| 5% of bits changing over 7.25 mm | 128 fJ per bit against 57 at full swing: the comparator is clocked for bits that do not change |
| Receiver of minimum size | 156 fJ per bit in place of 215, but the margin is 5.2 σ where 6.3 are needed: 0.6% of dies would have a failing lane |
| Bandwidth left with a shield per lane, as the bus at the array clock | 0.564 TB/s: 260.3 tok/s (−1.0%) |

**Not modelled.** Threshold mismatch is assumed at 2.0 mV·µm, since the design kit gives none. At 3.0 the margin falls to 5.1 σ and some receivers of the bus would fail. The low rail is a linear regulator, which spends the full 1.1 V on every charge. A switched regulator would cut the wire term by up to 3.7 times and the formula's break-even from 2.5 to 2.0 mm.

### Clocks, latches and timing

**Limit.** Timing is not limited by the storage cells. At the slow corner a flip-flop, skew and jitter take 292 ps of the 6,025 ps array cycle. Power is: every weight, activation and sum register is clocked while its array counts as busy, and that is 10.5 W, 17% of the chip.

```text
T = t_cq + t_setup + skew + jitter + t_logic
P_clk = P_idle · [g (b + (1 − b) r) + 1 − g]
the same with b = share of multiplier slots used
clock energy per token
```

**Consequence.** Drive each cell's clock gate from its own valid bit, not from the array's busy signal. Arrays are busy for 69% of the step but use 43% of their multiplier slots, because rows wait for partial sums and weights. By the engine's own gate numbers that would take the arrays' clock from 10.0 to 7.2 W, about 11 mJ per token.

| Change | Result |
|---|---|
| No clock gates, and so no power gates | 262.5 mJ per token (+13%), 263.0 tok/s unchanged |
| Gates on the arrays only, no power gates | 247.5 mJ per token (+6.6%) |
| Typical corner for the whole die | 504.8 tok/s (+92%), 173.8 mJ per token (−25%): the period falls from 6,025 to 3,138 ps |
| Data 6.5 ps later than its setup time, slow corner | The flip-flop keeps the old bit |

**Not modelled.** No chip-level clock tree is charged to the run. The tree the open tools built spreads arrivals over 67 ns, 21 typical cycles, and takes 0.85 W at the typical clock. A usable one needs a mesh, or a clock per block with crossings between them, whose power and delay are not modelled. The gated-to-running ratio was measured on one cluster of 98 flip-flops and is applied to every cell.

### Leakage, power gating and voltage

**Limit.** Leakage and standby take 32.1 of the chip's 61.0 W for the whole step, and most of that is HBM standby, refresh and controllers. On the logic die the arrays wait for 31% of the step, and a power gate can use only pauses longer than its break-even: 327 ns for the switch alone, 393 ns with the slow, staggered wake the engine charges.

```text
t_even = E_wake / (P_on − P_gated)
E(V) = a C V² + I_leak V t_cycle(V)
standby energy per token = P_static · t_step / users
```

**Consequence.** Slow the arrays down rather than switch them off. Running the products that have slack at down to 0.70 V saves 45 mJ per token over clock gating alone, and switching idle arrays off saves 7.3. Standby falls with step time, so anything that shortens the step also saves 2.0 mJ per token for each millisecond.

| Change | Result |
|---|---|
| Lower the voltage of kernels with slack | 194.5 mJ per token (−16%), 263.0 tok/s unchanged |
| Clock gating only | 239.4 mJ per token (+3.1%), 263.0 tok/s unchanged |
| Transistor at 125 °C | 456 nA per µm of width in place of 128 at 25 °C, 3.6 times |

**Not modelled.** Two kinds of transistor are mixed: the bus and Fig. 1 use the low-threshold device, while the delays of the cell library that builds the arrays match the high-threshold one within about 25%. The voltage law is fitted to typical transistors at 25 °C. At the slow corner a gate loses more speed as the supply falls, so the slack at 0.70 V, and with it the 45 mJ, is not verified there. HBM standby is estimated from HBM3 currents, since no HBM4 figure is published; measured H200s allow 6.1 to 14.4 W a stack. Ungating all BF16 clocks at once would dip the supply by 14 to 44 mV, depending on the package, against a budget of 27.5 mV: they must be ungated by rows. The dies are held at 25 °C here. At 85 °C logic leakage is 2.2 times higher.

## Compute

### Multiply-add cell

**Limit.** The accumulation separates the formats, not the product. INT8 and BF16 both multiply 8-bit significands, 311 µm² of gates as drawn. The INT8 cell adds a 32-bit integer sum, 281 µm² of adder and register, and is 1,026 µm² routed. The BF16 cell aligns, adds and rounds an FP32 sum and is 10,169 µm².

```text
W = floor(log2(R · 127 · 127)) + 2
E_int8 = zero-delay energy + 0.42 · (gate-level − zero-delay)
E per token = (N_int8 · E_int8 + N_bf16 · E_bf16) / users
BF16 share of multiply-add energy
```

**Consequence.** Build the INT8 sum at its exact width. At 21 bits in the mesh and 27 in SRAM the results are bit-identical, one 64 × 64 mesh shrinks from 11.4 to 8.8 mm², and speed rises 6.8% because the partial sums that hold the arrays back are narrower. Then attack BF16 attention, which costs as much multiply-add energy as every INT8 product together.

| Change | Result |
|---|---|
| Sum register of 21 bits in the drawn cell | Whole chip with exact sums, vlsr.number_formats: 283.6 tok/s (+7.8%), 216.4 mJ per token (−6.8%) |
| MXFP4 weights and activations | Whole chip, analytic mapper: 234.3 tok/s against 227.5 (+3.0%), 217.4 mJ against 242.3 (−10%). The mesh is 4.9 mm² in place of 11.4. |
| Glitch energy as gate-level simulation gives it, not SPICE's 42% | 243.5 mJ per token (+4.9%), 263.0 tok/s unchanged |
| BF16 weights and activations | Whole chip, analytic mapper: 184.7 tok/s (−19%), 389.3 mJ per token (+61%) |

**Not modelled.** Our BF16 cell takes 3.7 times the energy of a published FP16 multiply and FP32 add scaled to 1.1 V, and pipeline registers do not account for that. If the published figure held here, the step would use about 9.7 mJ per token less, 4%. BF16 glitches borrow the FP8 cell's ratio, 0.90 of the zero-delay energy, and were not measured.

### Systolic array

**Limit.** On the largest products the array waits for the SRAM port that holds its partial sums. A 64-row column returns every sum to SRAM after 64 products, 512 B a clock per array, and the port moves 256 B a clock at one access per array clock, so half of the multiplier slots stay empty.

```text
T_sum = 8 B · M · C · (F − 1) / F / port
T_array = max(M, R / rows loaded per clock)
output fold = max(F · T_array + fill, F · T_sum)
use = F · M / output fold
```

**Consequence.** Put the same 32,768 multipliers in taller columns. At 128 rows a sum absorbs 128 products between two SRAM visits, the port demand per multiply-add halves, and the step runs at 329 tok/s in place of 263. The loader must then write 16 rows a clock: at 8, BF16 attention tiles, with M = 4, wait for their weights and the tall arrays are slower than the square ones, 251 tok/s. For a single user they are slower too, 55 against 67 tok/s.

| Change | Result |
|---|---|
| 4 arrays of 128 × 64, 16 rows loaded per clock | 328.5 tok/s (+25%), 217.7 mJ per token (−6%) |
| 4 rows of weights per clock in place of 8 | 225.0 tok/s (−14%), 266.7 mJ per token (+15%). INT8 tiles still load within M; BF16 attention tiles, with M = 4, do not. |
| Weight row written in all columns at once, no delay registers | 77.1 tok/s (−71%), 678 mJ per token (+192%). Tiles start 71 clocks apart in INT8 and 53 in BF16. |
| 8 × 8 dot-product tiles, 32 rows per clock | 272.0 tok/s (+3%), 219.1 mJ per token (−6%) |

**Not modelled.** A BF16 sum can be read again only 3R + 2 clocks after it was started, and these runs leave that wait out. Our register-level model shows that attention needs 2 separate sums for each output block on 64 rows and 4 on 128, 2 and 6 KB more an array. With one, the speeds would be about 200 tok/s in place of 263 and 143 in place of 329. The options sum_readback and sums_per_block put the wait and the copies into a run. Loading 16 rows a clock into 64 × 64 arrays is refused: the skewed loader's delay registers bring the logic die to 847.6 mm² against 840 mm². Meshes above 8 × 8 are composed from a routed block, not routed. The small buffer that lets sums wait for the port is not in the area.

## Memory

### Memory hierarchy

**Limit.** SRAM ports. At one access a port each 6.02 ns array clock, local SRAM moves 0.34 TB/s and shared SRAM 0.68 TB/s, below the 1.13 TB/s of the bus and the 2.78 TB/s of HBM. Layers that wait for one of the two take 60 of the 61 ms in a step.

```text
B_level = ports × width × f_array
t_level = bytes / B_level
re-read factor = HBM bytes / (weights + KV cache)
```

**Consequence.** Buy port rate, not capacity. SRAM on its own clock would give 346.5 tok/s, 32% more, while doubling the local capacity gives nothing. Decoding needs little shared SRAM: 4 MiB in place of 16 keeps the speed, saves 2.5% of the energy and frees 147 mm².

| Change | Result |
|---|---|
| Local 4 MiB, shared 8 MiB (now 2 and 16) | 263.1 tok/s, unchanged, 229.5 mJ per token (−1.1%) and 746 mm² in place of 820. |
| Local 1 MiB | 235.3 tok/s (−11%), 248 mJ per token (+7%). Attention works in smaller blocks: 31.9 ms a step against 24.8. |
| Shared 4 MiB in place of 16 | 263.1 tok/s, unchanged, and 226 mJ per token (−2.5%). 147 mm² of the die become free. |
| Activations in HBM in place of SRAM | 268.8 tok/s (+2%) at 232 mJ per token. HBM has more spare bandwidth than the shared SRAM port. |

**Not modelled.** Bandwidth does not grow with capacity here: a 4 MiB local SRAM has twice the macros and the same port width. SRAM read energy leaves out wires inside a macro, about 50% more. The shared-SRAM result was measured for decoding at 16 users, and at 64 users with 128-row arrays. Prefill and training were not measured and hold more activations.

### SRAM, DRAM and HBM

**Limit.** HBM4 keeps two bank groups per stack ID, reads in one group must be 2.5 ns apart, and all-bank refresh blocks 490 ns of every 3,900 ns. With 3 clocks between stack IDs that leaves 68% of the pins carrying data. It does not limit this chip: the bus to the arrays accepts 1.13 TB/s of the 2.78 TB/s delivered.

```text
columns = t_burst / max(tCCDS, tCCDL / 2, (tCCDS + tCCDR) / 2)
share = columns × (1 − tRFC / tREFI)
idle per token = (P_standby + P_refresh) × t_step / tokens
C_BL = I_cell Δt / ΔV,   E = N_col C_BL ΔV V_DD
```

**Consequence.** Size the HBM to the bus, not to the arrays' peak. One stack delivers 1.39 TB/s, still above the bus, and removing the other saves 50 mJ per token at the same speed: 10.8 W of standby and refresh and 2.3 W of controller standby. That holds while the model fits 48 GiB. The limit to move next is the SRAM port rate.

| Change | Result |
|---|---|
| 2 clocks between stack IDs in place of 3 (68% to 86% of the pins) | 263.0 tok/s and 232 mJ per token, both unchanged. |
| One HBM4 stack in place of two | 263.0 tok/s, unchanged. Energy falls from 232 to 182 mJ per token and power from 61.0 to 47.8 W. Capacity halves to 48 GiB: Qwen3-8B fits, Qwen4-35B-A3B with its lookup table does not. |
| SRAM on its own clock in place of the array clock | 346.5 tok/s (+32%) and 204 mJ per token (−12%). The clock crossing this needs is not priced. |

**Not modelled.** tRCD, tRP, tRAS and tFAW are Ramulator's estimates of vendor values. A queue of 64 reads a channel in place of 128 gives 57% of the pins, not 68%. Per-bank refresh, which HBM4 allows (280 ns per bank), is not modelled and could recover up to 13% of the pins. HBM4 device energy is scaled from HBM3 currents. Three idle H200s measure 35 to 45 W for six stacks, which puts an HBM4 stack between 6.1 and 14.4 W before refresh, against 9.9 here. As drawn, about 190 of the 18 MiB of SRAM bits would fail to read at the worst corner; pull-downs of 300 nm in place of 205 fix that for 7% more cell area. SRAM read energy leaves out the wires inside a macro, about 50% more for this one, or about 2 mJ per token.

## Packaging

### Bumps and bonds

**Limit.** Contact density, which goes as 1 / pitch²: 59 per mm² for C4 bumps, 772 for 36 µm microbumps, 12,346 for a 9 µm hybrid bond. It decides how much bandwidth can enter through the face of a die and how slowly each wire may run.

```text
C = 2 (C_pad + C_ESD)
E = C V² / 4, random data, 1.1 V
area = BW / (rate × ½ × density), 1 Gb/s each
```

**Consequence.** At 1 Gb/s per contact, this chip's memory bandwidth takes 10% of the die through microbumps and 0.6% through hybrid bonds. C4 bumps would need more than the whole die, so HBM sits beside the logic on an interposer and runs 2,048 pins at 8 Gb/s. Stacked SRAM and DRAM use hybrid bonds and run at the core clock without serialisers.

| Change | Result |
|---|---|
| Hybrid bond pitch 9 to 3 µm | 12,346 to 111,111 contacts per mm²; landing area for 4.1 TB/s 5.3 to 0.59 mm² |
| 5 V ESD rating on the microbump, from 30 V | Load 58.9 to 17.4 fF, energy 17.8 to 5.3 fJ per bit |
| Heat flux 0.5 to 1.5 W/mm² | Drop across the joint: microbump 4.0 to 12 K, hybrid 0.48 to 1.4 K |

**Not modelled.** Clocking, receivers and repair are not in these energies. ESD load above 5 V is scaled in proportion from one cell. The microbump's heat was measured at 50 µm pitch and is applied to all pitches. No bond yield is modelled.

### Wires in the package

**Limit.** Bumps, not wires, set the edge: 50 µm bumps in a field 1.2 mm deep give 373 signals per mm, and the two wiring layers could hold 500. One HBM4 stack takes 5.5 mm. The lane itself closes at 8.25 Gb/s over 4 mm, 3% above what HBM4 needs.

```text
n = f_signal × depth / p² per mm of edge
R = ρ / (w t)
1 / rate = t_flops + 1.2 t_delay
E = α/2 × (C_wire + C_pads) V²
```

**Consequence.** Keep 2 µm wires at a 4 µm pitch and shield or forward the clock. Finer 0.5 µm lines quadruple the tracks, which the bumps cannot use, and their resistance cuts the lane to 6.2 Gb/s.

| Change | Result |
|---|---|
| 0.5 µm silicon lines | Refused: the lane closes at 6.22 Gb/s over 4 mm and HBM4 needs 8. |
| 3 µm lines, as published for HBM routing | Refused by 0.1%: 7.993 Gb/s. Its eye at 8 Gb/s is 90% open, wider than the default's 75%, so the refusal comes from the one-bit-in-flight rule. |
| Organic substrate, C4 bumps | Refused: 59 signals per mm, so a stack takes 34.8 mm of edge and a side offers 20.3 mm. |
| Neighbours switching the other way, drawn only | The edge arrives after 55 ps in place of 35. Under the engine's rule the lane would close at 6.88 Gb/s. |

**Not modelled.** The engine times these lanes with still neighbours but sizes the on-die bus for neighbours switching the other way. At a Miller factor of 2 no preset here reaches 8 Gb/s, and this chip's HBM4 would be refused. A source-synchronous link needs only the eye, which stays 75% open at 8 Gb/s without noise or jitter. The RDL and bridge presets cannot be run from a chip file yet.

### Package

**Limit.** Side-by-side packaging spends edge: two HBM4 outlines take 28.4 mm of a 29.0 mm die side, and each lane drives 4 mm of wire at 0.25 pJ per bit. Stacking HBM on the die removes both, and gains no speed here, because arrays and SRAM ports set the time.

```text
sites = A_die / p²
E_attach = e_lane × 8 × bytes per token
```

**Consequence.** Choose the package for capacity, edge and heat before speed. The attachment is 2.0 mJ of 232 mJ per token, so moving from 2.5D to microbumps can save at most 0.9%, and the longer average bus route on the die takes back more than that.

| Change | Result |
|---|---|
| HBM on the logic die, 50 µm microbumps | 263.0 tok/s, unchanged. 235 mJ per token (+1.1%): the lane falls from 0.250 to 0.024 pJ per bit, and the on-die bus rises from 0.48 to 0.91 pJ per bit. |
| A 64 MiB SRAM die hybrid bonded at 9 µm | 263.0 tok/s, unchanged. 259 mJ per token (+11%) and 68.0 W: the added SRAM leaks 6.9 W and removes 0.3% of the HBM traffic. |
| Four chips on one interposer | 923.7 tok/s (3.5 times) at 247 mJ per token (+7%) and 228 W. |

**Not modelled.** The lane energy leaves out the PHY: clocking, serialisers and training. Measured interfaces take 0.5 pJ per bit in Intel 4, 1.4 in 32 nm and 5.3 in 45 nm. We found no HBM PHY built in 45 nm; at 1.4 the token here would cost 12 mJ more (5%). Yield and assembly cost are not in these numbers. Every package runs at 25 °C on this page; the heat step gives the temperatures.

### Die floorplan

**Limit.** Two limits meet on this die. Area: 820 of 840 mm² are used, so nothing can be added without removing a block. Edge: every wire between HBM and the arrays crosses one 29.0 mm side, where half of metal 8 and 10 holds 27,168 wires, 1.13 TB/s at 332 MHz.

```text
N_wires = share × side × (1/p_M8 + 1/p_M10)
B_bus = N_wires × f_bus / 8
side needed = 8 B_HBM / (f_bus × share × (1/p_M8 + 1/p_M10))
L_PHY = 2,048 × 8 Gb/s / density
```

**Consequence.** The bus has room to spare on this workload. Cutting it to two thirds of its wires costs 0.3% of the speed and halving its clock 1.0%, because the SRAM ports set the time. Dropping one HBM stack returns 30 mm² (20.7 mm² of controllers and 9.4 mm² of read reorder buffer) at the same speed.

| Change | Result |
|---|---|
| Bus on metal 8 only (18,112 wires, 0.75 TB/s) | 262.1 tok/s (−0.3%) and 232 mJ per token. |
| Bus at the array clock in place of twice that | 260.3 tok/s (−1.0%) and 233 mJ per token. |
| Four matrix arrays in place of eight | 194.7 tok/s (−26%) and 269 mJ per token (+16%). Half the arrays, 585 mm² used. |
| Bus twice as long, 14.5 mm | 263.0 tok/s, unchanged, and 237 mJ per token (+1.9%). The repeaters still close the clock; each bit costs more. |

**Not modelled.** Placement is drawn, not routed, and a die 97.6% full of blocks leaves little for routing channels, clock and power. The 70% usable edge and the 50% track share are assumptions. Metal 10 also carries power. HBM on two sides would double the edge and is not modelled. A third or fourth stack is refused: four need 880 mm².

### Heat and power delivery

**Limit.** Heat does not limit this die. 66 W over a 100 mm copper sink into 45 °C air puts the hottest transistor at 51 °C and HBM at 60 °C, against 85 °C allowed. At 42 mW/mm² it runs about 20 times below the power density of a data-centre GPU.

```text
ΔT_sink = P × R_conv
ΔT_HBM ≈ (P / A) × t / 2k
ΔV = 2 (r I ln(…) / 2π + r_x J L² / 8 + I R_pad)
```

**Consequence.** Air cooling is enough up to about 180 W in this package, 2.7 times today's power, and HBM reaches its limit before the logic does. Spend the margin on speed or on 3D stacking, not on a better cooler.

| Change | Result |
|---|---|
| HBM on the logic die, same air cooler | Logic at 67.8 °C and HBM at 65.5 °C, from 51.3 and 59.6. HBM stacks add 13.4 K to the logic's path, and 85 °C arrives at 1.8 times this power in place of 2.7. |
| Cold plate, 0.011 K/W, in place of air | Logic at 48.9 °C and HBM at 57.2 °C, 2.4 K cooler. 85 °C arrives at 3.3 times this power. Tokens per second do not change. |
| Supply pads every 450 µm in place of 270 | 57 mV of static loss, twice the 27.5 mV budget, from 18.4 mV. |

**Not modelled.** The engine holds every die at 25 °C on this page, below the 45 °C coolant, so it understates leakage. Held at 50 °C the chip keeps 263.0 tok/s and takes 235 mJ per token (+1.2%), 61.8 W. This solver runs 3 to 6 °C above HotSpot on a test pair. A finer lattice would allow 315 µm pad spacing (27.2 mV). Load steps, package inductance and electromigration are not in the supply loss.

## Links

### Copper SerDes

**Limit.** Loss sets the limit. At 106.25 GBd a 1 m cable with 8 dB boards loses 30.8 dB at Nyquist, which leaves 4.1 mV between a level and its threshold against 0.91 mV rms of error and a margin of 2.1 dB where 3 dB is needed.

```text
margin = 20 log₁₀(A_s / N_i), N_i exceeded at a rate of 2 × 10⁻⁴
A_s = 0.95 h₀ / 3
e = 0.644 + 0.0551 L
P_port = 8 B e, whether or not data is sent
```

**Consequence.** Loss is taken out of the boards before more equaliser is added: 4 dB boards with 1.5 m of the same cable lose 26.6 dB, reach 2.8 dB of margin and save 0.23 pJ/bit. A port sized for bursts costs its full power all the time, so its bandwidth is set by the traffic of the step and not by the chip's edge.

| Change | Result |
|---|---|
| 4 dB boards and 1.5 m of cable, 26.6 dB | Margin 2.8 dB against 2.1 dB. Energy 2.11 pJ/bit against 2.34. |
| 10 dB boards, 34.5 dB | Margin 0.7 dB. Receiver noise rises to 41% of the error variance and the level spacing falls to 3.16 mV. |
| 33 mm package traces in place of 12 mm | Margin −0.4 dB. The main cursor falls from 12.9 to 8.2 mV. |
| Decision feedback off | Signal over residual ISI falls from 19.8 dB to −5.7 dB, because the FFE leaves a first postcursor of 0.82. |

**Not modelled.** Sequence detection is not modelled; with it the official code gives 4.0 dB on this channel. The energy fit covers 5 to 28 nm parts and misses held-out transceivers by 29% in the median and 48% at worst, so the 16.8 W port is uncertain by about 8 W. The link's area and its place on the die edge are not modelled.

### Optical link

**Limit.** Conversion sets the energy, not distance. 50 m of fibre loses 0.02 dB of the 13.9 dB budget, and 2.2 of the 2.97 pJ/bit are the two electrical hops between each chip and its optical engine.

```text
P_laser (dBm) = sensitivity + Σ loss
e_laser = P_laser / (η R)
OMA = |T(λ, 0 V) − T(λ, 1.6 V)| P
ΔT for one dip width = FWHM / (dλ/dT)
```

**Consequence.** Light is used where copper does not reach, beyond about 1.5 m at 200 Gb/s a pair, and the engine is put beside the chip to shorten the electrical hop. At 900 GB/s each way the published co-packaged figure of 6.25 pJ/bit is 45 W against 15 W for copper at its reach.

| Change | Result |
|---|---|
| 2 km of fibre in place of 50 m | The loss rises by 0.8 dB to 14.7 dB and the total to 3.00 pJ/bit from 2.97. |
| Ring loss from its measured levels, 9.2 dB in place of 2 dB | Each laser must give 19.6 mW in place of 3.8. The total rises to 3.67 pJ/bit. |
| Mach-Zehnder modulator | 3.64 pJ/bit. The driver takes 0.78 pJ/bit and no heater is needed. |
| 10 K of warming with the heater off | The dip moves 0.59 nm, 1.7 times its width. The gap between levels falls from 0.15 of the laser to 0.02. |

**Not modelled.** The receiver's −8.2 dBm is a modulation amplitude and the default budget compares it with unmodulated laser power, so the laser is under-priced by about 5 times for the measured ring. The option accuracy.optics: modulation_amplitude corrects it: an optical link of the rack goes from 5.70 to 6.30 pJ/bit and a token on 576 chips costs 0.3% more. Reading the ring paper's operating point the other way gives 8.0 dB in place of 9.2. Clock recovery, serialisers, control and power conversion are missing, which is why the parts explain 20 to 28% of three published links. The heater figure assumes half a free spectral range of tuning on average.

## Many chips

### Chips and collectives

**Limit.** For small arrays, hop latency: a 64 KiB all-reduce over a ring of 8 chips spends 2.88 of its 3.13 µs on 14 hops. For large arrays, the busiest link. The two are equal at 722 KiB on this ring.

```text
t = hops × a + bytes on the busiest link / B
all-reduce sends 2 S (n − 1) / n per chip
k-axis torus, all axes at once: bytes / (2 k B)
```

**Consequence.** Decoding exchanges tens of KiB per layer, so it needs few hops: a switch that adds takes 0.90 µs where the ring takes 1.77 µs both ways round. Training exchanges GB, and there a ring or torus with the same port bandwidth comes within 1.8 times of it without switch silicon.

| Change | Result |
|---|---|
| Array 64 KiB to 64 MiB, 8 chips | Switch that adds 75.4 µs, ring and tori 131 to 132 µs, 2D mesh 263 µs |
| 64 chips, 3D torus, all-to-all, 1 MiB | Switch 1.56 µs, 3D torus 4.73 µs, ring 25.2 µs |
| 64 chips, 3D torus, all-reduce, 1 MiB | Switch that adds 1.99 µs, 3D torus 4.76 µs, ring 15.4 µs |

**Not modelled.** Every wiring gets the same port bandwidth, 900 GB/s each way. These are hardware times: NCCL measured 11.0 µs for a small all-reduce on 4 GB200 GPUs, and 2.37 µs with its fastest algorithm. The space-time chart draws one torus axis at a time; the table uses all axes.

### Splitting a model

**Limit.** Latency of the all-reduce limits a tensor split, not its bytes. Each of the 72 exchanges in a step moves 64 KiB in 0.12 µs and waits 13.7 µs, so the network costs 1.00 ms however many chips there are. The work does not fall as 1/N either: past 8 chips each chip still loads a whole key-value head, and attention stays at 3.7 ms.

```text
T(N) = C / N + 2 L (a₀ + a₁ + S / (η B))
N* = C / (2 L (a₀ + a₁))
pipeline: T = C + N t_send, tokens × N
```

**Consequence.** Tensor parallel buys latency and pipeline or data parallel buys throughput: on 8 chips a token takes 10.5 ms or 61 ms, at 1,526 or 2,104 tok/s, with each chip's share simulated. A tensor split of this model should stop at 8 chips: twice as many give 14% more speed.

| Change | Result |
|---|---|
| 32 chips, tensor | 7.3 ms a token and 2,202 tok/s, 26% of 32 times one chip. An even split would give 2.90 ms and 5,524 tok/s. |
| 32 chips, tensor, ring in place of the switch | The ring's latency grows with N and takes 15.6 ms in place of 1.0: 21.9 ms a token and 731 tok/s with each chip's share simulated. |
| 8 chips with the latency published for GB200 | The 72 exchanges take 0.21 ms in place of 1.00 ms: 9.7 ms a token and 1,649 tok/s with each chip's share simulated. |
| 8 chips, pipeline | 2,100 tok/s and 61.0 ms a token. 32 KiB cross the network for each token against 2.25 MiB. |

**Not modelled.** The equations and the table's plain rows split the work evenly. The rows marked simulated, and the points, are one chip's own share run through the engine on this chip at 16 sequences and 4,096 tokens; for other workloads only the even split is shown. The latency was fitted on 2 to 4 A100s and is extrapolated to more.

### Rack

**Limit.** Installed network power sets the energy, not traffic. At 32 chips split by tensor, the switches and copper lanes draw 7.06 kW against 1.75 kW for the chips, and each 900 GB/s port carries data for 0.2% of the step.

```text
t_step = t_chip / N + 2 L (a₀ + a₁ + S / (η B))
port busy = bytes sent / (B t_step)
E_token = P_rack t_step / tokens
I = P / 50 V
```

**Consequence.** The port is sized for the exchange, not for the edge of the die. 64 KiB takes 0.12 µs at 900 GB/s behind 13.7 µs of latency, so one eighth of the port costs 2.1% of the speed and cuts the energy of a token from 1,596 to 538 mJ. Lower latency is worth more than bandwidth.

| Change | Result |
|---|---|
| One eighth of the port, 113 GB/s | 5,410 tok/s against 5,524, and 538 mJ per token against 1,596. Switch chips fall from 18 to 3. |
| Latency published for GB200 | 6,809 tok/s and 1,308 mJ per token. The 72 exchanges take 0.45 ms against 1.00 ms. |
| Eight chips | 1,861 tok/s and 1,303 mJ per token. The exchanges are 12% of the step against 34%. |
| 18 switch chips a rack as published, and copper at the loss of 0.8 m of cable | 1,002 mJ per token against 1,596 at the same speed. 8 switch chips serve the 32 chips in place of 18, and the lanes go from 339 to 419 W at 200 Gb/s. |
| Half the assumed switch power | 987 mJ per token at the same 5,524 tok/s. The network draws 3.70 kW. |

**Not modelled.** Switch power is assumed, 374 W a chip by lane count from a 747 W InfiniBand switch, and moves the result most. The published switch chips draw 420 W on the same rule although their lanes run twice as fast; at twice that power they save nothing. Without the options the network is built from 3.2 TB/s switch chips and 100 Gb/s pairs, and copper is priced at an assumed 15 dB. Latency beyond 4 chips is extrapolated. The work is split evenly here; with each chip's own share simulated, 32 chips give 2,202 tok/s (see Splitting a model). Host processors, pumps and power conversion are left out.

## Whole step

### Model on the chip

**Limit.** SRAM at the arrays sets the pace of attention, 688 µs of a layer's 1,630 µs. Each score moves about 103 bytes through its port: the score itself, its exponential, its probability, and the running maximum and sum. The arrays need 481 µs for the same scores.

```text
tiles = copies × ⌈K / 64⌉ × ⌈N / 32⌉ × 2
t = tiles / arrays × max(M, 64 / load rate) / f
the same for the query projection
FLOP per byte = Σ FLOP / Σ HBM bytes
```

**Consequence.** A faster loader now helps little. At 16 rows a cycle a key tile loads in 4 cycles, as long as its 4 query rows take, but attention falls only from 688 to 637 µs a layer, because the SRAM port still has every score to move. Products with weights see 16 rows a tile and gain nothing.

| Change | Result |
|---|---|
| One HBM stack and a 16-row loader | Attention 22.9 ms a step against 24.8. 271.8 tok/s. |
| Four arrays in place of eight | Attention rises from 24.8 to 33.3 ms, and the arrays set its pace in place of the SRAM. 194.7 tok/s. |
| Training step in place of decoding | One sequence of 1,024 tokens: 3.90 s forward and 6.20 s backward, with 5.32 GB of activations kept between them. The backward pass does twice the FLOP at 94% of the bf16 peak and the forward pass runs at 74%. |

**Not modelled.** The hand count for keys and values is 65,536 array cycles a layer. The engine's plan takes 79,872, because it drains the array 64 times between blocks of keys. These runs assume that a partial sum can be read back at once. It cannot: a BF16 sum needs 194 clocks on 64 rows. With one sum for each output block the step gives 193 tok/s in place of 263 (accuracy.sum_readback), and with as many copies as it needs, 261.

### One token

**Limit.** SRAM at the arrays limits the step: its port is busy for 44.3 ms of 60.8 ms. Attention takes 24.8 ms of it at 1.6 TFLOP/s, 29% of the arrays' 5.4 TFLOP/s in its number format, because each score moves about 103 bytes through that port.

```text
t_step = Σ_op ( max_b t(op, b) + rest )
t_roofline = max_b Σ_op t(op, b)
E_token = (E_moved + P_standing t_step) / tokens
MFU = Σ_op FLOP / peak / t_step
```

**Consequence.** Standing power is 70% of the energy of a token, so area and stacks that do not shorten the step raise it. For Qwen3-8B, removing one HBM stack leaves the speed unchanged and saves 50 mJ per token, and the controller area it frees fits a 16-row weight loader: together 272 tok/s at 173 mJ. Qwen4-35B-A3B needs both stacks to hold its 41 GB lookup table.

| Change | Result |
|---|---|
| One HBM stack in place of two | 263.0 tok/s, unchanged. 182 mJ per token against 232. HBM time doubles to 12.4 ms and still hides behind the SRAM. |
| One HBM stack and a 16-row weight loader | 271.8 tok/s and 173 mJ. Attention falls from 24.8 to 22.9 ms. With two stacks the same loader is refused: it needs 847.6 mm² on an 840 mm² die. |
| Four arrays in place of eight | 194.7 tok/s and 269 mJ. Attention rises to 33.3 ms, and the arrays set the pace again. |
| One vector bank per array in place of eight | 194.8 tok/s and 310 mJ, although the vector units do 0.02% of the arithmetic. The exponentials of softmax then hold attention at 40.7 ms. |

**Not modelled.** Some costs are not in this run. Timed in one library at its slow corner, with a deeper pipeline, an SRAM cell that can be read and an interface that serializes the HBM lanes, the chip gives 308 tok/s and 199 mJ per token on Qwen4-35B-A3B at 16 users, in place of 313.5 and 180 (docs/results/one_corner.md). The engine is 2 to 8% faster than our own register-level model of one array on products with weights, mostly because it does not wait for HBM refresh (docs/results/array_rtl.md). HBM4 currents are scaled from HBM3 and no silicon of this chip exists.
