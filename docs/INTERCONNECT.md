# Interconnect circuits in depth: from one wire to a SerDes

> Every number, table and figure on this page is produced by `python -m noblewoods.derivations.interconnect all` (studies, ngspice checks, figures, this file) from the repository's 45 nm technology (FreePDK45 VTL devices, NanGate45 metal, 1.1 V; `silicon/presets/45nm_freepdk45_vtl.yaml`). Data: `data/derivations/interconnect.json`, `data/derivations/interconnect_spice.json`. Code: `silicon/links.py` (every link), `silicon/serdes.py` (the SerDes transceiver), `noblewoods/derivations/interconnect*.py` (study, benches, figures, text).

## The short version

- **Moving a bit costs charge, and charge is capacitance times voltage.** A repeated on-die M6 wire at 1.8 GHz costs about 0.0767 pJ/bit per mm with random data; a 4 µm hybrid bond costs 0.00283 pJ/bit; a 45 µm microbump 0.00528 pJ/bit; a 4 mm interposer line 0.207 pJ/bit.
- **Low swing beats repeaters past a break-even length** that a two-line hand derivation brackets at 0.62–1.4 mm; the sized model crosses at 1.0 mm.
- **Vertical links are pad-limited, not wire-limited.** Bandwidth density scales as $1/p^2$ until the I/O cell no longer fits under the pad: with CDM ESD the cell needs 2.10 µm², so below $p^* = 1.4$ µm a finer bond pitch buys no more lanes.
- **A SerDes trades wires for clocks.** Over a 4 mm interposer at 14.4 Gb/s it costs 0.493 pJ/bit with a forwarded clock and 0.579 pJ/bit with a CDR; 42 % of the first is the shift-register serializer and deserializer, not the channel. At 45 nm the serializer's flops, not the channel, cap the full-rate lane at 22.0 Gb/s.
- **Serialization changes the data's activity, and real weights are not random.** Qwen3-0.6B bf16 weights toggle 0.358 per beat on parallel lanes but 0.470 per UI after an 8:1 serializer; int8 goes the other way (0.500 → 0.411); the random-bit control is 0.500 / 0.500 in both cases.
- **Checked in ngspice at held-out points:** delay within 9.8 % and switching energy within 8.7 % for every parallel link type; the SerDes eye model brackets the simulated eye, and its rate limit is conservative by 8.0–23 %.

## 1. One bit, one wire: the only equation you need

Every link here is a driver charging a capacitance through a resistance, and a receiver deciding what it saw. Charging a capacitance $C$ from 0 to $V$ draws $CV$ of charge from the supply, i.e. energy $CV^2$, half of which is stored and half burnt in the driver; discharging burns the stored half. So each **transition** costs $\tfrac12 C V^2$, and a lane whose bits toggle with probability $a$ per beat pays
$$E_\text{bit} = \underbrace{E_\text{fixed}}_{\text{clocks, every bit}} + a \cdot \underbrace{\tfrac12 C_\text{switched} V^2}_{E_\text{toggle}},$$
which is exactly the contract every link model in this repository returns (`fixed_pj_per_bit + activity × switching_pj_per_toggle`; leakage is charged per lane over time, separately). Random data has $a = 1/2$; real data does not (section 7).

How fast the lane runs is the other half. A driver of resistance $R$ into a lumped $C$ crosses $V/2$ after $\ln 2 \cdot RC$; for a distributed line the Elmore delay $\tau = \sum_i R_i C_{\text{down},i}$ plays the same role. Every number below comes from these two ideas, with the devices' $R$ and $C$ measured on the tech's own card (`silicon/presets/45nm_freepdk45_vtl.calibration.yaml`) and the wire, bond and bump $C$ from field solutions (`noblewoods.backends.fastercap`).

**One sizing objective for every option.** Each design below is the *minimum-energy* design that still closes timing at its clock (`sizing: meet_clock`; 1.8 GHz unless stated). Comparing a delay-optimal 2D repeater chain against an energy-optimal 3D link would inflate the 2D energy; the same objective everywhere avoids that.

## 2. On-die repeated wire

**Circuit.** A 1× source, a taper of inverters at the logical-effort optimum stage effort, $n$ repeaters of size $k$ each driving $L/n$ of wire, and a unit inverter into the capture flop's D pin. Wire $r$ and $c$ are per µm (coupling to both neighbours at Miller factor 1, i.e. quiet or uncorrelated neighbours).

```text
 1x ──▷──▷──▷ (taper, effort ρ) ──▷k──[ r·ℓ, c·ℓ ]──▷k──[ r·ℓ, c·ℓ ]── … ──▷1──▷ D(flop)
                                     └──────── n segments of ℓ = L/n ────────┘
```

**Hand derivation (Bakoglu).** One segment of length $\ell$ driven by a size-$k$ repeater (output resistance $R/k$, input capacitance $kC_\text{in}$, diffusion $\gamma k C_\text{in}$):
$$t_\text{seg} = \ln 2\left[\frac{R}{k}\big((1+\gamma)kC_\text{in} + c\ell\big) + r\ell\left(\tfrac12 c\ell + kC_\text{in}\right)\right].$$
Minimizing $t_\text{seg} / \ell$ over $\ell$ and $k$:
$$\ell_\text{opt} = \sqrt{\frac{2 R C_\text{in}(1+\gamma)}{rc}}, \qquad k_\text{opt} = \sqrt{\frac{R c}{r C_\text{in}}}, \qquad \frac{t}{L}\Big|_\text{opt} = 2\ln 2\sqrt{R C_\text{in} r c}\left(1 + \sqrt{\tfrac{1+\gamma}{2}}\right).$$
The searched delay-optimal design (`sizing: delay_optimal`, 8 mm) lands on the hand optimum:

| layer | r (Ω/µm) | c (fF/µm) | ℓ_opt hand (µm) | searched segment (µm) | k_opt hand | searched k | t/L hand (ps/mm) | searched (ps/mm) |
|---|---|---|---|---|---|---|---|---|
| M6 | 1.50 | 0.157 | 221 | 222 | 10.1 | 10.0 | 73.1 | 74.9 |
| M8 | 0.188 | 0.157 | 623 | 667 | 28.7 | 28.8 | 25.9 | 28.6 |

At the delay optimum the repeaters' own capacitance is $o^* = k_\text{opt}(1+\gamma)C_\text{in} / (\ell_\text{opt} c) = 0.97$ of the wire's: delay-optimal repeaters nearly double the energy. That is why the comparison uses meet-clock sizing, which at 1.8 GHz uses 13 repeaters of size 3.2 on 4 mm of M6 instead of 18 of size 10.

![On-die wire energy vs length](figures/interconnect/wire_energy_vs_length.png)

*Takeaway: energy is linear in length, about 0.0767 pJ/bit/mm on M6 with random data; a faster clock costs more only where it forces bigger repeaters.*

![On-die wire rate vs length](figures/interconnect/wire_rate_vs_length.png)

*Takeaway: a synchronous lane holds one bit in flight, so its rate is the clock until the wire's delay exceeds a cycle: M6 leaves 1.8 GHz at 8.00 mm and 3 GHz at 4.00 mm; the fatter M8 holds 3 GHz to 12.0 mm.*

![Parallel links: energy vs rate](figures/interconnect/parallel_energy_vs_rate.png)

*Takeaway: a parallel lane's rate is its clock; the 2 mm M6 wire pays +43 % from 1.00 to 4.00 GHz for bigger repeaters, while bonds and bumps close 4 GHz with minimum-size drivers and the 2 mm interposer line with the driver its slew rule already requires, so their energy per bit does not move.*

**Bandwidth per mm of edge.** A wire track is one lane, so a routing layer carries $f / \text{pitch}$: M6 at 0.280 µm pitch gives 6.43 Tb/s per mm of edge per layer at 1.8 GHz, M8 at 0.800 µm gives 2.25 Tb/s/mm. Area per lane is its track (pitch × length) plus the repeaters (14.4 µm² of repeater cells on 4 mm of M6).

**Where the simplification breaks.** The analytical delay is Elmore with a fitted alpha-power device; the tech's validated guard band (`timing.delay_guard`) covers its error at closure. Short-circuit current of slow edges is modelled per stage; designs whose edges break the cell library's max-transition rule are excluded. Beyond ~8 mm the wire cannot close the clock at any size and the lane rate is set by the delay instead (the minimum energy-delay design is taken).

## 3. Low-swing wire with a StrongARM receiver

**Circuit.** An NMOS push-pull driver swings the line between 0 and $V_\text{sw} = 0.275$ V (an LDO'd rail paid at $V_{DD}$), and a clocked StrongARM latch resolves it against a mid-swing reference. No repeaters.

```text
       V_sw rail (LDO from VDD)
 D ─▷─┤NMOS pull-up/pull-down├───[ r·L, c·L ]───┬──▶ StrongARM ──▶ flop
                                                 V_ref = V_sw/2 + offset ─┘   (strobed every bit)
```

**Hand derivation of the break-even length.** Full swing pays $\tfrac a2 cLV^2(1+o)$, with $o$ the repeaters' share of the switched capacitance. Low swing pays $\tfrac a2 cLVV_\text{sw}$ plus the latch's strobe $E_\text{clk}$ every bit:
$$L^* = \frac{E_\text{clk}}{\tfrac a2 c V\big(V(1+o) - V_\text{sw}\big)}.$$
With the StrongARM strobe measured on the card ($E_\text{clk} = 0.0504$ pJ), $c = 157$ fF/mm and $a = 0.5$, $o$ between 0 (no repeaters) and the delay optimum $o^* = 0.97$ brackets $L^*$ at **0.62–1.4 mm**. The sized models cross at **1.0 mm**.

| length (mm) | full swing (pJ/bit) | low swing (pJ/bit) | full-swing rate (Gb/s) | low-swing rate (Gb/s) |
|---|---|---|---|---|
| 0.250 | 0.0175 | 0.0551 | 1.80 | 1.80 |
| 0.500 | 0.0325 | 0.0580 | 1.80 | 1.80 |
| 1.00 | 0.0631 | 0.0640 | 1.80 | 1.80 |
| 2.00 | 0.123 | 0.0776 | 1.80 | 1.55 |
| 4.00 | 0.276 | 0.101 | 1.80 | 0.433 |
| 8.00 | 0.618 | 0.148 | 1.13 | 0.112 |
| 12.0 | 0.928 | 0.195 | 0.773 | 0.0503 |

**Where it breaks.** Low swing saves energy but not time: an unrepeated line's delay grows as $L^2$, so past a few mm its rate collapses (table, last column). The StrongARM's strobe energy and resolve time are calibrated on the 4 µm bond bench, so its energy agreement elsewhere checks that fit more than the model (`docs/01_SILICON_WIRES_BONDS_AND_TRANSCEIVERS.md`).

## 4. Vertical links: hybrid bonds and microbumps

**Circuit.** Driver (a short taper), the landing metal, the bond or bump, the far pad, one unit inverter and the capture flop. Capacitance of the bond includes its 4 axial and 4 diagonal neighbours (FasterCap field solutions; `silicon/presets/45nm_ptm.yaml` `vertical`). Optional ESD: a dual diode on each pad sized for the CDM target (`silicon/esd.py`, `docs/ESD.md`); here CDM 5 V, the die-to-die level of the UCIe 2.0 white paper (Table 1, p. 5).

```text
 die A:  D ─▷─▷k──┬── pad ══ bond/bump ══ pad ──┬──▷1──▷ D(flop)   :die B
                 ESD┴(dual diode)             ESD┴(dual diode)
          neighbours: 4 axial + 4 diagonal pads couple to the bond (Miller factor)
```

**Hand derivation.** A bond is a lumped capacitor: $E_\text{toggle} \approx \tfrac12(C_\text{bond} + C_\text{pads} + C_\text{ESD} + C_\text{driver} + C_\text{rx})V^2$, a few fF, so a few fJ. Density is one lane per pad site: $\text{BW}/\text{mm}^2 = f / \max(p^2, A_\text{cell})$ — once the I/O cell area $A_\text{cell}$ exceeds $p^2$ the pitch wall $p^* = \sqrt{A_\text{cell}}$ sets the density.

| link | pJ/bit | pJ/bit + ESD | C_ESD (fF/pad) | cell (µm²) | cell + ESD (µm²) | Tb/s/mm² | Tb/s/mm² + ESD |
|---|---|---|---|---|---|---|---|
| hybrid bond 1 µm | 0.00269 | 0.00593 | 4.15 | 0.532 | 2.10 | 1,800 | 859 |
| hybrid bond 2 µm | 0.00273 | 0.00598 | 4.15 | 0.532 | 2.10 | 450 | 450 |
| hybrid bond 4 µm | 0.00283 | 0.00611 | 4.15 | 0.532 | 2.11 | 113 | 113 |
| hybrid bond 10 µm | 0.00309 | 0.00645 | 4.15 | 0.532 | 2.11 | 18.0 | 18.0 |
| hybrid bond 20 µm | 0.00366 | 0.00700 | 4.15 | 0.532 | 2.13 | 4.50 | 4.50 |
| microbump 40 µm | 0.00511 | 0.00838 | 4.15 | 0.532 | 2.18 | 1.13 | 1.13 |
| microbump 45 µm | 0.00528 | 0.00853 | 4.15 | 0.532 | 2.18 | 0.889 | 0.889 |
| microbump 55 µm | 0.00560 | 0.00884 | 4.15 | 0.545 | 2.18 | 0.595 | 0.595 |

![Vertical density vs pitch](figures/interconnect/vertical_density_vs_pitch.png)

*Takeaway: density follows $1/p^2$ until the I/O cell fills the pad site: $p^* = 0.73$ µm for the bare driver and receiver, 1.4 µm once the ESD diodes are added; below that a finer pitch buys nothing.*

**Bandwidth per mm of edge** is not the right measure for a face-to-face area array (every pad is reachable); for a side-by-side 2.5D link it is (section 5).

**Where it breaks.** The bond capacitances above 1.44 µm keep the published stack's thicknesses and scale its layout with pitch (declared in the tech file); microbump capacitance has no pads or UBM, so it is a lower bound. The parallel bond is one bit in flight at the clock, which these short channels meet easily.

## 5. Interposer (2.5D) lines

**Circuit.** Driver, a microbump, a 2 µm / 2 µm RDL line (7.1 Ω/mm, 151 fF/mm by FasterCap), a microbump, receiver. Lanes leave the die through a bump field of depth $D$ (1.2 mm, a declared floorplan input), so one lane takes $\max(\text{trace pitch}/\text{layers},\ p_\text{bump}^2 / D)$ of die edge.

```text
 die A: ─▷k──┬─ μbump ─[ RDL: r·L, c·L (2 µm / 2 µm, SiO2) ]─ μbump ─┬──▷1──▷ flop :die B
            ESD┴                                                  ┴ESD
```

**Hand derivation.** The line is an RC ladder, $\tau \approx R_\text{drv}(C_\ell L + 2C_b) + r L(\tfrac12 c L + C_b)$, unrepeatable (no transistors on a passive interposer), so the driver grows with $L$ and energy is $\tfrac a2 (cL + 2C_b + C_\text{drv})V^2$.

| length (mm) | pJ/bit | pJ/bit + ESD | rate (Gb/s) | driver size k | Gb/s per mm edge | latency (ps) |
|---|---|---|---|---|---|---|
| 0.500 | 0.0352 | 0.0380 | 1.80 | 3.28 | 864 | 48.1 |
| 1.00 | 0.0603 | 0.0631 | 1.80 | 4.27 | 864 | 63.7 |
| 2.00 | 0.109 | 0.112 | 1.80 | 5.79 | 864 | 86.9 |
| 4.00 | 0.207 | 0.210 | 1.80 | 6.14 | 864 | 147 |
| 8.00 | 0.401 | 0.404 | 1.80 | 11.8 | 864 | 172 |

**Where it breaks.** As a parallel synchronous lane the interposer is clock-limited at the core clock; the only way to more bandwidth per mm of edge is more bits per wire per cycle — a SerDes.

## 6. SerDes: serializer, channel, equalization, clocking

A SerDes sends $M$ bits per core cycle on one wire at $M f_\text{clk}$. Four things change relative to the parallel lane — the serializer, the bits in flight, equalization and the clock — and each is a circuit with a cost.

```text
 TX die: M parallel bits ─▶ M:1 shift register ─▶ taper ─▷k (main 1−c │ post c, FIR) ─┐
         PLL (ring VCO) ─▶ clock spine ─▶ serializer clock ──┐  forwarded clock lane ─┼─▶
                                                                channel (bond / bump / interposer RDL)
 RX die: ─▶ StrongARM sampler(s) (+ edge sampler, CDR) ─▶ 1:M shift register ─▶ M bits
         clock: forwarded lane ─▶ spine   or   PLL ─▶ phase interpolator (CDR)
```

**Serializer and deserializer.** An $M{:}1$ shift register at the line rate on the transmitting die and its mirror on the receiving die: $2M$ flops clocked every UI plus the parallel registers. Its rate limit is a flop-to-flop path, $\text{UI} \ge t_{cq} + t_\text{setup}$ (both measured on the NanGate45 DFF_X1): **22.0 Gb/s** at 45 nm. The StrongARM sampler resolving into the first deserializer flop allows 52.6 Gb/s.

**Bits in flight, ISI and the eye.** A sampled receiver lets several bits be on the channel at once; the price is inter-symbol interference. The driver ($R/k$), the channel's RC network and the sampler's input capacitance form a linear RC network whose step response $s(t)$ is solved exactly (modal decomposition of $C\dot v = -Gv + g u$; `silicon.serdes.step_response`). One bit's pulse is $p(t) = s(t) - s(t-T)$ and its samples every UI around the main cursor are $h_k = p(t_m + kT)$. The worst-case vertical eye, by peak distortion analysis (Casper, Haycock and Mooney, VLSI Circuits 2002, pp. 54–57), is
$$\text{eye}(t_m) = h_0 - \sum_{k \ne 0} |h_k|,$$
taken at its minimum over $t_m \pm Q\sigma_t$ (random jitter $\sigma_t$ at the target BER, $Q = 7.03$ for $10^{-12}$). The sampler needs eye ≥ 40.0 mV (twice the StrongARM's worst-case offset in the tech file). The driver is the smallest whose eye opens.

**Equalization.** *TX FIR:* split the driver into a main $(1-c)$ and a post-cursor $c$ segment driven by the inverted previous bit; the pulse becomes $(1-c)p(t) - c\,p(t-T)$. When the two segments disagree (probability $1-a$) they short $V_{DD}$ to ground through $c(1-c)k/R$ for a UI:
$$E_\text{FIR} = (1-a)\,V^2\,\frac{c(1-c)k}{R}\,T,$$
linear in $a$, so it fits the fixed + toggle contract. *DFE:* one loop-unrolled tap (two samplers at $\pm h_1$, the previous decision picks one) cancels $h_1$ for one extra strobe per bit.

**Clocking.** *Forwarded clock* (UCIe's choice: "a differential forwarded clock per direction" per module of 16 or 64 lanes, UCIe 1.0 white paper p. 5): one clock lane per $N$ data lanes, toggling every UI, plus a clock spine across the $N$ lanes on each die. *CDR* (PCIe's choice): per lane a bang-bang phase detector (Alexander, Electronics Letters 11(22):541–542, 1975: an extra edge sampler and two XORs), a phase interpolator driving the samplers' clock buffers, a digital loop filter, and a PLL on the receiving die too.

**Clock generation: how much power does a clean clock need?** A ring-oscillator PLL. Its switching floor is the ring itself: $N$ stages, each node charged once per period, $P = N(1+\gamma)C_\text{in}V^2 f$ with the stage delay $t_d = \ln 2\,R C_\text{in}(1+\gamma)$ (the FO1 delay) and $f = 1/(2Nt_d)$. Its noise floor: a ring's phase noise is at best $\mathcal L(\Delta f) = 7.33\,\tfrac{kT}{P}\left(\tfrac{f_0}{\Delta f}\right)^2$ (Navid, Lee and Dutton, JSSC 40(3), 2005, eq. 25), a figure of merit $10\log_{10}(7.33kT/1\,\text{mW}) = -165.2$ dB at 300 K. Inside a loop of bandwidth $f_L$ the VCO noise is high-passed: $S_\phi(f) = 2A/(f^2 + f_L^2)$ with $\mathcal L = A/\Delta f^2$, so
$$\sigma_\phi^2 = \int_0^\infty \frac{2A}{f^2+f_L^2}\,df = \frac{\pi A}{f_L}, \qquad \sigma_t = \frac{\sigma_\phi}{2\pi f_0} \;\Rightarrow\; P_\text{min} = \frac{F \cdot 1\,\text{mW}}{4\pi f_L \sigma_t^2},$$
independent of $f_0$ ($F = 10^{\text{FOM}/10}$). For the 4 mm design ($\sigma_t$ = 1 % UI, $f_L = f_\text{ref}/10$, a design choice inside the narrow-band, continuous-time regime of Gardner's charge-pump analysis) the jitter bound needs 27.7 µW and the ring's switching needs 405 µW: at the thermal bound a 45 nm ring PLL is **switching-limited, not jitter-limited**. A real ring (measured FOM tens of dB worse) can flip that; the sensitivity table shows where.

![SerDes energy vs rate and reach](figures/interconnect/serdes_energy_vs_rate_reach.png)

*Takeaway: energy per bit rises with rate (bigger driver to open the eye, more flops per bit at higher $M$) and with reach (more channel $C$); the 45 nm full-rate serializer stops everything at 22.0 Gb/s.*

![SerDes energy breakdown](figures/interconnect/serdes_breakdown.png)

*Takeaway: the shift-register SER/DES and the channel's own $CV^2$ dominate; the PLL is 0.50 % and the forwarded clock lane and spines 5.6 %. A CDR costs 0.0864 pJ/bit more than a forwarded clock here.*

**When does equalization pay?** On these RC channels, rarely. At 8 mm and 14.4 Gb/s a TX FIR (c = 0.47) lets a size-3.2 driver replace a size-46 one and saves 4.7 % (0.748 → 0.712 pJ/bit), at the cost of latency (98.2 → 500 ps: the weak driver leaves several bits in flight). A DFE never pays here: its extra strobe costs more than the driver it saves. Equalization is a long-reach tool (section 8).

**Short-reach SerDes over a bond.** The plain shift-register SerDes (the model before this work; its clock generation was declared, not modelled) next to the same lane with the transceiver:

| medium | pitch (µm) | M | clocking | pJ/bit | Gb/s | Tb/s/mm² |
|---|---|---|---|---|---|---|
| hybrid_bond | 4.00 | 2:1 | forwarded clock + PLL + StrongARM | 0.133 | 3.60 | 156 |
| hybrid_bond | 4.00 | 2:1 | none | 0.0710 | 3.60 | 193 |
| hybrid_bond | 4.00 | 4:1 | forwarded clock + PLL + StrongARM | 0.174 | 7.20 | 175 |
| hybrid_bond | 4.00 | 4:1 | none | 0.117 | 7.20 | 196 |
| hybrid_bond | 4.00 | 8:1 | forwarded clock + PLL + StrongARM | 0.263 | 14.4 | 186 |
| hybrid_bond | 4.00 | 8:1 | none | 0.207 | 14.4 | 198 |
| hybrid_bond | 10.0 | 2:1 | forwarded clock + PLL + StrongARM | 0.135 | 3.60 | 36.0 |
| hybrid_bond | 10.0 | 2:1 | none | 0.0713 | 3.60 | 36.0 |
| hybrid_bond | 10.0 | 4:1 | forwarded clock + PLL + StrongARM | 0.177 | 7.20 | 72.0 |
| hybrid_bond | 10.0 | 4:1 | none | 0.117 | 7.20 | 72.0 |
| hybrid_bond | 10.0 | 8:1 | forwarded clock + PLL + StrongARM | 0.265 | 14.4 | 144 |
| hybrid_bond | 10.0 | 8:1 | none | 0.208 | 14.4 | 144 |
| microbump | 45.0 | 2:1 | forwarded clock + PLL + StrongARM | 0.150 | 3.60 | 1.78 |
| microbump | 45.0 | 2:1 | none | 0.0735 | 3.60 | 1.78 |
| microbump | 45.0 | 4:1 | forwarded clock + PLL + StrongARM | 0.192 | 7.20 | 3.56 |
| microbump | 45.0 | 4:1 | none | 0.119 | 7.20 | 3.56 |
| microbump | 45.0 | 8:1 | forwarded clock + PLL + StrongARM | 0.280 | 14.4 | 7.11 |
| microbump | 45.0 | 8:1 | none | 0.210 | 14.4 | 7.11 |

*At fine pitch a SerDes buys nothing: the pads are already denser than the I/O cells, and serializing multiplies the flop energy per bit. It pays where pads are scarce (microbumps, shoreline).*

**Sensitivity to every declared transceiver input** (4 mm interposer, 8:1):

| input | value | pJ/bit | Gb/s | PLL jitter-limited |
|---|---|---|---|---|
| lanes_per_clock | 4 | 0.580 | 14.4 | no |
| lanes_per_clock | 16 | 0.493 | 14.4 | no |
| lanes_per_clock | 64 | 0.471 | 14.4 | no |
| rj_rms_ui | 0.005 | 0.493 | 14.4 | no |
| rj_rms_ui | 0.01 | 0.493 | 14.4 | no |
| rj_rms_ui | 0.02 | 0.498 | 14.4 | no |
| pll_fom_db | -165.2 | 0.493 | 14.4 | no |
| pll_fom_db | -155 | 0.493 | 14.4 | no |
| pll_fom_db | -145 | 0.503 | 14.4 | yes |
| eye_min_mv | 20 | 0.493 | 14.4 | no |
| eye_min_mv | 40 | 0.493 | 14.4 | no |
| eye_min_mv | 80 | 0.498 | 14.4 | no |
| loop_bw_over_ref | 0.02 | 0.493 | 14.4 | no |
| loop_bw_over_ref | 0.05 | 0.493 | 14.4 | no |
| loop_bw_over_ref | 0.1 | 0.493 | 14.4 | no |
| pi_steps_per_ui | 16 | 0.584 | 14.4 | no |
| pi_steps_per_ui | 64 | 0.579 | 14.4 | no |
| pi_steps_per_ui | 128 | 0.579 | 14.4 | no |

**Per die (charge power to the die that dissipates it).** The line's $CV^2$ is drawn from the transmitter's supply and burnt in its driver and the channel; samplers, the deserializer and (with a CDR) the receive PLL and interpolator burn on the receiving die:

| design (8:1, 14.4 Gb/s) | total pJ/bit | TX die | RX die |
|---|---|---|---|
| 0.5 mm, forwarded clock | 0.294 | 0.141 | 0.153 |
| 4 mm, forwarded clock | 0.493 | 0.339 | 0.153 |
| 8 mm, forwarded clock | 0.748 | 0.594 | 0.153 |
| 8 mm, forwarded + TX FIR | 0.712 | 0.559 | 0.153 |
| 4 mm, CDR | 0.579 | 0.313 | 0.266 |

**Where it breaks.** (1) The linear driver: an inverter is not a resistor. Using $R_\text{eff}$ (the resistance that reproduces its 50 % delay) under-predicts the eye; using its triode resistance $R_\text{on}$ over-predicts it. The design uses $R_\text{eff}$ and is conservative (section 9). (2) $CV^2$ per toggle assumes the line settles; at high rate it does not, so the switching energy is an upper bound (section 9). (3) Not modelled: the PLL's loop filter, phase detector and charge pump, bias generation and the PLL's area; a half- or quarter-rate serializer (mux tree), which would lift the flop limit and cut the SER/DES energy.

## 7. Real data: what a serializer does to activity

The energy contract charges $a\cdot E_\text{toggle}$, so the data's toggle probability matters as much as the circuit. On parallel lanes $a$ is the probability a lane changes between consecutive beats; after an $M{:}1$ serializer it is the probability that *neighbouring bit positions of one word* differ, since those are now consecutive UIs on the wire. These are different statistics, and real weights make them differ. Measured on Qwen3-0.6B weights (28 tensors: layers 0, 9, 18, 27 × q, k, v, o, gate, up, down; the leading 262,144 elements of each, weight-stationary tile order, a 256-lane bus packed word-contiguously), against a random-bit control of the same size (i.i.d. uniform random words of the same count (numpy default_rng seed 20261212)):

| format | M | real, parallel | real, serialized | serialized range over tensors | random, parallel | random, serialized | serializing changes real a by |
|---|---|---|---|---|---|---|---|
| bf16 | 2:1 | 0.358 | 0.393 | 0.389–0.403 | 0.500 | 0.500 | +10 % |
| bf16 | 4:1 | 0.358 | 0.505 | 0.503–0.509 | 0.500 | 0.500 | +41 % |
| bf16 | 8:1 | 0.358 | 0.470 | 0.467–0.474 | 0.500 | 0.500 | +31 % |
| bf16 | 16:1 | 0.358 | 0.475 | 0.470–0.482 | 0.500 | 0.500 | +33 % |
| fp8_e4m3 | 2:1 | 0.420 | 0.527 | 0.517–0.541 | 0.500 | 0.500 | +25 % |
| fp8_e4m3 | 4:1 | 0.420 | 0.494 | 0.479–0.527 | 0.500 | 0.500 | +17 % |
| fp8_e4m3 | 8:1 | 0.420 | 0.507 | 0.497–0.526 | 0.500 | 0.500 | +21 % |
| fp8_e4m3 | 16:1 | 0.420 | 0.507 | 0.497–0.526 | 0.500 | 0.500 | +21 % |
| int8 | 2:1 | 0.500 | 0.439 | 0.418–0.447 | 0.500 | 0.500 | -12 % |
| int8 | 4:1 | 0.500 | 0.412 | 0.371–0.430 | 0.500 | 0.500 | -17 % |
| int8 | 8:1 | 0.500 | 0.411 | 0.368–0.430 | 0.500 | 0.500 | -18 % |
| int8 | 16:1 | 0.500 | 0.411 | 0.368–0.430 | 0.500 | 0.500 | -18 % |

![Serialized activity, real vs random](figures/interconnect/serdes_activity_real_vs_random.png)

*Takeaway: bf16's slowly varying exponent bits make parallel lanes quiet; serializing interleaves them with busy mantissa bits and gives most of that saving back. int8's sign-extended high bits do the opposite: neighbouring bits agree, so serializing lowers activity. Random data cannot show either effect.*

Energy at the measured parallel-lane activity of Qwen3-0.6B weights (`data/derivations/link_activity.json evaluator.by_class_fmt.weight.<fmt>.per_model['Qwen/Qwen3-0.6B']`) against the random control:

| design | random (a = 0.5) | bf16 (a = 0.358) | fp8_e4m3 (a = 0.419) | int8 (a = 0.499) |
|---|---|---|---|---|
| wire_2d M6 4 mm | 0.276 | 0.198 | 0.232 | 0.276 |
| hybrid_bond_3d 4 um | 0.00283 | 0.00203 | 0.00238 | 0.00283 |
| microbump_3d 45 um | 0.00528 | 0.00378 | 0.00443 | 0.00527 |
| interposer_25d 4 mm | 0.207 | 0.148 | 0.174 | 0.207 |

## 8. Against the standards and published links

Standards publish **targets**, papers publish **measurements**, and this model publishes **derivations** at 45 nm; they are different kinds of number and are labelled so.

| standard (target) | bump pitch (µm) | reach (mm) | GT/s | GB/s per mm edge | GB/s/mm² | pJ/bit | source |
|---|---|---|---|---|---|---|---|
| UCIe-3D (hybrid bond, 9 um) | 9.00 | vertical | 4.00 | – | 4,000 | < 0.0500 | UCIe 2.0 white paper, Table 1 (p. 5): 4000 GB/s/mm2 and < 0.05 pJ/b at 9 um, up to 4 GT/s |
| UCIe-A (advanced package) | 25.0–55.0 | 2.00 | 4.00–32.0 | 165–1,317 | 188–1,350 | 0.250 | UCIe 1.0 white paper, Table 1 (p. 6) |
| UCIe-S (standard package) | 100–130 | 25.0 | 4.00–32.0 | 28.0–224 | 22.0–125 | 0.500 | UCIe 1.0 white paper, Table 1 (p. 6) |

| our design (45 nm, derived) | pJ/bit | Gb/s per lane | GB/s per mm edge | GB/s/mm² |
|---|---|---|---|---|
| UCIe-3D analogue: 9 um hybrid bond at 4 GT/s | 0.0278 | 4.00 | – | 6,173 |
| UCIe-3D analogue: 3 um hybrid bond at 4 GT/s | 0.0274 | 4.00 | – | 55,556 |
| UCIe-A analogue: 45 um microbump, 2 mm interposer, 16.2 Gb/s SerDes | 0.408 | 16.2 | 1,012 | 1,000 |
| UCIe-A analogue: 45 um microbump, 2 mm interposer, parallel at 1.8 GHz | 0.112 | 1.80 | 112 | 111 |

The 3D analogues include a launch and a capture flop and CDM 3 V ESD (UCIe 2.0's 3D level); the UCIe-A analogue is this page's forwarded-clock SerDes with CDM 5 V ESD. UCIe-S (organic substrate, up to 25 mm) is outside the channels modelled here.

| published link (measured) | pJ/bit | Gb/s per lane | source |
|---|---|---|---|
| TSMC LIPINCON (7 nm, CoWoS, 0.5 mm) | 0.560 | 8.00 | Lin et al., IEEE JSSC 55(4):956-966, 2020 (abstract) |
| TSMC 3D die-to-die (5/6 nm, 9 um bond) | 0.296 | 16.0 | Lin et al., VLSI Symp. 2024 (title and abstract) |
| Intel 47x10 Gb/s parallel I/O (45 nm) | 1.40 | 10.0 | O'Mahony et al., IEEE JSSC 45(12):2828-2837, 2010 (abstract: 1.4 mW/Gb/s) |
| IBM 16 Gb/s backplane SerDes (45 nm SOI, 32 dB) | 27.5 | 14.0 | Gangasani et al., IEEE JSSC 47(8):1828-1841, 2012 |
| TI 16 Gb/s SerDes (40 nm, 34 dB) | 14.7 | 16.0 | Joy et al., ISSCC 2011, pp. 350-351 (235 mW per lane at 16 Gb/s) |
| Broadcom 4x28 Gb/s (40 nm, 20 dB) | 6.96 | 28.0 | Singh et al., IEEE JSSC 49(12):3116-3129, 2014 (780 mW for 4 x 28 Gb/s) |

![Energy vs density map](figures/interconnect/energy_vs_density_map.png)

*Takeaway: the 45 nm hybrid bond at UCIe-3D's operating point costs 0.0278 pJ/bit (flops and ESD included) against the standard's < 0.0500 ceiling, at 6,173 GB/s/mm². The 45 nm interposer SerDes reaches UCIe-A's density band (1,000 GB/s/mm², band 188–1,350) but at 0.408 pJ/bit misses its 0.250 pJ/bit target; its full-rate shift-register SER/DES alone is 0.227 pJ/bit. The long-reach SerDes papers sit one to two orders of magnitude above every die-to-die link, for the reason the next paragraph derives.*

**Why long-reach SerDes cost 10–30 pJ/bit.** PCIe channels lose 22, 28, 36 and 32 dB at Nyquist for generations 3.0, 4.0, 5.0 and 6.0 (PCI-SIG "Loss Target", PCI-SIG signal-integrity webinar, Dec. 2024, slide 6; 6.0 runs 64 GT/s PAM4 at the same 16 GHz Nyquist with a 10⁻⁶ first-BER target, PCI-SIG Hot Interconnects 2020 deck, slides 7–11). A lossy transmission line must be terminated, and a terminated driver burns DC power whatever the data: a differential source-series-terminated driver (50 Ω per leg into a 100 Ω termination) draws $V_{DD}/200\,\Omega$, so
$$E_\text{TX} \ge \frac{V_{DD}^2}{200\,\Omega \cdot \text{rate}}.$$
| PCIe | GT/s | Gbaud | TX termination floor (pJ/bit, 1.1 V) |
|---|---|---|---|
| 3.0 | 8.00 | 8.00 | 0.756 |
| 4.0 | 16.0 | 16.0 | 0.378 |
| 5.0 | 32.0 | 32.0 | 0.189 |
| 6.0 | 64.0 | 32.0 | 0.0945 |

That floor alone is comparable to an entire die-to-die link; on top come the CTLE, a multi-tap DFE and a CDR sized for 20–36 dB of loss. The die-to-die links here are unterminated capacitive channels, which is the whole reason they are 10–100× cheaper per bit.

## 9. Checks in ngspice

Simulator: ngspice-42, the same device cards. No model parameter is fitted to any of these points (the device units come from FO4, flop and leakage benches; the held-out points are outside `silicon.validation`'s sweep grid).

**Parallel links at held-out points** (the full-swing bench of `silicon.spice_gen`: data held for whole clock cycles chosen from the estimated delay, delay by threshold crossings, energy from the supply charge of one 0→1→0 cycle with leakage measured in quiet windows and removed):

| link | n × k | delay model / ngspice (ps) | error | energy per cycle model / ngspice (pJ) | error |
|---|---|---|---|---|---|
| wire_2d layer=M6, length_mm=3.0 | 8 × 2.0 | 421 / 461 | -9 % | 0.766 / 0.705 | +9 % |
| wire_2d layer=M8, length_mm=7.0 | 7 × 4.3 | 422 / 463 | -9 % | 1.70 / 1.58 | +8 % |
| hybrid_bond_3d pitch_um=3.0 | 1 × 1.0 | 12.9 / 13.7 | -6 % | 0.0112 / 0.0107 | +5 % |
| microbump_3d pitch_um=47.0 | 1 × 1.0 | 20.7 / 21.4 | -3 % | 0.0214 / 0.0198 | +8 % |
| interposer_25d length_mm=3.0 | 1 × 6.5 | 111 / 101 | +10 % | 0.632 / 0.616 | +3 % |

*Window and discretization:* the 3 mm M6 bench with its clock (hold time and every window) doubled, and with 8 instead of 4 π-sections per segment:

| bench clock (ps) | π-sections | delay (ps) | energy per cycle (pJ) |
|---|---|---|---|
| 556 | 4 | 461.29 | 0.70490 |
| 1,111 | 4 | 461.30 | 0.70490 |
| 556 | 8 | 460.77 | 0.70530 |

**SerDes eye.** Bench (`noblewoods/derivations/interconnect_spice.py`): stimulus PRBS7 (x⁷+x⁶+1) at the lane rate through the design's own source, taper and driver into the interposer ladder (8 π-sections per distributed element) and the StrongARM input capacitance; window: bits 30–157 (the first 30 let the pattern reach steady state); strobe: every UI at a phase swept over two UIs, eye = min(v | 1) − max(v | 0) at the best phase. Model: the linear network with the driver as $R_\text{eff}/k$ (design) or $R_\text{on}/k$ (bound); $R_\text{eff}$ = 1,726 Ω, $R_\text{on}$ = 570 Ω for the unit inverter (DC operating point, 10 mV across the device).

| interposer | Gb/s | k | eye, model R_eff (mV) | eye, ngspice (mV) | eye, model R_on (mV) | CV²/2 per toggle (pJ) | ngspice per toggle (pJ) |
|---|---|---|---|---|---|---|---|
| 1.00 mm | 14.4 | 3.8 | 158 | 360 | 927 | 0.111 | 0.0793 |
| 2.00 mm | 14.4 | 7.1 | 138 | 366 | 904 | 0.215 | 0.158 |
| 4.00 mm | 14.4 | 15 | 139 | 377 | 846 | 0.415 | 0.310 |
| 6.00 mm | 14.4 | 30 | 252 | 583 | 805 | 0.647 | 0.531 |
| 4.00 mm | 21.6 | 25 | 180 | 442 | 832 | 0.452 | 0.353 |

![Eye check](figures/interconnect/serdes_eye_check.png)

*Takeaway: the inverter drives like $R_\text{eff}$ through the transition and like $R_\text{on}$ near the rails, so the two linear models bracket the simulated eye; the design uses the pessimistic one. Energy per toggle is below $CV^2/2$ when the line does not settle within a UI.*

*Stimulus, window, strobe:* the 4 mm, 8:1 design with PRBS9 instead of PRBS7, the window starting at bit 60 instead of 30, and the strobe moved ±0.05 UI from the best phase:

| stimulus | window (bits) | eye (mV) | strobe −0.05 UI (mV) | strobe +0.05 UI (mV) | energy per toggle (pJ) |
|---|---|---|---|---|---|
| PRBS7 | 30–157 | 377.1 | 361.1 | 352.0 | 0.3099 |
| PRBS9 | 30–541 | 377.1 | 361.1 | 351.9 | 0.3099 |
| PRBS7 | 60–187 | 377.1 | 361.1 | 352.0 | 0.3099 |

**Highest rate with an open eye** (eye ≥ the sampler's 40 mV, fixed driver; bisection on the rate):

| interposer | k | model R_eff (Gb/s) | ngspice (Gb/s) | model R_on (Gb/s) |
|---|---|---|---|---|
| 2.00 mm | 10.0 | 22.6 | 24.6 | 60.0 |
| 4.00 mm | 20.0 | 21.3 | 23.2 | 51.6 |
| 8.00 mm | 40.0 | 15.8 | 20.5 | 27.5 |

**Ring oscillator (the PLL's VCO).** Stimulus: an initial condition on one node; window: rising edges 10–20 of node 0; frequency from the edge spacing and energy per period from the supply charge over exactly those periods. Hand: $f = 1/(2Nt_d)$, $E = N(1+\gamma)sC_\text{in}V^2$.

| stages | size | V | f hand / ngspice (GHz) | E per period hand / ngspice (fJ) |
|---|---|---|---|---|
| 3 | 1.00 | 1.10 | 42.0 / 43.6 | 12.0 / 10.3 |
| 5 | 1.00 | 1.10 | 25.2 / 25.1 | 20.1 / 18.2 |
| 7 | 2.00 | 1.10 | 18.0 / 17.9 | 56.2 / 51.3 |
| 5 | 1.00 | 0.650 | 15.5 / 14.8 | 7.01 / 5.88 |

| kick node | window (edges) | f (GHz) | E per period (fJ) |
|---|---|---|---|
| 0 | 10–20 | 25.096 | 18.249 |
| 1 | 10–20 | 25.096 | 18.249 |
| 0 | 20–40 | 25.096 | 18.261 |

*The hand ring energy counts the full $(1+\gamma)C_\text{in}$ per stage at $V^2$ and is 10–20 % above ngspice (the gate's charge is smaller over a ring's partial-overdrive swing); the PLL energy is therefore a mild upper bound.*

## 10. Using it

```yaml
# hardware YAML: a 16.2 Gb/s forwarded-clock SerDes over 2 mm of interposer (opt-in; without
# `transceiver` a SerDes link is exactly the shift-register lane it always was)
links:
  d2d: {derive: {kind: serdes, medium: interposer, pitch_um: 45, length_mm: 2.0, mux_ratio: 9,
                 transceiver: {clocking: forwarded, lanes_per_clock: 16}, esd: {model: cdm, target_v: 5}}}
```

Serving graphs can derive the same circuit for a named transfer link. Give
`lanes` and a `derive` mapping with `kind: serdes`, `medium: interposer`, and
the transceiver inputs. The two logic ports share a package, frame and layer.
Their projected pins set the trace length. Choose a word clock whose
clock × mux ratio fits both the characterized line rate and the serving
adapter handoff. The lane count must contain whole clock groups. See the
[full-stack reference](../examples/design/FULLSTACK_REFERENCE.md).

Transceiver inputs and defaults (each a declared design choice; sensitivity in section 6): `clocking` forwarded | cdr, `lanes_per_clock` 16, `ber` 1e-12, `rj_rms_ui` 0.01, `ffe_post` 0 | weight | auto, `dfe_taps` 0 | 1, `pll_fom_db` −165.2 (the ring bound), `loop_bw_over_ref` 0.1, `pi_steps_per_ui` 64, `eye_min_mv` 2 × the StrongARM offset.

Defaults are unchanged: `tests/test_serdes_transceiver.py` checks that every link without a transceiver returns the identical model it returned before this work (fixture written on the base tree).

## References

1. D. Das Sharma, *Universal Chiplet Interconnect Express (UCIe): Building an open chiplet ecosystem*, UCIe Consortium white paper, 2022, Table 1 (p. 6) and module description (p. 5).
2. D. Das Sharma, *UCIe 2.0 Specification: Continuing Innovation to Drive an Open Chiplet Ecosystem*, UCIe Consortium white paper, 2024, Table 1 (p. 5).
3. D. Das Sharma et al., High-performance, power-efficient three-dimensional system-in-package designs with UCIe, *Nature Electronics* 7(3):244–254, 2024, doi:10.1038/s41928-024-01126-y.
4. PCI-SIG, *Ensuring PCI Express Signal Integrity for AI/ML Architectures*, educational webinar, Dec. 2024, slide 6 (loss targets).
5. D. Das Sharma, PCI Express 6.0 at 64.0 GT/s with PAM-4 signaling, IEEE HOTI 2020, doi:10.1109/HOTI51249.2020.00016 (PCI-SIG-hosted deck, slides 7–13).
6. H. B. Bakoglu, *Circuits, Interconnections, and Packaging for VLSI*, Addison-Wesley, 1990 (repeater optimum).
7. B. K. Casper, M. Haycock, R. Mooney, An accurate and efficient analysis method for multi-Gb/s chip-to-chip signaling schemes, Symp. VLSI Circuits 2002, pp. 54–57, doi:10.1109/VLSIC.2002.1015043.
8. J. D. H. Alexander, Clock recovery from random binary signals, *Electronics Letters* 11(22):541–542, 1975, doi:10.1049/el:19750415.
9. R. Navid, T. H. Lee, R. W. Dutton, Minimum achievable phase noise of RC oscillators, *IEEE JSSC* 40(3):630–637, 2005, eq. (25), doi:10.1109/JSSC.2005.843591.
10. A. A. Abidi, Phase noise and jitter in CMOS ring oscillators, *IEEE JSSC* 41(8):1803–1816, 2006, doi:10.1109/JSSC.2006.876206.
11. F. M. Gardner, Charge-pump phase-lock loops, *IEEE Trans. Commun.* 28(11):1849–1858, 1980, doi:10.1109/TCOM.1980.1094619 (linearized, narrow-band continuous-time loop model).
12. TSMC LIPINCON (7 nm, CoWoS, 0.5 mm): Lin et al., IEEE JSSC 55(4):956-966, 2020 (abstract).
13. TSMC 3D die-to-die (5/6 nm, 9 um bond): Lin et al., VLSI Symp. 2024 (title and abstract).
14. Intel 47x10 Gb/s parallel I/O (45 nm): O'Mahony et al., IEEE JSSC 45(12):2828-2837, 2010 (abstract: 1.4 mW/Gb/s).
15. IBM 16 Gb/s backplane SerDes (45 nm SOI, 32 dB): Gangasani et al., IEEE JSSC 47(8):1828-1841, 2012.
16. TI 16 Gb/s SerDes (40 nm, 34 dB): Joy et al., ISSCC 2011, pp. 350-351 (235 mW per lane at 16 Gb/s).
17. Broadcom 4x28 Gb/s (40 nm, 20 dB): Singh et al., IEEE JSSC 49(12):3116-3129, 2014 (780 mW for 4 x 28 Gb/s).
