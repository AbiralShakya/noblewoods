# Interconnect circuits in depth: from one wire to an interposer line

> Every number, table and figure on this page is produced by `python -m vlsr.derivations.interconnect all` (studies, ngspice checks, figures, this file) from the repository's 45 nm technology (FreePDK45 VTL devices, NanGate45 metal, 1.1 V; `silicon/presets/45nm_freepdk45_vtl.yaml`). Data: `data/derivations/interconnect.json`, `data/derivations/interconnect_spice.json`. Code: `silicon/links.py` (every link), `vlsr/derivations/interconnect*.py` (study, benches, figures, text).

## The short version

- **Moving a bit costs charge, and charge is capacitance times voltage.** A repeated on-die M6 wire at 1.8 GHz costs about 0.0767 pJ/bit per mm with random data; a 4 µm hybrid bond costs 0.00283 pJ/bit; a 45 µm microbump 0.00528 pJ/bit; a 4 mm interposer line 0.207 pJ/bit.
- **Low swing beats repeaters past a break-even length** that a two-line hand derivation brackets at 0.62–1.4 mm; the sized model crosses at 1.0 mm.
- **Vertical links are pad-limited, not wire-limited.** Bandwidth density scales as $1/p^2$ until the I/O cell no longer fits under the pad: with CDM ESD the cell needs 2.10 µm², so below $p^* = 1.4$ µm a finer bond pitch buys no more lanes.
- **Links with a serializer are not derived here.** Their energies are published measurements ([sourced_links.json](../data/serdes/sourced_links.json); section 6).
- **Checked in ngspice at held-out points:** delay within 9.8 % and switching energy within 8.7 % for every link type.

## 1. One bit, one wire: the only equation you need

Every link here is a driver charging a capacitance through a resistance, and a receiver deciding what it saw. Charging a capacitance $C$ from 0 to $V$ draws $CV$ of charge from the supply, i.e. energy $CV^2$, half of which is stored and half burnt in the driver; discharging burns the stored half. So each **transition** costs $\tfrac12 C V^2$, and a lane whose bits toggle with probability $a$ per beat pays
$$E_\text{bit} = \underbrace{E_\text{fixed}}_{\text{clocks, every bit}} + a \cdot \underbrace{\tfrac12 C_\text{switched} V^2}_{E_\text{toggle}},$$
which is exactly the contract every link model in this repository returns (`fixed_pj_per_bit + activity × switching_pj_per_toggle`; leakage is charged per lane over time, separately). Random data has $a = 1/2$; real data does not (section 7).

How fast the lane runs is the other half. A driver of resistance $R$ into a lumped $C$ crosses $V/2$ after $\ln 2 \cdot RC$; for a distributed line the Elmore delay $\tau = \sum_i R_i C_{\text{down},i}$ plays the same role. Every number below comes from these two ideas, with the devices' $R$ and $C$ measured on the tech's own card (`silicon/presets/45nm_freepdk45_vtl.calibration.yaml`) and the wire, bond and bump $C$ from field solutions (`vlsr.backends.fastercap`).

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

**Where it breaks.** As a parallel synchronous lane the interposer is clock-limited at the core clock; the only way to more bandwidth per mm of edge is more bits per wire per cycle, which needs a serializer (section 6).

## 6. Links with a serializer: published measurements

Sending several bits per clock cycle on one wire needs a serializer, a clock at the bit rate and, on a lossy channel, equalization. VLSR has no circuit model of these. It takes the energy of such links from published chips, each with its paper and the sentence the number comes from ([sourced_links.json](../data/serdes/sourced_links.json)):

- **Between boards and racks:** a line through published transceivers, energy against channel loss in dB (`vlsr/serdes_links.py`, [loss_energy_fit.json](../data/serdes/loss_energy_fit.json)).
- **Inside a package:** the attachment `package_serdes` (`vlsr/presets/fabric/catalog.yaml`) uses 0.290 pJ/bit and 3.50 ns, measured on a UCIe advanced-package link over an interposer at 16.0 Gb/s per pin in 3nm FinFET ([10.1109/JSSC.2026.3651425](https://doi.org/10.1109/JSSC.2026.3651425)). It is the only published link in the set measured on an interposer inside a package, and the closest in rate per wire to the attachment's 8.00 Gb/s. The paper gives no figure at that lower rate or for a 45 nm process, so a design's sensitivity report evaluates half and twice each value. It gives no idle power either: an idle lane is taken to draw 0.15 of its full power, the share used for UCIe in [arXiv:2510.06513](https://arxiv.org/abs/2510.06513). TSMC LIPINCON (7 nm, CoWoS, 0.5 mm), listed in section 8, is closer in rate and length at 8.00 Gb/s, but it is not in that set and no latency is quoted for it; its 0.560 pJ/bit is inside the range.
- **Your own link:** state its energy, rate and latency with a source (`kind: serdes` in a hardware file).

## 7. Real data: activity of parallel lanes

The energy contract charges $a\cdot E_\text{toggle}$, so the data's toggle probability matters as much as the circuit. On parallel lanes $a$ is the probability a lane changes between consecutive beats.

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
| UCIe-A analogue: 45 um microbump, 2 mm interposer, parallel at 1.8 GHz | 0.112 | 1.80 | 112 | 111 |

The 3D analogues include a launch and a capture flop and CDM 3 V ESD (UCIe 2.0's 3D level); the UCIe-A analogue is a parallel interposer line with CDM 5 V ESD at the core clock. UCIe-S (organic substrate, up to 25 mm) is outside the channels modelled here.

| published link (measured) | pJ/bit | Gb/s per lane | source |
|---|---|---|---|
| TSMC LIPINCON (7 nm, CoWoS, 0.5 mm) | 0.560 | 8.00 | Lin et al., IEEE JSSC 55(4):956-966, 2020 (abstract) |
| TSMC 3D die-to-die (5/6 nm, 9 um bond) | 0.296 | 16.0 | Lin et al., VLSI Symp. 2024 (title and abstract) |
| Intel 47x10 Gb/s parallel I/O (45 nm) | 1.40 | 10.0 | O'Mahony et al., IEEE JSSC 45(12):2828-2837, 2010 (abstract: 1.4 mW/Gb/s) |
| IBM 16 Gb/s backplane SerDes (45 nm SOI, 32 dB) | 27.5 | 14.0 | Gangasani et al., IEEE JSSC 47(8):1828-1841, 2012 |
| TI 16 Gb/s SerDes (40 nm, 34 dB) | 14.7 | 16.0 | Joy et al., ISSCC 2011, pp. 350-351 (235 mW per lane at 16 Gb/s) |
| Broadcom 4x28 Gb/s (40 nm, 20 dB) | 6.96 | 28.0 | Singh et al., IEEE JSSC 49(12):3116-3129, 2014 (780 mW for 4 x 28 Gb/s) |

![Energy vs density map](figures/interconnect/energy_vs_density_map.png)

*Takeaway: the 45 nm hybrid bond at UCIe-3D's operating point costs 0.0278 pJ/bit (flops and ESD included) against the standard's < 0.0500 ceiling, at 6,173 GB/s/mm². The 45 nm parallel interposer line costs 0.112 pJ/bit against UCIe-A's 0.250 target, but at one bit per clock cycle it carries 111 GB/s/mm², below UCIe-A's 188–1,350. The long-reach SerDes papers sit one to two orders of magnitude above every die-to-die link, for the reason the next paragraph derives.*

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

## 10. Using it

```yaml
# hardware YAML: a 2 mm interposer line at the core clock, sized with ESD, and a serial link with stated numbers
links:
  d2d: {derive: {kind: interposer_25d, length_mm: 2.0, bump_pitch_um: 45, esd: {model: cdm, target_v: 5}}}
  serial: {kind: serdes, energy_pj_per_bit: 0.29, activity: 0.5, lanes: 64, lane_rate_gbps: 16, latency_ns: 3.5,
           source: "the paper or datasheet the numbers come from"}
```

## References

1. D. Das Sharma, *Universal Chiplet Interconnect Express (UCIe): Building an open chiplet ecosystem*, UCIe Consortium white paper, 2022, Table 1 (p. 6) and module description (p. 5).
2. D. Das Sharma, *UCIe 2.0 Specification: Continuing Innovation to Drive an Open Chiplet Ecosystem*, UCIe Consortium white paper, 2024, Table 1 (p. 5).
3. D. Das Sharma et al., High-performance, power-efficient three-dimensional system-in-package designs with UCIe, *Nature Electronics* 7(3):244–254, 2024, doi:10.1038/s41928-024-01126-y.
4. PCI-SIG, *Ensuring PCI Express Signal Integrity for AI/ML Architectures*, educational webinar, Dec. 2024, slide 6 (loss targets).
5. D. Das Sharma, PCI Express 6.0 at 64.0 GT/s with PAM-4 signaling, IEEE HOTI 2020, doi:10.1109/HOTI51249.2020.00016 (PCI-SIG-hosted deck, slides 7–13).
6. H. B. Bakoglu, *Circuits, Interconnections, and Packaging for VLSI*, Addison-Wesley, 1990 (repeater optimum).
7. TSMC LIPINCON (7 nm, CoWoS, 0.5 mm): Lin et al., IEEE JSSC 55(4):956-966, 2020 (abstract).
8. TSMC 3D die-to-die (5/6 nm, 9 um bond): Lin et al., VLSI Symp. 2024 (title and abstract).
9. Intel 47x10 Gb/s parallel I/O (45 nm): O'Mahony et al., IEEE JSSC 45(12):2828-2837, 2010 (abstract: 1.4 mW/Gb/s).
10. IBM 16 Gb/s backplane SerDes (45 nm SOI, 32 dB): Gangasani et al., IEEE JSSC 47(8):1828-1841, 2012.
11. TI 16 Gb/s SerDes (40 nm, 34 dB): Joy et al., ISSCC 2011, pp. 350-351 (235 mW per lane at 16 Gb/s).
12. Broadcom 4x28 Gb/s (40 nm, 20 dB): Singh et al., IEEE JSSC 49(12):3116-3129, 2014 (780 mW for 4 x 28 Gb/s).
