# Die-to-die interconnect: one link budget

A die-to-die lane is a driver, a channel and a receiver. In the fine-pitch hybrid-bond examples the channel is a
few femtofarads. The budget varies ESD cell loading and neighbour coupling at the same sizing objective. It then
reserves pad sites for power and ground to estimate data density. The SerDes rows exercise the boundary-only
configuration. The optional equalizer, receiver sampler and clock recovery have a separate model described in
[Interconnect circuits](../INTERCONNECT.md).

![Energy stack per link option](../figures/interconnect/energy_stack.svg)

On a hybrid bond the ESD cell, when the assembly flow needs one, outweighs everything else by several times; the
data's Miller factor is a percent-level term; on a millimetre-scale interposer line the wire's own capacitance
dominates and ESD becomes the small term.

This section folds three studies into one budget for a die-to-die lane: ESD protection ([ESD.md](../ESD.md)),
neighbour coupling on real data ([link_coupling.md](../derivations/link_coupling.md)) and power delivery
([POWER_DELIVERY.md](../POWER_DELIVERY.md)). Each step of the budget is re-derived by `silicon.links`. The tables
below are generated from `data/derivations/d2d_budget.json` by `noblewoods/derivations/d2d_budget.py`:

```
python -m noblewoods.derivations.d2d_budget --write-docs
```

The command rewrites the block between the `BEGIN GENERATED` and `END GENERATED` markers and the figure in
`docs/figures/interconnect/`, so the document, the figure and the JSON always agree.
`tests/test_derivations_d2d_budget.py` checks that they do. The JSON records SHA-256 hashes for the study
inputs and the circuit code it calls.

## 1. The link model

A derived link is a driver chain, a channel and a receiver
([01_SILICON_WIRES_BONDS_AND_TRANSCEIVERS.md](../01_SILICON_WIRES_BONDS_AND_TRANSCEIVERS.md), §1 to §3;
`silicon/links.py`). The model has four parts.

- **Device.** Each inverter of size $k$ has the alpha-power effective resistance $R_\text{eff}(V_{dd})/k$ from the
  technology's device fit.
- **Channel.** The channel is a ladder of lumped and distributed RC elements. Its capacitance is split into a
  ground part $C_g$ and a coupling part $C_c$, and $C_c$ is charged at a Miller factor $m$:

$$C_\text{ch}(m) = C_g + m\,C_c .$$

- **Delay.** The delay is the Elmore time constant of each stage, with the 50 % crossing at $\ln 2$ times it. The
  driver chain is tapered at the logical-effort stage effort $\rho$, the root of $\rho(\ln\rho - 1) = \gamma$.
- **Rate.** A synchronous lane with one bit in flight needs

$$T_\text{bit} \ge t_d\,(1 + g) + (t_{cq} + t_{su})\,\text{FO4}(V_{dd}) + t_m,$$

  where $g$ is the technology's validated delay guard band and $t_{cq}$, $t_{su}$ are the measured flop timing
  (`link_rate_gbps`).

**Sizing.** Every arm and every step below uses `meet_clock` sizing: the minimum-energy driver whose lane rate
still reaches the clock. The **max rate** column is a second sizing of the same channel, `delay_optimal`.

**Energy.** The contract of `noblewoods.spec.LinkModel` gives the energy per bit as

$$E_\text{bit} = E_\text{fixed} + \alpha\,E_\text{sw},\qquad
E_\text{sw} = \tfrac12\,C_\text{sw}\,V_{dd}^2\,(1+s) + E_\text{crowbar}.$$

- $E_\text{fixed}$ is clocked energy (receiver or serializer clock) paid every bit slot.
- $\alpha$ is the toggle probability.
- $C_\text{sw}$ is the channel at its Miller factor plus the device capacitance.
- $s$ is the short-circuit fraction measured on the card.
- $E_\text{crowbar}$ is the slow-edge crowbar term.
- Leakage is charged per lane by the evaluator and is not in $E_\text{bit}$.

**Operating point.** The technology, Vdd, clock and activity are those of the ESD study
(`noblewoods.derivations.esd_links.TECH` with the technology's defaults). The module reads them; they are printed
at the top of the generated block. The link options are the ESD study's: hybrid bonds at its pitches and at the
fabric catalog's bond attachment pitches that `pdn.json` derives (`hybrid_sram` at 9 µm, `hybrid_sedram` at
3 µm), a 50 µm microbump, a 4 mm interposer line and a 4:1 SerDes over a 4 µm bond.

## 2. The folded terms

### (b) ESD at the assembly-flow target

The study samples assembly scenarios using the industry roadmap in
[JEDEC JEP196 §4.3](https://store.accuristech.com/products/preview/2577219#page=9).
The modeled protection depends on the assumed assembly controls and target:

- **Wafer-on-wafer** assumes handling controls sufficient to omit the added diodes. Step (b) equals step (a).
- **Chip-on-wafer** compares 30 V and 5 V CDM at bond pitches up to 10 µm. This pitch is the study cutoff
  for showing the fine-pitch scenario.
- **Microbump (50 µm) and the interposer's die-side microbumps** use the 30 V scenario.

The chain from target to capacitance is the one in [ESD.md](../ESD.md) §1 to §3.

**Peak current.** The CDM peak current comes from Industry Council on ESD Target Levels White Paper 2 Part II, rev. 1.1,
§4.4, Table 1 (small die, 15.2 mA/V), also published in JEDEC JEP196 §7.4, Table 1. It sizes each
diode's anode perimeter:

$$P = \max\!\left(I_\text{peak}/j_\text{it2},\ 4w\right).$$

**Junction charge.** The diodes are the card's own BSIM4 drain junctions. A full swing moves the depletion charge

$$Q(V) = \frac{C_0\,\varphi}{1-m}\left[\left(1 + \frac{V}{\varphi}\right)^{1-m} - 1\right]$$

through each diode, so the energy-equivalent capacitance per pad is

$$C_\text{ESD} = \frac{Q_N(V_{dd}) + Q_P(V_{dd})}{V_{dd}} .$$

**Channel and area.** The ESD cell sits on both pads. The channel becomes
$C_\text{link} = C_\text{pad/bond} + 2\,C_\text{ESD} + C_\text{trace}$, and the link is re-sized with that load.
The ESD footprint is added to the I/O cell, and a bond lane occupies

$$A_\text{lane} = \max(p^2,\ A_\text{cell} + A_\text{ESD}).$$

**SPICE check** (ESD.md, ngspice-47, on targets the study does not use):

- **Junction charge** (10 V CDM and 1.5 kV HBM). Pad ramps of 10, 100 and 1000 ps, with the charge integrated to
  +200 and +1000 ps after the ramp. The closed form is within +1.0 % and +0.14 % of the simulated charge.
- **45 µm microbump link at 10 V CDM.** Delay is the 50 %–50 % crossing from the source input to the receiver
  output. The bench clock (the data hold window) was varied from 1.8 to 1.2 GHz. The model's energy is +6.9 %
  from SPICE and the ESD increment +5.9 %, against +8.1 % for the same link without ESD.

### (c) Timing closed at the worst delay Miller factor

During a victim's transition its coupling capacitance to neighbour $j$ is charged through $V(1 - d_i d_j)$. The
delay Miller factor of one victim transition is therefore

$$m_D = \frac{\sum_j C_{ij}\,(1 - d_i d_j)}{\sum_j C_{ij}} \in [0, 2].$$

A synchronous link must deliver every lane of every beat. On the measured Qwen3-0.6B weight streams the worst
$m_D$ is 2 in every format, packing and arrangement ([link_coupling.md](../derivations/link_coupling.md) §6).
The module reads the worst value from `link_coupling.json` for the link's topology and the folded formats.

Step (c) sets `derive.miller_delay` to that value. The drivers are sized and the delay computed at $m_D$, while
the coupling energy is moved back to the link's own factor $m$:

$$E_\text{sw}^{(c)} = E_\text{sw}\big|_{\text{sized at } m_D} + (m - m_D)\,e_c,\qquad e_c = \tfrac12\,C_c\,V_{dd}^2 .$$

Step (c) therefore costs energy only through larger drivers. Where the clock is met without upsizing, it costs
none.

### (d) Coupling energy at the measured energy Miller factor

Over a stream of transitions $d_i \in \{-1, 0, +1\}$ the mean supply energy of a coupled bus, divided by what
quiet neighbours would draw, is the energy Miller factor
([link_coupling.md](../derivations/link_coupling.md) §1):

$$m_E = \frac{\sum_{i<j} C_{ij}\,E[(d_i - d_j)^2]}{\sum_{i<j} C_{ij}\,E[d_i^2 + d_j^2]}
= \frac{P_\text{one} + 4P_\text{opp}}{P_\text{one} + 2P_\text{same} + 2P_\text{opp}} .$$

The second form holds for equal $C_{ij}$. $P_\text{one}$, $P_\text{same}$ and $P_\text{opp}$ form the joint
switching distribution of a coupled pair: exactly one lane toggles, both toggle the same way, or both toggle
opposite ways. Independent random bits give $P_\text{one} = 1/2$ and $P_\text{same} = P_\text{opp} = 1/8$, so
$m_E = 1$.

Step (d) charges the step-(c) link the way the evaluator does under `options.link_miller`:

$$E_\text{bit}^{(d)} = E_\text{fixed} + \alpha\left[E_\text{sw} + (m_E - m_\text{link})\,e_c\right].$$

The $m_E$ values are the `word_contiguous` (evaluator) values for int8 and bf16 weights: line for interposer
traces, grid for bonds and microbumps, per the link's `coupling_topology`. Each is shown beside its random-bit
control on the same lanes and beats (rule 3) and the difference between them. The test checks that this charge
equals re-deriving the link with `miller` set to $m_E$, and that $m_E = 1$ returns step (c).

**SPICE check of $m_E$** (link_coupling.md §5–6, ngspice-47):

- **Bench.** Three 1 mm M6 wires driven by recorded bits: 200 beats of lanes 5–7 of the layer-0 q_proj int8 stream.
- **Window.** Supply charge from $t = 0$ to the end of the last bit plus a tail, with no strobe.
- **Result.** Real data gives 0.5893 in SPICE against 0.5875 derived; the random control gives 0.9271 against
  0.9256.
- **Sensitivity.** Each varied alone: bit period 1 → 2 ns, edge 30 → 60 ps, tail 1 → 3 ns.

### (e) Power and ground pads, and static IR drop

**Sheet.** One supply net of the NanGate45 block grid is an anisotropic sheet:

$$r_x = \Big(\sum_{x} \tfrac{w}{R_\square P}\Big)^{-1},\quad r_y = \Big(\sum_{y} \tfrac{w}{R_\square P}\Big)^{-1}.$$

**Pad lattice.** VDD and VSS pads repeat every $k$ sites of the pad array, which leaves a P/G share of $2/k^2$.
`silicon.links.power_pad_budget` solves the periodic pad cell on a lattice with an FFT Green's function. It takes
the largest $k$ whose static supply collapse (VDD drop plus VSS rise, grid plus pad resistance) stays within 2.5 %
of Vdd at the reference tile's peak power density. The hand formula of
[POWER_DELIVERY.md](../POWER_DELIVERY.md) is a check only and is not used here.

**Where the share comes from.** At the pitches `pdn.json` derives (50 µm microbump and interposer bumps, 9 µm and
3 µm bonds), the module recomputes the share with the same function and inputs and requires it to match the
JSON. At the other bond pitches (1, 2, 4 and 10 µm) it runs the same function with `pdn.json`'s tile load,
budget and grid. The `source` column says which.

**Attachment-face density.** For pad pitch $p$, reserved P/G fraction $f$, per-lane I/O cell
footprint $A_\text{cell}$ on the limiting die, and served lane rate $R$, the two independent
upper bounds combine to $R\min((1-f)/p^2, 1/A_\text{cell})$. This assumes the pad array and
cell placement can overlap in projection. Escape routing, shoreline and placement congestion
can reduce service further. The ESD-area sensitivity uses the bare I/O footprint at the same
nominal rate and pad allocation.

**IR drop.** Step (c) is re-derived at the worst static cell voltage
$V_{dd}-\Delta V_\text{collapse}$. The density uses both the resized I/O footprint and the
served rate at that voltage. The energy stack keeps nominal-Vdd energy. The grid's loss is
in [POWER_DELIVERY.md](../POWER_DELIVERY.md).

**PDN SPICE check** (POWER_DELIVERY.md, ngspice 42, operating point, so there is no stimulus window or strobe):
the lattice is 3 % to 27 % conservative against an explicit stripe-and-via mesh at held-out cell sizes and pad
placements.

### Where the energy dissipates

`noblewoods.derivations.link_power_split.link_sites` places every term of the link's energy.

- **Driver.** It heats the driving stage. The split of channel energy between the driver and the channel
  resistance is the exact closed-form solution of the linear RC network, with the card's DC I-V driver (the
  published table, no ngspice run).
- **Receiver.** It heats the receiving die.
- **Bond.** Its own resistance is split half to each die.
- **Interposer.** RDL and bump resistance heat the interposer.

The table gives the TX-die, RX-die and interposer shares at the step-(b) sizing. The JSON also gives the shares
at the worst-Miller sizing. `link_sites` checks that its sites sum to the design's energy, so it cannot place the
step-(c) mix of sizing at $m_D$ and energy at $m$. The endpoint difference describes two scenarios with different sizing and energy coupling.
The mixed case has no bound from these shares.

## 3. Budget

The table keys identify a direct hybrid bond (`hybrid_bond_3d`), face-to-face microbump attachment
(`microbump_3d`), interposer RDL and bumps (`interposer_25d`), or serialized lanes across a hybrid bond
(`serdes` in this study).

<!-- BEGIN GENERATED: python -m noblewoods.derivations.d2d_budget --write-docs -->
Generated from `data/derivations/d2d_budget.json`. 45nm_freepdk45_vtl, Vdd 1.1 V, clock 1.8 GHz, activity 0.5, meet_clock sizing in every step. pJ/bit = fixed + activity x switching.

**Energy stack (pJ/bit; each column adds one term to the previous).** (d) is charged at the measured energy Miller factor of real Qwen3-0.6B weights; `rand` is the same charge at the random-bit control's factor; `real - rand` is their difference.

| link | flow | (a) bare | (b) + ESD | (c) + timing at m_D | (d) int8: m_E / pJ | (d) bf16: m_E / pJ | rand (int8 / bf16 m_E) | real - rand (int8 / bf16, pJ) | final int8 x bare |
|---|---|---|---|---|---|---|---|---|---|
| hybrid_bond_3d 1 um | WoW, assessed (no ESD) | 0.002691 | 0.002691 | 0.002691 (m_D 2) | 0.928 / 0.002666 | 1.016 / 0.002696 | 1.000 / 1.000 | -2.49e-05 / +5.65e-06 | 0.99 |
| hybrid_bond_3d 1 um | CoW, CDM 5 V | 0.002691 | 0.005928 | 0.006037 (m_D 2) | 0.928 / 0.006012 | 1.016 / 0.006042 | 1.000 / 1.000 | -2.49e-05 / +5.65e-06 | 2.23 |
| hybrid_bond_3d 1 um | CoW, CDM 30 V | 0.002691 | 0.02109 | 0.02114 (m_D 2) | 0.928 / 0.02112 | 1.016 / 0.02115 | 1.000 / 1.000 | -2.49e-05 / +5.65e-06 | 7.85 |
| hybrid_bond_3d 2 um | WoW, assessed (no ESD) | 0.002733 | 0.002733 | 0.002746 (m_D 2) | 0.928 / 0.002719 | 1.016 / 0.002752 | 1.000 / 1.000 | -2.68e-05 / +6.07e-06 | 0.99 |
| hybrid_bond_3d 2 um | CoW, CDM 5 V | 0.002733 | 0.005985 | 0.006101 (m_D 2) | 0.928 / 0.006075 | 1.016 / 0.006107 | 1.000 / 1.000 | -2.68e-05 / +6.07e-06 | 2.22 |
| hybrid_bond_3d 2 um | CoW, CDM 30 V | 0.002733 | 0.02114 | 0.0212 (m_D 2) | 0.928 / 0.02117 | 1.016 / 0.0212 | 1.000 / 1.000 | -2.68e-05 / +6.07e-06 | 7.74 |
| hybrid_bond_3d 3 um | WoW, assessed (no ESD) | 0.002791 | 0.002791 | 0.002835 (m_D 2) | 0.928 / 0.002805 | 1.016 / 0.002841 | 1.000 / 1.000 | -2.96e-05 / +6.71e-06 | 1.00 |
| hybrid_bond_3d 3 um | CoW, CDM 5 V | 0.002791 | 0.006058 | 0.006186 (m_D 2) | 0.928 / 0.006157 | 1.016 / 0.006193 | 1.000 / 1.000 | -2.96e-05 / +6.71e-06 | 2.21 |
| hybrid_bond_3d 3 um | CoW, CDM 30 V | 0.002791 | 0.0212 | 0.02127 (m_D 2) | 0.928 / 0.02124 | 1.016 / 0.02127 | 1.000 / 1.000 | -2.96e-05 / +6.71e-06 | 7.61 |
| hybrid_bond_3d 4 um | WoW, assessed (no ESD) | 0.002832 | 0.002832 | 0.002898 (m_D 2) | 0.928 / 0.002866 | 1.016 / 0.002905 | 1.000 / 1.000 | -3.16e-05 / +7.16e-06 | 1.01 |
| hybrid_bond_3d 4 um | CoW, CDM 5 V | 0.002832 | 0.006113 | 0.006248 (m_D 2) | 0.928 / 0.006216 | 1.016 / 0.006255 | 1.000 / 1.000 | -3.16e-05 / +7.16e-06 | 2.19 |
| hybrid_bond_3d 4 um | CoW, CDM 30 V | 0.002832 | 0.02125 | 0.02132 (m_D 2) | 0.928 / 0.02129 | 1.016 / 0.02133 | 1.000 / 1.000 | -3.16e-05 / +7.16e-06 | 7.52 |
| hybrid_bond_3d 9 um | WoW, assessed (no ESD) | 0.003053 | 0.003053 | 0.003237 (m_D 2) | 0.928 / 0.003196 | 1.016 / 0.003246 | 1.000 / 1.000 | -4.13e-05 / +9.36e-06 | 1.05 |
| hybrid_bond_3d 9 um | CoW, CDM 5 V | 0.003053 | 0.006405 | 0.006577 (m_D 2) | 0.928 / 0.006536 | 1.016 / 0.006586 | 1.000 / 1.000 | -4.13e-05 / +9.36e-06 | 2.14 |
| hybrid_bond_3d 9 um | CoW, CDM 30 V | 0.003053 | 0.02151 | 0.02159 (m_D 2) | 0.928 / 0.02155 | 1.016 / 0.0216 | 1.000 / 1.000 | -4.13e-05 / +9.36e-06 | 7.06 |
| hybrid_bond_3d 10 um | WoW, assessed (no ESD) | 0.003095 | 0.003095 | 0.003291 (m_D 2) | 0.928 / 0.003248 | 1.016 / 0.0033 | 1.000 / 1.000 | -4.28e-05 / +9.70e-06 | 1.05 |
| hybrid_bond_3d 10 um | CoW, CDM 5 V | 0.003095 | 0.006451 | 0.006625 (m_D 2) | 0.928 / 0.006582 | 1.016 / 0.006634 | 1.000 / 1.000 | -4.28e-05 / +9.70e-06 | 2.13 |
| hybrid_bond_3d 10 um | CoW, CDM 30 V | 0.003095 | 0.02155 | 0.02164 (m_D 2) | 0.928 / 0.0216 | 1.016 / 0.02165 | 1.000 / 1.000 | -4.28e-05 / +9.70e-06 | 6.98 |
| microbump_3d 50 um | CoW, CDM 30 V | 0.005436 | 0.02356 | 0.02381 (m_D 2) | 0.928 / 0.02368 | 1.016 / 0.02384 | 1.000 / 1.000 | -1.36e-04 / +3.07e-05 | 4.36 |
| interposer_25d 4 mm | CoW, CDM 30 V | 0.207 | 0.2229 | 0.2293 (m_D 2) | 0.811 / 0.2109 | 1.037 / 0.2328 | 1.000 / 1.001 | -1.84e-02 / +3.52e-03 | 1.02 |
| serdes 4:1, 4 um | WoW, assessed (no ESD) | 0.1165 | 0.1165 | 0.1166 (m_D 2) | (0.928 / 0.1166, not applied) | (1.016 / 0.1166, not applied) | 1.000 / 1.000 | -3.16e-05 / +7.16e-06 | 1.00 |
| serdes 4:1, 4 um | CoW, CDM 5 V | 0.1165 | 0.1198 | 0.1199 (m_D 2) | (0.928 / 0.1199, not applied) | (1.016 / 0.1199, not applied) | 1.000 / 1.000 | -3.16e-05 / +7.16e-06 | 1.03 |
| serdes 4:1, 4 um | CoW, CDM 30 V | 0.1165 | 0.1349 | 0.135 (m_D 2) | (0.928 / 0.135, not applied) | (1.016 / 0.135, not applied) | 1.000 / 1.000 | -3.16e-05 / +7.16e-06 | 1.16 |

**Delay, rate and area.** Delay is the meet-clock design's (50 % to 50 %, analytical). Max rate is the delay-optimal sizing of the same channel. Every arm meets the clock at every step unless the lane rate says otherwise.

| link | flow | delay a / b / c (ps) | lane rate c (Gb/s) | max rate a / b / c (Gb/s) | lane area a / c (um^2) |
|---|---|---|---|---|---|
| hybrid_bond_3d 1 um | WoW, assessed (no ESD) | 12.5 / 12.5 / 13.9 | 1.8 | 16.6 / 16.6 / 16.3 | 1 / 1 |
| hybrid_bond_3d 1 um | CoW, CDM 5 V | 12.5 / 21.9 / 22.5 | 1.8 | 16.6 / 15 / 14.9 | 1 / 2.11 |
| hybrid_bond_3d 1 um | CoW, CDM 30 V | 12.5 / 38.5 / 38.9 | 1.8 | 16.6 / 12.6 / 12.5 | 1 / 10.2 |
| hybrid_bond_3d 2 um | WoW, assessed (no ESD) | 12.7 / 12.7 / 14.1 | 1.8 | 16.5 / 16.5 / 16.2 | 4 / 4 |
| hybrid_bond_3d 2 um | CoW, CDM 5 V | 12.7 / 22 / 22.8 | 1.8 | 16.5 / 15 / 14.9 | 4 / 4 |
| hybrid_bond_3d 2 um | CoW, CDM 30 V | 12.7 / 38.5 / 39 | 1.8 | 16.5 / 12.6 / 12.5 | 4 / 10.2 |
| hybrid_bond_3d 3 um | WoW, assessed (no ESD) | 12.9 / 12.9 / 14.5 | 1.8 | 16.5 / 16.5 / 16.1 | 9 / 9 |
| hybrid_bond_3d 3 um | CoW, CDM 5 V | 12.9 / 21.7 / 22.5 | 1.8 | 16.5 / 15 / 14.8 | 9 / 9 |
| hybrid_bond_3d 3 um | CoW, CDM 30 V | 12.9 / 38.6 / 39.2 | 1.8 | 16.5 / 12.6 / 12.5 | 9 / 10.2 |
| hybrid_bond_3d 4 um | WoW, assessed (no ESD) | 13.1 / 13.1 / 14.8 | 1.8 | 16.4 / 16.4 / 16.1 | 16 / 16 |
| hybrid_bond_3d 4 um | CoW, CDM 5 V | 13.1 / 21.8 / 22.7 | 1.8 | 16.4 / 15 / 14.8 | 16 / 16 |
| hybrid_bond_3d 4 um | CoW, CDM 30 V | 13.1 / 38.6 / 39.2 | 1.8 | 16.4 / 12.6 / 12.5 | 16 / 16 |
| hybrid_bond_3d 9 um | WoW, assessed (no ESD) | 13.9 / 13.9 / 16.2 | 1.8 | 16.2 / 16.2 / 15.8 | 81 / 81 |
| hybrid_bond_3d 9 um | CoW, CDM 5 V | 13.9 / 22.6 / 23.8 | 1.8 | 16.2 / 14.9 / 14.7 | 81 / 81 |
| hybrid_bond_3d 9 um | CoW, CDM 30 V | 13.9 / 38.9 / 39.7 | 1.8 | 16.2 / 12.5 / 12.5 | 81 / 81 |
| hybrid_bond_3d 10 um | WoW, assessed (no ESD) | 14.1 / 14.1 / 16.4 | 1.8 | 16.2 / 16.2 / 15.8 | 100 / 100 |
| hybrid_bond_3d 10 um | CoW, CDM 5 V | 14.1 / 22.7 / 23.3 | 1.8 | 16.2 / 14.9 / 14.6 | 100 / 100 |
| hybrid_bond_3d 10 um | CoW, CDM 30 V | 14.1 / 39 / 39.8 | 1.8 | 16.2 / 12.5 / 12.5 | 100 / 100 |
| microbump_3d 50 um | CoW, CDM 30 V | 21 / 41.3 / 41.5 | 1.8 | 15.2 / 12.4 / 12.3 | 2.5e+03 / 2.5e+03 |
| interposer_25d 4 mm | CoW, CDM 30 V | 147 / 155 / 158 | 1.8 | 9.2 / 9.1 / 8.54 | 2.5e+03 / 2.5e+03 |
| serdes 4:1, 4 um | WoW, assessed (no ESD) | 13.1 / 13.1 / 14.8 | 7.2 | 16.4 / 16.4 / 16.1 | 36.7 / 36.7 |
| serdes 4:1, 4 um | CoW, CDM 5 V | 13.1 / 21.8 / 22.7 | 7.2 | 16.4 / 15 / 14.8 | 36.7 / 38.3 |
| serdes 4:1, 4 um | CoW, CDM 30 V | 13.1 / 38.6 / 39.2 | 7.2 | 16.4 / 12.6 / 12.5 | 36.7 / 46.4 |

**(e) Power delivery and where the energy dissipates.** P/G share: static power/ground pads at the pad pitch for the reference tile's peak load (0.196 W/mm^2) and a static collapse budget of 2.5 % of Vdd. The attachment-face bound is the smaller of the available data-site density and the I/O-cell density, times lane rate. IR: the step-(c) link re-derived (meet-clock) at Vdd minus the static supply collapse; its energy is not credited (the table keeps the nominal-Vdd energy). Die split at step (b) sizing (TX die / RX die / interposer; the bond's own loss half to each die).

| link | flow | P/G share | source | payload Tb/s/mm^2 (no ESD area) | static collapse (mV) | IR: Vdd (V), max rate (Gb/s, change), lane rate, face Tb/s/mm^2 | TX / RX / interposer |
|---|---|---|---|---|---|---|---|
| hybrid_bond_3d 1 um | WoW, assessed (no ESD) | 0.00889 % | re-derived | 1.8e+03 (1.8e+03) | 27.1 | 1.0729, 16 (-1.4 %), 1.8, 1.8e+03 | 71 / 29 / 0 % |
| hybrid_bond_3d 1 um | CoW, CDM 5 V | 0.00889 % | re-derived | 852 (1.8e+03) | 27.1 | 1.0729, 14.7 (-1.5 %), 1.8, 858 | 75 / 25 / 0 % |
| hybrid_bond_3d 1 um | CoW, CDM 30 V | 0.00889 % | re-derived | 176 (1.8e+03) | 27.1 | 1.0729, 12.4 (-1.5 %), 1.8, 177 | 87 / 13 / 0 % |
| hybrid_bond_3d 2 um | WoW, assessed (no ESD) | 0.0305 % | re-derived | 450 (450) | 27.2 | 1.0728, 16 (-1.4 %), 1.8, 450 | 71 / 29 / 0 % |
| hybrid_bond_3d 2 um | CoW, CDM 5 V | 0.0305 % | re-derived | 450 (450) | 27.2 | 1.0728, 14.6 (-1.5 %), 1.8, 450 | 75 / 25 / 0 % |
| hybrid_bond_3d 2 um | CoW, CDM 30 V | 0.0305 % | re-derived | 176 (450) | 27.2 | 1.0728, 12.4 (-1.5 %), 1.8, 177 | 87 / 13 / 0 % |
| hybrid_bond_3d 3 um | WoW, assessed (no ESD) | 0.0661 % | checked against pdn.json | 200 (200) | 26.9 | 1.0731, 15.9 (-1.4 %), 1.8, 200 | 72 / 28 / 0 % |
| hybrid_bond_3d 3 um | CoW, CDM 5 V | 0.0661 % | checked against pdn.json | 200 (200) | 26.9 | 1.0731, 14.6 (-1.4 %), 1.8, 200 | 76 / 24 / 0 % |
| hybrid_bond_3d 3 um | CoW, CDM 30 V | 0.0661 % | checked against pdn.json | 176 (200) | 26.9 | 1.0731, 12.4 (-1.4 %), 1.8, 177 | 87 / 13 / 0 % |
| hybrid_bond_3d 4 um | WoW, assessed (no ESD) | 0.113 % | re-derived | 112 (112) | 27.3 | 1.0727, 15.8 (-1.4 %), 1.8, 112 | 72 / 28 / 0 % |
| hybrid_bond_3d 4 um | CoW, CDM 5 V | 0.113 % | re-derived | 112 (112) | 27.3 | 1.0727, 14.6 (-1.5 %), 1.8, 112 | 76 / 24 / 0 % |
| hybrid_bond_3d 4 um | CoW, CDM 30 V | 0.113 % | re-derived | 112 (112) | 27.3 | 1.0727, 12.3 (-1.5 %), 1.8, 112 | 87 / 13 / 0 % |
| hybrid_bond_3d 9 um | WoW, assessed (no ESD) | 0.554 % | checked against pdn.json | 22.1 (22.1) | 26.7 | 1.0733, 15.6 (-1.4 %), 1.8, 22.1 | 74 / 26 / 0 % |
| hybrid_bond_3d 9 um | CoW, CDM 5 V | 0.554 % | checked against pdn.json | 22.1 (22.1) | 26.7 | 1.0733, 14.5 (-1.4 %), 1.8, 22.1 | 76 / 24 / 0 % |
| hybrid_bond_3d 9 um | CoW, CDM 30 V | 0.554 % | checked against pdn.json | 22.1 (22.1) | 26.7 | 1.0733, 12.3 (-1.4 %), 1.8, 22.1 | 87 / 13 / 0 % |
| hybrid_bond_3d 10 um | WoW, assessed (no ESD) | 0.692 % | re-derived | 17.9 (17.9) | 26.4 | 1.0736, 15.6 (-1.4 %), 1.8, 17.9 | 74 / 26 / 0 % |
| hybrid_bond_3d 10 um | CoW, CDM 5 V | 0.692 % | re-derived | 17.9 (17.9) | 26.4 | 1.0736, 14.4 (-1.4 %), 1.8, 17.9 | 76 / 24 / 0 % |
| hybrid_bond_3d 10 um | CoW, CDM 30 V | 0.692 % | re-derived | 17.9 (17.9) | 26.4 | 1.0736, 12.3 (-1.4 %), 1.8, 17.9 | 87 / 13 / 0 % |
| microbump_3d 50 um | CoW, CDM 30 V | 22.2 % | checked against pdn.json | 0.56 (0.56) | 16.4 | 1.0836, 12.2 (-0.9 %), 1.8, 0.56 | 87 / 13 / 0 % |
| interposer_25d 4 mm | CoW, CDM 30 V | 22.2 % | checked against pdn.json | 0.56 (0.56) | 16.4 | 1.0836, 8.47 (-0.8 %), 1.8, 0.56 | 90 / 6 / 4 % |
| serdes 4:1, 4 um | WoW, assessed (no ESD) | 0.113 % | re-derived | 196 (196) | 27.3 | 1.0727, 15.8 (-1.4 %), 7.2, 196 | 51 / 49 / 0 % |
| serdes 4:1, 4 um | CoW, CDM 5 V | 0.113 % | re-derived | 188 (196) | 27.3 | 1.0727, 14.6 (-1.5 %), 7.2, 188 | 51 / 49 / 0 % |
| serdes 4:1, 4 um | CoW, CDM 30 V | 0.113 % | re-derived | 155 (196) | 27.3 | 1.0727, 12.3 (-1.5 %), 7.2, 155 | 56 / 44 / 0 % |

Static IR (worst point of the pad cell, static only, first droop not included): max rate changes by -1.5 % to -0.8 %; the re-sized link keeps its nominal lane rate in 23 of 23 arms.

**What dominates** (energy terms relative to the bare link and binding attachment-face density bound).

- hybrid_bond_3d 1 um, WoW, assessed (no ESD): energy dominated by **int8 data** (ESD +0.0 %, timing at worst Miller -0.0 %, int8 data -0.9 %, bf16 data +0.2 %); density limited by **P/G pads**.
- hybrid_bond_3d 1 um, CoW, CDM 5 V: energy dominated by **ESD** (ESD +120.3 %, timing at worst Miller +4.1 %, int8 data -0.9 %, bf16 data +0.2 %); density limited by **I/O cell area**.
- hybrid_bond_3d 1 um, CoW, CDM 30 V: energy dominated by **ESD** (ESD +683.8 %, timing at worst Miller +2.0 %, int8 data -0.9 %, bf16 data +0.2 %); density limited by **I/O cell area**.
- hybrid_bond_3d 2 um, WoW, assessed (no ESD): energy dominated by **int8 data** (ESD +0.0 %, timing at worst Miller +0.4 %, int8 data -1.0 %, bf16 data +0.2 %); density limited by **P/G pads**.
- hybrid_bond_3d 2 um, CoW, CDM 5 V: energy dominated by **ESD** (ESD +118.9 %, timing at worst Miller +4.3 %, int8 data -1.0 %, bf16 data +0.2 %); density limited by **P/G pads**.
- hybrid_bond_3d 2 um, CoW, CDM 30 V: energy dominated by **ESD** (ESD +673.3 %, timing at worst Miller +2.1 %, int8 data -1.0 %, bf16 data +0.2 %); density limited by **I/O cell area**.
- hybrid_bond_3d 3 um, WoW, assessed (no ESD): energy dominated by **timing at worst Miller** (ESD +0.0 %, timing at worst Miller +1.6 %, int8 data -1.1 %, bf16 data +0.2 %); density limited by **P/G pads**.
- hybrid_bond_3d 3 um, CoW, CDM 5 V: energy dominated by **ESD** (ESD +117.0 %, timing at worst Miller +4.6 %, int8 data -1.1 %, bf16 data +0.2 %); density limited by **P/G pads**.
- hybrid_bond_3d 3 um, CoW, CDM 30 V: energy dominated by **ESD** (ESD +659.7 %, timing at worst Miller +2.3 %, int8 data -1.1 %, bf16 data +0.2 %); density limited by **I/O cell area**.
- hybrid_bond_3d 4 um, WoW, assessed (no ESD): energy dominated by **timing at worst Miller** (ESD +0.0 %, timing at worst Miller +2.3 %, int8 data -1.1 %, bf16 data +0.2 %); density limited by **P/G pads**.
- hybrid_bond_3d 4 um, CoW, CDM 5 V: energy dominated by **ESD** (ESD +115.8 %, timing at worst Miller +4.8 %, int8 data -1.1 %, bf16 data +0.2 %); density limited by **P/G pads**.
- hybrid_bond_3d 4 um, CoW, CDM 30 V: energy dominated by **ESD** (ESD +650.4 %, timing at worst Miller +2.4 %, int8 data -1.1 %, bf16 data +0.2 %); density limited by **P/G pads**.
- hybrid_bond_3d 9 um, WoW, assessed (no ESD): energy dominated by **timing at worst Miller** (ESD +0.0 %, timing at worst Miller +6.0 %, int8 data -1.3 %, bf16 data +0.3 %); density limited by **P/G pads**.
- hybrid_bond_3d 9 um, CoW, CDM 5 V: energy dominated by **ESD** (ESD +109.8 %, timing at worst Miller +5.6 %, int8 data -1.3 %, bf16 data +0.3 %); density limited by **P/G pads**.
- hybrid_bond_3d 9 um, CoW, CDM 30 V: energy dominated by **ESD** (ESD +604.4 %, timing at worst Miller +2.9 %, int8 data -1.3 %, bf16 data +0.3 %); density limited by **P/G pads**.
- hybrid_bond_3d 10 um, WoW, assessed (no ESD): energy dominated by **timing at worst Miller** (ESD +0.0 %, timing at worst Miller +6.3 %, int8 data -1.4 %, bf16 data +0.3 %); density limited by **P/G pads**.
- hybrid_bond_3d 10 um, CoW, CDM 5 V: energy dominated by **ESD** (ESD +108.4 %, timing at worst Miller +5.6 %, int8 data -1.4 %, bf16 data +0.3 %); density limited by **P/G pads**.
- hybrid_bond_3d 10 um, CoW, CDM 30 V: energy dominated by **ESD** (ESD +596.2 %, timing at worst Miller +2.9 %, int8 data -1.4 %, bf16 data +0.3 %); density limited by **P/G pads**.
- microbump_3d 50 um, CoW, CDM 30 V: energy dominated by **ESD** (ESD +333.4 %, timing at worst Miller +4.7 %, int8 data -2.5 %, bf16 data +0.6 %); density limited by **P/G pads**.
- interposer_25d 4 mm, CoW, CDM 30 V: energy dominated by **int8 data** (ESD +7.7 %, timing at worst Miller +3.1 %, int8 data -8.9 %, bf16 data +1.7 %); density limited by **P/G pads**.
- serdes 4:1, 4 um, WoW, assessed (no ESD): energy dominated by **timing at worst Miller** (ESD +0.0 %, timing at worst Miller +0.1 %); density limited by **I/O cell area**.
- serdes 4:1, 4 um, CoW, CDM 5 V: energy dominated by **ESD** (ESD +2.8 %, timing at worst Miller +0.1 %); density limited by **I/O cell area**.
- serdes 4:1, 4 um, CoW, CDM 30 V: energy dominated by **ESD** (ESD +15.8 %, timing at worst Miller +0.1 %); density limited by **I/O cell area**.

Die split at the worst-Miller sizing (energy also at that factor) differs from the column above by at most 3.3 percentage points in any arm (`die_split` in the JSON).

Fabric catalog payload share of a bond attachment's sites, declared vs the static P/G bound: `hybrid_sram` (9 um) 0.25 vs 0.9945; `hybrid_sedram` (3 um) 0.25 vs 0.9993.
<!-- END GENERATED -->

## 4. Reading the budget

The generated "What dominates" list states the dominant energy term and the density limit for every arm.

**Hybrid bonds.**
- **Energy.** At every pitch, any chip-on-wafer ESD target outweighs every other term. A wafer-on-wafer bond
  with an assessed process carries none. Its remaining terms are timing closure at Miller 2, which grows with
  pitch as the bond's coupling capacitance grows, and the data's Miller factor, a percent-level change.
- **Density.** The ESD footprint limits density at fine pitch and 30 V. Elsewhere the P/G pads limit it, and
  they take a small fraction of sites (P/G column). The grid's spreading, not the bond's resistance, sets the
  pad spacing ([POWER_DELIVERY.md](../POWER_DELIVERY.md)).

**Microbump.**
- **Energy.** The 30 V CDM cell dominates.
- **Density.** The P/G pads take whole sites of a coarse array and set the density.

**Interposer.**
- **Energy.** A 4 mm line's own capacitance makes ESD and timing closure small terms. The measured int8 Miller
  factor on its line topology is the largest single change, a saving. bf16 is a small cost.
- **Density.** The face density bounds the population of die-side bumps. Usable throughput also requires RDL
  escape and shoreline capacity. The shoreline view of the same pads is
  in [POWER_DELIVERY.md](../POWER_DELIVERY.md).

**SerDes.**
- **Energy.** Serializer clocking dominates, so ESD and timing closure are small relative terms. Miller 2 is
  a maximum-coupling timing stress for this serialized arm. The measured
  $m_E$ is not applied: a serialized lane carries the bits of one parallel word in time, which is not a measured
  packing.
- **Density.** The ESD footprint on the serializer's I/O cell lowers its density.

**Static IR drop.** The worst static collapse costs a small fraction of each link's max rate. The generated
"Static IR" line gives the range and how many arms keep their lane rate.

## 5. What is not included

- **First droop** (L di/dt, decap resonance) and electromigration. The P/G share is the static lower bound, so
  the payload density is an upper bound ([POWER_DELIVERY.md](../POWER_DELIVERY.md), "First droop").
- **Clock and repair lanes.** They are not deducted from the payload sites.
- **Forwarded clock.** These study arms use the boundary-only SerDes setting. The link model
  can include forwarded-clock or CDR circuitry through its optional transceiver configuration.
- **Secondary ESD clamp.** There is no secondary clamp, series resistor or rail clamp, and the ESD footprint is a
  lower bound (no rings or bus).
- **Other tensors and measured activity.** Only weights were measured, so KV-cache and activation traffic stay at
  Miller 1. The activity is held at the ESD study's value in every step, so the rows isolate the Miller factor;
  the measured activity of `link_activity` would scale the switching term as well.
- **Grid coupling at other pitches.** The grid $m_E$ uses the axial and diagonal coupling of the 4 µm bond
  (`link_coupling.json` `setup.grid_source`). Other bond pitches and the microbump field have other ratios.
- **Codec cost.** Bus-Invert and other codes are not priced.
- **Crowbar term.** The short-circuit (crowbar) term stays at the sizing's Miller factor.
