# ESD capacitance on off-die links

A pad that leaves the die carries electrostatic-discharge (ESD) protection, and that protection loads the link
with its junction capacitance. `silicon.links` can add a dual-diode ESD cell, sized for a stated HBM or CDM
target, to every pad of the four off-die link kinds: `microbump_3d`, `interposer_25d`, `serdes` and
`hybrid_bond_3d`. The setting is opt-in. A link without `esd` is exactly the link the tool derives without
this feature.

```yaml
links:
  d2d:
    derive:
      kind: hybrid_bond_3d
      pitch_um: 4.0
      esd: {model: cdm, target_v: 5}        # hbm | cdm | none
```

Settings in the `esd` block:

| field | meaning | default |
|---|---|---|
| `model` | `hbm`, `cdm`, or `none` (no protection) | required |
| `target_v` | test voltage of the target | required for `hbm` and `cdm` unless `ipeak_ma` is asserted |
| `cdm_die` | `small` (7.2 pF, about 62 mm²) or `large` (55 pF, about 500 mm²) CDM conversion | `small` |
| `it2_ma_per_um` | diode failure current per µm of anode perimeter | 16.7 mA/µm (default assumption, see step 2) |
| `ipeak_ma` | asserted peak current `{value, source, scope}` | derived |
| `c_esd_ff` | asserted ESD capacitance per pad `{value, source, scope}` | derived |

Asserted quantities follow the tool's general assertion form: `scope` is `link` or `design`. The output
labels each one `asserted (user)` beside the derived value it replaces. Every link with ESD reports a line under
`assumptions["silicon.esd"]` in both the console and the JSON. That line gives the target, the peak current, the
diode size, the capacitance, its classification, the ESD share of the channel capacitance, the sources, and a
sensitivity line: energy per bit and lane rate with the ESD capacitance halved and doubled.

## Derivation

The chain runs from the target to the link's capacitance in four steps. Every number below is computed by
`silicon/esd.py` and checked in `tests/test_esd.py`.

### 1. Peak current of the target

**HBM.** The ANSI/ESDA/JEDEC JS-001 network discharges 100 pF through 1500 Ω, so into a protected pad,
which is close to a short:

$$I_\text{peak} = V_\text{HBM} / 1500\ \Omega$$

This is 0.667 A/kV, the JS-001 waveform specification into a short (decay 130 to 170 ns).

**CDM.** [Industry Council on ESD Target Levels, White Paper 2 Part II, rev. 1.1, November 2023](https://www.esdindustrycouncil.org/ic/en/shared/industry-council-white-paper-2-pii-rev-1.1-final.pdf#page=31),
§4.4, Table 1, gives the CDM peak currents for a JS-002 test setup and two verification targets.
JEDEC JEP196 publishes the same table in §7.4.

| V_CDM | 7.2 pF die | 55 pF die |
|---|---|---|
| 125 V | 1.9 A | 3.0 A |
| 30 V | 455 mA | 720 mA |
| 5 V | 76 mA | 120 mA |
| 3 V | 46 mA | 72 mA |

Within each column the rows are linear in V to 1 % (15.2 to 15.3 mA/V for the small die). The model uses the
5 V row: 15.2 mA/V (`small`) or 24 mA/V (`large`). JEP196 calls these worst case, for a very low-impedance
discharge.

The same paper (Appendix C) gives a second estimate from the chiplet's self-capacitance. An isolated conductor
has the capacitance of a sphere with the same surface. For a die of area A with two faces, S = 2A, and
C_s = ε₀ √(4π·2A) = 0.044 pF for 1 mm². With I ≈ C_s V / W and a 0.2 ns pulse width, this gives
I ≈ 0.2 √A[mm²] V mA: 7.9 mA at 5 V for a 62 mm² die, ten times below Table 1. Table 1 is the default because it is
the conservative choice. A measured or simulated discharge for the actual assembly flow can be asserted as
`ipeak_ma`.

### 2. Diode size

Each diode conducts the whole peak current in its own polarity: the P+/N-well diode for a positive zap, the
N+/P-well diode for a negative one. Its anode perimeter is

$$P = \max\left(I_\text{peak} / j_\text{it2},\ 4w\right)$$

where `j_it2` is the failure current per µm of anode perimeter. The default is 16.7 mA/µm, the lower bound from
Chatty et al., IEEE IRPS 2005 (DOI 10.1109/RELPHY.2005.1493070): a 90 nm P+/N-well ESD diode with a 300 µm anode
perimeter has a 100 ns TLP failure current "greater than 5 A". It is labelled a default assumption and is a
user setting.

The same value is used for CDM. This is conservative. In the adiabatic Wunsch–Bell regime, heat from a planar
source diffuses as √t, so the failure power density scales as t^-1/2: a 1 ns CDM pulse would allow up to
√(100/1) = 10× the 100 ns current, and a diode a tenth the size. The sensitivity line brackets this.

**Layout (FreePDK45 rules).** The anode is a stripe of minimum contacted active,
w = max(ACTIVE.1 90 nm, CONTACT.1 65 nm + 2 × CONTACT.4 5 nm) = 90 nm. It sits between well-tap stripes of
the same width at ACTIVE.2 80 nm spacing. Both long edges face a tap, so per diode:

- junction area = w P / 2
- footprint = (w + s + w + s) P / 2 = 0.17 µm² per µm of perimeter

Well rings and the wiring bus are not counted, so the footprint is a lower bound. The pad's ESD footprint (both
diodes) is added to the I/O cell at that pad. Bond-type links take lane area = max(pitch², cell), so a cell
larger than the bond site lowers the bandwidth density.

### 3. Junction capacitance from the device card

The diodes are the card's own drain junctions (BSIM4): bottom `cjd, mjd, pbd` and STI sidewall
`cjswd, mjswd, pbswd`. Source parameters are used when the drain ones are absent; a card with neither
raises, and `c_esd_ff` can then be asserted. For a junction component with zero-bias capacitance C₀, grading m
and built-in potential φ, the depletion charge at reverse bias V is

$$Q(V) = \frac{C_0\,\varphi}{1-m}\left[\left(1 + \frac{V}{\varphi}\right)^{1-m} - 1\right].$$

When the pad swings 0 → Vdd, the N+/P-well diode's reverse bias goes 0 → Vdd and the P+/N-well diode's goes
Vdd → 0. The driver therefore moves Q(Vdd) through each diode per transition, and the supply energy of the
transition is exactly Vdd·Q(Vdd). The capacitance that gives the right switching energy is the charge-equivalent
one:

$$C_\text{eff} = Q(V_{dd}) / V_{dd}\quad\text{per diode},\qquad C_\text{ESD} = C_\text{eff,N} + C_\text{eff,P}\ \text{per pad}.$$

**Hand case: 5 V CDM, default 45 nm technology, Vdd = 1.1 V.**

- I = 76 mA, so P = 76 / 16.7 = 4.56 µm and A = 0.09 × 4.56 / 2 = 0.205 µm².
- The FreePDK45 card gives cj = 5×10⁻⁴ F/m², mj = 0.5, φ = 1 V, cjsw = 5×10⁻¹⁰ F/m, mjsw = 0.33, φsw = 1 V.
- Bottom: C₀ = 0.103 fF. Swing factor for m = 0.5: 2(√2.1 − 1)/1.1 = 0.817.
- Sidewall: C₀ = 2.28 fF. Swing factor for m = 0.33: (2.1^0.67 − 1)/(0.67 × 1.1) = 0.874.
- Per diode: 0.084 + 1.992 = 2.076 fF. Per pad: **4.15 fF**.

That is 0.055 fF/mA and, by footprint, 0.020 µm²/mA. JEP196 Sec. 1.3 quotes about 0.1 fF/mA and
0.05 to 0.1 µm²/mA for a FinFET dual diode. The capacitance agrees in order of magnitude. The footprint is 2.5
to 5× smaller because rings and bus are not counted, so the bandwidth-density effects below are understated.

**Limit of the card.** The FreePDK45 junction values are the BSIM4 defaults (BSIM4.3.0 manual, Appendix A:
CJS 5.0e-4 F/m², MJS 0.5, PBS 1.0 V, CJSWS 5.0e-10 F/m, MJSWS 0.33, PBSWS 1.0 V). They are not a characterized
junction. For Chatty's measured 90 nm diode (330 µm², 300 µm perimeter, 125 fF), the same formula at zero bias
gives 315 fF, about 2.5× more. The derived C_ESD is therefore likely high for a real process. The sensitivity line
(×0.5, ×2) and the `c_esd_ff` assertion carry this.

### 4. The link

The ESD capacitance sits on both pads of the channel:

- bond channels (`hybrid_bond_3d`, `microbump_3d`, `serdes`): the near pad after the landing stub and the far
  pad;
- `interposer_25d`: the die side of each end microbump.

The link capacitance is therefore C_link = C_pad/bond (FasterCap) + 2 C_ESD + C_trace (RDL), and the
reported ESD share is 2 C_ESD / C_link with quiet neighbours. Sizing, delay, energy and the max-transition rule
then run unchanged. The link is re-sized with the ESD load at the same objective as without it (minimum energy
that meets the clock), so both arms are sized fairly.

## Results (45 nm, Vdd 1.1 V, 1.8 GHz clock, activity 0.5)

`python -m noblewoods.derivations.esd_links --spice` regenerates `data/derivations/esd_links.json`.

- **pJ/bit** is `energy_pj_per_bit` at the meet-clock sizing.
- **Max rate** is the delay-optimal lane's channel rate.
- **Driver area** is the TX taper plus driver.

| link | ESD target | C_ESD per pad (fF) | ESD share of C_link | pJ/bit | × none | max rate (Gb/s) | driver area (µm²) | lane area (µm²) |
|---|---|---|---|---|---|---|---|---|
| hybrid_bond_3d 4 µm | none | 0 | 0% | 0.00283 | 1.00 | 16.4 | 0.532 | 16 |
| hybrid_bond_3d 4 µm | CDM 3 V | 2.49 | 75% | 0.00477 | 1.68 | 15.4 | 0.532 | 16 |
| hybrid_bond_3d 4 µm | CDM 5 V | 4.15 | 83% | 0.00611 | 2.16 | 15.0 | 0.561 | 16 |
| hybrid_bond_3d 4 µm | CDM 30 V | 24.9 | 97% | 0.0213 | 7.50 | 12.6 | 0.898 | 16 |
| hybrid_bond_3d 4 µm | CDM 250 V | 208 | 100% | 0.141 | 49.7 | 10.2 | 1.93 | 79.5 |
| hybrid_bond_3d 4 µm | HBM 2 kV | 72.8 | 99% | 0.0536 | 18.9 | 11.2 | 1.36 | 28.6 |
| microbump_3d 50 µm | none | 0 | 0% | 0.00544 | 1.00 | 15.2 | 0.532 | 2500 |
| microbump_3d 50 µm | CDM 5 V | 4.15 | 50% | 0.00868 | 1.60 | 14.3 | 0.630 | 2500 |
| microbump_3d 50 µm | CDM 30 V | 24.9 | 86% | 0.0236 | 4.33 | 12.4 | 0.915 | 2500 |
| microbump_3d 50 µm | CDM 250 V | 208 | 98% | 0.143 | 26.3 | 10.2 | 1.94 | 2500 |
| microbump_3d 50 µm | HBM 2 kV | 72.8 | 95% | 0.0557 | 10.3 | 11.2 | 1.38 | 2500 |
| interposer_25d 4 mm | none | 0 | 0% | 0.207 | 1.00 | 9.20 | 1.90 | 2500 |
| interposer_25d 4 mm | CDM 5 V | 4.15 | 1% | 0.210 | 1.01 | 9.18 | 1.90 | 2500 |
| interposer_25d 4 mm | CDM 30 V | 24.9 | 7% | 0.223 | 1.08 | 9.10 | 1.93 | 2500 |
| interposer_25d 4 mm | CDM 250 V | 208 | 40% | 0.340 | 1.64 | 8.47 | 3.63 | 2500 |
| interposer_25d 4 mm | HBM 2 kV | 72.8 | 19% | 0.253 | 1.22 | 8.91 | 2.00 | 2500 |
| serdes 4:1, 4 µm | none | 0 | 0% | 0.117 | 1.00 | 16.4 | 0.532 | 36.7 |
| serdes 4:1, 4 µm | CDM 5 V | 4.15 | 83% | 0.120 | 1.03 | 15.0 | 0.561 | 38.3 |
| serdes 4:1, 4 µm | CDM 30 V | 24.9 | 97% | 0.135 | 1.16 | 12.6 | 0.898 | 46.4 |
| serdes 4:1, 4 µm | CDM 250 V | 208 | 100% | 0.258 | 2.21 | 10.2 | 3.55 | 117 |
| serdes 4:1, 4 µm | HBM 2 kV | 72.8 | 99% | 0.167 | 1.44 | 11.2 | 1.36 | 64.7 |

What the table shows:

- **Bond-type links.** Their own capacitance is a few fF, so even the lowest roadmap CDM target makes the ESD
  most of the link capacitance.
- **Interposer.** A 4 mm RDL line is about 600 fF, so its energy barely moves until package-pin CDM levels.
- **SerDes.** The serializer's flops dominate its energy, so ESD adds little to its pJ/bit. It still costs the
  same channel rate and I/O-cell area as the bond it uses.

## Does a hybrid bond need ESD?

After bonding, a die-to-die pad is no longer reachable from outside the package. JEP196 (p. 11) presumes the
interface "no longer exposed to an ESD risk" once wafers or dies are bonded. HBM, which models a person touching
a packaged pin, does not apply to it. Only charged-device discharges during handling up to the bond do.

JEP196 §7.3 recommends trial targets by assembly flow.

- **Wafer-on-wafer** "may not require additional ESD protection" when a process assessment (ANSI/ESD SP17.1)
  shows no discharge risk.
- **Chip-on-wafer** can use the 30 V CDM recommendation for lower-density interfaces. The roadmap includes
  5 V and 3 V targets for high-density interfaces under the applicable process controls.

The same link at each choice gives:

| pitch | scenario | C_ESD per pad (fF) | ESD share | pJ/bit | × none | max rate (Gb/s) | lane area (µm²) | Tb/s/mm² at 1.8 Gb/s | × none |
|---|---|---|---|---|---|---|---|---|---|
| 1 µm | none (WoW, assessed) | 0 | 0% | 0.00269 | 1.00 | 16.6 | 1.00 | 1800 | 1.00 |
| 1 µm | CDM 3 V | 2.49 | 80% | 0.00458 | 1.70 | 15.5 | 1.46 | 1230 | 0.68 |
| 1 µm | CDM 5 V | 4.15 | 87% | 0.00593 | 2.20 | 15.0 | 2.10 | 859 | 0.48 |
| 1 µm | CDM 30 V trial | 24.9 | 98% | 0.0211 | 7.84 | 12.6 | 10.2 | 176 | 0.10 |
| 1 µm | HBM 2 kV (as a pin) | 72.8 | 99% | 0.0534 | 19.9 | 11.2 | 28.6 | 63 | 0.04 |
| 2 µm | CDM 5 V | 4.15 | 86% | 0.00598 | 2.19 | 15.0 | 4.00 | 450 | 1.00 |
| 2 µm | CDM 30 V | 24.9 | 97% | 0.0211 | 7.73 | 12.6 | 10.2 | 176 | 0.39 |
| 4 µm | CDM 5 V | 4.15 | 83% | 0.00611 | 2.16 | 15.0 | 16.0 | 112 | 1.00 |
| 4 µm | CDM 30 V | 24.9 | 97% | 0.0213 | 7.50 | 12.6 | 16.0 | 112 | 1.00 |
| 10 µm | CDM 5 V | 4.15 | 77% | 0.00645 | 2.08 | 14.9 | 100 | 18 | 1.00 |
| 10 µm | CDM 30 V | 24.9 | 95% | 0.0215 | 6.96 | 12.5 | 100 | 18 | 1.00 |

What this means for a hybrid bond:

- **Energy.** The ESD term dominates at every pitch and target. Even 3 V CDM multiplies the bond's energy per
  bit by 1.7, 5 V by about 2.2, and the 30 V CoW minimum by about 7 to 8. Protection sized as an external pin
  would cost about 19×.
- **Maximum rate.** It falls 6 % (3 V), 9 % (5 V) and 24 % (30 V) from the unprotected bond's 16.6 Gb/s.
- **Bandwidth density.** The ESD footprint competes with the bond site only at fine pitch, and the footprint
  here is a lower bound. At 1 µm pitch the bond keeps 68 % of its density at 3 V, 48 % at 5 V and 10 % at 30 V.
  At 2 µm, 5 V costs nothing but 30 V keeps 39 %. From 4 µm up, area is not the limit.

Modelling choice:

- `hybrid_bond_3d` keeps no ESD by default. That is the wafer-on-wafer case with an assessed process, and the
  default results stay as they are.
- A chip-on-wafer flow sets `esd: {model: cdm, target_v: 30}`, or 5 V or 3 V with the controlled-process
  qualification JEP196 requires.
- HBM is never the right target for a bonded die-to-die pad.

The same reasoning covers `microbump_3d` and the die-to-die end of `serdes`. For `interposer_25d`, the ESD is a
small share of a long line's capacitance.

## Check against ngspice

`spice_check` in `noblewoods/derivations/esd_links.py` simulates the diodes as the card's own BSIM4 drain
junctions: an off NMOS and an off PMOS with the derived `ad`/`pd`. The junctions are nonlinear and
bias-dependent, and nothing in the derivation is fitted to these runs. Both checks use targets the study does not
use (10 V CDM and 1.5 kV HBM; a 45 µm microbump).

**Junction charge.** The pad is ramped 0 → Vdd from an ideal source, and the charge it delivers is integrated.
The same bench with zero junction geometry is subtracted, which removes the off devices' gate overlap and gate
edge. With ngspice-47:

| target | P (µm) | closed form (fF) | ngspice (fF) | error | spread over ramps 10/100/1000 ps × windows +200/+1000 ps |
|---|---|---|---|---|---|
| CDM 10 V | 9.12 | 8.304 | 8.225 | +1.0 % | 4×10⁻⁶ |
| HBM 1.5 kV | 60.0 | 54.63 | 54.55 | +0.14 % | 1×10⁻⁶ |

The constant 0.08 fF offset is BSIM4 removing the 0.09 µm gate edge from `pd`.

**Link.** A `microbump_3d` link at 45 µm pitch with 10 V CDM was sized analytically with the linear C_eff ESD
term (driver size 1.64), then simulated with the nonlinear junctions on both pads instead. Delay is the
50 %–50 % crossing from the source input to the receiver output.

| | analytical | ngspice | error |
|---|---|---|---|
| delay (ps) | 29.44 | 29.72 | −0.9 % |
| energy per toggle (pJ) | 0.02327 | 0.02177 | +6.9 % |
| same link without ESD, energy | 0.01055 | 0.00976 | +8.1 % |
| ESD increment of energy | 0.01272 | 0.01201 | +5.9 % |

Changing the bench clock (data hold window) from 1.8 to 1.2 GHz changes the measured delay by 0 and the energy
by 0.04 %. The ESD term adds no error beyond the link model's own +8 % energy error.

## Scope

- **Primary diodes only.** There is no secondary clamp or series resistor at the receiver, and no rail clamp or
  its supply-network path.
- **Not applied to the HBM interface split or a C4/package channel.**
- **Footprint.** It is a lower bound (no rings, no bus).
- **Capacitance.** The junction values are the card's, which are BSIM4 defaults; see the limit above.
