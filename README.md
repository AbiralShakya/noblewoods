# How to Wire Your Model (`noblewoods`)

> **Circuit-calibrated 2D on-chip interconnect vs. 3D hybrid-bonded SRAM-on-logic simulator — bridging 45nm SPICE physics to modern LLM rooflines (*Inkling 2 Mini* & *Qwen4-35B-A3B*).**

In [*How to Scale Your Model*](https://jax-ml.github.io/scaling-book/), hardware bandwidth $W$ and compute $C_{\text{peak}}$ are black-box datasheet constants, and wire energy is ignored. **This project builds the silicon prequel:** deriving $W(M, p, V_{\text{DD}})$, $E_{\text{bit}}(M, p, V_{\text{DD}}, \alpha)$, and dual ridge points ($B_{\text{crit}}^{\text{time}}$ vs. $B_{\text{crit}}^{\text{energy}}$) from 45nm BSIM4 SPICE + layout constraints, then mapping modern inference architectures directly onto the resulting silicon frontier.

---

## Architecture of the Stack

```text
silicon/
  tech_45nm.py       # Calibrated 45nm BSIM4 constants, M4/M6/M8 RC stack, literature hybrid-bond sensitivity bands
  analytical.py      # Closed-form Elmore, Bakoglu optimal repeaters (l_opt, k_opt), logical effort, Vdd E-D scaling
  spice_gen.py       # Dual-backend netlist emitter: ngspice (open BSIM4 45nm) + Cadence Spectre (.scs) export
  spice_runner.py    # Automated transient runner & waveform parser (delay, 0->1->0 cycle & random-bit energy)
arch/
  tile.py            # 45nm 256x256 MAC + banked SRAM tile under iso-capacity, iso-footprint, and Vdd scaling
workloads/
  weight_stats.py    # Bit-switching alpha_01 & 1D vs 2D 3x3 neighbor coupling for NVFP4, MXFP8, INT8, BF16 (+ bus-invert)
  models.py          # Exact operator graphs for Dense-3B, Inkling-2-Mini (looped 3x MoE), and Qwen4-35B-A3B (DeltaNet+QSA+MoE)
  roofline_bridge.py # Dual-roofline solver (B_crit^time vs B_crit^energy), optimal Vdd_link*(B), and energy breakdown
scripts/
  run_day1.py        # End-to-end ngspice sweeps, Spectre export, model evaluation, and 5 publication figures
tests/
  test_silicon_and_models.py  # Unittest verification: SPICE vs analytical accuracy, coupling order, pitch wall, model invariants
```

---

## Quickstart (100% Reproducible Locally)

**Prerequisites:** Python `>=3.10` (`numpy`, `matplotlib`) and `ngspice` (`brew install ngspice` on macOS).

```bash
python3 scripts/run_day1.py
python3 -m unittest discover -s tests -v
```

This runs live `ngspice` 45nm BSIM4 transient simulations, exports matching Cadence Spectre `.scs` decks into `cadence_decks/`, evaluates **Dense-3B**, **Inkling 2 Mini**, and **Qwen4-35B-A3B**, and saves `results/day1_summary.json` plus `results/fig1..fig5.png`.

---

## Two-Tier Validation (Open `ngspice` + Private Cadence PEX)

Because university/foundry 45nm PDKs cannot be redistributed publicly, the repository ships an open 45nm BSIM4 (`ngspice`) model calibrated to the same FO4/RC physics, alongside `.scs` exports in `cadence_decks/` for Cadence Spectre + Virtuoso DRC/LVS/PEX signoff.
