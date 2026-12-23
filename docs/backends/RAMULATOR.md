# Offline DRAM comparison: Ramulator 2.1 (+ Ayna, DRAMPower)

> This page records how the tables were made. The scripts it names under `physical/ramulator/`,
> `validation/memory/` and `third_party/ramulator/`, and `tests/test_backend_ramulator.py`, are not part of this repository. The results ship as package data, so a VLSR run does not need them.

The Ramulator utilities reproduce offline experiments at their recorded device and simulator settings.
For design evaluation, the `fields` backend uses declared memory organization, command timing, and
separately stated energy. A design selects a qualified device profile or receives conditional timing
budgets. Archived device currents, benchmark anchors, and table interpolations are comparison evidence.

## What the tools do

| Tool | Pinned | Role |
|---|---|---|
| [Ramulator 2.1](https://github.com/CMU-SAFARI/ramulator2) | `7bead6cb7c4b03e095c6d4769ae3181a8e0bf6da` (2026-11-03; after tag v2.1.0, which predates the Ayna integration and the JESD timing hardening) | Cycle-level DRAM device + memory controller (JEDEC organization/timing presets, FR-FCFS, refresh managers, address mappers). Every simulated fraction. |
| Ayna (in Ramulator 2.1, controller plugin) | port of [CMU-SAFARI/HBM-Power](https://github.com/CMU-SAFARI/HBM-Power) `318d3d1` | HBM power model (DRAMPower derivative) built from 36 measured HBM2 chips; its authors validated HBM3E rails against measured H200 power (Olgun et al., MICRO 2026, arXiv:2610.14244). Energy for `hbm3`/`hbm3e`/`hbm2`/`hbm2e`. |
| [DRAMPower](https://github.com/tukl-msd/DRAMPower) | v6.3.1, `1e92c59a82e5f8d4a48d9759b5427d58f44e6a15` | IDD-based energy from the controller's issued-command trace (Ramulator `CmdTraceRecorder` -> DRAMPower CLI CSV). Energy for `ddr5`, `lpddr5x`. |

Ramulator 2.1 integrates a power model (Ayna) for HBM2/HBM3/HBM4 only; DDR and LPDDR use DRAMPower.

## Install

```bash
# For HBM4 settings outside the stored table (memory.hbm.pin_rate_gbps, stack_dice, die_gibit): git, cmake, a C++20 compiler, Python 3.10+
sh physical/ramulator/install.sh          # -> ~/.local/share/vlsr/ramulator2

# Record of the original run for the other standards, not a command to copy: that installer is not in this repository.
third_party/ramulator/install.sh          # -> third_party/ramulator/_install (gitignored)
VLSR_RAMULATOR_HOME=/opt/nw-ram PYTHON=/usr/bin/python3 third_party/ramulator/install.sh
```

Ubuntu 24.04 (x86_64, g++ 13.3, CMake 3.28, Python 3.12, 4 cores): 2 min 25 s into an empty prefix on
this machine (apt packages were already present, so apt time is not included). The script checks out
the pinned commits, builds Ramulator's library and Python bindings (codegen + clang-format, upstream's
flow; it fails if the build leaves the pinned checkout modified), builds the DRAMPower CLI, smoke-tests
both, and writes `_install/INSTALLED.json`. Ramulator's CMake fetches `yaml-cpp-0.9.0`, `fmt 10.2.1`,
`nanobind v2.4.0` at those tags. Versions are also in `third_party/ramulator/versions.json`.

Dependencies: `numpy`, `pyyaml` (already project deps); apt `git cmake ninja-build g++ clang-format
python3-dev`. The Python bindings are built for one interpreter (`PYTHON`); `physical/ramulator/sweep.py`
and `access_profile(..., run=True)` must run under it. Ramulator's own self-tests (below) also need
`pytest` and `matplotlib` (its `requirements-dev.txt`; the latency-throughput suite draws plots).

**Package data**: the cached tables live in `vlsr/backends/ramulator_data/` and are read with
`importlib.resources`. For wheels, `pyproject.toml` needs `"backends/ramulator_data/**/*.json"` added to
`[tool.setuptools.package-data] vlsr` (not added here: pyproject is outside this stream's files).

## How we drive it

`physical/ramulator/sweep.py` (one run per standard x pattern; writes `ramulator_data/<std>.json`):

| table | Ramulator DRAM / org / timing | controller, refresh | energy |
|---|---|---|---|
| `hbm3` (also serves `hbm3e`) | HBM3 / `HBM3_16Gb_8hi` / `HBM3_6400Mbps` | HBM34, per-bank (`HBM34PerBankRefresh`) | Ayna with the currents and data-pattern coefficients of Ayna's H200 validation (`devices/ayna_hbm3e_6400_h200_validated.json`) as `ayna_power()` overrides |
| `hbm2` | HBM2 / `HBM2_8Gb` / `HBM2_2400Mbps` | HBM12, per-bank | Ayna HBM2 currents (measured at 1200 MT/s) moved to 2400 MT/s with Ayna's data-rate lines |
| `hbm2e` | as `hbm2`, re-timed to 3200 MT/s | HBM12, per-bank | as `hbm2`, at 3200 MT/s |
| `ddr5` | DDR5 / `DDR5_16Gb_x8` / `DDR5_6400B` (32-bit sub-channel, 4 x8 devices) | GenericDDR, all-bank (Ramulator 2.1 has no DDR5 same-bank refresh manager) | DRAMPower, Micron 16Gb die-D x8 DDR5-6400 datasheet maximum currents |
| `lpddr5` | LPDDR5 / `LPDDR5_8Gb_x16` / `LPDDR5_6400` | LPDDR5, per-bank | none (no public LPDDR5-6400 IDD table found) |
| `lpddr5x` | as `lpddr5`, re-timed to 8533 MT/s | LPDDR5, per-bank | DRAMPower, Micron Y52Q LPDDR5X-8533 datasheet maximum currents |

Status of the timing: Ramulator labels the HBM3 and HBM2 core timings "Ramulator Guesstimate" (JEDEC
leaves speed-bin core timings to vendors); DDR5 and LPDDR5 presets cite JESD79-5C / JESD209-5C.
*Re-timing* (`hbm2e`, `lpddr5x`; no tool bins) holds every analog timing in ns at the exact clock
periods (`n_new = ceil(n_old x new_rate / old_rate)`, so LPDDR5X nCWL = 12) and lets the tool recompute
its derived timings from its ns tables; a derived timing the tool cannot resolve at the new rate (HBM2
nRTW) keeps its ns value. Recorded per table in `retime_overrides`.

*HBM2 rate lines* (`ayna_overrides()` in the sweep): Ayna's form from `power/hbm/rate_scaling.h`:
standby, read and write currents proportional to data rate; activate and refresh increments along its
fitted relative slopes (9.03e-5 and 6.75e-5 per MT/s about 6400 MT/s), from the 1200 MT/s anchor.

Controller (every main run; recorded in each file): FR-FCFS, open row, `MOP4CLXOR` mapper, cache-line
channel interleave, **128-entry** read and write buffers, write drain at 80 %/20 %, per-bank refresh where
Ramulator has it. Ramulator's own defaults (32 entries, all-bank refresh) are its most pessimistic corner
and are kept as a sensitivity run, with the 128-entry/all-bank, 32-entry/per-bank and `RoBaRaCoCh`-mapper
variants (`ramulator_data/sensitivity/`). Frontend `LoadStoreTrace` ticked 4x per memory clock per
channel. One channel per run (HBM: one channel = 2 pseudo-channels), 200 000 transaction-sized requests,
seed 1.

Patterns (`physical/ramulator/patterns.py`): `stream_read` (weights); `stream_rw` with read fraction
0.5/0.75/0.9 (two sequential streams in separate halves of the address space, interleaved request by
request: KV append, state update, copy); `gather` of 64 B ... 16 KB rows at random row-aligned addresses
(embeddings, MoE experts, top-k KV blocks; a row smaller than a burst moves a whole burst); `mixed`
(half weight stream, half 256 B or 4 KB gather, 10 % writes).

Metrics: fraction = bytes moved / (time x peak), time from the controller's own tick (Ramulator's HBM3
controller ticks on both clock edges; the sweep reads the tick back from the tool's throughput
statistic). Peak = interface width x data rate. **Incremental energy** =
(E_run - E_refresh_in_run - P_precharged_standby x T) / bits; **idle power** (`leakage_w`) = precharged
standby + refresh with no requests (Ayna closed form; DRAMPower run of REFab every tREFI). Refresh energy
therefore sits only in idle power, whatever the refresh mode of the run (Ayna does not charge per-bank
refresh at all; it is counted in `unmodelled_commands`).

## Results (one channel, main controller)

Each cell: *simulated* fraction of peak / incremental pJ per bit moved (idle excluded; HBM includes DRAM-side I/O, DDR5/LPDDR5X are core only). HBM3/HBM3E fractions used by the backend are these times the H200 anchor (see below). Regenerate with `python validation/memory/summarize.py`; per-point details (row hits, activates, energy by component, command counts, energy with idle) are in `vlsr/backends/ramulator_data/<std>.json`.

| pattern | hbm3 | hbm2 | hbm2e | ddr5 | lpddr5 | lpddr5x |
|---|---|---|---|---|---|---|
| stream read | 0.99 / 4.48 | 1.00 / 5.04 | 1.00 / 5.04 | 0.92 / 4.47 | 0.97 / - | 0.97 / 3.30 |
| stream r/w 50% reads | 0.74 / 5.63 | 0.78 / 5.60 | 0.71 / 5.63 | 0.81 / 5.77 | 0.82 / - | 0.78 / 3.13 |
| stream r/w 75% reads | 0.83 / 5.24 | 0.86 / 5.39 | 0.79 / 5.48 | 0.86 / 5.12 | 0.89 / - | 0.86 / 3.21 |
| stream r/w 90% reads | 0.92 / 4.79 | 0.94 / 5.18 | 0.90 / 5.22 | 0.89 / 4.74 | 0.94 / - | 0.92 / 3.26 |
| gather 64 B rows | 0.31 / 10.88 | 0.33 / 9.27 | 0.25 / 9.83 | 0.91 / 6.32 | 0.46 / - | 0.32 / 5.40 |
| gather 128 B rows | 0.31 / 10.88 | 0.33 / 9.27 | 0.25 / 9.83 | 0.91 / 6.32 | 0.46 / - | 0.32 / 5.41 |
| gather 256 B rows | 0.61 / 7.62 | 0.65 / 7.06 | 0.49 / 7.34 | 0.91 / 6.32 | 0.74 / - | 0.56 / 4.15 |
| gather 512 B rows | 0.83 / 6.31 | 0.99 / 6.21 | 0.91 / 6.19 | 0.91 / 6.43 | 0.91 / - | 0.88 / 3.61 |
| gather 1024 B rows | 0.83 / 6.31 | 0.98 / 6.21 | 0.91 / 6.19 | 0.91 / 6.14 | 0.91 / - | 0.89 / 3.60 |
| gather 2048 B rows | 0.86 / 6.28 | 0.97 / 6.21 | 0.92 / 6.18 | 0.91 / 6.19 | 0.93 / - | 0.90 / 3.58 |
| gather 4096 B rows | 0.90 / 6.26 | 0.99 / 6.18 | 0.94 / 6.17 | 0.91 / 6.33 | 0.96 / - | 0.94 / 3.55 |
| gather 8192 B rows | 0.98 / 6.03 | 1.00 / 5.99 | 1.00 / 6.11 | 0.91 / 6.44 | 0.97 / - | 0.96 / 3.32 |
| gather 16384 B rows | 0.99 / 5.13 | 1.00 / 5.44 | 1.00 / 5.49 | 0.91 / 5.31 | 0.97 / - | 0.96 / 3.32 |
| mixed 256 B, 90% reads | 0.72 / 6.87 | 0.84 / 6.36 | 0.67 / 6.54 | 0.90 / 6.35 | 0.82 / - | 0.72 / 3.73 |
| mixed 4096 B, 90% reads | 0.85 / 6.13 | 0.93 / 6.05 | 0.87 / 6.06 | 0.90 / 6.19 | 0.93 / - | 0.90 / 3.48 |

| standard | peak per channel | burst | idle W per channel | refresh | energy scope |
|---|---|---|---|---|---|
| hbm3 | 51.20 GB/s | 32 B | 0.329 | HBM34PerBankRefresh | HBM device: core (VDD) + DRAM-side read I/O (VDDQ share of reads), Ayna |
| hbm2 | 38.40 GB/s | 32 B | 0.073 | HBMPerBankRefresh | HBM device: core (VDD) + DRAM-side read I/O (VDDQ share of reads), Ayna |
| hbm2e | 51.20 GB/s | 32 B | 0.093 | HBMPerBankRefresh | HBM device: core (VDD) + DRAM-side read I/O (VDDQ share of reads), Ayna |
| ddr5 | 25.60 GB/s | 64 B | 0.389 | AllBank | DRAM core only (DRAMPower core energy); DRAM I/O (VDDQ) excluded |
| lpddr5 | 12.80 GB/s | 32 B | - | PerBank | not computed: none: no public LPDDR5-6400 IDD table found; use lpddr5x for energy |
| lpddr5x | 17.07 GB/s | 32 B | 0.039 | PerBank | DRAM core only (DRAMPower core energy); DRAM I/O (VDDQ) excluded |

## How fractions are produced

- **HBM3/HBM3E are anchored to measurement**: STREAM read 0.942 and copy 0.829 of H200's 4.8 TB/s
  (mean of 3 GPUs, and GPU 1 for copy; Ayna artifact data in `ramulator_data/h200_hbm3e_measured.json`).
  Ramulator provides ratios only: gather(row)/stream at the same read fraction, and the read-fraction
  trend between the two measured ends. `simulated_fraction` in `access_profile` is Ramulator's own number.
- Other standards use the simulated fractions directly.
- **Interpolation**: rows between grid sizes are interpolated in log2(row), read fractions linearly
  (stream_read is the rf = 1 end); the result carries `interpolation` with the bracketing points and a
  leave-one-out error estimate (each interior grid point predicted from its neighbours, which are twice
  as far apart as in a real lookup). Outside the grid (rows < 64 B or > 16 KB, rf < 0.5, other `mixed`
  points) it raises; `run=True` simulates.
- **Channel rule**: tables are per channel. A row of R bytes over a controller that interleaves channels
  every G bytes puts min(R, G) bytes in one channel; `emit_memory_level` and `access_efficiency` look up
  that chunk (`channel_chunk_bytes`), floored at the 64 B grid minimum, which is then an upper bound and
  says so in `assumptions`. With Ramulator's own 32 B interleave the 4-channel run matches the
  single-channel run at R/4 (validation below), so HBM3 x 6 stacks at 256 B rows uses the 64 B entry
  (<= 0.31 simulated), not the 256 B one.
- **MOP4CLXOR**: the mapper XORs the column into the bank bits, so consecutive bursts of a row land in
  different banks: rows <= 128 B pay one activate per burst and 512 B ... 8 KB rows about one per 4 bursts
  (0.25 activates per read).

## What the energy includes

- **HBM (Ayna)**: the HBM device, core plus the DRAM-side read I/O share (uniform-random data):
  `io_included = True`, so a link derived for the level must exclude the DRAM-side driver.
- **DDR5 / LPDDR5X (DRAMPower)**: DRAM core only (VDD+VPP; VDD1+VDD2H+VDD2L): `io_included = False`, the
  link must carry the DRAM I/O. The vendors say their VDDQ currents cannot be used for I/O energy: Micron
  DDR5 core data sheet p. 448, "IDDQ values cannot be directly used to calculate IO power of the DDR5
  SDRAM"; Micron Y52Q, "IDD4RQ value is reference only. Typical value. Output load = 5pF".
- Datasheet IDDs are maximum limits (worst-case PVT). Totals computed from them bound the model's current
  draw, but incremental and activate energies are **differences of maxima** and are neither upper nor
  lower bounds.
- **DDR5 rho**: DRAMPower's default bank-wise factor (`factRho = 1`) gives negative activate energy for this
  part (IDD0 53 mA < IDD3N 92 mA). We use `factRho = 0` (background linear in open banks from IDD2N, "All
  banks closed", to IDD3N, "All banks open"); only `factRho <= 0.063` keeps the activate energy
  non-negative, and the activate energy rests on IDD0 - IDD2N = 4 mA. Sensitivity in the validation table.
- Every DRAMPower result is checked: the per-component sum equals the CLI's `TotalEnergy` minus its
  interface energy; unit tests check DDR5 and LPDDR5X read energy against the closed forms.

## 3D-stacked DRAM over logic (hybrid bonded)

Ramulator has no such standard. `sedram_level(paper, capacity_bytes, ...)` scales one published SeDRAM
data point; Gb is binary (2^30 bits), as DRAM densities are:

| paper | published | for 8 GB | old tier (12 TB/s per 8 GB) is |
|---|---|---|---|
| Bai et al., IEDM 2020 | "34GB/s/1Gb 0.88pJ/b Logic-to-Memory Interface" | 2.03 TB/s | 5.9x too high |
| Jiang et al., IEEE SSC-L 2022 | "48-Gb [...] SeDRAM [...] 1596-GB/s" (49152 wide-IO) | 1.98 TB/s | 6.1x too high |
| Wang et al., VLSI 2023 | "2048 I/O of 541 Mbps per Gbit, achieving a bandwidth of 135 GBps and power efficiency of 0.66 pJ/bit" | 8.05 TB/s | 1.5x too high |

The level's bandwidth is the paper's density x capacity (valid only if the density holds at that capacity;
the largest demonstrated SeDRAM is 48 Gb). The papers' pJ/bit is interface energy: it belongs to the 3D
link (`silicon/links`), so the level has `io_included = False` and keeps the papers' numbers in
`SEDRAM_PAPERS` as a cross-check for the link model. The array-side energy (LPDDR5X core incremental),
idle power (LPDDR5X idle per Gbit x capacity) and efficiencies (LPDDR5-6400 runs) are stand-ins, each
listed in `assumptions`; that a slower, wider interface over the same banks can only raise the fraction
is argued, not shown.

## Validation

`python validation/memory/validate.py` (offline; writes `validation/memory/validation.json`):

| check | reference | ours | error |
|---|---|---|---|
| peak hbm3 (stack at 6.4 Gb/s) | 819.0 GB/s | 819.2 GB/s | +0.02% |
| peak lpddr5x (x16 channel at 9600 Mb/s (checks width x rate)) | 19.2 GB/s | 19.2 GB/s | +0.00% |
| no run exceeds peak (all standards) | <= 1.0 | max 0.9999 | ok |
| HBM3 4 channels, stream_read  vs stream_read | 0.993 | 0.992 | -0.1% |
| HBM3 4 channels, gather 64 vs gather 64 B (single channel) | 0.311 | 0.308 | -1.0% |
| HBM3 4 channels, gather 256 vs gather 64 B (single channel) | 0.311 | 0.311 | +0.0% |
| HBM3 4 channels, gather 4096 vs gather 1024 B (single channel) | 0.833 | 0.823 | -1.1% |
| H200 STREAM read, fraction of peak | 0.942 measured | 0.993 sim (128-entry, per-bank refresh); 0.819 sim (tool default) | used as anchor |
| H200 copy, fraction of peak | 0.829 measured | 0.743 sim (main); 0.306 sim (tool default) | used as anchor |
| H200 read power at 4520 GB/s | 248.2 W | 193.5 W (our stream, 0.044 ACT/read) | -22.1% |
| same, at Ayna's 4 reads per activate | 248.2 W | 243.3 W | -2.0% |
| H200 idle power | 38.4 W | 31.6 W | -17.8% |
| H200 incremental energy | 5.80 pJ/b | 4.48 (our stream) / 5.85 (4 reads/ACT) pJ/b | -22.8% / +0.9% |
| DDR5 stream_read : rho 0 -> 0.063, incremental pJ/b | 4.474 | 4.395 | -1.8% |
| DDR5 gather 64: rho 0 -> 0.063, incremental pJ/b | 6.318 | 5.601 | -11.3% |
| DDR5 gather 4096: rho 0 -> 0.063, incremental pJ/b | 6.329 | 5.680 | -10.3% |
| 3D DRAM bandwidth for 8 GB (binary Gbit), bai_iedm2020 | 2.03 TB/s | old tier 12 TB/s | old is 5.92x |
| 3D DRAM bandwidth for 8 GB (binary Gbit), jiang_sscl2022 | 1.98 TB/s | old tier 12 TB/s | old is 6.05x |
| 3D DRAM bandwidth for 8 GB (binary Gbit), wang_vlsi2023 | 8.05 TB/s | old tier 12 TB/s | old is 1.49x |

| standard | variant | pattern | main fraction | variant fraction |
|---|---|---|---|---|
| hbm3 | tooldefault | stream_read | 0.993 | 0.819 |
| hbm3 | tooldefault | stream_rw rf 0.5 | 0.743 | 0.306 |
| hbm3 | tooldefault | gather 64 B | 0.311 | 0.296 |
| hbm3 | tooldefault | gather 256 B | 0.607 | 0.468 |
| hbm3 | tooldefault | gather 4096 B | 0.895 | 0.553 |
| hbm3 | allbank | stream_read | 0.993 | 0.891 |
| hbm3 | allbank | stream_rw rf 0.5 | 0.743 | 0.667 |
| hbm3 | allbank | gather 64 B | 0.311 | 0.293 |
| hbm3 | allbank | gather 256 B | 0.607 | 0.581 |
| hbm3 | allbank | gather 4096 B | 0.895 | 0.824 |
| hbm3 | buf32 | stream_read | 0.993 | 0.875 |
| hbm3 | buf32 | stream_rw rf 0.5 | 0.743 | 0.292 |
| hbm3 | buf32 | gather 64 B | 0.311 | 0.308 |
| hbm3 | buf32 | gather 256 B | 0.607 | 0.436 |
| hbm3 | buf32 | gather 4096 B | 0.895 | 0.500 |
| hbm3 | robaracoch | stream_read | 0.993 | 0.802 |
| hbm3 | robaracoch | stream_rw rf 0.5 | 0.743 | 0.493 |
| hbm3 | robaracoch | gather 64 B | 0.311 | 0.602 |
| hbm3 | robaracoch | gather 256 B | 0.607 | 0.825 |
| hbm3 | robaracoch | gather 4096 B | 0.895 | 0.744 |
| ddr5 | tooldefault | stream_read | 0.915 | 0.913 |
| ddr5 | tooldefault | stream_rw rf 0.5 | 0.806 | 0.660 |
| ddr5 | tooldefault | gather 64 B | 0.906 | 0.899 |
| ddr5 | tooldefault | gather 256 B | 0.907 | 0.882 |
| ddr5 | tooldefault | gather 4096 B | 0.910 | 0.896 |
| ddr5 | allbank | stream_read | 0.915 | 0.915 |
| ddr5 | allbank | stream_rw rf 0.5 | 0.806 | 0.806 |
| ddr5 | allbank | gather 64 B | 0.906 | 0.906 |
| ddr5 | allbank | gather 256 B | 0.907 | 0.907 |
| ddr5 | allbank | gather 4096 B | 0.910 | 0.910 |
| ddr5 | buf32 | stream_read | 0.915 | 0.913 |
| ddr5 | buf32 | stream_rw rf 0.5 | 0.806 | 0.660 |
| ddr5 | buf32 | gather 64 B | 0.906 | 0.899 |
| ddr5 | buf32 | gather 256 B | 0.907 | 0.882 |
| ddr5 | buf32 | gather 4096 B | 0.910 | 0.896 |
| ddr5 | robaracoch | stream_read | 0.915 | 0.915 |
| ddr5 | robaracoch | stream_rw rf 0.5 | 0.806 | 0.603 |
| ddr5 | robaracoch | gather 64 B | 0.906 | 0.906 |
| ddr5 | robaracoch | gather 256 B | 0.907 | 0.908 |
| ddr5 | robaracoch | gather 4096 B | 0.910 | 0.903 |
| lpddr5x | tooldefault | stream_read | 0.965 | 0.889 |
| lpddr5x | tooldefault | stream_rw rf 0.5 | 0.778 | 0.452 |
| lpddr5x | tooldefault | gather 64 B | 0.322 | 0.309 |
| lpddr5x | tooldefault | gather 256 B | 0.561 | 0.508 |
| lpddr5x | tooldefault | gather 4096 B | 0.937 | 0.884 |
| lpddr5x | allbank | stream_read | 0.965 | 0.902 |
| lpddr5x | allbank | stream_rw rf 0.5 | 0.778 | 0.721 |
| lpddr5x | allbank | gather 64 B | 0.322 | 0.310 |
| lpddr5x | allbank | gather 256 B | 0.561 | 0.529 |
| lpddr5x | allbank | gather 4096 B | 0.937 | 0.892 |
| lpddr5x | buf32 | stream_read | 0.965 | 0.943 |
| lpddr5x | buf32 | stream_rw rf 0.5 | 0.778 | 0.475 |
| lpddr5x | buf32 | gather 64 B | 0.322 | 0.314 |
| lpddr5x | buf32 | gather 256 B | 0.561 | 0.528 |
| lpddr5x | buf32 | gather 4096 B | 0.937 | 0.930 |
| lpddr5x | robaracoch | stream_read | 0.965 | 0.988 |
| lpddr5x | robaracoch | stream_rw rf 0.5 | 0.778 | 0.727 |
| lpddr5x | robaracoch | gather 64 B | 0.322 | 0.560 |
| lpddr5x | robaracoch | gather 256 B | 0.561 | 0.964 |
| lpddr5x | robaracoch | gather 4096 B | 0.937 | 0.968 |

| standard | LOO max rel. error, row-size axis (fraction / pJ inc) | read-fraction axis |
|---|---|---|
| hbm3 | 47.6% / 15.0% | 2.8% / 2.6% |
| hbm2 | 49.5% / 11.9% | 2.4% / 1.0% |
| hbm2e | 49.6% / 12.7% | 5.1% / 2.0% |
| ddr5 | 0.1% / 9.6% | 0.1% / 0.1% |
| lpddr5 | 30.0% / - | 0.4% / - |
| lpddr5x | 37.5% / 11.6% | 0.8% / 0.0% |

DDR5 rho 0 -> 0.063 (the whole allowed range): stream_read : incremental -1.8%, with idle -1.2%; gather 64: incremental -11.3%, with idle -8.6%; gather 4096: incremental -10.3%, with idle -7.8%.

The row-size leave-one-out maxima come from the knee between 128 B and 512 B rows (one activate per burst below it, one per 4 bursts above it); `access_profile` reports the leave-one-out error at the two grid points bracketing each lookup (`interpolation.leave_one_out_rel_error.bracket`), e.g. 0.8 % for LPDDR5X rows between 2 KB and 4 KB.

Reading it: the configured peaks reproduce JEDEC's 819 GB/s per HBM3 stack and Micron's 19.2 GB/s per
LPDDR5X x16 channel; no run exceeds peak. The 4-channel HBM3 runs confirm the channel rule. With the
H200-validated currents the predicted H200 idle power is -18 %, and the read power at the measured
4.52 TB/s depends on how often the GPU activates: our MOP4CLXOR stream (mostly row hits) under-predicts,
Ayna's 4-reads-per-activate trace lands close; incremental energy of a streaming kernel is therefore
uncertain by the activation rate of the real controller. Simulated fractions with 128-entry buffers and
per-bank refresh bracket H200's (read 0.993 vs 0.942 measured, copy 0.743 vs 0.829); the tool default is
far lower (0.819, 0.306); that is why HBM3(E) fractions are anchored to the measurement.

Ramulator 2.1's own checks, re-run on the pinned build (8 min): `tests/latency_throughput/test_fast.py`
(unloaded latency against the timing formula, streaming throughput against the theoretical peak) passes
for HBM2, HBM3, DDR5 and LPDDR5, and `tests/power/test_ayna_model.py` (the Ayna port against closed forms)
passes; the Ayna-equivalence tests need Ayna's own runners and were skipped. Command:
`PYTHONPATH=python pytest tests/latency_throughput/test_fast.py tests/power -k "HBM3 or HBM2 or DDR5 or LPDDR5 or power or ayna or Ayna"`
(24 passed, 32 skipped; needs `pytest`, `matplotlib`). We found no published accuracy comparison of
Ramulator 2.x bandwidth against hardware.

Unvalidated: HBM2/HBM2E energy at their rates, DDR5/LPDDR5X energy and idle power (no measurement
compared), all re-timed standards, every 3D-DRAM number.

## How the evaluator should call it

```python
from vlsr.backends import ramulator as ram

# memory-access slot: keyed on level.technology; returns (fraction of peak, INCREMENTAL pJ/bit)
bw_frac, pj = ram.access_efficiency(level, {"kind": "gather", "row_bytes": 256, "channel_interleave_bytes": 256})
bw_frac, pj = ram.access_efficiency(level, {"kind": "stream_rw", "read_fraction": 0.75})

p = ram.access_profile("hbm3e", "gather", row_bytes=3000)          # interpolated, with error estimate and source
p = ram.access_profile("ddr5", "gather", row_bytes=2048, run=True)  # simulate instead of the cache

# presets: MemoryLevel fields
h = ram.emit_memory_level("hbm3e", stacks=6, pin_rate_gbps=6.25, name="hbm", link="hbm_phy", staged_through=["l2"],
                          location="package_25d", stream_read_fraction=1.0, random_row_bytes=256,
                          channel_interleave_bytes=256)
d = ram.emit_memory_level("ddr5", channels=16, name="ddr", link="ddr_phy", staged_through=["llc"],
                          location="off_package", stream_read_fraction=0.75, random_row_bytes=64,
                          channel_interleave_bytes=256)
d3 = ram.sedram_level("bai_iedm2020", 8e9, name="dram3d", link="hybrid_bond", staged_through=["sram"],
                      location="stacked_3d", random_row_bytes=64, stream_read_fraction=1.0, channel_interleave_bytes=64)
ram.compare_old_3d_tier(); ram.dram_core_latency_ns("hbm3")   # DRAM-core-only latency, labelled as such
```

`emit_memory_level` sets `technology`, `io_included` (HBM True, DDR5/LPDDR5X False), `bandwidth` = peak,
`stream_efficiency` and `random_access_efficiency` (both fractions of peak), incremental
`energy_pj_per_bit`, `leakage_w` (idle power of all channels), `latency_ns = None`,
`access_granularity_bytes` (burst), `source` and `assumptions` (controller ranges from the sensitivity runs,
timing basis, current basis, DDR5 rho, idle error). Required inputs: `link`, `staged_through`, `location`,
`stream_read_fraction`, `random_row_bytes`, `channel_interleave_bytes`; `stacks=` for HBM, `channels=` for
DDR5 sub-channels / LPDDR x16 channels; `pin_rate_gbps` for `hbm3e`. The `hbm3e` organization is the
H200-class 24 GB 8-high stack (Micron: "Micron's 24GB 8H HBM3E will be part of NVIDIA H200 Tensor Core
GPUs"); for H200, 4.8 TB/s over 6 x 1024-bit stacks is 6.25 Gb/s per pin.

## Modelled and not modelled

Modelled: JEDEC organization and timing constraints as encoded by Ramulator 2.1, FR-FCFS open-row
scheduling, write draining, per-bank or all-bank refresh, burst granularity, activate/precharge/read/write/
background energy (Ayna, DRAMPower), HBM data-pattern energy at uniform-random data.

Not modelled: the target chip's real controller (address hash, queue depths, refresh policy), RFM, ECC,
temperature-dependent refresh, power-down/self-refresh, DRAM I/O energy for DDR5/LPDDR5X, host PHY
energy, multi-rank DIMMs, HBM4, DDR5 same-bank refresh.

## Files

- `vlsr/backends/ramulator.py`: the backend.
- `vlsr/backends/ramulator_data/`: cached tables with provenance, `sensitivity/` runs, and the H200
  measurements.
- `physical/ramulator/sweep.py`, `patterns.py`: sweep and trace generators; `devices/*.json`: datasheet
  and Ayna currents with sources.
- `validation/memory/`: `validate.py`, `summarize.py`, `validation.json`.
- `third_party/ramulator/`: `install.sh`, `versions.json`.
- `tests/test_backend_ramulator.py`.
