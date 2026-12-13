# Miller factor of measured link data

Replaces, opt-in, the constant `link_defaults.miller = 1.0` of `silicon/presets/*.yaml` ("quiet or uncorrelated
neighbours"), which `silicon.links` applies to the coupling capacitance of every derived link for both its
switching energy and the delay its drivers are sized to. Code: `noblewoods/derivations/link_coupling.py`; data:
`data/derivations/link_coupling.json` (from `link_coupling_raw.json` and `link_coupling_spice.json`).

## 1. Energy of a coupled bus

Lanes $i$ with ground capacitance $C_g$ and coupling $C_{ij}$ to lane $j$ (capacitance matrix
$C_T$: $C_{T,ii} = C_g + \sum_j C_{ij}$, $C_{T,ij} = -C_{ij}$). Between two beats lane $i$ moves by
$d_i V$, $d_i = b_i(t{+}1) - b_i(t) \in \{-1, 0, +1\}$. The supply delivers
$E = V^2\, b(t{+}1)^\top C_T\, d$ (Sotiriadis & Chandrakasan, IEEE TCAD 2002, eq. for the transition energy;
`workloads.weight_stats.compute_ct_transition_energy`). Over a stream the change of stored energy is bounded, so the
mean supply energy equals the mean dissipated energy

$$E = \tfrac{V^2}{2}\Big[\sum_i C_g d_i^2 + \sum_{i<j} C_{ij} (d_i - d_j)^2\Big].$$

Per pair $(d_i - d_j)^2$ is 0 when neither or both toggle the same way, 1 when exactly one toggles, 4 when they
toggle in opposite directions.

`silicon.links` charges each toggle $\tfrac{V^2}{2}(C_g + m\,C_c)$ with $C_c = \sum_j C_{ij}$ (both neighbours):
for quiet neighbours ($m = 1$) that is $\tfrac{V^2}{2}\sum_{i<j} C_{ij}(d_i^2 + d_j^2)$ for the coupling part.
Equating the two over the stream gives the **energy Miller factor**

$$m_E = \frac{\sum_{i<j} C_{ij}\, E[(d_i - d_j)^2]}{\sum_{i<j} C_{ij}\, E[d_i^2 + d_j^2]}
      = \frac{P_\text{one} + 4P_\text{opp}}{P_\text{one} + 2P_\text{same} + 2P_\text{opp}}$$

(the second form for equal $C_{ij}$), where $P_\text{one}$, $P_\text{same}$, $P_\text{opp}$ are the probabilities that a
coupled pair has exactly one toggling lane, both toggling the same way, both toggling opposite ways: the **joint
switching distribution**. The energy per bit slot is then
$\alpha\,\tfrac{V^2}{2}(C_g + m_E C_c)$ with $\alpha$ the measured toggle probability, i.e. the evaluator's
`fixed + activity x switching` with the switching energy taken at $m_E$.

Check, independent random bits: $P(\text{toggle}) = 1/2$ per lane, independent, so $P_\text{one} = 1/2$; both toggle
with probability $1/4$, and then same or opposite with probability $1/2$ each (the directions are set by the two
independent current values): $P_\text{same} = P_\text{opp} = 1/8$. $m_E = (1/2 + 1/2)/(1/2 + 1/4 + 1/4) = 1$: the
preset's constant is exactly the random-data value, so the measured factor of real data differs from it only by the
correlation between neighbouring lanes. Hand cases: all lanes switching together give $m_E = 0$; alternating lanes
switching against each other give $m_E = 2$ (tests/test_derivations_link_coupling.py).

## 2. Delay

During a victim's transition its coupling capacitance to neighbour $j$ is charged through $V(1 - d_i d_j)$:
0 (same direction), 1 (quiet), 2 (opposite). The Elmore delay of the line is that of a ground capacitance
$C_g + m_D C_c$ with

$$m_D = \frac{\sum_j C_{ij}(1 - d_i d_j)}{\sum_j C_{ij}}$$

per victim transition (equal edge rates and aligned edges, the usual first-order treatment; the bound $m \in [0, 2]$
is exact for aligned edges). Unlike $m_E$ this is a distribution, and a synchronous link has to deliver *every* lane
of *every* beat within the cycle, so the factor it must be sized to is the **worst** $m_D$ the data can produce,
not its mean. The module reports, over the measured streams: the mean of $m_D$, its worst observed value, and the
$99.9$th percentile of (a) single victim transitions and (b) the per-beat worst lane (what one clock cycle must
cover). For uncoded data any victim can see both neighbours switch against it, so the worst case is 2 unless a code
or a shield forbids that pattern; the measurement says whether real data ever does it.

## 3. Lane arrangement and packing

Streams are those of `noblewoods.derivations.link_activity` (Qwen3-0.6B at its pinned revision; weights in
`ws_tile` order quantized to int8 / fp8_e4m3 / bf16, and mxfp8 / nvfp4 row-major with in-band block scales), on the
same lane widths: `hbm_phy` 1024, `sram_bus_25d` 4096, `sram_bus_2d` 8192 lanes side by side on a **line**
($C_{ij}$ = one adjacent-wire coupling), and `sram_bus_3d` 32768 lanes on a **grid** of hybrid bonds, 64 per row
(one 64-bit bank word per row), with 4 axial and 4 diagonal neighbours whose capacitances come from the tech's
bond model (`45nm_freepdk45_vtl` hybrid_bond_3d at 4 um). Two word packings: `word_contiguous` (bit $b$ of word
$j$ on lane $j\,w + b$, the packing link_activity measures) and `bit_plane_msb_grouped` (all words' bit $b$ side by
side). The evaluator uses `word_contiguous`, so its $(\alpha, m_E)$ pair comes from one stream.

KV-cache and activation streams come from one prefill forward pass per link_activity text (prose and code, 512
tokens each) through the same checkpoint on CPU (bf16 weights and activations, eager attention):

* **kv_cache**: a decode step's cache read of every 9th layer (0, 9, 18, 27), head-major, all of K (post-norm,
  post-RoPE) then all of V, `[kv_head, token, head_dim]`;
* **activation**: one token's linear-layer inputs and outputs (`attn_in, q, k, v, o_in, o_out, mlp_in, down_in,
  down_out`) layer after layer, for 4 tokens per text after the first quarter (the attention-sink rows).

They are encoded at the same five formats (int8 / fp8_e4m3 scaled per row of the last axis, i.e. per token or per
(head, token); mxfp8 / nvfp4 with in-band block scales along that axis) on the same links, packings and first 256
beats. Only the toggle and coupling statistics are kept, with the model, tokenizer and text hashes and the library
versions: `data/derivations/link_coupling_runtime.json` (`python -m noblewoods.derivations.link_coupling capture
--model-dir DIR --arrays WORK`, then `runtime --arrays WORK` and `publish`; the captured arrays are working files).

Rule 3: every cell is reported beside a random-bit control of the same lanes and beats (i.i.d. uniform bits), and
the real-minus-control difference is published.

## 4. Use in the evaluator (opt-in)

`silicon.links` now reports, for every analytical link, `coupling_pj_per_toggle`
$= \partial(\text{switching}) / \partial m = \tfrac{1}{2} C_c V^2$ ($\tfrac{1}{2} C_c V V_\text{swing}$ for the
low-swing StrongARM line), the Miller factor it was characterized at (`miller`) and its lane arrangement
(`coupling_topology`: line for wires and interposer traces, grid for bonds). With
`options.link_miller: derived` (or a mapping `{tensor | "cls:<class>": m or {line: m, grid: m}}`) the evaluator
charges each tensor's bits at the factor of its own stream class and format (weight, kv_cache or activation; a
link carrying KV-cache reads is charged the KV factor, one carrying activations the activation factor, one carrying
weights the weight factor; unmeasured classes such as recurrent state stay at the link's own factor)

$$\text{fixed} + \alpha\,[\text{switching} + (m_E - m_\text{link})\,\text{coupling}]$$

on memory-path links that state this energy split directly. For memory-path links priced from a single analytical
lane recipe, the evaluator repeats the circuit sizing at the declared clock target for each measured factor, then
prices the tensor with that circuit's switching energy. The report includes repeater sizing and achieved lane
rate for each such tensor. A sizing that cannot sustain the installed per-lane rate makes the design infeasible.
Placed branches and package collectives use their installed endpoint models.

For delay, `derive: {miller_delay: m}` sets the capacitive load used for timing and sizing. It defaults to the
energy Miller factor. Setting `miller_delay: 2` uses the worst case of uncoded data for timing even when the
workload's energy Miller factor differs.

What the model leaves out: the short-circuit (crowbar) excess depends on edge rates and is kept at the sizing's
Miller factor; edges are assumed aligned (skew between neighbours lowers the worst case below 2); the codec of a
coding scheme is not priced.

## 5. SPICE check (ngspice, FreePDK45 VTL card)

`spice_bus_check`: three parallel M6 wires 1 mm long (10 pi sections each, R, $C_g$, $C_c$ per um from the tech's
layer, i.e. the FasterCap-extracted NanGate45 metal), each driven by an 8x NanGate45 INV_X1 from the card and
loaded by a 1x inverter on a separate supply, driven by recorded bits (an ideal PWL on the driver gate, edge
$t_\text{edge}$, one bit per $t_\text{bit}$). Three simulations of the same stimulus: coupled, $C_c$ moved to ground
(quiet-neighbour model, $m = 1$) and no $C_c$. The coupling energy SPICE gives is $V\,(Q_\text{coupled} -
Q_\text{none})$, the quiet model's $V\,(Q_\text{grounded} - Q_\text{none})$, their ratio SPICE's $m_E$. Compared with
§1 on the same bits; nothing is fitted (rule 2). Stimulus: 200 beats of lanes 5-7 (bits 5-7 of one int8 word) of
the Qwen3-0.6B layer-0 q_proj stream on the 1024-lane link, and a random-bit control. Window: supply charge from
$t = 0$ to the end of the last bit plus a tail; there is no strobe. Sensitivity (rule 1): bit period 1 -> 2 ns,
edge 30 -> 60 ps, tail 1 -> 3 ns, each varied alone. Results: §6.

## 6. Results

Measured on Qwen3-0.6B (revision c1899de2, sha256 f47f7117...): the 7 projections of layers 0, 9, 18, 27 and the
LM head, first 256 beats of each tensor's link_activity slab, on all four link widths (mxfp8 / nvfp4 on layers 0, 9,
18, 27; Bus-Invert on layer 0). Values are means over tensors and the links of each arrangement; delay values are the
worst over them. Full table: `data/derivations/link_coupling.json` (`detail`).

Energy Miller factor, `word_contiguous` (the evaluator's values), real vs random-bit control:

| Weights | line real | line random | grid real | grid random | range over tensors and links (line) |
| --- | ---: | ---: | ---: | ---: | --- |
| int8 | 0.811 | 1.000 | 0.928 | 1.000 | 0.689 - 0.867 |
| fp8_e4m3 | 1.088 | 1.000 | 1.036 | 1.000 | 1.081 - 1.094 |
| bf16 | 1.037 | 1.001 | 1.016 | 1.000 | 1.015 - 1.058 |
| mxfp8 | 1.074 | 1.000 | 1.028 | 1.000 | 1.066 - 1.080 |
| nvfp4 | 1.040 | 0.999 | 1.025 | 1.000 | 1.020 - 1.064 |

int8 lanes of one word switch together (sign extension of small two's-complement weights: joint same 0.19 vs 0.125
random, opposite 0.095), so the coupling energy is 19 % below the random-data value; the float formats switch
mantissa and exponent bits against each other slightly more than random (fp8: opposite 0.112). With
`bit_plane_msb_grouped` packing a lane's neighbours carry the same bit of other words and every format is within
0.007 of 1. The mean delay factor equals $m_E$ (same counting; only edge lanes differ).

KV-cache reads and decode activations (§3; prose and code texts, KV of layers 0, 9, 18, 27 and 4 tokens per
text; `data/derivations/link_coupling_runtime.json`), `word_contiguous`, each beside its own random-bit control:

| Stream | Format | line real | line random | grid real | grid random | range over streams and links (line) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| kv_cache | int8 | 0.601 | 1.000 | 0.886 | 1.000 | 0.304 - 0.797 |
| kv_cache | fp8_e4m3 | 1.067 | 1.000 | 1.029 | 1.000 | 1.015 - 1.088 |
| kv_cache | bf16 | 0.904 | 1.002 | 0.951 | 1.000 | 0.840 - 0.982 |
| kv_cache | mxfp8 | 1.057 | 1.000 | 1.025 | 1.000 | 1.036 - 1.067 |
| kv_cache | nvfp4 | 0.945 | 0.998 | 1.037 | 1.000 | 0.865 - 1.005 |
| activation | int8 | 0.619 | 1.000 | 0.824 | 1.000 | 0.565 - 0.660 |
| activation | fp8_e4m3 | 1.082 | 1.000 | 1.018 | 1.000 | 1.078 - 1.085 |
| activation | bf16 | 1.038 | 1.002 | 0.946 | 1.000 | 1.028 - 1.045 |
| activation | mxfp8 | 1.074 | 1.000 | 1.023 | 1.000 | 1.068 - 1.081 |
| activation | nvfp4 | 1.009 | 0.998 | 1.005 | 1.000 | 1.003 - 1.019 |

Per-row int8 scaling of KV and activations leaves most words small against the row maximum, so their sign-extension
bits switch together even more than in weights (KV int8 0.60 on the line against 0.81 for weights); bf16 KV is
also below the control (0.90), bf16 activations slightly above it as for weights. The fp8 and mxfp8 streams sit
above 1 in every class. With `bit_plane_msb_grouped` packing every KV and activation cell is
within 0.06 of 1 (nvfp4 KV 0.947 is the farthest).

Delay: in every stream class (weights, KV cache, activations), format, packing and arrangement the worst victim transition is 2.0 and the 99.9th percentile of the
per-beat worst lane is 2.0 (on the line the 99.9th percentile of single victim transitions is also 2.0; on the grid
1.87 for weights, 1.82 - 1.88 for KV and activations). Real data does not avoid the both-neighbours-opposite pattern, so a synchronous link carrying it closes
timing only at `miller_delay: 2`, as for random data; the current default of 1 is the mean, not the bound.

SPICE (ngspice-47, FreePDK45 VTL, §5), base stimulus: real int8 lanes $m_E$ 0.5893 (SPICE) vs
0.5875 (derived), coupling energy 7.738 vs 7.832 pJ (-1.2 %); random control 0.9271 vs 0.9256, 12.806 vs 12.983 pJ
(-1.4 %). Varying the bit period (1 -> 2 ns) moves $m_E$ by +0.0005, the edge (30 -> 60 ps) by +0.002 (the absolute
coupling energy by -2.3 %: slower edges overlap the neighbours' transitions less), the tail (1 -> 3 ns) by 0.
