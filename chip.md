---
layout: distill
title: "The Chip"
description: "Deriving memory bandwidth, wire energy, and systolic-array compute ceilings from RC physics, die perimeter geometry, SPICE simulation, and RTL."
date: 2026-12-23
future: true
htmlwidgets: true
hidden: false
permalink: /chip/

section_number: 1

previous_section_url: ..
previous_section_name: "Introduction"

next_section_url: ../model
next_section_name: "The Model"

bibliography: main.bib

authors:
  - name: Abiral Shakya
    url: "https://github.com/AbiralShakya"
    affiliations:
      name: Princeton University
  - name: Akachukwu Egbosimba
    affiliations:
      name: Princeton University

toc:
  - name: From DRAM to a multiplier
  - name: On-die wires
    subsections:
      - name: Wire energy and RC delay
      - name: Repeaters and coupling
      - name: Low-swing signaling
      - name: Die perimeter and bus bandwidth
  - name: Systolic arrays
    subsections:
      - name: Wavefronts and fold overlap
      - name: Weight loading
      - name: Partial sums and array height
      - name: Partial-sum read-back
  - name: Refresh, process corners, and SRAM margins
  - name: Open questions
---

On the toy chip in [Part 0](..), we simply chose $\beta = 4$ bytes per cycle and $\pi = 8$ multipliers. On a real die, both ceilings are fixed by circuit physics, metal geometry, and array timing. In this part we derive $\beta$ and $\pi$ for our reference 45 nm accelerator `nw45_vlsr_realistic`.<d-footnote>An open-kit 45 nm design (FreePDK45 and NanGate45) with eight $64 \times 64$ INT8 ($64 \times 32$ BF16) arrays, $64$ vector banks, and two HBM4 stacks on an $840\text{ mm}^2$ die. Every number here is modeled from layout, SPICE, or RTL; Part 3 tests the same evaluator against real GPUs.</d-footnote>

## From DRAM to a multiplier

A 35-billion-parameter model does not fit on a logic die. Its weights live in **high-bandwidth memory (HBM)**, which stacks DRAM dies beside the compute die on a silicon interposer. To reach a multiplier, each byte crosses five physical boundaries, and each boundary imposes a bandwidth ceiling and an energy cost per bit.

<figure class="fig" data-fig="boundary-chain">
  <div class="fig-stage"></div>
  <figcaption>The five boundaries a weight crosses in <code>nw45_vlsr_realistic</code>, labelled $b_1$ through $b_5$. Rates are chip-wide aggregates; click any boundary to inspect its per-byte energy and evidence class.</figcaption>
</figure>

On a real die, the effective memory bandwidth is limited by the slowest of $b_1, b_2, b_3, b_4$. In `nw45_vlsr_realistic`, two HBM4 stacks provide <span class="c-hbm">$4.10\text{ TB/s}$</span> at the pins ($b_1$), while the on-die metal bus carrying data from the edge controllers to the arrays delivers only <span class="c-bus">$1.13\text{ TB/s}$</span> ($b_3$). To see why nearly three quarters of the HBM pin rate disappears on the die, we start with a single copper wire.

## On-die wires

### Wire energy and RC delay

The controller-to-bank bus on `nw45_vlsr_realistic` uses parallel wires routed on the eighth metal layer (M8), each of length $L = 7.25\text{ mm}$. Field extraction in FasterCap on FreePDK45 gives a series resistance of $r = 187.5\ \Omega/\text{mm}$ and a capacitance of $c = 157\text{ fF/mm}$.

Charging a wire of capacitance $C = cL$ from $0$ to supply voltage $V = 1.1\text{ V}$ draws $C V^2$ of energy from the power rail. Half is stored on the wire and half is dissipated as heat in the pull-up transistor; discharging the wire back to $0$ dissipates the stored $\frac{1}{2} C V^2$ in the pull-down. Each transition therefore spends $\frac{1}{2} c L V^2$ on average. When consecutive bits differ with probability $\alpha = \frac{1}{2}$, the dynamic energy per bit is

$$
\begin{aligned}
e_{\text{wire}} &= \frac{\alpha}{2}\, c L V^2 \\
&= \frac{1}{4} \times 157\ \tfrac{\text{fF}}{\text{mm}} \times 7.25\ \text{mm} \times (1.1\ \text{V})^2 = 0.34\ \text{pJ/bit}.
\end{aligned}
$$

Including the self-capacitance of the driving transistors brings the hand estimate to $0.40\text{ pJ/bit}$, and simulating the extracted wire in ngspice yields $0.44\text{ pJ/bit}$.<d-footnote>The $10\%$ gap between the hand estimate and ngspice comes from short-circuit current, which flows briefly from $V_{DD}$ to ground while an input transition crosses the switching threshold and both transistors conduct. Clocking the bus at twice the array rate with coupled repeaters raises the simulated cost to $0.48\text{ pJ/bit}$.</d-footnote> Wire energy grows linearly with length $L$.

Delay grows much faster. Charge injected at $x = 0$ must fill the near capacitance before pushing through the series resistance to reach downstream segments. Along a distributed RC line, voltage obeys the one-dimensional diffusion equation,

$$\frac{\partial V}{\partial t} = \frac{1}{rc}\,\frac{\partial^2 V}{\partial x^2},$$

with boundary conditions $V(0, t) = V_{DD}$ and $\left.\partial V/\partial x\right\vert_{x=L} = 0$. Doubling $L$ doubles both the charge required and the resistance it flows through, so delay grows as $L^2$. Solving the Fourier series for the time when the far end reaches $\frac{1}{2} V_{DD}$ gives

$$t_{\text{wire}} \approx 0.38\, r c L^2 = 11.2\ \tfrac{\text{ps}}{\text{mm}^2} \cdot L^2.$$

At $L = 7.25\text{ mm}$, bare wire delay is $588\text{ ps}$. Our bus runs at twice the array clock, which gives a typical cycle of $1{,}569\text{ ps}$. Flip-flop setup and clock-to-$Q$ take $282\text{ ps}$, and slow-corner silicon stretches delays by $1.92\times$, leaving a typical-corner wire budget of

$$t_{\text{budget}} = \frac{1{,}569 - 282}{1.92} \approx 670\ \text{ps}.$$

Bare wire delay already uses $88\%$ of that budget before adding the driver resistance, and that assumes neighboring wires stay quiet. When both adjacent wires switch in the opposite direction at the same instant, the voltage across the coupling capacitance changes by $2V$ instead of $V$, doubling the charge that must move (**Miller factor** $M = 2$).

### Repeaters and coupling

Breaking a wire of length $L$ into $m$ equal segments of length $L/m$ separated by inverting amplifiers (**repeaters**) shrinks each segment's RC delay by $1/m^2$. Summing over $m$ segments divides total wire delay by $m$ at the cost of $m$ repeater gate delays $t_{\text{rep}}$,

$$t_{\text{total}}(m) = \frac{0.38\,r c L^2}{m} + m\,t_{\text{rep}}.$$

{% exercise %}
Treat $m$ as continuous and differentiate $t_{\text{total}}(m)$ to find the optimal repeater spacing $\ell^\star = L / m^\star$ and minimum delay per millimeter. Then find the longest unrepeated quiet M8 wire ($11.2\text{ ps/mm}^2$) that fits within $670\text{ ps}$.
{% solution %}
Setting $\frac{d}{dm}\!\left(0.38\,rcL^2 m^{-1} + m\,t_{\text{rep}}\right) = 0$ gives $-0.38\,rcL^2/m^2 + t_{\text{rep}} = 0$, so

$$m^\star = L\sqrt{\frac{0.38\,rc}{t_{\text{rep}}}}, \qquad \ell^\star = \frac{L}{m^\star} = \sqrt{\frac{t_{\text{rep}}}{0.38\,rc}}, \qquad \frac{t_{\text{min}}}{L} = 2\sqrt{0.38\,rc\,t_{\text{rep}}}.$$

Optimal spacing $\ell^\star$ depends only on the wire layer and repeater delay, not on total wire length $L$, and minimum delay is linear in $L$. For an unrepeated quiet wire, $11.2\,L^2 = 670$ gives $L = \sqrt{670/11.2} = 7.73\text{ mm}$, barely longer than our $7.25\text{ mm}$ bus even without driver resistance.
{% endexercise %}

<figure class="fig" data-fig="rc-diffusion">
  <div class="fig-stage"></div>
  <figcaption>Exact Fourier solution of the RC diffusion equation on our M8 wire. Add repeaters to reduce the $L^2$ delay, then switch neighbors from quiet ($M=1$) to opposite-switching ($M=2$) to see coupling capacitance exceed the timing budget.</figcaption>
</figure>

Our initial `nw45_vlsr_realistic` bus placed size-4 repeaters every $2\text{ mm}$, which closed at $544\text{ ps}$ typical with quiet neighbors in ngspice. Turning on opposite-switching neighbors ($M=2$) at the slow corner pushed delay to $1{,}465\text{–}1{,}581\text{ ps}$ against the $1{,}287\text{ ps}$ slow-corner window. Upsizing to size-6 repeaters (`bus_repeaters: coupled`) lowered slow-corner delay to $1{,}093\text{–}1{,}178\text{ ps}$ while adding $4.6\%$ to bus energy ($0.2\text{ mJ/token}$ at $16$ users).

### Low-swing signaling

In $e_{\text{wire}} = \frac{\alpha}{2} c L V^2$, floorplan geometry sets $L$ and metal pitch sets $c$, leaving voltage $V$ as the remaining lever. A full-swing wire swings from $0$ to $1.1\text{ V}$ so a standard inverter can receive it. If instead the driver charges the wire by only $V_{\text{sw}} = 0.3\text{ V}$ above a reference and a clocked **StrongARM comparator** amplifies that small difference at the far end, the wire moves a fraction $V_{\text{sw}}/V$ of the charge. Drawn from the same supply $V$, wire energy scales linearly with $V_{\text{sw}}$ plus the receiver's clock energy,

$$e_{\text{low}} = \frac{\alpha}{2}\, c L V V_{\text{sw}} + \underbrace{e_{\text{cmp}}}_{\text{every cycle}}.$$

A static inverter draws dynamic energy only when a bit changes, whereas a clocked comparator precharges and resolves every cycle whether the bit toggled or not. Low swing therefore reduces total energy only when a wire is both long enough for $\frac{\alpha}{2} c L V (V - V_{\text{sw}})$ to exceed $e_{\text{cmp}}$ and busy enough that $\alpha$ amortizes the receiver.

<figure class="fig" data-fig="lowswing">
  <div class="fig-stage"></div>
  <figcaption>Full-swing repeated M8 wire compared with a low-swing wire and StrongARM comparator, both simulated in ngspice on FreePDK45. Reduce $\alpha$ or shorten $L$ to see the comparator's fixed energy overtake the wire savings.</figcaption>
</figure>

Low-swing signaling is unavoidable in several parts of a chip. A minimum-sized 6T SRAM cell cannot pull a bitline shared by $512$ cells through a full volt in one clock, so a sense amplifier resolves the bit after roughly $0.1\text{ V}$. A 1T1C DRAM cell shares charge onto a much larger bitline and produces only tens of millivolts by conservation of charge. Samsung's HBM4 drives $2{,}048$ data pins per stack from a $0.4\text{ V}$ I/O supply while the DRAM core runs at $1.05\text{ V}$<d-cite key="joo2026hbm4"></d-cite>, and Mensink et al. measured $28\text{ fJ/(bit}\cdot\text{mm)}$ over a $10\text{ mm}$ wire in 90 nm<d-cite key="mensink2010"></d-cite>, compared with $59\text{ fJ/(bit}\cdot\text{mm)}$ for our full-swing 45 nm bus.

For our $7.25\text{ mm}$ on-die bus at $\alpha = 0.5$, ngspice confirms that $0.3\text{ V}$ low swing halves wire energy and leaves $85\text{ mV}$ of eye margin at the slow corner, clearing random Pelgrom mismatch across $27{,}168$ comparators.<d-footnote>Random threshold mismatch scales as $\sigma_{\text{os}} \propto 1/\sqrt{WL}$. Avoiding failures across $N = 27{,}168$ comparators requires roughly $4.6\sigma$ of margin. Because FreePDK45 does not publish a foundry mismatch constant $A_{VT}$, a $1.5\times$ larger real mismatch would require wider comparators or higher $V_{\text{sw}}$.</d-footnote> Even so, `nw45_vlsr_realistic` stays full-swing. A $0.3\text{ V}$ wire cannot survive full-swing capacitive crosstalk without grounded shield wires next to every signal line. Those shields take half the tracks across the die edge, halving bus bandwidth and slowing a decode step by $1.0\%$. Meanwhile, the on-die bus accounts for only $2.1\%$ of total token energy (Qwen3-8B, $16$ users, $4{,}096$ context), so halving bus energy saves only $1.0\%$ overall. Trading $1\%$ of speed and adding analog offset risk to save $1\%$ of energy is not worthwhile.

### Die perimeter and bus bandwidth

Both HBM4 stacks sit along one $29.0\text{ mm}$ edge of our $840\text{ mm}^2$ die. Two metal layers cross that edge perpendicularly, M8 at $0.8\ \mu\text{m}$ pitch and M10 at $1.6\ \mu\text{m}$ pitch. Reserving half of each layer for power rails and control leaves

$$N_{\text{wires}} = \frac{1}{2} \times 29{,}000\ \mu\text{m} \left(\frac{1}{0.8\ \mu\text{m}} + \frac{1}{1.6\ \mu\text{m}}\right) \approx 27{,}200\ \text{wires}.$$

Our bus routes $27{,}168$ wires.<d-footnote>Our original specification (`nw45_vlsr`) checked only wire area against die area and accepted $51{,}232$ wires at $4.08\text{ TB/s}$. Laid side by side, those wires needed $41\text{ mm}$ along a $29\text{ mm}$ edge. Enforcing the edge crossing (`bus_cross_section: m8_m10`) was one of the largest corrections in VLSR.</d-footnote> At the slow-corner bus clock of $332\text{ MHz}$ ($1{,}569\text{ ps} \times 1.92 = 3{,}012\text{ ps}$), the bus sustains

$$BW_{\text{bus}} = \frac{27{,}168 \times 332\text{ MHz}}{8\ \text{bits/byte}} = 1.13\ \text{TB/s}.$$

Multipliers scale with die area ($L^2$), whereas wires crossing an edge scale with perimeter ($L$). Doubling the side length of a square die quadruples the area available for arithmetic while only doubling the edge available to feed it, which is why bandwidth tends to run out before compute on large dies.

Distance shapes energy in the same way. Adding the per-byte transfer costs across HBM4 ($21.0\text{ pJ/B}$), the interposer ($2.0\text{ pJ/B}$), the memory controller, and the $7.25\text{ mm}$ on-die bus ($3.8\text{ pJ/B}$) gives roughly $34\text{ pJ}$ to deliver one byte from DRAM to an array.<d-footnote>Even inside local SRAM beside the arrays ($0.220\text{ pJ/bit}$), the OpenRAM 6T bitcell array accounts for only $0.121\text{ pJ/bit}$; the remaining $0.099\text{ pJ/bit}$ ($45\%$) is spent in the H-tree wires linking sub-banks to the array edge.</d-footnote> Multiplying that byte in a laid-out NanGate45 INT8 MAC costs $2.3\text{ pJ}$ including its clock. For a single user, each weight is used once, so delivering a byte takes roughly $15\times$ as much energy as multiplying with it. Arithmetic energy matches delivery energy only when a weight is reused about $34 / 2.3 \approx 15$ times.

## Systolic arrays

### Wavefronts and fold overlap

We now turn to the compute ceiling $\pi$. Our chip arranges $32{,}768$ INT8 multiply-accumulate cells into **weight-stationary systolic arrays** modeled after Gemmini. An array of $R$ rows and $C$ columns holds a block of weights inside local cell registers. Activations enter from the left and step one column east per cycle, while partial sums flow south down each column and accumulate one product per row.

An activation reaches column $c$ exactly $c$ cycles after entering column $0$, and a partial sum reaches row $r$ exactly $h r$ cycles after leaving row $0$, where $h$ is the pipeline depth per row ($h = 1$ cycle in INT8, $h = 3$ cycles for a three-stage BF16 multiply-adder). Inputs therefore enter as a slanted diagonal wavefront. After the final activation enters cell $(0, 0)$, the last partial sum exits the bottom-right corner after

$$t_{\text{drain}} = h R + C - 2\ \text{cycles}.$$

For a $64 \times 64$ INT8 array, $t_{\text{drain}} = 126$ cycles. In its $64 \times 32$ BF16 mode, $t_{\text{drain}} = 3(64) + 32 - 2 = 222$ cycles ($224$ with output registers). During decoding, a weight block often serves only $1$ to $16$ tokens. Draining the array between every $16$-cycle block would leave the multipliers idle $90\%$ of the time, slowing Qwen3-8B decode ($16$ users) by $10\times$. Each cell therefore carries a shadow weight register that loads the next block while the active register multiplies the current one, and a swap bit rides along the activation diagonal.

### Weight loading

How quickly can those shadow registers be refilled? The simplest loader broadcasts one row of weights across all $C$ columns in a single cycle. Our original `nw45_vlsr` assumed this circuit at $r = 32$ rows per cycle, refilling a $64$-row array in $2$ cycles.

Tracing the registers cycle by cycle exposes a collision. Because the active wavefront is slanted, column $0$ finishes row $0$ and swaps to the shadow register $C - 1$ cycles before column $C - 1$ finishes the same row. If the loader broadcasts the next tile's row $0$ across all $C$ columns as soon as column $0$ is ready, it overwrites the shadow register in columns $1, \dots, C - 1$ before those columns have swapped.

<figure class="fig" data-fig="wavefront">
  <div class="fig-stage"></div>
  <figcaption>A $4 \times 4$ weight-stationary systolic array running a $2$-token tile followed immediately by the next weight block. Switch between broadcast loading (where simultaneous row writes collide with the diagonal wavefront) and a skewed delay triangle (which trails the diagonal without conflict).</figcaption>
</figure>

To prevent corruption, a broadcast loader must wait until column $C - 1$ has swapped and finish writing before column $0$ swaps again. Cycle-accurate verification (`weight_load_sim.py`) gives the minimum collision-free tile spacing when broadcasting $r$ rows per cycle,

$$\Delta t_{\text{broadcast}} \ge C + h(r - 1)\ \text{cycles}.$$

At $r = 32$ rows per cycle, $\Delta t_{\text{broadcast}}$ is $95$ cycles in INT8 and $125$ cycles in BF16. Writing more rows per cycle actually worsens the spacing. Enforcing this true hardware spacing on the original `nw45_vlsr` dropped Qwen4-35B-A3B decode from $624$ to $94\text{ tok/s}$.

Two circuits avoid the collision. First, a triangle of delay registers at the top of the array (`weight_load: skewed`) delays column $c$ by $c$ cycles so weight writes slant along the activation diagonal. Across eight arrays at $16$ rows/cycle, those flip-flops consume $46\text{ mm}^2$. Inside our $840\text{ mm}^2$ die alongside the HBM stream buffer, the fastest skewed loader that fits is $r = 8$ rows/cycle on eight $64 \times 64$ arrays (refilling in $64/8 = 8$ cycles), or $r = 16$ rows/cycle on four $128 \times 64$ arrays (also $8$ cycles). Second, replacing scalar systolic cells with $8 \times 8$ dot-product tiles (`weight_load: dot_tiles`) absorbs $64$ weights at once and lowers per-cell flip-flops from $144$ to $23$ ($57\%$ smaller cell area), though its internal weight wiring has not yet been routed. Our reference chip `nw45_vlsr_realistic` uses the fully priced skewed loader at $r = 8$.

### Partial sums and array height

With $P = 32{,}768$ INT8 multipliers fixed by area, how should we choose the array height $R$ and width $C$? When a matrix reduction dimension $K$ exceeds $R$, each column sums $R$ products per pass and repeats across $K/R$ folds. Between folds, each column reads its $4$-byte running partial sum from local SRAM and writes the updated $4$-byte sum back, creating $8$ bytes of SRAM traffic per $R$ multiplications. Running all $32{,}768$ cells every cycle demands $8 \times 32{,}768 / R$ bytes per cycle from local SRAM. Once local SRAM is clocked synchronously with the array (`sram_clock: array`, removing an unpriced $500\text{ MHz}$ clock crossing), its ports provide $2{,}048\text{ B/cycle}$. Keeping SRAM off the critical path requires

$$\frac{8 \times 32{,}768}{R} \le 2{,}048 \implies R \ge 128\ \text{rows}.$$

Combining compute, weight refill, and partial-sum traffic for a weight block serving $n$ tokens gives the time the block occupies an array,

$$t_{\text{block}} = \max\!\left(n,\; \frac{R}{r},\; \frac{128\,n}{R}\right)\ \text{cycles},$$

of which $n$ cycles perform arithmetic.

<figure class="fig" data-fig="array-shape">
  <div class="fig-stage"></div>
  <figcaption>Active multiplier fraction $n / t_{\text{block}}$ as a function of array height $R$. Compare dense layers ($n = 16$, where $R \ge 128$ removes the SRAM ceiling) with single-token MoE experts ($n = 1$, where the $R/r$ reload floor caps occupancy at $12.5\%$).</figcaption>
</figure>

Height $R$ and loader width $r$ must change together. Doubling $R$ from $64$ to $128$ while holding $r = 8$ doubles reload time from $8$ to $16$ cycles, cutting single-token expert throughput in half and lowering Qwen4-35B-A3B from $314$ to $252\text{ tok/s}$. Because four $128 \times 64$ arrays need half as many skew triangles as eight $64 \times 64$ arrays, $r = 16$ rows/cycle fits on the die, keeping reload time at $8$ cycles while halving partial-sum SRAM traffic.

| Array shape ($R \times C$) | Arrays | Loader ($r$) | 1 user | 16 users | 64 users |
| :--- | ---: | ---: | ---: | ---: | ---: |
| $32 \times 32$ | 32 | 8 | 101 | 247 | 270 |
| $64 \times 32$ | 16 | 8 | 105 | 309 | 382 |
| $64 \times 64$ (`nw45_vlsr_realistic`) | 8 | 8 | 119 | 314 | 383 |
| **$128 \times 64$** (`nw45_vlsr_realistic_128`) | **4** | **16** | **124** | **361** | **462** |
| $256 \times 128$ | 1 | 16 | 65 | 244 | 346 |

*Simulated Qwen4-35B-A3B decode throughput (tokens/s, $4{,}096$ context, $25^\circ\text{C}$) at constant $32{,}768$ INT8 multipliers.* As predicted, $128 \times 64$ leads at every batch size ($+15\%$ at $16$ users, $+21\%$ at $64$ users). At $256 \times 128$, throughput drops because of the $16$-cycle reload floor and tile padding whenever a matrix dimension is not a multiple of $256$ or $128$.

{% exercise %}
Standard integer systolic arrays accumulate INT8 products in 32-bit registers. If inputs and weights are clipped to $[-127, +127]$ ($\lvert a \rvert \le A, \lvert w \rvert \le B$), what is the smallest signed width $W$ that can never overflow over a sum of $K$ products? Evaluate $W$ inside a $64$-row column ($K = 64$) and in accumulator SRAM ($K = 4{,}096$).
{% solution %}
The largest magnitude occurs when every product hits its bound with the same sign, giving $K A B$. A signed two's-complement register of $W$ bits holds values up to $2^{W-1} - 1$, so overflow is impossible whenever $2^{W-1} - 1 \ge K A B$, or

$$W = \lfloor \log_2(K A B) \rfloor + 2.$$

With $A = B = 127$ and $K = 64$, $64 \times 127^2 = 1{,}032{,}256 < 2^{20}$, so $W = 21$ bits suffice inside the array mesh and INT32 wastes $11$ bits per cell. At $K = 4{,}096$, $4{,}096 \times 127^2 = 66{,}064{,}384 < 2^{26}$, so $W = 27$ bits suffice in accumulator SRAM. Trimming those unused bits in NanGate45 layouts reduces cell area by $23\%$, idle clock energy by $28\%$, and token energy by $3\text{–}4\%$ with bit-identical outputs.
{% endexercise %}

### Partial-sum read-back

Both the formula above and AccelForge ranked $128 \times 64$ ahead of $64 \times 64$. To verify that ranking in hardware, we wrote the array, skewed loader, SRAM banks, and HBM feeder in SystemVerilog (`repro/architecture_review/rtl/array_top.sv`), simulated it in Verilator, and checked $6.7$ million sums. On dense and expert INT8 GEMMs, VLSR matched RTL within $2\text{–}8\%$ and kept the same ranking. On BF16 decode attention, the taller $128 \times 64$ array ran slower than $64 \times 64$.

The cause is column transit latency. Because each BF16 cell has a three-stage pipelined adder ($h = 3$), a partial sum launched at row $0$ does not exit row $R - 1$ and return to local SRAM until

$$D = h R + 2\ \text{cycles}.$$

In INT8 ($h = 1$), $D$ is $66$ cycles on $64$ rows and $130$ on $128$. In BF16 ($h = 3$), $D$ rises to $194$ cycles on $64$ rows and $386$ cycles on $128$ rows. The next reduction fold of an output block cannot start until its running sum has written back to SRAM.

Large dense layers have dozens of independent output blocks to interleave while a sum travels down the column. Decode attention's value product ($S \times V$) has only $B = 4$ output blocks per head at $P = 8$ cycles per tile, so it returns to the same output block every $B P = 32$ cycles, long before $D = 194$ or $386$. With a single accumulator slot per output block ($S = 1$), the array stalls on every fold.

Allocating $S$ independent running-sum slots per output block in local SRAM removes the stall. Folds cycle round-robin across the $S$ copies, and the $S$ partial sums are added once at the end.<d-footnote>Maintaining $S$ copies uses no extra SRAM bandwidth. The first fold of each copy starts from zero instead of reading SRAM, which frees exactly $S$ read cycles to drain the completed sums of the previous block. Four BF16 sums on $128 \times 32$ columns occupy $6\text{ KB}$ per array.</d-footnote> With $F$ folds per block, $B$ interleaved blocks, tile spacing $P$, and rounded read-back latency $D' = P\lceil D/P \rceil$, the exact RTL fold time is

$$T_{\text{folds}} = \max\!\left(F B P,\;\; \left(\left\lceil \frac{F}{S} \right\rceil - 1\right)D' + \big((F - 1) \bmod S + 1\big) B P\right).$$

Running Qwen3-8B ($16$ users, $4{,}096$ context) in Verilator RTL alongside this equation shows how $S$ changes the array ranking.

| Partial-sum slots $S$ | $64 \times 64$ RTL (tok/s) | $64 \times 64$ VLSR (tok/s) | $128 \times 64$ RTL (tok/s) | $128 \times 64$ VLSR (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| Unchecked (no wait) | 263.0 | 263.0 | 328.5 | 328.5 |
| **1 sum** | **200.3** | **193.2** | **142.5** | **147.3** |
| 2 sums | 263.0 | 260.3 | 232.1 | 240.0 |
| **4 sums** | **263.0** | **261.0** | **328.5** | **328.5** |

At $S = 1$, the $128 \times 64$ array drops $57\%$ below its unchecked speed and trails $64 \times 64$. At $S = 4$, it recovers its full $328.5\text{ tok/s}$. The same hazard appears in Qwen4-35B-A3B at batch $1$ inside its four small hyper-connection stream-mixing matrices ($B = 1$ output block), which need up to $S = 8$ slots (`sums_per_block: best`).

## Refresh, process corners, and SRAM margins

The RTL runs also identified the $2\text{–}8\%$ slowdown on INT8 expert GEMMs. Although HBM4's average bandwidth exceeds the loaders' $0.68\text{ TB/s}$ draw, all channels pause simultaneously for $t_{RFC} = 490\text{ ns}$ every $3.9\ \mu\text{s}$ during all-bank refresh. Bridging the blackout plus $130\text{ ns}$ of refill latency without stalling the arrays requires a stream buffer of at least

$$(490 + 130)\ \text{ns} \times 0.68\ \text{TB/s} = 422\ \text{KB}.$$

Our initial $256\text{ KiB}$ reorder buffer emptied on every refresh, costing $6.9\%$ on experts ($41\%$ if channels refreshed independently). Enlarging it to $512\text{ KiB}$ (`hbm_refresh_gap: counted_512k`, $19\text{ mm}^2$ of flip-flops) eliminates the refresh stall.

A subsequent circuit audit (`docs/results/one_corner.md`) measured four additional physical costs that `nw45_vlsr_realistic` still omits by default, each now selectable under `accuracy` in VLSR.

First, our $1.92\times$ slow-to-typical factor came from ngspice on low-threshold FreePDK45 transistors used on the bus, whereas the NanGate45 standard-cell library used for the arrays and vector lanes behaves like high-threshold transistors whose slow corner is $3.0\text{–}3.5\times$ slower. Running the existing pipelines at that library slow corner extends the clock from $6.02\text{ ns}$ to $10.77\text{ ns}$ ($175.5\text{ tok/s}$, limited by the CVFPU vector lane). Adding one pipeline stage to the BF16 cell and switching to HardFloat vector lanes recovers a $6.79\text{ ns}$ clock (`corner: library_deeper`), fitting on the $840\text{ mm}^2$ die with dot-product tiles and $15\text{ MiB}$ of shared SRAM.

Second, OpenRAM's stock 6T bitcell reaches only $4.8\sigma$ of static read margin at fast-N, slow-P, $85^\circ\text{C}$, short of the $6.4\sigma$ needed across $18\text{ MiB}$ of SRAM (leaving roughly $190$ unreadable bits). Lowering the wordline by $0.1\text{ V}$ to assist reads breaks cold-corner writes ($3.8\sigma$, $22{,}000$ failing bits). Widening the pull-down transistors from $205$ to $300\text{ nm}$ (`sram_cell: wide`) raises read margin to $7.0\sigma$ at a cost of $4.6\%$ macro area and $+0.9\%$ token energy, including cross-coupled level shifters between $1.0\text{ V}$ SRAM and $1.1\text{ V}$ logic that prevent $12\text{–}14\times$ inverter leakage.<d-footnote>Static noise margins overstate dynamic read failures by $10\text{–}100\times$ at 45 nm<d-cite key="toh2011sram"></d-cite>, so sizing to $7.0\sigma$ is conservative. Running the whole SRAM at $1.1\text{ V}$ avoids level shifters but increases leakage enough to cost $+3.4\%$ token energy instead of $+0.9\%$.</d-footnote>

Third, pricing only the $4\text{ mm}$ interposer wire ($0.25\text{ pJ/bit}$) leaves out the HBM PHY serializer, clocking, and sampling receiver that convert $6\text{ ns}$ core words into $8\text{ Gb/s}$ ($0.125\text{ ns}$) HBM4 pins. Measured 32 nm and 45 nm parallel links (`soi32` at $1.4\text{ pJ/bit}$, `soi45` at $5.3\text{ pJ/bit}$) add $13\text{ to }48\text{ mJ/token}$ and $10\text{ mm}^2$ of area. Separately, ungating all eight BF16 array clocks on the same cycle creates an $8.9\text{ A}$ current step that causes $24\text{–}44\text{ mV}$ of inductive first droop against a $27.5\text{ mV}$ budget. Staggering clock ungating row by row along the activation wave fixes the droop with no latency penalty.

Fourth, raising the junction temperature from $25^\circ\text{C}$ to $85^\circ\text{C}$ adds $+6.4\%$ token energy from leakage and faster DRAM refresh. Larger still is the uncertainty in HBM4 standby power, where measurements across three idle H200 GPUs range from $6.1$ to $14.4\text{ W}$ per stack<d-cite key="olgun2026hbm"></d-cite> around our $9.9\text{ W}$ baseline, shifting token energy by $-14\%$ to $+16\%$.

Enabling all four physical costs together at one consistent library corner (`library_deeper`, `dot_tiles`, `wide` SRAM, `soi32` PHY, and measured per-channel HBM standby) puts Qwen4-35B-A3B at $16$ users at $308.3\text{ tok/s}$ and $199.2\text{ mJ/token}$, compared with $313.5\text{ tok/s}$ and $180.2\text{ mJ/token}$ on `nw45_vlsr_realistic`. Throughput barely moves because two approximations nearly cancel, while energy rises by $11\%$. Throughout Parts 2 through 4 we keep `nw45_vlsr_realistic` as our reference baseline so every table matches `vlsr roofline` directly, and re-check the full-cost corner on our final design in [Part 4](../vlsr).

## Open questions

Each OpenROAD block was synthesized at a single clock target and supply voltage, so we have not yet traced the full energy-delay Pareto curve of the arrays and vector lanes. HBM4 active and standby currents remain scaled from HBM3E until silicon measurements are published. Finally, because transistors scale faster than metal RC, wire movement should dominate even more strongly at 3 nm, though we have verified circuit scaling only through 7 nm ASAP7.

[Next, Part 2 (The Model) &rarr;](../model)
