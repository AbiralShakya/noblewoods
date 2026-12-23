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
  - name: Anatomy of an AI accelerator
    subsections:
      - name: The memory hierarchy
      - name: The interconnect hierarchy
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

On the toy chip in [Part 0](..), we simply chose $\beta = 4$ bytes per cycle and $\pi = 8$ multipliers. On a real accelerator, neither ceiling is a free parameter: both are fixed by how memory is stacked around the compute die, how wires carry bits across silicon, and how multipliers are wired together in arrays. In this part we derive $\beta$ and $\pi$ from first principles for our reference 45 nm accelerator, **VLSR-45**.<d-footnote>An open-kit 45 nm design (FreePDK45 and NanGate45) with eight $64 \times 64$ INT8 ($64 \times 32$ BF16) arrays, $64$ vector banks, and two HBM4 stacks on an $840\text{ mm}^2$ die. Every number here is modeled from layout, SPICE, or RTL; Part 3 tests the same analytical model against real GPUs.</d-footnote>

## Anatomy of an AI accelerator

Before pricing any individual wire or multiplier, it helps to see what an AI accelerator is physically made of. A modern accelerator is not a single uniform slab of silicon: it is a large **logic die** packed with arithmetic units and small fast memories, seated beside vertical stacks of dense **DRAM** on a shared package. Everything that limits throughput and energy comes from two nested hierarchies—where data lives, and how it moves.

### The memory hierarchy

No single memory technology is simultaneously large, fast, and cheap to read. Storing a bit as charge on a tiny capacitor takes very little area, so billions of bits fit in a stack of dies, but reading that bit across millimeters of package and metal costs tens of picojoules. Storing a bit in transistors right next to a multiplier is fast and cheap to read, but takes orders of magnitude more silicon area. Accelerators therefore trade capacity for bandwidth and energy across a hierarchy of storage tiers. The exact number of tiers depends on the architecture: GPUs typically use four (HBM → shared L2 cache → per-SM shared memory → register file), TPUs use three (HBM → on-chip VMEM scratchpad → array registers), and SRAM-only or wafer-scale chips (such as Groq or Cerebras) omit off-chip DRAM altogether. Our reference chip, **VLSR-45**, uses a three-tier hierarchy—off-chip HBM4, on-die SRAM scratchpads, and local flip-flop registers:

| Tier | Physical medium | Capacity on VLSR-45 | Primary role |
| :--- | :--- | :--- | :--- |
| **Off-chip DRAM (HBM)** | Stacked 1T1C DRAM dies | Two HBM4 stacks (tens of GB) | Model weights and KV cache |
| **On-die SRAM** | 6T bitcells on the logic die | $18\text{ MiB}$ (shared + local banks) | Active weight tiles, activations, partial sums |
| **Registers** | Flip-flops inside compute cells | Tens of KB across all arrays | Current operands and running sums |

- **Off-chip DRAM (HBM).** A 35-billion-parameter model at 1 byte per weight needs $35\text{ GB}$ just for its parameters, plus gigabytes of KV cache for active users—far more than can fit on an $840\text{ mm}^2$ logic die. Weights and KV cache therefore live in **high-bandwidth memory (HBM)**: vertical stacks of DRAM dies bonded together with through-silicon vias and placed right beside the compute die. HBM provides tens to hundreds of gigabytes of capacity and multi-terabyte-per-second aggregate pin bandwidth, at the cost of tens of picojoules per byte delivered.
- **On-die SRAM.** Inside the logic die, **static RAM (SRAM)**—built from 6-transistor bitcells in the same process as the compute logic—provides tens of megabytes of fast, software-managed scratchpad memory. SRAM is roughly $100\times$ less dense per bit than DRAM, so it cannot hold a whole model, but it sits close to the arithmetic arrays, reads in a few cycles, and costs a fraction of a picojoule per bit. Its job is reuse: once a tile of weights or activations arrives on the die, SRAM holds it so the multipliers can use it repeatedly without returning to DRAM.
- **Registers.** At the bottom of the hierarchy sit flip-flop registers wired directly inside each multiply-accumulate cell. They hold only the immediate operands and running sums, but they feed the multipliers on every clock cycle over micrometers of wire.

### The interconnect hierarchy

Moving a byte down those three memory tiers means crossing three distinct physical interconnect regimes, each with its own geometry and physics:

1. **Package and silicon interposer links.** Because DRAM uses a specialized capacitor process, HBM stacks cannot be fabricated on the same die as the compute logic. Instead, the logic die and the HBM stacks sit side by side on a **silicon interposer**—a passive slab of silicon patterned with thousands of fine-pitch copper wires a few millimeters long. High-speed physical-layer interfaces (**PHYs**) and memory controllers along the edge of the logic die convert narrow, fast off-chip pin signaling into wider, slower on-chip words.
2. **Global on-die metal buses.** Once bytes enter the memory controllers at the die edge, they still have to travel $5\text{–}10\text{ mm}$ across the logic die to reach the compute arrays. Modern chips stack a dozen or more copper metal layers above the transistors: lower layers are thin and dense for local logic, while upper layers (such as M8 and M10 on VLSR-45) are thicker and wider to carry long global buses. Even on upper metal layers, crossing millimeters of silicon is limited by wire resistance, capacitance, and the finite number of wires that can physically fit across the die edge.
3. **Local tile and array wiring.** Once a byte reaches a compute tile's local SRAM, short wires—tens to hundreds of micrometers long—stream weights and activations into the multiply-accumulate array and carry partial sums back out. At this scale wire RC delay is small, and throughput is governed instead by array pipelining, register timing, and port bandwidth.

## From DRAM to a multiplier

Putting the memory and interconnect hierarchies together, every weight byte on VLSR-45 crosses five physical boundaries on its way from an HBM4 stack to a multiplier, labelled $b_1$ through $b_5$. Each boundary imposes both a bandwidth ceiling and an energy cost per bit.

<figure class="fig" data-fig="boundary-chain">
  <div class="fig-stage"></div>
  <figcaption>The five boundaries a weight crosses in our 45 nm baseline chip (VLSR-45), labelled $b_1$ through $b_5$. Rates are chip-wide aggregates; click any boundary to inspect its per-byte energy and modeling source.</figcaption>
</figure>

On a real die, effective memory bandwidth $\beta$ is set by the slowest of $b_1, b_2, b_3, b_4$. In VLSR-45, two HBM4 stacks provide <span class="c-hbm">$4.10\text{ TB/s}$</span> at the pins ($b_1$), while the on-die metal bus carrying data from the edge controllers to the arrays delivers only <span class="c-bus">$1.13\text{ TB/s}$</span> ($b_3$). To see why nearly three quarters of the HBM pin rate disappears on the die, we start with a single copper wire.

## On-die wires

### Wire energy and RC delay

The controller-to-bank bus on VLSR-45 uses parallel wires routed on the eighth metal layer (M8), each of length $L = 7.25\text{ mm}$. Every copper wire forms a capacitor against the static metal planes and silicon substrate above and below it—its **self-capacitance**—as well as side-to-side **coupling capacitance** to the parallel signal wires beside it. With neighboring wires held quiet, field extraction in FasterCap on FreePDK45 gives a series resistance of $r = 187.5\ \Omega/\text{mm}$ and a total capacitance of $c = 157\text{ fF/mm}$.

Charging a wire of capacitance $C = cL$ from $0$ to the supply rail $V = V_{DD} = 1.1\text{ V}$ requires the pull-up transistor to move a total charge $q = C V$ off the rail. Because the supply holds a fixed potential $V$, delivering that charge draws $q V = C V^2$ of energy from the power supply. As charge builds up on the wire, however, the wire's voltage rises linearly from $0$ to $V$, so the average voltage opposing the incoming charge is only $\frac{1}{2} V$ ($\int_0^V C v\,dv = \frac{1}{2} C V^2$). Half of the rail's energy—$\frac{1}{2} C V^2$—is therefore stored in the electric field around the wire, while the other half is lost as heat in the pull-up transistor's resistance. When the wire later discharges back to $0$, the supply does no work and the stored $\frac{1}{2} C V^2$ is dissipated as heat in the pull-down transistor. One full $0 \to 1 \to 0$ cycle therefore costs $C V^2$, or $\frac{1}{2} c L V^2$ per single transition on average.

A wire only spends this energy when its voltage changes; holding a `0` or `1` across consecutive cycles moves no charge. In VLSI design, the fraction of bit transfers that switch a wire's state is called the **activity factor**, $\alpha$. For uncorrelated random bits, consecutive transfers differ half the time ($\alpha = 0.5$, or one full $0 \to 1 \to 0$ cycle every four bits), giving a dynamic energy per bit of

$$
\begin{aligned}
e_{\text{wire}} &= \frac{\alpha}{2}\, c L V^2 \\
&= \frac{1}{4} \times 157\ \tfrac{\text{fF}}{\text{mm}} \times 7.25\ \text{mm} \times (1.1\ \text{V})^2 = 0.34\ \text{pJ/bit}.
\end{aligned}
$$

Including the driving transistors' own self-capacitance—the internal gate and drain junction capacitance that must charge and discharge alongside the wire—brings the hand estimate to $0.40\text{ pJ/bit}$, and simulating the extracted wire in ngspice yields $0.44\text{ pJ/bit}$.<d-footnote>The $10\%$ gap between the hand estimate and ngspice comes from short-circuit current, which flows briefly from $V_{DD}$ to ground while an input transition crosses the switching threshold and both transistors conduct. Clocking the bus at twice the array rate with coupled repeaters raises the simulated cost to $0.48\text{ pJ/bit}$.</d-footnote> Wire energy grows linearly with length $L$.

Delay grows much faster. Slice a wire of length $L$ into small segments of length $dx$, each with resistance $r\,dx$ and capacitance $c\,dx$. Charge reaching a segment at distance $x$ from the driver must flow through all of the upstream resistance $r x$ along the way. The standard VLSI estimate—the **Elmore delay**—weights each segment's capacitance $c\,dx$ by the upstream resistance $r x$ that must charge it:

$$\tau_{\text{Elmore}} = \int_0^L (r x)(c\,dx) = \frac{1}{2}\, r c L^2.$$

Because doubling $L$ doubles both the charge to move and the resistance it flows through, wire delay grows quadratically as $L^2$. Taking the $50\%$ voltage crossing at the far end gives

$$t_{\text{wire}} \approx 0.38\, r c L^2 = 11.2\ \tfrac{\text{ps}}{\text{mm}^2} \cdot L^2,$$

which closely tracks $\ln(2)\,\tau_{\text{Elmore}} \approx 0.35\, r c L^2$ (the $0.38$ factor comes from the exact distributed-RC step response; VLSR uses closed-form Elmore delay verified against ngspice).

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
  <figcaption>Step response of the distributed RC wire on M8. Add repeaters to reduce the $L^2$ delay, then switch neighbors from quiet ($M=1$) to opposite-switching ($M=2$) to see coupling capacitance exceed the timing budget.</figcaption>
</figure>

Placing size-4 repeaters every $2\text{ mm}$ closes timing at $544\text{ ps}$ typical with quiet neighbors in ngspice, but turning on opposite-switching neighbors ($M=2$) at the slow corner pushes delay to $1{,}465\text{–}1{,}581\text{ ps}$ against the $1{,}287\text{ ps}$ slow-corner window. Upsizing to size-6 repeaters brings slow-corner delay down to $1{,}093\text{–}1{,}178\text{ ps}$ while adding $4.6\%$ to bus energy ($0.2\text{ mJ/token}$ at $16$ users).

### Low-swing signaling

In $e_{\text{wire}} = \frac{\alpha}{2} c L V^2$, floorplan geometry sets $L$ and metal pitch sets $c$, leaving voltage $V$ as the remaining lever. A full-swing wire swings from $0$ to $1.1\text{ V}$ so a standard inverter can receive it. If instead the driver charges the wire by only $V_{\text{sw}} = 0.3\text{ V}$ above a reference and a clocked **StrongARM comparator** amplifies that small difference at the far end, the wire moves a fraction $V_{\text{sw}}/V$ of the charge. Drawn from the same supply $V$, wire energy scales linearly with $V_{\text{sw}}$ plus the receiver's clock energy,

$$e_{\text{low}} = \frac{\alpha}{2}\, c L V V_{\text{sw}} + \underbrace{e_{\text{cmp}}}_{\text{every cycle}}.$$

A static inverter draws dynamic energy only when a bit changes, whereas a clocked comparator precharges and resolves every cycle whether the bit toggled or not. Low swing therefore reduces total energy only when a wire is both long enough for $\frac{\alpha}{2} c L V (V - V_{\text{sw}})$ to exceed $e_{\text{cmp}}$ and busy enough that $\alpha$ amortizes the receiver.

<figure class="fig" data-fig="lowswing">
  <div class="fig-stage"></div>
  <figcaption>Full-swing repeated M8 wire compared with a low-swing wire and StrongARM comparator, both simulated in ngspice on FreePDK45. Reduce $\alpha$ or shorten $L$ to see the comparator's fixed energy overtake the wire savings.</figcaption>
</figure>

Low-swing signaling is unavoidable in several parts of a chip. A minimum-sized 6T SRAM cell cannot pull a bitline shared by $512$ cells through a full volt in one clock, so a sense amplifier resolves the bit after roughly $0.1\text{ V}$. A 1T1C DRAM cell shares charge onto a much larger bitline and produces only tens of millivolts by conservation of charge. Samsung's HBM4 drives $2{,}048$ data pins per stack from a $0.4\text{ V}$ I/O supply while the DRAM core runs at $1.05\text{ V}$<d-cite key="joo2026hbm4"></d-cite>, and Mensink et al. measured $28\text{ fJ/(bit}\cdot\text{mm)}$ over a $10\text{ mm}$ wire in 90 nm<d-cite key="mensink2010"></d-cite>, compared with $59\text{ fJ/(bit}\cdot\text{mm)}$ for our full-swing 45 nm bus.

For our $7.25\text{ mm}$ on-die bus at $\alpha = 0.5$, ngspice confirms that $0.3\text{ V}$ low swing halves wire energy and leaves $85\text{ mV}$ of eye margin at the slow corner, clearing random Pelgrom mismatch across $27{,}168$ comparators.<d-footnote>Random threshold mismatch scales as $\sigma_{\text{os}} \propto 1/\sqrt{WL}$. Avoiding failures across $N = 27{,}168$ comparators requires roughly $4.6\sigma$ of margin. Because FreePDK45 does not publish a foundry mismatch constant $A_{VT}$, a $1.5\times$ larger real mismatch would require wider comparators or higher $V_{\text{sw}}$.</d-footnote> Even so, VLSR-45 stays full-swing. A $0.3\text{ V}$ wire cannot survive full-swing capacitive crosstalk without grounded shield wires next to every signal line. Those shields take half the tracks across the die edge, halving bus bandwidth and slowing a decode step by $1.0\%$. Meanwhile, the on-die bus accounts for only $2.1\%$ of total token energy (Qwen3-8B, $16$ users, $4{,}096$ context), so halving bus energy saves only $1.0\%$ overall. Trading $1\%$ of speed and adding analog offset risk to save $1\%$ of energy is not worthwhile.

### Die perimeter and bus bandwidth

Both HBM4 stacks sit along one $29.0\text{ mm}$ edge of our $840\text{ mm}^2$ die. Two metal layers cross that edge perpendicularly, M8 at $0.8\ \mu\text{m}$ pitch and M10 at $1.6\ \mu\text{m}$ pitch. Reserving half of each layer for power rails and control leaves

$$N_{\text{wires}} = \frac{1}{2} \times 29{,}000\ \mu\text{m} \left(\frac{1}{0.8\ \mu\text{m}} + \frac{1}{1.6\ \mu\text{m}}\right) \approx 27{,}200\ \text{wires}.$$

Our bus routes $27{,}168$ wires.<d-footnote>Checking only wire area against die area would appear to allow $51{,}232$ wires and $4.08\text{ TB/s}$, matching the HBM4 pin rate—but laid side by side, those wires would need $41\text{ mm}$ along a $29\text{ mm}$ edge. Die-edge cross-section, not total metal area, is what caps the bus.</d-footnote> At the slow-corner bus clock of $332\text{ MHz}$ ($1{,}569\text{ ps} \times 1.92 = 3{,}012\text{ ps}$), the bus sustains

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

How quickly can those shadow registers be refilled? The simplest loader broadcasts $r$ rows of weights across all $C$ columns in a single cycle—at $r = 32$ rows per cycle, a $64$-row array would appear to refill in just $2$ cycles.

Tracing the registers cycle by cycle exposes a collision. Because the active wavefront is slanted, column $0$ finishes row $0$ and swaps to the shadow register $C - 1$ cycles before column $C - 1$ finishes the same row. If the loader broadcasts the next tile's row $0$ across all $C$ columns as soon as column $0$ is ready, it overwrites the shadow register in columns $1, \dots, C - 1$ before those columns have swapped.

<figure class="fig" data-fig="wavefront">
  <div class="fig-stage"></div>
  <figcaption>A $4 \times 4$ weight-stationary systolic array running a $2$-token tile followed immediately by the next weight block. Switch between broadcast loading (where simultaneous row writes collide with the diagonal wavefront) and a skewed delay triangle (which trails the diagonal without conflict).</figcaption>
</figure>

To prevent corruption, a broadcast loader must wait until column $C - 1$ has swapped and finish writing before column $0$ swaps again. Cycle-accurate simulation gives the minimum collision-free tile spacing when broadcasting $r$ rows per cycle,

$$\Delta t_{\text{broadcast}} \ge C + h(r - 1)\ \text{cycles}.$$

At $r = 32$ rows per cycle, $\Delta t_{\text{broadcast}}$ is $95$ cycles in INT8 and $125$ cycles in BF16—writing more rows per cycle actually worsens the spacing. Under that collision-free spacing, Qwen4-35B-A3B decode throughput drops from $624$ to $94\text{ tok/s}$.

Two circuits avoid the collision. First, a **skewed loader** places a triangle of delay registers at the top of the array, delaying column $c$ by $c$ cycles so weight writes slant along the activation diagonal. Across eight arrays at $16$ rows/cycle, those flip-flops consume $46\text{ mm}^2$. Inside our $840\text{ mm}^2$ die alongside the HBM stream buffer, the fastest skewed loader that fits is $r = 8$ rows/cycle on eight $64 \times 64$ arrays (refilling in $64/8 = 8$ cycles), or $r = 16$ rows/cycle on four $128 \times 64$ arrays (also $8$ cycles). Second, replacing scalar systolic cells with **$8 \times 8$ dot-product tiles** absorbs $64$ weights at once and cuts per-cell flip-flops from $144$ to $23$ ($57\%$ smaller cell area), though its internal weight routing is more intricate. Our baseline chip (VLSR-45) uses the skewed loader at $r = 8$.

### Partial sums and array height

With $P = 32{,}768$ INT8 multipliers fixed by area, how should we choose the array height $R$ and width $C$? When a matrix reduction dimension $K$ exceeds $R$, each column sums $R$ products per pass and repeats across $K/R$ folds. Between folds, each column reads its $4$-byte running partial sum from local SRAM and writes the updated $4$-byte sum back, creating $8$ bytes of SRAM traffic per $R$ multiplications. Running all $32{,}768$ cells every cycle demands $8 \times 32{,}768 / R$ bytes per cycle from local SRAM. Clocking local SRAM synchronously with the array (avoiding a separate clock-domain crossing) gives $2{,}048\text{ B/cycle}$ across its ports. Keeping SRAM off the critical path requires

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
| $64 \times 64$ (VLSR-45 baseline) | 8 | 8 | 119 | 314 | 383 |
| **$128 \times 64$** (tall-array variant) | **4** | **16** | **124** | **361** | **462** |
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

Both the formula above and AccelForge ranked $128 \times 64$ ahead of $64 \times 64$. To verify that ranking in hardware, we wrote the array, skewed loader, SRAM banks, and HBM feeder in SystemVerilog, simulated the design in Verilator, and checked $6.7$ million sums. On dense and expert INT8 GEMMs, the analytical model matched RTL within $2\text{–}8\%$ and kept the same ranking. On BF16 decode attention, however, the taller $128 \times 64$ array ran slower than $64 \times 64$.

The cause is column transit latency. Because each BF16 cell has a three-stage pipelined adder ($h = 3$), a partial sum launched at row $0$ does not exit row $R - 1$ and return to local SRAM until

$$D = h R + 2\ \text{cycles}.$$

In INT8 ($h = 1$), $D$ is $66$ cycles on $64$ rows and $130$ on $128$. In BF16 ($h = 3$), $D$ rises to $194$ cycles on $64$ rows and $386$ cycles on $128$ rows. The next reduction fold of an output block cannot start until its running sum has written back to SRAM.

Large dense layers have dozens of independent output blocks to interleave while a sum travels down the column. Decode attention's value product ($S \times V$) has only $B = 4$ output blocks per head at $P = 8$ cycles per tile, so it returns to the same output block every $B P = 32$ cycles, long before $D = 194$ or $386$. With a single accumulator slot per output block ($S = 1$), the array stalls on every fold.

Allocating $S$ independent running-sum slots per output block in local SRAM removes the stall. Folds cycle round-robin across the $S$ copies, and the $S$ partial sums are added once at the end.<d-footnote>Maintaining $S$ copies uses no extra SRAM bandwidth. The first fold of each copy starts from zero instead of reading SRAM, which frees exactly $S$ read cycles to drain the completed sums of the previous block. Four BF16 sums on $128 \times 32$ columns occupy $6\text{ KB}$ per array.</d-footnote> With $F$ folds per block, $B$ interleaved blocks, tile spacing $P$, and rounded read-back latency $D' = P\lceil D/P \rceil$, the exact RTL fold time is

$$T_{\text{folds}} = \max\!\left(F B P,\;\; \left(\left\lceil \frac{F}{S} \right\rceil - 1\right)D' + \big((F - 1) \bmod S + 1\big) B P\right).$$

Running Qwen3-8B ($16$ users, $4{,}096$ context) in Verilator RTL alongside this equation shows how $S$ changes the array ranking.

| Partial-sum slots $S$ | $64 \times 64$ RTL (tok/s) | $64 \times 64$ Model (tok/s) | $128 \times 64$ RTL (tok/s) | $128 \times 64$ Model (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| Unchecked (no wait) | 263.0 | 263.0 | 328.5 | 328.5 |
| **1 sum** | **200.3** | **193.2** | **142.5** | **147.3** |
| 2 sums | 263.0 | 260.3 | 232.1 | 240.0 |
| **4 sums** | **263.0** | **261.0** | **328.5** | **328.5** |

At $S = 1$, the $128 \times 64$ array drops $57\%$ below its unchecked speed and trails $64 \times 64$. At $S = 4$, it recovers its full $328.5\text{ tok/s}$. The same hazard appears in Qwen4-35B-A3B at batch $1$ inside its four small hyper-connection stream-mixing matrices ($B = 1$ output block), which need up to $S = 8$ slots.

## Refresh, process corners, and SRAM margins

The RTL simulations also explained the $2\text{–}8\%$ slowdown on INT8 expert GEMMs. Although HBM4's average bandwidth exceeds the loaders' $0.68\text{ TB/s}$ draw, all channels pause simultaneously for $t_{RFC} = 490\text{ ns}$ every $3.9\ \mu\text{s}$ during all-bank refresh. Bridging the blackout plus $130\text{ ns}$ of refill latency without stalling the arrays requires a stream buffer of at least

$$(490 + 130)\ \text{ns} \times 0.68\ \text{TB/s} = 422\ \text{KB}.$$

A $256\text{ KiB}$ reorder buffer empties on every refresh, costing $6.9\%$ on experts ($41\%$ if channels refresh independently). Sizing the buffer to $512\text{ KiB}$ ($19\text{ mm}^2$ of flip-flops) eliminates the refresh stall.

Four additional physical effects sit outside the baseline VLSR-45 numbers above and matter when tightening the design to a single sign-off corner.

First, our $1.92\times$ slow-to-typical factor came from ngspice on low-threshold FreePDK45 transistors used on the bus, whereas the NanGate45 standard-cell library used for the arrays and vector lanes behaves like high-threshold transistors whose slow corner is $3.0\text{–}3.5\times$ slower. Running the existing pipelines at that library slow corner stretches the clock from $6.02\text{ ns}$ to $10.77\text{ ns}$ ($175.5\text{ tok/s}$, limited by the CVFPU vector lane). Adding one pipeline stage to the BF16 cell and switching to HardFloat vector lanes recovers a $6.79\text{ ns}$ clock, fitting on the $840\text{ mm}^2$ die with dot-product tiles and $15\text{ MiB}$ of shared SRAM.

Second, OpenRAM's stock 6T bitcell reaches only $4.8\sigma$ of static read margin at fast-N, slow-P, $85^\circ\text{C}$, short of the $6.4\sigma$ needed across $18\text{ MiB}$ of SRAM (leaving roughly $190$ unreadable bits). Lowering the wordline by $0.1\text{ V}$ to assist reads breaks cold-corner writes ($3.8\sigma$, $22{,}000$ failing bits). Widening the pull-down transistors from $205$ to $300\text{ nm}$ raises read margin to $7.0\sigma$ at a cost of $4.6\%$ macro area and $+0.9\%$ token energy, including cross-coupled level shifters between $1.0\text{ V}$ SRAM and $1.1\text{ V}$ logic that prevent $12\text{–}14\times$ inverter leakage.<d-footnote>Static noise margins overstate dynamic read failures by $10\text{–}100\times$ at 45 nm<d-cite key="toh2011sram"></d-cite>, so sizing to $7.0\sigma$ is conservative. Running the whole SRAM at $1.1\text{ V}$ avoids level shifters but increases leakage enough to cost $+3.4\%$ token energy instead of $+0.9\%$.</d-footnote>

Third, pricing only the $4\text{ mm}$ interposer wire ($0.25\text{ pJ/bit}$) leaves out the HBM PHY serializer, clocking, and sampling receiver that convert $6\text{ ns}$ core words into $8\text{ Gb/s}$ ($0.125\text{ ns}$) HBM4 pins. Measured 32 nm and 45 nm parallel links ($1.4\text{ pJ/bit}$ in 32 nm SOI and $5.3\text{ pJ/bit}$ in 45 nm SOI) add $13\text{ to }48\text{ mJ/token}$ and $10\text{ mm}^2$ of area. Separately, ungating all eight BF16 array clocks on the same cycle creates an $8.9\text{ A}$ current step that causes $24\text{–}44\text{ mV}$ of inductive first droop against a $27.5\text{ mV}$ budget. Staggering clock ungating row by row along the activation wave fixes the droop with no latency penalty.

Fourth, raising the junction temperature from $25^\circ\text{C}$ to $85^\circ\text{C}$ adds $+6.4\%$ token energy from leakage and faster DRAM refresh. Larger still is the uncertainty in HBM4 standby power, where measurements across three idle H200 GPUs range from $6.1$ to $14.4\text{ W}$ per stack<d-cite key="olgun2026hbm"></d-cite> around our $9.9\text{ W}$ baseline, shifting token energy by $-14\%$ to $+16\%$.

Including all four effects together at one consistent library corner—the deeper-pipelined array with dot-product tiles, widened 6T SRAM cells, a $1.4\text{ pJ/bit}$ HBM PHY, and measured per-channel HBM standby power—puts Qwen4-35B-A3B at $16$ users at $308.3\text{ tok/s}$ and $199.2\text{ mJ/token}$, compared with $313.5\text{ tok/s}$ and $180.2\text{ mJ/token}$ on the VLSR-45 baseline. Throughput barely moves because the slower corner and the tighter dot-product loader nearly cancel, while energy rises by $11\%$. Throughout Parts 2 through 4 we keep VLSR-45 as our reference baseline so comparisons stay consistent across chapters, and we re-check this full sign-off corner on our final design in [Part 4](../vlsr).

## Open questions

Each OpenROAD block was synthesized at a single clock target and supply voltage, so we have not yet traced the full energy-delay Pareto curve of the arrays and vector lanes. HBM4 active and standby currents remain scaled from HBM3E until silicon measurements are published. Finally, because transistors scale faster than metal RC, wire movement should dominate even more strongly at 3 nm, though we have verified circuit scaling only through 7 nm ASAP7.

[Next, Part 2 (The Model) &rarr;](../model)
