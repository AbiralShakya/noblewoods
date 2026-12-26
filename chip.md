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
      - name: Memory technologies
      - name: Interconnects and packaging
  - name: From DRAM to a multiplier
  - name: On-die wires
    subsections:
      - name: Wire energy and RC delay
      - name: Repeaters and coupling
      - name: Low-swing signaling
      - name: Die perimeter and bus bandwidth
  - name: Systolic arrays
    subsections:
      - name: Wavefronts and tile overlap
      - name: Weight loading
      - name: Partial sums and array height
      - name: Partial-sum read-back
  - name: Refresh, process corners, and SRAM margins
    subsections:
      - name: Thermal limits
  - name: Open questions
---

On the toy chip in [Part 0](..), we simply chose $\beta = 4$ bytes per cycle and $\pi = 8$ multipliers. On a real accelerator, neither ceiling is a free parameter: both are fixed by the chip's memory, wiring, and compute arrays. In this part we derive $\beta$ and $\pi$ from first principles for our reference 45 nm accelerator, **VLSR-45**.<d-footnote>A 45 nm reference architecture with eight $64 \times 64$ INT8 ($64 \times 32$ BF16) arrays, $64$ vector banks, and two HBM4 stacks on an $840\text{ mm}^2$ die. This chip has not been built. Every number for it is modeled, from physical layout, SPICE, and RTL in open 45 nm process kits, and Part 3 tests the same performance model against real GPUs.</d-footnote>

## Anatomy of an AI accelerator

Every byte a multiplier consumes has to be stored somewhere and carried there. Both the storage medium and the physical wiring between memories determine an accelerator's effective bandwidth and energy.

### Memory technologies

Every memory technology trades density against speed and energy: smaller bitcells pack more data into less area, but take more time and energy to read. In practice, AI hardware uses:

- **Registers (flip-flops)**: clocked storage wired directly into arithmetic cells; single-cycle access at minimal energy, typically kilobytes to a few megabytes per chip.
- **SRAM**: 6-transistor (6T) bitcells built directly on the logic die, used as caches or software-managed scratchpads; high bandwidth and sub-pJ/bit access, typically tens of megabytes per die.
- **DRAM**: 1-transistor, 1-capacitor (1T1C) cells that store each bit as charge on a capacitor, usually built on separate dies because DRAM uses a different fabrication process from fast logic transistors; tens of gigabytes to terabytes at higher latency and energy per bit.
- **Flash**: nonvolatile solid-state storage; terabytes to petabytes at much lower bandwidth and microsecond-scale latency, used for checkpoints and cold offload.

### Interconnects and packaging

Moving data between memories—or across chips—requires physical interconnects. As reach grows from microns to meters, wire capacitance, signal attenuation, and pin-pitch limits drive energy per bit up by orders of magnitude while bandwidth density drops:

| Regime | Reach | Physical medium | Role |
| :--- | :--- | :--- | :--- |
| **Local on-die wires** | Microns | Lower metal layers inside a tile or array | Stream operands and partial sums between local SRAM, registers, and multipliers |
| **Global on-die buses / networks-on-chip** | Millimeters | Thick upper metal layers | Cross the logic die between edge memory controllers, shared SRAM, and compute tiles |
| **In-package links** | $\mu\text{m}$–cm | Organic package traces, silicon interposers, or hybrid bonds | Connect the logic die to separate DRAM dies or sibling chiplets inside one package |
| **Off-package links** | cm–meters | Board/backplane copper links (PCIe, NVLink) and optical transceivers | Scale-up and scale-out links between chips and hosts across a rack (Part 3) |

Because DRAM and logic usually sit on separate dies, packaging governs how much memory bandwidth can reach the compute die. Standard packages route signals through coarse-pitch copper traces in an **organic laminate substrate**, with vertical connections made by coarse solder bumps at the package level and finer **microbumps** where denser joints are needed. When AI accelerators outgrew the wire density of organic substrates, the industry inserted a **silicon interposer**, or smaller embedded silicon bridges, between the dies and the package to carry fine-pitch horizontal wiring across millimeters. Stacking DRAM dies vertically with microbumps and through-silicon vias and wiring them across a silicon interposer to the logic die is what produces **High-Bandwidth Memory (HBM)**, delivering thousands of parallel data pins to the compute die. Pushing further still, **hybrid bonding**—a much newer, specialized process that joins stacked dies directly copper-to-copper at micron pitch without solder—is beginning to appear in 3D-stacked caches and emerging memory-on-logic designs where microbumps hit a pitch and energy ceiling.

## From DRAM to a multiplier

With those pieces in place, we can follow a single weight byte on **VLSR-45** from off-chip storage to a multiplier. Weights live in two HBM4 stacks beside the logic die, cross a silicon interposer into memory controllers at the die edge, travel millimeters across upper-metal on-die buses into $18\text{ MiB}$ of on-die SRAM, and finally stream over short local wires into the registers inside each multiplier array. Each handoff along that path is a physical boundary ($b_1$ through $b_5$) with its own bandwidth ceiling and energy cost per bit.

<figure class="fig" data-fig="boundary-chain">
  <div class="fig-stage"></div>
  <figcaption>The five boundaries a weight crosses in our 45 nm baseline chip (VLSR-45), labelled $b_1$ through $b_5$. Rates are chip-wide aggregates; click any boundary to inspect its per-byte energy and physical basis.</figcaption>
</figure>

On a real die, effective memory bandwidth $\beta$ is set by the slowest of $b_1, b_2, b_3, b_4$. In VLSR-45, two HBM4 stacks provide <span class="c-hbm">$4.10\text{ TB/s}$</span> at the pins ($b_1$), while the on-die metal bus carrying data from the edge controllers to the arrays delivers only <span class="c-bus">$1.13\text{ TB/s}$</span> ($b_3$). To see why nearly three quarters of the HBM pin rate disappears on the die, we start with a single copper wire.

## On-die wires

### Wire energy and RC delay

The controller-to-bank bus on VLSR-45 uses parallel wires routed on the eighth metal layer (M8), each of length $L = 7.25\text{ mm}$. Every copper wire forms **self-capacitance** against the static metal planes and silicon substrate above and below it, along with side-to-side **coupling capacitance** to the parallel signal wires beside it. With neighboring wires held quiet, 3D electrostatic field-solver extraction for a 45 nm M8 geometry gives a series resistance of $r = 187.5\ \Omega/\text{mm}$ and a total capacitance of $c = 157\text{ fF/mm}$.

Charging a wire of capacitance $C = cL$ from $0$ to the supply voltage $V = V_{DD} = 1.1\text{ V}$ requires the pull-up transistor to move a total charge $q = C V$ off the supply. Because the supply holds a fixed potential $V$, delivering that charge draws $q V = C V^2$ of energy from the power supply. As charge builds up on the wire, however, the wire's voltage rises linearly from $0$ to $V$, so the average voltage opposing the incoming charge is only $\frac{1}{2} V$ ($\int_0^V C v\,dv = \frac{1}{2} C V^2$). Half of the supply's energy ($\frac{1}{2} C V^2$) is therefore stored in the electric field around the wire, while the other half is lost as heat in the pull-up transistor's resistance. When the wire later discharges back to $0$, the supply does no work and the stored $\frac{1}{2} C V^2$ is dissipated as heat in the pull-down transistor. One full $0 \to 1 \to 0$ cycle therefore costs $C V^2$, or $\frac{1}{2} c L V^2$ per single transition on average.

A wire only spends this energy when its voltage changes; holding a `0` or `1` across consecutive cycles moves no charge. In VLSI design, the fraction of bit transfers that switch a wire's state is called the **activity factor**, $\alpha$. For uncorrelated random bits, consecutive transfers differ half the time ($\alpha = 0.5$, or one full $0 \to 1 \to 0$ cycle every four bits), giving a dynamic energy per bit of

$$
\begin{aligned}
e_{\text{wire}} &= \frac{\alpha}{2}\, c L V^2 \\
&= \frac{1}{4} \times 157\ \tfrac{\text{fF}}{\text{mm}} \times 7.25\ \text{mm} \times (1.1\ \text{V})^2 = 0.34\ \text{pJ/bit}.
\end{aligned}
$$

Adding the driver's own transistor capacitance raises this estimate to $0.40\text{ pJ/bit}$, and simulating the extracted wire in SPICE gives $0.44\text{ pJ/bit}$.<d-footnote>The $10\%$ gap between the analytical estimate and SPICE comes from short-circuit current, which flows briefly from $V_{DD}$ to ground while an input transition crosses the switching threshold and both transistors conduct. Clocking the bus at twice the array rate with coupled repeaters raises the simulated cost to $0.48\text{ pJ/bit}$.</d-footnote> Wire energy grows linearly with length $L$.

Delay grows much faster. Slice a wire of length $L$ into small segments of length $dx$, each with resistance $r\,dx$ and capacitance $c\,dx$. Charge reaching a segment at distance $x$ from the driver must flow through all of the upstream resistance $r x$ along the way. The standard VLSI estimate, the **Elmore delay**, weights each segment's capacitance $c\,dx$ by the upstream resistance $r x$ that must charge it:

$$\tau_{\text{Elmore}} = \int_0^L (r x)(c\,dx) = \frac{1}{2}\, r c L^2.$$

Because doubling $L$ doubles both the charge to move and the resistance it flows through, wire delay grows quadratically as $L^2$. Taking the $50\%$ voltage crossing at the far end gives

$$t_{\text{wire}} \approx 0.38\, r c L^2 = 11.2\ \tfrac{\text{ps}}{\text{mm}^2} \cdot L^2,$$

which closely tracks $\ln(2)\,\tau_{\text{Elmore}} \approx 0.35\, r c L^2$ (the $0.38$ prefactor comes from the exact distributed-RC step response).

At $L = 7.25\text{ mm}$, bare wire delay is $588\text{ ps}$. Our bus runs at twice the array clock, giving a $1{,}569\text{ ps}$ cycle. The registers at either end of the wire consume $282\text{ ps}$ of that cycle. Worst-case manufacturing, voltage, and temperature variation, known as the **slow corner**, stretches delays by $1.92\times$,<d-footnote>Specifically, register clock-to-$Q$ plus setup overhead ($282\text{ ps}$) and the $1.92\times$ derating at slow process, low voltage, and high temperature.</d-footnote> leaving a nominal wire budget of

$$t_{\text{budget}} = \frac{1{,}569 - 282}{1.92} \approx 670\ \text{ps}.$$

Bare wire delay already uses $88\%$ of that budget before adding the driver resistance, and that assumes neighboring wires stay quiet. When both adjacent wires switch in the opposite direction at the same instant, the voltage across the coupling capacitance changes by $2V$ instead of $V$, doubling the charge that must move—an effect quantified by the **Miller factor** $M = 2$.

### Repeaters and coupling

Breaking a wire of length $L$ into $m$ equal segments of length $L/m$ separated by inverting **repeaters** shrinks each segment's RC delay by $1/m^2$. Summing over $m$ segments divides total wire delay by $m$ at the cost of $m$ repeater gate delays $t_{\text{rep}}$,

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

Placing $4\times$-width repeaters every $2\text{ mm}$<d-footnote>In standard-cell libraries, repeater drive strength is expressed as a multiple of minimum inverter width.</d-footnote> meets timing at $544\text{ ps}$ in SPICE under typical conditions with quiet neighbors. Under worst-case slow-corner conditions with both neighboring wires switching in the opposite direction ($M = 2$), however, delay stretches to $1{,}465\text{–}1{,}581\text{ ps}$, exceeding the $1{,}287\text{ ps}$ wire window left after register overhead. Upsizing to $6\times$-width repeaters brings slow-corner delay down to $1{,}093\text{–}1{,}178\text{ ps}$ while adding $4.6\%$ to bus energy ($0.2\text{ mJ/token}$ at $16$ users).

### Low-swing signaling

In $e_{\text{wire}} = \frac{\alpha}{2} c L V^2$, floorplan geometry sets $L$ and metal **pitch**, the center-to-center spacing between wires, sets $c$, leaving voltage $V$ as the remaining lever. A full-swing wire swings from $0$ to $1.1\text{ V}$ so a standard inverter can receive it. If instead the driver charges the wire by only $V_{\text{sw}} = 0.3\text{ V}$ above a reference and a clocked **StrongARM comparator** amplifies that small difference back to a full-swing `0` or `1` at the far end,<d-footnote>A StrongARM latch samples two small differential voltages on each clock edge and uses positive feedback to regenerate a full-rail digital output.</d-footnote> the wire moves only a fraction $V_{\text{sw}}/V$ of the charge. Drawn from the same supply $V$, wire energy scales linearly with $V_{\text{sw}}$ plus the receiver's clock energy,

$$e_{\text{low}} = \frac{\alpha}{2}\, c L V V_{\text{sw}} + \underbrace{e_{\text{cmp}}}_{\text{every cycle}}.$$

A static inverter draws dynamic energy only when a bit changes, whereas a clocked comparator precharges and resolves every cycle whether the bit toggled or not. Low swing therefore reduces total energy only when a wire is both long enough for $\frac{\alpha}{2} c L V (V - V_{\text{sw}})$ to exceed $e_{\text{cmp}}$ and busy enough that $\alpha$ amortizes the receiver.

<figure class="fig" data-fig="lowswing">
  <div class="fig-stage"></div>
  <figcaption>Full-swing repeated M8 wire compared with a low-swing wire and StrongARM comparator, both from 45 nm SPICE simulation. Reduce $\alpha$ or shorten $L$ to see the comparator's fixed energy overtake the wire savings.</figcaption>
</figure>

Low-swing signaling is unavoidable in several parts of a chip. A minimum-sized 6T SRAM cell cannot pull a column **bitline** shared by $512$ cells through a full volt in one clock, so a **sense amplifier** at the end of the column detects the small voltage difference and resolves the bit after roughly $0.1\text{ V}$. A 1T1C DRAM cell shares charge onto a much larger bitline and produces only tens of millivolts by conservation of charge. Samsung's HBM4 drives $2{,}048$ data pins per stack from a $0.4\text{ V}$ I/O supply while the DRAM core runs at $1.05\text{ V}$<d-cite key="joo2026hbm4"></d-cite>, and Mensink et al. measured $28\text{ fJ/(bit}\cdot\text{mm)}$ over a $10\text{ mm}$ wire in 90 nm<d-cite key="mensink2010"></d-cite>, compared with $59\text{ fJ/(bit}\cdot\text{mm)}$ for our full-swing 45 nm bus.

For our $7.25\text{ mm}$ on-die bus at $\alpha = 0.5$, SPICE simulation confirms that $0.3\text{ V}$ low swing halves wire energy and leaves $85\text{ mV}$ of voltage separation between `0` and `1` at the slow corner, clearing random transistor-to-transistor threshold variation across all $27{,}168$ receivers on our bus (derived next).<d-footnote>This $85\text{ mV}$ separation is the receiver's **eye margin**. By Pelgrom's law, random threshold-voltage mismatch between matched transistors scales as $\sigma_{\text{os}} \propto 1/\sqrt{WL}$. Avoiding failures across $N = 27{,}168$ comparators requires roughly $4.6\sigma$ of margin. Because open 45 nm process models do not include foundry-characterized mismatch constants $A_{VT}$, a $1.5\times$ larger silicon mismatch would require wider comparators or higher $V_{\text{sw}}$.</d-footnote> Even so, VLSR-45 stays full-swing. A $0.3\text{ V}$ signal is easily corrupted by capacitive crosstalk from neighboring wires unless each signal line is flanked by a quiet, grounded **shield wire** to absorb the coupling. Those shields take half the tracks across the die edge, halving bus bandwidth and slowing a decode step by $1.0\%$. Meanwhile, the on-die bus accounts for only $2.1\%$ of total token energy (Qwen3-8B, $16$ users, $4{,}096$ context), so halving bus energy saves only $1.0\%$ overall. Trading $1\%$ of speed and adding comparator-mismatch risk to save $1\%$ of energy is not worthwhile.

### Die perimeter and bus bandwidth

Both HBM4 stacks sit along one $29.0\text{ mm}$ edge of our $840\text{ mm}^2$ die. Two upper metal layers cross that edge perpendicularly: M8 at $0.8\ \mu\text{m}$ pitch and the tenth layer, M10, at $1.6\ \mu\text{m}$ pitch. Reserving half of each layer for power rails and control leaves

$$N_{\text{wires}} = \frac{1}{2} \times 29{,}000\ \mu\text{m} \left(\frac{1}{0.8\ \mu\text{m}} + \frac{1}{1.6\ \mu\text{m}}\right) \approx 27{,}200\ \text{wires}.$$

Our bus routes $27{,}168$ wires.<d-footnote>Checking only wire area against die area would appear to allow $51{,}232$ wires ($4.08\text{ TB/s}$ at the $637\text{ MHz}$ typical bus clock, matching the HBM4 pin rate, or $2.13\text{ TB/s}$ at the $332\text{ MHz}$ slow-corner clock), yet even packing $51{,}232$ M8 wires side by side with no space for power rails would need $41\text{ mm}$ along a $29\text{ mm}$ edge ($55\text{ mm}$ at our $50\%$ M8+M10 track share). Die-edge cross-section, not total metal area, is what caps the bus.</d-footnote> At the slow-corner bus clock of $332\text{ MHz}$ ($1{,}569\text{ ps} \times 1.92 = 3{,}012\text{ ps}$), the bus sustains

$$BW_{\text{bus}} = \frac{27{,}168 \times 332\text{ MHz}}{8\ \text{bits/byte}} = 1.13\ \text{TB/s}.$$

Multipliers scale with die area ($L^2$), whereas wires crossing an edge scale with perimeter ($L$). Doubling the side length of a square die quadruples the area available for arithmetic while only doubling the edge available to feed it, which is why bandwidth tends to run out before compute on large dies.

Distance shapes energy in the same way. Averaged over a whole single-user step, the per-byte costs of HBM4 with its row activations ($27.2\text{ pJ/B}$), the interposer ($1.8\text{ pJ/B}$), the memory controller ($0.3\text{ pJ/B}$), and the $7.25\text{ mm}$ on-die bus ($4.3\text{ pJ/B}$) add up to roughly $34\text{ pJ}$ to deliver one byte from DRAM to an array.<d-footnote>Even inside local SRAM beside the arrays ($0.363\text{ pJ/bit}$), the 6T bitcell array accounts for $0.264\text{ pJ/bit}$; the remaining $0.099\text{ pJ/bit}$ ($27\%$) is spent in the branching H-tree wires linking sub-banks to the array edge.</d-footnote> Multiplying that byte in a laid-out 45 nm INT8 multiply-accumulate (MAC) unit costs $2.3\text{ pJ}$ including its clock. For a single user, each weight is used once, so delivering a byte takes roughly $15\times$ as much energy as multiplying with it. Arithmetic energy matches delivery energy only when a weight is reused about $34 / 2.3 \approx 15$ times.

## Systolic arrays

### Wavefronts and tile overlap

We now turn to the compute ceiling $\pi$. Rather than wiring every multiplier directly to SRAM, AI accelerators arrange multipliers into a 2D grid called a **systolic array**, where operands pass rhythmically from neighbor to neighbor one cell per cycle. VLSR-45 organizes its $32{,}768$ INT8 multiply-accumulate cells into **weight-stationary** arrays, where each cell in an $R$-row by $C$-column grid pins one weight inside a local register and reuses it across many inputs. Activations enter from the left and step one column east per cycle, while running partial sums flow south down each column, accumulating one product per row.

An activation reaches column $c$ exactly $c$ cycles after entering column $0$, and a partial sum reaches row $i$ exactly $h i$ cycles after leaving row $0$, where $h$ is the pipeline depth per row ($h = 1$ cycle in INT8, $h = 3$ cycles for a three-stage BF16 multiply-adder). Inputs therefore enter as a slanted diagonal wavefront. After the final activation enters cell $(0, 0)$, the last partial sum exits the bottom-right corner after

$$t_{\text{drain}} = h R + C - 2\ \text{cycles}.$$

For a $64 \times 64$ INT8 array, $t_{\text{drain}} = 126$ cycles. In its $64 \times 32$ BF16 mode, $t_{\text{drain}} = 3(64) + 32 - 2 = 222$ cycles ($224$ with output registers). During decoding, a weight block often serves only $1$ to $16$ tokens. Draining the array between every $16$-cycle block would leave the multipliers idle $90\%$ of the time, slowing Qwen3-8B decode ($16$ users) by $10\times$. To avoid draining between blocks, each cell carries a second, **shadow weight register** that loads the next block in the background while the active register multiplies the current one, and a swap bit rides along the activation diagonal to flip each cell to its new weight on cue.

### Weight loading

How quickly can those shadow registers be refilled? The simplest loader broadcasts $r$ rows of weights across all $C$ columns in a single cycle. At $r = 32$ rows per cycle, a $64$-row array would appear to refill in just $2$ cycles.

Tracing the registers cycle by cycle exposes a collision. Because the active wavefront is slanted, column $0$ finishes row $0$ and swaps to the shadow register $C - 1$ cycles before column $C - 1$ finishes the same row. If the loader broadcasts the next tile's row $0$ across all $C$ columns as soon as column $0$ is ready, it overwrites the shadow register in columns $1, \dots, C - 1$ before those columns have swapped.

<figure class="fig" data-fig="wavefront">
  <div class="fig-stage"></div>
  <figcaption>A $4 \times 4$ weight-stationary systolic array running a $2$-token tile followed immediately by the next weight block. Switch between broadcast loading (where simultaneous row writes collide with the diagonal wavefront) and a skewed delay triangle (which trails the diagonal without conflict).</figcaption>
</figure>

To prevent corruption, a broadcast loader must wait until column $C - 1$ has swapped and finish writing before column $0$ swaps again. Cycle-accurate simulation gives the minimum collision-free tile spacing when broadcasting $r$ rows per cycle,

$$\Delta t_{\text{broadcast}} \ge C + h(r - 1)\ \text{cycles}.$$

At $r = 32$ rows per cycle, $\Delta t_{\text{broadcast}}$ is $95$ cycles in INT8 and $125$ cycles in BF16; writing more rows per cycle actually worsens the spacing. Under that collision-free spacing, Qwen4-35B-A3B decode throughput drops from $624$ to $94\text{ tok/s}$.

One way to avoid the collision is a **skewed loader**, which places a triangular staircase of delay registers at the top of the array, holding column $c$ back by $c$ cycles so incoming weight writes slant along the same diagonal as the activation wavefront. Across eight arrays at $16$ rows/cycle, those flip-flops consume $46\text{ mm}^2$. Inside our $840\text{ mm}^2$ die alongside the memory buffers, the fastest skewed loader that fits is $r = 8$ rows/cycle on eight $64 \times 64$ arrays (refilling in $64/8 = 8$ cycles), or $r = 16$ rows/cycle on four $128 \times 64$ arrays (also $8$ cycles). Our baseline chip (VLSR-45) uses the skewed loader at $r = 8$.

An alternative is to replace single-multiplier systolic cells with **$8 \times 8$ dot-product tiles**, coarser units that compute $8$ simultaneous $8$-element dot products internally. Each tile absorbs $64$ weights at once and cuts per-cell flip-flops from $144$ to $23$ ($57\%$ smaller cell area), though its internal weight routing is more intricate.

### Partial sums and array height

With $32{,}768$ INT8 multipliers fixed by area, how should we choose the array height $R$ and width $C$? In a matrix multiplication with inner reduction dimension $K$ (for example, $K = 4{,}096$ in a typical transformer projection), each output element is a dot product of $K$ terms. Because one column of the array has only $R$ rows (say $R = 64$), it can sum only $R$ products in a single pass. The array therefore slices the $K$-element dot product into $K / R$ chunks of $R$ rows (here $4{,}096 / 64 = 64$ passes) and runs them one after another; each pass over a slice of $R$ rows is called a **fold**. Between folds, each column reads its $4$-byte running partial sum from local SRAM, adds the new fold's $R$ products, and writes the updated $4$-byte sum back, creating $8$ bytes of SRAM traffic per $R$ multiplications. Keeping all $32{,}768$ cells busy every cycle therefore demands $8 \times 32{,}768 / R$ bytes per cycle from local SRAM.

Clocking local SRAM at the array rate avoids the latency and synchronization hardware of a **clock-domain crossing**. Across the chip's $256$ active local-SRAM banks ($32$ per array across $8$ arrays), each with an $8$-byte ($64$-bit) port, that single clock supplies $256 \times 8 = 2{,}048\text{ B/cycle}$. Keeping SRAM from bottlenecking the arrays requires

$$\frac{8 \times 32{,}768}{R} \le 2{,}048 \implies R \ge 128\ \text{rows}.$$

Dividing each token's partial-sum traffic ($8 \times 32{,}768 / R$ bytes) by the $2{,}048\text{ B/cycle}$ SRAM bandwidth gives $128 / R$ cycles per token, or $128\,n / R$ cycles across $n$ tokens. Combining compute ($n$ cycles), weight refill ($R / r$ cycles), and partial-sum traffic ($128\,n / R$ cycles) gives the time a weight block occupies an array,

$$t_{\text{block}} = \max\!\left(n,\; \frac{R}{r},\; \frac{128\,n}{R}\right)\ \text{cycles},$$

of which $n$ cycles perform arithmetic.

<figure class="fig" data-fig="array-shape">
  <div class="fig-stage"></div>
  <figcaption>Active multiplier fraction $n / t_{\text{block}}$ as a function of array height $R$. Compare dense layers ($n = 16$, where $R \ge 128$ removes the SRAM ceiling) with single-token MoE experts ($n = 1$, where the $R/r$ reload floor caps occupancy at $12.5\%$).</figcaption>
</figure>

Height $R$ and loader width $r$ must change together. Doubling $R$ from $64$ to $128$ while holding $r = 8$ doubles reload time from $8$ to $16$ cycles, cutting single-token expert throughput in half and lowering Qwen4-35B-A3B from $306$ to $252\text{ tok/s}$. Because four $128 \times 64$ arrays need half as many skew triangles as eight $64 \times 64$ arrays, $r = 16$ rows/cycle fits on the die, keeping reload time at $8$ cycles while halving partial-sum SRAM traffic.

| Array shape ($R \times C$) | Arrays | Loader ($r$) | 1 user | 16 users | 64 users |
| :--- | ---: | ---: | ---: | ---: | ---: |
| $32 \times 32$ | 32 | 8 | 98 | 237 | 266 |
| $64 \times 32$ | 16 | 8 | 101 | 300 | 371 |
| $64 \times 64$ (VLSR-45 baseline) | 8 | 8 | 114 | 306 | 375 |
| **$128 \times 64$** (tall-array variant) | **4** | **16** | **114** | **351** | **454** |
| $256 \times 128$ | 1 | 16 | 64 | 243 | 346 |

*Simulated Qwen4-35B-A3B decode throughput (tokens/s, $4{,}096$ context, $25^\circ\text{C}$) at constant $32{,}768$ INT8 multipliers.* As predicted, $128 \times 64$ leads once requests are batched ($+15\%$ at $16$ users, $+21\%$ at $64$ users). At $1$ user it ties the baseline. At $256 \times 128$, throughput drops because of the $16$-cycle reload floor and tile padding whenever a matrix dimension is not a multiple of $256$ or $128$.

{% exercise %}
Standard integer systolic arrays accumulate INT8 products in 32-bit registers. If inputs and weights are clipped to $[-127, +127]$ ($\lvert a \rvert \le a_{\max},\; \lvert w \rvert \le w_{\max}$), what is the smallest signed width $W$ that can never overflow over a sum of $K$ products? Evaluate $W$ inside a $64$-row column ($K = 64$) and in accumulator SRAM ($K = 4{,}096$).
{% solution %}
The largest magnitude occurs when every product hits its bound with the same sign, giving $K\, a_{\max}\, w_{\max}$. A signed two's-complement register of $W$ bits holds values up to $2^{W-1} - 1$, so overflow is impossible whenever $2^{W-1} - 1 \ge K\, a_{\max}\, w_{\max}$, or

$$W = \lfloor \log_2(K\, a_{\max}\, w_{\max}) \rfloor + 2.$$

With $a_{\max} = w_{\max} = 127$ and $K = 64$, $64 \times 127^2 = 1{,}032{,}256 < 2^{20}$, so $W = 21$ bits suffice inside the array mesh and INT32 wastes $11$ bits per cell. At $K = 4{,}096$, $4{,}096 \times 127^2 = 66{,}064{,}384 < 2^{26}$, so $W = 27$ bits suffice in accumulator SRAM. Trimming those unused bits in 45 nm standard-cell layouts reduces cell area by $23\%$, idle clock energy by $28\%$, and token energy by $3\text{–}4\%$ with bit-identical outputs.
{% endexercise %}

### Partial-sum read-back

The block-time formula above predicts that taller $128 \times 64$ arrays always beat $64 \times 64$ arrays. On dense and expert INT8 matrix multiplies, cycle-accurate RTL simulation agrees within $2\text{–}8\%$ and preserves that ranking.<d-footnote>Modeling the systolic array, skewed loader, local SRAM banks, and HBM feeder in cycle-accurate SystemVerilog RTL.</d-footnote> On BF16 decode attention, however, the taller $128 \times 64$ array actually runs slower than $64 \times 64$.

To see why, picture one column of the array as a pipeline of $R$ rows taking $h$ cycles per row. When a reduction spans multiple folds, fold 1 enters at row $0$, accumulates the first $R$ products on its way down, and writes its running total into local SRAM at the bottom after

$$D = h R + 2\ \text{cycles}.$$

Fold 2 needs to pick up that running total from SRAM and add the next $R$ products to it. If fold 2 arrives at the top of the array before fold 1 has finished its trip down the column, the updated sum is not in SRAM yet (it is still in flight inside the array), so the top of the array must stall until those $D$ cycles elapse. In INT8 ($h = 1$), $D$ is $66$ cycles on $64$ rows and $130$ on $128$. In BF16 ($h = 3$), that transit time stretches to $194$ cycles on $64$ rows and $386$ cycles on $128$ rows, so doubling array height doubles the wait.

Large dense layers hide this wait naturally. Because an array has $C$ columns, it computes $C$ output columns at a time—one **output block**—so a matrix of width $N$ splits into $N / C$ independent output blocks ($Y_1, Y_2, \dots$). While fold 1 of $Y_1$ is traveling down the column, a wide dense layer ($N = 4{,}096$, giving $64$ blocks on $C = 64$ columns) simply works on fold 1 of dozens of other blocks; by the time the schedule circles back to $Y_1$ for fold 2, its sum has already landed in SRAM. Decode attention's score-by-value product is much narrower: each attention head produces an output vector of width $d_{\text{head}} = 128$, which is only $m = 128 / 32 = 4$ output blocks on a $32$-column BF16 array, each taking $\tau = 8$ cycles to issue. After just $m\tau = 32$ cycles, the array runs out of other blocks and returns to $Y_1$, long before $D = 194$ or $386$ cycles have passed. With only one running sum per output block ($S = 1$), the array sits idle on every fold waiting for the column to drain.

Addition is associative, however, so fold 2 does not actually need fold 1's result before it can start. Instead of waiting, the array can start fold 2 from zero and store its subtotal in a second SRAM slot, fold 3 in a third, and so on across $S$ rotating slots per output block, adding the $S$ independent subtotals together once at the end.<d-footnote>Maintaining $S$ copies uses no extra SRAM bandwidth. The first fold of each copy starts from zero instead of reading SRAM, which frees exactly $S$ read cycles to drain the completed sums of the previous block. Four BF16 sums on a $128 \times 32$ array require $6\text{ KB}$ of extra SRAM per array ($8\text{ KB}$ total in place of $2\text{ KB}$).</d-footnote> Because no slot is reused until $S$ folds later, launching folds back-to-back hides the column transit time. Running Qwen3-8B ($16$ users, $4{,}096$ context) in RTL simulation shows how $S$ restores the array ranking.<d-footnote>With $F$ folds per block, $m$ interleaved output blocks, tile spacing $\tau$, and rounded read-back latency $D' = \tau\lceil D/\tau \rceil$, the exact RTL fold time is $T_{\text{folds}} = \max\!\left(F m \tau,\;\; (\lceil F/S \rceil - 1)D' + ((F - 1) \bmod S + 1) m \tau\right)$.</d-footnote>

| Partial-sum slots $S$ | $64 \times 64$ RTL (tok/s) | $64 \times 64$ Model (tok/s) | $128 \times 64$ RTL (tok/s) | $128 \times 64$ Model (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| Unchecked (no wait) | 263.0 | 263.0 | 328.5 | 328.5 |
| **1 sum** | **200.3** | **193.2** | **142.5** | **147.3** |
| 2 sums | 263.0 | 260.3 | 232.1 | 240.0 |
| **4 sums** | **263.0** | **261.0** | **328.5** | **328.5** |

At $S = 1$, the $128 \times 64$ array drops $57\%$ below its unchecked speed and trails $64 \times 64$. At $S = 4$, it recovers its full $328.5\text{ tok/s}$. The same hazard appears in Qwen4-35B-A3B at batch $1$ inside its four small per-layer residual-mixing matrices, which have only $m = 1$ output block and need up to $S = 8$ slots.

## Refresh, process corners, and SRAM margins

Even when the arrays and local SRAM are balanced, off-chip DRAM introduces periodic stalls that account for the remaining $2\text{–}8\%$ slowdown on expert INT8 matrix multiplies. Because DRAM stores each bit as charge on a leaky capacitor, all HBM4 channels must periodically pause for **all-bank refresh** to rewrite their cells, blacking out transfers for $490\text{ ns}$ every $3.9\ \mu\text{s}$. Even though HBM4's average bandwidth exceeds the loaders' $0.68\text{ TB/s}$ draw, bridging that blackout plus $130\text{ ns}$ of refill latency without starving the arrays requires a decoupling **stream buffer** of at least

$$(490 + 130)\ \text{ns} \times 0.68\ \text{TB/s} = 422\ \text{KB}.$$

A $256\text{ KiB}$ buffer empties on every refresh, costing $6.9\%$ on experts ($41\%$ if channels refresh independently). Sizing the buffer to $512\text{ KiB}$ (adding $19\text{ mm}^2$ of flip-flops, for $38\text{ mm}^2$ total) eliminates the refresh stall.

Beyond DRAM refresh, qualifying a chip for fabrication means verifying that every block still works under worst-case manufacturing variation, voltage, and temperature (a single **sign-off corner**), rather than just typical conditions. Several physical effects sit outside the baseline VLSR-45 numbers and enter at sign-off.

Start with how much transistors slow down at worst-case manufacturing and temperature corners. Different transistor types degrade differently: the faster transistors driving the on-die bus slow down by $1.92\times$, whereas the lower-leakage standard cells used for the systolic arrays and vector lanes slow down by $3.0\text{–}3.5\times$. Running our baseline pipeline unchanged at that stricter corner would cut throughput to $174.9\text{ tok/s}$. Adding one pipeline stage to the BF16 array cell and switching to a more deeply pipelined floating-point unit recovers nearly the full clock speed while still fitting on the $840\text{ mm}^2$ die with dot-product tiles and $15\text{ MiB}$ of shared SRAM.<d-footnote>Lower-threshold bus drivers degrade by $1.92\times$ at the slow corner, whereas higher-threshold standard cells slow by $3.0\text{–}3.5\times$, stretching the baseline clock from $6.02\text{ ns}$ to $10.77\text{ ns}$ along the vector floating-point critical path. Adding one BF16 pipeline stage in the array and deepening the vector FPU pipeline recovers a $6.79\text{ ns}$ clock.</d-footnote>

On-die SRAM faces manufacturing variation at scale. Across $18\text{ MiB}$ (over $150$ million tiny 6-transistor bitcells), even a rare per-cell mismatch leaves roughly $190$ unreadable bits in a minimum-sized 45 nm 6T bitcell. Slightly upsizing the bitcell's transistors restores reliable reads and writes across the whole memory at a modest cost: $4.6\%$ more SRAM area and $+0.9\%$ token energy.<d-footnote>At the worst-case $85^\circ\text{C}$ fast-N/slow-P (FS) mismatch corner, the baseline 6T bitcell achieves only $4.8\sigma$ of static read margin versus the $6.4\sigma$ needed for $18\text{ MiB}$. Softening reads by lowering the wordline voltage by $0.1\text{ V}$ breaks cold-corner writes ($3.8\sigma$, $22{,}000$ failing bits). Widening the pull-down transistors from $205$ to $300\text{ nm}$ raises read margin to $7.0\sigma$ (conservative, as static noise margins overstate dynamic read failures by $10\text{–}100\times$ at 45 nm<d-cite key="toh2011sram"></d-cite>). The $+0.9\%$ energy cost includes level shifters between the $1.0\text{ V}$ SRAM and $1.1\text{ V}$ logic to prevent $12\text{–}14\times$ inverter leakage; running the whole SRAM at $1.1\text{ V}$ avoids level shifters but raises leakage enough to cost $+3.4\%$ token energy.</d-footnote>

At the edge of the die, off-chip HBM interfaces and power delivery add further overhead. Moving weights off-chip spends energy not just on the interposer wires, but in the serialization and clocking circuits at the die edge (the **HBM PHY**) that bridge the core clock to high-speed HBM4 pins, adding $13\text{ to }48\text{ mJ/token}$ and $10\text{ mm}^2$ of area.<d-footnote>Pricing only the $4\text{ mm}$ interposer wire ($0.25\text{ pJ/bit}$) omits the PHY packing $6\text{ ns}$ core words onto $8\text{ Gb/s}$ ($0.125\text{ ns}$) HBM4 pins. Measured parallel links consume $1.4\text{ pJ/bit}$ in 32 nm and $5.3\text{ pJ/bit}$ in 45 nm silicon-on-insulator (SOI) processes, yielding the $13\text{ to }48\text{ mJ/token}$ range.</d-footnote> Power delivery imposes a brief transient limit as well: waking all eight BF16 arrays on the same cycle causes a momentary supply-voltage dip across the package, which staggering their wake-up row by row along the activation wave eliminates for free.<d-footnote>Waking all eight arrays simultaneously (clock ungating) pulls an abrupt $8.9\text{ A}$ current step through package inductance, causing a $24\text{–}44\text{ mV}$ inductive first droop against a $27.5\text{ mV}$ budget.</d-footnote>

### Thermal limits

Every watt dissipated across the compute arrays, SRAM banks, on-die bus, and HBM stacks leaves the package as heat. That heat must conduct vertically through the silicon die, the thermal interface material, the metal heat spreader, and the heat sink into ambient air or liquid cooling, raising each block's silicon **junction temperature** $T_j$ above ambient in proportion to its local power density and the thermal resistance along the path.

Temperature feeds directly back into static power. As $T_j$ climbs, subthreshold transistor leakage increases exponentially and DRAM cells lose charge faster, forcing shorter refresh intervals—raising temperature from $25^\circ\text{C}$ to $85^\circ\text{C}$ adds $+7.3\%$ token energy on VLSR-45. Larger still is the uncertainty in HBM4 standby power: measurements across three idle H200 GPUs range from $6.1$ to $14.4\text{ W}$ per stack<d-cite key="olgun2026hbm"></d-cite> around our $9.9\text{ W}$ baseline, swinging total token energy by $-13\%$ to $+16\%$. Because extra leakage generates still more heat, temperature climbs until conduction into the heat sink balances total power at a self-consistent steady state—or hits the silicon's junction-temperature ceiling or board power limit, forcing clock throttling or stronger cooling.

To verify steady-state thermal feasibility, VLSR optionally couples its per-block power map to **HotSpot**, a 3D package thermal solver that models heat spreading across the floorplan and iterates the temperature–leakage loop until every block's $T_j$ converges. During fast design-space sweeps—and throughout the architectural comparisons in this book—we hold $T_j$ fixed at $25^\circ\text{C}$ so candidate chips evaluate in seconds, then re-enable HotSpot when checking thermal sign-off.

Bringing all of these constraints together in one more conservative configuration puts Qwen4-35B-A3B at $16$ users at $300.1\text{ tok/s}$ and $206.1\text{ mJ/token}$, compared with $305.6\text{ tok/s}$ and $186.8\text{ mJ/token}$ on the VLSR-45 baseline.<d-footnote>This configuration combines the deeper-pipelined array with dot-product tiles, widened 6T SRAM cells, a $1.4\text{ pJ/bit}$ HBM PHY, and measured per-channel HBM standby power. It changes the architecture as well as the corner: with the original skewed loader the same assumptions need $898.5\text{ mm}^2$, more than the die has. Nothing here has been laid out as a whole chip.</d-footnote> Throughput barely moves because the slower corner and the tighter dot-product loader nearly cancel, while energy rises by $10\%$. Throughout Parts 2 through 4 we keep VLSR-45 as our reference baseline so comparisons stay consistent across chapters, and we return to this configuration for our final design in [Part 4](../vlsr).

## Open questions

Each hardware block here is synthesized at a single clock target and supply voltage rather than swept across the full energy-delay Pareto frontier of the arrays and vector lanes. HBM4 active and standby currents remain scaled from HBM3E until silicon measurements are published. Finally, because transistors scale faster than metal RC, on-die wiring should dominate even more strongly at 3 nm; extending these circuit characterizations beyond 7 nm remains open.

[Next, Part 2 (The Model) &rarr;](../model)
