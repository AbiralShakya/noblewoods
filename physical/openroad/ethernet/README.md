# KR4 MAC client DMA bridge

The hypothetical fabric designs place one full-duplex bridge per installed
`system.between` KR4 MAC port. The bridge connects the local DMA datapath to the
MAC in `fabric_direct_dram`, `fabric_edge`, `fabric_hbm`,
`fabric_hbm_hybrid_cache`, `fabric_hbm_in_package`, `fabric_speculative`,
`fabric_sram_mesh` and `fabric_wafer_sram`. Each uses the same 400 Gb/s MAC client
service. The HBM-in-package `system.within` link is a separate interface.

Both directions use the same rising-edge clock. Each beat packs
`{last, keep, data}` with one `keep` bit for each byte. The source holds the
beat and valid until accepted. An empty bridge accepts one beat even if the
sink is stalled. A full bridge holds that beat stable until the sink accepts
it and can accept its replacement on the same edge. Reset discards any
buffered beat. With both sides ready, TX and RX each transfer one beat per
cycle, with one clock from accept to delivery. The TX stage delivers a beat accepted from the local DMA to the packetizer.
The RX stage delivers a beat accepted from the receive frame release stage
to the local DMA. Frame release, receive validation, CDC, descriptors, queueing and
aggregate compute or memory intake belong to the surrounding endpoint. See
the [Ethernet service model](../../../docs/ETHERNET.md).

The full candidate uses a 64-byte beat per direction at 1 ns. The width
supports the 400 Gb/s service even when consecutive frames cannot share
a beat. An untagged frame containing `B` client payload bytes takes
`ceil(B / 64)` bridge cycles and occupies an average wire time of
`0.02 ns × (max(B, 46) + 38)`, including MAC overhead, preamble and average
interpacket gap. Over 1–1500 bytes the tightest wire time per bridge beat is
1.03 ns at 65 bytes. The bridge serves 62.5 GB/s per direction on a continuous
sequence of 1500-byte frames under the ready/valid conditions above. The
MAC wire service and any downstream intake limit still govern delivered
payload rate.

The testbench sends two consecutive 1500-byte frames followed by 65- and
46-byte frames in each direction. It checks byte order, keep and last,
stability under independent stalls, accept-to-deliver latency, and sustained
bytes per cycle. The timing fixture models the registered launch and capture
points of both neighbors. Its SDC times the forward beat and valid paths
and the reverse ready paths at the same 1 ns period. With OpenROAD-flow-scripts
and its tools on the path, run
`bash characterize.sh FLOW_DIRECTORY BEAT_BYTES WORK_DIRECTORY OUTPUT_DIRECTORY`.
Use 8 bytes for the 1/8-width routing probe and 64 bytes for full timing.
Check the routed SPEF and final setup, hold and DRC reports for the exact
width before using the RTL cycle count as physical timing evidence.

## Routed timing and one-way startup

The 64-byte bridge in the 360 µm square timing fixture met the 1 ns period
with +0.487693 ns worst setup slack and +0.068366 ns worst hold slack. Both
setup and hold had zero total negative slack and zero violating endpoints.
The detailed router reported zero design-rule violations. This run used
OpenROAD 26Q4-2853-g93e80ffb10 and Yosys 0.68+post a5af9d690 with the
Nangate45 typical library and extracted signal parasitics.

For a one-way transfer, the source rank incurs one TX stage and the
destination rank incurs one RX stage. The resulting DMA startup is
`(1 TX cycle + 1 RX cycle) × 1 ns/cycle = 2 ns`. The characterization
covers a ready/valid beat delivered to a ready sink. The independent stall
checks verify stable retention under backpressure. Port count and per-rank
compute and memory intake are outside this timing measurement.

## 40GBASE-KR4 coded-idle rail work

The nominal circuit simulation uses 45 nm VTG NMOS and PMOS models, five 1 V rails, 27 °C,
and a directly connected 100 Ω differential load. It drives complementary
2 ps edges at 10.3125 GBd. Generate a stream of IEEE 802.3 Clause 82 all-idle
blocks with on-wire sync bits `10`, block type `0x1E` sent least-significant
bit first, and eight seven-bit zero idle codes. Scramble the 64-bit payloads
continuously across the aggregate stream using `1 + x^39 + x^58` with
all-ones initial history. Stripe successive complete blocks across four
lanes. Drive the first three blocks of each lane in separate runs and use
the first block for circuit startup. The sequences fall between markers.

Check each buffered clock evaluation for the expected differential sign
at half UI and the 0.5 V rising crossing. Check reset at or below 0.2 V and
require the expected output at or above 0.8 V and its complement at or below
0.2 V through the falling 0.8 V clock crossing, with at least two strictly
interior samples. Use a 0.5 ps output strobe. Reduce signed source work
(`−∫ V I dt / Δt`) over 6.4–12.8 ns and 12.8–19.2 ns on each rail and sum
the transmitter including termination, six data predrivers, fixed-reference
sampler, reference replicas and ladder, and local clock buffer. The lane
means in watts were 0.020202605496570252, 0.020221405781142017,
0.020215277333315594 and 0.020193852874408606. Their equal-window mean is
0.020208285371359117 W. Across all four lanes the nominal and fine runs
checked 1056 decisions (132 per run). The fine mean was
0.020208295723600115 W and the largest per-lane change was 0.633 ppm.

The simulator was Spectre 21.1.0.582.isr14. The sealed input manifest
SHA-256 is `7c100c9aca521462d8b0a37df0d6b1275d72cd60185040fdc740c36b79d7d6cb`.
The `NMOS_VTG.inc` and `PMOS_VTG.inc` input SHA-256 values are
`62b301162a0889e52fd0ce590b9e5b6393a507c96b7a4825e4721143bd9a8197` and
`c72fa9eff863aa40260e68c3226324e24ee9bbb4825c9ccfd63ee2c76aae44b1`.
The installed evaluator uses the reduced scalar, with no simulator or
model-card dependency.

This is the energized idle of a paired analog TX/RX lane in one direction.
On the homogeneous full-duplex ring, each rank owns one TX and one RX
per lane per port. This puts 0.08083314148543647 W on each four-lane port
and approximately 0.16166628297087294 W on each rank with two ports.
Complete PHY standby still needs the actual routed electrical load, full
receiver and adaptation, PLL/CDR and upstream clocks, shared references,
PCS and MAC. The ideal 0.36 pJ/MAC-bit alternating-pattern test load is
referenced to a de-energized termination. Traffic energy above energized
idle requires matched active and idle rail work on the same hardware.

## FEC-disabled 40GBASE-KR4 registered endpoint design

TX MAC/RS accepts four ordered 64-bit data/control candidates per
156.25 MHz beat and updates running parallel CRC in the first stage.
The next register takes Clause 82 encoding and serial-equivalent parallel
scrambling in block order and maps consecutive 66-bit words to lanes
0–3. The third register loads four lane PMA words. The gearbox sends
six 11-bit groups per lane at 937.5 MHz inside the 66 UI wire slot.
At the peer, the inverse gearbox captures the last bit at the closing
boundary. The direct alternating-pattern probe supplies the observational
phase of 7/8 UI for the tagged schedule. The residue of 1/8 UI to the
ideal closing edge models sampling placement and supplies no measured
setup margin or absolute PMD delay.

On the already trained, equal-lane model the first RX register releases
aligned words through retained deskew FIFOs. The second takes ordered PCS
descrambling and decode. The third validates the running FCS and releases
the frame at the MAC boundary. The packet timing model separately handles
wire serialization, modeled channel flight, DMA and client tail. The
endpoint delay estimate for this hypothetical pipeline is six register
intervals at 6.4 ns each (38.4 ns).
Clause 74 is disabled and adds zero stages. The tagged schedule reserves
a shared marker slot after every 16,383 lane blocks. The nominal MAC
service coefficient used by the fabric evaluator is before this periodic
marker overhead. Physical digital timing closure, gearbox clocks, CDR,
bit slip, lane skew and deskew residency beyond the ideal registered beat
still require implementation evidence.
