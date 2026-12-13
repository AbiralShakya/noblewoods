# Collective backend: ASTRA-sim 2.0 and alpha-beta (`noblewoods/backends/astrasim.py`)

Slot: **collective**. Given a collective, its size, the NPU count, the topology and the
link parameters, return the collective's time, labelled with the model that produced it,
plus the bytes each rank injects and the links each byte crosses, which the evaluator turns
into energy with its own pJ/bit.

## What ASTRA-sim is and which parts we use

[ASTRA-sim 2.0](https://github.com/astra-sim/astra-sim) (Won et al., ISPASS 2023,
arXiv:2303.14006) simulates distributed training/inference as three layers:

- **workload layer**: one MLCommons [Chakra](https://github.com/mlcommons/chakra) execution
  trace (`.et`, protobuf) per NPU: compute, memory and communication nodes with dependencies;
- **system layer**: turns each collective into an algorithm (ring, direct, halving-doubling,
  double binary tree), splits it into chunks, and schedules phases over the network
  dimensions (all-reduce over several dimensions: reduce-scatter up the dimensions,
  all-reduce in the last, all-gather back down);
- **network layer**: here the *analytical* backends of
  [astra-network-analytical](https://github.com/astra-sim/astra-network-analytical):
  - `congestion_unaware`: each message takes `hops * latency + size / bandwidth`
    (cut-through, one serialisation) and never waits for another message. Supports
    multi-dimensional topologies built from Ring, Switch and FullyConnected.
  - `congestion_aware`: links are queued resources; a message is serialised on every link
    of its route in turn (store-and-forward at message granularity). **1-D topologies only**
    (`Helper.cpp`: "only support 1-dim topology"); its Ring aborts on 2 NPUs
    (`Device.cpp:51`, `!connected(id)`: the pair is connected twice).

`collective_time` uses these two. ASTRA-sim's ns-3 backend (packet-level RDMA) is built
optionally and used for one cross-check below; Garnet and htsim are not used.

## Which model answers (`backend="auto"`)

The analytical ASTRA-sim reproduces the closed form of its own algorithm wherever the two
make the same assumptions (see the validation section), so it adds information only where
link sharing decides the time, and it cannot express two things real systems do. `auto`
(`pick_model`) therefore picks per case:

| topology | all-reduce / all-gather / reduce-scatter | all-to-all | p2p |
|---|---|---|---|
| switch | ASTRA-sim `congestion_unaware` (= cut-through closed form; ring steps never share a link) | closed form (exact for uniform traffic on a non-blocking switch: uplink-bound) | closed form |
| fully connected | ASTRA-sim `congestion_unaware` (one link per pair; both backends equal the closed form) | same | closed form |
| ring | closed form, **both directions** | ASTRA-sim `congestion_aware` (links shared; closed form for 2 chips) | closed form |
| torus2d / torus3d | closed form, **both directions on every axis at once** | closed form (busiest-link bound) | closed form |
| mesh2d | closed form (no wraparound) | closed form | closed form |

Why not ASTRA-sim for the ring/torus collectives: its ring algorithm sends each chunk one way
(with one queue per dimension every chunk goes clockwise, `QueueLevelHandler.cc`) and its
hierarchical all-reduce handles one torus dimension after another. TPU ICI collectives use
both directions of every axis at once (the scaling book's AllGather on a 2-axis torus is
V / (W_bidir x 2)), so ASTRA-sim's times are up to 2d x too long for d axes: on a 16x16 torus
at 45 GB/s a 64 MiB all-gather takes 1.515 ms in ASTRA-sim and its closed form, 0.387 ms with
both directions on both axes, against the book's 0.373 ms (which leaves out latency and the
(p-1)/p factor). `backend="congestion_unaware"` still returns ASTRA-sim's number, with a
warning, and every ring/torus/mesh result carries `alpha_beta_bidirectional_s`.

Why not ASTRA-sim for all-to-all on a switch: the aware backend adds message-granularity
store-and-forward (+1/(p-1) of the uplink time, +14% at 8 NPUs), the unaware backend drops the
uplink limit altogether (0.14x at 8 NPUs), while the closed form is exact for uniform traffic.
For torus all-to-all, ASTRA-sim's only multi-dimensional backend runs one axis at a time with
no contention (between 0.02x and 6x of the busiest-link bound in the sweep).

`backend="alpha-beta"` forces the closed form real systems run; `"congestion_aware"` /
`"congestion_unaware"` force ASTRA-sim (mesh2d and p2p fall back to the closed form with a
warning: ASTRA-sim cannot express them). `alternatives=True` adds the other models' times.

## How we drive ASTRA-sim

1. **Chakra trace**: one `COMM_COLL_NODE` per rank (or a whole node list, see the decode
   example), written by this module run as a script under the install's venv
   (`python -I astrasim.py write-et spec.json`) with Chakra's `et_def.proto` as compiled by
   ASTRA-sim's build. The Noble Woods environment needs no protobuf.
2. **Sizes**: ASTRA-sim divides sizes with integer division (`Ring.cc`:
   `msg_size = data_size / nodes_in_ring`), so a size that is not a multiple of p loses its
   remainder silently. `astra_sim_bytes` gives ASTRA-sim the nearest multiple of p (powers of
   two are unchanged; 1 KiB over 72 NPUs becomes 1008 B); results record `simulated_bytes`
   and warn when it differs. All-gather's Chakra `comm_size` is the per-rank input shard
   (`Ring.cc`: `final_data_size = data_size * nodes_in_ring`); the module converts.
3. **Network YAML** in **1 ps ticks**: ASTRA-sim's ticks are integers it calls ns, and every
   message time is truncated to a whole tick (`EventTime = uint64_t`). The module feeds latency
   in ps and bandwidth in bytes per ps, so truncation and the endpoint delay fall to < 1 ps per
   message (ASTRA-sim then matches its closed form to within 1e-5; at ns ticks small messages
   lost their whole serialisation time). Its "GB/s" is GiB per 1e9 ticks
   (`common/NetworkFunction.cpp`: `bw_GBps * (1 << 30) / (1'000'000'000)`).
4. **System JSON** = `SINGLE_CHUNK_SYSTEM` plus the algorithm per collective: ring on ring,
   switch and torus dimensions; direct (all peers at once) on fully connected networks and
   for every all-to-all.
5. Run `AstraSim_Analytical_Congestion_{Aware,Unaware}` in a private temp dir with
   `--logging-folder` inside it, parse `sys[i] finished, N cycles` for every rank, return the
   slowest rank. A non-zero exit or a missing rank raises `AstraSimError` (an implementation
   list whose length differs from the number of dimensions makes ASTRA-sim exit 0 without
   simulating, which this catches).

`SINGLE_CHUNK_SYSTEM` (simulator knobs, recorded in every result; numbers from
`data/astrasim/chunking_sensitivity.json`, made by `validation/astrasim/sensitivity.py`):

| key | value | why |
|---|---|---|
| `preferred-dataset-splits` | 1 | whole message as one chunk, as the closed forms assume. With S chunks and one in flight the chunks run one after another and the latency term is multiplied by S (8-GPU switch, 1 KiB all-reduce: 4.0x at S=4). |
| `active-chunks-per-dimension` | 1 | in `congestion_unaware`, chunks in flight together on the same links each get the full bandwidth (8-GPU switch, 256 MiB all-reduce, S=4 with 2 in flight: 0.51x the closed form; 4x4 torus: 0.40x). With the aware backend the same chunking hides store-and-forward: 1.02x instead of 1.995x. |
| `endpoint-delay` | 1 tick = 1 ps | 0 aborts the simulator (`EventQueue.cpp:33`: assertion `current_event_list.get_event_time() > current_time` failed). ASTRA-sim's example value, 10 ns, adds 150 ns to a 54.8 us 8-NPU ring all-reduce. |
| `local-mem-bw`, `peak-perf` | absent | ASTRA-sim converts them assuming ns ticks (`PacketBundle.cc:55`), so at ps ticks they would be mis-scaled; the evaluator prices reduction compute and memory itself. |
| `collective-optimization` | `localBWAware` | hierarchical all-reduce over dimensions (RS ... AR ... AG). |
| `scheduling-policy` | `LIFO` | one collective per run, nothing to order. |

## Conventions

- **`bytes`** is the per-participant buffer of nccl-tests and of `ir.Op.collective_bytes`:
  all_reduce buffer; all_gather *output*; reduce_scatter *input*; all_to_all send buffer (n/p
  to each rank); p2p the message. `nccl_bytes_from_ir(op, npus)` passes it through.
- **Links** (`spec.Interconnect`): bandwidth of one link, one direction; `latency_us` the
  one-way latency of one link traversal; a switched route is 2 traversals, a ring/torus/mesh
  hop is 1. `link_params(system, npus)` (a `SystemSpec`, or an `Interconnect` plus `chips=`)
  bundles a chip's `links_per_chip` evenly into the links each model has: one uplink on a
  switch (B200: 18 x 50 GB/s = 900 GB/s), two per ring/torus/mesh axis (TPU v6e: 4 links,
  100 GB/s each), and on a fully connected system `links_per_chip / (chips - 1)` per pair,
  from the **system's** chip count, whatever the collective's size (Gaudi 3: 21 ports over 7
  peers = 3 x 25 GB/s = 75 GB/s per pair, also for TP=4; MI300X: 7 links over 7 peers = 64
  GB/s per pair). Missing numbers or links that do not split evenly raise.
- **Shape**: `interconnect_args(system, npus)` passes `Interconnect.dims` only when they cover
  exactly the collective's chips; a group inside a larger torus/mesh passes its own `dims`
  (its shape depends on placement). Otherwise `default_dims()` (the most square factorisation,
  every axis >= 2), recorded in the result.
- **p2p** assumes neighbouring chips (1 traversal, 2 through a switch) unless `p2p_hops` is
  given, and says so in `warnings`.

## Closed forms (`alpha_beta_time`, `realistic_alpha_beta_time`)

n bytes, p chips, B per-link bandwidth, a per-traversal latency; axis i has k_i chips; d axes.

| topology | AR / AG / RS, ASTRA-sim's algorithm (`alpha_beta_time`) | AR / AG / RS as real systems run them (`realistic_alpha_beta_time`) | all-to-all (direct, minimal routing) |
|---|---|---|---|
| ring, torus | one direction, axes one after another, data shrinking n_i: RS = sum_i (k_i-1)/k_i n_i/B + (k_i-1)a; AG mirrors; AR = RS + AG | both directions, every axis at once: AG, RS = (p-1)/p n/(2dB) + sum_i floor(k_i/2) a; AR twice | sum_i floor(k_i/2) a + max(max_i n floor(k_i^2/4)/(2k_i), (p-1)/p n/(2d)) / B |
| mesh2d | same as ring (a line with traffic both ways is no faster: its end chips have one link) | every axis at once: (p-1)/p n/(dB) (corner chips have d links) + sum_i (k_i-1) a | sum_i (k_i-1) a + max(max_i n floor(k_i^2/4)/k_i, (p-1)/p n/d) / B |
| switch | ring: AR 2(p-1)/p n/B + 2(p-1) 2a; RS, AG (p-1)/p n/B + (p-1) 2a | same (one uplink: directions and axes do not apply) | 2a + (p-1)/p n/B |
| fully connected | direct: RS, AG a + (n/p)/B; AR 2a + 2(n/p)/B | same | a + (n/p)/B |
| p2p | h a + n/B (h = `p2p_hops`, default neighbours) | same | |

`hops()` and `wire_bytes()` give wire energy = `npus * wire_bytes * hops * 8 * pJ/bit`:
`wire_bytes` 2(p-1)/p n for all-reduce, (p-1)/p n for the others (whichever schedule moves
them), n for p2p; `hops` 1 for neighbour schedules (2 through a switch), the mean
shortest-path distance for direct all-to-all (ring/torus axis floor(k^2/4) per chip, mesh
axis (k^2-1)/3 per chip, averaged over the p-1 destinations). For torus all-to-all these
describe the direct algorithm, not ASTRA-sim's dimension-by-dimension one.

## Example link points (`validation/astrasim/link_points.json`)

| point | B per link per direction | latency per traversal | sources and derivation |
|---|---|---|---|
| `h100_nvlink4_nvswitch` | 450 GB/s | 205.5 ns (upper bound, in `assumptions`) | NVIDIA H100 architecture whitepaper p.47: "25 GB/sec effective bandwidth in each direction. H100 includes 18 fourth-generation NVLink links" -> 18 x 25 = 450 GB/s per GPU into the NVSwitch fabric. Latency: MSCCL++ (Hwang et al., ASPLOS '26) Table 1 "NVLink Latency (ns) \| 822", measured by nvbandwidth on 8x H100. nvbandwidth's `ptrChasingKernelSM` (kernels.cu:311, `p = p->next`) times dependent remote loads: a request GPU->switch->GPU and a response back, 4 traversals plus a remote HBM read, so one traversal is at most 822 / 4 = 205.5 ns. NVIDIA publishes no NVLink/NVSwitch latency. |
| `tpu_v5e_ici` | 45 GB/s | 1 us (rule of thumb, in `assumptions`) | Austin et al., *How to Scale Your Model* (Google DeepMind 2025) Part 2: "TPU v5e \| 4.5e10" one-way bytes/s per ICI link; Part 3: per-hop latency "is typically around 1us" (the same source measured a 3-hop case at ~8 us). Google's v5e page gives "400 GBps" bidirectional per chip over "4" ICI ports, i.e. 50 GB/s one way per port, 11% above 4.5e10. Per the book, a v5e pod is one 16x16 torus with wraparound only on axes of 16, so smaller slices (2x4, ...) are meshes. |
| `probe_geomean` | 142.3 GB/s | 453 ns | geometric mean of the two in each coordinate: a held-out point for the cache's linearity check, not hardware |

The sweep applies every point to every topology. Only (switch, H100 point) and (torus2d
16x16, v5e point: one pod) describe real systems; the 512-chip 16x32 torus exceeds a v5e pod
and every other combination is hypothetical, there to show how the models disagree.

## Validation: ASTRA-sim against its own closed form

`validation/astrasim/sweep.py` ran 10,032 simulations in 1408 s on 4 vCPUs (code commit `4ea7f52`, 1 ps ticks): 4 collectives x 5 topologies x 10 NPU counts (2, 4, 8, 16, 32, 64, 72, 128, 256, 512; torus shapes from `default_dims`, e.g. 72 = 8x9 and 3x4x6, 512 = 16x32 and 8x8x8) x 11 sizes (1 KiB..1 GiB, x4 steps, rounded to multiples of 72 for 72 NPUs) x 3 link points, on both backends where the topology allows. 132 cases ASTRA-sim cannot run are recorded, not filled in (the aware Ring on 2 NPUs). rel err = (ASTRA-sim - closed form of its own algorithm) / closed form. Full tables: `data/astrasim/error_table.md`; runs, fits and provenance: `noblewoods/backends/astrasim_data/collectives_sweep.json`. **Bold** = what `auto` returns from ASTRA-sim (other rows are alternatives).

| topology | collective | ASTRA-sim backend | median | min .. max | median at >= 64 MiB |
|---|---|---|---|---|---|
| ring | AR, AG, RS | unaware | +0.0% | +0.0% .. +0.0% | +0.0% |
| ring | AR, AG, RS | aware | +0.0% | +0.0% .. +0.0% | +0.0% |
| ring | all-to-all | **aware** | -0.3% | -37.4% .. +50.0% | +3.0% |
| ring | all-to-all | unaware | -49.8% | -100.0% .. +100.0% | -99.2% |
| switch | AR, AG, RS | **unaware** | +0.0% | +0.0% .. +0.0% | +0.0% |
| switch | AR, AG, RS | aware | +20.3% | +0.0% .. +100.0% | +98.2% |
| switch | all-to-all | aware | +1.1% | -0.1% .. +100.0% | +2.4% |
| switch | all-to-all | unaware | -65.9% | -99.8% .. +0.0% | -97.5% |
| fully connected | all four | **unaware** | +0.0% | +0.0% .. +0.0% | +0.0% |
| fully connected | all four | aware | +0.0% | +0.0% .. +0.0% | +0.0% |
| torus2d | AR, AG, RS | unaware | +0.0% | +0.0% .. +0.0% | +0.0% |
| torus2d | all-to-all | unaware | -3.8% | -97.6% .. +299.9% | -74.9% |
| torus3d | AR, AG, RS | unaware | +0.0% | +0.0% .. +0.0% | +0.0% |
| torus3d | all-to-all | unaware | +0.0% | -62.5% .. +499.7% | +24.6% |

All-to-all by NPU count (median over sizes and link points):

| topology | 2 | 4 | 8 | 16 | 32 | 64 | 72 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|---|---|
| ring (aware) | n/a | +40.1% | +10.2% | -0.2% | -0.4% | -1.0% | -1.2% | -1.5% | -1.5% | -1.8% |
| switch (aware) | +80.3% | +28.6% | +12.5% | +5.9% | +2.9% | +1.4% | +1.3% | +0.7% | +0.3% | +0.2% |
| torus2d (unaware) | n/a | +201.1% | +36.5% (2x4) | +0.0% (4x4) | -45.6% | -50.3% | -54.6% (8x9) | -66.2% | -62.8% | -71.3% (16x32) |
| torus3d (unaware) | n/a | n/a | +287.6% (2x2x2) | +100.5% (2x2x4) | +61.9% | +28.8% | +0.0% (3x4x6) | -25.1% | -31.0% | -36.0% (8x8x8) |

ASTRA-sim (one direction, axes one after another) over the closed form with both
directions on every axis at once, which is what `auto` returns for these rows (median at
>= 64 MiB over the link points):

| topology | collective | 2 | 4 | 8 | 16 | 32 | 64 | 72 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ring | all_reduce | 2.00x | 2.00x | 2.00x | 2.00x | 2.00x | 2.00x | 2.00x | 2.00x | 2.00x | 2.00x |
| ring | all_gather | 2.00x | 2.00x | 2.00x | 2.00x | 2.00x | 2.00x | 2.00x | 2.00x | 2.00x | 2.00x |
| torus2d | all_reduce | n/a | 3.99x | 3.99x | 3.99x | 3.99x | 3.98x | 3.98x | 3.98x | 3.97x | 3.95x |
| torus2d | all_gather | n/a | 3.99x | 3.99x | 3.99x | 3.99x | 3.98x | 3.98x | 3.98x | 3.97x | 3.95x |
| torus3d | all_reduce | n/a | n/a | 5.98x | 5.97x | 5.97x | 5.96x | 5.96x | 5.95x | 5.94x | 5.93x |
| torus3d | all_gather | n/a | n/a | 5.98x | 5.97x | 5.97x | 5.96x | 5.96x | 5.95x | 5.94x | 5.93x |

### Why they differ

1. **Same assumptions, same answer.** Ring, torus and fully connected all-reduce /
   all-gather / reduce-scatter, and switch ring collectives on `congestion_unaware`, agree
   with the closed form to within 1e-5 (the 1 ps endpoint delay per message). This checks
   both implementations against each other (sizes, units, hop counts); it does not validate
   either against hardware.
2. **Switch on `congestion_aware`: +1 bandwidth term.** The aware backend serialises each
   whole message on the NPU->switch link and again on the switch->NPU link, so a ring
   collective pays its bandwidth term twice (the test suite checks aware = closed form +
   bandwidth term). A real NVSwitch forwards packets, which the ns-3 check below confirms.
3. **All-to-all on the aware backend: errors both ways, three causes.** (a) Store-and-forward
   of whole messages along multi-hop routes adds one message's serialisation per extra hop
   (positive; on the switch exactly +1/(p-1) at large sizes). (b) On a ring, messages at
   distance exactly p/2 all go clockwise (`Ring.cpp` goes anticlockwise only when strictly
   shorter), so the busiest link carries more than the even-split bound (positive; +25% at 8
   NPUs from the ties alone). (c) The closed form adds the farthest message's latency to the
   bandwidth time, while the simulator overlaps one with the other (negative, largest where
   the two terms are comparable). The previous ns ticks added a fourth (truncation of small
   messages' serialisation to 0 ns); 1 ps ticks remove it.
4. **Unaware all-to-all on 1-D networks** gives every concurrent message the full link
   (0.14x the uplink bound on an 8-NPU switch): not usable.
5. **Torus all-to-all: different algorithms, neither validated.** ASTRA-sim runs one
   all-to-all per axis, each moving (k_d-1)/k_d n with no contention (bandwidth time
   sum_d (n/k_d)/B); the closed form bounds a direct all-to-all with minimal routing by its
   busiest link, max_d n floor(k_d^2/4)/(2 k_d)/B. With k_d = 2 ASTRA-sim is slower (2x2x2: 1.5
   vs 0.25 n/B), at k_d = 4 they coincide, at k_d >= 8 ASTRA-sim is faster (8x8x8: 0.375 vs
   1.0 n/B) because it ignores contention.

### Packet-level cross-check (ns-3, 8-GPU switch, H100 point): qualitative

`validation/astrasim/ns3_crosscheck.py` (`data/astrasim/ns3_crosscheck.json`; `WITH_NS3=1`
in the installer) runs the same Chakra traces through ASTRA-sim's ns-3 backend, a
packet-level RDMA network with ASTRA-sim's example ns-3 settings (1000-byte payloads, its
congestion control and buffers, unchanged; ECN map entries for this link speed copied from its
fastest entry). Fitting T = L + s n through 1 MiB and 16 MiB (two points per collective, one
topology: qualitative, not calibrated factors):

| collective | ns-3 slope / closed form | aware slope / closed form | ns-3 intercept / closed form | 16 MiB: ns-3 / aware / unaware / closed form (us) |
|---|---|---|---|---|
| all-reduce | 1.00x | 2.00x | 1.94x | 76.2 / 136.2 / 71.0 / 71.0 |
| all-gather | 1.00x | 2.00x | 1.94x | 38.1 / 68.1 / 35.5 / 35.5 |
| all-to-all | 0.90x | 1.14x | 2.01x | 30.2 / 37.7 / 5.1 / 33.0 |

A packet network serialises once (the aware backend's 2x bandwidth term on the switch is
its message granularity), and its all-to-all lands near the uplink bound (closed form and
aware), far from the unaware backend. ns-3's latency is ~2x because ASTRA-sim's ns-3 frontend
signals the receiver at the sender's queue-pair completion (`qp_finish` in
`network_frontend/ns3/entry.h` calls both `notify_sender_sending_finished` and
`notify_receiver_receive_data`), i.e. after the last ACK. The 0.90x all-to-all slope (faster
than the uplink allows) was not traced.

## Cached table (`run=False` or ASTRA-sim not installed)

`noblewoods/backends/astrasim_data/collectives_sweep.json` (package data) stores every run.
With one chunk an ASTRA-sim time is a sum of per-message latency and serialisation terms
along the critical path, so for each (backend, op, topology, shape, size) the sweep fits
`T = c_alpha * a + c_beta * n / B` by least squares over the three link points.
`cached_time()` interpolates `c_alpha`, `c_beta` linearly in log2(size) between neighbouring
grid sizes and evaluates them at the requested (a, B). Shapes: 2, 4, 8, 16, 32, 64, 72, 128,
256, 512 NPUs (TP=2, TP=4, NVL72 included; torus shapes that cannot be formed are absent);
sizes 1 KiB..1 GiB. Outside them it raises `LookupError` telling the caller to install
ASTRA-sim or use the closed form; it never extrapolates. Results say
`source: astrasim-cache-interpolated:<backend>`, carry their group's measured errors, and warn
when (a, B) lies outside the swept box.

Measured on the sweep: refitting on two link points and predicting the third, 3,334 of the 3,344 (backend, op, shape, size) groups are within 0.48%; the other 10 are aware all_to_all on ring at mid sizes, where latency and serialisation overlap and time stops being linear in (a, 1/B): up to 5%. Predicting each interior grid size from its neighbours (a 16x span) is within 0.0012% except aware all-to-all (up to 21%).

Against live runs the sweep never made (`validation/astrasim/holdout.py`, `data/astrasim/cache_holdout.json`: odd powers of two 2 KiB..512 MiB, 8, 64, 72, 512 NPUs, both cited link points, every backend/op/topology except aware all-to-all at 512 NPUs, which needs 1.8 GB and ~50 s per run): 2,500 runs, median error 5e-7 (99th percentile 7e-5), 99.5% within 1%, 2 above 5% (worst -11.7%: aware all_to_all on a 72-NPU ring at 131072 B).

## Software stacks: measured efficiency and per-operation floor (`stack=`)

This section describes the offline comparison API. Design evaluation prices the declared interconnect's
bandwidth and latency through its selected topology and reports its physical scope.

The network models time the links; a software stack adds a per-operation floor (kernel
launch, synchronisation, framework dispatch) and reaches only part of the links' bandwidth.
`collective_time(..., stack=...)` takes both from a measured stack (`load_stacks()`, package data
`astrasim_data/measured_stacks.json`): the links run at `bandwidth_efficiency` x their stated
bandwidth and the operation pays `fixed_latency_s` on top, both per (collective, GPU count),
with their source. A collective or group size the stack did not measure raises; nothing is
carried over. Without a stack every result carries a "network only" warning.

**NCCL 2.29.3 on four A100-SXM4-80GB GPUs**
(stack `nccl-2.29.3_torch-2.14.1_a100-sxm4-80gb_nv4`).
The measurements cover 114 all-reduce and all-to-all cases from 1 KiB to 1 GiB
with groups of two and four GPUs. The topology inspection reports NV4 between every GPU pair.

Link model: fully connected, 4 links x 25 GB/s per direction per pair (the A100 preset's
`link_bandwidth`, NVIDIA's whitepaper; NV4 from `nvidia-smi topo`), so 100 GB/s per pair for
any group size (`link_params` bundles `links_per_chip / (chips - 1)` per pair). Direct
algorithms then reach (p-1) x 100 GB/s bus bandwidth.

| | all-reduce, 2 GPUs | all-reduce, 4 GPUs | all-to-all, 2 GPUs | all-to-all, 4 GPUs |
|---|---|---|---|---|
| bandwidth efficiency (bus bandwidth at 1 GiB / link model) | 0.736 | 0.738 | 0.664 | 0.679 |
| per-operation floor (median at <= 64 KiB) | 45.5 us | 54.8 us | 41.5 us | 48.4 us |

The floor is measured end to end through `torch.distributed`, so it contains the link
latency (not stated for NVLink3): use `link_latency_s=0` with this stack.

Model (floor + link model at the effective bandwidth) against every measured case. The
efficiency is fitted at 1 GiB and the floor at <= 64 KiB, so only the 128 KiB..256 MiB band is
held out:

| collective | GPUs | size band | cases | median error | max abs error |
|---|---|---|---|---|---|
| all_reduce | 2 | <= 64 KiB (floor fit) | 16 | +0.2% | 11.0% |
| all_reduce | 2 | 128 KiB..256 MiB (held out) | 28 | -1.8% | 28.0% |
| all_reduce | 2 | 1 GiB (efficiency fit) | 2 | +0.3% | 0.7% |
| all_reduce | 4 | <= 64 KiB (floor fit) | 8 | +0.3% | 18.7% |
| all_reduce | 4 | 128 KiB..256 MiB (held out) | 14 | -4.8% | 22.3% |
| all_reduce | 4 | 1 GiB (efficiency fit) | 1 | +0.8% | 0.8% |
| all_to_all | 2 | <= 64 KiB (floor fit) | 8 | +0.2% | 12.5% |
| all_to_all | 2 | 128 KiB..256 MiB (held out) | 20 | -1.7% | 34.3% |
| all_to_all | 2 | 1 GiB (efficiency fit) | 2 | +0.5% | 0.6% |
| all_to_all | 4 | <= 64 KiB (floor fit) | 4 | +0.3% | 6.9% |
| all_to_all | 4 | 128 KiB..256 MiB (held out) | 10 | -1.3% | 20.9% |
| all_to_all | 4 | 1 GiB (efficiency fit) | 1 | +1.2% | 1.2% |

Without the stack (efficiency 1, no floor) the link model predicts 5.1e-05x to 0.74x the
measured times (median 0.16x): the floor dominates below ~1 MiB, the efficiency above.
This is one node, one NCCL version and two group sizes; other systems need their own stack.

## Decode step example (TP=8 / EP=8, Chakra trace)

`validation/astrasim/decode_step.py` builds one decode step's collectives for
Mixtral-8x7B-v0.1 (`config.json` at Hugging Face revision `fc7ac94`, sha256 recorded, copy in
`validation/astrasim/`: hidden_size 4096, 32 layers, 8 experts, top-2, bfloat16) as
`noblewoods.ir.Op` collectives, turns them into a 128-node Chakra trace with `trace_from_ir`,
and runs it through ASTRA-sim where it can model the network. Layout (one consistent choice,
stated in the output): 8 chips; attention TP=8 and MoE EP=8 on the same chips
(`Parallelism(tp=8, ep=8).chips == 8`). Per layer, for `batch` tokens: all-reduce of the
attention output (batch x 4096 x 2 B), MoE dispatch and combine all-to-alls ((batch/8) x 2 x
4096 x 2 B per chip, balanced routing assumed), all-gather re-replicating the MoE output.
Communication only: no compute, no overlap. Times per decode step, us:

| system | batch | per-op `auto` (use this) | closed form, ASTRA-sim's algorithms | whole trace, aware | whole trace, unaware |
|---|---|---|---|---|---|
| H100 NVLink/NVSwitch (switch, 8) | 8 | 316.8 | 316.8 | 329.3 | 315.0 |
| H100 NVLink/NVSwitch (switch, 8) | 64 | 416.7 | 416.7 | 516.9 | 402.7 |
| H100 NVLink/NVSwitch (switch, 8) | 256 | 759.2 | 759.2 | 1160.0 | 703.3 |
| TPU v5e ICI (2x4 slice = mesh2d) | 64 | 1315.8 | 1805.1 | n/a (no mesh) | n/a (no mesh) |

At batch 64 on the H100 point a layer costs 7.79 us (all-reduce, 512 KiB, of which 14 switch
routes x 2 x 205.5 ns = 5.75 us latency) + 2 x 0.67 us (all-to-all, 128 KiB, closed form) +
3.90 us (all-gather). Whole-trace runs use one backend for every collective: the aware one
doubles the bandwidth terms of the switch ring collectives (+24% at batch 64), the unaware
one drops the all-to-all uplink limit (-3%); the per-op `auto` sum picks the faithful model
per collective. On the v5e mesh the all-axes closed form (both axes busy at once) is 27%
below the axis-by-axis one.
Results: `data/astrasim/decode_step_mixtral8x7b_tp8ep8_*.json` (Chakra nodes of layer 0,
per-op times with source, warnings, hops and wire bytes; both trace runs; provenance).

## Provenance

Every data file records `code_commit` (the commit it was generated from) and `sources`
(sha256 of each file that produced it: the module, the pins, the link points, the generator
script, and for the decode example `noblewoods/ir.py` and the model config).
`validation/astrasim/provenance.py` refuses to generate data while any of those files differs
from that commit; `tests/test_backend_astrasim.py::test_data_provenance_is_verifiable`
checks that each recorded commit is an ancestor of HEAD and that the files in it have the
recorded hashes. Data that consumed other data (the holdout check of the cache, the error
table) records that file's sha256 too.

## Install

```bash
bash third_party/astrasim/install.sh               # -> ~/.local/share/noblewoods/astrasim
WITH_NS3=1 bash third_party/astrasim/install.sh    # also the ns-3 backend (cross-check only)
```

Pins (`noblewoods/backends/astrasim_data/versions.json`, package data, read by both the
installer and the module, which refuses live runs on any other commit): ASTRA-sim
`4ce9ecfe746a3ee5fe47559a11d91644d641fa7f` (master, 2026-09-20), submodules as pinned by it
(Chakra `0e3cd40`, astra-network-analytical `e8c5119` = v2.2.1, astra-memory-analytical
`641cce8`, fmt `7e73566`, spdlog `63f0875`; checked after checkout), yaml-cpp `a83cd31` fetched
by ASTRA-sim's CMake, Ubuntu 24.04 apt `protoc` 3.21.12 / `libprotobuf-dev`, cmake 3.28.3, g++
13.3.0, and Python `protobuf==4.21.12` in a private venv (matches protoc 3.21.12). ns-3
(`f764bed`, plus apt Open MPI 4.1.6) only with `WITH_NS3=1`; htsim is not fetched.

Measured on this computer (4 vCPU, Ubuntu 24.04.5), each into an empty prefix: **121 s
total, 97 s build**; with `WITH_NS3=1`, 356 s (83 s analytical build, 240 s ns-3). The script
ends with a smoke test against the closed form and writes `install.json` (commits, tool
versions, platform, date, command, timings), which every result embeds.

**Packaging (for the lead, pyproject.toml is not mine to edit):** add
`"backends/astrasim_data/*.json"` to `[tool.setuptools.package-data] noblewoods`, next to
the Ramulator entry, so the cache and the pins ship with the package.

Python dependencies: none beyond the standard library for the module; `pytest` and `pyyaml`
for the tests, which load the module, `spec.py` and `ir.py` by path and so need no numpy.
The generators import `noblewoods.ir` (decode example) and therefore the package's numpy.

## How the evaluator should call it

```python
from noblewoods.backends import astrasim

# per collective op (ir.Op, kind == "collective"), over a group of `npus` chips of the system:
n = astrasim.nccl_bytes_from_ir(op, npus)                      # = op.collective_bytes
stack = astrasim.load_stacks()["nccl-2.29.3_torch-2.14.1_a100-sxm4-80gb_nv4"]   # or None: network only
r = astrasim.collective_time(op.collective, n, npus, run=True, stack=stack,
                             **astrasim.interconnect_args(hw.system, npus))   # + dims= for a sub-torus
t_s = r["time_s"]          # r["source"]: alpha-beta:<algorithm> | astrasim:<backend> | astrasim-cache-interpolated:<backend>
warnings = r["warnings"]   # e.g. ASTRA-sim one-way rings; cache used; p2p placement assumed; size rounded

# energy (Noble Woods prices it):
topology = hw.system.interconnect.topology
e_j = npus * astrasim.wire_bytes(op.collective, n, npus, topology) \
           * astrasim.hops(op.collective, npus, topology) * 8 * pj_per_bit * 1e-12
```

A live ASTRA-sim call costs a trace write and a simulator launch (1 MiB: ~0.07 s at 8 NPUs,
~0.2 s for a 512-NPU torus all-reduce, ~50 s and 1.8 GB for an aware all-to-all on a 512-NPU
ring); repeats within a process are memoised per install. A whole workload can also go
through ASTRA-sim as one Chakra trace (`trace_from_ir(workload.ops, npus)`, which chains
dependencies through non-collective ops and rejects unknown names, then
`run_astrasim(..., et_prefix=...)`), but one trace runs on one backend, so per-op
`collective_time` is the better default.

## Not modelled / not done

- **Hardware validation covers one system**: the four-GPU A100 system (fully connected, 2 and 4
  GPUs, NCCL all-reduce and all-to-all) through its measured stack. Every other table is model
  against model; without a stack no model includes software overheads, which dominate small
  messages on real systems. With the nominal 450 GB/s H100 figure, bandwidth-bound times are
  ~12% short of the 397.5 GB/s MSCCL++ measured as achievable (Table 1, nvbandwidth on 8x H100).
  The H100 and v5e latencies are an upper bound and a rule of thumb.
- The bidirectional all-axes closed form is a bound reached by a well-pipelined
  implementation; real TPU collectives are not timed here.
- ns-3 was used for the 9-point cross-check only (one 8-GPU switch, three sizes); its
  transport settings are ASTRA-sim's example values, not sourced. Garnet and htsim were not built.
- In-network reduction (NVLink SHARP / NVLS), adaptive routing and switch-internal latency
  are not modelled; mesh2d and p2p have closed forms only.
- The cached table covers the swept shapes and `SINGLE_CHUNK_SYSTEM` only.
