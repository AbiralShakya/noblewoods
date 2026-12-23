import type { Note } from "../types";

export const note: Note = {
  limit: "For small arrays, hop latency: a 64 KiB all-reduce over a ring of 8 chips spends 2.88 of its 3.13 µs on 14 hops. For large arrays, the busiest link. The two are equal at 722 KiB on this ring.",
  equations: [
    { eq: "t = hops × a + bytes on the busiest link / B", value: () => "ring of 8, 64 KiB: 14 × 206 ns + 112 KiB / 450 GB/s = 3.13 µs" },
    { eq: "all-reduce sends 2 S (n − 1) / n per chip", value: () => "S = 64 KiB, n = 8: 112 KiB" },
    { eq: "k-axis torus, all axes at once: bytes / (2 k B)", value: () => "64 chips, 1 MiB: 2.06 MB / 900 GB/s = 2.29 µs, no idle link" },
  ],
  consequence: "Decoding exchanges tens of KiB per layer, so it needs few hops: a switch that adds takes 0.90 µs where the ring takes 1.77 µs both ways round. Training exchanges GB, and there a ring or torus with the same port bandwidth comes within 1.8 times of it without switch silicon.",
  sweeps: [
    { change: "Array 64 KiB to 64 MiB, 8 chips", set: { size: 26 }, result: "Switch that adds 75.4 µs, ring and tori 131 to 132 µs, 2D mesh 263 µs" },
    { change: "64 chips, 3D torus, all-to-all, 1 MiB", set: { topo: "torus3d", n: 64, coll: "all_to_all", size: 20 }, result: "Switch 1.56 µs, 3D torus 4.73 µs, ring 25.2 µs" },
    { change: "64 chips, 3D torus, all-reduce, 1 MiB", set: { topo: "torus3d", n: 64, coll: "all_reduce", algo: "both", size: 20 }, result: "Switch that adds 1.99 µs, 3D torus 4.76 µs, ring 15.4 µs" },
  ],
  open: "Every wiring gets the same port bandwidth, 900 GB/s each way. These are hardware times: NCCL measured 11.0 µs for a small all-reduce on 4 GB200 GPUs, and 2.37 µs with its fastest algorithm. The space-time chart draws one torus axis at a time; the table uses all axes.",
};
