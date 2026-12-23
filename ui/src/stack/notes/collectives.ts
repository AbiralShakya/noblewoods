import type { Note } from "../types";

export const note: Note = {
  equations: [
    { eq: "t = hops × a + bytes on the busiest link / B", value: () => "ring of 8, 64 KiB: 14 × 206 ns + 112 KiB / 450 GB/s = 3.13 µs" },
    { eq: "all-reduce sends 2 S (n − 1) / n per chip", value: () => "S = 64 KiB, n = 8: 112 KiB" },
    { eq: "k-axis torus, all axes at once: bytes / (2 k B)", value: () => "64 chips, 1 MiB: 2.06 MB / 900 GB/s = 2.29 µs, no idle link" },
  ],
  sweeps: [
    { change: "Array 64 KiB to 64 MiB, 8 chips", set: { size: 26 } },
    { change: "64 chips, 3D torus, all-to-all, 1 MiB", set: { topo: "torus3d", n: 64, coll: "all_to_all", size: 20 } },
    { change: "64 chips, 3D torus, all-reduce, 1 MiB", set: { topo: "torus3d", n: 64, coll: "all_reduce", algo: "both", size: 20 } },
  ],
};
