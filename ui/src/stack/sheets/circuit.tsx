import { useEffect, useState } from "react";
import type { CircuitAnswer, Ctx, Opt } from "../types";
import { Table } from "./circuitkit";

const change = (r: number | null) => { if (r == null) return "none"; const v = 100 * (r - 1); return Math.abs(v) < 0.005 ? "none" : `${v > 0 ? "+" : "\u2212"}${Math.abs(v).toFixed(Math.abs(v) < 1 ? 2 : 1)}%`; };
const NAME: Record<string, string> = { "mac:bf16": "the BF16 cell", "mac:int8": "the INT8 cell", lane: "the vector lane", sram: "the SRAM", bus: "the bus" };

/** The step with your circuit, against ours and against a circuit that costs nothing. */
export function CircuitSheet({ ctx, o }: { ctx: Ctx; o: Opt }) {
  const [got, setGot] = useState<CircuitAnswer | null>(null), [busy, setBusy] = useState(true);
  const block = ctx.data.blocks.find((b: any) => b.id === o.block), w = ctx.workload, chip = JSON.stringify(ctx.spec);
  useEffect(() => {
    let on = true; setBusy(true);
    const wait = setTimeout(() => ctx.circuit({ block: o.block, energy: o.energy, ...(block.timed ? { period: o.period } : {}) }).then((x) => { if (on && !x.superseded) { setGot(x); setBusy(false); } }), 500);
    return () => { on = false; clearTimeout(wait); };
  }, [o.block, o.energy, o.period, w.model, w.phase, w.batch, w.context, chip]);
  const s = got?.ok ? got.steps[0] : null, why = got && !got.ok ? got.reason : s?.refused;
  const rate = (v?: number | null) => (v == null ? "" : `${v.toPrecision(4)} tok/s`), energy = (v?: number | null) => (v == null ? "" : `${(1e3 * v).toPrecision(4)} mJ`);
  return (
    <div className="flex flex-col gap-3 p-3">
      <p className="text-[12.5px] leading-[1.5] text-ink-2">{block.name}: {block.is}.</p>
      {why ? <p role="alert" className="text-[12.5px] leading-[1.5] text-warn">{why}</p>
        : !s || !got ? <p className="text-[12px] text-ink-3">Running, about 15 seconds.</p>
        : <div aria-busy={busy} className={busy ? "opacity-45" : ""}>
          <Table title={busy ? "Running, about 15 seconds" : "This step"} head={["", "Ours", "Yours", "Change", "Most it could change"]} rows={[
            { on: true, cells: ["Energy per token", energy(s.before.j_per_token), energy(s.after?.j_per_token), change(s.energy), change(s.least_energy)] },
            { cells: ["Energy per token, same traffic", energy(s.before.j_per_token), "", change(s.energy_same_traffic ?? null), ""] },
            { on: true, cells: ["Speed", rate(s.before.tokens_per_s), rate(s.after?.tokens_per_s), change(s.speed), change(s.most_speed)] },
            { cells: ["Clock period", `${got.clock_before.ns.toFixed(2)} ns`, `${got.clock_after.ns.toFixed(2)} ns`, change(got.clock_after.ns / got.clock_before.ns), ""] },
            { cells: ["Clock set by", NAME[got.clock_before.set_by] ?? got.clock_before.set_by, NAME[got.clock_after.set_by] ?? got.clock_after.set_by, "", ""] },
          ]} note="Same traffic: both chips get the same work at the same times, and the faster one waits with leakage and memory standby on. The last column is a block that uses no energy and takes no time. Modelled: this chip has not been built. Our BF16 cell is within 14% of four published chips in energy, and 6 to 7 times above two at 65 nm. It is probably 18% low, because SPICE keeps more of its glitches than we charge; our INT8 cell takes 1.2 to 2.1 times what two NVIDIA chips spend." />
        </div>}
    </div>
  );
}
