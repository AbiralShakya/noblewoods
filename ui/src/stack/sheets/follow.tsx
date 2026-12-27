import { useEffect, useState } from "react";
import type { Ctx, Opt } from "../types";
import { Table } from "./circuitkit";

const time = (s: number) => (s >= 1 ? `${s.toFixed(2)} s` : s >= 1e-2 ? `${(s * 1e3).toFixed(1)} ms` : `${(s * 1e3).toFixed(3)} ms`);
export const gain = (x: number | null | undefined) => (x == null ? "" : Math.abs(x - 1) < 5e-4 ? "none" : x >= 9.995 ? `${x.toPrecision(3)}×` : x > 1.01 || x < 0.99 ? `${x.toFixed(2)}×` : `${x.toFixed(3)}×`);
const energy = (r: number | null) => (r == null ? "" : Math.abs(r - 1) < 5e-4 ? "none" : `${r > 1 ? "+" : "−"}${Math.abs(100 * (r - 1)).toFixed(1)}%`);
const SPLIT: Record<string, string> = { tp: "by tensor", dp: "by data", ep: "by experts", pp: "by layers" };
const SHORT: Record<string, string> = { tp: "tensor", dp: "data", ep: "experts", pp: "layers" };

/** The step and the sequences on screen, unless this page was given others. */
export const stepOf = (phase: string) => ({ decode: "generating", prefill: "prompt", train_fwd: "forward", train_bwd: "backward", train: "training" })[phase] ?? "forward";
export const batchOf = (step: string, w: Ctx["workload"]) => ((step || stepOf(w.phase)) === "generating" ? w.batch : 1);

/** What is left of one change at every size, and the most each part of the step could give there. */
export function FollowSheet({ ctx, o }: { ctx: Ctx; o: Opt }) {
  const [got, setGot] = useState<any>(null), [busy, setBusy] = useState(true), w = ctx.workload, spec = JSON.stringify(ctx.spec);
  const circuit = ctx.data.circuits.some(([id]: [string]) => id === o.what);
  useEffect(() => {
    let on = true; setBusy(true);
    const ask = { what: o.what, step: o.step || stepOf(w.phase), batch: o.batch || batchOf(o.step, w), ...(o.chip ? { chip: o.chip } : {}), ...(circuit ? { energy: o.energy, ...(ctx.data.timed.includes(o.what) ? { period: o.period } : {}) } : { faster: 1 + o.faster / 100 }) };
    const wait = setTimeout(() => ctx.follow(ask).then((x) => { if (on && !x.superseded) { setGot(x); setBusy(false); } }), 400);
    return () => { on = false; clearTimeout(wait); };
  }, [o.what, o.faster, o.energy, o.period, o.step, o.chip, o.batch, w.model, w.phase, w.batch, w.context, o.chip ? "" : spec]);
  if (got && !got.ok) return <p role="alert" className="p-3 text-[12.5px] leading-[1.5] text-warn">{got.reason}</p>;
  if (!got) return <p className="p-3 text-[12px] text-ink-3">Simulating one chip, 5 to 60 seconds the first time. Later changes to the same step take under a second.</p>;
  const rows = got.levels.filter((r: any) => !r.skipped), refused = got.levels.filter((r: any) => r.skipped), clock = got.change.clock;
  const columns: Array<[string, number]> = rows.map((r: any) => [r.split, r.chips]);
  return (
    <div aria-busy={busy} className={`flex flex-col gap-3 p-3 ${busy ? "opacity-45" : ""}`}>
      {got.why.length > 0 && <p className="text-[12.5px] leading-[1.5] text-ink-2">{got.why.join(" ")}</p>}
      <Table title={`${got.change.kind === "circuit" ? "This circuit" : `${o.what[0].toUpperCase()}${o.what.slice(1)} ${got.change.times.toFixed(2)} times as fast, assumed`}${got.change.share != null ? `: ${(100 * got.change.share).toFixed(0)}% of one chip's step` : ""}`}
        head={["", "Before", "After", "Faster", "Energy, never idle", "Energy, same traffic", "Network, of the step"]} rows={[
          ...(clock ? [{ cells: ["Clock of the chip", `${clock.before_ns.toFixed(2)} ns`, `${clock.after_ns.toFixed(2)} ns`, gain(clock.before_ns / clock.after_ns), "", "", ""] }] : []),
          ...rows.map((r: any) => ({ on: r.chips === 1, cells: [r.chips === 1 ? "One chip" : `${r.chips} chips, split ${SPLIT[r.split]}`, time(r.step_s_before), time(r.step_s_after), gain(r.faster), energy(r.energy), energy(r.energy_same_traffic), r.chips === 1 ? "" : `${(100 * r.network_share).toFixed(0)}%`] })),
        ]} note={["Same traffic: before and after get the same work at the same times, and the faster one waits with leakage, memory standby and network on.", ...refused.map((r: any) => `${r.chips} chips split ${SPLIT[r.split]}: cannot, ${r.skipped}.`), ...(got.change.kind === "assumed" ? ["The gain is assumed. This says what it would be worth, not how to get it. The work stays the same, so only standing power is saved."] : [])].join(" ")} />
      <Table title="The most each part could give, if it took no time" head={["", "Share", ...columns.map(([s, n]) => (n === 1 ? "1 chip" : `${n}, ${SHORT[s]}`))]} rows={got.parts.map((p: any) => (
        { on: p.part === o.what, cells: [p.part[0].toUpperCase() + p.part.slice(1), p.share == null ? "" : p.share < 0.005 ? "<1%" : `${(100 * p.share).toFixed(0)}%`, ...columns.map(([s, n]) => gain(p.most[`${s}:${n}`]))] }))}
        note={`One chip: ${got.trust["one chip"]}. Many chips: ${got.trust["many chips"]}. Splits are ideal; failures, slow machines and storage are not in it.`} />
    </div>
  );
}
