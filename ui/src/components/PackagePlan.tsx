import { computeDieCount, detectArch, memoryName } from "../archClassifier";
import { fmtNum } from "../config";
import { partName } from "../labels";
import { asRec, dieArea, lensTop, samePart, type Focus, type StageLens } from "../parts";
import type { EvaluateResponse } from "../types";
import { useElementSize } from "../util";
import { cn } from "./ui/primitives";

export interface PlanPart { id: string; role: string | null; label: string; mm2: number; x: number; y: number; w: number; h: number; tempC?: number }
export interface Plan {
  /** In mm. */
  width: number;
  height: number;
  dies: Array<{ x: number; y: number; w: number; h: number }>;
  parts: PlanPart[];
  /** Where the sizes and places come from. */
  basis: string;
  /** What the package has that is not drawn, because its size is not reported. */
  missing: string | null;
}

/** Share of the longer side between two dies. */
const GAP = 0.06;

/**
 * The package from above, to one scale. A design with a floorplan is drawn as placed. Any other is drawn by area alone:
 * each die a square, cut into bands as large as its regions. What has no reported size is named, not drawn.
 */
export function planOf(result: EvaluateResponse | null): Plan | null {
  if (!result) return null;
  const arch = detectArch(result), die = arch.floorplan?.dies[0];
  const { regions, total, offDieMemory } = dieArea(result);
  const memory = Object.values(asRec(asRec(result.raw_summary).memory)).map(asRec).find((m) => String(m.technology ?? "") && !/sram/i.test(String(m.technology)) && m.attachment !== "on_die");
  const memName = memory ? memoryName(String(memory.technology)) : null;

  if (die) {
    return {
      width: die.width_mm, height: die.height_mm, dies: [{ x: 0, y: 0, w: die.width_mm, h: die.height_mm }],
      // The plan counts y from the south edge; a page counts from the top.
      parts: die.blocks.map((b) => ({ id: b.id, role: b.role, label: b.id, mm2: b.width_mm * b.height_mm, x: b.x_mm, y: die.height_mm - b.y_mm - b.height_mm, w: b.width_mm, h: b.height_mm, tempC: arch.temps.byBlock[b.id] })),
      basis: "Sizes and places from the design's floorplan",
      missing: memName && `${memName} is not on this die and not drawn`,
    };
  }
  if (!total) return null;
  const n = computeDieCount(result), side = Math.sqrt(total / n), gap = side * GAP;
  const cols = Math.ceil(Math.sqrt(n)), rows = Math.ceil(n / cols);
  const dies = Array.from({ length: n }, (_, i) => ({ x: (i % cols) * (side + gap), y: Math.floor(i / cols) * (side + gap), w: side, h: side }));
  const parts: PlanPart[] = [];
  const sum = regions.reduce((s, r) => s + r.mm2, 0);
  for (const [i, d] of dies.entries()) {
    let y = d.y;
    for (const r of regions) {
      const h = (r.mm2 / Math.max(sum, 1e-9)) * side;
      if (h > 0) parts.push({ id: `${i}/${r.label}`, role: r.role, label: r.label, mm2: r.mm2 / n, x: d.x, y, w: side, h });
      y += h;
    }
  }
  let width = cols * side + (cols - 1) * gap, height = rows * side + (rows - 1) * gap;
  if (offDieMemory && memName) {
    // Stacks stand beside the die, one above the other, each with its share of the memory's footprint.
    const stacks = Math.max(1, arch.stackCount), h = Math.min(height, stacks * Math.sqrt(offDieMemory / stacks)) / stacks, w = offDieMemory / stacks / h;
    for (let i = 0; i < stacks; i++) {
      parts.push({ id: `memory/${i}`, role: "memory", label: stacks > 1 ? `${memName}, stack ${i + 1}` : memName, mm2: offDieMemory / stacks, x: width + gap, y: i * h, w, h: h - (i < stacks - 1 ? gap / 2 : 0) });
    }
    width += gap + w;
    height = Math.max(height, stacks * h);
  }
  return {
    width, height, dies, parts,
    basis: `Areas to scale. ${regions.length ? "Where the parts sit on the die is not modelled" : "How the die is divided is not reported"}`,
    missing: memName && !offDieMemory ? `${memName}: footprint not reported, not drawn` : null,
  };
}

/** The part a role lights in this plan, if the plan has it. */
export const drawn = (plan: Plan, role: string | null) => plan.parts.filter((p) => p.role != null && role != null && samePart(p.role, role));

const FILL: Record<string, string> = { compute: "var(--s1)", mxu: "var(--s1)", vpu: "var(--s4)", sram: "var(--s3)", memory: "var(--s5)" };

export function PackagePlan({ lens, result, focus, onPoint }: { lens: StageLens; result: EvaluateResponse | null; focus: Focus | null; onPoint: (f: Focus | null) => void }) {
  const [ref, size] = useElementSize<HTMLDivElement>({ width: 520, height: 420 });
  const plan = planOf(result);
  const shown = focus ?? lensTop(lens, result);
  if (!plan) return <div ref={ref} className="grid h-full place-items-center px-6 text-center text-[12px] text-ink-3">Die area not reported, so there is no plan to draw.</div>;

  const room = { w: Math.max(80, size.width - 40), h: Math.max(80, size.height - 112) };
  const k = Math.min(room.w / plan.width, room.h / plan.height), px = (mm: number) => mm * k;
  const lit = new Set(drawn(plan, shown?.role ?? null).map((p) => p.id));
  const raw = plan.width / 4, p10 = 10 ** Math.floor(Math.log10(raw)), bar = [5, 2, 1].map((m) => m * p10).find((v) => v <= raw) ?? p10;
  const note = shown?.row ? `${partName(shown.row.label)}: ${shown.row.note}${lit.size ? "" : ", in no part drawn here"}` : "";
  return (
    <div ref={ref} className="flex h-full min-h-0 flex-col gap-2 overflow-hidden px-5 py-3">
      <div className="flex min-h-[18px] items-baseline justify-between gap-3 text-[12px]"><span className="min-w-0 truncate font-medium text-ink" aria-live="polite">{note}</span></div>
      <svg role="img" aria-label="Package from above, to scale" width={px(plan.width) + 2} height={px(plan.height) + 26} viewBox={`-1 -1 ${px(plan.width) + 2} ${px(plan.height) + 26}`} className="mx-auto block shrink-0" fontSize={11}>
        {plan.dies.map((d, i) => <rect key={i} x={px(d.x)} y={px(d.y)} width={px(d.w)} height={px(d.h)} fill="var(--shell)" />)}
        {plan.parts.map((p) => {
          const on = lit.has(p.id), w = px(p.w), h = px(p.h), text = `${p.label}, ${fmtNum(p.mm2, p.mm2 < 10 ? 1 : 0)} mm²${p.tempC != null ? `, ${p.tempC.toFixed(1)} °C` : ""}`;
          const row: Focus = { role: p.role, row: { label: p.label, note: `${fmtNum(p.mm2, p.mm2 < 10 ? 1 : 0)} mm²` } };
          return (
            <g key={p.id} onMouseEnter={() => onPoint(row)} onMouseLeave={() => onPoint(null)}>
              <title>{text}</title>
              <rect x={px(p.x)} y={px(p.y)} width={Math.max(0.5, w)} height={Math.max(0.5, h)} fill={FILL[p.role ?? ""] ?? "var(--rule-strong)"} fillOpacity={on ? 0.5 : 0.16} stroke={on ? "var(--accent)" : "var(--ink-3)"} strokeWidth={on ? 1.5 : 0.75} />
              {h >= 16 && w >= text.length * 6 + 10 ? <text x={px(p.x) + 6} y={px(p.y) + 14} fill="var(--ink)" className="pointer-events-none">{text}</text>
                : h >= 30 && w >= Math.max(p.label.length, 8) * 6 + 10 && <text x={px(p.x) + 6} y={px(p.y) + 14} fill="var(--ink)" className="pointer-events-none">{p.label}<tspan x={px(p.x) + 6} dy={14}>{fmtNum(p.mm2, 0)} mm²</tspan></text>}
            </g>
          );
        })}
        {plan.dies.map((d, i) => <rect key={i} x={px(d.x)} y={px(d.y)} width={px(d.w)} height={px(d.h)} fill="none" stroke="var(--ink-2)" strokeWidth={1.25} pointerEvents="none" />)}
        <path d={`M0 ${px(plan.height) + 10}v6h${px(bar)}v-6`} fill="none" stroke="var(--ink-2)" /><text x={px(bar) + 6} y={px(plan.height) + 18} fill="var(--ink-2)">{fmtNum(bar, bar < 1 ? 1 : 0)} mm</text>
      </svg>
      <p className={cn("mx-auto text-center text-[11px] leading-[15px] text-ink-3")}>{plan.basis}{plan.dies.length > 1 ? `. ${plan.dies.length} compute dies, one square each` : ""}.{plan.missing ? ` ${plan.missing}.` : ""}</p>
    </div>
  );
}
