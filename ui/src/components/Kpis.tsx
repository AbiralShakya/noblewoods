import type { ReactNode } from "react";
import { Flame } from "lucide-react";
import type { EvaluateResponse, Headline } from "../types";
import { fmtNum, fmtSmall } from "../config";
import { systemPower } from "../frontierSummary";
import { pctDelta } from "../util";
import { isRejected } from "./Banners";
import { LinearProgress, cn } from "./ui/primitives";

interface Props {
  result: EvaluateResponse | null;
  base?: Headline | null;
  evaluating?: boolean;
  /** The evaluation failed: there is no result to show. */
  failed?: boolean;
  hotspotAvailable?: boolean;
  onVerify: () => void;
  verifying: boolean;
  verifyNote: string | null;
}

type Rec = Record<string, unknown>;
const asRec = (v: unknown): Rec => (v && typeof v === "object" && !Array.isArray(v) ? (v as Rec) : {});
const asNum = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** First finite number among `keys`, searched on `obj` and one level of nested objects. */
function findNum(obj: Rec, keys: string[]): number | null {
  for (const k of keys) { const n = asNum(obj[k]); if (n != null) return n; }
  for (const v of Object.values(obj)) {
    const r = asRec(v);
    for (const k of keys) { const n = asNum(r[k]); if (n != null) return n; }
  }
  return null;
}

function findStr(obj: Rec, keys: string[]): string | null {
  for (const k of keys) { const v = obj[k]; if (typeof v === "string" && v.trim()) return v; }
  for (const v of Object.values(obj)) {
    const r = asRec(v);
    for (const k of keys) { const s = r[k]; if (typeof s === "string" && s.trim()) return s; }
  }
  return null;
}

function Delta({ cur, base, higherIsBetter }: { cur?: number | null; base?: number | null; higherIsBetter: boolean }) {
  const d = pctDelta(cur, base);
  if (!d || d.dir === "flat") return null;
  const good = (d.dir === "up") === higherIsBetter;
  return <span className={cn("num text-[11px]", good ? "text-ok" : "text-danger")}>{d.text}</span>;
}

function Cell({
  label, value, unit, sub, delta, stale, neutral,
}: {
  label: string;
  value: ReactNode;
  unit?: string;
  sub?: ReactNode;
  delta?: ReactNode;
  stale?: boolean;
  neutral?: boolean;
}) {
  return (
    <div className="flex min-w-0 flex-col gap-0.5 bg-bg px-3.5 py-2.5" aria-busy={stale || undefined}>
      <div className="text-[11px] [overflow-wrap:anywhere] text-ink-3">{label}</div>
      <div className={cn("flex min-w-0 flex-wrap items-baseline gap-x-1.5 transition-opacity", stale && "opacity-35")}>
        <span className={cn("min-w-0 [overflow-wrap:anywhere]", neutral ? "text-[13px] text-ink-3" : "num text-[18px] leading-6 font-medium text-ink")}>{value}</span>
        {unit && !neutral && <span className="shrink-0 text-[11px] text-ink-3">{unit}</span>}
        {!stale && delta}
      </div>
      <div className="min-h-[15px] text-[11px] [overflow-wrap:anywhere] text-ink-3">{stale ? "Updating…" : sub}</div>
    </div>
  );
}

/** 6-cell hairline KPI strip for the Inspect view. Fewer columns in a narrow pane; numbers wrap and are never cut off. */
export function MetricsStrip({ result, base, evaluating, failed, hotspotAvailable, onVerify, verifying, verifyNote }: Props) {
  const h = result?.headline;
  const raw = asRec(result?.raw_summary);
  const thermal = asRec(raw.thermal);
  const stale = Boolean(evaluating && result);
  const empty = !result;
  const infeasible = result?.feasible === false;
  const dash = empty && evaluating ? "…" : "—";

  const mj = h?.energy_mj_per_token ?? (h?.energy_j_per_token != null ? h.energy_j_per_token * 1000 : null);
  const baseMj = base?.energy_mj_per_token ?? (base?.energy_j_per_token != null ? base.energy_j_per_token * 1000 : null);
  const stepS = asNum(raw.step_time_s);
  const stepMs = stepS != null ? stepS * 1000 : null;
  const limitW = findNum(thermal, ["board_limit_w", "power_limit_w", "limit_w"]);
  const limitScope = findStr(thermal, ["board_limit_scope", "power_limit_scope"]);
  const scope = typeof raw.metrics_scope === "string" ? raw.metrics_scope : null;
  const chips = asNum(raw.chips);
  const installed = h?.installed_chips ?? chips;
  // Power is shown and compared for the installed system, the scope of energy per token. One chip's power says nothing
  // about a design with another chip count, but it is what the board limit applies to, so it stays underneath.
  const power = systemPower(h);
  const multi = installed != null && installed > 1;
  const none = infeasible || failed;
  const status = failed || (infeasible && isRejected(result?.refusal_reason)) ? "Not evaluated" : infeasible ? "Infeasible configuration" : null;

  const top = [...(result?.binding_chain ?? [])].sort((a, b) => b.share_pct - a.share_pct)[0];
  const area = h?.die_area_mm2;

  const showHotspot = Boolean(hotspotAvailable || h?.peak_temp_c != null);
  const powerSub = (
    <span className="inline-flex max-w-full flex-wrap items-center gap-x-2" title={multi ? "Power of one active chip, and the board limit it is held to" : undefined}>
      <span>
        {none ? "" : [
          multi && h?.power_w != null ? `${fmtNum(h.power_w, 1)} W per chip` : null,
          limitW != null ? `limit ${fmtNum(limitW, 0)} W${limitScope && !multi ? ` ${limitScope}` : ""}` : null,
        ].filter(Boolean).join(" · ") || scope || "1 chip"}
      </span>
      {showHotspot && (
        <button
          type="button"
          onClick={onVerify}
          disabled={verifying || empty}
          className="inline-flex shrink-0 items-center gap-0.5 text-accent hover:underline disabled:text-ink-3 disabled:no-underline"
          title="Verify with HotSpot 3D thermal solve"
        >
          <Flame className="h-2.5 w-2.5" />
          {verifying ? (verifyNote || "Solving…") : h?.peak_temp_c != null ? <span className="num">{fmtNum(h.peak_temp_c, 0)} °C</span> : "HotSpot"}
        </button>
      )}
    </span>
  );

  return (
    <section aria-label="Headline metrics" className="@container shrink-0 border-b border-rule bg-bg">
      <div className="grid grid-cols-1 gap-px bg-rule @[240px]:grid-cols-2 @[420px]:grid-cols-3 @[760px]:grid-cols-6">
        <Cell
          label="Throughput"
          value={none ? "—" : h?.tokens_per_s != null ? fmtNum(h.tokens_per_s, 1) : dash}
          unit="tok/s"
          stale={stale}
          delta={<Delta cur={h?.tokens_per_s} base={base?.tokens_per_s} higherIsBetter />}
          sub={status ?? (base ? "vs baseline A" : undefined)}
        />
        <Cell
          label="Energy"
          value={none ? "—" : mj != null ? fmtNum(mj, 2) : dash}
          unit="mJ/tok"
          stale={stale}
          delta={<Delta cur={mj} base={baseMj} higherIsBetter={false} />}
          sub={h?.energy_j_per_token != null && h.energy_j_per_token >= 1 ? <span className="num">{fmtNum(h.energy_j_per_token, 2)} J/tok</span> : undefined}
        />
        <Cell
          label={multi ? `System power · ${installed} chips` : "Power"}
          value={none ? "—" : power != null ? fmtNum(power, 1) : dash}
          unit="W"
          stale={stale}
          delta={<Delta cur={power} base={systemPower(base)} higherIsBetter={false} />}
          sub={powerSub}
        />
        <Cell
          label="Step"
          value={none ? "—" : stepMs != null ? fmtSmall(stepMs, 2) : dash}
          unit="ms"
          stale={stale}
          sub={asNum(raw.batch) != null ? <span className="num">batch {String(raw.batch)}</span> : undefined}
        />
        <Cell
          label="Die area"
          value={area != null ? fmtNum(area, 0) : empty || none ? dash : "Not reported"}
          unit="mm²"
          neutral={!empty && !none && area == null}
          stale={stale}
          sub={area == null && !empty && !none ? "Preset omits die area" : multi && area != null ? "one chip" : undefined}
        />
        <Cell
          label="Time-bound by"
          value={top ? <span className="font-sans text-[14px]">{top.label}</span> : empty ? dash : "—"}
          stale={stale}
          sub={top ? <span className="num">{fmtNum(top.share_pct, 1)}% of step</span> : undefined}
        />
      </div>
      <LinearProgress active={Boolean(evaluating || verifying)} />
    </section>
  );
}
