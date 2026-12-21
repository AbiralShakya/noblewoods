import { Flame } from "lucide-react";
import type { Headline } from "../types";
import { fmtNum } from "../config";
import { pctDelta } from "../util";
import { ThreeBarSpinner } from "./ui/primitives";

interface Props {
  h?: Headline | null;
  base?: Headline | null;
  evaluating?: boolean;
  onVerify: () => void;
  verifying: boolean;
  verifyNote: string | null;
}

function Delta({ cur, base, higherIsBetter }: { cur?: number | null; base?: number | null; higherIsBetter: boolean }) {
  const d = pctDelta(cur, base);
  if (!d || d.dir === "flat") return null;
  const good = (d.dir === "up") === higherIsBetter;
  return (
    <span className={`font-mono text-[11px] font-semibold ${good ? "text-ok" : "text-bad"}`}>
      {d.text}
    </span>
  );
}

export function MetricsStrip({ h, base, evaluating, onVerify, verifying, verifyNote }: Props) {
  return (
    <section
      aria-label="Headline metrics"
      className="grid grid-cols-2 divide-x divide-y divide-border overflow-hidden rounded-[3px] border border-border bg-surface sm:grid-cols-4 sm:divide-y-0"
    >
      <div className="flex flex-col gap-0.5 px-3.5 py-2.5">
        <span className="text-[11px] font-medium text-ink-subtle">Throughput</span>
        <div className="flex items-baseline gap-1.5">
          <span className="font-mono text-xl font-semibold tracking-tight text-rust tabular-nums">
            {evaluating && !h ? <ThreeBarSpinner /> : fmtNum(h?.tokens_per_s, 1)}
          </span>
          <span className="font-mono text-[11px] text-ink-subtle">tok/s</span>
          <Delta cur={h?.tokens_per_s} base={base?.tokens_per_s} higherIsBetter />
        </div>
      </div>

      <div className="flex flex-col gap-0.5 px-3.5 py-2.5">
        <span className="text-[11px] font-medium text-ink-subtle">Energy per Token</span>
        <div className="flex items-baseline gap-1.5">
          <span className="font-mono text-xl font-semibold tracking-tight text-ink tabular-nums">
            {evaluating && !h ? <ThreeBarSpinner /> : (h?.energy_j_per_token != null ? fmtNum(h.energy_j_per_token, 2) : fmtNum(h?.energy_mj_per_token, 0))}
          </span>
          <span className="font-mono text-[11px] text-ink-subtle">
            {h?.energy_j_per_token != null ? "J/tok" : "mJ/tok"}
          </span>
          <Delta cur={h?.energy_mj_per_token} base={base?.energy_mj_per_token} higherIsBetter={false} />
        </div>
      </div>

      <div className="flex flex-col gap-0.5 px-3.5 py-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-medium text-ink-subtle">Total Power</span>
          <button
            type="button"
            onClick={onVerify}
            disabled={verifying}
            className="inline-flex h-5 items-center gap-1 rounded-[2px] border border-border-strong bg-canvas-subtle px-1.5 font-mono text-[10px] font-medium text-ink transition hover:border-rust hover:text-rust disabled:opacity-50"
          >
            <Flame className="h-2.5 w-2.5 text-warn" /> {verifying ? (verifyNote || "Solving…") : (h?.peak_temp_c != null ? `${fmtNum(h.peak_temp_c, 0)}°C` : "HotSpot")}
          </button>
        </div>
        <div className="flex items-baseline gap-1.5">
          <span className="font-mono text-xl font-semibold tracking-tight text-ink tabular-nums">
            {evaluating && !h ? <ThreeBarSpinner /> : fmtNum(h?.power_w, 1)}
          </span>
          <span className="font-mono text-[11px] text-ink-subtle">W</span>
          <Delta cur={h?.power_w} base={base?.power_w} higherIsBetter={false} />
        </div>
      </div>

      <div className="flex flex-col gap-0.5 px-3.5 py-2.5">
        <span className="text-[11px] font-medium text-ink-subtle">Die Area</span>
        <div className="flex items-baseline gap-1.5">
          <span className="font-mono text-xl font-semibold tracking-tight text-ink tabular-nums">
            {evaluating && !h ? <ThreeBarSpinner /> : fmtNum(h?.die_area_mm2, 0)}
          </span>
          <span className="font-mono text-[11px] text-ink-subtle">mm²</span>
        </div>
      </div>
    </section>
  );
}
