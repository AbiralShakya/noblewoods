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
    <span className={`font-mono text-xs font-semibold ${good ? "text-rust" : "text-ink-subtle"}`}>
      {d.text}
    </span>
  );
}

export function MetricsStrip({ h, base, evaluating, onVerify, verifying, verifyNote }: Props) {
  return (
    <section
      aria-label="Headline metrics"
      className="grid grid-cols-2 gap-3.5 sm:grid-cols-4"
    >
      <div className="flex flex-col gap-1 rounded-xl border-[1.5px] border-ink bg-surface px-4 py-3 shadow-[3px_3px_0_#E4DACB]">
        <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-ink-subtle">Throughput</span>
        <div className="flex items-baseline gap-1.5">
          <span className="font-mono text-2xl font-bold tracking-tight text-rust tabular-nums">
            {evaluating && !h ? <ThreeBarSpinner /> : fmtNum(h?.tokens_per_s, 1)}
          </span>
          <span className="font-mono text-[11px] text-ink-subtle">tok/s</span>
          <Delta cur={h?.tokens_per_s} base={base?.tokens_per_s} higherIsBetter />
        </div>
      </div>

      <div className="flex flex-col gap-1 rounded-xl border-[1.5px] border-ink bg-surface px-4 py-3 shadow-[3px_3px_0_#E4DACB]">
        <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-ink-subtle">Energy</span>
        <div className="flex items-baseline gap-1.5">
          <span className="font-mono text-2xl font-bold tracking-tight text-ink tabular-nums">
            {evaluating && !h ? <ThreeBarSpinner /> : (h?.energy_j_per_token != null ? fmtNum(h.energy_j_per_token, 2) : fmtNum(h?.energy_mj_per_token, 0))}
          </span>
          <span className="font-mono text-[11px] text-ink-subtle">
            {h?.energy_j_per_token != null ? "J/tok" : "mJ/tok"}
          </span>
          <Delta cur={h?.energy_mj_per_token} base={base?.energy_mj_per_token} higherIsBetter={false} />
        </div>
      </div>

      <div className="flex flex-col gap-1 rounded-xl border-[1.5px] border-ink bg-surface px-4 py-3 shadow-[3px_3px_0_#E4DACB]">
        <div className="flex items-center justify-between gap-2">
          <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-ink-subtle">Power</span>
          <button
            type="button"
            onClick={onVerify}
            disabled={verifying}
            className="inline-flex h-6 items-center gap-1 rounded-md border border-ink bg-canvas px-1.5 font-mono text-[10px] font-semibold uppercase text-rust transition hover:bg-rust hover:text-[#FAF7F2] disabled:opacity-50"
          >
            <Flame className="h-2.5 w-2.5" /> {verifying ? (verifyNote || "Running…") : (h?.peak_temp_c != null ? `${fmtNum(h.peak_temp_c, 0)}°C` : "HotSpot")}
          </button>
        </div>
        <div className="flex items-baseline gap-1.5">
          <span className="font-mono text-2xl font-bold tracking-tight text-ink tabular-nums">
            {evaluating && !h ? <ThreeBarSpinner /> : fmtNum(h?.power_w, 1)}
          </span>
          <span className="font-mono text-[11px] text-ink-subtle">W</span>
          <Delta cur={h?.power_w} base={base?.power_w} higherIsBetter={false} />
        </div>
      </div>

      <div className="flex flex-col gap-1 rounded-xl border-[1.5px] border-ink bg-surface px-4 py-3 shadow-[3px_3px_0_#E4DACB]">
        <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-ink-subtle">Die Area</span>
        <div className="flex items-baseline gap-1.5">
          <span className="font-mono text-2xl font-bold tracking-tight text-ink tabular-nums">
            {evaluating && !h ? <ThreeBarSpinner /> : fmtNum(h?.die_area_mm2, 0)}
          </span>
          <span className="font-mono text-[11px] text-ink-subtle">mm²</span>
        </div>
      </div>
    </section>
  );
}
