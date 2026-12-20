import { Flame } from "lucide-react";
import type { Headline } from "../types";
import { fmtNum } from "../config";
import { pctDelta } from "../util";

interface Props {
  h?: Headline | null;
  base?: Headline | null;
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

export function MetricsStrip({ h, base, onVerify, verifying, verifyNote }: Props) {
  return (
    <section
      aria-label="Headline metrics"
      className="grid grid-cols-2 gap-6 border-y border-border/70 py-5 sm:grid-cols-4"
    >
      <div className="flex flex-col gap-1">
        <span className="text-xs font-medium text-ink-subtle">Throughput</span>
        <div className="flex items-baseline gap-1.5">
          <span className="text-3xl font-bold tracking-tight text-rust tabular-nums">
            {fmtNum(h?.tokens_per_s, 1)}
          </span>
          <span className="text-xs text-ink-subtle">tok/s</span>
          <Delta cur={h?.tokens_per_s} base={base?.tokens_per_s} higherIsBetter />
        </div>
      </div>

      <div className="flex flex-col gap-1">
        <span className="text-xs font-medium text-ink-subtle">Energy</span>
        <div className="flex items-baseline gap-1.5">
          <span className="text-3xl font-bold tracking-tight text-ink tabular-nums">
            {h?.energy_j_per_token != null ? fmtNum(h.energy_j_per_token, 2) : fmtNum(h?.energy_mj_per_token, 0)}
          </span>
          <span className="text-xs text-ink-subtle">
            {h?.energy_j_per_token != null ? "J/tok" : "mJ/tok"}
          </span>
          <Delta cur={h?.energy_mj_per_token} base={base?.energy_mj_per_token} higherIsBetter={false} />
        </div>
      </div>

      <div className="flex flex-col gap-1">
        <div className="flex items-center gap-2">
          <span className="text-xs font-medium text-ink-subtle">Power</span>
          <button
            type="button"
            onClick={onVerify}
            disabled={verifying}
            className="inline-flex items-center gap-1 text-[11px] font-medium text-rust hover:underline disabled:opacity-50"
          >
            <Flame className="h-3 w-3" /> {verifying ? (verifyNote || "Running…") : (h?.peak_temp_c != null ? `${fmtNum(h.peak_temp_c, 0)}°C` : "HotSpot")}
          </button>
        </div>
        <div className="flex items-baseline gap-1.5">
          <span className="text-3xl font-bold tracking-tight text-ink tabular-nums">
            {fmtNum(h?.power_w, 1)}
          </span>
          <span className="text-xs text-ink-subtle">W</span>
          <Delta cur={h?.power_w} base={base?.power_w} higherIsBetter={false} />
        </div>
      </div>

      <div className="flex flex-col gap-1">
        <span className="text-xs font-medium text-ink-subtle">
          {h?.cost_per_million_tokens_usd != null ? "Cost" : "Die Area"}
        </span>
        <div className="flex items-baseline gap-1.5">
          <span className="text-3xl font-bold tracking-tight text-ink tabular-nums">
            {h?.cost_per_million_tokens_usd != null ? `$${fmtNum(h.cost_per_million_tokens_usd, 2)}` : fmtNum(h?.die_area_mm2, 0)}
          </span>
          <span className="text-xs text-ink-subtle">
            {h?.cost_per_million_tokens_usd != null ? "/Mtok" : "mm²"}
          </span>
        </div>
      </div>
    </section>
  );
}
