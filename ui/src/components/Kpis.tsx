import { Flame } from "lucide-react";
import type { Headline } from "../types";
import { fmtNum } from "../config";
import { pctDelta } from "../util";
import { EdaProgressBar } from "./ui/primitives";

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
    <span className={`font-mono text-[10.5px] font-semibold ${good ? "text-ok" : "text-bad"}`}>
      ({d.text})
    </span>
  );
}

/** Dense single-row Vivado Timing Summary telemetry bar with Perfetto linear progress indicator. */
export function MetricsStrip({ h, base, evaluating, onVerify, verifying, verifyNote }: Props) {
  return (
    <div aria-label="Headline metrics" className="shrink-0 border-b border-border bg-[#F7F8FA]">
      <div className="flex flex-wrap items-center divide-x divide-border text-[11.5px]">
        <div className="flex items-center gap-1.5 px-3 py-1.5">
          <span className="text-ink-subtle">Throughput:</span>
          <span className="font-mono font-semibold text-rust tabular-nums">
            {evaluating && !h ? "…" : `${fmtNum(h?.tokens_per_s, 1)} tok/s`}
          </span>
          <Delta cur={h?.tokens_per_s} base={base?.tokens_per_s} higherIsBetter />
        </div>

        <div className="flex items-center gap-1.5 px-3 py-1.5">
          <span className="text-ink-subtle">Energy:</span>
          <span className="font-mono font-semibold text-ink tabular-nums">
            {evaluating && !h
              ? "…"
              : h?.energy_j_per_token != null
                ? `${fmtNum(h.energy_j_per_token, 2)} J/tok`
                : `${fmtNum(h?.energy_mj_per_token, 0)} mJ/tok`}
          </span>
          <Delta cur={h?.energy_mj_per_token} base={base?.energy_mj_per_token} higherIsBetter={false} />
        </div>

        <div className="flex items-center gap-2 px-3 py-1.5">
          <span className="text-ink-subtle">Power:</span>
          <span className="font-mono font-semibold text-ink tabular-nums">
            {evaluating && !h ? "…" : `${fmtNum(h?.power_w, 1)} W`}
          </span>
          <Delta cur={h?.power_w} base={base?.power_w} higherIsBetter={false} />
          <button
            type="button"
            onClick={onVerify}
            disabled={verifying}
            className="inline-flex h-5 items-center gap-1 border border-border-strong bg-white px-1.5 font-mono text-[10px] text-ink hover:border-rust hover:text-rust disabled:opacity-50"
          >
            <Flame className="h-2.5 w-2.5 text-warn" />
            {verifying ? (verifyNote || "Solving…") : (h?.peak_temp_c != null ? `${fmtNum(h.peak_temp_c, 0)}°C` : "HotSpot")}
          </button>
        </div>

        <div className="flex items-center gap-1.5 px-3 py-1.5">
          <span className="text-ink-subtle">Die Area:</span>
          <span className="font-mono font-semibold text-ink tabular-nums">
            {evaluating && !h ? "…" : `${fmtNum(h?.die_area_mm2, 0)} mm²`}
          </span>
        </div>
      </div>
      <EdaProgressBar active={Boolean(evaluating || verifying)} />
    </div>
  );
}
