import { Flame } from "lucide-react";
import type { Headline } from "../types";
import { fmtNum } from "../config";
import { pctDelta } from "../util";
import { Badge, Button, Card } from "./ui/primitives";

interface Props {
  h?: Headline | null;
  base?: Headline | null;
  onVerify: () => void;
  verifying: boolean;
  verifyNote: string | null;
  hotspotAvailable?: boolean;
}

function Delta({ cur, base, higherIsBetter }: { cur?: number | null; base?: number | null; higherIsBetter: boolean }) {
  const d = pctDelta(cur, base);
  if (!d) return null;
  const tone = d.dir === "flat" ? "neutral" : (d.dir === "up") === higherIsBetter ? "ok" : "bad";
  return <Badge tone={tone} className="font-mono">{d.text}</Badge>;
}

export function KpiStrip({ h, base, onVerify, verifying, verifyNote }: Props) {
  const tStatus = (h?.thermal_status ?? "").toLowerCase();
  const tTone = tStatus.includes("fail") || tStatus.includes("hot") || tStatus.includes("exceed")
    ? "bad"
    : tStatus.includes("warn") || tStatus.includes("unchecked")
      ? "rust"
      : "neutral";

  return (
    <section className="grid grid-cols-2 gap-3 sm:gap-4 lg:grid-cols-4" aria-label="Headline metrics">
      <Card className="bg-gradient-to-b from-white to-surface-tint/80 border-rust-border p-4 sm:p-5">
        <div className="text-[11px] font-semibold tracking-wider text-ink-subtle uppercase">Throughput</div>
        <div className="mt-2 flex flex-wrap items-baseline gap-1.5">
          <span className="font-sans text-2xl font-bold tracking-tight text-rust tabular-nums sm:text-3xl">
            {fmtNum(h?.tokens_per_s, 1)}
          </span>
          <span className="text-xs font-medium text-ink-subtle">tok/s</span>
          <Delta cur={h?.tokens_per_s} base={base?.tokens_per_s} higherIsBetter />
        </div>
        <div className="mt-1.5 text-xs text-ink-subtle">Effective end-to-end rate</div>
      </Card>

      <Card className="p-4 sm:p-5">
        <div className="text-[11px] font-semibold tracking-wider text-ink-subtle uppercase">Energy</div>
        <div className="mt-2 flex flex-wrap items-baseline gap-1.5">
          <span className="text-2xl font-bold tracking-tight text-ink tabular-nums sm:text-3xl">
            {fmtNum(h?.energy_mj_per_token, 0)}
          </span>
          <span className="text-xs font-medium text-ink-subtle">mJ/tok</span>
          <Delta cur={h?.energy_mj_per_token} base={base?.energy_mj_per_token} higherIsBetter={false} />
        </div>
        <div className="mt-1.5 text-xs text-ink-subtle">
          {h?.energy_j_per_token != null ? `${fmtNum(h.energy_j_per_token, 2)} J/token` : "Dynamic + static"}
        </div>
      </Card>

      <Card className="p-4 sm:p-5">
        <div className="text-[11px] font-semibold tracking-wider text-ink-subtle uppercase">Power & Thermal</div>
        <div className="mt-2 flex flex-wrap items-baseline gap-1.5">
          <span className="text-2xl font-bold tracking-tight text-ink tabular-nums sm:text-3xl">
            {fmtNum(h?.power_w, 1)}
          </span>
          <span className="text-xs font-medium text-ink-subtle">W</span>
          <Delta cur={h?.power_w} base={base?.power_w} higherIsBetter={false} />
        </div>
        <div className="mt-2 flex flex-wrap items-center gap-1.5">
          <Badge tone={tTone} className="max-w-full truncate">
            {h?.peak_temp_c != null ? `${fmtNum(h.peak_temp_c, 1)}°C · ` : ""}{h?.thermal_label || "Not evaluated"}
          </Badge>
          <Button
            size="sm"
            variant="ghost"
            onClick={onVerify}
            disabled={verifying}
            className="h-6 px-2 text-[11px] text-rust hover:bg-rust-soft hover:text-rust"
          >
            <Flame className="h-3 w-3" /> {verifying ? (verifyNote || "Running…") : "HotSpot"}
          </Button>
        </div>
      </Card>

      <Card className="p-4 sm:p-5">
        <div className="text-[11px] font-semibold tracking-wider text-ink-subtle uppercase">Silicon & Cost</div>
        <div className="mt-2 flex flex-wrap items-baseline gap-1.5">
          <span className="text-2xl font-bold tracking-tight text-ink tabular-nums sm:text-3xl">
            {h?.cost_per_million_tokens_usd != null ? `$${fmtNum(h.cost_per_million_tokens_usd, 2)}` : fmtNum(h?.die_area_mm2, 0)}
          </span>
          <span className="text-xs font-medium text-ink-subtle">
            {h?.cost_per_million_tokens_usd != null ? "/Mtok" : "mm²"}
          </span>
          {h?.cost_per_million_tokens_usd != null && (
            <Delta cur={h?.cost_per_million_tokens_usd} base={base?.cost_per_million_tokens_usd} higherIsBetter={false} />
          )}
        </div>
        <div className="mt-1.5 text-xs text-ink-subtle">
          {h?.die_area_mm2 != null ? `Die area: ${fmtNum(h.die_area_mm2, 0)} mm²` : "Area & capital proxy"}
        </div>
      </Card>
    </section>
  );
}
