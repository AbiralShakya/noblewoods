import type { Headline } from "../types";
import { fmtNum } from "../config";
import { pctDelta } from "../util";
import { IconFlame } from "../icons";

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
  const cls = d.dir === "flat" ? "flat" : (d.dir === "up") === higherIsBetter ? "good" : "bad";
  return <span className={`delta ${cls}`}>{d.text}</span>;
}

export function KpiStrip({ h, base, onVerify, verifying, verifyNote }: Props) {
  const tStatus = (h?.thermal_status ?? "").toLowerCase();
  const tTone = tStatus.includes("fail") || tStatus.includes("hot") || tStatus.includes("exceed")
    ? "bad"
    : tStatus.includes("warn") || tStatus.includes("unchecked")
      ? "warn"
      : h?.thermal_label
        ? "ok"
        : "";

  return (
    <section className="kpi-grid" aria-label="Headline metrics">
      <div className="kpi-card hero-kpi">
        <span className="kpi-label">Throughput</span>
        <div className="kpi-val-row">
          <span className="kpi-val">{fmtNum(h?.tokens_per_s, 1)}</span>
          <span className="kpi-unit">tok/s</span>
          <Delta cur={h?.tokens_per_s} base={base?.tokens_per_s} higherIsBetter />
        </div>
        <div className="kpi-meta faint">End-to-end effective decode/prefill rate</div>
      </div>

      <div className="kpi-card">
        <span className="kpi-label">Energy</span>
        <div className="kpi-val-row">
          <span className="kpi-val">{fmtNum(h?.energy_mj_per_token, 0)}</span>
          <span className="kpi-unit">mJ/tok</span>
          <Delta cur={h?.energy_mj_per_token} base={base?.energy_mj_per_token} higherIsBetter={false} />
        </div>
        <div className="kpi-meta faint">
          {h?.energy_j_per_token != null ? `${fmtNum(h.energy_j_per_token, 3)} J/token` : "Dynamic + static energy"}
        </div>
      </div>

      <div className="kpi-card">
        <span className="kpi-label">Power & Thermal</span>
        <div className="kpi-val-row">
          <span className="kpi-val">{fmtNum(h?.power_w, 1)}</span>
          <span className="kpi-unit">W</span>
          <Delta cur={h?.power_w} base={base?.power_w} higherIsBetter={false} />
        </div>
        <div className="kpi-meta">
          {h?.thermal_label ? (
            <span className={`pill ${tTone}`}>
              {h.peak_temp_c != null ? `${fmtNum(h.peak_temp_c, 1)}°C · ` : ""}{h.thermal_label}
            </span>
          ) : (
            <span className="pill">Not evaluated</span>
          )}
          <button
            type="button"
            className="btn sm ghost"
            style={{ height: 24, padding: "0 8px", fontSize: 11.5, color: "var(--accent)" }}
            onClick={onVerify}
            disabled={verifying}
          >
            <IconFlame /> {verifying ? (verifyNote || "Verifying…") : "HotSpot"}
          </button>
        </div>
      </div>

      <div className="kpi-card">
        <span className="kpi-label">Silicon & Cost</span>
        <div className="kpi-val-row">
          <span className="kpi-val">{h?.cost_per_million_tokens_usd != null ? `$${fmtNum(h.cost_per_million_tokens_usd, 2)}` : fmtNum(h?.die_area_mm2, 0)}</span>
          <span className="kpi-unit">{h?.cost_per_million_tokens_usd != null ? "/Mtok" : "mm²"}</span>
          {h?.cost_per_million_tokens_usd != null && (
            <Delta cur={h?.cost_per_million_tokens_usd} base={base?.cost_per_million_tokens_usd} higherIsBetter={false} />
          )}
        </div>
        <div className="kpi-meta faint">
          {h?.die_area_mm2 != null ? `Die area: ${fmtNum(h.die_area_mm2, 0)} mm²` : "Area & capital proxy"}
        </div>
      </div>
    </section>
  );
}
