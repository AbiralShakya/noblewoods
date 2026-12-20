import type { Headline } from "../types";
import { fmtNum } from "../config";
import { relDelta } from "../util";
import { IconFlame } from "../icons";

interface Props {
  h: Headline | undefined;
  base: Headline | undefined | null;
  onVerify: () => void;
  verifying: { message: string; progress: number } | null;
  verifyNote: string | null;
  hotspotAvailable: boolean | undefined;
}

interface Kpi {
  label: string;
  value: number | null | undefined;
  unit: string;
  baseValue?: number | null;
  higherIsBetter: boolean;
  digits?: number;
}

function Delta({ a, b, higherIsBetter }: { a?: number | null; b?: number | null; higherIsBetter: boolean }) {
  const d = relDelta(a, b);
  if (d === null) return null;
  const pct = d * 100;
  if (Math.abs(pct) < 0.5) return <span className="delta flat" title="vs pinned baseline A">±0%</span>;
  const good = higherIsBetter ? d > 0 : d < 0;
  const txt = Math.abs(d) >= 1 ? `${d > 0 ? "+" : "−"}${fmtNum(Math.abs(a! / b!))}×` : `${pct > 0 ? "+" : "−"}${Math.abs(pct).toFixed(pct > -10 && pct < 10 ? 1 : 0)}%`;
  return <span className={`delta ${good ? "up" : "down"}`} title={`vs pinned baseline A: ${fmtNum(b ?? null)}`}>{txt}</span>;
}

function thermalClass(status?: string | null): string {
  const s = (status ?? "").toLowerCase();
  if (!s) return "unknown";
  if (/fail|exceed|over|violat|bad|hot/.test(s)) return "bad";
  if (/warn|marginal|near|check/.test(s)) return "warn";
  if (/ok|pass|within|safe/.test(s)) return "ok";
  return "unknown";
}

export function KpiStrip({ h, base, onVerify, verifying, verifyNote, hotspotAvailable }: Props) {
  const mj = h?.energy_mj_per_token ?? (h?.energy_j_per_token != null ? h.energy_j_per_token * 1000 : null);
  const bmj = base ? base.energy_mj_per_token ?? (base.energy_j_per_token != null ? base.energy_j_per_token * 1000 : null) : null;
  const kpis: Kpi[] = [
    { label: "Throughput", value: h?.tokens_per_s, unit: "tok/s", baseValue: base?.tokens_per_s, higherIsBetter: true },
    { label: "Energy", value: mj, unit: "mJ/tok", baseValue: bmj, higherIsBetter: false },
    { label: "Power", value: h?.power_w, unit: "W", baseValue: base?.power_w, higherIsBetter: false },
  ];
  const tail: Kpi[] = [
    { label: "Die area", value: h?.die_area_mm2, unit: "mm²", baseValue: base?.die_area_mm2, higherIsBetter: false },
    { label: "Cost", value: h?.cost_per_million_tokens_usd, unit: "$/Mtok", baseValue: base?.cost_per_million_tokens_usd, higherIsBetter: false },
  ];
  const tc = thermalClass(h?.thermal_status);
  const render = (k: Kpi) => (
    <div className="kpi" key={k.label}>
      <div className="kpi-label">{k.label}</div>
      <div className="kpi-value tnum">
        {k.unit.startsWith("$") && k.value != null ? "$" : ""}{fmtNum(k.value ?? null)}
        <span className="kpi-unit">{k.unit.startsWith("$") ? k.unit.slice(1) : k.unit}</span>
      </div>
      <div className="kpi-sub">
        {base && <Delta a={k.value} b={k.baseValue} higherIsBetter={k.higherIsBetter} />}
        {base && k.baseValue != null && <span className="mono" style={{ fontSize: 10.5 }}>A {fmtNum(k.baseValue)}</span>}
      </div>
    </div>
  );
  return (
    <div className="kpis">
      {kpis.map(render)}
      <div className="kpi">
        <div className="kpi-label">Thermal</div>
        {h?.peak_temp_c != null ? (
          <div className="kpi-value tnum">{fmtNum(h.peak_temp_c)}<span className="kpi-unit">°C peak</span></div>
        ) : null}
        <div className={`thermal ${tc}`} title={h?.thermal_label ?? undefined}>
          <span className="dot" />
          <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{h?.thermal_label || h?.thermal_status || "Not evaluated"}</span>
        </div>
        {verifying && (
          <div style={{ marginTop: 6 }}>
            <div className="progress"><div style={{ width: `${Math.round(verifying.progress * 100)}%` }} /></div>
            <div className="faint" style={{ fontSize: 10.5, marginTop: 3 }}>{verifying.message}</div>
          </div>
        )}
        {!verifying && verifyNote && <div className="faint" style={{ fontSize: 10.5, marginTop: 4 }}>{verifyNote}</div>}
        {!verifying && (
          <button
            className="btn sm ghost"
            style={{ height: 22, padding: "0 6px", fontSize: 11.5, marginTop: 4, marginLeft: -6, color: "var(--accent)" }}
            onClick={onVerify}
            title={hotspotAvailable === false ? "HotSpot is not installed on this server; the run will say how to get it" : "Run a full HotSpot thermal solve"}
          >
            <IconFlame size={12} /> Verify with HotSpot
          </button>
        )}
      </div>
      {tail.map(render)}
    </div>
  );
}
