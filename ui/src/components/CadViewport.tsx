import { useMemo, useState } from "react";
import type { EvaluateResponse, MemoryRow } from "../types";
import { fmtNum } from "../config";

export type CadLens = "bottleneck" | "energy" | "thermal" | "floorplan" | "memory";

interface Props {
  lens: CadLens;
  result: EvaluateResponse | null;
  selectedRole?: string | null;
  onHoverRole?: (role: string | null) => void;
}

interface FloorplanBlock {
  id: string;
  base_id: string;
  role: string;
  x_mm: number;
  y_mm: number;
  width_mm: number;
  height_mm: number;
}

interface FloorplanGeometry {
  dies: Array<{
    name: string;
    width_mm: number;
    height_mm: number;
    blocks: FloorplanBlock[];
  }>;
}

function thermalColor(tempC: number, ambientC: number, limitC: number): string {
  const t = Math.max(0, Math.min(1, (tempC - ambientC) / Math.max(limitC - ambientC, 1)));
  if (t < 0.35) return "#2563EB";
  if (t < 0.6) return "#0D9488";
  if (t < 0.82) return "#D97706";
  return "#DC2626";
}

function fmtBw(gbps?: number | null): string {
  if (gbps == null || !Number.isFinite(gbps)) return "—";
  return gbps >= 1000 ? `${(gbps / 1000).toFixed(2)} TB/s` : `${Math.round(gbps)} GB/s`;
}

function fmtCap(gb?: number | null): string {
  if (gb == null || !Number.isFinite(gb)) return "—";
  if (gb >= 1) return `${gb >= 100 ? Math.round(gb) : gb.toFixed(1)} GB`;
  return `${Math.round(gb * 1024)} MB`;
}

export function CadViewport({ lens, result, selectedRole, onHoverRole }: Props) {
  const [darkCad, setDarkCad] = useState(true);
  const [layers, setLayers] = useState({
    substrate: true,
    compute: true,
    sram: true,
    offDie: true,
    annotations: true,
  });
  const [hovered, setHovered] = useState<{ label: string; detail: string; role: string } | null>(null);

  const raw = (result?.raw_summary ?? {}) as Record<string, unknown>;
  const snap = (raw.snapshot ?? {}) as Record<string, unknown>;
  const dies = (raw.dies as Array<Record<string, unknown>> | undefined) ?? [];
  const memory = (raw.memory as Record<string, Record<string, unknown>> | undefined) ?? {};
  const logic = (raw.logic as Record<string, unknown> | undefined) ?? {};
  const thermal = (raw.thermal as Record<string, unknown> | undefined) ?? {};
  const fpGeo = (raw.floorplan_geometry as FloorplanGeometry | null | undefined) ?? null;
  const memTable: MemoryRow[] = result?.memory_table ?? [];
  const chain = result?.binding_chain ?? [];
  const topLeg = chain[0] ?? null;

  const areaMm2 = result?.headline?.die_area_mm2 ?? Number(dies[0]?.area_mm2 ?? 400);
  const sideMm = Math.sqrt(Math.max(areaMm2, 1));
  const areaBreakdown = (snap.area_breakdown as Record<string, number> | null | undefined) ?? null;
  const computePct = areaBreakdown?.compute_pct ?? 55;
  const sramPct = areaBreakdown?.sram_pct ?? 28;
  const otherPct = Math.max(0, 100 - computePct - sramPct);
  const arrayCount = Number(logic.array_count ?? 8);
  const freqGhz = Number(snap.freq_ghz ?? 0);
  const powerW = result?.headline?.power_w ?? 0;
  const powerDensity = Number(snap.power_density_w_mm2 ?? thermal.w_per_mm2 ?? 0);
  const maxWmm2 = Number(snap.max_w_per_mm2 ?? thermal.max_w_per_mm2 ?? 0.5);
  const ambientC = Number(thermal.ambient_c ?? 25);
  const limitC = Number(thermal.limit_c ?? 85);
  const peakC = result?.headline?.peak_temp_c ?? (ambientC + Math.min(1, powerDensity / Math.max(maxWmm2, 0.05)) * (limitC - ambientC));

  const memTiers = useMemo(() => {
    const offDie: Array<{ name: string; tech: string; instances: number; bw?: number | null; cap?: number | null; attachment: string }> = [];
    const onDie: Array<{ name: string; tech: string; bw?: number | null; cap?: number | null }> = [];
    for (const [name, row] of Object.entries(memory)) {
      const attach = String(row.attachment ?? row.delivery ?? "").toLowerCase();
      const tech = String(row.technology ?? name);
      const tbl = memTable.find((r) => String(r.tier ?? "").toLowerCase() === name.toLowerCase());
      if (attach.includes("on_die") || tech.toLowerCase().includes("sram") || name === "local" || name === "sram") {
        onDie.push({
          name,
          tech,
          bw: (tbl?.bandwidth_gb_s ?? (typeof tbl?.effective_read_gb_s === "number" ? tbl.effective_read_gb_s : null)) ?? null,
          cap: tbl?.capacity_gb ?? null,
        });
      } else {
        offDie.push({
          name,
          tech,
          instances: Math.max(1, Number(row.instances ?? 4)),
          bw: (tbl?.bandwidth_gb_s ?? (typeof tbl?.effective_read_gb_s === "number" ? tbl.effective_read_gb_s : null) ?? (typeof snap.memory_bw_gb_s === "number" ? snap.memory_bw_gb_s : null)) ?? null,
          cap: (tbl?.capacity_gb ?? (typeof snap.memory_cap_gb === "number" ? snap.memory_cap_gb : null)) ?? null,
          attachment: attach,
        });
      }
    }
    return { offDie, onDie };
  }, [memory, memTable, snap]);

  const isWafer = areaMm2 > 5000;
  const is3dDram = memTiers.offDie.some((m) => m.attachment.includes("direct") || m.attachment.includes("3d") || m.attachment.includes("bond"));
  const totalStacks = memTiers.offDie.reduce((acc, m) => acc + Math.min(m.instances, 8), 0);

  const topRole = useMemo(() => {
    const lbl = `${topLeg?.id ?? ""} ${topLeg?.label ?? ""}`.toLowerCase();
    if (/matrix|mxu|gemm|tensor|compute|vpu|vector/.test(lbl)) return "compute";
    if (/sram|local|cache/.test(lbl)) return "sram";
    if (/hbm|dram|ddr|lpddr|memory/.test(lbl)) return "memory";
    return "interconnect";
  }, [topLeg]);

  const bg = darkCad ? "#0F172A" : "#FFFFFF";
  const gridCol = darkCad ? "#1E293B" : "#E2E8F0";
  const rulerBg = darkCad ? "#111827" : "#F1F5F9";
  const rulerTxt = darkCad ? "#64748B" : "#64748B";
  const strokeMain = darkCad ? "#94A3B8" : "#334155";
  const txtMain = darkCad ? "#E2E8F0" : "#0F172A";
  const txtMuted = darkCad ? "#94A3B8" : "#475569";

  const roleFill = (role: "compute" | "sram" | "memory" | "other", hot = false) => {
    if (lens === "thermal") {
      const tEst =
        role === "compute" ? peakC :
        role === "sram" ? ambientC + (peakC - ambientC) * 0.72 :
        role === "memory" ? ambientC + (peakC - ambientC) * 0.58 :
        ambientC + (peakC - ambientC) * 0.45;
      return thermalColor(tEst, ambientC, limitC);
    }
    if (lens === "bottleneck" && hot) return "#D97706";
    if (role === "compute") return "#2563EB";
    if (role === "sram") return "#0D9488";
    if (role === "memory") return "#0284C7";
    return "#64748B";
  };

  const setHov = (role: string, label: string, detail: string) => {
    setHovered({ role, label, detail });
    onHoverRole?.(role);
  };
  const clearHov = () => {
    setHovered(null);
    onHoverRole?.(null);
  };

  const W = 760;
  const H = 310;
  const cx = W / 2;
  const cy = H / 2 + 6;
  const dieW = isWafer ? 190 : 240;
  const dieH = isWafer ? 190 : 186;
  const dieX = cx - dieW / 2;
  const dieY = cy - dieH / 2;

  const activeRole = hovered?.role ?? selectedRole ?? null;

  return (
    <div className="flex flex-col overflow-hidden rounded-[2px] border border-border bg-surface">
      {/* Vivado / Virtuoso CAD Viewport Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border bg-canvas-subtle px-2.5 py-1 text-[11px]">
        <div className="flex flex-wrap items-center gap-3">
          <span className="font-semibold text-ink">
            {lens === "floorplan" ? "Layout & Floorplan View" :
             lens === "thermal" ? "Thermal Field Map" :
             lens === "memory" ? "Memory Hierarchy Topology" :
             lens === "energy" ? "Power & Energy Distribution" :
             "Architectural Package View"}
          </span>
          <div className="flex items-center gap-2 border-l border-border pl-2.5 text-[10.5px] text-ink-muted">
            {(
              [
                ["substrate", "Substrate"],
                ["compute", "Compute"],
                ["sram", "SRAM"],
                ["offDie", "Memory"],
                ["annotations", "Dims"],
              ] as const
            ).map(([k, lbl]) => (
              <label key={k} className="inline-flex cursor-pointer items-center gap-1 select-none hover:text-ink">
                <input
                  type="checkbox"
                  checked={layers[k]}
                  onChange={(e) => setLayers((prev) => ({ ...prev, [k]: e.target.checked }))}
                  className="h-3 w-3 accent-rust"
                />
                <span>{lbl}</span>
              </label>
            ))}
          </div>
        </div>
        <div className="flex items-center gap-2">
          <span className="font-mono text-[10.5px] text-ink-subtle">
            {fmtNum(areaMm2, 0)} mm²{freqGhz > 0 ? ` · ${freqGhz.toFixed(2)} GHz` : ""}
          </span>
          <button
            type="button"
            onClick={() => setDarkCad((v) => !v)}
            className="rounded-[2px] border border-border-strong bg-surface px-1.5 py-0.5 text-[10px] font-medium text-ink-muted hover:text-ink"
          >
            {darkCad ? "Light Canvas" : "Dark CAD"}
          </button>
        </div>
      </div>

      {/* Crisp Vector SVG CAD Canvas */}
      <svg viewBox={`0 0 ${W} ${H}`} className="block h-[296px] w-full select-none" style={{ backgroundColor: bg }}>
        <defs>
          <pattern id="cadGridMinor" width="20" height="20" patternUnits="userSpaceOnUse">
            <path d="M 20 0 L 0 0 0 20" fill="none" stroke={gridCol} strokeWidth="0.7" />
          </pattern>
          <pattern id="cadGridMajor" width="100" height="100" patternUnits="userSpaceOnUse">
            <rect width="100" height="100" fill="url(#cadGridMinor)" />
            <path d="M 100 0 L 0 0 0 100" fill="none" stroke={gridCol} strokeWidth="1.3" />
          </pattern>
          <pattern id="cadHatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="6" stroke="#0284C7" strokeWidth="1.2" opacity="0.45" />
          </pattern>
          <linearGradient id="thermalLegendGrad" x1="0" y1="1" x2="0" y2="0">
            <stop offset="0%" stopColor="#2563EB" />
            <stop offset="35%" stopColor="#0D9488" />
            <stop offset="75%" stopColor="#D97706" />
            <stop offset="100%" stopColor="#DC2626" />
          </linearGradient>
        </defs>

        {/* Coordinate grid */}
        <rect x={22} y={18} width={W - 22} height={H - 18} fill="url(#cadGridMajor)" />

        {/* Top & Left CAD Rulers */}
        <rect x={0} y={0} width={W} height={18} fill={rulerBg} />
        <rect x={0} y={0} width={22} height={H} fill={rulerBg} />
        <line x1={22} y1={18} x2={W} y2={18} stroke={gridCol} strokeWidth="1" />
        <line x1={22} y1={18} x2={22} y2={H} stroke={gridCol} strokeWidth="1" />
        {[100, 200, 300, 400, 500, 600, 700].map((x) => (
          <g key={`rx-${x}`}>
            <line x1={x} y1={13} x2={x} y2={18} stroke={rulerTxt} strokeWidth="0.9" />
            <text x={x + 3} y={12} fontFamily="JetBrains Mono, monospace" fontSize="8" fill={rulerTxt}>{x}</text>
          </g>
        ))}
        {[60, 120, 180, 240].map((y) => (
          <g key={`ry-${y}`}>
            <line x1={17} y1={y} x2={22} y2={y} stroke={rulerTxt} strokeWidth="0.9" />
            <text x={14} y={y + 3} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="7.5" fill={rulerTxt}>{y}</text>
          </g>
        ))}

        {/* If exact floorplan geometry exists and lens is floorplan, render true CAD blocks */}
        {fpGeo && fpGeo.dies.length > 0 && lens === "floorplan" ? (() => {
          const d0 = fpGeo.dies[0];
          const scale = Math.min(480 / Math.max(d0.width_mm, 1), 210 / Math.max(d0.height_mm, 1));
          const rw = d0.width_mm * scale;
          const rh = d0.height_mm * scale;
          const ox = cx - rw / 2;
          const oy = cy - rh / 2;
          return (
            <g>
              <rect x={ox} y={oy} width={rw} height={rh} fill={darkCad ? "#1E293B" : "#F8FAFC"} stroke={strokeMain} strokeWidth="1.4" />
              {d0.blocks.map((b) => {
                const role: "compute" | "sram" | "memory" | "other" =
                  /mxu|matrix|vpu|compute|core/i.test(b.role) ? "compute" :
                  /sram|cache|buf/i.test(b.role) ? "sram" :
                  /hbm|dram|mem/i.test(b.role) ? "memory" : "other";
                const col = roleFill(role, false);
                return (
                  <g
                    key={b.id}
                    style={{ cursor: "pointer" }}
                    onMouseEnter={() => setHov(role, b.id, `${b.role} · ${b.width_mm.toFixed(1)} × ${b.height_mm.toFixed(1)} mm`)}
                    onMouseLeave={clearHov}
                  >
                    <rect
                      x={ox + b.x_mm * scale}
                      y={oy + b.y_mm * scale}
                      width={Math.max(2, b.width_mm * scale)}
                      height={Math.max(2, b.height_mm * scale)}
                      fill={col}
                      fillOpacity={0.28}
                      stroke={col}
                      strokeWidth="1"
                    />
                  </g>
                );
              })}
              {layers.annotations && (
                <text x={cx} y={oy - 8} textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="9.5" fill={txtMuted}>
                  {d0.name} · {d0.width_mm.toFixed(1)} × {d0.height_mm.toFixed(1)} mm ({(d0.width_mm * d0.height_mm).toFixed(0)} mm²)
                </text>
              )}
            </g>
          );
        })() : (
          <g>
            {/* Package / Interposer Substrate */}
            {layers.substrate && (
              isWafer ? (
                <circle
                  cx={cx}
                  cy={cy}
                  r={118}
                  fill={darkCad ? "#162032" : "#F1F5F9"}
                  stroke={strokeMain}
                  strokeWidth="1.2"
                />
              ) : (
                <g>
                  <rect
                    x={dieX - (totalStacks > 0 && !is3dDram ? 116 : 36)}
                    y={dieY - 24}
                    width={dieW + (totalStacks > 0 && !is3dDram ? 232 : 72)}
                    height={dieH + 48}
                    fill={darkCad ? "#162032" : "#F1F5F9"}
                    stroke={strokeMain}
                    strokeWidth="1.2"
                    rx="2"
                  />
                  {/* Corner fiducials */}
                  <circle cx={dieX - (totalStacks > 0 && !is3dDram ? 108 : 28)} cy={dieY - 16} r="2.2" fill={strokeMain} />
                  <circle cx={dieX + dieW + (totalStacks > 0 && !is3dDram ? 108 : 28)} cy={dieY + dieH + 16} r="2.2" fill={strokeMain} />
                  {layers.annotations && (
                    <text
                      x={dieX - (totalStacks > 0 && !is3dDram ? 110 : 30)}
                      y={dieY + dieH + 17}
                      fontFamily="Inter, sans-serif"
                      fontSize="9"
                      fill={txtMuted}
                    >
                      {totalStacks > 0 && !is3dDram ? "2.5D Silicon Interposer / Package Substrate" : "Package Substrate"}
                    </text>
                  )}
                </g>
              )
            )}

            {/* Logic Die Frame */}
            <rect
              x={dieX}
              y={dieY}
              width={dieW}
              height={dieH}
              fill={darkCad ? "#0F172A" : "#FFFFFF"}
              stroke={activeRole === "compute" ? "#38BDF8" : strokeMain}
              strokeWidth="1.5"
            />

            {/* Compute Array Grid */}
            {layers.compute && (() => {
              const pad = 10;
              const innerW = dieW - pad * 2;
              const innerH = dieH - pad * 2;
              const compH = Math.max(46, innerH * Math.min(0.74, Math.max(0.35, computePct / 100)));
              const cols = arrayCount >= 16 ? 6 : 4;
              const rows = arrayCount >= 16 ? 3 : 2;
              const gap = 5;
              const tw = (innerW - (cols - 1) * gap) / cols;
              const th = (compH - 18 - (rows - 1) * gap) / rows;
              const col = roleFill("compute", topRole === "compute");
              return (
                <g
                  style={{ cursor: "pointer" }}
                  onMouseEnter={() => setHov("compute", "Compute Array", `${arrayCount}× Matrix Arrays · ${Math.round(computePct)}% die area`)}
                  onMouseLeave={clearHov}
                >
                  <rect x={dieX + pad} y={dieY + pad} width={innerW} height={compH} fill={col} fillOpacity={0.12} stroke={col} strokeWidth="1" />
                  <text x={dieX + pad + 5} y={dieY + pad + 11} fontFamily="Inter, sans-serif" fontSize="8.5" fontWeight="600" fill={col}>
                    COMPUTE ({arrayCount}× Arrays · {Math.round(computePct)}%)
                  </text>
                  {Array.from({ length: rows }).map((_, r) =>
                    Array.from({ length: cols }).map((__, c) => (
                      <rect
                        key={`tile-${r}-${c}`}
                        x={dieX + pad + 4 + c * (tw + gap)}
                        y={dieY + pad + 16 + r * (th + gap)}
                        width={Math.max(4, tw - 2)}
                        height={Math.max(4, th - 2)}
                        fill={col}
                        fillOpacity={activeRole === "compute" ? 0.55 : 0.32}
                        stroke={col}
                        strokeWidth="0.9"
                      />
                    )),
                  )}
                </g>
              );
            })()}

            {/* On-Die SRAM + NoC/Control */}
            {layers.sram && (() => {
              const pad = 10;
              const innerW = dieW - pad * 2;
              const innerH = dieH - pad * 2;
              const compH = Math.max(46, innerH * Math.min(0.74, Math.max(0.35, computePct / 100)));
              const remH = Math.max(24, innerH - compH - 6);
              const sramW = innerW * Math.max(0.45, Math.min(0.85, sramPct / Math.max(sramPct + otherPct, 1)));
              const otherW = Math.max(24, innerW - sramW - 6);
              const y0 = dieY + pad + compH + 6;
              const sCol = roleFill("sram", topRole === "sram");
              const oCol = roleFill("other", topRole === "interconnect");
              return (
                <g>
                  <g
                    style={{ cursor: "pointer" }}
                    onMouseEnter={() => setHov("sram", "On-Die SRAM", `${Math.round(sramPct)}% die area · ${memTiers.onDie.map((m) => fmtCap(m.cap)).join(", ") || "Scratchpad"}`)}
                    onMouseLeave={clearHov}
                  >
                    <rect x={dieX + pad} y={y0} width={sramW} height={remH} fill={sCol} fillOpacity={0.22} stroke={sCol} strokeWidth="1" />
                    <text x={dieX + pad + 6} y={y0 + remH / 2 + 3} fontFamily="Inter, sans-serif" fontSize="8.5" fontWeight="600" fill={sCol}>
                      ON-DIE SRAM ({Math.round(sramPct)}%)
                    </text>
                  </g>
                  <g
                    style={{ cursor: "pointer" }}
                    onMouseEnter={() => setHov("interconnect", "NoC / Control / I/O", `${Math.round(otherPct)}% die area`)}
                    onMouseLeave={clearHov}
                  >
                    <rect x={dieX + pad + sramW + 6} y={y0} width={otherW} height={remH} fill={oCol} fillOpacity={0.18} stroke={oCol} strokeWidth="1" />
                    <text x={dieX + pad + sramW + 6 + otherW / 2} y={y0 + remH / 2 + 3} textAnchor="middle" fontFamily="Inter, sans-serif" fontSize="8" fill={txtMuted}>
                      I/O
                    </text>
                  </g>
                </g>
              );
            })()}

            {/* Off-die Memory Stacks (HBM / 3D DRAM / DDR) */}
            {layers.offDie && totalStacks > 0 && (
              is3dDram ? (
                <g
                  style={{ cursor: "pointer" }}
                  onMouseEnter={() => setHov("memory", "3D Direct-Bonded DRAM", `${fmtBw(memTiers.offDie[0]?.bw)} · ${fmtCap(memTiers.offDie[0]?.cap)}`)}
                  onMouseLeave={clearHov}
                >
                  <rect
                    x={dieX + 22}
                    y={dieY + 22}
                    width={dieW - 44}
                    height={dieH - 44}
                    fill="url(#cadHatch)"
                    stroke="#0284C7"
                    strokeWidth="1.4"
                    strokeDasharray="4 2"
                  />
                  <rect x={cx - 72} y={cy - 11} width={144} height={22} fill={bg} stroke="#0284C7" strokeWidth="1" />
                  <text x={cx} y={cy + 3.5} textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="9" fontWeight="600" fill="#0284C7">
                    3D-BONDED DRAM · {fmtBw(memTiers.offDie[0]?.bw)}
                  </text>
                </g>
              ) : (() => {
                const leftN = Math.ceil(Math.min(totalStacks, 8) / 2);
                const rightN = Math.min(totalStacks, 8) - leftN;
                const mCol = roleFill("memory", topRole === "memory");
                const m0 = memTiers.offDie[0];
                const drawCol = (n: number, isLeft: boolean) => {
                  if (n <= 0) return null;
                  const sw = 68;
                  const gap = 8;
                  const sh = Math.min(44, (dieH - (n - 1) * gap) / n);
                  const totalH = n * sh + (n - 1) * gap;
                  const sy0 = dieY + (dieH - totalH) / 2;
                  const sx = isLeft ? dieX - 24 - sw : dieX + dieW + 24;
                  return Array.from({ length: n }).map((_, i) => {
                    const yy = sy0 + i * (sh + gap);
                    return (
                      <g
                        key={`st-${isLeft ? "L" : "R"}-${i}`}
                        style={{ cursor: "pointer" }}
                        onMouseEnter={() => setHov("memory", `${m0?.tech.toUpperCase() ?? "HBM"} Stack`, `${fmtBw(m0?.bw)} total · ${fmtCap(m0?.cap)}`)}
                        onMouseLeave={clearHov}
                      >
                        {/* Interposer PHY link */}
                        <line
                          x1={isLeft ? sx + sw : dieX + dieW}
                          y1={yy + sh / 2}
                          x2={isLeft ? dieX : sx}
                          y2={yy + sh / 2}
                          stroke={mCol}
                          strokeWidth="1.4"
                          strokeDasharray="3 2"
                        />
                        <rect x={sx} y={yy} width={sw} height={sh} fill={mCol} fillOpacity={0.2} stroke={mCol} strokeWidth="1.2" rx="1" />
                        <text x={sx + sw / 2} y={yy + sh / 2 + 3} textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="8.5" fontWeight="600" fill={txtMain}>
                          {(m0?.tech ?? "HBM").toUpperCase().slice(0, 6)} {isLeft ? i + 1 : leftN + i + 1}
                        </text>
                      </g>
                    );
                  });
                };
                return (
                  <g>
                    {drawCol(leftN, true)}
                    {drawCol(rightN, false)}
                  </g>
                );
              })()
            )}

            {/* Engineering Dimension Callout above logic die */}
            {layers.annotations && (
              <g>
                <line x1={dieX} y1={dieY - 12} x2={dieX + dieW} y2={dieY - 12} stroke={txtMuted} strokeWidth="0.9" />
                <line x1={dieX} y1={dieY - 16} x2={dieX} y2={dieY - 8} stroke={txtMuted} strokeWidth="0.9" />
                <line x1={dieX + dieW} y1={dieY - 16} x2={dieX + dieW} y2={dieY - 8} stroke={txtMuted} strokeWidth="0.9" />
                <rect x={cx - 72} y={dieY - 21} width={144} height={14} fill={bg} />
                <text x={cx} y={dieY - 11} textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="9" fill={txtMain}>
                  {sideMm.toFixed(1)} × {sideMm.toFixed(1)} mm · {fmtNum(areaMm2, 0)} mm²
                </text>
              </g>
            )}
          </g>
        )}

        {/* Thermal Scale Legend (Thermal lens only) */}
        {lens === "thermal" && (
          <g>
            <rect x={W - 44} y={48} width={10} height={170} fill="url(#thermalLegendGrad)" stroke={strokeMain} strokeWidth="0.8" />
            <text x={W - 49} y={55} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="8.5" fill="#EF4444">{limitC.toFixed(0)}°C</text>
            <text x={W - 49} y={136} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="8.5" fill={txtMuted}>{((limitC + ambientC) / 2).toFixed(0)}°C</text>
            <text x={W - 49} y={218} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="8.5" fill="#3B82F6">{ambientC.toFixed(0)}°C</text>
          </g>
        )}
      </svg>

      {/* Bottom CAD Coordinate / Inspector Status Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border bg-canvas-subtle px-3 py-1 font-mono text-[10.5px] text-ink-muted">
        <div className="truncate">
          {hovered ? (
            <span><strong className="text-ink">{hovered.label}</strong> · {hovered.detail}</span>
          ) : topLeg ? (
            <span>Limiting: <strong className="text-rust">{topLeg.label}</strong> ({fmtNum(topLeg.share_pct, 1)}%)</span>
          ) : (
            <span>Hover any block to inspect layer geometry</span>
          )}
        </div>
        <div className="flex items-center gap-3 text-ink-subtle">
          <span>Power: <strong className="text-ink">{fmtNum(powerW, 1)} W</strong></span>
          <span>Density: <strong className="text-ink">{powerDensity.toFixed(3)} W/mm²</strong></span>
          {snap.memory_bw_gb_s != null && <span>Mem BW: <strong className="text-ink">{fmtBw(Number(snap.memory_bw_gb_s))}</strong></span>}
        </div>
      </div>
    </div>
  );
}
