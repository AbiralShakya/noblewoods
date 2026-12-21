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
  dies: Array<{ name: string; width_mm: number; height_mm: number; blocks: FloorplanBlock[] }>;
}

const LSW_LAYERS = [
  { key: "substrate", code: "SUB", name: "Substrate", color: "#64748B" },
  { key: "compute", code: "MXU", name: "Compute", color: "#3B82F6" },
  { key: "sram", code: "SRAM", name: "On-Die SRAM", color: "#10B981" },
  { key: "io", code: "IO", name: "NoC / I/O", color: "#A855F7" },
  { key: "offDie", code: "MEM", name: "Off-Die Mem", color: "#06B6D4" },
  { key: "annotations", code: "DIM", name: "Dimensions", color: "#94A3B8" },
] as const;

type LayerKey = (typeof LSW_LAYERS)[number]["key"];

function thermalColor(tempC: number, ambientC: number, limitC: number): string {
  const t = Math.max(0, Math.min(1, (tempC - ambientC) / Math.max(limitC - ambientC, 1)));
  if (t < 0.35) return "#2563EB";
  if (t < 0.6) return "#10B981";
  if (t < 0.82) return "#F59E0B";
  return "#EF4444";
}

function fmtBw(gbps?: number | null): string {
  if (gbps == null || !Number.isFinite(gbps)) return "—";
  return gbps >= 1000 ? `${(gbps / 1000).toFixed(2)} TB/s` : `${Math.round(gbps)} GB/s`;
}

function fmtCap(gb?: number | null): string {
  if (gb == null || !Number.isFinite(gb)) return "—";
  return gb >= 1 ? `${gb >= 100 ? Math.round(gb) : gb.toFixed(1)} GB` : `${Math.round(gb * 1024)} MB`;
}

function cleanTech(tech: string): string {
  return tech.replace(/_12high|_8high|_4high/i, "").replace(/_/g, " ").toUpperCase().slice(0, 7);
}

export function CadViewport({ lens, result, selectedRole, onHoverRole }: Props) {
  const [darkCad, setDarkCad] = useState(true);
  const [layers, setLayers] = useState<Record<LayerKey, boolean>>({
    substrate: true,
    compute: true,
    sram: true,
    io: true,
    offDie: true,
    annotations: true,
  });
  const [hovered, setHovered] = useState<{ label: string; detail: string; role: string } | null>(null);
  const [cursorMm, setCursorMm] = useState<{ x: number; y: number } | null>(null);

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
  const powerDensity = Number(snap.power_density_w_mm2 ?? thermal.w_per_mm2 ?? 0);
  const maxWmm2 = Number(snap.max_w_per_mm2 ?? thermal.max_w_per_mm2 ?? 0.5);
  const ambientC = Number(thermal.ambient_c ?? 25);
  const limitC = Number(thermal.limit_c ?? 85);
  const peakC = result?.headline?.peak_temp_c ?? (ambientC + Math.min(1, powerDensity / Math.max(maxWmm2, 0.05)) * (limitC - ambientC));

  const memTiers = useMemo(() => {
    const offDie: Array<{ name: string; tech: string; instances: number; bw: number | null; cap: number | null; attachment: string }> = [];
    const onDie: Array<{ name: string; tech: string; bw: number | null; cap: number | null }> = [];
    for (const [name, row] of Object.entries(memory)) {
      const attach = String(row.attachment ?? row.delivery ?? "").toLowerCase();
      const tech = String(row.technology ?? name);
      const tbl = memTable.find((r) => String(r.tier ?? "").toLowerCase() === name.toLowerCase());
      const bw = tbl?.bandwidth_gb_s ?? (typeof tbl?.effective_read_gb_s === "number" ? tbl.effective_read_gb_s : null);
      if (attach.includes("on_die") || tech.toLowerCase().includes("sram") || name === "local" || name === "sram") {
        onDie.push({ name, tech, bw: bw ?? null, cap: tbl?.capacity_gb ?? null });
      } else {
        offDie.push({
          name,
          tech,
          instances: Math.max(1, Number(row.instances ?? 4)),
          bw: (bw ?? (typeof snap.memory_bw_gb_s === "number" ? snap.memory_bw_gb_s : null)) ?? null,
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

  const bg = darkCad ? "#0B1017" : "#FFFFFF";
  const gridCol = darkCad ? "#16202E" : "#E5E7EB";
  const rulerBg = darkCad ? "#111822" : "#F3F4F6";
  const rulerTxt = "#64748B";
  const strokeMain = darkCad ? "#64748B" : "#374151";
  const txtMain = darkCad ? "#E2E8F0" : "#111827";
  const txtMuted = darkCad ? "#94A3B8" : "#4B5563";

  const roleFill = (role: "compute" | "sram" | "memory" | "other", hot = false) => {
    if (lens === "thermal") {
      const tEst =
        role === "compute" ? peakC :
        role === "sram" ? ambientC + (peakC - ambientC) * 0.72 :
        role === "memory" ? ambientC + (peakC - ambientC) * 0.58 :
        ambientC + (peakC - ambientC) * 0.45;
      return thermalColor(tEst, ambientC, limitC);
    }
    if (lens === "bottleneck" && hot) return "#F59E0B";
    if (role === "compute") return "#3B82F6";
    if (role === "sram") return "#10B981";
    if (role === "memory") return "#06B6D4";
    return "#A855F7";
  };

  const setHov = (role: string, label: string, detail: string) => {
    setHovered({ role, label, detail });
    onHoverRole?.(role);
  };
  const clearHov = () => {
    setHovered(null);
    onHoverRole?.(null);
  };

  const W = 720;
  const H = 264;
  const cx = W / 2;
  const cy = H / 2 + 8;
  const dieW = isWafer ? 168 : 220;
  const dieH = isWafer ? 168 : 162;
  const dieX = cx - dieW / 2;
  const dieY = cy - dieH / 2;
  const activeRole = hovered?.role ?? selectedRole ?? null;

  return (
    <div className="flex h-full min-h-[292px] flex-col bg-surface">
      {/* Classic Virtuoso / Vivado Window Title Bar */}
      <div className="flex h-6 shrink-0 items-center justify-between border-b border-border bg-[#E4E7EC] px-2 text-[11px]">
        <span className="font-semibold text-ink">
          Device / Package Layout — {lens === "thermal" ? "Thermal Map" : lens === "floorplan" ? "Floorplan" : lens === "memory" ? "Memory Topology" : "Physical View"}
        </span>
        <div className="flex items-center gap-2">
          <span className="font-mono text-[10px] text-ink-muted">
            {cursorMm ? `(${cursorMm.x.toFixed(1)}, ${cursorMm.y.toFixed(1)}) mm` : `${sideMm.toFixed(1)} × ${sideMm.toFixed(1)} mm`}
          </span>
          <button
            type="button"
            onClick={() => setDarkCad((v) => !v)}
            className="border border-border-strong bg-surface px-1.5 py-0 text-[10px] text-ink hover:bg-canvas-subtle"
          >
            {darkCad ? "Light" : "Dark"}
          </button>
        </div>
      </div>

      {/* Main CAD Area: Left Virtuoso LSW Layer Strip + Vector Canvas */}
      <div className="flex min-h-0 flex-1">
        {/* Virtuoso-style LSW (Layer Selection Window) */}
        <div className="flex w-[112px] shrink-0 flex-col border-r border-border bg-[#F3F4F6] text-[10.5px]">
          <div className="border-b border-border bg-[#E8EBF0] px-1.5 py-0.5 text-[10px] font-semibold text-ink-muted">
            LSW Layers
          </div>
          <div className="flex flex-col divide-y divide-[#E2E6EC]">
            {LSW_LAYERS.map((l) => (
              <label key={l.key} className="flex cursor-pointer items-center gap-1.5 px-1.5 py-1 hover:bg-[#E8F0FE]">
                <input
                  type="checkbox"
                  checked={layers[l.key]}
                  onChange={(e) => setLayers((prev) => ({ ...prev, [l.key]: e.target.checked }))}
                  className="h-3 w-3 accent-rust"
                />
                <span className="inline-block h-2.5 w-2.5 shrink-0 border border-black/30" style={{ backgroundColor: l.color }} />
                <span className="truncate font-mono text-[10px] text-ink">{l.code}</span>
              </label>
            ))}
          </div>
          <div className="mt-auto border-t border-border p-1.5 font-mono text-[9.5px] leading-tight text-ink-subtle">
            <div>Area: {fmtNum(areaMm2, 0)} mm²</div>
            <div>Pwr: {fmtNum(result?.headline?.power_w, 1)} W</div>
          </div>
        </div>

        {/* Orthographic Vector CAD Canvas */}
        <div className="relative min-w-0 flex-1 overflow-hidden" style={{ backgroundColor: bg }}>
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="block h-full w-full select-none"
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const sx = ((e.clientX - rect.left) / rect.width) * W;
              const sy = ((e.clientY - rect.top) / rect.height) * H;
              setCursorMm({ x: ((sx - dieX) / dieW) * sideMm, y: ((sy - dieY) / dieH) * sideMm });
            }}
            onMouseLeave={() => { setCursorMm(null); clearHov(); }}
          >
            <defs>
              <pattern id="vCadMinor" width="16" height="16" patternUnits="userSpaceOnUse">
                <path d="M 16 0 L 0 0 0 16" fill="none" stroke={gridCol} strokeWidth="0.6" />
              </pattern>
              <pattern id="vCadMajor" width="80" height="80" patternUnits="userSpaceOnUse">
                <rect width="80" height="80" fill="url(#vCadMinor)" />
                <path d="M 80 0 L 0 0 0 80" fill="none" stroke={gridCol} strokeWidth="1.2" />
              </pattern>
              <pattern id="vCadHatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <line x1="0" y1="0" x2="0" y2="6" stroke="#06B6D4" strokeWidth="1.2" opacity="0.5" />
              </pattern>
              <linearGradient id="vThermalBar" x1="0" y1="1" x2="0" y2="0">
                <stop offset="0%" stopColor="#2563EB" />
                <stop offset="35%" stopColor="#10B981" />
                <stop offset="75%" stopColor="#F59E0B" />
                <stop offset="100%" stopColor="#EF4444" />
              </linearGradient>
            </defs>

            <rect x={20} y={16} width={W - 20} height={H - 16} fill="url(#vCadMajor)" />

            {/* Rulers */}
            <rect x={0} y={0} width={W} height={16} fill={rulerBg} />
            <rect x={0} y={0} width={20} height={H} fill={rulerBg} />
            <line x1={20} y1={16} x2={W} y2={16} stroke={gridCol} strokeWidth="1" />
            <line x1={20} y1={16} x2={20} y2={H} stroke={gridCol} strokeWidth="1" />
            {[80, 160, 240, 320, 400, 480, 560, 640].map((x) => (
              <g key={`rx-${x}`}>
                <line x1={x} y1={11} x2={x} y2={16} stroke={rulerTxt} strokeWidth="0.8" />
                <text x={x + 2} y={10} fontFamily="JetBrains Mono, monospace" fontSize="7.5" fill={rulerTxt}>{x}</text>
              </g>
            ))}
            {[60, 120, 180, 240].map((y) => (
              <g key={`ry-${y}`}>
                <line x1={15} y1={y} x2={20} y2={y} stroke={rulerTxt} strokeWidth="0.8" />
                <text x={13} y={y + 2.5} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="7" fill={rulerTxt}>{y}</text>
              </g>
            ))}

            {fpGeo && fpGeo.dies.length > 0 && lens === "floorplan" ? (() => {
              const d0 = fpGeo.dies[0];
              const scale = Math.min(440 / Math.max(d0.width_mm, 1), 185 / Math.max(d0.height_mm, 1));
              const rw = d0.width_mm * scale;
              const rh = d0.height_mm * scale;
              const ox = cx - rw / 2;
              const oy = cy - rh / 2;
              return (
                <g>
                  <rect x={ox} y={oy} width={rw} height={rh} fill={darkCad ? "#111A28" : "#F8FAFC"} stroke={strokeMain} strokeWidth="1.2" />
                  {d0.blocks.map((b) => {
                    const role: "compute" | "sram" | "memory" | "other" =
                      /mxu|matrix|vpu|compute|core/i.test(b.role) ? "compute" :
                      /sram|cache|buf/i.test(b.role) ? "sram" :
                      /hbm|dram|mem/i.test(b.role) ? "memory" : "other";
                    const col = roleFill(role, false);
                    return (
                      <rect
                        key={b.id}
                        x={ox + b.x_mm * scale}
                        y={oy + b.y_mm * scale}
                        width={Math.max(2, b.width_mm * scale)}
                        height={Math.max(2, b.height_mm * scale)}
                        fill={col}
                        fillOpacity={0.28}
                        stroke={col}
                        strokeWidth="0.9"
                        style={{ cursor: "pointer" }}
                        onMouseEnter={() => setHov(role, b.id, `${b.role} · ${b.width_mm.toFixed(1)}×${b.height_mm.toFixed(1)} mm`)}
                      />
                    );
                  })}
                </g>
              );
            })() : (
              <g>
                {layers.substrate && (
                  isWafer ? (
                    <circle cx={cx} cy={cy} r={104} fill={darkCad ? "#111B29" : "#F3F4F6"} stroke={strokeMain} strokeWidth="1.1" />
                  ) : (
                    <rect
                      x={dieX - (totalStacks > 0 && !is3dDram ? 104 : 30)}
                      y={dieY - 18}
                      width={dieW + (totalStacks > 0 && !is3dDram ? 208 : 60)}
                      height={dieH + 36}
                      fill={darkCad ? "#111B29" : "#F3F4F6"}
                      stroke={strokeMain}
                      strokeWidth="1.1"
                    />
                  )
                )}

                <rect x={dieX} y={dieY} width={dieW} height={dieH} fill={bg} stroke={activeRole === "compute" ? "#38BDF8" : strokeMain} strokeWidth="1.4" />

                {layers.compute && (() => {
                  const pad = 8;
                  const innerW = dieW - pad * 2;
                  const innerH = dieH - pad * 2;
                  const compH = Math.max(42, innerH * Math.min(0.74, Math.max(0.35, computePct / 100)));
                  const cols = arrayCount >= 16 ? 6 : 4;
                  const rows = arrayCount >= 16 ? 3 : 2;
                  const gap = 4;
                  const tw = (innerW - 6 - (cols - 1) * gap) / cols;
                  const th = (compH - 16 - (rows - 1) * gap) / rows;
                  const col = roleFill("compute", topRole === "compute");
                  return (
                    <g style={{ cursor: "pointer" }} onMouseEnter={() => setHov("compute", "MXU Compute Array", `${arrayCount}× arrays · ${Math.round(computePct)}% die area`)}>
                      <rect x={dieX + pad} y={dieY + pad} width={innerW} height={compH} fill={col} fillOpacity={0.12} stroke={col} strokeWidth="0.9" />
                      <text x={dieX + pad + 4} y={dieY + pad + 10} fontFamily="JetBrains Mono, monospace" fontSize="8" fill={col}>
                        MXU ({arrayCount}× · {Math.round(computePct)}%)
                      </text>
                      {Array.from({ length: rows }).map((_, r) =>
                        Array.from({ length: cols }).map((__, c) => (
                          <rect
                            key={`t-${r}-${c}`}
                            x={dieX + pad + 3 + c * (tw + gap)}
                            y={dieY + pad + 14 + r * (th + gap)}
                            width={Math.max(4, tw)}
                            height={Math.max(4, th)}
                            fill={col}
                            fillOpacity={activeRole === "compute" ? 0.55 : 0.3}
                            stroke={col}
                            strokeWidth="0.8"
                          />
                        )),
                      )}
                    </g>
                  );
                })()}

                {layers.sram && (() => {
                  const pad = 8;
                  const innerW = dieW - pad * 2;
                  const innerH = dieH - pad * 2;
                  const compH = Math.max(42, innerH * Math.min(0.74, Math.max(0.35, computePct / 100)));
                  const remH = Math.max(20, innerH - compH - 5);
                  const sramW = innerW * Math.max(0.45, Math.min(0.84, sramPct / Math.max(sramPct + otherPct, 1)));
                  const otherW = Math.max(20, innerW - sramW - 5);
                  const y0 = dieY + pad + compH + 5;
                  const sCol = roleFill("sram", topRole === "sram");
                  const oCol = roleFill("other", topRole === "interconnect");
                  return (
                    <g>
                      <g style={{ cursor: "pointer" }} onMouseEnter={() => setHov("sram", "On-Die SRAM", `${Math.round(sramPct)}% die area`)}>
                        <rect x={dieX + pad} y={y0} width={sramW} height={remH} fill={sCol} fillOpacity={0.22} stroke={sCol} strokeWidth="0.9" />
                        <text x={dieX + pad + 5} y={y0 + remH / 2 + 3} fontFamily="JetBrains Mono, monospace" fontSize="8" fill={sCol}>
                          SRAM ({Math.round(sramPct)}%)
                        </text>
                      </g>
                      {layers.io && (
                        <g style={{ cursor: "pointer" }} onMouseEnter={() => setHov("interconnect", "NoC / I/O", `${Math.round(otherPct)}% die area`)}>
                          <rect x={dieX + pad + sramW + 5} y={y0} width={otherW} height={remH} fill={oCol} fillOpacity={0.18} stroke={oCol} strokeWidth="0.9" />
                          <text x={dieX + pad + sramW + 5 + otherW / 2} y={y0 + remH / 2 + 3} textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="7.5" fill={txtMuted}>
                            I/O
                          </text>
                        </g>
                      )}
                    </g>
                  );
                })()}

                {layers.offDie && totalStacks > 0 && (
                  is3dDram ? (
                    <g style={{ cursor: "pointer" }} onMouseEnter={() => setHov("memory", "3D-Bonded DRAM", `${fmtBw(memTiers.offDie[0]?.bw)} · ${fmtCap(memTiers.offDie[0]?.cap)}`)}>
                      <rect x={dieX + 18} y={dieY + 18} width={dieW - 36} height={dieH - 36} fill="url(#vCadHatch)" stroke="#06B6D4" strokeWidth="1.2" strokeDasharray="4 2" />
                      <rect x={cx - 66} y={cy - 10} width={132} height={20} fill={bg} stroke="#06B6D4" strokeWidth="0.9" />
                      <text x={cx} y={cy + 3} textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="8.5" fill="#06B6D4">
                        3D DRAM · {fmtBw(memTiers.offDie[0]?.bw)}
                      </text>
                    </g>
                  ) : (() => {
                    const leftN = Math.ceil(Math.min(totalStacks, 8) / 2);
                    const rightN = Math.min(totalStacks, 8) - leftN;
                    const mCol = roleFill("memory", topRole === "memory");
                    const m0 = memTiers.offDie[0];
                    const techLbl = cleanTech(m0?.tech ?? "HBM");
                    const drawSide = (n: number, isLeft: boolean) => {
                      if (n <= 0) return null;
                      const sw = 62;
                      const gap = 7;
                      const sh = Math.min(40, (dieH - (n - 1) * gap) / n);
                      const totalH = n * sh + (n - 1) * gap;
                      const sy0 = dieY + (dieH - totalH) / 2;
                      const sx = isLeft ? dieX - 20 - sw : dieX + dieW + 20;
                      return Array.from({ length: n }).map((_, i) => {
                        const yy = sy0 + i * (sh + gap);
                        return (
                          <g key={`m-${isLeft ? "L" : "R"}-${i}`} style={{ cursor: "pointer" }} onMouseEnter={() => setHov("memory", `${techLbl} Stack`, `${fmtBw(m0?.bw)} · ${fmtCap(m0?.cap)}`)}>
                            <line x1={isLeft ? sx + sw : dieX + dieW} y1={yy + sh / 2} x2={isLeft ? dieX : sx} y2={yy + sh / 2} stroke={mCol} strokeWidth="1.2" strokeDasharray="2 2" />
                            <rect x={sx} y={yy} width={sw} height={sh} fill={mCol} fillOpacity={0.18} stroke={mCol} strokeWidth="1" />
                            <text x={sx + sw / 2} y={yy + sh / 2 + 3} textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="8" fill={txtMain}>
                              {techLbl} {isLeft ? i + 1 : leftN + i + 1}
                            </text>
                          </g>
                        );
                      });
                    };
                    return <g>{drawSide(leftN, true)}{drawSide(rightN, false)}</g>;
                  })()
                )}

                {layers.annotations && (
                  <g>
                    <line x1={dieX} y1={dieY - 9} x2={dieX + dieW} y2={dieY - 9} stroke={txtMuted} strokeWidth="0.8" />
                    <line x1={dieX} y1={dieY - 13} x2={dieX} y2={dieY - 5} stroke={txtMuted} strokeWidth="0.8" />
                    <line x1={dieX + dieW} y1={dieY - 13} x2={dieX + dieW} y2={dieY - 5} stroke={txtMuted} strokeWidth="0.8" />
                    <rect x={cx - 64} y={dieY - 17} width={128} height={12} fill={bg} />
                    <text x={cx} y={dieY - 8} textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="8.5" fill={txtMain}>
                      {sideMm.toFixed(1)} × {sideMm.toFixed(1)} mm ({fmtNum(areaMm2, 0)} mm²)
                    </text>
                  </g>
                )}
              </g>
            )}

            {lens === "thermal" && (
              <g>
                <rect x={W - 36} y={40} width={9} height={150} fill="url(#vThermalBar)" stroke={strokeMain} strokeWidth="0.7" />
                <text x={W - 40} y={46} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="8" fill="#EF4444">{limitC.toFixed(0)}°C</text>
                <text x={W - 40} y={190} textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="8" fill="#3B82F6">{ambientC.toFixed(0)}°C</text>
              </g>
            )}
          </svg>
        </div>
      </div>

      {/* Bottom CAD Telemetry Strip */}
      <div className="flex h-6 shrink-0 items-center justify-between border-t border-border bg-[#F3F4F6] px-2 font-mono text-[10px] text-ink-muted">
        <span className="truncate">
          {hovered ? `${hovered.label}: ${hovered.detail}` : topLeg ? `Critical path: ${topLeg.label} (${fmtNum(topLeg.share_pct, 1)}%)` : "Ready"}
        </span>
        <span className="text-ink-subtle">
          Flux: {powerDensity.toFixed(3)} W/mm² · Limit: {limitC.toFixed(0)}°C
        </span>
      </div>
    </div>
  );
}
