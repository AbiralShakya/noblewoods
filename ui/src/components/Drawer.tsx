import { useEffect, useMemo, useRef, useState } from "react";
import type { EvaluateResponse, ExtractResponse, MemoryRow, ProvenanceRow } from "../types";
import type { Override } from "../config";
import { fmtNum, formatValue } from "../config";
import { copyText, sanitizeSvg } from "../util";
import { IconAssert, IconChevron, IconCopy, IconFit, IconMinus, IconPanel, IconPaperclip, IconPlus, IconSave } from "../icons";
import { AssertPopover } from "./Popover";

export type DrawerTab = "floorplan" | "memory" | "provenance" | "extraction" | "yaml";

const TABS: Array<{ id: DrawerTab; label: string }> = [
  { id: "floorplan", label: "Floorplan" },
  { id: "memory", label: "Memory" },
  { id: "provenance", label: "Provenance" },
  { id: "extraction", label: "Extraction" },
  { id: "yaml", label: "YAML / Diff" },
];

interface Props {
  open: boolean;
  setOpen: (o: boolean) => void;
  tab: DrawerTab;
  setTab: (t: DrawerTab) => void;
  result: EvaluateResponse | null;
  effectiveYaml: string;
  overrides: Override[];
  onAssert: (path: string, value: unknown, source: string) => void;
  onApplyYaml: (yaml: string) => void;
  extraction: ExtractResponse | null;
  onAttach: () => void;
  onSavePreset: (name: string, kind: string, yaml: string) => Promise<void>;
  onTryHardware: (yaml: string) => void;
  hosted: boolean;
  toast: (s: string) => void;
}

export function Drawer(p: Props) {
  return (
    <aside className={`drawer ${p.open ? "open" : ""}`}>
      <nav className="drawer-tabs" aria-label="Inspector">
        <button className="icon-btn" style={{ margin: "0 auto 6px" }} title={p.open ? "Collapse inspector" : "Expand inspector"} onClick={() => p.setOpen(!p.open)}>
          {p.open ? <IconChevron /> : <IconPanel />}
        </button>
        {TABS.map((t) => (
          <button
            key={t.id}
            className={`drawer-tab ${p.open && p.tab === t.id ? "active" : ""}`}
            onClick={() => { p.setTab(t.id); p.setOpen(true); }}
          >
            {t.label}
            {t.id === "extraction" && p.extraction ? " •" : ""}
          </button>
        ))}
      </nav>
      {p.open && (
        <div className="drawer-body">
          <div className="drawer-head">
            <span className="panel-title">{TABS.find((t) => t.id === p.tab)?.label}</span>
          </div>
          <div className="drawer-content">
            {p.tab === "floorplan" && <Floorplan svg={p.result?.floorplan_svg ?? null} />}
            {p.tab === "memory" && <MemoryTable rows={p.result?.memory_table ?? []} />}
            {p.tab === "provenance" && <Provenance rows={p.result?.provenance ?? []} overrides={p.overrides} onAssert={p.onAssert} />}
            {p.tab === "extraction" && (
              <ExtractionReview x={p.extraction} onAttach={p.onAttach} onSave={p.onSavePreset} onTry={p.onTryHardware} hosted={p.hosted} />
            )}
            {p.tab === "yaml" && <YamlView result={p.result} effectiveYaml={p.effectiveYaml} overrides={p.overrides} onApply={p.onApplyYaml} toast={p.toast} />}
          </div>
        </div>
      )}
    </aside>
  );
}

// ---------------- floorplan ----------------

function Floorplan({ svg }: { svg: string | null }) {
  const box = useRef<HTMLDivElement>(null);
  const inner = useRef<HTMLDivElement>(null);
  const [t, setT] = useState({ x: 0, y: 0, k: 1 });
  const drag = useRef<{ x: number; y: number; tx: number; ty: number } | null>(null);
  const clean = useMemo(() => (svg ? sanitizeSvg(svg) : null), [svg]);

  const fit = () => {
    const b = box.current, i = inner.current?.firstElementChild as SVGSVGElement | null;
    if (!b || !i) return;
    const bw = b.clientWidth, bh = b.clientHeight;
    const r = i.getBoundingClientRect();
    const iw = r.width / t.k || 1, ih = r.height / t.k || 1;
    const k = Math.min(bw / iw, bh / ih) * 0.94;
    setT({ k, x: (bw - iw * k) / 2, y: (bh - ih * k) / 2 });
  };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { const id = requestAnimationFrame(fit); return () => cancelAnimationFrame(id); }, [clean]);

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      const mx = e.clientX - r.left, my = e.clientY - r.top;
      setT((s) => {
        const k = Math.min(40, Math.max(0.1, s.k * Math.exp(-e.deltaY * 0.0015)));
        return { k, x: mx - ((mx - s.x) * k) / s.k, y: my - ((my - s.y) * k) / s.k };
      });
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [clean]);

  if (!clean) return <div className="empty">No floorplan for this design.</div>;
  const zoom = (f: number) => {
    const b = box.current;
    const cx = (b?.clientWidth ?? 0) / 2, cy = (b?.clientHeight ?? 0) / 2;
    setT((s) => {
      const k = Math.min(40, Math.max(0.1, s.k * f));
      return { k, x: cx - ((cx - s.x) * k) / s.k, y: cy - ((cy - s.y) * k) / s.k };
    });
  };
  return (
    <>
      <div
        className="fp"
        ref={box}
        onMouseDown={(e) => { drag.current = { x: e.clientX, y: e.clientY, tx: t.x, ty: t.y }; }}
        onMouseMove={(e) => {
          const d = drag.current;
          if (d) setT((s) => ({ ...s, x: d.tx + e.clientX - d.x, y: d.ty + e.clientY - d.y }));
        }}
        onMouseUp={() => { drag.current = null; }}
        onMouseLeave={() => { drag.current = null; }}
        onDoubleClick={fit}
      >
        <div className="fp-ctrl" onMouseDown={(e) => e.stopPropagation()}>
          <button className="icon-btn" title="Zoom in" onClick={() => zoom(1.3)}><IconPlus /></button>
          <button className="icon-btn" title="Zoom out" onClick={() => zoom(1 / 1.3)}><IconMinus /></button>
          <button className="icon-btn" title="Fit" onClick={fit}><IconFit /></button>
        </div>
        <div ref={inner} className="fp-inner" style={{ transform: `translate(${t.x}px, ${t.y}px) scale(${t.k})` }} dangerouslySetInnerHTML={{ __html: clean }} />
      </div>
      <div className="faint" style={{ fontSize: 11.5, marginTop: 6 }}>Scroll to zoom · drag to pan · double-click to fit · {Math.round(t.k * 100)}%</div>
    </>
  );
}

// ---------------- memory ----------------

const MEM_COLS: Array<{ key: string; label: string; unit?: string }> = [
  { key: "capacity_gb", label: "Capacity", unit: "GB" },
  { key: "bandwidth_gb_s", label: "Bandwidth", unit: "GB/s" },
  { key: "energy_pj_per_bit", label: "Energy", unit: "pJ/bit" },
];

function MemoryTable({ rows }: { rows: MemoryRow[] }) {
  if (!rows.length) return <div className="empty">No memory hierarchy reported.</div>;
  const extra = [...new Set(rows.flatMap((r) => Object.keys(r)))].filter((k) => k !== "tier" && !MEM_COLS.some((c) => c.key === k));
  const cols = [...MEM_COLS, ...extra.map((k) => ({ key: k, label: k.replace(/_/g, " "), unit: undefined }))];
  return (
    <div style={{ overflowX: "auto" }}>
      <table className="tbl">
        <thead>
          <tr>
            <th>Tier</th>
            {cols.map((c) => <th key={c.key} className="num">{c.label}{c.unit ? <span className="faint" style={{ textTransform: "none" }}> {c.unit}</span> : null}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              <td className="mono">{r.tier}</td>
              {cols.map((c) => {
                const v = r[c.key];
                return <td key={c.key} className={typeof v === "number" ? "num" : ""}>{typeof v === "number" ? fmtNum(v) : formatValue(v)}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ---------------- provenance ----------------

function Provenance({ rows, overrides, onAssert }: { rows: ProvenanceRow[]; overrides: Override[]; onAssert: (path: string, v: unknown, src: string) => void }) {
  const [filter, setFilter] = useState("");
  const [open, setOpen] = useState<string | null>(null);
  const asserted = overrides.filter((o) => o.origin === "asserted");
  const shown = rows.filter((r) => !filter || `${r.path} ${r.label} ${r.source ?? ""} ${r.status ?? ""}`.toLowerCase().includes(filter.toLowerCase()));
  const counts = rows.reduce<Record<string, number>>((m, r) => ({ ...m, [r.status ?? "unknown"]: (m[r.status ?? "unknown"] ?? 0) + 1 }), {});
  return (
    <div className="col" style={{ gap: 12 }}>
      <div>
        <div className="section-title">Asserted by you <span className="count">{asserted.length}</span></div>
        {asserted.length === 0 ? (
          <div className="faint" style={{ fontSize: 12 }}>No asserted values. Use <IconAssert size={11} /> on an estimate to replace it with your own figure and source.</div>
        ) : asserted.map((o) => (
          <div key={o.path} className="ovr asserted" style={{ height: "auto", padding: "5px 8px", flexDirection: "column", alignItems: "stretch", gap: 2 }}>
            <div className="row"><span className="path">{o.path}</span><span className="val">{formatValue(o.value)}</span></div>
            <div className="faint" style={{ fontFamily: "var(--font-sans)", fontSize: 11 }}>{o.source}</div>
          </div>
        ))}
      </div>
      <div>
        <div className="section-title">
          <span>Model inputs <span className="count">{rows.length}</span></span>
        </div>
        <div className="chips" style={{ marginBottom: 8 }}>
          {Object.entries(counts).map(([k, n]) => <span key={k} className={`pill status-${k} neutral`}>{k} · {n}</span>)}
        </div>
        <input className="input" placeholder="Filter by path, label, or source" value={filter} onChange={(e) => setFilter(e.target.value)} style={{ marginBottom: 8 }} />
        {shown.length === 0 ? <div className="empty">No inputs match.</div> : (
          <table className="tbl">
            <thead><tr><th>Input</th><th className="num">Value</th><th></th></tr></thead>
            <tbody>
              {shown.map((r) => (
                <tr key={r.path}>
                  <td>
                    <div className="row" style={{ gap: 6 }}>
                      <span style={{ fontWeight: 500 }}>{r.label}</span>
                      {r.status && <span className={`pill status-${r.status.toLowerCase()} neutral`}>{r.status}</span>}
                    </div>
                    <div className="mono faint" style={{ fontSize: 10.5 }}>{r.path}</div>
                    {r.source && <div className="muted" style={{ fontSize: 11.5, marginTop: 2 }}>{r.source}</div>}
                  </td>
                  <td className="num">{formatValue(r.value)}</td>
                  <td style={{ width: 28, position: "relative" }}>
                    {r.overridable_as_asserted && (
                      <button className="icon-btn" title="Override as asserted" onClick={() => setOpen(r.path)}><IconAssert /></button>
                    )}
                    {open === r.path && (
                      <AssertPopover path={r.path} label={r.label} current={r.value} onAssert={(v, s) => onAssert(r.path, v, s)} onClose={() => setOpen(null)} style={{ right: 0, top: 30 }} />
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}

// ---------------- extraction review ----------------

function ExtractionReview({
  x, onAttach, onSave, onTry, hosted,
}: {
  x: ExtractResponse | null;
  onAttach: () => void;
  onSave: (name: string, kind: string, yaml: string) => Promise<void>;
  onTry: (yaml: string) => void;
  hosted: boolean;
}) {
  const [yaml, setYaml] = useState(x?.config_yaml ?? "");
  const [name, setName] = useState(x?.suggested_name ?? "");
  const [checked, setChecked] = useState<Record<number, boolean>>({});
  const [saving, setSaving] = useState(false);
  useEffect(() => {
    setYaml(x?.config_yaml ?? "");
    setName(x?.suggested_name ?? "");
    setChecked({});
  }, [x]);
  if (!x) {
    return (
      <div className="empty">
        <div style={{ marginBottom: 10 }}>Attach a datasheet, paper, or kernel to extract a hardware or workload description with citations for every number.</div>
        <button className="btn" onClick={onAttach}><IconPaperclip /> Attach Spec/Kernel</button>
      </div>
    );
  }
  const ops = (x.op_graph ?? []).map((o) => (typeof o === "string" ? { label: o } : { ...o, label: o.label ?? o.name ?? o.op ?? o.id ?? "op" }));
  const kind = x.detected_kind ?? "hardware";
  return (
    <div className="col" style={{ gap: 14 }}>
      <div className="row">
        <span className="pill explicit">{kind}</span>
        <span className="muted" style={{ fontSize: 12 }}>{(x.extractions ?? []).length} values extracted · {(x.gaps ?? []).length} gaps</span>
      </div>

      <div>
        <div className="section-title">Extracted values</div>
        {(x.extractions ?? []).length === 0 ? <div className="faint">Nothing extracted.</div> : (
          <table className="tbl">
            <thead><tr><th>Field</th><th className="num">Value</th></tr></thead>
            <tbody>
              {(x.extractions ?? []).map((e, i) => (
                <tr key={i}>
                  <td>
                    <div className="row" style={{ gap: 6 }}>
                      <span style={{ fontWeight: 500 }}>{e.label ?? e.field}</span>
                      {e.status && <span className={`pill status-${e.status.toLowerCase()} neutral`}>{e.status}</span>}
                    </div>
                    <div className="mono faint" style={{ fontSize: 10.5 }}>{e.field}</div>
                    {e.citation && <div className="cite">{e.citation}</div>}
                    {e.formula && <div className="mono muted" style={{ fontSize: 10.5, marginTop: 3 }}>= {e.formula}</div>}
                  </td>
                  <td className="num">{formatValue(e.value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div>
        <div className="section-title">Not in your doc <span className="count">{(x.gaps ?? []).length}</span></div>
        {(x.gaps ?? []).length === 0 && <div className="faint" style={{ fontSize: 12 }}>Every input the model needs was found in the document.</div>}
        {(x.gaps ?? []).map((g, i) => (
          <div key={i} className="gap-card">
            <div className="row">
              <span style={{ fontWeight: 500 }} className="grow">{g.label ?? g.field}</span>
              {g.impact_label && <span className="impact hi">{g.impact_label}</span>}
            </div>
            <div className="mono faint" style={{ fontSize: 10.5 }}>{g.field} · using default <span style={{ color: "var(--text)" }}>{formatValue(g.default_value)}</span></div>
            {g.reason && <div className="muted" style={{ fontSize: 11.5, marginTop: 3 }}>{g.reason}</div>}
          </div>
        ))}
      </div>

      {ops.length > 0 && (
        <div>
          <div className="section-title">Op graph checklist <span className="count">{Object.values(checked).filter(Boolean).length}/{ops.length} reviewed</span></div>
          {ops.map((o, i) => (
            <label key={i} className="check">
              <input type="checkbox" checked={!!checked[i]} onChange={(e) => setChecked({ ...checked, [i]: e.target.checked })} />
              <span className="mono grow">{o.label}</span>
              {"supported" in o && o.supported === false && <span className="pill asserted">unsupported</span>}
              {"status" in o && o.status && <span className="pill neutral">{o.status}</span>}
            </label>
          ))}
        </div>
      )}

      {(x.unmodeled_notes ?? []).length > 0 && (
        <div className="banner warn">
          <div><span className="banner-title" style={{ color: "var(--warn)" }}>Not modeled</span>
            <ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>{x.unmodeled_notes!.map((n, i) => <li key={i}>{n}</li>)}</ul>
          </div>
        </div>
      )}

      <div>
        <div className="section-title">Extracted YAML</div>
        <textarea className="input" rows={12} value={yaml} onChange={(e) => setYaml(e.target.value)} spellCheck={false} />
      </div>

      <div className="col">
        <label className="field">
          Preset name
          <input className="input mono" value={name} onChange={(e) => setName(e.target.value.replace(/[^\w.-]/g, "_"))} />
        </label>
        <div className="row">
          {kind === "hardware" && <button className="btn" onClick={() => onTry(yaml)}>Try in workbench</button>}
          <span className="spacer" />
          <button
            className="btn primary"
            disabled={hosted || saving || !name || !yaml.trim()}
            title={hosted ? "Local presets are disabled on hosted servers" : "Save into your local preset library"}
            onClick={async () => { setSaving(true); try { await onSave(name, kind, yaml); } finally { setSaving(false); } }}
          >
            <IconSave /> {saving ? "Saving…" : "Save as Local Preset"}
          </button>
        </div>
        {hosted && <div className="faint" style={{ fontSize: 11.5 }}>This server is hosted; run the workbench locally to keep presets.</div>}
      </div>
    </div>
  );
}

// ---------------- YAML / diff ----------------

function YamlView({ result, effectiveYaml, overrides, onApply, toast }: { result: EvaluateResponse | null; effectiveYaml: string; overrides: Override[]; onApply: (y: string) => void; toast: (s: string) => void }) {
  const [sub, setSub] = useState<"config" | "resolved" | "diff">("config");
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(effectiveYaml);
  useEffect(() => { if (!editing) setDraft(effectiveYaml); }, [effectiveYaml, editing]);
  const diff = result?.diff_lines?.length ? result.diff_lines : overrides.map((o) => `+ ${o.origin === "asserted" ? "asserted." : ""}${o.path}: ${formatValue(o.value)}`);
  const text = sub === "config" ? effectiveYaml : sub === "resolved" ? (result?.resolved_yaml ?? "") : diff.join("\n");
  return (
    <div className="col" style={{ gap: 10 }}>
      <div className="row">
        <div className="seg-ctrl">
          <button className={sub === "config" ? "on" : ""} onClick={() => setSub("config")}>Config</button>
          <button className={sub === "resolved" ? "on" : ""} onClick={() => setSub("resolved")}>Resolved</button>
          <button className={sub === "diff" ? "on" : ""} onClick={() => setSub("diff")}>Diff</button>
        </div>
        <span className="spacer" />
        {sub === "config" && !editing && <button className="btn sm" onClick={() => setEditing(true)}>Edit</button>}
        <button className="btn sm" onClick={async () => toast((await copyText(sub === "config" && editing ? draft : text)) ? "Copied" : "Copy failed")}><IconCopy size={12} /> Copy</button>
      </div>
      {sub === "config" && editing ? (
        <>
          <textarea className="input" rows={28} value={draft} onChange={(e) => setDraft(e.target.value)} spellCheck={false} />
          <div className="row" style={{ justifyContent: "flex-end" }}>
            <button className="btn sm ghost" onClick={() => { setEditing(false); setDraft(effectiveYaml); }}>Cancel</button>
            <button className="btn sm primary" onClick={() => { onApply(draft); setEditing(false); }}>Apply as base</button>
          </div>
        </>
      ) : sub === "diff" ? (
        <pre className="code">
          {diff.length === 0 ? <span className="faint">No changes from the base.</span> : diff.map((l, i) => (
            <div key={i} className={l.startsWith("+") ? "diff-add" : l.startsWith("-") ? "diff-del" : ""}>{l}</div>
          ))}
        </pre>
      ) : (
        <pre className="code">{text || <span className="faint">{sub === "resolved" ? "The server did not return a resolved config." : "Empty."}</span>}</pre>
      )}
    </div>
  );
}
