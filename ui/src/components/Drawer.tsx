import { useEffect, useMemo, useRef, useState } from "react";
import type { EvaluateResponse, ExtractResponse, MemoryRow } from "../types";
import type { Override } from "../config";
import { coerce, fmtNum, formatValue } from "../config";
import { copyText, sanitizeSvg } from "../util";
import { IconClip, IconCopy, IconFit, IconMinus, IconPlus } from "../icons";

export type DrawerTab = "floorplan" | "memory" | "provenance" | "extraction" | "yaml";

interface Props {
  open: boolean;
  setOpen: (v: boolean) => void;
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
  onTryHardware: (yaml: string, label: string) => void;
  hosted: boolean;
  toast: (msg: string) => void;
}

const TABS: Array<{ id: DrawerTab; label: string }> = [
  { id: "floorplan", label: "Floorplan" },
  { id: "memory", label: "Memory Hierarchy" },
  { id: "provenance", label: "Provenance" },
  { id: "extraction", label: "Spec Extraction" },
  { id: "yaml", label: "YAML & Diff" },
];

export function Drawer(p: Props) {
  return (
    <section className="card" aria-label="Technical inspector">
      <div className="card-head">
        <span className="card-title">Deep Inspector</span>
        <span className="spacer" />
        <div className="seg-ctrl inspector-tabs">
          {TABS.map((t) => (
            <button key={t.id} type="button" className={p.tab === t.id ? "on" : ""} onClick={() => p.setTab(t.id)}>
              {t.label}
              {t.id === "extraction" && p.extraction ? " •" : ""}
            </button>
          ))}
        </div>
      </div>

      <div className="card-body">
        {p.tab === "floorplan" && <FloorplanView svg={p.result?.floorplan_svg ?? null} />}
        {p.tab === "memory" && <MemoryView rows={p.result?.memory_table ?? []} />}
        {p.tab === "provenance" && <ProvenanceView rows={p.result?.provenance ?? []} onAssert={p.onAssert} />}
        {p.tab === "extraction" && (
          <ExtractionView
            data={p.extraction}
            onAttach={p.onAttach}
            onSavePreset={p.onSavePreset}
            onTryHardware={p.onTryHardware}
            hosted={p.hosted}
          />
        )}
        {p.tab === "yaml" && (
          <YamlView
            effectiveYaml={p.effectiveYaml}
            resolvedYaml={p.result?.resolved_yaml ?? ""}
            diffLines={p.result?.diff_lines ?? []}
            onApplyYaml={p.onApplyYaml}
            toast={p.toast}
          />
        )}
      </div>
    </section>
  );
}

function FloorplanView({ svg }: { svg: string | null }) {
  const clean = useMemo(() => sanitizeSvg(svg ?? ""), [svg]);
  const box = useRef<HTMLDivElement | null>(null);
  const inner = useRef<HTMLDivElement | null>(null);
  const [t, setT] = useState({ x: 24, y: 20, k: 0.75 });
  const drag = useRef<{ x: number; y: number; tx: number; ty: number } | null>(null);

  const fit = () => {
    const b = box.current;
    const s = inner.current?.querySelector("svg");
    if (!b || !s) return;
    const bw = b.clientWidth - 40;
    const bh = b.clientHeight - 40;
    const sw = s.viewBox?.baseVal?.width || s.getBoundingClientRect().width || 600;
    const sh = s.viewBox?.baseVal?.height || s.getBoundingClientRect().height || 400;
    const k = Math.min(bw / sw, bh / sh, 1.4);
    setT({ x: (b.clientWidth - sw * k) / 2, y: (b.clientHeight - sh * k) / 2, k });
  };

  useEffect(() => {
    if (clean) window.setTimeout(fit, 30);
  }, [clean]);

  if (!clean) return <div className="empty">No floorplan SVG reported for this hardware configuration.</div>;

  const zoom = (f: number) => setT((cur) => ({ ...cur, k: Math.max(0.2, Math.min(4, cur.k * f)) }));

  return (
    <div>
      <div
        ref={box}
        className="fp-box"
        onDoubleClick={fit}
        onWheel={(e) => { e.preventDefault(); zoom(e.deltaY < 0 ? 1.15 : 1 / 1.15); }}
        onMouseDown={(e) => { drag.current = { x: e.clientX, y: e.clientY, tx: t.x, ty: t.y }; }}
        onMouseMove={(e) => {
          if (!drag.current) return;
          setT((cur) => ({ ...cur, x: drag.current!.tx + e.clientX - drag.current!.x, y: drag.current!.ty + e.clientY - drag.current!.y }));
        }}
        onMouseUp={() => { drag.current = null; }}
        onMouseLeave={() => { drag.current = null; }}
      >
        <div className="fp-ctrl" onMouseDown={(e) => e.stopPropagation()}>
          <button type="button" className="icon-btn" title="Zoom in" onClick={() => zoom(1.25)}><IconPlus /></button>
          <button type="button" className="icon-btn" title="Zoom out" onClick={() => zoom(1 / 1.25)}><IconMinus /></button>
          <button type="button" className="icon-btn" title="Fit to view" onClick={fit}><IconFit /></button>
        </div>
        <div ref={inner} className="fp-inner" style={{ transform: `translate(${t.x}px, ${t.y}px) scale(${t.k})` }} dangerouslySetInnerHTML={{ __html: clean }} />
      </div>
      <div className="faint" style={{ fontSize: 12, marginTop: 8 }}>
        Scroll to zoom · drag to pan · double-click to fit · {Math.round(t.k * 100)}%
      </div>
    </div>
  );
}

function MemoryView({ rows }: { rows: MemoryRow[] }) {
  if (!rows.length) return <div className="empty">No memory hierarchy table reported for this run.</div>;
  return (
    <div className="tbl-wrap">
      <table className="tbl">
        <thead>
          <tr>
            <th>Tier</th>
            <th className="num">Capacity (GB)</th>
            <th className="num">Bandwidth (GB/s)</th>
            <th className="num">Energy (pJ/bit)</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              <td className="mono">{r.tier}</td>
              <td className="num">{fmtNum(r.capacity_gb, 2)}</td>
              <td className="num">{fmtNum(r.bandwidth_gb_s, 1)}</td>
              <td className="num">{fmtNum(r.energy_pj_per_bit, 2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ProvenanceView({ rows, onAssert }: { rows: EvaluateResponse["provenance"]; onAssert: (path: string, v: unknown, src: string) => void }) {
  const [active, setActive] = useState<string | null>(null);
  const [val, setVal] = useState("");
  const [src, setSrc] = useState("");

  if (!rows?.length) return <div className="empty">Provenance records appear after evaluation.</div>;
  return (
    <div className="tbl-wrap">
      <table className="tbl">
        <thead>
          <tr>
            <th>Parameter</th>
            <th>Value</th>
            <th>Status</th>
            <th>Source</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.path}>
              <td>
                <div style={{ fontWeight: 500 }}>{r.label}</div>
                <div className="mono faint" style={{ fontSize: 11 }}>{r.path}</div>
              </td>
              <td className="mono">{formatValue(r.value)}</td>
              <td><span className={`pill ${r.status ?? ""}`}>{r.status ?? "characterized"}</span></td>
              <td className="muted" style={{ maxWidth: 340 }}>{r.source ?? "—"}</td>
              <td>
                {r.overridable_as_asserted && (
                  active === r.path ? (
                    <div className="row" style={{ gap: 6 }}>
                      <input className="input mono" style={{ width: 90, height: 28 }} value={val} onChange={(e) => setVal(e.target.value)} />
                      <input className="input" style={{ width: 130, height: 28 }} placeholder="Source" value={src} onChange={(e) => setSrc(e.target.value)} />
                      <button type="button" className="btn sm primary" onClick={() => { onAssert(r.path, coerce(val, r.value), src || "user asserted"); setActive(null); }}>Set</button>
                    </div>
                  ) : (
                    <button type="button" className="btn sm" onClick={() => { setActive(r.path); setVal(formatValue(r.value)); setSrc(""); }}>
                      Assert
                    </button>
                  )
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ExtractionView({
  data, onAttach, onSavePreset, onTryHardware, hosted,
}: {
  data: ExtractResponse | null;
  onAttach: () => void;
  onSavePreset: (name: string, kind: string, yaml: string) => Promise<void>;
  onTryHardware: (yaml: string, label: string) => void;
  hosted: boolean;
}) {
  const [name, setName] = useState(data?.suggested_name ?? "custom_chip");
  useEffect(() => { if (data?.suggested_name) setName(data.suggested_name); }, [data?.suggested_name]);

  if (!data) {
    return (
      <div className="empty">
        <div style={{ marginBottom: 12 }}>Drop a chip datasheet PDF, Markdown spec, Triton/CUDA kernel, or Hugging Face config.json.</div>
        <button type="button" className="btn primary" onClick={onAttach}><IconClip /> Attach Spec or Kernel</button>
      </div>
    );
  }

  return (
    <div className="col">
      <div className="row" style={{ flexWrap: "wrap", justifyContent: "space-between" }}>
        <div className="row">
          <span className="pill explicit">{data.detected_kind}</span>
          <strong>{data.suggested_name}</strong>
        </div>
        <div className="row" style={{ flexWrap: "wrap" }}>
          <button type="button" className="btn sm primary" onClick={() => onTryHardware(data.config_yaml ?? "", data.suggested_name ?? "custom_chip")}>
            Evaluate now
          </button>
          {!hosted && (
            <>
              <input className="input mono" style={{ width: 150, height: 30 }} value={name} onChange={(e) => setName(e.target.value)} />
              <button type="button" className="btn sm" onClick={() => void onSavePreset(name, data.detected_kind ?? "hardware", data.config_yaml ?? "")}>
                Save preset
              </button>
            </>
          )}
        </div>
      </div>

      {(data.extractions?.length ?? 0) > 0 && (
        <div className="tbl-wrap">
          <table className="tbl">
            <thead>
              <tr><th>Field</th><th>Value</th><th>Status</th><th>Citation</th></tr>
            </thead>
            <tbody>
              {data.extractions!.map((e, i) => (
                <tr key={i}>
                  <td><div style={{ fontWeight: 500 }}>{e.label}</div><div className="mono faint" style={{ fontSize: 11 }}>{e.field}</div></td>
                  <td className="mono">{String(e.value)}</td>
                  <td><span className={`pill ${e.status}`}>{e.status}</span></td>
                  <td className="muted">{e.citation || e.formula || "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {(data.gaps?.length ?? 0) > 0 && (
        <div className="banner warn">
          <strong>Not in your document (impact-ranked defaults)</strong>
          {data.gaps!.map((g, i) => (
            <div key={i} className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
              <span><strong>{g.label}</strong> ({g.field} = {String(g.default_value)}) — {g.reason}</span>
              {g.impact_label && <span className="impact-badge">{g.impact_label}</span>}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function YamlView({
  effectiveYaml, resolvedYaml, diffLines, onApplyYaml, toast,
}: {
  effectiveYaml: string;
  resolvedYaml: string;
  diffLines: string[];
  onApplyYaml: (y: string) => void;
  toast: (m: string) => void;
}) {
  const [mode, setMode] = useState<"edit" | "resolved">("edit");
  const [draft, setDraft] = useState(effectiveYaml);
  useEffect(() => setDraft(effectiveYaml), [effectiveYaml]);

  return (
    <div className="col" style={{ gap: 12 }}>
      <div className="row" style={{ flexWrap: "wrap", justifyContent: "space-between" }}>
        <div className="seg-ctrl">
          <button type="button" className={mode === "edit" ? "on" : ""} onClick={() => setMode("edit")}>Editable YAML</button>
          <button type="button" className={mode === "resolved" ? "on" : ""} onClick={() => setMode("resolved")}>Resolved YAML</button>
        </div>
        <div className="row">
          <button type="button" className="btn sm" onClick={() => void copyText(mode === "edit" ? draft : resolvedYaml).then(() => toast("YAML copied"))}>
            <IconCopy /> Copy
          </button>
          {mode === "edit" && (
            <button type="button" className="btn sm primary" onClick={() => onApplyYaml(draft)}>
              Apply YAML
            </button>
          )}
        </div>
      </div>

      {diffLines.length > 0 && (
        <div className="explain-bar mono" style={{ fontSize: 12 }}>
          {diffLines.join("   ")}
        </div>
      )}

      {mode === "edit" ? (
        <textarea className="yaml-box" value={draft} onChange={(e) => setDraft(e.target.value)} spellCheck={false} />
      ) : (
        <pre className="yaml-box" style={{ margin: 0, overflowX: "auto" }}>{resolvedYaml || effectiveYaml}</pre>
      )}
    </div>
  );
}
