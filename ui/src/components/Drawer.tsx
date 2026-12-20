import { useEffect, useMemo, useRef, useState } from "react";
import { Copy, Maximize2, Minus, Paperclip, Plus } from "lucide-react";
import type { EvaluateResponse, ExtractResponse, MemoryRow } from "../types";
import type { Override } from "../config";
import { coerce, fmtNum, formatValue } from "../config";
import { copyText, sanitizeSvg } from "../util";
import { Badge, Button, Card, CardBody, CardHeader, CardTitle, Input, SegmentedControl } from "./ui/primitives";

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
  hero?: boolean;
}

const TABS: Array<{ id: DrawerTab; label: string }> = [
  { id: "floorplan", label: "Floorplan" },
  { id: "memory", label: "Memory" },
  { id: "provenance", label: "Provenance" },
  { id: "extraction", label: "Spec Review" },
  { id: "yaml", label: "YAML" },
];

export function Drawer(p: Props) {
  return (
    <Card hero={p.hero} aria-label="Technical inspector">
      <CardHeader>
        <CardTitle>Inspector</CardTitle>
        <div className="flex-1" />
        <SegmentedControl value={p.tab} onChange={p.setTab} options={TABS} className="flex-wrap" />
      </CardHeader>

      <CardBody>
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
      </CardBody>
    </Card>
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

  if (!clean) return <div className="py-10 text-center text-sm text-ink-subtle">No floorplan SVG reported for this configuration.</div>;

  const zoom = (f: number) => setT((cur) => ({ ...cur, k: Math.max(0.2, Math.min(4, cur.k * f)) }));

  return (
    <div>
      <div
        ref={box}
        onDoubleClick={fit}
        onWheel={(e) => { e.preventDefault(); zoom(e.deltaY < 0 ? 1.15 : 1 / 1.15); }}
        onMouseDown={(e) => { drag.current = { x: e.clientX, y: e.clientY, tx: t.x, ty: t.y }; }}
        onMouseMove={(e) => {
          if (!drag.current) return;
          setT((cur) => ({ ...cur, x: drag.current!.tx + e.clientX - drag.current!.x, y: drag.current!.ty + e.clientY - drag.current!.y }));
        }}
        onMouseUp={() => { drag.current = null; }}
        onMouseLeave={() => { drag.current = null; }}
        className="bg-dot-grid relative h-[340px] cursor-grab overflow-hidden rounded-xl border border-border active:cursor-grabbing"
      >
        <div className="absolute top-3 right-3 z-10 flex gap-1.5" onMouseDown={(e) => e.stopPropagation()}>
          <Button size="icon" title="Zoom in" onClick={() => zoom(1.25)}><Plus className="h-3.5 w-3.5" /></Button>
          <Button size="icon" title="Zoom out" onClick={() => zoom(1 / 1.25)}><Minus className="h-3.5 w-3.5" /></Button>
          <Button size="icon" title="Fit" onClick={fit}><Maximize2 className="h-3.5 w-3.5" /></Button>
        </div>
        <div ref={inner} className="inline-block origin-top-left" style={{ transform: `translate(${t.x}px, ${t.y}px) scale(${t.k})` }} dangerouslySetInnerHTML={{ __html: clean }} />
      </div>
      <div className="mt-2 text-xs text-ink-subtle">Scroll to zoom · drag to pan · double-click to fit · {Math.round(t.k * 100)}%</div>
    </div>
  );
}

function MemoryView({ rows }: { rows: MemoryRow[] }) {
  if (!rows.length) return <div className="py-10 text-center text-sm text-ink-subtle">No memory hierarchy table reported.</div>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-sm">
        <thead>
          <tr className="border-b border-border text-left text-[11px] font-semibold tracking-wider text-ink-subtle uppercase">
            <th className="px-3 py-2.5">Tier</th>
            <th className="px-3 py-2.5 text-right">Capacity (GB)</th>
            <th className="px-3 py-2.5 text-right">Bandwidth (GB/s)</th>
            <th className="px-3 py-2.5 text-right">Energy (pJ/bit)</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-canvas-subtle">
          {rows.map((r, i) => (
            <tr key={i}>
              <td className="px-3 py-2.5 font-mono text-xs font-medium text-ink">{r.tier}</td>
              <td className="px-3 py-2.5 text-right font-mono text-xs tabular-nums">{fmtNum(r.capacity_gb, 2)}</td>
              <td className="px-3 py-2.5 text-right font-mono text-xs tabular-nums">{fmtNum(r.bandwidth_gb_s, 1)}</td>
              <td className="px-3 py-2.5 text-right font-mono text-xs tabular-nums">{fmtNum(r.energy_pj_per_bit, 2)}</td>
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

  if (!rows?.length) return <div className="py-10 text-center text-sm text-ink-subtle">Provenance records appear after evaluation.</div>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-sm">
        <thead>
          <tr className="border-b border-border text-left text-[11px] font-semibold tracking-wider text-ink-subtle uppercase">
            <th className="px-3 py-2.5">Parameter</th>
            <th className="px-3 py-2.5">Value</th>
            <th className="px-3 py-2.5">Status</th>
            <th className="px-3 py-2.5">Source</th>
            <th className="px-3 py-2.5" />
          </tr>
        </thead>
        <tbody className="divide-y divide-canvas-subtle">
          {rows.map((r) => (
            <tr key={r.path}>
              <td className="px-3 py-2.5">
                <div className="text-xs font-medium text-ink">{r.label}</div>
                <div className="font-mono text-[10.5px] text-ink-subtle">{r.path}</div>
              </td>
              <td className="px-3 py-2.5 font-mono text-xs">{formatValue(r.value)}</td>
              <td className="px-3 py-2.5">
                <Badge tone={r.status === "asserted" ? "rust" : r.status === "estimate" ? "warn" : "neutral"}>
                  {r.status ?? "characterized"}
                </Badge>
              </td>
              <td className="max-w-xs px-3 py-2.5 text-xs text-ink-muted">{r.source ?? "—"}</td>
              <td className="px-3 py-2.5 text-right">
                {r.overridable_as_asserted && (
                  active === r.path ? (
                    <div className="flex items-center justify-end gap-1.5">
                      <Input className="h-7 w-20 font-mono text-xs" value={val} onChange={(e) => setVal(e.target.value)} />
                      <Input className="h-7 w-32 text-xs" placeholder="Source" value={src} onChange={(e) => setSrc(e.target.value)} />
                      <Button size="sm" variant="primary" className="h-7" onClick={() => { onAssert(r.path, coerce(val, r.value), src || "user asserted"); setActive(null); }}>
                        Set
                      </Button>
                    </div>
                  ) : (
                    <Button size="sm" className="h-7" onClick={() => { setActive(r.path); setVal(formatValue(r.value)); setSrc(""); }}>
                      Assert
                    </Button>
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
      <div className="flex flex-col items-center gap-3 py-10 text-center">
        <p className="max-w-md text-sm text-ink-subtle">
          Drop a chip datasheet PDF, Markdown spec, Triton/CUDA kernel, or Hugging Face config.json to extract a cited VLSR config.
        </p>
        <Button variant="primary" onClick={onAttach}>
          <Paperclip className="h-4 w-4" /> Attach Spec or Kernel
        </Button>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Badge tone="rust">{data.detected_kind ?? "hardware"}</Badge>
          <span className="text-sm font-semibold text-ink">{data.suggested_name}</span>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" variant="primary" onClick={() => onTryHardware(data.config_yaml ?? "", data.suggested_name ?? "custom_chip")}>
            Evaluate now
          </Button>
          {!hosted && (
            <>
              <Input className="h-8 w-36 font-mono text-xs" value={name} onChange={(e) => setName(e.target.value)} />
              <Button size="sm" onClick={() => void onSavePreset(name, data.detected_kind ?? "hardware", data.config_yaml ?? "")}>
                Save preset
              </Button>
            </>
          )}
        </div>
      </div>

      {(data.extractions?.length ?? 0) > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-sm">
            <thead>
              <tr className="border-b border-border text-left text-[11px] font-semibold tracking-wider text-ink-subtle uppercase">
                <th className="px-3 py-2">Field</th>
                <th className="px-3 py-2">Value</th>
                <th className="px-3 py-2">Status</th>
                <th className="px-3 py-2">Citation</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-canvas-subtle">
              {data.extractions!.map((e, i) => (
                <tr key={i}>
                  <td className="px-3 py-2">
                    <div className="text-xs font-medium">{e.label}</div>
                    <div className="font-mono text-[10.5px] text-ink-subtle">{e.field}</div>
                  </td>
                  <td className="px-3 py-2 font-mono text-xs">{String(e.value)}</td>
                  <td className="px-3 py-2"><Badge tone="rust">{e.status ?? "extracted"}</Badge></td>
                  <td className="px-3 py-2 text-xs text-ink-muted">{e.citation || e.formula || "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {(data.gaps?.length ?? 0) > 0 && (
        <div className="flex flex-col gap-2 rounded-xl border border-warn/25 bg-warn-soft p-3.5 text-xs text-warn">
          <div className="font-semibold">Not in your document (impact-ranked defaults)</div>
          {data.gaps!.map((g, i) => (
            <div key={i} className="flex flex-wrap items-center justify-between gap-2">
              <span><strong>{g.label}</strong> ({g.field} = {String(g.default_value)}) — {g.reason}</span>
              {g.impact_label && <Badge tone="rust" className="font-mono">{g.impact_label}</Badge>}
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
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <SegmentedControl
          value={mode}
          onChange={setMode}
          options={[{ id: "edit", label: "Editable YAML" }, { id: "resolved", label: "Resolved YAML" }]}
        />
        <div className="flex gap-2">
          <Button size="sm" onClick={() => void copyText(mode === "edit" ? draft : resolvedYaml).then(() => toast("YAML copied"))}>
            <Copy className="h-3.5 w-3.5" /> Copy
          </Button>
          {mode === "edit" && <Button size="sm" variant="primary" onClick={() => onApplyYaml(draft)}>Apply YAML</Button>}
        </div>
      </div>

      {diffLines.length > 0 && (
        <div className="rounded-xl border border-rust-border bg-surface-tint px-3 py-2 font-mono text-xs text-ink-muted">
          {diffLines.join("   ")}
        </div>
      )}

      {mode === "edit" ? (
        <textarea
          rows={12}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          spellCheck={false}
          className="w-full rounded-xl border border-border bg-surface-soft p-3.5 font-mono text-xs leading-relaxed text-ink outline-none focus:border-rust focus:ring-2 focus:ring-rust/20"
        />
      ) : (
        <pre className="max-h-[340px] overflow-auto rounded-xl border border-border bg-surface-soft p-3.5 font-mono text-xs leading-relaxed text-ink">
          {resolvedYaml || effectiveYaml}
        </pre>
      )}
    </div>
  );
}
