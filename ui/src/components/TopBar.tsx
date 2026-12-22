import { useEffect, useMemo, useState, type FormEvent, type ReactNode, type RefObject } from "react";
import {
  Calculator, Code2, Link2, Moon, Paperclip, Pin, Plus, RotateCcw, Settings as SettingsIcon, Sun, Terminal, Undo2, X,
} from "lucide-react";
import type { Health, HardwarePreset, ModelEntry, PresetsResponse, Settings } from "../types";
import { METRIC_CATALOG, makeFormulaMetric, metricById, type MetricDef, type MetricId } from "../canvasPrompt";
import { Button, Input, MenuSelect, Segmented, UiDialog, UiPopover, cn, type MenuGroup } from "./ui/primitives";

export type View = "compare" | "single";

/* ======================================================================== */
/* 40px top bar                                                              */
/* ======================================================================== */

interface TopBarProps {
  health: Health | null;
  onBrand: () => void;
  prompt: string;
  setPrompt: (s: string) => void;
  onRunPrompt: () => void;
  compiling: boolean;
  promptRef: RefObject<HTMLInputElement>;
  onAttach: () => void;
  settings: Settings;
  setSettings: (s: Settings) => void;
}

export function TopBar(p: TopBarProps) {
  const [settingsOpen, setSettingsOpen] = useState(false);
  const dark = p.settings.theme === "dark";
  const submit = (e: FormEvent) => { e.preventDefault(); p.onRunPrompt(); };

  return (
    <header className="flex h-10 w-full shrink-0 items-center gap-3 border-b border-rule bg-shell px-3">
      <button
        type="button"
        onClick={p.onBrand}
        className="shrink-0 rounded px-1 text-[13px] font-bold tracking-tight text-ink hover:text-accent"
        title={p.health?.version ? `VLSR ${p.health.version}` : "VLSR"}
      >
        VLSR
      </button>

      <form onSubmit={submit} className="flex min-w-0 flex-1 items-center gap-1.5">
        <div className="relative flex h-7 min-w-0 flex-1 items-center rounded-[5px] border border-rule bg-bg focus-within:border-accent focus-within:ring-2 focus-within:ring-accent/20">
          <input
            ref={p.promptRef}
            aria-label="Ask VLSR"
            value={p.prompt}
            onChange={(e) => p.setPrompt(e.target.value)}
            placeholder="Ask VLSR — compare chips, sweep batch, plot metrics…"
            className="h-full min-w-0 flex-1 bg-transparent px-2.5 text-[12px] text-ink placeholder:text-ink-3 outline-none"
          />
          <kbd className="num mr-2 hidden rounded border border-rule px-1 text-[10px] text-ink-3 sm:inline">/</kbd>
        </div>
        <Button type="submit" variant="primary" disabled={p.compiling || !p.prompt.trim()} className="h-7 px-3">
          {p.compiling ? "Running…" : "Run"}
        </Button>
      </form>

      <div className="flex shrink-0 items-center gap-1.5">
        <Button variant="ghost" size="sm" onClick={p.onAttach} className="h-7">
          <Paperclip className="h-3.5 w-3.5" /> Attach
        </Button>
        <Button
          variant="ghost"
          size="sm"
          className="h-7"
          onClick={() => p.setSettings({ ...p.settings, theme: dark ? "light" : "dark" })}
          title={dark ? "Switch to light theme" : "Switch to dark theme"}
        >
          {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
          {dark ? "Light" : "Dark"}
        </Button>
        <Button
          variant="ghost"
          size="icon"
          onClick={() => setSettingsOpen(true)}
          title="Settings — model provider & API key"
          aria-label="Settings"
          className="relative"
        >
          <SettingsIcon className="h-3.5 w-3.5" />
          {p.settings.apiKey && <span className="absolute top-1.5 right-1.5 h-1.5 w-1.5 rounded-full bg-accent" />}
        </Button>
      </div>

      {settingsOpen && <SettingsDialog settings={p.settings} setSettings={p.setSettings} health={p.health} onClose={() => setSettingsOpen(false)} />}
    </header>
  );
}

function SettingsDialog({
  settings, setSettings, health, onClose,
}: { settings: Settings; setSettings: (s: Settings) => void; health: Health | null; onClose: () => void }) {
  return (
    <UiDialog
      open
      onOpenChange={(o) => !o && onClose()}
      title="Settings"
      description="Bring your own key for Ask VLSR. Keys are stored only in this browser."
      width="w-[min(92vw,440px)]"
    >
      <div className="flex flex-col gap-3 text-[12px]">
        <Row label="Provider">
          <MenuSelect
            ariaLabel="Provider"
            className="h-7 w-full"
            value={settings.provider}
            onChange={(v) => setSettings({ ...settings, provider: v })}
            options={[
              { value: "auto", label: "Auto" },
              { value: "anthropic", label: "Anthropic" },
              { value: "openai", label: "OpenAI" },
              { value: "google", label: "Google Gemini" },
            ]}
          />
        </Row>
        <Row label="API key">
          <Input
            type="password"
            className="num text-[11.5px]"
            placeholder="Optional"
            value={settings.apiKey}
            onChange={(e) => setSettings({ ...settings, apiKey: e.target.value })}
          />
        </Row>
        <Row label="Model">
          <Input
            className="num text-[11.5px]"
            placeholder="Provider default"
            value={settings.model}
            onChange={(e) => setSettings({ ...settings, model: e.target.value })}
          />
        </Row>
        <div className="flex items-center justify-between border-t border-rule pt-3 text-[11.5px] text-ink-3">
          <span>
            Server {health?.version ? <span className="num">v{health.version}</span> : "—"}
            {health?.llm_configured ? " · server LLM configured" : ""}
          </span>
          <Button variant="primary" size="sm" onClick={onClose}>Done</Button>
        </div>
      </div>
    </UiDialog>
  );
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="grid grid-cols-[88px_1fr] items-center gap-3">
      <span className="text-ink-2">{label}</span>
      {children}
    </label>
  );
}

/* ======================================================================== */
/* 34px context strip — Compare                                              */
/* ======================================================================== */

const CONTEXTS = [2048, 4096, 16384, 32768];
const FORMULA_HINTS = ["throughput", "interactivity", "power", "area", "energy", "step_ms", "mem_bw", "mem_cap"];

function Strip({ children }: { children: ReactNode }) {
  return (
    <div className="flex min-h-[34px] shrink-0 flex-wrap items-center gap-x-2.5 gap-y-1 border-b border-rule bg-bg px-3 py-1 text-[11.5px]">
      {children}
    </div>
  );
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex shrink-0 items-center gap-1.5">
      <span className="text-ink-3">{label}</span>
      {children}
    </div>
  );
}

const Divider = () => <span className="h-4 w-px shrink-0 bg-rule" aria-hidden />;

interface CompareStripProps {
  mode?: "overview" | "design";
  models: ModelEntry[];
  model: string;
  onChangeModel: (m: string) => void;
  phase: string;
  onChangePhase: (p: string) => void;
  context: number;
  onChangeContext: (c: number) => void;
  presets: HardwarePreset[];
  activeChips: string[];
  onAddChip: (id: string) => void;
  yMetric: MetricId;
  onChangeYMetric: (id: MetricId) => void;
  pinnedMetrics: MetricId[];
  customMetrics: MetricDef[];
  onPinMetric: (id: MetricId) => void;
  onUnpinMetric: (id: MetricId) => void;
  onAddFormula: (m: MetricDef) => void;
  canUndo: boolean;
  onUndo: () => void;
  canReset: boolean;
  onReset: () => void;
  loading: boolean;
  /** Design-tab actions (shown on the right when a design tab is focused). */
  pinned?: boolean;
  canPin?: boolean;
  onPin?: () => void;
  onShare?: () => void;
  onCopyCli?: () => void;
}

export function CompareStrip(p: CompareStripProps) {
  const isDesign = p.mode === "design";
  const addable = useMemo(
    () => p.presets.filter((h) => h.llm_ready !== false && !p.activeChips.includes(h.id)).map((h) => ({ value: h.id, label: h.name, sub: h.category })),
    [p.presets, p.activeChips],
  );
  const matchedModel = p.models.find((m) => m.id === p.model || m.path === p.model);
  return (
    <Strip>
      <Field label="Model">
        <MenuSelect
          ariaLabel="Model"
          className="max-w-[200px]"
          value={matchedModel?.id ?? p.model}
          onChange={p.onChangeModel}
          options={p.models.map((m) => ({ value: m.id, label: m.name }))}
          loading={p.models.length === 0}
          loadingText={p.model}
        />
      </Field>
      <Segmented
        ariaLabel="Phase"
        value={p.phase === "prefill" ? "prefill" : "decode"}
        onChange={p.onChangePhase}
        options={[{ value: "decode", label: "Decode" }, { value: "prefill", label: "Prefill" }]}
      />
      <Field label="Context">
        <Segmented<number>
          ariaLabel="Context length"
          mono
          value={CONTEXTS.includes(p.context) ? p.context : 4096}
          onChange={p.onChangeContext}
          options={CONTEXTS.map((c) => ({ value: c, label: `${c / 1024}K` }))}
        />
      </Field>
      <Divider />
      {isDesign ? (
        <>
          {p.onPin && (
            <Button
              variant={p.pinned ? "active" : "ghost"}
              size="sm"
              onClick={p.onPin}
              disabled={!p.pinned && !p.canPin}
              title={p.pinned ? "Unpin baseline A" : "Pin the focused design as baseline A — KPIs then show deltas"}
            >
              <Pin className="h-3 w-3" /> {p.pinned ? "Pinned A" : "Pin A/B"}
            </Button>
          )}
          {p.onShare && <Button variant="ghost" size="sm" onClick={p.onShare}><Link2 className="h-3 w-3" /> Share</Button>}
          {p.onCopyCli && <Button variant="ghost" size="sm" onClick={p.onCopyCli}><Terminal className="h-3 w-3" /> Copy CLI</Button>}
        </>
      ) : (
        <>
          {addable.length > 0 && (
            <MenuSelect
              ariaLabel="Add chip"
              value=""
              onChange={(id) => { if (id) p.onAddChip(id); }}
              options={addable}
              searchable
              triggerLabel={<span className="inline-flex items-center gap-1"><Plus className="h-3 w-3" /> Add chip</span>}
            />
          )}
          <MetricMenu {...p} />
          {(p.canUndo || p.canReset) && <Divider />}
          {p.canUndo && (
            <Button variant="ghost" size="sm" onClick={p.onUndo}><Undo2 className="h-3 w-3" /> Undo</Button>
          )}
          {p.canReset && (
            <Button variant="ghost" size="sm" onClick={p.onReset}><RotateCcw className="h-3 w-3" /> Reset</Button>
          )}
        </>
      )}
      <span className="ml-auto shrink-0 text-ink-3">{p.loading ? "Evaluating…" : ""}</span>
    </Strip>
  );
}

function MetricMenu(p: CompareStripProps) {
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const all = useMemo(() => [...METRIC_CATALOG, ...p.customMetrics], [p.customMetrics]);
  const yMeta = metricById(p.yMetric, p.customMetrics);

  const submit = () => {
    const built = makeFormulaMetric(draft);
    if (!built) { setErr("Invalid expression — use + − * / ^ ( ) with the names below."); return; }
    setErr(null);
    p.onAddFormula(built);
    setDraft("");
    setOpen(false);
  };

  return (
    <UiPopover
      open={open}
      onOpenChange={(v) => { setOpen(v); if (!v) setErr(null); }}
      title="Metrics"
      width="w-[320px]"
      trigger={
        <button
          type="button"
          className="inline-flex h-6 shrink-0 items-center gap-1 rounded-[5px] border border-rule bg-raised px-2 text-[11.5px] text-ink hover:border-rule-strong"
        >
          <Plus className="h-3 w-3" /> Metric
          <span className="ml-1 max-w-[130px] truncate text-ink-3">{yMeta.shortLabel}</span>
        </button>
      }
    >
      <label className="flex flex-col gap-1">
        <span className="text-[11px] text-ink-3">Plot Y-axis</span>
        <MenuSelect
          ariaLabel="Plot Y-axis metric"
          className="h-7 w-full"
          value={p.yMetric}
          onChange={p.onChangeYMetric}
          options={all.map((m) => ({ value: m.id, label: m.label }))}
          searchable
        />
      </label>
      <label className="flex flex-col gap-1">
        <span className="text-[11px] text-ink-3">Add table column</span>
        <MenuSelect
          ariaLabel="Add table column"
          className="h-7 w-full"
          value=""
          placeholder="Choose metric…"
          onChange={(id) => { if (id) p.onPinMetric(id); }}
          options={all.filter((m) => !p.pinnedMetrics.includes(m.id)).map((m) => ({ value: m.id, label: m.label }))}
          searchable
        />
      </label>
      {p.pinnedMetrics.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {p.pinnedMetrics.map((mid) => (
            <span key={mid} className="inline-flex items-center gap-1 rounded-full border border-rule px-2 py-0.5 text-[11px] text-ink">
              {metricById(mid, p.customMetrics).shortLabel}
              <button type="button" onClick={() => p.onUnpinMetric(mid)} className="text-ink-3 hover:text-danger" aria-label="Unpin">
                <X className="h-2.5 w-2.5" />
              </button>
            </span>
          ))}
        </div>
      )}
      <div className="flex flex-col gap-1.5 border-t border-rule pt-2.5">
        <span className="inline-flex items-center gap-1 text-[11px] text-ink-3"><Calculator className="h-3 w-3" /> Formula</span>
        <div className="flex gap-1.5">
          <Input
            value={draft}
            onChange={(e) => { setDraft(e.target.value); setErr(null); }}
            onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); submit(); } }}
            placeholder="throughput / (power * area)"
            className="num text-[11.5px]"
          />
          <Button variant="primary" size="sm" className="h-7" onClick={submit} disabled={!draft.trim()}>Add</Button>
        </div>
        <div className="flex flex-wrap gap-1">
          {FORMULA_HINTS.map((h) => (
            <button
              key={h}
              type="button"
              onClick={() => setDraft((d) => (d ? `${d} ${h}` : h))}
              className="num rounded border border-rule px-1.5 py-px text-[10.5px] text-ink-2 hover:border-rule-strong hover:text-ink"
            >
              {h}
            </button>
          ))}
        </div>
        {err && <div className="text-[11px] text-danger">{err}</div>}
      </div>
    </UiPopover>
  );
}

/* ======================================================================== */
/* 34px context strip — Inspect                                              */
/* ======================================================================== */

interface InspectStripProps {
  presets: PresetsResponse | null;
  baseHardware: string;
  baseModel: string;
  onBaseHardware: (id: string) => void;
  onBaseModel: (id: string) => void;
  phase: string;
  batch: number | null;
  context: number | null;
  tp: number | null;
  pp: number | null;
  onEdit: (path: string, value: unknown) => void;
  pinned: boolean;
  onPin: () => void;
  canPin: boolean;
  onShare: () => void;
  onCopyCli: () => void;
  onOpenConfig: () => void;
}

export function InspectStrip(p: InspectStripProps) {
  const hwList = p.presets?.hardware_presets ?? [];
  const localHw = (p.presets?.local_presets ?? []).filter((x) => x.kind === "hardware");
  const knownHw = hwList.some((x) => x.id === p.baseHardware) || localHw.some((x) => x.id === p.baseHardware || `local:${x.id}` === p.baseHardware);
  const models = p.presets?.models ?? [];
  const matchedModel = models.find((m) => m.id === p.baseModel || m.path === p.baseModel);

  const hwGroups = useMemo<MenuGroup[]>(() => {
    const chips = hwList.filter((h) => h.kind === "chip" && h.llm_ready !== false);
    const fabrics = hwList.filter((h) => h.id.startsWith("fabric_"));
    const commercialReady = hwList.filter((h) => h.kind !== "chip" && !h.id.startsWith("fabric_") && h.llm_ready !== false);
    const commercialRef = hwList.filter((h) => !h.id.startsWith("fabric_") && h.llm_ready === false);
    const g: MenuGroup[] = [];
    if (!knownHw && p.presets) g.push({ label: "Active", options: [{ value: "__custom", label: `Custom (${p.baseHardware || "inline"})` }] });
    if (chips.length) g.push({ label: "Reference chips", options: chips.map((h) => ({ value: h.id, label: h.name })) });
    if (fabrics.length) g.push({ label: "Exploratory fabrics (45 nm)", options: fabrics.map((h) => ({ value: h.id, label: h.name })) });
    if (commercialReady.length) g.push({ label: "Commercial accelerators", options: commercialReady.map((h) => ({ value: h.id, label: h.name })) });
    if (localHw.length) g.push({ label: "Saved local presets", options: localHw.map((h) => ({ value: `local:${h.id}`, label: h.name })) });
    if (commercialRef.length) {
      g.push({
        label: "Reference datasheets",
        options: commercialRef.map((h) => ({ value: h.id, label: h.name, sub: h.compatibility_note ?? "Reference only", disabled: true })),
      });
    }
    return g;
  }, [hwList, localHw, knownHw, p.presets, p.baseHardware]);

  return (
    <Strip>
      <Field label="Hardware">
        <MenuSelect
          ariaLabel="Hardware preset"
          className="max-w-[220px]"
          value={knownHw ? p.baseHardware : "__custom"}
          onChange={p.onBaseHardware}
          groups={hwGroups}
          loading={!p.presets}
          searchable
        />
      </Field>
      <Field label="Model">
        <MenuSelect
          ariaLabel="Model"
          className="max-w-[180px]"
          value={matchedModel?.id ?? "__custom"}
          onChange={p.onBaseModel}
          options={[
            ...(!matchedModel && p.presets ? [{ value: "__custom", label: `Custom (${p.baseModel || "inline"})` }] : []),
            ...models.map((m) => ({ value: m.id, label: m.name })),
          ]}
          loading={!p.presets}
        />
      </Field>
      <Segmented
        ariaLabel="Phase"
        value={p.phase === "prefill" ? "prefill" : "decode"}
        onChange={(v) => p.onEdit("workload.phase", v)}
        options={[{ value: "decode", label: "Decode" }, { value: "prefill", label: "Prefill" }]}
      />
      <Field label="Batch"><NumField value={p.batch} onCommit={(v) => p.onEdit("workload.batch", v)} ariaLabel="Batch" /></Field>
      <Field label="Context"><NumField value={p.context} onCommit={(v) => p.onEdit("workload.context", v)} ariaLabel="Context" width="w-16" /></Field>
      <Field label="TP"><NumField value={p.tp} onCommit={(v) => p.onEdit("workload.parallelism.tp", v)} ariaLabel="Tensor parallel" width="w-10" /></Field>
      <Field label="PP"><NumField value={p.pp ?? 1} onCommit={(v) => p.onEdit("workload.parallelism.pp", v)} ariaLabel="Pipeline parallel" width="w-10" /></Field>
      <Divider />
      <Button
        variant={p.pinned ? "active" : "ghost"}
        size="sm"
        onClick={p.onPin}
        disabled={!p.pinned && !p.canPin}
        title={p.pinned ? "Unpin baseline A" : "Pin the current result as baseline A — KPIs then show deltas"}
      >
        <Pin className="h-3 w-3" /> {p.pinned ? "Pinned A" : "Pin A/B"}
      </Button>
      <Button variant="ghost" size="sm" onClick={p.onShare}><Link2 className="h-3 w-3" /> Share</Button>
      <Button variant="ghost" size="sm" onClick={p.onCopyCli}><Terminal className="h-3 w-3" /> Copy CLI</Button>
      <Button variant="ghost" size="sm" onClick={p.onOpenConfig}><Code2 className="h-3 w-3" /> YAML</Button>
    </Strip>
  );
}

/** Integer field that commits on blur / Enter and resyncs when the upstream value changes. */
function NumField({
  value, onCommit, ariaLabel, width = "w-12",
}: { value: number | null; onCommit: (v: number) => void; ariaLabel: string; width?: string }) {
  const [draft, setDraft] = useState(value != null ? String(value) : "");
  useEffect(() => { setDraft(value != null ? String(value) : ""); }, [value]);
  const commit = () => {
    const n = Number(draft);
    if (Number.isFinite(n) && n >= 1 && Math.round(n) !== value) onCommit(Math.round(n));
    else setDraft(value != null ? String(value) : "");
  };
  return (
    <input
      aria-label={ariaLabel}
      inputMode="numeric"
      value={draft}
      onChange={(e) => setDraft(e.target.value.replace(/[^0-9]/g, ""))}
      onBlur={commit}
      onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); if (e.key === "Escape") { setDraft(value != null ? String(value) : ""); (e.target as HTMLInputElement).blur(); } }}
      className={cn("num h-6 rounded-[5px] border border-rule bg-raised px-1.5 text-right text-[11.5px] text-ink outline-none hover:border-rule-strong focus:border-accent", width)}
    />
  );
}
