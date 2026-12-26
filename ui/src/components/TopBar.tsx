import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Activity, Moon, Paperclip, Settings as SettingsIcon, Sun, X } from "lucide-react";
import type { Health, ModelEntry, Settings } from "../types";
import { fmtContext, withCurrent } from "../config";
import { FRONTIER_BATCHES } from "../frontierState";
import { hubLookup, shortHubId } from "../hub";
import type { Swept } from "../parameters";
import { modelFacts, modelGroups } from "../presetGroups";
import { Button, Input, MenuSelect, Segmented, UiDialog, cn } from "./ui/primitives";

/* ======================================================================== */
/* 40px top bar                                                              */
/* ======================================================================== */

interface TopBarProps {
  health: Health | null;
  onBrand: () => void;
  ask: ReactNode;
  onAttach: () => void;
  settings: Settings;
  setSettings: (s: Settings) => void;
}

export function TopBar(p: TopBarProps) {
  const [settingsOpen, setSettingsOpen] = useState(false);
  const dark = p.settings.theme === "dark";

  return (
    <header className="flex h-10 w-full shrink-0 items-center gap-3 border-b border-rule bg-shell px-3 max-sm:gap-1.5 max-sm:px-2">
      <button
        type="button"
        onClick={p.onBrand}
        className="hit shrink-0 rounded px-1 text-[13px] font-bold tracking-tight text-ink hover:text-accent"
        title={p.health?.version ? `VLSR ${p.health.version}` : "VLSR"}
      >
        VLSR
      </button>

      {p.ask}

      <div className="flex shrink-0 items-center gap-1.5 max-sm:gap-0">
        <Button variant="ghost" size="sm" onClick={p.onAttach} className="h-7" title="Attach a source" aria-label="Attach">
          <Paperclip className="h-3.5 w-3.5" /> <span className="max-sm:hidden">Attach</span>
        </Button>
        <Button
          variant="ghost"
          size="sm"
          className="h-7"
          onClick={() => p.setSettings({ ...p.settings, theme: dark ? "light" : "dark" })}
          title={dark ? "Switch to light theme" : "Switch to dark theme"}
          aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
        >
          {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
          <span className="max-sm:hidden">{dark ? "Light" : "Dark"}</span>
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
      description="Bring your own key and a language model reads what you type in the bar at the top. Keys are stored only in this browser."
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
/* The strip: which workload every number on screen is for                   */
/* ======================================================================== */

const CONTEXTS = [2048, 4096, 16384, 32768];
/** Stands for "no fixed batch" among the batch numbers. */
const PEAK = 0;

/**
 * One setting of the strip. While the chart below sweeps it, no single value describes what is on screen, so what is
 * swept takes the control's place. It fills exactly the room the control had, so nothing beside it moves.
 */
function Setting({ path, label, swept, onStop, children }: { path: string; label?: string; swept?: Swept | null; onStop?: () => void; children: ReactNode }) {
  const on = swept?.param === path;
  const controlRef = useRef<HTMLDivElement>(null);
  const stopped = useRef(false);
  // The button that stops the sweep goes away with it. Focus moves to the control that comes back.
  useEffect(() => {
    if (on || !stopped.current) return;
    stopped.current = false;
    controlRef.current?.querySelector<HTMLElement>("button:not([tabindex='-1'])")?.focus({ preventScroll: true });
  }, [on]);
  return (
    <div className="flex shrink-0 items-center gap-1.5">
      {label && <span className={on ? "text-accent" : "text-ink-3"}>{label}</span>}
      <div className="relative flex">
        <div ref={controlRef} className={cn("flex", on && "invisible")}>{children}</div>
        {on && (
          <div className="@container absolute inset-0">
            <Button variant="active" size="sm" className="h-full w-full gap-1 px-1.5" onClick={() => { stopped.current = true; onStop?.(); }} title={`${swept.title} Click to stop sweeping it.`}>
              <Activity className="h-3 w-3 shrink-0" aria-hidden />
              <span className={cn("truncate", swept.short && "@max-[128px]:hidden")}>{swept.text}</span>
              {swept.short && <span className="truncate @[128px]:hidden">{swept.short}</span>}
              <X className="ml-auto h-3 w-3 shrink-0" aria-hidden />
            </Button>
          </div>
        )}
      </div>
    </div>
  );
}

interface WorkloadStripProps {
  models: ModelEntry[];
  model: string;
  onChangeModel: (m: string) => void;
  /** Bring a model in from Hugging Face; resolves to its id. */
  onImportModel: (source: string) => Promise<string>;
  phase: string;
  onChangePhase: (p: string) => void;
  context: number;
  onChangeContext: (c: number) => void;
  /** Null lists each design of a comparison at the batch where its throughput peaks. */
  batch: number | null;
  /** Only a comparison has a peak to choose. */
  peak: boolean;
  onChangeBatch: (b: number | null) => void;
  /** The setting the chart below is sweeping, where that is one of these. */
  swept?: Swept | null;
  onStopSweep?: () => void;
  loading: boolean;
  /** What else can be done with the view below. */
  children?: ReactNode;
}

/** Model, phase, context and batch, in the same place for a comparison and for one design. */
export function WorkloadStrip(p: WorkloadStripProps) {
  const models = useMemo(() => modelGroups(p.models), [p.models]);
  const matchedModel = p.models.find((m) => m.id === p.model || m.path === p.model);
  const sweep = { swept: p.swept, onStop: p.onStopSweep };
  const batches = withCurrent(FRONTIER_BATCHES, p.batch ?? undefined).map((b) => ({ value: b, label: String(b) as ReactNode, title: undefined as string | undefined }));
  return (
    <div className="flex min-h-[37px] shrink-0 flex-wrap items-center gap-x-3 gap-y-1 border-b border-rule bg-bg px-3 py-1 text-[11.5px]">
      <Setting path="workload.model" label="Model" {...sweep}>
        <MenuSelect
          ariaLabel="Model"
          className="h-7 min-w-[98px] max-w-[212px]"
          value={matchedModel?.id ?? p.model}
          onChange={p.onChangeModel}
          groups={models}
          searchable
          title={matchedModel && modelFacts(matchedModel)}
          triggerLabel={matchedModel ? undefined : shortHubId(p.model)}
          lookup={hubLookup(p.onImportModel)}
          loading={p.models.length === 0}
          loadingText={p.model}
        />
      </Setting>
      <Setting path="workload.phase" {...sweep}>
        <Segmented
          ariaLabel="Phase"
          value={p.phase === "prefill" ? "prefill" : "decode"}
          onChange={p.onChangePhase}
          options={[{ value: "decode", label: "Decode" }, { value: "prefill", label: "Prefill" }]}
        />
      </Setting>
      <Setting path="workload.context" label="Context" {...sweep}>
        <Segmented<number>
          ariaLabel="Context length"
          mono
          value={p.context}
          onChange={p.onChangeContext}
          options={withCurrent(CONTEXTS, p.context).map((c) => ({ value: c, label: fmtContext(c) }))}
        />
      </Setting>
      <Setting path="workload.batch" label="Batch" {...sweep}>
        <Segmented<number>
          ariaLabel="Batch size"
          mono
          value={p.batch ?? PEAK}
          onChange={(b) => p.onChangeBatch(b === PEAK ? null : b)}
          options={p.peak
            ? [{ value: PEAK, label: <span className="font-sans text-[11.5px]">Peak</span>, title: "Each design at the batch where its throughput is highest" }, ...batches]
            : batches}
        />
      </Setting>
      {p.children && <div className="flex flex-wrap items-center gap-1 border-l border-rule pl-2 narrow:-ml-2 narrow:border-l-0 narrow:pl-0">{p.children}</div>}
      <span role="status" className="sr-only">{p.loading ? "Evaluating" : ""}</span>
    </div>
  );
}
