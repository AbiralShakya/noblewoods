import type { RefObject } from "react";
import { ArrowRight, ChevronLeft, Code2, Download, KeyRound, Paperclip, Pin, Search, Share2, Terminal } from "lucide-react";
import type { Health, PresetsResponse, Settings } from "../types";
import { Input, MenuSelect, UiPopover, type MenuGroup } from "./ui/primitives";

interface TopBarProps {
  health: Health | null;
  onAttach: () => void;
  showPin?: boolean;
  pinned: boolean;
  onPin: () => void;
  onShare: () => void;
  onCopyCli: () => void;
  onOpenConfig: () => void;
  settings: Settings;
  setSettings: (s: Settings) => void;
  /* Embedded Perfetto-style command omnibox inside top dark steel bar */
  prompt: string;
  setPrompt: (v: string) => void;
  onSubmitPrompt: () => void;
  compiling: boolean;
  promptRef: RefObject<HTMLInputElement>;
  view: "compare" | "single";
  onChangeView: (v: "compare" | "single") => void;
}

export function TopBar(p: TopBarProps) {
  return (
    <header className="flex h-10 w-full shrink-0 items-center justify-between gap-3 border-b border-[#0F172A] bg-[#1B212A] px-3 text-slate-100">
      {/* Left: App Identity + Mode Switch */}
      <div className="flex shrink-0 items-center gap-3">
        <button
          type="button"
          onClick={() => p.onChangeView("compare")}
          className="flex items-center gap-2 text-left hover:opacity-90"
        >
          <div className="grid h-6 w-6 place-items-center rounded-[2px] bg-[#2563EB] text-white" aria-label="VLSR logo">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <polyline points="3.5,10.5 12,4 20.5,10.5" />
              <line x1="12" y1="6.5" x2="12" y2="17.5" />
              <circle cx="12" cy="19" r="1.5" fill="currentColor" />
            </svg>
          </div>
          <span className="font-sans text-[13px] font-semibold tracking-tight text-white">VLSR</span>
        </button>

        <div className="hidden h-4 w-px bg-slate-700 sm:block" />
        <div className="hidden items-center gap-1 text-[11.5px] sm:flex">
          <button
            type="button"
            onClick={() => p.onChangeView("compare")}
            className={`rounded-[2px] px-2 py-0.5 font-medium transition-colors ${p.view === "compare" ? "bg-slate-700 text-white" : "text-slate-400 hover:text-slate-200"}`}
          >
            Suite
          </button>
          <button
            type="button"
            onClick={() => p.onChangeView("single")}
            className={`rounded-[2px] px-2 py-0.5 font-medium transition-colors ${p.view === "single" ? "bg-slate-700 text-white" : "text-slate-400 hover:text-slate-200"}`}
          >
            Inspector
          </button>
        </div>
      </div>

      {/* Center: Perfetto-style integrated command omnibox */}
      <form
        onSubmit={(e) => { e.preventDefault(); p.onSubmitPrompt(); }}
        className="flex h-7 max-w-[560px] min-w-0 flex-1 items-center gap-1.5 rounded-[2px] border border-slate-600/80 bg-[#252D3A] px-2 focus-within:border-[#3B82F6]"
      >
        <Search className="h-3.5 w-3.5 shrink-0 text-slate-400" />
        <input
          ref={p.promptRef}
          aria-label="Design prompt"
          className="h-full min-w-0 flex-1 bg-transparent font-mono text-[11.5px] text-slate-100 placeholder:text-slate-400 outline-none"
          placeholder="Command or query (e.g. add MI300X, prefill 16k, plot tok/s/W)  [/]"
          value={p.prompt}
          onChange={(e) => p.setPrompt(e.target.value)}
        />
        <button
          type="submit"
          disabled={p.compiling}
          aria-label="Run prompt"
          className="inline-flex h-5 shrink-0 items-center gap-1 rounded-[2px] bg-[#2563EB] px-2 text-[10.5px] font-medium text-white hover:bg-[#1D4ED8] disabled:opacity-50"
        >
          <span>Run</span>
          <ArrowRight className="h-2.5 w-2.5" />
        </button>
      </form>

      {/* Right: Compact Tool Actions */}
      <div className="flex shrink-0 items-center gap-1">
        <button
          type="button"
          onClick={p.onAttach}
          className="inline-flex h-7 items-center gap-1 rounded-[2px] px-2 text-[11.5px] font-medium text-slate-300 hover:bg-slate-700/70 hover:text-white"
        >
          <Paperclip className="h-3.5 w-3.5" /> <span className="hidden md:inline">Import</span>
        </button>
        {p.showPin && (
          <button
            type="button"
            onClick={p.onPin}
            title={p.pinned ? "Clear pinned reference baseline" : "Freeze current metrics as baseline A"}
            className={`inline-flex h-7 items-center gap-1 rounded-[2px] px-2 text-[11.5px] font-medium ${p.pinned ? "bg-[#2563EB] text-white" : "text-slate-300 hover:bg-slate-700/70 hover:text-white"}`}
          >
            <Pin className="h-3.5 w-3.5" /> <span className="hidden md:inline">{p.pinned ? "Baseline A" : "Pin"}</span>
          </button>
        )}
        <UiPopover
          trigger={
            <button type="button" className="inline-flex h-7 items-center gap-1 rounded-[2px] px-2 text-[11.5px] font-medium text-slate-300 hover:bg-slate-700/70 hover:text-white">
              <Download className="h-3.5 w-3.5" /> <span className="hidden md:inline">Export</span>
            </button>
          }
        >
          <button type="button" onClick={p.onShare} className="flex h-7 items-center gap-2 rounded-[2px] px-2 text-left text-[11.5px] text-ink hover:bg-canvas-subtle hover:text-rust">
            <Share2 className="h-3.5 w-3.5 text-ink-subtle" /> Copy share link
          </button>
          <button type="button" onClick={p.onCopyCli} className="flex h-7 items-center gap-2 rounded-[2px] px-2 text-left text-[11.5px] text-ink hover:bg-canvas-subtle hover:text-rust">
            <Terminal className="h-3.5 w-3.5 text-ink-subtle" /> Copy CLI command
          </button>
          <button type="button" onClick={p.onOpenConfig} className="flex h-7 items-center gap-2 rounded-[2px] px-2 text-left text-[11.5px] text-ink hover:bg-canvas-subtle hover:text-rust">
            <Code2 className="h-3.5 w-3.5 text-ink-subtle" /> Edit YAML configuration
          </button>
        </UiPopover>
        <UiPopover
          title="Model Provider Settings"
          trigger={
            <button
              type="button"
              title="Provider & API Key Settings"
              className={`grid h-7 w-7 place-items-center rounded-[2px] ${p.settings.apiKey ? "bg-[#2563EB] text-white" : "text-slate-300 hover:bg-slate-700/70 hover:text-white"}`}
            >
              <KeyRound className="h-3.5 w-3.5" />
            </button>
          }
        >
          <label className="flex flex-col gap-1">
            <span className="text-[11px] font-medium text-ink-muted">Provider</span>
            <MenuSelect
              ariaLabel="Provider"
              className="w-full"
              value={p.settings.provider}
              onChange={(v) => p.setSettings({ ...p.settings, provider: v })}
              options={[
                { value: "auto", label: "Auto" },
                { value: "anthropic", label: "Anthropic" },
                { value: "openai", label: "OpenAI" },
                { value: "google", label: "Google Gemini" },
              ]}
            />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-[11px] font-medium text-ink-muted">API Key</span>
            <Input
              type="password"
              className="font-mono text-xs"
              placeholder="Optional (stored locally)"
              value={p.settings.apiKey}
              onChange={(e) => p.setSettings({ ...p.settings, apiKey: e.target.value })}
            />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-[11px] font-medium text-ink-muted">Model</span>
            <Input
              className="font-mono text-xs"
              placeholder="Default"
              value={p.settings.model}
              onChange={(e) => p.setSettings({ ...p.settings, model: e.target.value })}
            />
          </label>
        </UiPopover>
      </div>
    </header>
  );
}

interface InspectorBarProps {
  presets: PresetsResponse | null;
  baseHardware: string;
  baseModel: string;
  onBaseHardware: (id: string) => void;
  onBaseModel: (id: string) => void;
  onBackToSuite: () => void;
}

export function InspectorSubBar(p: InspectorBarProps) {
  const hwList = p.presets?.hardware_presets ?? [];
  const localHw = (p.presets?.local_presets ?? []).filter((x) => x.kind === "hardware");
  const knownHw = hwList.some((x) => x.id === p.baseHardware) || localHw.some((x) => x.id === p.baseHardware || `local:${x.id}` === p.baseHardware);
  const models = p.presets?.models ?? [];
  const matchedModel = models.find((m) => m.id === p.baseModel || m.path === p.baseModel);

  const fabrics = hwList.filter((h) => h.id.startsWith("fabric_"));
  const commercialReady = hwList.filter((h) => !h.id.startsWith("fabric_") && h.llm_ready !== false);
  const commercialRef = hwList.filter((h) => !h.id.startsWith("fabric_") && h.llm_ready === false);
  const hwGroups: MenuGroup[] = [];
  if (!knownHw && p.presets) hwGroups.push({ label: "Active", options: [{ value: "__custom", label: `Custom (${p.baseHardware || "inline"})` }] });
  if (fabrics.length) hwGroups.push({ label: "Exploratory Fabrics (45 nm)", options: fabrics.map((h) => ({ value: h.id, label: h.name })) });
  if (commercialReady.length) hwGroups.push({ label: "Commercial Accelerators", options: commercialReady.map((h) => ({ value: h.id, label: h.name })) });
  if (localHw.length) hwGroups.push({ label: "Saved Local Presets", options: localHw.map((h) => ({ value: `local:${h.id}`, label: h.name })) });
  if (commercialRef.length) {
    hwGroups.push({
      label: "Calibration Datasheets (Reference Only)",
      options: commercialRef.map((h) => ({ value: h.id, label: h.name, sub: h.compatibility_note ?? "Reference only", disabled: true })),
    });
  }

  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border bg-canvas-subtle px-3 py-1.5 text-xs">
      <button
        type="button"
        onClick={p.onBackToSuite}
        className="inline-flex h-7 items-center gap-1 rounded-[2px] border border-border-strong bg-surface px-2.5 text-[11.5px] font-medium text-ink hover:border-rust hover:text-rust"
      >
        <ChevronLeft className="h-3.5 w-3.5" /> Back to Suite
      </button>

      <div className="flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-1.5">
          <span className="text-[11px] font-medium text-ink-subtle">Target:</span>
          <MenuSelect
            ariaLabel="Base hardware"
            className="max-w-[230px]"
            value={knownHw ? p.baseHardware : "__custom"}
            onChange={p.onBaseHardware}
            groups={hwGroups}
            loading={!p.presets}
            searchable
          />
        </div>
        <div className="flex items-center gap-1.5">
          <span className="text-[11px] font-medium text-ink-subtle">Workload:</span>
          <MenuSelect
            ariaLabel="Model"
            className="max-w-[190px]"
            value={matchedModel?.id ?? "__custom"}
            onChange={p.onBaseModel}
            options={[
              ...(!matchedModel && p.presets ? [{ value: "__custom", label: `Custom (${p.baseModel || "inline"})` }] : []),
              ...models.map((m) => ({ value: m.id, label: m.name })),
            ]}
            loading={!p.presets}
            align="end"
          />
        </div>
      </div>
    </div>
  );
}
