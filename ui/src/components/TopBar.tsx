import type { RefObject } from "react";
import { ArrowRight, ChevronLeft, Code2, Download, KeyRound, Paperclip, Pin, Share2, Terminal } from "lucide-react";
import type { Health, PresetsResponse, Settings } from "../types";
import { Button, Input, LiveScanBar, MenuSelect, UiPopover, type MenuGroup } from "./ui/primitives";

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
}

export function TopBar(p: TopBarProps) {
  return (
    <header className="w-full border-b border-border bg-canvas-subtle">
      <div className="mx-auto flex h-11 w-full max-w-[1440px] items-center justify-between gap-3 px-4">
        <div className="flex items-center gap-2.5">
          <div className="grid h-6 w-6 place-items-center rounded-[2px] bg-rust text-white" aria-label="VLSR logo">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
              <polyline points="3.5,10.5 12,4 20.5,10.5" />
              <polyline points="8.5,8.5 8.5,13.5 5.5,16.5" />
              <circle cx="4.5" cy="17.8" r="1.5" fill="currentColor" />
              <line x1="12" y1="6.5" x2="12" y2="17.2" />
              <circle cx="12" cy="19.0" r="1.5" fill="currentColor" />
              <polyline points="15.5,8.5 15.5,13.5 18.5,16.5" />
              <circle cx="19.5" cy="17.8" r="1.5" fill="currentColor" />
            </svg>
          </div>
          <div className="flex items-baseline gap-2">
            <span className="font-sans text-[13px] font-bold tracking-tight text-ink">VLSR Workbench</span>
            <span className="hidden text-[11px] text-ink-subtle sm:inline">Very-Large-Scale Roofline Analyzer</span>
          </div>
          {p.health?.version && (
            <span className="hidden rounded-[2px] border border-border bg-surface px-1.5 py-0.5 font-mono text-[10px] text-ink-subtle md:inline">
              v{p.health.version}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1">
          <Button size="sm" variant="ghost" onClick={p.onAttach}>
            <Paperclip className="h-3.5 w-3.5" /> Import Spec
          </Button>
          {p.showPin && (
            <Button
              size="sm"
              variant={p.pinned ? "active" : "ghost"}
              onClick={p.onPin}
              title={p.pinned ? "Clear pinned reference baseline" : "Freeze current metrics as baseline A to see deltas as you change parameters"}
            >
              <Pin className="h-3.5 w-3.5" /> {p.pinned ? "Baseline A" : "Pin Baseline"}
            </Button>
          )}
          <UiPopover
            trigger={
              <Button size="sm" variant="ghost">
                <Download className="h-3.5 w-3.5" /> Export
              </Button>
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
              <Button size="icon" variant={p.settings.apiKey ? "active" : "ghost"} title="Provider & API Key Settings">
                <KeyRound className="h-3.5 w-3.5" />
              </Button>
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
      </div>
    </header>
  );
}

interface PromptBarProps {
  prompt: string;
  setPrompt: (v: string) => void;
  onSubmit: () => void;
  compiling: boolean;
  busy: boolean;
  promptRef: RefObject<HTMLInputElement>;
  presets: PresetsResponse | null;
  baseHardware: string;
  baseModel: string;
  onBaseHardware: (id: string) => void;
  onBaseModel: (id: string) => void;
  view: "compare" | "single";
  onChangeView: (v: "compare" | "single") => void;
  showSelectors?: boolean;
}

export function PromptBar(p: PromptBarProps) {
  const hwList = p.presets?.hardware_presets ?? [];
  const localHw = (p.presets?.local_presets ?? []).filter((x) => x.kind === "hardware");
  const knownHw = hwList.some((x) => x.id === p.baseHardware) || localHw.some((x) => x.id === p.baseHardware || `local:${x.id}` === p.baseHardware);
  const models = p.presets?.models ?? [];
  const matchedModel = models.find((m) => m.id === p.baseModel || m.path === p.baseModel);

  return (
    <section className="flex flex-col gap-2">
      {/* Vivado / Perfetto command omnibox */}
      <form
        onSubmit={(e) => { e.preventDefault(); p.onSubmit(); }}
        className="relative flex h-9 items-center gap-2 rounded-[3px] border border-border-strong bg-surface pr-1 pl-2.5 focus-within:border-rust focus-within:ring-1 focus-within:ring-rust/25"
      >
        <LiveScanBar active={p.compiling || p.busy} className="absolute right-0 bottom-0 left-0" />
        <span className="select-none font-mono text-[11px] font-semibold text-rust">&gt;</span>
        <input
          ref={p.promptRef}
          aria-label="Design prompt"
          className="h-full min-w-0 flex-1 bg-transparent font-mono text-[12px] text-ink placeholder:text-ink-subtle outline-none"
          placeholder="Command or query — e.g. add MI300X, show memory % of energy, prefill at 16k, plot tok/s/W"
          value={p.prompt}
          onChange={(e) => p.setPrompt(e.target.value)}
        />
        <button
          type="submit"
          disabled={p.compiling}
          aria-label="Run prompt"
          className="inline-flex h-7 shrink-0 items-center gap-1 rounded-[2px] border border-rust-hover bg-rust px-2.5 text-[11px] font-medium text-white transition hover:bg-rust-hover disabled:opacity-50"
        >
          <span>Run</span>
          <ArrowRight className="h-3 w-3" />
        </button>
      </form>

      {/* Navigation & target selectors when drilled into a single design */}
      {p.view === "single" && (
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-[3px] border border-border bg-surface px-2.5 py-1.5 text-xs">
        <button
          type="button"
          onClick={() => p.onChangeView("compare")}
          className="inline-flex h-7 items-center gap-1 rounded-[3px] border border-border-strong bg-canvas-subtle px-2.5 text-[11.5px] font-medium text-ink transition hover:border-rust hover:text-rust"
        >
          <ChevronLeft className="h-3.5 w-3.5" />
          All Designs
        </button>

        {p.showSelectors !== false && (() => {
          const fabrics = hwList.filter((h) => h.id.startsWith("fabric_"));
          const commercialReady = hwList.filter((h) => !h.id.startsWith("fabric_") && h.llm_ready !== false);
          const commercialRef = hwList.filter((h) => !h.id.startsWith("fabric_") && h.llm_ready === false);
          const hwGroups: MenuGroup[] = [];
          if (!knownHw && p.presets) {
            hwGroups.push({ label: "Active", options: [{ value: "__custom", label: `Custom (${p.baseHardware || "inline"})` }] });
          }
          if (fabrics.length) {
            hwGroups.push({
              label: "Exploratory Fabrics (45 nm)",
              options: fabrics.map((h) => ({
                value: h.id,
                label: h.name,
                sub: h.installed_chips && h.installed_chips > 1 ? `Default TP=${h.default_tp ?? 4} · ${h.installed_chips} chips` : undefined,
              })),
            });
          }
          if (commercialReady.length) {
            hwGroups.push({
              label: "Commercial Accelerators",
              options: commercialReady.map((h) => ({
                value: h.id,
                label: h.name,
                sub: h.supported_formats?.length ? `Formats: ${h.supported_formats.join(", ")}` : undefined,
              })),
            });
          }
          if (localHw.length) {
            hwGroups.push({
              label: "Saved Local Presets",
              options: localHw.map((h) => ({ value: `local:${h.id}`, label: h.name })),
            });
          }
          if (commercialRef.length) {
            hwGroups.push({
              label: "Calibration Datasheets (Reference Only)",
              options: commercialRef.map((h) => ({
                value: h.id,
                label: h.name,
                sub: h.compatibility_note ?? "Incomplete for full LLM evaluation",
                disabled: true,
              })),
            });
          }

          return (
            <div className="flex flex-wrap items-center gap-2">
              <div className="flex items-center gap-1.5">
                <span className="text-[11px] font-medium text-ink-subtle">Target:</span>
                <MenuSelect
                  ariaLabel="Base hardware"
                  className="max-w-[230px]"
                  value={knownHw ? p.baseHardware : "__custom"}
                  onChange={p.onBaseHardware}
                  groups={hwGroups}
                  loading={!p.presets}
                  loadingText="Loading targets…"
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
                  loadingText="Loading models…"
                  align="end"
                />
              </div>
            </div>
          );
        })()}
      </div>
      )}
    </section>
  );
}
