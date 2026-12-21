import type { RefObject } from "react";
import { ArrowUp, Code2, Download, KeyRound, Paperclip, Pin, Share2, Terminal } from "lucide-react";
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
    <header className="mx-auto flex w-full max-w-[1280px] flex-wrap items-center justify-between gap-3 border-b-[1.5px] border-ink px-4 pt-4 pb-3 sm:px-6 sm:pt-5">
      <div className="flex items-center gap-5">
        <div className="flex items-center gap-2.5">
          <div className="grid h-8 w-8 place-items-center rounded-lg border-[1.5px] border-ink bg-rust text-[#FAF7F2] shadow-[2px_2px_0_#1F1A17]" aria-label="VLSR logo">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
              <polyline points="3.5,10.5 12,4 20.5,10.5" />
              <polyline points="8.5,8.5 8.5,13.5 5.5,16.5" />
              <circle cx="4.5" cy="17.8" r="1.6" fill="#FAF7F2" />
              <line x1="12" y1="6.5" x2="12" y2="17.2" />
              <circle cx="12" cy="19.0" r="1.6" fill="#FAF7F2" />
              <polyline points="15.5,8.5 15.5,13.5 18.5,16.5" />
              <circle cx="19.5" cy="17.8" r="1.6" fill="#FAF7F2" />
            </svg>
          </div>
          <div className="flex flex-col leading-none">
            <span className="font-mono text-[15px] font-extrabold tracking-wider text-ink">VLSR</span>
            <span className="mt-0.5 font-mono text-[9.5px] whitespace-nowrap tracking-wider text-ink-subtle">VERY-LARGE-SCALE ROOFLINE</span>
          </div>
        </div>

      </div>

      <div className="flex items-center gap-1">
        <Button size="sm" variant="ghost" onClick={p.onAttach}>
          <Paperclip className="h-3.5 w-3.5" /> Attach
        </Button>
        {p.showPin && (
          <Button
            size="sm"
            variant={p.pinned ? "active" : "ghost"}
            onClick={p.onPin}
            title={p.pinned ? "Clear pinned reference baseline" : "Freeze current metrics as baseline A to see deltas as you change parameters"}
          >
            <Pin className="h-3.5 w-3.5" /> {p.pinned ? "Baseline A" : "Pin baseline"}
          </Button>
        )}
        <UiPopover
          trigger={
            <Button size="sm" variant="ghost">
              <Download className="h-3.5 w-3.5" /> Export
            </Button>
          }
        >
          <button type="button" onClick={p.onShare} className="flex h-9 items-center gap-2.5 rounded-lg px-2.5 text-left font-mono text-[11px] font-semibold text-ink hover:bg-canvas-subtle hover:text-rust">
            <Share2 className="h-3.5 w-3.5 text-ink-subtle" /> Copy share link
          </button>
          <button type="button" onClick={p.onCopyCli} className="flex h-9 items-center gap-2.5 rounded-lg px-2.5 text-left font-mono text-[11px] font-semibold text-ink hover:bg-canvas-subtle hover:text-rust">
            <Terminal className="h-3.5 w-3.5 text-ink-subtle" /> Copy CLI command
          </button>
          <button type="button" onClick={p.onOpenConfig} className="flex h-9 items-center gap-2.5 rounded-lg px-2.5 text-left font-mono text-[11px] font-semibold text-ink hover:bg-canvas-subtle hover:text-rust">
            <Code2 className="h-3.5 w-3.5 text-ink-subtle" /> Edit configuration
          </button>
        </UiPopover>
        <UiPopover
          title="Model settings"
          trigger={
            <Button size="icon" variant={p.settings.apiKey ? "active" : "ghost"} title="API key">
              <KeyRound className="h-3.5 w-3.5" />
            </Button>
          }
        >
          <label className="flex flex-col gap-1">
            <span className="font-mono text-[10.5px] font-semibold uppercase tracking-wide text-ink-muted">Provider</span>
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
            <span className="font-mono text-[10.5px] font-semibold uppercase tracking-wide text-ink-muted">API key</span>
            <Input
              type="password"
              className="font-mono text-xs"
              placeholder="Optional (stored locally)"
              value={p.settings.apiKey}
              onChange={(e) => p.setSettings({ ...p.settings, apiKey: e.target.value })}
            />
          </label>
          <label className="flex flex-col gap-1">
            <span className="font-mono text-[10.5px] font-semibold uppercase tracking-wide text-ink-muted">Model</span>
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
    <section className="flex flex-col gap-3">
      {/* Single clean prompt pill directly on the warm canvas */}
      <form
        onSubmit={(e) => { e.preventDefault(); p.onSubmit(); }}
        className="relative flex items-center gap-2 overflow-hidden rounded-xl border-[1.5px] border-ink bg-surface py-1.5 pr-2 pl-4 shadow-[3px_3px_0_#E4DACB] transition focus-within:border-rust"
      >
        <LiveScanBar active={p.compiling || p.busy} className="absolute right-0 bottom-0 left-0" />
        <input
          ref={p.promptRef}
          aria-label="Design prompt"
          className="h-10 min-w-0 flex-1 bg-transparent font-mono text-[12.5px] font-medium text-ink placeholder:text-ink-subtle outline-none"
          placeholder="Ask VLSR — e.g. add MI300X, show memory % of energy, or try prefill at 16k"
          value={p.prompt}
          onChange={(e) => p.setPrompt(e.target.value)}
        />
        <button
          type="submit"
          disabled={p.compiling}
          aria-label="Run prompt"
          className="grid h-9 w-9 shrink-0 place-items-center rounded-lg border-[1.5px] border-ink bg-rust text-[#FAF7F2] shadow-[2px_2px_0_#1F1A17] transition hover:bg-rust-hover disabled:opacity-50"
        >
          <ArrowUp className="h-4 w-4" />
        </button>
      </form>

      {/* Clean breadcrumb + selectors when drilled into a single design */}
      {p.view === "single" && (
      <div className="flex flex-wrap items-center justify-between gap-3 px-0.5 text-xs">
        <button
          type="button"
          onClick={() => p.onChangeView("compare")}
          className="inline-flex items-center gap-1.5 rounded-lg border-[1.5px] border-ink bg-surface px-3 py-1.5 font-mono text-[11px] font-semibold uppercase tracking-wide text-ink shadow-[2px_2px_0_#E4DACB] transition hover:border-rust hover:text-rust"
        >
          ← All designs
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
                sub: h.installed_chips && h.installed_chips > 1 ? `Up to ${h.installed_chips} chips` : "Single package",
              })),
            });
          }
          if (localHw.length) {
            hwGroups.push({ label: "Saved Local", options: localHw.map((h) => ({ value: `local:${h.id}`, label: h.name })) });
          }
          if (commercialRef.length) {
            hwGroups.push({
              label: "Calibration Datasheets (Not LLM-Ready)",
              options: commercialRef.map((h) => ({
                value: h.id,
                label: h.name,
                sub: h.compatibility_note ?? "Missing gather characterization",
                disabled: true,
              })),
            });
          }
          const modelOpts = [
            ...(!matchedModel && p.presets ? [{ value: "__custom", label: p.baseModel || "Custom" }] : []),
            ...models.map((m) => ({ value: m.id, label: `${m.name}${m.params_b ? ` (${m.params_b}B)` : ""}` })),
          ];
          return (
            <div className="flex flex-wrap items-center gap-2">
              <MenuSelect
                ariaLabel="Base hardware"
                align="end"
                loading={!p.presets}
                loadingText="Loading hardware…"
                value={knownHw ? p.baseHardware : "__custom"}
                onChange={p.onBaseHardware}
                groups={hwGroups}
              />
              <span className="font-mono text-ink-subtle">/</span>
              <MenuSelect
                ariaLabel="Workload model"
                align="end"
                loading={!p.presets}
                loadingText="Loading models…"
                value={matchedModel ? matchedModel.id : "__custom"}
                onChange={p.onBaseModel}
                options={modelOpts}
              />
            </div>
          );
        })()}
      </div>
      )}
    </section>
  );
}
