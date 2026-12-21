import type { RefObject } from "react";
import { ArrowUp, ChevronDown, Code2, Download, KeyRound, Paperclip, Pin, Share2, Terminal } from "lucide-react";
import type { Health, PresetsResponse, Settings } from "../types";
import { Button, Input, Select, UiPopover, cn } from "./ui/primitives";

interface TopBarProps {
  health: Health | null;
  onAttach: () => void;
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
    <header className="mx-auto flex w-full max-w-[1280px] items-center justify-between gap-4 border-b-[1.5px] border-ink px-6 pt-5 pb-3">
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
        <Button size="sm" variant={p.pinned ? "active" : "ghost"} onClick={p.onPin}>
          <Pin className="h-3.5 w-3.5" /> {p.pinned ? "Pinned" : "Compare"}
        </Button>
        <UiPopover
          trigger={
            <Button size="sm" variant="ghost">
              <Download className="h-3.5 w-3.5" /> Export
            </Button>
          }
        >
          <button type="button" onClick={p.onShare} className="flex h-9 items-center gap-2.5 rounded-xl px-2.5 text-left text-xs font-medium text-ink hover:bg-canvas-subtle">
            <Share2 className="h-3.5 w-3.5 text-ink-subtle" /> Copy share link
          </button>
          <button type="button" onClick={p.onCopyCli} className="flex h-9 items-center gap-2.5 rounded-xl px-2.5 text-left text-xs font-medium text-ink hover:bg-canvas-subtle">
            <Terminal className="h-3.5 w-3.5 text-ink-subtle" /> Copy CLI command
          </button>
          <button type="button" onClick={p.onOpenConfig} className="flex h-9 items-center gap-2.5 rounded-xl px-2.5 text-left text-xs font-medium text-ink hover:bg-canvas-subtle">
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
            <span className="text-xs font-medium text-ink-muted">Provider</span>
            <Select value={p.settings.provider} onChange={(e) => p.setSettings({ ...p.settings, provider: e.target.value })}>
              <option value="auto">Auto</option>
              <option value="anthropic">Anthropic</option>
              <option value="openai">OpenAI</option>
              <option value="google">Google Gemini</option>
            </Select>
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-xs font-medium text-ink-muted">API key</span>
            <Input
              type="password"
              className="font-mono text-xs"
              placeholder="Optional (stored locally)"
              value={p.settings.apiKey}
              onChange={(e) => p.setSettings({ ...p.settings, apiKey: e.target.value })}
            />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-xs font-medium text-ink-muted">Model</span>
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
        className="flex items-center gap-2 rounded-xl border-[1.5px] border-ink bg-surface py-1.5 pr-2 pl-4 shadow-[3px_3px_0_#E4DACB] transition focus-within:border-rust"
      >
        <input
          ref={p.promptRef}
          aria-label="Design prompt"
          className="h-10 min-w-0 flex-1 bg-transparent text-[15px] text-ink placeholder:text-ink-subtle outline-none"
          placeholder="Ask VLSR — e.g. Compare HBM3 vs direct-bonded DRAM for Qwen3-8B decode across batch 1 to 64"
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

      {/* Mode switch + active hardware/model selectors */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-0.5 text-xs">
        <div className="inline-flex gap-0.5 rounded-xl border-[1.5px] border-ink bg-canvas-subtle p-1 shadow-[2px_2px_0_#E4DACB]">
          <button
            type="button"
            onClick={() => p.onChangeView("compare")}
            className={cn(
              "rounded-lg border px-3 py-1 font-mono text-[11px] font-semibold uppercase tracking-wide transition",
              p.view === "compare"
                ? "border-ink bg-surface text-rust shadow-[1.5px_1.5px_0_#1F1A17]"
                : "border-transparent text-ink-muted hover:text-ink",
            )}
          >
            Compare Frontier
          </button>
          <button
            type="button"
            onClick={() => p.onChangeView("single")}
            className={cn(
              "rounded-lg border px-3 py-1 font-mono text-[11px] font-semibold uppercase tracking-wide transition",
              p.view === "single"
                ? "border-ink bg-surface text-rust shadow-[1.5px_1.5px_0_#1F1A17]"
                : "border-transparent text-ink-muted hover:text-ink",
            )}
          >
            Inspect 3D
          </button>
        </div>

        {p.showSelectors !== false && (
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative inline-flex items-center">
              <select
                aria-label="Base hardware"
                value={knownHw ? p.baseHardware : "__custom"}
                onChange={(e) => p.onBaseHardware(e.target.value)}
                className="cursor-pointer appearance-none rounded-lg border-[1.5px] border-ink bg-surface py-1.5 pr-7 pl-2.5 font-mono text-[11px] font-semibold text-ink shadow-[2px_2px_0_#E4DACB] outline-none hover:border-rust hover:text-rust"
              >
                {!knownHw && <option value="__custom">Custom ({p.baseHardware || "inline"})</option>}
                {hwList.map((h) => <option key={h.id} value={h.id}>{h.name}</option>)}
                {localHw.map((h) => <option key={h.id} value={`local:${h.id}`}>{h.name} (local)</option>)}
              </select>
              <ChevronDown className="pointer-events-none absolute right-2 h-3.5 w-3.5 text-ink-muted" />
            </div>

            <span className="font-mono text-ink-subtle">/</span>

            <div className="relative inline-flex items-center">
              <select
                aria-label="Workload model"
                value={matchedModel ? matchedModel.id : "__custom"}
                onChange={(e) => p.onBaseModel(e.target.value)}
                className="cursor-pointer appearance-none rounded-lg border-[1.5px] border-ink bg-surface py-1.5 pr-7 pl-2.5 font-mono text-[11px] font-semibold text-ink shadow-[2px_2px_0_#E4DACB] outline-none hover:border-rust hover:text-rust"
              >
                {!matchedModel && <option value="__custom">{p.baseModel || "Custom"}</option>}
                {models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}{m.params_b ? ` (${m.params_b}B)` : ""}
                  </option>
                ))}
              </select>
              <ChevronDown className="pointer-events-none absolute right-2 h-3.5 w-3.5 text-ink-muted" />
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
