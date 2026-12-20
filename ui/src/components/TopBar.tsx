import type { RefObject } from "react";
import { Cpu, Flame, KeyRound, Paperclip, Pin, Share2, Terminal } from "lucide-react";
import type { Health, PresetsResponse, Settings, StarterScene } from "../types";
import { Badge, Button, Input, Select, UiPopover, cn } from "./ui/primitives";

interface Props {
  health: Health | null;
  prompt: string;
  setPrompt: (v: string) => void;
  onSubmit: () => void;
  compiling: boolean;
  busy: boolean;
  onAttach: () => void;
  pinned: boolean;
  onPin: () => void;
  onShare: () => void;
  onCopyCli: () => void;
  settings: Settings;
  setSettings: (s: Settings) => void;
  promptRef: RefObject<HTMLInputElement>;
}

export function TopBar(p: Props) {
  return (
    <header className="sticky top-0 z-30 border-b border-border/80 bg-canvas/85 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1360px] flex-wrap items-center justify-between gap-3 px-5 py-3 sm:px-7">
        <div className="flex items-center gap-2.5">
          <div className="grid h-8 w-8 place-items-center rounded-xl bg-rust text-white shadow-xs">
            <Cpu className="h-4 w-4" />
          </div>
          <span className="text-base font-bold tracking-tight text-ink">VLSR</span>
          {p.health?.version && <Badge tone="rust" className="font-mono">v{p.health.version}</Badge>}
          {p.health?.hosted && <Badge>demo</Badge>}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" onClick={p.onAttach}>
            <Paperclip className="h-3.5 w-3.5" /> Attach Spec
          </Button>
          <Button size="sm" variant={p.pinned ? "active" : "default"} onClick={p.onPin}>
            <Pin className="h-3.5 w-3.5" /> {p.pinned ? "Pinned" : "Compare A/B"}
          </Button>
          <Button size="sm" onClick={p.onShare}>
            <Share2 className="h-3.5 w-3.5" /> Share
          </Button>
          <Button size="sm" onClick={p.onCopyCli}>
            <Terminal className="h-3.5 w-3.5" /> CLI
          </Button>
          <UiPopover
            title="Prompt compiler settings"
            trigger={
              <Button size="icon" variant={p.settings.apiKey ? "active" : "default"} title="API key & provider">
                <KeyRound className="h-3.5 w-3.5" />
              </Button>
            }
          >
            <p className="text-xs leading-relaxed text-ink-subtle">
              Works with zero API key for presets, sweeps, and standard edits. Add a key for free-form prompts (stored in browser only).
            </p>
            <label className="flex flex-col gap-1">
              <span className="text-[11px] font-semibold tracking-wider text-ink-subtle uppercase">Provider</span>
              <Select
                value={p.settings.provider}
                onChange={(e) => p.setSettings({ ...p.settings, provider: e.target.value })}
              >
                <option value="auto">Auto (rules + optional key)</option>
                <option value="anthropic">Anthropic</option>
                <option value="openai">OpenAI</option>
                <option value="google">Google Gemini</option>
              </Select>
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[11px] font-semibold tracking-wider text-ink-subtle uppercase">API key</span>
              <Input
                type="password"
                className="font-mono text-xs"
                placeholder="sk-... (optional)"
                value={p.settings.apiKey}
                onChange={(e) => p.setSettings({ ...p.settings, apiKey: e.target.value })}
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[11px] font-semibold tracking-wider text-ink-subtle uppercase">Model override</span>
              <Input
                className="font-mono text-xs"
                placeholder="default"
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

interface HeroProps {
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
  scenes: StarterScene[];
  activeScene: string | null;
  onScene: (s: StarterScene) => void;
}

export function HeroCard(p: HeroProps) {
  const hwList = p.presets?.hardware_presets ?? [];
  const localHw = (p.presets?.local_presets ?? []).filter((x) => x.kind === "hardware");
  const knownHw = hwList.some((x) => x.id === p.baseHardware) || localHw.some((x) => x.id === p.baseHardware || `local:${x.id}` === p.baseHardware);
  const models = p.presets?.models ?? [];
  const matchedModel = models.find((m) => m.id === p.baseModel || m.path === p.baseModel);

  return (
    <section className="rounded-2xl border border-border bg-surface p-4 shadow-[0_1px_2px_rgba(31,26,23,0.04),0_10px_28px_-18px_rgba(31,26,23,0.10)] sm:p-5">
      <form
        className="flex items-center gap-2 rounded-xl border border-border bg-surface-soft px-3.5 py-1.5 transition focus-within:border-rust focus-within:bg-surface focus-within:ring-2 focus-within:ring-rust/20"
        onSubmit={(e) => {
          e.preventDefault();
          p.onSubmit();
        }}
      >
        <input
          ref={p.promptRef}
          aria-label="Design prompt"
          className="h-9 min-w-0 flex-1 bg-transparent text-sm text-ink placeholder:text-ink-subtle outline-none sm:text-[15px]"
          placeholder="Ask VLSR — e.g. Compare HBM3 vs direct-bonded DRAM for Qwen3-8B decode across batch 1 to 64"
          value={p.prompt}
          onChange={(e) => p.setPrompt(e.target.value)}
        />
        <Button type="submit" variant="primary" size="sm" disabled={p.compiling} className="h-8 px-4">
          {p.compiling ? "Compiling…" : p.busy ? "Running…" : "Run"}
        </Button>
      </form>

      <div className="mt-3.5 flex flex-wrap items-center gap-2.5">
        <div className="inline-flex h-8 items-center gap-2 rounded-full border border-border bg-canvas-subtle px-3 text-xs">
          <span className="text-[10px] font-semibold tracking-wider text-ink-subtle uppercase">Hardware</span>
          <select
            aria-label="Base hardware"
            className="max-w-[200px] cursor-pointer bg-transparent font-medium text-ink outline-none"
            value={knownHw ? p.baseHardware : "__custom"}
            onChange={(e) => p.onBaseHardware(e.target.value)}
          >
            {!knownHw && <option value="__custom">Custom ({p.baseHardware || "inline"})</option>}
            {hwList.map((h) => <option key={h.id} value={h.id}>{h.name}</option>)}
            {localHw.map((h) => <option key={h.id} value={`local:${h.id}`}>{h.name} (local)</option>)}
          </select>
        </div>

        <div className="inline-flex h-8 items-center gap-2 rounded-full border border-border bg-canvas-subtle px-3 text-xs">
          <span className="text-[10px] font-semibold tracking-wider text-ink-subtle uppercase">Model</span>
          <select
            aria-label="Workload model"
            className="max-w-[200px] cursor-pointer bg-transparent font-medium text-ink outline-none"
            value={matchedModel ? matchedModel.id : "__custom"}
            onChange={(e) => p.onBaseModel(e.target.value)}
          >
            {!matchedModel && <option value="__custom">{p.baseModel || "Custom"}</option>}
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}{m.params_b ? ` · ${m.params_b}B` : ""}{m.is_moe ? " MoE" : ""}
              </option>
            ))}
          </select>
        </div>
      </div>

      {p.scenes.length > 0 && (
        <div className="mt-3 flex flex-wrap items-center gap-1.5">
          {p.scenes.map((s) => (
            <button
              key={s.id}
              type="button"
              onClick={() => p.onScene(s)}
              className={cn(
                "h-7 rounded-full border px-3 text-xs transition",
                p.activeScene === s.id
                  ? "border-rust bg-rust-soft font-semibold text-rust"
                  : "border-border bg-surface-soft text-ink-muted hover:border-rust/60 hover:bg-surface-tint hover:text-rust",
              )}
            >
              {s.title}
            </button>
          ))}
        </div>
      )}
    </section>
  );
}
export { Flame };
