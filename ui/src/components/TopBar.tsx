import { useState, type RefObject } from "react";
import type { Health, PresetsResponse, StarterScene, Settings } from "../types";
import { IconClip, IconCopy, IconDie, IconKey, IconPin, IconShare } from "../icons";
import { Popover } from "./Popover";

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
  const [settingsOpen, setSettingsOpen] = useState(false);

  return (
    <header className="topbar">
      <div className="topbar-inner">
        <div className="brand">
          <span className="brand-mark"><IconDie /></span>
          <span>VLSR</span>
          {p.health?.version && <span className="brand-ver">v{p.health.version}</span>}
          {p.health?.hosted && <span className="pill">demo</span>}
        </div>

        <span className="spacer" />

        <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
          <button className="btn sm" onClick={p.onAttach}>
            <IconClip /> Attach Spec
          </button>
          <button className={`btn sm ${p.pinned ? "active" : ""}`} onClick={p.onPin}>
            <IconPin /> {p.pinned ? "Baseline Pinned" : "Pin Baseline"}
          </button>
          <button className="btn sm" onClick={p.onShare}>
            <IconShare /> Share
          </button>
          <button className="btn sm" onClick={p.onCopyCli}>
            <IconCopy /> Copy CLI
          </button>
          <div style={{ position: "relative" }}>
            <button
              className={`icon-btn ${p.settings.apiKey ? "on" : ""}`}
              title="Model & API key settings"
              onClick={() => setSettingsOpen((o) => !o)}
            >
              <IconKey />
            </button>
            {settingsOpen && (
              <Popover onClose={() => setSettingsOpen(false)} title="Prompt compiler settings">
                <div className="faint" style={{ fontSize: 12 }}>
                  Works with zero API key for presets, sweeps, and standard edits. Add a key for free-form prompts (stored in browser only).
                </div>
                <label className="col" style={{ gap: 4 }}>
                  <span className="kpi-label">Provider</span>
                  <select
                    className="select"
                    value={p.settings.provider}
                    onChange={(e) => p.setSettings({ ...p.settings, provider: e.target.value as Settings["provider"] })}
                  >
                    <option value="auto">Auto (rules + optional key)</option>
                    <option value="anthropic">Anthropic</option>
                    <option value="openai">OpenAI</option>
                    <option value="google">Google Gemini</option>
                  </select>
                </label>
                <label className="col" style={{ gap: 4 }}>
                  <span className="kpi-label">API key</span>
                  <input
                    className="input mono"
                    type="password"
                    placeholder="sk-... (optional)"
                    value={p.settings.apiKey}
                    onChange={(e) => p.setSettings({ ...p.settings, apiKey: e.target.value })}
                  />
                </label>
                <label className="col" style={{ gap: 4 }}>
                  <span className="kpi-label">Model override</span>
                  <input
                    className="input mono"
                    placeholder="default"
                    value={p.settings.model}
                    onChange={(e) => p.setSettings({ ...p.settings, model: e.target.value })}
                  />
                </label>
              </Popover>
            )}
          </div>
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
    <section className="hero-card">
      <form
        className="prompt-form"
        onSubmit={(e) => {
          e.preventDefault();
          p.onSubmit();
        }}
      >
        <input
          ref={p.promptRef}
          className="prompt-input"
          aria-label="Design prompt"
          placeholder="Ask VLSR — e.g. Compare HBM3 vs direct-bonded DRAM for Qwen3-8B decode across batch 1 to 64"
          value={p.prompt}
          onChange={(e) => p.setPrompt(e.target.value)}
        />
        <button className="btn primary" type="submit" disabled={p.compiling}>
          {p.compiling ? "Compiling…" : p.busy ? "Evaluating…" : "Run"}
        </button>
      </form>

      <div className="hero-controls">
        <div className="selector-pill">
          <label htmlFor="hw-select">Hardware</label>
          <select id="hw-select" value={knownHw ? p.baseHardware : "__custom"} onChange={(e) => p.onBaseHardware(e.target.value)}>
            {!knownHw && <option value="__custom">Custom ({p.baseHardware || "inline"})</option>}
            {hwList.map((h) => (
              <option key={h.id} value={h.id}>{h.name}</option>
            ))}
            {localHw.map((h) => (
              <option key={h.id} value={`local:${h.id}`}>{h.name} (local)</option>
            ))}
          </select>
        </div>

        <div className="selector-pill">
          <label htmlFor="model-select">Model</label>
          <select id="model-select" value={matchedModel ? matchedModel.id : "__custom"} onChange={(e) => p.onBaseModel(e.target.value)}>
            {!matchedModel && <option value="__custom">{p.baseModel || "Custom"}</option>}
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}{m.params_b ? ` · ${m.params_b}B` : ""}{m.is_moe ? " MoE" : ""}
              </option>
            ))}
          </select>
        </div>

        <span className="spacer" />

        <div className="starters">
          {p.scenes.map((s) => (
            <button
              key={s.id}
              type="button"
              className={`starter-chip ${p.activeScene === s.id ? "active" : ""}`}
              onClick={() => p.onScene(s)}
            >
              {s.title}
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}
