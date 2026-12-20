import { useCallback, useState } from "react";
import type { Health, Settings, StarterScene } from "../types";
import { useDismiss } from "../util";
import {
  IconKey, IconLink, IconMoon, IconPaperclip, IconPin, IconReturn, IconSun, IconTerminal, Wordmark,
} from "../icons";

interface Props {
  health: Health | null;
  prompt: string;
  setPrompt: (s: string) => void;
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
  promptRef: React.RefObject<HTMLInputElement>;
}

const PROVIDERS = [
  { id: "auto", label: "Auto (server default)" },
  { id: "anthropic", label: "Anthropic" },
  { id: "openai", label: "OpenAI" },
  { id: "gemini", label: "Google Gemini" },
  { id: "none", label: "None (rule-based only)" },
];

export function TopBar(p: Props) {
  const [open, setOpen] = useState(false);
  const close = useCallback(() => setOpen(false), []);
  const ref = useDismiss(open, close);
  const s = p.settings;
  const backends = Object.entries(p.health?.backends ?? {});
  return (
    <header className="topbar">
      <div className="wordmark">
        <Wordmark />
        <span>VLSR</span>
        <span className="badge">{p.health?.version ? `v${p.health.version}` : "workbench"}</span>
      </div>
      <form
        className="prompt"
        style={{ position: "relative" }}
        onSubmit={(e) => {
          e.preventDefault();
          p.onSubmit();
        }}
      >
        <input
          ref={p.promptRef}
          value={p.prompt}
          onChange={(e) => p.setPrompt(e.target.value)}
          placeholder="Describe a chip and workload — e.g. Qwen3-8B decode on a 45 nm SRAM mesh at batch 16"
          aria-label="Design prompt"
          spellCheck={false}
        />
        {p.compiling ? <span className="faint" style={{ fontSize: 11.5, marginRight: 6 }}>compiling…</span> : <span className="kbd" style={{ marginRight: 6 }}>/</span>}
        <button className="icon-btn" type="submit" title="Run prompt (Enter)" disabled={!p.prompt.trim() || p.compiling}>
          <IconReturn />
        </button>
        {(p.busy || p.compiling) && <div className="loading-bar" />}
      </form>
      <button className="btn" onClick={p.onAttach} title="Extract a hardware spec or kernel from a document">
        <IconPaperclip /> Attach Spec/Kernel
      </button>
      <div className="spacer" />
      <button className={`btn ${p.pinned ? "on" : ""}`} onClick={p.onPin} title="Pin the current design as baseline A; later changes show as B with deltas">
        <IconPin /> {p.pinned ? "Baseline A pinned" : "Pin Baseline"}
      </button>
      <button className="btn" onClick={p.onShare} title="Copy a link that restores this exact design">
        <IconLink /> Share
      </button>
      <button className="btn" onClick={p.onCopyCli} title="Copy the equivalent command-line run">
        <IconTerminal /> Copy CLI
      </button>
      <button
        className="icon-btn"
        title={s.theme === "dark" ? "Light theme" : "Dark theme"}
        onClick={() => p.setSettings({ ...s, theme: s.theme === "dark" ? "light" : "dark" })}
      >
        {s.theme === "dark" ? <IconSun /> : <IconMoon />}
      </button>
      <div style={{ position: "relative" }}>
        <button className={`icon-btn ${s.apiKey ? "on" : ""}`} title="Settings and API key" onClick={() => setOpen((o) => !o)}>
          <IconKey />
        </button>
        {open && (
          <div className="pop" ref={ref} style={{ right: 0, top: 32, width: 320 }}>
            <h4>Prompt compiler</h4>
            <div className="col">
              <label className="field">
                Provider
                <select className="select" value={s.provider} onChange={(e) => p.setSettings({ ...s, provider: e.target.value })}>
                  {PROVIDERS.map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}
                </select>
              </label>
              <label className="field">
                API key
                <input
                  className="input mono"
                  type="password"
                  value={s.apiKey}
                  placeholder="optional"
                  autoComplete="off"
                  onChange={(e) => p.setSettings({ ...s, apiKey: e.target.value })}
                />
              </label>
              <label className="field">
                Model
                <input className="input mono" value={s.model} placeholder="provider default" onChange={(e) => p.setSettings({ ...s, model: e.target.value })} />
              </label>
              <div className="faint" style={{ fontSize: 11.5 }}>
                The key stays in this browser's local storage and is sent only with prompt and extraction requests.
                Everything works without one: prompts fall back to the built-in rule-based compiler.
                {p.health?.llm_configured && " The server also has a model configured."}
              </div>
              {backends.length > 0 && (
                <div>
                  <div className="section-title" style={{ marginTop: 6, marginBottom: 6 }}>Backends</div>
                  <div className="chips">
                    {backends.map(([k, v]) => (
                      <span key={k} className="pill neutral" style={{ gap: 5 }}>
                        <span className="status-dot" style={{ background: v ? "var(--good)" : "var(--text-3)" }} />
                        {k}
                      </span>
                    ))}
                  </div>
                </div>
              )}
              {s.apiKey && (
                <button className="btn sm" onClick={() => p.setSettings({ ...s, apiKey: "" })}>Forget key</button>
              )}
            </div>
          </div>
        )}
      </div>
    </header>
  );
}

export function StarterChips({ scenes, active, onScene }: { scenes: StarterScene[]; active: string | null; onScene: (s: StarterScene) => void }) {
  if (!scenes.length) return null;
  return (
    <div className="starter">
      <span className="k">Try</span>
      {scenes.slice(0, 4).map((s) => (
        <button key={s.id} className={`chip ${active === s.id ? "active" : ""}`} onClick={() => onScene(s)} title={s.description || s.prompt}>
          {s.title}
        </button>
      ))}
    </div>
  );
}
