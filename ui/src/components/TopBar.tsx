import { ChevronLeft, Code2, Download, KeyRound, Paperclip, Pin, Share2, Terminal } from "lucide-react";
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
  view: "compare" | "single";
  onChangeView: (v: "compare" | "single") => void;
}

/** Classic desktop EDA Menu & Tool Bar (Vivado / Cadence workstation chrome). */
export function TopBar(p: TopBarProps) {
  return (
    <header className="flex h-8 w-full shrink-0 items-center justify-between border-b border-border bg-[#DCE1E8] px-2 text-[11.5px] text-ink select-none">
      {/* Left: Workstation Title + Flat Mode Tabs */}
      <div className="flex items-center gap-2">
        <span className="font-mono text-[11px] font-bold tracking-tight text-rust">VLSR</span>
        <span className="text-border-strong">|</span>
        <button
          type="button"
          onClick={() => p.onChangeView("compare")}
          className={`px-2 py-0.5 text-[11.5px] ${p.view === "compare" ? "border border-border-strong bg-white font-semibold text-ink" : "text-ink-muted hover:bg-white/60 hover:text-ink"}`}
        >
          Suite Comparison
        </button>
        <button
          type="button"
          onClick={() => p.onChangeView("single")}
          className={`px-2 py-0.5 text-[11.5px] ${p.view === "single" ? "border border-border-strong bg-white font-semibold text-ink" : "text-ink-muted hover:bg-white/60 hover:text-ink"}`}
        >
          Design Inspector
        </button>
      </div>

      {/* Right: Classic Tool Actions */}
      <div className="flex items-center gap-1">
        <button
          type="button"
          onClick={p.onAttach}
          className="inline-flex h-6 items-center gap-1 border border-transparent px-2 text-[11px] text-ink hover:border-border-strong hover:bg-white"
        >
          <Paperclip className="h-3 w-3 text-ink-muted" /> Import Spec
        </button>
        {p.showPin && (
          <button
            type="button"
            onClick={p.onPin}
            className={`inline-flex h-6 items-center gap-1 border px-2 text-[11px] ${p.pinned ? "border-rust bg-rust text-white" : "border-transparent text-ink hover:border-border-strong hover:bg-white"}`}
          >
            <Pin className="h-3 w-3" /> {p.pinned ? "Baseline A" : "Pin Baseline"}
          </button>
        )}
        <UiPopover
          trigger={
            <button type="button" className="inline-flex h-6 items-center gap-1 border border-transparent px-2 text-[11px] text-ink hover:border-border-strong hover:bg-white">
              <Download className="h-3 w-3 text-ink-muted" /> Export
            </button>
          }
        >
          <button type="button" onClick={p.onShare} className="flex h-7 items-center gap-2 px-2 text-left text-[11.5px] text-ink hover:bg-canvas-subtle hover:text-rust">
            <Share2 className="h-3.5 w-3.5 text-ink-subtle" /> Copy share link
          </button>
          <button type="button" onClick={p.onCopyCli} className="flex h-7 items-center gap-2 px-2 text-left text-[11.5px] text-ink hover:bg-canvas-subtle hover:text-rust">
            <Terminal className="h-3.5 w-3.5 text-ink-subtle" /> Copy CLI command
          </button>
          <button type="button" onClick={p.onOpenConfig} className="flex h-7 items-center gap-2 px-2 text-left text-[11.5px] text-ink hover:bg-canvas-subtle hover:text-rust">
            <Code2 className="h-3.5 w-3.5 text-ink-subtle" /> Edit YAML configuration
          </button>
        </UiPopover>
        <UiPopover
          title="Model Provider Settings"
          trigger={
            <button
              type="button"
              title="Provider & API Key Settings"
              className={`grid h-6 w-6 place-items-center border ${p.settings.apiKey ? "border-rust bg-rust text-white" : "border-transparent text-ink hover:border-border-strong hover:bg-white"}`}
            >
              <KeyRound className="h-3 w-3" />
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
    <div className="flex h-8 shrink-0 items-center justify-between gap-2 border-b border-border bg-[#EDF0F4] px-2 text-[11px]">
      <button
        type="button"
        onClick={p.onBackToSuite}
        className="inline-flex h-6 items-center gap-1 border border-border-strong bg-white px-2 text-[11px] font-medium text-ink hover:border-rust hover:text-rust"
      >
        <ChevronLeft className="h-3 w-3" /> Suite
      </button>

      <div className="flex items-center gap-3">
        <div className="flex items-center gap-1.5">
          <span className="text-ink-subtle">Target:</span>
          <MenuSelect
            ariaLabel="Base hardware"
            className="h-6 max-w-[220px]"
            value={knownHw ? p.baseHardware : "__custom"}
            onChange={p.onBaseHardware}
            groups={hwGroups}
            loading={!p.presets}
            searchable
          />
        </div>
        <div className="flex items-center gap-1.5">
          <span className="text-ink-subtle">Workload:</span>
          <MenuSelect
            ariaLabel="Model"
            className="h-6 max-w-[180px]"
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
