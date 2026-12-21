import { parse as parseYaml } from "yaml";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as api from "./api";
import type {
  Assumption, BranchAlt, CompileResponse, EvaluateResponse, ExtractResponse, FeasibilityFix, FrontierPoint, FrontierResponse, Health,
  PresetsResponse, Settings, StarterScene, SweepResponse, UnmodeledConstraint,
} from "./types";
import type { Override } from "./config";
import { applyOverrides, decodeShare, encodeShare, readPath, setPath } from "./config";
import { copyText, useLocalStorage } from "./util";
import { PromptBar, TopBar } from "./components/TopBar";
import { FrontierView } from "./components/FrontierView";
import { ControlsCard } from "./components/LeftRail";
import { MetricsStrip } from "./components/Kpis";
import { BranchStrip, ErrorBanner, RefusalBanner, UnmodeledBanner } from "./components/Banners";
import { PrimaryStage, type StageTab } from "./components/PrimaryStage";
import { AttachModal } from "./components/AttachModal";
import { Button, UiDialog } from "./components/ui/primitives";

interface Baseline { yaml: string; result: EvaluateResponse }
type SweepSpec = { param: string; values: Array<number | string> } | null;

const DEFAULT_SETTINGS: Settings = { provider: "auto", apiKey: "", model: "", theme: "light" };

function sweepValuesFor(a: Assumption): Array<number | string> {
  if (a.options?.length) return a.options.filter((o): o is number | string => typeof o !== "boolean");
  const v = typeof a.value === "number" ? a.value : Number(a.value);
  if (!Number.isFinite(v) || v === 0) return [];
  if (a.min != null && a.max != null) {
    const n = 7;
    return Array.from({ length: n }, (_, i) => +(a.min! + ((a.max! - a.min!) * i) / (n - 1)).toPrecision(4));
  }
  const ints = Number.isInteger(v) && Math.abs(v) >= 1;
  return [0.25, 0.5, 0.75, 1, 1.5, 2, 4].map((f) => (ints ? Math.max(1, Math.round(v * f)) : +(v * f).toPrecision(4)))
    .filter((x, i, arr) => arr.indexOf(x) === i);
}

function mergePatch(yaml: string, patch: Record<string, unknown> | undefined): string {
  let y = yaml;
  for (const [k, v] of Object.entries(patch ?? {})) y = setPath(y, k, v);
  return y;
}

export function App() {
  const [settings, setSettings] = useLocalStorage<Settings>("vlsr.settings", DEFAULT_SETTINGS);
  useEffect(() => { document.documentElement.dataset.theme = settings.theme; }, [settings.theme]);

  const [health, setHealth] = useState<Health | null>(null);
  const [presets, setPresets] = useState<PresetsResponse | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);

  const [baseYaml, setBaseYaml] = useState("");
  const [fieldOrigins, setFieldOrigins] = useState<Record<string, string>>({});
  const [overrides, setOverrides] = useState<Override[]>([]);
  const [, setActiveScene] = useState<string | null>(null);

  const [result, setResult] = useState<EvaluateResponse | null>(null);
  const [evalError, setEvalError] = useState<string | null>(null);
  const [evaluating, setEvaluating] = useState(false);
  const [evalNonce, setEvalNonce] = useState(0);

  const [prompt, setPrompt] = useState("");
  const [compiling, setCompiling] = useState(false);
  const [compileInfo, setCompileInfo] = useState<CompileResponse | null>(null);
  const [branches, setBranches] = useState<BranchAlt[]>([]);

  const [baseline, setBaseline] = useState<Baseline | null>(null);

  const [sweepSpec, setSweepSpec] = useState<SweepSpec>(null);
  const [sweepRes, setSweepRes] = useState<SweepResponse | null>(null);
  const [sweepLoading, setSweepLoading] = useState(false);
  const [sweepError, setSweepError] = useState<string | null>(null);
  const [stageTab, setStageTab] = useState<StageTab>("sweep");
  const [view, setView] = useState<"compare" | "single">("compare");
  const [fModel, setFModel] = useState("qwen3_8b");
  const [fPhase, setFPhase] = useState("decode");
  const [fContext, setFContext] = useState(4096);
  const [frontierData, setFrontierData] = useState<FrontierResponse | null>(null);
  const [frontierLoading, setFrontierLoading] = useState(false);
  const [frontierError, setFrontierError] = useState<string | null>(null);
  const [customChip, setCustomChip] = useState<{ name: string; yaml: string } | null>(null);

  useEffect(() => {
    let alive = true;
    setFrontierLoading(true);
    setFrontierError(null);
    api.frontier({
      model: fModel,
      phase: fPhase,
      context: fContext,
      tp: 4,
      batches: [1, 4, 16, 64],
      custom_chip_name: customChip?.name ?? null,
      custom_chip_yaml: customChip?.yaml ?? null,
    }).then((res) => {
      if (alive) { setFrontierData(res); setFrontierLoading(false); }
    }).catch((err) => {
      if (alive) { setFrontierError((err as Error).message); setFrontierLoading(false); }
    });
    return () => { alive = false; };
  }, [fModel, fPhase, fContext, customChip]);

  const inspectFrontierChip = (pt: FrontierPoint) => {
    setBaseYaml(pt.config_yaml);
    setOverrides([]);
    setSweepSpec({ param: "workload.batch", values: [1, 2, 4, 8, 16, 32, 64] });
    setStageTab(pt.feasible ? "bottleneck" : "yaml");
    setView("single");
  };

  const [segment, setSegment] = useState<string | null>(null);
  const applyLayout = (hero: string) => {
    const map: Record<string, StageTab> = {
      sweep: "sweep", step: "bottleneck", binding: "bottleneck", energy: "energy",
      roofline: "sweep", floorplan: "floorplan", memory: "memory",
      provenance: "provenance", extraction: "extraction", yaml: "yaml",
    };
    setStageTab(map[hero] ?? "sweep");
  };

  const [attachOpen, setAttachOpen] = useState(false);
  const [configOpen, setConfigOpen] = useState(false);
  const [configDraft, setConfigDraft] = useState("");
  const [extracting, setExtracting] = useState(false);
  const [extractError, setExtractError] = useState<string | null>(null);
  const [extraction, setExtraction] = useState<ExtractResponse | null>(null);

  const [verifying, setVerifying] = useState<{ message: string; progress: number } | null>(null);
  const [verifyNote, setVerifyNote] = useState<string | null>(null);

  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const toastTimer = useRef<number>();
  const toast = useCallback((s: string) => {
    setToastMsg(s);
    window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToastMsg(null), 2200);
  }, []);

  const promptRef = useRef<HTMLInputElement>(null);

  const effectiveYaml = useMemo(() => {
    try { return applyOverrides(baseYaml, overrides); } catch { return baseYaml; }
  }, [baseYaml, overrides]);

  const origins = useMemo(() => {
    const o: Record<string, string> = { ...fieldOrigins };
    for (const ov of overrides) o[ov.origin === "asserted" ? `asserted.${ov.path}` : ov.path] = ov.origin;
    for (const ov of overrides) if (ov.origin === "asserted") o[ov.path] = "asserted";
    return o;
  }, [fieldOrigins, overrides]);

  // ---------- scene loading ----------
  const loadScene = useCallback((s: StarterScene) => {
    setActiveScene(s.id);
    setView("single");
    setBaseYaml(s.config_yaml);
    setFieldOrigins({ "hardware.extends": "preset" });
    setOverrides([]);
    setPrompt(s.prompt);
    setCompileInfo(null);
    setBranches([]);
    setSegment(null);
    const low = `${s.title} ${s.prompt}`.toLowerCase();
    if (low.includes("pipelin") || low.includes("gemmini") || low.includes("bottleneck")) {
      applyLayout("binding");
    } else if (low.includes("prefetch") || low.includes("speculat") || low.includes("energy")) {
      applyLayout("sweep");
    } else if (low.includes("floorplan") || low.includes("sram")) {
      applyLayout("sweep");
    } else {
      applyLayout("sweep");
    }
    if (s.sweep_param && s.sweep_values?.length) {
      setSweepSpec({ param: s.sweep_param, values: s.sweep_values });
      setStageTab("sweep");
    } else {
      setSweepSpec(null);
      setStageTab("bottleneck");
    }
  }, []);

  // ---------- boot ----------
  useEffect(() => {
    let cancelled = false;
    api.getHealth().then((h) => !cancelled && setHealth(h)).catch(() => undefined);
    api.getPresets()
      .then((p) => {
        if (cancelled) return;
        setPresets(p);
        const shared = decodeShare(new URLSearchParams(window.location.search).get("cfg"));
        if (shared) {
          setBaseYaml(shared.base);
          setOverrides(shared.overrides);
          setFieldOrigins(shared.origins);
          if (shared.prompt) setPrompt(shared.prompt);
          if (shared.sweep) { setSweepSpec(shared.sweep); setStageTab("sweep"); }
        } else if (p.starter_scenes[0]) {
          loadScene(p.starter_scenes[0]);
        } else {
          setBootError("The server returned no starter scenes. Describe a design in the prompt bar to begin.");
        }
      })
      .catch((e: Error) => !cancelled && setBootError(`Can't reach the workbench server (${e.message}). Start it with: vlsr ui`));
    return () => { cancelled = true; };
  }, [loadScene]);

  // ---------- evaluate on every config change ----------
  useEffect(() => {
    if (!effectiveYaml.trim()) return;
    const ctl = new AbortController();
    const t = window.setTimeout(() => {
      setEvaluating(true);
      api.evaluate(effectiveYaml, origins, ctl.signal)
        .then((r) => {
          if (r.ok === false && r.error) { setEvalError(r.error); return; }
          setResult(r);
          setEvalError(null);
          setVerifyNote(null);
        })
        .catch((e: Error) => { if (e.name !== "AbortError") setEvalError(e.message); })
        .finally(() => { if (!ctl.signal.aborted) setEvaluating(false); });
    }, 160);
    return () => { ctl.abort(); window.clearTimeout(t); };
  }, [effectiveYaml, origins, evalNonce]);

  // ---------- sweep ----------
  useEffect(() => {
    if (!sweepSpec || !effectiveYaml.trim() || !sweepSpec.values.length) { setSweepRes(null); return; }
    const ctl = new AbortController();
    const t = window.setTimeout(() => {
      setSweepLoading(true);
      setSweepError(null);
      api.sweep(effectiveYaml, sweepSpec.param, sweepSpec.values, baseline?.yaml ?? null, ctl.signal)
        .then((r) => { if (r.ok === false) setSweepError(r.error ?? "Sweep failed"); else setSweepRes(r); })
        .catch((e: Error) => { if (e.name !== "AbortError") setSweepError(e.message); })
        .finally(() => { if (!ctl.signal.aborted) setSweepLoading(false); });
    }, 250);
    return () => { ctl.abort(); window.clearTimeout(t); };
  }, [sweepSpec, effectiveYaml, baseline]);

  // ---------- keyboard ----------
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      const tgt = e.target as HTMLElement;
      const typing = /input|textarea|select/i.test(tgt.tagName);
      if ((e.key === "/" && !typing) || (e.key === "k" && (e.metaKey || e.ctrlKey))) {
        e.preventDefault();
        promptRef.current?.focus();
        promptRef.current?.select();
      }
    };
    document.addEventListener("keydown", k);
    return () => document.removeEventListener("keydown", k);
  }, []);

  // ---------- actions ----------
  const setOverride = useCallback((path: string, value: unknown, origin: Override["origin"] = "clicked", source?: string) => {
    setOverrides((prev) => {
      const rest = prev.filter((o) => !(o.path === path && (o.origin === "asserted") === (origin === "asserted")));
      if (origin !== "asserted") {
        const baseVal = readPath(baseYaml, path);
        if (baseVal !== undefined && JSON.stringify(baseVal) === JSON.stringify(value)) return rest;
      }
      return [...rest, { path, value, origin, source }];
    });
  }, [baseYaml]);

  const removeOverride = (path: string, origin: Override["origin"]) =>
    setOverrides((prev) => prev.filter((o) => !(o.path === path && o.origin === origin)));

  const runPrompt = async (text = prompt) => {
    const q = text.trim();
    if (!q) return;
    setCompiling(true);
    try {
      const r = await api.compilePrompt(q, effectiveYaml, settings.provider, settings.apiKey || null, settings.model || null);
      if (r.ok === false) { toast(r.error ?? "Couldn't compile that prompt"); return; }
      setCompileInfo(r);
      setBaseYaml(r.config_yaml);
      setOverrides([]);
      setFieldOrigins(r.field_origins ?? {});
      setBranches(r.branch_alternatives ?? []);
      setActiveScene(null);
      setSegment(null);
      if (r.sweep_spec?.param && r.sweep_spec.values?.length) {
        setSweepSpec(r.sweep_spec);
        setStageTab("sweep");
      } else if (r.view_intent === "evaluate") {
        setSweepSpec(null);
        setStageTab((v) => (v === "sweep" ? "bottleneck" : v));
      }
    } catch (e) {
      toast(`Prompt failed: ${(e as Error).message}`);
    } finally {
      setCompiling(false);
    }
  };

  const switchBranch = (a: BranchAlt) => {
    setBaseYaml((y) => mergePatch(y, a.patch));
    setFieldOrigins((o) => ({ ...o, ...Object.fromEntries(Object.keys(a.patch ?? {}).map((k) => [k, "clicked"])) }));
    setBranches((bs) => bs.map((b) => ({ ...b, active: b.id === a.id })));
  };

  const applyFix = (f: FeasibilityFix | string | { label: string; patch?: Record<string, unknown>; prompt?: string }) => {
    if (typeof f === "string") { setPrompt(f); void runPrompt(f); return; }
    if (f.patch && Object.keys(f.patch).length) {
      for (const [k, v] of Object.entries(f.patch)) setOverride(k, v, "clicked");
      toast(`Applied: ${f.label}`);
    } else if ("prompt" in f && f.prompt) {
      setPrompt(f.prompt);
      void runPrompt(f.prompt);
    } else {
      setPrompt(f.label);
      void runPrompt(f.label);
    }
  };

  const togglePin = () => {
    if (baseline) { setBaseline(null); toast("Baseline unpinned"); return; }
    if (!result) return;
    setBaseline({ yaml: effectiveYaml, result });
    toast("Pinned as baseline A — changes now show deltas");
  };

  const share = async () => {
    const cfg = encodeShare({ base: baseYaml, overrides, origins: fieldOrigins, prompt, sweep: sweepSpec });
    const url = new URL(window.location.href);
    url.search = "";
    url.searchParams.set("cfg", cfg);
    window.history.replaceState(null, "", url.toString());
    toast((await copyText(url.toString())) ? "Link copied" : "Couldn't copy the link");
  };

  const copyCli = async () => {
    const cmd = result?.cli_command ?? "vlsr design config.yaml";
    const text = `cat > config.yaml <<'YAML'\n${effectiveYaml.trimEnd()}\nYAML\n${cmd}\n`;
    toast((await copyText(text)) ? "CLI command copied (writes config.yaml, then runs it)" : "Copy failed");
  };

  const runVerify = async () => {
    setVerifying({ message: "Starting HotSpot thermal solve…", progress: 0.05 });
    setVerifyNote(null);
    try {
      await api.verify(effectiveYaml, "hotspot", (ev) => {
        if (ev.stage === "done") {
          if (ev.result) setResult(ev.result);
          setVerifyNote(ev.ok === false ? (ev.message ?? "Verification failed") : "Verified with HotSpot");
          setVerifying(null);
        } else if (ev.stage === "unavailable" || ev.stage === "error") {
          setVerifyNote(ev.message ?? "HotSpot unavailable");
          setVerifying(null);
        } else {
          setVerifying({ message: ev.message ?? ev.stage, progress: ev.progress ?? 0.3 });
        }
      });
    } catch (e) {
      setVerifyNote(`Verification failed: ${(e as Error).message}`);
    } finally {
      setVerifying(null);
    }
  };

  const doExtract = async (args: { file: File | null; text: string; kind: string }) => {
    setExtracting(true);
    setExtractError(null);
    try {
      const r = await api.extractDoc({ ...args, apiKey: settings.apiKey || undefined, provider: settings.provider });
      if (r.ok === false) { setExtractError(r.error ?? "Extraction failed"); return; }
      setExtraction(r);
      setAttachOpen(false);
      
      setStageTab("extraction");
      applyLayout("extraction");
    } catch (e) {
      setExtractError((e as Error).message);
    } finally {
      setExtracting(false);
    }
  };

  const savePreset = async (name: string, kind: string, yaml: string) => {
    try {
      const r = await api.saveLocalPreset({ name, kind, yaml });
      if (r.ok === false) { toast(r.error ?? "Save failed"); return; }
      const p = await api.getPresets();
      setPresets(p);
      if (kind === "hardware") {
        const id = r.id ?? name;
        setBaseYaml((y) => setPath(y, "hardware.extends", id));
        setFieldOrigins((o) => ({ ...o, "hardware.extends": "clicked" }));
      }
      toast(`Saved preset ${name}`);
    } catch (e) {
      toast(`Save failed: ${(e as Error).message}`);
    }
  };

  const tryHardware = (yaml: string) => {
    try {
      const hw = parseYaml(yaml);
      if (!hw || typeof hw !== "object") throw new Error("extracted YAML is not a mapping");
      setBaseYaml((y) => setPath(y, "hardware", hw));
      setFieldOrigins((o) => ({ ...o, hardware: "explicit" }));
      toast("Extracted hardware loaded as the base");
    } catch (e) {
      toast(`Couldn't load it: ${(e as Error).message}`);
    }
  };

  const onBaseHardware = (id: string) => {
    if (id === "__custom") return;
    setBaseYaml((y) => setPath(y, "hardware.extends", id));
    setFieldOrigins((o) => ({ ...o, "hardware.extends": "clicked" }));
    setOverrides((prev) => prev.filter((o) => o.path !== "hardware.extends"));
    setBranches((bs) => bs.map((b) => ({ ...b, active: b.patch?.["hardware.extends"] === id })));
  };

  const onBaseModel = (id: string) => {
    if (id === "__custom") return;
    const m = presets?.models.find((x) => x.id === id);
    const cur = readPath(baseYaml, "workload.model");
    const value = typeof cur === "string" && presets?.models.some((x) => x.path === cur) && m?.path ? m.path : id;
    setOverride("workload.model", value, "clicked");
  };

  const highlight = useMemo(() => {
    if (!segment) return null;
    const seg = result?.binding_chain?.find((c) => c.id === segment);
    return seg ? new Set(seg.related_knobs ?? []) : null;
  }, [segment, result]);


  const baseHw = String(readPath(effectiveYaml, "hardware.extends") ?? "");
  const baseModel = String(readPath(effectiveYaml, "workload.model") ?? "");
  const unmodeled: Array<UnmodeledConstraint | string> = compileInfo?.unmodeled_constraints ?? [];
  const busy = evaluating;

  return (
    <div className="min-h-screen bg-canvas text-ink">
      <TopBar
                health={health}
        onAttach={() => setAttachOpen(true)}
        pinned={!!baseline}
        onPin={togglePin}
        onShare={share}
        onCopyCli={copyCli}
        onOpenConfig={() => { setConfigDraft(effectiveYaml); setConfigOpen(true); }}
        settings={settings}
        setSettings={setSettings}
      />

      <main className="mx-auto flex max-w-[1280px] flex-col gap-6 px-6 pt-3 pb-16">
        <PromptBar
          prompt={prompt}
          setPrompt={setPrompt}
          onSubmit={() => void runPrompt()}
          compiling={compiling}
          busy={busy}
          promptRef={promptRef}
          presets={presets}
          baseHardware={baseHw}
          baseModel={baseModel}
          onBaseHardware={(id) => { onBaseHardware(id); setView("single"); }}
          onBaseModel={(id) => { onBaseModel(id); setFModel(id); }}
          view={view}
          onChangeView={setView}
          showSelectors={view === "single"}
        />

        {bootError && <ErrorBanner message={bootError} onRetry={() => window.location.reload()} />}

        {view === "compare" && (
          <FrontierView
            data={frontierData}
            loading={frontierLoading}
            error={frontierError}
            models={presets?.models ?? []}
            model={fModel}
            phase={fPhase}
            context={fContext}
            onChangeModel={setFModel}
            onChangePhase={setFPhase}
            onChangeContext={setFContext}
            onInspectChip={inspectFrontierChip}
            customChipName={customChip?.name ?? null}
            onClearCustom={() => setCustomChip(null)}
          />
        )}


        {view === "single" && (
          <>
            {(frontierData?.series?.length ?? 0) > 0 && (
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="mr-1 font-mono text-[10px] font-bold uppercase tracking-wider text-ink-subtle">
                  Compared set:
                </span>
                {frontierData!.series.map((s) => {
                  const pt = s.points.find((x) => x.feasible) ?? s.points[0];
                  const active = baseHw === s.id || baseYaml.includes(s.id);
                  return (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => pt && inspectFrontierChip(pt)}
                      className={`rounded-lg border-[1.5px] px-2.5 py-1 font-mono text-[10.5px] font-semibold uppercase tracking-wide transition ${
                        active
                          ? "border-ink bg-rust text-[#FAF7F2] shadow-[1.5px_1.5px_0_#1F1A17]"
                          : "border-ink bg-surface text-ink shadow-[1.5px_1.5px_0_#E4DACB] hover:border-rust hover:text-rust"
                      }`}
                    >
                      {s.short}
                    </button>
                  );
                })}
              </div>
            )}
            <BranchStrip alts={branches} onSwitch={switchBranch} />
            {result && result.feasible === false && (
              <RefusalBanner
                reason={result.refusal_reason ?? "This configuration cannot be built as specified."}
                fixes={result.feasibility_fixes ?? []}
                onFix={applyFix}
              />
            )}
            <UnmodeledBanner items={unmodeled} onFix={applyFix} />
            {evalError && <ErrorBanner message={evalError} onRetry={() => setEvalNonce((n) => n + 1)} />}

            <div className="flex flex-col gap-6 transition-opacity duration-150" style={{ opacity: evaluating && result ? 0.65 : 1 }}>
              <MetricsStrip
                h={result?.headline}
                base={baseline?.result.headline ?? null}
                onVerify={() => { setStageTab("thermal"); if (health?.backends?.hotspot) void runVerify(); }}
                verifying={!!verifying}
                verifyNote={verifying?.message ?? verifyNote}
              />

              <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-[minmax(0,1.7fr)_minmax(310px,1fr)]">
                <PrimaryStage
                  tab={stageTab}
                  setTab={setStageTab}
                  result={result}
                  sweep={sweepRes}
                  sweepLoading={sweepLoading}
                  sweepError={sweepError}
                  selectedSegment={segment}
                  onSelectSegment={setSegment}
                  effectiveYaml={effectiveYaml}
                  onApplyYaml={(y) => { setBaseYaml(y); setOverrides([]); toast("Applied"); }}
                  onAssert={(path, v, src) => setOverride(path, v, "asserted", src)}
                  extraction={extraction}
                  onAttach={() => setAttachOpen(true)}
                  onSavePreset={savePreset}
                  onTryHardware={tryHardware}
                  hosted={!!health?.hosted}
                  hotspotAvailable={!!health?.backends?.hotspot}
                  verifying={!!verifying}
                  verifyNote={verifying?.message ?? verifyNote}
                  onVerify={() => void runVerify()}
                  toast={toast}
                />

                <ControlsCard
                  overrides={overrides}
                  onRemoveOverride={removeOverride}
                  onClearOverrides={() => setOverrides([])}
                  assumptions={result?.assumptions_card ?? []}
                  provenance={result?.provenance ?? []}
                  fieldOrigins={fieldOrigins}
                  highlight={highlight}
                  onEdit={(path, v) => setOverride(path, v, "clicked")}
                  onSweep={(a) => {
                    const values = sweepValuesFor(a);
                    if (!values.length) { toast(`No sweep range for ${a.label}`); return; }
                    setSweepSpec({ param: a.path, values });
                    setStageTab("sweep");
                  }}
                  onAssert={(path, v, src) => { setOverride(path, v, "asserted", src); toast(`Asserted ${path}`); }}
                  sweepParam={sweepSpec?.param ?? null}
                />
              </div>
            </div>
          </>
        )}
      </main>

      {attachOpen && <AttachModal onClose={() => setAttachOpen(false)} onSubmit={doExtract} busy={extracting} error={extractError} />}
      {configOpen && (
        <UiDialog open onOpenChange={setConfigOpen} title="Configuration" description="Edit or copy the underlying system & workload specification">
          <div className="flex flex-col gap-3">
            <textarea
              rows={12}
              value={configDraft}
              onChange={(e) => setConfigDraft(e.target.value)}
              spellCheck={false}
              className="w-full rounded-xl border border-border bg-surface-soft p-3.5 font-mono text-xs leading-relaxed text-ink outline-none focus:border-rust focus:bg-surface"
            />
            <div className="flex justify-end gap-2">
              <Button size="sm" variant="ghost" onClick={() => void copyText(configDraft).then(() => toast("Copied"))}>Copy</Button>
              <Button size="sm" variant="primary" onClick={() => { setBaseYaml(configDraft); setOverrides([]); setConfigOpen(false); toast("Applied"); }}>Apply</Button>
            </div>
          </div>
        </UiDialog>
      )}
      {toastMsg && (
        <div className="fixed bottom-6 left-1/2 z-50 -translate-x-1/2 rounded-full bg-ink px-4 py-2 text-xs font-medium text-canvas shadow-lg" role="status">
          {toastMsg}
        </div>
      )}
    </div>
  );
}
