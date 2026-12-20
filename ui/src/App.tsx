import { parse as parseYaml } from "yaml";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as api from "./api";
import type {
  Assumption, BranchAlt, CompileResponse, EvaluateResponse, ExtractResponse, FeasibilityFix, Health,
  PresetsResponse, Settings, StarterScene, SweepResponse, UnmodeledConstraint,
} from "./types";
import type { Override } from "./config";
import { applyOverrides, decodeShare, encodeShare, readPath, setPath } from "./config";
import { copyText, useLocalStorage } from "./util";
import { HeroCard, TopBar } from "./components/TopBar";
import { LeftRail } from "./components/LeftRail";
import { KpiStrip } from "./components/Kpis";
import { BindingChain } from "./components/BindingChain";
import { BranchStrip, ErrorBanner, RefusalBanner, UnmodeledBanner } from "./components/Banners";
import { ChartPanel, type ChartView } from "./components/Charts";
import { Drawer, type DrawerTab } from "./components/Drawer";
import { AttachModal } from "./components/AttachModal";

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
  const [activeScene, setActiveScene] = useState<string | null>(null);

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
  const [chartView, setChartView] = useState<ChartView>("step");

  const [segment, setSegment] = useState<string | null>(null);
  const [_drawerOpen, setDrawerOpen] = useState(true);
  const [_drawerTab, setDrawerTab] = useState<DrawerTab>("floorplan");
  const [heroWidget, setHeroWidget] = useState<string>("sweep");
  const [activeWidgets, setActiveWidgets] = useState<string[]>(["sweep", "kpis", "assumptions"]);

  const toggleWidget = (id: string) => {
    setActiveWidgets((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
    if (["floorplan", "memory", "provenance", "extraction", "yaml"].includes(id)) {
      setDrawerTab(id as DrawerTab);
    }
    if (["sweep", "step", "energy", "roofline"].includes(id)) {
      setChartView(id as ChartView);
    }
  };

  const applyLayout = (hero: string, widgets: string[]) => {
    setHeroWidget(hero);
    setActiveWidgets(widgets);
    if (["sweep", "step", "energy", "roofline"].includes(hero)) setChartView(hero as ChartView);
    if (["floorplan", "memory", "provenance", "extraction", "yaml"].includes(hero)) setDrawerTab(hero as DrawerTab);
  };

  const [attachOpen, setAttachOpen] = useState(false);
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
    setBaseYaml(s.config_yaml);
    setFieldOrigins({ "hardware.extends": "preset" });
    setOverrides([]);
    setPrompt(s.prompt);
    setCompileInfo(null);
    setBranches([]);
    setSegment(null);
    const low = `${s.title} ${s.prompt}`.toLowerCase();
    if (low.includes("pipelin") || low.includes("gemmini") || low.includes("bottleneck")) {
      applyLayout("binding", ["binding", "assumptions", "kpis", "sweep"]);
    } else if (low.includes("prefetch") || low.includes("speculat") || low.includes("energy")) {
      applyLayout("sweep", ["sweep", "kpis", "assumptions"]);
    } else if (low.includes("floorplan") || low.includes("sram")) {
      applyLayout("sweep", ["sweep", "floorplan", "assumptions"]);
    } else {
      applyLayout("sweep", ["sweep", "kpis", "assumptions"]);
    }
    if (s.sweep_param && s.sweep_values?.length) {
      setSweepSpec({ param: s.sweep_param, values: s.sweep_values });
      setChartView("sweep");
    } else {
      setSweepSpec(null);
      setChartView("step");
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
          if (shared.sweep) { setSweepSpec(shared.sweep); setChartView("sweep"); }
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
        setChartView("sweep");
      } else if (r.view_intent === "evaluate") {
        setSweepSpec(null);
        setChartView((v) => (v === "sweep" ? "step" : v));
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
      setDrawerOpen(true);
      setDrawerTab("extraction");
      applyLayout("extraction", ["extraction", "kpis", "assumptions"]);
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

  const assumptionPaths = useMemo(() => new Set((result?.assumptions_card ?? []).map((a) => a.path)), [result]);
  const highlight = useMemo(() => {
    if (!segment) return null;
    const seg = result?.binding_chain?.find((c) => c.id === segment);
    return seg ? new Set(seg.related_knobs ?? []) : null;
  }, [segment, result]);

  const focusAssumption = (path: string) => {
    const el = document.getElementById(`asm-${path}`);
    el?.scrollIntoView({ behavior: "smooth", block: "center" });
  };

  const baseHw = String(readPath(effectiveYaml, "hardware.extends") ?? "");
  const baseModel = String(readPath(effectiveYaml, "workload.model") ?? "");
  const unmodeled: Array<UnmodeledConstraint | string> = compileInfo?.unmodeled_constraints ?? [];
  const busy = evaluating;

  const topLeg = result?.binding_chain?.[0];
  const hwName = presets?.hardware_presets.find((x) => x.id === baseHw)?.name ?? baseHw;
  const modelName = presets?.models.find((m) => m.id === baseModel || m.path === baseModel)?.name ?? baseModel;

  const DOCK_ITEMS: Array<{ id: string; label: string }> = [
    { id: "sweep", label: "Sweep & Charts" },
    { id: "binding", label: "Bottleneck" },
    { id: "kpis", label: "Metrics" },
    { id: "assumptions", label: "Key Knobs" },
    { id: "floorplan", label: "Floorplan" },
    { id: "memory", label: "Memory" },
    { id: "provenance", label: "Provenance" },
    { id: "extraction", label: "Spec Review" },
    { id: "yaml", label: "YAML" },
  ];

  const renderWidget = (id: string, isHero = false) => {
    const cls = "animate-widget";
    if (id === "kpis") {
      return (
        <div key="kpis" className={cls}>
          <KpiStrip
            h={result?.headline}
            base={baseline?.result.headline ?? null}
            onVerify={runVerify}
            verifying={!!verifying}
            verifyNote={verifying?.message ?? verifyNote}
            hotspotAvailable={health?.backends?.hotspot}
          />
        </div>
      );
    }
    if (id === "binding") {
      return (
        <div key="binding" className={cls}>
          <BindingChain
            hero={isHero}
            chain={result?.binding_chain ?? []}
            selected={segment}
            onSelect={setSegment}
            assumptionPaths={assumptionPaths}
            readValue={(path) => readPath(result?.resolved_yaml || effectiveYaml, path)}
            onSetKnob={(path, v) => setOverride(path, v, "clicked")}
            onFocusAssumption={focusAssumption}
          />
        </div>
      );
    }
    if (id === "sweep" || id === "step" || id === "energy" || id === "roofline") {
      return (
        <div key="charts" className={cls}>
          <ChartPanel
            hero={isHero}
            view={chartView}
            setView={setChartView}
            result={result}
            baseline={baseline?.result ?? null}
            sweep={sweepRes}
            sweepLoading={sweepLoading}
            sweepError={sweepError}
            sweepParam={sweepSpec?.param ?? null}
            onClearSweep={() => { setSweepSpec(null); setSweepRes(null); setChartView("step"); }}
            onSelectSegment={(sid) => setSegment((cur) => (cur === sid ? null : sid))}
          />
        </div>
      );
    }
    if (id === "assumptions") {
      return (
        <div key="assumptions" className={cls}>
          <LeftRail
            presets={presets}
            baseHardware={baseHw}
            baseModel={baseModel}
            onBaseHardware={onBaseHardware}
            onBaseModel={onBaseModel}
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
              setChartView("sweep");
              if (!activeWidgets.includes("sweep")) setActiveWidgets((w) => ["sweep", ...w]);
              setHeroWidget("sweep");
            }}
            onAssert={(path, v, src) => { setOverride(path, v, "asserted", src); toast(`Asserted ${path}`); }}
            sweepParam={sweepSpec?.param ?? null}
          />
        </div>
      );
    }
    if (["floorplan", "memory", "provenance", "extraction", "yaml"].includes(id)) {
      return (
        <div key={`inspector-${id}`} className={cls}>
          <Drawer
            hero={isHero}
            open={true}
            setOpen={setDrawerOpen}
            tab={id as DrawerTab}
            setTab={(t) => {
              setDrawerTab(t);
              if (!activeWidgets.includes(t)) {
                setActiveWidgets((w) => [...w.filter((x) => !["floorplan", "memory", "provenance", "extraction", "yaml"].includes(x)), t]);
              }
            }}
            result={result}
            effectiveYaml={effectiveYaml}
            overrides={overrides}
            onAssert={(path, v, src) => setOverride(path, v, "asserted", src)}
            onApplyYaml={(y) => { setBaseYaml(y); setOverrides([]); toast("Config applied"); }}
            extraction={extraction}
            onAttach={() => setAttachOpen(true)}
            onSavePreset={savePreset}
            onTryHardware={tryHardware}
            hosted={!!health?.hosted}
            toast={toast}
          />
        </div>
      );
    }
    return null;
  };

  const heroKey = ["step", "energy", "roofline"].includes(heroWidget) ? "sweep" : heroWidget;
  const secondaryWidgets = activeWidgets.filter((w) => (["step", "energy", "roofline"].includes(w) ? "sweep" : w) !== heroKey);
  const showKpisTop = secondaryWidgets.includes("kpis") && heroKey !== "kpis";
  const gridWidgets = secondaryWidgets.filter((w) => w !== "kpis");

  return (
    <div className="min-h-screen bg-canvas text-ink">
      <TopBar
        health={health}
        prompt={prompt}
        setPrompt={setPrompt}
        onSubmit={() => void runPrompt()}
        compiling={compiling}
        busy={busy}
        onAttach={() => { setExtractError(null); setAttachOpen(true); }}
        pinned={!!baseline}
        onPin={togglePin}
        onShare={share}
        onCopyCli={copyCli}
        settings={settings}
        setSettings={setSettings}
        promptRef={promptRef}
      />

      <main className="mx-auto flex max-w-[1360px] flex-col gap-5 px-5 pt-6 pb-16 sm:px-7">
        <HeroCard
          prompt={prompt}
          setPrompt={setPrompt}
          onSubmit={() => void runPrompt()}
          compiling={compiling}
          busy={busy}
          promptRef={promptRef}
          presets={presets}
          baseHardware={baseHw}
          baseModel={baseModel}
          onBaseHardware={onBaseHardware}
          onBaseModel={onBaseModel}
          scenes={presets?.starter_scenes ?? []}
          activeScene={activeScene}
          onScene={loadScene}
        />

        {bootError && <ErrorBanner message={bootError} onRetry={() => window.location.reload()} />}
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

        {result?.headline && (
          <div className="animate-widget flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rust-border bg-gradient-to-r from-surface to-surface-tint px-5 py-3.5 text-sm shadow-[0_1px_2px_rgba(31,26,23,0.04)]">
            <div className="leading-relaxed text-ink">
              <strong className="font-semibold text-rust">{modelName}</strong> on <strong className="font-semibold text-ink">{hwName}</strong> hits{" "}
              <strong className="font-semibold text-rust">{result.headline.tokens_per_s?.toFixed(1)} tok/s</strong>
              {result.headline.energy_mj_per_token != null && ` (${Math.round(result.headline.energy_mj_per_token).toLocaleString()} mJ/tok)`}
              {topLeg && <> — bound by <strong className="font-semibold text-ink">{topLeg.label}</strong> ({topLeg.share_pct.toFixed(1)}%)</>}
              {sweepRes?.crossover && <> · knee at <strong className="font-semibold text-rust">{String(sweepRes.crossover.at_value)}</strong></>}.
            </div>
            <span className="rounded-full bg-rust-soft px-2.5 py-0.5 text-[11px] font-semibold tracking-wider text-rust uppercase">
              Focus: {DOCK_ITEMS.find((d) => d.id === heroKey)?.label ?? heroKey}
            </span>
          </div>
        )}

        <div className="flex flex-col gap-5 transition-opacity duration-150" style={{ opacity: evaluating && result ? 0.72 : 1 }}>
          {gridWidgets.includes("assumptions") && heroKey !== "assumptions" ? (
            <div className="grid grid-cols-1 items-start gap-5 lg:grid-cols-[minmax(0,1.65fr)_minmax(320px,1fr)]">
              <div className="flex flex-col gap-5">
                {renderWidget(heroWidget, true)}
                {showKpisTop && renderWidget("kpis")}
                {gridWidgets.filter((w) => w !== "assumptions").map((w) => renderWidget(w))}
              </div>
              {renderWidget("assumptions")}
            </div>
          ) : (
            <>
              {renderWidget(heroWidget, true)}
              {showKpisTop && renderWidget("kpis")}
              {gridWidgets.length > 0 && (
                <div className="grid grid-cols-1 items-start gap-5 lg:grid-cols-2">
                  {gridWidgets.map((w) => renderWidget(w))}
                </div>
              )}
            </>
          )}

          {/* Interactive Widget Dock */}
          <nav className="flex flex-wrap items-center gap-2 rounded-2xl border border-border bg-surface px-4 py-3 shadow-[0_1px_2px_rgba(31,26,23,0.04)]" aria-label="Workspace widgets">
            <span className="mr-1 text-[11px] font-semibold tracking-wider text-ink-subtle uppercase">Widgets</span>
            {DOCK_ITEMS.map((d) => {
              const isOn = activeWidgets.includes(d.id) || (d.id === "sweep" && ["sweep", "step", "energy", "roofline"].includes(heroWidget));
              const isHero = heroKey === d.id;
              return (
                <button
                  key={d.id}
                  type="button"
                  onClick={() => toggleWidget(d.id)}
                  className={
                    isOn
                      ? `inline-flex h-8 items-center gap-1 rounded-full bg-rust px-3 text-xs font-semibold text-white shadow-xs transition hover:bg-rust-hover ${isHero ? "ring-2 ring-rust/30" : ""}`
                      : "inline-flex h-8 items-center gap-1 rounded-full border border-border bg-surface-soft px-3 text-xs font-medium text-ink-muted transition hover:border-rust hover:text-rust"
                  }
                >
                  {isOn ? "✓ " : "+ "}{d.label}
                </button>
              );
            })}
            <div className="flex-1" />
            {result?.elapsed_ms != null && (
              <span className="font-mono text-[11px] text-ink-subtle">{result.elapsed_ms} ms</span>
            )}
          </nav>
        </div>
      </main>

      {attachOpen && <AttachModal onClose={() => setAttachOpen(false)} onSubmit={doExtract} busy={extracting} error={extractError} />}
      {toastMsg && (
        <div className="fixed bottom-6 left-1/2 z-50 -translate-x-1/2 rounded-full bg-ink px-4 py-2 text-xs font-medium text-canvas shadow-lg" role="status">
          {toastMsg}
        </div>
      )}
    </div>
  );
}
