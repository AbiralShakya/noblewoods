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
import { CompareStrip, TopBar } from "./components/TopBar";
import { FrontierView, type CompareLens } from "./components/FrontierView";
import { parseCanvasIntent, type MetricDef, type MetricId } from "./canvasPrompt";
import { ControlsCard } from "./components/LeftRail";
import { MetricsStrip } from "./components/Kpis";
import { BranchStrip, ErrorBanner, RefusalBanner, UnmodeledBanner } from "./components/Banners";
import { PrimaryStage, VALID_STAGE_TABS, type StageTab } from "./components/PrimaryStage";
import { AttachModal } from "./components/AttachModal";
import { PanelRightOpen } from "lucide-react";
import { Button, LinearProgress, ResizeHandle, UiDialog } from "./components/ui/primitives";
import {
  DockWorkspace,
  SecondaryDesignPane,
  focusCompareInLayout,
  initialDockLayout,
  openDesignInLayout,
  type DockGroup,
  type DockLayout,
  type DockTab,
} from "./components/DockWorkspace";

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

/** Opening designs for a server that names none. */
const FALLBACK_CHIPS = ["fabric_hbm", "fabric_direct_dram", "fabric_hbm_hybrid_cache", "fabric_edge", "amd_mi300x"];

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
  const [dockLayout, setDockLayout] = useState<DockLayout>(initialDockLayout);
  const [railWidth, setRailWidth] = useLocalStorage<number>("vlsr.railWidth", 300);
  const [railOpen, setRailOpen] = useLocalStorage<boolean>("vlsr.railOpen", true);
  const activeGroup = dockLayout.groups.find((g) => g.id === dockLayout.activeGroupId) ?? dockLayout.groups[0];
  const activeTab = activeGroup?.tabs.find((t) => t.id === activeGroup.activeTabId) ?? activeGroup?.tabs[0];
  const view: "compare" | "single" = activeTab?.kind === "design" ? "single" : "compare";
  const presetsRef = useRef<PresetsResponse | null>(null);
  presetsRef.current = presets;
  const baseYamlRef = useRef(baseYaml);
  baseYamlRef.current = baseYaml;
  const setView = useCallback((v: "compare" | "single", hwOverride?: { id: string; title?: string; configYaml?: string }) => {
    if (v === "compare") {
      setDockLayout((prev) => focusCompareInLayout(prev));
      return;
    }
    const hwId = hwOverride?.id || String(readPath(baseYamlRef.current, "hardware.extends") ?? "fabric_hbm") || "custom";
    const title = hwOverride?.title
      || presetsRef.current?.hardware_presets.find((h) => h.id === hwId)?.name
      || hwId;
    setDockLayout((prev) =>
      openDesignInLayout(prev, {
        id: `design:${hwId}`,
        kind: "design",
        hwId,
        title,
        configYaml: hwOverride?.configYaml,
      }),
    );
  }, []);
  const [fModel, setFModel] = useState("qwen3_8b");
  const [fPhase, setFPhase] = useState("decode");
  const [fContext, setFContext] = useState(4096);
  const [fChips, setFChips] = useState<string[]>([]);
  const [fLens, setFLens] = useState<CompareLens>("performance");
  const [yMetric, setYMetric] = useState<MetricId>("tok_s_per_w");
  const [pinnedMetrics, setPinnedMetrics] = useState<MetricId[]>([]);
  const [customMetrics, setCustomMetrics] = useState<MetricDef[]>([]);
  const [canvasHistory, setCanvasHistory] = useState<Array<{
    chips: string[];
    model: string;
    phase: string;
    context: number;
    lens: CompareLens;
    yMetric: MetricId;
    pinnedMetrics: MetricId[];
  }>>([]);
  const [frontierData, setFrontierData] = useState<FrontierResponse | null>(null);
  const [frontierLoading, setFrontierLoading] = useState(true);     // until the presets name the opening designs
  const [frontierError, setFrontierError] = useState<string | null>(null);
  const [customChip, setCustomChip] = useState<{ name: string; yaml: string } | null>(null);

  // The server picks the opening designs: the nw45 reference chips where its engine can evaluate them.
  const defaultChips = useMemo(() => presets?.default_compare_chips ?? FALLBACK_CHIPS, [presets]);

  const pushCanvasSnapshot = useCallback(() => {
    setCanvasHistory((h) => [
      ...h.slice(-14),
      { chips: fChips, model: fModel, phase: fPhase, context: fContext, lens: fLens, yMetric, pinnedMetrics },
    ]);
  }, [fChips, fModel, fPhase, fContext, fLens, yMetric, pinnedMetrics]);
  // Latest snapshot callback for long-lived listeners (the SSE stream) without re-subscribing on every canvas change.
  const pushCanvasSnapshotRef = useRef(pushCanvasSnapshot);
  pushCanvasSnapshotRef.current = pushCanvasSnapshot;

  // ---------- live MCP → UI bridge (one persistent SSE connection) ----------
  useEffect(() => {
    if (typeof EventSource === "undefined") return;
    const es = new EventSource("/api/ui/events");
    es.addEventListener("ui_command", (e) => {
      let cmd: Record<string, unknown>;
      try { cmd = JSON.parse((e as MessageEvent<string>).data); } catch { return; }
      const action = cmd.action as string;
      if (action === "inspect") {
        if (typeof cmd.config_yaml === "string") {
          setBaseYaml(cmd.config_yaml);
          setOverrides([]);
          setFieldOrigins({});
          setView("single");
          setEvalError(null);
        }
        if (typeof cmd.stage_tab === "string" && (VALID_STAGE_TABS as string[]).includes(cmd.stage_tab)) {
          setStageTab(cmd.stage_tab as StageTab);
        }
        const sw = cmd.sweep as { param?: string; values?: unknown[] } | undefined;
        if (sw?.param && Array.isArray(sw.values) && sw.values.length) {
          setSweepSpec({ param: sw.param, values: sw.values as Array<number | string> });
        }
      } else if (action === "compare") {
        pushCanvasSnapshotRef.current();
        setView("compare");
        const chips = cmd.chips as string[] | undefined;
        if (Array.isArray(chips) && chips.length) setFChips(chips);
        if (typeof cmd.model === "string") setFModel(cmd.model);
        if (typeof cmd.phase === "string") setFPhase(cmd.phase);
        if (typeof cmd.context === "number") setFContext(cmd.context);
        const lens = cmd.lens as string | undefined;
        if (lens === "performance" || lens === "area" || lens === "power_thermal" || lens === "memory") setFLens(lens);
        else if (lens === "power" || lens === "thermal") setFLens("power_thermal");
        if (typeof cmd.y_metric === "string") setYMetric(cmd.y_metric as MetricId);
        const cc = cmd.custom_chip as { name?: string; yaml?: string } | null | undefined;
        if (cc?.name && cc?.yaml) setCustomChip({ name: cc.name, yaml: cc.yaml });
        else if (cmd.custom_chip === null) setCustomChip(null);
      }
    });
    return () => { es.close(); };
    // One persistent SSE connection for the app's lifetime: handlers read live state via refs / stable setters.
  }, []);

  const undoCanvas = useCallback(() => {
    setCanvasHistory((h) => {
      if (!h.length) return h;
      const prev = h[h.length - 1];
      setFChips(prev.chips);
      setFModel(prev.model);
      setFPhase(prev.phase);
      setFContext(prev.context);
      setFLens(prev.lens);
      setYMetric(prev.yMetric);
      setPinnedMetrics(prev.pinnedMetrics);
      return h.slice(0, -1);
    });
  }, []);

  const resetCanvas = useCallback(() => {
    pushCanvasSnapshot();
    setFChips(defaultChips);
    setFModel("qwen3_8b");
    setFPhase("decode");
    setFContext(4096);
    setFLens("performance");
    setYMetric("tok_s_per_w");
    setPinnedMetrics([]);
    setCustomMetrics([]);
    setCustomChip(null);
  }, [pushCanvasSnapshot, defaultChips]);

  const isCanvasModified =
    fChips.join(",") !== defaultChips.join(",") ||
    fModel !== "qwen3_8b" ||
    fPhase !== "decode" ||
    fContext !== 4096 ||
    pinnedMetrics.length > 0 ||
    yMetric !== "tok_s_per_w" ||
    customChip !== null;

  const chipsKey = fChips.join(",");

  useEffect(() => {
    if (!chipsKey) return;     // the opening designs arrive with the presets
    const ctl = new AbortController();
    setFrontierLoading(true);
    setFrontierError(null);
    api.frontier(
      {
        model: fModel,
        phase: fPhase,
        context: fContext,
        tp: 4,
        batches: [1, 4, 16, 64],
        chips: fChips,
        custom_chip_name: customChip?.name ?? null,
        custom_chip_yaml: customChip?.yaml ?? null,
      },
      ctl.signal,
    ).then((res) => {
      if (!ctl.signal.aborted) { setFrontierData(res); setFrontierLoading(false); }
    }).catch((err: Error) => {
      if (!ctl.signal.aborted && err.name !== "AbortError") {
        setFrontierError(err.message);
        setFrontierLoading(false);
      }
    });
    return () => { ctl.abort(); };
  }, [fModel, fPhase, fContext, chipsKey, customChip]);

  const frontierMatches = Boolean(
    frontierData &&
    frontierData.model === fModel &&
    frontierData.phase === fPhase &&
    frontierData.context === fContext &&
    frontierData.series.filter((s) => s.id !== "__custom").map((s) => s.id).join(",") === chipsKey,
  );

  const stageRef = useRef<HTMLDivElement>(null);
  const evalCacheRef = useRef<Map<string, { res: EvaluateResponse; hasSensitivity: boolean }>>(new Map());
  const sweepCacheRef = useRef<Map<string, SweepResponse>>(new Map());
  const lastEvalNonceRef = useRef(0);

  const putEvalCache = (key: string, res: EvaluateResponse, hasSensitivity: boolean) => {
    const m = evalCacheRef.current;
    m.delete(key);
    m.set(key, { res, hasSensitivity });
    if (m.size > 64) {
      const oldest = m.keys().next().value;
      if (oldest !== undefined) m.delete(oldest);
    }
  };

  const putSweepCache = (key: string, res: SweepResponse) => {
    const m = sweepCacheRef.current;
    m.delete(key);
    m.set(key, res);
    if (m.size > 64) {
      const oldest = m.keys().next().value;
      if (oldest !== undefined) m.delete(oldest);
    }
  };

  const inspectFrontierChip = (pt: FrontierPoint, targetTab?: StageTab) => {
    if (!pt.feasible) return;
    const cachedEval = evalCacheRef.current.get(pt.config_yaml);
    if (cachedEval) {
      setResult(cachedEval.res);
      setEvaluating(false);
    } else {
      setResult(null);
      setEvaluating(true);
    }
    setEvalError(null);
    setBaseYaml(pt.config_yaml);
    setOverrides([]);
    const isSramOnly = /wafer_sram|sram_mesh|groq/i.test(pt.chip_id);
    const nextSweep = fPhase === "prefill"
      ? { param: "workload.context", values: [512, 1024, 2048, 4096, 8192] }
      : isSramOnly
        ? { param: "workload.batch", values: [1, 2, 4, 8] }
        : { param: "workload.batch", values: [1, 2, 4, 8, 16, 32, 64] };
    const sweepKey = `${pt.config_yaml}||${nextSweep.param}||${nextSweep.values.join(",")}||${baseline?.yaml ?? ""}`;
    const cachedSweep = sweepCacheRef.current.get(sweepKey);
    setSweepRes(cachedSweep ?? null);
    setSweepSpec(nextSweep);
    setStageTab(targetTab ?? "bottleneck");
    const chipTitle = presets?.hardware_presets.find((h) => h.id === pt.chip_id)?.name ?? pt.chip_id;
    setView("single", { id: pt.chip_id, title: chipTitle, configYaml: pt.config_yaml });
    window.scrollTo({ top: 0, behavior: "smooth" });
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
        setFChips((prev) => (prev.length ? prev : p.default_compare_chips ?? FALLBACK_CHIPS));
        const shared = decodeShare(new URLSearchParams(window.location.search).get("cfg"));
        if (shared) {
          setView("single");
          setBaseYaml(shared.base);
          setOverrides(shared.overrides);
          setFieldOrigins(shared.origins);
          if (shared.prompt) setPrompt(shared.prompt);
          if (shared.sweep) { setSweepSpec(shared.sweep); setStageTab("sweep"); }
        } else if (p.starter_scenes[0]) {
          // Preload starter scene config in background while landing on the multi-chip comparison canvas
          setBaseYaml(p.starter_scenes[0].config_yaml);
          setFieldOrigins({ "hardware.extends": "preset" });
        } else {
          setBootError("The server returned no starter scenes. Describe a design in the prompt bar to begin.");
        }
      })
      .catch((e: Error) => {
        if (cancelled) return;
        setFrontierLoading(false);
        setBootError(`Can't reach the workbench server (${e.message}). Start it with: vlsr ui`);
      });
    return () => { cancelled = true; };
  }, [loadScene]);

  // ---------- evaluate on every config change ----------
  useEffect(() => {
    if (!effectiveYaml.trim()) return;
    const ctl = new AbortController();
    const forceRefresh = evalNonce !== lastEvalNonceRef.current;
    lastEvalNonceRef.current = evalNonce;

    const fetchSensitivity = (baseRes: EvaluateResponse) => {
      if (baseRes.feasible === false) return;
      api.sensitivity(effectiveYaml, origins, ctl.signal)
        .then((sens) => {
          if (ctl.signal.aborted || !sens.ok || !sens.assumptions_card) return;
          setResult((prev) => {
            if (!prev || prev.cache_key !== sens.cache_key) return prev;
            const merged = { ...prev, assumptions_card: sens.assumptions_card };
            putEvalCache(effectiveYaml, merged, true);
            return merged;
          });
        })
        .catch(() => undefined);
    };

    const cached = !forceRefresh ? evalCacheRef.current.get(effectiveYaml) : undefined;
    if (cached) {
      setResult(cached.res);
      setEvalError(null);
      setVerifyNote(null);
      setEvaluating(false);
      if (!cached.hasSensitivity) fetchSensitivity(cached.res);
      return () => { ctl.abort(); };
    }

    const delayMs = result === null ? 0 : 120;
    const t = window.setTimeout(() => {
      setEvaluating(true);
      api.evaluate(effectiveYaml, origins, ctl.signal, false)
        .then((r) => {
          if (ctl.signal.aborted) return;
          if (r.ok === false && r.error) { setEvalError(r.error); return; }
          putEvalCache(effectiveYaml, r, false);
          setResult(r);
          setEvalError(null);
          setVerifyNote(null);
          fetchSensitivity(r);
        })
        .catch((e: Error) => { if (e.name !== "AbortError") setEvalError(e.message); })
        .finally(() => { if (!ctl.signal.aborted) setEvaluating(false); });
    }, delayMs);
    return () => { ctl.abort(); window.clearTimeout(t); };
  }, [effectiveYaml, origins, evalNonce]);

  // ---------- sweep ----------
  useEffect(() => {
    if (!sweepSpec || !effectiveYaml.trim() || !sweepSpec.values.length) { setSweepRes(null); return; }
    const sweepKey = `${effectiveYaml}||${sweepSpec.param}||${sweepSpec.values.join(",")}||${baseline?.yaml ?? ""}`;
    const cached = sweepCacheRef.current.get(sweepKey);
    if (cached) {
      setSweepRes(cached);
      setSweepError(null);
      setSweepLoading(false);
      return;
    }
    const ctl = new AbortController();
    const t = window.setTimeout(() => {
      setSweepLoading(true);
      setSweepError(null);
      api.sweep(effectiveYaml, sweepSpec.param, sweepSpec.values, baseline?.yaml ?? null, ctl.signal)
        .then((r) => {
          if (ctl.signal.aborted) return;
          if (r.ok === false) setSweepError(r.error ?? "Sweep failed");
          else { putSweepCache(sweepKey, r); setSweepRes(r); }
        })
        .catch((e: Error) => { if (e.name !== "AbortError") setSweepError(e.message); })
        .finally(() => { if (!ctl.signal.aborted) setSweepLoading(false); });
    }, 180);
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

    // First try incremental conversational canvas mutations (add/remove chips, pin derived metrics, evolve workload)
    const intent = parseCanvasIntent(q, presets?.hardware_presets ?? [], presets?.models ?? [], {
      chips: fChips,
      model: fModel,
      phase: fPhase,
      context: fContext,
      lens: fLens,
      yMetric,
      pinnedMetrics,
    });
    // Chips the prompt asked for that are genuinely new to the canvas.
    const netAdded = (intent.addChips ?? []).filter((c) => !fChips.includes(c));
    // A prompt that changes nothing on the canvas but names concepts no design matched is better
    // served by the backend compiler than by a misleading "nothing to do" toast.
    const deferToCompiler = intent.handled && !intent.resetCanvas && intent.noop === true && (intent.unmatched?.length ?? 0) > 0;
    if (intent.handled && !deferToCompiler) {
      if (intent.resetCanvas) {
        resetCanvas();
        setView("compare");
        setPrompt("");
        return;
      }
      if (intent.noop) {
        // Honest no-op: say what's already on the canvas instead of claiming designs were added.
        setView("compare");
        setPrompt("");
        toast(intent.summary || "Canvas already matches this request");
        return;
      }
      pushCanvasSnapshot();
      if (intent.customFormula) {
        setCustomMetrics((prev) => (prev.some((m) => m.id === intent.customFormula!.id) ? prev : [...prev, intent.customFormula!]));
      }
      if (intent.onlyChips?.length) {
        setFChips(intent.onlyChips);
        setView("compare");
      } else {
        if (intent.addChips?.length) {
          if (netAdded.length) setFChips((prev) => [...prev, ...netAdded.filter((c) => !prev.includes(c))]);
          setView("compare");
        }
        if (intent.removeChips?.length) {
          setFChips((prev) => {
            const next = prev.filter((c) => !intent.removeChips!.includes(c));
            return next.length ? next : prev;
          });
          setView("compare");
        }
      }
      if (intent.setModel) setFModel(intent.setModel);
      if (intent.setPhase) setFPhase(intent.setPhase);
      if (intent.setContext) setFContext(intent.setContext);
      if (intent.setLens) { setFLens(intent.setLens); setView("compare"); }
      if (intent.pinMetrics?.length) {
        setPinnedMetrics((prev) => [...prev, ...intent.pinMetrics!.filter((m) => !prev.includes(m))]);
        setView("compare");
      }
      if (intent.setYAxis) {
        setYMetric(intent.setYAxis);
        setFLens("performance");
      }
      setPrompt("");
      if (intent.summary) toast(intent.summary);
      return;
    }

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
      const compiledHw = String(readPath(r.config_yaml, "hardware.extends") ?? "custom");
      setView("single", { id: compiledHw, configYaml: r.config_yaml });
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
    const text = !cmd.includes("config.yaml") ? `${cmd}\n` : `cat > config.yaml <<'YAML'\n${effectiveYaml.trimEnd()}\nYAML\n${cmd}\n`;
    toast((await copyText(text)) ? cmd.includes("config.yaml") ? "CLI command copied (writes config.yaml, then runs it)" : "CLI command copied" : "Copy failed");
  };

  const runVerify = async () => {
    setVerifying({ message: "Starting HotSpot thermal solve…", progress: 0.05 });
    setVerifyNote(null);
    try {
      await api.verify(effectiveYaml, "hotspot", (ev) => {
        if (ev.stage === "done") {
          if (ev.result) {
            setResult(ev.result);
            putEvalCache(effectiveYaml, ev.result, true);
          }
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
    const preset = presets?.hardware_presets.find((h) => h.id === id);
    const isChip = id.startsWith("chip:");
    const isFabric = !isChip && (id.startsWith("fabric_") || preset?.category === "fabric");
    const targetTp = preset?.default_tp ?? (isFabric ? 4 : 1);
    const targetPp = preset?.default_pp ?? 1;
    const supportedFmts = preset?.supported_formats ?? [];
    const needsBf16 = !isFabric && supportedFmts.length > 0 && !supportedFmts.includes("int8") && supportedFmts.includes("bf16");

    setResult(null);
    setEvalError(null);
    setSweepRes(null);
    setEvaluating(true);
    setBaseYaml((y) => {
      let next = setPath(y, "hardware.extends", id);
      next = setPath(next, "workload.parallelism.tp", targetTp);
      next = setPath(next, "workload.parallelism.pp", targetPp > 1 ? targetPp : undefined);
      if (isChip) {
        // A reference chip takes its hardware, options and precision from its spec.
        next = setPath(next, "hardware", { extends: id });
        next = setPath(next, "options", undefined);
      } else if (!isFabric) {
        next = setPath(next, "hardware.logic", undefined);
        next = setPath(next, "options.weight_prefetch", undefined);
      }
      if (needsBf16) {
        next = setPath(next, "workload.precision", { weights: "bf16", activations: "bf16", kv_cache: "bf16", compute: "bf16" });
      } else {
        next = setPath(next, "workload.precision", undefined);
      }
      return next;
    });
    setFieldOrigins((o) => ({ ...o, "hardware.extends": "clicked" }));
    setOverrides((prev) =>
      prev.filter((o) => {
        if (o.path === "hardware.extends" || o.path === "workload.parallelism.tp" || o.path === "workload.parallelism.pp") return false;
        if (isChip && !["workload.model", "workload.phase", "workload.batch", "workload.context"].includes(o.path)) return false;
        if (!isFabric && (o.path.startsWith("hardware.logic.") || o.path.startsWith("options.weight_prefetch"))) return false;
        return true;
      }),
    );
    setBranches((bs) => bs.map((b) => ({ ...b, active: b.patch?.["hardware.extends"] === id })));
    window.scrollTo({ top: 0, behavior: "smooth" });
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
  const numAt = (path: string): number | null => {
    const v = readPath(effectiveYaml, path);
    const n = typeof v === "number" ? v : typeof v === "string" && v.trim() ? Number(v) : NaN;
    return Number.isFinite(n) ? n : null;
  };
  const iPhase = String(readPath(effectiveYaml, "workload.phase") ?? "decode");

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-bg text-ink">
      <TopBar
        health={health}
        onBrand={() => setView("compare")}
        prompt={prompt}
        setPrompt={setPrompt}
        onRunPrompt={() => void runPrompt()}
        compiling={compiling}
        promptRef={promptRef}
        onAttach={() => setAttachOpen(true)}
        settings={settings}
        setSettings={setSettings}
      />

      <CompareStrip
        mode={view === "compare" ? "overview" : "design"}
        models={presets?.models ?? []}
        model={view === "compare" ? fModel : (baseModel || fModel)}
        onChangeModel={(m) => {
          pushCanvasSnapshot();
          setFModel(m);
          onBaseModel(m);
        }}
        phase={view === "compare" ? fPhase : (iPhase || fPhase)}
        onChangePhase={(ph) => {
          pushCanvasSnapshot();
          setFPhase(ph);
          setOverride("workload.phase", ph, "clicked");
        }}
        context={view === "compare" ? fContext : (numAt("workload.context") ?? fContext)}
        onChangeContext={(c) => {
          pushCanvasSnapshot();
          setFContext(c);
          setOverride("workload.context", c, "clicked");
        }}
        presets={presets?.hardware_presets ?? []}
        activeChips={fChips}
        onAddChip={(id) => {
          pushCanvasSnapshot();
          setFChips((prev) => (prev.includes(id) ? prev : [...prev, id]));
        }}
        yMetric={yMetric}
        onChangeYMetric={(id) => { pushCanvasSnapshot(); setYMetric(id); setFLens("performance"); }}
        pinnedMetrics={pinnedMetrics}
        customMetrics={customMetrics}
        onPinMetric={(mid) => {
          pushCanvasSnapshot();
          setPinnedMetrics((prev) => (prev.includes(mid) ? prev : [...prev, mid]));
        }}
        onUnpinMetric={(mid) => {
          pushCanvasSnapshot();
          setPinnedMetrics((prev) => prev.filter((m) => m !== mid));
        }}
        onAddFormula={(m) => {
          pushCanvasSnapshot();
          setCustomMetrics((prev) => (prev.some((x) => x.id === m.id) ? prev : [...prev, m]));
          setPinnedMetrics((prev) => (prev.includes(m.id) ? prev : [...prev, m.id]));
          setYMetric(m.id);
          setFLens("performance");
        }}
        canUndo={canvasHistory.length > 0}
        onUndo={undoCanvas}
        canReset={isCanvasModified}
        onReset={resetCanvas}
        loading={view === "compare" ? frontierLoading : evaluating}
        pinned={!!baseline}
        canPin={!!result && result.feasible !== false && !evaluating}
        onPin={togglePin}
        onShare={() => void share()}
        onCopyCli={() => void copyCli()}
      />
      <LinearProgress active={compiling} />

      <main className="flex min-h-0 w-full flex-1 flex-col overflow-hidden">
        {bootError && <ErrorBanner message={bootError} onRetry={() => window.location.reload()} />}

        <div className="flex min-h-0 w-full flex-1 overflow-hidden">
          <DockWorkspace
            layout={dockLayout}
            setLayout={setDockLayout}
            presets={presets}
            onSelectTab={(groupId: string, tab: DockTab) => {
              setDockLayout((prev) => ({
                ...prev,
                activeGroupId: groupId,
                groups: prev.groups.map((g) => (g.id === groupId ? { ...g, activeTabId: tab.id } : g)),
              }));
              if (tab.kind === "design" && tab.hwId && tab.hwId !== baseHw) {
                if (tab.configYaml) {
                  setBaseYaml(tab.configYaml);
                  setOverrides([]);
                } else {
                  onBaseHardware(tab.hwId);
                }
              }
            }}
            onOpenPreset={(hw) => {
              onBaseHardware(hw.id);
              setView("single", { id: hw.id, title: hw.name });
            }}
            renderGroupBody={(group: DockGroup, isActiveGroup: boolean) => {
              const gTab = group.tabs.find((t) => t.id === group.activeTabId) ?? group.tabs[0];
              if (!gTab || gTab.kind === "compare") {
                return (
                  <FrontierView
                    data={frontierMatches ? frontierData : null}
                    loading={frontierLoading || !frontierMatches}
                    error={frontierError}
                    phase={fPhase}
                    context={fContext}
                    activeChips={fChips}
                    onRemoveChip={(id) => {
                      pushCanvasSnapshot();
                      setFChips((prev) => (prev.length > 1 ? prev.filter((c) => c !== id) : prev));
                    }}
                    lens={fLens}
                    onChangeLens={setFLens}
                    yMetric={yMetric}
                    pinnedMetrics={pinnedMetrics}
                    customMetrics={customMetrics}
                    onUnpinMetric={(mid) => {
                      pushCanvasSnapshot();
                      setPinnedMetrics((prev) => prev.filter((m) => m !== mid));
                    }}
                    onInspectChip={inspectFrontierChip}
                  />
                );
              }

              if (!isActiveGroup) {
                return (
                  <SecondaryDesignPane
                    tab={gTab}
                    modelId={baseModel || fModel}
                    phase={iPhase || fPhase}
                    batch={numAt("workload.batch") ?? 1}
                    context={numAt("workload.context") ?? fContext}
                    tp={numAt("workload.parallelism.tp") ?? 1}
                    pp={numAt("workload.parallelism.pp") ?? 1}
                    hardwarePresets={presets?.hardware_presets ?? []}
                    hosted={!!health?.hosted}
                    hotspotAvailable={!!health?.backends?.hotspot}
                    onFocusPane={() => {
                      setDockLayout((prev) => ({ ...prev, activeGroupId: group.id }));
                      if (gTab.hwId && gTab.hwId !== baseHw) {
                        if (gTab.configYaml) {
                          setBaseYaml(gTab.configYaml);
                          setOverrides([]);
                        } else {
                          onBaseHardware(gTab.hwId);
                        }
                      }
                    }}
                    toast={toast}
                  />
                );
              }

              return (
                <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
                  <BranchStrip alts={branches} onSwitch={switchBranch} />
                  {result && result.feasible === false && (
                    <RefusalBanner
                      reason={result.refusal_reason ?? "This configuration cannot be built as specified."}
                      fixes={result.feasibility_fixes ?? []}
                      onFix={applyFix}
                    />
                  )}
                  {unmodeled.length > 0 && <UnmodeledBanner items={unmodeled} onFix={applyFix} />}
                  {evalError && <ErrorBanner message={evalError} onRetry={() => setEvalNonce((n) => n + 1)} />}

                  <MetricsStrip
                    result={result}
                    base={baseline?.result.headline ?? null}
                    evaluating={evaluating}
                    hotspotAvailable={!!health?.backends?.hotspot}
                    onVerify={() => { setStageTab("thermal"); if (health?.backends?.hotspot) void runVerify(); }}
                    verifying={!!verifying}
                    verifyNote={verifying?.message ?? verifyNote}
                  />

                  <div
                    ref={stageRef}
                    className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden transition-opacity duration-150"
                    style={{ opacity: evaluating && result ? 0.6 : 1 }}
                    aria-busy={evaluating || undefined}
                  >
                    <PrimaryStage
                      tab={stageTab}
                      setTab={setStageTab}
                      result={result}
                      evaluating={evaluating}
                      hardwareLabel={presets?.hardware_presets.find((h) => h.id === baseHw)?.name ?? baseHw}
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
                  </div>
                </div>
              );
            }}
          />

          {/* Workspace-level full-height resizable & collapsible Parameters inspector (tracks focused design tab) */}
          {view === "single" && (
            railOpen ? (
              <>
                <ResizeHandle
                  direction="horizontal"
                  ariaLabel="Resize parameters inspector"
                  onDelta={(dx) => setRailWidth((w) => Math.max(220, Math.min(520, w - dx)))}
                  onReset={() => setRailWidth(300)}
                />
                <aside
                  style={{ width: railWidth }}
                  className="flex shrink-0 flex-col bg-bg"
                  aria-label="Parameters inspector"
                >
                  <ControlsCard
                    designTitle={presets?.hardware_presets.find((h) => h.id === baseHw)?.name ?? activeTab?.title}
                    onCollapse={() => setRailOpen(false)}
                    overrides={overrides}
                    onRemoveOverride={removeOverride}
                    onClearOverrides={() => setOverrides([])}
                    assumptions={result?.assumptions_card ?? []}
                    provenance={result?.provenance ?? []}
                    fieldOrigins={fieldOrigins}
                    highlight={highlight}
                    evaluating={evaluating}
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
                </aside>
              </>
            ) : (
              <div className="flex w-8 shrink-0 flex-col items-center border-l border-rule bg-shell pt-1.5">
                <button
                  type="button"
                  onClick={() => setRailOpen(true)}
                  title="Expand Parameters inspector"
                  aria-label="Expand Parameters inspector"
                  className="inline-flex h-6 w-6 items-center justify-center rounded text-ink-3 hover:bg-hover hover:text-ink"
                >
                  <PanelRightOpen className="h-3.5 w-3.5" />
                </button>
              </div>
            )
          )}
        </div>
      </main>

      {attachOpen && <AttachModal onClose={() => setAttachOpen(false)} onSubmit={doExtract} busy={extracting} error={extractError} />}
      {configOpen && (
        <UiDialog open onOpenChange={setConfigOpen} title="Configuration" description="Edit or copy the underlying hardware & workload YAML." width="w-[min(92vw,680px)]">
          <div className="flex flex-col gap-3">
            <textarea
              rows={16}
              value={configDraft}
              onChange={(e) => setConfigDraft(e.target.value)}
              spellCheck={false}
              className="num w-full resize-y rounded-md border border-rule-strong bg-bg p-3 text-[12px] leading-relaxed text-ink outline-none focus:border-accent focus:ring-2 focus:ring-accent/20"
            />
            <div className="flex justify-end gap-2">
              <Button size="sm" variant="ghost" onClick={() => void copyText(configDraft).then(() => toast("Copied"))}>Copy</Button>
              <Button size="sm" variant="primary" onClick={() => { setBaseYaml(configDraft); setOverrides([]); setConfigOpen(false); toast("Applied"); }}>Apply</Button>
            </div>
          </div>
        </UiDialog>
      )}
      {toastMsg && (
        <div className="fixed right-4 bottom-4 z-50 max-w-[420px] rounded-md bg-ink px-3 py-2 text-[12px] text-bg shadow-[0_8px_24px_rgba(0,0,0,0.18)]" role="status" aria-live="polite">
          {toastMsg}
        </div>
      )}
    </div>
  );
}
