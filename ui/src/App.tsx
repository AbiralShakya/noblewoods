import { parse as parseYaml } from "yaml";
import { FIRST, goTo, useHash, useThread, type Phase } from "./thread";
import { Suspense, lazy, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import * as api from "./api";
import type {
  Assumption, BranchAlt, CompileResponse, EvaluateResponse, ExtractResponse, FeasibilityFix, FrontierPoint, HardwarePreset, Health, ModelEntry, PresetsResponse, Settings, SweepValue,
} from "./types";
import type { Override } from "./config";
import { decodeShare, encodeShare, readPath, setPath } from "./config";
import {
  designHwId, effectiveYamlOf, isEdited, mergeAssumptions, newDesignDoc, originsOf, presetYaml, sameWorkload, withWorkload, workloadBadges, workloadOf, workloadText,
  type DesignDoc, type ShownWorkload, type SweepSpec,
} from "./designDoc";
import {
  activeSweep, atValue, cleanLabel, currentValue, isChipSpec, isStripSetting, modelsToSweep, sweepValuesFor, sweptSetting, valueName, type Names,
} from "./parameters";
import { evalCache, putCache, useSweep, type PaneData } from "./results";
import { frontierBatches, frontierKey, mergeFrontier, openRequests, reconcileFrontier, type FrontierRequest, type HeldFrontier } from "./frontierState";
import { connectSharedUiEvents, connectUnlessHosted, type UiCommand } from "./uiEvents";
import { processNote } from "./labels";
import { copyText, downloadBlob, downloadText, useLocalStorage, useMediaQuery } from "./util";
import { TopBar, WorkloadStrip } from "./components/TopBar";
import { FrontierView, INITIAL_FRONTIER_VIEW, type CompareLens, type FrontierViewState, type Lead } from "./components/FrontierView";
import { parseCanvasIntent, type MetricDef, type MetricId } from "./canvasPrompt";
import { outOfReach, buildIndex, designsStarting, modelLabel, parseCommand, type AskCommand } from "./ask";
import { findHubRef, modelForRef, shortHubId } from "./hub";
import { chipOf, formatName, formatOf, qualityOf } from "./chipFormats";
import { modelFacts } from "./presetGroups";
import { pointsCsv, summarizeSeries } from "./frontierSummary";
import { AskBar, type AskHandle, type AskOutcome } from "./components/AskBar";
import { ControlsCard } from "./components/LeftRail";
import { MetricsStrip } from "./components/Kpis";
import { BranchStrip, ErrorBanner, InfoBanner, RefusalBanner, UnmodeledBanner } from "./components/Banners";
import { PrimaryStage, VALID_STAGE_TABS, type StageTab } from "./components/PrimaryStage";
import { attachedKind } from "./attached";
import { AttachModal } from "./components/AttachModal";
import { OverviewPage } from "./components/OverviewPage";
import { Download, Link2, PanelRightOpen, Pin, RotateCcw, Terminal, Undo2, X } from "lucide-react";
import { Button, LinearProgress, ResizeHandle } from "./components/ui/primitives";
import {
  DesignPane,
  DockWorkspace,
  findDesignTab,
  findTab,
  focusCompareInLayout,
  initialDockLayout,
  withStackTab,
  openDesignInLayout,
  openDocInLayout,
  updateDocInLayout,
  type DockGroup,
  type DockLayout,
  type DockTab,
} from "./components/DockWorkspace";

interface Baseline { yaml: string; result: EvaluateResponse; name: string }

// Its 3D library loads only when the tab is opened.
/** What the bar offers before anything is typed. Each does what it says (src/ask.test.ts). */
export const EXAMPLES = ["A100 vs H100 vs B200", "45 nm vs 7 nm", "Qwen4 at 16K", "add TPU v6e", "sweep batch 1 to 64 on A100"].map((prompt) => ({ title: prompt, prompt }));
const Workbench = lazy(() => import("./workbench/Workbench"));

/** Overview as it was before a change, for Undo. */
interface CanvasSnapshot {
  chips: string[];
  model: string;
  phase: string;
  context: number;
  batch: number | null;
  lens: CompareLens;
  yMetric: MetricId;
  pinnedMetrics: MetricId[];
  /** What only Reset clears, so that undoing anything else leaves it alone. */
  cleared?: { customMetrics: MetricDef[]; customChip: { name: string; yaml: string } | null; view: FrontierViewState };
}

const SCRATCH_ID = "scratch";

const DEFAULT_SETTINGS: Settings = { provider: "auto", apiKey: "", model: "", theme: "light" };

function mergePatch(yaml: string, patch: Record<string, unknown> | undefined): string {
  let y = yaml;
  for (const [k, v] of Object.entries(patch ?? {})) y = setPath(y, k, v);
  return y;
}

/** Opening designs for a server that names none. */
const FALLBACK_CHIPS = ["fabric_hbm", "fabric_direct_dram", "fabric_hbm_hybrid_cache", "fabric_edge", "amd_mi300x"];

/** The Circuits tab is the workbench or one of its pages. A link to a changed design opens there too. */
const isCircuits = (hash: string) => hash === "#circuits" || hash.startsWith("#stack-") || (!hash && new URLSearchParams(window.location.search).has("set"));

export function App() {
  const [settings, setSettings] = useLocalStorage<Settings>("vlsr.settings", DEFAULT_SETTINGS);
  useLayoutEffect(() => {
    const root = document.documentElement;
    if (root.dataset.theme === settings.theme) return;
    root.dataset.themeSwitching = "";
    root.dataset.theme = settings.theme;
    const id = requestAnimationFrame(() => requestAnimationFrame(() => { delete root.dataset.themeSwitching; }));
    return () => { cancelAnimationFrame(id); delete root.dataset.themeSwitching; };
  }, [settings.theme]);

  const [health, setHealth] = useState<Health | null>(null);
  const [presets, setPresets] = useState<PresetsResponse | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);

  // The configuration prompts start from until a design tab is open.
  const [scratch, setScratch] = useState<DesignDoc>(() => newDesignDoc(""));

  // Every asynchronous result is stored with what it answers and shown only while that still matches the focused design.
  const [evalHeld, setEvalHeld] = useState<{ scope: string; res: EvaluateResponse } | null>(null);
  const [evalFailure, setEvalFailure] = useState<{ yaml: string; message: string } | null>(null);
  const [evalNonce, setEvalNonce] = useState(0);

  const askRef = useRef<AskHandle>(null);
  const lastPromptRef = useRef("");
  const [compiling, setCompiling] = useState(false);

  const [baseline, setBaseline] = useState<Baseline | null>(null);

  // One analysis at a time, whichever design is in focus: panes side by side compare like with like.
  const [stageTab, setStageTab] = useState<StageTab>("bottleneck");
  const [dockLayout, setDockLayout] = useState<DockLayout>(() => withStackTab(initialDockLayout()));
  const [railWidth, setRailWidth] = useLocalStorage<number>("vlsr.railWidth", 300);
  const [wideRailOpen, setWideRailOpen] = useLocalStorage<boolean>("vlsr.railOpen", true);
  // On a narrow window the rail would take most of the results, so it starts closed there.
  const narrow = useMediaQuery("(max-width: 900px)");
  const [narrowRailOpen, setNarrowRailOpen] = useState(false);
  const railOpen = narrow ? narrowRailOpen : wideRailOpen;
  const setRailOpen = narrow ? setNarrowRailOpen : setWideRailOpen;
  // The address says which page is open, so that links, reload, Back and Forward go there.
  const hash = useHash();
  useEffect(() => {
    if (isCircuits(hash)) setDockLayout((prev) => { const at = prev.groups.find((g) => g.tabs.some((t) => t.id === "stack")); return at ? { ...prev, activeGroupId: at.id, groups: prev.groups.map((g) => (g.id === at.id ? { ...g, activeTabId: "stack" } : g)) } : prev; });
    else if (hash === "#overview" || !hash) setDockLayout((prev) => focusCompareInLayout(prev));
  }, [hash]);
  const activeGroup = dockLayout.groups.find((g) => g.id === dockLayout.activeGroupId) ?? dockLayout.groups[0];
  const activeTab = activeGroup?.tabs.find((t) => t.id === activeGroup.activeTabId) ?? activeGroup?.tabs[0];
  const view: "compare" | "single" = activeTab?.kind === "design" ? "single" : "compare";
  const presetsRef = useRef<PresetsResponse | null>(null);
  presetsRef.current = presets;
  const layoutRef = useRef(dockLayout);
  layoutRef.current = dockLayout;

  // The focused design: the active design tab or, on Overview, the one last worked on.
  const lastDesignIdRef = useRef<string | null>(null);
  if (activeTab?.kind === "design") lastDesignIdRef.current = activeTab.id;
  const designTab = findTab(dockLayout, (t) => t.id === lastDesignIdRef.current);
  const docId = designTab?.id ?? SCRATCH_ID;
  const doc = designTab?.doc ?? scratch;
  const { baseYaml, overrides, fieldOrigins } = doc;

  const titleFor = useCallback(
    (hwId: string) => formatName(presetsRef.current?.hardware_presets.find((h) => h.id === chipOf(hwId))?.name ?? (hwId === "custom" ? "Custom design" : chipOf(hwId)), hwId, presetsRef.current?.chip_formats),
    [],
  );

  /** Edit a design in place, the focused one unless a tab is named. */
  const editDoc = (edit: (d: DesignDoc) => DesignDoc, id = docId) => {
    if (id === SCRATCH_ID) setScratch(edit);
    else setDockLayout((prev) => updateDocInLayout(prev, id, edit, titleFor));
  };

  const showOverview = useCallback(() => setDockLayout((prev) => focusCompareInLayout(prev)), []);

  // Model, step, context and users are the design's own (thread.ts): what Overview compares is what every other page is about.
  const [thread, setThread] = useThread();
  const fModel = thread.model, fPhase = thread.phase === "prefill" ? "prefill" : "decode", fContext = thread.context;
  /** Overview lists each chip at its own best batch, not at the design's number of users. */
  const [atPeak, setAtPeak] = useState(false);
  const fBatch = atPeak ? null : thread.users;
  const setFModel = (model: string) => setThread({ model });
  const setFPhase = (phase: string) => setThread({ phase: phase as Phase });
  const setFContext = (context: number) => setThread({ context });
  const setFBatch = (batch: number | null) => { setAtPeak(batch == null); if (batch != null) setThread({ users: batch }); };
  const [fChips, setFChips] = useState<string[]>([]);
  const [fLens, setFLens] = useState<CompareLens>("performance");
  const [yMetric, setYMetric] = useState<MetricId>("tok_s_per_w");
  const [pinnedMetrics, setPinnedMetrics] = useState<MetricId[]>([]);
  const [customMetrics, setCustomMetrics] = useState<MetricDef[]>([]);
  const [canvasHistory, setCanvasHistory] = useState<CanvasSnapshot[]>([]);
  const [frontierHeld, setFrontierHeld] = useState<HeldFrontier | null>(null);
  const [frontierFailure, setFrontierFailure] = useState<{ key: string; message: string } | null>(null);
  const [frontierNonce, setFrontierNonce] = useState(0);
  const [frontierView, setFrontierView] = useState<FrontierViewState>(INITIAL_FRONTIER_VIEW);
  const frontierScrollRef = useRef(0);
  const frontierSlotsRef = useRef<ReadonlyMap<string, number>>(new Map());
  const leadRef = useRef<Lead | null>(null);
  const [customChip, setCustomChip] = useState<{ name: string; yaml: string } | null>(null);

  // The server picks the opening designs: the nw45 reference chips where its engine can evaluate them.
  const defaultChips = useMemo(() => presets?.default_compare_chips ?? FALLBACK_CHIPS, [presets]);

  const pushCanvasSnapshot = useCallback((cleared?: CanvasSnapshot["cleared"]) => {
    setCanvasHistory((h) => [
      ...h.slice(-14),
      { chips: fChips, model: fModel, phase: fPhase, context: fContext, batch: fBatch, lens: fLens, yMetric, pinnedMetrics, cleared },
    ]);
  }, [fChips, fModel, fPhase, fContext, fBatch, fLens, yMetric, pinnedMetrics]);

  /** The sizes the user dragged stay as they are. */
  const setCanvasView = (next: FrontierViewState) =>
    setFrontierView((v) => ({ ...next, listWidth: v.listWidth, plotHeight: v.plotHeight }));

  const undoCanvas = useCallback(() => {
    setCanvasHistory((h) => {
      if (!h.length) return h;
      const prev = h[h.length - 1];
      setFChips(prev.chips);
      setAtPeak(prev.batch == null);
      setThread({ model: prev.model, phase: prev.phase as Phase, context: prev.context, ...(prev.batch != null ? { users: prev.batch } : {}) });
      setFLens(prev.lens);
      setYMetric(prev.yMetric);
      setPinnedMetrics(prev.pinnedMetrics);
      if (prev.cleared) {
        setCustomMetrics(prev.cleared.customMetrics);
        setCustomChip(prev.cleared.customChip);
        setCanvasView(prev.cleared.view);
      }
      return h.slice(0, -1);
    });
  }, []);

  const resetCanvas = useCallback(() => {
    pushCanvasSnapshot({ customMetrics, customChip, view: frontierView });
    setFChips(defaultChips);
    setAtPeak(false);
    setThread({ model: FIRST.model, phase: FIRST.phase, context: FIRST.context, users: FIRST.users });
    setFLens("performance");
    setYMetric("tok_s_per_w");
    setPinnedMetrics([]);
    setCustomMetrics([]);
    setCustomChip(null);
    setCanvasView(INITIAL_FRONTIER_VIEW);
  }, [pushCanvasSnapshot, defaultChips, customMetrics, customChip, frontierView]);

  // A hidden design that leaves the comparison is on the chart again when it comes back.
  useEffect(() => {
    setFrontierView((v) => {
      const hidden = new Set([...v.hidden].filter((id) => id === "__custom" || fChips.includes(id)));
      return hidden.size === v.hidden.size ? v : { ...v, hidden };
    });
  }, [fChips]);

  const isCanvasModified = fChips.length > 0 && (
    fChips.join(",") !== defaultChips.join(",") ||
    fModel !== FIRST.model ||
    fPhase !== "decode" ||
    fContext !== FIRST.context ||
    fBatch !== FIRST.users ||
    pinnedMetrics.length > 0 ||
    yMetric !== "tok_s_per_w" ||
    customChip !== null
  );

  const frontierReq = useMemo<FrontierRequest>(
    () => ({ model: fModel, phase: fPhase, context: fContext, batch: fBatch, chips: fChips, customChip }),
    [fModel, fPhase, fContext, fBatch, fChips, customChip],
  );
  const wantFrontier = frontierKey(frontierReq);
  const frontier = useMemo(() => reconcileFrontier(frontierHeld, frontierReq), [frontierHeld, frontierReq]);
  const frontierError = frontierFailure?.key === wantFrontier ? frontierFailure.message : null;
  // The opening designs arrive with the presets.
  const frontierLoading = fChips.length ? frontier.status !== "current" && !frontierError : !presets && !bootError;

  useEffect(() => {
    if (!frontierReq.chips.length || frontier.status === "current") return;
    const ctl = new AbortController();
    setFrontierFailure(null);
    for (const part of openRequests(frontierHeld, frontierReq)) {
      api.frontier(
        {
          model: part.model,
          phase: part.phase,
          context: part.context,
          tp: 4,
          batches: frontierBatches(part.batch),
          chips: part.chips,
          custom_chip_name: part.customChip?.name ?? null,
          custom_chip_yaml: part.customChip?.yaml ?? null,
        },
        ctl.signal,
      ).then((res) => {
        if (!ctl.signal.aborted) setFrontierHeld((held) => mergeFrontier(held, part, res));
      }).catch((err: Error) => {
        if (!ctl.signal.aborted) setFrontierFailure({ key: wantFrontier, message: err.message });
      });
    }
    return () => { ctl.abort(); };
  }, [wantFrontier, frontierNonce]);

  const putEvalCache = (key: string, res: EvaluateResponse, hasSensitivity: boolean) =>
    putCache(evalCache, key, { res, hasSensitivity });

  /**
   * Show a configuration in its design tab. A tab that already came from it keeps its edits, unless `replace` asks for
   * exactly this configuration. Clearing edits is always announced, except when the edits are part of `next` (`quiet`).
   */
  const openDesign = (next: DesignDoc, opts: { title?: string; hwId?: string; replace?: boolean; quiet?: boolean } = {}) => {
    const hwId = opts.hwId ?? designHwId(next.baseYaml);
    const title = opts.title ?? titleFor(hwId);
    const open = findDesignTab(layoutRef.current, hwId)?.doc;
    if (!opts.quiet && open && isEdited(open) && (opts.replace || open.source !== next.source)) {
      toast(`${title} reopened with new settings; its earlier edits were cleared`);
    }
    setDockLayout((prev) => openDocInLayout(prev, next, { title, hwId, replace: opts.replace }));
  };

  const inspectFrontierChip = (pt: FrontierPoint, targetTab?: StageTab) => {
    setStageTab(targetTab ?? "bottleneck");
    openDesign(newDesignDoc(pt.config_yaml), pt.chip_id === "__custom" ? { hwId: pt.chip_id, title: pt.chip_name } : {});
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const [segment, setSegment] = useState<string | null>(null);
  useEffect(() => { setSegment(null); }, [docId]);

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
    toastTimer.current = window.setTimeout(() => setToastMsg(null), Math.max(2200, s.length * 45));
  }, []);

  const names = useMemo<Names>(() => {
    const models = presets?.models ?? [];
    return {
      modelId: (m) => models.find((x) => x.id === m || x.path === m)?.id ?? m,
      model: (id) => { const m = models.find((x) => x.id === id); return m ? modelLabel(m) : shortHubId(id); },
      design: titleFor,
    };
  }, [presets, titleFor]);

  const effectiveYaml = useMemo(() => effectiveYamlOf(doc), [doc.baseYaml, doc.overrides]);
  // What a design sweeps is kept with it, and runs only while the Sweep tab is there to show it.
  const sweepSpec = useMemo(
    () => (designTab && stageTab === "sweep" ? activeSweep(doc.sweepSpec, effectiveYaml, names) : null),
    [designTab !== null, stageTab, doc.sweepSpec, effectiveYaml, names],
  );
  // Where the design view was before the Sweep tab, to go back to.
  const lastTabRef = useRef<StageTab>("bottleneck");
  if (stageTab !== "sweep") lastTabRef.current = stageTab;

  const origins = useMemo(() => originsOf({ fieldOrigins, overrides }), [fieldOrigins, overrides]);

  // ---------- live MCP → UI bridge (one persistent stream) ----------
  const onUiCommand = (cmd: UiCommand) => {
    if (cmd.action === "inspect") {
      const sw = cmd.sweep as { param?: string; values?: unknown[] } | undefined;
      const sweep: SweepSpec = sw?.param && Array.isArray(sw.values) && sw.values.length
        ? { param: sw.param, values: sw.values as SweepValue[] } : null;
      if (typeof cmd.config_yaml === "string") {
        openDesign(newDesignDoc(cmd.config_yaml, { sweepSpec: sweep }), { title: typeof cmd.title === "string" ? cmd.title : undefined, replace: true });
      } else if (sweep) {
        editDoc((d) => ({ ...d, sweepSpec: sweep }));
      }
      if (typeof cmd.stage_tab === "string" && (VALID_STAGE_TABS as string[]).includes(cmd.stage_tab)) {
        setStageTab(cmd.stage_tab as StageTab);
      }
    } else if (cmd.action === "compare") {
      pushCanvasSnapshot();
      showOverview();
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
  };
  // The stream outlives every render, so it always calls the latest handler.
  const onUiCommandRef = useRef(onUiCommand);
  onUiCommandRef.current = onUiCommand;
  useEffect(() => connectUnlessHosted({
    loadHealth: api.getHealth,
    onHealth: setHealth,
    connect: () => (typeof EventSource === "undefined" ? () => undefined : connectSharedUiEvents((cmd) => onUiCommandRef.current(cmd))),
  }), []);

  // ---------- boot ----------
  useEffect(() => {
    let cancelled = false;
    api.getPresets()
      .then((p) => {
        if (cancelled) return;
        setPresets(p);
        presetsRef.current = p;
        // A design pushed over the live bridge before the presets arrived is still titled by its bare id.
        setDockLayout((prev) => ({
          ...prev,
          groups: prev.groups.map((g) => ({
            ...g, tabs: g.tabs.map((t) => (t.hwId && t.title === t.hwId ? { ...t, title: titleFor(t.hwId) } : t)),
          })),
        }));
        setFChips((prev) => (prev.length ? prev : p.default_compare_chips ?? FALLBACK_CHIPS));
        const shared = decodeShare(new URLSearchParams(window.location.search).get("cfg"));
        if (shared) {
          openDesign(newDesignDoc(shared.base, {
            overrides: shared.overrides, fieldOrigins: shared.origins, sweepSpec: shared.sweep ?? null,
          }));
          if (shared.prompt) askRef.current?.setText(shared.prompt);
          if (shared.sweep) setStageTab("sweep");
        } else if (p.starter_scenes[0]) {
          setScratch(newDesignDoc(p.starter_scenes[0].config_yaml, { fieldOrigins: { "hardware.extends": "preset" } }));
        } else {
          setBootError("The server returned no starter scenes. Describe a design in the prompt bar to begin.");
        }
      })
      .catch((e: Error) => {
        if (cancelled) return;
        setBootError(`Can't reach the workbench server (${e.message}). Start it with: vlsr ui`);
      });
    return () => { cancelled = true; };
  }, []);

  // ---------- evaluate the focused design on every change ----------
  // Same tab, same starting point: only then may the previous numbers stay up, dimmed, while new ones are computed.
  const scope = `${docId}\n${designTab?.hwId ?? ""}\n${doc.source}`;
  // A prompt's tiles take every core for a while. With the design out of sight, the open Circuits page gets them first and this waits.
  const inSight = dockLayout.groups.some((g) => g.activeTabId === designTab?.id);
  const wantsEval = Boolean(designTab && effectiveYaml.trim() && (inSight || fPhase !== "prefill"));
  const answer = wantsEval ? evalCache.get(effectiveYaml)?.res ?? null : null;
  const evalError = evalFailure?.yaml === effectiveYaml ? evalFailure.message : null;
  const result = answer ?? (wantsEval && !evalError && evalHeld?.scope === scope ? evalHeld.res : null);
  const evaluating = wantsEval && !answer && !evalError;

  useEffect(() => {
    if (!wantsEval) return;
    const ctl = new AbortController();
    setEvalFailure(null);
    setVerifyNote(null);

    const show = (res: EvaluateResponse, hasSensitivity: boolean) => {
      putEvalCache(effectiveYaml, res, hasSensitivity);
      setEvalHeld({ scope, res });
    };
    const fetchSensitivity = (base: EvaluateResponse) => {
      if (base.feasible === false) return;
      api.sensitivity(effectiveYaml, origins, ctl.signal)
        .then((sens) => {
          if (ctl.signal.aborted || !sens.ok || !sens.assumptions_card) return;
          const shown = evalCache.get(effectiveYaml)?.res ?? base;
          if (shown.cache_key !== sens.cache_key) return;
          show({ ...shown, assumptions_card: mergeAssumptions(shown.assumptions_card ?? [], sens.assumptions_card) }, true);
        })
        .catch(() => undefined);
    };

    const cached = evalCache.get(effectiveYaml);
    if (cached) {
      setEvalHeld({ scope, res: cached.res });
      if (!cached.hasSensitivity) fetchSensitivity(cached.res);
      return () => { ctl.abort(); };
    }

    const t = window.setTimeout(() => {
      api.evaluate(effectiveYaml, origins, ctl.signal, false)
        .then((r) => {
          if (ctl.signal.aborted) return;
          if (r.ok === false && r.error) { setEvalFailure({ yaml: effectiveYaml, message: r.error }); return; }
          show(r, false);
          fetchSensitivity(r);
        })
        .catch((e: Error) => { if (!ctl.signal.aborted) setEvalFailure({ yaml: effectiveYaml, message: e.message }); });
    }, result === null ? 0 : 120);
    return () => { ctl.abort(); window.clearTimeout(t); };
  }, [wantsEval, scope, effectiveYaml, origins, evalNonce]);

  const swept = useSweep(wantsEval ? effectiveYaml : null, sweepSpec, baseline?.yaml ?? null, scope);
  const inFocus: PaneData = { result, evaluating, error: evalError, ...swept };

  // ---------- keyboard ----------
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      const tgt = e.target as HTMLElement;
      const typing = /input|textarea|select/i.test(tgt.tagName);
      if ((e.key === "/" && !typing) || (e.key === "k" && (e.metaKey || e.ctrlKey))) {
        e.preventDefault();
        askRef.current?.focus();
      }
    };
    document.addEventListener("keydown", k);
    return () => document.removeEventListener("keydown", k);
  }, []);

  // ---------- actions ----------
  const setOverride = (path: string, value: unknown, origin: Override["origin"] = "clicked", source?: string) =>
    editDoc((d) => {
      const rest = d.overrides.filter((o) => !(o.path === path && (o.origin === "asserted") === (origin === "asserted")));
      if (origin !== "asserted") {
        const baseVal = readPath(d.baseYaml, path);
        if (baseVal !== undefined && JSON.stringify(baseVal) === JSON.stringify(value)) return { ...d, overrides: rest };
      }
      return { ...d, overrides: [...rest, { path, value, origin, source }] };
    });

  const removeOverride = (path: string, origin: Override["origin"]) =>
    editDoc((d) => ({ ...d, overrides: d.overrides.filter((o) => !(o.path === path && o.origin === origin)) }));

  /** The prompt bar's only entry point: a slash command, a change this page can make itself, or a question to compile. */
  const runPrompt = async (prompt: string): Promise<AskOutcome> => {
    let q = prompt;
    lastPromptRef.current = q;
    let models = presets?.models ?? [];
    // A repository named in the prompt is imported first; the prompt then means that model like any other.
    const hub = findHubRef(q);
    if (hub && !modelForRef(hub.text, models)) {
      setCompiling(true);
      try {
        const added = await importModel(hub.text);
        models = [...models.filter((m) => m.id !== added.id), added];
        if (added.hf_repo) q = `${q.slice(0, hub.start)}${added.hf_repo}${added.imported ? `@${added.revision}` : ""}${q.slice(hub.end)}`;
      } catch (e) {
        return { done: false, note: (e as Error).message, retry: (e as { retryable?: boolean }).retryable === true };
      } finally {
        setCompiling(false);
      }
    }
    const command = parseCommand(q, askIndex, models);
    if (command) return runCommand(command);
    const beyond = outOfReach(q, askIndex);
    if (beyond) return { done: false, note: beyond };

    const designs = presets?.hardware_presets ?? [];
    const canvas = { chips: fChips, model: fModel, phase: fPhase, context: fContext, batch: fBatch, lens: fLens, yMetric, pinnedMetrics };
    // A prompt about the workload alone is about whatever is on screen: the focused design, or the comparison.
    if (!onOverview) {
      const model = models.find((m) => m.id === baseModel || m.path === baseModel)?.id;
      const here = parseCanvasIntent(q, designs, models, {
        ...canvas, design: designHwId(effectiveYaml), model, phase: iPhase, context: numAt("workload.context") ?? undefined, batch: numAt("workload.batch"),
      });
      if (here.error) return { done: false, note: here.error };
      if (here.resetCanvas) return runCommand({ type: "reset" });
      const ranks = here.setTp !== undefined || here.setPp !== undefined;
      if (here.workloadOnly && !(ranks && isChipSpec(effectiveYaml))) {
        if (here.setModel) onBaseModel(here.setModel);
        const settings = { phase: here.setPhase, context: here.setContext, batch: here.setBatch, "parallelism.tp": here.setTp, "parallelism.pp": here.setPp };
        for (const [key, value] of Object.entries(settings)) if (value !== undefined) setOverride(`workload.${key}`, value);
        toast(here.noop ? "This design already matches the request" : `${activeTab?.title}: ${here.summary}`);
        return { done: true };
      }
    }

    const intent = parseCanvasIntent(q, designs, models, canvas);
    if (intent.error) return { done: false, note: intent.error };
    const ranks = intent.setTp !== undefined || intent.setPp !== undefined;
    // One design named to run on ("llama 70b on b200") opens that design from a design tab, and joins the comparison on
    // Overview.
    const opensDesign = intent.runsOn?.length === 1 && (!onOverview || ranks);
    // Left to the compiler: a design to open, ranks, which only a design has, and prompts that change nothing here but
    // name a concept no design matched.
    const forCompiler = !intent.handled || opensDesign || (ranks && intent.workloadOnly) || (intent.noop === true && !!intent.unmatched?.length);
    if (!forCompiler) {
      showOverview();
      if (intent.resetCanvas) { resetCanvas(); return { done: true }; }
      if (intent.noop) { toast(intent.summary || "Canvas already matches this request"); return { done: true }; }
      pushCanvasSnapshot();
      const { customFormula, onlyChips, addChips, removeChips, pinMetrics } = intent;
      if (customFormula) setCustomMetrics((prev) => (prev.some((m) => m.id === customFormula.id) ? prev : [...prev, customFormula]));
      if (onlyChips?.length) setFChips(onlyChips);
      else {
        if (addChips?.length) setFChips((prev) => [...prev, ...addChips.filter((c) => !prev.includes(c))]);
        if (removeChips?.length) {
          setFChips((prev) => {
            const next = prev.filter((c) => !removeChips.includes(c));
            return next.length ? next : prev;
          });
        }
      }
      if (intent.setModel) setFModel(intent.setModel);
      if (intent.setPhase) setFPhase(intent.setPhase);
      if (intent.setContext) setFContext(intent.setContext);
      if (intent.setBatch) setFBatch(intent.setBatch);
      if (intent.setLens) setFLens(intent.setLens);
      if (pinMetrics?.length) setPinnedMetrics((prev) => [...prev, ...pinMetrics.filter((m) => !prev.includes(m))]);
      if (intent.setYAxis) { setYMetric(intent.setYAxis); setFLens("performance"); }
      toast([intent.summary, ranks ? "TP and PP apply to a design, not the comparison" : ""].filter(Boolean).join(" · "));
      return { done: true };
    }

    // The start of a design's name. One design is that design; several are listed rather than guessed between.
    if (!intent.handled && !intent.runsOn?.length) {
      const starting = designsStarting(q, askIndex);
      if (starting.length > 1) return { done: false, note: `“${q}” matches ${starting.map((e) => e.text).join(", ")}. Type one in full, or press Tab to complete it.` };
      if (starting.length) q = starting[0].text;
    }

    setCompiling(true);
    try {
      // On Overview the prompt builds on the workload shown there.
      const current = onOverview
        ? withWorkload(effectiveYaml, { model: fModel, phase: fPhase, context: fContext, batch: fBatch ?? undefined })
        : effectiveYaml;
      let r = await api.compilePrompt(q, current, settings.provider, settings.apiKey || null, settings.model || null);
      if (r.ok === false) return { done: false, note: r.error ?? "Couldn't compile that prompt", retry: true };
      // On Overview a sweep that names no design is about the one that stands for the comparison, as with /sweep. The
      // rules read the prompt again on that design, and it runs there unless more of the prompt applies to this one.
      let lead = onOverview && isStripSetting(r.sweep_spec?.param ?? "") && r.field_origins?.["hardware.extends"] !== "explicit" ? leadPreset() : null;
      if (lead) {
        const there = await api.compilePrompt(q, rowDesign(lead.hw).yaml, "none", null, null);
        const left = (x: CompileResponse) => x.unmodeled_constraints?.length ?? 0;
        if (there.ok !== false && there.sweep_spec?.param === r.sweep_spec!.param && left(there) <= left(r)) r = there;
        else lead = null;
      }
      const sweep = r.sweep_spec?.param && r.sweep_spec.values?.length ? r.sweep_spec : null;
      if (!sweep && !Object.values(r.field_origins ?? {}).includes("explicit")) {
        // Nothing in the prompt set anything. Opening a design anyway would look like an answer.
        if (!onOverview && r.view_intent === "explain") { setStageTab("bottleneck"); return { done: true }; }
        const why = (r.unmodeled_constraints ?? []).map((u) => (typeof u === "string" ? u : u.reason ?? u.message)).filter(Boolean);
        return { done: false, note: why.length ? `Not applied: ${why.join("; ")}` : `Couldn't read “${q}”. Try: compare A100 vs MI300X, or type / for commands.` };
      }
      const next = newDesignDoc(r.config_yaml, {
        fieldOrigins: r.field_origins ?? {},
        // Other designs the prompt could have meant. One that names no design did not mean any.
        branches: lead ? [] : r.branch_alternatives ?? [],
        unmodeled: r.unmodeled_constraints ?? [],
        sweepSpec: sweep ?? (r.view_intent === "evaluate" ? null : doc.sweepSpec),
      });
      // A prompt that edits the open design is an edit: /reset still returns to what the tab opened with.
      if (!onOverview && designHwId(r.config_yaml) === designTab?.hwId) next.source = doc.source;
      openDesign(next, { replace: true, quiet: true });
      setSegment(null);
      if (sweep) setStageTab("sweep");
      else if (r.view_intent === "evaluate") setStageTab((v) => (v === "sweep" ? "bottleneck" : v));
      if (lead) toast([`Sweeping ${lead.hw.name}`, lead.is && `the ${lead.is}`].filter(Boolean).join(", "));
      if (r.used_llm) toast(`Read by ${r.provider ?? "the language model"}. Check the configuration under Chip file.`);
      return { done: true };
    } catch (e) {
      return { done: false, note: `Prompt failed: ${(e as Error).message}`, retry: true };
    } finally {
      setCompiling(false);
    }
  };

  /** On Overview, the design that a prompt naming none is about: the baseline, or else the top row. */
  const leadPreset = () => {
    const lead = leadRef.current && fChips.includes(leadRef.current.id) ? leadRef.current : null;
    const hw = presets?.hardware_presets.find((h) => h.id === (lead?.id ?? fChips[0]));
    return hw ? { hw, is: lead?.is } : null;
  };

  const runCommand = async (c: AskCommand): Promise<AskOutcome> => {
    const preset = (id: string) => presets?.hardware_presets.find((h) => h.id === id);
    if (c.type === "error") return { done: false, note: c.message };
    if (c.type === "compare") {
      pushCanvasSnapshot();
      setFChips(c.chips);
      if (c.model) setFModel(c.model);
      showOverview();
    } else if (c.type === "preset") {
      openAndTell(preset(c.id)!);
    } else if (c.type === "reset") {
      if (onOverview) resetCanvas();
      else resetDesign();
    } else if (c.type === "sweep") {
      const lead = onOverview ? leadPreset() : null;
      const hwId = lead?.hw.id ?? designHwId(effectiveYaml);
      if (c.param === "workload.parallelism.tp" && hwId.startsWith("chip:")) return { done: false, note: `${titleFor(hwId)} runs as a single chip, so TP cannot be swept.` };
      // "/sweep model" alone leaves the choice to the page.
      const sweep = { param: c.param, values: c.values.length ? c.values : modelsToSweep(presets?.models ?? [], onOverview ? fModel : names.modelId(baseModel)) };
      if (onOverview) {
        if (!lead) return { done: false, note: "Open a design to sweep it." };
        const note = openPreset(lead.hw, sweep);
        toast([`Sweeping ${lead.hw.name}`, lead.is && `the ${lead.is}`, note].filter(Boolean).join(", "));
      } else {
        editDoc((d) => ({ ...d, sweepSpec: sweep }));
        setStageTab("sweep");
      }
    } else {
      const format = c.format ?? (onOverview ? "csv" : "yaml");
      if (onOverview !== (format === "csv")) return { done: false, note: onOverview ? `Open a design to export ${format}. Overview exports csv.` : "CSV exports the comparison. Here, export data, yaml, cli or link." };
      if (format === "csv") {
        if (!frontier.data?.series.length || frontier.status === "stale") return { done: false, note: "Nothing evaluated to export yet.", retry: true };
        exportComparison();
      } else if (format === "yaml") {
        downloadText(`${(activeTab?.title ?? "design").replace(/[^\w.-]+/g, "_")}.yaml`, effectiveYaml, "text/yaml");
      } else if (format === "data") await exportData();
      else if (format === "cli") await copyCli();
      else await share();
      if (format === "csv" || format === "yaml") toast(`Exported ${format.toUpperCase()}`);
    }
    return { done: true };
  };

  const switchBranch = (a: BranchAlt) =>
    editDoc((d) => ({
      ...d,
      baseYaml: mergePatch(d.baseYaml, a.patch),
      fieldOrigins: { ...d.fieldOrigins, ...Object.fromEntries(Object.keys(a.patch ?? {}).map((k) => [k, "clicked"])) },
      branches: d.branches.map((b) => ({ ...b, active: b.id === a.id })),
    }));

  const applyFix = (f: FeasibilityFix | string | { label: string; patch?: Record<string, unknown>; prompt?: string }) => {
    if (typeof f === "string") { askRef.current?.run(f); return; }
    if (f.patch && Object.keys(f.patch).length) {
      for (const [k, v] of Object.entries(f.patch)) setOverride(k, v, "clicked");
      toast(`Applied: ${f.label}`);
    } else if ("prompt" in f && f.prompt) {
      askRef.current?.run(f.prompt);
    } else {
      askRef.current?.run(f.label);
    }
  };

  const toggleBaseline = () => {
    if (baseline) { setBaseline(null); return; }
    if (!result) return;
    setBaseline({ yaml: effectiveYaml, result, name: activeTab?.title ?? "baseline" });
    toast(`Comparing to ${activeTab?.title}, as it is now`);
  };

  const resetDesign = () => {
    editDoc((d) => newDesignDoc(d.source, { sweepSpec: d.sweepSpec }));
    toast(`${activeTab?.title}: edits cleared`);
  };

  const share = async () => {
    const cfg = encodeShare({ base: baseYaml, overrides, origins: fieldOrigins, prompt: lastPromptRef.current, sweep: sweepSpec });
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

  const [exporting, setExporting] = useState(false);
  const exportData = async () => {
    const name = (activeTab?.title ?? "step").replace(/[^\w.-]+/g, "_");
    setExporting(true);
    try { downloadBlob(`${name}.zip`, await api.stepData(effectiveYaml)); }
    catch (e) { toast(`No data: ${(e as Error).message}`); }
    finally { setExporting(false); }
  };
  const exportComparison = () => { if (frontier.data?.series.length) downloadText("vlsr-comparison.csv", pointsCsv(frontier.data.series, (chip) => (chip.startsWith("chip:") ? qualityOf(presets?.chip_formats?.find((f) => f.id === formatOf(chip)), fModel, names.model)?.short : null)), "text/csv"); };

  const effectiveYamlRef = useRef(effectiveYaml);
  effectiveYamlRef.current = effectiveYaml;
  const runVerify = async () => {
    const yaml = effectiveYaml;
    const isFocused = () => effectiveYamlRef.current === yaml;
    const note = (message: string) => { if (isFocused()) setVerifyNote(message); else toast(message); };
    setVerifying({ message: "Starting HotSpot thermal solve…", progress: 0.05 });
    setVerifyNote(null);
    try {
      await api.verify(yaml, "hotspot", (ev) => {
        if (ev.stage === "done") {
          if (ev.result) {
            // Belongs to the configuration that was solved, whichever tab is open by now.
            putEvalCache(yaml, ev.result, true);
            if (isFocused()) setEvalHeld({ scope, res: ev.result });
          }
          note(ev.ok === false ? (ev.message ?? "Verification failed") : "Verified with HotSpot");
          setVerifying(null);
        } else if (ev.stage === "unavailable" || ev.stage === "error") {
          note(ev.message ?? "HotSpot unavailable");
          setVerifying(null);
        } else {
          setVerifying({ message: ev.message ?? ev.stage, progress: ev.progress ?? 0.3 });
        }
      });
    } catch (e) {
      note(`Verification failed: ${(e as Error).message}`);
    } finally {
      setVerifying(null);
    }
  };

  const doExtract = async (args: { file: File | null; text: string; kind: string }) => {
    setExtracting(true);
    setExtractError(null);
    try {
      const read = args.file && /\.(json|s?vh?|txt|md)$/i.test(args.file.name) ? await args.file.text() : args.text, what = attachedKind(args.file?.name ?? "pasted.txt", read);
      if (what === "verilog") { setExtractError("This is Verilog: a circuit, not a chip. In Circuits it goes into a multiply-add cell, is laid out and measured, and the chip is priced with it."); return; }
      if (what === "model") {
        const added = (await api.importConfig(read, args.file?.name ?? "")).model;
        setPresets((p) => p && { ...p, models: [...p.models.filter((m) => m.id !== added.id), added] });
        setAttachOpen(false);
        showOverview();
        setFModel(added.id);
        toast(`${modelLabel(added)}: ${modelFacts(added)}. Every page runs it now`);
        return;
      }
      const r = await api.extractDoc({ ...args, apiKey: settings.apiKey || undefined, provider: settings.provider });
      if (r.ok === false) { setExtractError(r.error ?? "Extraction failed"); return; }
      if (!r.config_yaml && !r.extractions?.length && !r.op_graph?.length) {
        setExtractError("Nothing recognized in this source. Try another source type, or paste the relevant part.");
        return;
      }
      setExtraction(r);
      setAttachOpen(false);
      setStageTab("extraction");
      // The extraction is a pane of a design, so bring one up when Overview is showing.
      if (view === "compare") {
        if (designTab) setDockLayout((prev) => openDesignInLayout(prev, designTab));
        else openDesign(scratch);
      }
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
      presetsRef.current = p;     // the edit below titles the tab from it
      if (kind === "hardware") {
        const id = r.id ?? name;
        editDoc((d) => ({
          ...d, baseYaml: setPath(d.baseYaml, "hardware.extends", id), fieldOrigins: { ...d.fieldOrigins, "hardware.extends": "clicked" },
        }));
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
      editDoc((d) => ({ ...d, baseYaml: setPath(d.baseYaml, "hardware", hw), fieldOrigins: { ...d.fieldOrigins, hardware: "explicit" } }));
      toast("Extracted hardware loaded as the base");
    } catch (e) {
      toast(`Couldn't load it: ${(e as Error).message}`);
    }
  };

  const baseModel = String(readPath(effectiveYaml, "workload.model") ?? "");

  /** Read a Hugging Face model's configuration and add it to the model list. */
  const importModel = useCallback(async (source: string, quiet = false): Promise<ModelEntry> => {
    const added = await api.importModel(source);
    const add = (p: PresetsResponse | null) => p && { ...p, models: [...p.models.filter((m) => m.id !== added.id), added] };
    if (added.imported) setPresets(add);
    if (!quiet) {
      const missed = added.unmodeled_fields?.length ? `. Not modeled: ${added.unmodeled_fields.map((f) => f.replace(/^text_config\./, "")).join(", ")}` : "";
      toast(`${modelLabel(added)}: ${modelFacts(added)}${missed}`);
    }
    return added;
  }, [toast]);

  // A shared design or an edited configuration may name a repository this server has not read since it started.
  const lookedUp = useRef(new Set<string>());
  useEffect(() => {
    if (!presets || !/^[\w.-]+\/[\w.-]+(?:@\S+)?$/.test(baseModel) || presets.models.some((m) => m.id === baseModel || m.path === baseModel)) return;
    if (lookedUp.current.has(baseModel)) return;
    lookedUp.current.add(baseModel);
    importModel(baseModel, true).catch(() => undefined);      // the evaluation reports what is wrong with it
  }, [presets, baseModel, importModel]);

  const onBaseModel = (id: string) => {
    if (id === "__custom") return;
    const m = presets?.models.find((x) => x.id === id);
    const cur = readPath(baseYaml, "workload.model");
    const value = typeof cur === "string" && presets?.models.some((x) => x.path === cur) && m?.path ? m.path : id;
    setOverride("workload.model", value, "clicked");
  };

  const askIndex = useMemo(() => buildIndex(presets?.hardware_presets ?? [], presets?.models ?? []), [presets]);
  const starters = EXAMPLES;

  // While a change is being evaluated the server's card still describes the previous formats.
  const precision = useMemo(() => {
    const card = result?.precision;
    if (!card || !evaluating) return card;
    const stated = (readPath(effectiveYaml, "workload.precision") ?? {}) as Partial<typeof card.values>;
    return { ...card, values: { ...card.values, ...stated } };
  }, [result, evaluating, effectiveYaml]);

  const highlight = useMemo(() => {
    if (!segment) return null;
    const seg = result?.binding_chain?.find((c) => c.id === segment);
    return seg ? new Set(seg.related_knobs ?? []) : null;
  }, [segment, result]);

  const numAt = (path: string): number | null => {
    const v = readPath(effectiveYaml, path);
    const n = typeof v === "number" ? v : typeof v === "string" && v.trim() ? Number(v) : NaN;
    return Number.isFinite(n) ? n : null;
  };
  const iPhase = String(readPath(effectiveYaml, "workload.phase") ?? "decode");
  const onOverview = view === "compare";
  // A chip spec sets nothing the strip does not, so a panel for it would be empty unless a sourced value was replaced.
  // The panel stays while any design on screen has parameters, so that moving the focus never moves the panes.
  const hasPanel = dockLayout.groups.some((g) => {
    const shown = g.tabs.find((t) => t.id === g.activeTabId)?.doc;
    return shown && (!isChipSpec(shown.baseYaml) || shown.overrides.some((o) => o.origin === "asserted"));
  });
  const sweepOver = (a: Assumption) => {
    const values = a.path === "workload.model" ? modelsToSweep(presets?.models ?? [], names.modelId(baseModel)) : sweepValuesFor(a);
    if (!values.length) { toast(`No sweep range for ${a.label}`); return; }
    editDoc((d) => ({ ...d, sweepSpec: { param: a.path, values } }));
    setStageTab("sweep");
    if (narrow) setRailOpen(false);
  };
  /** Make a swept value the design's own. The one it replaces stays among the swept values, to go back to. */
  const adoptSwept = (param: string, value: SweepValue) => {
    if (sweepSpec?.param === param) editDoc((d) => ({ ...d, sweepSpec }));
    if (param === "workload.model") onBaseModel(String(value));
    else setOverride(param, value);
  };
  /** Back to one value for a setting of the strip, the one the design has all along. */
  const stopSweep = () => {
    if (!sweepSpec) return;
    const now = currentValue(sweepSpec.param, effectiveYaml, names, result?.assumptions_card);
    setStageTab(lastTabRef.current);
    // "at batch 1" is where the design is, and "batch 1" what the strip goes back to.
    const own = now === undefined ? "one value" : atValue(sweepSpec.param, valueName(sweepSpec.param, now, names), cleanLabel(sweepSpec.param, sweepSpec.param)).replace(/^(at|with|in) /, "");
    toast(`Back to ${own}. The sweep is still in the Sweep tab.`);
  };
  /** While a setting is swept: which of its values a design's own numbers are for. */
  const numbersFor = (d: PaneData, yaml: string): string | null => {
    const now = d.sweepParam ? currentValue(d.sweepParam, yaml, names, d.result?.assumptions_card) : undefined;
    return now === undefined ? null : atValue(d.sweepParam!, valueName(d.sweepParam!, now, names), cleanLabel(d.sweepParam!, d.sweep?.param_label ?? d.sweepParam!));
  };
  const applyYaml = (yaml: string) => { editDoc((d) => ({ ...d, baseYaml: yaml, overrides: [], yamlDraft: null })); toast("Applied"); };

  const overviewWorkload: ShownWorkload = { model: fModel, phase: fPhase, context: fContext, batch: fBatch };

  /** What a click on a row of Overview opens. At peak batch, the row says which batch that is. */
  const rowDesign = (hw: HardwarePreset): { yaml: string; batch: number | null } => {
    const row = frontier.status === "current" ? frontier.data?.series.find((s) => s.id === hw.id) : undefined;
    const point = row ? summarizeSeries(row, fBatch).op : null;
    return {
      yaml: point?.config_yaml ?? presetYaml(hw, { model: fModel, phase: fPhase, context: fContext, batch: fBatch ?? 1 }),
      batch: fBatch ?? point?.batch ?? null,
    };
  };

  /**
   * Open a preset, or go to its tab. From Overview it runs what Overview shows, like a click on its row: a tab left on
   * another workload is brought up to date, which the returned notice says.
   */
  const openPreset = (hw: HardwarePreset, sweep: SweepSpec = null): string | null => {
    if (sweep) setStageTab("sweep");
    const open = findDesignTab(layoutRef.current, hw.id);
    const row = onOverview ? rowDesign(hw) : null;
    const wanted: ShownWorkload = { ...overviewWorkload, batch: row?.batch ?? null };
    const shown = open?.doc ? workloadOf(effectiveYamlOf(open.doc), names.modelId) : null;
    if (open && (!onOverview || (shown && sameWorkload(shown, wanted)))) {
      setDockLayout((prev) => {
        const next = openDesignInLayout(prev, findDesignTab(prev, hw.id) ?? open);
        return sweep ? updateDocInLayout(next, open.id, (d) => ({ ...d, sweepSpec: sweep }), titleFor) : next;
      });
      return null;
    }
    const yaml = row?.yaml
      ?? presetYaml(hw, { model: baseModel || fModel, phase: iPhase, context: numAt("workload.context") ?? fContext, batch: numAt("workload.batch") ?? 1 });
    openDesign(newDesignDoc(yaml, { sweepSpec: sweep }), { replace: true, quiet: true });
    if (!open) return null;
    return `now on Overview's workload: ${workloadText(workloadOf(yaml, names.modelId), names.model, true)}${open.doc && isEdited(open.doc) ? ". Its earlier edits were cleared" : ""}`;
  };

  const openAndTell = (hw: HardwarePreset) => {
    const note = openPreset(hw);
    if (note) toast(`${hw.name}: ${note}`);
  };

  // The strip above describes the pane in focus only, so panes that differ each say what they are for.
  const paneWorkloads = useMemo(() => {
    const badges = workloadBadges(dockLayout.groups.map((g) => {
      const shown = (g.tabs.find((t) => t.id === g.activeTabId) ?? g.tabs[0])?.doc;
      return shown ? workloadOf(effectiveYamlOf(shown), names.modelId) : overviewWorkload;
    }), names.model);
    return badges && new Map(dockLayout.groups.map((g, i) => [g.id, badges[i]]));
  }, [dockLayout.groups, presets, fModel, fPhase, fContext, fBatch]);

  return (
    <div className="flex h-dvh flex-col overflow-hidden bg-bg text-ink">
      <TopBar
        health={health}
        onBrand={showOverview}
        ask={<AskBar ref={askRef} index={askIndex} starters={starters} busy={compiling} onRun={runPrompt} />}
        onAttach={() => setAttachOpen(true)}
        settings={settings}
        setSettings={setSettings}
      />

      {/* Circuits has its own line, which is the design's: two of them could disagree. */}
      {activeTab?.kind === "design" && <WorkloadStrip
        models={presets?.models ?? []}
        model={onOverview ? fModel : (baseModel || fModel)}
        onChangeModel={(m) => {
          if (!onOverview) { onBaseModel(m); return; }
          pushCanvasSnapshot();
          setFModel(m);
        }}
        onImportModel={async (source) => (await importModel(source)).id}
        phase={onOverview ? fPhase : iPhase}
        onChangePhase={(ph) => {
          if (!onOverview) { setOverride("workload.phase", ph); return; }
          pushCanvasSnapshot();
          setFPhase(ph);
        }}
        context={onOverview ? fContext : (numAt("workload.context") ?? fContext)}
        onChangeContext={(c) => {
          if (!onOverview) { setOverride("workload.context", c); return; }
          pushCanvasSnapshot();
          setFContext(c);
        }}
        batch={onOverview ? fBatch : (numAt("workload.batch") ?? 1)}
        peak={onOverview}
        onChangeBatch={(b) => {
          if (!onOverview) { setOverride("workload.batch", b); return; }
          pushCanvasSnapshot();
          setFBatch(b);
        }}
        swept={onOverview ? null : sweptSetting(sweepSpec, effectiveYaml, names)}
        onStopSweep={stopSweep}
        loading={onOverview ? frontierLoading : evaluating}
      >
          <>
            {baseline ? (
              <Button variant="active" size="sm" onClick={toggleBaseline} title="Stop comparing to this design" aria-label={`Stop comparing to ${baseline.name}`}>
                <span className="max-w-[180px] truncate">vs {baseline.name}</span> <X className="h-3 w-3 shrink-0" />
              </Button>
            ) : (
              <Button variant="ghost" size="sm" onClick={toggleBaseline} disabled={!result || result.feasible === false || evaluating} title="Compare every design you open, and every change you make, to this one">
                <Pin className="h-3 w-3" /> <span className="max-sm:hidden">Set baseline</span>
              </Button>
            )}
            <Button variant="ghost" size="sm" onClick={() => void exportData()} disabled={!result || result.feasible === false || exporting} aria-label="Download data" title="Every table of this step as CSV and JSON"><Download className="h-3 w-3" /> <span className="max-[1100px]:hidden">{exporting ? "Preparing…" : "Data"}</span></Button>
            <Button variant="ghost" size="sm" onClick={() => void share()} aria-label="Share" title="Copy a link to this design"><Link2 className="h-3 w-3" /> <span className="max-[1100px]:hidden">Share</span></Button>
            <Button variant="ghost" size="sm" onClick={() => void copyCli()} aria-label="Copy CLI" title="Copy the command that reproduces this design"><Terminal className="h-3 w-3" /> <span className="max-[1100px]:hidden">Copy CLI</span></Button>
            <Button variant="ghost" size="sm" onClick={resetDesign} disabled={!isEdited(doc)} aria-label="Reset" title="Undo every change to this design"><RotateCcw className="h-3 w-3" /> <span className="max-[1100px]:hidden">Reset</span></Button>
          </>
      </WorkloadStrip>}
      <LinearProgress active={compiling} />

      <main className="flex min-h-0 w-full flex-1 flex-col overflow-hidden">
        {bootError && <ErrorBanner message={bootError} onRetry={() => window.location.reload()} />}

        <div className="relative flex min-h-0 w-full flex-1 overflow-hidden">
          <DockWorkspace
            layout={dockLayout}
            setLayout={setDockLayout}
            presets={presets}
            onSelectTab={(groupId: string, tab: DockTab) => {
              if (tab.kind === "stack") { if (!isCircuits(window.location.hash)) goTo("#circuits"); } else if (tab.kind === "compare") goTo("#overview");
              setDockLayout((prev) => ({
                ...prev,
                activeGroupId: groupId,
                groups: prev.groups.map((g) => (g.id === groupId ? { ...g, activeTabId: tab.id } : g)),
              }));
            }}
            onOpenPreset={openAndTell}
            paneWorkload={(id) => paneWorkloads?.get(id) ?? null}
            renderGroupBody={(group: DockGroup) => {
              const gTab = group.tabs.find((t) => t.id === group.activeTabId) ?? group.tabs[0];
              if (gTab?.kind === "stack") {
                return (
                  <Suspense fallback={<div className="grid flex-1 place-items-center text-[12px] text-ink-3">Loading…</div>}>
                    <Workbench dark={settings.theme === "dark"} />
                  </Suspense>
                );
              }
              if (!gTab || gTab.kind === "compare") {
                return (
                  <OverviewPage
                    chips={(presets?.hardware_presets ?? []).filter((h) => h.kind === "chip" && h.llm_ready !== false).map((h) => ({ id: chipOf(h.id).slice(5), name: h.name, facts: h.facts, proposal: h.proposal }))}
                    actions={(
                      <>
                        <Button variant={atPeak ? "active" : "ghost"} size="sm" onClick={() => setFBatch(atPeak ? thread.users : null)} aria-pressed={atPeak} title="Each chip at the number of users where its throughput is highest">Each at its best</Button>
                        <Button variant="ghost" size="sm" onClick={undoCanvas} disabled={!canvasHistory.length} aria-label="Undo" title="Undo the last change to Overview"><Undo2 className="h-3 w-3" /> <span className="max-[1100px]:hidden">Undo</span></Button>
                        <Button variant="ghost" size="sm" onClick={exportComparison} disabled={frontier.status === "stale" || !frontier.data?.series.length} aria-label="Download CSV" title="Every design and batch of the table and its charts as CSV"><Download className="h-3 w-3" /> <span className="max-[1100px]:hidden">CSV</span></Button>
                        <Button variant="ghost" size="sm" onClick={resetCanvas} disabled={!isCanvasModified} aria-label="Reset" title="Back to the opening comparison"><RotateCcw className="h-3 w-3" /> <span className="max-[1100px]:hidden">Reset</span></Button>
                      </>
                    )}
                    onOpenCircuits={(page) => {
                      const tab = findTab(layoutRef.current, (t) => t.kind === "stack");
                      goTo(`#stack-${page}`);
                      if (tab) setDockLayout((prev) => ({ ...prev, groups: prev.groups.map((g) => (g.tabs.some((t) => t.id === tab.id) ? { ...g, activeTabId: tab.id } : g)), activeGroupId: prev.groups.find((g) => g.tabs.some((t) => t.id === tab.id))!.id }));
                    }}
                  >
                    <FrontierView
                      data={frontierError && frontier.status === "stale" ? null : frontier.data}
                      loading={frontierLoading}
                      stale={frontier.status === "stale" && !frontierError}
                      error={frontierError}
                      onRetry={() => setFrontierNonce((n) => n + 1)}
                      view={frontierView}
                      onView={(patch) => setFrontierView((v) => ({ ...v, ...(typeof patch === "function" ? patch(v) : patch) }))}
                      scrollRef={frontierScrollRef}
                      slotsRef={frontierSlotsRef}
                      leadRef={leadRef}
                      phase={fPhase}
                      batch={fBatch}
                      presets={presets?.hardware_presets ?? []}
                      chipFormats={presets?.chip_formats}
                      knownResults={presets?.known_results}
                      context={fContext}
                      model={fModel}
                      modelName={names.model}
                      activeChips={fChips}
                      nameOf={titleFor}
                      onAddChip={(id, after) => {
                        pushCanvasSnapshot();
                        setFChips((prev) => {
                          if (prev.includes(id)) return prev;
                          const at = after ? prev.indexOf(after) + 1 : 0;
                          return at ? [...prev.slice(0, at), id, ...prev.slice(at)] : [...prev, id];
                        });
                      }}
                      onRemoveChip={(id) => {
                        pushCanvasSnapshot();
                        setFChips((prev) => (prev.length > 1 ? prev.filter((c) => c !== id) : prev));
                      }}
                      lens={fLens}
                      onChangeLens={setFLens}
                      yMetric={yMetric}
                      onChangeYMetric={(id) => { pushCanvasSnapshot(); setYMetric(id); }}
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
                      onAddFormula={(m, use) => {
                        pushCanvasSnapshot();
                        setCustomMetrics((prev) => (prev.some((x) => x.id === m.id) ? prev : [...prev, m]));
                        if (use === "plot") setYMetric(m.id);
                        else setPinnedMetrics((prev) => (prev.includes(m.id) ? prev : [...prev, m.id]));
                      }}
                      onInspectChip={inspectFrontierChip}
                      onExportData={exportComparison}
                    />
                  </OverviewPage>
                );
              }

              const doc = gTab.doc!;
              const live = gTab.id === designTab?.id;
              return (
                <DesignPane
                  doc={doc}
                  data={live ? inFocus : null}
                  sweeping={stageTab === "sweep"}
                  names={names}
                  baselineYaml={baseline?.yaml ?? null}
                >
                  {(d, yaml) => {
                    const note = processNote(yaml);
                    return (
                      <>
                        <BranchStrip alts={doc.branches} onSwitch={switchBranch} nameOf={titleFor} />
                        {note && <InfoBanner>{note}</InfoBanner>}
                        {d.result?.feasible === false && (
                          <RefusalBanner refusal={d.result} fixes={d.result.feasibility_fixes ?? []} onFix={applyFix} />
                        )}
                        {doc.unmodeled.length > 0 && <UnmodeledBanner items={doc.unmodeled} onFix={applyFix} />}
                        {d.error && <ErrorBanner message={d.error} onRetry={() => setEvalNonce((n) => n + 1)} />}

                        <MetricsStrip
                          result={d.result}
                          base={baseline?.result.headline ?? null}
                          baseName={baseline?.name}
                          baseFormats={baseline?.result.precision?.text}
                          at={numbersFor(d, yaml)}
                          evaluating={d.evaluating}
                          failed={d.error !== null}
                          hotspotAvailable={!!health?.backends?.hotspot}
                          onVerify={() => { setStageTab("thermal"); if (health?.backends?.hotspot) void runVerify(); }}
                          verifying={live && !!verifying}
                          verifyNote={live ? verifying?.message ?? verifyNote : null}
                        />

                        <div
                          className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden narrow:flex-none narrow:overflow-visible"
                          aria-busy={d.evaluating || undefined}
                        >
                          <PrimaryStage
                            tab={stageTab}
                            setTab={setStageTab}
                            result={d.result}
                            evaluating={d.evaluating}
                            failed={d.error !== null}
                            hardwareLabel={gTab.title}
                            sweep={d.sweep}
                            sweepStale={d.sweepStale}
                            sweepLoading={d.sweepLoading}
                            sweepError={d.sweepError}
                            sweepParam={d.sweepParam}
                            onSweep={sweepOver}
                            onSweepValues={(param, values) => editDoc((x) => ({ ...x, sweepSpec: { param, values } }))}
                            onUseValue={adoptSwept}
                            names={names}
                            models={presets?.models ?? []}
                            onImportModel={async (source) => (await importModel(source)).id}
                            baselineName={baseline?.name}
                            selectedSegment={live ? segment : null}
                            onSelectSegment={setSegment}
                            effectiveYaml={yaml}
                            yamlDraft={doc.yamlDraft}
                            onYamlDraft={(yamlDraft) => editDoc((x) => ({ ...x, yamlDraft }), gTab.id)}
                            onApplyYaml={applyYaml}
                            onAssert={(path, v, src) => setOverride(path, v, "asserted", src)}
                            extraction={extraction}
                            onAttach={() => setAttachOpen(true)}
                            onSavePreset={savePreset}
                            onTryHardware={tryHardware}
                            hosted={!!health?.hosted}
                            hotspotAvailable={!!health?.backends?.hotspot}
                            verifying={live && !!verifying}
                            verifyNote={live ? verifying?.message ?? verifyNote : null}
                            onVerify={() => void runVerify()}
                            onExportData={live ? () => void exportData() : undefined}
                            toast={toast}
                          />
                        </div>
                      </>
                    );
                  }}
                </DesignPane>
              );
            }}
          />

          {/* Workspace-level full-height resizable & collapsible Parameters inspector (tracks focused design tab) */}
          {hasPanel && (
            railOpen ? (
              <>
                {narrow ? (
                  <button type="button" tabIndex={-1} aria-label="Close Parameters inspector" onClick={() => setRailOpen(false)} className="absolute inset-0 z-30 bg-black/25 dark:bg-black/50" />
                ) : (
                  <ResizeHandle
                    direction="horizontal"
                    ariaLabel="Resize parameters inspector"
                    onDelta={(dx) => setRailWidth((w) => Math.max(220, Math.min(520, w - dx)))}
                    onReset={() => setRailWidth(300)}
                  />
                )}
                {/* On a narrow window the inspector slides over the results instead of squeezing them. */}
                <aside
                  style={narrow ? undefined : { width: railWidth }}
                  className={narrow
                    ? "absolute inset-y-0 right-0 z-40 flex w-[min(88%,340px)] flex-col border-l border-rule bg-bg shadow-[0_8px_24px_rgba(0,0,0,0.18)]"
                    : "flex shrink-0 flex-col bg-bg"}
                  aria-label="Parameters inspector"
                  onKeyDown={(e) => { if (narrow && e.key === "Escape") setRailOpen(false); }}
                >
                  <ControlsCard
                    designTitle={designTab?.title}
                    fixedHardware={isChipSpec(effectiveYaml)}
                    onCollapse={() => setRailOpen(false)}
                    overrides={overrides}
                    onRemoveOverride={removeOverride}
                    onClearOverrides={() => editDoc((d) => ({ ...d, overrides: [] }))}
                    assumptions={result?.assumptions_card ?? []}
                    provenance={result?.provenance ?? []}
                    fieldOrigins={fieldOrigins}
                    highlight={highlight}
                    evaluating={evaluating}
                    failed={evalError !== null}
                    onEdit={(path, v) => setOverride(path, v, "clicked")}
                    onSweep={sweepOver}
                    speculative={designHwId(effectiveYaml) === "fabric_speculative"}
                    toast={toast}
                    onAssert={(path, v, src) => { setOverride(path, v, "asserted", src); toast(`Asserted ${path}`); }}
                    sweepParam={sweepSpec?.param ?? null}
                    precision={precision}
                    onPrecision={(values) => { for (const [role, fmt] of Object.entries(values)) setOverride(`workload.precision.${role}`, fmt); }}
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

      {attachOpen && <AttachModal onCircuits={() => { setAttachOpen(false); setExtractError(null); goTo("#circuits"); }} onClose={() => { setAttachOpen(false); setExtractError(null); }} onSubmit={doExtract} busy={extracting} error={extractError} pdf={health?.pdf_extraction !== false} />}
      {toastMsg && (
        <div className="fixed right-4 bottom-4 z-50 max-w-[420px] rounded-md bg-ink px-3 py-2 text-[12px] text-bg shadow-[0_8px_24px_rgba(0,0,0,0.18)]" role="status" aria-live="polite">
          {toastMsg}
        </div>
      )}
    </div>
  );
}
