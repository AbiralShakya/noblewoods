import { useEffect, useMemo, useRef, useState, type DragEvent, type ReactNode } from "react";
import { Columns2, LayoutGrid, Plus, X } from "lucide-react";
import type { EvaluateResponse, HardwarePreset, PresetsResponse } from "../types";
import * as api from "../api";
import { designHwId, effectiveYamlOf, type DesignDoc } from "../designDoc";
import { presetGroups } from "../presetGroups";
import { processNote } from "../labels";
import { useMediaQuery } from "../util";
import { ErrorBanner, InfoBanner, RefusalBanner } from "./Banners";
import { MetricsStrip } from "./Kpis";
import { PrimaryStage, type StageTab } from "./PrimaryStage";
import { ResizeHandle, UiPopover, cn, pressable, rovingKeys } from "./ui/primitives";

export interface DockTab {
  id: string;
  kind: "compare" | "design";
  title: string;
  hwId?: string;
  pinned?: boolean;
  /** The design this tab shows, edits included. Every design tab has one. */
  doc?: DesignDoc;
}

export interface DockGroup {
  id: string;
  tabs: DockTab[];
  activeTabId: string;
}

export type DockZone = "left" | "right" | "bottom" | "center";

export interface DockLayout {
  groups: DockGroup[];
  splitDir: "horizontal" | "vertical";
  splitRatio: number;
  activeGroupId: string;
}

export function initialDockLayout(): DockLayout {
  return {
    groups: [
      {
        id: "g1",
        tabs: [{ id: "compare", kind: "compare", title: "Overview", pinned: true }],
        activeTabId: "compare",
      },
    ],
    splitDir: "horizontal",
    splitRatio: 0.5,
    activeGroupId: "g1",
  };
}

/** Open or focus a design tab in the active group (or keep Compare if docked on one side). */
export function openDesignInLayout(layout: DockLayout, tab: DockTab): DockLayout {
  // If already open in any group, focus it.
  for (const g of layout.groups) {
    if (g.tabs.some((t) => t.id === tab.id)) {
      return {
        ...layout,
        activeGroupId: g.id,
        groups: layout.groups.map((grp) =>
          grp.id === g.id
            ? {
                ...grp,
                activeTabId: tab.id,
                tabs: grp.tabs.map((t) => (t.id === tab.id ? { ...t, ...tab } : t)),
              }
            : grp,
        ),
      };
    }
  }
  // If split and one group only has Compare while the other has designs, open into the design group.
  let targetGroupId = layout.activeGroupId;
  if (layout.groups.length === 2) {
    const activeGrp = layout.groups.find((g) => g.id === layout.activeGroupId);
    const otherGrp = layout.groups.find((g) => g.id !== layout.activeGroupId);
    if (activeGrp && otherGrp && activeGrp.tabs.length === 1 && activeGrp.tabs[0].kind === "compare") {
      targetGroupId = otherGrp.id;
    }
  }
  return {
    ...layout,
    activeGroupId: targetGroupId,
    groups: layout.groups.map((g) =>
      g.id === targetGroupId ? { ...g, tabs: [...g.tabs, tab], activeTabId: tab.id } : g,
    ),
  };
}

export function findTab(layout: DockLayout, match: (t: DockTab) => boolean): DockTab | undefined {
  for (const g of layout.groups) {
    const tab = g.tabs.find(match);
    if (tab) return tab;
  }
  return undefined;
}

/** The open tab for a hardware id, if any: one tab per hardware. */
export function findDesignTab(layout: DockLayout, hwId: string): DockTab | undefined {
  return findTab(layout, (t) => t.kind === "design" && t.hwId === hwId);
}

/**
 * Show a design in its tab, opening one if needed. Opening the configuration a tab already came from keeps that tab's
 * edits unless `replace` is set; a different configuration always replaces them.
 */
export function openDocInLayout(
  layout: DockLayout,
  doc: DesignDoc,
  opts: { title: string; hwId?: string; replace?: boolean },
): DockLayout {
  const hwId = opts.hwId ?? designHwId(doc.baseYaml);
  const open = findDesignTab(layout, hwId);
  let id = open?.id ?? `design:${hwId}`;
  // A tab whose hardware was edited keeps its id, so the plain id may already be taken by another design.
  for (let n = 2; !open && findTab(layout, (t) => t.id === id); n++) id = `design:${hwId}:${n}`;
  const kept = !opts.replace && open?.doc?.source === doc.source ? open.doc : doc;
  return openDesignInLayout(layout, { id, kind: "design", hwId, title: opts.title, doc: kept });
}

/** Edit the design of one tab. An edit that changes the hardware renames the tab, so its title names the chip it shows. */
export function updateDocInLayout(
  layout: DockLayout,
  tabId: string,
  edit: (doc: DesignDoc) => DesignDoc,
  titleFor: (hwId: string) => string,
): DockLayout {
  return {
    ...layout,
    groups: layout.groups.map((g) => ({
      ...g,
      tabs: g.tabs.map((t) => {
        if (t.id !== tabId || !t.doc) return t;
        const doc = edit(t.doc);
        if (doc === t.doc) return t;
        if (doc.baseYaml === t.doc.baseYaml && doc.overrides === t.doc.overrides) return { ...t, doc };
        const hwId = designHwId(effectiveYamlOf(doc));
        if (hwId === designHwId(effectiveYamlOf(t.doc))) return { ...t, doc };
        return { ...t, doc, hwId, title: titleFor(hwId) };
      }),
    })),
  };
}

/** Focus the pinned Compare tab wherever it lives. */
export function focusCompareInLayout(layout: DockLayout): DockLayout {
  for (const g of layout.groups) {
    if (g.tabs.some((t) => t.id === "compare")) {
      return {
        ...layout,
        activeGroupId: g.id,
        groups: layout.groups.map((grp) => (grp.id === g.id ? { ...grp, activeTabId: "compare" } : grp)),
      };
    }
  }
  return layout;
}

/** Close a tab by id; collapses empty split group automatically. */
export function closeTabInLayout(layout: DockLayout, groupId: string, tabId: string): DockLayout {
  const nextGroups = layout.groups
    .map((g) => {
      if (g.id !== groupId) return g;
      const target = g.tabs.find((t) => t.id === tabId);
      if (!target || target.pinned) return g;
      const tabs = g.tabs.filter((t) => t.id !== tabId);
      const activeTabId = g.activeTabId === tabId ? (tabs[tabs.length - 1]?.id ?? "") : g.activeTabId;
      return { ...g, tabs, activeTabId };
    })
    .filter((g) => g.tabs.length > 0);

  if (!nextGroups.length) return initialDockLayout();
  const activeGroupId = nextGroups.some((g) => g.id === layout.activeGroupId)
    ? layout.activeGroupId
    : nextGroups[0].id;
  return { ...layout, groups: nextGroups, activeGroupId };
}

/** Dock a dragged tab onto a target group's zone (left/right/bottom splits; center moves). */
export function dockTabInLayout(
  layout: DockLayout,
  fromGroupId: string,
  tabId: string,
  toGroupId: string,
  zone: DockZone,
): DockLayout {
  const srcGroup = layout.groups.find((g) => g.id === fromGroupId);
  const tab = srcGroup?.tabs.find((t) => t.id === tabId);
  if (!srcGroup || !tab) return layout;

  // Can't split a group that only has 1 tab into itself.
  if (fromGroupId === toGroupId && srcGroup.tabs.length <= 1) return layout;

  if (zone === "center") {
    if (fromGroupId === toGroupId) return layout;
    const stripped = layout.groups
      .map((g) => {
        if (g.id === fromGroupId) {
          const tabs = g.tabs.filter((t) => t.id !== tabId);
          return { ...g, tabs, activeTabId: g.activeTabId === tabId ? (tabs[tabs.length - 1]?.id ?? "") : g.activeTabId };
        }
        if (g.id === toGroupId) {
          return { ...g, tabs: [...g.tabs, tab], activeTabId: tab.id };
        }
        return g;
      })
      .filter((g) => g.tabs.length > 0);
    return { ...layout, groups: stripped, activeGroupId: toGroupId };
  }

  // Split: remove tab from source group and place it in a new (or secondary) group.
  const remainingSrcTabs = srcGroup.tabs.filter((t) => t.id !== tabId);
  const newGroupId = fromGroupId === "g1" ? "g2" : "g1";
  const newDir: "horizontal" | "vertical" = zone === "bottom" ? "vertical" : "horizontal";

  if (layout.groups.length === 1) {
    const kept: DockGroup = {
      id: srcGroup.id,
      tabs: remainingSrcTabs,
      activeTabId: srcGroup.activeTabId === tabId ? (remainingSrcTabs[remainingSrcTabs.length - 1]?.id ?? "") : srcGroup.activeTabId,
    };
    const created: DockGroup = { id: newGroupId, tabs: [tab], activeTabId: tab.id };
    const ordered = zone === "left" ? [created, kept] : [kept, created];
    return { groups: ordered, splitDir: newDir, splitRatio: 0.5, activeGroupId: created.id };
  }

  const otherGroup = layout.groups.find((g) => g.id !== fromGroupId);
  if (!otherGroup) return layout;
  // The dragged tab is its whole pane: the pane itself moves to that edge. Merging it would leave nothing to split.
  if (remainingSrcTabs.length === 0) {
    return {
      ...layout,
      groups: zone === "left" ? [srcGroup, otherGroup] : [otherGroup, srcGroup],
      splitDir: newDir,
      splitRatio: 0.5,
      activeGroupId: srcGroup.id,
    };
  }

  // Already 2 groups: move the dragged tab into the other group and adopt the drop direction.
  const updatedSrc: DockGroup = {
    ...srcGroup,
    tabs: remainingSrcTabs,
    activeTabId: srcGroup.activeTabId === tabId ? (remainingSrcTabs[remainingSrcTabs.length - 1]?.id ?? "") : srcGroup.activeTabId,
  };
  const updatedOther: DockGroup = {
    ...otherGroup,
    tabs: otherGroup.tabs.some((t) => t.id === tab.id) ? otherGroup.tabs : [...otherGroup.tabs, tab],
    activeTabId: tab.id,
  };
  const nextGroups = [updatedSrc, updatedOther].filter((g) => g.tabs.length > 0);
  if (nextGroups.length === 2 && zone === "left" && nextGroups[1].id === updatedOther.id) {
    nextGroups.reverse();
  }
  return { ...layout, groups: nextGroups, splitDir: newDir, activeGroupId: updatedOther.id };
}

/** Smallest pane, in px, that still shows whole metrics and stage controls. */
const MIN_PANE = { horizontal: 280, vertical: 200 };

/** Keep both panes usable while the divider moves; in a window too small for two such panes, split it evenly. */
export function clampSplitRatio(ratio: number, totalPx: number, dir: DockLayout["splitDir"]): number {
  const min = Math.min(0.5, Math.max(0.22, MIN_PANE[dir] / Math.max(1, totalPx)));
  return Math.max(min, Math.min(1 - min, ratio));
}

/* ---------------- Secondary docked design pane (live independent evaluation) ---------------- */

export function SecondaryDesignPane({
  tab,
  hosted,
  hotspotAvailable,
  onFocusPane,
  onYamlDraft,
  toast,
}: {
  tab: DockTab;
  hosted: boolean;
  hotspotAvailable: boolean;
  onFocusPane: () => void;
  onYamlDraft: (draft: string | null) => void;
  toast: (msg: string) => void;
}) {
  const [stageTab, setStageTab] = useState<StageTab>("bottleneck");
  const [segment, setSegment] = useState<string | null>(null);
  const [result, setResult] = useState<EvaluateResponse | null>(null);
  const [evaluating, setEvaluating] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const yaml = useMemo(() => (tab.doc ? effectiveYamlOf(tab.doc) : ""), [tab.doc?.baseYaml, tab.doc?.overrides]);
  const note = useMemo(() => processNote(yaml), [yaml]);
  // The numbers of the last configuration say nothing about one that was rejected.
  const fail = (message: string) => { setResult(null); setError(message); };

  useEffect(() => {
    const ctl = new AbortController();
    setEvaluating(true);
    setError(null);
    api.evaluate(yaml, {}, ctl.signal, false)
      .then((res) => {
        if (ctl.signal.aborted) return;
        if (res.ok === false && res.error) fail(res.error);
        else setResult(res);
      })
      .catch((e: Error) => { if (!ctl.signal.aborted) fail(e.message); })
      .finally(() => { if (!ctl.signal.aborted) setEvaluating(false); });
    return () => { ctl.abort(); };
  }, [yaml]);

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden narrow:overflow-y-auto" onMouseDown={onFocusPane}>
      {note && <InfoBanner>{note}</InfoBanner>}
      {error && <ErrorBanner message={error} />}
      {result?.feasible === false && <RefusalBanner reason={result.refusal_reason ?? "This configuration cannot be built as specified."} fixes={[]} onFix={() => undefined} />}
      <MetricsStrip failed={error !== null} result={result} base={null} evaluating={evaluating} hotspotAvailable={hotspotAvailable} onVerify={() => setStageTab("thermal")} verifying={false} verifyNote={null} />
      <PrimaryStage
        tab={stageTab}
        setTab={setStageTab}
        result={result}
        evaluating={evaluating}
        failed={error !== null}
        hardwareLabel={tab.title}
        sweep={null}
        sweepLoading={false}
        sweepError={null}
        selectedSegment={segment}
        onSelectSegment={setSegment}
        effectiveYaml={yaml}
        yamlDraft={tab.doc?.yamlDraft ?? null}
        onYamlDraft={onYamlDraft}
        onApplyYaml={() => onFocusPane()}
        onAssert={() => onFocusPane()}
        extraction={null}
        onAttach={() => undefined}
        onSavePreset={async () => undefined}
        onTryHardware={() => undefined}
        hosted={hosted}
        hotspotAvailable={hotspotAvailable}
        toast={toast}
      />
    </div>
  );
}

/* ---------------- Dockable Workbench Container ---------------- */

export function DockWorkspace({
  layout,
  setLayout,
  presets,
  onSelectTab,
  onOpenPreset,
  renderGroupBody,
}: {
  layout: DockLayout;
  setLayout: (updater: DockLayout | ((prev: DockLayout) => DockLayout)) => void;
  presets: PresetsResponse | null;
  onSelectTab: (groupId: string, tab: DockTab) => void;
  onOpenPreset: (hw: HardwarePreset) => void;
  renderGroupBody: (group: DockGroup, isActiveGroup: boolean) => ReactNode;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  // Side by side, two designs would be too thin to read on a phone.
  const phone = useMediaQuery("(max-width: 640px)");
  const splitDir = phone ? "vertical" : layout.splitDir;
  const [dragInfo, setDragInfo] = useState<{ fromGroupId: string; tabId: string } | null>(null);
  const [dropTarget, setDropTarget] = useState<{ groupId: string; zone: DockZone } | null>(null);

  const computeZone = (e: DragEvent<HTMLDivElement>, groupId: string): DockZone => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = (e.clientX - rect.left) / Math.max(rect.width, 1);
    const y = (e.clientY - rect.top) / Math.max(rect.height, 1);
    if (x > 0.72) return "right";
    if (x < 0.28) return "left";
    if (y > 0.72) return "bottom";
    return layout.groups.length === 1 && groupId === layout.groups[0].id ? "right" : "center";
  };

  const handleResizeSplit = (deltaPx: number) => {
    const el = containerRef.current;
    if (!el) return;
    const total = splitDir === "horizontal" ? el.clientWidth : el.clientHeight;
    if (total <= 0) return;
    setLayout((prev) => ({
      ...prev,
      splitRatio: clampSplitRatio(clampSplitRatio(prev.splitRatio, total, splitDir) + deltaPx / total, total, splitDir),
    }));
  };

  const renderGroup = (group: DockGroup, idx: number) => {
    const isActiveGroup = group.id === layout.activeGroupId;
    const isSplit = layout.groups.length === 2;
    const canSplitTab = group.tabs.length > 1;
    const activeDrop = dropTarget && dropTarget.groupId === group.id ? dropTarget.zone : null;

    const style = isSplit
      ? {
          flexBasis: `${(idx === 0 ? layout.splitRatio : 1 - layout.splitRatio) * 100}%`,
          flexGrow: 0,
          flexShrink: 1,
          // The stored ratio may come from a wider window.
          [splitDir === "horizontal" ? "minWidth" : "minHeight"]: `min(${MIN_PANE[splitDir]}px, 50%)`,
        }
      : { flex: 1 };

    return (
      <div
        key={group.id}
        style={style}
        className="relative flex min-h-0 min-w-0 flex-col overflow-hidden bg-bg"
        onDragOver={(e) => {
          if (!dragInfo) return;
          e.preventDefault();
          e.dataTransfer.dropEffect = "move";
          const zone = computeZone(e, group.id);
          if (dragInfo.fromGroupId === group.id && group.tabs.length <= 1) {
            setDropTarget(null);
            return;
          }
          setDropTarget({ groupId: group.id, zone });
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node)) {
            setDropTarget((cur) => (cur?.groupId === group.id ? null : cur));
          }
        }}
        onDrop={(e) => {
          e.preventDefault();
          if (dragInfo && dropTarget && dropTarget.groupId === group.id) {
            setLayout((prev) => dockTabInLayout(prev, dragInfo.fromGroupId, dragInfo.tabId, group.id, dropTarget.zone));
          }
          setDragInfo(null);
          setDropTarget(null);
        }}
      >
        {/* Window tab bar */}
        <div
          className={cn(
            "flex h-8 shrink-0 items-stretch justify-between border-b border-rule bg-shell",
            isSplit && isActiveGroup && "border-t-2 border-t-accent",
          )}
        >
          <div className="flex min-w-0 flex-1 items-stretch overflow-x-auto">
            <div role="tablist" aria-label="Open designs" className="flex items-stretch" onKeyDown={rovingKeys("tab")}>
            {group.tabs.map((tab) => {
              const active = group.activeTabId === tab.id;
              return (
                <div
                  key={tab.id}
                  role="tab"
                  aria-selected={active}
                  {...pressable(() => onSelectTab(group.id, tab))}
                  tabIndex={active ? 0 : -1}
                  draggable
                  onDragStart={(e) => {
                    e.dataTransfer.effectAllowed = "move";
                    e.dataTransfer.setData("text/plain", tab.id);
                    setDragInfo({ fromGroupId: group.id, tabId: tab.id });
                  }}
                  onDragEnd={() => {
                    setDragInfo(null);
                    setDropTarget(null);
                  }}
                  onClick={() => onSelectTab(group.id, tab)}
                  title="Click to focus · Drag to right/left/bottom edge to dock split-screen"
                  className={cn(
                    "group/tab flex max-w-[220px] shrink-0 cursor-grab items-center gap-1.5 border-r border-rule px-2.5 text-[11.5px] select-none transition-colors active:cursor-grabbing",
                    active
                      ? "bg-bg font-medium text-ink shadow-[inset_0_-1px_0_var(--bg)]"
                      : "bg-shell text-ink-2 hover:bg-hover/60 hover:text-ink",
                  )}
                >
                  {tab.kind === "compare" && <LayoutGrid className="h-3 w-3 shrink-0 text-ink-3" />}
                  <span className="truncate">{tab.title}</span>
                  {canSplitTab && active && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setLayout((prev) => dockTabInLayout(prev, group.id, tab.id, group.id, "right"));
                      }}
                      title="Split right (or drag tab to any edge)"
                      aria-label={`Split ${tab.title} right`}
                      className="rounded p-0.5 text-ink-3 opacity-0 transition-opacity hover:bg-hover hover:text-ink group-hover/tab:opacity-100 focus-visible:opacity-100 touch:opacity-100"
                    >
                      <Columns2 className="h-3 w-3" />
                    </button>
                  )}
                  {!tab.pinned && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setLayout((prev) => closeTabInLayout(prev, group.id, tab.id));
                      }}
                      aria-label={`Close ${tab.title}`}
                      className="rounded p-0.5 text-ink-3 hover:bg-hover hover:text-ink"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  )}
                </div>
              );
            })}
            </div>

            {/* + Open design tab */}
            <OpenDesignPopover presets={presets} onOpen={onOpenPreset} />
          </div>

          {!isSplit && group.tabs.length > 1 && (
            <span className="hidden shrink-0 items-center pr-2.5 text-[10.5px] text-ink-3 md:inline-flex">
              Drag any tab to an edge to split
            </span>
          )}
        </div>

        {/* Pane content */}
        <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
          {renderGroupBody(group, isActiveGroup)}
        </div>

        {/* Cadence / IDE-style translucent docking preview overlay */}
        {activeDrop && (
          <div className="pointer-events-none absolute inset-0 z-30">
            <div
              className={cn(
                "absolute flex items-center justify-center rounded-sm border-2 border-accent bg-accent/15 text-[12px] font-medium text-accent backdrop-blur-[1px] transition-all",
                activeDrop === "right" && "inset-y-2 right-2 left-1/2",
                activeDrop === "left" && "inset-y-2 right-1/2 left-2",
                activeDrop === "bottom" && "inset-x-2 top-1/2 bottom-2",
                activeDrop === "center" && "inset-2",
              )}
            >
              <span className="rounded bg-bg/95 px-2.5 py-1 shadow-sm">
                {activeDrop === "right" && "Dock Right"}
                {activeDrop === "left" && "Dock Left"}
                {activeDrop === "bottom" && "Dock Bottom"}
                {activeDrop === "center" && "Move to Pane"}
              </span>
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <div
      ref={containerRef}
      className={cn(
        "flex min-h-0 w-full flex-1 overflow-hidden",
        splitDir === "horizontal" ? "flex-row" : "flex-col",
      )}
    >
      {layout.groups.length === 1 ? (
        renderGroup(layout.groups[0], 0)
      ) : (
        <>
          {renderGroup(layout.groups[0], 0)}
          <ResizeHandle
            direction={splitDir}
            ariaLabel="Resize docked panes"
            onDelta={handleResizeSplit}
            onReset={() => setLayout((prev) => ({ ...prev, splitRatio: 0.5 }))}
          />
          {renderGroup(layout.groups[1], 1)}
        </>
      )}
    </div>
  );
}

function OpenDesignPopover({ presets, onOpen }: { presets: PresetsResponse | null; onOpen: (hw: HardwarePreset) => void }) {
  const [open, setOpen] = useState(false);
  const items = presets?.hardware_presets ?? [];
  const groups = useMemo(() => presetGroups(items), [items]);
  return (
    <UiPopover
      open={open}
      onOpenChange={setOpen}
      width="w-[270px]"
      trigger={
        <button
          type="button"
          title="Open another design window tab"
          aria-label="Open design tab"
          className="inline-flex h-full shrink-0 items-center justify-center px-2 text-ink-3 hover:bg-hover hover:text-ink"
        >
          <Plus className="h-3.5 w-3.5" />
        </button>
      }
    >
      <div className="px-2 py-1 text-[10.5px] font-medium text-ink-3">Open design in new tab</div>
      <div className="max-h-[300px] overflow-auto">
        {groups.map((g) => (
          <div key={g.label} role="group" aria-label={g.label} className="pb-1">
            <div className="px-2 pt-1 pb-0.5 text-[10.5px] font-medium text-ink-3">{g.label}</div>
            {g.options.map((o) => (
              <button
                key={o.value}
                type="button"
                disabled={o.disabled}
                title={o.sub}
                onClick={() => { onOpen(items.find((h) => h.id === o.value)!); setOpen(false); }}
                className="block w-full truncate rounded px-2 py-1.5 text-left text-[12px] text-ink hover:bg-hover disabled:cursor-not-allowed disabled:text-ink-3 disabled:hover:bg-transparent"
              >
                {o.label}
              </button>
            ))}
          </div>
        ))}
      </div>
    </UiPopover>
  );
}
