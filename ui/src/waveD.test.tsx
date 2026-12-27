/// <reference types="vite/client" />
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { parse } from "yaml";
import wse3 from "../../vlsr/presets/hw/real/cerebras_wse3.yaml?raw";
import { ON_DIE_MAIN_MEMORY, computeDieCount } from "./archClassifier";
import { buildIndex, designsStarting } from "./ask";
import { metricById, parseCanvasIntent } from "./canvasPrompt";
import { baseColumns, compareColumns, leadDesign, sortDesigns } from "./compareTable";
import { CompareTable, type CompareRow } from "./components/CompareTable";
import { WorkloadBadge } from "./components/DockWorkspace";
import { EdaScalingPlot } from "./components/EdaWaveformPlot";
import { LensBar } from "./components/FrontierView";
import { impactBadge } from "./components/LeftRail";
import { PrimaryStage, type StageTab } from "./components/PrimaryStage";
import { newDesignDoc, presetYaml, sameWorkload, workloadBadges, workloadOf, workloadText, type ShownWorkload } from "./designDoc";
import { summarizeSeries } from "./frontierSummary";
import { MIN_BAR, activeSort, barColumn, barScale, regionGap } from "./lensBars";
import { segmentDetail } from "./parts";
import type { EvaluateResponse, FrontierPoint, FrontierSeries, HardwarePreset } from "./types";

const none = () => undefined;
const NAMES = { modelId: (m: string) => m, model: (id: string) => id, design: (id: string) => id };
const point = (over: Partial<FrontierPoint>): FrontierPoint => ({
  chip_id: "x", chip_name: "x", chip_short: "x", batch: 1, feasible: true, chips: 1, installed_chips: 1, config_yaml: "", ...over,
});
const row = (id: string, over: Partial<FrontierPoint> = {}): CompareRow =>
  ({ id, name: id, short: id, idx: 0, removable: true, sum: summarizeSeries({ id, name: id, short: id, points: [point(over)] }) });
const text = (html: string) => html.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim();

beforeEach(() => { vi.stubGlobal("window", { innerHeight: 900, matchMedia: () => ({ matches: false }) }); });
afterEach(() => { vi.unstubAllGlobals(); });

describe("curves on Overview", () => {
  const curve = (id: string, efficiency: number | null): FrontierSeries => ({
    id, name: id, short: id,
    points: [1, 4].map((batch) => point({ chip_id: id, batch, throughput_tps: 100 * batch, interactivity_tps: 100 / batch, tok_s_per_w: efficiency && efficiency * batch })),
  });
  const plot = (hoverChip: string | null, hidden: string[] = []) => renderToStaticMarkup(
    <EdaScalingPlot
      series={[curve("a", 1), curve("b", 2), curve("wse", null)]} hidden={new Set(hidden)} hoverChip={hoverChip} onHoverChip={none} onInspectChip={none}
      metric={metricById("tok_s_per_w")} phase="decode" colorIndex={() => 0} shownBatch={() => 4} axisMenu={null} onPlotThroughput={() => undefined}
    />,
  );
  // The legend's key for the Pareto band is drawn at the same strength.
  const faded = (html: string) => (html.match(/<(?:g|text)[^>]*opacity="0\.16"/g) ?? []).length;

  it("fades the others only behind a curve that is drawn", () => {
    expect(faded(plot(null))).toBe(0);
    expect(faded(plot("a"))).toBeGreaterThan(0);
    expect(faded(plot("a", ["a"])), "just hidden, still under the pointer").toBe(0);
    expect(faded(plot("wse")), "no value for this metric").toBe(0);
    expect(faded(plot("groq")), "cannot run").toBe(0);
  });
});

it("offers something to plot where no design reports the metric", () => {
  const show = (id: string, tok_s_per_w: number | null) => renderToStaticMarkup(
    <EdaScalingPlot
      series={[{ id: "a", name: "a", short: "MI300X", points: [point({ throughput_tps: 100, interactivity_tps: 100, tok_s_per_w })] }]} hidden={new Set()} hoverChip={null} onHoverChip={none} onInspectChip={none}
      metric={metricById(id)} phase="decode" colorIndex={() => 0} shownBatch={() => 1} axisMenu={null} onPlotThroughput={none}
    />,
  );
  expect(text(show("tok_s_per_w", null))).toBe("No tok/s/W value reported for MI300X. Plot throughput instead");
  expect(show("tok_s_per_w", 2)).not.toContain("Plot throughput instead");
  expect(show("throughput_tps", null)).not.toContain("Plot throughput instead");
});

describe("the workload of a tab", () => {
  const W: ShownWorkload = { model: "qwen3_8b", phase: "decode", context: 4096, batch: 1 };
  const preset: HardwarePreset = { id: "nvidia_b200", name: "NVIDIA B200" };
  const yaml = (w: Partial<ShownWorkload>) => presetYaml(preset, { ...W, ...w } as never);
  const name = (id: string) => ({ qwen3_8b: "Qwen3-8B", llama3_1_8b: "Llama-3.1-8B" })[id] ?? id;

  it("tells a tab left on another model, phase, context or batch from one that is up to date", () => {
    expect(workloadOf(yaml({}))).toEqual(W);
    for (const change of [{ model: "llama3_1_8b" }, { phase: "prefill" }, { context: 16384 }, { batch: 64 }]) {
      expect(sameWorkload(workloadOf(yaml(change)), W), JSON.stringify(change)).toBe(false);
    }
    expect(sameWorkload(workloadOf(yaml({ batch: 64 })), { ...W, batch: null }), "peak takes any batch").toBe(true);
    expect(sameWorkload(workloadOf(yaml({ model: "models/q.yaml" }), (m) => (m === "models/q.yaml" ? "qwen3_8b" : m)), W)).toBe(true);
    expect(workloadOf(newDesignDoc("hardware: fabric_hbm\n").baseYaml)).toEqual({ model: "", phase: "decode", context: null, batch: 1 });
  });

  it("is said by docked panes exactly when they differ", () => {
    expect(workloadBadges([W], name)).toBeNull();
    expect(workloadBadges([W, { ...W }], name)).toBeNull();
    expect(workloadBadges([W, { ...W, batch: null }], name)).toBeNull();
    expect(workloadBadges([W, { ...W, model: "llama3_1_8b" }], name)).toMatchObject([{ text: "Qwen3-8B · decode · 4K", batch: null }, { text: "Llama-3.1-8B · decode · 4K" }]);
    expect(workloadBadges([W, { ...W, batch: 64 }], name)).toMatchObject([{ batch: "batch 1", batchOnly: true }, { batch: "batch 64", batchOnly: true }]);
    expect(workloadBadges([W, { ...W, phase: "prefill", batch: 64 }], name)).toMatchObject([{ batch: "batch 1", batchOnly: false }, { text: "Qwen3-8B · prefill · 4K", batch: "batch 64" }]);
    expect(workloadText({ ...W, batch: null }, name, true)).toContain("peak batch");
    expect(renderToStaticMarkup(<WorkloadBadge text="Qwen3-8B · decode · 4K" batch="batch 4" batchOnly />)).toContain(">Qwen3-8B · decode · 4K<");
  });
});

const inspect = (tab: StageTab, result: Partial<EvaluateResponse>, yaml = "") => renderToStaticMarkup(
  <PrimaryStage
    tab={tab} setTab={none} result={{ ok: true, ...result }} sweep={null} sweepLoading={false} sweepError={null} onSweep={none} selectedSegment={null}
    onSelectSegment={none} effectiveYaml={yaml} onApplyYaml={none} yamlDraft={null} onYamlDraft={none} onAssert={none} extraction={null} onAttach={none}
    onSavePreset={async () => undefined} onTryHardware={none} hosted={false} toast={none} onSweepValues={none} onUseValue={none} names={NAMES} models={[]}
    onImportModel={async () => ""}
  />,
);
const on = (hw: string, mm2: number, raw: Record<string, unknown> = {}): Partial<EvaluateResponse> =>
  ({ resolved_yaml: `hardware:\n  extends: ${hw}\n`, headline: { die_area_mm2: mm2 }, raw_summary: { dies: [], ...raw } });

describe("the Area tab", () => {
  it.each([["nvidia_b200", 1600, 2], ["amd_mi300x", 880, 8], ["intel_gaudi3", 1300, 2]])("gives the area of %s to all of its dies", (hw, mm2, dies) => {
    const said = text(inspect("package", on(hw, mm2)));
    expect(said).toContain(`${mm2.toLocaleString()} mm² of compute silicon across ${dies} compute dies`);
    expect(said).not.toMatch(/one die/i);
  });

  it("still says one die where there is one", () => {
    expect(text(inspect("package", on("nvidia_a100_sxm4_80gb", 826)))).toContain("One die is 826 mm²");
  });

  it("totals the regions over every die", () => {
    const split = { snapshot: { area_breakdown: { compute_mm2: 600, sram_mm2: 200, other_mm2: 200, total_die_mm2: 1000 } } };
    const two = on("custom", 1000, { ...split, dies: [{ role: "logic", count: 2 }, { role: "io", count: 1 }] });
    expect(computeDieCount({ ok: true, ...two })).toBe(2);
    expect(text(inspect("package", two))).toContain("All 2 compute dies");
    expect(text(inspect("package", on("custom", 1000, { ...split, dies: [{ role: "logic", count: 1 }] })))).toContain("One die");
  });
});

it("lets a long link in the Thermal table break instead of widening it", () => {
  const url = `https://example.com/${"x".repeat(120)}`;
  const html = inspect("thermal", on("nvidia_b200", 1600, { thermal: { status: "unchecked", unchecked_reason: "no limit", unchecked_detail: url } }));
  expect(html.split("<td").find((c) => c.includes(url))).toContain("[overflow-wrap:anywhere]");
});

describe("what a bottleneck is described as", () => {
  const COLLECTIVE = "All-reduce & inter-chip collective communication";
  it("keeps chip-to-chip words for chip-to-chip traffic", () => {
    expect(segmentDetail({ label: "Interconnect (logic controller to bank)", detail: COLLECTIVE })).toBe("Data transfer over the logic controller to bank path");
    expect(segmentDetail({ label: "Chip-to-chip interconnect", detail: COLLECTIVE })).toBe(COLLECTIVE);
    expect(segmentDetail({ label: "Matrix arrays", detail: "matmul" })).toBe("matmul");
  });

  it("does not offer ranks as a setting of a chip that has none", () => {
    const chain = [{ id: "i", label: "Interconnect (logic controller to bank)", detail: COLLECTIVE, share_pct: 77, related_knobs: ["workload.parallelism.tp", "workload.batch"] }];
    const html = (hw: string) => inspect("bottleneck", { ...on(hw, 840), binding_chain: chain }, `hardware:\n  extends: ${hw}\n`);
    expect(html("chip:nw45_vlsr")).toContain("Set by workload.batch");
    expect(html("chip:nw45_vlsr")).not.toMatch(/parallelism|collective/);
    expect(html("fabric_hbm")).toContain("Set by workload.parallelism.tp, workload.batch");
  });
});

describe("bars", () => {
  const AREAS = [46225, 1600, 880, 840, 201.6];

  it("keep the other designs readable beside a wafer, which is cut short and marked", () => {
    const s = barScale(AREAS);
    expect(AREAS.map(s.isCut)).toEqual([true, false, false, false, false]);
    expect(s.fraction(46225)).toBe(1);
    expect(s.fraction(1600)).toBeLessThan(1);
    expect(s.fraction(880) / s.fraction(201.6)).toBeCloseTo(880 / 201.6);
    expect(s.fraction(201.6) * 400).toBeGreaterThan(24);
    expect(barScale([46225, 43740, 880, 840, 201]).isCut(43740)).toBe(true);
  });

  it("are all to scale where no value stands apart", () => {
    for (const values of [[880, 840, 201.6], [7700, 4096, 4096, 150], [46225, 840], [5], []]) {
      const s = barScale(values);
      expect(s.anyCut, String(values)).toBe(false);
      if (values.length) expect(s.fraction(values[0])).toBe(1);
    }
  });

  it("draw every region at any width", () => {
    const nw7 = row("nw7", { die_area_mm2: 201.6, area_breakdown: { compute_mm2: 51.4, sram_mm2: 5.7, other_mm2: 144.5 } });
    const bar = (values: number[]) => renderToStaticMarkup(<LensBar lens="area" row={nw7} scale={barScale(values)} hidden={false} room={560} />);
    const tiny = bar([46225, 201.6]);
    expect(tiny).toContain(`min-width:${MIN_BAR}px`);
    expect(tiny).toContain("gap:0");
    expect(bar([880, 840, 201.6])).toContain("gap:2px");
    expect([regionGap(10), regionGap(100)]).toEqual([0, 2]);
  });

  it("say what a design with SRAM for main memory runs from", () => {
    const spec = parse(wse3);
    const sram = spec.memory.find((m: { name: string }) => m.name === "sram");
    const cores = 900_000;
    expect(ON_DIE_MAIN_MEMORY.cerebras_wse3.capacity_gb).toBeCloseTo((parseFloat(sram.capacity) * 1024 * cores) / 1e9, 3);
    expect(ON_DIE_MAIN_MEMORY.cerebras_wse3.bandwidth_gb_s / 1e6).toBeCloseTo((parseFloat(sram.bandwidth) * cores) / 1e6, 3);
    const bar = (id: string) => text(renderToStaticMarkup(
      <LensBar lens="memory" row={row(id, { memory_bw_gb_s: 150, memory_cap_gb: 1.2e6, memory_tech: "hybrid_dram_flash" })} scale={barScale([150])} hidden={false} room={560} />,
    ));
    expect(bar("cerebras_wse3")).toContain("Runs from on-die SRAM: 44.2 GB, 21 PB/s");
    expect(bar("fabric_hbm")).not.toContain("SRAM");
  });
});

describe("sorting by what the bars draw", () => {
  const listed = compareColumns({ phase: "decode", plotted: null, pinned: [], custom: [] });
  const without = (...ids: string[]) => listed.filter((c) => !ids.includes(c.id));

  it("never leaves the rows in an order that no header shows", () => {
    const power = barColumn("power_thermal");
    expect(activeSort("power", without("power"), power)).toBe(power.id);
    expect(activeSort("throughput", without("power"), power)).toBe("throughput");
    expect(activeSort("memCap", without("memBw", "memCap"), barColumn("memory"))).toBe("memBw");
    expect(activeSort("area", without("area"), barColumn("area"))).toBe("area");
    // Back in the table, the bars' sort is the sort by the column that took their place.
    expect(activeSort(power.id, listed, null)).toBe("power");
    expect(activeSort("name", without("area"), barColumn("area"))).toBe("name");
  });

  it("orders Power by one chip, the bar, and not by the system", () => {
    const rows = [["eight", 330, 1290], ["one", 460, 460]].map(([id, chip, system]) => {
      const s = { id: String(id), name: String(id), short: String(id), points: [point({ power_w: Number(chip), system_power_w: Number(system) })] };
      return { s, sum: summarizeSeries(s) };
    });
    const order = (key: string, column = barColumn("power_thermal")) => sortDesigns(rows, key, false, [...baseColumns(), column]).map((r) => r.s.id);
    expect(order("chipPower")).toEqual(["one", "eight"]);
    expect(order("power")).toEqual(["eight", "one"]);
  });

  it("has a header with an arrow", () => {
    const html = renderToStaticMarkup(
      <CompareTable
        rows={[row("a")]} columns={without("area")} rowHeight={90} nameWidth={300} baselineId={null} hidden={new Set()} hoverId={null} sortKey="area" sortAsc={false}
        busy={false} onSort={none} onHover={none} onToggle={none} onBaseline={none} onRemove={none} onInspect={none} onRemoveColumn={none} addColumn={null}
        lens={() => null} lensColumn={barColumn("area")} lensSort
      />,
    );
    expect(html).toContain('aria-sort="descending"');
    expect(html).toContain('aria-label="Sort by Die area, mm²: descending"');
  });
});

it("names what stops a setting one step further, Too large only for memory", () => {
  const badge = (impact_label: string, impact_category?: string) => impactBadge({ path: "p", label: "p", value: 4, impact_label, impact_category })?.text;
  expect(badge("batch 1→2: becomes infeasible: out of memory", "memory")).toBe("2: Too large");
  expect(badge("TP 4→8: becomes infeasible", "topology")).toBe("8: Cannot be split");
  expect(badge("clock 1→2: becomes infeasible", "thermal")).toBe("2: Too hot");
  expect(badge("arrays 4→8: becomes infeasible", "geometry")).toBe("8: Infeasible");
  expect(badge("becomes infeasible", "power")).toBe("Infeasible");
  expect(badge("TP 4→8: not evaluated", "unavailable")).toBeUndefined();
  expect(badge("batch 1→2: +66% tok/s")).toBe("+66%");
});

it("sweeps the baseline or else the top row, never whichever design was added first", () => {
  const rows = [row("top"), row("first_added"), row("broken", { feasible: false })];
  expect(leadDesign(rows, null)).toEqual({ id: "top", is: "top row" });
  expect(leadDesign(rows, "first_added")).toEqual({ id: "first_added", is: "baseline" });
  expect(leadDesign(rows, "broken")?.id).toBe("top");
  expect(leadDesign([], null)).toBeNull();
});

describe("prompts read without the server", () => {
  const read = (q: string) => parseCanvasIntent(q, [], []);

  it.each([
    ["plot energy", "energy_j_per_token"], ["plot energy per token", "energy_j_per_token"], ["plot energy/token", "energy_j_per_token"],
    ["plot power", "power_w"], ["plot power density", "power_density_w_mm2"], ["plot throughput", "throughput_tps"], ["plot area density", "tok_s_per_mm2"],
    ["plot memory share of energy", "energy_mem_pct"], ["plot energy-delay", "energy_delay"], ["plot power efficiency", "tok_s_per_w"],
  ])("%s", (q, id) => {
    expect(read(q)).toMatchObject({ handled: true, setYAxis: id, pinMetrics: [id] });
  });

  it("opens the lens for what has no curve, and leaves a design request alone", () => {
    expect(read("plot area")).toMatchObject({ handled: true, setLens: "area" });
    expect(read("plot area").setYAxis).toBeUndefined();
    expect(read("plot memory").setLens).toBe("memory");
    expect(read("a low power chip").handled).toBe(false);
  });

  it("lists the designs a name could be, and never guesses", () => {
    const index = buildIndex([
      { id: "chip:nw45_vlsr", name: "nw45_vlsr (45 nm)", aliases: ["nw45_vlsr"] }, { id: "chip:nw45_final", name: "nw45_final (45 nm)", aliases: ["nw45_final"] },
      { id: "tenstorrent_blackhole_p150", name: "Tenstorrent Blackhole p150", aliases: ["Blackhole"] },
      { id: "google_tpu_v4", name: "Google TPU v4", aliases: ["TPU v4"], llm_ready: false },
    ], []);
    const starting = (q: string) => designsStarting(q, index).map((e) => e.text);
    expect(starting("nw45")).toEqual(["nw45_vlsr", "nw45_final"]);
    expect(starting("nw45_v")).toEqual(["nw45_vlsr"]);
    expect(starting("black")).toEqual(["Blackhole"]);
    for (const q of ["nw45_vlsr", "google", "a faster chip", "nw"]) expect(starting(q), q).toEqual([]);
  });
});
