import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { baseColumns } from "./compareTable";
import { CompareTable, type About, type CompareRow } from "./components/CompareTable";
import { summarizeSeries } from "./frontierSummary";
import { orderKept, orderLine, orderText } from "./orderKept";

const OURS = [1.04, 1.1, 1.22], BOUGHT = [1.29];

describe("the order of two designs under an error of each side's own", () => {
  it("counts fewer scenarios as that error grows, and says so in one line", () => {
    const kept = orderKept(491.3, 305.6, OURS, OURS)!;
    expect(kept).toEqual([{ side: 1.04, atMost: 100 }, { side: 1.1, atMost: 99 }, { side: 1.22, atMost: 95 }]);
    expect(orderText(kept)).toBe("Order kept in at most 100, 99, 95 of 100 scenarios at x1.04, x1.10, x1.22 a side");
    expect(orderKept(305.6, 491.3, OURS, OURS)).toEqual(kept);
  });
  it("gives machines for sale their one measured size, also beside a chip of ours", () => {
    expect(orderKept(1.81, 1, BOUGHT, BOUGHT)).toEqual([{ side: 1.29, atMost: 95 }]);
    expect(orderKept(2, 1, BOUGHT, OURS)!.map((k) => k.side)).toEqual(OURS);
  });
  it("puts speed and energy on one line", () => {
    expect(orderLine(orderKept(351.2, 305.6, OURS, OURS), orderKept(0.1735, 0.1868, OURS, OURS))).toBe("Order kept in at most, of 100 scenarios: speed 99, 84, 68; energy 90, 70, 60 (own error x1.04, x1.10, x1.22 a side)");
    expect(orderLine(null, null)).toBeNull();
  });
  it("says nothing about equal numbers, missing ones and designs whose error is not known", () => {
    for (const args of [[2, 2, OURS, OURS], [null, 2, OURS, OURS], [2, 1, undefined, OURS]] as const) expect(orderKept(args[0], args[1], args[2] as number[], args[3] as number[])).toBeNull();
  });
});

it("stands in a design's row while another one is the baseline", () => {
  const row = (id: string, throughput_tps: number): CompareRow => ({
    id, name: id, short: id, idx: 0, removable: true,
    sum: summarizeSeries({ id, name: id, short: id, points: [{ chip_id: id, chip_name: id, chip_short: id, batch: 16, feasible: true, chips: 1, installed_chips: 1, config_yaml: "", throughput_tps, energy_j_per_token: 0.18 }] }),
  });
  const about = new Map<string, About>([["a", { sides: OURS }], ["b", { sides: OURS }]]);
  const none = () => undefined;
  const html = (baselineId: string | null) => renderToStaticMarkup(
    <CompareTable rows={[row("a", 305.6), row("b", 351.2)]} about={about} columns={baseColumns()} rowHeight={90} nameWidth={300} baselineId={baselineId} hidden={new Set()} hoverId={null} sortKey="throughput"
      sortAsc={false} busy={false} onSort={none} onHover={none} onToggle={none} onBaseline={none} onRemove={none} onInspect={none} onRemoveColumn={none} addColumn={null} />);
  expect(html("a").match(/Order kept in at most, of 100 scenarios: speed 99, 84, 68 \(own error x1.04, x1.10, x1.22 a side\)/g)).toHaveLength(1);
  expect(html("a"), "the energies are equal: no verdict").not.toContain("energy 5");
  expect(html(null)).not.toContain("Order kept");
});
