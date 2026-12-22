import { useState, type ReactNode } from "react";
import { makeFormulaMetric, type MetricDef, type MetricId } from "../canvasPrompt";
import { Button, Input, MenuSelect } from "./ui/primitives";

const FORMULA_NAMES = ["throughput", "interactivity", "power", "area", "energy", "step_ms", "mem_bw", "mem_cap"];

/** Pick a metric from a list, or write one. The chart's Y axis and the table's extra columns both use it. */
export function MetricPicker({ ariaLabel, value = "", metrics, onPick, onFormula, trigger, bare, className, align }: {
  ariaLabel: string;
  value?: MetricId;
  metrics: MetricDef[];
  onPick: (id: MetricId) => void;
  onFormula: (m: MetricDef) => void;
  trigger: ReactNode;
  bare?: boolean;
  className?: string;
  align?: "start" | "end";
}) {
  return (
    <MenuSelect
      ariaLabel={ariaLabel}
      value={value}
      onChange={onPick}
      options={metrics.map((m) => ({ value: m.id, label: m.label }))}
      searchable
      triggerLabel={trigger}
      bare={bare}
      className={className}
      align={align}
      footer={(close) => <FormulaForm onAdd={(m) => { onFormula(m); close(); }} />}
    />
  );
}

function FormulaForm({ onAdd }: { onAdd: (m: MetricDef) => void }) {
  const [draft, setDraft] = useState("");
  const [bad, setBad] = useState(false);
  const submit = () => {
    const built = makeFormulaMetric(draft);
    if (built) onAdd(built);
    else setBad(true);
  };
  return (
    <div className="flex flex-col gap-1.5">
      <span className="text-[11px] text-ink-3">Or write a formula</span>
      <div className="flex gap-1.5">
        <Input
          aria-label="Formula"
          aria-invalid={bad || undefined}
          value={draft}
          onChange={(e) => { setDraft(e.target.value); setBad(false); }}
          onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); submit(); } }}
          placeholder="throughput / (power * area)"
          className="num text-[11.5px]"
        />
        <Button variant="primary" onClick={submit} disabled={!draft.trim()}>Add</Button>
      </div>
      {bad && <div role="alert" className="text-[11px] text-danger">Not a formula. Use + − * / ^ ( ) and the names below.</div>}
      <div className="flex flex-wrap gap-1">
        {FORMULA_NAMES.map((n) => (
          <button key={n} type="button" onClick={() => setDraft((d) => (d ? `${d} ${n}` : n))} className="num h-6 rounded border border-rule px-1.5 text-[10.5px] text-ink-2 hover:border-rule-strong hover:text-ink">
            {n}
          </button>
        ))}
      </div>
    </div>
  );
}
