import { useEffect, useMemo, useState } from "react";
import { Activity, ChevronDown, ChevronRight, Copy, Download, PanelRightClose, RotateCcw } from "lucide-react";
import type { Assumption, PrecisionCard, PrecisionRole, PrecisionValues, ProvenanceRow } from "../types";
import type { Override } from "../config";
import { coerce, editText, formatValue, withCurrent } from "../config";
import { limitBadge } from "../feasibility";
import { cleanLabel, panelGroups } from "../parameters";
import { MAX_LOOKAHEAD, SPEC_DECODE_DEFAULT, SPEC_STUDY_COMMAND, SPEC_STUDY_FILE, clampSpec, specStudyYaml, tokensPerRound, type SpecDecode } from "../specDecode";
import { copyText, downloadText, useLocalStorage } from "../util";
import { Button, IconButton, LinearProgress, cn } from "./ui/primitives";

interface Props {
  overrides: Override[];
  onRemoveOverride: (path: string, origin: Override["origin"]) => void;
  onClearOverrides: () => void;
  assumptions: Assumption[];
  provenance: ProvenanceRow[];
  fieldOrigins: Record<string, string>;
  highlight: Set<string> | null;
  evaluating?: boolean;
  /** The evaluation failed, so there are no parameters to list. */
  failed?: boolean;
  onEdit: (path: string, value: unknown) => void;
  onSweep: (a: Assumption) => void;
  onAssert: (path: string, value: unknown, source: string) => void;
  sweepParam: string | null;
  /** Formats in effect and on offer; absent until the design has been evaluated. */
  precision?: PrecisionCard;
  onPrecision: (values: Partial<PrecisionValues>) => void;
  designTitle?: string;
  onCollapse?: () => void;
  /** A bundled chip states its own hardware. */
  fixedHardware?: boolean;
  /** The design is the speculative-decode fabric. */
  speculative?: boolean;
  toast: (msg: string) => void;
}

/** What one step of a setting does: the change in throughput or, where the design stops running, what stops it. */
export function impactBadge(a: Assumption): { text: string; tone: "good" | "bad" } | null {
  const raw = a.impact_label;
  if (a.impact_category === "unavailable") return null;      // the step was not evaluated, so there is nothing to say
  if (a.impact_category) {
    const to = /→\s*([^\s:]+)\s*:/.exec(raw ?? "")?.[1];      // "TP 4→8: becomes infeasible" is about 8, not the 4 in effect
    return { text: [to, limitBadge(a.impact_category)].filter(Boolean).join(": "), tone: "bad" };
  }
  if (raw) {
    const m = raw.match(/([+\-−]?\d+(?:\.\d+)?%)/);
    if (m) {
      const t = m[1].replace("−", "-");
      if (/^[+-]?0(?:\.0+)?%$/.test(t)) return null;     // no effect is not worth a badge
      return { text: t, tone: t.startsWith("-") ? "bad" : "good" };
    }
  }
  if (a.impact_pct != null && Number.isFinite(a.impact_pct)) {
    const v = Math.round(a.impact_pct);
    return v === 0 ? null : { text: `${v > 0 ? "+" : ""}${v}%`, tone: v > 0 ? "good" : "bad" };
  }
  return null;
}

/** Right-hand Parameters inspector rail. */
export function ControlsCard(p: Props) {
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({ Other: true });

  const groups = useMemo(() => panelGroups(p.assumptions), [p.assumptions]);

  const nonAssertedOverrides = p.overrides.filter((o) => o.origin !== "asserted");

  return (
    <div className="flex h-full min-h-0 flex-col bg-bg text-[12px]" aria-label="Parameters">
      <div className="flex h-8 shrink-0 items-center justify-between gap-2 border-b border-rule bg-shell px-3">
        <div className="flex min-w-0 items-baseline gap-1.5">
          <span className="shrink-0 text-[11.5px] font-medium text-ink">Parameters</span>
          {p.designTitle && (
            <span className="truncate text-[11px] text-ink-3">· {p.designTitle}</span>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          {p.overrides.length > 0 && (
            <button type="button" onClick={p.onClearOverrides} className="hit inline-flex items-center gap-1 text-[11px] text-accent hover:underline">
              <RotateCcw className="h-3 w-3" /> Reset ({p.overrides.length})
            </button>
          )}
          {p.onCollapse && (
            <IconButton label="Collapse Parameters inspector" onClick={p.onCollapse} className="-mr-1">
              <PanelRightClose className="h-3.5 w-3.5" />
            </IconButton>
          )}
        </div>
      </div>
      <LinearProgress active={Boolean(p.evaluating)} />

      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
        {p.speculative && <SpeculativeSection toast={p.toast} />}
        {!groups.length ? (
          <div className={cn("px-3 py-6 text-center text-[11.5px] text-ink-3", p.evaluating && "vlsr-late")}>
            {p.evaluating ? "Loading parameters…" : p.failed ? "Parameters appear once the design is evaluated." : p.fixedHardware ? "This chip's hardware is fixed. Its workload is set in the bar above." : "No editable parameters for this design."}
          </div>
        ) : (
          groups.map((g) => {
            const closed = !!collapsed[g.name];
            return (
              <section key={g.name} className="border-b border-rule">
                <button
                  type="button"
                  onClick={() => setCollapsed((c) => ({ ...c, [g.name]: !c[g.name] }))}
                  className="flex h-8 w-full items-center gap-1 px-3 text-left text-[11.5px] font-medium text-ink-2 hover:text-ink"
                  aria-expanded={!closed}
                >
                  {closed ? <ChevronRight className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                  {g.name}
                  <span className="ml-1 font-normal text-ink-3">{g.items.length}</span>
                </button>
                {!closed && (
                  <div className="pb-1">
                    {g.items.map((a) => (
                      <ParamRow
                        key={a.path}
                        a={a}
                        override={nonAssertedOverrides.find((o) => o.path === a.path)}
                        highlighted={!!p.highlight?.has(a.path)}
                        sweeping={p.sweepParam === a.path}
                        onEdit={p.onEdit}
                        onSweep={p.onSweep}
                        onReset={(o) => p.onRemoveOverride(o.path, o.origin)}
                      />
                    ))}
                  </div>
                )}
              </section>
            );
          })
        )}

        {p.precision && <PrecisionSection card={p.precision} onChange={p.onPrecision} />}

        {p.overrides.some((o) => o.origin === "asserted") && (
          <section className="px-3 py-2.5">
            <div className="mb-1.5 text-[11.5px] font-medium text-ink-2">Asserted values</div>
            <div className="flex flex-col gap-1">
              {p.overrides.filter((o) => o.origin === "asserted").map((o) => (
                <div key={`a:${o.path}`} className="flex items-center justify-between gap-2 text-[11.5px]">
                  <span className="num truncate text-ink-2" title={o.source ?? o.path}>{o.path}</span>
                  <span className="num shrink-0 text-ink">{formatValue(o.value)}</span>
                  <IconButton label={`Remove the value asserted for ${o.path}`} onClick={() => p.onRemoveOverride(o.path, o.origin)} className="-my-1 -mr-1.5 hover:text-danger">
                    <RotateCcw className="h-3 w-3" />
                  </IconButton>
                </div>
              ))}
            </div>
          </section>
        )}
      </div>
    </div>
  );
}

/**
 * Settings of a draft-and-verify round. The workbench evaluates one model per design, so these shape a study for the
 * command line and never the numbers on screen.
 */
function SpeculativeSection({ toast }: { toast: (msg: string) => void }) {
  const [stored, setStored] = useLocalStorage<SpecDecode>("vlsr.specDecode", SPEC_DECODE_DEFAULT);
  const spec = clampSpec(stored);
  const set = (patch: Partial<SpecDecode>) => setStored((cur) => clampSpec({ ...cur, ...patch }));
  return (
    <section className="flex flex-col gap-2 border-b border-rule px-3 py-2.5" aria-label="Speculative decode">
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-[11.5px] font-medium text-ink-2">Speculative decode</span>
        <span className="text-[11px] text-ink-3" title="Expected output tokens one request gains per round, the verifier's own token included">
          <span className="num text-ink">{tokensPerRound(spec).toFixed(2)}</span> tokens / round
        </span>
      </div>
      <SpecSlider label="Lookahead" value={spec.lookahead} min={1} max={MAX_LOOKAHEAD} step={1} show={String(spec.lookahead)} onChange={(lookahead) => set({ lookahead })} />
      <SpecSlider label="Acceptance" value={spec.acceptance} min={0} max={1} step={0.05} show={`${Math.round(spec.acceptance * 100)}%`} onChange={(acceptance) => set({ acceptance: Number(acceptance.toFixed(2)) })} />
      <p className="m-0 text-[11px] leading-snug text-ink-3">
        Results here are plain decode. To price a draft-and-verify round (Llama 68M drafting for Llama 2 7B), download the study and run <code className="num text-ink-2">{SPEC_STUDY_COMMAND}</code>.
      </p>
      <div className="flex flex-wrap gap-1.5">
        <Button size="sm" onClick={() => { downloadText(SPEC_STUDY_FILE, specStudyYaml(spec), "text/yaml"); toast(`Downloaded ${SPEC_STUDY_FILE}`); }}><Download className="h-3 w-3" /> Study</Button>
        <Button size="sm" variant="ghost" onClick={() => void copyText(SPEC_STUDY_COMMAND).then((ok) => toast(ok ? "Copied the command" : "Copy failed"))}><Copy className="h-3 w-3" /> Command</Button>
      </div>
    </section>
  );
}

function SpecSlider({ label, value, min, max, step, show, onChange }: { label: string; value: number; min: number; max: number; step: number; show: string; onChange: (v: number) => void }) {
  return (
    <label className="grid grid-cols-[76px_1fr_36px] items-center gap-2 text-[12px] text-ink-2">
      {label}
      <input type="range" min={min} max={max} step={step} value={value} aria-valuetext={show} onChange={(e) => onChange(Number(e.target.value))} className="-my-1 h-6 min-w-0 cursor-pointer accent-[var(--accent)]" />
      <span className="num text-right text-[11.5px] text-ink">{show}</span>
    </label>
  );
}

const PRECISION_ROLES: Array<[PrecisionRole, string]> = [
  ["weights", "Weights"], ["activations", "Activations"], ["kv_cache", "KV cache"], ["compute", "Compute"],
];
const SELECT = "num h-6 w-full cursor-pointer rounded-[5px] border border-rule bg-raised px-1.5 text-[11.5px] text-ink outline-none hover:border-rule-strong focus:border-accent";

/** One menu for the whole design, with a format per role behind "By role". */
function PrecisionSection({ card, onChange }: { card: PrecisionCard; onChange: (v: Partial<PrecisionValues>) => void }) {
  const [byRole, setByRole] = useState(false);
  const name = (f: string) => card.labels[f] ?? f.toUpperCase();
  const preset = card.presets.findIndex((x) => PRECISION_ROLES.every(([r]) => x.values[r] === card.values[r]));
  const summary = PRECISION_ROLES.map(([r, label]) => `${label} ${name(card.values[r])}`).join(" · ");
  if (card.fixed) {
    return (
      <section className="flex items-center justify-between gap-2 border-b border-rule px-3 py-2" title={summary}>
        <span className="text-[11.5px] font-medium text-ink-2">Precision</span>
        <span className="text-[11.5px] text-ink-3"><span className="num text-ink">{name(card.values.weights)}</span> · set by the chip spec</span>
      </section>
    );
  }
  return (
    <section className="border-b border-rule px-3 py-2" aria-label="Precision">
      <div className="mb-1 flex items-center justify-between">
        <span className="text-[11.5px] font-medium text-ink-2">Precision</span>
        <button type="button" onClick={() => setByRole((v) => !v)} aria-expanded={byRole} className="hit inline-flex items-center gap-0.5 text-[11px] text-ink-3 hover:text-ink">
          By role {byRole ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
        </button>
      </div>
      <select
        aria-label="Precision"
        title={summary}
        value={preset}
        onChange={(e) => { const x = card.presets[Number(e.target.value)]; if (x) onChange(x.values); }}
        className={SELECT}
      >
        {preset < 0 && <option value={-1}>Custom</option>}
        {card.presets.map((x, i) => <option key={x.label} value={i}>{x.label}</option>)}
      </select>
      {byRole && (
        <div className="mt-1.5 grid grid-cols-[80px_1fr] items-center gap-x-2 gap-y-1">
          {PRECISION_ROLES.map(([role, label]) => (
            <label key={role} className="contents">
              <span className="text-[11.5px] text-ink-2">{label}</span>
              <select aria-label={`${label} precision`} value={card.values[role]} onChange={(e) => onChange({ [role]: e.target.value })} className={SELECT}>
                {withCurrent(card.options[role] ?? [], card.values[role]).map((f) => <option key={f} value={f}>{name(f)}</option>)}
              </select>
            </label>
          ))}
        </div>
      )}
    </section>
  );
}

function ParamRow({
  a, override, highlighted, sweeping, onEdit, onSweep, onReset,
}: {
  a: Assumption;
  override?: Override;
  highlighted: boolean;
  sweeping: boolean;
  onEdit: (path: string, value: unknown) => void;
  onSweep: (a: Assumption) => void;
  onReset: (o: Override) => void;
}) {
  const val = override ? override.value : a.value;
  const label = cleanLabel(a.path, a.label);
  const badge = impactBadge(a);
  const opts = a.options?.length ? withCurrent(a.options, val) : [];
  const numeric = typeof a.value === "number";
  const hasRange = numeric && a.min != null && a.max != null && a.max > a.min;
  const canSweep = a.sweepable !== false && (opts.length > 1 || numeric);

  return (
    <div
      className={cn(
        "group flex flex-col gap-1 px-3 py-1.5 hover:bg-shell",
        highlighted && "bg-warn-soft hover:bg-warn-soft",
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <span className={cn("min-w-0 truncate text-[12px]", override ? "font-medium text-ink" : "text-ink-2")} title={`${a.path}${a.provenance ? ` — ${a.provenance}` : ""}`}>
          {override && <span className="mr-1 inline-block h-1.5 w-1.5 rounded-full bg-accent align-middle" aria-label="overridden" />}
          {label}
        </span>
        <div className="flex shrink-0 items-center gap-1">
          {badge && (
            <span
              title={a.impact_label ? `${a.impact_label}${a.impact_category ? ". Sweep it to see why" : ""}` : "Sensitivity of throughput to this parameter"}
              className={cn(
                "num rounded px-1 text-[10.5px]",
                badge.tone === "good" ? "bg-ok-soft text-ok" : "bg-danger-soft text-danger",
              )}
            >
              {badge.text}
            </span>
          )}
          <span className="-my-1 -mr-1.5 flex empty:hidden">
            {override && (
              <IconButton label={`Reset ${label} to the preset value`} onClick={() => onReset(override)}>
                <RotateCcw className="h-3 w-3" />
              </IconButton>
            )}
            {canSweep && (
              <IconButton label={`Sweep ${label}`} reveal={!sweeping} onClick={() => onSweep(a)} className={sweeping ? "bg-accent-soft text-accent" : undefined}>
                <Activity className="h-3 w-3" />
              </IconButton>
            )}
          </span>
        </div>
      </div>

      {opts.length > 0 ? (
        <select
          aria-label={label}
          value={String(val)}
          onChange={(e) => onEdit(a.path, coerce(e.target.value, a.value))}
          className="num h-6 w-full cursor-pointer rounded-[5px] border border-rule bg-raised px-1.5 text-[11.5px] text-ink outline-none hover:border-rule-strong focus:border-accent"
        >
          {opts.map((opt) => <option key={String(opt)} value={String(opt)}>{String(opt)}</option>)}
        </select>
      ) : typeof val === "boolean" ? (
        <label className="flex h-6 cursor-pointer items-center gap-2 text-[11.5px] text-ink-2">
          <input type="checkbox" checked={val} onChange={(e) => onEdit(a.path, e.target.checked)} className="h-3.5 w-3.5 accent-[var(--accent)]" />
          <span className="num">{val ? "on" : "off"}</span>
        </label>
      ) : hasRange ? (
        <RangeField a={a} value={Number(val)} onCommit={(v) => onEdit(a.path, v)} />
      ) : (
        <TextField a={a} value={val} label={label} onCommit={(v) => onEdit(a.path, v)} />
      )}
    </div>
  );
}

function TextField({ a, value, label, onCommit }: { a: Assumption; value: unknown; label: string; onCommit: (v: unknown) => void }) {
  const [draft, setDraft] = useState(editText(value));
  useEffect(() => { setDraft(editText(value)); }, [value]);
  return (
    <div className="flex items-center gap-1.5">
      <input
        aria-label={label}
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={() => {
          const next = coerce(draft, a.value);
          if (draft !== editText(value) && JSON.stringify(next) !== JSON.stringify(value)) onCommit(next);
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
          if (e.key === "Escape") { setDraft(editText(value)); (e.target as HTMLInputElement).blur(); }
        }}
        className="num h-6 w-full rounded-[5px] border border-rule bg-raised px-1.5 text-[11.5px] text-ink outline-none hover:border-rule-strong focus:border-accent"
      />
      {a.unit && <span className="shrink-0 text-[11px] text-ink-3">{a.unit}</span>}
    </div>
  );
}

function RangeField({ a, value, onCommit }: { a: Assumption; value: number; onCommit: (v: number) => void }) {
  const min = a.min!;
  const max = a.max!;
  const isInt = Number.isInteger(value) && Number.isInteger(min) && Number.isInteger(max);
  const step = isInt ? 1 : Number(((max - min) / 100).toPrecision(2));
  const [draft, setDraft] = useState(value);
  useEffect(() => { setDraft(value); }, [value]);
  const commit = (v: number) => {
    const clamped = Math.min(max, Math.max(min, isInt ? Math.round(v) : v));
    if (Number.isFinite(clamped) && clamped !== value) onCommit(clamped);
  };
  return (
    <div className="flex items-center gap-2">
      <input
        type="range"
        aria-label={a.label}
        min={min}
        max={max}
        step={step}
        value={Number.isFinite(draft) ? draft : min}
        onChange={(e) => setDraft(Number(e.target.value))}
        onPointerUp={() => commit(draft)}
        onKeyUp={() => commit(draft)}
        onBlur={() => commit(draft)}
        className="h-6 min-w-0 flex-1 cursor-pointer accent-[var(--accent)]"
      />
      <input
        aria-label={`${a.label} value`}
        value={Number.isFinite(draft) ? String(draft) : ""}
        onChange={(e) => setDraft(Number(e.target.value))}
        onBlur={() => commit(draft)}
        onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }}
        className="num h-6 w-16 shrink-0 rounded-[5px] border border-rule bg-raised px-1.5 text-right text-[11.5px] text-ink outline-none hover:border-rule-strong focus:border-accent"
      />
      {a.unit && <span className="shrink-0 text-[11px] text-ink-3">{a.unit}</span>}
    </div>
  );
}
