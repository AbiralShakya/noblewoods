import type { BindingSegment } from "../types";
import { fmtNum } from "../config";
import { Button, Card, CardBody, CardHeader, CardTitle, cn } from "./ui/primitives";

const SEGMENT_TONES = ["#C2532A", "#DC7D48", "#E9B38A", "#C9B9A6", "#E2D8CC", "#EDE6DC"];

interface Props {
  chain: BindingSegment[];
  selected: string | null;
  onSelect: (id: string | null) => void;
  assumptionPaths: Set<string>;
  readValue: (path: string) => unknown;
  onSetKnob: (path: string, value: unknown) => void;
  onFocusAssumption: (path: string) => void;
  hero?: boolean;
}

export function BindingChain({ chain, selected, onSelect, assumptionPaths, onFocusAssumption, hero }: Props) {
  if (!chain.length) return null;

  const sorted = [...chain].sort((a, b) => b.share_pct - a.share_pct);
  const major: BindingSegment[] = [];
  let tailShare = 0;
  let tailMs = 0;
  const tailKnobs = new Set<string>();
  for (const s of sorted) {
    if (major.length < 4 && s.share_pct >= 1.5) {
      major.push(s);
    } else {
      tailShare += s.share_pct;
      tailMs += s.time_ms ?? 0;
      (s.related_knobs ?? []).forEach((k) => tailKnobs.add(k));
    }
  }
  if (tailShare > 0.1) {
    major.push({
      id: "__other",
      label: "Other operations",
      share_pct: Number(tailShare.toFixed(1)),
      time_ms: tailMs,
      category: "other",
      related_knobs: Array.from(tailKnobs),
    });
  }

  const top = major[0];
  const totalMs = chain.reduce((acc, c) => acc + (c.time_ms ?? 0), 0);
  const sel = major.find((c) => c.id === selected) ?? null;

  return (
    <Card hero={hero}>
      <CardHeader>
        <CardTitle>Binding Chain</CardTitle>
        <span className="text-xs text-ink-subtle">
          Bound by <strong className="font-semibold text-rust">{top.label}</strong> ({fmtNum(top.share_pct, 1)}%)
          {totalMs > 0 ? ` · ${fmtNum(totalMs, 1)} ms` : ""}
        </span>
        <div className="flex-1" />
        {selected && <Button size="sm" variant="ghost" onClick={() => onSelect(null)}>Clear</Button>}
      </CardHeader>

      <CardBody className="flex flex-col gap-4">
        {/* Sleek 10px proportional bar — no text crammed inside */}
        <div className="flex h-2.5 w-full gap-0.5 overflow-hidden rounded-full bg-canvas-subtle" role="group" aria-label="Step time breakdown">
          {major.map((seg, i) => {
            const isSel = selected === seg.id;
            const isDim = selected !== null && !isSel;
            return (
              <button
                key={seg.id}
                type="button"
                onClick={() => onSelect(isSel ? null : seg.id)}
                title={`${seg.label}: ${fmtNum(seg.share_pct, 1)}%${seg.time_ms ? ` (${fmtNum(seg.time_ms, 2)} ms)` : ""}`}
                style={{ width: `${Math.max(seg.share_pct, 1.5)}%`, background: SEGMENT_TONES[i % SEGMENT_TONES.length] }}
                className={cn(
                  "h-full transition-opacity first:rounded-l-full last:rounded-r-full",
                  isDim && "opacity-30",
                )}
              />
            );
          })}
        </div>

        {/* Clean aligned tabular legend */}
        <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
          {major.map((seg, i) => {
            const isSel = selected === seg.id;
            return (
              <button
                key={seg.id}
                type="button"
                onClick={() => onSelect(isSel ? null : seg.id)}
                className={cn(
                  "flex items-center justify-between gap-2 rounded-xl px-2.5 py-1.5 text-left text-xs transition",
                  isSel ? "bg-rust-soft text-rust font-semibold" : "text-ink-muted hover:bg-canvas-subtle hover:text-ink",
                )}
              >
                <span className="flex min-w-0 items-center gap-2">
                  <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: SEGMENT_TONES[i % SEGMENT_TONES.length] }} />
                  <span className="truncate">{seg.label}</span>
                </span>
                <span className="shrink-0 font-mono text-[11px] tabular-nums text-ink-subtle">
                  {fmtNum(seg.share_pct, 1)}%{seg.time_ms != null && seg.time_ms > 0 ? ` · ${fmtNum(seg.time_ms, 1)} ms` : ""}
                </span>
              </button>
            );
          })}
        </div>

        {sel && (sel.related_knobs?.length ?? 0) > 0 && (
          <div className="flex flex-wrap items-center gap-1.5 border-t border-canvas-subtle pt-3">
            <span className="text-[11px] font-semibold tracking-wider text-ink-subtle uppercase">Knobs</span>
            {sel.related_knobs!.map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => assumptionPaths.has(k) && onFocusAssumption(k)}
                className="rounded-full border border-border bg-surface-soft px-2.5 py-0.5 font-mono text-[11px] text-ink-muted hover:border-rust hover:text-rust"
              >
                {k}
              </button>
            ))}
          </div>
        )}
      </CardBody>
    </Card>
  );
}
