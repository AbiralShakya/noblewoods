import { forwardRef, useImperativeHandle, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { COMMANDS, ghost, type AskEntry } from "../ask";
import { useLocalStorage } from "../util";
import { Button, cn } from "./ui/primitives";

export interface AskOutcome {
  /** The prompt was carried out, so the bar is cleared. Otherwise the text stays for editing. */
  done: boolean;
  /** Why nothing changed, shown under the bar until the next edit. */
  note?: string;
  retry?: boolean;
}

export interface AskHandle {
  focus: () => void;
  setText: (text: string) => void;
  /** Run a prompt as if it had been typed. */
  run: (text: string) => void;
}

interface Props {
  index: AskEntry[];
  starters: Array<{ title: string; prompt: string }>;
  busy: boolean;
  onRun: (text: string) => Promise<AskOutcome>;
}

interface Row { key: string; label: string; detail: string; text: string; run: boolean }

const HISTORY = 20;

/** The prompt line. It owns the draft, so typing never re-renders the workspace. */
export const AskBar = forwardRef<AskHandle, Props>(function AskBar({ index, starters, busy, onRun }, ref) {
  const input = useRef<HTMLInputElement>(null);
  const [text, setText] = useState("");
  const [atEnd, setAtEnd] = useState(true);
  const [fits, setFits] = useState(true);
  const [focused, setFocused] = useState(false);
  const [dismissed, setDismissed] = useState(false);
  const [highlight, setHighlight] = useState(-1);
  const [note, setNote] = useState<AskOutcome | null>(null);
  const [history, setHistory] = useLocalStorage<{ items: string[] }>("vlsr.prompts", { items: [] });
  const [recalled, setRecalled] = useState(-1);     // position in history, newest first
  const items = Array.isArray(history.items) ? history.items : [];

  const suggestion = useMemo(() => (dismissed ? "" : ghost(text, index)), [text, index, dismissed]);
  const shown = focused && atEnd && fits ? suggestion : "";

  const slash = /^\/\w*$/.test(text);
  const rows = useMemo<Row[]>(() => {
    if (dismissed || !focused || note) return [];
    if (slash) {
      return COMMANDS.filter((c) => c.name.startsWith(text.toLowerCase()))
        .map((c) => {
          // Enter completes a command that still needs something, and runs one that is complete as typed.
          const run = !c.args || (c.args.startsWith("[") && c.name === text.toLowerCase());
          return { key: c.name, label: `${c.name} ${c.args}`.trim(), detail: c.hint, text: run ? c.name : `${c.name} `, run };
        });
    }
    if (text) return [];
    return [
      ...items.slice(0, 3).map((h) => ({ key: `h:${h}`, label: h, detail: "Recent", text: h, run: true })),
      ...starters.map((s) => ({ key: `s:${s.prompt}`, label: s.prompt, detail: "Example", text: s.prompt, run: true })),
    ];
  }, [dismissed, focused, note, slash, text, items, starters]);
  const at = slash && rows.length ? Math.max(0, Math.min(highlight, rows.length - 1)) : Math.min(highlight, rows.length - 1);

  const edit = (next: string) => {
    setText(next);
    setNote(null);
    setDismissed(false);
    setHighlight(-1);
    setRecalled(-1);
  };
  const measure = () => {
    const el = input.current;
    if (!el) return;
    setAtEnd(el.selectionStart === el.value.length && el.selectionEnd === el.value.length);
    setFits(el.scrollWidth <= el.clientWidth);
  };

  const run = async (prompt: string) => {
    const q = prompt.trim();
    if (!q || busy) return;
    setText(prompt);
    setNote(null);
    setDismissed(true);
    setRecalled(-1);
    setHistory((h) => ({ items: [q, ...(Array.isArray(h.items) ? h.items : []).filter((x) => x !== q)].slice(0, HISTORY) }));
    const outcome = await onRun(q);
    // Text typed while the prompt was running is a new prompt.
    if (outcome.done) setText((now) => (now === prompt ? "" : now));
    else setNote(outcome);
  };
  const choose = (row: Row) => { if (row.run) void run(row.text); else { edit(row.text); input.current?.focus(); } };

  useImperativeHandle(ref, () => ({
    focus: () => { input.current?.focus(); input.current?.select(); },
    setText: edit,
    run: (prompt) => void run(prompt),
  }));

  const recall = (to: number) => {
    const next = Math.max(-1, Math.min(to, items.length - 1));
    setRecalled(next);
    setText(next < 0 ? "" : items[next]);
    setNote(null);
    setDismissed(next >= 0);
  };

  const onKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.nativeEvent.isComposing || e.metaKey || e.ctrlKey || e.altKey) return;
    if ((e.key === "Tab" && !e.shiftKey || e.key === "ArrowRight") && shown) {
      e.preventDefault();
      edit(text + shown);
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (at >= 0 && rows[at]) choose(rows[at]);
      else void run(text);
    } else if (e.key === "Escape") {
      e.preventDefault();
      if (note) setNote(null);
      else if (rows.length || shown) setDismissed(true);
      else if (text) edit("");
      else input.current?.blur();
    } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      const step = e.key === "ArrowDown" ? 1 : -1;
      if (slash && rows.length) setHighlight((at + step + rows.length) % rows.length);
      else if (at > 0 || (at === 0 && step > 0) || (step > 0 && !text && recalled < 0 && rows.length)) setHighlight(Math.min(at + step, rows.length - 1));
      else if (at === 0) setHighlight(-1);
      else if ((!text || recalled >= 0) && items.length) recall(recalled - step);
      else return;
      e.preventDefault();
    }
  };

  return (
    <form className="flex min-w-0 flex-1 items-center gap-1.5" onSubmit={(e) => { e.preventDefault(); void run(text); }}>
      <div className="relative min-w-0 flex-1">
        <div className="relative flex h-7 items-center rounded-[5px] border border-rule bg-bg focus-within:border-accent focus-within:ring-2 focus-within:ring-accent/20">
          <div className="relative h-full min-w-0 flex-1">
            <input
              ref={input}
              role="combobox"
              aria-label="Compare or change"
              aria-autocomplete="both"
              aria-expanded={rows.length > 0}
              aria-controls="ask-menu"
              aria-activedescendant={at >= 0 && rows[at] ? `ask-row-${at}` : undefined}
              autoComplete="off"
              spellCheck={false}
              value={text}
              onChange={(e) => { edit(e.target.value); measure(); }}
              onSelect={measure}
              onKeyDown={onKeyDown}
              onFocus={() => { setFocused(true); setDismissed(false); measure(); }}
              onBlur={() => { setFocused(false); setHighlight(-1); }}
              placeholder="Compare chips, change the model or run a sweep: A100 vs MI300X. Type / for commands"
              className="h-full w-full bg-transparent px-2.5 text-[12px] text-ink placeholder:text-ink-3 outline-none"
            />
            {shown && (
              <div aria-hidden className="pointer-events-none absolute inset-0 flex items-center overflow-hidden px-2.5 text-[12px] whitespace-pre">
                <span className="invisible">{text}</span><span className="text-ink-3" data-testid="ask-ghost">{shown}</span>
              </div>
            )}
          </div>
          <kbd className="num mr-2 hidden rounded border border-rule px-1 text-[10px] text-ink-3 sm:inline">{shown ? "Tab" : "/"}</kbd>
        </div>
        <span className="sr-only" role="status" aria-live="polite">{shown ? `Tab completes to ${(text + shown).trim()}` : ""}</span>

        {rows.length > 0 && (
          <ul
            id="ask-menu"
            role="listbox"
            aria-label={slash ? "Commands" : "Prompts"}
            className="absolute top-full right-0 left-0 z-50 mt-1 overflow-hidden rounded-md border border-rule bg-raised py-1 shadow-[0_8px_24px_rgba(0,0,0,0.12)]"
          >
            {rows.map((r, i) => (
              <li
                key={r.key}
                id={`ask-row-${i}`}
                role="option"
                aria-selected={i === at}
                onMouseDown={(e) => { e.preventDefault(); choose(r); }}
                className={cn("flex cursor-pointer items-baseline justify-between gap-3 px-2.5 py-1 text-[12px]", i === at ? "bg-accent-soft text-accent" : "text-ink hover:bg-hover")}
              >
                <span className={cn("min-w-0 truncate", slash && "num text-[11.5px]")}>{r.label}</span>
                <span className="shrink-0 text-[11px] text-ink-3">{r.detail}</span>
              </li>
            ))}
          </ul>
        )}

        {note?.note && (
          <div role="alert" className="absolute top-full right-0 left-0 z-50 mt-1 flex items-center justify-between gap-3 rounded-md border border-rule bg-raised px-2.5 py-1.5 text-[12px] text-ink shadow-[0_8px_24px_rgba(0,0,0,0.12)]">
            <span>{note.note}</span>
            {note.retry && <Button size="sm" onClick={() => void run(text)}>Retry</Button>}
          </div>
        )}
      </div>
      <Button type="submit" variant={text.trim() ? "primary" : "default"} disabled={busy || !text.trim()} className="h-7 px-3 max-sm:px-2">{busy ? "Running…" : "Run"}</Button>
    </form>
  );
});
