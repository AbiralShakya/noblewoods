import { useEffect, useMemo, useRef, useState, type ButtonHTMLAttributes, type InputHTMLAttributes, type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent, type ReactNode } from "react";
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import * as RadixPopover from "@radix-ui/react-popover";
import * as RadixDialog from "@radix-ui/react-dialog";
import { Check, ChevronDown, Download, LoaderCircle, Search, X } from "lucide-react";
import { pctDelta } from "../../util";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/** Change from a baseline, green when it is for the better. */
export function Delta({ cur, base, better }: { cur?: number | null; base?: number | null; better?: "high" | "low" | null }) {
  const d = pctDelta(cur, base);
  if (!d) return null;
  return <span className={better == null || d.dir === "flat" ? "text-ink-3" : (d.dir === "up") === (better === "high") ? "text-ok" : "text-danger"}>{d.text}</span>;
}

/** Length against the longest row. Blue marks the row that matters: what the drawing has lit, or the design's own. */
export function Bar({ of, on }: { of: number; on?: boolean }) {
  return <div className="h-2.5 rounded-r-[4px] transition-[width] duration-300" style={{ width: `max(2px, ${of * 100}%)`, background: on ? "var(--accent)" : "color-mix(in oklab, var(--ink-3) 45%, var(--bg))" }} />;
}

/** Focus and keyboard activation for a clickable element that cannot be a <button> (table rows, chart points). */
export function pressable(onPress: () => void) {
  return {
    tabIndex: 0,
    onKeyDown: (e: ReactKeyboardEvent<Element>) => {
      if (e.target !== e.currentTarget || (e.key !== "Enter" && e.key !== " ")) return;
      e.preventDefault();
      onPress();
    },
  };
}

/** Arrow, Home and End keys for a tablist or radiogroup whose selected item is its only tab stop. */
export function rovingKeys(role: "tab" | "radio") {
  return (e: ReactKeyboardEvent<HTMLElement>) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (step === undefined && e.key !== "Home" && e.key !== "End") return;
    const items = [...e.currentTarget.querySelectorAll<HTMLElement>(`[role="${role}"]`)];
    const at = items.indexOf(e.target as HTMLElement);
    if (at < 0) return;
    e.preventDefault();
    const next = items[e.key === "Home" ? 0 : e.key === "End" ? items.length - 1 : (at + step! + items.length) % items.length];
    next.focus();
    next.click();
  };
}

/** Numbers from before the last change, dimmed. Only once the wait is long enough to notice, and undimmed at once. */
export const STALE = "delay-200";

/** 2px indeterminate linear indicator. Renders an empty hairline-height slot when idle so layout never jumps. */
export function LinearProgress({ active, className }: { active: boolean; className?: string }) {
  return (
    <div
      className={cn("relative h-[2px] w-full shrink-0 overflow-hidden", active && "vlsr-late bg-accent-soft", className)}
      role={active ? "progressbar" : undefined}
      aria-hidden={!active}
      aria-busy={active || undefined}
    >
      {active && <div className="vlsr-progress h-full bg-accent" />}
    </div>
  );
}

/** Quiet centered loading state for empty panes. */
/** A wait with its length in seconds, once it is long enough to count. */
export function Elapsed({ children }: { children: ReactNode }) {
  const [s, setS] = useState(0);
  useEffect(() => { const from = Date.now(), t = setInterval(() => setS(Math.round((Date.now() - from) / 1000)), 1000); return () => clearInterval(t); }, []);
  return <>{children}{s >= 2 && <span className="num" aria-hidden>{typeof children === "string" && !children.endsWith("…") ? ", " : " "}{s} s</span>}</>;
}

export function BusyPane({ title, subtitle, className }: { title: ReactNode; subtitle?: string; className?: string }) {
  return (
    <div className={cn("vlsr-late flex w-[280px] max-w-full flex-col gap-2 text-left", className)} role="status" aria-live="polite">
      <div className="text-[12px] font-medium text-ink">{title}</div>
      <div className="h-[2px] w-full overflow-hidden rounded-full bg-accent-soft">
        <div className="vlsr-progress h-full bg-accent" />
      </div>
      {subtitle && <div className="text-[11px] text-ink-3">{subtitle}</div>}
    </div>
  );
}

/** Neutral empty-state line used inside panes. */
export function EmptyNote({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cn("px-4 py-8 text-center text-[12px] text-ink-3", className)}>{children}</div>;
}

type BtnVariant = "default" | "primary" | "ghost" | "active";
type BtnSize = "sm" | "md" | "icon";

export function Button({
  variant = "default",
  size = "md",
  className,
  type = "button",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: BtnVariant; size?: BtnSize }) {
  return (
    <button
      type={type}
      className={cn(
        "inline-flex shrink-0 items-center justify-center gap-1.5 rounded-[5px] font-sans font-medium whitespace-nowrap transition-colors",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/40 disabled:pointer-events-none disabled:opacity-45",
        size === "sm" && "h-6 px-2 text-[11.5px]",
        size === "md" && "h-7 px-2.5 text-[12px]",
        size === "icon" && "h-7 w-7 p-0",
        variant === "default" && "border border-rule-strong bg-raised text-ink hover:bg-hover",
        variant === "primary" && "border border-transparent bg-accent text-white hover:bg-accent-strong dark:text-[#0d1b2e]",
        variant === "active" && "border border-transparent bg-accent-soft text-accent hover:border-accent/40",
        variant === "ghost" && "border border-transparent text-ink-2 hover:bg-hover hover:text-ink",
        className,
      )}
      {...props}
    />
  );
}

/** A button with only an icon in it: always 24px each way, and always named. */
export function IconButton({ label, reveal, className, ...props }: ButtonHTMLAttributes<HTMLButtonElement> & {
  label: string;
  /** Shown only while its row (`group`) is pointed at, or while it has focus. */
  reveal?: boolean;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      className={cn(
        "grid h-6 w-6 shrink-0 place-items-center rounded text-ink-3 transition-opacity hover:bg-hover hover:text-ink",
        reveal && "opacity-0 group-hover:opacity-100 focus-visible:opacity-100 touch:opacity-100",
        className,
      )}
      {...props}
    />
  );
}

export function Input({ className, ...props }: InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={cn(
        "h-7 w-full rounded-[5px] border border-rule-strong bg-raised px-2 text-[12px] text-ink placeholder:text-ink-3 outline-none",
        "focus:border-accent focus:ring-2 focus:ring-accent/20",
        className,
      )}
      {...props}
    />
  );
}

/** Compact segmented control (e.g. Decode | Prefill, Auto · LOG | LOG | LIN). */
export function Segmented<T extends string | number>({
  value,
  onChange,
  options,
  ariaLabel,
  className,
  mono,
}: {
  value: T;
  onChange: (v: T) => void;
  options: Array<{ value: T; label: ReactNode; title?: string }>;
  ariaLabel?: string;
  className?: string;
  mono?: boolean;
}) {
  const tabStop = options.some((o) => o.value === value) ? value : options[0]?.value;
  return (
    <div role="radiogroup" aria-label={ariaLabel} onKeyDown={rovingKeys("radio")} className={cn("inline-flex h-7 items-center gap-0.5 rounded-[6px] border border-rule bg-shell p-[3px]", className)}>
      {options.map((o) => {
        const active = o.value === value;
        return (
          <button
            key={String(o.value)}
            type="button"
            role="radio"
            aria-checked={active}
            tabIndex={o.value === tabStop ? 0 : -1}
            title={o.title}
            onClick={() => onChange(o.value)}
            className={cn(
              "hit inline-flex h-full items-center justify-center rounded-[4px] px-2.5 text-[11.5px] leading-none whitespace-nowrap transition-colors",
              mono && "num text-[11px]",
              active
                ? "bg-bg font-medium text-ink shadow-[0_1px_2px_rgba(0,0,0,0.08)] dark:bg-hover dark:shadow-none"
                : "text-ink-2 hover:text-ink",
            )}
          >
            {o.label}
          </button>
        );
      })}
    </div>
  );
}

/** Engineering-grade draggable split sash with generous hit area and double-click reset. */
export function ResizeHandle({
  direction,
  onDelta,
  onReset,
  ariaLabel,
  className,
  value,
}: {
  direction: "horizontal" | "vertical";
  onDelta: (px: number) => void;
  onReset?: () => void;
  ariaLabel?: string;
  className?: string;
  /** Share of the space before the sash, in percent. Given, the sash also takes focus and the arrow keys. */
  value?: number;
}) {
  const [dragging, setDragging] = useState(false);
  const lastRef = useRef(0);
  const horiz = direction === "horizontal";

  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    lastRef.current = horiz ? e.clientX : e.clientY;
    setDragging(true);
  };
  const onPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    const cur = horiz ? e.clientX : e.clientY;
    const delta = cur - lastRef.current;
    if (delta !== 0) {
      lastRef.current = cur;
      onDelta(delta);
    }
  };
  const onPointerUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    setDragging(false);
    try { e.currentTarget.releasePointerCapture(e.pointerId); } catch { /* ignore */ }
  };

  return (
    <div
      role="separator"
      aria-orientation={horiz ? "vertical" : "horizontal"}
      aria-label={ariaLabel || (horiz ? "Resize panels horizontally" : "Resize panels vertically")}
      title="Drag to resize · Double-click to reset"
      {...(value != null ? {
        tabIndex: 0,
        "aria-valuenow": Math.round(value),
        "aria-valuemin": 0,
        "aria-valuemax": 100,
        onKeyDown: (e: ReactKeyboardEvent<HTMLDivElement>) => {
          const step = { [horiz ? "ArrowLeft" : "ArrowUp"]: -16, [horiz ? "ArrowRight" : "ArrowDown"]: 16 }[e.key];
          if (step) { e.preventDefault(); onDelta(step); }
          else if (e.key === "Enter" && onReset) { e.preventDefault(); onReset(); }
        },
      } : {})}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
      onDoubleClick={onReset}
      className={cn(
        "group relative z-10 shrink-0 select-none touch-none",
        horiz ? "w-px cursor-col-resize bg-rule" : "h-px cursor-row-resize bg-rule",
        className,
      )}
    >
      <div
        className={cn(
          "absolute transition-colors",
          horiz ? "inset-y-0 -left-[3px] w-[7px]" : "inset-x-0 -top-[3px] h-[7px]",
          dragging ? "bg-accent/35" : "group-hover:bg-accent/20",
        )}
      />
      <div
        className={cn(
          "pointer-events-none absolute transition-colors",
          horiz ? "inset-y-0 left-0 w-[2px] -translate-x-[0.5px]" : "inset-x-0 top-0 h-[2px] -translate-y-[0.5px]",
          dragging ? "bg-accent" : "group-hover:bg-accent/70",
        )}
      />
    </div>
  );
}

/** Clean underline tab strip. */
export function UnderlineTabs<T extends string>({
  value,
  onChange,
  tabs,
  ariaLabel,
  className,
  right,
}: {
  value: T;
  onChange: (v: T) => void;
  tabs: Array<{ id: T; label: ReactNode }>;
  ariaLabel?: string;
  className?: string;
  right?: ReactNode;
}) {
  return (
    <div className={cn("@container flex h-9 shrink-0 items-stretch justify-between gap-3 border-b border-rule bg-bg px-3", className)}>
      <nav role="tablist" aria-label={ariaLabel} onKeyDown={rovingKeys("tab")} className="-mb-px flex min-w-0 items-stretch gap-4 overflow-x-auto @max-[540px]:gap-2">
        {tabs.map((t) => {
          const active = t.id === value;
          return (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={active}
              tabIndex={active ? 0 : -1}
              onClick={() => onChange(t.id)}
              className={cn(
                "shrink-0 border-b-2 px-0.5 text-[12px] whitespace-nowrap transition-colors",
                active ? "border-accent font-medium text-ink" : "border-transparent text-ink-2 hover:text-ink",
              )}
            >
              {t.label}
            </button>
          );
        })}
      </nav>
      {right && <div className="flex shrink-0 items-center gap-2">{right}</div>}
    </div>
  );
}

export interface MenuOption {
  value: string;
  label: string;
  sub?: string;
  /** Extra words the filter matches. */
  keywords?: string;
  disabled?: boolean;
}

export interface MenuGroup {
  label: string;
  options: MenuOption[];
  /** Behind a "More" row until asked for or searched for. */
  collapsed?: boolean;
}

/** Lets the filter field fetch what the list does not have, when what is typed names something outside it. */
export interface MenuLookup {
  placeholder: string;
  /** Shown when the filter matches nothing and names nothing to fetch. */
  hint: string;
  /** What the typed text would fetch, or null when it only filters. */
  accepts: (query: string) => string | null;
  /** What it is called in the menu. */
  nameOf: (text: string) => string;
  /** Fetches it and returns the new option's value. A rejection is shown in the menu; `retryable` offers another try. */
  run: (text: string) => Promise<string>;
}

/** Searchable popover select. */
export function MenuSelect({
  value,
  onChange,
  options,
  groups,
  placeholder = "Select…",
  loadingText = "Loading…",
  emptyText = "No options",
  loading = false,
  disabled = false,
  ariaLabel,
  className,
  searchable,
  align = "start",
  triggerLabel,
  bare = false,
  footer,
  lookup,
  title,
}: {
  value: string;
  onChange: (value: string) => void;
  options?: MenuOption[];
  groups?: MenuGroup[];
  placeholder?: string;
  loadingText?: string;
  emptyText?: string;
  loading?: boolean;
  disabled?: boolean;
  ariaLabel?: string;
  className?: string;
  searchable?: boolean;
  align?: "start" | "end";
  /** Overrides the trigger text (e.g. "+ Add chip" action menus). */
  triggerLabel?: ReactNode;
  /** The trigger is an icon that needs no chevron. */
  bare?: boolean;
  /** Below the options, for what a list cannot offer. */
  footer?: (close: () => void) => ReactNode;
  lookup?: MenuLookup;
  title?: string;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [expanded, setExpanded] = useState(false);
  const [fetching, setFetching] = useState<string | null>(null);
  const [failure, setFailure] = useState<{ text: string; message: string; retryable: boolean } | null>(null);
  const request = useRef(0);      // a newer choice or edit makes an earlier fetch irrelevant

  const resolvedGroups = useMemo<MenuGroup[]>(() => {
    if (groups && groups.length > 0) return groups;
    return [{ label: "", options: options ?? [] }];
  }, [groups, options]);

  const allOptions = useMemo(() => resolvedGroups.flatMap((g) => g.options), [resolvedGroups]);
  const selected = allOptions.find((o) => o.value === value);
  const showSearch = searchable ?? allOptions.length > 8;

  const filteredGroups = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return resolvedGroups.filter((g) => g.options.length > 0);
    return resolvedGroups
      .map((g) => ({
        ...g,
        options: g.options.filter(
          (o) => o.label.toLowerCase().includes(q) || `${o.sub ?? ""} ${o.keywords ?? ""}`.toLowerCase().includes(q) || g.label.toLowerCase().includes(q),
        ),
      }))
      .filter((g) => g.options.length > 0);
  }, [resolvedGroups, query]);

  const isDisabled = disabled || (loading && allOptions.length === 0);
  const close = () => { setOpen(false); setQuery(""); setExpanded(false); setFailure(null); };
  const pick = (o: MenuOption) => { if (!o.disabled) { request.current++; setFetching(null); onChange(o.value); close(); } };
  const wanted = lookup?.accepts(query) ?? null;
  const editQuery = (next: string) => { request.current++; setFetching(null); setFailure(null); setQuery(next); };
  const fetchWanted = async (text: string) => {
    const mine = ++request.current;
    setFailure(null);
    setFetching(text);
    try {
      const next = await lookup!.run(text);
      if (request.current !== mine) return;
      onChange(next);
      close();
    } catch (e) {
      if (request.current !== mine) return;
      setFailure({ text, message: (e as Error).message, retryable: (e as { retryable?: boolean }).retryable === true });
      setOpen(true);        // closed meanwhile: the answer still has to be seen
    } finally {
      if (request.current === mine) setFetching(null);
    }
  };
  const listRef = useRef<HTMLDivElement>(null);
  /** Arrow keys walk the options, from the filter field too. */
  const onArrow = (e: ReactKeyboardEvent) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    const items = [...(listRef.current?.querySelectorAll<HTMLButtonElement>("button:not(:disabled)") ?? [])];
    if (!items.length) return;
    e.preventDefault();
    const at = items.indexOf(document.activeElement as HTMLButtonElement);
    items[at < 0 ? 0 : Math.max(0, Math.min(items.length - 1, at + (e.key === "ArrowDown" ? 1 : -1)))].focus();
  };

  return (
    <RadixPopover.Root open={isDisabled ? false : open} onOpenChange={(v) => { if (v) setOpen(true); else if (fetching) setOpen(false); else close(); }}>
      <RadixPopover.Trigger asChild>
        <button
          type="button"
          disabled={isDisabled}
          aria-label={ariaLabel}
          title={bare ? ariaLabel : title}
          aria-busy={fetching ? true : undefined}
          className={cn(
            "inline-flex h-6 min-w-0 items-center justify-between gap-1.5 rounded-[5px] border border-rule bg-raised px-2 text-[11.5px] text-ink",
            "hover:border-rule-strong focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/30 disabled:opacity-60",
            open && "border-accent",
            className,
          )}
        >
          <span className="truncate">{triggerLabel ?? selected?.label ?? (loading ? loadingText : (value || placeholder))}</span>
          {!bare && <ChevronDown className={cn("h-3 w-3 shrink-0 text-ink-3 transition-transform", open && "rotate-180")} />}
        </button>
      </RadixPopover.Trigger>
      <RadixPopover.Portal>
        <RadixPopover.Content
          align={align}
          sideOffset={4}
          className="z-50 w-[min(88vw,300px)] overflow-hidden rounded-md border border-rule bg-raised text-ink shadow-[0_8px_24px_rgba(0,0,0,0.12)] outline-none"
        >
          {showSearch && (
            <div className="relative border-b border-rule p-1.5">
              <Search className="pointer-events-none absolute top-1/2 left-3.5 h-3 w-3 -translate-y-1/2 text-ink-3" />
              <input
                autoFocus
                value={query}
                onChange={(e) => editQuery(e.target.value)}
                onKeyDown={(e) => {
                  onArrow(e);
                  // What was typed names one option well enough: Enter takes the first match.
                  const first = query.trim() ? filteredGroups.flatMap((g) => g.options).find((o) => !o.disabled) : undefined;
                  if (e.key === "Enter" && first) { e.preventDefault(); pick(first); }
                  else if (e.key === "Enter" && wanted && !fetching) { e.preventDefault(); void fetchWanted(wanted); }
                }}
                aria-label={ariaLabel ? `Filter ${ariaLabel.toLowerCase()}` : "Filter"}
                spellCheck={false}
                placeholder={lookup?.placeholder ?? "Filter…"}
                className="h-7 w-full rounded-[5px] border border-rule bg-bg pr-2 pl-7 text-[12px] text-ink outline-none focus:border-accent"
              />
            </div>
          )}
          <div ref={listRef} onKeyDown={onArrow} className="max-h-[300px] overflow-y-auto py-1">
            {loading && allOptions.length === 0 ? (
              <div className="px-3 py-3 text-center text-[11.5px] text-ink-3">{loadingText}</div>
            ) : filteredGroups.length === 0 ? (
              !wanted && <div className="px-3 py-3 text-center text-[11.5px] text-ink-3">{!query.trim() ? emptyText : lookup ? `No matches. ${lookup.hint}` : "No matches"}</div>
            ) : (
              filteredGroups.map((g, gi) => {
                // Folded, the group still shows the current choice, so the menu always says what is selected.
                const folded = g.collapsed === true && !expanded && !query.trim();
                return (
                  <div key={g.label || gi} className={cn(gi > 0 && "mt-1 border-t border-rule pt-1")}>
                    {folded ? (
                      <button type="button" aria-expanded={false} onClick={() => setExpanded(true)} className="flex w-full items-center gap-1 px-3 pt-0.5 pb-1 text-left text-[11.5px] text-ink-2 outline-none hover:text-ink focus-visible:bg-hover">
                        <ChevronDown className="h-3 w-3" /> {g.label} <span className="text-ink-3">{g.options.length}</span>
                      </button>
                    ) : g.label && <div className="px-3 pt-1 pb-0.5 text-[10.5px] font-medium text-ink-3">{g.label}</div>}
                    {(folded ? g.options.filter((o) => o.value === value) : g.options).map((opt) => {
                      const active = opt.value === value;
                      return (
                        <button
                          key={opt.value}
                          type="button"
                          disabled={opt.disabled}
                          onClick={() => pick(opt)}
                          className={cn(
                            "flex w-full items-center justify-between gap-2 px-3 py-1 text-left text-[12px]",
                            "outline-none focus-visible:bg-hover",
                            opt.disabled ? "cursor-not-allowed text-ink-3 opacity-60" : active ? "bg-accent-soft text-accent" : "text-ink hover:bg-hover",
                          )}
                        >
                          <div className="min-w-0">
                            <div className="truncate">{opt.label}</div>
                            {opt.sub && <div className="truncate text-[10.5px] text-ink-3">{opt.sub}</div>}
                          </div>
                          {active && <Check className="h-3 w-3 shrink-0" />}
                        </button>
                      );
                    })}
                  </div>
                );
              })
            )}
            {wanted && (
              <div className={cn(filteredGroups.length > 0 && "mt-1 border-t border-rule pt-1")}>
                {fetching ? (
                  <div role="status" className="flex items-center gap-2 px-3 py-1.5 text-[12px] text-ink-2">
                    <LoaderCircle className="h-3 w-3 shrink-0 animate-spin" />
                    <span className="min-w-0 [overflow-wrap:anywhere]">Importing {lookup!.nameOf(fetching)}…</span>
                  </div>
                ) : failure ? (
                  <div role="alert" className="flex flex-col items-start gap-1.5 px-3 py-1.5 text-[12px] text-danger">
                    <span className="min-w-0 [overflow-wrap:anywhere]">{failure.message}</span>
                    {failure.retryable && (
                      <button type="button" onClick={() => void fetchWanted(failure.text)} className="h-6 rounded-[5px] border border-rule px-2 text-[11.5px] text-ink hover:bg-hover">
                        Try again
                      </button>
                    )}
                  </div>
                ) : (
                  <button type="button" onClick={() => void fetchWanted(wanted)} className="flex w-full items-center gap-2 px-3 py-1.5 text-left text-[12px] text-ink outline-none hover:bg-hover focus-visible:bg-hover">
                    <Download className="h-3 w-3 shrink-0 text-ink-3" />
                    <span className="min-w-0 [overflow-wrap:anywhere]">Import {lookup!.nameOf(wanted)}</span>
                  </button>
                )}
              </div>
            )}
          </div>
          {footer && <div className="border-t border-rule p-3">{footer(() => setOpen(false))}</div>}
        </RadixPopover.Content>
      </RadixPopover.Portal>
    </RadixPopover.Root>
  );
}

export function UiPopover({
  trigger,
  title,
  open,
  onOpenChange,
  children,
  width = "w-64",
}: {
  trigger: ReactNode;
  title?: string;
  open?: boolean;
  onOpenChange?: (v: boolean) => void;
  children: ReactNode;
  width?: string;
}) {
  return (
    <RadixPopover.Root open={open} onOpenChange={onOpenChange}>
      <RadixPopover.Trigger asChild>{trigger}</RadixPopover.Trigger>
      <RadixPopover.Portal>
        <RadixPopover.Content
          align="end"
          sideOffset={4}
          className={cn("z-50 overflow-hidden rounded-md border border-rule bg-raised text-ink shadow-[0_8px_24px_rgba(0,0,0,0.12)] outline-none max-w-[calc(100vw-16px)]", width)}
        >
          {title && <div className="border-b border-rule px-3 py-2 text-[12px] font-medium text-ink">{title}</div>}
          <div className="flex flex-col gap-2 p-3">{children}</div>
        </RadixPopover.Content>
      </RadixPopover.Portal>
    </RadixPopover.Root>
  );
}

export function UiDialog({
  open,
  onOpenChange,
  title,
  description,
  children,
  width = "w-[min(92vw,560px)]",
}: {
  open: boolean;
  onOpenChange: (v: boolean) => void;
  title: string;
  description?: string;
  children: ReactNode;
  width?: string;
}) {
  // These dialogs have no Radix trigger, so without this closing one would drop focus to <body>.
  const [opener] = useState(() => document.activeElement as HTMLElement | null);
  return (
    <RadixDialog.Root open={open} onOpenChange={onOpenChange}>
      <RadixDialog.Portal>
        <RadixDialog.Overlay className="fixed inset-0 z-50 bg-black/25 dark:bg-black/50" />
        <RadixDialog.Content
          onCloseAutoFocus={(e) => { e.preventDefault(); opener?.focus(); }}
          className={cn(
            "fixed top-1/2 left-1/2 z-50 -translate-x-1/2 -translate-y-1/2 rounded-lg border border-rule bg-raised text-ink shadow-[0_16px_48px_rgba(0,0,0,0.18)] outline-none",
            width,
          )}
        >
          <div className="flex items-start justify-between gap-3 border-b border-rule px-4 py-3">
            <div className="min-w-0">
              <RadixDialog.Title className="text-[13px] font-semibold text-ink">{title}</RadixDialog.Title>
              {description ? (
                <RadixDialog.Description className="mt-0.5 text-[11.5px] text-ink-2">{description}</RadixDialog.Description>
              ) : (
                <RadixDialog.Description className="sr-only">{title}</RadixDialog.Description>
              )}
            </div>
            <RadixDialog.Close className="grid h-6 w-6 shrink-0 place-items-center rounded text-ink-3 hover:bg-hover hover:text-ink" aria-label="Close">
              <X className="h-3.5 w-3.5" />
            </RadixDialog.Close>
          </div>
          <div className="p-4">{children}</div>
        </RadixDialog.Content>
      </RadixDialog.Portal>
    </RadixDialog.Root>
  );
}

/** Small uppercase-free section label used in rails and panes. */
export function SectionLabel({ children, right, className }: { children: ReactNode; right?: ReactNode; className?: string }) {
  return (
    <div className={cn("flex items-center justify-between gap-2 text-[11px] font-medium text-ink-3", className)}>
      <span>{children}</span>
      {right}
    </div>
  );
}
