import { useMemo, useState, type ButtonHTMLAttributes, type InputHTMLAttributes, type ReactNode } from "react";
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import * as RadixPopover from "@radix-ui/react-popover";
import * as RadixDialog from "@radix-ui/react-dialog";
import { Check, ChevronDown, Search, X } from "lucide-react";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/** 2px indeterminate linear indicator. Renders an empty hairline-height slot when idle so layout never jumps. */
export function LinearProgress({ active, className }: { active: boolean; className?: string }) {
  return (
    <div
      className={cn("relative h-[2px] w-full shrink-0 overflow-hidden", active && "bg-accent-soft", className)}
      role={active ? "progressbar" : undefined}
      aria-hidden={!active}
      aria-busy={active || undefined}
    >
      {active && <div className="vlsr-progress h-full bg-accent" />}
    </div>
  );
}

/** Quiet centered loading state for empty panes. */
export function BusyPane({ title, subtitle, className }: { title: string; subtitle?: string; className?: string }) {
  return (
    <div className={cn("flex w-[280px] max-w-full flex-col gap-2 text-left", className)} role="status" aria-live="polite">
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
        variant === "active" && "border border-transparent bg-accent-soft text-accent",
        variant === "ghost" && "border border-transparent text-ink-2 hover:bg-hover hover:text-ink",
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

/** Compact segmented control (e.g. Compare | Inspect, Decode | Prefill). */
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
  return (
    <div role="radiogroup" aria-label={ariaLabel} className={cn("inline-flex h-6 items-center rounded-[5px] border border-rule bg-shell p-px", className)}>
      {options.map((o) => {
        const active = o.value === value;
        return (
          <button
            key={String(o.value)}
            type="button"
            role="radio"
            aria-checked={active}
            title={o.title}
            onClick={() => onChange(o.value)}
            className={cn(
              "h-full rounded-[4px] px-2 text-[11.5px] transition-colors",
              mono && "num text-[11px]",
              active ? "bg-raised font-medium text-ink shadow-[0_0_0_1px_var(--rule-strong)]" : "text-ink-2 hover:text-ink",
            )}
          >
            {o.label}
          </button>
        );
      })}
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
    <div className={cn("flex h-9 shrink-0 items-stretch justify-between gap-3 border-b border-rule bg-bg px-3", className)}>
      <nav role="tablist" aria-label={ariaLabel} className="-mb-px flex min-w-0 items-stretch gap-4 overflow-x-auto">
        {tabs.map((t) => {
          const active = t.id === value;
          return (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={active}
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
  disabled?: boolean;
}

export interface MenuGroup {
  label: string;
  options: MenuOption[];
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
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");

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
          (o) => o.label.toLowerCase().includes(q) || (o.sub ?? "").toLowerCase().includes(q) || g.label.toLowerCase().includes(q),
        ),
      }))
      .filter((g) => g.options.length > 0);
  }, [resolvedGroups, query]);

  const isDisabled = disabled || (loading && allOptions.length === 0);

  return (
    <RadixPopover.Root open={isDisabled ? false : open} onOpenChange={(v) => { setOpen(v); if (!v) setQuery(""); }}>
      <RadixPopover.Trigger asChild>
        <button
          type="button"
          disabled={isDisabled}
          aria-label={ariaLabel}
          className={cn(
            "inline-flex h-6 min-w-0 items-center justify-between gap-1.5 rounded-[5px] border border-rule bg-raised px-2 text-[11.5px] text-ink",
            "hover:border-rule-strong focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/30 disabled:opacity-60",
            open && "border-accent",
            className,
          )}
        >
          <span className="truncate">{triggerLabel ?? selected?.label ?? (loading ? loadingText : (value || placeholder))}</span>
          <ChevronDown className={cn("h-3 w-3 shrink-0 text-ink-3 transition-transform", open && "rotate-180")} />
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
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter…"
                className="h-7 w-full rounded-[5px] border border-rule bg-bg pr-2 pl-7 text-[12px] text-ink outline-none focus:border-accent"
              />
            </div>
          )}
          <div className="max-h-[300px] overflow-y-auto py-1">
            {loading && allOptions.length === 0 ? (
              <div className="px-3 py-3 text-center text-[11.5px] text-ink-3">{loadingText}</div>
            ) : filteredGroups.length === 0 ? (
              <div className="px-3 py-3 text-center text-[11.5px] text-ink-3">{query.trim() ? "No matches" : emptyText}</div>
            ) : (
              filteredGroups.map((g, gi) => (
                <div key={g.label || gi} className={cn(gi > 0 && "mt-1 border-t border-rule pt-1")}>
                  {g.label && <div className="px-3 pt-1 pb-0.5 text-[10.5px] font-medium text-ink-3">{g.label}</div>}
                  {g.options.map((opt) => {
                    const active = opt.value === value;
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        disabled={opt.disabled}
                        onClick={() => { if (!opt.disabled) { onChange(opt.value); setOpen(false); } }}
                        className={cn(
                          "flex w-full items-center justify-between gap-2 px-3 py-1 text-left text-[12px]",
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
              ))
            )}
          </div>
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
          className={cn("z-50 overflow-hidden rounded-md border border-rule bg-raised text-ink shadow-[0_8px_24px_rgba(0,0,0,0.12)] outline-none", width)}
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
  return (
    <RadixDialog.Root open={open} onOpenChange={onOpenChange}>
      <RadixDialog.Portal>
        <RadixDialog.Overlay className="fixed inset-0 z-50 bg-black/25 dark:bg-black/50" />
        <RadixDialog.Content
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
            <RadixDialog.Close className="rounded p-1 text-ink-3 hover:bg-hover hover:text-ink" aria-label="Close">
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
