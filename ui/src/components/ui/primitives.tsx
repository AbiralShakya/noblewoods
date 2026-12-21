import { useMemo, useState, type ButtonHTMLAttributes, type HTMLAttributes, type InputHTMLAttributes, type ReactNode } from "react";
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import * as RadixPopover from "@radix-ui/react-popover";
import * as RadixDialog from "@radix-ui/react-dialog";
import { Check, ChevronDown, Search, X } from "lucide-react";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function Card({ className, ...props }: HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn(
        "rounded-2xl border-[1.5px] border-ink bg-surface text-ink shadow-[4px_4px_0_#E4DACB]",
        className,
      )}
      {...props}
    />
  );
}

export function LiveScanBar({ active }: { active: boolean; className?: string }) {
  if (!active) return null;
  return null;
}

export function ThreeBarSpinner({ className }: { className?: string }) {
  return (
    <span className={cn("inline-flex h-3.5 items-end gap-[3px]", className)} aria-hidden="true">
      <span className="animate-bar-osc inline-block h-full w-[3px] rounded-[1px] bg-current" style={{ animationDelay: "0ms" }} />
      <span className="animate-bar-osc inline-block h-full w-[3px] rounded-[1px] bg-current" style={{ animationDelay: "180ms" }} />
      <span className="animate-bar-osc inline-block h-full w-[3px] rounded-[1px] bg-current" style={{ animationDelay: "360ms" }} />
    </span>
  );
}

export function InstrumentLoader({
  title,
  subtitle,
  className,
}: {
  title: string;
  subtitle?: string;
  className?: string;
}) {
  return (
    <div className={cn("flex flex-col items-center justify-center gap-2 px-6 py-12 text-center", className)} role="status" aria-live="polite">
      <div className="inline-flex items-center gap-2 font-mono text-xs font-bold uppercase tracking-wider text-rust">
        <span>{title}</span>
        <ThreeBarSpinner />
      </div>
      {subtitle && <div className="font-mono text-[10.5px] text-ink-subtle">{subtitle}</div>}
    </div>
  );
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
        "inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg font-mono font-semibold uppercase tracking-wide whitespace-nowrap transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rust/30 disabled:pointer-events-none disabled:opacity-45",
        size === "sm" && "h-8 px-2.5 text-[11px]",
        size === "md" && "h-9 px-3.5 text-xs",
        size === "icon" && "h-8 w-8 p-0",
        variant === "default" && "border-[1.5px] border-ink bg-surface text-ink shadow-[2px_2px_0_#E4DACB] hover:border-rust hover:text-rust",
        variant === "primary" && "border-[1.5px] border-ink bg-rust text-[#FAF7F2] shadow-[2px_2px_0_#1F1A17] hover:bg-rust-hover",
        variant === "active" && "border-[1.5px] border-ink bg-surface text-rust shadow-[2px_2px_0_#1F1A17]",
        variant === "ghost" && "border border-transparent text-ink-muted hover:border-border-strong hover:bg-surface hover:text-ink",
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
        "h-9 w-full rounded-lg border-[1.5px] border-ink bg-surface px-3 font-mono text-xs font-semibold text-ink placeholder:text-ink-subtle shadow-[2px_2px_0_#E4DACB] outline-none transition focus:border-rust",
        className,
      )}
      {...props}
    />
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

export function MenuSelect({
  value,
  onChange,
  options,
  groups,
  placeholder = "Select…",
  loadingText = "Loading…",
  emptyText = "No options available",
  loading = false,
  disabled = false,
  ariaLabel,
  className,
  searchable,
  align = "start",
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
            "inline-flex h-8 items-center justify-between gap-2 rounded-lg border-[1.5px] border-ink bg-surface px-2.5 font-mono text-[11px] font-semibold text-ink shadow-[2px_2px_0_#E4DACB] transition hover:border-rust hover:text-rust disabled:cursor-wait disabled:opacity-65",
            className,
          )}
        >
          <span className="truncate">{loading && !selected ? loadingText : (selected?.label ?? placeholder)}</span>
          <ChevronDown className={cn("h-3.5 w-3.5 shrink-0 text-ink-muted transition-transform", open && "rotate-180 text-rust")} />
        </button>
      </RadixPopover.Trigger>
      <RadixPopover.Portal>
        <RadixPopover.Content
          align={align}
          sideOffset={6}
          className="z-50 w-[min(88vw,310px)] overflow-hidden rounded-xl border-[1.5px] border-ink bg-surface p-1.5 text-ink shadow-[4px_4px_0_#1F1A17] outline-none"
        >
          {showSearch && (
            <div className="relative mb-1.5">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-ink-subtle" />
              <input
                autoFocus
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter…"
                className="h-8 w-full rounded-lg border border-border-strong bg-canvas pr-2.5 pl-8 font-mono text-[11px] text-ink placeholder:text-ink-subtle outline-none focus:border-ink focus:bg-surface"
              />
            </div>
          )}
          <div className="max-h-[300px] overflow-y-auto pr-0.5">
            {loading && allOptions.length === 0 ? (
              <div className="px-2.5 py-4 text-center font-mono text-[11px] text-ink-subtle">{loadingText}</div>
            ) : filteredGroups.length === 0 ? (
              <div className="px-2.5 py-4 text-center font-mono text-[11px] text-ink-subtle">
                {query.trim() ? "No matches" : emptyText}
              </div>
            ) : (
              filteredGroups.map((g, gi) => (
                <div key={g.label || gi} className={cn(gi > 0 && "mt-1.5 border-t border-dashed border-border-strong pt-1.5")}>
                  {g.label && (
                    <div className="px-2 py-1 font-mono text-[9.5px] font-bold uppercase tracking-wider text-ink-subtle">
                      {g.label}
                    </div>
                  )}
                  <div className="flex flex-col gap-0.5">
                    {g.options.map((opt) => {
                      const active = opt.value === value;
                      return (
                        <button
                          key={opt.value}
                          type="button"
                          disabled={opt.disabled}
                          onClick={() => { if (!opt.disabled) { onChange(opt.value); setOpen(false); } }}
                          className={cn(
                            "flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left font-mono text-[11px] transition",
                            opt.disabled
                              ? "cursor-not-allowed border border-transparent text-ink-subtle opacity-60"
                              : active
                                ? "border border-ink bg-rust-soft font-bold text-rust"
                                : "border border-transparent text-ink hover:bg-canvas-subtle",
                          )}
                        >
                          <div className="min-w-0">
                            <div className="truncate">{opt.label}</div>
                            {opt.sub && <div className="truncate text-[9.5px] font-normal text-ink-subtle">{opt.sub}</div>}
                          </div>
                          {active && <Check className="h-3.5 w-3.5 shrink-0 text-rust" />}
                        </button>
                      );
                    })}
                  </div>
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
}: {
  trigger: ReactNode;
  title?: string;
  open?: boolean;
  onOpenChange?: (v: boolean) => void;
  children: ReactNode;
}) {
  return (
    <RadixPopover.Root open={open} onOpenChange={onOpenChange}>
      <RadixPopover.Trigger asChild>{trigger}</RadixPopover.Trigger>
      <RadixPopover.Portal>
        <RadixPopover.Content
          align="end"
          sideOffset={8}
          className="z-50 w-80 rounded-xl border-[1.5px] border-ink bg-surface p-4 text-ink shadow-[4px_4px_0_#1F1A17] outline-none"
        >
          {title && <div className="mb-3 font-mono text-xs font-bold uppercase tracking-wider text-ink">{title}</div>}
          <div className="flex flex-col gap-3">{children}</div>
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
}: {
  open: boolean;
  onOpenChange: (v: boolean) => void;
  title: string;
  description?: string;
  children: ReactNode;
}) {
  return (
    <RadixDialog.Root open={open} onOpenChange={onOpenChange}>
      <RadixDialog.Portal>
        <RadixDialog.Overlay className="fixed inset-0 z-50 bg-ink/30 backdrop-blur-xs" />
        <RadixDialog.Content className="fixed top-1/2 left-1/2 z-50 w-[min(92vw,560px)] -translate-x-1/2 -translate-y-1/2 rounded-2xl border-[1.5px] border-ink bg-surface p-6 shadow-[6px_6px_0_#1F1A17] outline-none">
          <div className="mb-4 flex items-start justify-between gap-4">
            <div>
              <RadixDialog.Title className="font-mono text-sm font-bold uppercase tracking-wide text-ink">{title}</RadixDialog.Title>
              {description && <RadixDialog.Description className="mt-1 font-mono text-[11px] text-ink-subtle">{description}</RadixDialog.Description>}
            </div>
            <RadixDialog.Close asChild>
              <Button variant="ghost" size="icon" aria-label="Close"><X className="h-4 w-4" /></Button>
            </RadixDialog.Close>
          </div>
          {children}
        </RadixDialog.Content>
      </RadixDialog.Portal>
    </RadixDialog.Root>
  );
}
