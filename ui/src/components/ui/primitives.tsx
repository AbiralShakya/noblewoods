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
        "rounded-[3px] border border-border bg-surface text-ink",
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
    <span className={cn("inline-flex h-3.5 items-end gap-[2.5px]", className)} aria-hidden="true">
      <span className="animate-bar-osc inline-block h-full w-[2.5px] rounded-[0.5px] bg-current" style={{ animationDelay: "0ms" }} />
      <span className="animate-bar-osc inline-block h-full w-[2.5px] rounded-[0.5px] bg-current" style={{ animationDelay: "180ms" }} />
      <span className="animate-bar-osc inline-block h-full w-[2.5px] rounded-[0.5px] bg-current" style={{ animationDelay: "360ms" }} />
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
    <div className={cn("flex flex-col items-center justify-center gap-1.5 px-6 py-10 text-center", className)} role="status" aria-live="polite">
      <div className="inline-flex items-center gap-2 text-xs font-semibold text-rust">
        <span>{title}</span>
        <ThreeBarSpinner />
      </div>
      {subtitle && <div className="text-[11px] text-ink-subtle">{subtitle}</div>}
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
        "inline-flex shrink-0 items-center justify-center gap-1.5 rounded-[3px] font-sans font-medium whitespace-nowrap transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rust/30 disabled:pointer-events-none disabled:opacity-45",
        size === "sm" && "h-7 px-2.5 text-[11.5px]",
        size === "md" && "h-8 px-3 text-xs",
        size === "icon" && "h-7 w-7 p-0",
        variant === "default" && "border border-border-strong bg-surface text-ink hover:bg-canvas-subtle",
        variant === "primary" && "border border-rust-hover bg-rust text-white hover:bg-rust-hover",
        variant === "active" && "border border-rust bg-rust-soft text-rust font-semibold",
        variant === "ghost" && "border border-transparent text-ink-muted hover:border-border hover:bg-surface hover:text-ink",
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
        "h-8 w-full rounded-[3px] border border-border-strong bg-surface px-2.5 text-xs text-ink placeholder:text-ink-subtle outline-none transition focus:border-rust focus:ring-1 focus:ring-rust/25",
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
            "inline-flex h-7 items-center justify-between gap-2 rounded-[3px] border border-border-strong bg-surface px-2.5 text-[11.5px] font-medium text-ink transition hover:border-rust disabled:cursor-wait disabled:opacity-65",
            className,
          )}
        >
          <span className="truncate">{loading && !selected ? loadingText : (selected?.label ?? placeholder)}</span>
          <ChevronDown className={cn("h-3.5 w-3.5 shrink-0 text-ink-subtle transition-transform", open && "rotate-180 text-rust")} />
        </button>
      </RadixPopover.Trigger>
      <RadixPopover.Portal>
        <RadixPopover.Content
          align={align}
          sideOffset={4}
          className="z-50 w-[min(88vw,310px)] overflow-hidden rounded-[3px] border border-border-strong bg-surface p-1 text-ink shadow-md outline-none"
        >
          {showSearch && (
            <div className="relative mb-1">
              <Search className="pointer-events-none absolute top-1/2 left-2 h-3.5 w-3.5 -translate-y-1/2 text-ink-subtle" />
              <input
                autoFocus
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter…"
                className="h-7 w-full rounded-[2px] border border-border bg-surface-soft pr-2 pl-7 text-[11.5px] text-ink placeholder:text-ink-subtle outline-none focus:border-rust focus:bg-surface"
              />
            </div>
          )}
          <div className="max-h-[300px] overflow-y-auto">
            {loading && allOptions.length === 0 ? (
              <div className="px-2.5 py-4 text-center text-[11.5px] text-ink-subtle">{loadingText}</div>
            ) : filteredGroups.length === 0 ? (
              <div className="px-2.5 py-4 text-center text-[11.5px] text-ink-subtle">
                {query.trim() ? "No matches" : emptyText}
              </div>
            ) : (
              filteredGroups.map((g, gi) => (
                <div key={g.label || gi} className={cn(gi > 0 && "mt-1 border-t border-border pt-1")}>
                  {g.label && (
                    <div className="px-2 py-1 text-[10px] font-semibold uppercase tracking-wider text-ink-subtle">
                      {g.label}
                    </div>
                  )}
                  <div className="flex flex-col">
                    {g.options.map((opt) => {
                      const active = opt.value === value;
                      return (
                        <button
                          key={opt.value}
                          type="button"
                          disabled={opt.disabled}
                          onClick={() => { if (!opt.disabled) { onChange(opt.value); setOpen(false); } }}
                          className={cn(
                            "flex w-full items-center justify-between gap-2 rounded-[2px] px-2 py-1 text-left text-[11.5px] transition-colors",
                            opt.disabled
                              ? "cursor-not-allowed text-ink-subtle opacity-55"
                              : active
                                ? "bg-rust-soft font-semibold text-rust"
                                : "text-ink hover:bg-canvas-subtle",
                          )}
                        >
                          <div className="min-w-0">
                            <div className="truncate">{opt.label}</div>
                            {opt.sub && <div className="truncate font-mono text-[10px] font-normal text-ink-subtle">{opt.sub}</div>}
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
          sideOffset={4}
          className="z-50 w-72 rounded-[3px] border border-border-strong bg-surface p-3 text-ink shadow-md outline-none"
        >
          {title && <div className="mb-2.5 border-b border-border pb-1.5 text-[11.5px] font-semibold text-ink">{title}</div>}
          <div className="flex flex-col gap-2.5">{children}</div>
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
        <RadixDialog.Overlay className="fixed inset-0 z-50 bg-slate-900/35" />
        <RadixDialog.Content className="fixed top-1/2 left-1/2 z-50 w-[min(92vw,580px)] -translate-x-1/2 -translate-y-1/2 rounded-[3px] border border-border-strong bg-surface shadow-xl outline-none">
          <div className="flex items-start justify-between gap-4 border-b border-border bg-canvas-subtle px-4 py-2.5">
            <div>
              <RadixDialog.Title className="text-[13px] font-semibold text-ink">{title}</RadixDialog.Title>
              {description && <RadixDialog.Description className="mt-0.5 text-[11.5px] text-ink-muted">{description}</RadixDialog.Description>}
            </div>
            <RadixDialog.Close className="rounded-[2px] p-1 text-ink-subtle hover:bg-border/50 hover:text-ink">
              <X className="h-3.5 w-3.5" />
            </RadixDialog.Close>
          </div>
          <div className="p-4">{children}</div>
        </RadixDialog.Content>
      </RadixDialog.Portal>
    </RadixDialog.Root>
  );
}
