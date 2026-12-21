import { useMemo, useState, type ButtonHTMLAttributes, type InputHTMLAttributes, type ReactNode } from "react";
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import * as RadixPopover from "@radix-ui/react-popover";
import * as RadixDialog from "@radix-ui/react-dialog";
import { Check, ChevronDown, Search, X } from "lucide-react";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/** Classic Perfetto / Vivado 2px indeterminate horizontal progress bar. */
export function EdaProgressBar({ active, className }: { active: boolean; className?: string }) {
  return (
    <div className={cn("h-[2px] w-full overflow-hidden bg-transparent", active && "bg-[#D2E3FC]", className)} aria-hidden={!active}>
      {active && <div className="eda-progress-indeterminate h-full bg-[#0B57D0]" />}
    </div>
  );
}

/** Classic Vivado / Qt inline progress dialog box for empty loading panes. */
export function EdaBusyPane({
  title,
  subtitle,
  className,
}: {
  title: string;
  subtitle?: string;
  className?: string;
}) {
  return (
    <div className={cn("flex w-[320px] max-w-full flex-col gap-2 border border-border-strong bg-[#F7F8FA] p-3.5 text-left", className)} role="status" aria-live="polite">
      <div className="text-[11.5px] font-semibold text-ink">{title}</div>
      <div className="h-2.5 w-full overflow-hidden border border-border-strong bg-white">
        <div className="eda-progress-indeterminate h-full bg-[#0B57D0]" />
      </div>
      {subtitle && <div className="font-mono text-[10px] text-ink-subtle">{subtitle}</div>}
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
        "inline-flex shrink-0 items-center justify-center gap-1.5 font-sans font-medium whitespace-nowrap transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-rust disabled:pointer-events-none disabled:opacity-45",
        size === "sm" && "h-6 px-2 text-[11px]",
        size === "md" && "h-7 px-2.5 text-[11.5px]",
        size === "icon" && "h-6 w-6 p-0",
        variant === "default" && "border border-border-strong bg-[#F3F4F6] text-ink hover:bg-white",
        variant === "primary" && "border border-rust-hover bg-rust text-white hover:bg-rust-hover",
        variant === "active" && "border border-rust bg-rust-soft text-rust font-semibold",
        variant === "ghost" && "border border-transparent text-ink-muted hover:border-border-strong hover:bg-white hover:text-ink",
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
        "h-7 w-full border border-border-strong bg-white px-2 text-[11.5px] text-ink placeholder:text-ink-subtle outline-none focus:border-rust",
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

/** Sharp rectangular desktop combobox (Qt / Vivado style). */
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
            "inline-flex h-6 items-center justify-between gap-2 border border-border-strong bg-white px-2 text-[11px] text-ink hover:border-rust disabled:opacity-65",
            className,
          )}
        >
          <span className="truncate">{selected?.label ?? (loading ? loadingText : (value || placeholder))}</span>
          <ChevronDown className={cn("h-3 w-3 shrink-0 text-ink-subtle", open && "rotate-180 text-rust")} />
        </button>
      </RadixPopover.Trigger>
      <RadixPopover.Portal>
        <RadixPopover.Content
          align={align}
          sideOffset={2}
          className="z-50 w-[min(88vw,290px)] border border-border-strong bg-white text-ink shadow-md outline-none"
        >
          {showSearch && (
            <div className="relative border-b border-border bg-[#F3F4F6] p-1">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3 w-3 -translate-y-1/2 text-ink-subtle" />
              <input
                autoFocus
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter…"
                className="h-6 w-full border border-border-strong bg-white pr-2 pl-6 text-[11px] text-ink outline-none focus:border-rust"
              />
            </div>
          )}
          <div className="max-h-[280px] overflow-y-auto">
            {loading && allOptions.length === 0 ? (
              <div className="px-2.5 py-3 text-center text-[11px] text-ink-subtle">{loadingText}</div>
            ) : filteredGroups.length === 0 ? (
              <div className="px-2.5 py-3 text-center text-[11px] text-ink-subtle">
                {query.trim() ? "No matches" : emptyText}
              </div>
            ) : (
              filteredGroups.map((g, gi) => (
                <div key={g.label || gi} className={cn(gi > 0 && "border-t border-border")}>
                  {g.label && (
                    <div className="bg-[#EDF0F4] px-2 py-0.5 text-[10px] font-semibold text-ink-muted">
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
                            "flex w-full items-center justify-between gap-2 px-2 py-1 text-left text-[11px]",
                            opt.disabled
                              ? "cursor-not-allowed text-ink-subtle opacity-55"
                              : active
                                ? "bg-rust font-medium text-white"
                                : "text-ink hover:bg-[#E8F0FE]",
                          )}
                        >
                          <div className="min-w-0">
                            <div className="truncate">{opt.label}</div>
                            {opt.sub && <div className={cn("truncate font-mono text-[9.5px]", active ? "text-blue-100" : "text-ink-subtle")}>{opt.sub}</div>}
                          </div>
                          {active && <Check className="h-3 w-3 shrink-0" />}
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
          sideOffset={2}
          className="z-50 w-64 border border-border-strong bg-white text-ink shadow-md outline-none"
        >
          {title && <div className="border-b border-border bg-[#E4E7EC] px-2.5 py-1 text-[11px] font-semibold text-ink">{title}</div>}
          <div className="flex flex-col gap-2 p-2.5">{children}</div>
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
        <RadixDialog.Overlay className="fixed inset-0 z-50 bg-black/30" />
        <RadixDialog.Content className="fixed top-1/2 left-1/2 z-50 w-[min(92vw,560px)] -translate-x-1/2 -translate-y-1/2 border border-border-strong bg-[#F3F4F6] shadow-xl outline-none">
          <div className="flex items-center justify-between border-b border-border bg-[#DCE1E8] px-3 py-1.5">
            <RadixDialog.Title className="text-[12px] font-semibold text-ink">{title}</RadixDialog.Title>
            <RadixDialog.Close className="p-0.5 text-ink-muted hover:bg-white hover:text-ink">
              <X className="h-3.5 w-3.5" />
            </RadixDialog.Close>
          </div>
          {description && (
            <RadixDialog.Description className="border-b border-border bg-white px-3 py-1.5 text-[11px] text-ink-muted">
              {description}
            </RadixDialog.Description>
          )}
          <div className="p-3">{children}</div>
        </RadixDialog.Content>
      </RadixDialog.Portal>
    </RadixDialog.Root>
  );
}
