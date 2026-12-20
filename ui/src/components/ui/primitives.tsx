import type { ButtonHTMLAttributes, HTMLAttributes, InputHTMLAttributes, ReactNode, SelectHTMLAttributes } from "react";
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import * as RadixPopover from "@radix-ui/react-popover";
import * as RadixDialog from "@radix-ui/react-dialog";
import { X } from "lucide-react";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function Card({
  className,
  hero,
  ...props
}: HTMLAttributes<HTMLDivElement> & { hero?: boolean }) {
  return (
    <div
      className={cn(
        "rounded-2xl border bg-surface text-ink shadow-[0_1px_2px_rgba(31,26,23,0.04),0_10px_28px_-18px_rgba(31,26,23,0.10)] transition-colors",
        hero
          ? "border-rust-border shadow-[0_2px_6px_rgba(194,83,42,0.06),0_16px_36px_-20px_rgba(194,83,42,0.22)]"
          : "border-border hover:border-border-strong",
        className,
      )}
      {...props}
    />
  );
}

export function CardHeader({ className, ...props }: HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn("flex flex-wrap items-center gap-2.5 border-b border-canvas-subtle px-5 py-4", className)}
      {...props}
    />
  );
}

export function CardTitle({ className, ...props }: HTMLAttributes<HTMLHeadingElement>) {
  return <h3 className={cn("text-sm font-semibold tracking-tight text-ink", className)} {...props} />;
}

export function CardBody({ className, ...props }: HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("p-5", className)} {...props} />;
}

type BtnVariant = "default" | "primary" | "secondary" | "ghost" | "active";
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
        "inline-flex shrink-0 items-center justify-center gap-1.5 rounded-full font-medium whitespace-nowrap transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rust/30 disabled:pointer-events-none disabled:opacity-50",
        size === "sm" && "h-8 px-3 text-xs",
        size === "md" && "h-9 px-4 text-sm",
        size === "icon" && "h-8 w-8 rounded-xl p-0",
        variant === "default" && "border border-border bg-surface text-ink-muted hover:border-border-strong hover:bg-surface-soft hover:text-ink",
        variant === "primary" && "border border-rust bg-rust text-white shadow-sm hover:bg-rust-hover",
        variant === "secondary" && "border border-border bg-canvas-subtle text-ink hover:border-border-strong",
        variant === "active" && "border border-rust bg-rust-soft text-rust font-semibold",
        variant === "ghost" && "border border-transparent bg-transparent text-ink-muted hover:bg-canvas-subtle hover:text-ink",
        className,
      )}
      {...props}
    />
  );
}

type BadgeTone = "neutral" | "rust" | "ok" | "warn" | "bad";

export function Badge({
  tone = "neutral",
  className,
  ...props
}: HTMLAttributes<HTMLSpanElement> & { tone?: BadgeTone }) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold tracking-tight whitespace-nowrap",
        tone === "neutral" && "bg-canvas-subtle text-ink-muted",
        tone === "rust" && "bg-rust-soft text-rust",
        tone === "ok" && "bg-ok-soft text-ok",
        tone === "warn" && "bg-warn-soft text-warn",
        tone === "bad" && "bg-bad-soft text-bad",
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
        "h-9 w-full rounded-xl border border-border bg-surface px-3 text-sm text-ink placeholder:text-ink-subtle outline-none transition focus:border-rust focus:ring-2 focus:ring-rust/20",
        className,
      )}
      {...props}
    />
  );
}

export function Select({ className, ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select
      className={cn(
        "h-9 w-full rounded-xl border border-border bg-surface px-3 text-sm text-ink outline-none transition focus:border-rust focus:ring-2 focus:ring-rust/20",
        className,
      )}
      {...props}
    />
  );
}

export function SegmentedControl<T extends string>({
  value,
  onChange,
  options,
  className,
}: {
  value: T;
  onChange: (v: T) => void;
  options: Array<{ id: T; label: string }>;
  className?: string;
}) {
  return (
    <div className={cn("inline-flex items-center gap-0.5 rounded-full border border-border bg-canvas-subtle p-1", className)}>
      {options.map((opt) => (
        <button
          key={opt.id}
          type="button"
          onClick={() => onChange(opt.id)}
          className={cn(
            "h-7 rounded-full px-3 text-xs font-medium whitespace-nowrap transition-all",
            value === opt.id
              ? "bg-surface text-rust font-semibold shadow-xs"
              : "text-ink-muted hover:text-ink",
          )}
        >
          {opt.label}
        </button>
      ))}
    </div>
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
          className="z-50 w-80 rounded-2xl border border-border bg-surface p-4 text-ink shadow-[0_16px_42px_-12px_rgba(31,26,23,0.18),0_2px_8px_rgba(31,26,23,0.06)] outline-none"
        >
          {title && <div className="mb-2.5 text-sm font-semibold text-ink">{title}</div>}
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
        <RadixDialog.Overlay className="fixed inset-0 z-50 bg-ink/35 backdrop-blur-xs" />
        <RadixDialog.Content className="fixed top-1/2 left-1/2 z-50 w-[min(92vw,580px)] -translate-x-1/2 -translate-y-1/2 rounded-2xl border border-border bg-surface p-6 shadow-[0_24px_60px_-16px_rgba(31,26,23,0.28)] outline-none">
          <div className="mb-4 flex items-start justify-between gap-4">
            <div>
              <RadixDialog.Title className="text-base font-semibold text-ink">{title}</RadixDialog.Title>
              {description && (
                <RadixDialog.Description className="mt-0.5 text-xs text-ink-subtle">
                  {description}
                </RadixDialog.Description>
              )}
            </div>
            <RadixDialog.Close asChild>
              <Button variant="ghost" size="icon" aria-label="Close">
                <X className="h-4 w-4" />
              </Button>
            </RadixDialog.Close>
          </div>
          {children}
        </RadixDialog.Content>
      </RadixDialog.Portal>
    </RadixDialog.Root>
  );
}
