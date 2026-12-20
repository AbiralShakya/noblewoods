import type { ButtonHTMLAttributes, HTMLAttributes, InputHTMLAttributes, ReactNode, SelectHTMLAttributes } from "react";
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import * as RadixPopover from "@radix-ui/react-popover";
import * as RadixDialog from "@radix-ui/react-dialog";
import { ChevronDown, X } from "lucide-react";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function Card({ className, ...props }: HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn(
        "rounded-3xl border border-border/80 bg-surface text-ink shadow-[0_1px_2px_rgba(31,26,23,0.03),0_12px_32px_-20px_rgba(31,26,23,0.10)]",
        className,
      )}
      {...props}
    />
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
        "inline-flex shrink-0 items-center justify-center gap-1.5 rounded-full font-medium whitespace-nowrap transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rust/25 disabled:pointer-events-none disabled:opacity-45",
        size === "sm" && "h-8 px-3 text-xs",
        size === "md" && "h-9 px-4 text-sm",
        size === "icon" && "h-8 w-8 rounded-full p-0",
        variant === "default" && "border border-border bg-surface text-ink-muted hover:border-border-strong hover:text-ink",
        variant === "primary" && "bg-rust text-white hover:bg-rust-hover",
        variant === "active" && "bg-rust-soft text-rust font-semibold",
        variant === "ghost" && "text-ink-muted hover:bg-canvas-subtle hover:text-ink",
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
        "h-9 w-full rounded-xl border border-border bg-surface-soft px-3 text-sm text-ink placeholder:text-ink-subtle outline-none transition focus:border-rust focus:bg-surface focus:ring-2 focus:ring-rust/15",
        className,
      )}
      {...props}
    />
  );
}

export function Select({ className, children, ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <div className={cn("relative inline-flex w-full items-center", className)}>
      <select
        className="h-9 w-full cursor-pointer appearance-none rounded-xl border border-border bg-surface-soft py-0 pr-8 pl-3 text-sm text-ink outline-none transition hover:border-border-strong focus:border-rust focus:bg-surface focus:ring-2 focus:ring-rust/15"
        {...props}
      >
        {children}
      </select>
      <ChevronDown className="pointer-events-none absolute right-2.5 h-3.5 w-3.5 text-ink-subtle" />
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
          className="z-50 w-80 rounded-2xl border border-border bg-surface p-4 text-ink shadow-[0_18px_44px_-12px_rgba(31,26,23,0.18)] outline-none"
        >
          {title && <div className="mb-3 text-sm font-semibold text-ink">{title}</div>}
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
        <RadixDialog.Content className="fixed top-1/2 left-1/2 z-50 w-[min(92vw,560px)] -translate-x-1/2 -translate-y-1/2 rounded-3xl border border-border bg-surface p-6 shadow-[0_24px_60px_-16px_rgba(31,26,23,0.24)] outline-none">
          <div className="mb-4 flex items-start justify-between gap-4">
            <div>
              <RadixDialog.Title className="text-base font-semibold text-ink">{title}</RadixDialog.Title>
              {description && <RadixDialog.Description className="mt-0.5 text-xs text-ink-subtle">{description}</RadixDialog.Description>}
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
