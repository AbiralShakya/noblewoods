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
        "rounded-2xl border-[1.5px] border-ink bg-surface text-ink shadow-[4px_4px_0_#E4DACB]",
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

export function Select({ className, children, ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <div className={cn("relative inline-flex w-full items-center", className)}>
      <select
        className="h-9 w-full cursor-pointer appearance-none rounded-lg border-[1.5px] border-ink bg-surface py-0 pr-8 pl-3 font-mono text-xs font-semibold text-ink shadow-[2px_2px_0_#E4DACB] outline-none transition hover:border-rust focus:border-rust"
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
          className="z-50 w-80 rounded-xl border-[1.5px] border-ink bg-surface p-4 text-ink shadow-[4px_4px_0_#E4DACB] outline-none"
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
              {description && <RadixDialog.Description className="mt-1 text-xs text-ink-subtle">{description}</RadixDialog.Description>}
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
