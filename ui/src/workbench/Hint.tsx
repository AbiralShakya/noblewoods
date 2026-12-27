import type { ReactNode } from "react";
import { cn } from "../components/ui/primitives";

/** One plain line over what follows, while its row (`group`) is pointed at or has the focus. Nothing on the page moves. */
export function Hint({ children, id, className }: { children: ReactNode; id?: string; className?: string }) {
  return <span role="tooltip" id={id} className={cn("pointer-events-none invisible absolute top-full left-2 z-30 w-[280px] rounded-[5px] border border-rule-strong bg-raised px-2 py-1.5 text-left text-[11.5px] leading-[1.45] font-normal whitespace-normal text-ink opacity-0 shadow-[0_4px_12px_rgba(0,0,0,0.12)] transition-opacity group-focus-within:visible group-focus-within:opacity-100 group-hover:visible group-hover:opacity-100 group-hover:delay-300", className)}>{children}</span>;
}
