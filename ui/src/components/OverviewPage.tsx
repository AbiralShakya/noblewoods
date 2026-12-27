import { useState, type ReactNode } from "react";
import { ThreadLine, setThread, useThread, type Thread } from "../thread";
import { cn } from "./ui/primitives";
import { StackOverview, type StackChip } from "./StackOverview";

/** The work the comparison is of: it has generating and reading prompts only, so for a training pass it says that it shows something else. */
export const compared = (phase: string) => phase === "prefill" ? { says: "reading prompts", other: false }
  : phase === "decode" ? { says: "generating", other: false } : { says: "generating. It has no training passes", other: true };

/** Overview: the design of every other page followed through the whole stack, then chips compared. */
export function OverviewPage({ chips, onOpenCircuits, actions, children }: {
  chips: StackChip[];
  onOpenCircuits: (page: string) => void;
  /** What can be done with the comparison. */
  actions: ReactNode;
  /** The comparison of chips. */
  children: ReactNode;
}) {
  const [t] = useThread(), [beside, setBeside] = useState<string | null>(null);
  /** A way out that the server tried: settings, and fields of the design beside them. */
  const take = ({ label: _, set, ...fields }: Record<string, unknown>) => setThread((now) => ({
    ...(fields as Partial<Thread>), set: Object.fromEntries(Object.entries({ ...now.set, ...(set as Record<string, number | string | null>) }).filter(([, v]) => v !== null)) as Thread["set"],
  }));
  return (
    <div className="flex min-h-0 w-full flex-1 flex-col bg-bg">
      <ThreadLine />
      <div className="min-h-0 flex-1 overflow-y-auto">
        <StackOverview thread={t} chips={chips} beside={beside === t.chip && !Object.keys(t.set).length ? null : beside} onBeside={setBeside} onFix={take} onClear={() => setThread({ set: {} })} onOpen={onOpenCircuits} />
        <div className="flex items-center justify-between gap-3 border-t border-rule px-4 pt-3 pb-2"><h2 className="text-[13px] font-semibold text-ink">Compare chips <span className={cn("ml-1.5 font-normal", compared(t.phase).other ? "text-warn" : "text-ink-3")}>{compared(t.phase).says}</span></h2><div className="flex flex-wrap items-center gap-1">{actions}</div></div>
        <div className="flex h-[max(620px,calc(100dvh-160px))] flex-col border-t border-rule">{children}</div>
      </div>
    </div>
  );
}
