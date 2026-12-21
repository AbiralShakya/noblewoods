import { useState } from "react";
import { Button, UiDialog } from "./ui/primitives";

const SAMPLE_SPEC = `# Horizon-1 AI Accelerator
- Dense BF16 Matrix Compute: 750 TFLOP/s (375 TMAC/s)
- Vector Unit: 32 TFLOP/s FP32
- On-Die SRAM: 128 MiB at 32 TB/s
- Package Memory: 144 GB HBM3e at 4.8 TB/s
- TDP: 450 W`;

interface Props {
  onClose: () => void;
  onSubmit: (args: { file: File | null; text: string; kind: string }) => void | Promise<void>;
  busy: boolean;
  error: string | null;
}

/** Vivado-style "Add Design Source" wizard dialog. */
export function AttachModal({ onClose, onSubmit, busy, error }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState("");
  const [kind, setKind] = useState<"auto" | "hardware" | "kernel">("auto");

  return (
    <UiDialog
      open
      onOpenChange={(open) => !open && onClose()}
      title="Import Design Source"
      description="Load a hardware datasheet (PDF/Markdown), kernel source (CUDA/Triton/PyTorch), or model config.json."
    >
      <div className="flex flex-col gap-3 text-[11.5px]">
        <fieldset className="border border-border bg-white px-2.5 py-2">
          <legend className="px-1 text-[10.5px] font-semibold text-ink-muted">Source Type</legend>
          <div className="flex flex-wrap gap-4">
            {(
              [
                ["auto", "Auto-detect"],
                ["hardware", "Hardware Specification"],
                ["kernel", "Kernel / Model"],
              ] as const
            ).map(([k, lbl]) => (
              <label key={k} className="inline-flex cursor-pointer items-center gap-1.5">
                <input type="radio" name="src-kind" checked={kind === k} onChange={() => setKind(k)} className="accent-rust" />
                <span>{lbl}</span>
              </label>
            ))}
          </div>
        </fieldset>

        <div className="flex flex-col gap-1">
          <span className="text-[10.5px] font-semibold text-ink-muted">Source File</span>
          <input
            type="file"
            accept=".pdf,.md,.txt,.json,.yaml,.yml,.py,.cu,.cuh"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="block w-full border border-border-strong bg-white px-2 py-1 text-[11px] text-ink-muted file:mr-2.5 file:border file:border-border-strong file:bg-[#EDF0F4] file:px-2 file:py-0.5 file:text-[11px] file:text-ink"
          />
        </div>

        <div className="flex flex-col gap-1">
          <div className="flex items-center justify-between">
            <span className="text-[10.5px] font-semibold text-ink-muted">Or Paste Source Text</span>
            <button
              type="button"
              onClick={() => { setText(SAMPLE_SPEC); setKind("hardware"); }}
              className="text-[10.5px] text-rust hover:underline"
            >
              Insert Sample Spec
            </button>
          </div>
          <textarea
            rows={6}
            placeholder="Paste datasheet parameters, kernel source, or JSON config…"
            value={text}
            onChange={(e) => setText(e.target.value)}
            className="w-full border border-border-strong bg-white p-2 font-mono text-[11px] text-ink outline-none focus:border-rust"
          />
        </div>

        {error && (
          <div className="border border-bad/40 bg-bad-soft px-2.5 py-1.5 text-[11px] text-bad" role="alert">
            {error}
          </div>
        )}

        <div className="flex justify-end gap-2 border-t border-border pt-2.5">
          <Button onClick={onClose}>Cancel</Button>
          <Button
            variant="primary"
            disabled={busy || (!file && !text.trim())}
            onClick={() => onSubmit({ file, text, kind })}
          >
            {busy ? "Extracting…" : "Extract"}
          </Button>
        </div>
      </div>
    </UiDialog>
  );
}
