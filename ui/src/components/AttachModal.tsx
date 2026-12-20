import { useState } from "react";
import { Button, SegmentedControl, UiDialog } from "./ui/primitives";

interface Props {
  onClose: () => void;
  onSubmit: (args: { file: File | null; text: string; kind: string }) => void | Promise<void>;
  busy: boolean;
  error: string | null;
}

export function AttachModal({ onClose, onSubmit, busy, error }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState("");
  const [kind, setKind] = useState<"auto" | "hardware" | "kernel">("auto");

  return (
    <UiDialog
      open
      onOpenChange={(open) => !open && onClose()}
      title="Attach chip spec or kernel"
      description="PDF datasheet, Markdown spec, Triton/CUDA/PyTorch code, or Hugging Face config.json"
    >
      <div className="flex flex-col gap-3.5">
        <SegmentedControl
          value={kind}
          onChange={setKind}
          options={[
            { id: "auto", label: "Auto-detect" },
            { id: "hardware", label: "Chip spec" },
            { id: "kernel", label: "Kernel / Model" },
          ]}
        />

        <input
          type="file"
          accept=".pdf,.md,.txt,.json,.yaml,.yml,.py,.cu,.cuh"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          className="block w-full rounded-xl border border-border bg-surface-soft px-3 py-2 text-xs text-ink-muted file:mr-3 file:rounded-full file:border-0 file:bg-rust-soft file:px-3 file:py-1 file:text-xs file:font-semibold file:text-rust"
        />

        <textarea
          rows={6}
          placeholder="Or paste datasheet excerpts, kernel code, or model config JSON here…"
          value={text}
          onChange={(e) => setText(e.target.value)}
          className="w-full rounded-xl border border-border bg-surface-soft p-3 font-mono text-xs text-ink placeholder:text-ink-subtle outline-none focus:border-rust focus:ring-2 focus:ring-rust/20"
        />

        {error && <div className="rounded-xl border border-bad/25 bg-bad-soft px-3 py-2 text-xs text-bad">{error}</div>}

        <div className="flex justify-end gap-2 pt-1">
          <Button variant="ghost" onClick={onClose}>Cancel</Button>
          <Button
            variant="primary"
            disabled={busy || (!file && !text.trim())}
            onClick={() => onSubmit({ file, text, kind })}
          >
            {busy ? "Extracting…" : "Extract & Review"}
          </Button>
        </div>
      </div>
    </UiDialog>
  );
}
