import { useState } from "react";
import { IconClose } from "../icons";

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
    <div className="modal-backdrop" onMouseDown={onClose}>
      <div className="modal" onMouseDown={(e) => e.stopPropagation()} role="dialog" aria-label="Attach specification or kernel">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <div>
            <div style={{ fontWeight: 700, fontSize: 16 }}>Attach chip spec or kernel</div>
            <div className="faint" style={{ fontSize: 12.5 }}>
              PDF datasheet, Markdown spec, Triton/CUDA/PyTorch code, or Hugging Face config.json
            </div>
          </div>
          <button type="button" className="icon-btn" onClick={onClose}><IconClose /></button>
        </div>

        <div className="seg-ctrl">
          {(["auto", "hardware", "kernel"] as const).map((k) => (
            <button key={k} type="button" className={kind === k ? "on" : ""} onClick={() => setKind(k)}>
              {k === "auto" ? "Auto-detect" : k === "hardware" ? "Chip spec" : "Kernel / Model"}
            </button>
          ))}
        </div>

        <input
          type="file"
          className="input"
          style={{ paddingTop: 6 }}
          accept=".pdf,.md,.txt,.json,.yaml,.yml,.py,.cu,.cuh"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
        />

        <textarea
          className="yaml-box"
          style={{ minHeight: 140 }}
          placeholder="Or paste datasheet excerpts, kernel code, or model config JSON here…"
          value={text}
          onChange={(e) => setText(e.target.value)}
        />

        {error && <div className="banner bad">{error}</div>}

        <div className="row" style={{ justifyContent: "flex-end" }}>
          <button type="button" className="btn ghost" onClick={onClose}>Cancel</button>
          <button
            type="button"
            className="btn primary"
            disabled={busy || (!file && !text.trim())}
            onClick={() => onSubmit({ file, text, kind })}
          >
            {busy ? "Extracting…" : "Extract & Review"}
          </button>
        </div>
      </div>
    </div>
  );
}
