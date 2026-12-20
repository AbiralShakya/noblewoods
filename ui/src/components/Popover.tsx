import { useCallback, useState } from "react";
import { useDismiss } from "../util";
import { coerce, formatValue } from "../config";

/** Inline popover for recording a user-asserted value with its source. */
export function AssertPopover({
  path, label, current, onAssert, onClose, style,
}: {
  path: string;
  label: string;
  current: unknown;
  onAssert: (value: unknown, source: string) => void;
  onClose: () => void;
  style?: React.CSSProperties;
}) {
  const [val, setVal] = useState(formatValue(current));
  const [src, setSrc] = useState("");
  const close = useCallback(onClose, [onClose]);
  const ref = useDismiss(true, close);
  return (
    <div className="pop" ref={ref} style={{ width: 280, ...style }} onClick={(e) => e.stopPropagation()}>
      <h4>Override as asserted</h4>
      <div className="faint mono" style={{ fontSize: 10.5, marginBottom: 8, wordBreak: "break-all" }}>{path}</div>
      <form
        className="col"
        onSubmit={(e) => {
          e.preventDefault();
          onAssert(coerce(val, current), src.trim());
          onClose();
        }}
      >
        <label className="field">
          {label} value
          <input className="input mono" autoFocus value={val} onChange={(e) => setVal(e.target.value)} />
        </label>
        <label className="field">
          Source
          <input className="input" value={src} placeholder="e.g. vendor datasheet p.12, lab measurement" onChange={(e) => setSrc(e.target.value)} />
        </label>
        <div className="faint" style={{ fontSize: 11 }}>
          Replaces the derived estimate everywhere it is used, labeled <span className="pill asserted">asserted</span> in results and exports.
        </div>
        <div className="row" style={{ justifyContent: "flex-end" }}>
          <button type="button" className="btn sm ghost" onClick={onClose}>Cancel</button>
          <button type="submit" className="btn sm primary" disabled={!src.trim()}>Assert</button>
        </div>
      </form>
    </div>
  );
}

/** Small popover to set any config path to a value. */
export function KnobPopover({
  path, current, onSet, onClose, style,
}: {
  path: string;
  current: unknown;
  onSet: (value: unknown) => void;
  onClose: () => void;
  style?: React.CSSProperties;
}) {
  const [val, setVal] = useState(current === undefined ? "" : formatValue(current));
  const close = useCallback(onClose, [onClose]);
  const ref = useDismiss(true, close);
  return (
    <div className="pop" ref={ref} style={{ width: 280, ...style }}>
      <h4>Set knob</h4>
      <div className="faint mono" style={{ fontSize: 10.5, marginBottom: 8, wordBreak: "break-all" }}>{path}</div>
      <form
        className="row"
        onSubmit={(e) => {
          e.preventDefault();
          if (val.trim() === "") return;
          onSet(coerce(val, current));
          onClose();
        }}
      >
        <input className="input mono grow" autoFocus value={val} placeholder={current === undefined ? "not set (model default)" : ""} onChange={(e) => setVal(e.target.value)} />
        <button className="btn sm primary" type="submit">Set</button>
      </form>
    </div>
  );
}
