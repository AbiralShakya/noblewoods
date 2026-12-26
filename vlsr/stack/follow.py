"""``vlsr follow`` for the workbench: a change, and the most each part of the same step could give. A request on standard input, its answer on standard output."""
import json
import re
import sys
from typing import Any, Dict


def answer(q: Dict[str, Any]) -> Dict[str, Any]:
    import yaml

    from vlsr import follow
    from vlsr.circuit_parts import BLOCKS
    from vlsr.stack.point import model_path
    chip = q.get("chip") or yaml.safe_load(q["spec"])
    point = dict(model=model_path(q["model"]), chip=chip, phase=q["step"], batch=q.get("batch"), context=q["context"], chips=q["chips"], splits=q["splits"], workers=1)
    if q["what"] in BLOCKS:
        change = follow.answer(q["what"], {k: f"x{q[k]:.6g}" for k in ("energy", "period") if q.get(k) is not None}, **point)
    else:
        change = follow.answer(q["what"], faster=f"{q['faster']:.6g}x", **point)
    most = follow.answer(**point)
    return {"ok": True, **change, "parts": most["parts"], "why": [line.strip() for line in follow._why(change)]}


def main() -> int:
    from vlsr.stack import finite
    try:
        out = answer(json.loads(sys.stdin.read()))
    except Exception as error:
        out = {"ok": False, "reason": re.sub(r"\s+", " ", str(error)).strip()[:1500] or type(error).__name__}
    print(json.dumps(finite(out), default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
