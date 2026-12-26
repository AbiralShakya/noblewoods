"""One block of the chip file on screen, with a circuit of yours in it: ``vlsr circuit`` for the workbench. A request on standard input, its answer on standard output."""
import json
import re
import sys
from typing import Any, Dict


def answer(q: Dict[str, Any]) -> Dict[str, Any]:
    import yaml
    from vlsr import circuit_answer
    from vlsr.stack.point import model_path
    spec = yaml.safe_load(q["spec"])
    if not isinstance(spec, dict):
        raise ValueError("This is not a chip file.")
    given = {k: f"x{q[k]:.6g}" for k in ("energy", "period") if q.get(k) is not None}
    # One process: a newer edit kills this one, and must leave no others behind.
    return {"ok": True, **circuit_answer.answer(q["block"], given, chip=spec, model=model_path(q["model"]), workers=1,
                                                steps=[("On screen", {k: q[k] for k in ("phase", "batch", "context")})])}


def main() -> int:
    from vlsr.stack import finite
    try:
        out = answer(json.loads(sys.stdin.read()))
    except Exception as error:           # a circuit the engine refuses: its message is the answer
        out = {"ok": False, "reason": re.sub(r"\s+", " ", str(error)).strip()[:1500] or type(error).__name__}
    print(json.dumps(finite(out), default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
