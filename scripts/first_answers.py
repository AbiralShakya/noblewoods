"""ui/src/workbench/first.json: what the app shows before its engine has answered, on the page that opens, in the Overview and in Circuits, and on the example in Circuits.

    vlsr ui --port 8801 --no-browser &
    python scripts/first_answers.py 8801          # then build the app again: npm run build in ui/

They are the engine's own answers of that server. The app marks them as an earlier run, with their date, until the engine has answered again."""
import json
import re
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ui/src/workbench/first.json"


def ask(port, path, body=None):
    request = urllib.request.Request(f"http://localhost:{port}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(request, timeout=900).read())


def main():
    port, page = sys.argv[1], {"chip": "nw45_vlsr_realistic", "base": "nw45_vlsr_realistic", "model": "qwen4_35b_a3b", "format": {}, "users": 16, "context": 4096, "phase": "decode", "chips": 64, "split": "ep", "set": {}, "compare": None}
    opens = re.search(r"FIRST: Thread = \{(.*?)\};", (ROOT / "ui/src/thread.ts").read_text(), re.S)[1]
    assert all(str(page[k]) in opens for k in ("chip", "model", "phase", "split", "users", "context", "chips")), "ui/src/thread.ts opens another page"
    made = {"made": datetime.now().astimezone().isoformat(timespec="minutes")}
    for name, change in (("page", {}), ("example", {"local.ports": 512})):
        made[name] = ask(port, "/api/workbench/run", {"state": {**page, "set": change}, "viewer": f"first {name}"})
        assert made[name].get("ok"), made[name]
    # The Overview's rows: the chosen step by the engine, with what the best next step is worth, then the other kinds of step.
    run = ask(port, "/api/workbench/stack", {"state": page, "by": "run", "viewer": "first stack"})
    made["stack"] = {**run, **ask(port, "/api/workbench/stack", {"state": page, "by": "passes", "viewer": "first stack"})}
    assert run.get("ok") and made["stack"].get("ok") and made["stack"]["kind"] == "simulation", made["stack"]
    made["chips"] = ask(port, f"/api/workbench/knobs?chip={page['chip']}&model={page['model']}")["chips"]
    OUT.write_text(json.dumps(made) + "\n")
    print(OUT.relative_to(ROOT), OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
