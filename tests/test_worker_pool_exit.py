"""A server that lost a worker still exits."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_a_process_that_lost_a_worker_still_exits():
    """Python 3.12's pool deadlocked here when a broken pool was dropped while it cleaned up; the interpreter then never exited."""
    code = ("import os\nfrom vlsr.ui_engine import Engine\n"
            "if __name__ == '__main__':\n"
            "    for _ in range(3):\n"
            "        engine = Engine(workers=2)\n"
            "        assert engine.run(os._exit, 1).exception(timeout=60) is not None\n"
            "        del engine\n")
    path = ROOT / "tests" / "data"
    done = subprocess.run([sys.executable, "-c", code], cwd=path, env={**os.environ, "PYTHONPATH": str(ROOT)}, timeout=120,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-800:]
