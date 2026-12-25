"""The test files that run on each push: all but those in tests/slow_files.txt, dealt out over several machines.

usage: python scripts/quick_tests.py 1/4      prints the first quarter of the files, one a line"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def files():
    listed = {line.strip() for line in (ROOT / "tests" / "slow_files.txt").read_text().splitlines() if line.strip() and not line.startswith("#")}
    found = {p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").glob("test_*.py")}
    if gone := sorted(listed - found):
        raise SystemExit("tests/slow_files.txt names files that do not exist: " + ", ".join(gone))
    return sorted(found - listed)


if __name__ == "__main__":
    part, parts = (int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "1/1").split("/"))
    print("\n".join(files()[part - 1::parts]))
