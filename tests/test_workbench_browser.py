"""The workbench in a real browser: a change, a reload, Back, Forward, Undo and a page by its address give the same numbers. On the fixed rows of workbench_stub.py, so
this checks the front end and not the engine. Skips without Chrome, Node 22 or a build that has the workbench (VLSR_TEST_STATIC names one that is not installed)."""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
STATIC = Path(os.environ.get("VLSR_TEST_STATIC") or HERE.parent / "vlsr" / "ui_static")
CHROME = next((p for n in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome") if (p := shutil.which(n))), None)
NODE = shutil.which("node")


def _node_major():
    found = re.match(r"v(\d+)", subprocess.run([NODE, "--version"], capture_output=True, text=True).stdout) if NODE else None
    return int(found[1]) if found else 0


@pytest.fixture(scope="module")
def seen():
    pytest.importorskip("fastapi")
    if not CHROME or _node_major() < 22:
        pytest.skip("needs Chrome and Node 22")
    if not any("See what it does at every level" in p.read_text(errors="ignore") for p in (STATIC / "assets").glob("*.js")):
        pytest.skip("the built front end has no workbench")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = subprocess.Popen([sys.executable, str(HERE / "workbench_stub.py"), "--port", str(port), "--static", str(STATIC)], env={**os.environ, "VLSR_NO_DISCOVERY": "1", "PYTHONPATH": str(HERE.parent)})
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/workbench/knobs", timeout=2)
                break
            except OSError:
                assert server.poll() is None, "the server stopped"
                time.sleep(0.25)
        run = subprocess.run([NODE, str(HERE / "workbench_browser.mjs"), CHROME, f"http://127.0.0.1:{port}"], capture_output=True, text=True, timeout=300)
        found = json.loads(run.stdout.strip().splitlines()[-1])
        assert "failed" not in found, found["failed"]
        yield found
    finally:
        server.terminate()
        try:
            server.wait(5)
        except subprocess.TimeoutExpired:           # a page's event stream holds it open
            server.kill()
            server.wait(5)


def test_a_change_reaches_every_level_and_the_address(seen):
    assert "set=local.ports:512" in seen["changed"]["address"] and "set=" not in seen["plain"]["address"]
    assert seen["changed"]["rows"]["tile.dense"] == ["32.0", "16.0 clocks", "2.00×"]
    assert seen["changed"]["rows"]["chip.tokens_per_s"] == ["305.6", "365.6 tokens/s", "1.20×"]
    assert seen["changed"]["rows"]["tile.expert"][2] == "same" and seen["changed"]["rows"]["scale.64"] == ["7,000", "7,140 tokens/s", "1.02×"]


@pytest.mark.parametrize("step", ["reloaded", "forward", "redone"])
def test_the_same_design_gives_the_same_numbers(seen, step):
    assert seen[step] == seen["changed"]


@pytest.mark.parametrize("step", ["back", "undone"])
def test_back_and_undo_are_the_design_before(seen, step):
    assert seen[step] == seen["plain"]


def test_an_address_opens_its_page_for_this_design(seen):
    assert seen["page"]["title"] == "Systolic array" and seen["page"]["rows"] == seen["changed"]["rows"]
    assert seen["row"] == "One step on the clock"


def test_an_unknown_setting_is_named_and_nothing_failed(seen):
    assert "no.such" in seen["unknown"] and seen["errors"] == []


def test_a_die_too_full_is_refused_with_a_way_out_that_works(seen):
    assert seen["typed"].startswith("At most 2,048") and "1293 of 840" in seen["refused"]["die"] and "840" in seen["refused"]["said"]
    assert seen["fixed"]["rows"] == seen["changed"]["rows"] and "array.count" not in seen["fixed"]["address"]


def test_compared_with_itself_nothing_is_marked_as_changed(seen):
    assert seen["compared"] == 0


def test_a_first_visit_shows_its_table_within_a_second_with_one_change_made(seen):
    assert seen["first"]["ms"] < 1000 and seen["first"]["said"].startswith("Example change: ")
    assert seen["cleared"]["rows"]["chip.tokens_per_s"] == ["305.6 tokens/s"] and seen["again"].startswith("Nothing is changed yet")


def test_a_block_of_your_own_is_a_setting_of_the_design(seen):
    assert seen["own"] is True


def test_a_page_says_which_design_it_is_about(seen):
    assert "with sum ports 256 → 512" in seen["about"] and "16 users" in seen["about"]


def test_a_change_of_your_own_takes_the_place_of_the_example(seen):
    assert seen["mine"] == "array.count:7"
