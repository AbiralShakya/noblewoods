"""docs/number_sources.json: the pages a reader meets first say what their sources say, and the check fails when one of the two moves."""
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FRONT = ("README.md", "docs/LEARN.md", "docs/COMPARE.md", "docs/FOLLOW.md", "docs/OVERVIEW.md", "docs/results/headline_numbers.md", "docs/results/fixed_area.md", "docs/results/expert_tokens.md")
spec = importlib.util.spec_from_file_location("pages", ROOT / "scripts/check_docs_against_bundles.py")
pages = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pages)
RULES = json.loads((ROOT / "docs/number_sources.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("page", FRONT)
def test_the_page_says_what_its_sources_say(page):
    rows = list(pages.tied(ROOT / page, RULES))
    assert rows and [row for row in rows if row["verdict"] == "DRIFTED"] == []


def test_the_whole_check_passes():
    assert pages.main([]) == 0


@pytest.fixture
def small(tmp_path):
    (tmp_path / "made.json").write_text(json.dumps({"a": {"speed": 305.64}, "b": {"speed": 351.16}, "rows": [{"mj": 0.18682}], "table": ["| 1 | 2.50 |", "| 2 | 3.75 |"]}))
    page = tmp_path / "page.md"
    page.write_text("It runs at 305.6 tokens/s and the other at 351.2, 14.9% faster, for 186.8 mJ.\n\n<!-- table:t -->\n\n| 1 | 2.50 |\n| 2 | 3.75 |\n<!-- end -->\n")
    rules = [{"file": "page.md", "text": "runs at {} tokens/s and the other at {}, {}% faster, for {} mJ",
              "is": ["made.json > a > speed", "made.json > b > speed", {"how": "a/b-1", "of": ["made.json > b > speed", "made.json > a > speed"], "times": 100}, {"of": ["made.json > rows > 0 > mj"], "times": 1000}]},
             {"file": "page.md", "block": "t", "is": ["made.json > table"]}]
    return tmp_path, page, rules


def drifted(small):
    root, page, rules = small
    return [row for row in pages.tied(page, rules, root) if row["verdict"] == "DRIFTED"]


def test_every_number_of_an_entry_is_tied(small):
    root, page, rules = small
    assert [(row["shown"], row["line"]) for row in pages.tied(page, rules, root)][:4] == [("305.6", 1), ("351.2", 1), ("14.9", 1), ("186.8", 1)]
    assert [(row["shown"], row["line"]) for row in pages.tied(page, rules, root)][-1] == ("3.75", 6)
    assert not drifted(small)


@pytest.mark.parametrize("old, new", [("305.6", "305.7"), ("14.9%", "15.9%"), ("| 3.75 |", "| 3.76 |"), ("the other", "another"), ("for 186.8", "for -186.8")])
def test_a_page_that_moves_fails(small, old, new):
    small[1].write_text(small[1].read_text().replace(old, new))
    assert len(drifted(small)) == 1


def test_a_source_that_moves_or_goes_fails(small):
    made = small[0] / "made.json"
    held = json.loads(made.read_text())
    held["a"]["speed"] = 310.0
    made.write_text(json.dumps(held))
    assert {row["shown"] for row in drifted(small)} == {"305.6", "14.9"}
    del held["a"]
    made.write_text(json.dumps(held))
    assert "not there" in drifted(small)[0]["why"]


def test_words_that_stand_twice_fail(small):
    small[1].write_text(small[1].read_text() * 2)
    assert "stand 2 times" in drifted(small)[0]["why"]


def test_every_source_is_a_file_of_the_repository_and_not_a_page():
    def names(source):
        return [n for v in source["of"] for n in names(v)] if isinstance(source, dict) else [source.split(" > ")[0]]
    for rule in RULES:
        assert rule["kind"] in ("floor", "analytical estimate", "simulation", "RTL", "layout", "measurement"), rule
        for source in rule["is"]:
            for name in names(source):
                path = ROOT / (f"bundles/{name[7:]}/bundle.json" if name.startswith("bundle ") else name)
                assert path.suffix == ".json" and path.exists(), name


def test_the_rack_pages_say_first_that_they_are_estimates():
    for page in ("arch_scale", "arch_scale_tables", "arch_scale_tables_realistic"):
        top = "\n".join((ROOT / f"docs/results/{page}.md").read_text(encoding="utf-8").splitlines()[:10])
        assert "do not support choosing a network" in top
        assert re.search(r"all-to-all .*all-reduce curve", top) and "scaled from another product" in top
