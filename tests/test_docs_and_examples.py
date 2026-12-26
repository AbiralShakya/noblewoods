"""The public docs and examples stay usable: links resolve, commands parse, example inputs exist, nothing private leaks.

No simulation runs here. Whether each example evaluates is covered by the tests that own it and by ``vlsr doctor``.
"""

import argparse
import io
import json
import re
import shlex
from contextlib import redirect_stderr
from pathlib import Path

import pytest
import yaml

from vlsr.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
GUIDES = [ROOT / "README.md", ROOT / "USER_GUIDE.md", *sorted((ROOT / "docs").rglob("*.md")),
          *sorted((ROOT / "examples").rglob("*.md"))]
EXAMPLES = sorted(p for p in (ROOT / "examples").rglob("*") if p.suffix in (".yaml", ".yml"))
TEXT_SUFFIXES = {".md", ".yaml", ".yml", ".json", ".txt", ".py", ".ipynb", ".svg", ".tsv", ".csv"}


def _id(path):
    return path.relative_to(ROOT).as_posix()


# --- Markdown links -------------------------------------------------------------------------------------------------

FENCE = re.compile(r"^(```|~~~).*?^\1", re.S | re.M)
LINK = re.compile(r"\]\(\s*<?([^)>\s]+)>?(?:\s+\"[^\"]*\")?\s*\)")
REFERENCE = re.compile(r"^\[[^\]]+\]:\s*(\S+)", re.M)
HTML = re.compile(r"(?:src|href)=\"([^\"]+)\"")


def _anchors(path):
    """GitHub's heading slugs, plus explicit id/name anchors."""
    text, found, seen = path.read_text(encoding="utf-8"), set(), {}
    for heading in re.findall(r"^#{1,6}\s+(.*?)\s*#*$", FENCE.sub("", text), re.M):
        heading = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).lower()
        slug = re.sub(r"\s", "-", re.sub(r"[^\w\- ]", "", heading))
        count = seen[slug] = seen.get(slug, -1) + 1
        found.add(f"{slug}-{count}" if count else slug)
    return found | set(re.findall(r"(?:id|name)=\"([^\"]+)\"", text))


def _broken_links(path):
    text = re.sub(r"`[^`\n]*`", "code", FENCE.sub("", path.read_text(encoding="utf-8")))
    for link in LINK.findall(text) + REFERENCE.findall(text) + HTML.findall(text):
        if re.match(r"[a-z][a-z0-9+.-]*:", link):
            continue
        name, _, anchor = link.partition("#")
        target = (path.parent / name).resolve() if name else path
        if not target.is_relative_to(ROOT) or not target.exists():
            yield link
        elif anchor and target.suffix == ".md" and anchor not in _anchors(target):
            yield link


@pytest.mark.parametrize("path", GUIDES, ids=_id)
def test_internal_links_resolve(path):
    assert list(_broken_links(path)) == []


def test_link_check_finds_a_missing_file_and_a_missing_heading(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    page = tmp_path / "page.md"
    page.write_text("# A `b` title\n[ok](#a-b-title) [gone](gone.md) [bad](page.md#nowhere)\n```\n[skip](x.md)\n```\n")
    assert list(_broken_links(page)) == ["gone.md", "page.md#nowhere"]


# --- Documented commands --------------------------------------------------------------------------------------------

BLOCK = re.compile(r"^(```|~~~)([^\n]*)\n(.*?)^\1", re.S | re.M)
INLINE = re.compile(r"`(vlsr [^`]+)`")
COMMANDS = set(next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction)).choices)
# A word a reader replaces: CONFIG, MODEL, CHIP.yaml, DESIGN.yaml, my_chip.yaml, "examples/design/$arm.yaml".
PLACEHOLDER = re.compile(r"^[A-Z][A-Z_]*(\.\w+)?$|^my_|\$|^\.\.\.$|[|\[\]{}]")


def _shell_blocks(text):
    """Shell and unlabelled blocks. Every fence is paired, so the end of a yaml block is not read as a shell block."""
    return [body for _, language, body in BLOCK.findall(text) if language.strip() in ("", "bash", "sh", "console", "text")]


def _commands(path):
    """Every ``vlsr COMMAND ...`` with arguments shown in a page, as argument lists."""
    text = path.read_text(encoding="utf-8")
    shown = [line for block in _shell_blocks(text) for line in block.replace("\\\n", " ").splitlines()]
    shown += re.findall(r"^    (vlsr .*)$", text, re.M)
    shown += [line for line in INLINE.findall(text) if "/" in line]  # without a path it names a flag, not a command
    for line in shown:
        line = re.sub(r"^\s*(\$ )?", "", line)
        if not line.startswith("vlsr "):
            continue
        line = re.split(r"\s*(?:&&|\|\||[;|])\s*", line, maxsplit=1)[0]
        words = shlex.split(line, comments=True)[1:]
        if len(words) > 1 and words[0] in COMMANDS and not any(PLACEHOLDER.search(word) for word in words):
            yield words


def _command_error(words):
    """What is wrong with a documented command, or None. Parses it; does not run it."""
    if words[0] != "rack" and not (words[0] == "run" and "--hw" not in words):
        # vlsr rack and vlsr run MODEL CHIP have parsers of their own; their file arguments are still checked.
        message = io.StringIO()
        try:
            with redirect_stderr(message):
                build_parser().parse_args(words)
        except SystemExit as stop:
            if stop.code:
                return message.getvalue().strip().splitlines()[-1]
    outputs = {words[i + 1] for i, word in enumerate(words[:-1])
               if word in ("--json-out", "--output-dir", "--out", "--floorplan-svg", "--write-floorplan")}
    for word in words:
        if word not in outputs and re.search(r"\.(ya?ml|json)$", word) and "/" in word and not (ROOT / word).is_file():
            return f"{word} does not exist"
    return None


@pytest.mark.parametrize("path", GUIDES, ids=_id)
def test_documented_commands_parse_and_name_shipped_files(path):
    errors = {" ".join(words): _command_error(words) for words in _commands(path)}
    assert {command: error for command, error in errors.items() if error} == {}


def test_command_check_covers_the_quickstart_and_catches_stale_flags():
    assert {words[0] for words in _commands(ROOT / "docs/QUICKSTART.md")} >= {"run", "roofline", "rack"}
    assert sum(1 for path in GUIDES for _ in _commands(path)) > 40
    assert "unrecognized arguments" in _command_error(["design", "--no-such-flag", "--list"])
    assert "does not exist" in _command_error(["design", "examples/design/gone.yaml"])


@pytest.mark.parametrize("name", ["docs/QUICKSTART.md", "docs/VLSR_MAP.md"])
def test_rack_commands_use_chip_counts_the_model_splits_over(name):
    from vlsr import bundled
    from vlsr.rack import _check_heads, model_shape

    shown = [words for words in _commands(ROOT / name) if words[0] == "rack"]
    assert shown or name != "docs/QUICKSTART.md"
    for words in shown:
        strategy = words[words.index("--strategy") + 1] if "--strategy" in words else "tp"
        for count in words[words.index("--gpus") + 1].split(","):
            if strategy == "tp":
                named = ROOT / words[1]
                _check_heads(model_shape(named if named.exists() else bundled.model(words[1])), int(count))


SCRIPT = re.compile(r"^\s*(?:\$ )?(?:PYTHONPATH=\S+ )?(?:python3?|bash) (?:-m )?([\w./]+)", re.M)


@pytest.mark.parametrize("path", [p for p in GUIDES if p.parent in (ROOT, ROOT / "docs", ROOT / "examples/design")],
                         ids=_id)
def test_documented_scripts_are_in_the_repository(path):
    text = path.read_text(encoding="utf-8")
    names = [name for block in _shell_blocks(text) for name in SCRIPT.findall(block)]
    names += re.findall(r"`python3? (?:-m )?([\w./]+)", text)
    missing = [name for name in names if name not in ("pip", "pytest", "venv") and not
               any((ROOT / option).exists() for option in (name, name.replace(".", "/") + ".py", name.replace(".", "/")))]
    assert missing == []


SCRIPT_PATH = re.compile(r"(?<![\w./:$}-])(?:[\w.-]+/)+[\w.-]+\.(?:py|sh)\b")


def _dead_scripts(text):
    """Script paths in shell blocks that the repository lacks, unless the block itself says so where it is copied."""
    return [name for block in _shell_blocks(text) if "not in this repository" not in block
            for name in SCRIPT_PATH.findall(block) if not (ROOT / name).is_file()]


@pytest.mark.parametrize("path", GUIDES, ids=_id)
def test_shell_blocks_say_when_a_script_is_not_shipped(path):
    assert _dead_scripts(path.read_text(encoding="utf-8")) == []


def test_dead_script_check_catches_every_way_of_calling_one():
    for command in ("python3 tools/gone.py out", "$PY tools/gone.py", "tools/gone.sh 1", "X=1 bash tools/gone.sh"):
        assert len(_dead_scripts(f"```bash\n{command}\n```\n")) == 1, command
        assert _dead_scripts(f"```bash\n# not in this repository\n{command}\n```\n") == []


# --- Example inputs -------------------------------------------------------------------------------------------------

LOCAL_FILE = re.compile(r"^(?:file:)?[\w./-]+\.(?:ya?ml|json|csv|def|lef)$")


def _strings(node, key=""):
    if isinstance(node, dict):
        for name, value in node.items():
            yield from _strings(value, str(name))
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value, key)
    elif isinstance(node, str):
        yield key, node


def _named(name):
    """A preset, base or packaging design a YAML names without a path."""
    folders = ("vlsr/presets", "vlsr/chipspec/bases", "examples/design/packaging")
    catalog = yaml.safe_load((ROOT / "vlsr/presets/fabric/catalog.yaml").read_text(encoding="utf-8"))
    return (any(True for folder in folders for _ in (ROOT / folder).rglob(f"{name}.yaml"))
            or name in catalog["attachments"] or name in catalog["memory"])


@pytest.mark.parametrize("path", EXAMPLES, ids=_id)
def test_example_yaml_parses_and_its_inputs_exist(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(config, dict) and config
    missing = []
    for key, value in _strings(config):
        if LOCAL_FILE.match(value):
            found = (path.parent / value.removeprefix("file:")).exists()
        elif key in ("hardware", "extends", "ref", "base"):
            found = _named(re.sub(r"^(design|preset):", "", value))
        elif key == "model" and value.startswith("."):
            found = (path.parent / value).exists()
        else:
            continue
        if not found:
            missing.append(f"{key}: {value}")
    assert missing == []


@pytest.mark.parametrize("path", [p for p in EXAMPLES if p.parent.name == "chips"], ids=_id)
def test_chip_specs_compile(path):
    from vlsr.chipspec import compile_chip

    assert compile_chip(path).name == path.stem


def test_example_json_and_notebooks_parse():
    for path in (p for p in (ROOT / "examples").rglob("*") if p.suffix in (".json", ".ipynb")):
        assert json.loads(path.read_text(encoding="utf-8")), _id(path)


# --- Private strings ------------------------------------------------------------------------------------------------

# Split so that this file does not match itself.
PRIVATE = re.compile("|".join([r"/Users/", "aegbo" + "simba", "ae" + "5750", r"\bdel" + r"la\b", r"\bsl" + r"urm\b",
                               r"\bad" + r"roit\b", "wsl" + "3070", "noble" + r"[ _-]?woods", r"\bECE" + r" ?462\b"]), re.I)


# Where the project is published: its own address may be written.
PUBLIC = re.compile(r"https://(?:abiralshakya\.github\.io|github\.com/AbiralShakya)/noble" + r"woods[\w./#-]*")


def test_docs_and_examples_hold_no_private_strings():
    files = [ROOT / name for name in ("README.md", "USER_GUIDE.md", "LICENSE", "THIRD_PARTY_NOTICES")]
    files += [p for folder in ("docs", "examples") for p in (ROOT / folder).rglob("*") if p.suffix in TEXT_SUFFIXES]
    leaks = [f"{_id(path)}:{number}" for path in files
             for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if PRIVATE.search(PUBLIC.sub("", line))]
    assert leaks == []
