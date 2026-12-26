"""What a first-time user meets: the archives, the first commands from an empty directory, and a clean removal.

Every command here runs with HOME in a temporary directory, so no test reads or removes the developer's own ~/.vlsr."""
import importlib.util
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
import tokenize
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from vlsr import bundled, doctor, user_state
from vlsr.cli import main

ROOT = Path(__file__).resolve().parents[1]
STATE_VARIABLES = ("VLSR_CACHE", "VLSR_CACHE_DIR", "VLSR_HF_CACHE", "VLSR_HOTSPOT_CACHE", "VLSR_PRESETS_DIR",
                   "VLSR_NO_DISCOVERY", "VLSR_HOSTED", "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE",
                   "HF_HUB_OFFLINE")
posix = pytest.mark.skipif(os.name != "posix", reason="POSIX signals")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """An empty home directory, and an empty working directory outside the repository."""
    folder, work = tmp_path / "home", tmp_path / "work"
    folder.mkdir()
    work.mkdir()
    for name in STATE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(folder))
    monkeypatch.setenv("USERPROFILE", str(folder))
    monkeypatch.chdir(work)
    assert user_state.state_dir() == folder / ".vlsr"
    return folder


def run(*argv, site=ROOT, limit=120, **env):
    """``vlsr`` in its own process, from the current (empty) directory. ``limit`` only catches a hang."""
    return subprocess.run([sys.executable, "-m", "vlsr", *argv], capture_output=True, text=True, timeout=limit,
                          env={**os.environ, "PYTHONPATH": str(site), **env})


def project():
    tomllib = pytest.importorskip("tomllib")
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def put(path, text="x" * 100):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


# ---------------------------------------------------------------- first commands

def test_help_and_version(home):
    shown = run("--help")
    assert shown.returncode == 0 and "cache" in shown.stdout and "doctor" in shown.stdout
    version = run("--version")
    assert version.returncode == 0 and re.fullmatch(r"vlsr \d+\.\d+\.\d+\S*\n", version.stdout) and not version.stderr
    assert not list(home.iterdir()) and not list(Path.cwd().iterdir())


def test_help_loads_no_optional_or_heavy_module():
    """The start of every command: a plotting library or a compiler imported here is a second of everybody's time."""
    code = ("import sys, contextlib, io\nfrom vlsr.cli import main\n"
            "with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(SystemExit):\n    main(['--help'])\n"
            "print(sorted({'numba', 'matplotlib', 'scipy', 'pandas', 'fastapi', 'uvicorn', 'mcp', 'accelforge'}"
            " & set(sys.modules)))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert done.stdout.strip() == "[]", done.stderr


def test_doctor_explains_what_is_optional(monkeypatch, capsys):
    hide(monkeypatch, "fastapi", "mcp")
    assert main(["doctor"]) == 0
    text = capsys.readouterr().out
    assert text.rstrip().endswith("Core evaluator ready.") and "optional item(s) not installed" in text
    assert 'pip install ".[ui]"' in text and 'pip install ".[mcp]"' in text and "Traceback" not in text


def hide(monkeypatch, *names):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: None if name in names else real(name, *a, **k))


@pytest.mark.parametrize("command, hidden, extra", [
    ("ui", ("fastapi", "uvicorn"), "ui"), ("ui", ("python_multipart", "multipart"), "ui"), ("mcp", ("mcp",), "mcp")])
def test_a_missing_extra_is_a_sentence_and_exit_2(command, hidden, extra, monkeypatch, capsys):
    hide(monkeypatch, *hidden)
    if importlib.util.find_spec("uvicorn"):
        import uvicorn

        monkeypatch.setattr(uvicorn, "run", lambda *a, **k: pytest.fail("started a server without its modules"))
    assert main([command, *(["--no-browser"] if command == "ui" else [])]) == 2
    out, err = capsys.readouterr()
    assert out == "" and f'pip install ".[{extra}]"' in err and len(err.splitlines()) == 1


# ---------------------------------------------------------------- bundled names

def test_bundled_inputs_go_by_name_from_any_directory():
    assert Path(bundled.chip("nw45_final_fast")).name == "nw45_final_fast.yaml"
    assert Path(bundled.design("hbm_decode")).is_file() and Path(bundled.design("fabric_hbm")).is_file()
    assert Path(bundled.design("examples/design/hbm_decode.yaml")).is_file()
    for name in bundled.models():
        assert Path(bundled.model(name)).is_file()


def test_names_that_are_not_bundled_are_left_alone():
    for find in (bundled.chip, bundled.design, bundled.model):
        for ref in ("no_such_name", "../nw45_final_fast", "examples/../../secret", "", None, {"chip": "x"}):
            assert find(ref) == ref
    assert bundled.chip("nvidia_a100_sxm4_80gb") == "nvidia_a100_sxm4_80gb"       # a preset, looked up as one
    assert bundled.model("Qwen/Qwen3-8B") == "Qwen/Qwen3-8B"                      # the Hub's revision, not ours


def test_a_file_in_the_working_directory_wins():
    put(Path("hbm_decode"))
    put(Path("examples/design/hbm_decode.yaml"))
    assert bundled.design("hbm_decode") == "hbm_decode"
    assert bundled.design("examples/design/hbm_decode.yaml") == "examples/design/hbm_decode.yaml"


def test_every_command_that_takes_a_model_takes_a_bundled_one(monkeypatch):
    from vlsr import api, cli, firstanswer, rack, roofline

    seen = []

    def stop(name):
        def take(*args, **kwargs):
            seen.append((name, str(args[0][0] if name == "rack" else args[0])))
            raise ValueError("far enough")
        return take

    monkeypatch.setattr(cli, "_eval_options", lambda a: stop("run")(a.model))
    monkeypatch.setattr(roofline, "roofline_report", stop("roofline"))
    monkeypatch.setattr(rack, "main", stop("rack"))
    monkeypatch.setattr(firstanswer, "run_cli", stop("first"))
    monkeypatch.setattr(api, "run", stop("batch"))
    point = ("--phase", "decode", "--batch", "1", "--seq", "64")
    for argv in (("run", "--hw", "nvidia_a100_sxm4_80gb", "--model", "qwen3_8b", *point),
                 ("roofline", "qwen3_8b", "nw45_final_fast"), ("rack", "qwen3_8b", "nw45_final_fast"),
                 ("run", "qwen3_8b", "nw45_final_fast")):
        assert main(list(argv)) == 2
    with pytest.raises(ValueError, match="far enough"):
        cli._evaluate_request({"model": "qwen3_8b", "chip": "nw45_final_fast"}, False)
    assert seen == [(name, bundled.model("qwen3_8b")) for name in ("run", "roofline", "rack", "first", "batch")]


@pytest.mark.parametrize("offline", ["0", "1"])
def test_without_a_network_the_bundled_copy_is_named(offline, monkeypatch, home):
    import urllib.error

    from workloads import hf

    def refused(*args, **kwargs):
        raise urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))

    monkeypatch.setattr(hf._HUB_OPENER, "open", refused)
    monkeypatch.setenv("HF_HUB_OFFLINE", offline)
    with pytest.raises(OSError, match="qwen3_8b on the command line") as caught:
        hf.load_config("Qwen/Qwen3-8B")
    assert "urlopen error" not in str(caught.value)
    with pytest.raises(OSError) as caught:
        hf.load_config("nobody/nothing")
    assert "VLSR ships" not in str(caught.value)


# ---------------------------------------------------------------- vlsr cache

def cache(capsys, *argv):
    code = main(["cache", *argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_cache_info_lists_paths_and_sizes(home, capsys):
    assert main(["cache", "info"]) == 0 and "stored nothing" in capsys.readouterr().out
    put(home / ".cache/vlsr/anchors/a/b/row.json", "x" * 1500)
    put(home / ".vlsr/presets/mine.yaml")
    code, answer = cache(capsys, "info")
    rows = {row["name"]: row for row in answer["entries"] if row["present"]}
    assert code == 0 and rows.keys() == {"anchors", "presets"}
    assert (rows["anchors"]["bytes"], rows["anchors"]["files"]) == (1500, 1)
    assert rows["anchors"]["path"] == str(home / ".cache/vlsr/anchors")
    assert (answer["bytes"], answer["clearable_bytes"]) == (1600, 1500)
    assert main(["cache", "info"]) == 0
    text = capsys.readouterr().out
    assert "1.5 KB" in text and str(home / ".vlsr/presets") in text


@pytest.mark.parametrize("word", ["clear", "clean"])
def test_cache_clear_leaves_no_trace_of_a_plain_install(word, home, capsys):
    for name in ("anchors/a.json", "hf/org--m/refs/main", "timeloop/x.json", "cards/c.pm", "silicon_calibration/k.json",
                 "silicon_calibration.json"):
        put(home / ".cache/vlsr" / name)
    put(home / ".vlsr/ui_server.json", '{"url": "http://127.0.0.1:1", "pid": 0}')      # a crashed server's
    (home / ".cache/other").mkdir()
    code, answer = cache(capsys, word)
    assert code == 0 and len(answer["removed"]) == 7 and not answer["kept"]
    assert sorted(path.name for path in home.rglob("*")) == [".cache", "other"]
    assert main(["cache", word]) == 0 and "Nothing to clear" in capsys.readouterr().out


def test_cache_clear_keeps_what_it_cannot_rebuild(home, capsys):
    preset, tool = put(home / ".vlsr/presets/mine.yaml"), put(home / ".vlsr/openram/venv/bin/python")
    stranger, anchor = put(home / ".cache/vlsr/notes.txt"), put(home / ".cache/vlsr/anchors/a.json")
    results = put(Path("results/run.json"))
    code, answer = cache(capsys, "clear", "--dry-run")
    assert code == 0 and [row["name"] for row in answer["removed"]] == ["anchors"] and anchor.exists()
    code, answer = cache(capsys, "clear")
    assert code == 0 and {row["name"] for row in answer["kept"]} == {"presets", "openram"}
    assert not anchor.exists() and all(path.exists() for path in (preset, tool, stranger, results))
    code, answer = cache(capsys, "clear", "--all")
    assert code == 0 and not (home / ".vlsr").exists() and stranger.exists() and results.exists()


def test_cache_clear_leaves_locations_the_user_chose(home, tmp_path, monkeypatch, capsys):
    shared, default = put(tmp_path / "shared/thesis.txt"), put(home / ".cache/vlsr/hf/a")
    monkeypatch.setenv("VLSR_HF_CACHE", str(shared.parent))
    for options in ((), ("--all",)):
        code, answer = cache(capsys, "clear", *options)
        assert code == 0 and [row["variable"] for row in answer["kept"]] == ["VLSR_HF_CACHE"]
        assert shared.exists() and not default.exists()
    monkeypatch.setenv("VLSR_HF_CACHE", str(default.parent))        # the default, spelled out, is still the default
    put(default)
    assert cache(capsys, "clear")[1]["kept"] == [] and not default.exists()


@posix
def test_cache_clear_removes_a_link_and_not_its_target(home, tmp_path, capsys):
    target = put(tmp_path / "scratch/keep.json")
    (home / ".cache/vlsr").mkdir(parents=True)
    (home / ".cache/vlsr/anchors").symlink_to(target.parent)
    assert cache(capsys, "clear")[0] == 0
    assert target.exists() and not (home / ".cache").joinpath("vlsr").exists()


@posix
def test_cache_clear_stops_while_a_workbench_runs(home, capsys):
    anchor = put(home / ".cache/vlsr/anchors/a.json")
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        url = f"http://127.0.0.1:{server.getsockname()[1]}"
        path = put(home / ".vlsr/ui_server.json", json.dumps({"url": url, "pid": os.getppid()}))
        assert main(["cache", "clear"]) == 1
        assert url in capsys.readouterr().err and anchor.exists() and path.exists()
        code, answer = cache(capsys, "clear")
        assert code == 1 and answer["running_workbench"]["url"] == url and not answer["removed"]
        assert cache(capsys, "info")[1]["running_workbench"]["url"] == url


@posix
@pytest.mark.parametrize("name", ["SIGTERM", "SIGINT"])
def test_the_ui_command_announces_itself_and_cleans_up(name, home, tmp_path):
    """The command itself: ``python -m vlsr.ui_server`` announced its server, and ``vlsr ui`` did not."""
    if doctor.missing_ui_modules():
        pytest.skip("needs the ui extra")
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    path, log = home / ".vlsr/ui_server.json", tmp_path / "log"
    with open(log, "w") as output:
        server = subprocess.Popen([sys.executable, "-m", "vlsr", "ui", "--no-browser", "--port", str(port)],
                                  stdout=output, stderr=subprocess.STDOUT,
                                  env={**os.environ, "PYTHONPATH": str(ROOT), "VLSR_WORKERS": "1"})
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                assert server.poll() is None and time.monotonic() < deadline, log.read_text()
                time.sleep(0.05)
        assert json.loads(path.read_text()) == {"url": f"http://127.0.0.1:{port}", "pid": server.pid}
        server.send_signal(getattr(signal, name))
        server.wait(30)
    finally:
        if server.poll() is None:
            server.kill()
            server.wait()
    assert not path.exists() and "Traceback" not in log.read_text()
    assert not list(Path.cwd().iterdir())


# ---------------------------------------------------------------- metadata and source

def test_every_requirement_but_the_mapping_extra_is_one_pypi_accepts():
    about = project()["project"]
    direct = {extra for extra, rows in about["optional-dependencies"].items() if any(" @ " in row for row in rows)}
    assert not any(" @ " in row for row in about["dependencies"]) and direct == {"mapping"}
    assert about["requires-python"] == ">=3.10"


def newer_fstrings(source: str):
    """Lines whose f-string only Python 3.12 (PEP 701) parses: the enclosing quote, a line break, a backslash or a
    comment inside a replacement field."""
    open_quotes, lines = [], []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.FSTRING_END:
            open_quotes.pop()
            continue
        if open_quotes and token.type != tokenize.FSTRING_MIDDLE:
            quote = open_quotes[-1]
            nested = token.type in (tokenize.STRING, tokenize.FSTRING_START)
            broken = token.type in (tokenize.NL, tokenize.NEWLINE) and len(quote) == 1
            if broken or token.type == tokenize.COMMENT or nested and (quote in token.string or "\\" in token.string):
                lines.append(token.start[0])
        if token.type == tokenize.FSTRING_START:
            open_quotes.append(token.string.lstrip("rRfFbB"))
    return lines


@pytest.mark.skipif(sys.version_info < (3, 12), reason="older Pythons refuse such a file when they import it")
def test_the_source_parses_on_the_oldest_supported_python():
    """An f-string of this kind once stopped the whole evaluator from importing on 3.10 and 3.11."""
    assert newer_fstrings("f'{a['b']}'\n") and newer_fstrings("x = f'{a(1,\n 2)}'\n")
    assert not newer_fstrings("f'{a[\"b\"]}' f\"{b!r:>{width}}\"\n")
    found = {str(path.relative_to(ROOT)): lines for package in ("vlsr", "silicon", "workloads")
             for path in sorted((ROOT / package).rglob("*.py"))
             if (lines := newer_fstrings(path.read_text(encoding="utf-8")))}
    assert found == {}


# ---------------------------------------------------------------- the archives

@pytest.fixture(scope="module")
def archives(tmp_path_factory):
    """The sdist and the wheel, built from a copy of the source, so the repository gets no build/ or *.egg-info."""
    source, out = tmp_path_factory.mktemp("source"), tmp_path_factory.mktemp("dist")
    listed = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT, capture_output=True, text=True)
    if listed.returncode:
        pytest.skip("needs a git checkout")
    for name in filter(None, listed.stdout.split("\0")):
        if (ROOT / name).is_file():
            (source / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, source / name)
    # find_spec raises for a submodule of an absent package, and a stray build/ folder is a namespace without __main__.
    if importlib.util.find_spec("build") and importlib.util.find_spec("build.__main__"):
        command = [sys.executable, "-m", "build", "--outdir", str(out), str(source)]
    elif shutil.which("uv"):
        command = ["uv", "build", "--python", sys.executable, "--out-dir", str(out), str(source)]
    else:
        pytest.skip("needs the build package or uv")
    built = subprocess.run(command, capture_output=True, text=True, timeout=300)
    if built.returncode and re.search(r"error sending request|dns error|Failed to fetch|No matching distribution|"
                                      r"ConnectionError|Network", built.stderr + built.stdout):
        pytest.skip("the build requirements are neither cached nor downloadable")
    assert built.returncode == 0, (built.stdout + built.stderr)[-3000:]
    (wheel,), (sdist,) = out.glob("*.whl"), out.glob("*.tar.gz")
    return wheel, sdist


@pytest.fixture(scope="module")
def site(archives, tmp_path_factory):
    """The wheel as pip lays it out."""
    folder = tmp_path_factory.mktemp("site-packages")
    zipfile.ZipFile(archives[0]).extractall(folder)
    return folder


JUNK = re.compile(r"(^|(?<!docs)/)(results|node_modules|__pycache__|\.git|build|dist)/|\.DS_Store|\.pyc$|\.env|\.map$|\.log$")


def test_the_wheel_holds_the_runtime_data_and_nothing_else(archives):
    names = zipfile.ZipFile(archives[0]).namelist()
    assert {name.split("/")[0] for name in names if ".dist-info/" not in name} == {"vlsr", "silicon", "workloads"}
    assert not [name for name in names if JUNK.search(name)]
    assert archives[0].stat().st_size < 8e6
    held = set(names)
    for package, patterns in project()["tool"]["setuptools"]["package-data"].items():
        for pattern in patterns:
            files = [path for path in (ROOT / package).glob(pattern) if path.is_file()]
            assert files, f"{package}/{pattern} matches nothing"
            assert {path.relative_to(ROOT).as_posix() for path in files} <= held
    for folder in ("examples/chips", "examples/design", "data/models", "data/techpacks", "data/rack", "data/process_nodes",
                   "physical/hotspot"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix in (".yaml", ".json"):
                assert f"vlsr/_data/{path.relative_to(ROOT).as_posix()}" in held
    index = (ROOT / "vlsr/ui_static/index.html").read_text()
    for asset in re.findall(r"/(assets/[^\"]+)", index):
        assert f"vlsr/ui_static/{asset}" in held


def test_the_sdist_has_no_tests_it_cannot_run(archives):
    names = [name.partition("/")[2] for name in tarfile.open(archives[1]).getnames()]
    assert not [name for name in names if name.startswith("tests/") and name.endswith(".py")]
    assert not [name for name in names if JUNK.search(name)]
    assert {"LICENSE", "pyproject.toml", "setup.py", "data/models/catalog.json",
            "tests/fixtures/hf_configs/qwen3_8b/config.json"} <= set(names)


def test_an_installed_wheel_works_from_an_empty_directory(site, home):
    offline = {"HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    where = subprocess.run([sys.executable, "-c", "import vlsr._resources as r; print(r.RESOURCE_ROOT)"],
                           capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(site), **offline})
    assert Path(where.stdout.strip()).resolve() == (site / "vlsr/_data").resolve()
    checks = {row["name"]: row for row in json.loads(run("doctor", "--json", site=site, **offline).stdout)["checks"]}
    assert checks["Packaged data"]["status"] == "ok" and "installed package" in checks["Packaged data"]["detail"]
    commands = (("design", "--inspect", "hbm_decode", "--json"),
                ("roofline", "smollm2_135m", "nw45_final_fast", "--ctx", "1024", "--json"),
                ("rack", "smollm2_135m", "nw45_final_fast", "--gpus", "1,8", "--batch", "1", "--context", "1024", "--json"))
    with ThreadPoolExecutor(len(commands)) as pool:
        for done in pool.map(lambda argv: run(*argv, site=site, **offline), commands):
            assert done.returncode == 0 and json.loads(done.stdout)["status"] == "ok", done.stderr[-2000:]
    assert not list(Path.cwd().iterdir())


def test_circuit_to_token_and_our_own_chips_work_from_the_wheel(site, home):
    """Every step's data, our chips and the comparison open files the source checkout has anyway; the wheel must hold them too."""
    env = {"HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    steps = ("import importlib, vlsr.stack as s\n"
             "for name in s.step_names(): importlib.import_module('vlsr.stack.steps.' + name).data()\n"
             "assert s.resource_path(*s.FIRST_SPEC).is_file(); print('all')")
    done = subprocess.run([sys.executable, "-c", steps], capture_output=True, text=True, timeout=120, env={**os.environ, "PYTHONPATH": str(site), **env})
    assert done.stdout.strip() == "all", done.stderr[-2000:]
    commands = (("roofline", "smollm2_135m", "nw45_vlsr_realistic", "--ctx", "1024", "--json"),
                ("roofline", "smollm2_135m", "nw45_vlsr2", "--ctx", "1024", "--json"),
                ("compare", "smollm2_135m", "nw45_vlsr_realistic", "nw45_vlsr2", "--ctx", "1024", "--json"))
    with ThreadPoolExecutor(len(commands)) as pool:
        for argv, done in zip(commands, pool.map(lambda argv: run(*argv, site=site, limit=600, **env), commands)):          # minutes on a busy machine: they map our own arrays
            assert done.returncode == 0, (argv, done.stderr[-2000:])


def test_an_installed_copy_uses_the_finished_answers(site):
    """They are tied to the files they were made from, and a wheel keeps those elsewhere and leaves some raw records out."""
    from vlsr.stack import answers
    if not answers.current():
        pytest.skip("made by another engine or mapper. Before a release: python -m vlsr.stack.answers build")
    ask = "from vlsr.stack import answers as a; print(a.INSTALLED, a.current(), sum(a.find(r) is not None for r in a.requests()))"
    done = subprocess.run([sys.executable, "-c", ask], capture_output=True, text=True, timeout=120, cwd=site.parent,
                          env={**{k: v for k, v in os.environ.items() if not k.startswith("VLSR_")}, "PYTHONPATH": str(site)})
    assert done.stdout.split()[:2] == ["True", "True"] and int(done.stdout.split()[2]) > 40, done.stdout + done.stderr[-1000:]


def test_no_data_path_leads_into_the_package():
    """resource_path() is the packaged data folder. A file inside the package is found from __file__; asked of resource_path it exists only in a checkout."""
    wrong = [str(path.relative_to(ROOT)) for folder in ("vlsr", "workloads", "silicon") for path in (ROOT / folder).rglob("*.py")
             if not path.name.startswith("_") and re.search(r'resource_path\("(vlsr|workloads|silicon)"', path.read_text())]
    assert not wrong
