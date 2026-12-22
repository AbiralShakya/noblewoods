"""What a machine with no network gets: every bundled model by id and by Hub id, and container files that match the
repository they are built from.

``tools/seed_model_cache.py`` fills the image's model cache, so these tests run it as the Dockerfile does. No test here
opens a connection or needs Docker."""
import argparse
import fnmatch
import importlib.util
import os
import re
import shutil
import subprocess
import urllib.error
from pathlib import Path

import pytest
import yaml

from vlsr import api, bundled, cli, mcp_server
from workloads import hf
from workloads.hub import HubUnavailableError

ROOT = Path(__file__).resolve().parents[1]
MODELS = list(bundled.models().values())
by_model = pytest.mark.parametrize("row", MODELS, ids=[row["id"] for row in MODELS])

spec = importlib.util.spec_from_file_location("seed_model_cache", ROOT / "tools" / "seed_model_cache.py")
seed_model_cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seed_model_cache)


def unreachable(*_args, **_kwargs):
    raise urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))


def forbidden(*_args, **_kwargs):
    raise AssertionError("an offline run contacted the Hub")


@pytest.fixture(autouse=True)
def no_caches(tmp_path, monkeypatch):
    """No cached model, no token and no network. Every variable is recorded, so what the seeder sets is undone."""
    monkeypatch.setenv("VLSR_HF_CACHE", str(tmp_path / "empty"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "huggingface"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(hf._HUB_OPENER, "open", unreachable)


@pytest.fixture(scope="module")
def image_cache(tmp_path_factory):
    """The cache an image gets when the Hub serves none of the models while it is built."""
    cache = tmp_path_factory.mktemp("image") / "hf-cache"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLSR_HF_CACHE", str(cache))
        patch.setenv("HF_HOME", str(cache.parent / "huggingface"))
        patch.setenv("HF_HUB_OFFLINE", "0")
        patch.setattr(hf._HUB_OPENER, "open", unreachable)
        assert seed_model_cache.main(["seed_model_cache.py", str(cache)]) == 0
    return cache


# ---------------------------------------------------------------- offline models

def test_the_catalog_holds_the_sixteen_bundled_models():
    assert len(MODELS) == len({row["id"] for row in MODELS}) == len({row["hf_repo"].lower() for row in MODELS}) == 16


@by_model
def test_a_bundled_model_resolves_offline_by_id_and_by_hub_id(row, image_cache, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(hf._HUB_OPENER, "open", forbidden)
    by_id = hf.load_config(bundled.model(row["id"]))
    monkeypatch.setenv("VLSR_HF_CACHE", str(image_cache))
    for revision in (None, "main", row["revision"]):
        by_repo = hf.load_config(row["hf_repo"], revision)
        assert (by_repo.provenance["revision"], by_repo.provenance["revision_resolved"]) == (row["revision"], True)
        assert by_repo.layers == by_id.layers and by_repo.text_params() == by_id.text_params()


@by_model
@pytest.mark.parametrize("offline", ["0", "1"])
def test_without_the_cache_the_error_names_the_bundled_copy(row, offline, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", offline)
    for repo in (row["hf_repo"], row["hf_repo"].lower(), f"https://huggingface.co/{row['hf_repo']}"):
        with pytest.raises(OSError, match=f"{row['id']} on the command line") as caught:
            hf.load_config(repo)
        assert str(caught.value).count("VLSR ships") == 1 and row["revision"][:12] in str(caught.value)


def test_the_python_api_and_mcp_name_the_bundled_copy_too():
    for chip in ("nw45_final_fast", "nvidia_h100_sxm"):
        with pytest.raises(OSError, match="qwen3_8b on the command line"):
            api.run("Qwen/Qwen3-8B", chip, batch=1, context=64)
    for model, named in (("Qwen/Qwen3-8B", "workload.model: qwen3_8b"), ("Qwen/Qwen3-8B@main", "qwen3_8b"),
                         ("some-org/some-model", "vlsr_list_presets")):
        with pytest.raises(mcp_server.ToolError, match=named), mcp_server._hub_errors({"workload": {"model": model}}):
            hf.load_config(model)


def test_the_lookup_the_workbench_shows_has_no_local_path():
    with pytest.raises(HubUnavailableError) as caught:
        hf.fetch_hub_config("Qwen/Qwen3-8B")
    assert str(ROOT) not in str(caught.value) and "VLSR ships" not in str(caught.value)


def test_the_seeder_fails_the_build_when_a_model_does_not_resolve(tmp_path, monkeypatch, capsys):
    def damaged(model, cache):
        if model["id"] != "qwen3_8b":
            original(model, cache)

    original = seed_model_cache.cache_bundled_copy
    monkeypatch.setattr(seed_model_cache, "cache_bundled_copy", damaged)
    assert seed_model_cache.main(["seed_model_cache.py", str(tmp_path / "cache")]) == 1
    failed = [line for line in capsys.readouterr().err.splitlines() if "does not resolve offline" in line]
    assert len(failed) == 1 and failed[0].startswith("Qwen/Qwen3-8B@")


# ---------------------------------------------------------------- container files

DOCKERFILES = sorted(ROOT.glob("Dockerfile*"))
CONTAINER_FILES = [*DOCKERFILES, ROOT / ".dockerignore", ROOT / "docker-compose.yml", ROOT / "fly.toml",
                   *sorted((ROOT / "deploy").iterdir()), ROOT / "tools" / "seed_model_cache.py"]
WORKFLOWS = sorted((ROOT / ".github").rglob("*.y*ml"))
# What the image is built from, and what a run in it reads.
NEEDED = ("MANIFEST.in", "pyproject.toml", "setup.py", "constraints-accelforge-build.txt", "deploy/docker-entrypoint.sh",
          "tools/seed_model_cache.py", "third_party/hotspot/install.sh", "vlsr/bundled.py", "vlsr/user_state.py",
          "vlsr/model_import.py", "vlsr/ui_static/index.html", "workloads/arch_blocks.py", "workloads/hf_families.py",
          "workloads/hub.py", "data/models/catalog.json", "data/models/NOTICE",
          *(row["path"] for row in MODELS), *(str(Path(row["path"]).with_name("_source.json")) for row in MODELS))
OLD_NAME = re.compile("noble" + r"[ _-]?woods", re.I)      # split: this file is checked too


def instructions(dockerfile):
    """(instruction, arguments) of each line, with continuations joined and comments dropped."""
    text = "\n".join(line for line in dockerfile.read_text().splitlines() if not line.lstrip().startswith("#"))
    lines = [line.strip() for line in re.sub(r"\\\n", " ", text).splitlines()]
    return [(line.split(None, 1)[0].upper(), line.split(None, 1)[1]) for line in lines if line]


def ignored(path):
    """Whether .dockerignore leaves a path out of the build context (the file has no ! exceptions)."""
    parts = Path(path).parts
    for pattern in (ROOT / ".dockerignore").read_text().split():
        assert not pattern.startswith("!")
        anywhere, pattern = pattern.startswith("**/"), pattern.removeprefix("**/")
        depth = len(Path(pattern).parts)
        starts = range(len(parts)) if anywhere else [0]
        if any(len(parts) >= start + depth and all(map(fnmatch.fnmatchcase, parts[start:start + depth],
                                                       Path(pattern).parts)) for start in starts):
            return True
    return False


@pytest.mark.parametrize("dockerfile", DOCKERFILES, ids=lambda path: path.name)
def test_dockerfile_references_exist(dockerfile):
    stages, known = [], {"FROM", "ARG", "ENV", "RUN", "COPY", "WORKDIR", "USER", "EXPOSE", "HEALTHCHECK", "ENTRYPOINT",
                         "CMD", "LABEL", "VOLUME", "ADD", "SHELL", "STOPSIGNAL"}
    for name, arguments in instructions(dockerfile):
        assert name in known, name
        words = arguments.split()
        if name == "FROM":
            assert words[0] in stages or words[0] == "${BASE_IMAGE}", arguments
            stages.append(words[2])
        elif name in ("COPY", "ADD"):
            flags = [word for word in words if word.startswith("--")]
            stage = next((flag.split("=", 1)[1] for flag in flags if flag.startswith("--from=")), None)
            if stage is not None:
                assert stage in stages[:-1], arguments
                continue
            for source in words[len(flags):-1]:
                assert (ROOT / source).exists() and (source == "." or not ignored(source)), arguments
    text = dockerfile.read_text()
    for path in re.findall(r"(?:python |-r |--build-constraint |/src/)([\w./-]+\.(?:py|txt|sh))", text):
        assert (ROOT / path).is_file(), path
    for target in re.findall(r"--target (\S+)", text):
        assert target in stages, target


def test_the_build_context_has_what_the_image_needs_and_nothing_private():
    assert DOCKERFILES
    for path in NEEDED:
        assert (ROOT / path).is_file(), path
        assert not ignored(path), path
    for path in (".git", ".github/workflows/x.yml", "ui/node_modules/x/index.js", "node_modules/x", "results/x.json",
                 ".venv/bin/python", "ui/.venv/x", "__pycache__/x.pyc", "vlsr/__pycache__/x.pyc", ".env", "ui/.env.local",
                 "vlsr.egg-info/PKG-INFO", ".pytest_cache/x", ".claude/settings.json"):
        assert ignored(path), path


def test_every_tracked_package_file_reaches_the_build_context():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    listed = subprocess.run(["git", "ls-files", "vlsr", "workloads", "silicon", "data", "examples", "tools"],
                            cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    assert listed and [path for path in listed if ignored(path)] == []


def test_container_files_hold_no_old_name_and_no_unknown_model():
    for path in (*CONTAINER_FILES, *WORKFLOWS, Path(__file__)):
        assert not OLD_NAME.search(path.read_text()), path.name
    repos = {row["hf_repo"] for row in MODELS}
    for path in CONTAINER_FILES:
        for repo in re.findall(r"\b(?:Qwen|deepseek-ai|meta-llama|moonshotai|zai-org|nvidia)/[\w.-]*\w", path.read_text()):
            assert repo in repos, f"{path.name}: {repo}"


def test_compose_and_fly_build_targets_the_dockerfile_has():
    stages = {arguments.split()[2] for name, arguments in instructions(ROOT / "Dockerfile") if name == "FROM"}
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    assert {service["build"]["target"] for service in services.values()} == {"full", "hosted"} <= stages
    fly = (ROOT / "fly.toml").read_text()
    assert re.search(r'build-target = "(\w+)"', fly)[1] in stages
    assert (ROOT / re.search(r'dockerfile = "(\S+)"', fly)[1]).is_file()


def test_the_hosted_image_is_offline_and_reads_the_seeded_cache():
    stages, current = {}, None
    for name, arguments in instructions(ROOT / "Dockerfile"):
        if name == "FROM":
            current = stages.setdefault(arguments.split()[2], [])
        elif current is not None:
            current.append((name, arguments))
    seeded = next(arguments.split()[-1] for name, arguments in stages["build"] if "seed_model_cache.py" in arguments)
    for stage in ("hosted", "full"):
        environment = " ".join(arguments for name, arguments in stages[stage] if name == "ENV")
        assert f"VLSR_HF_CACHE={seeded} " in environment
        assert any(name == "COPY" and arguments.endswith(f"{seeded} {seeded}") for name, arguments in stages[stage])
        assert ("HF_HUB_OFFLINE=1" in environment) == (stage == "hosted")


@pytest.mark.skipif(os.name != "posix", reason="a POSIX shell script")
def test_the_entrypoint_runs_every_command(tmp_path):
    """A vlsr command goes to vlsr even when a program of the same name is on the PATH; other programs run as given."""
    parser = cli.build_parser()
    commands = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction)).choices
    for name in (*commands, "vlsr", "tool"):
        program = tmp_path / name
        program.write_text(f'#!/bin/sh\necho {name} "$@"\n')
        program.chmod(0o755)
    environment = {"PATH": f"{tmp_path}:/usr/bin:/bin", "PORT": "9000"}

    def entry(*argv):
        return subprocess.run(["/bin/sh", str(ROOT / "deploy" / "docker-entrypoint.sh"), *argv], env=environment,
                              capture_output=True, text=True, check=True).stdout.strip()

    served = "vlsr ui --port 9000 --host 0.0.0.0 --no-browser"
    assert entry() == entry("ui") == entry("vlsr", "ui") == served
    assert entry("ui", "--port", "1", "--host", "h") == "vlsr ui --port 1 --host h --no-browser"
    for name in set(commands) - {"ui"}:
        assert entry(name, "a b") == entry("vlsr", name, "a b") == f"vlsr {name} a b"
    assert entry("--version") == "vlsr --version" and entry("tool", "x") == "tool x"
    assert entry("qwen3_8b", "nw45_final_fast") == "vlsr qwen3_8b nw45_final_fast"


def test_workflows_test_only_supported_pythons():
    """There are no workflows today; one that is added has to agree with requires-python (>=3.10)."""
    for path in WORKFLOWS:
        for version in re.findall(r"\b3\.(\d+)\b", " ".join(re.findall(r"python-version:.*", path.read_text()))):
            assert int(version) >= 10, path.name
