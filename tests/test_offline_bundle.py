"""Offline bundle manifest, archive, builder and installer checks that need no network access."""

import base64
import ensurepip
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
_spec = importlib.util.spec_from_file_location("offline_bundle", SCRIPTS / "offline_bundle.py")
offline_bundle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(offline_bundle)
BundleError = offline_bundle.BundleError

LIBRARY_URL = "https://example.invalid/demo-lib"
# An in-tree PEP 517 backend with no build requirements, so pip can build the
# Git-pinned library from its bundled mirror without any index.
BACKEND = '''
import base64, hashlib, zipfile
from pathlib import Path

def _record(data):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"sha256={digest},{len(data)}"

def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    name = "demo_lib-1.0-py3-none-any.whl"
    files = {
        "demo_lib/__init__.py": Path("demo_lib/__init__.py").read_bytes(),
        "demo_lib-1.0.dist-info/METADATA": b"Metadata-Version: 2.1\\nName: demo-lib\\nVersion: 1.0\\n",
        "demo_lib-1.0.dist-info/WHEEL": b"Wheel-Version: 1.0\\nGenerator: demo\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n",
    }
    record = "".join(f"{path},{_record(data)}\\n" for path, data in files.items())
    record += "demo_lib-1.0.dist-info/RECORD,,\\n"
    with zipfile.ZipFile(Path(wheel_directory) / name, "w") as archive:
        for path, data in files.items():
            archive.writestr(path, data)
        archive.writestr("demo_lib-1.0.dist-info/RECORD", record)
    return name
'''


def git(*args):
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "Demo", "GIT_AUTHOR_EMAIL": "demo@example.invalid",
           "GIT_COMMITTER_NAME": "Demo", "GIT_COMMITTER_EMAIL": "demo@example.invalid"}
    return subprocess.run(["git", *args], env=env, check=True, capture_output=True, text=True).stdout.strip()


def make_wheel(directory, name, version, requires=(), code=""):
    """Write a minimal pure-Python wheel with a RECORD pip accepts."""
    module = name.replace("-", "_")
    info = f"{module}-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    metadata += "".join(f"Requires-Dist: {requirement}\n" for requirement in requires)
    files = {
        f"{module}/__init__.py": code.encode(),
        f"{info}/METADATA": metadata.encode(),
        f"{info}/WHEEL": b"Wheel-Version: 1.0\nGenerator: demo\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record = ""
    for path, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record += f"{path},sha256={digest},{len(data)}\n"
    path = Path(directory) / f"{module}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name_in_archive, data in files.items():
            archive.writestr(name_in_archive, data)
        archive.writestr(f"{info}/RECORD", record + f"{info}/RECORD,,\n")
    return path


# The demo application's own check that its Git-pinned library is the one it requires,
# as vlsr.mappers.accelforge.accelforge_available() is for AccelForge.
APP_CODE = """
import importlib.metadata


def ready():
    return importlib.metadata.version("demo-lib") == "1.0"


def not_ready():
    return False
"""


@pytest.fixture
def bundle(tmp_path):
    """A complete bundle for this interpreter: a demo application requiring a Git-pinned library."""
    source = tmp_path / "demo-lib"
    (source / "demo_lib").mkdir(parents=True)
    (source / "demo_lib/__init__.py").write_text("VALUE = 1\n")
    (source / "backend.py").write_text(BACKEND)
    (source / "pyproject.toml").write_text(
        '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n')
    git("init", "-q", str(source))
    git("-C", str(source), "add", ".")
    git("-C", str(source), "commit", "-q", "-m", "Demo library")
    commit = git("-C", str(source), "rev-parse", "HEAD")

    root = tmp_path / "demo-app-1.0-offline"
    for directory in ("wheels", "build", "git"):
        (root / directory).mkdir(parents=True)
    dependencies = [{**dependency, "version": "1.0"}
                    for dependency in offline_bundle.git_dependencies([f"demo-lib @ git+{LIBRARY_URL}@{commit}"])]
    mirror = root / dependencies[0]["mirror"]
    git("clone", "-q", "--bare", str(source), str(mirror))
    git("--git-dir", str(mirror), "update-ref", "refs/heads/source", commit)
    git("--git-dir", str(mirror), "symbolic-ref", "HEAD", "refs/heads/source")
    product = make_wheel(root / "wheels", "demo-app", "1.0", [dependencies[0]["requirement"]], APP_CODE)
    # Debian and Ubuntu keep the wheel outside the package and tell ensurepip where.
    wheels = getattr(ensurepip, "_WHEEL_PKG_DIR", None) or Path(ensurepip.__file__).parent / "_bundled"
    pip_wheel, = Path(wheels).glob("pip-*.whl")
    (root / "build" / pip_wheel.name).write_bytes(pip_wheel.read_bytes())
    (root / "constraints.txt").write_text("demo-app==1.0\n")
    for script in ("install_offline.sh", "offline_bundle.py"):
        (root / script).write_bytes((SCRIPTS / script).read_bytes())
    offline_bundle.write_manifest(root, {
        "project": {"name": "demo-app", "version": "1.0", "wheel": f"wheels/{product.name}"},
        "target": offline_bundle.current_target(),
        "pip": f"build/{pip_wheel.name}",
        "git": dependencies,
        "constraints": "constraints.txt",
        "build_constraints": None,
        "checks": ["demo_app:ready"],
    })
    return root


def rewrite_manifest(root, change):
    manifest = offline_bundle.load_manifest(root)
    change(manifest)
    del manifest["files"]
    offline_bundle.write_manifest(root, manifest)


def run_script(name, *args, env=None):
    return subprocess.run(["bash", str(SCRIPTS / name), "--python", sys.executable, *map(str, args)],
                          capture_output=True, text=True, env=env)


def test_repository_pins_accelforge_to_the_commit_the_mapper_checks():
    import importlib
    import tomllib

    from vlsr.mappers.accelforge import ACCELFORGE_COMMIT, ACCELFORGE_URL, accelforge_available

    check, = offline_bundle.INSTALL_CHECKS["vlsr"]
    module, function = check.split(":")
    assert getattr(importlib.import_module(module), function) is accelforge_available

    project = tomllib.loads((SCRIPTS.parent / "pyproject.toml").read_text())["project"]
    assert offline_bundle.git_dependencies(project["dependencies"]) == []
    assert offline_bundle.git_dependencies(offline_bundle.bundled_requirements(project)) == [{
        "name": "accelforge",
        "url": ACCELFORGE_URL,
        "commit": ACCELFORGE_COMMIT,
        "requirement": f"accelforge @ git+{ACCELFORGE_URL}@{ACCELFORGE_COMMIT}",
        "mirror": "git/accelforge.git",
    }]


@pytest.mark.parametrize("requirement", [
    "demo @ https://example.invalid/demo-1.0.tar.gz",
    "demo @ git+https://example.invalid/demo@main",
    "demo @ git+ssh://git@example.invalid/demo@" + "0" * 40,
], ids=["archive", "branch", "ssh"])
def test_direct_references_without_a_git_commit_are_refused(requirement):
    with pytest.raises(BundleError, match="not pinned to a full Git commit"):
        offline_bundle.git_dependencies([requirement])


def test_requires_python_bounds():
    assert offline_bundle.check_requires_python(">=3.12", (3, 13, 1))
    assert not offline_bundle.check_requires_python(">=3.12", (3, 11, 9))
    assert not offline_bundle.check_requires_python(">=3.12,<3.13", (3, 13, 0))
    with pytest.raises(BundleError, match="Cannot interpret"):
        offline_bundle.check_requires_python("~=3.12")


def test_bundle_archive_round_trip_verifies(bundle, tmp_path):
    archive = tmp_path / "demo.tar"
    digest = offline_bundle.write_archive(bundle, archive)
    assert (tmp_path / "demo.tar.sha256").read_text() == f"{digest}  demo.tar\n"
    root = offline_bundle.open_bundle(archive, tmp_path / "extracted")
    assert root.name == bundle.name
    manifest = offline_bundle.verify_bundle(root)
    assert manifest["files"] == json.loads((bundle / "manifest.json").read_text())["files"]
    offline_bundle.verify_mirrors(root, manifest["git"], offline_bundle.isolated_env(root, manifest["git"]))


@pytest.mark.parametrize("change, problem", [
    (lambda root: (root / "constraints.txt").write_text("demo-app==2.0\n"), "modified constraints.txt"),
    (lambda root: (root / "build-constraints.txt").write_text(""), "unexpected build-constraints.txt"),
    (lambda root: (root / "constraints.txt").unlink(), "missing constraints.txt"),
], ids=["modified", "unexpected", "missing"])
def test_modified_missing_and_unexpected_files_are_refused(bundle, change, problem):
    change(bundle)
    with pytest.raises(BundleError, match=f"does not match its manifest \\({problem}"):
        offline_bundle.verify_bundle(bundle)


def test_unsafe_manifest_path_is_refused(bundle):
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["files"]["../outside"] = "0" * 64
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="unsafe path"):
        offline_bundle.verify_bundle(bundle)


def test_bundle_for_another_interpreter_is_refused(bundle):
    other = {**offline_bundle.current_target(), "python": "2.7"}
    with pytest.raises(BundleError, match="was built for .* 3\\.\\d+ on .* but .* is .* 2\\.7"):
        offline_bundle.verify_bundle(bundle, target=other)


def test_mirror_at_another_commit_is_refused(bundle):
    manifest = offline_bundle.verify_bundle(bundle)
    moved = [{**manifest["git"][0], "commit": "0" * 40}]
    with pytest.raises(BundleError, match="is not at commit 0{40}"):
        offline_bundle.verify_mirrors(bundle, moved, offline_bundle.isolated_env(bundle, moved))


def test_changed_archive_and_unsafe_members_are_refused(bundle, tmp_path):
    archive = tmp_path / "demo.tar"
    offline_bundle.write_archive(bundle, archive)
    with archive.open("ab") as stream:
        stream.write(b"\0" * 512)
    with pytest.raises(BundleError, match="does not match demo.tar.sha256"):
        offline_bundle.open_bundle(archive, tmp_path / "changed")

    escape = tmp_path / "escape.tar"
    with tarfile.open(escape, "w") as tar:
        tar.add(bundle / "constraints.txt", arcname="../constraints.txt")
    with pytest.raises(BundleError, match="unsafe entry"):
        offline_bundle.open_bundle(escape, tmp_path / "escape", checksum_required=False)
    assert not (tmp_path / "constraints.txt").exists()

    two = tmp_path / "two.tar"
    with tarfile.open(two, "w") as tar:
        tar.add(bundle / "constraints.txt", arcname="a/constraints.txt")
        tar.add(bundle / "constraints.txt", arcname="b/constraints.txt")
    with pytest.raises(BundleError, match="one top-level directory"):
        offline_bundle.open_bundle(two, tmp_path / "two", checksum_required=False)


def test_installer_refuses_a_modified_bundle_before_creating_the_environment(bundle, tmp_path):
    product = next((bundle / "wheels").glob("demo_app-*.whl"))
    product.write_bytes(product.read_bytes() + b"\0")
    result = run_script("install_offline.sh", bundle, tmp_path / "env")
    assert result.returncode == 2
    assert f"modified wheels/{product.name}" in result.stderr
    assert not (tmp_path / "env").exists()


def test_installer_refuses_an_existing_environment(bundle, tmp_path):
    (tmp_path / "env").mkdir()
    result = run_script("install_offline.sh", bundle, tmp_path / "env")
    assert result.returncode == 2
    assert "already exists" in result.stderr


@pytest.mark.parametrize("form", ["archive", "directory", "unchecked-archive"])
def test_installer_installs_offline_and_keeps_the_git_origin(bundle, tmp_path, form):
    options = []
    if form == "directory":
        target = bundle
    else:
        target = tmp_path / "demo.tar"
        offline_bundle.write_archive(bundle, target)
        if form == "unchecked-archive":
            (tmp_path / "demo.tar.sha256").unlink()
            options = ["--no-checksum"]
    venv = tmp_path / "my env"
    env = {**os.environ, "PIP_INDEX_URL": "https://example.invalid/simple", "HTTPS_PROXY": "http://127.0.0.1:9"}
    result = run_script("install_offline.sh", *options, target, venv, env=env)
    assert result.returncode == 0, result.stderr
    commit = offline_bundle.load_manifest(bundle)["git"][0]["commit"]
    assert f"demo-lib 1.0 from {LIBRARY_URL} at {commit}" in result.stdout
    assert "demo_app:ready() accepts the installed packages" in result.stdout
    assert f"source '{offline_bundle.venv_python(venv).parent}/activate'" in result.stdout
    python = offline_bundle.venv_python(venv)
    origin = subprocess.run(
        [str(python), "-I", "-c", "import importlib.metadata as m; print(m.distribution('demo-lib').read_text('direct_url.json'))"],
        capture_output=True, text=True, check=True).stdout
    assert json.loads(origin) == {"url": LIBRARY_URL, "vcs_info": {"vcs": "git", "commit_id": commit,
                                                                    "requested_revision": commit}}


def test_installer_refuses_an_archive_without_its_checksum_file(bundle, tmp_path):
    archive = tmp_path / "demo.tar"
    offline_bundle.write_archive(bundle, archive)
    (tmp_path / "demo.tar.sha256").unlink()
    result = run_script("install_offline.sh", archive, tmp_path / "env")
    assert result.returncode == 2
    assert "demo.tar.sha256 is not beside demo.tar" in result.stderr and "--no-checksum" in result.stderr
    assert not (tmp_path / "env").exists()


@pytest.mark.parametrize("change, problem", [
    (lambda manifest: manifest["git"][0].update(version="2.0"),
     "demo-lib from .* is version 1.0, but the bundle was built with version 2.0"),
    (lambda manifest: manifest.update(checks=["demo_app:not_ready"]),
     "demo_app:not_ready\\(\\) returned False"),
], ids=["version", "project-check"])
def test_installer_refuses_dependencies_the_project_does_not_accept(bundle, tmp_path, change, problem):
    rewrite_manifest(bundle, change)
    result = run_script("install_offline.sh", bundle, tmp_path / "env")
    assert result.returncode == 2
    assert re.search(problem, result.stderr), result.stderr
    assert "do not match the bundle" in result.stderr
    assert not (tmp_path / "env").exists()


def test_manifest_without_dependency_version_is_refused(bundle):
    rewrite_manifest(bundle, lambda manifest: manifest["git"][0].pop("version"))
    with pytest.raises(BundleError, match="manifest is incomplete"):
        offline_bundle.verify_bundle(bundle)


@pytest.mark.parametrize("script", ["install_offline.sh", "build_offline_bundle.sh"])
def test_script_help_shows_only_the_usage_comment(script):
    result = subprocess.run(["bash", str(SCRIPTS / script), "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert f"{script} [--python PYTHON]" in result.stdout
    assert "set -euo" not in result.stdout
    assert not any(line.startswith("#") for line in result.stdout.splitlines())


def test_make_mirror_keeps_only_the_pinned_commit(tmp_path):
    origin = tmp_path / "origin"
    git("init", "-q", "-b", "main", str(origin))
    (origin / "module.py").write_text("VALUE = 1\n")
    git("-C", str(origin), "add", ".")
    git("-C", str(origin), "commit", "-q", "-m", "Pinned")
    pinned = git("-C", str(origin), "rev-parse", "HEAD")
    (origin / "module.py").write_text("VALUE = 2\n")
    git("-C", str(origin), "commit", "-q", "-am", "Later")
    later = git("-C", str(origin), "rev-parse", "HEAD")
    git("-C", str(origin), "branch", "other", later)
    git("-C", str(origin), "tag", "v1", pinned)

    mirror = tmp_path / "mirror.git"
    offline_bundle.make_mirror({"url": str(origin), "commit": pinned}, mirror)
    assert git("--git-dir", str(mirror), "rev-parse", "HEAD") == pinned
    assert git("--git-dir", str(mirror), "for-each-ref", "--format=%(refname)", "refs/heads", "refs/remotes") \
        == "refs/heads/source"
    assert git("--git-dir", str(mirror), "remote") == ""
    assert not any((mirror / extra).exists() for extra in ("hooks", "logs", "FETCH_HEAD", "description"))
    assert git("--git-dir", str(mirror), "show", f"{pinned}:module.py") == "VALUE = 1"
    assert git("--git-dir", str(mirror), "tag") == "v1"
    with pytest.raises(subprocess.CalledProcessError):
        git("--git-dir", str(mirror), "cat-file", "-e", f"{later}^{{commit}}")
    dependency = {"url": "https://example.invalid/demo", "commit": pinned, "mirror": "mirror.git"}
    offline_bundle.verify_mirrors(tmp_path, [dependency], offline_bundle.isolated_env(tmp_path, [dependency]))


def test_failed_archive_leaves_no_partial_file(bundle, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(offline_bundle.tarfile.TarFile, "add", fail)
    with pytest.raises(OSError, match="disk full"):
        offline_bundle.write_archive(bundle, tmp_path / "demo.tar")
    assert sorted(path.name for path in tmp_path.glob("demo.tar*")) == []


def test_builder_explains_missing_requirements(tmp_path):
    source = tmp_path / "project"
    source.mkdir()

    def build(requires_python, path):
        (source / "pyproject.toml").write_text(
            f'[project]\nname = "demo-app"\nversion = "1.0"\nrequires-python = "{requires_python}"\n'
            f'dependencies = ["demo-lib @ git+{LIBRARY_URL}@{"0" * 40}"]\n')
        return subprocess.run([sys.executable, "-I", str(SCRIPTS / "offline_bundle.py"), "build",
                               "--source", str(source), "--output", str(tmp_path / "out")],
                              capture_output=True, text=True, env={**os.environ, "PATH": path})

    result = build(">=99", os.environ["PATH"])
    assert result.returncode == 2 and "demo-app requires Python >=99" in result.stderr
    result = build(">=3", str(tmp_path / "empty"))
    assert result.returncode == 2 and "Git is required" in result.stderr
    assert not (tmp_path / "out").exists()
    (source / "pyproject.toml").unlink()
    result = subprocess.run([sys.executable, "-I", str(SCRIPTS / "offline_bundle.py"), "build",
                             "--source", str(source)], capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 2 and "No pyproject.toml" in result.stderr


@pytest.fixture
def offline_build(tmp_path, monkeypatch):
    """A source checkout and a builder whose first download fails, as it does without network access."""
    source = tmp_path / "project"
    source.mkdir()
    (source / "pyproject.toml").write_text('[project]\nname = "demo-app"\nversion = "1.0"\n')
    downloads = []

    def no_network(command, failure, env=None, capture=False):
        downloads.append(command)
        raise BundleError(failure)

    monkeypatch.setattr(offline_bundle, "check_pip", lambda: None)
    monkeypatch.setattr(offline_bundle, "run", no_network)
    return source, downloads


@pytest.mark.parametrize("where", ["source", "parent"])
def test_builder_refuses_an_output_directory_that_contains_the_source(tmp_path, offline_build, capsys, where):
    source, downloads = offline_build
    output = source if where == "source" else tmp_path
    before = sorted(tmp_path.rglob("*"))
    assert offline_bundle.main(["build", "--source", str(source), "--output", str(output)]) == 2
    error = capsys.readouterr().err
    assert f"The output directory {output} contains the source checkout {source}." in error
    assert "network" not in error and downloads == []
    assert sorted(tmp_path.rglob("*")) == before


def test_builder_writes_to_dist_by_default_and_removes_it_after_a_failure(tmp_path, offline_build, capsys, monkeypatch):
    source, downloads = offline_build
    monkeypatch.chdir(source)
    assert offline_bundle.main(["build", "--source", str(source)]) == 2
    assert "Downloading pip failed" in capsys.readouterr().err
    assert str(source / "dist" / ".offline-bundle-") in " ".join(map(str, downloads[0]))
    assert not (source / "dist").exists()


def test_failed_build_removes_the_output_directories_it_created(tmp_path, offline_build, capsys):
    source, downloads = offline_build
    (tmp_path / "kept").mkdir()
    assert offline_bundle.main(["build", "--source", str(source), "--output", str(tmp_path / "kept/new/out")]) == 2
    assert "Downloading pip failed" in capsys.readouterr().err and len(downloads) == 1
    assert (tmp_path / "kept").is_dir() and not (tmp_path / "kept/new").exists()


@pytest.mark.parametrize("checkout", [True, False], ids=["git", "plain"])
def test_builder_copies_source_without_build_products_or_output(tmp_path, checkout):
    source = tmp_path / "project"
    for relative in ("pyproject.toml", "pkg/__init__.py", "data/table.json", "build/lib/stale.py",
                     "pkg.egg-info/PKG-INFO", "dist/.offline-bundle-1/partial", "notes.txt",
                     ".venv/pyvenv.cfg", ".venv/lib/site.py", "env-3.13/pyvenv.cfg", "env-3.13/bin/tool",
                     "out/.offline-bundle-2/partial"):
        (source / relative).parent.mkdir(parents=True, exist_ok=True)
        (source / relative).write_text(relative)
    if checkout:
        (source / ".gitignore").write_text("build/\n*.egg-info/\n")
        git("init", "-q", str(source))
        git("-C", str(source), "add", "pyproject.toml", "pkg", "data", ".gitignore")
    copy = tmp_path / "copy"
    offline_bundle.copy_source(source, copy, source / "out")
    copied = {path.relative_to(copy).as_posix() for path in copy.rglob("*") if path.is_file()}
    expected = {"pyproject.toml", "pkg/__init__.py", "data/table.json", "notes.txt"}
    assert copied == (expected | {".gitignore"} if checkout else expected)
