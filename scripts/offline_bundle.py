#!/usr/bin/env python3
"""Build and install offline bundles of Noble Woods.

A bundle holds a wheel for Noble Woods and for each runtime dependency, the
wheels needed to build dependencies that are pinned to a Git commit, and a bare
Git mirror of each such dependency. The installer builds those dependencies
from their mirror under their original URL, so pip records the same PEP 610
origin (direct_url.json) as a networked install. Noble Woods checks that
origin before it uses AccelForge.

  build    collect a bundle on a networked machine (build_offline_bundle.sh)
  verify   check a bundle against its manifest
  install  install a bundle into a new virtual environment without network
           access (install_offline.sh)
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import tomllib
import venv
from pathlib import Path

FORMAT = 1
MANIFEST = "manifest.json"
MIN_PIP = "25.3"
MIN_GIT = (2, 32)  # GIT_CONFIG_GLOBAL
HERE = Path(__file__).resolve().parent
GIT_REQUIREMENT = re.compile(
    r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*@\s*git\+(?P<url>https://[^\s@;]+)@(?P<commit>[0-9a-f]{40})")
DIRECT_REFERENCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\s*(\[[^\]]*\])?\s*@")
# Fallback build requirements of a project without a pyproject.toml (PEP 517).
LEGACY_BUILD_REQUIRES = ["setuptools>=40.8.0"]
# Untracked files and directories that are build products or environments, not source.
SOURCE_PRODUCTS = (".git", "build", "dist", "*.egg-info", "__pycache__", ".pytest_cache", ".venv")
# Functions a project provides to confirm, after installation, that its dependencies are
# the ones it requires. Each is "module:function" and must return True.
INSTALL_CHECKS = {"noblewoods": ["noblewoods.mappers.accelforge:accelforge_available"]}
# Optional extras a bundle carries, so an offline install has the same mappers as a full online one.
BUNDLED_EXTRAS = {"noblewoods": ["mapping"]}
CHECK_NAME = re.compile(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*")


class BundleError(Exception):
    """A problem the user can act on, reported without a traceback."""


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def current_target():
    return {
        "implementation": sys.implementation.name,
        "python": "%d.%d" % sys.version_info[:2],
        "platform": sys.platform,
        "machine": platform.machine().lower(),
    }


def describe(target):
    return f"{target['implementation']} {target['python']} on {target['platform']} {target['machine']}"


def bundle_stem(name, version, target=None):
    target = target or current_target()
    implementation = {"cpython": "cp", "pypy": "pp"}.get(target["implementation"], target["implementation"])
    platform_tag = re.sub(r"[^A-Za-z0-9]+", "_", sysconfig.get_platform())
    return f"{normalize(name)}-{version}-offline-{implementation}{target['python'].replace('.', '')}-{platform_tag}"


def check_requires_python(specifier, version=None):
    """Accept comparison clauses such as '>=3.12' or '>=3.12,<4'."""
    version = tuple(version or sys.version_info[:3])
    compare = {">=": tuple.__ge__, ">": tuple.__gt__, "<=": tuple.__le__, "<": tuple.__lt__,
               "==": tuple.__eq__, "!=": tuple.__ne__}
    for clause in filter(None, (part.strip() for part in specifier.split(","))):
        match = re.fullmatch(r"(>=|>|<=|<|==|!=)\s*(\d+(?:\.\d+)*)", clause)
        if not match:
            raise BundleError(f"Cannot interpret requires-python clause {clause!r} in pyproject.toml.")
        bound = tuple(int(part) for part in match[2].split("."))
        if not compare[match[1]](version[:len(bound)], bound):
            return False
    return True


def bundled_requirements(project):
    """The project's own requirements plus those of the extras its bundle carries."""
    extras = project.get("optional-dependencies", {})
    return [*project.get("dependencies", []),
            *(requirement for extra in BUNDLED_EXTRAS.get(normalize(project["name"]), [])
              for requirement in extras.get(extra, []))]


def git_dependencies(requirements):
    """Return the dependencies pinned to a Git commit; refuse other direct references."""
    pinned = []
    for requirement in requirements:
        body = requirement.split(";", 1)[0].strip()
        match = GIT_REQUIREMENT.fullmatch(body)
        if match:
            pinned.append({
                "name": normalize(match["name"]),
                "url": match["url"],
                "commit": match["commit"],
                "requirement": f"{match['name']} @ git+{match['url']}@{match['commit']}",
                "mirror": f"git/{normalize(match['name'])}.git",
            })
        elif DIRECT_REFERENCE.match(body):
            raise BundleError(
                f"Dependency {requirement!r} is not pinned to a full Git commit over HTTPS, "
                "so an offline bundle cannot reproduce it.")
    return pinned


def wheel_identity(path):
    """Return the normalized distribution name and version of a wheel file."""
    parts = Path(path).name.split("-")
    if len(parts) < 5 or not Path(path).name.endswith(".whl"):
        raise BundleError(f"{Path(path).name} is not a wheel file name.")
    return normalize(parts[0]), parts[1]


def run(command, failure, env=None, capture=False):
    try:
        result = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE if capture else None)
    except FileNotFoundError:
        raise BundleError(f"{failure} {command[0]} was not found.") from None
    if result.returncode:
        raise BundleError(f"{failure} The command `{' '.join(map(str, command[:5]))} ...` "
                          f"exited with status {result.returncode}; its messages are above.")
    return result.stdout


def check_pip():
    if subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True).returncode:
        raise BundleError(f"pip is not available for {sys.executable}. Install it, for example with "
                          f"`{sys.executable} -m ensurepip --upgrade`, and run again.")


def check_git():
    git = shutil.which("git")
    if git is None:
        raise BundleError("Git is required to build dependencies pinned to a Git commit. Install Git and run again.")
    version = subprocess.run([git, "--version"], capture_output=True, text=True).stdout
    match = re.search(r"(\d+)\.(\d+)", version)
    if not match or (int(match[1]), int(match[2])) < MIN_GIT:
        raise BundleError(f"Git {'.'.join(map(str, MIN_GIT))} or newer is required; found {version.strip() or 'none'}.")
    return git


def git_rewrites(env, root, dependencies):
    """Have Git read each pinned repository from its bundled mirror."""
    env["GIT_CONFIG_COUNT"] = str(len(dependencies))
    for index, dependency in enumerate(dependencies):
        env[f"GIT_CONFIG_KEY_{index}"] = f"url.{(root / dependency['mirror']).as_uri()}.insteadOf"
        env[f"GIT_CONFIG_VALUE_{index}"] = dependency["url"]
    return env


def isolated_env(root, dependencies):
    """Environment that keeps pip and Git off the network and away from user configuration."""
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("PIP_", "GIT_", "PYTHON")) and key != "VIRTUAL_ENV"}
    env.update(
        PIP_CONFIG_FILE=os.devnull, PIP_NO_INDEX="1", PIP_NO_INPUT="1", PIP_NO_CACHE_DIR="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONNOUSERSITE="1",
        GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0",
        GIT_ALLOW_PROTOCOL="file", GIT_NO_REPLACE_OBJECTS="1",
    )
    return git_rewrites(env, root, dependencies)


def venv_python(path):
    return Path(path) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def create_venv(path, pip_wheel, env):
    """Create a virtual environment and install pip from a wheel, without ensurepip or network."""
    venv.EnvBuilder(with_pip=False, symlinks=os.name != "nt").create(path)
    python = venv_python(path)
    run([python, "-E", "-s", f"{pip_wheel}/pip", "install", "--quiet", "--no-index", "--no-deps", str(pip_wheel)],
        f"Installing pip into {path} failed.", env)
    return python


# Manifest

def list_files(root):
    files = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise BundleError(f"Bundle entry {relative} is a symbolic link; bundles contain only regular files.")
        if path.is_file() and relative != MANIFEST:
            files.append(relative)
    return files


def write_manifest(root, manifest):
    manifest = {**manifest, "format": FORMAT,
                "files": {relative: sha256(root / relative) for relative in list_files(root)}}
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def load_manifest(root):
    path = Path(root) / MANIFEST
    if not path.is_file():
        raise BundleError(f"{root} is not a Noble Woods offline bundle: it has no {MANIFEST}.")
    try:
        manifest = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise BundleError(f"The bundle manifest cannot be read ({error}). Obtain a fresh copy of the bundle.") from None
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise BundleError(f"The bundle manifest has an unsupported format; this installer reads format {FORMAT}. "
                          "Use the installer that came with the bundle.")
    return manifest


def check_manifest(manifest):
    """Check the structure of a manifest and return its pinned Git dependencies."""
    try:
        files, project, dependencies = manifest["files"], manifest["project"], manifest["git"]
        named = [project["wheel"], manifest["pip"], manifest["constraints"], *filter(None, [manifest["build_constraints"]])]
        for relative in files:
            parts = relative.split("/")
            if relative.startswith("/") or ".." in parts or "" in parts or "\\" in relative:
                raise BundleError(f"The bundle manifest names an unsafe path: {relative!r}.")
        for relative in named:
            if relative not in files:
                raise BundleError(f"The bundle manifest does not list {relative}.")
        for dependency in dependencies:
            parsed = git_dependencies([dependency["requirement"]])
            if (not parsed or {key: dependency.get(key) for key in parsed[0]} != parsed[0]
                    or not isinstance(dependency["version"], str)):
                raise BundleError(f"The bundle manifest entry for {dependency['requirement']!r} is inconsistent.")
        if not all(isinstance(check, str) and CHECK_NAME.fullmatch(check) for check in manifest["checks"]):
            raise BundleError("The bundle manifest names an invalid installation check.")
        if not {"implementation", "python", "platform", "machine"} <= manifest["target"].keys():
            raise KeyError("target")
    except (KeyError, TypeError, AttributeError, IndexError):
        raise BundleError("The bundle manifest is incomplete. Obtain a fresh copy of the bundle.") from None
    return dependencies


def verify_bundle(root, target=None):
    """Check a bundle directory against its manifest and the running interpreter."""
    root = Path(root)
    manifest = load_manifest(root)
    check_manifest(manifest)
    wanted, here = manifest["target"], target or current_target()
    if any(str(wanted[key]) != here[key] for key in ("implementation", "python", "platform", "machine")):
        raise BundleError(f"This bundle was built for {describe(wanted)}, but {sys.executable} is {describe(here)}. "
                          "Use a matching interpreter, or build a bundle for this one.")
    expected = manifest["files"]
    present = set(list_files(root))
    problems = [f"missing {relative}" for relative in sorted(expected.keys() - present)]
    problems += [f"unexpected {relative}" for relative in sorted(present - expected.keys())]
    problems += [f"modified {relative}" for relative in sorted(present & expected.keys())
                 if sha256(root / relative) != expected[relative]]
    if problems:
        shown = "; ".join(problems[:5]) + (f"; and {len(problems) - 5} more" if len(problems) > 5 else "")
        raise BundleError(f"The bundle does not match its manifest ({shown}). Obtain a fresh copy of the bundle.")
    return manifest


def verify_mirrors(root, dependencies, env):
    for dependency in dependencies:
        mirror = Path(root) / dependency["mirror"]
        result = subprocess.run(["git", "--git-dir", str(mirror), "rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
                                env=env, capture_output=True, text=True)
        if result.returncode or result.stdout.strip() != dependency["commit"]:
            raise BundleError(f"The bundled mirror of {dependency['url']} is not at commit {dependency['commit']}. "
                              "Obtain a fresh copy of the bundle.")


# Archive

def write_archive(root, archive):
    partial = archive.with_name(archive.name + ".partial")

    def normalized(info):
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    try:
        with tarfile.open(partial, "w") as tar:
            tar.add(root, arcname=root.name, filter=normalized)
        partial.replace(archive)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    digest = sha256(archive)
    archive.with_name(archive.name + ".sha256").write_text(f"{digest}  {archive.name}\n")
    return digest


def open_bundle(path, scratch, checksum_required=True):
    """Return the bundle directory for a bundle directory or archive, extracting an archive into scratch.

    An archive is checked against the NAME.sha256 file beside it. Without that file the
    archive is refused unless checksum_required is false.
    """
    path = Path(path)
    if path.is_dir():
        return path.resolve()
    if not path.is_file():
        raise BundleError(f"Bundle not found: {path}.")
    checksum = path.with_name(path.name + ".sha256")
    if checksum.is_file():
        recorded = checksum.read_text().split()
        if not recorded or recorded[0] != sha256(path):
            raise BundleError(f"{path.name} does not match {checksum.name}; the archive is incomplete or modified. "
                              "Copy it again.")
    elif checksum_required:
        raise BundleError(f"{checksum.name} is not beside {path.name}, so the archive cannot be checked. "
                          "Copy it next to the archive, or pass --no-checksum to install without that check.")
    try:
        with tarfile.open(path) as tar:
            tops = {Path(member.name).parts[0] for member in tar.getmembers() if Path(member.name).parts}
            if len(tops) != 1:
                raise BundleError(f"{path.name} is not a Noble Woods offline bundle: it must hold one top-level directory.")
            tar.extractall(scratch, filter="data")
    except tarfile.FilterError as error:
        raise BundleError(f"{path.name} contains an unsafe entry ({error}).") from None
    except (tarfile.TarError, EOFError, OSError) as error:
        raise BundleError(f"{path.name} cannot be read as a bundle archive ({error}). Copy it again.") from None
    return Path(scratch).resolve() / tops.pop()


# Build

def copy_source(source, destination, exclude=None):
    """Copy the source files to build from, leaving build products, environments and exclude behind.

    In a Git checkout this copies the tracked files and the untracked files that Git does
    not ignore, except untracked build products and virtual environments.
    """
    source = Path(source)

    def excluded(path):
        return exclude is not None and (path == exclude or exclude in path.parents)

    def product(path):
        """Whether path is, or lies in, a build product or a virtual environment of the source."""
        relative = path.relative_to(source)
        for depth, part in enumerate(relative.parts):
            directory = source.joinpath(*relative.parts[:depth + 1])
            if any(fnmatch.fnmatch(part, pattern) for pattern in SOURCE_PRODUCTS) or (directory / "pyvenv.cfg").is_file():
                return True
        return False

    def listed(*options):
        result = subprocess.run(["git", "-C", str(source), "ls-files", "-z", *options], capture_output=True)
        return [source / os.fsdecode(name) for name in result.stdout.split(b"\0") if name] if not result.returncode else None

    tracked = listed("--cached") if shutil.which("git") else None
    if tracked is not None:
        untracked = [path for path in listed("--others", "--exclude-standard") or [] if not product(path)]
        for path in tracked + untracked:
            if path.is_file() and not excluded(path):
                target = destination / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        return

    def ignore(directory, names):
        return {name for name in names if excluded(Path(directory) / name) or product(Path(directory) / name)}

    shutil.copytree(source, destination, ignore=ignore)


def make_mirror(dependency, mirror):
    url, commit = dependency["url"], dependency["commit"]
    git = ["git", "--git-dir", str(mirror)]
    failure = f"Fetching {url} failed. Check network access to it."
    run(["git", "clone", "--quiet", "--bare", url, str(mirror)], failure)
    if subprocess.run([*git, "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True).returncode:
        run([*git, "fetch", "--quiet", url, commit], failure)
    run([*git, "update-ref", "refs/heads/source", commit], f"{url} has no commit {commit}.")
    run([*git, "symbolic-ref", "HEAD", "refs/heads/source"], "Preparing the mirror failed.")
    refs = run([*git, "for-each-ref", "--format=%(refname)", "refs/heads", "refs/remotes"],
               "Preparing the mirror failed.", capture=True).split()
    for ref in refs:
        if ref != "refs/heads/source":
            run([*git, "update-ref", "-d", ref], "Preparing the mirror failed.")
    subprocess.run([*git, "remote", "remove", "origin"], capture_output=True)
    run([*git, "reflog", "expire", "--expire=now", "--all"], "Preparing the mirror failed.")
    run([*git, "gc", "--quiet", "--prune=now"], "Compacting the mirror failed.")
    run([*git, "fsck", "--no-dangling", "--no-progress"], f"The mirror of {url} failed its integrity check.")
    for extra in ("hooks", "logs", "FETCH_HEAD", "ORIG_HEAD", "description"):
        target = mirror / extra
        shutil.rmtree(target) if target.is_dir() else target.unlink(missing_ok=True)


def build_requires(mirror, commit):
    result = subprocess.run(["git", "--git-dir", str(mirror), "show", f"{commit}:pyproject.toml"],
                            capture_output=True, text=True)
    if result.returncode:
        return list(LEGACY_BUILD_REQUIRES)
    return tomllib.loads(result.stdout).get("build-system", {}).get("requires", LEGACY_BUILD_REQUIRES)


def step(message):
    print(f"==> {message}", flush=True)


def build(source, output, build_constraint=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output in source.parents:
        raise BundleError(f"The output directory {output} contains the source checkout {source}. "
                          "Choose a directory outside the checkout, or a subdirectory of it such as dist.")
    pyproject = source / "pyproject.toml"
    if not pyproject.is_file():
        raise BundleError(f"No pyproject.toml in {source}. Run this script from a Noble Woods source checkout.")
    try:
        project = tomllib.loads(pyproject.read_text())["project"]
        name, version = project["name"], project["version"]
    except (tomllib.TOMLDecodeError, KeyError) as error:
        raise BundleError(f"{pyproject} does not declare a project name and version ({error}).") from None
    requires_python = project.get("requires-python", "")
    if not check_requires_python(requires_python):
        raise BundleError(f"{name} requires Python {requires_python}, but {sys.executable} is "
                          f"{platform.python_version()}. Pass --python with a supported interpreter.")
    dependencies = git_dependencies(bundled_requirements(project))
    if dependencies:
        check_git()
    if build_constraint is None and (source / "constraints-accelforge-build.txt").is_file():
        build_constraint = source / "constraints-accelforge-build.txt"
    if build_constraint is not None and not Path(build_constraint).is_file():
        raise BundleError(f"Build constraint file not found: {build_constraint}.")
    check_pip()

    stem = bundle_stem(name, version)
    archive = output / f"{stem}.tar"
    if archive.exists():
        raise BundleError(f"{archive} already exists. Remove it or choose another --output directory.")
    created = [parent for parent in (output, *output.parents) if not parent.exists()]
    output.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".offline-bundle-", dir=output))
    built = False
    try:
        root = work / stem
        wheels, build_wheels = root / "wheels", root / "build"
        for directory in (wheels, build_wheels, root / "git"):
            directory.mkdir(parents=True)
        network = "Check network access to the package index"
        env = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "PYTHONHOME")}
        env.update(PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1", GIT_TERMINAL_PROMPT="0")

        step(f"Downloading pip>={MIN_PIP}")
        run([sys.executable, "-m", "pip", "download", "--quiet", "--no-deps", "--only-binary=:all:",
             "--dest", str(build_wheels), f"pip>={MIN_PIP}"], f"Downloading pip failed. {network}.", env)
        pip_wheel, = build_wheels.glob("pip-*.whl")
        python = create_venv(work / "venv", pip_wheel, env)
        pip = [str(python), "-I", "-m", "pip"]

        for dependency in dependencies:
            step(f"Mirroring {dependency['url']} at {dependency['commit']}")
            make_mirror(dependency, root / dependency["mirror"])
        constraint_args = ["--build-constraint", str(build_constraint)] if build_constraint else []

        step(f"Building wheels for {name} {version} and its dependencies")
        copy_source(source, work / "source", output if source in output.parents else None)
        extras = ",".join(extra for extra in BUNDLED_EXTRAS.get(normalize(name), [])
                          if extra in project.get("optional-dependencies", {}))
        target = f"{work / 'source'}[{extras}]" if extras else str(work / "source")
        run([*pip, "wheel", "--quiet", "--wheel-dir", str(wheels), *constraint_args, target],
            f"Collecting wheels failed. {network}.", git_rewrites(dict(env), root, dependencies))
        pinned = {dependency["name"]: dependency for dependency in dependencies}
        for wheel in wheels.glob("*.whl"):
            wheel_name, wheel_version = wheel_identity(wheel)
            if wheel_name in pinned:
                pinned[wheel_name]["version"] = wheel_version
                wheel.unlink()
        unbuilt = [dependency["name"] for dependency in dependencies if "version" not in dependency]
        if unbuilt:
            raise BundleError(f"No wheel was built for {', '.join(unbuilt)}.")
        products = [wheel for wheel in wheels.glob("*.whl") if wheel_identity(wheel) == (normalize(name), version)]
        if len(products) != 1:
            raise BundleError(f"Expected one {name} {version} wheel, found {len(products)}.")

        if dependencies:
            step("Collecting build requirements of Git dependencies")
            requires = sorted({requirement for dependency in dependencies
                               for requirement in build_requires(root / dependency["mirror"], dependency["commit"])})
            limits = ["-c", str(build_constraint)] if build_constraint else []
            run([*pip, "wheel", "--quiet", "--wheel-dir", str(build_wheels), *limits, *requires],
                f"Collecting build requirements failed. {network}.", env)
        if build_constraint:
            shutil.copyfile(build_constraint, root / "build-constraints.txt")
        pins = sorted("%s==%s" % wheel_identity(wheel) for wheel in wheels.glob("*.whl"))
        (root / "constraints.txt").write_text("\n".join(pins) + "\n")
        for script in ("install_offline.sh", "offline_bundle.py"):
            shutil.copy2(HERE / script, root / script)

        manifest = write_manifest(root, {
            "project": {"name": name, "version": version, "wheel": f"wheels/{products[0].name}"},
            "target": current_target(),
            "pip": f"build/{pip_wheel.name}",
            "git": dependencies,
            "constraints": "constraints.txt",
            "build_constraints": "build-constraints.txt" if build_constraint else None,
            "checks": INSTALL_CHECKS.get(normalize(name), []),
        })

        step("Checking that the bundle installs without network access")
        check = work / "check"
        run([*pip, "wheel", "--quiet", *install_options(root, manifest), "--wheel-dir", str(check)],
            "The bundle is incomplete: an offline build from it failed.", isolated_env(root, dependencies))
        shutil.rmtree(check)
        verify_bundle(root)

        step(f"Writing {archive}")
        digest = write_archive(root, archive)
        built = True
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if not built:
            for directory in created:
                try:
                    directory.rmdir()
                except OSError:
                    break
    size = archive.stat().st_size / 1e6
    print(f"Bundle {archive} ({size:.0f} MB) for {describe(current_target())}\n"
          f"SHA-256 {digest} (also in {archive.name}.sha256)\n"
          f"Copy both files to the offline machine and run:\n"
          f"  sha256sum -c {archive.name}.sha256\n"
          f"  tar -xf {archive.name}\n"
          f"  {stem}/install_offline.sh --python python{current_target()['python']} {stem} NEW_VENV")
    return archive


def install_options(root, manifest):
    """pip arguments that install the bundled project and its dependencies from the bundle alone."""
    options = ["--no-index", "--find-links", str(root / "wheels"), "--find-links", str(root / "build"),
               "-c", str(root / manifest["constraints"])]
    if manifest["build_constraints"]:
        options += ["--build-constraint", str(root / manifest["build_constraints"])]
    return [*options, *(dependency["requirement"] for dependency in manifest["git"]),
            str(root / manifest["project"]["wheel"])]


# Install

ORIGIN_CHECK = r"""
import importlib
import importlib.metadata as metadata
import json
import sys

expected = json.loads(sys.argv[1])
problems = []
for dependency in expected["git"]:
    try:
        dist = metadata.distribution(dependency["name"])
        origin = json.loads(dist.read_text("direct_url.json") or "null")
        vcs = origin["vcs_info"]
        valid = (origin["url"] == dependency["url"] and vcs["vcs"] == "git"
                 and vcs["commit_id"] == dependency["commit"]
                 and vcs.get("requested_revision") == dependency["commit"])
    except (metadata.PackageNotFoundError, KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        problems.append(f"{dependency['name']} does not record its Git origin {dependency['url']} "
                        f"at {dependency['commit']}.")
    elif dist.version != dependency["version"]:
        problems.append(f"{dependency['name']} from {dependency['url']} at {dependency['commit']} is version "
                        f"{dist.version}, but the bundle was built with version {dependency['version']}.")
    else:
        print(f"{dependency['name']} {dist.version} from {dependency['url']} at {dependency['commit']}")
for check in expected["checks"]:
    module, function = check.split(":")
    try:
        accepted = getattr(importlib.import_module(module), function)() is True
        detail = "returned False"
    except Exception as error:
        accepted, detail = False, f"raised {type(error).__name__}: {error}"
    if accepted:
        print(f"{check}() accepts the installed packages")
    else:
        problems.append(f"{check}() {detail}: the installed packages are not the ones the project requires.")
project = expected["project"]
try:
    installed = metadata.version(project["name"])
except metadata.PackageNotFoundError:
    installed = None
if installed != project["version"]:
    problems.append(f"{project['name']} {project['version']} is not installed (found {installed}).")
if problems:
    sys.exit("\n".join(problems))
print(f"{project['name']} {installed}")
"""


def install(bundle, destination, checksum_required=True):
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise BundleError(f"{destination} already exists. Choose a path for a new virtual environment.")
    with tempfile.TemporaryDirectory(prefix="noblewoods-offline-") as scratch:
        root = open_bundle(bundle, scratch, checksum_required)
        manifest = verify_bundle(root)
        dependencies = manifest["git"]
        if dependencies:
            check_git()
        env = isolated_env(root, dependencies)
        verify_mirrors(root, dependencies, env)
        project = manifest["project"]
        step(f"Installing {project['name']} {project['version']} into {destination}")
        try:
            python = create_venv(destination, root / manifest["pip"], env)
            run([python, "-I", "-m", "pip", "install", "--quiet", *install_options(root, manifest)],
                "Installing from the bundle failed.", env)
            run([python, "-I", "-c", ORIGIN_CHECK, json.dumps(manifest)],
                "The installed packages do not match the bundle.", env)
            run([python, "-I", "-m", "pip", "check"], "The installed packages have unmet requirements.", env)
        except BaseException:
            shutil.rmtree(destination, ignore_errors=True)
            raise
    bin_dir = venv_python(destination).parent
    print(f"Installed. Activate with `source {shlex.quote(str(bin_dir / 'activate'))}`, "
          f"or run {shlex.quote(str(bin_dir / 'noblewoods'))} directly.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build_command = commands.add_parser("build", help="build a bundle for this Python on a networked machine")
    build_command.add_argument("--source", default=HERE.parent, help="Noble Woods source checkout")
    build_command.add_argument("--output", default="dist", help="directory for the bundle archive, outside the "
                               "source checkout or inside it (default: dist)")
    build_command.add_argument("--build-constraint", help="pins for build requirements "
                               "(default: constraints-accelforge-build.txt in the checkout)")
    verify_command = commands.add_parser("verify", help="check a bundle archive or directory")
    verify_command.add_argument("bundle")
    install_command = commands.add_parser("install", help="install a bundle into a new virtual environment")
    install_command.add_argument("bundle")
    install_command.add_argument("venv")
    for command in (verify_command, install_command):
        command.add_argument("--no-checksum", action="store_true",
                             help="accept an archive that has no NAME.sha256 file beside it")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            build(args.source, args.output, args.build_constraint)
        elif args.command == "verify":
            with tempfile.TemporaryDirectory(prefix="noblewoods-offline-") as scratch:
                manifest = verify_bundle(open_bundle(args.bundle, scratch, not args.no_checksum))
            print(f"Bundle verified: {manifest['project']['name']} {manifest['project']['version']} "
                  f"for {describe(manifest['target'])}, {len(manifest['files'])} files.")
        else:
            install(args.bundle, args.venv, not args.no_checksum)
    except BundleError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
