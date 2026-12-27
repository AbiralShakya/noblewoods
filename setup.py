"""Include the runtime assets in both source and wheel distributions."""

from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copy2
import subprocess
import sys

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

SOURCE_CHECK_FILES = (
    "tools/check_parameter_sources.py",
    "tools/parameter_provenance.tsv",
    "physical/openroad/rtl/nw_link_lane_nangate45.v",
    "silicon/cards/freepdk45/NMOS_VTL_nom.inc",
    "silicon/cards/freepdk45/PMOS_VTL_nom.inc",
    "tools/check_numeric_provenance.py",
    "tools/provenance_sites.py",
    "tools/numeric_provenance.json",
    "tools/numeric_provenance_evidence.json",
)
# Match the evidence index approved for this source revision.
APPROVED_NUMERIC_EVIDENCE_SHA256 = b"97101d046b6c1b95c1045a627d12aed174cb485e2e3189ab720d00ae0219e611"
W64_TEMPERATURE_TABLE = Path("data/openram/freepdk45_w64_d512_b1_1rw_temperature.json")
W64_LIBERTIES = tuple(
    W64_TEMPERATURE_TABLE.with_name(f"freepdk45_w64_d512_b1_1rw_TT_1p0V_{corner}C.lib")
    for corner in (0, 25, 45, 65, 85, 105, 125)
)
W64_CHARACTERIZATION = (W64_TEMPERATURE_TABLE, *W64_LIBERTIES)

# Build from the same files the source checkout reads. Simulation logs, replay
# inputs and tool installations are outside the runtime distribution.
RESOURCE_PATTERNS = (
    "data/openroad/*_characterization.json",
    "data/openroad/nangate45_gemmini_blocks.json",
    "data/openroad/nangate45_gemmini_characterized_energy.json",
    "data/openroad/nangate45_*fifo.json",
    "data/openroad/nangate45_pulp_fifo_power_split.json",
    "data/openroad/nangate45_*handoff.json",
    "data/openroad/nangate45_clock_gate.json",
    "data/openroad/nangate45_array_slice.json",
    "data/process_nodes/*.json",
    "data/process_nodes/*.yaml",
    "data/packaging/*",
    "data/serdes/*",
    "data/rack/*",
    "data/traffic/*.json",
    "data/techpacks/*.yaml",
    "data/openram/freepdk45.json",
    "data/openram/temperature_leakage.json",
    "data/openroad/logic_temperature_leakage.json",
    "data/openroad/nangate45_inverter_nominal.json",
    "data/openroad/trusted_routed_logic_tables.json",
    "data/openroad/nangate45_cell_internal_energy_temperature.json",
    "data/openroad/nangate45_clkbuf_x3.json",
    "data/openroad/bus_ct_metal5_1000um.json",
    "data/openroad/nangate45_buffers.json",
    # vlsr circuit --rtl runs these
    "physical/openroad/number_formats/*.sh",
    "physical/openroad/number_formats/*.tcl",
    "physical/openroad/number_formats/*.sdc",
    "physical/openroad/number_formats/*mesh.v",
    "physical/openroad/number_formats/*_cell.v",
    "physical/openroad/number_formats/tb_lane.v",
    "physical/openroad/number_formats/collect.py",
    "physical/openroad/number_formats/glitch_share.py",
    "silicon/cards/freepdk45/*_VTL_nom.inc",
    "silicon/cards/freepdk45/NOTICE",
    "silicon/cards/freepdk45/LICENSE-FreePDK45-Apache-2.0.txt",
    "physical/openroad/number_formats/vectors.py",
    "physical/openroad/number_formats/list.txt",
    "physical/openroad/sim/lib2verilog.py",
    "repro/circuit_corner/bf16_*",
    "repro/circuit_corner/tb_bf16.v",
    "data/openroad/openroad_clock_rules.json",
    "data/fastercap/beol_nangate45.json",
    "data/fastercap/hybrid_bond.json",
    "data/fastercap/interposer_rdl.json",
    "data/fastercap/microbump.json",
    "data/derivations/dram_measured_bandwidth.yaml",
    "data/derivations/link_activity.json",
    "data/derivations/link_coupling.json",
    "data/derivations/link_power_split.json",
    "data/derivations/kr4_scrambler_power.json",
    "data/derivations/pdn.json",
    "data/derivations/synchronizer.json",
    "data/derivations/clock_tree.json",
    "data/derivations/chip_grid.json",
    "data/derivations/bus_clock_options.json",
    "data/chip/*.yaml",
    "data/chip/*.json.gz",
    "data/pdn/*.yaml",
    # Our own chips (glitches, number formats), tables in host memory, and what the Circuits tab draws.
    "data/number_formats/*.json",
    "data/host/*.yaml",
    "data/validation/a100_vllm_graph.json",
    "docs/results/arch_arrays.json",
    "docs/results/arch_models/nw45_vlsr_realistic.json",
    "docs/results/arch_models/configs/*/config.json",
    "physical/hotspot/*.yaml",
    "physical/hotspot/stacks/*.yaml",
    "examples/**/*.json",
    "examples/**/*.md",
    "examples/**/*.yaml",
    "examples/layers/*.py",
    # Preserve the relative paths used by examples to reach these inputs.
    "data/models/NOTICE",
    "data/models/*.json",
    "data/models/*/*.json",
    "tests/fixtures/hf_configs/NOTICE",
    "tests/fixtures/hf_configs/inkling_2_mini/*.json",
    "tests/fixtures/hf_configs/qwen3_8b/*.json",
    "tests/fixtures/hf_configs/qwen4_35b_a3b/*.json",
    "validation/gpu/design/a100_pcie_80gb.yaml",
    "validation/gpu/design/h200_sxm.yaml",
)


def check_model_sources(root):
    subprocess.run(
        [sys.executable, "-I", "-B", str(root / "tools/check_parameter_sources.py"), "--all"],
        cwd=root, check=True,
    )


def check_packaged_inputs(source, archive_root, resource_root, resources):
    """Check that both archives carry the inputs checked in the source tree."""
    try:
        import tomllib
    except ModuleNotFoundError:     # Python 3.10
        import tomli as tomllib
    package_data = tomllib.loads((source / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]
    paths = [(source / path, resource_root / path) for path in resources]
    for package, patterns in package_data.items():
        for pattern in patterns:
            originals = {path.relative_to(source) for path in (source / package).glob(pattern) if path.is_file()}
            packaged = {path.relative_to(archive_root) for path in (archive_root / package).glob(pattern) if path.is_file()}
            if packaged != originals:
                raise RuntimeError(f"Packaged model input inventory differs from the checked source: {package}/{pattern}")
            paths.extend((source / path, archive_root / path) for path in sorted(originals))
    for original, packaged in paths:
        if not packaged.is_file() or original.read_bytes() != packaged.read_bytes():
            raise RuntimeError(f"Packaged model input differs from the checked source: {original.relative_to(source)}")


def check_release_distribution(archive_root, source, resource_root, resources, distribution):
    if os.environ.get("VLSR_RELEASE_BUILD") != "1":
        return
    table = resource_root / W64_TEMPERATURE_TABLE
    if not table.is_file():
        raise FileNotFoundError(f"Required release characterization missing: {W64_TEMPERATURE_TABLE}")
    if sha256(table.read_bytes()).hexdigest() != os.environ.get("VLSR_RELEASE_SRAM_SHA256"):
        raise RuntimeError(f"Release characterization differs from the approved payload: {W64_TEMPERATURE_TABLE}")
    evidence = (source / "tools/numeric_provenance_evidence.json").read_bytes()
    if sha256(evidence).hexdigest().encode("ascii") != APPROVED_NUMERIC_EVIDENCE_SHA256:
        raise RuntimeError("The stock SRAM evidence index differs from the reviewed source")
    approved = json.loads(evidence)["openram_stock_w64_composite"]["files"]
    if approved.keys() != {path.as_posix() for path in W64_CHARACTERIZATION}:
        raise RuntimeError("The stock SRAM evidence must cover the temperature table and all Liberty corners")
    for path, digest in approved.items():
        payload = resource_root / path
        if not payload.is_file() or sha256(payload.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"The stock SRAM file differs from the reviewed payload: {path}")
    check_packaged_inputs(source, archive_root, resource_root, resources)
    check_model_sources(archive_root.resolve() if distribution == "sdist" else source)


class BuildPy(build_py):
    def resource_files(self):
        for pattern in RESOURCE_PATTERNS:
            paths = sorted(Path().glob(pattern))
            if not paths:
                raise FileNotFoundError(f"Required runtime asset missing: {pattern}")
            yield from paths
        yield from (path for path in W64_CHARACTERIZATION if path.is_file())

    def get_source_files(self):
        evidence = (str(path) for path in Path("data/provenance").rglob("*") if path.is_file())
        return [*super().get_source_files(), "constraints-accelforge-build.txt", *SOURCE_CHECK_FILES, *evidence,
                *(str(path) for path in self.resource_files())]

    def run(self):
        super().run()
        if self.editable_mode:
            return
        resource_root = Path(self.build_lib) / "vlsr" / "_data"
        for path in W64_CHARACTERIZATION:
            (resource_root / path).unlink(missing_ok=True)
        for path in self.resource_files():
            target = resource_root / path
            self.mkpath(str(target.parent))
            self.copy_file(str(path), str(target))


class BdistWheel(bdist_wheel):
    def write_wheelfile(self, wheelfile_base, *args, **kwargs):
        super().write_wheelfile(wheelfile_base, *args, **kwargs)
        # The pinned wheel command calls this after installation and dist-info
        # generation, immediately before archiving this tree.
        archive_root = Path(self.bdist_dir)
        if self.relative:
            install = self.get_finalized_command("install")
            archive_root /= self._ensure_relative(install.install_base)
        resource_root = archive_root / "vlsr" / "_data"
        for path in W64_CHARACTERIZATION:
            target = resource_root / path
            target.unlink(missing_ok=True)
            if path.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                copy2(path, target)
        if os.environ.get("VLSR_RELEASE_BUILD") == "1":
            resources = self.get_finalized_command("build_py").resource_files()
            check_release_distribution(
                archive_root, Path(__file__).resolve().parent, resource_root, resources, "wheel",
            )


class Sdist(sdist):
    def make_release_tree(self, base_dir, files):
        stage = Path(base_dir)
        for path in W64_CHARACTERIZATION:
            (stage / path).unlink(missing_ok=True)
        super().make_release_tree(base_dir, files)
        if os.environ.get("VLSR_RELEASE_BUILD") == "1":
            resources = self.get_finalized_command("build_py").resource_files()
            check_release_distribution(stage, Path(__file__).resolve().parent, stage, resources, "sdist")


setup(cmdclass={"bdist_wheel": BdistWheel, "build_py": BuildPy, "sdist": Sdist})
