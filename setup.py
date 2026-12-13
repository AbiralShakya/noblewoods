"""Include the runtime characterization in both source and wheel distributions."""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

# Build from the same files the source checkout reads. Simulation logs, replay
# inputs and tool installations are outside the runtime distribution.
RESOURCE_PATTERNS = (
    "data/openroad/*_characterization.json",
    "data/openroad/nangate45_*fifo.json",
    "data/openroad/nangate45_*handoff.json",
    "data/process_nodes/*.json",
    "data/openram/freepdk45.json",
    "data/openram/temperature_leakage.json",
    "data/openroad/logic_temperature_leakage.json",
    "data/openroad/nangate45_inverter_nominal.json",
    "data/openroad/nangate45_clkbuf_x3.json",
    "data/fastercap/beol_nangate45.json",
    "data/fastercap/hybrid_bond.json",
    "data/fastercap/interposer_rdl.json",
    "data/fastercap/microbump.json",
    "data/derivations/dram_measured_bandwidth.yaml",
    "data/derivations/link_activity.json",
    "data/derivations/link_power_split.json",
    "data/derivations/pdn.json",
    "data/derivations/synchronizer.json",
    "data/pdn/*.yaml",
    "physical/hotspot/*.yaml",
    "physical/hotspot/stacks/*.yaml",
)


class BuildPy(build_py):
    def resource_files(self):
        for pattern in RESOURCE_PATTERNS:
            paths = sorted(Path().glob(pattern))
            if not paths:
                raise FileNotFoundError(f"Required runtime characterization missing: {pattern}")
            yield from paths

    def get_source_files(self):
        return [*super().get_source_files(), *(str(path) for path in self.resource_files())]

    def run(self):
        super().run()
        if self.editable_mode:
            return
        for path in self.resource_files():
            target = Path(self.build_lib) / "noblewoods" / "_data" / path
            self.mkpath(str(target.parent))
            self.copy_file(str(path), str(target))


setup(cmdclass={"build_py": BuildPy})
