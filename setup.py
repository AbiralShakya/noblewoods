"""Include the runtime characterization in both source and wheel distributions."""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

# Build from the same files the source checkout reads. Simulation logs, replay
# inputs and tool installations are outside the runtime distribution.
RESOURCE_PATTERNS = (
    'LICENSE',
    'README.md',
    'THIRD_PARTY_NOTICES',
    'USER_GUIDE.md',
    'data/derivations/dram_measured_bandwidth.yaml',
    'data/derivations/link_activity.json',
    'data/fastercap/beol_nangate45.json',
    'data/fastercap/hybrid_bond.json',
    'data/fastercap/interposer_rdl.json',
    'data/fastercap/microbump.json',
    'data/openram/freepdk45.json',
    'data/openram/temperature_leakage.json',
    'data/openroad/asap7_characterization.json',
    'data/openroad/nangate45_characterization.json',
    'docs/DESIGN_SCHEMA.md',
    'docs/PHYSICS.md',
    'docs/SERVING_ECONOMICS.md',
    'docs/backends/ACCELFORGE.md',
    'docs/backends/GPU_VALIDATION.md',
    'docs/backends/MEMORY_COMPLETION.md',
    'docs/backends/PHYSICAL_FLOORS.md',
    'examples/design/README.md',
    'examples/design/carrier_hbm_decode.yaml',
    'examples/design/causal_attention.json',
    'examples/design/causal_attention.yaml',
    'examples/design/direct_dram_decode.yaml',
    'examples/design/hbm_decode.yaml',
    'examples/design/lpddr_prefill.yaml',
    'examples/design/package_scaleup_decode.yaml',
    'examples/design/staged_hbm_decode.yaml',
    'examples/design/wafer_decode.yaml',
    'examples/models/Llama-3.1-8B.config.json',
    'examples/models/Llama-3.2-1B.config.json',
    'examples/serving/README.md',
    'examples/serving/attention_ffn.yaml',
    'examples/serving/decode.yaml',
    'examples/serving/prefill_decode.yaml',
    'examples/serving/speculative.yaml',
    'physical/hotspot/cooling.yaml',
    'physical/hotspot/generator.yaml',
    'physical/hotspot/materials.yaml',
    'physical/hotspot/stacks/interposer_hbm.yaml',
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
