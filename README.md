# Noble Woods

Noble Woods evaluates how memory, compute and interconnect constrain language-model inference. A YAML file describes both the system and the workload. The evaluator reports performance, energy, installed capacity, memory supply and logic intake, and a capital-cost proxy where the model has enough information.

Install with Python 3.12 or newer and pip 25.3 or newer and run the checked-in HBM example from the repository root.

```bash
python -m pip install --build-constraint constraints-accelforge-build.txt .
noblewoods design examples/design/hbm_decode.yaml
```

Use `noblewoods design --list` to browse the reference library and exploratory designs. Start with the [user guide](USER_GUIDE.md), [design schema](docs/DESIGN_SCHEMA.md), or [physical model and sources](docs/PHYSICS.md).
