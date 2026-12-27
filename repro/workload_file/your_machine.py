"""Two workload files and your machine. Needs only `pip install vlsr` and the two files: no model, no checkout.
    python your_machine.py before.json after.json my_chip.yaml          # a chip file, by the estimate, in a second
    python your_machine.py before.json after.json nvidia_b200           # a preset, by the engine, minutes"""
import sys

import yaml

from vlsr import workload_file as wf

before, after = wf.read(sys.argv[1]), wf.read(sys.argv[2])
chip = sys.argv[3]
machine = wf.Estimate(yaml.safe_load(open(chip))) if chip.endswith(".yaml") else wf.Engine(chip, reuse=True)
print(wf.page(wf.compare(before, after, machine)))
