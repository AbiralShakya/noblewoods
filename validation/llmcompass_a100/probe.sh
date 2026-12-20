#!/bin/bash
# probe.sh TAG c_t c_v eff L counts_json : run nw_a100.py with a variant preset installed in the scratch repo
set -e; TAG=$1; F=~/noblewoods-report/llmcompass/fit
A100_BASE=/tmp/a1bad-a100-orig.yaml PYTHONPATH=$F /tmp/a1bad-nwvenv/bin/python -c "
import variant, json, sys
a=sys.argv[1:]; f=lambda x: None if x=='None' else float(x)
variant.write('/tmp/a1bad-fitrepo/noblewoods/presets/hw/real/nvidia_a100_sxm4_80gb.yaml', f(a[0]), f(a[1]), f(a[2]), f(a[3]), json.loads(a[4]), 'probe')" "$2" "$3" "$4" "$5" "$6"
cd /tmp && PYTHONPATH=/tmp/a1bad-fitrepo:/tmp/nwch-af /tmp/a1bad-nwvenv/bin/python ~/noblewoods-report/llmcompass/nw/nw_a100.py $F/probe_$TAG.json
