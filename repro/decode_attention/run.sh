#!/bin/bash
# Every case with the attention kernel's loads and compute in turn and overlapped, those without a result yet: about 20 minutes with 3 processes.
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH=$PWD OMP_NUM_THREADS=1
python -c "
import sys; sys.path.insert(0, 'repro/decode_attention'); import published as p
[print(c, o) for c in sorted(p.cases(), key=lambda c: c.startswith('prompt')) for o in ('true', 'tiled') if not (p.REPO / f'repro/decode_attention/runs/{c}_{o}.json').exists()]" |
xargs -P "${1:-3}" -L 1 bash -c 'python repro/decode_attention/published.py repro/decode_attention/runs/$0_$1.json $0 $1'
