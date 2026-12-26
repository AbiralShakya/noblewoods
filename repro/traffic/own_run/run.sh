#!/usr/bin/env bash
# One vLLM server on one A100, then every point of predictions.json. See README.md. Stops at the first failure and always stops the server it started.
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${MODEL:-unsloth/Meta-Llama-3.1-8B}
PORT=${PORT:-8000}
GPU=${GPU:-0}
[ -s predictions.json ] && [ -s requests.csv ] || { echo "Run predict.py and commit its two files first."; exit 1; }
git diff --quiet HEAD -- predictions.json requests.csv && git ls-files --error-unmatch predictions.json requests.csv >/dev/null 2>&1 || { echo "Commit predictions.json and requests.csv before measuring."; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total,power.limit,driver_version --format=csv | tee /dev/stderr | grep -q A100 || { echo "No A100 here."; exit 1; }
python -c "import vllm; assert vllm.__version__.startswith('0.35.0'), vllm.__version__"
mkdir -p measured
nvidia-smi --query-gpu=name,memory.total,power.limit,clocks.max.sm,driver_version --format=csv > measured/gpu.csv
python -c "import vllm, torch; print(vllm.__version__, torch.__version__)" > measured/versions.txt
git rev-parse HEAD >> measured/versions.txt

# 256 requests and 2,048 tokens a step are vLLM's defaults on an A100; they are written out so that a new default cannot change the run.
vllm serve "$MODEL" --port "$PORT" --dtype bfloat16 --max-model-len 8192 --max-num-seqs 256 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.9 \
  > measured/server.log 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true' EXIT
for _ in $(seq 600); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 "$SERVER" 2>/dev/null || { tail -40 measured/server.log; exit 1; }
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "The server did not start in ten minutes."; exit 1; }

ask() { python client.py --url "http://127.0.0.1:$PORT" --model "$MODEL" --gpu "$GPU" "$@"; }
for N in $(python -c "import json; print(*json.load(open('predictions.json'))['users'])"); do
  ask --users "$N" --prompt 1024 --output 256 --count $(( 4 * N > 10 ? 4 * N : 10 )) --out "measured/users_$N.json"
done
for RATE in $(python -c "import json; print(*json.load(open('predictions.json'))['rates'])"); do
  ask --requests requests.csv --rate "$RATE" --out "measured/rate_$RATE.json"
  sleep 5
done
echo "Done. Now: python score.py"
