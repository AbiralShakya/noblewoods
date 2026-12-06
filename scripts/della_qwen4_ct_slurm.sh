#!/bin/bash
#SBATCH --job-name=qwen4_ct_pack
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=qwen4_ct_pack_%j.out
#SBATCH --error=qwen4_ct_pack_%j.err

set -euo pipefail

# CPU-only analysis job: zero GPUs requested, never run on login node
source /scratch/gpfs/GOENKA/as0714/venv_q4/bin/activate

OUT_DIR="/scratch/gpfs/GOENKA/as0714/noblewoods_qwen4_ct_out"
mkdir -p "${OUT_DIR}"

python3 "$(dirname "$0")/della_qwen4_ct_job.py" \
  --model-dir "/scratch/gpfs/GOENKA/as0714/models/Qwen4-35B-A3B" \
  --out-json "${OUT_DIR}/della_qwen4_real_weights.json" \
  --max-weights 65536
