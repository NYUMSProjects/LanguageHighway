#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=70G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=02:00:00
#SBATCH --no-requeue
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export PROJECT="$PWD"
export HF_HOME="/scratch/$USER/hf_cache"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TMPDIR="$PROJECT/tmp"
mkdir -p "$PROJECT/tmp" "$PROJECT/results"

test -f "$PROJECT/PREPARED" || { echo "Missing PREPARED marker; run prep.sbatch first"; exit 1; }

singularity exec --nv /share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif bash -c '
set -euo pipefail
cd "$PROJECT"
export PATH="$PROJECT/venv/bin:$PATH"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for arm in direct bridge mono; do
  echo "=== CSCL 8B (lr=2e-5) arm: $arm ==="
  python -m highway.cscl --config configs/urd_hin.yaml \
    --model Qwen/Qwen3-8B \
    --lr 2e-5 \
    --arm "$arm" \
    --out "results/urd_hin/cscl_${arm}_Qwen3-8B_lr2e-5" \
    --eval-conditions zero_shot fewshot_target csicl_direct csicl_bridge
done
'

echo "CSCL 8B (lr=2e-5) JOB COMPLETE"
