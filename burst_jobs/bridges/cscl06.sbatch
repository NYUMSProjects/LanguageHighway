#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=70G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=04:00:00
#SBATCH --no-requeue
# CSCL on Qwen3-0.6B for one pair: untrained baseline + direct/bridge/mono arms (as run_cscl.sbatch).
source "$SLURM_SUBMIT_DIR/burst_jobs/bridges/_common.sh"
singularity exec --nv "$IMAGE" bash -c '
set -euo pipefail
cd "$PROJECT"; export PATH="$PROJECT/venv/bin:$PATH"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "=== $RUN: untrained Qwen3-0.6B ==="
python -m highway.csicl --config configs/$RUN.yaml --model Qwen/Qwen3-0.6B \
  --conditions zero_shot fewshot_target csicl_direct csicl_bridge \
  --out results/$RUN/cscl_base_Qwen3-0.6B
for arm in direct bridge mono; do
  echo "=== $RUN: CSCL 0.6B arm $arm ==="
  python -m highway.cscl --config configs/$RUN.yaml --model Qwen/Qwen3-0.6B --arm $arm \
    --eval-conditions zero_shot fewshot_target csicl_direct csicl_bridge
done
'
echo "CSCL06 $RUN COMPLETE"
