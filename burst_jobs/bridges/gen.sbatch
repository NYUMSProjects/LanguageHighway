#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=70G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=10:00:00
#SBATCH --no-requeue
# Generate-mode CSICL on Qwen3-8B: one pair, one condition (COND), first 100 test questions, 1 resample.
# One condition per job so the slow 5-step ramps run in parallel; merge by idx afterwards.
source "$SLURM_SUBMIT_DIR/burst_jobs/bridges/_common.sh"
: "${COND:?set COND to zero_shot, csicl_direct or csicl_bridge}"
singularity exec --nv "$IMAGE" bash -c '
set -euo pipefail
cd "$PROJECT"; export PATH="$PROJECT/venv/bin:$PATH"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m highway.csicl --config configs/$RUN.yaml --mode generate --conditions $COND \
  --limit 100 --n-resamples 1 --out results/$RUN/csicl_generate_limit100_Qwen3-8B_$COND
'
echo "GEN $RUN $COND COMPLETE"
