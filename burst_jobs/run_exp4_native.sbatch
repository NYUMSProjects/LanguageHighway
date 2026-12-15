#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=70G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=02:30:00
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

echo "=== Exp 4a: Native urd_Arab -> hin_Deva -> eng_Latn score mode (all 750 Qs, 3 resamples) ==="
python -m highway.csicl --config configs/urd_arab_hin_deva.yaml

echo "=== Exp 4b: Native urd_Arab -> hin_Deva -> eng_Latn generate mode (limit 100, 1 resample) ==="
python -m highway.csicl --config configs/urd_arab_hin_deva.yaml \
  --mode generate \
  --conditions zero_shot csicl_direct csicl_bridge \
  --limit 100 \
  --n-resamples 1 \
  --out results/urd_arab_hin_deva/csicl_generate_limit100_Qwen3-8B
'

echo "EXP 4 (NATIVE URD_ARAB -> HIN_DEVA) COMPLETE"
