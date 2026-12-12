#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=70G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=03:00:00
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

# Build temporary ceiling configs sharing the exact same 3-language intersection & split seed
python -c "
import yaml
base = yaml.safe_load(open(\"configs/urd_hin.yaml\"))
for lang, bridge in [(\"hin_Latn\", \"urd_Latn\"), (\"eng_Latn\", \"hin_Latn\")]:
    cfg = dict(base)
    cfg[\"target\"] = lang
    cfg[\"bridge\"] = bridge
    cfg[\"english\"] = \"eng_Latn\"
    with open(f\"tmp/ceiling_{lang}.yaml\", \"w\") as f:
        yaml.safe_dump(cfg, f)
"

echo "=== 1. Hindi (hin_Latn) ceiling (all 750 Qs, score) ==="
python -m highway.csicl --config tmp/ceiling_hin_Latn.yaml \
  --conditions zero_shot fewshot_target \
  --out results/urd_hin/ceiling_hin_Latn_Qwen3-8B

echo "=== 2. English (eng_Latn) ceiling (all 750 Qs, score) ==="
python -m highway.csicl --config tmp/ceiling_eng_Latn.yaml \
  --conditions zero_shot fewshot_target \
  --out results/urd_hin/ceiling_eng_Latn_Qwen3-8B

echo "=== 3. Real CSICL generate mode (urd_Latn, limit 100, 1 resample) ==="
python -m highway.csicl --config configs/urd_hin.yaml \
  --mode generate \
  --conditions zero_shot csicl_direct csicl_bridge \
  --limit 100 \
  --n-resamples 1 \
  --out results/urd_hin/csicl_generate_limit100_Qwen3-8B
'

echo "CEILINGS AND GENERATE JOB COMPLETE"
