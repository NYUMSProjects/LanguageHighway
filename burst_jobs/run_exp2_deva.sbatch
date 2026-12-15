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

# Build temporary ceiling config for hin_Deva on the exact same split
python -c "
import yaml
base = yaml.safe_load(open(\"configs/urd_hin.yaml\"))
cfg = dict(base)
cfg[\"target\"] = \"hin_Deva\"
cfg[\"bridge\"] = \"urd_Latn\"
cfg[\"english\"] = \"eng_Latn\"
with open(\"tmp/ceiling_hin_Deva.yaml\", \"w\") as f:
    yaml.safe_dump(cfg, f)
"

echo "=== Exp 2a: Native Devanagari Hindi ceiling (hin_Deva, all 750 Qs, score) ==="
python -m highway.csicl --config tmp/ceiling_hin_Deva.yaml \
  --conditions zero_shot fewshot_target \
  --out results/urd_hin_deva/ceiling_hin_Deva_Qwen3-8B

echo "=== Exp 2b: urd_Latn -> hin_Deva -> eng_Latn score mode (all 750 Qs, 3 resamples) ==="
python -m highway.csicl --config configs/urd_hin_deva.yaml

echo "=== Exp 2c: urd_Latn -> hin_Deva -> eng_Latn generate mode (limit 100, 1 resample) ==="
python -m highway.csicl --config configs/urd_hin_deva.yaml \
  --mode generate \
  --conditions csicl_bridge_deva_3step csicl_bridge_deva_5step \
  --limit 100 \
  --n-resamples 1 \
  --out results/urd_hin_deva/csicl_generate_limit100_Qwen3-8B
'

echo "EXP 2 (DEVANAGARI BRIDGE) COMPLETE"
