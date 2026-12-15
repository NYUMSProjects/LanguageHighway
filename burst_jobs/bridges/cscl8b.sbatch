#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=70G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=05:00:00
#SBATCH --no-requeue
# CSCL on Qwen3-8B for one pair, direct/bridge/mono arms (as run_cscl_8b.sbatch).
# LR=2e-4 (config default) or LR=2e-5 (teammates' no-forgetting setting; results get a _lr2e-5 suffix).
source "$SLURM_SUBMIT_DIR/burst_jobs/bridges/_common.sh"
export LR="${LR:-2e-4}"
singularity exec --nv "$IMAGE" bash -c '
set -euo pipefail
cd "$PROJECT"; export PATH="$PROJECT/venv/bin:$PATH"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cfg=configs/$RUN.yaml; suffix=""
if [ "$LR" != "2e-4" ]; then
  cfg=tmp/${RUN}_lr$LR.yaml; suffix=_lr$LR
  python -c "import yaml,sys; c=yaml.safe_load(open(\"configs/$RUN.yaml\")); c[\"cscl\"][\"lr\"]=float(\"$LR\"); yaml.safe_dump(c, open(\"$cfg\",\"w\"), sort_keys=False)"
fi
for arm in direct bridge mono; do
  echo "=== $RUN: CSCL 8B lr $LR arm $arm ==="
  python -m highway.cscl --config $cfg --model Qwen/Qwen3-8B --arm $arm \
    --eval-conditions zero_shot fewshot_target csicl_direct csicl_bridge \
    --out results/$RUN/cscl_${arm}_Qwen3-8B$suffix
done
'
echo "CSCL8B $RUN lr $LR COMPLETE"
