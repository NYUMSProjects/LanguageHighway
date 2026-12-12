#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=01:00:00
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export PROJECT="$PWD"
umask 077
mkdir -p bootstrap cache tmp logs results
export PIP_CACHE_DIR="$PROJECT/cache/pip"
export UV_CACHE_DIR="$PROJECT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$PROJECT/python"
export UV_PYTHON_BIN_DIR="$PROJECT/bin"
export HF_HOME="/scratch/$USER/hf_cache"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TMPDIR="$PROJECT/tmp"

if [ ! -x "$PROJECT/bootstrap/bin/uv" ]; then
  python3 -m pip install --target "$PROJECT/bootstrap" uv==0.13.1
fi

singularity exec /share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif bash -c '
set -euo pipefail
cd "$PROJECT"
uv="$PROJECT/bootstrap/bin/uv"
"$uv" python install 3.12
"$uv" venv --python 3.12 "$PROJECT/venv"
"$uv" pip install --python "$PROJECT/venv/bin/python" --torch-backend=cu129 \
  torch transformers datasets peft pyyaml numpy pytest accelerate

"$PROJECT/venv/bin/python" -c "
import torch, transformers, datasets, peft
print(\"torch:\", torch.__version__, \"cuda:\", torch.version.cuda)
print(\"transformers:\", transformers.__version__)
print(\"peft:\", peft.__version__)

from datasets import load_dataset
for cfg in [\"urd_Latn\", \"hin_Latn\", \"eng_Latn\"]:
    ds = load_dataset(\"facebook/belebele\", cfg, split=\"test\")
    print(\"Loaded Belebele\", cfg, len(ds))

from huggingface_hub import snapshot_download
for repo in [\"Qwen/Qwen3-8B\", \"Qwen/Qwen3-0.6B\"]:
    p = snapshot_download(repo)
    print(\"Downloaded\", repo, \"->\", p)
"
'

date -Is > "$PROJECT/PREPARED"
echo "PREP COMPLETE"
