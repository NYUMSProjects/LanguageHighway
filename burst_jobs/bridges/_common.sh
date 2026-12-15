# sourced by the bridge jobs: environment shared with teammates' burst_jobs/*.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PROJECT="$PWD"
export HF_HOME="/scratch/$USER/hf_cache"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TMPDIR="$PROJECT/tmp"
mkdir -p "$PROJECT/tmp" "$PROJECT/results"
test -f "$PROJECT/PREPARED" || { echo "Missing PREPARED marker; run prep_bridges.sbatch first"; exit 1; }
: "${RUN:?set RUN to a config name, e.g. sin_hin}"
IMAGE=/share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif
