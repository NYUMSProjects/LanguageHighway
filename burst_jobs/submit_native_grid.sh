#!/bin/bash
set -euo pipefail

GRID="/scratch/$USER/LanguageHighway-grid"
mkdir -p "$GRID"
tar xzf "/scratch/$USER/LanguageHighway/lh-target-screen.tgz" -C "$GRID"

cd "$GRID"
mkdir -p results tmp
echo "EXTRACTED feat/target-screen (c7906db) to $GRID"

export VENV="/scratch/$USER/LanguageHighway/venv"
export IMG="/share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif"
sb() { sbatch --account=ds_ga_1006_001-2026fa --output=results/slurm-%j.out --parsable "$@"; }

J0=$(sb --partition=n2c48m24 --cpus-per-task=2 --mem=8G --time=00:30:00 --job-name=lh-grid-prep <<'EOF'
#!/bin/bash
set -euo pipefail
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_DISABLE_PROGRESS_BARS=1
singularity exec "$IMG" "$VENV/bin/python" -c '
from datasets import load_dataset
for c in ["ory_Orya", "sin_Sinh", "urd_Arab", "hin_Deva", "ben_Beng", "ben_Latn", "asm_Beng", "urd_Latn", "eng_Latn"]:
    print(c, len(load_dataset("facebook/belebele", c, split="test")))'
EOF
)
echo "prep $J0"

grid() {
  sb --partition=c12m85-a100-1 --gres=gpu:a100:1 --cpus-per-task=8 --mem=70G --time=03:00:00 --no-requeue \
     --job-name="lh-grid-$1" --dependency="afterok:$J0" --export="ALL,T=$1,B1=$2,BS=$3" <<'EOF'
#!/bin/bash
set -euo pipefail
export PROJECT="$PWD" HF_HOME=/scratch/$USER/hf_cache HF_HUB_DISABLE_PROGRESS_BARS=1 TMPDIR="$PWD/tmp"
singularity exec --nv "$IMG" bash -c '
set -euo pipefail; cd "$PROJECT"; export PATH="$VENV/bin:$PATH"
mk() { python -c "import yaml, sys; t, b = sys.argv[1:3]; c = yaml.safe_load(open(\"configs/urd_ben_beng.yaml\")); c.update(run_name=t + \"_\" + b, target=t, bridge=b); yaml.safe_dump(c, open(\"tmp/\" + t + \"_\" + b + \".yaml\", \"w\"))" "$1" "$2"; }
mk "$T" "$B1"; python -m highway.csicl --config "tmp/${T}_${B1}.yaml"
for b in $BS; do mk "$T" "$b"; python -m highway.csicl --config "tmp/${T}_${b}.yaml" --conditions csicl_bridge; done
'
EOF
}

J1=$(grid ory_Orya ben_Beng "hin_Deva")
echo "ory_Orya $J1"
J2=$(grid sin_Sinh hin_Deva "ben_Beng")
echo "sin_Sinh $J2"
J3=$(grid urd_Arab hin_Deva "ben_Beng")
echo "urd_Arab $J3"

J4=$(sb --partition=c12m85-a100-1 --gres=gpu:a100:1 --cpus-per-task=8 --mem=70G --time=02:00:00 --no-requeue \
   --job-name=lh-grid-ceilings --dependency="afterok:$J0" <<'EOF'
#!/bin/bash
set -euo pipefail
export PROJECT="$PWD" HF_HOME=/scratch/$USER/hf_cache HF_HUB_DISABLE_PROGRESS_BARS=1 TMPDIR="$PWD/tmp"
singularity exec --nv "$IMG" bash -c '
set -euo pipefail; cd "$PROJECT"; export PATH="$VENV/bin:$PATH"
for t in hin_Deva ben_Beng ben_Latn asm_Beng; do
  python -c "import yaml, sys; t = sys.argv[1]; c = yaml.safe_load(open(\"configs/urd_ben_beng.yaml\")); c.update(run_name=\"ceiling_\" + t, target=t, bridge=\"urd_Latn\"); yaml.safe_dump(c, open(\"tmp/ceiling_\" + t + \".yaml\", \"w\"))" "$t"
  python -m highway.csicl --config "tmp/ceiling_$t.yaml" --conditions zero_shot fewshot_target
done
python -m highway.csicl --config configs/urd_ben_beng.yaml
python -m pytest tests -q || true
'
EOF
)
echo "ceilings $J4"
