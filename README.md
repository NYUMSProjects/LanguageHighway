# LanguageHighway

Does stopping at a related, better-supported **bridge language** help code-switching carry a
low-resource South Asian language to English? Target **Urdu**, romanized (`urd_Latn`), on
Belebele, with three bridges: **Hindi** (`hin_Latn`, close to Urdu; `configs/urd_hin.yaml`),
**Bengali** romanized (`ben_Latn`, farther; `configs/urd_ben.yaml`) and **Bengali** in its own
script (`ben_Beng`; `configs/urd_ben_beng.yaml`), which changes only the bridge's script. The
configs differ only in the bridge, so all bridges are scored on the same questions with the same
demonstrations.

Two pipelines share one data split, one code-switching mixer and one evaluation:

| | CSICL (main) | CSCL (stretch, toy scale) |
|---|---|---|
| What | Prompting: demonstrations translate a question gradually | LoRA continual training on code-switched text, then evaluation |
| Baseline | target → English (original CSICL) | target ↔ English curriculum (original CSCL) |
| Bridge version | target → target+bridge → bridge → bridge+English → English | target ↔ bridge and bridge ↔ English mixing |
| Entry point | `python -m highway.csicl` | `python -m highway.cscl` |

## Setup

Python 3.10+ with `torch`, `transformers` (5.x), `datasets`, `peft`, `pyyaml`, `numpy`, `pytest`:

```bash
pip install torch transformers datasets peft pyyaml numpy pytest
```

Belebele (`facebook/belebele`) and the models download from Hugging Face on first use.

## Run CSICL

```bash
# full run with the configured model (Qwen3-8B), all 750 test questions, 3 resamples
python -m highway.csicl --config configs/urd_hin.yaml

# the paper's protocol: the model writes its own gradual translation, then "The answer is X"
python -m highway.csicl --config configs/urd_hin.yaml --mode generate
```

Useful flags: `--conditions csicl_direct csicl_bridge`, `--n-shots`, `--out`. A run resumes if
`predictions.jsonl` already exists in its output folder.

**Two answer modes.** `score` pre-fills "The answer is" and compares the log-probabilities of
A/B/C/D. It is fast and never fails to parse, but the model never writes its own translation, so
it measures whether ramp demonstrations help as context, not the full CSICL protocol. `generate`
is the protocol from the paper (greedy decoding, answer parsed from the text); it is slow on a
laptop and needs a strong model to follow the format.

## Run CSCL

```bash
# arms in the config: direct (target<->English), bridge (target<->Hindi, Hindi<->English), mono (control)
python -m highway.cscl --config configs/urd_hin.yaml --arm direct
```

Compare each arm with the untrained model: `python -m highway.csicl --config configs/urd_hin.yaml
--model Qwen/Qwen3-0.6B --conditions zero_shot`. Training uses only Belebele passages in the
`cscl-train` part of the split, never test or demo passages.

**More training text.** 60 Belebele passages are too few: at 60k tokens per phase each is seen
about 5-10 times per phase. `highway/extra_corpus.py` builds an n-way parallel corpus from IN22
(IndicTrans2's benchmark, CC-BY-4.0, gated on Hugging Face: request access first), drops sentences
that share a word 8-gram with any Belebele item, and romanizes Urdu, Hindi and Bengali with a
Belebele word lexicon (demo-pool and CSCL-train passages only) plus IndicXlit (`pip install
ctranslate2`). Evaluation stays on the Belebele test set.

```bash
python -m highway.extra_corpus check-romanizer          # spelling vs Belebele's own romanization
python -m highway.extra_corpus build --out data/extra/in22.jsonl
python -m highway.cscl --config configs/urd_hin.yaml --arm bridge \
  --extra-corpus data/extra/in22.jsonl --lr 5e-5 --lr-schedule linear --out results/urd_hin/cscl_bridge_in22
```

`train_meta.json` records how many documents each passage produced per phase.

## Run on the HPC (Torch)

Real runs (Qwen3-8B, the full test set, CSCL beyond toy size) belong on a GPU. On CUDA the
backend uses bf16 and fused attention automatically; nothing in the config changes. From the repo
root on a Torch login node, with your Python environment active (Slurm passes it to the job):

```bash
export HF_HOME=/scratch/$USER/hf_cache   # models and Belebele download here, not to $HOME
mkdir -p results                         # git-ignored, so a fresh clone lacks it; Slurm needs it for logs

# 1. correctness check on the GPU node (cached-prefix scoring == plain forward pass)
sbatch --account=<ACCOUNT> --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=00:20:00 \
  --job-name=lh-test --output=results/slurm-%j.out --wrap "python -m pytest tests -q"

# 2. time a short CSICL run before the full one
sbatch --account=<ACCOUNT> --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:00:00 \
  --job-name=lh-csicl --output=results/slurm-%j.out \
  --wrap "python -m highway.csicl --config configs/urd_hin.yaml --limit 50"

# 3. full CSICL run (score mode): 750 questions x (1 zero-shot + 3 conditions x 3 resamples)
sbatch --account=<ACCOUNT> --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=06:00:00 \
  --job-name=lh-csicl --output=results/slurm-%j.out \
  --wrap "python -m highway.csicl --config configs/urd_hin.yaml"

# 4. CSCL arms, one job each, each evaluated on all four CSICL conditions
for arm in direct bridge mono; do
  sbatch --account=<ACCOUNT> --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=04:00:00 \
    --job-name=lh-cscl-$arm --output=results/slurm-%j.out \
    --wrap "python -m highway.cscl --config configs/urd_hin.yaml --arm $arm --eval-conditions zero_shot fewshot_target csicl_direct csicl_bridge"
done
```

Notes: a stopped CSICL job resumes from its `predictions.jsonl` if resubmitted with the same
`--out`. Torch cancels jobs that leave the GPU idle, so do CPU-only work elsewhere. `generate` mode
runs one question at a time through Hugging Face `generate` (the laptop needed 85-190 s per
question even with a 0.6B model), so time it with `--limit` before a full run.

## Outputs

Each run writes to `results/<run_name>/<run>/`:

- `config.json`: the resolved config
- `predictions.jsonl`: one line per (condition, resample, question): prediction, gold, letter log-probs or generation, prompt length
- `summary.json`: accuracy with 95% bootstrap CI per condition, accuracy per resample, and the paired gain of every condition over `csicl_direct` on the same questions
- `prompt_<condition>_r<k>.txt`: the full first prompt of each condition and resample, for reading
- CSCL runs add `train_meta.json`, `train_log.jsonl`, `corpus_sample.txt` and `adapter/` (LoRA weights)

`results/` is git-ignored: outputs stay on the machine that produced them.

## Another language pair

Copy `configs/urd_hin.yaml` and change `run_name`, `target` and `bridge` to any Belebele variant
codes (romanized: `hin_Latn`, `urd_Latn`, `ben_Latn`, `npi_Latn`, `sin_Latn`; native script, e.g.
`ben_Beng`). Ramps and arms name
languages by role (`target`, `bridge`, `english`), so they need no edits; instructions and step labels
take the language's name from `LANG_NAMES` in `highway/data.py`, and a code missing there stops the
run. Keep `split` and the seeds
unchanged to stay comparable with the other pairs. Variants are matched by question, not by row:
`ben_Latn` and `asm_Beng` list the same 900 questions in a different order, and `Item.idx` follows
English's order.

Candidate targets for the Bengali bridge: `configs/ory_ben_beng.yaml` (Odia, `ory_Orya`) and
`configs/asm_ben_beng.yaml` (Assamese, `asm_Beng`, same script as Bengali). Belebele has them in
native script only, so the bridge is `ben_Beng`. Screen them first on the conditions that do not use
the bridge: `python -m highway.csicl --config configs/ory_ben_beng.yaml --conditions zero_shot fewshot_target`.

To compare two runs question by question (e.g. Hindi vs Bengali bridge):
`python -m highway.metrics <run folder> <run folder> --baseline urd_hin:csicl_bridge`.

## Layout

```
configs/urd_hin.yaml   split, CSICL conditions, CSCL arms (bridge Hindi)
configs/urd_ben.yaml   the same, bridge Bengali (romanized)
configs/urd_ben_beng.yaml the same, bridge Bengali (Bengali script)
configs/ory_ben_beng.yaml, asm_ben_beng.yaml  candidate targets Odia, Assamese; bridge Bengali (script)
highway/data.py        Belebele loading, alignment checks, passage-level split, demo sampling
highway/mixing.py      rule-based code-switching and ramps
highway/backends.py    Hugging Face backend: cached demo prefix, letter scoring, generation
highway/csicl.py       prompting pipeline (entry point)
highway/cscl.py        training pipeline (entry point)
highway/extra_corpus.py extra CSCL text: IN22, overlap filter, romanization (entry point)
highway/metrics.py     accuracy, paired gains, bootstrap CIs, cross-run comparison
tests/test_pipeline.py split, mixer, cache, bridge comparability, LR schedule, extra corpus
```

Tests: `python -m pytest tests -q` (add `-k "not cached"` to skip the one that loads a model).
