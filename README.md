# Language-Highway: Can a Language Bridge?

Large language models read English far better than Urdu typed in Latin letters. One fix is to show the
model examples that slide gradually from the weak language into English (code-switching in-context
learning, or CSICL). We asked whether that slide works better with a stop on the way, at a related
language the model already reads well. So instead of Urdu → English, the examples go
Urdu → Hindi → English.

**It doesn't. Across 13 target and bridge pairs, no bridge clearly beat going straight to English.** 12 of
the 13 scored lower, and for 7 of those the 95% interval doesn't go above zero. Plain examples in the target language, with no translation at all, beat both
ramps on 5 of our 6 targets and used about a third of the prompt.

![Accuracy of the bridge ramp minus the direct ramp for 13 language pairs. Only Urdu via romanized Hindi is above zero, by 0.2 points, and its interval includes zero.](figures/results_bridge_vs_direct.png)

*Qwen3-8B on the same 750 Belebele questions, 3 sets of examples, paired 95% bootstrap intervals. Wine
marks pairs whose interval doesn't go above zero. The open dot has no interval.*

## What we found

### 1. The script matters more than the language

Qwen3-8B reads Urdu, Bengali, Hindi and Malayalam about equally well in their own scripts (78 to 80%).
Type the same questions in Latin letters and the four fall apart, to between 41% and 70%. Hindi loses
only 8 points. Malayalam loses 38.

![Few-shot accuracy in romanized text and in each language's own script. The gap is 38 points for Malayalam, 32 for Bengali, 25 for Urdu and 8 for Hindi.](figures/results_script_gap.png)

*Belebele has no romanized Malayalam or Tamil, so we made both with a rule-based romanizer
([`highway/romanize.py`](highway/romanize.py)). The Malayalam gap may partly come from that.*

This strength doesn't carry over through a bridge. Bengali in its own script is 32 points easier for the
model than romanized Bengali, yet both lower Urdu accuracy by nearly the same amount (1.7 and 1.5 points).

### 2. Asking the model to write the ramp exposes a different failure

In our main runs the model only picks a letter. We also let it write out every translation step before
answering, on the first 100 questions. For Sinhala and romanized Malayalam it often gets stuck repeating
itself and never reaches an answer. Malayalam in its own script doesn't have this problem: the direct ramp
finished all 100 answers and got 76 right.

![Correct, wrong and unfinished answers out of 100 when the model writes its own translation steps. Up to 28 of 100 Sinhala and Malayalam answers never finish.](figures/results_generate.png)

*One set of examples and 100 questions, so each bar is uncertain by about 10 points. Unfinished answers
count as wrong.*

### 3. Fine-tuning helps Urdu, but the code-switching isn't why

We also trained small LoRA adapters on code-switched text (code-switching curriculum learning, or CSCL).
At a learning rate of 2e-4 almost every version got worse. At 2e-5 Urdu gained 1.5 to 3 points, but a control
trained on plain text with no code-switching gained just as much. The bridge version came last, or tied
for last, in all seven pairs.

![Change in few-shot accuracy after fine-tuning, for seven pairs, three training texts and two learning rates.](figures/results_cscl.png)

*One training seed per dot, on 60 passages, so gaps of a point or two are within noise. Scored with the
few-shot prompt. Languages are romanized unless marked.*

<details>
<summary><b>All 13 pairs in numbers</b></summary>

<br>

Accuracy (%) of Qwen3-8B in `score` mode on 750 questions. Δ is bridge minus direct, in points.

| Target | Bridge | Zero-shot | Few-shot | Direct ramp | Bridge ramp | Δ [95% CI] | Bridge prompt (tokens) |
|---|---|---:|---:|---:|---:|---:|---:|
| `urd_Latn` | `hin_Latn` | 51.1 | **54.9** | 52.9 | 53.1 | +0.2 [−0.9, +1.4] | 7,473 |
| `urd_Latn` | `ben_Latn` | 51.1 | **54.9** | 52.9 | 51.4 | −1.5 [−2.7, −0.2] | 7,588 |
| `urd_Latn` | `hin_Deva` | 50.7 | **54.9** | 52.8 | 51.2 | −1.6 [−2.9, −0.2] | 11,064 |
| `urd_Latn` | `ben_Beng` | 50.7 | **54.9** | 52.8 | 51.1 | −1.7 [−3.4, −0.2] | 11,891 |
| `urd_Latn` | `tam_Latn` † | 51.1 | **54.9** | 52.9 | 50.7 | −2.2 [−3.7, −0.8] | 8,157 |
| `urd_Latn` | `tam_Taml` | 51.2 | **54.9** | 52.9 | 49.8 | −3.1 [−5.0, −1.2] | 13,388 |
| `urd_Arab` | `ben_Beng` | 77.2 | **79.5** | 76.5 | 75.8 | −0.7 (no interval) | 12,994 |
| `urd_Arab` | `hin_Deva` | 77.2 | **79.5** | 76.5 | 75.6 | −0.8 [−1.7, 0.0] | 12,100 |
| `asm_Beng` | `ben_Beng` | 69.1 | **70.9** | 68.5 | 67.4 | −1.1 [−2.1, −0.0] | 15,665 |
| `sin_Latn` | `hin_Latn` | 37.2 | 38.3 | **38.7** | 38.0 | −0.8 [−2.1, +0.6] | 7,741 |
| `sin_Latn` | `tam_Latn` † | 37.2 | 38.3 | **38.7** | 37.8 | −0.9 [−2.2, +0.3] | 8,403 |
| `mal_Mlym` | `tam_Taml` | 78.1 | **78.9** | 76.9 | 76.5 | −0.4 [−1.2, +0.4] | 19,274 |
| `mal_Latn` † | `tam_Latn` † | 39.3 | **41.0** | 39.6 | 39.1 | −0.5 [−1.7, +0.7] | 8,484 |

† Romanized by us from the native script. The Urdu columns differ by up to 0.5 points between rows because
the runs used different GPU types.

The fine-tuning and generation tables are in
[`docs/bridges_all_results_qwen3.tex`](docs/bridges_all_results_qwen3.tex).

</details>

**What these results can't tell you.** They come from one model family and one benchmark. A bridge in another
script also makes the prompt much longer, so the two effects can't be separated here. And in `score` mode the
model never writes a translation, which is less than the full CSICL protocol.

## How it works

Every run uses the same Belebele questions, split by passage so that no passage appears in both the examples
and the test. One mixer and one evaluation serve both pipelines.

![Pipeline: Belebele is split into a demonstration pool, a training split and a 750-question test set, which feed the prompting and fine-tuning branches.](figures/pipeline_diagram.jpg)

| | CSICL (main) | CSCL (small scale) |
|---|---|---|
| What | Prompting: five examples move from the target language to English in steps | LoRA training on code-switched text, then the same test |
| Direct version | target → English (original CSICL) | target ↔ English (original CSCL) |
| Bridge version | target → target+bridge → bridge → bridge+English → English | target ↔ bridge and bridge ↔ English |
| Control | few-shot examples in the target language | `mono`: the same passages, not mixed |
| Run with | `python -m highway.csicl` | `python -m highway.cscl` |

<details>
<summary><b>How the code-switched text is made</b></summary>

<br>

The mixer cuts parallel sentences into short chunks and swaps a growing share of them. It follows word order
from left to right, so where two languages order words differently a chunk can repeat or go missing (step 4 below).

![The mixer swaps chunks of an Urdu question into Hindi and then English over five steps.](figures/mixer_diagram.jpg)

</details>

<details>
<summary><b>Two ways to read an answer: <code>score</code> and <code>generate</code></b></summary>

<br>

`score` pre-fills "The answer is" and compares the probabilities of A, B, C and D. It is fast and always gives
an answer, so all 750-question results use it. `generate` is the protocol from the CSICL paper: the model
writes its own gradual translation and then answers. It is slow, so we ran it on 100 questions.

![Score mode compares letter probabilities in one pass, while generate mode writes five translation steps and then parses the answer.](figures/answering_diagram.jpg)

</details>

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

Useful flags: `--conditions csicl_direct csicl_bridge`, `--n-shots`, `--limit`, `--out`. A run resumes if
`predictions.jsonl` already exists in its output folder, and is skipped if `summary.json` does.

`generate` is slow on a laptop and needs a strong model to follow the format.

## Run CSCL

```bash
# arms in the config: direct (target<->English), bridge (target<->Hindi, Hindi<->English), mono (control)
# the rate that helped in our runs; the configs still hold the first setting, 2e-4
python -m highway.cscl --config configs/urd_hin.yaml --arm direct --model Qwen/Qwen3-8B --lr 2e-5
```

By default this tests zero-shot only; add `--eval-conditions zero_shot fewshot_target csicl_direct csicl_bridge`
for all four. The untrained model to compare with is the CSICL run above. Training uses only Belebele passages in the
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

## Run on an HPC cluster (Slurm)

<details>
<summary><b>Job commands</b></summary>

<br>

Real runs (Qwen3-8B, the full test set, CSCL beyond toy size) belong on a GPU. On CUDA the
backend uses bf16 and fused attention automatically; nothing in the config changes. From the repo
root on a login node, with your Python environment active (Slurm passes it to the job):

```bash
export HF_HOME=/scratch/$USER/hf_cache   # models and Belebele download here, not to $HOME
mkdir -p results                         # git-ignored, so a fresh clone lacks it; Slurm needs it for logs

# 1. correctness check on the GPU node (cached-prefix scoring == plain forward pass)
sbatch --account=<ACCOUNT> --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=00:20:00 \
  --job-name=lh-test --output=results/slurm-%j.out --wrap "python -m pytest tests -q"

# 2. time a short CSICL run before the full one (its own folder, or step 3 sees it as finished and skips)
sbatch --account=<ACCOUNT> --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:00:00 \
  --job-name=lh-csicl --output=results/slurm-%j.out \
  --wrap "python -m highway.csicl --config configs/urd_hin.yaml --limit 50 --out results/urd_hin/timing"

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
`--out`. Our cluster cancels jobs that leave the GPU idle, so do CPU-only work elsewhere. `generate` mode
runs one question at a time through Hugging Face `generate` (the laptop needed 85-190 s per
question even with a 0.6B model), so time it with `--limit` before a full run. The job scripts we used are
in `burst_jobs/`.

</details>

## Outputs

Each run writes to `results/<run_name>/<run>/`:

- `config.json`: the resolved config
- `predictions.jsonl`: one line per (condition, resample, question): prediction, gold, letter log-probs or generation, prompt length
- `summary.json`: accuracy with 95% bootstrap CI per condition, accuracy per resample, and the paired gain of every condition over `csicl_direct` on the same questions
- `prompt_<condition>_r<k>.txt`: the full first prompt of each condition and resample, for reading
- CSCL runs add `train_meta.json`, `train_log.jsonl`, `corpus_sample.txt` and `adapter/` (LoRA weights)

`results/` is git-ignored: outputs stay on the machine that produced them.

## Language pairs

| Target | Bridges (config) |
|---|---|
| Urdu, romanized (`urd_Latn`) | Hindi (`urd_hin`, `urd_hin_deva`), Bengali (`urd_ben`, `urd_ben_beng`), Tamil (`urd_tamlatn`, `urd_tam`) |
| Urdu, own script (`urd_Arab`) | Hindi (`urd_arab_hin_deva`), Bengali (config written by `burst_jobs/submit_native_grid.sh`) |
| Sinhala, romanized (`sin_Latn`) | Hindi (`sin_hin`), Tamil (`sin_tamlatn`) |
| Malayalam (`mal_Latn`, `mal_Mlym`) | Tamil (`mal_tamlatn`, `mal_tam`) |
| Assamese (`asm_Beng`) | Bengali (`asm_ben_beng`) |
| Odia (`ory_Orya`) | Bengali (`ory_ben_beng`), tested without the bridge only |

`urd_hin_3step` repeats Urdu via Hindi with 2 and 3 steps instead of 5.

To add a pair, copy `configs/urd_hin.yaml` and change `run_name`, `target` and `bridge` to any Belebele
variant codes. Ramps and arms name languages by role (`target`, `bridge`, `english`), so they need no edits.
The language's name comes from `LANG_NAMES` in `highway/data.py`, and a code missing there stops the run.
Keep `split` and the seeds unchanged to stay comparable with the other pairs. Variants are matched by
question, so a variant that lists the 900 questions in another order still lines up.

To compare two runs question by question (e.g. Hindi vs Bengali bridge):
`python -m highway.metrics <run folder> <run folder> --baseline urd_hin:csicl_bridge`.

## Layout

```
configs/                 one file per pair: split, CSICL conditions, CSCL arms
highway/data.py          Belebele loading, alignment checks, passage-level split, demo sampling
highway/mixing.py        rule-based code-switching and ramps
highway/romanize.py      rule-based romanized Tamil and Malayalam
highway/backends.py      Hugging Face backend: cached demo prefix, letter scoring, generation
highway/csicl.py         prompting pipeline (entry point)
highway/cscl.py          training pipeline (entry point)
highway/extra_corpus.py  extra CSCL text: IN22, overlap filter, romanization (entry point)
highway/metrics.py       accuracy, paired gains, bootstrap CIs, cross-run comparison
burst_jobs/              Slurm scripts for the runs above
docs/                    full result tables
figures/                 diagrams and charts on this page
tests/test_pipeline.py   split, mixer, cache, bridge comparability, LR schedule, romanizers
```

Tests: `python -m pytest tests -q` (add `-k "not cached"` to skip the one that loads a model).
`test_all_configs_differ_from_hindi_only_in_languages` fails at the moment, because `urd_hin_3step`,
`urd_hin_deva` and `urd_arab_hin_deva` define different ramps on purpose.

## Built on

- CSICL: [Yoo et al., 2025](https://arxiv.org/abs/2510.05678)
- CSCL: [Yoo et al., 2025](https://arxiv.org/abs/2411.02460)
- Belebele: [Bandarkar et al., 2024](https://arxiv.org/abs/2308.16884)
- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) and [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
