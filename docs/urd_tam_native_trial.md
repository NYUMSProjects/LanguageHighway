# Urdu → Tamil (native script) → English: CSICL trial run

A 50-question trial of CSICL with **Tamil in native Tamil script** (`tam_Taml`) as the bridge
language, run on NYU Torch on 2026-12-12. It checks that the pipeline works end to end with
Tamil and gives a first look at the numbers. **It is too small to compare conditions.** See
[Caveats](#caveats).

## Setup

| | |
|---|---|
| Config | [`configs/urd_tam.yaml`](../configs/urd_tam.yaml) |
| Target / bridge / English | `urd_Latn` (romanized Urdu) / `tam_Taml` (**Tamil script**) / `eng_Latn` |
| Model | Qwen/Qwen3-8B, score mode (log-probs of A/B/C/D after "The answer is") |
| Questions | first 50 of the 750-question test set (`--limit 50`), split seed 0 |
| Shots / resamples | 5 demonstrations, 3 demo resamples per ramp condition (seeds 42, 43, 44) |
| Hardware / software | 1× NVIDIA L40S (`l40s_public`), torch 2.15.0+cu132, transformers 5.27.1 |
| Slurm job | 26409201 (output in `results/urd_tam/csicl_score_Qwen3-8B/` on Torch) |

The bridge ramp is: Urdu → Urdu+Tamil 50% → Tamil → Tamil+English 50% → English. Urdu and
English are in Latin letters, so **the ramp changes script mid-way**. With the Hindi bridge
(`hin_Latn`), every step is in Latin letters.

Belebele has no romanized Tamil, so `tam_Taml` was the only Tamil available from the dataset
itself. A romanized variant is now derived by rule; see
[`configs/urd_tamlatn.yaml`](../configs/urd_tamlatn.yaml) and
[`highway/romanize.py`](../highway/romanize.py).

## Results (50 questions)

| Condition | Uses Tamil? | Accuracy | 95% CI | By resample (r0 / r1 / r2) | Mean prompt tokens |
|---|---|---|---|---|---|
| zero_shot | no | 58.0% | not in log excerpt | n/a | not in log excerpt |
| fewshot_target | no | 55.3% | not in log excerpt | not in log excerpt | not in log excerpt |
| csicl_direct | no | 52.7% | 40.0–65.3% | 52 / 54 / 52% | 7,060 |
| **csicl_bridge** | **yes** | **51.3%** | **38.0–64.7%** | **52 / 52 / 50%** | **13,408** |

zero_shot and fewshot_target accuracies come from the paired gains below (gain + 52.7%); the
top of the summary was not captured. `unparsed_rate` was 0 for every condition shown, as score
mode always yields a letter.

**Paired gains vs csicl_direct** (same 50 questions, bootstrap 95% CI, 2,000 resamples):

| Comparison | Gain | 95% CI |
|---|---|---|
| zero_shot − csicl_direct | +5.3 pts | −4.0 to +14.7 |
| fewshot_target − csicl_direct | +2.7 pts | −2.7 to +8.7 |
| csicl_bridge − csicl_direct | **−1.3 pts** | −10.7 to +8.0 |

## What it shows

- **The pipeline works with Tamil.** Data loading, Urdu–Tamil–English mixing, Qwen3-8B on the
  GPU and scoring all ran without errors.
- **The Tamil bridge scores slightly below direct (−1.3 pts), but within noise.** Every CI
  above includes zero, so no condition is separable from another at n = 50.
- **Tamil script nearly doubles the prompt** (13.4k vs 7.1k tokens), because Tamil script splits
  into many more tokens than Latin text. This makes the bridge condition about twice as slow, and
  the model reads much more text per demonstration. That is a confound when interpreting the
  bridge result.
- zero_shot at 58.0% here vs 50.7% on the full 750-question Hindi run reflects which 50
  questions come first, not a real difference.

## Caveats

1. **n = 50.** CIs are about ±13 points; differences of 1 to 3 points cannot be detected.
   Use the full 750-question run for any claim.
2. **Script and relatedness are confounded.** Tamil differs from the Hindi bridge both in
   relatedness to Urdu (Dravidian vs Indo-Aryan) and in script (Tamil vs Latin). The
   romanized-Tamil run (`urd_tamlatn`) separates the two.
3. **Score mode** pre-fills "The answer is", so the model never writes its own translation. It
   measures whether ramp demonstrations help as context, not the full CSICL protocol (as with
   the Hindi results, where bridge and direct tied: 53.0% vs 52.8%).
4. **Not directly comparable to the Hindi full-set numbers** (750 questions, run on Burst). To
   compare Hindi vs Tamil bridges, filter the Hindi `predictions.jsonl` to the same 50 `idx`
   values and compare question by question.

## Code changes needed to run Tamil

- **Row alignment** ([`highway/data.py`](../highway/data.py)): Belebele's `tam_Taml` file is
  in a different row order from `urd_Latn` and `hin_Latn` from row 386 on (same 900 questions
  and same gold answers, reordered). The loader now matches questions by (passage link, question
  number) instead of row position. Items keep the Urdu row index, so the test set and earlier
  Urdu–Hindi results are unchanged. The first two submissions (jobs 26388717, 26401832) failed
  on this before the fix.
- **KV-cache crop** ([`highway/backends.py`](../highway/backends.py)): transformers 5.27
  rejects `cache.crop(<positive length>)`. The backend now crops with a negative count (tokens
  to remove), which works on both 5.4 and 5.27.
- **Language name**: `tam_Taml` → "Tamil" added to `LANG_NAMES`.

## Reproduce

On Torch, from the repo root:

```bash
source /scratch/$USER/lh-env/bin/activate
export HF_HOME=/scratch/$USER/hf_cache
sbatch --account=torch_pr_932_general --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:00:00 \
  --job-name=lh-urdtam --output=results/slurm-%j.out \
  --wrap "python -m highway.csicl --config configs/urd_tam.yaml --limit 50"
```

Drop `--limit 50` and raise `--time` for the full run. It resumes from the existing
`predictions.jsonl`, so the 50 questions above are not redone.
