# LanguageHighway — Project Status Report

**Date:** 2026-12-11  
**Compute:** NYU Burst (`slurm-cloud`, account `ds_ga_1006_001-2026fa`, A100-SXM4-40GB `c12m85-a100-1`)  
**First language pair:** Target **Urdu (`urd_Latn`)** → Bridge **Hindi (`hin_Latn`)** → **English (`eng_Latn`)** on Belebele (750 test questions)

---

## 1. Completed Milestones

- **Cluster & environment setup (`72650`, `COMPLETED` `0:0`, 7m 40s):**
  - Built Python 3.12 virtualenv (`torch` cu129, `transformers`, `datasets`, `peft`, `accelerate`, `pytest`) under `/scratch/sp9019/LanguageHighway/venv` inside `/share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif`.
  - Pre-cached Belebele (`urd_Latn`, `hin_Latn`, `eng_Latn`), `Qwen/Qwen3-8B`, and `Qwen/Qwen3-0.6B` in `/scratch/sp9019/hf_cache`.
- **Code fixes applied:**
  - `highway/backends.py`: Updated `_reset_cache()` to pass a negative delta to `DynamicCache.crop()` for `transformers` 5.x compatibility (verified by `pytest`: 5/5 passing on A100).
  - `highway/cscl.py`: Switched CUDA training dtype to `torch.bfloat16` (so `Qwen3-8B` LoRA fits on 40 GB A100) and added `--model` CLI override.
  - `NYU-burst-OOD-connect-for-agents/burst_cli.py`: Fixed `sessions()` HTML parsing for Burst OOD's `<turbo-stream><template>` wrapper (22/22 unit tests passing).
- **Completed GPU experiments (all `COMPLETED` `0:0`):**
  - **`73310`** (14m 19s): Full CSICL (`Qwen/Qwen3-8B`, `score` mode, 750 Qs × 3 resamples).
  - **`73311`** (41m 42s): Full CSCL (`Qwen/Qwen3-0.6B`, base + `direct` / `bridge` / `mono` arms).
  - **`73329`** (50m 36s): Full CSCL (`Qwen/Qwen3-8B`, `direct` / `bridge` / `mono` arms in `bfloat16`).

---

## 2. Current Results Summary (`score` mode, 750 test Qs)

Full tables and 95% bootstrap CIs are in `results/urd_hin/RESULTS.md`.

| Model / Arm | `zero_shot` | `fewshot_target` | `csicl_direct` | `csicl_bridge` |
|---|---:|---:|---:|---:|
| **Base `Qwen3-8B` (CSICL)** | **50.67%** | **54.89%** | **52.84%** | **52.98%** |
| `Qwen3-8B` + CSCL `direct` | 43.87% | 46.31% | 44.80% | 44.71% |
| `Qwen3-8B` + CSCL `bridge` | 46.40% | 48.71% | 49.24% | 48.27% |
| `Qwen3-8B` + CSCL `mono` | 48.27% | 50.67% | 48.93% | 47.91% |
| **Base `Qwen3-0.6B`** | **30.40%** | 28.58% | 26.00% | 25.20% |
| `Qwen3-0.6B` + CSCL `bridge` | 26.80% | **29.38%** | **29.07%** | 28.00% |

### Interpretation
1. **In `score` mode**, `csicl_bridge` (52.98%) and `csicl_direct` (52.84%) are tied (+0.13%, 95% CI [-0.93%, +1.24%]), and both trail `fewshot_target` (54.89%) because `score` mode hard-prefills `"The answer is"` without letting the model generate its own gradual translation.
2. **In CSCL**, raw passage continual training (`lr=2e-4`, 180k tokens) caused QA-format drift below the base model, **but `bridge` consistently outperformed `direct` across all 4 evaluation conditions** (+2.4% to +4.4% on `Qwen3-8B`).
3. **`Qwen3-8B` at ~51% on `urd_Latn`** sits right in the middle between random chance (25%) and typical English Belebele accuracy (~85–90%), leaving ~35 points of headroom for true generative CSICL.

---

## 3. Next / In-Progress Experiment

- **Ceilings + Generative CSICL (`burst_jobs/run_ceilings_and_gen.sbatch`, Burst job `73886`, queued on `c12m85-a100-1`):**
  1. `hin_Latn` (bridge) ceiling on all 750 test Qs (`zero_shot` + `fewshot_target`, `score` mode).
  2. `eng_Latn` (English) ceiling on all 750 test Qs (`zero_shot` + `fewshot_target`, `score` mode).
  3. True generative CSICL (`--mode generate`) on `urd_Latn` (`zero_shot`, `csicl_direct`, `csicl_bridge`, `--limit 100`, 1 resample) so `Qwen3-8B` writes its own step-by-step Urdu → Hindi → English translations.
