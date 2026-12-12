"""Accuracy, paired gains and bootstrap confidence intervals over a fixed test set.

Every condition is scored on the same test questions, so gains are paired: the
bootstrap resamples questions (not conditions) and recomputes the difference.
When a condition has several demo resamples, a question's score is its mean
correctness over those resamples before bootstrapping.

Comparing runs (e.g. the Hindi and the Bengali bridge, which share every other
condition and the test set):
  python -m highway.metrics results/urd_hin/csicl_score_Qwen3-8B results/urd_ben/csicl_score_Qwen3-8B \
      --baseline urd_hin:csicl_bridge
Conditions are renamed <run_name>:<condition>, or <label>:<condition> for a run
given as label=folder (CSCL eval folders of one pair share a run_name). A
condition that appears in several runs is also checked for agreement: identical
prompts should give identical predictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def per_question(records: list[dict], condition: str) -> dict[int, float]:
    """idx -> mean correctness over demo resamples for one condition."""
    acc: dict[int, list[float]] = {}
    for r in records:
        if r["condition"] == condition:
            acc.setdefault(r["idx"], []).append(float(r["correct"]))
    return {i: float(np.mean(v)) for i, v in acc.items()}


def bootstrap_ci(values: np.ndarray, n_boot: int, seed: int, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def summarize(records: list[dict], conditions: list[str], baseline: str, n_boot: int = 2000, seed: int = 0) -> dict:
    out = {"conditions": {}, "gains_vs_baseline": {}}
    scores = {c: per_question(records, c) for c in conditions}
    for c in conditions:
        recs = [r for r in records if r["condition"] == c]
        if not recs:
            continue
        v = np.array(list(scores[c].values()))
        by_resample: dict[int, list[float]] = {}
        for r in recs:
            by_resample.setdefault(r["resample"], []).append(float(r["correct"]))
        out["conditions"][c] = {
            "n_questions": len(v),
            "n_resamples": len(by_resample),
            "accuracy": float(v.mean()),
            "ci95": bootstrap_ci(v, n_boot, seed),
            "accuracy_by_resample": {k: float(np.mean(x)) for k, x in sorted(by_resample.items())},
            "unparsed_rate": float(np.mean([r["pred"] is None for r in recs])),
            "mean_prompt_tokens": float(np.mean([r["n_prompt_tokens"] for r in recs])),
        }
    if baseline in scores and scores[baseline]:
        for c in conditions:
            if c == baseline or not scores.get(c):
                continue
            shared = sorted(set(scores[c]) & set(scores[baseline]))
            d = np.array([scores[c][i] - scores[baseline][i] for i in shared])
            out["gains_vs_baseline"][f"{c} - {baseline}"] = {
                "n_questions": len(shared),
                "gain": float(d.mean()),
                "ci95": bootstrap_ci(d, n_boot, seed),
            }
    return out


def compare_runs(run_dirs: list[str], baseline: str, n_boot: int = 2000) -> dict:
    """Pool several runs' predictions, with conditions renamed <run_name>:<condition>."""
    records, conditions, preds = [], [], {}
    for spec in run_dirs:   # "folder" or "label=folder"; the label defaults to the run_name
        label, _, folder = spec.rpartition("=")
        d = Path(folder)
        run = label or json.loads((d / "config.json").read_text())["run_name"]
        for line in (d / "predictions.jsonl").read_text().splitlines():
            r = json.loads(line)
            preds.setdefault(r["condition"], {}).setdefault(run, {})[(r["resample"], r["idx"])] = r["pred"]
            r["condition"] = f"{run}:{r['condition']}"
            records.append(r)
            if r["condition"] not in conditions:
                conditions.append(r["condition"])
    out = summarize(records, conditions, baseline=baseline, n_boot=n_boot)
    out["agreement_across_runs"] = {}
    for cond, by_run in preds.items():
        if len(by_run) > 1:
            runs = list(by_run)
            keys = set.intersection(*(set(by_run[r]) for r in runs))
            same = sum(len({by_run[r][k] for r in runs}) == 1 for k in keys)
            out["agreement_across_runs"][cond] = {"runs": runs, "n": len(keys), "same_pred": same / max(1, len(keys))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders (config.json + predictions.jsonl), optionally as label=folder")
    ap.add_argument("--baseline", required=True, help="<run_name>:<condition>, e.g. urd_hin:csicl_bridge")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    print(json.dumps(compare_runs(args.runs, args.baseline, args.n_boot), indent=2))


if __name__ == "__main__":
    main()
