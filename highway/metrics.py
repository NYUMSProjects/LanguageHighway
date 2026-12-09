"""Accuracy, paired gains and bootstrap confidence intervals over a fixed test set.

Every condition is scored on the same test questions, so gains are paired: the
bootstrap resamples questions (not conditions) and recomputes the difference.
When a condition has several demo resamples, a question's score is its mean
correctness over those resamples before bootstrapping.
"""

from __future__ import annotations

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
