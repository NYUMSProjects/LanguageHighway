"""Belebele loading, cross-language alignment, and the fixed demo-pool / test split.

Belebele (facebook/belebele) has one 900-question `test` split per language
variant. Rows are parallel: row i is the same question in every variant. Some
passages carry two questions, so the demo pool is held out by *passage*: no test
question shares a passage with any possible demonstration.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

FIELDS = ("passage", "question", "options")

# Display names used in step labels and instructions.
LANG_NAMES = {
    "eng_Latn": "English",
    "hin_Latn": "Hindi",
    "urd_Latn": "Urdu",
    "ben_Latn": "Bengali",
    "npi_Latn": "Nepali",
    "sin_Latn": "Sinhala",
    "hin_Deva": "Hindi",
    "urd_Arab": "Urdu",
    "ben_Beng": "Bengali",
    "npi_Deva": "Nepali",
    "sin_Sinh": "Sinhala",
    "mar_Deva": "Marathi",
    "guj_Gujr": "Gujarati",
    "pan_Guru": "Punjabi",
    "asm_Beng": "Assamese",
}


def lang_name(code: str) -> str:
    return LANG_NAMES.get(code, code)


@dataclass
class Item:
    idx: int              # row index in Belebele, identical across language variants
    passage_id: str       # Belebele `link`; one link = one passage
    question_number: int
    answer: int           # 0-3, index of the correct option
    text: dict            # lang -> {"passage": str, "question": str, "options": [4 str]}


def load_belebele(langs: list[str], cache_dir: str | None = None) -> list[Item]:
    """Load the given Belebele variants and zip them into parallel Items.

    Fails loudly if the variants disagree on row order or on the gold answer.
    """
    from datasets import load_dataset

    tables = {lang: load_dataset("facebook/belebele", lang, split="test", cache_dir=cache_dir)
              for lang in dict.fromkeys(langs)}
    ref_lang = next(iter(tables))
    ref = tables[ref_lang]
    items = []
    for i in range(len(ref)):
        r0 = ref[i]
        text = {}
        for lang, tab in tables.items():
            r = tab[i]
            if (r["link"], r["question_number"]) != (r0["link"], r0["question_number"]):
                raise ValueError(f"row {i}: {lang} is not aligned with {ref_lang}")
            if r["correct_answer_num"] != r0["correct_answer_num"]:
                raise ValueError(f"row {i}: {lang} gold answer differs from {ref_lang}")
            text[lang] = {
                "passage": r["flores_passage"].strip(),
                "question": r["question"].strip(),
                "options": [r[f"mc_answer{j}"].strip() for j in range(1, 5)],
            }
        items.append(Item(idx=i, passage_id=r0["link"], question_number=int(r0["question_number"]),
                          answer=int(r0["correct_answer_num"]) - 1, text=text))
    return items


@dataclass
class Split:
    pool: list[Item]    # CSICL demonstrations are drawn from here
    train: list[Item]   # CSCL training text comes from here
    test: list[Item]    # every condition of both pipelines is scored here


def split_items(items: list[Item], n_pool_passages: int, n_train_passages: int, seed: int) -> Split:
    """Split by whole passages into demo pool, CSCL-train and test parts.

    The three parts share no passage, and the test set is fixed for a given seed,
    so it is identical across conditions, demo resamples and both pipelines.
    """
    passages = sorted({it.passage_id for it in items})
    chosen = random.Random(seed).sample(passages, n_pool_passages + n_train_passages)
    pool_ids, train_ids = set(chosen[:n_pool_passages]), set(chosen[n_pool_passages:])
    split = Split(
        pool=[it for it in items if it.passage_id in pool_ids],
        train=[it for it in items if it.passage_id in train_ids],
        test=[it for it in items if it.passage_id not in pool_ids | train_ids],
    )
    parts = [{it.passage_id for it in p} for p in (split.pool, split.train, split.test)]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    return split


def sample_demos(pool: list[Item], n_shots: int, seed: int) -> list[Item]:
    """Draw `n_shots` demos from the pool, at most one question per passage."""
    rng = random.Random(seed)
    by_passage: dict[str, list[Item]] = {}
    for it in pool:
        by_passage.setdefault(it.passage_id, []).append(it)
    chosen = rng.sample(sorted(by_passage), n_shots)
    return [rng.choice(by_passage[p]) for p in chosen]
