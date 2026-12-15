"""Belebele loading, cross-language alignment, and the fixed demo-pool / test split.

Belebele (facebook/belebele) has one 900-question `test` split per language
variant. Every variant has the same 900 questions, keyed by (link,
question_number), but not always in the same row order: `ben_Latn` is shuffled
relative to `eng_Latn`, `urd_Latn` and `hin_Latn`. Variants are therefore
matched by key, in English's row order. Some passages carry two questions, so
the demo pool is held out by *passage*: no test question shares a passage with
any possible demonstration.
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
    "tam_Taml": "Tamil",
    "tam_Latn": "Tamil",
    "mal_Mlym": "Malayalam",
    "mal_Latn": "Malayalam",
    "ory_Orya": "Odia",
}

# Variants Belebele lacks, derived from one it has: code -> (source variant, text function).
# They are machine-romanized (highway/romanize.py), unlike Belebele's human-romanized *_Latn.
def _derived() -> dict:
    from .romanize import romanize_malayalam, romanize_tamil
    return {"tam_Latn": ("tam_Taml", romanize_tamil), "mal_Latn": ("mal_Mlym", romanize_malayalam)}


def lang_name(code: str) -> str:
    """Display name of a Belebele code. Unknown codes fail, so a prompt never says "this ory_Orya query"."""
    if code not in LANG_NAMES:
        raise KeyError(f"no display name for {code}: add it to LANG_NAMES in highway/data.py")
    return LANG_NAMES[code]


@dataclass
class Item:
    idx: int              # row index in English's Belebele order (the same in every run)
    passage_id: str       # Belebele `link`; one link = one passage
    question_number: int
    answer: int           # 0-3, index of the correct option
    text: dict            # lang -> {"passage": str, "question": str, "options": [4 str]}


REF_LANG = "eng_Latn"   # its row order defines Item.idx, whatever the target and bridge are


def load_belebele(langs: list[str], cache_dir: str | None = None) -> list[Item]:
    """Load the given Belebele variants and zip them into parallel Items.

    Rows are matched by (link, question_number) and ordered as in English, so
    Item.idx means the same question in every run. Fails loudly if a variant
    lacks a question or disagrees on the gold answer. A derived variant (see
    `_derived`) is loaded from its source variant and its text transformed.
    """
    from datasets import load_dataset

    derived = _derived()
    load = lambda lang: load_dataset("facebook/belebele", derived.get(lang, (lang,))[0], split="test",
                                     cache_dir=cache_dir)
    tables = {lang: load(lang) for lang in dict.fromkeys(langs)}
    ref = tables[REF_LANG] if REF_LANG in tables else load(REF_LANG)
    keys = list(zip(ref["link"], ref["question_number"]))
    assert len(set(keys)) == len(keys), f"{REF_LANG}: duplicate (link, question_number)"
    rows = {}   # lang -> row index of each English key in that variant
    for lang, tab in tables.items():
        where = {(lk, qn): j for j, (lk, qn) in enumerate(zip(tab["link"], tab["question_number"]))}
        missing = [k for k in keys if k not in where]
        if missing or len(where) != len(keys):
            raise ValueError(f"{lang} does not have the same questions as {REF_LANG} ({len(missing)} missing)")
        rows[lang] = [where[k] for k in keys]
    items = []
    for i in range(len(ref)):
        r0 = ref[i]
        text = {}
        for lang, tab in tables.items():
            r = tab[rows[lang][i]]
            if r["correct_answer_num"] != r0["correct_answer_num"]:
                raise ValueError(f"row {i}: {lang} gold answer differs from {REF_LANG}")
            f = derived[lang][1] if lang in derived else (lambda x: x)
            text[lang] = {
                "passage": f(r["flores_passage"].strip()),
                "question": f(r["question"].strip()),
                "options": [f(r[f"mc_answer{j}"].strip()) for j in range(1, 5)],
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
