"""Rule-based code-switching between two parallel versions of a Belebele item.

Mixing rule (v1, no aligner, no LLM):
  1. Fields are aligned for free: passage, question and each option.
  2. Inside a field, sentences are paired when both sides split into the same
     number of sentences; otherwise the whole field is one pair.
  3. Each sentence pair is cut into the same number of proportional word chunks
     (about `chunk_words` words each). Chunk k of side A is paired with chunk k
     of side B. That is a monotone alignment: good for Urdu-Hindi (same word
     order), rough for Hindi-English (SOV vs SVO), where a switched chunk can
     repeat or skip a few words.
  4. A mix at ratio r switches round(r * n_units) chunk pairs from A to B. The
     chunks are switched in one seeded random order per (item, pair, seed), so
     the switched sets are nested: everything switched at 25% stays switched at
     50% and 75%, as in a gradual ramp.

`chunk_words=0` switches whole sentences instead (inter-sentential mixing).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from .data import FIELDS, Item, lang_name

# Sentence ends: . ? ! , Devanagari danda, Urdu full stop, and the "word- Capital"
# dash that the romanized Urdu annotators often used as a full stop.
_SENT_END = re.compile(r"(?<=[.?!।۔])\s+|(?<=\w)-\s+(?=[A-Z])")


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENT_END.split(text.strip()) if s.strip()]


def _proportional_chunks(words: list[str], n: int) -> list[list[str]]:
    bounds = [round(k * len(words) / n) for k in range(n + 1)]
    return [words[bounds[k]:bounds[k + 1]] for k in range(n)]


@dataclass
class Unit:
    slot: tuple          # (field, option index or -1, sentence index, chunk index)
    a: str
    b: str


def _field_texts(fields: dict) -> list[tuple[tuple, str]]:
    out = [(("passage", -1), fields["passage"]), (("question", -1), fields["question"])]
    out += [(("options", j), opt) for j, opt in enumerate(fields["options"])]
    return out


def build_units(a_fields: dict, b_fields: dict, chunk_words: int) -> list[Unit]:
    units = []
    for (key, a_text), (_, b_text) in zip(_field_texts(a_fields), _field_texts(b_fields)):
        a_sents, b_sents = split_sentences(a_text), split_sentences(b_text)
        if len(a_sents) != len(b_sents):
            a_sents, b_sents = [a_text], [b_text]
        for s, (a_s, b_s) in enumerate(zip(a_sents, b_sents)):
            a_w, b_w = a_s.split(), b_s.split()
            if chunk_words <= 0:
                n = 1
            else:
                n = max(1, round(min(len(a_w), len(b_w)) / chunk_words))
            for c, (a_c, b_c) in enumerate(zip(_proportional_chunks(a_w, n), _proportional_chunks(b_w, n))):
                units.append(Unit(slot=key + (s, c), a=" ".join(a_c), b=" ".join(b_c)))
    return units


def switched_units(item: Item, lang_a: str, lang_b: str, ratio: float, seed: int, n_units: int) -> set[int]:
    """Indices of the units switched to lang_b at this ratio.

    The order depends on the item, the language pair and the seed, never on the
    ratio, so the switched sets are nested across the steps of a ramp.
    """
    order = list(range(n_units))
    random.Random(f"{seed}|{item.idx}|{lang_a}|{lang_b}").shuffle(order)
    return set(order[: round(ratio * n_units)])


def mix_item(item: Item, lang_a: str, lang_b: str, ratio: float, seed: int, chunk_words: int) -> dict:
    """Return the item's fields with `ratio` of its chunk pairs switched from lang_a to lang_b."""
    if ratio <= 0 or lang_a == lang_b:
        return item.text[lang_a]
    if ratio >= 1:
        return item.text[lang_b]
    units = build_units(item.text[lang_a], item.text[lang_b], chunk_words)
    switched = switched_units(item, lang_a, lang_b, ratio, seed, len(units))

    pieces: dict[tuple, list[str]] = {}
    for k, u in enumerate(units):
        text = u.b if k in switched else u.a
        if text:
            pieces.setdefault(u.slot[:2], []).append(text)
    join = lambda key: " ".join(pieces.get(key, []))
    return {
        "passage": join(("passage", -1)),
        "question": join(("question", -1)),
        "options": [join(("options", j)) for j in range(4)],
    }


def step_label(lang_a: str, lang_b: str, ratio: float) -> str:
    if ratio <= 0 or lang_a == lang_b:
        return lang_name(lang_a)
    if ratio >= 1:
        return lang_name(lang_b)
    return f"{lang_name(lang_a)}-{lang_name(lang_b)} mix, {round(ratio * 100)}% {lang_name(lang_b)}"


def build_ramp(item: Item, steps: list[tuple[str, str, float]], seed: int, chunk_words: int) -> list[dict]:
    """Render every step of a ramp for one item: [{"label": str, "fields": {...}}, ...]."""
    return [{"label": step_label(a, b, r), "fields": mix_item(item, a, b, r, seed, chunk_words)}
            for a, b, r in steps]


def english_share(fields: dict, english_fields: dict) -> float:
    """Rough check of a mix: share of words that also occur in the English version."""
    eng_vocab = {w.lower().strip(".,?!;:\"'()") for f in FIELDS for w in
                 (" ".join(english_fields[f]) if f == "options" else english_fields[f]).split()}
    words = [w.lower().strip(".,?!;:\"'()") for f in FIELDS for w in
             (" ".join(fields[f]) if f == "options" else fields[f]).split()]
    return sum(w in eng_vocab for w in words) / max(1, len(words))
