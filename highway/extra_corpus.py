"""Extra CSCL training text from outside Belebele, still evaluated on Belebele.

CSCL's mixer needs the same passage in the target, the bridge and English, so
extra text must be n-way parallel. IN22 (IndicTrans2's benchmark: 2,527 English
sentences translated into 22 Indic languages, CC-BY-4.0) is; BPCC-H-Wiki is not
(different English batches per language). IN22 is in native scripts, so Urdu,
Hindi and Bengali are romanized with IndicXlit, the tool Belebele's annotators
used for its Latin-script variants (Belebele paper, sec. 3.3). Raw IndicXlit
spells many words differently from Belebele's annotators ("koo", "kii" for
"ko", "ki"), so a word lexicon read off Belebele's own native/Latin pairs is
applied first. It is built from the demo-pool and CSCL-train passages only,
never from test passages (`check-romanizer` measures it on test passages).

The corpus file is JSON lines, one pseudo-passage per line:
  {"id": "in22-gen-0007", "source": "in22-gen", "text": {"urd_Latn": "...", "eng_Latn": "...", ...}}

Steps of `build`:
  1. load IN22-Gen and IN22-Conv (gated on Hugging Face: request access first);
  2. drop sentences whose English side shares a word 8-gram with any Belebele
     item (passage, question or options), since Belebele passages come from
     FLORES-200 and some corpora reuse FLORES text;
  3. romanize the Indic sides word by word (lexicon first, then IndicXlit);
  4. group consecutive sentences into pseudo-passages of `--group` sentences.

Usage:
  python -m highway.extra_corpus check-romanizer          # IndicXlit vs Belebele's own romanization
  python -m highway.extra_corpus build --out data/extra/in22.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

from .data import Item

# Native-script Belebele / IN22 code -> (IndicXlit language tag, romanized code)
ROMANIZE = {"urd_Arab": ("__ur__", "urd_Latn"), "hin_Deva": ("__hi__", "hin_Latn"), "ben_Beng": ("__bn__", "ben_Latn")}
XLIT_REPO, XLIT_DIR = "Singla0009/all-indic-transliteration", "indicxlit_indic_en_ct2_fp32"

_DIGITS = str.maketrans("०१२३४५६७८९০১২৩৪৫৬৭৮৯۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "0123456789" * 4)
_PUNCT = str.maketrans({"۔": ".", "।": ".", "،": ",", "؟": "?", "؛": ";", "٪": "%"})


# ---------- extra corpus as Items (used by highway.cscl) ----------

def load_extra(path: str, langs: list[str]) -> list[Item]:
    """Read a corpus file into passage-only Items that the mixer and CSCL can use."""
    items = []
    for i, line in enumerate(open(path, encoding="utf-8")):
        r = json.loads(line)
        missing = [l for l in langs if l not in r["text"]]
        if missing:
            raise ValueError(f"{path}:{i + 1} has no {missing}")
        text = {l: {"passage": r["text"][l], "question": "", "options": ["", "", "", ""]} for l in langs}
        # idx far above Belebele's 0-899 keeps the mixer's per-item seeds distinct.
        items.append(Item(idx=100_000 + i, passage_id=f"extra:{r['id']}", question_number=0, answer=-1, text=text))
    return items


# ---------- romanization ----------

class Romanizer:
    """IndicXlit (Indic -> Roman), CTranslate2 conversion; words in, words out, cached."""

    def __init__(self, beam_size: int = 4):
        import ctranslate2
        from huggingface_hub import snapshot_download

        root = snapshot_download(repo_id=XLIT_REPO, allow_patterns=f"{XLIT_DIR}/*")
        self.model = ctranslate2.Translator(str(Path(root) / XLIT_DIR), device="cpu")
        self.beam = beam_size
        self.cache: dict[tuple[str, str], str] = {}

    def _words(self, words: list[str], tag: str) -> None:
        todo = sorted({w for w in words if (tag, w) not in self.cache})
        for k in range(0, len(todo), 512):
            batch = todo[k:k + 512]
            out = self.model.translate_batch([[tag] + list(w) for w in batch], beam_size=self.beam)
            for w, r in zip(batch, out):
                self.cache[(tag, w)] = "".join(r.hypotheses[0])

    def romanize(self, texts: list[str], lang: str, lexicon: dict | None = None) -> list[str]:
        tag, lexicon = ROMANIZE[lang][0], lexicon or {}
        split = [[_split_token(t) for t in unicodedata.normalize("NFC", x).split()] for x in texts]
        self._words([core for toks in split for _, core, _ in toks if _is_native(core) and core not in lexicon], tag)
        out = []
        for toks in split:
            words = []
            for pre, core, post in toks:
                if core in lexicon:
                    core = lexicon[core]
                elif _is_native(core):
                    core = self.cache[(tag, core)]
                    if lang == "ben_Beng":   # IndicXlit writes x for Bengali s-sounds (Assamese style);
                        core = core.replace("x", "s")   # Belebele's ben_Latn uses x only in loanwords
                words.append((pre + core + post).translate(_PUNCT).translate(_DIGITS))
            out.append(" ".join(words))
        return out


def _is_native(s: str) -> bool:
    return any(c.isalpha() and not c.isascii() for c in s)


def _is_punct(c: str) -> bool:
    # By Unicode category, not regex \W: Indic vowel signs (Mn/Mc) are \W but part of the word.
    return unicodedata.category(c)[0] in "PSZ"


def _split_token(tok: str) -> tuple[str, str, str]:
    """Leading punctuation, word, trailing punctuation (script punctuation included)."""
    i, j = 0, len(tok)
    while i < j and _is_punct(tok[i]):
        i += 1
    while j > i and _is_punct(tok[j - 1]):
        j -= 1
    return tok[:i], tok[i:j], tok[j:]


def _norm_words(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def char_f(hyp: str, ref: str, n: int = 3) -> float:
    """Character n-gram F1 (a small stand-in for chrF), on lowercased text without spaces."""
    def grams(s):
        s = re.sub(r"\s+", " ", s.lower())
        return [s[i:i + n] for i in range(len(s) - n + 1)]
    from collections import Counter
    h, r = Counter(grams(hyp)), Counter(grams(ref))
    overlap = sum((h & r).values())
    if not overlap:
        return 0.0
    p, rc = overlap / sum(h.values()), overlap / sum(r.values())
    return 2 * p * rc / (p + rc)


def _unique_passages(items: list[Item]) -> list[Item]:
    seen, out = set(), []
    for it in items:
        if it.passage_id not in seen:
            seen.add(it.passage_id)
            out.append(it)
    return out


def belebele_parts(native: str, latn: str, config: str = "configs/urd_hin.yaml"):
    """Belebele split (same as every run) with the native and Latin versions of one language."""
    from .config import load_config
    from .data import load_belebele, split_items
    return split_items(load_belebele([native, latn, "eng_Latn"]), **load_config(config)["split"])


def belebele_lexicon(native: str, latn: str, passages: list[Item]) -> dict[str, str]:
    """Native word -> Belebele's most frequent romanization, from word-aligned passages.

    Words are aligned by position inside sentence pairs (or whole passages) whose
    native and Latin versions have the same number of words; others are skipped."""
    from collections import Counter, defaultdict
    from .mixing import split_sentences
    votes: dict[str, Counter] = defaultdict(Counter)
    for it in _unique_passages(passages):
        n, r = it.text[native]["passage"], it.text[latn]["passage"]
        ns, rs = split_sentences(n), split_sentences(r)
        for a, b in (zip(ns, rs) if len(ns) == len(rs) else [(n, r)]):
            aw = [_split_token(t)[1] for t in a.split()]
            bw = [_split_token(t)[1].lower() for t in b.split()]
            if len(aw) == len(bw):
                for x, y in zip(aw, bw):
                    if _is_native(x) and y:
                        votes[x][y] += 1
    return {x: c.most_common(1)[0][0] for x, c in votes.items()}


def check_romanizer(n: int = 100) -> dict:
    """Romanize `n` Belebele TEST passages and compare with Belebele's human romanization,
    with raw IndicXlit and with the pool+train lexicon applied first."""
    rom = Romanizer()
    out = {}
    for native, (_, latn) in ROMANIZE.items():
        sp = belebele_parts(native, latn)
        lexicon = belebele_lexicon(native, latn, sp.pool + sp.train)
        test = _unique_passages(sp.test)[:n]
        texts, ref = [it.text[native]["passage"] for it in test], [it.text[latn]["passage"] for it in test]

        def score(hyp):
            same_len = [(h, r) for h, r in zip(hyp, ref) if len(_norm_words(h)) == len(_norm_words(r))]
            exact = [a == b for h, r in same_len for a, b in zip(_norm_words(h), _norm_words(r))]
            return {"char3_f1": round(sum(char_f(h, r) for h, r in zip(hyp, ref)) / len(ref), 3),
                    "word_exact_match": round(sum(exact) / max(1, len(exact)), 3),
                    "passages_with_equal_word_count": len(same_len)}
        words = [_split_token(t)[1] for x in texts for t in x.split()]
        native_words = [w for w in words if _is_native(w)]
        with_lex = rom.romanize(texts, native, lexicon)
        out[native] = {"test_passages": len(test), "lexicon_words": len(lexicon),
                       "test_words_in_lexicon": round(sum(w in lexicon for w in native_words) / len(native_words), 3),
                       "indicxlit": score(rom.romanize(texts, native)), "lexicon+indicxlit": score(with_lex),
                       "example": {"ours": with_lex[0][:200], "belebele": ref[0][:200]}}
    return out


# ---------- decontamination ----------

def belebele_ngrams(n: int = 8) -> set[tuple[str, ...]]:
    from .data import load_belebele
    grams = set()
    for it in load_belebele(["eng_Latn"]):
        f = it.text["eng_Latn"]
        for s in [f["passage"], f["question"], *f["options"]]:
            w = _norm_words(s)
            grams.update(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return grams


def overlaps(sentence: str, grams: set, n: int = 8) -> bool:
    w = _norm_words(sentence)
    return any(tuple(w[i:i + n]) in grams for i in range(len(w) - n + 1))


# ---------- IN22 ----------

IN22 = {"in22-gen": "ai4bharat/IN22-Gen", "in22-conv": "ai4bharat/IN22-Conv"}
_GROUP_KEYS = ("doc_id", "conv_id", "conversation_id", "dialog_id")   # keep a conversation's turns together


def load_in22(langs: list[str]) -> dict[str, list[dict]]:
    """{source: [{lang: sentence, ..., "_group": conversation id or None}, ...]} in file order.

    The cards' current config is `default` with one `test` split; columns are
    `sentence_<lang>` in the card's example (plain `<lang>` is accepted too)."""
    from datasets import load_dataset
    out = {}
    for source, repo in IN22.items():
        ds = load_dataset(repo, split="test")
        cols = {}
        for l in langs:
            cols[l] = next((c for c in (f"sentence_{l}", l) if c in ds.column_names), None)
        if None in cols.values():
            raise ValueError(f"{repo}: no column for {[l for l, c in cols.items() if c is None]}; columns: {ds.column_names}")
        key = next((k for k in _GROUP_KEYS if k in ds.column_names), None)
        out[source] = [{**{l: (r[c] or "").strip() for l, c in cols.items()}, "_group": r[key] if key else None}
                       for r in ds]
    return out


def _groups(rows: list[dict], size: int) -> list[list[int]]:
    """Consecutive row indices, at most `size` per group, never crossing a conversation."""
    out, cur = [], []
    for i, r in enumerate(rows):
        if cur and (len(cur) == size or r["_group"] != rows[cur[-1]]["_group"]):
            out.append(cur)
            cur = []
        cur.append(i)
    return out + ([cur] if cur else [])


def build(out_path: str, group: int = 4, n: int = 8) -> dict:
    native = list(ROMANIZE)
    data = load_in22(["eng_Latn", *native])
    grams = belebele_ngrams(n)
    rom = Romanizer()
    lexicons = {}
    for l in native:
        sp = belebele_parts(l, ROMANIZE[l][1])
        lexicons[l] = belebele_lexicon(l, ROMANIZE[l][1], sp.pool + sp.train)   # never test passages
    stats, rows = {}, []
    for source, sents in data.items():
        kept = [s for s in sents if all(s[l] for l in ["eng_Latn", *native]) and not overlaps(s["eng_Latn"], grams, n)]
        roman = {ROMANIZE[l][1]: rom.romanize([s[l] for s in kept], l, lexicons[l]) for l in native}
        groups = _groups(kept, group)
        for g, chunk in enumerate(groups):
            text = {"eng_Latn": " ".join(kept[k]["eng_Latn"] for k in chunk)}
            text.update({l: " ".join(kept[k][l] for k in chunk) for l in native})   # ben_Beng stays native
            text.update({rl: " ".join(roman[rl][k] for k in chunk) for rl in roman})
            rows.append({"id": f"{source}-{g:04d}", "source": source, "text": text})
        words = {l: [_split_token(t)[1] for s in kept for t in s[l].split()] for l in native}
        stats[source] = {"sentences": len(sents), "dropped_overlap_or_empty": len(sents) - len(kept),
                         "passages": len(groups),
                         "native_words_in_lexicon": {l: round(sum(w in lexicons[l] for w in ws if _is_native(w))
                                                             / max(1, sum(_is_native(w) for w in ws)), 3)
                                                     for l, ws in words.items()}}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["words"] = {l: sum(len(r["text"][l].split()) for r in rows) for l in rows[0]["text"]}
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-romanizer")
    c.add_argument("--n", type=int, default=100)
    b = sub.add_parser("build")
    b.add_argument("--out", default="data/extra/in22.jsonl")
    b.add_argument("--group", type=int, default=4, help="sentences per pseudo-passage")
    b.add_argument("--ngram", type=int, default=8, help="word n-gram size for the Belebele overlap check")
    args = ap.parse_args()
    if args.cmd == "check-romanizer":
        print(json.dumps(check_romanizer(args.n), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(build(args.out, args.group, args.ngram), indent=2))


if __name__ == "__main__":
    main()
