"""Rule-based casual romanization of Tamil and Malayalam, for variants Belebele lacks.

Belebele's romanized Hindi, Urdu and Sinhala were written by people in the informal,
accent-free style used online ("Ebarat key hisaab sey..."). There is no romanized Tamil or
Malayalam, so this module derives `tam_Latn` from `tam_Taml` and `mal_Latn` from `mal_Mlym`
in the same spirit: plain ASCII, long vowels doubled, common chat spellings (zh for ழ/ഴ,
th for த/ത, ng for ங்க/ങ്ങ). It is deterministic and machine-made, so it is more regular
than real user text; say so when reporting results.

Tamil script does not mark voicing. Stops are voiced only after a nasal (engal, vendum,
anbu), where that is regular; elsewhere k/t/p stay voiceless, with no g/d/b guessing.
Malayalam writes voicing and aspiration explicitly, so those letters map directly. A
Malayalam word-final virama is the half-u vowel (ആണ് -> aanu), and chillu letters are
vowel-less finals (ൻ n, ർ r, ൽ l).
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

ZW = {"‌", "‍"}   # zero-width (non-)joiners: old-style chillu marking, dropped


@dataclass
class Script:
    virama: str
    independent_vowels: dict
    vowel_signs: dict
    consonants: dict
    clusters: dict              # (C1, C2) joined by virama -> spelling
    finals: dict = field(default_factory=dict)   # standalone letters: chillu, anusvara, visarga
    final_virama: str = ""      # spelling of a virama at the end of a word ("" = silent)

    def is_letter(self, ch: str) -> bool:
        return (ch in self.consonants or ch in self.independent_vowels or ch in self.vowel_signs
                or ch in self.finals or ch == self.virama)

    def romanize(self, text: str) -> str:
        s = unicodedata.normalize("NFC", text)
        out, i, n = [], 0, len(s)
        while i < n:
            ch = s[i]
            if ch in self.consonants:
                pair = (ch, s[i + 2:i + 3])
                if s[i + 1:i + 2] == self.virama and pair in self.clusters:
                    out.append(self.clusters[pair])
                    i += 3            # now at the vowel (or virama) of the second consonant
                else:
                    out.append(self.consonants[ch])
                    i += 1
                nxt = s[i:i + 1]
                if nxt == self.virama:
                    i += 1
                    after = s[i:i + 1]
                    if after in ZW:
                        i += 1        # virama + joiner: old-style chillu, no vowel
                    elif not self.is_letter(after):
                        out.append(self.final_virama)
                elif nxt in self.vowel_signs:
                    out.append(self.vowel_signs[nxt])
                    i += 1
                else:
                    out.append("a")   # inherent vowel
            elif ch in self.independent_vowels:
                out.append(self.independent_vowels[ch])
                i += 1
            elif ch in self.finals:
                out.append(self.finals[ch])
                i += 1
            elif ch in self.vowel_signs or ch == self.virama or ch in ZW:
                i += 1                # stray mark: drop it
            else:
                out.append(ch)        # spaces, punctuation, digits, Latin text
                i += 1
        return "".join(out)


TAMIL = Script(
    virama="்",
    independent_vowels={
        "அ": "a", "ஆ": "aa", "இ": "i", "ஈ": "ee", "உ": "u", "ஊ": "oo",
        "எ": "e", "ஏ": "e", "ஐ": "ai", "ஒ": "o", "ஓ": "o", "ஔ": "au", "ஃ": "h",
    },
    vowel_signs={
        "ா": "aa", "ி": "i", "ீ": "ee", "ு": "u", "ூ": "oo",
        "ெ": "e", "ே": "e", "ை": "ai", "ொ": "o", "ோ": "o", "ௌ": "au",
        "ௗ": "",   # au length mark, only seen in decomposed text
    },
    consonants={
        "க": "k", "ங": "ng", "ச": "s", "ஞ": "nj", "ட": "t", "ண": "n", "த": "th", "ந": "n",
        "ப": "p", "ம": "m", "ய": "y", "ர": "r", "ல": "l", "வ": "v", "ழ": "zh", "ள": "l",
        "ற": "r", "ன": "n", "ஜ": "j", "ஷ": "sh", "ஸ": "s", "ஹ": "h", "ஶ": "sh",
    },
    # Doubled stops, and nasal + stop, where Tamil voices the stop (engal, vendum, indha, anbu).
    clusters={
        ("ச", "ச"): "ch", ("ற", "ற"): "tr", ("த", "த"): "tth", ("ட", "ட"): "tt",
        ("க", "க"): "kk", ("ப", "ப"): "pp",
        ("ங", "க"): "ng", ("ஞ", "ச"): "nj", ("ண", "ட"): "nd", ("ந", "த"): "ndh",
        ("ம", "ப"): "mb", ("ன", "ப"): "nb", ("ன", "ற"): "ndr",
    },
)

MALAYALAM = Script(
    virama="്",
    independent_vowels={
        "അ": "a", "ആ": "aa", "ഇ": "i", "ഈ": "ee", "ഉ": "u", "ഊ": "oo", "ഋ": "ru",
        "എ": "e", "ഏ": "e", "ഐ": "ai", "ഒ": "o", "ഓ": "o", "ഔ": "au",
    },
    vowel_signs={
        "ാ": "aa", "ി": "i", "ീ": "ee", "ു": "u", "ൂ": "oo", "ൃ": "ru",
        "െ": "e", "േ": "e", "ൈ": "ai", "ൊ": "o", "ോ": "o", "ൌ": "au",
        "ൗ": "au",  # au length mark, used alone as the au sign in modern spelling
    },
    consonants={
        "ക": "k", "ഖ": "kh", "ഗ": "g", "ഘ": "gh", "ങ": "ng",
        "ച": "ch", "ഛ": "chh", "ജ": "j", "ഝ": "jh", "ഞ": "nj",
        "ട": "t", "ഠ": "th", "ഡ": "d", "ഢ": "dh", "ണ": "n",
        "ത": "th", "ഥ": "th", "ദ": "d", "ധ": "dh", "ന": "n",
        "പ": "p", "ഫ": "ph", "ബ": "b", "ഭ": "bh", "മ": "m",
        "യ": "y", "ര": "r", "ല": "l", "വ": "v", "ശ": "sh", "ഷ": "sh", "സ": "s", "ഹ": "h",
        "ള": "l", "ഴ": "zh", "റ": "r",
    },
    # Common Manglish spellings: geminates, nasal + stop, and the ന്റ / റ്റ pair (ente, kutti).
    clusters={
        ("ക", "ക"): "kk", ("ച", "ച"): "chch", ("ട", "ട"): "tt", ("ത", "ത"): "tth", ("പ", "പ"): "pp",
        ("ങ", "ങ"): "ng", ("ഞ", "ഞ"): "nj", ("ണ", "ണ"): "nn", ("ന", "ന"): "nn", ("മ", "മ"): "mm",
        ("ല", "ല"): "ll", ("ള", "ള"): "ll", ("യ", "യ"): "yy", ("വ", "വ"): "vv",
        ("ങ", "ക"): "nk", ("ഞ", "ച"): "nch", ("ണ", "ട"): "nd", ("ന", "ത"): "nth",
        ("ന", "ദ"): "nd", ("മ", "പ"): "mp", ("ന", "റ"): "nt", ("റ", "റ"): "tt",
    },
    finals={"ൺ": "n", "ൻ": "n", "ർ": "r", "ൽ": "l", "ൾ": "l", "ൿ": "k", "ം": "m", "ഃ": "h"},
    final_virama="u",
)


def romanize_tamil(text: str) -> str:
    return TAMIL.romanize(text)


def romanize_malayalam(text: str) -> str:
    return MALAYALAM.romanize(text)
