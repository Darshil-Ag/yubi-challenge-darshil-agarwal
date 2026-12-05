"""Length-preserving text normalisation and spoken-digit run extraction.

normalize() maps the text character-by-character (1:1), so every span found in
the normalised text is a valid span in the ORIGINAL text. This is what makes
evidence spans exact (invariant: evidence integrity).

digit_runs() turns ASR-style number renderings into digit strings with spans.

SUPPORTED representations (explicitly tested; nothing else is claimed):
  * contiguous digits                        "234567890124"
  * digit groups separated by space / '-' / '.' / '/'   "2345 6789-0124"
  * single-digit English words               "two three four ..."
    (zero, oh, one .. nine)
  * romanised Hindi digit words              "ek", "teen", "char/chaar",
    "paanch/panch", "chhe/chhah", "saat", "aath", "nau", "shunya/sunya"
    (NOTE: Hindi "do" (=2) is deliberately NOT supported because it collides
     with the English word "do"; this is a documented limitation)
  * "double X" / "triple X" before a single digit
  * any mix of the above inside one run
NOT supported: multi-digit number words ("twenty three", "hundred"), digits
interleaved with other words, other scripts (Devanagari digits etc.).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_CHAR_MAP = {
    "‘": "'", "’": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",
    " ": " ", " ": " ", " ": " ", "\t": " ", "\n": " ", "\r": " ",
}


def normalize(text: str) -> str:
    out = []
    for ch in text:
        mapped = _CHAR_MAP.get(ch)
        if mapped is not None:
            out.append(mapped)
            continue
        low = ch.lower()
        out.append(low if len(low) == 1 else ch)
    res = "".join(out)
    assert len(res) == len(text)
    return res


DIGIT_WORDS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "shunya": "0", "sunya": "0", "ek": "1", "teen": "3", "char": "4",
    "chaar": "4", "paanch": "5", "panch": "5", "chhe": "6", "chhah": "6",
    "saat": "7", "aath": "8", "nau": "9",
}
MULTIPLIERS = {"double": 2, "triple": 3}
SEPARATORS = {"-", ".", "/"}

_TOKEN_RE = re.compile(r"[a-z]+|\d+|[^\sa-z\d]")


@dataclass(frozen=True)
class DigitRun:
    digits: str
    start: int
    end: int


def digit_runs(norm_text: str) -> list[DigitRun]:
    """Extract maximal runs of spoken/written digits from normalised text."""
    runs: list[DigitRun] = []
    cur_digits: list[str] = []
    cur_start = -1
    cur_end = -1
    pending_mult = 1
    pending_mult_start = -1
    last_was_sep = False

    def flush():
        nonlocal cur_digits, cur_start, cur_end
        if cur_digits:
            runs.append(DigitRun("".join(cur_digits), cur_start, cur_end))
        cur_digits, cur_start, cur_end = [], -1, -1

    for m in _TOKEN_RE.finditer(norm_text):
        tok = m.group(0)
        s, e = m.start(), m.end()
        digits = None
        if tok.isdigit():
            digits = tok
        elif tok in DIGIT_WORDS:
            digits = DIGIT_WORDS[tok]
        if digits is not None:
            if pending_mult > 1:
                if len(digits) == 1:
                    digits = digits * pending_mult
                    s = pending_mult_start
                pending_mult = 1
            if not cur_digits:
                cur_start = s
            cur_digits.append(digits)
            cur_end = e
            last_was_sep = False
            continue
        if tok in MULTIPLIERS:
            pending_mult = MULTIPLIERS[tok]
            pending_mult_start = s
            if not cur_digits:
                pass
            continue
        if tok in SEPARATORS and cur_digits and not last_was_sep:
            last_was_sep = True
            continue
        # any other token breaks the run
        pending_mult = 1
        last_was_sep = False
        flush()
    flush()
    return runs
