"""Deterministic PII detection with checksum validation.

Exactness claim is limited to the representations listed in normalize.py:
  * Aadhaar: a standalone 12-digit run, first digit 2-9, valid Verhoeff checksum
  * Card PAN (payment card number): a standalone 13-19 digit run, valid Luhn,
    not all-identical digits
  * PAN (income-tax): 5 letters + 4 digits + 1 letter, 4th letter one of the
    holder-type codes (ABCFGHLJPT); characters may be contiguous or separated
    by single space / '-' / '.'
Masked forms (e.g. "XXXX XXXX 0124", "ending in 0124") are not PII hits.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .normalize import digit_runs

# ---- Verhoeff ---------------------------------------------------------------
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(num: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


def luhn_valid(num: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(num)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_check_digit(num: str) -> str:
    for d in "0123456789":
        if luhn_valid(num + d):
            return d
    raise AssertionError("unreachable")


def is_aadhaar(d: str) -> bool:
    return len(d) == 12 and d[0] not in "01" and verhoeff_valid(d)


def is_card(d: str) -> bool:
    return 13 <= len(d) <= 19 and len(set(d)) > 1 and luhn_valid(d)


_SEP = r"[ \-.]?"
_PAN_CHARS = [r"[a-z]"] * 3 + [r"[abcfghljpt]", r"[a-z]"] + [r"\d"] * 4 + [r"[a-z]"]
PAN_RE = re.compile(r"(?<![a-z0-9])" + _SEP.join(_PAN_CHARS) + r"(?![a-z0-9])")


@dataclass(frozen=True)
class PiiHit:
    kind: str     # aadhaar | card | pan
    start: int
    end: int


def find_pii(norm_text: str) -> list[PiiHit]:
    hits: list[PiiHit] = []
    for run in digit_runs(norm_text):
        if is_aadhaar(run.digits):
            hits.append(PiiHit("aadhaar", run.start, run.end))
        elif is_card(run.digits):
            hits.append(PiiHit("card", run.start, run.end))
    for m in PAN_RE.finditer(norm_text):
        hits.append(PiiHit("pan", m.start(), m.end()))
    hits.sort(key=lambda h: (h.start, h.kind))
    return hits
