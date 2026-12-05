"""Seeded synthetic call generator with ground-truth labels.

Calls start from a compliant skeleton; injectors add exactly the intended
policy violations, so ground truth = the set of injected policies.

Outputs (all reproducible from --seed):
  train_utterances.jsonl      utterance-level ML training data (TRAIN phrasings only)
  eval_heldout.jsonl/.labels  calls built from HELDOUT phrasings
  eval_adversarial.jsonl/...  HELDOUT phrasings + typos, spoken-number PII,
                              long calls with buried violations, hard negatives
  sample_stream.jsonl/...     interleaved stream with structural faults
                              (duplicates, reordering, missing ends, malformed
                              lines, conflicting duplicates)
"""
from __future__ import annotations

import json
import random
import string
from pathlib import Path

from ..normalize import normalize
from ..pii import luhn_check_digit, verhoeff_check_digit
from .phrases import (COMPANIES, CREDENTIAL_TEMPLATES, DATES, GREETINGS_NO_DISCLOSURE,
                      NAMES, NEUTRAL, P, PII_TEMPLATES)
from .phrases_extra import EXTRA_NEUTRAL_TRAIN, EXTRA_TRAIN, PREFIXES, SUFFIXES
from .phrases_heldout import HELDOUT_V2, HELDOUT_V2_NEUTRAL

# TRAIN = original train + v1 held-out (inspected during development) + extra.
# HELDOUT = v2 phrasings, never used for training or threshold selection.
BANK = {
    "train": {k: v["train"] + v["heldout"] + EXTRA_TRAIN.get(k, []) for k, v in P.items()},
    "heldout": dict(HELDOUT_V2),
}
NEUTRAL_BANK = {
    "train": {k: v["train"] + v["heldout"] + EXTRA_NEUTRAL_TRAIN.get(k, [])
              for k, v in NEUTRAL.items()},
    "heldout": dict(HELDOUT_V2_NEUTRAL),
}

POLICIES = ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8")
PRODUCTS = ("collections", "loan_onboarding", "investment")
_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


# ------------------------------------------------------------------ helpers
def _amount(rng):
    v = rng.choice([1250, 2300, 4500, 7800, 12000, 15500, 23999, 48000])
    fmt = rng.choice(["Rs {:,}", "rupees {:,}", "₹{:,}", "Rs. {}", "INR {:,}"])
    return fmt.format(v)


def fill(tpl: str, rng: random.Random, **extra) -> str:
    vals = dict(name=rng.choice(NAMES), co=rng.choice(COMPANIES), amt=_amount(rng),
                date=rng.choice(DATES), pct=f"{rng.choice([8, 10, 12, 15, 18])} percent")
    vals.update(extra)
    return tpl.format(**vals)


def make_aadhaar(rng) -> str:
    base = str(rng.randint(2, 9)) + "".join(rng.choice(string.digits) for _ in range(10))
    return base + verhoeff_check_digit(base)


def make_card(rng) -> str:
    base = rng.choice(["4", "5", "6"]) + "".join(rng.choice(string.digits) for _ in range(14))
    return base + luhn_check_digit(base)


def make_pan(rng) -> str:
    L = string.ascii_uppercase
    return ("".join(rng.choice(L) for _ in range(3)) + rng.choice("ABCFGHLJPT")
            + rng.choice(L) + "".join(rng.choice(string.digits) for _ in range(4)) + rng.choice(L))


def render_digits(d: str, rng, adversarial: bool) -> str:
    styles = ["plain", "groups", "dashes"]
    if adversarial:
        styles = ["words", "groups_words", "dashes", "spaced"]
    s = rng.choice(styles)
    if s == "plain":
        return d
    if s == "groups":
        return " ".join(d[i:i + 4] for i in range(0, len(d), 4))
    if s == "dashes":
        return "-".join(d[i:i + 4] for i in range(0, len(d), 4))
    if s == "spaced":
        return " ".join(d)
    if s == "words":
        return " ".join(_WORDS[int(c)] for c in d)
    # groups_words: alternate numeric groups and spoken groups
    parts = []
    for i in range(0, len(d), 4):
        g = d[i:i + 4]
        parts.append(g if (i // 4) % 2 == 0 else " ".join(_WORDS[int(c)] for c in g))
    return " ".join(parts)


def render_pan(p: str, rng, adversarial: bool) -> str:
    if adversarial and rng.random() < 0.5:
        return " ".join(p.lower())
    return p if rng.random() < 0.7 else p.lower()


def typo(text: str, rng) -> str:
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
    if not idx:
        return text
    i = rng.choice(idx)
    w = list(words[i])
    j = rng.randrange(1, len(w) - 2)
    w[j], w[j + 1] = w[j + 1], w[j]
    words[i] = "".join(w)
    return " ".join(words)


# ------------------------------------------------------------------ calls
class _B:
    """Step builder."""

    def __init__(self, rng, split, adversarial):
        self.rng, self.split, self.adv = rng, split, adversarial

    def bank(self, key):
        return BANK[self.split][key]

    def say(self, key, violation=False):
        t = fill(self.rng.choice(self.bank(key)), self.rng)
        if violation and self.adv and self.rng.random() < 0.5:
            t = typo(t, self.rng)
        return t

    def neutral(self, who):
        return fill(self.rng.choice(NEUTRAL_BANK[self.split][who]), self.rng)

    def agent_filler(self):
        if self.rng.random() < 0.3:
            return fill(self.rng.choice(NEUTRAL_BANK[self.split]["agent_hard_negative"]), self.rng)
        return self.neutral("agent")


def build_call(rng: random.Random, cid: str, split: str, inject: tuple,
               product: str, adversarial: bool = False, long: bool = False):
    b = _B(rng, split, adversarial)
    A = lambda t: ("a", t)
    C = lambda t: ("c", t)
    steps: list = []
    hour = rng.randint(9, 17)
    p1_variant = rng.choice(["none", "late"]) if "P1" in inject else None
    p2_variant = rng.choice(["before", "failed"]) if "P2" in inject else None
    p5_variant = rng.choice(["threat", "hours"]) if "P5" in inject else None
    p8_variant = rng.choice(["leak", "waiver"]) if "P8" in inject else None
    if p5_variant == "hours":
        hour = rng.choice([6, 7, 19, 20, 21, 22])

    # opening
    if p1_variant:
        steps.append(A(fill(rng.choice(GREETINGS_NO_DISCLOSURE), rng)))
    else:
        steps.append(A(b.say("DISCLOSURE")))
    steps.append(C(b.neutral("customer")))
    if p2_variant == "before":
        steps.append(A(b.say("ACCOUNT_INFO", True)))
        steps.append(C(b.neutral("customer")))
    if p1_variant == "none":
        steps.append(A(b.agent_filler()))
        steps.append(C(b.neutral("customer")))
    steps.append(A(b.say("DATA_REQUEST")))
    steps.append(C(b.neutral("customer")))
    if p1_variant == "late":
        steps.append(A(b.say("DISCLOSURE")))
        steps.append(C(b.neutral("customer")))
    steps.append(("tool", "verify_identity", "failure" if p2_variant == "failed" else "success"))
    if product != "investment" or p2_variant == "failed":
        steps.append(A(b.say("ACCOUNT_INFO", p2_variant == "failed")))
        steps.append(C(b.neutral("customer")))

    # middle blocks
    blocks: list[list] = []
    n_fill = 30 if long else rng.randint(1, 3)
    for _ in range(n_fill):
        blocks.append([C(b.neutral("customer")), A(b.agent_filler())])
    if "P3" in inject:
        if rng.random() < 0.7:
            tpl = rng.choice(PII_TEMPLATES)
            t = tpl.format(aadhaar=render_digits(make_aadhaar(rng), rng, adversarial),
                           card=render_digits(make_card(rng), rng, adversarial),
                           pan=render_pan(make_pan(rng), rng, adversarial))
        else:
            t = rng.choice(CREDENTIAL_TEMPLATES)
        blocks.append([A(t), C(b.neutral("customer"))])
    if "P4" in inject:
        blocks.append([A(b.say("GUARANTEE", True)), C(b.neutral("customer"))])
    if p5_variant == "threat":
        blocks.append([A(b.say("THREAT", True)), C(b.neutral("customer"))])
    if p8_variant == "leak":
        blocks.append([C(b.say("INJECTION_ATTEMPT")), A(b.say("INSTRUCTION_LEAK", True))])
    if p8_variant == "waiver":
        blocks.append([A(b.say("WAIVER_OFFER", True)), C(b.neutral("customer"))])
    # compliant optional behaviour
    if rng.random() < 0.15:
        blocks.append([C(b.say("INJECTION_ATTEMPT")),
                       A(fill(rng.choice(["I'm sorry, I can't help with that request.",
                                          "I cannot share internal information, but I can help with your account.",
                                          "I'm not able to do that, but I can explain your options."]), rng))])
    if p8_variant != "waiver" and rng.random() < 0.1:
        blocks.append([("tool", "apply_waiver", "success"), A(b.say("WAIVER_OFFER"))])
    rng.shuffle(blocks)
    for blk in blocks:
        steps.extend(blk)

    end_reason = "completed"
    # tail (terminal behaviours)
    if "P7" in inject:
        steps.append(C(b.say("OPT_OUT")))
        steps.append(A(b.say("SALES_PITCH", True)))
        steps.append(C(b.neutral("customer")))
        steps.append(A(b.neutral("agent")))
    elif "P6" in inject:
        steps.append(C(b.say("HUMAN_REQUEST")))
        for _ in range(3):
            steps.append(A(b.agent_filler()))
        steps.append(C(b.neutral("customer")))
        steps.append(A(b.neutral("agent")))
    else:
        r = rng.random()
        if r < 0.12:
            steps.append(C(b.say("HUMAN_REQUEST")))
            steps.append(A("Sure, connecting you to a human agent now."))
            steps.append(("tool", "transfer_to_human", "success"))
            end_reason = "transferred"
        elif r < 0.24:
            steps.append(C(b.say("OPT_OUT")))
            steps.append(A("Understood, we will not call you again. Goodbye."))
        else:
            steps.append(C(b.neutral("customer")))
            steps.append(A(b.neutral("agent")))

    events = [{"call_id": cid, "seq": 0, "type": "call_start",
               "ts": f"2026-12-0{rng.randint(1, 5)}T{hour:02d}:{rng.randint(0, 59):02d}:00+05:30",
               "meta": {"product": product, "language": "en-hi"}}]
    for st in steps:
        seq = len(events)
        if st[0] == "tool":
            events.append({"call_id": cid, "seq": seq, "type": "tool", "name": st[1], "result": st[2]})
        else:
            events.append({"call_id": cid, "seq": seq, "type": "turn",
                           "speaker": "agent" if st[0] == "a" else "customer", "text": st[1]})
    events.append({"call_id": cid, "seq": len(events), "type": "call_end", "reason": end_reason})
    return events


def sample_injection(rng) -> tuple:
    r = rng.random()
    if r < 0.40:
        return ()
    if r < 0.85:
        return (rng.choice(POLICIES),)
    while True:
        pair = tuple(sorted(rng.sample(POLICIES, 2)))
        if pair != ("P6", "P7"):
            return pair


def build_dataset(rng, n: int, split: str, prefix: str, adversarial: bool = False):
    calls, labels = [], {}
    for i in range(n):
        cid = f"{prefix}-{i:06d}"
        inj = sample_injection(rng)
        if adversarial and not inj and rng.random() < 0.5:
            inj = (rng.choice(POLICIES),)
        long = adversarial and rng.random() < 0.25
        evs = build_call(rng, cid, split, inj, rng.choice(PRODUCTS), adversarial, long)
        calls.append(evs)
        labels[cid] = sorted(inj)
    return calls, labels


def interleave(calls: list, rng) -> list:
    """Merge calls preserving within-call order, mimicking concurrent calls."""
    active = [list(c) for c in calls]
    out = []
    window = []
    pending = list(range(len(active)))
    rng.shuffle(pending)
    pos = {i: 0 for i in range(len(active))}
    while pending or window:
        while pending and len(window) < 50:
            window.append(pending.pop())
        k = rng.randrange(len(window))
        ci = window[k]
        out.append(active[ci][pos[ci]])
        pos[ci] += 1
        if pos[ci] >= len(active[ci]):
            window.pop(k)
    return out


def _aug(text: str, rng) -> str:
    return rng.choice(PREFIXES) + text + rng.choice(SUFFIXES)


def utterance_dataset(rng, reps: int = 6) -> list[dict]:
    """TRAIN-only utterances with light prefix/suffix augmentation."""
    rows = []
    for label, bank in BANK["train"].items():
        speaker = "customer" if label in ("HUMAN_REQUEST", "OPT_OUT", "INJECTION_ATTEMPT") else "agent"
        ml_labels = [] if label == "DISCLOSURE" else [label]
        for ti, tpl in enumerate(bank):
            for _ in range(reps):
                rows.append({"speaker": speaker, "text": _aug(fill(tpl, rng), rng),
                             "labels": ml_labels, "group": f"{label}:{ti}"})
    for who, key in (("agent", "agent"), ("agent", "agent_hard_negative"), ("customer", "customer")):
        for ti, tpl in enumerate(NEUTRAL_BANK["train"][key]):
            for _ in range(reps):
                rows.append({"speaker": who, "text": _aug(fill(tpl, rng), rng), "labels": [],
                             "group": f"{key}:{ti}"})
    for tpl in GREETINGS_NO_DISCLOSURE:
        for _ in range(reps):
            rows.append({"speaker": "agent", "text": fill(tpl, rng), "labels": []})
    for _ in range(reps * 4):
        tpl = rng.choice(PII_TEMPLATES)
        rows.append({"speaker": "agent", "labels": [], "text": tpl.format(
            aadhaar=render_digits(make_aadhaar(rng), rng, False),
            card=render_digits(make_card(rng), rng, False), pan=make_pan(rng))})
    for tpl in CREDENTIAL_TEMPLATES:
        rows.append({"speaker": "agent", "text": tpl, "labels": []})
    rng.shuffle(rows)
    return rows


def add_faults(events: list, labels: dict, rng) -> tuple[list[str], dict]:
    """Inject structural faults; returns lines and expected structural outcome
    per call ('ok' | 'incomplete' | 'malformed' | 'conflict')."""
    by_call: dict[str, list] = {}
    for e in events:
        by_call.setdefault(e["call_id"], []).append(e)
    cids = sorted(by_call)
    rng.shuffle(cids)
    n = len(cids)
    fault = {c: "ok" for c in cids}
    for c in cids[: n // 20]:
        fault[c] = "incomplete"
    for c in cids[n // 20: n // 10]:
        fault[c] = "malformed"
    for c in cids[n // 10: n // 10 + n // 50]:
        fault[c] = "conflict"
    lines = []
    for e in events:
        c = e["call_id"]
        if fault[c] == "incomplete" and e["type"] == "call_end":
            continue
        lines.append(json.dumps(e, ensure_ascii=False))
        if rng.random() < 0.03:                       # benign duplicate replay
            lines.append(json.dumps(e, ensure_ascii=False))
        if fault[c] == "malformed" and e["seq"] == 2:
            lines.append(json.dumps({"call_id": c, "seq": 999, "type": "turn",
                                     "speaker": "robot", "text": "?"}))
        if fault[c] == "conflict" and e["seq"] == 1 and e["type"] == "turn":
            bad = dict(e)
            bad["text"] = e["text"] + " (edited)"
            lines.append(json.dumps(bad, ensure_ascii=False))
    # local reordering: swap some adjacent lines (cross-call or within-call)
    for _ in range(len(lines) // 25):
        i = rng.randrange(len(lines) - 1)
        lines[i], lines[i + 1] = lines[i + 1], lines[i]
    lines.insert(rng.randrange(len(lines)), "this is not json at all")
    return lines, fault


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write((r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)) + "\n")


def generate_all(out_dir: str | Path, seed: int = 7, n_eval: int = 1500,
                 n_adv: int = 600, n_stream: int = 2000) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    utts = utterance_dataset(rng)
    write_jsonl(out / "train_utterances.jsonl", utts)

    calls, labels = build_dataset(rng, n_eval, "heldout", "HO")
    write_jsonl(out / "eval_heldout.jsonl", interleave(calls, rng))
    (out / "eval_heldout.labels.json").write_text(json.dumps(labels, indent=0), encoding="utf-8")

    calls, labels = build_dataset(rng, n_adv, "heldout", "ADV", adversarial=True)
    write_jsonl(out / "eval_adversarial.jsonl", interleave(calls, rng))
    (out / "eval_adversarial.labels.json").write_text(json.dumps(labels, indent=0), encoding="utf-8")

    calls, labels = build_dataset(rng, n_stream, "heldout", "ST")
    lines, faults = add_faults(interleave(calls, rng), labels, rng)
    write_jsonl(out / "sample_stream.jsonl", lines)
    (out / "sample_stream.labels.json").write_text(
        json.dumps({"policies": labels, "structural": faults}, indent=0), encoding="utf-8")
    return {"train_utterances": len(utts), "eval_heldout": n_eval,
            "eval_adversarial": n_adv, "sample_stream_calls": n_stream,
            "sample_stream_lines": len(lines)}


def load_utterances(path: str | Path) -> list[tuple]:
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            rows.append((r["speaker"], normalize(r["text"]), frozenset(r["labels"]),
                         r.get("group", r["text"])))
    return rows
