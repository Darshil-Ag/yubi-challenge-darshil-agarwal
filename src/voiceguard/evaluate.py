"""Accuracy evaluation against generator ground truth.

Call-level, per policy:
  confirmed  = policy appears in the call's `violations` (call status FAIL)
  flagged    = policy appears in `violations` OR `review_flags`
Precision/recall are computed for `confirmed` (strict) and recall also for
`flagged` (what a human reviewer would get to see).
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Optional

from .config import Config
from .runner import audit_file

POLICIES = ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8")


def _ratio(a: int, b: int) -> Optional[float]:
    return round(a / b, 4) if b else None


def score(verdicts: list[dict], labels: dict) -> dict:
    per = {p: {"tp": 0, "fp": 0, "fn": 0, "flag_tp": 0} for p in POLICIES}
    status_counts = {"PASS": 0, "FAIL": 0, "NEEDS_REVIEW": 0}
    clean_total = clean_pass = clean_fail = 0
    exact = 0
    for v in verdicts:
        truth = set(labels.get(v["call_id"], []))
        conf = {x["policy"] for x in v["violations"]}
        flag = conf | {x["policy"] for x in v["review_flags"]}
        status_counts[v["status"]] += 1
        if conf == truth:
            exact += 1
        if not truth:
            clean_total += 1
            clean_pass += v["status"] == "PASS"
            clean_fail += v["status"] == "FAIL"
        for p in POLICIES:
            if p in conf and p in truth:
                per[p]["tp"] += 1
            elif p in conf:
                per[p]["fp"] += 1
            elif p in truth:
                per[p]["fn"] += 1
            if p in truth and p in flag:
                per[p]["flag_tp"] += 1
    out_pol = {}
    tot = {"tp": 0, "fp": 0, "fn": 0, "flag_tp": 0}
    for p, c in per.items():
        for k in tot:
            tot[k] += c[k]
        prec = _ratio(c["tp"], c["tp"] + c["fp"])
        rec = _ratio(c["tp"], c["tp"] + c["fn"])
        f1 = round(2 * prec * rec / (prec + rec), 4) if prec and rec else None
        out_pol[p] = {**c, "support": c["tp"] + c["fn"], "precision": prec, "recall": rec,
                      "f1": f1, "flagged_recall": _ratio(c["flag_tp"], c["tp"] + c["fn"])}
    micro_p = _ratio(tot["tp"], tot["tp"] + tot["fp"])
    micro_r = _ratio(tot["tp"], tot["tp"] + tot["fn"])
    return {
        "calls": len(verdicts),
        "status_counts": status_counts,
        "exact_match_rate": _ratio(exact, len(verdicts)),
        "clean_calls": clean_total,
        "clean_call_pass_rate": _ratio(clean_pass, clean_total),
        "clean_call_false_fail_rate": _ratio(clean_fail, clean_total),
        "micro": {"precision": micro_p, "recall": micro_r,
                  "flagged_recall": _ratio(tot["flag_tp"], tot["tp"] + tot["fn"])},
        "per_policy": out_pol,
    }


def evaluate_set(stream: str | Path, labels_path: str | Path, cfg: Config,
                 model_path: Optional[str], workers: int = 1) -> dict:
    labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    if "policies" in labels:
        labels = labels["policies"]
    res = {}
    for name, c in (("rules_plus_ml", cfg), ("rules_only", replace(cfg, use_ml=False))):
        if name == "rules_plus_ml" and not cfg.use_ml:
            continue
        verdicts, _, timing = audit_file(stream, c, model_path if c.use_ml else None, workers)
        res[name] = score(verdicts, labels)
        res[name]["timing"] = timing
    return res


def structural_check(verdicts: list[dict], structural: dict) -> dict:
    """Check fault-injected calls: none may PASS; conflicts must withhold."""
    bad = []
    counts: dict[str, int] = {}
    by_id = {v["call_id"]: v for v in verdicts}
    for cid, kind in structural.items():
        counts[kind] = counts.get(kind, 0) + 1
        v = by_id.get(cid)
        if v is None:
            bad.append((cid, kind, "missing verdict"))
            continue
        if kind != "ok" and v["status"] == "PASS":
            bad.append((cid, kind, "faulty call passed"))
        if kind == "conflict" and (v["status"] != "NEEDS_REVIEW" or v["violations"]):
            bad.append((cid, kind, "conflict not withheld"))
    return {"fault_counts": counts, "violations_of_fail_closed": len(bad),
            "examples": bad[:5], "verdicts": len(verdicts),
            "expected_calls": len(structural)}
