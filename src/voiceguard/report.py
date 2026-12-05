"""Report writers: verdicts.jsonl, summary.json and a static HTML dashboard."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .config import Config
from .policies import POLICY_TITLES


def write_reports(out_dir, verdicts: list[dict], stats, timing: dict, cfg: Config) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "verdicts.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for v in verdicts:  # already sorted by call_id -> deterministic file
            fh.write(json.dumps(v, sort_keys=True, ensure_ascii=False) + "\n")
    status = Counter(v["status"] for v in verdicts)
    pol_fail = Counter(p["policy"] for v in verdicts for p in v["violations"])
    pol_review = Counter(p["policy"] for v in verdicts for p in v["review_flags"])
    reasons = Counter(r.split(":")[0] for v in verdicts for r in v["review_reasons"])
    sev = Counter(v["severity"] for v in verdicts if v["severity"])
    summary = {
        "calls": len(verdicts),
        "status_counts": {k: status.get(k, 0) for k in ("PASS", "FAIL", "NEEDS_REVIEW")},
        "severity_counts": dict(sorted(sev.items())),
        "violations_by_policy": {p: pol_fail.get(p, 0) for p in POLICY_TITLES},
        "review_flags_by_policy": {p: pol_review.get(p, 0) for p in POLICY_TITLES},
        "structural_review_reasons": dict(sorted(reasons.items())),
        "ingestion": stats.to_dict(),
        "timing": timing,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.to_dict().items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


MAX_EXPLORER_CALLS = 3000


def write_dashboard(out_dir, summary: dict, metrics: dict | None = None) -> Path:
    """Render the self-contained dashboard (no network, no external assets).
    Data is embedded as JSON; '</' is escaped so text cannot close the script tag."""
    from .config import Config
    out = Path(out_dir)
    verdicts = [json.loads(l) for l in (out / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()]
    flagged = [v for v in verdicts if v["status"] != "PASS"]
    flagged.sort(key=lambda v: ({"FAIL": 0, "NEEDS_REVIEW": 1}[v["status"]],
                                {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2}.get(v["severity"], 3),
                                v["call_id"]))
    for v in flagged:
        v["conflict_withheld"] = "conflicting_duplicate_seq" in v["review_reasons"]
    payload = {
        "summary": summary,
        "metrics": metrics or {},
        "titles": POLICY_TITLES,
        "severities": dict(Config().severities) | dict(
            (k, v) for k, v in (summary.get("config", {}).get("severities") or [])),
        "calls": flagged[:MAX_EXPLORER_CALLS],
        "truncated": len(flagged) > MAX_EXPLORER_CALLS,
    }
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", r"<\/")
    template = (Path(__file__).parent / "dashboard_template.html").read_text(encoding="utf-8")
    path = out / "dashboard.html"
    path.write_text(template.replace("__DATA__", blob), encoding="utf-8")
    return path
