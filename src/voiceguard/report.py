"""Report writers: verdicts.jsonl, summary.json and a static HTML dashboard."""
from __future__ import annotations

import html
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


def _bar_rows(d: dict, total: int, color: str) -> str:
    rows = []
    for p, n in d.items():
        pct = 100.0 * n / total if total else 0.0
        rows.append(
            f"<tr><td>{p}</td><td>{html.escape(POLICY_TITLES.get(p, p))}</td>"
            f"<td class=num>{n}</td><td><div class=bar><span style='width:{pct:.1f}%;"
            f"background:{color}'></span></div></td></tr>")
    return "\n".join(rows)


def _metrics_rows(m: dict) -> str:
    if not m:
        return "<tr><td colspan=7>not available</td></tr>"
    rows = []
    for p, r in m["per_policy"].items():
        f = lambda x: "–" if x is None else f"{x:.3f}"
        rows.append(f"<tr><td>{p}</td><td>{html.escape(POLICY_TITLES[p])}</td>"
                    f"<td class=num>{r['support']}</td><td class=num>{f(r['precision'])}</td>"
                    f"<td class=num>{f(r['recall'])}</td><td class=num>{f(r['f1'])}</td>"
                    f"<td class=num>{f(r['flagged_recall'])}</td></tr>")
    return "\n".join(rows)


def write_dashboard(out_dir, summary: dict, metrics: dict | None = None) -> Path:
    out = Path(out_dir)
    verdicts = [json.loads(l) for l in (out / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()]
    total = summary["calls"]
    sc = summary["status_counts"]
    examples = [v for v in verdicts if v["status"] == "FAIL"][:40]
    ex_rows = []
    for v in examples:
        for p in v["violations"]:
            e = p["evidence"][0]
            ex_rows.append(
                f"<tr><td><code>{html.escape(v['call_id'])}</code></td><td>{v['severity']}</td>"
                f"<td>{p['policy']}</td><td>{html.escape(e['message'])}</td>"
                f"<td>{e['source']}</td><td class=snip>{html.escape(e.get('snippet', ''))[:160]}</td></tr>")
    review = [v for v in verdicts if v["status"] == "NEEDS_REVIEW"][:25]
    rv_rows = "\n".join(
        f"<tr><td><code>{html.escape(v['call_id'])}</code></td>"
        f"<td>{html.escape(', '.join(v['review_reasons']) or '-')}</td>"
        f"<td>{html.escape(', '.join(p['policy'] for p in v['review_flags']) or '-')}</td></tr>"
        for v in review)
    held = (metrics or {}).get("eval_heldout", {}).get("rules_plus_ml")
    adv = (metrics or {}).get("eval_adversarial", {}).get("rules_plus_ml")
    timing = summary["timing"]
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>VoiceGuard audit report</title>
<style>
:root{{--bg:#fafaf9;--fg:#1c1917;--muted:#78716c;--card:#fff;--line:#e7e5e4;
--pass:#15803d;--fail:#b91c1c;--rev:#b45309}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1c1917;--fg:#f5f5f4;--muted:#a8a29e;
--card:#292524;--line:#44403c;--pass:#4ade80;--fail:#f87171;--rev:#fbbf24}}}}
body{{margin:0;font:14px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg)}}
main{{max-width:1100px;margin:0 auto;padding:28px 20px}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:16px;margin:28px 0 10px}}
.muted{{color:var(--muted)}} .grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}}
.big{{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums}}
table{{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}}
td,th{{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{font-weight:600;color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.03em}}
.num{{text-align:right;font-variant-numeric:tabular-nums}} .snip{{font-family:ui-monospace,monospace;font-size:12px}}
.bar{{height:8px;background:var(--line);border-radius:4px;min-width:120px}} .bar span{{display:block;height:8px;border-radius:4px}}
</style></head><body><main>
<h1>VoiceGuard audit report</h1>
<div class=muted>{total} calls · {summary['ingestion']['lines']} input lines ·
{timing['turns']} turns in {timing['seconds']}s ({timing['turns_per_sec']} turns/s, {timing['workers']} workers)</div>
<h2>Call verdicts</h2>
<div class=grid>
<div class=card><div class=muted>Total calls</div><div class=big>{total}</div></div>
<div class=card><div class=muted>PASS</div><div class=big style="color:var(--pass)">{sc['PASS']}</div></div>
<div class=card><div class=muted>FAIL</div><div class=big style="color:var(--fail)">{sc['FAIL']}</div></div>
<div class=card><div class=muted>NEEDS_REVIEW</div><div class=big style="color:var(--rev)">{sc['NEEDS_REVIEW']}</div></div>
</div>
<h2>Confirmed violations by policy (calls)</h2>
<table><tr><th>ID</th><th>Policy</th><th class=num>Calls</th><th>Share of calls</th></tr>
{_bar_rows(summary['violations_by_policy'], total, 'var(--fail)')}</table>
<h2>Review flags by policy (calls)</h2>
<table><tr><th>ID</th><th>Policy</th><th class=num>Calls</th><th>Share of calls</th></tr>
{_bar_rows(summary['review_flags_by_policy'], total, 'var(--rev)')}</table>
<h2>Ingestion &amp; structural integrity</h2>
<table><tr><th>Metric</th><th class=num>Value</th></tr>
{''.join(f"<tr><td>{html.escape(k)}</td><td class=num>{v}</td></tr>" for k, v in summary['ingestion'].items())}
{''.join(f"<tr><td>review reason: {html.escape(k)}</td><td class=num>{v}</td></tr>" for k, v in summary['structural_review_reasons'].items())}
</table>
<h2>Accuracy on held-out synthetic calls (rules + ML)</h2>
<p class=muted>Synthetic data built from phrasings never used in training. Strict = confirmed (FAIL) findings only; flagged recall also counts NEEDS_REVIEW flags.</p>
<table><tr><th>ID</th><th>Policy</th><th class=num>Support</th><th class=num>Precision</th><th class=num>Recall</th><th class=num>F1</th><th class=num>Flagged recall</th></tr>
{_metrics_rows(held)}</table>
<h2>Accuracy on adversarial set (rules + ML)</h2>
<table><tr><th>ID</th><th>Policy</th><th class=num>Support</th><th class=num>Precision</th><th class=num>Recall</th><th class=num>F1</th><th class=num>Flagged recall</th></tr>
{_metrics_rows(adv)}</table>
<h2>Sample confirmed violations (with evidence)</h2>
<table><tr><th>Call</th><th>Severity</th><th>Policy</th><th>Finding</th><th>Source</th><th>Evidence</th></tr>
{''.join(ex_rows) or '<tr><td colspan=6>none</td></tr>'}</table>
<h2>Sample NEEDS_REVIEW calls</h2>
<table><tr><th>Call</th><th>Structural reasons</th><th>Uncertain policies</th></tr>
{rv_rows or '<tr><td colspan=3>none</td></tr>'}</table>
</main></body></html>"""
    path = out / "dashboard.html"
    path.write_text(page, encoding="utf-8")
    return path
