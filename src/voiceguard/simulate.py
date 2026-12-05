"""Live simulation layer: replays a JSONL event stream as if it were arriving
from production, one event at a time, and shows real-time auditing.

This is a SIMULATION of a live feed (no telephony, audio, Kafka or network).
It is purely additive: it drives the unchanged Engine through its public API
(`feed_lines` with batch size 1 and the `on_alert` callback), so the live path
and the batch `audit` path share all detection, policy and verdict logic.

What it demonstrates
  * alerts are raised the moment a violating turn is processed, i.e. mid-call,
    before the call has ended;
  * a call's verdict is emitted as soon as the call is complete;
  * incomplete calls are finalised NEEDS_REVIEW at end of stream (fail-closed);
  * the final live verdicts are identical to a batch audit of the same events.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .config import Config
from .findings import Finding
from .pipeline import build_engine
from .runner import iter_lines
from .schema import extract_call_id


@dataclass
class LiveResult:
    alerts: list = field(default_factory=list)          # one dict per real-time alert
    verdict_events: list = field(default_factory=list)  # (stream_index, call_id, status)
    verdicts: list = field(default_factory=list)        # final verdict dicts, sorted
    events_fed: int = 0
    calls: int = 0
    seconds: float = 0.0
    processing_ms: list = field(default_factory=list)   # per-event processing time


def select_lines(path: str | Path, max_calls: Optional[int]) -> list[str]:
    """Keep stream order; restrict to the first `max_calls` distinct call ids.
    Lines whose call cannot be identified are kept (the engine counts them)."""
    keep: set[str] = set()
    out: list[str] = []
    for line in iter_lines(path):
        if not line.strip():
            continue
        cid = extract_call_id(line)
        if cid is not None and cid not in keep:
            if max_calls is not None and len(keep) >= max_calls:
                continue
            keep.add(cid)
        if cid is None or cid in keep:
            out.append(line)
    return out


def run_live(lines: list[str], cfg: Config, model_path: Optional[str],
             events_per_sec: float = 0.0,
             printer: Optional[Callable[[str], None]] = None) -> LiveResult:
    """Feed events one by one through the engine. events_per_sec <= 0 means
    as fast as possible (used by tests); otherwise events are paced."""
    res = LiveResult()
    say = printer or (lambda s: None)
    current = {"index": -1, "t0": 0.0}

    def on_alert(call_id: str, f: Finding) -> None:
        latency = (time.perf_counter() - current["t0"]) * 1e3
        rec = {
            "stream_index": current["index"], "call_id": call_id, "policy": f.policy,
            "severity": cfg.severity(f.policy), "seq": f.seq, "source": f.source,
            "message": f.message, "snippet": f.snippet,
            "detect_latency_ms": round(latency, 3),
        }
        res.alerts.append(rec)
        snip = f' "{f.snippet[:70]}"' if f.snippet else ""
        say(f"  ALERT    {call_id:<14} {f.policy} {rec['severity']:<8} event #{f.seq}: "
            f"{f.message}{snip}  ({latency:.2f} ms)")

    eng = build_engine(cfg, model_path, on_alert=on_alert)
    gap = 1.0 / events_per_sec if events_per_sec > 0 else 0.0
    start = time.perf_counter()
    announced: set[str] = set()
    emitted: set[str] = set()
    for i, line in enumerate(lines):
        if gap:
            target = start + i * gap
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        cid = extract_call_id(line)
        if cid is not None and cid not in announced:
            announced.add(cid)
            say(f"  START    {cid}")
        current["index"] = i
        current["t0"] = time.perf_counter()
        eng.feed_lines([line])
        res.processing_ms.append((time.perf_counter() - current["t0"]) * 1e3)
        res.events_fed += 1
        tr = eng.calls.get(cid) if cid is not None else None
        if tr is not None and tr.finalized and cid not in emitted:
            emitted.add(cid)
            v = tr.verdict()
            res.verdict_events.append((i, cid, v.status))
            pols = ",".join(sorted(v.violated_policies)) or "-"
            say(f"  VERDICT  {cid:<14} {v.status:<12} policies: {pols}")
    # end of stream: finalise anything still open (fail-closed)
    final = eng.finish()
    for v in final:
        if v.call_id not in emitted:
            res.verdict_events.append((len(lines), v.call_id, v.status))
            say(f"  VERDICT  {v.call_id:<14} {v.status:<12} (end of stream: "
                f"{', '.join(v.review_reasons) or 'finalised'})")
    res.verdicts = [v.to_dict() for v in final]
    res.calls = len(final)
    res.seconds = time.perf_counter() - start
    return res


def batch_verdicts(lines: list[str], cfg: Config, model_path: Optional[str]) -> list[dict]:
    eng = build_engine(cfg, model_path)
    eng.feed_lines(lines)
    return [v.to_dict() for v in eng.finish()]


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, int(p * len(s)))]


def simulate(input_path: str | Path, cfg: Config, model_path: Optional[str],
             events_per_sec: float, max_calls: Optional[int], out_dir: str | Path,
             verify: bool = True, printer: Callable[[str], None] = print) -> dict:
    lines = select_lines(input_path, max_calls)
    printer(f"VoiceGuard live simulation: {len(lines)} events from {input_path} "
            f"({'max speed' if events_per_sec <= 0 else f'{events_per_sec:g} events/s'}, "
            f"ML {'on' if cfg.use_ml else 'off'})")
    printer("Simulated live feed: events are replayed one at a time in stream order.\n")
    res = run_live(lines, cfg, model_path, events_per_sec, printer)

    # an alert is "mid-call" if it fired before that call's verdict was emitted
    verdict_at = {c: i for i, c, _ in res.verdict_events}
    mid = sum(1 for a in res.alerts if a["stream_index"] < verdict_at.get(a["call_id"], 10**12))
    status = {s: sum(v["status"] == s for v in res.verdicts) for s in ("PASS", "FAIL", "NEEDS_REVIEW")}
    summary = {
        "events": res.events_fed, "calls": res.calls, "seconds": round(res.seconds, 2),
        "status_counts": status, "alerts": len(res.alerts),
        "alerts_raised_before_call_end": mid,
        "per_event_processing_ms": {
            "p50": round(_pct(res.processing_ms, 0.50), 3),
            "p95": round(_pct(res.processing_ms, 0.95), 3),
            "p99": round(_pct(res.processing_ms, 0.99), 3),
        },
    }
    if verify:
        same = json.dumps(batch_verdicts(lines, cfg, model_path), sort_keys=True) == \
            json.dumps(res.verdicts, sort_keys=True)
        summary["live_equals_batch"] = same

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "live_alerts.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for a in res.alerts:
            fh.write(json.dumps(a, ensure_ascii=False) + "\n")
    (out / "live_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    printer("\nSummary")
    printer(f"  calls {res.calls} | events {res.events_fed} | {summary['seconds']}s | "
            f"PASS {status['PASS']}  FAIL {status['FAIL']}  NEEDS_REVIEW {status['NEEDS_REVIEW']}")
    printer(f"  real-time alerts {len(res.alerts)} ({mid} raised before the call ended)")
    pe = summary["per_event_processing_ms"]
    printer(f"  per-event processing: p50 {pe['p50']} ms, p95 {pe['p95']} ms, p99 {pe['p99']} ms")
    if verify:
        printer(f"  live verdicts identical to batch audit: {'YES' if summary['live_equals_batch'] else 'NO'}")
    printer(f"  -> {out / 'live_alerts.jsonl'}, {out / 'live_summary.json'}")
    return summary
