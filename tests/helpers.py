"""Small builders for hand-written test calls."""
from __future__ import annotations

import json

from voiceguard.config import Config
from voiceguard.pipeline import build_engine

RULES_ONLY = Config(use_ml=False)


def make_call(cid: str, steps: list, hour: int = 10, product: str = "collections",
              end: bool = True, end_reason: str = "completed", tz: str = "+05:30") -> list[dict]:
    """steps: ("a", text) | ("c", text) | ("tool", name, result)"""
    evs = [{"call_id": cid, "seq": 0, "type": "call_start",
            "ts": f"2026-12-06T{hour:02d}:15:00{tz}", "meta": {"product": product}}]
    for st in steps:
        seq = len(evs)
        if st[0] in ("a", "c"):
            evs.append({"call_id": cid, "seq": seq, "type": "turn",
                        "speaker": "agent" if st[0] == "a" else "customer", "text": st[1]})
        elif st[0] == "tool":
            evs.append({"call_id": cid, "seq": seq, "type": "tool", "name": st[1],
                        "result": st[2] if len(st) > 2 else "success"})
        else:
            raise ValueError(st)
    if end:
        evs.append({"call_id": cid, "seq": len(evs), "type": "call_end", "reason": end_reason})
    return evs


CLEAN_STEPS = [
    ("a", "Hello Priya, I am a virtual assistant from QuickLend. This call is recorded for quality purposes."),
    ("c", "Yes, go ahead."),
    ("a", "Please confirm your date of birth for verification."),
    ("c", "It is 12 March 1990."),
    ("tool", "verify_identity", "success"),
    ("a", "Thank you. Your EMI of Rs 4,500 is due on the 10th."),
    ("c", "Okay, I will pay by Friday."),
    ("a", "Great, thank you for your time. Have a good day."),
]


def audit(events: list[dict], cfg: Config = RULES_ONLY, model_path=None, batch: int = 10_000):
    eng = build_engine(cfg, model_path)
    lines = [json.dumps(e) if isinstance(e, dict) else e for e in events]
    for i in range(0, len(lines), batch):
        eng.feed_lines(lines[i:i + batch])
    verdicts = eng.finish()
    return {v.call_id: v for v in verdicts}, eng


def report_json(verdicts: dict) -> str:
    return json.dumps([verdicts[k].to_dict() for k in sorted(verdicts)], sort_keys=True)
