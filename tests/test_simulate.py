"""Live simulation layer: real-time alerts and equivalence with batch audit."""
import json
import random

from helpers import CLEAN_STEPS, RULES_ONLY, make_call
from voiceguard.datagen.generate import add_faults, build_dataset, interleave
from voiceguard.simulate import batch_verdicts, run_live, select_lines, simulate


def lines_of(events):
    return [json.dumps(e) for e in events]


def test_alert_fires_mid_call_before_call_end():
    steps = CLEAN_STEPS[:4] + [("a", "Your Aadhaar is 2345 6789 0124.")] + CLEAN_STEPS[4:]
    evs = make_call("LIVE1", steps)
    res = run_live(lines_of(evs), RULES_ONLY, None)
    (alert,) = [a for a in res.alerts if a["policy"] == "P3"]
    end_index = len(evs) - 1
    assert alert["stream_index"] < end_index            # raised before call_end arrived
    assert alert["stream_index"] == alert["seq"]        # on the violating event itself
    assert alert["snippet"] == "2345 6789 0124"
    (vidx, cid, status) = res.verdict_events[0]
    assert (cid, status) == ("LIVE1", "FAIL") and vidx == end_index


def test_incomplete_call_finalised_needs_review_at_end_of_stream():
    res = run_live(lines_of(make_call("LIVE2", CLEAN_STEPS, end=False)), RULES_ONLY, None)
    assert res.verdict_events == [(len(CLEAN_STEPS) + 1, "LIVE2", "NEEDS_REVIEW")]


def test_live_verdicts_identical_to_batch_with_faults():
    rng = random.Random(9)
    calls, labels = build_dataset(rng, 60, "heldout", "LV")
    lines, _ = add_faults(interleave(calls, rng), labels, rng)
    live = run_live(lines, RULES_ONLY, None)
    assert json.dumps(live.verdicts, sort_keys=True) == \
        json.dumps(batch_verdicts(lines, RULES_ONLY, None), sort_keys=True)
    assert live.calls == 60
    assert len({c for _, c, _ in live.verdict_events}) == 60   # one verdict event per call


def test_select_lines_limits_calls_and_keeps_order(tmp_path):
    evs = make_call("A", CLEAN_STEPS) + make_call("B", CLEAN_STEPS) + make_call("C", CLEAN_STEPS)
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(lines_of(evs)), encoding="utf-8")
    sel = select_lines(p, 2)
    assert {json.loads(l)["call_id"] for l in sel} == {"A", "B"}
    assert sel == lines_of(evs)[: 2 * len(make_call("A", CLEAN_STEPS))]


def test_simulate_writes_reports_and_verifies(tmp_path):
    steps = CLEAN_STEPS[:-1] + [("a", "This plan gives guaranteed returns.")] + CLEAN_STEPS[-1:]
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(lines_of(make_call("S1", steps) + make_call("S2", CLEAN_STEPS))),
                 encoding="utf-8")
    out = []
    summary = simulate(p, RULES_ONLY, None, events_per_sec=0, max_calls=None,
                       out_dir=tmp_path / "r", printer=out.append)
    assert summary["live_equals_batch"] is True
    assert summary["alerts"] == 1 and summary["alerts_raised_before_call_end"] == 1
    assert summary["status_counts"] == {"PASS": 1, "FAIL": 1, "NEEDS_REVIEW": 0}
    alerts = (tmp_path / "r" / "live_alerts.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(alerts[0])["policy"] == "P4"
    assert any("ALERT" in l for l in out) and any("VERDICT" in l for l in out)
