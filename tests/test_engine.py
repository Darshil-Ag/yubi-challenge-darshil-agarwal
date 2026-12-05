"""Phase 1: ingestion, ordering, dedupe, finalisation, fail-closed behaviour."""
import json
import random

from helpers import CLEAN_STEPS, RULES_ONLY, audit, make_call, report_json
from voiceguard.config import Config
from voiceguard.engine import Engine
from voiceguard.detectors import Detector
from voiceguard.policies import make_monitors


def test_clean_complete_call_passes():
    v, _ = audit(make_call("C1", CLEAN_STEPS))
    assert v["C1"].status == "PASS", v["C1"].to_dict()
    assert v["C1"].complete


def test_missing_call_end_is_needs_review_not_pass():
    v, _ = audit(make_call("C1", CLEAN_STEPS, end=False))
    assert v["C1"].status == "NEEDS_REVIEW"
    assert "missing_call_end" in v["C1"].review_reasons


def test_missing_call_start_is_needs_review():
    evs = make_call("C1", CLEAN_STEPS)[1:]
    v, _ = audit(evs)
    assert v["C1"].status == "NEEDS_REVIEW"
    assert "incomplete_call" in v["C1"].review_reasons


def test_seq0_not_call_start():
    evs = make_call("C1", CLEAN_STEPS)
    evs[0] = {"call_id": "C1", "seq": 0, "type": "turn", "speaker": "agent", "text": "hi"}
    v, _ = audit(evs)
    assert v["C1"].status == "NEEDS_REVIEW"
    assert "missing_call_start" in v["C1"].review_reasons


def test_sequence_gap_is_needs_review():
    evs = make_call("C1", CLEAN_STEPS)
    del evs[3]
    v, _ = audit(evs)
    assert v["C1"].status == "NEEDS_REVIEW"
    assert "sequence_gap" in v["C1"].review_reasons


def test_identical_duplicates_are_idempotent():
    evs = make_call("C1", CLEAN_STEPS)
    base, _ = audit(evs)
    dup, eng = audit(evs + evs[2:5] + evs)
    assert report_json(base) == report_json(dup)
    assert eng.stats.duplicates == len(evs[2:5]) + len(evs)


def test_conflicting_duplicate_withholds_and_reviews():
    evs = make_call("C1", CLEAN_STEPS)
    bad = dict(evs[3]); bad["text"] = "Your Aadhaar is 2345 6789 0124"  # conflict on seq 3
    for order in (evs + [bad], [bad] + evs):
        v, _ = audit(order)
        assert v["C1"].status == "NEEDS_REVIEW"
        assert v["C1"].violations == []
        assert "conflicting_duplicate_seq" in v["C1"].review_reasons
    a, _ = audit(evs + [bad]); b, _ = audit([bad] + evs)
    assert report_json(a) == report_json(b)


def test_out_of_order_within_call_equals_in_order():
    evs = make_call("C1", CLEAN_STEPS + [("a", "Your Aadhaar is 2345 6789 0124")])
    base, _ = audit(evs)
    rng = random.Random(3)
    for _ in range(20):
        shuffled = evs[:]
        rng.shuffle(shuffled)
        got, _ = audit(shuffled)
        assert report_json(got) == report_json(base)


def test_batch_size_does_not_change_result():
    evs = make_call("C1", CLEAN_STEPS) + make_call("C2", CLEAN_STEPS, hour=22)
    base, _ = audit(evs, batch=10_000)
    for b in (1, 2, 3, 7):
        got, _ = audit(evs, batch=b)
        assert report_json(got) == report_json(base)


def test_malformed_json_attributed_to_call():
    evs = [json.dumps(e) for e in make_call("C1", CLEAN_STEPS)]
    evs.insert(4, '{"call_id": "C1", "seq": 99, "type": "turn", BROKEN')
    v, eng = audit(evs)
    assert v["C1"].status == "NEEDS_REVIEW"
    assert any(r.startswith("malformed_event") for r in v["C1"].review_reasons)
    assert eng.stats.unattributable == 0


def test_schema_violation_attributed_to_call():
    evs = make_call("C1", CLEAN_STEPS)
    evs.append({"call_id": "C1", "seq": "x", "type": "turn"})
    v, _ = audit(evs)
    assert v["C1"].status == "NEEDS_REVIEW"


def test_unattributable_line_counted_not_dropped_silently():
    evs = make_call("C1", CLEAN_STEPS) + ["garbage line", '{"seq": 1}']
    v, eng = audit(evs)
    assert eng.stats.unattributable == 2
    assert v["C1"].status == "PASS"


def test_event_after_call_end_reviewed_any_order():
    evs = make_call("C1", CLEAN_STEPS)
    extra = {"call_id": "C1", "seq": len(evs), "type": "turn", "speaker": "agent",
             "text": "Your Aadhaar is 2345 6789 0124"}
    a, _ = audit(evs + [extra])
    b, _ = audit([extra] + evs)
    assert report_json(a) == report_json(b)
    assert a["C1"].status == "NEEDS_REVIEW"
    assert "event_after_call_end" in a["C1"].review_reasons
    assert a["C1"].violations == []  # the post-end turn is never analysed


def test_multiple_call_end_is_order_independent():
    evs = make_call("C1", CLEAN_STEPS)
    early_end = {"call_id": "C1", "seq": 4, "type": "call_end", "reason": "completed"}
    evs2 = [e for e in evs if e["seq"] != 4]
    a, _ = audit(evs2 + [early_end])
    b, _ = audit([early_end] + evs2)
    assert report_json(a) == report_json(b)
    assert a["C1"].status == "NEEDS_REVIEW"


def test_turn_limit_bounds_work():
    cfg = Config(use_ml=False, max_turns_per_call=5)
    v, _ = audit(make_call("C1", CLEAN_STEPS), cfg=cfg)
    assert v["C1"].status == "NEEDS_REVIEW"
    assert "turn_limit_exceeded" in v["C1"].review_reasons


def test_reorder_buffer_overflow_fails_closed():
    cfg = Config(use_ml=False, max_reorder_buffer=2)
    evs = make_call("C1", CLEAN_STEPS)
    v, _ = audit(evs[1:] + evs[:1], cfg=cfg)  # seq 0 last -> buffer fills
    assert v["C1"].status == "NEEDS_REVIEW"
    assert "reorder_buffer_overflow" in v["C1"].review_reasons


class _BoomDetector(Detector):
    def analyze_batch(self, events):
        feats = super().analyze_batch(events)
        for f in feats:
            f.error = "rules:RuntimeError"
        return feats


def test_detector_error_fails_closed():
    eng = Engine(RULES_ONLY, _BoomDetector(RULES_ONLY), make_monitors)
    eng.feed_lines([json.dumps(e) for e in make_call("C1", CLEAN_STEPS)])
    (v,) = eng.finish()
    assert v.status == "NEEDS_REVIEW"
    assert any(r.startswith("detector_error") for r in v.review_reasons)


def test_monitor_exception_fails_closed():
    def factory(cfg):
        mons = make_monitors(cfg)
        def boom(*a, **k):
            raise RuntimeError("x")
        mons[0].on_turn = boom
        return mons
    eng = Engine(RULES_ONLY, Detector(RULES_ONLY), factory)
    eng.feed_lines([json.dumps(e) for e in make_call("C1", CLEAN_STEPS)])
    (v,) = eng.finish()
    assert v.status == "NEEDS_REVIEW"
    assert any(r.startswith("monitor_error:P1") for r in v.review_reasons)


def test_every_call_gets_exactly_one_verdict():
    evs = []
    for i in range(30):
        evs += make_call(f"C{i:02d}", CLEAN_STEPS, end=(i % 3 != 0))
    v, eng = audit(evs)
    assert sorted(v) == [f"C{i:02d}" for i in range(30)]
    assert len(eng.verdicts()) == 30


def test_eager_finalization_on_complete_call():
    eng = build = None
    from voiceguard.pipeline import build_engine
    eng = build_engine(RULES_ONLY)
    eng.feed_lines([json.dumps(e) for e in make_call("C1", CLEAN_STEPS)])
    assert eng.calls["C1"].finalized  # finalised before finish()
