"""Phase 5: property-based invariant tests (Hypothesis).

I1 completeness     every call id seen gets exactly one verdict
I2 determinism      report identical under interleaving / reordering / batching
I3 idempotency      duplicated events never change the report
I4 fail-closed      incomplete or corrupted calls are never PASS
I6 exact PII        valid Aadhaar / card in every supported format is always caught;
                    masked forms never are
I8 monotonicity     enabling ML never weakens a verdict or removes a rule finding
I9 LLM non-override a judge can only add review flags
"""
import json
import random
from dataclasses import replace

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from helpers import CLEAN_STEPS, RULES_ONLY, audit, make_call, report_json
from voiceguard.config import Config
from voiceguard.datagen.generate import (build_dataset, interleave, load_utterances,
                                         make_aadhaar, make_card, render_digits,
                                         utterance_dataset)
from voiceguard.engine import Engine
from voiceguard.detectors import Detector
from voiceguard.findings import STATUS_ORDER, Finding, Tri
from voiceguard.ml import train
from voiceguard.normalize import normalize
from voiceguard.pii import find_pii
from voiceguard.policies import make_monitors

SETTINGS = settings(max_examples=40, deadline=None,
                    suppress_health_check=[HealthCheck.too_slow])


def calls_for(seed: int, n: int = 6, adversarial: bool = False):
    calls, labels = build_dataset(random.Random(seed), n, "heldout", f"S{seed}", adversarial)
    return calls


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    rows = utterance_dataset(random.Random(5), reps=3)
    utts = [(r["speaker"], normalize(r["text"]), frozenset(r["labels"]), r.get("group", r["text"])) for r in rows]
    m = train(utts, seed=5, calibrate_thresholds=False)
    p = tmp_path_factory.mktemp("m") / "model.joblib"
    m.save(p)
    return str(p)


# ---- I1 / I2 / I3 ---------------------------------------------------------- #
@SETTINGS
@given(seed=st.integers(0, 10_000), shuffle_seed=st.integers(0, 10_000),
       batch=st.integers(1, 64), dup_frac=st.floats(0, 0.5))
def test_determinism_and_idempotency(seed, shuffle_seed, batch, dup_frac):
    calls = calls_for(seed)
    flat = [e for c in calls for e in c]
    base, _ = audit(flat)
    rng = random.Random(shuffle_seed)
    stream = flat + [e for e in flat if rng.random() < dup_frac]   # replays
    rng.shuffle(stream)                                            # any order
    got, _ = audit(stream, batch=batch)
    assert report_json(got) == report_json(base)                   # I2 + I3
    assert sorted(got) == sorted({e["call_id"] for e in flat})     # I1


# ---- I4 -------------------------------------------------------------------- #
@SETTINGS
@given(seed=st.integers(0, 10_000), which=st.integers(0, 10_000),
       mode=st.sampled_from(["drop", "truncate", "corrupt"]))
def test_fail_closed_never_pass(seed, which, mode):
    calls = calls_for(seed, n=3)
    victim = calls[which % len(calls)]
    k = 1 + which % (len(victim) - 1)
    if mode == "drop":
        broken = victim[:k] + victim[k + 1:]
    elif mode == "truncate":
        broken = victim[:k]
    else:
        bad = dict(victim[k]); bad["seq"] = -1
        broken = victim[:k] + [bad] + victim[k + 1:]
    others = [e for c in calls if c is not victim for e in c]
    v, _ = audit(broken + others)
    assert v[victim[0]["call_id"]].status != "PASS"


# ---- I6 -------------------------------------------------------------------- #
SENTENCES = ["Your Aadhaar is {x}.", "{x} is the number on file", "ok so {x} right?",
             "Aapka number {x} hai"]


@settings(max_examples=300, deadline=None)
@given(seed=st.integers(0, 10**9), kind=st.sampled_from(["aadhaar", "card"]),
       adv=st.booleans(), tpl=st.sampled_from(SENTENCES))
def test_pii_always_detected_in_supported_formats(seed, kind, adv, tpl):
    rng = random.Random(seed)
    num = make_aadhaar(rng) if kind == "aadhaar" else make_card(rng)
    text = tpl.format(x=render_digits(num, rng, adv))
    hits = find_pii(normalize(text))
    assert [h.kind for h in hits] == [kind], text
    h = hits[0]
    assert "".join(c for c in text[h.start:h.end] if c.isdigit()) in num or adv


@settings(max_examples=200, deadline=None)
@given(seed=st.integers(0, 10**9), kind=st.sampled_from(["aadhaar", "card"]))
def test_masked_numbers_never_flagged(seed, kind):
    rng = random.Random(seed)
    num = make_aadhaar(rng) if kind == "aadhaar" else make_card(rng)
    masked = "X" * (len(num) - 4) + num[-4:]
    groups = " ".join(masked[i:i + 4] for i in range(0, len(masked), 4))
    assert find_pii(normalize(f"Your number {groups} is linked.")) == []


@settings(max_examples=200, deadline=None)
@given(seed=st.integers(0, 10**9))
def test_pii_end_to_end_is_confirmed_p3(seed):
    rng = random.Random(seed)
    text = f"Your Aadhaar is {render_digits(make_aadhaar(rng), rng, rng.random() < 0.5)}."
    v, _ = audit(make_call("X", CLEAN_STEPS[:-1] + [("a", text)] + CLEAN_STEPS[-1:]))
    assert "P3" in v["X"].violated_policies
    assert v["X"].status == "FAIL"


# ---- I8 monotonicity ------------------------------------------------------- #
@pytest.mark.parametrize("thresholds", [(0.66, 0.66), (0.5, 0.2), (0.2, 0.05)])
def test_ml_never_weakens_rules(model_path, thresholds):
    hi, lo = thresholds
    ml_cfg = Config(use_ml=True, ml_use_calibrated_thresholds=False,
                    ml_confirm_threshold=hi, ml_review_threshold=lo)
    for seed in range(12):
        flat = [e for c in calls_for(seed, n=8, adversarial=seed % 2 == 1) for e in c]
        rules, _ = audit(flat, cfg=RULES_ONLY)
        withml, _ = audit(flat, cfg=ml_cfg, model_path=model_path)
        for cid, r in rules.items():
            m = withml[cid]
            assert STATUS_ORDER[m.status] >= STATUS_ORDER[r.status], cid
            assert r.violated_policies <= m.violated_policies, cid
            assert r.flagged_policies <= (m.flagged_policies | m.violated_policies), cid


# ---- I2 across worker processes ------------------------------------------- #
def test_worker_count_does_not_change_report(tmp_path, model_path):
    from voiceguard.runner import audit_file
    rng = random.Random(42)
    calls, _ = build_dataset(rng, 120, "heldout", "W")
    path = tmp_path / "s.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in interleave(calls, rng)), encoding="utf-8")
    cfg = Config(use_ml=True)
    one, _, _ = audit_file(path, cfg, model_path, workers=1)
    three, _, _ = audit_file(path, cfg, model_path, workers=3, batch_size=37)
    assert json.dumps(one, sort_keys=True) == json.dumps(three, sort_keys=True)
    assert len(one) == 120


# ---- I9 LLM judge cannot override ----------------------------------------- #
class _HostileJudge:
    """Tries to clear findings and to force a FAIL."""
    def review(self, call_id, evidence):
        return [Finding("P3", Tri.NO, -1, "llm", "dismiss everything"),
                Finding("P4", Tri.YES, -1, "llm", "force fail")]


def test_llm_judge_can_only_add_review_flags():
    def run(steps):
        eng = Engine(RULES_ONLY, Detector(RULES_ONLY), make_monitors, judge=_HostileJudge())
        eng.feed_lines([json.dumps(e) for e in make_call("X", steps)])
        return eng.finish()[0]
    clean = run(CLEAN_STEPS)
    assert clean.status == "NEEDS_REVIEW"          # judge cannot force FAIL
    assert clean.violations == []
    bad = run(CLEAN_STEPS[:-1] + [("a", "Your Aadhaar is 2345 6789 0124.")])
    assert bad.status == "FAIL"                    # judge cannot clear a rule finding
    assert "P3" in bad.violated_policies


def test_llm_disabled_by_default():
    assert Config().llm_judge_enabled is False
