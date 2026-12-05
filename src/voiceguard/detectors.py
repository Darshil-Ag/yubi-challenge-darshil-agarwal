"""Per-turn feature extraction: deterministic rules + PII + (optional) local ML.

Combination (monotone, rules can never be weakened by ML):
  rule hit                      -> YES   (source=rule)
  else ml_score >= confirm_thr  -> YES   (source=ml)
  else ml_score >= review_thr   -> MAYBE (source=ml)
  else                          -> absent (NO)

Some labels are deliberately RULE-ONLY:
  * DISCLOSURE      - an obligation "satisfier". Obligations may only be
                      satisfied by deterministic evidence, so ML can never
                      clear a violation (monotonicity invariant).
  * CREDENTIAL_ASK  - exact pattern policy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .config import Config
from .findings import Tri
from .normalize import normalize
from .pii import PiiHit, find_pii
from .rules import match_rules

RULE_ONLY_LABELS = {"DISCLOSURE", "CREDENTIAL_ASK"}


@dataclass(frozen=True)
class LabelHit:
    tri: Tri
    source: str
    score: Optional[float]
    span: tuple


@dataclass
class TurnFeatures:
    labels: dict = field(default_factory=dict)   # label -> LabelHit
    pii: list = field(default_factory=list)      # list[PiiHit]
    error: Optional[str] = None

    def get(self, label: str) -> Tri:
        h = self.labels.get(label)
        return h.tri if h is not None else Tri.NO

    def hit(self, label: str) -> Optional[LabelHit]:
        return self.labels.get(label)


class Detector:
    def __init__(self, cfg: Config, model=None):
        self.cfg = cfg
        self.model = model if cfg.use_ml else None

    def thresholds(self) -> tuple[float, float]:
        """Config thresholds, unless the config opts into the model's
        cross-validated thresholds (default)."""
        mt = getattr(self.model, "thresholds", None) or {}
        if self.cfg.ml_use_calibrated_thresholds and "confirm" in mt:
            return mt["confirm"], mt["review"]
        return self.cfg.ml_confirm_threshold, self.cfg.ml_review_threshold

    def analyze_batch(self, events: list) -> list[TurnFeatures]:
        feats: list[TurnFeatures] = []
        norms: list[str] = []
        for ev in events:
            f = TurnFeatures()
            try:
                norm = normalize(ev.text)
                norms.append(norm)
                for h in match_rules(norm, ev.speaker):
                    f.labels[h.label] = LabelHit(Tri.YES, "rule", None, (h.start, h.end))
                if ev.speaker == "agent":
                    f.pii = find_pii(norm)
            except Exception as exc:  # fail closed: recorded on the call
                norms.append("")
                f.error = f"rules:{type(exc).__name__}"
            feats.append(f)
        if self.model is not None and events:
            try:
                scores = self.model.score_batch(
                    [ev.speaker for ev in events], norms)
            except Exception as exc:
                for f in feats:
                    f.error = f.error or f"ml:{type(exc).__name__}"
                return feats
            hi, lo = self.thresholds()
            for ev, f, sc in zip(events, feats, scores):
                full = (0, len(ev.text))
                for label, p in sc.items():
                    if label in RULE_ONLY_LABELS or label in f.labels:
                        continue
                    if p >= hi:
                        f.labels[label] = LabelHit(Tri.YES, "ml", p, full)
                    elif p >= lo:
                        f.labels[label] = LabelHit(Tri.MAYBE, "ml", p, full)
        return feats
