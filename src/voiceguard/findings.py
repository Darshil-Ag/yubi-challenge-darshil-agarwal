"""Three-valued findings, bounded evidence storage and verdict construction.

Tri-state (Kleene) logic:  NO < MAYBE < YES
  * YES   -> confirmed violation  -> call FAIL
  * MAYBE -> uncertain            -> call NEEDS_REVIEW (never PASS)
  * NO    -> nothing recorded

Sources:
  * "rule"  deterministic regex / checksum / metadata / tool-event evidence
  * "ml"    local classifier
  * "llm"   optional judge (coerced to MAYBE; can only add review flags)

Non-override guarantee: the evidence store is append-only. Nothing in the
system can delete or downgrade a finding once recorded, so a deterministic
violation can never be cleared by an ML or LLM prediction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional


class Tri(IntEnum):
    NO = 0
    MAYBE = 1
    YES = 2

    def __and__(self, other: "Tri") -> "Tri":  # type: ignore[override]
        return Tri(min(int(self), int(other)))

    def __or__(self, other: "Tri") -> "Tri":  # type: ignore[override]
        return Tri(max(int(self), int(other)))

    def __invert__(self) -> "Tri":  # type: ignore[override]
        return Tri(2 - int(self))


STATUS_ORDER = {"PASS": 0, "NEEDS_REVIEW": 1, "FAIL": 2}


@dataclass(frozen=True)
class Finding:
    policy: str
    tri: Tri
    seq: int                 # event seq that triggered it (-1 = call level)
    source: str              # rule | ml | llm | metadata | tool
    message: str
    span: Optional[tuple] = None   # (start, end) into the turn's original text
    snippet: str = ""
    score: Optional[float] = None

    def to_dict(self) -> dict:
        d = {
            "policy": self.policy,
            "seq": self.seq,
            "source": self.source,
            "message": self.message,
        }
        if self.span is not None:
            d["span"] = list(self.span)
            d["snippet"] = self.snippet
        if self.score is not None:
            d["score"] = self.score
        return d


class EvidenceStore:
    """Append-only, bounded evidence storage kept separate from monitor state.

    Per policy and per tri level we keep a count plus the first K findings in
    arrival (= seq) order. Confirmed and review evidence are stored in separate
    buckets so review evidence can never crowd out confirmed evidence.
    """

    def __init__(self, cap: int):
        self.cap = cap
        self._items: dict[tuple, list] = {}
        self._counts: dict[tuple, int] = {}

    def add(self, f: Finding) -> None:
        if f.tri == Tri.NO:
            return
        key = (f.policy, int(f.tri))
        self._counts[key] = self._counts.get(key, 0) + 1
        bucket = self._items.setdefault(key, [])
        if len(bucket) < self.cap:
            bucket.append(f)

    def summary(self, tri: Tri) -> list[dict]:
        out = []
        for (policy, t), items in sorted(self._items.items()):
            if t != int(tri):
                continue
            out.append({
                "policy": policy,
                "count": self._counts[(policy, t)],
                "evidence": [i.to_dict() for i in items],
            })
        return out

    def policies(self, tri: Tri) -> set[str]:
        return {p for (p, t) in self._items if t == int(tri)}

    def total(self) -> int:
        return sum(self._counts.values())


@dataclass
class Verdict:
    call_id: str
    status: str
    violations: list = field(default_factory=list)     # confirmed (YES)
    review_flags: list = field(default_factory=list)   # uncertain (MAYBE)
    review_reasons: list = field(default_factory=list) # structural problems
    severity: Optional[str] = None
    turns: int = 0
    complete: bool = False

    def to_dict(self) -> dict:
        return {
            "call_id": self.call_id,
            "status": self.status,
            "severity": self.severity,
            "complete": self.complete,
            "turns": self.turns,
            "violations": self.violations,
            "review_flags": self.review_flags,
            "review_reasons": self.review_reasons,
        }

    @property
    def violated_policies(self) -> set[str]:
        return {v["policy"] for v in self.violations}

    @property
    def flagged_policies(self) -> set[str]:
        return {v["policy"] for v in self.review_flags}


SEVERITY_RANK = {"MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


def decide_status(has_confirmed: bool, has_review_flags: bool, has_structural: bool) -> str:
    """The single place where call status is decided.

    FAIL if any confirmed violation; otherwise NEEDS_REVIEW if anything is
    uncertain or structurally wrong; PASS only when the call is complete,
    well-formed and clean.
    """
    if has_confirmed:
        return "FAIL"
    if has_review_flags or has_structural:
        return "NEEDS_REVIEW"
    return "PASS"
