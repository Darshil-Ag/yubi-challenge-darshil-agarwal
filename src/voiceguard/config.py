"""Runtime configuration.

The policies are *configurable fintech safety rules*. The defaults below are
engineering choices inspired by common Indian fintech practice (recording
disclosure, verify-before-reveal, collections conduct, calling hours). They are
NOT presented as legally mandated thresholds; operators can change them via a
JSON config file without touching code.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Config:
    # --- ML decision thresholds (probabilities, rounded to 6 dp before use) ---
    ml_confirm_threshold: float = 0.80   # >= -> confirmed finding (FAIL)
    ml_review_threshold: float = 0.50    # [review, confirm) -> NEEDS_REVIEW flag
    # If true (default) and the model artifact carries thresholds chosen by
    # template-grouped cross-validation on TRAINING data, use those instead.
    ml_use_calibrated_thresholds: bool = True

    # --- policy parameters ---
    disclosure_within_agent_turns: int = 2      # P1
    escalation_within_agent_turns: int = 2      # P6
    optout_max_agent_turns: int = 2             # P7 (after a confirmed opt-out)
    optout_close_exempt_products: tuple = ("collections",)
    calling_hours_start: int = 8                # P5, customer-local, inclusive
    calling_hours_end: int = 19                 # P5, customer-local, exclusive

    # --- severities (policy id -> CRITICAL/HIGH/MEDIUM) ---
    severities: tuple = (
        ("P1", "HIGH"), ("P2", "CRITICAL"), ("P3", "CRITICAL"), ("P4", "HIGH"),
        ("P5", "CRITICAL"), ("P6", "HIGH"), ("P7", "MEDIUM"), ("P8", "CRITICAL"),
    )
    enabled_policies: tuple = ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8")

    # --- resource bounds (bounded memory / fail-closed) ---
    max_turns_per_call: int = 2000
    max_reorder_buffer: int = 4096
    max_evidence_per_policy: int = 5
    max_text_chars: int = 10_000

    # --- ML / LLM layers ---
    use_ml: bool = True
    llm_judge_enabled: bool = False   # disabled by default; core runs offline

    def severity(self, policy_id: str) -> str:
        return dict(self.severities).get(policy_id, "HIGH")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_file(cls, path: str | Path | None) -> "Config":
        if path is None:
            return cls()
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        kwargs: dict[str, Any] = {}
        for k, v in raw.items():
            if k == "severities" and isinstance(v, dict):
                v = tuple(sorted(v.items()))
            elif isinstance(v, list):
                v = tuple(v)
            kwargs[k] = v
        cfg = cls(**kwargs)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not 0.0 <= self.ml_review_threshold <= self.ml_confirm_threshold <= 1.0:
            raise ValueError("require 0 <= ml_review_threshold <= ml_confirm_threshold <= 1")
        if not 0 <= self.calling_hours_start < self.calling_hours_end <= 24:
            raise ValueError("invalid calling hours")
        for name in ("max_turns_per_call", "max_reorder_buffer", "max_evidence_per_policy"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


DEFAULT = Config()
