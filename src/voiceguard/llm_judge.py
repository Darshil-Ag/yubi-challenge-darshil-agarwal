"""Optional LLM judge extension point (DISABLED by default).

The core audit never needs a network or an API key. If an operator enables a
judge, it is invoked once per finalised call with the bounded evidence only
(never the full transcript), and whatever it returns is coerced by the engine
to MAYBE review flags with source="llm". A judge therefore cannot:
  * clear or downgrade any existing finding (EvidenceStore is append-only),
  * turn a call into PASS,
  * turn a call into FAIL on its own.
No concrete network client ships in this repository on purpose.
"""
from __future__ import annotations

from typing import Optional, Protocol

from .config import Config
from .findings import EvidenceStore, Finding


class Judge(Protocol):
    def review(self, call_id: str, evidence: EvidenceStore) -> list[Finding]: ...


def build_judge(cfg: Config) -> Optional[Judge]:
    if not cfg.llm_judge_enabled:
        return None
    raise NotImplementedError(
        "llm_judge_enabled=true but no judge client is configured; plug a Judge "
        "implementation into voiceguard.llm_judge.build_judge")
