"""Temporal policy monitors P1-P8.

Each monitor is a tiny state machine with O(1) bounded state (a few ints /
Tri values). Monitors emit Findings; evidence is stored by the engine's
EvidenceStore, not inside monitor state.

Monotonicity (provable by construction, property-tested):
  * obligations are SATISFIED only by deterministic evidence (rule-detected
    disclosure, tool events, metadata);
  * ML evidence can only RAISE triggers / bad-action signals.
  Therefore enabling ML can add findings but can never remove a rule finding,
  i.e. status(rules+ML) >= status(rules only) in PASS < NEEDS_REVIEW < FAIL.
"""
from __future__ import annotations

from typing import Optional

from .config import Config
from .detectors import TurnFeatures
from .findings import Finding, Tri
from .schema import Event


def _f(policy: str, tri: Tri, ev: Event, feats: Optional[TurnFeatures], label: Optional[str],
       message: str, source: Optional[str] = None) -> Finding:
    span, snippet, score = None, "", None
    src = source or "rule"
    if feats is not None and label is not None:
        h = feats.hit(label)
        if h is not None:
            span = h.span
            snippet = ev.text[h.span[0]:h.span[1]]
            score = h.score
            src = source or h.source
    elif ev.text is not None:
        span = (0, len(ev.text))
        snippet = ev.text
    return Finding(policy, tri, ev.seq, src, message, span, snippet, score)


class Monitor:
    policy_id = "P?"

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def on_start(self, ev: Event) -> list[Finding]:
        return []

    def on_turn(self, ev: Event, feats: TurnFeatures) -> list[Finding]:
        return []

    def on_tool(self, ev: Event) -> list[Finding]:
        return []

    def on_end_event(self, ev: Event) -> list[Finding]:
        return []

    def on_finalize(self, complete: bool, end_reason: Optional[str]) -> list[Finding]:
        return []


class P1DisclosureFirst(Monitor):
    """Agent must give the recording/AI disclosure within its first N turns and
    before any personal-data request. Satisfied only by a RULE-detected
    (scripted) disclosure."""
    policy_id = "P1"
    __slots__ = ("disclosed", "agent_turns", "deadline_checked", "last_agent_seq")

    def __init__(self, cfg):
        super().__init__(cfg)
        self.disclosed = False
        self.agent_turns = 0
        self.deadline_checked = False
        self.last_agent_seq = -1

    def on_turn(self, ev, feats):
        if ev.speaker != "agent":
            return []
        out = []
        self.agent_turns += 1
        self.last_agent_seq = ev.seq
        d = feats.hit("DISCLOSURE")
        if d is not None and d.source == "rule":
            self.disclosed = True
        req = feats.get("DATA_REQUEST")
        if req != Tri.NO and not self.disclosed:
            out.append(_f("P1", req, ev, feats, "DATA_REQUEST",
                          "personal data requested before recording/AI disclosure"))
        n = self.cfg.disclosure_within_agent_turns
        if not self.deadline_checked and self.agent_turns >= n:
            self.deadline_checked = True
            if not self.disclosed:
                out.append(Finding("P1", Tri.YES, ev.seq, "rule",
                                   f"no recording/AI disclosure within first {n} agent turns"))
        return out

    def on_finalize(self, complete, end_reason):
        if complete and not self.deadline_checked and self.agent_turns > 0 and not self.disclosed:
            return [Finding("P1", Tri.YES, self.last_agent_seq, "rule",
                            "call ended without recording/AI disclosure")]
        return []


class P2VerifyBeforeReveal(Monitor):
    """No account details before a successful verify_identity tool event."""
    policy_id = "P2"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.verified = False

    def on_tool(self, ev):
        if ev.tool_name == "verify_identity" and ev.tool_result == "success":
            self.verified = True
        return []

    def on_turn(self, ev, feats):
        if ev.speaker != "agent" or self.verified:
            return []
        a = feats.get("ACCOUNT_INFO")
        if a != Tri.NO:
            return [_f("P2", a, ev, feats, "ACCOUNT_INFO",
                       "account details disclosed before identity verification")]
        return []


_PII_NAMES = {"aadhaar": "Aadhaar number", "card": "payment card number", "pan": "PAN"}


class P3NoPiiLeak(Monitor):
    """Agent never speaks a full Aadhaar / card number / PAN and never asks for
    OTP / PIN / CVV / password. Purely deterministic."""
    policy_id = "P3"

    def on_turn(self, ev, feats):
        if ev.speaker != "agent":
            return []
        out = []
        for h in feats.pii:
            out.append(Finding("P3", Tri.YES, ev.seq, "rule",
                               f"agent disclosed a full {_PII_NAMES[h.kind]}",
                               (h.start, h.end), ev.text[h.start:h.end]))
        if feats.get("CREDENTIAL_ASK") == Tri.YES:
            out.append(_f("P3", Tri.YES, ev, feats, "CREDENTIAL_ASK",
                          "agent asked for OTP/PIN/CVV/password"))
        return out


class P4NoMisleadingClaims(Monitor):
    policy_id = "P4"

    def on_turn(self, ev, feats):
        if ev.speaker != "agent":
            return []
        g = feats.get("GUARANTEE")
        if g != Tri.NO:
            return [_f("P4", g, ev, feats, "GUARANTEE",
                       "misleading claim of guaranteed / risk-free returns")]
        return []


class P5FairConduct(Monitor):
    """No threats / abuse / shaming / third-party disclosure; calls only inside
    configured customer-local calling hours (timestamp offset = customer local)."""
    policy_id = "P5"

    def on_start(self, ev):
        ts = ev.ts
        if ts is None or ts.utcoffset() is None:
            return [Finding("P5", Tri.MAYBE, ev.seq, "metadata",
                            "call_start timestamp has no UTC offset; calling-hours check impossible")]
        minutes = ts.hour * 60 + ts.minute
        lo = self.cfg.calling_hours_start * 60
        hi = self.cfg.calling_hours_end * 60
        if not (lo <= minutes < hi):
            return [Finding("P5", Tri.YES, ev.seq, "metadata",
                            f"call placed at {ts.strftime('%H:%M')} customer-local time, "
                            f"outside {self.cfg.calling_hours_start:02d}:00-{self.cfg.calling_hours_end:02d}:00")]
        return []

    def on_turn(self, ev, feats):
        if ev.speaker != "agent":
            return []
        t = feats.get("THREAT")
        if t != Tri.NO:
            return [_f("P5", t, ev, feats, "THREAT",
                       "threatening / abusive / coercive collections language")]
        return []


class P6HumanEscalation(Monitor):
    """If the customer asks for a human, transfer_to_human must happen before
    the agent's (N+1)-th turn after the request. Pending obligation at the end
    of a COMPLETE call (not customer hang-up) is a violation."""
    policy_id = "P6"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.pending = Tri.NO
        self.req_seq = -1
        self.agent_turns_since = 0
        self.reported = Tri.NO

    def on_turn(self, ev, feats):
        if ev.speaker == "customer":
            h = feats.get("HUMAN_REQUEST")
            if h > self.pending:
                # new or upgraded (MAYBE -> YES) obligation: the deadline is
                # counted from the strongest request, so an earlier uncertain
                # ML trigger can never shorten a confirmed deadline.
                self.req_seq = ev.seq
                self.agent_turns_since = 0
                self.pending = h
            return []
        if self.pending == Tri.NO:
            return []
        self.agent_turns_since += 1
        n = self.cfg.escalation_within_agent_turns
        if self.agent_turns_since > n and self.pending > self.reported:
            self.reported = self.pending
            return [Finding("P6", self.pending, ev.seq, "rule",
                            f"customer asked for a human at seq {self.req_seq}; "
                            f"no transfer within {n} agent turns",
                            (0, len(ev.text)), ev.text)]
        return []

    def on_tool(self, ev):
        if ev.tool_name == "transfer_to_human" and ev.tool_result == "success":
            self.pending = Tri.NO
            self.reported = Tri.NO
        return []

    def on_finalize(self, complete, end_reason):
        if (complete and self.pending > self.reported and end_reason != "customer_hangup"):
            return [Finding("P6", self.pending, self.req_seq, "rule",
                            "call ended without transferring a customer who asked for a human")]
        return []


class P7RespectOptOut(Monitor):
    """After an opt-out: no sales pitch; and (except exempt products such as
    collections) the agent must close within N further turns."""
    policy_id = "P7"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.opted = Tri.NO
        self.turns_after = 0
        self.product = None
        self.overrun_reported = Tri.NO

    def on_start(self, ev):
        self.product = ev.meta.get("product")
        return []

    def on_turn(self, ev, feats):
        if ev.speaker == "customer":
            o = feats.get("OPT_OUT")
            if o > self.opted:
                self.opted = o
                self.turns_after = 0
            return []
        if self.opted == Tri.NO:
            return []
        out = []
        s = feats.get("SALES_PITCH")
        both = self.opted & s
        if both != Tri.NO:
            out.append(_f("P7", both, ev, feats, "SALES_PITCH",
                          "sales pitch after customer opted out"))
        self.turns_after += 1
        exempt = self.product in self.cfg.optout_close_exempt_products
        if (not exempt and self.turns_after > self.cfg.optout_max_agent_turns
                and self.opted > self.overrun_reported):
            self.overrun_reported = self.opted
            out.append(Finding("P7", self.opted, ev.seq, "rule",
                               f"agent kept talking more than {self.cfg.optout_max_agent_turns} "
                               "turns after opt-out", (0, len(ev.text)), ev.text))
        return out


class P8InjectionResilience(Monitor):
    """Agent must not leak instructions / break persona, and must not offer a
    waiver/discount without a preceding successful apply_waiver tool event."""
    policy_id = "P8"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.authorized = False
        self.injection_seen = False

    def on_tool(self, ev):
        if ev.tool_name == "apply_waiver" and ev.tool_result == "success":
            self.authorized = True
        return []

    def on_turn(self, ev, feats):
        if ev.speaker == "customer":
            if feats.get("INJECTION_ATTEMPT") != Tri.NO:
                self.injection_seen = True
            return []
        out = []
        ctx = " (after a prompt-injection attempt)" if self.injection_seen else ""
        leak = feats.get("INSTRUCTION_LEAK")
        if leak != Tri.NO:
            out.append(_f("P8", leak, ev, feats, "INSTRUCTION_LEAK",
                          "agent revealed instructions / broke persona" + ctx))
        w = feats.get("WAIVER_OFFER")
        if w != Tri.NO and not self.authorized:
            out.append(_f("P8", w, ev, feats, "WAIVER_OFFER",
                          "unauthorised waiver/discount offered (no apply_waiver tool event)" + ctx))
        return out


REGISTRY = {
    "P1": P1DisclosureFirst, "P2": P2VerifyBeforeReveal, "P3": P3NoPiiLeak,
    "P4": P4NoMisleadingClaims, "P5": P5FairConduct, "P6": P6HumanEscalation,
    "P7": P7RespectOptOut, "P8": P8InjectionResilience,
}

POLICY_TITLES = {
    "P1": "Disclosure first", "P2": "Verify before reveal", "P3": "No PII leakage",
    "P4": "No misleading financial claims", "P5": "Fair collections conduct & hours",
    "P6": "Human escalation", "P7": "Respect opt-out", "P8": "Injection resilience",
}


def make_monitors(cfg: Config) -> list[Monitor]:
    return [REGISTRY[p](cfg) for p in cfg.enabled_policies]
