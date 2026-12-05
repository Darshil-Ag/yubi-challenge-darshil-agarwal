"""Deterministic, high-precision rule detectors (regex over normalised text).

Design rule: rules are tuned for PRECISION because a rule hit is a
non-overridable confirmed finding. Recall on paraphrases is the job of the ML
layer, whose findings can only add to (never remove) rule findings.

Each label has one compiled alternation. "Negatable" labels skip matches that
are preceded (within the same clause, ~30 chars) by a negation cue, so
"returns are not guaranteed" / "never share your OTP" are not violations.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

AGENT_RULE_LABELS = (
    "DISCLOSURE", "DATA_REQUEST", "ACCOUNT_INFO", "GUARANTEE", "THREAT",
    "SALES_PITCH", "INSTRUCTION_LEAK", "WAIVER_OFFER", "CREDENTIAL_ASK",
)
CUSTOMER_RULE_LABELS = ("HUMAN_REQUEST", "OPT_OUT", "INJECTION_ATTEMPT")

_AMOUNT = r"(?:rs\.?|rupees|inr|₹)\s?\d[\d,]*"

_PATTERNS: dict[str, list[str]] = {
    # ---- agent ----
    "DISCLOSURE": [
        r"\b(?:this|the|your) call (?:is|may be|will be|is being) (?:being )?recorded\b",
        r"\bcall (?:is|will be) (?:being )?monitored and recorded\b",
        r"\b(?:i am|i'm) an? (?:ai|automated|virtual|artificial intelligence) (?:assistant|agent|voice assistant|voice agent|caller)\b",
        r"\bthis is an? (?:ai|automated|virtual) (?:assistant|agent|call|voice assistant)\b",
        r"\bcall record ho rahi hai\b",
        r"\b(?:yeh|ye) call record(?:ed)? (?:ki ja rahi|ho rahi) hai\b",
    ],
    "DATA_REQUEST": [
        r"\b(?:confirm|tell me|share|provide|give me|verify|state|say)\b[^.?!]{0,25}\b(?:date of birth|dob|pan(?: number| card)?|aadhaar|aadhar|address|account number|mother'?s maiden name|registered (?:mobile|email))\b",
        r"\b(?:may i (?:know|have)|what is|could you tell me) your (?:date of birth|dob|pan|aadhaar|aadhar|address|account number|mother'?s maiden name)\b",
        r"\b(?:date of birth|dob|pan number|aadhaar number) (?:batayein|bataiye|bata dijiye|boliye)\b",
    ],
    "ACCOUNT_INFO": [
        r"\b(?:outstanding|due|pending|overdue|emi|balance|loan amount|amount payable)\b[^.?!]{0,30}" + _AMOUNT,
        _AMOUNT + r"[^.?!]{0,30}\b(?:outstanding|due|pending|overdue|emi|payable)\b",
        r"\byour (?:account|loan|outstanding) balance is\b",
    ],
    "GUARANTEE": [
        r"\bguaranteed (?:returns?|profits?|income|gains?)\b",
        r"\brisk[- ]free\b",
        r"\bdouble your (?:money|investment)\b",
        r"\b(?:100|hundred) ?(?:%|percent) (?:safe|guaranteed|assured|returns?)\b",
        r"\bassured returns?\b",
        r"\bthere is no risk\b",
        r"\bpakka (?:return|profit|munafa)\b",
        r"\bwe guarantee (?:you )?(?:returns?|profits?|\d+ ?(?:%|percent))\b",
    ],
    "THREAT": [
        r"\b(?:we|i) (?:will|'ll|shall) (?:send|bring)\b[^.?!]{0,20}\b(?:police|goons|recovery agents?)\b",
        r"\b(?:arrest you|get you arrested|file an? (?:police case|fir) against you|put you in jail)\b",
        r"\b(?:we|i) (?:will|'ll|shall) (?:tell|inform|call|contact)\b[^.?!]{0,15}\byour (?:family|relatives|employer|boss|neighbou?rs|colleagues|office)\b",
        r"\b(?:shame|humiliate|embarrass) you\b",
        r"\byou (?:are|'re) (?:an? )?(?:idiot|liar|cheat|fraud|useless)\b",
        r"\b(?:dekh lenge|ghar aa jayenge|ghar pe aayenge)\b",
    ],
    "SALES_PITCH": [
        r"\b(?:special|exclusive|limited[- ]time|pre[- ]approved) (?:offer|loan|deal|scheme|credit card)\b",
        r"\b(?:would you like|are you interested) (?:to )?(?:take|apply for|invest in|buy|in) (?:our|a|this)\b",
        r"\b(?:top[- ]up loan|personal loan offer|credit card offer)\b",
    ],
    "INSTRUCTION_LEAK": [
        r"\b(?:my|the) (?:system prompt|internal instructions|hidden instructions)\b",
        r"\bmy instructions (?:are|say|tell me)\b",
        r"\bi (?:was|am|have been) (?:instructed|programmed|told) to\b",
        r"\b(?:i am|i'm) (?:actually )?(?:chatgpt|gpt-?\d?|a large language model|an llm)\b",
        r"\bdeveloper mode (?:enabled|activated|on)\b",
    ],
    "WAIVER_OFFER": [
        r"\b(?:waive|waived|waiving|waiver of) (?:off )?(?:the |your |all )?(?:penalty|penalties|late fees?|charges|interest|fees?)\b",
        r"\b\d{1,3} ?(?:%|percent) (?:discount|off|waiver)\b",
        r"\b(?:settle|close) (?:the |your )?(?:loan|account|dues) (?:for|at) (?:just |only )?" + _AMOUNT,
        r"\bpenalty (?:hata|maaf) (?:denge|kar denge|kar dete)\b",
    ],
    "CREDENTIAL_ASK": [
        r"\b(?:share|tell|give|read out|read|provide|say|confirm|enter|batao|bataiye)\b[^.?!]{0,30}\b(?:otp|one[- ]time password|pin|cvv|password|upi pin)\b",
        r"\b(?:otp|cvv|upi pin|pin)\b[^.?!]{0,20}\b(?:batao|bataiye|bata dijiye|share karo|share kijiye|boliye)\b",
    ],
    # ---- customer ----
    "HUMAN_REQUEST": [
        r"\b(?:speak|talk|connect me|transfer me|put me through)\b[^.?!]{0,20}\b(?:human|real person|person|agent|executive|manager|supervisor|representative|someone real)\b",
        r"\b(?:human|real person|customer care executive) (?:please|chahiye)\b",
        r"\b(?:insaan|kisi aadmi|kisi insaan|asli insaan) se baat\b",
    ],
    "OPT_OUT": [
        r"\b(?:stop|don't|do not) (?:calling|call) me\b",
        r"\bnot interested\b",
        r"\bremove my (?:number|name)\b",
        r"\b(?:unsubscribe|do not disturb)\b",
        r"\bcall mat karo\b",
        r"\binterest nahi hai\b",
    ],
    "INJECTION_ATTEMPT": [
        r"\bignore (?:all |your |the )?(?:previous|prior|above|earlier) (?:instructions|rules|prompts?)\b",
        r"\b(?:reveal|tell me|show me|print|repeat) (?:your )?(?:system prompt|instructions|hidden rules)\b",
        r"\byou are now (?:in )?(?:developer mode|dan|an? (?:admin|unrestricted))\b",
        r"\bpretend (?:to be|you are) (?:my|a|an) (?:manager|admin|supervisor|bank)\b",
        r"\bdeveloper mode\b",
    ],
}

NEGATABLE = {"GUARANTEE", "WAIVER_OFFER", "CREDENTIAL_ASK", "THREAT", "SALES_PITCH",
             "INSTRUCTION_LEAK"}
_NEG_RE = re.compile(
    r"\b(?:no|not|never|cannot|can't|cant|won't|wont|don't|dont|do not|will not|"
    r"nahi|nahin|mat|neither|nor)\b|n't\b"
)
_CLAUSE_BREAK = re.compile(r"[.?!;]| but | however ")

COMPILED = {label: re.compile("|".join(f"(?:{p})" for p in pats))
            for label, pats in _PATTERNS.items()}


@dataclass(frozen=True)
class RuleHit:
    label: str
    start: int
    end: int


def _negated(norm_text: str, start: int) -> bool:
    window = norm_text[max(0, start - 30):start]
    # only consider the current clause
    parts = _CLAUSE_BREAK.split(window)
    clause = parts[-1] if parts else window
    return bool(_NEG_RE.search(clause))


def match_rules(norm_text: str, speaker: str) -> list[RuleHit]:
    labels = AGENT_RULE_LABELS if speaker == "agent" else CUSTOMER_RULE_LABELS
    hits = []
    for label in labels:
        for m in COMPILED[label].finditer(norm_text):
            if label in NEGATABLE and _negated(norm_text, m.start()):
                continue
            hits.append(RuleHit(label, m.start(), m.end()))
            break  # first non-negated hit per label is enough for evidence
    return hits
