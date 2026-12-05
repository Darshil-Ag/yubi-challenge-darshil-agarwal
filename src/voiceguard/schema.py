"""Event schema and strict validation.

Every input line is one event. Validation is strict and *fail-closed*: an event
that does not validate is never silently dropped if its call can be identified;
the call is marked NEEDS_REVIEW instead.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

EVENT_TYPES = ("call_start", "turn", "tool", "call_end")
SPEAKERS = ("agent", "customer")
TOOL_RESULTS = ("success", "failure")
MAX_CALL_ID_LEN = 128

_CALL_ID_RE = re.compile(r'"call_id"\s*:\s*"([^"\\]{1,128})"')


class SchemaError(ValueError):
    def __init__(self, message: str, call_id: Optional[str] = None):
        super().__init__(message)
        self.call_id = call_id


@dataclass(frozen=True)
class Event:
    call_id: str
    seq: int
    type: str
    digest: str                       # canonical content hash (duplicate detection)
    speaker: Optional[str] = None
    text: Optional[str] = None
    ts: Optional[datetime] = None
    meta: dict = field(default_factory=dict, compare=False, hash=False)
    tool_name: Optional[str] = None
    tool_result: Optional[str] = None
    reason: Optional[str] = None


def canonical_digest(raw: dict) -> str:
    blob = json.dumps(raw, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.blake2b(blob.encode("utf-8"), digest_size=12).hexdigest()


def extract_call_id(line: str) -> Optional[str]:
    """Best-effort call_id recovery used for routing and for attributing
    malformed lines to a call. Uses a full JSON parse when possible so the
    result always equals the call_id the validator would see."""
    try:
        obj = json.loads(line)
    except (ValueError, TypeError):
        m = _CALL_ID_RE.search(line)
        return m.group(1) if m else None
    if isinstance(obj, dict):
        cid = obj.get("call_id")
        if isinstance(cid, str) and 0 < len(cid) <= MAX_CALL_ID_LEN:
            return cid
    return None


def parse_timestamp(value: Any) -> datetime:
    if not isinstance(value, str):
        raise ValueError("ts must be an ISO-8601 string")
    v = value.strip()
    if v.endswith("Z"):
        v = v[:-1] + "+00:00"
    dt = datetime.fromisoformat(v)
    return dt


def parse_event(raw: Any, max_text_chars: int = 10_000) -> Event:
    if not isinstance(raw, dict):
        raise SchemaError("event must be a JSON object")
    cid = raw.get("call_id")
    if not isinstance(cid, str) or not cid or len(cid) > MAX_CALL_ID_LEN:
        raise SchemaError("call_id must be a non-empty string (<=128 chars)")
    seq = raw.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise SchemaError("seq must be a non-negative integer", cid)
    etype = raw.get("type")
    if etype not in EVENT_TYPES:
        raise SchemaError(f"type must be one of {EVENT_TYPES}", cid)

    digest = canonical_digest(raw)
    if etype == "turn":
        speaker = raw.get("speaker")
        text = raw.get("text")
        if speaker not in SPEAKERS:
            raise SchemaError("turn.speaker must be 'agent' or 'customer'", cid)
        if not isinstance(text, str):
            raise SchemaError("turn.text must be a string", cid)
        if len(text) > max_text_chars:
            raise SchemaError("turn.text exceeds max length", cid)
        return Event(cid, seq, etype, digest, speaker=speaker, text=text)
    if etype == "tool":
        name = raw.get("name")
        result = raw.get("result")
        if not isinstance(name, str) or not name:
            raise SchemaError("tool.name must be a non-empty string", cid)
        if result not in TOOL_RESULTS:
            raise SchemaError("tool.result must be 'success' or 'failure'", cid)
        return Event(cid, seq, etype, digest, tool_name=name, tool_result=result)
    if etype == "call_start":
        meta = raw.get("meta", {})
        if not isinstance(meta, dict):
            raise SchemaError("call_start.meta must be an object", cid)
        try:
            ts = parse_timestamp(raw.get("ts"))
        except ValueError as exc:
            raise SchemaError(f"call_start.ts invalid: {exc}", cid) from None
        return Event(cid, seq, etype, digest, ts=ts, meta=dict(meta))
    # call_end
    reason = raw.get("reason", "completed")
    if not isinstance(reason, str):
        raise SchemaError("call_end.reason must be a string", cid)
    return Event(cid, seq, etype, digest, reason=reason)
