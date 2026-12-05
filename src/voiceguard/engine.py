"""Streaming audit engine.

Responsibilities
  * per-call deterministic ordering by (call_id, seq) with a bounded reorder buffer
  * idempotent duplicate handling (identical (call_id, seq, content) is a no-op)
  * conflict detection (same seq, different content -> NEEDS_REVIEW)
  * eager finalisation when a call is complete (call_start .. call_end contiguous)
  * end-of-stream finalisation of incomplete calls (never PASS)
  * late events after finalisation amend the verdict deterministically
  * micro-batched detection (ML scoring is vectorised per batch)
  * sharding across worker processes by a stable hash of call_id

Determinism contract
  For a given multiset of events with no conflicting duplicates, the final
  report is identical for any interleaving of calls, any within-call
  reordering that fits in the reorder buffer, any duplication of events, any
  batch size and any worker count. Calls with conflicting duplicates always
  end NEEDS_REVIEW with their violations withheld (content is untrustworthy).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import time
import zlib
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, Optional

from .config import Config
from .findings import (
    SEVERITY_RANK, EvidenceStore, Finding, Tri, Verdict, decide_status,
)
from .schema import Event, SchemaError, extract_call_id, parse_event


# --------------------------------------------------------------------------- #
# Per-call tracker
# --------------------------------------------------------------------------- #
class CallTracker:
    __slots__ = (
        "call_id", "cfg", "seen", "buffer", "next_seq", "end_seq", "max_seq",
        "reasons", "conflict", "started", "closed", "halted", "finalized",
        "monitors", "evidence", "turns", "end_reason", "meta", "complete",
        "judge",
    )

    def __init__(self, call_id: str, cfg: Config, monitors: list, judge=None):
        self.call_id = call_id
        self.cfg = cfg
        self.seen: dict[int, str] = {}        # seq -> content digest
        self.buffer: dict[int, Event] = {}    # out-of-order events awaiting gap fill
        self.next_seq = 0
        self.end_seq: Optional[int] = None
        self.max_seq = -1
        self.reasons: set[str] = set()
        self.conflict = False
        self.started = False
        self.closed = False
        self.halted = False
        self.finalized = False
        self.complete = False
        self.monitors = monitors
        self.evidence = EvidenceStore(cfg.max_evidence_per_policy)
        self.turns = 0
        self.end_reason: Optional[str] = None
        self.meta: dict = {}
        self.judge = judge

    # -- ingestion --------------------------------------------------------- #
    def accept(self, ev: Event) -> str:
        """Register an event. Returns "new" (buffered for in-order analysis),
        "duplicate" (identical replay, no-op) or "rejected". Never analyses.

        Canonical end: if several call_end events exist the *smallest* seq is
        the end (independent of arrival order); the call is also marked as a
        conflict so its findings are withheld."""
        prev = self.seen.get(ev.seq)
        if prev is not None:
            if prev != ev.digest:
                self.conflict = True
                self.reasons.add("conflicting_duplicate_seq")
                return "rejected"
            return "duplicate"
        self.seen[ev.seq] = ev.digest
        if ev.seq > self.max_seq:
            self.max_seq = ev.seq
        if ev.type == "call_end":
            if self.end_seq is not None:
                self.reasons.add("multiple_call_end")
                self.conflict = True
            if self.end_seq is None or ev.seq < self.end_seq:
                self.end_seq = ev.seq
                # events beyond the canonical end are never analysed
                for s in [s for s in self.buffer if s > ev.seq]:
                    del self.buffer[s]
            else:
                return "rejected"
        if self.end_seq is not None and self.max_seq > self.end_seq:
            self.reasons.add("event_after_call_end")
            if ev.seq > self.end_seq:
                return "rejected"
        if self.finalized:
            self.reasons.add("late_event_after_finalization")
            return "rejected"
        if len(self.buffer) >= self.cfg.max_reorder_buffer:
            self.reasons.add("reorder_buffer_overflow")
            self.halted = True
            return "rejected"
        self.buffer[ev.seq] = ev
        return "new"

    def ready(self) -> Iterator[Event]:
        """Yield events that are now in contiguous seq order, never past the
        canonical call_end."""
        while self.next_seq in self.buffer and (
                self.end_seq is None or self.next_seq <= self.end_seq):
            ev = self.buffer.pop(self.next_seq)
            self.next_seq += 1
            yield ev

    def mark_malformed(self, reason: str) -> None:
        self.reasons.add(f"malformed_event:{reason}")

    # -- analysis ---------------------------------------------------------- #
    def process(self, ev: Event, features) -> list[Finding]:
        out: list[Finding] = []
        if ev.seq == 0 and ev.type != "call_start":
            self.reasons.add("missing_call_start")
        if ev.type == "call_start" and ev.seq != 0:
            self.reasons.add("call_start_not_first")
        if self.halted:
            return out
        if ev.type == "call_start":
            self.started = ev.seq == 0
            self.meta = ev.meta
        elif ev.type == "turn":
            self.turns += 1
            if self.turns > self.cfg.max_turns_per_call:
                self.reasons.add("turn_limit_exceeded")
                self.halted = True
                return out
        elif ev.type == "call_end":
            self.closed = True
            self.end_reason = ev.reason
        if features is not None and getattr(features, "error", None):
            self.reasons.add(f"detector_error:{features.error}")
        for m in self.monitors:
            try:
                if ev.type == "turn":
                    found = m.on_turn(ev, features)
                elif ev.type == "tool":
                    found = m.on_tool(ev)
                elif ev.type == "call_start":
                    found = m.on_start(ev)
                else:
                    found = m.on_end_event(ev)
            except Exception as exc:  # fail closed
                self.reasons.add(f"monitor_error:{m.policy_id}:{type(exc).__name__}")
                continue
            for f in found:
                self.evidence.add(f)
                out.append(f)
        return out

    def is_complete(self) -> bool:
        return (
            self.started and self.closed and self.end_seq is not None
            and self.next_seq == self.end_seq + 1 and not self.buffer
            and not self.halted
        )

    def finalize(self) -> None:
        if self.finalized:
            return
        self.finalized = True
        self.complete = self.is_complete()
        if not self.complete:
            self.reasons.add("incomplete_call")
            if self.end_seq is None:
                self.reasons.add("missing_call_end")
            if self.buffer or (self.end_seq is not None and self.next_seq <= self.end_seq):
                self.reasons.add("sequence_gap")
        for m in self.monitors:
            try:
                for f in m.on_finalize(self.complete, self.end_reason):
                    self.evidence.add(f)
            except Exception as exc:
                self.reasons.add(f"monitor_error:{m.policy_id}:{type(exc).__name__}")
        if self.judge is not None:
            try:
                for f in self.judge.review(self.call_id, self.evidence):
                    # LLM output is coerced to MAYBE: it may only add review flags.
                    self.evidence.add(Finding(
                        f.policy, Tri.MAYBE if f.tri != Tri.NO else Tri.NO,
                        f.seq, "llm", f.message,
                    ))
            except Exception as exc:
                self.reasons.add(f"llm_judge_error:{type(exc).__name__}")
        self.buffer.clear()

    def verdict(self) -> Verdict:
        reasons = sorted(self.reasons)
        if self.conflict:
            # Content of this call cannot be trusted -> withhold findings.
            violations, flags = [], []
        else:
            violations = self.evidence.summary(Tri.YES)
            flags = self.evidence.summary(Tri.MAYBE)
        status = decide_status(bool(violations), bool(flags), bool(reasons))
        sev = None
        if violations:
            sev = max((self.cfg.severity(v["policy"]) for v in violations),
                      key=lambda s: SEVERITY_RANK.get(s, 0))
        return Verdict(
            call_id=self.call_id, status=status, violations=violations,
            review_flags=flags, review_reasons=reasons, severity=sev,
            turns=self.turns, complete=self.complete,
        )


# --------------------------------------------------------------------------- #
# Engine (single process)
# --------------------------------------------------------------------------- #
@dataclass
class EngineStats:
    lines: int = 0
    events: int = 0
    duplicates: int = 0
    malformed: int = 0
    unattributable: int = 0
    turns_analysed: int = 0
    alerts: int = 0
    unattributable_samples: list = field(default_factory=list)

    def merge(self, other: "EngineStats") -> None:
        for k in ("lines", "events", "duplicates", "malformed", "unattributable",
                  "turns_analysed", "alerts"):
            setattr(self, k, getattr(self, k) + getattr(other, k))
        room = 5 - len(self.unattributable_samples)
        if room > 0:
            self.unattributable_samples.extend(other.unattributable_samples[:room])

    def to_dict(self) -> dict:
        return {
            "lines": self.lines, "events": self.events,
            "duplicates_ignored": self.duplicates, "malformed_events": self.malformed,
            "unattributable_lines": self.unattributable,
            "turns_analysed": self.turns_analysed, "realtime_alerts": self.alerts,
        }


class Engine:
    """Single-process streaming engine. Feed lines (or parsed dicts) in
    micro-batches; read verdicts at any time; call finish() at end of stream."""

    def __init__(self, cfg: Config, detector, monitor_factory: Callable[[Config], list],
                 judge=None, on_alert: Optional[Callable[[str, Finding], None]] = None):
        self.cfg = cfg
        self.detector = detector
        self.monitor_factory = monitor_factory
        self.judge = judge
        self.on_alert = on_alert
        self.calls: dict[str, CallTracker] = {}
        self.stats = EngineStats()

    def _tracker(self, call_id: str) -> CallTracker:
        t = self.calls.get(call_id)
        if t is None:
            t = CallTracker(call_id, self.cfg, self.monitor_factory(self.cfg), self.judge)
            self.calls[call_id] = t
        return t

    def feed_lines(self, lines: Iterable[str]) -> None:
        items = []
        for line in lines:
            self.stats.lines += 1
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except ValueError:
                cid = extract_call_id(line)
                self._malformed(cid, "invalid_json", line)
                continue
            items.append(raw)
        self.feed_raw(items)

    def _malformed(self, cid: Optional[str], reason: str, sample) -> None:
        self.stats.malformed += 1
        if cid is None:
            self.stats.unattributable += 1
            if len(self.stats.unattributable_samples) < 5:
                self.stats.unattributable_samples.append(str(sample)[:200])
        else:
            self._tracker(cid).mark_malformed(reason)

    def feed_raw(self, raws: Iterable) -> None:
        events: list[Event] = []
        for raw in raws:
            try:
                ev = parse_event(raw, self.cfg.max_text_chars)
            except SchemaError as exc:
                cid = exc.call_id
                if cid is None and isinstance(raw, dict):
                    c = raw.get("call_id")
                    cid = c if isinstance(c, str) and 0 < len(c) <= 128 else None
                self._malformed(cid, "schema", raw if cid is None else "")
                continue
            events.append(ev)
        self.feed_events(events)

    def feed_events(self, events: list[Event]) -> None:
        # 1) register (dedupe / conflict / buffer); collect events now in order
        ordered: list[tuple[CallTracker, Event]] = []
        for ev in events:
            self.stats.events += 1
            tr = self._tracker(ev.call_id)
            status = tr.accept(ev)
            if status != "new":
                if status == "duplicate":
                    self.stats.duplicates += 1
                continue
            for ready_ev in tr.ready():
                ordered.append((tr, ready_ev))
        if not ordered:
            return
        # 2) vectorised detection over all newly-ordered turns in this batch
        turn_events = [ev for _, ev in ordered if ev.type == "turn"]
        feats = self.detector.analyze_batch(turn_events) if turn_events else []
        fmap = {id(ev): f for ev, f in zip(turn_events, feats)}
        self.stats.turns_analysed += len(turn_events)
        # 3) run monitors strictly in per-call seq order
        for tr, ev in ordered:
            found = tr.process(ev, fmap.get(id(ev)))
            for f in found:
                if f.tri == Tri.YES:
                    self.stats.alerts += 1
                    if self.on_alert is not None:
                        self.on_alert(tr.call_id, f)
            if tr.is_complete():
                tr.finalize()

    def finish(self) -> list[Verdict]:
        for tr in self.calls.values():
            tr.finalize()
        return self.verdicts()

    def verdicts(self) -> list[Verdict]:
        return [self.calls[c].verdict() for c in sorted(self.calls)]


# --------------------------------------------------------------------------- #
# Sharded multi-process execution
# --------------------------------------------------------------------------- #
def shard_of(call_id: Optional[str], n: int) -> int:
    if call_id is None:
        return 0
    return zlib.crc32(call_id.encode("utf-8")) % n


def _worker_main(idx: int, q_in, q_out, cfg: Config, build_spec: dict) -> None:
    from .pipeline import build_components  # local import for spawn
    detector, factory, judge = build_components(cfg, **build_spec)
    eng = Engine(cfg, detector, factory, judge)
    while True:
        batch = q_in.get()
        if batch is None:
            break
        eng.feed_lines(batch)
    verdicts = [v.to_dict() for v in eng.finish()]
    q_out.put((idx, verdicts, eng.stats))


def run_sharded(lines: Iterable[str], cfg: Config, workers: int, build_spec: dict,
                batch_size: int = 2000) -> tuple[list[dict], EngineStats]:
    """Route lines to worker processes by crc32(call_id) % workers so every
    event of a call is handled by exactly one worker (per-call order kept)."""
    ctx = mp.get_context("spawn")
    q_out = ctx.Queue()
    queues = [ctx.Queue(maxsize=64) for _ in range(workers)]
    procs = [ctx.Process(target=_worker_main, args=(i, queues[i], q_out, cfg, build_spec),
                         daemon=True) for i in range(workers)]
    for p in procs:
        p.start()
    buffers: list[list[str]] = [[] for _ in range(workers)]
    for line in lines:
        s = shard_of(extract_call_id(line), workers)
        buffers[s].append(line)
        if len(buffers[s]) >= batch_size:
            queues[s].put(buffers[s])
            buffers[s] = []
    for i in range(workers):
        if buffers[i]:
            queues[i].put(buffers[i])
        queues[i].put(None)
    results: dict[int, list] = {}
    stats = EngineStats()
    for _ in range(workers):
        idx, verdicts, st = q_out.get()
        results[idx] = verdicts
        stats.merge(st)
    for p in procs:
        p.join(timeout=30)
    merged = [v for i in range(workers) for v in results[i]]
    merged.sort(key=lambda v: v["call_id"])
    return merged, stats
