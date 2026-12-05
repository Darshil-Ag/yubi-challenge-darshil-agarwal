**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Darshil Agarwal  
**Institution & Roll Identifier:** VIT | 23BCE1741  
**GitHub Repository Link:** https://github.com/Darshil-Ag/yubi-challenge-darshil-agarwal  
**Target Commit Hash:** 0fbd28f8e39a1195e13f3e87e296c9bff762760d

## 1. Problem Definition
Audit 100k voice-agent calls/day, live or replayed, against fintech safety policies. Each call gets one evidence-backed verdict; broken or uncertain calls are never reported safe.

## 2. Solution Approach with usecase
1. JSONL events arrive in any order, possibly duplicated.
2. Each call gets **PASS / FAIL / NEEDS_REVIEW**, a severity, and evidence (turn, exact span, detector). `simulate` replays a live feed: alerts fire mid-call; live verdicts equal batch.
3. Trade-offs:
   - Rules confirm violations; ML only adds recall and can never overrule a rule finding.
   - Calls with conflicting duplicate events go to review with findings withheld rather than guessed.
   - The LLM judge is off by default and can only add review flags.

## 3. User Interface Design wherever applicable
Static `reports/dashboard.html`: verdicts, per-policy findings, ingestion health, accuracy, call explorer.

## 4. System Architecture & Technical Approach
- **Formulation:** each policy is a rule about event order, checked by a monitor as the call streams in. Findings are three-valued: NO < MAYBE < YES.
- **Monotonicity:** obligations are satisfied only by deterministic evidence (scripted disclosure, tool events, metadata). ML can only raise triggers, so enabling ML never weakens a verdict.
- **Structures:** per-call reorder buffer keyed by `seq`, content digests for duplicate handling, O(1) state per monitor, and an append-only evidence store capped per policy and kept separate from monitor state.
- **Detection:** length-preserving normalization (exact evidence spans), Verhoeff/Luhn checksums, spoken digits in English and romanized Hindi, rules with a negation guard.
- **ML:** TF-IDF plus logistic regression. Deterministic, explainable, ~7k turns/s per core, no API key. Thresholds come from 5-fold cross-validation on training data, grouped by template.
- **Scaling:** shard by `crc32(call_id)` across processes; each call stays in one process, in order.

## 5. Invariants, Concurrency & Edge Conditions
Tested, mostly with Hypothesis:
- **I1** Exactly one verdict per call.
- **I2** Same events give the same report under any interleaving, reordering, batch size or worker count.
- **I3** Duplicate events are no-ops.
- **I4** Incomplete, gapped, malformed or over-limit calls and detector/monitor crashes are never PASS.
- **I5** Evidence spans match the original text.
- **I6** PII detection is exact for the documented formats only; masked numbers are never flagged.
- **I7** Monitor state, turns, buffer and evidence are all bounded.
- **I8** Enabling ML never removes a rule finding.
- **I9** A hostile LLM judge cannot clear a finding or force a FAIL.

Adversarial/edge cases: spoken Aadhaar, injection then leak, violation after 400 turns, Unicode, oversized text, 07:59/08:00 boundary, failed tools, duplicate or early `call_end`.

Limit: determinism requires each call's out-of-order events to fit in the reorder buffer (4096); on overflow the call goes to NEEDS_REVIEW.

## 6. Empirical Benchmarks & Performance Metrics
Ryzen 7 7435HS (8C/16T), 23.7 GB RAM, Windows 11, Python 3.10.11; seeded synthetic data. Held-out phrasings never used for training or thresholds.

| Set | Precision | Recall | Rules-only recall | Clean calls PASS |
|---|---|---|---|---|
| Held-out (1,500 calls) | 1.000 | 0.651 | 0.393 | 100% |
| Adversarial (600 calls) | 1.000 | 0.641 | 0.361 | 100% |

Held-out recall per policy: P1 1.00, P3 1.00, P2 0.94, P6 0.75, P5 0.59, P8 0.42, **P4 0.28, P7 0.19**. Paraphrased claims and opt-outs are the weak spot.

Fault injection: none of 240 faulty calls (incomplete, malformed, conflicting) were PASS.

Performance (`make bench`, 100k calls, 1.33M turns, ML on): 1 worker 7,381 turns/s; 8 workers 28,615 turns/s (100k calls in 46 s). Need at 100k calls/day: 15 turns/s average, 77 at 5x peak, so ~370x headroom. Streaming latency per turn (batch size 1): p50 1.37 ms, p99 2.49 ms.

Caveat: one author wrote all phrasings.

## 7. Trade-Off Analysis & Scalability Limits
- **Precision first:** unoverrulable rules stay narrow, lowering paraphrase recall.
- **Review budget:** a 0.5% false-flag budget raises recall (counting review flags) to 0.83 but sends 20% of clean calls to review. It is configurable.
- **At 10× load:** the single router (JSON parsing) and Python regex/ML are the bottlenecks. Fix: a Kafka topic partitioned by `call_id`, external call state with TTL eviction, ONNX for the model, and ML run only on candidate turns.

## 8. AI Assistance Audit Log (Mandatory)
Claude Code (Claude Opus 5.5) generated design and code; all code reviewed. Flaws found (see `docs/DEVLOG.md`):
1. **Order-dependent verdict:** events after `call_end` stayed buffered when they arrived early. A test caught it. Fix: purge events past the canonical end.
2. **Escalation deadline:** an early, uncertain ML trigger could shorten a confirmed request's deadline. Fix: restart the deadline when request strength rises.
3. **Leakage:** AI-written training phrases copied held-out ones. Fix: a fresh held-out set.
4. **Miscalibration:** a per-turn precision target flooded review (41% of clean calls passed). Fix: a per-decision false-flag budget.
