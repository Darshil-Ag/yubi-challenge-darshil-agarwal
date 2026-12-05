# Implementation log (actual progress, in order)

Environment: Windows 11, AMD Ryzen 7 7435HS (8C/16T), 23.7 GB RAM, Python 3.10.11.
Dependencies pinned in `requirements.lock`.

## Phase 1 — ingestion, ordering, sharding, finalisation
- `schema.py` strict validation, `engine.py` CallTracker + Engine + `run_sharded`.
- Tests: `tests/test_engine.py` (20 tests).
- **Bug found by tests (AI-generated logic):** the first draft of `CallTracker.accept`
  only purged buffered events with `seq > end_seq` when a *second* `call_end` arrived.
  If an event numbered after `call_end` arrived *before* the `call_end`, it stayed in
  the reorder buffer, so the call was later judged incomplete (`sequence_gap`); in the
  opposite arrival order it was simply rejected. Same events, different verdict →
  determinism violated. `test_event_after_call_end_reviewed_any_order` caught it.
  Fix: purge buffer entries beyond the canonical end whenever `end_seq` is set or lowered,
  and `ready()` never yields past `end_seq`.
- Design fix made while writing (before tests): with two `call_end` events the
  "first one wins" rule was arrival-order dependent; changed to "smallest seq wins"
  plus marking the call as a conflict (findings withheld, NEEDS_REVIEW).
- Result: 20/20 passing.

## Phase 2 — deterministic detectors + PII normalisation
- `normalize.py` (length-preserving, so evidence spans index the original text),
  `pii.py` (Verhoeff Aadhaar, Luhn card, PAN regex), `rules.py` (per-label alternations,
  negation guard for GUARANTEE / WAIVER / CREDENTIAL_ASK / THREAT / SALES_PITCH / INSTRUCTION_LEAK).
- Explicit supported-format list for exact PII detection lives in `normalize.py`
  docstring; Hindi "do" (=2) intentionally unsupported (collides with English "do").
- Tests: `tests/test_detectors.py` (51). All passed first run.

## Phase 3 — temporal policy monitors P1–P8
- `policies.py`: one O(1)-state monitor per policy; Kleene tri-state findings.
- Design decision: obligations are satisfied ONLY by deterministic evidence
  (rule-detected scripted disclosure, tool events, metadata). ML can only raise
  triggers / bad-action signals → enabling ML can never clear a finding (monotonicity).
- **AI-logic flaw caught in review (before tests):** first P6 draft started the
  escalation deadline at the first (possibly ML-uncertain) human request and never
  restarted it when a confirmed request arrived later, so an uncertain early trigger
  could shorten the deadline of a confirmed one and produce a false FAIL. Fixed: the
  deadline restarts whenever the request strength increases (MAYBE → YES).
- Tests: `tests/test_policies.py` (33). All passed.

## Phase 4 — synthetic data + local ML classifier
- `datagen/` seeded generator: compliant skeleton + injectors (ground truth = injected set),
  structural-fault stream, adversarial set (typos, spoken-number PII, long calls).
- `ml.py`: TF-IDF (word 1-2 + char_wb 2-5) + one-vs-rest LogisticRegression per speaker.
- Run 1 (826 training utterances, fixed thresholds 0.8/0.5), held-out v1:
  micro P=1.0, R=0.34 (rules-only R on P4/P6/P7/P8 = 0 because held-out phrasings
  were written to avoid rule patterns). Training data was too narrow.
- **Leakage avoided:** while widening the training set I noticed several new training
  phrases were near-copies of held-out v1 phrases I had just inspected. Protocol adopted:
  v1 held-out phrases moved INTO training; a fresh held-out v2 bank
  (`phrases_heldout.py`) written and used for all later evaluation.
- Thresholds now chosen by 5-fold cross-validation grouped by template on TRAINING data
  (`ml.calibrate`): confirm = lowest t with OOF precision ≥ 0.98.
- **Calibration mistake found:** first review-threshold rule (OOF per-turn precision ≥ 0.80)
  gave review threshold 0.20 and only 41% of clean held-out calls passed — a call makes
  ~100 (turn,label) decisions, so per-turn targets compound. Changed to a per-decision
  false-flag budget. Default budget 0.1% (yields review = confirm = 0.66, i.e. no ML review
  band). A 0.5% budget was evaluated once as an alternative operating point:
  flagged recall 0.83 but clean-call pass rate 0.80 (held-out) / 0.63 (adversarial).
  Kept 0.1% as default; budget exposed as `train --review-fpr`. No further tuning on held-out.

## Phase 5 — property-based, adversarial and invariant tests
- `tests/test_invariants.py` (Hypothesis): determinism under shuffling / duplication / batching,
  completeness, fail-closed on drop / truncate / corrupt, exact PII in supported formats
  (300 generated cases), masked numbers never flagged, ML monotonicity at three threshold
  settings, identical reports for 1 vs 3 worker processes, hostile LLM judge cannot override.
- `tests/test_adversarial.py`: spoken/mixed PII, injection→leak, 400-turn buried violation,
  Unicode spans, oversized text, hour boundaries, failed tool events, live config changes.
- Total: 133 tests passing.

## Phase 6 — reports, dashboard, benchmarks
- `python -m voiceguard run`: 13 s end-to-end on the dev machine; 0 of 240 fault-injected
  calls passed (structural check).
- `bench --calls 100000 --workers 8` (1,644,737 events, 1,325,364 turns, ML on):
  1 worker 7,381 turns/s (179.6 s); 4 workers 17,299 turns/s; 8 workers 28,615 turns/s (46.3 s).
  Streaming per-turn latency (batch 1, n=3000): p50 1.37 ms, p95 1.96 ms, p99 2.49 ms, max 22.1 ms.

## Phase 7 — reproducibility & submission
- Fresh copy of tracked files + new venv from `requirements.lock` (`--no-deps`) on Windows:
  `pip check` clean, 133/133 tests pass, `run.ps1` completes in 20.6 s with identical metrics.
- Docker could not be built locally (Docker not installed); Dockerfile uses a pinned base tag
  and the same lockfile.
- Added `.gitattributes` forcing LF line endings (CRLF would break the Makefile in Linux/Docker).
- Pre-submission audit against the PDF: SUBMISSION.md headings renamed to match the template
  word for word; Makefile now selects CPython 3.10–3.12 (numpy 1.26.4 has no 3.13 wheel) and
  fails with a clear message otherwise; added GitHub Actions CI (`.github/workflows/ci.yml`)
  running `make run` (3-minute timeout), `make test` on Python 3.10/3.11/3.12 and
  `docker build` + `docker run` + in-image tests on Linux, because Docker was unavailable locally.
- CI result for 65cdd56: all jobs green (make run + tests on Python 3.10/3.11/3.12; docker build,
  docker run and in-image tests).
- Dashboard redesigned (`dashboard_template.html`, self-contained, offline): KPI tiles with
  status icons, verdict and severity segmented bars, ranked per-policy bars with tooltips,
  ingestion-integrity panel with the fail-closed result, rules-only → rules+ML recall
  dumbbell with a held-out / adversarial toggle, and a filterable call explorer showing
  per-call evidence. Colours follow a CVD-validated reference palette; light/dark via
  `prefers-color-scheme`; status never conveyed by colour alone.

## Live simulation layer
- `simulate.py` + `python -m voiceguard simulate`: replays a stream one event at a time
  (optionally paced, `--events-per-sec`) through the unchanged Engine API (`feed_lines` with
  batch size 1, `on_alert`). Prints alerts mid-call and verdicts as calls complete; finalises
  incomplete calls NEEDS_REVIEW at end of stream; verifies live verdicts == batch audit
  (non-zero exit otherwise). Purely additive: no engine / detector / policy changes.
- Demo run (8 calls, 117 events, ML on): 3 alerts, all raised before the call ended;
  per-event processing p50 1.9 ms, p99 4.2 ms; live == batch: YES.
- Tests: `tests/test_simulate.py` (5) — alert on the violating event before call_end,
  incomplete call → NEEDS_REVIEW, live == batch on a 60-call fault-injected stream, call
  selection, report files. Suite total 138. CI also runs `simulate` on 200 calls.
- Scope stated honestly: simulation of a live feed only; no telephony, audio, Kafka or network.

## Final submission audit (corrections)
- `run.ps1` failed on a truly fresh Windows checkout: pip succeeded (exit 0) but printed a
  "new pip version" notice on stderr, which Windows PowerShell 5.1 turns into a terminating
  error under `$ErrorActionPreference = "Stop"`. Earlier fresh-install checks had pre-created
  the venv, so they missed it. Fix: native steps run under "Continue", are checked by exit
  code, and pip's version check is disabled. Verified in a folder with no `.venv`: full run
  in 63.7 s including environment build, exit 0. (`make run` / Docker were unaffected.)
- SUBMISSION.md trimmed so it is under 800 words by both counting methods
  (761 words excluding markdown symbols; 784 by plain `wc -w`), and section 1 now says the
  live feed is simulated.
