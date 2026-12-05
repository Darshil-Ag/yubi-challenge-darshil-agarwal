"""Benchmarks: throughput (1..N workers), per-turn streaming latency, full-day replay.

All numbers are measured on the machine running the command and written to
reports/bench.json together with the environment description. Nothing here is
hard-coded.
"""
from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path

from .config import Config
from .datagen.generate import build_dataset, interleave
from .pipeline import build_engine
from .runner import audit_file


def _write_stream(path: Path, n_calls: int, seed: int, chunk: int = 1000) -> dict:
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = turns = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        done = 0
        while done < n_calls:
            k = min(chunk, n_calls - done)
            calls, _ = build_dataset(rng, k, "heldout", f"B{done:07d}")
            for e in interleave(calls, rng):
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
                lines += 1
                turns += e["type"] == "turn"
            done += k
    return {"calls": n_calls, "lines": lines, "turns": turns}


def _percentiles(xs: list[float]) -> dict:
    xs = sorted(xs)
    def q(p):
        return round(xs[min(len(xs) - 1, int(p * len(xs)))] * 1e3, 4)
    return {"n": len(xs), "p50_ms": q(0.50), "p95_ms": q(0.95), "p99_ms": q(0.99),
            "max_ms": round(xs[-1] * 1e3, 4), "mean_ms": round(statistics.mean(xs) * 1e3, 4)}


def streaming_latency(stream: Path, cfg: Config, model_path, n_turns: int) -> dict:
    """Feed events one at a time (batch size 1, no micro-batching) and time
    each turn event end-to-end through validation, rules, PII, ML and monitors."""
    eng = build_engine(cfg, model_path)
    lat: list[float] = []
    with stream.open(encoding="utf-8") as fh:
        for line in fh:
            is_turn = '"type": "turn"' in line
            t0 = time.perf_counter()
            eng.feed_lines([line])
            dt = time.perf_counter() - t0
            if is_turn:
                lat.append(dt)
                if len(lat) >= n_turns:
                    break
    return _percentiles(lat)


def run_bench(args) -> dict:
    from .cli import DEFAULT_MODEL, environment
    cfg = Config.from_file(args.config)
    model_path = args.model if cfg.use_ml else None
    if cfg.use_ml and not Path(args.model).exists():
        raise SystemExit(f"model not found at {args.model}; run `python -m voiceguard run` first")
    data = Path(args.data)
    stream = data / f"stream_{args.calls}.jsonl"
    t0 = time.perf_counter()
    info = _write_stream(stream, args.calls, args.seed)
    gen_s = time.perf_counter() - t0
    print(f"[bench] generated {info} in {gen_s:.1f}s")

    results = {"environment": environment(), "dataset": info,
               "generation_seconds": round(gen_s, 2), "use_ml": cfg.use_ml}
    lat = streaming_latency(stream, cfg, model_path, args.latency_sample)
    results["streaming_latency_per_turn"] = lat
    print(f"[bench] streaming per-turn latency: {lat}")

    max_w = max(1, args.workers if args.workers > 0 else 8)
    worker_set = sorted({1, max(1, max_w // 2), max_w})
    runs = []
    for w in worker_set:
        verdicts, stats, timing = audit_file(stream, cfg, model_path, workers=w)
        timing["status_counts"] = {s: sum(v["status"] == s for v in verdicts)
                                   for s in ("PASS", "FAIL", "NEEDS_REVIEW")}
        runs.append(timing)
        print(f"[bench] workers={w}: {timing['seconds']}s  {timing['turns_per_sec']} turns/s  "
              f"{timing['calls_per_sec']} calls/s")
    results["throughput"] = runs
    best = max(runs, key=lambda r: r["turns_per_sec"] or 0)
    # 100k calls/day requirement, with a 5x peak factor over the daily average
    per_day = info["turns"] / info["calls"] * 100_000
    avg_tps = per_day / 86_400
    results["capacity"] = {
        "required_avg_turns_per_sec_at_100k_calls_day": round(avg_tps, 2),
        "required_peak_turns_per_sec_5x": round(avg_tps * 5, 2),
        "measured_best_turns_per_sec": best["turns_per_sec"],
        "headroom_vs_5x_peak": round(best["turns_per_sec"] / (avg_tps * 5), 1),
        "seconds_to_replay_100k_calls": round(100_000 / best["calls_per_sec"], 1),
    }
    print(f"[bench] capacity: {results['capacity']}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
