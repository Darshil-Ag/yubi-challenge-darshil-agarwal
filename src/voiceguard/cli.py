"""Command line interface.

  python -m voiceguard run                  # full end-to-end pipeline (make run)
  python -m voiceguard datagen  --out data/generated
  python -m voiceguard train    --data data/generated --model artifacts/model.joblib
  python -m voiceguard audit    --input calls.jsonl --out reports/ [--workers N]
  python -m voiceguard evaluate --data data/generated
  python -m voiceguard bench    --calls 100000 --workers 8
  python -m voiceguard simulate --events-per-sec 25 --max-calls 20   # simulated live feed
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

from .config import Config

DEFAULT_DATA = "data/generated"
DEFAULT_MODEL = "artifacts/model.joblib"
DEFAULT_REPORTS = "reports"


def _cfg(args) -> Config:
    cfg = Config.from_file(getattr(args, "config", None))
    if getattr(args, "no_ml", False):
        from dataclasses import replace
        cfg = replace(cfg, use_ml=False)
    return cfg


def _workers(n: int) -> int:
    return max(1, n if n > 0 else min(8, os.cpu_count() or 1))


def cmd_datagen(args) -> dict:
    from .datagen.generate import generate_all
    info = generate_all(args.out, args.seed, args.n_eval, args.n_adv, args.n_stream)
    print(f"[datagen] {info}")
    return info


def cmd_train(args) -> dict:
    from .datagen.generate import load_utterances
    from .ml import train
    t0 = time.perf_counter()
    utts = load_utterances(Path(args.data) / "train_utterances.jsonl")
    model = train(utts, seed=args.seed, review_fpr=getattr(args, "review_fpr", 0.001))
    model.save(args.model)
    info = {"utterances": len(utts), "seconds": round(time.perf_counter() - t0, 2),
            "model": str(args.model), "thresholds": model.thresholds}
    print(f"[train] {info}")
    return info


def cmd_audit(args) -> dict:
    from .report import write_reports
    from .runner import audit_file
    cfg = _cfg(args)
    verdicts, stats, timing = audit_file(args.input, cfg, args.model if cfg.use_ml else None,
                                         _workers(args.workers))
    summary = write_reports(args.out, verdicts, stats, timing, cfg)
    print(f"[audit] {summary['status_counts']}  {timing['turns_per_sec']} turns/s "
          f"-> {args.out}/verdicts.jsonl")
    return summary


def cmd_evaluate(args) -> dict:
    from .evaluate import evaluate_set
    cfg = _cfg(args)
    data = Path(args.data)
    out = {}
    for name in ("eval_heldout", "eval_adversarial"):
        out[name] = evaluate_set(data / f"{name}.jsonl", data / f"{name}.labels.json",
                                 cfg, args.model, _workers(args.workers))
        r = out[name].get("rules_plus_ml") or out[name]["rules_only"]
        print(f"[evaluate] {name}: micro P={r['micro']['precision']} R={r['micro']['recall']} "
              f"flagged-R={r['micro']['flagged_recall']} clean-pass={r['clean_call_pass_rate']}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    out["environment"] = environment()
    Path(args.out, "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def environment() -> dict:
    return {"python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(), "cpu_count": os.cpu_count()}


def cmd_run(args) -> None:
    """End-to-end: generate data -> train -> audit fault-injected stream ->
    structural check -> evaluate accuracy -> dashboard."""
    from .evaluate import structural_check
    from .report import write_dashboard
    t0 = time.perf_counter()
    args.out_data = args.data
    ns = argparse.Namespace(out=args.data, seed=args.seed, n_eval=args.n_eval,
                            n_adv=args.n_adv, n_stream=args.n_stream)
    cmd_datagen(ns)
    cmd_train(argparse.Namespace(data=args.data, model=args.model, seed=args.seed))
    audit_ns = argparse.Namespace(input=str(Path(args.data) / "sample_stream.jsonl"),
                                  out=args.out, workers=args.workers, model=args.model,
                                  config=args.config, no_ml=False)
    summary = cmd_audit(audit_ns)
    labels = json.loads((Path(args.data) / "sample_stream.labels.json").read_text(encoding="utf-8"))
    verdicts = [json.loads(l) for l in Path(args.out, "verdicts.jsonl").read_text(encoding="utf-8").splitlines()]
    sc = structural_check(verdicts, labels["structural"])
    print(f"[structural] fail-closed violations: {sc['violations_of_fail_closed']} "
          f"(faults injected: {sc['fault_counts']})")
    metrics = cmd_evaluate(argparse.Namespace(data=args.data, model=args.model, out=args.out,
                                              workers=args.workers, config=args.config, no_ml=False))
    metrics["structural_check"] = sc
    Path(args.out, "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_dashboard(args.out, summary, metrics)
    print(f"[run] done in {time.perf_counter() - t0:.1f}s -> {args.out}/dashboard.html")
    if sc["violations_of_fail_closed"]:
        sys.exit(2)


def cmd_simulate(args) -> None:
    from .simulate import simulate
    try:  # snippets may contain non-ASCII (e.g. the rupee sign) on Windows consoles
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    cfg = _cfg(args)
    if cfg.use_ml and not Path(args.model).exists():
        raise SystemExit(f"model not found at {args.model}; run `python -m voiceguard run` "
                         "first, or pass --no-ml")
    if not Path(args.input).exists():
        raise SystemExit(f"input not found: {args.input}; run `python -m voiceguard run` first")
    summary = simulate(args.input, cfg, args.model if cfg.use_ml else None,
                       args.events_per_sec, args.max_calls or None, args.out,
                       verify=not args.no_verify)
    if summary.get("live_equals_batch") is False:
        sys.exit(3)


def cmd_bench(args) -> None:
    from .bench import run_bench
    run_bench(args)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="voiceguard")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, model=True):
        p.add_argument("--config", default=None, help="JSON config overriding defaults")
        p.add_argument("--workers", type=int, default=0, help="0 = auto (<= 8)")
        if model:
            p.add_argument("--model", default=DEFAULT_MODEL)
            p.add_argument("--no-ml", action="store_true", help="rules only")

    p = sub.add_parser("datagen")
    p.add_argument("--out", default=DEFAULT_DATA)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--n-eval", type=int, default=1500)
    p.add_argument("--n-adv", type=int, default=600)
    p.add_argument("--n-stream", type=int, default=2000)
    p.set_defaults(fn=cmd_datagen)

    p = sub.add_parser("train")
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--review-fpr", type=float, default=0.001,
                   help="per-decision false-flag budget used to pick the review threshold")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("audit")
    p.add_argument("--input", required=True)
    p.add_argument("--out", default=DEFAULT_REPORTS)
    common(p)
    p.set_defaults(fn=cmd_audit)

    p = sub.add_parser("evaluate")
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--out", default=DEFAULT_REPORTS)
    common(p)
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("run")
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--out", default=DEFAULT_REPORTS)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--n-eval", type=int, default=1500)
    p.add_argument("--n-adv", type=int, default=600)
    p.add_argument("--n-stream", type=int, default=2000)
    common(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("simulate", help="replay a stream as a simulated live feed")
    p.add_argument("--input", default=str(Path(DEFAULT_DATA) / "sample_stream.jsonl"))
    p.add_argument("--out", default=DEFAULT_REPORTS)
    p.add_argument("--events-per-sec", type=float, default=25.0,
                   help="replay pace; 0 = as fast as possible")
    p.add_argument("--max-calls", type=int, default=20, help="0 = all calls in the input")
    p.add_argument("--no-verify", action="store_true",
                   help="skip the live-vs-batch equality check")
    common(p)
    p.set_defaults(fn=cmd_simulate)

    p = sub.add_parser("bench")
    p.add_argument("--calls", type=int, default=100_000)
    p.add_argument("--data", default="data/bench")
    p.add_argument("--out", default=DEFAULT_REPORTS)
    p.add_argument("--latency-sample", type=int, default=3000)
    p.add_argument("--seed", type=int, default=11)
    common(p)
    p.set_defaults(fn=cmd_bench)

    args = ap.parse_args(argv)
    args.fn(args)
