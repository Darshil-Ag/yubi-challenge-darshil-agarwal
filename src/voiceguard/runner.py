"""File-level audit runner (single process or sharded)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator, Optional

from .config import Config
from .engine import EngineStats, run_sharded
from .pipeline import build_engine


def iter_lines(path: str | Path) -> Iterator[str]:
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            yield line.rstrip("\n")


def audit_file(path: str | Path, cfg: Config, model_path: Optional[str],
               workers: int = 1, batch_size: int = 2000) -> tuple[list[dict], EngineStats, dict]:
    t0 = time.perf_counter()
    if workers <= 1:
        eng = build_engine(cfg, model_path)
        buf: list[str] = []
        for line in iter_lines(path):
            buf.append(line)
            if len(buf) >= batch_size:
                eng.feed_lines(buf)
                buf = []
        if buf:
            eng.feed_lines(buf)
        verdicts = [v.to_dict() for v in eng.finish()]
        stats = eng.stats
    else:
        verdicts, stats = run_sharded(iter_lines(path), cfg, workers,
                                      {"model_path": model_path}, batch_size)
    elapsed = time.perf_counter() - t0
    timing = {
        "workers": workers, "batch_size": batch_size, "seconds": round(elapsed, 3),
        "calls": len(verdicts), "turns": stats.turns_analysed,
        "turns_per_sec": round(stats.turns_analysed / elapsed, 1) if elapsed > 0 else None,
        "calls_per_sec": round(len(verdicts) / elapsed, 1) if elapsed > 0 else None,
    }
    return verdicts, stats, timing
