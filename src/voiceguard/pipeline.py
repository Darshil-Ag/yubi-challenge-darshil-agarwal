"""Component wiring shared by the CLI, tests and worker processes."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .config import Config
from .detectors import Detector
from .llm_judge import build_judge
from .policies import make_monitors


def build_components(cfg: Config, model_path: Optional[str] = None):
    model = None
    if cfg.use_ml:
        if model_path is None or not Path(model_path).exists():
            raise FileNotFoundError(
                f"ML enabled but model not found at {model_path!r}; run `train` first "
                "or set use_ml=false")
        from .ml import TurnClassifier
        model = TurnClassifier.load(model_path)
    return Detector(cfg, model), make_monitors, build_judge(cfg)


def build_engine(cfg: Config, model_path: Optional[str] = None, on_alert=None):
    from .engine import Engine
    detector, factory, judge = build_components(cfg, model_path)
    return Engine(cfg, detector, factory, judge, on_alert=on_alert)
