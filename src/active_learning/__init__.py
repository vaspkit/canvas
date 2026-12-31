"""Selection, calibration and bounded active learning for interatomic potentials."""

from .engine import ActiveLearningEngine, force_disagreement
from .reliability import evaluate_calibration, split_sources
from .result import ActiveLearningResult, FrameAssessment

__all__ = [
    "ActiveLearningEngine", "ActiveLearningResult", "FrameAssessment",
    "evaluate_calibration", "force_disagreement", "run_campaign", "split_sources",
]


def __getattr__(name):
    if name == "run_campaign":
        from .campaign import run_campaign

        return run_campaign
    raise AttributeError(name)
