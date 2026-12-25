"""Offline, replayable evaluation tools for conversational turn-taking."""

import importlib

__all__ = [
    "TwoTrackAudio",
    "format_markdown_report",
    "run_suite",
    "save_report",
    "synthesize_scenario_tracks",
]


def __getattr__(name: str):
    """Keep package imports lazy so ``python -m evals.turn_harness`` is clean."""
    if name in __all__:
        module = importlib.import_module(".turn_harness", __name__)
        return getattr(module, name)
    raise AttributeError(name)
