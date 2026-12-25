#!/usr/bin/env python3
"""Reproducible, fully offline turn-taking benchmark driver.

Runs the offline acoustic turn-taking harness (``bot/evals/turn_harness.py``)
against the deterministic synthetic scenarios in ``bot/evals/scenarios.yaml``
and writes anonymized results: no source paths, no audio, no transcripts, and
no network access (nothing outside this repository is contacted).

Usage (from the repository root):

    PYTHONPATH=bot bot/.venv/bin/python bot/scripts/run_benchmarks.py \
        --out-dir experiments/results

Writes ``<out-dir>/m2_turn_baseline.json`` and ``<out-dir>/m2_turn_baseline.md``.

Honesty notes (see experiments/results/m7_tradeoffs_report.md):
    * Audio is deterministic synthetic PCM, not recordings of real people.
    * ``mock_baseline`` is a transparent energy/silence heuristic, not a model.
    * The harness default Smart Turn path crashes because the analyzer sample
      rate is never set (ZeroDivisionError in base_smart_turn.append_audio);
      this driver injects an analyzer with set_sample_rate() applied so the
      real Local Smart Turn v3 ONNX model still runs.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "bot"))

from evals import turn_harness as th  # noqa: E402

PACKAGE_VERSIONS = (
    "pipecat-ai", "pipecat-euphon-vad-r", "duplexturn", "pipecat-ai-whisker",
    "kokoro-onnx", "moonshine-voice", "onnxruntime", "numpy", "PyYAML",
)


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cpu_model() -> str:
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def collect_environment() -> dict:
    """Anonymized host/stack facts: no usernames, no absolute personal paths."""
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "audio": "deterministic synthetic 16 kHz mono PCM; no recordings",
        "network": "offline; no endpoints or services contacted",
        "packages": {name: _version(name) for name in PACKAGE_VERSIONS},
    }


class ConfiguredSmartTurnEvaluator:
    """Harness Smart Turn adapter with the sample-rate bug worked around.

    ``LocalSmartTurnAnalyzerV3(sample_rate=...)`` stores the rate but leaves
    the internal ``_sample_rate`` at 0 until ``set_sample_rate()`` is called;
    without that call the pipecat base analyzer divides by zero on the first
    audio chunk.  Detection/scoring logic itself comes from the harness.
    """

    name = "smart_turn"

    def evaluate(self, audio: th.TwoTrackAudio) -> th.DetectionResult:
        module = importlib.import_module(
            "pipecat.audio.turn.smart_turn.local_smart_turn_v3")
        analyzer = module.LocalSmartTurnAnalyzerV3(sample_rate=audio.sample_rate)
        analyzer.set_sample_rate(audio.sample_rate)

        async def run() -> th.DetectionResult:
            try:
                return await th._smart_turn_detection(analyzer, audio)
            finally:
                await analyzer.cleanup()

        return th._run_async(run())


def run_detector(
    detector: str, scenarios: list[dict], repetitions: int,
) -> tuple[list[th.ScenarioResult], str | None]:
    """Run one detector across all scenarios; return (results, error)."""
    try:
        if detector in {"mock_baseline", "silero"}:
            report = th.run_suite(
                scenarios, detectors=[detector], repetitions=repetitions)
            return list(report.results), None
        evaluator = ConfiguredSmartTurnEvaluator()
        results: list[th.ScenarioResult] = []
        for repetition in range(repetitions):
            for scenario in scenarios:
                audio = th.synthesize_scenario_tracks(scenario)
                detection = evaluator.evaluate(audio)
                results.append(th._score_scenario(
                    detector, scenario, audio, detection, repetition))
        return results, None
    except Exception as error:  # record honestly instead of hiding failures
        return [], f"{type(error).__name__}: {error}"


def render_markdown(report: th.SuiteReport, env: dict, failures: dict) -> str:
    packages = ", ".join(
        f"{name}=={version}"
        for name, version in env["packages"].items() if version)
    lines = [
        "# M2 turn-taking baseline (measured)", "",
        f"Generated {env['generated_at']} by `bot/scripts/run_benchmarks.py`.",
        "",
        "## How to reproduce", "", "```bash",
        "PYTHONPATH=bot bot/.venv/bin/python bot/scripts/run_benchmarks.py "
        "--out-dir experiments/results", "```", "",
        "## Honesty notes", "",
        "- Audio is deterministic synthetic PCM (harmonic bursts), not recordings "
        "of real people; these results measure detector logic on controlled "
        "timelines, not real-world acoustics.",
        "- `mock_baseline` is a transparent energy/silence heuristic, not a "
        "machine-learning model.",
        "- Everything below was measured on this machine, offline; no endpoints "
        "were contacted and no credentials are present in these files.",
        "- The harness default Smart Turn path crashes (analyzer sample rate is "
        "never set); this driver injects a configured analyzer so the real "
        "Local Smart Turn v3 ONNX model runs. See the M7 tradeoffs report.", "",
        "## Environment", "",
        f"- Python {env['python']} on {env['platform']}; CPU: {env['cpu']} "
        f"({env['cpu_count']} threads)",
        f"- Packages: {packages}", "",
    ]
    if failures:
        lines += ["## Detector failures", ""]
        lines += [f"- **{name}**: {error}" for name, error in failures.items()]
        lines.append("")
    lines.append(th.format_markdown_report(report))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--scenarios",
        default=str(REPO_ROOT / "bot" / "evals" / "scenarios.yaml"))
    parser.add_argument(
        "--detectors",
        default="mock_baseline,silero,smart_turn,euphon_vad_r",
        help="comma-separated harness detector names")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--out-dir", default="experiments/results")
    args = parser.parse_args(argv)

    detectors = [name.strip() for name in args.detectors.split(",") if name.strip()]
    scenarios = th.load_scenarios(args.scenarios)
    env = collect_environment()
    results: list[th.ScenarioResult] = []
    failures: dict[str, str] = {}
    for detector in detectors:
        produced, error = run_detector(detector, scenarios, args.repetitions)
        results.extend(produced)
        if error:
            failures[detector] = error
        status = f" FAILED: {error}" if error else ""
        print(f"[{detector}] {len(produced)} scenario results{status}")
    report = th.SuiteReport(
        results=results, aggregate=th._aggregate(results),
        detectors=tuple(detectors), repetitions=args.repetitions)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    document = {
        "kind": "turn_taking_baseline",
        "reproduce": "PYTHONPATH=bot bot/.venv/bin/python "
                     "bot/scripts/run_benchmarks.py --out-dir experiments/results",
        "environment": env,
        "failures": failures,
        **report.to_dict(),
    }
    json_path = out_dir / "m2_turn_baseline.json"
    json_path.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path = out_dir / "m2_turn_baseline.md"
    md_path.write_text(render_markdown(report, env, failures), encoding="utf-8")
    print(th.format_markdown_report(report), end="")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())