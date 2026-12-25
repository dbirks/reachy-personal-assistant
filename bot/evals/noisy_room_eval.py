"""Offline noisy-room addressed-speech benchmark.

The default scorer is deterministic synthetic PCM.  Real Pipecat VADs are
opt-in and loaded lazily; no network, robot, or model download is needed for
the regression suite.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from .dataset_builder import (
    SAMPLE_RATE, generate_noise_bed, load_or_synthesize_noise, mix_at_snr,
)

REGIMES = ("quiet", "kids_home", "conference_babble")
ATTENTION_MODES = ("open", "wake_or_gaze", "conference")
VAD_PROFILES = ("energy", "silero", "euphon")
_VAD_ALIASES = {
    "mock": "energy", "mock_baseline": "energy", "energy": "energy",
    "silero_vad": "silero", "silero_vad_analyzer": "silero",
    "euphon_vadr": "euphon", "euphon_vad_r": "euphon",
}


def _vad_name(profile: str) -> str:
    return _VAD_ALIASES.get(profile, profile)


def load_scenarios(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate the noisy-room scenario schema."""
    with Path(path).open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict) or not isinstance(document.get("scenarios"), list):
        raise ValueError("scenario file must contain a scenarios list")
    if document.get("sample_rate", SAMPLE_RATE) != SAMPLE_RATE:
        raise ValueError("noisy-room scenarios must use 16000 Hz audio")
    required = {"id", "regime", "snr_db", "utterance", "addressed",
                "gaze_at_robot", "prior_engaged", "expect_respond"}
    seen: set[str] = set()
    scenarios: list[dict[str, Any]] = []
    for raw in document["scenarios"]:
        if not isinstance(raw, dict) or not required.issubset(raw):
            raise ValueError(f"scenario is missing required fields: {required}")
        scenario = dict(raw)
        scenario_id = scenario["id"]
        if not isinstance(scenario_id, str) or scenario_id in seen:
            raise ValueError(f"duplicate or invalid scenario id: {scenario_id}")
        if scenario["regime"] not in REGIMES:
            raise ValueError(f"{scenario_id}: invalid regime")
        if scenario["snr_db"] is not None and scenario["snr_db"] not in (15, 10, 5, 0):
            raise ValueError(f"{scenario_id}: invalid SNR")
        if not isinstance(scenario["utterance"], str):
            raise ValueError(f"{scenario_id}: utterance must be text")
        for key in ("addressed", "gaze_at_robot", "prior_engaged", "expect_respond"):
            if not isinstance(scenario[key], bool):
                raise ValueError(f"{scenario_id}: {key} must be boolean")
        if "expect_respond_gated" in scenario and not isinstance(
                scenario["expect_respond_gated"], bool):
            raise ValueError(f"{scenario_id}: expect_respond_gated must be boolean")
        seen.add(scenario_id)
        scenarios.append(scenario)
    return scenarios


def expected_response(scenario: Mapping[str, Any], attention_mode: str) -> bool:
    """Return the desired decision for the selected attention policy."""
    if attention_mode == "open":
        return bool(scenario.get("expect_respond", scenario["addressed"]))
    return bool(scenario.get("expect_respond_gated", scenario["addressed"]))


class AttentionGateProcessor:
    """Small deterministic gate with the same decision contract as a pipeline.

    ``open`` responds to any detected speech.  ``wake_or_gaze`` responds only
    to addressed speech.  ``conference`` requires gaze, an active engagement,
    or an explicit wake word, rejecting side conversations and stray words.
    """

    def __init__(
        self, attention_mode: str = "wake_or_gaze", mode: str | None = None, **_: Any,
    ) -> None:
        aliases = {"always": "open", "wake": "wake_or_gaze", "gaze": "wake_or_gaze"}
        attention_mode = mode or attention_mode
        self.attention_mode = aliases.get(attention_mode, attention_mode)
        if self.attention_mode not in ATTENTION_MODES:
            raise ValueError(f"unknown attention mode: {attention_mode}")

    def should_respond(
        self, scenario: Mapping[str, Any], speech_detected: bool = True, **_: Any,
    ) -> bool:
        if not speech_detected or not str(scenario.get("utterance", "")).strip():
            return False
        if self.attention_mode == "open":
            return True
        if not scenario.get("addressed", False):
            return False
        if self.attention_mode == "wake_or_gaze":
            return True
        utterance = str(scenario.get("utterance", "")).lower()
        wake_word = "reachy" in utterance or "hey robot" in utterance
        return bool(scenario.get("gaze_at_robot", False)
                    or scenario.get("prior_engaged", False) or wake_word)

    def decide(self, scenario: Mapping[str, Any], **kwargs: Any) -> bool:
        return self.should_respond(scenario, **kwargs)

    def process(self, scenario: Mapping[str, Any], **kwargs: Any) -> dict[str, Any]:
        respond = self.should_respond(scenario, **kwargs)
        return {"respond": respond, "attention_mode": self.attention_mode}


def _speech(duration_s: float, seed: int) -> bytes:
    """Synthesize a speech-like harmonic burst for offline acoustic replay."""
    count = max(1, round(duration_s * SAMPLE_RATE))
    t = np.arange(count, dtype=np.float64) / SAMPLE_RATE
    rng = np.random.default_rng(seed)
    fundamental = float(rng.uniform(105, 190))
    phase = float(rng.uniform(0, 2 * np.pi))
    envelope = np.minimum(1.0, t / 0.04) * np.minimum(
        1.0, (count - np.arange(count)) / (0.08 * SAMPLE_RATE))
    syllables = 0.55 + 0.45 * np.sin(2 * np.pi * 3.2 * t + phase) ** 2
    signal = sum(np.sin(2 * np.pi * fundamental * h * t + phase * h) / h
                 for h in range(1, 7)) * envelope * syllables
    signal *= 0.42 / max(1e-9, float(np.max(np.abs(signal))))
    return (np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes()


def scenario_audio(
    scenario: Mapping[str, Any], *, cache_dir: str | Path | None = None,
) -> bytes:
    """Build aligned synthetic speech/noise PCM without writing a cache."""
    duration = float(scenario.get("duration_s", 1.2))
    seed = sum(ord(char) for char in str(scenario["id"]))
    speech = _speech(duration, seed)
    if cache_dir is None:
        noise = generate_noise_bed(scenario["regime"], duration, seed=seed)
    else:
        noise = load_or_synthesize_noise(
            scenario["regime"], cache_dir, duration, seed=seed)
    return mix_at_snr(speech, noise, scenario.get("snr_db"))

def _threshold(profile: str) -> float:
    return {"energy": 0.08, "silero": 0.18, "euphon": 0.12}.get(profile, 0.12)


def synthetic_acoustic_score(pcm: bytes, profile: str = "energy") -> dict[str, Any]:
    """Score speech-like energy without requiring a VAD model."""
    profile = _vad_name(profile)
    if profile not in VAD_PROFILES:
        raise ValueError(f"unknown VAD profile: {profile}")
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    confidence = min(1.0, max(0.0, (rms - 0.004) / 0.12))
    return {
        "confidence": confidence, "rms": rms, "peak": peak,
        "speech_detected": confidence >= _threshold(profile),
        "backend": "synthetic",
    }


async def _real_vad_async(pcm: bytes, profile: str) -> float:
    profile = _vad_name(profile)
    if profile == "silero":
        module = importlib.import_module("pipecat.audio.vad.silero")
        vad_module = importlib.import_module("pipecat.audio.vad.vad_analyzer")
        params = vad_module.VADParams(
            confidence=0.5, start_secs=0.06, stop_secs=0.2, min_volume=0.0)
        analyzer = module.SileroVADAnalyzer(
            sample_rate=SAMPLE_RATE, params=params)
    elif profile == "euphon":
        module = importlib.import_module("pipecat_euphon_vad_r")
        engine = module.EuphonVADR(variant="int8", reactions=False)
        analyzer = engine.vad_analyzer()
    else:
        raise ValueError("real VAD is available only for silero and euphon")
    analyzer.set_sample_rate(SAMPLE_RATE)
    frame_count = max(1, int(analyzer.num_frames_required()))
    chunk_size = frame_count * 2
    scores: list[float] = []
    try:
        for offset in range(0, len(pcm), chunk_size):
            chunk = pcm[offset:offset + chunk_size]
            if len(chunk) < chunk_size:
                chunk = chunk.ljust(chunk_size, b"\0")
            state = await analyzer.analyze_audio(chunk)
            name = str(getattr(state, "name", state))
            value = getattr(state, "confidence", None)
            scores.append(float(value) if value is not None
                          else (1.0 if "SPEAKING" in name else 0.0))
    finally:
        cleanup = getattr(analyzer, "cleanup", None)
        if cleanup is not None:
            result = cleanup()
            if hasattr(result, "__await__"):
                await result
    # Start/stop frames should not erase an otherwise valid speaking detection.
    return float(np.max(scores)) if scores else 0.0


def real_vad_score(pcm: bytes, profile: str) -> float:
    """Run an opt-in real VAD outside an active event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_real_vad_async(pcm, profile))
    raise RuntimeError("real VAD scoring must run outside an event loop")


def score_audio(pcm: bytes, profile: str = "energy", use_real: bool = False) -> dict[str, Any]:
    """Return acoustic metrics, falling back cleanly when real VAD is absent."""
    profile = _vad_name(profile)
    result = synthetic_acoustic_score(pcm, profile)
    if not use_real or profile == "energy":
        return result
    try:
        confidence = real_vad_score(pcm, profile)
    except Exception as error:  # offline installations may not have model runtimes
        result["backend"] = "synthetic_fallback"
        result["real_vad_unavailable"] = type(error).__name__
        return result
    result.update(confidence=confidence,
                  speech_detected=confidence >= _threshold(profile), backend="real")
    return result


def compute_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate addressed recall, false wakes, F1, and hill-climb score."""
    addressed = [row for row in rows if row["addressed"]]
    unaddressed = [row for row in rows if not row["addressed"]]
    tp = sum(bool(row["predicted_respond"] and row["expected_respond"]) for row in rows)
    fp = sum(bool(row["predicted_respond"] and not row["expected_respond"]) for row in rows)
    fn = sum(bool(not row["predicted_respond"] and row["expected_respond"]) for row in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    expected_recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * expected_recall / (precision + expected_recall)
          if precision + expected_recall else 0.0)
    addressed_recall = (sum(bool(row["predicted_respond"]) for row in addressed)
                        / len(addressed)) if addressed else 0.0
    false_wake = (sum(bool(row["predicted_respond"]) for row in unaddressed)
                  / len(unaddressed)) if unaddressed else 0.0
    return {
        "count": len(rows), "true_addressed": len(addressed),
        "true_addressed_recall": addressed_recall,
        "false_wake_rate": false_wake, "precision": precision,
        "recall": addressed_recall, "expected_recall": expected_recall,
        "response_recall": expected_recall, "f1": f1,
        # The public hill-climb contract uses addressed recall minus false wakes.
        "hill_climb_score": addressed_recall - false_wake,
        "tp": tp, "fp": fp, "fn": fn,
    }


def evaluate_scenarios(
    scenarios: Sequence[Mapping[str, Any]] | str | Path,
    attention_modes: Sequence[str] = ATTENTION_MODES,
    vad_profiles: Sequence[str] = VAD_PROFILES,
    *, cache_dir: str | Path | None = None, real_vad: bool = False,
) -> dict[str, Any]:
    """Evaluate every attention/VAD combination and return a JSON-safe report."""
    if isinstance(scenarios, (str, Path)):
        scenarios = load_scenarios(scenarios)
    if isinstance(attention_modes, str):
        attention_modes = (attention_modes,)
    attention_modes = tuple(
        AttentionGateProcessor(mode).attention_mode for mode in attention_modes)
    if isinstance(vad_profiles, str):
        vad_profiles = (vad_profiles,)
    vad_profiles = tuple(_vad_name(profile) for profile in vad_profiles)
    audio: dict[str, bytes] = {}
    scores: dict[tuple[str, str], dict[str, Any]] = {}
    for scenario in scenarios:
        scenario_id = str(scenario["id"])
        audio[scenario_id] = scenario_audio(scenario, cache_dir=cache_dir)
        for profile in vad_profiles:
            scores[(scenario_id, profile)] = score_audio(
                audio[scenario_id], profile, use_real=real_vad)
    results: list[dict[str, Any]] = []
    for mode in attention_modes:
        gate = AttentionGateProcessor(mode)
        for profile in vad_profiles:
            for scenario in scenarios:
                scenario_id = str(scenario["id"])
                acoustic = scores[(scenario_id, profile)]
                predicted = gate.should_respond(
                    scenario, speech_detected=acoustic["speech_detected"])
                expected = expected_response(scenario, mode)
                results.append({
                    "scenario_id": scenario_id, "regime": scenario["regime"],
                    "attention_mode": mode, "vad_profile": profile,
                    "snr_db": scenario["snr_db"], "addressed": scenario["addressed"],
                    "gaze_at_robot": scenario["gaze_at_robot"],
                    "prior_engaged": scenario["prior_engaged"],
                    "expected_respond": expected, "predicted_respond": predicted,
                    "correct": predicted == expected,
                    "acoustic": {
                        "confidence": acoustic["confidence"], "rms": acoustic["rms"],
                        "backend": acoustic["backend"],
                    },
                })
    scoreboard: list[dict[str, Any]] = []
    overall: dict[str, dict[str, Any]] = {}
    by_regime: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in attention_modes:
        for profile in vad_profiles:
            key = f"{mode}|{profile}"
            selected = [row for row in results
                        if row["attention_mode"] == mode and row["vad_profile"] == profile]
            by_regime[key] = {}
            for regime in (*REGIMES, "overall"):
                rows = selected if regime == "overall" else [
                    row for row in selected if row["regime"] == regime]
                metrics = compute_metrics(rows)
                row = {"attention_mode": mode, "vad_profile": profile,
                       "regime": regime, **metrics}
                scoreboard.append(row)
                if regime == "overall":
                    overall[key] = metrics
                else:
                    by_regime[key][regime] = metrics
    return {
        "schema_version": 1, "scenario_count": len(scenarios),
        "attention_modes": list(attention_modes), "vad_profiles": list(vad_profiles),
        "real_vad_requested": real_vad, "results": results,
        "scoreboard": scoreboard, "overall": overall, "by_regime": by_regime,
    }


def run_evaluation(
    scenarios_path: str | Path | Sequence[Mapping[str, Any]], **kwargs: Any,
) -> dict[str, Any]:
    scenarios = (load_scenarios(scenarios_path)
                 if isinstance(scenarios_path, (str, Path)) else scenarios_path)
    return evaluate_scenarios(scenarios, **kwargs)


def format_markdown_report(report: Mapping[str, Any]) -> str:
    """Format the scoreboard as a compact, human-readable Markdown table."""
    lines = [
        "# Noisy-room evaluation scoreboard", "",
        f"Scenarios: {report['scenario_count']}", "",
        "| Attention | VAD | Regime | N | Addressed recall | False wake rate | F1 | Hill-climb |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["scoreboard"]:
        lines.append(
            f"| {row['attention_mode']} | {row['vad_profile']} | {row['regime']} "
            f"| {row['count']} | {row['true_addressed_recall']:.3f} "
            f"| {row['false_wake_rate']:.3f} | {row['f1']:.3f} "
            f"| {row['hill_climb_score']:.3f} |")
    lines.extend(["", "Hill-climb score = True Addressed Recall - False Wake Rate.", ""])
    return "\n".join(lines)


def save_report(report: Mapping[str, Any], out_dir: str | Path) -> dict[str, Path]:
    """Write clean JSON and Markdown artifacts to a caller-selected directory."""
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "report.json"
    markdown_path = destination / "report.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(format_markdown_report(report), encoding="utf-8")
    return {"json": json_path, "markdown": markdown_path}


def run_suite(
    scenarios_path: str | Path | Sequence[Mapping[str, Any]], **kwargs: Any,
) -> dict[str, Any]:
    """Compatibility alias for callers of the other eval harness."""
    return run_evaluation(scenarios_path, **kwargs)


# Descriptive aliases for interactive use and older benchmark scripts.
evaluate = run_evaluation
run_benchmark = run_evaluation


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", default=str(Path(__file__).with_name("noisy_scenarios.yaml")))
    parser.add_argument("--out-dir", default="eval-results")
    parser.add_argument("--attention-modes", nargs="+", default=list(ATTENTION_MODES))
    parser.add_argument("--vad-profiles", nargs="+", default=list(VAD_PROFILES))
    parser.add_argument("--cache-dir", default=None,
                        help="optional read-only directory containing cached WAVs")
    parser.add_argument("--real-vad", action="store_true",
                        help="opt in to lazy Silero/Euphon model scoring")
    args = parser.parse_args(argv)
    report = run_evaluation(
        args.scenarios, attention_modes=args.attention_modes,
        vad_profiles=args.vad_profiles, cache_dir=args.cache_dir, real_vad=args.real_vad)
    paths = save_report(report, args.out_dir)
    print(format_markdown_report(report), end="")
    print(f"JSON: {paths['json']}\nMarkdown: {paths['markdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
