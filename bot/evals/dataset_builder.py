"""Offline dataset catalog and deterministic acoustic mixing utilities.

No dataset is downloaded by this module.  Recordings belong in a caller-owned
cache outside the repository; synthetic beds make tests and CI reproducible.
"""
from __future__ import annotations

import wave
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

SAMPLE_RATE = 16000
NoiseKind = Literal["quiet", "kids_home", "conference_babble"]

OPEN_DATASETS = {
    "esc50": {
        "name": "ESC-50", "url": "https://github.com/karolpiczak/ESC-50",
        "license": "CC-BY-4.0",
        "roles": ["crying_baby", "laughing", "coughing", "keyboard_typing",
                  "door_wood_knock", "clapping"],
        "description": "Environmental and household transient examples.",
    },
    "demand": {
        "name": "DEMAND", "url": "https://www.hlt.utdallas.edu/~oprompon/demand/",
        "license": "CC-BY-SA-3.0",
        "roles": ["DLIVING", "DKITCHEN", "OMEETING", "PCAFETER"],
        "description": "Room-noise recordings for living, kitchen, meeting and café regimes.",
    },
    "musan": {
        "name": "MUSAN", "url": "https://www.openslr.org/17/",
        "license": "CC-BY-4.0",
        "roles": ["multi-talker speech babble", "noise"],
        "description": "OpenSLR SLR17 music, speech and noise corpus.",
    },
    "librispeech_dev_clean": {
        "name": "OpenSLR SLR12", "url": "https://www.openslr.org/12/",
        "license": "CC-BY-4.0", "roles": ["clean speech utterances"],
        "description": "Clean LibriSpeech development utterances.",
    },
}


def _samples(value: bytes | bytearray | memoryview | np.ndarray | Sequence[int]) -> np.ndarray:
    """Return a float64 copy of little-endian signed 16-bit PCM samples."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if len(raw) % 2:
            raise ValueError("int16 PCM must contain complete samples")
        return np.frombuffer(raw, dtype="<i2").astype(np.float64)
    array = np.asarray(value)
    if array.dtype.kind == "f":
        # Floating-point input is normalized audio, not an int16 sample array.
        return np.clip(array, -1.0, 1.0).astype(np.float64) * 32767.0
    if array.size and np.max(np.abs(array.astype(np.int64))) > 32767:
        raise ValueError("PCM samples must fit in signed 16 bits")
    return array.astype(np.float64)


def _pcm(values: np.ndarray) -> bytes:
    # Clip before conversion: casting an out-of-range float to int16 can wrap.
    return (np.clip(np.rint(values), -32768, 32767)).astype("<i2").tobytes()


def mix_at_snr(
    signal_pcm16: bytes | np.ndarray | Sequence[int],
    noise_pcm16: bytes | np.ndarray | Sequence[int],
    snr_db: float | None,
) -> bytes:
    """Mix mono PCM at a target SNR, with deterministic peak protection.

    ``None`` means no added noise.  Noise is repeated or truncated to the
    signal length.  The noise gain is calibrated by RMS before a single final
    peak-limiting pass; thus clipping cannot change the int16 sample type.
    """
    signal = _samples(signal_pcm16)
    noise = _samples(noise_pcm16)
    if not len(signal):
        return b""
    if snr_db is None or not len(noise) or not np.any(noise):
        return _pcm(signal)
    if len(noise) < len(signal):
        noise = np.resize(noise, len(signal))
    else:
        noise = noise[: len(signal)]
    signal_rms = float(np.sqrt(np.mean(signal * signal)))
    noise_rms = float(np.sqrt(np.mean(noise * noise)))
    if signal_rms == 0:
        return _pcm(signal)
    # SNR is a power ratio, while RMS is an amplitude ratio.
    gain = signal_rms / max(noise_rms, 1e-12) / (10.0 ** (float(snr_db) / 20.0))
    mixed = signal + noise * gain
    peak = float(np.max(np.abs(mixed)))
    if peak > 32767:
        mixed *= 32767.0 / peak
    return _pcm(mixed)


def _bed(
    kind: NoiseKind, count: int, seed: int, sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(count, dtype=np.float64) / sample_rate
    duration = count / sample_rate
    floor = rng.normal(0.0, 0.0012 if kind == "quiet" else 0.004, count)
    if kind in ("quiet", "kids_home"):
        # A gently low-passed room floor leaves room for high-frequency events.
        kernel = np.ones(9, dtype=np.float64) / 9
        floor = np.convolve(floor, kernel, mode="same")[:count]
        floor *= 3.0 if kind == "quiet" else 2.0
    if kind == "quiet":
        return floor
    if kind == "kids_home":
        # High-pitched, short formant squeaks plus sparse impulsive transients.
        for _ in range(max(1, int(duration * 2))):
            start = int(rng.integers(0, max(1, count - 1600)))
            length = int(rng.integers(500, 2400))
            tt = np.arange(length) / sample_rate
            freq = float(rng.uniform(800, 2800))
            env = np.sin(np.pi * np.arange(length) / length) ** 2
            squeak = (np.sin(2 * np.pi * freq * tt)
                      + 0.35 * np.sin(2 * np.pi * freq * 1.8 * tt)) * env
            floor[start:start + length] += 0.16 * squeak[: max(0, min(length, count - start))]
        for _ in range(max(1, int(duration * 0.7))):
            start = int(rng.integers(0, count))
            length = min(180, count - start)
            floor[start:start + length] += rng.normal(0, 0.32, length) * np.exp(
                -np.arange(length) / 35.0)
        return floor
    # Several modulated harmonic voices make dense speech-band babble.
    for _ in range(6):
        fundamental = float(rng.uniform(150, 240))
        phase = float(rng.uniform(0, 2 * np.pi))
        syllable = 0.45 + 0.55 * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2.2, 4.5) * t + phase))
        voice_wave = sum(
            np.sin(2 * np.pi * fundamental * h * t + phase * h) / h
            for h in range(1, 9)
            if fundamental * h <= min(3200, sample_rate / 2)
        )
        floor += 0.055 * voice_wave * syllable
    return floor


def generate_noise_bed(
    kind: NoiseKind, duration_s: float, sample_rate: int = SAMPLE_RATE, seed: int = 0,
) -> bytes:
    """Generate deterministic mono signed-16 PCM; no recordings are required."""
    if kind not in ("quiet", "kids_home", "conference_babble"):
        raise ValueError(f"unknown noise kind: {kind}")
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    count = max(1, round(duration_s * sample_rate))
    values = _bed(kind, count, seed, sample_rate)
    return _pcm(np.clip(values, -1.0, 1.0) * 32767)


def _read_wav(path: Path) -> bytes | None:
    """Read 16-bit WAV PCM, downmix channels, and resample to 16 kHz."""
    try:
        with wave.open(str(path), "rb") as stream:
            channels = stream.getnchannels()
            rate = stream.getframerate()
            if channels < 1 or rate <= 0 or stream.getsampwidth() != 2:
                return None
            raw = stream.readframes(stream.getnframes())
        if not raw:
            return None
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float64)
        samples = samples.reshape(-1, channels).mean(axis=1)
        if rate != SAMPLE_RATE and len(samples) > 1:
            target_count = max(1, round(len(samples) * SAMPLE_RATE / rate))
            source_positions = np.arange(len(samples), dtype=np.float64)
            target_positions = np.linspace(0, len(samples) - 1, target_count)
            samples = np.interp(target_positions, source_positions, samples)
        return _pcm(samples)
    except (OSError, wave.Error, ValueError):
        return None


def load_or_synthesize_noise(
    kind: NoiseKind, cache_dir: str | Path | None, duration_s: float, seed: int = 0,
) -> bytes:
    """Use a matching cached WAV (downmixed/resampled to 16 kHz), else synthesize.

    Paths containing the kind (including kind-named subdirectories) are
    preferred.  A single unnamed WAV is accepted when no other regime is named.
    """
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    directory = Path(cache_dir) if cache_dir is not None else None
    candidates: list[Path] = []
    if directory is not None and directory.is_dir():
        wavs = sorted(path for path in directory.rglob("*")
                      if path.is_file() and path.suffix.lower() == ".wav")
        candidates = [path for path in wavs
                      if kind in str(path.relative_to(directory)).lower()]
        # A single unnamed WAV is unambiguous and useful in small caches.
        known_kinds = ("quiet", "kids_home", "conference_babble")
        unnamed = not any(kind_name in str(wavs[0].relative_to(directory)).lower()
                          for kind_name in known_kinds) if len(wavs) == 1 else False
        if not candidates and unnamed:
            candidates = wavs
    for path in sorted(set(candidates)):
        pcm = _read_wav(path)
        if pcm is not None:
            count = max(1, round(duration_s * SAMPLE_RATE))
            samples = _samples(pcm)
            if not len(samples):
                continue
            if len(samples) < count:
                samples = np.resize(samples, count)
            return _pcm(samples[:count])
    return generate_noise_bed(kind, duration_s, seed=seed)
