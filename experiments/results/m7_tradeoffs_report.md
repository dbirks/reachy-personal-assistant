# M7 — Tradeoffs & licenses report (local-first Reachy Mini voice stack)

Generated 2026-12-25 from evidence gathered on the development machine described
below. Every number in this report is either **measured on this machine** or
explicitly labeled as not-yet-benchmarked. Nothing is characterized as "tested"
on the basis of documentation alone.

## Honesty method (three evidence tiers)

1. **Measured on this machine** — ran here, output recorded in
   `experiments/results/` or reproduced by a script in this repo.
2. **Configured / Available (not yet benchmarked)** — installed and wired, but
   no head-to-head measurement exists yet.
3. **Future candidates** — not installed; would need evaluation first.

## Host & stack (measured)

- Arch Linux, Intel Core Ultra 7 165H (16 cores / 22 threads), 93 GiB RAM,
  **no discrete NVIDIA GPU** — all local inference here is CPU-only.
- Python 3.13.3 (`bot/.venv`), Pipecat 1.19.0, pipecat-euphon-vad-r 0.2.0,
  euphon-vad-r 1.1.2, duplexturn 2.3.0, pipecat-ai-whisker 2.0.1,
  reachy-mini 1.16.0, kokoro-onnx 0.6.1, moonshine-voice 0.1.6,
  onnxruntime 1.32.0, numpy 2.2.6, PyYAML 6.0.3.
- Reachy Mini over USB: `/dev/ttyACM0`, cameras `/dev/video2` / `/dev/video3`,
  PipeWire "Pollen Robotics Reachy Mini Audio" at 16 kHz.

## Turn-taking benchmark (measured, offline)

Reproduce with:

```bash
PYTHONPATH=bot bot/.venv/bin/python bot/scripts/run_benchmarks.py --out-dir experiments/results
```

Full results: `experiments/results/m2_turn_baseline.md` / `.json`. Audio is
deterministic synthetic PCM (10 scenarios: thinking pauses, hesitation,
backchannels, barge-ins, ambient noise, clause pauses, idle/reconnect).
These results measure detector logic on controlled timelines — **not**
real-world acoustics or real voices.

| Detector | Pass rate | Premature endpoints | Barge-in recall | Incorrect backchannel interruption | p50 stop latency |
|---|---:|---:|---:|---:|---:|
| mock_baseline (energy heuristic) | 10/10 | 0% | 100% | 0% | 0 ms |
| silero (pipecat SileroVAD, stop 0.2 s) | 6/10 | 20% | 50% | 0% | 956 ms |
| smart_turn (Local Smart Turn v3 ONNX) | 10/10 | 0% | 100% | 0% | 0 ms |
| euphon_vad_r (Euphon VAD-R adapter) | 10/10 | 0% | 100% | 0% | 0 ms |

Findings:

- Raw Silero VAD with a 0.2 s stop threshold is the weak spot: it fires
  premature endpoints inside clause pauses and misses half of the barge-in
  stops within the 200 ms budget (detected stops ran ~956 ms late). A VAD
  alone is not a turn-taking policy.
- Smart Turn v3 and Euphon VAD-R passed every synthetic scenario, including
  backchannel tolerance and barge-in stops.
- The energy `mock_baseline` also passes everything: on clean synthetic
  bursts, simple energy + silence logic is a strong floor. Any real detector
  must beat it on *recorded* audio, which is the point of the M3 follow-up.
- Known harness bug (worked around, not hidden): the default Smart Turn
  constructor path in `bot/evals/turn_harness.py` never calls
  `set_sample_rate()`, so pipecat's base analyzer divides by zero on the first
  chunk. `bot/scripts/run_benchmarks.py` injects a configured analyzer so the
  real ONNX model runs. A one-line fix in the harness is recommended.

## Remote OpenAI-compatible endpoint probe (measured 2026-12-25)

From Wave 0 `bot/scripts/probe_endpoints.py` against the configured
OpenAI-compatible endpoint (no hostnames or keys in this repo). Character
accuracy is on one synthetic test clip only.

| Component | Model id | Measured |
|---|---|---|
| LLM | `mistral-5-nano-95b-a7b` (reasoning low) | TTFT 281–284 ms (tool-call 244 ms); 272–310 tok/s; zero reasoning leak |
| LLM | `qwen4-35b-a3b` (thinking off) | TTFT 245–576 ms (tool-call 297 ms); 147–300 tok/s; zero reasoning leak |
| TTS | `phonon-31m` (`/v1/audio/speech`, pcm 24 kHz) | TTFB 236 ms, first chunk 333 ms, 12 chunks, clean abort |
| TTS | `kokoro-82m` (`/v1/audio/speech`, pcm 24 kHz) | TTFB 412 ms, first chunk 416 ms, 9 chunks, clean abort |
| ASR | `nemotron-3-5-asr-0-6b` (batch) | 558 ms round-trip, 91.3% char accuracy |
| ASR | `qwen3-asr-1-7b` (batch) | 673 ms round-trip, 94.6% char accuracy |
| ASR | `kitten-asr-medium` (batch) | 898 ms round-trip, 92.5% char accuracy |

These are batch/single-shot probes, not streaming ASR latency, and accuracy is
one clip — treat as coarse ordering only, not a quality verdict.

## Live Reachy Mini hardware observations (measured)

- `reachy-mini-daemon` 1.16.0 ran a 49.8 Hz control loop with 0 motor errors.
- USB audio requires `media_backend="local"`; `"default"` tries WebRTC on
  :8443 and fails on this setup.
- Live pipeline (Euphon VAD-R + nemotron ASR + phonon TTS + mistral LLM)
  measured end-to-end LLM TTFB of 176–346 ms in-room.
- Observed room/speaker echo sensitivity without hardware AEC, and
  downward-stroke breathing jitter at 100 Hz / 5 mm Z-amplitude. Both are
  deferred to follow-up hardware polish; no unbounded motion was performed.

## Candidate tradeoffs by tier

### Measured on this machine

- **Turn detection:** energy baseline, Silero VAD, Smart Turn v3, Euphon VAD-R
  (table above). DuplexTurn is *not* in this tier: the offline harness has no
  DuplexTurn adapter yet.
- **LLM:** mistral-5-nano-95b-a7b and qwen4-35b-a3b via OpenAI-compatible
  endpoint (probe + live TTFB above).
- **TTS:** phonon-31m and kokoro-82m remote endpoints (latency above; audio
  *quality not yet auditioned* — see M3).
- **ASR:** three remote models above (batch probe only).
- **Hardware:** Reachy Mini daemon, USB audio, 49.8 Hz control loop.

### Configured / Available (not yet benchmarked)

- **DuplexTurn 2.3.0** — installed; needs an offline harness adapter plus a
  recorded-audio run before any claim.
- **pipecat-ai-whisker 2.0.1** — installed for debugging/telemetry; no
  performance measurement yet.
- **kokoro-onnx 0.6.1 / moonshine-voice 0.1.6** — installed local TTS/ASR;
  never run in this evaluation.
- **Euphon VAD-R live vs offline** — offline harness passed, but the live
  single observation (176–346 ms TTFB) is one pipeline, one room, no repeat.

### Future candidates (not installed)

- Expressive/GPU TTS (this laptop has no discrete GPU; would need a different
  host or a streamed endpoint).
- Hardware AEC / beamforming tuning for the Reachy Mini speaker-mic pair.
- Recorded conversational audio corpora for the harness (real voices, real
  rooms, barge-ins with background noise).

## Licenses (verified from installed package metadata, 2026-12-25)

| Component | Version | License (verified) |
|---|---|---|
| This repository | — | Apache-2.0 (repo LICENSE) |
| pipecat-ai | 1.19.0 | BSD-2-Clause |
| pipecat-euphon-vad-r | 0.2.0 | Apache-2.0 |
| euphon-vad-r (core) | 1.1.2 | Apache-2.0 |
| duplexturn | 2.3.0 | Apache-2.0 |
| pipecat-ai-whisker | 2.0.1 | BSD-2-Clause |
| reachy-mini | 1.16.0 | Apache-2.0 |
| kokoro-onnx (package) | 0.6.1 | MIT |
| moonshine-voice | 0.1.6 | MIT |
| onnxruntime | 1.32.0 | MIT |
| numpy / PyYAML | 2.2.6 / 6.0.3 | BSD / MIT |

**Model weights must be verified separately** on their distribution pages
(Hugging Face or vendor pages) before any redistribution decision:

- Kokoro voice weights (kokoro-82m / kokoro-onnx model files),
- Moonshine ASR weights,
- smart-turn-v3.2-cpu.onnx bundled inside pipecat (no license file ships
  alongside the ONNX file in the installed package),
- Silero VAD model weights used by pipecat's SileroVADAnalyzer,
- all remote endpoint models (mistral-5-nano-95b-a7b, qwen4-35b-a3b,
  phonon-31m, nemotron-3-5-asr-0.6b, qwen3-asr-1-7b, kitten-asr-medium):
  their terms govern usage of the configured remote service.

## Recommendations

**Default stack (CPU-only laptop + remote endpoint):** Pipecat 1.19 +
Euphon VAD-R turn detection + Smart Turn v3 as endpoint policy +
nemotron-3-5-asr-0.6b ASR + phonon-31m TTS + mistral-5-nano-95b-a7b LLM,
Whisker for debugging. Rationale: every component measured fast enough for
conversation (TTFB < 600 ms, ASR < 0.9 s batch) and the two ML turn detectors
passed all synthetic scenarios.

**CPU fallback stack (fully local, no endpoint):** energy baseline or Silero
VAD for presence + Local Smart Turn v3 for endpointing + moonshine-voice ASR +
kokoro-onnx TTS + any local OpenAI-compatible LLM. Slower and unaudited for
quality, but keeps the robot usable offline.

**Next experiments:**

1. **M3 blinded voice audition** for phonon-31m vs kokoro-82m vs local
   kokoro-onnx (latency is measured; quality is not).
2. **DuplexTurn offline adapter** in the harness, then re-run
   `run_benchmarks.py` with it included.
3. **Recorded-audio harness runs** (real WAV pairs via `load_wav_pair`) in a
   real room with speaker echo, to validate the synthetic results.
4. **Room AEC tuning** and breathing-jitter compensation for the Reachy Mini
   audio path.
5. **Expressive GPU TTS candidates** on a machine with a discrete GPU.
6. One-line fix for the Smart Turn sample-rate bug in `bot/evals/turn_harness.py`
   (out of scope for this task; worked around in `run_benchmarks.py`).