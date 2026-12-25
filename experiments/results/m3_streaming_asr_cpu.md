# M3 streaming ASR CPU benchmark (measured)

Generated 2026-12-25T19:35:24.874990+00:00 by `bot/scripts/benchmark_streaming_asr.py`.

## Method

- Local Moonshine uses native `Transcriber.create_stream`, `add_audio`, and `stop()` with 16 kHz mono PCM in 100 ms blocks.
- Clean, kids_home (+10 dB), and conference_babble (+5 dB) variants are made with `bot/evals/dataset_builder.py`; the same PCM is sent to every backend.
- Local TTFP is the first non-empty streaming event; final latency is the final `stop()` update. Remote TTFP is not applicable to one-shot HTTP.
- Local RTF is elapsed streaming wall time / audio duration; remote RTF is HTTP round-trip time / audio duration. WER uses `bot/audition/asr_bakeoff.wer`.
- Noise beds are deterministic synthetic audio, not recorded room noise. First-clip measurements can include model warm-up.

## Environment

- CPU: Intel(R) Core(TM) Ultra 7 165H
- Platform: Linux-7.3.8-arch1-1-x86_64-with-glibc2.44
- Python: 3.13.3 (22 logical CPUs)

## Results

Latency values are milliseconds; RTF and WER are fractions (WER 0.10 = 10%).

| Backend | Model | Condition | Successful clips | TTFP p50 ms | Final/HTTP p50 ms | RTF mean | WER mean |
|---|---|---|---:|---:|---:|---:|---:|
| moonshine_local | tiny | clean | 3 | 157.13 | 12.61 | 0.368 | 0.0959 |
| moonshine_local | tiny | kids_home | 3 | 95.28 | 111.12 | 0.407 | 0.1216 |
| moonshine_local | tiny | conference_babble | 3 | 123.63 | 110.75 | 0.389 | 0.1216 |
| moonshine_local | base | clean | 3 | 83.79 | 13.19 | 0.455 | 0.1216 |
| moonshine_local | base | kids_home | 3 | 85.66 | 13.74 | 0.480 | 0.0959 |
| moonshine_local | base | conference_babble | 3 | 90.75 | 354.21 | 0.605 | 0.1424 |
| openai_http | nemotron-3-5-asr-0-6b | clean | 3 | n/a | 479.31 | 0.122 | 0.1424 |
| openai_http | nemotron-3-5-asr-0-6b | kids_home | 3 | n/a | 439.45 | 0.100 | 0.1424 |
| openai_http | nemotron-3-5-asr-0-6b | conference_babble | 3 | n/a | 413.25 | 0.097 | 0.1424 |
| openai_http | qwen3-asr-1-7b | clean | 3 | n/a | 542.49 | 0.144 | 0.0959 |
| openai_http | qwen3-asr-1-7b | kids_home | 3 | n/a | 538.61 | 0.124 | 0.0721 |
| openai_http | qwen3-asr-1-7b | conference_babble | 3 | n/a | 552.88 | 0.125 | 0.0721 |
| openai_http | kitten-asr-medium | clean | 3 | n/a | 954.37 | 0.230 | 0.1186 |
| openai_http | kitten-asr-medium | kids_home | 3 | n/a | 792.04 | 0.195 | 0.0978 |
| openai_http | kitten-asr-medium | conference_babble | 3 | n/a | 771.82 | 0.183 | 0.0978 |

Architecture fallback notes:

- `base` used `BASE` (fallback=true); native streaming methods were still exercised.

Per-clip measurements are in the adjacent JSON file.

## Reproduce

```bash
PYTHONPATH=bot bot/.venv/bin/python bot/scripts/benchmark_streaming_asr.py --out-dir experiments/results
```

For remote models, set `OPENAI_BASE_URL` and `OPENAI_API_KEY` (or `LLMC_API_KEY`) in the environment; neither value is written to these reports.
