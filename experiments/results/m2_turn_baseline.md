# M2 turn-taking baseline (measured)

Generated 2026-12-25T17:12:50+00:00 by `bot/scripts/run_benchmarks.py`.

## How to reproduce

```bash
PYTHONPATH=bot bot/.venv/bin/python bot/scripts/run_benchmarks.py --out-dir experiments/results
```

## Honesty notes

- Audio is deterministic synthetic PCM (harmonic bursts), not recordings of real people; these results measure detector logic on controlled timelines, not real-world acoustics.
- `mock_baseline` is a transparent energy/silence heuristic, not a machine-learning model.
- Everything below was measured on this machine, offline; no endpoints were contacted and no credentials are present in these files.
- The harness default Smart Turn path crashes (analyzer sample rate is never set); this driver injects a configured analyzer so the real Local Smart Turn v3 ONNX model runs. See the M7 tradeoffs report.

## Environment

- Python 3.13.3 on Linux 7.3.8-arch1-1 x86_64; CPU: Intel(R) Core(TM) Ultra 7 165H (22 threads)
- Packages: pipecat-ai==1.19.0, pipecat-euphon-vad-r==0.2.0, duplexturn==2.3.0, pipecat-ai-whisker==2.0.1, kokoro-onnx==0.6.1, moonshine-voice==0.1.6, onnxruntime==1.32.0, numpy==2.2.6, PyYAML==6.0.3

# Acoustic turn-taking evaluation

| Detector | Scenarios | Passed | Pass rate | Premature endpoint rate | Interruption recall | Incorrect backchannel rate | False self-trigger rate | p50 stop ms | p95 stop ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mock_baseline | 10 | 10 | 100.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0 | 0.0 |
| silero | 10 | 6 | 60.0% | 20.0% | 50.0% | 0.0% | 0.0% | 956.0 | 956.0 |
| smart_turn | 10 | 10 | 100.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0 | 0.0 |
| euphon_vad_r | 10 | 10 | 100.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0 | 0.0 |

## Scenario results

| Detector | Scenario | Repetition | Result | Failures |
|---|---|---:|---|---|
| mock_baseline | thinking_pause | 0 | PASS | none |
| mock_baseline | hesitation_self_correction | 0 | PASS | none |
| mock_baseline | listener_backchannel | 0 | PASS | none |
| mock_baseline | hard_barge_in | 0 | PASS | none |
| mock_baseline | ambient_noise | 0 | PASS | none |
| mock_baseline | long_story_clause_pauses | 0 | PASS | none |
| mock_baseline | background_tool_while_chatting | 0 | PASS | none |
| mock_baseline | explicit_cancel_and_timeout | 0 | PASS | none |
| mock_baseline | rapid_alternating_qa | 0 | PASS | none |
| mock_baseline | idle_and_reconnect | 0 | PASS | none |
| silero | thinking_pause | 0 | PASS | none |
| silero | hesitation_self_correction | 0 | PASS | none |
| silero | listener_backchannel | 0 | PASS | none |
| silero | hard_barge_in | 0 | FAIL | required barge-in stop was not detected within the latency budget |
| silero | ambient_noise | 0 | PASS | none |
| silero | long_story_clause_pauses | 0 | FAIL | premature endpoint during an internal user pause |
| silero | background_tool_while_chatting | 0 | FAIL | premature endpoint during an internal user pause |
| silero | explicit_cancel_and_timeout | 0 | FAIL | required barge-in stop was not detected within the latency budget |
| silero | rapid_alternating_qa | 0 | PASS | none |
| silero | idle_and_reconnect | 0 | PASS | none |
| smart_turn | thinking_pause | 0 | PASS | none |
| smart_turn | hesitation_self_correction | 0 | PASS | none |
| smart_turn | listener_backchannel | 0 | PASS | none |
| smart_turn | hard_barge_in | 0 | PASS | none |
| smart_turn | ambient_noise | 0 | PASS | none |
| smart_turn | long_story_clause_pauses | 0 | PASS | none |
| smart_turn | background_tool_while_chatting | 0 | PASS | none |
| smart_turn | explicit_cancel_and_timeout | 0 | PASS | none |
| smart_turn | rapid_alternating_qa | 0 | PASS | none |
| smart_turn | idle_and_reconnect | 0 | PASS | none |
| euphon_vad_r | thinking_pause | 0 | PASS | none |
| euphon_vad_r | hesitation_self_correction | 0 | PASS | none |
| euphon_vad_r | listener_backchannel | 0 | PASS | none |
| euphon_vad_r | hard_barge_in | 0 | PASS | none |
| euphon_vad_r | ambient_noise | 0 | PASS | none |
| euphon_vad_r | long_story_clause_pauses | 0 | PASS | none |
| euphon_vad_r | background_tool_while_chatting | 0 | PASS | none |
| euphon_vad_r | explicit_cancel_and_timeout | 0 | PASS | none |
| euphon_vad_r | rapid_alternating_qa | 0 | PASS | none |
| euphon_vad_r | idle_and_reconnect | 0 | PASS | none |

