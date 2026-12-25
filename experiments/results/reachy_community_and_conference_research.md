# Reachy Mini community and conference-room voice research

## Scope and evidence

This is a research note for the next hill-climbing wave, not a hardware validation report. No motors were moved, no audio was captured, and no latency benchmark was run. The laptop is treated as CPU-only because it has no discrete NVIDIA GPU.

- **V — verified locally:** source in the installed `reachy_mini 1.16.0` or `moonshine-voice 0.1.6` packages. This verifies API/source behavior, not runtime performance.
- **W — web-documented:** primary documentation, source, model cards, or issues. Performance numbers are the publisher's, not measurements on this laptop.
- **C — community report:** an individual issue report; useful hypotheses, not a universal specification.

Public URLs are collected at the end. Do not commit recordings, transcripts, credentials, private endpoints, or raw audio caches when turning these notes into experiments.

## 1. Antenna quiver and smooth idle motion

### What is actually known

1. **The official mechanical explanation is backlash at the vertical rest pose.** Pollen Robotics says motors 17/18 can shake at 0° because the gearbox is in an unstable equilibrium; a roughly 10° offset lets gravity take up play in one direction. The merged fix, PR #952, changed the default rest position rather than relying on one PID tune for every unit [S1, S2].
2. **The installed SDK already contains that mitigation.** `INIT_ANTENNAS_JOINT_POSITIONS` is `[-0.1745, 0.1745]` radians (about ±10°), and `wake_up()` uses it. The installed hardware config has antenna PID `[200, 0, 0]`; Stewart motors are `[300, 0, 0]` [V, S7].
3. **A single community unit found a PWM-quantization threshold.** Issue #1656 reports 0.6–0.9° peak-to-peak oscillation at 9–13 Hz with shipped `P=200`, and no oscillation at `P<=127` in its tests, with hunting beginning at `P=128`. Its proposed explanation is whole-PWM rounding around a small positive position error. The XL330 manual documents `KPP = KPP(TBL)/128` and 4096-pulse position resolution, but not that rounding rule [C, S3, S4]. Do not generalize the exact threshold to every robot. Per-unit friction and backlash can explain why only one antenna hunts; the proposed positive-error rounding is an asymmetric-deadband hypothesis, not a measured universal minimum angular step.
4. **A 50 Hz hunting theory is not established.** The community evidence supports backlash, friction, gain quantization, and slow target updates as interacting mechanisms. It does not prove a minimum angular step or a 50 Hz control-frequency root cause.
5. **Slow head breathing has a separate report.** Conversation-app issue #224 describes a 5 mm, 0.1 Hz z sine wave and visible shiver during slow descent. Its author's throttle/dead-band/EMA experiments did not eliminate the jitter; a pitch-based nod was a workaround. The maintainer cautioned that high control frequency itself is not necessarily the problem [C, S6].

### What the official conversation app does now

The current web `moves.py` is newer than the pinned version in issue #224. It uses a 60 Hz control loop, `REST_ANTENNAS = (-0.1745, 0.1745)`, and the same offset for breathing neutral. It separates primary moves from additive speech/face offsets, freezes antennas while listening, suppresses idle breathing, blends back after listening, and uses a minimum-jerk `SettleMove` to return slowly to rest [W, S5]. Its breathing still combines 5 mm z motion at 0.1 Hz with opposite 15° antenna sway at 0.5 Hz. Notably, the phase-2 antenna sine is centered at `[sway, -sway]`, not added to `REST_ANTENNAS`; the offset is not a guaranteed cure during sway.

The older pinned source in issue #224 used a 100 Hz loop and neutral antennas `[0, 0]`. Do not copy that older neutral pose into the fork. Prefer the SDK's offset rest pose, interpolation/minimum-jerk easing, listening freeze, and slow settling. A software-only first experiment is to quantize/hysteresis small antenna targets and replace tiny z breathing with a gentle pitch nod; any PID or physical motion test needs a separate bounded-motion brief.

## 2. Four-mic audio, DoA/AEC, and PipeWire reliability

### Verified SDK behavior

- `MediaBackend.LOCAL` means local IPC camera input plus direct local GStreamer audio. It does **not** mean “use ALSA directly.” The daemon normally owns the hardware media server; avoid having the daemon and a second client open the same device simultaneously [V, S7].
- On Linux, a detected Reachy Mini card selects GStreamer's `pulsesrc`/`pulsesink`. If no card is found, the fallback is `autoaudiosrc`/`autoaudiosink`; that fallback can silently select the wrong microphone. The Wireless CM4 `.asoundrc` path instead uses ALSA aliases and `dmix`/`dsnoop` [V, S8].
- The local pipeline defaults to 16 kHz, stereo, float32 at the appsink. When the card is absent, it can pair `webrtcdsp` with `webrtcechoprobe` for software AEC, with a far-end playback reference and a 48 kHz S16LE DSP chain [V, S8, S11].
- `AudioDoA` reads the ReSpeaker USB vendor-control `DOA_VALUE_RADIANS` and returns `(angle_radians, speech_detected)`; firmware 2.1.0 or newer is required. This is a USB control interface, not a standard HID DoA stream. The control table also exposes AEC, fixed-beam, selected-channel/azimuth, noise-suppression, and AGC parameters [V, S9, S10].
- The normal Python audio interface exposes stereo processed audio, **not four raw microphone channels**. The XVF3800 hardware can process four microphones with AEC, beamforming, dereverberation, noise suppression, and AGC, but raw four-channel access is not established by this SDK [V, W, S12, S13].

### Why `GstPulseSrc` can appear to time out

`GstPulseSrc` is the C element type behind the GStreamer factory name **`pulsesrc`**; it is not a separate Python audio API. The source connects to a PulseAudio-compatible server and waits for context and recording-stream readiness. A state-change timeout can therefore involve PipeWire-Pulse, a stale/wrong device name, format negotiation, clocking, or device ownership. The error text and GStreamer bus debug log are needed before choosing a cause [W, S14].

PipeWire's separate `pipewiresrc` element has its own connection/autoconnect issues; do not conflate that bug with `pulsesrc`. The reported PipeWire issue #3884 is about `pipewiresrc` with `autoconnect=false`, not proof of a Reachy Mini `pulsesrc` defect [W, S15].

### Reliable Arch + PipeWire pattern

1. Keep one audio owner. Use PipeWire-Pulse for desktop USB audio; do not run an independent ALSA `dmix`/`dsnoop` configuration alongside it without a deliberate reason.
2. Let the SDK/daemon own media, or explicitly release daemon media before a direct client opens the card. Avoid `autoaudiosrc` fallback; select the intended source and sink explicitly.
3. Inspect read-only state with `wpctl status`, `pactl list sources short`, `gst-inspect-1.0 pulsesrc`, and `GST_DEBUG=pulsesrc:5`. Check the actual bus error rather than only the timeout.
4. Preserve the SDK's 16 kHz stereo capture and resample/downmix for ASR. Keep the AEC far-end reference in the same clocked pipeline when software AEC is used.
5. For the Wireless CM4 ALSA-alias path, respect the SDK's deliberate choice: its source comments say ALSA avoids PipeWire clock issues. Do not copy that embedded configuration blindly to a Lite/desktop USB setup.
6. On pipeline errors, close and rebuild once with bounded backoff; close the USB DoA handle and avoid a tight restart loop. PR #1243 proposes explicit device selection but was open and marked untested on real hardware when reviewed [W, S16].
7. Test capture and playback with short synthetic signals only. Keep any recordings in ignored scratch storage, never in the public repository.

## 3. Conference-room speaker locking and addressee detection

### Separate the problems

- **AEC/NS/AGC** cleans the signal; it does not identify who is speaking.
- **Speaker verification** compares an utterance with an enrolled speaker embedding. It can implement a voice lock, but needs consent, enrollment, a threshold, and enough clean speech.
- **Diarization** labels anonymous speakers over time. It does not by itself prove that speaker 0 is the intended user.
- **Addressee detection** should fuse wake-word/KWS, direction, and optionally frontal face/gaze. DoA or gaze alone is a weak identity signal, especially with children or several people nearby.

### Front-end choices

| Option | What it solves | Practical CPU/latency/license notes | Recommendation |
|---|---|---|---|
| RNNoise | Neural noise suppression, not AEC or AGC | 48 kHz mono C library; small CPU-friendly recurrent model; BSD-3-Clause [S17, S18] | Good first A/B denoiser after hardware AEC; measure artifacts and added delay. |
| DeepFilterNet | Full-band 48 kHz speech enhancement | Real-time Rust and PipeWire LADSPA exist; LADSPA minimum STFT latency is 20 ms plus host delay. Python/PyTorch can use CPU or GPU; dual MIT/Apache-2.0 [S19] | Evaluate when RNNoise is insufficient; do not assume zero latency. |
| SpeexDSP | Classic NS, AGC, VAD preprocessing | CPU DSP; BSD-3-Clause; no far-end reference for AEC by itself [S20] | Lightweight fallback, but not a conference speaker lock. |
| WebRTC APM / GStreamer `webrtcdsp` | AEC + NS + AGC with near/far streams | CPU; WebRTC uses a BSD-style license, while GStreamer plugin packaging is LGPL-2.1 [S21, S22] | Already the SDK fallback; test before adding another denoiser. Needs the playback reference. |

The XVF3800 already provides hardware AEC/beamforming/post-processing. Start there, then compare one software front end at a time. Stacking several noise suppressors can increase musical noise and latency without improving speaker identity.

### Speaker and diarization options

| Option | What it can do | Constraints and evidence | Fit for a voice lock |
|---|---|---|---|
| WeSpeaker ONNX | Speaker embeddings, verification, and diarization recipes | Apache-2.0 code; pretrained weights follow their dataset licenses. ONNX export is available [S23] | Best small option **after enrollment**; verify threshold on noisy multi-talker audio. |
| 3D-Speaker | Verification and audio/video diarization toolkit | Apache-2.0 code; ONNX Runtime export and CPU benchmarks are documented, but this is not my hardware measurement [S24] | Useful alternative embedding backend; model/dataset license review still required. |
| sherpa-onnx | Local speaker identification, verification, diarization, and KWS APIs | Apache-2.0 runtime; individual models have separate licenses [S25] | Convenient integration point, especially with streaming ASR/KWS. |
| Streaming Sortformer | Streaming speaker diarization, up to four speakers | 117M parameters, 16 kHz mono, NeMo/PyTorch; NVIDIA Open Model License. Publisher RTF used an RTX 6000 Ada GPU [S26] | Anonymous speaker activity, not identity locking; heavier than the first MVP. |
| Multitalker Parakeet Streaming | Streaming multi-talker ASR with speaker activity input | 600M model, NVIDIA Open Model License; requires diarization and one ASR instance per speaker [S27] | Powerful but compute-heavy; not the first CPU-only hill climb. |
| Installed Moonshine | Streaming transcript events and optional speaker spans/diarization | Verified Python API in `moonshine-voice 0.1.6`; no identity-lock or latency validation [V, S28] | Investigate for speaker labels, not as proof of verification. |

### Addressee fusion

`openWakeWord` processes 16 kHz audio in roughly 80 ms frames and is useful as a wake-word gate. Its code is Apache-2.0, but its included pretrained models are CC BY-NC-SA-4.0; check the exact model license before redistribution [S29]. sherpa-onnx also provides KWS integration.

A practical scoring pipeline is:

`XVF3800 AEC/beam + DoA -> optional one denoiser -> VAD/KWS -> enrolled-speaker verification or diarization -> ASR`.

Use DoA and frontal face/gaze as additional addressee evidence, not as a hard identity check. Require a wake word plus a direction/gaze prior, then verify the enrolled speaker when available. Evaluate false accepts from background children separately from false rejects of the intended speaker. No component here is a drop-in GPT-4o-style “voice lock.”

## 4. True streaming STT and turn-around latency

A model's 80 ms chunk setting is not an end-to-end endpoint latency guarantee. Measure first partial, final partial, VAD/endpoint delay, and inference time separately. **No engine below is verified to provide <200 ms endpoint latency on this laptop.**

| Engine | Streaming evidence and publisher numbers | Hardware/license and local fit |
|---|---|---|
| **Nemotron 3.5 ASR Streaming 0.6B** | W: 600M multilingual cache-aware FastConformer-RNNT; 40 language-locales; selectable 80/160/320/560/1120 ms chunks. NeMo-Speech.cpp provides local HTTP batch transcription and realtime WebSocket `/v1/audio/transcriptions/realtime`; use the socket for partials, with the model loaded once [S30, S31] | OpenMDW-1.1; NeMo 26.06 lists NVIDIA GPU microarchitectures. No discrete GPU here, so not the first local-CPU choice. A CPU/GGUF route is unbenchmarked. |
| **Moonshine** | V: `create_stream()`, `add_audio()`, and line started/updated/text-changed/completed events exist. Default update interval is 0.5 s and is configurable [S28] | Installed native package is `moonshine-voice 0.1.6`; MIT by default, with legacy non-streaming non-English exceptions. Benchmark tiny streaming on CPU; 500 ms default is not a <200 ms promise. |
| **sherpa-onnx Zipformer / Parakeet TDT** | W: online Zipformer supports incremental decoding and WebSocket server/client. The Python microphone example reads 100 ms blocks with `provider="cpu"` [S25, S32] | Apache-2.0 runtime, x86_64 CPU support. Parakeet TDT CTC “simulate streaming” uses VAD plus offline segment recognition; it is not the same as native partial streaming. Check each model license. |
| **Voxtral Mini 4B Realtime 2602** | W: native causal streaming, configurable 80 ms–1.2 s delays (plus 2.4 s); model card recommends vLLM WebSockets [S33] | Apache-2.0. Model card says a single GPU with at least 16 GB for its BF16 vLLM deployment; not suitable as the first choice on this CPU-only laptop. |
| **Kyutai STT / DSM** | W: `stt-1b-en_fr` is about 1B with 0.5 s delay and semantic VAD; `stt-2.6b-en` is about 2.6B with 2.5 s delay. PyTorch, MLX, and Rust WebSocket server implementations exist [S34] | Publisher's L40S results are GPU-specific. Model weights/licenses must be checked separately; not a CPU-first recommendation. |
| **Faster-Whisper + SimulStreaming** | Faster-whisper is MIT CTranslate2 with CPU int8 and GPU options, but ordinary `transcribe()` is not true streaming. SimulStreaming is a separate PyTorch Whisper stack with partial JSONL output [S35, S36] | SimulStreaming docs recommend at least 10 GB VRAM for large-v3 and say CPU is too slow for real time. It is not a drop-in Faster-Whisper streaming mode. |

For the next benchmark, use the same synthetic 16 kHz mono input and record first-partial p50/p95, endpoint p50/p95, real-time factor, WER, CPU/RSS, and dropouts. Start with Moonshine tiny streaming and a small sherpa-onnx Zipformer int8 model. Keep Nemotron, Voxtral, Kyutai, Sortformer, and Multitalker as GPU-later candidates rather than assuming they will fit this laptop.

## 5. Experiment scorecard for the next wave

Use the same short synthetic utterances and a fixed CPU thread budget for every run. Do not use private speech or camera material in the repository.

| Experiment | Measurements | Pass criterion / decision |
|---|---|---|
| Motion target shaping (software only first) | Commanded versus present antenna/head trajectory, peak-to-peak motion, oscillation frequency, settling error | Choose the smallest offset/rate/hysteresis that removes visible hunting in a later bounded test. |
| Audio bring-up | Selected node identity, state transitions, xruns, capture/playback glitch count, AEC convergence, DoA angle error | No wrong-source fallback, no wedge after one reconnect, stable 16 kHz capture. |
| Streaming ASR bake-off | First partial and endpoint p50/p95, RTF, WER, CPU/RSS, dropped chunks | Prefer the lowest endpoint latency that retains acceptable WER; <200 ms is a target to measure, not an assumption. |
| Speaker/addressee test | Enrollment false accept/reject, background-speaker intrusion, wake-word misses, DoA/gaze agreement | Lock only with sufficient margin; otherwise remain in addressee-prior mode. |
| Front-end A/B | Echo residual, WER, musical noise, added latency, CPU cost | Keep hardware AEC plus at most one software enhancement unless measurements justify more. |

### Benchmark protocol

1. Pin the SDK, runtime, model revision, quantization, and CPU thread count in the experiment notes.
2. Generate synthetic 16 kHz mono PCM in memory; do not create a repository audio fixture.
3. Warm up the model before timing so model loading is not charged to the first turn.
4. Feed the same 100 ms capture blocks to every engine and preserve their arrival timestamps.
5. Record when the first non-empty partial appears, when text changes, and when the final segment is emitted.
6. Measure endpointing separately with a fixed VAD/silence policy; do not hide it inside ASR RTF.
7. Repeat each condition at least 20 times and report median and p95, not only a best-case run.
8. Record CPU utilization, RSS, dropped audio blocks, and whether inference runs on the capture thread.
9. Test clean speech, background speech, and robot playback echo as separate conditions.
10. Compare WER and false-turn rate alongside latency; a fast but unstable recognizer is not an improvement.
11. Keep model weights and any generated transcripts outside the committed report and repository.
12. Re-run the winning configuration after any PipeWire, VAD, or endpointing change.

### Non-goals and safety

- No physical motor test is authorized by this research task.
- No claim is made that the SDK exposes four raw microphone streams.
- No publisher latency number is treated as a local benchmark.
- No enrolled-speaker lock is enabled without consent and validation.
- No dependency, credential, endpoint, or repository configuration is changed here.

## Sources

### Motion and SDK

- **S1:** Pollen Robotics troubleshooting FAQ — https://huggingface.co/docs/reachy_mini/troubleshooting
- **S2:** Antenna rest-offset PR #952 — https://github.com/pollen-robotics/reachy_mini/pull/952
- **S3:** Single-unit antenna gain/PWM report #1656 — https://github.com/pollen-robotics/reachy_mini/issues/1656
- **S4:** XL330 control table and PID gain scale — https://emanual.robotis.com/docs/en/dxl/x/xl330-m077/
- **S5:** Current conversation-app motion source — https://github.com/pollen-robotics/reachy_mini_conversation_app/blob/main/src/reachy_mini_conversation_app/moves.py
- **S6:** Slow-breathing report #224 — https://github.com/pollen-robotics/reachy_mini_conversation_app/issues/224
- **S7:** Installed SDK source tree, version 1.16.0 — https://github.com/pollen-robotics/reachy_mini/tree/v1.16.0/src/reachy_mini
- **S8:** Local GStreamer audio backend — https://github.com/pollen-robotics/reachy_mini/blob/v1.16.0/src/reachy_mini/media/audio_gstreamer.py
- **S9:** ReSpeaker DoA wrapper — https://github.com/pollen-robotics/reachy_mini/blob/v1.16.0/src/reachy_mini/media/audio_doa.py
- **S10:** XVF3800 USB control parameters — https://github.com/pollen-robotics/reachy_mini/blob/v1.16.0/src/reachy_mini/media/audio_control_utils.py
- **S11:** Daemon media server and AEC fallback — https://github.com/pollen-robotics/reachy_mini/blob/v1.16.0/src/reachy_mini/media/media_server.py

### Audio hardware and PipeWire

- **S12:** XVF3800 four-microphone overview — https://www.xmos.com/documentation/XM-014888-PC/html/modules/fwk_xvf/doc/datasheet/02_overview.html
- **S13:** XVF3800 audio pipeline — https://www.xmos.com/documentation/XM-014888-PC/html/modules/fwk_xvf/doc/datasheet/03_audio_pipeline.html
- **S14:** GStreamer `pulsesrc` implementation — https://github.com/GStreamer/gst-plugins-good/blob/master/ext/pulse/pulsesrc.c
- **S15:** PipeWire `pipewiresrc` connection issue #3884 — https://gitlab.freedesktop.org/pipewire/pipewire/-/issues/3884
- **S16:** Explicit audio-device selection PR #1243 — https://github.com/pollen-robotics/reachy_mini/pull/1243

### Speech enhancement, speaker, and KWS

- **S17:** RNNoise README — https://github.com/xiph/rnnoise/blob/master/README
- **S18:** RNNoise BSD license — https://github.com/xiph/rnnoise/blob/master/COPYING
- **S19:** DeepFilterNet README, LADSPA/PipeWire notes, and licenses — https://github.com/Rikorose/DeepFilterNet and https://github.com/Rikorose/DeepFilterNet/blob/main/ladspa/README.md and https://github.com/Rikorose/DeepFilterNet/blob/main/LICENSE-MIT
- **S20:** SpeexDSP license — https://github.com/xiph/speexdsp/blob/master/COPYING
- **S21:** WebRTC Audio Processing Module and license — https://webrtc.googlesource.com/src/+/refs/heads/main/modules/audio_processing/g3doc/audio_processing_module.md and https://webrtc.googlesource.com/src/+/refs/heads/main/LICENSE
- **S22:** GStreamer bad-plugins LGPL text — https://github.com/GStreamer/gst-plugins-bad/blob/master/COPYING
- **S23:** WeSpeaker README and pretrained-model licenses — https://github.com/wenet-e2e/wespeaker and https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md
- **S24:** 3D-Speaker toolkit and ONNX Runtime — https://github.com/modelscope/3D-Speaker and https://github.com/modelscope/3D-Speaker/tree/main/runtime/onnxruntime
- **S25:** sherpa-onnx capabilities and license — https://github.com/k2-fsa/sherpa-onnx
- **S26:** Streaming Sortformer model card — https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1
- **S27:** Multitalker Parakeet Streaming model card — https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1
- **S28:** Moonshine project and package metadata — https://github.com/moonshine-ai/moonshine
- **S29:** openWakeWord streaming API and model licensing — https://github.com/dscripka/openWakeWord

### Streaming ASR

- **S30:** Nemotron 3.5 ASR Streaming model card — https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b
- **S31:** NeMo-Speech.cpp HTTP/WebSocket server documentation — https://github.com/NVIDIA/NeMo-Speech.cpp/blob/main/docs/server.md
- **S32:** sherpa streaming ASR and microphone/Parakeet examples — https://k2-fsa.github.io/sherpa/python/streaming_asr/index.html and https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/speech-recognition-from-microphone.py and https://github.com/k2-fsa/sherpa-onnx/blob/master/cxx-api-examples/parakeet-tdt-simulate-streaming-microphone-cxx-api.cc
- **S33:** Voxtral Mini 4B Realtime model card — https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602
- **S34:** Kyutai delayed-streams STT implementations — https://github.com/kyutai-labs/delayed-streams-modeling
- **S35:** Faster-whisper README and license — https://github.com/SYSTRAN/faster-whisper and https://github.com/SYSTRAN/faster-whisper/blob/master/LICENSE
- **S36:** SimulStreaming README — https://github.com/ufal/SimulStreaming

## Prioritized Top-5 Engineering Action Plan

1. **Stabilize audio ownership and device selection first.** Use one PipeWire media owner, explicit source/sink nodes, and the SDK's software-AEC fallback only when the hardware path is absent. Prove capture/playback and one bounded reconnect before adding DSP.
2. **Benchmark true streaming ASR on CPU.** Compare Moonshine tiny streaming against a small sherpa-onnx Zipformer int8 model using identical audio. Optimize first-partial and endpoint p95 separately; do not select a model from its chunk-size claim alone.
3. **Reduce motion hunting without a blind PID sweep.** Keep the ±10° antenna rest offset, listening freeze, interpolation, and slow settling. Try software target hysteresis and a pitch-nod breathing alternative; request a separate bounded-motion brief before any motor or PID test.
4. **Build addressee prior before identity lock.** Combine XVF3800 AEC/beam/DoA, wake-word/KWS, and optional frontal gaze. Add enrolled-speaker verification only with consent and a measured threshold; defer Sortformer/Multitalker until the simpler pipeline is reliable.
5. **A/B one front end at a time and record the result.** Compare hardware AEC alone, WebRTC APM, RNNoise, and DeepFilterNet for echo, WER, artifacts, latency, and CPU. Check code and model licenses, keep raw audio in ignored scratch storage, and promote only measured improvements.
