# Natural addressee detection and living-room TV rejection

## Scope and evidence

This is a design research note, not a hardware benchmark report. The intended deployment is a tabletop Reachy Mini on a CPU-only Intel Core Ultra 7 165H laptop, with local or OpenAI-compatible ASR, TTS, and chat LLM services. No motors were moved, no audio or camera frames were captured for this note, and no performance numbers below are claimed as local measurements.

The two observed failure modes are accepted as field reports from the brief: exact/wake-word matching was brittle when ASR split a name, while fully open mic mode allowed a long TV podcast to enter the main dialogue context. The 500+ word figure is an observation to reproduce, not a benchmark result.

**Evidence labels:** **V** = verified in repository source; **W** = documented by a public project; **T** = target or engineering estimate that still needs measurement. All latency and CPU figures are budgets unless explicitly labelled otherwise. ASR/VAD endpointing will usually dominate the end-to-end turn latency.

## 1. Problem Statement & Failure Modes Observed

A useful addressee gate must answer a different question from ASR or VAD: **which final speech segment, if any, should become a user turn for the robot?** VAD detects speech energy; it does not establish intent or identity. Open mic therefore transcribes everything, including a TV. A rigid wake-word list avoids that but misses natural phrasing and ASR variants such as a name split across words.

The desired behavior is soft, evidence-based addressing:

- A casual phrase such as “Hey robot, check out this” should work without an exact alias.
- A contextual follow-up after an accepted turn should remain possible when the person is still frontally engaged.
- A TV podcast, radio, or side conversation should not repeatedly create main-LLM turns merely because it contains speech.
- A TV mentioning the robot, a family member talking to another person, or a guest addressing the robot must not be handled by one brittle rule.

No single signal is sufficient. The design should fuse **direction, frontal presence, recent engagement, acoustic shape, and optionally speaker identity**, then use a small semantic classifier as one vote. “Ignore” must mean *do not add this segment to the main user history*, not merely *do not speak now*.

## 2. Candidate Signal Layers (Concrete Tradeoffs & CPU/Hardware Cost on Reachy Mini)

### Layer A — Inline Semantic `[IGNORE]` Gate (zero-reasoning chat LLM)

Run a separate, short-lived classification request on each **final** ASR segment, never on every interim partial. Give it a bounded transcript excerpt and a compact cue such as:

```text
[room: frontal=yes/no, looking=yes/no, engaged_secs_ago=N]
```

The prompt asks for exactly one sentinel, `[IGNORE]` or `[RESPOND]`, with no chain-of-thought or generated explanation. A small Qwen4 chat model can distinguish an explicitly directed request (“Hey robot, check out X”) and a short follow-up supported by recent engagement/frontal cues from a podcast monologue or conversation between other people. This is semantic disambiguation, not a wake-word match and not a reasoning-model workload.

**Context safety is mandatory.** The classifier must use its own ephemeral request/context, not the main `LLMContext`. On `[IGNORE]`, discard the classifier request and do not emit the segment as an `LLMTextFrame`; retain only a timestamp/counter if needed. If a pipeline has already appended the segment, remove that exact message or rebuild the context from accepted user/assistant history—dropping later frames alone leaves the TV words in memory and in future prompts. Do not prune accepted context indiscriminately. Interim ASR text should be replaced, never accumulated.

**Tradeoffs:** one classification adds latency and can be as expensive as the main LLM if poorly sized. Semantic labels can be fooled by a TV saying “hey robot,” and a classifier should not override strong contradictory evidence. Use explicit address or strong gaze/frontal evidence as an override for uncertain labels; fail closed for unattended background speech, but do not reject a clearly addressed user merely because a label is uncertain.

### Layer B — Lightweight USB Camera Frontal Face/Gaze (`/dev/video2`)

**V:** the current local pattern uses `reachy-mini-daemon --no-media` for motors while a native PipeWire adapter supplies audio (`bot/main.py`). That disables the daemon media pipeline, so the daemon-backed face-target/gaze provider cannot be expected to produce readings. It does **not** require disabling the independent USB camera.

Open `/dev/video2` directly through V4L2 and use OpenCV Haar cascade or YuNet on CPU at **3–5 Hz**, with no GStreamer pipeline. At 3 Hz, updates are about 333 ms apart; smooth detections with hysteresis so a missed frame does not flap the gate. Haar is cheap but a bounding box alone is weak evidence. YuNet landmarks can support a coarse head-orientation/frontal-face proxy; call the result `looking_at_robot` only as a proxy, not proof of eye gaze.

This restores a camera-derived `looking_at_robot` signal while the daemon has `--no-media`. The design target is roughly **1–2% CPU (T)** at a small downscaled frame size on the stated CPU; measure actual inference time, frame drops, and thermal behavior. Frames remain in RAM and are never written to disk or logged. No face images, embeddings, or raw video belong in the repository. Camera use should still be consent-based and opt-in.

### Layer C — XVF3800 4-Mic Spatial DoA & TV Azimuth Nulling

**V/W:** the Reachy SDK exposes an `AudioDoA` USB control reading; the XVF3800 provides four-microphone AEC, beamforming, and direction-of-arrival processing. Use the existing processed audio and DoA interface rather than assuming access to four raw microphone channels. The repository convention is 0 radians left, π/2 forward, and π right.

Define a frontal cone around forward, initially **±45°–60°**, with angular smoothing and a `speech_detected` qualification. A side bearing can reject a transcript without asking the LLM to classify it. This is much cheaper than another neural model: host CPU is expected to be negligible (T), while USB/control latency and beam settling must be measured (roughly 10–100 ms budget, T).

An optional **TV azimuth mask** can suppress or down-weight a fixed bearing where the television reliably sits relative to the desk. Calibrate that bearing for the actual room; never hardcode a universal angle. Treat the mask as a soft prior, not a hard mute: the user may sit near the TV, the TV may move, and reverberation or multiple sources can produce unstable DoA. A TV and a person at the same bearing remain indistinguishable to this layer.

### Layer D — Lightweight CPU Speaker Verification / Owner Enrollment

WeSpeaker ONNX can run ECAPA-TDNN or CAM++-style speaker embeddings on CPU. With consenting household enrollment of roughly **20–30 s of clean audio per person**, compare a new utterance embedding with enrolled templates using a calibrated similarity threshold. The desired labels are `speaker=owner`, `speaker=guest`, and `speaker=unknown`; an unknown TV host, podcast, or radio voice should score low (T).

**5–15 ms per embedding/verification operation (T)** is a reasonable CPU budget to test after warm-up, not a guaranteed end-to-end latency. Include VAD segmentation, resampling, model loading, and thresholding in the benchmark. Speaker verification can let an enrolled person talk freely without a wake word, but it cannot prove that the voice is live: a television can play an enrolled person's voice.

Privacy and ergonomics matter. Keep only protected embeddings if possible, delete enrollment audio after consent, and never commit voice templates or recordings. Enroll multiple household members only with their agreement. Guests and children may legitimately address the robot, so `unknown` must **not** automatically mean ignore; use it as one weak vote alongside gaze, DoA, and semantics, or require explicit opt-in enrollment for a voice lock.

### Layer E — Acoustic/Proximity & Turn-Shape Heuristics

Cheap features can provide a prior without identity storage: direct-to-reverberant SNR/ratio, far-field RMS floor, speech duty cycle, pause pattern, and changes in speaker activity. A nearer directed speaker often has a stronger direct component and a conversational pause structure; a distant TV can have a steadier far-field level, rapid cadence, and multiple speakers. These are correlations, not laws—children, guests, quiet TVs, and moving people break them.

Compute features from the existing 16 kHz mono stream at roughly 10–20 Hz. The expected host cost is below 1–2% CPU (T), with a short analysis window adding tens of milliseconds. Use these features to adjust confidence or request a semantic/gaze check, never as a sole hard rejection rule. Aggregate features may be retained briefly for diagnostics; raw audio and transcripts should not be persisted.

## 3. Comparison Matrix

The numbers are **design targets, not measurements on this laptop**. “Rejection” means rejection of TV/podcast turns before they reach the main dialogue history.

| Layer | Latency (ms) | CPU cost on Core Ultra 7 165H | TV/podcast rejection strength | False-reject risk on natural speech (“hey robot...”) | Privacy/storage footprint | Implementation effort | License notes |
|---|---:|---|---|---|---|---|---|
| A: inline `[IGNORE]` semantic gate | ~50–300 after final ASR (T) | Low for a small chat model; can be high if sharing a busy LLM (T) | Strong with room cues; weak if TV imitates addressing | Medium: follow-ups and unusual phrasing need overrides | Transcript exists transiently in classifier; ignored text must never enter main context | Medium: prompt schema, strict parser, context pruning | Existing chat LLM and its terms; no new model required |
| B: V4L2 + Haar/YuNet gaze proxy | 3 Hz = ~333 update interval; inference separately measured (T) | Target ~1–2% at downscaled resolution (T) | Medium: helps when TV has no frontal person; not identity proof | High if user looks away, is occluded, or is a child | RAM-only frames; no image/video retention | Low–medium: direct V4L2 worker and smoothing | OpenCV is Apache-2.0; verify each Haar/YuNet model's terms |
| C: XVF3800 DoA / TV mask | ~10–100 control/beam budget (T) | Near-zero host CPU beyond USB reads (T) | Strong for side TV; weak for co-located/reverberant sources | Medium: side-facing user or DoA error can reject | No new storage; processed audio only | Low if SDK DoA is available | XMOS/ReSpeaker SDK and hardware terms; no new Python dependency |
| D: ECAPA/CAM++ speaker verification | ~5–15 inference target (T), plus turn segmentation | Low–moderate on CPU; benchmark model and thread count (T) | Strong for unknown TV voices; fails for enrolled voice played on TV | High for guests, noise, or short utterances unless unknown is allowed | Sensitive embeddings; prefer no raw audio retention | Medium: consent, enrollment, thresholds, multi-person policy | WeSpeaker code is Apache-2.0; pretrained weights/data have separate terms |
| E: acoustic/proximity/turn shape | ~20–100 feature window (T) | Target <1–2% at 10–20 Hz (T) | Weak–medium; useful as a prior | High if used alone | Aggregate features only; no raw audio needed | Low | No new model license; existing audio runtime terms |
| Fused Stage 1 policy | Adds the slowest required vote; measure end-to-end | Sum of active layers; keep optional workers throttled | Highest of the single layers, but still not foolproof | Must be tuned for explicit address and follow-ups | No ignored-turn accumulation in main context | Medium | Combine component licenses; no private data in fixtures |

Public documentation for implementation checks: [OpenCV YuNet comparison](https://opencv.org/blog/opencv-face-detection-cascade-classifier-vs-yunet/), [XMOS XVF3800 audio pipeline](https://www.xmos.com/documentation/XM-014888-PC/html/modules/fwk_xvf/doc/datasheet/03_audio_pipeline.html), and [WeSpeaker ONNX runtime](https://wenet-e2e.github.io/wespeaker/runtime.html).

## 4. Recommended 2-Stage Architecture for Reachy Mini

### Stage 1 — zero new models/deps, shippable now*

Use the existing Pipecat turn-taking stack for VAD/Smart Turn/Duplex Turn; do not confuse turn detection with addressee detection. Build the addressee gate around this flow:

1. Keep native PipeWire audio and the XVF3800 AEC/DoA front end. Read frontal DoA with the existing SDK interface and timestamp the reading.
2. Run the direct V4L2/OpenCV camera worker at **3 Hz** on `/dev/video2`, producing only `frontal`, `looking`, and a timestamp. Keep frames in RAM and never persist them.
3. For each final ASR segment, fuse direction, frontal presence, recent engagement, and acoustic shape. Do **not** require a wake-word string. An explicit natural address or strong frontal/recent-engagement evidence can pass without a semantic request; ambiguous background speech goes to the inline classifier.
4. Use a separate zero-reasoning chat-LLM request with the compact room cues and a strict `[IGNORE]`/`[RESPOND]` output contract. Only accepted segments become main-LLM user turns. Ignored segments never enter `LLMContext`; if context insertion already occurred, prune exactly those messages or rebuild from accepted history.
5. Make unavailable camera/DoA inputs explicit rather than inventing `looking=yes`. Log only aggregate decisions and timings, never images or private transcripts.

\* **Dependency caveat:** “zero new models/deps” assumes OpenCV and the chat runtime are already provisioned. The repository manifest currently declares ONNX Runtime but not OpenCV, so a fresh environment needs an approved OpenCV provisioning step; this document does not silently add a dependency. No new ML model or external service is required.

The result is a natural-address mode with a hard context boundary: background speech may still be heard and transcribed temporarily, but it cannot accumulate in the robot's dialogue history.

### Stage 2 — living-room / conference hill-climb

Add **optional** CPU ONNX speaker verification and a calibrated TV azimuth mask:

- Enroll consenting household voices with short, clean samples; emit `speaker=owner|guest|unknown` only after a sufficient speech segment. Unknown is not an automatic rejection, especially for guests and children.
- Use the TV bearing as a soft acoustic/addressee prior, with recalibration when furniture or the robot moves. Never hard-mute a person solely because of bearing.
- Evaluate offline with `bot/evals/noisy_room_eval.py`, extending its scenario coverage to **TV podcast**, **family chatter/children**, and **casual robot address** (including a contextual follow-up). Add a TV mentioning the robot and a guest addressing the robot as adversarial cases.
- Keep private TV/room recordings and transcripts outside the public repository. Use synthetic fixtures for committed regression tests and consented, ignored scratch storage for real-room validation.

Promote Stage 2 only after an ablation shows that speaker verification and the TV mask improve TV rejection without unacceptable false rejects. Otherwise retain Stage 1.

## 5. Honest Limitations & Measurement Plan

### Already established vs. not measured

- **Source-verified (V):** the repository has open/wake-or-gaze/conference attention modes and drops rejected transcript frames; the local `no-media` launch pattern disables daemon media while native PipeWire audio remains available; DoA is exposed through the Reachy SDK. These are code facts, not latency results.
- **Field observations, not a formal measurement:** rigid name matching missed ASR variants, and open mic allowed a long TV podcast into the main context. Reproduce both with logged counts.
- **Not yet measured:** camera inference time and CPU at 3–5 Hz, DoA accuracy/settling, semantic-gate latency, speaker-verification FAR/FRR and CPU, acoustic-heuristic separability, and end-to-end p50/p95 latency. The ~1–2% camera CPU and ~5–15 ms speaker-inference figures above are targets only.

### Required real-room benchmark before changing defaults

Use consented TV/podcast audio, family chatter, and casual robot-address recordings in the actual room, with TV on/off and at multiple volumes and speaker positions. Keep raw recordings outside the repository. Run each layer alone and then the fused policy, using identical audio and a fixed CPU thread budget.

| Scenario | Required measurements |
|---|---|
| TV podcast while nobody addresses the robot | False-accept turns, ignored words/context tokens, p50/p95 decision latency, CPU |
| Family chatter, children, and multiple speakers | False accepts, false rejects, DoA/gaze disagreement, unknown-speaker behavior |
| “Hey robot” and other natural addressing | Explicit-address recall, false-reject rate, semantic overrides |
| Contextual follow-up with continued frontal engagement | Follow-up recall and engagement-window expiry behavior |
| Enrolled voice played through the TV | Playback false accept; speaker verification alone must not pass this test |

Record ASR WER separately from addressee decisions so an ASR error is not mislabeled as a gate error. Measure first-partial, final-ASR, gate-decision, and response-start timestamps independently. Track main-context size after every ignored turn to prove pruning works. Do not promote defaults until the chosen thresholds have margin on repeated runs.

### Limitations to keep visible

Frontal face detection is not eye gaze; DoA is not identity; speaker verification cannot distinguish a live enrolled speaker from playback; a semantic model can be fooled; and acoustic turn-shape cues are probabilistic. This design prevents **context flooding**, not all background audio capture or temporary ASR processing. If privacy requires avoiding TV transcription entirely, validate a conservative acoustic gate before ASR as a separate experiment.

