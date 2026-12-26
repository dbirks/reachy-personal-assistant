# Natural Embodied Gaze, Base Swiveling, and Room Scanning on Reachy Mini

## Scope and evidence

This is a design audit of the installed `reachy_mini` **1.16.0** Python package and this repository's `bot/services/moves.py`. **V** means source-verified; **P** means public research/design guidance; **T** means a conservative target requiring simulation and then a bounded hardware test. No motors were moved, no camera/audio was captured, and no private data is included. The only dynamic check was offline inverse kinematics (IK), with torque and hardware I/O untouched.

The design goal is a slow, socially legible head/base motion system—not a face tracker that chases every pixel. Vision runs at a few Hz, while one motion owner blends all commands at 50 Hz.

## 1. Installed Reachy Mini 1.16.0 Capabilities & Exact Mechanics

### 1.1 `set_automatic_body_yaw`

- **V:** the client method only sends `SetAutomaticBodyYawCmd`; the daemon changes the kinematics engine's `automatic_body_yaw` flag. It does **not** start a base-tracking controller or move the base by itself.
- **V:** despite a stale constructor docstring saying the default is false, the actual `ReachyMini.__init__` signature is `automatic_body_yaw=True`, and construction sends that setting to the daemon.
- **V (default analytical IK):** when enabled, `inverse_kinematics_safe` may choose the body joint, with `max_relative_yaw=65°` and `max_body_yaw=160°`. When disabled, IK uses the supplied body yaw directly and does not modify it.
- **V: offline probe, body command 0°:** with automatic yaw disabled, requested head yaw 80° produced body 0°; with it enabled, the solver produced body +15° and head-minus-body relative yaw 65°. At requested head yaw 120°, it produced body +55° and relative yaw 65°.
- **Consequence:** `body_yaw=0` is not an authoritative physical-base hold while safe automatic IK is enabled; the solver can command another physical base angle. For explicit two-tier head/base coordination, disable automatic yaw and enforce our own limits. It can instead remain a separate safety backstop, but then feedback must be used to understand the solver's hidden base corrections.
- **V (engine caveat):** the installed Placo constructor and `set_automatic_body_yaw` use opposite soft-constraint weight branches. Validate that engine separately rather than assuming identical behavior to analytical IK.

There is no single Cartesian head-yaw/pitch limit exposed by these APIs. The analytical limits above concern **relative yaw and body yaw**, not pitch. Stewart motor tick limits in `hardware_config.yaml` are joint limits, not a portable degree-valued pitch specification. Offline analytical probes at +60° pitch returned NaNs; the daemon treats NaN IK as unachievable. Therefore pitch needs an application-level conservative bound and simulation/IK validation, not an invented “exact SDK pitch limit.”

### 1.2 `look_at_image` and `look_at_world`

- **V:** `look_at_image(u, v, duration, perform_movement=False)` requires an initialized, calibrated SDK camera. It undistorts the pixel, forms a camera ray, transforms it through the default head-to-camera extrinsic and current head pose, and returns an **absolute 4×4 head pose**. Pixels originate at the top left, with `u` right and `v` down.
- **V:** `perform_movement=False` computes only; it does not interpolate or send a command. With movement enabled, positive duration calls `goto_target`, while zero duration calls `set_target` and can snap. Neither look-at variant exposes a `body_yaw` argument; their movement-enabled path inherits `goto_target`'s default `body_yaw=0.0`.
- **V:** `look_at_world(x, y, z, ...)` aims the head's +X axis at a point in the neutral-head world frame (x forward, y left, z up). It returns a pure rotation pose; a near-zero target vector returns identity.
- **Design consequence:** do not call either movement-enabled method every 50 Hz tick. For app-side fusion, compute a target at vision rate and convert the desired rotation into a bounded world-frame secondary offset. A returned absolute pose must not be inserted directly as `MovementManager`'s secondary transform, which expects an offset.

### 1.3 `start_head_tracking`, `stop_head_tracking`, and `get_tracked_face`

- **V:** daemon tracking uses the SDK's YuNet/ONNX `FaceTracker`, downscaled to 320 px width and confined to one ONNX Runtime CPU thread. It selects the largest initial face, then associates the nearest nose center, rejects large jumps, and drops association after 20 misses.
- **V:** observations contain nose-centered normalized `(x, y)` in `[-1, 1]` and eye-line roll. The tracker applies a 0.02 deadzone and adaptive center smoothing (alpha 0.3, or 0.6 after large movement). `get_tracked_face()` returns the latest `FaceTarget(detected, x, y, roll, ts)` from daemon status; it does **not** return iris gaze, five landmarks, identity, or proof of mutual gaze.
- **V:** weight is clamped to `[0,1]`. Daemon IK blends the app pose toward its tracking aim with `linear_pose_interpolation(..., weight)`, then applies daemon speech offsets. Weight 1 strongly favors tracking; intermediate weights preserve more app motion. Weight 0 pauses detection and clears the aim without tearing down the tracker; stop disables and stops it.
- **V:** tracking adds a +15° pitch Euler trim to its computed aim. Aim interpolation uses alpha 0.15 per tracking step. A brief face gap holds the aim; after 2 s the target returns to the initial head pose and tracking weight fades out.
- **V: `--no-media` constraint:** that mode creates no media server, camera, audio, or media pipeline and forces daemon audio off. `enable_head_tracking` returns false/unavailable without a media server. An independent app-side V4L2 camera can still work, but Option A cannot.

## 2. Coordinated Head + Base (`body_yaw`) Kinematics

### 2.1 Two-tier “look at me” controller

Represent the desired world gaze as `G`, physical base yaw as `B`, and head-relative yaw as `H = wrap(G - B)`. Positive angles must use one documented frame convention throughout DoA, camera, FK, and commands.

1. **Head leads:** command `H_target = clamp(wrap(G - B), -H_max, H_max)`. Use a minimum-jerk/smoothstep saccade of roughly 0.25–0.45 s, or a damped rate-limited servo; never use `duration=0` for tracking.
2. **Deadzone with hysteresis:** start base follow only after `|H| > 35°` persists for about 0.25 s (`D_ON`), and stop/re-center after `|H| < 10°` for about 0.4 s (`D_OFF`). The gap prevents rapid base/head handoff oscillation. A 30–40° starting range is reasonable; 35° is the initial simulation value (**T**).
3. **Base follows:** while follow is active, slew `B` toward `G` at a bounded rate. Continue recomputing `H_target = clamp(wrap(G-B))`, so the head eases back toward its neutral relative pose as the torso catches up while world gaze stays on target. Exit when the base error is small or the target changes.
4. **Return:** after target loss, dwell briefly, then return head and base to neutral through the same limiter. Do not snap directly from a large offset to breathing’s zero body yaw.

Initial conservative limits for offline simulation are head relative yaw `H_max=50°`, base `|B|<=60°`, head slew 60–90°/s, base slew 20–30°/s, and base acceleration no more than about 60–100°/s² (**T**, not measured hardware limits). Tighten these further if IK, cable strain, or observed motion is uncomfortable. The SDK’s 65°/160° solver limits are backstops, not suggested operating points.

A practical 50 Hz update is a first-order damped target followed by slew/acceleration limiting:

```text
error = wrap(target - current)
velocity = clamp(error / tau, -max_velocity, +max_velocity)
velocity = clamp(velocity, previous_velocity - max_accel*dt,
                 previous_velocity + max_accel*dt)
current = clamp(current + velocity*dt, lower_bound, upper_bound)
```

Use `tau` around 0.12–0.20 s for the head and 0.5–0.8 s for the base (**T**). Clamp the *final fused* head pose, not merely each producer independently.

### 2.2 Composition with `BreathingMove`, `HeadWobbler`, and antennas

- **V:** `BreathingMove` produces a neutral head pose plus small pitch/Z breathing, antenna sway around `REST_ANTENNAS=(-0.1745, +0.1745)` rad, and `body_yaw=0.0`.
- **V:** `HeadWobbler` supplies speech offsets through `set_speech_offsets`. `MovementManager` adds speech and face offsets into one secondary head transform, then `combine_full_body` applies `R_final = R_offset @ R_primary` and adds translations, antennas, and body yaw.
- **V:** the manager calls one `set_target(head, antennas, body_yaw)` per approximately 20 ms tick. Antenna listening freeze/blend-back and the antenna deadband are separate and should remain intact.

Use three explicit layers rather than overloading the primary move:

1. Primary breathing/emotion pose, including its existing antenna rest/sway.
2. Bounded gaze and social-expression world offsets (yaw/pitch/roll, zero translation) from vision and turn-taking state.
3. Speech wobble from exactly one owner, added before the final combined head/yaw/pitch clamp.

Gaze contributes **zero antenna offset**; do not add `REST_ANTENNAS` a second time. Reduce or suspend gaze correction during large primary moves, and fade it smoothly rather than fighting dances/emotions. Keep listening antenna behavior unchanged.

**Current base conflict:** `_get_primary_pose` converts a missing move body yaw to `0.0`; `_get_secondary_pose` also returns body yaw `0.0`; their sum is always sent. Thus the 50 Hz manager continuously commands zero base yaw even though `BreathingMove` is only a head/antenna behavior. With automatic yaw disabled this pins the base; with it enabled safe IK may secretly choose another physical base angle. Both are incompatible with an independent app-controlled base swivel.

The future implementation must own `B` as persistent coordinator state and send the coordinated value every tick (or deliberately omit an unchanged body target). Merely returning `None` from `BreathingMove` is insufficient because the manager currently replaces it with zero. Also keep vision producers from overwriting one another: `_update_face_tracking` currently replaces face offsets from the camera worker each tick.

## 3. Audio DoA → Visual Face-Lock → Mutual-Gaze Handoff

### Stage 1 — coarse audio slew

The SDK exposes XVF3800/ReSpeaker DoA as `(angle_radians, speech_detected)`; its documented convention is 0 = left and π = right. Calibrate sign, range, wraparound, and front/back ambiguity before mapping it to head yaw. A possible conversion for the documented 0…π range is `bearing = π/2 - angle`, but this must be validated rather than assumed.

Read at about 5–10 Hz, smooth bearings with circular statistics, and require persistent speech before a large slew. Suppress self-speech using TTS/playback state, hold the last bearing through short dropouts, and optionally down-weight a calibrated TV bearing with a soft ±15–25° null zone. Do not hard-mute a person solely because of bearing. Once the head/base are near the coarse bearing, hand off to vision; DoA alone cannot establish a face or gaze direction.

### Stage 2 — visual face lock

At 3–5 Hz, detect a face in RAM-only V4L2 frames and smooth its nose/eye-midpoint center. Apply a normalized-center deadzone around 0.03–0.05, then proportional-damped yaw/pitch corrections with hard angle/rate clamps. Require a few consistent detections and hold briefly through misses; never chase single-frame jitter.

`look_at_image(..., perform_movement=False)` is useful for geometry, but its absolute returned pose must be blended into the desired app pose and converted to a bounded world offset. Recomputing from the current head pose at every vision frame can create feedback amplification, so use a fixed reference or small blend and validate convergence offline.

### Stage 3 — mutual-gaze verification (“are they looking at me?”)

All camera methods below are proxies. A frontal face is not necessarily looking at the robot; eye landmarks and iris estimates remain sensitive to pose, lighting, glasses, and occlusion. Use temporal evidence and do not label identity or intent from gaze alone.

| Option | Relative CPU / implementation cost | Useful output | Accuracy and failure tradeoff |
|---|---|---|---|
| Haar frontal-vs-profile ratio | Lowest; two cascade evaluations and no neural model | Face presence and coarse frontal/profile ratio | Low-to-medium; profile cascade and bounding boxes are weak gaze evidence. Useful only as a cheap presence gate. |
| OpenCV YuNet 5-point landmarks | Low-to-medium at 320 px, one inference thread | Eye centers, nose, face box; geometric head-yaw/frontality proxy | Medium for face/head orientation, **not eye gaze**. Cheapest useful upgrade over Haar; the installed SDK already demonstrates this model path. |
| MediaPipe FaceLandmarker + iris/head pose | Medium-to-high; larger model, more landmarks and runtime threading | Dense landmarks, iris centers, estimated head pose | Medium-to-high head-pose proxy and potentially better iris evidence; still not ground-truth mutual gaze and costlier on CPU. |
| SixDRepNet | High; neural head-pose regression, usually needs downscaling/thread budget | Estimated 3D head rotation | Useful head-pose estimate, but does not measure where the eyes point and is unattractive for the first lightweight implementation. |

No local latency, accuracy, or CPU benchmark has been performed. Measure inference ms/frame, end-to-end latency, dropped frames, and CPU at the intended resolution before choosing. Require temporal hysteresis (for example, several consistent frames over 0.5–1 s) and treat unavailable/uncertain gaze as unknown, never as “not looking.”

## 4. Natural Room Scanning & Social Gaze Dynamics

### 4.1 Organic scanning, not a lawn-mower sweep

Use a small state machine: **idle → glance → dwell → idle/search**, with interruptible targets.

- While idle, choose an occasional nearby waypoint rather than continuously sweeping. Initial targets (**T**) are head-only ±20–35° with 0.3–0.6 s smooth glances, 1.5–4 s dwells, and 3–8 s quiet pauses. Randomize direction and duration; occasionally remain still.
- After an off-axis sound, make one deliberate coarse glance toward the DoA bearing, then one or two smaller nearby search glances. Stop searching when a face is acquired or speech resumes. Do not rotate the base repeatedly in one direction.
- While conversing, scanning yields to face lock. New speech, self-speech, a primary dance/emotion, or a new DoA target interrupts the current glance smoothly from its current pose.
- Keep the search sector bounded and return toward neutral after target loss. Idle breathing can continue underneath small head-only glances, but base motion should be suspended during breathing-to-gaze handoff.

This follows the general HRI distinction between fixation, short glance, aversion, and scan, and idling/attractor-selection work that treats changing points of attention as animacy rather than continuous motion ([gaze-act taxonomy and idling discussion](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2023.1062714/full), [iCat gaze behavior](https://doi.org/10.1007/s00146-009-0198-1)).

### 4.2 Conversational gaze aversion and turn-taking

**P — Andrist et al. (2014):** gaze aversion can signal cognitive effort, regulate intimacy, and manage the conversational floor. Their human-data model placed cognitive aversions mostly before/around response planning and favored upward directions; floor-management aversions were more often sideways. Their robot study used smooth, interruptible head motions of approximately 20° vertical and 28° horizontal and found that participants perceived the aversions as intentional and the robot as more thoughtful ([HRI 2014 paper](https://graphics.cs.wisc.edu/Papers/2014/ATGM14/hri14-andrist-CameraReady.pdf), [ACM DOI](https://dl.acm.org/doi/10.1145/2559636.2559666)).

**P — Mutlu et al. (2012):** speakers look away while constructing speech, look at the addressee near a turn’s end to yield the floor, and may look away at the start of their own utterance to hold the floor ([paper](https://dl.acm.org/doi/10.1145/2070719.2070725)). Thus “always return gaze at speech onset” is not the only social pattern: use a short cognitive glance **before** speech and return at onset for responsiveness, or deliberately hold the floor with a side glance and return near the end when yielding.

For Reachy Mini, use short, bounded expressions rather than copying long human aversion durations literally:

- **Thinking/searching:** a 10–20° upward or sideways glance for roughly 0.6–1.2 s (**T**), then return to the face before speaking unless floor-holding is intended.
- **Yielding the turn:** restore mutual gaze near the end of the response, ideally with a question or evaluative turn-end cue; do not avert continuously while handing back the floor.
- **Avoiding a stare:** after roughly 3–5 s of uninterrupted mutual gaze, permit one brief natural aversion when no turn event requires eye contact. Tune this with interaction quality rather than treating a fixed gaze ratio as universally optimal. The 2023 Frontiers study found that extreme gaze-aversion ratios can reduce interaction duration and that high mutual gaze does not necessarily mean high comfort ([study](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2023.1062714/full)).

### 4.3 Listening tilt and backchannel nods

Layer these only over an established face lock and never move the base for them:

- A subtle roll tilt of about 3–5°, held for 0.5–1 s after a user phrase or at a natural pause (**T**).
- One small pitch nod of about 2–4° over 0.2–0.4 s at an ASR/turn boundary or after a clear backchannel opportunity, not on every word (**T**).
- Fade these offsets into the same final clamp as gaze and `HeadWobbler`; suppress them during large primary moves and self-speech. Backchannel timing should follow conversational phrase boundaries rather than raw audio peaks ([backchannel-learning overview](https://proceedings.mlr.press/v164/murray22a.html)).

## 5. Architecture Options & Tradeoff Matrix

| Option | Media / calibration requirement | Head + base control | Gaze evidence | Main tradeoff |
|---|---|---|---|---|
| **A: daemon `start_head_tracking` + automatic body yaw** | Requires daemon media server/camera; unavailable with `--no-media` | Daemon blends tracking aim into app pose; automatic analytical IK may choose base yaw. No explicit comfort deadzone or base slew controller | SDK YuNet nose center + roll; latest `FaceTarget`, not iris/mutual gaze | Least app code, but poor fit to the existing 50 Hz manager and explicit base coordination. Prototype only unless its behavior is isolated from the manager. |
| **B: app V4L2 OpenCV + XVF3800 DoA + `MovementManager`** | Direct camera ownership and app-supplied calibration/extrinsics; works independently of daemon `--no-media` | Full control of deadzone, slew, damping, loss recovery, and final fused pose after fixing the manager’s zero-base conflict | Haar or YuNet landmarks plus temporal proxies; DoA supplies coarse bearing | Most implementation work and CPU responsibility, but best fit for local-first operation and the required social behavior. |
| **C: hybrid V4L2 YuNet + look-at geometry + manager coordination** | YuNet can run on app V4L2 frames. **SDK `look_at_image` itself still requires an initialized SDK camera and calibration**, so pure `look_at_image_pose` or equivalent geometry is needed in no-media mode | Same explicit coordinator as B; returned absolute look-at pose must become a bounded world offset | Five-point YuNet landmarks for face lock and coarse frontality/head-yaw proxy; optional iris model later | Best reuse of SDK geometry when media/calibration is available, without daemon tracking owning the head. More moving parts than B if geometry is reimplemented. |

**Recommendation:** implement B’s coordinator first, with pure SDK geometry (`look_at_image_pose`) or a small equivalent ray calculation when daemon media is disabled. Add C’s YuNet landmarks when face lock needs better centering. Avoid A in the final stack because it combines unavailable no-media operation, daemon/app pose blending, hidden automatic base corrections, and no mutual-gaze signal. If SDK camera initialization is already available, C is a reasonable alternative to B’s custom geometry.

## 6. Concrete Implementation Roadmap & Safety Guardrails

### 6.1 Roadmap

| Phase | Work | Exit criterion |
|---|---|---|
| 0 — offline only | Implement the coordinator as a pure function of timestamps, desired gaze, current pose, and synthetic DoA/face observations. Test with no robot connection. | Angle wrapping, deadzone hysteresis, target interruption, loss recovery, breathing/wobble fusion, and all slew/limit assertions pass. |
| 1 — simulator | Run the same coordinator against the SDK simulator/mock backend with automatic body yaw explicitly disabled; log commanded and FK poses. | Finite IK over the operating grid, no unexpected base correction, no antenna excursions, and stable 50 Hz command generation. |
| 2 — sensors without motion | Validate DoA sign/range and V4L2 calibration using consented live input or synthetic fixtures; keep frames/audio in RAM. | Known synthetic bearings map correctly; face-lock error converges without oscillation; stale inputs are handled safely. |
| 3 — bounded hardware test, separately authorized | Only under an explicit motion-test brief: begin with small head-only saccades and a held base, then tiny base moves while inspecting the USB cable. | No motor errors, cable strain, snapping, or uncomfortable neck/base motion; otherwise stop and revise limits. |
| 4 — social tuning | Add gaze aversions, listening tilt/nods, and organic scanning; evaluate with consenting people using aggregate observations only. | Turn-taking feels responsive, no prolonged stare or constant sweeping, and no safety-limit violations. |

No physical motion test is authorized by this research document.

### 6.2 Safety guardrails

- **Explicit angle limits:** start with base `|body_yaw| <= 60°`, head-relative yaw `|H| <= 50°`, and a conservative application pitch bound such as −15°/+20° after IK validation (**T**). Clamp the final fused pose, including breathing, wobble, tilt, nod, and gaze. The analytical solver’s 65° relative/160° body limits are not operating targets.
- **Angular velocity and acceleration:** initial targets are head 60–90°/s and base 20–30°/s, with bounded acceleration and smooth ease-in/ease-out. At 50 Hz these correspond to at most 1.8° and 0.6° per tick respectively. Never use zero-duration look-at movements for tracking.
- **USB cable twist:** a wired Reachy Mini must never continuously spin 360°. Use shortest-path angle wrapping, tight base bounds, no repeated same-direction revolutions, and slow return toward center during quiet idling. Avoid rapid back-and-forth twisting at one extreme. There is no assumed cable-tension sensor; inspect the cable and stop if tension, resistance, heat, or motor errors appear.
- **Quiet sleep/return to center:** after a prolonged inactivity timeout (for example 60 s, **T**), fade social offsets, wait for primary moves to finish, and return head/base to neutral over 2–4 s before resuming gentle breathing. Do not abruptly disable torque or send an uncoordinated zero-base command.
- **Target-loss watchdog:** hold briefly through camera/DoA dropouts, then return through the limiter. Treat stale face status as unknown; do not keep staring at a stale normalized coordinate. On repeated IK failure, hold the last safe pose and fade gaze offsets rather than spamming unachievable targets.
- **Single motion owner:** daemon head tracking, SDK playback/goto, and the app manager must not simultaneously own the same head/base targets. Disable or isolate duplicate tracking/wobble paths and make all target changes pass through the coordinator.
- **Privacy:** camera frames, raw audio, face crops, embeddings, and transcripts remain in RAM and outside committed files. Use consent/opt-in camera behavior and log only aggregate angles, timings, and error counts.

### 6.3 Offline test checklist before any motor command

1. Sweep desired yaw/pitch/body combinations and assert finite IK, final angle bounds, antenna bounds, and maximum per-tick deltas.
2. Inject target jumps from −170° to +170° and verify wrapped error/shortest-path behavior without an unintended full revolution or out-of-range base command.
3. Test deadzone entry/exit, rapid target reversal, face loss, DoA loss, self-speech, TV-null suppression, and simultaneous breathing/wobble/tilt/nod.
4. Verify that automatic body yaw is explicitly false for the app-controlled base and that no secondary producer can overwrite another producer’s state.
5. Measure loop frequency, dropped vision frames, maximum velocity/acceleration, base reversals, cumulative cable-twist proxy, and IK failures. Only after these pass should a separately authorized bounded hardware test begin.

### Source audit index

The mechanics above were checked in the installed package’s `reachy_mini.py`, `vision/look_at.py`, `vision/face_tracking.py`, `vision/face_detector.py`, `daemon/backend/abstract.py`, `daemon/backend/robot/backend.py`, `daemon/daemon.py`, `kinematics/analytical_kinematics.py`, `kinematics/placo_kinematics.py`, `utils/interpolation.py`, and `assets/config/hardware_config.yaml`, together with repository `bot/services/moves.py` and `bot/services/wobbler.py`.
