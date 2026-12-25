# Reachy Mini Personal Assistant — Local-First Voice Stack

A natural-conversation voice assistant for the [Reachy Mini](https://www.pollen-robotics.com/) robot, built on a modern **Pipecat 1.x** modular pipeline with local or OpenAI-compatible ASR / TTS / LLM endpoints, natural turn-taking (Euphon VAD-R, Smart Turn, DuplexTurn), and non-blocking background tools. Everything runs locally when you point it at a local endpoint; no cloud vendor is required.

## Quickstart (zero keys, zero robot)

```bash
make sync          # install bot dependencies with uv
make run-mock      # mock STT/TTS/LLM + mock robot, browser audio
```

Then open **http://127.0.0.1:7860/client/** in a browser and talk to the bot. The `mock` profile uses no network and no hardware.

## Local / OpenAI-compatible Endpoint Setup

1. Copy the template and edit it:

   ```bash
   cp .env.example .env
   ```

2. Set your endpoint and key in `.env`:

   ```ini
   OPENAI_BASE_URL=http://localhost:8000/v1
   OPENAI_API_KEY=your-api-key-here
   ```

   Any OpenAI-compatible server works (e.g. a local vLLM / TGI / custom inference box). Override individual providers with `BOT_STT_*`, `BOT_TTS_*`, `BOT_LLM_MODEL`, and `BOT_TURN_DETECTOR` as needed.

3. Run the assistant:

   ```bash
   make run-fast       # default local stack (Euphon turn-taking)
   # or
   make run-euphon     # explicit Euphon VAD-R base for A/B testing
   ```

`.env` is git-ignored; never commit keys.

## Named Profiles

Profiles live in `bot/profiles/*.yaml` and select the audio stack, turn detector, and robot mode:

| Profile       | Turn detector  | Audio / LLM                          | Robot mode | Use |
|---------------|----------------|--------------------------------------|------------|-----|
| `mock`        | Silero VAD     | Fully mocked, no network/keys        | mock       | Quickstart & CI |
| `local_fast`  | Euphon (int8)  | OpenAI-compatible ASR/TTS/LLM        | mock       | Default local run |
| `euphon`      | Euphon VAD-R   | Same as `local_fast`                 | mock       | Explicit turn-taking baseline |
| `smart_turn`  | Smart Turn     | Same as `local_fast`                 | mock       | A/B comparison |
| `duplexturn`  | DuplexTurn Nano| Same as `local_fast`                 | mock       | Full-duplex experimentation |
| `robot`       | Euphon         | Same as `local_fast`                 | **real hardware** | Reachy Mini mic/speaker + bounded motion |

Run any profile with `make run-<name>` where available, or directly:
`cd bot && uv run --env-file ../.env python main.py --profile <name> -t webrtc --host 127.0.0.1 --port 7860`.

## Whisker Live Pipeline Debugging

The bot can stream live pipeline telemetry to [Whisker](https://github.com/pipecat-ai/whisker) (frames, audio levels, turn detection decisions):

```bash
make run-whisker    # ENABLE_WHISKER=1, listens on ws://127.0.0.1:9090
```

Then link your local Whisker UI (default dev server at `http://localhost:5173`) to `ws://127.0.0.1:9090`. Configure the port with `WHISKER_PORT` in `.env`.

## Reachy Mini Hardware & Simulation

Reachy Mini connects over USB (`/dev/ttyACM0`, cameras, PipeWire audio).

- **Diagnose first** (read-only, stdlib-only, safe before `uv sync`):

  ```bash
  make probe-reachy
  ```

- **Start the Reachy Mini daemon** in another terminal, depending on what you want:

  ```bash
  cd bot
  uv run -m reachy_mini.daemon.app.main            # real hardware
  uv run -m reachy_mini.daemon.app.main --sim      # physics simulation
  uv run -m reachy_mini.daemon.app.main --mockup-sim  # mockup simulation
  ```

  Add `--no-media` when you plan to use browser audio instead of the robot's mic/speaker; use the default media backend when running with `--reachy-audio`.

- **Run the assistant on the robot** (robot mic + speaker, bounded motion only):

  ```bash
  make run-robot    # profile robot --reachy-audio
  ```

  Robot motions are deliberately bounded/safe; the bot will not perform unbounded physical actions.

## Testing & Diagnostics

```bash
make test               # unit tests (bot/tests/test_*.py)
make probe-endpoints    # probe an OpenAI-compatible STT/TTS/LLM endpoint
```

`make test` runs the committed unittest suite; `probe_endpoints.py` never prints or persists credentials.

## Upstream Baseline & Attribution

This fork rebuilds the assistant on the local-first Pipecat stack above. The original demo is preserved:

- The **`main` branch** keeps the upstream `brevdev/reachy-personal-assistant` NVIDIA / Brev CES demo (NeMo Agent Toolkit + Nemotron models + ElevenLabs), including its tutorial video (`ces_tutorial.mp4`) and architecture docs.
- To roll back to the original demo at any time: `git checkout main`.
- Upstream project: [brevdev/reachy-personal-assistant](https://github.com/brevdev/reachy-personal-assistant); license notices in `LICENSE` and source headers are preserved.
