# Caesura 1.3 expressive TTS research and architecture

## Scope and evidence

This report covers Manifestro Caesura 1.3 (`manifestro/caesura-0.6B`, Apache-2.0) for the Pipecat + Reachy Mini assistant. Evidence comes from the upstream v1.3 source/model documentation and live OpenAI-compatible `/v1/audio/speech` probes. The latency numbers below are project measurements on a roughly 15-word sentence, not universal guarantees.

## Model and output

- The model has about **620M parameters** and was pretrained on unscripted podcast/conversational audio before reading/TTS fine-tuning. Audio is represented by the **Kyutai Mimi codec**: 8 codebooks, 12.5 fps, 24 kHz mono.
- Architecture: a temporal looped transformer (width 2048), a 6-layer depth transformer (width 1024, acoustic delay 1), and a per-word pronunciation encoder. English uses ARPAbet phonemes through CMUdict plus neural G2P; Russian and Kazakh use letters.
- v1.3 was fine-tuned on acted emotional speech: KazEmoTTS, Russian emotional dialogues, and NonverbalTTS.
- Output is **24 kHz, 16-bit mono PCM** (`audio/pcm;rate=24000;channels=1`) or WAV. Preserve that format until the final device/output boundary; resample only if the sink requires it.

## Verified OpenAI-compatible API contract

Endpoint: `/v1/audio/speech`.

| Field | Verified values / behavior |
|---|---|
| `model` | `caesura-0-6b` |
| `response_format` | `pcm` or `wav`; `mp3` is rejected with HTTP 422 |
| `stream` | Boolean; **use `true` for low-latency speech** |
| `voice` | 23 built-in voices; any voice can speak any supported language |
| `lang` | `en`, `ru`, or `kk`; explicitly pass `en` to avoid short-word misdetection |
| `level` | Integer `0`, `1`, or `2`: calm, lively (default), very lively |
| `emotion` | Optional `happy`, `sad`, `angry`, `surprised`, or `fearful` |
| `strength` | CFG guidance on `level`; upstream default `3.0`; `1.0` disables guidance |
| `text_strength` | CFG guidance on text tracking; upstream default `1.5`; helps reduce dropped/misread words |
| `speed`, `seed` | Optional float / integer |

A minimal request skeleton (credentials stay in environment configuration) is:

```json
{"model":"caesura-0-6b","voice":"emma","lang":"en","level":1,"stream":true,"response_format":"pcm","input":"A natural conversational turn."}
```

### Critical latency finding

| Request mode | Observed TTFA | Behavior |
|--------------|---------------|----------|
| `stream` omitted/false | 3.76–4.87 s | Server buffers the entire utterance before byte 1 |
| `stream: true` | 0.50–0.60 s | Chunked Mimi streaming; about 8× faster TTFA and generates about 1.7× faster than real time |

### Voices

- English female: `emma` (Caesura README benchmark voice; recommended default), `grace`, `chloe`, `hannah`.
- English male: `james`, `ethan`, `daniel`, `owen` (upstream English default).
- Multilingual (en/ru/kk): `alina`, `sofia` (female); `timur`, `arman` (male).
- Russian: `anna` (F); `ivan`, `dmitry` (M).
- Kazakh: `aigerim`, `dana`, `aruzhan`, `madina`, `zhanar` (F); `nurlan`, `yerlan`, `daulet` (M).

### Liveliness levels

| `level` | Delivery | Inserted fillers / 100 words | UTMOS | WER |
|---|---|---:|---:|---:|
| 0 | Calm, clear, composed | ~0.9 | 4.27 | 0.039 |
| 1 | Lively, everyday conversation (default) | ~6.2 | 4.25 | 0.017 |
| 2 | Very lively, thinking out loud / energetic banter | ~8.7 | 4.19 | 0.023 |

## Driving emotion without theatrical artifacts

`emotion` is optional. Omitting it (`None`) lets Caesura 1.3 infer subtle prosody from the words themselves. Under the hood, `caesura/engine.py` and `caesura/text.py` implement a supplied emotion by prepending one trained control mark (`#`, `%`, `&`, `*`, or `+`) before normalized text. Use the API field rather than hand-written control marks. Steering is strongest in Kazakh, then Russian, and also influences English delivery.

Best practices and pitfalls:

- **Do not put audio/emotion tags or SSML in `input`.** Caesura has no tag parser; `[laughs]`, `[sighs]`, `*chuckles*`, and similar text may be spoken or mangled.
- **`!` becomes `.` in `clean_text()`.** Exclamation marks alone do not create excitement. Use natural wording, contractions, and comma/period clause pacing together with `level` and `emotion`.
- **Use `emotion` sparingly.** For ordinary helpful turns, leave it unset at `level=1` so delivery remains genuinely conversational rather than theatrical.
- For short backchannels such as `mm-hm`, `yeah`, and `hmm`, use `level=0, lang="en"` to avoid padding a one-word response into roughly 2.5 seconds of hesitations.

| Situation | Recommended settings |
|---|---|
| Warm, joyful, or celebratory news | `emotion="happy"`, `level=1` or `2` |
| Sympathy, bad news, apology, or soothing | `emotion="sad"` or omit it; `level=0` to avoid upbeat fillers |
| Astonishment, plot twist, or playful shock | `emotion="surprised"`, `level=2` |
| Serious factual instructions, bedtime, or sleep | Omit `emotion`; `level=0` |
| Playful frustration or dramatic storytelling | `emotion="angry"` or `"fearful"`; `level=1` |

## Pipecat streaming and expression handoff

Use a small, explicit control plane alongside the audio stream:

1. The LLM may emit a **leading bracket directive** only when appropriate, for example `[happy]`, `[sad, calm]`, `[surprised]`, `[calm]`, or `[lively]`. These are parser directives, never Caesura `input` tags.
2. `TTSExpressionProcessor`, immediately before `OpenAIHttpTTSService`, streams untagged replies with **0 ms added latency**. It strips valid leading tags and stray stage directions such as `*laughs*`, then pushes `TTSExpressionFrame(emotion, level)` downstream immediately before that turn's spoken `LLMTextFrame`s.
3. `OpenAIHttpTTSService` attaches `emotion`, `level`, `lang`, and `stream=True` to each turn and resets that state on `LLMFullResponseStartFrame` and `InterruptionFrame`.
4. Keep audio and expression state turn-scoped so an interruption cannot leak a previous emotion into the next response. Use PCM/WAV output and streaming from the first token; do not wait for a complete LLM response before starting TTS.

## Sources

- [Caesura paper, arXiv:2612.05410](https://arxiv.org/abs/2612.05410) — model, pretraining, and architecture.
- [Manifestro Caesura upstream source](https://github.com/Manifestro/caesura) — v1.3 behavior, normalization, control marks, voices, and API fields.
- [Caesura model card](https://huggingface.co/manifestro/caesura-0.6B) — model identity and usage documentation.
- [Pipecat documentation](https://pipecat.ai/docs) — frame/service integration context.
- Project live OpenAI-compatible server probes — streaming TTFA, buffering behavior, PCM/WAV contract, and HTTP 422 for MP3.
