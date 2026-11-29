# Proposal: tts-streaming

## Why

Speech can be delivered as it is generated, for callers that want first audio sooner than the whole take. The owner settled it: "yes to streaming endpoint". The interface is OpenAI's, verified against its published documents. A request without the new field keeps today's route, status, four statistic headers, encoders, error bodies and limits, and for both engines the non-streaming take is the streaming generation's output, within one step of the format.

## What Changes

- `POST /v1/audio/speech` gains `stream_format`: `"sse"` (a server-sent event stream of exactly OpenAI's two events) or `"audio"` (raw chunked bytes in `response_format`). An absent field means today's one-shot response — a deliberate difference from OpenAI's `audio` default, which the README names.
- Only `pcm` streams. A format that cannot be encoded incrementally to a sink that cannot seek is refused for streaming with a fixed 422.
- VoxCPM2 streams chunk by chunk through the library's `generate_streaming`; Reverb has no streaming entry point and returns its finished take as one chunk.
- Both speech routes run one generation: the one-shot take is the concatenation of the stream, to within one step of the 16-bit format.
- A generating thread owns the engine lock and feeds a 64 MiB bounded buffer; the handler never takes the lock, the engine never waits on the network, and a client that leaves, a failure mid-stream, a buffer over the cap and an idle tick during a stream are all ordinary outcomes with fixed messages.
- The page plays `pcm` carried in events through Web Audio, live only while the engine keeps up with playback, and asks for the whole take where the browser cannot stream; the content-security policy is unchanged.
- The README documents the field, the forms, the statistics and the difference from OpenAI; `scripts/tts_roundtrip.py` gains `--stream`.

### Non-goals

- Streaming transcription.
- Server-sent events on any route other than speech.
- OpenAI's Realtime API; OpenAI's `opus` and `aac` formats and its `instructions` field.
- HTTP trailers — behaviour through the owner's proxy is unverified.
- Changing any part of the non-streaming response other than its samples.
- New engines, new dependencies, any change to `pyproject.toml`, `uv.lock` or a Dockerfile.
- A nano-vLLM backend.

## Impact

- Landed on main as #10, squash commit `8e9b41a` (feat(tts): streaming speech; the page plays live only while the engine keeps up). The equivalence rule was revised to one step by #11, squash commit `eb67938` (both speech routes run one generation; a stream is its take to within one step), and #12, squash commit `4639466`, touched this spec for one line when it fixed the samples inside `wav` and `flac` and the page's stream download.
- Code: `src/speakeasy/server.py` (the `stream_format` field, the format probe, the stream buffer, the generating-thread lifecycle, the two response builders), `src/speakeasy/engines.py` (`generate_streaming`, `synthesize_streaming` on both engines, `synthesize` as the concatenation of the stream), `src/speakeasy/static/app.js` (the Web Audio path, the keep-up decision, the fallback).
- Docs: `README.md` (the "Streaming speech" section), `scripts/tts_roundtrip.py` (`--stream`), one cross-reference line each in `docs/specs/tts-voice-cloning-ui.md` and `docs/specs/tts-voxcpm2-engine.md`.
- Tests: `tests/test_tts_streaming.py` and `tests/test_roundtrip_stream_rule.py` are new; `tests/test_ui.py` and `tests/test_voxcpm2_engine.py` grew.
- Landed prose specs whose behaviour it alters: `docs/specs/tts-voice-cloning-ui.md` (capability tts-voice-cloning-ui) and `docs/specs/tts-voxcpm2-engine.md` (capability tts-voxcpm2-engine), by one cross-reference line each and nothing else. It contracts with tts-speech-samples, which later replaces one sentence of its equivalence paragraph.
- Removes nothing.
