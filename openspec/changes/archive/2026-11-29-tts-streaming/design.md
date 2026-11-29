# Design: tts-streaming

The contract — every requirement and every scenario — lives in `specs/tts-streaming/spec.md` and nowhere else. This file is the narrative behind it: the goals, the owner's decisions, the facts with their sources, the detail tables, the race table, the docs obligations, the risks and the revision history. The codes (S1–S16, SEC-5 to SEC-9, O1–O4, F1–F14, A1–A3, c2a–c2d) are the ones the prose spec was written with; they name the paragraphs of this narrative and appear in no requirement.

Backfill of `docs/specs/tts-streaming.md`, spec v2.5, read whole at `main` `4639466`. The prose's facts were read at `main` `301cf43`; the line numbers it cites are kept as written, and where this record re-read the code at `4639466` the current line is given beside them.

## 1. Goals and non-goals

### Goal

Speech can be delivered as it is generated, for callers that want first audio sooner than the whole take. A request without the new field keeps today's route, status, four statistic headers, encoders, error bodies and limits (S1, S10). For both engines the non-streaming take is the streaming generation's output, within one step of the format (S4).

### Non-goals

- Streaming transcription.
- Server-sent events on any route other than speech.
- OpenAI's Realtime API.
- HTTP trailers — behaviour through the owner's proxy is unverified (S5).
- Changing any part of the non-streaming response other than its samples: the route, the status, the four statistic headers, the encoders, the error bodies and the limits are unchanged. For VoxCPM2 the samples of both routes are the `generate_streaming` output (S4); for Reverb the non-streaming take is unchanged.
- New engines, new dependencies, any change to `pyproject.toml`, `uv.lock` or a Dockerfile (C1).
- A nano-vLLM backend — the owner's decision was pending when the spec was written; it has since been settled as the VoxCPM2 engine's runtime, which is tts-voxcpm2-engine's subject and not this change's.

## 2. Owner's decisions

The owner's message of 2026-11-27, verbatim:

> Fix the README, yes no default model, yes to streaming endpoint, 10 step default is probably better.

| #  | His words | The answer that matters here | What it settles |
|----|-----------|------------------------------|------------------|
| D3 | "yes to streaming endpoint" | The parked option "streaming endpoint: server work and the page" | It is built. |
| D4 | "10 step default is probably better" | VoxCPM2's diffusion steps, 5 against 10 | Stays 10 (`src/speakeasy/engines.py:287` at `301cf43`; `inference_timesteps: 10` in `_take_call`, `engines.py:388` at `4639466`). It is not made configurable. |

Two later decisions settled the equivalence rule and the page's playback, each recorded by date rather than by a quoted message:

- The equivalence rule is stated in the units that are delivered — the same sample count, and no sample differing by more than one step of the format. The owner chose this statement on 2026-11-28 (v2.2, restored in v2.5 after v2.4's exact statement was withdrawn).
- The page plays a stream live only while the engine keeps up with playback. The owner's decision of 2026-11-28 (v2.3), after a landing measurement showed silence between chunks whenever generation is slower than playback.

## 3. Verified facts

### VERIFIED — OpenAI's streaming speech interface (read 2026-11-27)

- **O1 — Parameter name and values.** `openai-python` `src/openai/types/audio/speech_create_params.py` (main): `stream_format: Literal["sse", "audio"]`. The OpenAI API reference at `https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create` documents the same parameter with the same values. At OpenAI the documented default is `audio`; Speakeasy's absent-means-no-streaming is ruling S1, a deliberate difference, and the README names it.
- **O2 — SSE event names and payloads.** The upstream OpenAPI spec `openai/openai-openapi`, `openapi.yaml` on `master` (read 2026-11-27) defines `CreateSpeechResponseStreamEvent` as a discriminated union of:
  - `SpeechAudioDeltaEvent`: `{"type": "speech.audio.delta", "audio": "<base64-encoded audio chunk>"}` — `type` and `audio` both required.
  - `SpeechAudioDoneEvent`: `{"type": "speech.audio.done", "usage": {"input_tokens": N, "output_tokens": N, "total_tokens": N}}` — `type` and `usage` both required.

  The Rust crate `async-openai` `types/audio/stream.rs` (docs.rs, read 2026-11-27) confirms the same two-event schema. No `[DONE]` line belongs to speech streaming — the ones present in the OpenAPI spec belong to chat completions, the threads API, and beta endpoints. No keepalive comment is specified for the speech stream. The stream is exactly the two event types above, then the connection closes.
- **O3 — Raw audio stream.** When `stream_format = "audio"`, the response is chunked transfer of raw audio bytes in the requested `response_format`, with `Content-Type` matching the format. The `openai-python` SDK consumes it with `with_streaming_response.create` returning `HttpxBinaryResponseContent` — iterable bytes.
- **O4 — OpenAI also offers `opus` and `aac` formats, and the `instructions` field.** Speakeasy does not implement these; they are non-goals.

### VERIFIED — speakeasy `main` `301cf43` (line numbers as the prose read them)

- **F1 — Speech route.** `server.py:595-605` — `speech()` is a plain `def` (threadpool), checks the model listing first, dispatches to `_speech_voxcpm2` or `_speech_reverb`. At `4639466`: `server.py:829-841`, and a set `stream_format` dispatches to `_speech_stream` before either engine path.
- **F2 — Speech response.** `server.py:752-770` — `_speech_response()` encodes the finished array with `_encode()` and returns one `Response` with four headers: `X-Speakeasy-Engine`, `-Elapsed`, `-Audio-Duration` and `-RTF`. At `4639466`: `server.py:1116-1134`.
- **F3 — TTS lock.** `server.py:99` — `tts_lock = threading.Lock()` serialises inference across both engines. `server.py:636` and `714` — both speech paths hold it around the engine call. At `4639466`: `server.py:112`; the one-shot paths hold it at `866` (Reverb) and `959` (VoxCPM2), the generating thread at `1166`.
- **F4 — VoxCPM2 lifecycle.** `server.py:285-319` — `_ensure_voxcpm2_loading()` starts a single-flight loader. `server.py:329-360` — `_voxcpm2_unload_loop()` consumes the lock every 15 s and unloads when idle. `server.py:714-724` — the speech path re-checks state under the lock. At `4639466`: `300-317`, `344-375` and `1057-1069`.
- **F5 — Idle timer bump.** `server.py:745` — `voxcpm2_last_used = time.monotonic()` under `tts_lock` after a successful take. At `4639466`: `982` on the one-shot route, `_bump_voxcpm2` (`1097-1100`) on the generating thread.
- **F6 — Starlette StreamingResponse.** Starlette 1.7.0 `starlette/responses.py:224-257`: `StreamingResponse.__init__` passes an `AsyncIterable` through and wraps any other iterable with `iterate_in_threadpool` (`starlette/concurrency.py:51-59`), which runs every `next()` through `anyio.to_thread.run_sync` — a sync-iterator response is iterated on the threadpool, never the event loop. `stream_response` then sends each chunk as an `http.response.body` ASGI message; the chunked transfer encoding on the wire is uvicorn's. Source: installed Starlette 1.7.0, `responses.py:224-257` and `concurrency.py:51-59`.
- **F7 — libsndfile open paths.** soundfile 0.14.0 `SoundFile._open` (reached from `__init__`) dispatches on the input: `sf_open` for paths, `sf_open_fd` for file descriptors, `sf_open_virtual` for file objects (soundfile.py:1269-1287). No format claim is made here: which container survives a sink that cannot seek is exactly what the probe in S2 decides. Reviewer evidence (2026-11-27, this venv, a `BytesIO` subclass whose every `seek` raises, three 0.16 s chunks at 24 kHz): WAV refuses to open for writing; MP3 encodes but decodes to 15552 of 11520 samples; FLAC encodes but does not decode at all ("array is too big"); only `pcm` streamed intact (23040 bytes, 11520 samples exactly). A sink that answers the initial length probe but raises only on later seeks fails the same three formats with different artefacts: WAV decodes to 11564 of 11520 and stdlib `wave` rejects it ("fmt chunk and/or data chunk missing"); MP3 decodes 9432 of 11520. Note the probe must name its sink: a `BytesIO` is seekable by definition, so "non-seekable `BytesIO`" names no object. The docstring of `_probe_streaming_format` (`server.py:617-645` at `4639466`) records the landed measurement: `wav` refuses to open for writing; `mp3` decodes to 5400 samples; `flac` fails to decode; only `pcm` recovers all 11520. The MP3 figure differs from the reviewer's (5400 against 15552); both are far from 11520, and the verdict is the same.
- **F8 — CSP.** `server.py:369-372` — `default-src 'self'; media-src 'self' blob:; connect-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'`. At `4639466`: `server.py:384-387`, unchanged by streaming.
- **F9 — CI.** `.github/workflows/test.yml:22` — `uv sync --all-groups` (no extras). The streaming tests must pass without the `tts` extra installed; they run on fakes through `sys.modules`.

### VERIFIED — the stock VoxCPM2 library on an AMD gfx1151 (2026-11-27)

- **F10 — Stream equivalence.** Measured through the server, same request and seed, VoxCPM2 at 10 steps, 2026-11-28. Stream against whole take, both as raw pcm: on the release build (the library's `generate` for the take, `generate_streaming` for the stream) 154 of 138,240 samples differ (0.11 per cent, seed 777, 44 characters), largest one step; 470 of 299,520 (0.16 per cent, seed 1234, 95 characters), largest one step. On the fix build (both routes one generation): 15 of 138,240 differ (seed 777), largest one step; identical (seed 1234). Chunks are 0.16 s; the first arrives in 0.10 to 0.37 s (nine takes, spike 006).
- **F11 — Stream determinism.** Each route against itself, same seed, two requests: the stream was identical to itself in six of six pairs. The whole take was identical to itself in four of six pairs and one step apart on 127 samples (release build, seed 777) and on 15 samples (fix build, seed 777) in the other two. Neither path may promise byte identity; the one-step allowance of S4 covers the hardware's variation.
- **F12 — `generate_streaming` signature.** The library's signature: `model.generate_streaming(*args, **kwargs) -> Generator[np.ndarray, None, None]` takes the same arguments as `generate`.
- **F13 — Engine sample rates.** VoxCPM2: 48,000 Hz (`engines.py:259` at `301cf43`, `277` at `4639466`, `self._model.tts_model.sample_rate` — the library's sample rate, 48 kHz speech). Reverb: 24,000 Hz (Higgs Audio V2 codec config `sample_rate: int = 24000`, read from installed transformers `configuration_higgs_audio_v2_tokenizer.py`; accessed as `self.codec.config.sample_rate` in `reverb_tts/tts.py:117`).
- **F14 — Reverb speed factor.** `server.py:546, 637-639` at `301cf43` — `speed` is valid 0.25–4.0. VoxCPM2 rejects `speed` != 1.0 as a 400. Reverb's `TTS.generate` applies `speed` as a length factor: at `speed = 0.25` the take is 4× the base duration.

### ASSUMED, and how each was settled

- **A1 — WAV incremental encoding.** libsndfile on a non-seekable sink must patch the RIFF header size after writing. Whether the WAV is decodable without that patch is determined by the probe (S2). **Settled:** WAV fails the probe (F7), so the streaming-allowed list is `pcm` alone (`_STREAMING_FORMATS = ("pcm",)`, `server.py:566`).
- **A2 — Browser play-as-it-arrives.** The Web Audio + `pcm` + SSE path works in the owner's browsers. **Settled for Chromium** at landing in a real browser. Other browsers stay ASSUMED. Evidence behind the mechanism (2026-11-27): headless Chromium 128 `MediaSource.isTypeSupported` is false for `audio/wav`, `audio/flac`, `audio/pcm`; an `AudioContext` constructs at an arbitrary rate; a Blob cannot grow.
- **A3 — Character rate floor for buffer bound.** The buffer bound uses a floor of 15 characters per second of audio as the slowest synthesis rate, slower than both engines' measured output on normal input at speed 1.0. **Settled by:** measuring the duration of a 4096-character input on both engines at speed 1.0 at landing. The measurement is not recorded in the prose spec; the bound stands as landed at 64 MiB (`STREAM_BUFFER_BYTES = 64 * 2**20`, `server.py:560`), which the derivation below shows to be above the worst case by a power-of-two margin.

## 4. HTTP contract — the detail tables

All `/v1/*` endpoints require the bearer token (existing `require_auth`). The requirements for each form, header and error are in the delta; these tables are the reference forms the README publishes.

### 4.1 `POST /v1/audio/speech` — the request field

| Field | Type | Default | Validation |
|-------|------|---------|------------|
| `stream_format` | `"sse"` \| `"audio"` \| absent | absent (no streaming) | Case-sensitive; any other value → 422 (Pydantic `Literal`). |

### 4.2 Response forms

| Form | Status | Content-Type | Headers |
|--------|-------|-------------|---------|
| Non-streaming (today) | 200 | per `response_format` | `X-Speakeasy-Engine`, `-Elapsed`, `-Audio-Duration`, `-RTF` |
| Raw chunked audio (`stream_format: "audio"`) | 200 | per `response_format` | `Transfer-Encoding: chunked`, `X-Speakeasy-Engine`, `X-Speakeasy-Sample-Rate` |
| Server-sent events (`stream_format: "sse"`) | 200 | `text/event-stream` | `Cache-Control: no-store`, `X-Accel-Buffering: no`, `X-Speakeasy-Sample-Rate` |

`X-Speakeasy-Sample-Rate` is the engine's output rate in hertz, an integer (S15): 24000 for Reverb, 48000 for VoxCPM2 (F13). On the raw form the three timing headers are absent because they are not known until the stream completes (S5).

### 4.3 The event stream's body

One `data:` line per event, exactly the two events from O2, with no `[DONE]` line and no keepalive comments (S16):

1. Zero or more `speech.audio.delta` events — `data: {"type":"speech.audio.delta","audio":"<base64>"}` — each carrying one chunk of audio in the requested `response_format`, base64-encoded.
2. One `speech.audio.done` event — `data: {"type":"speech.audio.done","usage":{"engine":"<name>","elapsed":<float>,"audio_duration":<float>,"rtf":<float>}}` — the `usage` object carrying the server's four statistics (S5), re-keyed: `engine` ← `X-Speakeasy-Engine`, `elapsed` ← `X-Speakeasy-Elapsed`, `audio_duration` ← `X-Speakeasy-Audio-Duration`, `rtf` ← `X-Speakeasy-RTF`.

After `speech.audio.done` the connection closes. A mid-stream failure is one `{"type":"error","error":{"message":"speech generation failed mid-stream"}}` event instead of `done`.

### 4.4 Per-format streaming table (S2)

| Format | Streams | Probe result |
|--------|---------|-------------|
| `pcm` | Always | Raw s16le at engine rate — no container, no seeking, streams by construction. |
| `wav` | No (422) | libsndfile refuses to open a WAV for writing on the seek-raising sink (F7). |
| `mp3` | No (422) | libsndfile writes MP3 to the sink; the assembled bytes decode to a fraction of the audio (F7). |
| `flac` | No (422) | libsndfile writes FLAC to the sink; the assembled bytes do not decode (F7). |

A format that fails the probe answers 422: `{"error": {"message": "streaming not supported for format '<fmt>'. Supported: pcm, <others>"}}` — as landed, `Supported: pcm`.

### 4.5 Engine behaviour per form (S3)

| Engine | `stream_format: "sse"` | `stream_format: "audio"` | Notes |
|--------|------------------------|--------------------------|-------|
| `voxcpm2` | SSE events, one base64 delta per 0.16 s chunk | Chunked bytes in response format, 0.16 s chunks | Uses `generate_streaming`. First chunk in 0.10-0.37 s (F10). |
| `reverb-tts` | One delta with the full take, then done | One chunk with the full take | No streaming entry point (F17 of the Reverb spec); the finished take is returned when ready. Documented, not an error, and the response is not labelled with it. |

### 4.6 Errors before the stream starts (§5.3)

Every existing error is answered exactly as today, before any byte is sent:

| Code | Condition | Body |
|------|-----------|------|
| 401 | Missing or invalid API key | `{"detail": "Invalid or missing API key"}` |
| 404 | `model` not a listed TTS engine id | `_unknown_model_404(req.model)` — echoes at most 64 chars, names known ids |
| 422 | `model` missing or empty, `input` missing or over 4096 chars, `speed` outside 0.25-4.0, invalid `response_format`, invalid `stream_format` | Pydantic validation detail |
| 422 | streaming in either form on a format that cannot stream (per S2 probe) | `{"error": {"message": "streaming not supported for format '<fmt>'. Supported: pcm, <others>"}}` |
| 503 | `voxcpm2` not loaded/loading/error | Fixed per-state 503 (existing VoxCPM2 contract) |
| 503 | `reverb-tts` not ready | Fixed per-state 503 (existing Reverb contract) |
| 400 | `cfg`/`design`/`style` on Reverb, `speed` != 1.0 on VoxCPM2, etc. | Existing validation errors (VoxCPM2 spec §5.1) |

The `stream_format` check runs after model listing and auth, before any engine state is read (`_speech_stream`, `server.py:844-855` at `4639466`). A failure inside the engine before its first chunk is answered with the one-shot route's own response through the plan's error mapper (`_voxcpm2_stream_error`, `server.py:1103-1113`: `BadTake` → the bad-take 503, `FileNotFoundError` → the unknown-voice 400, anything else → the fixed 500 `voxcpm2 failed to generate speech`; `_reverb_stream_error`, `931-936`: the fixed 500 `reverb-tts failed to generate speech`).

### 4.7 Errors mid-stream (§5.4)

| Condition | SSE | Raw |
|-----------|-----|-----|
| Engine raises after first byte | One error event `{"type":"error","error":{"message":"<fixed reason>"}}`, then connection closes | Connection closed; the body ends truncated |
| Buffer bound exceeded (S13) | Error event as above; lock released; one error line logged | Truncated body; lock released; one error line logged |
| Client disconnects | Generating thread finishes, lock released, idle timer bumped | Same |

Mid-stream errors carry only a fixed message — never exception text, paths, or user input (SEC-5). The fixed strings: `speech generation failed mid-stream` on the wire, `speech stream exceeded its buffer cap`, `speech stream failed mid-generation`, `closing the speech stream failed`, `speech generation ended without a terminal item` and `reverb-tts streaming failed` / `voxcpm2 streaming failed` in the log.

## 5. Lifecycle and concurrency (S12, S13)

### 5.1 Buffer, generating thread and lock

```
Client            Handler (threadpool)     Generating thread
  |                      |                    |
  |-- POST /v1/speech -->|                    |
  |                      |-- start gen-thread->|
  |                      |   (wait for first)  |
  |                      |                    |-- tts_lock.acquire()
  |                      |                    |-- check engine state
  |                      |                    |-- (503 reason, stop if not ready)
  |                      |                    |-- generate_streaming()
  |                      |<-- first chunk -----|  yield first chunk
  |  <-- 200 headers ----|                    |
  |  <-- chunk 1 --------|<-- queue.get() ----|  queue.put(chunk)
  |  <-- chunk 2 --------|<-- queue.get() ----|  queue.put(chunk)
  |  ...                 |                    |
  |  <-- chunk N ---------|<-- queue.get() ----|  queue.put(last)
  |                      |                    |-- bump idle timer
  |                      |                    |-- tts_lock.release()  (finally)
  |                      |   (generator ends)
  |  <-- done / EOF -----|                    |
```

- The handler (plain `def`, threadpool) starts a generating thread and waits for its first item before building the response. The handler never acquires `tts_lock`. Its wait has no timeout of its own — today's route blocks on the lock in the same way.
- The generating thread does what the non-streaming route does today, in the same order: take `tts_lock`; check the engine's state and, if it is not ready, hand the 503 reason to the handler and stop (today's route re-checks under the lock, `server.py:714-724` at `301cf43`); generate; hand the first chunk to the handler; bump the idle timer; release `tts_lock` in a `finally` when the generator is exhausted, stopped under S13, or raises.
- **Queue bound: 67,108,864 bytes (64 MiB).** Derived from the true worst case across both engines: 4096 input chars ÷ 15 chars/s (A3 floor) ÷ 0.25 (slowest legal `speed`, Reverb only) = 1092.3 s of audio samples; 1092.3 s × 24,000 Hz (Reverb's rate, F13) × 2 bytes per sample (s16le pcm) = 52.4 MB (50.0 MiB); rounded up to the next power-of-2 boundary. The factors: VoxCPM2's 48 kHz rate gives a smaller value (26.2 MB) because VoxCPM2 rejects `speed` != 1.0; Reverb at speed 0.25 with its 24 kHz codec rate is the worst case. Reverb fits in one chunk, so the full take lands in the queue at once. The cap counts the encoded bytes the generation has queued (`_StreamBuffer.put`, `server.py:680-688` at `4639466`), not the request body.
- **S13: the cap ends a generation, never parks one.** When a `put()` would exceed the bound: the generating thread stops pulling from the engine, closes the engine's generator, releases the lock, bumps the idle timer, and puts the fixed mid-stream error on the queue. Nothing may block on a full queue. A legal request never reaches the cap, so S6 still holds for every legal request.
- **The guard.** Every path the generating thread can take publishes exactly one terminal item (`chunk`s, then one of `done`, `error` or a `response`). A `BaseException` in the engine, or an error mapper that raises, would end the thread with none and the handler would block forever on `buffer.get()`; the `finally` publishes one in that case (`server.py:1211-1221`): the mid-stream error after a chunk, the fixed 500 `speech generation failed` before one, with one error line.

### 5.2 Concurrency guarantees

- The single `tts_lock` serialises all engine inference (S3 of the VoxCPM2 spec). A streaming request holds it during generation exactly like a non-streaming one.
- The idle-unload timer (`_voxcpm2_unload_tick`) acquires `tts_lock` with `blocking=False`; it never unloads under a running request.
- A clone deleted mid-stream follows the shipped clone-deletion contract: the reference is read at synthesis start under the lock (Reverb holds the loaded voice object in memory; VoxCPM2's library reads the reference file at generation start), so a delete after synthesis start cannot affect the take — the stream completes normally. A reference that cannot be read at synthesis start is answered with today's status for that case (the unknown-voice 400, `server.py:737-739` at `301cf43`) before the first chunk is sent — never a 500, never a mid-stream error (S7, S12).
- VoxCPM2's bad-take bound is applied once the take is complete, because it needs the finished length (`engines.py:347-348` at `4639466`). On a stream that moment is after the last chunk has been handed over, so a bad take ends as the mid-stream error, never as the 503 the one-shot route answers; the 503 reaches a streaming client only when the engine raises before its first chunk.

### 5.3 Race table

| Interleaving | Outcome | Test |
|-------------|---------|------|
| Streaming client + concurrent `/health/ready` | `/health/ready` answers 200 within 2 s | `test_health_responds_during_stream` |
| Streaming client disconnects mid-stream + next speech request | Next request succeeds; no 500 | `test_disconnect_mid_stream_no_500` |
| Engine fails after two chunks | SSE: error event, then close. Raw: truncated body. Log has one error line. | `test_engine_failure_mid_stream_clean_close` |
| Clone deleted while a stream uses it | Deletion after synthesis start cannot affect the take — the stream completes normally (the shipped clone-deletion contract). A reference that cannot be read at synthesis start answers today's unknown-voice 400 before the first chunk. No 500, no mid-stream error. | `test_clone_deleted_mid_stream_no_500` |
| Idle-unload tick fires during stream | Unload skipped (lock not free). Stream completes normally. | `test_idle_unload_skipped_during_stream` |
| Two concurrent streaming requests | Serialised by `tts_lock`; second waits. Both complete. | `test_two_concurrent_streams_serialised` |
| Slow client — reads slower than generation | Generation runs to completion; lock released; buffer drains at client's pace. No stall. | `test_slow_client_no_stall` |
| Request body over the buffer cap | Mid-stream error per S13; lock freed; one error line logged. Next request succeeds at once. | `test_buffer_over_cap_mid_stream_error` |

## 6. Equivalence contract (S4) — the measurements

The rule is the requirement "A stream is its take to within one step". Its ground:

**Measured on the real GPU, through the server, same request and seed, VoxCPM2 at 10 steps, 2026-11-28:** stream against whole take, both as raw pcm, on the fix build (both routes one generation): 15 of 138,240 samples differ (seed 777, 44 characters), largest one step; identical (seed 1234, 95 characters). Each route against itself, same seed, two requests: the stream was identical to itself in six of six pairs. The whole take was identical to itself in four of six pairs, one step apart on 127 samples in one pair (release build, seed 777) and on 15 samples in another (fix build, seed 777).

The server quantises both routes with the same elementwise function (`np.clip(audio, -1, 1) * 32767` cast to int16, `_pcm16`), so the delivered raw pcm bytes agree to within one step. This is true for raw pcm only: the samples inside a wav or flac container come from libsndfile, which scales by 32768 with its own rounding, and differ from raw pcm by up to two steps on about half the samples. A wav take must never be compared with a pcm stream. The samples inside a `wav` or `flac` container are specified in tts-speech-samples, which gave the containers their fix.

**Measure on the real engine at landing:** `scripts/tts_roundtrip.py --stream` checks the streamed take against the non-streaming take of the same request and seed with one rule: the same sample count and no sample more than one step apart (`STREAM_TOLERANCE = 1 / 32768`, `scripts/tts_roundtrip.py:61` and `_same_take`, `709-716`).

## 7. Statistics (S5)

| Response form | `X-Speakeasy-Engine` | `-Sample-Rate` | `-Elapsed` | `-Audio-Duration` | `-RTF` |
|--------------|---------------------|----------------|------------|-------------------|--------|
| Non-streaming (today) | Header | Absent | Header | Header | Header |
| Raw chunked (`stream_format: "audio"`) | Header | Header | Absent | Absent | Absent |
| SSE (`stream_format: "sse"`) | In `speech.audio.done` `usage.engine` | `X-Speakeasy-Sample-Rate` response header | In `speech.audio.done` `usage.elapsed` | In `speech.audio.done` `usage.audio_duration` | In `speech.audio.done` `usage.rtf` |

On a raw chunked stream the three absent timing values are not known before the first byte and are not sent as trailers (S5). The README documents this. On a stream `elapsed` is the generating thread's wall time from creating the engine's stream to exhausting it (`server.py:1174-1187` at `4639466`), `audio_duration` the sample count over the rate, and `rtf` the quotient with the one-shot route's 0.01 s floor.

## 8. The page (S9, S14)

The requirements "The page plays a stream through Web Audio from pcm events", "The page plays live only while the engine keeps up", "The page shows the elapsed time while receiving and the statistics at done", "Where the browser cannot stream, the page asks for the whole take" and "The page's streaming code needs no CSP change" carry the behaviour. The mechanism and its evidence:

1. **Request:** `fetch('/v1/audio/speech', {body: JSON.stringify({...stream_format:'sse', response_format:'pcm'...})})` for both engines.
2. **Read SSE events:** `response.body.getReader()` on the `ReadableStream`, blocks split on the blank line, each `data:` payload parsed as one JSON object (`readEvents`).
3. **Decode each `speech.audio.delta`:** `atob`, then each s16le sample to float by dividing by 32768.0 (`decodePcm`).
4. **Decide, then schedule on `AudioContext`:** one `AudioContext` created at the rate of S15 (`X-Speakeasy-Sample-Rate` from the response headers, 24000 when absent), resumed inside the click handler (the user gesture browsers require). The take starts in buffering: deltas are decoded and kept, nothing is scheduled. Once 1.5 s of audio is queued, the page decides once whether the engine keeps up: the audio received after the first chunk, divided by the seconds since the first chunk arrived, is at least 1 (the first chunk is left out, and no elapsed time counts as keeping up). If it keeps up, everything queued is scheduled, each chunk starting where the previous one ends, and the take is live. If not, the take stays in buffering until the stream ends. In live, a delta that arrives after its start has passed switches the take to refill: nothing more is scheduled until the stream ends. Whatever is unscheduled at `speech.audio.done` is played as one block from the later of the previous end and the present. So a take is either played whole, or played live without gaps, or played live until one pause and then whole again. It never stutters.
5. **At `speech.audio.done`:** build a WAV Blob from the accumulated float samples (the 44-byte RIFF/WAV header written in JS — sample rate, channel count, bit depth). Set the `<audio>` element's `src` to the Blob URL and show the download link exactly as today. Show the four statistics from `usage` in `speak-meta`. The samples the WAV writer places are tts-speech-samples' subject (#12 gave the stream its own writer, `encodeStreamWav`).
6. **Reverb:** arrives as one delta followed at once by `speech.audio.done`; whether that delta crosses the 1.5 s threshold or not, the whole take is scheduled as one block.

**What the page shows:** while receiving, an elapsed counter (seconds since the first chunk, `receiving… N s`, refreshed every 250 ms) and a hidden download link; at completion, the statistics (duration, elapsed, RTF) in `speak-meta` and the download link on the complete WAV Blob; an error goes to the existing `speak-error` display — no additional UI element.

**Fallback:** the capability test (`streamingAvailable`) requires `ReadableStream`, `TextDecoder` and an `AudioContext` constructor; without all three the page falls back to the one-shot request exactly: `response_format: "wav"` — the value today's `speechPayload` sends — with no `stream_format` field, the four `X-Speakeasy-*` headers read as today, the body turned into a Blob for the `<audio>` element and the download link as today. The route's default `response_format` is `mp3`, not `pcm`, and a raw `pcm` Blob does not play in an `<audio>` element. A response without a readable body on the streaming path is a network error, not a silent fallback.

**Content-Security-Policy:** the policy at `server.py:384-387` (`369-372` at `301cf43`) is unchanged. The page's streaming code needs no `unsafe-eval`, `unsafe-inline`, or a new `connect-src` entry; the existing `connect-src 'self'` already covers `fetch` to the same origin. No MediaSource (not supported for speakeasy's audio formats in Chromium), no new dependency. Proven in Chromium at landing; other browsers stay ASSUMED.

## 9. Security requirements (SEC-5 to SEC-9)

Each is a requirement in the delta; this is the record of how each is checked.

| # | Requirement | Test |
|---|-------------|------|
| SEC-5 | A stream carries only audio and the fixed JSON of its events: no exception text, no path, no user text beyond the bounded echoes. | `test_stream_leaks_no_exception_text` — a fake engine that raises `RuntimeError("secret /path/to/weights")` after two chunks; the SSE error event body contains only the fixed message, and the log has one error line. |
| SEC-6 | The per-request buffer is bounded by the stated cap (64 MiB). A request over the cap produces a mid-stream error and does not hold the lock. | `test_stream_buffer_bounded` — a fake engine that yields more than 64 MiB. Asserts four things: (1) the client gets the mid-stream error on the event stream (or a truncated body on the raw stream); (2) the lock is free — a subsequent speech request succeeds at once; (3) the log holds exactly one error line; (4) no step waits on a timeout. The test completes in bounded wall time. |
| SEC-7 | An SSE response is marked `Cache-Control: no-store` and is authenticated. | `test_sse_stream_cache_control` — asserts `Cache-Control: no-store` header. `test_sse_stream_401_without_key` — a request without a bearer token to an API-key-protected server returns 401 before any event. |
| SEC-8 | The diff of every branch touches none of `pyproject.toml`, `uv.lock`, `Dockerfile.cuda`, `Dockerfile.rocm`. | Not a test; the reviews check it and so does the orchestrator. Re-checked for this record: `git show --stat 8e9b41a` names `README.md`, `docs/specs/*`, `scripts/tts_roundtrip.py`, `src/speakeasy/{engines,server}.py`, `src/speakeasy/static/app.js` and four test files, none of the four. |
| SEC-9 | The page adds no external URL, no inline handler, and no CSP change. | The existing `test_csp_unchanged` (from `test_ui.py`) stays green. `test_page_no_external_urls` — greps `index.html` and `app.js` for `http:` / `https:` URLs; only the connect-src-covered origin is allowed. |

## 10. Docs obligations

### 10.1 README

A new section after the existing VoxCPM2 section in `README.md` ("Streaming speech", lines 298–412 at `4639466`). It includes:

- A short description of the `stream_format` parameter.
- The deliberate difference from OpenAI: OpenAI's default is `audio` (raw chunked streaming); Speakeasy's absent `stream_format` means today's non-streaming response.
- A table of supported formats per engine (from §4.4 and §4.5 above).
- The `X-Speakeasy-Sample-Rate` header: present on both streaming forms, the engine's output rate in hertz.
- On a raw chunked stream, only `X-Speakeasy-Engine` and `X-Speakeasy-Sample-Rate` are sent as headers; the timing statistics are absent.
- An SSE example with `curl --no-buffer`:

  ```bash
  curl -s -N http://localhost:8080/v1/audio/speech \
    -H "Authorization: Bearer $SPEAK..._KEY" \
    -H "Content-Type: application/json" \
    -d '{"model":"voxcpm2","input":"Hello world","voice":"default","response_format":"pcm","stream_format":"sse"}'
  ```

- A raw chunked audio example with `curl --no-buffer` and `--output -`.
- The `usage` object in `speech.audio.done`: carries speakeasy's four statistics (`engine`, `elapsed`, `audio_duration`, `rtf`) in place of OpenAI's token counts.
- A paragraph on the page: it plays a stream live only while the engine keeps up, and VoxCPM2 generates about one second of audio per 1.05 seconds of wall time, so on most hardware the page plays its takes whole.

No test reads the README; the section was reviewed by hand at landing and re-read for this record.

### 10.2 Round-trip script

`scripts/tts_roundtrip.py` gains a `--stream` flag that sends `stream_format: "sse"` with `response_format: "pcm"` and seed 1234, reads the SSE events, decodes the base64 audio, verifies at least one `speech.audio.delta` and one `speech.audio.done` event, raises on a `data: [DONE]` line, checks that `usage.audio_duration` matches the decoded audio length to within 0.01 s (`STREAM_DURATION_TOLERANCE`), and applies the one-step rule to the streamed take against the non-streaming take. The rule and the tolerance are pinned by `tests/test_roundtrip_stream_rule.py`; the event and duration checks are not pinned by a test.

### 10.3 Cross-reference lines (S11)

In `docs/specs/tts-voice-cloning-ui.md` §4.2 (the speech route table, line 132 at `4639466`) and in `docs/specs/tts-voxcpm2-engine.md` §5.1 (the speech route table, line 192), one line each:

> Streaming delivery is specified in `docs/specs/tts-streaming.md`.

Nothing else changed in either file. Once the prose specs are gone, the sentence reads "Streaming delivery is specified in the tts-streaming capability" and belongs to tts-voice-cloning-ui and tts-voxcpm2-engine; it is recorded here so neither conversion has to invent it.

## 11. Risks and open questions

Each with who settles it. The owner may overrule any of them.

| # | Risk/Question | Settled by | Recommendation |
|---|---------------|------------|----------------|
| 1 | **OpenAI's streaming interface unverified at spec time (F20).** | Planner | **SETTLED.** The `stream_format` parameter and SSE event schema are confirmed in `openai-python` types, the upstream OpenAPI spec, and the `async-openai` Rust crate (§3, O1-O3). `data: [DONE]` and keepalive comments are confirmed absent from the speech stream by the same sources (S16). |
| 2 | **Whether `wav`, `mp3` or `flac` can be encoded incrementally.** | Coder c2b, by the probe in S2 | **SETTLED: `pcm` alone.** Reviewer evidence (F7) showed all three failing the seek-raising sink, and the landed probe confirms it. The page already uses `pcm` (S14), so a pcm-only outcome needed no second revision. The probe stays in the code (`test_streaming_format_probe`) so a libsndfile that changes its mind is noticed. |
| 3 | **The browser mechanism for play-as-it-arrives.** | Planner + orchestrator at landing | **SETTLED for Chromium** by S14: `AudioContext` with scheduled `AudioBuffer`s from base64-decoded `pcm`, WAV Blob assembly at `done`. No MediaSource (not supported by Chromium), no dependency, no CSP change. Proven at landing. Other browsers stay `ASSUMED`. |
| 4 | **The 15 chars/s floor for the buffer bound (A3).** | Orchestrator at landing | **ASSUMED.** It is a conservative floor below both engines' measured rates at speed 1.0. Settled by measuring the duration of a 4096-char input on both engines at landing; the measurement is not written into the record. If either engine is slower than 15 chars/s at the slowest legal `speed`, the bound is recalculated — the derivation in §5.1 leaves a 2× margin (50.0 MiB against 64 MiB), so the floor would have to be wrong by more than a quarter before a legal take could reach the cap. |

Open after landing: whether the 15 chars/s floor was measured at all (A3), and the browsers other than Chromium (A2).

## 12. Where the prose and the code differ

The prose spec is the authority on what landed; where it and the code disagreed, the requirement follows the code. These are the differences this record found:

- **The probe's MP3 figure.** The prose's reviewer evidence says MP3 decodes to 15552 of 11520 samples; the landed probe's docstring says 5400. Both fail the probe; the requirement names no figure.
- **The page's fallback trigger.** The prose says the page falls back where `ReadableStream` is absent (`!response.body || !response.body.getReader`). The code's `streamingAvailable()` also requires `TextDecoder` and an `AudioContext` constructor; the body check is a second gate on the streaming path. The requirement states the three.
- **What the cap counts.** The prose's race table says "Request body over the buffer cap"; the code counts the encoded bytes the generation has queued, not the request body. The requirement says so.
- **Reverb's fixed 500 before the first chunk.** The prose says every existing error is answered "exactly as today". For a generic engine failure before the first chunk, the one-shot Reverb route has no handler (Starlette's plain "Internal Server Error" results), while the streaming route's mapper answers `{"error": {"message": "reverb-tts failed to generate speech"}}`. The requirement is worded "the engine's fixed 500" and this difference is recorded here.
- **A bad take on a stream.** The prose's error table lists the bad-take 503 among the errors before the stream; as built, VoxCPM2's bad-take bound is checked after the last chunk, so a bad take on a stream ends as the mid-stream error (§5.2). The requirement "A failure after the first byte ends the stream cleanly" carries it, with its own scenario.
- **The elapsed statistic.** The prose says the `done` event carries "the four values of today's headers"; as built, a stream's `elapsed` is the generating thread's wall time, which includes the per-chunk encoding, where the one-shot route's `elapsed` is measured inside the engine. Same keys, same rounding, a different clock. Not a contract difference; recorded so nobody compares the two numbers.

## 13. Revision history

The prose spec's header, as it stood at v2.5:

- **v2.5** — the equivalence rule (S4 and section 7) allows one step: a stream is the non-streaming take, cut into chunks — the same sample count and no sample more than one step of the format apart, compared as raw pcm against raw pcm. Both routes still run one generation (unchanged). The one step is the allowance for the graphics hardware's run-to-run variation, not for a difference between the routes. The stream was identical to itself in six of six pairs; the whole take was identical to itself in four of six pairs, one step apart on 127 samples in one pair (release build, seed 777) and on 15 samples in another (fix build, seed 777). The fourth revision's figures measured a wav take against a raw pcm stream — the two encoders, not the library's two paths. The library's two paths differ by at most one step on about 0.1 per cent of samples. The wav and flac containers have their own fix pending; a wav take must never be compared with a pcm stream. The owner's decision of 2026-11-28. (Landed with #11.)
- **v2.4** — withdrawn by v2.5. The equivalence rule was stated as exact (the same samples, for every engine) because both routes run one generation. Measured on the streaming release build, through the server, on the real GPU: VoxCPM2's whole-take `generate` and its incremental `generate_streaming` are two separate computations that agree only to float rounding; on two takes (299,520 and 261,120 samples) about 58% of samples differed by one step and about 5% by two steps, the difference about 76 dB below the signal and spread evenly over the take, not clustered at chunk boundaries; three earlier takes differed by 0 to 344 samples one step apart. The gap depends on the take, so no fixed tolerance was both honest and reliable: the non-streaming route was changed to consume `generate_streaming`, so both routes run one computation. The sentence "Each route run twice with the same seed is identical to itself" was also withdrawn: the whole take was one step apart from itself on 127 samples (release build, seed 777) and on 15 samples (fix build, seed 777). The owner's decision of 2026-11-28.
- **v2.3** — the page plays a stream live only while the engine keeps up with playback (S9 and section 9.1). The owner's decision of 2026-11-28, after a landing measurement showed silence between chunks whenever generation is slower than playback.
- **v2.2** — the equivalence rule stated in the units that are delivered: the same sample count, and no sample differing by more than one step of the format. The earlier figure, 1e-5, was a float-level measurement; applied to 16-bit audio it demanded bit-exact takes. Measured through the server, VoxCPM2's two paths differed by one step at 344 of 192,000 samples and Reverb's paths at none.
- **v2.1** — references to the lane's planning notes and to files outside the repository removed so the spec stands alone. No ruling changed.
- **Revision from v1.0** — S12–S16 from the addendum carried in. Lock ownership rewritten (S12). Buffer cap is a hard stop, never a park (S13). Buffer bound recalculated from the true worst case (includes Reverb's `speed` factor). The page plays through Web Audio from `pcm` in SSE events (S14). `X-Speakeasy-Sample-Rate` on both streaming forms (S15). `data: [DONE]` and keepalive comments withdrawn — the stream is exactly OpenAI's two events (S16). Citations ground the interface in real sources. The probe sink is defined. The equivalence pass rule is one rule. Slice attribution corrected. Reviewer mechanical corrections carried from the review branch.

After the prose: #11 (`eb67938`) revised the rule to one step and made both routes run one generation; #12 (`4639466`) replaced the sentence "The wav and flac containers have their own fix pending" with the pointer to tts-speech-samples and gave the page's stream download its own WAV writer.

## 14. Slices

Four slices, in order, each merged by its coder against the tip of the completed slice before it: the engines, the route, the page, the docs. Their branches, files and gates are listed in `tasks.md` and nowhere else. The four landed together as #10 (`8e9b41a`); the repo keeps one squash commit per pull request, so no slice branch survives on main.
