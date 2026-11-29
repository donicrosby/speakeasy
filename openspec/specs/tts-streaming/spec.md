# tts-streaming Specification

## Purpose

Speech delivered as it is generated: the `stream_format` field of `POST /v1/audio/speech`,
the two streaming forms, the generating thread's lifecycle and lock, the equivalence with the
one-shot take, the statistics, and the page's playback. This is the as-built contract of the
changes that landed it, moved from the prose spec `docs/specs/tts-streaming.md` (v2.5); the
verified facts, the interface citations and the race table are in `design.md`.

## Requirements

### Requirement: A speech request asks for a stream with stream_format
The speech request SHALL accept an optional `stream_format` field whose values are `"sse"` (a server-sent event stream) and `"audio"` (raw chunked bytes in `response_format`). The field is case-sensitive; any other value is a 422 from request validation. The field, its values and the two events follow OpenAI's published speech interface; an absent field means no streaming, a deliberate difference from OpenAI's `audio` default that the README names.

#### Scenario: Invalid stream_format answers 422
- **WHEN** a speech request carries `stream_format: "invalid_value"`
- **THEN** the response is 422 with the request-validation detail naming `stream_format`
- proved by `test_invalid_stream_format_422` in `tests/test_tts_streaming.py`
- the accepted values are proved by the scenario SSE stream with VoxCPM2 and the scenario Raw chunked stream

### Requirement: A request without stream_format keeps the one-shot response
When `stream_format` is absent the route SHALL follow the one-shot path exactly: the route, status, content type per `response_format`, the four statistic headers, the encoders, the error bodies and the limits are unchanged, and the engine's one-shot synthesis is called once while its streaming method is not called. Auth, the 64-character echo bound, `speed`, `cfg`, `design` and `style` semantics, the listing rules, the idle unload and the engine's ten diffusion steps are unchanged.

#### Scenario: Non-streaming response's form unchanged
- **WHEN** a `POST /v1/audio/speech` with `model: "voxcpm2"` and no `stream_format` field is sent while a fake VoxCPM2 engine is loaded and ready
- **THEN** the response is 200 with `Content-Type: audio/mpeg` (the default format) and the four `X-Speakeasy-*` headers — the response's form is unchanged
- **AND** the body is the fake engine's take, encoded by the route; `synthesize` was called once and the streaming method not at all
- proved by `test_non_streaming_unchanged` in `tests/test_tts_streaming.py`

#### Scenario: Every existing test stays green
- **WHEN** the whole suite runs without a GPU on mock engines
- **THEN** every test that predates streaming passes unchanged
- proved by the full suite, `pytest tests/ -q`

#### Scenario: The ten diffusion steps stay ten
- **WHEN** VoxCPM2 generates a stream
- **THEN** the library call carries `inference_timesteps: 10`, and no setting makes the count configurable
- proved by `test_voxcpm2_generate_streaming_chunk_shape` in `tests/test_tts_streaming.py`

### Requirement: A response format streams only when the probe shows it can
The server SHALL decide which response formats stream by a probe, not by assumption: the probe encodes chunks of the format to a sink whose `seek` raises `OSError` — a `BytesIO` subclass, because a plain `BytesIO` is seekable by definition — reads the assembled bytes back with an independent reader, and a format streams only if the reader recovers every sample. `pcm` has no container and streams by construction; there is no escape hatch.

#### Scenario: Only pcm survives a sink that cannot seek
- **WHEN** each response format is probed with three 0.16 s chunks at 24 kHz through the seek-raising sink
- **THEN** every format in the streaming-allowed list recovers exactly the expected sample count and every other format does not, and `pcm` is in the list
- proved by `test_streaming_format_probe` in `tests/test_tts_streaming.py`, and by `test_streaming_format_probe_still_only_pcm` in `tests/test_speech_samples.py`

### Requirement: Streaming a format that cannot stream answers 422
A streaming request in either form for a format outside the streaming-allowed list SHALL answer 422 before any byte is sent, with the fixed body `{"error": {"message": "streaming not supported for format '<fmt>'. Supported: pcm, <others>"}}` naming the formats that can. As landed the list is `pcm` alone, so `wav`, `mp3` and `flac` are refused for `stream_format: "sse"` and `stream_format: "audio"` alike.

#### Scenario: A refused format answers 422 on both streaming forms
- **WHEN** a speech request carries `response_format: "wav"` with `stream_format: "sse"`, then with `stream_format: "audio"`
- **THEN** each answers 422 with `{"error": {"message": "streaming not supported for format 'wav'. Supported: pcm"}}`
- **AND** the check runs after model listing and auth, before any engine state is read (`_speech_stream`, `src/speakeasy/server.py:844-855`), so an engine that is not ready still answers the 422
- proved by `test_streaming_refused_format_422` in `tests/test_tts_streaming.py`; the ordering is read from the code, and no test pins an unready engine with a refused format

### Requirement: VoxCPM2 streams chunk by chunk through generate_streaming
VoxCPM2 SHALL stream through the library's `generate_streaming`, yielding float32 chunks of about 0.16 s as the library produces them, each chunk handed over as soon as it is made. The streaming method takes what the one-shot `synthesize` takes, seeds under the engine's lock, holds that lock across the whole generation, and applies the bad-take bound once the take is complete. The raw stream carries the encoded chunks; the event stream one base64 delta per chunk.

#### Scenario: Each streamed chunk has the library's shape
- **WHEN** a fake VoxCPM2 library yields three chunks through `generate_streaming`
- **THEN** each yielded chunk is a float32 array of one patch, the call carries `cfg_value` 2.0 and ten diffusion steps, the library's whole-take `generate` is never called, and the concatenation of the stream equals what `synthesize` returns
- **AND** a seed reaches `torch.manual_seed` under the lock before the library runs, and the lock is released once the generator is exhausted
- proved by `test_voxcpm2_generate_streaming_chunk_shape`, `test_voxcpm2_streaming_matches_synthesize`, `test_voxcpm2_streaming_keeps_reference_and_prompt` and `test_voxcpm2_streaming_seeds_under_the_lock` in `tests/test_tts_streaming.py`

#### Scenario: The bad-take bound still applies to a stream
- **WHEN** a streamed take reaches six audio patches or more per text token
- **THEN** `generate_streaming` raises `BadTake` once the take is complete
- proved by `test_voxcpm2_streaming_refuses_a_bad_take` in `tests/test_tts_streaming.py`
- one delta per chunk on the wire is proved by the scenario SSE stream with VoxCPM2

### Requirement: Reverb returns its finished take as one chunk
Reverb SHALL have no streaming entry point: a streaming request to `reverb-tts` runs the whole take under the engine lock exactly as `synthesize` does and hands the finished take over as a single chunk when it is ready — one `speech.audio.delta` then `speech.audio.done` on the event stream, one chunk on the raw stream. That is documented behaviour, not an error, and the response is not labelled with it.

#### Scenario: Reverb returns finished take
- **WHEN** a `POST /v1/audio/speech` with `model: "reverb-tts"` and `stream_format: "sse"` is sent while a fake Reverb engine is loaded and ready
- **THEN** the response is 200 with one `speech.audio.delta` carrying the full take as pcm, followed by `speech.audio.done` whose `usage.engine` is `reverb-tts`; no 400, no error
- proved by `test_reverb_stream_returns_finished_take` in `tests/test_tts_streaming.py`

#### Scenario: Reverb's streaming method yields the finished take
- **WHEN** `ReverbEngine.synthesize_streaming` is called with the arguments `synthesize` takes
- **THEN** it yields exactly one float32 chunk, the engine's whole take at its rate, the same arguments reach the engine as a one-shot take, and the chunk equals what `synthesize` returns
- proved by `test_reverb_synthesize_streaming_single_chunk` in `tests/test_tts_streaming.py`
- on the page the single delta takes the same path as any other, and the whole take is scheduled as one block

### Requirement: A stream is its take to within one step
The audio of a stream SHALL be the non-streaming take, cut into chunks: compared as raw pcm against raw pcm, the same sample count and no sample more than one step of the 16-bit format apart. Both routes run one generation, the engine's `generate_streaming`, and the one-shot route concatenates the chunks the stream delivers; the library's whole-take `generate` is never called. The one step allows for the graphics hardware's run-to-run variation, not for a difference between the routes.

#### Scenario: Stream and non-stream equivalence
- **WHEN** a fake VoxCPM2 engine serves one take streamed as chunks, and the same request is sent once with `stream_format: "sse"` and once without
- **THEN** `np.array_equal(streamed_audio, non_streamed_audio)` is true: a fake engine repeats itself exactly, so the one-step allowance does not apply in tests
- proved by `test_stream_and_non_stream_same_take` in `tests/test_tts_streaming.py`

#### Scenario: The engine's one-shot take is the concatenation of its stream
- **WHEN** a fake library's whole-take `generate` would return something other than its `generate_streaming` chunks
- **THEN** `synthesize` returns exactly the chunks `generate_streaming` yields, equal sample for sample to what the streaming route concatenates for the same seed, and the library's `generate` is never called
- proved by `test_voxcpm2_synthesize_is_the_concatenated_stream` in `tests/test_voxcpm2_engine.py`

#### Scenario: The round-trip script applies the one-step rule
- **WHEN** `scripts/tts_roundtrip.py --stream` compares the streamed take with the non-streaming take of the same request and seed, both as raw pcm
- **THEN** the takes pass with the same length and a largest difference of one step (`STREAM_TOLERANCE = 1 / 32768`), and fail on a two-step difference or a length difference
- **AND** the rule is applied to raw pcm only: the samples inside a `wav` or `flac` container are specified in tts-speech-samples, and a wav take is never compared with a pcm stream
- proved by `test_identical_takes_pass`, `test_takes_one_step_apart_pass`, `test_takes_two_steps_apart_fail`, `test_a_length_difference_fails` and `test_stream_tolerance_is_one_step` in `tests/test_roundtrip_stream_rule.py`

### Requirement: The four statistics arrive where each form can know them
On an event stream the final `speech.audio.done` event SHALL carry the four statistics of the one-shot headers as JSON in `usage`, re-keyed: `engine`, `elapsed`, `audio_duration`, `rtf`. On a raw chunked stream only what is known before the first byte is sent as a header — `X-Speakeasy-Engine` and `X-Speakeasy-Sample-Rate`; `X-Speakeasy-Elapsed`, `-Audio-Duration` and `-RTF` are absent, the README says so, and no HTTP trailers are sent.

#### Scenario: The done event carries the four statistics
- **WHEN** a `POST /v1/audio/speech` with `model: "voxcpm2"`, `response_format: "pcm"` and `stream_format: "sse"` is sent
- **THEN** the last event's `usage` has exactly the keys `engine`, `elapsed`, `audio_duration` and `rtf`, with `engine` `voxcpm2`, `audio_duration` the decoded length of the chunks, and `elapsed` and `rtf` not negative
- proved by `test_sse_stream_final_event_carries_stats` in `tests/test_tts_streaming.py`, and by the scenario SSE stream with VoxCPM2

#### Scenario: A raw stream carries only the headers it can know
- **WHEN** the same request is sent with `stream_format: "audio"`
- **THEN** `X-Speakeasy-Engine` and `X-Speakeasy-Sample-Rate` are present and `x-speakeasy-elapsed`, `x-speakeasy-audio-duration` and `x-speakeasy-rtf` are absent from the headers
- proved by `test_raw_stream_headers` in `tests/test_tts_streaming.py`

### Requirement: The engine never waits on the network
One generating thread SHALL drive the engine and write encoded chunks to an in-memory bounded buffer; the handler reads that buffer as chunks arrive. The buffer is bounded for the largest allowed take, so a generation runs to completion whatever the client does and the engine lock is held for the generation time only. A slow or stalled client never holds the engine.

#### Scenario: Slow client drains the buffer and frees the lock
- **WHEN** a fake VoxCPM2 engine generates at normal speed and the client reads the chunks slower than they are generated
- **THEN** the engine runs to completion, the lock is released, and the buffer drains at the client's pace with no stall; a subsequent speech request succeeds at once
- proved by `test_slow_client_no_stall` in `tests/test_tts_streaming.py`

#### Scenario: The engine runs to completion when the client stalls
- **WHEN** a fake engine yields chunks every 0.05 s and the client reads one chunk and stops
- **THEN** the engine finishes its take and the lock is released
- proved by `test_engine_runs_to_completion_when_client_stalls` in `tests/test_tts_streaming.py`

### Requirement: A client that leaves mid-stream is an ordinary outcome
A disconnect mid-stream SHALL produce no 500 and no traceback at error level — one informational line, "client disconnected during stream". The generating thread finishes and releases the lock, and the idle timer is bumped exactly as for a completed request. The contract that a clone deleted mid-request is never a 500 holds for streams.

#### Scenario: Client disconnect mid-stream
- **WHEN** a fake VoxCPM2 engine yields five chunks every 0.05 s and the client reads one chunk and closes the connection
- **THEN** the server logs one informational line ("client disconnected during stream"); the generating thread finishes; the lock is released; a subsequent speech request succeeds; no 500 is served
- proved by `test_disconnect_mid_stream_no_500` in `tests/test_tts_streaming.py`

### Requirement: A failure after the first byte ends the stream cleanly
An engine failure after the first byte SHALL end the stream cleanly: on an event stream one error event `{"type":"error","error":{"message":"speech generation failed mid-stream"}}` and then the connection closes; on a raw stream the body ends truncated; and one error line is logged. Mid-stream errors carry only that fixed message — never exception text, paths or user input. A failure that lands after the last chunk is still mid-stream, never done.

#### Scenario: Engine failure mid-stream
- **WHEN** a fake VoxCPM2 engine raises `RuntimeError` after yielding two chunks and a `POST /v1/audio/speech` with `stream_format: "sse"` is sent
- **THEN** the response is 200 with two `speech.audio.delta` events, one error event `{"type":"error","error":{"message":"speech generation failed mid-stream"}}`, and no `data: [DONE]` line; the connection closes; no exception text appears in any event
- proved by `test_engine_failure_mid_stream_clean_close` in `tests/test_tts_streaming.py`

#### Scenario: No exception text reaches the stream
- **WHEN** a fake engine raises `RuntimeError("secret /path/to/weights")` after two chunks
- **THEN** the event stream carries only the fixed message, and the log holds exactly one error line
- proved by `test_stream_leaks_no_exception_text` in `tests/test_tts_streaming.py`

#### Scenario: A failure after the last chunk is still mid-stream
- **WHEN** the engine raises `BadTake` after its last chunk, as VoxCPM2's bad-take bound does
- **THEN** the stream carries every delta and ends with the error event, never with `speech.audio.done`
- proved by `test_engine_failure_after_final_chunk` in `tests/test_tts_streaming.py`

### Requirement: A stream never blocks the event loop
The speech handler SHALL stay a plain `def` on the threadpool: the engine lock blocks a worker thread and never the event loop, and `/health/ready` answers while a stream is mid-take.

#### Scenario: /health/ready during stream
- **WHEN** a fake VoxCPM2 engine blocks on a `threading.Event` mid-generation while a streaming request waits on it
- **THEN** a concurrent `GET /health/ready` returns 200 within 2 s
- proved by `test_health_responds_during_stream` in `tests/test_tts_streaming.py`

### Requirement: One generating thread owns the engine lock for a stream
The generating thread SHALL do what the one-shot route does, in the same order: take `tts_lock`; check the engine's state under it and, if it is not ready, hand the 503 reason to the handler and stop; generate; hand the first chunk to the handler; bump the idle timer; release `tts_lock` in a `finally` when the generator is exhausted, stopped by the buffer cap, or raises.

#### Scenario: The generating thread takes the lock, and only it
- **WHEN** a streaming request is served behind a recording lock
- **THEN** `tts_lock` is taken exactly once, by the thread named `speech-stream`; the handler never takes it, whatever thread it runs on
- proved by `test_lock_held_by_generating_thread` in `tests/test_tts_streaming.py`

#### Scenario: An engine not ready under the lock hands its 503 to the handler
- **WHEN** the engine's state is not ready when the generating thread checks it under the lock — it was unloaded between the gate and the lock
- **THEN** the generating thread stops without generating, the handler answers the per-state 503 before any byte is sent, and the lock is released
- read from `_stream_response` and `_voxcpm2_under_lock` (`src/speakeasy/server.py:1057-1069`, `1166-1170`); the one-shot route's re-check is pinned by `test_voxcpm2_speech_state_recheck_under_lock` in `tests/test_voxcpm2_api.py`, and no test pins the streaming path

### Requirement: The handler waits for the first item with no timeout of its own
The handler SHALL start the generating thread and wait for its first item before building the response, so an error the one-shot route would answer is still answered with its status and body before any byte. It never takes `tts_lock` itself, and its wait has no timeout of its own — the one-shot route blocks on the lock in the same way. Every path the generating thread can take publishes exactly one terminal item, so the wait always ends.

#### Scenario: A generating thread that dies without a terminal item still ends the request
- **WHEN** the engine raises a `BaseException` after a chunk, or before the first chunk, or the error mapper itself raises
- **THEN** the request ends in bounded wall time: an error event after a chunk, a 500 `{"error":{"message":"speech generation failed"}}` before one, with one error line logged — never a hang
- proved by `test_generation_dying_after_a_chunk_ends_the_stream`, `test_generation_dying_before_a_chunk_answers_a_500` and `test_raising_error_mapper_leaves_the_guard_to_answer` in `tests/test_tts_streaming.py`

#### Scenario: A failure before the first chunk answers the one-shot route's response
- **WHEN** the engine raises before its first chunk — a vanished clone, a bad take, or any other exception
- **THEN** the handler answers the one-shot route's status and body before any byte: the unknown-voice 400 for a vanished clone, the bad-take 503, or the engine's fixed 500
- proved for the 400 by `test_clone_deleted_mid_stream_no_500` in `tests/test_tts_streaming.py`; the bad-take 503 and the fixed 500 before the first chunk are read from `_voxcpm2_stream_error` and `_reverb_stream_error` (`src/speakeasy/server.py:931-936`, `1103-1113`) and pinned by no streaming test

### Requirement: Concurrent streams serialise on the one engine lock
The single `tts_lock` SHALL serialise all engine inference: a streaming request holds it during generation exactly like a non-streaming one, so two concurrent streams run one at a time, the second waits, and both complete.

#### Scenario: Two concurrent streaming requests
- **WHEN** two clients post a streaming request at the same instant behind an engine that records how many generations are in flight
- **THEN** both answer 200 and the engine never has more than one generation in flight
- proved by `test_two_concurrent_streams_serialised` in `tests/test_tts_streaming.py`

### Requirement: The idle unload is skipped while a stream holds the lock
The idle-unload tick SHALL acquire `tts_lock` with `blocking=False`, so it never unloads the engine under a running stream: when the tick fires during a stream the unload is skipped, the stream completes normally, and the engine remains loaded.

#### Scenario: Idle unload skipped during stream
- **WHEN** a fake VoxCPM2 engine's stream is in progress with an idle timeout of 0.1 s long past, and the idle tick fires
- **THEN** the unload is skipped because the lock is not free; the stream completes normally; the engine remains loaded and ready
- proved by `test_idle_unload_skipped_during_stream` in `tests/test_tts_streaming.py`

### Requirement: A clone that vanishes mid-stream is never a 500
A clone deleted while a stream uses it SHALL follow the shipped clone-deletion contract: the reference is read at synthesis start under the lock, so a delete after synthesis start cannot affect the take and the stream completes normally; a reference that cannot be read at synthesis start answers the one-shot route's unknown-voice 400 before the first chunk — never a 500, never a mid-stream error.

#### Scenario: A clone deleted while a stream uses it
- **WHEN** a streaming request names a clone whose reference cannot be read at synthesis start, and then one whose clone is deleted after synthesis start
- **THEN** the first answers 400 with `{"error": {"message": "unknown voice 'clone-gone' for voxcpm2; use 'default' or a saved clone: clone-gone"}}` and no stream starts; the second completes 200 with all three deltas
- proved by `test_clone_deleted_mid_stream_no_500` in `tests/test_tts_streaming.py`

### Requirement: The buffer cap ends a generation and never parks one
The per-request buffer SHALL be bounded at 64 MiB (`STREAM_BUFFER_BYTES = 64 * 2**20`), sized for the largest legal take. When a put would exceed the bound the generating thread stops pulling from the engine, closes the engine's generator, releases the lock, bumps the idle timer, and puts the fixed mid-stream error on the queue; nothing may block on a full queue. A legal request never reaches the cap.

#### Scenario: Buffer over-cap produces mid-stream error
- **WHEN** a fake VoxCPM2 engine yields more than 64 MiB of data and a `POST /v1/audio/speech` with `stream_format: "sse"` is sent
- **THEN** the stream ends with the error event; the lock is free, so a subsequent speech request succeeds at once; the log holds exactly one error line; the test completes in bounded wall time
- proved by `test_buffer_over_cap_mid_stream_error` in `tests/test_tts_streaming.py`

#### Scenario: The stream buffer is bounded
- **WHEN** a fake engine yields more than 64 MiB
- **THEN** the client gets the mid-stream error on the event stream, the lock is released, the log holds exactly one error line, and no step waits on a timeout
- proved by `test_stream_buffer_bounded` in `tests/test_tts_streaming.py`

### Requirement: Both streaming forms carry the sample rate header
Both streaming forms SHALL carry `X-Speakeasy-Sample-Rate`: the engine's output rate in hertz, an integer, known before the first byte is sent — on the event-stream response and on the raw chunked response alike. The README documents it.

#### Scenario: The event stream carries the sample rate header
- **WHEN** a `POST /v1/audio/speech` with `model: "voxcpm2"`, `response_format: "pcm"` and `stream_format: "sse"` is sent
- **THEN** `X-Speakeasy-Sample-Rate` is present and equals the engine's rate (48000 for the fake VoxCPM2)
- proved by `test_sse_stream_headers` in `tests/test_tts_streaming.py`

#### Scenario: The raw stream carries the sample rate header
- **WHEN** the same request is sent with `stream_format: "audio"`
- **THEN** `X-Speakeasy-Sample-Rate` is present and correct
- proved by the scenario Raw chunked stream and the scenario A raw stream carries only the headers it can know

### Requirement: An event stream is text/event-stream with no-store and no buffering
A `stream_format: "sse"` response SHALL be 200 with `Content-Type: text/event-stream`, `Cache-Control: no-store` and `X-Accel-Buffering: no`, and SHALL be authenticated by the bearer token like every `/v1/*` route: a request without a valid key answers 401 before any event.

#### Scenario: SSE stream with VoxCPM2
- **WHEN** a fake VoxCPM2 engine provides three 0.16 s chunks via `generate_streaming` and a `POST /v1/audio/speech` with `model: "voxcpm2"`, `response_format: "pcm"` and `stream_format: "sse"` is sent
- **THEN** the response is 200 with `Content-Type: text/event-stream`, `Cache-Control: no-store` and `X-Speakeasy-Sample-Rate`
- **AND** the body contains three `data: {"type":"speech.audio.delta","audio":"..."}` lines, one `data: {"type":"speech.audio.done","usage":{...}}` line, and no `data: [DONE]` line; the `usage` object carries `engine`, `elapsed`, `audio_duration` and `rtf`
- proved by `test_sse_stream_voxcpm2` in `tests/test_tts_streaming.py`

#### Scenario: An event stream is marked no-store
- **WHEN** an event stream is requested
- **THEN** the response carries `Cache-Control: no-store`
- **AND** authentication before any event is proved by the scenario An event stream without a key answers 401
- proved by `test_sse_stream_cache_control` in `tests/test_tts_streaming.py`

### Requirement: A raw stream is chunked bytes in the response format
A `stream_format: "audio"` response SHALL be 200 with `Transfer-Encoding: chunked`, `Content-Type` per `response_format` (`audio/pcm` for `pcm`) and `X-Speakeasy-Engine`; the body is the concatenated encoded chunks as they are generated.

#### Scenario: Raw chunked stream
- **WHEN** a fake VoxCPM2 engine provides chunks via `generate_streaming` and a `POST /v1/audio/speech` with `model: "voxcpm2"`, `response_format: "pcm"` and `stream_format: "audio"` is sent
- **THEN** the response is 200 with `Content-Type: audio/pcm`; `X-Speakeasy-Engine` and `X-Speakeasy-Sample-Rate` are present; the body is the concatenated raw pcm chunks, equal to the fake engine's take as s16le
- proved by `test_raw_stream_pcm` in `tests/test_tts_streaming.py`

### Requirement: The event stream is exactly two events and nothing else
The event stream SHALL be zero or more `speech.audio.delta` events, then one `speech.audio.done`, then the connection closes. Speakeasy sends no `data: [DONE]` line and no keepalive comment. Each delta carries one chunk of audio in the requested `response_format`, base64-encoded; the `usage` object carries Speakeasy's four statistics in place of OpenAI's token counts, and the README names that difference.

#### Scenario: The final event is done and nothing follows it
- **WHEN** an event stream completes
- **THEN** the last event is `speech.audio.done` and no `data: [DONE]` line was sent
- proved by the scenario SSE stream with VoxCPM2

### Requirement: Every existing error is answered before the stream starts
Before any byte is sent, a streaming request SHALL answer every existing error exactly as the one-shot route does: 401 for a missing or invalid key, 404 for an unlisted `model` (echoing at most 64 characters), 422 for invalid request fields including `stream_format`, 422 for a format that cannot stream, the per-state 503 while the engine is not ready, and the engine's own 400s. The `stream_format` check runs after model listing and auth, before any engine state is read.

#### Scenario: An event stream without a key answers 401
- **WHEN** a streaming request arrives without a bearer token at a server protected by an API key
- **THEN** the response is 401 `{"detail": "Invalid or missing API key"}` before any event
- proved by `test_sse_stream_401_without_key` in `tests/test_tts_streaming.py`

#### Scenario: The refused-format check precedes engine state
- **WHEN** a request names a ready engine and a format that cannot stream
- **THEN** the 422 is answered without reading the engine's state, and the same 422 would be answered whatever the engine's state
- proved by `test_streaming_refused_format_422` in `tests/test_tts_streaming.py` and read from `_speech_stream` (`src/speakeasy/server.py:844-855`); the 404, the 503s and the engine's 400s are pinned for the one-shot route by `tests/test_voxcpm2_api.py` and `tests/test_tts.py`, and for streams only by the scenario A clone deleted while a stream uses it

### Requirement: The page plays a stream through Web Audio from pcm events
For Speak the page SHALL send `response_format: "pcm"` and `stream_format: "sse"`, for both engines. It decodes each `speech.audio.delta` with `atob`, turns s16le into float samples by dividing by 32768, and keeps every sample. One `AudioContext` is created at the rate of `X-Speakeasy-Sample-Rate` and resumed inside the click handler. At `speech.audio.done` it builds a WAV Blob from the samples for the `<audio>` element and the download link. No MediaSource, no dependency.

#### Scenario: Page streams and plays audio
- **WHEN** a fake VoxCPM2 engine provides three `pcm` chunks over the event stream and the page's Speak handler is triggered
- **THEN** an `AudioContext` is created at the rate from `X-Speakeasy-Sample-Rate`; nothing is scheduled until the keep-up decision, after which the chunks play live or the take is held whole; at `speech.audio.done` a WAV Blob is set on the `<audio>` element and the download link shows; the statistics from `usage` appear in `speak-meta`; the CSP header is unchanged
- proved by `test_page_streams_pcm_web_audio` in `tests/test_ui.py`, which pins the shipped source because no browser runs in the suite; the orchestrator verified play-as-it-arrives in a real browser at landing, and other browsers stay assumed

### Requirement: The page plays live only while the engine keeps up
The page SHALL start a take in buffering — deltas decoded and kept, nothing scheduled — and decide once 1.5 s of audio is held whether the engine keeps up: the audio received after the first chunk over the seconds since the first chunk arrived, at least 1. If it keeps up, everything queued is scheduled, each chunk starting where the previous one ends. Otherwise the take waits for the whole stream.

#### Scenario: The keep-up decision is made once at 1.5 s
- **WHEN** 1.5 s of audio is held and the engine's rate since the first chunk is measured
- **THEN** the decision is taken once (a slow engine is never re-judged), the first chunk is left out of the rate, no elapsed time counts as keeping up, and a rate below 1 keeps the take in buffering until the stream ends
- proved by `test_page_plays_live_only_when_the_engine_keeps_up` in `tests/test_ui.py`

#### Scenario: A late live delta refills once and the rest plays at done
- **WHEN** a live delta arrives after its start has passed
- **THEN** the take switches to refill: the delta is kept, not scheduled, and whatever is unscheduled at `speech.audio.done` plays as one block from the later of the previous chunk's end and the present — a take never stutters
- proved by `test_page_refills_once_and_plays_the_rest` in `tests/test_ui.py`
- live play itself is proved by the scenario Page streams and plays audio

### Requirement: The page shows the elapsed time while receiving and the statistics at done
While receiving, the page SHALL show an elapsed counter (seconds since the first chunk) in `speak-meta` and keep the download link hidden; at completion it shows the statistics `audio_duration`, `elapsed` and `rtf` from `usage` in `speak-meta`, and the download link appears on the complete WAV Blob. An error uses the existing `speak-error` display; no additional UI element is added.

#### Scenario: The page's display during and after a stream
- **WHEN** a stream is received and then completes, or fails
- **THEN** while receiving `speak-meta` shows the elapsed seconds and the download link is hidden; at completion `speak-meta` shows the three statistics from `usage` and the download link is shown; an error goes to `speak-error`
- the statistics and the download link are proved by `test_page_streams_pcm_web_audio` in `tests/test_ui.py`; the elapsed counter is pinned by no test and was checked in a real browser at landing

### Requirement: Where the browser cannot stream, the page asks for the whole take
Where the browser cannot read a `fetch` body as it arrives — no `ReadableStream`, no `TextDecoder` or no `AudioContext` — the page SHALL fall back to the one-shot request exactly: `response_format: "wav"` with no `stream_format` field, the four `X-Speakeasy-*` headers read as before, the body turned into a Blob for the `<audio>` element and the download link. The route's default `response_format` is `mp3`, and a raw `pcm` Blob does not play in an `<audio>` element.

#### Scenario: Page fallback where ReadableStream absent
- **WHEN** the page's Speak handler is triggered in a browser without `ReadableStream` support
- **THEN** the page sends no `stream_format` field; the request follows the one-shot path exactly with `response_format: "wav"`; the `<audio>` element and download link behave as before
- proved by `test_page_fallback_no_readable_stream` in `tests/test_ui.py`; the orchestrator verified it in a real browser at landing

### Requirement: The page's streaming code needs no CSP change
The page's streaming code SHALL add no external URL, no inline handler and no CSP change: the policy at `GET /` stays `default-src 'self'; media-src 'self' blob:; connect-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'` — no `unsafe-eval`, no `unsafe-inline`, no new `connect-src` entry — and no new dependency.

#### Scenario: CSP unchanged
- **WHEN** `GET /` is requested
- **THEN** the `Content-Security-Policy` header matches the pinned string from `tests/test_ui.py:20-23`
- proved by `test_csp_unchanged` in `tests/test_ui.py`

#### Scenario: The page adds no external URL
- **WHEN** `index.html` and `app.js` are read
- **THEN** neither contains an `http:` or `https:` URL; only the `connect-src 'self'` origin is used
- proved by `test_page_no_external_urls` in `tests/test_ui.py`

### Requirement: Streaming adds no dependency and no image change
Streaming SHALL ship without a new engine, a new dependency or any change to `pyproject.toml`, `uv.lock`, `Dockerfile.cuda` or `Dockerfile.rocm`: both images carry it as they carry every feature, and the streaming tests pass without the `tts` extra installed.

#### Scenario: The landing diff touches no dependency or image file
- **WHEN** the streaming change's landing diff is read
- **THEN** none of `pyproject.toml`, `uv.lock`, `Dockerfile.cuda` and `Dockerfile.rocm` is in it
- checked by `git show --stat 8e9b41a` (the landing of #10), which names none of the four; no automated test exists, the reviews check it, as the prose spec records

### Requirement: The round-trip script checks a stream against its take
`scripts/tts_roundtrip.py --stream` SHALL send `stream_format: "sse"` with `response_format: "pcm"`, read the events as they arrive, decode the base64 audio, verify at least one `speech.audio.delta` and one `speech.audio.done`, raise on a `data: [DONE]` line, check that `usage.audio_duration` matches the decoded audio length to within 0.01 s, and apply the one-step rule to the streamed take against the non-streaming take of the same request and seed.

#### Scenario: The round-trip script's stream check
- **WHEN** `scripts/tts_roundtrip.py --stream` runs against a live server
- **THEN** it sends `stream_format: "sse"` with `response_format: "pcm"`, decodes each delta as it arrives, and reports a failure when the stream lacks a delta or a done event, carries a `data: [DONE]` line, or reports an `audio_duration` more than 0.01 s from the decoded length; the decoded take then passes through the one-step rule
- the one-step rule is proved by the scenario The round-trip script applies the one-step rule; the event and duration checks are read from `stream_speech` (`scripts/tts_roundtrip.py:731-828`) and pinned by no test
