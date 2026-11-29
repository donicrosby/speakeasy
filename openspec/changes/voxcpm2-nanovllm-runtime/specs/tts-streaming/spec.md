# tts-streaming

## MODIFIED Requirements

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
- **THEN** the runtime is loaded with `inference_timesteps: 10` (the load call's fixed argument; the generate call carries no step count), and no setting makes the count configurable
- proved by `test_voxcpm2_generate_streaming_chunk_shape` in `tests/test_tts_streaming.py`, rewritten against a fake runtime that records the arguments it was loaded with

### Requirement: VoxCPM2 streams chunk by chunk through generate_streaming

VoxCPM2 SHALL stream through its `generate_streaming`, yielding float32 chunks of about 0.16 s as the runtime produces them, each handed over as soon as it is made. The streaming method takes what the one-shot `synthesize` takes, passes the request's seed to the runtime under the engine's lock, holds that lock across the whole generation, and applies the bad-take bound once the take is complete. The raw stream carries the encoded chunks; the event stream one base64 delta per chunk.

#### Scenario: Each streamed chunk has the library's shape

- **WHEN** a fake VoxCPM2 runtime yields three chunks through its generator
- **THEN** each yielded chunk is a float32 array of one patch, the call carries `cfg_value` 2.0 on a runtime loaded with ten diffusion steps, the generation is consumed only through its generator, and the concatenation of the stream equals what `synthesize` returns
- **AND** the request's seed reaches the runtime's generator as `seed` under the lock before the runtime runs, and the lock is released once the generator is exhausted or its abandonment is closed (the abandonment is tts-voxcpm2-engine's requirement)
- proved by `test_voxcpm2_generate_streaming_chunk_shape`, `test_voxcpm2_streaming_matches_synthesize`, `test_voxcpm2_streaming_keeps_reference_and_prompt` and `test_voxcpm2_streaming_seeds_under_the_lock` in `tests/test_tts_streaming.py`, all rewritten against a fake runtime

#### Scenario: The bad-take bound still applies to a stream

- **WHEN** a streamed take reaches six audio patches or more per text token
- **THEN** `generate_streaming` raises `BadTake` once the take is complete
- proved by `test_voxcpm2_streaming_refuses_a_bad_take` in `tests/test_tts_streaming.py`
- one delta per chunk on the wire is proved by the scenario SSE stream with VoxCPM2
