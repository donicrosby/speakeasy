# tts-speech-samples Specification

## Purpose

Every 16-bit sample the server returns in a wav or flac body, and every sample the page
writes from a stream, comes from the server's one quantiser: a caller gets the same samples
whatever the container. This is the as-built contract of the change that landed it, moved from
the prose spec `docs/specs/tts-speech-samples.md` (v2.0); the measurements and the narrative
are in `design.md`.

## ADDED Requirements

### Requirement: Every 16-bit sample comes from one quantiser

Every 16-bit sample the server delivers SHALL be computed by one function: clip to [-1, 1], multiply by 32767, truncate toward zero (`_pcm16` in `src/speakeasy/server.py`). The raw `pcm` response is those bytes and does not change by a bit. Both server encoders, the whole-take one (`_encode`) and the chunk one (`_encode_chunk`), MUST draw every 16-bit value from it.

#### Scenario: pcm response byte-identical to before
- **WHEN** a fake engine returns values built to expose the quantiser — 0.5 and -0.5, an adjacent-step pair where a float write differs (16383 against 16384); 1.0 and -1.0 at full scale; a sawtooth whose two scalings differ — and the take is requested as raw `pcm`
- **THEN** every sample equals `(np.clip(audio, -1, 1) * 32767).astype("<i2")` exactly
- **AND** the body is byte-identical to the golden fixture `tests/fixtures/speech_pcm.bin`, recorded before the container changed
- proved by `test_pcm_byte_identical` in `tests/test_speech_samples.py`

### Requirement: A wav or flac body carries the same samples as raw pcm

A `wav` or `flac` response (`PCM_16`) MUST carry exactly the quantiser's values: quantise to int16 first, then write the values into the container, never the float array. Decoded by an independent reader — stdlib `wave` for `wav`, `sf.read(dtype="int16")` for `flac` — the body SHALL equal the raw `pcm` body for the same engine and input, sample for sample.

#### Scenario: wav samples equal pcm samples
- **WHEN** a fake engine returns a take built to expose the quantisation difference (a value such as 0.5, whose two scalings land on adjacent steps) and the same take is requested as `wav` and as raw `pcm`
- **THEN** the `wav` body decoded by stdlib `wave` (one channel, two bytes per sample) equals the raw `pcm` body, sample for sample
- **AND** the shared values are the quantiser's, not libsndfile's float write: they equal `(np.clip(audio, -1, 1) * 32767).astype("<i2")`
- proved by `test_wav_samples_equal_pcm` in `tests/test_speech_samples.py`

#### Scenario: flac samples equal pcm samples
- **WHEN** the same fake engine's take is requested as `flac` and as raw `pcm`
- **THEN** the `flac` body decoded by `sf.read(dtype="int16")` equals the raw `pcm` body
- **AND** the decoded stream's rate is the engine's (24000 in the test), and the shared values are the quantiser's
- proved by `test_flac_samples_equal_pcm` in `tests/test_speech_samples.py`

### Requirement: The chunk encoder writes a container chunk from the quantised values

The chunk encoder (`_encode_chunk`) MUST follow the same rule as the whole-take encoder: a `PCM_16` container chunk (`wav`, `flac`) is written from `_pcm16(audio)`, every other format from the float array, and a raw `pcm` chunk is `_pcm16(audio).tobytes()`. This holds although only `pcm` streams today.

#### Scenario: chunk encoder follows the rule for containers
- **WHEN** a fake engine provides one chunk of audio with a value whose two scalings land on adjacent steps (0.5: the quantiser produces 16383, a float write 16384), and `_encode_chunk` is called with `fmt="wav"` and with `fmt="flac"`, each on a `BytesIO` sink
- **THEN** the `wav` sink decoded by stdlib `wave` and the `flac` sink decoded by `sf.read(dtype="int16")` both equal `(np.clip(audio, -1, 1) * 32767).astype("<i2")`
- **AND** the `flac` sink decodes at the engine's rate (24000 in the test)
- proved by `test_chunk_encoder_follows_rule` in `tests/test_speech_samples.py`

### Requirement: mp3 keeps its float input

`mp3` is lossy and MUST keep its float input: `_encode` and `_encode_chunk` hand the float array to libsndfile for `MPEG_LAYER_III`, never the quantised int16. The `mp3` response SHALL stay byte-identical to what the server delivered before the container change; a difference between environments is reported, never loosened.

#### Scenario: mp3 path unchanged
- **WHEN** a take is requested as `mp3` from a fake engine
- **THEN** the response is 200 and the body decodes (a valid MP3: an `ID3` tag or an MPEG frame sync)
- **AND** every `SoundFile.write` call the route makes receives a float array (`np.issubdtype(dtype, np.floating)` for each), so libsndfile still gets the floats, never the quantised int16
- proved by `test_mp3_unchanged` in `tests/test_speech_samples.py`

#### Scenario: mp3 response byte-identical to before
- **WHEN** the same request is sent after the change, with the fake engine of `tests/test_speech_samples.py`
- **THEN** the `mp3` response is byte-identical to the golden fixture `tests/fixtures/speech_mp3.mp3`, which the committed script `scripts/make_sample_fixtures.py` produces from that engine through the server's own `_encode`
- **AND** if the body differs between the two gate environments or in CI, the coder reports instead of loosening the test; the proof that `mp3` is untouched is the scenario `mp3 path unchanged`
- proved by `test_mp3_byte_identical` in `tests/test_speech_samples.py`

### Requirement: Streaming stays raw pcm only

The quantiser change MUST NOT widen the streaming route's formats: `_STREAMING_FORMATS` stays `("pcm",)`, the probe (`_probe_streaming_format`) passes only `pcm`, and a streaming request for `wav`, `flac` or `mp3` is still the fixed 422. The streaming route itself is specified by the `tts-streaming` capability; a container is written whole-take.

#### Scenario: streaming format probe still allows only pcm
- **WHEN** `_probe_streaming_format` is called for `wav`, `flac`, `mp3` and `pcm` against the probe sink (`_NoSeekSink`, which cannot seek), three chunks of 0.16 s at 24000 Hz
- **THEN** only `pcm` recovers all `3 * int(24000 * 0.16)` samples; every other format recovers another count or nothing
- **AND** `_STREAMING_FORMATS` is `("pcm",)`
- proved by `test_streaming_format_probe_still_only_pcm` in `tests/test_speech_samples.py`; the fixed 422 itself is the `tts-streaming` capability's contract

### Requirement: The page's stream download writes the stream's samples exactly

The WAV the page builds from a stream's `pcm` for its player and its download link SHALL carry the stream's samples exactly. It MUST be built by its own writer, `encodeStreamWav` in `src/speakeasy/static/app.js`, which scales every sample, both signs, by `0x8000` and does not clamp: each float the page holds is a 16-bit sample divided by 32768 (`decodePcm`), so the scaling is exact in float32.

#### Scenario: page stream-download writer source-pin
- **WHEN** the source at `src/speakeasy/static/app.js` is read and the stream-download writer's function body is extracted by name (`encodeStreamWav`)
- **THEN** both signs scale by `0x8000` (the body carries `0x8000` once), and no `0x7fff` remains on the stream path
- **AND** the microphone recording path keeps its writer `encodeWav`: positive `0x7fff`, negative `0x8000`, exactly as before
- **AND** the landing check the prose spec named — download a stream's WAV in a real browser, decode to samples, and assert every sample equals the stream's pcm samples — is not a test in the suite; its record is kept in `design.md` (A1)
- proved by `test_page_wav_writer_both_signs` in `tests/test_speech_samples.py`

#### Scenario: stream download calls the stream writer
- **WHEN** the function body of `runSpeechStreaming` is extracted by name
- **THEN** the finished WAV Blob, handed to the player and the download link, is built with `encodeStreamWav(concatSamples(player.samples), player.rate)`, and the body never calls `encodeWav(`
- **AND** the microphone recording writer keeps its whole statement, `view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);`
- proved by `test_page_stream_download_calls_the_stream_writer` in `tests/test_speech_samples.py` and by `test_page_streams_pcm_web_audio` in `tests/test_ui.py`

### Requirement: The microphone recording writer is unchanged

The microphone recording path MUST keep `encodeWav` unchanged: clamp each sample to [-1, 1], scale a positive sample by `0x7fff` and a negative one by `0x8000`. Its floats are arbitrary (a rendered recording), and a sample clamped to 1.0 scaled by `0x8000` would be 32768, which a signed 16-bit write wraps — so the stream download has its own writer, never this one. The fallback path is untouched.

#### Scenario: microphone recording writer unchanged
- **WHEN** the page source is read after the change and the function bodies of `encodeWav`, `runSpeechFallback` and `speechPayload` are extracted by name
- **THEN** `encodeWav` keeps its whole statement `view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);`, and `runSpeechStreaming` never calls it (the scenario `stream download calls the stream writer`)
- **AND** the fallback path, which plays the server's own `wav` in the page's audio element, still sends the non-streaming request — no `stream_format` — and still asks for `response_format: "wav"`
- proved by `test_page_stream_download_calls_the_stream_writer` and `test_page_wav_writer_both_signs` in `tests/test_speech_samples.py`, and by `test_page_fallback_no_readable_stream` in `tests/test_ui.py`

### Requirement: The README states what a caller sees

`README.md`, in the speech section, MUST state what changed for a caller: the `wav` and `flac` responses carry the same 16-bit samples as the raw `pcm` response, and a `wav` or `flac` body compared against a stored take from an earlier release differs on roughly half its samples, by at most two steps — inaudible, but visible to a checksum.

#### Scenario: README states the caller-visible change
- **WHEN** `README.md` is read in the speech section (`### POST /v1/audio/speech`), in the paragraph after the one on response headers and sample rates
- **THEN** it carries this sentence: "The `wav` and `flac` responses carry the same 16-bit samples as the raw `pcm` response. A `wav` or `flac` body compared against a stored take from an earlier release differs on roughly half its samples, by at most two steps — inaudible, but visible to a checksum."
- proved by `grep` of `README.md` finding the sentence (the prose spec's check); no test in the suite pins a README sentence

### Requirement: A non-finite sample has no promised value

This contract does not define the treatment of a non-finite sample. Every route MUST deliver it as the one quantiser's platform cast yields it, so `pcm`, `wav` and `flac` agree on it as on every other sample. Which value NaN, +inf or -inf produces is the platform's, not a promise; making it defined is a separate change.

#### Scenario: a non-finite sample takes the same route as every sample
- **WHEN** an engine returns a non-finite sample (NaN, +inf or -inf) and the take is requested as `pcm`, `wav` and `flac`
- **THEN** each body carries the same value for it, whatever `(np.clip(audio, -1, 1) * 32767).astype("<i2")` yields on the platform, because all three come from the one function
- **AND** no value is promised for it: the figures the prose spec recorded (a `wav`'s NaN moving from -32768 to 0, +inf staying 32767, -inf moving from -32768 to -32767) are the orchestrator's measurement on their platform, kept in `design.md`, not a contract
- proved by the route equality of the scenarios `wav samples equal pcm samples` and `flac samples equal pcm samples` (`test_wav_samples_equal_pcm`, `test_flac_samples_equal_pcm` in `tests/test_speech_samples.py`); no test pins a non-finite value, by design
