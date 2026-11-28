# Speakeasy speech samples

> Spec v2.0. Its facts were read at speakeasy `c7bb1df` and at the streaming spec's fifth revision (v2.5). Contracts: `docs/specs/tts-streaming.md` — this spec is read after it and changes only the one cross-reference sentence its section 7 adds. Validated against the orchestrator's rulings of 2026-11-28.

## 1. Goals and non-goals

### Goal

The samples inside a `wav` or `flac` container are the same bits the raw `pcm` response carries: every 16-bit sample the server delivers is computed by one function — clip to [-1, 1], multiply by 32767, truncate toward zero. The page's WAV writer carries the stream's samples exactly.

### Non-goals

- Changing the `mp3` path. `mp3` is lossy; its input stays float.
- Changing what an engine generates.
- Changing any streaming behaviour, or the streaming spec's equivalence contract.
- New engines, new dependencies, any change to `pyproject.toml`, `uv.lock` or a Dockerfile (C1).
- Defining the treatment of a non-finite sample. The function follows its platform behaviour on every route; making it defined is a separate question.

## 2. Owner's decisions

The owner's message of 2026-11-28, verbatim:

> Yes fix it, and then do a the wav encoder fix as well.

| #  | His words | The question they answer | What they settle |
|----|-----------|--------------------------|------------------|
| 1  | "Yes fix it" | The fix that makes both speech routes run one generation: close it unlanded, or land it with the tolerance the streaming spec states? | It lands, with that tolerance. The streaming spec is at v2.5. |
| 2  | "and then do a the wav encoder fix as well" | For the same audio the server's `wav` differs from raw `pcm` on 52 to 60 per cent of samples, by up to two steps: leave it, or open a lane? | It is fixed. |

## 3. Orchestrator's rulings (restated as requirements)

The orchestrator's rulings of 2026-11-28, restated as requirements with the checks that prove them.

| #  | Requirement | Check |
|----|-------------|-------|
| S18 | **Quantise once.** Every 16-bit sample the server delivers comes from one function: clip to [-1, 1], multiply by 32767, truncate toward zero. The `wav` and `flac` responses carry exactly those values: quantise to int16 first, then write the values into the container. The raw `pcm` response does not change by a bit. `mp3` is untouched: it is lossy and keeps its float input. Both server encoders follow the rule, the whole-take one (`_encode`) and the chunk one (`_encode_chunk`), although only `pcm` streams today. A non-finite sample follows the quantiser on every route after the fix; its treatment is not defined by this lane (section 9). | `test_wav_samples_equal_pcm` — a `wav` response decoded by stdlib `wave` equals the raw `pcm` response for the same engine and input. `test_flac_samples_equal_pcm` — same for `flac`, decoded by `sf.read(dtype="int16")`. `test_chunk_encoder_follows_rule` — `_encode_chunk` with `wav` and with `flac`, each written to a `BytesIO` sink and decoded by an independent reader (stdlib `wave` for `wav`, `sf.read(dtype="int16")` for both), carries the quantised values on an adjacent-step input. `test_mp3_unchanged` — `_encode` still hands float to libsndfile for `mp3`. `test_streaming_format_probe_still_only_pcm` — the probe still allows only `pcm`. |
| S19 | **The page writes the same sixteen bits.** The WAV the page builds from a stream's `pcm` carries the stream's samples exactly: both signs scale by `0x8000`, which is exact because each float is the sample divided by 32768, and a value at most 32768 is exact in float32. The microphone recording path is unchanged. The fallback path, which plays the server's own `wav`, is untouched. | `test_page_wav_writer_both_signs` — a page source-pin verifies the stream download writer's function body (extracted by name): both signs scale by `0x8000`, no `0x7fff` remains on the stream path. The orchestrator's landing check: download a stream's WAV in a real browser, decode to samples, and assert every sample equals the stream's pcm samples. |
| S20 | **What changes for callers is stated, in the spec and in the README.** Every finite `wav` and `flac` sample of both engines moves by at most two steps on roughly half its samples; the page's downloaded WAV moves by one step on its positive samples. A non-finite sample follows the quantiser on every route after the fix: a `wav`'s NaN changes from -32768 to 0 (+inf stays 32767, -inf moves from -32768 to -32767, one step). A clone built from a re-uploaded `wav` reference differs by at most two steps a sample at the engine rate before resampling, inaudibly. Raw `pcm` and `mp3` responses are byte-identical to before. No listener can hear either: one step is 90 dB below full scale, two steps 84 dB. A client that compares a `wav` body against a stored take sees a change. | `grep` of `README.md` finds the sentence. The raw `pcm` route is tested directly on values built to expose the quantiser — 0.5, -0.5, 1.0, -1.0, and a value whose two scalings land on adjacent steps — plus a golden regression fixture. For `mp3`, the fixture comes from a committed script; if it differs between environments the coder reports, does not loosen. The proof that `mp3` is untouched is scenario 3. |

## 4. Verified facts

### VERIFIED — the source tree at `c7bb1df`

- **F1 — SPEECH_FORMATS.** `server.py:550-554`: `wav` and `flac` are `PCM_16` containers; `mp3` is `MPEG_LAYER_III`; `pcm` has no container.

- **F2 — Non-streaming encoder.** `server.py:794-804`: `_encode` returns raw `pcm` as `(np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()` (line 798); every other format is written through `sf.SoundFile(...).write(audio)` with the float array (lines 799-803).

- **F3 — Streaming encoder.** `server.py:584-600`: `_encode_chunk` uses the same `32767` path for `pcm` (line 595) and `sf.SoundFile(...).write(audio)` for containers (lines 597-600).

- **F4 — Page WAV writer.** `app.js:228-253`: `encodeWav` scales a positive sample by `0x7fff` and a negative one by `0x8000` (line 250).

- **F5 — Streaming format probe.** `server.py:566`: `_STREAMING_FORMATS = ("pcm",)`. The probe (`_probe_streaming_format`, lines 603+) tests each container against a seek-raising sink; only `pcm` passes.

### VERIFIED — the orchestrator's measurements (2026-11-28)

- **F6 — Encoder difference.** For the same take, same engine, once as `wav` and once as raw `pcm`: VoxCPM2 — 74,380 of 138,240 samples differ (53.8 per cent) and 178,398 of 299,520 (59.6 per cent), largest two steps. Reverb — 35,700 of 68,160 (52.4 per cent), largest two steps.

- **F7 — Page WAV one step low.** Positive samples in the page's downloaded WAV come back one step low: `s * 0x7fff` against `s * 0x8000` (the server's pcm value), read at `app.js:250`.

- **F8 — libsndfile passes int16 through.** In this project's environment (soundfile 0.14.0, libsndfile 1.2.2): the int16 values 0, 1, -1, 16383, 16384, -32768 and 32767, written to a `wav` and a `flac` via `sf.SoundFile`, came back unchanged through `sf.read(dtype="int16")` and, for `wav`, stdlib `wave`. The coder re-proves this in its own environment before changing an encoder. Independently re-proved on 2026-11-28 in the same environment (soundfile 0.14.0, libsndfile 1.2.2, numpy 2.5.4) by writing those seven values to a `wav` and a `flac` with `sf.SoundFile(..., subtype="PCM_16")` and `f.write(array)` and reading them back with `sf.read(dtype="int16")` and, for `wav`, stdlib `wave`: unchanged on every read. Re-proved a third time on 2026-11-28 at the re-review of this revision, same seven values, same writes and reads, same versions (soundfile 0.14.0, libsndfile 1.2.2, numpy 2.5.4): unchanged on every read.

### ASSUMED

- **A1 — The page's downloaded WAV equals the stream's samples in a real browser.** The page's WAV sample values match the stream's pcm samples exactly. **Settled by:** the orchestrator at landing in a real browser.

- **A2 — The ci (no-extras) test suite stays green after the encoder changes.** **Settled by:** the coder running `pytest tests/ -q` in the ci environment.

## 5. Contract: per response format

| Response format | Non-streaming route | Streaming route | What changes against today |
|-----------------|--------------------|-----------------|-----------------------------|
| `pcm` | `(clip * 32767).astype("<i2")` | Same (line 595) | **None.** Byte-identical to today. |
| `wav` | Quantise to int16 with the function above, then write the int16 values into the PCM_16 container | Not streamed (422) | Moved by at most two steps on 52 to 60 per cent of samples (F6). |
| `flac` | Same: quantise, then write int16 into PCM_16 container | Not streamed (422) | Same as `wav`. |
| `mp3` | Float array through libsndfile (unchanged) | Not streamed (422) | **None.** Byte-identical to today. |
| Page WAV (download) | N/A (page builds from stream pcm) | N/A | Positive samples move by one step (F7). |

## 6. The page's WAV writer

The stream-download writer scales both signs by `0x8000` after the fix. The scaling is exact because each float sample `s` is a 16-bit value divided by 32768.0, so `s * 32768.0` = the original value, and a value at most 32768 is exact in float32 (24 bits of mantissa, the values are at most 16 bits). The microphone recording path keeps today's writer unchanged. The fallback path, which plays the server's own `wav` in an `<audio>` element, is untouched.

## 7. Acceptance scenarios

Every scenario runs without a GPU. Test file: `tests/test_speech_samples.py`.

### Scenario 1: wav samples equal pcm samples

**Given** a fake engine that returns an array built to expose the quantisation difference (a value such as 0.5, whose two scalings land on adjacent steps).
**When** the same take is requested as `wav` and as raw `pcm`.
**Then** the `wav` body decoded by stdlib `wave` equals the raw `pcm` body, sample for sample.
**Test:** `test_wav_samples_equal_pcm`

### Scenario 2: flac samples equal pcm samples

**Given** the same fake engine.
**When** the same take is requested as `flac` and as raw `pcm`.
**Then** the `flac` body decoded by `sf.read(dtype="int16")` equals the raw `pcm` body.
**Test:** `test_flac_samples_equal_pcm`

### Scenario 3: mp3 path unchanged

**Given** a fake engine.
**When** a take is requested as `mp3`.
**Then** the response is 200, the body decodes (is valid MP3), and the `_encode` call for `mp3` still passes the float array to libsndfile.
**Test:** `test_mp3_unchanged`

### Scenario 4: chunk encoder follows the rule for containers

**Given** a fake engine providing one chunk of audio, with a value whose two scalings land on adjacent steps (0.5: quantiser produces 16383, float-write produces 16384).
**When** `_encode_chunk` is called with `fmt="wav"` and with `fmt="flac"`, each on a `BytesIO` sink.
**Then** the `wav` sink decoded by stdlib `wave` and the `flac` sink decoded by `sf.read(dtype="int16")` both equal `(np.clip(audio, -1, 1) * 32767).astype("<i2")`.
**Test:** `test_chunk_encoder_follows_rule`

### Scenario 5: streaming format probe still allows only pcm

**Given** the probe sink (`_NoSeekSink`).
**When** `_probe_streaming_format` is called for `wav`, `flac`, `mp3` and `pcm`.
**Then** only `pcm` passes; `_STREAMING_FORMATS` is `("pcm",)`.
**Test:** `test_streaming_format_probe_still_only_pcm`

### Scenario 6: page stream-download writer source-pin

**Given** the source at `static/app.js`.
**When** the stream-download writer's function body is extracted by name.
**Then** both signs scale by `0x8000`, no `0x7fff` remains on the stream path.
**Test:** `test_page_wav_writer_both_signs`

### Scenario 7: pcm response byte-identical to before

**Given** a fake engine that returns values built to expose the quantiser: 0.5 and -0.5 (adjacent steps, where float-write differs), 1.0 and -1.0 (full scale), and a value whose two scalings differ.
**When** a take is requested as raw `pcm`.
**Then** every sample matches `(np.clip(audio, -1, 1) * 32767).astype("<i2")` exactly. Additionally, a golden fixture recorded before the change stays byte-identical as a regression guard.
**Test:** `test_pcm_byte_identical`

### Scenario 8: mp3 response unchanged

**Given** a committed script that produces a golden MP3 fixture from a fake engine.
**When** the same request is sent after the change.
**Then** the `mp3` response is byte-identical to the fixture; if it differs between the two gate environments or in CI, the coder reports instead of loosening the test. The proof that `mp3` is untouched is scenario 3 — the float array still reaches libsndfile.
**Test:** `test_mp3_byte_identical`

## 8. Docs

### 8.1 README

In `README.md`, in the speech section, add one sentence:

> The `wav` and `flac` responses carry the same 16-bit samples as the raw `pcm` response. A `wav` or `flac` body compared against a stored take from an earlier release differs on roughly half its samples, by at most two steps — inaudible, but visible to a checksum.

### 8.2 Cross-reference in the streaming spec

In `docs/specs/tts-streaming.md`, at the end of the paragraph in section 7 that ends "The wav and flac containers have their own fix pending" (line 275), replace that sentence with:

> The samples inside a `wav` or `flac` container are specified in `docs/specs/tts-speech-samples.md`.

## 9. Risks and open questions

| # | Risk/Question | Settled by | Recommendation |
|---|---------------|------------|----------------|
| 1 | **libsndfile int16 pass-through.** Verified in the orchestrator's environment (F8); the coder re-proves it before changing an encoder. If it ever fails, report and stop — nobody works around it, and the ruling's escape hatch applies (the spec is withdrawn, the lane closes, and the encoders stay as they are). | Coder, before any encoder change | The test pins it. |
| 2 | **Page WAV equals stream in a real browser (A1).** | Orchestrator at landing | Proven once before merge. |
| 3 | **Non-finite sample behaviour.** After the fix a non-finite sample follows the quantiser on every route: a `wav`'s NaN changes from -32768 to 0 (+inf stays 32767, -inf moves from -32768 to -32767, one step). This is the consequence of quantising once, not a definition of NaN treatment. Making the function's treatment defined is a separate question, not this lane's. | Owner, if they ask | State the consequence; do not define the treatment. |
