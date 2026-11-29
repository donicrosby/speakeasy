# Design: tts-speech-samples

Backfill of the landed prose spec `docs/specs/tts-speech-samples.md` (v2.0, its facts read at speakeasy `c7bb1df` and at the streaming spec's fifth revision, v2.5; validated against the orchestrator's rulings of 2026-11-28). What landed is squash commit `4639466` on main (PR #12, 2026-11-28). This file is the narrative that moved with it: goals, the owner's decisions, the facts with their sources, the contract's detail tables, the docs obligations, the risks and the revision history. The requirements and their scenarios are written once, in `specs/tts-speech-samples/spec.md`, and nothing here restates them; they are cited by name. The codes below (S18, S19, S20, C1, F1 to F8, A1, A2) are the ones the narrative was written with and stay for traceability; they appear in no spec delta.

## 1. Goals and non-goals

### Goal

The samples inside a `wav` or `flac` container are the same bits the raw `pcm` response carries: every 16-bit sample the server delivers is computed by one function — clip to [-1, 1], multiply by 32767, truncate toward zero. The page's WAV writer carries the stream's samples exactly. In the delta: `Every 16-bit sample comes from one quantiser`, `A wav or flac body carries the same samples as raw pcm`, `The page's stream download writes the stream's samples exactly`.

### Non-goals

- Changing the `mp3` path. `mp3` is lossy; its input stays float. (The requirement `mp3 keeps its float input` pins the unchanged state.)
- Changing what an engine generates.
- Changing any streaming behaviour, or the streaming spec's equivalence contract (the `tts-streaming` capability).
- New engines, new dependencies, any change to `pyproject.toml`, `uv.lock` or a Dockerfile (C1).
- Defining the treatment of a non-finite sample. The function follows its platform behaviour on every route; making it defined is a separate question (the requirement `A non-finite sample has no promised value`).

## 2. Owner's decisions

The owner's message of 2026-11-28, verbatim:

> Yes fix it, and then do a the wav encoder fix as well.

| # | His words | The question they answer | What they settle |
|---|-----------|--------------------------|------------------|
| 1 | "Yes fix it" | The fix that makes both speech routes run one generation: close it unlanded, or land it with the tolerance the streaming spec states? | It lands, with that tolerance. The streaming spec is at v2.5. |
| 2 | "and then do a the wav encoder fix as well" | For the same audio the server's `wav` differs from raw `pcm` on 52 to 60 per cent of samples, by up to two steps: leave it, or open a lane? | It is fixed. |

Decision 1 landed as the previous change (squash commit `eb67938`, PR #11, "both speech routes run one generation; a stream is its take to within one step"), which the `tts-streaming` capability records. This record carries the row because the prose spec did. Decision 2 is this change.

## 3. Where the rulings landed

| Ruling | Its one home now |
|---|---|
| S18 — Quantise once | `Every 16-bit sample comes from one quantiser`, `A wav or flac body carries the same samples as raw pcm`, `The chunk encoder writes a container chunk from the quantised values`, `mp3 keeps its float input`, `Streaming stays raw pcm only`, `A non-finite sample has no promised value` |
| S19 — The page writes the same sixteen bits | `The page's stream download writes the stream's samples exactly`, `The microphone recording writer is unchanged` |
| S20 — What changes for callers is stated, in the spec and in the README | `The README states what a caller sees`; the byte-identity halves are the scenarios `pcm response byte-identical to before` and `mp3 response byte-identical to before`; the caller-visible figures are section 7 below |

The prose spec's eight acceptance scenarios (its section 7) are the delta's scenarios of the same names. The delta also carries four scenarios the prose did not spell out, written at the conversion from the code's behaviour and the tests that pin it: `stream download calls the stream writer`, `microphone recording writer unchanged`, `README states the caller-visible change`, `a non-finite sample takes the same route as every sample`.

## 4. Verified facts

### VERIFIED — the source tree at `c7bb1df` (as the prose spec recorded them; line numbers as written then)

- **F1 — SPEECH_FORMATS.** `server.py:550-554`: `wav` and `flac` are `PCM_16` containers; `mp3` is `MPEG_LAYER_III`; `pcm` has no container.
- **F2 — Non-streaming encoder.** `server.py:794-804`: `_encode` returns raw `pcm` as `(np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()` (line 798); every other format is written through `sf.SoundFile(...).write(audio)` with the float array (lines 799-803).
- **F3 — Streaming encoder.** `server.py:584-600`: `_encode_chunk` uses the same `32767` path for `pcm` (line 595) and `sf.SoundFile(...).write(audio)` for containers (lines 597-600).
- **F4 — Page WAV writer.** `app.js:228-253`: `encodeWav` scales a positive sample by `0x7fff` and a negative one by `0x8000` (line 250).
- **F5 — Streaming format probe.** `server.py:566`: `_STREAMING_FORMATS = ("pcm",)`. The probe (`_probe_streaming_format`, lines 603+) tests each container against a seek-raising sink; only `pcm` passes.

### VERIFIED — the orchestrator's measurements (2026-11-28)

- **F6 — Encoder difference.** For the same take, same engine, once as `wav` and once as raw `pcm`: VoxCPM2 — 74,380 of 138,240 samples differ (53.8 per cent) and 178,398 of 299,520 (59.6 per cent), largest two steps. Reverb — 35,700 of 68,160 (52.4 per cent), largest two steps. Method: through the server on the real GPU, same request and seed (the squash commit's message repeats the figures and names the method).
- **F7 — Page WAV one step low.** Positive samples in the page's downloaded WAV come back one step low: `s * 0x7fff` against `s * 0x8000` (the server's pcm value), read at `app.js:250`. The squash commit's message quantifies it: exactly the positive-sample count each time — 33,523 of 68,160 on a Reverb-TTS stream and 352,099 of 744,960 on a VoxCPM2 stream.
- **F8 — libsndfile passes int16 through.** In this project's environment (soundfile 0.14.0, libsndfile 1.2.2): the int16 values 0, 1, -1, 16383, 16384, -32768 and 32767, written to a `wav` and a `flac` via `sf.SoundFile`, came back unchanged through `sf.read(dtype="int16")` and, for `wav`, stdlib `wave`. The coder re-proves this in its own environment before changing an encoder. Independently re-proved on 2026-11-28 in the same environment (soundfile 0.14.0, libsndfile 1.2.2, numpy 2.5.4) by writing those seven values to a `wav` and a `flac` with `sf.SoundFile(..., subtype="PCM_16")` and `f.write(array)` and reading them back with `sf.read(dtype="int16")` and, for `wav`, stdlib `wave`: unchanged on every read. Re-proved a third time on 2026-11-28 at the re-review of this revision, same seven values, same writes and reads, same versions (soundfile 0.14.0, libsndfile 1.2.2, numpy 2.5.4): unchanged on every read.

### VERIFIED — the tree at main `4639466`, re-read at the conversion (2026-11-29)

- **F9 — The one quantiser.** `server.py:584-591`: `_pcm16(audio)` returns `(np.clip(audio, -1, 1) * 32767).astype("<i2")`; its docstring names it "The one quantiser".
- **F10 — Whole-take encoder.** `server.py:808-826`: `_encode` returns `_pcm16(audio).tobytes()` for a format with no libsndfile name (`pcm`), else writes into a `BytesIO` through `sf.SoundFile(buf, "w", samplerate=sample_rate, channels=1, format=snd, subtype=subtype)`: `f.write(_pcm16(audio))` when `subtype == "PCM_16"`, `f.write(audio)` otherwise.
- **F11 — Chunk encoder.** `server.py:594-614`: `_encode_chunk` applies the same branch to a caller-supplied sink.
- **F12 — Formats.** `server.py:550-555`: `SPEECH_FORMATS` is unchanged in content from F1 (the `pcm` row now carries its comment "raw s16le mono at the engine's rate"). `server.py:566`: `_STREAMING_FORMATS = ("pcm",)`. `server.py:617-645`: `_probe_streaming_format` encodes `chunks` chunks through `_encode_chunk` into a `_NoSeekSink` (`server.py:569-581`, `seek` raises, `seekable` is false) and counts what `sf.read` recovers; a raw format is counted from its bytes. `server.py:648-660`: `_stream_format_422`, the fixed 422 "streaming not supported for format '<fmt>'. Supported: pcm", returned first in the streaming route at `server.py:851-852`.
- **F13 — Page writers.** `app.js:228-253`: `encodeWav(samples, rate)` is textually the writer F4 read (clamp, `s < 0 ? s * 0x8000 : s * 0x7fff` at line 250). `app.js:255-283`: a second top-level function, `encodeStreamWav(samples, rate)`, same 44-byte header, whose sample loop is `view.setInt16(44 + i * 2, samples[i] * 0x8000, true)` (line 280) with no clamp; its comment explains why the two are kept apart (a recording clamped to 1.0 scaled by `0x8000` is 32768, which a signed 16-bit write wraps). `app.js:603-613`: `decodePcm` builds each float as the signed 16-bit sample divided by `32768.0`. `app.js:753`: `runSpeechStreaming` builds the Blob for the player (`speak-audio`) and the download link (`speak-download`) with `encodeStreamWav(concatSamples(player.samples), player.rate)`. `app.js:222`: the microphone path (`decodeToWav`) still calls `encodeWav(mono, 16000)`. `app.js:285-293`: `toWav`, the fallback that hands undecodable bytes to the server, is untouched.
- **F14 — Tests.** `tests/test_speech_samples.py` (272 lines, nine tests, fake Reverb engine `SampleEngine`, take `sample_audio()` with 0.5, -0.5, 1.0, -1.0, 0.25, -0.25 at the head and a sawtooth after, rate 24000): `test_wav_samples_equal_pcm`, `test_flac_samples_equal_pcm`, `test_chunk_encoder_follows_rule`, `test_mp3_unchanged`, `test_streaming_format_probe_still_only_pcm`, `test_page_wav_writer_both_signs`, `test_page_stream_download_calls_the_stream_writer`, `test_pcm_byte_identical`, `test_mp3_byte_identical`. `tests/test_ui.py:534` (`test_page_streams_pcm_web_audio`) asserts `encodeStreamWav(` in the `runSpeechStreaming` body, replacing the earlier `encodeWav(` assertion; `tests/test_ui.py:588-605` (`test_page_fallback_no_readable_stream`) pins the fallback as the non-streaming request with `response_format: "wav"`. The file's docstring: the engines are faked, so the suite runs without a GPU and passes in CI's no-extras job.
- **F15 — Fixtures.** `tests/fixtures/speech_pcm.bin` (24,000 bytes = 12,000 samples, the half-second take) and `tests/fixtures/speech_mp3.mp3` (9,528 bytes), both added by the squash commit; `scripts/make_sample_fixtures.py` writes them by running `server._encode(audio, fmt, RATE)` on `sample_audio()` and says in its docstring that a byte difference is a change to report, never a reason to regenerate.
- **F16 — README.** `README.md:97-100`, speech section, after the paragraph on response headers: the sentence of section 9.1 below, verbatim.
- **F17 — Streaming spec cross-reference.** `docs/specs/tts-streaming.md:275` (section 7): the sentence "The wav and flac containers have their own fix pending" replaced by "The samples inside a `wav` or `flac` container are specified in `docs/specs/tts-speech-samples.md`." The spec's header note (`docs/specs/tts-streaming.md:8`) still reads "The wav and flac containers have their own fix pending; a wav take must never be compared with a pcm stream" — the prose spec's section 8.2 named only the sentence in section 7, so the header was out of its scope; in the OpenSpec store the reference is the capability `tts-speech-samples`.
- **F18 — What the squash commit touched.** `git show --stat 4639466`: `README.md` (+5), `docs/specs/tts-speech-samples.md` (new, 162 lines), `docs/specs/tts-streaming.md` (one line changed), `scripts/make_sample_fixtures.py` (new, 38 lines), `src/speakeasy/server.py` (38 lines changed), `src/speakeasy/static/app.js` (32 lines changed), `tests/fixtures/speech_mp3.mp3`, `tests/fixtures/speech_pcm.bin`, `tests/test_speech_samples.py` (new, 272 lines), `tests/test_ui.py` (5 lines) — 542 insertions and 12 deletions over the ten files. No change to `pyproject.toml`, `uv.lock` or a Dockerfile (C1 held). The server and the page are the same files in both images (cuda and rocm).

### ASSUMED (as the prose spec recorded them)

- **A1 — The page's downloaded WAV equals the stream's samples in a real browser.** The page's WAV sample values match the stream's pcm samples exactly. **Settled by:** the orchestrator at landing in a real browser. **Status at the conversion: UNVERIFIED** — the repository holds no record of the browser check; the check that settles it is, at main `4639466`, to download a stream's WAV in a real browser, decode it to samples, and assert every sample equals the stream's pcm samples. What the suite holds in its place is the source pins of the requirement `The page's stream download writes the stream's samples exactly`.
- **A2 — The ci (no-extras) test suite stays green after the encoder changes.** **Settled by:** the coder running `pytest tests/ -q` in the ci environment. **Status at the conversion: UNVERIFIED** — the CI run's record is not in the tree; the check that settles it is `uv run pytest tests/ -q` on main `4639466` in the ci environment, as `.github/workflows/test.yml` runs it (`uv sync --all-groups`, no extras, then `uv run pytest tests/ -v`).

## 5. Contract detail: per response format

The obligation is the requirement `A wav or flac body carries the same samples as raw pcm`; this table is the per-format detail the prose spec kept.

| Response format | Non-streaming route | Streaming route | What changed against the release before the fix |
|-----------------|--------------------|-----------------|-----------------------------|
| `pcm` | `_pcm16(audio).tobytes()` — `(clip * 32767).astype("<i2")` | Same (`_encode_chunk`, raw branch) | **None.** Byte-identical. |
| `wav` | Quantise to int16 with the function above, then write the int16 values into the PCM_16 container | Not streamed (422) | Moved by at most two steps on 52 to 60 per cent of samples (F6). |
| `flac` | Same: quantise, then write int16 into PCM_16 container | Not streamed (422) | Same as `wav`. |
| `mp3` | Float array through libsndfile (unchanged) | Not streamed (422) | **None.** Byte-identical. |
| Page WAV (download) | N/A (page builds from stream pcm) | N/A | Positive samples moved by one step (F7); after the fix exact. |

Why at most two steps: libsndfile scales a float by 32768 and rounds to nearest, the quantiser scales by 32767 and truncates; the two scalings differ by at most one step and rounding against truncation adds at most one more.

## 6. The page's WAV writer

The obligation is the requirement `The page's stream download writes the stream's samples exactly`; the arithmetic the prose spec kept: the stream-download writer scales both signs by `0x8000`. The scaling is exact because each float sample `s` is a 16-bit value divided by 32768.0 (`decodePcm`), so `s * 32768.0` is the original value, and a value at most 32768 is exact in float32 (24 bits of mantissa; the values are at most 16 bits). The microphone recording path keeps its writer unchanged; the fallback path, which plays the server's own `wav` in an `<audio>` element, is untouched. As built, the stream download has its own function rather than a changed `encodeWav`: the squash commit's message records that one writer for both paths was the security review's finding against the change's first spec, and the spec's revision that preceded the fix ("prove the chunk encoder, state the non-finite consequence, and fix the page-writer scope") narrowed the page-writer scope to the stream-download writer's body.

## 7. What changes for callers (S20's figures; the statement itself is the requirement `The README states what a caller sees`)

- Every finite `wav` and `flac` sample of both engines moved by at most two steps on roughly half its samples (F6); the page's downloaded WAV moved by one step on its positive samples (F7).
- A non-finite sample follows the quantiser on every route after the fix: a `wav`'s NaN changes from -32768 to 0 (+inf stays 32767, -inf moves from -32768 to -32767, one step). These are the orchestrator's figures for their platform, the consequence of quantising once and not a definition of NaN treatment (risk 3 below; the requirement `A non-finite sample has no promised value`).
- A clone built from a re-uploaded `wav` reference differs by at most two steps a sample at the engine rate before resampling, inaudibly.
- Raw `pcm` and `mp3` responses are byte-identical to before (the scenarios `pcm response byte-identical to before`, `mp3 response byte-identical to before`).
- No listener can hear either: one step is 90 dB below full scale, two steps 84 dB.
- A client that compares a `wav` body against a stored take sees a change.

## 8. What the landed change removes

- The float write of a `PCM_16` container in both server encoders: `sf.SoundFile(...).write(audio)` for `wav` and `flac` at `server.py:799-803` and `server.py:597-600` (read at `c7bb1df`) is gone; a container is written from `_pcm16(audio)` and the float write survives only for `mp3`.
- The stream download's use of the microphone writer: `runSpeechStreaming` built its Blob with `encodeWav` before the change (the `tests/test_ui.py` assertion the squash commit replaced read `assert "encodeWav(" in js`); it now calls `encodeStreamWav`, and `encodeWav` keeps only the microphone path.
- No setting, environment variable or route was added or removed; no dependency, lock file or Dockerfile changed (C1).
- This backfill removes nothing by itself. The migration is a replacement: `docs/specs/tts-speech-samples.md` is deleted once every prose spec is converted, and this change is the only place its content survives.

## 9. Docs obligations

### 9.1 README — landed verbatim at `README.md:97-100`

> The `wav` and `flac` responses carry the same 16-bit samples as the raw `pcm` response. A `wav` or `flac` body compared against a stored take from an earlier release differs on roughly half its samples, by at most two steps — inaudible, but visible to a checksum.

### 9.2 Cross-reference in the streaming spec — landed at `docs/specs/tts-streaming.md:275`

The prose spec asked that the sentence "The wav and flac containers have their own fix pending", at the end of the paragraph in the streaming spec's section 7 (its line 275 at the time), be replaced by:

> The samples inside a `wav` or `flac` container are specified in `docs/specs/tts-speech-samples.md`.

It was, in that paragraph (F17). In the OpenSpec store the same reference is by capability: the `tts-streaming` capability's equivalence contract says that the samples inside a `wav` or `flac` container are specified by `tts-speech-samples`, and that a wav take must never be compared with a pcm stream.

## 10. Risks and open questions

| # | Risk/Question | Settled by | Recommendation | Status at the conversion |
|---|---------------|------------|----------------|--------------------------|
| 1 | **libsndfile int16 pass-through.** Verified in the orchestrator's environment (F8); the coder re-proves it before changing an encoder. If it ever fails, report and stop — nobody works around it, and the ruling's escape hatch applies (the spec is withdrawn, the lane closes, and the encoders stay as they are). | Coder, before any encoder change | The test pins it. | The encoder changed and landed; the scenarios `wav samples equal pcm samples`, `flac samples equal pcm samples` and `chunk encoder follows the rule for containers` pin the pass-through on every run. |
| 2 | **Page WAV equals stream in a real browser (A1).** | Orchestrator at landing | Proven once before merge. | UNVERIFIED in the repository (A1 above). |
| 3 | **Non-finite sample behaviour.** After the fix a non-finite sample follows the quantiser on every route: a `wav`'s NaN changes from -32768 to 0 (+inf stays 32767, -inf moves from -32768 to -32767, one step). This is the consequence of quantising once, not a definition of NaN treatment. Making the function's treatment defined is a separate question, not this lane's. | Owner, if they ask | State the consequence; do not define the treatment. | Open; the requirement `A non-finite sample has no promised value` is what a later change modifies to define it. |
| 4 | **Both images.** The change touches `server.py` and `app.js`, which every image carries; the suite runs on mock engines and the orchestrator's measurement (F6) ran on one GPU host whose image the record does not name. | A real-model run on each built image | The landing step on the built image. | UNVERIFIED per image; named here because a change that validates one image names the other. |
| 5 | **The streaming spec's header still says the containers' fix is pending** (`docs/specs/tts-streaming.md:8`); only its section 7 sentence was in this spec's scope (F17). | The `tts-streaming` conversion | Carry the section 7 sentence; drop the header's stale clause. | Not this change's to edit. |

## 11. Cost of waits

The design adds no wait: the quantiser is the same elementwise expression the raw `pcm` route already ran, and a container's write hands libsndfile an int16 array where it handed a float array. Encode time was not measured; no wait was accepted because none was added.

## 12. Revision history

- Spec v1: "the samples in an audio container" (docs(spec), first draft); its review recorded the independent libsndfile int16 pass-through check.
- Spec v2.0: "prove the chunk encoder, state the non-finite consequence, and fix the page-writer scope", one revision after its review; a third independent libsndfile int16 re-proof recorded. Facts read at `c7bb1df`; validated against the orchestrator's rulings of 2026-11-28.
- Implementation: "a container carries the same samples as raw pcm" (`server.py`), "the page writes the stream's samples into its wav" (`app.js`), "a container response carries the raw pcm samples" (`tests/test_speech_samples.py`, fixtures, script), "a wav or flac body carries the same samples as raw pcm" (`README.md`, the streaming spec's cross-reference), and after the security review "pin the stream download's writer call and the microphone writer's text" (`tests/test_speech_samples.py`, `tests/test_ui.py`).
- Landed 2026-11-28: squash commit `4639466`, PR #12, "fix(tts): a wav or flac carries the same samples as raw pcm; the page's stream download writes them exactly", on main.
- Converted 2026-11-29 into this OpenSpec backfill (change and capability `tts-speech-samples`); the requirements and scenarios live in `specs/tts-speech-samples/spec.md`, the slices and their branches in `tasks.md`.
