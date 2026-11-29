# Change: tts-speech-samples

## Why

This is a backfill: the landed spec `docs/specs/tts-speech-samples.md` (v2.0) moves into the OpenSpec store as the capability `tts-speech-samples`, so that `docs/specs/` can be deleted; this change is the only place that spec's content survives. It records what landed, changes no code, and alters no requirement of another capability.

The landed change it records: for the same take, the release's `wav` and `flac` responses did not carry the samples its raw `pcm` response carried. The server quantised `pcm` itself (clip to [-1, 1], multiply by 32767, truncate) and handed a container's floats to libsndfile, which scales by 32768 with its own rounding. Measured through the server on the real GPU on 2026-11-28, the two differed on 52 to 60 per cent of samples, by up to two steps (VoxCPM2 74,380 of 138,240 and 178,398 of 299,520; Reverb-TTS 35,700 of 68,160). The page's stream download had the smaller cousin of the same fault: its WAV writer scaled positive samples by `0x7fff`, so every positive sample of a downloaded stream came back one step low.

The owner's decision of 2026-11-28, verbatim:

> Yes fix it, and then do a the wav encoder fix as well.

## What Changes

- Adds the capability `tts-speech-samples` with nine requirements: `Every 16-bit sample comes from one quantiser`, `A wav or flac body carries the same samples as raw pcm`, `The chunk encoder writes a container chunk from the quantised values`, `mp3 keeps its float input`, `Streaming stays raw pcm only`, `The page's stream download writes the stream's samples exactly`, `The microphone recording writer is unchanged`, `The README states what a caller sees`, `A non-finite sample has no promised value`; twelve scenarios, eight of them the prose spec's acceptance scenarios and four written at the conversion.
- The narrative moves to `design.md`: goals and non-goals, the owner's decisions, the verified and assumed facts with their sources, the per-format table, the page writer's arithmetic, the docs obligations, the risks, the revision history.
- No code, test, dependency, image or document outside this change directory changes.

### Non-goals

- Restating the requirements or the scenarios in `design.md` or here; they live in `specs/tts-speech-samples/spec.md`.
- Changing any behaviour: the change this record describes landed in squash commit `4639466`; this backfill alters no code.
- Modifying or removing a requirement of another capability: none exists in the store yet, and the landed change altered none of the `tts-streaming` contract's behaviour (it replaced one cross-reference sentence in the prose spec).
- Carrying the prose spec's ruling codes into the delta; they stay in `design.md` for traceability.

## Impact

- **Landed:** PR #12, squash commit `4639466` on main, 2026-11-28 — "fix(tts): a wav or flac carries the same samples as raw pcm; the page's stream download writes them exactly".
- **Code:** `src/speakeasy/server.py` (`_pcm16`, `_encode`, `_encode_chunk`), `src/speakeasy/static/app.js` (`encodeStreamWav`, `runSpeechStreaming`). Both images (cuda, rocm) carry the same files.
- **Tests:** `tests/test_speech_samples.py` (nine, no GPU), `tests/test_ui.py` (one assertion replaced), the fixtures `tests/fixtures/speech_pcm.bin` and `tests/fixtures/speech_mp3.mp3` from `scripts/make_sample_fixtures.py`.
- **Docs:** `README.md` (one sentence in the speech section); `docs/specs/tts-streaming.md` (one cross-reference sentence in section 7 — the `tts-streaming` capability references `tts-speech-samples` for container samples).
- **Prose specs whose behaviour it alters:** `docs/specs/tts-speech-samples.md` (its own) and the one cross-reference sentence of `docs/specs/tts-streaming.md`.
- **What the landed change removed:** the float write of a `PCM_16` container in `_encode` and `_encode_chunk`, and the stream download's use of the microphone writer `encodeWav` (`design.md`, section 8). This backfill removes nothing; `docs/specs/` is deleted by the migration once every spec is converted.
- **Requirements removed or modified:** none (ADDED only).
- **Risks named:** the real-browser check of the page's WAV (A1) and the run on each built image are UNVERIFIED in the repository (`design.md`, sections 4 and 10).
