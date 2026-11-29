# Proposal: tts-voice-cloning-ui

## Why

Speakeasy transcribed speech but could not produce it. The owner wanted
Reverb-TTS served from the same process — preset voices, zero-shot voice clones
saved from a reference clip, an OpenAI-compatible `POST /v1/audio/speech` — and a
single static page at `/` demonstrating the round trip: record or upload →
transcribe → speak the text in a preset or a cloned voice.

This change is the OpenSpec backfill of the landed prose spec
`docs/specs/tts-voice-cloning-ui.md` (v1.0, validated against `reverb-tts
1.0.1`, spike 004 on gfx1151, speakeasy `5700710`). The feature shipped as PR #6
(`91dc165`) and was amended by PR #7 (`c20645e`, "a clone deleted mid-request is
never a 500"). The migration from `docs/specs/` to the OpenSpec store is a
replacement, so this change is the only home the spec's content keeps.

## What Changes

- Adds the capability `tts-voice-cloning-ui` under `## ADDED Requirements`:
  thirty-three requirements for the Reverb engine's configuration, background
  load and readiness, the `.npz` voice store on disk, the 503/401/error rules of
  the four TTS endpoints, the voice listing, speech, clone and delete (including
  the race outcomes), the static web UI, and the security rules (SEC-01…SEC-16
  of the prose), each with its acceptance scenarios and the test that proves it.
- `design.md` carries the narrative moved from the prose: goals and non-goals,
  the owner's decisions verbatim, the verified and assumed facts with their
  sources, the HTTP and on-disk detail tables, the UI detail, the slices, the
  risks, the prose→requirement map and the prose↔code disagreements.
- Modifies or removes no requirement: no main spec existed before this backfill.
- Removes `docs/specs/tts-voice-cloning-ui.md:1-480` — the prose file this
  change replaces. The deletion happens with the migration once every spec under
  `docs/specs/` is converted and archived; nothing under `src/`, `tests/`,
  `scripts/` or `.github/` is touched.

The owner's decisions that settled the design, verbatim from the brief's table
(rows 4 and 8): "TTS in the server process (not a worker) — set by the
coexistence smoke in the brief, not a preference." and "Background thread at
startup; endpoints answer 503 with a reason until ready. Agent decision." All
seven rows are in `design.md` §2.

## Non-goals

Carried from the prose, unchanged: audio streaming (delivered later by
`tts-streaming`); SSML; true playback-rate control (`speed` is a length factor);
voice training or fine-tuning beyond the library's zero-shot `voice()`; user
accounts, per-client keys or multi-tenancy beyond the single bearer token; Opus
or OGG output; a UI framework, build step or bundler; Gradio; CUDA runtime
verification (the ROCm host covers it; CUDA builds pass the import sanity check
only); any change to the transcription endpoints' behaviour, shape or routing.

Later capabilities layered onto these endpoints — `tts-voxcpm2-engine`
(`model` required and listed, the shared TTS lock, the `engine` fields),
`tts-streaming`, `tts-speech-samples` and `transcription-no-default-model` — are
not this change's; where they superseded a row of the prose, the delta follows
the code and `design.md` §11 records the disagreement.

## Impact

- Landed on main as PR #6 `91dc165` ("feat(tts): Reverb TTS engine, voice
  cloning API and web UI", branch `feat/tts-voice-cloning-ui`, seven slices),
  amended by PR #7 `c20645e` ("fix(tts): a clone deleted mid-request is never a
  500").
- Code: `src/speakeasy/config.py` (five TTS/voices settings),
  `src/speakeasy/engines.py` (`ReverbEngine`), `src/speakeasy/voices.py`
  (`VoiceStore`, `check_voice_id`), `src/speakeasy/server.py` (lifespan
  `start_tts`, `tts_unavailable`, four endpoints, `/health/ready` and
  `/v1/models` additions, the `/` route and `/static` mount with the CSP),
  `src/speakeasy/static/{index.html,app.js,style.css}`, both Dockerfiles'
  sanity step, `README.md`, `README.docker.md`, `scripts/tts_roundtrip.py`.
- Tests: `tests/test_config.py`, `tests/test_tts.py`, `tests/test_voices.py`,
  `tests/test_ui.py` (all mock `reverb_tts` through `sys.modules`; the suite
  runs without the `tts` extra). No existing test file's behaviour changed.
- Capabilities affected: none removed. `tts-voxcpm2-engine`, `tts-streaming`,
  `tts-speech-samples` and `transcription-no-default-model` later modified
  requirements named here (the speech request's `model`, the model listing, the
  listing's 503 rule, the clone form, the delete body, the page's Listen
  request) and cite these names in their own deltas.
- Images: every image carries the engine (`tts` extra built into both cuda and
  rocm); CUDA runtime verification was an open assumption at landing (risk 1).
