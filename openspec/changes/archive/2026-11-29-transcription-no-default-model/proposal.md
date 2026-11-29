# transcription-no-default-model

## Why

Transcription had a default model, and the default hid three silent redirects: an empty
`model` auto-routed by the audio's duration, `fast=true` overrode a `model` that named
Whisper, `moonshine-base` with another language quietly ran Whisper, and a typo'd id ran
Whisper as well. The owner settled that "no default model" extends to transcription, the
rule speech already has (the capability `tts-voxcpm2-engine`). His message of 2026-11-27,
verbatim:

> Fix the README, yes no default model, yes to streaming endpoint, 10 step default is probably better.

This change is a backfill: the feature landed before the OpenSpec store existed, and its
prose spec `docs/specs/transcription-no-default-model.md` (v1.2) is moved here so that
`docs/specs/` can be deleted. The prose file is the only thing this change replaces.

## What Changes

- The contract of `POST /v1/audio/transcriptions`: `model` is required (a missing or empty
  value is a 422) and must be a listed transcription id (anything else is a 404 naming the
  listed ids), both checked before any engine state, lock or temporary file. The silent
  redirects become explicit: `fast=true` with a Whisper id and `moonshine-base` with a
  non-English language are 400s; the duration auto-route is gone.
- Availability mirrors the listing: a configured engine that failed to load stays listed
  and answers 503 with its own reason; the blanket 503 that answered every request while
  Whisper was missing is gone, and one engine's failure never fails a request for the
  other.
- `GET /v1/models` lists `whisper-1` beside the configured Whisper name and `moonshine-base`
  while it is enabled, by configuration rather than load state; the TTS ids follow
  unchanged.
- The listen page names its model on every request and keeps the ten-second split between
  Moonshine and Whisper, with no selector.
- Removed with the auto-route: the setting `SPEAKEASY_FAST_PATH_MAX_SECONDS` (config,
  README routing text and both env-table rows) and the unused `probe_duration`.
- The README states the new contract with a migration note; the round-trip script's
  transcription call sends `model=whisper-1`.
- Specs: adds the capability `transcription-no-default-model` as a new main spec when
  archived. It modifies or removes no requirement: no capability had a main spec before
  this store, and the change alters no other landed prose spec.

## Non-goals

Changing what an engine transcribes or its accuracy. New engines or models. New
dependencies. Any change to a TTS route or a TTS spec (`tts-voice-cloning-ui`,
`tts-voxcpm2-engine`, `tts-speech-samples`, `tts-streaming`). Changing `response_format` or
`temperature` semantics. A model selector in the page. Making the page choose differently
than the ten-second split.

## Impact

- Landed on `main` as `f1b3a15`, "feat(stt): transcription has no default model (#9)", the
  squash merge of PR #9 on top of `301cf43`.
- Code: `src/speakeasy/server.py` (transcription route, model listing, `moonshine_error`),
  `src/speakeasy/config.py` (setting removed), `src/speakeasy/engines.py` (`probe_duration`
  removed), `src/speakeasy/static/app.js` (`runTranscription` sends `model`). Tests:
  `tests/test_server.py`, `tests/test_config.py`, `tests/test_ui.py`, and the transcription
  posts in `tests/test_auth.py` and `tests/test_tts.py` gained `model=whisper-1`. Docs:
  `README.md`, `README.docker.md`. Script: `scripts/tts_roundtrip.py`.
- Callers: a request with no `model` now fails with 422, an unlisted id with 404,
  `fast=true` with a Whisper model with 400. The README's migration note is the mitigation.
- Images: both images carry the change; no dependency, lock file or Dockerfile was touched,
  and the suite runs on mock engines without a GPU. The prose records 310 tests passing in
  both environments at `301cf43` (fact F1 in `design.md`).
- Spec store: this change adds 22 requirements under `transcription-no-default-model`, all
  ADDED. A later change that alters one of them cites it under MODIFIED or REMOVED by
  header.
