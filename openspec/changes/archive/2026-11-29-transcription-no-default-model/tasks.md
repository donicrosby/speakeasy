# Tasks

- [x] **feat/transcription-no-default-model** — the one coder slice: the required, listed
  `model` on `POST /v1/audio/transcriptions`; the 404/400 rejections before any engine
  state, lock or temp file; the per-engine 503 with its reason; the model listing by
  configuration; the listen page naming its model with the ten-second split; the README,
  the migration note and the round-trip script.
  - Files: `src/speakeasy/server.py` (transcription route and model listing),
    `src/speakeasy/config.py` (removed `fast_path_max_seconds`),
    `src/speakeasy/static/app.js` (`runTranscription` sends `model`), `README.md`
    (transcription table, routing section, examples, migration note, removed setting),
    `README.docker.md` (the removed setting's env-table row), `scripts/tts_roundtrip.py`
    (transcription call adds `model=whisper-1`), `tests/test_server.py` (all server-side
    acceptance scenarios), `tests/test_config.py` (field-name assertion), `tests/test_ui.py`
    (page source-text assertions).
  - Also in the landing commit, not in the slice's file list: `src/speakeasy/engines.py`
    (`probe_duration` removed with the duration auto-route),
    `tests/test_auth.py` and `tests/test_tts.py` (their transcription posts gained
    `model=whisper-1`).
  - The README work rode in from the branch `docs/readme-no-default-model`, merged into the
    slice before landing (the landing commit's message).
- [x] **Landed** — PR #9, squash commit `f1b3a15` "feat(stt): transcription has no default
  model (#9)" on `main`, after `301cf43` and before the three TTS fixes (#10, #11, #12).
  The OpenSpec store and `scripts/openspec-validate.sh` did not exist at landing; this
  backfill is the change that validates strict under CLI 2.2.0 for it.
