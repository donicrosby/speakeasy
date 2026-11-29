# Tasks: tts-voice-cloning-ui

Backfill of a landed feature: every slice is on main, so every box is ticked.
The branch for all seven coder slices was `feat/tts-voice-cloning-ui`.

- [x] Slice 1 — tasks 1–2: TTS settings and `ReverbEngine` — `src/speakeasy/config.py`, `src/speakeasy/engines.py`; tests `tests/test_config.py`, `tests/test_tts.py` (engine unit tests) — branch `feat/tts-voice-cloning-ui`
- [x] Slice 2 — task 3: `VoiceStore` on disk — `src/speakeasy/voices.py`; tests `tests/test_voices.py` — branch `feat/tts-voice-cloning-ui`
- [x] Slice 3 — tasks 4–5: lifespan, TTS state, `GET /v1/audio/voices` — `src/speakeasy/server.py`; tests `tests/test_tts.py` (state, list) — branch `feat/tts-voice-cloning-ui`
- [x] Slice 4 — task 6: `POST /v1/audio/speech` and the encode helpers — `src/speakeasy/server.py`; tests `tests/test_tts.py` (speech scenarios) — branch `feat/tts-voice-cloning-ui`
- [x] Slice 5 — task 7: `POST`/`DELETE /v1/audio/voices` and the decode helper — `src/speakeasy/server.py`; tests `tests/test_tts.py` (clone/delete scenarios) — branch `feat/tts-voice-cloning-ui`
- [x] Slice 6 — tasks 8–9: the static page — `src/speakeasy/static/index.html`, `app.js`, `style.css`; `src/speakeasy/server.py` (mount, `/` route, CSP); tests `tests/test_ui.py` — branch `feat/tts-voice-cloning-ui`
- [x] Slice 7 — tasks 10–12: images, docs, round-trip script — `Dockerfile.cuda`, `Dockerfile.rocm`, `README.md`, `README.docker.md`, `scripts/tts_roundtrip.py`; existing suite plus the Docker sanity step (manual) — branch `feat/tts-voice-cloning-ui`
- [x] Landed — PR #6 `91dc165` "feat(tts): Reverb TTS engine, voice cloning API and web UI", amended by PR #7 `c20645e` "fix(tts): a clone deleted mid-request is never a 500". Gates run per slice: `pre-commit run --all-files`; `uv run --frozen --extra cpu --extra tts pytest tests/ -q`; CI's no-extras job `UV_PROJECT_ENVIRONMENT="$PWD/.venv-ci" uv sync --frozen --all-groups && UV_PROJECT_ENVIRONMENT="$PWD/.venv-ci" uv run --frozen pytest tests/ -q`; on the built images, the Docker sanity step that imports `reverb_tts` (cuda and rocm) and the real-GPU round trip `scripts/tts_roundtrip.py` (ROCm; the CUDA run was the open assumption, risk 1). This backfill itself passes `scripts/openspec-validate.sh` (--strict).
