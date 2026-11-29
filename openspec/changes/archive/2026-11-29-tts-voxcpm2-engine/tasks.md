# VoxCPM2 as a second TTS engine — tasks

Nine coder slices in dependency order; each produced a conventional commit on
its branch, each branch starting from the previous slice's merge. Every box is
ticked: the slices are on `main`.

- [x] c1 — Dependencies (`build/tts-voxcpm-extra`): the `tts-voxcpm` extra and the ten lock overrides in `pyproject.toml` and `uv.lock`; `--extra tts-voxcpm` and the sanity-step import in `Dockerfile.cuda` and `Dockerfile.rocm`; `tests/test_lock_default.py` (existing, plus `test_voxcpm2_extra_excludes_supply_chain_leaks`), `tests/test_images.py` (new).
- [x] c2 — Engine class (`feat/voxcpm2-engine`): `VoxCPM2Engine` in `src/speakeasy/engines.py`; `tests/test_voxcpm2_engine.py`.
- [x] c3 — Voice store (`feat/voxcpm2-voice-store`): `ReferenceVoiceStore` in `src/speakeasy/voices.py`; `tests/test_voxcpm2_store.py`.
- [x] c4 — Lifecycle (`feat/voxcpm2-lifecycle`): the VoxCPM2 settings in `src/speakeasy/config.py`; states, load, unload, the shared lock, readiness and models in `src/speakeasy/server.py`; `tests/test_voxcpm2_api.py` (lifecycle half), `tests/test_config.py` (the defaults scenario).
- [x] c5 — Speech (`feat/voxcpm2-speech`): speech routing, validation and encoding in `src/speakeasy/server.py`; `tests/test_voxcpm2_api.py` (speech half).
- [x] c6 — Clone routes (`feat/voxcpm2-clone-routes`): clone create, delete and the listing for both engines in `src/speakeasy/server.py`; `tests/test_voxcpm2_api.py` (clone half).
- [x] c7 — Web UI (`feat/voxcpm2-web-ui`): `src/speakeasy/static/index.html`, `src/speakeasy/static/app.js`, `src/speakeasy/static/style.css`; `tests/test_ui.py`.
- [x] c8 — Docs (`docs/voxcpm2-and-spike-005`): `README.md`, `README.docker.md`, `spikes/005-voxcpm2-rocm/` (imported from `ref/voxcpm2/`), `scripts/tts_roundtrip.py` (extended with `--engine` and `--cfg`); the Docker sanity steps, run by hand at landing.
- [x] c9 — Model required (`feat/voxcpm2-model-required`): the model listing check, `model` required on `SpeechRequest` and clone-create, `voice` `max_length=64`, disabled → unlisted → 404 in `src/speakeasy/server.py`; the engine selector hiding `voxcpm2` when disabled in `src/speakeasy/static/app.js`; `model` on every speech request in `README.md` and `scripts/tts_roundtrip.py`; `tests/test_voxcpm2_api.py` (model listing, voice cap, disabled-unlisted scenarios), `tests/test_tts.py` (Reverb model scenarios), `tests/test_ui.py` (the selector hides when disabled). Reviewed as a delta review on top of the lane review in flight.
- [x] Landed on `main` — the repository history shows the lane as the squash commit `301cf43`, "feat(tts): VoxCPM2 as a second TTS engine; model is required and listed" (#8).
