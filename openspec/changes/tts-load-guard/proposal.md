# Proposal: tts-load-guard

## Why

Two model loads can run at once in one server process. The Reverb startup loader (`_load_tts`)
constructs its engine without `tts_lock`, while the first VoxCPM2 request's lazy loader
constructs under that lock (`src/speakeasy/server.py:185-207` against `320-341`); nothing stops
the two constructions from overlapping, and on the owner's contested box that is a way to topple
the system. The owner settled it, 2026-11-28: "Yes prevent overlapping loads to not topple the
system", and on the cost, "Yes let it just log that it's slow this is indeed a contested
box....". The wait this adds is bounded by the measurements in `design.md` §1 and was accepted
with those words.

## What Changes

- `_load_tts` takes `tts_lock` before it constructs the Reverb engine and the voice store and
  releases it in a `finally` on every exit; the three publish assignments are the last statements
  under the lock and the success log runs after the release.
- Both loaders detect a wait with one non-blocking probe on `tts_lock`; a loader that must wait
  logs one info line naming the load, blocks, and logs the wait in seconds to one decimal once it
  has the lock. Neither fails, skips or times out.
- `_load_voxcpm2` takes `tts_lock` once per load by that probe and releases it in a `finally`;
  its error state is published under the same holding. Today its error path takes the lock a
  second time (`server.py:332`); that second acquire goes.
- No route changes. Every speech route already answers its loading 503 before the lock is
  touched; the single-flight helper, the idle-unload tick's non-blocking acquire, the 503 reason
  texts, the streaming contract and the API are untouched, and no gate is added to the VoxCPM2
  route.
- Tests: `tests/test_tts_load_guard.py` is new — the six scenarios of the contract on
  `sys.modules` fakes with events, no GPU, no download; the existing suite stays green.
- Removes: `docs/specs/tts-load-guard.md`, the prose spec this change replaces. No setting, no
  endpoint and no dependency is removed; the one code path removed is the lazy loader's second
  `with tts_lock` on its error path.

### Non-goals

- Changing the unload tick, the 503 reason texts, the streaming contract, or the API.
- Changing what either loader constructs or how either load is triggered; replacing what the lazy
  loader constructs belongs to another lane, and this change sits below it at the two loaders.
- New settings, new dependencies, any change to `pyproject.toml`, `uv.lock` or a Dockerfile.
- Removing the serialisation cost: a request for a ready engine waits out the rest of another
  engine's load, by design and by the owner's acceptance.

## Impact

- New capability `tts-load-guard` (no main spec before this change), four requirements ADDED:
  One model load at a time; A load that waits for the TTS lock logs the wait; No request waits on
  the TTS lock while the engine it asks for is loading; The TTS lock is taken before the VoxCPM2
  state lock.
- Landed features whose requirements this change MODIFIES (none REMOVED):
  - tts-voxcpm2-engine — "The loader takes the TTS lock for the load and publishes the engine
    under it": the lock is taken once per load by the probe and released in a `finally`; one
    scenario added beside the kept one.
  - tts-voxcpm2-engine — "VoxCPM2 unloads after the idle period": text unchanged, one scenario
    added (the tick while the startup loader holds the lock).
  - tts-voice-cloning-ui — "The Reverb engine loads in the background and reports readiness": one
    clause records that the loader holds `tts_lock` as the new capability requires; one scenario
    added beside the six kept ones.
- Landed features it relies on without altering: tts-streaming (the generating thread owns
  `tts_lock` after the gate and the handler never takes it — "One generating thread owns the
  engine lock for a stream"; its idle-unload requirement is untouched); tts-voxcpm2-engine's
  single-flight, locked-protocol, re-check and 503 requirements, cited not changed.
  transcription-no-default-model and tts-speech-samples are not touched.
- Code: `src/speakeasy/server.py` only — `_load_tts` and `_load_voxcpm2`. Both images (cuda and
  rocm) carry it; the real-model check on the built image is a landing step.
- Docs: `docs/specs/tts-load-guard.md` is deleted; the README changes nothing (no setting, route
  or body changes).
- Tests: `tests/test_tts_load_guard.py` new; `tests/test_tts.py`, `tests/test_voxcpm2_api.py` and
  `tests/test_tts_streaming.py` unchanged. 391 is the count before the change; the landing reports
  the count it got.
