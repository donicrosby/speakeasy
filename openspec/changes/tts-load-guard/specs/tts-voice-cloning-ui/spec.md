## MODIFIED Requirements

### Requirement: The Reverb engine loads in the background and reports readiness

`start_tts()` SHALL load the engine on a daemon thread after Whisper and Moonshine, never on the startup path, and start at most one such loader, which holds `tts_lock` as `tts-load-guard` requires. The TTS state SHALL be `disabled` (setting false, or `reverb_tts` not installed: no thread is started), `loading` (from the spawn), `ready` (engine and voice store published, store first) or `error` (the load raised; the detail is logged, never returned). Readiness MUST NOT wait on the thread.

#### Scenario: ready reports loading while TTS boots
- **WHEN** `tts=None`, `tts_state="loading"` and `GET /health/ready` is called
- **THEN** the response includes `"tts": "loading"` and returns 200 immediately, without blocking on the TTS thread
- **AND** proved by `test_ready_reports_loading_while_tts_boots` in `tests/test_tts.py`

#### Scenario: TTS disabled when extra not installed
- **WHEN** `reverb_tts` is absent from `sys.modules` and `start_tts()` is called
- **THEN** `tts_state` is `"disabled"`, no background thread is started and `tts` remains `None`
- **AND** `GET /health/ready` still answers with `"tts": "disabled"` and transcription still answers 200
- **AND** proved by `test_tts_disabled_on_import_error` in `tests/test_tts.py`

#### Scenario: ready reports error state
- **WHEN** `tts=None`, `tts_state="error"` and `GET /health/ready` is called
- **THEN** the response includes `"tts": "error"`
- **AND** a TTS endpoint called afterwards answers 503 with the fixed error message, never the stored detail
- **AND** proved by `test_ready_reports_error_state` in `tests/test_tts.py`

#### Scenario: a second start spawns no second loader
- **WHEN** `start_tts()` is called again while a load is in flight (or after it is ready)
- **THEN** no second thread is spawned and `tts_state` is left as it was
- **AND** proved by `test_start_tts_is_idempotent` in `tests/test_tts.py`

#### Scenario: the loader publishes the voice store before the engine
- **WHEN** `_load_tts()` completes
- **THEN** `voices_store` and `tts` are both set, `tts_state` is `"ready"` and `tts_error` is `None`, so a request that passes the `tts is None` gate always sees a live store
- **AND** proved by `test_load_tts_publishes_engine_store_and_state` in `tests/test_tts.py`

#### Scenario: a failed load sets the error state
- **WHEN** `ReverbEngine(...)` raises inside `_load_tts()`
- **THEN** the call does not raise, `tts_state` is `"error"`, `tts` and `voices_store` stay `None` and the exception text is kept in `tts_error` for the log only
- **AND** proved by `test_load_tts_failure_sets_error_state` in `tests/test_tts.py`

#### Scenario: ready answers at once while the loader waits on the lock
- **WHEN** the loader is waiting on `tts_lock` behind a VoxCPM2 load that has published ready and `GET /health/ready` is called
- **THEN** the response is 200 at once with `"tts": "loading"` and `"voxcpm2": "ready"`, and the endpoint took no lock
- **AND** proved by `test_ready_answers_while_the_loader_waits` in `tests/test_tts_load_guard.py`
