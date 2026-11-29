# tts-load-guard Specification

## Purpose

One model load at a time in one server process: the Reverb startup loader and the VoxCPM2 lazy
loader both hold the TTS lock through their construction and publish, a load that must wait logs
the wait instead of failing, no request waits on that lock while the engine it asks for is
loading, and the lock order against the VoxCPM2 state lock. This is the contract moved from the
prose spec `docs/specs/tts-load-guard.md` (v1.3); the verified facts, the lock-ownership
analysis, the race analysis and the accepted serialisation cost are in `design.md`.

## ADDED Requirements

### Requirement: One model load at a time

The startup loader (`_load_tts`) SHALL acquire `tts_lock` before it constructs the Reverb engine and release it in a `finally` on every exit — success, error or unexpected exception. The three publish assignments (`voices_store`, `tts`, `tts_state`) SHALL be the last statements under the lock and the success log SHALL run after the release. The lazy loader holds the same lock for its construction and publish (tts-voxcpm2-engine), so no two model constructions overlap in one process.

#### Scenario: The startup load holds the lazy loader at the lock

- **WHEN** the startup loader is inside a constructor that blocks on an event and a VoxCPM2 speech request starts the lazy loader
- **THEN** the request answers 503 and the lazy loader's constructor is not entered while the startup constructor is held: it records zero entries, and a non-blocking `tts_lock.acquire(blocking=False)` from the test thread fails — the lock is still held
- **AND** once the event is set the startup loader finishes and releases the lock, and the lazy loader acquires it and enters its constructor exactly once
- Proved by `test_startup_load_holds_the_lazy_loader` in `tests/test_tts_load_guard.py` (new with this change).

#### Scenario: A failed startup load releases the lock

- **WHEN** the startup loader's constructor raises `RuntimeError("boom")`
- **THEN** `tts_state` is `"error"`, the error is logged as before, and `tts_lock` is not held afterwards: a non-blocking acquire from the test thread succeeds
- **AND** the lazy loader, already waiting on the lock, acquires it and completes its load
- Proved by `test_failed_startup_load_releases_the_lock` in `tests/test_tts_load_guard.py`.

#### Scenario: After the startup load both engines work as before

- **WHEN** the startup load has completed
- **THEN** a VoxCPM2 request loads and generates as before, and a Reverb request generates as before, the two serialised under `tts_lock`
- Proved by `test_speech_voxcpm2_routing`, `test_voxcpm2_state_transitions`, `test_voxcpm2_response_formats` and `test_shared_tts_lock_serialises_both_engines` in `tests/test_voxcpm2_api.py`, and `test_engine_lock_serialises_calls` in `tests/test_tts.py` (all existing).

### Requirement: A load that waits for the TTS lock logs the wait

Both loaders SHALL detect the wait with one non-blocking probe on `tts_lock`, `acquire(blocking=False)`: a successful probe means the lock is held and the loader MUST NOT acquire again; a failed probe SHALL log one info line naming the load that waits, block on `tts_lock` timed on `time.monotonic()`, then log one line with the wait in seconds to one decimal. Neither loader SHALL fail, skip or time out while waiting; the lines SHALL carry no error, warning or stack trace.

#### Scenario: The lazy loader logs its wait and its acquired line

- **WHEN** the lazy loader's probe fails because the startup loader holds `tts_lock`
- **THEN** one info line naming the waiting load (the VoxCPM2 engine) and the current state precedes its block, and after it acquires the lock one line carries the wait duration in seconds to one decimal place, a positive number
- **AND** no warning, error or stack trace is logged for the wait
- Proved by `test_lazy_loader_logs_its_wait` in `tests/test_tts_load_guard.py`.

#### Scenario: The startup loader logs the same two lines

- **WHEN** the VoxCPM2 load has taken `tts_lock` first and the startup loader's probe fails
- **THEN** the startup loader logs its wait line naming the Reverb load and the current state, blocks until the VoxCPM2 load releases the lock, and then logs one line with its wait duration in seconds to one decimal place
- **AND** the wait line is observed before the VoxCPM2 load is allowed to finish, so it is a fact the test saw and not a scheduling race
- Proved by `test_startup_loader_logs_its_wait` in `tests/test_tts_load_guard.py`.

### Requirement: No request waits on the TTS lock while the engine it asks for is loading

Every speech route, Reverb or VoxCPM2, one-shot or streaming, SHALL answer its loading 503 before `tts_lock` is touched, so no request waits on the lock while the engine it asks for is constructing; after the publish a request MAY wait the few statements left under the lock, never the construction. A request whose engine is ready SHALL wait on `tts_lock` for as long as another thread holds it — the rest of another engine's load included — and no gate SHALL be added to the VoxCPM2 route.

#### Scenario: While no engine is ready, every speech route answers 503 without the lock

- **WHEN** the startup load is blocked inside its constructor and a Reverb speech request, a VoxCPM2 speech request and a streaming request are each sent from its own thread with its own `TestClient(server.app)` and a bounded join
- **THEN** every response is a 503 with its engine's fixed loading reason, every thread joins before the deadline, and after all responses arrive a non-blocking `tts_lock.acquire(blocking=False)` from the test thread fails — the lock is still held by the startup constructor
- **AND** every release event is set in a `finally`, so a missing gate unblocks the parked route, the process exits, and the suite fails instead of hanging
- **AND** `GET /health` answers 200 `{"status": "ok"}` and `GET /health/ready` answers at once with `"tts": "loading"` — neither endpoint takes any lock
- Proved by `test_no_request_waits_while_an_engine_loads` and `test_health_answers_while_an_engine_loads` in `tests/test_tts_load_guard.py`.

#### Scenario: A ready engine's request waits out the rest of another engine's load

- **WHEN** the VoxCPM2 load takes `tts_lock` first, publishes ready and releases, and the startup loader then constructs Reverb under the lock with its fake constructor held on an event
- **THEN** a VoxCPM2 speech request, sent from its own thread only after the fake Reverb constructor signals entry, does not answer while the constructor is held and answers 200 once the event is set — never the Reverb loading 503
- **AND** the order is a fact the test saw: the VoxCPM2 load completes first, then the startup loader's wait line (the scenario The startup loader logs the same two lines), then the lock; the event is set in a `finally` and every thread joins before the deadline
- **AND** a stream sent in that stretch begins its audio that much later, as the one-shot does
- Proved by `test_ready_engine_request_waits_out_another_load` in `tests/test_tts_load_guard.py`.

### Requirement: The TTS lock is taken before the VoxCPM2 state lock

A thread that holds `tts_lock` MAY take `voxcpm2_state_lock`; a thread that holds `voxcpm2_state_lock` MUST NOT take `tts_lock`. Neither loader SHALL take `voxcpm2_state_lock`: the startup loader takes `tts_lock` alone, and the lazy loader takes `tts_lock` alone, after the single-flight check-and-set has released the state lock.

#### Scenario: The only path through both locks takes tts_lock first

- **WHEN** every path of `src/speakeasy/server.py` that takes both locks is enumerated
- **THEN** it is `_voxcpm2_under_lock`, called with `tts_lock` held by the one-shot VoxCPM2 route and by the streaming generating thread, which may call `_ensure_voxcpm2_loading()` and take `voxcpm2_state_lock`; no path takes `voxcpm2_state_lock` and then `tts_lock` while holding it
- **AND** that path completes without deadlock while a load is restarted under `tts_lock`
- Proved by `test_voxcpm2_state_recheck_under_lock` in `tests/test_voxcpm2_api.py` for the path, and by review of the two loaders in `src/speakeasy/server.py`; no test asserts the absence of the reverse order.
