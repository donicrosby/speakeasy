## MODIFIED Requirements

### Requirement: The loader takes the TTS lock for the load and publishes the engine under it

`_load_voxcpm2()` SHALL import inside the function, take `tts_lock` once per load, by the probe of `tts-load-guard` (model construction is not thread-safe), construct `VoxCPM2Engine`, publish it, set `voxcpm2_last_used = time.monotonic()` (the idle clock starts at the ready transition) and the state `ready`, then release in a `finally`. While it waits behind a Reverb load or take the state is `loading`. It MUST NOT create the store or touch the state lock after the check-and-set.

#### Scenario: The loader publishes the engine and starts the idle clock at ready

- **WHEN** `_load_voxcpm2()` completes with a stale `voxcpm2_last_used` from before the load
- **THEN** the state is `ready`, the engine is published, and `voxcpm2_last_used` was reset to the moment of the ready transition
- Proved by `test_voxcpm2_timer_skips_after_load` and `test_voxcpm2_state_transitions` in `tests/test_voxcpm2_api.py`.

#### Scenario: A failed load publishes the error state under the load's one holding

- **WHEN** the lazy loader's construction raises inside `tts_lock`
- **THEN** the state is `error`, the engine global is `None`, and the lock is not held afterwards: a non-blocking acquire from the test thread succeeds
- **AND** the lock was taken once for the load — the error state was written under the load's own holding and the `finally` released it, not a second `with tts_lock`
- Proved by `test_voxcpm2_load_failure_sets_error` in `tests/test_voxcpm2_api.py` for the state and `test_failed_lazy_load_releases_the_lock` in `tests/test_tts_load_guard.py` for the holding.

### Requirement: VoxCPM2 unloads after the idle period

Only VoxCPM2 speech SHALL bump `voxcpm2_last_used`, under `tts_lock`. A daemon timer every 15 s SHALL unload — drop the model, empty the accelerator cache, collect, set `not_loaded` — only when the state is `ready`, `now - last_used` exceeds `tts_voxcpm_idle_seconds`, and `tts_lock` is taken without waiting; otherwise the tick skips. `0` disables the timer; the store survives.

#### Scenario: idle unload

- **WHEN** the timer ticks with the state `ready` and a last-used time older than `tts_voxcpm_idle_seconds`
- **THEN** the model is unloaded (`unload()` called once), `torch.cuda.empty_cache()` is called, and the state is `"not_loaded"`
- Proved by `test_voxcpm2_idle_unload` in `tests/test_voxcpm2_api.py`.

#### Scenario: idle unload with tts_voxcpm_idle_seconds=0

- **WHEN** `tts_voxcpm_idle_seconds` is 0 and the timer tick runs with a stale last-used time
- **THEN** nothing is unloaded and the state stays `"ready"`
- **AND** startup with idle 0 starts no timer thread at all; the engine stays loaded indefinitely
- Proved by `test_voxcpm2_idle_unload_disabled` in `tests/test_voxcpm2_api.py`.

#### Scenario: unload skips when a request holds the lock

- **WHEN** the timer tries to acquire `tts_lock` with `blocking=False` and fails because a request holds it
- **THEN** the tick does not block and does not unload; the next cycle tries again and the running request completes normally
- Proved by `test_voxcpm2_unload_skips_under_request` in `tests/test_voxcpm2_api.py`.

#### Scenario: unload timer skips while a load is in flight

- **WHEN** the state is `loading` (the loader in its pre-`tts_lock` phase, the lock free) and `voxcpm2_last_used` is older than the timeout
- **THEN** the tick skips: the state is not clobbered to `not_loaded`, a subsequent speech request still sees `loading` and returns the loading 503, and `/health/ready` still reports `loading`
- Proved by `test_voxcpm2_timer_skips_during_load` in `tests/test_voxcpm2_api.py`.

#### Scenario: unload timer skips just after a load completes

- **WHEN** the timer ticks immediately after a load completes with a last-used time stale from before it (older than the timeout, no speech since)
- **THEN** the engine is not unloaded: the loader set `voxcpm2_last_used` at the ready transition under `tts_lock`, so the idle clock restarted and no reload thrash occurs
- Proved by `test_voxcpm2_timer_skips_after_load` in `tests/test_voxcpm2_api.py`.

#### Scenario: A tick outside ready has nothing to unload

- **WHEN** the timer ticks with a stale last-used time in `disabled`, `not_loaded`, `loading` or `error`
- **THEN** the engine is not unloaded and the state is left exactly as it was
- Proved by `test_voxcpm2_unload_tick_noop_outside_ready` in `tests/test_voxcpm2_api.py`.

#### Scenario: The tick skips while the startup loader holds the lock

- **WHEN** the startup loader holds `tts_lock`, `tts_voxcpm_idle_seconds > 0` and `voxcpm2_state` is `not_loaded` or `loading`, and `_voxcpm2_unload_tick()` is called from the test thread
- **THEN** its `acquire(blocking=False)` returns `False`, the tick returns at once, `voxcpm2_state` is unchanged and the lock is still held after the tick returns; the next tick, 15 seconds later, tries again
- Proved by `test_unload_tick_skips_while_the_startup_loader_holds_the_lock` in `tests/test_tts_load_guard.py`.
