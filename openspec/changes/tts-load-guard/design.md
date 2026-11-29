# Design: tts-load-guard

The contract — every requirement and every scenario — lives in `specs/tts-load-guard/spec.md`
(the new capability), `specs/tts-voxcpm2-engine/spec.md` and `specs/tts-voice-cloning-ui/spec.md`
(the modified requirements of two landed capabilities) and nowhere else. This file is the
narrative behind it: the goals, the owner's decision, the facts with their sources, what each
caller sees during the startup load, the lock-ownership analysis per code region, the race
analysis, the ruling index, the risks, the gate and the revision history. The codes (G1–G5,
S1–S6, F1–F13) are the ones the prose spec was written with; they name the paragraphs of this
narrative and appear in no requirement.

Conversion of `docs/specs/tts-load-guard.md`, spec v1.3, read whole. Its facts were read at
`main` `4639466`; this record re-read them at the worktree's HEAD `697cede`, where
`git diff --stat 4639466..HEAD -- src/ tests/` is empty, so every line number below is the same
at both commits.

## 1. Goals and non-goals

### Goal

The startup loader (`_load_tts`) holds `tts_lock` for its construction and publish, and releases
it on every exit, as the lazy loader (`_load_voxcpm2`) already does. No two model constructions
overlap in one process.

### Non-goals

- Changing the unload tick, the 503 reason texts, the streaming contract, or the API.
- Changing what either loader constructs or how either load is triggered: replacing what the lazy
  loader constructs belongs to another lane. This change sits at the two loaders, below that lane.
- New settings, new dependencies, any change to `pyproject.toml`, `uv.lock` or a Dockerfile: the
  change is two functions of `src/speakeasy/server.py` and their tests.

One finding on the prose, recorded here and not resolved by changing its contract: §1 lists "the
lazy loader" among the non-goals, and §10 and G2 then change one respect of it — how it takes
`tts_lock`: once per load, by the probe, released in a `finally`, its error state published under
that same holding. The delta follows the specific rulings (G2, §7, §10); everything else about the
lazy loader is unchanged.

### Serialisation cost (accepted)

With the guard, a VoxCPM2 request in the first seconds after a cold start waits for the rest of
the Reverb load before its own load begins. The owner accepted this: "Yes prevent overlapping
loads to not topple the system" and "Yes let it just log that it's slow this is indeed a
contested box...." On this deployment's box with the weights on the volume, a Reverb cold-start
load took 6.9 s and 10.8 s, and a VoxCPM2 first-request load took 30.4 s; a VoxCPM2 request that
arrives inside the Reverb load waits out the rest of that load — at most about 7 to 11 s that
night — before its own load begins. When the VoxCPM2 load takes the lock first, a VoxCPM2 request
that arrives during the Reverb construction waits for the rest of that construction — at most
about 7 to 11 s that night — before generating begins; a stream in that stretch begins its audio
that much later. A Reverb request whose engine is ready waits out the rest of a VoxCPM2 load — a
stream in that stretch begins its audio that much later — as it does without the guard. A first
start on a box without the weights is longer and is unverified. The measurement: read the two
`loaded in %.1fs` log lines on a cold start, once with the weights on the volume (construction
only) and once without (download and construction). The durations are UNVERIFIED here (§8).

## 2. Owner's decision

The owner's message of 2026-11-28, verbatim:

> Yes prevent overlapping loads to not topple the system

And on the cost, quoted by the prose in §1 beside the first:

> Yes let it just log that it's slow this is indeed a contested box....

UNVERIFIED — both quotes are copied from the prose spec (§1 and §2) and were not checked against
the owner's message; the check is the lane brief on the board or the message itself. The config
requires a quote to be checked before it is written; these are marked until that check is made.

| #  | His words                                                  | What it settles                                                                                                                                               |
|----|------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------|
| G1 | "Yes prevent overlapping loads to not topple the system"   | The startup loader takes `tts_lock` (the requirement One model load at a time).                                                                                |
| G2 | "Yes let it just log that it's slow this is indeed a contested box...." | A load that waits logs it at info and never fails (the requirement A load that waits for the TTS lock logs the wait); the serialisation cost of §1 is accepted. |

## 3. Verified facts

### VERIFIED — speakeasy `main` `4639466`, re-read at `697cede`

- **F1 — Three locks.** `server.py:112-114` — `tts_lock = threading.Lock()` serialises inference across both engines. `voxcpm2_state_lock = threading.Lock()` guards the lazy loader's single-flight check-and-set. `voxcpm2_create_lock = threading.Lock()` serialises clone-create. This spec is about the first two; the third never meets `tts_lock` and is unchanged.

- **F2 — Startup loader (`_load_tts`).** `server.py:185-207` — constructs `ReverbEngine` and `VoiceStore`, publishes them, sets `tts_state = "ready"`. Does not take `tts_lock`. The error path sets `tts_state = "error"` and logs at line 207.

- **F3 — Startup thread is daemon.** `server.py:164-182` — `start_tts()` spawns `_load_tts` on a daemon thread (line 182).

- **F4 — Lazy loader (`_load_voxcpm2`).** `server.py:320-341` — acquires `tts_lock` at line 324, constructs `VoxCPM2Engine`, publishes it, sets `voxcpm2_state = "ready"`, bumps `voxcpm2_last_used`. The error path acquires `tts_lock` again at line 332, sets `voxcpm2_state = "error"`, and logs at line 335.

- **F5 — Lazy load trigger.** `server.py:300-317` — `_ensure_voxcpm2_loading()` takes `voxcpm2_state_lock` (line 308), transitions `not_loaded` → `loading` and spawns the loader thread (lines 309-313). Returns a 503 for `not_loaded` and `loading`. Never takes `tts_lock`.

- **F6 — Reverb speech gate.** `server.py:858-872` — `_speech_reverb` calls `_reverb_prepare` (line 860), which calls `tts_unavailable()` (line 881 of `_reverb_prepare`, at lines 875-907). `tts_unavailable()` (lines 210-219) returns a 503 when `tts is None`. `tts_lock` is taken at line 866, after the gate.

- **F7 — VoxCPM2 speech gate.** `server.py:948-986` — `_speech_voxcpm2` calls `_voxcpm2_prepare` (line 952), which calls `_ensure_voxcpm2_loading()` (line 997 of `_voxcpm2_prepare`, at lines 989-1054). That returns a 503 for `not_loaded` and `loading`. `tts_lock` is taken at line 959, after the gate.

- **F8 — Streaming gates.** `server.py:910-928` — `_stream_reverb` calls `_reverb_prepare` (line 912), which gates as F6. `server.py:1072-1094` — `_stream_voxcpm2` calls `_voxcpm2_prepare` (line 1074), which gates as F7. In both, the generating thread (inside `_stream_response`, line 1166) owns `tts_lock`; the handler thread never takes it.

- **F9 — Idle-unload tick.** `server.py:351-375` — `_voxcpm2_unload_tick` acquires `tts_lock` with `blocking=False` at line 361. If the lock is held, the tick returns at once and tries again on the next interval.

- **F10 — Health endpoints.** `server.py:403-422` — `/health` returns `{"status": "ok"}`. `/health/ready` reads `tts_state` and `voxcpm2_state` at lines 420-421. Neither endpoint takes any lock.

- **F11 — Lock order evidence.** `_voxcpm2_under_lock` (lines 1057-1070) is called while `tts_lock` is held — from `_speech_voxcpm2` at line 959 (the lock is taken there; the call is line 960) and from `_stream_response` at line 1166. It may call `_ensure_voxcpm2_loading()` at line 1066, which takes `voxcpm2_state_lock` (line 308). No code path takes `voxcpm2_state_lock` and then `tts_lock` while holding it.

- **F12 — `_load_tts` never takes `voxcpm2_state_lock`.** `server.py:185-207` — the body touches no lock. The change (G1) adds only `tts_lock`; it does not add `voxcpm2_state_lock`.

- **F13 — `_load_voxcpm2` never takes `voxcpm2_state_lock`.** `server.py:320-341` — the body touches only `tts_lock`.

- **F14 — Startup order.** `server.py:158-161` — the lifespan calls `start_tts()` (which spawns the loader thread at line 182), then `start_voxcpm2()`, then yields; the server accepts requests only after the yield. The startup loader's probe therefore precedes any request in the common case; the window between the spawn and the probe is the only way a first-request VoxCPM2 load takes the lock first (§6, continuation 2).

### VERIFIED — the store and the suite (read at `697cede`)

- The five landed main specs sit under `openspec/specs/`: transcription-no-default-model, tts-speech-samples, tts-streaming, tts-voice-cloning-ui, tts-voxcpm2-engine. No main spec covers a load guard; `openspec/changes/` held only the archive before this change.
- Every existing test the delta cites by name exists (grep of `tests/`): `test_voxcpm2_state_recheck_under_lock`, `test_voxcpm2_load_failure_sets_error`, `test_voxcpm2_timer_skips_after_load`, `test_voxcpm2_state_transitions`, `test_speech_voxcpm2_routing`, `test_voxcpm2_response_formats`, `test_shared_tts_lock_serialises_both_engines`, `test_engine_lock_serialises_calls`, `test_ready_reports_loading_while_tts_boots`, `test_start_tts_is_idempotent`, `test_load_tts_publishes_engine_store_and_state`, `test_load_tts_failure_sets_error_state`, and the six idle-unload tests the kept scenarios name. `tests/test_tts_load_guard.py` does not exist; every test name the new scenarios cite is new and collides with no existing name.
- The idle-unload tick's non-blocking acquire is already a requirement in two landed specs: tts-voxcpm2-engine "VoxCPM2 unloads after the idle period" and tts-streaming "The idle unload is skipped while a stream holds the lock". The guard adds one scenario to the first and nothing to the second.

## 4. What each caller sees during the startup load

**Reverb speech request.** The gate in `_reverb_prepare` calls `tts_unavailable()` before `tts_lock` is touched. While the startup loader holds the lock and `tts_state` is `"loading"`, `tts` is `None` and the request answers 503 with the fixed loading reason — no Reverb request waits on the lock for the Reverb construction. Between the publish of the loaded engine and the release of the lock a request may wait the few statements that remain under the lock, never the construction.

**VoxCPM2 speech request.** `_voxcpm2_prepare` calls `_ensure_voxcpm2_loading()` under `voxcpm2_state_lock`, transitions the state to `"loading"`, spawns the loader thread, and answers 503. The request thread never waits on the lock. The loader thread then blocks on `tts_lock` until the startup loader releases it — the log line of G2 records that wait. When the startup loader loses the acquire race to a first-request VoxCPM2 load, it probes and logs the wait (G2) and blocks until the VoxCPM2 load finishes; Reverb answers its loading 503 throughout. When the VoxCPM2 load takes the lock first, publishes ready and releases, the startup loader then constructs Reverb under the lock; a VoxCPM2 request that arrives in that stretch passes every gate and waits on the lock for the rest of the Reverb construction — at most about 7 to 11 s that night — before generating begins; a stream in that stretch begins its audio that much later.

**Streaming request.** The gate runs before the generating thread starts, as for the non-streaming routes. A Reverb stream answers 503 through `_reverb_prepare` while Reverb is not ready; a VoxCPM2 stream answers 503 through `_voxcpm2_prepare` while VoxCPM2 is not ready — in the mirrored continuation above, it waits instead. The generating thread that would own `tts_lock` is never started until the gate passes.

**Idle-unload tick.** `_voxcpm2_unload_tick` calls `tts_lock.acquire(blocking=False)` — the lock is held, so the acquire returns `False` at once and the tick returns. The tick changes nothing. The next tick, 15 seconds later, tries again.

**Health endpoints.** `/health` returns `{"status": "ok"}` as always. `/health/ready` reports `tts_state: "loading"` and `voxcpm2_state: "not_loaded"` (or `"loading"` if the lazy loader was triggered); in the mirrored continuation voxcpm2 reports `"ready"` while `tts_state` is still `"loading"`. Neither endpoint touches any lock.

## 5. Lock ownership per code region

| Region (lines at `4639466` and `697cede`)   | Locks taken today                                                                                       | Locks taken with the guard                                                                                           | Evidence  |
|---------------------------------------------|---------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------|-----------|
| `tts_lock`, `voxcpm2_state_lock`, `voxcpm2_create_lock` created, 112-114 | —                                                                                         | unchanged                                                                                                            | F1        |
| `_ensure_voxcpm2_loading`, 300-317          | `voxcpm2_state_lock` (308); never `tts_lock`                                                            | unchanged                                                                                                            | F5        |
| `_load_voxcpm2`, 320-341                    | `tts_lock` at 324 for the body; a second `with tts_lock` at 332 on the error path; no `finally`         | `tts_lock` once per load, by the probe, released in a `finally`; the error state under that same holding; never `voxcpm2_state_lock` | F4, F13, prose §10 |
| `_load_tts`, 185-207                        | none                                                                                                    | `tts_lock` before the construction, released in a `finally`; never `voxcpm2_state_lock`                              | F2, F12, G1 |
| `_voxcpm2_unload_tick`, 351-375             | `tts_lock.acquire(blocking=False)` at 361                                                               | unchanged                                                                                                            | F9        |
| `/health`, `/health/ready`, 403-422         | none                                                                                                    | unchanged                                                                                                            | F10       |
| `_speech_reverb` / `_reverb_prepare`, 858-907 | `tts_lock` at 866, after the gate at 881                                                              | unchanged                                                                                                            | F6        |
| `_speech_voxcpm2` / `_voxcpm2_prepare`, 948-1054 | `tts_lock` at 959, after the gate at 997; `_voxcpm2_under_lock` may take `voxcpm2_state_lock` via 1066 → 308 | unchanged                                                                                                            | F7, F11   |
| `_stream_reverb`, `_stream_voxcpm2`, `_stream_response`, 910-928, 1072-1094, 1150+ | the generating thread takes `tts_lock` at 1166 after the gate; the handler never | unchanged                                                                                                            | F8        |
| clone-create (`voxcpm2_create_lock`)        | never `tts_lock`                                                                                        | unchanged                                                                                                            | F1        |

Why the loaders hold the lock: model construction is not thread-safe, and on the owner's
contested box two constructions at once are what the guard removes. The lazy loader's reason is
already in its requirement; the startup loader's is the same.

## 6. Race analysis

The continuations, each with the thread that holds `tts_lock`, what a request for each engine
sees, and how it ends:

1. **Cold start, the startup loader wins the lock** — the common one, by F14. Reverb requests
   are gated (`tts is None`) and answer 503 without waiting. A VoxCPM2 request answers 503 from
   `_ensure_voxcpm2_loading`; its loader thread probes, fails, logs, and blocks (S1). End: the
   startup loader publishes, the `finally` releases, the lazy loader acquires, logs its duration
   and constructs once. A Reverb request that arrives between the publish and the release waits
   the few statements left under the lock.
2. **Mirrored, the VoxCPM2 load wins the lock.** The startup loader probes after a first-request
   VoxCPM2 load already holds `tts_lock`: it logs its wait and blocks; Reverb answers its loading
   503 throughout (S6's first half). The VoxCPM2 load publishes ready and releases; the startup
   loader acquires, logs its duration and constructs Reverb under the lock. A VoxCPM2 request
   that arrives in that stretch passes every gate and waits on the lock for the rest of the
   Reverb construction, then answers 200 — never the Reverb loading 503 (S6). A stream in that
   stretch begins its audio that much later. By F14 the window for this continuation is the gap
   between the thread spawn (line 182) and the loader's probe, before the server accepts
   connections; the prose keeps the continuation because its cost paragraph names it, and S6 pins
   it with events rather than leaving it to scheduling.
3. **Failure (S2).** The startup constructor raises: the error path sets `tts_state = "error"`,
   logs as before, and the `finally` releases. The lazy loader, already waiting, acquires and
   loads normally; Reverb requests answer the error 503 from then on.
4. **The tick during either load (S4).** `acquire(blocking=False)` returns `False` at line 361
   before the state is read; the tick returns, the state is untouched, and the next tick retries
   in 15 s.
5. **The publish-before-release window.** Between `tts_state = "ready"` (or `voxcpm2_state =
   "ready"`) and the `finally`'s release, a request for that engine passes the gate and blocks on
   `tts_lock` for the remaining statements. By G1 the publish assignments are the last statements
   under the lock and the success log runs after the release, so the window is the release itself.
6. **The probe's success branch.** `threading.Lock` is not reentrant: a successful
   `acquire(blocking=False)` means the loader holds the lock, and a second `acquire()` from the
   same thread would wait forever, the state stuck at `loading`. Both loaders branch on the probe
   — held, proceed; not held, log and block. The tests cover the waiting branch (S1, S6); every
   uncontended load — the existing load tests — exercises the success branch.
7. **Lock order (F11–F13).** The only path through both locks runs under `tts_lock` into
   `voxcpm2_state_lock` (`_voxcpm2_under_lock` → `_ensure_voxcpm2_loading`). The loaders take
   `tts_lock` alone, so the guard adds no order inversion.
8. **Streaming (F8).** The generating thread owns `tts_lock` and is started only after the gate;
   a stream for a ready engine waits like the one-shot (continuation 2). The handler never takes
   the lock, so the event loop is never blocked by a waiting load.

## 7. Ruling index

| #  | Ruling (prose)                                                    | Requirement (delta)                                                                                                                                                             | Scenario(s)                                                                                                                                                                                                 |
|----|-------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| G1 | The startup loader takes `tts_lock`                               | tts-load-guard — One model load at a time                                                                                                                                       | The startup load holds the lazy loader at the lock (S1); A failed startup load releases the lock (S2); After the startup load both engines work as before (S5)                                                 |
| G2 | A load that must wait logs it                                     | tts-load-guard — A load that waits for the TTS lock logs the wait                                                                                                               | The lazy loader logs its wait and its acquired line (S1); The startup loader logs the same two lines (S6)                                                                                                   |
| G3 | No request waits on `tts_lock` while the engine it asks for is loading | tts-load-guard — No request waits on the TTS lock while the engine it asks for is loading; tts-voxcpm2-engine — VoxCPM2 unloads after the idle period (the tick clause, one scenario added) | While no engine is ready, every speech route answers 503 without the lock (S3); A ready engine's request waits out the rest of another engine's load (S6); The tick skips while the startup loader holds the lock (S4) |
| G4 | The lock order is `tts_lock` → `voxcpm2_state_lock`               | tts-load-guard — The TTS lock is taken before the VoxCPM2 state lock                                                                                                            | The only path through both locks takes tts_lock first — by review and the existing re-check test. The prose's table names S4 as G4's check, but S4 proves the tick's non-blocking acquire, not the order; no scenario of the prose exercises the order directly. |
| G5 | The gates pass                                                    | tasks.md — the landing task                                                                                                                                                     | both environments and pre-commit (§11)                                                                                                                                                                      |
| §10 | The lazy loader's one change                                     | tts-voxcpm2-engine — The loader takes the TTS lock for the load and publishes the engine under it (MODIFIED)                                                                     | the existing scenario kept verbatim; A failed load publishes the error state under the load's one holding (new)                                                                                                |
| §5 | Readiness in the mirrored continuation                            | tts-voice-cloning-ui — The Reverb engine loads in the background and reports readiness (MODIFIED)                                                                                | the six existing scenarios kept verbatim; ready answers at once while the loader waits on the lock (new)                                                                                                      |

## 8. UNVERIFIED facts

- The durations of §1 (6.9 s, 10.8 s, 30.4 s) and the derived bound (about 7 to 11 s): the prose's
  own measurement on "this deployment's box with the weights on the volume". Check: a cold start
  on the built image, reading the two `loaded in %.1fs` lines and the lazy loader's wait line,
  once with the weights on the volume and once without.
- A first start on a box without the weights: longer; unmeasured. Same check.
- The owner's two quotes: copied from the prose. Check: the message of 2026-11-28 on the board.
- The count 391 before the change, and the count after it: Check: run the two environments'
  suites (the landing task). The sandbox that wrote this record has no pytest, so the count was
  not re-run here.
- The width of the window in continuation 2 (§6): Check: read the lifespan order (F14) and, if a
  number is wanted, time the probe at startup on the built image.
- The failure the guard prevents on a real accelerator — two loads at once on the contested box —
  has no recorded measurement in the prose. Check: not needed for the contract; the guard removes
  the overlap.

## 9. Risks

- **Serialisation cost** (accepted by the owner, §1): a VoxCPM2 request in the first seconds
  after a cold start waits out the rest of the Reverb load — about 7 to 11 s that night — before
  its own load begins; in the mirrored continuation a ready VoxCPM2 request waits the rest of the
  Reverb construction; a stream in that stretch begins its audio that much later.
- **A gate added "for safety" to the VoxCPM2 route** would break "Each engine gates its own
  requests" (a voxcpm2 request must not depend on Reverb) and the non-goals. S6 exists to fail
  such a change.
- **The probe's success branch:** a loader that probes successfully and then calls `acquire()`
  again deadlocks its own thread, and the state stays `loading`. The requirement's MUST NOT pins
  it; every uncontended load exercises the branch.
- **A `finally` omitted on one exit path** leaves `tts_lock` held for the life of the process:
  every later speech request blocks and the tick skips forever. S2 covers the error exit; the
  existing load tests cover the success exit.
- **Test design:** every scenario blocks a constructor on an event; an event not set in a
  `finally` hangs the suite. S3 and S6 state the rule; the new tests must follow it.
- **Log noise:** two info lines per contended load, none on an uncontended one. Accepted with the
  owner's words ("just log that it's slow").
- **The prose's own inconsistency** (§1 non-goal against §10 on the lazy loader) is resolved in
  the delta as §10 reads; the prose is deleted with this change, so no reader meets the conflict.

## 10. What does not change

The lazy loader (`_load_voxcpm2`) changes in one respect, how it takes `tts_lock`: once per load,
by the probe, released in a `finally`, its error state published under that same holding.
Everything else — the unload tick, the 503 reason texts, the streaming contract, the API — is
unchanged. Another lane is replacing what the lazy loader constructs; this change sits below that
lane, at the two loaders, and does not change what either loader constructs or how either load is
triggered.

## 11. Gate for the code that follows

391 is the count before the change. The code branch passes with every test it adds, in both
environments, and the summary reports the count it got.

- Environment 1 (cpu + tts extras): `uv run --frozen --extra cpu --extra tts pytest tests/ -q`
  — 391 passed.
- Environment 2 (CI, no extras): `UV_PROJECT_ENVIRONMENT="$PWD/.venv-ci" uv run --frozen pytest
  tests/ -q` — 391 passed.
- Pre-commit: `uv tool run --python /usr/bin/python3 pre-commit run --all-files` — all hooks
  passed.
- Both images carry the change (cuda and rocm): it is pure Python threading with no dependency,
  and the real-model check on the built image — the cold start of §8 — is a landing step.
- `scripts/openspec-validate.sh` prints `openspec: OK` for the store with this change in it.

## 12. Where the prose's sections went

- §6 Failure releases the lock → `specs/tts-load-guard/spec.md`, requirement One model load at a
  time, scenario A failed startup load releases the lock.
- §7 Logging a wait for the lock → `specs/tts-load-guard/spec.md`, requirement A load that waits
  for the TTS lock logs the wait.
- §8 Lock order → `specs/tts-load-guard/spec.md`, requirement The TTS lock is taken before the
  VoxCPM2 state lock; the evidence lines stay in §3 and §5 here.
- §9 Scenarios S1–S6 → the three delta files, placed by ruling (§7 above); S5 is the existing
  suite, named in its scenario.
- §3 Rulings G1–G5 → the requirements (§7 above); the codes stay here.

## 13. Revision history

- **v1.0** — initial publication.
- **v1.1** — scoped the non-blocking claim to the loading window and pinned the release point;
  pinned the wait-probe mechanism and the monotonic clock; extended wait-logging to the startup
  loader; pinned the third scenario's per-thread construction; corrected four line-number ranges;
  stated the serialisation cost with the owner's acceptance; hardened the idle-unload scenario's
  preconditions.
- **v1.2** — scoped the claim to the engine a request asks for; stated the mirrored continuation
  and its bound; added the sixth scenario pinning it; documented the probe's success branch;
  restored the owner's four dots; corrected the streaming-function ranges; stated the rule behind
  every wait on the lock.
- **v1.3** — a request may wait on the lock while another engine is still loading; the document
  said otherwise in five places; each is now scoped to the engine the request asks for.
