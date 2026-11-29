# Design: opaque-error-bodies

The contract — six requirements MODIFIED across three capabilities — lives in `specs/` and
nowhere else. This file is the narrative: the owner's words, the as-built facts with the lines
they were read at, what each body becomes, the route-order table, what the page does with each
body, the tests and README lines that change, the removal census, the risks, and the
disagreements between the main specs and the code. Every line number is `main` `f2d8693`, the
commit this worktree was cut from; `src/`, `tests/` and the page are unmodified here, so the
numbers are the branch's too.

## 1. The owner's words (2026-11-29)

On the error bodies:

> I wouldn't have the 503 say anything about the backend if this is hosted somewhere public you just gave out what server is running the inference which is bad.

Clarified in the same thread:

> the log should show that error string but the 503 facing the user should not.

On a disabled engine:

> one nit if voxcmp2 is disabled it shouldn't be in the model list and as such would return a 404 when trying to use it.

Clarified:

> A disabled engine is unlisted, so a request naming it is the unknown-model 404; no 503 explains a disabled engine.

VERIFIED — the two rulings are the lane brief's copy and match, word for word, the nano-vLLM
change's `design.md` §2 (its revision of 2026-11-29, commit `f6635c9`). UNVERIFIED — the two
clarifications are the brief's restatements, not sentences checked against the message; the
check that settles them is the message itself.

What the two settle here. The first: every 503 body names the engine and its state and nothing
else about the backend — Reverb's lose the weight size, the setting name and the extra's name;
transcription's lose the load exception's text; the detail stays in the server log, where it
already is (§2, F4 and F5). The second: a Reverb that started disabled — the setting off, or
`reverb_tts` not importable — is unlisted, so a request naming it is the unknown-model 404, and
the `tts is disabled` 503 goes with the row it explained, as the nano-vLLM change removed
VoxCPM2's.

## 2. As-built facts (VERIFIED at `f2d8693`)

- **F1 — the three strings.** `src/speakeasy/server.py:210-219`, `tts_unavailable()`: a table
  keyed by `tts_state`. `loading` names the weight size (`first start downloads about 1 GB of
  weights`, 215); `disabled` names the setting and the extra (`SPEAKEASY_TTS_ENABLED=false, or
  the tts extra is not installed`, 216); `error` is `tts encountered an error and is unavailable`
  (217); any other state falls to `tts unavailable` (218).
- **F2 — how Reverb becomes disabled.** `start_tts()`, 164-182. The setting off logs `tts
  disabled: SPEAKEASY_TTS_ENABLED=false` (170) and returns; an `ImportError` on `reverb_tts` or
  `torch` logs `tts disabled: <module> is not installed (uv sync --extra cpu --extra tts)`
  (176-179) and returns. In both, `tts_state` stays at its module default `disabled` (104), no
  thread starts, and nothing records which of the two causes it was.
- **F3 — the listing ignores the start check.** `_listed_tts_engines()`, 452-459: `reverb-tts`
  is listed whenever `settings.tts_enabled` is true. The missing-extra case therefore lists an
  engine whose every request answers the disabled 503. `_model_ids()` (436-439) feeds both
  `GET /v1/models` (425-433) and the `models` array of `GET /health/ready` (419).
- **F4 — Reverb's load failure is already opaque.** `_load_tts()`, 204-207: `tts_error =
  f"reverb-tts failed to load: {e}"` and `log.exception(tts_error)`; the body is F1's fixed
  `error` string. Nothing to change but the string's neighbours.
- **F5 — transcription's failures are logged, then returned.** Whisper: 139-141, `startup_error
  = f"whisper failed to load: {e}"` then `log.exception(startup_error)`. Moonshine: 151-156,
  `moonshine_error = f"moonshine failed to load: {e}"` (154), `log.warning("moonshine failed to
  load, fast path disabled: %s", e)` (155), `moonshine = None` (156).
- **F6 — the transcription 503 bodies.** `transcribe()`, 1617-1627: `moonshine_error or
  "models not loaded"` (1621) and `startup_error or "models not loaded"` (1626) are returned as
  `error.message`. The listing check (1591-1593) runs first, so `model` is a listed id whenever
  the 503 is built.
- **F7 — readiness returns the same text.** `/health/ready`, 408-422: with `startup_error` set
  it answers 503 `{"status": "error", "detail": startup_error}` — Whisper's exception text on
  an open endpoint. Outside this change (the brief's non-goal); named in §8.
- **F8 — the nano-vLLM change carries both rulings for VoxCPM2.** Its delta (read at `f6635c9`)
  rewrites "VoxCPM2 503 bodies are fixed per state" to `voxcpm2 is still loading` and
  `voxcpm2 encountered an error and is unavailable` with no disabled row, and "VoxCPM2 starts
  disabled when its setting is off or the extra is missing" and "GET /v1/models lists TTS engine
  ids by configuration" to an unlisted engine when the runtime does not import. This change
  duplicates none of it; it modifies the three requirements of that capability that quote
  Reverb's strings or gate on Reverb's disabled state (§4).

## 3. What each body becomes

| State      | Today (F1)                                                                                       | After                                                                 |
|------------|--------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------|
| loading    | `tts is still loading (first start downloads about 1 GB of weights)`                             | `tts is still loading`                                                |
| disabled   | `tts is disabled: SPEAKEASY_TTS_ENABLED=false, or the tts extra is not installed`                | gone: the engine is unlisted and no route reaches a 503 for it        |
| error      | `tts encountered an error and is unavailable`                                                    | unchanged                                                             |
| any other  | `tts unavailable` (218)                                                                          | unchanged — not a state a client can see                              |

Transcription: `whisper-1 failed to load`, `<the configured Whisper name> failed to load`,
`moonshine-base failed to load`. The body is built from the request's `model`, which the listing
check has already matched against a listed id, so no echo bound is needed and nothing on the
request path reads `startup_error` or `moonshine_error`. `models not loaded` goes.

## 4. Route order — what a request gets

"Disabled" below means either cause (setting off, extra missing): the code keeps no distinction
(F2) and the owner's ruling makes none.

| Route (`server.py`)                | Gate order today                                                                                                     | Today: loading / error / disabled                                                                     | After: loading / error / disabled                                                                                         |
|------------------------------------|----------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------|
| `GET /v1/models` 425-433           | `_listed_tts_engines()`: the setting alone (452-459)                                                                 | listed / listed / **listed** (the defect)                                                             | listed / listed / **unlisted**; the same list feeds readiness' `models` (419)                                             |
| `POST /v1/audio/speech` 829-841    | listing check (835-836) → `_reverb_prepare` 875-907: null-voice 422 (879-880) → `tts_unavailable()` (881-882) → validation → lock; the stream path re-checks `tts_unavailable` under the lock (920) | 503 (1 GB) / 503 error / **503 disabled**; 404 only when the setting is off                           | 503 `tts is still loading` / 503 `tts encountered an error and is unavailable` / **404** `unknown model 'reverb-tts'. Known: <listed ids>` |
| `POST /v1/audio/voices` 1372-1387  | listing check (1383-1384) → `_create_reverb_voice` 1390-1465: missing-text 422 (1394-1395) → `tts_unavailable()` (1396-1397) → … | as speech                                                                                             | as speech; the 404 writes nothing                                                                                         |
| `DELETE /v1/audio/voices/{id}` 1544-1569 | no `model` field: VoxCPM2 store first (1549-1556) → `tts_unavailable()` (1557-1558) → Reverb store → 404/200   | 503 / 503 / **503 disabled** (both causes reach the gate)                                             | 503 / 503 / **404** `no saved voice '<id>'`: `voices_store` is `None` while disabled (103; set only at 194), so there is no Reverb voice to delete |
| `GET /v1/audio/voices` 527-547     | no `model` field: `if voxcpm2_state == "disabled": tts_unavailable()` (532-534)                                     | VoxCPM2 disabled: 503 / 503 / **503 disabled**; VoxCPM2 enabled: 200 in every Reverb state            | VoxCPM2 disabled: 503 / 503 / **200 empty** (`data: []`, `engines: []`, no `languages`); VoxCPM2 enabled: 200, unchanged |
| `POST /v1/audio/transcriptions` 1572-1675 | listing check (1591-1593) → the 400s → availability (1617-1627)                                                  | 503 `whisper failed to load: <e>` / `moonshine failed to load: <e>` / `models not loaded`              | 503 `<model> failed to load`                                                                                               |
| `GET /health/ready` 408-422        | —                                                                                                                    | `models` lists a disabled-by-extra Reverb; `detail` carries `startup_error`                            | `models` omits it; `detail` unchanged (non-goal, §8)                                                                      |

Two choices in the table need their reason. The delete answers the route's own 404, not the
unknown-model one, because `DELETE` carries no `model` field (1545): there is no name to call
unknown, and "no saved voice" is the truthful answer for an engine that has no store. The
listing answers 200, not 404, when both engines are disabled, because the route exists and a
collection with no members is an empty list; the only other candidate — a 503 saying the engines
are disabled — is what the owner ruled out.

Unchanged: the 404 body and its 64-character echo (`_unknown_model_404`, 465-480); the listing
check's place as the first gate of speech and clone-create; every VoxCPM2 route and 503 (the
nano-vLLM change's); the delete of a VoxCPM2 clone in any Reverb state (store first, 1549-1556);
the listing while VoxCPM2 is enabled; `/health` and `/health/ready`'s status codes and state
words; every 400, 422 and 409 body.

## 5. The page (`src/speakeasy/static/app.js`) — two changes forced

- `ttsReason` (81-86) reads a 503 body only for `includes("loading")` (83) and
  `includes("disabled")` (84), then shows the page's own `MSG` copy (15-33). `tts is still
  loading` still matches "loading" → `MSG.loading`; `tts encountered an error and is
  unavailable` → `MSG.ttsError`. The `disabled` branch (84 → `MSG.disabled`, 19) becomes
  unreachable through the API: dead copy, harmless, left for a page slice.
- `sttReason` (88-92) shows a transcription body's `error.message` as it is: the page will show
  `whisper-1 failed to load`, which is what transcription-no-default-model's "The page shows the
  server's error in listen-error" already requires. No parsing reads the old text.
- `init` (1050) calls `loadVoices()` at boot whatever the state. With both engines disabled it
  now receives 200 `data: []` where it received the 503 that wrote `MSG.disabled` into
  `speak-error`; `fillVoices([])` and `renderClones([])` take the empty list (992-1001), and the
  status line still reads `tts: disabled, voxcpm2: disabled` (1009-1016). One sentence fewer in
  that one case. Forced: with both engines disabled the page writes `MSG.disabled` into both
  error lines from readiness (ADDED "The page says when no TTS engine is enabled"), so the empty
  listing does not read as a server with voices and none saved.
- `applyEngineAvailability` (483-501) removes only the `voxcpm2` option when readiness reports
  it disabled; `reverb-tts` stays selectable while `tts` is `disabled` — already so today for
  the setting-off case — and the 404's `error.message` is shown verbatim (148-156). Forced by the
  main spec's own title, "never an unlisted engine": the same removal for `reverb-tts` while
  `tts` is `disabled` (MODIFIED "The page offers an engine selector…", scenario "page engine
  selector hides reverb-tts when disabled"); the selection falls to `voxcpm2` when that is
  enabled, and to nothing when both are disabled (the ADDED requirement above covers the line).
- The page's own copy names `~1 GB of weights` (18), `~4.7 GB` (28) and "the server config"
  (26). Those are the page's messages, not API bodies; the rulings are about API bodies.
  Untouched.

## 6. Tests and README lines that change

All in the code slice (`tasks.md`, task 1).

`tests/test_tts.py` — the four string pins (554, 882, 935, 1238) become `tts is still
loading`; `test_list_voices_503_reason_per_state` loses its `disabled` row (556-559);
`test_list_voices_503_when_tts_none` (543-546) runs with `tts_state="loading"`, not `disabled`;
new `test_list_voices_200_empty_when_reverb_disabled`; `test_speech_503_when_tts_unavailable`
(874-885), `test_clone_503` (1230-1241) and `test_delete_503` (1365-1372) are parametrised
over `loading` and `error`; new `test_delete_404_when_reverb_disabled` and
`test_reverb_unlisted_when_extra_missing_is_404`
(the fixture of `test_tts_disabled_on_import_error`, 391-416: the listing omits the id, speech
and clone-create answer 404); `test_models_lists_reverb_tts` (345-349) sets `tts_state="ready"`,
since the listing now reads the state. The autouse fixture (300-307) leaves `tts_state`
`disabled`, and every test in the file that pins `reverb-tts` in a `Known:` list already runs
with a listed Reverb (`speech_engine` 705-711 and `clone_engine` 1030-1036 set `ready`).

`tests/test_server.py` — `test_whisper_unavailable_503` (256-265) and
`test_moonshine_unavailable_503` (268-277) assert the new bodies and that `boom` and `OOM` are
absent; new `test_configured_name_failed_load_503`; the six
`monkeypatch.setattr(server, "moonshine_error", …)` (260, 272, 284, 295, 315, 318) go with the
variable if the slice deletes it (§7).

`tests/test_voxcpm2_api.py` — `test_list_voices_503_both_unavailable` (1909-1921) rewritten
per the scenario (503 for `loading` and `error`, 200 empty for `disabled`);
`test_models_lists_both_when_unloaded` (2193-2202) puts Reverb in `loading`, not `disabled`;
`test_voxcpm2_disabled_unlisted_404` (2168-2190), `test_typo_model_clone_create_404`
(2105-2120) and `test_unknown_model_truncates_value` (2206-2215) pin `reverb-tts` in `Known:`
with Reverb at the module default `disabled` — each sets `tts_state="loading"`. The file's
VoxCPM2 string pins (451-461, 1054-1060) are the nano-vLLM change's, not this one's.

`tests/test_ui.py`, `tests/test_tts_streaming.py`, `tests/test_tts_load_guard.py` — unchanged:
none pins a Reverb body (`test_ui.py:122-127` pins the page's copy, `reverb_ready` sets `ready`).

`README.md` — 184-185: `reverb-tts` "while `SPEAKEASY_TTS_ENABLED` is true" gains "and the
`tts` extra imports"; 186-188 ("a disabled one is absent from the listing and every request
naming it is a `404`") already states the second ruling and now covers the extra. 430: "answers
`503` with the reason" → "answers `503` with `<model> failed to load`; the exception is in the
server log". No README line quotes a body verbatim (grep for `still loading`, `is disabled`,
`encountered an error`, `models not loaded`, `failed to load`: none in either file).
`README.docker.md` 112-114 describes the loading 503 and its cause in the README's own words;
unchanged.

## 7. The removal census

Strings — `tts is still loading (first start downloads about 1 GB of weights)` (215); `tts is
disabled: SPEAKEASY_TTS_ENABLED=false, or the tts extra is not installed` (216); `models not
loaded` (1621, 1626). Code — the `disabled` key of `tts_unavailable()`'s table and the two
`or "models not loaded"` fallbacks; `moonshine_error` (97, 154, 1621) with its comment (94-96),
write-only once the route stops reading it. Log lines that stay — 141 and 155 (the exception
text: "the log should show that error string"), 170 and 176-179 (the setting and the install
hint, the server's own log). Tests — the four string pins, the `disabled` row, the two
transcription bodies. README — the two sentences of §6.

## 8. Risks and open questions

1. **Readiness returned the same text.** `/health/ready` answered `detail: startup_error`
   (410-413) — Whisper's exception text, on an open endpoint, the same class of leak the first
   ruling closes on the transcription route, and worse for needing no key. Carried here: ADDED
   "Readiness' error names the model, not the exception"; no test and no page read the old
   text (`grep detail app.js` is empty; the Dockerfiles' HEALTHCHECK reads `/health`, not
   `/health/ready`).
2. **The page's own copy** names weight sizes (18, 28) and "the server config" (26). Page
   messages, not API bodies; left alone. If the owner wants the page opaque too, it is a
   separate slice with its own tests (`test_ui.py:122-127, 360-369`).
3. **Both engines disabled at boot** showed nothing where it showed `MSG.disabled` (§5);
   carried: ADDED "The page says when no TTS engine is enabled".
4. **The page offered a Reverb the server will 404** while `tts` is `disabled`
   (`applyEngineAvailability`, 483-501); carried: MODIFIED "The page offers an engine selector…".
5. **The listing rule is stated twice, and two active changes touch one block.**
   tts-voice-cloning-ui's "Readiness and the model listing report the TTS engine" (modified
   here) and tts-voxcpm2-engine's "GET /v1/models lists TTS engine ids by configuration", which
   the nano-vLLM change MODIFIES for VoxCPM2 (its ruling N43). This change MODIFIES that block as
   the superset — nano-vLLM's text and its four scenarios byte-identical, the Reverb half
   aligned — and archives after nano-vLLM, so every main spec matches the code at every moment:
   nano-vLLM's text is true while Reverb still lists by setting, this one is true after the
   slice lands. If the order flips, this block is re-read against the archived text before
   archiving (the landing task says so).
6. **`moonshine_error`'s fate** (§7) is the slice's: delete it with its six monkeypatches, or
   leave it write-only. The spec names neither.
7. **A disabled Reverb's clones on disk** (saved before the setting was turned off) cannot be
   deleted until Reverb is enabled again — the same as today, where the delete answered 503;
   the 404 is honest about the server's view, not about the directory.

## 9. Disagreements between the main specs and the code (at `f2d8693`)

- tts-voice-cloning-ui "Readiness and the model listing report the TTS engine" says `reverb-tts`
  is listed "while `SPEAKEASY_TTS_ENABLED` is true" and is silent on the extra-missing case,
  which the code also lists (F3); its "the listing follows configuration, not load state" is
  what the second ruling narrows. Resolved here.
- tts-voxcpm2-engine "VoxCPM2 starts disabled when its setting is off or the extra is missing":
  its scenario "Disabled when the import is missing" says the engine "stays listed by
  configuration, so a speech or clone-create request naming it then answers the disabled 503
  rather than a 404" — the code agrees (`_listed_tts_engines()` ignores the state) and the
  second ruling contradicts both. The nano-vLLM change carries that fix.
- transcription-no-default-model "A configured engine that failed to load stays listed and
  answers 503" matches the code (F5, F6) and contradicts the first ruling. Resolved here.
- `GET /v1/models` is "List loaded models" in `server.py:9` and `README.md:177` while it lists
  by configuration. Pre-existing, untouched.
