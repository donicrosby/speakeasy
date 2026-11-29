# Design: transcription-no-default-model

## Scope

This change is the record of the work that gave `POST /v1/audio/transcriptions` no default
model. It is moved, whole, from the prose spec `docs/specs/transcription-no-default-model.md`
(spec v1.2, validated against `main` `301cf43`, landed on `main` as `f1b3a15`), which it
replaces. The contract, every requirement and every scenario, lives once, in
`specs/transcription-no-default-model/spec.md`; this file never restates a requirement, it
cites one by name. The codes the narrative was written with (owner decision D2, rulings T1
to T9, facts F1 to F11, security requirements SEC-n) are kept here as they were written and
appear nowhere in the delta spec.

Sections of the prose that now live in the delta, with where each went:

- Section 3, rulings T1 to T9 restated as requirements: the delta's requirements; the
  mapping is below under "Rulings to requirements".
- Section 11, acceptance scenarios: the delta's scenarios, under the requirement each
  proves.
- Section 9, security requirements SEC-1 to SEC-9: the delta, each under the requirement it
  belongs to.

Everything else is here.

## Goals

**Transcription has no default model** (owner decision D2). The `model` field on
`POST /v1/audio/transcriptions` is required, must be a listed transcription model id, and
no request is ever routed to an engine it did not name. The same rule the owner gave for
speech in the previous lane (the capability `tts-voxcpm2-engine`).

## Non-goals

Changing what an engine transcribes or its accuracy. New engines or models. New
dependencies. Any change to a TTS route or a TTS spec. Changing `response_format` or
`temperature` semantics. A model selector in the page. Making the page choose differently
than ruling T7.

## Owner's decision (D2)

His message of 2026-11-27, verbatim:

> Fix the README, yes no default model, yes to streaming endpoint, 10 step default is probably better.

Row D2, "yes no default model", answers the question *"Does 'no default model' extend to
transcription?"* It does. Transcription gets the rule speech already has. This is settled;
the spec restated it and did not reopen it.

## Rulings to requirements

Where each ruling's content now lives. The ruling text itself is not repeated here.

| Ruling | Requirement in the delta |
|---|---|
| T1 Model is required (422) | A missing or empty model is a 422 |
| T2 Listed ids only (404) | An unlisted model is a 404 naming the listed ids; The 404 echoes at most 64 characters of the value; Rejections run before any engine state, lock or file (the ordering half) |
| T3 What is listed | The model listing is by configuration; Listed ids select their engine |
| T4 No silent redirect (400) | fast=true with a Whisper id is a 400 (T4a); Moonshine with a non-English language is a 400 (T4b); T4c, Whisper keeps auto-detecting, is a bullet of the scenario "whisper-1 selects Whisper" |
| T5 Duration auto-route goes, with what served it | The duration auto-route and its setting are removed; the removals are listed below under "What the change removes" |
| T6 Availability mirrors the TTS rule | A configured engine that failed to load stays listed and answers 503; One engine's failure never fails a request for the other |
| T7 The page names its model | The page names its model and keeps the ten-second split; The microphone path passes the recording's duration |
| T8 Docs and scripts | The README states the contract with a migration note; The round-trip script names a listed model; the detail is below under "Docs and round-trip script" |
| T9 Spec of record | Not a requirement. See "Spec of record" below |

Beyond the rulings, the prose's HTTP contract (section 5), state table (section 6), page
behaviour (section 8) and security requirements (section 9) each became requirements where
they state an obligation: the request fields and their defaults, the `response_format`
rejection, the response headers, the page's error display, SEC-8 and SEC-9. Their mapping:

| Prose section | Requirement in the delta |
|---|---|
| Section 1 goal, SEC-3 | A transcription request reaches only the engine it names |
| Section 5 request fields | The request's fields keep their types and defaults; An unsupported response_format is a 400 |
| Section 5 response headers | A transcription response carries the engine and timing headers |
| Section 6 side effects, SEC-1 | Rejections run before any engine state, lock or file |
| Section 8 error display | The page shows the server's error in listen-error |
| SEC-4 | The duration auto-route and its setting are removed (its scenario) |
| SEC-8 | The change adds no dependency and no image change |
| SEC-9 | The page adds no external URL, inline handler or CSP change |

## Verified facts

Each fact is marked `VERIFIED` with its source at `main` `301cf43`, as the prose recorded
it. The line numbers are the ones read at that commit, kept as written.

- **F1** `VERIFIED` — `main` is `301cf43`; 310 tests pass in both environments (tested in a
  fresh worktree).
- **F3** `VERIFIED` — `POST /v1/audio/transcriptions` signature: server.py:1060-1074.
  Takes `file`, `model: str = Form(default="")`, `language`, `response_format`,
  `temperature`, and query flags `fast`, `vad`, `word_timestamps`.
- **F4** `VERIFIED` — Routing at server.py:1095-1107. Moonshine used when eligible
  (`language` unset or `en`) and any of: `fast` is true; `model == "moonshine-base"`; or
  `model` is empty and duration <= `settings.fast_path_max_seconds`. Otherwise Whisper.
- **F5** `VERIFIED` — Two silent redirects from F4: `fast=true` overrides a `model` that
  names Whisper (1099-1100); `model=moonshine-base` with non-`en` language quietly runs
  Whisper (1098-1101). A third: empty `model` with a short clip -> Moonshine (1102-1106);
  any other `model` value -> Whisper (1107).
- **F6** `VERIFIED` — `GET /v1/models` at server.py:410-440: returns `_model_ids()`:
  configured `whisper_model` while Whisper loaded (423-424), `"moonshine-base"` while
  Moonshine loaded (425-426), then `_listed_tts_engines()` (432-440) listing by
  configuration. Configured name is `"large-v3-turbo"` (config.py:15); `whisper-1` not
  listed.
- **F7** `VERIFIED` — Startup at server.py:119-141. Whisper load failure:
  `startup_error = "whisper failed to load: ..."` (127), `whisper` stays `None`, route
  answers 503 (1075-1078). Moonshine load failure: `moonshine = None` (141), no reason
  recorded.
- **F8** `VERIFIED` — Speech route's 404 at server.py:446-460: `_unknown_model_404` echoes
  at most 64 characters + `...`, lists known ids from `_listed_tts_engines()`.
- **F9** `VERIFIED` — Page listen: `runTranscription` (app.js:303-323) sends only the file
  (311), depends on empty default. `wireListen` knows recording duration (app.js:331).
- **F10** `VERIFIED` — README documents old contract: `model` row at line 49 (default `""`,
  "empty string auto-routes"); Engine routing at 286-299 (auto-route at 295).
  `scripts/tts_roundtrip.py` posts to the route near line 401; it currently sends no
  `model` field.
- **F11** ASSUMED — `probe_duration` at engines.py:321 has no caller other than
  server.py:1097 (grep at main 301cf43). Confirmed by the coder before removing the
  import.

### As built at the landing commit

Read at `main` `4639466` (the landing commit `f1b3a15` plus three later TTS fixes that do
not touch the transcription route). VERIFIED at the file and line named.

- `src/speakeasy/server.py`: `moonshine_error: str | None = None` at 97 with its comment;
  `startup_error` set at 140; `moonshine_error` set at 154 and `moonshine = None` at 156
  inside the `moonshine_enabled` branch of the lifespan. `_model_ids()` at 436-439 is
  `_listed_transcription_models() + _listed_tts_engines()`; the transcription listing at
  442-449 (`whisper-1` always, the configured name when it differs, `moonshine-base` while
  enabled); `MODEL_ECHO_CHARS = 64` at 462; `_unknown_model_404(model, known)` at 465-480.
  The route `transcribe` at 1572-1674: `model: str = Form(..., min_length=1)` at 1575;
  the checks in order are 404 unlisted (1591-1593), 400 `fast` with a non-Moonshine id
  (1597-1598), 400 Moonshine with another language (1601-1602), 400 unsupported
  `response_format` (1604-1612), 503 availability of the named engine only (1617-1627,
  fallback string `models not loaded`), then the temp file (1633) and the engine
  (1638-1646). The four headers at 1655-1662.
- `src/speakeasy/server.py`: `/health/ready` (408-422) returns `"models": _model_ids()`,
  so its `models` field lists by configuration too. The prose does not mention it; it has
  no requirement.
- `src/speakeasy/static/app.js`: `LISTEN_MOONSHINE_MAX_SECONDS = 10` at 335;
  `runTranscription(blob, duration)` at 337-362, the split `duration > 0 && duration <=
  LISTEN_MOONSHINE_MAX_SECONDS ? "moonshine-base" : "whisper-1"` at 342-345, `model`
  appended at 348, the four headers read at 351-354; the file path passes `wav.duration`
  at 373; the microphone call site `wireRecording("listen", (captured) =>
  runTranscription(captured.blob, captured.duration))` at 1043-1045. The error path:
  `api` at 114-159 (401 -> `MSG.unauthorized`; 503 -> `sttReason` for non-TTS paths at
  143-146; any other non-OK -> `body.error.message` or the status text at 148-157),
  `sttReason` at 88-92, `showError` at 163-165, `guard` at 171-178.
- `src/speakeasy/config.py` and `src/speakeasy/engines.py`: the landing diff removes
  `fast_path_max_seconds` (was config.py:22) and `probe_duration` (was engines.py:321)
  with the `os` and `tempfile` imports it alone used.
- `README.md` at `main`: the `model` row at 49, the `fast` row at 58, the example at 65-67
  (`-F model=whisper-1`), `## Engine routing` at 414-432, `### Migration` at 433-440, the
  removed-setting note at 513-514. `README.docker.md`: the env-table row is gone (the
  landing diff at 143-146). `scripts/tts_roundtrip.py`: `transcribe` at 406-412 sends
  `{"response_format": "json", "model": "whisper-1"}`.
- Tests at `main`: `tests/test_server.py` carries `test_missing_model_422`,
  `test_empty_model_422`, `test_whisper_1_routes_to_whisper`,
  `test_configured_name_routes_to_whisper`, `test_moonshine_name_routes_to_moonshine`,
  `test_unlisted_model_404`, `test_404_echo_bound`, `test_fast_with_whisper_id_is_400`,
  `test_fast_with_moonshine_id_is_fine`, `test_moonshine_non_english_is_400`,
  `test_whisper_unavailable_503`, `test_moonshine_unavailable_503`,
  `test_moonshine_still_works_when_whisper_failed`,
  `test_whisper_still_works_when_moonshine_failed`, `test_typo_model_is_404_on_all_states`
  (2 x 3 parametrised), `test_422_404_before_engine`, `test_models_list_has_all_ids`,
  `test_models_list_without_moonshine`, `test_models_list_dedups_when_configured_name_is_whisper_1`;
  the fixture clip is a 3 s tone and the mock engines ignore their keyword arguments.
  `tests/test_config.py`: `test_config_field_names` (58-88). `tests/test_ui.py`:
  `test_listen_sends_moonshine_for_short`, `test_listen_sends_whisper_for_long`,
  `test_listen_recording_passes_its_duration`,
  `test_listen_split_treats_unknown_duration_as_long`, `test_csp_unchanged`,
  `test_static_source_is_csp_safe`, `test_page_no_external_urls`, and
  `test_503_is_endpoint_aware` from the earlier 503 fix.
- The landing commit also touched `tests/test_auth.py` and `tests/test_tts.py` (their
  transcription posts gained `model=whisper-1`); the prose's file list does not name them.

## HTTP contract detail

The obligations are the delta's requirements. These tables are the field-by-field view the
scenarios cite.

### Request fields, `POST /v1/audio/transcriptions`

| Field | Type | Default | Validation |
|-------|------|---------|------------|
| `file` | file | *(required)* | — |
| `model` | string | *(required)* | `min_length=1`; must be a listed transcription id |
| `language` | string | `None` | ISO 639-1 code; only `en` is valid with `moonshine-base` |
| `response_format` | string | `json` | One of `json`, `verbose_json`, `text`, `srt`, `vtt` |
| `temperature` | float | `0.0` | Accepted for API compatibility |
| `fast` | bool (query) | `false` | Only valid with `model=moonshine-base` |
| `vad` | bool (query) | `true` | Whisper only |
| `word_timestamps` | bool (query) | `false` | Whisper only |

### Response headers (unchanged)

- `X-Speakeasy-Engine` — `whisper` or `moonshine`
- `X-Speakeasy-Elapsed` — transcription time in seconds
- `X-Speakeasy-Duration` — audio duration in seconds
- `X-Speakeasy-RTF` — real-time factor

### Error bodies

| Status | Body | Proved by the scenario |
|---|---|---|
| 422 | `{"detail": [{"type": "missing", "loc": ["body", "model"], "msg": "Field required", "input": null}]}`; when `model` is present but empty, the same body comes back (measured) | Missing model is a 422; Empty model is a 422 |
| 404 | `{"error": {"message": "unknown model 'typo'd-id'. Known: whisper-1, large-v3-turbo, moonshine-base"}}`; the known-id list names only transcription ids, TTS ids are not repeated; the echoed value is at most 64 characters with `...` when truncated | Unlisted model is a 404; The 404 echo is bounded to 64 characters and an ellipsis |
| 400 | `{"error": {"message": "fast=true requires model=moonshine-base"}}` | fast=true with a Whisper id answers 400 |
| 400 | `{"error": {"message": "moonshine supports only English (language unset or 'en')"}}` | Moonshine with a non-English language answers 400 |
| 400 | `{"error": {"message": "Unsupported response_format 'xml'. Supported: json, verbose_json, text, srt, vtt"}}` | An unsupported response_format is a 400 |
| 503 | `{"error": {"message": "<startup_error or moonshine_error>"}}` | Whisper answers 503 when Whisper failed; Moonshine answers 503 when Moonshine failed |

### `GET /v1/models` change

Before the change (at `301cf43`): `["large-v3-turbo", "moonshine-base", "reverb-tts",
"voxcpm2"]` (when both STT engines loaded and both TTS engines enabled; TTS ids listed by
configuration, STT ids by load state).

After the change: `["whisper-1", "large-v3-turbo", "moonshine-base", "reverb-tts",
"voxcpm2"]` — transcription ids listed by configuration (always), TTS ids listed by
configuration (unchanged). When `SPEAKEASY_MOONSHINE_ENABLED=false`, `moonshine-base` is
absent. When `SPEAKEASY_WHISPER_MODEL=whisper-1`, the list is `["whisper-1",
"moonshine-base", "reverb-tts", "voxcpm2"]` — `moonshine-base` stays listed while
`SPEAKEASY_MOONSHINE_ENABLED` is true.

## State table

Each listed transcription id against each engine availability state, against each request
kind. The statuses are the contract; the side effects are the requirement "Rejections run
before any engine state, lock or file" and "One engine's failure never fails a request for
the other".

**Ids**: `whisper-1` / configured name (both select Whisper; the listing check accepts
either), `moonshine-base`.

**Engine states:**
- **Whisper loaded:** `whisper is not None`, `startup_error is None`
- **Whisper failed:** `whisper is None`, `startup_error` is set
- **Moonshine enabled + loaded:** `settings.moonshine_enabled is True`, `moonshine is not None`
- **Moonshine enabled + failed:** `settings.moonshine_enabled is True`, `moonshine is None`, `moonshine_error` is set
- **Moonshine disabled:** `settings.moonshine_enabled is False`

| Request | Whisper loaded, Moonshine loaded | Whisper loaded, Moonshine failed | Whisper loaded, Moonshine disabled | Whisper failed, Moonshine loaded | Whisper failed, Moonshine failed | Whisper failed, Moonshine disabled |
|---------|----------------------------------|----------------------------------|------------------------------------|----------------------------------|----------------------------------|------------------------------------|
| `model=whisper-1` | **200** — Whisper runs; temp file written | **200** — Whisper runs | **200** — Whisper runs | **503** — `startup_error`; no temp file, no lock | **503** — `startup_error` | **503** — `startup_error` |
| `model=large-v3-turbo` | **200** — Whisper runs | **200** — Whisper runs | **200** — Whisper runs | **503** — `startup_error` | **503** — `startup_error` | **503** — `startup_error` |
| `model=moonshine-base` | **200** — Moonshine runs; temp file written | **503** — `moonshine_error`; no temp file | **404** — unlisted; no temp file | **200** — Moonshine runs | **503** — `moonshine_error` | **404** — unlisted |
| missing/empty | **422** — no temp file | **422** | **422** | **422** | **422** | **422** |
| typo'd value | **404** — no temp file | **404** | **404** | **404** | **404** | **404** |
| `fast=true` + whisper id | **400** — no temp file | **400** | **400** | **400** | **400** | **400** |
| `moonshine-base` + `language=de` | **400** — no temp file | **400** | n/a (already 404) | **400** | **400** | n/a (already 404) |

**Side effects**: A temp file is written only when an engine runs (200 rows). The
transcription route has no engine lock; the engine's own internal synchronisation is
unchanged. The 422, 404 and 400 rows read no engine state at all — the listing they are
checked against is configuration only. The 503 rows read only the named engine's failure
state (its `None` flag and reason string), never the other engine's. No 422, 404, 400 or
503 row writes a file or takes a lock.

**Before/after — the blanket 503 when Whisper is missing:**
- **Before** (server.py:1075-1078): every request, whatever the `model`, answers 503 when
  `whisper is None`.
- **After**: only requests naming a Whisper id answer 503; requests naming Moonshine
  succeed if Moonshine is loaded, or answer their own 503/404.

## No-silent-redirect census

Every place the route or a helper it calls picked an engine from anything other than the
named id, at `main` `301cf43`.

| File:Line | What it does | Disposition |
|-----------|-------------|-------------|
| server.py:1099-1100 | `fast=true` forces Moonshine regardless of `model` value | -> 400 when `model` names Whisper (T4a) |
| server.py:1101 | `model == "moonshine-base"` selects Moonshine | -> kept as explicit selection |
| server.py:1102-1106 | Empty `model` + short clip -> Moonshine | -> 422 (model required, T1) |
| server.py:1107 (else) | Everything else -> Whisper, including typos and `whisper-1` | -> 404 for unlisted values (T2); `whisper-1` explicitly routed to Whisper |
| server.py:1098 | `language not in (None, "en")` disqualifies Moonshine; formerly fell through to Whisper | -> 400 when `model` explicitly names Moonshine (T4b) |

No other path picked an engine implicitly. After the change every 200 request reaches the
engine named by its `model` field and no other.

## Docs and round-trip script

The obligations are the delta's "The README states the contract with a migration note"
and "The round-trip script names a listed model". What the landing changed:

- **README, transcription table:** the `model` row changed from `default ""` plus "empty
  string auto-routes" to *(required)* plus "a listed transcription id from
  `GET /v1/models`". The `fast` query-param row gained "only valid with
  `model=moonshine-base`; otherwise 400". Each transcription example gained `model` as a
  required field.
- **README, engine routing section (lines 289-303 before):** replaced with a statement
  that there is no routing — the `model` field names the engine — and the three rules that
  remain: `model=whisper-1` or the configured name -> Whisper; `model=moonshine-base` ->
  Moonshine; any other value -> 404.
- **README, migration note:** a request with no `model` -> add `"model": "whisper-1"` (or
  whatever id you mean); a name that is not listed -> use one from `GET /v1/models`;
  `fast=true` with a Whisper model -> send `"model": "moonshine-base"` instead;
  `model=moonshine-base` with a language other than `en` -> unset `language`.
- **Removed setting:** `SPEAKEASY_FAST_PATH_MAX_SECONDS` is removed (routing text and
  env-table row); a sentence says it is no longer read. The env-table row in
  `README.docker.md` (line 146) was removed with it — that file's transcription example
  already sends `model` and needed no change.
- **Round-trip script:** `scripts/tts_roundtrip.py` (the `_multipart` call at lines 395-398,
  the POST at 399-406, before the change): the form fields gained `"model": "whisper-1"`.

## What the change removes

The owner's replacement directive: nothing of the old path stays beside the new one.

- From `src/speakeasy/config.py`: `fast_path_max_seconds` (line 22).
- From `src/speakeasy/server.py`: the `probe_duration` import (line 52) and call (1097);
  the duration auto-route (1102-1106); the `fast=true` override (1099-1100); the
  Moonshine-to-Whisper fall-through on `language` (1098-1101); the catch-all `else` that
  sent any other value to Whisper (1107); the blanket 503 on `whisper is None`
  (1075-1078); `model: str = Form(default="")` (1060-1074, F3).
- From `src/speakeasy/engines.py`: `probe_duration` (line 321) and the `os` and `tempfile`
  imports it alone used. The engines report duration themselves (both result objects carry
  `duration`: engines.py:97 and engines.py:144), so nothing else needed the probe (F11).
- From `README.md`: the routing text at line 296 and the env-table row at line 363.
- From `README.docker.md`: the env-table row at line 146.
- From `src/speakeasy/static/app.js`: nothing removed; `runTranscription` gained the
  `model` field.

## Risks and open questions

Each was settled while the spec was designed. The owner may overrule any of them.

1. **`whisper-1` and the configured name both listed (T3).** Settled while the spec was
   designed. The owner may overrule. Not open for the coder.

2. **The page's ten-second split (T7).** The owner may prefer always Whisper. The cost
   depends on whether the host has a GPU for Whisper. Measured on 2026-11-28, per call,
   time reported by the server:

| Host | 2.8 s clip, `whisper-1` | 2.8 s clip, `moonshine-base` | 16.9 s clip, `whisper-1` | 16.9 s clip, `moonshine-base` |
|---|---|---|---|---|
| `rocm` image on an AMD gfx1151 iGPU (Whisper on the GPU, Moonshine on the CPU), host shared with other GPU workloads | 1.4 to 2.6 s (median 2.4 s) | 1.1 to 2.2 s (median 1.6 s) | 3.1 to 5.1 s (median 4.0 s) | 3.5 to 5.7 s (median 5.5 s) |
| `cuda` image with no GPU, CPU only, load average 14 to 16 | 10.4 to 11.9 s (median 10.8 s) | 0.48 to 0.54 s (median 0.51 s) | 11.4 to 12.3 s (median 11.6 s) | 1.8 to 2.0 s (median 1.9 s) |

These are figures from one 32-core host, not a benchmark; they will differ elsewhere. The
first call after start also pays the model load (about 10 s for Moonshine). On CPU, Whisper
takes nearly the same time for both lengths, which is consistent with its encoder always
processing a 30-second window. On the shared host, single calls occasionally took about
10 s: four of about thirty Whisper calls on the GPU, in which both of its GPU stages ran
six to nine times slower for about thirty seconds and then returned to normal, and one of
about twenty-five warm Moonshine calls. The cause was not established. The cost of always
Moonshine on short clips: no punctuation. The current split preserves the former behaviour
exactly — the server's former default of 10 s is now a page constant. **Settled by ruling
T7**; the owner may overrule and prefer always Whisper; the coder built the split as ruled,
with one addition the prose did not have: an unknown duration (0 s, when WebAudio cannot
decode the upload) goes to Whisper, as the old server-side probe did when it knew nothing
(the landing commit's "the listen split sends an unknown duration to Whisper"; the
scenario "An unknown duration goes to Whisper").

3. **Callers that relied on the empty default.** Unknown outside this repository. The
   README's migration note is the mitigation. **Settled by the owner** — he knows his
   callers and issued ruling D2 with this consequence known.

## Spec of record

Ruling T9 made `docs/specs/transcription-no-default-model.md` the spec of record. This
change replaces that file: when the migration deletes `docs/specs/`, the record of the
feature is this change and, once archived, the main spec under
`openspec/specs/transcription-no-default-model/spec.md`. The two TTS specs the prose named
(`docs/specs/tts-voice-cloning-ui.md`, `docs/specs/tts-voxcpm2-engine.md`; the
capabilities `tts-voice-cloning-ui` and `tts-voxcpm2-engine`) were not edited by the
workstream. The other capabilities (`tts-speech-samples`, `tts-streaming`) are not touched
either: the change altered no TTS route.

## Revision history

- v1.0 to v1.1: not recorded in the prose file.
- v1.2: validated against `main` `301cf43`; the transcription times in the risks section
  became measured figures, and references to the planning brief were removed so the spec
  stood alone. No ruling changed.
- Backfill: moved into this OpenSpec change with the requirements and scenarios in the
  delta and the narrative here. Nothing added; the two places the code says more than the
  prose (the unknown-duration arm of the page's split; the `models not loaded` fallback
  string) are recorded where they occur.
