# transcription-no-default-model Specification

## Purpose

Transcription on `POST /v1/audio/transcriptions` has no default model: a request names a
listed model id and reaches only that engine, and `GET /v1/models` lists the ids by
configuration. This is the as-built contract of the change that landed it, moved from the
prose spec `docs/specs/transcription-no-default-model.md` (v1.2). The narrative, the
verified facts and the tables behind these requirements are in `design.md`.

## ADDED Requirements

### Requirement: A transcription request reaches only the engine it names

`POST /v1/audio/transcriptions` SHALL have no default model. The `model` field is required,
MUST be a listed transcription model id, and no request SHALL reach an engine it did not
name, whatever the engine availability state.

#### Scenario: No refused request reaches an engine

- **WHEN** a request names an unlisted id, or `fast=true` beside a Whisper id, or `moonshine-base` with a language other than `en`, on any engine availability state
- **THEN** the request is refused with 404 or 400 and no engine's `transcribe` is called
- **AND** proved by the scenarios "An unlisted model is a 404 on every engine state", "fast=true with a Whisper id answers 400" and "Moonshine with a non-English language answers 400", and by `test_422_404_before_engine` in `tests/test_server.py`, whose fake engines record every call
- **AND** every 200 request reaches the engine its `model` names, proved by the scenarios under "Listed ids select their engine"

### Requirement: A missing or empty model is a 422

A request to `POST /v1/audio/transcriptions` whose `model` form part is absent or empty
SHALL be answered 422, from the route's required `Form(min_length=1)` annotation, before
any engine is consulted.

#### Scenario: Missing model is a 422

- **WHEN** `POST /v1/audio/transcriptions` is sent with a file but no `model` field
- **THEN** the response is 422 with body `{"detail": [{"type": "missing", "loc": ["body", "model"], "msg": "Field required", "input": null}]}`
- **AND** proved by `test_missing_model_422` in `tests/test_server.py` (asserts status 422, `type` `missing` and `loc` `["body", "model"]`)
- **AND** the posted clip is 3 seconds long (the fixture tone); that a missing `model` reaches no engine whatever the duration is proved by the scenario "422 and 404 run before any engine state, lock or temp file"

#### Scenario: Empty model is a 422

- **WHEN** `POST /v1/audio/transcriptions` is sent with `model=""`
- **THEN** the response is 422 and `detail[0].loc` is `["body", "model"]`
- **AND** measured on this stack: an empty form value reports `type: "missing"` exactly like an absent one; proved by `test_empty_model_422` in `tests/test_server.py`, which asserts the status and `loc`

### Requirement: An unlisted model is a 404 naming the listed ids

A `model` value that is not a listed transcription model id SHALL be answered 404 with
`{"error": {"message": "unknown model '<echo>'. Known: <ids>"}}`, where `<ids>` is the
listed transcription ids joined by `, `. TTS engine ids MUST NOT be repeated in that list.

#### Scenario: Unlisted model is a 404

- **WHEN** `POST /v1/audio/transcriptions` is sent with `model=whisper-2` while both engines are loaded
- **THEN** the response is 404 with body `{"error": {"message": "unknown model 'whisper-2'. Known: whisper-1, large-v3-turbo, moonshine-base"}}`
- **AND** proved by `test_unlisted_model_404` in `tests/test_server.py`, which asserts the whole body

#### Scenario: An unlisted model is a 404 on every engine state

- **WHEN** a typo'd value (`whisper-2`) is sent on each of the six engine availability states: Whisper loaded or failed, against Moonshine loaded, failed or disabled
- **THEN** every response is 404
- **AND** proved by `test_typo_model_is_404_on_all_states` in `tests/test_server.py`, parametrised over the six states

### Requirement: The 404 echoes at most 64 characters of the value

The 404 for an unlisted model SHALL quote at most the first 64 characters of the value,
followed by `...` when the value was longer; a value of 64 characters or fewer is quoted
whole.

#### Scenario: The 404 echo is bounded to 64 characters and an ellipsis

- **WHEN** `POST /v1/audio/transcriptions` is sent with a 200-character `model` while both engines are loaded
- **THEN** the response is 404 and the body contains the first 64 characters followed by `...`
- **AND** the body contains no 65th character of the value; proved by `test_404_echo_bound` in `tests/test_server.py`

### Requirement: Rejections run before any engine state, lock or file

The 422, 404 and 400 checks of the transcription route SHALL run before any engine state
is read, before any lock is taken and before the upload is written to a temporary file. A
temporary file SHALL be written only when an engine runs.

#### Scenario: 422 and 404 run before any engine state, lock or temp file

- **WHEN** both engines are replaced by fakes that record every call and a 422 (missing model) and a 404 (unlisted model) request are sent
- **THEN** neither engine's `transcribe` is called and the temp directory contains no new file
- **AND** proved by `test_422_404_before_engine` in `tests/test_server.py`
- **AND** the three 400 checks (`fast` with a Whisper id, Moonshine with another language, an unsupported `response_format`) sit at the same place in `transcribe` in `src/speakeasy/server.py`, ahead of the availability check and the temp file; the route takes no engine lock and leaves the engines' own synchronisation alone; the test covers 422 and 404 only

### Requirement: The model listing is by configuration

`GET /v1/models` SHALL list the transcription ids by configuration, never by load state:
`whisper-1` always; the configured `SPEAKEASY_WHISPER_MODEL` when it differs from
`whisper-1`; `moonshine-base` while `SPEAKEASY_MOONSHINE_ENABLED` is true. The TTS engine
ids SHALL follow, unchanged and in their present order.

#### Scenario: Model listing by configuration

- **WHEN** `GET /v1/models` is called on a default deployment: Whisper loaded, Moonshine loaded, both TTS engines enabled
- **THEN** the `data[*].id` list equals `["whisper-1", "large-v3-turbo", "moonshine-base", "reverb-tts", "voxcpm2"]` in that order
- **AND** proved by `test_models_list_has_all_ids` in `tests/test_server.py`

#### Scenario: Model listing without Moonshine

- **WHEN** `SPEAKEASY_MOONSHINE_ENABLED` is false
- **THEN** `moonshine-base` is absent and the first two ids are `whisper-1` and `large-v3-turbo`
- **AND** proved by `test_models_list_without_moonshine` in `tests/test_server.py`

#### Scenario: A configured name equal to whisper-1 is listed once

- **WHEN** `SPEAKEASY_WHISPER_MODEL` is `whisper-1` and Moonshine is enabled
- **THEN** the list is `["whisper-1", "moonshine-base", "reverb-tts", "voxcpm2"]`: `whisper-1` is not repeated and `moonshine-base` stays listed
- **AND** proved by `test_models_list_dedups_when_configured_name_is_whisper_1` in `tests/test_server.py`

### Requirement: Listed ids select their engine

`whisper-1` and the configured `SPEAKEASY_WHISPER_MODEL` SHALL both select Whisper;
`moonshine-base` SHALL select Moonshine; the response's `X-Speakeasy-Engine` header SHALL
name the engine that ran. A Whisper id with `language` unset SHALL keep auto-detecting.

#### Scenario: whisper-1 selects Whisper

- **WHEN** `POST /v1/audio/transcriptions` is sent with `model=whisper-1` while Whisper and Moonshine are both loaded
- **THEN** the response is 200 with `X-Speakeasy-Engine: whisper`
- **AND** proved by `test_whisper_1_routes_to_whisper` in `tests/test_server.py`
- **AND** the route forwards `language` to Whisper as it was sent, so an unset `language` auto-detects (unchanged); the mock engine ignores the argument, so no test pins it

#### Scenario: The configured name selects Whisper

- **WHEN** `POST /v1/audio/transcriptions` is sent with `model=large-v3-turbo` while Whisper is loaded
- **THEN** the response is 200 with `X-Speakeasy-Engine: whisper`
- **AND** proved by `test_configured_name_routes_to_whisper` in `tests/test_server.py`

#### Scenario: moonshine-base selects Moonshine

- **WHEN** `POST /v1/audio/transcriptions` is sent with `model=moonshine-base` while Moonshine is loaded
- **THEN** the response is 200 with `X-Speakeasy-Engine: moonshine`
- **AND** proved by `test_moonshine_name_routes_to_moonshine` in `tests/test_server.py`

### Requirement: fast=true with a Whisper id is a 400

`fast=true` is an explicit request for Moonshine: beside `model=moonshine-base` it SHALL
be accepted as redundant; beside a Whisper id (`whisper-1` or the configured name) the
route SHALL answer 400 with the fixed message `fast=true requires model=moonshine-base`,
never a quiet override.

#### Scenario: fast=true with a Whisper id answers 400

- **WHEN** `POST /v1/audio/transcriptions?fast=true` is sent with `model=whisper-1` while both engines are loaded
- **THEN** the response is 400 with body `{"error": {"message": "fast=true requires model=moonshine-base"}}`
- **AND** proved by `test_fast_with_whisper_id_is_400` in `tests/test_server.py`, which asserts status and exact message

#### Scenario: fast=true with moonshine-base is accepted

- **WHEN** `POST /v1/audio/transcriptions?fast=true` is sent with `model=moonshine-base` while Moonshine is loaded
- **THEN** the response is 200 with `X-Speakeasy-Engine: moonshine`
- **AND** proved by `test_fast_with_moonshine_id_is_fine` in `tests/test_server.py`

### Requirement: Moonshine with a non-English language is a 400

A request with `model=moonshine-base` and `language` set to anything but `en` SHALL be
answered 400 with the fixed message `moonshine supports only English (language unset or
'en')`, never a quiet run on Whisper.

#### Scenario: Moonshine with a non-English language answers 400

- **WHEN** `POST /v1/audio/transcriptions` is sent with `model=moonshine-base` and `language=de` while Moonshine is loaded
- **THEN** the response is 400 with body `{"error": {"message": "moonshine supports only English (language unset or 'en')"}}`
- **AND** proved by `test_moonshine_non_english_is_400` in `tests/test_server.py`, which asserts status and exact message
- **AND** while Moonshine is disabled the id is unlisted, so the request is a 404 before this check is reached; `transcribe` in `src/speakeasy/server.py` runs the 404 first, and no test posts this combination

### Requirement: The duration auto-route and its setting are removed

The transcription route MUST NOT choose an engine from the audio's duration:
`SPEAKEASY_FAST_PATH_MAX_SECONDS` SHALL NOT be a setting, and no duration probe SHALL run
before an engine is chosen.

#### Scenario: Config field set unchanged except the removed key

- **WHEN** the `Settings` class's field names are enumerated
- **THEN** `fast_path_max_seconds` is absent and the set equals exactly the other settings, each at its existing default: `whisper_model` `large-v3-turbo`, `moonshine_enabled` true, `beam_size` 5, `vad_filter` true
- **AND** proved by `test_config_field_names` in `tests/test_config.py`
- **AND** an empty `model` with a 3-second clip is a 422, never Moonshine by duration, proved by the scenario "Missing model is a 422"

### Requirement: A configured engine that failed to load stays listed and answers 503

An engine that is configured but failed to load SHALL stay listed and answer 503 with
`{"error": {"message": "<reason>"}}`; an engine that is not configured SHALL be unlisted
and answer 404. The 503 SHALL read only the named engine's failure state.

#### Scenario: Whisper answers 503 when Whisper failed

- **WHEN** Whisper is `None` with `startup_error` `whisper failed to load: boom`, Moonshine is loaded, and `POST /v1/audio/transcriptions` is sent with `model=whisper-1`
- **THEN** the response is 503 with body `{"error": {"message": "whisper failed to load: boom"}}`
- **AND** proved by `test_whisper_unavailable_503` in `tests/test_server.py`

#### Scenario: Moonshine answers 503 when Moonshine failed

- **WHEN** Moonshine is `None` with `moonshine_error` `moonshine failed to load: OOM`, Whisper is loaded, and `POST /v1/audio/transcriptions` is sent with `model=moonshine-base`
- **THEN** the response is 503 with body `{"error": {"message": "moonshine failed to load: OOM"}}`
- **AND** proved by `test_moonshine_unavailable_503` in `tests/test_server.py`
- **AND** the reason is recorded at startup as `moonshine failed to load: <error>` in the module-level `moonshine_error` (`src/speakeasy/server.py`, lifespan), `None` while Moonshine is loaded or disabled; a `None` reason answers `models not loaded`, the route's fallback for either engine

### Requirement: One engine's failure never fails a request for the other

A request naming Moonshine MUST NOT fail because Whisper failed to load, and a request
naming Whisper MUST NOT fail because Moonshine failed. The blanket 503 that once answered
every request while Whisper was missing is gone.

#### Scenario: Moonshine succeeds when Whisper failed

- **WHEN** Whisper is `None` with `startup_error` set and Moonshine is loaded, and `POST /v1/audio/transcriptions` is sent with `model=moonshine-base`
- **THEN** the response is 200 with `X-Speakeasy-Engine: moonshine`
- **AND** proved by `test_moonshine_still_works_when_whisper_failed` in `tests/test_server.py`

#### Scenario: Whisper succeeds when Moonshine failed

- **WHEN** Moonshine is `None` with `moonshine_error` set and Whisper is loaded, and `POST /v1/audio/transcriptions` is sent with `model=whisper-1`
- **THEN** the response is 200 with `X-Speakeasy-Engine: whisper`
- **AND** proved by `test_whisper_still_works_when_moonshine_failed` in `tests/test_server.py`

### Requirement: The request's fields keep their types and defaults

Besides the required `file` and `model`, the transcription request's fields SHALL keep
their defaults: `language` none, `response_format` `json`, `temperature` `0.0` (accepted
for API compatibility), and the query flags `fast` false, `vad` true and
`word_timestamps` false. `vad` and `word_timestamps` SHALL reach Whisper only.

#### Scenario: A request with only file and model is accepted

- **WHEN** `POST /v1/audio/transcriptions` is sent with only `file` and `model=large-v3-turbo`
- **THEN** the response is 200 with a JSON body `{"text": ...}` and `X-Speakeasy-Engine: whisper`
- **AND** every other field is optional with the defaults above (`transcribe` signature in `src/speakeasy/server.py`); proved by `test_transcribe_json` in `tests/test_server.py`
- **AND** `language` is an ISO 639-1 code; `vad` and `word_timestamps` are passed to Whisper's `transcribe` and not to Moonshine's; no test asserts the arguments, the mock engines ignore them

### Requirement: An unsupported response_format is a 400

`response_format` SHALL be one of `json`, `verbose_json`, `text`, `srt` or `vtt`; any other
value SHALL be answered 400 with `Unsupported response_format '<value>'. Supported: json,
verbose_json, text, srt, vtt`.

#### Scenario: An unsupported response_format is a 400

- **WHEN** `POST /v1/audio/transcriptions` is sent with `model=large-v3-turbo` and `response_format=xml`
- **THEN** the response is 400 with body `{"error": {"message": "Unsupported response_format 'xml'. Supported: json, verbose_json, text, srt, vtt"}}`
- **AND** the message is built in `transcribe` in `src/speakeasy/server.py`; proved by `test_transcribe_bad_format` in `tests/test_server.py`, which asserts the status only

#### Scenario: The supported response formats answer 200

- **WHEN** `POST /v1/audio/transcriptions` is sent with `response_format` `srt`, `vtt` or `text`
- **THEN** each response is 200 and carries the format's marker: `-->`, `WEBVTT`, or the text
- **AND** `verbose_json` returns `text`, `language` and `segments`; proved by `test_transcribe_srt_vtt_text` and `test_transcribe_verbose_json` in `tests/test_server.py`

### Requirement: A transcription response carries the engine and timing headers

A 200 transcription response SHALL carry `X-Speakeasy-Engine` (`whisper` or `moonshine`),
`X-Speakeasy-Elapsed` (transcription time in seconds), `X-Speakeasy-Duration` (audio
duration in seconds) and `X-Speakeasy-RTF` (real-time factor), unchanged by the change.

#### Scenario: The response names its engine and timing in headers

- **WHEN** a transcription request is answered 200
- **THEN** the headers carry `X-Speakeasy-Engine`, `X-Speakeasy-Elapsed`, `X-Speakeasy-Duration` and `X-Speakeasy-RTF`
- **AND** `X-Speakeasy-Engine` is `whisper` for `model=large-v3-turbo`, proved by `test_transcribe_json` in `tests/test_server.py`; the other three are set in `transcribe` in `src/speakeasy/server.py` and read by the page's `runTranscription` in `src/speakeasy/static/app.js`; no test asserts them on the transcription route

### Requirement: The page names its model and keeps the ten-second split

`runTranscription` SHALL send `model=moonshine-base` for a recording longer than 0 s and
at most `LISTEN_MOONSHINE_MAX_SECONDS` (10), and `model=whisper-1` otherwise, from the
duration it already has. The page SHALL add no model selector.

#### Scenario: Page sends moonshine-base for a short recording

- **WHEN** `runTranscription` builds its `FormData` for a 3 s recording
- **THEN** it includes `model=moonshine-base` beside `file`
- **AND** `LISTEN_MOONSHINE_MAX_SECONDS = 10` is a page constant; proved by `test_listen_sends_moonshine_for_short` in `tests/test_ui.py`, source-text assertions on the function body: the constant, `form.append("model", ...)` and the ternary's `moonshine-base` arm

#### Scenario: Page sends whisper-1 for a long recording

- **WHEN** `runTranscription` builds its `FormData` for a 20 s recording
- **THEN** it includes `model=whisper-1`
- **AND** the choice reads `duration`; proved by `test_listen_sends_whisper_for_long` in `tests/test_ui.py`

#### Scenario: An unknown duration goes to Whisper

- **WHEN** the duration is 0, which `toWav` reports when WebAudio cannot decode the upload
- **THEN** the request names `whisper-1`
- **AND** the split reads `duration > 0 && duration <= LISTEN_MOONSHINE_MAX_SECONDS`; the file path passes `wav.duration` and the microphone path `captured.duration`, so no second probe is needed; proved by `test_listen_split_treats_unknown_duration_as_long` in `tests/test_ui.py`

### Requirement: The microphone path passes the recording's duration

The Listen panel's microphone callback SHALL call `runTranscription(captured.blob,
captured.duration)`, handing over the duration `recordWav` already returned; without it
every microphone recording would go to Whisper.

#### Scenario: The microphone path passes the recording's duration

- **WHEN** the Listen panel's microphone callback runs
- **THEN** it calls `runTranscription(captured.blob, captured.duration)`
- **AND** proved by `test_listen_recording_passes_its_duration` in `tests/test_ui.py`, a source-text assertion on the `init` function body's `wireRecording("listen", ...)` call

### Requirement: The page shows the server's error in listen-error

When a transcription request is refused, the page SHALL show the server's
`error.message`, the 404's and 400's fixed messages and the 503's engine reason, in
`listen-error` through its existing error path, and SHALL add no new UI or error parsing
for these cases. A 422's validation body has no `error.message`, so the failure status is
shown.

#### Scenario: The server's error message shows in listen-error

- **WHEN** the transcription route answers 400, 404 or 503
- **THEN** `listen-error` shows the body's `error.message`, the 503 through `sttReason`, which reads the same field
- **AND** when it answers 422, `listen-error` shows the status text, since the `detail` array has no `error.message`; read in `api`, `sttReason`, `guard` and `showError` in `src/speakeasy/static/app.js`; the 503 branch is pinned by `test_503_is_endpoint_aware` in `tests/test_ui.py`, and no test executes the display

### Requirement: The page adds no external URL, inline handler or CSP change

The change SHALL leave the shipped page's content-security policy unchanged and SHALL add
to the page no external URL, no inline event handler and no inline style; the existing
source-text tests MUST stay green unchanged.

#### Scenario: The page's content-security policy is unchanged

- **WHEN** `GET /` is served
- **THEN** the `content-security-policy` header equals the policy pinned before the change
- **AND** proved by `test_csp_unchanged` in `tests/test_ui.py`

#### Scenario: No inline handler, inline style or external URL in the shipped page

- **WHEN** `index.html`, `app.js` and `style.css` are read as text
- **THEN** none contains `innerHTML`, an external URL, an inline `style=` attribute or an inline event handler, and `index.html` has no `<style>` block and no inline `<script>`
- **AND** proved by `test_static_source_is_csp_safe` and `test_page_no_external_urls` in `tests/test_ui.py`

### Requirement: The change adds no dependency and no image change

The change that introduced this contract SHALL touch none of `pyproject.toml`, `uv.lock`,
`Dockerfile.cuda` and `Dockerfile.rocm`: no new dependency and no image variant, so both
images carry the same behaviour.

#### Scenario: The landing commit touches no dependency or image file

- **WHEN** the file list of the landing commit is read
- **THEN** none of `pyproject.toml`, `uv.lock`, `Dockerfile.cuda` and `Dockerfile.rocm` is in it
- **AND** the list is `README.docker.md`, `README.md`, the prose spec, `scripts/tts_roundtrip.py`, `src/speakeasy/config.py`, `src/speakeasy/engines.py`, `src/speakeasy/server.py`, `src/speakeasy/static/app.js`, `tests/test_auth.py`, `tests/test_config.py`, `tests/test_server.py`, `tests/test_tts.py` and `tests/test_ui.py`; check: `git show --stat f1b3a15` on `main`

### Requirement: The README states the contract with a migration note

The README's transcription table, its engine routing section and its examples SHALL state
the contract, and a migration note SHALL name what breaks and the fix for each case: a
request with no `model`, a name that is not listed, `fast=true` with a Whisper model, and
`moonshine-base` with another language.

#### Scenario: The README states the required-model contract

- **WHEN** the README's `POST /v1/audio/transcriptions` table, `Engine routing` section and `Migration` note are read on `main`
- **THEN** the `model` row is required and names the listed ids; the `fast` row says it is only valid with `model=moonshine-base`, otherwise a 400; the routing section says there is no routing and gives the three rules
- **AND** the migration note carries the four cases with their fixes: add `model`, use a listed id, send `moonshine-base` instead of `fast=true`, unset `language`; the removed setting has a sentence saying it is no longer read, and its env-table row in `README.docker.md` is gone; check: `README.md` and `README.docker.md` on `main`; no test reads the docs

### Requirement: The round-trip script names a listed model

The transcription call in `scripts/tts_roundtrip.py` SHALL send a listed transcription id:
`model=whisper-1` beside `response_format=json`.

#### Scenario: The round-trip transcription call sends whisper-1

- **WHEN** the script's `transcribe` function builds its multipart body
- **THEN** the form fields are `{"response_format": "json", "model": "whisper-1"}`
- **AND** check: `transcribe` in `scripts/tts_roundtrip.py` on `main`; no test covers the script
