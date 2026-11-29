## MODIFIED Requirements

### Requirement: A configured engine that failed to load stays listed and answers 503

An engine that is configured but failed to load SHALL stay listed and answer 503 with `{"error": {"message": "<model> failed to load"}}`, where `<model>` is the id the request named; an engine that is not configured SHALL be unlisted and answer 404. The 503 SHALL read only the named engine's failure state and MUST carry none of the stored exception text: that text is the startup log line's alone.

#### Scenario: Whisper answers 503 when Whisper failed

- **WHEN** Whisper is `None` with `startup_error` `whisper failed to load: boom`, Moonshine is loaded, and `POST /v1/audio/transcriptions` is sent with `model=whisper-1`
- **THEN** the response is 503 with body `{"error": {"message": "whisper-1 failed to load"}}`: the model and its state, and neither `boom` nor any other part of the stored reason
- **AND** a request naming the configured Whisper name answers `"<that name> failed to load"`; the body is built from the request's `model` alone
- **AND** proved by `test_whisper_unavailable_503` and `test_configured_name_failed_load_503` in `tests/test_server.py`

#### Scenario: Moonshine answers 503 when Moonshine failed

- **WHEN** Moonshine is `None` with `moonshine_error` `moonshine failed to load: OOM`, Whisper is loaded, and `POST /v1/audio/transcriptions` is sent with `model=moonshine-base`
- **THEN** the response is 503 with body `{"error": {"message": "moonshine-base failed to load"}}`, and `OOM` appears nowhere in it
- **AND** the exception's text is in the startup log alone: `log.exception(startup_error)` with `whisper failed to load: <error>` at `src/speakeasy/server.py:141` and `log.warning("moonshine failed to load, fast path disabled: %s", e)` at `server.py:155`; the route reads neither stored reason, and the fallback `models not loaded` is gone
- **AND** proved by `test_moonshine_unavailable_503` in `tests/test_server.py`
