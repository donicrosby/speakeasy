## ADDED Requirements

### Requirement: Readiness' error names the model, not the exception

When Whisper failed to load, `GET /health/ready` SHALL answer 503 with `{"status": "error", "detail": "whisper-1 failed to load"}`, the words the transcription route answers; the exception's text MUST stay in the startup log line (`log.exception`, `src/speakeasy/server.py:141`) and SHALL NOT reach the open endpoint.

#### Scenario: readiness error carries no exception text

- **WHEN** `startup_error` is `whisper failed to load: boom` and `GET /health/ready` is called
- **THEN** the response is 503 with `{"status": "error", "detail": "whisper-1 failed to load"}`, and the body carries neither `boom` nor an exception type
- Proved by `test_ready_error_opaque` in `tests/test_server.py`.

### Requirement: The page says when no TTS engine is enabled

While `/health/ready` reports both `tts` and `voxcpm2` as `disabled`, the page SHALL write `MSG.disabled` (`TTS is not available on this server.`) into the speak and clone error lines and leave both selectors without an enabled option, from readiness and not from a 503.

#### Scenario: both engines disabled → the page says so

- **WHEN** readiness reports `tts: "disabled"` and `voxcpm2: "disabled"` at boot and on each refresh
- **THEN** `speak-error` and `clone-error` show `TTS is not available on this server.`, and the voices listing's empty 200 writes nothing over it
- Proved by `test_page_says_disabled_when_both_engines_off` in `tests/test_ui.py`.

## MODIFIED Requirements

### Requirement: Readiness and the model listing report the TTS engine

`GET /health/ready` SHALL include `"tts": <state>` beside its existing `status`, `device` and `models` keys. `GET /v1/models` SHALL list `{"id": "reverb-tts", "object": "model", "created": 0, "owned_by": "speakeasy"}` while `SPEAKEASY_TTS_ENABLED` is true and Reverb did not start disabled (`reverb_tts` not importable leaves it unlisted), and omit it otherwise; the listing follows configuration and that start check, never load state, as `tts-voxcpm2-engine` settled.

#### Scenario: readiness reports TTS state
- **WHEN** `tts=None`, `tts_state="disabled"` and `GET /health/ready` is called
- **THEN** the response includes `"tts": "disabled"`
- **AND** proved by `test_ready_reports_tts_state` in `tests/test_tts.py`

#### Scenario: models lists reverb-tts when loaded
- **WHEN** `tts` is a loaded engine, `tts_state="ready"` and `GET /v1/models` is called
- **THEN** `"reverb-tts"` appears in the model ids
- **AND** proved by `test_models_lists_reverb_tts` in `tests/test_tts.py`

#### Scenario: models omits reverb-tts when it is disabled
- **WHEN** `SPEAKEASY_TTS_ENABLED` is false, or the setting is true and `start_tts()` found `reverb_tts` not importable (`tts_state="disabled"`, no thread started)
- **THEN** `"reverb-tts"` is absent from `GET /v1/models` and from the `models` array of `GET /health/ready`
- **AND** a speech or clone-create request naming it is the unknown-model 404, `unknown model 'reverb-tts'. Known: voxcpm2` while VoxCPM2 is listed, never a 503
- **AND** while the setting is true and the engine did not start disabled the id is listed even with `tts=None` and `tts_state="loading"` or `"error"`, because a listed engine that is not ready answers its own 503
- **AND** proved by `test_models_lists_tts_by_configuration`, `test_reverb_disabled_unlisted_404` and `test_reverb_unlisted_when_extra_missing_is_404` in `tests/test_tts.py`

### Requirement: TTS endpoints answer 503 with a fixed reason while the engine is not ready

While `tts is None` and Reverb is listed (`loading` or `error`), `GET /v1/audio/voices` (with VoxCPM2 disabled), `POST /v1/audio/speech`, `POST /v1/audio/voices` and `DELETE /v1/audio/voices/{voice_id}` SHALL answer 503 `{"error": {"message": …}}` with a fixed string: `tts is still loading` or `tts encountered an error and is unavailable`. The body names the engine and its state, nothing else about the backend — no setting, extra, install command or weight size; the detail is the server log's.

#### Scenario: list voices 503 when TTS is None
- **WHEN** `tts=None`, `tts_state="loading"` or `"error"`, VoxCPM2 is disabled and `GET /v1/audio/voices` is called
- **THEN** the response is 503 with the fixed message for the current state, `tts is still loading` or `tts encountered an error and is unavailable`
- **AND** with `tts_state="disabled"` (Reverb unlisted) and VoxCPM2 disabled the listing is 200 with an empty `data`, `engines` `[]` and no `languages`, never a 503
- **AND** proved by `test_list_voices_503_when_tts_none` and `test_list_voices_503_reason_per_state` (the 503s, over `loading` and `error`) and `test_list_voices_200_empty_when_reverb_disabled` (the empty 200) in `tests/test_tts.py`

#### Scenario: speech 503, 401
- **WHEN** `POST /v1/audio/speech` is called while `tts=None` in state `"loading"`, or without the bearer key
- **THEN** the first answers 503 `tts is still loading` and the second 401 `{"detail": "Invalid or missing API key"}`, exactly as the listing does
- **AND** in state `"error"` the first answers 503 `tts encountered an error and is unavailable`; neither body names a setting, an extra, an install command or a weight size
- **AND** proved by `test_speech_503_when_tts_unavailable` (over `loading` and `error`) and `test_speech_401_without_key` in `tests/test_tts.py`

#### Scenario: clone 503 when TTS is None
- **WHEN** `tts=None`, `tts_state="loading"` and `POST /v1/audio/voices` is called
- **THEN** the response is 503 `tts is still loading`; in state `"error"` it is 503 `tts encountered an error and is unavailable`
- **AND** proved by `test_clone_503` in `tests/test_tts.py`

#### Scenario: delete 503 when TTS is None
- **WHEN** `tts=None`, `tts_state="error"` and `DELETE /v1/audio/voices/{id}` is called for an id no VoxCPM2 store holds
- **THEN** the response is 503 `tts encountered an error and is unavailable`; in state `"loading"` it is 503 `tts is still loading`
- **AND** with `tts_state="disabled"` (Reverb unlisted, no Reverb store) the same delete is 404 `no saved voice '<id>'`, never a 503
- **AND** proved by `test_delete_503` and `test_delete_404_when_reverb_disabled` in `tests/test_tts.py`
