# tts-voice-cloning-ui Specification

## Purpose

The Reverb TTS engine, voice cloning (list, create, delete), the Reverb side of the speech
route, the on-disk voice store and the single-page web UI, with their authentication, input
bounds and content-security rules. This is the as-built contract of the change that landed it,
moved from the prose spec `docs/specs/tts-voice-cloning-ui.md` (v1.3); the facts and the
contract tables are in `design.md`.

## Requirements

### Requirement: Reverb TTS is configured by four settings with fixed defaults

The server SHALL read `SPEAKEASY_TTS_ENABLED` (default `true`), `SPEAKEASY_TTS_MODEL` (default `software-mansion/Reverb-TTS`), `SPEAKEASY_TTS_VARIANT` (default `int8`; `fp32`, `fp16`, `int8` or `int4` change download size only) and `SPEAKEASY_TTS_DEVICE` (default `auto`). The engine SHALL be a no-op unless the `tts` extra is installed.

#### Scenario: TTS config defaults
- **WHEN** `Settings()` is created with no `SPEAKEASY_TTS_*` or `SPEAKEASY_VOICES_DIR` variable set
- **THEN** `tts_enabled` is `True`, `tts_model` is `"software-mansion/Reverb-TTS"`, `tts_variant` is `"int8"`, `tts_device` is `"auto"` and `voices_dir` is `None`
- **AND** proved by `test_tts_defaults` in `tests/test_config.py`

### Requirement: The voices directory is the configured root or follows the model cache

When `SPEAKEASY_VOICES_DIR` is set its value SHALL be the voices root itself, with no `/voices` suffix appended; otherwise the root SHALL be `<SPEAKEASY_HF_HOME or ~/.cache/speakeasy>/voices`.

#### Scenario: voices dir follows HF_HOME
- **WHEN** `SPEAKEASY_VOICES_DIR` is unset and `Settings(hf_home="/models")` is asked for `voices_dir_default()`
- **THEN** it returns `"/models/voices"`
- **AND** proved by `test_voices_dir_follows_hf_home` in `tests/test_config.py`

#### Scenario: voices dir set uses the value as-is
- **WHEN** `SPEAKEASY_VOICES_DIR="/custom"` is set and `voices_dir_default()` is called
- **THEN** it returns `"/custom"`, with no `/voices` suffix
- **AND** proved by `test_voices_dir_set_uses_value_as_is` in `tests/test_config.py`

### Requirement: The Reverb engine loads in the background and reports readiness

`start_tts()` SHALL load the engine on a daemon thread after Whisper and Moonshine, never on the startup path, and start at most one such loader. The TTS state SHALL be `disabled` (setting false, or `reverb_tts` not installed: no thread is started), `loading` (from the spawn), `ready` (engine and voice store published, store first) or `error` (the load raised; the detail is logged, never returned). Readiness MUST NOT wait on the thread.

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

### Requirement: The Reverb engine wraps reverb_tts with its presets cached at construction

`ReverbEngine(model, variant, device)` SHALL call `TTS.from_pretrained` with `device=None` for `auto`, expose `name` `"reverb-tts"`, the codec's `sample_rate` and the sorted `languages` of `reverb_tts.LANGUAGES`, and MUST fetch every preset voice once during `__init__` so no request path can reach the network. `presets()` SHALL return `{id, language, transcript}` sorted by id; `voice(id)` SHALL raise `ValueError` for an unknown preset.

#### Scenario: engine loads, presets and synthesize
- **WHEN** `ReverbEngine` is constructed with `device="cuda"` against a fake `reverb_tts`
- **THEN** `name` is `"reverb-tts"`, `sample_rate` is 24000, `languages` is `["de", "en"]`, `presets()` returns preset dicts sorted by id and `synthesize("Hi.", …)` returns float32 audio with elapsed ≥ 0
- **AND** proved by `test_engine_loads_presets_and_speaks` in `tests/test_tts.py`

#### Scenario: presets resolved once at construction
- **WHEN** `ReverbEngine` is constructed against a fake whose `preset_voice()` records every call, then `voice()` is asked for a known preset
- **THEN** every preset the fake offers was fetched during `__init__` and `preset_voice()` is not called again: the cached `Voice` object is returned
- **AND** no `hf_hub_download` network call can fire on the request path
- **AND** proved by `test_presets_cached_at_construction` in `tests/test_tts.py`

### Requirement: The engine clones a voice from a reference recording and its transcript

`ReverbEngine.clone(samples, sample_rate, text, language)` SHALL call the library's zero-shot `voice()` with the float32 samples, the exact transcript and the language, and return the resulting `Voice` carrying that language. `synthesize(text, voice, language, seed, speed)` SHALL pass `seed` and `speed` through to `generate` and return float32 samples at the engine's sample rate with the seconds it took.

#### Scenario: engine clones from samples
- **WHEN** `clone(samples, 24000, "text", "de")` is called
- **THEN** the returned voice has `language="de"` and the fake `reverb_tts` recorded the clone call with the samples' shape, the rate, the text and the language
- **AND** proved by `test_engine_clones_from_samples` in `tests/test_tts.py`

### Requirement: cuDNN is disabled only on a HIP build

`ReverbEngine.__init__` MUST set `torch.backends.cudnn.enabled = False` only when `torch.version.hip` is not None, because MIOpen's default find mode costs 1.5–19 s per new output length; on a CUDA or CPU build the flag SHALL be left exactly as it was.

#### Scenario: cudnn disabled only on HIP
- **WHEN** `ReverbEngine` is constructed with `torch.version.hip` set
- **THEN** `torch.backends.cudnn.enabled` is `False`
- **AND** when `hip` is `None`, `cudnn.enabled` is left alone
- **AND** proved by `test_cudnn_disabled_only_on_hip` in `tests/test_tts.py`

### Requirement: The engine lock serialises synthesis and cloning

`ReverbEngine` SHALL hold one `threading.RLock` that both `synthesize` and `clone` MUST acquire, so concurrent requests queue instead of racing the sampler. The lock MUST be reentrant because the clone-create path holds it and `clone` re-acquires it. The speech and clone-create handlers MUST be plain `def`, so the lock blocks a threadpool worker and never the event loop.

#### Scenario: engine lock serialises synthesis
- **WHEN** two concurrent `POST /v1/audio/speech` calls run against an engine whose `synthesize` records the threads in flight
- **THEN** both answer 200 and at most one synthesis is in flight at any moment
- **AND** proved by `test_engine_lock_serialises_calls` in `tests/test_tts.py`

#### Scenario: the engine lock is reentrant for clone
- **WHEN** a thread holds the engine lock and calls `clone` from inside it
- **THEN** the call completes instead of deadlocking on the lock
- **AND** proved by `test_engine_lock_reentrant_for_clone` in `tests/test_tts.py`

#### Scenario: the speech handler is a plain def
- **WHEN** the `/v1/audio/speech` route's endpoint is inspected
- **THEN** it is not a coroutine function, so the engine lock blocks a threadpool worker and never the event loop
- **AND** proved by `test_speech_handler_is_a_plain_def` in `tests/test_tts.py`

### Requirement: A voice id is validated before it becomes a path

A voice id SHALL match `^[a-z0-9][a-z0-9-]{1,63}$` by full match. `check_voice_id()` SHALL raise `ValueError` for anything else and `VoiceStore._path()` MUST call it first, so an invalid id is rejected and never sanitized into a name; `exists()` and `delete()` SHALL answer `False` for such an id without raising and without touching a file outside the root.

#### Scenario: invalid ids rejected
- **WHEN** `"../etc/passwd"`, `"En_X"` (uppercase), `"a"` (too short), 65 chars (too long) or a trailing-newline id is passed to `check_voice_id()` or to `VoiceStore`
- **THEN** `ValueError` is raised where an id is required, and `exists()` and `delete()` return `False` without raising
- **AND** proved by `test_invalid_voice_ids_rejected` in `tests/test_voices.py`

#### Scenario: rejected ids create no file outside the root
- **WHEN** `VoiceStore.save()` is called with a traversal id such as `"../etc/passwd"`
- **THEN** `ValueError` is raised and the directory tree is unchanged: no file is created anywhere
- **AND** proved by `test_rejected_ids_create_no_file_outside_root` in `tests/test_voices.py`

### Requirement: A saved clone is one .npz file under the voices root, written atomically

`VoiceStore(root)` SHALL create the root with mode `0o700` at init and store each clone as `<root>/<voice_id>.npz`, written by `reverb_tts.Voice.save()` with `codes` (int16 `[8, frames]`), `text`, `language` and an optional `speech_frames`. `save()` MUST write to a unique temporary `.{id}.{uuid}.tmp.npz` in the root and `os.replace` it into place, returning the file's mtime as `created`; `load()`, `info()` and `ids()` SHALL read the file back.

#### Scenario: valid id round-trip
- **WHEN** a valid id `"my-voice-1"` is saved, loaded, read via `info()`, listed via `ids()`, then deleted
- **THEN** every operation succeeds (`info()` carries `language`, `transcript` and an integer `created`; `load()` returns the saved codes) and `exists()` returns `False` after the delete
- **AND** proved by `test_voice_store_roundtrip` in `tests/test_voices.py`

#### Scenario: the voices directory is created private
- **WHEN** a `VoiceStore` is constructed on a new root
- **THEN** the directory exists and carries no group or other permission bits (mode `0o700`)
- **AND** proved by `test_voices_dir_created_private` in `tests/test_voices.py`

#### Scenario: a save publishes only complete files
- **WHEN** `VoiceStore.save()` is called
- **THEN** the writer is handed a temporary `.{id}.{uuid}.tmp.npz` in the store directory, never the final path, and after the replace only `<id>.npz` remains
- **AND** proved by `test_save_is_atomic_via_temp_file` in `tests/test_voices.py`

### Requirement: The store's listing is sorted by id and skips unreadable clones

`VoiceStore.listing()` SHALL return `(id, {language, transcript, created})` for every readable clone in id order, reading each file once. A file whose stem is not a valid id, a corrupt `.npz`, or a clone deleted between the scan and the read MUST be skipped, never raised on. `info()` SHALL raise `ValueError` for a file it cannot read.

#### Scenario: corrupt npz skipped in listing
- **WHEN** the voices directory holds one valid clone and one garbage `.npz` and `GET /v1/audio/voices` is called
- **THEN** the response is 200, the valid clone is listed with `created` equal to its file's mtime and the corrupt file is skipped, with no 500
- **AND** proved by `test_corrupt_npz_skipped_in_listing` in `tests/test_voices.py`

#### Scenario: clones are listed in id order, not path order
- **WHEN** `clone-a`, `clone-a-b` and `clone-z` are saved (their file paths sort differently from their ids) and the store or `GET /v1/audio/voices` is asked to list them
- **THEN** the order is `clone-a`, `clone-a-b`, `clone-z`
- **AND** proved by `test_listing_is_sorted_by_id_not_by_path` in `tests/test_voices.py` and `test_list_voices_clones_sorted_by_id_with_prefix_pair` in `tests/test_tts.py`

### Requirement: Deleting a clone that is not saved answers False

`VoiceStore.delete()` SHALL unlink the file and return `True` when the clone existed. An id that was never saved or is not valid MUST return `False`, and a delete that loses a race to another delete SHALL still return `True`, because the request asked for the clone to be gone and it is.

#### Scenario: delete unknown returns False
- **WHEN** `delete()` is called for an id that was never saved, or for an id that is not even a valid filename
- **THEN** it returns `False`
- **AND** proved by `test_delete_unknown_returns_false` in `tests/test_voices.py`

### Requirement: Readiness and the model listing report the TTS engine

`GET /health/ready` SHALL include `"tts": <state>` beside its existing `status`, `device` and `models` keys. `GET /v1/models` SHALL list `{"id": "reverb-tts", "object": "model", "created": 0, "owned_by": "speakeasy"}` while `SPEAKEASY_TTS_ENABLED` is true and omit it when false; the listing follows configuration, not load state, as `tts-voxcpm2-engine` settled.

#### Scenario: readiness reports TTS state
- **WHEN** `tts=None`, `tts_state="disabled"` and `GET /health/ready` is called
- **THEN** the response includes `"tts": "disabled"`
- **AND** proved by `test_ready_reports_tts_state` in `tests/test_tts.py`

#### Scenario: models lists reverb-tts when loaded
- **WHEN** `tts` is a loaded engine and `GET /v1/models` is called
- **THEN** `"reverb-tts"` appears in the model ids
- **AND** proved by `test_models_lists_reverb_tts` in `tests/test_tts.py`

#### Scenario: models omits reverb-tts when it is disabled
- **WHEN** `SPEAKEASY_TTS_ENABLED` is false
- **THEN** `"reverb-tts"` is absent from `GET /v1/models`
- **AND** while the setting is true the id is listed even with `tts=None` and `tts_state="loading"`, because a listed engine that is not ready answers its own 503
- **AND** proved by `test_models_lists_tts_by_configuration` in `tests/test_tts.py`

### Requirement: TTS endpoints answer 503 with a fixed reason while the engine is not ready

While `tts is None`, `GET /v1/audio/voices`, `POST /v1/audio/speech`, `POST /v1/audio/voices` and `DELETE /v1/audio/voices/{voice_id}` SHALL answer 503 `{"error": {"message": …}}` with one of three fixed strings: loading, `tts is still loading (first start downloads about 1 GB of weights)`; disabled, `tts is disabled: SPEAKEASY_TTS_ENABLED=false, or the tts extra is not installed`; error, `tts encountered an error and is unavailable`.

#### Scenario: list voices 503 when TTS is None
- **WHEN** `tts=None` and `GET /v1/audio/voices` is called
- **THEN** the response is 503 with the fixed message for the current state (loading, disabled or error)
- **AND** proved by `test_list_voices_503_when_tts_none` and `test_list_voices_503_reason_per_state` in `tests/test_tts.py`

#### Scenario: speech 503, 401
- **WHEN** `POST /v1/audio/speech` is called while `tts=None` in state `"loading"`, or without the bearer key
- **THEN** the first answers 503 with the loading message and the second 401 `{"detail": "Invalid or missing API key"}`, exactly as the listing does
- **AND** proved by `test_speech_503_when_tts_unavailable` and `test_speech_401_without_key` in `tests/test_tts.py`

#### Scenario: clone 503 when TTS is None
- **WHEN** `tts=None` and `POST /v1/audio/voices` is called
- **THEN** the response is 503 with the appropriate fixed message
- **AND** proved by `test_clone_503` in `tests/test_tts.py`

#### Scenario: delete 503 when TTS is None
- **WHEN** `tts=None` and `DELETE /v1/audio/voices/{id}` is called
- **THEN** the response is 503
- **AND** proved by `test_delete_503` in `tests/test_tts.py`

### Requirement: The TTS endpoints demand the bearer token while health, root and static stay open

Every `/v1/*` endpoint SHALL use the existing `require_auth`: when `SPEAKEASY_API_KEY` is set, a missing or wrong bearer token (compared with `secrets.compare_digest`) MUST answer 401 `{"detail": "Invalid or missing API key"}`. `/health`, `/health/ready`, `GET /` and `/static/*` SHALL carry no auth.

#### Scenario: list voices 401 without key
- **WHEN** `settings.api_key` is set and `GET /v1/audio/voices` is called without `Authorization`
- **THEN** the response is 401 `{"detail": "Invalid or missing API key"}`
- **AND** proved by `test_list_voices_401` in `tests/test_tts.py`

#### Scenario: clone 401 without key
- **WHEN** `settings.api_key` is set and `POST /v1/audio/voices` is called without `Authorization`
- **THEN** the response is 401
- **AND** proved by `test_clone_401` in `tests/test_tts.py`

#### Scenario: delete 401 without key
- **WHEN** `settings.api_key` is set and `DELETE /v1/audio/voices/{id}` is called without `Authorization`
- **THEN** the response is 401
- **AND** proved by `test_delete_401` in `tests/test_tts.py`

#### Scenario: health probes, root and static stay open
- **WHEN** `/health`, `/health/ready`, `GET /` and `/static/*` are called with an API key configured and no `Authorization` header
- **THEN** each answers 200, with no `Depends(require_auth)` on the route
- **AND** proved by `test_health_probes_stay_open` in `tests/test_auth.py` and `test_root_and_static_require_no_auth` in `tests/test_ui.py`

### Requirement: No response body carries exception text

Every error body from the TTS endpoints, whether a 400, a state 503 or an unhandled 500, MUST carry only its fixed message; exception details, stack traces, file paths, HF repo URLs and local paths SHALL be logged with `log.exception` and never returned to the client.

#### Scenario: error bodies contain no exception text
- **WHEN** three forced error paths are exercised: `tts_state="error"` (503), an undecodable upload (400) and a handler that raises (500)
- **THEN** every body contains only its fixed message; no exception text, stack trace, file path or URL appears in any response
- **AND** proved by `test_no_exception_text_in_error_bodies` in `tests/test_tts.py`

### Requirement: The voice listing returns presets then clones with the engine's languages

`GET /v1/audio/voices` SHALL answer 200 with `object: "list"`, `languages` (the engine's own list, so the UI never hardcodes it) and `data`: presets first, sorted by id, each `{id, object: "voice", type: "preset", language}`; then clones sorted by id, each `{id, object: "voice", type: "clone", language, transcript, created}`. A clone deleted while the listing is built MUST be absent and never a 500; each clone file SHALL be read once.

#### Scenario: list voices returns presets
- **WHEN** a stub TTS engine and a `VoiceStore` with one saved clone serve `GET /v1/audio/voices` with a valid key
- **THEN** the response is 200, `languages` is the engine's list, and `data` holds presets with `type: "preset"` and `language` before clones with `type: "clone"`, `transcript`, `language` and an integer `created` (the file's mtime in Unix seconds), each group sorted by id
- **AND** proved by `test_list_voices` in `tests/test_tts.py`

#### Scenario: clone deleted mid-listing is absent
- **WHEN** the voices directory's scan returns a clone id whose file a concurrent `DELETE` has already removed and `GET /v1/audio/voices` is called
- **THEN** the response is 200, the vanished clone is absent and each surviving clone is read once, with no 500
- **AND** proved by `test_list_voices_skips_a_clone_deleted_mid_listing` in `tests/test_tts.py`

### Requirement: A speech request carries OpenAI's fields with fixed bounds

`POST /v1/audio/speech` SHALL take JSON: `input` (required, at most 4096 chars, non-blank after stripping), `voice` (default `en_male_narrator_1`: a preset or a saved clone id), `response_format` (`wav`, `mp3`, `flac`, `pcm`; default `mp3`), `speed` (default `1.0`, 0.25 to 4.0, a length factor, not a time-stretch), `language` (default null: the voice's language), `seed` (default null: a random take). `model` MUST be `reverb-tts`, required and listed (`tts-voxcpm2-engine`).

#### Scenario: speech defaults
- **WHEN** `POST /v1/audio/speech` is called with only `model` and `input: "Hi"`
- **THEN** the response is `audio/mpeg`, the engine receives speed `1.0`, seed `None`, the default preset and that preset's language
- **AND** proved by `test_speech_defaults` in `tests/test_tts.py`

#### Scenario: speech language defaults to voice language
- **WHEN** speech is requested without `language` for a preset
- **THEN** the engine receives the preset's language
- **AND** when an explicit `language` is sent, that wins
- **AND** proved by `test_speech_language_defaults_to_voice_language` in `tests/test_tts.py`

#### Scenario: speech 400 on unknown voice, bad language, empty input
- **WHEN** speech is requested with an unknown voice, an unsupported language, or an empty or whitespace-only `input` (stripped before validation)
- **THEN** each answers 400 with `{"error": {"message": …}}`: `unknown voice '<id>'. Known: <preset ids, clone ids>`, `unsupported language '<code>'. Supported: <engine languages>` or `input must not be empty`
- **AND** proved by `test_speech_unknown_voice_lists_known_ids`, `test_speech_unsupported_language_400` and `test_speech_blank_input_is_400` in `tests/test_tts.py`

#### Scenario: speech 422 on out-of-range speed, invalid format
- **WHEN** speech is requested with `speed` outside `0.25`–`4.0` or a `response_format` outside the enum
- **THEN** each answers 422 in FastAPI's Pydantic validation shape, naming the field
- **AND** proved by `test_speech_pydantic_validation_422` in `tests/test_tts.py`

### Requirement: Speech returns the encoded audio with the engine's headers

A 200 SHALL carry the encoded bytes with `Content-Type` `audio/mpeg` (mp3), `audio/wav`, `audio/flac` or `audio/pcm` (raw s16le mono at the engine's rate), and the headers `X-Speakeasy-Engine: reverb-tts`, `X-Speakeasy-Elapsed` (inference seconds), `X-Speakeasy-Audio-Duration` (seconds of output audio) and `X-Speakeasy-RTF` (`elapsed / duration`).

#### Scenario: speech returns audio in the requested format
- **WHEN** a stub engine returning 0.5 s of sine serves `POST /v1/audio/speech` in each format
- **THEN** mp3 answers `audio/mpeg` with MP3 magic, wav `audio/wav` with `RIFF` (mono, 24000 Hz), flac `audio/flac` with `fLaC`, and pcm `audio/pcm` with 24000 bytes of s16le
- **AND** proved by `test_speech_response_formats` in `tests/test_tts.py`

#### Scenario: speech response headers
- **WHEN** speech is generated
- **THEN** the response includes `X-Speakeasy-Engine: reverb-tts`, `X-Speakeasy-Elapsed`, `X-Speakeasy-Audio-Duration` (0.5 for the stub) and `X-Speakeasy-RTF`
- **AND** proved by `test_speech_response_headers` in `tests/test_tts.py`

### Requirement: Speech resolves a saved clone by id and treats one deleted mid-request as unknown

A `voice` that names a saved clone SHALL be loaded from the store and the loaded object handed to the engine. A clone whose file disappears between the existence check and the load MUST answer the same 400 as an unknown voice, with the id absent from `Known`, never a 500; a synthesis that already holds the loaded voice SHALL finish normally.

#### Scenario: speech uses saved clone
- **WHEN** speech is requested with the id of a clone saved in the store
- **THEN** the engine receives the loaded voice's object and its language
- **AND** proved by `test_speech_with_saved_clone` in `tests/test_tts.py`

#### Scenario: clone deleted between resolution and load
- **WHEN** the store's existence check passes for a clone id but its `load` finds the file gone and `POST /v1/audio/speech` is called with that id
- **THEN** the response is the unknown-voice 400, `unknown voice 'clone-gone'. Known: …` without the id, and not a 500
- **AND** proved by `test_speech_clone_deleted_before_load_is_unknown_voice` in `tests/test_tts.py`

### Requirement: Clone-create takes a multipart reference clip with bounded fields

`POST /v1/audio/voices` SHALL take multipart `file` (required, at most 20 MB), `text` (required: the reference's exact transcript, non-empty after stripping), `language` (default `en`, one of the engine's codes) and `voice_id` (default `clone-<hex8>`, matching the id regex). An empty text, unsupported language or invalid id SHALL answer 400; a missing `file`, `text` or `model` SHALL answer FastAPI's 422; an upload over 20 MB MUST answer 413 `reference audio over 20 MB` before any decode.

#### Scenario: clone 400 on bad input
- **WHEN** `POST /v1/audio/voices` is sent with empty text, an unsupported language, or an invalid `voice_id` (traversal, uppercase, too short, too long)
- **THEN** each answers 400: `text (the reference's exact transcript) must not be empty`, `unsupported language '<code>'. Supported: …` or a message containing `invalid voice id`
- **AND** proved by `test_clone_validation_errors` in `tests/test_tts.py`

#### Scenario: clone over 20 MB → 413
- **WHEN** the raw upload exceeds 20 MB
- **THEN** the response is 413 `{"error": {"message": "reference audio over 20 MB"}}` and the bytes are never decoded
- **AND** proved by `test_clone_too_large_413` in `tests/test_tts.py`

#### Scenario: clone 422 on missing multipart fields
- **WHEN** `POST /v1/audio/voices` is called without `file`, without `text`, or without `model`
- **THEN** the response is 422 in FastAPI's validation shape (a missing `text` carries the hand-built `{"type": "missing", "loc": ["body", "text"], …}` body)
- **AND** proved by `test_clone_missing_fields_422` and `test_clone_missing_text_422_body` in `tests/test_tts.py`

#### Scenario: an omitted voice_id is generated
- **WHEN** a clone is created without `voice_id`
- **THEN** the 201 body's id starts with `clone-`, matches the id regex and exists in the store
- **AND** proved by `test_clone_autogenerates_id` in `tests/test_tts.py`

### Requirement: The reference clip must decode to 1–30 seconds of audio

The server SHALL decode the upload to mono float32 at the engine's sample rate through PyAV. A clip under 1 s or over 30 s MUST answer 400 `reference is X.Xs; give it 3-10 s of speech (1-30 accepted)`, and any decoder failure MUST answer 400 with the fixed `could not decode the reference audio`; exception text is never leaked.

#### Scenario: clone duration bounds
- **WHEN** the reference decodes to 0.5 s, or to 31 s
- **THEN** each answers 400 with the exact duration in the message: `reference is 0.5s; give it 3-10 s of speech (1-30 accepted)`, and one starting `reference is 31` for the long clip
- **AND** proved by `test_clone_duration_bounds` in `tests/test_tts.py`

#### Scenario: clone undecodable bytes → 400
- **WHEN** the upload is not audio
- **THEN** the response is 400 `{"error": {"message": "could not decode the reference audio"}}`, with no exception text, decoder name or temp path in the body
- **AND** proved by `test_clone_undecodable_400` in `tests/test_tts.py`

### Requirement: A clone id that collides with a preset or a saved clone answers 409

The preset check SHALL run before the id regex, because preset ids use `_`: an id equal to a preset MUST answer 409 `'<id>' is a preset voice`. An id already saved as a clone SHALL answer 409 `voice '<id>' already exists`, checked once before the upload is read and re-checked under the lock before the save.

#### Scenario: clone 409 on collision
- **WHEN** `voice_id` equals a preset, or an existing clone
- **THEN** each answers 409 with its fixed message, and no file is written
- **AND** proved by `test_clone_collision_409` in `tests/test_tts.py`

### Requirement: A created clone answers 201 and appears in the listing

A successful create SHALL answer 201 with `id`, `object: "voice"`, `type: "clone"`, `language`, `transcript` and `created` (Unix seconds), leave the `.npz` on disk and make the voice appear in `GET /v1/audio/voices`. The body MUST be built from the values the handler already holds plus the save's `created`, never by reading the file back, so a clone deleted the instant after the save still answers 201 with a complete body.

#### Scenario: clone creates a voice
- **WHEN** a 3 s WAV is uploaded via multipart with text and language
- **THEN** the response is 201 with `type: "clone"`, the `.npz` exists on disk, the engine received mono float32 at 24 kHz, and the voice appears in the list
- **AND** proved by `test_clone_creates_voice` in `tests/test_tts.py`

#### Scenario: clone created, deleted the instant after the save
- **WHEN** the store's save publishes the clone and a concurrent `DELETE` removes the file before the handler builds its body
- **THEN** the response is still 201 with a complete body: the body never reads the file back
- **AND** proved by `test_create_voice_body_survives_a_delete_after_save` in `tests/test_tts.py`

### Requirement: Clone-create decodes outside the lock and saves atomically under it

The create handler SHALL decode the reference and validate its duration before acquiring the engine lock; the locked region MUST cover only the exists re-check, `clone` and `save`, so a slow or oversized upload never stalls speech inference. Two concurrent creates of one id SHALL give exactly one 201 and one 409 with a valid `.npz` on disk, the unique temporary name keeping the loser's write from corrupting it.

#### Scenario: concurrent clone-create same id — one wins
- **WHEN** two concurrent `POST /v1/audio/voices` with the same `voice_id` complete
- **THEN** exactly one returns 201, the other 409, the `.npz` loads cleanly with the winner's transcript and no temporary file survives
- **AND** proved by `test_concurrent_clone_create_one_wins` in `tests/test_tts.py`
- **AND** the lock this path shares with speech is proved by the scenario engine lock serialises synthesis

### Requirement: Deleting a saved clone removes its file and answers 200

`DELETE /v1/audio/voices/{voice_id}` SHALL unlink the clone and answer 200 `{"id", "object": "voice", "deleted": true, "engine": "reverb-tts"}`. Two concurrent deletes of one clone MUST both answer 200, because the loser's unlink is `missing_ok`, never a 500. An id with no saved clone (unknown, a preset, or invalid) SHALL answer 404 `no saved voice '<id>'`.

#### Scenario: delete clone
- **WHEN** a saved clone is deleted via `DELETE /v1/audio/voices/{id}`
- **THEN** the response is 200 with `deleted: true`, the `.npz` is gone and the voice is absent from the list
- **AND** proved by `test_delete_clone` in `tests/test_tts.py`

#### Scenario: concurrent deletes of the same clone both succeed
- **WHEN** a clone's file is removed by a first `DELETE` after a second request's existence check passed, and the second `DELETE` runs
- **THEN** the response is 200 with `deleted: true`; the loser of the race is not a 500
- **AND** proved by `test_delete_of_a_clone_that_vanishes_first` in `tests/test_tts.py`

#### Scenario: delete 404
- **WHEN** `DELETE /v1/audio/voices/{id}` is called for an unknown id, a preset id, or an invalid id
- **THEN** the response is 404 `{"error": {"message": "no saved voice '<id>'"}}` and a preset is never deleted
- **AND** proved by `test_delete_404` in `tests/test_tts.py`

### Requirement: The web UI is one static page served with a strict CSP

`GET /` SHALL return `index.html` with `Content-Security-Policy: default-src 'self'; media-src 'self' blob:; connect-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'` (no `unsafe-inline`), plus `X-Content-Type-Options: nosniff` and `Referrer-Policy: no-referrer`. `/static/*` SHALL serve `app.js` and `style.css` as-is: vanilla HTML, JS and CSS with no framework, build step or third-party script. A traversal path MUST answer 404.

#### Scenario: index page served with CSP
- **WHEN** `GET /` is called
- **THEN** the response is 200 `text/html`, the body contains "speakeasy" and the CSP header matches the string above exactly
- **AND** proved by `test_index_page` in `tests/test_ui.py`

#### Scenario: static assets served
- **WHEN** `GET /static/app.js` and `GET /static/style.css` are called
- **THEN** each answers 200, the script as `text/javascript` (or `application/javascript`) and the stylesheet as `text/css`
- **AND** proved by `test_static_assets` in `tests/test_ui.py`

#### Scenario: path traversal blocked
- **WHEN** `GET /static/../pyproject.toml` (or its percent-encoded form) is requested
- **THEN** the response is 404 (Starlette `StaticFiles` handles this)
- **AND** proved by `test_static_traversal_blocked` in `tests/test_ui.py`

### Requirement: The page carries no inline script, style or event handler

`index.html` MUST have no `<script>` or `<style>` block and no inline event-handler attribute (`onclick=`, `onload=`, …) or `style=` attribute: only `<link rel="stylesheet">` and `<script src="/static/app.js">`, which the CSP without `unsafe-inline` forbids. The same MUST hold of `app.js` and `style.css`.

#### Scenario: the shipped source carries no inline code or handler
- **WHEN** the three shipped files are read as text
- **THEN** `index.html` has no `<style` block, every `<script>` tag carries a `src` and an empty body, and no file contains an inline event handler or a `style=` attribute
- **AND** proved by `test_static_source_is_csp_safe` in `tests/test_ui.py`

### Requirement: The page loads only local resources and writes dynamic text with textContent

None of the shipped files SHALL reference a remote URL, so `default-src 'self'` covers every script and the page loads only local resources. All dynamic text (transcripts, errors, voice names) MUST be written with `textContent`; `innerHTML` SHALL not appear anywhere, so server or user data is never rendered as markup.

#### Scenario: the page references no external URL
- **WHEN** `index.html`, `app.js` and `style.css` are read as text
- **THEN** no `http://` or `https://` URL appears in any of them
- **AND** proved by `test_static_source_is_csp_safe` and `test_page_no_external_urls` in `tests/test_ui.py`

#### Scenario: dynamic text uses textContent only
- **WHEN** `app.js`, `index.html` and `style.css` are read as text
- **THEN** the string `innerHTML` appears in none of them; every dynamic write goes through `textContent`
- **AND** proved by `test_static_source_is_csp_safe` in `tests/test_ui.py`

### Requirement: The page shell shows status and takes the API key

The page SHALL have a `<header>` with the title "speakeasy", a status line and an `<input type="password">` for the API key, above three panels (Listen, Speak, Clone) in a grid, dark and compact. The status line SHALL read `GET /health/ready` on load and every 30 s (device, models loaded, TTS state). The key MUST be kept in `sessionStorage` on change, restored on load, sent as an `Authorization` header and never placed in a URL.

#### Scenario: the API key lives in sessionStorage and rides as a bearer header
- **WHEN** `app.js` and `index.html` are read as text
- **THEN** the key is read from and written to `sessionStorage`, sent as a `Bearer` header through a `type="password"` input, and no `?key=`, `location.search` or `location.hash` handling exists
- **AND** proved by `test_api_key_uses_sessionstorage_and_bearer` in `tests/test_ui.py`

#### Scenario: the page carries the shell and three panels
- **WHEN** `index.html` and `app.js` are read as text
- **THEN** the panels `listen`, `speak` and `clone` each have an `id="panel-…"` section and their own `-error` line, a file input is present, and the mic-unavailable text is in the script
- **AND** proved by `test_page_implements_three_panels_and_states` in `tests/test_ui.py`

#### Scenario: the status line refreshes every 30 seconds
- **WHEN** the page loads
- **THEN** `refreshStatus` runs once and `setInterval` runs it every 30000 ms, writing device, models and TTS state into the status line
- **AND** proved by review of `refreshStatus` and `init` in `src/speakeasy/static/app.js` (the repo has no JS harness)

### Requirement: The Listen panel records or uploads audio and shows its transcript

Record/Stop buttons or a file input SHALL capture audio; the recording (`getUserMedia` + `MediaRecorder`) MUST be decoded to mono WAV at 16 kHz via `AudioContext` and `OfflineAudioContext` and posted as multipart to `POST /v1/audio/transcriptions`. The transcript SHALL appear in an editable `<textarea>` with engine, duration, elapsed and RTF, and the blob SHALL be kept for the Clone panel. Without `navigator.mediaDevices` the Record buttons MUST give way to the HTTPS/localhost message.

#### Scenario: mic capture is decoded to 16 kHz mono WAV
- **WHEN** `app.js` is read as text
- **THEN** it decodes the recording through `OfflineAudioContext` at 16000 Hz and writes a canonical 16-bit PCM WAV header (`RIFF`, `WAVE`, `fmt `, `data`, `setInt16`)
- **AND** proved by `test_mic_capture_is_16k_mono_wav` in `tests/test_ui.py`

#### Scenario: mic unavailable shows the HTTPS message
- **WHEN** `app.js` is read as text
- **THEN** it contains the message "mic needs HTTPS or localhost", and `index.html` still offers a file upload
- **AND** proved by `test_page_implements_three_panels_and_states` in `tests/test_ui.py`

### Requirement: The Speak panel speaks text in a preset or a cloned voice

A textarea, a voice `<select>` with Presets and Saved optgroups filled from `GET /v1/audio/voices`, a language `<select>` following the chosen voice and a Speak button SHALL post JSON to `POST /v1/audio/speech` asking for `response_format: "wav"` (streaming is `tts-streaming`'s). The result SHALL be an `<audio controls>` from the blob URL with a Download link, duration, elapsed and × real time; while working the button is disabled and reads "working…".

#### Scenario: voice and language selects fill from the voices listing
- **WHEN** `app.js` is read as text
- **THEN** it fetches `/v1/audio/voices`, fills the language select from `languages` and builds the voice select through `optgroup`s for presets and saved clones
- **AND** proved by `test_voice_selects_fill_from_voices_endpoint` in `tests/test_ui.py`

#### Scenario: the page opens on the default voice and keeps the chosen language
- **WHEN** the voice and language selects are (re)filled
- **THEN** the page's constants are `en_male_narrator_1` and `en`; the voice select opens on the default voice with its language, a current voice or language still offered is kept on a reload, otherwise the API default (or `en`, or the first option) is chosen, and the language follows the chosen voice
- **AND** proved by `test_default_voice_and_language_constants`, `test_fill_voices_keeps_the_current_voice_and_defaults_to_the_api_default` and `test_fill_languages_keeps_the_current_choice` in `tests/test_ui.py`

#### Scenario: the Speak button shows a working state
- **WHEN** `app.js` is read as text
- **THEN** the in-flight label "working…" is present and the Speak request's one-shot body carries `response_format: "wav"`
- **AND** proved by `test_page_implements_three_panels_and_states` and `test_speech_payload_sends_voxcpm2_fields_only_for_voxcpm2` in `tests/test_ui.py`

### Requirement: The Clone panel saves a voice from the Listen panel's recording

Record/Upload (reusing the Listen panel's recording), a transcript textarea with a "use last transcript" button, a language `<select>` opening on `en`, an optional voice name and a Save button SHALL post multipart to `POST /v1/audio/voices`. The client MUST refuse a reference outside 1–30 s and hint at 3–10 s. The new voice SHALL appear in the Speak select; saved voices SHALL be listed with Delete buttons that call the delete endpoint after a `window.confirm`.

#### Scenario: saved voices are listed with a confirmed Delete
- **WHEN** `app.js` is read as text
- **THEN** every clone in the listing gets a Delete button that calls `deleteVoice(id)`, which asks `window.confirm` before `DELETE /v1/audio/voices/{id}`
- **AND** proved by `test_clone_list_shows_each_engine_and_deletes_both` in `tests/test_ui.py` and by review of `deleteVoice` in `src/speakeasy/static/app.js`

#### Scenario: the client refuses a reference outside 1–30 s
- **WHEN** the Save button is pressed with a last recording shorter than 1 s or longer than 30 s
- **THEN** the panel shows "reference must be 1-30 s (3-10 s is best)" and nothing is posted
- **AND** proved by review of `saveClone` in `src/speakeasy/static/app.js` (the repo has no JS harness)

### Requirement: Each panel renders its own errors with fixed messages

Every panel SHALL render its errors in its own `<p class="error">`, with fixed strings: 401, "Wrong or missing API key — enter it above."; 503 loading, "TTS is still loading (first start downloads ~1 GB of weights) — check back in a minute."; 503 disabled, "TTS is not available on this server."; 503 error, "TTS encountered an error and is unavailable — check the server logs."; a failed fetch, "Could not reach the server — check the connection."; mic unavailable, the HTTPS/localhost message.

#### Scenario: every panel renders the fixed state messages
- **WHEN** `index.html` and `app.js` are read as text
- **THEN** each panel has its own `error` line and the script carries every message above plus the "working" label
- **AND** proved by `test_page_implements_three_panels_and_states` in `tests/test_ui.py`
