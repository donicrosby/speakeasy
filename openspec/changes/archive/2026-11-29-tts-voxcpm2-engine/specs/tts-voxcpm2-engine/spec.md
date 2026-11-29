# tts-voxcpm2-engine Specification

## Purpose

VoxCPM2 as the second TTS engine: its settings, its library arguments, the lazy load and
single flight, the idle unload, the shared TTS lock protocol, the clone store under `voxcpm2/`,
the model-selection rules on the speech and clone routes, and the page's engine selector. This
is the as-built contract of the change that landed it, moved from the prose spec
`docs/specs/tts-voxcpm2-engine.md` (v1.4, revision four); the facts, the state tables and the
census are in `design.md`.

## ADDED Requirements

### Requirement: VoxCPM2 settings default to enabled, the openbmb weights and a ten-minute idle

The server SHALL read three VoxCPM2 settings through the shared `SPEAKEASY_` prefix and no others: `SPEAKEASY_TTS_VOXCPM_ENABLED` (default true), `SPEAKEASY_TTS_VOXCPM_MODEL` (default `openbmb/VoxCPM2`) and `SPEAKEASY_TTS_VOXCPM_IDLE_SECONDS` (default 600; 0 disables the idle unload).

#### Scenario: VoxCPM2 config defaults

- **WHEN** `Settings()` is created with no environment variables set
- **THEN** `tts_voxcpm_enabled` is `True`, `tts_voxcpm_model` is `"openbmb/VoxCPM2"` and `tts_voxcpm_idle_seconds` is `600`
- **AND** the settings carry exactly these three VoxCPM2 names (`tts_voxcpm_enabled`, `tts_voxcpm_idle_seconds`, `tts_voxcpm_model`) beside the Reverb and server settings
- Proved by `test_voxcpm2_defaults` and `test_config_field_names` in `tests/test_config.py`.

### Requirement: VoxCPM2 constructs the library with fixed loader arguments

`VoxCPM2Engine` SHALL call `VoxCPM.from_pretrained(model, load_denoiser=False, optimize=False, device=...)`, passing `None` as the device when the configured device is `auto`, and SHALL take its `sample_rate` from the loaded library model, report `name` `voxcpm2` and record its load seconds. `optimize` MUST stay `False`: its constructor warm-up needs a C compiler the shipped image lacks.

#### Scenario: engine construction with fixed args

- **WHEN** `VoxCPM2Engine("openbmb/VoxCPM2", "cuda")` is constructed against a fake `voxcpm` module
- **THEN** `from_pretrained` is called with `load_denoiser=False` and `optimize=False` and the configured device
- **AND** `sample_rate` is 48000, `name` is `"voxcpm2"` and `load_seconds` is not negative
- Proved by `test_voxcpm2_engine_constructor_args` in `tests/test_voxcpm2_engine.py`.

#### Scenario: A device of auto reaches the library as None

- **WHEN** `VoxCPM2Engine("m", "auto")` is constructed
- **THEN** the library receives `device=None`, its own auto-selection, never the string `auto`
- Proved by `test_voxcpm2_engine_device_auto_passes_none` in `tests/test_voxcpm2_engine.py`.

### Requirement: VoxCPM2 disables cuDNN only on a HIP build

`VoxCPM2Engine` SHALL set `torch.backends.cudnn.enabled = False` when `torch.version.hip` is set, as `ReverbEngine` does, because MIOpen's default find mode costs 10 to 11 seconds at each new output length; on any other build it MUST leave the flag exactly as it found it.

#### Scenario: cudnn disabled only on HIP

- **WHEN** `VoxCPM2Engine` is constructed with `torch.version.hip` set
- **THEN** `torch.backends.cudnn.enabled` is `False`
- **AND** when constructed with `torch.version.hip` unset, the flag stays `True` as it was
- Proved by `test_voxcpm2_cudnn_disabled_on_hip` in `tests/test_voxcpm2_engine.py`.

### Requirement: VoxCPM2 generates one take with fixed library arguments

`VoxCPM2Engine` SHALL generate each take through the library's `generate_streaming` with `inference_timesteps=10`, `min_len=2`, `max_len=4096`, `normalize=False`, `denoise=False`, `retry_badcase=False` and `cfg_value` equal to the request's `cfg` (2.0 when null). `synthesize` SHALL return the concatenated float32 chunks at the engine's sample rate with the elapsed seconds, and MUST NOT call the library's whole-take `generate`.

#### Scenario: engine generates plain speech

- **WHEN** `generate`-equivalent `synthesize(text, reference=None, prompt_text=None, cfg=2.0, seed=None)` is called on a fake engine
- **THEN** the library is called once with `retry_badcase=False`, `inference_timesteps=10`, `min_len=2`, `max_len=4096`, `normalize=False`, `denoise=False` and `cfg_value=2.0`
- **AND** the result is `(audio, elapsed)`: float32 audio and a non-negative number of seconds; a normal take is returned, a bad one raises (see the bad-take requirement)
- **AND** the library's whole-take `generate` is never called
- Proved by `test_voxcpm2_engine_generates` in `tests/test_voxcpm2_engine.py`.

#### Scenario: synthesize is the take the stream yields, concatenated

- **WHEN** the library's streamed chunks and its whole-take result disagree on purpose
- **THEN** `synthesize` returns the chunks concatenated, sample for sample equal to what the streaming path concatenates for the same seed
- **AND** the whole-take entry point is not called
- Proved by `test_voxcpm2_synthesize_is_the_concatenated_stream` in `tests/test_voxcpm2_engine.py`.

#### Scenario: An empty stream is an empty take

- **WHEN** the library yields no chunk
- **THEN** `synthesize` returns an empty float32 array and the elapsed seconds, not an exception
- Proved by `test_voxcpm2_synthesize_empty_stream_is_an_empty_take` in `tests/test_voxcpm2_engine.py`.

#### Scenario: cfg reaches the library as cfg_value

- **WHEN** `synthesize("Hi", cfg=3.5)` is called
- **THEN** the library call carries `cfg_value=3.5`
- Proved by `test_voxcpm2_engine_cfg_reaches_library` in `tests/test_voxcpm2_engine.py`.

### Requirement: VoxCPM2 refuses a bad take instead of letting the library retry

`VoxCPM2Engine` SHALL compute a finished take's audio-patch count as `floor(audio_seconds / 0.16)` (0.16 s is the model's patch duration) and its text-token count with the library's tokenizer over the same flattened text the library generates from, and SHALL raise `BadTake` when `patches >= 6 * tokens`. A bad take MUST NOT be retried silently or returned as audio.

#### Scenario: Six audio patches per text token is the bad-take boundary

- **WHEN** a take of 23 patches is generated for a text of four tokens
- **THEN** the take is returned
- **AND** when the take is 24 patches for the same four tokens (`24 >= 6 * 4`), `BadTake` is raised
- Proved by `test_voxcpm2_engine_bad_take_boundary` in `tests/test_voxcpm2_engine.py`.

#### Scenario: Tokens are counted over the flattened text

- **WHEN** the library text is `"a\n  b\tc"`
- **THEN** the tokenizer receives `"a b c"` — newlines and whitespace runs collapsed to one space, exactly as the library flattens it
- Proved by `test_voxcpm2_engine_counts_tokens_over_flattened_text` in `tests/test_voxcpm2_engine.py`.

### Requirement: VoxCPM2 seeds the take under its lock

When a request carries a `seed`, `VoxCPM2Engine` SHALL call `torch.manual_seed(seed)` under its own lock immediately before the library generates, because the sampler draws from torch's global generator; without a seed it MUST NOT seed.

#### Scenario: engine applies seed

- **WHEN** `synthesize("Hi", seed=42)` is called
- **THEN** `torch.manual_seed(42)` runs under the engine lock before the stream starts, and the lock is released afterwards
- **AND** when no seed is given, `torch.manual_seed` never runs
- Proved by `test_voxcpm2_engine_seeds` in `tests/test_voxcpm2_engine.py`.

### Requirement: VoxCPM2 builds the library's reference arguments from the clone's transcript

`VoxCPM2Engine` SHALL pass a clone's stored WAV as `reference_wav_path`, and additionally as `prompt_wav_path` with `prompt_text` set to the stored transcript when the clone has one (transcript-assisted cloning). It MUST NOT send `prompt_wav_path` without `prompt_text`, and MUST send no path for the `default` voice.

#### Scenario: A clone with a transcript goes in as reference and continuation audio

- **WHEN** `synthesize("Hi", reference="/voices/voxcpm2/clone-a.wav", prompt_text="words")` is called
- **THEN** the library call carries `prompt_wav_path`, `prompt_text` and `reference_wav_path`, the two paths equal
- Proved by `test_voxcpm2_engine_reference_with_transcript` in `tests/test_voxcpm2_engine.py`.

#### Scenario: A clone without a transcript goes in as reference audio alone

- **WHEN** `synthesize("Hi", reference="/voices/voxcpm2/clone-a.wav")` is called
- **THEN** the library call carries `reference_wav_path` and neither `prompt_wav_path` nor `prompt_text`
- **AND** a plain call carries none of the three keys
- **AND** across plain, reference-only and transcript-assisted calls, `prompt_wav_path` and `prompt_text` are always present together or absent together
- Proved by `test_voxcpm2_engine_reference_without_transcript`, `test_voxcpm2_engine_plain_has_no_reference` and `test_voxcpm2_engine_never_prompts_without_prompt_text` in `tests/test_voxcpm2_engine.py`.

#### Scenario: clone voice with transcript → continuation mode

- **WHEN** speech is called with the id of a VoxCPM2 clone saved with a transcript
- **THEN** the route hands the engine the clone's WAV path as `reference` and the stored transcript as `prompt_text`, so the library receives `prompt_wav_path`, `prompt_text` and `reference_wav_path` all set
- Proved by `test_voxcpm2_clone_with_transcript` in `tests/test_voxcpm2_api.py`.

#### Scenario: clone voice without transcript → reference-only mode

- **WHEN** speech is called with the id of a clone stored with `transcript: null`
- **THEN** the route hands the engine the WAV path as `reference` and `prompt_text` `None`, so the library receives only `reference_wav_path`
- Proved by `test_voxcpm2_clone_without_transcript` in `tests/test_voxcpm2_api.py`.

### Requirement: VoxCPM2 unload drops the model and releases accelerator memory

`VoxCPM2Engine.unload()` SHALL drop the loaded model, call `torch.cuda.empty_cache()` and run `gc.collect()`. The caller MUST hold the TTS lock while it runs: the engine does not serialise `unload` against `synthesize` itself.

#### Scenario: engine unload

- **WHEN** `unload()` is called on a constructed engine
- **THEN** the model reference is `None`, `torch.cuda.empty_cache()` ran once and `gc.collect()` ran once
- Proved by `test_voxcpm2_engine_unload` in `tests/test_voxcpm2_engine.py`.

### Requirement: src never imports voxcpm at module import time

`src/` SHALL import `voxcpm` and `torch` only inside function bodies (`VoxCPM2Engine.__init__`, the startup check and the loader), never at module import time, because CI and the CPU build run without the `tts-voxcpm` extra.

#### Scenario: voxcpm not imported at module import time

- **WHEN** `import speakeasy.engines` has run with `sys.modules` clean of `voxcpm`
- **THEN** `"voxcpm"` is not in `sys.modules`
- Proved by `test_engines_do_not_import_voxcpm_at_import_time` in `tests/test_voxcpm2_engine.py`.

### Requirement: Both images install the VoxCPM2 extra and import it in their sanity step

`Dockerfile.cuda` and `Dockerfile.rocm` SHALL add `--extra tts-voxcpm` beside `--extra tts` on both `uv sync` lines and SHALL import `voxcpm` in the sanity step, asserting the 2.0.x release (the ROCm image also runs `from voxcpm import VoxCPM`). No `uv sync` MAY follow the source-built CTranslate2 wheel in `Dockerfile.rocm`.

#### Scenario: Both images carry the extra and import the engine

- **WHEN** the two Dockerfiles are read
- **THEN** each has exactly two `uv sync` lines, every one carrying its accelerator extra, `tts` and `tts-voxcpm`
- **AND** each sanity step imports `voxcpm` and asserts version `2.0.`; the ROCm step also imports `VoxCPM`
- **AND** no `uv sync` follows the `ct2-wheel` install in `Dockerfile.rocm`
- Proved by `test_each_sync_line_carries_both_extras`, `test_sanity_step_imports_the_engine_and_pins_its_version` and `test_rocm_syncs_before_it_replaces_the_ctranslate2_wheel` in `tests/test_images.py`.

### Requirement: The VoxCPM2 extra changes no existing pin and excludes ten packages

The `tts-voxcpm` extra SHALL keep `torchcodec`, `gradio`, `gradio-client`, `hf-gradio`, `funasr`, `spaces`, `datasets`, `argbind`, `modelscope` and `modelscope-hub` out of every real install through lock overrides marked `sys_platform == 'never'`, SHALL change no existing pinned version (`fsspec==2026.9.0` and each torch pin stay), and SHALL leave a no-extras `uv sync --all-groups` resolving to CPU torch.

#### Scenario: The extra excludes the supply-chain leaks and re-pins nothing

- **WHEN** `uv export --frozen` is run for each accelerator extra with `--extra tts` and again with `--extra tts-voxcpm`
- **THEN** none of the ten packages appears without the `never` marker, every pin of the first export is unchanged in the second, `voxcpm==` appears and `fsspec==2026.9.0` is the only fsspec
- **AND** the no-extras export lists a `torch==...+cpu` wheel and no GPU stack
- Proved by `test_voxcpm2_extra_excludes_supply_chain_leaks` and `test_no_extras_resolves_to_the_cpu_build` in `tests/test_lock_default.py`.

### Requirement: A speech or clone request must name a listed engine

`model` SHALL be required (`min_length=1`) on `POST /v1/audio/speech` and `POST /v1/audio/voices`: missing or empty is 422, and a value that is not a listed TTS engine id is 404. There MUST be no default engine and no fall-through to another engine. The listing check SHALL run before any engine gate, read no engine state and take no lock, so an unlisted name answers 404 in every engine state and writes nothing.

#### Scenario: missing or empty model → 422 on both routes

- **WHEN** `POST /v1/audio/speech` is called with `{"input": "Hi"}` or with `{"model": "", "input": "Hi"}`
- **THEN** the response is 422 with a `detail` entry located at `model`
- **AND** the same holds for `POST /v1/audio/voices` with no `model` field or an empty one
- Proved by `test_model_missing_empty_422` in `tests/test_voxcpm2_api.py` and `test_speech_model_missing_or_empty_422` in `tests/test_tts.py`.

#### Scenario: typo'd model on speech → 404 on every engine state

- **WHEN** `POST /v1/audio/speech` is called with `{"model": "voxpcm2", "input": "Hi"}` while VoxCPM2 is in each of `disabled`, `not_loaded`, `loading`, `ready` and `error`
- **THEN** the response is 404 with the `unknown model` body
- **AND** no engine is touched: neither engine is called, no load starts and the state is unchanged
- **AND** a Reverb typo (`"rever-tts"`) answers the same 404
- Proved by `test_typo_model_speech_404` in `tests/test_voxcpm2_api.py` and `test_unknown_model_404_on_speech` in `tests/test_tts.py`.

#### Scenario: typo'd model on clone create → 404 before any write

- **WHEN** `POST /v1/audio/voices` is called with `model=voxcpm` and a valid audio file in each VoxCPM2 state
- **THEN** the response is 404 with the `unknown model` body
- **AND** no engine runs, no load starts, the state is unchanged and no file is written
- Proved by `test_typo_model_clone_create_404` in `tests/test_voxcpm2_api.py`.

#### Scenario: Reverb disabled → absent from listing, speech 404

- **WHEN** `SPEAKEASY_TTS_ENABLED` is false
- **THEN** `GET /v1/models` does not list `reverb-tts`
- **AND** `POST /v1/audio/speech` with `{"model": "reverb-tts", "input": "Hi"}` is 404 `unknown model 'reverb-tts'. Known: voxcpm2`
- **AND** a clone create naming `reverb-tts` is the same 404 with no file written
- Proved by `test_reverb_disabled_unlisted_404` and `test_clone_create_with_a_disabled_engine_is_an_unlisted_404` in `tests/test_tts.py`.

#### Scenario: voxcpm2 disabled → absent from listing, speech/clone 404

- **WHEN** `SPEAKEASY_TTS_VOXCPM_ENABLED` is false
- **THEN** `GET /v1/models` does not list `voxcpm2`
- **AND** `POST /v1/audio/speech` with `{"model": "voxcpm2", "input": "Hi"}` is 404 `unknown model 'voxcpm2'. Known: reverb-tts`, never a 503
- **AND** `POST /v1/audio/voices` with `model=voxcpm2` is the same 404; no file is written and no load starts
- Proved by `test_voxcpm2_disabled_unlisted_404` in `tests/test_voxcpm2_api.py`.

### Requirement: The unknown-model 404 body names the listing and bounds the echo

The 404 body SHALL be `{"error": {"message": "unknown model '<value>'. Known: <listed ids, comma-separated>"}}`, where `<value>` echoes at most the first 64 characters of what was sent, followed by `...` when it was cut, and the known ids are the listed TTS engine ids.

#### Scenario: 404 body echoes at most 64 chars of model value

- **WHEN** `POST /v1/audio/speech` is called with a model value of 100 characters
- **THEN** the 404 body quotes the first 64 characters followed by `...`, and the known list is `reverb-tts, voxcpm2`
- Proved by `test_unknown_model_truncates_value` in `tests/test_voxcpm2_api.py`.

### Requirement: GET /v1/models lists TTS engine ids by configuration

`GET /v1/models` SHALL list `reverb-tts` whenever `SPEAKEASY_TTS_ENABLED` is true and `voxcpm2` whenever `SPEAKEASY_TTS_VOXCPM_ENABLED` is true, after the transcription ids and never by load state, each as `{"id": "<engine-id>", "object": "model", "created": 0, "owned_by": "speakeasy"}`. A listed engine that is not ready keeps its 503s.

#### Scenario: models lists voxcpm2 when not disabled

- **WHEN** `voxcpm2` is enabled and its state is `not_loaded`
- **THEN** `"voxcpm2"` appears in the model ids
- Proved by `test_models_lists_voxcpm2` in `tests/test_voxcpm2_api.py`.

#### Scenario: models omits voxcpm2 when disabled

- **WHEN** `voxcpm2` is disabled by configuration
- **THEN** `"voxcpm2"` is absent from the model ids
- Proved by `test_models_omits_voxcpm2_when_disabled` in `tests/test_voxcpm2_api.py`.

#### Scenario: both engines enabled, nothing loaded → listing names both

- **WHEN** both engines are enabled and neither is loaded
- **THEN** `reverb-tts` and `voxcpm2` both appear in the listing, as its last two ids
- **AND** `POST /v1/audio/speech` with `{"model": "reverb-tts", "input": "Hi"}` is 503 with the Reverb loading reason, never a 404
- Proved by `test_models_lists_both_when_unloaded` in `tests/test_voxcpm2_api.py`, `test_models_lists_tts_by_configuration` and `test_listed_reverb_answers_loading_503` in `tests/test_tts.py`.

### Requirement: The model field selects the engine

`"reverb-tts"` SHALL route a speech request to the Reverb engine and `"voxcpm2"` to the VoxCPM2 engine; the request MUST NOT touch the other engine.

#### Scenario: model=voxcpm2 routes to VoxCPM2 engine

- **WHEN** both engines are ready and `POST /v1/audio/speech` is called with `{"model": "voxcpm2", "input": "Hi", "voice": "default"}`
- **THEN** the VoxCPM2 engine's `synthesize` is called with `"Hi"` and `X-Speakeasy-Engine` is `"voxcpm2"`
- **AND** the Reverb engine is never called
- Proved by `test_speech_voxcpm2_routing` in `tests/test_voxcpm2_api.py`.

### Requirement: A speech request carries the shared fields with their bounds

`SpeechRequest` SHALL take `input` (required, at most 4096 characters, non-blank after stripping), `voice` (default `"en_male_narrator_1"`, at most 64 characters, nullable only for a `voxcpm2` request), `response_format` (`wav` | `mp3` | `flac` | `pcm`, default `mp3`), `speed` (0.25 to 4.0, default 1.0), `model` (required), `language` and `seed` (nullable), and unknown fields SHALL be dropped as before.

#### Scenario: Speech request fields and bounds

- **WHEN** a speech body carries a `speed` outside 0.25 to 4.0, a `response_format` outside the four literals, or an `input` over 4096 characters
- **THEN** the response is 422 with a `detail` entry at the offending field (`speed` and `response_format` are pinned; the 4096 bound is `Field(max_length=4096)` on `SpeechRequest` in `src/speakeasy/server.py` and has no test of its own)
- **AND** when `input` is blank after stripping, the response is 400 `input must not be empty`
- **AND** with only `model` and `input` sent on the Reverb path, the defaults apply: `voice` `en_male_narrator_1` (language `en`), `response_format` `mp3` (`audio/mpeg`), `speed` 1.0, `seed` null
- Proved by `test_speech_pydantic_validation_422`, `test_speech_defaults` and `test_speech_blank_input_is_400` in `tests/test_tts.py`.

### Requirement: A speech request's voice is capped at 64 characters

`voice` SHALL be at most 64 characters (request validation, 422); a 64-character id MUST pass validation and reach voice resolution. A saved clone id is at most 64 characters and the longest preset id is 17, so no valid voice is excluded; the bound keeps an unbounded string out of a body that names the unknown voice.

#### Scenario: 65-character voice → 422

- **WHEN** `POST /v1/audio/speech` is called with `{"model": "voxcpm2", "input": "Hi", "voice": "<65 chars>"}`
- **THEN** the response is 422 with a `detail` entry at `voice`, and the engine is never called
- **AND** a 64-character unknown voice passes validation and is the unknown-voice 400, never reaching the model
- **AND** the traversal, uppercase and newline ids stay route-level 400s (the over-length case left that test's 400 loop)
- Proved by `test_voice_max_length` and `test_voxcpm2_speech_rejects_invalid_voice_ids` in `tests/test_voxcpm2_api.py`, and `test_speech_voice_length_cap` in `tests/test_tts.py`.

### Requirement: cfg, design and style are VoxCPM2-only fields

`cfg` (1.0 to 5.0 inclusive, null meaning 2.0), `design` (1 to 300 characters) and `style` (1 to 200 characters) SHALL be accepted on every speech request but MUST be null on a Reverb request: any non-null value is a 400 that names `voxcpm2`. A `cfg` outside its bounds is 422 and the length caps are request validation.

#### Scenario: voxcpm2 fields on Reverb → 400

- **WHEN** `{"model": "reverb-tts", "input": "Hi", "cfg": 3.0}` is sent, and likewise with `design` or `style` set
- **THEN** the response is 400 `cfg, design and style are voxcpm2-only fields; set model=voxcpm2`
- Proved by `test_voxcpm2_fields_rejected_on_reverb` in `tests/test_voxcpm2_api.py`.

#### Scenario: cfg out of range → 422

- **WHEN** `{"model": "voxcpm2", "cfg": 0.5}` or `"cfg": 6.0` is sent
- **THEN** the response is 422 with a `detail` entry at `cfg`
- Proved by `test_voxcpm2_cfg_bounds` in `tests/test_voxcpm2_api.py`.

### Requirement: VoxCPM2 has no rate control

Under `voxcpm2`, `speed` SHALL be 1.0: any other value is a 400 that says the engine has no rate control, answered before any engine runs.

#### Scenario: voxcpm2 speed != 1.0 → 400

- **WHEN** `{"model": "voxcpm2", "speed": 1.5}` is sent
- **THEN** the response is 400 `speed must be 1.0 for the voxcpm2 engine`, and the engine is never called
- Proved by `test_voxcpm2_speed_rejected` in `tests/test_voxcpm2_api.py`.

### Requirement: design and style are mutually exclusive and cannot carry the library's syntax

At most one of `design` and `style` SHALL be set; `design` SHALL be used only with `voice: "default"`; `style` with `"default"` or a clone; neither MAY contain `(`, `)` or a newline; and `input` whose first character after stripping is `(` SHALL be a 400 that names `design` and `style`. The server builds the prefix `"(" + value + ")"` itself.

#### Scenario: design with parentheses or newline → 400

- **WHEN** `design` or `style` contains `(`, `)` or a newline
- **THEN** the response is 400 `design and style must not contain parentheses or newlines`, and the engine is never called
- Proved by `test_voxcpm2_design_style_syntax` in `tests/test_voxcpm2_api.py`.

#### Scenario: design with non-default voice → 400

- **WHEN** `{"design": "...", "voice": "clone-xy"}` is sent
- **THEN** the response is 400 `design requires voice: 'default'`
- Proved by `test_voxcpm2_design_requires_default` in `tests/test_voxcpm2_api.py`.

#### Scenario: both design and style → 400

- **WHEN** `{"design": "...", "style": "..."}` is sent
- **THEN** the response is 400 `at most one of design and style may be set`, and the engine is never called
- Proved by `test_voxcpm2_design_style_mutual_exclusion` in `tests/test_voxcpm2_api.py`.

#### Scenario: input starting with a parenthesis is refused

- **WHEN** a `voxcpm2` request's `input` is `" (quiet)Hello"` or starts with `(` after stripping
- **THEN** the response is 400 `input starting with '(' is reserved for design and style; remove the leading parenthesis or use the design field`
- Pinned by `_voxcpm2_prepare` in `src/speakeasy/server.py`; no test asserts it.

### Requirement: The server builds the library text from design or style

The library text SHALL be the request's `input` (stripped), prefixed with `"(" + design + ")"` when `design` is set, or `"(" + style + ")"` when `style` is set. A styled `default` voice is a designed voice (no reference path); a styled clone keeps its reference. `language` SHALL be accepted and ignored under `voxcpm2`.

#### Scenario: style prefix prepended

- **WHEN** `{"style": "cheerful", "voice": "clone-xy", "input": "Hello."}` is sent
- **THEN** the library receives `text = "(cheerful)Hello."` with the clone's reference
- Proved by `test_voxcpm2_style_prefix` in `tests/test_voxcpm2_api.py`.

#### Scenario: design prefix prepended

- **WHEN** `{"design": "A young woman", "voice": "default", "input": "Hello."}` is sent
- **THEN** the library receives `text = "(A young woman)Hello."` and no reference path
- Proved by `test_voxcpm2_design_prefix` in `tests/test_voxcpm2_api.py`.

### Requirement: A VoxCPM2 voice is default or a saved clone

Under `voxcpm2`, `"default"` SHALL be the model's own voice (no reference); any other id MUST be a saved VoxCPM2 clone, and a Reverb preset id is a 400 that names `default` and the saved clones. An omitted or null `voice` SHALL resolve to `"default"`, never to the Reverb preset. A Reverb request with a null `voice` keeps the 422 the field produced before.

#### Scenario: voice "default" works

- **WHEN** speech is called with `voice: "default"`
- **THEN** the engine's `synthesize` is called with no reference and no prompt text, and `cfg` 2.0 when null
- Proved by `test_voxcpm2_voice_default` in `tests/test_voxcpm2_api.py`.

#### Scenario: voice omitted under voxcpm2 is default

- **WHEN** `POST /v1/audio/speech` is called with `{"model": "voxcpm2", "input": "Hi"}` and no `voice` field
- **THEN** the request is plain speech: the voice resolves to `"default"`, no reference paths, never a 400, never the Reverb preset
- **AND** an explicit `null` voice resolves the same way and never touches the Reverb engine
- Proved by `test_voxcpm2_voice_omitted_is_default` and `test_voxcpm2_voice_null_is_default` in `tests/test_voxcpm2_api.py`.

#### Scenario: A Reverb preset id under voxcpm2 is a 400 naming default and the saved clones

- **WHEN** speech is called with `{"model": "voxcpm2", "voice": "en_male_narrator_1"}` while `clone-saved` is the only saved clone
- **THEN** the response is 400 `unknown voice 'en_male_narrator_1' for voxcpm2; use 'default' or a saved clone: clone-saved`, and the engine is never called
- Proved by `test_voxcpm2_reverb_preset_rejected` in `tests/test_voxcpm2_api.py`.

#### Scenario: A null voice on the Reverb path keeps its 422

- **WHEN** `{"model": "reverb-tts", "input": "Hi", "voice": null}` is sent with the Reverb engine disabled
- **THEN** the response is the exact 422 the field's old `str` annotation produced (`string_type` at `body.voice`), not a 503
- Proved by `test_reverb_voice_null_is_422` in `tests/test_voxcpm2_api.py`.

### Requirement: A speech response is encoded at the engine's sample rate and names the engine

The 200 body SHALL be the audio encoded in `wav`, `mp3`, `flac` or `pcm` at the producing engine's sample rate (48000 for VoxCPM2, 24000 for Reverb; `pcm` raw s16le mono), encoded outside the TTS lock, with `Content-Type` `audio/wav`, `audio/mpeg`, `audio/flac` or `audio/pcm` and the headers `X-Speakeasy-Engine`, `X-Speakeasy-Elapsed`, `X-Speakeasy-Audio-Duration` and `X-Speakeasy-RTF`.

#### Scenario: response formats at 48 kHz

- **WHEN** a stub VoxCPM2 engine returns one second of float32 audio and speech is called with each format
- **THEN** `wav` carries a 48000 Hz sample rate, `pcm` is exactly 96000 bytes with `audio/pcm`, `mp3` starts with `ID3` or an MPEG frame sync and `flac` starts with `fLaC`
- **AND** every answer's `Content-Type` matches its format and `X-Speakeasy-Engine` is `"voxcpm2"`
- Proved by `test_voxcpm2_response_formats` in `tests/test_voxcpm2_api.py`.

#### Scenario: Reverb response formats stay at 24 kHz

- **WHEN** a stub Reverb engine returns one second of audio and speech is called with `model=reverb-tts` in each format
- **THEN** `wav` carries a 24000 Hz sample rate, `pcm` is exactly 48000 bytes and `X-Speakeasy-Engine` is `"reverb-tts"`
- **AND** every answer carries `X-Speakeasy-Engine`, a non-negative `X-Speakeasy-Elapsed`, an `X-Speakeasy-Audio-Duration` of the take's seconds and a non-negative `X-Speakeasy-RTF`
- Proved by `test_reverb_response_formats_24k` in `tests/test_voxcpm2_api.py` and `test_speech_response_headers` in `tests/test_tts.py`.

### Requirement: No audio normalisation

The encode path SHALL apply no gain, loudness normalisation or limiting: output loudness varies with `cfg` and the seed (up to about 17 dB across `cfg`, about 4 dB on seed), and changing that is the owner's follow-up, not this engine's behaviour.

#### Scenario: The samples reach the encoder untouched

- **WHEN** a take is encoded in any format
- **THEN** the only transform is the 16-bit quantiser (clip to [-1, 1], scale by 32767, truncate); no gain or normalisation is applied
- Pinned by `_pcm16` and `_encode` in `src/speakeasy/server.py`; no test asserts the amplitude.

### Requirement: One TTS lock serialises inference across both engines

One `tts_lock` SHALL be created at startup and held by every speech request of either engine around its engine call, so at most one inference runs at any moment across both engines; Reverb keeps its own `RLock` inside `ReverbEngine`. Clone-create MUST NOT take `tts_lock`; it uses the dedicated create lock.

#### Scenario: shared lock serialises both engines

- **WHEN** two concurrent speech requests are made, one `reverb-tts` and one `voxcpm2`, with both engines recording concurrency
- **THEN** at most one engine's inference is in flight at any moment, and both requests answer 200
- Proved by `test_shared_tts_lock_serialises_both_engines` in `tests/test_voxcpm2_api.py`.

### Requirement: A seed and its generation run as one pair under the TTS lock

The `torch.manual_seed` call and the generation it seeds SHALL run as one atomic pair under `tts_lock`, so two concurrent seeded requests are never interleaved.

#### Scenario: voxcpm2 seeding is under the shared lock

- **WHEN** two concurrent seeded VoxCPM2 requests are made with a stub recording when it runs relative to the lock
- **THEN** each `manual_seed` call and its `generate` run as an atomic pair: at most one inference in flight, and every seed applied while `tts_lock` is held
- Proved by `test_voxcpm2_seeding_atomic` in `tests/test_voxcpm2_api.py`.

### Requirement: VoxCPM2 speech runs the locked protocol

A VoxCPM2 speech request SHALL trigger the load (single flight), pass the gate without a lock, acquire `tts_lock`, re-check the engine under it, generate, map `BadTake` to the fixed 503, bump `voxcpm2_last_used`, release, and encode outside the lock. Only a good take flows to encoding; a `FileNotFoundError` from the library is the unknown-voice 400; any other engine failure is a 500 with a fixed body.

#### Scenario: clone deleted between resolution and library call

- **WHEN** speech is called with a clone whose `exists` passes but whose `.wav` is missing, so the library raises `FileNotFoundError`
- **THEN** the response is 400 `unknown voice '<id>' for voxcpm2; use 'default' or a saved clone: ...`, never a 500
- Proved by `test_voxcpm2_clone_deleted_before_library_call` in `tests/test_voxcpm2_api.py`.

### Requirement: A bad take answers a fixed 503, never a silent retry

The speech route SHALL map `BadTake` to 503 with the body `{"error": {"message": "voxcpm2 could not generate a good take for this input; check the input length and try again"}}`; the bad take's audio MUST be discarded, and only a good take flows through to encoding.

#### Scenario: bad take → 503

- **WHEN** a VoxCPM2 engine raises `BadTake` for a take
- **THEN** the response is 503 with `Content-Type` `application/json` and the fixed bad-take message
- **AND** the engine's audio is discarded; only a good take flows through to encoding
- Proved by `test_voxcpm2_bad_take_503` in `tests/test_voxcpm2_api.py`; the engine's rule is proved by the scenario "Six audio patches per text token is the bad-take boundary".

### Requirement: Reverb speech keeps its own gate and protocol

A Reverb speech request SHALL pass Reverb's own gate (`tts_unavailable()`, reading `tts_state` only), acquire `tts_lock`, call `synthesize` (which re-acquires the engine's `RLock` inside), release and encode outside the lock. The VoxCPM2 state MUST be irrelevant to it, and Reverb speech MUST NOT bump `voxcpm2_last_used`.

#### Scenario: Reverb speech runs with VoxCPM2 disabled

- **WHEN** speech is called with `model=reverb-tts` in each format while VoxCPM2 is disabled
- **THEN** every answer is 200 at 24 kHz with `X-Speakeasy-Engine` `reverb-tts`
- **AND** a listed Reverb engine that is still loading answers 503 `tts is still loading (first start downloads about 1 GB of weights)`, never a 404
- Proved by `test_reverb_response_formats_24k` in `tests/test_voxcpm2_api.py` and `test_listed_reverb_answers_loading_503` in `tests/test_tts.py`.

### Requirement: Each engine gates its own requests

A `voxcpm2` request MUST NOT depend on Reverb being loaded, and a Reverb request MUST NOT depend on VoxCPM2; each gate reads only its own engine's state. Reverb's loader MUST NOT create the VoxCPM2 clone store.

#### Scenario: VoxCPM2 speech runs with Reverb absent

- **WHEN** speech is called with `model=voxcpm2` and `voice: "default"` while no Reverb engine exists
- **THEN** the response is 200 from the VoxCPM2 engine alone
- Proved by `test_voxcpm2_voice_default` in `tests/test_voxcpm2_api.py` (its fixture installs no Reverb engine).

### Requirement: VoxCPM2 loads lazily on the first request that names it

Startup SHALL NOT load the model: with the engine enabled the state starts `not_loaded`, and readiness never waits on it. The first speech or clone-create request that names `voxcpm2` while `not_loaded` starts one background load and answers 503 at once — it never waits; the page polls readiness and sends once the state is ready.

#### Scenario: Startup lands in not_loaded without loading

- **WHEN** the application starts with VoxCPM2 enabled and idle unload off
- **THEN** `GET /health/ready` reports `"voxcpm2": "not_loaded"`, no engine was constructed, the engine global is `None` and the store exists
- Proved by `test_voxcpm2_startup_returns_not_loaded` in `tests/test_voxcpm2_api.py`.

#### Scenario: state transitions

- **WHEN** `start_voxcpm2()` runs with VoxCPM2 disabled
- **THEN** the state is `"disabled"` and no store is created
- **AND** when it runs with VoxCPM2 enabled, the state is `"not_loaded"` with the store ready
- **AND** when a speech request triggers the load, the state moves `not_loaded` → `loading` (503 answered at once) → `ready`, or `error` on failure
- Proved by `test_voxcpm2_state_transitions` in `tests/test_voxcpm2_api.py`.

### Requirement: The load is single-flight

A shared helper SHALL hold the dedicated `voxcpm2_state_lock` for the `not_loaded` → `loading` check-and-set and spawn `_load_voxcpm2` on a daemon thread exactly once; a request in `loading` starts nothing and answers the loading 503; in `ready`, `disabled` or `error` it falls through to the caller's own gate. Speech and clone-create both call it, and it MUST NOT take `tts_lock` or skip because that lock is busy.

#### Scenario: single-flight load

- **WHEN** a request arrives while `not_loaded`
- **THEN** exactly one load thread is spawned, the state becomes `loading` and the request gets 503
- **AND** when a second request arrives while the first load is in flight (speech or clone-create, mixed or not), no second thread is spawned and it also gets 503
- Proved by `test_voxcpm2_single_flight_load` in `tests/test_voxcpm2_api.py`.

### Requirement: The loader takes the TTS lock for the load and publishes the engine under it

`_load_voxcpm2()` SHALL import inside the function, acquire `tts_lock` for the load (model construction is not thread-safe), construct `VoxCPM2Engine`, publish it, set `voxcpm2_last_used = time.monotonic()` (the idle clock starts at the ready transition) and the state `ready`, then release. While it waits behind a Reverb take the state is `loading`. It MUST NOT create the store or touch the state lock after the check-and-set.

#### Scenario: The loader publishes the engine and starts the idle clock at ready

- **WHEN** `_load_voxcpm2()` completes with a stale `voxcpm2_last_used` from before the load
- **THEN** the state is `ready`, the engine is published, and `voxcpm2_last_used` was reset to the moment of the ready transition
- Proved by `test_voxcpm2_timer_skips_after_load` and `test_voxcpm2_state_transitions` in `tests/test_voxcpm2_api.py`.

### Requirement: A failed load sets the error state and nothing auto-retries

When the load raises, `_load_voxcpm2()` SHALL catch it, set the state `error` under `tts_lock` and store the exception text in `voxcpm2_error` for the logs only — never in a client body. Requests then answer the error 503, nothing auto-retries, and recovery is a server restart (stated in the README).

#### Scenario: load failure sets error, no auto-retry

- **WHEN** `_load_voxcpm2()` raises an exception naming a secret path
- **THEN** the state is `error`, the engine global is `None`, `/health/ready` reports `"error"` and `voxcpm2_unavailable()` answers 503 with the fixed error reason
- **AND** the secret appears in `voxcpm2_error` (for the logs) and never in the response body; no second load is started
- Proved by `test_voxcpm2_load_failure_sets_error` in `tests/test_voxcpm2_api.py`.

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

### Requirement: VoxCPM2 speech re-checks the engine under the lock

Passing the gate MUST NOT be a promise: under `tts_lock` the speech route re-checks the state — `error` answers the error 503, `disabled` the disabled 503, and anything but `ready` (a missing engine, an unload that completed in between) restarts the single-flight load and answers the `not_loaded` 503, never 500. No code path reaches a model call with the engine missing.

#### Scenario: state re-check under lock catches unload race

- **WHEN** a speech request passes the gate in `ready` and an unload completes before the request acquires `tts_lock`
- **THEN** the re-check sees `not_loaded`, starts a new load and returns 503 `not_loaded` — never 500, and the model is never called
- **AND** at the route level the state is left `loading` by the restarted single-flight load
- Proved by `test_voxcpm2_state_recheck_under_lock` and `test_voxcpm2_speech_state_recheck_under_lock` in `tests/test_voxcpm2_api.py`.

#### Scenario: request during unload gets not_loaded 503

- **WHEN** the unload holds `tts_lock`, an arriving speech request blocks on `tts_lock`, then finds `voxcpm2_state="not_loaded"`
- **THEN** it answers 503 with the `not_loaded` reason, never 500, and the unloaded model is never called
- Proved by `test_voxcpm2_request_during_unload` and `test_voxcpm2_speech_request_during_unload` in `tests/test_voxcpm2_api.py`.

### Requirement: VoxCPM2 starts disabled when its setting is off or the extra is missing

At startup, when `SPEAKEASY_TTS_VOXCPM_ENABLED` is false, or when `torch` or `voxcpm` cannot be imported, the state SHALL be `disabled`, no clone store and no timer thread are created, and every endpoint answers as the disabled row: clones absent from the listing, readiness `"voxcpm2": "disabled"`. Reverb's `start_tts()` MUST NOT touch VoxCPM2.

#### Scenario: Disabled by the setting

- **WHEN** `start_voxcpm2()` runs with `tts_voxcpm_enabled` false
- **THEN** the state is `"disabled"`, no store is created and no thread is started
- Proved by `test_voxcpm2_disabled_when_setting_false` in `tests/test_voxcpm2_api.py`.

#### Scenario: Disabled when the import is missing

- **WHEN** `start_voxcpm2()` runs with the setting true but `import voxcpm` raising
- **THEN** the state is `"disabled"`, no store is created and no thread is started
- **AND** the engine stays listed by configuration, so a speech or clone-create request naming it then answers the disabled 503 rather than a 404 (read from the gate order in `_voxcpm2_prepare` and `_create_voxcpm2_voice`; no route test asserts it)
- Proved by `test_voxcpm2_disabled_when_import_missing` in `tests/test_voxcpm2_api.py`.

### Requirement: The clone store is created eagerly at startup and survives unload

When the engine is enabled, startup SHALL create the VoxCPM2 clone store object (a filesystem tree under `<voices_dir>/voxcpm2/`, needing no loaded engine); the loader MUST NOT create it and an idle unload MUST NOT drop it, so it survives `ready → not_loaded`. When the engine is disabled the store is never created.

#### Scenario: An idle unload drops the engine but not the clone store

- **WHEN** the idle unload fires
- **THEN** the state is `"not_loaded"` and `voxcpm2_store` is the same object as before
- Proved by `test_voxcpm2_unload_keeps_store` in `tests/test_voxcpm2_api.py`; the startup half is proved by the scenario "state transitions".

### Requirement: VoxCPM2 503 bodies are fixed per state

The 503 bodies SHALL be fixed strings: `not_loaded` and `loading` → `voxcpm2 is still loading (first start downloads about 4.7 GB of weights)`; `error` → `voxcpm2 encountered an error and is unavailable`; `disabled` (listed by configuration but not startable) → `voxcpm2 is disabled; set SPEAKEASY_TTS_VOXCPM_ENABLED=true to enable it`. The bad-take body is its own requirement.

#### Scenario: 503, 401 states

- **WHEN** speech is called with `model=voxcpm2` in `not_loaded`, `loading` or `error`
- **THEN** each answers 503 with the correct fixed message for its state
- **AND** with the engine disabled by configuration the model is unlisted, so the answer is 404 (see "voxcpm2 disabled → absent from listing, speech/clone 404")
- **AND** with an API key configured and none sent, the response is 401
- Proved by `test_voxcpm2_speech_503_401` in `tests/test_voxcpm2_api.py`.

#### Scenario: The 503 body per state, byte-exact

- **WHEN** `voxcpm2_unavailable()` builds the 503 for `disabled`, `not_loaded`, `loading` and `error` while `voxcpm2_error` holds a leaked detail
- **THEN** each body is exactly `{"error": {"message": <that state's fixed string>}}` and contains no part of the detail
- **AND** in `ready` no 503 is built
- Proved by `test_voxcpm2_503_body_per_state` and `test_voxcpm2_503_is_none_when_ready` in `tests/test_voxcpm2_api.py`.

### Requirement: Every VoxCPM2 route requires the bearer token

The speech, clone-create, clone-delete and voice-listing routes SHALL sit behind the existing bearer token (`require_auth`): a missing or wrong key is 401. `/health`, `/health/ready`, `GET /` and `/static/*` MUST stay open.

#### Scenario: Auth on the VoxCPM2 routes

- **WHEN** an API key is configured and a VoxCPM2 speech request, a clone create or a clone delete is sent without it
- **THEN** the response is 401 `Invalid or missing API key`
- Proved by the 401 step of `test_voxcpm2_speech_503_401` in `tests/test_voxcpm2_api.py` and `test_delete_401` in `tests/test_tts.py`.

### Requirement: Readiness reports the VoxCPM2 state

`GET /health/ready` SHALL carry `"voxcpm2"` beside `"tts"`, one of `disabled` | `not_loaded` | `loading` | `ready` | `error`, and its `models` array SHALL name the listed ids; readiness MUST NOT wait on the engine.

#### Scenario: readiness reports voxcpm2 state

- **WHEN** `voxcpm2_state` is `"ready"` and `GET /health/ready` is called
- **THEN** the response is 200 and includes `"voxcpm2": "ready"`
- **AND** Reverb's `"tts"` field is untouched
- Proved by `test_ready_reports_voxcpm2_state` in `tests/test_voxcpm2_api.py`.

### Requirement: A VoxCPM2 clone create stores the reference and never runs the model

`POST /v1/audio/voices` with `model=voxcpm2` SHALL decode the upload with `faster_whisper.audio.decode_audio(data, sampling_rate=16000)` (never through Reverb's sample rate), store it as a 16 kHz mono PCM_16 WAV plus a JSON sidecar, and answer 201 built from the values it holds without reading the files back. `text` is optional (`transcript` null when omitted or blank); `language` (default `en`) is stored verbatim; `voice_id` defaults to `clone-<hex8>`. No inference runs.

#### Scenario: clone create stores reference, no model call

- **WHEN** a 3 s WAV is uploaded with `model=voxcpm2`, `voice_id="clone-abc"` and a transcript
- **THEN** the response is 201 with `id`, `object: voice`, `type: clone`, `engine: voxcpm2`, `language`, `transcript` and an integer `created`
- **AND** `clone-abc.wav` (16 kHz, mono, 48000 samples) and `clone-abc.json` exist, and the VoxCPM2 engine's `synthesize` was never called
- Proved by `test_voxcpm2_clone_create_stores_only` in `tests/test_voxcpm2_api.py`.

#### Scenario: clone create with text optional for voxcpm2

- **WHEN** an upload with `model=voxcpm2` carries no `text`
- **THEN** the response is 201 and `transcript` is `null` in the body and on disk
- Proved by `test_voxcpm2_clone_create_no_text_ok` in `tests/test_voxcpm2_api.py`.

#### Scenario: Language is stored verbatim and the body never reads the files back

- **WHEN** a clone is created with `language="xx"` and a store whose `info` raises if called
- **THEN** the response is 201, `language` is `"xx"` in the body and in the JSON, and `info` is never called
- Proved by `test_voxcpm2_clone_language_stored_verbatim` and `test_voxcpm2_clone_create_body_not_read_back` in `tests/test_voxcpm2_api.py`.

### Requirement: Clone create is gated by the VoxCPM2 state and triggers the load

A VoxCPM2 clone-create in `not_loaded` SHALL start the single-flight load through the state lock and answer the loading 503; in `loading` or `error` it answers that state's 503; 201 only in `ready`, under `voxcpm2_create_lock` and never `tts_lock`. `text` stays required for a Reverb clone (400 when empty).

#### Scenario: clone create during load returns 503 and starts load in not_loaded

- **WHEN** `POST /v1/audio/voices` is called with `model=voxcpm2` in `loading`
- **THEN** the response is 503 with the loading reason and nothing is written
- **AND** in `not_loaded` the response is 503 with the `not_loaded` reason, the state becomes `loading` and exactly one load starts
- **AND** in `error` the response is 503 with the error reason
- **AND** in `ready` the response is 201: the reference is stored and no model runs
- Proved by `test_voxcpm2_clone_during_load` and `test_voxcpm2_clone_gated_states_503` in `tests/test_voxcpm2_api.py`.

#### Scenario: clone create with text required for Reverb

- **WHEN** an upload with `model=reverb-tts` carries no `text`
- **THEN** the response is the 422 FastAPI raised for a missing `text` before it became optional, or 400 for a blank one; the VoxCPM2 path does not break it
- Proved by `test_clone_validation_errors` in `tests/test_tts.py`, adapted to send the required model field.

### Requirement: Clone upload limits are unchanged

A reference over 20 MB SHALL answer 413; one under 1 s or over 30 s, or one that cannot be decoded, 400 with a fixed message and no exception text. The limits are Reverb's and apply to both engines.

#### Scenario: clone upload limits (VoxCPM2 path)

- **WHEN** a clone create uploads more than 20 MB, a 0.5 s clip, a 31 s clip, or bytes that are not audio
- **THEN** the answers are 413, 400, 400 and 400 `could not decode the reference audio`
- **AND** no decoder or path text leaks into the body, and nothing is stored
- Proved by `test_voxcpm2_clone_upload_limits` in `tests/test_voxcpm2_api.py`.

### Requirement: A clone id is validated before any path is built

A clone id SHALL match `^[a-z0-9][a-z0-9-]{1,63}$` by `fullmatch` in both stores before any path is built; an invalid id is a 400 (`invalid voice id ...`) at create and an unknown-voice 400 at speech, and MUST write nothing and create no directory. The WAV path handed to the library comes from the store's validated `_path`.

#### Scenario: store rejects invalid ids

- **WHEN** ids with path traversal, uppercase, too short or too long are passed to `VoxCPM2VoiceStore`
- **THEN** `ValueError` is raised; `exists()` returns `False`
- **AND** nothing is created anywhere, not even the store directory
- Proved by `test_invalid_ids_rejected_before_touching_disk` in `tests/test_voxcpm2_store.py`.

#### Scenario: A traversal id never becomes a path

- **WHEN** `reference_path("../etc/passwd")` is called on the store
- **THEN** `ValueError` is raised before any path is used
- **AND** a create with a traversal, uppercase, one-character, 65-character or newline id is 400 `invalid voice id ...` and stores nothing
- **AND** the id lookup behind a 409 builds a path but never a store: the voices directory stays absent
- Proved by `test_reference_path_rejects_traversal` in `tests/test_voxcpm2_store.py`, `test_invalid_voxcpm2_voice_ids_rejected` and `test_voice_id_lookup_creates_no_voices_directory` in `tests/test_voxcpm2_api.py`.

#### Scenario: A hostile voice id on speech is an unknown voice

- **WHEN** speech is called with `voice` set to `../etc/passwd`, `A_b` or `clone\n`
- **THEN** each answer is 400 `unknown voice ...`, the model is never called and the hostile ids store nothing
- Proved by `test_voxcpm2_speech_rejects_invalid_voice_ids` in `tests/test_voxcpm2_api.py`.

### Requirement: Clone ids are unique across both engines

A create SHALL answer 409 when the id is already a Reverb clone (its `.npz` on disk, even with Reverb disabled, loading or in error), a VoxCPM2 clone, or — while Reverb is loaded — a preset name. This holds in both directions, so one id is owned by one engine.

#### Scenario: clone create id collision across engines

- **WHEN** a Reverb clone is saved as `"shared-id"` and `POST /v1/audio/voices` is called with `model=voxcpm2` and `voice_id="shared-id"`
- **THEN** the response is 409 and no VoxCPM2 clone is written
- Proved by `test_voxcpm2_clone_cross_engine_collision` in `tests/test_voxcpm2_api.py`.

#### Scenario: The reverse collision and the on-disk collision with Reverb not loaded

- **WHEN** a Reverb create names a VoxCPM2 clone's id
- **THEN** the response is 409 and no `.npz` is written
- **AND** when the Reverb store object is absent (Reverb not loaded or disabled) but `<voices_dir>/<id>.npz` exists, a VoxCPM2 create for that id is 409 `voice '<id>' already exists`
- Proved by `test_voxcpm2_clone_id_collides_with_reverb_clone`, `test_voxcpm2_clone_id_collides_with_reverb_clone_on_disk` and `test_voxcpm2_clone_id_collides_with_reverb_clone_when_disabled` in `tests/test_voxcpm2_api.py`.

#### Scenario: A preset name is 409 while Reverb is loaded

- **WHEN** a VoxCPM2 create names a Reverb preset id
- **THEN** the response is 409 `'<id>' is a preset voice` and nothing is stored
- Proved by `test_voxcpm2_clone_preset_name_409` in `tests/test_voxcpm2_api.py`.

### Requirement: Concurrent creates for one id give exactly one 201

`voxcpm2_create_lock` SHALL span the both-stores existence check through the save on both engines' create paths, so two creates for one id — same engine or cross-engine — give exactly one 201 and one 409.

#### Scenario: Two concurrent clone-creates for the same id

- **WHEN** two VoxCPM2 creates for one id run at once
- **THEN** the statuses are exactly `[201, 409]` and the clone exists once
- **AND** when a Reverb create is parked between its re-check and its save and a VoxCPM2 create for the same id starts, the VoxCPM2 create waits and answers 409; the Reverb create answers 201 and the listing shows the id once
- Proved by `test_voxcpm2_concurrent_clone_create_one_wins` and `test_concurrent_clone_create_cross_engine_one_wins` in `tests/test_voxcpm2_api.py`.

### Requirement: DELETE resolves the id against the VoxCPM2 store first

`DELETE /v1/audio/voices/{voice_id}` SHALL delete a VoxCPM2 clone from disk at once — a filesystem operation needing no loaded engine, in any state — and answer 200 with `"engine": "voxcpm2"`. Two concurrent deletes of one clone both report success (`unlink(missing_ok=True)`); the other engine's store is never touched. An id in neither store is 404.

#### Scenario: delete returns engine

- **WHEN** a VoxCPM2 clone is deleted with the engine in `not_loaded`
- **THEN** the response is 200 `{"id", "object": "voice", "deleted": true, "engine": "voxcpm2"}` and the clone is gone
- **AND** when a Reverb clone is deleted, the response carries `"engine": "reverb-tts"`
- Proved by `test_delete_returns_engine` in `tests/test_voxcpm2_api.py`.

#### Scenario: delete traverses both stores

- **WHEN** `DELETE` is called with an id that exists in neither store
- **THEN** the response is 404 `no saved voice 'never-saved'`; the delete checks the VoxCPM2 store first, then the Reverb store
- Proved by `test_delete_checks_both_stores` in `tests/test_voxcpm2_api.py`.

#### Scenario: A delete that loses the race still answers 200

- **WHEN** two deletes of one clone pass the existence check and the other's unlink lands first
- **THEN** the loser answers 200 with `"engine": "voxcpm2"`, not a 500
- **AND** deleting a VoxCPM2 clone leaves the Reverb store's clones untouched
- Proved by `test_voxcpm2_delete_of_a_clone_that_vanishes_first` and `test_delete_voxcpm2_leaves_reverb_store_untouched` in `tests/test_voxcpm2_api.py`.

### Requirement: A Reverb clone's delete keeps Reverb's gate

An id not found in the VoxCPM2 store SHALL fall through to the Reverb path exactly as before: `tts_unavailable()` gates it, so while Reverb is loading, disabled or in error the delete answers Reverb's fixed 503 in every VoxCPM2 state — no Reverb status change. With Reverb ready, an unknown id is 404 `no saved voice '<id>'` and a Reverb clone 200 with `"engine": "reverb-tts"`; while VoxCPM2 is disabled its store does not exist, so every delete takes this path.

#### Scenario: Delete of a Reverb clone while Reverb is not ready

- **WHEN** `DELETE /v1/audio/voices/anything` is called while Reverb is in `error` and no VoxCPM2 store exists
- **THEN** the response is 503 `tts encountered an error and is unavailable` — Reverb's own fixed reason; the VoxCPM2 state plays no part
- Proved by `test_delete_503` in `tests/test_tts.py`.

### Requirement: The voice listing answers when either engine is enabled

`GET /v1/audio/voices` SHALL answer 200 whenever VoxCPM2 is enabled — in any state, clones from disk, presets only while Reverb is ready — or Reverb is ready, and 503 only when VoxCPM2 is disabled and Reverb is not ready, with Reverb's byte-identical 503 body. The listing MUST NOT trigger a load and MUST NOT bump last-used.

#### Scenario: list when both engines unavailable → 503

- **WHEN** `tts_voxcpm_enabled` is false (voxcpm2 disabled) and `tts_state` is not `ready`
- **THEN** `GET /v1/audio/voices` is 503
- **AND** with voxcpm2 enabled in any state (even `not_loaded` — clones from disk), the listing answers 200
- Proved by `test_list_voices_503_both_unavailable` in `tests/test_voxcpm2_api.py`.

#### Scenario: Only VoxCPM2 enabled

- **WHEN** Reverb is disabled and VoxCPM2 is `not_loaded` with an empty store
- **THEN** the listing is 200 with `object: list`, an empty `data` and no `languages`
- Proved by `test_list_voices_voxcpm2_only_enabled` in `tests/test_voxcpm2_api.py`.

#### Scenario: A listing never starts the loader

- **WHEN** `GET /v1/audio/voices` is called in `not_loaded`
- **THEN** the response is 200, no load thread is spawned and the state stays `not_loaded`
- Proved by `test_list_voices_does_not_trigger_load` in `tests/test_voxcpm2_api.py`.

### Requirement: Every voice object names its engine and the listing keeps Reverb's order

Every voice object SHALL carry `"engine"` (`reverb-tts` or `voxcpm2`); the body's `engines` SHALL be the sorted ids whose voices appear in the response; `data` lists Reverb presets, then Reverb clones, then VoxCPM2 clones, each group sorted by id. A clone deleted mid-listing is absent — never a 500.

#### Scenario: list includes both engines

- **WHEN** a Reverb engine (presets plus one clone) and a VoxCPM2 store (one clone) are present and `GET /v1/audio/voices` is called
- **THEN** `engines` is `["reverb-tts", "voxcpm2"]`, `data` has `engine` on every object, and Reverb presets and clones appear first, then the VoxCPM2 clone with its `language`, `transcript` and integer `created`
- Proved by `test_list_voices_both_engines` in `tests/test_voxcpm2_api.py`.

#### Scenario: Clones of both engines are sorted by id within their group

- **WHEN** both stores hold clones out of order
- **THEN** `data` lists the presets, then the Reverb clones, then the VoxCPM2 clones, each group sorted by id
- Proved by `test_list_voices_clones_of_both_engines_sorted_by_id` in `tests/test_voxcpm2_api.py`.

#### Scenario: clone deleted mid-listing absent

- **WHEN** a clone's files vanish between the listing scan and the read (its JSON already gone, its WAV still there)
- **THEN** it is absent from `data` and the response is 200 — no 500
- Proved by `test_list_voices_voxcpm2_clone_deleted_mid_listing` in `tests/test_voxcpm2_api.py`.

### Requirement: The voice listing carries languages only while Reverb is ready

`languages` SHALL be present with Reverb's value whenever Reverb is ready and omitted otherwise (Reverb disabled or not ready); the page keeps the language-select content across re-renders and refills it when a later listing carries the key.

#### Scenario: languages present when Reverb ready, omitted otherwise

- **WHEN** `tts_state` is `ready` and `GET /v1/audio/voices` is called
- **THEN** `languages` is present with today's pinned value `["de","en","es","fr","it","pl","pt"]`
- **AND** when `tts_state` is `disabled`, `languages` is absent from the body
- Proved by `test_list_voices_languages_present_when_reverb_ready` in `tests/test_voxcpm2_api.py`.

#### Scenario: list when Reverb is loading, VoxCPM2 ready

- **WHEN** Reverb is loading and a VoxCPM2 clone exists
- **THEN** Reverb presets are absent, the VoxCPM2 clone is present, `engines` is `["voxcpm2"]` and `languages` is absent
- Proved by `test_list_voices_mixed_states` in `tests/test_voxcpm2_api.py`.

### Requirement: A VoxCPM2 clone is a 16 kHz WAV plus a JSON sidecar under voxcpm2/

A clone SHALL live at `<voices_dir>/voxcpm2/<voice_id>.wav` — 16 kHz mono PCM_16, decoded from the upload — with `<voice_id>.json` `{"engine": "voxcpm2", "language": <string or null>, "transcript": <string or null>, "seconds": <float>, "created": <int>}`: `language` the form value verbatim, `transcript` the form's `text` or null, `seconds` the decoded duration. The store directory is created with `0o700` on the first save.

#### Scenario: store round-trip

- **WHEN** a valid id's WAV and JSON are saved, listed via `listing()`, read via `info()`, then deleted
- **THEN** all operations succeed; the WAV is 16 kHz mono PCM_16 with the saved samples; the JSON has exactly the five keys with `engine: voxcpm2`; after the delete `exists()` is `False`
- Proved by `test_store_layout_and_roundtrip` and `test_delete_twice_and_unknown` in `tests/test_voxcpm2_store.py`.

#### Scenario: Language round-trips verbatim and defaults to null

- **WHEN** a clone is saved with `language="Klingon (KLI) 42!"` and another with none
- **THEN** the first reads back exactly that string; the second's `language` is null
- **AND** constructing the store touches nothing; the first save creates `<voices_dir>/voxcpm2/` with mode `0o700`
- Proved by `test_language_round_trips_verbatim`, `test_language_defaults_to_null` and `test_directory_created_on_first_use` in `tests/test_voxcpm2_store.py`.

### Requirement: The JSON sidecar is the existence marker

`save()` SHALL write the WAV first and the JSON second, each through a temp file and `os.replace`; `listing()` and `exists()` count a clone only when both files are present and the JSON is readable, so a WAV without its JSON (a crash between the two writes, an orphan) is never listed. `delete()` removes the JSON first, then the WAV, both `missing_ok=True`, and a leftover JSON whose WAV vanished is cleaned up.

#### Scenario: store lists only complete clones

- **WHEN** a directory holds a complete clone (`.wav` + `.json`) and an incomplete one (`.wav` only, or a corrupt JSON)
- **THEN** only the complete clone appears in `listing()` and `ids()`
- Proved by `test_wav_without_json_is_not_listed`, `test_listing_skips_corrupt_json` and `test_listing_skips_invalid_stem` in `tests/test_voxcpm2_store.py`.

#### Scenario: store writes JSON last

- **WHEN** `save()` is called
- **THEN** the `.wav` rename publishes before the `.json` rename; a crash between the two leaves the clone unlisted
- Proved by `test_save_writes_wav_before_json` in `tests/test_voxcpm2_store.py`.

#### Scenario: Delete removes the JSON first and tolerates a missing file

- **WHEN** `delete()` runs on a saved clone, then again, then on an unknown id
- **THEN** the first returns `True` and leaves the directory empty; the second and the unknown return `False`
- **AND** a leftover JSON whose WAV is gone is removed and answered `False`
- Proved by `test_delete_twice_and_unknown` and `test_delete_wav_gone_json_present_removes_json` in `tests/test_voxcpm2_store.py`.

#### Scenario: A delete racing the create leaves no listed orphan

- **WHEN** a concurrent `DELETE` lands right after the create's `save()` and the create has already built its body
- **THEN** the create answers 201, the deleted clone is absent from the listing, and a WAV written without its JSON is unlisted too
- Proved by `test_voxcpm2_clone_deleted_mid_create_leaves_no_listed_orphan` in `tests/test_voxcpm2_api.py`.

### Requirement: The Reverb store leaves the voxcpm2 subtree alone

Reverb clones SHALL stay `<voices_dir>/<voice_id>.npz`, unchanged; ReverbEngine's loader creates the root `voices_dir`, VoxCPM2 creates only the `voxcpm2/` subdirectory, and the Reverb store neither lists nor deletes VoxCPM2 files.

#### Scenario: The Reverb store ignores the voxcpm2 subtree

- **WHEN** a VoxCPM2 clone exists under `<voices_dir>/voxcpm2/` and a Reverb `VoiceStore` is opened on the same root
- **THEN** its `listing()` and `ids()` are empty, its `delete()` answers `False` for the clone, and the VoxCPM2 files are untouched
- Proved by `test_reverb_store_ignores_the_voxcpm2_subtree` in `tests/test_voxcpm2_store.py`.

### Requirement: A clone that vanishes between check and use never raises

For every pair where a clone is checked and then used, a clone that vanishes between the two calls SHALL answer as an unknown voice, never a 500: on the speech path (`exists` → `info`/`_path` → the library's `FileNotFoundError`) it is the unknown-voice 400; a listing omits it; a delete reports success; a delete during a load or an unload succeeds, the store being separate from the engine's lifecycle.

#### Scenario: clone deleted between check and engine call

- **WHEN** a clone is deleted after the route's `exists`/`info` check and before the engine reads its WAV, so the library raises `FileNotFoundError`
- **THEN** the response is 400 `unknown voice`, never a 500
- Proved by `test_voxcpm2_clone_deleted_between_check_and_engine_call` in `tests/test_voxcpm2_api.py`; the other pairs are proved by the scenarios "clone deleted between resolution and library call", "clone deleted mid-listing absent" and "A delete that loses the race still answers 200".

### Requirement: No exception text reaches a client body

Every VoxCPM2 error body SHALL be a fixed string per state; exception text (`voxcpm2_error`, a decoder failure, an engine failure) MUST be logged and never returned. An engine failure that is neither a bad take nor a vanished clone is a 500 with the fixed body `voxcpm2 failed to generate speech`.

#### Scenario: No exception text in a speech error body

- **WHEN** the engine raises `RuntimeError("boom <secret path>")` during a speech request
- **THEN** the response is 500 (or 503) with a fixed body that contains neither `boom` nor the secret
- Proved by `test_no_exception_text_in_voxcpm2_error_bodies` in `tests/test_voxcpm2_api.py`; the loader half is proved by the scenario "load failure sets error, no auto-retry".

### Requirement: The page keeps its CSP and writes every engine name with textContent

The CSP SHALL NOT change: no new inline script or style, no inline handler, no `innerHTML`, no third-party script. The engine selector, the new fields and every engine name, voice name and error message are written with `textContent` and `createElement`; the API key stays in `sessionStorage`.

#### Scenario: index page unchanged CSP

- **WHEN** `GET /` is fetched
- **THEN** the `Content-Security-Policy` header equals the pinned CSP, with `nosniff` and `no-referrer` beside it
- **AND** `index.html`, `app.js` and `style.css` contain no `innerHTML`, no inline style attribute, no inline handler and no inline `<script>` body or `<style>` block
- Proved by `test_index_page` (existing, extended) and `test_static_source_is_csp_safe` in `tests/test_ui.py`.

### Requirement: The page offers an engine selector on both panels and never an unlisted engine

The speak and clone panels SHALL each carry an engine `<select>` with `reverb-tts` (default) and `voxcpm2`; the page SHALL send `model` on every speech and clone request, and MUST remove the `voxcpm2` option (hidden and disabled) while `/health/ready` reports `voxcpm2` as `disabled`.

#### Scenario: new controls present

- **WHEN** the page source is read
- **THEN** `speak-engine` and `clone-engine` selects exist with the options `reverb-tts` (selected) and `voxcpm2`; the `cfg` range input, the `design` and `style` text areas and the VoxCPM2 control group exist, the group hidden by default
- Proved by `test_engine_selectors_exist_and_default_to_reverb`, `test_cfg_control_bounds_and_default` and `test_design_and_style_controls_are_present_and_bounded` in `tests/test_ui.py`.

#### Scenario: page engine selector hides voxcpm2 when disabled

- **WHEN** the page loads and `/health/ready` reports `voxcpm2: "disabled"`
- **THEN** both selectors' `voxcpm2` option is removed from the list, hidden and disabled; the rule follows the reported state
- Proved by `test_engine_selector_hides_voxcpm2_when_disabled` in `tests/test_ui.py`.

### Requirement: Switching engines filters the voices and shows only that engine's controls

Switching engines SHALL rebuild the voice list with only the selected engine's voices (`"default"` first, then clones, under `voxcpm2`); under `voxcpm2` the language select is hidden but kept, and the `cfg` (1.0 to 5.0, step 0.1, default 2.0), `design` (300 characters, disabled while a clone is selected) and `style` (200 characters) controls appear. The clone panel hides language and makes `text` optional; the speech body carries the VoxCPM2-only fields only under `voxcpm2`.

#### Scenario: engine switch filters voices

- **WHEN** the engine is switched to `voxcpm2`
- **THEN** the voice `<select>` is rebuilt with only `"default"` and the VoxCPM2 clones; Reverb presets are gone
- Proved by `test_voice_list_is_filtered_to_the_selected_engine` in `tests/test_ui.py`.

#### Scenario: Engine switch shows the VoxCPM2 controls and hides language

- **WHEN** `applySpeakEngine()` runs for `voxcpm2`
- **THEN** the VoxCPM2 control group is shown, the language label hidden, and the voices refilled; the clone panel's `applyCloneEngine()` swaps the transcript label to `Transcript (optional for VoxCPM2)` and hides the language label
- **AND** the speech payload sends `cfg`, `design`, `style` and `"default"` only for `voxcpm2`, and `language` only for Reverb; the transcript is required unless the engine is `voxcpm2`; the clone list shows every clone's engine and a delete button for each
- Proved by `test_engine_switch_shows_the_voxcpm2_controls_and_hides_language`, `test_clone_panel_engine_selector_and_optional_transcript`, `test_speech_payload_sends_voxcpm2_fields_only_for_voxcpm2` and `test_clone_list_shows_each_engine_and_deletes_both` in `tests/test_ui.py`.

### Requirement: A request made while VoxCPM2 loads is held and re-sent once

On a VoxCPM2 503 with the loading reason (speech or clone-create, on first use or after an idle unload) the page SHALL re-enable the button, show its own loading message, hold the request, poll `/health/ready` every 5 s while the state is `loading` in one loop, and on `ready` re-send the held request exactly once, reload the voices and clear the error; on `error` or any other status it discards the held request.

#### Scenario: The page polls readiness every five seconds while loading

- **WHEN** a request is held with `LOAD_POLL_MS = 5000`
- **THEN** one loop reads `body.voxcpm2` through `voxcpm2State()`, keeps polling only while the state is `loading`, and stops on every other status
- **AND** a second held request joins the running loop; the poll token is held across the readiness probe and released before the pending request is taken
- Proved by `test_loading_state_polls_readiness_at_five_seconds`, `test_the_poll_token_is_held_across_the_readiness_probe` and `test_readiness_reader_returns_the_voxcpm2_state` in `tests/test_ui.py`.

#### Scenario: The pending request is taken once and re-sent once

- **WHEN** the state becomes `ready`
- **THEN** the loop releases the token, takes and clears the pending request, refreshes the status, reloads the voices, clears the error and re-sends it once (`runSpeech` or `runCloneSave`)
- **AND** both the speak panel and the clone panel hold their request and start or join the poll on a 503 whose state is `loading`
- Proved by `test_pending_request_is_taken_once_and_resent_once` and `test_both_panels_hold_the_request_while_the_engine_loads` in `tests/test_ui.py`.

### Requirement: The page maps each VoxCPM2 state to its own message

On a VoxCPM2 503 the page SHALL show the message of its own per-state table — disabled, loading, error, and bad take (a 503 from a ready engine) — chosen from the readiness state and never from the API body; a 400 shows the API's message verbatim. The API's 503 bodies are the authoritative contract, tested byte-exact.

#### Scenario: The page's 503 messages are its own table

- **WHEN** a VoxCPM2 request answers 503
- **THEN** the page decides the message from `voxcpm2State()` — `disabled`, `error` or `ready` (bad take), else loading — with its own four strings, never the API body
- **AND** a 400 shows `body.error.message` verbatim
- Proved by `test_voxcpm2_503_messages_are_the_pages_own_table` in `tests/test_ui.py`.
