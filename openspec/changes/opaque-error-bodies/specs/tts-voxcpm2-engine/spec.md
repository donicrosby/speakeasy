## MODIFIED Requirements

### Requirement: The page offers an engine selector on both panels and never an unlisted engine

The speak and clone panels SHALL each carry an engine `<select>` with `reverb-tts` (default) and `voxcpm2`; the page SHALL send `model` on every speech and clone request, MUST remove the `voxcpm2` option (hidden and disabled) while `/health/ready` reports `voxcpm2` as `disabled`, and MUST remove the `reverb-tts` option the same way while it reports `tts` as `disabled`, so a selector never offers an unlisted engine.

#### Scenario: new controls present

- **WHEN** the page source is read
- **THEN** `speak-engine` and `clone-engine` selects exist with the options `reverb-tts` (selected) and `voxcpm2`; the `cfg` range input, the `design` and `style` text areas and the VoxCPM2 control group exist, the group hidden by default
- Proved by `test_engine_selectors_exist_and_default_to_reverb`, `test_cfg_control_bounds_and_default` and `test_design_and_style_controls_are_present_and_bounded` in `tests/test_ui.py`.

#### Scenario: page engine selector hides voxcpm2 when disabled

- **WHEN** the page loads and `/health/ready` reports `voxcpm2: "disabled"`
- **THEN** both selectors' `voxcpm2` option is removed from the list, hidden and disabled; the rule follows the reported state
- Proved by `test_engine_selector_hides_voxcpm2_when_disabled` in `tests/test_ui.py`.

#### Scenario: page engine selector hides reverb-tts when disabled

- **WHEN** the page loads and `/health/ready` reports `tts: "disabled"`
- **THEN** both selectors' `reverb-tts` option is hidden and disabled, the rule following the reported state as the voxcpm2 rule does; with `voxcpm2` enabled the selection falls to `voxcpm2`
- Proved by `test_engine_selector_hides_reverb_tts_when_disabled` in `tests/test_ui.py`.

### Requirement: GET /v1/models lists TTS engine ids by configuration

`GET /v1/models` SHALL list `reverb-tts` whenever `SPEAKEASY_TTS_ENABLED` is true and `voxcpm2` whenever `SPEAKEASY_TTS_VOXCPM_ENABLED` is true, each only when the engine did not start disabled (an extra whose module does not import leaves it unlisted), after the transcription ids and never by load state, each as `{"id": "<engine-id>", "object": "model", "created": 0, "owned_by": "speakeasy"}`. A listed engine that is not ready keeps its 503s.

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

#### Scenario: models omits voxcpm2 when the runtime does not import

- **WHEN** `voxcpm2` is enabled by configuration but `import nanovllm_voxcpm` raises at startup
- **THEN** the state is `"disabled"` and `"voxcpm2"` is absent from the model ids, so a request naming it answers the unknown-model 404
- Proved by `test_models_omits_voxcpm2_when_import_missing` and `test_voxcpm2_unlisted_when_import_missing_is_404` in `tests/test_voxcpm2_api.py` (written by the engine slice).

### Requirement: Reverb speech keeps its own gate and protocol

A Reverb speech request SHALL pass the listing check first, then Reverb's own gate (`tts_unavailable()`, reading `tts_state` only), acquire `tts_lock`, call `synthesize` (which re-acquires the engine's `RLock` inside), release and encode outside the lock. The VoxCPM2 state MUST be irrelevant to it, and Reverb speech MUST NOT bump `voxcpm2_last_used`. A Reverb that started disabled is unlisted, so the request is the unknown-model 404 before the gate.

#### Scenario: Reverb speech runs with VoxCPM2 disabled

- **WHEN** speech is called with `model=reverb-tts` in each format while VoxCPM2 is disabled
- **THEN** every answer is 200 at 24 kHz with `X-Speakeasy-Engine` `reverb-tts`
- **AND** a listed Reverb engine that is still loading answers 503 `tts is still loading`, never a 404
- **AND** a Reverb that started disabled — the setting off, or `reverb_tts` not importable — is unlisted, so the same request is 404 `unknown model 'reverb-tts'. Known: …`, never a 503
- Proved by `test_reverb_response_formats_24k` in `tests/test_voxcpm2_api.py`, `test_listed_reverb_answers_loading_503`, `test_reverb_disabled_unlisted_404` and `test_reverb_unlisted_when_extra_missing_is_404` in `tests/test_tts.py`.

### Requirement: A Reverb clone's delete keeps Reverb's gate

An id not found in the VoxCPM2 store SHALL fall through to the Reverb path: `tts_unavailable()` gates it, so while Reverb is loading or in error the delete answers Reverb's fixed 503 in every VoxCPM2 state, and while Reverb is disabled it answers the route's own 404 `no saved voice '<id>'`, never a 503. With Reverb ready, an unknown id is the same 404 and a Reverb clone 200 with `"engine": "reverb-tts"`; while VoxCPM2 is disabled its store does not exist, so every delete takes this path.

#### Scenario: Delete of a Reverb clone while Reverb is not ready

- **WHEN** `DELETE /v1/audio/voices/anything` is called while Reverb is in `error` and no VoxCPM2 store exists
- **THEN** the response is 503 `tts encountered an error and is unavailable` — Reverb's own fixed reason; the VoxCPM2 state plays no part
- **AND** while Reverb is disabled (the setting off, or `reverb_tts` not importable) the same delete is 404 `no saved voice 'anything'`, never a 503
- Proved by `test_delete_503` and `test_delete_404_when_reverb_disabled` in `tests/test_tts.py`.

### Requirement: The voice listing answers when either engine is enabled

`GET /v1/audio/voices` SHALL answer 200 whenever VoxCPM2 is enabled — in any state, clones from disk, presets only while Reverb is ready — or Reverb is ready, and 503 with Reverb's fixed body only when VoxCPM2 is disabled and Reverb is listed but not ready (`loading` or `error`); with both engines disabled it SHALL answer 200 with an empty `data`, `engines` `[]` and no `languages`, because no 503 explains a disabled engine. The listing MUST NOT trigger a load and MUST NOT bump last-used.

#### Scenario: list when both engines unavailable → 503

- **WHEN** `tts_voxcpm_enabled` is false (voxcpm2 disabled) and `tts_state` is `loading` or `error`
- **THEN** `GET /v1/audio/voices` is 503 with Reverb's fixed body for that state
- **AND** with voxcpm2 enabled in any state (even `not_loaded` — clones from disk), the listing answers 200
- **AND** with voxcpm2 disabled and Reverb disabled too (`tts_state="disabled"`), the listing is 200 with `data: []`, `engines: []` and no `languages`
- Proved by `test_list_voices_503_both_unavailable` in `tests/test_voxcpm2_api.py`, rewritten: its 503 leg runs `loading` and `error`, its disabled leg asserts the empty 200.

#### Scenario: Only VoxCPM2 enabled

- **WHEN** Reverb is disabled and VoxCPM2 is `not_loaded` with an empty store
- **THEN** the listing is 200 with `object: list`, an empty `data` and no `languages`
- Proved by `test_list_voices_voxcpm2_only_enabled` in `tests/test_voxcpm2_api.py`.

#### Scenario: A listing never starts the loader

- **WHEN** `GET /v1/audio/voices` is called in `not_loaded`
- **THEN** the response is 200, no load thread is spawned and the state stays `not_loaded`
- Proved by `test_list_voices_does_not_trigger_load` in `tests/test_voxcpm2_api.py`.
