# Proposal: opaque-error-bodies

## Why

The owner, 2026-11-29, on the 503 bodies:

> I wouldn't have the 503 say anything about the backend if this is hosted somewhere public you just gave out what server is running the inference which is bad.

> the log should show that error string but the 503 facing the user should not.

And on a disabled engine:

> one nit if voxcmp2 is disabled it shouldn't be in the model list and as such would return a 404 when trying to use it.

> A disabled engine is unlisted, so a request naming it is the unknown-model 404; no 503 explains a disabled engine.

The nano-vLLM change applies both to VoxCPM2. As built (`src/speakeasy/server.py` at `f2d8693`),
Reverb and transcription still do the opposite. Reverb's three 503s (210-219) name the weight
size, the setting and the extra; a Reverb disabled by a missing `tts` extra is still listed
(`_listed_tts_engines()`, 452-459, reads the setting alone) and answers that 503; the
transcription 503s (1617-1627) return the load exception's own text (`whisper failed to load:
{e}`, `moonshine failed to load: {e}`), which `tests/test_server.py:258-318` pins.

## What Changes

- Reverb's 503 bodies become two fixed strings, `tts is still loading` and `tts encountered an
  error and is unavailable`: the engine and its state, no setting, extra, install command or
  weight size. The `tts is disabled` row goes; the detail was and stays in the server log.
- A Reverb that started disabled — the setting off, or `reverb_tts` not importable — is unlisted
  from `GET /v1/models` and readiness' `models`: a speech or clone-create request naming it is
  the unknown-model 404, exactly as the setting-off case already is. The voices listing answers
  503 only for a listed Reverb that is loading or in error (with VoxCPM2 disabled), and 200 with
  an empty list when both engines are disabled; a delete that falls through to a disabled Reverb
  answers the route's own 404 `no saved voice '<id>'`.
- Transcription's 503 body becomes `<model> failed to load`, built from the request's `model`;
  `startup_error` and `moonshine_error` are no longer read on the request path, and the fallback
  `models not loaded` goes. The exception's text stays in the startup log lines (141, 155).
- Tests: the string pins and the two transcription bodies change; four tests are added; the
  README's two sentences that describe the listing and the 503 change.
- Removes: the census is `design.md` §7 — two Reverb strings, the `models not loaded` fallback,
  the `disabled` key of the 503 table, `moonshine_error` (write-only after the change).

### Non-goals

- No route reordering beyond what the second ruling forces: the listing check stays the first
  gate of speech and clone-create, and the voices listing and the delete keep their gate order.
- No change to readiness' `status`, `device`, `models`, `tts` and `voxcpm2` keys: only its error
  `detail` changes, because `/health/ready` is open and answers Whisper's exception text today —
  the first ruling's class, on an endpoint that needs no key (`design.md` §4).
- No page redesign: the selectors hide a disabled Reverb as they already hide a disabled VoxCPM2
  (the main spec's "never an unlisted engine"), and the page says when no engine is enabled; its
  own messages are unchanged (`design.md` §5).
- No change to VoxCPM2's 503s, listing or routes: the nano-vLLM change carries both rulings for
  that engine, including the listing requirement it modifies.
- No change to the 404 body, its echo bound, the 400/422/409 bodies, the streaming contract or
  the lock protocol.
- No new setting, dependency, image change, `pyproject.toml`, `uv.lock` or Dockerfile edit.

## Impact

Requirements ADDED (2) and MODIFIED (7), by capability and header (none REMOVED):

- tts-voice-cloning-ui — "Readiness and the model listing report the TTS engine": `reverb-tts`
  is listed while the setting is true and the engine did not start disabled; the third scenario
  gains the extra-missing case and the 404 it produces.
- tts-voice-cloning-ui — "TTS endpoints answer 503 with a fixed reason while the engine is not
  ready": two strings instead of three; the four scenarios state the 200-empty listing and the
  delete's 404 for a disabled Reverb beside the kept 503s.
- transcription-no-default-model — "A configured engine that failed to load stays listed and
  answers 503": the body is `<model> failed to load`, never the stored reason; the two scenarios
  keep their titles with the new body and name the log lines.
- tts-voice-cloning-ui — ADDED "Readiness' error names the model, not the exception": the open
  endpoint's 503 carries `whisper-1 failed to load`, never the stored exception.
- tts-voice-cloning-ui — ADDED "The page says when no TTS engine is enabled": both disabled →
  `MSG.disabled` in both error lines, from readiness.
- tts-voxcpm2-engine — "GET /v1/models lists TTS engine ids by configuration": the superset of
  the nano-vLLM change's block (its four scenarios kept byte-identical) with the Reverb half
  aligned — each engine listed only when it did not start disabled.
- tts-voxcpm2-engine — "The page offers an engine selector on both panels and never an unlisted
  engine": the `reverb-tts` option is removed while `tts` is `disabled`, as `voxcpm2`'s is.
- tts-voxcpm2-engine — "Reverb speech keeps its own gate and protocol": the loading string
  without the weight size; a disabled Reverb is 404 before the gate.
- tts-voxcpm2-engine — "A Reverb clone's delete keeps Reverb's gate": disabled is the route's
  404, loading and error keep the 503.
- tts-voxcpm2-engine — "The voice listing answers when either engine is enabled": 503 only for
  a listed Reverb that is not ready; 200 empty when both engines are disabled.

Relied on without altering: tts-voxcpm2-engine's "A speech or clone request must name a listed
engine" and "The unknown-model 404 body names the listing and bounds the echo" (cited);
tts-voice-cloning-ui's "No response body carries exception text" (already true, unchanged);
transcription-no-default-model's "The page shows the server's error in listen-error" (the page
shows the new body as it is); tts-streaming and tts-speech-samples (quote no Reverb body). The
nano-vLLM change's other blocks and the load-guard change's blocks are untouched; the one block
two active changes modify, the listing, is the superset here and archives after the nano-vLLM
change (`design.md` §8.5).

Code: `src/speakeasy/server.py` — `tts_unavailable()`, `_listed_tts_engines()`,
`list_voices()`, `delete_voice()`, `transcribe()`'s two 503s, `ready()`'s error body,
`moonshine_error`; `src/speakeasy/static/app.js` — `applyEngineAvailability()` for both engines
and the both-disabled line. Both images carry it; the real-model check on the built image is a landing step.

Docs: `README.md` lines 184-185 and 430; `README.docker.md` unchanged.

Tests: `tests/test_tts.py`, `tests/test_server.py`, `tests/test_voxcpm2_api.py`, `tests/test_ui.py`;
`tests/test_tts_streaming.py`, `tests/test_tts_load_guard.py` unchanged.
