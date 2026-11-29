# VoxCPM2 as a second TTS engine — design record

This is the narrative of the landed VoxCPM2 engine: why it went in, what the
owner settled, what was verified before it was built, how it behaves, and what
it leaves open. It is the archived prose spec `docs/specs/tts-voxcpm2-engine.md`
(v1.4, rev4) moved into the OpenSpec store. The contract itself — the
requirements and their scenarios — lives once, in
`specs/tts-voxcpm2-engine/spec.md` in this change (the capability
`tts-voxcpm2-engine`). The prose's §3 "Orchestrator's rulings (restated as
requirements)" and §12 "Acceptance scenarios" were moved there and are not
repeated here; their codes are indexed below so a ruling can still be found.

Line numbers cited as `file:line` were read at the version the section names.
The pre-landing reads are at speakeasy `main` `c20645e`; the reads made when
this record was converted are at `main` `4639466` and say so.

## 1. Goals and non-goals

### Goals

Add VoxCPM2 as a **second, opt-in TTS engine** next to Reverb. A client selects
an engine per request with the `model` field (required): `"reverb-tts"` for
Reverb, `"voxcpm2"` for VoxCPM2.

VoxCPM2 brings: 48 kHz output, 30 languages with no language tag, a voice
designed from a written description (`design`), style hints on a clone
(`style`), and cloning that continues the reference audio when its transcript
is known (ultimate / transcript-assisted cloning). Its cost is roughly real time
per request (Reverb is 20 to 30 times faster) and 5 to 8 GB of the GPU's shared
memory while loaded.

### Non-goals

- Audio streaming (chunked transfer, Server-Sent Events). — Not this spec's;
  the capability `tts-streaming` later landed it on both engines.
- SSML markup.
- Playback-rate control for this engine — `speed` other than 1.0 is refused.
- `torch.compile` — passed as `optimize=False` always; the shipped image has no
  C compiler, and even with one it is 27% slower than eager on this GPU.
- Voice training, fine-tuning, or LoRA loading.
- User accounts, per-client API keys, or multi-tenancy beyond the existing
  single bearer token.
- Opus or OGG output.
- UI frameworks, a build step, a bundler.
- Gradio integration.
- Audio loudness normalization — output loudness varies with `cfg` and the
  seed; the owner wants to hear it before a decision.
- CUDA runtime verification — the ROCm host covers it; the CUDA image's sanity
  step imports the engine but has no NVIDIA GPU.
- Any change to Reverb's contract (`docs/specs/tts-voice-cloning-ui.md`, the
  capability `tts-voice-cloning-ui`), to the transcription endpoints, or to the
  Reverb clone files on disk (`.npz`).
- Deploying to the owner's stack — a separate go.

## 2. Owner's decisions (settled)

Copied verbatim from the brief's decisions table. The spec restates them; it
does not reopen them.

| #  | Decision            | Owner's words (2026-11-27)                                                                                                                                                                                                                                                              |
|----|---------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| D1 | VoxCPM2 goes in, as a second engine | "the VoxCPM2 voice is much clearer and has more depth than the Reverb voice"                                                                                                                                                                                                           |
| D2 | Diffusion steps     | "5 is fine but 10 is clearly better, 16 is best but not by much"                                                                                                                                                                                                                         |
| D3 | Loading             | "Load on first request, unload after 10 min idle: frees the memory between uses, and the next request after idle pays the reload"                                                                                                                                                         |
| D4 | Scope               | "Everything: the above plus transcript-assisted cloning for the closest match" (plain speech, voice clone, voice design, style hints, transcript-assisted clone)                                                                                                                          |
| D5 | Guidance strength   | "Allow cfg to be a parameter passed to the API."                                                                                                                                                                                                                                         |
| D6 | Input length        | "Same 4096 as Reverb: up to about four minutes of waiting"                                                                                                                                                                                                                               |

**Owner's ruling (2026-11-27), rev4 — `model` required and listed, `voice`
length cap, no default engine.** His words, verbatim:

> Yes add cap
> I want you also return 404 if model isn't listed. There should be no default model.

The first line answers the question put to him: cap the speech request's
`voice` at 64 characters.

**The cost of the wait this design adds.** The first request that names
VoxCPM2 answers 503 and pays the load: 15.29 s from a warm cache (V16), minutes
on a cold one (the 4.7 GB download, risk 5). Every idle period past
`tts_voxcpm_idle_seconds` (default 600) costs the same reload on the next
request. Accepted by the owner in D3: "frees the memory between uses, and the
next request after idle pays the reload". The page hides the wait behind a
5-second readiness poll and re-sends the held request once (the requirement "A
request made while VoxCPM2 loads is held and re-sent once").

## 3. Where the ruling codes landed

The prose was written with ruling codes; the delta spec is written without
them. This index keeps the codes traceable. Each entry names the requirement
that now carries the obligation; the obligation is stated only there.

### Orchestrator's rulings (the brief's section 5)

| #   | Requirement it became |
|-----|-----------------------|
| R1  | "VoxCPM2 loads lazily on the first request that names it", "The load is single-flight" |
| R2  | "VoxCPM2 unloads after the idle period" |
| R3  | "One TTS lock serialises inference across both engines" |
| R4  | "Each engine gates its own requests" |
| R5  | "A speech or clone request must name a listed engine", "GET /v1/models lists TTS engine ids by configuration", "The model field selects the engine" |
| R6  | "A VoxCPM2 voice is default or a saved clone", "VoxCPM2 seeds the take under its lock" |
| R7  | "VoxCPM2 has no rate control" |
| R8  | "cfg, design and style are VoxCPM2-only fields" |
| R9  | "design and style are mutually exclusive and cannot carry the library's syntax", "The server builds the library text from design or style" |
| R10 | "A VoxCPM2 clone create stores the reference and never runs the model" |
| R11 | "Clone ids are unique across both engines", "DELETE resolves the id against the VoxCPM2 store first" |
| R12 | "VoxCPM2 refuses a bad take instead of letting the library retry", "A bad take answers a fixed 503, never a silent retry" |
| R13 | "VoxCPM2 constructs the library with fixed loader arguments", "VoxCPM2 generates one take with fixed library arguments", "VoxCPM2 disables cuDNN only on a HIP build" |
| R14 | "A speech response is encoded at the engine's sample rate and names the engine" |
| R15 | "Both images install the VoxCPM2 extra and import it in their sanity step" |
| R16 | "No audio normalisation" |

### Reviewer mechanical completions

| #    | Subject | Requirement it became |
|------|---------|-----------------------|
| MF-13 | Listing restores Reverb's `languages` and 503 strings (O-R7a) | "The voice listing carries languages only while Reverb is ready", "The voice listing answers when either engine is enabled" |
| MF-14 | Clone-create gating locked to the state table (O-R1a) | "Clone create is gated by the VoxCPM2 state and triggers the load" |
| MF-15 | Voice-listing gate stated once (O-R8a) | "The voice listing answers when either engine is enabled" |
| MF-16 | Last-used bump removed from clone-create, listing and delete (O-R4a) | "VoxCPM2 unloads after the idle period" |
| MF-17 | Fake module pinned to the `(audio, bad_case)` tuple (R12/SEC-V8) | Superseded by the as-built `BadTake` exception — see §5, disagreement 1 |
| MF-18 | Clone-create decode path named (O-R6a) | "A VoxCPM2 clone create stores the reference and never runs the model" |
| MF-19 | Load trigger uses dedicated state lock (O-R2a/O-R9a) | "The load is single-flight" |
| MF-20 | §7.4 split into per-engine protocols (O-R4a) | "VoxCPM2 speech runs the locked protocol", "Reverb speech keeps its own gate and protocol" |
| MF-21 | Rule 7 and leading-`(` 400 get exact JSON messages; rule 8 added (O-R13a) | "design and style are mutually exclusive and cannot carry the library's syntax" |
| MF-22 | 503 bodies pinned once; page maps states to its own strings (O-R7a) | "VoxCPM2 503 bodies are fixed per state", "The page maps each VoxCPM2 state to its own message"; its `disabled` 503 for speech and clone-create was superseded by the rev4 ruling |
| MF-23 | README recovery note added to c8 contract | §12, slice c8 contract |
| MF-24 | 2-minute poll cap removed; 5-second poll continues while `loading` (O-R3a) | "A request made while VoxCPM2 loads is held and re-sent once" |
| MF-25 | Delete gate keeps Reverb's pinned contract | "A Reverb clone's delete keeps Reverb's gate" |
| MF-26 | Idle-unload timer guarded by engine state; loader resets last-used at completion | "VoxCPM2 unloads after the idle period", "The loader takes the TTS lock for the load and publishes the engine under it" |

### Security requirements (§9 of the prose)

| #      | Requirement it became |
|--------|-----------------------|
| SEC-V1 | "A clone id is validated before any path is built" |
| SEC-V2 | "design and style are mutually exclusive and cannot carry the library's syntax" |
| SEC-V3 | "A clone id is validated before any path is built" |
| SEC-V4 | "Clone upload limits are unchanged" |
| SEC-V5 | "One TTS lock serialises inference across both engines", "A seed and its generation run as one pair under the TTS lock" |
| SEC-V6 | "The load is single-flight", "VoxCPM2 loads lazily on the first request that names it" |
| SEC-V7 | "VoxCPM2 speech re-checks the engine under the lock", "A failed load sets the error state and nothing auto-retries" |
| SEC-V8 | "VoxCPM2 refuses a bad take instead of letting the library retry", "A bad take answers a fixed 503, never a silent retry" |
| SEC-V9 | "No exception text reaches a client body" |
| SEC-V10 | "The page keeps its CSP and writes every engine name with textContent" |
| SEC-V11 | "The VoxCPM2 extra changes no existing pin and excludes ten packages" |
| SEC-V12 | "src never imports voxcpm at module import time" |

## 4. Verified facts (pre-landing)

Every fact is cited at an exact version and every citation was re-read before
marking.

### VERIFIED — speakeasy `main` `c20645e`

- **S1 — TTS architecture.** `src/speakeasy/server.py:81-84` — one global `tts` (ReverbEngine or None), `voices_store`, `tts_state` in `disabled | loading | ready | error`. `server.py:124-142` (`start_tts`) spawns `_load_tts` on a daemon thread; the store is published before the engine.
- **S2 — TTS gate.** `server.py:170-179` — `tts_unavailable()` returns 503 with a fixed per-state reason; gates every TTS route.
- **S3 — Health and models.** `server.py:212-225` — `GET /health/ready` reports `"tts": tts_state`. `server.py:239-247` — `GET /v1/models` lists `"reverb-tts"` only while `tts is not None`.
- **S4 — Voice list.** `server.py:250-268` — `_voice_objects()`: presets sorted by id then clones sorted by id; clones carry `type`, `language`, `transcript`, `created`.
- **S5 — SpeechRequest.** `server.py:279-286` — `input` (max 4096), `voice` (default `"en_male_narrator_1"`), `response_format`, `speed` (0.25-4.0), `model` (default `""`, accepted), `language`, `seed`. Pydantic drops unknown fields by default.
- **S6 — Speech routing.** `server.py:324-363` — `speech()` resolves voice via `_resolve_voice()`, checks language, calls `tts.synthesize()`, encodes at `tts.sample_rate`.
- **S7 — Reference decode.** `server.py:370-384` — `_decode_reference()` via `faster_whisper.audio.decode_audio` to `tts.sample_rate`; 20 MB cap, 1 to 30 s duration.
- **S8 — Clone create.** `server.py:387-461` — multipart `file`, `text` (required), `language`, `voice_id`. Clone runs under `tts._lock`; 201 body built without reading the file back.
- **S9 — Clone delete.** `server.py:464-473`, `src/speakeasy/voices.py:115-125` — 404 when nothing is there; concurrent deletes of the same clone both report success.
- **S10 — VoiceStore.** `src/speakeasy/voices.py:16-102` — `^[a-z0-9][a-z0-9-]{1,63}$`, `fullmatch` before any path; `listing()` one-pass sorted; `save()` atomic with `os.replace`.
- **S11 — ReverbEngine.** `src/speakeasy/engines.py:148-213` — `from_pretrained`, disables `cudnn` on HIP, holds one `RLock` over `synthesize` and `clone`.
- **S12 — Test faking pattern.** `tests/test_tts.py:112-116` — `sys.modules` fake; `tests/test_tts.py:121-123` — asserts `reverb_tts` not in `sys.modules` at import time. Baseline: 127 passed, 7 pre-commit hooks.
- **S13 — CI.** `.github/workflows/test.yml:22` — `uv sync --all-groups` (no extras). Both Dockerfiles sync `--extra <accel> --extra tts` and sanity-step import.
- **S14 — Config prefix and lock.** `src/speakeasy/config.py:12` — `SPEAKEASY_` prefix. `tests/test_lock_default.py` — no-extras resolves to CPU torch.
- **S15 — No request timeout.** `server.py:577` — uvicorn has no timeout set on the run; `app.js:85` — `fetch` has no abort controller.
- **S16 — UI structure.** `src/speakeasy/static/index.html` — three panels (listen, speak, clone); `app.js` — `speak()` at line 351, `fillVoices()` at 327, `renderClones()` at 394, `saveClone()` at 419, `refreshStatus()` at 477; `textContent` for all data; `sessionStorage` for key.

### VERIFIED — voxcpm 2.0.3 source (`ref/voxcpm2/voxcpm-src/`)

- **V1 — `VoxCPM.from_pretrained` signature.** `core.py:104-172` — `(hf_model_id, load_denoiser, zipenhancer_model_id, cache_dir, local_files_only, optimize, device)`. `optimize` defaults to `True`.
- **V2 — Constructor warm-up when `optimize=True`.** `core.py:96-101` — `if optimize:` generates a warm-up sentence; in the shipped image (no C compiler) this crashes the constructor.
- **V3 — `_generate` signature.** `core.py:180-196` — `(text, prompt_wav_path, prompt_text, reference_wav_path, cfg_value=2.0, inference_timesteps=10, min_len=2, max_len=4096, normalize=False, denoise=False, retry_badcase=True)`.
- **V4 — Text flattening.** `core.py:241-242` — `text.replace("\n", " ")` then `re.sub(r"\s+", " ", text)`. The server must preserve intentional whitespace, but the library flattens it anyway.
- **V5 — `prompt_wav_path` and `prompt_text` coupling.** `core.py:234-235` — both or neither; mismatch raises `ValueError`.
- **V6 — Reference and prompt path validation.** `core.py:227-232` — `os.path.exists` checked for each path; raises `FileNotFoundError` if absent.
- **V7 — Silent retry.** `core.py:192` — `retry_badcase` defaults to `True`. The check is in `model/voxcpm2.py:658-669`: when `pred_audio_feat.shape[0] >= target_text_length * 6.0`, it retries up to 3 times.
- **V8 — No `seed` argument.** `core.py:180-196` — no `seed` parameter. The sampler draws from torch's global generator (`torch.randn`); reproducible via `torch.manual_seed(n)` right before the call.
- **V9 — Audio loading in the model.** `model/voxcpm2.py:412` — `librosa.load(wav_path, sr=self._encode_sample_rate, mono=True)`, where `_encode_sample_rate` is 16000.
- **V10 — `build_prompt_cache`.** `model/voxcpm2.py:681-740` — encodes reference and prompt paths into feature tensors; returns a dict with mode (`reference`, `continuation`, `ref_continuation`) and the encoded features.
- **V11 — Modes.** `model/voxcpm2.py:484-626` — four modes: zero-shot (no paths, `text` alone), reference-only (voice cloning), continuation-only (`prompt_wav_path` + `prompt_text`), and combined (all three — reference isolation + continuation).
- **V12 — `optimize` guard.** `model/voxcpm2.py:274-296` — `optimize(disable=False)` wraps four callables with `torch.compile`; catches `Exception`, prints a warning, and returns `self`. The constructor's warm-up is *outside* this guard, so a compile failure there crashes the process.
- **V13 — `torchcodec`.** `model/voxcpm2.py` has no `torchcodec` import; it uses `librosa.load` (line 412). But `voxcpm`'s PyPI metadata lists `torchcodec` as a hard dependency; when installed it breaks `torchaudio.load` for the whole process. The lock overrides remove it.

### VERIFIED — spike 005 results (`ref/voxcpm2/results/`)

- **V14 — Speed.** `timing.json` — RTF 1.03 to 1.07 at 10 steps (CFG 2.0), flat across length and mode. 5 steps: 0.91; 16 steps: 1.24. About 17 characters of text per second of audio.
- **V15 — `cfg` sweep.** `cfg_sweep.json` — RTF ~1.09 at every accepted value (1.0 to 5.0; 1.22 at 0.5, which validation rejects). At 0.5 the text is ignored (12/12 words wrong). Loudness: -25.7 dBFS at 1.0, -17.4 at 2.0, -9.0 at 5.0. Takes vary ±4 dB on seed alone.
- **V16 — Load and memory.** `timing.json` — load 15.29 s from warm cache; 4.95 GB after load. Peak 5.4 GB (short), 7.9 GB (49 s take); reserved grows to 11.1 GB over a session.
- **V17 — MIOpen.** `miopen_default.json`, `miopen_off.json` — first take at each new length costs 10-11 s extra with MIOpen default; `cudnn.enabled = False` removes it.
- **V18 — Coexistence.** `coexist.json` — Whisper + Reverb + VoxCPM2 in one process, interleaved both ways, alive throughout: 7.0 GB allocated, 7.6 GB reserved.
- **V19 — Dependencies.** `pyproject.diff` — the `tts-voxcpm` extra plus lock overrides; `install-dryrun-summary.txt` — 100 packages raw, fsspec downgrade fixed by the overrides.
- **V20 — Oracle.** `oracle.json` — 9/266 words wrong (3.4%), every error a brand token, number format, or homophone.
- **V21 — Determinism.** Spike README, "Determinism" — `torch.manual_seed(n)` before the call gives byte-identical takes; different seeds differ.

### ASSUMED

- **A1 — Reference length for VoxCPM2.** The library's `_encode_wav` (`model/voxcpm2.py:412`) loads with `librosa.load` and pads to a patch-aligned length — it imposes no minimum or maximum. The spec keeps Reverb's 1 to 30 s bounds. **Settled by:** coder verifies the pad-to-patch logic does not crash on a 1 s clip; if it does, the minimum is raised.
- **A2 — CUDA runtime.** No NVIDIA GPU runs inference in this lane. The CUDA image's sanity step imports the engine. **Settled by:** the orchestrator at landing runs a real CUDA take; if it fails, the lane ships with a CUDA limitation note.
- **A3 — `torch.manual_seed` on GPU.** `torch.manual_seed` seeds the CPU RNG state **and every accelerator generator** (CUDA, ROCm, MPS — `torch.cuda`, `torch.hip`, etc. are all seeded). The spike verifies this on gfx1151: the sampler draws `torch.randn` on the device, and two takes with the same seed produce byte-identical audio (spike README "Determinism"). **Settled by:** the orchestrator verifies two takes with the same seed produce byte-identical audio on the target GPU at landing.
- **A4 — 48 kHz `pcm` format.** 48 kHz s16le mono follows the same convention as Reverb's 24 kHz; client libraries that hardcode a sample rate may misinterpret it. **Settled by:** documented in the README.

## 5. Read at the conversion — the as-built at `main` `4639466`, and where it differs from the prose

The prose spec is the authority on what landed; where it and the code
disagree, the requirement's wording follows the code. These are the reads
behind the delta's wording, and the disagreements found.

### VERIFIED at conversion (`src/speakeasy/server.py`, `engines.py`, `voices.py`, `config.py`)

- **B1 — Startup.** `server.py:158-159` — the lifespan calls `start_tts()` then `start_voxcpm2()`. `server.py:265-297` — `start_voxcpm2()` is idempotent (`voxcpm2_store is not None` returns), sets `disabled` when the setting is false **or when `import torch`/`import voxcpm` fails** (279-289), otherwise sets `not_loaded`, creates `ReferenceVoiceStore` (293) and starts the idle timer thread when `tts_voxcpm_idle_seconds > 0` (294-297). The three locks and the engine globals are module-level (`server.py:112-119`), not created inside `lifespan`.
- **B2 — 503 reasons.** `server.py:224-235` — `VOXCPM2_503_REASONS` has a `disabled` entry (`"voxcpm2 is disabled; set SPEAKEASY_TTS_VOXCPM_ENABLED=true to enable it"`) beside `not_loaded`/`loading`/`error`; the bad-take reason is `server.py:252-255`.
- **B3 — Single flight.** `server.py:300-317` — `_ensure_voxcpm2_loading()` under `voxcpm2_state_lock`; `not_loaded` → `loading`, spawn, 503 `not_loaded`; `loading` → 503 `loading`; else `None`.
- **B4 — Loader.** `server.py:320-341` — under `tts_lock`: construct, publish, `voxcpm2_last_used = time.monotonic()`, then `voxcpm2_state = "ready"`; on failure, under `tts_lock`, `error` and `voxcpm2_error`.
- **B5 — Timer.** `server.py:344-375` — `_voxcpm2_unload_loop()` sleeps `VOXCPM2_TIMER_INTERVAL` (15.0, `server.py:121`) between ticks; `_voxcpm2_unload_tick()` returns at once when idle is 0, when `tts_lock.acquire(blocking=False)` fails, or when the state is not `ready` or the engine is still warm; otherwise drops the engine global, sets `not_loaded`, and calls `engine.unload()`.
- **B6 — Engine.** `engines.py:246-412` — `VoxCPM2Engine.__init__` calls `from_pretrained(model, load_denoiser=False, optimize=False, device=None if auto)`, disables cudnn on HIP, reads `sample_rate` from the library's `tts_model`, holds an `RLock` (`_lock`). `synthesize` (284-318) concatenates `generate_streaming` under the lock and returns `(audio, elapsed)`; `generate_streaming` (320-348) seeds under the lock, calls `self._model.generate_streaming(**call)`, counts tokens over `_flatten_text(text)` (241-243) and calls `_reject_bad_take` (402-406) which raises `BadTake` (237-238). `_take_call` (369-400) builds the fixed arguments. `unload` (408-412).
- **B7 — Speech route.** `server.py:829-841` — the listing check, then the streaming branch (`stream_format`), then `_speech_voxcpm2` or `_speech_reverb`. `_speech_voxcpm2` (948-986): `_voxcpm2_prepare` (989-1054: ensure-loading, `voxcpm2_unavailable`, blank input, leading `(`, speed, design+style, voice resolution, design-with-clone, parentheses/newlines, reference/prompt, prefix, cfg), then under `tts_lock` `_voxcpm2_under_lock` (1057-1069), `engine.synthesize`, `BadTake` → 503, `FileNotFoundError` → 400, any other `Exception` → 500 `"voxcpm2 failed to generate speech"`, bump last-used, sample rate; encode outside the lock (984-986). The newline check also rejects `\r` (1029).
- **B8 — Clone create.** `server.py:1372-1541` — the listing check first (1383-1384); `_create_voxcpm2_voice` (1471-1541): ensure-loading, `voxcpm2_unavailable`, store None → disabled 503, blank text → null transcript, default id, preset 409 only while `tts is not None`, `check_voice_id` 400, 20 MB 413, decode at 16000 (`VOXCPM2_REFERENCE_RATE`, 1468), duration 400, then under `voxcpm2_create_lock` the `_voice_id_taken` re-check and `store.save`. `_voice_id_taken` (1351-1369) falls back to `<voices_dir>/<id>.npz` on disk when the Reverb store object is absent, building the path only after `check_voice_id`. The Reverb create path (1390-1465) takes `voxcpm2_create_lock` and `tts._lock` for its re-check → clone → save.
- **B9 — Delete.** `server.py:1544-1569` — VoxCPM2 store first (`exists` → `delete` → 200 with `engine: voxcpm2`), then `tts_unavailable()`, then `voices_store.delete` → 404 `no saved voice '<id>'` or 200 `engine: reverb-tts`.
- **B10 — Listing.** `server.py:527-547` — 503 through `tts_unavailable()` only when `voxcpm2_state == "disabled"` and Reverb is not ready; Reverb objects only while `tts is not None`; VoxCPM2 objects unless disabled; `engines` = sorted set of the engines present; `languages` only while `tts is not None`.
- **B11 — Models and readiness.** `server.py:408-459` — `ready()` returns `"models": _model_ids()` and `"voxcpm2": voxcpm2_state`; `_model_ids()` is the transcription ids followed by `_listed_tts_engines()` (`reverb-tts` if `tts_enabled`, `voxcpm2` if `tts_voxcpm_enabled`). `_unknown_model_404` (465-480) echoes `MODEL_ECHO_CHARS = 64` with `...` and joins the known ids with `", "`.
- **B12 — Store.** `voices.py:133-257` — `ReferenceVoiceStore.__init__` only records `<root>/voxcpm2`; the directory is created (`0o700`) inside `save()` (220). `listing()` (170-185) scans `*.wav` and keeps those whose stem matches the id regex and whose JSON is a readable dict; `exists()` (191-197) requires both files; `delete()` (245-257) removes the JSON then the WAV, both `missing_ok=True`, and returns whether the WAV was there.
- **B13 — Request model.** `server.py:761-782` — `voice: str | None = Field(default="en_male_narrator_1", max_length=64)`; `model: str = Field(min_length=1)`; `cfg` `ge=1.0, le=5.0`; `design` `min_length=1, max_length=300`; `style` `min_length=1, max_length=200`; `speed` `ge=0.25, le=4.0`; `input` `max_length=4096`; `stream_format` belongs to the `tts-streaming` capability.
- **B14 — Page.** `static/app.js:36-59` — `ENGINE_REVERB`, `ENGINE_VOXCPM2`, `LOAD_POLL_MS = 5000`, `TRANSCRIPT_OPTIONAL`, one `pendingRequest` and one `loadPollTimer`; `voxcpm2State()` (96-104) reads `body.voxcpm2`; `voxcpm2Message()` (106-112); `applyEngineAvailability()` (483); `pollWhileLoading()` (965-988) polls only while `loading` and stops on any other status, re-sending only on `ready`.
- **B15 — Tests.** The suite runs on fake modules through `sys.modules` (`tests/test_voxcpm2_engine.py:85-92`, `tests/test_voxcpm2_api.py:84-87`); the names the delta cites are the ones in the tree.

### Disagreements between the prose and the code (the delta follows the code)

1. **The engine's return shape (R12, MF-17, SEC-V8).** The prose: `VoxCPM2Engine.generate` returns `(audio, bad_case)` and the route maps the flag to 503. The code at `main`: there is no `generate` on the engine; `synthesize` returns `(audio, elapsed)` and *raises* `BadTake` (`engines.py:237-238, 402-406`), which the route maps to 503 (`server.py:971-972`). The change that landed streaming (`tts-streaming`) moved the engine onto `generate_streaming`; the delta's requirements "VoxCPM2 generates one take with fixed library arguments", "VoxCPM2 refuses a bad take instead of letting the library retry" and "A bad take answers a fixed 503, never a silent retry" are written against that shape. The patch rule itself is unchanged.
2. **Where the seed is applied.** The prose's protocol has the route seed under `tts_lock` before the library call (step 5). The code seeds inside `VoxCPM2Engine.generate_streaming` under the engine's own `RLock` (`engines.py:339-341`), which the route holds `tts_lock` around; the seeding is therefore under both locks. The delta says so ("VoxCPM2 seeds the take under its lock", "A seed and its generation run as one pair under the TTS lock").
3. **The idle timer's start.** The prose (§7.3): "A daemon thread, started after the first successful load". The code: `start_voxcpm2()` starts it at startup when `tts_voxcpm_idle_seconds > 0` (`server.py:294-297`), and the tick's state guard keeps it harmless until `ready`. The delta's requirement "VoxCPM2 unloads after the idle period" and the scenario "idle unload with tts_voxcpm_idle_seconds=0" follow the code.
4. **The store directory's creation.** The prose (§7.1, §8): `<voices_dir>/voxcpm2/` is "created eagerly at startup with `0o700`". The code: the store *object* is created at startup; the directory is created by the first `save()` (`voices.py:220`, `tests/test_voxcpm2_store.py:90-97`). The delta's requirement "A VoxCPM2 clone is a 16 kHz WAV plus a JSON sidecar under voxcpm2/" follows the code.
5. **The `disabled` state has two causes.** The prose: `disabled` only when `SPEAKEASY_TTS_VOXCPM_ENABLED` is false. The code also sets `disabled` when `torch` or `voxcpm` cannot be imported (`server.py:279-289`), and in that case the engine is still listed by configuration, so a speech or clone-create request answers the `disabled` 503 (`server.py:225-227`) rather than the 404 the prose's ruling describes. The delta's requirement "VoxCPM2 starts disabled when its setting is off or the extra is missing" and the scenario "Disabled when the import is missing" follow the code.
6. **Order inside the loader.** The prose: state `ready` is set, then `voxcpm2_last_used`. The code sets `voxcpm2_last_used` then `voxcpm2_state = "ready"`, both under `tts_lock` (`server.py:329-330`). Same outcome; the delta's loader requirement states the result, not the order.
7. **A delete while VoxCPM2 is disabled.** The prose's state table: `disabled` → delete 404 "no saved voice". The code: with the engine disabled there is no store, so the delete takes the Reverb path — 404 when Reverb is ready, Reverb's fixed 503 otherwise (`server.py:1549-1563`). The delta's requirement "A Reverb clone's delete keeps Reverb's gate" states the full behaviour.
8. **What the listing reads.** The prose: "`listing()` reads `.json` files only". The code scans the `.wav` files and keeps a clone only when its JSON is readable too (`voices.py:178-184`); the outcome — the JSON is the marker — is the same. The delta's requirement "The JSON sidecar is the existence marker" describes the code.
9. **The newline check.** The prose rejects `(`, `)` and a newline in `design`/`style`; the code also rejects a carriage return (`server.py:1029`). The delta says "a newline", which covers both in the code's reading.
10. **An engine failure that is neither a bad take nor a vanished clone.** The prose's §5.1 lists 400 and 503 only. The code answers 500 with the fixed body `voxcpm2 failed to generate speech` (`server.py:976-981`), pinned by `test_no_exception_text_in_voxcpm2_error_bodies`. The delta's requirement "No exception text reaches a client body" carries it.
11. **Test names.** Several checks the prose names do not exist under that name; the delta cites the tests that exist. `test_voxcpm2_store_roundtrip` → `test_store_layout_and_roundtrip`; `test_voxcpm2_store_incomplete_clone_skipped` → `test_wav_without_json_is_not_listed`; `test_voxcpm2_store_atomic_write` → `test_save_writes_wav_before_json`; `test_model_field_selects_engine` and `test_models_lists_both_tts_engines` → `test_speech_voxcpm2_routing`, `test_models_lists_both_when_unloaded`, `test_models_lists_tts_by_configuration`; `test_voxcpm2_requests_work_with_reverb_disabled` and `test_reverb_requests_work_with_voxcpm2_disabled` → `test_voxcpm2_voice_default` (no Reverb in its fixture) and `test_reverb_response_formats_24k`; `test_voxcpm2_design_or_style_validation` and `test_voxcpm2_design_style_syntax_rejected` → the four `test_voxcpm2_design_*`/`test_voxcpm2_design_style_syntax` tests; `test_voxcpm2_controls_present` → `test_engine_selectors_exist_and_default_to_reverb`, `test_cfg_control_bounds_and_default`, `test_design_and_style_controls_are_present_and_bounded`; `test_voxcpm2_engine_filter` → `test_voice_list_is_filtered_to_the_selected_engine`.
12. **Not pinned by any test.** Two obligations have no test in the tree: the leading-`(` 400 on `input` (rule 8; `server.py:1006-1013`) and the absence of audio normalisation (R16; `_pcm16`/`_encode`, `server.py:584-591, 808-826`). Their scenarios say so.

## 6. HTTP contract — detail

All `/v1/*` endpoints require the bearer token (existing `require_auth`).
`/health`, `/health/ready`, `GET /`, `/static/*` stay open. The obligations
are the requirements in the delta; these tables are the reference detail they
were written from.

### 6.1 `POST /v1/audio/speech` — SpeechRequest fields (both engines)

| Field              | Type                              | Default                  | Validation                                                                                           | Engine        |
|--------------------|-----------------------------------|--------------------------|------------------------------------------------------------------------------------------------------|---------------|
| `input`            | `str`                             | *(required)*             | Min length 1 (non-whitespace), max 4096 chars.                                                       | both          |
| `voice`            | `str` \| `null`                   | `"en_male_narrator_1"`   | A preset id, a saved clone id, or `"default"` (VoxCPM2 only). At most 64 characters (Pydantic `max_length`). Under `voxcpm2`, an omitted or null `voice` resolves to `"default"` — never the Reverb preset. A null on a Reverb request is the 422 the old `str` annotation produced. | both |
| `response_format`  | `"wav"` \| `"mp3"` \| `"flac"` \| `"pcm"` | `"mp3"` | —                                                                                                    | both          |
| `speed`            | `float`                           | `1.0`                    | 0.25 to 4.0 for Reverb; must be 1.0 for `voxcpm2` (else 400).                                        | Reverb only   |
| `model`            | `str`                             | *(required)*             | A listed TTS engine id from `GET /v1/models`: `"reverb-tts"` for Reverb, `"voxcpm2"` for VoxCPM2. No default — missing or empty is 422. | both |
| `language`         | `str` \| `null`                   | `null`                   | For Reverb: one of the 7 codes. For VoxCPM2: accepted and ignored (the model needs no tag).           | both          |
| `seed`             | `int` \| `null`                   | `null`                   | Reproducible take when set. For VoxCPM2: applied via `torch.manual_seed(n)` under the locks.          | both          |
| `cfg`              | `float` \| `null`                 | `null` (→ 2.0)           | CFG guidance strength, 1.0 to 5.0 inclusive. For VoxCPM2 only; a non-null value on Reverb is 400.     | VoxCPM2 only  |
| `design`           | `str` \| `null`                   | `null`                   | Voice design description, 1 to 300 chars. For VoxCPM2 only; non-null on Reverb is 400.                | VoxCPM2 only  |
| `style`            | `str` \| `null`                   | `null`                   | Style hint, 1 to 200 chars. For VoxCPM2 only; non-null on Reverb is 400.                              | VoxCPM2 only  |

Streaming delivery (`stream_format`) is specified in the capability
`tts-streaming`.

### 6.2 Exact messages (VoxCPM2-specific rules)

1. `cfg` outside 1.0 to 5.0 → 422 (Pydantic `Field(ge=1.0, le=5.0)`).
2. `speed` != 1.0 for `voxcpm2` → 400 `{"error": {"message": "speed must be 1.0 for the voxcpm2 engine"}}`.
3. `cfg`, `design`, or `style` sent to Reverb (any non-default value) → 400 `{"error": {"message": "cfg, design and style are voxcpm2-only fields; set model=voxcpm2"}}`.
4. `design` and `style` both non-null → 400 `{"error": {"message": "at most one of design and style may be set"}}`.
5. `design` non-null with a voice other than `"default"` → 400 `{"error": {"message": "design requires voice: 'default'"}}`.
6. `design` or `style` contains `(`, `)`, or a newline → 400 `{"error": {"message": "design and style must not contain parentheses or newlines"}}`. The length caps (300 and 200) are Pydantic `max_length`.
7. Voice is `"default"` → plain (or designed) speech, no reference. Any other voice must be a saved VoxCPM2 clone. A Reverb preset id is 400: `{"error": {"message": "unknown voice '<id>' for voxcpm2; use 'default' or a saved clone: <clone-ids>"}}`.
8. `input` whose first character (after stripping) is `(` → 400 `{"error": {"message": "input starting with '(' is reserved for design and style; remove the leading parenthesis or use the design field"}}`.
9. `model` missing or empty → 422 (Pydantic `Field(..., min_length=1)` with `model: str = ...` — no default). This is the same 422 class as `input` over 4096 characters.
10. `model` not a listed TTS engine id → **404** `{"error": {"message": "unknown model '<value>'. Known: <listed ids, comma-separated>"}}`. `<value>` echoes at most the first 64 characters of what was sent, with an ellipsis when it was cut (e.g. `"voxcp..."`). The check runs before any engine gate, reads no engine state and takes no lock: an unlisted name answers 404 whatever the engines' states. Listed ids are `reverb-tts` and `voxcpm2`.

The server builds the library input:
- **Plain / voice design:** `text` = the request's `input`. For `design` non-null: prepend `"(" + design + ")"`.
- **Style on default:** same as voice design — `"(" + style + ")" + input`, no reference path. A styled default voice is a designed voice.
- **Clone (no transcript):** `reference_wav_path` set to the stored WAV; `text` = the request's `input` (optionally prefixed with style).
- **Clone (with transcript):** both `prompt_wav_path` and `reference_wav_path` set to the stored WAV; `prompt_text` = the stored transcript; `text` = the request's `input` (optionally prefixed with style).

### 6.3 Speech response

**Response 200:**

- Body: the encoded audio bytes at 48 kHz for VoxCPM2, 24 kHz for Reverb.
- Headers:
  - `Content-Type`: `audio/mpeg` (mp3), `audio/wav` (wav), `audio/flac` (flac), `audio/pcm` (pcm).
  - `X-Speakeasy-Engine`: `"voxcpm2"` or `"reverb-tts"`.
  - `X-Speakeasy-Elapsed`: float seconds of inference time.
  - `X-Speakeasy-Audio-Duration`: float seconds of output audio.
  - `X-Speakeasy-RTF`: real-time factor.

**Response 400:** `{"error": {"message": "…"}}` — validation errors as above; unknown voice; clone file vanished.

**Response 500:** `{"error": {"message": "voxcpm2 failed to generate speech"}}` — an engine failure that is neither a bad take nor a vanished clone (read at conversion; see §5, disagreement 10).

**VoxCPM2 503 bodies (fixed, byte-exact — tested as such):**

| State                         | Body                                                                                                      |
|-------------------------------|-----------------------------------------------------------------------------------------------------------|
| `not_loaded` / `loading`      | `{"error": {"message": "voxcpm2 is still loading (first start downloads about 4.7 GB of weights)"}}`     |
| `error`                       | `{"error": {"message": "voxcpm2 encountered an error and is unavailable"}}`                              |
| `disabled` (listed by configuration but not startable) | `{"error": {"message": "voxcpm2 is disabled; set SPEAKEASY_TTS_VOXCPM_ENABLED=true to enable it"}}` |
| bad take                      | `{"error": {"message": "voxcpm2 could not generate a good take for this input; check the input length and try again"}}` |

**Note:** `disabled` is no longer the answer for an engine disabled by configuration — when `SPEAKEASY_TTS_VOXCPM_ENABLED` is false the engine is absent from `GET /v1/models`, so `model: "voxcpm2"` answers 404 (unknown model). Delete of a VoxCPM2 clone while disabled takes the Reverb path (§6.6); the voice listing keeps its 503 when both engines are unavailable (§6.4).

**Response 401, 422:** as in the Reverb spec (the capability `tts-voice-cloning-ui`).

### 6.4 `GET /v1/audio/voices`

**Response 200:** Every voice object gains an `"engine"` field.

```json
{
  "object": "list",
  "engines": ["reverb-tts", "voxcpm2"],
  "languages": ["de", "en", "es", "fr", "it", "pl", "pt"],
  "data": [
    {"id": "en_male_narrator_1", "object": "voice", "type": "preset", "language": "en", "engine": "reverb-tts"},
    {"id": "clone-a1b2c3", "object": "voice", "type": "clone", "language": "en", "transcript": "Hello world", "created": 1700000000, "engine": "voxcpm2"}
  ]
}
```

- `engines`: a sorted array of engine ids whose voices appear in this response (up to two). The page may ignore this key; it is additive surface.
- `languages` (O-R7a): present with today's value whenever Reverb is ready; **omitted** otherwise (Reverb disabled or not ready). The pinned 503 strings stay byte-identical whenever the 503 is Reverb's alone — the response bodies in a deployment with voxcpm2 disabled are bit-for-bit the same as today.
- Races: a clone deleted mid-listing is absent; no 500.
- Reverb presets + clones first (sorted by id), then VoxCPM2 clones (sorted by id).

**Response 401, 503:** as in the Reverb spec (§4.1:114 of the Reverb spec).

### 6.5 `POST /v1/audio/voices`

**Request body** (`multipart/form-data`):

| Field       | Type     | Default                | Validation                                                                                          |
|-------------|----------|------------------------|-----------------------------------------------------------------------------------------------------|
| `file`      | file     | *(required)*           | Reference audio, max 20 MB.                                                                         |
| `text`      | `str`    | optional for `voxcpm2` | The reference's transcript, non-empty after stripping. **Required when `model` is `"reverb-tts"`; optional for `voxcpm2`.** A blank value under `voxcpm2` means no transcript. |
| `language`  | `str`    | `"en"`                 | For Reverb: one of the 7 codes. For VoxCPM2: accepted but not validated (stored in the metadata).    |
| `voice_id`  | `str`    | `clone-<hex8>`         | `^[a-z0-9][a-z0-9-]{1,63}$`. Unique across both engines — a collision with a Reverb clone is 409.   |
| `model`     | `str`    | *(required)*           | A listed TTS engine id: `"reverb-tts"` for a Reverb clone, `"voxcpm2"` for a VoxCPM2 clone. No default — missing or empty is 422; unlisted is 404 (see §6.2 rule 10). |

**For VoxCPM2:** The route **stores the reference and does not run the model**. The reference is decoded with `faster_whisper.audio.decode_audio(data, sampling_rate=16000)` (PyAV — never through a helper that reads the Reverb engine's sample rate), written as `<voices_dir>/voxcpm2/<voice_id>.wav` at 16 kHz PCM_16 with `soundfile.write(..., 16000, subtype='PCM_16')` via `os.replace`, then the metadata JSON written second. No `tts_lock` is held — the create's own critical section (both-stores existence check through the save) holds `voxcpm2_create_lock` (§8.5, §9). The single-flight load trigger (§8.2) is called through the shared helper that holds the dedicated state lock for the check-and-set — the create does not take `tts_lock` for the load trigger.

**Response 201:**

```json
{
  "id": "clone-a1b2c3",
  "object": "voice",
  "type": "clone",
  "engine": "voxcpm2",
  "language": "en",
  "transcript": "exact reference text or null",
  "created": 1700000000
}
```

**Response 400:** text empty when `model` is `"reverb-tts"` (text is optional for `voxcpm2`); invalid `voice_id`; reference under 1 s or over 30 s; could not decode the reference.

**Response 409:** `voice_id` collides with a preset (while Reverb is loaded) or an existing clone (either engine, on disk even with Reverb not loaded).

**Response 413:** reference over 20 MB.

**Response 503:** clone-create is gated by VoxCPM2 state (O-R1a): in `not_loaded` / `loading` / `error` the response is 503 with that state's reason; in `not_loaded` the single-flight load starts; 201 only in `ready`. See the state table (§7) and race rows (§8.5).

**Response 401, 422:** as in the Reverb spec.

### 6.6 `DELETE /v1/audio/voices/{voice_id}`

**State gate — per store.** The delete is a two-store operation: the route resolves the id against the VoxCPM2 store first. A VoxCPM2 clone is deleted from disk immediately (a filesystem operation that does not need a loaded engine) and answers per the state table (§7). Any id not found in the VoxCPM2 store falls through to the Reverb path exactly as on `main` before the lane — `tts_unavailable()` gates the Reverb-store half, so a delete of a Reverb clone while Reverb is not ready answers Reverb's fixed 503 in every VoxCPM2 state, and the VoxCPM2 state is irrelevant to it. This means: a voxcpm2-enabled deployment, for a Reverb clone while Reverb is loading, disabled, or in error, answers the same 503 as today — no Reverb status change.

**Response 200:**

```json
{"id": "clone-a1b2c3", "object": "voice", "deleted": true, "engine": "voxcpm2"}
```

`"engine"` is the engine that owned the clone (`"voxcpm2"` or `"reverb-tts"`). Two concurrent deletes of the same clone both report success.

**Response 404:** `{"error": {"message": "no saved voice '…'"}}` — unknown id in either store, invalid id, or a preset name.

**Response 401, 503:** as above.

### 6.7 Additions to existing endpoints

**`GET /health/ready`** — gains `"voxcpm2"` in the response body, parallel to `"tts"`:

```json
{
  "status": "ready",
  "device": "cuda",
  "models": ["large-v3-turbo", "reverb-tts", "voxcpm2"],
  "tts": "ready",
  "voxcpm2": "ready"
}
```

`"voxcpm2"` is `"disabled"` | `"not_loaded"` | `"loading"` | `"ready"` | `"error"`.

**`GET /v1/models`** — lists TTS engine ids by **configuration**, not load state: `reverb-tts` whenever `SPEAKEASY_TTS_ENABLED` is true, `voxcpm2` whenever `SPEAKEASY_TTS_VOXCPM_ENABLED` is true. Each listed model is `{"id": "<engine-id>", "object": "model", "created": 0, "owned_by": "speakeasy"}`. Previously `reverb-tts` appeared only once loaded (S3); under the "unlisted is 404" ruling every speech request during Reverb's startup would 404 instead of answering the loading 503, so the listing needs the names present at config time. A listed engine that is not ready keeps its 503s exactly as pinned. Transcription models keep their own listing (the capability `transcription-no-default-model` later moved it to configuration too).

## 7. State tables

### VoxCPM2 engine state

| State         | Speech (`voxcpm2`)                    | Clone create (`voxcpm2`)             | Voice list (any engine)             | Delete (`voxcpm2` clone)            | `/health/ready`                     | `/v1/models`                        |
|---------------|---------------------------------------|--------------------------------------|-------------------------------------|-------------------------------------|-------------------------------------|-------------------------------------|
| `disabled`    | 404 — engine not listed (see §6.2)     | 404 — engine not listed (see §6.2)   | VoxCPM2 clones omitted; Reverb ok   | no store: the Reverb path — 404 with Reverb ready, else Reverb's 503 | `"voxcpm2": "disabled"`             | `voxcpm2` absent                    |
| `not_loaded`  | 503 — "is still loading" + **starts load** | 503 — "is still loading" + **starts load** | VoxCPM2 clones from disk; load NOT triggered | 200 — delete from disk (no load needed) | `"voxcpm2": "not_loaded"`       | `voxcpm2` present                  |
| `loading`     | 503 — "is still loading"              | 503 — "is still loading"             | VoxCPM2 clones from disk            | 200 — delete from disk               | `"voxcpm2": "loading"`              | `voxcpm2` present                  |
| `ready`       | 200 — generate audio; **update last-used** | 201 — store reference (no model call) | VoxCPM2 clones from disk | 200 — delete from disk | `"voxcpm2": "ready"`          | `voxcpm2` present                  |
| `error`       | 503 — "encountered an error"          | 503 — "encountered an error"         | VoxCPM2 clones from disk            | 200 — delete from disk               | `"voxcpm2": "error"`                | `voxcpm2` present                  |

The delete column covers VoxCPM2-clone deletes only. The Reverb-store fall-through (any id not found in the VoxCPM2 store) gates on `tts_unavailable()` exactly as on `main` before the lane — delete of a Reverb clone follows the Reverb contract unchanged, answering Reverb's fixed 503 in every VoxCPM2 state. The `disabled` row's delete cell and the `disabled` row's listing cell follow the code read at conversion (§5, disagreements 5 and 7): with the setting off there is no store at all.

### Reverb side (shown for comparison)

| State     | Speech (Reverb)               | Clone create/delete (Reverb)   | Voice list                         |
|-----------|-------------------------------|--------------------------------|------------------------------------|
| `disabled`| 404 — engine not listed (see §6.2) | create 404 — engine not listed; delete 503 — fixed reason | Reverb presets and clones absent   |
| `loading` | 503 — fixed reason            | 503 — fixed reason             | Reverb presets and clones absent   |
| `ready`   | 200 — generate audio          | 201 / 200                      | Reverb presets + clones present    |
| `error`   | 503 — fixed reason            | 503 — fixed reason             | Reverb presets and clones absent   |

## 8. Lifecycle

The obligations are the requirements "VoxCPM2 loads lazily on the first
request that names it", "The load is single-flight", "The loader takes the TTS
lock for the load and publishes the engine under it", "VoxCPM2 unloads after
the idle period", "VoxCPM2 speech re-checks the engine under the lock", "A
failed load sets the error state and nothing auto-retries", "VoxCPM2 starts
disabled when its setting is off or the extra is missing" and "The clone store
is created eagerly at startup and survives unload". This section is the
mechanism behind them.

### 8.1 Shared objects at startup

The server module creates, at import, and `start_voxcpm2()` (called from
`lifespan` after `start_tts()`) initialises:

```python
tts_lock = threading.Lock()             # one lock shared by both engines for inference
voxcpm2_state_lock = threading.Lock()   # small dedicated lock for state check-and-set
voxcpm2_create_lock = threading.Lock()  # dedicated lock for clone-create serialization
voxcpm2_state = "disabled" if not settings.tts_voxcpm_enabled else "not_loaded"
voxcpm2: VoxCPM2Engine | None = None
voxcpm2_store: ReferenceVoiceStore | None = None
voxcpm2_error: str | None = None
voxcpm2_last_used: float = 0.0
```

**Store lifecycle.** The VoxCPM2 clone store object is created eagerly at startup **iff `tts_voxcpm_enabled`** — it is a filesystem tree under `<voices_dir>/voxcpm2/` and does not need a loaded engine. The store is never created by the loader (the loader only loads the model) and is never dropped by an idle unload — `voxcpm2_store` survives `ready → not_loaded` transitions. When `tts_voxcpm_enabled` is `False`, `voxcpm2_state` is `"disabled"` and the store is never created; all endpoints answer as shown in the `disabled` state-table row. Reverb's `start_tts()` remains exactly as-is and does not touch VoxCPM2.

### 8.2 Single-flight load

A shared helper, `_ensure_voxcpm2_loading()`, is called by every VoxCPM2 speech request and every VoxCPM2 clone-create request. Starting a load **never takes `tts_lock`** and **never skips** because the lock is busy — both request kinds call the same helper.

The helper:

1. Acquires `voxcpm2_state_lock` (a small dedicated lock — never `tts_lock`).
2. Checks `voxcpm2_state`. If `not_loaded`: sets it to `loading`, spawns `_load_voxcpm2()` on a daemon thread, releases the state lock, and returns the loading 503.
3. If `loading`: releases the state lock and returns 503 — the load is already in flight.
4. If `ready` or `disabled` or `error`: releases the state lock and falls through (the caller proceeds with its own gate logic).

The loader thread, `_load_voxcpm2()`:

- Imports `voxcpm`, `torch` inside the function body (never at module import time).
- Acquires `tts_lock` for the load itself (model construction is not thread-safe).
- Constructs `VoxCPM2Engine` and publishes it (`voxcpm2 = engine`).
- Sets `voxcpm2_last_used = time.monotonic()` (the idle clock starts at the moment the engine became ready — under `tts_lock`, so no tick races the ready transition) and the state to `ready`, then releases `tts_lock`.
- While the loader waits for `tts_lock` behind a Reverb synthesis, the state is `loading` — arriving VoxCPM2 requests see `loading` and answer the loading 503.
- On failure: sets state to `error` under `tts_lock`, stores the exception text in `voxcpm2_error` (for logs only — never returned to clients). Nothing auto-retries.

The loader never creates the store — the store already exists eagerly from startup (§8.1). The loader never touches `voxcpm2_state_lock` after the initial check-and-set; the state transition to `ready` or `error` is under `tts_lock`.

### 8.3 Idle unload

A daemon thread, started by `start_voxcpm2()` when `tts_voxcpm_idle_seconds > 0` (the prose said "after the first successful load"; see §5, disagreement 3), runs every 15 s:

1. Acquires `tts_lock` **without blocking** (`acquire(blocking=False)`). If it cannot take the lock, sleeps and tries again — a running request owns it.
2. Checks `voxcpm2_state == 'ready'` **first**. In any other state (`loading`, `error`, `disabled`, `not_loaded`) the tick has nothing to unload and skips — this guard prevents a tick in the loader's pre-`tts_lock` phase from clobbering `loading` and prevents a tick just after a load completes from unloading a freshly loaded engine whose last-used is still on its way (the page's auto-send may be up to 5 s behind).
3. Checks `time.monotonic() - voxcpm2_last_used > tts_voxcpm_idle_seconds`. When the loader sets `voxcpm2_last_used` at load completion (§8.2), the idle clock measures from the ready transition — no stale-last-used window after the load.
4. If the idle time is exceeded: drops the model (`voxcpm2 = None`), calls `engine.unload()` (which drops the library model, calls `torch.cuda.empty_cache()` and `gc.collect()`), sets state to `not_loaded`. The store (`voxcpm2_store`) is **not** dropped — it survives the unload.
5. Releases the lock.

When `tts_voxcpm_idle_seconds` is `0`, the timer thread is never started and the tick itself returns at once — the engine stays loaded.

### 8.4 TTS lock protocol — per engine

Both engines share `tts_lock` for inference serialisation, but their protocols are separate.

#### VoxCPM2 speech protocol

1. Call `_ensure_voxcpm2_loading()` (§8.2). If it returned 503 (state was `not_loaded` or `loading`), return that 503.
2. **Gate check** (no lock). If the state is `error` or `disabled`, return 503 immediately. If `ready`, proceed. This check never blocks and a pass is not a promise.
3. Validate the request (no lock): blank input, leading `(`, `speed`, `design`+`style`, voice resolution, design-with-clone, parentheses/newlines, build the prefix and pick `cfg`.
4. Acquire `tts_lock`.
5. **State/engine re-check** under the lock. If the state is no longer `ready` (an unload completed between the gate check and the lock acquisition): restart the single-flight load and return 503 `not_loaded`, never 500. If the state is `error`: return 503 `error`. If `disabled`: return 503 `disabled`. This re-check guarantees the engine is present before the model call.
6. Seed the global generator (`torch.manual_seed(seed)`) if a `seed` is given — inside the engine's call, under the lock, immediately before the library call.
7. Call `VoxCPM2Engine.synthesize()`, which raises `BadTake` for a bad take (the prose had `generate` return `(audio, bad_case)`; see §5, disagreement 1).
8. Map `BadTake` → 503 (see §6.3). Only a successful take flows through. `FileNotFoundError` → the unknown-voice 400. Any other exception → 500 with the fixed body.
9. **Update `voxcpm2_last_used`** (only VoxCPM2 speech bumps this — clone-create, listing, delete, and Reverb speech do not).
10. Release `tts_lock`.
11. Encode the result outside the lock.

#### Reverb speech protocol

1. **Gate check** (no lock) — Reverb's own gate as today (`tts_unavailable()`, reading `tts_state`). VoxCPM2's state is irrelevant.
2. Acquire `tts_lock`.
3. Call `tts.synthesize()` (which re-acquires Reverb's own `RLock` inside the engine).
4. Release `tts_lock`.
5. Encode the result outside the lock.

Reverb speech does **not** bump `voxcpm2_last_used` — only VoxCPM2 speech does (O-R4a).

Clone-create requests do **not** acquire `tts_lock`. They use `voxcpm2_create_lock` instead (see §8.5). They call `_ensure_voxcpm2_loading()` for the load trigger through `voxcpm2_state_lock`, never through `tts_lock`.

This ensures at most one inference runs at any moment across both engines, each engine's gate only reads its own state, the `torch.manual_seed` call is not interleaved, and only VoxCPM2 speech keeps the engine warm against idle unload.

### 8.5 Races

| Race                                                          | Outcome                                                                                          |
|---------------------------------------------------------------|--------------------------------------------------------------------------------------------------|
| Two first requests arrive while `not_loaded` (speech or clone-create) | One starts the load (sets `loading`), the other sees `loading` and returns 503.                   |
| Request (speech) passes the gate, unload takes the lock and completes before the request acquires | Gate sees `ready` → unload timer takes `tts_lock`, drops model, releases → request acquires, re-checks state → sees `not_loaded` → **starts a new load** and returns 503. Never 500. |
| Request arrives during unload                                 | Unload holds `tts_lock`; request blocks, then finds `not_loaded` → 503 + starts load. Or request holds the lock first; unload skips. |
| Load fails                                                    | `_load_voxcpm2()` catches the exception, sets state to `error` under `tts_lock`. Requests polling see `error` → 503 with the fixed error message. Nothing auto-retries — recovery is a server restart (noted in the README). |
| Clone deleted between store listing and speech voice resolution | `exists()` passes, `load`/path read finds file gone → 400 (unknown voice), never 500.             |
| Clone deleted mid-load or mid-unload (unload does not touch files) | Delete is a filesystem op; it succeeds at any moment. |
| Two concurrent deletes                                        | Both report `deleted: true`; see §10.                                                            |
| Clone-create in `not_loaded` / `loading` / `error`           | Answers 503 with that state's reason; in `not_loaded` starts the single-flight load (same path as speech). |
| Clone-create in `ready`                                      | Answers 201 — store reference, no model call. Does not take `tts_lock`; uses `voxcpm2_create_lock`; does not bump last-used. |
| Two concurrent clone-creates for the same id                  | Serialized under `voxcpm2_create_lock` from the both-stores existence check through the save. Exactly one returns 201; the other 409. Cross-engine collision (Reverb `.npz` vs VoxCPM2 `.json`) is covered: both stores are checked under the create lock. |
| Delete of a Reverb clone while Reverb is not ready (loading / disabled / error) | The id is not found in the VoxCPM2 store; the fall-through to the Reverb path gates on `tts_unavailable()` — answers Reverb's fixed 503 in every VoxCPM2 state. No Reverb status change. |
| Timer tick while a load is in flight (loader's pre-`tts_lock` phase, no lock held) | The timer skips — `voxcpm2_state != 'ready'` (§8.3 step 2 guards the tick). Without the guard a tick would take `tts_lock` (free during imports), find a stale last-used, and clobber `loading → not_loaded`, breaking the single-flight invariant (SEC-V6) and misreporting `/health/ready`. |
| Timer tick just after a load completes (state `ready`, last-used stale before first speech) | The timer skips — `voxcpm2_last_used` was set to `time.monotonic()` at load completion under `tts_lock` (§8.2), so the idle clock started at the ready transition. Without the reset a tick could unload the freshly loaded engine before the page's ≤5 s auto-send bumps `last_used`, causing reload thrash that degrades D3's one-reload contract into a probabilistic multiple. |

## 9. On-disk contract

### VoxCPM2 clone store

- **Directory:** `<voices_dir>/voxcpm2/`. The store object is created at startup; the directory itself is created (`0o700`) by the first `save()` — see §5, disagreement 4.
- **Reference file:** `<voice_id>.wav` — 16 kHz mono PCM_16 WAV, decoded from the upload with `faster_whisper.audio.decode_audio(data, sampling_rate=16000)` (PyAV) and written with `soundfile.write(..., 16000, subtype='PCM_16')`. The decode never reads the Reverb engine's sample rate (O-R6a).
- **Metadata file:** `<voice_id>.json` — `{"engine": "voxcpm2", "language": <string or null>, "transcript": <string or null>, "seconds": <float>, "created": <int>}`.
  - `language` is the value from the multipart form (accepted but not validated — stored verbatim).
  - `transcript` is the form's `text` value or `null` when omitted or blank.
  - `seconds` is the decoded audio duration in seconds; `created` the WAV's mtime, read from the temp file before the rename publishes it.
- **Write order:** WAV first (`os.replace` from a temp file), JSON second. The JSON is the authoritative existence marker: `listing()` keeps a clone only when its WAV has a readable JSON; if only the WAV exists (a crash between the two writes), the clone is not listed.
- **Delete order:** JSON first (`os.remove`, `missing_ok=True`), then WAV (`os.remove`, `missing_ok=True`). An orphan `.wav` after a crash between the two deletes is unlisted and harmless (the JSON is gone, so `listing()` never finds it); a leftover JSON whose WAV is gone is cleaned up by the next delete.
- **Concurrent creates serialized:** The both-stores `exists` check and the file writes hold `voxcpm2_create_lock` — exactly one create for a given id wins (201); the other is 409, cross-engine included. Delete and listing take no new lock.

### Id uniqueness

Ids are validated with `fullmatch` of `^[a-z0-9][a-z0-9-]{1,63}$` before any path is built. A clone-create checks both stores before saving: a collision with a Reverb `.npz` (on disk, even when the Reverb store object is absent) or a VoxCPM2 `.json` is 409.

### Reverb store

`<voices_dir>/<voice_id>.npz` — unchanged. `ReverbEngine`'s loader creates the root `voices_dir`; VoxCPM2 creates only the `voxcpm2/` subdirectory.

## 10. Check-then-use census

For every pair where a clone is checked and then used — the clone can vanish between the two calls. The obligation is the requirement "A clone that vanishes between check and use never raises".

### Model listing check (speech and clone-create)

The first step of both the speech path (§6.1) and the clone-create path (§6.5) is a model listing check: the request's `model` is matched against the listed TTS engine ids from `GET /v1/models`. Unlisted answers 404 with the `unknown model` body (§6.2 rule 10). The check runs before any engine gate, reads no engine state and takes no lock — it is a simple set-membership test over the configured engines. The listed ids are `reverb-tts` (when `SPEAKEASY_TTS_ENABLED` is true) and `voxcpm2` (when `SPEAKEASY_TTS_VOXCPM_ENABLED` is true).

### Speech path (`VoxCPM2Engine`)

| Pair                                          | File:line in spec (server.py)           | Vanished between calls → outcome                                           |
|-----------------------------------------------|-----------------------------------------|----------------------------------------------------------------------------|
| `exists(voice_id)` → `load(voice_id)`         | speech handler, voice resolution        | `FileNotFoundError` caught → 400 `"unknown voice"`, same as Reverb's path  |
| `listing()` → per-clone `info()` in response  | `_voice_objects()` (shared listing)     | Clone absent from the response — no 500                                    |
| `exists(voice_id)` → `_path(voice_id)` → library | speech handler, build library args   | Library raises `FileNotFoundError` → caught → 400 `"unknown voice"`        |

### Clone create path (VoxCPM2 — filesystem only)

| Pair                                              | File:line   | Vanished between calls → outcome                                           |
|---------------------------------------------------|-------------|----------------------------------------------------------------------------|
| `exists(voice_id)` before save → `save()`         | create handler | Serialized under `voxcpm2_create_lock` — the `exists` re-check and the write are atomic with respect to concurrent creates. A delete could race: `exists` passes, file deleted, `save` writes normally (no model runs, no dependency on the pre-existing file). |

### Delete path

| Pair                                              | Vanished between calls → outcome                                           |
|---------------------------------------------------|----------------------------------------------------------------------------|
| `exists(voice_id)` → `unlink()` (VoxCPM2 store)   | `unlink(missing_ok=True)` — both deletes report success. Same as Reverb.   |
| `exists(voice_id)` (Reverb store) → `delete()`    | Id not found in VoxCPM2 store → fall through to Reverb path. The Reverb path gates on `tts_unavailable()` exactly as on `main` before the lane — while Reverb is not ready the delete answers Reverb's fixed 503 before reaching the filesystem check. |

### Delete during load / unload

The delete is a filesystem operation on the voice store, which is separate from the engine's load/unload lifecycle. A delete during an active load or unload succeeds — the loader does not hold the store's lock (there is no store lock). The store object exists from startup and survives engine unload (the directory itself is created by the first save; §5, disagreement 4).

## 11. UI behaviour

The existing three-panel page (`index.html` + `app.js`) gains a VoxCPM2 engine selector and three new controls. The obligations are the four page requirements in the delta; this section keeps the prose's detail tables.

### 11.1 Engine selector

A `<select id="speak-engine">` above or beside the voice select, with two options: `reverb-tts` (default) and `voxcpm2`. **The page never offers an engine the server does not list:** the `voxcpm2` option is present only while `/health/ready` reports `voxcpm2` as something other than `disabled` — when the engine is disabled it is absent from the listing and the page does not offer it. The page already sends `model` on every speech and clone request; that stays. Switching engines:

- Rebuilds the voice list filtered to that engine.
- Reverb selection: shows the language `<select>`. The page keeps the select's content across re-renders and refills it from `data.languages` when the key is present (as today — O-R7a: `languages` is present whenever Reverb is ready, omitted otherwise). VoxCPM2 selection: hides or disables the language `<select>` (VoxCPM2 needs no language tag), and the page keeps the select's existing content for when the user switches back.
- Shows/hides the `cfg`, `design`, and `style` controls (visible only for `voxcpm2`).
- The Speak button sends `model` matching the selected engine.

The clone panel gains a similar engine selector (`model` field in the multipart). For `voxcpm2`: the language field is hidden (the stored value passes through to metadata but is not user-visible). The `text` field is optional (its label changes to "Transcript (optional for VoxCPM2)").

### 11.2 New controls (VoxCPM2 only)

| Control           | Element                                    | Behaviour                                                                                      |
|-------------------|--------------------------------------------|------------------------------------------------------------------------------------------------|
| CFG (guidance)    | `<input type="range" min="1.0" max="5.0" step="0.1">` + display | Default 2.0. Sent as `cfg` in the speech JSON.                    |
| Design            | `<textarea placeholder="describe a voice, e.g. 'A young woman, gentle and sweet voice'">` | Up to 300 chars. Sent as `design`. Disabled when a clone is selected. |
| Style             | `<textarea placeholder="style hint, e.g. 'slightly faster, cheerful tone'">` | Up to 200 chars. Sent as `style`. Mutually exclusive with `design`. |

### 11.3 Voice list filtering

`GET /v1/audio/voices` returns `engine` on every object. The voice `<select>` is rebuilt with only the selected engine's voices. For `voxcpm2`: only clones appear (plus `"default"` as a synthetic first option).

### 11.4 First-use loading state

When a `voxcpm2` request (speech or clone-create) returns 503 with the loading reason:

- The Speak button (or clone Save button) re-enables (the 503 is a normal rejection, not a hang).
- The error area shows the **engine-specific** loading message from the page's own per-state mapping (§11.6) — engine-specific means the page checks `voxcpm2` state on a 503 and never shows the Reverb loading message for a VoxCPM2 request.
- The pending request (speech input, voice, cfg, design, style — and for clone-create: the file blob, text, language, voice_id, model) is saved.
- The page polls `/health/ready` **every 5 seconds** during the load. When `body.voxcpm2` becomes `"ready"`, the pending request is **auto-sent exactly once** — the page re-sends the speech or clone-create request the user made while the engine was loading. The voices are reloaded and the error is cleared. A one-shot "ready" notification is shown in the status display — the user sees `"tts: ready, voxcpm2: ready"`.
- The 5-second poll continues every 5 seconds for as long as the server reports `voxcpm2` as `"loading"` — the page polls at least every 5 seconds during the entire load (O-R3a). The poll stops only when `voxcpm2` becomes `"ready"` (auto-send pending request), `"error"` (discard pending request, revert to 30 s), or any other non-loading status. The load always ends in `ready` or `error` by the loader's own `finally` block, so the poll always terminates.

### 11.5 Idle unload state

After an idle unload, the next `voxcpm2` request gets the `not_loaded` 503, which starts a new load. The UI shows the same loading message. This is identical to the first-use path.

### 11.6 Error handling (new messages)

The page maps each VoxCPM2 state to its own display string — exactly as Reverb's page does today (`app.js:17-18` maps `tts_state` to a per-state message). The API's 503 bodies (§6.3) are the authoritative contract and are tested byte-exact; the page's strings are the UI contract and are tested in UI scenarios. The page never claims to show the API string.

| State                            | Page display message                                                                             |
|----------------------------------|--------------------------------------------------------------------------------------------------|
| 401                              | "Wrong or missing API key — enter it above." (unchanged)                                        |
| 503 (voxcpm2 `disabled`)         | "VoxCPM2 is disabled — enable it in the server config and restart."                              |
| 503 (voxcpm2 `not_loaded`/`loading`) | "VoxCPM2 is still loading (first start downloads ~4.7 GB of weights) — check back in a minute." |
| 503 (voxcpm2 `error`)            | "VoxCPM2 encountered an error and is unavailable — check the server logs."                       |
| 503 (voxcpm2 bad take)           | "VoxCPM2 could not generate a good take for this input — try shorter text or a different seed."  |
| 400 (VoxCPM2 field on Reverb)    | `error.body.error.message` — shown verbatim.                                                     |
| 400 (`speed` != 1.0 on VoxCPM2)  | `error.body.error.message` — shown verbatim.                                                     |
| 400 (input starts with `(`)      | `error.body.error.message` — shown verbatim.                                                     |
| Network error                    | "Could not reach the server — check the connection." (unchanged)                                 |

### 11.7 CSP and security

No change to the CSP. No new third-party scripts. All engine names, voice names, and error messages are written with `textContent`. The API key stays in `sessionStorage`.

## 12. Slices

Nine coder slices in dependency order. Each produced a conventional commit on its
branch; each branch started from the previous slice's merge. The tasks, with
their branches and files, are in `tasks.md`. Two slices had a written contract
beyond their table row:

### Slice c1 contract (dependencies)

- Add a `tts-voxcpm` extra as in `ref/voxcpm2/results/pyproject.diff`.
- Add the ten override-dependencies entries; `sys_platform == 'never'` for each.
- `uv lock` — verify zero existing pinned versions changed and fsspec stays at 2026.9.0. Use `uv lock --dry-run` diff.
- `Dockerfile.cuda`: add `--extra tts-voxcpm` to both `uv sync` lines; add `import voxcpm` to the sanity step.
- `Dockerfile.rocm`: add `--extra tts-voxcpm` to both `uv sync` lines; add a two-line sanity step: `import voxcpm` and `from voxcpm import VoxCPM` (a warm import, no model load).
- `tests/test_lock_default.py` must keep passing — the CPU build is unchanged — and gains `test_voxcpm2_extra_excludes_supply_chain_leaks` (SEC-V11's supply-chain proof test).
- `tests/test_images.py` (new): asserts both Dockerfiles carry `--extra tts-voxcpm` on both `uv sync` lines, both sanity steps import the engine, and no `uv sync` follows the source-built CTranslate2 wheel in `Dockerfile.rocm`.

### Slice c8 contract (docs and round-trip)

- `README.md`: add `SPEAKEASY_TTS_VOXCPM_*` config rows (enabled, model, idle_seconds). Add 48 kHz `pcm` note, VoxCPM2 model description, CC BY-NC 4.0 vs Apache-2.0 license note, and a line stating recovery from a failed VoxCPM2 load is a server restart (no auto-retry).
- `README.docker.md`: note that VoxCPM2 is verified on ROCm only; the CUDA image imports it but no NVIDIA GPU has run inference.
- `scripts/tts_roundtrip.py` (existing): extended with `--engine` and `--cfg`. Run inside the ROCm image with `--engine voxcpm2`, it polls `/health/ready` until `voxcpm2 == "ready"`, then tests plain speech, design, clone, styled clone, transcript-assisted clone, bad-take path, `cfg` bounds, and idle unload. Each step outputs one JSON line. No new round-trip script.
- Import `ref/voxcpm2/README.md` (spike record) and `ref/voxcpm2/results/` into the repo as `spikes/005-voxcpm2-rocm/`, with a one-line README linking to the spike record.

**Gate for every slice:** `git add` every new file, then `pre-commit run --all-files`; `uv run --frozen --extra cpu --extra tts pytest tests/ -q`; and `UV_PROJECT_ENVIRONMENT="$PWD/.venv-ci" uv sync --frozen --all-groups && UV_PROJECT_ENVIRONMENT="$PWD/.venv-ci" uv run --frozen pytest tests/ -q`. Only c1 may change `pyproject.toml`, `uv.lock`, or the Dockerfiles.

## 13. Risks and open questions

| #  | Risk / question                                                                                           | Who settles it                     | When       |
|----|-----------------------------------------------------------------------------------------------------------|------------------------------------|------------|
| 1  | **Loudness.** Output varies by up to 17 dB across `cfg` and ~4 dB on seed. Normalising would change the sound the owner approved. | Owner — after using it             | post-merge |
| 2  | **Reference length for VoxCPM2.** The library's `_encode_wav` pads to patch-aligned length and imposes no minimum. The spec keeps Reverb's 1–30 s. If a 1 s clip crashes the pad-to-patch logic, the minimum is raised. | Coder (c5) — verify at implementation | c5         |
| 3  | **Reproducibility.** A request without `seed` is not reproducible. With the shared lock two engines never run at once, so a seed sequence is deterministic across requests. The spec states both. | Documented — no action             | —          |
| 4  | **CUDA runtime.** No NVIDIA GPU has run VoxCPM2 in speakeasy. The CUDA image imports the engine; the orchestrator runs a real CUDA take at landing. If it fails, the lane ships with a CUDA limitation note. | Orchestrator at landing            | landing    |
| 5  | **First-use wait on a cold cache.** The 4.7 GB download takes minutes; the page polls `/health/ready`. If the owner's volume is cold, the first successful request can be minutes away. The 503 message names the ~4.7 GB download. | Coder (c4, c7) — clear loading message | c4, c7     |
| 6  | **`torch.manual_seed` determinism across GPU architectures.** Verified on gfx1151 only; a CUDA or different HIP arch may produce different audio for the same seed. | Orchestrator at landing            | landing    |
| 7  | **48 kHz `pcm` format.** 48 kHz s16le mono is unusual — most clients expect 24 kHz from OpenAI's TTS API. The README documents it; users of the `pcm` format must handle the higher rate. | Documented in README (c8)          | c8         |
| 8  | **`design` and `style` quality variance.** The model card notes results "may vary between runs; generating 1–3 times is recommended." The server does not retry on quality; the user can re-request with a different seed. | Documented — no action             | —          |
| 9  | **Voice list `engines` and backward compatibility.** The `engines` array and per-object `engine` field are new. Existing clients that read the voice list will see new fields; they are additive and should not break a client that ignores unknown keys. | Documented — no action             | —          |
| 10 | **Preset-name collision across engines.** While the Reverb engine is not loaded, a VoxCPM2 clone can be created under the id of a Reverb preset — preset ids exist only on a loaded engine, so the cross-engine check cannot see them; once Reverb loads, the voice listing shows two objects with that id. Accepted for now: the alternative is a hand-copied preset list that goes stale. | Accepted — no action               | —          |

Open at the conversion, from the owner's directives in `openspec/config.yaml`:
whether the default of `SPEAKEASY_TTS_VOXCPM_ENABLED` flips to false is the
owner's open call, and the nano-vLLM runtime is this engine's runtime by the
owner's instruction — a later change, not an open question of this record.

## 14. Revision history

### rev4 — `model` required and listed, `voice` length cap, no default engine

Owner's ruling of 2026-11-27, quoted in §2. Three changes, binding:

- `model` is required on speech and clone-create (§6.1, §6.5). Its value must be a listed TTS engine id — `reverb-tts` or `voxcpm2`. Missing/empty → 422. Unlisted → 404 `unknown model`. The check runs before any engine gate, reads no state, takes no lock. No default — a typo'd or empty `model` no longer falls through to Reverb.
- `voice` capped at 64 characters (§6.1 request table). A saved clone id is at most 64 characters and the longest preset id is 17, so no valid voice is excluded; the bound keeps an unbounded string from entering a body that names the unknown voice.
- `GET /v1/models` lists TTS engine ids by **configuration**, not load state (§6.7, state table): `reverb-tts` whenever `SPEAKEASY_TTS_ENABLED` is true, `voxcpm2` whenever `SPEAKEASY_TTS_VOXCPM_ENABLED` is true. A listed engine that is not ready keeps its 503s; a disabled engine is absent from the listing and answers 404.
- MF-22's `disabled` 503 for speech and clone-create is superseded — disabled engines are unlisted and answer 404 (§6.2, state table). Delete of a VoxCPM2 clone while disabled stays 404 "no saved voice"; the voice listing keeps its gate.
- One coder slice added (§12, the model-required slice, c9). The Reverb spec gets one supersession note on its §4.2 `model` row.
- Reviewer mechanical completions (rev4 review): the Reverb-side state table's `disabled` row corrected to the ruling (speech and clone create 404, delete 503) and its heading's "unchanged" dropped; the owner's words quoted verbatim above; the model-selection scenarios' clone-create cells completed (typo'd `model` on every engine state, empty `model` 422; now in the delta); the hostile-id test's adaptation to the voice cap named; cross-references fixed to point at the Reverb spec's §4.2 row.

### rev3 — MF-25, MF-26

**MF-25 — delete gate keeps Reverb's pinned contract.** The VoxCPM2-store half answers when the store exists (filesystem operation — no engine needed) and the state is not `disabled`; the Reverb-store fall-through gates on `tts_unavailable()` exactly as today — a delete of a Reverb clone while Reverb is not ready answers Reverb's fixed 503 in every VoxCPM2 state, no Reverb status change. §6.6 states it once; the state table's delete column, §8.5 and §10 agree.

**MF-26 — idle-unload timer guarded by engine state; loader resets last-used at completion.** The timer unloads only when `voxcpm2_state == 'ready'` — a tick in any other state skips. The loader sets `voxcpm2_last_used = time.monotonic()` at load completion so the idle clock measures from the ready transition. Two race rows added to §8.5: (a) timer tick during load (pre-`tts_lock` phase) guarded by the state check — no clobber of `loading`; (b) timer tick just after load completes guarded by the fresh last-used — no reload thrash. Both interleavings get a scenario and test (`test_voxcpm2_timer_skips_during_load`, `test_voxcpm2_timer_skips_after_load`).

### rev2 — MF-13 to MF-24

**MF-13 — listing restores Reverb's `languages` and 503 strings (O-R7a).** `languages` present whenever Reverb is ready, omitted otherwise; the page keeps its content and refills. Pinned 503 strings stay byte-identical when the 503 is Reverb's alone.

**MF-14 — clone-create gating locked to the state table (O-R1a).** `not_loaded`/`loading`/`error` → 503 with that state's reason; load starts in `not_loaded`; 201 only in `ready`. §6.5 and the state table agree.

**MF-15 — voice-listing gate stated once (O-R8a).** 200 whenever voxcpm2 is enabled (any state; clones from disk; presets only while Reverb ready) or Reverb is ready; 503 only when voxcpm2 disabled and Reverb not ready. §6.4 and §7 agree.

**MF-16 — last-used bump removed from clone-create, listing, and delete (O-R4a).** Only VoxCPM2 speech bumps `voxcpm2_last_used`. State table ready row corrected.

**MF-17 — fake module pinned to `(audio, bad_case)` tuple (R12/SEC-V8).** Superseded by the as-built `BadTake` exception (§5, disagreement 1).

**MF-18 — clone-create decode path named (O-R6a).** `faster_whisper.audio.decode_audio(data, sampling_rate=16000)`; written with `soundfile.write(..., 16000, subtype='PCM_16')`; Reverb's limits and fixed 400s unchanged.

**MF-19 — load trigger uses dedicated state lock (O-R2a/O-R9a).** Starting a load never takes `tts_lock` and never skips. A shared helper holds a small dedicated `voxcpm2_state_lock` for the `not_loaded`→`loading` check-and-set; the first caller that wins it spawns the loader. Speech and clone-create both call the helper. The loader thread takes `tts_lock` for the load itself; while it waits behind a Reverb take the state is `loading` and requests answer the loading 503.

**MF-20 — §7.4 split into per-engine protocols (O-R4a).** VoxCPM2 speech: gate → acquire → re-check → seed → generate → map bad_case → bump `voxcpm2_last_used`. Reverb speech: Reverb's own gate → acquire `tts_lock` → synthesize. Only VoxCPM2 speech bumps `voxcpm2_last_used`.

**MF-21 — rule 7 and leading-`(` 400 get exact JSON messages; rule 8 added to the speech contract (O-R13a; §6.2 rule 8).**

**MF-22 — 503 bodies pinned once in the speech contract (§6.3); page maps states to its own strings (like Reverb's `app.js:17-18`). `disabled` body added to the same table (O-R7a).**

**MF-23 — README recovery note added to c8 contract.**

**MF-24 — 2-minute poll cap removed; 5-second poll continues while server reports `loading` (O-R3a).**

### Landing

The spec was validated against `voxcpm` 2.0.3 (PyPI wheel, `openbmb/VoxCPM2`
weights), spike 005 (gfx1151) and speakeasy `main` `c20645e`. The lane landed
on `main`; the repository history shows it as the squash commit `301cf43`,
"feat(tts): VoxCPM2 as a second TTS engine; model is required and listed"
(#8), the commit after `c20645e`.
