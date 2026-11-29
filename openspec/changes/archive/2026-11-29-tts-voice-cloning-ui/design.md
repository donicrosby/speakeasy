# Design: Speakeasy TTS, voice cloning and web UI

Backfill of the landed prose spec `docs/specs/tts-voice-cloning-ui.md` (spec
v1.0, "Validated against `reverb-tts 1.0.1`, spike 004 (gfx1151), speakeasy main
`5700710`"). The feature landed as PR #6 (`91dc165`, "feat(tts): Reverb TTS
engine, voice cloning API and web UI") and was amended by PR #7 (`c20645e`,
"fix(tts): a clone deleted mid-request is never a 500"), whose race outcomes the
prose had already absorbed. This file is the narrative moved from the prose; the
contract itself — every requirement and its scenarios — lives once, in
`specs/tts-voice-cloning-ui/spec.md`. Nothing below restates a requirement: where
the prose restated one, this file cites the requirement's name instead.

The ruling codes the narrative was written with (SEC-01…SEC-16, §numbers) stay
here as they were written; the line numbers cite the files as they stood at
`5700710`, the commit the prose was validated against, unless a later commit is
named.

## 1. Goals and non-goals

### Goals

Serve Reverb-TTS from speakeasy — preset voices, zero-shot voice clones saved
from a reference clip, and an OpenAI-compatible `POST /v1/audio/speech`. Ship a
single static web page at `/` that demos the round trip: record or upload →
transcribe → speak the text in a preset or a cloned voice.

### Non-goals

- Audio streaming (chunked transfer, Server-Sent Events). *(Later delivered by
  `tts-streaming`.)*
- SSML markup.
- True playback-rate control — `speed` is a length factor, not a time-stretch.
- Voice training, fine-tuning, or speaker adaptation beyond the library's
  zero-shot `voice()`.
- User accounts, per-client API keys, or multi-tenancy beyond the existing
  single bearer token.
- Opus or OGG output — `response_format` covers wav, mp3, flac, pcm.
- A UI framework (React, Vue, etc.), a build step, or a bundler.
- Gradio integration.
- CUDA runtime verification — the ROCm host covers it; CUDA builds pass the
  import sanity check only.
- Any change to the existing transcription endpoints' behaviour, response
  shape, or engine routing.

## 2. Owner's decisions

Copied from the brief's decisions table (rows 1, 2, 4, 5, 6, 7, 8). These are
settled; the spec restates them and does not reopen them.

| #  | Decision                | Answer                                                                                                                                                                                                                |
|----|-------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1  | UI tech                 | Single static page served by speakeasy — vanilla HTML/JS/CSS at `/`, no build step, no new deps.                                                                                                                      |
| 2  | Cloned voices           | Saved on disk + list/delete API — persist in the `/models` volume as `.npz`, survive restarts.                                                                                                                        |
| 4  | Process model           | TTS in the server process (not a worker) — set by the coexistence smoke in the brief, not a preference.                                                                                                        |
| 5  | `/v1/audio/speech` shape | OpenAI JSON body (`model`, `input`, `voice`, `response_format`, `speed`) + two extensions: `language`, `seed`. Agent decision, overridable.                                                                           |
| 6  | Cloning API             | `POST /v1/audio/voices` multipart (`file`, `text`, `language`, optional `voice_id`). OpenAI has no clone endpoint; this is an extension. Agent decision.                                                              |
| 7  | `response_format` default | `mp3`, same as OpenAI; the UI asks for `wav`. Agent decision.                                                                                                                                                       |
| 8  | TTS load                | Background thread at startup; endpoints answer 503 with a reason until ready. Agent decision.                                                                                                                         |

Where each decision landed: 1 → "The web UI is one static page served with a
strict CSP"; 2 → "A saved clone is one .npz file under the voices root, written
atomically" and the delete requirement; 4 → "The engine lock serialises
synthesis and cloning" (one process, one lock); 5 and 7 → "A speech request
carries OpenAI's fields with fixed bounds"; 6 → "Clone-create takes a multipart
reference clip with bounded fields"; 8 → "The Reverb engine loads in the
background and reports readiness".

## 3. Verified facts

### VERIFIED — `reverb-tts 1.0.1`

- **Weights revision.** `tts.py:29` — `REVISION = "v1.0.0"`; the default tag for `software-mansion/Reverb-TTS`.
- **Preset count.** 16 preset voices (`spikes/004-reverb-tts-rocm/results/result.json:presets`); `preset_voices()` enumerates them (`tts.py:156-164`); `preset_voice(name)` raises `ValueError` on unknown (`tts.py:180-181`).
- **Voice save/load.** `Voice.save(path)` → `np.savez(path, codes=…int16, text=…, language=…)` (`tts.py:67-73`). `Voice.load(path)` reads `.npz` with `codes` (int64, `[8, frames]`), `text`, `language` (`tts.py:83-87`).
- **`generate` return type.** `np.ndarray` float32 at the model's sample rate (`tts.py:269` — `return out[0] if single else out`).
- **Sample rate.** `tts.py:116-117` — `self.codec.config.sample_rate`; measured 24000 on gfx1151.
- **`speed` semantics.** `tts.py:228` — "a factor on the estimated length", not a time-stretch.
- **Languages.** `text.py:14-22` — `LANGUAGES: Dict[str, str]` lists 7: de, en, es, fr, it, pl, pt. `check_language(language)` raises `ValueError` (`text.py:28-31`).
- **Reference decode (lib path).** `audio.py:34-36` — `sf.read(str(audio), dtype="float32", always_2d=True)` reads via libsndfile (WAV, FLAC, MP3; no Opus).
- **`TTS.from_pretrained` signature.** `tts.py:120-154` — `(name, *, variant="int8", revision=None, token=None, device=None, dtype=None, sampler=None, codec=CODEC, codec_revision=None)`.
- **`voice()` signature.** `tts.py:183-204` — `(audio, text, language, *, sample_rate=None, prepare=True)`. Accepts a path or float32 array.
- **Variants.** `tts.py:32` — `VARIANTS = ("fp32", "fp16", "int8", "int4")`; "every variant … download[s] faster but run[s] at the same speed" (`tts.py:140-141`).

### VERIFIED — speakeasy commit `5700710`

- **Auth.** `server.py:41-53` — `require_auth` uses `secrets.compare_digest`; bearer token on `/v1/*` when `SPEAKEASY_API_KEY` is set; health probes stay open.
- **Error shape.** `server.py:159-161` — `JSONResponse(status_code=503, content={"error": {"message": …}})`.
- **Config prefix.** `config.py:10` — `SettingsConfigDict(env_prefix="SPEAKEASY_")`.
- **CI test job.** `test.yml:22` — `uv sync --all-groups` *(no extras)*; any new test must pass without the `tts` extra installed.
- **Docker sanity.** `Dockerfile.cuda:49`, `Dockerfile.rocm:167` — both import `reverb_tts` in their final sanity step.
- **Existing endpoints unaffected.** `server.py:143-235` — `/v1/audio/transcriptions`; `responses.py` defines `FORMATS`; no existing test file is modified.

### VERIFIED — speakeasy `main` `4639466` (read 2026-11-29 for this backfill)

- **Startup loader.** `server.py:164-207` — `start_tts()` returns early when a load is in flight or done, when the setting is false, or when `reverb_tts`/`torch` do not import (state stays `disabled`, no thread); otherwise `tts_state = "loading"` and one daemon thread `tts-load` runs `_load_tts()`, which builds `ReverbEngine` and `VoiceStore`, publishes the store before the engine, sets `ready`, or sets `error` and `log.exception`s the detail.
- **Engine.** `engines.py:150-215` — HIP-only cuDNN disable, presets fetched once into `_presets`, one `threading.RLock` around `synthesize` and `clone`.
- **Store.** `voices.py:21-130` — `VOICE_ID` fullmatch; `VoiceStore` creates the root `0o700`; `listing()` reads each file once and skips what it cannot read; `save()` writes `.{id}.{uuid}.tmp.npz` then `os.replace`, returning the temp's mtime; `delete()` unlinks with `missing_ok`.
- **Speech route.** `server.py:761-907` — `model` is required (`min_length=1`) and must be listed (404); the Reverb path strips `input`, resolves the voice, defaults `language` to the voice's, validates it, then runs one `synthesize` under `tts_lock`.
- **Clone route.** `server.py:1372-1465` — `model` form field required; preset check before the regex; 20 MB cap read; decode and duration outside the locks; re-check, clone and save under `voxcpm2_create_lock` and the engine's RLock; 201 body built from held values.
- **Static UI.** `server.py:383-400` — `CSP` constant, `StaticFiles` mount, `FileResponse` for `/` with `X-Content-Type-Options` and `Referrer-Policy`; `static/app.js:11-12` `KEY_STORAGE = "speakeasy_key"` read from `sessionStorage`; `app.js:1049` `setInterval(refreshStatus, 30000)`; `app.js:909-910` the client-side 1–30 s check; `app.js:855` `window.confirm` before a delete.

### VERIFIED — spike 004 (gfx1151 ROCm)

- **Seed reproducibility.** `spikes/004-reverb-tts-rocm/results/result.json:seed_reproducible` — `true`.
- **GPU memory.** `spikes/004-reverb-tts-rocm/results/result.json:gpu_mem_peak_mb` — 1984 MB peak; after load 1430 MB.
- **MIOpen.** `spikes/004-reverb-tts-rocm/README.md:7,32` — find mode costs 1.5–19 s per new output length, so `torch.backends.cudnn.enabled = False` is required on HIP. The spike's `miopenStatusUnknownError` came from an invalid `MIOPEN_FIND_MODE=default` value, not find-mode flakiness; the README records it precisely so nobody reads it as MIOpen being flaky.

### ASSUMED

- **CUDA TTS at runtime.** The CUDA image's sanity step imports `reverb_tts` against cu130 torch, but no NVIDIA host has run inference. **Settled by:** orchestrator runs `scripts/tts_roundtrip.py` on an NVIDIA host at landing; if it fails the PR ships with a CUDA limitation note. *(Still open at `4639466`: no NVIDIA run is recorded in the repo.)*
- **`speed` quality at extremes (0.25, 4.0).** Unverified. **Settled by:** Task 12 on the AMD host reports audio duration and transcript similarity; if quality degrades badly, clamp to a documented range in a follow-up.
- **Clone quality after PyAV resample (24 kHz swresample).** The server decodes uploads with `faster_whisper.audio.decode_audio` (PyAV) rather than the library's own `soundfile` path (kaiser-best). **Settled by:** Task 12 step 4 (clone → speak → transcribe → similarity ≥ 0.8).

## 4. HTTP contract — detail

All `/v1/*` endpoints require the bearer token (existing `require_auth`).
`/health`, `/health/ready`, `GET /`, `/static/*` stay open. The obligations are
the requirements "The TTS endpoints demand the bearer token…", "TTS endpoints
answer 503 with a fixed reason…", "The voice listing returns presets then
clones…", "A speech request…", "Speech returns the encoded audio…", "Speech
resolves a saved clone…", "Clone-create takes a multipart reference clip…",
"The reference clip must decode…", "A clone id that collides…", "A created
clone answers 201…", "Clone-create decodes outside the lock…" and "Deleting a
saved clone…". What follows is the tabular detail those requirements cite.

### 4.1 `GET /v1/audio/voices` — response 200

```json
{
  "object": "list",
  "languages": ["de", "en", "es", "fr", "it", "pl", "pt"],
  "data": [
    {
      "id": "en_male_narrator_1",
      "object": "voice",
      "type": "preset",
      "language": "en"
    },
    {
      "id": "clone-a1b2c3",
      "object": "voice",
      "type": "clone",
      "language": "en",
      "transcript": "exact reference text",
      "created": 1700000000
    }
  ]
}
```

- `created` is Unix seconds, from the file's mtime.
- 401 (wrong/missing key): `{"detail": "Invalid or missing API key"}` — the existing FastAPI `HTTPException` shape.
- The three 503 messages are fixed; exception details are logged (`log.exception`) but never returned.

*As built at `4639466` (`tts-voxcpm2-engine`):* the body also carries `engines`
(the sorted set of engine ids present) and every object carries `engine`
(`"reverb-tts"` for everything this spec defines); the 503 applies only while
the voxcpm2 engine is also disabled, since a listed second engine answers 200
from disk.

### 4.2 `POST /v1/audio/speech` — request body (`application/json`)

| Field              | Type                              | Default                  | Validation                                                   |
|--------------------|-----------------------------------|--------------------------|--------------------------------------------------------------|
| `input`            | `str`                             | *(required)*             | Min length 1 (non-whitespace), max 4096 chars.               |
| `voice`            | `str`                             | `"en_male_narrator_1"`   | A preset id or a saved clone id.                             |
| `response_format`  | `"wav"` \| `"mp3"` \| `"flac"` \| `"pcm"` | `"mp3"` | —                                                            |
| `speed`            | `float`                           | `1.0`                    | `0.25 ≤ speed ≤ 4.0`. A length factor, not a time-stretch.  |
| `model`            | `str`                             | `""`                     | Accepted for OpenAI clients; the server has one TTS model. Superseded on 2026-11-27 by the owner's ruling, formalized in `tts-voxcpm2-engine.md` rev4 section 5.1: `model` is required and must be a listed engine. |
| `language`         | `str` \| `null`                   | `null`                   | One of the 7 supported codes. Defaults to the voice's language. |
| `seed`             | `int` \| `null`                   | `null`                   | Reproducible take when set; drawn randomly when null.        |

> Streaming delivery is specified in `tts-streaming`.

**Response 200:** body is the encoded audio bytes. Headers: `Content-Type`
(`audio/mpeg`, `audio/wav`, `audio/flac`, `audio/pcm`), `X-Speakeasy-Engine:
"reverb-tts"`, `X-Speakeasy-Elapsed` (float seconds of inference),
`X-Speakeasy-Audio-Duration` (float seconds of output audio; the transcriptions
endpoint uses `X-Speakeasy-Duration` for the same concept — intentional, a future
reconciler may unify them), `X-Speakeasy-RTF` (`elapsed / duration`).

**Response 422:** FastAPI validation error (`speed` out of range,
`response_format` not in the enum) — existing Pydantic shape.

### 4.3 `POST /v1/audio/voices` — request body (`multipart/form-data`)

| Field       | Type     | Default                | Validation                                                                   |
|-------------|----------|------------------------|------------------------------------------------------------------------------|
| `file`      | file     | *(required)*           | Reference audio recording, max 20 MB.                                        |
| `text`      | `str`    | *(required)*           | The reference's exact transcript — non-empty after stripping.                |
| `language`  | `str`    | `"en"`                 | One of the 7 supported codes.                                                |
| `voice_id`  | `str`    | `clone-<hex8>`         | `^[a-z0-9][a-z0-9-]{1,63}$`. Auto-generated when omitted.                   |

**Response 201:**

```json
{
  "id": "clone-a1b2c3",
  "object": "voice",
  "type": "clone",
  "language": "en",
  "transcript": "exact reference text",
  "created": 1700000000
}
```

- **413** known limitation: the 20 MB check runs after Starlette has spooled the
  multipart body to disk, same as the existing transcriptions endpoint.
- **409 ordering:** the preset check runs before the id regex because real
  preset ids use `_`, which the store regex rejects, yet a preset collision must
  still be 409, not 400.
- **SEC-05** known limitation: decoded length is not bounded before decode (20 MB
  of compressed audio can decode to hours of float32).

*As built at `4639466` (`tts-voxcpm2-engine`):* the form also carries a required
`model` field (`reverb-tts` selects this path; 422 when missing, 404 when
unlisted), and the locked region takes the cross-engine `voxcpm2_create_lock`
as well as the engine's RLock, so a same-id create on either engine is one 201
and one 409.

### 4.4 `DELETE /v1/audio/voices/{voice_id}` — response 200

```json
{"id": "clone-a1b2c3", "object": "voice", "deleted": true}
```

*As built at `4639466` (`tts-voxcpm2-engine`):* the body also carries
`"engine": "reverb-tts"`, and the route resolves the voxcpm2 store first (a
filesystem op needing no loaded engine) before the Reverb gate.

### 4.5 Additions to existing endpoints

**`GET /health/ready`** gains `"tts": tts_state` (`"disabled"` | `"loading"` |
`"ready"` | `"error"`) in its JSON body. Existing `status`/`device`/`models`
keys unchanged.

**`GET /v1/models`** appends `{"id": "reverb-tts", "object": "model",
"created": 0, "owned_by": "speakeasy"}` when `tts is not None`. Existing entries
unchanged. *Superseded as built:* the id is listed from configuration while
`SPEAKEASY_TTS_ENABLED` is true, whatever the load state (`tts-voxcpm2-engine`,
`transcription-no-default-model`).

## 5. On-disk contract

- **Directory:** `SPEAKEASY_VOICES_DIR` when set (the value **is** the voices root — no `/voices` suffix is appended); otherwise `<hf_home or ~/.cache/speakeasy>/voices`.
- **File:** `<voice_id>.npz`, written by `reverb_tts.Voice.save()` (`tts.py:67-73`).
- **Contents:** `codes` (int16 `[8, frames]`), `text` (the transcript string), `language` (language code string), optional `speech_frames` (int).
- **Voice id regex:** `^[a-z0-9][a-z0-9-]{1,63}$`. An id is validated before it ever becomes a path; invalid ids are rejected, never sanitized.
- **Mode:** the voices directory is created with `0o700` at store init.
- **Note for coder slices:** the brief's Task 1 `voices_dir_default()` snippet appends `/voices` in both branches — the spec's semantics above (set value IS the root) win. Adjust the snippet, don't copy it.

*As built at `4639466`:* `check_voice_id()` uses `fullmatch`, not `match`,
because `$` matches just before a trailing newline (`voices.py:24-35`); the
temporary save file is `.{voice_id}.{uuid}.tmp.npz` (`voices.py:99`); the
VoxCPM2 store keeps its own `<root>/voxcpm2/` subtree beside these files
(`tts-voxcpm2-engine`).

## 6. Security requirements — where each landed

The sixteen named, testable requirements of the prose, with the delta
requirement that now carries each. Every scenario the prose named for them is
under that requirement.

| Code  | Obligation (as written) | Carried by requirement |
|-------|-------------------------|------------------------|
| SEC-01 | voice id is validated before any path is built (`check_voice_id()`, `VoiceStore._path()` first; `../etc/passwd`) | A voice id is validated before it becomes a path |
| SEC-02 | clone id collides with preset → 409 | A clone id that collides with a preset or a saved clone answers 409 |
| SEC-03 | clone id collides with existing clone → 409 | A clone id that collides with a preset or a saved clone answers 409 |
| SEC-04 | reference upload cap 20 MB → 413 (`MAX_REFERENCE_BYTES + 1`, before decode) | Clone-create takes a multipart reference clip with bounded fields |
| SEC-05 | reference duration bounds 1–30 s → 400 with the exact duration | The reference clip must decode to 1–30 seconds of audio |
| SEC-06 | decode failure → 400, fixed message, no exception text | The reference clip must decode to 1–30 seconds of audio |
| SEC-07 | one operation at a time; clone-create atomic (`RLock`; decode before the lock; locked region = re-check, clone, save; `def` not `async def`; unique temp file + `os.replace`) | The engine lock serialises synthesis and cloning; Clone-create decodes outside the lock and saves atomically under it; A saved clone is one .npz file under the voices root, written atomically |
| SEC-08 | model loads off the startup path (`start_tts()` daemon thread; readiness = Whisper + Moonshine) | The Reverb engine loads in the background and reports readiness |
| SEC-09 | CSP with no `unsafe-inline` | The web UI is one static page served with a strict CSP |
| SEC-10 | no inline script, style, or event handlers | The page carries no inline script, style or event handler |
| SEC-11 | no third-party script | The page loads only local resources and writes dynamic text with textContent |
| SEC-12 | no `innerHTML` with server or user data (`textContent`) | The page loads only local resources and writes dynamic text with textContent |
| SEC-13 | API key in `sessionStorage`, never in a URL (`sessionStorage.getItem("speakeasy_key")`; `api()` adds `Authorization`; no `?key=` or hash) | The page shell shows status and takes the API key |
| SEC-14 | MIOpen flag set only on HIP | cuDNN is disabled only on a HIP build |
| SEC-15 | no auth on health/root/static | The TTS endpoints demand the bearer token while health, root and static stay open |
| SEC-16 | no exception text in any response body (400, 500, 503; logged with `log.exception`) | No response body carries exception text |

SEC-13's check was a review of the shipped source (the repo has no JS harness);
as built, `test_api_key_uses_sessionstorage_and_bearer` pins it as text.

## 7. UI behaviour — detail

A single static page at `/` with three panels in a grid. Dark theme, compact. No
framework, no build step, no third-party scripts. The obligations are the seven
page requirements at the end of the delta; this section is the panel-by-panel
detail behind them.

### 7.1 Shell (`index.html`)

- A `<header>` with the title "speakeasy", a status line, and an API-key `<input type="password">`.
- Status line reads from `GET /health/ready` on load and every 30 s: device, models loaded, TTS state.
- API key: stored in `sessionStorage` on change; restored on page load. Never in a URL.

### 7.2 Panel: Listen

- **Trigger:** Record ⏺ / Stop buttons, or an Upload `<input type="file">`.
- **Recording:** `navigator.mediaDevices.getUserMedia({audio: {channelCount: 1, …}})`, `MediaRecorder`. Recorded blob decoded to mono WAV at 16 kHz via `AudioContext` + `OfflineAudioContext`. When `navigator.mediaDevices` is undefined (plain HTTP on a LAN IP), the Record buttons are replaced with the text "mic needs HTTPS or localhost — upload a file instead".
- **Request:** `POST /v1/audio/transcriptions` multipart with the WAV blob. *(As built, the page also names its transcription model — `transcription-no-default-model`.)*
- **Result:** transcript displayed in an editable `<textarea>` (used by Clone panel). Engine name, audio duration, elapsed time, RTF shown below.
- **Edge:** keeps the recording blob for the Clone panel's "use last recording" prefill.

### 7.3 Panel: Speak

- **Controls:** a textarea, a voice `<select>` (optgroups Presets / Saved, populated from `GET /v1/audio/voices`), a language `<select>` (defaults to chosen voice's language), a Speak button. The voice select opens on `en_male_narrator_1` (the API default) and its language follows it; a reload of the voices list keeps whatever the user chose.
- **Request:** `POST /v1/audio/speech` JSON with `response_format: "wav"`. *(As built, this is the fallback request; a browser with `ReadableStream` asks `tts-streaming` for pcm over SSE.)*
- **Result:** `<audio controls>` from the blob URL, a Download link, audio duration, elapsed time, × real time.
- **Loading state:** button disabled, reads "working…". TTS on CPU can take tens of seconds; other panels stay interactive.

### 7.4 Panel: Clone a voice

- **Controls:** Record/Upload (reuses the Listen panel's recording), a transcript textarea with "use last transcript" button, language `<select>`, an optional voice name input, Save button. The language select opens on `en`; a reload of the voices list keeps whatever the user chose.
- **Client-side:** enforces 1–30 s; hints 3–10 s for best quality.
- **Request:** `POST /v1/audio/voices` multipart.
- **Result:** new voice appears in the Speak select. Saved voices listed below with Delete buttons → `DELETE /v1/audio/voices/{id}`, confirmed with `window.confirm`.

### 7.5 Error handling

Every panel renders errors in a `<p class="error">` specific to that panel.

| State                        | Handling                                                                                  |
|------------------------------|-------------------------------------------------------------------------------------------|
| 401                          | "Wrong or missing API key — enter it above."                                              |
| 503 (TTS loading)            | "TTS is still loading (first start downloads ~1 GB of weights) — check back in a minute." |
| 503 (TTS disabled)           | "TTS is not available on this server."                                                    |
| 503 (TTS error)              | "TTS encountered an error and is unavailable — check the server logs."                     |
| Network error / fetch fail   | "Could not reach the server — check the connection."                                      |
| Mic unavailable              | Record buttons replaced with the HTTPS/localhost message (see 7.2).                       |

*As built (`tts-voxcpm2-engine`, `tts-streaming`):* the page has its own
VoxCPM2 message table chosen from `/health/ready`, and a 503 from the
transcription endpoint is no longer mapped through the TTS reason table
(`test_503_is_endpoint_aware`).

## 8. Prose section → requirement

| Prose | Requirement |
|-------|-------------|
| §8.1; §5 Directory | Reverb TTS is configured by four settings with fixed defaults; The voices directory is the configured root or follows the model cache |
| §4.5, SEC-08, §8.4 | The Reverb engine loads in the background and reports readiness; Readiness and the model listing report the TTS engine |
| §4.1–4.4 "TTS state: 503 when `tts is None`", §8.4–8.7 | TTS endpoints answer 503 with a fixed reason while the engine is not ready |
| §4 "All `/v1/*` endpoints require the bearer token", SEC-15 | The TTS endpoints demand the bearer token while health, root and static stay open |
| §4.1 503 note, SEC-16, §8.4 | No response body carries exception text |
| §3 (engine facts), §8.2 | The Reverb engine wraps reverb_tts with its presets cached at construction; The engine clones a voice from a reference recording and its transcript; cuDNN is disabled only on a HIP build |
| SEC-07, §4.3 409 note, §8.7 | The engine lock serialises synthesis and cloning |
| §5, SEC-01, §8.3 | A voice id is validated before it becomes a path; A saved clone is one .npz file under the voices root, written atomically; The store's listing is sorted by id and skips unreadable clones; Deleting a clone that is not saved answers False |
| §4.1, §8.5 | The voice listing returns presets then clones with the engine's languages |
| §4.2 request table, §8.6 | A speech request carries OpenAI's fields with fixed bounds |
| §4.2 response, §8.6 | Speech returns the encoded audio with the engine's headers |
| §4.2 "a clone deleted mid-request", §8.6 | Speech resolves a saved clone by id and treats one deleted mid-request as unknown |
| §4.3 fields, SEC-04, §8.7 | Clone-create takes a multipart reference clip with bounded fields |
| SEC-05, SEC-06, §8.7 | The reference clip must decode to 1–30 seconds of audio |
| SEC-02, SEC-03, §4.3 409, §8.7 | A clone id that collides with a preset or a saved clone answers 409 |
| §4.3 201, §8.7 | A created clone answers 201 and appears in the listing |
| SEC-07, §4.3 409 note, §8.7 | Clone-create decodes outside the lock and saves atomically under it |
| §4.4, §8.7 | Deleting a saved clone removes its file and answers 200 |
| §7 intro, SEC-09, §8.8 | The web UI is one static page served with a strict CSP |
| SEC-10 | The page carries no inline script, style or event handler |
| SEC-11, SEC-12 | The page loads only local resources and writes dynamic text with textContent |
| §7.1, SEC-13 | The page shell shows status and takes the API key |
| §7.2 | The Listen panel records or uploads audio and shows its transcript |
| §7.3 | The Speak panel speaks text in a preset or a cloned voice |
| §7.4 | The Clone panel saves a voice from the Listen panel's recording |
| §7.5 | Each panel renders its own errors with fixed messages |

Every `**Scenario:**` of prose §8 (fifty, in eight groups) is a `#### Scenario:`
under the requirement above, under the prose's own name lower-cased. The prose
scenario "models omits reverb-tts when unloaded" (`test_models_omits_tts_when_none`,
since removed) is kept as "models omits reverb-tts when it is disabled", proved
by `test_models_lists_tts_by_configuration`; "speech validation errors" is the
three tests it became; "speech 503, 401" sits under the 503 requirement.

## 9. Slices

Seven coder slices, in dependency order, each a card in the `speakeasy` board
with a conventional-commit deliverable on `feat/tts-voice-cloning-ui`.

| Slice | Tasks    | Files                                                                      | Tests                     |
|-------|----------|----------------------------------------------------------------------------|---------------------------|
| 1     | 1–2      | `src/speakeasy/config.py`, `src/speakeasy/engines.py`                      | `tests/test_config.py`, `tests/test_tts.py` (engine unit tests) |
| 2     | 3        | `src/speakeasy/voices.py`                                                  | `tests/test_voices.py`    |
| 3     | 4–5      | `src/speakeasy/server.py` (lifespan, state, `GET /v1/audio/voices`)        | `tests/test_tts.py` (state, list) |
| 4     | 6        | `src/speakeasy/server.py` (`POST /v1/audio/speech`, encode helpers)        | `tests/test_tts.py` (speech scenarios) |
| 5     | 7        | `src/speakeasy/server.py` (`POST/DELETE /v1/audio/voices`, decode helper)  | `tests/test_tts.py` (clone/delete scenarios) |
| 6     | 8–9      | `src/speakeasy/static/index.html`, `app.js`, `style.css`; `server.py` (mount, `/` route, CSP) | `tests/test_ui.py` |
| 7     | 10–12    | `Dockerfile.cuda`, `Dockerfile.rocm`, `README.md`, `README.docker.md`, `scripts/tts_roundtrip.py` | Existing suite + Docker sanity (manual) |

Gate for every slice: `git add` every new file, then `pre-commit run
--all-files`; `uv run --frozen --extra cpu --extra tts pytest tests/ -q`; and
`UV_PROJECT_ENVIRONMENT="$PWD/.venv-ci" uv sync --frozen --all-groups &&
UV_PROJECT_ENVIRONMENT="$PWD/.venv-ci" uv run --frozen pytest tests/ -q`
(CI's no-extras job). No slice adds, removes, or bumps a package.

### Slice 7 contract

**Docker sanity assertions (Task 10).** Both `Dockerfile.cuda` and
`Dockerfile.rocm` end with a `RUN` that imports `reverb_tts` and additionally
asserts:

1. `import importlib.resources as r, soundfile as sf`
2. `assert (r.files('speakeasy') / 'static' / 'index.html').is_file()` — the static UI shell is present in the installed wheel.
3. `assert (r.files('speakeasy') / 'static' / 'app.js').is_file()` — the JS bundle is present in the installed wheel.
4. `assert (r.files('speakeasy') / 'static' / 'style.css').is_file()` — the stylesheet is present in the installed wheel.
5. `assert 'MP3' in sf.available_formats()` — libsndfile has MP3 support; the default `response_format` would fail without it.

**Docs requirements (Task 11).** `README.md` and `README.docker.md` extended with:

- Five `SPEAKEASY_TTS_*` config rows (`ENABLED`, `MODEL`, `VARIANT`, `DEVICE`, `VOICES_DIR`).
- The `speed`-is-a-length-factor caveat (not a playback rate).
- Mic needs HTTPS or `localhost` (`getUserMedia` restriction).
- **Reverb weights are CC BY-NC 4.0 (non-commercial).**
- **A saved clone stores its transcript on disk** in the `.npz` file.
- `/v1/models` extension note.
- First-start download of ~1.1 GB for TTS weights.

**Round-trip script (Task 12).** `scripts/tts_roundtrip.py` (run inside the
image; not installed) orchestrates the real GPU path. Its contract:

1. **Wait:** poll `GET /health/ready` until `tts == "ready"` (timeout 120 s).
2. **Preset speech → wav:** `POST /v1/audio/speech` with preset `en_male_narrator_1`, a 20-word line, `response_format: "wav"` → save to `t1.wav`.
3. **Transcribe:** `POST /v1/audio/transcriptions` with `t1.wav` → compute `difflib.SequenceMatcher` similarity between transcription and the original line; assert ≥ 0.8.
4. **Clone:** `POST /v1/audio/voices` multipart with `t1.wav`, its transcript, `voice_id: "roundtrip"` → assert 201.
5. **Clone speech:** `POST /v1/audio/speech` with `voice: "roundtrip"` → save to `t2.wav`; transcribe → similarity ≥ 0.8.
6. **Speed report:** `POST /v1/audio/speech` at speeds 0.5, 1.0, 2.0 → report audio duration and transcript similarity for each.
7. **Delete:** `DELETE /v1/audio/voices/roundtrip` → assert `deleted: true`.
8. **Output:** one JSON line per step (`{"step": "…", "ok": true, …}`). Exit code 0 only when all steps pass.

## 10. Risks and open questions

| #  | Risk / question                                                                             | Who settles it                    | When       |
|----|---------------------------------------------------------------------------------------------|-----------------------------------|------------|
| 1  | CUDA TTS unverified at runtime — the CUDA sanity step imports `reverb_tts` but no NVIDIA host has run inference. | Orchestrator at landing           | Task 13    |
| 2  | `speed` quality at extremes (0.25, 4.0). May degrade; if so, clamp to a documented range in a follow-up. | Orchestrator — reports Task 12 results | Task 12–13 |
| 3  | Clone quality after PyAV resample (24 kHz swresample) vs. the library's kaiser-best path.   | Orchestrator — Task 12 step 4     | Task 12    |
| 4  | First-start download (~1.1 GB) blocks first TTS request until the background load finishes. | Coder — 503 with clear reason     | Slice 3    |
| 5  | Two engines contending for GPU memory — TTS serialized by one lock; peak ~2 GB.             | Coder — lock in engine            | Slice 1    |
| 6  | Mic in browser needs HTTPS or `localhost` (`getUserMedia` restriction).                     | Coder — UI message instead of silent failure | Slice 6    |
| 7  | `response_format` default `mp3` requires libsndfile with MP3 support. Both Docker images confirm this (sanity step). | Coder — `encode` helper           | Slice 4    |
| 8  | `pcm` format is raw 24 kHz s16le mono, matching OpenAI's definition. Unusual — document it. | Coder — README                    | Slice 7    |
| 9  | Corrupt `.npz` in the voices dir (from concurrent writes, manual edits, or fs corruption) can raise inside `VoiceStore.info`/`load` → unhandled 500; one bad file can break `GET /v1/audio/voices` entirely. | Coder — skip/quarantine unreadable files in `ids()` and `info()`; document the 500 for direct-access corruption. | Slice 2    |
| 10 | Header naming drift: transcriptions returns `X-Speakeasy-Duration` (`server.py:218`), speech returns `X-Speakeasy-Audio-Duration`. Both name the audio length, but the names differ. | Documented in §4.2 and brief — intentional as of this spec; a future reconciler can rename one. | —          |

Risk 5's "two engines" meant Whisper and TTS sharing the GPU at the time; the
cross-engine TTS lock that later serialised two TTS engines is
`tts-voxcpm2-engine`'s.

## 11. Disagreements between the prose and the code at `4639466`

The delta follows the code for wording; each is a later capability's change,
not a defect in what PR #6 shipped.

1. **`model` on speech** — prose: default `""`, accepted for OpenAI clients;
   code: required (`min_length=1`), 422 when missing, 404 when unlisted
   (`tts-voxcpm2-engine` rev4 §5.1, as the prose's own row notes).
2. **`GET /v1/models`** — prose: lists `reverb-tts` when `tts is not None`;
   code: lists it from `SPEAKEASY_TTS_ENABLED` whatever the load state
   (`test_models_lists_tts_by_configuration`; the prose's
   `test_models_omits_tts_when_none` no longer exists).
3. **`GET /v1/audio/voices` 503 rule and body** — prose: 503 whenever `tts is
   None`; code: 503 only when the voxcpm2 engine is disabled too; the body
   gains `engines` and per-object `engine` (`tts-voxcpm2-engine`).
4. **`POST /v1/audio/voices` form** — prose: `file`, `text`, `language`,
   `voice_id`; code: a required `model` field selects the engine, and the
   locked region also takes `voxcpm2_create_lock` (`tts-voxcpm2-engine`).
5. **`DELETE` body and order** — prose: `{id, object, deleted}`; code: adds
   `engine` and resolves the voxcpm2 store before the Reverb gate
   (`tts-voxcpm2-engine`).
6. **Speech path lock** — prose: the engine's `RLock` only; code: `tts_lock`
   is taken around `synthesize` as well, shared with VoxCPM2
   (`tts-voxcpm2-engine`). The delta's lock requirement is worded around the
   engine's own lock, which is still true.
7. **Tests renamed since** — `test_speech_language_default` →
   `test_speech_language_defaults_to_voice_language`;
   `test_speech_validation_errors` → `test_speech_blank_input_is_400`,
   `test_speech_unknown_voice_lists_known_ids`,
   `test_speech_unsupported_language_400`;
   `test_speech_pydantic_validation` → `test_speech_pydantic_validation_422`;
   `test_speech_with_clone` → `test_speech_with_saved_clone`;
   `test_speech_503_401` → `test_speech_503_when_tts_unavailable` and
   `test_speech_401_without_key`. The delta cites the current names.

## 12. Revision history

- **rev2** (`e78b54c`, "docs(spec): rev2 — fix locking deadlock, missing scenario, corrupt-npz test").
- **citation fix** (`0f12441`, "docs(spec): correct generate-return citation to tts.py:269").
- **UI default fix** (`fe93505`, "fix(ui): open on the default English voice and keep chosen languages") — the §7.3/§7.4 "opens on" clauses.
- **v1.0, landed** (`91dc165`, PR #6) — the spec as validated against `5700710`.
- **amended** (`c20645e`, PR #7) — the race outcomes: a clone deleted mid-request is never a 500 (§4.1 racing a delete, §4.2 deleted-mid-request 400, §4.3 body never reads the file back, §4.4 concurrent deletes, §8.5–8.7 scenarios).
- **cross-reference** (`3ee8369`, "docs(spec): cross-reference streaming speech from the TTS specs", ahead of PR #10) — the `tts-streaming` line under §4.2.
- **superseded row note** (`a6ee470`, "docs(spec): tts-voxcpm2 rev4 — model required and listed, voice length cap, no default engine") — the `model` row of §4.2.
- **backfill** (this change) — moved into `openspec/changes/tts-voice-cloning-ui/`; the prose file is deleted once every spec is converted.
