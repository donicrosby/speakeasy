# VoxCPM2 as a second TTS engine — proposal

## Why

The owner wanted a clearer voice beside Reverb: "the VoxCPM2 voice is much
clearer and has more depth than the Reverb voice" (D1, 2026-11-27). VoxCPM2
brings 48 kHz output, 30 languages with no language tag, a voice designed from a
written description, style hints on a clone, and transcript-assisted cloning.
Its cost is roughly real time per request and 5 to 8 GB of GPU memory while
loaded, so it goes in as a second, opt-in engine selected per request — not as
a replacement of Reverb.

With two engines behind one route, a request has to say which one it wants.
The owner settled it: "I want you also return 404 if model isn't listed. There
should be no default model." That ruling (rev4) made `model` required and
listed, capped `voice` at 64 characters, and moved the model listing to
configuration.

## What Changes

- A second TTS engine, `voxcpm2`, behind the same `POST /v1/audio/speech` and
  the three `/v1/audio/voices` routes, selected by the required `model` field
  (`reverb-tts` | `voxcpm2`). There is no default engine; an unlisted model is
  404 and a missing or empty one is 422, both before any engine state is read.
- The engine's own behaviour: fixed library arguments (ten diffusion steps,
  `max_len=4096`, no normalisation, no denoise, `retry_badcase=False`), the
  bad-take rule surfaced as a 503, seeding under the lock, 48 kHz encoding,
  `design`/`style`/`cfg` as VoxCPM2-only fields.
- Its lifecycle: lazy load on the first request that names it (single flight),
  one shared TTS lock across both engines, idle unload after ten minutes by
  default, a per-state re-check under the lock, and a fixed 503 body per state.
- A VoxCPM2 clone store (`<voices_dir>/voxcpm2/<id>.wav` + `.json`), clone
  create that stores the reference and never runs the model, clone ids unique
  across both engines, and a delete that resolves the VoxCPM2 store first and
  otherwise keeps Reverb's gate.
- The voice listing answers when either engine is enabled, names an `engine`
  on every object, and keeps Reverb's `languages` and 503 strings.
- `GET /v1/models` lists TTS engine ids by configuration; `GET /health/ready`
  reports the `voxcpm2` state.
- The page gains an engine selector on both panels, the `cfg`/`design`/`style`
  controls, engine-filtered voices, and a hold-and-resend path that polls
  readiness every 5 s while the engine loads. The CSP does not change.
- The `tts-voxcpm` extra in both images (`Dockerfile.cuda`, `Dockerfile.rocm`),
  with ten supply-chain exclusions and no pin moved.
- Docs and the round-trip script: the config rows, the 48 kHz `pcm` note, the
  restart-to-recover note, `--engine` and `--cfg` on `scripts/tts_roundtrip.py`.

Superseded by the rev4 ruling within the same lane: the earlier in-flight
ruling MF-22's `disabled` 503 for speech and clone-create. A disabled engine is
now unlisted and answers 404. The change removes no file and no setting.

## Non-Goals

- Audio streaming (chunked transfer, Server-Sent Events) — the capability
  `tts-streaming` later landed it.
- SSML markup; Opus or OGG output.
- Playback-rate control for this engine — `speed` other than 1.0 is refused.
- `torch.compile` (`optimize=False` always).
- Voice training, fine-tuning or LoRA loading.
- User accounts, per-client API keys or multi-tenancy beyond the single bearer
  token.
- UI frameworks, a build step, a bundler; Gradio.
- Audio loudness normalisation — the owner wants to hear it first.
- CUDA runtime verification — the ROCm host covers it; the CUDA image imports
  the engine only.
- Any change to Reverb's contract (the capability `tts-voice-cloning-ui`), to
  the transcription endpoints, or to the Reverb clone files on disk (`.npz`).
- Deploying to the owner's stack — a separate go.

## Impact

- **Landed:** on `main`. The spec names no PR; the repository history shows the
  lane as the squash commit `301cf43`, "feat(tts): VoxCPM2 as a second TTS
  engine; model is required and listed" (#8), on top of the `c20645e` it was
  validated against.
- **Landed prose specs whose behaviour it alters:** `docs/specs/tts-voice-cloning-ui.md`
  (the capability `tts-voice-cloning-ui`) — this change extends it and
  supersedes one row, the `model` row of its §4.2 speech request table: `model`
  is now required with no default, and a listed engine is answered by its 503s
  rather than appearing only once loaded. The Reverb spec carries one
  supersession note on that row. `docs/specs/tts-streaming.md` (the capability
  `tts-streaming`) names this engine as one of its two delivery targets; this
  change adds no streaming.
- **Requirements removed or modified:** none. The store held no main spec for
  this capability; the delta is ADDED only. The capability
  `tts-voxcpm2-engine` is created by this change.
- **Both images** carry the engine; the CUDA image's sanity step imports it
  without an NVIDIA GPU, a risk the design names.
- **Cost added:** the first request after startup or after an idle period pays
  the load (15.29 s warm, minutes cold) behind a 503; the owner accepted it in
  D3.
