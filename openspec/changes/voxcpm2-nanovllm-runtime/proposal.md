# Proposal: voxcpm2-nanovllm-runtime

## Why

The VoxCPM2 engine runs on the PyPI `voxcpm` library, whose speed on this host is roughly real
time under load (RTF 1.99–3.96 sustained, spike 006). The nano-vLLM port of the same model,
`nano-vllm-voxcpm` 2.0.5, is faster on the same weights — the spike measured about 1.9–2× under
sustained load and 2.7× on an idle GPU, with a lower memory peak — and the owner has instructed
that it becomes the engine's runtime. The HTTP API does not change.

The prose spec quotes no verbatim owner message for the runtime decision; it reached the project
as the orchestrator's rulings and as the config's directive, which this change follows to the
letter: "The nano-vLLM runtime is the VoxCPM2 engine's runtime by the owner's instruction, not an
open question: one engine with the old one removed, both images run it, ten diffusion steps,
batching a later lane. Whether the default of SPEAKEASY_TTS_VOXCPM_ENABLED flips to false is the
owner's open call." The step count the runtime is loaded with was the owner's words of
2026-11-27, recorded in the archived design of `tts-voxcpm2-engine`: "5 is fine but 10 is clearly
better, 16 is best but not by much."

## What Changes

- The engine's runtime. `VoxCPM2Engine` keeps its name and its public seam; its body becomes the
  nano-vLLM runtime: loaded through `nanovllm_voxcpm.VoxCPM.from_pretrained` with fixed arguments
  (ten diffusion steps, `max_model_len` 8192, `gpu_memory_utilization` 0.08, graphs on), driving
  the runtime's worker-facing generator one chunk at a time, with the seed passed to the runtime
  and the text folded before the runtime sees it.
- The old engine is removed in the same change: the `voxcpm` dependency, the nine lock overrides
  that existed for its metadata, its construction, its seeding, its cuDNN handling, its import
  in both images' sanity steps, the tests that pin its package by name. The removal census, by
  file and line, is `design.md` §7; the names that must have no reference left at the tip are
  listed there.
- The `tts-voxcpm` extra declares the runtime by release (`nano-vllm-voxcpm==2.0.5`) and its two
  git dependencies by full commit hash (`aiter`, the ROCm fork of `flash-attention`); the lock
  is the single pin, `torchcodec` stays excluded, no existing pin moves, no second extra, no
  shim.
- Both images carry the runtime: the rocm image behind its five environment flags, with a C
  compiler and the Triton and inductor caches on the model volume; the cuda image through the
  runtime's own platform. Each image's build-time check imports the runtime, CPU-only.
- Lifecycle behaviour that the runtime makes visible: a stream abandoned mid-generation ends its
  generation before the engine lock is released; a dead worker process tears the engine down
  (`not_loaded`, reload on the next request); the length refusal retries a fixed cap ladder and
  ends in a 400 carrying the runtime's refusal sentence; the disabled 503 names the missing
  runtime; unload stops the runtime's pool before dropping the model.
- The suite fakes the runtime through `sys.modules` and never imports it; the landing measures
  memory, load time, speed and the clone's encoding cost by a fixed method.
- Docs: the READMEs' sentences describing the old engine's behaviour are replaced with the
  runtime's memory and load figures and the install chain as each image carries it.

## Non-goals

- Batching requests through the runtime's async pool (a later lane on the owner's word).
- Running the runtime on an NVIDIA device. Both images install it and each checks its import at
  build time, CPU-only; a CUDA GPU run is a later measurement, on the owner's word.
- Flipping `SPEAKEASY_TTS_VOXCPM_ENABLED`'s boolean default — today `true`; the owner's open call.
- A runtime setting: `tts_voxcpm_runtime` never reaches the config (withdrawn in revision six).
- Latent caching — a later lane if the encoding's share is material.
- `speed` other than 1.0, Whisper, Reverb, the quantiser's treatment of non-finite samples.
- Any change to the stream delivery contract (`tts-streaming`): routes, events, headers, the
  buffer, the lock ownership, the equivalence and the error bodies stay as they are.

## Impact

Landed features whose behaviour it alters: `tts-voxcpm2-engine` (its engine, lifecycle, image
and extra requirements) and, for two mechanism bullets only, `tts-streaming`. It does not touch
`tts-voice-cloning-ui`, `tts-speech-samples` or `transcription-no-default-model`. The prose
`docs/specs/voxcpm2-nanovllm-runtime.md` (v6.0) is deleted by this conversion; from now on this
change is the only home of its contract.

Requirements removed — capability `tts-voxcpm2-engine`:

- `VoxCPM2 constructs the library with fixed loader arguments`
- `VoxCPM2 disables cuDNN only on a HIP build`
- `VoxCPM2 seeds the take under its lock`
- `src never imports voxcpm at module import time`
- `The VoxCPM2 extra changes no existing pin and excludes ten packages`

Requirements modified — capability `tts-voxcpm2-engine`:

- `VoxCPM2 generates one take with fixed library arguments`
- `VoxCPM2 refuses a bad take instead of letting the library retry`
- `VoxCPM2 builds the library's reference arguments from the clone's transcript`
- `VoxCPM2 unload drops the model and releases accelerator memory`
- `Both images install the VoxCPM2 extra and import it in their sanity step`
- `A seed and its generation run as one pair under the TTS lock`
- `VoxCPM2 speech runs the locked protocol`
- `VoxCPM2 starts disabled when its setting is off or the extra is missing`
- `VoxCPM2 503 bodies are fixed per state`
- `No exception text reaches a client body`

Requirements modified — capability `tts-streaming` (the seed no longer reaches
`torch.manual_seed`; the step count is fixed at load, not carried by the library call):

- `A request without stream_format keeps the one-shot response` (its scenario "The ten diffusion
  steps stay ten" only)
- `VoxCPM2 streams chunk by chunk through generate_streaming`

Requirements added — capability `tts-voxcpm2-engine`, fourteen: the runtime's load call, the
threads it runs on, the seed, the whitespace fold, the per-request reference encoding, the cap
ladder, the abandoned stream, the dead worker, one sequence at a time, the runtime never imported
at module import time, the extra's pins, the rocm image's flags and caches, the faked suite and
the landing's measurement method.

What the change removes: the stock `voxcpm` library and everything that existed for it —
`pyproject.toml:109` and nine override entries, the body of `VoxCPM2Engine`
(`src/speakeasy/engines.py:246-412`), the `voxcpm` import in both Dockerfiles' sanity steps
(`Dockerfile.cuda:52`, `Dockerfile.rocm:169`), the sixteen engine tests, five engine-level tests
in `tests/test_tts_streaming.py`, the `voxcpm` pins in `tests/test_lock_default.py` and
`tests/test_images.py`, one `sys.modules` line in `tests/test_voxcpm2_api.py`, and the READMEs'
sentences about the old engine. The full census with every line is `design.md` §7. The way back,
if a ROCm release breaks the runtime, is the previous release's image tag.

Cost added: the load is slower than the stock engine's — 22–24 s warm, 65–108 s cold or
contended, against 14–33 s — paid on the first request after startup and after every idle
unload, behind the same 503 the lazy load always answered. The prose records no owner
acceptance of the longer cold load; the design names it an open point. The cuda image's build
with the runtime is unproven until the image slice builds it; an NVIDIA run is out of scope.
