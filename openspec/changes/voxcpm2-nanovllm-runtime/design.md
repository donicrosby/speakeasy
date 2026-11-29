# Design: voxcpm2-nanovllm-runtime

The contract — every requirement and every scenario — lives in
`specs/tts-voxcpm2-engine/spec.md` and `specs/tts-streaming/spec.md` of this change and
nowhere else. This file is the narrative behind it: the goals, the owner's decisions, the
ruling index, the facts with their sources, the measurements and their method, the removal
census, the lifecycle, the failure modes, the install chain, the licences, the security
surface, the risks, the disagreements found at the conversion and the revision history. The
codes (N3–N39, D2, V1–V59, U1–U9, S2–S14, c1–c3) are the ones the prose spec was written
with; they name paragraphs of this narrative and appear in no requirement.

Moved from `docs/specs/voxcpm2-nanovllm-runtime.md`, spec v6.0 (revision six), read whole at
the worktree tip (`fix/voxcpm2-nanovllm-rev4` with the store merged, `b551500`). The prose's
facts were read at speakeasy `main` `4639466` and at the release 2.0.5 checkout
`/opt/data/workspace/spike-006-scratch/src/nanovllm-voxcpm-2.0.5/`; where this record re-read
the code at the tip and the line differs, the current line is given beside the prose's. The
prose's acceptance scenarios (§16) are the delta's scenarios and are not repeated here; the
index in §17 maps each code to its requirement.

## 1. Goals and non-goals

### Goals

The VoxCPM2 engine loads through the `nano-vllm-voxcpm` library. It is faster (the spike
measured about 1.9–2× on this host under sustained load, 2.7× on an idle GPU) and uses the same
weights. The HTTP API does not change. One engine: the old one is removed by this change, both
images carry the runtime, ten diffusion steps, no batching yet.

### Non-goals

- Batching requests through the async pool (a later lane on the owner's word).
- Running the runtime on an NVIDIA device. Both images install it, and each image's
  build-time check imports it, CPU-only; nothing in this lane builds it for, or runs it on, a
  CUDA GPU, and nothing has yet.
- Flipping `SPEAKEASY_TTS_VOXCPM_ENABLED`'s boolean default (today `true`) — the engine is
  enabled where the `tts-voxcpm` extra is installed. Flipping the boolean is the owner's open
  call.
- Changing `speed`, Whisper, Reverb, the quantiser's treatment of non-finite samples.
- Latent caching — a later lane if the encoding's share is material.
- A runtime setting. `tts_voxcpm_runtime` never reaches the config: it is not on `main` and
  must not arrive (withdrawn in v6.0 with the scenarios S1, S2a and S10).

## 2. Owner's decisions

The prose spec quotes no verbatim message from the owner: the runtime decision reached it as
the orchestrator's rulings (§3) and, in this repository, as the project config's directive,
which the change contradicts at its peril: "The nano-vLLM runtime is the VoxCPM2 engine's
runtime by the owner's instruction, not an open question: one engine with the old one removed,
both images run it, ten diffusion steps, batching a later lane. Whether the default of
SPEAKEASY_TTS_VOXCPM_ENABLED flips to false is the owner's open call."

Two decisions the engine already runs under were the owner's verbatim words, recorded in the
archived design of `tts-voxcpm2-engine` (message of 2026-11-27):

- D2, the diffusion steps — "5 is fine but 10 is clearly better, 16 is best but not by much".
  The runtime is loaded with ten (the requirement "VoxCPM2 loads the nano-vLLM runtime with
  fixed arguments"); the count is not made configurable.
- D3, loading — "Load on first request, unload after 10 min idle: frees the memory between
  uses, and the next request after idle pays the reload". Lazy load and idle unload are kept as
  they are (N7).

Revision six's correction: both images carry the runtime — "the cuda image installs it through
the runtime's own platform and its build-time check imports it, which is the owner's answer to
the ruling that was provisional" (the ruling N12's stale item, §3).

One ruling came after the conversion, on the error bodies (2026-11-29): "I wouldn't have the
503 say anything about the backend if this is hosted somewhere public you just gave out what server
is running the inference which is bad." Every 503 body in this change names the model and its state
and nothing else (N42); the detail goes to the server log. His follow-up, the same day, on a
disabled engine: "one nit if voxcmp2 is disabled it shouldn't be in the model list and as such
would return a 404 when trying to use it." (N43).

**The cost of the wait this design adds.** The first request after startup or after an idle
period still answers 503 and pays the load, as D3 accepted. The load itself is slower than the
stock engine's: nano 22–24 s warm and 65–108 s cold or contended, against stock 14–33 s (V39);
53.6–55.6 s on a loaded host with warm compile caches (V56). The spec records no owner
acceptance of the longer cold load; it is named in §14 as an open point, not a settled one.

## 3. Ruling index

The orchestrator's rulings as the prose restates them, each with the requirement or the
paragraph of this narrative that carries it. A ruling whose check is a landing measurement
points at the measurement requirement.

| # | Ruling (as the prose states it) | Where it lives |
|---|---|---|
| N39 | Removal: the old engine's code is deleted; one engine; the way back is the previous release's image tag | the five REMOVED requirements; the census in §7 |
| N3 | No fallback: runtime missing or failing to load → the engine is unavailable and the API says why | "VoxCPM2 starts disabled when its setting is off or the extra is missing", "VoxCPM2 503 bodies are fixed per state", "A failed load sets the error state and nothing auto-retries" (untouched) |
| N4 | 10 diffusion steps; cfg 2.0; bad-take rule unchanged | "VoxCPM2 loads the nano-vLLM runtime with fixed arguments", "VoxCPM2 generates one take with fixed library arguments", "VoxCPM2 refuses a bad take instead of letting the library retry" |
| N5 | Stream contract unchanged: both routes consume one generation, at most one 16-bit step apart | tts-streaming's two MODIFIED requirements (mechanism bullets only); "VoxCPM2 generates one take with fixed library arguments" |
| N6 | One engine lock across a generation; the global TTS lock stays; batching out of scope | "One TTS lock serialises inference across both engines" (untouched), "VoxCPM2 generates one sequence at a time" |
| N7 | Lazy load, idle unload; unload releases device memory and leaves no process behind | "VoxCPM2 loads lazily…" (untouched), "VoxCPM2 unload drops the model and releases accelerator memory", the measurement requirement's unload scenario |
| N8 | Whitespace fold before the runtime sees the text | "VoxCPM2 folds whitespace before the runtime sees the text" |
| N9 | Supply chain: git pins by full commit hash; torch, triton, transformers, torchaudio, soundfile unchanged | "The tts-voxcpm extra declares the runtime by release and its two git dependencies by commit" |
| N10 | Graph capture on (`enforce_eager` `False`) | "VoxCPM2 loads the nano-vLLM runtime with fixed arguments" and its scenario "Graph capture stays on" |
| N11 | Tests fake through `sys.modules`; no test imports the runtime | "The suite fakes the runtime and never imports it" (the ruling's "or torch" is a disagreement, §15) |
| N12 | Out of scope: batching, the cuda image getting the runtime, flipping the default, speed, Whisper, Reverb, the quantiser | §1 non-goals; its "cuda image" item is stale since v6.0 — both images carry the runtime |
| N14 | Runtime pinned to release 2.0.5 (`38a8c11b…`); module paths rooted at the package name | "The tts-voxcpm extra declares…", "VoxCPM2 loads the nano-vLLM runtime with fixed arguments" |
| N16 | No shim module: the fork installs `flash_attn` directly | the scenario "No shim and no second way to install" |
| N17 | The dependency is an extra; the lock is the single pin; `torchcodec` stays out; no `uv pip --no-deps` | "The tts-voxcpm extra declares…" |
| N18 | An abandoned stream ends its generation before the lock is released | "An abandoned stream ends its generation before the engine lock is released" |
| N19 | The reason a request sees names what is wrong: absent → `disabled`, load failure → `error` | "VoxCPM2 starts disabled…", "VoxCPM2 503 bodies are fixed per state" |
| N20 | Triton and inductor caches on the model volume | "The rocm image builds the runtime behind its flags with a compiler and caches on the model volume" |
| N21 | No latent cache in this lane | "VoxCPM2 encodes the clone's reference on every request and caches no latents" |
| N42 | An error body names the model and its state and nothing else about the backend; the detail goes to the server log (the owner, 2026-11-29; scopes N3's and N19's "says why" to the state word) | "VoxCPM2 503 bodies are fixed per state"; "No exception text reaches a client body" |
| N43 | A disabled engine is unlisted, so a request naming it is the unknown-model 404; no disabled 503 exists (the owner, 2026-11-29; N3's "the API says why" is the log's, N19's `disabled` is a state word in readiness alone) | "VoxCPM2 starts disabled when its setting is off or the extra is missing", "GET /v1/models lists TTS engine ids by configuration", "VoxCPM2 503 bodies are fixed per state" |

## 4. Verified facts

Every fact is cited at an exact file and line in the release 2.0.5 checkout at
`/opt/data/workspace/spike-006-scratch/src/nanovllm-voxcpm-2.0.5/` or in speakeasy `main`
`4639466` (the worktree's `src/`, `tests/` and Dockerfiles are the same files). Module paths are
rooted at the package name.

### VERIFIED — nano-vllm-voxcpm `v2.0.5` (`38a8c11bc851d06e09234f2d0176ea51a4211d39`)

- **V1 — `VoxCPM.from_pretrained` returns sync or async pool.** `nanovllm_voxcpm/llm.py:54-58` —
  calls `asyncio.get_running_loop()`; if it raises `RuntimeError` (no running loop), returns a
  `SyncVoxCPM2ServerPool`; otherwise returns an `AsyncVoxCPM2ServerPool`.
- **V2 — Constructor arguments.** `nanovllm_voxcpm/llm.py:19-30` — `(model, inference_timesteps,
  max_num_batched_tokens, max_num_seqs, max_model_len, gpu_memory_utilization, enforce_eager,
  devices, lora_config)`. All forwarded to the server pool constructor.
- **V3 — Sync wrapper owns one asyncio loop.** `nanovllm_voxcpm/models/voxcpm2/server.py:671-672`
  — `SyncVoxCPM2ServerPool.__init__` creates `self.loop = asyncio.new_event_loop()`,
  instantiates the async pool inside it, and waits for ready.
- **V4 — Sync `generate` is a synchronous generator.** `…/voxcpm2/server.py:709-738` — `generate()`
  creates the async generator, then `yield self.loop.run_until_complete(async_gen.__anext__())`
  in a loop until `StopAsyncIteration`. Has no `finally` — the async generator is never closed
  if the consumer abandons the iteration.
- **V5 — Sync pool stop.** `…/voxcpm2/server.py:675-678` — `stop()` calls
  `run_until_complete(self.server_pool.stop())`, then `self.loop.close()`, then sets
  `self.loop = None`.
- **V6 — Async pool spawns one worker process per device.** `…/voxcpm2/server.py:267-306` —
  `AsyncVoxCPM2Server.__init__` spawns `main_loop` in a daemon `mp.Process` (PID visible to the
  OS), creates an async task for message receipt, and starts a daemon bridge thread.
- **V7 — Worker process lifecycle.** `…/voxcpm2/server.py:198-264` — `main_loop` constructs
  `VoxCPM2ServerImpl`, sends `init_ok`, then polls `queue_in` in a loop, stepping the engine
  until no sequences remain. It ends when it receives a `stop` command.
- **V8 — Engine step loop.** `…/voxcpm2/server.py:249-264` — after processing commands, the
  worker calls `srv.step()` in a loop while `not srv.is_finished()`, yielding each sequence's
  latest waveform through `queue_out`. A `None` on the stream marks the end of one sequence.
- **V9 — `VoxCPM2ServerImpl` config arguments.** `…/voxcpm2/server.py:64-91` — `(model_path,
  inference_timesteps, max_num_batched_tokens, max_num_seqs, max_model_len, gpu_memory_utilization,
  enforce_eager, devices, lora_config)`. Creates `VoxCPM2Engine` through `Config`.
- **V10 — `get_model_info` carries `sample_rate`.** `…/voxcpm2/server.py:100-109` — `sample_rate`
  = `int(self.output_sample_rate)`, which is 48,000 for VoxCPM2.
- **V11 — `encode_latents` signature.** `…/voxcpm2/server.py:111-120` — `(wav: bytes,
  wav_format: str) -> bytes`. Loads with `librosa.load(io.BytesIO(wav), sr=self.encoder_sample_rate,
  mono=False)`, converts to torch, takes mean across channels, calls `self.llm.encode_latents(wav_tensor)`,
  returns `latents.tobytes()`.
- **V12 — `encode_latents` pads on the left.** `…/voxcpm2/engine.py:211-217` —
  `torch.nn.functional.pad(wav, (remained, 0))` pads *before* the signal (left side). This is
  the opposite of the stock library, which pads on the right (spike record). The difference is
  at most one patch of shifted silence; the spike found no audible difference and both clone
  outputs were judged intelligible.
- **V13 — Reference audio format.** `…/voxcpm2/server.py:112` —
  `librosa.load(io.BytesIO(wav), sr=self.encoder_sample_rate, mono=False)`. Accepts any format
  librosa can decode (WAV, MP3, FLAC, etc.) at any sample rate; resamples to
  `self.encoder_sample_rate` (16,000 Hz for VoxCPM2).
- **V14 — `add_request` signature.** `…/voxcpm2/server.py:122-153` — `(seq_id, target_text,
  prompt_latents, prompt_text, max_generate_length, temperature, cfg_value, ref_audio_latents,
  lora_name, seed)`. Two modes: with `prompt_latents` (continuation mode: both `prompt_latents`
  + `prompt_text` required) and without (plain or reference-only). `ref_audio_latents` is
  optional in both modes. `seed: int | None`.
- **V15 — Worker-facing `generate` async generator.** `…/voxcpm2/server.py:449-499` —
  `generate(target_text, prompt_latents, prompt_text, max_generate_length, temperature, cfg_value,
  ref_audio_latents, lora_name, seed) -> AsyncGenerator[Waveform, None]`. Each `Waveform` is
  `NDArray[np.float32]` and carries one chunk of the decoded audio. Submits the `add_request`,
  yields chunks from a stream queue, then in `finally` (491-499): releases the death handle,
  pops the stream table entry, and submits `cancel` unless the stream ended normally.
- **V16 — Tokenizer.** `…/voxcpm2/engine.py:41` —
  `self.tokenizer = mask_multichar_chinese_tokens(LlamaTokenizerFast.from_pretrained(config.model))`.
  The wrapper `mask_multichar_chinese_tokens` (`…/voxcpm2/utils.py:6-37`) decomposes
  multi-character Chinese tokens in `tokenize` into single characters before
  `convert_tokens_to_ids`. The stock library carries the same wrapper with identical logic; the
  docstring is the only difference (spike `scripts/tok_parity.py:16-17`).
- **V17 — Special tokens.** `…/voxcpm2/engine.py:35-37` — `audio_start_token = 101`,
  `ref_audio_start_token = 103`, `ref_audio_end_token = 104`. These are the VoxCPM2 special
  tokens. The spike's token parity test (`scripts/tok_parity.py:1-52`) confirms identical token
  sequences for plain, design-prefixed, style, German and Chinese text on both libraries.
- **V17a — Stock library constants.** The stock library (voxcpm 2.0.3, installed in the rocm
  image) defines the same special tokens at `voxcpm/model/voxcpm2.py:183-186`. VERIFIED — read
  from the installed library in `speakeasy-check:land-rocm`.
- **V17b — Token counts at the 4,096-character API cap.** Measured with the runtime's own
  tokenizer built as its engine builds it (`…/voxcpm2/engine.py:41`), on text repeated to the cap
  and flattened the way the server flattens it. Instrument: `scripts/nv_token_count.py`,
  2026-11-28; reproduced and saved as `out/nv-token-count.txt`.
  - English: 863 tokens (0.21 tokens/char); German: 1,594 (0.39); Chinese: 4,097 (1.00);
    Japanese: 4,445 (1.09).
  - A clone adds its transcript's tokens, three special tokens (101, 103, 104), and about 6.25
    tokens per second of reference audio (50 for eight seconds; `engine.py:143-155`). Scripts
    not counted: all scripts other than English, German, Chinese, Japanese. The one measured
    clone-additive figure: Japanese prompt at cap plus a ~110-char transcript = 4,470 tokens
    (carried in the same output, not used by the spec).
- **V18 — Token sequence for plain speech.** `…/voxcpm2/engine.py:137` —
  `text_tokens = self.tokenizer(prompt_text + target_text) + [self.audio_start_token]`. No
  whitespace normalisation is applied before tokenising.
- **V19 — `add_request` builds Sequence with seed.** `…/voxcpm2/engine.py:190-208` —
  `VoxCPM2SeqPayload` carries `seed` as a field; the engine's `preprocess_seq` passes it through
  to `VoxCPM2Payload` on every step.
- **V19a — Seed reaches the sampler.** The seed passes through `VoxCPM2SeqPayload.seed` →
  `VoxCPM2Payload.seed` → the model runner's sampler. The exact line inside the runner that
  reads `seed` was not traced. **UNVERIFIED — settled by:** the landing generates two takes with
  the same seed and asserts byte-identical audio (the scenario "Two takes with one seed are
  identical").
- **V20 — `add_request` handles reference audio.** `…/voxcpm2/engine.py:143-162` — when
  `ref_audio_latents` is not `None`: pads the audio with one zero patch on each side, prepends
  `[ref_audio_start_token, ...zeros..., ref_audio_end_token]` to text tokens, sets feat masks to
  `True` for the audio patches.
- **V21 — `add_request` handles prompt (continuation).** `…/voxcpm2/engine.py:164-172` — when
  `prompt_latents` is not `None`: appends the prompt latents and zero text tokens after the
  (possibly ref-audio-padded) main sequence.
- **V22 — `add_request` validates length against `max_model_len`.** `…/voxcpm2/engine.py:174-186`
  — raises `ValueError` if `prompt_len > max_model_len` (`engine.py:176-178`, the prompt-alone
  check) or `prompt_len + max_generate_length > max_model_len` (`engine.py:180-186`, the
  prompt-plus-cap check). Both fire before `add_sequence` — nothing has been generated. The
  worker returns every exception as text (`server.py:230-231` — `traceback.format_exc()`), so
  the `ValueError` survives only as text inside that `RuntimeError`; the caller is raised
  `RuntimeError` whose text carries it (`server.py:365`). The two sentences the engine matches by
  substring containment: "Prompt is too long for max_model_len" (`engine.py:178`) and "Request
  may exceed max_model_len" (`engine.py:182-185`). Both checks are reachable through the API:
  with a clone, the transcript has no length limit at the API (`src/speakeasy/server.py:1375` —
  `text: str | None = Form(default=None)` with no `max_length`) and the runtime counts the
  reference's tokens twice in that mode (the same latents go in as both `ref_audio_latents` and
  `prompt_latents`; `engine.py:143-172` prepends one token per ref patch and appends one per
  prompt patch). A long enough transcript exhausts the ladder to a 400; a longer one trips the
  prompt-alone check. Both end in 400, state `ready`. On the same request the stock path raises
  `ValueError("KV cache is full")` from its own cache (`voxcpm/modules/minicpm4/cache.py:34-36`,
  read from the 2.0.3 wheel) after minutes of compute — a 500.
- **V23 — Worker processes from `LLMEngineBase`.** `nanovllm_voxcpm/engine/llm_engine.py:116-125`
  — for `tensor_parallel_size > 1`, spawns additional worker processes via
  `mp.get_context("spawn")`. For `tensor_parallel_size = 1` (this deployment), no additional
  process is spawned; only the single model runner runs in-process.
- **V24 — `exit()` registered through `atexit`.** `nanovllm_voxcpm/engine/llm_engine.py:130` —
  `atexit.register(self.exit)`. The `exit` method at lines 132-136 calls
  `model_runner.call("exit")`, deletes the runner, and joins all spawned processes. It runs
  automatically when the worker process exits (the pool's `stop` queues a `stop` command; the
  worker's `main_loop` returns; the process's `atexit` hooks fire).
- **V25 — Model directory resolution.** `nanovllm_voxcpm/llm.py:31-39` — if `model` contains `~`,
  expands it and checks the path; otherwise checks whether the path exists as a directory, and
  if not calls `snapshot_download(repo_id=model)` (HuggingFace Hub download). The same
  resolution as the stock library.
- **V25a — `WorkerDiedError`.** `nanovllm_voxcpm/utils/worker_link.py:55` — a `RuntimeError`
  subclass raised at `:184` when the worker process exits unexpectedly. The message starts with
  "worker process died unexpectedly (exitcode=...)". The pool's `wait_for_ready` raises it on a
  dead worker before init (`server.py:397` → `:538` → `:673`); in-flight futures bound to the
  link receive it through `bind` (`worker_link.py:223`).
- **V25b — Worker error transport.** `…/voxcpm2/server.py:230-231` — the worker's `method_call`
  wraps every method invocation in `try: … except Exception: return {"type": "error", …,
  "error": traceback.format_exc()}`. The caller at `server.py:365` raises `RuntimeError(res["error"])`
  (init errors at `:352` use the same path). Every exception the worker raises reaches the
  caller as a `RuntimeError` whose text is the worker-side traceback. No Python type from the
  worker survives across the process boundary.
- **V26 — `aiter` LICENSE.** `src/aiter/LICENSE:1-21` — MIT License, Copyright © Advanced Micro
  Devices, Inc.
- **V27 — `nanovllm-voxcpm` LICENSE.** `src/nanovllm-voxcpm/LICENSE:1-47` — Two components:
  Nano-vLLM-VoxCPM MIT (Copyright 2025 Guoyang Zeng) and Nano-vLLM MIT (Copyright 2025 Xingkai Yu).
- **V28 — `flash-attention` LICENSE.** `src/flash-attention/LICENSE:1-29` — BSD 3-Clause License,
  Copyright 2022 the respective contributors.
- **The fork installs the import package `flash_attn`.** `src/flash-attention/setup.py:56` —
  `PACKAGE_NAME = "flash_attn"`. The runtime imports that name at `nanovllm_voxcpm/llm.py:10` —
  no shim is needed, and a shim re-exporting from `flash_attn_2` would raise `ImportError`.

### VERIFIED — spike 006 findings (`/opt/data/workspace/spike-006-scratch/`)

- **V29 — Install chain.** `scripts/install.sh:1-66` — `aiter` installed in Triton-only mode
  (`AITER_TRITON_ONLY=1`, `AITER_USE_SYSTEM_TRITON=1`); `flash-attention` from source fork
  (`SCRATCH/src/flash-attention`) with `--no-build-isolation` and the Triton-AMD flags;
  `nano-vllm-voxcpm` from PyPI with `--no-deps`; small pure-Python deps installed after. All
  with `--no-deps` so no resolver replaces the ROCm torch. **This was the spike's way of
  surviving without a lock entry; §11 replaces `--no-deps` with a lock-resolved extra.**
- **V30 — Flash-attention install.** `scripts/install-fa.sh:1-59` —
  `FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE`, `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`,
  `FLASH_ATTENTION_USE_SYSTEM_AITER=TRUE`, `AITER_TRITON_ONLY=1` at install time. Build
  requirements (`setuptools>=75`, `wheel`, `packaging`, `psutil`, `ninja`) installed first; then
  `--no-deps --no-build-isolation`.
- **V31 — Environment flags.** Five flags are set in the image. Two are read at import time and
  are load-bearing: `AITER_TRITON_ONLY=1` — import-read at `aiter/__init__.py:64`; without it,
  `import aiter` paths through `aiter/jit/core.py` and dies with "ROCm version file not found"
  (`out/import-test-fa.log`); `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` — import-read at
  `flash_attn/flash_attn_interface.py:12`; routes attention to aiter's Triton kernels instead of
  the compiled CUDA extension. `AITER_USE_SYSTEM_TRITON=1` is import-read only in the
  `aiter/ops/triton/gluon/__init__.py:15` old-triton warning branch. Two are read only by
  `setup.py` at build time: `FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE` (`setup.py:65`) and
  `FLASH_ATTENTION_USE_SYSTEM_AITER=TRUE` (`setup.py:66`).
- **V33 — `torchcodec` excluded.** The runtime declares `torchcodec` as a dependency (with no
  ROCm build). The project's existing `pyproject.toml` `override-dependencies` removes it with
  `"torchcodec; sys_platform == 'never'"`. The runtime's engine uses `librosa.load` at
  `…/voxcpm2/server.py:112` and does not import `torchcodec`.
- **V34 — Tokeniser parity.** `scripts/tok_parity.py:1-52` — plain, design-prefixed, style,
  German, and Chinese text tokenise identically on both libraries. The only difference is
  whitespace: the stock library folds newlines and repeated spaces before tokenising
  (`voxcpm/core.py:241-242`, VERIFIED — read from the installed library in the rocm image); nano
  does not. A three-paragraph line with newlines and double spaces becomes 18 tokens on nano, 13
  on stock. Hence the fold the engine applies before handing text to the runtime (N8).
- **V35 — Attention kernel correctness.** `scripts/attn_parity.py` and `out/attn_parity.json` —
  16 of 18 shapes pass (error within 2× torch's own SDPA error). Every bfloat16 shape passes.
  The two fails are float32 paged decode at context 1024 and 4096, which this engine does not
  use.
- **V36 — Determinism.** Spike record, "Correctness" — same seed, identical samples, every take
  tested.
- **V37 — Speed.** Spike record, "Speed" — RTF 0.36 idle (2.7× stock), 1.19–1.46 sustained load
  (1.6–2.3× stock). Bracketed A/B with stock runs before and after agreeing with themselves.
  Source: `ref/nds/README.md` and `out/ab-*.json`.
- **V38 — Memory.** Spike record, "Memory" — nano graphs: +9.5 GiB across load, peak 9.7 GiB
  above baseline, flat during run. nano eager: +9.4 GiB, peak 11.6 GiB. Stock: +7.1 GiB, peak
  11.5–12.1 GiB.
- **V39 — Load time.** Spike record, "Other numbers" — nano 22–85 s (22–24 s warm, 65–108 s
  cold/contended), stock 14–33 s.
- **V40 — `gpu_memory_utilization` 0.08.** Spike record, "What it takes to install" — torch
  reports the APU's shared memory as device memory (124 GiB reported), so 0.9 would size the KV
  cache to about 110 GB. 0.08 sizes it to roughly 10 GB.
- **V40a — Freeze diff.** The spike's freeze diff after installing the three packages
  (`out/freeze-after-fa.txt`) added `xxhash` and the build requirements `wheel` and `ninja` as
  new packages. `einops` and `tqdm` were already installed.

### VERIFIED — speakeasy `main` `4639466` (the engine that is removed, read as the baseline)

- **V41 — Old engine (baseline).** `src/speakeasy/engines.py:246-278` — `VoxCPM2Engine.__init__`
  loaded `voxcpm` lazily (line 262), imported `torch` (261), disabled cuDNN on HIP (264-267),
  constructed `VoxCPM.from_pretrained(model, load_denoiser=False, optimize=False, device=...)`
  (270-275), read `sample_rate` from `tts_model` (277). Kept as the measurement that justified
  the change; deleted by it.
- **V42 — `generate_streaming`.** `engines.py:320-348` — holds `self._lock`, seeds through
  `torch.manual_seed` if a seed is given (340-341), calls `self._model.generate_streaming(**call)`
  (343), wraps each chunk with `np.asarray(chunk, dtype=np.float32)`, counts samples, checks
  bad-take after the stream is exhausted.
- **V43 — `_take_call`.** `engines.py:369-400` — builds the library arguments: `text`,
  `cfg_value`, `inference_timesteps=10`, `min_len=2`, `max_len=4096`, `normalize=False`,
  `denoise=False`, `retry_badcase=False`. Reference mode: `reference_wav_path` only. Continuation
  mode: `prompt_wav_path` + `prompt_text` + `reference_wav_path`.
- **V44 — `_flatten_text`.** `engines.py:241-243` — `re.sub(r"\s+", " ", text.replace("\n", " "))`.
  Applied before the library sees the text.
- **V45 — Bad-take rule.** `engines.py:257-258, 402-406` — `PATCH_SECONDS = 0.16`,
  `BAD_TAKE_RATIO = 6.0`. Raises `BadTake` when `patches >= 6.0 * tokens`. Today the count
  folds whitespace (`_flatten_text` at `engines.py:347`) while the text handed to the stock
  library is not folded by speakeasy; under the nano runtime both are the same folded string.
- **V46 — Unload.** `engines.py:408-411` — `self._model = None`, `torch.cuda.empty_cache()`,
  `gc.collect()`.
- **V47 — Lifecycle.** `server.py:112-119` — `tts_lock` (`threading.Lock()`),
  `voxcpm2_state_lock`, `voxcpm2_create_lock`, `voxcpm2`, `voxcpm2_state`, `voxcpm2_error`,
  `voxcpm2_last_used`.
- **V48 — Single-flight load trigger.** `server.py:300-317` — `_ensure_voxcpm2_loading()` holds
  `voxcpm2_state_lock` for the `not_loaded`→`loading` check-and-set; spawns daemon loader thread
  (`voxcpm2-load`, line 312); returns 503. Never takes `tts_lock`.
- **V49 — Loader thread.** `server.py:320-341` — `_load_voxcpm2()` imports nothing itself today
  (the engine's `__init__` imports `voxcpm`/`torch` inside its body); acquires `tts_lock` for
  construction; sets `voxcpm2_last_used = time.monotonic()` at ready transition under the lock;
  sets state to `error` on failure with `voxcpm2_error = f"voxcpm2 failed to load: {e}"`.
- **V49a — Old startup availability check.** `server.py:279-289` — `start_voxcpm2` imports
  `torch` and `voxcpm` as an availability check; the `ImportError` path logs `"voxcpm2 disabled:
  %s is not installed (uv sync --extra cpu --extra tts-voxcpm)"` with `e.name` (lines 284-288) and
  sets `disabled`. The check is replaced: it imports the runtime's module (`nanovllm_voxcpm`) and
  sets the state to `disabled` on `ImportError`.
- **V50 — Idle unload.** `server.py:344-375` — `_voxcpm2_unload_tick()` acquires `tts_lock` with
  `blocking=False`; checks state is `ready` first (364); checks idle time; calls `engine.unload()`
  (372), sets state to `not_loaded`.
- **V51 — Speech path.** `server.py:948-981` at the tip (the prose cites 926-964) —
  `_speech_voxcpm2` calls `_voxcpm2_prepare` for validation; acquires `tts_lock`; re-checks engine
  state under lock (`_voxcpm2_under_lock`, 1057-1069); calls `engine.synthesize`; maps
  `BadTake`→503 (971-972), `FileNotFoundError`→400 (973-974), anything else→500 (979-981); bumps
  `voxcpm2_last_used` under the lock.
- **V52 — Clone create for VoxCPM2.** `server.py:1468-1530` at the tip (the prose cites
  1449-1519) — decodes reference at `VOXCPM2_REFERENCE_RATE = 16000` (1468); `store.save(voice_id,
  samples, 16000, …)` (1522-1524) writes 16 kHz mono `PCM_16` WAV through the store
  (`src/speakeasy/voices.py`) plus the JSON sidecar, under `<voices_dir>/voxcpm2/<voice_id>.wav`.
- **V53 — Config settings.** `src/speakeasy/config.py:44-46` — `tts_voxcpm_model: str =
  "openbmb/VoxCPM2"`, `tts_voxcpm_idle_seconds: int = 600` (and `tts_voxcpm_enabled`).
- **V54 — `torchcodec` override.** `pyproject.toml:131` `[tool.uv]` `override-dependencies`
  includes `"torchcodec; sys_platform == 'never'"`. The same mechanism keeps `torchcodec` out of
  the nano runtime's dependency resolution.
- **V60 — The 503 bodies today.** `server.py:224-235` — `VOXCPM2_503_REASONS`: `disabled` →
  `"voxcpm2 is disabled; set SPEAKEASY_TTS_VOXCPM_ENABLED=true to enable it"`; `not_loaded` and
  `loading` → `"voxcpm2 is still loading (first start downloads about 4.7 GB of weights)"`;
  `error` → `"voxcpm2 encountered an error and is unavailable"`. Read at the conversion for
  §15's disagreement 7.

### VERIFIED — probe on the real GPU, 2026-11-28

Measured once on 2026-11-28; the landing's own measurement is still required. Script
`nv_cap_probe.py`, log `out/nv-cap-probe-4.log`, both under `/opt/data/workspace/spike-006-scratch/`.
Runtime 2.0.5, torch 2.14.0+rocm10.1.0, `gpu_memory_utilization=0.08`, ten diffusion steps, seed
777, the sentence "The quick brown fox jumps over the lazy dog." (eleven prompt tokens). The host
was under load from other tenants throughout.

- **V55 — Memory at 8192 context.** Context 4096: 10.25 GB used across load; context 8192:
  10.26 GB. The larger context costs about 0.01 GB. Instrument: `torch.cuda.mem_get_info()` read
  before and after each load. After `stop()` free memory returned to 126.94 GB in both cases, the
  same as before the first load.
- **V56 — Load time under load.** 55.6 s at context 4096, 53.6 s at context 8192, with warm
  compile caches on a loaded host (the spike's quiet-host figure was 22 to 24 s).
- **V57 — Length refusal and cap ladder on the real runtime.** At context 4096 with cap 4096:
  `RuntimeError` whose last line is `ValueError: Request may exceed max_model_len: prompt_len(11)
  + max_generate_length(4096) = 4107 > max_model_len(4096). Reduce input length or
  max_generate_length, or increase max_model_len.` Same request at context 8192: accepted (22
  patches, 3.35 s). Same request at context 4096 with cap 3840 (the ladder's next rung): accepted
  (22 patches, 9.42 s).
- **V58 — Abandonment timings.** Cancel acknowledged in 201 ms at context 4096 and 144 ms at 8192;
  zero sequences left in both; next generation's first chunk arrived after 0.33 s at 4096 and
  0.15 s at 8192. Instrument: the probe's own elapsed-time measurement around the `aclose()` call.
- **V59 — Not shown by this probe.** Behaviour with a clone reference, a second sequence, or
  `max_num_seqs` above one. Each stays UNVERIFIED until the landing.
- **V25a probe — Dead worker.** `out/nv-deadworker-probe.log`: `WorkerDiedError` reached the
  caller 0.317 s after SIGKILL (exitcode −9); `stop()` returned in 0.09 s with `loop=None`; free
  memory read 126.94 GB; a fresh engine loaded in the same process and generated 22 patches in
  3.14 s.

## 5. Unverified facts

- **U1 — Lifecycle processes.** After `VoxCPM.from_pretrained` returns outside an event loop: one
  worker process (`main_loop` in `…/voxcpm2/server.py:198`), one bridge thread (`_queue_out_bridge`
  in `server.py:319-325`), one asyncio loop owned by the sync wrapper (`server.py:671`), one
  watchdog task (`recv_task`, `server.py:310`). For tensor parallelism 1, `LLMEngineBase` spawns
  no additional process. The `torch.compile` inductor worker is an additional process; its
  existence is inferred from the spike's observation that one CPU core stays busy for the whole
  run and torch's own counters reading zero. **Settled by:** the landing runs
  `docker top <container> -o pid,args` before load, after load, and after unload, recording every
  process belonging to the container (the measurement requirement's census scenario).
- **U2 — Unload order.** To release device memory and stop every worker: call
  `SyncVoxCPM2ServerPool.stop()` (queues `stop` to worker, runs the pool shutdown, closes the
  loop), then set `voxcpm2 = None`, then call `torch.cuda.empty_cache()` and `gc.collect()` as
  today (V46). Whether `torch.cuda.empty_cache()` is additionally needed after `stop()` (the sync
  wrapper's `stop` does not call it) is UNVERIFIED. **Settled by:** the landing measures device
  memory after unload and asserts it is within the pre-load baseline.
- **U3 — Stale reference after unload.** When the engine is set to `None` after `stop`, a caller
  holding a stale reference to the sync pool object receives an `AssertionError`
  (`assert self.loop is not None` — `…/voxcpm2/server.py:676`) or a closed-loop error. **Settled
  by:** the landing constructs the engine, calls `stop`, then attempts `generate` on the stale
  reference and records the exception.
- **U5 — `snapshot_download` network call.** `nanovllm_voxcpm/llm.py:37` calls
  `snapshot_download(repo_id=model)` when the model path is not a local directory. This is the
  same HuggingFace Hub download the stock library performs; neither library downloads anything
  the other does not. Whether `aiter`'s import fetches anything from the network is UNVERIFIED.
  **Settled by:** the landing inspects network traffic during the load on a fresh container with
  no cache.
- **U6 — Image build and import.** The rocm image builds with the extra, the compiler, and the
  flags; the three modules import inside it; a C compiler answers. The cuda image builds with the
  runtime installed through the runtime's own platform, and inside it, CPU-only, the runtime
  imports. All UNVERIFIED in the prose (no Docker commands were run for it). **Settled by:** the
  coder slice 1, which builds both images and runs the import test in each.
- **U7 — `uv.lock` git source expression.** How `uv.lock` expresses the git sources for `aiter`
  and `flash-attention` (direct git dependencies pinned by full commit hash) and keeps
  `torchcodec` out; and how one lock serves the cuda image's platform-specific install of the
  runtime (§11.5) beside the rocm image's ROCm pins. **Settled by:** the coder slice 1 writes the
  extra and runs `uv lock --dry-run` to verify zero existing pinned versions changed.
- **U8 — Reference sample rate and format.** The server saves reference files as 16 kHz PCM_16
  WAV (V52). `encode_latents` at `…/voxcpm2/server.py:112` accepts `wav: bytes` in
  `wav_format: str` — librosa auto-detects the format. Whether a 16 kHz PCM_16 WAV byte string
  decodes correctly through `encode_latents` is UNVERIFIED. **Settled by:** the landing creates a
  clone, generates speech with it, and asserts the output is intelligible.
- **U9 — `encode_latents` cost and determinism.** The spike's benchmark (`scripts/nv_bench.py`)
  timed generation only; the encode call sits outside the timed function. The cost of
  `encode_latents` per request is UNVERIFIED. Whether the result is deterministic for the same
  reference bytes is also UNVERIFIED. **Settled by:** the landing measures a clone request end to
  end and reports the encoding's share. No latent cache is built in this lane (N21).

## 6. Measurements and their method

The figures below are the measurement that justified replacing the old engine. The stock column
is the old engine's performance, measured before it was removed; it remains as the baseline the
decision rests on.

### What the spike measured (V37–V39)

| Metric | nano (graphs) | nano (eager) | stock |
|--------|--------------|-------------|-------|
| Device memory rise across load | +9.5 GiB | +9.4 GiB | +7.1 GiB |
| Peak above pre-load baseline | 9.7 GiB (flat during run) | 11.6 GiB | 11.5–12.1 GiB |
| Load time (warm/idle) | 22–24 s | — | 14–33 s |
| Load time (cold/contended) | 65–108 s | — | — |
| RTF, idle GPU (short line) | 0.36 | — | 1.00 |
| RTF, sustained load (short) | 1.19–1.22 | 1.26–1.36 | 1.99–2.71 |
| RTF, sustained load (medium) | 1.20–1.46 | 1.07–1.38 | 2.29–3.96 |

### What the probe measured (V55–V58), one run each

- Memory at 8192 context: 10.25 GB used across load at context 4096; 10.26 GB at 8192.
  Instrument: `torch.cuda.mem_get_info()`.
- Load time under load: 55.6 s at context 4096, 53.6 s at 8192, with warm compile caches on a
  loaded host.
- Cancel acknowledgement: 201 ms at context 4096, 144 ms at 8192. Instrument: elapsed time around
  the `aclose()` call.
- Ladder rung accepted: at context 4096, cap 3840 was accepted: 22 patches in 9.42 s.
- Dead worker (V25a probe): see §4.

### The landing's method (the measurement requirement's scenarios)

1. **Device memory.** Read `torch.cuda.mem_get_info()` (the only counter the spike saw move)
   before load, after load, and after unload. Report the rise across load and the drop after
   unload.
2. **Load time.** `time.monotonic()` bracketing `VoxCPM.from_pretrained`. Report the warm-cache
   time (model already in the HF cache, and Triton/inductor caches warm from the model volume)
   and the cold-cache time if available.
3. **Speed.** Run the same three takes and seed as spike 005/006: short (44 chars), medium (95
   chars), long (215 chars). Run the nano engine, then the reference engine, then the nano engine
   again. Compare only if the two nano runs agree within 10% (the window held). Report the RTF
   regime the host was in (idle, sustained load, heavy load) from the spike's burst detector, and
   name the regime in the result. **Note at the conversion:** the reference engine is the stock
   one, which this change removes; its leg must run from the previous release's image tag (N39's
   way back), and the record names where it ran.
4. **Bracketed comparison.** The landing's speed measurement is the bracketed A/B window
   described above — reference engine before and after the candidate, naming the regime. This is
   the spike's method (spike record, "What went wrong") and is the only reliable way to measure on
   this co-tenanted host.
5. **Clone request end to end.** Measure a clone request from arrival to the first audio chunk.
   Report the encoding's share of total time (U9).
6. **Process census** (U1) and **seed determinism** (V19a), **stale reference** (U3), **network
   during load** (U5), **cache warmth after recreation** (N20): each is recorded beside the
   others.

## 7. The removal census

Every line below was read at `main` `4639466` and is deleted by the coder slices. Line numbers
are the prose's, with the tip's line beside them where it differs.

**(a) The body of `VoxCPM2Engine`.** `src/speakeasy/engines.py:246-412` — every line. The class
keeps its name and its public seam (`__init__(model, device)`, `synthesize`, `generate_streaming`,
`synthesize_streaming`, `unload`, `name`, `sample_rate`, `load_seconds`, `PATCH_SECONDS`,
`BAD_TAKE_RATIO`, `_lock`) because the server constructs it and the API tests replace it by those
names; its body is the nano-vLLM runtime. Its lazy import of `voxcpm` (line 262), its cuDNN
handling (264-267) and its construction of `VoxCPM.from_pretrained` (270-275) go. `BadTake`
(line 237) and `_flatten_text` (241-243) stay — the fold moves to the call site, applied before
the runtime sees the text.

**(b) The `voxcpm` dependency.** `pyproject.toml:109` — `"voxcpm>=2.0.3"` is deleted. Every entry
of the override list (`pyproject.toml:130-141`) that exists only for that package's metadata
(lines 132-140 at the tip — `gradio`, `gradio-client`, `hf-gradio`, `funasr`, `spaces`,
`datasets`, `argbind`, `modelscope`, `modelscope-hub`) goes with it. `torchcodec` (line 131)
stays because it also harms the nano runtime.

**(c) The second extra.** `tts-voxcpm-nanovllm` does not exist and must not. There is one extra,
`tts-voxcpm`, and its content is the nano-vLLM runtime and its pins: `nano-vllm-voxcpm==2.0.5`,
`aiter` at `ab79c49`, and `flash-attention` (ROCm fork) at `aae6770`.

**(d) The build-time check that imports `voxcpm`.** `Dockerfile.cuda:52` — `import voxcpm; assert
md.version('voxcpm')...` is replaced by an import of `nanovllm_voxcpm`. `Dockerfile.rocm:169` —
`import voxcpm; from voxcpm import VoxCPM` goes the same way, replaced by the runtime's import
with the three modules.

**(e) The sixteen engine tests.** `tests/test_voxcpm2_engine.py` (347 lines, 16 test functions,
counted at the tip) — rewritten against a fake runtime, in the same file.

**(f) The READMEs.** `README.md` and `README.docker.md` — every sentence that describes the old
engine's own behaviour (load through PyPI `voxcpm`, 14–33 s load, about 1 s of wall time per
second of audio, the "second engine" framing that names the stock library) is removed or
replaced. At the tip `README.docker.md:13, 16, 56-60` name the extra and the CUDA import; the
`README.md` VoxCPM2 section (from line 197) describes the library's combined mode.

**(g) Tests that pin the old package by name.**
- `tests/test_images.py:18-23` and `74-77` — the images' sanity step must import `voxcpm` and
  assert its version (`"warm_import": "from voxcpm import VoxCPM"`). Replaced: it imports
  `nanovllm_voxcpm` where the extra is installed.
- `tests/test_lock_default.py:82, 88, 94` — each accelerator's install must contain `voxcpm==`.
  Replaced: it must contain `nano-vllm-voxcpm==`.
- `tests/test_lock_default.py:187-213` — the leak test and the list of leaked package names at
  lines 100-114 (`torchcodec`, `gradio`, …, `modelscope-hub`). The override list shrinks; the
  test's `SUPPLY_CHAIN_LEAKS` tuple and the assertion that the extra adds `voxcpm==` (line 210)
  go.
- `tests/test_tts_streaming.py:49-50` and `83` — the fake `voxcpm` module and the five
  engine-level tests that build `engines.VoxCPM2Engine` (lines 160, 181, 199, 215, 243 at the tip;
  the prose cites 163, 189, 201, 217, 245). Rewritten or moved into the engine suite's own test
  file.
- `tests/test_voxcpm2_api.py:178` — `monkeypatch.setitem(sys.modules, "voxcpm", None)` to force an
  `ImportError`. Removed or re-pointed at `nanovllm_voxcpm` (the engine no longer imports
  `voxcpm`); the fixture `fake_voxcpm` at line 85-87 that installs a fake `voxcpm` so the startup
  check passes is re-pointed the same way.

**The setting never reaches the config.** `tts_voxcpm_runtime` is not on `main` and must not
arrive.

**Names that must have no reference left at the landing tip:** `from voxcpm import`,
`import voxcpm`, `VoxCPM.from_pretrained` (as a call on the stock library — the runtime's
`VoxCPM.from_pretrained` is the one that stays), `SPEAKEASY_TTS_VOXCPM_RUNTIME`,
`tts_voxcpm_runtime`, `tts-voxcpm-nanovllm`. The engine's own names — `voxcpm2`, `VOXCPM2`,
`tts_voxcpm`, `tts-voxcpm` — stay; they belong to the feature, not the old library.

**Census note.** At `4639466`, `git grep -n -i voxcpm` returned 347 hits excluding `uv.lock` and
`docs/specs/`. Every hit involving the old library's import paths or package name is accounted
for above. No additional patterns were found beyond those N39 lists.

## 8. Lifecycle and processes

### Processes after `VoxCPM.from_pretrained`

When `VoxCPM.from_pretrained` is called outside an event loop (the server's loader thread), it
returns a `SyncVoxCPM2ServerPool` (V1). The constructor (`…/voxcpm2/server.py:644-673`) creates:

1. **One asyncio event loop** (`asyncio.new_event_loop()`, V3) — owned by the sync wrapper, never
   the server's event loop.
2. **One worker process** (`server.py:286-305` — `mp.Process` running `main_loop`) — the model
   runs here. It holds the GPU context and torch state.
3. **One bridge thread** (`server.py:319-325` — `_queue_out_bridge`) — drains the worker's output
   queue and places items into the asyncio queue.
4. **One watchdog task** (`server.py:310` — `recv_task`) — the asyncio task that reads the bridge
   queue and routes responses to futures or stream queues.
5. **For tensor parallelism 1** (`LLMEngineBase.__init__`, `nanovllm_voxcpm/engine/llm_engine.py:116-125`):
   no additional worker process is spawned. The model runner `VoxCPM2Runner` is created
   in-process (rank 0).
6. **One inductor worker process** — `torch.compile` spawns this internally; it is an OS-level
   process owned by the worker process's torch runtime. Its existence is inferred. UNVERIFIED —
   U1.

### Unload order

To drop the model, stop every worker, and release device memory:

1. Call `SyncVoxCPM2ServerPool.stop()` (V5) — queues `stop` to the worker, runs pool shutdown
   (`AsyncVoxCPM2Server.stop`, `server.py:402-439`). The `stop` command ends the worker's
   `main_loop`; the process exits and its `atexit` runs `LLMEngineBase.exit()`
   (`nanovllm_voxcpm/engine/llm_engine.py:130`), which retires the model runner. The sync
   wrapper's `stop()` then closes the asyncio loop and sets `self.loop = None`.
2. Set `voxcpm2 = None`.
3. Call `torch.cuda.empty_cache()` and `gc.collect()` (V46).

Whether `torch.cuda.empty_cache()` is additionally needed after `stop()` is UNVERIFIED (U2);
the requirement keeps it as today.

### Stale reference

After `stop()` closes the event loop, every method on the sync wrapper hits
`assert self.loop is not None` (`server.py:676` — `stop()` sets `self.loop = None`) or raises a
closed-loop error. The exact exception is UNVERIFIED (U3). The server's protocol keeps this
unreachable: `unload()` runs under `tts_lock` after `voxcpm2` is set to `None`, and the speech
route re-checks the engine under the lock.

### Threading

The server's background loader thread (`_load_voxcpm2`, `server.py:320-341`, named `voxcpm2-load`
at `server.py:312`) constructs the engine inside the function body — never at module import time.
The loader acquires `tts_lock` for the construction (V49), so no other thread runs inference
during the load. The loader thread has no asyncio event loop (it is a plain `threading.Thread`),
so `asyncio.get_running_loop()` raises `RuntimeError` and `from_pretrained` returns the sync pool
(V1). The sync wrapper creates its own asyncio loop (V3), which lives inside the loader thread.

Four threads call the engine; none runs an asyncio loop: the loader thread (`voxcpm2-load`); the
FastAPI threadpool (non-streaming speech, `server.py:948-981`) — calls `engine.synthesize()`,
which calls `generate_streaming()`; the `speech-stream` daemon thread (streaming generation,
`server.py:1223` at the tip; the prose cites 1201); and the `voxcpm2-idle` daemon thread (unload,
`server.py:295-297`). The engine lock serialises all four. The requirement "VoxCPM2 is loaded and
driven only from threads that run no asyncio loop" holds by: the loader being a plain thread;
every speech handler being a plain `def` on FastAPI's threadpool; the idle-unload timer being a
plain thread; and the sync wrapper's loop never being exposed outside the engine.

### The lock protocol, unchanged

The single-flight load (`server.py:300-317`), the loader under `tts_lock` (320-341), the idle tick
with `blocking=False` (344-375), the gate-then-re-check-under-lock speech path (`_voxcpm2_prepare`
989-1054, `_voxcpm2_under_lock` 1057-1069, `_speech_voxcpm2` 948-981) and the streaming
generating thread (`_stream_response`, 1150-1223) keep their shape. What changes inside them is
the engine's body. Two facts about the streaming thread the conversion read and records: the
generating thread's `finally` that closes the engine's generator (`server.py:1205-1210`) sits
outside the `with tts_lock` block (1166), so on the buffer-cap path `tts_lock` is released before
the engine's generator is closed — the engine's own lock, held by the generator until it closes,
is what keeps a second VoxCPM2 generation out (§15, disagreement 8); and an SSE client disconnect
does not abandon the engine's generator at all — the generating thread runs the take to
completion and then closes an exhausted generator.

## 9. The load call and the generation mapping — the reasoning

The values are the requirement "VoxCPM2 loads the nano-vLLM runtime with fixed arguments"; this
is why each is what it is.

| Argument | Why |
|----------|-----|
| `model` = `settings.tts_voxcpm_model` (`"openbmb/VoxCPM2"`, V53) | The HuggingFace repo id. `nanovllm_voxcpm/llm.py:31-39` — resolves through `snapshot_download` if not a local directory, same as the stock library (V25). The nano runtime downloads nothing the stock library does not: both load the same `config.json`, tokenizer and weight files. |
| `inference_timesteps` = `10` | Owner's decision D2; the stock engine also used 10 (V43). Taken at load, not per request (V9). |
| `max_num_batched_tokens` = `8192` | Never below `max_model_len`; the runtime asserts it at `nanovllm_voxcpm/config.py:29`. Default is 16384 (V9). |
| `max_num_seqs` = `16` | Default is 512 (V9); speakeasy serialises requests through one lock and does not batch, so 16 is more than enough. |
| `max_model_len` = `8192` | The model's own context (`…/voxcpm2/config.py:115` — `max_length: int = 8192`). The runtime refuses any request whose prompt plus `max_generate_length` exceeds it (V22), so the generation cap plus the prompt must fit within 8192. The spike ran with 4096. Memory at 8192 context is 10.26 GB, about 0.01 GB more than 4096 (V55). |
| `gpu_memory_utilization` = `0.08` | The APU reports shared memory as 124 GiB of device memory (V40). At the default 0.9, the KV cache is sized to about 110 GB, which exceeds the available memory. 0.08 sizes it to roughly 10 GB. |
| `enforce_eager` = `False` | Graph capture stays on: no reliable speed difference and lower memory peak with graphs (V38, N10). |
| `devices` = `[0]` | The single GPU device. The runtime resolves an empty list to `[0]` at `nanovllm_voxcpm/llm.py:50-51`, but the explicit value is clearer. |

**The constructor's `device` argument.** `__init__(model, device)` keeps its seam, but the load
call has no device parameter and the prose does not say what the body does with `device`
(`settings.tts_device`, `auto` by default). The delta states only what the prose states; the
engine slice decides and the record should say so (§14).

### The three generators and the one the engine drives

The runtime defines three `generate` methods (all in `…/voxcpm2/server.py`, release 2.0.5): the
worker-facing async generator (`AsyncVoxCPM2Server.generate`, 449-499) — submits `add_request`,
yields chunks from a stream queue, and in `finally` submits `cancel` unless the stream ended
normally; the pool-level async generator (`AsyncVoxCPM2ServerPool.generate`, 596-640) — selects
the least-loaded server, wraps the first with a load counter; and the synchronous wrapper
(`SyncVoxCPM2ServerPool.generate`, 709-739) — `yield self.loop.run_until_complete(async_gen.__anext__())`
in a `try`/`except StopAsyncIteration` block with **no `finally`**.

The engine does **not** iterate the synchronous wrapper's generator. It drives the worker-facing
async generator on the wrapper's own loop, one `run_until_complete` per chunk — hence the
abandonment requirement. The sync wrapper's `generate` is the reference for the interface but not
the path the engine uses: the engine pins `self.loop` and `self.server_pool` (two plain attributes
set at `server.py:671-672`) and the pool's `self.servers` list (`server.py:518`). The prose's
figure of speech for the gap: if the consumer abandons the wrapper's generator mid-stream,
`GeneratorExit` propagates out of the `while True: yield` loop, the underlying async generator is
never closed, the worker's sequence keeps stepping, and the engine lock is released over a live
generation.

### Mapping the stock call to the runtime's

The stock call dict (V43) maps as follows: `text` → `target_text` (V15); `cfg_value` →
`cfg_value`; `seed` → `seed` (a `None` seed passed as `None`, V14); `max_len=4096` →
`max_generate_length=4096` (one patch per loop iteration; 4096 × 0.16 = 655.36 s of audio; with
`max_model_len=8192` the check at V22 validates `prompt_len + max_generate_length ≤ 8192`, and
the refusal can fire through the API — Japanese text at the 4,096-character cap is a 4,445-token
prompt, and a clone adds more; hence the ladder); `temperature` → `1.0` (the runtime's default at
`server.py:716`). The `inference_timesteps`, `min_len`, `max_len`, `normalize`, `denoise`, and
`retry_badcase` arguments exist only on the stock path; the nano API takes `inference_timesteps`
at `from_pretrained` time (V9) and the rest are baked into the request.

**How a take ends.** The worker sends the caller only each step's waveform and then an end
marker (`…/voxcpm2/server.py:259-264`); the stop flag stays inside the worker
(`…/voxcpm2/engine.py:93-119`). The engine cannot be told whether the take ended by the model's
own stop or by the cap — both set `seq.stoped = True` identically. So the engine does what it
can: it counts the patches it received, and when the count equals the cap it ran with, it writes
to the log that the take reached the cap. The response is unchanged. When the natural take fits
the accepted rung, it ends by the model's own stop; when it does not fit, it is cut at the rung
with no error, as the stock path cut a take at its own cap.

**How a cancel lands.** On abandonment the engine runs the worker-facing generator's `aclose()`
to completion on the wrapper's loop. The runtime's `finally` (491-499) then submits `cancel` and
awaits the worker's answer (`submit` at `server.py:370-385`). The worker polls its `queue_in`
before every step (249-259: `get_nowait()` in a tight loop, then `srv.step()`), and
`cancel_sequence` removes the sequence from the scheduler
(`nanovllm_voxcpm/engine/llm_engine.py:141-142`), so the generation ends at the next step
boundary. If `aclose()` raises, the engine drains the generator to its end — wasted work, but
never two generations on one engine, and never a lock released over a live one.

**What the yielded chunks are.** Stock (V42): arrays wrapped with `np.asarray(chunk, dtype=np.float32)`,
0.16 s of 48 kHz audio — 7,680 float32 samples each, the VAE decoder's patch duration. Nano
(V15): `NDArray[np.float32]` chunks, each one waveform segment from the worker's step loop (V8);
the chunk cadence is variable, the chunks the same 0.16 s patches at 48 kHz.

**Seed.** Stock: `torch.manual_seed(seed)` under the engine lock before the loop (V42). Nano: the
seed through `add_request` → `VoxCPM2SeqPayload.seed` → `VoxCPM2Payload.seed` → the sampler
(V19, V19a).

**Stream and take from one generation.** Both routes consume the `generate_streaming` iterator.
The non-streaming route concatenates the chunks (V42); the streaming route hands each chunk to
the response as it arrives. The contract holds by construction: both routes run one generation.

**Text.** `_flatten_text` (V44) is applied at the call site. Today the bad-take token count is
folded at `engines.py:347` while the text handed to the stock library at `engines.py:386` is not
folded by speakeasy (the stock library folds internally, `voxcpm/core.py:241-242`). Under the
nano runtime the engine applies the fold at the call site and the bad-take count uses that same
folded string. With the fold applied, the two libraries produce identical token counts (V34).

**Cloning.** The server saves reference files at 16 kHz PCM_16 WAV (V52). The runtime's
`encode_latents` (V11) accepts `wav: bytes` in any format librosa can decode — loads with
`librosa.load(io.BytesIO(wav), sr=self.encoder_sample_rate, mono=False)`, converts to mono by
averaging channels, and returns `latents.tobytes()` as float32 bytes. Reference alone →
`ref_audio_latents=<latents bytes>`; the engine calls `encode_latents` on the saved WAV bytes and
passes the result as `ref_audio_latents`, with no `prompt_latents`. Reference with transcript →
`prompt_latents=<latents bytes>`, `prompt_text=<transcript>`, `ref_audio_latents=<latents bytes>`;
the engine calls `encode_latents` once and passes the same latents as both, with `prompt_text`
the stored transcript. At `…/voxcpm2/engine.py:143-172` (V20–V21) the reference audio is padded
with one zero patch on each side and prepended to the text token sequence with
`[ref_audio_start_token, ...audio_token_zeros..., ref_audio_end_token]`; when `prompt_latents` is
additionally present it is appended after the reference (and its text tokens) — the prompt audio
"continues" after the reference. `wav_format` is passed but the implementation at `server.py:112`
does not use it beyond the librosa call. The server's saved 16 kHz PCM_16 WAV is compatible with
`encode_latents`; whether the bytes survive the decode→mono→encode round-trip faithfully is
UNVERIFIED (U8). The latents are not cached (N21).

## 10. Failure modes

Each row names the requirement that states the response; the measurements are the design's.

| Failure | Response and state (the requirement) | Measured |
|---------|--------------------------------------|----------|
| Runtime not importable | "VoxCPM2 starts disabled…" and "GET /v1/models lists TTS engine ids by configuration": unlisted, so speech or clone-create naming it is the unknown-model 404 (N43); the module name in the server log (N42); state `disabled` | — |
| Load raises | "A failed load sets the error state…" (untouched): 503 `voxcpm2 encountered an error and is unavailable`; the traceback to the log; state `error` | — |
| Generation raises mid-stream (worker alive) | "No exception text reaches a client body": 500 `voxcpm2 failed to generate speech`, a `RuntimeError` whose text carries the worker-side exception; state `ready` | — |
| Worker dies during generation | "A dead worker tears the engine down…": 500 for this request; pool stopped, exit code at ERROR, state `not_loaded`; the next request reloads, paying the cold start | 0.317 s to the caller after SIGKILL; `stop()` 0.09 s; 126.94 GB free; reload + 22 patches in 3.14 s (V25a probe) |
| Prompt-plus-cap exceeds context | "A length refusal retries the cap ladder…": the ladder 4096 → 3840 → 3584 → 3072 → 2560 → 2048 → 1536 → 1024 → 512, the first accepted rung used, the caller sees nothing; no rung → 400 with the refusal sentence; state `ready` | Rung 3840 accepted at context 4096, 22 patches in 9.42 s (V57) |
| Consumer abandons the stream mid-generation | "An abandoned stream ends its generation before the engine lock is released": `aclose()` to completion before the lock; nothing answered — the stream is gone; a raising `aclose()` drains; state `ready` | Cancel acknowledged 201 ms / 144 ms; next first chunk 0.33 s / 0.15 s (V58) |
| Unload while loading | "VoxCPM2 unloads after the idle period" (untouched): the tick checks `ready` first and takes `tts_lock` without waiting, so it cannot clobber the loader; state `loading` | — |
| Stock-path overrun, for comparison | On a request whose clone transcript exhausts the context, the stock library's own cache raised `ValueError("KV cache is full")` after minutes of compute — a 500. The 400 is a strict improvement. | — |

**No fallback.** When the runtime is not installed, the startup check imports the runtime's
module; the `ImportError` sets `disabled`; a request answers 503 — there is nothing else to fall
back to (N3, N19).

**The dead-worker check's shape.** The `WorkerDiedError` (V25a) is raised by the worker link at
`worker_link.py:184`. It is a `RuntimeError` subclass, distinguishable from other runtime errors.
The speech path checks for it first, before the generic handler, and imports the class inside the
function from `nanovllm_voxcpm.utils.worker_link`, so a fake can stand in through `sys.modules`.
A dead worker at load time (before init) raises the same error through `wait_for_ready`
(`server.py:397`); the load failure path maps it to the `error` state as usual.

## 11. The install chain

### Extra, not a group

The runtime is declared as an optional dependency — an **extra** named `tts-voxcpm`, never a
dependency group. Why: the gate lines run `uv sync --frozen --all-groups`, which installs every
group; CI's test job has no CUDA toolchain and would fail trying to build flash-attention's
compiled extension.

| Package | Source | Pin |
|---------|--------|-----|
| `nano-vllm-voxcpm` | PyPI (`pip`) | `==2.0.5` (sha256 `ae37a585df30d6d708d56c224e7cd9050868462d1203a9e2e92432c2d4193174`) |
| `aiter` | git `https://github.com/ROCm/aiter.git` | `ab79c49e29aac5fcf765b6027dff6da7e2781170` |
| `flash-attention` (ROCm fork) | git `https://github.com/ROCm/flash-attention.git` | `aae6770da7dfd2bafd57d2d0ee3d1428b62f4334` |

`uv.lock` carries all three with their full pins and resolved transitive trees. `torchcodec`
stays out through the existing `pyproject.toml` `[tool.uv]` `override-dependencies` entry
(V54). The versions of `torch`, `triton`, `transformers`, `torchaudio` and `soundfile` in the lock
do not move. The lock is the single pin of record — every install reads from it, never from a
resolver at build time.

### Build-time environment

The lock is made and the image installs with these flags in effect:

```
ENV AITER_TRITON_ONLY=1
ENV FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE
ENV FLASH_ATTENTION_USE_SYSTEM_AITER=TRUE
```

- `AITER_TRITON_ONLY=1` — aiter's `setup.py:40` reads it at **build** time and switches its
  declared `install_requires` (`einops, packaging, psutil` in Triton-only mode vs the full
  `pybind11, ninja, pandas, ...`). The flag must be set when the lock is made (not only in the
  image), or the lock resolves a different tree.
- `AITER_USE_SYSTEM_TRITON=1` — also set; import-read in the `aiter/ops/triton/gluon` old-triton
  warning branch (V31).
- `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` — set in the image; import-read at
  `flash_attn/flash_attn_interface.py:12` (V31). Routes attention to aiter's Triton kernels.
- `FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE` and `FLASH_ATTENTION_USE_SYSTEM_AITER=TRUE` —
  `setup.py`-only (V31). In effect at lock time and in the image.

**No build isolation for flash-attention.** flash-attention's `setup.py:25` imports `torch` — it
needs the installed ROCm torch to build. The setting `no-build-isolation-package` is recorded in
`pyproject.toml` under `[tool.uv]` for the `flash-attention` source dependency.

### Image install (rocm)

The rocm image syncs in two stages, then hand-installs ctranslate2. `Dockerfile.rocm` (lines
131-161 at the tip, read-only):

```dockerfile
# Line 133 — sync pyproject.toml only (no project; resolves deps):
RUN uv sync --frozen --no-dev --no-install-project --extra rocm101 --extra tts --extra tts-voxcpm
# Line 137 — sync the full project (copied src/ after the lock-only sync):
RUN uv sync --frozen --no-dev --extra rocm101 --extra tts --extra tts-voxcpm
# Lines 139-161 — hand-install HIP ctranslate2 wheel; ORDER IS LOAD-BEARING:
# uv sync after this point reinstalls the locked PyPI wheel.
```

Both sync lines already carry `--extra rocm101` (the ROCm torch index, not the CPU one),
`--extra tts`, and `--extra tts-voxcpm`; the extra's content becomes the runtime and its pins.
Neither line uses `--extra cpu`. Nothing may sync again after the ctranslate2 step, which is
marked order-sensitive. The runtime stage installs `gcc` (or `build-essential`) beside today's
`libgomp1` and `libstdc++6` (`Dockerfile.rocm:122-124`): Triton's launcher stubs and inductor need
a C compiler at runtime.

### The cuda image

The `cuda` image carries the runtime, as the `rocm` image does: no image ships without it. Both
of its sync lines already carry `--extra cu130 --extra tts --extra tts-voxcpm`
(`Dockerfile.cuda:40, 45`). Its install goes through the runtime's own platform: the runtime's
declared dependency is the CUDA build of `flash_attn`, and ten of its modules branch on
`torch.cuda`, none on ROCm, so this is the build the image's install obtains. Nothing in this lane
has built the image with the runtime in it yet, so whether its build obtains that build is
UNVERIFIED (U6, U7). The image slice proves two things: the cuda image builds, and inside it,
CPU-only, the runtime imports; the cuda image's build-time check (today line 52) gains that
import and loses the old engine's. What stays out of this change is running the runtime on an
NVIDIA device.

### Cache directories

At first generation, the JIT compilation writes two caches outside the venv:

| Cache | Default directory | Set by |
|-------|------------------|--------|
| Triton kernel cache | `~/.triton/cache` | the `triton` package (UNVERIFIED — default read from the installed triton's source) |
| Inductor cache | `/tmp/torchinductor_<user>` | `torch/_inductor/codecache.py` (UNVERIFIED — path checked against torch 2.14 documentation; the exact default is read from the installed torch at the landing) |

Both land in the container's writable layer by default, so every recreated container compiles
them again (cold load 65–108 s against 22–24 s warm, V39). The rocm image points them at a
directory on the model volume:

```
ENV TRITON_CACHE_DIR=/models/.cache/triton
ENV TORCHINDUCTOR_CACHE_DIR=/models/.cache/torchinductor
```

Proof at the landing: after a container recreation the first load is in the warm range (22–24 s),
and the caches exist on the volume.

### Proof without a GPU

The rocm image builds in CI. Inside it: `python -c "import aiter; import flash_attn; import
nanovllm_voxcpm"` succeeds; `gcc --version` answers with a version string. The cuda image builds;
inside it, CPU-only, the runtime's modules import (its sanity step runs that import and no longer
imports the old engine's package). All three are UNVERIFIED in the prose — the coder slice 1's
acceptance criteria (U6–U7).

**CI proof that needs no GPU.** In a clean worktree at `main` tip, the two gate lines install
nothing new and pass (the prose's record, 2026-11-28):

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
uv sync --frozen --all-groups --extra cpu --extra tts
# 391 passed; the nano extra is never installed
UV_PROJECT_ENVIRONMENT="$PWD/.venv-ci" uv sync --frozen --all-groups
UV_PROJECT_ENVIRONMENT="$PWD/.venv-ci" uv run --frozen pytest tests/ -q
# 391 passed; no GPU, no nano imports
```

The rewritten suite's count is the landing's.

## 12. Licences

| Component | Licence | Source file |
|-----------|---------|------------|
| `nano-vllm-voxcpm` | MIT (dual: Nano-vLLM-VoxCPM © 2025 Guoyang Zeng; Nano-vLLM © 2025 Xingkai Yu) | `/opt/data/workspace/spike-006-scratch/src/nanovllm-voxcpm/LICENSE` |
| `aiter` | MIT (© Advanced Micro Devices, Inc.) | `/opt/data/workspace/spike-006-scratch/src/aiter/LICENSE` |
| `flash-attention` (ROCm fork) | BSD 3-Clause (© 2022 the respective contributors) | `/opt/data/workspace/spike-006-scratch/src/flash-attention/LICENSE` |

## 13. Security

### Environment flags — what reads them and when

| Flag | Read at import | Read by setup.py | File and line |
|------|---------------|-----------------|---------------|
| `AITER_TRITON_ONLY=1` | **Yes** — `aiter/__init__.py:64`; gates the entire CK/HIP JIT import branch. Load-bearing. | **Yes** — `aiter/setup.py:40`; switches declared `install_requires`. Must be set at lock time. | `aiter/__init__.py:64`, `aiter/setup.py:40` |
| `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` | **Yes** — `flash_attn/flash_attn_interface.py:12`; routes to Triton kernels instead of the compiled CUDA extension. Load-bearing. | No | `flash_attn/flash_attn_interface.py:12` |
| `AITER_USE_SYSTEM_TRITON=1` | Only in the `aiter/ops/triton/gluon/__init__.py:15` old-triton warning branch | No | `aiter/ops/triton/gluon/__init__.py:15` |
| `FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE` | No | **Yes** — `flash-attention/setup.py:65`; skips the compiled extension build. | `flash-attention/setup.py:65` |
| `FLASH_ATTENTION_USE_SYSTEM_AITER=TRUE` | No | **Yes** — `flash-attention/setup.py:66`; uses the system-installed aiter. | `flash-attention/setup.py:66` |

All five flags are set as `ENV` directives in the rocm image. The two load-bearing flags must be
present at every import. Without `AITER_TRITON_ONLY`, an import that touches `aiter/jit` dies with
`RuntimeError("ROCm version file not found")` (`out/import-test-fa.log`).

### What code from three new sources runs at import

1. **`aiter`** — AMD's attention kernel library in Triton-only mode. At import,
   `aiter/__init__.py:64` reads `AITER_TRITON_ONLY` and skips the CK/HIP JIT toolchain (V31).
   Without the flag, it tries to load a ROCm SDK that the pip image does not have and dies.
2. **`flash_attn`** (ROCm fork) — the flash-attention interface. At import,
   `flash_attn/flash_attn_interface.py:12` reads `FLASH_ATTENTION_TRITON_AMD_ENABLE` and routes
   attention to aiter's Triton kernels (V31). The fork installs the import package `flash_attn`
   directly (`setup.py:56`), the name the runtime imports.
3. **`nanovllm_voxcpm`** — the runtime itself. At `nanovllm_voxcpm/llm.py:10`, it imports
   `flash_attn` as a dependency check. If `flash_attn` is absent, the import raises `ImportError`.
   The engine's `from_pretrained` at `llm.py:64-78` imports the server module, which imports
   `torch.multiprocessing` and spawns a worker process.

All three run inside the server process the first time `nanovllm_voxcpm` is imported — at the
startup availability check (N19, V49a) and again inside the loader thread's function body
(`_load_voxcpm2`) — never at `import speakeasy`. (The prose's §14.2 said "not at server startup";
its own V49a and §14.5 say the startup check imports the module. §15, disagreement 6.)

### Nothing is fetched from the network beyond what the old engine fetched

The nano runtime calls `snapshot_download` at `nanovllm_voxcpm/llm.py:37` to download model
weights if they are not cached (V25). This is the same HuggingFace Hub download the stock library
performs. No other network call has been identified in the import chain. Whether `aiter`'s import
fetches anything from the network is UNVERIFIED (U5).

### No socket, no subprocess, no network at import

The verified import surface (`nanovllm_voxcpm/__init__.py` → `llm.py:10 import flash_attn` →
`flash_attn_interface` → aiter's Triton kernel modules in `AITER_TRITON_ONLY=1` mode) runs no
`socket`, no `subprocess`, no network call at import. The `snapshot_download` function is
imported at `llm.py:3` but called only inside `from_pretrained`, not at import time.
`aiter/jit/core.py:24` does `sys.path.insert(0, aiter/jit/utils)`, but `AITER_TRITON_ONLY=1`
avoids importing `aiter.jit.core` altogether. The worker process is spawned by `from_pretrained`,
not by the import.

### Flags are set before any import that reads them

The five `ENV` directives (§11) are set in the Dockerfile, so they are present in the process
environment before Python starts. The server's `start_voxcpm2` (V49a) attempts the import as an
availability check after the environment is set; the runtime load happens inside `_load_voxcpm2`,
on the first request.

### No environment value from a request reaches the runtime

The nano runtime reads no environment variables that a request could influence. The
`from_pretrained` arguments come from server config (`settings.tts_voxcpm_model`, the fixed
numeric values in §9). The `generate` arguments come from the validated request body (text, cfg,
seed) — all pass through Pydantic validation and the server's validation rules before reaching
the runtime. No HTTP header, query parameter, or form field is forwarded to the runtime.

### Cache directories written outside the venv

At first generation, Triton's kernel cache and inductor's cache are written to directories
outside the venv. The rocm image points them at the model volume so they survive container
recreation (§11).

## 14. Risks and open points

- **A ROCm release breaks the third-party runtime.** The way back is the previous release's
  image tag (N39); there is no second engine to fall to (N3).
- **The cuda image's install (U6, U7).** The runtime's own platform must yield a CUDA build of
  `flash_attn` inside the cu130 image without ROCm's `aiter`; one lock serves both images. The
  image slice proves the build and the CPU-only import; an NVIDIA run is a later measurement.
- **The cold load is slower than the stock engine's** (65–108 s against 14–33 s, V39; 53.6–55.6 s
  under load, V56). The spec records no owner acceptance of this wait; it is an open point.
- **The stale-reference behaviour after unload (U3)** and **whether `empty_cache()` is needed
  after `stop()` (U2)** — landing checks.
- **The inductor worker process (U1)** — if it exists it is one more process the unload must
  leave behind or end; the census settles what "no process left behind" means.
- **The runtime's private attributes the engine pins** (`self.loop`, `self.server_pool`,
  `server_pool.servers`, §9): a runtime upgrade may move them; the pin is recorded so the
  upgrade knows where to look.
- **The reference leg of the landing's speed method** must run from the previous release's image,
  since the change removes the stock engine (§6).
- **The constructor's `device` argument** — unstated by the prose (§9).
- **cuDNN on HIP** — the prose replaces the engine's body and names no cuDNN handling for the
  runtime; the requirement is removed, not replaced. If the worker process needs MIOpen's find
  mode disabled, the owner must say so.
- **The clone transcript has no length limit at the API** (V22): the ladder keeps the length
  refusal a 400, but a transcript long enough to trip the prompt-alone check still reaches the
  runtime first. Out of scope; recorded.
- **Test counts**: the prose's "391 passed" is the record at `main`; the rewritten suite's count
  is the landing's.

## 15. Disagreements between the prose and the code, read at the conversion

The delta follows the prose on what the change will do; these are where the prose and the code
(or the prose and itself) disagree. None changed a requirement beyond what the prose states,
except where a row says so.

1. **Line-number drift in `src/speakeasy/server.py`.** The prose cites the speech path at 926-964
   (tip: `_speech_voxcpm2` 948-981), the buffer cap's `stream.close()` at 1156-1162 (tip: 1205-1210),
   the `speech-stream` thread at 1201 (tip: 1223) and clone create at 1449-1519 (tip:
   `_create_voxcpm2_voice` 1471-1530; the WAV is written by the store in `voices.py`, `server.py:1522`
   calls `save`). The lifecycle citations (112-119, 279-289, 300-317, 320-341, 344-375) and
   `1375` match the tip exactly.
2. **Line-number drift in tests and pyproject.** `tests/test_tts_streaming.py`'s five engine-level
   tests are at 160, 181, 199, 215, 243 (prose: 163, 189, 201, 217, 245). The nine overrides the
   prose calls "lines 131-139" are at 132-140; `torchcodec` is at 131 as the prose says.
3. **N11 names `torch` among the modules no test imports.** Four test files import `torch` at
   module level today (`tests/test_tts.py:20`, `tests/test_tts_streaming.py:23`,
   `tests/test_voxcpm2_api.py:22`, `tests/test_voxcpm2_engine.py:15`), against CI's CPU torch (the
   no-extras sync lists `torch==...+cpu`). The requirement "The suite fakes the runtime and never
   imports it" names the runtime and its two dependencies only; the change does not remove those
   `torch` imports and the prose does not ask it to.
4. **`test_voxcpm2_not_installed_503` does not exist** at the tip, although N3, S2 and N19 cite it
   as the proof. The nearest is `test_voxcpm2_disabled_when_import_missing` (state only, no
   request). The delta cites it as the engine slice's test.
5. **N8 cites `test_voxcpm2_text_fold`; S4 cites `test_nanovllm_text_fold`.** The delta uses S4's.
6. **N12 still lists "the cuda image getting the runtime" as out of scope** while revision six
   says both images carry it. Revision six governs; the delta's image requirement covers both.
7. **The disabled 503's text (resolved by the owner, 2026-11-29).** The prose's failure table and
   S2/N19 gave the request the reason
   `voxcpm2 is disabled: the runtime is not installed (uv sync --extra cpu --extra tts-voxcpm)`;
   N3 said "the existing 503 with its reason"; the code answers the fixed
   `voxcpm2 is disabled; set SPEAKEASY_TTS_VOXCPM_ENABLED=true to enable it`
   (`server.py:225-227`, V60) and logs the first shape with the module name
   (`server.py:284-288`, V49a). The owner ruled both client strings out: "I wouldn't have the 503
   say anything about the backend if this is hosted somewhere public you just gave out what server
   is running the inference which is bad." The delta states N42: every 503 body names the model and
   its state and nothing else; the loading body loses its weight-size parenthetical, the disabled
   body its setting hint, and the server log keeps the detail (V49a's line, with the module name).
   The owner's follow-up the same day removed the disabled body itself: "one nit if voxcmp2 is
   disabled it shouldn't be in the model list and as such would return a 404 when trying to use
   it." A runtime that does not import starts the engine disabled and unlisted, so a request
   naming it is the unknown-model 404 (N43); no 503 is built for the `disabled` state, and the
   listing requirement is MODIFIED to say so.
8. **The order of close and release on the buffer-cap path.** tts-streaming's requirement "The
   buffer cap ends a generation and never parks one" says the thread "closes the engine's
   generator, releases the lock"; the code's `finally` (1205-1210) runs after the `with tts_lock`
   block exits (1166), so `tts_lock` is released first. The engine's own lock — held by the
   generator until it is closed — is what the abandonment requirement protects. Not this change's
   to alter; recorded so the engine slice knows the abandonment runs outside `tts_lock`.
9. **"The engine … sets the state to `not_loaded`"** on a dead worker (S14, §11): only the server
   module holds `voxcpm2_state`. The delta says the VoxCPM2 speech path.
10. **The landing's speed method says "run the stock engine"**, which the change removes. The
    reference leg must come from the previous release's image; the scenario says "names where the
    reference leg ran".
11. **The constructor's `device`.** `__init__(model, device)` keeps its seam; the load call has no
    device parameter and the prose is silent on what the body does with it. Open (§9, §14).
12. **cuDNN on HIP.** The prose's census replaces every line of the body and names no cuDNN
    handling; the requirement is REMOVED with that reason and no successor.
13. **§14.2's "not at server startup"** against V49a/§14.5/N19's startup import. The delta follows
    N19; the "src never imports the runtime at module import time" requirement says where the
    import runs.
14. **V49's "imports `voxcpm`/`torch` inside the function body"**: the loader function imports
    nothing itself today — the engine's `__init__` does (engines.py:261-262). The delta's
    requirement keeps the rule on `src/`, not on the loader alone.

## 16. Revision history

As the prose records it (newest first; the prose's own words):

- **v6.0** — 2026-11-28, corrected 2026-11-29. The runtime setting is withdrawn; there is one
  engine. The old engine's code is removed by this change. Scenarios S1 (Runtime setting), S2a
  (Nano selected where not installed), and S10 (Stock path byte-for-byte unchanged in behaviour)
  are withdrawn. A "What this removes" section lists what the companion change deletes. Both
  images carry the runtime: the cuda image installs it through the runtime's own platform and its
  build-time check imports it, which is the owner's answer to the ruling that was provisional.
- **v5.0** — 2026-11-28. Corrected four claims against the source: the engine matches the length
  refusal by substring containment (never by end-of-string); a take is cut at the rung when its
  natural length exceeds it (the log records the cap when the patch count matches it); the
  prompt-alone refusal is reachable through the API (uncapped clone transcript, double-counted
  reference tokens) and the stock path's behaviour on the same request is a 500; probe memory
  figures corrected to decimal GB. Should-fixes: dead-worker measurements carried into the facts
  and into the failure table, handler order and import site stated, 400 body carries the refusal
  sentence only, ruling codes removed from prose and headings, 503 reason in a plain block, token-
  count fact cites reproduced output, requirements table preamble states what the table holds.
- **v5.1** — 2026-11-28. Removed the duplicate `cfg_value` mapping line; fixed the revision
  history's description of the dead-worker measurements; moved the 503 fenced block out of the
  failure table and restored the table's structure.
- **v4.0** — 2026-11-28. Length refusal replaced with a cap ladder that retries at descending
  generation caps (4096, 3840, 3584, …, 512); the refusal is recognised by its text, never by
  Python type. Dead-worker state defined: `WorkerDiedError` tears down the engine and sets
  `not_loaded`. Idle-unload scenario S8 regains its correct instrument (state, process count,
  device memory). Two stock-library facts sourced from the image's installed library and lose
  their UNVERIFIED marks. `max_num_batched_tokens` assertion line cited. Probe measurements added
  (memory cost of 8192 context, cancel acknowledgement time, ladder rung accepted). Token counts
  at the API character cap per script added. Three scenarios: S12 updated, S13 (cap ladder with
  fake in CI), S14 (dead worker with fake in CI).
- **v3.0** — 2026-11-28. Generation cap raised to 4096 patches (the stock path's `max_len`),
  `max_model_len` raised to 8192 (the model's own context), `max_num_batched_tokens` kept at 8192
  (never below `max_model_len`). Failure mode for `max_model_len` overrun changed from 500 to 400
  with the runtime's `ValueError` message. Image install lines quote both real `Dockerfile.rocm`
  sync lines with their ROCm extras and the order-sensitive ctranslate2 step. Abandonment proof
  changed from worker process count to the engine's log line. Three process-rule rows removed from
  the requirements table. Mixed VERIFIED/UNVERIFIED facts split. New scenario: longest API request
  completed by the model's stop, not the cap.
- **v2.0** — 2026-11-28. Source pinned to the release tag `v2.0.5` and the PyPI wheel; module
  paths rooted at the package name. The flash-attention shim deleted (the fork installs the import
  name directly). Install rewritten as an extra (not a dependency group) with build-time flags and
  a single lock pin. Stream abandonment covered: the engine drives the worker-facing async
  generator and runs its `aclose()` to completion before releasing the lock. The availability
  check imports the selected runtime's module; absent means `disabled` with a reason that names
  the runtime. All four threads that call the engine listed. `exit()` through `atexit` recorded.
  Environment flags tabled by import/setup scope. Cache directories named and routed to the model
  volume. Split mixed VERIFIED/UNVERIFIED facts, added missing parameter values, corrected setting
  name in non-goals, and revised freeze-diff addition list.

## 17. Scenario and slice index

The prose's acceptance scenarios, each testable twice (fakes in CI, the real GPU at the landing),
are the delta's scenarios: S2 → "VoxCPM2 starts disabled…" and "VoxCPM2 503 bodies…"; S3 →
"VoxCPM2 generates one take with fixed library arguments" (the concatenation scenario); S4 →
"VoxCPM2 folds whitespace…"; S5 and S6 → "VoxCPM2 builds the library's reference arguments…" and
"VoxCPM2 encodes the clone's reference…"; S7 → "VoxCPM2 refuses a bad take…"; S8 → "VoxCPM2 unload drops the model…" and the measurement requirement's unload scenario; S9 →
the same requirement's scenario "Unload and reload twice" (each reload through the untouched
lazy-load requirement);
S11 → "An abandoned stream…"; S12, S13 → "A length refusal retries the cap ladder…"; S14 → "A
dead worker…". S1, S2a and S10 are withdrawn (v6.0). The slices c1, c1b, c2 and c3 are in
`tasks.md`.
