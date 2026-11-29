# tts-voxcpm2-engine

## ADDED Requirements

### Requirement: VoxCPM2 loads the nano-vLLM runtime with fixed arguments

`VoxCPM2Engine` SHALL construct the runtime through `nanovllm_voxcpm.VoxCPM.from_pretrained(model, inference_timesteps=10, max_num_batched_tokens=8192, max_num_seqs=16, max_model_len=8192, gpu_memory_utilization=0.08, enforce_eager=False, devices=[0])` with `model` the configured repo id; every other argument is fixed and no setting reaches it. It SHALL take `sample_rate` from the runtime's `get_model_info()`, report `name` `voxcpm2` and record its load seconds.

#### Scenario: The load call's fixed arguments

- **WHEN** `VoxCPM2Engine("openbmb/VoxCPM2", "auto")` is constructed against a fake `nanovllm_voxcpm` module
- **THEN** `from_pretrained` is called once with `model="openbmb/VoxCPM2"`, `inference_timesteps=10`, `max_num_batched_tokens=8192`, `max_num_seqs=16`, `max_model_len=8192`, `gpu_memory_utilization=0.08`, `enforce_eager=False` and `devices=[0]`
- **AND** `sample_rate` is 48000 (the fake's `get_model_info`), `name` is `"voxcpm2"` and `load_seconds` is not negative
- Proved by `test_voxcpm2_engine_constructor_args` in `tests/test_voxcpm2_engine.py`, rewritten against a fake runtime.

#### Scenario: Graph capture stays on

- **WHEN** the runtime is loaded
- **THEN** `enforce_eager` is `False`: the spike found no reliable speed difference and a lower memory peak with graphs (9.7 GiB above the pre-load baseline, flat during the run, against 11.6 GiB eager)
- **AND** at the landing the loaded runtime confirms the default stayed `False`
- Proved by the load-call scenario above and the landing's memory measurement.

#### Scenario: The model resolves as the stock library's did

- **WHEN** `model` is the repo id `openbmb/VoxCPM2` and not a local directory
- **THEN** the runtime downloads the weights through HuggingFace Hub's `snapshot_download` into `HF_HOME` — the same weights, `config.json` and tokenizer the stock library loaded; no other network call has been identified in the import chain
- **AND** at the landing a fresh container with no cache shows no network traffic during the load beyond that download (whether `aiter`'s import fetches anything is the check that settles it)
- Verified at the landing.

### Requirement: VoxCPM2 is loaded and driven only from threads that run no asyncio loop

The loader thread, the one-shot speech threadpool thread, the `speech-stream` thread and the idle-unload timer SHALL all run without a running event loop when they touch the engine, because `VoxCPM.from_pretrained` returns the async pool under a running loop and the sync pool otherwise. The sync wrapper's own loop MUST stay inside the engine, reached only through its synchronous `generate`, `encode_latents`, `get_model_info` and `stop`.

#### Scenario: The four calling threads run no loop

- **WHEN** the engine is loaded, used by a one-shot request, used by a stream and unloaded
- **THEN** each call comes from a plain `threading.Thread` or FastAPI's threadpool with no running loop: the loader `voxcpm2-load`, the threadpool, `speech-stream` and `voxcpm2-idle`
- **AND** `from_pretrained` returns the sync pool, and the wrapper's own loop is never exposed to a caller
- Proved by `test_voxcpm2_single_flight_load` in `tests/test_voxcpm2_api.py` (the loader thread), `test_speech_handler_is_a_plain_def` in `tests/test_tts.py`, `test_lock_held_by_generating_thread` in `tests/test_tts_streaming.py`, and the engine tests against a fake runtime whose `from_pretrained` asserts that no loop is running.

### Requirement: VoxCPM2 passes the request's seed to the runtime

`VoxCPM2Engine` SHALL pass the request's `seed` to the runtime's `generate` as `seed`, under its lock, and SHALL pass `None` unchanged when the request carries none; it MUST NOT call `torch.manual_seed`.

#### Scenario: The seed reaches the runtime

- **WHEN** `synthesize("Hi", seed=42)` is called on a fake runtime
- **THEN** the fake's `generate` receives `seed=42` under the engine lock, and `torch.manual_seed` is never called
- **AND** with no seed the fake receives `seed=None`
- Proved by `test_voxcpm2_engine_seeds` in `tests/test_voxcpm2_engine.py` and `test_voxcpm2_streaming_seeds_under_the_lock` in `tests/test_tts_streaming.py`, both rewritten against a fake runtime.

#### Scenario: Two takes with one seed are identical

- **WHEN** the landing generates two takes with the same seed on the real runtime
- **THEN** the audio is byte-identical (the spike's determinism record; the sampler's line that reads the seed was not traced in the source)
- Verified at the landing.

### Requirement: VoxCPM2 folds whitespace before the runtime sees the text

`VoxCPM2Engine` SHALL fold the request text before the runtime sees it — every newline and every run of whitespace becomes one space — because the runtime tokenises without normalising where the stock library folded internally. The text handed to the runtime and the text tokenised for the bad-take count MUST be the same folded string.

#### Scenario: Text fold

- **WHEN** speech is requested with `input: "First line.\n\nSecond  line."` on a fake runtime that records the text it receives
- **THEN** the runtime receives `"First line. Second line."` — newlines folded, repeated spaces collapsed
- **AND** the bad-take count tokenises that same folded string; with the fold applied, the two libraries' token counts are equal (a three-paragraph line with newlines and double spaces is 18 tokens unfolded and 13 folded, the stock library's count)
- Proved by `test_nanovllm_text_fold` and `test_voxcpm2_engine_counts_tokens_over_flattened_text` in `tests/test_voxcpm2_engine.py`.

### Requirement: VoxCPM2 encodes the clone's reference on every request and caches no latents

`VoxCPM2Engine` SHALL call the runtime's `encode_latents` on the saved WAV's bytes once per speech request that names a clone and SHALL NOT keep the result: no latent cache is built in this change, as the stock library also encoded its reference on every request.

#### Scenario: Reference alone is encoded once per request

- **WHEN** speech is requested twice with a clone that has no transcript
- **THEN** `encode_latents` is called once per request with the WAV's bytes (decoded by librosa, resampled to the encoder's 16 kHz, channels averaged) and `generate` receives `ref_audio_latents` and no `prompt_latents`
- Proved by `test_nanovllm_clone_reference_only`.

#### Scenario: Reference with a transcript is encoded once and passed twice

- **WHEN** speech is requested with a clone that has a transcript
- **THEN** `encode_latents` is called once and `generate` receives the same latents as both `ref_audio_latents` and `prompt_latents`, with `prompt_text` the stored transcript; the runtime counts the reference's tokens twice in this mode
- Proved by `test_nanovllm_clone_with_transcript`.

#### Scenario: The encoding's share of a clone request is measured

- **WHEN** the landing sends a clone request on the real runtime
- **THEN** it measures arrival to the first audio chunk and reports the encoding's share of the total; a latent cache is a later lane only if that share is material
- Verified at the landing.

### Requirement: A length refusal retries the cap ladder and ends in a 400 naming the bound

When the runtime refuses a request's length — its error text containing `Request may exceed max_model_len` or `Prompt is too long for max_model_len`, matched by substring and never by Python type — the engine SHALL resubmit at the next rung of the fixed ladder 4096, 3840, 3584, 3072, 2560, 2048, 1536, 1024, 512 and use the first rung accepted; nothing has been generated. If no rung is accepted, the route SHALL answer 400 with the refusal sentence alone and the engine MUST stay `ready`.

#### Scenario: Longest request completes by model stop at the cap

- **WHEN** an English-language request at the 4,096-character API cap is synthesised on a fake runtime that completes after a number of patches below `max_generate_length` (863 tokens + 4096 = 4959 ≤ 8192: the ladder does not engage)
- **THEN** the engine passes `max_generate_length=4096` to the runtime and the take completes normally, by the model's own stop, its patch count below the cap
- **AND** at the landing the same request on the real engine is answered 200 and completes by the model's own stop
- Proved by `test_nanovllm_longest_request_model_stop`.

#### Scenario: Cap ladder

- **WHEN** speech is requested on a fake runtime whose `generate` raises a `RuntimeError` whose text contains `Request may exceed max_model_len` (the real shape: `ValueError: ` then the sentence, ending `…or increase max_model_len.`) when called with `max_generate_length=4096` and accepts the request at `3840`
- **THEN** exactly one generation runs, at `max_generate_length=3840`; the response is a normal 200; the engine's log names the cap that was used, and the response does not
- **AND** when a take's natural length exceeds the rung it ran with, it is cut at the rung with no error and the log records that the patch count equalled the cap; when every rung is refused, the answer is 400 with the refusal sentence alone — the last line of the runtime's `ValueError` text, never its traceback — and the engine stays `ready` (the spec names no test for the exhausted ladder; the engine slice adds it beside this one)
- **AND** at the landing Japanese text at the cap (a 4,445-token prompt; 4,445 + 4,096 = 8,541 > 8,192; rung 3,840 also refused, 8,285 > 8,192) runs at rung 3,584 (8,029 ≤ 8,192), and the record names the rung and the patch count
- Proved by `test_nanovllm_cap_ladder`.

#### Scenario: Both refusals are reachable through the API

- **WHEN** a clone's transcript is long enough to exhaust the ladder, and then long enough to trip the prompt-alone check (the transcript has no length limit at the API, and the runtime counts the reference's tokens twice in that mode)
- **THEN** each request ends in 400 with the engine `ready`, where the stock library's own cache raised `ValueError("KV cache is full")` after minutes of compute — a 500
- Proved by the ladder tests with a fake; the landing's Japanese-at-cap request is the real run.

### Requirement: An abandoned stream ends its generation before the engine lock is released

`VoxCPM2Engine` SHALL drive the runtime's worker-facing async generator on the wrapper's own loop, one `run_until_complete(__anext__())` per chunk, and on abandonment — `GeneratorExit`, the consumer's own exception or an explicit `close()` — SHALL run that generator's `aclose()` to completion on the same loop before releasing its lock; if `aclose()` raises, it SHALL drain the generator first. The runtime's sync `generate`, which closes nothing, MUST NOT be the path the engine iterates.

#### Scenario: Stream abandonment

- **WHEN** the consumer closes the stream mid-generation (an SSE disconnect or the buffer cap's close) on a fake runtime that simulates the worker-facing async generator
- **THEN** `aclose()` is called on the async generator before the engine lock is released, and no second generation can start while the first is alive
- **AND** a fake whose `aclose()` raises is drained to its end before the lock is released
- Proved by `test_nanovllm_stream_abandonment`.

#### Scenario: A real stream abandoned mid-generation leaves the worker idle

- **WHEN** the landing abandons a real stream mid-generation
- **THEN** the engine's log records `"VoxCPM2 cancel acknowledged for seq_id {seq_id}"` before the lock is released and the next request starts with no sequence alive; the cancel was acknowledged in 201 ms at context 4096 and 144 ms at 8192, measured once on 2026-11-28
- Verified at the landing.

### Requirement: A dead worker tears the engine down and the next request reloads

When the runtime's worker process dies during a generation, the VoxCPM2 speech path SHALL recognise the runtime's dead-worker error (a `RuntimeError` subclass, imported inside the handler so a fake can stand in through `sys.modules`) before the generic failure handler, stop what is left of the pool, log the exit code at ERROR level and set the state `not_loaded` with that reason; the request itself SHALL answer the fixed 500 and the next request SHALL reload through the lazy-load path.

#### Scenario: Dead worker

- **WHEN** speech is requested mid-generation on a fake runtime whose `generate` raises the link's dead-worker error (`nanovllm_voxcpm/utils/worker_link.py:55`, a `RuntimeError` subclass; the engine imports the class inside the handler and checks for it before the generic handler)
- **THEN** the response is 500 with the fixed body for this request; the pool's `stop()` is called; `voxcpm2_state` is `not_loaded`; the exit code is logged at ERROR level; the next request reloads through the lazy-load path
- Proved by `test_nanovllm_dead_worker`.

#### Scenario: A dead worker measured on the real runtime

- **WHEN** the worker is SIGKILLed mid-generation on the real runtime
- **THEN** the error reaches the caller 0.317 s after the kill (exitcode −9); `stop()` returns in 0.09 s with `loop=None`; free device memory reads 126.94 GB; a fresh engine loaded in the same process generates 22 patches in 3.14 s
- Measured once on 2026-11-28 (`out/nv-deadworker-probe.log`); the landing repeats it.

#### Scenario: A dead worker at load time

- **WHEN** the worker dies before init
- **THEN** `wait_for_ready` raises the same error and the load failure path maps it to the `error` state as usual
- Proved by `test_voxcpm2_load_failure_sets_error` in `tests/test_voxcpm2_api.py` with a fake loader raising the dead-worker error.

### Requirement: VoxCPM2 generates one sequence at a time

In this change the engine SHALL run one sequence at a time under its lock and the shared TTS lock; batching through the runtime's async pool is a later lane. The load call's `max_num_seqs` is 16 although never more than one sequence is alive.

#### Scenario: Two concurrent requests never overlap

- **WHEN** two speech requests, one-shot or streamed, arrive together
- **THEN** at most one generation is in flight at any moment and both answer 200
- Proved by `test_shared_tts_lock_serialises_both_engines` in `tests/test_voxcpm2_api.py`, `test_voxcpm2_seeding_atomic` and `test_two_concurrent_streams_serialised` in `tests/test_tts_streaming.py`.

### Requirement: src never imports the runtime at module import time

`src/` SHALL import `nanovllm_voxcpm` and `torch` only inside function bodies (`VoxCPM2Engine.__init__`, the startup check and the loader), never at module import time, because CI and the CPU build run without the `tts-voxcpm` extra; the runtime's own import of `flash_attn` therefore runs inside the server process at the startup availability check or inside the loader thread, never at `import speakeasy`.

#### Scenario: the runtime is not imported at module import time

- **WHEN** `import speakeasy.engines` and `import speakeasy.server` have run with `sys.modules` clean of the runtime
- **THEN** `nanovllm_voxcpm` is not in `sys.modules`, and neither are `aiter` and `flash_attn`
- Proved by `test_engines_do_not_import_voxcpm_at_import_time` in `tests/test_voxcpm2_engine.py`, rewritten to the runtime's name, and by `tests/test_server.py` importing the app with no extras installed.

### Requirement: The tts-voxcpm extra declares the runtime by release and its two git dependencies by commit

The `tts-voxcpm` extra SHALL declare exactly three packages — `nano-vllm-voxcpm==2.0.5` from PyPI, `aiter` from `ROCm/aiter` and `flash-attention` from `ROCm/flash-attention`, each by full commit hash — and MUST be the only extra (no dependency group, no second extra). `uv.lock` SHALL be the single pin of record, `torchcodec` MUST stay out through the existing `sys_platform == 'never'` override, and no existing pin (`torch`, `triton`, `transformers`, `torchaudio`, `soundfile`) MAY move.

#### Scenario: The extra adds the three packages and re-pins nothing

- **WHEN** `uv export --frozen` is run for each accelerator extra with `--extra tts` and again with `--extra tts-voxcpm`
- **THEN** the second lists `nano-vllm-voxcpm==2.0.5` (PyPI wheel sha256 `ae37a585df30d6d708d56c224e7cd9050868462d1203a9e2e92432c2d4193174`, source tag `v2.0.5` = commit `38a8c11bc851d06e09234f2d0176ea51a4211d39`), `aiter` at `ab79c49e29aac5fcf765b6027dff6da7e2781170` and `flash-attention` at `aae6770da7dfd2bafd57d2d0ee3d1428b62f4334`, each with its resolved tree; every pin of the first export is unchanged; `voxcpm==` appears nowhere; `torchcodec` appears only with the `never` marker
- **AND** the no-extras export still lists a `torch==...+cpu` wheel and no GPU stack
- **AND** `uv lock --dry-run` shows zero existing pinned versions changed
- Proved by `test_voxcpm2_extra_excludes_supply_chain_leaks` (rewritten) and `test_no_extras_resolves_to_the_cpu_build` in `tests/test_lock_default.py`.

#### Scenario: No shim and no second way to install

- **WHEN** `pyproject.toml` and the two Dockerfiles are read
- **THEN** there is one extra named `tts-voxcpm`, no `tts-voxcpm-nanovllm`, no `uv pip --no-deps` in either image, and no module that re-exports `flash_attn`: the fork installs the import name `flash_attn` itself, the name the runtime imports, and a shim re-exporting from `flash_attn_2` would raise `ImportError`
- **AND** the rocm image installs the extra with `uv sync --frozen` and nothing else
- Proved by `tests/test_images.py` and `tests/test_lock_default.py` staying green; the three-module import inside the rocm image is the image slice's proof.

### Requirement: The rocm image builds the runtime behind its flags with a compiler and caches on the model volume

`Dockerfile.rocm` SHALL set `AITER_TRITON_ONLY=1`, `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`, `AITER_USE_SYSTEM_TRITON=1`, `FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE` and `FLASH_ATTENTION_USE_SYSTEM_AITER=TRUE` as `ENV` before any import, SHALL install a C compiler, and SHALL point `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` at `/models/.cache/` on the model volume so kernel compilation survives container recreation. The same flags MUST be in effect when the lock is made.

#### Scenario: The five flags are set before any import

- **WHEN** `Dockerfile.rocm` is read
- **THEN** the five `ENV` lines are present, the two load-bearing ones (`AITER_TRITON_ONLY=1`, read at `aiter/__init__.py:64`, and `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`, read at `flash_attn/flash_attn_interface.py:12`) before any import that reads them
- **AND** without `AITER_TRITON_ONLY=1` an import that touches `aiter/jit` dies with `RuntimeError("ROCm version file not found")`
- Proved by `tests/test_images.py` extended to the flags; the import itself by the image slice's build.

#### Scenario: The lock is made with the flags

- **WHEN** `uv lock` runs
- **THEN** `AITER_TRITON_ONLY=1` is set, because aiter's `setup.py:40` switches its declared `install_requires` on it and a lock made without it resolves a different tree than the image installs
- Proved by `uv lock --dry-run` in a clean worktree with the flag set.

#### Scenario: A C compiler answers

- **WHEN** `gcc --version` runs inside the rocm image
- **THEN** it answers with a version string: Triton's launcher stubs and inductor need one at runtime, and the runtime stage today ships only `libgomp1` and `libstdc++6`
- Proved by the image slice's build check.

#### Scenario: The caches survive a container recreation

- **WHEN** a container is recreated and the model is loaded for the first time
- **THEN** the first load is in the warm range (22 to 24 s, against 65 to 108 s cold) and the Triton and inductor caches exist under `/models/.cache/`
- Verified at the landing.

### Requirement: The suite fakes the runtime and never imports it

No test SHALL import `nanovllm_voxcpm`, `aiter` or `flash_attn`; the engine, the loader's import and the dead-worker error SHALL be faked through `sys.modules`, so the suite passes with no extras installed, as CI's test job runs it.

#### Scenario: The suite is green with no extras

- **WHEN** `UV_PROJECT_ENVIRONMENT="$PWD/.venv-ci" uv sync --frozen --all-groups && UV_PROJECT_ENVIRONMENT="$PWD/.venv-ci" uv run --frozen pytest tests/ -q` runs in a clean worktree
- **THEN** the suite passes with no GPU, no model download and no import of the runtime or its two dependencies
- Proved by that gate line (the record at `main` is 391 passed; the rewritten suite's count is the landing's).

### Requirement: The landing measures the runtime's memory, load time, speed and clone cost by a fixed method

The landing SHALL record, on the built rocm image: device memory before load, after load and after unload (`torch.cuda.mem_get_info()`); warm and cold load time (`time.monotonic()` around `from_pretrained`); speed by the bracketed window (nano, reference, nano; the three spike takes and seed; the regime named); a clone request's arrival to its first audio chunk; and the process census (`docker top`) before load, after load and after unload.

#### Scenario: Unload returns device memory to the pre-load baseline

- **WHEN** the landing reads `torch.cuda.mem_get_info()` before load, after load and after an idle unload
- **THEN** it reports the rise across load and the drop after unload, the free memory returning to the pre-load baseline (the probe: 10.25 GB used across load at context 4096, 10.26 GB at 8192, 126.94 GB free after `stop()`), and `docker top <container> -o pid,args` after the unload shows no worker process left
- Verified at the landing.

#### Scenario: Load time, warm and cold

- **WHEN** the landing brackets `VoxCPM.from_pretrained` with `time.monotonic()`
- **THEN** it reports the warm-cache time (model in the HF cache, Triton and inductor caches warm from the model volume) and the cold-cache time if available; measured once on 2026-11-28 with warm compile caches on a loaded host: 55.6 s at context 4096, 53.6 s at 8192 (the spike's quiet host: 22 to 24 s warm, 65 to 108 s cold)
- Verified at the landing.

#### Scenario: Speed by the bracketed window

- **WHEN** the landing runs the three takes and the seed of spike 005/006 (short, 44 chars; medium, 95; long, 215) as nano, reference, nano
- **THEN** it compares only when the two nano runs agree within 10%, names the regime the host was in (idle, sustained load, heavy load), and names where the reference leg ran
- Verified at the landing.

#### Scenario: The process census

- **WHEN** the landing runs `docker top <container> -o pid,args` before load, after load and after unload
- **THEN** it records every process belonging to the container at each point; after load the design expects the server, one worker process and torch.compile's inductor worker (the last inferred from the spike), and after unload only the server
- Verified at the landing.

## MODIFIED Requirements

### Requirement: VoxCPM2 generates one take with fixed library arguments

`VoxCPM2Engine` SHALL generate each take through the runtime's `generate` with `target_text` the folded request text, `cfg_value` equal to the request's `cfg` (2.0 when null), `seed` the request's seed, `max_generate_length=4096` and `temperature=1.0`; the ten diffusion steps are fixed at load. `synthesize` SHALL return the concatenated float32 chunks at the engine's sample rate with the elapsed seconds, and MUST consume the runtime only through its generator.

#### Scenario: engine generates plain speech

- **WHEN** `generate`-equivalent `synthesize(text, reference=None, prompt_text=None, cfg=2.0, seed=None)` is called on a fake engine
- **THEN** the runtime's `generate` is called once with `target_text` the folded text (the fold is its own requirement), `cfg_value=2.0`, `seed=None`, `max_generate_length=4096` and `temperature=1.0`, with neither `prompt_latents` nor `ref_audio_latents`, on a runtime loaded with ten diffusion steps
- **AND** the result is `(audio, elapsed)`: float32 audio and a non-negative number of seconds; a normal take is returned, a bad one raises (see the bad-take requirement)
- **AND** the runtime is consumed only through its generator; there is no whole-take entry point to call
- Proved by `test_voxcpm2_engine_generates` in `tests/test_voxcpm2_engine.py`, rewritten against a fake runtime.

#### Scenario: synthesize is the take the stream yields, concatenated

- **WHEN** the fake runtime's streamed chunks and a whole-take result it could offer disagree on purpose
- **THEN** `synthesize` returns the chunks concatenated, sample for sample equal to what the streaming path concatenates for the same seed
- **AND** the whole-take entry point is not called
- Proved by `test_voxcpm2_synthesize_is_the_concatenated_stream` in `tests/test_voxcpm2_engine.py`, rewritten against a fake runtime, and by `test_nanovllm_stream_take_equivalence` (asserting `np.max(np.abs(streamed - non_streamed)) <= 1 / 32768`).

#### Scenario: An empty stream is an empty take

- **WHEN** the runtime yields no chunk
- **THEN** `synthesize` returns an empty float32 array and the elapsed seconds, not an exception
- Proved by `test_voxcpm2_synthesize_empty_stream_is_an_empty_take` in `tests/test_voxcpm2_engine.py`, rewritten against a fake runtime.

#### Scenario: cfg reaches the library as cfg_value

- **WHEN** `synthesize("Hi", cfg=3.5)` is called
- **THEN** the runtime call carries `cfg_value=3.5`
- Proved by `test_voxcpm2_engine_cfg_reaches_library` in `tests/test_voxcpm2_engine.py`, rewritten against a fake runtime.

### Requirement: VoxCPM2 refuses a bad take instead of letting the library retry

`VoxCPM2Engine` SHALL compute a finished take's audio-patch count as `floor(audio_seconds / 0.16)` (0.16 s is the model's patch duration) and its text-token count with the model's tokenizer over the same folded text it hands the runtime, and SHALL raise `BadTake` when `patches >= 6 * tokens`. A bad take MUST NOT be retried silently or returned as audio.

#### Scenario: Six audio patches per text token is the bad-take boundary

- **WHEN** a take of 23 patches is generated for a text of four tokens
- **THEN** the take is returned
- **AND** when the take is 24 patches for the same four tokens (`24 >= 6 * 4`), `BadTake` is raised
- Proved by `test_voxcpm2_engine_bad_take_boundary` in `tests/test_voxcpm2_engine.py`, rewritten against a fake runtime, and by `test_nanovllm_bad_take_503` at the route.

#### Scenario: Tokens are counted over the flattened text

- **WHEN** the request text is `"a\n  b\tc"`
- **THEN** the tokenizer receives `"a b c"` — newlines and whitespace runs collapsed to one space, the fold the engine applies before the runtime sees the text (the runtime itself applies none)
- Proved by `test_voxcpm2_engine_counts_tokens_over_flattened_text` in `tests/test_voxcpm2_engine.py`, rewritten against a fake runtime.

### Requirement: VoxCPM2 builds the library's reference arguments from the clone's transcript

`VoxCPM2Engine` SHALL encode a clone's stored WAV bytes through the runtime's `encode_latents` and pass the result as `ref_audio_latents`, and additionally as `prompt_latents` with `prompt_text` set to the stored transcript when the clone has one (transcript-assisted cloning). It MUST NOT send `prompt_latents` without `prompt_text`, MUST hand the runtime no file path, and MUST send none of the three for the `default` voice.

#### Scenario: A clone with a transcript goes in as reference and continuation audio

- **WHEN** `synthesize("Hi", reference="/voices/voxcpm2/clone-a.wav", prompt_text="words")` is called
- **THEN** the runtime call carries `prompt_latents`, `prompt_text` and `ref_audio_latents`, the two latents equal (one `encode_latents` call on the WAV's bytes)
- Proved by `test_voxcpm2_engine_reference_with_transcript` in `tests/test_voxcpm2_engine.py`, rewritten against a fake runtime, and by `test_nanovllm_clone_with_transcript`.

#### Scenario: A clone without a transcript goes in as reference audio alone

- **WHEN** `synthesize("Hi", reference="/voices/voxcpm2/clone-a.wav")` is called
- **THEN** the runtime call carries `ref_audio_latents` and neither `prompt_latents` nor `prompt_text`
- **AND** a plain call carries none of the three keys
- **AND** across plain, reference-only and transcript-assisted calls, `prompt_latents` and `prompt_text` are always present together or absent together
- Proved by `test_voxcpm2_engine_reference_without_transcript`, `test_voxcpm2_engine_plain_has_no_reference` and `test_voxcpm2_engine_never_prompts_without_prompt_text` in `tests/test_voxcpm2_engine.py`, rewritten against a fake runtime, and by `test_nanovllm_clone_reference_only`.

#### Scenario: clone voice with transcript → continuation mode

- **WHEN** speech is called with the id of a VoxCPM2 clone saved with a transcript
- **THEN** the route hands the engine the clone's WAV path as `reference` and the stored transcript as `prompt_text`, so the runtime receives `prompt_latents`, `prompt_text` and `ref_audio_latents` all set
- Proved by `test_voxcpm2_clone_with_transcript` in `tests/test_voxcpm2_api.py`.

#### Scenario: clone voice without transcript → reference-only mode

- **WHEN** speech is called with the id of a clone stored with `transcript: null`
- **THEN** the route hands the engine the WAV path as `reference` and `prompt_text` `None`, so the runtime receives only `ref_audio_latents`
- Proved by `test_voxcpm2_clone_without_transcript` in `tests/test_voxcpm2_api.py`.

### Requirement: VoxCPM2 unload drops the model and releases accelerator memory

`VoxCPM2Engine.unload()` SHALL stop the runtime's pool first (`SyncVoxCPM2ServerPool.stop()`: the worker process exits and the wrapper's asyncio loop closes), then drop the model reference, call `torch.cuda.empty_cache()` and run `gc.collect()`. The caller MUST hold the TTS lock while it runs: the engine does not serialise `unload` against `synthesize` itself.

#### Scenario: engine unload

- **WHEN** `unload()` is called on a constructed engine
- **THEN** the pool's `stop()` ran once, the model reference is `None`, `torch.cuda.empty_cache()` ran once and `gc.collect()` ran once
- Proved by `test_voxcpm2_engine_unload` in `tests/test_voxcpm2_engine.py`, rewritten against a fake runtime, and by `test_nanovllm_idle_unload` through the idle timer (the loop closed, the state `not_loaded`); the device memory and the process census after an unload are the landing's measurement.

#### Scenario: Unload and reload twice

- **WHEN** the engine is loaded, unloaded, a speech request arrives, unloaded again, and a speech request arrives
- **THEN** each request succeeds and the engine is functional after each reload — `stop()` leaves the process able to construct a fresh runtime
- **AND** at the landing the same cycle runs on the real GPU and each take is valid audio
- Proved by `test_nanovllm_unload_reload_cycle`.

### Requirement: Both images install the VoxCPM2 extra and import it in their sanity step

`Dockerfile.cuda` and `Dockerfile.rocm` SHALL add `--extra tts-voxcpm` beside `--extra tts` on both `uv sync` lines and SHALL import the runtime (`nanovllm_voxcpm`) in the sanity step, CPU-only, and no longer import `voxcpm`; the cuda image obtains the runtime through the runtime's own platform. No `uv sync` MAY follow the source-built CTranslate2 wheel in `Dockerfile.rocm`.

#### Scenario: Both images carry the extra and import the engine

- **WHEN** the two Dockerfiles are read
- **THEN** each has exactly two `uv sync` lines, every one carrying its accelerator extra, `tts` and `tts-voxcpm`
- **AND** each sanity step imports `nanovllm_voxcpm` and neither imports `voxcpm`; in the rocm image, with its flags in effect, `python -c "import aiter; import flash_attn; import nanovllm_voxcpm"` succeeds
- **AND** inside the cuda image, CPU-only, the runtime imports — no NVIDIA device has run it
- **AND** no `uv sync` follows the `ct2-wheel` install in `Dockerfile.rocm`
- Proved by `test_each_sync_line_carries_both_extras`, `test_sanity_step_imports_the_engine_and_pins_its_version` and `test_rocm_syncs_before_it_replaces_the_ctranslate2_wheel` in `tests/test_images.py`, rewritten to the runtime's import; the builds are the image slice's proof.

### Requirement: A seed and its generation run as one pair under the TTS lock

The seed and the generation it seeds SHALL run as one pair under `tts_lock`: the seed reaches the runtime inside the generation the lock covers, so two concurrent seeded requests are never interleaved.

#### Scenario: voxcpm2 seeding is under the shared lock

- **WHEN** two concurrent seeded VoxCPM2 requests are made with a stub recording when it runs relative to the lock
- **THEN** each seeded `generate` runs under `tts_lock` as one pair: at most one inference in flight, and every seed reaches the runtime while `tts_lock` is held
- Proved by `test_voxcpm2_seeding_atomic` in `tests/test_voxcpm2_api.py`.

### Requirement: VoxCPM2 speech runs the locked protocol

A VoxCPM2 speech request SHALL trigger the load (single flight), pass the gate without a lock, acquire `tts_lock`, re-check the engine under it, generate, map `BadTake` to the fixed 503 and an exhausted length refusal to its 400, bump `voxcpm2_last_used`, release, and encode outside the lock. Only a good take flows to encoding; a `FileNotFoundError` raised as the engine reads the clone's WAV is the unknown-voice 400; any other engine failure is a 500 with a fixed body.

#### Scenario: clone deleted between resolution and library call

- **WHEN** speech is called with a clone whose `exists` passes but whose `.wav` is missing, so the engine raises `FileNotFoundError` as it reads the reference
- **THEN** the response is 400 `unknown voice '<id>' for voxcpm2; use 'default' or a saved clone: ...`, never a 500
- Proved by `test_voxcpm2_clone_deleted_before_library_call` in `tests/test_voxcpm2_api.py`.

### Requirement: VoxCPM2 starts disabled when its setting is off or the extra is missing

At startup, when `SPEAKEASY_TTS_VOXCPM_ENABLED` is false, or when the runtime's module `nanovllm_voxcpm` cannot be imported (the startup check imports it), the state SHALL be `disabled`, no clone store and no timer thread are created, and the engine is unlisted: absent from `GET /v1/models`, so a speech or clone-create request naming it answers the unknown-model 404; clones absent from the voice listing; readiness `"voxcpm2": "disabled"`. Reverb's `start_tts()` MUST NOT touch VoxCPM2.

#### Scenario: Disabled by the setting

- **WHEN** `start_voxcpm2()` runs with `tts_voxcpm_enabled` false
- **THEN** the state is `"disabled"`, no store is created and no thread is started
- Proved by `test_voxcpm2_disabled_when_setting_false` in `tests/test_voxcpm2_api.py`.

#### Scenario: Disabled when the import is missing

- **WHEN** `start_voxcpm2()` runs with the setting true but `import nanovllm_voxcpm` raising
- **THEN** the state is `"disabled"`, no store is created and no thread is started
- **AND** the engine is unlisted, so a speech or a clone-create request naming it answers the unknown-model 404, and no 503 is built for it
- **AND** the server log names the module that failed to import
- Proved by `test_voxcpm2_disabled_when_import_missing`, `test_models_omits_voxcpm2_when_import_missing` and `test_voxcpm2_unlisted_when_import_missing_is_404` in `tests/test_voxcpm2_api.py` (the last two written by the engine slice).

### Requirement: VoxCPM2 503 bodies are fixed per state

The 503 bodies SHALL be fixed strings naming the model and its state and nothing else about the backend: `not_loaded` and `loading` → `voxcpm2 is still loading`; `error` → `voxcpm2 encountered an error and is unavailable`. A disabled engine is unlisted and never reaches a route. No runtime, package, install command, setting name, weight size or exception text SHALL reach a client; the detail goes to the server log. The bad-take body is its own requirement.

#### Scenario: 503, 401 states

- **WHEN** speech is called with `model=voxcpm2` in `not_loaded`, `loading` or `error`
- **THEN** each answers 503 with the correct fixed message for its state
- **AND** with the engine disabled, by configuration or by a runtime that does not import, the model is unlisted, so the answer is the unknown-model 404 (see "voxcpm2 disabled → absent from listing, speech/clone 404")
- **AND** with an API key configured and none sent, the response is 401
- Proved by `test_voxcpm2_speech_503_401` in `tests/test_voxcpm2_api.py`.

#### Scenario: The 503 body per state, byte-exact

- **WHEN** `voxcpm2_unavailable()` builds the 503 for `not_loaded`, `loading` and `error` while `voxcpm2_error` holds a leaked detail
- **THEN** each body is exactly `{"error": {"message": <that state's fixed string>}}`, contains no part of the detail, and names no runtime, package, install command, setting or weight size
- **AND** in `ready` no 503 is built
- Proved by `test_voxcpm2_503_body_per_state` and `test_voxcpm2_503_is_none_when_ready` in `tests/test_voxcpm2_api.py`, the first with its expected strings changed.

### Requirement: No exception text reaches a client body

Every VoxCPM2 error body SHALL be a fixed string per state; exception text (`voxcpm2_error`, a decoder failure, an engine failure, a worker's traceback) MUST be logged and never returned. One named exception: a length refusal that exhausts the cap ladder answers 400 with the runtime's refusal sentence alone. Any other engine failure that is neither a bad take nor a vanished clone is a 500 with the fixed body `voxcpm2 failed to generate speech`.

#### Scenario: No exception text in a speech error body

- **WHEN** the engine raises `RuntimeError("boom <secret path>")` during a speech request, a dead worker's traceback included
- **THEN** the response is 500 (or 503) with a fixed body that contains neither `boom` nor the secret
- Proved by `test_no_exception_text_in_voxcpm2_error_bodies` in `tests/test_voxcpm2_api.py`; the loader half by the scenario "load failure sets error, no auto-retry"; the dead worker by `test_nanovllm_dead_worker`; the one 400 that carries a runtime sentence by the cap-ladder requirement's scenario.

### Requirement: GET /v1/models lists TTS engine ids by configuration

`GET /v1/models` SHALL list `reverb-tts` whenever `SPEAKEASY_TTS_ENABLED` is true and `voxcpm2` whenever `SPEAKEASY_TTS_VOXCPM_ENABLED` is true and the engine did not start disabled (a runtime that does not import leaves it unlisted), after the transcription ids and never by load state, each as `{"id": "<engine-id>", "object": "model", "created": 0, "owned_by": "speakeasy"}`. A listed engine that is not ready keeps its 503s.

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

## REMOVED Requirements

### Requirement: VoxCPM2 constructs the library with fixed loader arguments

**Reason**: The stock library's construction — `VoxCPM.from_pretrained(model, load_denoiser=False, optimize=False, device=...)`, the `auto` → `None` device rule and the sample rate read from `tts_model` — goes with the library. The engine constructs the nano-vLLM runtime instead, under the requirement "VoxCPM2 loads the nano-vLLM runtime with fixed arguments"; the runtime takes no `device`, `load_denoiser` or `optimize` argument, so the device-of-auto scenario has no successor.
**Migration**: No caller changes: `VoxCPM2Engine(model, device)` keeps its signature and the server constructs it as before. `test_voxcpm2_engine_constructor_args` and `test_voxcpm2_engine_device_auto_passes_none` in `tests/test_voxcpm2_engine.py` are rewritten against a fake runtime (the second folded into the first).

### Requirement: VoxCPM2 disables cuDNN only on a HIP build

**Reason**: The change replaces every line of the engine's body with the runtime and states no cuDNN handling for it; the model runs in the runtime's worker process, which the engine's constructor no longer configures. No requirement replaces it: if the runtime's worker turns out to need MIOpen's find mode disabled, that is a requirement the owner has not stated.
**Migration**: `test_voxcpm2_cudnn_disabled_on_hip` in `tests/test_voxcpm2_engine.py` goes with it.

### Requirement: VoxCPM2 seeds the take under its lock

**Reason**: The runtime takes the seed as a request argument and the engine no longer seeds torch's global generator; the stock library's `torch.manual_seed` call goes with the library. Replaced by "VoxCPM2 passes the request's seed to the runtime".
**Migration**: `test_voxcpm2_engine_seeds` in `tests/test_voxcpm2_engine.py` and `test_voxcpm2_streaming_seeds_under_the_lock` in `tests/test_tts_streaming.py` are rewritten to assert the seed the fake runtime receives.

### Requirement: src never imports voxcpm at module import time

**Reason**: `voxcpm` is deleted from the project; the rule now guards the runtime's module and the two packages it imports at import time. Replaced by "src never imports the runtime at module import time".
**Migration**: `test_engines_do_not_import_voxcpm_at_import_time` in `tests/test_voxcpm2_engine.py` is rewritten to assert `nanovllm_voxcpm` is absent from `sys.modules`.

### Requirement: The VoxCPM2 extra changes no existing pin and excludes ten packages

**Reason**: The `voxcpm` dependency and the nine lock overrides that existed only for its metadata are deleted; `torchcodec` stays out through the existing override because it also harms the runtime. The extra's content is the runtime and its two git pins. Replaced by "The tts-voxcpm extra declares the runtime by release and its two git dependencies by commit".
**Migration**: `tests/test_lock_default.py` — the `SUPPLY_CHAIN_LEAKS` tuple and the assertion that the extra adds `voxcpm==` go; the test asserts `nano-vllm-voxcpm==` and the two git pins instead, and `test_no_extras_resolves_to_the_cpu_build` stays as it is.
