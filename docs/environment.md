# Environment

## Target

- Board: Jetson AGX Orin with unified memory
- Architecture: ARM64 (`aarch64`)
- Jetson Linux observed in this workspace: R36.5.2
- CUDA container base: NVIDIA L4T PyTorch R36.4.0, CUDA 12.6 family
- Model: `Qwen/Qwen2.5-7B-Instruct`, FP16

The host reports Jetson Linux R36.5.2. Container builds use the NVIDIA L4T PyTorch R36.4.0 image to provide the matching ARM64 PyTorch/CUDA stack. This compatibility must be confirmed by the Track A and Track B smoke runs on the board; it is not inferred from the tag alone.

## Immutable source revisions

Track A requires a full KVPress commit in `KVPRESS_COMMIT`. Track B requires a full LMCache commit in `LMCACHE_COMMIT`; vLLM is pinned to 0.8.5. Put the two values in a local `.env` file, which Git ignores. Do not use a branch name or floating tag for these variables.

Track B currently does not adapt vLLM/LMCache metrics into the required KV/offload event counters, and its 1 Hz system monitor is not yet joined to request windows. Missing request latency or memory-window values remain null; exact-offload results are rejected when mandatory telemetry is unavailable. Do not treat a generated Track B file as an accepted experiment until those adapters and the Orin smoke gate are verified against the pinned runtime.

```dotenv
KVPRESS_COMMIT=<40-character-commit>
LMCACHE_COMMIT=<40-character-commit>
```

Record the built image ID and repository revision before each run. Pass them to Compose so the environment record captures both, along with package versions, JetPack string, model and tokenizer hashes, and startup arguments.

```bash
GIT_REVISION="$(git rev-parse HEAD)" \
EXPERIMENT_IMAGE_DIGEST="$(docker image inspect tailguard-experiment:track-a --format '{{.Id}}')" \
docker compose run --rm profile-eval --backend transformers --profile full_transformers ...
```

## Image rotation

Build and validate `profile-eval`, record its image ID, then remove `tailguard-experiment:track-a` before building `vllm`. The `vllm` and `lmcache` services share the Track B image. Avoid `docker compose build` without a service name because that builds both tracks.

## Known execution limits

The host-side Python has no pytest, Transformers, vLLM, LMCache, or KVPress installed. Unit tests can run with Python's standard library; actual model and connector checks belong in the pinned container images. The local environment manifest must be written for each experiment run rather than treating this document as a run record.
