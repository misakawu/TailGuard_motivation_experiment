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

## Reproducible test and preparation environment

The `dev` and `asset-prep` services install the pinned preparation and test
dependencies from `docker/requirements.txt`, including Python 3 tooling,
Transformers/tokenizer support, NumPy, safetensors, OpenCV, and pytest. Track A
and Track B install their own runtime lists and pytest from
`docker/requirements.track_a.txt` and `docker/requirements.track_b.txt` on top
of the NVIDIA L4T PyTorch image. PyTorch/CUDA is supplied by that base image;
it is intentionally not installed from the public PyPI index.

Build and run the host-independent test check with:

```bash
docker compose build dev
docker compose run --rm --entrypoint python3 dev -m pytest workspace/tests
docker compose config -q
```

The asset preparation image uses the same base dependency set:

```bash
docker compose build asset-prep
docker compose run --rm --entrypoint python3 asset-prep -c \
  'import transformers, safetensors, numpy; print(transformers.__version__)'
```

Track images additionally require the immutable `KVPRESS_COMMIT` or
`LMCACHE_COMMIT` build argument described above. Track A's final tool image is
`tailguard-experiment:track-a-small-v1`; its zstandard and Matplotlib layer is
after the locked PyTorch/KVPress layers so tool changes can reuse the expensive
runtime layers. Track A builds run on the target Jetson with NVIDIA Container
Toolkit available and stop before a cold build if the required root/SSD space
or cache mount is unavailable.

Track A defaults to `/mnt/ssd/misakawu/baseline_experiment/data` for inputs,
`/mnt/ssd/misakawu/baseline_experiment/data/models` for read-only model
weights, `/home/misakawu/work/results` for results, and
`/mnt/ssd/tailguard-track-a-cache` for writable downloads and compiler caches.
Override these with the matching variables in `.env`. The wrapper runs `init`
on the host, dispatches `build` to `scripts/build_track_a.sh`, and runs all
other batch commands in `profile-eval`; only `prepare` makes `/data` writable.
Quanto's extension build directory is mounted separately under `/cache`.
The repository's `data` path is a local symlink to the SSD data directory;
source code remains in the Git workspace because it occupies about 1 MB.
