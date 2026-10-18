# TailGuardKV Motivation Experiment

Independent preparation workspace for the TailGuardKV motivation experiments on Jetson AGX Orin. The experiment compares KV profiles using a fixed Qwen2.5-7B-Instruct model, then replays measured profile outcomes against an Orin pressure trace.

## Repository layout

- `workspace/experiment/` contains experiment code and reproducible preparation tools.
- `workspace/tests/` contains unit tests.
- `data/` stores local datasets, model weights, and frozen manifests. Its contents are not committed.
- `results/` stores generated measurements and reports. Its contents are not committed.
- `docker/` and `compose.yaml` define the container environments.

## Track C measured replay

Track C is an offline replay of recorded profile measurements and resource
transitions. It does not call a model or estimate costs from per-MiB
constants. A missing profile measurement or resource transition stops the
trace immediately and preserves the replay state in a checkpoint. After the
measurement data is repaired, replay can resume from that checkpoint; the
trace, policy configuration, and measurements already consumed must remain
unchanged.

The container mounts datasets at `/data` and model files at `/models` read-only. Results are written to `/results`.

## Prepare assets

```bash
docker compose build asset-prep
docker compose run --rm --entrypoint python3 asset-prep -m experiment.prepare.download_assets --asset model
docker compose run --rm --entrypoint python3 asset-prep -m experiment.prepare.download_assets --asset topiocqa
docker compose run --rm --entrypoint python3 asset-prep -m experiment.prepare.download_assets --asset qrecc
docker compose run --rm --entrypoint python3 asset-prep -m experiment.prepare.download_assets --asset longbench
```

The downloader resolves the source revision, resumes partial files, checks available upstream SHA256 values, and writes a local asset manifest. `build_manifest` consumes a curated JSONL candidate file with the required sample, reference, evidence, and history-label fields:

```bash
docker compose run --rm --entrypoint python3 profile-eval -m experiment.prepare.build_manifest \
  --input /data/manifest_source.jsonl --tokenizer /models/qwen2.5-7b-instruct \
  --output /results/manifests/quality.jsonl
```

Prepare the SharedGPT background trace in two passes. First export candidates without `--target-ids`, review the local prompt text, then list the 20 reviewed session IDs in an ignored JSON file and rerun with that file. The final trace has 60 background sessions and the separate target file has 20 cases.

```bash
# Candidate inventory pass: inspect prompt_text in the local result and select 20 session_id values.
docker compose run --rm --entrypoint python3 profile-eval -m experiment.prepare.build_sharedgpt_trace \
  --trace-output /results/manifests/sharedgpt_candidates.jsonl \
  --target-output /results/manifests/empty_targets.jsonl

# Freeze pass after writing the reviewed IDs as a JSON string array.
docker compose run --rm --entrypoint python3 profile-eval -m experiment.prepare.build_sharedgpt_trace \
  --target-ids /data/sharedgpt_target_ids.json \
  --trace-output /results/manifests/sharedgpt_background.jsonl \
  --target-output /results/manifests/sharedgpt_targets.jsonl
```

## Build and run

Set `KVPRESS_COMMIT` and `LMCACHE_COMMIT` to full immutable upstream commit IDs in the local environment before building. Build one track at a time. Track A smoke data must contain exact 2K and 8K prompts, with two greedy repetitions per profile.

```bash
./scripts/build_track_a.sh
export GIT_REVISION="$(git rev-parse HEAD)"
export EXPERIMENT_IMAGE_DIGEST="$(docker image inspect tailguard-experiment:track-a --format '{{.Id}}')"
for profile in full_transformers quantized_cache_4bit snapkv_keep_50 snapkv_keep_20 streamingllm_keep_20; do
  docker compose run --rm profile-eval --backend transformers --profile "$profile" --manifest /results/manifests/smoke.jsonl --output /results/smoke/track_a.jsonl
done
docker compose run --rm profile-eval --check-smoke --manifest /results/manifests/smoke.jsonl \
  --output /results/smoke/track_a.jsonl
docker image inspect tailguard-experiment:track-a --format '{{.Id}}'
docker image rm tailguard-experiment:track-a
```

Then build and run Track B. The exact-offload run requires the FullKV output file and stops with an error if output token IDs differ.

```bash
./scripts/build_track_b.sh
export GIT_REVISION="$(git rev-parse HEAD)"
export EXPERIMENT_IMAGE_DIGEST="$(docker image inspect tailguard-experiment:track-b --format '{{.Id}}')"
docker compose run --rm vllm --backend vllm --profile vllm_full \
  --manifest /results/manifests/smoke.jsonl --trace /results/manifests/sharedgpt_background.jsonl \
  --output /results/smoke/vllm_full.jsonl
docker compose run --rm lmcache --backend lmcache --profile lmcache_exact_offload \
  --manifest /results/manifests/smoke.jsonl --trace /results/manifests/sharedgpt_background.jsonl \
  --full-reference /results/smoke/vllm_full.jsonl --output /results/smoke/lmcache_exact.jsonl
docker image inspect tailguard-experiment:track-b --format '{{.Id}}'
```

## Development

```bash
./scripts/up.sh
PYTHONPATH=workspace python3 -m pytest workspace/tests
docker compose config
```

The `dev` service is the default Compose workload. Track A, Track B, and asset preparation are opt-in services (`profile-eval`, `vllm`/`lmcache`, and `asset-prep` respectively), so a default development startup does not build or start experiment tracks. Build each track explicitly and remove the Track A image before building Track B.

The code and environment definitions are available, but asset downloads, image builds, and 2K/8K Orin smoke gates must be recorded before the repository can claim experimental readiness. Do not add downloaded data, model weights, credentials, or generated results to Git.
