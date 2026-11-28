# Frozen manifest generation

Run all preparation commands in the `asset-prep` Compose service. The service mounts host `data/` read-write at `/data` and the downloaded model at `/models`.

```bash
docker compose build asset-prep
docker compose run --rm --entrypoint python3 asset-prep \
  -m experiment.prepare.build_candidates \
  --data-root /data --output /data/manifest_source.jsonl
docker compose run --rm --entrypoint python3 asset-prep \
  -m experiment.prepare.build_manifest \
  --input /data/manifest_source.jsonl \
  --tokenizer /models/qwen2.5-7b-instruct \
  --output /data/manifests/manifest-a.jsonl
docker compose run --rm --entrypoint python3 asset-prep \
  -m experiment.prepare.build_manifest \
  --input /data/manifest_source.jsonl \
  --tokenizer /models/qwen2.5-7b-instruct \
  --output /data/manifests/manifest-b.jsonl
```

The second output path avoids overwriting a frozen result. Compare `manifest-a.jsonl` and `manifest-b.jsonl` with `sha256sum`; identical bytes confirm deterministic sorting and token encoding. Record the resolved revisions and the final SHA256 here after the Jetson run, together with the candidate and manifest row counts, tokenizer path, image digest, JetPack release, and generation timestamp.
# Manifest and trace freezing

Track A manifests are built from normalized candidate rows with
`experiment.prepare.build_manifest`. The renderer preserves conversation
history, applies the tokenizer chat template when available, and records the
template fingerprint, history token count, input token IDs, and input hash.
Repeated generation with the same tokenizer and source is byte stable. The
output path must be empty or absent before writing.

SharedGPT candidates are validated with
`experiment.prepare.validate_trace.validate_trace_rows`. Use
`build_trace_candidates` to canonicalize an input candidate file, then
`freeze_trace_targets` with a reviewed session ID list to write disjoint
background and target traces. The validator rejects duplicate identities,
non-increasing arrival indexes, empty prompts, invalid token hashes, and
unknown target sessions.
