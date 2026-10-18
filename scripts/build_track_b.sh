#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."

lock_dir=${BUILD_LOCK_DIR:-.docker-state/track-build.lock}
mkdir -p "$(dirname "$lock_dir")"
if ! mkdir "$lock_dir" 2>/dev/null; then
    printf '%s\n' "Another track build is active (lock: $lock_dir)" >&2
    exit 1
fi
trap 'rmdir "$lock_dir"' EXIT

if docker image inspect tailguard-experiment:track-a >/dev/null 2>&1; then
    printf '%s\n' "Remove the Track A image after its smoke gate before building Track B" >&2
    exit 1
fi
docker compose build vllm
