#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."

if [ -f .env ]; then
    set -a
    . ./.env
    set +a
fi

: "${LMCACHE_COMMIT:?Set LMCACHE_COMMIT to a full 40-character LMCache commit in .env}"
if ! [[ "$LMCACHE_COMMIT" =~ ^[0-9a-fA-F]{40}$ ]]; then
    printf '%s\n' "LMCACHE_COMMIT must be a full 40-character commit" >&2
    exit 1
fi

lock_dir=${BUILD_LOCK_DIR:-.docker-state/track-build.lock}
mkdir -p "$(dirname "$lock_dir")"
if ! mkdir "$lock_dir" 2>/dev/null; then
    printf '%s\n' "Another track build is active (lock: $lock_dir)" >&2
    exit 1
fi
trap 'rmdir "$lock_dir"' EXIT

docker compose build vllm
