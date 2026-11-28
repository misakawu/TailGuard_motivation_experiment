#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."

if [ -f .env ]; then
    set -a
    . ./.env
    set +a
fi

: "${KVPRESS_COMMIT:?Set KVPRESS_COMMIT to a full 40-character KVPress commit in .env}"
if ! [[ "$KVPRESS_COMMIT" =~ ^[0-9a-fA-F]{40}$ ]]; then
    printf '%s\n' "KVPRESS_COMMIT must be a full 40-character commit" >&2
    exit 1
fi

lock_dir=${BUILD_LOCK_DIR:-.docker-state/track-build.lock}
mkdir -p "$(dirname "$lock_dir")"
if ! mkdir "$lock_dir" 2>/dev/null; then
    printf '%s\n' "Another track build is active (lock: $lock_dir)" >&2
    exit 1
fi
trap 'rmdir "$lock_dir"' EXIT

image_tag=${TRACK_A_IMAGE:-tailguard-experiment:track-a-small-v1}
build_gib=${TRACK_A_BUILD_GIB:-8}
root_available_kib=$(df -Pk / | awk 'NR == 2 {print $4}')
ssd_path=${TRACK_A_CACHE_ROOT:-/mnt/ssd/tailguard-track-a-cache}
ssd_parent=$(dirname "$ssd_path")
ssd_available_kib=$(df -Pk "$ssd_parent" | awk 'NR == 2 {print $4}')
root_required_kib=$((build_gib * 2 * 1024 * 1024 + 1024 * 1024))
ssd_required_kib=$((build_gib * 2 * 1024 * 1024 + 5 * 1024 * 1024))
if [ "$root_available_kib" -lt "$root_required_kib" ] || [ "$ssd_available_kib" -lt "$ssd_required_kib" ]; then
    printf 'Build blocked: root available=%s KiB, required=%s KiB; SSD available=%s KiB, required=%s KiB. No images or caches were removed.\n' \
        "$root_available_kib" "$root_required_kib" "$ssd_available_kib" "$ssd_required_kib" >&2
    exit 3
fi
if [ ! -d "$ssd_path" ] || [ ! -w "$ssd_parent" ]; then
    printf 'Build blocked: TRACK_A_CACHE_ROOT must exist on writable SSD: %s\n' "$ssd_path" >&2
    exit 3
fi

docker_root=$(docker info --format '{{.DockerRootDir}}')
docker_root_available_kib=$(df -Pk "$docker_root" | awk 'NR == 2 {print $4}')
if [ "$docker_root_available_kib" -lt "$root_required_kib" ]; then
    printf 'Build blocked: Docker layer filesystem %s has %s KiB free; %s KiB required.\n' \
        "$docker_root" "$docker_root_available_kib" "$root_required_kib" >&2
    exit 3
fi

if ! docker image inspect "$image_tag" >/dev/null 2>&1; then
    printf 'Build blocked: final image %s is not cached; the current Docker layer filesystem does not have room for a cold build.\n' "$image_tag" >&2
    exit 3
fi

docker compose build profile-eval
