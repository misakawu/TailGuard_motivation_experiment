#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command="${1:-}"
if [[ "$command" == "build" ]]; then
    exec ./scripts/build_track_a.sh "${@:2}"
fi
batch_id=""
for ((index=1; index<=$#; index++)); do
    if [[ "${!index}" == "--batch-id" ]]; then next=$((index + 1)); batch_id="${!next}"; fi
done
if [[ -z "$batch_id" ]]; then echo "--batch-id is required" >&2; exit 2; fi
root="${RESULTS_ROOT:-$PWD/results}/track_a/$batch_id"
args=("$command" --batch "$root")
index=2
while (( index <= $# )); do
    value="${!index}"
    if [[ "$value" == "--batch-id" ]]; then index=$((index + 2)); continue; fi
    args+=("$value")
    index=$((index + 1))
done
if [[ "$command" == "init" ]]; then
    PYTHONPATH="$PWD/workspace${PYTHONPATH:+:$PYTHONPATH}" exec python3 -m experiment.track_a_batch "${args[@]}"
fi

data_root=${EXPERIMENT_DATA_ROOT:-/mnt/ssd/misakawu/baseline_experiment/data}
model_root=${EXPERIMENT_MODEL_ROOT:-/mnt/ssd/misakawu/baseline_experiment/data/models}
results_root=${RESULTS_ROOT:-/home/misakawu/work/results}
cache_root=${TRACK_A_CACHE_ROOT:-/mnt/ssd/tailguard-track-a-cache}
for source_path in "$data_root" "$model_root" "$results_root" "$cache_root" /usr/bin/tegrastats /usr/local/cuda /usr/lib/aarch64-linux-gnu \
    /mnt/ssd/orin-bench/venvs/lm-eval/lib/python3.10/site-packages/triton/backends/nvidia/lib/cupti \
    /mnt/ssd/orin-bench/venvs/lm-eval/lib/python3.10/site-packages/nvidia/cusparselt/lib; do
    if [[ ! -e "$source_path" ]]; then
        printf 'Track A mount source is missing: %s\n' "$source_path" >&2
        exit 3
    fi
done

data_mode=ro
if [[ "$command" == "prepare" ]]; then data_mode=rw; fi
env TRACK_A_IMAGE="${TRACK_A_IMAGE:-tailguard-experiment:track-a-small-v1}" \
    EXPERIMENT_DATA_ROOT="$data_root" EXPERIMENT_MODEL_ROOT="$model_root" \
    RESULTS_ROOT="$results_root" TRACK_A_CACHE_ROOT="$cache_root" TRACK_A_DATA_MODE="$data_mode" \
    docker compose run --rm --entrypoint python3 profile-eval -m experiment.track_a_batch "${args[@]}"
