#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
if [ -z "$(docker compose ps -q dev)" ]; then
    docker compose up -d
fi
docker compose exec dev bash
