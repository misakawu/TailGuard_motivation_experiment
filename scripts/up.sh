#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
docker compose up -d dev
docker compose exec dev bash
