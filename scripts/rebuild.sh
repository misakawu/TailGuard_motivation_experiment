#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
docker compose down
docker compose build dev
docker compose up -d dev
docker compose exec dev bash
