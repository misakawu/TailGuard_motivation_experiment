#!/usr/bin/env bash
cd "$(dirname "$0")/.."
echo "=== 容器状态 ==="
docker compose ps
echo ""
echo "=== 磁盘占用 ==="
docker system df
