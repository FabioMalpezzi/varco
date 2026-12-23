#!/bin/sh
set -e
cd "$(dirname "$0")"
. ../common.sh
need_model Qwen/Qwen3.5-0.8B-Base
need_model mlx-community/bge-m3-mlx-fp16
need_image varco-mlx-lm:latest "scripts/setup-mac.sh mlx"
need_image varco-mlx-embeddings:latest "scripts/setup-mac.sh mlx"
export COMPOSE_PROJECT_NAME=varco-rag-$$
start_mlx_server
cleanup() {
  compose down >/dev/null 2>&1 || echo "Check Compose project $COMPOSE_PROJECT_NAME" >&2
  stop_mlx_server
}
trap cleanup EXIT
compose up -d --wait llm
compose run --rm ask "$@"
