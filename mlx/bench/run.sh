#!/bin/bash
# Run one workload on one GPU in mirrored order. Keep diagnostics separate.
set -eu
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export SERVER_NAME=bench-$$
model=${MODEL:-Qwen/Qwen3.5-0.8B-Base}
path="${MODELS:-$HOME/models}/$model"
test -f "$path/config.json"
engine=${ENGINE:-kiri}
case "$engine" in
  kiri)
    export DOCKER_HOST="unix://$HOME/.kiri/run/docker.sock"
    socket="$HOME/.kiri/run/gpu.sock"
    test ! -e "$socket" && test ! -L "$socket" || { echo "GPU socket busy" >&2; exit 1; }
    endpoint=(--unix "$socket")
    args=(--gpus all)
    ;;
  docker)
    export DOCKER_HOST="unix://$HOME/.docker/run/docker.sock"
    port=${PORT:-47800}
    endpoint=(--port "$port")
    args=(-e "MLX_REMOTE=host.docker.internal:$port")
    ;;
  *) echo "ENGINE must be kiri or docker" >&2; exit 2 ;;
esac
mkdir -p results
out=$(mktemp -d "$PWD/results/bench.XXXXXX")
echo "$out"
echo "$engine" > "$out/engine"
docker info --format '{{.OperatingSystem}} {{.ServerVersion}}' > "$out/runtime"
docker image inspect varco-mlx-lm:latest --format '{{.Id}}' >> "$out/runtime"
args+=(-e HF_HUB_OFFLINE=1)
if [ "${BENCH_TIMING:-0}" = 1 ]; then args+=(-e MLX_REMOTE_STATS=1); fi
if [ -n "${LM_SOURCE:-}" ]; then
  test -f "$LM_SOURCE/mlx_lm/__init__.py"
  export PYTHONPATH="$LM_SOURCE"
  args+=(-v "$LM_SOURCE/mlx_lm:/pkg/mlx_lm:ro" -e PYTHONPATH=/pkg)
fi
echo "${BENCH_TIMING:-0}" > "$out/timing"
git rev-parse HEAD > "$out/revision"
shasum -a 256 bench/*.py bench/*.sh server/mlx_remote_server.cpp > "$out/source.sha256"
sw_vers > "$out/host"
pmset -g live | grep -E "powermode|lowpowermode" >> "$out/host" || true
echo "BENCH_COOLDOWN=${BENCH_COOLDOWN:-0}" >> "$out/host"
sysctl hw.memsize machdep.cpu.brand_string >> "$out/host"
if [ -f "$path/.cache/huggingface/download/config.json.metadata" ]; then
  head -1 "$path/.cache/huggingface/download/config.json.metadata" > "$out/model-revision"
fi
git diff HEAD -- server/ > "$out/server.diff"
printf '%s\n' "$model" "$@" > "$out/plan"
i=0
for side in mac "$engine" "$engine" mac; do
  i=$((i+1))
  log="$out/$i-$side"
  bench/thermal.sh "$out/thermal.tsv" "$i-$side"
  echo "$i $side"
  if [ "$side" = mac ]; then
    .venv/bin/python -u bench/workload.py "$path" "$@" > "$log.jsonl" 2> "$log.err"
  else
    test ! -f "logs/server-$SERVER_NAME.pid"
    trap './server/ctl.sh stop' EXIT
    flags=(--custom-kernels)
    if [ "${BENCH_TIMING:-0}" = 1 ]; then flags+=(--timing); fi
    ./server/ctl.sh start "${endpoint[@]}" --map "/models/$model=$path" "${flags[@]}"
    docker run --rm "${args[@]}" \
      -v "$PWD/bench:/bench:ro" -v "$path:/models/$model:ro" varco-mlx-lm:latest \
      python -u /bench/workload.py "/models/$model" "$@" > "$log.jsonl" 2> "$log.err"
    ./server/ctl.sh stop
    trap - EXIT
    cp "logs/server-$SERVER_NAME.log" "$log.server"
  fi
done
BENCH_COOLDOWN=0 bench/thermal.sh "$out/thermal.tsv" end
python3 bench/report.py "$out"
if [ "${BENCH_TIMING:-0}" = 1 ]; then
  python3 bench/timing.py "$out" > "$out/timing.json"
  cat "$out/timing.json"
fi
