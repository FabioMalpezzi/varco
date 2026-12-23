#!/bin/bash
# Keep each phase separate so that profiling cannot affect the timing sweep.
set -eu
cd "$(dirname "$0")/.."
mkdir -p results
folder=$(mktemp -d "$PWD/results/study.XXXXXX")
echo "Study logs: $folder"
runs=()
measure() {
  local name=$1
  shift
  echo "Measuring $name"
  if ! bench/run.sh "$@" --trials "${TRIALS:-5}" > "$folder/$name.log" 2>&1; then
    cat "$folder/$name.log" >&2
    exit 1
  fi
  runs+=("$(head -1 "$folder/$name.log")")
}
export BENCH_TIMING=0
case ${1:-} in
  prefill)
    for step in 2048 512 128 1024 256; do
      measure "$step" http mixed --prefill "$step"
    done
    measure repeat http mixed --prefill 2048
    ;;
  cache)
    for size in 0 10; do
      measure "$size" http 32x64 --width 1 --system-tokens 2048 --cache "$size"
    done
    ;;
  timing)
    export BENCH_TIMING=1
    measure timing engine mixed --prefill 512
    cat "${runs[0]}/timing.json"
    exit 0
    ;;
  *) echo "usage: study.sh prefill|cache|timing" >&2; exit 2 ;;
esac
python3 bench/compare.py "$1" "${runs[@]}" > "$folder/summary.csv"
cat "$folder/summary.csv"
