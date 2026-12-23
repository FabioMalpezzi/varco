#!/bin/bash
# Sample macOS between processes, outside the measurements.
set -eu
log=$1
phase=$2
case ${BENCH_COOLDOWN:-0} in
  0|1) ;;
  *) echo "BENCH_COOLDOWN must be 0 or 1" >&2; exit 2 ;;
esac
for ((attempt=0; attempt<=10; attempt++)); do
  state=$(osascript -l JavaScript -e 'ObjC.import("Foundation"); $.NSProcessInfo.processInfo.thermalState' 2>/dev/null || echo unknown)
  printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$phase" "$state" >> "$log"
  if [ "${BENCH_COOLDOWN:-0}" = 0 ] || [ "$state" = 0 ]; then exit 0; fi
  case $state in
    1|2|3) ;;
    *) echo "Cannot verify the Mac thermal state" >&2; exit 1 ;;
  esac
  if [ "$attempt" = 10 ]; then break; fi
  echo "Thermal state $state before $phase. Checking again in 30 seconds." >&2
  sleep 30
done
echo "Mac still above nominal after five minutes. Stopping the run." >&2
exit 1
