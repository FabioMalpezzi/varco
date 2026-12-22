#!/bin/sh
# Run the official Kiri daemon in the foreground with Varco's host socket.
# Quit the app first. Kiri owns its VM and checks the daemon lock itself.
set -eu
if [ "$#" -ne 0 ]; then
  echo "usage: kiri/daemon.sh" >&2
  exit 2
fi
binary=${KIRI_BIN:-/Applications/Kiri.app/Contents/MacOS/kiri}
if [ ! -x "$binary" ]; then
  echo "No executable at $binary. Set KIRI_BIN to the kiri executable inside Kiri.app." >&2
  exit 1
fi
export KIRI_GPU_SOCK=${WHERE:-$HOME/.kiri/run/gpu.sock}
echo "Kiri will forward GPU connections to $KIRI_GPU_SOCK"
exec "$binary" daemon
