#!/bin/sh
# Run the tests of both bridges: every program natively on the Mac and in a
# container through the bridge, compared.
#   scripts/test-all.sh            both
#   scripts/test-all.sh mlx        mlx/tests/run-all.sh (needs the model
#                                  mlx-community/bge-m3-mlx-fp16 under MODELS)
#   scripts/test-all.sh pytorch    pytorch/compat.sh (needs gpt2 and
#                                  all-MiniLM-L6-v2 in the Hugging Face cache)
# The tests use the Mac's GPU and take a few minutes: run nothing else on it
# meanwhile if you mean to read the timings.
cd "$(dirname "$0")/.."
what=${*:-mlx pytorch}
status=0
# A GPU request is what grants the mount. Check the negative case before
# starting either server, using an image that this run already needs.
if [ "${ENGINE:-}" = kiri ]; then
  case " $what " in
    *" mlx "*) probe=varco-mlx:latest ;;
    *" pytorch "*) probe=${IMAGE:-varco-torch:${TORCH:-2.15.0}} ;;
    *) echo "usage: test-all.sh [mlx] [pytorch]" >&2; exit 2 ;;
  esac
  echo "== Kiri without a GPU request"
  DOCKER_HOST=unix://$HOME/.kiri/run/docker.sock docker run --rm "$probe" python -c '
import os
if os.path.lexists("/run/kiri/gpu.sock") or "KIRI_GPU_BRIDGE" in os.environ:
    raise SystemExit("a container without --gpus received the GPU channel")
print("no mounted GPU socket or bridge variable")
' || exit 1
fi
for part in $what; do
  case $part in
    mlx)
      echo "== MLX bridge: mlx/tests/run-all.sh"
      mlx/tests/run-all.sh || status=1
      ;;
    pytorch)
      echo "== PyTorch bridge: pytorch/compat.sh, PyTorch ${TORCH:-2.15.0}"
      pytorch/compat.sh || status=1
      ;;
    *)
      echo "usage: test-all.sh [mlx] [pytorch]" >&2
      exit 2
      ;;
  esac
done
exit $status
