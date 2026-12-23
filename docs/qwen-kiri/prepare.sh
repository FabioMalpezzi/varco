#!/bin/bash
# Stage a new run without touching the recorded data or installed MLX-LM.
set -eu
cd "$(dirname "$0")"
R=$(cd ../.. && pwd)
T=$(mktemp -d /tmp/varco-qwen.XXXXXX)
mkdir -p "$T/test" "$T/others/test"
cp runners/{env,run} "$T/"
cp runners/{bench,batch} "$T/others/"
cp workload/{observe,four}.py "$R"/mlx/tests/{logits,qwen}.py "$T/test/"
cp "$T"/test/*.py "$T/others/test/"
cp workload/all.py "$T/test/"
clang workload/usage.c -o "$T/usage"
echo "$T"
