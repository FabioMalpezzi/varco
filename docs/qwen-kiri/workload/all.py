import runpy
import sys
from pathlib import Path

import mlx.core as mx
import mlx_lm

d = Path(__file__).parent
original = mlx_lm.load
cached = []


def once(*a, **kw):
    if not cached:
        cached.append(original(*a, **kw))
    return cached[0]


mlx_lm.load = once
stream = mlx_lm.stream_generate
runpy.run_path(str(d / "observe.py"), run_name="__main__")
print("MEMORY", mx.get_peak_memory(), flush=True)
if Path("/sys/fs/cgroup/memory.peak").exists():
    print("CGROUP", Path("/sys/fs/cgroup/memory.peak").read_text(), flush=True)
mlx_lm.stream_generate = stream
sys.argv[2] = "60"
for prog in ["four", "logits"]:
    runpy.run_path(str(d / (prog + ".py")), run_name="__main__")
    print("DONE", prog, flush=True)
print("ENDMEM", mx.get_peak_memory())
if Path("/sys/fs/cgroup/memory.peak").exists():
    print("BOXPEAK", Path("/sys/fs/cgroup/memory.peak").read_text())
