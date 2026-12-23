"""Measure independent clients over loopback on each side of the bridge."""

import hashlib
import http.client
import json
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

clock = time.perf_counter
HOST = "127.0.0.1"


def offsets(count, arrival, rate, trial):
    rng = random.Random(trial)
    delays = [0.0]
    for _ in range(count - 1):
        gap = {"burst": 0, "stagger": 1 / rate, "poisson": rng.expovariate(rate)}[
            arrival
        ]
        delays.append(delays[-1] + gap)
    return delays


@contextmanager
def endpoint(args):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as folder:
        pid = Path(folder) / "server.pid"
        child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "mlx_lm.server",
                "--host",
                HOST,
                "--port",
                str(port),
                "--model",
                args.model,
                "--prefill-step-size",
                str(args.prefill),
                "--prompt-cache-size",
                str(args.cache),
            ],
            stdout=sys.stderr,
        )
        pid.write_text(str(child.pid))
        try:
            deadline = clock() + 240
            while child.poll() is None and clock() < deadline:
                try:
                    with socket.create_connection((HOST, port), timeout=1):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("Server failed to start")
            yield port
        finally:
            stop_child(child, pid)


def stop_child(child, pid):
    """Stop only this benchmark's child, even if shutdown stalls."""
    if child.poll() is not None or int(pid.read_text()) != child.pid:
        return
    child.terminate()
    try:
        child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=5)


def read_stream(response, start):
    chunks = []
    times = []
    usage = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if event.get("usage"):
            usage = event["usage"]
        for choice in event["choices"]:
            text = choice.get("text") or (choice.get("delta") or {}).get("content")
            if text:
                times.append(clock() - start)
                chunks.append(text)
    else:
        raise ValueError("Incomplete event stream")
    elapsed = clock() - start
    if not usage or not times or usage["completion_tokens"] < 1:
        raise ValueError("Missing usage or visible output")
    return {
        "seconds": elapsed,
        "first": times[0],
        "events": times,
        "output": usage["completion_tokens"],
        "input": usage["prompt_tokens"],
        "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "text_hash": hashlib.sha256("".join(chunks).encode()).hexdigest(),
    }


def serve(args, spec, texts, emit):
    with endpoint(args) as port, ThreadPoolExecutor(len(spec)) as pool:
        for trial in range(args.trials + 1):
            delays = offsets(len(spec), args.arrival, args.rate, trial)
            duration, rows = wave(
                pool,
                port,
                spec,
                texts[trial] if args.system_tokens else texts,
                delays,
                args.cache,
            )
            emit(mode="http", trial=trial, seconds=duration, requests=rows)


def wave(pool, port, spec, texts, delays, cache):
    gate = threading.Barrier(len(spec) + 1)

    def request(i):
        payload = {
            "max_tokens": spec[i][1],
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        path = "/v1/completions"
        if isinstance(texts[i], list):
            path = "/v1/chat/completions"
            payload.update(
                messages=texts[i], chat_template_kwargs={"enable_thinking": False}
            )
        else:
            payload["prompt"] = texts[i]
        body = json.dumps(payload)
        conn = http.client.HTTPConnection(HOST, port, timeout=300)
        gate.wait(timeout=30)
        wait = t0 + delays[i] - clock()
        if wait > 0:
            time.sleep(wait)
        start = clock()
        try:
            conn.request("POST", path, body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}")
            result = read_stream(response, start)
            if result["input"] != spec[i][0] or result["output"] > spec[i][1]:
                raise ValueError(f"Unexpected usage: {result}")
            if not cache and result["cached"]:
                raise ValueError("Unexpected cache hit")
            return dict(index=i, scheduled=delays[i], sent=start - t0, **result)
        finally:
            conn.close()

    futures = [pool.submit(request, i) for i in range(len(spec))]
    t0 = clock()
    gate.wait(timeout=30)
    rows = [f.result() for f in futures]
    duration = max(r["sent"] + r["seconds"] for r in rows) - min(
        r["sent"] for r in rows
    )
    return duration, rows
