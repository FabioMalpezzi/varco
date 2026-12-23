"""Small standard-library regression tests. No GPU or network required."""

import io
import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from compare import compare
from report import bridge_totals, percentile, validate
from serving import clock, offsets, read_stream, stop_child
from timing import profile
from workload import plan, prompts


class BenchmarkTests(unittest.TestCase):
    def test_plans(self):
        spec = plan("mixed", 4)
        self.assertEqual(spec, [(32, 128), (512, 512), (2048, 256), (8192, 128)])
        self.assertEqual(prompts(spec), prompts(spec))
        self.assertEqual(plan("512x1024", 2), [(512, 1024)] * 2)
        with self.assertRaises(ValueError):
            plan("0x1", 1)

    def test_arrivals(self):
        self.assertEqual(offsets(4, "burst", 5, 0), [0] * 4)
        self.assertEqual(offsets(4, "stagger", 2, 0), [0, 0.5, 1, 1.5])
        trace = offsets(4, "poisson", 1, 3)
        self.assertEqual(trace, sorted(trace))
        self.assertEqual(trace, offsets(4, "poisson", 1, 3))
        self.assertNotEqual(trace, offsets(4, "poisson", 1, 4))

    def test_stream(self):
        data = [{"choices": [{"text": t}]} for t in ("", "hello world", "!", "")]
        data.append(
            {"choices": [], "usage": {"prompt_tokens": 32, "completion_tokens": 3}}
        )
        body = b"".join(b"data: " + json.dumps(row).encode() + b"\n\n" for row in data)
        with self.assertRaises(ValueError):
            read_stream(io.BytesIO(body), clock())
        row = read_stream(io.BytesIO(body + b"data: [DONE]\n"), clock())
        self.assertEqual(len(row["events"]), 2)
        self.assertEqual(row["output"], 3)
        self.assertEqual(row["first"], row["events"][0])

    def test_null_stream_fields(self):
        stream = io.BytesIO(
            b'data: {"choices":[{"delta":null}]}\n'
            b'data: {"choices":[{"text":"ok"}]}\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":32,"completion_tokens":1,"prompt_tokens_details":null}}\n'
            b"data: [DONE]\n"
        )
        result = read_stream(stream, clock())
        self.assertIsNone(result["cached"])
        self.assertEqual(len(result["events"]), 1)

    def test_stop_owned_child(self):
        child = Mock(pid=42)
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("test", 15), -9]
        with TemporaryDirectory() as folder:
            pid = Path(folder) / "server.pid"
            pid.write_text("19")
            stop_child(child, pid)
            child.terminate.assert_not_called()
            child.kill.assert_not_called()
            pid.write_text("42")
            stop_child(child, pid)
            child.terminate.assert_called_once()
            child.kill.assert_called_once()
            self.assertEqual(child.wait.call_count, 2)

    def test_complete_trials(self):
        config = {"workload": "engine", "trials": 1, "spec": [[2, 3]]}
        runs = [
            {"mode": m, "trial": t, "output": [3], "ids": ["digest"], "seconds": 1}
            for m in ["serial", "batch"]
            for t in [0, 1]
        ]
        validate(config, runs)
        with self.assertRaises(ValueError):
            validate(config, runs[:-1])
        runs[2]["output"] = [2]
        with self.assertRaises(ValueError):
            validate(config, runs)

    def test_bridge_totals(self):
        with TemporaryDirectory() as folder:
            log = Path(folder) / "server"
            log.write_text(
                "conn 1 closed: graphs=3 reads=1 (32 B) syncs=2\n"
                "conn 2 closed: graphs=4 reads=2 (8 B) syncs=0\n"
            )
            self.assertEqual(
                bridge_totals(log),
                {"graphs": 7, "reads": 3, "reads_bytes": 40, "syncs": 2},
            )

    def test_apple(self):
        config = {"workload": "apple", "trials": 1, "spec": [[32, 16]]}
        rows = [{"mode": "apple", "lines": ["Trial 1:  total_time=0.123", "Averages:"]}]
        self.assertEqual(validate(config, rows)[0]["seconds"], 0.123)

    def test_chat_stream(self):
        chunks = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": "hi"}}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 64,
                    "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": 32},
                },
            },
        ]
        stream = (
            b"".join(b"data: " + json.dumps(row).encode() + b"\n" for row in chunks)
            + b"data: [DONE]\n"
        )
        row = read_stream(io.BytesIO(stream), clock())
        self.assertEqual(row["cached"], 32)
        self.assertEqual(len(row["events"]), 1)

    def test_timing(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            (base / "x.err").write_text(
                "[remote gpu] stats: 1 graphs, 2 nodes, 3 writes, 40 B; record 5 (of which primitives 2), flush 6, write 7, wait for sync 8, read 9, since the first node 10 us\n"
            )
            log = base / "x.server"
            log.write_text(
                "timing read: 3 messages, 40 B, 1 graphs, 2 nodes; receive 4, queued 5, key 6, inputs 7, parse 8 (2 new primitives 1), build 9, store 11, start gpu 12, other messages 13, this 14, idle before 15 us\n"
                "timing told: interrupted\n"
                "timing done 7: interrupted\n"
                "timing done 8: the GPU finished 19 us after the main thread, written after 23 us\n"
            )
            result = profile(base, "x")
            self.assertEqual(result["server"]["unparsed"], 1)
            self.assertEqual(result["async"]["unparsed"], 1)
            self.assertEqual(result["async"]["after_pack_us"]["median"], 4)
            self.assertEqual(result["client"]["primitive_us"], 2)
            self.assertEqual(result["server"]["build_us"], 9)
            self.assertEqual(result["async"]["median_gpu_after_handoff_us"], 19)
            log.write_text(
                log.read_text().replace(
                    "idle before 15", "idle before 18446744073707876"
                )
            )
            self.assertIsNone(profile(base, "x")["server"]["idle_us"])
            with log.open("a") as stream:
                stream.write(
                    "timing done 9: ready 3 us, packed 7 us, written 12 us, lock 1 us, write 3 us\n"
                    "timing done 10: ready 8 us, packed 7 us, written 12 us, lock 1 us, write 3 us\n"
                    "timing cache: hits 5, misses 2, clears 1, hit bytes 345\n"
                )
            result = profile(base, "x")
            self.assertEqual(result["cache"]["hit_bytes"], 345)
            self.assertEqual(result["async"]["invalid_order"], 1)
            for phase, value in (("ready", 3), ("packing", 4), ("lock", 1), ("write", 3)):
                self.assertEqual(result["async"][phase + "_us"]["median"], value)
            log.write_text("")
            with self.assertRaises(ValueError):
                profile(base, "x")

    def test_compare(self):
        with TemporaryDirectory() as tmp:
            folders = []
            for step in (2048, 512):
                folder = Path(tmp) / str(step)
                folder.mkdir()
                folders.append(folder)
                (folder / "timing").write_text("0")
                (folder / "plan").write_text("model")
                plan = {
                    "mode": "plan",
                    "trials": 1,
                    "workload": "http",
                    "spec": [[32, 16]],
                    "cache": 0,
                    "prefill": step,
                }
                for name in ("1-mac", "2-kiri", "3-kiri", "4-mac"):
                    request = {
                        "input": 32,
                        "output": 16,
                        "cached": 0,
                        "index": 0,
                        "seconds": 1,
                        "first": 0.1,
                        "events": [0.1],
                        "text_hash": str(step),
                    }
                    data = [plan] + [
                        {
                            "mode": "http",
                            "trial": t,
                            "requests": [request],
                            "seconds": 1,
                        }
                        for t in (0, 1)
                    ]
                    (folder / (name + ".jsonl")).write_text(
                        "".join(json.dumps(r) + "\n" for r in data)
                    )
            result = list(compare(folders, "prefill"))
            self.assertEqual(result[-1]["first_p50_ms_by_client"], "[100.0]")
            self.assertEqual(result[-1]["output_tokens_min"], 16)
            self.assertEqual(result[-1]["changed_waves_vs_first_mac"], 2)
            self.assertEqual(result[-1]["changed_vs_same_setting_mac"], 0)
            with self.assertRaises(ValueError):
                list(compare(folders, "cache"))

            for folder in folders:
                (folder / "engine").write_text("docker")
                for i in [2, 3]:
                    (folder / f"{i}-kiri.jsonl").rename(folder / f"{i}-docker.jsonl")
            self.assertEqual(list(compare(folders, "prefill"))[-1]["side"], "docker")
            (folders[0] / "engine").write_text("unknown")
            with self.assertRaises(ValueError):
                list(compare(folders, "prefill"))

    def test_thermal_gate(self):
        import os

        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            script = Path(__file__).with_name("thermal.sh")
            states = directory / "states"
            log = directory / "log"
            for name, body in [
                (
                    "osascript",
                    'head -1 "$STATES"; tail -n +2 "$STATES" > "$STATES.tmp"; mv "$STATES.tmp" "$STATES"',
                ),
                ("sleep", "exit 0"),
            ]:
                target = directory / name
                target.write_text("#!/bin/sh\n" + body + "\n")
                target.chmod(0o700)
            for values, flag, status, count in [
                ("1\n0\n", "1", 0, 2),
                ("3\n" * 11, "1", 1, 11),
                ("unknown\n", "1", 1, 1),
                ("1\n", "0", 0, 1),
            ]:
                states.write_text(values)
                log.write_text("")
                env = dict(
                    os.environ,
                    PATH=tmp + ":" + os.environ["PATH"],
                    STATES=str(states),
                    BENCH_COOLDOWN=flag,
                )
                run = subprocess.run(
                    ["bash", str(script), str(log), "test"],
                    check=False,
                    env=env,
                    capture_output=True,
                    timeout=5,
                )
                self.assertEqual(run.returncode, status, run.stderr)
                self.assertEqual(len(log.read_text().splitlines()), count)

    def test_percentile(self):
        self.assertEqual(percentile(list(range(1, 101)), 0.95), 95)


if __name__ == "__main__":
    unittest.main()
