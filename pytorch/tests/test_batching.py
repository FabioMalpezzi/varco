"""Exercise the batching scheduler on a CPU without PyTorch."""
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait
from queue import Full
from threading import Barrier, Event
import unittest

from bridge.batching import TokenBatcher


def echo(rows, tokens):
    return [[row[0]] * tokens for row in rows]


class BatchingTests(unittest.TestCase):
    def test_grouping_order_snapshot_and_close(self):
        calls = []

        def generate(rows, tokens):
            calls.append((rows, tokens))
            return echo(rows, tokens)

        with TokenBatcher(generate, wait_ms=30000) as q:
            ids = [1]
            first = q.submit(ids, 1)
            ids[0] = 9
            rest = [q.submit(row, n) for row, n in [([2, 0], 1), ([3], 2), ([4], 1), ([5, 0], 1)]]
        self.assertEqual([f.result() for f in [first, *rest]], [(1,), (2,), (3, 3), (4,), (5,)])
        self.assertEqual(calls, [([(1,), (4,)], 1), ([(2, 0), (5, 0)], 1), ([(3,)], 2)])
        q.close()
        with self.assertRaises(RuntimeError):
            q.submit([1], 1)

    def test_full_batch_starts_immediately(self):
        with TokenBatcher(echo, max_batch=2, wait_ms=30000) as q:
            a = q.submit([1], 1)
            b = q.submit([2], 1)
            self.assertEqual((a.result(2), b.result(2)), ((1,), (2,)))

    def test_single_request_times_out_of_collection(self):
        with TokenBatcher(echo, wait_ms=2) as q:
            self.assertEqual(q.submit([3], 2).result(2), (3, 3))

    def test_capacity_cancellation_and_batch_limit(self):
        busy, release = Event(), Event()
        sizes = []

        def generate(rows, tokens):
            sizes.append(len(rows))
            busy.set()
            release.wait(5)
            return echo(rows, tokens)

        with TokenBatcher(generate, max_batch=2, capacity=3, wait_ms=0) as q:
            active = q.submit([0], 1)
            try:
                self.assertTrue(busy.wait(2))
                self.assertFalse(active.cancel())
                pending = [q.submit([n], 1) for n in range(1, 4)]
                with self.assertRaises(Full):
                    q.submit([4], 1)
                self.assertTrue(pending[1].cancel())
                last = q.submit([4], 1)
            finally:
                release.set()
        self.assertEqual(sizes, [1, 2, 1])
        self.assertFalse(wait(pending, timeout=1).not_done)
        with self.assertRaises(CancelledError):
            pending[1].result()
        self.assertEqual(last.result(), (4,))

    def test_failure_does_not_poison_next_batch(self):
        def generate(rows, tokens):
            if rows[0][0] == 1:
                raise RuntimeError("model error")
            if rows[0][0] == 3:
                return []
            return echo(rows, tokens)

        with TokenBatcher(generate, max_batch=2, wait_ms=30000) as q:
            failed = [q.submit([i], 1) for i in (1, 2)]
            for f in failed:
                with self.assertRaisesRegex(RuntimeError, "model error"):
                    f.result(2)
            malformed = q.submit([3], 2)
            good = q.submit([4], 1)
        with self.assertRaises(ValueError):
            malformed.result()
        self.assertEqual(good.result(), (4,))

    def test_concurrent_producers(self):
        start = Barrier(8, timeout=5)
        with TokenBatcher(echo, max_batch=4) as q:
            def submit(i):
                start.wait()
                return q.submit([i], 1 + i % 2).result(5)

            with ThreadPoolExecutor(8) as pool:
                self.assertEqual(list(pool.map(submit, range(8))), [(i,) * (1 + i % 2) for i in range(8)])

    def test_bad_arguments(self):
        for options in (dict(max_batch=0), dict(capacity=1), dict(wait_ms=-1), dict(wait_ms=float("nan"))):
            with self.assertRaises(ValueError):
                TokenBatcher(echo, **options)
        with TokenBatcher(echo) as q:
            for ids, count in (([], 1), ([-1], 1), ([True], 2), ([1], 0), ([1], 1.5)):
                with self.assertRaises(ValueError):
                    q.submit(ids, count)


if __name__ == "__main__":
    unittest.main()
