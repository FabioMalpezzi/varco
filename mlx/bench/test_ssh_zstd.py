"""Unix-only transport checks. No Docker or GPU required."""
import asyncio
import contextlib
import io
import os
from pathlib import Path
import socket
import sys
import stat
import tempfile
import unittest
import unittest.mock

try:
    import ssh_zstd as relay
except ImportError as exc:
    if exc.name not in ("compression", "compression.zstd", "_zstd", "zstd"):
        raise
    relay = None


@unittest.skipIf(relay is None, "requires Python 3.14 with compression.zstd")
class Transport(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.received = []

        async def echo(r, w):
            try:
                while data := await r.read(16384):
                    self.received.append(len(data))
                    w.write(data)
                    await w.drain()
                w.write(b"done")
            finally:
                w.close()

        for name, callback in (
            ("server", echo),
            ("decoder", lambda r, w: relay.relay(r, w, "decode", self.root / "server")),
            ("encoder", lambda r, w: relay.relay(r, w, "encode", self.root / "decoder")),
        ):
            server = await asyncio.start_unix_server(callback, self.root / name)
            self.addAsyncCleanup(server.wait_closed)
            self.addCleanup(server.close)

    async def roundtrip(self, payload):
        r, w = await asyncio.open_unix_connection(self.root / "encoder")
        try:
            for data in (b"?", payload, b"!"):
                w.write(data)
                await w.drain()
                self.assertEqual(await r.readexactly(len(data)), data)
            w.write_eof()
            self.assertEqual(await r.read(), b"done")
        finally:
            w.close()
            await w.wait_closed()

    async def test_parallel_streams_and_half_close(self):
        async with asyncio.timeout(10):
            await asyncio.gather(self.roundtrip(os.urandom(200000)),
                                 self.roundtrip(b"X" * 2000000))
        self.assertLessEqual(max(self.received), 16384)

    async def test_decoder_rejects_bad_frames(self):
        frame = relay.zstd.compress(b"hello")
        for payload in (b"invalid", frame[:-1], frame + frame):
            r = asyncio.StreamReader()
            r.feed_data(payload)
            r.feed_eof()
            w = unittest.mock.Mock()
            w.drain = unittest.mock.AsyncMock()
            with self.assertRaises((ValueError, relay.zstd.ZstdError)):
                await relay.pump(r, w, "decode")
            w.write_eof.assert_not_called()

    async def test_termination_with_idle_peer(self):
        path = self.root / "idle"
        proc = await asyncio.create_subprocess_exec(
            sys.executable, relay.__file__, "encode", path, self.root / "server"
        )
        try:
            async with asyncio.timeout(5):
                while not path.exists():
                    await asyncio.sleep(.01)
                r, w = await asyncio.open_unix_connection(path)
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
                w.write(b"ping")
                await w.drain()
                await r.readexactly(1)
                proc.terminate()
                self.assertEqual(await proc.wait(), 0)
                self.assertFalse(path.exists())
                w.close()
                await w.wait_closed()
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    async def test_fragmentation_and_bounded_output(self):
        payload = b"x" * (relay.BLOCK * 10)
        frame = relay.zstd.compress(payload)
        reader = unittest.mock.Mock()
        reader.read = unittest.mock.AsyncMock(
            side_effect=[bytes([b]) for b in frame] + [b""]
        )
        writer = unittest.mock.Mock()
        writer.drain = unittest.mock.AsyncMock()
        await relay.pump(reader, writer, "decode")
        parts = [call.args[0] for call in writer.write.call_args_list]
        self.assertEqual(b"".join(parts), payload)
        self.assertLessEqual(max(map(len, parts)), relay.BLOCK)
        writer.write_eof.assert_called_once()

    async def test_reset_cancels_blocked_reply(self):
        incoming, replies = unittest.mock.Mock(), unittest.mock.Mock()
        client, peer = unittest.mock.Mock(), unittest.mock.Mock()
        for w in (client, peer):
            w.wait_closed = unittest.mock.AsyncMock()
        waiting = asyncio.Event()
        cancelled = asyncio.Event()

        async def reset(size):
            await waiting.wait()
            raise ConnectionResetError("test reset")

        async def blocked(size):
            waiting.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        incoming.read = reset
        replies.read = blocked
        errors = io.StringIO()
        with unittest.mock.patch.object(
            asyncio, "open_unix_connection", return_value=(replies, peer)
        ), contextlib.redirect_stderr(errors):
            async with asyncio.timeout(1):
                await relay.relay(incoming, client, "encode", self.root / "server")
        self.assertIn("aborted: test reset", errors.getvalue())
        self.assertTrue(cancelled.is_set())
        for w in (client, peer):
            w.transport.abort.assert_called_once()
            w.write_eof.assert_not_called()
            w.wait_closed.assert_awaited_once()

    async def test_no_replacement(self):
        with socket.socket(socket.AF_UNIX) as s:
            path = self.root / "in-use"
            s.bind(str(path))
            inode = path.stat().st_ino
            with self.assertRaises(OSError):
                await relay.serve("decode", path, self.root / "server")
            self.assertEqual(path.stat().st_ino, inode)

    async def test_refuse_shared_directory(self):
        self.root.chmod(0o755)
        with self.assertRaises(ValueError):
            await relay.serve("encode", self.root / "unsafe", self.root / "server")


if __name__ == "__main__":
    unittest.main()
