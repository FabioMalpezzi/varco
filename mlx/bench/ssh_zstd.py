"""Private Unix socket relay for a trusted SSH benchmark. Requires Python 3.14."""
import argparse
import asyncio
import os
import signal
import socket
import sys
from compression import zstd
from pathlib import Path

BLOCK = 65536
CLOSE_TIMEOUT = 5


async def pump(reader, writer, mode):
    """Compress only towards the Mac. Flush even a one-byte request."""
    if mode == "encode":
        codec = zstd.ZstdCompressor(1)
    elif mode == "decode":
        codec = zstd.ZstdDecompressor(
            options={zstd.DecompressionParameter.window_log_max: 22}
        )
    received = sent = 0
    while data := await reader.read(BLOCK):
        received += len(data)
        if mode == "decode":
            if codec.eof:
                raise ValueError("data after frame")
            while True:
                chunk = codec.decompress(data, BLOCK)
                data = b""
                sent += len(chunk)
                if chunk:
                    writer.write(chunk)
                    await writer.drain()
                if codec.unused_data:
                    raise ValueError("trailing data")
                if codec.eof or codec.needs_input:
                    break
        else:
            if mode == "encode":
                data = codec.compress(data, codec.FLUSH_BLOCK)
            sent += len(data)
            writer.write(data)
            await writer.drain()
    if mode == "encode":
        trailer = codec.flush()
        writer.write(trailer)
        sent += len(trailer)
        await writer.drain()
    if mode == "decode" and not codec.eof:
        raise ValueError("truncated frame")
    writer.write_eof()
    if mode:
        print(mode, received, sent, flush=True)


async def relay(reader, writer, mode, target):
    peer = None
    tasks = []
    try:
        async with asyncio.timeout(CLOSE_TIMEOUT):
            replies, peer = await asyncio.open_unix_connection(target)
        tasks = [
            asyncio.create_task(pump(reader, peer, mode)),
            asyncio.create_task(pump(replies, writer, None)),
        ]
        # A half-close still permits a final reply. Bound that wait without
        # imposing a deadline on inference while both directions are open.
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        async with asyncio.timeout(CLOSE_TIMEOUT):
            await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        writer.transport.abort()
        if peer:
            peer.transport.abort()
        raise
    except (OSError, ValueError, zstd.ZstdError) as exc:
        # A reset is never a successful frame. Stop the other pump too.
        print(f"{mode} aborted: {exc}", file=sys.stderr, flush=True)
        for stream in (writer, peer):
            if stream:
                stream.transport.abort()
    finally:
        for task in tasks:
            task.cancel()
        writer.close()
        if peer:
            peer.close()
        await asyncio.gather(*tasks, return_exceptions=True)
        streams = [s for s in (writer, peer) if s]
        try:
            async with asyncio.timeout(CLOSE_TIMEOUT):
                await asyncio.gather(*(s.wait_closed() for s in streams),
                                     return_exceptions=True)
        except TimeoutError:
            for stream in streams:
                stream.transport.abort()


async def serve(mode, path, target):
    parent = path.parent.stat()
    if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise ValueError("use a private directory owned by the current user")
    # Bind explicitly. asyncio's path-based helper can unlink an existing socket.
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    active = set()

    def accept(reader, writer):
        if stop.is_set():
            writer.close()
            return
        task = asyncio.create_task(relay(reader, writer, mode, target))
        active.add(task)
        task.add_done_callback(active.discard)

    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(path))
        server = await asyncio.start_unix_server(
            accept, sock=sock, cleanup_socket=True
        )
        async with server:
            await stop.wait()
            server.close()
            for task in active:
                task.cancel()
            server.abort_clients()
            await asyncio.gather(*active, return_exceptions=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["encode", "decode"])
    parser.add_argument("listen", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    os.umask(0o177)
    asyncio.run(serve(args.mode, args.listen, args.target))
