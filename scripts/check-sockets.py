"""Run from check-autostart.sh --live in its disposable tree with isolated PID files."""
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path


def exercise(tree, bridge, case, port):
    with tempfile.TemporaryDirectory(dir=tree) as folder, socket.socket(socket.AF_UNIX) as peer:
        path = Path(folder) / "gpu.sock"
        if case == "missing":
            path = path / "missing"
        if case == "file":
            path.write_text("before")
        if case == "symlink":
            path.symlink_to("missing")
        if case in ("active", "stale"):
            peer.bind(str(path))
            peer.listen()
            original = path.stat()
            if case == "stale":
                peer.close()

        env = dict(os.environ, ENGINE="kiri", WHERE=str(path), BRIDGE_PORT=str(port))
        script = "mlx/server/ctl.sh" if bridge == "mlx" else "pytorch/server.sh"

        def run(action):
            args = ["sh", script, action]
            if bridge == "mlx" and action == "start":
                args.extend(["--unix", str(path)])
            return subprocess.run(args, cwd=tree, env=env, capture_output=True, timeout=30, text=True)

        try:
            result = run("start")
            expected = case in ("normal", "replacement")
            if (result.returncode == 0) != expected or (expected and not path.is_socket()):
                raise RuntimeError(f"{bridge} {case} start returned {result.returncode}: {result.stdout} {result.stderr}")
            if case == "replacement":
                path.unlink()
                path.write_text("after")
        finally:
            run("stop").check_returncode()

        if case in ("file", "replacement"):
            preserved = path.read_text() == ("before" if case == "file" else "after")
        elif case == "symlink":
            preserved = path.is_symlink()
        elif case in ("active", "stale"):
            preserved = path.is_socket() and os.path.samestat(original, path.stat())
        else:
            preserved = not os.path.lexists(path)
        if not preserved:
            raise RuntimeError(f"{bridge} changed the socket path unexpectedly in {case}")
        print(f"ok       {bridge} socket {case}")


if __name__ == "__main__":
    # A listener on an unrelated TCP port must never satisfy the Unix startup check.
    root = Path(sys.argv[1])
    if not (root / ".socket-test").is_file():
        sys.exit("Run scripts/check-autostart.sh --live to create the test tree.")
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        for name in ("mlx", "pytorch"):
            for scenario in ("file", "symlink", "active", "stale", "normal", "replacement", "missing"):
                exercise(root, name, scenario, other.getsockname()[1])
