import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from unidiff import PatchSet
from unidiff.errors import UnidiffParseError


class Sandbox:
    def __init__(self, c, meter):
        self.cfg, self.meter = c.sandbox, meter
        if self.cfg.backend not in ("docker", "seccomp"):
            raise ValueError("unknown sandbox backend")
        if self.cfg.backend == "seccomp" and (c.domain != "math" or sys.platform != "linux"):
            raise ValueError("seccomp backend requires Linux and the math domain")

    def _docker_command(self, name):
        c = self.cfg
        return [
            "docker",
            "run",
            "--rm",
            "-i",
            "--name",
            name,
            "--network=none",
            "--read-only",
            "--user=65534:65534",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit",
            str(c.pids),
            "--memory",
            c.memory,
            "--memory-swap",
            c.memory,
            "--cpus",
            "1",
            "--ulimit",
            f"cpu={c.cpu}:{c.cpu + 1}",
            "--ulimit",
            "nofile=64:64",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=16m",
            "--log-driver=none",
            c.image,
        ]

    def run(self, mode, source="", **args):
        c = self.cfg
        env = None
        name = None
        if c.backend == "seccomp":
            if mode not in ("solve", "equiv"):
                raise ValueError("unsupported math tool")
            if not str(c.memory).lower().endswith("m"):
                raise ValueError("seccomp memory limit must be in MiB, e.g. 768m")
            command = [
                sys.executable,
                "-I",
                "-B",
                "-u",
                str(Path(__file__).with_name("worker.py")),
                "--seccomp",
                mode,
                str(c.cpu),
                str(int(c.memory[:-1]) * 1024**2),
            ]
            env = {"PATH": os.defpath, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        else:
            name = "tm-" + uuid.uuid4().hex
            command = self._docker_command(name)
        self.meter["tools"] += 1
        start = time.monotonic()
        with tempfile.TemporaryFile() as inp:
            inp.write(json.dumps(dict(mode=mode, source=source, **args)).encode())
            inp.seek(0)
            with subprocess.Popen(
                command, stdin=inp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env
            ) as p:
                import selectors

                buf = bytearray()
                with selectors.DefaultSelector() as sel:
                    sel.register(p.stdout, selectors.EVENT_READ)
                    while True:
                        left = c.timeout - (time.monotonic() - start)
                        if left <= 0 or len(buf) > c.output or not sel.select(left):
                            p.kill()
                            if name is not None:
                                subprocess.run(
                                    ["docker", "rm", "-f", name], capture_output=True, timeout=15
                                )
                            return {"error": "output" if len(buf) > c.output else "timeout"}
                        chunk = os.read(p.stdout.fileno(), 8192)
                        if not chunk:
                            break
                        buf.extend(chunk)
                try:
                    status = p.wait(timeout=max(0.1, c.timeout - (time.monotonic() - start)))
                except subprocess.TimeoutExpired:
                    p.kill()
                    return {"error": "timeout"}
                if status in (125, 126, 127):
                    raise RuntimeError(
                        "sandbox infrastructure " + buf[:250].decode(errors="replace")
                    )
                try:
                    obj = json.loads(buf)
                    if isinstance(obj, dict) and ("result" in obj or "error" in obj):
                        return obj
                except (ValueError, UnicodeError):
                    return {"error": "runtime"}
                return {"error": "runtime"}


def patch(source: str, diff: str, limit: int):
    try:
        files = PatchSet(diff)
    except UnidiffParseError as e:
        raise ValueError("invalid unified diff") from e
    if (
        len(files) != 1
        or not files[0].is_modified_file
        or not 0 < files[0].added + files[0].removed <= limit
    ):
        raise ValueError("patch extent")
    old = source.splitlines()
    if files[0].removed >= len(old):
        raise ValueError("full rewrite")
    result = []
    pos = 0
    for h in files[0]:
        start = h.source_start - 1 if h.source_length else h.source_start
        if not pos <= start <= len(old):
            raise ValueError("offset")
        result.extend(old[pos:start])
        pos = start
        for line in h:
            text = line.value.rstrip("\r\n")
            if line.is_context or line.is_removed:
                if pos >= len(old) or old[pos] != text:
                    raise ValueError("stale patch")
                pos += 1
            if line.is_context or line.is_added:
                result.append(text)
    return "\n".join(result + old[pos:]) + "\n"
