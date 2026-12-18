import json
import os
import subprocess
import tempfile
import time
import uuid

from unidiff import PatchSet
from unidiff.errors import UnidiffParseError


class Sandbox:
    def __init__(self, c, meter):
        self.cfg, self.meter = c.sandbox, meter

    def run(self, mode, source="", **args):
        c = self.cfg
        name = "tm-" + uuid.uuid4().hex
        command = [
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
        self.meter["tools"] += 1
        start = time.monotonic()
        with tempfile.TemporaryFile() as inp:
            inp.write(json.dumps(dict(mode=mode, source=source, **args)).encode())
            inp.seek(0)
            with subprocess.Popen(
                command, stdin=inp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
            ) as p:
                import selectors

                buf = bytearray()
                with selectors.DefaultSelector() as sel:
                    sel.register(p.stdout, selectors.EVENT_READ)
                    while True:
                        left = c.timeout - (time.monotonic() - start)
                        if left <= 0 or len(buf) > c.output or not sel.select(left):
                            p.kill()
                            subprocess.run(
                                ["docker", "rm", "-f", name], capture_output=True, timeout=15
                            )
                            return {"error": "output" if len(buf) > c.output else "timeout"}
                        chunk = os.read(p.stdout.fileno(), 8192)
                        if not chunk:
                            break
                        buf.extend(chunk)
                if p.wait() in (125, 126, 127):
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
