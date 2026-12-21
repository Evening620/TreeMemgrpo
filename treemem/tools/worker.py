"""One request per isolated process. Docker or Linux seccomp for MATH."""

import io
import json
import sys
from contextlib import redirect_stdout


def isolate_math(mode, cpu, memory):
    """Load trusted dependencies, then lock down the process before reading stdin."""
    import errno
    import importlib
    import mmap
    import os
    import resource
    import socket

    try:
        import seccomp as sc
    except ImportError:
        import pyseccomp as sc

    if mode not in ("equiv", "solve") or cpu < 1 or memory < 1:
        raise ValueError("invalid MATH worker arguments")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    # No files can be opened once the filter is installed, including Python modules.
    for module in (
        "math",
        "cmath",
        "decimal",
        "fractions",
        "itertools",
        "collections",
        "functools",
        "statistics",
        "operator",
        "random",
        "re",
        "sympy",
    ):
        importlib.import_module(module)
    if mode == "solve":
        # SymPy may import submodules lazily. Warm up only with trusted constants.
        from sympy import Rational, sqrt

        if sqrt(Rational(4, 9)) != Rational(2, 3):
            raise RuntimeError("SymPy initialization failed")
    if mode == "equiv":
        # Initialize the LaTeX parser and its lazy dependencies on trusted input.
        if not run({"mode": "equiv", "values": [r"\frac{1}{2}", "0.5"]}):
            raise RuntimeError("math-verify initialization failed")
    policy = sc.SyscallFilter(defaction=sc.ERRNO(errno.EPERM))
    policy.set_attr(sc.Attr.CTL_NNP, 1)
    policy.set_attr(sc.Attr.CTL_TSYNC, 1)
    for call in (
        "exit",
        "exit_group",
        "brk",
        "munmap",
        "mremap",
        "madvise",
        "futex",
        "clock_gettime",
        "gettimeofday",
        "getrusage",
        "getrandom",
        "rt_sigaction",
        "rt_sigprocmask",
        "rt_sigreturn",
        "sigaltstack",
        "alarm",
        "setitimer",
        "getitimer",
        "getpid",
        "gettid",
        "sched_yield",
    ):
        policy.add_rule(sc.ALLOW, call)
    policy.add_rule(
        sc.ALLOW,
        "mmap",
        sc.Arg(2, sc.MASKED_EQ, mmap.PROT_EXEC, 0),
        sc.Arg(3, sc.MASKED_EQ, mmap.MAP_ANONYMOUS, mmap.MAP_ANONYMOUS),
    )
    policy.add_rule(sc.ALLOW, "read", sc.Arg(0, sc.EQ, 0))
    for fd in (1, 2):
        policy.add_rule(sc.ALLOW, "write", sc.Arg(0, sc.EQ, fd))
    policy.load()
    # Verify denial before accepting any model-generated content.
    for probe in (lambda: os.open("/dev/null", os.O_RDONLY), socket.socket):
        try:
            probe()
        except PermissionError as exc:
            if exc.errno == errno.EPERM:
                continue
            raise
        raise RuntimeError("seccomp isolation check failed")


def run(req):
    if req["mode"] == "equiv":
        from math_verify import parse, verify

        a, b = [parse("$" + s + "$", parsing_timeout=2) for s in req["values"]]
        if req.get("require_parsed") and not (a and b):
            return None
        return bool(a and b and verify(a, b))
    code = compile(req["source"], "<submission>", "exec")
    if req["mode"] == "compile":
        return True
    env = {"__name__": "__main__"}
    buf = io.StringIO()
    value = req.get("input", "")
    raw = value if isinstance(value, str) else json.dumps(value)
    sys.stdin = io.TextIOWrapper(io.BytesIO(raw.encode()), encoding="utf-8")
    with redirect_stdout(buf):
        exec(code, env)
        if req["mode"] == "solve":
            return str(env["solve"]())
        if req.get("fn"):
            fn = getattr(env["Solution"](), req["fn"]) if "Solution" in env else env[req["fn"]]
            if isinstance(value, str):
                value = [json.loads(x) for x in value.splitlines()]
            return fn(**value) if isinstance(value, dict) else fn(*value)
    return buf.getvalue()


if __name__ == "__main__":
    isolated = len(sys.argv) > 1
    if isolated:
        try:
            if len(sys.argv) != 5 or sys.argv[1] != "--seccomp":
                raise ValueError("invalid sandbox invocation")
            isolate_math(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
        except BaseException as e:
            print(f"seccomp initialization failed: {e}", file=sys.stderr)
            sys.exit(125)
    try:
        request = json.load(sys.stdin)
        if isolated and request["mode"] != sys.argv[2]:
            raise ValueError("unexpected worker mode")
        print(json.dumps({"result": run(request)}, allow_nan=False))
    except SyntaxError as e:
        print(json.dumps({"error": "compile", "detail": str(e)}))
    except BaseException as e:
        print(json.dumps({"error": "runtime", "detail": str(e)[:500]}))
