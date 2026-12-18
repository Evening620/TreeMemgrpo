"""Runs only inside an ephemeral isolated container. Never send expected outputs."""

import io
import json
import sys
from contextlib import redirect_stdout


def run(req):
    if req["mode"] == "equiv":
        from math_verify import parse, verify

        a, b = [parse("$" + s + "$", parsing_timeout=2) for s in req["values"]]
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
    try:
        print(json.dumps({"result": run(json.load(sys.stdin))}, allow_nan=False))
    except SyntaxError as e:
        print(json.dumps({"error": "compile", "detail": str(e)}))
    except BaseException as e:
        print(json.dumps({"error": "runtime", "detail": str(e)[:500]}))
