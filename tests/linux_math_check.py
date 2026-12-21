"""Explicit server preflight for the Linux MATH experiments, outside default test discovery."""

import pytest

from treemem.agents.math_format import calculation_source
from treemem.config import config
from treemem.models.frozen import Meter
from treemem.tools.sandbox import Sandbox


def test_math_seccomp():
    m = Meter()
    m.reset()
    box = Sandbox(config("math", overrides=["sandbox.backend=seccomp"]), m)
    source = "from fractions import Fraction\ndef solve(): return Fraction(2,6)"
    assert box.run("solve", source) == {"result": "1/3"}
    source = "from sympy import Rational, sqrt\ndef solve(): return sqrt(Rational(4, 9))"
    assert box.run("solve", source) == {"result": "2/3"}
    for expression in ("sp.sqrt(7)", "result = sp.sqrt(7)\nresult"):
        source = calculation_source(f"```python\nimport sympy as sp\n{expression}\n```")
        assert box.run("solve", source) == {"result": "sqrt(7)"}
    assert box.run("equiv", values=[r"\frac{1}{2}", "0.5"]) == {"result": True}
    assert box.run("equiv", values=["1", "2"]) == {"result": False}
    for operation in ("open('/dev/null')", "__import__('socket').socket()"):
        denied = box.run("solve", f"def solve(): return {operation}")
        assert denied.get("error") == "runtime" and "Errno 1]" in denied.get("detail", ""), denied
    with pytest.raises(ValueError, match="unsupported math tool"):
        box.run("case", "print(1)")
    with pytest.raises(ValueError, match="math domain"):
        Sandbox(config("code", overrides=["sandbox.backend=seccomp"]), m)
