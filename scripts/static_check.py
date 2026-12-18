"""Offline source checks only. No project code is imported or executed."""

import ast
import hashlib
import json
import subprocess
import tomllib
from pathlib import Path

import yaml


def main():
    tomllib.loads(Path("pyproject.toml").read_text())
    yaml.safe_load(Path("environment.yml").read_text())
    configs = list(Path("configs").rglob("*.yaml"))
    for path in configs:
        assert isinstance(yaml.safe_load(path.read_text()), dict), path
    py = [
        p
        for root in ("experiments", "treemem", "scripts", "tests")
        for p in Path(root).rglob("*.py")
    ]
    functions = 0
    for path in py:
        tree = ast.parse(path.read_text(), filename=str(path), feature_version=(3, 11))
        compile(tree, str(path), "exec")
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("treemem.")
            ):
                target = Path(*node.module.split(".")).with_suffix(".py")
                assert target.exists(), target
                defs = {
                    n.name
                    for n in ast.walk(ast.parse(target.read_text()))
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                }
                defs.update(
                    n.id for n in ast.walk(ast.parse(target.read_text())) if isinstance(n, ast.Name)
                )
                assert all(n.name in defs for n in node.names), (path, node.names)
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                functions += 1
            if (
                isinstance(node, ast.Pass)
                or isinstance(node, ast.Name)
                and node.id == "NotImplementedError"
            ):
                raise ValueError(path)
    scripts = list(Path("scripts").glob("*.sh"))
    for path in scripts:
        subprocess.run(["bash", "-n", str(path)], check=True)
    hashes = json.loads(Path("docs/prompt_hashes.json").read_text())
    assert len(hashes) == 18
    for name, expected in hashes.items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
    print(
        f"Python {len(py)}, test definitions {functions}, YAML {len(configs) + 1}, Bash {len(scripts)}, prompts {len(hashes)}"
    )


if __name__ == "__main__":
    main()
