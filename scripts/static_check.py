"""Offline source checks only. No project code is imported or executed."""

import ast
import hashlib
import json
import subprocess
import tomllib
from pathlib import Path

import yaml


def check_configs(configs):
    required = {
        "default",
        "accelerate",
        "models/default",
        "training/default",
        "inference/default",
        "experiments/matrix",
        "ablations/D",
        "ablations/pilot",
        "ablations/heldout",
        "ablations/manual",
        "baselines/flat",
    }
    assert required <= configs.keys(), sorted(required - configs.keys())
    grid = configs["experiments/matrix"]
    assert set(grid["domains"]) == {"math", "code", "alfworld"}
    assert set(grid["main"]) == {"D", "multi"}
    assert set(grid["deployment"]) == {
        "atomic",
        "no_recall",
        "weak",
        "noise",
        "shuffle",
        "delete",
        "both",
    }
    assert set(grid["width_sweep"]) == {"shared", "independent", "weak", "noise"}
    manual = configs["ablations/manual"]["manual_by_domain"]
    assert set(manual) == set(grid["domains"])
    assert configs["training/default"]["memory"]["rule"] == "lcb"
    assert configs["domains/math"]["sandbox"]["backend"] == "seccomp"
    assert configs["default"]["sandbox"]["backend"] == "docker"
    base = {}
    for key in ("default", "models/default", "training/default", "inference/default"):
        base.update(configs[key])
    for domain in grid["domains"]:
        data = configs["domains/" + domain]
        assert data["domain"] == domain and "manual" not in data
        assert grid["depths"][domain] and manual[domain]
        for seq in manual[domain]:
            assert set(seq) <= set("PNCVR") and len(seq) in base["memory"]["lengths"]
    variants = {}
    for key, data in configs.items():
        folder, _, name = key.partition("/")
        if folder not in ("ablations", "baselines", "inference") or name == "default":
            continue
        assert name not in variants, key
        variants[name] = data
        for field, value in data.items():
            if field == "manual_by_domain" and name == "manual":
                continue
            if field == "checkpoint_source":
                assert value == "D", key
                continue
            assert field in base, (key, field)
            if isinstance(value, dict):
                assert value.keys() <= base[field].keys(), (key, field)
    scheduled = {"pilot", "heldout", "flat"}
    for group in ("main", "baselines", "retrain", "deployment", "width_sweep"):
        scheduled.update(grid[group])
    for domain in grid["domains"]:
        scheduled.update(grid["domain_baselines"][domain])
    assert scheduled == variants.keys(), sorted(scheduled ^ variants.keys())
    deployment = {"multi", *grid["deployment"], *grid["width_sweep"]}
    assert {name for name, data in variants.items() if "checkpoint_source" in data} == deployment
    for f in ("treemem/models/__init__.py", "treemem/models/frozen.py"):
        assert Path(f).is_file(), f


def main():
    tomllib.loads(Path("pyproject.toml").read_text())
    yaml.safe_load(Path("environment.yml").read_text())
    configs = list(Path("configs").rglob("*.yaml"))
    parsed = {}
    for path in configs:
        data = yaml.safe_load(path.read_text())
        assert isinstance(data, dict), path
        parsed[path.relative_to("configs").with_suffix("").as_posix()] = data
    check_configs(parsed)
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
