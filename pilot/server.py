"""Linux server preflight and explicit downloads. Run from the project root."""

import argparse
import importlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

MODELS = {
    "agent": os.getenv("AGENT_MODEL_ID", "Qwen/Qwen3-4B-Instruct-2507"),
    "router": os.getenv("ROUTER_MODEL_ID", "Qwen/Qwen3-4B-Base"),
    "embedding": os.getenv("EMBEDDING_MODEL_ID", "Qwen/Qwen3-Embedding-0.6B"),
}
ROOT = Path(os.getenv("MODEL_DIR", "models"))
LOCK = ROOT / "lock.json"


def settings(domain):
    from treemem.config import config

    c = config(domain, "A", ["model.offline=true"])
    for key, value in MODELS.items():
        c.model[key] = value
    return c


def read_lock():
    return json.loads(LOCK.read_text()) if LOCK.exists() else {}


def check_files(folder):
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        json.loads((folder / name).read_text())
    index = folder / "model.safetensors.index.json"
    parts = (
        set(json.loads(index.read_text())["weight_map"].values())
        if index.exists()
        else {"model.safetensors"}
    )
    if not parts:
        raise ValueError("空的权重索引")
    size = 0
    for name in parts:
        path = folder / name
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            if not 0 < length <= 100_000_000:
                raise ValueError(f"无效 safetensors 文件 {path}")
            header = json.loads(f.read(length))
        end = max(t["data_offsets"][1] for k, t in header.items() if k != "__metadata__")
        if path.stat().st_size != 8 + length + end:
            raise ValueError(f"权重截断 {path}")
        size += path.stat().st_size
    return f"{folder.resolve()}  {len(parts)} 个分片 {size / 1e9:.2f} GB"


def model_path(repo):
    row = read_lock().get(repo)
    if row:
        if not row.get("sha"):
            raise ValueError(f"{repo} 缺少版本记录")
        return ROOT / row["path"]
    if Path(repo).is_dir():
        return Path(repo)
    raise FileNotFoundError(f"{repo} 未在 {LOCK} 注册，也不是本地目录")


def download_models(source):
    ROOT.mkdir(parents=True, exist_ok=True)
    records = read_lock()
    for repo in MODELS.values():
        try:
            print("[复用]", check_files(model_path(repo)), flush=True)
            continue
        except (OSError, ValueError, KeyError) as exc:
            print("[需下载]", repo, exc, flush=True)
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or Path(repo).is_dir():
            raise ValueError(f"请修复本地目录或改用模型 ID: {repo}")
        base = source + "--" + repo.replace("/", "--")
        if source == "hf":
            from huggingface_hub import model_info, snapshot_download

            revision = model_info(repo).sha
            folder = ROOT / (base + "-" + revision)
            snapshot_download(
                repo,
                revision=revision,
                local_dir=folder,
                allow_patterns=["*.json", "*.txt", "*.safetensors", "*.jinja"],
                ignore_patterns=["*/*"],
                max_workers=3,
            )
            row = {"sha": revision}
        else:
            from experiments.prepare_modelscope import fetch, listing
            from treemem.config import digest

            files = listing("models", repo)
            names = sorted(
                n for n in files if re.fullmatch(r"[\w.-]+\.(?:safetensors|json|txt|jinja)", n)
            )
            folder = ROOT / ("pilot-" + base)
            folder.mkdir(exist_ok=True)
            hashes = {n: fetch("models", repo, files[n], folder / n) for n in names}
            row = {"sha": digest(hashes), "files": hashes}
        print("[已下载]", check_files(folder))
        records[repo] = dict(row, provider=source, path=folder.name)
        tmp = LOCK.with_suffix(".pilot.tmp")
        tmp.write_text(json.dumps(records, indent=2))
        tmp.replace(LOCK)


def check_data(domain):
    from pilot.data import select

    data, plan = select(settings(domain), [250, 100, 150], None)
    for split, keys in plan.items():
        for key in keys:
            label = data[split].labels[key]
            if not label.get("answer" if domain == "math" else "hidden"):
                raise ValueError(f"缺少答案或隐藏用例 {key}")
            if domain == "code":
                data[split].oracles.get(key)
    return "  ".join(f"{k}={len(v)}" for k, v in plan.items())


def download_data(domain):
    from treemem.datasets.splits import prepare

    c = settings(domain)
    base = Path(c.data) / domain
    if not (base / "manifest.json").exists():
        if domain == "math" and not (base / "input.jsonl").exists():
            from experiments.prepare_modelscope import dataset_rows

            cache = Path(c.data) / "modelscope-data"
            cache.mkdir(parents=True, exist_ok=True)
            base.mkdir(parents=True, exist_ok=True)
            tmp = base / "input.pilot.tmp"
            with tmp.open("w") as stream:
                for meta, q, aime, ans in dataset_rows(cache):
                    meta["provider"] = "modelscope"
                    row = {
                        "meta": meta,
                        "task": {"q": q, "public": {"aime": aime}},
                        "judge": {"answer": ans},
                    }
                    print(json.dumps(row), file=stream)
            tmp.replace(base / "input.jsonl")
        prepare(c)
    print(domain, check_data(domain))


def check_env():
    if not (3, 11) <= sys.version_info[:2] <= (3, 12):
        raise RuntimeError("项目要求 Python 3.11 或 3.12")
    errors = []
    for mod in (
        "torch",
        "transformers",
        "datasets",
        "huggingface_hub",
        "accelerate",
        "scipy",
        "omegaconf",
        "pydantic",
        "httpx",
        "unidiff",
        "pilot.engine",
    ):
        try:
            importlib.import_module(mod)
        except Exception as exc:  # noqa: BLE001 - report all independent failures
            errors.append(f"{mod} ({exc})")
    if errors:
        raise RuntimeError(", ".join(errors))
    import torch
    import transformers
    from packaging.specifiers import SpecifierSet

    if torch.__version__ not in SpecifierSet(">=2.7.1,<2.9"):
        raise RuntimeError(f"torch={torch.__version__}，请核对 requirements.txt 中的版本范围")
    return f"torch={torch.__version__} transformers={transformers.__version__} CUDA={torch.version.cuda}"


def check_gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch 无法使用 CUDA，请核对 nvidia-smi 和当前 Python 环境")
    dtype = getattr(torch, os.getenv("DTYPE", "bfloat16"))
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 GPU 不支持默认 BF16")
    x = torch.ones(64, 64, device="cuda", dtype=dtype)
    if not (x @ x).eq(64).all().item():
        raise RuntimeError("GPU 矩阵计算失败")
    free, total = torch.cuda.mem_get_info()
    return f"{torch.cuda.get_device_name()} {dtype} 空闲/总显存 {free / 2**30:.1f}/{total / 2**30:.1f} GiB"


def check_sandbox(domain):
    from treemem.tools.sandbox import Sandbox

    c = settings(domain)
    if c.sandbox.backend == "docker":
        subprocess.run(
            ["docker", "image", "inspect", c.sandbox.image],
            stdout=subprocess.DEVNULL,
            timeout=20,
            check=True,
        )
    box = Sandbox(c, Counter())
    if domain == "math":
        tests = [
            (box.run("solve", "def solve(): return 2+3"), "5"),
            (box.run("equiv", values=[r"\frac{1}{2}", "0.5"]), True),
        ]
    else:
        tests = [(box.run("case", "print(int(input())+1)", input="4\n"), "5\n")]
    for result, expected in tests:
        if result.get("result") != expected:
            raise RuntimeError(f"{c.sandbox.backend} 自检失败 {result}")
    return c.sandbox.backend


def load_test(domain):
    import torch

    from treemem.models.frozen import Frozen, Meter

    c = settings(domain)
    c.model.generation = 4
    meter = Meter()
    meter.reset()
    loaded = {key: Frozen(c, key, meter) for key in MODELS}
    for key in ("router", "embedding"):
        if not torch.isfinite(loaded[key].encode(["test"])[0]).all():
            raise RuntimeError(key)
    loaded["agent"]("Reply OK.", {"test": 1})
    return "三个模型同时加载、两路编码和短生成成功"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check", "models", "data"])
    p.add_argument("domain", nargs="?", choices=["math", "code", "both"], default="both")
    p.add_argument("--source", choices=["modelscope", "hf"], default="modelscope")
    p.add_argument("--load", action="store_true", help="在 GPU 上离线加载三个模型并执行短生成")
    a = p.parse_args()
    domains = ["math", "code"] if a.domain == "both" else [a.domain]
    print("Python", sys.executable, sys.version.split()[0])
    print("MODEL_DIR", ROOT.resolve(), "DATA_DIR", Path(os.getenv("DATA_DIR", "data")).resolve())
    if a.action == "models":
        return download_models(a.source)
    if a.action == "data":
        os.umask(0o077)
        for domain in domains:
            download_data(domain)
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    failed = []

    def check(title, fn, *args):
        try:
            print("[OK]", title, fn(*args), flush=True)
        except Exception as exc:  # noqa: BLE001 - report all independent failures
            print("[FAIL]", title, type(exc).__name__, exc, flush=True)
            failed.append(title)

    check("环境", check_env)
    check("GPU", check_gpu)
    for key, repo in MODELS.items():
        check(key + " " + repo, lambda name: check_files(model_path(name)), repo)
    for domain in domains:
        check(domain + " 数据", check_data, domain)
        check(domain + " 沙箱", check_sandbox, domain)
    if a.load and "GPU" not in failed:
        check("实际模型加载", load_test, domains[0])
    if failed:
        raise SystemExit("未通过项: " + ", ".join(failed))
    print("所选检查全部通过。")


if __name__ == "__main__":
    main()
