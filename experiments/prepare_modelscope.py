"""Prepare formal MATH inputs from ModelScope. Run from the project root."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

import requests

from treemem.config import config, digest
from treemem.datasets.splits import prepare
from treemem.evaluators.judge import boxed

BASE = "https://www.modelscope.cn"
MATH = "opencompass/competition_math"
AIME = "opencompass/AIME2025"
MODELS = (
    "Qwen/Qwen3-4B-Base",
    "Qwen/Qwen3-Embedding-0.6B",
    "Qwen/Qwen3-4B-Instruct-2507",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-Math-PRM-7B",
)

# Reviewed empty answer boxes in the ModelScope MATH training archive only.
# 7115: k divides n! + k for every 1 < k < n, so the prime count is zero.
# 7117: each n from 2 to 59 shares a prime factor with P, so P+n is composite.
# Bind corrections to the exact original JSON bytes. Other empty labels must fail.
REVIEWED_ZERO_COUNTS = {
    "MATH/train/number_theory/7115.json": "e560d183cd068fecad425f78d3e334cba687f10a21b6a5e7425f7476b4a50c88",
    "MATH/train/number_theory/7117.json": "f7abf6a5bdf6c795cd6fbf086e78889b6b170151e7059c5df9fa7165f18156bc",
}


def aime_label(value, name, index):
    # Accept an integer with an optional degree unit. Never extract arbitrary
    # digits from a formula, multiple answers, or a malformed label.
    text = str(value).strip()
    match = re.fullmatch(r"([0-9]{1,3})(?:\s*(?:°|\^\s*(?:\\circ|\{\s*\\circ\s*\})))?", text)
    if not match:
        raise ValueError((name, index, "invalid AIME label"))
    return match.group(1)


def math_label(row, name, raw):
    answer = boxed(row["solution"])
    if answer:
        return answer, None
    fallback = row.get("answer")
    if fallback is not None and str(fallback).strip():
        return str(fallback).strip(), "answer_field"
    # Unbraced TeX commands take one token. Only accept a terminal single digit.
    match = re.search(r"\\boxed\s+([0-9])\s*\$\s*\.?\s*\Z", row["solution"])
    if match:
        return match.group(1), "unbraced_box"
    if (
        name in REVIEWED_ZERO_COUNTS
        and hashlib.sha256(raw).hexdigest() == REVIEWED_ZERO_COUNTS[name]
    ):
        return "0", "reviewed_empty_box"
    raise ValueError(f"Review missing ground truth in {name}")


def listing(kind, repo):
    endpoint = "tree" if kind == "datasets" else "files"
    params = {"Revision": "master", "Recursive": "true"}
    if kind == "datasets":
        params.update(PageNumber=1, PageSize=100)
    url = f"{BASE}/api/v1/{kind}/{repo}/repo/{endpoint}"
    response = requests.get(url, params=params, timeout=(15, 60))
    response.raise_for_status()
    data = response.json()
    if not data.get("Data"):
        raise RuntimeError(f"{repo}: {data.get('Message')}")
    return {row["Path"]: row for row in data["Data"]["Files"] if row["Type"] == "blob"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(kind, repo, info, dest):
    name, size = info["Path"], int(info["Size"])
    expected = (info.get("Sha256") or "").lower()
    if size <= 0 or (info.get("IsLFS") and not re.fullmatch("[0-9a-f]{64}", expected)):
        raise ValueError(f"Invalid ModelScope metadata for {repo}/{name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if kind == "datasets":
        url = f"{BASE}/datasets/{repo}/resolve/master/{quote(name)}"
        params = {}
    else:
        url = f"{BASE}/api/v1/models/{repo}/repo"
        params = {"FilePath": name, "Revision": "master"}
    if dest.is_file() and dest.stat().st_size == size:
        checksum = sha256(dest)
        if not expected or checksum == expected:
            print("Reusing", dest)
            return checksum
    for attempt in range(4):
        offset = part.stat().st_size if part.exists() else 0
        if offset >= size:
            offset = 0
        print(f"{repo}/{name}  {offset}/{size} bytes")
        try:
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with requests.get(
                url, params=params, headers=headers, timeout=(20, 120), stream=True
            ) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Unexpected range response")
                else:
                    offset = 0
                with part.open("ab" if offset else "wb") as out:
                    for chunk in response.iter_content(2**20):
                        out.write(chunk)
                        if out.tell() > size:
                            raise ValueError(f"Oversized download for {name}")
                        if out.tell() // 2**28 > offset // 2**28:
                            print(f"  {out.tell() / size:.1%}")
                        offset = out.tell()
            if part.stat().st_size != size:
                raise OSError(f"Incomplete file {name}")
            checksum = sha256(part)
            if expected and checksum != expected:
                raise OSError(f"Checksum mismatch for {name}")
            part.replace(dest)
            return checksum
        except (requests.RequestException, OSError) as exc:
            if attempt == 3:
                raise
            print("Retrying", name, type(exc).__name__)
            time.sleep(2**attempt)


def dataset_rows(cache):
    files = listing("datasets", AIME)
    for paper in ("I", "II"):
        name = f"aime2025-{paper}.jsonl"
        path = cache / name
        rev = fetch("datasets", AIME, files[name], path)
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(rows) != 15:
            raise ValueError(f"Expected 15 tasks in {name}")
        for i, row in enumerate(rows):
            answer = aime_label(row.get("answer"), name, i)
            meta = dict(
                repo=AIME, subset=f"AIME2025-{paper}", revision=rev, index=i, source_split="test"
            )
            if answer != str(row["answer"]).strip():
                meta["label_handling"] = "degree_unit_removed"
                print(f"Normalized degree unit in {name}, row {i + 1}")
            yield meta, row["question"], True, answer

    path = cache / "MATH.zip"
    info = listing("datasets", MATH)["data/MATH.zip"]
    rev = fetch("datasets", MATH, info, path)
    with ZipFile(path) as archive:
        for split, count in (("test", 5000), ("train", 7500)):
            names = sorted(
                name
                for name in archive.namelist()
                if re.fullmatch(rf"(?:MATH/)?{split}/[^/]+/\d+\.json", name)
            )
            if len(names) != count:
                raise ValueError(f"Expected {count} MATH {split} tasks, found {len(names)}")
            for i, name in enumerate(names):
                raw = archive.read(name)
                row = json.loads(raw)
                answer, handling = math_label(row, name, raw)
                meta = dict(
                    repo=MATH, subset="math", revision=rev, index=i, source_split=split, file=name
                )
                if handling:
                    meta["label_handling"] = handling
                    print(f"{handling}: {name}")
                yield meta, row["problem"], False, answer


def prepare_data(root):
    c = config("math")
    c.data = str(root / "data")
    folder = Path(c.data) / "math"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    if manifest.is_file():
        if not json.loads(manifest.read_text()).get("rows"):
            raise ValueError(f"Empty manifest at {manifest}. Select a fresh TREEMEM_FORMAL_DIR.")
        print("Reusing existing manifest", folder)
        return
    local = folder / "input.jsonl"
    if not local.exists():
        temp = folder / "modelscope.jsonl.tmp"
        with temp.open("w", encoding="utf-8") as stream:
            for meta, question, aime, answer in dataset_rows(root / "modelscope-data"):
                meta["provider"] = "modelscope"
                task = dict(q=question, public=dict(aime=aime))
                print(
                    json.dumps(dict(meta=meta, task=task, judge=dict(answer=answer))), file=stream
                )
        temp.replace(local)
    else:
        print("Using existing local input", local)
    prepare(c)


def prepare_models(root):
    folder = root / "models"
    lock = folder / "lock.json"
    if lock.is_file():
        prior = json.loads(lock.read_text())
        for repo in MODELS:
            if repo not in prior:
                raise ValueError(f"{repo} missing from {lock}. Select a fresh TREEMEM_FORMAL_DIR.")
            directory = folder / prior[repo]["path"]
            index = directory / "model.safetensors.index.json"
            weights = (
                set(json.loads(index.read_text())["weight_map"].values())
                if index.is_file()
                else {"model.safetensors"}
            )
            for filename in weights | {"config.json", "tokenizer.json", "tokenizer_config.json"}:
                if not (directory / filename).is_file():
                    raise FileNotFoundError(directory / filename)
        print("Reusing existing model lock", lock)
        return
    records = {}
    for repo in MODELS:
        files = listing("models", repo)
        names = sorted(
            name for name in files if re.fullmatch(r"[\w.-]+\.(?:safetensors|json|txt|jinja)", name)
        )
        if not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= set(names):
            raise ValueError(f"Missing model configuration in {repo}")
        directory = folder / ("modelscope--" + repo.replace("/", "--"))
        hashes = {name: fetch("models", repo, files[name], directory / name) for name in names}
        index = "model.safetensors.index.json"
        required = {"model.safetensors"}
        if index in hashes:
            required = set(json.loads((directory / index).read_text())["weight_map"].values())
        if not required or not required <= hashes.keys():
            raise ValueError(f"Missing weight shards in {repo}")
        records[repo] = dict(
            path=directory.name, sha=digest(hashes), provider="modelscope", files=hashes
        )
    temp = folder / "modelscope.lock.tmp"
    temp.write_text(json.dumps(records, indent=2))
    temp.replace(lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-only",
        action="store_true",
        help="Prepare the data without downloading model weights.",
    )
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    root = Path(os.environ.get("TREEMEM_FORMAL_DIR", "outputs/math-formal")).resolve()
    print("ModelScope formal MATH directory", root)
    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".modelscope-prepare.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another ModelScope preparation is running in this directory.")
        prepare_data(root)
        print("Data ready:", root / "data" / "math" / "manifest.json")
        if args.data_only:
            return
        prepare_models(root)
    print("Inputs ready. Run bash scripts/math_formal.sh check with the same TREEMEM_FORMAL_DIR.")


if __name__ == "__main__":
    main()
