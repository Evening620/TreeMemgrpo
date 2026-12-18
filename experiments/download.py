import json
from pathlib import Path

from huggingface_hub import model_info, snapshot_download

from treemem.config import cli


def main():
    c, _ = cli()
    root = Path(c.models)
    lock = {}
    for key in ("router", "embedding", "agent", "weak", "rm"):
        if key == "agent" and c.model.backend != "hf" and c.model.api_tokenizer:
            key = "api_tokenizer"
        repo = c.model[key]
        if Path(repo).is_dir():
            continue
        rev = model_info(repo, revision=c.model.revision).sha
        path = repo.replace("/", "--") + "-" + rev
        snapshot_download(repo, revision=rev, local_dir=root / path)
        lock[repo] = dict(sha=rev, path=path)
    root.mkdir(exist_ok=True, parents=True)
    (root / "lock.json").write_text(json.dumps(lock, indent=2))


if __name__ == "__main__":
    main()
