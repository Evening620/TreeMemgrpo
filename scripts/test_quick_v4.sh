#!/usr/bin/env bash
# Run from the existing treemem-quick-v4 project root. Evaluate only.
set -euo pipefail
export TREEMEM_ENV=base REQUIRE_PREINSTALLED_TORCH=1 MATH_SANDBOX=seccomp
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
source scripts/common.sh
root=${TREEMEM_FORMAL_DIR:-/root/autodl-tmp/treemem-math}
run="$root/quick-v4/seed42"
[[ -s "$run/checkpoints/math/D/42/latest.pt" ]] || { echo "Missing $run/checkpoints/math/D/42/latest.pt"; exit 1; }
exec 9>"$run/run.lock"
flock -n 9 || { echo "Quick run still active"; exit 1; }
python - "$root" <<'PY'
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf
from treemem.inference.evaluate import evaluate

root = Path(sys.argv[1])
run = root / "quick-v4/seed42"
ck = torch.load(run / "checkpoints/math/D/42/latest.pt", map_location="cpu", weights_only=False)
c = OmegaConf.create(ck["config"])
if (c.domain, c.name, c.seed, c.model.template, ck["step"], c.train.rounds) != ("math", "D", 42, "math-v4", 10, 10):
    raise SystemExit("Expected a completed V4 D checkpoint, seed=42, step=10")
training_hash = ck["config_hash"]
del ck
if not torch.cuda.is_available():
    raise SystemExit("CUDA not available")
c.data, c.models = str(root / "data"), str(root / "models")
c.output, c.checkpoints = str(run / "outputs"), str(run / "checkpoints")
c.model.offline, c.model.backend, c.sandbox.backend = True, "hf", "seccomp"
dest = Path(c.output) / "math/D/42/test"
manifest = json.loads((root / "data/math/manifest.json").read_text())
n = sum(row["split"] == "test" for row in manifest["rows"].values())
print(f"D seed=42 test questions={n} threshold={c.memory.threshold} weight={c.memory.lambda_struct}")
print("Predictions", dest / "predictions.jsonl")
if not (dest / "complete").exists():
    evaluate(c, SimpleNamespace(split="test", tag="D", source="D"))
meta = json.loads((dest / "meta.json").read_text())
if meta.get("training") != training_hash or (dest / "complete").read_text() != meta["config_hash"] or meta["config"] != OmegaConf.to_container(c,resolve=True):
    raise SystemExit("Test configuration mismatch")
groups = defaultdict(lambda: [0,0,0])
seen = set()
with (dest / "predictions.jsonl").open() as f:
    for row in map(json.loads, f):
        key = row["task"]
        if key in seen or manifest["rows"][key]["split"] != "test":
            raise SystemExit("Unexpected task or duplicate")
        seen.add(key)
        for label in ("overall", "subset/"+row["subset"]):
            counts = groups[label]
            counts[0] += row["score"]
            counts[1] += 1
            counts[2] += int("failure" in row)
if not n or len(seen) != n:
    raise SystemExit("Test results incomplete")
summary = {}
for label, (correct, total, errors) in sorted(groups.items()):
    summary[label] = dict(correct=correct,total=total,accuracy=correct/total,exceptions=errors)
    print(f"{label}  {correct}/{total}  accuracy={correct/total:.2%}  exceptions={errors}")
(dest / "accuracy.json").write_text(json.dumps(summary, indent=2))
PY
