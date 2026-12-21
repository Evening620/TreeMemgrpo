#!/usr/bin/env bash
# Run from the quick experiment root on the AutoDL server.
set -euo pipefail
export TREEMEM_ENV=base REQUIRE_PREINSTALLED_TORCH=1 MATH_SANDBOX=seccomp
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
source scripts/common.sh
root=${TREEMEM_FORMAL_DIR:-/root/autodl-tmp/treemem-math}
export MODEL_DIR="$root/models" DATA_DIR="$root/data" HF_HOME="$root/hf"
export AGENT_MODEL_ID=Qwen/Qwen3-4B-Instruct-2507 ROUTER_MODEL_ID=Qwen/Qwen3-4B-Base
export EMBEDDING_MODEL_ID=Qwen/Qwen3-Embedding-0.6B DTYPE=bfloat16
if pgrep -af '^[^ ]*python[0-9.]* (-u )?-m experiments[.](train|run_matrix|validate_memory) '; then
  echo 'Training still active. Run this diagnostic after it exits.'
  exit 1
fi
python -u - <<'PY'
from collections import Counter
import random
import torch
from treemem.config import config, digest, seed_all
from treemem.datasets.splits import Split
from treemem.runtime import Runtime
from treemem.tree.explore import Explorer
from treemem.agents.registry import legal
c=config("math","pilot",["seed=42","model.template=math-v4","model.backend=hf","model.offline=true",
    "train.tree_calls=32","train.depth=8","model.generation=1536",
    "train.batch=4","train.accumulate=1","train.rounds=5",
    "memory.validation_source=all_wrong"])
assert torch.cuda.is_available()
seed_all(c.seed)
data=Split(c,"train")
key=random.Random(c.seed).sample(sorted(data.tasks),4)[0]
print("Pilot first training task",key[:10],"diagnostic only, max 8 calls")
r=Runtime(c,data,torch.device("cuda"))
r.net.eval().requires_grad_(False)
seed_all(int(digest([c.seed,1,key])[:8],16))
r.meter.reset(c.train.tree_calls,c.train.tokens)
r.meter.probe_limit=8
r.meter.report=lambda event: print(event, "calls", r.meter["calls"], "budget_tokens",r.meter["tokens"])
original=r.pool.call
counts=Counter()
class EndProbe(Exception):
    pass
def observe(s,role,boundary="",**kwargs):
    before=r.meter["output_tokens"]
    ok=original(s,role,boundary,**kwargs)
    size=r.meter["output_tokens"]-before
    raw=s.history[-1]["output"]
    counts[role,"accepted" if ok else "invalid"]+=1
    print(f"call={r.meter['calls']} role={role} ok={ok} tokens={size} next={legal(s)} answer_present={bool(s.answer)}")
    print("issue", s.history[-1].get("issue"), "recovered",s.history[-1].get("recovered"))
    if ok and role=="N":
        print("candidate",repr(s.answer), "correct",r.judge.reward(s,c)>0)
    if ok and role=="C":
        print("sandbox",repr(s.fields.get("C"))[:200])
    if not ok:
        print("reason",repr(s.feedback[:400]))
        print("start",repr(raw[:160]),"end",repr(raw[-160:]))
    if r.meter["calls"]>=8:
        raise EndProbe
    return ok
r.pool.call=observe
try:
    Explorer(r).sample(r.start(key),c.train.history)
except EndProbe:
    pass
finally:
    print("Summary",dict(counts))
    print("Usage", {k:r.meter[k] for k in ("calls","atomic","tokens","input_tokens","output_tokens","continuations","continuation_input_tokens","continuation_output_tokens","continuation_skipped")})
    print("Diagnostics",{k:v for k,v in r.meter.items() if k.startswith(("invalid_","reboxed_","at_limit_","issue_","recovered_","handoffs"))})
    r.world.close()
PY
