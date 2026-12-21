"""Use the repository's frozen agents, tree sampler, credit assignment, loss and judges."""

import json
import time
from statistics import mean

import torch

from pilot.structures import observations
from treemem.agents.math_format import unfence
from treemem.agents.registry import Pool, prompt
from treemem.config import digest, seed_all
from treemem.evaluators.judge import Submission
from treemem.models.frozen import Exhausted
from treemem.runtime import Runtime
from treemem.training.loss import loss
from treemem.tree.explore import Explorer


class PilotPool(Pool):
    paired = False

    def call(self, s, r, *args, **kwargs):
        # Identical roles at identical positions get the same generation randomness,
        # even when one arm commits to a macro and skips a routing decision.
        if self.paired:
            seed_all(int(digest([self.cfg.seed, s.task, s.cost, r])[:8], 16))
        ok = super().call(s, r, *args, **kwargs)
        if ok and s.domain == "code" and r in ("C", "V", "R") and s.answer:
            # Elapsed Docker time would otherwise change prompts between arms.
            report = s.fields["report"]
            report.pop("seconds", None)
            s.feedback = s.history[-1]["feedback"] = json.dumps(report)[:2500]
        return ok


class Pilot(Runtime):
    def switch(self, data):
        super().switch(data)
        self.pool = PilotPool(self.c, self.agent, self.weak, self.box, data.oracles)
        self.pool.paired = data.split != "train"
        if self.c.domain == "code":
            # Only remove a single enclosing Markdown fence. Never execute on the host.
            formats = {prompt("code", "C"): "python|py", prompt("code", "R"): "diff|patch"}
            self.pool.agent = lambda system, payload: unfence(
                self.agent(system, payload), formats.get(system, "json")
            )

    def reset(self, task, train=False):
        c = self.c
        seed_all(int(digest([c.seed, task])[:8], 16))
        # No cross-question or cross-arm state cache advantage.
        self.encoder.cache.clear()
        self.meter.reset(
            c.train.tree_calls if train else c.infer.calls,
            c.train.tokens if train else c.infer.tokens,
        )
        self.started = time.monotonic()

    def advance(self, s, a, depth, commit=False):
        # A clone inherits its parent's path count. This field never enters a prompt.
        before = self.meter["input_tokens"] + self.meter["output_tokens"]
        try:
            super().advance(s, a, depth, commit)
        finally:
            used = self.meter["input_tokens"] + self.meter["output_tokens"] - before
            s.path_tokens = getattr(s, "path_tokens", 0) + used

    def metrics(self):
        m = self.meter
        keys = (
            "tokens",
            "input_tokens",
            "output_tokens",
            "state_tokens",
            "calls",
            "routes",
            "tools",
            "invalid_calls",
            "context_overflow",
            "macro_aborts",
            "macro_completed",
        )
        return dict(seconds=time.monotonic() - self.started, **{k: m[k] for k in keys})

    def sample(self, task, history):
        self.reset(task, train=True)
        roots = Explorer(self).sample(self.start(task), history)
        leaves = [n for root in roots for n in root.walk() if not n.edges]
        row = dict(
            task=task,
            value=mean(root.value for root in roots),
            leaves=len(leaves),
            any_correct=any(n.value > 0 for n in leaves),
            replay_agent_tokens=sum(getattr(n.state, "path_tokens", 0) for n in leaves),
            path_calls=sum(n.state.cost for n in leaves),
            **self.metrics(),
        )
        if self.c.method == "flat":
            row["fragments"] = list(observations(roots, self.c.memory))
        return roots, row

    def run_path(self, start, bank=None, capture=None):
        """Greedy width-one inference. Execute at most one retrieved sequence per task."""
        state = start.clone()
        cfg = self.c.infer
        chosen = position = None
        try:
            while state.cost < cfg.depth and state.decisions < self.c.train.decisions:
                if chosen is None and bank is not None:
                    match = next(bank.lookup(state, cfg.depth - state.cost), None)
                    if match:
                        chosen, macro = match
                        position = state.cost
                        self.macro(state, macro, cfg.depth)
                        continue
                prefix_tokens = self.meter["tokens"]
                d = self.decide(state, cfg.depth)
                if d is None:
                    break
                if capture is not None:
                    capture.append((state.clone(), prefix_tokens))
                if state.valid and d.old[-1] >= cfg.halt:
                    break
                self.advance(state, d.ids[int(d.act.argmax())], cfg.depth)
        except Exhausted:
            self.meter["exhausted"] += 1
        ok, _ = self.judge.final(state, Submission(state.task, state.answer))
        return dict(
            task=state.task,
            score=int(ok),
            valid=state.valid,
            roles=state.roles(),
            reward=float(ok) * (1 - self.c.train.lambda_c * state.cost / cfg.depth),
            selected=chosen,
            position=position,
            exhausted=self.meter["exhausted"],
            **self.metrics(),
        )

    def evaluate(self, task, bank=None):
        self.reset(task)
        return self.run_path(self.start(task), bank)

    def validate_task(self, task, candidates):
        if self.data.split != "validation":
            raise ValueError("Only validation tasks may supply registration evidence")
        self.reset(task)
        snapshots = []
        free = self.run_path(self.start(task), capture=snapshots)
        pairs = {}
        for s, prefix_tokens in snapshots:
            for key, macro in candidates.lookup(s, self.c.infer.depth - s.cost):
                if key in pairs:
                    continue
                # Reuse the unchanged prefix and the already observed free continuation.
                self.reset(task)
                self.meter.calls -= s.cost
                self.meter.tokens -= prefix_tokens
                try:
                    forced = s.clone()
                    completed = self.macro(forced, macro, self.c.infer.depth)
                    cost = forced.cost - s.cost
                    result = self.run_path(forced)
                except Exhausted:
                    completed, cost = False, 0
                    result = dict(reward=0, exhausted=1, **self.metrics())
                pairs[key] = {
                    "task": task,
                    "prefix": s.roles(),
                    "forced": result["reward"],
                    "free": free["reward"],
                    "gain": result["reward"] - free["reward"],
                    "cost": cost,
                    "completed": completed,
                    "overflow": bool(result["exhausted"] or free["exhausted"]),
                    "extra_tokens": result["tokens"],
                    "extra_calls": result["calls"],
                }
        return {"task": task, "free": free, "pairs": pairs}


def train(run, data, tasks, method, path, initial):
    """One pass without replacement. Both arms start from the same two heads."""
    run.switch(data)
    run.c.method = method
    t = run.c.train
    run.net.load_state_dict(initial)
    opt = torch.optim.AdamW(run.net.parameters(), lr=t.lr, weight_decay=t.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, ((len(tasks) + t.batch - 1) // t.batch) * t.epochs
    )
    rows, history = [], t.history
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        run.net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rows, history = ck["rows"], ck["history"]
        if [r["task"] for r in rows] != tasks[: len(rows)]:
            raise ValueError(f"Training task mismatch in {path}")
    for i in range(len(rows), len(tasks), t.batch):
        run.net.eval()
        groups = []
        for task in tasks[i : i + t.batch]:
            roots, row = run.sample(task, history)
            groups.append(roots)
            rows.append(row)
            print(
                f"{method} {len(rows)}/{len(tasks)} tokens={row['tokens']} leaves={row['leaves']}",
                flush=True,
            )
        run.net.train()
        for _ in range(t.epochs):
            opt.zero_grad(set_to_none=True)
            for roots in groups:
                objective, _ = loss(roots, run.net, run.c)
                (objective / len(groups)).backward()
            torch.nn.utils.clip_grad_norm_(
                run.net.parameters(), t.grad_clip, error_if_nonfinite=True
            )
            opt.step()
            sched.step()
        history = mean(row["value"] for row in rows[i:])
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "net": run.net.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "rows": rows,
                "history": history,
            },
            tmp,
        )
        tmp.replace(path)
    run.net.eval()
    return rows
