import random

import torch

from treemem.config import digest, seed_all
from treemem.environments.state import State
from treemem.memory.failures import use_failure_pool
from treemem.memory.library import channels, prototypes, screen, statistics
from treemem.models.frozen import Exhausted


def rollout(r, s, exclude="", forced=None, capture=None):
    try:
        return _continue(r, s.clone(), exclude, forced, capture)
    except Exhausted:
        r.meter["validation_overflows"] += 1
        return 0.0


def _continue(r, s, exclude, forced, capture):
    depth = r.c.train.depth
    start_cost = s.cost
    if forced:
        try:
            completed = r.macro(s, forced, depth)
        finally:
            r.forced_cost = s.cost - start_cost
        if not completed and r.judge.split == "train":
            # An aborted commitment cannot claim a rescue by a later free continuation.
            return 0.0
    while not s.terminal:
        d = r.decide(s, depth, training=True, exclude=exclude)
        if d is None:
            if s.domain == "alfworld" and s.valid:
                r.world.commit(s)
                continue
            break
        if capture is not None:
            capture.append(s.clone())
        action = d.ids[int(torch.multinomial(d.old, 1))]
        r.advance(s, action, depth, commit=True)
    return r.judge.reward(s, r.c)


def paired(r, s, macro, seed, *, failure_batch=None):
    if failure_batch is not None:
        if not (
            r.judge.split == r.data.split == "train"
            and use_failure_pool(r.c.memory)
            and s.task in failure_batch
            and s.task in r.data.tasks
        ):
            raise PermissionError("not a sampled all-wrong training task")
    elif r.judge.split not in ("validation", "audit", "dev"):
        raise PermissionError("invalid pair split")
    if not macro.eligible(s, r.c.train.depth - s.cost):
        raise ValueError("ineligible pair")
    outcomes = []
    before = r.meter["validation_overflows"] if failure_batch is not None else 0
    for force in (macro, None):
        seed_all(seed)
        outcomes.append(rollout(r, s, macro.id, force))
    row = dict(
        snapshot=s.snapshot(),
        task=s.task,
        gain=outcomes[0] - outcomes[1],
        forced=outcomes[0],
        free=outcomes[1],
        cost=getattr(r, "forced_cost", len(macro.roles)),
        seed=seed,
        library=r.lib.version,
    )
    if failure_batch is not None:
        row["failure"] = failure_batch[s.task]
        row["overflow"] = r.meter["validation_overflows"] > before
    return row


def enrich(r, rows):
    m = r.c.memory
    for row in rows:
        s = State(**row["snapshot"])
        row["a"], row["b"] = channels(r.enc, s, m, True)
        row["encoding"] = (r.enc.revision, r.c.model.template, m.mode, m.order)
    return rows


def rebuild(r):
    for macro in r.lib.items.values():
        macro.pairs = prototypes(
            enrich(r, macro.raw), r.c.memory, macro.version, macro.stats["delta"]
        )
        macro.embedding = r.enc.encode([macro.description], "action")[0]


def reject(stats, m):
    if stats["n"] < max(2, m.min_tasks):
        return "sample"
    if stats["cost"] > m.limit:
        return "cost"
    if stats["mean" if m.rule == "mean" else "lcb"] <= 0:
        return "gain"
    return ""


def validate(r, tasks, proposals=None, archive=None, *, failure_batch=None):
    m = r.c.memory
    pooled = use_failure_pool(m)
    if pooled:
        if not (
            r.judge.split == r.data.split == "train"
            and failure_batch is not None
            and set(tasks) == set(failure_batch)
            and len(tasks) == len(failure_batch) <= m.validation_size
            and all(task in r.data.tasks for task in tasks)
        ):
            raise PermissionError("registration requires the selected failure batch")
        if len(tasks) < m.min_tasks:
            return r.lib, []
    elif r.judge.split != "validation" or failure_batch is not None:
        raise PermissionError("registration requires validation")
    proposals = screen(r.lib, m, r.c.manual) if proposals is None else proposals
    if not proposals:
        return r.lib, []
    snapshots = []
    if m.rule not in ("manual", "frequency"):
        for task in tasks:
            rollout(r, r.start(task), capture=snapshots)
    delta = m.delta / len(proposals)
    accepted = []
    log = []
    for macro in proposals:
        extra = {}
        if m.rule in ("manual", "frequency"):
            rows = [
                dict(task=s["task"], snapshot=s, gain=None, cost=cost)
                for _, cost, s in r.lib.observations[macro.roles]
            ]
            stats = dict(
                n=len(set(x["task"] for x in rows)), mean=None, lcb=None, cost=len(macro.roles)
            )
            reason = ""
        else:
            # A previous successful exploration of this ID may have proposed this macro.
            sources = (
                {obs[2]["task"] for obs in r.lib.observations.get(macro.roles, [])}
                if pooled
                else set()
            )
            rows = [
                paired(
                    r,
                    s,
                    macro,
                    int(
                        digest(
                            [r.c.seed, failure_batch[s.task]["last_sampled"], s.task, s.decisions]
                        )[:8],
                        16,
                    )
                    if pooled
                    else random.randrange(2**31),
                    failure_batch=failure_batch,
                )
                for s in snapshots
                if s.task not in sources and macro.eligible(s, r.c.train.depth - s.cost)
            ]
            stats = statistics(rows, delta)
            reason = reject(stats, m)
            if pooled:
                rescued = {
                    x["task"]
                    for x in rows
                    if x["forced"] > 0 and x["free"] == 0 and not x["overflow"]
                }
                extra = dict(
                    rescued_tasks=len(rescued),
                    excluded_tasks=len(sources.intersection(tasks)),
                    overflows=sum(x["overflow"] for x in rows),
                )
                if extra["overflows"]:
                    reason = "overflow"
                elif not reason and len(rescued) < m.min_rescued_tasks:
                    reason = "no_rescue"
        source = (
            "all_wrong"
            if pooled
            else ("discovery" if m.rule in ("manual", "frequency") else "heldout")
        )
        macro.stats = dict(**stats, delta=delta, source=source, **extra)
        log.append(
            dict(
                id=macro.id,
                kind=macro.kind,
                frequency=macro.count,
                entry=macro.entry,
                reason=reason,
                accepted=not reason,
                **macro.stats,
            )
        )
        if archive is not None:
            from treemem.training.checkpoint import atomic

            atomic(
                archive / (macro.id.replace(":", "_") + ".pt"),
                dict(
                    rows=rows,
                    decision=log[-1],
                    revisions=r.revisions,
                    template=r.c.model.template,
                    library=r.lib.version,
                ),
            )
        if not reason:
            macro.version = r.lib.version + 1
            macro.raw = enrich(r, rows)
            macro.pairs = prototypes(rows, m, macro.version, delta)
            macro.embedding = r.enc.encode([macro.description], "action")[0]
            accepted.append(macro)
    if pooled and not accepted:
        return r.lib, log
    return r.lib.publish(accepted), log
