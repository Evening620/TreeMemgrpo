import torch

from treemem.agents.registry import prompt
from treemem.evaluators.judge import matrix
from treemem.models.frozen import Exhausted


def allocate(front, finished, cfg):
    primary = []
    extra = []
    for s, d in front:
        u = d.act
        best = int(torch.multinomial(u, 1)) if cfg.independent else int(u.argmax())
        primary.append((s, d.ids[best]))
        if not cfg.independent:
            extra.extend(
                (float(p), s, d.ids[j])
                for j, p in enumerate(u)
                if j != best and p >= cfg.branch and p >= cfg.rho * u[best]
            )
    room = cfg.width - finished - len(primary)
    if room < 0:
        raise ValueError("width exceeded")
    return primary + [(s, a) for _, s, a in sorted(extra, key=lambda row: -row[0])[:room]]


def select(agent, domain, options):
    key = agent(prompt(domain, "Agg"), dict(candidates=options))
    return key if key in options else None


def aggregate(r, paths):
    m = r.meter
    m.reserve_calls = m.reserve_tokens = 0
    valid = {f"id{i}": s for i, s in enumerate(paths) if s.valid}
    if len(valid) <= 1:
        return next(iter(valid.values()), None)
    if m["agg"] >= r.c.infer.aggregations:
        return None
    if r.c.domain == "code":
        common = []
        for s in paths:
            for x in s.trusted:
                if x not in common:
                    common.append(x)
        options = {k: matrix(r.box, s.answer, common, s.public.get("fn")) for k, s in valid.items()}
        valid = {k: s for k, s in valid.items() if not options[k]["error"]}
        options = {k: options[k] for k in valid}
    else:
        options = {}
        for k, s in valid.items():
            options[k] = dict(
                problem=s.q,
                candidate=s.answer,
                steps=s.fields.get("steps"),
                verdict=s.fields.get("V"),
                feedback=s.feedback[:512],
            )
            if s.domain == "alfworld":
                options[k].update(
                    observation=s.public.get("observation"), facts=s.fields.get("facts")
                )
    if len(valid) <= 1:
        return next(iter(valid.values()), None)
    m["agg"] += 1
    return valid.get(select(r.agent, r.c.domain, options))


def stage(r, start, probe=None):
    cfg, m = r.c.infer, r.meter
    if cfg.width > 1:
        m.reserve_calls = 1
        m.reserve_tokens = r.c.model.context + r.c.model.generation
    live = [start.clone() for _ in range(cfg.width if cfg.independent else 1)]
    done = []
    while live:
        front = []
        for s in live:
            try:
                d = r.decide(s, cfg.depth)
            except Exhausted:
                d = None
            stop = d is not None and s.valid and d.old[-1] >= cfg.halt
            if probe is not None and d is not None and s.valid:
                probe.append((s.clone(), bool(stop), d.ids[int(d.act.argmax())], dict(m)))
            if d is None or stop:
                m["autonomous" if stop and not r.c.train.fixed_stop else "forced"] += 1
                done.append(s)
            else:
                front.append((s, d))
        live = []
        for s, a in allocate(front, len(done), cfg):
            child = s.clone()
            try:
                r.advance(child, a, cfg.depth)
                live.append(child)
            except Exhausted:
                m["forced"] += 1
                done.append(child)
        if len(live) + len(done) > cfg.width:
            raise RuntimeError("width")
    m["saved"] += max(0, sum(x.cost - start.cost for x in done) - (m["atomic"] - m["stage_start"]))
    chosen = aggregate(r, done)
    if chosen is None and done:
        # Keep a failed trace for diagnosis without turning it into a submission.
        failed = max(done, key=lambda x: x.cost)
        start.history = failed.history
        start.cost = failed.cost
        start.fields = failed.fields
        start.error = failed.error
    return chosen


def infer(r, s, probe=None):
    m = r.meter
    while not s.terminal:
        m["stage_start"] = m["atomic"]
        chosen = stage(r, s, probe)
        if chosen is None:
            s.answer = ""
            s.terminal = "no_candidate"
            break
        s = chosen
        if s.domain != "alfworld":
            break
        r.world.commit(s)
    return s
