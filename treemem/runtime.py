import torch

from treemem.agents.registry import ROLES, Pool, legal, prompt
from treemem.environments.alfworld import World
from treemem.environments.state import State
from treemem.evaluators.judge import Judge
from treemem.memory.library import Library, retrieve
from treemem.models.frozen import Frozen, Meter
from treemem.router.policy import Decision, Policy, validate
from treemem.tools.sandbox import Sandbox


class Runtime:
    def __init__(self, c, data, device):
        self.c = c
        self.data = data
        self.meter = Meter()
        self.meter.reset()
        self.box = Sandbox(c, self.meter)
        self.world = World(c, self.meter)
        self.lib = Library(c.domain)
        self.agent = Frozen(c, "agent", self.meter)
        self.weak = Frozen(c, "weak", self.meter) if c.weak else None
        self.enc = Frozen(c, "embedding", self.meter)
        self.encoder = Frozen(c, "router", self.meter)
        models = [self.agent, self.enc, self.encoder] + ([self.weak] if self.weak else [])
        self.net = Policy(self.encoder.dim + 4, self.enc.dim, c.model.hidden).to(device)
        validate(self.net, models)
        self.revisions = {x.key: x.revision for x in models}
        self.vectors = dict(
            zip(ROLES, self.enc.encode([prompt(c.domain, r) for r in ROLES], "action"))
        )
        if c.distractor:
            self.vectors["noise"] = self.enc.encode(
                ["Summarize the history without changing the task solution."], "action"
            )[0]
        self.switch(data)

    def switch(self, data):
        self.data = data
        self.judge = Judge(self.box, data.labels, data.split)
        self.pool = Pool(self.c, self.agent, self.weak, self.box, data.oracles)

    def start(self, task):
        item = self.data.tasks[task]
        if self.c.domain == "alfworld":
            return self.world.reset(task, item["game"])
        return State(
            task,
            self.c.domain,
            item["q"],
            item["public"],
            trusted=list(item["public"].get("examples", [])),
        )

    def length(self, a):
        return len(self.lib.items[a].roles) if a in self.lib.items else int(a != "STOP")

    @torch.no_grad()
    def decide(self, s, depth, training=False, exclude=""):
        c, m = self.c, self.meter
        room = min(depth - s.cost, m.calls - m["calls"] - m.reserve_calls)
        if room <= 0 or s.decisions >= c.train.decisions or s.terminal:
            return None
        ids = legal(s)
        if not ids:
            return None
        if c.distractor:
            ids.append("noise")
        trace = {}
        macro_room = min(
            room,
            (m.tokens - m["tokens"] - m.reserve_tokens) // (c.model.context + c.model.generation),
        )
        matches = (
            retrieve(self.lib, s, macro_room, self.enc, c.memory, exclude, trace)
            if c.memory.enabled and c.memory.recall
            else []
        )
        if matches:
            m["recalls"] += 1
        if trace:
            m.events.append(trace)
        if c.memory.execute:
            ids.extend(x["id"] for x in matches)
        if c.method in ("fixed", "prompted", "aflow", "flowevo", "stateflow"):
            from treemem.baselines.systems import choose

            return choose(self, s, ids)
        rec = next(
            ((ids.index(x["id"]), x["q"]) for x in matches if x["reliable"] and x["id"] in ids),
            None,
        )
        vectors = torch.stack(
            [self.vectors[a] if a in self.vectors else self.lib.items[a].embedding for a in ids]
        )
        d = Decision(
            self.encoder.state(s, depth, c.train.decisions),
            tuple(ids + ["STOP"]),
            vectors,
            torch.ones(len(ids), dtype=torch.bool),
            s.valid,
            self.lib.version,
            None,
            None,
            rec,
            (),
            c.train.fixed_stop,
        )
        d.old, d.act = d.predict(self.net)
        if c.domain == "math" and c.model.template == "math-v4" and s.valid and "V" in ids:
            m["verify_opportunities"] += 1
            m["verify_probability_sum"] += float(d.old[ids.index("V")])
            m["eligible_stop_sum"] += float(d.old[-1])
        m["routes"] += 1
        m["stop_sum"] += float(d.old[-1])
        return d

    def macro(self, s, macro, depth):
        if not macro.eligible(s, depth - s.cost):
            raise ValueError("invalid macro")
        m = self.meter
        m.check(
            len(macro.roles), len(macro.roles) * (self.c.model.context + self.c.model.generation)
        )
        m["macros"] += 1
        s.decisions += 1
        before = s.cost
        completed = True
        for i, r in enumerate(macro.roles):
            if r not in legal(s) or not self.pool.call(
                s,
                r,
                f"{macro.id}/{i + 1}/{len(macro.roles)}",
                depth=depth,
                tail=len(macro.roles) - i - 1,
            ):
                m["macro_aborts"] += 1
                completed = False
                break
        if s.cost > before:
            s.history[-1]["end"] = macro.id
        m["macro_calls"] += s.cost - before
        m["macro_completed"] += int(completed)
        if macro.kind == "repair":
            m["repairs"] += 1
            m["repaired"] += int(
                completed
                and s.valid
                and s.cost - before >= len(macro.roles)
                and (s.domain != "math" or s.fields.get("V", {}).get("verdict") == "PASS")
            )
        return completed

    def advance(self, s, a, depth, commit=False):
        if a in self.lib.items:
            self.macro(s, self.lib.items[a], depth)
            return
        s.decisions += 1
        if a == "STOP":
            if not s.valid:
                raise ValueError("illegal stop")
            if commit and s.domain == "alfworld":
                self.meter["autonomous_commits"] += 1
                self.world.commit(s)
            else:
                s.terminal = "stop"
        elif a == "noise":
            out = self.agent("Summarize visible progress only.", s.visible())
            s.history.append(dict(role="noise", output=out))
            self.meter.update(dict(invalid_calls=1, atomic=1))
            s.cost += 1
        else:
            self.pool.call(s, a, depth=depth)
