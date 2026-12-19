import json
import os
import subprocess
import time
from pathlib import Path

from treemem.environments.state import State


class World:
    def __init__(self, c, meter):
        self.cfg = c.alf
        self.meter = meter
        self.live = None
        self.proc = None
        self.games = {}

    def send(self, **req):
        if not self.proc:
            python = (
                self.cfg.python
                or subprocess.check_output(
                    [
                        "conda",
                        "run",
                        "-n",
                        os.getenv("ALF_ENV", "treemem-alf"),
                        "python",
                        "-c",
                        "import sys; print(sys.executable)",
                    ],
                    text=True,
                ).strip()
            )
            if not Path(python).is_file():
                raise RuntimeError("Set ALF_PYTHON or install the ALFWorld Conda environment")
            self.proc = subprocess.Popen(
                [python, "-u", str(Path(__file__).with_name("alf_worker.py"))],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
        print(json.dumps(req), file=self.proc.stdin, flush=True)
        return json.loads(self.proc.stdout.readline())

    def reset(self, task, path):
        self.games[task] = path
        obs = self.send(game=path)
        self.live = (task, ())
        goal = obs["text"].split("Your task is to:")[-1].strip()
        if goal == obs["text"].strip():
            raise ValueError("unknown goal delimiter")
        return State(
            task,
            "alfworld",
            goal,
            dict(observation=obs["text"], grammar=obs["commands"]),
            observations=[obs],
        )

    def restore(self, s):
        if self.live == (s.task, tuple(s.commands)):
            return
        start = time.perf_counter()
        self.live = None
        if self.send(game=self.games[s.task]) != s.observations[0]:
            raise RuntimeError("reset diverged")
        for command, expected in zip(s.commands, s.observations[1:], strict=True):
            self.meter["replay_steps"] += 1
            if self.send(command=command) != expected:
                raise RuntimeError("replay diverged")
        self.meter["replay_seconds"] += time.perf_counter() - start
        self.live = (s.task, tuple(s.commands))

    def commit(self, s):
        if not s.valid:
            raise ValueError("no eligible command")
        self.restore(s)
        cmd = s.answer
        obs = self.send(command=cmd)
        self.meter["steps"] += 1
        invalid = cmd not in s.public["grammar"] or "nothing happens" in obs["text"].lower()
        self.meter["invalid_commands"] += int(invalid)
        s.commands.append(cmd)
        s.observations.append(obs)
        self.live = (s.task, tuple(s.commands))
        s.won = obs["won"]
        s.feedback = obs["text"]
        s.public = dict(observation=s.feedback, grammar=obs["commands"])
        s.fields = {k: v for k, v in s.fields.items() if k in ("P", "facts")}
        n = self.cfg.stagnation
        if invalid or (
            len(s.commands) >= n and len({o["text"] for o in s.observations[-n - 1 :]}) == 1
        ):
            s.fields["failure"] = dict(command=cmd, observation=s.feedback)
            s.error = "observed_failure"
        s.history.append(dict(role="env", output=cmd, feedback=s.feedback))
        s.answer = ""
        if obs["done"] or s.won or len(s.commands) >= self.cfg.steps:
            s.terminal = "episode"

    def close(self):
        if self.proc:
            self.proc.terminate()
            self.proc.wait()
            self.proc = None
