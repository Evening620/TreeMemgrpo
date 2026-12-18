"""JSON-line bridge running in the separate ALFWorld environment."""

import contextlib
import json
import sys

import textworld
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler


def serve():
    env = None
    for line in sys.stdin:
        with contextlib.redirect_stdout(sys.stderr):
            req = json.loads(line)
            if "game" in req:
                if env:
                    env.close()
                env = textworld.start(
                    req["game"],
                    request_infos=textworld.EnvInfos(won=True, admissible_commands=True),
                    wrappers=[AlfredDemangler(shuffle=False)],
                )
                state = env.reset()
                done = False
            else:
                state, _, done = env.step(req["command"])
            result = dict(
                text=state.feedback,
                commands=sorted(state.admissible_commands or []),
                won=bool(state.won),
                done=bool(done),
            )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    serve()
