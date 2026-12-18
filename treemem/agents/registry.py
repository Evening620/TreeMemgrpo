import ast
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter, create_model

from treemem.evaluators.judge import boxed, matrix
from treemem.tools.sandbox import patch

ROLES = ("P", "N", "C", "V", "R")


def prompt(domain, role):
    return (Path(__file__).parent / "prompts" / f"{domain}_{role}.txt").read_text().strip()


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class TestCase(Strict):
    input: object
    expected_output: object
    justification: str


def schema(keys, **types):
    return create_model(
        "Output", __base__=Strict, **{k: (types.get(k, object), ...) for k in keys.split()}
    )


schemas = {
    "mathP": schema("variables domains constraints target subgoals", subgoals=list[str]),
    "mathN": schema("steps final_answer", steps=dict[str, str], final_answer=str),
    "mathV": schema(
        "candidate_version verdict first_fault evidence",
        candidate_version=int,
        verdict=Literal["PASS", "FAIL", "UNKNOWN"],
    ),
    "mathR": schema(
        "candidate_version replacements", candidate_version=int, replacements=dict[str, str]
    ),
    "codeP": schema("interface input_format output_format bounds resource_limits"),
    "codeN": schema("method invariant correctness_argument time_complexity space_complexity"),
    "codeV": TypeAdapter(list[TestCase]),
    "alfworldP": schema("goal_predicates dependencies completion_criteria"),
    "alfworldN": schema(
        "added_facts retracted_facts observation_id",
        added_facts=list[str],
        retracted_facts=list[str],
        observation_id=int,
    ),
    "alfworldV": schema(
        "command_id status evidence", command_id=int, status=Literal["ALLOW", "BLOCK", "UNKNOWN"]
    ),
    "alfworldR": schema("failed_assumption evidence blocked_pattern release_condition"),
}


def legal(s):
    f = s.fields
    if s.terminal:
        return []
    if s.pending:
        return ["V"]
    if s.domain == "math":
        if s.error:
            return ["R"] if s.error == "fault" else []
        return [
            r
            for r, b in zip(
                ROLES,
                (
                    "P" not in f,
                    not s.answer,
                    bool(f.get("calculation")) and "C" not in f,
                    bool(s.answer) and "V" not in f,
                    False,
                ),
            )
            if b
        ]
    if s.domain == "code":
        if s.error:
            return ["R"]
        return [
            r
            for r, b in zip(
                ROLES,
                (
                    "P" not in f,
                    "N" not in f and not s.answer,
                    "N" in f and not s.answer,
                    "V" not in f,
                    False,
                ),
            )
            if b
        ]
    return [
        r
        for r, b in zip(
            ROLES,
            (
                "P" not in f,
                "N" not in f,
                not s.answer or s.error == "blocked",
                bool(s.answer) and "V" not in f,
                "failure" in f and "R" not in f,
            ),
        )
        if b
    ]


def payload(s, r):
    f = s.fields
    data = dict(problem=s.q, **s.public)
    key = s.domain + r
    if key in schemas:
        model = schemas[key]
        data["output_schema"] = (
            model.json_schema() if isinstance(model, TypeAdapter) else model.model_json_schema()
        )
    if s.domain == "code" and r == "V":
        return data
    if s.domain == "alfworld":
        if r == "P":
            return {"goal": s.q, "output_schema": data["output_schema"]}
        data.update(observation_id=len(s.commands), facts=f.get("facts", []))
        if r == "R":
            data.update(f["failure"])
        if r in ("C", "V"):
            data.update(plan=f.get("P"), constraints=f.get("R"), recent=s.history[-8:])
        if r == "V":
            data.update(command_id=s.version, command=s.answer)
        return data
    if r == "P":
        return data
    if r == "C" and s.domain == "math":
        return dict(request=f["calculation"])
    if r in ("N", "C"):
        data.update(
            model=f.get("P"),
            design=f.get("N"),
            result=f.get("C"),
            steps_format="numbered object with string IDs",
        )
    if r in ("V", "R"):
        data.update(candidate_version=s.version, steps=f.get("steps"), candidate=s.answer)
    if s.domain == "math" and r == "V":
        data["fault_format"] = "Use the exact step ID or final_answer for first_fault."
    if r == "R":
        data.update(report=f.get("report", f.get("V")), file="submission.py")
    return data


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def math(s, r, x, box):
    f = s.fields
    if r == "P":
        requests = [
            goal
            for goal in x["subgoals"]
            if re.search(r"(?i)calculate|compute|evaluate|enumerate|sum|count|[0-9].*[+*/^-]", goal)
        ]
        if requests:
            f["calculation"] = dict(
                request=requests[-1], inputs=x["constraints"], domains=x["domains"]
            )
    elif r == "C":
        check("def solve(" in x, "unspecified")
        out = box.run("solve", x)
        s.feedback = json.dumps(out)[:2048]
        if "result" not in out:
            raise ValueError("calculation failed " + s.feedback)
        f["C"] = out["result"]
        return
    elif r == "N":
        check(x["steps"] and all(k.isdigit() for k in x["steps"]), "step IDs")
        validate_answer(s, x["final_answer"])
        f["steps"] = x["steps"]
        s.replace(x["final_answer"])
    elif r == "V":
        check(x["candidate_version"] == s.version, "stale verdict")
        s.pending = False
        s.feedback = json.dumps(x)
        if x["verdict"] == "FAIL":
            check(
                x["evidence"] and str(x["first_fault"]) in {*f["steps"], "final_answer"},
                "unlocated error",
            )
            s.error = "fault"
    elif r == "R":
        repl = x["replacements"]
        fault = str(f["V"]["first_fault"])
        check(x["candidate_version"] == s.version and fault in repl, "stale or missing fault")
        keys = [*sorted(f["steps"], key=int), "final_answer"]
        check(set(repl) <= set(keys[keys.index(fault) :]), "unrelated patch")
        answer = repl.get("final_answer", s.answer)
        validate_answer(s, answer)
        f["steps"].update({k: v for k, v in repl.items() if k != "final_answer"})
        s.replace(answer)
        s.pending = True
    f[r] = x


def validate_answer(s, x):
    value = boxed(x)
    check(
        value and (not s.public.get("aime") or re.fullmatch("[0-9]{1,3}", value)),
        "invalid boxed answer",
    )


def code(s, r, x, box, oracle):
    f = s.fields
    fn = s.public.get("fn")
    if r == "V":
        for test in x:
            case = dict(input=test["input"], output=test["expected_output"])
            if oracle and matrix(box, oracle, [case], fn)["passed"] == 1 and case not in s.trusted:
                s.trusted.append(case)
        f[r] = True
    elif r == "R":
        source = patch(s.answer, x, box.cfg.patch_limit)
        if fn:
            check(
                any(
                    isinstance(n, ast.FunctionDef) and n.name == fn
                    for n in ast.walk(ast.parse(source))
                ),
                "interface changed",
            )
        if fn and s.public.get("starter"):

            def signature(src):
                tree = ast.parse(src)
                return next(
                    (
                        ast.dump(n.args)
                        for n in ast.walk(tree)
                        if isinstance(n, ast.FunctionDef) and n.name == fn
                    ),
                    None,
                )

            check(signature(source) == signature(s.public["starter"]), "changed signature")
        s.replace(source)
    elif r == "C":
        check(x != "NEED_DESIGN" and x, "missing design")
        s.replace(x)
    else:
        f[r] = x
    if s.answer and r in ("C", "R", "V"):
        report = matrix(box, s.answer, s.trusted, fn)
        f["report"] = report
        s.feedback = json.dumps(report)[:2500]
        s.error = report["error"]


def alf(s, r, x):
    f = s.fields
    if r == "N":
        check(x["observation_id"] == len(s.commands), "stale observation")
        f["facts"] = sorted(
            (set(f.get("facts", [])) - set(x["retracted_facts"])) | set(x["added_facts"])
        )
    elif r == "C":
        check(x and "\n" not in x and x != "NO_PROPOSAL", "no command")
        s.replace(x)
    elif r == "V":
        check(x["command_id"] == s.version, "stale command")
        if x["status"] == "BLOCK":
            s.error = "blocked"
        s.feedback = json.dumps(x)
    elif r == "R":
        check("failure" in f and x["evidence"], "no observed failure")
        for value in x.values():
            check(
                not isinstance(value, str) or value.strip() not in s.public.get("grammar", []),
                "alternative command",
            )
        if s.error == "observed_failure":
            s.error = ""
    f[r] = x


class Pool:
    def __init__(self, c, agent, weak, box, oracles):
        self.cfg, self.agent, self.weak, self.box, self.oracles = c, agent, weak, box, oracles

    def call(self, s, r, boundary=""):
        check(r in legal(s), "illegal role")
        key = s.domain + r
        data = payload(s, r)
        model = self.weak if r == self.cfg.weak else self.agent
        raw = model(prompt(s.domain, r), data)
        s.cost += 1
        self.box.meter["atomic"] += 1
        candidate = s.clone()
        candidate.feedback = ""
        try:
            if raw in (
                "NEED_REDESIGN",
                "RESTART_REQUIRED",
                "NEED_DESIGN",
                "UNSPECIFIED",
                "NO_PROPOSAL",
            ):
                raise ValueError(raw)
            x = raw
            if key in schemas:
                obj = json.loads(raw)
                if key == "codeV":
                    x = [t.model_dump() for t in schemas[key].validate_python(obj)]
                else:
                    x = schemas[key].model_validate(obj).model_dump()
            if s.domain == "math":
                math(candidate, r, x, self.box)
            elif s.domain == "code":
                code(candidate, r, x, self.box, self.oracles.get(s.task) if r == "V" else None)
            else:
                alf(candidate, r, x)
            s.__dict__.update(candidate.__dict__)
            success = True
        except (ValueError, KeyError, TypeError, SyntaxError, IndexError) as e:
            self.box.meter["invalid_calls"] += 1
            s.feedback = str(e)[:600]
            success = False
        s.history.append(
            dict(
                role=r,
                output=raw,
                feedback=s.feedback,
                boundary=boundary,
                version=s.version,
                ok=success,
            )
        )
        return success
