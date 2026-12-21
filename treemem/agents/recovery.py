"""V4 MATH feedback. Nothing here can read a label or call a judge."""

import json

HINTS = {
    "json": "Return one complete JSON object. Escape LaTeX backslashes and keep steps short.",
    "schema": "Follow output_schema exactly, with the required field types and no extra fields.",
    "source": "Define a zero-argument Python solve() returning an exact value.",
    "timeout": "Use a bounded, simpler calculation.",
    "runtime": "Check imports, variable names and operand types. Return an exact value.",
    "compile": "Check Python syntax and indentation.",
    "output": "Return only a compact value without printing.",
    "sandbox": "Check that solve() returns a usable exact value.",
    "sentinel": "The previous request could not be fulfilled. Check whether inputs suffice.",
    "state": "Use the current version, valid numbered step IDs and the required answer format.",
}


def failure(role, stage, exc, candidate):
    kind = stage
    info = {"role": role}
    if isinstance(exc, json.JSONDecodeError):
        kind = "json"
        info.update(line=exc.lineno, column=exc.colno)
    elif stage == "sandbox" and candidate.feedback:
        try:
            detail = json.loads(candidate.feedback)
        except ValueError:
            detail = {}
        if detail.get("error") in ("runtime", "timeout", "compile", "output"):
            kind = detail["error"]
    elif stage == "schema" and hasattr(exc, "errors"):
        info["fields"] = [".".join(map(str, e["loc"]))[:64] for e in exc.errors()[:3]]
    elif stage == "state":
        info["constraint"] = str(exc)[:100]
    return dict(info, kind=kind)


def handoff(history, role):
    if not history or not history[-1].get("issue"):
        return None
    issue = history[-1]["issue"]
    hint = (
        HINTS[issue["kind"]]
        if issue["role"] == role
        else (
            "The previous action failed. Do not rely on its output. Perform only your assigned role."
        )
    )
    if issue["role"] == "C" and role == "N":
        hint = (
            "The calculation failed. Derive the result independently. Do not assume any tool value."
        )
    return dict(issue, hint=hint)


def annotate(s, role, issue, previous, meter):
    row = s.history[-1]
    meter["actions_" + role] += 1
    if issue:
        row["issue"] = issue
        meter[f"issue_{role}_{issue['kind']}"] += 1
    elif previous and previous["role"] == "C" and role == "N":
        row["calculation_fallback"] = True
        meter["fallback_C_N"] += 1
    elif previous and previous["role"] == role and previous["kind"] != "sentinel":
        if role != "C" or str(s.fields.get("C", "")).strip() not in ("", "None"):
            row["recovered"] = previous["kind"]
            meter["recovered_" + role] += 1
    if role == "V" and row["ok"]:
        row["verdict"] = s.fields["V"]["verdict"]
        if row["verdict"] == "FAIL":
            row["reviewed"] = s.answer
