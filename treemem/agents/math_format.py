"""Opt-in MATH transport adapter. Never infer an answer from reasoning or labels."""

import ast
import json
import re

from treemem.evaluators.judge import boxed


def unfence(text, language):
    match = re.fullmatch(
        r"```(?:" + language + r")?[ \t]*\r?\n(.*?)\r?\n```", text.strip(), re.S | re.I
    )
    if match and "```" not in match[1]:
        return match[1].strip()
    return text


def canonical_answer(text):
    value = text.strip()
    if boxed(value):
        return text
    for left, right in (("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if value.startswith(left) and value.endswith(right):
            value = value[len(left) : -len(right)].strip()
            break
    if (
        not value
        or len(value) > 512
        or re.search(r"[\x00-\x1f$`]|\\(?:boxed|fbox)\b", value)
        or re.search(r"[A-Za-z]{2,}", re.sub(r"\\[a-zA-Z]+", "", value))
    ):
        raise ValueError("invalid bare final_answer")
    wrapped = r"\boxed{" + value + "}"
    if boxed(wrapped) != value:
        raise ValueError("unbalanced final_answer")
    return wrapped


def calculation_source(raw):
    """Adapt a notebook-style expression without executing it in the host."""
    try:
        return _source(unfence(raw, "python|py"))
    except RecursionError as exc:
        raise ValueError("calculation nesting too deep") from exc


def _source(source):
    tree = ast.parse(source)
    if any(isinstance(n, ast.FunctionDef) and n.name == "solve" for n in tree.body):
        return source
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        raise ValueError("missing solve() or final expression")
    expr = tree.body[-1].value
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "print":
        raise ValueError("expected a return value, not print")
    if not all(isinstance(n, (ast.Import, ast.ImportFrom, ast.Assign)) for n in tree.body[:-1]):
        raise ValueError("ambiguous calculation script")
    tree.body[-1] = ast.Return(expr)
    body = ast.unparse(ast.fix_missing_locations(tree))
    return "def solve():\n" + "\n".join("    " + line for line in body.splitlines())


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def parse_object(raw, *, close=True):
    """Only fix known transport errors, never synthesize a missing field or string."""
    text = unfence(raw, "json").strip()
    if text.startswith("```") and text.count("```") == 1:
        text = re.sub(r"^```(?:json)?[ \t]*\r?\n", "", text, flags=re.I)
    # Protect LaTeX commands that JSON would treat as invalid escapes or controls.
    # Match escaped backslash pairs first, leaving already doubled escapes intact.
    text = re.sub(
        r'\\\\|\\(?=(?:boxed|frac|begin|right|tan|text|times|theta|beta|neq|nu|rho|rightarrow)\b|[^"\\/bfnrtu])',
        lambda match: r"\\",
        text,
    )
    try:
        return json.loads(text, object_pairs_hook=_object)
    except json.JSONDecodeError as err:
        if not close or err.pos != len(text) or err.msg != "Expecting ',' delimiter":
            raise
        for suffix in ("}", "}}"):
            try:
                return json.loads(text + suffix, object_pairs_hook=_object)
            except json.JSONDecodeError:
                continue
        raise


def needs_more(role, raw):
    """Called only on a genuine length stop without EOS."""
    if role == "C":
        if raw.strip().startswith("```") and raw.count("```") == 1:
            return True
        try:
            calculation_source(raw)
        except SyntaxError:
            return True
        except ValueError:
            return False
        return False
    try:
        parse_object(raw, close=False)
    except json.JSONDecodeError as err:
        if err.pos == len(err.doc) and err.msg == "Expecting ',' delimiter":
            try:
                obj = parse_object(raw)
            except (ValueError, RecursionError):
                return True
            required = {
                "P": {"variables", "domains", "constraints", "target", "subgoals"},
                "N": {"steps", "final_answer"},
                "V": {"candidate_version", "verdict", "first_fault", "evidence"},
                "R": {"candidate_version", "replacements"},
            }
            return isinstance(obj, dict) and not required[role].issubset(obj)
        return err.msg.startswith("Unterminated string") or err.pos >= len(err.doc.rstrip()) - 1
    except (ValueError, RecursionError):
        return False
    return False


def adapt(role, raw, schema, meter):
    if role == "C":
        return calculation_source(raw)
    try:
        obj = parse_object(raw)
    except RecursionError as exc:
        raise ValueError("JSON nesting too deep") from exc
    result = schema.model_validate(obj).model_dump()
    if role in ("N", "R"):
        target = result if role == "N" else result["replacements"]
        if "final_answer" in target:
            old = target["final_answer"]
            target["final_answer"] = canonical_answer(old)
            if target["final_answer"] != old:
                meter["reboxed_" + role] += 1
    return result
