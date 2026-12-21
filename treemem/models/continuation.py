"""Budgeted local MATH generation. Preserve exact token IDs across the boundary."""

from treemem.agents.math_format import needs_more


def generate_math(meter, cfg, role, prompt_ids, generate, decode, eos, path_room, tail):
    prefix = list(prompt_ids)
    generated = []
    report = getattr(meter, "report", None)
    for part in range(2):
        n = len(prefix)
        limit = cfg.generation
        if part:
            # Do not consume a pending macro suffix, sibling or aggregation slot.
            held = tail + getattr(meter, "sibling_calls", 0)
            available = meter.tokens - meter["tokens"] - meter.reserve_tokens
            available -= held * (cfg.context + cfg.generation)
            limit = min(limit, cfg.context - n, available - n)
            if (
                path_room < 2 + tail
                or limit < 1
                or meter["calls"] >= getattr(meter, "probe_limit", meter.calls)
                or meter["calls"] + 1 + meter.reserve_calls + held > meter.calls
            ):
                meter["continuation_skipped"] += 1
                if report:
                    report(f"续写跳过 角色={role} 预算或上下文不足")
                break
        meter.check(1, n + limit)
        meter["calls"] += 1
        meter.charge("input", n)
        if part:
            meter["continuations"] += 1
            meter["continuation_input_tokens"] += n
            if report:
                report(f"开始续写 角色={role} 输入={n} 最多输出={limit}")
        tokens = generate(prefix, limit)
        stop = next((i for i, t in enumerate(tokens) if t in eos), None)
        if stop is not None:
            tokens = tokens[: stop + 1]
        meter.charge("output", len(tokens))
        if part:
            meter["continuation_output_tokens"] += len(tokens)
        meter.check()
        generated.extend(tokens)
        raw = decode(generated)
        if stop is not None or len(tokens) < limit:
            break
        meter["at_limit_" + role] += 1
        if part or not needs_more(role, raw):
            break
        prefix.extend(tokens)
    return raw.strip()
