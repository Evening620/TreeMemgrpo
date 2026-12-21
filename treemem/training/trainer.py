import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from accelerate import PartialState
from torch.utils.tensorboard import SummaryWriter

from treemem.config import digest, record, seed_all
from treemem.datasets.splits import Split
from treemem.memory.failures import FailurePool, all_wrong, use_failure_pool
from treemem.memory.library import discover, screen
from treemem.memory.validation import validate
from treemem.runtime import Runtime
from treemem.training.checkpoint import identity, load, path, save
from treemem.training.loss import loss
from treemem.training.progress import TrainingProgress
from treemem.training.sampling import unique_batches
from treemem.tree.explore import Explorer


def gather(obj):
    if not dist.is_initialized():
        return [obj]
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, obj)
    return result


def broadcast(obj):
    payload = [obj]
    if dist.is_initialized():
        dist.broadcast_object_list(payload, src=0)
    return payload[0]


def update(r, groups, opt, sched, scaler, world):
    c, t = r.c, r.c.train
    totals = []
    for _ in range(1 if c.method == "puppeteer" else t.epochs):
        opt.zero_grad(set_to_none=True)
        for i in range(0, len(groups), t.batch):
            for roots in groups[i : i + t.batch]:
                if any(
                    n.decision and n.decision.version != r.lib.version
                    for root in roots
                    for n in root.walk()
                ):
                    raise ValueError("memory drift")
                with torch.autocast(
                    world.device.type,
                    dtype=torch.bfloat16 if t.mixed == "bf16" else torch.float16,
                    enabled=t.mixed != "no",
                ):
                    objective, h = loss(roots, r.net, c)
                scaler.scale(objective / len(groups)).backward()
                totals.append(torch.stack((objective.detach(), h.detach())))
        if t.distributed and world.num_processes > 1:
            for p in r.net.parameters():
                dist.all_reduce(p.grad)
                p.grad.div_(world.num_processes)
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(
            r.net.parameters(), t.grad_clip, error_if_nonfinite=True
        )
        scaler.step(opt)
        scaler.update()
        sched.step()
    # A single host transfer for detached metrics instead of synchronizing each tree.
    totals = torch.stack(totals).cpu().double().numpy()
    return dict(
        loss=float(np.mean(totals[:, 0])),
        entropy=float(np.mean(totals[:, 1])),
        grad=float(norm),
    )


def train(c, resume, *, stop_after=None):
    from datetime import timedelta

    if c.get("checkpoint_source"):
        raise ValueError(f"{c.name} is evaluation-only. Train {c.checkpoint_source} first.")
    state = PartialState(timeout=timedelta(hours=24))
    seed_all(c.seed)
    pooled = use_failure_pool(c.memory)
    failures = FailurePool() if pooled and state.is_main_process else None
    train_set, dev = Split(c, "train"), Split(c, "dev")
    validation = None if pooled else Split(c, "validation")
    start = time.monotonic()
    r = Runtime(c, train_set, state.device)
    t = c.train
    log = Path(c.logs) / c.domain / c.name / str(c.seed)
    if len(set(gather(digest(identity(r))))) != 1:
        raise ValueError("rank config drift")
    if state.is_main_process:
        writer = SummaryWriter(str(log))
        record(
            log / "stages.jsonl",
            stage="warmup",
            seconds=time.monotonic() - start,
            **identity(r),
            **dict(r.meter),
        )
    if dist.is_initialized():
        for p in r.net.parameters():
            dist.broadcast(p.data, 0)
    opt = torch.optim.AdamW(r.net.parameters(), lr=t.lr, weight_decay=t.weight_decay)
    epochs = 1 if c.method == "puppeteer" else t.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, t.rounds * epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=t.mixed == "fp16")
    sampler = random.Random(c.seed)
    step = global_step = 0
    history = t.history
    if resume:
        ck = load(r, resume=(opt, sched, sampler, scaler))
        step, history, global_step = ck["step"], ck["history"], ck["global_step"]
        if failures is not None:
            failures = ck["failure_pool"]
            if (
                not isinstance(failures, FailurePool)
                or not set(failures.entries) <= train_set.tasks.keys()
            ):
                raise ValueError("missing or invalid training failure pool")
        del ck
    elif path(c).exists():
        raise FileExistsError("use --resume or a new name")
    size = t.batch * t.accumulate
    if size % state.num_processes:
        raise ValueError("global batch must divide evenly across workers")
    batches = None
    if t.get("without_replacement", False):
        batches = unique_batches(train_set.tasks, c.seed, size, t.rounds)
    progress = TrainingProgress(c, state.process_index, state.num_processes, step)
    # Segment the loop without changing the full-run optimizer schedule.
    end = t.rounds if stop_after is None else stop_after
    if not step <= end <= t.rounds:
        raise ValueError("invalid training boundary")
    for step in range(step + 1, end + 1):
        progress.begin(step)
        if state.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(state.device)
        keys = batches[step - 1] if batches else sampler.sample(sorted(train_set.tasks), size)
        r.switch(train_set)
        r.net.eval()
        old = copy.deepcopy(r.net).requires_grad_(False)
        current = r.net
        r.net = old
        local = []
        for index, task in enumerate(keys[state.process_index :: state.num_processes], 1):
            seed_all(int(digest([c.seed, step, task])[:8], 16))
            r.meter.reset(t.tree_calls, t.tokens)
            begin = time.perf_counter()
            if state.device.type == "cuda":
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
            label = f"题{index}/{progress.count} {task[:10]}"
            with progress.monitor(r.meter, label, index):
                roots = Explorer(r).sample(r.start(task), history)
            metrics = dict(r.meter)
            metrics["recommendations"] = r.meter.events
            metrics["leaf_rewards"] = [
                n.value for root in roots for n in root.walk() if not n.edges
            ]
            metrics.update(
                duplicate_rate=r.meter["duplicates"] / max(1, r.meter["draws"]),
                stop_probability=r.meter["stop_sum"] / max(1, r.meter["routes"]),
                disagreement_rate=r.meter["disagreement"] / max(1, r.meter["routes"]),
                path_costs=[n.state.cost for root in roots for n in root.walk() if not n.edges],
            )
            if state.device.type == "cuda":
                end = torch.cuda.Event(enable_timing=True)
                end.record()
                end.synchronize()
                metrics["gpu_elapsed"] = ev.elapsed_time(end) / 1000
            adv = [
                e.advantage for root in roots for n in root.walk() for e in n.edges if e.index >= 0
            ]
            value = float(np.mean([root.value for root in roots]))
            metrics.update(
                task=task,
                seconds=time.perf_counter() - begin,
                value=value,
                all_wrong=int(all_wrong(metrics["leaf_rewards"])),
                variance=float(np.var(adv)) if adv else 0.0,
                version=r.lib.version,
            )
            progress.finish_task(index, metrics)
            local.append((roots, metrics))
        progress.log("采样结束，更新策略")
        r.net = current.train()
        del old
        if t.distributed:
            groups = [item[0] for item in local]
        else:
            groups = [roots for rank in gather([x[0] for x in local]) for roots in rank]
        begin = time.monotonic()
        if t.distributed or state.is_main_process:
            stats = update(r, groups, opt, sched, scaler, state)
        if not t.distributed and state.num_processes > 1:
            for p in r.net.parameters():
                dist.broadcast(p.data, 0)
        global_step += epochs
        if batches is not None and state.is_main_process:
            progress.log(f"Router 更新完成 累计更新={global_step} 本轮题数={len(keys)}")
            stats["router_updates"] = global_step
        update_seconds = time.monotonic() - begin
        rows = sum(gather([x[1] for x in local]), [])
        history = float(np.mean([x["value"] for x in rows]))
        begin = time.monotonic()
        found = sum(
            gather(
                [
                    obs
                    for roots, row in local
                    if not pooled or not row["all_wrong"]
                    for obs in discover(roots, c.memory)
                ]
                if c.memory.enabled
                else []
            ),
            [],
        )
        refresh = c.memory.enabled and step % c.memory.every == 0
        if state.is_main_process:
            for row in rows:
                record(log / "trees.jsonl", step=step, **row)
            if failures is not None:
                failures.observe(rows, step, train_set.tasks)
            for macro, adv, cost, snapshot in found:
                if macro.id not in r.lib.items:
                    r.lib.observations.setdefault(macro.roles, []).append(
                        (
                            adv,
                            cost,
                            snapshot
                            if c.memory.rule in ("manual", "frequency")
                            else {"task": snapshot["task"]},
                        )
                    )
            proposals = screen(r.lib, c.memory, c.manual) if refresh else []
            failure_batch = None
            if failures is not None:
                stats["pool_size"] = len(failures.entries)
                stats["all_wrong"] = sum(x["all_wrong"] for x in rows)
                if refresh:
                    reason = ""
                    if not proposals:
                        reason = "no_candidates"
                    elif len(failures.entries) < c.memory.min_tasks:
                        reason = "insufficient_pool"
                        proposals = []
                    else:
                        failure_batch = failures.sample(c.memory.validation_size, step, c.seed)
                    stats["pool_sampled"] = len(failure_batch or {})
                    record(
                        log / "failure_pool.jsonl",
                        step=step,
                        size=len(failures.entries),
                        sample_count=stats["pool_sampled"],
                        sampled=failure_batch or {},
                        skipped=reason,
                        version=r.lib.version,
                    )
            screening = time.monotonic() - begin
            r.net.eval()
            if proposals:
                begin = time.monotonic()
                if failure_batch is not None:
                    subset = list(failure_batch)
                else:
                    r.switch(validation)
                    subset = random.Random(c.seed + step).sample(
                        sorted(validation.tasks),
                        min(len(validation.tasks), c.memory.validation_size),
                    )
                r.meter.reset()
                seed_all(c.seed + step)
                with progress.monitor(
                    r.meter, f"宏动作验证 候选={len(proposals)} 题数={len(subset)}"
                ):
                    r.lib, decisions = validate(
                        r, subset, proposals, log / "pairs" / str(step), failure_batch=failure_batch
                    )
                progress.log(
                    f"验证完成 调用={r.meter['calls']} 入库={sum(x['accepted'] for x in decisions)}"
                )
                stats["registered"] = sum(row["accepted"] for row in decisions)
                for x in decisions:
                    record(log / "memory.jsonl", step=step, **x)
                    if x["accepted"]:
                        macro = r.lib.items[x["id"]]
                        example = next(
                            (
                                row
                                for row in macro.raw
                                if row.get("forced", 0) > 0 and row.get("free") == 0
                            ),
                            macro.raw[0],
                        )
                        record(
                            log / "macros.jsonl",
                            step=step,
                            id=macro.id,
                            version=macro.version,
                            rule=c.memory.rule,
                            roles=macro.roles,
                            description=macro.description,
                            evidence=macro.stats,
                            task_ids=sorted({row["task"] for row in macro.raw}),
                            example=dict(task=example["task"], question=example["snapshot"]["q"]),
                        )
                for a in r.lib.items.values():
                    r.lib.observations.pop(a.roles, None)
                record(
                    log / "stages.jsonl",
                    stage="validation",
                    source=decisions[0]["source"] if decisions else c.memory.validation_source,
                    step=step,
                    seconds=time.monotonic() - begin,
                    **dict(r.meter),
                )
            if t.dev_every and step % t.dev_every == 0:
                from treemem.inference.evaluate import evaluate_one

                r.switch(dev)
                scores = []
                dev_keys = sorted(dev.tasks)[: t.dev_size]
                for j, key in enumerate(dev_keys, 1):
                    progress.log(f"开发集评测 {j}/{len(dev_keys)}")
                    scores.append(evaluate_one(r, key)["score"])
                stats["dev"] = float(np.mean(scores))
            r.switch(train_set)
            stats.update(
                value=history,
                size=len(r.lib.items),
                candidates=len(proposals),
                screening=screening,
                update=update_seconds,
                sampling=sum(x["seconds"] for x in rows),
                sampling_calls=sum(x.get("calls", 0) for x in rows),
                sampling_output_tokens=sum(x.get("output_tokens", 0) for x in rows),
                round_seconds_before_save=time.monotonic() - progress.round_start,
            )
            stats["sampling_tokens_per_second"] = stats["sampling_output_tokens"] / max(
                1e-9, stats["sampling"]
            )
            if state.device.type == "cuda":
                stats["peak_reserved_gib"] = torch.cuda.max_memory_reserved(state.device) / 2**30
                stats["peak_allocated_gib"] = torch.cuda.max_memory_allocated(state.device) / 2**30
            if c.domain == "math" and c.model.template == "math-v4":
                for name in (
                    "verify_opportunities",
                    "eligible_stop_sum",
                    "verify_probability_sum",
                    "handoffs",
                    "recovery_success_leaves",
                    "repair_success_leaves",
                    "rewarded_edges",
                    "recovery_bonus_weighted",
                ):
                    stats[name] = sum(row.get(name, 0) for row in rows)
                n = stats["verify_opportunities"]
                rates = (
                    f"STOP={stats['eligible_stop_sum'] / n:.3f} V={stats['verify_probability_sum'] / n:.3f}"
                    if n
                    else "无可比较状态"
                )
                progress.log(
                    f"V可选={n} {rates} 错误传递={stats['handoffs']} 恢复叶子={stats['recovery_success_leaves']} 纠错叶子={stats['repair_success_leaves']} 辅助奖励加权和={stats['recovery_bonus_weighted']:.5f}"
                )
            record(log / "rounds.jsonl", step=step, **stats)
            for key, v in stats.items():
                writer.add_scalar(key, v, step)
            writer.flush()
            save(r, opt, sched, step, history, sampler, global_step, scaler, failure_pool=failures)
            interval = t.get("rounds_per_group", 0)
            if interval and step % interval == 0:
                progress.log(
                    f"已保存 第{step // interval}/{t.rounds // interval}组 "
                    f"训练题数={step * size}/{t.rounds * size} Router更新={global_step}"
                )
        if refresh:
            r.lib = broadcast(r.lib)
        state.wait_for_everyone()
        peak = ""
        if state.device.type == "cuda":
            peak = f"显存峰值(预留)={torch.cuda.max_memory_reserved(state.device) / 2**30:.2f}GiB"
        progress.finish_round(history, peak)
    if state.is_main_process:
        writer.close()
    r.world.close()
