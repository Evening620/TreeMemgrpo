"""Wall-clock training telemetry. Never draws samples or queries GPU state from the timer."""

import os
import threading
import time
from contextlib import contextmanager


def duration(seconds):
    if seconds is None:
        return "待估"
    minutes, seconds = divmod(round(max(0, seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class TrainingProgress:
    def __init__(self, c, rank, workers, initial_step, clock=time.monotonic):
        self.clock = clock
        self.tag = f"{c.name} seed={c.seed} rank={rank}/{workers}"
        self.rounds = c.train.rounds
        self.initial_step = initial_step
        self.count = c.train.batch * c.train.accumulate // workers
        self.limit = c.train.tree_calls
        self.interval = float(os.getenv("TREEMEM_PROGRESS_SECONDS", "15"))
        self.enabled = self.interval > 0
        self.started = clock()
        self.sample_time = self.tasks = 0
        self.lock = threading.Lock()

    def log(self, message):
        if self.enabled:
            print(
                f"[{time.strftime('%H:%M:%S')} {self.tag} 轮{self.step}/{self.rounds}] {message}",
                flush=True,
            )

    def begin(self, step):
        self.step = step
        self.round_start = self.clock()
        self.round_calls = self.round_output = 0
        self.log(
            f"开始采样 本进程{self.count}题 每题调用上限={self.limit} 并行判题开关={os.getenv('TREEMEM_OVERLAP_JUDGE', '1')}"
        )

    def eta(self, index, elapsed=None):
        """Local sampling estimate plus a separate full-round history estimate."""
        mean = self.sample_time / self.tasks if self.tasks else None
        sampling = None
        current = None
        if mean is not None:
            current = max(0, mean - elapsed) if elapsed is not None else 0
            sampling = current + mean * (self.count - index)
        previous = self.step - self.initial_step - 1
        remaining = None
        if previous:
            avg = (self.round_start - self.started) / previous
            remaining = max(0, avg - (self.clock() - self.round_start)) + avg * (
                self.rounds - self.step
            )
        elif sampling is not None:
            remaining = sampling + mean * self.count * (self.rounds - self.step)
        task_eta = ""
        if elapsed is not None:
            estimate = "超出均值" if current == 0 else duration(current)
            task_eta = f"本题ETA≈{estimate} "
        return task_eta + f"本轮采样ETA≈{duration(sampling)} 当前训练ETA≈{duration(remaining)}"

    @contextmanager
    def monitor(self, meter, label, task_index=None):
        if not self.enabled:
            yield
            return
        start = self.clock()
        stop = threading.Event()

        def report(event="进行中"):
            with self.lock:
                now = self.clock()
                elapsed = now - start
                calls = meter["calls"]
                details = f"生成调用={calls}"
                if task_index is not None:
                    details += (
                        f"/{self.limit} 已处理/已建节点={meter['expanded']}/{meter['nodes']}"
                        f" 叶子={meter['forced'] + meter['autonomous']} 路由={meter['routes']}"
                        f" 本轮累计调用={self.round_calls + calls}"
                    )
                details += (
                    f" 输出tokens={meter['output_tokens']} 耗时={duration(elapsed)}"
                    f" 本轮耗时={duration(now - self.round_start)}"
                )
                if task_index is not None:
                    active = getattr(meter, "active_branch", "")
                    details += f" {active} " + self.eta(task_index, elapsed)
                self.log(f"{label} {event} {details}")

        def heartbeat():
            while not stop.wait(self.interval):
                report()

        report("开始")
        timer = threading.Thread(target=heartbeat, daemon=True)
        timer.start()
        if task_index is not None:
            meter.report = report
        try:
            yield
        finally:
            stop.set()
            timer.join()
            if task_index is not None:
                meter.report = None

    def finish_task(self, index, metrics):
        self.tasks += 1
        self.sample_time += metrics["seconds"]
        self.round_calls += metrics.get("calls", 0)
        self.round_output += metrics.get("output_tokens", 0)
        self.log(
            f"题{index}/{self.count} 完成 节点={metrics['nodes']} 叶子={len(metrics['leaf_rewards'])}"
            f" 生成调用={metrics.get('calls', 0)}/{self.limit} 本轮累计调用={self.round_calls}"
            f" 输出tokens={metrics.get('output_tokens', 0)} 耗时={metrics['seconds']:.1f}s "
            + self.eta(index)
        )

    def finish_round(self, value, peak=""):
        now = self.clock()
        avg = (now - self.started) / (self.step - self.initial_step)
        self.log(
            f"本轮完成 耗时={duration(now - self.round_start)} 平均回报={value:.4f}"
            f" 本进程采样调用={self.round_calls} 输出tokens={self.round_output}"
            f" 当前训练ETA≈{duration(avg * (self.rounds - self.step))} {peak}"
        )
